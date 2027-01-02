"""Read public sources and discard raw downloads after normalized import."""
from __future__ import annotations

import hashlib
import json
import math
import numbers
import re
import subprocess
import tempfile
import unicodedata
from collections import defaultdict
from contextlib import contextmanager
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from urllib.parse import quote, urlsplit
from urllib.request import Request, urlopen
from zoneinfo import ZoneInfo

from . import closing as closing_features
from . import periods as period_features
from . import result_evidence
from .import_integrity import ImportUnitError
from .model import COUNTS, PERIOD_COUNTS

PROJECT_ROOT = Path(__file__).resolve().parents[1]
WORKSPACE_ROOT = PROJECT_ROOT.parent
# All local runtime data (database, archive, saved Sleeper inputs, synthesized
# schedule) lives inside the session workspace under <project>/data; the
# gitignored `data/` tree never sits in the parent Documents folder.
DATA_ROOT = PROJECT_ROOT / "data"
SLEEPER = "https://api.sleeper.app/v1"
NBA = "https://cdn.nba.com/static/json"
ARCHIVE = "https://basketball-data.billmill.org/nba/stats"
ET = ZoneInfo("America/New_York")
TABLES = ("player_game_logs", "player_game_status", "game_rotations", "game_events", "injury_report", "team_game_logs")
BOX_ALIASES = {"tov": "tov", **{field: field for field in COUNTS if field not in {"tf", "ff"}}}
REBOUND_TOTALS = re.compile(r"REBOUND \(Off:(\d+) Def:(\d+)\)", re.I)
ASSIST = re.compile(r"\(([^()]+?) \d+ AST\)\s*$", re.I)
DEFENSIVE_CREDIT = re.compile(r"\b(STEAL|BLOCK) \(\d+ (?:STL|BLK)\)\s*$", re.I)
_OFFICIAL_DURATION = re.compile(
    r"PT(?:(\d+(?:\.\d+)?)M)?(?:(\d+(?:\.\d+)?)S)?")
OFFICIAL_BOX_COLUMNS = {
    "pts": "points", "fgm": "fieldGoalsMade", "fga": "fieldGoalsAttempted",
    "fg3m": "threePointersMade", "fg3a": "threePointersAttempted",
    "ftm": "freeThrowsMade", "fta": "freeThrowsAttempted",
    "oreb": "reboundsOffensive", "dreb": "reboundsDefensive",
    "ast": "assists", "stl": "steals", "blk": "blocks",
    "tov": "turnovers", "pf": "foulsPersonal",
}


class SourceValidationError(ImportUnitError):
    """Structured raw-source validation failure with partition/row details."""

    def __init__(self, code, message, *, details=None):
        super().__init__(code, message, stage="validate", details=details)


def _archive_error(code, partition, row_index, field, message, **extra):
    details = {
        "partition": partition, "table": partition,
        "rowIndex": row_index, "field": field,
    }
    details.update(extra)
    raise SourceValidationError(
        code,
        f"{partition} row {row_index} field {field}: {message}",
        details=details)


def _require_identifier(value, partition, row_index, field):
    normalized = result_evidence.normalize_source_identifier(value)
    if normalized is None:
        _archive_error(
            "invalid_archive_identity", partition, row_index, field,
            f"invalid or missing identifier value {value!r}", rawValue=repr(value))
    return normalized


def _require_date(value, partition, row_index, field):
    normalized = result_evidence.normalize_source_date(value)
    if normalized is None:
        _archive_error(
            "invalid_archive_date", partition, row_index, field,
            f"invalid or missing date value {value!r}", rawValue=repr(value))
    return normalized


def _archive_minutes(value, partition, row_index, field="min"):
    """Validate raw archive minutes; missing/zero returns None (no box row)."""
    if value is None:
        return None
    if isinstance(value, bool) or type(value).__name__ == "bool_" \
            or not isinstance(value, numbers.Real):
        _archive_error(
            "invalid_archive_minutes", partition, row_index, field,
            f"invalid minutes value {value!r}", rawValue=repr(value))
    number = float(value)
    if not math.isfinite(number) or number < 0:
        _archive_error(
            "invalid_archive_minutes", partition, row_index, field,
            f"invalid minutes value {value!r}", rawValue=repr(value))
    return None if number == 0 else number


def _archive_typed_flag(value, partition, row_index, field, *, optional=False):
    """Validate a raw Parquet status flag as a genuine Boolean.

    Strings such as ``"false"`` and numeric stand-ins are malformed; they are
    reported with the partition/row/field instead of driving truthiness
    branches.  Optional flags may be absent (``None``).
    """
    if optional and value is None:
        return None
    if isinstance(value, bool):
        return value
    if type(value).__name__ == "bool_":
        return bool(value)
    _archive_error(
        "invalid_archive_flag", partition, row_index, field,
        f"malformed typed flag value {value!r}; expected Boolean",
        rawValue=repr(value), reason="malformed_flag")


def _archive_positive_metric(value, partition, row_index, field):
    if isinstance(value, bool) or type(value).__name__ == "bool_" \
            or not isinstance(value, numbers.Real):
        _archive_error(
            "invalid_archive_team_metric", partition, row_index, field,
            f"invalid numeric team metric {value!r}", rawValue=repr(value))
    number = float(value)
    if not math.isfinite(number) or number <= 0:
        _archive_error(
            "invalid_archive_team_metric", partition, row_index, field,
            f"team metric must be finite and positive: {value!r}",
            rawValue=repr(value))
    return number


def _archive_rating(value, partition, row_index, field):
    if isinstance(value, bool) or type(value).__name__ == "bool_" \
            or not isinstance(value, numbers.Real):
        _archive_error(
            "invalid_archive_team_metric", partition, row_index, field,
            f"invalid numeric rating {value!r}", rawValue=repr(value))
    number = float(value)
    if not math.isfinite(number) or number < 0:
        _archive_error(
            "invalid_archive_team_metric", partition, row_index, field,
            f"team rating must be finite and nonnegative: {value!r}",
            rawValue=repr(value))
    return number


def _official_duration_minutes(value):
    if not isinstance(value, str):
        return None
    match = _OFFICIAL_DURATION.fullmatch(value)
    if not match:
        return None
    return float(match.group(1) or 0) + float(match.group(2) or 0) / 60.0


def _official_minutes_status(value):
    """Classify raw official minutes preserving missing/zero/positive/invalid."""
    if value is None:
        return "missing", None
    if isinstance(value, bool) or type(value).__name__ == "bool_":
        return "invalid", None
    if isinstance(value, numbers.Real):
        try:
            number = float(value)
        except (TypeError, ValueError, OverflowError):
            return "invalid", None
        if not math.isfinite(number) or number < 0:
            return "invalid", None
        return ("zero", 0.0) if number == 0 else ("positive", number)
    if isinstance(value, str):
        text = value.strip()
        if not text:
            return "missing", None
        match = _OFFICIAL_DURATION.fullmatch(text)
        if not match:
            return "invalid", None
        try:
            minutes = (float(match.group(1) or 0)
                       + float(match.group(2) or 0) / 60.0)
        except ValueError:
            return "invalid", None
        if not math.isfinite(minutes) or minutes < 0:
            return "invalid", None
        return ("zero", 0.0) if minutes == 0 else ("positive", minutes)
    return "invalid", None


def _official_count_status(value):
    """Permitted official JSON count representations (integers/numeric text)."""
    return result_evidence.raw_count_status(value, allow_numeric_text=True)


def _validate_official_dnp_stats(player, player_id):
    """Reject positive exposure or counts supplied for a documented DNP row."""
    stats = player.get("statistics")
    if stats is None:
        return
    if not isinstance(stats, dict):
        raise SourceValidationError(
            "corrupt_player_evidence",
            f"Official box score DNP player {player_id} has malformed statistics",
            details={"player": player_id, "field": "statistics",
                     "reason": "malformed_statistics"})
    if not stats:
        return
    if "minutes" in stats:
        minutes_state, minutes = _official_minutes_status(stats.get("minutes"))
        if minutes_state == "invalid":
            raise SourceValidationError(
                "corrupt_player_evidence",
                f"Official box score DNP player {player_id} has invalid minutes",
                details={"player": player_id, "field": "minutes",
                         "reason": "invalid_minutes",
                         "rawValue": repr(stats.get("minutes"))})
        if minutes_state == "positive" and minutes and minutes > 0:
            raise SourceValidationError(
                "corrupt_player_evidence",
                f"Official box score DNP player {player_id} has positive minutes",
                details={"player": player_id, "field": "minutes",
                         "reason": "positive_exposure",
                         "rawValue": repr(stats.get("minutes")),
                         "minutes": minutes})
    for key, field in list(OFFICIAL_BOX_COLUMNS.items()) + [
            ("tf", "foulsTechnical")]:
        if field not in stats:
            continue
        raw = stats.get(field)
        status, value = _official_count_status(raw)
        if status == "missing":
            continue
        if status != "valid":
            raise SourceValidationError(
                "corrupt_player_evidence",
                f"Official box score DNP player {player_id} has invalid {key} count",
                details={"player": player_id, "field": key,
                         "reason": "invalid_count", "rawValue": repr(raw)})
        if value > 0:
            raise SourceValidationError(
                "corrupt_player_evidence",
                f"Official box score DNP player {player_id} has positive {key} count",
                details={"player": player_id, "field": key,
                         "reason": "positive_count", "rawValue": repr(raw)})


ARCHIVE_DIAGNOSTICS_VERSION = "archive-import-diagnostics-d34-1"
TEAM_METRIC_FIELDS = ("pace", "off_rating", "def_rating", "poss", "fga", "fgm", "fta", "tov")


def _canonical_archive_id(value):
    """Canonical text identity used only for grouping/diagnostics, never order."""
    if value is None or isinstance(value, bool):
        return None
    text = str(value).strip()
    return text or None


def _canonical_json(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True,
                      separators=(",", ":"), default=str)


def _comparison_value(value):
    """Type-stable comparison value for normalized archive evidence."""
    if isinstance(value, bool):
        return ["bool", value]
    if isinstance(value, (int, float)):
        return ["number", json.dumps(float(value), allow_nan=True,
                                     separators=(",", ":"))]
    if value is None:
        return ["null", None]
    if isinstance(value, str):
        return ["string", value]
    return ["value", str(value)]


def _comparison_identifier(value):
    canonical = _canonical_archive_id(value)
    return _comparison_value(canonical if canonical is not None else value)


def _display_value(value):
    if isinstance(value, bool):
        return str(value)
    if value is None:
        return "null"
    return str(value)


def _player_row_evidence(row):
    evidence = {
        "game": _comparison_identifier(row.get("game")),
        "player": _comparison_identifier(row.get("player")),
        "team": _comparison_identifier(row.get("team")),
        "opponent": _comparison_identifier(row.get("opponent")),
        "date": _comparison_value(row.get("date")),
        "min": _comparison_value(row.get("min")),
        "status": _comparison_value(row.get("status")),
        "statusSource": _comparison_value(row.get("statusSource")),
        "statusRaw": _comparison_value(row.get("statusRaw")),
        "statusCanonical": _comparison_value(row.get("statusCanonical")),
        "statusDocumented": _comparison_value(row.get("statusDocumented")),
        "tf": _comparison_value(row.get("tf")),
        "ff": _comparison_value(row.get("ff")),
    }
    for name in BOX_ALIASES.values():
        evidence[name] = _comparison_value(row.get(name))
    return evidence


def _team_row_evidence(row):
    evidence = {
        "game": _comparison_identifier(row.get("game")),
        "team": _comparison_identifier(row.get("team")),
        "opponent": _comparison_identifier(row.get("opponent")),
        "date": _comparison_value(row.get("date")),
    }
    for field in TEAM_METRIC_FIELDS:
        evidence[field] = _comparison_value(row.get(field))
    return evidence


def _differing_fields(evidences):
    keys = sorted({key for evidence in evidences for key in evidence})
    return [key for key in keys
            if len({_canonical_json(evidence.get(key))
                    for evidence in evidences}) > 1]


def _disputed_values(rows, fields):
    values = {}
    for field in fields:
        values[field] = sorted({_display_value(row.get(field)) for row in rows})
    return values


def _normalize_archive_player_row(raw, day, date_error, *, strict,
                                  row_index=0):
    """Validate/normalize one raw player_game_logs row.

    D33 raw validation (identity, date, finite integer counts, scalar box
    consistency and participation semantics) runs for every source row before
    duplicate comparisons.  Unique rows raise the D33 structured
    ``SourceValidationError``; repeated-key malformed rows return a compact
    failure record so D34 can withhold the game and report diagnostics.
    """
    partition = "player_game_logs"
    if date_error is not None:
        if strict:
            raise date_error
        return None, {"fields": ["game_date"], "reason": "invalid_game_date",
                      "error": type(date_error).__name__}
    try:
        game = _require_identifier(raw.get("game_id"), partition, row_index, "game_id")
        player = _require_identifier(raw.get("player_id"), partition, row_index, "player_id")
        team = _require_identifier(raw.get("team_id"), partition, row_index, "team_id")
        opponent = _require_identifier(raw.get("opp_team_id"), partition, row_index, "opp_team_id")
    except SourceValidationError as error:
        if strict:
            raise
        field = (error.details or {}).get("field") or "game_id"
        return None, {"fields": [field], "reason": error.code}
    try:
        minutes = _archive_minutes(raw.get("min"), partition, row_index, "min")
    except SourceValidationError as error:
        if strict:
            raise
        field = (error.details or {}).get("field") or "min"
        return None, {"fields": [field], "reason": error.code}
    if minutes is None:
        if strict:
            return None, None
        return None, {"fields": ["min"], "reason": "missing_or_zero_minutes"}
    counts = {}
    for name, column in BOX_ALIASES.items():
        raw_value = raw.get(column)
        status, value = result_evidence.raw_count_status(raw_value)
        if status == "missing":
            if strict:
                _archive_error(
                    "missing_archive_counts", partition, row_index, name,
                    f"missing count value {raw_value!r}", rawValue=repr(raw_value))
            return None, {"fields": [column], "reason": "missing_box_fields"}
        if status != "valid":
            if strict:
                _archive_error(
                    "invalid_archive_count", partition, row_index, name,
                    f"invalid count value {raw_value!r}", rawValue=repr(raw_value))
            return None, {"fields": [column], "reason": "invalid_box_values"}
        counts[name] = value
    reasons = result_evidence.box_consistency_reasons(counts)
    if reasons:
        if strict:
            _archive_error(
                "invalid_archive_box", partition, row_index, "box",
                "contradictory box counts: " + ", ".join(reasons),
                reasons=reasons, normalizedCounts=counts)
        return None, {"fields": ["box"], "reason": "invalid_box_totals",
                      "reasons": list(reasons)}
    status_map = result_evidence.map_source_status("played", source="player_game_logs")
    row = dict(counts)
    row.update(game=game, player=player, team=team, opponent=opponent,
               date=day, min=minutes, tf=0, ff=0, status="played",
               statusSource="player_game_logs", statusRaw="played",
               statusCanonical="played", statusDocumented=bool(status_map["documented"]))
    return row, None


def _normalize_archive_team_row(raw, day, date_error, *, strict, row_index=0):
    """Validate/normalize one raw team_game_logs row (D33 + D34 contract)."""
    partition = "team_game_logs"
    if date_error is not None:
        if strict:
            raise date_error
        return None, {"fields": ["game_date"], "reason": "invalid_game_date",
                      "error": type(date_error).__name__}
    try:
        game = _require_identifier(raw.get("game_id"), partition, row_index, "game_id")
        team = _require_identifier(raw.get("team_id"), partition, row_index, "team_id")
        opponent = _require_identifier(raw.get("opp_team_id"), partition, row_index, "opp_team_id")
    except SourceValidationError as error:
        if strict:
            raise
        field = (error.details or {}).get("field") or "game_id"
        return None, {"fields": [field], "reason": error.code}
    if strict:
        pace = _archive_positive_metric(raw.get("pace"), partition, row_index, "pace")
        possessions = _archive_positive_metric(raw.get("poss"), partition, row_index, "poss")
        off_rating = _archive_rating(raw.get("off_rating"), partition, row_index, "off_rating")
        def_rating = _archive_rating(raw.get("def_rating"), partition, row_index, "def_rating")
        counts = {}
        for field in ("fga", "fgm", "fta", "tov"):
            raw_value = raw.get(field)
            status, value = result_evidence.raw_count_status(raw_value)
            if status == "missing":
                _archive_error(
                    "invalid_archive_team_metric", partition, row_index, field,
                    f"missing team metric {raw_value!r}", rawValue=repr(raw_value))
            if status != "valid":
                _archive_error(
                    "invalid_archive_team_metric", partition, row_index, field,
                    f"invalid team metric {raw_value!r}", rawValue=repr(raw_value))
            counts[field] = value
        if counts["fgm"] > counts["fga"]:
            _archive_error(
                "invalid_archive_team_metric", partition, row_index, "fgm",
                f"made field goals {counts['fgm']} exceed attempts {counts['fga']}",
                rawValue=repr(raw.get("fgm")), reasons=["makes_exceed_attempts"])
        row = {"game": game, "team": team, "opponent": opponent, "date": day,
               "pace": pace, "off_rating": off_rating, "def_rating": def_rating,
               "poss": possessions, **counts}
        return row, None
    bad_fields = []
    reasons = []
    pace = possessions = off_rating = def_rating = None
    for field, validator in (("pace", _archive_positive_metric),
                             ("poss", _archive_positive_metric),
                             ("off_rating", _archive_rating),
                             ("def_rating", _archive_rating)):
        try:
            value = validator(raw.get(field), partition, row_index, field)
        except SourceValidationError as error:
            bad_fields.append(field)
            reasons.append(error.code)
            continue
        if field == "pace":
            pace = value
        elif field == "poss":
            possessions = value
        elif field == "off_rating":
            off_rating = value
        else:
            def_rating = value
    counts = {}
    for field in ("fga", "fgm", "fta", "tov"):
        raw_value = raw.get(field)
        status, value = result_evidence.raw_count_status(raw_value)
        if status == "missing":
            bad_fields.append(field)
            reasons.append("missing_team_metrics")
            continue
        if status != "valid":
            bad_fields.append(field)
            reasons.append("invalid_team_metric")
            continue
        counts[field] = value
    if not bad_fields and counts.get("fgm", 0) > counts.get("fga", 0):
        bad_fields.append("fgm")
        reasons.append("makes_exceed_attempts")
    if bad_fields:
        return None, {"fields": sorted(set(bad_fields)),
                      "reason": "invalid_team_metric",
                      "reasons": sorted(set(reasons))}
    row = {"game": game, "team": team, "opponent": opponent, "date": day,
           "pace": pace, "off_rating": off_rating, "def_rating": def_rating,
           "poss": possessions, **counts}
    return row, None


def archive_provider_fingerprint(paths):
    """Separate audit fingerprint of provider files (never revision evidence)."""
    result = {}
    for table in sorted(paths or {}):
        path = Path(paths[table])
        try:
            digest = hashlib.sha256()
            with path.open("rb") as handle:
                for chunk in iter(lambda: handle.read(1024 * 1024), b""):
                    digest.update(chunk)
            result[str(table)] = {"sha256": digest.hexdigest(),
                                  "bytes": path.stat().st_size}
        except OSError:
            continue
    return result




def norm(name):
    return "".join(c for c in unicodedata.normalize("NFKD", name.lower()) if c.isalnum())


AMBIGUOUS_SAME_TIME_CONFLICTING_EDITIONS = "AMBIGUOUS_SAME_TIME_CONFLICTING_EDITIONS"
AMBIGUOUS_INTRA_EDITION_CONFLICTING_REPORTS = "AMBIGUOUS_INTRA_EDITION_CONFLICTING_REPORTS"


def _normalized_report_status(value):
    if value is None:
        return ""
    return " ".join(str(value).strip().casefold().split())


def _normalized_report_team(value):
    if value is None:
        return None
    text = str(value).strip()
    return text.casefold() if text else None


def _normalized_report_text(value):
    if value is None:
        return None
    text = " ".join(str(value).strip().split())
    return text or None


def _report_team_identity(player_teams, player_id):
    if not player_teams or player_id is None:
        return None
    try:
        if callable(player_teams):
            value = player_teams(player_id)
        elif isinstance(player_teams, dict):
            value = player_teams.get(player_id)
            if value is None:
                value = player_teams.get(str(player_id))
        else:
            return None
    except Exception:
        return None
    return _normalized_report_team(value)


def _report_candidate_key(candidate):
    return (
        candidate.get("normalizedStatus") or
        _normalized_report_status(candidate.get("rawStatus") or
                                  candidate.get("status")),
        _normalized_report_team(candidate.get("team")) or "",
        _normalized_report_text(candidate.get("detail")) or "",
        str(candidate.get("rawPlayer") or ""),
        str(candidate.get("rawStatus") or candidate.get("status") or ""),
        str(candidate.get("statusSource") or ""),
    )


def _report_candidate_choice_key(candidate):
    # Prefer a candidate that carries team attribution over one that omits it,
    # then use the semantic key so equivalent duplicate selection never depends
    # on Parquet/PDF row order.
    has_team = 0 if _normalized_report_team(candidate.get("team")) else 1
    return (has_team, _report_candidate_key(candidate))


def _public_report_candidate(candidate):
    return {
        "status": (candidate.get("normalizedStatus") or
                   _normalized_report_status(candidate.get("rawStatus") or
                                             candidate.get("status"))),
        "rawStatus": (candidate.get("rawStatus")
                      if candidate.get("rawStatus") is not None
                      else candidate.get("status")),
        "team": candidate.get("team"),
        "detail": candidate.get("detail"),
        "rawPlayer": candidate.get("rawPlayer"),
        "statusSource": candidate.get("statusSource"),
        "statusPublishedAt": candidate.get("statusPublishedAt"),
    }


def _dedupe_report_candidates(candidates):
    unique = {}
    for candidate in candidates:
        key = _report_candidate_key(candidate)
        current = unique.get(key)
        if current is None:
            unique[key] = candidate
        else:
            # Deterministic tie-break for diagnostics/provenance fields that
            # do not change the semantic key.
            if _report_candidate_key(candidate) + (
                    str(candidate.get("statusSource") or ""),) < (
                    _report_candidate_key(current) + (
                        str(current.get("statusSource") or ""),)):
                unique[key] = candidate
    return sorted(unique.values(), key=_report_candidate_key)


def _resolve_report_candidates(candidates, player_id=None, player_teams=None):
    """Resolve duplicate/conflicting status rows for one player-game.

    Equivalent copies (same normalized status and compatible team evidence)
    collapse deterministically. Conflicting statuses or teams are resolved only
    when the caller supplies a confirmed player team that selects exactly one
    non-conflicting subset; otherwise explicit ambiguity is returned.
    """
    unique = _dedupe_report_candidates(candidates)
    if not unique:
        return {"resolution": "empty", "selected": None, "candidates": [],
                "confirmedTeam": _report_team_identity(player_teams, player_id)}
    statuses = {
        candidate.get("normalizedStatus") or
        _normalized_report_status(candidate.get("rawStatus") or
                                  candidate.get("status"))
        for candidate in unique
    }
    teams = {_normalized_report_team(candidate.get("team"))
             for candidate in unique
             if _normalized_report_team(candidate.get("team"))}
    conflict = len(statuses) > 1 or len(teams) > 1
    confirmed_team = _report_team_identity(player_teams, player_id)
    if not conflict:
        selected = min(unique, key=_report_candidate_choice_key)
        return {
            "resolution": "single" if len(unique) == 1 else "equivalent",
            "selected": selected,
            "candidates": unique,
            "confirmedTeam": confirmed_team,
        }
    if confirmed_team:
        matching = [
            candidate for candidate in unique
            if _normalized_report_team(candidate.get("team")) == confirmed_team
        ]
        matching_statuses = {
            candidate.get("normalizedStatus") or
            _normalized_report_status(candidate.get("rawStatus") or
                                      candidate.get("status"))
            for candidate in matching
        }
        matching_teams = {_normalized_report_team(candidate.get("team"))
                          for candidate in matching
                          if _normalized_report_team(candidate.get("team"))}
        if (matching and len(matching_statuses) == 1
                and len(matching_teams) <= 1):
            selected = min(matching, key=_report_candidate_choice_key)
            return {
                "resolution": "resolved_by_team_identity",
                "selected": selected,
                "candidates": matching,
                "confirmedTeam": confirmed_team,
            }
    return {
        "resolution": "ambiguous",
        "selected": None,
        "candidates": unique,
        "confirmedTeam": confirmed_team,
    }


def _ambiguous_report_record(candidates, published_iso, *, provenance,
                             published_field="statusPublishedAt",
                             intra_edition=True):
    public = [_public_report_candidate(candidate) for candidate in candidates]
    public.sort(key=lambda item: (
        str(item.get("status") or ""),
        _normalized_report_team(item.get("team")) or "",
        _normalized_report_text(item.get("detail")) or "",
        str(item.get("rawPlayer") or ""),
        str(item.get("rawStatus") or ""),
        str(item.get("statusSource") or ""),
    ))
    team_values = {
        _normalized_report_team(candidate.get("team"))
        for candidate in candidates
        if _normalized_report_team(candidate.get("team"))
    }
    team = None
    if len(team_values) == 1:
        for candidate in candidates:
            if candidate.get("team") not in (None, ""):
                team = candidate.get("team")
                break
    status_source = (
        AMBIGUOUS_INTRA_EDITION_CONFLICTING_REPORTS if intra_edition
        else AMBIGUOUS_SAME_TIME_CONFLICTING_EDITIONS)
    record = {
        "status": None,
        "rawStatus": None,
        "statusSource": status_source,
        "statusPublishedAt": published_iso,
        "team": team,
        "detail": None,
        "ambiguous": True,
        "sameTimeConflict": True,
        "ambiguousStatuses": public,
        "provenance": provenance,
    }
    if intra_edition:
        record["intraEditionConflict"] = True
    if published_field != "statusPublishedAt":
        record[published_field] = published_iso
    return record


def _safe_report_instant(value):
    """Parse a report_time-like value into aware UTC or return None."""
    if value is None:
        return None
    if isinstance(value, float) and math.isnan(value):
        return None
    try:
        return _report_published_at(value)
    except (TypeError, ValueError):
        return None


def read_json(path):
    with Path(path).open() as stream:
        return json.load(stream)


def http_bytes(url, limit=24 * 1024 * 1024):
    request = Request(url, headers={"Accept": "*/*", "User-Agent": "Mozilla/5.0 NBA fantasy projections",
                                   "Referer": "https://www.nba.com/"})
    with urlopen(request, timeout=12) as response:
        result = response.read(limit + 1)
    if len(result) > limit:
        raise ValueError("Source exceeded allowed response size")
    return result


def http_json(url):
    return json.loads(http_bytes(url))


NBA_SEASON_RESOLUTION_CONTRACT_VERSION = "nba-season-resolution-1"
NBA_SEASON_ROLLOVER_MONTH = 7
NBA_SEASON_ROLLOVER_RULE = "utc_month_gte_7_uses_calendar_year_else_year_minus_1"
NBA_OFFSEASON_BEHAVIOR = (
    "trust_validated_sleeper_state_season_else_upcoming_calendar_year_from_july_1")


def utc():
    """Return the current UTC instant (patchable clock seam for discovery)."""
    return datetime.now(timezone.utc).replace(microsecond=0)


def _utc_moment(value=None):
    if value is None:
        value = utc()
    if isinstance(value, datetime):
        moment = value
    elif isinstance(value, date):
        moment = datetime(value.year, value.month, value.day)
    else:
        text = str(value).strip()
        if text.endswith(("Z", "z")):
            text = text[:-1] + "+00:00"
        moment = datetime.fromisoformat(text)
    if moment.tzinfo is None:
        moment = moment.replace(tzinfo=timezone.utc)
    return moment.astimezone(timezone.utc)


def calendar_nba_season(now=None):
    """Return the bounded nearby-season fallback start year for a UTC instant.

    NBA seasons are labelled by their starting calendar year.  The shared
    project convention rolls the label over on July 1 UTC: July-December map
    to the current calendar year and January-June to the previous year.  The
    July-September offseason therefore maps to the upcoming starting year.
    """
    moment = _utc_moment(now)
    return str(moment.year if moment.month >= NBA_SEASON_ROLLOVER_MONTH
               else moment.year - 1)


def _season_text(value):
    if isinstance(value, bool) or value is None:
        return None
    text = str(value)
    return text if re.fullmatch(r"[0-9]{4}", text) else None


def resolve_nba_season(season=None, *, now=None, state=None):
    """Resolve the Sleeper/NBA season starting year for league discovery.

    Explicit overrides are preserved without consulting Sleeper state.  For a
    default lookup, a valid Sleeper ``/state/nba`` ``season`` label within one
    year of the documented calendar fallback is trusted (including offseason
    ``season_type`` values); otherwise the calendar fallback is used.
    """
    fallback = calendar_nba_season(now)
    base = {
        "contractVersion": NBA_SEASON_RESOLUTION_CONTRACT_VERSION,
        "calendarFallbackSeason": fallback,
        "rolloverMonth": NBA_SEASON_ROLLOVER_MONTH,
        "rolloverRule": NBA_SEASON_ROLLOVER_RULE,
        "offseasonBehavior": NBA_OFFSEASON_BEHAVIOR,
        "sleeperStateSeason": None,
        "sleeperStateSeasonType": None,
        "fallbackReason": None,
    }
    if season is not None and str(season) != "":
        requested = _season_text(season)
        if requested is None:
            raise ValueError("season must be a four-digit Sleeper season")
        return {**base, "requestedSeason": requested, "resolvedSeason": requested,
                "source": "explicit"}
    fallback_reason = None
    if state is None:
        try:
            state = http_json(f"{SLEEPER}/state/nba")
        except (OSError, ValueError, TypeError, KeyError) as error:
            fallback_reason = f"sleeper_state_unavailable: {type(error).__name__}: {error}"
    if state is not None:
        state_season = None
        if isinstance(state, dict):
            raw_type = state.get("season_type")
            base["sleeperStateSeasonType"] = (
                str(raw_type) if raw_type is not None else None)
            state_season = _season_text(state.get("season"))
            if state_season is not None:
                base["sleeperStateSeason"] = state_season
            if state_season is not None and abs(int(state_season) - int(fallback)) <= 1:
                return {**base, "requestedSeason": None,
                        "resolvedSeason": state_season,
                        "source": "sleeper_state"}
            if state_season is not None:
                fallback_reason = (
                    f"sleeper_state_season_out_of_bounds: "
                    f"{state_season} vs {fallback}")
            elif fallback_reason is None:
                fallback_reason = "sleeper_state_missing_or_invalid_season"
        elif fallback_reason is None:
            fallback_reason = "sleeper_state_invalid_payload"
    base["fallbackReason"] = fallback_reason or "sleeper_state_missing_or_invalid_payload"
    return {**base, "requestedSeason": None, "resolvedSeason": fallback,
            "source": "calendar_fallback"}


def _league_season(league, resolved):
    raw = league.get("season")
    if raw is None or (isinstance(raw, str) and not raw.strip()):
        return resolved
    text = _season_text(raw)
    return text if text is not None else str(raw)


def discover(username, season=None):
    user = http_json(f"{SLEEPER}/user/{quote(username, safe='')}")
    if not user or not user.get("user_id"):
        raise ValueError("Sleeper username not found")
    resolution = resolve_nba_season(season)
    resolved = resolution["resolvedSeason"]
    joined = http_json(f"{SLEEPER}/user/{user['user_id']}/leagues/nba/{resolved}")
    return {"username": user["username"], "userId": user["user_id"],
            "season": resolved,
            "seasonSource": resolution["source"],
            "seasonResolution": resolution,
            "leagues": [{"id": str(l["league_id"]), "name": l["name"],
                         "season": _league_season(l, resolved)}
                        for l in joined or [] if l.get("sport") == "nba"]}


def saved_inputs(league, username):
    directory = DATA_ROOT / "sleeper" / league
    files = sorted(directory.glob("league-*.json"))
    if not files:
        raise ValueError("No saved settings for this Sleeper league")
    settings = read_json(files[-1])
    snapshot = read_json(directory / "rosters.json")
    rosters = []
    players = {}
    for row in snapshot["rosters"]:
        for player in row["players"]:
            key = str(player["player_id"])
            players[key] = {"full_name": player["name"], "team": player["nba_team"]}
        rosters.append({"roster_id": row["roster_id"], "owner_id": row["owner_id"],
                        "players": [str(p["player_id"]) for p in row["players"]],
                        "starters": [str(p["player_id"]) for p in row["players"] if p.get("roster_slot") == "starter"]})
    user = next((r for r in snapshot["rosters"] if norm(r.get("username") or "") == norm(username)), None)
    if user is None:
        raise ValueError("Username is not in the saved roster snapshot")
    return settings, rosters, players, user["owner_id"]


def league_inputs(league, username, offline):
    if offline:
        return saved_inputs(league, username)
    user = http_json(f"{SLEEPER}/user/{quote(username, safe='')}")
    if not user or not user.get("user_id"):
        raise ValueError("Sleeper username not found")
    settings = http_json(f"{SLEEPER}/league/{league}")
    if not settings or settings.get("sport") != "nba":
        raise ValueError("Sleeper NBA league not found")
    return (settings, http_json(f"{SLEEPER}/league/{league}/rosters"),
            http_json(f"{SLEEPER}/players/nba"), user["user_id"])


def timetable(raw):
    games = []
    teams = {}
    for group in raw["leagueSchedule"]["gameDates"]:
        for item in group["games"]:
            if not str(item["gameId"]).startswith("002"):
                continue
            for side in ("homeTeam", "awayTeam"):
                team = item[side]
                teams[str(team["teamId"])] = team["teamTricode"]
            if not item.get("gameDateTimeUTC") or item.get("postponedStatus") == "P":
                continue
            games.append({"id": str(item["gameId"]), "date": item["gameDateEst"][:10],
                          "tipoff": item["gameDateTimeUTC"], "week": int(item.get("weekNumber") or 0),
                          "home": item["homeTeam"]["teamTricode"], "away": item["awayTeam"]["teamTricode"],
                          "homeName": f"{item['homeTeam'].get('teamCity', '')} {item['homeTeam'].get('teamName', '')}".strip(),
                          "awayName": f"{item['awayTeam'].get('teamCity', '')} {item['awayTeam'].get('teamName', '')}".strip(),
                          "status": int(item.get("gameStatus") or 0)})
    if not games:
        raise ValueError("NBA regular-season schedule has no usable games")
    return sorted(games, key=lambda g: g["tipoff"]), teams


def _official_starter_evidence(player):
    """Normalize official starter flag without conflating missing/malformed.

    Returns ``(status, value, raw)`` where status is ``verified`` (supported
    affirmative/negative), ``missing`` (absent/empty) or ``malformed``
    (populated unsupported value).  Only ``verified`` rows carry a boolean
    ``starter`` value; callers retain ``starterRaw`` for audit.
    """
    if "starter" not in player:
        return "missing", None, None
    raw = player.get("starter")
    if raw is None:
        return "missing", None, None
    if isinstance(raw, str) and not raw.strip():
        return "missing", None, None
    safe_raw = raw
    if isinstance(raw, float) and not (raw == raw and raw not in (
            float("inf"), float("-inf"))):
        safe_raw = str(raw)
    if isinstance(raw, bool):
        return "verified", raw, safe_raw
    if isinstance(raw, int):
        if raw in (0, 1):
            return "verified", bool(raw), safe_raw
        return "malformed", None, safe_raw
    if isinstance(raw, float):
        if raw in (0.0, 1.0):
            return "verified", bool(raw), safe_raw
        return "malformed", None, safe_raw
    if isinstance(raw, str):
        token = raw.strip().casefold()
        if token in {"1", "true"}:
            return "verified", True, safe_raw
        if token in {"0", "false"}:
            return "verified", False, safe_raw
        return "malformed", None, safe_raw
    return "malformed", None, safe_raw


def final_box_records(payload, scheduled):
    """Use an official final until the archive has reconciled its rotations.

    Raw official values are validated before conversion: the game status must
    be an exact final code, identities must be valid source identifiers, played
    rows need valid fractional minutes and nonnegative integral counts whose
    shooting totals reconcile, and documented DNP rows may not carry positive
    exposure or counts.
    """
    game = payload["game"]
    if not isinstance(game, dict):
        raise SourceValidationError(
            "invalid_final_payload", "Official box score lacks game mapping",
            details={"field": "game"})
    scheduled_id = result_evidence.normalize_source_identifier(
        scheduled.get("id", scheduled.get("gameId")))
    scheduled_date = result_evidence.normalize_source_date(scheduled.get("date"))
    if scheduled_id is None or scheduled_date is None:
        raise SourceValidationError(
            "invalid_final_identity",
            "Official box score schedule identity or date is invalid",
            details={"scheduledId": repr(scheduled.get("id")),
                     "scheduledDate": repr(scheduled.get("date"))})
    game_id = result_evidence.normalize_source_identifier(game.get("gameId"))
    if game_id is None or game_id != scheduled_id:
        raise SourceValidationError(
            "invalid_final_identity",
            "NBA box score is for another game",
            details={"gameId": repr(game.get("gameId")),
                     "scheduledId": scheduled_id})
    raw_status = game.get("gameStatus")
    game_status = result_evidence.parse_exact_game_status(raw_status)
    if game_status is None:
        raise SourceValidationError(
            "invalid_final_identity",
            f"NBA box score game status is malformed or nonfinite: {raw_status!r}",
            details={"field": "gameStatus", "rawValue": repr(raw_status)})
    if game_status != 3:
        raise SourceValidationError(
            "invalid_final_identity",
            "NBA box score is for another game or is not final",
            details={"field": "gameStatus", "gameStatus": game_status})

    team_ids = {}
    for side in ("homeTeam", "awayTeam"):
        team = game.get(side)
        if not isinstance(team, dict):
            raise SourceValidationError(
                "incomplete_status_roster",
                f"Official box score lacks {side} mapping",
                details={"field": side})
        team_id = result_evidence.normalize_source_identifier(team.get("teamId"))
        if team_id is None:
            raise SourceValidationError(
                "incomplete_status_roster",
                f"Official box score {side} has invalid team identity",
                details={"field": "teamId", "side": side,
                         "rawValue": repr(team.get("teamId"))})
        if not isinstance(team.get("players"), list):
            raise SourceValidationError(
                "incomplete_status_roster",
                f"Official box score {side} has no status roster",
                details={"field": "players", "side": side})
        team_ids[side] = team_id
    if team_ids["homeTeam"] == team_ids["awayTeam"]:
        raise SourceValidationError(
            "incomplete_status_roster",
            "Official box score has duplicate team identity",
            details={"teamId": team_ids["homeTeam"]})

    rows = []
    for side, other in (("homeTeam", "awayTeam"), ("awayTeam", "homeTeam")):
        for player_index, player in enumerate(game[side]["players"]):
            if not isinstance(player, dict):
                raise SourceValidationError(
                    "incomplete_status_roster",
                    "Official box score player row is malformed",
                    details={"side": side, "rowIndex": player_index})
            raw_person = player.get("personId")
            player_id = result_evidence.normalize_source_identifier(raw_person)
            if player_id is None:
                raise SourceValidationError(
                    "incomplete_status_roster",
                    f"Official box score player row {player_index} lacks a valid personId",
                    details={"side": side, "rowIndex": player_index,
                             "field": "personId", "rawValue": repr(raw_person)})
            row = {"game": scheduled_id, "date": scheduled_date,
                   "player": player_id, "team": team_ids[side],
                   "opponent": team_ids[other],
                   "boxSource": "nba_final_box", "disciplineVerified": False,
                   "statusSource": "nba_final_box"}
            first, last = player.get("firstName"), player.get("familyName")
            if isinstance(first, str) and first.strip() and isinstance(last, str) and last.strip():
                row["playerName"] = f"{first.strip()} {last.strip()}"
            reason = (player.get("notPlayingDescription")
                      or player.get("notPlayingReason"))
            status_map = result_evidence.map_source_status(
                player.get("played"), source="nba_final_box",
                played=player.get("played"), reason=reason)
            if status_map["canonicalStatus"] == "dnp" and status_map["documented"]:
                _validate_official_dnp_stats(player, player_id)
                rows.append({**row, "min": 0, "status": "dnp",
                             "statusRaw": player.get("played"),
                             "statusCanonical": "dnp",
                             "statusDocumented": True,
                             "starterEvidenceStatus": "not_applicable",
                             "reason": reason})
                continue
            if (status_map["canonicalStatus"] != "played"
                    or not status_map["documented"]):
                raise SourceValidationError(
                    "incomplete_status_roster",
                    "Official box score player status is unrecognized or incomplete",
                    details={"player": player_id,
                             "mappingRule": status_map["mappingRule"]})
            stats = player.get("statistics")
            if not isinstance(stats, dict):
                raise SourceValidationError(
                    "missing_box_counts",
                    f"Official box score lacks complete player counts for {player_id}: statistics missing",
                    details={"player": player_id, "field": "statistics"})
            minutes_state, minutes_value = _official_minutes_status(
                stats.get("minutes"))
            if minutes_state == "missing":
                raise SourceValidationError(
                    "missing_box_counts",
                    f"Official box score lacks complete player counts for {player_id}: minutes missing",
                    details={"player": player_id, "field": "minutes"})
            if minutes_state == "invalid":
                raise SourceValidationError(
                    "corrupt_player_evidence",
                    f"Official box score player {player_id} has invalid minutes {stats.get('minutes')!r}",
                    details={"player": player_id, "field": "minutes",
                             "reason": "invalid_minutes",
                             "rawValue": repr(stats.get("minutes"))})
            if minutes_state == "zero":
                raise SourceValidationError(
                    "corrupt_player_evidence",
                    f"Official box score played player {player_id} has zero minutes",
                    details={"player": player_id, "field": "minutes",
                             "reason": "zero_minutes",
                             "rawValue": repr(stats.get("minutes"))})
            normalized = {}
            missing_fields = []
            for key, field in OFFICIAL_BOX_COLUMNS.items():
                raw = stats.get(field)
                status, value = _official_count_status(raw)
                if status == "missing":
                    missing_fields.append(field)
                elif status == "invalid":
                    raise SourceValidationError(
                        "corrupt_player_evidence",
                        f"Official box score player {player_id} has invalid {key} count {raw!r}",
                        details={"player": player_id, "field": key,
                                 "reason": "invalid_count",
                                 "rawValue": repr(raw)})
                else:
                    normalized[key] = value
            if missing_fields:
                raise SourceValidationError(
                    "missing_box_counts",
                    f"Official box score lacks complete player counts for {player_id}: missing "
                    + ", ".join(missing_fields),
                    details={"player": player_id,
                             "missingFields": missing_fields})
            reasons = result_evidence.box_consistency_reasons(normalized)
            if reasons:
                raise SourceValidationError(
                    "invalid_box_totals",
                    f"Official player stats failed score or attempt reconciliation for {player_id}: "
                    + ", ".join(reasons),
                    details={"player": player_id, "reasons": reasons,
                             "normalizedCounts": normalized})
            tf_status, tf_value = _official_count_status(
                stats.get("foulsTechnical"))
            if tf_status == "invalid":
                raise SourceValidationError(
                    "corrupt_player_evidence",
                    f"Official box score player {player_id} has invalid technical foul count",
                    details={"player": player_id, "field": "tf",
                             "reason": "invalid_count",
                             "rawValue": repr(stats.get("foulsTechnical"))})
            row.update(normalized)
            row.update(min=minutes_value, status="played",
                       statusRaw=player.get("played"), statusCanonical="played",
                       statusDocumented=True,
                       tf=(tf_value if tf_status == "valid" else 0), ff=0)
            starter_status, starter_value, starter_raw = (
                _official_starter_evidence(player))
            row["starterEvidenceStatus"] = starter_status
            row["starterRaw"] = starter_raw
            if starter_status == "verified":
                row["starter"] = starter_value
                row["starterSource"] = "nba_final_box"
            elif starter_status == "malformed":
                row["starterMalformed"] = True
            rows.append(row)
    if not rows:
        raise SourceValidationError(
            "incomplete_status_roster",
            "Official box score contains no player rows")
    return rows


def player_directory():
    return read_json(PROJECT_ROOT / "model" / "nba-player-names.json")["players"]


def build_identity(sleeper, names, latest, teams):
    lookup = defaultdict(list)
    for key, name in names.items():
        lookup[norm(name)].append(key)
    by_sleeper = {}
    people = {key: {"id": key, "name": name, "team": teams.get(latest.get(key)),
                    "teamSource": "current_season_appearance" if latest.get(key) in teams else None}
              for key, name in names.items()}
    # Verified links in the older game extract are preferable to name joins.
    import csv
    prior = WORKSPACE_ROOT / "research" / "all-roster-weekly-peaks-2026-11-12" / "sleeper-games.csv"
    by_old_id = defaultdict(set)
    if prior.exists():
        with prior.open(newline="") as handle:
            for row in csv.DictReader(handle):
                by_old_id[row["sleeper_player_id"]].add(row["nba_player_id"])
    sleeper_items = sleeper.items() if isinstance(sleeper, dict) else ()
    for key, data in sleeper_items:
        if not isinstance(data, dict):
            continue
        name = data.get("full_name") or " ".join(filter(None, [data.get("first_name"), data.get("last_name")]))
        matches = by_old_id.get(key) or lookup[norm(name)]
        if len(matches) != 1:
            continue
        nba = next(iter(matches))
        by_sleeper[key] = nba
        person = people.setdefault(nba, {"id": nba, "name": name})
        # Current Sleeper NBA team takes precedence over the team of the last appearance.
        if data.get("team"):
            person["team"] = data["team"]
            person["teamSource"] = "sleeper_player_directory"
        elif data.get("active") is False:
            person.update(team=None, teamSource=None)
        person["sleeperId"] = key
    return people, by_sleeper


SLEEPER_INJURY_SOURCE = "SLEEPER"
SLEEPER_INJURY_SCHEMA_VERSION = "sleeper-injuries-1"
SLEEPER_INJURY_SNAPSHOT_SCHEMA_VERSION = "sleeper-injury-snapshot-1"
SLEEPER_GATING_STATUSES = frozenset({"out", "doubtful"})
SLEEPER_NON_GATING_STATUSES = frozenset(
    {"gtd", "dtd", "questionable", "probable", "available"})
SLEEPER_NO_DESIGNATION_STATUS = "no_designation"
SLEEPER_UNKNOWN_STATUS = "unknown"
SLEEPER_MISSING_FIELD_STATUS = "missing_field"
SLEEPER_STATUS_ALIASES = {
    "out": "out",
    "doubtful": "doubtful",
    "gtd": "gtd",
    "game-time decision": "gtd",
    "game time decision": "gtd",
    "dtd": "dtd",
    "day-to-day": "dtd",
    "day to day": "dtd",
    "questionable": "questionable",
    "probable": "probable",
    "available": "available",
}


def normalize_sleeper_injury_status(value):
    """Normalize the raw Sleeper ``injury_status`` value.

    Returns ``(normalized, gating, recognized)``.  Case and whitespace are
    collapsed explicitly; ``GTD``/``DTD`` never become ``doubtful``/``out`` and
    injury notes are never consulted.  Non-string or unrecognized nonempty
    values are ``unknown`` and not primary-usable for gating.
    """
    if isinstance(value, str):
        if not value.strip():
            return SLEEPER_NO_DESIGNATION_STATUS, False, True
        token = " ".join(value.strip().casefold().split())
        normalized = SLEEPER_STATUS_ALIASES.get(token)
        if normalized is None:
            return SLEEPER_UNKNOWN_STATUS, False, False
        return normalized, normalized in SLEEPER_GATING_STATUSES, True
    if value is None:
        return SLEEPER_NO_DESIGNATION_STATUS, False, True
    return SLEEPER_UNKNOWN_STATUS, False, False


def _sleeper_news_updated(value):
    """Convert epoch milliseconds to an aware UTC ISO timestamp when valid."""
    import math
    if value is None:
        return None, "missing"
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None, "malformed"
    if not math.isfinite(float(value)):
        return None, "malformed"
    try:
        stamp = datetime.fromtimestamp(float(value) / 1000.0, tz=timezone.utc)
    except (OSError, OverflowError, ValueError):
        return None, "malformed"
    return stamp.isoformat(), None


def sleeper_injuries(players, people, by_sleeper, *, observed_at,
                     refresh_cutoff=None, fresh=True):
    """Build the source-tagged Sleeper live injury read model.

    The adapter consumes the fresh Sleeper players mapping plus the verified
    Sleeper-to-NBA player identity produced by :func:`build_identity`.  It never
    guesses identities by name and never mutates the official PDF/durable
    injury-report edition history.  Every matched player carries its raw
    Sleeper fields, normalized gating designation, observation time and an
    explicit primary-usability reason so callers can fall through to the
    official PDF secondary path.
    """
    raw_observed = observed_at
    observed_iso = None
    observed_dt = None
    if raw_observed is not None:
        try:
            observed_dt = _report_published_at(raw_observed)
            observed_iso = observed_dt.isoformat()
        except (TypeError, ValueError):
            observed_dt = None
    cutoff_iso = None
    cutoff_dt = None
    if refresh_cutoff is not None:
        try:
            cutoff_dt = _report_published_at(refresh_cutoff)
            cutoff_iso = cutoff_dt.isoformat()
        except (TypeError, ValueError):
            cutoff_dt = None
            cutoff_iso = str(refresh_cutoff)
    payload_sha = None
    try:
        canonical = json.dumps(
            players if isinstance(players, dict) else players,
            sort_keys=True, separators=(",", ":"), ensure_ascii=False,
            default=str)
        payload_sha = hashlib.sha256(canonical.encode("utf-8")).hexdigest()
    except (TypeError, ValueError):
        payload_sha = None
    result = {
        "schemaVersion": SLEEPER_INJURY_SCHEMA_VERSION,
        "source": SLEEPER_INJURY_SOURCE,
        "fresh": bool(fresh),
        "status": "available",
        "usable": False,
        "available": False,
        "reason": None,
        "observedAt": observed_iso,
        "refreshCutoff": cutoff_iso,
        "payloadSha256": payload_sha,
        "playersSha256": None,
        "playerCount": 0,
        "matchedPlayerCount": 0,
        "players": {},
        "entries": [],
        "diagnostics": {},
    }
    if not fresh:
        result.update(status="unavailable_not_fresh", reason="not_fresh_observation")
        result["diagnostics"] = {"fresh": False, "reason": "not_fresh_observation"}
        return result
    if observed_dt is None:
        result.update(status="unavailable_invalid_observation_time",
                      reason="invalid_or_missing_observed_at")
        result["diagnostics"] = {
            "fresh": True, "reason": "invalid_or_missing_observed_at"}
        return result
    if refresh_cutoff is not None and cutoff_dt is None:
        result.update(status="unavailable_invalid_cutoff",
                      reason="invalid_refresh_cutoff")
        result["diagnostics"] = {
            "fresh": True, "reason": "invalid_refresh_cutoff"}
        return result
    if cutoff_dt is not None and observed_dt > cutoff_dt:
        result.update(status="unavailable_observed_after_cutoff",
                      reason="observation_after_refresh_cutoff")
        result["diagnostics"] = {
            "fresh": True,
            "reason": "observation_after_refresh_cutoff",
            "observedAt": observed_iso,
            "refreshCutoff": cutoff_iso,
        }
        return result
    if not isinstance(players, dict):
        result.update(status="unavailable_invalid_payload",
                      reason="players_payload_not_a_mapping")
        result["diagnostics"] = {
            "fresh": True, "reason": "players_payload_not_a_mapping",
            "payloadType": type(players).__name__,
        }
        return result
    people = people if isinstance(people, dict) else {}
    by_sleeper = by_sleeper if isinstance(by_sleeper, dict) else {}
    result["playerCount"] = len(players)
    has_injury_field = any(
        isinstance(entry, dict) and "injury_status" in entry
        for entry in players.values())
    if players and not has_injury_field:
        result.update(status="unavailable_missing_injury_status_field",
                      reason="payload_missing_injury_status_field")
    counts = defaultdict(int)
    status_counts = defaultdict(int)
    reason_counts = defaultdict(int)
    rows_by_nba = defaultdict(list)
    entries = []
    matched_count = 0
    for sleeper_id, entry in players.items():
        sleeper_key = str(sleeper_id)
        if not isinstance(entry, dict):
            counts["malformedEntries"] += 1
            entries.append({
                "sleeperId": sleeper_key,
                "playerId": None,
                "primaryUsable": False,
                "reason": "malformed_player_entry",
                "observedAt": observed_iso,
                "source": SLEEPER_INJURY_SOURCE,
            })
            continue
        nba_id = by_sleeper.get(sleeper_key)
        if nba_id not in (None, ""):
            nba_id = str(nba_id)
            if nba_id not in people:
                nba_id = None
        else:
            nba_id = None
        if nba_id is None:
            # Defensively accept a verified person record carrying the Sleeper
            # id when callers did not supply the reverse map.
            for candidate_id, person in people.items():
                if (isinstance(person, dict)
                        and str(person.get("sleeperId") or "") == sleeper_key):
                    nba_id = str(candidate_id)
                    break
        if nba_id is None:
            counts["unmappedPlayers"] += 1
            reason_counts["unmapped_player"] += 1
            entries.append({
                "sleeperId": sleeper_key,
                "playerId": None,
                "team": entry.get("team") or entry.get("team_abbr"),
                "injury_status": entry.get("injury_status"),
                "status": entry.get("status"),
                "primaryUsable": False,
                "reason": "unmapped_player",
                "observedAt": observed_iso,
                "source": SLEEPER_INJURY_SOURCE,
            })
            continue
        matched_count += 1
        person = people.get(nba_id) if isinstance(people.get(nba_id), dict) else {}
        raw_injury_present = "injury_status" in entry
        raw_injury = entry.get("injury_status")
        raw_roster_status = entry.get("status")
        if raw_injury_present:
            normalized, gating, recognized = normalize_sleeper_injury_status(
                raw_injury)
        else:
            normalized, gating, recognized = (
                SLEEPER_MISSING_FIELD_STATUS, False, False)
        raw_team = entry.get("team")
        if raw_team in (None, ""):
            raw_team = entry.get("team_abbr")
        person_team = person.get("team")
        team = person_team or raw_team
        reasons = []
        if not has_injury_field and players:
            usable = False
            reasons.append("payload_missing_injury_status_field")
        elif not raw_injury_present:
            usable = False
            reasons.append("missing_injury_status_field")
        elif not recognized:
            usable = False
            reasons.append(
                "unknown_injury_status"
                if raw_injury not in (None, "") else "invalid_injury_status")
        else:
            usable = True
        if not raw_injury_present:
            primary_status = SLEEPER_MISSING_FIELD_STATUS
        elif not recognized:
            primary_status = SLEEPER_UNKNOWN_STATUS
        else:
            primary_status = normalized
        if person_team not in (None, "") and raw_team not in (None, ""):
            if str(person_team).strip().upper() != str(raw_team).strip().upper():
                usable = False
                reasons.append("team_mapping_conflict")
        if team in (None, ""):
            usable = False
            reasons.append("no_team")
        if entry.get("active") is False:
            usable = False
            reasons.append("inactive_or_off_roster")
        news_iso, news_problem = _sleeper_news_updated(
            entry.get("news_updated"))
        if news_problem == "malformed":
            reasons.append("news_updated_malformed")
            counts["news_updated_malformed"] += 1
        elif news_problem == "missing":
            reasons.append("news_updated_missing")
            counts["news_updated_missing"] += 1
        if news_iso is not None and cutoff_dt is not None:
            try:
                news_dt = _report_published_at(news_iso)
            except (TypeError, ValueError):
                news_dt = None
            if (news_dt is not None and news_dt > cutoff_dt):
                usable = False
                reasons.append("news_updated_after_cutoff")
        row = {
            "schemaVersion": SLEEPER_INJURY_SCHEMA_VERSION,
            "source": SLEEPER_INJURY_SOURCE,
            "sleeperId": sleeper_key,
            "playerId": nba_id,
            "team": team,
            "teamAbbreviation": team,
            "teamSource": person.get("teamSource"),
            "injury_status": raw_injury if raw_injury_present else None,
            "injuryStatusRaw": raw_injury if raw_injury_present else None,
            "injuryStatusFieldPresent": raw_injury_present,
            "status": raw_roster_status,
            "rosterStatus": raw_roster_status,
            "normalizedStatus": primary_status,
            "injuryStatusNormalized": primary_status,
            "gating": bool(recognized and gating),
            "primaryUsable": bool(usable),
            "reason": None if usable else (reasons[0] if reasons else "ineligible"),
            "diagnostics": list(dict.fromkeys(reasons)),
            "injury_body_part": entry.get("injury_body_part"),
            "injury_notes": entry.get("injury_notes"),
            "injury_start_date": entry.get("injury_start_date"),
            "practice_participation": entry.get("practice_participation"),
            "practice_description": entry.get("practice_description"),
            "news_updated": news_iso,
            "newsUpdated": news_iso,
            "newsUpdatedRaw": entry.get("news_updated"),
            "newsUpdatedStatus": news_problem or "valid",
            "depth_chart_order": entry.get("depth_chart_order"),
            "depth_chart_position": entry.get("depth_chart_position"),
            "depthChartOrder": entry.get("depth_chart_order"),
            "depthChartPosition": entry.get("depth_chart_position"),
            "observedAt": observed_iso,
        }
        entries.append(row)
        if primary_status in SLEEPER_GATING_STATUSES:
            status_counts["gating"] += 1
        elif primary_status in SLEEPER_NON_GATING_STATUSES:
            status_counts["nonGating"] += 1
        elif primary_status == SLEEPER_NO_DESIGNATION_STATUS:
            status_counts["noDesignation"] += 1
        elif primary_status == SLEEPER_MISSING_FIELD_STATUS:
            status_counts["missingField"] += 1
        else:
            status_counts["unknown"] += 1
        if row["reason"]:
            reason_counts[row["reason"]] += 1
        if usable:
            rows_by_nba[nba_id].append(row)
    mapped_players = {}
    duplicate_ids = []
    for nba_id, rows in sorted(rows_by_nba.items()):
        if len(rows) == 1:
            mapped_players[nba_id] = rows[0]
        else:
            duplicate_ids.append(nba_id)
            for row in rows:
                row["primaryUsable"] = False
                row["reason"] = "ambiguous_sleeper_mapping"
                row["diagnostics"] = sorted(set(
                    row.get("diagnostics") or []) | {"ambiguous_sleeper_mapping"})
                reason_counts["ambiguous_sleeper_mapping"] += 1
    players_sha = None
    try:
        players_canonical = json.dumps(
            mapped_players, sort_keys=True, separators=(",", ":"),
            ensure_ascii=False, default=str)
        players_sha = hashlib.sha256(
            players_canonical.encode("utf-8")).hexdigest()
    except (TypeError, ValueError):
        players_sha = None
    diagnostics = {
        "fresh": True,
        "playerCount": len(players),
        "matchedPlayerCount": matched_count,
        "usablePlayerCount": len(mapped_players),
        "unmappedPlayers": counts.get("unmappedPlayers", 0),
        "malformedEntries": counts.get("malformedEntries", 0),
        "ambiguousMappings": sorted(duplicate_ids),
        "hasInjuryStatusField": bool(has_injury_field),
        "statusCounts": dict(sorted(status_counts.items())),
        "reasonCounts": dict(sorted(reason_counts.items())),
        "newsUpdatedMalformed": counts.get("news_updated_malformed", 0),
        "newsUpdatedMissing": counts.get("news_updated_missing", 0),
        "emptyPayload": len(players) == 0,
    }
    result.update({
        "usable": bool(
            not (players and not has_injury_field)
            and result["status"] == "available"),
        "available": bool(
            not (players and not has_injury_field)
            and result["status"] == "available"),
        "matchedPlayerCount": matched_count,
        "players": mapped_players,
        "entries": entries,
        "playersSha256": players_sha,
        "diagnostics": diagnostics,
    })
    if players and not has_injury_field:
        result["usable"] = False
        result["available"] = False
    return result


@contextmanager
def archive_files(season, supplied):
    if supplied is not None:
        paths = {table: supplied / f"fantasy-{table}-{season}.parquet" for table in TABLES}
        yield {table: path for table, path in paths.items() if path.is_file()}
        return
    with tempfile.TemporaryDirectory(prefix="fantasy-nba-") as tmp:
        paths = {}
        for table in TABLES:
            path = Path(tmp) / f"{table}.parquet"
            try:
                path.write_bytes(http_bytes(f"{ARCHIVE}/{table}/season={season}/data.parquet"))
                paths[table] = path
            except (OSError, ValueError):
                if table == "player_game_logs":
                    raise
        yield paths


def split_stint(start, end, periods):
    for period in range(1, periods + 1):
        first = 720 * (period - 1) if period <= 4 else 2880 + 300 * (period - 5)
        yield max(0, min(end, first + (720 if period <= 4 else 300)) - max(start, first))


def period_count_credit(events, key, period, action, description, teammates):
    """Read explicit archive credits; ambiguous names never get a guessed assist."""
    if action == "rebound" and (rebound := REBOUND_TOTALS.search(description)):
        totals = tuple(map(int, rebound.groups()))
        by_period = events[key]
        previous = tuple(sum(counts[stat] for counts in by_period.values()) for stat in ("oreb", "dreb"))
        delta = tuple(total - prior for total, prior in zip(totals, previous))
        if delta in ((1, 0), (0, 1)):
            by_period[period]["oreb" if delta[0] else "dreb"] += 1
        else:
            # An out-of-order or missing credit invalidates both rebound splits.
            by_period[period]["invalidRebounds"] += 1
    elif action == "turnover":
        events[key][period]["tov"] += 1
    elif action == "made shot" and (assist := ASSIST.search(description)):
        matches = teammates.get(norm(assist[1]), ())
        if len(matches) == 1 and matches[0] != key[1]:
            events[key[0], matches[0]][period]["ast"] += 1
    elif not action and (credit := DEFENSIVE_CREDIT.search(description)):
        events[key][period][{"steal": "stl", "block": "blk"}[credit[1].lower()]] += 1


DISCIPLINE_EVIDENCE_VERSION = "discipline-evidence-1"

DISCIPLINE_REQUIRED_EVENT_COLUMNS = (

    "game_id", "person_id", "period", "action_type", "sub_type",

    "shot_value", "is_field_goal", "shot_result", "pts", "description",

    "time", "home_score", "away_score", "matches_box_score",

    "home_team_id", "away_team_id",

)

DISCIPLINE_ACTION_IDENTITY_COLUMNS = ("action_id", "action_number")

DISCIPLINE_AMBIGUOUS_TECHNICAL_SUBTYPES = frozenset({

    "double technical", "hanging technical", "non-unsportsmanlike technical",

})





def _clean_identifier(value):

    if value is None or isinstance(value, bool):

        return None

    text = str(value).strip()

    if not text or text.lower() in {"none", "nan"}:

        return None

    return text





def _discipline_event_identity(row):

    """Canonical source action identity, preferring ``action_id``."""

    for field in DISCIPLINE_ACTION_IDENTITY_COLUMNS:

        value = row.get(field)

        if value is None or isinstance(value, bool):

            continue

        if isinstance(value, float):

            if not math.isfinite(value):

                continue

            if value.is_integer():

                return field, int(value)

            return field, str(value)

        if isinstance(value, int):

            return field, value

        text = str(value).strip()

        if not text:

            continue

        try:

            return field, int(text)

        except (TypeError, ValueError, OverflowError):

            return field, text

    return None





def _discipline_event_fingerprint(row, normalized_period):

    payload = []

    for key in sorted(row):

        value = row.get(key)

        if key == "period" and normalized_period is not None:

            value = normalized_period

        payload.append([key, value])

    try:

        encoded = json.dumps(payload, sort_keys=True, separators=(",", ":"),

                             default=str)

    except Exception:

        encoded = repr(payload)

    return hashlib.sha256(encoded.encode()).hexdigest()







def load_archive(paths, cutoff, same_day_finals=(), *, return_evidence=False,
                 return_diagnostics=False):
    """Normalize public Parquet tables and reconcile period stats to player totals.

    Raw archive identity, date, minutes, flag and count evidence is validated
    before coercion, cutoff filtering, duplicate-key formation or team pairing.
    Malformed unique rows raise ``SourceValidationError`` (an
    ``ImportUnitError``) with the partition, row location and field, so the
    caller's atomic import policy rolls the partition back instead of
    publishing coerced evidence.

    D34: rows are grouped by canonical identity (Parquet row order is never
    revision evidence).  Exact duplicate rows collapse; malformed duplicates
    and conflicting duplicate player/team rows or conflicting game dates are
    withheld from accepted evidence and reported in deterministic diagnostics
    instead of selecting by row order.

    When ``return_evidence`` is true a fourth value is returned: compact,
    versioned per-game closing extraction evidence (including rejected and
    incomplete games).  When ``return_diagnostics`` is also true a final value
    is appended with deterministic rejected-key/game diagnostics and separate
    provider-file fingerprints (never used as revision evidence).  Raw
    event/rotation rows are never retained.
    """
    import pyarrow.parquet as pq

    def stream(table, columns, *, optional=()):
        if table not in paths:
            return
        parquet = pq.ParquetFile(paths[table])
        available = set(parquet.schema_arrow.names)
        missing_required = [column for column in columns
                            if column not in available and column not in optional]
        if missing_required:
            raise SourceValidationError(
                "missing_archive_column",
                f"Archive table {table} is missing required column(s): "
                + ", ".join(missing_required),
                details={"partition": table, "table": table,
                         "missingColumns": missing_required,
                         "availableColumns": sorted(available)})
        row_index = 0
        selected = [column for column in columns if column in available]
        for batch in parquet.iter_batches(columns=selected,
                                          batch_size=24_000):
            for row in batch.to_pylist():
                for column in optional:
                    row.setdefault(column, None)
                yield row_index, row
                row_index += 1

    limit = cutoff.astimezone(ET).date().isoformat()
    player_columns = ["game_id", "player_id", "team_id", "game_date", "opp_team_id",
                      "min", *BOX_ALIASES]
    team_columns = ["game_id", "team_id", "opp_team_id", "game_date", "pace",
                    "off_rating", "def_rating", "poss", "fga", "fgm", "fta", "tov"]

    def eligible_day(day, game):
        return bool(day) and (day < limit or (day == limit and game in same_day_finals))

    # Collect raw rows keyed by canonical identity before any per-row cutoff
    # filtering, so a game-date conflict straddling the cutoff cannot be
    # hidden by dropping the later row.  The source supplies no verified
    # revision order; Parquet row/file order is never revision evidence.
    raw_player_groups = defaultdict(list)
    raw_team_groups = defaultdict(list)
    player_dates = defaultdict(set)
    team_dates = defaultdict(set)
    for row_index, r in stream("player_game_logs", player_columns):
        game_raw = r.get("game_id")
        game = _canonical_archive_id(game_raw)
        if game is None:
            game = "__invalid_game_id__" + _canonical_json(
                [type(game_raw).__name__, repr(game_raw)])
        elif not game.startswith("002"):
            continue
        player = _canonical_archive_id(r.get("player_id"))
        player_key = (player if player is not None else
                      "__invalid_player_id__" + _canonical_json(
                          [type(r.get("player_id")).__name__, repr(r.get("player_id"))]))
        day = None
        date_error = None
        try:
            day = _require_date(r.get("game_date"), "player_game_logs",
                                row_index, "game_date")
        except SourceValidationError as error:
            date_error = error
        raw_player_groups[(game, player_key)].append(
            (r, day, date_error, row_index))
        if day is not None:
            player_dates[game].add(day)
    for row_index, r in stream("team_game_logs", team_columns):
        game_raw = r.get("game_id")
        game = _canonical_archive_id(game_raw)
        if game is None:
            game = "__invalid_game_id__" + _canonical_json(
                [type(game_raw).__name__, repr(game_raw)])
        elif not game.startswith("002"):
            continue
        team = _canonical_archive_id(r.get("team_id"))
        team_key = (team if team is not None else
                    "__invalid_team_id__" + _canonical_json(
                        [type(r.get("team_id")).__name__, repr(r.get("team_id"))]))
        day = None
        date_error = None
        try:
            day = _require_date(r.get("game_date"), "team_game_logs",
                                row_index, "game_date")
        except SourceValidationError as error:
            date_error = error
        raw_team_groups[(game, team_key)].append(
            (r, day, date_error, row_index))
        if day is not None:
            team_dates[game].add(day)

    rejected_diagnostics = []
    blocked_games = set()
    withheld_closing_games = set()
    game_date_conflict_games = set()
    rejected_player_keys = set()
    rejected_team_keys = set()
    eligible_games = set()
    all_games = sorted({key[0] for key in raw_player_groups} |
                       {key[0] for key in raw_team_groups})
    for game in all_games:
        days = player_dates.get(game, set()) | team_dates.get(game, set())
        if not days:
            continue
        if not any(eligible_day(day, game) for day in days):
            continue
        if len(days) > 1:
            partitions = []
            if player_dates.get(game):
                partitions.append("player_game_logs")
            if team_dates.get(game):
                partitions.append("team_game_logs")
            rejected_diagnostics.append({
                "code": "conflicting_archive_game_date",
                "partition": ("player_game_logs" if "player_game_logs" in partitions
                              else "team_game_logs"),
                "partitions": partitions,
                "game": game,
                "dates": sorted(days),
                "playerDates": sorted(player_dates.get(game, set())),
                "teamDates": sorted(team_dates.get(game, set())),
            })
            blocked_games.add(game)
            withheld_closing_games.add(game)
            game_date_conflict_games.add(game)
            continue
        eligible_games.add(game)

    rows = {}
    sorted_player_keys = sorted(raw_player_groups,
                                key=lambda key: (str(key[0]), str(key[1])))
    for key in sorted_player_keys:
        game, player = key
        records = raw_player_groups[key]
        if game in game_date_conflict_games:
            continue
        if game not in eligible_games:
            if len(records) == 1 and records[0][2] is not None:
                raise records[0][2]
            continue
        strict = len(records) == 1
        normalized = []
        failures = []
        for raw, day, date_error, row_index in records:
            row, failure = _normalize_archive_player_row(
                raw, day, date_error, strict=strict, row_index=row_index)
            if row is not None:
                normalized.append(row)
            if failure is not None:
                failures.append(failure)
        if failures:
            if not strict:
                fields = sorted({field for failure in failures
                                 for field in failure["fields"]})
                rejected_diagnostics.append({
                    "code": "malformed_archive_player_row",
                    "partition": "player_game_logs",
                    "game": game, "player": player,
                    "duplicate": True,
                    "fields": fields,
                    "reasons": sorted({failure["reason"] for failure in failures}),
                })
                blocked_games.add(game)
                withheld_closing_games.add(game)
                rejected_player_keys.add(key)
            continue
        if not normalized:
            continue
        if len(normalized) == 1:
            rows[key] = normalized[0]
            continue
        evidences = [_player_row_evidence(row) for row in normalized]
        if len({_canonical_json(evidence) for evidence in evidences}) == 1:
            rows[key] = min(normalized, key=_canonical_json)
            continue
        fields = _differing_fields(evidences)
        rejected_diagnostics.append({
            "code": "conflicting_archive_player_rows",
            "partition": "player_game_logs",
            "game": game, "player": player,
            "fields": fields,
            "values": _disputed_values(normalized, fields),
            "copies": len(records),
        })
        blocked_games.add(game)
        withheld_closing_games.add(game)
        rejected_player_keys.add(key)

    game_dates = {}
    for (game, _player), row in rows.items():
        game_dates.setdefault(game, row["date"])

    teams = {}
    sorted_team_keys = sorted(raw_team_groups,
                              key=lambda key: (str(key[0]), str(key[1])))
    for key in sorted_team_keys:
        game, team = key
        records = raw_team_groups[key]
        if game in game_date_conflict_games:
            continue
        if game not in eligible_games:
            if len(records) == 1 and records[0][2] is not None:
                raise records[0][2]
            continue
        strict = len(records) == 1
        normalized = []
        failures = []
        for raw, day, date_error, row_index in records:
            row, failure = _normalize_archive_team_row(
                raw, day, date_error, strict=strict, row_index=row_index)
            if row is not None:
                normalized.append(row)
            if failure is not None:
                failures.append(failure)
        if failures:
            if not strict:
                fields = sorted({field for failure in failures
                                 for field in failure["fields"]})
                rejected_diagnostics.append({
                    "code": "malformed_archive_team_row",
                    "partition": "team_game_logs",
                    "game": game, "team": team,
                    "duplicate": True,
                    "fields": fields,
                    "reasons": sorted({failure["reason"] for failure in failures}),
                })
                blocked_games.add(game)
                rejected_team_keys.add(key)
            continue
        if not normalized:
            continue
        if len(normalized) == 1:
            teams[key] = normalized[0]
            continue
        evidences = [_team_row_evidence(row) for row in normalized]
        if len({_canonical_json(evidence) for evidence in evidences}) == 1:
            teams[key] = min(normalized, key=_canonical_json)
            continue
        fields = _differing_fields(evidences)
        rejected_diagnostics.append({
            "code": "conflicting_archive_team_rows",
            "partition": "team_game_logs",
            "game": game, "team": team,
            "fields": fields,
            "values": _disputed_values(normalized, fields),
            "copies": len(records),
        })
        blocked_games.add(game)
        rejected_team_keys.add(key)

    compact_teams = []
    for (game, team), own in sorted(teams.items(),
                                    key=lambda item: (str(item[0][0]), str(item[0][1]))):
        opponent = own.get("opponent")
        if not opponent or opponent == team:
            rejected_diagnostics.append({
                "code": "opponent_not_reciprocal",
                "partition": "team_game_logs",
                "game": game, "team": team, "opponent": opponent,
            })
            blocked_games.add(game)
            continue
        paired = teams.get((game, opponent))
        if paired is None:
            continue
        if paired.get("opponent") != team:
            rejected_diagnostics.append({
                "code": "opponent_not_reciprocal",
                "partition": "team_game_logs",
                "game": game, "team": team, "opponent": opponent,
                "opponentOpponent": paired.get("opponent"),
            })
            blocked_games.add(game)
            continue
        if paired.get("date") != own.get("date"):
            rejected_diagnostics.append({
                "code": "team_pair_date_mismatch",
                "partition": "team_game_logs",
                "game": game, "team": team, "opponent": opponent,
                "dates": sorted({str(own.get("date")), str(paired.get("date"))}),
            })
            blocked_games.add(game)
            continue
        compact_teams.append({"game": game, "date": own["date"], "team": team,
                              "pace": own["pace"], "off_rating": own["off_rating"],
                              "def_rating": own["def_rating"],
                              "opp_tov_per100": 100 * paired["tov"] / paired["poss"],
                              "opp_misses_per100": 100 * (paired["fga"] - paired["fgm"]) / paired["poss"],
                              "opp_fta_per100": 100 * paired["fta"] / paired["poss"]})

    periods = defaultdict(lambda: 4)
    shot_stats = {}
    period_counts = defaultdict(lambda: defaultdict(lambda: defaultdict(int)))
    try:
        names = player_directory() if "game_events" in paths else {}
    except (OSError, ValueError):
        names = {}
    team_aliases = defaultdict(lambda: defaultdict(list))
    for (game, pid), row in rows.items():
        parts = names.get(pid, "").split()
        aliases = {norm(" ".join(parts[i:])) for i in range(len(parts))}
        if parts and parts[-1] in {"Jr.", "Sr.", "II", "III", "IV"}:
            parts.pop()
            aliases.update(norm(" ".join(parts[i:])) for i in range(len(parts)))
        for alias in aliases:
            team_aliases[game, row["team"]][alias].append(pid)
    event_path = paths.get("game_events")
    event_schema_columns = set()
    if event_path is not None:
        try:
            event_schema_columns = set(
                pq.ParquetFile(event_path).schema_arrow.names)
        except Exception:
            event_schema_columns = set()
    event_missing_columns = [
        column for column in DISCIPLINE_REQUIRED_EVENT_COLUMNS
        if column not in event_schema_columns]
    if not any(column in event_schema_columns
               for column in DISCIPLINE_ACTION_IDENTITY_COLUMNS):
        event_missing_columns.append("action_id|action_number")

    has_events = set()
    event_counts = defaultdict(int)
    duplicate_events_ignored = defaultdict(int)
    game_identities = defaultdict(dict)
    game_conflicts = defaultdict(set)
    game_invalid_periods = defaultdict(set)
    game_missing_event_teams = set()
    game_foul_reasons = defaultdict(set)
    game_foul_events = defaultdict(list)
    closing_accumulator = closing_features.ClosingAccumulator()
    for _row_index, r in stream("game_events", ["game_id", "person_id", "period", "action_type", "sub_type",
                                    "shot_value", "is_field_goal", "shot_result", "pts", "description",
                                    "time", "home_score", "away_score", "action_number",
                                    "matches_box_score", "action_id", "home_team_id", "away_team_id",
                                    "team_id", "event_team_id", "actor_team_id",
                                    "player_team_id", "person_team_id"],
                                    optional={"person_id", "period", "action_type", "sub_type",
                                              "shot_value", "is_field_goal", "shot_result",
                                              "pts", "description", "time", "home_score",
                                              "away_score", "action_number", "matches_box_score",
                                              "action_id", "home_team_id", "away_team_id",
                                              "team_id", "event_team_id", "actor_team_id",
                                              "player_team_id", "person_team_id"}):
        game, pid = r["game_id"], r["person_id"]
        key = (game, pid)
        if game not in game_dates:
            continue
        period, period_reason = closing_features.normalize_period(r.get("period"))
        identity = _discipline_event_identity(r)
        fingerprint = _discipline_event_fingerprint(r, period)
        if identity is not None:
            seen = game_identities[game].get(identity)
            if seen is None:
                game_identities[game][identity] = fingerprint
            elif seen == fingerprint:
                # Exact repeated delivery of the same source action is
                # idempotent: count it once and do not double-feed it into
                # period or closing extraction.
                duplicate_events_ignored[game] += 1
                continue
            else:
                # Conflicting content under one source action identity is
                # order-independent: withhold discipline authority.
                game_conflicts[game].add(identity)
                game_foul_reasons[game].add("conflicting_action_identity")
        event_row = dict(r)
        if period is not None:
            event_row["period"] = period
        closing_accumulator.add(event_row)
        has_events.add(game)
        event_counts[game] += 1
        home_team = _clean_identifier(r.get("home_team_id"))
        away_team = _clean_identifier(r.get("away_team_id"))
        if not home_team or not away_team or home_team == away_team:
            game_missing_event_teams.add(game)
        if period is None:
            game_invalid_periods[game].add(period_reason or "invalid_period")
            continue
        periods[game] = max(periods[game], period)
        action = (r["action_type"] or "").strip().lower()
        subtype = (r["sub_type"] or "").strip().lower()
        description = r["description"] or ""
        if action == "foul":
            foul_reason = None
            foul_kind = None
            if subtype.startswith("flagrant"):
                foul_kind = "flagrant"
            elif subtype == "technical":
                if "t.foul" in description.lower():
                    foul_kind = "technical"
                else:
                    foul_reason = "ambiguous_technical_foul"
            elif subtype in DISCIPLINE_AMBIGUOUS_TECHNICAL_SUBTYPES:
                foul_reason = "ambiguous_technical_foul"
            if foul_reason:
                game_foul_reasons[game].add(foul_reason)
            elif foul_kind:
                event_team = r.get("team_id")
                if event_team is None:
                    event_team = r.get("event_team_id")
                actor_team = None
                for column in ("actor_team_id", "player_team_id",
                               "person_team_id"):
                    if r.get(column) is not None:
                        actor_team = r.get(column)
                        break
                game_foul_events[game].append({
                    "player": None if pid is None else str(pid),
                    "kind": foul_kind,
                    "identity": identity,
                    "eventTeam": event_team,
                    "actorTeam": actor_team,
                    "homeTeam": r.get("home_team_id"),
                    "awayTeam": r.get("away_team_id"),
                })
        if key not in rows:
            continue
        period_count_credit(period_counts, key, period, action, description,
                            team_aliases[game, rows[key]["team"]])
        shot = 2 if action == "free throw" else (
            {2: 0, 3: 1}.get(r["shot_value"]) if r["is_field_goal"] else None)
        if shot is None:
            continue
        by_period = shot_stats.setdefault(key, defaultdict(lambda: [[0, 0, 0], [0, 0, 0]]))
        by_period[period][0][shot] += 1
        by_period[period][1][shot] += int((r["shot_result"] or "").lower() == "made")

    stints = defaultdict(list)
    for _row_index, r in stream("game_rotations", ["game_id", "player_id", "in_time", "out_time", "matches_box_score"]):
        key = (r["game_id"], r["player_id"])
        if key in rows:
            stints[key].append((r["in_time"], r["out_time"], r["matches_box_score"]))

    valid_stints = {}
    for key, row in rows.items():
        game, player = key
        intervals = stints.get(key, ())
        integrity = closing_accumulator.period_integrity_reasons(game)
        ordered, reason = closing_features.validate_stints(intervals, row.get("min"))
        if reason:
            closing_accumulator.note_rejection(game, player, reason)
            # Closing validation is strict, but reconciled quarter/box data
            # must survive a closing-only failure. Derive period blocks from
            # structurally valid, box-duration-matching stints; the period
            # checks below still require shots/minutes to match the box.
            ordered, structural_reason = closing_features.validate_stints(
                intervals, row.get("min"), require_reconciled=False)
            if ordered is None:
                failure = structural_reason or reason
                status = "missing" if failure == "missing_rotation_stints" else "rejected"
                row["periodEvidence"] = {
                    "featureVersion": period_features.PERIOD_FEATURE_VERSION,
                    "source": period_features.PERIOD_SOURCE,
                    "quarter": {"status": status, "reasons": [failure]},
                    "periodCounts": {"status": status, "stats": [],
                                     "reasons": [failure]},
                }
                continue
        else:
            valid_stints[key] = ordered
        seconds = [0.] * periods[game]
        if len(seconds) < 4:
            seconds.extend([0.] * (4 - len(seconds)))
        for start, end in ordered:
            for period, duration in enumerate(split_stint(start, end, len(seconds))):
                seconds[period] += duration
        shots = shot_stats.get(key, {})

        def _cells(index):
            attempts, makes = shots.get(index + 1, [[0, 0, 0], [0, 0, 0]])
            return {"seconds": round(seconds[index], 1),
                    "attempts": list(attempts), "makes": list(makes)}

        raw_cells = [_cells(index) for index in range(len(seconds))]
        overtime = raw_cells[4:]
        quarter_candidate = raw_cells[:4] + [{
            "seconds": round(sum(cell["seconds"] for cell in overtime), 1),
            "attempts": [sum(cell["attempts"][i] for cell in overtime) for i in range(3)],
            "makes": [sum(cell["makes"][i] for cell in overtime) for i in range(3)],
        }]

        if game in has_events:
            quarter_valid, quarter_reason = period_features.validate_quarter(
                row, quarter_candidate)
            if not quarter_valid and quarter_reason in {
                    "quarter_shot_totals_mismatch", "quarter_makes_exceed_attempts"}:
                closing_accumulator.note_rejection(
                    game, player, "quarter_shot_totals_mismatch")
        else:
            # With no event stream there is no quarter breakdown to compare;
            # report missing events rather than a false shooting mismatch.
            quarter_valid, quarter_reason = False, None
        quarter_reasons = list(integrity)
        if game not in has_events and "missing_events" not in quarter_reasons:
            quarter_reasons.append("missing_events")
        if not quarter_valid and quarter_reason:
            quarter_reasons.append(quarter_reason)
        quarter_reasons = sorted(set(quarter_reasons))
        if not quarter_reasons:
            quarter_status = "verified"
            row["quarter"] = quarter_candidate
        elif all(reason in {"missing_events", "missing_period_4"}
                 for reason in quarter_reasons):
            quarter_status = "missing"
        else:
            quarter_status = "rejected"

        credits = period_counts.get(key, {})
        invalid_rebounds = any(counts.get("invalidRebounds")
                               for counts in credits.values())
        if game not in has_events:
            counts_group = {"status": "missing", "stats": [],
                            "reasons": ["missing_events"]}
        elif integrity:
            missing_only = all(value in {"missing_events", "missing_period_4"}
                               for value in integrity)
            counts_group = {
                "status": "missing" if missing_only else "rejected",
                "stats": [], "reasons": list(integrity),
            }
        else:
            verified_counts = {}
            stat_reasons = {}
            for stat in PERIOD_COUNTS:
                values = [credits.get(index + 1, {}).get(stat, 0)
                          for index in range(len(seconds))]
                if invalid_rebounds and stat in {"oreb", "dreb"}:
                    stat_reasons[stat] = "invalid_rebound_credit"
                    continue
                box_value = row.get(stat)
                if not isinstance(box_value, (int, float)) or isinstance(box_value, bool) \
                        or box_value < 0:
                    stat_reasons[stat] = "invalid_box_stat"
                    continue
                if int(box_value) != sum(values):
                    stat_reasons[stat] = "period_count_total_mismatch"
                    continue
                if not all(not value or exposure > 0
                           for value, exposure in zip(values, seconds)):
                    stat_reasons[stat] = "period_count_without_exposure"
                    continue
                verified_counts[stat] = values[:4] + [sum(values[4:])]
            if verified_counts:
                row["periodCounts"] = {
                    stat: verified_counts[stat] for stat in PERIOD_COUNTS
                    if stat in verified_counts}
            if len(verified_counts) == len(PERIOD_COUNTS):
                counts_status = "verified"
            elif verified_counts:
                counts_status = "partial"
            else:
                counts_status = "rejected"
            counts_group = {
                "status": counts_status,
                "stats": [stat for stat in PERIOD_COUNTS if stat in verified_counts],
            }
            if stat_reasons:
                counts_group["statReasons"] = {
                    stat: stat_reasons[stat] for stat in PERIOD_COUNTS
                    if stat in stat_reasons}

        quarter_group = {"status": quarter_status}
        if quarter_reasons:
            quarter_group["reasons"] = quarter_reasons
        row["periodEvidence"] = {
            "featureVersion": period_features.PERIOD_FEATURE_VERSION,
            "source": period_features.PERIOD_SOURCE,
            "quarter": quarter_group,
            "periodCounts": counts_group,
        }

    # Reconcile full-game event totals/players/periods against the box rows
    # before attaching any closing feature, so a bad event stream cannot
    # silently produce a reconciled feature.
    closing_accumulator.reconcile_box(rows.values())

    # Explicit source-backed discipline decision.  Event presence or quarter
    # shooting agreement alone never certifies zero technical/flagrant fouls;
    # positive completeness requires schema validity, structural/period
    # integrity, source reconciliation, full box/score/shooting agreement and
    # all per-player period-count groups verified, plus unambiguous action and
    # team attribution for every discipline event.
    rows_by_game = defaultdict(list)
    for (game, _player), row in rows.items():
        rows_by_game[game].append(row)
    for game, game_rows in rows_by_game.items():
        feed_reasons = set()
        if event_path is None or game not in has_events:
            feed_reasons.add("missing_events")
        if event_path is not None and event_missing_columns:
            feed_reasons.add("missing_event_schema")
        if game in game_missing_event_teams:
            feed_reasons.add("missing_event_teams")
        feed_reasons.update(game_invalid_periods.get(game, ()))
        feed_reasons.update(closing_accumulator.completeness_reasons(game))
        # Event-credited non-shot period counts must reconcile to the box for
        # every played row.  This is independent of rotation/exposure
        # availability and is required before zero discipline can be verified.
        count_reasons = set()
        max_period = max(4, int(periods.get(game, 4)))
        for row in game_rows:
            key = (game, row.get("player"))
            credits = period_counts.get(key, {})
            if any(counts.get("invalidRebounds")
                   for counts in credits.values()):
                count_reasons.add("invalid_rebound_credit")
            for stat in PERIOD_COUNTS:
                box_value = row.get(stat)
                if (not isinstance(box_value, (int, float))
                        or isinstance(box_value, bool) or box_value < 0):
                    count_reasons.add("invalid_box_stat")
                    continue
                values = [credits.get(index + 1, {}).get(stat, 0)
                          for index in range(max_period)]
                if int(box_value) != sum(values):
                    count_reasons.add("period_count_total_mismatch")
        feed_reasons.update(count_reasons)

        foul_reasons = set(game_foul_reasons.get(game, ()))
        resolved_fouls = []
        for foul in game_foul_events.get(game, ()):
            identity = foul.get("identity")
            if identity is None:
                foul_reasons.add("missing_action_identity")
                continue
            if identity in game_conflicts.get(game, set()):
                foul_reasons.add("conflicting_action_identity")
                continue
            player = _clean_identifier(foul.get("player"))
            if not player:
                foul_reasons.add("missing_actor_attribution")
                continue
            row = rows.get((game, player))
            if row is None:
                foul_reasons.add("unknown_actor_attribution")
                continue
            box_team = _clean_identifier(row.get("team"))
            home_team = _clean_identifier(foul.get("homeTeam"))
            away_team = _clean_identifier(foul.get("awayTeam"))
            if not box_team or box_team not in {home_team, away_team}:
                foul_reasons.add("missing_team_attribution")
                continue
            # Event-side team (``team_id``) and explicit actor-team
            # (``actor_team_id``) are distinct semantics when both exist.
            event_team = _clean_identifier(foul.get("eventTeam"))
            actor_team = _clean_identifier(foul.get("actorTeam"))
            if ((event_team is not None and event_team != box_team)
                    or (actor_team is not None and actor_team != box_team)
                    or (event_team is not None and actor_team is not None
                        and event_team != actor_team)):
                foul_reasons.add("team_attribution_mismatch")
                continue
            resolved_fouls.append((row, foul.get("kind")))

        reasons = sorted(feed_reasons | foul_reasons)
        verified = not reasons and game in has_events
        evidence = {
            "version": DISCIPLINE_EVIDENCE_VERSION,
            "status": "verified" if verified else "unverified",
            "verified": verified,
            "reasons": reasons,
            "feedReasons": sorted(feed_reasons),
            "attributionReasons": sorted(foul_reasons),
            "eventCount": int(event_counts.get(game, 0)),
            "duplicateEventsIgnored": int(duplicate_events_ignored.get(game, 0)),
            "conflictingActionIdentities": len(game_conflicts.get(game, ())),
            "schemaComplete": bool(
                event_path is not None and not event_missing_columns),
            "missingColumns": list(event_missing_columns),
            "boxEvidenceRetained": True,
        }
        for row, kind in resolved_fouls:
            if kind == "flagrant":
                row["ff"] = int(row.get("ff") or 0) + 1
            elif kind == "technical":
                row["tf"] = int(row.get("tf") or 0) + 1
        for row in game_rows:
            row["disciplineVerified"] = verified
            row["disciplineReason"] = reasons[0] if reasons else None
            row["disciplineEvidence"] = {
                **evidence,
                "reasons": list(reasons),
                "feedReasons": list(evidence["feedReasons"]),
                "attributionReasons": list(evidence["attributionReasons"]),
                "missingColumns": list(evidence["missingColumns"]),
            }

    for key in valid_stints:
        if key[0] in withheld_closing_games:
            continue
        row = rows[key]
        if "quarter" not in row:
            continue
        closing_feature = closing_accumulator.feature(row, valid_stints[key])
        if closing_feature is not None:
            row["closing"] = closing_feature

    status_partition = "player_game_status"
    status_rows = []
    for row_index, r in stream(
            "player_game_status",
            ["game_id", "player_id", "team_id", "played", "starter", "status",
             "reason", "in_box_score"]):
        status_rows.append({
            "rowIndex": row_index,
            "game": _require_identifier(r.get("game_id"), status_partition, row_index, "game_id"),
            "player": _require_identifier(r.get("player_id"), status_partition, row_index, "player_id"),
            "team": _require_identifier(r.get("team_id"), status_partition, row_index, "team_id"),
            "played": _archive_typed_flag(r.get("played"), status_partition, row_index, "played"),
            "in_box_score": _archive_typed_flag(r.get("in_box_score"), status_partition, row_index, "in_box_score"),
            "starter": _archive_typed_flag(r.get("starter"), status_partition, row_index, "starter", optional=True),
            "status": r.get("status"),
            "reason": r.get("reason"),
        })
    statuses_by_key = defaultdict(list)
    for item in status_rows:
        if (item["game"] in game_date_conflict_games
                or (item["game"], item["player"]) in rejected_player_keys):
            continue
        statuses_by_key[(item["game"], item["player"])].append(item)
    for key, items in statuses_by_key.items():
        game, player_id = key
        if key in rows:
            box = rows[key]
            for item in items:
                mapping = result_evidence.map_source_status(
                    item["status"], source="player_game_status",
                    played=item["played"], in_box_score=item["in_box_score"],
                    reason=item["reason"])
                if ((item["played"] is False and item["in_box_score"] is True)
                        or (mapping["canonicalStatus"] == "dnp"
                            and mapping["documented"])):
                    raise SourceValidationError(
                        "conflicting_archive_participation",
                        f"player_game_status rows report nonappearance for {game}/{player_id} "
                        f"while player_game_logs records {box.get('min')} minutes",
                        details={"partition": status_partition,
                                 "table": status_partition,
                                 "rowIndexes": [item["rowIndex"]],
                                 "field": "played", "game": game,
                                 "player": player_id,
                                 "boxMinutes": box.get("min"),
                                 "statusCanonical": mapping["canonicalStatus"],
                                 "statusDocumented": bool(mapping["documented"]),
                                 "reason": "conflicting_archive_participation"})
            starter_values = set()
            conflicts = []
            for item in items:
                if item["starter"] is None:
                    continue
                if item["team"] != box.get("team"):
                    conflicts.append({
                        "partition": status_partition,
                        "rowIndexes": [item["rowIndex"]],
                        "field": "starter",
                        "reason": "status_team_mismatch",
                        "statusTeam": item["team"],
                        "boxTeam": box.get("team"),
                        "statusStarter": item["starter"]})
                    continue
                if item["in_box_score"] is True:
                    starter_values.add(item["starter"])
            if len(starter_values) == 1:
                box["starter"] = next(iter(starter_values))
            elif len(starter_values) > 1:
                conflicts.append({
                    "partition": status_partition,
                    "rowIndexes": sorted(
                        item["rowIndex"] for item in items
                        if item["starter"] is not None
                        and item["team"] == box.get("team")
                        and item["in_box_score"] is True),
                    "field": "starter",
                    "reason": "conflicting_starter_evidence",
                    "statusTeam": box.get("team"),
                    "values": sorted(starter_values)})
            if conflicts:
                box["statusConflicts"] = conflicts
                box["starterEvidenceStatus"] = "conflict"
            continue
        if game not in game_dates:
            continue
        in_box_nonappearances = [
            item for item in items
            if item["in_box_score"] is True and item["played"] is False]
        in_box_played = [
            item for item in items
            if item["in_box_score"] is True and item["played"] is True]
        if in_box_nonappearances and in_box_played:
            raise SourceValidationError(
                "conflicting_archive_participation",
                f"player_game_status rows disagree on participation for {game}/{player_id}",
                details={"partition": status_partition,
                         "table": status_partition,
                         "rowIndexes": sorted(item["rowIndex"] for item in items),
                         "field": "played", "game": game, "player": player_id,
                         "statusCanonical": "played",
                         "reason": "conflicting_status_participation"})
        if not in_box_nonappearances:
            continue
        first = in_box_nonappearances[0]
        status_map = result_evidence.map_source_status(
            first["status"], source="player_game_status",
            played=first["played"], in_box_score=first["in_box_score"],
            reason=first["reason"])
        rows[key] = {"date": game_dates[game], "game": game,
                     "player": player_id, "team": first["team"], "min": 0,
                     "status": first["status"], "reason": first["reason"],
                     "statusSource": "player_game_status",
                     "statusRaw": first["status"],
                     "statusPlayedFlag": first["played"],
                     "statusInBoxScore": first["in_box_score"],
                     "statusCanonical": status_map["canonicalStatus"],
                     "statusDocumented": bool(status_map["documented"])}

    injuries = {}
    injury_groups = defaultdict(list)
    cutoff_dt = _safe_report_instant(cutoff) if cutoff is not None else None
    for _row_index, r in stream("injury_report", ["game_id", "player_id", "team_id", "status", "report_time", "detail"], optional={"team_id", "detail"}):
        game_id = r.get("game_id")
        player_id = r.get("player_id")
        if not game_id or not player_id or isinstance(player_id, bool):
            continue
        if isinstance(player_id, str) and not player_id.strip():
            continue
        raw_status = _normalized_report_text(r.get("status"))
        if not raw_status:
            continue
        reported = _safe_report_instant(r.get("report_time"))
        if reported is None:
            continue
        if cutoff_dt is not None and reported > cutoff_dt:
            continue
        candidate = {
            "rawStatus": raw_status,
            "normalizedStatus": _normalized_report_status(raw_status),
            "team": (None if r.get("team_id") in (None, "")
                     else str(r.get("team_id"))),
            "detail": r.get("detail"),
            "rawPlayer": None,
            "statusSource": "NBA_INJURY_REPORT_ARCHIVE",
            "statusPublishedAt": reported.isoformat(),
        }
        injury_groups[(game_id, player_id)].append((reported, candidate))
    for key, injury_rows in sorted(injury_groups.items(), key=lambda item: (str(item[0][0]), str(item[0][1]))):
        latest_instant = max(reported for reported, _ in injury_rows)
        at_latest = [candidate for reported, candidate in injury_rows
                     if reported == latest_instant]
        resolution = _resolve_report_candidates(at_latest, key[1], None)
        if resolution["resolution"] == "ambiguous":
            injuries[key] = _ambiguous_report_record(
                resolution["candidates"], latest_instant.isoformat(),
                provenance="ambiguous_same_time_archive_report_conflict",
                published_field="publishedAt")
        else:
            selected = resolution["selected"]
            injuries[key] = {
                "status": selected["rawStatus"],
                "statusSource": "NBA_INJURY_REPORT_ARCHIVE",
                "statusPublishedAt": selected["statusPublishedAt"],
                "detail": selected.get("detail"),
                "team": selected.get("team"),
            }
    rejected_diagnostics.sort(key=lambda entry: (
        str(entry.get("partition", "")), str(entry.get("game", "")),
        str(entry.get("player", entry.get("team", ""))),
        str(entry.get("code", "")), _canonical_json(entry)))
    diagnostics = {
        "contractVersion": ARCHIVE_DIAGNOSTICS_VERSION,
        "rejected": rejected_diagnostics,
        "blockedGames": sorted(blocked_games),
        "providerFiles": archive_provider_fingerprint(paths),
    }
    evidence_games = (set(game_dates) | set(closing_accumulator.games)) - withheld_closing_games
    if return_evidence:
        evidence = []
        for game in sorted(evidence_games):
            evidence.append(closing_accumulator.evidence(
                game, date=game_dates.get(game), observed_at=cutoff))
        result = (list(rows.values()), injuries, compact_teams, evidence)
    else:
        result = (list(rows.values()), injuries, compact_teams)
    if return_diagnostics:
        return (*result, diagnostics)
    return result


def parse_report(layout, names, games, *, include_coverage=False,
                 player_teams=None):
    title = re.search(r"Injury Report:\s*(\d+/\d+/\d+)\s+(\d+:\d+\s+[AP]M)", layout)
    if not title:
        raise ValueError("Injury report issue time could not be read")
    issued = datetime.strptime(" ".join(title.groups()), "%m/%d/%y %I:%M %p").replace(tzinfo=ET)
    by_day = {(g["date"], f"{g['away']}@{g['home']}"): g for g in games}
    ids = defaultdict(list)
    for pid, name in names.items():
        ids[norm(name)].append(pid)
    submitted, not_yet, no_injury, listing_pairs = set(), set(), set(), set()
    raw_reports = []
    day = matchup = team = None
    for line in layout.splitlines():
        day_match = re.match(r"^\s*(\d+/\d+/\d{4})\b", line)
        if day_match:
            day = datetime.strptime(day_match[1], "%m/%d/%Y").date().isoformat()
        matchup_match = re.search(r"\b([A-Z]{2,3}@[A-Z]{2,3})\b", line[:55])
        if matchup_match:
            matchup = matchup_match[1]
            team = None
        if not day or not matchup:
            continue
        # Column widths can change on PDF continuation pages.
        game = by_day.get((day, matchup))
        if not game:
            continue
        fields = re.split(r" {2,}", line.strip())
        for side in ("home", "away"):
            if game.get(side + "Name") in fields:
                team = game[side]
        if team and any(re.match(r"no injur", f, re.I) for f in fields):
            submitted.add((game["id"], team))
            no_injury.add((game["id"], team))
        if team and re.search(r"not\s+yet\s+submitted", line, re.I):
            not_yet.add((game["id"], team))
            continue
        index = next((i for i, value in enumerate(fields) if value.lower() in
                      {"out", "doubtful", "questionable", "probable", "available"}), 0)
        if not index or "," not in fields[index - 1]:
            continue
        player, status = fields[index - 1:index + 1]
        last, first = player.split(",", 1)
        matched = ids[norm(first + last)]
        if team:
            submitted.add((game["id"], team))
            listing_pairs.add((game["id"], team))
        if len(matched) == 1:
            raw_reports.append({
                "gameId": game["id"],
                "playerId": matched[0],
                "team": team,
                "rawPlayer": player,
                "rawStatus": status,
                "normalizedStatus": _normalized_report_status(status),
                "detail": " ".join(fields[index + 1:]),
                "statusSource": "NBA_INJURY_REPORT",
                "statusPublishedAt": issued.isoformat(),
            })
    # A team marked both submitted/no-injuries and not-yet-submitted, or both
    # "No injuries" and an explicit listing, cannot supply omission-based
    # clearing evidence in either row order. Explicit listing rows are kept.
    conflicted_pairs = (submitted & not_yet) | (no_injury & listing_pairs)
    submitted_for_coverage = submitted - conflicted_pairs
    grouped = defaultdict(list)
    for row in raw_reports:
        grouped[(row["gameId"], row["playerId"])].append(row)
    reports = {}
    for key in sorted(grouped):
        resolution = _resolve_report_candidates(grouped[key], key[1], player_teams)
        if resolution["resolution"] == "ambiguous":
            reports[key] = _ambiguous_report_record(
                resolution["candidates"], issued.isoformat(),
                provenance="ambiguous_intra_edition_report_listing_conflict",
                published_field="publishedAt")
            continue
        selected = resolution["selected"]
        reports[key] = {
            "status": selected["rawStatus"],
            "statusSource": "NBA_INJURY_REPORT",
            "statusPublishedAt": issued.isoformat(),
            "team": selected.get("team"),
            "detail": selected.get("detail"),
            "rawPlayer": selected.get("rawPlayer"),
        }
    if include_coverage:
        return issued, reports, submitted_for_coverage
    return issued, reports


REPORT_EDITION_SCHEMA_VERSION = "report-edition-a14b-1"
REPORT_EDITION_PARSER_VERSION = "a14b-report-layout-1"
ARCHIVE_REPORT_EDITION_SCHEMA_VERSION = "report-edition-a14b-archive-1"
ARCHIVE_REPORT_EDITION_PARSER_VERSION = "a14b-archive-report-1"
REPORT_STATUSES = frozenset({"out", "doubtful", "questionable", "probable", "available"})


def _report_published_at(value):
    """Parse a report issue timestamp into an aware UTC datetime."""
    if isinstance(value, datetime):
        dt = value
    else:
        text = str(value).strip()
        if text.endswith(("Z", "z")):
            text = text[:-1] + "+00:00"
        dt = datetime.fromisoformat(text)
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    return dt.astimezone(timezone.utc)


def _file_evidence(path, kind):
    if path is None:
        return None
    path = Path(path)
    if not path.is_file():
        return {"kind": kind, "file": path.name, "path": str(path.resolve()), "exists": False}
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        while True:
            chunk = stream.read(1024 * 1024)
            if not chunk:
                break
            digest.update(chunk)
    stat = path.stat()
    return {
        "kind": kind, "file": path.name, "path": str(path.resolve()),
        "exists": True, "bytes": stat.st_size, "sha256": digest.hexdigest(),
        "mtimeEpoch": stat.st_mtime,
    }


def parse_report_edition(layout, names, games, *, observed_at=None,
                         observed_at_source=None, source="NBA_INJURY_REPORT",
                         source_files=None, player_teams=None):
    """Parse the official report layout into a durable edition payload.

    The returned payload keeps the A11b report-edition contract fields
    (explicit team slots, submitted/NOT YET rows, matched/unmatched statuses,
    source-file evidence) while ``sources.parse_report`` retains its exact
    legacy return shape for existing callers.
    """
    title = re.search(r"Injury Report:\s*(\d+/\d+/\d+)\s+(\d+:\d+\s+[AP]M)", layout)
    if not title:
        raise ValueError("Injury report issue time could not be read")
    issued = datetime.strptime(" ".join(title.groups()), "%m/%d/%y %I:%M %p").replace(tzinfo=ET)
    issued_utc = issued.astimezone(timezone.utc)
    by_day = {(g["date"], f"{g['away']}@{g['home']}"): g for g in games}
    ids = defaultdict(list)
    for pid, name in names.items():
        ids[norm(name)].append(str(pid))
    report_entries = []
    submitted, not_yet, seen_team_named = set(), set(), set()
    no_injury_pairs, listing_pairs = set(), set()
    report_games = {}
    report_days = set()
    unmatched_not_yet_lines = []
    anomalies = []
    day = matchup = team = None
    current_game = None
    for line_no, line in enumerate(layout.splitlines(), start=1):
        day_match = re.match(r"^\s*(\d+/\d+/\d{4})\b", line)
        if day_match:
            day = datetime.strptime(day_match[1], "%m/%d/%Y").date().isoformat()
            report_days.add(day)
        matchup_match = re.search(r"\b([A-Z]{2,3}@[A-Z]{2,3})\b", line[:60])
        if matchup_match:
            matchup = matchup_match[1]
            team = None
            game = by_day.get((day, matchup))
            if game is None:
                anomalies.append({
                    "line": line_no, "type": "matchup_not_in_schedule",
                    "day": day, "matchup": matchup,
                })
                current_game = None
            else:
                current_game = game
                entry = report_games.setdefault(game["id"], {
                    "gameId": game["id"], "date": game["date"],
                    "matchup": matchup, "home": game["home"], "away": game["away"],
                    "homeName": game.get("homeName"), "awayName": game.get("awayName"),
                    "tipoff": game.get("tipoff"), "lines": [],
                })
                entry["lines"].append(line_no)
        if current_game is None:
            continue
        fields = re.split(r" {2,}", line.strip())
        game = current_game
        detected_team = None
        for side in ("home", "away"):
            full_name = game.get(side + "Name")
            if full_name and full_name in fields:
                detected_team = game[side]
                break
        if detected_team is None:
            for side in ("home", "away"):
                full_name = game.get(side + "Name")
                if full_name and full_name in line:
                    detected_team = game[side]
                    break
        if detected_team is not None:
            team = detected_team
            seen_team_named.add((game["id"], team))
            names_seen = report_games[game["id"]].setdefault("teamNamesSeen", [])
            if team not in names_seen:
                names_seen.append(team)
        if re.search(r"not\s+yet\s+submitted", line, re.I):
            if team is None:
                unmatched_not_yet_lines.append({"line": line_no, "text": line.strip()})
            else:
                not_yet.add((game["id"], team))
            continue
        if team and any(re.match(r"no injur", field, re.I) for field in fields):
            submitted.add((game["id"], team))
            no_injury_pairs.add((game["id"], team))
        index = next((i for i, value in enumerate(fields)
                      if value.lower() in REPORT_STATUSES), 0)
        if index and "," in fields[index - 1]:
            player_field, status = fields[index - 1], fields[index]
            last, first = player_field.split(",", 1)
            matched = ids.get(norm(first + last), [])
            entry = {
                "gameId": game["id"], "team": team,
                "rawPlayer": player_field, "status": status,
                "detail": " ".join(fields[index + 1:]),
                "matchStatus": ("matched" if len(matched) == 1 else
                                ("ambiguous" if len(matched) > 1 else "unmatched")),
                "matchedPlayerIds": matched,
                "playerId": matched[0] if len(matched) == 1 else None,
                "playerName": names.get(matched[0]) if len(matched) == 1 else None,
                "line": line_no,
            }
            report_entries.append(entry)
            if team:
                submitted.add((game["id"], team))
                listing_pairs.add((game["id"], team))
    submitted_not_yet = sorted(submitted & not_yet)
    no_injury_listing = sorted(no_injury_pairs & listing_pairs)
    conflicting_pairs = sorted(set(submitted_not_yet) | set(no_injury_listing))
    if submitted_not_yet:
        anomalies.append({"type": "team_both_submitted_and_not_yet",
                          "pairs": submitted_not_yet})
    if no_injury_listing:
        anomalies.append({"type": "team_no_injuries_and_explicit_listing",
                          "pairs": no_injury_listing})
    pair_statuses = {}
    slot_conflict_statuses = {}
    for pair in conflicting_pairs:
        reasons = set()
        if pair in submitted_not_yet:
            reasons.update(("not_yet_submitted", "submitted"))
        if pair in no_injury_listing:
            reasons.update(("explicit_listing", "no_injuries_declaration"))
        slot_conflict_statuses[pair] = sorted(reasons) or ["conflict"]
    games_payload = []
    for game_id in sorted(report_games, key=lambda gid: (
            report_games[gid]["date"], report_games[gid].get("tipoff") or "",
            report_games[gid]["gameId"])):
        entry = report_games[game_id]
        slots = []
        for side in ("away", "home"):
            team_abbr = entry[side]
            pair = (game_id, team_abbr)
            if pair in conflicting_pairs:
                status = "conflict"
            elif pair in submitted:
                status = "submitted"
            elif pair in not_yet:
                status = "not_yet_submitted"
            else:
                status = "missing"
            pair_statuses[pair] = status
            slot = {
                "team": team_abbr, "opponent": entry["home" if side == "away" else "away"],
                "status": status,
                "explicitNotYetSubmitted": pair in not_yet,
                "statusRowSeen": pair in submitted,
                "teamNamedInReport": pair in seen_team_named,
            }
            if pair in slot_conflict_statuses:
                slot["ambiguousSlotStatuses"] = slot_conflict_statuses[pair]
            slots.append(slot)
        games_payload.append({
            "gameId": game_id, "date": entry["date"], "matchup": entry["matchup"],
            "home": entry["home"], "away": entry["away"], "tipoff": entry["tipoff"],
            "slots": slots, "lines": entry["lines"],
        })
    submitted_pairs = sorted(pair for pair, status in pair_statuses.items()
                             if status == "submitted")
    not_yet_pairs = sorted(pair for pair, status in pair_statuses.items()
                           if status == "not_yet_submitted")
    missing_pairs = sorted(pair for pair, status in pair_statuses.items()
                           if status == "missing")
    conflict_pairs = sorted(pair for pair, status in pair_statuses.items()
                            if status == "conflict")
    reported_ids = set(report_games)
    unreported_schedule_games = []
    for game in games:
        if game["date"] in report_days and game["id"] not in reported_ids:
            unreported_schedule_games.append({
                "gameId": game["id"], "date": game["date"],
                "matchup": f"{game['away']}@{game['home']}",
                "tipoff": game.get("tipoff"),
            })
    matched_groups = defaultdict(list)
    for entry in report_entries:
        if entry["matchStatus"] != "matched":
            continue
        candidate = {
            "gameId": entry["gameId"], "playerId": entry["playerId"],
            "team": entry["team"], "rawPlayer": entry["rawPlayer"],
            "rawStatus": entry["status"],
            "normalizedStatus": _normalized_report_status(entry["status"]),
            "detail": entry["detail"],
            "statusSource": "NBA_INJURY_REPORT",
            "statusPublishedAt": issued.isoformat(),
            "line": entry["line"],
        }
        matched_groups[(entry["gameId"], entry["playerId"])].append(candidate)
    matched_reports_rows = []
    listing_conflicts = []

    def _matched_row(candidate, *, omit_line=False):
        return {
            "gameId": candidate["gameId"],
            "playerId": candidate["playerId"],
            "status": candidate.get("rawStatus"),
            "statusSource": (candidate.get("statusSource") or
                             "NBA_INJURY_REPORT"),
            "statusPublishedAt": (candidate.get("statusPublishedAt") or
                                  issued.isoformat()),
            "team": candidate.get("team"),
            "detail": candidate.get("detail"),
            "rawPlayer": candidate.get("rawPlayer"),
            "line": None if omit_line else candidate.get("line"),
        }

    for key in sorted(matched_groups):
        group = matched_groups[key]
        resolution = _resolve_report_candidates(group, key[1], player_teams)
        if resolution["resolution"] == "ambiguous":
            diagnostic = {
                "type": "conflicting_player_status_rows",
                "gameId": key[0], "playerId": key[1],
                "rawPlayers": sorted({
                    str(item.get("rawPlayer")) for item in group
                    if item.get("rawPlayer")}),
                "candidates": [{
                    "status": item.get("rawStatus"),
                    "normalizedStatus": item.get("normalizedStatus"),
                    "team": item.get("team"),
                    "detail": item.get("detail"),
                    "rawPlayer": item.get("rawPlayer"),
                    "line": item.get("line"),
                } for item in resolution["candidates"]],
                "resolution": "ambiguous",
                "confirmedTeam": resolution.get("confirmedTeam"),
            }
            listing_conflicts.append(diagnostic)
            anomalies.append(diagnostic)
            for candidate in resolution["candidates"]:
                matched_reports_rows.append(
                    _matched_row(candidate, omit_line=True))
            continue
        if resolution["resolution"] == "resolved_by_team_identity":
            diagnostic = {
                "type": "conflicting_player_status_rows",
                "gameId": key[0], "playerId": key[1],
                "rawPlayers": sorted({
                    str(item.get("rawPlayer")) for item in group
                    if item.get("rawPlayer")}),
                "candidates": [{
                    "status": item.get("rawStatus"),
                    "normalizedStatus": item.get("normalizedStatus"),
                    "team": item.get("team"),
                    "detail": item.get("detail"),
                    "rawPlayer": item.get("rawPlayer"),
                    "line": item.get("line"),
                } for item in sorted(group, key=_report_candidate_key)],
                "resolution": "resolved_by_team_identity",
                "confirmedTeam": resolution.get("confirmedTeam"),
                "selectedStatus": resolution["selected"].get("rawStatus"),
                "selectedTeam": resolution["selected"].get("team"),
            }
            listing_conflicts.append(diagnostic)
            anomalies.append(diagnostic)
            matched_reports_rows.append(_matched_row(
                resolution["selected"], omit_line=True))
            continue
        selected = resolution["selected"]
        matched_reports_rows.append(_matched_row(selected))
    matched_reports_rows.sort(key=lambda row: (
        row["gameId"], row["playerId"],
        _normalized_report_status(row.get("status")),
        _normalized_report_team(row.get("team")) or "",
        str(row.get("rawStatus") or row.get("status") or ""),
        str(row.get("rawPlayer") or ""),
        str(row.get("detail") or ""),
    ))
    matched_player_ids = sorted({row["playerId"] for row in matched_reports_rows})
    matched_pair_count = len(matched_groups)
    by_date = {}
    for item in games_payload:
        bucket = by_date.setdefault(item["date"], {
            "reportDate": item["date"], "games": 0, "teamSlots": 0,
            "submitted": 0, "notYetSubmitted": 0, "missing": 0, "conflict": 0,
        })
        bucket["games"] += 1
        for slot in item["slots"]:
            bucket["teamSlots"] += 1
            key = {"submitted": "submitted",
                   "not_yet_submitted": "notYetSubmitted",
                   "missing": "missing", "conflict": "conflict"}[slot["status"]]
            bucket[key] += 1
    for bucket in by_date.values():
        bucket["playerReportRowsMatched"] = sum(
            1 for entry in report_entries
            if entry["matchStatus"] == "matched" and
            next((item["date"] for item in games_payload
                  if item["gameId"] == entry["gameId"]), None) == bucket["reportDate"])
        bucket["playerReportRowsUnmatched"] = sum(
            1 for entry in report_entries
            if entry["matchStatus"] != "matched" and
            next((item["date"] for item in games_payload
                  if item["gameId"] == entry["gameId"]), None) == bucket["reportDate"])
    observed_iso = None
    observed_source = observed_at_source
    if observed_at is not None:
        observed_dt = _report_published_at(observed_at)
        observed_iso = observed_dt.isoformat()
        observed_source = observed_source or "explicit"
        if issued_utc > observed_dt:
            anomalies.append({"type": "published_issue_after_local_observation"})
    if issued_utc > issued.astimezone(timezone.utc):
        pass
    payload = {
        "schemaVersion": REPORT_EDITION_SCHEMA_VERSION,
        "parserVersion": REPORT_EDITION_PARSER_VERSION,
        "source": source,
        "issued": issued.isoformat(),
        "issuedUtc": issued_utc.isoformat(),
        "reportDate": issued.date().isoformat(),
        "reportDates": sorted({item["date"] for item in games_payload} | report_days),
        "games": games_payload,
        "byDate": by_date,
        "submittedPairs": [list(pair) for pair in submitted_pairs],
        "notYetSubmittedPairs": [list(pair) for pair in not_yet_pairs],
        "missingPairs": [list(pair) for pair in missing_pairs],
        "conflictPairs": [list(pair) for pair in conflict_pairs],
        "unreportedScheduleGames": unreported_schedule_games,
        "playerReports": sorted(report_entries, key=lambda item: (
            item["gameId"], item["line"])),
        "matchedReports": matched_reports_rows,
        "matchedPlayerIds": matched_player_ids,
        "listingConflicts": listing_conflicts,
        "playerReportCounts": {
            "totalStatusRows": len(report_entries),
            "matched": sum(1 for entry in report_entries
                           if entry["matchStatus"] == "matched"),
            "unmatched": sum(1 for entry in report_entries
                             if entry["matchStatus"] == "unmatched"),
            "ambiguous": sum(1 for entry in report_entries
                             if entry["matchStatus"] == "ambiguous"),
            "uniqueMatchedGamePlayerPairs": matched_pair_count,
        },
        "unmatchedStatusRows": [entry for entry in report_entries
                                if entry["matchStatus"] != "matched"],
        "unmatchedNotYetSubmittedLines": unmatched_not_yet_lines,
        "anomalies": anomalies,
        "gaps": {
            "missingTeamSubmissionPairs": [list(pair) for pair in missing_pairs],
            "unreportedScheduleGames": unreported_schedule_games,
            "unmatchedStatusRows": sum(1 for entry in report_entries
                                       if entry["matchStatus"] != "matched"),
            "historicalEditions": (
                "This payload describes one saved official pregame edition only; "
                "historical gaps are recorded by injury_report_history.coverage_report."),
        },
        "observedAt": observed_iso,
        "observedAtSource": observed_source,
        "sourceFiles": dict(source_files or {}),
    }
    return payload


def latest_injuries(names, games, pdf=None, cutoff=None, *, include_edition=False,
                    observed_at=None, observed_at_source=None, player_teams=None):
    source_files = {}
    if pdf is not None:
        path = Path(pdf)
        raw = path.read_bytes()
        source_files = {"pdf": {
            "kind": "pdf", "file": path.name, "path": str(path.resolve()),
            "exists": True, "bytes": len(raw),
            "sha256": hashlib.sha256(raw).hexdigest(),
        }}
    else:
        start = (cutoff or datetime.now(ET)).astimezone(ET)
        resource = "https://ak-static.cms.nba.com/referee/injury/"
        try:
            page = http_bytes("https://www.nba.com/players/injury-report", limit=5 * 1024 * 1024).decode()
            urls = set(re.findall(r'https://[^"\s<>]+/Injury-Report_[^"\s<>]+\.pdf', page))
            allowed = [url for url in urls if urlsplit(url).hostname == "ak-static.cms.nba.com"]
        except OSError:
            allowed = []
        def report_time(url):
            match = re.search(r"(\d{4}-\d{2}-\d{2})_(\d{2})(?:_(\d{2}))?([AP]M)", url, re.I)
            return datetime.strptime(" ".join([match[1], match[2] + ":" + (match[3] or "00"), match[4]]),
                                     "%Y-%m-%d %I:%M %p") if match else datetime.min
        allowed = sorted((url for url in allowed if report_time(url).replace(tzinfo=ET) <= start),
                         key=report_time, reverse=True)
        # The official index is occasionally unavailable even though its
        # timestamped public PDFs are reachable. Bound the fallback to two hours.
        rounded = start.replace(minute=start.minute // 15 * 15, second=0, microsecond=0)
        if not allowed:
            allowed = [f"{resource}Injury-Report_{(rounded - timedelta(minutes=15*i)).strftime('%Y-%m-%d_%I_%M%p')}.pdf"
                       for i in range(8)]
        url_used = None
        for url in allowed[:8]:
            try:
                raw = http_bytes(url, limit=5 * 1024 * 1024)
                if raw.startswith(b"%PDF-"):
                    url_used = url
                    break
            except OSError:
                continue
        else:
            raise OSError("No recent official NBA injury report could be fetched")
        source_files = {"pdf": {
            "kind": "pdf", "url": url_used, "bytes": len(raw),
            "sha256": hashlib.sha256(raw).hexdigest(),
        }}
    result = subprocess.run(["pdftotext", "-layout", "-", "-"], input=raw, capture_output=True,
                            timeout=8, check=True)
    layout = result.stdout.decode()
    base = parse_report(layout, names, games, include_coverage=True,
                        player_teams=player_teams)
    if not include_edition:
        return base
    if observed_at is None:
        observed_at = cutoff if cutoff is not None else datetime.now(timezone.utc)
    edition = parse_report_edition(
        layout, names, games, observed_at=observed_at,
        observed_at_source=(observed_at_source or
                            ("refresh_cutoff" if cutoff is not None else "parse_time")),
        source="NBA_INJURY_REPORT", source_files=source_files,
        player_teams=player_teams)
    return (*base, edition)


def load_archive_report_editions(paths, *, cutoff=None, observed_at=None,
                                 games_by_id=None, source="NBA_INJURY_REPORT_ARCHIVE"):
    """Group archived ``injury_report`` rows into compact edition payloads.

    The archive table does not encode team submission metadata, so slots are
    recorded explicitly as ``unknown`` or omitted; archive ingestion can never
    infer a cleared player from an absent row.
    """
    if not paths.get("injury_report"):
        return []
    import pyarrow.parquet as pq

    path = Path(paths["injury_report"])
    parquet = pq.ParquetFile(path)
    available = set(parquet.schema_arrow.names)
    wanted = ["game_id", "player_id", "team_id", "status", "report_time", "detail"]
    columns = [column for column in wanted if column in available]
    if not {"game_id", "report_time"} <= set(columns):
        return []
    cutoff_dt = _safe_report_instant(cutoff) if cutoff is not None else None
    grouped = defaultdict(list)
    invalid_time_anomalies = []
    for batch in parquet.iter_batches(columns=columns, batch_size=24_000):
        for row in batch.to_pylist():
            raw_time = row.get("report_time")
            if raw_time is None:
                continue
            reported = _safe_report_instant(raw_time)
            if reported is None:
                invalid_time_anomalies.append({
                    "type": "invalid_report_time",
                    "gameId": (str(row.get("game_id"))
                               if row.get("game_id") not in (None, "") else None),
                    "playerId": (str(row.get("player_id"))
                                 if row.get("player_id") not in (None, "") else None),
                    "raw": str(raw_time)[:120],
                })
                continue
            if cutoff_dt is not None and reported > cutoff_dt:
                continue
            grouped[reported.isoformat()].append(row)
    invalid_time_anomalies.sort(key=lambda item: (
        item.get("gameId") or "", item.get("playerId") or "",
        item.get("raw") or ""))
    if not grouped:
        return []
    observed_iso = _safe_report_instant(observed_at).isoformat() if observed_at is not None else None
    file_info = _file_evidence(path, "injury_report_archive")
    editions = []
    games_by_id = games_by_id or {}
    for published_iso in sorted(grouped, key=_report_published_at):
        rows = grouped[published_iso]
        published_dt = _report_published_at(published_iso)
        rows_by_game = defaultdict(list)
        for row in rows:
            rows_by_game[str(row.get("game_id") or "")].append(row)
        games_payload = []
        matched_groups = defaultdict(list)
        unmatched = []
        for game_id in sorted(gid for gid in rows_by_game if gid):
            game_rows = rows_by_game[game_id]
            game_meta = games_by_id.get(game_id) or {}
            slots = []
            if game_meta.get("home") or game_meta.get("away"):
                for side in ("away", "home"):
                    team_abbr = game_meta.get(side)
                    if not team_abbr:
                        continue
                    slots.append({
                        "team": str(team_abbr),
                        "opponent": str(game_meta.get("home" if side == "away" else "away") or ""),
                        "status": "unknown", "explicitNotYetSubmitted": False,
                        "statusRowSeen": False, "teamNamedInReport": False,
                    })
            if not slots:
                team_ids = sorted({str(row.get("team_id")) for row in game_rows
                                   if row.get("team_id") not in (None, "")})
                for team_id in team_ids:
                    slots.append({
                        "team": team_id, "opponent": None, "status": "unknown",
                        "explicitNotYetSubmitted": False, "statusRowSeen": False,
                        "teamNamedInReport": False,
                    })
            games_payload.append({
                "gameId": game_id,
                "date": game_meta.get("date"),
                "matchup": (f"{game_meta['away']}@{game_meta['home']}"
                            if game_meta.get("away") and game_meta.get("home") else None),
                "home": game_meta.get("home"), "away": game_meta.get("away"),
                "tipoff": game_meta.get("tipoff"), "slots": slots, "lines": [],
            })
            for row in game_rows:
                player_id = row.get("player_id")
                status = _normalized_report_text(row.get("status"))
                if player_id in (None, "") or not status:
                    unmatched.append({
                        "gameId": game_id, "team": (str(row.get("team_id"))
                                                    if row.get("team_id") not in (None, "") else None),
                        "rawPlayer": None, "status": row.get("status"),
                        "detail": row.get("detail"), "matchStatus": "unmatched",
                    })
                    continue
                key = (game_id, str(player_id))
                matched_groups[key].append({
                    "gameId": game_id, "playerId": str(player_id),
                    "rawStatus": status,
                    "normalizedStatus": _normalized_report_status(status),
                    "team": (str(row.get("team_id"))
                             if row.get("team_id") not in (None, "") else None),
                    "detail": row.get("detail"), "rawPlayer": None,
                    "statusSource": "NBA_INJURY_REPORT_ARCHIVE",
                    "statusPublishedAt": published_iso,
                })
        matched_rows = []
        matched_keys = set()
        matched_anomalies = []

        def _archive_matched_row(candidate):
            return {
                "gameId": candidate["gameId"],
                "playerId": candidate["playerId"],
                "status": (candidate.get("rawStatus")
                           if candidate.get("rawStatus") is not None
                           else candidate.get("status")),
                "statusSource": "NBA_INJURY_REPORT_ARCHIVE",
                "statusPublishedAt": published_iso,
                "team": candidate.get("team"),
                "detail": candidate.get("detail"),
                "rawPlayer": None,
                "line": None,
            }

        for key in sorted(matched_groups):
            group = matched_groups[key]
            resolution = _resolve_report_candidates(group, key[1], None)
            matched_keys.add(key)
            if resolution["resolution"] == "ambiguous":
                matched_anomalies.append({
                    "type": "conflicting_same_time_archive_injury_reports",
                    "gameId": key[0], "playerId": key[1],
                    "candidates": [_public_report_candidate(candidate)
                                   for candidate in resolution["candidates"]],
                    "resolution": "ambiguous",
                })
                for candidate in resolution["candidates"]:
                    matched_rows.append(_archive_matched_row(candidate))
            else:
                matched_rows.append(_archive_matched_row(
                    resolution["selected"]))
        matched_rows.sort(key=lambda item: (
            item["gameId"], item["playerId"],
            _normalized_report_status(item.get("status")),
            _normalized_report_team(item.get("team")) or "",
            str(item.get("detail") or ""),
        ))
        unmatched.sort(key=lambda item: (
            item.get("gameId") or "", item.get("team") or "",
            str(item.get("rawPlayer") or ""),
            str(item.get("status") or ""),
            str(item.get("detail") or ""),
        ))
        edition_anomalies = sorted(
            matched_anomalies + list(invalid_time_anomalies),
            key=lambda item: (
                str(item.get("type") or ""),
                str(item.get("gameId") or ""),
                str(item.get("playerId") or ""),
                str(item.get("raw") or ""),
            ))
        report_dates = sorted({item["date"] for item in games_payload if item.get("date")}
                              | {published_dt.date().isoformat()})
        payload = {
            "schemaVersion": ARCHIVE_REPORT_EDITION_SCHEMA_VERSION,
            "parserVersion": ARCHIVE_REPORT_EDITION_PARSER_VERSION,
            "source": source,
            "issued": published_iso,
            "issuedUtc": published_iso,
            "reportDate": published_dt.date().isoformat(),
            "reportDates": report_dates,
            "games": games_payload,
            "matchedReports": matched_rows,
            "matchedPlayerIds": sorted({key[1] for key in matched_keys}),
            "playerReportCounts": {
                "totalStatusRows": len(matched_rows) + len(unmatched),
                "matched": len(matched_rows), "unmatched": len(unmatched),
                "ambiguous": 0,
                "uniqueMatchedGamePlayerPairs": len(matched_keys),
            },
            "unmatchedStatusRows": unmatched,
            "unreportedScheduleGames": [],
            "anomalies": edition_anomalies,
            "gaps": {
                "teamSubmission": "not_available_in_archive_table",
                "historicalEditions": (
                    "Archive report rows grouped by report_time; absence of a "
                    "player row is not team submission/clearing evidence."),
            },
            "observedAt": observed_iso,
            "observedAtSource": "archive_import_cutoff" if observed_iso else None,
            "sourceFiles": {"injuryReportParquet": file_info},
        }
        editions.append(payload)
    return editions
