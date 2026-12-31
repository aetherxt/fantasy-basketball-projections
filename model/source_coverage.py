"""A11b source coverage: verified PBP Stats cache and report-edition adapters.

This module is additive and self-contained.  It inventories locally verified
advanced/opportunity and official injury report-edition evidence, imports real
compatible PBP Stats game-log cache rows into the existing
``player_advanced_features`` table under a separate explanatory-only feature
version, and stores compact report-edition coverage metadata under the existing
``inputs`` table with an A11b-owned namespace.

Nothing here alters the default advanced feature version
(``advanced-box-pbp-1``), default forecasts, odds, refresh policy or pruning.
Cache rows are real provider observations with availability taken from the
verified cache file mtime UTC (never backdated to the game date).  Fields the
provider does not supply (tracking, assisted-FGM splits, on-court missed-FGA
proxies, team possessions/box possessions, pace, provider rate stats) remain
explicitly unavailable or missing rather than fabricated.
"""
from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import math
import os
import re
import sqlite3
import subprocess
import unicodedata
import urllib.parse
from collections import Counter, defaultdict
from contextlib import closing
from datetime import date, datetime, timezone
from pathlib import Path

from . import advanced_stats as adv
from . import sources

COVERAGE_SCHEMA_VERSION = "source-coverage-a11b-1"
REPORT_EDITION_SCHEMA_VERSION = "report-edition-a11b-1"
REPORT_EDITION_PARSER_VERSION = "source-coverage-report-edition-1"

PBPSTATS_FEATURE_VERSION = "advanced-pbpstats-cache-1"
PBPSTATS_PROVIDER = "pbp_stats_cache"
PBPSTATS_SOURCE = "api.pbpstats.com/get-game-logs/nba+cache"
PBPSTATS_GAME_LOGS_ENDPOINT = "https://api.pbpstats.com/get-game-logs/nba"
PBPSTATS_SEASON_QUERY = "2025-26,2026-27"
PBPSTATS_SEASON_TYPE = "Regular Season"

DAILY_TOTALS_ENDPOINT = "https://api.pbpstats.com/get-totals/nba"
COVERAGE_METADATA_PREFIX = "source_coverage:a11b:"
REPORT_EDITION_METADATA_PREFIX = COVERAGE_METADATA_PREFIX + "report_edition:"
MANIFEST_METADATA_KEY = COVERAGE_METADATA_PREFIX + "manifest:latest"

DEFAULT_CACHE_ROOTS = (
    ("canonical_data", "canonical", "data/historical-cache"),
    ("free_agents", "research",
     "research/free-agents-2026-11-12/data/historical-cache"),
    ("weekly_peaks", "research",
     "research/all-roster-weekly-peaks-2026-11-12/source-attempts/historical-cache"),
    ("week04_1111", "research",
     "research/doobydubbydu-week04-2026-11-11/data/historical-cache"),
    ("week04_1113", "research",
     "research/doobydubbydu-week04-2026-11-13/data/historical-cache"),
    ("braun", "research", "research/braun-mara-2026-11-16/data/historical-cache"),
)
DEFAULT_DAILY_TOTALS_ROOT = (
    "research/all-roster-weekly-peaks-2026-11-12/source-attempts/daily-totals")
DEFAULT_REPORT_PDF = (
    "research/week5-lineup-2026-11-16/injury-report-2026-11-16-0215ET.pdf")
DEFAULT_REPORT_TEXT = "research/week5-lineup-2026-11-16/injury-report.txt"

# PBP Stats game-log payload fields that are provider counting fields.  The API
# omits zero-valued counting fields (verified on all six cache roots), so an
# absent/None provider field in this list maps to an observed zero for that
# provider.  Non-counting fields (percentages, ratings, usage, possessions,
# shot quality) are never inferred from absence.
SPARSE_COUNT_PROVIDER_FIELDS = (
    "Points", "FG2M", "FG2A", "FG3M", "FG3A", "FTA", "FtPoints",
    "OffRebounds", "DefRebounds", "Rebounds", "Assists", "Steals", "Blocks",
    "Turnovers", "Fouls", "AtRimFGA", "AtRimFGM", "ShortMidRangeFGA",
    "ShortMidRangeFGM", "LongMidRangeFGA", "LongMidRangeFGM", "Arc3FGA",
    "Arc3FGM", "Corner3FGA", "Corner3FGM",
)

PLAYER_SUPPORTED_FIELDS = (
    "minutes", "pts", "fgm", "fga", "fg3m", "fg3a", "fta", "ftm", "oreb",
    "dreb", "reb", "ast", "stl", "blk", "tov", "pf", "plusMinus", "usgPct",
    "offRtg", "defRtg", "netRtg", "efgPct", "tsPct", "onCourtOffPoss",
    "onCourtDefPoss", "onCourtTotalPoss", "pbpFga", "pbpFgm", "pbpFta",
    "rimFga", "shortMidFga", "longMidFga", "threePa",
)

PROVIDER_UNAVAILABLE_FIELDS = tuple(sorted({
    "teamPossessions", "boxPossessions", "pace", "eUsgPct", "astPct", "astTo",
    "astRatio", "orebPct", "drebPct", "rebPct", "tmTovPct", "piePct",
    "avgShotDistanceFeet", "distanceMissingFga", "assistedFgm", "unassistedFgm",
    "assistedFgmShareOfFgm", "ownMissedFgaOnCourt", "oppMissedFgaOnCourt",
    "offRebShareOfOwnMissedFgaOnCourt", "defRebShareOfOppMissedFgaOnCourt",
    *adv.TRACKING_UNAVAILABLE.keys(),
}))

INTERNAL_IDENTITY_CHECKS = (
    "Points = 2*FG2M + 3*FG3M + FtPoints (sparse zero counts)",
    "FG2A + FG3A = AtRimFGA + ShortMidRangeFGA + LongMidRangeFGA + Arc3FGA + Corner3FGA",
    "FG3A = Arc3FGA + Corner3FGA",
    "FG3M = Arc3FGM + Corner3FGM",
    "FG2M = AtRimFGM + ShortMidRangeFGM + LongMidRangeFGM",
    "OffRebounds + DefRebounds = Rebounds",
    "OffPoss + DefPoss = TotalPoss when possessions are present",
)

IDENTITY_FIELDS_VALIDATED = (
    "GameId (10-digit 002 regular-season id), player hash-bound from cache "
    "filename against /get-game-logs/nba URL sha256, provider player name in "
    "single_row_table_data matches the mapped name for the filename-bound "
    "player, local played appearance exists for (game, player), appearance "
    "status == played, Date == local appearance date, Team abbreviation "
    "matches local numeric team id, Opponent abbreviation matches local "
    "numeric opponent id, Minutes parse as MM:SS and are positive, provider "
    "internal identities hold",
)


class SourceCoverageError(ValueError):
    """Raised when real source evidence fails validation (fail closed)."""


# ---------------------------------------------------------------------------
# Generic helpers
# ---------------------------------------------------------------------------

def workspace_root():
    return Path(sources.WORKSPACE_ROOT)


def _norm_name(name):
    return "".join(c for c in unicodedata.normalize("NFKD", str(name).lower())
                   if c.isalnum())


def _num(value):
    if value is None or isinstance(value, bool):
        return None
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    if math.isnan(number) or math.isinf(number):
        return None
    return number


def _count_num(value, field):
    number = _num(value)
    if number is None:
        raise SourceCoverageError(f"non-numeric provider count {field!r}: {value!r}")
    return number


def _r(value, digits=3):
    if value is None:
        return None
    number = _num(value)
    if number is None:
        return None
    return round(number, digits)


def _count_value(number):
    number = float(number)
    if number.is_integer():
        return int(number)
    return round(number, 3)


def _iso_from_epoch(epoch):
    return adv.utc_iso(datetime.fromtimestamp(epoch, timezone.utc))


def _raw_iso_from_epoch(epoch):
    return datetime.fromtimestamp(epoch, timezone.utc).isoformat(timespec="microseconds")


def _pack(value):
    return gzip.compress(json.dumps(value, ensure_ascii=False, separators=(",", ":"),
                                    allow_nan=False).encode(), compresslevel=4, mtime=0)


def _unpack_body(body):
    try:
        raw = gzip.decompress(body)
    except Exception:
        raw = body
    return json.loads(raw.decode("utf-8"))


def _store_inputs_payload(db, key, payload):
    adv.ensure_schema(db)
    db.execute("INSERT OR REPLACE INTO inputs VALUES (?,?)", (key, _pack(payload)))
    db.commit()
    return payload


def _load_inputs_payloads(db, prefix):
    try:
        rows = list(db.execute(
            "SELECT name, body FROM inputs WHERE name LIKE ? ORDER BY name",
            (prefix + "%",)))
    except Exception:
        return {}
    output = {}
    for name, body in rows:
        try:
            output[name] = _unpack_body(body)
        except Exception:
            continue
    return output


def load_name_map(path=None):
    if path is not None:
        source = Path(path)
        if source.suffix.lower() == ".json":
            payload = json.loads(source.read_text(encoding="utf-8"))
            if isinstance(payload, dict) and isinstance(payload.get("players"), dict):
                payload = payload["players"]
            if not isinstance(payload, dict) or not payload:
                raise SourceCoverageError(f"empty player-name map in {source}")
            return {str(key): str(value) for key, value in payload.items()}
        pairs = re.findall(r'^\s*"([0-9]+)":\s*("(?:[^"\\]|\\.)*"),?$',
                           source.read_text(), re.M)
        if not pairs:
            raise SourceCoverageError(f"no player-name map entries found in {source}")
        return {key: json.loads(name) for key, name in pairs}
    return sources.player_directory()


def pbpstats_game_log_url(player_id):
    query = urllib.parse.urlencode({
        "Season": PBPSTATS_SEASON_QUERY,
        "SeasonType": PBPSTATS_SEASON_TYPE,
        "EntityType": "Player",
        "EntityId": str(player_id),
    })
    return f"{PBPSTATS_GAME_LOGS_ENDPOINT}?{query}"


def pbpstats_cache_filename(player_id):
    return hashlib.sha256(pbpstats_game_log_url(player_id).encode()).hexdigest() + ".json.gz"


def _player_hash_index(names):
    return {hashlib.sha256(pbpstats_game_log_url(pid).encode()).hexdigest(): str(pid)
            for pid in names}


def normalize_root_specs(specs=None, *, workspace=None):
    base = Path(workspace).resolve() if workspace is not None else workspace_root()
    if specs is None:
        specs = [{"root": label, "role": role, "path": str(base / rel)}
                 for label, role, rel in DEFAULT_CACHE_ROOTS]
    output = []
    used_labels = set()
    for index, spec in enumerate(specs):
        if isinstance(spec, dict):
            raw_path = spec.get("path") or spec.get("rootPath")
            if raw_path is None:
                raise SourceCoverageError(f"cache root spec missing path: {spec!r}")
            label = str(spec.get("root") or spec.get("label") or "").strip()
            role = str(spec.get("role") or "").strip().lower()
            raw_path = Path(str(raw_path)).expanduser()
        else:
            raw_path = Path(str(spec)).expanduser()
            label, role = "", ""
        path = raw_path if raw_path.is_absolute() else base / raw_path
        path = path.resolve()
        if not label:
            label = path.name or f"root{index + 1}"
        if not role:
            norm_path = str(path).replace("\\", "/").lower()
            role = ("canonical" if (norm_path.endswith("/data/historical-cache") and
                                     "/research/" not in norm_path)
                    else "research")
        if label in used_labels:
            label = f"{label}_{index + 1}"
        used_labels.add(label)
        output.append({
            "root": label, "role": role, "path": str(path),
            "exists": path.is_dir(),
        })
    return output


def _parse_root_arg(value, index=0):
    text = str(value)
    if "=" in text:
        label, raw_path = text.split("=", 1)
        label = label.strip()
        role = None
        if ":" in label:
            head, tail = label.rsplit(":", 1)
            if tail.strip().lower() in ("canonical", "research"):
                label, role = head, tail.strip().lower()
        spec = {"root": label, "path": raw_path.strip()}
        if role:
            spec["role"] = role
        return spec
    path = Path(text).expanduser()
    return {"root": path.name or f"cache{index + 1}", "path": str(path)}


# ---------------------------------------------------------------------------
# PBP Stats cache inventory
# ---------------------------------------------------------------------------

def _read_cache_file(path):
    raw = Path(path).read_bytes()
    try:
        payload = json.loads(gzip.decompress(raw).decode("utf-8"))
    except Exception as error:
        raise SourceCoverageError(f"invalid PBP Stats cache gzip/JSON {path}: {error}")
    if not isinstance(payload, dict):
        raise SourceCoverageError(f"cache payload is not an object: {path}")
    single = payload.get("single_row_table_data")
    if not isinstance(single, dict):
        single = {}
    rows = [row for row in (payload.get("multi_row_table_data") or [])
            if isinstance(row, dict) and row]
    if not isinstance(payload.get("multi_row_table_data"), list):
        raise SourceCoverageError(f"cache multi_row_table_data is not a list: {path}")
    return raw, payload, single, rows


def _file_meta(path, root, names, hash_to_pid):
    path = Path(path)
    raw, payload, single, rows = _read_cache_file(path)
    sha = hashlib.sha256(raw).hexdigest()
    stem = path.name[:-len(".json.gz")] if path.name.endswith(".json.gz") else path.stem
    pid = hash_to_pid.get(stem)
    expected_url = pbpstats_game_log_url(pid) if pid is not None else None
    expected_filename = pbpstats_cache_filename(pid) if pid is not None else None
    url_verified = bool(pid is not None and expected_filename == path.name)
    file_name = single.get("Name") or single.get("ShortName")
    mapped_name = names.get(str(pid)) if pid is not None else None
    name_matches = (None if file_name is None or mapped_name is None
                    else _norm_name(file_name) == _norm_name(mapped_name))
    mtime_epoch = os.path.getmtime(path)
    dates = [str(row.get("Date"))[:10] for row in rows if row.get("Date")]
    games = {str(row.get("GameId")).zfill(10) for row in rows if row.get("GameId")}
    fallback = payload.get("fallback_source_urls")
    meta = {
        "root": root["root"], "role": root["role"], "path": str(path),
        "file": path.name, "sha256": sha, "bytes": len(raw),
        "rowCount": len(rows),
        "observedAt": _iso_from_epoch(mtime_epoch),
        "sourceFileMtime": _raw_iso_from_epoch(mtime_epoch),
        "sourceFileMtimeEpoch": mtime_epoch,
        "filenameStem": stem,
        "filenameBoundPlayerId": str(pid) if pid is not None else None,
        "playerId": str(pid) if pid is not None else None,
        "playerName": mapped_name or file_name,
        "providerPlayerName": file_name,
        "url": expected_url,
        "urlVerified": url_verified,
        "urlFailureReason": (None if url_verified else
                             ("filename_hash_not_bound_to_known_player"
                              if pid is None else "filename_hash_mismatch")),
        "nameMatchesFilenamePlayer": name_matches,
        "fallbackSourceUrlCount": len(fallback) if isinstance(fallback, dict) else 0,
        "fallbackSourceUrls": fallback if isinstance(fallback, dict) else None,
        "gameCount": len(games),
        "dateMin": min(dates) if dates else None,
        "dateMax": max(dates) if dates else None,
    }
    return meta, rows


def _scan_root_files(root, names, hash_to_pid):
    path = Path(root["path"])
    files = sorted(path.glob("*.json.gz")) if path.is_dir() else []
    entries = []
    for file_path in files:
        meta, rows = _file_meta(file_path, root, names, hash_to_pid)
        entries.append((meta, rows))
    return entries


def inventory_cache_roots(root_specs=None, *, names=None, workspace=None):
    """Inventory PBP Stats game-log cache roots and filename URL bindings."""
    roots = normalize_root_specs(root_specs, workspace=workspace)
    names = names or load_name_map()
    hash_to_pid = _player_hash_index(names)
    root_entries = []
    all_files = []
    for root in roots:
        scanned = _scan_root_files(root, names, hash_to_pid)
        files = [meta for meta, _ in scanned]
        all_files.extend(files)
        root_entries.append({
            "root": root["root"], "role": root["role"], "path": root["path"],
            "exists": root["exists"], "fileCount": len(files),
            "bytes": sum(item["bytes"] for item in files),
            "rowCount": sum(item["rowCount"] for item in files),
            "distinctPlayers": len({item["playerId"] for item in files
                                    if item["playerId"] is not None}),
            "urlVerifiedFiles": sum(1 for item in files if item["urlVerified"]),
            "urlMismatchFiles": [item["file"] for item in files
                                 if not item["urlVerified"]],
            "observedAtMin": min((item["observedAt"] for item in files), default=None),
            "observedAtMax": max((item["observedAt"] for item in files), default=None),
            "dateMin": min((item["dateMin"] for item in files if item["dateMin"]),
                           default=None),
            "dateMax": max((item["dateMax"] for item in files if item["dateMax"]),
                           default=None),
            "files": files,
        })
    content_hashes = {item["sha256"] for item in all_files}
    stems = [item["filenameStem"] for item in all_files]
    stem_counts = Counter(stems)
    mismatch = [item for item in all_files if not item["urlVerified"]]
    name_mismatch = [item for item in all_files
                     if item["nameMatchesFilenamePlayer"] is False]
    fallback_files = [item for item in all_files if item["fallbackSourceUrlCount"]]
    summary = {
        "rootCount": len(root_entries),
        "existingRootCount": sum(1 for item in root_entries if item["exists"]),
        "fileCount": len(all_files),
        "bytes": sum(item["bytes"] for item in all_files),
        "rowCount": sum(item["rowCount"] for item in all_files),
        "uniqueContentHashes": len(content_hashes),
        "duplicateFileCount": len(all_files) - len(content_hashes),
        "distinctFilenameStems": len(stem_counts),
        "sharedFilenameStemsAcrossRoots": sum(1 for count in stem_counts.values()
                                              if count > 1),
        "distinctBoundPlayers": len({item["playerId"] for item in all_files
                                     if item["playerId"] is not None}),
        "urlVerifiedFiles": len(all_files) - len(mismatch),
        "urlMismatchCount": len(mismatch),
        "urlMismatchFiles": [
            {"root": item["root"], "file": item["file"],
             "failureReason": item["urlFailureReason"]}
            for item in mismatch
        ],
        "nameMismatchCount": len(name_mismatch),
        "nameMismatchFiles": [{"root": item["root"], "file": item["file"]}
                              for item in name_mismatch],
        "fallbackSourceUrlFileCount": len(fallback_files),
        "emptyFileCount": sum(1 for item in all_files if item["rowCount"] == 0),
        "observedAtMin": min((item["observedAt"] for item in all_files), default=None),
        "observedAtMax": max((item["observedAt"] for item in all_files), default=None),
        "dateMin": min((item["dateMin"] for item in all_files if item["dateMin"]),
                       default=None),
        "dateMax": max((item["dateMax"] for item in all_files if item["dateMax"]),
                       default=None),
    }
    return {"roots": root_entries, "summary": summary}


# ---------------------------------------------------------------------------
# Identity validation and row mapping
# ---------------------------------------------------------------------------

def _unpack_appearance(body):
    try:
        return json.loads(gzip.decompress(body).decode("utf-8"))
    except Exception:
        try:
            raw = gzip.decompress(body)
        except Exception:
            raw = body
        return json.loads(raw.decode("utf-8"))


def _load_local_played_appearances(db):
    """Return played appearances keyed by (game, player) and count evidence."""
    played = {}
    statuses = Counter()
    statuses["played"] = 0
    try:
        rows = list(db.execute(
            "SELECT game, player, date, body FROM appearances"))
    except Exception:
        rows = []
    for game, player, day, body in rows:
        try:
            row = _unpack_appearance(body)
        except Exception:
            statuses["unreadableBody"] += 1
            continue
        status = str(row.get("status") or "unknown")
        statuses[status] += 1
        if status != "played":
            continue
        played[(str(game), str(player))] = {
            "game": str(game), "player": str(player),
            "date": str(row.get("date") or day or "")[:10],
            "team": row.get("team"), "opponent": row.get("opponent"),
            "status": status, "min": _num(row.get("min")),
        }
    return played, dict(statuses)


def parse_minutes(value):
    if value is None or isinstance(value, bool):
        return None
    if isinstance(value, str):
        text = value.strip()
        if not text:
            return None
        if ":" in text:
            parts = text.split(":")
            if len(parts) != 2:
                return None
            try:
                minutes = int(parts[0])
                seconds = float(parts[1])
            except ValueError:
                return None
            if minutes < 0 or seconds < 0 or seconds >= 60:
                return None
            return minutes + seconds / 60.0
        if re.fullmatch(r"\d+(?:\.\d+)?", text):
            return float(text)
        return None
    number = _num(value)
    if number is None or number < 0:
        return None
    return number


def _team_abbr_from_local(value):
    if value is None:
        return None
    text = str(value)
    return adv.TEAM_ID_TO_ABBR.get(text, text.upper())


def _team_id_from_abbr(abbr, appearance=None):
    if appearance is not None and appearance.get("team") is not None:
        return str(appearance.get("team"))
    return str(adv.TEAM_ABBR_TO_ID.get(str(abbr).upper(), abbr))


def _opponent_id_from_abbr(abbr, appearance=None):
    if appearance is not None and appearance.get("opponent") is not None:
        return str(appearance.get("opponent"))
    return str(adv.TEAM_ABBR_TO_ID.get(str(abbr).upper(), abbr))


def _sparse_raw_count(row, key, issues, sparse_seen):
    if key not in row or row.get(key) is None:
        sparse_seen.append(key)
        return 0.0
    number = _num(row.get(key))
    if number is None:
        issues.append(f"invalid_numeric:{key}")
        return 0.0
    return number


def _identity_checks(row, issues, sparse_seen=None):
    sparse_seen = sparse_seen if sparse_seen is not None else []
    checks = {}

    def count(key):
        # Use local sparse accumulator only for validation; preserve caller's
        # sparse list for mapping by passing a throwaway list here.
        if key not in row or row.get(key) is None:
            return 0.0
        number = _num(row.get(key))
        if number is None:
            issues.append(f"invalid_numeric:{key}")
            return 0.0
        return number

    checks["points"] = (count("Points") == 2 * count("FG2M") + 3 * count("FG3M") +
                        count("FtPoints"))
    checks["fgaZones"] = (count("FG2A") + count("FG3A") ==
                          sum(count(key) for key in (
                              "AtRimFGA", "ShortMidRangeFGA", "LongMidRangeFGA",
                              "Arc3FGA", "Corner3FGA")))
    checks["fg3aZones"] = count("FG3A") == count("Arc3FGA") + count("Corner3FGA")
    checks["fg3mZones"] = count("FG3M") == count("Arc3FGM") + count("Corner3FGM")
    checks["fg2mZones"] = count("FG2M") == sum(count(key) for key in (
        "AtRimFGM", "ShortMidRangeFGM", "LongMidRangeFGM"))
    checks["rebounds"] = count("OffRebounds") + count("DefRebounds") == count("Rebounds")
    has_off = "OffPoss" in row and row.get("OffPoss") is not None
    has_def = "DefPoss" in row and row.get("DefPoss") is not None
    has_total = "TotalPoss" in row and row.get("TotalPoss") is not None
    if has_off and has_def and has_total:
        checks["possessions"] = count("OffPoss") + count("DefPoss") == count("TotalPoss")
    else:
        checks["possessions"] = True
    for name, passed in checks.items():
        if not passed:
            issues.append(f"identity_mismatch:{name}")
    return checks


def _validate_pbp_row(row, meta, played):
    issues = []
    if not isinstance(row, dict) or not row:
        return {"issues": ["empty_row"]}
    raw_game = row.get("GameId")
    if raw_game is None:
        issues.append("missing:GameId")
        game = ""
    else:
        game = str(raw_game).strip()
        if game.isdigit() and len(game) < 10:
            game = game.zfill(10)
        if not (len(game) == 10 and game.startswith("002")):
            issues.append("invalid:GameId")
    day = str(row.get("Date") or "")[:10]
    if not re.fullmatch(r"\d{4}-\d{2}-\d{2}", day):
        issues.append("invalid:Date")
    team_abbr = str(row.get("Team") or "").strip().upper()
    opponent_abbr = str(row.get("Opponent") or "").strip().upper()
    if not team_abbr:
        issues.append("missing:Team")
    if not opponent_abbr:
        issues.append("missing:Opponent")
    if meta.get("nameMatchesFilenamePlayer") is False:
        issues.append("provider_name_mismatch")
    minutes = parse_minutes(row.get("Minutes"))
    if minutes is None:
        issues.append("invalid:Minutes")
    elif minutes <= 0:
        issues.append("nonpositive:Minutes")
    for key in SPARSE_COUNT_PROVIDER_FIELDS:
        if key in row and row.get(key) is not None and _num(row.get(key)) is None:
            issues.append(f"invalid_numeric:{key}")
    for key in ("PlusMinus", "Usage", "OnOffRtg", "OnDefRtg", "OffPoss",
                "DefPoss", "TotalPoss"):
        if key in row and row.get(key) is not None and _num(row.get(key)) is None:
            issues.append(f"invalid_numeric:{key}")
    _identity_checks(row, issues)
    issues = list(dict.fromkeys(issues))
    pid = str(meta.get("playerId") or "")
    appearance = played.get((game, pid))
    local_minutes = None
    minutes_diff = None
    if appearance is None:
        # A provider game-log row must map to a local played appearance.
        issues.append("no_local_played_appearance")
    else:
        if str(appearance.get("date") or "")[:10] != day:
            issues.append("date_mismatch")
        if _team_abbr_from_local(appearance.get("team")) != team_abbr:
            issues.append("team_mismatch")
        if _team_abbr_from_local(appearance.get("opponent")) != opponent_abbr:
            issues.append("opponent_mismatch")
        local_minutes = appearance.get("min")
        if minutes is not None and local_minutes is not None:
            minutes_diff = abs(minutes - float(local_minutes))
    return {
        "issues": list(dict.fromkeys(issues)),
        "game": game,
        "player": pid,
        "date": day,
        "teamAbbr": team_abbr,
        "opponentAbbr": opponent_abbr,
        "minutes": minutes,
        "localMinutes": local_minutes,
        "minutesDiff": minutes_diff,
        "appearance": appearance,
    }


def _row_fingerprint(row):
    return hashlib.sha256(
        json.dumps(row, ensure_ascii=False, sort_keys=True, separators=(",", ":"),
                   allow_nan=False).encode()).hexdigest()


def _sanitize_provider_value(value):
    if isinstance(value, float):
        return value if math.isfinite(value) else None
    if isinstance(value, dict):
        return {str(k): _sanitize_provider_value(v) for k, v in sorted(value.items())}
    if isinstance(value, (list, tuple)):
        return [_sanitize_provider_value(v) for v in value]
    return value


def _obs_rank(meta, root_index, file_name):
    role_rank = 0 if meta.get("role") == "canonical" else 1
    return (float(meta["sourceFileMtimeEpoch"]), role_rank, root_index, file_name)


def _season_for_date(day):
    parsed = date.fromisoformat(str(day)[:10])
    return parsed.year + 1 if parsed.month >= 7 else parsed.year


def _map_pbp_row(row, meta, appearance, *, revision_index, revision_count,
                 supersedes_available_from, fingerprint, observation_count):
    """Map one verified real PBP Stats row into a compact advanced record."""
    sparse_seen = []
    values = {}
    issues = []

    def count(key):
        if key not in row or row.get(key) is None:
            sparse_seen.append(key)
            return 0.0
        return _count_num(row.get(key), key)

    def num_optional(key):
        if key not in row or row.get(key) is None:
            return None
        return _num(row.get(key))

    for key in SPARSE_COUNT_PROVIDER_FIELDS:
        if key not in row or row.get(key) is None:
            sparse_seen.append(key)
    fg2m = count("FG2M")
    fg2a = count("FG2A")
    fg3m = count("FG3M")
    fg3a = count("FG3A")
    fta = count("FTA")
    ftm = count("FtPoints")
    pts = count("Points")
    oreb = count("OffRebounds")
    dreb = count("DefRebounds")
    reb_provider = count("Rebounds")
    ast = count("Assists")
    stl = count("Steals")
    blk = count("Blocks")
    tov = count("Turnovers")
    pf = count("Fouls")
    rim_fga = count("AtRimFGA")
    short_mid_fga = count("ShortMidRangeFGA")
    long_mid_fga = count("LongMidRangeFGA")
    arc3_fga = count("Arc3FGA")
    corner3_fga = count("Corner3FGA")
    fga = fg2a + fg3a
    fgm = fg2m + fg3m
    reb = oreb + dreb
    if abs(reb_provider - reb) > 1e-9:
        issues.append("provider_reb_identity_mismatch")
    if abs((arc3_fga + corner3_fga) - fg3a) > 1e-9:
        issues.append("provider_three_identity_mismatch")
    minutes = parse_minutes(row.get("Minutes"))
    if minutes is None:
        issues.append("invalid_minutes")
        minutes = 0.0

    values.update({
        "minutes": _r(minutes, 3),
        "pts": _count_value(pts),
        "fgm": _count_value(fgm),
        "fga": _count_value(fga),
        "fg3m": _count_value(fg3m),
        "fg3a": _count_value(fg3a),
        "fta": _count_value(fta),
        "ftm": _count_value(ftm),
        "oreb": _count_value(oreb),
        "dreb": _count_value(dreb),
        "reb": _count_value(reb),
        "ast": _count_value(ast),
        "stl": _count_value(stl),
        "blk": _count_value(blk),
        "tov": _count_value(tov),
        "pf": _count_value(pf),
        "pbpFga": _count_value(fga),
        "pbpFgm": _count_value(fgm),
        "pbpFta": _count_value(fta),
        "rimFga": _count_value(rim_fga),
        "shortMidFga": _count_value(short_mid_fga),
        "longMidFga": _count_value(long_mid_fga),
        "threePa": _count_value(fg3a),
    })
    if fga > 0:
        values["efgPct"] = _r((fgm + 0.5 * fg3m) / fga * 100.0, 3)
    ts_den = 2.0 * (fga + 0.44 * fta)
    if ts_den > 0:
        values["tsPct"] = _r(pts / ts_den * 100.0, 3)
    for raw_key, canonical in (("PlusMinus", "plusMinus"), ("Usage", "usgPct"),
                               ("OnOffRtg", "offRtg"), ("OnDefRtg", "defRtg")):
        value = num_optional(raw_key)
        if value is not None:
            values[canonical] = _r(value, 3)
    off_rtg = values.get("offRtg")
    def_rtg = values.get("defRtg")
    if off_rtg is not None and def_rtg is not None:
        values["netRtg"] = _r(off_rtg - def_rtg, 3)
    off_poss = num_optional("OffPoss")
    def_poss = num_optional("DefPoss")
    total_poss = num_optional("TotalPoss")
    if total_poss is None and off_poss is not None and def_poss is not None:
        total_poss = off_poss + def_poss
    if off_poss is not None:
        values["onCourtOffPoss"] = _r(off_poss, 3)
    if def_poss is not None:
        values["onCourtDefPoss"] = _r(def_poss, 3)
    if total_poss is not None:
        values["onCourtTotalPoss"] = _r(total_poss, 3)

    values = {key: values[key] for key in sorted(values) if values[key] is not None}
    missing_fields = sorted(set(PLAYER_SUPPORTED_FIELDS) - set(values))
    sparse_zero_fields = sorted(set(sparse_seen))
    provider_values = {
        key: _sanitize_provider_value(row[key])
        for key in sorted(row)
        if key not in ("GameId", "Date", "Team", "Opponent")
    }
    observed_from = meta["observedAt"]
    record = {
        "featureVersion": PBPSTATS_FEATURE_VERSION,
        "rowType": "playerGame",
        "provider": PBPSTATS_PROVIDER,
        "source": PBPSTATS_SOURCE,
        "sourceRevision": f"pbpstats-game-log-cache-sha256:{meta['sha256']}",
        "game": str(meta["_resolvedGame"]),
        "player": str(meta["playerId"]),
        "team": _team_id_from_abbr(meta["_teamAbbr"], appearance),
        "opponent": _opponent_id_from_abbr(meta["_opponentAbbr"], appearance),
        "observationDate": str(meta["_resolvedDate"]),
        "season": _season_for_date(meta["_resolvedDate"]),
        "observedAt": observed_from,
        "availableFrom": observed_from,
        "availabilityBasis": "verified_cache_file_mtime_utc",
        "sourceFileMtime": meta["sourceFileMtime"],
        "sourceFileMtimeEpoch": meta["sourceFileMtimeEpoch"],
        "cacheRoot": meta["root"],
        "cacheRootRole": meta["role"],
        "sourceFile": meta["file"],
        "sourceFileSha256": meta["sha256"],
        "sourceUrl": meta["url"],
        "sourceUrlVerified": bool(meta["urlVerified"]),
        "providerPlayerName": meta.get("providerPlayerName"),
        "providerGameId": str(row.get("GameId")),
        "providerTeamAbbr": meta["_teamAbbr"],
        "providerOpponentAbbr": meta["_opponentAbbr"],
        "providerDate": str(row.get("Date")),
        "providerMinutes": row.get("Minutes"),
        "providerRowFingerprint": fingerprint,
        "revisionIndex": revision_index,
        "revisionsForGamePlayer": revision_count,
        "supersedesAvailableFrom": supersedes_available_from,
        "observationCountForRevision": observation_count,
        "units": "see definitions().units; rates are percent unless named per36/per100/ratio",
        "denominators": {
            "minutes": _r(minutes, 3), "fga": _count_value(fga),
            "pbpFga": _count_value(fga), "pbpFgm": _count_value(fgm),
            "pbpFta": _count_value(fta),
            "onCourtOffPoss": values.get("onCourtOffPoss"),
            "onCourtDefPoss": values.get("onCourtDefPoss"),
            "onCourtTotalPoss": values.get("onCourtTotalPoss"),
        },
        "targetGame": [str(meta["_resolvedGame"]), str(meta["playerId"])],
        "providerAvailability": {
            "pbpStatsGameLogCache": True,
            "pbpStatsTracking": False,
            "pbpStatsShotDetail": False,
            "pbpStatsTeamBox": False,
            "pbpStatsAssistedFgm": False,
            "pbpStatsConcededShotProxies": False,
            "llimllibBox": False,
            "ramiroPbp": False,
            "ramiroPossessions": False,
        },
        "values": values,
        "sparseZeroProviderFields": sparse_zero_fields,
        "missingFields": missing_fields,
        "unavailableFields": list(PROVIDER_UNAVAILABLE_FIELDS),
        "imputedFields": [],
        "providerValues": provider_values,
        "mappingIssues": sorted(set(issues)),
        "explanatoryOnly": True,
        "affectsDefaultForecast": False,
    }
    if issues:
        raise SourceCoverageError(
            f"PBP Stats mapping identity failure for {record['game']}/{record['player']}: {issues}")
    return record


# ---------------------------------------------------------------------------
# Cache analysis and import
# ---------------------------------------------------------------------------

def _iter_scanned_files(root_specs, names, *, workspace=None):
    roots = normalize_root_specs(root_specs, workspace=workspace)
    hash_to_pid = _player_hash_index(names)
    for root_index, root in enumerate(roots):
        if not root["exists"]:
            continue
        for meta, rows in _scan_root_files(root, names, hash_to_pid):
            meta = dict(meta)
            meta["_rootIndex"] = root_index
            yield root, meta, rows


def analyze_cache_against_db(db, root_specs=None, *, names=None, workspace=None,
                             include_pairs=False):
    """Validate and match every verified cache row against played appearances."""
    names = names or load_name_map()
    played, statuses = _load_local_played_appearances(db)
    stats = Counter()
    rejected_reasons = Counter()
    rejected_samples = []
    per_root = defaultdict(lambda: {"filesRead": 0, "filesVerified": 0,
                                    "rowsRead": 0, "matchedRows": 0,
                                    "rejectedRows": 0})
    roots_out = []
    unverified_files = []
    pair_states = defaultdict(dict)
    canonical_pairs = set()
    minutes_diffs = []
    minutes_diff_max = 0.0
    files_scanned = 0
    for root, meta, rows in _iter_scanned_files(root_specs, names, workspace=workspace):
        root_name = root["root"]
        per_root[root_name]["filesRead"] += 1
        if not meta["urlVerified"]:
            stats["unverifiedFiles"] += 1
            stats["unverifiedRowsSkipped"] += len(rows)
            unverified_files.append({
                "root": root_name, "file": meta["file"],
                "reason": meta["urlFailureReason"],
            })
            roots_out.append({"root": root_name, "role": root["role"],
                              "path": root["path"], "exists": True,
                              "verified": False, "files": 0, "rows": 0})
            continue
        files_scanned += 1
        per_root[root_name]["filesVerified"] += 1
        meta["_roleCacheRootIndex"] = meta.get("_rootIndex")
        for row in rows:
            stats["rowsRead"] += 1
            per_root[root_name]["rowsRead"] += 1
            info = _validate_pbp_row(row, meta, played)
            if info["issues"]:
                stats["rejectedRows"] += 1
                per_root[root_name]["rejectedRows"] += 1
                for issue in info["issues"]:
                    rejected_reasons[issue] += 1
                if len(rejected_samples) < 25:
                    rejected_samples.append({
                        "root": root_name, "file": meta["file"],
                        "game": info.get("game"), "player": meta["playerId"],
                        "date": info.get("date"), "issues": info["issues"],
                    })
                continue
            stats["matchedRows"] += 1
            per_root[root_name]["matchedRows"] += 1
            if info["minutesDiff"] is not None:
                minutes_diff_max = max(minutes_diff_max, info["minutesDiff"])
                if info["minutesDiff"] > 0.05:
                    stats["minutesDiffOver0.05"] += 1
                    if len(minutes_diffs) < 5:
                        minutes_diffs.append({
                            "game": info["game"], "player": info["player"],
                            "providerMinutes": info["minutes"],
                            "localMinutes": info["localMinutes"],
                            "diff": round(info["minutesDiff"], 4),
                        })
            key = (info["game"], str(meta["playerId"]))
            fp = _row_fingerprint(row)
            mtime_epoch = float(meta["sourceFileMtimeEpoch"])
            rank = _obs_rank(meta, meta.get("_rootIndex", 0), meta["file"])
            chosen = pair_states[key].get(fp)
            if chosen is None:
                pair_states[key][fp] = {
                    "row": row, "minMtimeEpoch": mtime_epoch,
                    "minMtimeRank": rank, "observationCount": 1,
                    "roots": [root_name], "files": [meta["file"]],
                    "sourceFileMtime": meta["sourceFileMtime"],
                    "observedAt": meta["observedAt"],
                    "fileSha256": meta["sha256"],
                    "url": meta["url"],
                }
            else:
                chosen["observationCount"] += 1
                chosen["roots"].append(root_name)
                chosen["files"].append(meta["file"])
                chosen["minMtimeRank"] = min(chosen["minMtimeRank"], rank)
                if mtime_epoch < chosen["minMtimeEpoch"]:
                    chosen["minMtimeEpoch"] = mtime_epoch
                    chosen["row"] = row
                    chosen["sourceFileMtime"] = meta["sourceFileMtime"]
                    chosen["observedAt"] = meta["observedAt"]
                    chosen["fileSha256"] = meta["sha256"]
                    chosen["url"] = meta["url"]
            if root["role"] == "canonical":
                canonical_pairs.add(key)
        roots_out.append({"root": root_name, "role": root["role"],
                          "path": root["path"], "exists": True,
                          "verified": True, "files": 1, "rows": len(rows)})
    matched_pairs = len(pair_states)
    selected_revisions = sum(len(fps) for fps in pair_states.values())
    single_obs = 0
    identical_dups = 0
    conflicting = 0
    ambiguous = []
    conflict_details = []
    matched_rows = stats.get("matchedRows", 0)
    for key, fps in sorted(pair_states.items()):
        observations = sum(item["observationCount"] for item in fps.values())
        if len(fps) == 1:
            if observations > 1:
                identical_dups += 1
            else:
                single_obs += 1
            continue
        conflicting += 1
        ordered = sorted(fps.items(), key=lambda item: item[1]["minMtimeRank"])
        available_times = [adv.utc_iso(datetime.fromtimestamp(
            item["minMtimeEpoch"], timezone.utc)) for _, item in ordered]
        if len(set(available_times)) != len(available_times):
            ambiguous.append({
                "game": key[0], "player": key[1],
                "availableFrom": available_times,
                "fingerprints": [fp for fp, _ in ordered],
            })
        rows_ordered = [item["row"] for _, item in ordered]
        field_names = sorted({field for row in rows_ordered for field in row})
        differences = {}
        for field in field_names:
            values = [row.get(field) for row in rows_ordered]
            if any(value != values[0] for value in values[1:]):
                differences[field] = values
        conflict_details.append({
            "game": key[0], "player": key[1],
            "date": str(rows_ordered[0].get("Date") or "")[:10],
            "team": rows_ordered[0].get("Team"),
            "opponent": rows_ordered[0].get("Opponent"),
            "fingerprints": [fp for fp, _ in ordered],
            "observations": observations,
            "availableFrom": available_times,
            "sourceFiles": [
                {"root": item["roots"][0], "file": item["files"][0],
                 "sha256": item["fileSha256"], "observedAt": item["observedAt"]}
                for _, item in ordered
            ],
            "differingFieldCount": len(differences),
            "differingFields": differences,
        })
    # Per-root paired stats
    for item in roots_out:
        if item.get("verified"):
            name = item["root"]
            item["info"] = {
                "filesRead": per_root[name]["filesRead"],
                "filesVerified": per_root[name]["filesVerified"],
                "rowsRead": per_root[name]["rowsRead"],
                "matchedRows": per_root[name]["matchedRows"],
                "rejectedRows": per_root[name]["rejectedRows"],
            }
    # Deduplicate root entries by name (one root may have multiple files)
    merged_roots = {}
    for item in roots_out:
        name = item["root"]
        if name not in merged_roots:
            merged_roots[name] = dict(item)
            merged_roots[name]["info"] = dict(item.get("info") or {
                "filesRead": 0, "filesVerified": 0, "rowsRead": 0,
                "matchedRows": 0, "rejectedRows": 0})
        else:
            existing = merged_roots[name]
            existing["files"] += item.get("files", 0)
            existing["rows"] += item.get("rows", 0)
            info = item.get("info") or {}
            for k in ("filesRead", "filesVerified", "rowsRead", "matchedRows",
                      "rejectedRows"):
                existing["info"][k] += int(info.get(k, 0))
    local_played = len(played)
    canonical_only = len(canonical_pairs)
    result = {
        "roots": list(merged_roots.values()),
        "filesScanned": files_scanned,
        "unverifiedFiles": unverified_files,
        "unverifiedRowsSkipped": stats.get("unverifiedRowsSkipped", 0),
        "rowsRead": stats.get("rowsRead", 0),
        "matchedRows": matched_rows,
        "rejectedRows": stats.get("rejectedRows", 0),
        "rejectedReasons": dict(sorted(rejected_reasons.items())),
        "rejectedSamples": rejected_samples,
        "localPlayedAppearances": local_played,
        "localAppearanceStatuses": statuses,
        "matchedUniquePairs": matched_pairs,
        "coveragePct": round(100.0 * matched_pairs / local_played, 2) if local_played else 0.0,
        "canonicalOnlyUniquePairs": canonical_only,
        "canonicalCoveragePct": round(100.0 * canonical_only / local_played, 2) if local_played else 0.0,
        "singleObservationPairs": single_obs,
        "identicalDuplicatePairs": identical_dups,
        "conflictingPairs": conflicting,
        "multiObservationPairs": identical_dups + conflicting,
        "selectedRevisions": selected_revisions,
        "collapsedDuplicateObservations": matched_rows - selected_revisions,
        "ambiguousSameTimestampConflicts": ambiguous,
        "conflicts": conflict_details,
        "distinctPlayersMatched": len({key[1] for key in pair_states}),
        "distinctGamesMatched": len({key[0] for key in pair_states}),
        "dateMin": min((str(item["row"].get("Date") or "")[:10]
                        for fps in pair_states.values() for item in fps.values()),
                       default=None),
        "dateMax": max((str(item["row"].get("Date") or "")[:10]
                        for fps in pair_states.values() for item in fps.values()),
                       default=None),
        "availableFromMin": min((item["observedAt"] for fps in pair_states.values()
                                 for item in fps.values()), default=None),
        "availableFromMax": max((item["observedAt"] for fps in pair_states.values()
                                 for item in fps.values()), default=None),
        "sourceFileMtimeMin": min((item["sourceFileMtime"]
                                   for fps in pair_states.values()
                                   for item in fps.values()), default=None),
        "sourceFileMtimeMax": max((item["sourceFileMtime"]
                                   for fps in pair_states.values()
                                   for item in fps.values()), default=None),
        "minutesDiffMax": round(minutes_diff_max, 4),
        "minutesDiffOver0.05": stats.get("minutesDiffOver0.05", 0),
        "minutesDiffSamples": minutes_diffs,
        "identityFieldsValidated": list(IDENTITY_FIELDS_VALIDATED),
        "internalIdentitiesVerified": list(INTERNAL_IDENTITY_CHECKS),
    }
    if include_pairs:
        result["_matchedPairKeys"] = sorted(pair_states.keys())
    return result


def build_pbpstats_records(db, root_specs=None, *, names=None, workspace=None,
                           strict_url=True, observed_before=None):
    """Build compact advanced records from verified cache rows (no DB write)."""
    names = names or load_name_map()
    played, statuses = _load_local_played_appearances(db)
    cutoff = adv.cutoff_timestamp(observed_before) if observed_before is not None else None
    skipped_after_cutoff = 0
    files_considered = 0
    files_selected = 0
    unverified_files = []
    unverified_rows_skipped = 0
    rejected_reasons = Counter()
    rejected_samples = []
    rows_read = 0
    matched_rows = 0
    rejected_rows = 0
    selected = defaultdict(dict)  # (game, player) -> fingerprint -> selected obs
    selected_roots = []
    for root, meta, rows in _iter_scanned_files(root_specs, names, workspace=workspace):
        files_considered += 1
        if not meta["urlVerified"]:
            if strict_url:
                raise SourceCoverageError(
                    f"PBP Stats cache file failed URL binding: {root['root']}/{meta['file']} "
                    f"({meta['urlFailureReason']})")
            unverified_files.append({"root": root["root"], "file": meta["file"],
                                     "reason": meta["urlFailureReason"]})
            unverified_rows_skipped += len(rows)
            continue
        mtime_dt = datetime.fromtimestamp(float(meta["sourceFileMtimeEpoch"]),
                                          timezone.utc)
        if cutoff is not None and mtime_dt > cutoff:
            skipped_after_cutoff += 1
            continue
        files_selected += 1
        selected_roots.append({"root": root["root"], "role": root["role"],
                               "file": meta["file"], "sha256": meta["sha256"],
                               "observedAt": meta["observedAt"]})
        for row in rows:
            rows_read += 1
            info = _validate_pbp_row(row, meta, played)
            if info["issues"]:
                rejected_rows += 1
                for issue in info["issues"]:
                    rejected_reasons[issue] += 1
                if len(rejected_samples) < 25:
                    rejected_samples.append({
                        "root": root["root"], "file": meta["file"],
                        "game": info.get("game"), "player": meta.get("playerId"),
                        "issues": info["issues"],
                    })
                continue
            matched_rows += 1
            key = (info["game"], str(meta["playerId"]))
            fp = _row_fingerprint(row)
            rank = _obs_rank(meta, meta.get("_rootIndex", 0), meta["file"])
            current = selected[key].get(fp)
            observation = {
                "row": row, "meta": meta, "info": info,
                "fingerprint": fp, "rank": rank,
                "minMtimeEpoch": float(meta["sourceFileMtimeEpoch"]),
                "observationCount": 1,
            }
            if current is None:
                selected[key][fp] = observation
            else:
                current["observationCount"] += 1
                if rank < current["rank"]:
                    observation["observationCount"] = current["observationCount"]
                    selected[key][fp] = observation
    records = []
    conflicting_pairs = 0
    duplicate_pairs_collapsed = 0
    for key in sorted(selected):
        fps = selected[key]
        ordered = sorted(fps.values(), key=lambda item: (item["minMtimeEpoch"],
                                                         item["fingerprint"]))
        if len(ordered) > 1:
            conflicting_pairs += 1
        available_strings = [
            adv.utc_iso(datetime.fromtimestamp(item["minMtimeEpoch"], timezone.utc))
            for item in ordered
        ]
        if len(set(available_strings)) != len(available_strings):
            raise SourceCoverageError(
                f"ambiguous same-timestamp conflicting PBP Stats observations for "
                f"{key[0]}/{key[1]}: {available_strings}")
        previous_available = None
        for revision_index, observation in enumerate(ordered):
            meta = dict(observation["meta"])
            info = observation["info"]
            meta["_resolvedGame"] = info["game"]
            meta["_resolvedDate"] = info["date"]
            meta["_teamAbbr"] = info["teamAbbr"]
            meta["_opponentAbbr"] = info["opponentAbbr"]
            record = _map_pbp_row(
                observation["row"], meta, info["appearance"],
                revision_index=revision_index, revision_count=len(ordered),
                supersedes_available_from=previous_available,
                fingerprint=observation["fingerprint"],
                observation_count=observation["observationCount"])
            previous_available = record["availableFrom"]
            records.append(record)
        if any(item["observationCount"] > 1 for item in ordered):
            duplicate_pairs_collapsed += 1
    evidence = {
        "featureVersion": PBPSTATS_FEATURE_VERSION,
        "provider": PBPSTATS_PROVIDER,
        "source": PBPSTATS_SOURCE,
        "observedBefore": (cutoff.isoformat() if cutoff is not None else None),
        "filesConsidered": files_considered,
        "filesSelected": files_selected,
        "filesSkippedAfterObservedBefore": skipped_after_cutoff,
        "unverifiedFiles": unverified_files,
        "unverifiedRowsSkipped": unverified_rows_skipped,
        "rowsRead": rows_read,
        "matchedRows": matched_rows,
        "rejectedRows": rejected_rows,
        "rejectedIssueCount": sum(rejected_reasons.values()),
        "rejectedReasons": dict(sorted(rejected_reasons.items())),
        "rejectedSamples": rejected_samples,
        "matchedUniquePairs": len(selected),
        "recordsPrepared": len(records),
        "conflictingPairs": conflicting_pairs,
        "duplicatePairsCollapsed": duplicate_pairs_collapsed,
        "duplicateObservationsCollapsed": matched_rows - sum(len(v) for v in selected.values()),
        "localPlayedAppearances": len(played),
        "localAppearanceStatuses": statuses,
        "selectedRoots": selected_roots,
        "sourceFilesObservedMin": min((item["observedAt"] for item in selected_roots),
                                      default=None),
        "sourceFilesObservedMax": max((item["observedAt"] for item in selected_roots),
                                      default=None),
    }
    return records, evidence


def pbpstats_definitions():
    return {
        "featureVersion": PBPSTATS_FEATURE_VERSION,
        "provider": PBPSTATS_PROVIDER,
        "source": PBPSTATS_SOURCE,
        "rowType": "playerGame",
        "explanatoryOnly": True,
        "affectsDefaultForecast": False,
        "defaultFeatureVersionUnchanged": adv.FEATURE_VERSION,
        "sourceUrls": {
            "pbpStatsGameLogs": (
                PBPSTATS_GAME_LOGS_ENDPOINT +
                "?Season=2025-26%2C2026-27&SeasonType=Regular+Season"
                "&EntityType=Player&EntityId=<playerId>"),
            "cacheFilenameRule": "sha256(sourceUrl) + '.json.gz'",
            "dailyTotalsSecondary": (
                DAILY_TOTALS_ENDPOINT +
                "?Season=<season>&SeasonType=Regular+Season&Type=Player"
                "&FromDate=<date>&ToDate=<date>"),
        },
        "cacheRootLabels": [label for label, _, _ in DEFAULT_CACHE_ROOTS],
        "fieldMapping": {
            "Minutes -> minutes": "MM:SS converted to decimal minutes",
            "Points -> pts": "sparse provider count (absent/None => observed zero)",
            "FG2A+FG3A -> fga, pbpFga": "sparse provider counts; pbpFga = provider FGA total",
            "FG2M+FG3M -> fgm, pbpFgm": "sparse provider counts",
            "FG3A -> fg3a, threePa": "equals Arc3FGA + Corner3FGA (verified row identity)",
            "FG3M -> fg3m": "sparse provider count",
            "FTA -> fta, pbpFta": "sparse provider count",
            "FtPoints -> ftm": "provider free-throw points equals made free throws",
            "OffRebounds+DefRebounds -> oreb/dreb/reb": "reb recomputed; equals provider Rebounds identity",
            "Assists/Steals/Blocks/Turnovers/Fouls -> ast/stl/blk/tov/pf": "sparse provider counts",
            "AtRimFGA/ShortMidRangeFGA/LongMidRangeFGA -> rimFga/shortMidFga/longMidFga": "sparse provider counts",
            "OffPoss/DefPoss/TotalPoss -> onCourtOffPoss/onCourtDefPoss/onCourtTotalPoss": "provider on-court possessions; never treated as teamPossessions or boxPossessions",
            "OnOffRtg -> offRtg, OnDefRtg -> defRtg, difference -> netRtg": "provider on-court ratings",
            "Usage -> usgPct": "provider value already in percent (not multiplied)",
            "PlusMinus -> plusMinus": "optional provider value",
            "canonical EfgPct/TsPct": "recomputed from canonical counts (FG/3PT/FTA/PTS); raw provider fractions kept under providerValues",
            "providerValues": "raw provider row fields retained verbatim except GameId/Date/Team/Opponent; includes ShotQualityAvg, SecondChance*, Penalty*, LiveBallTurnovers, PtsAssisted2s/3s, Avg2pt/3ptShotDistance",
        },
        "sparseZeroRule": (
            "PBP Stats get-game-logs omits zero-valued counting fields. Absent/None "
            "values for the listed counting provider fields are stored as observed "
            "zeros and the absent provider keys are recorded per row in "
            "sparseZeroProviderFields. Non-counting fields (ratings, Usage, OffPoss, "
            "DefPoss, TotalPoss, PlusMinus, percentages) are never inferred from "
            "absence and are listed in missingFields when absent."),
        "sparseZeroProviderFields": list(SPARSE_COUNT_PROVIDER_FIELDS),
        "units": {field: {"unit": adv.FIELD_UNITS[field][0],
                          "denominator": adv.FIELD_UNITS[field][1]}
                  for field in PLAYER_SUPPORTED_FIELDS if field in adv.FIELD_UNITS},
        "unavailableFields": list(PROVIDER_UNAVAILABLE_FIELDS),
        "unavailableExplanation": (
            "Not present in PBP Stats get-game-logs cache payload: NBA Stats "
            "tracking (touches, passes, potential assists, rebound chances, "
            "contested rebounds, closest defender, shot quality tracking), "
            "assisted/unassisted FGM splits, on-court own/opponent missed-FGA "
            "proxies, team possessions, box possessions, pace, and provider "
            "rate stats (eUsgPct, astPct, astTo, astRatio, orebPct, drebPct, "
            "rebPct, tmTovPct, piePct). PBP Stats ShotQualityAvg/zone accuracy "
            "fields are retained only in providerValues with provider semantics; "
            "they are not relabeled as NBA tracking or canonical fields."),
        "trackingUnavailable": adv.TRACKING_UNAVAILABLE,
        "availabilityRule": (
            "observedAt = availableFrom = verified cache file mtime UTC (seconds), "
            "recorded from the earliest observed file for identical row content; "
            "sourceFileMtime preserves the raw microsecond timestamp. Availability "
            "is actual local file observation time, never the next-day proxy and "
            "never backdated to the game date."),
        "revisionPolicy": (
            "Identical row content observed in multiple cache roots/files is "
            "deduplicated to the earliest verified mtime; differing row content for "
            "the same (game, player) is retained as separate revisions at each "
            "verified observation mtime under the existing "
            "player_advanced_features primary key (game, player, feature_version, "
            "available_from), so as-of readers see the revision available at their "
            "origin. Two differing observations with the same availableFrom second "
            "are rejected as ambiguous (fail closed)."),
        "identityValidation": list(IDENTITY_FIELDS_VALIDATED),
        "identityChecks": list(INTERNAL_IDENTITY_CHECKS),
        "mappingNotes": {
            "efgPct/tsPct": "Record values recomputed from canonical counts; provider fractions in providerValues are not multiplied in place.",
            "netRtg": "Derived as offRtg - defRtg only when both provider ratings are present.",
            "onCourtTotalPoss": "Derived as OffPoss + DefPoss only when both are present and TotalPoss is absent; provider TotalPoss otherwise.",
            "reb": "Derived as OffRebounds + DefRebounds after verified identity matches provider Rebounds.",
        },
    }


def import_pbpstats_cache(db, root_specs=None, *, names=None, workspace=None,
                          strict_url=True, observed_before=None):
    """Import verified PBP Stats cache rows into advanced features (new version)."""
    names = names or load_name_map()
    records, evidence = build_pbpstats_records(
        db, root_specs, names=names, workspace=workspace,
        strict_url=strict_url, observed_before=observed_before)
    definitions_payload = pbpstats_definitions()
    sources_payload = {
        "featureVersion": PBPSTATS_FEATURE_VERSION,
        "provider": PBPSTATS_PROVIDER,
        "source": PBPSTATS_SOURCE,
        "importedAt": adv.utc_iso(),
        "roots": normalize_root_specs(root_specs, workspace=workspace),
        "evidence": evidence,
    }
    adv.ensure_schema(db)
    stored = adv.store_player_features(db, records)
    adv.store_feature_metadata(
        db, f"advanced_features:{PBPSTATS_FEATURE_VERSION}:definitions",
        definitions_payload)
    adv.store_feature_metadata(
        db, f"advanced_features:{PBPSTATS_FEATURE_VERSION}:sources",
        sources_payload)
    total_rows = 0
    try:
        total_rows = int(db.execute(
            "SELECT COUNT(*) FROM player_advanced_features WHERE feature_version=?",
            (PBPSTATS_FEATURE_VERSION,)).fetchone()[0])
    except Exception:
        total_rows = stored
    evidence = dict(evidence)
    evidence.update({
        "rowsStoredThisImport": stored,
        "rowsInDatabaseForFeatureVersion": total_rows,
        "definitionsMetadataKey": f"advanced_features:{PBPSTATS_FEATURE_VERSION}:definitions",
        "sourcesMetadataKey": f"advanced_features:{PBPSTATS_FEATURE_VERSION}:sources",
        "defaultFeatureVersionRowsInDatabase": int(db.execute(
            "SELECT COUNT(*) FROM player_advanced_features WHERE feature_version=?",
            (adv.FEATURE_VERSION,)).fetchone()[0]),
    })
    return evidence


# ---------------------------------------------------------------------------
# Report-edition adapter
# ---------------------------------------------------------------------------

REPORT_STATUSES = frozenset({"out", "doubtful", "questionable", "probable", "available"})


def _report_file_evidence(path, *, kind):
    if path is None:
        return None
    path = Path(path)
    if not path.is_file():
        return {"kind": kind, "file": path.name, "path": str(path.resolve()),
                "exists": False}
    raw = path.read_bytes()
    epoch = os.path.getmtime(path)
    return {
        "kind": kind, "file": path.name, "path": str(path.resolve()),
        "exists": True, "bytes": len(raw),
        "sha256": hashlib.sha256(raw).hexdigest(),
        "mtimeUtc": _raw_iso_from_epoch(epoch),
        "observedAt": _iso_from_epoch(epoch),
        "mtimeEpoch": epoch,
    }


def _extract_pdf_layout(pdf_path):
    result = subprocess.run(
        ["pdftotext", "-layout", "-", "-"],
        input=Path(pdf_path).read_bytes(), capture_output=True, timeout=15, check=True)
    return result.stdout.decode("utf-8")


def _parse_report_layout(layout, names, games):
    """Parse official report layout into edition coverage + player reports.

    Keeps ``sources.parse_report`` unchanged and cross-checks its submitted and
    matched-report result against this coverage-aware parser.
    """
    title = re.search(r"Injury Report:\s*(\d+/\d+/\d+)\s+(\d+:\d+\s+[AP]M)", layout)
    if not title:
        raise ValueError("Injury report issue time could not be read")
    issued = datetime.strptime(" ".join(title.groups()), "%m/%d/%y %I:%M %p").replace(
        tzinfo=sources.ET)
    by_day = {(g["date"], f"{g['away']}@{g['home']}"): g for g in games}
    ids = defaultdict(list)
    for pid, name in names.items():
        ids[_norm_name(name)].append(str(pid))
    reports_entries = []
    submitted, not_yet, seen_team_named = set(), set(), set()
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
                report_games.setdefault(game["id"], {
                    "gameId": game["id"], "date": game["date"],
                    "matchup": matchup, "home": game["home"], "away": game["away"],
                    "homeName": game.get("homeName"), "awayName": game.get("awayName"),
                    "tipoff": game.get("tipoff"), "lines": [],
                })
                report_games[game["id"]]["lines"].append(line_no)
        if current_game is None:
            continue
        fields = re.split(r" {2,}", line.strip())
        game = current_game
        # Team column detection (exact field first; substring fallback for
        # slightly different spacing).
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
            report_games[game["id"]].setdefault("teamNamesSeen", [])
            if team not in report_games[game["id"]]["teamNamesSeen"]:
                report_games[game["id"]]["teamNamesSeen"].append(team)
        if re.search(r"not\s+yet\s+submitted", line, re.I):
            if team is None:
                unmatched_not_yet_lines.append({"line": line_no, "text": line.strip()})
            else:
                not_yet.add((game["id"], team))
            continue
        if team and any(re.match(r"no injur", field, re.I) for field in fields):
            submitted.add((game["id"], team))
        index = next((i for i, value in enumerate(fields)
                      if value.lower() in REPORT_STATUSES), 0)
        if index and index > 0 and "," in fields[index - 1]:
            player_field, status = fields[index - 1], fields[index]
            last, first = player_field.split(",", 1)
            matched = ids.get(_norm_name(first + last), [])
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
            reports_entries.append(entry)
            if team:
                submitted.add((game["id"], team))
    # Assemble slots and pairs.
    conflicting_pairs = sorted(submitted & not_yet)
    if conflicting_pairs:
        anomalies.append({"type": "team_both_submitted_and_not_yet",
                          "pairs": conflicting_pairs})
    pair_statuses = {}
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
            slots.append({
                "team": team_abbr, "opponent": entry["home" if side == "away" else "away"],
                "status": status,
                "explicitNotYetSubmitted": pair in not_yet,
                "statusRowSeen": pair in submitted,
                "teamNamedInReport": pair in seen_team_named,
            })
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
    unreported_schedule_games = []
    reported_ids = set(report_games)
    for game in games:
        if game["date"] in report_days and game["id"] not in reported_ids:
            unreported_schedule_games.append({
                "gameId": game["id"], "date": game["date"],
                "matchup": f"{game['away']}@{game['home']}",
                "tipoff": game.get("tipoff"),
            })
    matched_reports = {}
    for entry in reports_entries:
        if entry["matchStatus"] == "matched":
            key = (entry["gameId"], entry["playerId"])
            value = {
                "status": entry["status"],
                "statusSource": "NBA_INJURY_REPORT",
                "statusPublishedAt": issued.isoformat(),
                "team": entry["team"],
                "detail": entry["detail"],
                "rawPlayer": entry["rawPlayer"],
                "line": entry["line"],
            }
            # Existing parser overwrites duplicate (game, player) rows; mirror
            # that for cross-check but preserve full list separately.
            matched_reports[key] = value
    by_date = {}
    for item in games_payload:
        bucket = by_date.setdefault(item["date"], {
            "reportDate": item["date"], "games": 0, "teamSlots": 0,
            "submitted": 0, "notYetSubmitted": 0, "missing": 0, "conflict": 0,
        })
        bucket["games"] += 1
        for slot in item["slots"]:
            bucket["teamSlots"] += 1
            key = {"submitted": "submitted", "not_yet_submitted": "notYetSubmitted",
                   "missing": "missing", "conflict": "conflict"}[slot["status"]]
            bucket[key] += 1
    for bucket in by_date.values():
        bucket["playerReportRowsMatched"] = sum(
            1 for entry in reports_entries
            if entry["matchStatus"] == "matched" and
            next((item["date"] for item in games_payload
                  if item["gameId"] == entry["gameId"]), None) == bucket["reportDate"])
        bucket["playerReportRowsUnmatched"] = sum(
            1 for entry in reports_entries
            if entry["matchStatus"] != "matched" and
            next((item["date"] for item in games_payload
                  if item["gameId"] == entry["gameId"]), None) == bucket["reportDate"])
    # Cross-check existing sources.parse_report (read-only, return shape untouched).
    cross_check = {"available": True}
    try:
        existing_issued, existing_reports, existing_submitted = sources.parse_report(
            layout, names, games, include_coverage=True)
        existing_set = set(existing_reports)
        ours_set = set(matched_reports)
        submitted_match = set(existing_submitted) == set(submitted_pairs)
        reports_match = (
            existing_set == ours_set and
            all(existing_reports[key]["status"] == matched_reports[key]["status"]
                for key in existing_set & ours_set))
        cross_check.update({
            "matches": bool(submitted_match and reports_match and
                            existing_issued.isoformat() == issued.isoformat()),
            "issuedMatches": existing_issued.isoformat() == issued.isoformat(),
            "submittedPairsMatch": submitted_match,
            "matchedReportsMatch": reports_match,
            "existingSubmittedPairCount": len(existing_submitted),
            "existingMatchedReportCount": len(existing_reports),
            "missingFromExisting": sorted(ours_set - existing_set),
            "extraInExisting": sorted(existing_set - ours_set),
        })
    except Exception as error:
        cross_check.update({"matches": False, "error": str(error)})
    player_report_rows = len(reports_entries)
    matched_rows = sum(1 for entry in reports_entries if entry["matchStatus"] == "matched")
    unmatched_rows = sum(1 for entry in reports_entries if entry["matchStatus"] == "unmatched")
    ambiguous_rows = sum(1 for entry in reports_entries if entry["matchStatus"] == "ambiguous")
    payload = {
        "schemaVersion": REPORT_EDITION_SCHEMA_VERSION,
        "parserVersion": REPORT_EDITION_PARSER_VERSION,
        "issued": issued.isoformat(),
        "issuedUtc": issued.astimezone(timezone.utc).isoformat(),
        "reportDate": issued.date().isoformat(),
        "reportDates": sorted({item["date"] for item in games_payload} | report_days),
        "games": games_payload,
        "byDate": by_date,
        "submittedPairs": [list(pair) for pair in submitted_pairs],
        "notYetSubmittedPairs": [list(pair) for pair in not_yet_pairs],
        "missingPairs": [list(pair) for pair in missing_pairs],
        "conflictPairs": [list(pair) for pair in conflict_pairs],
        "unreportedScheduleGames": unreported_schedule_games,
        "playerReports": sorted(reports_entries, key=lambda item: (
            item["gameId"], item["line"])),
        "matchedReports": [
            {"gameId": game_id, "playerId": player_id, **value}
            for (game_id, player_id), value in sorted(matched_reports.items())
        ],
        "matchedPlayerIds": sorted({player_id for _, player_id in matched_reports}),
        "playerReportCounts": {
            "totalStatusRows": player_report_rows,
            "matched": matched_rows,
            "unmatched": unmatched_rows,
            "ambiguous": ambiguous_rows,
            "uniqueMatchedGamePlayerPairs": len(matched_reports),
        },
        "unmatchedStatusRows": [entry for entry in reports_entries
                                if entry["matchStatus"] != "matched"],
        "unmatchedNotYetSubmittedLines": unmatched_not_yet_lines,
        "parserCrossCheck": cross_check,
        "anomalies": anomalies,
        "gaps": {
            "missingTeamSubmissionPairs": [list(pair) for pair in missing_pairs],
            "unreportedScheduleGames": unreported_schedule_games,
            "unmatchedStatusRows": len([entry for entry in reports_entries
                                        if entry["matchStatus"] != "matched"]),
            "historicalEditions": (
                "This payload describes one saved official pregame edition only; "
                "no historical report-edition series exists locally."),
        },
    }
    return payload


def build_report_edition(*, pdf_path=None, text_path=None, names=None, games,
                         observed_at_override=None):
    """Parse local official report PDF/text into a compact edition payload."""
    names = names or load_name_map()
    pdf_info = _report_file_evidence(pdf_path, kind="pdf")
    text_info = _report_file_evidence(text_path, kind="text")
    if not ((pdf_info and pdf_info.get("exists")) or
            (text_info and text_info.get("exists"))):
        raise FileNotFoundError("no local report PDF/text file exists")
    layout = None
    pdf_layout_sha = None
    text_matches_pdf = None
    if pdf_info and pdf_info.get("exists"):
        layout = _extract_pdf_layout(pdf_path)
        pdf_layout_sha = hashlib.sha256(layout.encode("utf-8")).hexdigest()
        if text_info and text_info.get("exists"):
            text_raw = Path(text_path).read_text(encoding="utf-8")
            text_matches_pdf = (text_raw == layout)
    if layout is None:
        layout = Path(text_path).read_text(encoding="utf-8")
    parsed = _parse_report_layout(layout, names, games)
    observed_candidates = []
    for item in (pdf_info, text_info):
        if item and item.get("exists"):
            observed_candidates.append(item["mtimeEpoch"])
    if observed_at_override is not None:
        observed_dt = adv.cutoff_timestamp(observed_at_override)
        observed_source = "override"
    else:
        observed_dt = datetime.fromtimestamp(max(observed_candidates), timezone.utc)
        observed_source = "max_local_file_mtime_utc"
    observed_at = adv.utc_iso(observed_dt)
    issued_dt = datetime.fromisoformat(parsed["issued"])
    issued_utc = datetime.fromisoformat(parsed["issuedUtc"])
    pregame_by_game = []
    for item in parsed["games"]:
        tipoff_text = item.get("tipoff")
        tipoff = None
        if tipoff_text:
            try:
                tipoff = datetime.fromisoformat(str(tipoff_text).replace("Z", "+00:00"))
                if tipoff.tzinfo is None:
                    tipoff = tipoff.replace(tzinfo=timezone.utc)
                tipoff = tipoff.astimezone(timezone.utc)
            except ValueError:
                tipoff = None
        pregame_issue = bool(tipoff and tipoff > issued_utc)
        pregame_observed = bool(tipoff and tipoff > observed_dt.astimezone(timezone.utc))
        pregame_by_game.append({
            "gameId": item["gameId"], "date": item["date"],
            "matchup": item["matchup"], "tipoff": tipoff_text,
            "pregameAtPublishedIssue": pregame_issue,
            "pregameAtObservation": pregame_observed,
        })
    anomalies = list(parsed.get("anomalies") or [])
    if pdf_info and pdf_info.get("exists") and text_info and text_info.get("exists"):
        if text_matches_pdf is False:
            anomalies.append({"type": "pdf_layout_differs_from_saved_text"})
    if issued_utc > observed_dt.astimezone(timezone.utc):
        anomalies.append({"type": "published_issue_after_local_observation"})
    identity = {
        "issuedUtc": parsed["issuedUtc"],
        "pdfSha256": pdf_info.get("sha256") if pdf_info else None,
        "textSha256": text_info.get("sha256") if text_info else None,
    }
    edition_id = "nba-injury-report-" + hashlib.sha256(
        json.dumps(identity, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()[:16]
    payload = {
        "schemaVersion": REPORT_EDITION_SCHEMA_VERSION,
        "parserVersion": REPORT_EDITION_PARSER_VERSION,
        "editionId": edition_id,
        **parsed,
        "observedAt": observed_at,
        "observedAtSource": observed_source,
        "observedAtEpoch": float(observed_dt.timestamp()),
        "observedAfterPublishedIssue": bool(issued_utc <= observed_dt.astimezone(timezone.utc)),
        "sourceFiles": {
            "pdf": pdf_info,
            "text": text_info,
            "pdfLayoutSha256": pdf_layout_sha,
            "pdfLayoutMatchesSavedText": text_matches_pdf,
            "layoutLineCount": len(layout.splitlines()),
            "layoutCharCount": len(layout),
        },
        "pregameGames": pregame_by_game,
        "pregameAllGames": bool(pregame_by_game) and all(
            item["pregameAtObservation"] for item in pregame_by_game),
        "anomalies": anomalies,
    }
    return payload


def store_report_edition(db, edition):
    key = REPORT_EDITION_METADATA_PREFIX + edition["editionId"]
    _store_inputs_payload(db, key, edition)
    return key


def import_report_edition(db, *, pdf_path=None, text_path=None, names=None, games,
                          observed_at_override=None):
    edition = build_report_edition(
        pdf_path=pdf_path, text_path=text_path, names=names, games=games,
        observed_at_override=observed_at_override)
    key = store_report_edition(db, edition)
    return {"metadataKey": key, "edition": edition}


def load_report_editions(db):
    payloads = _load_inputs_payloads(db, REPORT_EDITION_METADATA_PREFIX)
    return [payloads[key] for key in sorted(payloads)]


def summarize_report_edition(edition):
    if not edition:
        return None
    keys = (
        "schemaVersion", "parserVersion", "editionId", "issued", "issuedUtc",
        "reportDate", "reportDates", "byDate", "games", "submittedPairs",
        "notYetSubmittedPairs", "missingPairs", "conflictPairs",
        "unreportedScheduleGames", "playerReportCounts", "matchedPlayerIds",
        "unmatchedStatusRows", "unmatchedNotYetSubmittedLines",
        "parserCrossCheck", "anomalies", "observedAt", "observedAtSource",
        "observedAtEpoch", "observedAfterPublishedIssue", "sourceFiles",
        "pregameGames", "pregameAllGames", "gaps",
    )
    return {key: edition.get(key) for key in keys if key in edition}


def schedule_games_from_db(db):
    try:
        row = db.execute("SELECT body FROM inputs WHERE name='schedule'").fetchone()
    except Exception:
        row = None
    if not row:
        raise SourceCoverageError("schedule input is missing from database")
    body = _unpack_body(row[0])
    payload = body[0] if isinstance(body, list) else body
    return sources.timetable(payload)


# ---------------------------------------------------------------------------
# Secondary daily totals inventory (explicitly not imported)
# ---------------------------------------------------------------------------

def inventory_daily_totals(root=None, *, db=None, known_game_log_pairs=None,
                           workspace=None, names=None):
    """Inventory the secondary /get-totals daily cache without importing it."""
    base = Path(workspace).resolve() if workspace is not None else workspace_root()
    path = Path(root) if root is not None else base / DEFAULT_DAILY_TOTALS_ROOT
    if not path.is_absolute():
        path = base / path
    path = path.resolve()
    result = {
        "path": str(path),
        "exists": path.is_dir(),
        "role": "secondary_inventory_only",
        "imported": False,
        "endpoint": DAILY_TOTALS_ENDPOINT,
    }
    if not path.is_dir():
        result["reason"] = "daily totals root not present"
        return result
    files = sorted(path.glob("*.json.gz"))
    hashes = []
    mtimes = []
    rows_total = 0
    empty_files = []
    dates_with_rows = []
    date_min = date_max = None
    all_row_keys = set()
    minutes_numeric = minutes_string = 0
    mapped_pairs = set()
    mapped_rows = unmapped_rows = team_matches = team_mismatches = 0
    local_played_count = None
    bydaypid = None
    if db is not None:
        played, _ = _load_local_played_appearances(db)
        local_played_count = len(played)
        bydaypid = defaultdict(list)
        for key in played:
            bydaypid[(played[key]["date"], key[1])].append(key)
        played_lookup = played
    for file_path in files:
        raw = file_path.read_bytes()
        hashes.append(hashlib.sha256(raw).hexdigest())
        epoch = os.path.getmtime(file_path)
        mtimes.append(epoch)
        payload = json.loads(gzip.decompress(raw).decode("utf-8"))
        rows = [row for row in (payload.get("multi_row_table_data") or [])
                if isinstance(row, dict) and row]
        if not rows:
            empty_files.append(file_path.name)
            continue
        dates_with_rows.append(file_path.name[:-len(".json.gz")])
        rows_total += len(rows)
        day = file_path.name[:-len(".json.gz")]
        if date_min is None or day < date_min:
            date_min = day
        if date_max is None or day > date_max:
            date_max = day
        for row in rows:
            all_row_keys.update(row.keys())
            minutes = row.get("Minutes")
            if isinstance(minutes, str):
                minutes_string += 1
            elif isinstance(minutes, (int, float)) and not isinstance(minutes, bool):
                minutes_numeric += 1
            if bydaypid is not None:
                pid = str(row.get("EntityId"))
                candidates = bydaypid.get((day, pid), [])
                if len(candidates) != 1:
                    unmapped_rows += 1
                    continue
                key = candidates[0]
                mapped_pairs.add(key)
                mapped_rows += 1
                appearance = played_lookup[key]
                team_id = str(row.get("TeamId") or "")
                team_abbr = str(row.get("TeamAbbreviation") or "")
                local_abbr = _team_abbr_from_local(appearance.get("team"))
                if (team_id and team_id == str(appearance.get("team"))) or (
                        team_abbr and team_abbr == local_abbr):
                    team_matches += 1
                else:
                    team_mismatches += 1
    result.update({
        "files": len(files),
        "bytes": sum(file_path.stat().st_size for file_path in files),
        "emptyFiles": len(empty_files),
        "emptyFileNames": empty_files,
        "filesWithRows": len(dates_with_rows),
        "fileHashes": hashes,
        "uniqueFileHashes": len(set(hashes)),
        "rows": rows_total,
        "distinctRowFieldCount": len(all_row_keys),
        "dateMin": date_min,
        "dateMax": date_max,
        "observedAtMin": _iso_from_epoch(min(mtimes)) if mtimes else None,
        "observedAtMax": _iso_from_epoch(max(mtimes)) if mtimes else None,
        "sourceFileMtimeMin": _raw_iso_from_epoch(min(mtimes)) if mtimes else None,
        "sourceFileMtimeMax": _raw_iso_from_epoch(max(mtimes)) if mtimes else None,
        "minutesNumericRows": minutes_numeric,
        "minutesStringRows": minutes_string,
        "urlBinding": (
            "Filenames are dates (YYYY-MM-DD.json.gz); rows have no GameId/"
            "Opponent/Date/URL hash. fetch_daily.py shows the /get-totals/nba "
            "URL pattern and daily-manifest.json records requested/successful "
            "date counts and only error URLs, not per-file successful URLs or "
            "hashes, so file-to-URL binding is weaker than the verified "
            "get-game-logs cache."),
        "reasonNotImported": [
            "No cryptographic filename-to-URL hash binding per file (unlike sha256(url).json.gz game logs).",
            "Minutes are whole/rounded numeric values in rows rather than MM:SS",
            "Only 63 successful dates fetched on 2026-11-12 (196 requested, 133 errors), sparse date coverage through 2026-11-08",
            "Kept as separately reported secondary evidence to avoid silently mixing provider schemas/vintages; a future adapter should use a distinct version/source if imported.",
        ],
        "dailyManifest": None,
        "sourceScript": None,
    })
    for sibling, key in (("daily-manifest.json", "dailyManifest"),
                         ("fetch_daily.py", "sourceScript")):
        candidate = path.parent / sibling
        if candidate.is_file():
            raw = candidate.read_bytes()
            info = {"file": str(candidate.resolve()),
                    "sha256": hashlib.sha256(raw).hexdigest(), "bytes": len(raw)}
            if key == "dailyManifest":
                try:
                    manifest = json.loads(raw.decode("utf-8"))
                    info.update({
                        "requestedDates": manifest.get("requested_dates"),
                        "successfulDates": manifest.get("successful_dates"),
                        "errorCount": len(manifest.get("errors") or []),
                        "playerGames": manifest.get("player_games"),
                    })
                except Exception:
                    pass
            result[key] = info
    if db is not None:
        result.update({
            "localPlayedAppearances": local_played_count,
            "mappedRowsToLocalPlayedAppearances": mapped_rows,
            "unmappedRows": unmapped_rows,
            "teamMatches": team_matches,
            "teamMismatches": team_mismatches,
            "uniqueMappedPairs": len(mapped_pairs),
            "mappedGamePlayerPairsIfRequested": None,
        })
        if known_game_log_pairs is not None:
            known = set(known_game_log_pairs)
            overlap = len(mapped_pairs & known)
            new_pairs = len(mapped_pairs - known)
            union = len(mapped_pairs | known)
            result.update({
                "overlapWithVerifiedGameLogPairs": overlap,
                "newPairsBeyondVerifiedGameLogs": new_pairs,
                "unionGamePlayerPairs": union,
                "unionCoveragePct": (round(100.0 * union / local_played_count, 2)
                                     if local_played_count else 0.0),
            })
            result["_mappedPairKeys"] = sorted(mapped_pairs)
    return result


# ---------------------------------------------------------------------------
# Local workspace inventory and coverage manifest
# ---------------------------------------------------------------------------

def scan_local_evidence(workspace=None):
    """Count broader locally available advanced/report source files."""
    base = Path(workspace).resolve() if workspace is not None else workspace_root()
    data_roots = [base / "data", base / "research"]
    result = {
        "rootsScanned": [], "parquetFileCount": 0, "parquetFiles": [],
        "historicalCacheDirs": [], "dailyTotalsDirs": [],
        "injuryReportFiles": [], "skippedDirNames": [
            ".git", "node_modules", ".venv", "__pycache__", ".pytest_cache"],
    }
    for root in data_roots:
        if not root.exists():
            continue
        result["rootsScanned"].append(str(root.resolve()))
        for dirpath, dirnames, filenames in os.walk(root):
            dirnames[:] = sorted(d for d in dirnames
                                 if d not in result["skippedDirNames"])
            folder = os.path.basename(dirpath)
            if folder == "historical-cache":
                result["historicalCacheDirs"].append(str(Path(dirpath).resolve()))
            elif folder == "daily-totals":
                result["dailyTotalsDirs"].append(str(Path(dirpath).resolve()))
            for name in sorted(filenames):
                lower = name.lower()
                full = str((Path(dirpath) / name).resolve())
                if lower.endswith(".parquet"):
                    result["parquetFileCount"] += 1
                    if len(result["parquetFiles"]) < 100:
                        result["parquetFiles"].append(full)
                if ("injury" in lower and "report" in lower and
                        (lower.endswith(".pdf") or lower.endswith(".txt"))):
                    result["injuryReportFiles"].append(full)
    result["historicalCacheDirs"] = sorted(set(result["historicalCacheDirs"]))
    result["dailyTotalsDirs"] = sorted(set(result["dailyTotalsDirs"]))
    result["injuryReportFiles"] = sorted(set(result["injuryReportFiles"]))
    return result


def _table_count(db, table):
    try:
        row = db.execute(f"SELECT COUNT(*) FROM {table}").fetchone()
        return int(row[0]) if row else None
    except Exception:
        return None


def database_coverage_stats(db):
    stats = {}
    for table in ("player_advanced_features", "team_advanced_features",
                  "opportunity_features", "appearances", "appearance_revisions",
                  "team_games", "game_events", "closing_evidence", "snapshots",
                  "inputs"):
        stats[table] = _table_count(db, table)
    stats["inputsKeys"] = []
    try:
        stats["inputsKeys"] = [row[0] for row in db.execute(
            "SELECT name FROM inputs ORDER BY name")]
    except Exception:
        pass
    player_versions = []
    try:
        rows = db.execute(
            "SELECT feature_version, COUNT(*), COUNT(DISTINCT player), "
            "COUNT(DISTINCT game), MIN(date), MAX(date), MIN(available_from), "
            "MAX(available_from), MIN(source), MAX(source) "
            "FROM player_advanced_features GROUP BY feature_version "
            "ORDER BY feature_version").fetchall()
        for (version, rows_n, players, games, date_min, date_max,
             avail_min, avail_max, source_min, source_max) in rows:
            revisions = 0
            try:
                revisions = int(db.execute(
                    "SELECT COUNT(*) FROM (SELECT game, player FROM "
                    "player_advanced_features WHERE feature_version=? "
                    "GROUP BY game, player HAVING COUNT(*) > 1)",
                    (version,)).fetchone()[0])
            except Exception:
                pass
            player_versions.append({
                "featureVersion": version, "rows": int(rows_n),
                "distinctPlayers": int(players), "distinctGames": int(games),
                "dateMin": date_min, "dateMax": date_max,
                "availableFromMin": avail_min, "availableFromMax": avail_max,
                "sourceMin": source_min, "sourceMax": source_max,
                "gamePlayerPairsWithMultipleRevisions": revisions,
            })
    except Exception:
        pass
    stats["playerAdvancedByVersion"] = player_versions
    team_versions = []
    try:
        rows = db.execute(
            "SELECT feature_version, COUNT(*), COUNT(DISTINCT team), "
            "COUNT(DISTINCT game), MIN(date), MAX(date) "
            "FROM team_advanced_features GROUP BY feature_version "
            "ORDER BY feature_version").fetchall()
        for version, rows_n, teams, games, date_min, date_max in rows:
            team_versions.append({"featureVersion": version, "rows": int(rows_n),
                                  "distinctTeams": int(teams),
                                  "distinctGames": int(games),
                                  "dateMin": date_min, "dateMax": date_max})
    except Exception:
        pass
    stats["teamAdvancedByVersion"] = team_versions
    try:
        main = next((row[2] for row in db.execute("PRAGMA database_list").fetchall()
                     if row[1] == "main"), None)
    except Exception:
        main = None
    stats["databaseFile"] = str(Path(main).resolve()) if main else None
    return stats


def _resolve_optional_path(value, base, default_rel):
    if value is None:
        return (base / default_rel).resolve()
    path = Path(value).expanduser()
    return (path if path.is_absolute() else base / path).resolve()


def _compact_inventory_root(root, *, include_files=True):
    keys = ("file", "sha256", "bytes", "rowCount", "playerId", "playerName",
            "observedAt", "sourceFileMtime", "dateMin", "dateMax", "gameCount",
            "urlVerified", "nameMatchesFilenamePlayer",
            "fallbackSourceUrlCount")
    return {
        "root": root["root"], "role": root["role"], "path": root["path"],
        "exists": root["exists"], "fileCount": root["fileCount"],
        "bytes": root["bytes"], "rowCount": root["rowCount"],
        "distinctPlayers": root["distinctPlayers"],
        "urlVerifiedFiles": root["urlVerifiedFiles"],
        "urlMismatchFiles": root["urlMismatchFiles"],
        "observedAtMin": root["observedAtMin"],
        "observedAtMax": root["observedAtMax"],
        "dateMin": root["dateMin"], "dateMax": root["dateMax"],
        "files": ([{key: item.get(key) for key in keys}
                   for item in root.get("files", [])] if include_files else []),
    }


def build_coverage_manifest(db=None, *, root_specs=None, names=None, workspace=None,
                            report_pdf=None, report_text=None, daily_root=None,
                            generated_at=None, include_file_lists=True):
    base = Path(workspace).resolve() if workspace is not None else workspace_root()
    names = names or load_name_map()
    inventory = inventory_cache_roots(root_specs, names=names, workspace=base)
    compact_inventory = {
        "summary": inventory["summary"],
        "roots": [_compact_inventory_root(root, include_files=include_file_lists)
                  for root in inventory["roots"]],
    }
    analysis = None
    if db is not None:
        analysis = analyze_cache_against_db(
            db, root_specs, names=names, workspace=base, include_pairs=True)
    pair_keys = analysis.pop("_matchedPairKeys", None) if analysis else None
    daily = inventory_daily_totals(
        daily_root, db=db, known_game_log_pairs=pair_keys, workspace=base)
    daily.pop("_mappedPairKeys", None)
    if not include_file_lists:
        daily["fileHashes"] = {"count": daily.get("uniqueFileHashes"),
                               "omitted": True}
    pdf_path = _resolve_optional_path(report_pdf, base, DEFAULT_REPORT_PDF)
    text_path = _resolve_optional_path(report_text, base, DEFAULT_REPORT_TEXT)
    pdf_info = _report_file_evidence(pdf_path, kind="pdf")
    text_info = _report_file_evidence(text_path, kind="text")
    edition = None
    edition_error = None
    games = None
    if db is not None:
        try:
            games, _ = schedule_games_from_db(db)
        except Exception as error:
            edition_error = f"schedule unavailable: {error}"
        if games is not None and ((pdf_info and pdf_info.get("exists")) or
                                  (text_info and text_info.get("exists"))):
            try:
                edition = build_report_edition(
                    pdf_path=(pdf_path if pdf_info and pdf_info.get("exists") else None),
                    text_path=(text_path if text_info and text_info.get("exists") else None),
                    names=names, games=games)
            except Exception as error:
                edition_error = str(error)
        elif games is not None:
            edition_error = (
                "no local report PDF/text file exists at the configured paths")
    else:
        # Without a DB schedule we can still report file presence/hashes but
        # cannot parse matchup/team coverage faithfully.
        edition_error = "database schedule required for report-edition parsing"
    stored_editions = load_report_editions(db) if db is not None else []
    editions_by_id = {}
    for item in stored_editions:
        editions_by_id[item.get("editionId")] = item
    if edition is not None:
        editions_by_id.setdefault(edition["editionId"], edition)
    edition_dates = sorted({item.get("reportDate") for item in editions_by_id.values()
                            if item.get("reportDate")})
    report_dates_in_payload = sorted({
        day for item in editions_by_id.values()
        for day in (item.get("reportDates") or []) if day})
    schedule_dates = sorted({game["date"] for game in (games or [])})
    covered_schedule_dates = [day for day in schedule_dates if day in edition_dates]
    missing_schedule_dates = [day for day in schedule_dates if day not in edition_dates]
    historical_series = {
        "localEditionParsed": bool(edition),
        "localEditionCount": 1 if edition else 0,
        "storedEditionCount": len(stored_editions),
        "distinctEditionIds": sorted(editions_by_id),
        "editionDatesCovered": edition_dates,
        "reportDatesInPayloads": report_dates_in_payload,
        "scheduleDatesWithGames": len(schedule_dates),
        "scheduleDatesWithEdition": len(covered_schedule_dates),
        "scheduleDatesMissingEditionCount": len(missing_schedule_dates),
        "missingHistoricalEditions": bool(
            not edition_dates or len(edition_dates) < 2 or missing_schedule_dates),
        "gapReason": (
            "No saved official pregame report edition files were found at the "
            "configured paths; a historical report-edition series is absent."
            if not edition_dates else
            ("Only one saved official pregame report edition was found locally "
             "(2026-11-16 02:15 ET). No historical report-edition series exists "
             "in data/research; past pregame statuses and clears cannot be "
             "reconstructed from this edition." if len(edition_dates) == 1 else
             "Saved editions cover a subset of schedule dates; see "
             "scheduleDatesMissingEditionCount.")),
    }
    other_evidence = scan_local_evidence(base)
    db_stats = database_coverage_stats(db) if db is not None else None
    default_rows = 0
    pbp_rows = 0
    team_rows = 0
    opp_rows = 0
    if db_stats is not None:
        for item in db_stats.get("playerAdvancedByVersion", []):
            if item["featureVersion"] == adv.FEATURE_VERSION:
                default_rows = item["rows"]
            if item["featureVersion"] == PBPSTATS_FEATURE_VERSION:
                pbp_rows = item["rows"]
        team_rows = sum(item["rows"] for item in
                        db_stats.get("teamAdvancedByVersion", []))
        opp_rows = db_stats.get("opportunity_features") or 0
    report_files_info = {
        "pdf": pdf_info, "text": text_info,
        "searchedReports": other_evidence["injuryReportFiles"],
    }
    manifest = {
        "schemaVersion": COVERAGE_SCHEMA_VERSION,
        "assignment": "A11b",
        "generatedAt": adv.utc_iso(generated_at),
        "workspaceRoot": str(base),
        "status": (
            "verified real PBP Stats player game-log cache imported under a "
            "separate explanatory-only feature version; report edition parsed "
            "and stored as compact coverage metadata; default feature version, "
            "forecasts, odds, refresh policy and pruning unchanged; tracking/"
            "opportunity/team feeds and historical report editions remain "
            "explicit gaps"),
        "searchedPaths": {
            "cacheRoots": [{"root": root["root"], "role": root["role"],
                            "path": root["path"], "exists": root["exists"]}
                           for root in inventory["roots"]],
            "dailyTotalsRoot": daily.get("path"),
            "reportPdf": str(pdf_path), "reportText": str(text_path),
            "localDataAndResearchRootsScanned": other_evidence["rootsScanned"],
        },
        "pbpStatsCache": {
            "endpoint": PBPSTATS_GAME_LOGS_ENDPOINT,
            "urlTemplate": (
                PBPSTATS_GAME_LOGS_ENDPOINT +
                "?Season=2025-26%2C2026-27&SeasonType=Regular+Season"
                "&EntityType=Player&EntityId=<playerId>"),
            "cacheFilenameRule": "sha256(url) + '.json.gz'",
            "verifiedRootCount": inventory["summary"]["existingRootCount"],
            "inventory": compact_inventory,
            "databaseMatching": analysis,
        },
        "dailyTotalsSecondary": daily,
        "otherLocalEvidence": other_evidence,
        "adapters": {
            "pbpStatsCache": {
                "featureVersion": PBPSTATS_FEATURE_VERSION,
                "provider": PBPSTATS_PROVIDER,
                "source": PBPSTATS_SOURCE,
                "module": "fantasy_projections.source_coverage",
                "table": "player_advanced_features",
                "definitions": pbpstats_definitions(),
                "availabilityRule": pbpstats_definitions()["availabilityRule"],
                "revisionPolicy": pbpstats_definitions()["revisionPolicy"],
            },
            "reportEdition": {
                "schemaVersion": REPORT_EDITION_SCHEMA_VERSION,
                "parserVersion": REPORT_EDITION_PARSER_VERSION,
                "module": "fantasy_projections.source_coverage",
                "inputsKeyPrefix": REPORT_EDITION_METADATA_PREFIX,
                "notes": (
                    "sources.parse_report return shape unchanged; existing "
                    "2-tuple/3-tuple callers and latest_injuries flow remain "
                    "untouched. Coverage payload captures explicit team "
                    "submission, NOT YET SUBMITTED, missing slots and matched "
                    "player reports for A14b handoff."),
            },
        },
        "database": db_stats,
        "imported": {
            "featureVersion": PBPSTATS_FEATURE_VERSION,
            "playerRowsInDatabase": pbp_rows,
            "teamRowsInDatabase": team_rows,
            "opportunityRowsInDatabase": opp_rows,
            "defaultFeatureVersion": adv.FEATURE_VERSION,
            "defaultFeatureVersionRowsInDatabase": default_rows,
            "defaultUntouched": default_rows == 0,
            "metadataKeys": ([key for key in db_stats.get("inputsKeys", [])
                              if key.startswith("advanced_features:" + PBPSTATS_FEATURE_VERSION + ":") or
                              key.startswith(COVERAGE_METADATA_PREFIX)]
                             if db_stats else []),
            "explanatoryOnly": True,
            "affectsDefaultForecast": False,
        },
        "reportEditions": {
            **report_files_info,
            "localEdition": summarize_report_edition(edition),
            "localEditionError": edition_error,
            "storedEditionKeys": [REPORT_EDITION_METADATA_PREFIX + item["editionId"]
                                  for item in stored_editions if item.get("editionId")],
            "storedEditions": [summarize_report_edition(item)
                               for item in stored_editions],
            "historicalSeries": historical_series,
            "missingHistoricalEditions": historical_series["missingHistoricalEditions"],
        },
        "evidenceGaps": {
            "trackingUnavailable": adv.TRACKING_UNAVAILABLE,
            "teamAdvancedFeatures": {
                "rowsInDatabase": team_rows,
                "reason": (
                    "No team-level advanced cache or team PBP Stats logs exist "
                    "locally; the verified cache contains player game logs only."),
            },
            "opportunityFeatures": {
                "rowsInDatabase": opp_rows,
                "blockers": [
                    "opportunities.py requires opponent team-game live-ball turnover and near-rim FGA rates per 100 plus complete team-game boxes; local PBP Stats cache has sparse player rows only (139 players, 9,530 matched player-game pairs; no team rows).",
                    "No raw play-by-play or team-game event archive is present locally (game_events table has no usable rows; no .parquet PBP files found in data/research).",
                    "Tracking-backed opportunity/rebound-chance inputs are absent from the provider payload and remain unavailable rather than fabricated.",
                ],
            },
            "rawPlayByPlayParquet": {
                "parquetFilesFoundInDataAndResearch": other_evidence["parquetFileCount"],
                "note": ("No local llimllib/ramiro Parquet feeds or NBA Stats "
                         "tracking exports were found."),
            },
            "historicalReportEditions": historical_series,
            "dailyTotalsSecondary": {
                "imported": False,
                "coverageIfUnioned": daily.get("unionCoveragePct"),
                "reason": daily.get("reasonNotImported"),
            },
        },
        "provenanceContract": {
            "featureVersion": PBPSTATS_FEATURE_VERSION,
            "observationTimestamp": (
                "verified cache file mtime UTC, earliest file for identical "
                "row content; raw microsecond sourceFileMtime retained per record"),
            "availabilityTimestamp": (
                "same as observedAt; actual local observation of cached "
                "provider response, not game date and not next-day proxy"),
            "revisionIdentity": (
                "existing player_advanced_features PK includes available_from; "
                "provider row content fingerprint and cache file sha256 retained; "
                "conflicting observations stored as separate revisions at their "
                "observed mtimes; ambiguous same-second conflicts rejected"),
            "defaultVersionProtected": (
                "store/read version advanced-pbpstats-cache-1; default "
                "advanced-box-pbp-1 readers/forecast/lookup unchanged"),
            "evidenceVsProxy": (
                "provider-observed counts/ratings/Usage/possessions stored as "
                "observed; sparse provider zero omission explicitly listed per "
                "row; rolling ratios recomputed from paired counts; unsupported "
                "tracking and proxies listed unavailable/missing"),
            "coordinationA13b": (
                "A13b should treat imported rows as observation source with "
                "sourceFileMtime/availableFrom distinct from game date; preserve "
                "append-only revisions and as-of reader over PK "
                "(game, player, feature_version, available_from); do not "
                "backdate corrections or add next-day proxies here."),
            "coordinationA14b": (
                "Report editions stored under inputs key "
                "source_coverage:a11b:report_edition:<editionId> with issued vs "
                "observed timestamps, explicit submitted/not_yet/missing team "
                "slots, matched player reports and parser cross-check. A14b can "
                "adopt this payload contract for durable edition history and "
                "clearing semantics; sources.parse_report return shape unchanged."),
        },
        "commands": {
            "probe": (
                "OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2 "
                "NUMEXPR_NUM_THREADS=2 <venv>/bin/python -m "
                "fantasy_projections.source_coverage probe"),
            "importCache": (
                "<venv>/bin/python -m fantasy_projections.source_coverage "
                "import-cache --db <temp-restored-db>"),
            "importReport": (
                "<venv>/bin/python -m fantasy_projections.source_coverage "
                "import-report --db <temp-restored-db>"),
            "manifest": (
                "<venv>/bin/python -m fantasy_projections.source_coverage "
                "manifest --db <temp-restored-db> --output <manifest.json>"),
            "lookup": (
                "<venv>/bin/python -m fantasy_projections.advanced_stats lookup "
                "--db <temp-restored-db> --version advanced-pbpstats-cache-1 "
                "--player <id> --as-of <origin> --date <target>"),
            "tests": (
                "<venv>/bin/python -m unittest fantasy_projections.test_source_coverage "
                "fantasy_projections.test_advanced_stats"),
        },
        "tests": {
            "module": "fantasy_projections/test_source_coverage.py",
            "command": (
                "OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2 "
                "NUMEXPR_NUM_THREADS=2 /home/aether/Documents/fantasy/"
                "fantasy-projections/fantasy_projections/.venv/bin/python "
                "-m unittest fantasy_projections.test_source_coverage"),
        },
    }
    return manifest


def store_manifest(db, manifest):
    _store_inputs_payload(db, MANIFEST_METADATA_KEY, manifest)
    return MANIFEST_METADATA_KEY


def _write_json(path, payload):
    if path is None:
        return
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, allow_nan=False,
                               indent=2) + "\n", encoding="utf-8")


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def _workspace_base(args):
    value = getattr(args, "workspace", None)
    return Path(value).resolve() if value is not None else workspace_root()


def _root_specs_arg(args):
    values = getattr(args, "root", None)
    if not values:
        return None
    return [_parse_root_arg(value, index) for index, value in enumerate(values)]


def _cli_names(args):
    return load_name_map(getattr(args, "names", None))


def _cmd_probe(args):
    base = _workspace_base(args)
    names = _cli_names(args)
    specs = _root_specs_arg(args)
    inventory = inventory_cache_roots(specs, names=names, workspace=base)
    daily_root = _resolve_optional_path(
        getattr(args, "daily_root", None), base, DEFAULT_DAILY_TOTALS_ROOT)
    pdf_path = _resolve_optional_path(
        getattr(args, "report_pdf", None), base, DEFAULT_REPORT_PDF)
    text_path = _resolve_optional_path(
        getattr(args, "report_text", None), base, DEFAULT_REPORT_TEXT)
    db = None
    analysis = None
    pairs = None
    try:
        if getattr(args, "db", None) is not None:
            db = sqlite3.connect(args.db)
            analysis = analyze_cache_against_db(
                db, specs, names=names, workspace=base, include_pairs=True)
            pairs = analysis.pop("_matchedPairKeys", None)
        daily = inventory_daily_totals(
            daily_root, db=db, known_game_log_pairs=pairs, workspace=base)
        daily.pop("_mappedPairKeys", None)
    finally:
        if db is not None:
            db.close()
    payload = {
        "schemaVersion": COVERAGE_SCHEMA_VERSION,
        "action": "probe",
        "workspaceRoot": str(base),
        "explanatoryOnly": True,
        "affectsDefaultForecast": False,
        "cacheInventory": {
            "summary": inventory["summary"],
            "roots": [_compact_inventory_root(root, include_files=True)
                      for root in inventory["roots"]],
        },
        "cacheDatabaseMatching": analysis,
        "dailyTotalsSecondary": daily,
        "reportFiles": {
            "pdf": _report_file_evidence(pdf_path, kind="pdf"),
            "text": _report_file_evidence(text_path, kind="text"),
        },
        "localEvidence": scan_local_evidence(base),
    }
    _write_json(getattr(args, "output", None), payload)
    return payload


def _cmd_import_cache(args):
    from .service import connect
    base = _workspace_base(args)
    names = _cli_names(args)
    specs = _root_specs_arg(args)
    with closing(connect(args.db)) as db:
        evidence = import_pbpstats_cache(
            db, specs, names=names, workspace=base,
            strict_url=not args.allow_unverified_url,
            observed_before=args.observed_before)
    _write_json(getattr(args, "output", None), evidence)
    return evidence


def _cmd_import_report(args):
    from .service import connect
    base = _workspace_base(args)
    names = _cli_names(args)
    pdf_path = _resolve_optional_path(
        getattr(args, "pdf", None), base, DEFAULT_REPORT_PDF)
    text_path = _resolve_optional_path(
        getattr(args, "text", None), base, DEFAULT_REPORT_TEXT)
    with closing(connect(args.db)) as db:
        games, _ = schedule_games_from_db(db)
        result = import_report_edition(
            db, pdf_path=pdf_path, text_path=text_path, names=names, games=games,
            observed_at_override=getattr(args, "observed_at", None))
    _write_json(getattr(args, "output", None), result)
    return result


def _cmd_manifest(args):
    from .service import connect
    base = _workspace_base(args)
    names = _cli_names(args)
    specs = _root_specs_arg(args)
    with closing(connect(args.db)) as db:
        manifest = build_coverage_manifest(
            db, root_specs=specs, names=names, workspace=base,
            report_pdf=getattr(args, "report_pdf", None),
            report_text=getattr(args, "report_text", None),
            daily_root=getattr(args, "daily_root", None),
            include_file_lists=not getattr(args, "no_file_lists", False))
        if not getattr(args, "no_store", False):
            store_manifest(db, manifest)
    _write_json(getattr(args, "output", None), manifest)
    return manifest


def _cmd_all(args):
    from .service import connect
    base = _workspace_base(args)
    names = _cli_names(args)
    specs = _root_specs_arg(args)
    pdf_path = _resolve_optional_path(
        getattr(args, "report_pdf", None), base, DEFAULT_REPORT_PDF)
    text_path = _resolve_optional_path(
        getattr(args, "report_text", None), base, DEFAULT_REPORT_TEXT)
    with closing(connect(args.db)) as db:
        cache_evidence = import_pbpstats_cache(
            db, specs, names=names, workspace=base,
            strict_url=not args.allow_unverified_url,
            observed_before=getattr(args, "observed_before", None))
        games, _ = schedule_games_from_db(db)
        report_result = import_report_edition(
            db, pdf_path=pdf_path, text_path=text_path, names=names, games=games,
            observed_at_override=getattr(args, "observed_at", None))
        manifest = build_coverage_manifest(
            db, root_specs=specs, names=names, workspace=base,
            report_pdf=pdf_path, report_text=text_path,
            daily_root=getattr(args, "daily_root", None),
            include_file_lists=not getattr(args, "no_file_lists", False))
        stored_key = None
        if not getattr(args, "no_store", False):
            stored_key = store_manifest(db, manifest)
    _write_json(getattr(args, "output", None), manifest)
    return {
        "schemaVersion": COVERAGE_SCHEMA_VERSION,
        "action": "all",
        "workspaceRoot": str(base),
        "cacheImport": cache_evidence,
        "reportImport": {
            "metadataKey": report_result["metadataKey"],
            "editionSummary": summarize_report_edition(report_result["edition"]),
        },
        "manifestStoredKey": stored_key,
        "manifest": manifest,
    }


def _build_parser():
    parser = argparse.ArgumentParser(
        prog="python3 -m fantasy_projections.source_coverage",
        description=("A11b local source coverage: verified PBP Stats cache, "
                     "official report editions and coverage manifest"))
    sub = parser.add_subparsers(dest="action", required=True)

    def add_cache_args(target):
        target.add_argument("--workspace", type=Path,
                            help="Workspace root containing data/ and research/")
        target.add_argument("--root", action="append", default=None,
                            metavar="LABEL=PATH",
                            help="Verified cache root (repeatable; default: six audited roots)")
        target.add_argument("--names", type=Path,
                            help="Player-name map (TS or JSON); defaults to the bundled NBA index")

    probe = sub.add_parser("probe", help="Inventory local evidence (read-only by default)")
    probe.add_argument("--db", type=Path, help="Optional restored DB to match cache rows")
    add_cache_args(probe)
    probe.add_argument("--daily-root", type=Path)
    probe.add_argument("--report-pdf", type=Path)
    probe.add_argument("--report-text", type=Path)
    probe.add_argument("--output", type=Path)

    cache = sub.add_parser("import-cache",
                           help="Import verified PBP Stats player logs under separate version")
    cache.add_argument("--db", type=Path, required=True)
    add_cache_args(cache)
    cache.add_argument("--allow-unverified-url", action="store_true",
                       help="Skip URL-unverified files and report them instead of failing closed")
    cache.add_argument("--observed-before",
                       help="Only import cache files modified at/before this ISO timestamp")
    cache.add_argument("--output", type=Path)

    report = sub.add_parser("import-report",
                            help="Parse/store one official report edition coverage payload")
    report.add_argument("--db", type=Path, required=True)
    report.add_argument("--workspace", type=Path)
    report.add_argument("--names", type=Path)
    report.add_argument("--pdf", type=Path)
    report.add_argument("--text", type=Path)
    report.add_argument("--observed-at", help="Override local observation timestamp (tests/corrections)")
    report.add_argument("--output", type=Path)

    manifest = sub.add_parser("manifest", help="Build coverage manifest (and store latest in DB)")
    manifest.add_argument("--db", type=Path, required=True)
    add_cache_args(manifest)
    manifest.add_argument("--daily-root", type=Path)
    manifest.add_argument("--report-pdf", type=Path)
    manifest.add_argument("--report-text", type=Path)
    manifest.add_argument("--no-store", action="store_true")
    manifest.add_argument("--no-file-lists", action="store_true")
    manifest.add_argument("--output", type=Path)

    all_cmd = sub.add_parser("all", help="Import verified cache + report edition + manifest")
    all_cmd.add_argument("--db", type=Path, required=True)
    add_cache_args(all_cmd)
    all_cmd.add_argument("--daily-root", type=Path)
    all_cmd.add_argument("--report-pdf", type=Path)
    all_cmd.add_argument("--report-text", type=Path)
    all_cmd.add_argument("--allow-unverified-url", action="store_true")
    all_cmd.add_argument("--observed-before")
    all_cmd.add_argument("--observed-at")
    all_cmd.add_argument("--no-store", action="store_true")
    all_cmd.add_argument("--no-file-lists", action="store_true")
    all_cmd.add_argument("--output", type=Path)
    return parser


def main(argv=None):
    parser = _build_parser()
    args = parser.parse_args(argv)
    if args.action == "probe":
        result = _cmd_probe(args)
    elif args.action == "import-cache":
        result = _cmd_import_cache(args)
    elif args.action == "import-report":
        result = _cmd_import_report(args)
    elif args.action == "manifest":
        result = _cmd_manifest(args)
    elif args.action == "all":
        result = _cmd_all(args)
    else:
        parser.error("unknown action")
    print(json.dumps(result, ensure_ascii=False, allow_nan=False, indent=2))


if __name__ == "__main__":
    main()
