#!/usr/bin/env python3
"""Fetch timestamped NBA.com player-bio evidence for the replay cohort.

Task 2 (eval online 2026-12-30) -- post-hoc identity evidence for cohort labels
only. It is NOT a forecast input.

What it does
------------
1. Reads the unique player IDs from the read-only replay database
   (``appearances`` UNION ``appearance_revisions``; both use the ``player``
   column) via a ``file:...?mode=ro`` SQLite URI.
2. Fetches ``https://www.nba.com/player/{playerId}`` with a normal browser
   User-Agent, a timeout, bounded concurrency (2-4 workers), polite pacing,
   and at most 2 retries (with exponential backoff) for transient HTTP,
   network, and page-parse failures.
3. Parses the embedded ``__NEXT_DATA__`` JSON (not regexes for the fields)
   and extracts only ``props.pageProps.player.info`` bio fields. No raw HTML
   is retained; ``pageSha256`` identifies the exact page bytes fetched.
4. Writes one gzipped JSONL (``bios.jsonl.gz``, deterministic gzip header) and
   a summary ``manifest.json`` next to it.

Default outputs
---------------
``data/eval/20261230/online-role-updates/player-bios/bios.jsonl.gz``
``data/eval/20261230/online-role-updates/player-bios/manifest.json``

Examples
--------
::

    python3 implementation/scripts/eval_online_20261230_fetch_bios.py
    python3 implementation/scripts/eval_online_20261230_fetch_bios.py \
        --limit 5 --concurrency 2 --output /tmp/nba-bios-pilot
    python3 implementation/scripts/eval_online_20261230_fetch_bios.py \
        --db /tmp/test.sqlite3 --output /tmp/nba-bios-pilot

Only the new script and the two default output files are written by a normal
run. The input database is opened ``mode=ro`` and is never modified.
"""

from __future__ import annotations

import argparse
import gzip
import hashlib
import http.client
import json
import os
import re
import sqlite3
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
import zlib
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
from html.parser import HTMLParser
from pathlib import Path
from typing import Any


SCRIPT_PATH = Path(__file__).resolve()
PROJECT_ROOT = SCRIPT_PATH.parents[2]

DEFAULT_DB_PATH = (
    PROJECT_ROOT
    / "data"
    / "eval"
    / "20261229"
    / "dec16-29"
    / "working"
    / "coverage.sqlite3"
)
DEFAULT_OUTPUT_DIR = (
    PROJECT_ROOT
    / "data"
    / "eval"
    / "20261230"
    / "online-role-updates"
    / "player-bios"
)

PLAYER_URL_TEMPLATE = "https://www.nba.com/player/{player_id}"
USER_AGENT = (
    "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 "
    "(KHTML, like Gecko) Chrome/131.0.0.0 Safari/537.36"
)
REQUEST_HEADERS = {
    "User-Agent": USER_AGENT,
    "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8",
    "Accept-Language": "en-US,en;q=0.9",
    "Accept-Encoding": "identity",
}

MAX_RETRIES = 2
DEFAULT_CONCURRENCY = 3
MIN_CONCURRENCY = 2
MAX_CONCURRENCY = 4
DEFAULT_TIMEOUT_SECONDS = 30.0
DEFAULT_REQUEST_DELAY_SECONDS = 0.2
RETRY_BASE_SECONDS = 1.5
RETRY_MAX_SECONDS = 6.0
# 403 is retried only when the request is still on the requested player URL;
# a 403 after a redirect away (e.g. to /players) is classified as missing.
TRANSIENT_HTTP_STATUSES = frozenset({403, 408, 425, 429, 500, 502, 503, 504})
MISSING_ERROR_KINDS = frozenset({"missing_player", "no_player_info"})

BIO_FIELDS = (
    "name",
    "draftYear",
    "draftRound",
    "draftNumber",
    "draftStatus",
    "seasonExp",
    "seasons",
    "firstSeasonYear",
    "rookieSeasonYear",
    "fromYear",
    "toYear",
    "birthdate",
    "country",
    "teamId",
    "teamAbbreviation",
)

_SEASON_YEAR_RE = re.compile(r"(\d{4})$")
_BIRTHDATE_RE = re.compile(
    r"^(\d{4}-\d{2}-\d{2})(?:[T ]00:00:00(?:\.0+)?(?:Z|[+-]00:?00)?)?$"
)
_INT_RE = re.compile(r"[+-]?\d+")
_NEXT_DATA_RE = re.compile(
    r'<script\b[^>]*\bid=["\']__NEXT_DATA__["\'][^>]*>(.*?)</script>',
    re.IGNORECASE | re.DOTALL,
)


# ---------------------------------------------------------------------------
# Small helpers
# ---------------------------------------------------------------------------


def utc_now() -> str:
    """UTC timestamp with millisecond precision, e.g. 2026-12-30T02:14:07.123Z."""
    return (
        datetime.now(timezone.utc).isoformat(timespec="milliseconds").replace("+00:00", "Z")
    )


def display_path(path: Path) -> str:
    """Project-relative path when possible, otherwise absolute."""
    resolved = path.resolve()
    try:
        return str(resolved.relative_to(PROJECT_ROOT))
    except ValueError:
        return str(resolved)


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def player_sort_key(player_id: str) -> tuple[int, int, str]:
    if player_id.isdigit():
        return (0, int(player_id), "")
    return (1, 0, player_id)


def _jitter(player_id: str, attempt: int) -> float:
    """Deterministic 0-0.5s jitter, so retries/pacing do not synchronize."""
    digest = hashlib.sha256(f"{player_id}:{attempt}".encode("utf-8")).hexdigest()
    return (int(digest[:6], 16) / 0xFFFFFF) * 0.5


def _retry_delay(player_id: str, retry_number: int) -> float:
    """Backoff after failed attempt number ``retry_number`` (1 or 2)."""
    base = min(RETRY_MAX_SECONDS, RETRY_BASE_SECONDS * (2 ** (retry_number - 1)))
    return base + _jitter(player_id, retry_number)


def _is_present(value: Any) -> bool:
    if value is None:
        return False
    if isinstance(value, str):
        return bool(value.strip())
    if isinstance(value, (list, dict, tuple)):
        return len(value) > 0
    return True


# ---------------------------------------------------------------------------
# Read-only replay database
# ---------------------------------------------------------------------------


def read_db_players(db_path: Path) -> dict[str, Any]:
    """Read unique player IDs from the coverage DB using a read-only URI."""
    resolved = db_path.expanduser().resolve()
    if not resolved.is_file():
        raise SystemExit(f"coverage database not found: {resolved}")
    uri = resolved.as_uri() + "?mode=ro"
    conn = sqlite3.connect(uri, uri=True, timeout=30.0)
    try:
        conn.execute("PRAGMA query_only = ON")
        rows = conn.execute(
            "SELECT DISTINCT player FROM appearances "
            "UNION "
            "SELECT DISTINCT player FROM appearance_revisions"
        ).fetchall()
        appearances_unique = int(
            conn.execute("SELECT COUNT(DISTINCT player) FROM appearances").fetchone()[0]
        )
        revisions_unique = int(
            conn.execute(
                "SELECT COUNT(DISTINCT player) FROM appearance_revisions"
            ).fetchone()[0]
        )
        revisions_only = [
            str(row[0]).strip()
            for row in conn.execute(
                "SELECT DISTINCT player FROM appearance_revisions "
                "EXCEPT "
                "SELECT DISTINCT player FROM appearances"
            ).fetchall()
            if row[0] is not None and str(row[0]).strip()
        ]
    finally:
        conn.close()

    ids = sorted(
        {
            str(row[0]).strip()
            for row in rows
            if row[0] is not None and str(row[0]).strip()
        },
        key=player_sort_key,
    )
    return {
        "resolvedPath": resolved,
        "uri": uri,
        "uniqueIds": ids,
        "appearancesUnique": appearances_unique,
        "revisionsUnique": revisions_unique,
        "revisionOnlyIds": sorted(revisions_only, key=player_sort_key),
        "nonNumericIds": [pid for pid in ids if not pid.isdigit()],
        "unionRowCount": len(rows),
    }


def db_file_metadata(resolved: Path) -> dict[str, Any]:
    metadata: dict[str, Any] = {
        "path": display_path(resolved),
        "resolvedPath": str(resolved),
        "sha256": sha256_file(resolved),
        "sizeBytes": resolved.stat().st_size,
    }
    wal_path = Path(str(resolved) + "-wal")
    if wal_path.exists():
        wal_bytes = wal_path.stat().st_size
        metadata["walPath"] = str(wal_path)
        metadata["walBytes"] = wal_bytes
        if wal_bytes:
            metadata["walSha256"] = sha256_file(wal_path)
    return metadata


# ---------------------------------------------------------------------------
# NBA.com page parsing
# ---------------------------------------------------------------------------


class _NextDataParser(HTMLParser):
    """Capture the raw text of <script id="__NEXT_DATA__">."""

    def __init__(self) -> None:
        super().__init__(convert_charrefs=False)
        self.found = False
        self._capturing = False
        self._chunks: list[str] = []

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        if self.found or tag.lower() != "script":
            return
        attr = {name.lower(): value for name, value in attrs}
        if attr.get("id") == "__NEXT_DATA__":
            self.found = True
            self._capturing = True

    def handle_data(self, data: str) -> None:
        if self._capturing:
            self._chunks.append(data)

    def handle_endtag(self, tag: str) -> None:
        if self._capturing and tag.lower() == "script":
            self._capturing = False

    def value(self) -> str:
        return "".join(self._chunks)


def extract_next_data_candidates(html: str) -> list[str]:
    """Locate the __NEXT_DATA__ script payload; HTMLParser first, regex fallback."""
    candidates: list[str] = []
    try:
        parser = _NextDataParser()
        parser.feed(html)
        parser.close()
        if parser.found:
            text = parser.value()
            if text.strip():
                candidates.append(text)
    except Exception:
        pass
    match = _NEXT_DATA_RE.search(html)
    if match:
        text = match.group(1)
        if text.strip() and text not in candidates:
            candidates.append(text)
    return candidates


def _find_player_info(data: Any) -> dict[str, Any] | None:
    node: Any = data
    for key in ("props", "pageProps", "player", "info"):
        if not isinstance(node, dict):
            return None
        node = node.get(key)
    return node if isinstance(node, dict) and node else None


def parse_player_info(html: str) -> tuple[dict[str, Any] | None, str | None, str | None]:
    """Return (info, error_kind, error_message) from an NBA.com player page."""
    candidates = extract_next_data_candidates(html)
    if not candidates:
        return None, "no_next_data", "__NEXT_DATA__ script tag not found in page"
    last_json_error: str | None = None
    parsed_any_json = False
    for text in candidates:
        try:
            data = json.loads(text)
        except Exception as exc:  # noqa: BLE001 - report the parse failure, do not crash
            last_json_error = f"json.loads failed: {type(exc).__name__}: {exc}"
            continue
        parsed_any_json = True
        info = _find_player_info(data)
        if info is not None:
            return info, None, None
    if parsed_any_json:
        return (
            None,
            "no_player_info",
            "__NEXT_DATA__ JSON parsed but props.pageProps.player.info is missing or empty",
        )
    return None, "parse_error", last_json_error or "unable to parse __NEXT_DATA__ JSON"


def _normalize_int(value: Any) -> int | None:
    if isinstance(value, bool) or value is None:
        return None
    if isinstance(value, int):
        return value
    if isinstance(value, float):
        return int(value) if value.is_integer() else None
    if isinstance(value, str):
        text = value.strip()
        if _INT_RE.fullmatch(text):
            try:
                return int(text)
            except ValueError:
                return None
    return None


def _normalize_str(value: Any) -> str | None:
    if value is None:
        return None
    text = str(value).strip()
    return text if text else None


def _season_year(value: Any) -> int | None:
    """'12017' -> 2017 (trailing four-digit season-start year)."""
    if value is None:
        return None
    text = str(value).strip()
    if not text.isdigit():
        return None
    if not _SEASON_YEAR_RE.search(text):
        return None
    year = int(text[-4:])
    return year if 1946 <= year <= 2100 else None


def _normalize_birthdate(value: Any) -> str | None:
    text = _normalize_str(value)
    if text is None:
        return None
    match = _BIRTHDATE_RE.match(text)
    return match.group(1) if match else text


def _draft_status(raw_draft_year: Any, draft_year: int | None) -> str:
    text = _normalize_str(raw_draft_year)
    if text is None:
        return "unknown"
    if text.lower() == "undrafted":
        return "undrafted"
    if draft_year is not None and draft_year > 0:
        return "drafted"
    return "unknown"


def _display_name(info: dict[str, Any]) -> str | None:
    name = _normalize_str(info.get("DISPLAY_FIRST_LAST"))
    if name is not None:
        return name
    first = _normalize_str(info.get("FIRST_NAME"))
    last = _normalize_str(info.get("LAST_NAME"))
    parts = [part for part in (first, last) if part]
    return " ".join(parts) if parts else None


# ---------------------------------------------------------------------------
# Fetching
# ---------------------------------------------------------------------------


def player_url(player_id: str) -> str:
    return PLAYER_URL_TEMPLATE.format(
        player_id=urllib.parse.quote(str(player_id), safe="")
    )


def _redirected_away(requested_url: str, final_url: str) -> bool:
    try:
        requested_path = urllib.parse.urlsplit(requested_url).path.rstrip("/")
        final_path = urllib.parse.urlsplit(final_url).path.rstrip("/")
    except ValueError:
        return False
    if not final_path:
        return False
    return final_path != requested_path and not final_path.startswith(
        requested_path + "/"
    )


def _is_missing_player(requested_url: str, final_url: str, status: int | None) -> bool:
    if status in (404, 410):
        return True
    if status in (403, 404) and _redirected_away(requested_url, final_url):
        return True
    return False


def _decompress_body(body: bytes, content_encoding: str) -> bytes:
    encoding = (content_encoding or "").strip().lower()
    if encoding in ("", "identity"):
        return body
    if encoding == "gzip":
        return gzip.decompress(body)
    if encoding == "deflate":
        try:
            return zlib.decompress(body)
        except zlib.error:
            return zlib.decompress(body, -zlib.MAX_WBITS)
    return body


def _decode_html(body: bytes, charset: str | None) -> str:
    try:
        return body.decode(charset or "utf-8", errors="replace")
    except LookupError:
        return body.decode("utf-8", errors="replace")


def _build_bio_record(
    *,
    player_id: str,
    url: str,
    final_url: str,
    status: int,
    body: bytes,
    info: dict[str, Any],
    attempts: int,
    fetched_at: str,
) -> dict[str, Any]:
    seasons_raw = info.get("SEASONS")
    seasons: list[str] = []
    if isinstance(seasons_raw, list):
        seasons = [str(item) for item in seasons_raw if item is not None]
    season_years = [year for year in (_season_year(item) for item in seasons) if year is not None]
    first_season_year = min(season_years) if season_years else None
    draft_year = _normalize_int(info.get("DRAFT_YEAR"))
    record: dict[str, Any] = {
        "playerId": player_id,
        "url": url,
        "fetchedAtUtc": fetched_at,
        "pageSha256": sha256_bytes(body),
        "httpStatus": int(status),
        "name": _display_name(info),
        "draftYear": draft_year,
        "draftRound": _normalize_int(info.get("DRAFT_ROUND")),
        "draftNumber": _normalize_int(info.get("DRAFT_NUMBER")),
        "draftStatus": _draft_status(info.get("DRAFT_YEAR"), draft_year),
        "seasonExp": _normalize_int(info.get("SEASON_EXP")),
        "seasons": seasons,
        "firstSeasonYear": first_season_year,
        "rookieSeasonYear": first_season_year,
        "fromYear": _normalize_int(info.get("FROM_YEAR")),
        "toYear": _normalize_int(info.get("TO_YEAR")),
        "birthdate": _normalize_birthdate(info.get("BIRTHDATE")),
        "country": _normalize_str(info.get("COUNTRY")),
        "teamId": _normalize_int(info.get("TEAM_ID")),
        "teamAbbreviation": _normalize_str(info.get("TEAM_ABBREVIATION")),
        "attempts": attempts,
    }
    if final_url != url:
        record["finalUrl"] = final_url
    return record


def _build_error_record(
    *,
    player_id: str,
    url: str,
    final_url: str | None,
    status: int | None,
    body: bytes | None,
    fetched_at: str,
    error_kind: str,
    error: str,
    attempts: int,
) -> dict[str, Any]:
    record: dict[str, Any] = {
        "playerId": player_id,
        "url": url,
        "fetchedAtUtc": fetched_at,
        "pageSha256": sha256_bytes(body) if body else None,
        "httpStatus": status,
        "error": error,
        "errorKind": error_kind,
        "attempts": attempts,
    }
    if final_url and final_url != url:
        record["finalUrl"] = final_url
    return record


def fetch_player_bio(
    player_id: str,
    *,
    timeout: float,
) -> dict[str, Any]:
    """Fetch and parse one player page; failures are explicit, never fabricated."""
    url = player_url(player_id)
    last_status: int | None = None
    last_final_url: str | None = None
    last_body: bytes | None = None
    last_fetched_at = utc_now()
    last_kind = "unknown_error"
    last_error = "no request was attempted"
    attempts = 0

    for attempt in range(1, MAX_RETRIES + 2):
        attempts = attempt
        retryable = False
        try:
            request = urllib.request.Request(url, headers=REQUEST_HEADERS, method="GET")
            with urllib.request.urlopen(request, timeout=timeout) as response:
                status = int(response.status)
                final_url = response.geturl() or url
                raw_body = response.read()
                content_encoding = response.headers.get("Content-Encoding", "")
                charset = response.headers.get_content_charset()
            fetched_at = utc_now()
            try:
                body = _decompress_body(raw_body, content_encoding)
            except Exception as exc:  # noqa: BLE001
                last_status = status
                last_final_url = final_url
                last_body = raw_body
                last_fetched_at = fetched_at
                last_kind = "parse_error"
                last_error = f"response decompression failed: {type(exc).__name__}: {exc}"
                retryable = True
            else:
                last_status = status
                last_final_url = final_url
                last_body = body
                last_fetched_at = fetched_at
                html = _decode_html(body, charset)
                info, error_kind, error_message = parse_player_info(html)
                if info is not None:
                    return _build_bio_record(
                        player_id=player_id,
                        url=url,
                        final_url=final_url,
                        status=status,
                        body=body,
                        info=info,
                        attempts=attempt,
                        fetched_at=fetched_at,
                    )
                last_kind = error_kind or "parse_error"
                last_error = error_message or "page parse failed"
                retryable = True
        except urllib.error.HTTPError as exc:
            status = int(exc.code)
            final_url = exc.geturl() or url
            try:
                body = exc.read()
            except Exception:  # noqa: BLE001 - body is evidence, not required
                body = b""
            fetched_at = utc_now()
            last_status = status
            last_final_url = final_url
            last_body = body
            last_fetched_at = fetched_at
            if _is_missing_player(url, final_url, status):
                last_kind = "missing_player"
                last_error = f"player page unavailable: HTTP {status}"
                if final_url != url:
                    last_error += f" (redirected to {final_url})"
                retryable = False
            else:
                last_kind = "http_error"
                last_error = f"HTTP {status} from {final_url}"
                retryable = status in TRANSIENT_HTTP_STATUSES
        except (
            urllib.error.URLError,
            TimeoutError,
            ConnectionError,
            OSError,
            http.client.HTTPException,
        ) as exc:
            fetched_at = utc_now()
            last_status = None
            last_final_url = None
            last_body = None
            last_fetched_at = fetched_at
            last_kind = "network_error"
            reason = getattr(exc, "reason", None)
            detail = reason if reason is not None else str(exc)
            last_error = f"network error: {type(exc).__name__}: {detail}"
            retryable = True
        except Exception as exc:  # noqa: BLE001 - never lose a player record
            fetched_at = utc_now()
            last_status = None
            last_final_url = None
            last_body = None
            last_fetched_at = fetched_at
            last_kind = "request_error"
            last_error = f"request error: {type(exc).__name__}: {exc}"
            retryable = False

        if retryable and attempt <= MAX_RETRIES:
            time.sleep(_retry_delay(player_id, attempt))
            continue
        break

    return _build_error_record(
        player_id=player_id,
        url=url,
        final_url=last_final_url,
        status=last_status,
        body=last_body,
        fetched_at=last_fetched_at,
        error_kind=last_kind,
        error=last_error,
        attempts=attempts,
    )


def _internal_error_record(player_id: str, exc: BaseException) -> dict[str, Any]:
    url = player_url(player_id)
    return _build_error_record(
        player_id=player_id,
        url=url,
        final_url=None,
        status=None,
        body=None,
        fetched_at=utc_now(),
        error_kind="internal_error",
        error=f"internal error: {type(exc).__name__}: {exc}",
        attempts=0,
    )


def _worker(player_id: str, timeout: float, request_delay: float) -> dict[str, Any]:
    try:
        record = fetch_player_bio(player_id, timeout=timeout)
    except Exception as exc:  # noqa: BLE001
        record = _internal_error_record(player_id, exc)
    finally:
        if request_delay > 0:
            time.sleep(request_delay + _jitter(player_id, 0))
    return record


# ---------------------------------------------------------------------------
# Output
# ---------------------------------------------------------------------------


def write_jsonl_gz(path: Path, records: list[dict[str, Any]]) -> None:
    """Write deterministic gzip (mtime=0, no embedded filename), atomically."""
    path.parent.mkdir(parents=True, exist_ok=True)
    temp_path = path.with_name(f".{path.name}.tmp.{os.getpid()}")
    try:
        with open(temp_path, "wb") as raw:
            with gzip.GzipFile(
                filename="", mode="wb", fileobj=raw, mtime=0, compresslevel=9
            ) as gz:
                for record in records:
                    line = json.dumps(record, ensure_ascii=False, separators=(",", ":"))
                    gz.write(line.encode("utf-8"))
                    gz.write(b"\n")
        os.replace(temp_path, path)
    finally:
        if temp_path.exists():
            try:
                temp_path.unlink()
            except OSError:
                pass


def write_json_atomic(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temp_path = path.with_name(f".{path.name}.tmp.{os.getpid()}")
    try:
        with open(temp_path, "w", encoding="utf-8") as handle:
            json.dump(payload, handle, indent=2, ensure_ascii=False)
            handle.write("\n")
        os.replace(temp_path, path)
    finally:
        if temp_path.exists():
            try:
                temp_path.unlink()
            except OSError:
                pass


def _sorted_counter(counter: Counter[str], numeric: bool = False) -> dict[str, int]:
    if numeric:
        keys = sorted(counter, key=lambda key: (0, int(key)) if key.isdigit() else (1, key))
    else:
        keys = sorted(counter)
    return {key: int(counter[key]) for key in keys}


def build_manifest(
    *,
    records: list[dict[str, Any]],
    selected_ids: list[str],
    all_ids: list[str],
    db_players: dict[str, Any],
    db_metadata: dict[str, Any],
    args: argparse.Namespace,
    jsonl_path: Path,
    manifest_path: Path,
    started_at: str,
    generated_at: str,
    elapsed_seconds: float,
    script_sha256: str,
) -> dict[str, Any]:
    ok_records = [record for record in records if "error" not in record]
    failed_records = [record for record in records if "error" in record]
    error_kind_counts = Counter(
        str(record.get("errorKind") or "unknown") for record in failed_records
    )
    missing_count = sum(
        1 for record in failed_records if record.get("errorKind") in MISSING_ERROR_KINDS
    )
    http_status_counts = Counter(
        "none" if record.get("httpStatus") is None else str(record.get("httpStatus"))
        for record in records
    )
    attempt_counts = Counter(str(record.get("attempts")) for record in records)
    draft_status_counts = Counter(
        str(record.get("draftStatus")) for record in ok_records
    )
    first_season_counts = Counter(
        str(record["firstSeasonYear"])
        for record in ok_records
        if record.get("firstSeasonYear") is not None
    )
    season_exp_values = [
        record["seasonExp"] for record in ok_records if record.get("seasonExp") is not None
    ]
    first_season_values = [
        record["firstSeasonYear"]
        for record in ok_records
        if record.get("firstSeasonYear") is not None
    ]

    field_availability: dict[str, Any] = {}
    for field in BIO_FIELDS:
        present = sum(1 for record in ok_records if _is_present(record.get(field)))
        field_availability[field] = {
            "present": present,
            "missing": len(ok_records) - present,
            "shareOfOk": round(present / len(ok_records), 4) if ok_records else None,
            "shareOfTotal": round(present / len(records), 4) if records else None,
        }

    jsonl_metadata = {
        "path": display_path(jsonl_path),
        "resolvedPath": str(jsonl_path.resolve()),
        "sha256": sha256_file(jsonl_path),
        "bytes": jsonl_path.stat().st_size,
        "records": len(records),
    }
    manifest_metadata = {
        "path": display_path(manifest_path),
        "resolvedPath": str(manifest_path.resolve()),
    }

    return {
        "schemaVersion": "nba-player-bio-evidence/v1",
        "generatedAtUtc": generated_at,
        "startedAtUtc": started_at,
        "elapsedSeconds": round(elapsed_seconds, 3),
        "evidenceScope": (
            "Post-hoc career-start / rookie identity evidence for cohort labels only; "
            "NOT a forecast input."
        ),
        "source": {
            "name": "NBA.com player profile pages",
            "urlTemplate": PLAYER_URL_TEMPLATE,
            "extraction": (
                "HTML <script id=\"__NEXT_DATA__\"> JSON -> "
                "props.pageProps.player.info"
            ),
            "retention": (
                "No raw HTML retained. bios.jsonl.gz stores normalized bio fields, "
                "fetch timestamp, HTTP status, page SHA-256, and explicit errors."
            ),
        },
        "script": {
            "path": display_path(SCRIPT_PATH),
            "resolvedPath": str(SCRIPT_PATH),
            "sha256": script_sha256,
            "bytes": SCRIPT_PATH.stat().st_size,
        },
        "database": {
            **db_metadata,
            "readOnlyUri": db_players["uri"],
            "tables": {
                "appearances": {"uniquePlayers": db_players["appearancesUnique"]},
                "appearance_revisions": {
                    "uniquePlayers": db_players["revisionsUnique"]
                },
            },
            "unionQuery": (
                "SELECT DISTINCT player FROM appearances UNION "
                "SELECT DISTINCT player FROM appearance_revisions"
            ),
            "unionUniquePlayers": len(all_ids),
            "revisionOnlyPlayerIds": db_players["revisionOnlyIds"],
            "nonNumericPlayerIds": db_players["nonNumericIds"],
            "duplicateIdsRemoved": db_players["unionRowCount"] - len(all_ids),
        },
        "selection": {
            "limit": args.limit,
            "selectedPlayers": len(selected_ids),
            "dbUniquePlayers": len(all_ids),
            "ordering": "numeric player id ascending",
        },
        "counts": {
            "total": len(records),
            "ok": len(ok_records),
            "failed": len(failed_records),
            "missing": missing_count,
            "failedOther": len(failed_records) - missing_count,
            "dbUniquePlayers": len(all_ids),
            "selectedPlayers": len(selected_ids),
            "parseSuccessRate": (
                round(len(ok_records) / len(records), 4) if records else None
            ),
            "definitions": {
                "ok": "page fetched and props.pageProps.player.info parsed",
                "failed": "all records other than ok",
                "missing": "failed records with errorKind in missing_player|no_player_info",
                "failedOther": "failed records that are not missing (HTTP/network/parse/internal)",
            },
        },
        "httpStatusCounts": _sorted_counter(http_status_counts),
        "errorKindCounts": _sorted_counter(error_kind_counts),
        "attemptCounts": _sorted_counter(attempt_counts, numeric=True),
        "failedPlayers": [
            {
                "playerId": record["playerId"],
                "errorKind": record.get("errorKind"),
                "httpStatus": record.get("httpStatus"),
                "attempts": record.get("attempts"),
                "finalUrl": record.get("finalUrl"),
                "error": record.get("error"),
            }
            for record in failed_records
        ],
        "fieldAvailability": {
            "basis": (
                "ok records only; present = non-null and non-empty string/list; "
                "0 counts as present"
            ),
            "okRecords": len(ok_records),
            "fields": field_availability,
        },
        "distributions": {
            "draftStatusCounts": _sorted_counter(draft_status_counts),
            "firstSeasonYearCounts": _sorted_counter(first_season_counts, numeric=True),
            "firstSeasonYearMissingOkRecords": len(ok_records)
            - len(first_season_values),
            "firstSeasonYearMin": min(first_season_values)
            if first_season_values
            else None,
            "firstSeasonYearMax": max(first_season_values)
            if first_season_values
            else None,
            "rookieSeasonYearEqualsFirstSeasonYear": all(
                record.get("rookieSeasonYear") == record.get("firstSeasonYear")
                for record in ok_records
            ),
            "seasonExpMin": min(season_exp_values) if season_exp_values else None,
            "seasonExpMax": max(season_exp_values) if season_exp_values else None,
        },
        "normalization": {
            "numericStrings": "Numeric strings are parsed to integers.",
            "blankStrings": "Empty/whitespace strings become null.",
            "draftFields": (
                "DRAFT_YEAR/DRAFT_ROUND/DRAFT_NUMBER parsed to ints; "
                "'Undrafted' becomes null with draftStatus='undrafted'; "
                "other non-numeric values become null with draftStatus='unknown'."
            ),
            "firstSeasonYear": (
                "Minimum trailing four-digit season-start year across SEASONS "
                "(e.g. '12017' -> 2017); null when SEASONS is empty; "
                "rookieSeasonYear is set equal to firstSeasonYear."
            ),
            "birthdate": (
                "Midnight ISO timestamps are reduced to YYYY-MM-DD; other values kept as-is."
            ),
            "seasons": "Raw SEASONS strings, in page order.",
        },
        "network": {
            "urlTemplate": PLAYER_URL_TEMPLATE,
            "userAgent": USER_AGENT,
            "timeoutSeconds": args.timeout,
            "maxRetries": MAX_RETRIES,
            "retryBackoff": (
                f"{RETRY_BASE_SECONDS}s then {RETRY_BASE_SECONDS * 2}s "
                "(capped at 6s), plus deterministic 0-0.5s jitter"
            ),
            "concurrency": args.concurrency,
            "requestDelaySeconds": args.delay,
            "transientHttpStatuses": sorted(TRANSIENT_HTTP_STATUSES),
            "retryOn": (
                "network/timeout errors, transient HTTP statuses while still on "
                "the player URL, decompression/JSON/NEXT_DATA/player-info parse failures"
            ),
        },
        "outputs": {
            "biosJsonlGz": jsonl_metadata,
            "manifest": manifest_metadata,
        },
        "notes": [
            (
                "Post-hoc identity/career-start evidence for cohort labels only; "
                "must not be used as a forecast input."
            ),
            (
                "teamId/teamAbbreviation are the current team shown on the profile "
                "page at fetch time (0/null = no current team, e.g. free agent), "
                "not historical team-at-date evidence."
            ),
            (
                "firstSeasonYear is the first season found in the page's SEASONS "
                "list, which is not necessarily the draft year (draft-and-stash or "
                "undrafted players can differ)."
            ),
            (
                "Some 2026 draftees have an empty SEASONS list at fetch time, so "
                "firstSeasonYear/rookieSeasonYear are null; fromYear and draftYear "
                "are still recorded where available."
            ),
            (
                "pageSha256 hashes the final HTTP response body (including an "
                "error/challenge page if one was served) and is null when no body "
                "was received."
            ),
            (
                "Unknown player IDs redirect to /players, which returns HTTP 403; "
                "those are recorded as errorKind='missing_player' with the final URL."
            ),
            (
                "Re-running produces a new timestamped snapshot; page content can "
                "change between runs."
            ),
        ],
    }


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Fetch NBA.com player bio evidence (__NEXT_DATA__) for the unique "
            "player IDs in the coverage database."
        )
    )
    parser.add_argument(
        "--db",
        type=Path,
        default=DEFAULT_DB_PATH,
        help=f"coverage SQLite DB opened read-only (default: {display_path(DEFAULT_DB_PATH)})",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=DEFAULT_OUTPUT_DIR,
        help=(
            "output directory (default: "
            f"{display_path(DEFAULT_OUTPUT_DIR)}); if it ends in .gz, it is used "
            "as the JSONL.GZ path and manifest.json is written beside it"
        ),
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="process only the first N player IDs in numeric order (for testing)",
    )
    parser.add_argument(
        "--concurrency",
        type=int,
        default=DEFAULT_CONCURRENCY,
        choices=range(MIN_CONCURRENCY, MAX_CONCURRENCY + 1),
        help=(
            f"bounded concurrent requests, {MIN_CONCURRENCY}-{MAX_CONCURRENCY} "
            f"(default: {DEFAULT_CONCURRENCY})"
        ),
    )
    parser.add_argument(
        "--timeout",
        type=float,
        default=DEFAULT_TIMEOUT_SECONDS,
        help=f"per-request timeout in seconds (default: {DEFAULT_TIMEOUT_SECONDS:g})",
    )
    parser.add_argument(
        "--delay",
        type=float,
        default=DEFAULT_REQUEST_DELAY_SECONDS,
        help=(
            "minimum per-worker pause after each player in seconds "
            f"(default: {DEFAULT_REQUEST_DELAY_SECONDS:g})"
        ),
    )
    args = parser.parse_args(argv)
    if args.limit is not None and args.limit < 1:
        parser.error("--limit must be >= 1")
    if args.timeout <= 0:
        parser.error("--timeout must be > 0")
    if args.delay < 0:
        parser.error("--delay must be >= 0")
    return args


def resolve_output_paths(output_arg: Path) -> tuple[Path, Path]:
    output = output_arg.expanduser().resolve()
    if output.suffix.lower() == ".gz":
        jsonl_path = output
        output_dir = jsonl_path.parent
    else:
        output_dir = output
        jsonl_path = output_dir / "bios.jsonl.gz"
    return jsonl_path, output_dir / "manifest.json"


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    started_at = utc_now()
    started_monotonic = time.monotonic()
    jsonl_path, manifest_path = resolve_output_paths(args.output)

    db_players = read_db_players(args.db)
    all_ids: list[str] = db_players["uniqueIds"]
    selected_ids = all_ids[: args.limit] if args.limit is not None else list(all_ids)
    if not selected_ids:
        raise SystemExit("no player IDs selected from the coverage database")
    db_metadata = db_file_metadata(db_players["resolvedPath"])

    print(
        f"db={display_path(db_players['resolvedPath'])} "
        f"dbUniquePlayers={len(all_ids)} selected={len(selected_ids)} "
        f"limit={args.limit}",
        file=sys.stderr,
        flush=True,
    )
    print(
        f"output={jsonl_path} concurrency={args.concurrency} "
        f"timeout={args.timeout:g}s retries={MAX_RETRIES} delay={args.delay:g}s",
        file=sys.stderr,
        flush=True,
    )

    results: dict[str, dict[str, Any]] = {}
    completed = 0
    ok_count = 0
    failed_count = 0
    with ThreadPoolExecutor(
        max_workers=args.concurrency, thread_name_prefix="nba-bio"
    ) as pool:
        futures = {
            pool.submit(_worker, player_id, args.timeout, args.delay): player_id
            for player_id in selected_ids
        }
        for future in as_completed(futures):
            player_id = futures[future]
            try:
                record = future.result()
            except Exception as exc:  # noqa: BLE001
                record = _internal_error_record(player_id, exc)
            results[player_id] = record
            completed += 1
            if "error" in record:
                failed_count += 1
            else:
                ok_count += 1
            if completed == len(selected_ids) or completed % 25 == 0:
                elapsed = time.monotonic() - started_monotonic
                print(
                    f"[{completed}/{len(selected_ids)}] ok={ok_count} "
                    f"failed={failed_count} elapsed={elapsed:.1f}s",
                    file=sys.stderr,
                    flush=True,
                )

    records: list[dict[str, Any]] = []
    for player_id in selected_ids:
        record = results.get(player_id)
        if record is None:
            record = _internal_error_record(
                player_id, RuntimeError("worker returned no record")
            )
        records.append(record)

    write_jsonl_gz(jsonl_path, records)
    generated_at = utc_now()
    elapsed_seconds = time.monotonic() - started_monotonic
    script_sha256 = sha256_file(SCRIPT_PATH)
    manifest = build_manifest(
        records=records,
        selected_ids=selected_ids,
        all_ids=all_ids,
        db_players=db_players,
        db_metadata=db_metadata,
        args=args,
        jsonl_path=jsonl_path,
        manifest_path=manifest_path,
        started_at=started_at,
        generated_at=generated_at,
        elapsed_seconds=elapsed_seconds,
        script_sha256=script_sha256,
    )
    write_json_atomic(manifest_path, manifest)

    counts = manifest["counts"]
    print(
        f"wrote {counts['total']} records (ok={counts['ok']} "
        f"failed={counts['failed']} missing={counts['missing']} "
        f"failedOther={counts['failedOther']}) -> {jsonl_path}"
    )
    print(f"jsonl.sha256={manifest['outputs']['biosJsonlGz']['sha256']}")
    print(f"manifest={manifest_path}")
    print(f"elapsedSeconds={manifest['elapsedSeconds']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
