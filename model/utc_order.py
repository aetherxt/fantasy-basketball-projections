"""Canonical UTC ordering helpers for retention and expiry cutoffs.

Legacy rows may store valid UTC instants with non-UTC offsets (for example
``2026-12-02T00:30:00+05:00`` for ``2026-12-01T19:30:00+00:00``), fractional
seconds, or several equivalent offset spellings for one instant.  Retention
and cutoff code must order those rows by the actual instant using the shared
``revision_store`` canonical parser rather than by raw SQL text comparisons.

Unparseable/empty timestamps return ``None`` from :func:`parse_instant`.
Callers retain ambiguous rows and report an explicit warning instead of
guessing an ordering for deletion.
"""
from __future__ import annotations

from datetime import datetime, timezone

from . import revision_store


def parse_instant(value):
    """Return an aware UTC ``datetime`` for a stored timestamp, or ``None``.

    Delegates to the existing canonical ``revision_store.parse_timestamp``
    parser so snapshot selection, revision resolution and pruning agree on
    equivalent offsets, ``Z`` spellings, date-only values and fractional
    seconds.  Blank, malformed and other non-timestamp values return ``None``.
    """
    if value is None:
        return None
    if isinstance(value, str):
        text = value.strip()
        if not text:
            return None
    elif isinstance(value, datetime):
        text = value
    else:
        text = str(value).strip()
        if not text:
            return None
    try:
        parsed = revision_store.parse_timestamp(text)
    except (TypeError, ValueError, OverflowError, OSError):
        return None
    if parsed.tzinfo is None:
        parsed = parsed.replace(tzinfo=timezone.utc)
    return parsed.astimezone(timezone.utc)


def canonical_text(value):
    """Return canonical UTC ISO text for a parseable timestamp, else ``None``."""
    parsed = parse_instant(value)
    return parsed.isoformat() if parsed is not None else None


def cutoff_identity(value):
    """Canonical identity text for a cutoff key while preserving invalid text.

    Date-only cutoffs retain their declared inclusive whole-date policy and
    stay date-only; full timestamps normalize to canonical UTC ISO text.
    """
    if value is None:
        return None
    text = str(value).strip()
    if not text:
        return text
    if len(text) <= 10 and "T" not in text and " " not in text:
        parsed = parse_instant(text)
        return parsed.date().isoformat() if parsed is not None else text
    canonical = canonical_text(text)
    if canonical is not None:
        return canonical
    return text


def utc_date_text(value):
    """Return the declared UTC cutoff calendar date ``YYYY-MM-DD``.

    Cutoff bucketing uses the UTC date of the actual forecast origin instant
    (existing canonical timestamp policy); appearance/game dates remain stored
    game-local dates and are not converted.  Unparseable values fall back to
    their textual date prefix only for display/diagnostics.
    """
    parsed = parse_instant(value)
    if parsed is not None:
        return parsed.date().isoformat()
    if value is None:
        return None
    text = str(value).strip()
    if len(text) >= 10 and text[4:5] == "-" and text[7:8] == "-":
        return text[:10]
    return text or None


def same_instant(left, right):
    """True when two timestamps denote the same UTC instant.

    Equivalent offset spellings compare equal.  If either side is invalid,
    fall back to exact trimmed text equality so legacy stored identities are
    preserved without guessing a chronology.
    """
    left_dt = parse_instant(left)
    right_dt = parse_instant(right)
    if left_dt is not None and right_dt is not None:
        return left_dt == right_dt
    left_raw = "" if left is None else str(left).strip()
    right_raw = "" if right is None else str(right).strip()
    return left_raw == right_raw


def compare_instants(left, right):
    """Return ``-1``/``0``/``1`` for two parseable timestamps, else ``None``."""
    left_dt = parse_instant(left)
    right_dt = parse_instant(right)
    if left_dt is None or right_dt is None:
        return None
    if left_dt < right_dt:
        return -1
    if left_dt > right_dt:
        return 1
    return 0


def sort_rows_by_timestamp(rows, getter, *, reverse=False):
    """Sort rows chronologically by a timestamp getter with deterministic ties.

    Valid rows are ordered by actual UTC instant; ties use the stored raw text
    (so canonical UTC rows keep the same order as the previous lexical SQL
    ordering).  Unparseable rows are retained in the result, placed after
    valid rows and ordered deterministically by raw text.
    """
    valid = []
    invalid = []
    for row in rows:
        raw = getter(row)
        raw_text = "" if raw is None else str(raw)
        instant = parse_instant(raw)
        if instant is None:
            invalid.append((raw_text, row))
        else:
            valid.append((instant, raw_text, row))
    if reverse:
        valid.sort(key=lambda item: (item[0], item[1]), reverse=True)
        invalid.sort(key=lambda item: item[0], reverse=True)
    else:
        valid.sort(key=lambda item: (item[0], item[1]))
        invalid.sort(key=lambda item: item[0])
    return [item[2] for item in valid] + [item[2] for item in invalid]


def sort_values_by_timestamp(values, *, reverse=False):
    """Return non-``None`` timestamp values in canonical chronological order."""
    present = [value for value in values if value is not None]
    return sort_rows_by_timestamp(present, lambda value: value, reverse=reverse)
