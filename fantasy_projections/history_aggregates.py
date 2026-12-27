"""Shared evidence-aware participation/score classification for wider history.

C15b builds weekly-high and role/form aggregates from wider cutoff history
instead of the requested last-N window.  This module applies the shared
result/scoring evidence contract and the C09/C17/C15a seams without guessing
missing values:

* verified participation (documented played status, positive finite minutes,
  no contradictory status/minutes/provenance, no as-of final coverage block)
  is kept separate from score availability;
* authoritative and provisional (required-discipline unverified) FPTS cohorts
  are kept separate, and a missing/invalid stat line never crashes or becomes
  a zero score;
* verified DNP/injury absences are excluded from qualifying appearances;
* documented minute restrictions use only versions available at the as-of
  cutoff (C17 additive metadata is understood directly and remains compatible
  with the C17 ``normalize_restrictions`` helper);
* C09/C15a final-coverage completion gates are applied when the caller supplies
  final-coverage evidence, while absent legacy coverage remains explicitly
  legacy-absent rather than invented.
"""
from __future__ import annotations

import math
from datetime import date, datetime, time, timezone

from . import result_evidence

HISTORY_AGGREGATES_VERSION = "c15b-history-aggregates-1"
RESTRICTION_TYPES = ("minutes_cap", "minutes_restriction")
STAT_FIELDS = (
    "pts", "fgm", "fga", "fg3m", "fg3a", "ftm", "fta", "oreb", "dreb",
    "ast", "stl", "blk", "tov", "pf", "tf", "ff",
)
COUNTING_STAT_FIELDS = (
    "pts", "fgm", "fga", "fg3m", "fg3a", "ftm", "fta", "oreb", "dreb",
    "ast", "stl", "blk", "tov",
)
# Reasons that make a completed week's high potentially change (mirrors
# player_schedule.FINAL_HIGH_BLOCKING_REASONS without importing player_schedule).
WEEK_BLOCKING_REASONS = frozenset({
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
_PARTICIPATION_BLOCK_TOKENS = ("MINUTES", "CONTRADICTORY", "STATUS")


def _finite(value):
    if isinstance(value, bool) or value is None:
        return None
    try:
        number = float(value)
    except (TypeError, ValueError, OverflowError):
        return None
    return number if math.isfinite(number) else None


def _parse_instant(value):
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
            if len(text) <= 10:
                day = date.fromisoformat(text[:10])
                parsed = datetime.combine(day, time(23, 59, 59, 999999),
                                          tzinfo=timezone.utc)
            else:
                parsed = datetime.fromisoformat(text)
        except (TypeError, ValueError):
            return None
    if parsed.tzinfo is None:
        parsed = parsed.replace(tzinfo=timezone.utc)
    return parsed.astimezone(timezone.utc)


def _row_game_id(row):
    value = row.get("gameId", row.get("game", row.get("game_id")))
    return str(value) if value is not None else None


def _row_known_from(row):
    if not isinstance(row, dict):
        return None
    history_meta = row.get("_historyAsOf")
    if isinstance(history_meta, dict) and history_meta.get("knownFrom"):
        return history_meta.get("knownFrom")
    return (row.get("knownFrom") or row.get("known_from")
            or row.get("_known_from") or row.get("revisionKnownFrom"))


def select_restrictions_at(events, as_of=None):
    """Return documented restriction versions applicable at ``as_of``.

    C17 selected-version metadata (``availableFrom``/``availableUntil``/
    ``provenanceStatus``) is honoured when present; events without metadata
    remain compatible with the existing timestamped ``knownFrom`` contract.
    Multiple versions of the same documented key are resolved to the latest
    version available at the cutoff, so a later correction cannot alter an
    earlier as-of view and an earlier correction cannot remain active after a
    newer version selected at the cutoff.
    """
    selected = []
    grouped = {}
    passthrough = []
    for index, event in enumerate(events or ()):
        if not isinstance(event, dict):
            continue
        kind = event.get("type") or event.get("event_type") or event.get("eventType")
        if kind not in RESTRICTION_TYPES:
            continue
        metadata_present = any(
            event.get(key) not in (None, "")
            for key in ("availableFrom", "available_from", "availableUntil",
                        "knownUntil", "known_until", "provenanceStatus",
                        "availabilityBasis"))
        if not metadata_present:
            known = event.get("knownFrom") or event.get("known_from")
            if as_of is not None:
                known_instant = _parse_instant(known)
                if known_instant is None:
                    continue
                cutoff = _parse_instant(as_of)
                if cutoff is not None and known_instant > cutoff:
                    continue
            passthrough.append(event)
            continue
        provenance = str(event.get("provenanceStatus") or "")
        if provenance == "legacy_unknown_time":
            continue
        start_raw = (event.get("availableFrom") or event.get("available_from")
                     or event.get("knownFrom") or event.get("known_from"))
        end_raw = event.get("availableUntil")
        if end_raw is None:
            end_raw = (event.get("knownUntil") or event.get("known_until")
                       or event.get("available_until"))
        start = _parse_instant(start_raw)
        if start is None:
            continue
        if as_of is not None:
            cutoff = _parse_instant(as_of)
            if cutoff is None:
                continue
            if start > cutoff:
                continue
            if end_raw not in (None, ""):
                end = _parse_instant(end_raw)
                if end is not None and cutoff >= end:
                    continue
        claimed = (event.get("claimedKnownFrom") or event.get("claimed_known_from")
                   or event.get("knownFrom") or event.get("known_from"))
        effective = event.get("effectiveDate") or event.get("effective_date")
        key = (str(event.get("player")) if event.get("player") is not None else None,
               kind, str(effective), str(claimed), event.get("team"))
        grouped.setdefault(key, []).append(
            (start, event.get("revisionId") or "", index, event))
    for key, candidates in grouped.items():
        candidates.sort(key=lambda item: (item[0], str(item[1]), item[2]))
        selected.append(candidates[-1][3])
    selected.extend(passthrough)
    selected.sort(key=lambda event: (
        str(event.get("effectiveDate") or event.get("effective_date") or ""),
        str(event.get("knownFrom") or event.get("known_from") or ""),
        str(event.get("type") or event.get("event_type") or "")))
    return selected


def _valid_stats(row):
    source = row.get("boxScore") if isinstance(row.get("boxScore"), dict) else row
    stats = {}
    missing = []
    invalid = []
    for field in STAT_FIELDS:
        if field not in source:
            missing.append(field)
            continue
        value = source.get(field)
        number = _finite(value)
        if number is None or number < 0 or abs(number - round(number)) > 1e-9:
            invalid.append(field)
            continue
        stats[field] = int(round(number)) if abs(number - round(number)) <= 1e-9 else number
    return stats, missing, invalid


def _final_coverage_block(coverage_entry, player_id, row, participation_status):
    if not isinstance(coverage_entry, dict):
        return None
    if coverage_entry.get("knownAtCutoff") is False:
        return None
    if coverage_entry.get("completionPending"):
        return {"blockKind": "pending",
                "reason": (coverage_entry.get("completionReason")
                           or "verified_completion_not_yet_observed"),
                "state": "pending_final"}
    if coverage_entry.get("stale"):
        return {"blockKind": "unavailable", "reason": "verified_final_stale",
                "state": "unavailable_final"}
    coverage_status = str(coverage_entry.get("coverageStatus") or "").lower()
    if coverage_status in {"stale", "incomplete", "failed", "not_final",
                           "unverified", "legacy_unverified"}:
        if not coverage_entry.get("verifiedFinal") or coverage_status in {
                "stale", "incomplete", "failed", "unverified",
                "legacy_unverified"}:
            return {"blockKind": "unavailable",
                    "reason": "verified_final_" + coverage_status,
                    "state": "unavailable_final"}
    player_cov = None
    if player_id is not None:
        player_cov = (coverage_entry.get("players") or {}).get(str(player_id))
    if player_cov is not None:
        if not player_cov.get("available"):
            return {"blockKind": "pending",
                    "reason": (player_cov.get("unresolvedReason")
                               or "verified_final_missing_player_status"),
                    "state": "pending_final"}
        cov_status = (player_cov.get("statusCanonical")
                      or player_cov.get("status"))
        if cov_status and participation_status == "verified_played" and cov_status != "played":
            return {"blockKind": "pending",
                    "reason": "coverage_appearance_status_mismatch",
                    "state": "pending_final"}
        if (cov_status and participation_status == "verified_dnp"
                and cov_status != "dnp"):
            return {"blockKind": "pending",
                    "reason": "coverage_appearance_status_mismatch",
                    "state": "pending_final"}
    elif player_id is not None:
        required = {str(value) for value in
                    (coverage_entry.get("requiredPlayers") or ())}
        if (str(player_id) in required
                and coverage_entry.get("sourceTable") != "current"):
            return {"blockKind": "pending",
                    "reason": "PARTIAL_PLAYER_COVERAGE",
                    "state": "pending_final"}
    final_known = _parse_instant(coverage_entry.get("finalKnownFrom"))
    row_known = _parse_instant(_row_known_from(row))
    if (final_known is not None and row_known is not None
            and row_known > final_known):
        return {"blockKind": "pending",
                "reason": "coverage_appearance_revision_mismatch",
                "state": "pending_final"}
    return None


def _score_from_classification(classification, base):
    """Return score state from canonical classification + history_window base."""
    state = classification.get("resultState")
    scoring = classification.get("scoring") or {}
    base_outcome = base.get("outcome")
    if base_outcome == "played":
        source = base.get("fptsSource")
        value = _finite(base.get("fpts"))
        if source == "authoritative" and value is not None:
            return {
                "scoreStatus": "authoritative",
                "authoritativeFpts": value,
                "provisionalFpts": None,
                "computedFpts": _finite(scoring.get("computedFpts")),
                "scoreReason": None,
                "fptsSource": "authoritative",
                "authoritativeFptsSource": scoring.get("authoritativeFptsSource"),
                "missingInputs": [],
                "invalidInputs": [],
            }
        if source == "provisional" and value is not None:
            return {
                "scoreStatus": "provisional",
                "authoritativeFpts": None,
                "provisionalFpts": value,
                "computedFpts": _finite(scoring.get("computedFpts")),
                "scoreReason": scoring.get("reason") or "DISCIPLINE_UNVERIFIED_REQUIRED",
                "fptsSource": "provisional",
                "authoritativeFptsSource": None,
                "missingInputs": [],
                "invalidInputs": [],
            }
    canonical_error = base.get("canonicalLineError")
    reasons = list(base.get("reasons") or classification.get("reasons") or ())
    reason = None
    if canonical_error:
        reason = "CANONICAL_SCORING_LINE_INVALID"
    elif scoring.get("status") in {"unavailable_corrupt", "not_evaluated"}:
        reason = scoring.get("reason") or scoring.get("status")
    elif "MISSING_REQUIRED_SCORING_EVIDENCE" in reasons:
        reason = "MISSING_REQUIRED_SCORING_EVIDENCE"
    elif "INVALID_COUNT_EVIDENCE" in reasons:
        reason = "INVALID_COUNT_EVIDENCE"
    elif "SCORE_EVIDENCE_UNAVAILABLE" in reasons:
        reason = "SCORE_EVIDENCE_UNAVAILABLE"
    else:
        reason = next((item for item in reasons if item), None) or "SCORE_EVIDENCE_UNAVAILABLE"
    return {
        "scoreStatus": "unavailable",
        "authoritativeFpts": None,
        "provisionalFpts": None,
        "computedFpts": None,
        "scoreReason": reason,
        "canonicalLineError": canonical_error,
        "fptsSource": None,
        "authoritativeFptsSource": None,
        "missingInputs": list(scoring.get("missingInputs") or ()),
        "invalidInputs": list(scoring.get("invalidInputs") or ()),
    }


def classify_aggregate_row(row, weights, *, final_coverage=None, player_id=None,
                           source=None):
    """Classify one wider-history row into participation and score evidence.

    ``participation`` is one of ``verified_played``, ``verified_dnp``,
    ``pending_final``, or ``unknown``.  ``scoreStatus`` is one of
    ``authoritative``, ``provisional``, ``unavailable``, or ``not_applicable``.
    """
    from . import history_window

    if not isinstance(row, dict):
        return {
            "gameId": None, "date": None, "team": None, "row": {},
            "participation": "missing", "outcome": "missing_final",
            "scoreStatus": "unavailable", "scoreReason": "MISSING_FINAL",
            "authoritativeFpts": None, "provisionalFpts": None,
            "computedFpts": None, "fptsSource": None,
            "minutes": None, "rawMinutes": None, "starter": None,
            "stats": {}, "boxScore": None, "missingStats": list(STAT_FIELDS),
            "invalidStats": [], "missingInputs": [], "invalidInputs": [],
            "reasons": ["MISSING_FINAL"], "finalCoverage": None,
            "canonicalLineError": None, "evidenceVersion": HISTORY_AGGREGATES_VERSION,
        }
    base = history_window.classify_history_row(row, weights)
    legacy = history_window._legacy_row_without_status(row)
    record = {**row, "status": "played"} if legacy else row
    try:
        classification = result_evidence.classify_result(
            record, scoring_weights=weights, source=source)
    except Exception as error:  # pragma: no cover - defensive classifier fallback
        classification = {
            "resultState": "corrupt_contradictory",
            "reasons": ["CLASSIFIER_ERROR", str(error)],
            "status": {}, "appearance": {},
            "scoring": {"status": "unavailable_corrupt",
                        "reason": "CLASSIFIER_ERROR",
                        "missingInputs": [], "invalidInputs": []},
        }
    cl_state = classification.get("resultState")
    cl_reasons = [str(item) for item in (classification.get("reasons") or ())]
    status_info = classification.get("status") or {}
    canonical_status = status_info.get("canonicalStatus")
    minutes_info = classification.get("appearance") or {}
    minutes_value = _finite(minutes_info.get("minutes"))
    minutes_evidence = minutes_info.get("minutesEvidence")
    raw_minutes = _finite(row.get("min", row.get("minutes")))
    if raw_minutes is not None and raw_minutes <= 0:
        raw_minutes = None

    participation = "unknown"
    if cl_state == "verified_dnp":
        participation = "verified_dnp"
    elif cl_state == "verified_played":
        participation = "verified_played"
    elif (canonical_status == "played"
          and bool(status_info.get("documented"))
          and minutes_evidence == "positive"
          and minutes_value is not None and minutes_value > 0
          and not any(any(token in reason.upper() for token in
                          _PARTICIPATION_BLOCK_TOKENS)
                      for reason in cl_reasons)):
        # Score/box classification failed (missing/invalid stat field,
        # unsupported scoring config), but status/minutes independently
        # establish verified participation.
        participation = "verified_played"
    elif base.get("outcome") == "verified_dnp":
        participation = "verified_dnp"
    elif base.get("outcome") == "played":
        participation = "verified_played"

    coverage_entry = None
    if isinstance(final_coverage, dict):
        game_id = _row_game_id(row)
        if game_id is not None:
            coverage_entry = final_coverage.get(game_id)
        if coverage_entry is None and row.get("gameId") is not None:
            coverage_entry = final_coverage.get(str(row.get("gameId")))
    pid = player_id
    if pid is None:
        pid = row.get("player") if row.get("player") is not None else row.get("playerId")
    block = _final_coverage_block(coverage_entry, pid, row,
                                  participation) if coverage_entry is not None else None
    if block is not None:
        participation = "pending_final" if block["blockKind"] == "pending" else "unknown"
        score = {
            "scoreStatus": "unavailable",
            "authoritativeFpts": None, "provisionalFpts": None,
            "computedFpts": None, "scoreReason": block["reason"],
            "fptsSource": None, "authoritativeFptsSource": None,
            "missingInputs": [], "invalidInputs": [],
        }
        minutes = None
        stats = {}
        missing_stats = list(STAT_FIELDS)
        invalid_stats = []
        box_score = None
        reasons = list(dict.fromkeys(cl_reasons + [block["reason"]]))
        canonical_error = None
    elif participation == "verified_played":
        minutes = minutes_value if minutes_value is not None else _finite(base.get("minutes"))
        if minutes is None or minutes <= 0:
            participation = "unknown"
            minutes = None
        score = _score_from_classification(classification, base)
        stats, missing_stats, invalid_stats = _valid_stats(row)
        if score["scoreStatus"] == "unavailable":
            # A canonical-line error or missing/invalid required score field
            # still leaves valid individual box counts usable as genuine
            # observed samples; never zero-fill missing fields.
            pass
        box_score = ({field: stats[field] for field in COUNTING_STAT_FIELDS
                      if field in stats} if participation == "verified_played" else None)
        reasons = list(dict.fromkeys(
            list(base.get("reasons") or ()) + cl_reasons
            + ([score["scoreReason"]] if score.get("scoreReason") else [])))
        canonical_error = base.get("canonicalLineError") or score.get("canonicalLineError")
    elif participation == "verified_dnp":
        minutes = None
        stats, missing_stats, invalid_stats = {}, list(STAT_FIELDS), []
        score = {
            "scoreStatus": "not_applicable", "authoritativeFpts": None,
            "provisionalFpts": None, "computedFpts": None,
            "scoreReason": "DOCUMENTED_NONAPPEARANCE_STATUS",
            "fptsSource": None, "authoritativeFptsSource": None,
            "missingInputs": [], "invalidInputs": [],
        }
        box_score = None
        reasons = list(dict.fromkeys(cl_reasons + list(base.get("reasons") or ())))
        canonical_error = None
    else:
        minutes = None
        stats, missing_stats, invalid_stats = _valid_stats(row)
        stats = {}
        box_score = None
        score = {
            "scoreStatus": "unavailable",
            "authoritativeFpts": None, "provisionalFpts": None,
            "computedFpts": None,
            "scoreReason": (cl_reasons[0] if cl_reasons else
                            base.get("reason") or "PARTICIPATION_EVIDENCE_UNKNOWN"),
            "fptsSource": None, "authoritativeFptsSource": None,
            "missingInputs": list((classification.get("scoring") or {}).get("missingInputs") or ()),
            "invalidInputs": list((classification.get("scoring") or {}).get("invalidInputs") or ()),
        }
        reasons = list(dict.fromkeys(
            list(base.get("reasons") or ()) + cl_reasons
            + [score["scoreReason"]]))
        canonical_error = base.get("canonicalLineError")

    if participation == "verified_played" and minutes is None:
        participation = "unknown"
        box_score = None

    game_id = _row_game_id(row)
    return {
        "gameId": game_id,
        "date": str(row.get("date") or "")[:10] or None,
        "team": (str(row.get("team")) if row.get("team") is not None else None),
        "row": row,
        "participation": participation,
        "outcome": ("played" if participation == "verified_played"
                    else "verified_dnp" if participation == "verified_dnp"
                    else "missing_outcome"),
        "scoreStatus": score["scoreStatus"],
        "scoreReason": score.get("scoreReason"),
        "authoritativeFpts": score.get("authoritativeFpts"),
        "provisionalFpts": score.get("provisionalFpts"),
        "computedFpts": score.get("computedFpts"),
        "fptsSource": score.get("fptsSource"),
        "authoritativeFptsSource": score.get("authoritativeFptsSource"),
        "minutes": minutes,
        "rawMinutes": raw_minutes,
        "starter": (row.get("starter") if isinstance(row.get("starter"), bool) else None),
        "stats": stats,
        "boxScore": box_score,
        "missingStats": missing_stats,
        "invalidStats": invalid_stats,
        "missingInputs": list(score.get("missingInputs") or ()),
        "invalidInputs": list(score.get("invalidInputs") or ()),
        "reasons": reasons,
        "finalCoverage": (dict(coverage_entry) if isinstance(coverage_entry, dict) else None),
        "canonicalLineError": canonical_error,
        "evidenceVersion": HISTORY_AGGREGATES_VERSION,
    }


def lookup_final_coverage(db, as_of, game_ids):
    """Resolve as-of final coverage for wider history game IDs.

    Reuses the shared history-window B02/C09 seam.  Returns ``{}`` for direct
    helper calls without a database; callers may also pass an explicit
    ``final_coverage`` mapping in tests/contract probes.
    """
    if db is None or as_of is None or not game_ids:
        return {}
    from . import history_window
    lookup = getattr(history_window, "_final_coverage_lookup", None)
    if lookup is None:
        return {}
    try:
        return lookup(db, as_of, {str(value) for value in game_ids
                                  if value is not None})
    except Exception:
        return {}


def resolve_aggregate_entries(rows, weights, *, cutoff_date=None, as_of=None,
                              final_coverage=None, player_id=None, source=None):
    """Classify all cutoff rows chronologically for wider aggregates."""
    cutoff = None
    if cutoff_date is not None:
        cutoff = (cutoff_date.isoformat() if isinstance(cutoff_date, date)
                  else str(cutoff_date)[:10])
    filtered = []
    for row in rows or ():
        if not isinstance(row, dict):
            continue
        day = str(row.get("date") or "")[:10]
        if not day:
            continue
        if cutoff is not None and day > cutoff:
            continue
        filtered.append(row)
    filtered.sort(key=lambda row: (
        str(row.get("date") or ""),
        str(_row_game_id(row) or "")))
    entries = [
        classify_aggregate_row(
            row, weights, final_coverage=final_coverage,
            player_id=(row.get("player") if row.get("player") is not None
                       else player_id),
            source=source)
        for row in filtered
    ]
    return {
        "version": HISTORY_AGGREGATES_VERSION,
        "cutoffDate": cutoff,
        "rawRows": len(filtered),
        "entries": entries,
        "playedEntries": [entry for entry in entries
                          if entry["participation"] == "verified_played"
                          and entry["minutes"] is not None
                          and entry["minutes"] > 0],
        "verifiedDnpEntries": [entry for entry in entries
                               if entry["participation"] == "verified_dnp"],
        "pendingEntries": [entry for entry in entries
                           if entry["participation"] in {"pending_final", "unknown"}],
    }


def score_cohorts(entries):
    """Split verified played entries into matched authorititative/provisional cohorts."""
    groups = {
        "authoritative": [],
        "provisional": [],
        "unavailable": [],
    }
    for entry in entries:
        if entry.get("minutes") is None or entry.get("minutes") <= 0:
            continue
        if (entry.get("scoreStatus") == "authoritative"
                and _finite(entry.get("authoritativeFpts")) is not None):
            groups["authoritative"].append(
                (entry, float(entry["authoritativeFpts"]), float(entry["minutes"])))
        elif (entry.get("scoreStatus") == "provisional"
              and _finite(entry.get("provisionalFpts")) is not None):
            groups["provisional"].append(
                (entry, float(entry["provisionalFpts"]), float(entry["minutes"])))
        else:
            groups["unavailable"].append(entry)
    return groups


def cohort_summary(items):
    minutes = sum(item[2] for item in items)
    total = sum(item[1] for item in items)
    games = len(items)
    return {
        "games": games,
        "minutes": round(minutes, 2),
        "fptsTotal": round(total, 2) if games else None,
        "fptsPerGame": round(total / games, 2) if games else None,
        "fptsPer36": round(36.0 * total / minutes, 2) if minutes > 0 else None,
        "minutesWeightedFptsPer36": (round(36.0 * total / minutes, 2)
                                     if minutes > 0 else None),
        "zeroFptsGames": sum(1 for item in items if item[1] == 0.0),
        "gameIds": [item[0].get("gameId") for item in items],
        "dates": [item[0].get("date") for item in items],
    }


def per_stat_samples(entries):
    """Per-stat opportunity/conversion samples with explicit valid denominators."""
    valid_entries = [entry for entry in entries
                     if entry.get("minutes") is not None and entry.get("minutes") > 0]
    per_stat = {}
    for field in COUNTING_STAT_FIELDS:
        values = []
        sample_minutes = 0.0
        for entry in valid_entries:
            stats = entry.get("stats") or {}
            if field in stats and _finite(stats.get(field)) is not None:
                values.append(float(stats[field]))
                sample_minutes += float(entry["minutes"])
        total = sum(values)
        sample_size = len(values)
        per_stat[field] = {
            "sampleSize": sample_size,
            "missingGames": len(valid_entries) - sample_size,
            "sampleMinutes": round(sample_minutes, 2),
            "total": round(total, 2),
            "perGame": (round(total / sample_size, 2)
                        if sample_size > 0 else None),
            "per36": (round(36.0 * total / sample_minutes, 2)
                      if sample_minutes > 0 else None),
        }
    conversion = {}
    specs = {
        "fg2": (("fgm", "fg3m"), ("fga", "fg3a")),
        "fg3": (("fg3m",), ("fg3a",)),
        "ft": (("ftm",), ("fta",)),
    }
    for name, (make_fields, attempt_fields) in specs.items():
        makes_total = 0.0
        attempts_total = 0.0
        sample_games = 0
        for entry in valid_entries:
            stats = entry.get("stats") or {}
            if any(field not in stats for field in make_fields + attempt_fields):
                continue
            makes = sum(float(stats[field]) for field in make_fields)
            attempts = sum(float(stats[field]) for field in attempt_fields)
            if name == "fg2":
                makes = float(stats["fgm"]) - float(stats["fg3m"])
                attempts = float(stats["fga"]) - float(stats["fg3a"])
            if attempts < 0 or makes < 0 or makes > attempts:
                continue
            sample_games += 1
            makes_total += makes
            attempts_total += attempts
        conversion[name] = {
            "sampleGames": sample_games,
            "missingGames": len(valid_entries) - sample_games,
            "makes": round(makes_total, 2),
            "attempts": round(attempts_total, 2),
            "rate": (round(makes_total / attempts_total, 6)
                     if attempts_total > 0 else None),
        }
    observed_attempts = (per_stat["fga"]["total"] + per_stat["fta"]["total"])
    return {
        "perStat": per_stat,
        "conversion": conversion,
        "observedAttempts": round(observed_attempts, 2),
        "attemptSampleSize": {
            "fga": per_stat["fga"]["sampleSize"],
            "fta": per_stat["fta"]["sampleSize"],
        },
    }
