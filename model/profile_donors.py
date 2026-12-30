"""Validated forecast donor and period-profile contract (assignment C18).

The released model builds its empirical, quarter, count and closing donor
profile from observed player-game rows.  Historical rows can be legacy,
partially migrated, corrected, or malformed, so this module is the single
validation seam used by :func:`fantasy_projections.model.make_profile` before
any value can reach the structured sampler.

It reuses the existing canonical contracts rather than duplicating them:

* :mod:`fantasy_projections.scoring_line` validates the complete box score
  (integer counts, shooting identities, points and derived fields) and
  fractional minutes/exposure bounds.
* :mod:`fantasy_projections.periods` validates the reconciled five-cell
  quarter shape, shot totals, exposure identity and per-stat period-count
  vectors.
* :mod:`fantasy_projections.closing` owns the reconciled closing feature
  version/flag.
* :mod:`fantasy_projections.result_evidence` maps source status labels and
  explicit played flags so a positive-minute contradictory DNP/unknown row is
  never silently treated as a played donor.

No raw play-by-play data is stored in the contract or fixtures.
"""
from __future__ import annotations

import hashlib
import json
import math
from collections import Counter
from datetime import date, datetime

from . import closing, periods, result_evidence, scoring_line

PROFILE_DONOR_CONTRACT_VERSION = "validated-profile-donors-1"
WINDOW_LIMIT = 85
MIN_COUNT_DONOR_GAMES = 8
PERIOD_STATS = tuple(periods.PERIOD_COUNTS)
QUARTER_REJECTION_PREFIX = "quarter:"
COUNT_REJECTION_PREFIX = "periodCount:"
CLOSING_REJECTION_PREFIX = "closing:"


# ---------------------------------------------------------------------------
# Deterministic serialization and availability provenance
def _json_safe(value):
    if isinstance(value, dict):
        return {
            str(key): _json_safe(item)
            for key, item in sorted(value.items(), key=lambda pair: str(pair[0]))
        }
    if isinstance(value, (list, tuple)):
        return [_json_safe(item) for item in value]
    if isinstance(value, (bool, str)) or value is None:
        return value
    if isinstance(value, int):
        return value
    if isinstance(value, float):
        if math.isfinite(value):
            return value
        return {"__nonfinite__": str(value)}
    return {"__value__": str(value)}


def canonical_json_sha256(value):
    encoded = json.dumps(
        _json_safe(value), sort_keys=True, separators=(",", ":"),
        ensure_ascii=False,
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def _date_text(value):
    if isinstance(value, datetime):
        return value.date().isoformat()
    if isinstance(value, date):
        return value.isoformat()
    if value is None:
        return ""
    return str(value).strip()[:10]


def row_provenance(row):
    """Return availability fields attached by the origin revision resolver."""
    if not isinstance(row, dict):
        return {
            "knownFrom": None, "knownUntil": None,
            "legacyBlankKnownFrom": True, "revisionTagged": False,
        }
    known_from = None
    for key in ("_known_from", "known_from", "knownFrom"):
        if key in row and row.get(key) not in (None, ""):
            known_from = row.get(key)
            break
    known_until = None
    for key in ("_known_until", "known_until", "knownUntil"):
        if key in row and row.get(key) not in (None, ""):
            known_until = row.get(key)
            break
    revision_tagged = any(
        key in row for key in
        ("_known_from", "known_from", "knownFrom",
         "_known_until", "known_until", "knownUntil")
    )
    return {
        "knownFrom": (None if known_from is None else str(known_from)),
        "knownUntil": (None if known_until is None else str(known_until)),
        "legacyBlankKnownFrom": known_from is None,
        "revisionTagged": bool(revision_tagged),
    }


def source_rows_digest(rows, day=None):
    """Stable digest of consumed source rows and their availability.

    ``day`` optionally restricts the digest to rows strictly before the target
    date (the profile cutoff).  Revision availability fields are included even
    when the row body is otherwise identical, so a corrected feature recovered
    at a later origin cannot alias an earlier profile/cache identity.
    """
    day_iso = _date_text(day) if day is not None else ""
    entries = []
    for row in rows or ():
        if not isinstance(row, dict):
            continue
        date_text = _date_text(row.get("date"))
        if day_iso and (not date_text or date_text >= day_iso):
            continue
        provenance = row_provenance(row)
        entries.append({
            "game": str(row.get("game")) if row.get("game") is not None else None,
            "date": date_text or None,
            "player": str(row.get("player")) if row.get("player") is not None else None,
            "knownFrom": provenance["knownFrom"],
            "knownUntil": provenance["knownUntil"],
            "bodySha256": canonical_json_sha256(row),
        })
    entries.sort(key=lambda item: (
        item["date"] or "", item["game"] or "", item["player"] or "",
        item["knownFrom"] or "", item["bodySha256"]))
    known = sorted(
        item["knownFrom"] for item in entries if item["knownFrom"] is not None)
    return {
        "contractVersion": PROFILE_DONOR_CONTRACT_VERSION,
        "digest": canonical_json_sha256({
            "contractVersion": PROFILE_DONOR_CONTRACT_VERSION,
            "rows": entries,
        }),
        "rowCount": len(entries),
        "legacyBlankKnownFromRows": sum(
            1 for item in entries if item["knownFrom"] is None),
        "knownFromRange": ({"from": known[0], "to": known[-1]}
                           if known else None),
    }


# ---------------------------------------------------------------------------
# Participation, minutes and canonical box-score validation
def _raw_minutes_probe(row):
    if not isinstance(row, dict) or "min" not in row:
        return "invalid", None
    raw = row.get("min")
    if isinstance(raw, bool) or raw is None:
        return "invalid", None
    try:
        number = float(raw)
    except (TypeError, ValueError, OverflowError):
        return "invalid", None
    if not math.isfinite(number):
        return "invalid", None
    if number <= 0:
        return "not_played", number
    return "candidate", number


def participation_status(row):
    """Map source status/played flags using the shared result-evidence seam."""
    if not isinstance(row, dict):
        mapping = result_evidence.map_source_status(None, source="appearance")
        return {
            "status": "invalid", "reason": "row_not_mapping",
            "legacyBlankStatus": False, "mapping": mapping,
        }
    raw_status = row.get("statusRaw") if "statusRaw" in row else row.get("status")
    source = (row.get("statusSource") or row.get("boxSource")
              or row.get("source") or "appearance")
    played_flag = row.get("played")
    if played_flag is None and "playedVerified" in row:
        played_flag = row.get("playedVerified")
    if played_flag is None and "statusPlayedFlag" in row:
        played_flag = row.get("statusPlayedFlag")
    in_box = row.get("inBoxScore")
    if in_box is None:
        in_box = row.get("statusInBoxScore")
    mapping = result_evidence.map_source_status(
        raw_status, source=source, played=played_flag,
        in_box_score=in_box, reason=row.get("reason"))
    token = "" if raw_status is None else str(raw_status).strip().casefold()
    explicit_played = mapping.get("playedFlagNormalized")
    canonical = mapping.get("canonicalStatus")
    legacy_blank = (token in {"", "none", "null"}
                    and mapping.get("mappingRule") == "missing_status")
    if explicit_played is False:
        if canonical == "played" or token == "played":
            return {
                "status": "contradictory",
                "reason": "contradictory_played_flag",
                "legacyBlankStatus": False, "mapping": mapping,
            }
        return {
            "status": "nonappearance",
            "reason": "contradictory_nonappearance",
            "legacyBlankStatus": False, "mapping": mapping,
        }
    if canonical == "played":
        return {
            "status": "played", "reason": None,
            "legacyBlankStatus": False, "mapping": mapping,
        }
    if canonical == "dnp":
        return {
            "status": "nonappearance",
            "reason": "contradictory_nonappearance",
            "legacyBlankStatus": False, "mapping": mapping,
        }
    if legacy_blank:
        return {
            "status": "played", "reason": None,
            "legacyBlankStatus": True, "mapping": mapping,
        }
    return {
        "status": "unknown", "reason": "unknown_participation_status",
        "legacyBlankStatus": False, "mapping": mapping,
    }


def validate_played_minutes(row):
    """Validate positive fractional minutes with the canonical bound."""
    if not isinstance(row, dict) or "min" not in row:
        return False, None, "invalid_minutes:missing_minutes"
    try:
        value = scoring_line.validate_minutes_value(
            row.get("min"), label="donor minutes", allow_zero=False,
            max_value=scoring_line.MAX_WHOLE_GAME_FALLBACK_MINUTES)
    except scoring_line.ScoringLineError as error:
        code = error.code or "invalid_minutes"
        return False, None, f"invalid_minutes:{code}"
    except Exception as error:  # pragma: no cover - defensive
        return False, None, f"invalid_minutes:{type(error).__name__}"
    return True, float(value), None


def validate_box_line(row):
    """Validate the complete canonical box score (all sixteen counts)."""
    if not isinstance(row, dict):
        return False, None, "row_not_mapping"
    fields = {
        key: row[key] for key in scoring_line.ALLOWED_SCORING_FIELDS
        if key in row
    }
    try:
        counts = scoring_line.validate_scoring_line(
            fields, require_complete=True, context="forecast donor box score")
    except scoring_line.ScoringLineError as error:
        code = error.code or "invalid_scoring_line"
        if code == "missing_required_scoring_fields":
            return False, None, "missing_score_fields"
        return False, None, f"invalid_box_score:{code}"
    except Exception as error:  # pragma: no cover - defensive
        return False, None, f"invalid_box_score:{type(error).__name__}"
    return True, counts, None


def is_profile_box_donor(row):
    """True when a played row is a valid whole-line empirical/full-game donor.

    Quarter/period-count/closing validity is intentionally separate: a valid
    played box row with unreconciled period features remains a valid
    empirical/full-game donor and a valid attendance/history appearance.
    """
    if not isinstance(row, dict):
        return False
    state, _ = _raw_minutes_probe(row)
    if state != "candidate":
        return False
    if participation_status(row)["status"] != "played":
        return False
    minutes_ok, _, _ = validate_played_minutes(row)
    if not minutes_ok:
        return False
    box_ok, _, _ = validate_box_line(row)
    return bool(box_ok)


# ---------------------------------------------------------------------------
# Quarter exposure, period count and closing group validation
def _quarter_base():
    return {
        "present": False, "valid": False, "missing": True, "reason": None,
        "exposureSeconds": None, "minutes": None,
        "regulationMinutes": None, "overtimeMinutes": None,
        "fourthQuarterMinutes": None, "totalMinutes": None,
        "overtime": False,
    }


def validate_quarter_exposure(row, minutes=None):
    """Validate structural five-period exposure and physical bounds.

    Used independently from shot reconciliation so per-stat period counts can
    be validated against valid exposure even when another quarter group (or a
    shot cell) fails.  Physical rules come from
    :func:`scoring_line.validate_exposure_arrays`: regulation quarters <= 12
    minutes, nonnegative overtime aggregate compatible with total game
    exposure (multi-OT support), total <= 60 minutes, and reconciled total
    exposure equals the row's minutes within the existing period tolerance.
    """
    if not isinstance(row, dict):
        return {**_quarter_base(), "present": True, "reason": "row_not_mapping"}
    if "quarter" not in row or row.get("quarter") is None:
        return {**_quarter_base(), "reason": "missing_quarter"}
    quarter = row.get("quarter")
    exposure = periods.quarter_exposure(row)
    if exposure is None:
        valid, reason = periods.validate_quarter(row)
        reason = reason or "invalid_quarter_exposure"
        return {
            **_quarter_base(), "present": True, "missing": False,
            "valid": False, "reason": reason,
        }
    if minutes is None:
        minutes_ok, minutes_value, minutes_reason = validate_played_minutes(row)
        if not minutes_ok:
            return {
                **_quarter_base(), "present": True, "missing": False,
                "valid": False, "reason": minutes_reason,
                "exposureSeconds": exposure,
            }
        minutes = minutes_value
    minutes_cells = [float(value) / 60.0 for value in exposure]
    regulation = sum(minutes_cells[:4])
    overtime = minutes_cells[4]
    total = sum(minutes_cells)
    tolerance_minutes = periods.EXPOSURE_TOLERANCE_SECONDS / 60.0
    if abs(total - float(minutes)) > tolerance_minutes + 1e-9:
        return {
            **_quarter_base(), "present": True, "missing": False,
            "valid": False, "reason": "quarter_exposure_mismatch",
            "exposureSeconds": exposure,
        }
    try:
        # Use the exposure total as the aligned game minutes so a sub-2-second
        # box-minute/quarter-seconds rounding difference (allowed by
        # periods.EXPOSURE_TOLERANCE_SECONDS) does not fail the strict
        # game=regulation+overtime identity; total versus box minutes is
        # checked above with that same existing period tolerance.
        scoring_line.validate_exposure_arrays(
            [total], [regulation], [overtime],
            period_profiles=[minutes_cells], allow_zero_regulation=True)
    except scoring_line.ScoringLineError as error:
        return {
            **_quarter_base(), "present": True, "missing": False,
            "valid": False, "reason": error.code or "invalid_quarter_exposure",
            "exposureSeconds": exposure,
        }
    except Exception as error:  # pragma: no cover - defensive
        return {
            **_quarter_base(), "present": True, "missing": False,
            "valid": False, "reason": type(error).__name__,
            "exposureSeconds": exposure,
        }
    return {
        "present": True, "valid": True, "missing": False, "reason": None,
        "exposureSeconds": exposure, "minutes": minutes_cells,
        "regulationMinutes": regulation, "overtimeMinutes": overtime,
        "fourthQuarterMinutes": minutes_cells[3], "totalMinutes": total,
        "overtime": overtime > 0,
    }


def classify_quarter(row, minutes):
    """Return validated quarter donor info using the existing period validator."""
    if not isinstance(row, dict) or "quarter" not in row or row.get("quarter") is None:
        return {**_quarter_base(), "reason": "missing_quarter"}
    present = row.get("quarter")
    if not isinstance(present, list) or len(present) != periods.QUARTER_CELLS:
        return {
            **_quarter_base(), "present": True, "missing": False,
            "valid": False, "reason": "invalid_quarter_shape",
        }
    valid, reason = periods.validate_quarter(row)
    if not valid:
        return {
            **_quarter_base(), "present": True, "missing": False,
            "valid": False, "reason": reason or "invalid_quarter",
        }
    exposure_info = validate_quarter_exposure(row, minutes)
    if not exposure_info["valid"]:
        return {
            **_quarter_base(), "present": True, "missing": False,
            "valid": False, "reason": exposure_info.get("reason"),
            "exposureSeconds": exposure_info.get("exposureSeconds"),
        }
    return exposure_info


def _empty_period_counts(reason="missing_period_counts"):
    stats = {}
    for stat in PERIOD_STATS:
        stats[stat] = {
            "present": False, "valid": False, "values": None,
            "reason": reason,
        }
    return {
        "present": False, "dictPresent": False, "status": "missing",
        "stats": stats, "validStats": [], "rejectedStats": [],
        "exposureValid": False, "exposureReason": None,
        "presentStats": [],
    }


def classify_period_counts(row, exposure_info):
    """Validate each period-count stat vector independently against its box row."""
    raw = row.get("periodCounts") if isinstance(row, dict) else None
    if not isinstance(row, dict) or "periodCounts" not in row:
        return _empty_period_counts("missing_period_counts")
    if raw is None:
        return _empty_period_counts("missing_period_counts")
    if not isinstance(raw, dict):
        info = _empty_period_counts("invalid_period_counts_shape")
        info.update({
            "present": True, "dictPresent": False, "status": "rejected",
            "presentStats": list(PERIOD_STATS),
        })
        for stat in PERIOD_STATS:
            info["stats"][stat].update({
                "present": True, "reason": "invalid_period_counts_shape",
            })
            info["rejectedStats"].append(stat)
        return info
    exposure_ok = bool(exposure_info.get("valid")
                       and exposure_info.get("exposureSeconds") is not None)
    exposure_reason = exposure_info.get("reason") or "invalid_quarter_exposure"
    try:
        _status, valid_stats, _reasons, stat_reasons = periods.period_counts_status(row)
    except Exception as error:  # pragma: no cover - defensive
        valid_stats, stat_reasons = [], {stat: type(error).__name__
                                         for stat in PERIOD_STATS}
    valid_stats = set(valid_stats)
    stat_reasons = dict(stat_reasons or {})
    info = {
        "present": True, "dictPresent": True, "status": "missing",
        "stats": {}, "validStats": [], "rejectedStats": [],
        "exposureValid": exposure_ok, "exposureReason": None if exposure_ok else exposure_reason,
        "presentStats": [],
    }
    for stat in PERIOD_STATS:
        if stat not in raw:
            info["stats"][stat] = {
                "present": False, "valid": False, "values": None,
                "reason": "missing_period_count_stat",
            }
            continue
        info["presentStats"].append(stat)
        if stat in valid_stats and exposure_ok:
            try:
                values = [int(item) for item in raw[stat]]
            except Exception:
                values = None
            if values is None:
                info["stats"][stat] = {
                    "present": True, "valid": False, "values": None,
                    "reason": "invalid_period_count_values",
                }
                info["rejectedStats"].append(stat)
            else:
                info["stats"][stat] = {
                    "present": True, "valid": True, "values": values,
                    "reason": None,
                }
                info["validStats"].append(stat)
        elif stat in valid_stats and not exposure_ok:
            info["stats"][stat] = {
                "present": True, "valid": False, "values": None,
                "reason": f"invalid_quarter_exposure:{exposure_reason}",
            }
            info["rejectedStats"].append(stat)
        else:
            reason = stat_reasons.get(stat) or "invalid_period_count"
            info["stats"][stat] = {
                "present": True, "valid": False, "values": None,
                "reason": reason,
            }
            info["rejectedStats"].append(stat)
    if len(info["validStats"]) == len(PERIOD_STATS):
        info["status"] = "verified"
    elif info["validStats"]:
        info["status"] = "partial"
    elif info["presentStats"]:
        info["status"] = "rejected"
    else:
        info["status"] = "missing"
    return info


def _empty_closing(reason="missing_closing"):
    return {
        "present": False, "valid": False, "missing": True,
        "reason": reason, "close": None, "overtime": None,
        "minutes": None, "fga": None, "fta": None, "pts": None,
    }


def classify_closing(row, quarter_info):
    """Validate the reconciled closing feature of a quarter-eligible row."""
    feature = row.get("closing") if isinstance(row, dict) else None
    if feature is None:
        return _empty_closing()
    if not isinstance(feature, dict):
        return {
            **_empty_closing("invalid_closing_feature"), "present": True,
            "missing": False,
        }
    if not closing.is_usable_closing(feature):
        return {
            **_empty_closing("unusable_or_unreconciled_closing"),
            "present": True, "missing": False,
        }
    if not quarter_info.get("valid"):
        return {
            **_empty_closing("quarter_not_reconciled"), "present": True,
            "missing": False,
        }
    close = feature.get("close")
    if not isinstance(close, bool):
        return {
            **_empty_closing("invalid_closing_close"), "present": True,
            "missing": False,
        }
    overtime = feature.get("overtime", False)
    if not isinstance(overtime, bool):
        return {
            **_empty_closing("invalid_closing_overtime"), "present": True,
            "missing": False,
        }
    values = {}
    for field in ("minutes", "fga", "fta", "pts"):
        raw = feature.get(field)
        if raw is None or isinstance(raw, bool):
            return {
                **_empty_closing(f"invalid_closing_{field}"), "present": True,
                "missing": False,
            }
        try:
            number = float(raw)
        except (TypeError, ValueError, OverflowError):
            number = None
        if number is None or not math.isfinite(number) or number < 0:
            return {
                **_empty_closing(f"invalid_closing_{field}"), "present": True,
                "missing": False,
            }
        if field in {"fga", "fta", "pts"} and number != int(number):
            return {
                **_empty_closing(f"invalid_closing_{field}"), "present": True,
                "missing": False,
            }
        values[field] = number
    q4_minutes = float(quarter_info.get("fourthQuarterMinutes") or 0.0)
    if values["minutes"] > q4_minutes + 0.05:
        return {
            **_empty_closing("closing_minutes_exceed_q4"), "present": True,
            "missing": False,
        }
    branch = feature.get("branch")
    expected_branch = "close" if close else "lopsided"
    if branch is not None and branch != expected_branch:
        return {
            **_empty_closing("inconsistent_closing_branch"), "present": True,
            "missing": False,
        }
    return {
        "present": True, "valid": True, "missing": False, "reason": None,
        "close": close, "overtime": overtime, "minutes": values["minutes"],
        "fga": values["fga"], "fta": values["fta"], "pts": values["pts"],
    }


# ---------------------------------------------------------------------------
# Whole-row classification and window selection
def classify_donor_row(row):
    """Classify all donor groups for one row without mutating it."""
    provenance = row_provenance(row)
    base = {
        "row": row,
        "date": _date_text(row.get("date")) if isinstance(row, dict) else "",
        "game": (str(row.get("game")) if isinstance(row, dict)
                 and row.get("game") is not None else None),
        "player": (str(row.get("player")) if isinstance(row, dict)
                   and row.get("player") is not None else None),
        "minutes": None,
        "eligible": False,
        "exclusionReason": None,
        "participation": None,
        "box": {"valid": False, "reason": None, "counts": None},
        "quarter": _quarter_base(),
        "periodCounts": _empty_period_counts(),
        "closing": _empty_closing(),
        "provenance": provenance,
    }
    if not isinstance(row, dict):
        base["box"]["reason"] = "row_not_mapping"
        base["exclusionReason"] = "row_not_mapping"
        return base
    participation = participation_status(row)
    base["participation"] = participation
    minutes_ok, minutes, minutes_reason = validate_played_minutes(row)
    box_ok, counts, box_reason = validate_box_line(row)
    base["minutes"] = minutes
    base["box"] = {"valid": box_ok, "reason": box_reason, "counts": counts}
    if box_reason == "missing_score_fields":
        base["box"]["missingFields"] = [
            field for field in scoring_line.COUNT_FIELDS
            if field not in row or row.get(field) is None
        ]
    if participation["status"] != "played":
        base["exclusionReason"] = participation["reason"]
        return base
    if not minutes_ok:
        base["exclusionReason"] = minutes_reason
        return base
    if not box_ok:
        base["exclusionReason"] = box_reason
        return base
    base["eligible"] = True
    exposure_info = validate_quarter_exposure(row, minutes)
    base["exposure"] = exposure_info
    base["quarter"] = classify_quarter(row, minutes)
    base["periodCounts"] = classify_period_counts(row, exposure_info)
    base["closing"] = classify_closing(row, base["quarter"])
    return base


def select_profile_donors(rows, day, *, window_limit=WINDOW_LIMIT):
    """Select and validate the bounded donor window for one profile."""
    day_iso = _date_text(day)
    raw_rows = list(rows or ())
    date_excluded = 0
    non_played = 0
    pre_window_reasons = Counter()
    candidates = []
    for row in raw_rows:
        if not isinstance(row, dict):
            pre_window_reasons["row_not_mapping"] += 1
            continue
        date_text = _date_text(row.get("date"))
        if not date_text or date_text >= day_iso:
            date_excluded += 1
            continue
        minutes_state, minutes_value = _raw_minutes_probe(row)
        if minutes_state == "not_played":
            non_played += 1
            continue
        if minutes_state == "invalid":
            pre_window_reasons["invalid_minutes"] += 1
            continue
        candidates.append((row, minutes_value))
    candidates.sort(key=lambda pair: (
        _date_text(pair[0].get("date")), str(pair[0].get("game", ""))))
    window = candidates[-int(window_limit):] if window_limit else []
    window_excluded = max(0, len(candidates) - len(window))
    evaluated = []
    eligible = []
    excluded_reasons = Counter()
    for row, _minutes in window:
        info = classify_donor_row(row)
        evaluated.append(info)
        if info["eligible"]:
            eligible.append(info)
        else:
            excluded_reasons[info["exclusionReason"] or "invalid_donor"] += 1
    base_coverage = {
        "contractVersion": PROFILE_DONOR_CONTRACT_VERSION,
        "targetDate": day_iso,
        "rawRows": len(raw_rows),
        "dateExcludedRows": date_excluded,
        "nonPlayedRows": non_played,
        "preWindowExcludedReasons": dict(sorted(pre_window_reasons.items())),
        "playedCandidateRows": len(candidates),
        "windowLimit": int(window_limit),
        "windowExcludedRows": window_excluded,
        "evaluatedRows": len(evaluated),
        "eligibleRows": len(eligible),
        "excludedRows": len(evaluated) - len(eligible),
        "excludedReasons": dict(sorted(excluded_reasons.items())),
    }
    coverage = summarize_donor_coverage(eligible, evaluated, base_coverage)
    return {
        "eligible": eligible,
        "evaluated": evaluated,
        "coverage": coverage,
    }


def summarize_donor_coverage(eligible, evaluated, base_coverage):
    """Build explicit raw/eligible/excluded group coverage counters."""
    coverage = dict(base_coverage)
    quarter_present = [info for info in eligible if info["quarter"]["present"]]
    quarter_valid = [info for info in eligible if info["quarter"]["valid"]]
    quarter_rejected = [info for info in quarter_present
                        if not info["quarter"]["valid"]]
    quarter_reasons = Counter(
        f"{QUARTER_REJECTION_PREFIX}{info['quarter'].get('reason')}"
        for info in quarter_rejected)
    quarter_total_minutes = round(sum(
        info["quarter"]["totalMinutes"] for info in quarter_valid), 4)
    quarter = {
        "rawBoxRows": len(eligible),
        "presentRows": len(quarter_present),
        "eligibleRows": len(quarter_valid),
        "eligibleGames": len(quarter_valid),
        "reconciledQuarterGames": len(quarter_valid),
        "reconciledQuarterMinutes": quarter_total_minutes,
        "missingRows": len(eligible) - len(quarter_present),
        "rejectedRows": len(quarter_rejected),
        "rejectedReasons": dict(sorted(quarter_reasons.items())),
        "totalMinutes": quarter_total_minutes,
        "regulationMinutes": round(sum(
            info["quarter"]["regulationMinutes"] for info in quarter_valid), 4),
        "overtimeMinutes": round(sum(
            info["quarter"]["overtimeMinutes"] for info in quarter_valid), 4),
        "fourthQuarterMinutes": round(sum(
            info["quarter"]["fourthQuarterMinutes"] for info in quarter_valid), 4),
        "overtimeGames": sum(
            1 for info in quarter_valid if info["quarter"].get("overtime")),
        "distinctGames": len({
            info["game"] for info in quarter_valid if info["game"] is not None}),
    }
    stat_support = {stat: 0 for stat in PERIOD_STATS}
    stat_present_rows = {stat: 0 for stat in PERIOD_STATS}
    stat_missing_rows = {stat: 0 for stat in PERIOD_STATS}
    stat_rejected_reasons = {stat: Counter() for stat in PERIOD_STATS}
    rejected_stat_rows = 0
    rejected_stat_vectors = 0
    for info in eligible:
        group = info["periodCounts"]
        row_has_rejection = False
        for stat in PERIOD_STATS:
            stat_info = group["stats"][stat]
            if not stat_info["present"]:
                stat_missing_rows[stat] += 1
                continue
            stat_present_rows[stat] += 1
            if stat_info["valid"]:
                stat_support[stat] += 1
            else:
                rejected_stat_vectors += 1
                row_has_rejection = True
                stat_rejected_reasons[stat][
                    stat_info.get("reason") or "invalid_period_count"] += 1
        if row_has_rejection:
            rejected_stat_rows += 1
    period_counts = {
        "rawBoxRows": len(eligible),
        "rowsWithMapping": sum(
            1 for info in eligible if info["periodCounts"]["dictPresent"]),
        "rowsWithValidExposure": sum(
            1 for info in eligible if info["periodCounts"]["exposureValid"]),
        "statPresentRows": stat_present_rows,
        "statMissingRows": stat_missing_rows,
        "statSupport": stat_support,
        "statRejectedReasons": {
            stat: dict(sorted(counter.items()))
            for stat, counter in stat_rejected_reasons.items()
        },
        "rejectedStatRows": rejected_stat_rows,
        "rejectedStatVectors": rejected_stat_vectors,
        "minimumGames": MIN_COUNT_DONOR_GAMES,
        "statsWithSufficientSupport": [
            stat for stat in PERIOD_STATS
            if stat_support[stat] >= MIN_COUNT_DONOR_GAMES
        ],
    }
    closing_present = [info for info in eligible if info["closing"]["present"]]
    closing_valid = [info for info in eligible if info["closing"]["valid"]]
    closing_rejected = [info for info in closing_present
                        if not info["closing"]["valid"]]
    closing_reasons = Counter(
        f"{CLOSING_REJECTION_PREFIX}{info['closing'].get('reason')}"
        for info in closing_rejected)
    closing_close_games = sum(
        1 for info in closing_valid if info["closing"].get("close"))
    closing_lopsided_games = sum(
        1 for info in closing_valid
        if info["closing"].get("close") is False)
    closing_coverage = {
        "rawBoxRows": len(eligible),
        "quarterEligibleRows": len(quarter_valid),
        "presentRows": len(closing_present),
        "usableGames": len(closing_valid),
        "available": bool(len(closing_valid) >= 5
                          and closing_close_games >= 2
                          and closing_lopsided_games >= 2),
        "rejectedRows": len(closing_rejected),
        "rejectedReasons": dict(sorted(closing_reasons.items())),
        "missingRows": len(eligible) - len(closing_present),
        "missingOnQuarterRows": len(quarter_valid) - sum(
            1 for info in quarter_valid if info["closing"]["present"]),
        "closeGames": closing_close_games,
        "lopsidedGames": closing_lopsided_games,
        "overtimeGames": sum(
            1 for info in closing_valid if info["closing"].get("overtime")),
    }
    provenance_infos = evaluated if evaluated else eligible
    known = sorted(
        info["provenance"]["knownFrom"] for info in provenance_infos
        if info["provenance"]["knownFrom"] is not None)
    provenance = {
        "evaluatedRows": len(provenance_infos),
        "revisionTaggedRows": sum(
            1 for info in provenance_infos
            if info["provenance"].get("revisionTagged")),
        "legacyBlankKnownFromRows": sum(
            1 for info in provenance_infos
            if info["provenance"].get("legacyBlankKnownFrom")),
        "knownFromRange": ({"from": known[0], "to": known[-1]}
                           if known else None),
        "availabilityFields": [
            "_known_from", "_known_until", "known_from", "known_until",
            "knownFrom", "knownUntil",
        ],
    }
    missing_score_fields = sorted({
        field for info in evaluated
        if (info.get("box") or {}).get("reason") == "missing_score_fields"
        for field in ((info.get("box") or {}).get("missingFields") or [])
    })
    coverage.update({
        "eligibleDonors": len(eligible),
        "excludedDonors": len(evaluated) - len(eligible),
        "quarter": quarter,
        "periodCounts": period_counts,
        "closing": closing_coverage,
        "provenance": provenance,
        "missingScoreFields": missing_score_fields,
        "hasInvalidDonors": bool(
            coverage.get("excludedRows")
            or quarter["rejectedRows"]
            or rejected_stat_vectors
            or closing_coverage["rejectedRows"]),
    })
    return coverage


def profile_identity(selection, team, day, *, model_version=None):
    """Content/revision identity binding validated source rows and availability."""
    evaluated = list(selection.get("evaluated") or ())
    entries = []
    for info in evaluated:
        row = info.get("row")
        provenance = info.get("provenance") or {}
        period_counts = info.get("periodCounts") or {}
        stats = period_counts.get("stats") or {}
        entries.append({
            "game": info.get("game"),
            "date": info.get("date"),
            "player": info.get("player"),
            "knownFrom": provenance.get("knownFrom"),
            "knownUntil": provenance.get("knownUntil"),
            "bodySha256": canonical_json_sha256(row),
            "eligible": bool(info.get("eligible")),
            "exclusionReason": info.get("exclusionReason"),
            "quarterValid": bool((info.get("quarter") or {}).get("valid")),
            "quarterReason": (info.get("quarter") or {}).get("reason"),
            "validCountStats": [
                stat for stat in PERIOD_STATS
                if (stats.get(stat) or {}).get("valid")],
            "closingValid": bool((info.get("closing") or {}).get("valid")),
        })
    known = sorted(
        entry["knownFrom"] for entry in entries
        if entry["knownFrom"] is not None)
    material = {
        "contractVersion": PROFILE_DONOR_CONTRACT_VERSION,
        "team": str(team) if team is not None else None,
        "targetDate": _date_text(day),
        "modelVersion": model_version,
        "evaluated": entries,
    }
    return {
        "contractVersion": PROFILE_DONOR_CONTRACT_VERSION,
        "sourceDigest": canonical_json_sha256(material),
        "evaluatedRows": len(entries),
        "eligibleRows": sum(1 for entry in entries if entry["eligible"]),
        "legacyBlankKnownFromRows": sum(
            1 for entry in entries if entry["knownFrom"] is None),
        "knownFromRange": ({"from": known[0], "to": known[-1]}
                           if known else None),
        "bindsRevisionsAndAvailability": True,
    }


__all__ = [
    "PROFILE_DONOR_CONTRACT_VERSION", "WINDOW_LIMIT",
    "MIN_COUNT_DONOR_GAMES", "PERIOD_STATS",
    "canonical_json_sha256", "row_provenance", "source_rows_digest",
    "participation_status", "validate_played_minutes", "validate_box_line",
    "is_profile_box_donor", "validate_quarter_exposure", "classify_quarter",
    "classify_period_counts", "classify_closing", "classify_donor_row",
    "select_profile_donors", "summarize_donor_coverage", "profile_identity",
]
