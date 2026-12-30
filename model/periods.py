"""Reconciled quarter/period evidence, additive persistence merge and audit.

This module is the task-owned additive seam for assignment A02a.  It does not
change the baseline appearance schema: period features live in the existing
row body (``quarter`` exposure/shooting cells and ``periodCounts`` non-shot
counts) and are accompanied by static ``periodEvidence`` provenance metadata.
The persistence boundary is :func:`merge_archive_row` for full archive
observations and :func:`merge_period_patch` for a targeted period backfill.
A13a's durable appearance revision writer should call the same merge helper
before writing a current row and its superseded revision body so that period
evidence is never dropped or rewritten in place.
"""
from __future__ import annotations

import copy
import gzip
import json
import math
import sqlite3
from collections import defaultdict

from . import closing as closing_model

PERIOD_FEATURE_VERSION = "quarter-period-1"
PERIOD_SOURCE = "billmill-nba-archive:game_events+game_rotations+player_game_logs"
PERIOD_COUNTS = ("oreb", "dreb", "ast", "stl", "blk", "tov")
QUARTER_CELLS = 5
EXPOSURE_TOLERANCE_SECONDS = 2.0
LEGACY_FEATURE_VERSION = "legacy-unversioned"
LEGACY_SOURCE = "existing-appearance-row"

# Reasons that explicitly contradict a period group (as opposed to a missing
# archive table or rotation feed).  Kept here for diagnostics/audit.
MISSING_PERIOD_REASONS = {
    "missing_events", "missing_rotation_stints", "missing_period_count_stat",
    "missing_quarter", "missing_period_evidence",
}


def _unpack(value):
    return json.loads(gzip.decompress(value))


def _dict(value):
    return value if isinstance(value, dict) else {}


def _list(value):
    return list(value) if isinstance(value, (list, tuple)) else []


def _int(value):
    if isinstance(value, bool) or value is None:
        return None
    try:
        number = float(value)
        if not math.isfinite(number) or number != int(number):
            return None
        return int(number)
    except (TypeError, ValueError, OverflowError):
        return None


def _float(value):
    if isinstance(value, bool) or value is None:
        return None
    try:
        number = float(value)
        if not math.isfinite(number):
            return None
        return number
    except (TypeError, ValueError, OverflowError):
        return None


def _sorted_strings(values):
    return sorted({str(value) for value in (values or ()) if value is not None})


def _played(row):
    return _float(row.get("min")) is not None and float(row.get("min")) > 0


def _seconds_for(row):
    minutes = _float(row.get("min"))
    return None if minutes is None else minutes * 60.0


def _box_shooting(row):
    fields = ("fgm", "fga", "fg3m", "fg3a", "ftm", "fta")
    values = [_int(row.get(field)) for field in fields]
    if any(value is None for value in values):
        return None
    fgm, fga, fg3m, fg3a, ftm, fta = values
    if any(value < 0 for value in values):
        return None
    return fga - fg3a, fg3a, fta, fgm - fg3m, fg3m, ftm


def validate_quarter(row, quarter=None):
    """Return ``(valid, reason)`` for a five-cell quarter feature vs its box row."""
    if quarter is None:
        quarter = row.get("quarter")
    if quarter is None:
        return False, "missing_quarter"
    if not isinstance(quarter, list) or len(quarter) != QUARTER_CELLS:
        return False, "invalid_quarter_shape"
    seconds = []
    attempts = []
    makes = []
    for cell in quarter:
        if not isinstance(cell, dict):
            return False, "invalid_quarter_cell"
        value = _float(cell.get("seconds"))
        if value is None or value < 0:
            return False, "invalid_quarter_seconds"
        att = cell.get("attempts")
        mak = cell.get("makes")
        if (not isinstance(att, list) or not isinstance(mak, list)
                or len(att) != 3 or len(mak) != 3):
            return False, "invalid_quarter_shots"
        att_values = [_int(item) for item in att]
        mak_values = [_int(item) for item in mak]
        if any(item is None or item < 0 for item in att_values + mak_values):
            return False, "invalid_quarter_shots"
        if any(mak_values[i] > att_values[i] for i in range(3)):
            return False, "quarter_makes_exceed_attempts"
        seconds.append(value)
        attempts.append(att_values)
        makes.append(mak_values)
    expected = _box_shooting(row)
    if expected is None:
        return False, "quarter_shot_totals_mismatch"
    expected_attempts = list(expected[:3])
    expected_makes = list(expected[3:])
    totals_attempts = [sum(cell[i] for cell in attempts) for i in range(3)]
    totals_makes = [sum(cell[i] for cell in makes) for i in range(3)]
    if totals_attempts != expected_attempts or totals_makes != expected_makes:
        return False, "quarter_shot_totals_mismatch"
    expected_seconds = _seconds_for(row)
    if expected_seconds is None or abs(sum(seconds) - expected_seconds) > EXPOSURE_TOLERANCE_SECONDS:
        return False, "quarter_exposure_mismatch"
    return True, None


def quarter_exposure(row, quarter=None):
    """Return the five period exposures in seconds when structurally readable."""
    if quarter is None:
        quarter = row.get("quarter")
    if not isinstance(quarter, list) or len(quarter) != QUARTER_CELLS:
        return None
    seconds = []
    for cell in quarter:
        if not isinstance(cell, dict):
            return None
        value = _float(cell.get("seconds"))
        if value is None or value < 0:
            return None
        seconds.append(value)
    return seconds


def validate_period_stat(row, stat, values, exposure=None):
    """Validate one five-cell period count vector against its box row."""
    if not isinstance(values, list) or len(values) != QUARTER_CELLS:
        return False, "invalid_period_count_shape"
    parsed = [_int(item) for item in values]
    if any(item is None or item < 0 for item in parsed):
        return False, "invalid_period_count_values"
    box = _int(row.get(stat))
    if box is None or box < 0 or sum(parsed) != box:
        return False, "period_count_total_mismatch"
    if exposure is not None:
        for count, seconds in zip(parsed, exposure):
            if count > 0 and seconds <= 0:
                return False, "period_count_without_exposure"
    return True, None


def quarter_status(row):
    """Validate an existing row's quarter feature without relying on provenance."""
    valid, reason = validate_quarter(row)
    return ("verified", []) if valid else (
        "missing" if reason in {"missing_quarter"} else "rejected", [reason])


def period_counts_status(row):
    """Validate existing periodCounts and return ``(status, stats, reasons, stat_reasons)``."""
    values = row.get("periodCounts")
    exposure = quarter_exposure(row)
    stats = []
    stat_reasons = {}
    if not isinstance(values, dict):
        return "missing", stats, ["missing_period_counts"], stat_reasons
    for stat in PERIOD_COUNTS:
        if stat not in values:
            stat_reasons[stat] = "missing_period_count_stat"
            continue
        valid, reason = validate_period_stat(row, stat, values[stat], exposure)
        if valid:
            stats.append(stat)
        else:
            stat_reasons[stat] = reason or "invalid_period_count"
    if len(stats) == len(PERIOD_COUNTS):
        status = "verified"
    elif stats:
        status = "partial"
    else:
        status = "rejected"
    return status, stats, [], stat_reasons


def _evidence(row):
    value = row.get("periodEvidence") if isinstance(row, dict) else None
    return value if isinstance(value, dict) else None


def _group_provenance(row, group):
    evidence = _evidence(row) or {}
    group_evidence = _dict(evidence.get(group))
    preserved = _dict(group_evidence.get("preservedFrom"))
    if preserved.get("featureVersion"):
        return {
            "featureVersion": str(preserved.get("featureVersion")),
            "source": str(preserved.get("source") or LEGACY_SOURCE),
        }
    return {
        "featureVersion": str(evidence.get("featureVersion") or LEGACY_FEATURE_VERSION),
        "source": str(evidence.get("source") or LEGACY_SOURCE),
    }


def _incoming_quarter(row):
    """Return (actual_valid, actual_reason, evidence_status, evidence_reasons)."""
    valid, actual_reason = validate_quarter(row)
    evidence = _evidence(row)
    if evidence is None:
        return valid, actual_reason, ("verified" if valid else "missing"), (
            [] if valid else ["missing_period_evidence"])
    group = _dict(evidence.get("quarter"))
    status = group.get("status")
    reasons = _sorted_strings(group.get("reasons") or ())
    if valid:
        return True, None, "verified", []
    if status == "rejected":
        normal = "rejected"
    elif status == "missing" or (not group and actual_reason == "missing_quarter"):
        normal = "missing"
    else:
        normal = "missing" if actual_reason in MISSING_PERIOD_REASONS else "rejected"
    return False, actual_reason, normal, reasons or ([actual_reason] if actual_reason else [])


def _incoming_counts(row):
    """Return validated incoming count vectors and extraction evidence status."""
    evidence = _evidence(row)
    group = _dict((evidence or {}).get("periodCounts"))
    raw_values = row.get("periodCounts") if isinstance(row.get("periodCounts"), dict) else {}
    exposure = quarter_exposure(row)
    verified = {}
    validation_reasons = {}
    for stat in PERIOD_COUNTS:
        if stat not in raw_values:
            continue
        valid, reason = validate_period_stat(row, stat, raw_values[stat], exposure)
        if valid:
            verified[stat] = list(raw_values[stat])
        else:
            validation_reasons[stat] = reason or "invalid_period_count"
    evidence_reasons = _sorted_strings(group.get("reasons") or ())
    evidence_stat_reasons = {
        stat: str(reason)
        for stat, reason in _dict(group.get("statReasons")).items()
        if stat in PERIOD_COUNTS and reason is not None
    }
    if len(verified) == len(PERIOD_COUNTS):
        status = "verified"
    elif verified:
        status = "partial"
    else:
        status = group.get("status") if group.get("status") in {"missing", "rejected"} else (
            "missing" if not raw_values else "rejected")
    stat_reasons = {}
    for stat in PERIOD_COUNTS:
        if stat in verified:
            continue
        stat_reasons[stat] = (
            evidence_stat_reasons.get(stat)
            or validation_reasons.get(stat)
            or ("missing_period_count_stat" if stat not in raw_values
                else "invalid_period_count"))
    if not raw_values and not group:
        evidence_reasons = ["missing_period_evidence"]
    elif (not raw_values and not evidence_reasons
          and group.get("status") == "missing"):
        evidence_reasons = ["missing_period_counts"]
    return verified, status, evidence_reasons, stat_reasons


def _compatible_quarter(row, candidate):
    """True when candidate quarter is structurally valid for row's box totals."""
    valid, _ = validate_quarter(row, candidate)
    return valid


def _compatible_stat(row, stat, values, exposure):
    valid, reason = validate_period_stat(row, stat, values, exposure)
    return valid, reason


def _with_period_fields(row, quarter, counts):
    probe = dict(row)
    probe.pop("quarter", None)
    probe.pop("periodCounts", None)
    if quarter is not None:
        probe["quarter"] = quarter
    if counts is not None:
        probe["periodCounts"] = counts
    return probe


def _merge_periods(old, incoming, *, base, replace=False):
    """Shared additive merge for archive rows and targeted period patches."""
    result = copy.deepcopy(base)
    evidence_in = _evidence(incoming)
    evidence_old = _evidence(old) if isinstance(old, dict) else None
    if evidence_in is None and evidence_old is None:
        return copy.deepcopy(incoming) if base is incoming else copy.deepcopy(old)

    incoming_q_valid, incoming_q_reason, incoming_q_status, incoming_q_reasons = (
        _incoming_quarter(incoming))
    old_q_valid = bool(isinstance(old, dict) and validate_quarter(old)[0])
    old_quarter = copy.deepcopy(old.get("quarter")) if old_q_valid else None

    # Decide final quarter first; the result row's box totals drive validation.
    base_without_periods = _with_period_fields(result, None, None)
    # Incoming quarter must reconcile to the final target row's box totals.
    incoming_quarter_applied = False
    final_quarter = None
    if incoming_q_valid:
        if _compatible_quarter(base_without_periods, incoming.get("quarter")):
            final_quarter = copy.deepcopy(incoming.get("quarter"))
            incoming_quarter_applied = True
        else:
            incoming_q_valid = False
            incoming_q_reason = "quarter_box_score_mismatch"
            incoming_q_status = "rejected"
            incoming_q_reasons = _sorted_strings([*incoming_q_reasons, incoming_q_reason])

    preserved_quarter = False
    old_quarter_compatible = (
        old_quarter is not None
        and _compatible_quarter(base_without_periods, old_quarter))
    if final_quarter is None and not replace and old_quarter_compatible:
        final_quarter = copy.deepcopy(old_quarter)
        preserved_quarter = True

    exposure = quarter_exposure({"quarter": final_quarter}) if final_quarter is not None else None
    # Validate the final row base with the chosen quarter before count checks.
    final_base = _with_period_fields(base_without_periods, final_quarter, None)

    incoming_counts, incoming_pc_status, incoming_pc_reasons, incoming_stat_reasons = (
        _incoming_counts(incoming))
    old_values = old.get("periodCounts") if isinstance(old, dict) and isinstance(
        old.get("periodCounts"), dict) else {}
    old_exposure = quarter_exposure(old) if isinstance(old, dict) else None

    final_counts = {}
    preserved_stats = []
    stat_reasons = {}
    for stat in PERIOD_COUNTS:
        applied = False
        if stat in incoming_counts:
            valid, reason = _compatible_stat(final_base, stat, incoming_counts[stat], exposure)
            if valid:
                final_counts[stat] = list(incoming_counts[stat])
                applied = True
            else:
                stat_reasons[stat] = reason or "period_count_box_score_mismatch"
        if applied:
            continue
        preserved = False
        if (not replace and stat in old_values
                and (old_quarter is None or old_quarter_compatible)):
            old_valid, _ = validate_period_stat(old, stat, old_values[stat], old_exposure)
            if old_valid:
                target_valid, target_reason = _compatible_stat(
                    final_base, stat, old_values[stat], exposure)
                if target_valid:
                    final_counts[stat] = list(old_values[stat])
                    preserved_stats.append(stat)
                    preserved = True
                else:
                    stat_reasons[stat] = target_reason or "period_count_box_score_mismatch"
        if preserved:
            continue
        if stat not in stat_reasons:
            stat_reasons[stat] = incoming_stat_reasons.get(
                stat, "missing_period_count_stat" if stat not in incoming_counts
                else "invalid_period_count")

    ordered_counts = None
    if final_counts:
        ordered_counts = {stat: final_counts[stat] for stat in PERIOD_COUNTS if stat in final_counts}
        result["periodCounts"] = ordered_counts
    else:
        result.pop("periodCounts", None)

    if final_quarter is not None:
        result["quarter"] = final_quarter
    else:
        result.pop("quarter", None)

    if len(final_counts) == len(PERIOD_COUNTS):
        final_pc_status = "verified"
    elif final_counts:
        final_pc_status = "partial"
    else:
        final_pc_status = incoming_pc_status if incoming_pc_status in {"missing", "rejected"} else "rejected"
        if incoming_pc_status in {"verified", "partial"}:
            final_pc_status = "rejected"

    # Build deterministic static periodEvidence metadata.
    include_evidence = (
        evidence_in is not None or evidence_old is not None
        or final_quarter is not None or final_counts)
    if include_evidence:
        top_version = ((evidence_in or {}).get("featureVersion")
                       or (evidence_old or {}).get("featureVersion")
                       or PERIOD_FEATURE_VERSION)
        top_source = ((evidence_in or {}).get("source")
                      or (evidence_old or {}).get("source")
                      or PERIOD_SOURCE)
        metadata = {
            "featureVersion": str(top_version),
            "source": str(top_source),
        }
        if final_quarter is None:
            metadata["quarter"] = {
                "status": incoming_q_status,
                "reasons": _sorted_strings(incoming_q_reasons or (
                    [incoming_q_reason] if incoming_q_reason else [])),
            }
        elif preserved_quarter:
            group = {
                "status": "verified",
                "preserved": True,
                "preservedFrom": _group_provenance(old, "quarter"),
                "incomingStatus": incoming_q_status,
            }
            if incoming_q_reasons:
                group["incomingReasons"] = _sorted_strings(incoming_q_reasons)
            metadata["quarter"] = group
        else:
            metadata["quarter"] = {"status": "verified"}

        pc_group = {
            "status": final_pc_status,
            "stats": [stat for stat in PERIOD_COUNTS if stat in final_counts],
        }
        if not final_counts:
            group_reasons = list(incoming_pc_reasons)
            if not group_reasons:
                group_reasons = sorted(set(stat_reasons.values()))
            if group_reasons:
                pc_group["reasons"] = _sorted_strings(group_reasons)
        if stat_reasons:
            pc_group["statReasons"] = {
                stat: str(stat_reasons[stat]) for stat in PERIOD_COUNTS
                if stat in stat_reasons and stat not in final_counts
            }
        if preserved_stats:
            pc_group["preservedStats"] = [
                stat for stat in PERIOD_COUNTS if stat in preserved_stats]
            pc_group["preservedFrom"] = _group_provenance(old, "periodCounts")
            pc_group["incomingStatus"] = incoming_pc_status
            if incoming_pc_reasons:
                pc_group["incomingReasons"] = _sorted_strings(incoming_pc_reasons)
        metadata["periodCounts"] = pc_group
        result["periodEvidence"] = metadata
    else:
        result.pop("periodEvidence", None)
    return result


def row_has_period_evidence(row):
    """True when a row carries additive period provenance metadata."""
    return isinstance(row, dict) and row.get("periodEvidence") is not None


BOX_IDENTITY_FIELDS = ("fgm", "fga", "fg3m", "fg3a", "ftm", "fta",
                       "oreb", "dreb", "ast", "stl", "blk", "tov")


def box_line_matches(old, incoming):
    """True when the source box totals used by period validation agree.

    Targeted period backfill must not rewrite a changed box line or closing
    line; those corrections belong to the full archive import/refresh path.
    """
    if not isinstance(old, dict) or not isinstance(incoming, dict):
        return False
    if str(old.get("date") or "")[:10] != str(incoming.get("date") or "")[:10]:
        return False
    old_min, new_min = _float(old.get("min")), _float(incoming.get("min"))
    if old_min is None or new_min is None or abs(old_min - new_min) > 1e-6:
        return False
    for field in BOX_IDENTITY_FIELDS:
        left, right = _int(old.get(field)), _int(incoming.get(field))
        if left is None or right is None or left != right:
            return False
    return True


def merge_archive_row(old, incoming, *, replace=False):
    """Merge an archive observation with its previous current row.

    The incoming archive row provides the box line, team/status fields and any
    verified period groups.  Verified period groups already present on ``old``
    are preserved when the incoming row has missing/unreconciled groups *and*
    the target box totals still reconcile to the old period feature.  Changed
    box totals or ``replace=True`` explicitly drop the stale group; the old
    body remains preserved in the revision caller's history.
    """
    if old is None:
        return copy.deepcopy(incoming)
    if not isinstance(old, dict) or not isinstance(incoming, dict):
        return copy.deepcopy(incoming)
    if _evidence(old) is None and _evidence(incoming) is None:
        # Legacy/non-period rows keep byte-identical replacement semantics.
        return copy.deepcopy(incoming)
    return _merge_periods(old, incoming, base=incoming, replace=replace)


def merge_period_patch(old, incoming, *, replace=False):
    """Apply only period evidence from ``incoming`` onto existing ``old`` row.

    Unrelated fields on ``old`` (closing, starter, team, status, etc.) are
    preserved byte-for-byte in value.  Incoming period groups are used only
    when they reconcile to the existing final box totals; otherwise verified
    groups already on ``old`` are retained unless ``replace=True``.
    """
    if not isinstance(old, dict):
        return copy.deepcopy(incoming)
    if not isinstance(incoming, dict):
        return copy.deepcopy(old)
    if _evidence(incoming) is None and not any(
            key in incoming for key in ("quarter", "periodCounts")):
        # Not a period observation (for example a DNP/status-only row).
        return copy.deepcopy(old)
    return _merge_periods(old, incoming, base=old, replace=replace)


def period_coverage_summary(rows):
    """Compact coverage/rejection metadata for archive imports and diagnostics."""
    rows = list(rows or ())
    total = len(rows)
    played = 0
    quarter_rows = 0
    period_count_rows = 0
    quarter_status = defaultdict(int)
    period_count_status = defaultdict(int)
    stat_rows = {stat: 0 for stat in PERIOD_COUNTS}
    quarter_games = set()
    period_count_games = set()
    overtime_rows = 0
    overtime_games = set()
    evidence_rows = 0
    current_feature_rows = 0
    preserved_rows = 0
    reason_counts = defaultdict(int)
    dates = []
    for row in rows:
        if not isinstance(row, dict):
            continue
        day = str(row.get("date") or "")[:10]
        if day:
            dates.append(day)
        if "quarter" in row:
            quarter_rows += 1
        if "periodCounts" in row:
            period_count_rows += 1
        if not _played(row):
            continue
        played += 1
        evidence = _evidence(row)
        if evidence is not None:
            evidence_rows += 1
            if evidence.get("featureVersion") == PERIOD_FEATURE_VERSION:
                current_feature_rows += 1
                if any(_dict(evidence.get(group)).get("preserved")
                       for group in ("quarter", "periodCounts")) or _dict(
                           evidence.get("periodCounts")).get("preservedStats"):
                    preserved_rows += 1
            for group_name in ("quarter", "periodCounts"):
                group = _dict(evidence.get(group_name))
                for reason in group.get("reasons") or ():
                    reason_counts[str(reason)] += 1
                for reason in _dict(group.get("statReasons")).values():
                    reason_counts[str(reason)] += 1
                for reason in group.get("incomingReasons") or ():
                    reason_counts[str(reason)] += 1
        q_status = None
        if evidence is not None:
            group = _dict(evidence.get("quarter"))
            q_status = group.get("status")
        if q_status not in {"verified", "missing", "rejected"}:
            q_status, _ = quarter_status(row)
        if "quarter" in row:
            quarter_status[q_status] += 1
            quarter_games.add(str(row.get("game")))
            exposure = quarter_exposure(row)
            if exposure is not None and exposure[4] > 0:
                overtime_rows += 1
                overtime_games.add(str(row.get("game")))
        else:
            quarter_status[q_status if q_status in {"missing", "rejected"} else "missing"] += 1
        pc_status = None
        if evidence is not None:
            group = _dict(evidence.get("periodCounts"))
            pc_status = group.get("status")
        if pc_status not in {"verified", "partial", "missing", "rejected"}:
            pc_status, _, _, _ = period_counts_status(row)
        if isinstance(row.get("periodCounts"), dict) and row["periodCounts"]:
            for stat in PERIOD_COUNTS:
                if stat in row["periodCounts"]:
                    stat_rows[stat] += 1
            period_count_status[pc_status] += 1
            period_count_games.add(str(row.get("game")))
        else:
            period_count_status[pc_status if pc_status in {"partial", "missing", "rejected"}
                                 else "missing"] += 1
    return {
        "featureVersion": PERIOD_FEATURE_VERSION,
        "source": PERIOD_SOURCE,
        "totalRows": total,
        "playedRows": played,
        "quarterRows": quarter_rows,
        "periodCountRows": period_count_rows,
        "quarterStatusCounts": dict(sorted(quarter_status.items())),
        "periodCountStatusCounts": dict(sorted(period_count_status.items())),
        "statRows": dict(sorted(stat_rows.items())),
        "quarterGames": len(quarter_games),
        "periodCountGames": len(period_count_games),
        "overtimeRows": overtime_rows,
        "overtimeGames": len(overtime_games),
        "evidenceRows": evidence_rows,
        "currentFeatureRows": current_feature_rows,
        "preservedRows": preserved_rows,
        "reasonCounts": dict(sorted(reason_counts.items())),
        "dateRange": ({"from": min(dates), "to": max(dates)} if dates else None),
    }


def period_archive_complete(metadata):
    """True only for current-version, non-empty, complete period metadata."""
    if not isinstance(metadata, dict):
        return False
    if metadata.get("periodFeatureVersion") != PERIOD_FEATURE_VERSION:
        return False
    if metadata.get("periodSource") != PERIOD_SOURCE:
        return False
    coverage = metadata.get("periodCoverage")
    if not isinstance(coverage, dict):
        return False
    if coverage.get("featureVersion") != PERIOD_FEATURE_VERSION:
        return False
    if coverage.get("source") != PERIOD_SOURCE:
        return False
    quarter_rows = metadata.get("quarterRows")
    period_count_rows = metadata.get("periodCountRows")
    if not isinstance(quarter_rows, int) or isinstance(quarter_rows, bool) or quarter_rows < 0:
        return False
    if (not isinstance(period_count_rows, int) or isinstance(period_count_rows, bool)
            or period_count_rows < 0):
        return False
    if coverage.get("quarterRows") != quarter_rows:
        return False
    if coverage.get("periodCountRows") != period_count_rows:
        return False
    played = coverage.get("playedRows")
    if not isinstance(played, int) or isinstance(played, bool) or played < 0:
        return False
    if played > 0 and (quarter_rows <= 0 or period_count_rows <= 0):
        return False
    return True


def _scan_table(db, table, *, revisions=False):
    try:
        columns = {row[1] for row in db.execute(f'PRAGMA table_info("{table}")')}
    except sqlite3.Error:
        columns = set()
    if not columns:
        rows = ()
    elif "known_from" in columns:
        if revisions:
            rows = db.execute(
                f"SELECT body, known_from FROM {table} ORDER BY date,game,player,known_from")
        else:
            rows = db.execute(
                f"SELECT body, known_from FROM {table} ORDER BY date,game,player")
    else:
        if revisions:
            rows = ((body, "") for (body,) in db.execute(
                f"SELECT body FROM {table} ORDER BY date,game,player"))
        else:
            rows = ((body, "") for (body,) in db.execute(
                f"SELECT body FROM {table} ORDER BY date,game,player"))
    stats = {
        "rows": 0,
        "playedRows": 0,
        "quarterRows": 0,
        "periodCountRows": 0,
        "quarterGames": set(),
        "periodCountGames": set(),
        "overtimeRows": 0,
        "overtimeGames": set(),
        "statRows": {stat: 0 for stat in PERIOD_COUNTS},
        "quarterStatusCounts": defaultdict(int),
        "periodCountStatusCounts": defaultdict(int),
        "evidenceRows": 0,
        "legacyEvidenceRows": 0,
        "currentFeatureRows": 0,
        "preservedRows": 0,
        "reasonCounts": defaultdict(int),
        "dates": [],
        "known_from": [],
    }
    for body, known_from in rows:
        if known_from is not None:
            stats["known_from"].append(str(known_from))
        try:
            row = _unpack(body)
        except Exception:
            continue
        if not isinstance(row, dict):
            continue
        stats["rows"] += 1
        day = str(row.get("date") or "")[:10]
        if day:
            stats["dates"].append(day)
        has_quarter = "quarter" in row
        has_counts = bool(isinstance(row.get("periodCounts"), dict)
                          and row["periodCounts"])
        if has_quarter:
            stats["quarterRows"] += 1
        if has_counts:
            stats["periodCountRows"] += 1
        evidence = _evidence(row)
        if evidence is not None:
            stats["evidenceRows"] += 1
            if evidence.get("featureVersion") == PERIOD_FEATURE_VERSION:
                stats["currentFeatureRows"] += 1
            else:
                stats["legacyEvidenceRows"] += 1
            if any(_dict(evidence.get(group)).get("preserved")
                   for group in ("quarter", "periodCounts")) or _dict(
                       evidence.get("periodCounts")).get("preservedStats"):
                stats["preservedRows"] += 1
            for group_name in ("quarter", "periodCounts"):
                group = _dict(evidence.get(group_name))
                for reason in group.get("reasons") or ():
                    stats["reasonCounts"][str(reason)] += 1
                for reason in _dict(group.get("statReasons")).values():
                    stats["reasonCounts"][str(reason)] += 1
                for reason in group.get("incomingReasons") or ():
                    stats["reasonCounts"][str(reason)] += 1
        if not _played(row):
            continue
        stats["playedRows"] += 1
        game = str(row.get("game"))
        if has_quarter:
            stats["quarterGames"].add(game)
            exposure = quarter_exposure(row)
            if exposure is not None and exposure[4] > 0:
                stats["overtimeRows"] += 1
                stats["overtimeGames"].add(game)
        if evidence is not None:
            q_status = _dict(evidence.get("quarter")).get("status")
            pc_status = _dict(evidence.get("periodCounts")).get("status")
        else:
            q_status = pc_status = None
        if q_status in {"verified", "missing", "rejected"}:
            stats["quarterStatusCounts"][q_status] += 1
        else:
            valid, reason = validate_quarter(row) if has_quarter else (
                False, "missing_quarter")
            if valid:
                stats["quarterStatusCounts"]["verified"] += 1
            else:
                stats["quarterStatusCounts"][
                    "missing" if reason in MISSING_PERIOD_REASONS else "rejected"] += 1
        if has_counts:
            stats["periodCountGames"].add(game)
            for stat in PERIOD_COUNTS:
                if stat in row["periodCounts"]:
                    stats["statRows"][stat] += 1
        if pc_status in {"verified", "partial", "missing", "rejected"} and (
                has_counts or pc_status in {"missing", "rejected"}):
            stats["periodCountStatusCounts"][pc_status] += 1
        else:
            pc_status, _, _, _ = period_counts_status(row)
            stats["periodCountStatusCounts"][pc_status] += 1
    dates = stats.pop("dates")
    known = stats.pop("known_from")
    return {
        **{key: value for key, value in stats.items()
           if key not in {"quarterGames", "periodCountGames", "overtimeGames",
                          "statRows", "quarterStatusCounts", "periodCountStatusCounts",
                          "reasonCounts"}},
        "quarterGames": len(stats["quarterGames"]),
        "periodCountGames": len(stats["periodCountGames"]),
        "overtimeGames": len(stats["overtimeGames"]),
        "statRows": dict(sorted(stats["statRows"].items())),
        "quarterStatusCounts": dict(sorted(stats["quarterStatusCounts"].items())),
        "periodCountStatusCounts": dict(sorted(stats["periodCountStatusCounts"].items())),
        "reasonCounts": dict(sorted(stats["reasonCounts"].items())),
        "dateRange": ({"from": min(dates), "to": max(dates)} if dates else None),
        "knownFromRange": ({"from": min(known), "to": max(known)} if known else None),
    }


def period_audit(db):
    """Read-only current/revision/archive coverage for period features."""
    current = _scan_table(db, "appearances")
    revisions = _scan_table(db, "appearance_revisions", revisions=True)
    try:
        revision_columns = {
            row[1] for row in db.execute("PRAGMA table_info(appearance_revisions)")}
    except sqlite3.Error:
        revision_columns = set()
    revisions["distinctRevisions"] = (
        db.execute("SELECT COUNT(*) FROM appearance_revisions").fetchone()[0]
        if revision_columns else 0)
    revisions["rowsWithQuarter"] = revisions.pop("quarterRows")
    revisions["rowsWithPeriodCounts"] = revisions.pop("periodCountRows")
    archives = []
    try:
        input_rows = db.execute(
            "SELECT name, body FROM inputs WHERE name LIKE 'archive:%' ORDER BY name")
    except Exception:
        input_rows = ()
    for name, body in input_rows:
        try:
            meta = _unpack(body)
        except Exception:
            continue
        if not isinstance(meta, dict):
            continue
        archives.append({
            "name": name,
            "status": meta.get("status"),
            "season": meta.get("season"),
            "rows": meta.get("rows"),
            "quarterRows": meta.get("quarterRows"),
            "periodCountRows": meta.get("periodCountRows"),
            "periodFeatureVersion": meta.get("periodFeatureVersion"),
            "periodSource": meta.get("periodSource"),
            "periodCoverage": meta.get("periodCoverage"),
            "periodArchiveComplete": period_archive_complete(meta),
            "through": meta.get("through"),
        })
    return {
        "featureVersion": PERIOD_FEATURE_VERSION,
        "source": PERIOD_SOURCE,
        "units": {
            "quarterCells": "4 regulation periods + separate overtime aggregate",
            "attempts": "[2-point FGA, 3-point FGA, FTA]",
            "makes": "[2-point FGM, 3-point FGM, FTM]",
            "exposure": "seconds",
        },
        "current": current,
        "revisions": revisions,
        "archives": archives,
    }


# Explicit additive integration hook for A13a/A01.  A13a should invoke
# merge_archive_row (or merge_period_patch for a period-only repair) on the
# incoming observation before writing its current row and superseded revision
# bytes against the existing appearances/appearance_revisions schema.  A01
# reads row["quarter"], row["periodCounts"] and row["periodEvidence"] from
# origin-resolved EvidenceIndex rows; rows without the fields are missing
# coverage, while zero-valued arrays/cells are observed zero production.
PERSISTENCE_HOOK = {
    "version": PERIOD_FEATURE_VERSION,
    "rowFields": ("quarter", "periodCounts", "periodEvidence"),
    "mergeArchiveRow": "periods.merge_archive_row(old_row, incoming_row, replace=False)",
    "mergePeriodPatch": "periods.merge_period_patch(old_row, incoming_row, replace=False)",
    "revisionTables": ("appearances", "appearance_revisions", "appearance_coverage"),
    "writerBoundary": "call merge before packing current/revision body; never rewrite prior bytes",
    "asOfResolver": "replay_origin.EvidenceIndex active appearance resolver",
}
