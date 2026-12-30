"""Part II task 4: boosted play-conditioned minutes distribution head.

Experimental, inactive challenger.  This module owns the regulation-minute
target extraction (from reconciled quarter stints), a quantile gradient
boosted regression head, the historical overtime donor exposure mechanism,
simple role-average / historical-donor / role-state comparators, deterministic
shared-exposure fixture generation, metrics/replay and compact artifact
serialization for Part II tasks 5-7.

The ordinary forecast/API/default-model path never imports this module.
"""
from __future__ import annotations

import copy
import gzip
import hashlib
import json
import math
import sqlite3
import time
from collections import Counter, defaultdict
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from urllib.parse import quote

import numpy as np

from . import ml_features as mf
from . import ml_replay as mr
from . import model as model_module
from . import replay_origin as replay
from . import service
from . import short_game

MODULE_VERSION = "part2-task4-minutes-1"
CANDIDATE_ID = "boosted_minutes_distribution_head"
CANDIDATE_VERSION = "part2-task4-minutes-1"
TARGET_CONTRACT_VERSION = "part2-task4-minutes-target-1"
EXPOSURE_FIXTURE_VERSION = "part2-task4-minutes-exposure-1"
EXPOSURE_RNG_STREAM = "part2-task4-minutes-exposure-1"

DEFAULT_QUANTILES = (0.05, 0.10, 0.25, 0.50, 0.75, 0.90, 0.95)
TUNING_QUANTILES = (0.10, 0.25, 0.50, 0.75, 0.90)
TUNING_CONFIGS = ((15, 40), (15, 80), (31, 40), (31, 80))
TUNING_LEAF_OPTIONS = (15, 31)
TUNING_MIN_LEAF_OPTIONS = (40, 80)

HGB_BASE_SETTINGS = {
    "learning_rate": 0.05,
    "max_iter": 200,
    "max_leaf_nodes": 15,
    "min_samples_leaf": 40,
    "l2_regularization": 1.0,
    "early_stopping": False,
    "random_state": 20261220,
}
HGB_SEED = 20261220

MIN_POSITIVE_MINUTES = 0.001
REGULATION_MAX_MINUTES = 48.0
PERIOD_MAX_MINUTES = 12.0
MAX_WHOLE_GAME_FALLBACK_MINUTES = 60.0
REGULATION_COVERAGE_THRESHOLD = 0.80
MIN_REGULATION_ROWS = 200
RECONCILIATION_TOLERANCE_MINUTES = 0.05
QUARTER_MAX_SECONDS = 720.0

MINUTES_THRESHOLDS = (25.0, 30.0)
DONOR_RECENCY_HALF_LIFE_DAYS = 45.0
OT_SHRINKAGE_PRIOR_GAMES = 20.0
OT_MIN_STRATUM_GAMES = 20

FEATURE_LEVEL = "core_plus"
DEFAULT_FEATURE_COLUMNS = tuple(mf.feature_columns(FEATURE_LEVEL))

# Static fallback used only before an artifact is fitted (explicitly tagged).
UNFITTED_FALLBACK_REGULATION_QUANTILES = (0.5, 2.0, 8.0, 16.0, 24.0, 31.0, 36.0)

MINUTES_ACTIONS = frozenset({
    "minutes-extract-targets", "minutes-tune", "minutes-fit",
    "minutes-replay", "minutes-export-fixtures", "minutes-audit-cases",
})


class StatusOverrideError(ValueError):
    """Raised if a Doubtful/Out override case is sent to played exposure."""


# ---------------------------------------------------------------------------
# Small utilities
def _finite_number(value):
    if value is None or isinstance(value, bool):
        return None
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return number if math.isfinite(number) else None


def _unpack_body(body):
    if isinstance(body, (bytes, bytearray, memoryview)):
        return service.unpack(bytes(body))
    if isinstance(body, str):
        try:
            return service.unpack(body.encode("latin1"))
        except Exception:
            return json.loads(body)
    return body


def _json_safe(value):
    """Recursively convert values into strict-JSON-safe Python objects."""
    if isinstance(value, dict):
        return {str(key): _json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(item) for item in value]
    if isinstance(value, np.ndarray):
        return [_json_safe(item) for item in value.tolist()]
    if isinstance(value, np.generic):
        value = value.item()
    if isinstance(value, float):
        return value if math.isfinite(value) else None
    if isinstance(value, (datetime, date)):
        return value.isoformat()
    return value


def _sha256_file(path):
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _weighted_quantile(values, weights, probs):
    values = np.asarray(values, dtype=float)
    weights = np.asarray(weights, dtype=float)
    mask = np.isfinite(values) & np.isfinite(weights) & (weights > 0)
    values, weights = values[mask], weights[mask]
    probs = np.asarray(probs, dtype=float)
    if not len(values):
        return np.full(len(probs), np.nan)
    order = np.argsort(values, kind="mergesort")
    v = values[order]
    w = weights[order]
    cdf = np.cumsum(w)
    cdf = (cdf - 0.5 * w) / cdf[-1]
    return np.interp(probs, cdf, v)


def _weighted_mean(values, weights):
    values = np.asarray(values, dtype=float)
    weights = np.asarray(weights, dtype=float)
    mask = np.isfinite(values) & np.isfinite(weights) & (weights > 0)
    if not mask.any():
        return None
    return float(np.dot(values[mask], weights[mask]) / weights[mask].sum())


def _week_block(day):
    parsed = date.fromisoformat(str(day)[:10])
    iso = parsed.isocalendar()
    return f"{iso[0]}-W{iso[1]:02d}"


def _parse_context_timestamp(value, *, date_only_position):
    """Parse a timestamp with explicit date-only conservative handling.

    Verified timestamps keep their exact timezone-aware value.  A date-only
    value has no time context: for an event ``knownFrom`` we conservatively
    treat it as the end of that UTC day (so it cannot leak into a noon origin
    on the same date); for a forecast origin we conservatively treat it as the
    start of that UTC day.  Callers receive a ``dateOnly`` provenance flag.
    """
    if value is None or str(value).strip() == "":
        return None, False
    text = str(value).strip()
    date_only = len(text) == 10 and text[4] == "-" and text[7] == "-"
    try:
        if date_only:
            day = date.fromisoformat(text)
            if date_only_position == "knownFrom":
                return datetime(day.year, day.month, day.day, 23, 59, 59, 999999,
                                tzinfo=timezone.utc), True
            return datetime(day.year, day.month, day.day, 0, 0, 0,
                            tzinfo=timezone.utc), True
        parsed = replay.parse_timestamp(text)
        if parsed.tzinfo is None:
            parsed = parsed.replace(tzinfo=timezone.utc)
        return parsed.astimezone(timezone.utc), False
    except Exception:
        return None, False


def is_status_override_case(case):
    coverage = case.get("coverage") or {}
    if isinstance(coverage, dict) and coverage.get("statusOverride"):
        return True
    known = case.get("knownStatus") or {}
    if isinstance(known, dict):
        if known.get("override"):
            return True
        category = str(known.get("category") or "").strip().casefold()
        if category in mf.OVERRIDE_STATUSES:
            return True
    return False


# ---------------------------------------------------------------------------
# Regulation-minute target extraction from reconciled quarter stints
def _fallback_target_record(base, reason, whole_minutes, *, quarter=None,
                            reconciliation_diff=None, extra=None):
    record = {
        "targetSchemaVersion": TARGET_CONTRACT_VERSION,
        "targetType": "whole_game_minutes_fallback",
        "verificationStatus": "fallback_whole_game",
        "fallbackReason": reason,
        "outcomeId": base.get("outcomeId"),
        "gameId": base.get("gameId"),
        "playerId": base.get("playerId"),
        "targetDate": base.get("targetDate"),
        "regulationMinutes": None,
        "overtimeMinutes": None,
        "gameMinutes": whole_minutes,
        "wholeGameMinutes": whole_minutes,
        "quarterSeconds": None,
        "quarterMinutes": None,
        "reconciliationDiff": reconciliation_diff,
        "starter": base.get("starter"),
        "reason": base.get("reason"),
        "knownFrom": base.get("knownFrom"),
        "playedVerified": True,
    }
    if quarter is not None:
        record["rawQuarter"] = quarter
    if extra:
        record.update(extra)
    return record


def extract_regulation_targets(db_path, *, tolerance=RECONCILIATION_TOLERANCE_MINUTES,
                               quarter_max_seconds=QUARTER_MAX_SECONDS):
    """Read appearance bodies read-only and extract verified regulation minutes.

    Returns a dict keyed by outcomeId with one target record per appearance
    row.  The database is always opened in read-only URI mode and never
    modified.  Rows whose reconciled quarter coverage cannot be verified are
    labelled whole-game fallback with a specific reason; a regulation-zero
    quarter row is never silently treated as overtime.
    """
    path = Path(db_path)
    if not path.exists():
        raise FileNotFoundError(path)
    uri = "file:" + quote(str(path.resolve())) + "?mode=ro"
    conn = sqlite3.connect(uri, uri=True)
    try:
        rows = conn.execute(
            "SELECT game, player, date, body, known_from FROM appearances "
            "ORDER BY date, game, player").fetchall()
    finally:
        conn.close()
    records = {}
    for game, player, day, body, known_from in rows:
        payload = _unpack_body(body)
        if not isinstance(payload, dict):
            continue
        day = str(payload.get("date") or day)[:10]
        game = str(payload.get("game") or game)
        player = str(payload.get("player") or player)
        outcome_id = mf.outcome_id(day, game, player)
        status = str(payload.get("status") or "").strip().casefold()
        base = {
            "outcomeId": outcome_id,
            "gameId": game,
            "playerId": player,
            "targetDate": day,
            "status": status,
            "knownFrom": str(known_from or ""),
            "starter": (bool(payload["starter"])
                        if isinstance(payload.get("starter"), bool) else None),
            "reason": payload.get("reason"),
        }
        if status != "played":
            records[outcome_id] = {
                "targetSchemaVersion": TARGET_CONTRACT_VERSION,
                "targetType": "not_played",
                "verificationStatus": "non_played",
                "fallbackReason": None,
                "regulationMinutes": None,
                "overtimeMinutes": None,
                "gameMinutes": None,
                "wholeGameMinutes": None,
                "quarterSeconds": None,
                "quarterMinutes": None,
                "reconciliationDiff": None,
                "starter": base.get("starter"),
                "reason": base.get("reason"),
                "knownFrom": base.get("knownFrom"),
                "playedVerified": False,
                "outcomeId": outcome_id,
                "gameId": game,
                "playerId": player,
                "targetDate": day,
                "status": status,
            }
            continue
        whole = _finite_number(payload.get("min"))
        quarter = payload.get("quarter")
        if not isinstance(quarter, (list, tuple)):
            records[outcome_id] = _fallback_target_record(
                base, "missing_quarter", whole)
            continue
        if len(quarter) != 5:
            records[outcome_id] = _fallback_target_record(
                base, "partial_quarter_coverage", whole,
                extra={"quarterLength": len(quarter)})
            continue
        seconds = []
        invalid_seconds = False
        for cell in quarter:
            value = cell.get("seconds") if isinstance(cell, dict) else None
            number = _finite_number(value)
            if number is None or number < 0:
                invalid_seconds = True
                break
            seconds.append(number)
        if invalid_seconds or len(seconds) != 5:
            records[outcome_id] = _fallback_target_record(
                base, "invalid_quarter_seconds", whole)
            continue
        if any(sec > quarter_max_seconds + 1e-6 for sec in seconds[:4]):
            diff = ((sum(seconds[:4]) + seconds[4]) / 60.0 - whole
                    if whole is not None else None)
            records[outcome_id] = _fallback_target_record(
                base, "regulation_period_exceeds_720s", whole,
                reconciliation_diff=diff,
                extra={"quarterSeconds": [float(x) for x in seconds]})
            continue
        regulation = sum(seconds[:4]) / 60.0
        overtime = seconds[4] / 60.0
        if whole is None or whole <= 0:
            records[outcome_id] = _fallback_target_record(
                base, "invalid_whole_game_minutes", whole,
                quarter=quarter)
            continue
        diff = (regulation + overtime) - whole
        if regulation <= 0:
            records[outcome_id] = _fallback_target_record(
                base, "nonpositive_regulation_minutes", whole,
                reconciliation_diff=diff,
                extra={"quarterSeconds": [float(x) for x in seconds],
                       "quarterOvertimeMinutes": float(overtime)})
            continue
        if abs(diff) > float(tolerance):
            records[outcome_id] = _fallback_target_record(
                base, "reconciliation_failed", whole,
                reconciliation_diff=diff,
                extra={"quarterSeconds": [float(x) for x in seconds]})
            continue
        records[outcome_id] = {
            "targetSchemaVersion": TARGET_CONTRACT_VERSION,
            "targetType": "verified_regulation_minutes",
            "verificationStatus": "verified_regulation",
            "fallbackReason": None,
            "regulationMinutes": float(regulation),
            "overtimeMinutes": float(overtime),
            "gameMinutes": float(whole),
            "wholeGameMinutes": float(whole),
            "quarterSeconds": [float(x) for x in seconds],
            "quarterMinutes": [float(x) / 60.0 for x in seconds],
            "reconciliationDiff": float(diff),
            "starter": base.get("starter"),
            "reason": base.get("reason"),
            "knownFrom": base.get("knownFrom"),
            "playedVerified": True,
            "outcomeId": outcome_id,
            "gameId": game,
            "playerId": player,
            "targetDate": day,
            "status": status,
            "earlyExitUnconfirmed": bool(
                regulation < 12.0 and not payload.get("reason")),
        }
    return records


def summarize_regulation_targets(records, *,
                                 coverage_threshold=REGULATION_COVERAGE_THRESHOLD,
                                 minimum_rows=MIN_REGULATION_ROWS):
    """Compact coverage/summary report for extracted target rows."""
    iterable = records.values() if isinstance(records, dict) else records
    played = [r for r in iterable if r.get("playedVerified")]
    non_played = [r for r in iterable
                  if r.get("verificationStatus") == "non_played"]
    verified = [r for r in played
                if r.get("targetType") == "verified_regulation_minutes"]
    fallback = [r for r in played
                if r.get("targetType") != "verified_regulation_minutes"]
    reasons = Counter(str(r.get("fallbackReason") or "unknown") for r in fallback)
    coverage = (len(verified) / len(played)) if played else 0.0
    if not played:
        target_mode = "whole_game_minutes_fallback"
        fallback_reason = "no_played_appearances"
    elif coverage < float(coverage_threshold):
        target_mode = "whole_game_minutes_fallback"
        fallback_reason = "insufficient_verified_regulation_coverage"
    elif len(verified) < int(minimum_rows):
        target_mode = "whole_game_minutes_fallback"
        fallback_reason = "insufficient_verified_regulation_rows"
    else:
        target_mode = "verified_regulation_minutes"
        fallback_reason = None
    regs = np.asarray([r["regulationMinutes"] for r in verified], dtype=float)
    ots = np.asarray([r["overtimeMinutes"] for r in verified], dtype=float)
    diffs = np.asarray([
        (r.get("reconciliationDiff") if r.get("reconciliationDiff") is not None else 0.0)
        for r in verified], dtype=float)
    whole = np.asarray([r["wholeGameMinutes"] for r in played
                        if r.get("wholeGameMinutes") is not None], dtype=float)
    summary = {
        "targetSchemaVersion": TARGET_CONTRACT_VERSION,
        "totalAppearanceRows": len(played) + len(non_played),
        "nonPlayedAppearances": len(non_played),
        "playedAppearances": len(played),
        "verifiedRegulationRows": len(verified),
        "fallbackRows": len(fallback),
        "verifiedRegulationCoverage": float(coverage),
        "coverageThreshold": float(coverage_threshold),
        "minimumRows": int(minimum_rows),
        "targetMode": target_mode,
        "datasetFallback": bool(target_mode != "verified_regulation_minutes"),
        "datasetFallbackReason": fallback_reason,
        "fallbackReasons": {str(k): int(v) for k, v in sorted(reasons.items())},
        "verifiedRegulationQuantiles": {},
        "overtime": {},
        "reconciliation": {},
        "wholeGame": {},
        "hardCases": {
            "regulationExactly48Rows": int(np.sum(np.isclose(regs, 48.0))),
            "overtimeRows": int(np.sum(ots > 0)),
            "multiOvertimeRowsGt5Min": int(np.sum(ots > 5.0)),
            "earlyExitUnconfirmedRows": int(sum(
                1 for r in verified if r.get("earlyExitUnconfirmed"))),
            "quarterRowsWithRegulationZero": int(reasons.get(
                "nonpositive_regulation_minutes", 0)),
        },
    }
    if len(regs):
        summary["verifiedRegulationQuantiles"] = {
            "min": float(regs.min()), "p05": float(np.quantile(regs, 0.05)),
            "p25": float(np.quantile(regs, 0.25)),
            "median": float(np.median(regs)),
            "p75": float(np.quantile(regs, 0.75)),
            "p95": float(np.quantile(regs, 0.95)), "max": float(regs.max()),
            "mean": float(regs.mean()),
        }
        summary["overtime"] = {
            "rowsWithOvertime": int(np.sum(ots > 0)),
            "rate": float(np.mean(ots > 0)),
            "maxOvertimeMinutes": float(ots.max()),
            "multiOvertimeRowsGt5Min": int(np.sum(ots > 5.0)),
            "positiveQuantiles": ([float(x) for x in np.quantile(
                ots[ots > 0], [0.05, 0.25, 0.50, 0.75, 0.95])]
                if np.any(ots > 0) else []),
        }
        summary["reconciliation"] = {
            "toleranceMinutes": RECONCILIATION_TOLERANCE_MINUTES,
            "minDiff": float(diffs.min()), "maxDiff": float(diffs.max()),
            "nonIdenticalRows": int(np.sum(~np.isclose(diffs, 0.0,
                                                       atol=1e-12))),
            "maxAbsDiff": float(np.max(np.abs(diffs))),
        }
    else:
        summary["overtime"] = {
            "rowsWithOvertime": 0, "rate": 0.0,
            "maxOvertimeMinutes": None, "multiOvertimeRowsGt5Min": 0,
            "positiveQuantiles": [],
        }
    if len(whole):
        summary["wholeGame"] = {
            "min": float(whole.min()), "median": float(np.median(whole)),
            "max": float(whole.max()), "mean": float(whole.mean()),
        }
    return summary


def attach_targets_to_outcomes(outcomes, targets):
    """Return shallow-copied outcomes with ``minutesTarget`` attached.

    Original shared outcome records are never mutated.  Only played outcomes
    with a matching target receive the target sub-record.
    """
    result = {}
    iterable = outcomes.items() if isinstance(outcomes, dict) else [
        (item.get("outcomeId"), item) for item in outcomes]
    for key, outcome in iterable:
        copy_item = dict(outcome)
        outcome_id = str(copy_item.get("outcomeId") or key)
        target = targets.get(outcome_id) if isinstance(targets, dict) else None
        if target is not None and copy_item.get("playedVerified"):
            copy_item["minutesTarget"] = dict(target)
            copy_item["minutesTarget"].pop("rawQuarter", None)
        result[key] = copy_item
    return result


def load_targets_and_augment(db_path, outcomes, *,
                             coverage_threshold=REGULATION_COVERAGE_THRESHOLD,
                             minimum_rows=MIN_REGULATION_ROWS):
    targets = extract_regulation_targets(db_path)
    summary = summarize_regulation_targets(
        targets, coverage_threshold=coverage_threshold,
        minimum_rows=minimum_rows)
    augmented = attach_targets_to_outcomes(outcomes, targets)
    return {"targets": targets, "summary": summary, "outcomes": augmented}


# ---------------------------------------------------------------------------
# Origin-validated documented caps and appearance audit context
CAP_EVIDENCE_CONTRACT_VERSION = "d08-minutes-cap-evidence-1"
CAP_AUTHORITY_AUTHORITATIVE = "authoritative_verified_origin"
CAP_AUTHORITY_DIAGNOSTIC = "diagnostic_caller_supplied"
CAP_AUTHORITY_NOT_APPLIED = "not_applied"
CAP_AUTHORITY_MODES = ("auto", "authoritative", "diagnostic")


def _normalize_cap_authority_mode(value):
    text = str(value or "auto").strip().lower()
    if text not in CAP_AUTHORITY_MODES:
        raise ValueError(
            "cap_authority_mode must be one of: "
            + ", ".join(CAP_AUTHORITY_MODES))
    return text


def _is_date_only_text(value):
    text = str(value or "").strip()
    return len(text) == 10 and text[4] == "-" and text[7] == "-"


def _cap_evidence_quality(record):
    provenance = str(record.get("provenanceStatus")
                     or record.get("provenance") or "")
    try:
        from . import role_events as role_event_store
        mapping = role_event_store.EVIDENCE_QUALITY_BY_PROVENANCE
    except Exception:
        mapping = {
            "verified_publication": "verified_publication",
            "recorded_observation": "recorded_observation",
            "documented_claim_unverified": "documented_claim_unverified",
            "legacy_unverified_claim": "documented_claim_unverified",
            "legacy_unknown_time": "unknown",
            "derived_conservative_bound": "derived_conservative_bound",
            "legacy_unverified_date_only_claim": "date_level_approximation",
        }
    return mapping.get(provenance, "unknown")


def _retained_cap_evidence_eligible(event):
    """Whether a retained cap event is origin-verified C17 evidence.

    Authoritative application requires a retained revision identity, explicit
    verified-publication provenance, an actual observed timestamp, and an exact
    (non-date-only) availability start.  A claimed timestamp or a recorded but
    unverified observation is never promoted to verified context here.
    """
    if not isinstance(event, dict):
        return False
    if event.get("retainedRevision") is not True:
        return False
    if not bool(event.get("verified")):
        return False
    provenance = str(event.get("provenanceStatus")
                     or event.get("provenance") or "")
    quality = str(event.get("evidenceQuality") or "")
    if provenance != "verified_publication" and quality != "verified_publication":
        return False
    if not str(event.get("revisionId") or "").strip():
        return False
    if not str(event.get("bodySha256") or "").strip():
        return False
    if not str(event.get("observedAtRaw") or event.get("observedAt") or "").strip():
        return False
    available_raw = str(event.get("availableFromRaw")
                        or event.get("availableFrom") or "").strip()
    if not available_raw or _is_date_only_text(available_raw):
        return False
    return True


def _cap_identity_record(record):
    identity = {
        "contractVersion": CAP_EVIDENCE_CONTRACT_VERSION,
        "playerId": (str(record.get("playerId"))
                     if record.get("playerId") is not None else None),
        "gameId": (str(record.get("gameId"))
                   if record.get("gameId") is not None else None),
        "capMinutes": (float(record.get("capMinutes"))
                       if _finite_number(record.get("capMinutes")) is not None
                       else None),
        "effectiveDate": record.get("effectiveDate"),
        "endDate": record.get("endDate"),
        "targetDate": record.get("targetDate"),
        "revisionId": record.get("revisionId"),
        "bodySha256": record.get("bodySha256"),
        "availableFrom": record.get("availableFrom"),
        "availableUntil": record.get("availableUntil"),
        "observedAt": (record.get("observedAt")
                       or record.get("observedAtRaw") or None),
        "provenanceStatus": record.get("provenanceStatus"),
        "evidenceQuality": record.get("evidenceQuality"),
        "evidenceOrigin": record.get("evidenceOrigin"),
        "retainedRevision": bool(record.get("retainedRevision")),
        "authoritative": bool(record.get("authoritative")),
        "diagnosticOnly": bool(record.get("diagnosticOnly")),
        "authorityStatus": record.get("authorityStatus"),
    }
    identity = {key: value for key, value in identity.items()
                if value not in (None, "")}
    identity["capIdentitySha256"] = mr.canonical_sha256(_json_safe(identity))
    return identity


def _with_cap_consumed_identity(record):
    record = dict(record)
    identity = _cap_identity_record(record)
    record["capIdentitySha256"] = identity["capIdentitySha256"]
    record["consumedCapIdentity"] = identity
    return record


def _cap_event_to_role_record(event):
    """Build a C17 resolver record from one retained ml_minutes cap event."""
    player = str(event.get("playerId") or event.get("player") or "")
    effective = str(event.get("effectiveDate") or "")[:10]
    event_type = str(event.get("eventType") or "minutes_cap")
    claimed = str(event.get("claimedKnownFromRaw")
                  or event.get("knownFromRaw") or "")
    available = str(event.get("availableFromRaw") or "")
    until = event.get("availableUntilRaw") or None
    observed = str(event.get("observedAtRaw") or "")
    recorded = str(event.get("recordedAtRaw") or "")
    body = {
        "player": player,
        "type": event_type,
        "effectiveDate": effective,
        "knownFrom": claimed,
        "endDate": event.get("endDate") or None,
        "gameId": event.get("gameId"),
        "game": event.get("gameId"),
        "capMinutes": event.get("capMinutes"),
        "minutesCap": event.get("capMinutes"),
        "note": event.get("note"),
        "source": event.get("source"),
    }
    return {
        "player": player,
        "effective_date": effective,
        "event_type": event_type,
        "claimed_known_from": claimed,
        "known_from": available,
        "known_until": until,
        "observed_at": observed,
        "recorded_at": recorded,
        "source": event.get("source"),
        "verified": 1 if event.get("verified") else 0,
        "legacy": 1 if event.get("legacy") else 0,
        "legacy_blank": 1 if event.get("legacyBlank") else 0,
        "provenance": (event.get("provenanceStatus")
                       or ("verified_publication" if event.get("verified")
                           else "legacy_unverified_claim")),
        "availability_basis": event.get("availabilityBasis") or "",
        "body_sha256": event.get("bodySha256"),
        "revision_id": event.get("revisionId"),
        "body": body,
    }


def load_role_event_cap_events(db_path):
    """Load retained documented cap revisions read-only with C17 metadata.

    Real saved databases have an empty legacy ``role_events`` table and/or an
    append-only ``role_event_versions`` store.  Sidecar revisions are loaded
    read-only so corrected caps keep both their earlier and later availability
    intervals.  Full C17 revision validity, availability intervals, effective
    dates, observation times and provenance are preserved; per-case origin
    selection and authority checks are performed by
    :func:`find_applicable_cap`.
    """
    path = Path(db_path)
    events = []
    if not path.exists():
        return events
    uri = "file:" + quote(str(path.resolve())) + "?mode=ro"
    conn = sqlite3.connect(uri, uri=True)
    try:
        role_event_store = None
        try:
            from . import role_events as role_event_store
            records = role_event_store.load_version_rows(conn)
        except Exception:
            records = []
        if not records:
            try:
                rows = conn.execute(
                    "SELECT player, effective_date, event_type, known_from, body "
                    "FROM role_events ORDER BY known_from, player, effective_date"
                ).fetchall()
            except sqlite3.Error:
                rows = []
            records = []
            for player, effective_date, event_type, known_from, body in rows:
                if role_event_store is not None and hasattr(
                        role_event_store, "_legacy_row_fields"):
                    try:
                        record = role_event_store._hydrate_legacy_record(
                            role_event_store._legacy_row_fields(
                                player, effective_date, event_type, known_from,
                                body))
                    except Exception:
                        record = None
                else:
                    record = None
                if record is None:
                    try:
                        payload = _unpack_body(body)
                    except Exception:
                        payload = {}
                    if not isinstance(payload, dict):
                        payload = {}
                    known_text = str(known_from or payload.get("knownFrom") or "").strip()
                    try:
                        known_dt = (_parse_context_timestamp(
                            known_text, date_only_position="knownFrom")[0]
                            if known_text else None)
                    except Exception:
                        known_dt = None
                    if known_text and known_dt is not None and not _is_date_only_text(known_text):
                        provenance = "legacy_unverified_claim"
                        basis = "legacy_claimed_publication_unverified"
                        available = known_dt.isoformat()
                    elif _is_date_only_text(known_text):
                        provenance = "legacy_unverified_date_only_claim"
                        basis = "legacy_date_only_publication_approximation"
                        available = known_dt.isoformat() if known_dt else ""
                    else:
                        provenance = "legacy_unknown_time"
                        basis = "legacy_missing_or_unparseable_time"
                        available = ""
                    record = {
                        "player": str(player),
                        "effective_date": str(effective_date),
                        "event_type": str(event_type),
                        "claimed_known_from": known_text,
                        "known_from": available,
                        "known_until": None,
                        "observed_at": "",
                        "recorded_at": "",
                        "source": payload.get("source") or "documented_role_event",
                        "verified": 0,
                        "legacy": 1,
                        "legacy_blank": 1 if not available else 0,
                        "provenance": provenance,
                        "availability_basis": basis,
                        "revision_id": None,
                        "body_sha256": None,
                        "body": payload,
                    }
                records.append(record)
    finally:
        conn.close()
    for record in records:
        payload = record.get("body") if isinstance(record.get("body"), dict) else {}
        player = record.get("player")
        effective_date = record.get("effective_date")
        event_type = record.get("event_type")
        claimed_known = record.get("claimed_known_from")
        cap = (payload.get("minutesCap") or payload.get("capMinutes")
               or payload.get("minutesLimit"))
        if cap is None and str(payload.get("type") or event_type or "").casefold() in {
                "minutes_cap", "minutes_restriction", "cap", "restriction"}:
            cap = (payload.get("minutes") or payload.get("limit")
                   or payload.get("value"))
        if cap is None:
            continue
        game = payload.get("game") or payload.get("gameId") or payload.get("game_id")
        player_id = payload.get("player") or player
        provenance = str(record.get("provenance")
                         or "legacy_unverified_claim")
        event = {
            "gameId": str(game) if game is not None else None,
            "playerId": str(player_id) if player_id is not None else None,
            "eventType": str(payload.get("type") or event_type or ""),
            "capMinutes": _finite_number(cap),
            "knownFromRaw": str(payload.get("knownFrom") or claimed_known or ""),
            "claimedKnownFromRaw": str(claimed_known or ""),
            "availableFromRaw": str(record.get("known_from") or ""),
            "availableUntilRaw": (str(record.get("known_until"))
                                  if record.get("known_until") else ""),
            "observedAtRaw": str(record.get("observed_at") or ""),
            "recordedAtRaw": str(record.get("recorded_at") or ""),
            "revisionId": record.get("revision_id"),
            "bodySha256": record.get("body_sha256"),
            "provenanceStatus": provenance,
            "evidenceQuality": _cap_evidence_quality(record),
            "availabilityBasis": record.get("availability_basis"),
            "source": record.get("source"),
            "legacy": bool(record.get("legacy")),
            "legacyBlank": bool(record.get("legacy_blank")),
            "verified": bool(record.get("verified")),
            "retainedRevision": True,
            "evidenceOrigin": "retained_role_event_revision",
            "retainedStore": "retained_role_event_store",
            "effectiveDate": str(payload.get("effectiveDate") or effective_date or ""),
            "endDate": str(payload.get("endDate") or payload.get("end_date") or ""),
            "note": payload.get("note"),
        }
        event["authorityEligible"] = bool(
            _retained_cap_evidence_eligible(event))
        events.append(event)
    return events


def summarize_role_event_cap_events(events):
    """Compact read-only provenance summary for retained cap events."""
    items = list(events or ())
    provenance_counts = Counter(
        str(event.get("provenanceStatus") or "unknown")
        for event in items if isinstance(event, dict))
    event_summaries = []
    for event in items:
        if not isinstance(event, dict):
            continue
        event_summaries.append({
            "revisionId": event.get("revisionId"),
            "bodySha256": event.get("bodySha256"),
            "gameId": event.get("gameId"),
            "playerId": event.get("playerId"),
            "eventType": event.get("eventType"),
            "capMinutes": event.get("capMinutes"),
            "effectiveDate": event.get("effectiveDate"),
            "endDate": event.get("endDate"),
            "availableFrom": event.get("availableFromRaw") or None,
            "availableUntil": event.get("availableUntilRaw") or None,
            "observedAt": event.get("observedAtRaw") or None,
            "recordedAt": event.get("recordedAtRaw") or None,
            "provenanceStatus": event.get("provenanceStatus"),
            "evidenceQuality": event.get("evidenceQuality"),
            "verified": bool(event.get("verified")),
            "legacy": bool(event.get("legacy")),
            "availabilityBasis": event.get("availabilityBasis"),
            "retainedRevision": bool(event.get("retainedRevision")),
            "authorityEligible": bool(
                _retained_cap_evidence_eligible(event)),
        })
    return {
        "contractVersion": CAP_EVIDENCE_CONTRACT_VERSION,
        "eventCount": len(items),
        "retainedRevisionCount": sum(
            1 for event in items
            if isinstance(event, dict) and event.get("retainedRevision")),
        "verifiedCount": sum(
            1 for event in items
            if isinstance(event, dict) and event.get("verified")),
        "authoritativeEligibleCount": sum(
            1 for event in items
            if isinstance(event, dict)
            and _retained_cap_evidence_eligible(event)),
        "provenanceCounts": {str(key): int(value)
                             for key, value in sorted(provenance_counts.items())},
        "revisionIds": sorted(
            str(event.get("revisionId")) for event in items
            if isinstance(event, dict) and event.get("revisionId")),
        "events": event_summaries,
    }


def cap_evidence_policy():
    """Machine-readable cap evidence policy recorded in fit/replay provenance."""
    return {
        "contractVersion": CAP_EVIDENCE_CONTRACT_VERSION,
        "authoritativeRequirement": (
            "retained role_event_versions revision selected at the case origin "
            "under the C17 half-open resolver with explicit verified_publication "
            "provenance, verified=true, a non-date-only availability start and "
            "an actual observed timestamp"),
        "unverifiedRetainedPolicy": (
            "not_applied_with_explicit_ignored_reason_and_revision_identity"),
        "callerSuppliedPolicy": (
            "diagnostic_only_clearly_marked_with_distinct_output_status"),
        "originBoundary": (
            "half_open_[availableFrom,availableUntil)_inclusive_start_"
            "exclusive_end_at_exact_UTC_instants"),
        "effectiveDates": (
            "effectiveDate <= targetDate and (endDate absent or "
            "endDate >= targetDate)"),
        "consumedIdentityFields": [
            "revisionId", "bodySha256", "availableFrom", "availableUntil",
            "observedAt", "capMinutes", "effectiveDate", "endDate",
            "provenanceStatus", "evidenceQuality", "authorityStatus",
            "authoritative", "diagnosticOnly", "capIdentitySha256"],
    }


def find_applicable_cap(events, case, *, cap_authority_mode="auto"):
    """Resolve the earliest origin-eligible documented cap for ``case``.

    Retained C17 role-event revisions are selected at the exact case origin
    (half-open ``[availableFrom, availableUntil)``) through the shared role
    event resolver.  Only verified observed retained revisions may be applied
    authoritatively.  Unverified retained claims (legacy/documented claims,
    date-only rows, missing observations) are ignored with explicit reasons and
    never receive a verified-context flag.  Explicit caller-supplied cap events
    remain available for diagnostic scenarios and are marked with a distinct
    diagnostic authority status; ``cap_authority_mode='authoritative'`` rejects
    them.
    """
    mode = _normalize_cap_authority_mode(cap_authority_mode)
    origin_value = case.get("origin") or case.get("knownDateBound")
    origin_dt, origin_date_only = _parse_context_timestamp(
        origin_value, date_only_position="origin")
    target_day = str(case.get("targetDate") or "")[:10]
    case_game = str(case.get("gameId"))
    case_player = str(case.get("playerId"))
    all_events = [event for event in (events or ()) if isinstance(event, dict)]
    retained_events = []
    caller_events = []
    for event in all_events:
        if (event.get("retainedRevision") is True
                or str(event.get("evidenceOrigin") or "")
                == "retained_role_event_revision"):
            retained_events.append(event)
        else:
            caller_events.append(event)
    valid = []
    ignored = Counter()
    ignored_details = []
    unverified_provenance = Counter()

    def _ignore(event, reason):
        ignored[reason] += 1
        if len(ignored_details) < 100:
            detail = {"reason": reason}
            for key in (
                    "revisionId", "bodySha256", "provenanceStatus",
                    "evidenceQuality", "verified", "retainedRevision",
                    "evidenceOrigin", "gameId", "playerId", "eventType",
                    "availableFromRaw", "availableUntilRaw", "observedAtRaw"):
                value = event.get(key)
                if value not in (None, ""):
                    detail[key] = value
            ignored_details.append(_json_safe(detail))

    def _matches_case(event):
        if str(event.get("gameId")) != case_game:
            return False, "wrong_game"
        if str(event.get("playerId")) != case_player:
            return False, "wrong_player"
        return True, None

    def _check_target_dates(event):
        effective = str(event.get("effectiveDate") or "")[:10]
        if effective and target_day and effective > target_day:
            _ignore(event, "effective_after_target")
            return False
        end = str(event.get("endDate") or "")[:10]
        if end and target_day and end < target_day:
            _ignore(event, "cap_expired_before_target")
            return False
        return True

    # 1. Retained C17 revision store events: reuse shared as-of selection.
    if retained_events:
        selected_ids = set()
        selected_keys = set()
        if origin_dt is not None:
            role_event_store = None
            try:
                from . import role_events as role_event_store
            except Exception:
                role_event_store = None
            if role_event_store is not None:
                role_records = [_cap_event_to_role_record(event)
                                for event in retained_events]
                try:
                    resolved = role_event_store.resolve_records(
                        role_records, origin_dt)
                except Exception:
                    resolved = {"events": []}
                for selected_event in resolved.get("events") or []:
                    revision_id = selected_event.get("revisionId")
                    if revision_id:
                        selected_ids.add(str(revision_id))
                    selected_keys.add((
                        str(selected_event.get("player") or ""),
                        str(selected_event.get("effectiveDate") or "")[:10],
                        str(selected_event.get("type") or ""),
                        str(selected_event.get("claimedKnownFrom") or ""),
                        str(selected_event.get("availableFrom") or "")))
        for event in retained_events:
            matched, mismatch = _matches_case(event)
            if not matched:
                _ignore(event, mismatch)
                continue
            cap = _finite_number(event.get("capMinutes"))
            if cap is None or cap <= 0:
                _ignore(event, "invalid_or_nonpositive_cap")
                continue
            available_raw = str(event.get("availableFromRaw") or "").strip()
            start_dt, known_date_only = _parse_context_timestamp(
                available_raw or event.get("knownFromRaw"),
                date_only_position="knownFrom")
            if origin_dt is None or start_dt is None:
                _ignore(event, "missing_or_unparseable_context")
                continue
            until_raw = (event.get("availableUntilRaw")
                         or event.get("knownUntilRaw") or "")
            until_dt = None
            if str(until_raw).strip():
                until_dt, _ = _parse_context_timestamp(
                    str(until_raw), date_only_position="knownFrom")
            key = (
                str(event.get("playerId") or ""),
                str(event.get("effectiveDate") or "")[:10],
                str(event.get("eventType") or ""),
                str(event.get("claimedKnownFromRaw")
                    or event.get("knownFromRaw") or ""),
                available_raw)
            revision_id = str(event.get("revisionId") or "")
            is_selected = bool(
                (revision_id and revision_id in selected_ids)
                or key in selected_keys)
            if not selected_ids and not selected_keys:
                # Defensive fallback if the shared resolver is unavailable:
                # enforce the same half-open origin rule locally.
                if start_dt > origin_dt:
                    _ignore(event, "known_after_origin")
                    continue
                if until_dt is not None and origin_dt >= until_dt:
                    _ignore(event, "superseded_version")
                    continue
                is_selected = True
            if not is_selected:
                if start_dt > origin_dt:
                    _ignore(event, "known_after_origin")
                elif until_dt is not None and origin_dt >= until_dt:
                    _ignore(event, "superseded_version")
                else:
                    _ignore(event, "not_selected_by_role_event_resolver")
                continue
            if not _check_target_dates(event):
                continue
            if not _retained_cap_evidence_eligible(event) or origin_date_only \
                    or known_date_only:
                provenance = str(event.get("provenanceStatus")
                                 or "unknown")
                unverified_provenance[provenance] += 1
                _ignore(event, "unverified_evidence")
                if (provenance == "legacy_unverified_date_only_claim"
                        or known_date_only or _is_date_only_text(available_raw)):
                    _ignore(event, "date_only_evidence_not_authoritative")
                if origin_date_only:
                    _ignore(event, "origin_context_not_exact")
                continue
            effective = str(event.get("effectiveDate") or "")[:10]
            end = str(event.get("endDate") or "")[:10]
            record = {
                "capMinutes": float(cap),
                "source": "role_events_verified_retained_cap",
                "eventType": event.get("eventType"),
                "gameId": event.get("gameId"),
                "playerId": event.get("playerId"),
                "knownFrom": event.get("knownFromRaw"),
                "claimedKnownFrom": (event.get("claimedKnownFromRaw")
                                     or event.get("knownFromRaw")),
                "availableFrom": available_raw,
                "availableUntil": str(until_raw) if str(until_raw).strip() else None,
                "observedAt": event.get("observedAtRaw") or None,
                "recordedAt": event.get("recordedAtRaw") or None,
                "revisionId": event.get("revisionId"),
                "bodySha256": event.get("bodySha256"),
                "provenanceStatus": event.get("provenanceStatus"),
                "evidenceQuality": (event.get("evidenceQuality")
                                    or "verified_publication"),
                "sourceLabel": event.get("source"),
                "availabilityBasis": event.get("availabilityBasis"),
                "legacy": bool(event.get("legacy")),
                "verified": True,
                "retainedRevision": True,
                "evidenceOrigin": "retained_role_event_revision",
                "retainedStore": event.get("retainedStore")
                or "retained_role_event_store",
                "knownFromDateOnly": bool(known_date_only),
                "effectiveDate": effective or None,
                "endDate": end or None,
                "targetDate": target_day or None,
                "origin": str(origin_value),
                "originDateOnly": bool(origin_date_only),
                "originKnownFromVerifiedContext": True,
                "authoritative": True,
                "authoritativeApplied": True,
                "diagnosticOnly": False,
                "authorityStatus": CAP_AUTHORITY_AUTHORITATIVE,
                "assumption": "verified_retained_minutes_cap_origin_verified",
            }
            record = _with_cap_consumed_identity(record)
            valid.append((start_dt, record))

    # 2. Explicit caller-supplied cap events: diagnostic unless rejected by
    # an explicit authoritative mode.
    for event in caller_events:
        matched, mismatch = _matches_case(event)
        if not matched:
            _ignore(event, mismatch)
            continue
        cap = _finite_number(event.get("capMinutes"))
        if cap is None or cap <= 0:
            _ignore(event, "invalid_or_nonpositive_cap")
            continue
        availability_raw = (event.get("availableFromRaw")
                            or event.get("knownFromRaw"))
        known_dt, known_date_only = _parse_context_timestamp(
            availability_raw, date_only_position="knownFrom")
        if origin_dt is None or known_dt is None:
            _ignore(event, "missing_or_unparseable_context")
            continue
        if known_dt > origin_dt:
            _ignore(event, "known_after_origin")
            continue
        until_raw = event.get("availableUntilRaw") or event.get("knownUntilRaw")
        if until_raw:
            until_dt, _ = _parse_context_timestamp(
                until_raw, date_only_position="knownFrom")
            if until_dt is not None and origin_dt >= until_dt:
                _ignore(event, "superseded_version")
                continue
        if not _check_target_dates(event):
            continue
        if mode == "authoritative":
            _ignore(event, "diagnostic_caller_supplied_rejected")
            continue
        effective = str(event.get("effectiveDate") or "")[:10]
        end = str(event.get("endDate") or "")[:10]
        record = {
            "capMinutes": float(cap),
            "source": "caller_supplied_cap_event",
            "eventType": event.get("eventType") or "caller_supplied",
            "gameId": event.get("gameId"),
            "playerId": event.get("playerId"),
            "knownFrom": event.get("knownFromRaw"),
            "claimedKnownFrom": (event.get("claimedKnownFromRaw")
                                 or event.get("knownFromRaw")),
            "availableFrom": (event.get("availableFromRaw")
                              or event.get("knownFromRaw")),
            "availableUntil": event.get("availableUntilRaw") or None,
            "observedAt": event.get("observedAtRaw") or None,
            "recordedAt": event.get("recordedAtRaw") or None,
            "revisionId": event.get("revisionId"),
            "bodySha256": event.get("bodySha256"),
            "provenanceStatus": (event.get("provenanceStatus")
                                 or "caller_supplied"),
            "evidenceQuality": (event.get("evidenceQuality")
                                or "caller_supplied"),
            "sourceLabel": event.get("source"),
            "availabilityBasis": (event.get("availabilityBasis")
                                  or "caller_supplied_cap_event"),
            "legacy": bool(event.get("legacy", False)),
            "verified": bool(event.get("verified", False)),
            "retainedRevision": False,
            "evidenceOrigin": "caller_supplied_cap_event",
            "knownFromDateOnly": bool(known_date_only),
            "effectiveDate": effective or None,
            "endDate": end or None,
            "targetDate": target_day or None,
            "origin": str(origin_value),
            "originDateOnly": bool(origin_date_only),
            "originKnownFromVerifiedContext": False,
            "authoritative": False,
            "authoritativeApplied": False,
            "diagnosticOnly": True,
            "authorityStatus": CAP_AUTHORITY_DIAGNOSTIC,
            "assumption": (
                "caller_supplied_documented_cap_diagnostic_assumption"),
        }
        record = _with_cap_consumed_identity(record)
        valid.append((known_dt, record))

    ignored_json = {str(k): int(v) for k, v in sorted(ignored.items())}
    common = {
        "ignoredEvents": ignored_json,
        "ignoredEvidence": ignored_details,
        "unverifiedProvenanceCounts": {
            str(k): int(v) for k, v in sorted(unverified_provenance.items())},
        "eventsConsidered": len(all_events),
        "retainedEventsConsidered": len(retained_events),
        "callerEventsConsidered": len(caller_events),
        "capAuthorityMode": mode,
    }
    if not valid:
        return {
            "capMinutes": None,
            "applied": False,
            "source": "role_events_documented_minutes_cap",
            "assumption": None,
            "originKnownFromVerifiedContext": False,
            "authoritative": False,
            "authoritativeApplied": False,
            "diagnosticOnly": False,
            "authorityStatus": CAP_AUTHORITY_NOT_APPLIED,
            "capIdentitySha256": None,
            "consumedCapIdentity": None,
            **common,
        }
    valid.sort(key=lambda item: (
        item[0], str(item[1].get("revisionId") or ""),
        str(item[1].get("evidenceOrigin") or "")))
    record = dict(valid[0][1])
    record["applied"] = True
    record.update(common)
    return record


def resolve_cap_for_case(case, *, cap_events=None, known_caps=None,
                         cap_authority_mode="auto"):
    """Resolve a documented cap from retained role events or explicit input.

    Retained verified revisions are authoritative only when C17 origin-valid.
    Explicit caller-supplied caps remain available as clearly marked diagnostic
    adjustments; ``cap_authority_mode='authoritative'`` rejects them.
    """
    mode = _normalize_cap_authority_mode(cap_authority_mode)
    provenance = find_applicable_cap(
        cap_events or (), case, cap_authority_mode=mode)
    if provenance.get("applied"):
        return provenance
    if known_caps:
        game = str(case.get("gameId"))
        player = str(case.get("playerId"))
        value = None
        if isinstance(known_caps, dict):
            value = known_caps.get((game, player))
            if value is None:
                value = known_caps.get(f"{game}:{player}")
        if value is not None:
            cap = _finite_number(value.get("capMinutes") if isinstance(value, dict)
                                 else value)
            if cap is not None and cap > 0:
                if mode == "authoritative":
                    provenance = dict(provenance)
                    provenance["ignoredEvents"] = dict(
                        provenance.get("ignoredEvents") or {})
                    provenance["ignoredEvents"][
                        "caller_cap_rejected_in_authoritative_mode"] = 1
                    provenance["capAuthorityMode"] = mode
                    provenance["originKnownFromVerifiedContext"] = False
                    return provenance
                record = {
                    "capMinutes": float(cap),
                    "source": "caller_supplied_documented_cap",
                    "eventType": "caller_supplied",
                    "gameId": game,
                    "playerId": player,
                    "knownFrom": None,
                    "claimedKnownFrom": None,
                    "availableFrom": None,
                    "availableUntil": None,
                    "observedAt": None,
                    "recordedAt": None,
                    "revisionId": None,
                    "bodySha256": None,
                    "provenanceStatus": "caller_supplied",
                    "evidenceQuality": "caller_supplied",
                    "evidenceOrigin": "caller_supplied_cap_mapping",
                    "retainedRevision": False,
                    "verified": False,
                    "legacy": False,
                    "knownFromDateOnly": False,
                    "effectiveDate": None,
                    "endDate": None,
                    "targetDate": (str(case.get("targetDate") or "")[:10]
                                   or None),
                    "origin": str(case.get("origin")),
                    "originDateOnly": False,
                    "originKnownFromVerifiedContext": False,
                    "authoritative": False,
                    "authoritativeApplied": False,
                    "diagnosticOnly": True,
                    "authorityStatus": CAP_AUTHORITY_DIAGNOSTIC,
                    "assumption": (
                        "caller_supplied_documented_cap_diagnostic_assumption"),
                    "applied": True,
                    "ignoredEvents": {},
                    "ignoredEvidence": [],
                    "unverifiedProvenanceCounts": {},
                    "eventsConsidered": len(cap_events or ()),
                    "retainedEventsConsidered": 0,
                    "callerEventsConsidered": 0,
                    "capAuthorityMode": mode,
                }
                record = _with_cap_consumed_identity(record)
                return record
            provenance = dict(provenance)
            provenance["ignoredEvents"] = dict(provenance.get("ignoredEvents") or {})
            provenance["ignoredEvents"]["caller_cap_invalid_or_nonpositive"] = 1
    return provenance


def extract_appearance_audit_context(db_path):
    """Evaluate post-hoc short-game / starter-change context for reporting.

    This reads final appearance rows only to label audit cohorts (for example
    actual short-game outcomes and starter/bench transitions).  It is never
    used as a prediction feature or artifact input.
    """
    path = Path(db_path)
    if not path.exists():
        return {}
    uri = "file:" + quote(str(path.resolve())) + "?mode=ro"
    conn = sqlite3.connect(uri, uri=True)
    try:
        rows = conn.execute(
            "SELECT game, player, date, body FROM appearances "
            "ORDER BY player, date, game").fetchall()
    finally:
        conn.close()
    by_player = defaultdict(list)
    for game, player, day, body in rows:
        payload = _unpack_body(body)
        if not isinstance(payload, dict):
            continue
        if str(payload.get("status") or "").casefold() != "played":
            continue
        minutes = _finite_number(payload.get("min"))
        if minutes is None or minutes <= 0:
            continue
        record = {
            "game": str(payload.get("game") or game),
            "player": str(payload.get("player") or player),
            "date": str(payload.get("date") or day)[:10],
            "team": str(payload.get("team") or ""),
            "min": float(minutes),
            "starter": (bool(payload["starter"])
                        if isinstance(payload.get("starter"), bool) else None),
            "quarter": payload.get("quarter"),
        }
        by_player[record["player"]].append(record)
    context = {}
    for player, rows_for_player in by_player.items():
        rows_for_player.sort(key=lambda row: (row["date"], row["game"]))
        prior_same_team = defaultdict(list)
        previous = None
        for row in rows_for_player:
            team = row["team"]
            prior = [item for item in prior_same_team[team]
                     if item["date"] < row["date"]]
            screened = short_game.screen_appearance(row, prior)
            quarter = row.get("quarter")
            ot_minutes = 0.0
            if isinstance(quarter, list) and len(quarter) == 5:
                cell = quarter[4]
                seconds = _finite_number(cell.get("seconds")
                                         if isinstance(cell, dict) else None)
                if seconds is not None:
                    ot_minutes = seconds / 60.0
            prior_short = sum(1 for item in prior if item.get("short"))
            starter = row.get("starter")
            previous_starter = previous.get("starter") if previous else None
            role_changed = (isinstance(starter, bool)
                            and isinstance(previous_starter, bool)
                            and starter != previous_starter)
            outcome_id = mf.outcome_id(row["date"], row["game"], player)
            context[outcome_id] = {
                "starter": starter,
                "previousStarter": previous_starter,
                "roleChangedVsPriorAppearance": bool(role_changed),
                "shortGame": bool(screened.get("short")),
                "shortGameEligible": bool(screened.get("eligible")),
                "shortGameReason": screened.get("reason"),
                "priorSameTeamAppearances": int(len(prior)),
                "priorMedianMinutes": screened.get("medianMinutes"),
                "shortThresholdMinutes": screened.get("thresholdMinutes"),
                "priorShortGameCount": int(prior_short),
                "hadPriorShortGame": bool(prior_short > 0),
                "multiOvertime": bool(ot_minutes > 5.0),
                "overtimeMinutes": float(ot_minutes),
            }
            row["short"] = bool(screened.get("short"))
            prior_same_team[team].append(row)
            previous = row
    return context


# ---------------------------------------------------------------------------
# Quantile head fitting, traversal, serialization
def _import_hgb():
    from sklearn.ensemble import HistGradientBoostingRegressor
    return HistGradientBoostingRegressor


def _normalize_hgb_settings(**overrides):
    settings = dict(HGB_BASE_SETTINGS)
    for key, value in overrides.items():
        if key in settings and value is not None:
            settings[key] = value
    return settings


def fit_quantile_estimators(X, y, sample_weight, *, quantiles=DEFAULT_QUANTILES,
                            **hgb_overrides):
    """Fit one HistGradientBoostingRegressor per quantile with shared settings."""
    X = np.asarray(X, dtype=np.float32)
    y = np.asarray(y, dtype=float)
    weights = np.asarray(sample_weight, dtype=float)
    if X.ndim != 2 or y.ndim != 1 or len(X) != len(y) or len(y) == 0:
        raise ValueError("invalid training matrix/target for quantile fit")
    if not np.all(np.isfinite(y)):
        raise ValueError("training targets must be finite")
    if not np.all(np.isfinite(weights)) or np.any(weights < 0):
        raise ValueError("sample weights must be finite and nonnegative")
    if weights.sum() <= 0:
        raise ValueError("sample weights must have positive sum")
    quantiles = tuple(float(q) for q in quantiles)
    if any(not 0.0 < q < 1.0 for q in quantiles):
        raise ValueError("quantiles must lie strictly between 0 and 1")
    settings = _normalize_hgb_settings(**hgb_overrides)
    HGB = _import_hgb()
    estimators = []
    for q in quantiles:
        model = HGB(
            loss="quantile", quantile=q,
            learning_rate=float(settings["learning_rate"]),
            max_iter=int(settings["max_iter"]),
            max_leaf_nodes=int(settings["max_leaf_nodes"]),
            min_samples_leaf=int(settings["min_samples_leaf"]),
            l2_regularization=float(settings["l2_regularization"]),
            early_stopping=bool(settings["early_stopping"]),
            random_state=int(settings["random_state"]),
        )
        model.fit(X, y, sample_weight=weights)
        estimators.append(model)
    return {
        "quantiles": quantiles,
        "estimators": estimators,
        "settings": settings,
        "nRows": int(len(y)),
        "weightSum": float(weights.sum()),
    }


def serialize_quantile_head(head):
    """Serialize estimators into compact metadata + flattened node arrays.

    Accepts either the dict returned by :func:`fit_quantile_estimators` or an
    in-memory :class:`QuantileHead` wrapper.
    """
    if isinstance(head, QuantileHead):
        quantiles = tuple(head.quantiles)
        settings = dict(head.settings)
        estimators = list(head.estimators or [])
        if not estimators:
            if head.arrays is None:
                raise ValueError("QuantileHead has no estimators or arrays")
            payload = {
                "format": "flattened_hist_gbdt_nodes_v1",
                "quantiles": [float(q) for q in quantiles],
                "defaultQuantiles": [float(q) for q in DEFAULT_QUANTILES],
                "settings": settings,
                "heads": [dict(spec) for spec in head.head_specs],
                "arrayFields": ["feature", "threshold", "left", "right", "value",
                                "missingLeft", "isLeaf", "treeOffsets"],
                "dtypeNotes": {
                    "feature": "int32 feature column index (0..nFeatures-1)",
                    "threshold": "float64 numeric split threshold (<= left)",
                    "left": "int32 local child node index",
                    "right": "int32 local child node index",
                    "value": "float64 leaf contribution",
                    "missingLeft": "uint8 NaN routing flag (1=left)",
                    "isLeaf": "uint8 leaf flag",
                    "treeOffsets": "int32 local node offsets per tree (length nTrees+1)",
                    "traversal": ("at internal node route NaN by missingLeft else "
                                  "value <= threshold to left; sum leaf values plus baseline"),
                },
            }
            arrays = {}
            for spec in head.head_specs:
                prefix = spec["arrayPrefix"]
                for field in ("feature", "threshold", "left", "right", "value",
                              "missingLeft", "isLeaf", "treeOffsets"):
                    arrays[f"{prefix}_{field}"] = np.asarray(
                        head.arrays[f"{prefix}_{field}"])
            return payload, arrays
        head = {
            "quantiles": quantiles,
            "settings": settings,
            "estimators": estimators,
        }
    payload = {
        "format": "flattened_hist_gbdt_nodes_v1",
        "quantiles": [float(q) for q in head["quantiles"]],
        "defaultQuantiles": [float(q) for q in DEFAULT_QUANTILES],
        "settings": dict(head["settings"]),
        "heads": [],
        "arrayFields": ["feature", "threshold", "left", "right", "value",
                        "missingLeft", "isLeaf", "treeOffsets"],
        "dtypeNotes": {
            "feature": "int32 feature column index (0..nFeatures-1)",
            "threshold": "float64 numeric split threshold (<= left)",
            "left": "int32 local child node index",
            "right": "int32 local child node index",
            "value": "float64 leaf contribution",
            "missingLeft": "uint8 NaN routing flag (1=left)",
            "isLeaf": "uint8 leaf flag",
            "treeOffsets": "int32 local node offsets per tree (length nTrees+1)",
            "traversal": ("at internal node route NaN by missingLeft else "
                          "value <= threshold to left; sum leaf values plus baseline"),
        },
    }
    arrays = {}
    for index, (q, estimator) in enumerate(zip(head["quantiles"],
                                               head["estimators"])):
        predictors = getattr(estimator, "_predictors", None)
        if not predictors:
            raise ValueError("fitted HGB estimator has no predictors")
        feature, threshold, left, right, value, missing, leaf = (
            [], [], [], [], [], [], [])
        offsets = [0]
        for iteration in predictors:
            predictor = iteration[0]
            nodes = predictor.nodes
            feature.extend(int(x) for x in nodes["feature_idx"])
            threshold.extend(float(x) for x in nodes["num_threshold"])
            left.extend(int(x) for x in nodes["left"])
            right.extend(int(x) for x in nodes["right"])
            value.extend(float(x) for x in nodes["value"])
            missing.extend(int(bool(x)) for x in nodes["missing_go_to_left"])
            leaf.extend(int(bool(x)) for x in nodes["is_leaf"])
            offsets.append(len(feature))
        baseline = float(np.asarray(estimator._baseline_prediction).ravel()[0])
        prefix = f"q{index}"
        arrays[f"{prefix}_feature"] = np.asarray(feature, dtype=np.int32)
        arrays[f"{prefix}_threshold"] = np.asarray(threshold, dtype=np.float64)
        arrays[f"{prefix}_left"] = np.asarray(left, dtype=np.int32)
        arrays[f"{prefix}_right"] = np.asarray(right, dtype=np.int32)
        arrays[f"{prefix}_value"] = np.asarray(value, dtype=np.float64)
        arrays[f"{prefix}_missingLeft"] = np.asarray(missing, dtype=np.uint8)
        arrays[f"{prefix}_isLeaf"] = np.asarray(leaf, dtype=np.uint8)
        arrays[f"{prefix}_treeOffsets"] = np.asarray(offsets, dtype=np.int32)
        payload["heads"].append({
            "quantile": float(q),
            "arrayPrefix": prefix,
            "baseline": baseline,
            "nodeCount": int(len(feature)),
            "treeCount": int(len(offsets) - 1),
        })
    return payload, arrays


class QuantileHead:
    """Quantile HGB wrapper supporting in-memory estimators and node arrays."""

    def __init__(self, *, quantiles, feature_columns, settings,
                 estimators=None, summary=None, arrays=None, head_specs=None):
        self.quantiles = tuple(float(q) for q in quantiles)
        self.feature_columns = tuple(feature_columns)
        self.settings = dict(settings)
        self.estimators = estimators
        self.summary = summary or {}
        self.arrays = arrays
        self.head_specs = head_specs or []
        self._single_cache = None

    @classmethod
    def from_fitted(cls, fitted, *, feature_columns):
        return cls(
            quantiles=fitted["quantiles"],
            feature_columns=feature_columns,
            settings=fitted["settings"],
            estimators=fitted["estimators"],
            summary={"nRows": fitted.get("nRows"),
                     "weightSum": fitted.get("weightSum")},
        )

    @classmethod
    def from_serialized(cls, payload, arrays, *, feature_columns):
        specs = payload.get("heads") or []
        quantiles = [float(spec["quantile"]) for spec in specs]
        if not quantiles:
            raise ValueError("serialized quantile head has no heads")
        for spec in specs:
            prefix = spec["arrayPrefix"]
            for field in ("feature", "threshold", "left", "right", "value",
                          "missingLeft", "isLeaf", "treeOffsets"):
                if f"{prefix}_{field}" not in arrays:
                    raise ValueError(f"serialized head missing array {prefix}_{field}")
        return cls(
            quantiles=quantiles,
            feature_columns=feature_columns,
            settings=dict(payload.get("settings") or {}),
            estimators=None,
            summary={},
            arrays={key: np.asarray(value) for key, value in arrays.items()},
            head_specs=specs,
        )

    def _ensure_single_cache(self):
        if self._single_cache is not None:
            return
        cache = []
        for spec in self.head_specs:
            prefix = spec["arrayPrefix"]
            cache.append({
                "quantile": float(spec["quantile"]),
                "baseline": float(spec["baseline"]),
                "feature": self.arrays[f"{prefix}_feature"].tolist(),
                "threshold": self.arrays[f"{prefix}_threshold"].tolist(),
                "left": self.arrays[f"{prefix}_left"].tolist(),
                "right": self.arrays[f"{prefix}_right"].tolist(),
                "value": self.arrays[f"{prefix}_value"].tolist(),
                "missingLeft": self.arrays[f"{prefix}_missingLeft"].tolist(),
                "isLeaf": self.arrays[f"{prefix}_isLeaf"].tolist(),
                "treeOffsets": self.arrays[f"{prefix}_treeOffsets"].tolist(),
            })
        self._single_cache = cache

    def predict_raw_single(self, row):
        if self.estimators is not None:
            X = np.asarray(row, dtype=np.float32).reshape(1, -1)
            return np.asarray([float(est.predict(X)[0]) for est in self.estimators],
                              dtype=float)
        self._ensure_single_cache()
        result = []
        for spec, cache in zip(self.head_specs, self._single_cache):
            total = cache["baseline"]
            feature = cache["feature"]
            threshold = cache["threshold"]
            left = cache["left"]
            right = cache["right"]
            value = cache["value"]
            missing = cache["missingLeft"]
            leaf = cache["isLeaf"]
            offsets = cache["treeOffsets"]
            for tree in range(len(offsets) - 1):
                base = offsets[tree]
                node = 0
                while not leaf[base + node]:
                    feature_index = feature[base + node]
                    cell = row[feature_index]
                    if cell != cell:  # NaN
                        go_left = bool(missing[base + node])
                    else:
                        go_left = cell <= threshold[base + node]
                    node = left[base + node] if go_left else right[base + node]
                total += value[base + node]
            result.append(total)
        return np.asarray(result, dtype=float)

    def _predict_serialized_batch(self, X):
        n = X.shape[0]
        out = np.empty((n, len(self.head_specs)), dtype=float)
        for q_index, spec in enumerate(self.head_specs):
            prefix = spec["arrayPrefix"]
            feature = self.arrays[f"{prefix}_feature"]
            threshold = self.arrays[f"{prefix}_threshold"]
            left = self.arrays[f"{prefix}_left"]
            right = self.arrays[f"{prefix}_right"]
            value = self.arrays[f"{prefix}_value"]
            missing = self.arrays[f"{prefix}_missingLeft"].astype(bool)
            leaf = self.arrays[f"{prefix}_isLeaf"].astype(bool)
            offsets = self.arrays[f"{prefix}_treeOffsets"]
            total = np.full(n, float(spec["baseline"]), dtype=float)
            for tree in range(len(offsets) - 1):
                base = int(offsets[tree])
                end = int(offsets[tree + 1])
                active = np.arange(n, dtype=np.int64)
                nodes = np.zeros(n, dtype=np.int64)
                while active.size:
                    local = nodes[active]
                    is_leaf = leaf[base + local]
                    leaf_rows = active[is_leaf]
                    if leaf_rows.size:
                        total[leaf_rows] += value[base + nodes[leaf_rows]]
                    keep = active[~is_leaf]
                    if not keep.size:
                        break
                    local_keep = nodes[keep]
                    f = feature[base + local_keep]
                    cells = X[keep, f]
                    thr = threshold[base + local_keep]
                    miss = missing[base + local_keep]
                    with np.errstate(invalid="ignore"):
                        go_left = np.where(np.isnan(cells), miss, cells <= thr)
                    child = np.where(go_left, left[base + local_keep],
                                     right[base + local_keep])
                    nodes[keep] = child
                    active = keep
            out[:, q_index] = total
        return out

    def predict_raw(self, X):
        X = np.asarray(X, dtype=np.float32)
        if X.ndim == 1:
            X = X.reshape(1, -1)
        if X.shape[1] != len(self.feature_columns):
            raise ValueError(
                f"feature matrix width {X.shape[1]} != {len(self.feature_columns)}")
        if self.estimators is not None:
            return np.column_stack([est.predict(X) for est in self.estimators])
        if X.shape[0] == 1:
            return self.predict_raw_single(X[0]).reshape(1, -1)
        return self._predict_serialized_batch(X)


def quantile_crossing_count(raw_quantiles):
    values = np.asarray(raw_quantiles, dtype=float)
    if values.ndim == 1:
        values = values.reshape(1, -1)
    crossings = (values[:, 1:] < values[:, :-1]).sum(axis=1)
    return crossings.astype(int)


def monotone_rearrange(raw_quantiles):
    """Crossing-safe monotone rearrangement (ascending sort per row)."""
    values = np.asarray(raw_quantiles, dtype=float)
    if values.ndim == 1:
        return np.sort(values)
    return np.sort(values, axis=1)


def clamp_quantiles(values, *, upper):
    arr = np.asarray(values, dtype=float)
    return np.clip(arr, MIN_POSITIVE_MINUTES, float(upper))


def interpolate_inverse_cdf(sorted_quantiles, probabilities, uniforms):
    """Linear inverse-CDF interpolation with flat tails outside the grid."""
    q = np.asarray(sorted_quantiles, dtype=float)
    probs = np.asarray(probabilities, dtype=float)
    if q.ndim == 1:
        return np.interp(np.asarray(uniforms, dtype=float), probs, q)
    q = np.asarray(q, dtype=float)
    u = np.asarray(uniforms, dtype=float)
    out = np.empty((q.shape[0], len(u)), dtype=float)
    for i in range(q.shape[0]):
        out[i] = np.interp(u[i] if u.ndim == 2 else u, probs, q[i])
    return out


EQUAL_QUARTER_SHAPE = (0.25, 0.25, 0.25, 0.25)


def _normalize_quarter_shape(shape):
    """Return ``(normalized, fallback_source, fallback_reason, zero_positions)``.

    Missing, malformed, non-finite, negative or all-zero quarter shapes are
    normalized to an explicit equal-quarter fallback.  A valid shape may still
    contain multiple zero weights; those periods are retained as zero-share
    periods and the capped water-fill redistributes any surplus capacity.
    """
    fallback = list(EQUAL_QUARTER_SHAPE)
    if shape is None:
        return (fallback, "equal_quarter_shape_default_missing_shape",
                "shape_absent", [])
    if isinstance(shape, dict):
        keys = ("q1Minutes", "q2Minutes", "q3Minutes", "q4Minutes")
        if not all(key in shape for key in keys):
            return (fallback, "equal_quarter_shape_default_invalid_shape",
                    "shape_mapping_missing_quarter_keys", [])
        raw = [shape.get(key) for key in keys]
    else:
        if isinstance(shape, (str, bytes)):
            return (fallback, "equal_quarter_shape_default_invalid_shape",
                    "shape_not_numeric", [])
        try:
            raw = list(np.asarray(shape, dtype=object).ravel())
        except (TypeError, ValueError):
            return (fallback, "equal_quarter_shape_default_invalid_shape",
                    "shape_not_numeric", [])
    if len(raw) != 4:
        return (fallback, "equal_quarter_shape_default_invalid_shape",
                f"expected_four_weights_got_{len(raw)}", [])
    cleaned = []
    for value in raw:
        number = _finite_number(value)
        if number is None or number < 0:
            return (fallback, "equal_quarter_shape_default_invalid_shape",
                    "nonfinite_or_negative_weight", [])
        cleaned.append(float(number))
    total = float(sum(cleaned))
    if total <= 0.0:
        return (fallback, "equal_quarter_shape_default_zero_weights",
                "zero_sum_weights", [])
    normalized = [value / total for value in cleaned]
    zero_positions = [index for index, value in enumerate(cleaned)
                      if value == 0.0]
    return normalized, None, None, zero_positions


def rescale_regulation_quarters_batch(regulation, shape, *,
                                      period_max=PERIOD_MAX_MINUTES):
    """Rescale a quarter shape into sampled regulation minutes per draw.

    Implements a capped proportional water-fill so every regulation period
    stays within ``[0, period_max]`` (12 minutes) and the four periods sum to
    the sampled regulation minutes exactly.  Shape is a four-period relative
    weight vector; degenerate, malformed or zero-sum shapes fall back to equal
    weights.  Regulation above the total period capacity is rejected rather
    than silently truncated.
    """
    period_max = float(period_max)
    if not math.isfinite(period_max) or period_max <= 0:
        raise ValueError("period_max must be a positive finite number")
    reg = np.atleast_1d(np.asarray(regulation, dtype=float))
    if not np.all(np.isfinite(reg)) or np.any(reg < 0):
        raise ValueError("regulation minutes must be finite and nonnegative")
    capacity = 4.0 * period_max
    if np.any(reg > capacity + 1e-9):
        raise ValueError(
            f"regulation minutes must not exceed period capacity ({capacity:g})")
    weights, _source, _reason, _zero = _normalize_quarter_shape(shape)
    weights = np.asarray(weights, dtype=float)
    x = reg[:, None] * weights[None, :]
    capped = np.zeros((len(reg), 4), dtype=bool)
    for _ in range(4):
        over = (x > period_max + 1e-12) & ~capped
        if not over.any():
            break
        capped |= over
        x = np.where(capped, period_max, x)
        remaining = reg - x.sum(axis=1)
        free = ~capped
        w_free = np.where(free, weights[None, :], 0.0)
        w_sum = w_free.sum(axis=1)
        uniform = free.sum(axis=1)
        new_free = np.where(
            w_sum[:, None] > 0,
            remaining[:, None] * w_free / np.maximum(w_sum[:, None], 1e-15),
            remaining[:, None] / np.maximum(uniform[:, None], 1),
        )
        # Redistribute only the remaining capacity on top of the uncapped
        # proportional allocation already present in free periods.
        x = np.where(free, x + new_free, x)
    x = np.clip(x, 0.0, period_max)
    residual = reg - x.sum(axis=1)
    room = np.maximum(period_max - x, 0.0)
    room_sum = room.sum(axis=1)
    add = np.where(room_sum[:, None] > 1e-12,
                   residual[:, None] * room / np.maximum(room_sum[:, None], 1e-15),
                   0.0)
    x = np.clip(x + add, 0.0, period_max)
    # Deterministically reconcile any floating-point remainder within the
    # feasible [0, period_max] box; for valid regulation <= capacity total
    # room/value is sufficient and the row sum matches the requested total.
    for i in np.flatnonzero(np.abs(reg - x.sum(axis=1)) > 1e-12):
        delta = float(reg[i] - x[i].sum())
        if delta > 0.0:
            order = sorted(range(4),
                           key=lambda j: (-(period_max - x[i, j]), -x[i, j], -j))
            for j in order:
                if delta <= 1e-14:
                    break
                room_left = max(period_max - x[i, j], 0.0)
                step = min(delta, room_left)
                x[i, j] += step
                delta -= step
        elif delta < 0.0:
            need = -delta
            order = sorted(range(4), key=lambda j: (-x[i, j], j))
            for j in order:
                if need <= 1e-14:
                    break
                step = min(need, x[i, j])
                x[i, j] -= step
                need -= step
    x = np.clip(x, 0.0, period_max)
    # Final ulp-level reconciliation preferring the largest available room.
    diff = reg - x.sum(axis=1)
    for i in np.flatnonzero(np.abs(diff) > 1e-13):
        delta = float(diff[i])
        if delta > 0.0:
            order = sorted(range(4),
                           key=lambda j: (-(period_max - x[i, j]), -x[i, j], -j))
            for j in order:
                if delta <= 1e-15:
                    break
                room_left = max(period_max - x[i, j], 0.0)
                step = min(delta, room_left)
                x[i, j] += step
                delta -= step
        else:
            need = -delta
            order = sorted(range(4), key=lambda j: (-x[i, j], j))
            for j in order:
                if need <= 1e-15:
                    break
                step = min(need, x[i, j])
                x[i, j] -= step
                need -= step
    return np.clip(x, 0.0, period_max)


def validate_minutes_exposure(exposure, *, expected_draw_count=None,
                              expected_identity=None, tolerance=1e-6,
                              require_period_profiles=False):
    """Validate shared exposure plus physical regulation/overtime invariants.

    In addition to the shared ``shared-exposure-1`` contract this enforces the
    physically possible basketball exposure bounds:

    * ``0 < regulationMinutes <= 48`` for every played draw;
    * ``overtimeMinutes >= 0`` and exact total identity;
    * for totals above 48, ``overtimeMinutes >= total - 48``;
    * when present, period profiles have four regulation quarters each within
      ``[0, 12]`` and an overtime column aligned with ``overtimeMinutes``.

    Any optional/malformed period-profile shape is normalized upstream before
    profiles are constructed, so a valid exposure is never rejected solely for
    an unavailable shape.
    """
    if isinstance(exposure, dict) and "exposure" in exposure and \
            "contractVersion" not in exposure:
        exposure = exposure["exposure"]
    report = mr.validate_exposure_fixture(
        exposure, expected_identity=expected_identity,
        expected_draw_count=expected_draw_count, tolerance=tolerance)
    reg = np.asarray(exposure["regulationMinutes"], dtype=float)
    overtime = np.asarray(exposure["overtimeMinutes"], dtype=float)
    game = np.asarray(exposure["gameMinutes"], dtype=float)
    if np.any(reg > REGULATION_MAX_MINUTES + tolerance):
        raise ValueError("regulationMinutes exceed the 48-minute regulation limit")
    if np.any(reg <= 0.0):
        raise ValueError("regulationMinutes must be positive")
    required_ot = np.maximum(game - REGULATION_MAX_MINUTES, 0.0)
    if np.any(overtime + tolerance < required_ot):
        raise ValueError(
            "overtimeMinutes must be at least total - 48 when total minutes exceed 48")
    profiles = exposure.get("periodProfiles")
    if profiles is not None:
        if not isinstance(profiles, (list, tuple, np.ndarray)) \
                or len(profiles) != len(reg):
            raise ValueError("periodProfiles must be aligned with draw length")
        for index, profile in enumerate(profiles):
            if isinstance(profile, dict):
                keys = ("q1Minutes", "q2Minutes", "q3Minutes", "q4Minutes",
                        "overtimeMinutes")
                if not all(key in profile for key in keys):
                    raise ValueError(
                        "period profile mapping missing required period keys")
                values = [profile.get(key) for key in keys]
            elif isinstance(profile, (list, tuple, np.ndarray)):
                values = list(profile)
            else:
                raise ValueError("period profile must be a sequence or mapping")
            if len(values) != 5 or any(value is None for value in values):
                raise ValueError("period profile must contain five period values")
            try:
                arr = np.asarray(values, dtype=float)
            except (TypeError, ValueError) as exc:
                raise ValueError(
                    "period profile values must be numeric") from exc
            if arr.shape != (5,) or not np.all(np.isfinite(arr)) \
                    or np.any(arr < -tolerance):
                raise ValueError("period profile values must be finite and nonnegative")
            if np.any(arr[:4] > PERIOD_MAX_MINUTES + tolerance):
                raise ValueError(
                    "regulation quarter minutes exceed the 12-minute period limit")
            if abs(float(arr[:4].sum()) - float(reg[index])) > tolerance:
                raise ValueError(
                    "regulation quarter minutes must sum to regulationMinutes")
            if abs(float(arr[4]) - float(overtime[index])) > tolerance:
                raise ValueError(
                    "period profile overtime column must match overtimeMinutes")
    elif require_period_profiles:
        raise ValueError("period profiles are required for this exposure")
    report = dict(report)
    report.update({
        "physicalBoundsValid": True,
        "regulationMaxMinutesObserved": float(reg.max()),
        "overtimeMaxMinutesObserved": float(overtime.max()),
        "maxTotalMinutesObserved": float(game.max()),
        "allTotalsAbove48HaveCompatibleOvertime": bool(
            np.all(overtime + tolerance >= required_ot)),
        "periodProfilesWithinBounds": bool(profiles is not None),
        "regulationQuarterSumAligned": bool(profiles is not None),
    })
    return report


def _role_category(case):
    strata = case.get("strata") or {}
    bucket = str(strata.get("roleBucket") or "").lower()
    if bucket == "starter":
        return "starter"
    if bucket == "bench":
        return "bench"
    return "other"


def _minutes_band_from_lookup(lookup):
    for column in ("ew_minutes_mean", "hist_minutes_mean_l8",
                   "hmm_expected_minutes", "current_team_minutes_mean"):
        value = _finite_number(lookup.get(column))
        if value is not None:
            if value < 16.0:
                return "low_lt16"
            if value < 28.0:
                return "mid_16_28"
            return "high_ge28"
    return "unknown"


def _case_feature_row(case, feature_columns):
    features = case.get("features")
    if not isinstance(features, (list, tuple, np.ndarray)):
        raise ValueError("case record has no aligned feature vector")
    row = np.empty(len(feature_columns), dtype=np.float32)
    for i, column in enumerate(feature_columns):
        index = mf.FEATURE_INDEX.get(column)
        if index is None:
            raise ValueError(f"unknown feature column: {column}")
        value = features[index] if index < len(features) else None
        number = _finite_number(value)
        row[i] = np.nan if number is None else number
    return row


def _case_feature_lookup(case):
    features = case.get("features")
    if not isinstance(features, (list, tuple, np.ndarray)):
        return {}
    return {column: features[mf.FEATURE_INDEX[column]]
            for column in mf.FEATURE_COLUMNS
            if mf.FEATURE_INDEX[column] < len(features)}


def _build_case_feature_matrix(cases, feature_columns):
    if not cases:
        return np.zeros((0, len(feature_columns)), dtype=np.float32)
    indices = [mf.FEATURE_INDEX[column] for column in feature_columns]
    rows = []
    for case in cases:
        features = case["features"]
        if len(features) < len(mf.FEATURE_COLUMNS):
            raise ValueError("case feature vector shorter than shared schema")
        rows.append(features)
    matrix = np.asarray(rows, dtype=np.float32)
    return np.ascontiguousarray(matrix[:, indices], dtype=np.float32)


# ---------------------------------------------------------------------------
# Small feature / stratum helpers
ROLE_AVERAGE_FEATURES = (
    "hist_minutes_mean_l3", "hist_minutes_mean_l8", "hist_minutes_mean_l20",
    "hist_minutes_std_l8", "ew_minutes_mean", "hist_starts_rate_l8",
    "recent_starts_rate_l8", "hmm_expected_minutes", "hmm_predictive_p50",
    "current_team_minutes_mean", "prior_team_minutes_mean",
    "history_played_count", "history_sparse_lt8", "team_changed_recent",
    "prior_team_share_of_history", "rest_days_gap", "back_to_back",
    "quarter_q4_minutes_mean", "quarter_q4_minutes_share_mean",
    "quarter_ot_game_rate",
)

_BAND_COLUMNS = ("ew_minutes_mean", "hist_minutes_mean_l8",
                 "hmm_expected_minutes", "current_team_minutes_mean")
_BAND_INDICES = tuple(mf.FEATURE_INDEX[column] for column in _BAND_COLUMNS
                      if column in mf.FEATURE_INDEX)
_ROLE_EVENT_INDICES = tuple(
    mf.FEATURE_INDEX[column] for column in mf.FEATURE_COLUMNS
    if column.startswith("role_event_"))
_HISTORY_BUCKETS_EARLY = frozenset({"zero", "sparse_1_4", "sparse_5_19",
                                    "zero_history", "early_1_4", "early_5_19"})


def _role_key_from_bucket(value):
    text = str(value or "").strip().casefold()
    if not text:
        return "other"
    if "starter" in text:
        return "starter"
    if "bench" in text:
        return "bench"
    return text


def _minutes_band_from_vector(values):
    for value in values:
        number = _finite_number(value)
        if number is None:
            continue
        if number < 16.0:
            return "low_lt16"
        if number < 28.0:
            return "mid_16_28"
        return "high_ge28"
    return "unknown"


def _case_minutes_band(case):
    features = case.get("features")
    if not isinstance(features, (list, tuple, np.ndarray)):
        return "unknown"
    values = []
    for index in _BAND_INDICES:
        if index < len(features):
            values.append(features[index])
    return _minutes_band_from_vector(values)


def _case_stratum_key(case):
    role = _role_key_from_bucket((case.get("strata") or {}).get("roleBucket"))
    return f"{role}|{_case_minutes_band(case)}"


def _stratum_key_from_parts(role_bucket, lookup):
    role = _role_key_from_bucket(role_bucket)
    band = _minutes_band_from_lookup(lookup or {})
    return f"{role}|{band}"


def _case_origin_date_ordinal(case):
    origin = str(case.get("origin") or case.get("knownDateBound") or "")
    day = origin[:10]
    if len(day) == 10:
        try:
            return date.fromisoformat(day).toordinal()
        except ValueError:
            pass
    return None


def _case_target_date_ordinal(case_or_outcome):
    day = str(case_or_outcome.get("targetDate") or "")[:10]
    if len(day) == 10:
        try:
            return date.fromisoformat(day).toordinal()
        except ValueError:
            return None
    return None


def _case_early_history(case):
    strata = case.get("strata") or {}
    bucket = str(strata.get("historyBucket") or "").casefold()
    coverage = case.get("coverage") or {}
    games = _finite_number(coverage.get("historyGames"))
    if games is not None and games < 8:
        return True
    return bucket in _HISTORY_BUCKETS_EARLY or "zero" in bucket or "sparse" in bucket


def _case_zero_history(case):
    flags = case.get("missingnessFlags") or {}
    if flags.get("zero_history"):
        return True
    strata = case.get("strata") or {}
    bucket = str(strata.get("historyBucket") or "").casefold()
    coverage = case.get("coverage") or {}
    games = _finite_number(coverage.get("historyGames"))
    if bucket == "zero" or "zero" in bucket:
        return True
    return games is not None and games <= 0


def _case_role_change_proxy(case):
    """Pregame role-change proxy available from frozen features.

    The frozen schema has no direct teammate or short-game column; team
    change / prior-team share and current-vs-prior team context act as the
    documented pregame role-change proxy.  Actual target starter status is
    never read here.
    """
    features = case.get("features")
    if not isinstance(features, (list, tuple, np.ndarray)):
        return False
    def value(column):
        index = mf.FEATURE_INDEX.get(column)
        if index is None or index >= len(features):
            return None
        return _finite_number(features[index])
    team_changed = value("team_changed_recent")
    prior_share = value("prior_team_share_of_history")
    starter_event = value("role_event_starter_active")
    bench_event = value("role_event_bench_active")
    if team_changed is not None and team_changed > 0.5:
        return True
    if prior_share is not None and prior_share > 0.15:
        return True
    if starter_event is not None and starter_event > 0.5:
        return True
    if bench_event is not None and bench_event > 0.5:
        return True
    return False


def _case_short_game_proxy(case):
    """Documented pregame proxy for short-game/workload-drop risk.

    Real short-game history is not present in the frozen feature schema (see
    ``SHORT_GAME_FEATURE_AVAILABLE``); a sharp recent minutes drop is used as
    a pregame proxy and the post-hoc audit cohort is tracked separately.
    """
    features = case.get("features")
    if not isinstance(features, (list, tuple, np.ndarray)):
        return None
    index = mf.FEATURE_INDEX.get("trend_minutes_l3_minus_l8")
    if index is None or index >= len(features):
        return None
    value = _finite_number(features[index])
    if value is None:
        return None
    return bool(value <= -4.0)


SHORT_GAME_FEATURE_AVAILABLE = False
SHORT_GAME_FEATURE_NOTE = (
    "Frozen pit-ml-features-1 schema has no short-game/teammate/cap/restriction "
    "history column. Short-game cohorts use the post-hoc appearance audit plus "
    "the documented pregame trend_minutes_l3_minus_l8 <= -4 proxy; teammate "
    "signals are unavailable in the frozen schema and are reported as a gap.")


# ---------------------------------------------------------------------------
# Training row collection and shared fitted-state construction
def _outcomes_mapping(outcomes):
    if isinstance(outcomes, dict):
        return dict(outcomes)
    result = {}
    for outcome in outcomes or ():
        if isinstance(outcome, dict) and outcome.get("outcomeId"):
            result[str(outcome["outcomeId"])] = outcome
    return result


def _outcome_is_played(outcome):
    if not isinstance(outcome, dict):
        return False
    status = str(outcome.get("status") or "").strip().casefold()
    if outcome.get("playedVerified") is False or status != "played":
        return False
    minutes = _finite_number(outcome.get("minutes"))
    return minutes is not None and minutes > 0


def _minutes_target_from_outcome(outcome, mode):
    """Return the fit target sub-record for one played outcome or None."""
    if mode == "verified_regulation_minutes":
        target = outcome.get("minutesTarget")
        if not isinstance(target, dict):
            return None
        if target.get("targetType") != "verified_regulation_minutes":
            return None
        regulation = _finite_number(target.get("regulationMinutes"))
        if regulation is None or regulation <= 0:
            return None
        overtime = _finite_number(target.get("overtimeMinutes"))
        if overtime is None or overtime < 0:
            overtime = 0.0
        quarter_minutes = target.get("quarterMinutes")
        if not (isinstance(quarter_minutes, (list, tuple))
                and len(quarter_minutes) == 4):
            seconds = target.get("quarterSeconds")
            if isinstance(seconds, (list, tuple)) and len(seconds) >= 4:
                quarter_minutes = [(_finite_number(x) or 0.0) / 60.0
                                   for x in seconds[:4]]
            else:
                quarter_minutes = None
        if quarter_minutes is not None:
            cleaned = [_finite_number(x) for x in quarter_minutes]
            quarter_minutes = (cleaned if all(x is not None and x >= 0
                                              for x in cleaned) else None)
        whole = _finite_number(target.get("wholeGameMinutes"))
        if whole is None:
            whole = _finite_number(outcome.get("minutes"))
        return {
            "targetMinutes": float(np.clip(regulation, MIN_POSITIVE_MINUTES,
                                           REGULATION_MAX_MINUTES)),
            "rawMinutes": float(regulation),
            "regulationMinutes": float(regulation),
            "overtimeMinutes": float(overtime),
            "quarterMinutes": ([float(x) for x in quarter_minutes]
                               if quarter_minutes is not None else None),
            "wholeGameMinutes": float(whole) if whole is not None else None,
            "verified": True,
            "targetType": "verified_regulation_minutes",
        }
    # Whole-game fallback mode
    whole = _finite_number(outcome.get("minutes"))
    if whole is None or whole <= 0:
        target = outcome.get("minutesTarget")
        if isinstance(target, dict):
            whole = _finite_number(target.get("wholeGameMinutes"))
    if whole is None or whole <= 0:
        return None
    return {
        "targetMinutes": float(np.clip(whole, MIN_POSITIVE_MINUTES,
                                       MAX_WHOLE_GAME_FALLBACK_MINUTES)),
        "rawMinutes": float(whole),
        "regulationMinutes": None,
        "overtimeMinutes": None,
        "quarterMinutes": None,
        "wholeGameMinutes": float(whole),
        "verified": False,
        "targetType": "whole_game_minutes_fallback",
    }


def _collect_training_rows(training_cases, training_outcomes, feature_columns, *,
                           case_weights=None, coverage_threshold=REGULATION_COVERAGE_THRESHOLD,
                           minimum_rows=MIN_REGULATION_ROWS, target_mode=None,
                           fallback_reason=None):
    """Collect played positive-minute training rows with explicit targets.

    Returns training matrices once; only features from the case record are
    used, while outcomes supply the target minutes only.  Verified regulation
    rows are used when coverage is sufficient; otherwise whole-game minutes
    are used for every played row and the whole dataset is marked fallback.
    """
    outcomes = _outcomes_mapping(training_outcomes)
    cases = list(training_cases or ())
    weights_input = (list(case_weights) if case_weights is not None
                     else [case.get("caseWeight", 1.0) for case in cases])
    if len(weights_input) != len(cases):
        raise ValueError("case_weights length must equal training_cases length")
    cases_by_outcome = defaultdict(list)
    for index, case in enumerate(cases):
        if not isinstance(case, dict):
            continue
        outcome_id = str(case.get("outcomeId") or "")
        weight = _finite_number(weights_input[index])
        cases_by_outcome[outcome_id].append(
            (case, max(0.0, float(weight)) if weight is not None else 0.0))
    played_outcome_ids = []
    verified_outcome_ids = []
    fallback_outcome_ids = []
    for outcome_id, outcome in outcomes.items():
        if not _outcome_is_played(outcome):
            continue
        played_outcome_ids.append(outcome_id)
        target = _minutes_target_from_outcome(outcome, "verified_regulation_minutes")
        if target is not None:
            verified_outcome_ids.append(outcome_id)
        else:
            fallback_outcome_ids.append(outcome_id)
    coverage = (len(verified_outcome_ids) / len(played_outcome_ids)
                if played_outcome_ids else 0.0)
    if target_mode is None:
        if not played_outcome_ids:
            mode = "whole_game_minutes_fallback"
            reason = fallback_reason or "no_played_outcomes"
        elif coverage < float(coverage_threshold):
            mode = "whole_game_minutes_fallback"
            reason = fallback_reason or "insufficient_verified_regulation_coverage"
        elif len(verified_outcome_ids) < int(minimum_rows):
            mode = "whole_game_minutes_fallback"
            reason = fallback_reason or "insufficient_verified_regulation_rows"
        else:
            mode = "verified_regulation_minutes"
            reason = None
    else:
        mode = str(target_mode)
        if mode not in ("verified_regulation_minutes",
                        "whole_game_minutes_fallback"):
            raise ValueError(f"unsupported target mode: {mode}")
        reason = fallback_reason
        if mode == "whole_game_minutes_fallback" and not reason:
            if not played_outcome_ids:
                reason = "no_played_outcomes"
            elif coverage < float(coverage_threshold):
                reason = "insufficient_verified_regulation_coverage"
            elif len(verified_outcome_ids) < int(minimum_rows):
                reason = "insufficient_verified_regulation_rows"
            else:
                reason = "dataset_whole_game_fallback"
    row_cases = []
    row_weights = []
    row_targets = []
    outcome_info = {}
    rows_excluded_non_played = 0
    rows_excluded_fallback = 0
    rows_excluded_zero_weight = 0
    rows_missing_outcome = 0
    used_outcomes = set()
    for outcome_id in sorted(cases_by_outcome):
        outcome = outcomes.get(outcome_id)
        outcome_cases = cases_by_outcome[outcome_id]
        if outcome is None:
            rows_missing_outcome += sum(1 for _, w in outcome_cases if w > 0)
            continue
        if not _outcome_is_played(outcome):
            rows_excluded_non_played += sum(1 for _, w in outcome_cases if w > 0)
            continue
        target = _minutes_target_from_outcome(outcome, mode)
        if target is None:
            rows_excluded_fallback += sum(1 for _, w in outcome_cases if w > 0)
            continue
        included = [(case, w) for case, w in outcome_cases if w > 0]
        rows_excluded_zero_weight += sum(1 for _, w in outcome_cases if w <= 0)
        if not included:
            continue
        first_case = included[0][0]
        outcome_weight = sum(w for _, w in included)
        for case, weight in included:
            row_cases.append(case)
            row_weights.append(weight)
            row_targets.append(target["targetMinutes"])
        used_outcomes.add(outcome_id)
        outcome_info[outcome_id] = {
            "outcomeId": outcome_id,
            "outcome": outcome,
            "target": target,
            "targetMinutes": target["targetMinutes"],
            "verified": target["verified"],
            "regulationMinutes": target["regulationMinutes"],
            "overtimeMinutes": target["overtimeMinutes"],
            "quarterMinutes": target["quarterMinutes"],
            "wholeGameMinutes": target["wholeGameMinutes"],
            "targetDate": str(outcome.get("targetDate") or
                              first_case.get("targetDate") or "")[:10],
            "firstCase": first_case,
            "weight": float(outcome_weight),
        }
    y = np.asarray(row_targets, dtype=float)
    weights = np.asarray(row_weights, dtype=float)
    summary = {
        "trainingCasesSupplied": len(cases),
        "trainingOutcomesSupplied": len(outcomes),
        "playedOutcomes": len(played_outcome_ids),
        "verifiedOutcomes": len(verified_outcome_ids),
        "fallbackTargetOutcomes": len(fallback_outcome_ids),
        "verifiedRegulationCoverage": float(coverage),
        "coverageThreshold": float(coverage_threshold),
        "minimumRows": int(minimum_rows),
        "targetMode": mode,
        "datasetFallback": bool(mode != "verified_regulation_minutes"),
        "fallbackReason": reason,
        "rowsUsed": int(len(row_cases)),
        "distinctOutcomesUsed": int(len(used_outcomes)),
        "sampleWeightSum": float(weights.sum()) if len(weights) else 0.0,
        "rowsExcludedNonPlayed": int(rows_excluded_non_played),
        "rowsExcludedFallbackTarget": int(rows_excluded_fallback),
        "rowsExcludedZeroWeight": int(rows_excluded_zero_weight),
        "rowsMissingOutcome": int(rows_missing_outcome),
    }
    if len(y):
        summary["targetQuantiles"] = {
            "min": float(y.min()), "p05": float(np.quantile(y, 0.05)),
            "median": float(np.median(y)), "mean": float(y.mean()),
            "p95": float(np.quantile(y, 0.95)), "max": float(y.max()),
        }
    else:
        summary["targetQuantiles"] = None
    return {
        "rowCases": row_cases,
        "rowWeights": weights,
        "rowTargets": y,
        "outcomeInfo": outcome_info,
        "summary": summary,
        "targetMode": mode,
        "datasetFallback": bool(mode != "verified_regulation_minutes"),
        "fallbackReason": reason,
    }


def _build_ot_donor_arrays(outcome_info, *, stratum_codes, min_ot=0.0):
    """Aggregate positive/zero overtime evidence by date and pregame stratum."""
    buckets = defaultdict(lambda: [0, 0, []])
    for outcome_id in sorted(outcome_info):
        info = outcome_info[outcome_id]
        target = info["target"]
        if not target.get("verified"):
            continue
        overtime = _finite_number(target.get("overtimeMinutes"))
        if overtime is None or overtime < 0:
            continue
        ordinal = _case_target_date_ordinal(info)
        if ordinal is None:
            continue
        key = _case_stratum_key(info["firstCase"])
        code = stratum_codes.setdefault(key, len(stratum_codes))
        entry = buckets[(ordinal, code)]
        entry[0] += 1
        if overtime > min_ot:
            entry[1] += 1
            entry[2].append(float(overtime))
    rows = sorted(buckets.items())
    date_ordinal = np.asarray([key[0] for key, _ in rows], dtype=np.int32)
    stratum_code = np.asarray([key[1] for key, _ in rows], dtype=np.int16)
    games = np.asarray([value[0] for _, value in rows], dtype=np.int32)
    games_with_ot = np.asarray([value[1] for _, value in rows], dtype=np.int32)
    offsets = [0]
    positives = []
    for _, value in rows:
        positives.extend(value[2])
        offsets.append(len(positives))
    return {
        "dateOrdinal": date_ordinal,
        "stratumCode": stratum_code,
        "games": games,
        "gamesWithOt": games_with_ot,
        "positiveOffsets": np.asarray(offsets, dtype=np.int32),
        "positiveValues": np.asarray(positives, dtype=np.float64),
        "aggregateRows": len(rows),
        "gamesTotal": int(games.sum()) if len(games) else 0,
        "gamesWithOtTotal": int(games_with_ot.sum()) if len(games_with_ot) else 0,
        "positiveOtValues": len(positives),
    }


def _build_period_shapes(outcome_info, *, stratum_codes):
    pooled_sum = np.zeros(4, dtype=float)
    pooled_reg = 0.0
    pooled_rows = 0
    by_stratum_sum = defaultdict(lambda: np.zeros(4, dtype=float))
    by_stratum_reg = defaultdict(float)
    by_stratum_rows = defaultdict(int)
    for outcome_id in sorted(outcome_info):
        info = outcome_info[outcome_id]
        target = info["target"]
        if not target.get("verified"):
            continue
        quarter_minutes = target.get("quarterMinutes")
        if not (isinstance(quarter_minutes, list) and len(quarter_minutes) == 4):
            continue
        values = np.asarray(quarter_minutes, dtype=float)
        if not np.all(np.isfinite(values)) or np.any(values < 0) or values.sum() <= 0:
            continue
        key = _case_stratum_key(info["firstCase"])
        stratum_codes.setdefault(key, len(stratum_codes))
        pooled_sum += values
        pooled_reg += float(values.sum())
        pooled_rows += 1
        by_stratum_sum[key] += values
        by_stratum_reg[key] += float(values.sum())
        by_stratum_rows[key] += 1
    if pooled_reg <= 0:
        return {
            "pooled": [0.25, 0.25, 0.25, 0.25],
            "byStratum": {},
            "stratumRowCounts": {},
            "pooledRows": 0,
            "assumption": "equal_quarter_shape_default_no_verified_quarter_shapes",
            "source": "default_equal_shape",
        }
    shapes = {
        "pooled": [float(x) for x in (pooled_sum / pooled_reg)],
        "byStratum": {
            key: [float(x) for x in (values / by_stratum_reg[key])]
            for key, values in sorted(by_stratum_sum.items())
            if by_stratum_reg[key] > 0
        },
        "stratumRowCounts": {str(key): int(by_stratum_rows[key])
                             for key in sorted(by_stratum_rows)},
        "pooledRows": int(pooled_rows),
        "assumption": "historical_verified_quarter_minutes_share_rescaled_per_draw",
        "source": "training_verified_regulation_quarter_stints",
    }
    return shapes


def _build_minutes_donor_arrays(outcome_info, *, stratum_codes):
    """One outcome-level donor row per used training outcome."""
    rows = []
    for outcome_id in sorted(outcome_info):
        info = outcome_info[outcome_id]
        ordinal = _case_target_date_ordinal(info)
        if ordinal is None:
            continue
        key = _case_stratum_key(info["firstCase"])
        code = stratum_codes.setdefault(key, len(stratum_codes))
        rows.append((code, ordinal, float(info["targetMinutes"]),
                     float(info.get("weight", 1.0))))
    rows.sort(key=lambda item: (item[0], item[1]))
    stratum_offsets = [0]
    counts = Counter(item[0] for item in rows)
    for code in range(len(stratum_codes)):
        stratum_offsets.append(stratum_offsets[-1] + counts.get(code, 0))
    return {
        "dateOrdinal": np.asarray([row[1] for row in rows], dtype=np.int32),
        "stratumCode": np.asarray([row[0] for row in rows], dtype=np.int16),
        "target": np.asarray([row[2] for row in rows], dtype=np.float32),
        "weight": np.asarray([row[3] for row in rows], dtype=np.float32),
        "stratumOffsets": np.asarray(stratum_offsets, dtype=np.int32),
        "rowCount": len(rows),
    }


def _empty_ot_arrays():
    return {
        "dateOrdinal": np.zeros(0, dtype=np.int32),
        "stratumCode": np.zeros(0, dtype=np.int16),
        "games": np.zeros(0, dtype=np.int32),
        "gamesWithOt": np.zeros(0, dtype=np.int32),
        "positiveOffsets": np.zeros(1, dtype=np.int32),
        "positiveValues": np.zeros(0, dtype=np.float64),
        "aggregateRows": 0,
        "gamesTotal": 0,
        "gamesWithOtTotal": 0,
        "positiveOtValues": 0,
    }


def _empty_donor_arrays(nstrata=0):
    return {
        "dateOrdinal": np.zeros(0, dtype=np.int32),
        "stratumCode": np.zeros(0, dtype=np.int16),
        "target": np.zeros(0, dtype=np.float32),
        "weight": np.zeros(0, dtype=np.float32),
        "stratumOffsets": np.zeros(int(nstrata) + 1, dtype=np.int32),
        "rowCount": 0,
    }


def _resolve_requested_feature_columns(requested):
    if requested is None:
        return tuple(DEFAULT_FEATURE_COLUMNS)
    requested_list = list(requested)
    if requested_list == list(mf.FEATURE_COLUMNS):
        return tuple(DEFAULT_FEATURE_COLUMNS)
    if requested_list == list(DEFAULT_FEATURE_COLUMNS):
        return tuple(DEFAULT_FEATURE_COLUMNS)
    seen = []
    for column in requested_list:
        if column in mf.FEATURE_INDEX and column not in seen:
            seen.append(column)
    if not seen:
        raise ValueError("feature_columns contains no known shared feature names")
    return tuple(seen)


def _static_quantiles_for(probabilities):
    probs = np.asarray(probabilities, dtype=float)
    grid = np.asarray(DEFAULT_QUANTILES, dtype=float)
    values = np.asarray(UNFITTED_FALLBACK_REGULATION_QUANTILES, dtype=float)
    return np.interp(probs, grid, values)


class MinutesDistributionCandidate:
    """Base play-conditioned minutes exposure model.

    The public ``predict_exposure`` method owns sampling, overtime donor
    selection, documented cap application, period-profile rescaling, shared
    exposure validation and deterministic RNG streams.  Subclasses supply a
    quantile prediction hook (or override base sample draws for a donor model)
    and fitting.
    """

    candidateId = "minutes_distribution_candidate"
    candidateVersion = CANDIDATE_VERSION
    outputKind = "exposure_minutes"
    sourceName = "minutes_candidate"
    modelDescription = "experimental play-conditioned minutes distribution"

    def __init__(self, *, quantiles=DEFAULT_QUANTILES, feature_columns=None,
                 coverage_threshold=REGULATION_COVERAGE_THRESHOLD,
                 minimum_rows=MIN_REGULATION_ROWS,
                 default_ot_rate=0.025, default_ot_pool=(5.0,),
                 ot_shrinkage_prior_games=OT_SHRINKAGE_PRIOR_GAMES,
                 ot_min_stratum_games=OT_MIN_STRATUM_GAMES,
                 target_mode=None, fallback_reason=None):
        self.quantiles = tuple(float(q) for q in quantiles)
        if not self.quantiles or any(not 0.0 < q < 1.0 for q in self.quantiles):
            raise ValueError("quantiles must lie strictly between 0 and 1")
        if list(self.quantiles) != sorted(self.quantiles):
            raise ValueError("quantiles must be strictly increasing")
        self.feature_columns = _resolve_requested_feature_columns(feature_columns)
        self.coverage_threshold = float(coverage_threshold)
        self.minimum_rows = int(minimum_rows)
        self.default_ot_rate = float(default_ot_rate)
        self.default_ot_pool = tuple(float(x) for x in default_ot_pool)
        if any(not math.isfinite(x) or x <= 0 for x in self.default_ot_pool):
            raise ValueError("default_ot_pool must contain positive finite minutes")
        self.ot_shrinkage_prior_games = float(ot_shrinkage_prior_games)
        self.ot_min_stratum_games = int(ot_min_stratum_games)
        self._explicit_target_mode = target_mode
        self._explicit_fallback_reason = fallback_reason
        self.feature_version = mf.FEATURE_VERSION
        self.module_version = MODULE_VERSION
        self.fitted = False
        self.training_cutoff = None
        self.fit_manifest = None
        self._fit_execution_timestamp = None
        self._artifact_available_at = None
        self.target_mode = target_mode or "verified_regulation_minutes"
        self.dataset_fallback = False
        self.fallback_reason = None
        self.training_summary = {}
        self.pooled_quantile_values = None
        self.ot_donor = _empty_ot_arrays()
        self.ot_donor_available = False
        self.ot_donor_metadata = {}
        self.period_shapes = None
        self.stratum_codes = {}
        self.stratum_keys = []
        self.donor_arrays = _empty_donor_arrays()
        self.fit_metadata = {}
        self.tuning_info = None
        self._ot_cache = {}
        self._profile_shape_cache = {}
        self.artifact_manifest = None

    # ------------------------------------------------------------------
    # Shared fitted state helpers
    def _set_common_state(self, collected, *, stratum_codes, ot_arrays,
                          period_shapes, donor_arrays, training_cutoff=None,
                          metadata=None):
        self.fitted = True
        self.target_mode = collected["targetMode"]
        self.dataset_fallback = bool(collected["datasetFallback"])
        self.fallback_reason = collected["fallbackReason"]
        self.training_summary = _json_safe(collected["summary"])
        y = collected["rowTargets"]
        w = collected["rowWeights"]
        if len(y):
            pooled = _weighted_quantile(y, w, self.quantiles)
            if not np.all(np.isfinite(pooled)):
                pooled = _static_quantiles_for(self.quantiles)
        else:
            pooled = _static_quantiles_for(self.quantiles)
        self.pooled_quantile_values = np.asarray(pooled, dtype=float)
        self.stratum_codes = dict(stratum_codes)
        inverse = {code: key for key, code in self.stratum_codes.items()}
        self.stratum_keys = [inverse.get(code, f"stratum_{code}")
                             for code in range(len(self.stratum_codes))]
        self.ot_donor = {key: (value.copy() if isinstance(value, np.ndarray)
                               else value)
                         for key, value in ot_arrays.items()}
        self.ot_donor_available = bool(
            int(ot_arrays.get("aggregateRows", 0)) > 0)
        self.ot_donor_metadata = {
            "available": bool(self.ot_donor_available),
            "shrinkagePriorGames": float(self.ot_shrinkage_prior_games),
            "minStratumGames": int(self.ot_min_stratum_games),
            "defaultRate": float(self.default_ot_rate),
            "defaultPool": [float(x) for x in self.default_ot_pool],
            "basis": ("training played outcome overtime minutes from verified "
                      "regulation targets; at prediction only aggregates whose "
                      "targetDate is strictly before the case origin UTC date are used"),
            "aggregateRows": int(ot_arrays.get("aggregateRows", 0)),
            "gamesTotal": int(ot_arrays.get("gamesTotal", 0)),
            "gamesWithOtTotal": int(ot_arrays.get("gamesWithOtTotal", 0)),
            "positiveOtValues": int(ot_arrays.get("positiveOtValues", 0)),
        }
        self.period_shapes = period_shapes
        self.donor_arrays = donor_arrays
        if training_cutoff in (None, "") or replay.is_placeholder_cutoff(training_cutoff):
            raise ValueError(
                "minutes fit requires a resolvable non-placeholder training_cutoff")
        try:
            cutoff_res = replay.resolve_cutoff(
                training_cutoff, label="minutes training_cutoff")
        except ValueError as error:
            raise ValueError(str(error)) from error
        latest_included = cutoff_res["latestIncludedDate"]
        for info in collected["outcomeInfo"].values():
            day = str(info.get("targetDate", ""))[:10]
            if day and day > latest_included:
                raise ValueError(
                    f"training outcome targetDate {day} exceeds training_cutoff "
                    f"{cutoff_res['value']}")
        for case in collected["rowCases"]:
            day = str(case.get("targetDate", ""))[:10]
            if day and day > latest_included:
                raise ValueError(
                    f"training case targetDate {day} exceeds training_cutoff "
                    f"{cutoff_res['value']}")
        self.training_cutoff = cutoff_res["value"]
        self._fit_execution_timestamp = datetime.now(timezone.utc).isoformat()
        self._artifact_available_at = None
        used_ids = sorted(str(key) for key in collected["outcomeInfo"])
        used_dates = sorted({
            str(info.get("targetDate", ""))[:10]
            for info in collected["outcomeInfo"].values()
            if str(info.get("targetDate", ""))[:10]})
        try:
            self.fit_manifest = mr.make_consumer_fit_manifest(
                model_version=self.candidateVersion,
                training_cutoff=cutoff_res["value"],
                training_outcome_ids=used_ids,
                training_outcome_date_range=(
                    {"from": used_dates[0], "to": used_dates[-1]}
                    if used_dates else None),
                feature_version=self.feature_version,
                preprocessing_version="minutes_distribution_preprocessing_1",
                calibration_version="none",
                execution_timestamp=self._fit_execution_timestamp,
                context="minutes fit")
        except mr.ConsumerEvidenceError as error:
            raise ValueError(str(error)) from error
        self.fit_metadata = _json_safe(dict(metadata or {}))
        tuning = self.fit_metadata.get("tuning") if isinstance(self.fit_metadata, dict) else None
        self.tuning_info = tuning
        self._ot_cache = {}
        self._profile_shape_cache = {}

    def attach_fit_metadata(self, metadata):
        """Attach fit/tuning provenance after a shared-adapter fit call."""
        self.fit_metadata = _json_safe(dict(metadata or {}))
        tuning = (self.fit_metadata.get("tuning")
                  if isinstance(self.fit_metadata, dict) else None)
        self.tuning_info = tuning
        return self

    def _require_fitted(self):
        if not self.fitted:
            raise RuntimeError("candidate is not fitted")

    def _static_quantile_values(self):
        values = _static_quantiles_for(self.quantiles)
        return np.sort(np.clip(values, MIN_POSITIVE_MINUTES,
                               REGULATION_MAX_MINUTES))

    def _pooled_quantiles(self):
        if self.pooled_quantile_values is not None:
            values = np.asarray(self.pooled_quantile_values, dtype=float)
            if values.shape == (len(self.quantiles),) and np.all(np.isfinite(values)):
                return values
        return _static_quantiles_for(self.quantiles)

    def _predict_quantiles(self, case):
        raise NotImplementedError

    def _validate_prediction_evidence(self, case):
        if not self.fitted or not isinstance(self.fit_manifest, dict):
            reason = ("missing_fit_evidence" if not self.fitted
                      else "missing_fit_evidence")
            raise mr.ConsumerEvidenceError(
                reason,
                f"{self.candidateId}: minutes prediction requires fitted "
                "point-in-time fit evidence")
        if self.training_cutoff in (None, ""):
            raise mr.ConsumerEvidenceError(
                "missing_cutoff",
                f"{self.candidateId}: prediction requires trainingCutoff")
        evaluated_ids = ([str(case["outcomeId"])]
                         if case.get("outcomeId") not in (None, "") else None)
        return mr.validate_consumer_evidence(
            origin=case.get("origin"),
            training_cutoff=self.training_cutoff,
            fit_manifest=self.fit_manifest,
            evaluated_outcome_ids=evaluated_ids,
            artifact_available_at=self._artifact_available_at,
            target_date=case.get("targetDate"),
            fold=case.get("foldInfo", case.get("fold")),
            evaluation_start=case.get("evaluationStart"),
            context=f"{self.candidateId} prediction")

    def _excluded_minutes_output(self, case, draw_count, seed, error):
        if not isinstance(error, mr.ConsumerEvidenceError):
            error = mr.ConsumerEvidenceError(
                mr.classify_consumer_evidence_error(error), str(error))
        extra = {
            "outputContractVersion": "part2-task4-minutes-output-1",
            "caseId": case.get("caseId"),
            "outcomeId": case.get("outcomeId"),
            "drawCount": int(draw_count),
            "minutesDraws": None,
            "minute_draws": None,
            "exposure": None,
            "diagnostics": {
                "reason": error.reason,
                "excluded": True,
                "noDrawsEmitted": True,
                "trainingCutoff": self.training_cutoff,
            },
        }
        if isinstance(self.fit_manifest, dict):
            extra["fitManifest"] = copy.deepcopy(self.fit_manifest)
        if self._artifact_available_at not in (None, ""):
            extra["artifactAvailableAt"] = self._artifact_available_at
        return mr.make_model_excluded_output(
            self, case, error=error, scoring_weights=mr.PRIMARY_WEIGHTS,
            seed=seed, training_cutoff=self.training_cutoff,
            source_versions={
                "moduleVersion": MODULE_VERSION,
                "candidateVersion": self.candidateVersion,
                "featureVersion": self.feature_version,
                "targetContractVersion": TARGET_CONTRACT_VERSION,
                "exposureContractVersion": mr.EXPOSURE_CONTRACT_VERSION,
            }, extra=extra)

    # ------------------------------------------------------------------
    # Overtime donor selection (strictly earlier evidence only)
    def _ot_default_info(self, status="prior_fallback", reason=None):
        return {
            "rate": float(self.default_ot_rate),
            "pool": tuple(self.default_ot_pool),
            "sourceFlag": "ot_donor_prior_fallback",
            "observedSupport": False,
            "credibleSupport": False,
            "supportPool": (),
            "pooledSupportPool": (),
            "provenance": {
                "status": status,
                "reason": reason,
                "stratumKey": None,
                "stratumGames": 0,
                "stratumGamesWithOt": 0,
                "pooledEarlierGames": 0,
                "pooledEarlierGamesWithOt": 0,
                "appliedRate": float(self.default_ot_rate),
                "poolSource": "static_prior_fallback_pool",
                "poolCount": len(self.default_ot_pool),
                "originFallback": True,
                "observedSupport": False,
                "credibleSupport": False,
                "supportPoolSource": "static_prior_fallback_pool",
                "shrinkagePriorGames": float(self.ot_shrinkage_prior_games),
                "minStratumGames": int(self.ot_min_stratum_games),
                "strictlyEarlierRule": (
                    "aggregate outcome targetDate < case origin UTC date; no "
                    "same-day or future outcome may inform OT sampling"),
            },
        }

    def _resolve_ot_donor(self, case, basis):
        if not self.fitted:
            return self._ot_default_info(
                "unfitted_candidate_prior",
                "unfitted candidate has no fitted OT donor evidence")
        if self.target_mode != "verified_regulation_minutes" and \
                not self.ot_donor_available:
            return self._ot_default_info(
                "whole_game_fallback_prior",
                "whole-game target fallback has no verified OT component")
        if not self.ot_donor_available:
            return self._ot_default_info(
                "no_verified_ot_donor", "no verified earlier-origin OT donor evidence")
        origin_ordinal = _case_origin_date_ordinal(case)
        stratum_key = _case_stratum_key(case)
        cache_key = (origin_ordinal, stratum_key)
        cached = self._ot_cache.get(cache_key)
        if cached is not None:
            return cached
        arrays = self.ot_donor
        if origin_ordinal is None or not len(arrays["dateOrdinal"]):
            result = self._ot_default_info(
                "origin_context_unavailable_prior",
                "origin date missing; conservative prior fallback avoids future evidence")
            self._ot_cache[cache_key] = result
            return result
        mask = arrays["dateOrdinal"] < int(origin_ordinal)
        if not np.any(mask):
            result = self._ot_default_info(
                "no_earlier_ot_games_prior",
                "no donor OT game has targetDate strictly before origin date")
            result["provenance"]["stratumKey"] = stratum_key
            result["provenance"]["pooledEarlierGames"] = 0
            self._ot_cache[cache_key] = result
            return result
        games = arrays["games"][mask]
        ot_games = arrays["gamesWithOt"][mask]
        pooled_games = int(games.sum())
        pooled_ot_games = int(ot_games.sum())
        global_rate = (pooled_ot_games / pooled_games) if pooled_games > 0 else 0.0
        offsets = arrays["positiveOffsets"]
        positives = arrays["positiveValues"]
        pooled_positives = []
        stratum_positives = []
        stratum_code = self.stratum_codes.get(stratum_key)
        stratum_games = 0
        stratum_ot_games = 0
        for row_index in np.flatnonzero(mask):
            start = int(offsets[row_index])
            end = int(offsets[row_index + 1])
            if end > start:
                values = positives[start:end]
                pooled_positives.extend(float(x) for x in values)
                if stratum_code is not None and int(arrays["stratumCode"][row_index]) == int(stratum_code):
                    stratum_positives.extend(float(x) for x in values)
            if stratum_code is not None and int(arrays["stratumCode"][row_index]) == int(stratum_code):
                stratum_games += int(arrays["games"][row_index])
                stratum_ot_games += int(arrays["gamesWithOt"][row_index])
        prior = float(self.ot_shrinkage_prior_games)
        if pooled_games > 0:
            # Smoothed stratum rate toward the strictly-earlier pooled rate.
            rate = (stratum_ot_games + prior * global_rate) / (stratum_games + prior)
            rate = float(np.clip(rate, 0.0, 0.5))
        else:
            rate = float(self.default_ot_rate)
        if len(stratum_positives) >= 3:
            pool = tuple(sorted(stratum_positives))
            pool_source = "stratum_earlier_positive_ot_minutes"
        elif pooled_positives:
            pool = tuple(sorted(pooled_positives))
            pool_source = "pooled_earlier_positive_ot_minutes"
        else:
            pool = tuple(self.default_ot_pool)
            pool_source = "static_prior_fallback_pool_no_earlier_positive_ot"
        if stratum_code is None or stratum_games == 0:
            status = "pooled_earlier_missing_stratum"
            source_flag = "ot_donor_pooled_earlier"
        elif stratum_games >= self.ot_min_stratum_games:
            status = "stratum_pregame_earlier"
            source_flag = "ot_donor_earlier"
        else:
            status = "stratum_smoothed_toward_pooled_earlier"
            source_flag = "ot_donor_earlier_smoothed"
        observed_support = pool_source in (
            "stratum_earlier_positive_ot_minutes",
            "pooled_earlier_positive_ot_minutes")
        support_pool = (tuple(float(x) for x in pool)
                        if observed_support else ())
        pooled_support_pool = (tuple(sorted(float(x) for x in pooled_positives))
                               if pooled_positives else ())
        provenance = {
            "status": status,
            "stratumKey": stratum_key,
            "stratumGames": int(stratum_games),
            "stratumGamesWithOt": int(stratum_ot_games),
            "pooledEarlierGames": pooled_games,
            "pooledEarlierGamesWithOt": pooled_ot_games,
            "pooledEarlierRate": float(global_rate),
            "appliedRate": float(rate),
            "poolSource": pool_source,
            "poolCount": int(len(pool)),
            "poolMin": float(min(pool)),
            "poolMax": float(max(pool)),
            "originDate": date.fromordinal(int(origin_ordinal)).isoformat(),
            "originFallback": False,
            "observedSupport": bool(observed_support),
            "credibleSupport": bool(observed_support),
            "supportPoolSource": pool_source,
            "supportPoolCount": int(len(support_pool)),
            "pooledEarlierPositiveOtCount": int(len(pooled_support_pool)),
            "shrinkagePriorGames": prior,
            "minStratumGames": int(self.ot_min_stratum_games),
            "strictlyEarlierRule": (
                "aggregate outcome targetDate < case origin UTC date; no "
                "same-day or future outcome may inform OT sampling"),
        }
        result = {
            "rate": float(rate),
            "pool": pool,
            "sourceFlag": source_flag,
            "observedSupport": bool(observed_support),
            "credibleSupport": bool(observed_support),
            "supportPool": support_pool,
            "pooledSupportPool": pooled_support_pool,
            "provenance": provenance,
        }
        self._ot_cache[cache_key] = result
        return result

    # ------------------------------------------------------------------
    # Period profile shape and rescaling
    def _resolve_period_shape(self, case):
        stratum_key = _case_stratum_key(case)
        shapes = self.period_shapes if isinstance(self.period_shapes, dict) else {}
        by_stratum = shapes.get("byStratum") if isinstance(shapes.get("byStratum"), dict) else {}

        def _shape_present(value):
            if value is None:
                return False
            if isinstance(value, (list, tuple, dict, str, bytes)):
                return len(value) > 0
            if isinstance(value, np.ndarray):
                return value.size > 0
            return True

        try:
            pooled_rows = int(shapes.get("pooledRows", 0))
        except (TypeError, ValueError):
            pooled_rows = 0
        stratum_shape = by_stratum.get(stratum_key)
        if stratum_key in by_stratum and _shape_present(stratum_shape):
            selected_values = stratum_shape
            base_source = "historical_verified_stratum_quarter_share"
            base_assumption = shapes.get("assumption")
        elif _shape_present(shapes.get("pooled")) and pooled_rows > 0:
            selected_values = shapes["pooled"]
            base_source = "historical_verified_pooled_quarter_share"
            base_assumption = shapes.get("assumption")
        else:
            selected_values = None
            base_source = "equal_quarter_shape_default"
            base_assumption = (shapes.get("assumption")
                               or "equal_default_shape_without_verified_quarter_targets")
        cache_key = (stratum_key, repr(selected_values), base_source,
                     repr(base_assumption))
        cached = self._profile_shape_cache.get(cache_key)
        if cached is not None:
            return cached
        if selected_values is None:
            normalized = list(EQUAL_QUARTER_SHAPE)
            source = base_source
            fallback_applied = True
            fallback_reason = "shape_absent_or_no_verified_shape_rows"
            zero_positions = []
            assumption = base_assumption
        else:
            normalized, override_source, override_reason, zero_positions = \
                _normalize_quarter_shape(selected_values)
            if override_source is not None:
                source = override_source
                fallback_applied = True
                fallback_reason = override_reason
                assumption = (
                    f"{base_assumption or 'quarter_shape_unavailable'}; "
                    f"normalized_equal_quarter_fallback:{override_reason}")
            else:
                source = base_source
                fallback_applied = False
                fallback_reason = None
                assumption = base_assumption
        result = {
            "stratumKey": stratum_key,
            "shape": normalized,
            "source": source,
            "assumption": assumption,
            "fallbackApplied": bool(fallback_applied),
            "fallbackReason": fallback_reason,
            "zeroWeightPeriods": [int(index) for index in zero_positions],
            "periodOrder": ["q1Minutes", "q2Minutes", "q3Minutes", "q4Minutes",
                            "overtimeMinutes"],
            "periodMaxMinutes": PERIOD_MAX_MINUTES,
        }
        if len(self._profile_shape_cache) > 512:
            self._profile_shape_cache.clear()
        self._profile_shape_cache[cache_key] = result
        return result

    @staticmethod
    def _quarter_profiles(regulation, overtime, shape):
        reg = np.atleast_1d(np.asarray(regulation, dtype=float))
        ot = np.atleast_1d(np.asarray(overtime, dtype=float))
        if reg.ndim != 1 or ot.ndim != 1:
            raise ValueError("regulation and overtime arrays must be one-dimensional")
        if reg.shape != ot.shape:
            raise ValueError("regulation and overtime lengths must match")
        if not np.all(np.isfinite(reg)) or np.any(reg < 0):
            raise ValueError("regulation minutes must be finite and nonnegative")
        if not np.all(np.isfinite(ot)) or np.any(ot < 0):
            raise ValueError("overtime minutes must be finite and nonnegative")
        if np.any(reg > REGULATION_MAX_MINUTES + 1e-9):
            raise ValueError(
                "regulation minutes exceed the 48-minute regulation limit; "
                "impossible quarter profiles are not allowed")
        normalized_shape, _source, _reason, _zero = _normalize_quarter_shape(shape)
        quarters = rescale_regulation_quarters_batch(
            reg, normalized_shape, period_max=PERIOD_MAX_MINUTES)
        for index in range(quarters.shape[0]):
            residual = float(reg[index] - quarters[index].sum())
            if abs(residual) > 1e-9:
                for period in (3, 2, 1, 0):
                    if residual > 0:
                        room = PERIOD_MAX_MINUTES - quarters[index, period]
                        step = min(residual, room)
                        quarters[index, period] += step
                        residual -= step
                    elif residual < 0:
                        available = quarters[index, period]
                        step = min(-residual, available)
                        quarters[index, period] -= step
                        residual += step
                    if abs(residual) <= 1e-12:
                        break
                if abs(residual) > 1e-7:
                    raise ValueError(
                        "unable to rescale regulation quarter profile within bounds")
        quarters = np.clip(quarters, 0.0, PERIOD_MAX_MINUTES)
        profiles = np.column_stack([quarters, np.clip(ot, 0.0, None)])
        return profiles

    # ------------------------------------------------------------------
    # Base draw selection
    def _draw_base_minutes(self, case, rng, n, metadata=None):
        if not self.fitted:
            fallback = True
            reason = "unfitted_candidate_static_fallback"
            source_label = "unfitted_candidate_static_fallback"
            raw = self._static_quantile_values()
            diagnostics = {
                "featureFiniteCount": 0,
                "rawQuantiles": [float(x) for x in raw],
                "crossingCount": 0,
                "monotoneRearranged": True,
                "tailApproximation": "flat_hold_outside_quantile_grid",
                "source": "static_unfitted_fallback_prior",
            }
        else:
            selected = self._predict_quantiles(case)
            raw = np.asarray(selected.get("rawQuantiles"), dtype=float)
            if raw.ndim != 1 or raw.shape[0] != len(self.quantiles) \
                    or not np.all(np.isfinite(raw)):
                raw = self._pooled_quantiles()
                fallback = True
                reason = "invalid_model_output_pooled_fallback"
                source_label = reason
            else:
                fallback = bool(selected.get("fallback", False))
                reason = selected.get("fallbackReason")
                source_label = str(selected.get("sourceLabel")
                                   or f"{self.sourceName}_regulation_head")
                if fallback and raw is not None and selected.get("usePooledOnFallback"):
                    raw = self._pooled_quantiles()
            crossings = int(quantile_crossing_count(raw)[0])
            diagnostics = {
                "featureFiniteCount": selected.get("featureFiniteCount"),
                "rawQuantiles": [float(x) for x in raw],
                "crossingCount": crossings,
                "monotoneRearranged": True,
                "tailApproximation": "flat_hold_outside_quantile_grid",
                "source": source_label,
            }
        upper = (REGULATION_MAX_MINUTES
                 if self.target_mode == "verified_regulation_minutes"
                 else MAX_WHOLE_GAME_FALLBACK_MINUTES)
        sorted_q = np.sort(np.asarray(raw, dtype=float))
        sorted_q = np.clip(sorted_q, MIN_POSITIVE_MINUTES, upper)
        probabilities = np.asarray(self.quantiles, dtype=float)
        uniforms = rng.random(n)
        draws = np.interp(uniforms, probabilities, sorted_q)
        draws = np.clip(draws, MIN_POSITIVE_MINUTES, upper)
        diagnostics["monotoneClampedQuantiles"] = [float(x) for x in sorted_q]
        diagnostics["bounds"] = {
            "minPositiveMinutes": MIN_POSITIVE_MINUTES,
            "upperMinutes": float(upper),
        }
        basis = ("verified_regulation"
                 if self.target_mode == "verified_regulation_minutes"
                 else "whole_game_limit")
        return {
            "basis": basis,
            "base": np.asarray(draws, dtype=float),
            "fallbackUsed": bool(fallback),
            "fallbackReason": reason,
            "sourceLabel": source_label,
            "quantileDiagnostics": diagnostics,
        }

    # ------------------------------------------------------------------
    # Public exposure / minute draw contracts
    def predict_exposure(self, case, draw_count=320, seed=None, *,
                         cap_events=None, known_caps=None,
                         cap_authority_mode="auto",
                         include_period_profiles=True, metadata=None,
                         allow_unfitted_fixture=False):
        """Return a shared-exposure-1 fixture for one play-conditioned case.

        Doubtful/Out status-override cases are rejected: the existing official
        status-zero rule bypasses every candidate and those cases are excluded
        from played-minute exposure sampling.
        """
        if not isinstance(case, dict):
            raise ValueError("case must be a dict")
        if is_status_override_case(case):
            raise StatusOverrideError(
                "Doubtful/Out override case must remain official status zero and "
                "must not receive played-minute exposure")
        if not (allow_unfitted_fixture and not self.fitted):
            self._validate_prediction_evidence(case)
        if isinstance(draw_count, bool) or int(draw_count) != draw_count or int(draw_count) <= 0:
            raise ValueError("draw_count must be a positive integer")
        n = int(draw_count)
        if seed is None:
            seed = case.get("seed", 0)
        if isinstance(seed, bool):
            raise ValueError("seed must be a non-negative integer")
        try:
            seed = int(seed)
        except (TypeError, ValueError) as exc:
            raise ValueError("seed must be a non-negative integer") from exc
        if seed < 0:
            raise ValueError("seed must be a non-negative integer")
        player_id = str(case.get("playerId") or "")
        game_id = str(case.get("gameId") or "")
        origin = str(case.get("origin") or case.get("knownDateBound") or "")
        target_date = str(case.get("targetDate") or origin[:10] or "")
        if not player_id or not game_id or not origin:
            raise ValueError("case identity requires nonempty playerId, gameId and origin")
        case_id = str(case.get("caseId")
                      or f"{origin}|{target_date}|{game_id}|{player_id}")
        outcome_id = str(case.get("outcomeId")
                         or mf.outcome_id(target_date, game_id, player_id))
        rng = mr.exposure_rng(seed)
        draw_info = self._draw_base_minutes(case, rng, n, metadata=metadata)
        basis = draw_info["basis"]
        base = np.asarray(draw_info["base"], dtype=float)
        if base.shape != (n,) or not np.all(np.isfinite(base)):
            raise ValueError("invalid base minute draws")
        fallback_used = bool(draw_info["fallbackUsed"])
        fallback_reason = draw_info.get("fallbackReason")
        source_base = str(draw_info["sourceLabel"])
        ot_info = self._resolve_ot_donor(case, basis)
        ot_rate = float(np.clip(ot_info.get("rate", self.default_ot_rate), 0.0, 1.0))
        ot_pool = tuple(float(x) for x in ot_info.get("pool") or self.default_ot_pool)
        # Sequential deterministic stream: regulation/whole uniforms were
        # consumed above; sample OT indicator uniforms then OT pool values.
        ot_pool_array = np.asarray(ot_pool, dtype=float)
        if ot_pool_array.ndim != 1 or ot_pool_array.size == 0 \
                or not np.all(np.isfinite(ot_pool_array)) \
                or np.any(ot_pool_array < 0):
            ot_pool_array = np.asarray(self.default_ot_pool, dtype=float)
        ot_indicator = rng.random(n)
        plays_ot = ot_indicator < ot_rate
        overtime = np.zeros(n, dtype=float)
        ot_count = int(np.sum(plays_ot))
        if ot_count > 0:
            overtime[plays_ot] = rng.choice(ot_pool_array,
                                            size=ot_count, replace=True)
        overtime = np.clip(overtime, 0.0, None)
        whole_game_info = None
        whole_game_truncated_mask = np.zeros(n, dtype=bool)
        whole_game_compatible_mask = np.zeros(n, dtype=bool)
        whole_game_support_resampled_mask = np.zeros(n, dtype=bool)
        extra_rng_stages = []
        if basis == "verified_regulation":
            regulation = np.clip(base, MIN_POSITIVE_MINUTES, REGULATION_MAX_MINUTES)
            game = regulation + overtime
        else:
            whole = np.clip(base, MIN_POSITIVE_MINUTES,
                            MAX_WHOLE_GAME_FALLBACK_MINUTES)
            # Compatible split for whole-minute draws at or below 48: the
            # sampled donor OT is subtracted only up to the strictly-positive
            # regulation floor, keeping total exposure equal to the whole draw.
            whole_overtime = np.minimum(
                overtime, np.maximum(whole - MIN_POSITIVE_MINUTES, 0.0))
            regulation = np.maximum(whole - whole_overtime, MIN_POSITIVE_MINUTES)
            overtime = whole_overtime
            game = regulation + overtime

            # Whole-minute draws above 48 require compatible overtime support
            # (OT >= whole - 48) from strictly-earlier observed positive OT
            # values.  Absent suitable support, the draw is explicitly
            # truncated to the 48-minute regulation ceiling (OT=0).
            above_indices = np.flatnonzero(whole > REGULATION_MAX_MINUTES)
            provenance_dict = (ot_info.get("provenance")
                               if isinstance(ot_info.get("provenance"), dict)
                               else {})
            if "observedSupport" in ot_info:
                observed_support = bool(ot_info.get("observedSupport"))
            elif "observedSupport" in provenance_dict:
                observed_support = bool(provenance_dict.get("observedSupport"))
            else:
                # Backward-compatible inference for injected/minimal donor
                # dicts that predate explicit support flags.  Prior/static
                # pools never qualify; observed earlier-stratum/pool sources
                # or non-prior ot_donor_* source flags do.
                origin_fallback = bool(
                    provenance_dict.get("originFallback", False))
                source_flag = str(ot_info.get("sourceFlag") or "")
                static_sources = (
                    "static_prior_fallback_pool",
                    "static_prior_fallback_pool_no_earlier_positive_ot",
                )
                pool_source = str(provenance_dict.get("poolSource") or "")
                support_source = str(
                    provenance_dict.get("supportPoolSource") or "")
                observed_sources = (
                    "stratum_earlier_positive_ot_minutes",
                    "pooled_earlier_positive_ot_minutes",
                )
                if origin_fallback or source_flag == "ot_donor_prior_fallback":
                    observed_support = False
                elif (pool_source in static_sources
                      or support_source in static_sources):
                    observed_support = False
                elif (pool_source in observed_sources
                      or support_source in observed_sources):
                    observed_support = True
                elif (source_flag.startswith("ot_donor_")
                      and source_flag != "ot_donor_prior_fallback"):
                    observed_support = True
                else:
                    observed_support = False
            if "credibleSupport" in ot_info:
                credible_support = bool(ot_info.get("credibleSupport"))
            elif "credibleSupport" in provenance_dict:
                credible_support = bool(provenance_dict.get("credibleSupport"))
            else:
                credible_support = observed_support

            def _finite_positive_support(values):
                try:
                    arr = np.asarray(values, dtype=float).ravel()
                except (TypeError, ValueError):
                    return np.zeros(0, dtype=float)
                if not arr.size:
                    return np.zeros(0, dtype=float)
                return arr[np.isfinite(arr) & (arr > 0.0)]

            if observed_support and credible_support:
                support_values = _finite_positive_support(
                    ot_info.get("supportPool")
                    if ot_info.get("supportPool") is not None
                    else ot_info.get("pool"))
                pooled_support_values = _finite_positive_support(
                    ot_info.get("pooledSupportPool"))
            else:
                support_values = np.zeros(0, dtype=float)
                pooled_support_values = np.zeros(0, dtype=float)

            compatible_support_indices = []
            compatible_pooled_indices = []
            insufficient_support_indices = []
            for raw_index in above_indices:
                index = int(raw_index)
                whole_value = float(whole[index])
                required_ot = whole_value - REGULATION_MAX_MINUTES
                maximum_ot = whole_value - MIN_POSITIVE_MINUTES
                compatible = support_values[
                    (support_values >= required_ot - 1e-9)
                    & (support_values <= maximum_ot + 1e-9)]
                if compatible.size:
                    compatible_support_indices.append(
                        (index, np.sort(compatible)))
                    continue
                if pooled_support_values.size:
                    compatible_pooled = pooled_support_values[
                        (pooled_support_values >= required_ot - 1e-9)
                        & (pooled_support_values <= maximum_ot + 1e-9)]
                    if compatible_pooled.size:
                        compatible_pooled_indices.append(
                            (index, np.sort(compatible_pooled)))
                        continue
                insufficient_support_indices.append(index)

            for index, compatible in compatible_support_indices + compatible_pooled_indices:
                chosen_ot = float(rng.choice(compatible, size=1,
                                             replace=True)[0])
                if not math.isfinite(chosen_ot) or chosen_ot <= 0:
                    insufficient_support_indices.append(index)
                    continue
                whole_value = float(whole[index])
                reg_value = min(whole_value - chosen_ot,
                                REGULATION_MAX_MINUTES)
                reg_value = max(reg_value, MIN_POSITIVE_MINUTES)
                chosen_ot = max(chosen_ot, 0.0)
                overtime[index] = chosen_ot
                regulation[index] = reg_value
                game[index] = reg_value + chosen_ot
                whole_game_compatible_mask[index] = True
                whole_game_support_resampled_mask[index] = True
            if compatible_support_indices or compatible_pooled_indices:
                extra_rng_stages.append(
                    "whole_game_compatible_overtime_choices_above_48")
            insufficient_support_indices = sorted(set(insufficient_support_indices))
            if insufficient_support_indices:
                for index in insufficient_support_indices:
                    overtime[index] = 0.0
                    regulation[index] = REGULATION_MAX_MINUTES
                    game[index] = REGULATION_MAX_MINUTES
                    whole_game_truncated_mask[index] = True
            truncated_indices = [int(i) for i in
                                 np.flatnonzero(whole_game_truncated_mask)]
            if compatible_support_indices:
                compatible_source = str(
                    provenance_dict.get("supportPoolSource")
                    or provenance_dict.get("poolSource")
                    or "observed_earlier_positive_ot_minutes")
            elif compatible_pooled_indices:
                compatible_source = "pooled_earlier_positive_ot_minutes"
            else:
                compatible_source = None
            below_or_equal_mask = whole <= REGULATION_MAX_MINUTES
            whole_game_info = {
                "applied": True,
                "policy": (
                    "whole-game draws sample overtime only when compatible with "
                    "whole minutes; totals above 48 require compatible observed/"
                    "credible earlier OT support (OT >= total - 48); unsupported "
                    "draws use a labeled regulation-limited fallback at 48 minutes "
                    "with zero overtime and recorded truncation"),
                "atOrBelow48Draws": int(np.sum(below_or_equal_mask)),
                "atOrBelow48OvertimeDraws": int(np.sum(
                    below_or_equal_mask & (overtime > 0.0))),
                "rawDrawsAbove48": int(len(above_indices)),
                "compatibleOvertimeSupportDraws": int(
                    len(compatible_support_indices)),
                "pooledFallbackOvertimeSupportDraws": int(
                    len(compatible_pooled_indices)),
                "compatibleSupportSource": compatible_source,
                "truncatedDraws": int(len(truncated_indices)),
                "truncatedDrawIndices": truncated_indices,
                "truncatedFromMinutes": [
                    float(whole[i]) for i in truncated_indices],
                "regulationLimitedFallbackApplied": bool(truncated_indices),
                "fallbackGameMinutes": REGULATION_MAX_MINUTES,
                "fallbackOvertimeMinutes": 0.0,
                "overtimeSupportAvailable": bool(
                    support_values.size or pooled_support_values.size),
                "observedSupport": bool(observed_support),
                "credibleSupport": bool(credible_support),
                "supportPoolSize": int(support_values.size),
                "pooledSupportPoolSize": int(pooled_support_values.size),
                "supportPoolSource": (provenance_dict.get("supportPoolSource")
                                      or provenance_dict.get("poolSource")),
                "supportPoolMin": (float(support_values.min())
                                   if support_values.size else None),
                "supportPoolMax": (float(support_values.max())
                                   if support_values.size else None),
                "truncationRule": (
                    "whole_game_draw_above_48_without_compatible_observed_"
                    "or_credible_overtime_support_truncated_to_48_regulation_"
                    "limited_fallback"),
            }
        # Origin-eligible documented cap: retained verified revisions may be
        # authoritative; explicit caller caps are diagnostic and clearly marked.
        cap_info = resolve_cap_for_case(
            case, cap_events=cap_events, known_caps=known_caps,
            cap_authority_mode=cap_authority_mode)
        capped_mask = np.zeros(n, dtype=bool)
        cap_applied = bool(cap_info.get("applied"))
        if cap_applied:
            cap = _finite_number(cap_info.get("capMinutes"))
            if cap is None or cap <= 0:
                cap_applied = False
            else:
                floor = min(MIN_POSITIVE_MINUTES, cap)
                regulation_before = regulation.copy()
                overtime_before = overtime.copy()
                regulation = np.minimum(regulation, cap)
                regulation = np.minimum(np.maximum(regulation, floor), cap)
                remaining = np.maximum(cap - regulation, 0.0)
                overtime = np.minimum(overtime, remaining)
                game = regulation + overtime
                capped_mask = ((regulation < regulation_before - 1e-12)
                               | (overtime < overtime_before - 1e-12))
        if self.target_mode != "verified_regulation_minutes" or not self.fitted:
            if basis == "whole_game_limit":
                fallback_used = True
                if not fallback_reason:
                    fallback_reason = (self.fallback_reason
                                       or "whole_game_minutes_fallback")
        cap_record = dict(cap_info) if isinstance(cap_info, dict) else {}
        cap_record["applied"] = cap_applied
        cap_record["capEvidenceContractVersion"] = CAP_EVIDENCE_CONTRACT_VERSION
        cap_authoritative = bool(
            cap_applied and cap_record.get("authoritative")
            and cap_record.get("retainedRevision") is True)
        if cap_applied:
            cap_record["capAppliedToDraws"] = int(np.sum(capped_mask))
            cap_record["capDrawCount"] = int(n)
            cap_record.setdefault(
                "assumption", (
                    "verified_retained_minutes_cap_origin_verified"
                    if cap_authoritative
                    else "caller_supplied_documented_cap_diagnostic_assumption"))
            cap_record["capAssumption"] = cap_record.get("assumption")
            if cap_record.get("authorityStatus") not in (
                    CAP_AUTHORITY_AUTHORITATIVE, CAP_AUTHORITY_DIAGNOSTIC):
                cap_record["authorityStatus"] = (
                    CAP_AUTHORITY_AUTHORITATIVE if cap_authoritative
                    else CAP_AUTHORITY_DIAGNOSTIC)
            cap_record = _with_cap_consumed_identity(cap_record)
        else:
            cap_record["capAssumption"] = None
            cap_record["capAppliedToDraws"] = 0
            cap_record["capDrawCount"] = 0
            cap_record["capIdentitySha256"] = None
            cap_record["consumedCapIdentity"] = None
            cap_record["authorityStatus"] = CAP_AUTHORITY_NOT_APPLIED
        cap_record["authoritativeApplied"] = bool(cap_authoritative)
        cap_record["authoritative"] = bool(cap_authoritative)
        cap_record["diagnosticOnly"] = bool(cap_applied and not cap_authoritative)
        cap_record["originKnownFromVerifiedContext"] = bool(cap_authoritative)
        cap_record["capAdjustmentStatus"] = cap_record["authorityStatus"]
        profiles = None
        shape_info = None
        if include_period_profiles:
            shape_info = self._resolve_period_shape(case)
            profiles = self._quarter_profiles(regulation, overtime,
                                              shape_info["shape"])
            if profiles.shape != (n, 5) or not np.all(np.isfinite(profiles)):
                raise ValueError("invalid period profiles")
            if np.any(profiles < 0):
                raise ValueError("period profiles must be nonnegative")
            if np.max(np.abs(profiles.sum(axis=1) - game)) > 1e-6:
                # Correct tiny floating residuals deterministically in Q4 when
                # room exists, otherwise in the first period with room.
                for i in np.flatnonzero(np.abs(profiles.sum(axis=1) - game) > 1e-9):
                    residual = float(game[i] - profiles[i].sum())
                    for period in (3, 2, 1, 0):
                        if residual > 0:
                            room = PERIOD_MAX_MINUTES - profiles[i, period]
                            step = min(residual, room)
                            profiles[i, period] += step
                            residual -= step
                        elif residual < 0:
                            step = min(-residual, profiles[i, period])
                            profiles[i, period] -= step
                            residual += step
                        if abs(residual) <= 1e-12:
                            break
            if np.max(np.abs(profiles.sum(axis=1) - game)) > 1e-6:
                raise ValueError("period profiles do not reconcile with game minutes")
        fallback_flags = [bool(fallback_used)] * n
        if np.any(whole_game_truncated_mask):
            for i in np.flatnonzero(whole_game_truncated_mask):
                fallback_flags[int(i)] = True
        ot_source_flag = str(ot_info.get("sourceFlag") or "ot_donor_prior_fallback")
        base_source_flag = source_base
        if (basis == "whole_game_limit" and self.fitted
                and self.dataset_fallback
                and "whole_game_minutes_fallback" not in base_source_flag):
            base_source_flag = base_source_flag + "|whole_game_minutes_fallback"
        source_flags = [f"{base_source_flag}|{ot_source_flag}" for _ in range(n)]
        if np.any(whole_game_compatible_mask):
            for i in np.flatnonzero(whole_game_compatible_mask):
                source_flags[int(i)] = (
                    source_flags[int(i)]
                    + "|whole_game_compatible_overtime_above48")
        if np.any(whole_game_truncated_mask):
            for i in np.flatnonzero(whole_game_truncated_mask):
                source_flags[int(i)] = (
                    source_flags[int(i)]
                    + "|whole_game_truncated_to_48_regulation_fallback")
        if cap_applied:
            for i in np.flatnonzero(capped_mask):
                source_flags[int(i)] = source_flags[int(i)] + "|documented_cap_applied"
        scenario_ids = [f"{case_id}::draw::{i:04d}" for i in range(n)]
        period_summary = None
        if shape_info is not None:
            period_summary = {
                "source": shape_info["source"],
                "shape": shape_info["shape"],
                "stratumKey": shape_info["stratumKey"],
                "assumption": shape_info["assumption"],
                "fallbackApplied": bool(shape_info.get("fallbackApplied")),
                "fallbackReason": shape_info.get("fallbackReason"),
                "zeroWeightPeriods": list(shape_info.get("zeroWeightPeriods") or []),
                "periodOrder": shape_info["periodOrder"],
                "periodMaxMinutes": shape_info["periodMaxMinutes"],
                "rescaledRegulationQuarters": True,
            }
        provenance = {
            "source": "part2_task4_minutes_candidate",
            "moduleVersion": MODULE_VERSION,
            "candidateId": self.candidateId,
            "candidateVersion": self.candidateVersion,
            "targetMode": self.target_mode,
            "datasetFallback": bool(self.dataset_fallback or not self.fitted),
            "fallbackUsed": bool(fallback_used),
            "fallbackReason": fallback_reason,
            "forecastBasis": basis,
            "playConditionedPositiveAppearance": True,
            "trainingCutoff": self.training_cutoff,
            "fitManifest": (copy.deepcopy(self.fit_manifest)
                            if isinstance(self.fit_manifest, dict) else None),
            "originContext": {"origin": origin, "targetDate": target_date,
                              "originDate": origin[:10]},
            "quantileDiagnostics": draw_info.get("quantileDiagnostics"),
            "inverseCdf": {
                "probabilities": [float(x) for x in self.quantiles],
                "method": "linear interpolation of monotone clamped quantiles",
                "tailApproximation": "flat_hold_outside_quantile_grid",
                "uniformStream": "rng.random(drawCount) before OT stream",
            },
            "bounds": {
                "minPositiveMinutes": MIN_POSITIVE_MINUTES,
                "regulationMaxMinutes": REGULATION_MAX_MINUTES,
                "wholeGameFallbackMaxMinutes": MAX_WHOLE_GAME_FALLBACK_MINUTES,
                "periodMaxMinutes": PERIOD_MAX_MINUTES,
            },
            "otDonor": ot_info.get("provenance"),
            "otRate": float(ot_rate),
            "wholeGameFallback": whole_game_info,
            "capEvidenceContractVersion": CAP_EVIDENCE_CONTRACT_VERSION,
            "capAdjustmentStatus": cap_record["authorityStatus"],
            "capAuthorityStatus": cap_record["authorityStatus"],
            "authoritativeCapApplied": bool(cap_authoritative),
            "diagnosticOnlyCapAdjustment": bool(
                cap_applied and not cap_authoritative),
            "consumedCapIdentity": copy.deepcopy(
                cap_record.get("consumedCapIdentity")),
            "documentedCap": _json_safe(cap_record),
            "periodShape": period_summary,
            "rngSequence": [
                "regulation_or_whole_game_uniforms",
                "overtime_indicator_uniforms",
                "overtime_pool_choices_when_positive",
                *extra_rng_stages,
            ],
            "assumption": (
                "play-conditioned exposure conditional on a positive-minute "
                "appearance; official Doubtful/Out status zero is handled outside "
                "this module and never replaced by these draws"),
        }
        fixture = {
            "contractVersion": mr.EXPOSURE_CONTRACT_VERSION,
            "fixtureVersion": EXPOSURE_FIXTURE_VERSION,
            "caseId": case_id,
            "outcomeId": outcome_id,
            "playerId": player_id,
            "gameId": game_id,
            "origin": origin,
            "seed": int(seed),
            "drawCount": int(n),
            "gameMinutes": [float(x) for x in game],
            "regulationMinutes": [float(x) for x in regulation],
            "overtimeMinutes": [float(x) for x in overtime],
            "scenarioIds": scenario_ids,
            "fallbackFlags": fallback_flags,
            "sourceFlags": source_flags,
            "periodProfiles": ([[float(v) for v in row] for row in profiles]
                               if profiles is not None else None),
            "rng": {
                "algorithm": "numpy.random.Generator(PCG64)",
                "seed": int(seed),
                "stream": EXPOSURE_RNG_STREAM,
                "deterministic": True,
            },
            "provenance": _json_safe(provenance),
        }
        validate_minutes_exposure(fixture, expected_draw_count=n)
        return fixture

    def _forecast_basis_label(self, provenance):
        fallback_reason = provenance.get("fallbackReason")
        if not self.fitted:
            return "fallback_unfitted_candidate_static_prior"
        if fallback_reason == "all_missing_features_pooled_fallback":
            return "fallback_missing_features_pooled_quantiles"
        if self.target_mode != "verified_regulation_minutes":
            return "fallback_whole_game_minutes"
        return f"play_conditioned_{self.sourceName}_regulation"

    def predict(self, case, draw_count=320, seed=None, scoring_weights=None,
                metadata=None, *, cap_events=None, known_caps=None,
                cap_authority_mode="auto"):
        """Return the common named output with shared minute draws/exposure."""
        include_profiles = True
        if isinstance(metadata, dict) and "include_period_profiles" in metadata:
            include_profiles = bool(metadata.get("include_period_profiles"))
        try:
            fixture = self.predict_exposure(
                case, draw_count=draw_count, seed=seed,
                cap_events=cap_events, known_caps=known_caps,
                cap_authority_mode=cap_authority_mode,
                include_period_profiles=include_profiles, metadata=metadata)
        except mr.ConsumerEvidenceError as error:
            seed_value = seed if seed is not None else (
                case.get("seed", 0) if isinstance(case, dict) else 0)
            return self._excluded_minutes_output(
                case if isinstance(case, dict) else {}, draw_count, seed_value, error)
        provenance = fixture.get("provenance") or {}
        fallback_used = bool(provenance.get("fallbackUsed"))
        forecast_basis = self._forecast_basis_label(provenance)
        case_coverage = case.get("coverage") if isinstance(case.get("coverage"), dict) else {}
        reasons = []
        if fallback_used:
            reasons.append(str(provenance.get("fallbackReason")
                               or "explicit_candidate_fallback"))
        if not self.fitted:
            reasons.append("candidate_unfitted")
        if self.dataset_fallback and self.fitted:
            reasons.append(str(self.fallback_reason or "dataset_whole_game_fallback"))
        coverage = {
            "status": "fallback" if fallback_used else "usable",
            "reasons": sorted(set(reasons)),
            "candidateFallback": bool(fallback_used),
            "datasetFallback": bool(self.dataset_fallback),
            "targetMode": self.target_mode,
            "fallbackReason": provenance.get("fallbackReason"),
            "caseCoverageStatus": case_coverage.get("status"),
            "usableForPlayedModeling": bool(
                case_coverage.get("usableForPlayedModeling", True)),
            "playConditioned": True,
        }
        minute_draws = {
            "contractVersion": mr.EXPOSURE_CONTRACT_VERSION,
            "drawCount": fixture["drawCount"],
            "scenarioIds": fixture["scenarioIds"],
            "gameMinutes": fixture["gameMinutes"],
            "regulationMinutes": fixture["regulationMinutes"],
            "overtimeMinutes": fixture["overtimeMinutes"],
            "periodProfiles": fixture["periodProfiles"],
            "fallbackFlags": fixture["fallbackFlags"],
            "sourceFlags": fixture["sourceFlags"],
            "provenance": provenance,
        }
        source_versions = {
            "moduleVersion": MODULE_VERSION,
            "candidateVersion": self.candidateVersion,
            "featureVersion": self.feature_version,
            "targetContractVersion": TARGET_CONTRACT_VERSION,
            "exposureContractVersion": mr.EXPOSURE_CONTRACT_VERSION,
            "scoringVersion": case.get("scoringVersion"),
        }
        return {
            "outputContractVersion": "part2-task4-minutes-output-1",
            "candidateId": self.candidateId,
            "candidateVersion": self.candidateVersion,
            "league": str(case.get("league") or ""),
            "scoringVersion": str(case.get("scoringVersion") or ""),
            "featureVersion": str(case.get("featureVersion")
                                  or self.feature_version),
            "origin": fixture["origin"],
            "gameId": fixture["gameId"],
            "playerId": fixture["playerId"],
            "caseId": fixture["caseId"],
            "outcomeId": fixture["outcomeId"],
            "forecastBasis": forecast_basis,
            "coverage": coverage,
            "trainingCutoff": str(self.training_cutoff or "unfitted"),
            "fitManifest": (copy.deepcopy(self.fit_manifest)
                            if isinstance(self.fit_manifest, dict) else None),
            "sourceVersions": source_versions,
            "seed": fixture["seed"],
            "drawCount": fixture["drawCount"],
            "fallback": bool(fallback_used),
            "minutesDraws": minute_draws,
            "minute_draws": minute_draws,
            "exposure": fixture,
        }


class MinutesBoostedCandidate(MinutesDistributionCandidate):
    """Quantile-gradient-boosted regulation-minutes distribution head."""

    candidateId = CANDIDATE_ID
    candidateVersion = CANDIDATE_VERSION
    sourceName = "boosted_minutes"

    def __init__(self, *, quantiles=DEFAULT_QUANTILES, feature_columns=None,
                 hgb_settings=None, learning_rate=None, max_iter=None,
                 max_leaf_nodes=None, min_samples_leaf=None,
                 l2_regularization=None, random_state=None,
                 early_stopping=None, **kwargs):
        super().__init__(quantiles=quantiles, feature_columns=feature_columns,
                         **kwargs)
        settings = dict(HGB_BASE_SETTINGS)
        for key, value in dict(hgb_settings or {}).items():
            if key in settings and value is not None:
                settings[key] = value
        for key, value in (("learning_rate", learning_rate),
                           ("max_iter", max_iter),
                           ("max_leaf_nodes", max_leaf_nodes),
                           ("min_samples_leaf", min_samples_leaf),
                           ("l2_regularization", l2_regularization),
                           ("random_state", random_state),
                           ("early_stopping", early_stopping)):
            if value is not None:
                settings[key] = value
        self.hgb_settings = settings
        self.head = None

    def fit(self, training_cases, training_outcomes, *, case_weights=None,
            feature_columns=None, scoring_weights=None, training_cutoff=None,
            metadata=None):
        if not isinstance(training_cases, (list, tuple)):
            training_cases = list(training_cases or ())
        if feature_columns is not None:
            self.feature_columns = _resolve_requested_feature_columns(feature_columns)
        target_mode = self._explicit_target_mode
        fallback_reason = self._explicit_fallback_reason
        if isinstance(metadata, dict) and isinstance(metadata.get("targetSummary"), dict):
            summary = metadata["targetSummary"]
            if summary.get("targetMode") in ("verified_regulation_minutes",
                                              "whole_game_minutes_fallback"):
                target_mode = summary["targetMode"]
            if summary.get("datasetFallbackReason"):
                fallback_reason = summary["datasetFallbackReason"]
        collected = _collect_training_rows(
            training_cases, training_outcomes, self.feature_columns,
            case_weights=case_weights,
            coverage_threshold=self.coverage_threshold,
            minimum_rows=self.minimum_rows,
            target_mode=target_mode, fallback_reason=fallback_reason)
        if len(collected["rowTargets"]) == 0:
            raise ValueError("no eligible played positive-minute training rows")
        X = _build_case_feature_matrix(collected["rowCases"], self.feature_columns)
        y = collected["rowTargets"]
        weights = collected["rowWeights"]
        fitted = fit_quantile_estimators(
            X, y, weights, quantiles=self.quantiles, **self.hgb_settings)
        self.head = QuantileHead.from_fitted(
            fitted, feature_columns=self.feature_columns)
        stratum_codes = {}
        if collected["targetMode"] == "verified_regulation_minutes":
            ot_arrays = _build_ot_donor_arrays(collected["outcomeInfo"],
                                               stratum_codes=stratum_codes)
        else:
            ot_arrays = _empty_ot_arrays()
        period_shapes = _build_period_shapes(collected["outcomeInfo"],
                                             stratum_codes=stratum_codes)
        donor_arrays = _build_minutes_donor_arrays(collected["outcomeInfo"],
                                                   stratum_codes=stratum_codes)
        self._set_common_state(
            collected, stratum_codes=stratum_codes, ot_arrays=ot_arrays,
            period_shapes=period_shapes, donor_arrays=donor_arrays,
            training_cutoff=training_cutoff, metadata=metadata)
        self.training_summary["featureColumnCount"] = len(self.feature_columns)
        self.training_summary["featureLevel"] = (
            FEATURE_LEVEL if tuple(self.feature_columns) == tuple(DEFAULT_FEATURE_COLUMNS)
            else "explicit_subset")
        self.training_summary["headSettings"] = dict(self.hgb_settings)
        self.training_summary["quantiles"] = [float(q) for q in self.quantiles]
        return self

    def _predict_quantiles(self, case):
        row = _case_feature_row(case, self.feature_columns)
        finite_count = int(np.isfinite(row).sum())
        if finite_count == 0:
            return {
                "rawQuantiles": self._pooled_quantiles().copy(),
                "fallback": True,
                "fallbackReason": "all_missing_features_pooled_fallback",
                "sourceLabel": "all_missing_features_pooled_fallback",
                "featureFiniteCount": 0,
            }
        raw = np.asarray(self.head.predict_raw(row.reshape(1, -1))[0], dtype=float)
        if self.dataset_fallback:
            return {
                "rawQuantiles": raw,
                "fallback": True,
                "fallbackReason": self.fallback_reason or "whole_game_minutes_fallback",
                "sourceLabel": "whole_game_minutes_fallback",
                "featureFiniteCount": finite_count,
            }
        return {
            "rawQuantiles": raw,
            "fallback": False,
            "fallbackReason": None,
            "sourceLabel": "boosted_minutes_regulation_head",
            "featureFiniteCount": finite_count,
        }


class RoleAverageRegressionCandidate(MinutesDistributionCandidate):
    """Simple closed-form ridge role-average regression with residual quantiles."""

    candidateId = "minutes_role_average_regression"
    candidateVersion = "part2-task4-minutes-comparator-1"
    sourceName = "role_average_regression"
    RIDGE_PENALTY = 1.0

    def __init__(self, *, quantiles=DEFAULT_QUANTILES, feature_columns=None,
                 **kwargs):
        super().__init__(quantiles=quantiles, feature_columns=feature_columns,
                         **kwargs)
        self.role_feature_names = ()
        self.role_model = None

    def fit(self, training_cases, training_outcomes, *, case_weights=None,
            feature_columns=None, scoring_weights=None, training_cutoff=None,
            metadata=None):
        if not isinstance(training_cases, (list, tuple)):
            training_cases = list(training_cases or ())
        if feature_columns is not None:
            self.feature_columns = _resolve_requested_feature_columns(feature_columns)
        target_mode = self._explicit_target_mode
        fallback_reason = self._explicit_fallback_reason
        if isinstance(metadata, dict) and isinstance(metadata.get("targetSummary"), dict):
            summary = metadata["targetSummary"]
            if summary.get("targetMode") in ("verified_regulation_minutes",
                                              "whole_game_minutes_fallback"):
                target_mode = summary["targetMode"]
            if summary.get("datasetFallbackReason"):
                fallback_reason = summary["datasetFallbackReason"]
        collected = _collect_training_rows(
            training_cases, training_outcomes, self.feature_columns,
            case_weights=case_weights,
            coverage_threshold=self.coverage_threshold,
            minimum_rows=self.minimum_rows,
            target_mode=target_mode, fallback_reason=fallback_reason)
        if len(collected["rowTargets"]) == 0:
            raise ValueError("no eligible played positive-minute training rows")
        self.role_feature_names = tuple(
            name for name in ROLE_AVERAGE_FEATURES
            if name in self.feature_columns)
        if not self.role_feature_names:
            self.role_feature_names = tuple(self.feature_columns[:min(10, len(self.feature_columns))])
        X = _build_case_feature_matrix(collected["rowCases"],
                                       self.role_feature_names)
        y = collected["rowTargets"]
        weights = collected["rowWeights"]
        medians = []
        for column in range(X.shape[1]):
            column_values = X[:, column]
            finite = column_values[np.isfinite(column_values)]
            medians.append(float(np.median(finite)) if finite.size else 0.0)
        medians = np.asarray(medians, dtype=float)
        X_imputed = np.where(np.isfinite(X), X, medians[None, :])
        means = X_imputed.mean(axis=0)
        stds = X_imputed.std(axis=0)
        stds = np.where((~np.isfinite(stds)) | (stds < 1e-6), 1.0, stds)
        Z = (X_imputed - means) / stds
        A = np.column_stack([np.ones(len(y), dtype=float), Z])
        sqrt_w = np.sqrt(weights)
        Aw = A * sqrt_w[:, None]
        yw = y * sqrt_w
        penalty = np.eye(A.shape[1], dtype=float) * float(self.RIDGE_PENALTY)
        penalty[0, 0] = 0.0
        normal = Aw.T @ Aw + penalty
        rhs = Aw.T @ yw
        try:
            beta = np.linalg.solve(normal, rhs)
        except np.linalg.LinAlgError:
            beta = np.linalg.lstsq(normal, rhs, rcond=None)[0]
        prediction = A @ beta
        residuals = y - prediction
        offsets = _weighted_quantile(residuals, weights, self.quantiles)
        if not np.all(np.isfinite(offsets)):
            offsets = np.zeros(len(self.quantiles), dtype=float)
        self.role_model = {
            "featureNames": list(self.role_feature_names),
            "medians": [float(x) for x in medians],
            "means": [float(x) for x in means],
            "stds": [float(x) for x in stds],
            "coefficients": [float(x) for x in beta[1:]],
            "intercept": float(beta[0]),
            "residualQuantileOffsets": [float(x) for x in offsets],
            "ridgePenalty": float(self.RIDGE_PENALTY),
            "fitTargetMode": collected["targetMode"],
            "closedFormClosedRidge": True,
            "trainingRows": int(len(y)),
        }
        stratum_codes = {}
        if collected["targetMode"] == "verified_regulation_minutes":
            ot_arrays = _build_ot_donor_arrays(collected["outcomeInfo"],
                                               stratum_codes=stratum_codes)
        else:
            ot_arrays = _empty_ot_arrays()
        period_shapes = _build_period_shapes(collected["outcomeInfo"],
                                             stratum_codes=stratum_codes)
        donor_arrays = _build_minutes_donor_arrays(collected["outcomeInfo"],
                                                   stratum_codes=stratum_codes)
        self._set_common_state(
            collected, stratum_codes=stratum_codes, ot_arrays=ot_arrays,
            period_shapes=period_shapes, donor_arrays=donor_arrays,
            training_cutoff=training_cutoff, metadata=metadata)
        return self

    def _predict_quantiles(self, case):
        row = _case_feature_row(case, self.role_feature_names)
        finite_count = int(np.isfinite(row).sum())
        if finite_count == 0:
            return {
                "rawQuantiles": self._pooled_quantiles().copy(),
                "fallback": True,
                "fallbackReason": "all_missing_features_pooled_fallback",
                "sourceLabel": "all_missing_features_pooled_fallback",
                "featureFiniteCount": 0,
            }
        model = self.role_model
        X = np.asarray(row, dtype=float)
        medians = np.asarray(model["medians"], dtype=float)
        X = np.where(np.isfinite(X), X, medians)
        means = np.asarray(model["means"], dtype=float)
        stds = np.asarray(model["stds"], dtype=float)
        Z = (X - means) / stds
        point = float(model["intercept"]) + float(np.dot(model["coefficients"], Z))
        raw = point + np.asarray(model["residualQuantileOffsets"], dtype=float)
        if self.dataset_fallback:
            return {
                "rawQuantiles": raw,
                "fallback": True,
                "fallbackReason": self.fallback_reason or "whole_game_minutes_fallback",
                "sourceLabel": "whole_game_minutes_fallback_role_average",
                "featureFiniteCount": finite_count,
            }
        return {
            "rawQuantiles": raw,
            "fallback": False,
            "fallbackReason": None,
            "sourceLabel": "role_average_regression",
            "featureFiniteCount": finite_count,
        }


class CurrentMinutesDonorCandidate(MinutesDistributionCandidate):
    """Current/historical minutes donor model with recency-weighted sampling.

    Donor rows are strictly earlier played outcomes in the same pregame
    role/minutes stratum, weighted by a 45-day recency half-life relative to
    the case origin date.  No same-day or future outcome is sampled.
    """

    candidateId = "minutes_current_minutes_donor"
    candidateVersion = "part2-task4-minutes-comparator-1"
    sourceName = "historical_minutes_donor"
    RECENCY_HALF_LIFE_DAYS = DONOR_RECENCY_HALF_LIFE_DAYS

    def fit(self, training_cases, training_outcomes, *, case_weights=None,
            feature_columns=None, scoring_weights=None, training_cutoff=None,
            metadata=None):
        if not isinstance(training_cases, (list, tuple)):
            training_cases = list(training_cases or ())
        if feature_columns is not None:
            self.feature_columns = _resolve_requested_feature_columns(feature_columns)
        target_mode = self._explicit_target_mode
        fallback_reason = self._explicit_fallback_reason
        if isinstance(metadata, dict) and isinstance(metadata.get("targetSummary"), dict):
            summary = metadata["targetSummary"]
            if summary.get("targetMode") in ("verified_regulation_minutes",
                                              "whole_game_minutes_fallback"):
                target_mode = summary["targetMode"]
            if summary.get("datasetFallbackReason"):
                fallback_reason = summary["datasetFallbackReason"]
        collected = _collect_training_rows(
            training_cases, training_outcomes, self.feature_columns,
            case_weights=case_weights,
            coverage_threshold=self.coverage_threshold,
            minimum_rows=self.minimum_rows,
            target_mode=target_mode, fallback_reason=fallback_reason)
        if len(collected["rowTargets"]) == 0:
            raise ValueError("no eligible played positive-minute training rows")
        stratum_codes = {}
        if collected["targetMode"] == "verified_regulation_minutes":
            ot_arrays = _build_ot_donor_arrays(collected["outcomeInfo"],
                                               stratum_codes=stratum_codes)
        else:
            ot_arrays = _empty_ot_arrays()
        period_shapes = _build_period_shapes(collected["outcomeInfo"],
                                             stratum_codes=stratum_codes)
        donor_arrays = _build_minutes_donor_arrays(collected["outcomeInfo"],
                                                   stratum_codes=stratum_codes)
        self._set_common_state(
            collected, stratum_codes=stratum_codes, ot_arrays=ot_arrays,
            period_shapes=period_shapes, donor_arrays=donor_arrays,
            training_cutoff=training_cutoff, metadata=metadata)
        self.donor_model_metadata = {
            "recencyHalfLifeDays": float(self.RECENCY_HALF_LIFE_DAYS),
            "stratumDefinition": "roleBucket|pregame minutes tier (low<16, mid16-28, high>=28)",
            "strictlyEarlierRule": "donor targetDate < case origin UTC date",
            "fitTargetMode": collected["targetMode"],
            "donorRowCount": int(donor_arrays.get("rowCount", 0)),
            "trainingRows": int(len(collected["rowTargets"])),
        }
        return self

    def _sampled_quantile_base(self, quantiles, rng, n, upper, *,
                               source_label, fallback, fallback_reason,
                               diagnostics=None):
        sorted_q = np.sort(np.clip(np.asarray(quantiles, dtype=float),
                                   MIN_POSITIVE_MINUTES, upper))
        probabilities = np.asarray(self.quantiles, dtype=float)
        uniforms = rng.random(n)
        draws = np.clip(np.interp(uniforms, probabilities, sorted_q),
                        MIN_POSITIVE_MINUTES, upper)
        basis = ("verified_regulation"
                 if self.target_mode == "verified_regulation_minutes"
                 else "whole_game_limit")
        diagnostics = dict(diagnostics or {})
        diagnostics.update({
            "rawQuantiles": [float(x) for x in sorted_q],
            "monotoneClampedQuantiles": [float(x) for x in sorted_q],
            "crossingCount": 0,
            "monotoneRearranged": True,
            "tailApproximation": "flat_hold_outside_quantile_grid",
            "bounds": {"minPositiveMinutes": MIN_POSITIVE_MINUTES,
                       "upperMinutes": float(upper)},
        })
        return {
            "basis": basis,
            "base": draws,
            "fallbackUsed": bool(fallback),
            "fallbackReason": fallback_reason,
            "sourceLabel": source_label,
            "quantileDiagnostics": diagnostics,
        }

    def _draw_base_minutes(self, case, rng, n, metadata=None):
        if not self.fitted:
            return super()._draw_base_minutes(case, rng, n, metadata=metadata)
        upper = (REGULATION_MAX_MINUTES
                 if self.target_mode == "verified_regulation_minutes"
                 else MAX_WHOLE_GAME_FALLBACK_MINUTES)
        stratum_key = _case_stratum_key(case)
        code = self.stratum_codes.get(stratum_key)
        origin_ordinal = _case_origin_date_ordinal(case)
        arrays = self.donor_arrays
        row_count = int(arrays.get("rowCount", 0))
        if code is None or origin_ordinal is None or row_count == 0:
            reason = ("donor_origin_missing_pooled_fallback"
                      if origin_ordinal is None
                      else "no_earlier_minutes_donors_pooled_fallback")
            return self._sampled_quantile_base(
                self._pooled_quantiles(), rng, n, upper,
                source_label="historical_minutes_donor_pooled_fallback",
                fallback=True, fallback_reason=reason,
                diagnostics={"source": "pooled_training_quantile_fallback",
                             "stratKey": stratum_key})
        offsets = arrays["stratumOffsets"]
        start = int(offsets[code])
        end = int(offsets[code + 1])
        dates = arrays["dateOrdinal"][start:end]
        count = int(np.searchsorted(dates, int(origin_ordinal), side="left"))
        if count <= 0:
            return self._sampled_quantile_base(
                self._pooled_quantiles(), rng, n, upper,
                source_label="historical_minutes_donor_pooled_fallback",
                fallback=True, fallback_reason="no_earlier_minutes_donors",
                diagnostics={"source": "pooled_training_quantile_fallback",
                             "stratumKey": stratum_key,
                             "donorEarlierStrict": True,
                             "donorCandidateCount": 0})
        donor_dates = dates[:count].astype(float)
        targets = arrays["target"][start:start + count].astype(float)
        weights = arrays["weight"][start:start + count].astype(float)
        ages = float(origin_ordinal) - donor_dates
        recency = 0.5 ** (ages / float(self.RECENCY_HALF_LIFE_DAYS))
        sample_weights = weights * recency
        sample_weights = np.where(np.isfinite(sample_weights)
                                  & (sample_weights > 0), sample_weights, 0.0)
        if sample_weights.sum() <= 0:
            sample_weights = np.ones(count, dtype=float)
        probabilities = sample_weights / sample_weights.sum()
        indices = rng.choice(count, size=n, replace=True, p=probabilities)
        draws = np.clip(targets[indices], MIN_POSITIVE_MINUTES, upper)
        fallback_used = bool(self.dataset_fallback)
        reason = (self.fallback_reason or "whole_game_minutes_fallback"
                  if fallback_used else None)
        source_label = ("whole_game_minutes_fallback_historical_donor"
                        if fallback_used else "historical_minutes_donor")
        diagnostics = {
            "featureFiniteCount": None,
            "rawQuantiles": None,
            "crossingCount": 0,
            "monotoneRearranged": False,
            "tailApproximation": "not_applicable_empirical_donor_sampling",
            "source": source_label,
            "donorStratumKey": stratum_key,
            "donorCandidateCount": int(count),
            "donorEarlierStrict": True,
            "donorOriginDate": date.fromordinal(int(origin_ordinal)).isoformat(),
            "recencyHalfLifeDays": float(self.RECENCY_HALF_LIFE_DAYS),
            "bounds": {"minPositiveMinutes": MIN_POSITIVE_MINUTES,
                       "upperMinutes": float(upper)},
            "directEmpiricalDonorDraws": True,
        }
        return {
            "basis": ("verified_regulation"
                      if self.target_mode == "verified_regulation_minutes"
                      else "whole_game_limit"),
            "base": draws,
            "fallbackUsed": fallback_used,
            "fallbackReason": reason,
            "sourceLabel": source_label,
            "quantileDiagnostics": diagnostics,
        }


class BaselineRoleStateCandidate(MinutesDistributionCandidate):
    """Standalone baseline role-state HMM prediction comparator."""

    candidateId = "minutes_baseline_role_state"
    candidateVersion = "part2-task4-minutes-comparator-1"
    sourceName = "baseline_role_state"

    def fit(self, training_cases, training_outcomes, *, case_weights=None,
            feature_columns=None, scoring_weights=None, training_cutoff=None,
            metadata=None):
        if not isinstance(training_cases, (list, tuple)):
            training_cases = list(training_cases or ())
        if feature_columns is not None:
            self.feature_columns = _resolve_requested_feature_columns(feature_columns)
        target_mode = self._explicit_target_mode
        fallback_reason = self._explicit_fallback_reason
        if isinstance(metadata, dict) and isinstance(metadata.get("targetSummary"), dict):
            summary = metadata["targetSummary"]
            if summary.get("targetMode") in ("verified_regulation_minutes",
                                              "whole_game_minutes_fallback"):
                target_mode = summary["targetMode"]
            if summary.get("datasetFallbackReason"):
                fallback_reason = summary["datasetFallbackReason"]
        collected = _collect_training_rows(
            training_cases, training_outcomes, self.feature_columns,
            case_weights=case_weights,
            coverage_threshold=self.coverage_threshold,
            minimum_rows=self.minimum_rows,
            target_mode=target_mode, fallback_reason=fallback_reason)
        if len(collected["rowTargets"]) == 0:
            raise ValueError("no eligible played positive-minute training rows")
        stratum_codes = {}
        if collected["targetMode"] == "verified_regulation_minutes":
            ot_arrays = _build_ot_donor_arrays(collected["outcomeInfo"],
                                               stratum_codes=stratum_codes)
        else:
            ot_arrays = _empty_ot_arrays()
        period_shapes = _build_period_shapes(collected["outcomeInfo"],
                                             stratum_codes=stratum_codes)
        donor_arrays = _build_minutes_donor_arrays(collected["outcomeInfo"],
                                                   stratum_codes=stratum_codes)
        self._set_common_state(
            collected, stratum_codes=stratum_codes, ot_arrays=ot_arrays,
            period_shapes=period_shapes, donor_arrays=donor_arrays,
            training_cutoff=training_cutoff, metadata=metadata)
        self.baseline_model_metadata = {
            "source": "HMM role-state predictive quantiles as standalone comparator",
            "featureColumnsUsed": ["hmm_predictive_p10", "hmm_predictive_p50",
                                   "hmm_predictive_p90", "hmm_expected_minutes",
                                   "hist_minutes_std_l8"],
            "trainingRows": int(len(collected["rowTargets"])),
        }
        return self

    @staticmethod
    def _feature_values(case, names):
        features = case.get("features")
        if not isinstance(features, (list, tuple, np.ndarray)):
            return [None] * len(names)
        result = []
        for name in names:
            index = mf.FEATURE_INDEX.get(name)
            if index is None or index >= len(features):
                result.append(None)
                continue
            result.append(_finite_number(features[index]))
        return result

    def _predict_quantiles(self, case):
        probs = np.asarray(self.quantiles, dtype=float)
        p10, p50, p90, expected, hist_std = self._feature_values(
            case, ["hmm_predictive_p10", "hmm_predictive_p50",
                   "hmm_predictive_p90", "hmm_expected_minutes",
                   "hist_minutes_std_l8"])
        finite_count = sum(1 for value in (p10, p50, p90, expected, hist_std)
                           if value is not None)
        raw = None
        source = None
        if p10 is not None and p50 is not None and p90 is not None and p50 > 0:
            low, mid, high = sorted((float(p10), float(p50), float(p90)))
            raw = np.interp(probs, [0.10, 0.50, 0.90], [low, mid, high])
            source = "baseline_role_state_hmm_quantiles"
        elif expected is not None and expected > 0:
            spread = (float(hist_std) if hist_std is not None and hist_std > 0
                      else max(1.0, 0.35 * float(expected)))
            low, mid, high = (max(MIN_POSITIVE_MINUTES, float(expected) - 1.2816 * spread),
                              float(expected),
                              float(expected) + 1.2816 * spread)
            raw = np.interp(probs, [0.10, 0.50, 0.90], [low, mid, high])
            source = "baseline_role_state_hmm_moments"
        else:
            ew, l8, l3, std8 = self._feature_values(
                case, ["ew_minutes_mean", "hist_minutes_mean_l8",
                       "hist_minutes_mean_l3", "hist_minutes_std_l8"])
            mean = next((float(x) for x in (ew, l8, l3)
                         if x is not None and x > 0), None)
            if mean is not None:
                spread = (float(std8) if std8 is not None and std8 > 0
                          else max(1.0, 0.35 * mean))
                from statistics import NormalDist
                normal = NormalDist()
                z = np.asarray([normal.inv_cdf(float(q)) for q in probs])
                raw = np.maximum(MIN_POSITIVE_MINUTES, mean + z * spread)
                raw = np.clip(raw, MIN_POSITIVE_MINUTES, REGULATION_MAX_MINUTES)
                source = "baseline_role_state_history_moments"
            else:
                raw = self._pooled_quantiles().copy()
                source = "all_missing_features_pooled_fallback"
                return {
                    "rawQuantiles": raw,
                    "fallback": True,
                    "fallbackReason": "all_missing_features_pooled_fallback",
                    "sourceLabel": source,
                    "featureFiniteCount": finite_count,
                }
        if self.dataset_fallback:
            return {
                "rawQuantiles": np.asarray(raw, dtype=float),
                "fallback": True,
                "fallbackReason": self.fallback_reason or "whole_game_minutes_fallback",
                "sourceLabel": "whole_game_minutes_fallback_baseline_role_state",
                "featureFiniteCount": finite_count,
            }
        return {
            "rawQuantiles": np.asarray(raw, dtype=float),
            "fallback": False,
            "fallbackReason": None,
            "sourceLabel": source,
            "featureFiniteCount": finite_count,
        }


def comparator_candidates(quantiles=DEFAULT_QUANTILES, **common_kwargs):
    """Construct fresh in-memory comparator candidates."""
    return {
        "role_average_regression": RoleAverageRegressionCandidate(
            quantiles=quantiles, **common_kwargs),
        "current_minutes_donor": CurrentMinutesDonorCandidate(
            quantiles=quantiles, **common_kwargs),
        "baseline_role_state": BaselineRoleStateCandidate(
            quantiles=quantiles, **common_kwargs),
    }


def fit_minutes_models(training_cases, training_outcomes, *, case_weights=None,
                       feature_columns=None, scoring_weights=None,
                       training_cutoff=None, metadata=None,
                       quantiles=DEFAULT_QUANTILES, hgb_settings=None,
                       include_comparators=True):
    """Fit the boosted head and optional comparators on the same training rows."""
    head = MinutesBoostedCandidate(
        quantiles=quantiles, feature_columns=feature_columns,
        hgb_settings=hgb_settings)
    head.fit(training_cases, training_outcomes, case_weights=case_weights,
             feature_columns=feature_columns, scoring_weights=scoring_weights,
             training_cutoff=training_cutoff, metadata=metadata)
    result = {"boosted_minutes_distribution_head": head}
    if include_comparators:
        comparators = comparator_candidates(
            quantiles=quantiles, feature_columns=feature_columns)
        for name, candidate in comparators.items():
            candidate.fit(training_cases, training_outcomes,
                          case_weights=case_weights,
                          feature_columns=feature_columns,
                          scoring_weights=scoring_weights,
                          training_cutoff=training_cutoff, metadata=metadata)
            result[name] = candidate
    return result


# ---------------------------------------------------------------------------
# Compact artifact serialization (flattened tree nodes + donor arrays)
def _ot_donor_arrays_for_serialization(candidate):
    donor = candidate.ot_donor or _empty_ot_arrays()
    return {
        "otDateOrdinal": np.asarray(donor.get("dateOrdinal", []), dtype=np.int32),
        "otStratumCode": np.asarray(donor.get("stratumCode", []), dtype=np.int16),
        "otGames": np.asarray(donor.get("games", []), dtype=np.int32),
        "otGamesWithOt": np.asarray(donor.get("gamesWithOt", []), dtype=np.int32),
        "otPositiveOffsets": np.asarray(donor.get("positiveOffsets", [0]), dtype=np.int32),
        "otPositiveValues": np.asarray(donor.get("positiveValues", []), dtype=np.float64),
    }


def _donor_arrays_for_serialization(candidate):
    donor = candidate.donor_arrays or _empty_donor_arrays(len(candidate.stratum_keys))
    return {
        "donorDateOrdinal": np.asarray(donor.get("dateOrdinal", []), dtype=np.int32),
        "donorStratumCode": np.asarray(donor.get("stratumCode", []), dtype=np.int16),
        "donorTarget": np.asarray(donor.get("target", []), dtype=np.float32),
        "donorWeight": np.asarray(donor.get("weight", []), dtype=np.float32),
        "donorStratumOffsets": np.asarray(donor.get("stratumOffsets",
                                                    [0] * (len(candidate.stratum_keys) + 1)),
                                           dtype=np.int32),
    }


def serialize_minutes_head(candidate):
    """Serialize a fitted :class:`MinutesBoostedCandidate` to payload + arrays."""
    if not isinstance(candidate, MinutesBoostedCandidate) or not candidate.fitted:
        raise ValueError("serialize_minutes_head requires a fitted MinutesBoostedCandidate")
    if not isinstance(candidate.fit_manifest, dict):
        raise mr.ConsumerEvidenceError(
            "missing_fit_evidence",
            "minutes artifact requires a point-in-time fit manifest")
    head_payload, head_arrays = serialize_quantile_head(candidate.head)
    payload = {
        "moduleVersion": MODULE_VERSION,
        "capEvidenceContractVersion": CAP_EVIDENCE_CONTRACT_VERSION,
        "capEvidencePolicy": cap_evidence_policy(),
        "candidateId": candidate.candidateId,
        "candidateVersion": candidate.candidateVersion,
        "outputContractVersion": "part2-task4-minutes-output-1",
        "targetContractVersion": TARGET_CONTRACT_VERSION,
        "exposureContractVersion": mr.EXPOSURE_CONTRACT_VERSION,
        "exposureFixtureVersion": EXPOSURE_FIXTURE_VERSION,
        "fixtureVersion": "part2-task4-minutes-fixture-1",
        "quantiles": [float(q) for q in candidate.quantiles],
        "tuningQuantiles": [float(q) for q in TUNING_QUANTILES],
        "featureLevel": (FEATURE_LEVEL
                         if tuple(candidate.feature_columns) == tuple(DEFAULT_FEATURE_COLUMNS)
                         else "explicit_subset"),
        "featureColumns": list(candidate.feature_columns),
        "hgbSettings": _json_safe(dict(candidate.hgb_settings)),
        "coverageThreshold": float(candidate.coverage_threshold),
        "minimumRows": int(candidate.minimum_rows),
        "defaultOtRate": float(candidate.default_ot_rate),
        "defaultOtPool": [float(x) for x in candidate.default_ot_pool],
        "otShrinkagePriorGames": float(candidate.ot_shrinkage_prior_games),
        "otMinStratumGames": int(candidate.ot_min_stratum_games),
        "trainingCutoff": str(candidate.training_cutoff),
        "fitManifest": (copy.deepcopy(candidate.fit_manifest)
                        if isinstance(candidate.fit_manifest, dict) else None),
        "fitManifestSha256": (mr.canonical_sha256(candidate.fit_manifest)
                              if isinstance(candidate.fit_manifest, dict) else None),
        "targetMode": candidate.target_mode,
        "datasetFallback": bool(candidate.dataset_fallback),
        "fallbackReason": candidate.fallback_reason,
        "trainingSummary": _json_safe(candidate.training_summary),
        "fitMetadata": _json_safe(candidate.fit_metadata),
        "tuning": _json_safe(candidate.tuning_info),
        "pooledQuantiles": {
            "probabilities": [float(q) for q in candidate.quantiles],
            "values": [float(x) for x in candidate._pooled_quantiles()],
        },
        "staticFallbackQuantiles": {
            "probabilities": [float(q) for q in DEFAULT_QUANTILES],
            "values": [float(x) for x in UNFITTED_FALLBACK_REGULATION_QUANTILES],
        },
        "quantileHead": head_payload,
        "otDonor": {
            **candidate.ot_donor_metadata,
            "stratumKeys": list(candidate.stratum_keys),
            "arrayPrefixes": ["otDateOrdinal", "otStratumCode", "otGames",
                              "otGamesWithOt", "otPositiveOffsets",
                              "otPositiveValues"],
            "aggregateRule": ("per (targetDate, pregame stratum) counts and sorted "
                              "positive OT minutes from verified training targets; "
                              "origin filtering is applied at inference"),
        },
        "minutesDonor": {
            "recencyHalfLifeDays": float(DONOR_RECENCY_HALF_LIFE_DAYS),
            "rowCount": int((candidate.donor_arrays or {}).get("rowCount", 0)),
            "stratumDefinition": ("roleBucket|pregame minutes tier (low<16, "
                                  "mid16-28, high>=28)"),
            "strictlyEarlierRule": "donor targetDate < case origin UTC date",
            "targetMode": candidate.target_mode,
            "arrayPrefixes": ["donorDateOrdinal", "donorStratumCode",
                              "donorTarget", "donorWeight",
                              "donorStratumOffsets"],
            "note": ("serialized alongside the head for compact comparator / "
                     "handoff evidence; the boosted head itself uses only the "
                     "quantile head and origin-filtered OT donor aggregates"),
        },
        "periodShapes": _json_safe(candidate.period_shapes),
        "sourceVersions": {
            "moduleVersion": MODULE_VERSION,
            "featureVersion": candidate.feature_version,
            "targetContractVersion": TARGET_CONTRACT_VERSION,
            "exposureContractVersion": mr.EXPOSURE_CONTRACT_VERSION,
            "artifactContractVersion": mr.ARTIFACT_CONTRACT_VERSION,
        },
        "seed": HGB_SEED,
        "defaultOt": {"rate": float(candidate.default_ot_rate),
                      "pool": [float(x) for x in candidate.default_ot_pool]},
        "tailApproximation": "flat_hold_outside_quantile_grid",
        "inputsNeverUsed": [
            "target_game_actual_minutes", "target_game_actual_starter",
            "target_game_margin", "future_injury_or_availability", "outcome_box_score",
        ],
        "comparisonPolicy": (
            "experimental/inactive candidate; task 8 evaluates downstream "
            "coherent fantasy outcome; default minutes model unchanged"),
    }
    arrays = dict(head_arrays)
    arrays.update(_ot_donor_arrays_for_serialization(candidate))
    arrays.update(_donor_arrays_for_serialization(candidate))
    payload = _json_safe(payload)
    return payload, arrays


def save_minutes_artifact(path, candidate, *, scoring_version=None):
    payload, arrays = serialize_minutes_head(candidate)
    source_versions = payload.get("sourceVersions") or {}
    manifest = mr.save_artifact(
        path, payload, candidate_id=candidate.candidateId,
        candidate_version=candidate.candidateVersion,
        training_cutoff=candidate.training_cutoff,
        fit_manifest=copy.deepcopy(candidate.fit_manifest),
        source_versions=source_versions,
        scoring_version=scoring_version, arrays=arrays)
    return {"manifest": manifest, "payload": payload,
            "arrayKeys": sorted(arrays), "arrayCount": len(arrays)}


def _candidate_from_payload(payload, arrays, manifest=None):
    if not isinstance(manifest, dict):
        raise mr.ConsumerEvidenceError(
            "missing_fit_evidence", "minutes artifact missing manifest")
    fit_manifest = manifest.get("fitManifest")
    if not isinstance(fit_manifest, dict):
        fit_manifest = payload.get("fitManifest")
    if not isinstance(fit_manifest, dict):
        raise mr.ConsumerEvidenceError(
            "missing_fit_evidence", "minutes artifact missing required fitManifest")
    if (fit_manifest.get("fitManifestStatus")
            == replay.FIT_MANIFEST_PLACEHOLDER_STATUS
            or replay.is_placeholder_cutoff(fit_manifest.get("fitInformationCutoff"))):
        raise mr.ConsumerEvidenceError(
            "placeholder_artifact",
            "placeholder minutes artifact is rejected for prediction")
    try:
        validated_fit = replay.validate_fit_manifest(
            fit_manifest, context="minutes artifact fitManifest")
    except ValueError as error:
        raise mr.ConsumerEvidenceError(
            mr.classify_consumer_evidence_error(error), str(error),
            validatorError=str(error)) from error
    if payload.get("fitManifest") is not None and \
            mr.canonical_sha256(payload["fitManifest"]) != \
            mr.canonical_sha256(validated_fit):
        raise mr.ConsumerEvidenceError(
            "invalid_fit_manifest",
            "minutes payload fitManifest disagrees with manifest fitManifest")
    recorded_cutoff = payload.get("trainingCutoff") or manifest.get("trainingCutoff")
    if replay.is_placeholder_cutoff(recorded_cutoff):
        raise mr.ConsumerEvidenceError(
            "placeholder_cutoff", "minutes artifact trainingCutoff is a placeholder")
    try:
        resolved_cutoff = replay.resolve_cutoff(
            recorded_cutoff, label="minutes artifact trainingCutoff")
    except ValueError as error:
        raise mr.ConsumerEvidenceError(
            "unresolvable_cutoff", str(error)) from error
    if resolved_cutoff["value"] != validated_fit["fitInformationCutoff"]:
        raise mr.ConsumerEvidenceError(
            "invalid_fit_manifest",
            "minutes artifact trainingCutoff disagrees with fitManifest")
    head_payload = payload.get("quantileHead")
    if not isinstance(head_payload, dict):
        raise ValueError("artifact payload missing quantileHead")
    feature_columns = tuple(payload.get("featureColumns") or ())
    if not feature_columns:
        raise ValueError("artifact payload missing featureColumns")
    candidate = MinutesBoostedCandidate(
        quantiles=payload.get("quantiles") or DEFAULT_QUANTILES,
        feature_columns=feature_columns,
        hgb_settings=payload.get("hgbSettings"),
        coverage_threshold=payload.get("coverageThreshold",
                                       REGULATION_COVERAGE_THRESHOLD),
        minimum_rows=payload.get("minimumRows", MIN_REGULATION_ROWS),
        default_ot_rate=payload.get("defaultOtRate", 0.025),
        default_ot_pool=tuple(payload.get("defaultOtPool") or (5.0,)),
        ot_shrinkage_prior_games=payload.get("otShrinkagePriorGames",
                                             OT_SHRINKAGE_PRIOR_GAMES),
        ot_min_stratum_games=payload.get("otMinStratumGames",
                                         OT_MIN_STRATUM_GAMES),
        target_mode=payload.get("targetMode"),
        fallback_reason=payload.get("fallbackReason"),
    )
    candidate.feature_columns = feature_columns
    candidate.head = QuantileHead.from_serialized(
        head_payload, arrays, feature_columns=feature_columns)
    candidate.fitted = True
    candidate.fit_manifest = copy.deepcopy(validated_fit)
    candidate._fit_execution_timestamp = validated_fit.get("executionTimestamp")
    if manifest.get("availableAt") not in (None, ""):
        try:
            candidate._artifact_available_at = replay.canonical_timestamp(
                manifest["availableAt"], label="availableAt")
        except ValueError as error:
            raise mr.ConsumerEvidenceError("invalid_evidence", str(error)) from error
    candidate.training_cutoff = resolved_cutoff["value"]
    candidate.target_mode = payload.get("targetMode") or "verified_regulation_minutes"
    candidate.dataset_fallback = bool(payload.get("datasetFallback"))
    candidate.fallback_reason = payload.get("fallbackReason")
    candidate.training_summary = _json_safe(payload.get("trainingSummary") or {})
    candidate.fit_metadata = _json_safe(payload.get("fitMetadata") or {})
    candidate.tuning_info = payload.get("tuning")
    pooled = payload.get("pooledQuantiles") or {}
    pooled_values = pooled.get("values")
    if isinstance(pooled_values, list) and len(pooled_values) == len(candidate.quantiles):
        candidate.pooled_quantile_values = np.asarray(pooled_values, dtype=float)
    else:
        candidate.pooled_quantile_values = _static_quantiles_for(candidate.quantiles)
    ot_meta = payload.get("otDonor") or {}
    stratum_keys = list(ot_meta.get("stratumKeys") or [])
    candidate.stratum_keys = stratum_keys
    candidate.stratum_codes = {key: index for index, key in enumerate(stratum_keys)}
    ot_arrays = {
        "dateOrdinal": np.asarray(arrays.get("otDateOrdinal", []), dtype=np.int32),
        "stratumCode": np.asarray(arrays.get("otStratumCode", []), dtype=np.int16),
        "games": np.asarray(arrays.get("otGames", []), dtype=np.int32),
        "gamesWithOt": np.asarray(arrays.get("otGamesWithOt", []), dtype=np.int32),
        "positiveOffsets": np.asarray(arrays.get("otPositiveOffsets", [0]),
                                      dtype=np.int32),
        "positiveValues": np.asarray(arrays.get("otPositiveValues", []),
                                     dtype=np.float64),
    }
    ot_arrays["aggregateRows"] = int(len(ot_arrays["dateOrdinal"]))
    ot_arrays["gamesTotal"] = int(ot_arrays["games"].sum()) if len(ot_arrays["games"]) else 0
    ot_arrays["gamesWithOtTotal"] = (int(ot_arrays["gamesWithOt"].sum())
                                     if len(ot_arrays["gamesWithOt"]) else 0)
    ot_arrays["positiveOtValues"] = int(len(ot_arrays["positiveValues"]))
    candidate.ot_donor = ot_arrays
    candidate.ot_donor_available = bool(ot_meta.get("available",
                                                   candidate.target_mode == "verified_regulation_minutes"
                                                   and ot_arrays["aggregateRows"] > 0))
    candidate.ot_donor_metadata = {
        "available": bool(candidate.ot_donor_available),
        "shrinkagePriorGames": float(payload.get("otShrinkagePriorGames",
                                                 OT_SHRINKAGE_PRIOR_GAMES)),
        "minStratumGames": int(payload.get("otMinStratumGames",
                                           OT_MIN_STRATUM_GAMES)),
        "defaultRate": float(payload.get("defaultOtRate", 0.025)),
        "defaultPool": list(payload.get("defaultOtPool") or (5.0,)),
        "basis": ot_meta.get("basis"),
        "aggregateRows": ot_arrays["aggregateRows"],
        "gamesTotal": ot_arrays["gamesTotal"],
        "gamesWithOtTotal": ot_arrays["gamesWithOtTotal"],
        "positiveOtValues": ot_arrays["positiveOtValues"],
    }
    candidate.period_shapes = payload.get("periodShapes")
    candidate.donor_arrays = {
        "dateOrdinal": np.asarray(arrays.get("donorDateOrdinal", []), dtype=np.int32),
        "stratumCode": np.asarray(arrays.get("donorStratumCode", []), dtype=np.int16),
        "target": np.asarray(arrays.get("donorTarget", []), dtype=np.float32),
        "weight": np.asarray(arrays.get("donorWeight", []), dtype=np.float32),
        "stratumOffsets": np.asarray(arrays.get("donorStratumOffsets",
                                                [0] * (len(stratum_keys) + 1)),
                                     dtype=np.int32),
    }
    candidate.donor_arrays["rowCount"] = int(len(candidate.donor_arrays["dateOrdinal"]))
    candidate.artifact_manifest = manifest
    candidate._ot_cache = {}
    candidate._profile_shape_cache = {}
    return candidate


def load_minutes_artifact(path, *, read_only=True, origin=None, target_date=None,
                          fold=None, evaluation_start=None,
                          evaluated_outcome_ids=None, require_authoritative=False):
    """Load and verify a compact task-4 minutes artifact for read-only inference."""
    loaded = mr.load_artifact(
        path, read_only=read_only, origin=origin, target_date=target_date,
        fold=fold, evaluation_start=evaluation_start,
        evaluated_outcome_ids=evaluated_outcome_ids,
        require_authoritative=require_authoritative)
    manifest = loaded["manifest"]
    mr.reject_legacy_artifact_contract(
        manifest, context="minutes artifact")
    payload = loaded["payload"]
    arrays = loaded["arrays"] or {}
    mf.validate_feature_artifact_contract(
        manifest, payload, allow_subset_columns=True,
        context="minutes artifact")
    if manifest.get("candidateId") != CANDIDATE_ID:
        raise ValueError("artifact is not a boosted minutes distribution head")
    if payload.get("candidateId") != CANDIDATE_ID:
        raise ValueError("payload candidateId mismatch for minutes head artifact")
    if payload.get("candidateVersion") != manifest.get("candidateVersion"):
        raise ValueError("payload candidateVersion disagrees with artifact manifest")
    return _candidate_from_payload(payload, arrays, manifest=manifest)


def validate_minutes_output(output, case, *, expected_draw_count=None):
    """Validate the task-4 common output plus embedded shared exposure fixture."""
    if not isinstance(output, dict):
        raise ValueError("minutes output must be a dict")
    for field in ("candidateId", "candidateVersion", "forecastBasis", "coverage",
                  "trainingCutoff", "sourceVersions", "seed", "minutesDraws"):
        if field not in output:
            raise ValueError(f"minutes output missing required field: {field}")
    if output.get("outputContractVersion") != "part2-task4-minutes-output-1":
        raise ValueError("unsupported minutes outputContractVersion")
    for field in ("candidateId", "candidateVersion", "forecastBasis"):
        if not isinstance(output.get(field), str) or not output.get(field):
            raise ValueError(f"minutes output field {field} must be a nonempty string")
    if not isinstance(output.get("coverage"), dict):
        raise ValueError("minutes output coverage must be a dict")
    if not isinstance(output.get("trainingCutoff"), str):
        raise ValueError("minutes output trainingCutoff must be a string")
    if not isinstance(output.get("sourceVersions"), dict):
        raise ValueError("minutes output sourceVersions must be a dict")
    excluded = mr._is_excluded_output(output) or (
        isinstance(output.get("coverage"), dict)
        and str(output["coverage"].get("status") or "").casefold() == "excluded")
    if excluded:
        if output.get("minutesDraws") is not None or output.get("exposure") is not None:
            raise ValueError("excluded minutes output must not carry draws/exposure")
        reason = mr._structured_excluded_reason(output)
        if reason in (None, ""):
            raise ValueError("excluded minutes output requires structured reason")
        return {
            "valid": True, "excluded": True, "available": False,
            "outputContractVersion": output["outputContractVersion"],
            "candidateId": output["candidateId"],
            "candidateVersion": output["candidateVersion"],
            "drawCount": int(output.get("drawCount") or expected_draw_count or 0),
            "forecastBasis": output["forecastBasis"],
            "coverageStatus": "excluded",
            "excludedReason": reason,
            "fallback": False,
        }
    try:
        evidence = mr.validate_prediction_output_evidence(
            output, case, context=f"minutes output {output.get('candidateId')}")
    except mr.ConsumerEvidenceError as error:
        raise ValueError(str(error)) from error
    exposure = output.get("exposure")
    validation = validate_minutes_exposure(
        exposure, expected_draw_count=expected_draw_count)
    if str(output.get("origin")) != str(exposure.get("origin")) \
            or str(output.get("gameId")) != str(exposure.get("gameId")) \
            or str(output.get("playerId")) != str(exposure.get("playerId")):
        raise ValueError("minutes output identity disagrees with exposure fixture")
    draws = output["minutesDraws"]
    if not isinstance(draws, dict):
        raise ValueError("minutesDraws must be a dict")
    for field in ("gameMinutes", "regulationMinutes", "overtimeMinutes"):
        if list(draws.get(field) or []) != list(exposure.get(field) or []):
            raise ValueError(f"minutesDraws {field} disagrees with exposure fixture")
    if list(draws.get("scenarioIds") or []) != list(exposure.get("scenarioIds") or []):
        raise ValueError("minutesDraws scenarioIds disagree with exposure fixture")
    if output.get("drawCount") != exposure.get("drawCount"):
        raise ValueError("minutes output drawCount disagrees with exposure fixture")
    if int(output.get("seed", -1)) != int(exposure.get("seed", -2)):
        raise ValueError("minutes output seed disagrees with exposure fixture")
    return {
        "valid": True,
        "outputContractVersion": output["outputContractVersion"],
        "candidateId": output["candidateId"],
        "candidateVersion": output["candidateVersion"],
        "drawCount": exposure["drawCount"],
        "forecastBasis": output["forecastBasis"],
        "coverageStatus": output["coverage"].get("status"),
        "fallback": bool(output.get("fallback")),
        "excluded": False,
        "available": True,
        "evidence": evidence,
        "exposure": validation,
    }


# ---------------------------------------------------------------------------
# Minutes metrics, custom replay and paired block bootstrap
def compute_minutes_metrics(draws, actual, *, thresholds=MINUTES_THRESHOLDS):
    """Compute weighted-compatible scalar metrics for one minutes target."""
    values = np.asarray(draws, dtype=float)
    y = _finite_number(actual)
    if values.ndim != 1 or not len(values) or not np.all(np.isfinite(values)):
        raise ValueError("draws must be finite length-N array")
    if y is None:
        raise ValueError("actual minutes must be finite")
    probs = np.asarray([0.05, 0.10, 0.25, 0.50, 0.75, 0.90, 0.95])
    q05, q10, q25, q50, q75, q90, q95 = [
        float(x) for x in np.quantile(values, probs)]
    metrics = {
        "mean": float(values.mean()),
        "median": float(q50),
        "medianMae": float(abs(q50 - y)),
        "meanMae": float(abs(float(values.mean()) - y)),
        "crps": float(mr.empirical_crps(values, y)),
        "pinball05": float(mr.pinball_loss(values, y, 0.05)),
        "pinball10": float(mr.pinball_loss(values, y, 0.10)),
        "pinball25": float(mr.pinball_loss(values, y, 0.25)),
        "pinball50": float(mr.pinball_loss(values, y, 0.50)),
        "pinball75": float(mr.pinball_loss(values, y, 0.75)),
        "pinball90": float(mr.pinball_loss(values, y, 0.90)),
        "pinball95": float(mr.pinball_loss(values, y, 0.95)),
        "pinballLower10": float(mr.pinball_loss(values, y, 0.10)),
        "pinballUpper90": float(mr.pinball_loss(values, y, 0.90)),
        "pinballMedian": float(mr.pinball_loss(values, y, 0.50)),
        "p05Error": float(q05 - y),
        "p10Error": float(q10 - y),
        "p90Error": float(q90 - y),
        "p95Error": float(q95 - y),
        "coverage50": float(1.0 if q25 <= y <= q75 else 0.0),
        "width50": float(q75 - q25),
        "coverage80": float(1.0 if q10 <= y <= q90 else 0.0),
        "width80": float(q90 - q10),
        "coverage90": float(1.0 if q05 <= y <= q95 else 0.0),
        "width90": float(q95 - q05),
        "lowerTailMiss05": float(1.0 if y < q05 else 0.0),
        "upperTailMiss95": float(1.0 if y > q95 else 0.0),
        "lowerTailCoverage05": float(1.0 if y >= q05 else 0.0),
        "upperTailCoverage95": float(1.0 if y <= q95 else 0.0),
        "lowerTailMiss10": float(1.0 if y < q10 else 0.0),
        "upperTailMiss90": float(1.0 if y > q90 else 0.0),
    }
    for threshold in thresholds:
        label = int(threshold) if float(threshold).is_integer() else str(threshold)
        ge_prob = float(np.mean(values >= float(threshold)))
        gt_prob = float(np.mean(values > float(threshold)))
        ge_actual = 1.0 if y >= float(threshold) else 0.0
        gt_actual = 1.0 if y > float(threshold) else 0.0
        metrics[f"probGe{label}"] = ge_prob
        metrics[f"probGt{label}"] = gt_prob
        metrics[f"brierGe{label}"] = float((ge_prob - ge_actual) ** 2)
        metrics[f"brierGt{label}"] = float((gt_prob - gt_actual) ** 2)
    return metrics


MINUTES_SCALAR_METRIC_KEYS = (
    "crps", "medianMae", "meanMae",
    "pinball05", "pinball10", "pinball25", "pinball50", "pinball75",
    "pinball90", "pinball95", "pinballLower10", "pinballUpper90",
    "pinballMedian", "p05Error", "p10Error", "p90Error", "p95Error",
    "coverage50", "width50", "coverage80", "width80", "coverage90",
    "width90", "lowerTailMiss05", "upperTailMiss95",
    "lowerTailCoverage05", "upperTailCoverage95", "lowerTailMiss10",
    "upperTailMiss90", "probGe25", "probGt25", "probGe30", "probGt30",
    "brierGe25", "brierGt25", "brierGe30", "brierGt30",
    "median", "mean",
)

PAIRED_BOOTSTRAP_METRIC_KEYS = {
    "game": ("crps", "medianMae", "pinball05", "pinball50", "pinball95",
             "coverage80", "probGe25", "probGe30", "brierGe25", "brierGe30"),
    "regulation": ("crps", "medianMae", "pinball05", "pinball50",
                   "pinball95", "coverage80"),
}


def evaluate_exposure_metrics(exposure, actual_game, actual_regulation=None):
    metrics = {
        "game": compute_minutes_metrics(exposure["gameMinutes"], actual_game),
        "regulation": (compute_minutes_metrics(exposure["regulationMinutes"],
                                               actual_regulation)
                       if actual_regulation is not None else None),
    }
    return metrics


def _appearance_audit_flags(outcome_id, appearance_context):
    context = (appearance_context or {}).get(str(outcome_id))
    if not isinstance(context, dict):
        return {
            "shortGameAudit": "unavailable",
            "roleChangedAudit": "unavailable",
            "multiOvertimeAudit": "unavailable",
        }
    if context.get("shortGame") is True:
        short_label = "short_game_audit"
    elif context.get("shortGame") is False:
        short_label = "no_short_game_audit"
    else:
        short_label = "unavailable"
    if context.get("roleChangedVsPriorAppearance") is True:
        role_label = "role_changed_audit"
    elif context.get("roleChangedVsPriorAppearance") is False:
        role_label = "no_role_change_audit"
    else:
        role_label = "unavailable"
    return {
        "shortGameAudit": short_label,
        "roleChangedAudit": role_label,
        "multiOvertimeAudit": ("multi_ot_audit" if context.get("multiOvertime")
                               else "no_multi_ot_audit"),
    }


def _replay_group_labels(case, outcome, exposure, appearance_context):
    strata = case.get("strata") or {}
    coverage = case.get("coverage") or {}
    proxy = _case_short_game_proxy(case)
    audit = _appearance_audit_flags(case.get("outcomeId"), appearance_context)
    groups = {
        "roleBucket": str(strata.get("roleBucket") or "unknown"),
        "historyBucket": str(strata.get("historyBucket") or "unknown"),
        "leadBucket": str(strata.get("leadBucket") or case.get("leadBucket") or "unknown"),
        "earlyHistory": ("early_history" if _case_early_history(case)
                         else "not_early_history"),
        "roleChange": ("role_change_proxy" if _case_role_change_proxy(case)
                       else "no_role_change_proxy"),
        "shortGameProxy": ("short_game_proxy" if proxy is True else
                           "no_short_game_proxy" if proxy is False else "unknown"),
        "shortGameAudit": audit["shortGameAudit"],
        "roleChangedAudit": audit["roleChangedAudit"],
        "usableForPlayedModeling": ("usable" if coverage.get("usableForPlayedModeling", True)
                                    else "not_usable"),
        "zeroHistory": ("zero_history" if _case_zero_history(case) else "has_history"),
        "targetMode": ("verified_regulation" if (isinstance(outcome.get("minutesTarget"), dict)
                                                 and outcome["minutesTarget"].get("targetType")
                                                 == "verified_regulation_minutes")
                       else "whole_game_fallback"),
        "fallbackExposure": ("fallback" if any(exposure.get("fallbackFlags") or [])
                             else "usable"),
        "caseCoverageStatus": str(coverage.get("status") or "unknown"),
    }
    if isinstance(outcome.get("starter"), bool):
        groups["actualStarter"] = "starter" if outcome["starter"] else "bench"
    return groups


class _WeightedMetricAccumulator:
    def __init__(self):
        self.overall = {}
        self.strata = defaultdict(lambda: defaultdict(dict))

    @staticmethod
    def _new_bucket():
        return {"weight": 0.0, "cases": 0, "sums": defaultdict(float)}

    def add(self, weight, metric_groups, group_labels):
        weight = float(weight)
        for metric_group in ("game", "regulation"):
            metrics = metric_groups.get(metric_group)
            if not isinstance(metrics, dict):
                continue
            buckets = [self.overall.setdefault(metric_group, self._new_bucket())]
            for field, value in (group_labels or {}).items():
                buckets.append(self.strata[field][str(value)].setdefault(
                    metric_group, self._new_bucket()))
            for bucket in buckets:
                bucket["weight"] += weight
                bucket["cases"] += 1
                for key in MINUTES_SCALAR_METRIC_KEYS:
                    value = metrics.get(key)
                    if value is None:
                        continue
                    bucket["sums"][key] += weight * float(value)

    @staticmethod
    def _bucket_summary(bucket):
        weight = float(bucket.get("weight", 0.0))
        metrics = {}
        for key in MINUTES_SCALAR_METRIC_KEYS:
            if key in bucket.get("sums", {}):
                metrics[key] = (float(bucket["sums"][key] / weight)
                                if weight > 0 else None)
        return {"cases": int(bucket.get("cases", 0)),
                "weightSum": weight, "metrics": metrics}

    def summary(self):
        overall = {}
        for metric_group in ("game", "regulation"):
            bucket = self.overall.get(metric_group)
            overall[metric_group] = (self._bucket_summary(bucket)
                                     if bucket else {"cases": 0, "weightSum": 0.0,
                                                     "metrics": {}})
        strata_out = {}
        for field in sorted(self.strata):
            strata_out[field] = {
                label: {metric_group: self._bucket_summary(bucket)
                        for metric_group, bucket in sorted(groups.items())}
                for label, groups in sorted(self.strata[field].items())
            }
        return {"overall": overall, "strata": strata_out}


def run_minutes_replay(candidate, cases, outcomes, *,
                       evaluation_split="development", draw_count=320,
                       scoring_weights=None, cap_events=None, known_caps=None,
                       cap_authority_mode="auto",
                       include_period_profiles=False, appearance_context=None,
                       paired_candidates=None, bootstrap_replicates=1000,
                       bootstrap_seed=mr.BOOTSTRAP_SEED,
                       validate_exposures=False, max_cases=None,
                       return_case_records=False):
    """Chronological custom minutes replay with compact aggregate outputs.

    Doubtful/Out override cases and non-played outcomes are counted separately
    and never replaced by play-conditioned minute draws.  Raw draw arrays are
    not retained in the result.
    """
    outcomes_map = _outcomes_mapping(outcomes)
    paired_candidates = dict(paired_candidates or {})
    main_accumulator = _WeightedMetricAccumulator()
    paired_accumulators = {label: _WeightedMetricAccumulator()
                           for label in paired_candidates}
    bootstrap_items = {label: [] for label in paired_candidates}
    selected_outcome_ids = set()
    override_outcome_ids = set()
    non_played_outcome_ids = set()
    played_outcome_ids = set()
    counts = Counter()
    excluded_reasons = Counter()
    cap_status_counts = Counter()
    cap_consumed = {}
    cap_ignored = {}
    records = [] if return_case_records else None
    evaluated = 0
    all_candidates = {"__main__": candidate, **paired_candidates}
    candidate_evidences = {
        key: mr.candidate_fit_evidence(item) for key, item in all_candidates.items()}
    selected_cases_for_outcomes = []
    for case in cases or ():
        split = case.get("split") or mf.split_for_date(case.get("targetDate"))
        if evaluation_split is not None:
            if isinstance(evaluation_split, (list, tuple, set)):
                if split not in set(evaluation_split):
                    continue
            elif split != evaluation_split:
                continue
        selected_cases_for_outcomes.append(case)
        if max_cases is not None and len(selected_cases_for_outcomes) >= int(max_cases):
            break
    all_eval_outcome_ids = sorted({
        str(item.get("outcomeId")) for item in selected_cases_for_outcomes
        if item.get("outcomeId") not in (None, "")})
    for case in cases or ():
        split = case.get("split") or mf.split_for_date(case.get("targetDate"))
        if evaluation_split is not None:
            if isinstance(evaluation_split, (list, tuple, set)):
                if split not in set(evaluation_split):
                    continue
            elif split != evaluation_split:
                continue
        if max_cases is not None and evaluated >= int(max_cases):
            break
        outcome_id = str(case.get("outcomeId") or "")
        outcome = outcomes_map.get(outcome_id)
        counts["selectedCases"] += 1
        if outcome_id:
            selected_outcome_ids.add(outcome_id)
        if outcome is None:
            counts["missingOutcomeCases"] += 1
            continue
        if is_status_override_case(case):
            counts["excludedStatusOverrideCases"] += 1
            override_outcome_ids.add(outcome_id)
            continue
        if not _outcome_is_played(outcome):
            counts["excludedNonPlayedCases"] += 1
            non_played_outcome_ids.add(outcome_id)
            continue
        actual_game = _finite_number(outcome.get("minutes"))
        if actual_game is None or actual_game <= 0:
            counts["excludedNonPlayedCases"] += 1
            non_played_outcome_ids.add(outcome_id)
            continue
        target = outcome.get("minutesTarget") if isinstance(outcome.get("minutesTarget"), dict) else {}
        actual_regulation = None
        if target.get("targetType") == "verified_regulation_minutes":
            actual_regulation = _finite_number(target.get("regulationMinutes"))
        seed = int(case.get("seed", 0))
        try:
            for label_key, evidence_for_candidate in candidate_evidences.items():
                if not evidence_for_candidate.get("present"):
                    continue
                if label_key == "__main__":
                    # Candidate methods validate own output evidence; here also
                    # enforce cross-outcome fit overlap for every evaluated outcome.
                    mr.validate_candidate_fit_evidence(
                        evidence_for_candidate, origin=case.get("origin"),
                        evaluated_outcome_ids=all_eval_outcome_ids,
                        target_date=case.get("targetDate"),
                        fold=case.get("foldInfo", case.get("fold")),
                        evaluation_start=case.get("evaluationStart"),
                        context=f"minutes fit evidence {label_key}")
                else:
                    mr.validate_candidate_fit_evidence(
                        evidence_for_candidate, origin=case.get("origin"),
                        evaluated_outcome_ids=all_eval_outcome_ids,
                        target_date=case.get("targetDate"),
                        fold=case.get("foldInfo", case.get("fold")),
                        evaluation_start=case.get("evaluationStart"),
                        context=f"minutes fit evidence {label_key}")
            exposure = candidate.predict_exposure(
                case, draw_count=draw_count, seed=seed,
                cap_events=cap_events, known_caps=known_caps,
                cap_authority_mode=cap_authority_mode,
                include_period_profiles=include_period_profiles)
        except mr.ConsumerEvidenceError as error:
            counts["excludedEvidenceCases"] += 1
            excluded_reasons[str(error.reason)] += 1
            continue
        exposure_prov = (exposure.get("provenance")
                         if isinstance(exposure.get("provenance"), dict) else {})
        cap_doc = (exposure_prov.get("documentedCap")
                   if isinstance(exposure_prov.get("documentedCap"), dict)
                   else {})
        cap_status = str(
            cap_doc.get("authorityStatus")
            or exposure_prov.get("capAuthorityStatus")
            or CAP_AUTHORITY_NOT_APPLIED)
        cap_status_counts[cap_status] += 1
        if cap_doc.get("applied"):
            identity = cap_doc.get("consumedCapIdentity")
            if isinstance(identity, dict):
                identity_key = str(
                    identity.get("capIdentitySha256")
                    or identity.get("revisionId") or "")
                if identity_key and identity_key not in cap_consumed:
                    cap_consumed[identity_key] = copy.deepcopy(identity)
        for ignored_event in cap_doc.get("ignoredEvidence") or []:
            if not isinstance(ignored_event, dict):
                continue
            ignored_key = (
                str(ignored_event.get("revisionId") or ""),
                str(ignored_event.get("provenanceStatus") or ""),
                str(ignored_event.get("reason") or ""),
                str(ignored_event.get("gameId") or ""),
                str(ignored_event.get("playerId") or ""),
            )
            if ignored_key not in cap_ignored:
                cap_ignored[ignored_key] = copy.deepcopy(ignored_event)
        if validate_exposures:
            mr.validate_exposure_fixture(exposure, expected_draw_count=draw_count)
        main_metrics = evaluate_exposure_metrics(exposure, actual_game,
                                                 actual_regulation)
        weight = float(case.get("caseWeight", 1.0))
        group_labels = _replay_group_labels(case, outcome, exposure,
                                            appearance_context)
        main_accumulator.add(weight, main_metrics, group_labels)
        counts["playedEvaluatedCases"] += 1
        counts["regulationTargetCases"] += (1 if actual_regulation is not None else 0)
        counts["wholeGameOnlyCases"] += (1 if actual_regulation is None else 0)
        if any(exposure.get("fallbackFlags") or []):
            counts["fallbackExposureCases"] += 1
        else:
            counts["usableExposureCases"] += 1
        played_outcome_ids.add(outcome_id)
        target_date = str(case.get("targetDate") or outcome.get("targetDate") or "")[:10]
        week_block = _week_block(target_date)
        evaluated += 1
        pair_metrics_by_label = {}
        for label, paired in paired_candidates.items():
            pair_exposure = paired.predict_exposure(
                case, draw_count=draw_count, seed=seed,
                cap_events=cap_events, known_caps=known_caps,
                cap_authority_mode=cap_authority_mode,
                include_period_profiles=include_period_profiles)
            if validate_exposures:
                mr.validate_exposure_fixture(pair_exposure,
                                             expected_draw_count=draw_count)
            pair_metrics = evaluate_exposure_metrics(pair_exposure, actual_game,
                                                     actual_regulation)
            paired_accumulators[label].add(weight, pair_metrics, group_labels)
            pair_metrics_by_label[label] = pair_metrics
            diffs = {}
            for metric_group, keys in PAIRED_BOOTSTRAP_METRIC_KEYS.items():
                main_group = main_metrics.get(metric_group)
                pair_group = pair_metrics.get(metric_group)
                if not main_group or not pair_group:
                    continue
                for key in keys:
                    main_value = main_group.get(key)
                    pair_value = pair_group.get(key)
                    if main_value is None or pair_value is None:
                        continue
                    diffs[f"{metric_group}_{key}"] = float(main_value) - float(pair_value)
            if diffs:
                bootstrap_items[label].append({
                    "date": target_date,
                    "weekBlock": week_block,
                    "weight": weight,
                    "diffs": diffs,
                })
        if records is not None:
            median_game = float(np.quantile(exposure["gameMinutes"], 0.5))
            median_reg = float(np.quantile(exposure["regulationMinutes"], 0.5))
            record = {
                "caseId": case.get("caseId"),
                "outcomeId": outcome_id,
                "targetDate": target_date,
                "weekBlock": week_block,
                "caseWeight": weight,
                "fallback": any(exposure.get("fallbackFlags") or []),
                "gameMetrics": main_metrics["game"],
                "regulationMetrics": main_metrics["regulation"],
                "predictedMedianGame": median_game,
                "predictedMedianRegulation": median_reg,
                "actualGame": float(actual_game),
                "actualRegulation": (float(actual_regulation)
                                     if actual_regulation is not None else None),
                "groups": group_labels,
                "sourceFlag": exposure["sourceFlags"][0],
                "documentedCap": _json_safe({
                    key: cap_doc.get(key) for key in (
                        "applied", "authorityStatus", "capMinutes",
                        "revisionId", "bodySha256", "capIdentitySha256",
                        "evidenceQuality", "provenanceStatus",
                        "originKnownFromVerifiedContext", "authoritative",
                        "diagnosticOnly", "capAppliedToDraws",
                        "consumedCapIdentity")
                    if key in cap_doc}),
            }
            if pair_metrics_by_label:
                record["pairedMetrics"] = pair_metrics_by_label
            records.append(record)
    result = {
        "candidateId": candidate.candidateId,
        "candidateVersion": candidate.candidateVersion,
        "evaluationSplit": evaluation_split,
        "drawCount": int(draw_count),
        "thresholds": [float(x) for x in MINUTES_THRESHOLDS],
        "counts": {
            "selectedCases": int(counts["selectedCases"]),
            "selectedDistinctOutcomes": len(selected_outcome_ids),
            "playedEvaluatedCases": int(counts["playedEvaluatedCases"]),
            "playedDistinctOutcomes": len(played_outcome_ids),
            "excludedStatusOverrideCases": int(counts["excludedStatusOverrideCases"]),
            "excludedStatusOverrideOutcomes": len(override_outcome_ids),
            "excludedNonPlayedCases": int(counts["excludedNonPlayedCases"]),
            "excludedNonPlayedOutcomes": len(non_played_outcome_ids),
            "missingOutcomeCases": int(counts["missingOutcomeCases"]),
            "fallbackExposureCases": int(counts["fallbackExposureCases"]),
            "usableExposureCases": int(counts["usableExposureCases"]),
            "regulationTargetCases": int(counts["regulationTargetCases"]),
            "wholeGameOnlyCases": int(counts["wholeGameOnlyCases"]),
            "excludedEvidenceCases": int(counts["excludedEvidenceCases"]),
        },
        "excludedReasons": {str(k): int(v) for k, v in sorted(excluded_reasons.items())},
        "overridePolicy": (
            "existing official Doubtful/Out status-zero rule bypasses candidates; "
            "override cases are counted and excluded from played-minute exposure metrics"),
        "metrics": main_accumulator.summary(),
        "pairedComparators": {},
        "bootstrapSeed": int(bootstrap_seed),
        "bootstrapReplicates": int(bootstrap_replicates),
        "capEvidence": {
            "contractVersion": CAP_EVIDENCE_CONTRACT_VERSION,
            "capAuthorityMode": _normalize_cap_authority_mode(cap_authority_mode),
            "statusCounts": {
                str(key): int(value)
                for key, value in sorted(cap_status_counts.items())},
            "authoritativeAppliedCases": int(
                cap_status_counts.get(CAP_AUTHORITY_AUTHORITATIVE, 0)),
            "diagnosticAppliedCases": int(
                cap_status_counts.get(CAP_AUTHORITY_DIAGNOSTIC, 0)),
            "consumedCapIdentities": [
                cap_consumed[key] for key in sorted(cap_consumed)],
            "consumedCapIdentityCount": len(cap_consumed),
            "ignoredCapEvidence": sorted(
                cap_ignored.values(),
                key=lambda item: (
                    str(item.get("revisionId") or ""),
                    str(item.get("reason") or ""),
                    str(item.get("provenanceStatus") or ""))),
            "ignoredEventReasons": sorted({
                str(item.get("reason"))
                for item in cap_ignored.values() if item.get("reason")}),
        },
    }
    for label in sorted(paired_candidates):
        paired = paired_candidates[label]
        result["pairedComparators"][label] = {
            "candidateId": paired.candidateId,
            "candidateVersion": paired.candidateVersion,
            "metrics": paired_accumulators[label].summary(),
            "pairedBootstrap": mr.paired_block_bootstrap(
                bootstrap_items[label], replicates=int(bootstrap_replicates),
                seed=int(bootstrap_seed)),
        }
    if records is not None:
        result["caseRecords"] = records
    return result


# ---------------------------------------------------------------------------
# Earlier-development tuning protocol (folds 1-4, subset quantiles)
def _weighted_pinball(values, actual, weights, quantile):
    values = np.asarray(values, dtype=float)
    actual = np.asarray(actual, dtype=float)
    weights = np.asarray(weights, dtype=float)
    q = float(quantile)
    error = actual - values
    loss = np.maximum(q * error, (q - 1.0) * error)
    denom = float(weights.sum())
    return float(np.dot(loss, weights) / denom) if denom > 0 else None


def _fold_target_rows(cases, outcomes_map, feature_columns, *, mode,
                      start_date=None, end_date=None, train_end=None):
    """Collect feature/target rows for one fold under a fixed target mode."""
    filtered_cases = []
    for case in cases or ():
        day = str(case.get("targetDate") or "")[:10]
        if not day:
            continue
        if train_end is not None and day > str(train_end):
            continue
        if start_date is not None and day < str(start_date):
            continue
        if end_date is not None and day > str(end_date):
            continue
        filtered_cases.append(case)
    outcome_ids = {str(case.get("outcomeId")) for case in filtered_cases}
    subset_outcomes = {oid: outcomes_map[oid] for oid in outcome_ids
                       if oid in outcomes_map}
    collected = _collect_training_rows(
        filtered_cases, subset_outcomes, feature_columns,
        target_mode=mode,
        coverage_threshold=0.0, minimum_rows=0)
    return filtered_cases, collected


def tune_minutes_head(training_cases, training_outcomes, *,
                      feature_columns=None,
                      configs=TUNING_CONFIGS,
                      tuning_quantiles=TUNING_QUANTILES,
                      folds=None,
                      coverage_threshold=REGULATION_COVERAGE_THRESHOLD,
                      minimum_rows=MIN_REGULATION_ROWS,
                      metadata=None):
    """Tune leaf count / minimum leaf on rolling folds 1-4 by pinball loss.

    Only training-split cases (2025-10-21..2026-09-30) are eligible.  Fits use
    the task-2 initial HGB quantile settings (lr=.05, max_iter=200, l2=1.0,
    fixed seed, early_stopping=False) with leaf/leaf-size overrides.  The
    selection metric is the equal-fold mean of weighted mean pinball loss on
    the tuning quantile subset across the folds.
    """
    started = time.perf_counter()
    resolved_columns = _resolve_requested_feature_columns(feature_columns)
    outcomes_map = _outcomes_mapping(training_outcomes)
    training_cases = [case for case in (training_cases or ())
                      if case.get("split") == "training"
                      or (mf.split_for_date(case.get("targetDate")) == "training")]
    if not training_cases:
        raise ValueError("tuning requires training-split cases")
    fold_defs = list(folds or mf.ROLLING_FOLDS[:4])
    if any(str(fold.get("validationEnd")) > mf.SPLIT_TRAINING[1]
           for fold in fold_defs):
        raise ValueError("tuning folds must stay inside the training split")
    tuning_quantiles = tuple(float(q) for q in tuning_quantiles)
    configs = tuple((int(leaves), int(min_leaf)) for leaves, min_leaf in configs)
    # Determine a stable target mode from the full training block; each fold
    # still collects rows with that same mode so folds are comparable.
    all_training_outcomes = {str(case.get("outcomeId")): outcomes_map[str(case.get("outcomeId"))]
                             for case in training_cases
                             if str(case.get("outcomeId")) in outcomes_map}
    full_collected = _collect_training_rows(
        training_cases, all_training_outcomes, resolved_columns,
        coverage_threshold=coverage_threshold, minimum_rows=minimum_rows)
    mode = full_collected["targetMode"]
    fold_data = []
    for fold in fold_defs:
        fold_train_cases, collected = _fold_target_rows(
            training_cases, outcomes_map, resolved_columns, mode=mode,
            train_end=fold["trainEnd"])
        val_cases, val_collected = _fold_target_rows(
            training_cases, outcomes_map, resolved_columns, mode=mode,
            start_date=fold["validationStart"],
            end_date=fold["validationEnd"])
        if len(collected["rowTargets"]) == 0 or len(val_collected["rowTargets"]) == 0:
            raise ValueError(
                f"rolling fold {fold.get('fold')} has no eligible rows "
                "(need verified targets or whole-game fallback rows)")
        X_train = _build_case_feature_matrix(collected["rowCases"], resolved_columns)
        X_val = _build_case_feature_matrix(val_collected["rowCases"], resolved_columns)
        fold_data.append({
            "fold": int(fold["fold"]),
            "definition": dict(fold),
            "X_train": X_train, "y_train": collected["rowTargets"],
            "w_train": collected["rowWeights"],
            "X_val": X_val, "y_val": val_collected["rowTargets"],
            "w_val": val_collected["rowWeights"],
            "trainCases": len(collected["rowCases"]),
            "trainOutcomes": len(collected["outcomeInfo"]),
            "valCases": len(val_collected["rowCases"]),
            "valOutcomes": len(val_collected["outcomeInfo"]),
            "trainWeightSum": float(collected["rowWeights"].sum()),
            "valWeightSum": float(val_collected["rowWeights"].sum()),
        })
    config_results = []
    for max_leaf_nodes, min_samples_leaf in configs:
        settings = _normalize_hgb_settings(
            max_leaf_nodes=int(max_leaf_nodes),
            min_samples_leaf=int(min_samples_leaf))
        fold_results = []
        for fold in fold_data:
            fold_start = time.perf_counter()
            HGB = _import_hgb()
            predictions = []
            for q in tuning_quantiles:
                estimator = HGB(
                    loss="quantile", quantile=float(q),
                    learning_rate=float(settings["learning_rate"]),
                    max_iter=int(settings["max_iter"]),
                    max_leaf_nodes=int(settings["max_leaf_nodes"]),
                    min_samples_leaf=int(settings["min_samples_leaf"]),
                    l2_regularization=float(settings["l2_regularization"]),
                    early_stopping=bool(settings["early_stopping"]),
                    random_state=int(settings["random_state"]),
                )
                estimator.fit(fold["X_train"], fold["y_train"],
                              sample_weight=fold["w_train"])
                predictions.append(estimator.predict(fold["X_val"]))
            raw = np.column_stack(predictions)
            crossings = quantile_crossing_count(raw)
            monotone = np.sort(raw, axis=1)
            monotone = np.clip(monotone, MIN_POSITIVE_MINUTES,
                               REGULATION_MAX_MINUTES)
            pinball_weighted = {}
            pinball_unweighted = {}
            for index, q in enumerate(tuning_quantiles):
                weighted = _weighted_pinball(monotone[:, index], fold["y_val"],
                                             fold["w_val"], q)
                unweighted = _weighted_pinball(
                    monotone[:, index], fold["y_val"],
                    np.ones(len(fold["y_val"]), dtype=float), q)
                pinball_weighted[str(float(q))] = float(weighted)
                pinball_unweighted[str(float(q))] = float(unweighted)
            fold_mean_weighted = float(np.mean(list(pinball_weighted.values())))
            fold_mean_unweighted = float(np.mean(list(pinball_unweighted.values())))
            fold_results.append({
                "fold": fold["fold"],
                "trainEnd": fold["definition"]["trainEnd"],
                "validationStart": fold["definition"]["validationStart"],
                "validationEnd": fold["definition"]["validationEnd"],
                "trainCases": fold["trainCases"],
                "trainOutcomes": fold["trainOutcomes"],
                "trainWeightSum": fold["trainWeightSum"],
                "valCases": fold["valCases"],
                "valOutcomes": fold["valOutcomes"],
                "valWeightSum": fold["valWeightSum"],
                "pinballWeightedByQuantile": pinball_weighted,
                "pinballUnweightedByQuantile": pinball_unweighted,
                "meanPinballWeighted": fold_mean_weighted,
                "meanPinballUnweighted": fold_mean_unweighted,
                "rawQuantileCrossingsTotal": int(crossings.sum()),
                "rawCrossingRows": int((crossings > 0).sum()),
                "rawCrossingRowFraction": float(np.mean(crossings > 0)),
                "fitPredictSeconds": float(time.perf_counter() - fold_start),
            })
        mean_by_fold = float(np.mean([item["meanPinballWeighted"]
                                      for item in fold_results]))
        mean_unweighted = float(np.mean([item["meanPinballUnweighted"]
                                         for item in fold_results]))
        sum_weights = sum(item["valWeightSum"] for item in fold_results)
        mean_by_rows = float(sum(item["meanPinballWeighted"] * item["valWeightSum"]
                                 for item in fold_results) / sum_weights) \
            if sum_weights > 0 else mean_by_fold
        mean_pinball_by_quantile = {}
        for q in tuning_quantiles:
            key = str(float(q))
            mean_pinball_by_quantile[key] = float(np.mean(
                [item["pinballWeightedByQuantile"][key] for item in fold_results]))
        config_results.append({
            "maxLeafNodes": int(max_leaf_nodes),
            "minSamplesLeaf": int(min_samples_leaf),
            "settings": dict(settings),
            "folds": fold_results,
            "meanPinballLossByFold": mean_by_fold,
            "meanPinballLossByRows": mean_by_rows,
            "meanPinballLossUnweighted": mean_unweighted,
            "meanPinballByQuantile": mean_pinball_by_quantile,
            "selectionMetricValue": mean_by_fold,
        })
    best = min(config_results, key=lambda item: (
        item["meanPinballLossByFold"], item["maxLeafNodes"],
        item["minSamplesLeaf"]))
    result = {
        "tuningVersion": "part2-task4-minutes-tuning-1",
        "moduleVersion": MODULE_VERSION,
        "candidateId": CANDIDATE_ID,
        "featureLevel": (FEATURE_LEVEL
                         if tuple(resolved_columns) == tuple(DEFAULT_FEATURE_COLUMNS)
                         else "explicit_subset"),
        "featureColumnCount": len(resolved_columns),
        "featureColumns": list(resolved_columns),
        "tuningQuantiles": [float(q) for q in tuning_quantiles],
        "configGrid": {
            "maxLeafNodes": sorted({int(x[0]) for x in configs}),
            "minSamplesLeaf": sorted({int(x[1]) for x in configs}),
            "maxIter": int(HGB_BASE_SETTINGS["max_iter"]),
        },
        "baseSettings": dict(HGB_BASE_SETTINGS),
        "protocol": (
            "HGB quantile loss, lr=.05, max_iter=200, l2=1.0, fixed seed "
            "20261220, early_stopping=False; grid max_leaf_nodes=15/31 and "
            "min_samples_leaf=40/80; tune subset .10/.25/.50/.75/.90 by "
            "equal-fold weighted mean pinball loss on rolling folds 1-4 "
            "inside the training split; monotone-clamped validation "
            "quantiles; no development/reserved outcomes used"),
        "trainingBlock": mf.SPLIT_TRAINING,
        "tuningTargetMode": mode,
        "trainingRows": int(len(full_collected["rowTargets"])),
        "trainingOutcomes": int(len(full_collected["outcomeInfo"])),
        "targetSummaryFullTraining": full_collected["summary"],
        "folds": fold_defs,
        "configs": config_results,
        "selected": {
            "maxLeafNodes": int(best["maxLeafNodes"]),
            "minSamplesLeaf": int(best["minSamplesLeaf"]),
            "selectionMetric": "meanPinballLossByFold",
            "selectionMetricValue": float(best["meanPinballLossByFold"]),
            "meanPinballLossByRows": float(best["meanPinballLossByRows"]),
        },
        "selectedConfig": {
            "max_leaf_nodes": int(best["maxLeafNodes"]),
            "min_samples_leaf": int(best["minSamplesLeaf"]),
        },
        "elapsedSeconds": float(time.perf_counter() - started),
    }
    if metadata:
        result["metadata"] = _json_safe(metadata)
    return result


# ---------------------------------------------------------------------------
# Deterministic shared exposure fixtures for tasks 5-6
def _fixture_case_identity(case, label=None):
    origin = str(case.get("origin") or case.get("knownDateBound") or "")
    target_date = str(case.get("targetDate") or origin[:10] or "")
    player_id = str(case.get("playerId") or "")
    game_id = str(case.get("gameId") or "")
    case_id = str(case.get("caseId") or f"{origin}|{target_date}|{game_id}|{player_id}")
    outcome_id = str(case.get("outcomeId") or mf.outcome_id(target_date, game_id, player_id))
    if label:
        case_id = f"{case_id}::scenario::{label}"
    return {
        "caseId": case_id,
        "outcomeId": outcome_id,
        "playerId": player_id,
        "gameId": game_id,
        "origin": origin,
        "targetDate": target_date,
    }


def _scenario_case_copy(base_case, label):
    copied = copy.deepcopy(base_case)
    identity = _fixture_case_identity(base_case, label)
    copied["caseId"] = identity["caseId"]
    copied["outcomeId"] = identity["outcomeId"]
    return copied


def _build_manual_scenario_exposure(base_case, *, label, scenario_kind, arrays,
                                    seed, source_flag, fallback, provenance_note):
    identity = _fixture_case_identity(base_case, label)
    n = len(arrays["gameMinutes"])
    game = np.asarray(arrays["gameMinutes"], dtype=float)
    reg = np.asarray(arrays["regulationMinutes"], dtype=float)
    ot = np.asarray(arrays["overtimeMinutes"], dtype=float)
    profiles = None
    if "periodProfiles" in arrays:
        profiles = [[float(x) for x in row] for row in arrays["periodProfiles"]]
    fixture = {
        "contractVersion": mr.EXPOSURE_CONTRACT_VERSION,
        "fixtureVersion": EXPOSURE_FIXTURE_VERSION,
        "caseId": identity["caseId"],
        "outcomeId": identity["outcomeId"],
        "playerId": identity["playerId"],
        "gameId": identity["gameId"],
        "origin": identity["origin"],
        "seed": int(seed),
        "drawCount": int(n),
        "gameMinutes": [float(x) for x in game],
        "regulationMinutes": [float(x) for x in reg],
        "overtimeMinutes": [float(x) for x in ot],
        "scenarioIds": [f"{identity['caseId']}::draw::{i:04d}" for i in range(n)],
        "fallbackFlags": [bool(fallback)] * n,
        "sourceFlags": [str(source_flag)] * n,
        "periodProfiles": profiles,
        "rng": {
            "algorithm": "numpy.random.Generator(PCG64)",
            "seed": int(seed),
            "stream": EXPOSURE_RNG_STREAM,
            "deterministic": True,
        },
        "provenance": {
            "source": "part2_task4_deterministic_synthetic_scenario_fixture",
            "moduleVersion": MODULE_VERSION,
            "scenarioKind": scenario_kind,
            "candidateId": CANDIDATE_ID,
            "candidateVersion": CANDIDATE_VERSION,
            "targetMode": "verified_regulation_minutes",
            "datasetFallback": bool(fallback),
            "fallbackUsed": bool(fallback),
            "forecastBasis": ("synthetic_verified_regulation"
                              if scenario_kind != "whole_game_minutes_fallback"
                              else "synthetic_whole_game_fallback"),
            "playConditionedPositiveAppearance": True,
            "assumption": provenance_note,
            "originContext": {"origin": identity["origin"],
                              "targetDate": identity["targetDate"]},
            "bounds": {"minPositiveMinutes": MIN_POSITIVE_MINUTES,
                       "regulationMaxMinutes": REGULATION_MAX_MINUTES,
                       "periodMaxMinutes": PERIOD_MAX_MINUTES},
        },
    }
    validate_minutes_exposure(fixture, expected_draw_count=n)
    return fixture


def _synthetic_multi_overtime_scenario(base_case, draw_count, seed):
    rng = np.random.default_rng(int(seed))
    n = int(draw_count)
    reg = rng.choice(np.asarray([30.0, 34.0, 38.0, 42.0, 46.0, 48.0]),
                     size=n, replace=True)
    ot = rng.choice(np.asarray([0.0, 0.0, 5.0, 6.0, 8.0, 10.0]),
                    size=n, replace=True)
    # Guarantee documented multi-overtime coverage independent of RNG.
    if n >= 1:
        ot[0] = 10.0
    if n >= 2:
        ot[1] = 6.0
    if n >= 3:
        ot[2] = 8.0
    game = reg + ot
    quarters = rescale_regulation_quarters_batch(reg, [0.25, 0.25, 0.25, 0.25])
    profiles = np.column_stack([quarters, ot])
    return _build_manual_scenario_exposure(
        base_case, label="multi_overtime", scenario_kind="multi_overtime",
        arrays={"gameMinutes": game, "regulationMinutes": reg,
                "overtimeMinutes": ot, "periodProfiles": profiles},
        seed=seed, source_flag="deterministic_multi_overtime_scenario",
        fallback=False,
        provenance_note=("deterministic synthetic shared-exposure fixture with up "
                         "to 10 overtime minutes; preserves regulation+OT sum and "
                         "period-profile bounds; not a fitted-model claim"))


def _synthetic_48_minute_scenario(base_case, draw_count, seed):
    rng = np.random.default_rng(int(seed))
    n = int(draw_count)
    reg = rng.choice(np.asarray([32.0, 36.0, 40.0, 44.0, 48.0]),
                     size=n, replace=True)
    if n >= 1:
        reg[0] = 48.0
    if n >= 2:
        reg[1] = 48.0
    ot = np.zeros(n, dtype=float)
    game = reg.copy()
    quarters = rescale_regulation_quarters_batch(reg, [0.25, 0.25, 0.25, 0.25])
    profiles = np.column_stack([quarters, ot])
    return _build_manual_scenario_exposure(
        base_case, label="regulation_48_minutes",
        scenario_kind="regulation_48_minutes",
        arrays={"gameMinutes": game, "regulationMinutes": reg,
                "overtimeMinutes": ot, "periodProfiles": profiles},
        seed=seed, source_flag="deterministic_48_minute_scenario",
        fallback=False,
        provenance_note=("deterministic synthetic fixture including exact 48 "
                         "regulation minutes and 12-minute period ceilings"))


def build_minutes_fixture_package(candidate, fixture_cases, *, draw_count=320,
                                  labels=None, include_synthetic=True,
                                  seed_offset=0):
    """Build a validated deterministic exposure fixture package for tasks 5-6.

    Normal exposures come from ``candidate.predict_exposure`` on the supplied
    fixture cases using deterministic case seeds (plus ``seed_offset``).
    Synthetic scenarios cover unfitted/whole-game/missing-feature fallback,
    documented-cap assumption, multi-overtime and exact 48-minute exposure.
    """
    cases = list(fixture_cases or ())
    if not cases:
        raise ValueError("fixture_cases must contain at least one case")
    n = int(draw_count)
    if n <= 0:
        raise ValueError("draw_count must be positive")
    scenarios = []
    seen_labels = set()
    for index, case in enumerate(cases):
        label = (labels[index] if labels and index < len(labels)
                 else f"fixture_case_{index + 1}")
        if label in seen_labels:
            label = f"{label}_{index + 1}"
        seen_labels.add(label)
        base_seed = int(case.get("seed", 1000 + index)) + int(seed_offset)
        exposure = candidate.predict_exposure(
            case, draw_count=n, seed=base_seed,
            include_period_profiles=True)
        identity = _fixture_case_identity(case)
        scenarios.append({
            "label": label,
            "kind": "candidate_predicted_exposure",
            "description": ("deterministic exposure from the fitted minutes "
                            "candidate using the case seed and sequential RNG stream"),
            "caseIdentity": {**identity, "seed": base_seed, "drawCount": n},
            "exposure": exposure,
        })
    base_case = cases[0]
    if include_synthetic:
        synthetic_seed = 20261220 + int(seed_offset)
        # Unfitted static-prior fallback
        unfitted = MinutesBoostedCandidate(
            quantiles=getattr(candidate, "quantiles", DEFAULT_QUANTILES))
        synthetic_base = _scenario_case_copy(base_case, "unfitted_static_fallback")
        exp_unfitted = unfitted.predict_exposure(
            synthetic_base, draw_count=n, seed=synthetic_seed,
            include_period_profiles=True, allow_unfitted_fixture=True)
        scenarios.append({
            "label": "unfitted_static_fallback",
            "kind": "explicit_fallback",
            "description": ("unfitted candidate static fallback prior with flat "
                            "tail interpolation and prior OT donor"),
            "caseIdentity": {**_fixture_case_identity(synthetic_base),
                             "seed": synthetic_seed, "drawCount": n},
            "exposure": exp_unfitted,
        })
        # Whole-game fallback mode (target coverage insufficient path)
        fallback_candidate = MinutesBoostedCandidate(
            quantiles=getattr(candidate, "quantiles", DEFAULT_QUANTILES),
            target_mode="whole_game_minutes_fallback",
            fallback_reason="fixture_explicit_whole_game_minutes_fallback")
        synthetic_base = _scenario_case_copy(base_case,
                                             "whole_game_minutes_fallback")
        exp_whole = fallback_candidate.predict_exposure(
            synthetic_base, draw_count=n, seed=synthetic_seed,
            include_period_profiles=True, allow_unfitted_fixture=True)
        scenarios.append({
            "label": "whole_game_minutes_fallback",
            "kind": "explicit_fallback",
            "description": ("whole-game-minutes fallback exposure (used when "
                            "verified regulation coverage is insufficient); "
                            "clearly marked fallback"),
            "caseIdentity": {**_fixture_case_identity(synthetic_base),
                             "seed": synthetic_seed, "drawCount": n},
            "exposure": exp_whole,
        })
        # All-missing-feature fallback on fitted candidate
        synthetic_base = _scenario_case_copy(base_case,
                                             "all_missing_features_fallback")
        synthetic_base["features"] = [None] * len(synthetic_base.get("features") or [])
        synthetic_base["missingness"] = [1] * len(synthetic_base["features"])
        exp_missing = candidate.predict_exposure(
            synthetic_base, draw_count=n, seed=synthetic_seed,
            include_period_profiles=True)
        scenarios.append({
            "label": "all_missing_features_pooled_fallback",
            "kind": "explicit_fallback",
            "description": ("pooled empirical training quantile fallback when all "
                            "selected case features are missing"),
            "caseIdentity": {**_fixture_case_identity(synthetic_base),
                             "seed": synthetic_seed, "drawCount": n},
            "exposure": exp_missing,
        })
        # Documented cap assumed valid at origin (caller-supplied cap)
        synthetic_base = _scenario_case_copy(base_case, "documented_cap_18")
        cap_value = 18.0
        game_id = str(synthetic_base.get("gameId"))
        player_id = str(synthetic_base.get("playerId"))
        exp_cap = candidate.predict_exposure(
            synthetic_base, draw_count=n, seed=synthetic_seed,
            known_caps={f"{game_id}:{player_id}": cap_value},
            include_period_profiles=True)
        scenarios.append({
            "label": "documented_cap_18",
            "kind": "documented_cap",
            "description": ("18-minute documented cap fixture; caller-supplied cap "
                            "assumption marked in provenance and capped draws"),
            "caseIdentity": {**_fixture_case_identity(synthetic_base),
                             "seed": synthetic_seed, "drawCount": n},
            "exposure": exp_cap,
        })
        # Synthetic multi-OT and 48-minute scenarios
        multi = _synthetic_multi_overtime_scenario(
            base_case, n, synthetic_seed + 1)
        scenarios.append({
            "label": "multi_overtime",
            "kind": "synthetic_hard_exposure",
            "description": "deterministic multi-overtime exposure scenario",
            "caseIdentity": {**_fixture_case_identity(multi),
                             "seed": synthetic_seed + 1, "drawCount": n},
            "exposure": multi,
        })
        full48 = _synthetic_48_minute_scenario(
            base_case, n, synthetic_seed + 2)
        scenarios.append({
            "label": "regulation_48_minutes",
            "kind": "synthetic_hard_exposure",
            "description": "deterministic exact 48-regulation-minute scenario",
            "caseIdentity": {**_fixture_case_identity(full48),
                             "seed": synthetic_seed + 2, "drawCount": n},
            "exposure": full48,
        })
    package = {
        "fixtureVersion": "part2-task4-minutes-fixture-1",
        "contractVersion": mr.EXPOSURE_CONTRACT_VERSION,
        "moduleVersion": MODULE_VERSION,
        "description": (
            "Deterministic play-conditioned shared minute exposure fixtures for "
            "Part II tasks 5-6; every exposure validates against shared-exposure-1 "
            "and supplies aligned game/regulation/overtime minute draws, unique "
            "scenario IDs and optional period profiles."),
        "minuteDrawsField": ("Each exposure's gameMinutes, regulationMinutes and "
                             "overtimeMinutes are the shared minute draws; the "
                             "output contract names the same arrays minutesDraws."),
        "candidateId": getattr(candidate, "candidateId", None),
        "candidateVersion": getattr(candidate, "candidateVersion", None),
        "trainingCutoff": getattr(candidate, "training_cutoff", None),
        "drawCount": n,
        "scenarioCount": len(scenarios),
        "exposureLabels": [item["label"] for item in scenarios],
        "exposures": [item["exposure"] for item in scenarios],
        "scenarios": scenarios,
    }
    for exposure in package["exposures"]:
        validate_minutes_exposure(exposure, expected_draw_count=n)
    return package


def summarize_minutes_fixture_package(package):
    exposures = package.get("exposures") or []
    summaries = []
    for scenario, exposure in zip(package.get("scenarios") or [], exposures):
        validation = validate_minutes_exposure(exposure)
        prov = exposure.get("provenance") or {}
        summaries.append({
            "label": scenario.get("label"),
            "kind": scenario.get("kind"),
            "candidateId": prov.get("candidateId"),
            "forecastBasis": prov.get("forecastBasis"),
            "seed": exposure.get("seed"),
            "drawCount": exposure.get("drawCount"),
            "fallback": bool(validation.get("hasFallbackDraws")),
            "meanGameMinutes": validation.get("meanGameMinutes"),
            "minGameMinutes": validation.get("minGameMinutes"),
            "maxGameMinutes": validation.get("maxGameMinutes"),
            "maxOvertimeMinutes": float(max(exposure.get("overtimeMinutes") or [0.0])),
            "hasPeriodProfiles": bool(validation.get("hasPeriodProfiles")),
            "physicalBoundsValid": bool(validation.get("physicalBoundsValid")),
            "capAppliedToDraws": ((prov.get("documentedCap") or {})
                                  .get("capAppliedToDraws")),
            "otDonorStatus": ((prov.get("otDonor") or {}).get("status")),
            "wholeGameTruncatedDraws": (
                ((prov.get("wholeGameFallback") or {}).get("truncatedDraws"))
                if isinstance(prov.get("wholeGameFallback"), dict) else None),
            "scenarioIdCount": len(exposure.get("scenarioIds") or []),
        })
    return {
        "fixtureVersion": package.get("fixtureVersion"),
        "contractVersion": package.get("contractVersion"),
        "scenarioCount": len(exposures),
        "scenarios": summaries,
        "allValid": True,
        "rawArraysRetainedInSummary": False,
    }


# ---------------------------------------------------------------------------
# Audit-case evidence runner
def _exposure_digest(exposure):
    payload = {key: exposure.get(key) for key in
               ("gameMinutes", "regulationMinutes", "overtimeMinutes",
                "scenarioIds", "fallbackFlags", "sourceFlags", "periodProfiles")}
    return mr.canonical_sha256(_json_safe(payload))


def run_audit_cases(candidate, base_case, *, db_path=None, targets=None,
                    target_summary=None, cap_events=None,
                    appearance_context=None):
    """Run compact deterministic audit-case checks for task-4 evidence."""
    if not isinstance(base_case, dict):
        raise ValueError("base_case must be a dict")
    scenarios = []
    if db_path is not None and targets is None:
        targets = extract_regulation_targets(db_path)
    if target_summary is None and targets is not None:
        target_summary = summarize_regulation_targets(targets)
    # 1. Target extraction hard cases (no/partial quarter, early exit, 48, multi-OT)
    if target_summary is not None:
        reasons = target_summary.get("fallbackReasons") or {}
        hard = target_summary.get("hardCases") or {}
        scenarios.append({
            "name": "no_or_partial_quarter_coverage",
            "passed": bool(target_summary.get("playedAppearances", 0) > 0),
            "evidence": {
                "fallbackRows": int(target_summary.get("fallbackRows", 0)),
                "missingQuarterRows": int(reasons.get("missing_quarter", 0)),
                "partialQuarterRows": int(reasons.get("partial_quarter_coverage", 0)),
                "nonpositiveRegulationRows": int(reasons.get("nonpositive_regulation_minutes", 0)),
                "coverage": target_summary.get("verifiedRegulationCoverage"),
                "targetMode": target_summary.get("targetMode"),
                "fallbackReasons": reasons,
            },
        })
        scenarios.append({
            "name": "early_exit_without_confirmed_reason",
            "passed": "earlyExitUnconfirmedRows" in hard,
            "evidence": {
                "earlyExitUnconfirmedRows": int(hard.get("earlyExitUnconfirmedRows", 0)),
                "rule": ("earlyExitUnconfirmed marks verified rows under 12 "
                         "regulation minutes with no recorded appearance reason; "
                         "it is audit-only and never a prediction input"),
            },
        })
        scenarios.append({
            "name": "regulation_48_and_multi_overtime_observed",
            "passed": ("regulationExactly48Rows" in hard
                       and "multiOvertimeRowsGt5Min" in hard),
            "evidence": {
                "regulationExactly48Rows": int(hard.get("regulationExactly48Rows", 0)),
                "overtimeRows": int(hard.get("overtimeRows", 0)),
                "multiOvertimeRowsGt5Min": int(hard.get("multiOvertimeRowsGt5Min", 0)),
                "maxOvertimeMinutes": (target_summary.get("overtime") or {}).get(
                    "maxOvertimeMinutes"),
                "reconciliation": target_summary.get("reconciliation"),
            },
        })
    # 2. Quantile crossing and monotone inverse interpolation
    crossing_raw = np.asarray([30.0, 5.0, 20.0, 10.0, 25.0, 15.0, 40.0])
    crossings = int(quantile_crossing_count(crossing_raw)[0])
    monotone = np.sort(np.clip(crossing_raw, MIN_POSITIVE_MINUTES,
                               REGULATION_MAX_MINUTES))
    sampled_cross = np.interp(np.asarray([0.0, 0.5, 1.0]),
                              np.asarray(DEFAULT_QUANTILES), monotone)
    scenarios.append({
        "name": "quantile_crossing_monotone_rearrangement",
        "passed": bool(crossings > 0 and np.all(np.diff(monotone) >= 0)
                       and np.all(np.diff(sampled_cross) >= 0)),
        "evidence": {
            "rawQuantiles": [float(x) for x in crossing_raw],
            "crossingCount": crossings,
            "monotoneQuantiles": [float(x) for x in monotone],
            "inverseCDFTailMethod": "linear_between_grid_flat_hold_outside",
        },
    })
    seed = int(base_case.get("seed", 20261220))
    base_exposure = candidate.predict_exposure(
        base_case, draw_count=32, seed=seed, include_period_profiles=True)
    scenarios.append({
        "name": "regulation_bounds_positive_and_profile_sum",
        "passed": bool(
            max(base_exposure["regulationMinutes"]) <= REGULATION_MAX_MINUTES + 1e-9
            and min(base_exposure["regulationMinutes"]) > 0
            and min(base_exposure["gameMinutes"]) > 0
            and max(abs(g - r - o) for g, r, o in zip(
                base_exposure["gameMinutes"], base_exposure["regulationMinutes"],
                base_exposure["overtimeMinutes"])) <= 1e-6
            and base_exposure["periodProfiles"] is not None
            and max(abs(sum(profile) - game) for profile, game in zip(
                base_exposure["periodProfiles"], base_exposure["gameMinutes"])) <= 1e-6),
        "evidence": {
            "minRegulation": float(min(base_exposure["regulationMinutes"])),
            "maxRegulation": float(max(base_exposure["regulationMinutes"])),
            "minGame": float(min(base_exposure["gameMinutes"])),
            "maxGame": float(max(base_exposure["gameMinutes"])),
            "profilesAligned": base_exposure["periodProfiles"] is not None,
            "periodLimit": PERIOD_MAX_MINUTES,
        },
    })
    # 3. Regulation clamp and exact 48-minute quarter rescaling
    clamp_test = clamp_quantiles([70.0, -5.0, 48.0], upper=REGULATION_MAX_MINUTES)
    quarters48 = rescale_regulation_quarters_batch([48.0, 0.001, 24.0],
                                                   [0.1, 0.2, 0.3, 0.4])
    scenarios.append({
        "name": "regulation_48_clamp_and_period_limits",
        "passed": bool(np.all(clamp_test <= 48.0) and np.all(clamp_test > 0)
                       and np.all(quarters48 <= PERIOD_MAX_MINUTES + 1e-9)
                       and np.max(np.abs(quarters48.sum(axis=1)
                                         - np.asarray([48.0, 0.001, 24.0]))) <= 1e-6),
        "evidence": {
            "clampedQuantiles": [float(x) for x in clamp_test],
            "quarterRows": [[float(v) for v in row] for row in quarters48],
        },
    })
    # 4. Verified retained cap valid at origin, unverified legacy claim ignored,
    # future cap ignored, date-only conservative.
    origin = str(base_case.get("origin") or "")
    target_date = str(base_case.get("targetDate") or origin[:10])
    game_id = str(base_case.get("gameId"))
    player_id = str(base_case.get("playerId"))
    verified_known = origin  # exactly at origin is allowed
    audit_cap_sha = mr.canonical_sha256({
        "audit": "verified_retained_minutes_cap", "gameId": game_id,
        "playerId": player_id, "capMinutes": 18.0})
    valid_event = {
        "gameId": game_id, "playerId": player_id,
        "capMinutes": 18.0, "knownFromRaw": verified_known,
        "claimedKnownFromRaw": verified_known,
        "availableFromRaw": verified_known, "availableUntilRaw": "",
        "observedAtRaw": verified_known, "recordedAtRaw": verified_known,
        "effectiveDate": target_date, "endDate": None,
        "eventType": "minutes_cap", "note": "audit verified retained cap",
        "revisionId": "role-rev-audit-valid-cap-0001",
        "bodySha256": audit_cap_sha,
        "provenanceStatus": "verified_publication",
        "evidenceQuality": "verified_publication",
        "availabilityBasis": "verified_claimed_publication",
        "source": "verified_source_vintage",
        "verified": True, "legacy": False, "legacyBlank": False,
        "retainedRevision": True,
        "evidenceOrigin": "retained_role_event_revision",
    }
    future_event = dict(valid_event)
    future_event["knownFromRaw"] = "2999-01-01T00:00:00+00:00"
    future_event["claimedKnownFromRaw"] = "2999-01-01T00:00:00+00:00"
    future_event["availableFromRaw"] = "2999-01-01T00:00:00+00:00"
    future_event["observedAtRaw"] = "2999-01-01T00:00:00+00:00"
    unverified_event = dict(valid_event)
    unverified_event.update({
        "verified": False,
        "provenanceStatus": "legacy_unverified_claim",
        "evidenceQuality": "documented_claim_unverified",
        "availabilityBasis": "legacy_claimed_publication_unverified",
        "observedAtRaw": "", "source": "documented_role_event",
        "revisionId": "role-rev-audit-unverified-cap-0001",
    })
    capped = candidate.predict_exposure(
        base_case, draw_count=32, seed=seed,
        cap_events=[valid_event], include_period_profiles=True)
    future = candidate.predict_exposure(
        base_case, draw_count=32, seed=seed,
        cap_events=[future_event], include_period_profiles=True)
    unverified = candidate.predict_exposure(
        base_case, draw_count=32, seed=seed,
        cap_events=[unverified_event], include_period_profiles=True)
    uncapped = candidate.predict_exposure(
        base_case, draw_count=32, seed=seed, include_period_profiles=True)
    capped_prov = capped["provenance"]["documentedCap"]
    future_prov = future["provenance"]["documentedCap"]
    unverified_prov = unverified["provenance"]["documentedCap"]
    scenarios.append({
        "name": "documented_cap_origin_validated",
        "passed": bool(
            capped_prov.get("applied") is True
            and capped_prov.get("authoritative") is True
            and capped_prov.get("originKnownFromVerifiedContext") is True
            and (capped_prov.get("consumedCapIdentity") or {}).get("revisionId")
            == "role-rev-audit-valid-cap-0001"
            and float(capped_prov.get("capMinutes")) == 18.0
            and max(capped["gameMinutes"]) <= 18.0 + 1e-9
            and float(capped_prov.get("capAppliedToDraws", 0)) >= 0
            and capped_prov.get("capAssumption")
            and future_prov.get("applied") is False
            and max(future["gameMinutes"]) > 18.0 - 1e-9),
        "evidence": {
            "validCapApplied": capped_prov.get("applied"),
            "validCapAuthoritative": capped_prov.get("authoritative"),
            "validCapAuthorityStatus": capped_prov.get("authorityStatus"),
            "validCapIdentity": capped_prov.get("consumedCapIdentity"),
            "validCapAssumption": capped_prov.get("capAssumption"),
            "capAppliedToDraws": capped_prov.get("capAppliedToDraws"),
            "capMaxGameAfterCap": max(capped["gameMinutes"]),
            "futureCapApplied": future_prov.get("applied"),
            "futureCapIgnoredReasons": future_prov.get("ignoredEvents"),
        },
    })
    scenarios.append({
        "name": "unverified_legacy_cap_not_authoritative",
        "passed": bool(
            unverified_prov.get("applied") is False
            and unverified_prov.get("authoritative") is False
            and unverified_prov.get("originKnownFromVerifiedContext") is False
            and not any(str(flag).endswith("|documented_cap_applied")
                        for flag in unverified.get("sourceFlags") or [])
            and _exposure_digest(unverified) == _exposure_digest(uncapped)),
        "evidence": {
            "unverifiedApplied": unverified_prov.get("applied"),
            "unverifiedAuthoritative": unverified_prov.get("authoritative"),
            "verifiedContextFlag": unverified_prov.get(
                "originKnownFromVerifiedContext"),
            "ignoredEvidence": unverified_prov.get("ignoredEvidence"),
            "drawsMatchUncapped": (
                _exposure_digest(unverified) == _exposure_digest(uncapped)),
            "rule": ("a legacy claimed timestamp without an observation never "
                     "becomes an authoritative cap or verified context"),
        },
    })
    date_only_event = dict(valid_event)
    date_only_event["knownFromRaw"] = origin[:10]
    date_only_event["claimedKnownFromRaw"] = origin[:10]
    date_only_event["availableFromRaw"] = origin[:10]  # date-only, conservative end-of-day
    date_only_result = find_applicable_cap([date_only_event], base_case)
    verified_result = find_applicable_cap([valid_event], base_case)
    scenarios.append({
        "name": "date_only_vs_verified_context",
        "passed": bool(verified_result.get("applied") is True
                       and verified_result.get("originKnownFromVerifiedContext") is True
                       and date_only_result.get("applied") is False
                       and date_only_result.get("originKnownFromVerifiedContext") is False),
        "evidence": {
            "verifiedKnownFromApplied": verified_result.get("applied"),
            "verifiedContextFlag": verified_result.get("originKnownFromVerifiedContext"),
            "dateOnlyKnownFromApplied": date_only_result.get("applied"),
            "dateOnlyIgnoredEvents": date_only_result.get("ignoredEvents"),
            "dateOnlyRule": ("date-only knownFrom is conservatively end of UTC "
                             "day; date-only origin is start of UTC day"),
        },
    })
    # 5. Starter/bench role-change and target-mutation non-leakage checks
    mutated = copy.deepcopy(base_case)
    mutated["outcome"] = {"starter": True, "minutes": 41.0, "boxScore": {"pts": 35}}
    mutated["actualMinutes"] = 41.0
    mutated["targetStarter"] = True
    mutated["futureInjury"] = {"status": "out"}
    mutated["knownStatus"] = dict(mutated.get("knownStatus") or {})
    mutated["knownStatus"]["reported"] = False
    mutated["knownStatus"]["category"] = None
    mutated["knownStatus"]["override"] = False
    mutated_coverage = dict(mutated.get("coverage") or {})
    mutated_coverage["statusOverride"] = False
    mutated["coverage"] = mutated_coverage
    base_again = candidate.predict_exposure(
        base_case, draw_count=32, seed=seed, include_period_profiles=True)
    mutated_exp = candidate.predict_exposure(
        mutated, draw_count=32, seed=seed, include_period_profiles=True)
    scenarios.append({
        "name": "target_minutes_starter_later_injury_non_leakage",
        "passed": bool(_exposure_digest(base_again) == _exposure_digest(base_exposure)
                       and _exposure_digest(mutated_exp) == _exposure_digest(base_exposure)),
        "evidence": {
            "baseDigest": _exposure_digest(base_exposure),
            "mutatedDigest": _exposure_digest(mutated_exp),
            "rule": ("predict_exposure accepts only pregame case features/identity; "
                     "target actual minutes, target starter, box score, future "
                     "injury and outcome fields are ignored at the origin"),
            "roleChangeProxyFeatures": [
                "team_changed_recent", "prior_team_share_of_history",
                "role_event_starter_active", "role_event_bench_active"],
            "shortGameFeatureAvailable": SHORT_GAME_FEATURE_AVAILABLE,
            "shortGameFeatureNote": SHORT_GAME_FEATURE_NOTE,
        },
    })
    # 6. Zero/history-poor all-missing fallback
    missing_case = copy.deepcopy(base_case)
    missing_case["caseId"] = _fixture_case_identity(base_case, "audit_missing")["caseId"]
    missing_case["features"] = [None] * len(base_case.get("features") or [])
    missing_case["missingness"] = [1] * len(missing_case["features"])
    missing_case["strata"] = dict(missing_case.get("strata") or {})
    missing_case["strata"]["historyBucket"] = "zero"
    missing_case["strata"]["roleBucket"] = "unknown_zero_history"
    missing_flags = dict(missing_case.get("missingnessFlags") or {})
    missing_flags["zero_history"] = True
    missing_case["missingnessFlags"] = missing_flags
    missing_exp = candidate.predict_exposure(
        missing_case, draw_count=32, seed=seed, include_period_profiles=True)
    scenarios.append({
        "name": "zero_history_missing_features_explicit_fallback",
        "passed": bool(all(missing_exp["fallbackFlags"])
                       and all("fallback" in flag for flag in missing_exp["sourceFlags"])),
        "evidence": {
            "fallbackFlagsAllTrue": all(missing_exp["fallbackFlags"]),
            "sourceFlagsExample": missing_exp["sourceFlags"][0],
            "fallbackReason": missing_exp["provenance"].get("fallbackReason"),
            "fallbackQuantiles": (missing_exp["provenance"].get("quantileDiagnostics")
                                  or {}).get("monotoneClampedQuantiles"),
        },
    })
    # 7. Doubtful/Out override preserves official zero outside exposure
    override_case = copy.deepcopy(base_case)
    override_case["coverage"] = {**dict(override_case.get("coverage") or {}),
                                 "statusOverride": True}
    override_case["knownStatus"] = {
        "reported": True, "category": "out", "override": True,
        "raw": "Out", "publishedAt": origin,
    }
    rejected = False
    try:
        candidate.predict_exposure(override_case, draw_count=8, seed=seed)
    except StatusOverrideError:
        rejected = True
    scenarios.append({
        "name": "doubtful_out_override_rejects_exposure_and_keeps_official_zero",
        "passed": bool(rejected and is_status_override_case(override_case)),
        "evidence": {
            "exposureRejected": rejected,
            "officialRule": ("existing forecast rule returns zero for Doubtful/Out "
                             "and bypasses candidates; override cases are excluded "
                             "from played-minute exposure metrics"),
        },
    })
    # 8. Multi-OT synthetic exposure and observed OT donor values
    multi_exp = _synthetic_multi_overtime_scenario(base_case, 64, 20261220)
    scenarios.append({
        "name": "multi_overtime_exposure_component",
        "passed": bool(max(multi_exp["overtimeMinutes"]) > 5.0
                       and max(abs(g - r - o) for g, r, o in zip(
                           multi_exp["gameMinutes"], multi_exp["regulationMinutes"],
                           multi_exp["overtimeMinutes"])) <= 1e-6),
        "evidence": {
            "maxOvertimeMinutes": float(max(multi_exp["overtimeMinutes"])),
            "overtimeDrawsGt5Minutes": int(sum(1 for x in multi_exp["overtimeMinutes"]
                                               if x > 5.0)),
            "totalIncludingOvertimeMax": float(max(multi_exp["gameMinutes"])),
            "otComponentSeparate": True,
        },
    })
    # 9. A05 whole-game fallback physical exposure contract:
    # 49/55/58 without observed OT support truncate to a labeled 48-minute
    # regulation-limited fallback, exact 48 and near-48 remain valid, very
    # short appearances remain positive, and a compatible observed multi-OT
    # pool supports a 55-minute draw with OT >= total - 48.
    class _AuditWholeGameCandidate(MinutesDistributionCandidate):
        def __init__(self, bases, *, ot_info=None):
            super().__init__(target_mode="whole_game_minutes_fallback")
            self.fitted = True
            self.dataset_fallback = True
            self.fallback_reason = "audit_whole_game_minutes_fallback"
            self._bases = np.asarray(bases, dtype=float)
            self._audit_ot_info = ot_info
            self.pooled_quantile_values = np.asarray(
                _static_quantiles_for(self.quantiles), dtype=float)
            self.ot_donor_available = False
            # A01c consumer-time guards apply to audit test doubles too: pin
            # explicit point-in-time fit evidence strictly before audit origins.
            self.training_cutoff = "2025-01-01"
            self._fit_execution_timestamp = "2025-01-01T12:00:00+00:00"
            self._artifact_available_at = None
            self.fit_manifest = mr.make_consumer_fit_manifest(
                model_version=self.candidateVersion,
                training_cutoff=self.training_cutoff,
                training_outcome_ids=[],
                training_outcome_date_range=None,
                feature_version=mf.FEATURE_VERSION,
                preprocessing_version="a05_audit_whole_game_test_double",
                calibration_version="none",
                execution_timestamp=self._fit_execution_timestamp,
                context="a05 audit whole-game test double")

        def _draw_base_minutes(self, case, rng, n, metadata=None):
            return {
                "basis": "whole_game_limit",
                "base": self._bases.copy(),
                "fallbackUsed": True,
                "fallbackReason": self.fallback_reason,
                "sourceLabel": "whole_game_minutes_fallback",
                "quantileDiagnostics": {"auditScenario": True},
            }

        def _resolve_ot_donor(self, case, basis):
            if self._audit_ot_info is not None:
                return self._audit_ot_info
            return super()._resolve_ot_donor(case, basis)

    whole_audit_bases = np.asarray(
        [49.0, 48.0, 55.0, 58.0, 0.001, 47.999999999999, 30.0, 24.0])
    whole_audit = _AuditWholeGameCandidate(whole_audit_bases)
    whole_audit_exp = whole_audit.predict_exposure(
        copy.deepcopy(base_case), draw_count=len(whole_audit_bases),
        seed=seed + 11, include_period_profiles=True)
    whole_audit_report = validate_minutes_exposure(
        whole_audit_exp, expected_draw_count=len(whole_audit_bases))
    observed_ot_info = {
        "rate": 0.0, "pool": (5.0, 10.0),
        "sourceFlag": "ot_donor_earlier",
        "observedSupport": True, "credibleSupport": True,
        "supportPool": (5.0, 10.0), "pooledSupportPool": (5.0, 10.0),
        "provenance": {
            "status": "stratum_pregame_earlier",
            "originFallback": False,
            "poolSource": "stratum_earlier_positive_ot_minutes",
            "observedSupport": True, "credibleSupport": True,
            "supportPoolSource": "stratum_earlier_positive_ot_minutes",
        },
    }
    supported_audit = _AuditWholeGameCandidate(
        [55.0], ot_info=observed_ot_info)
    supported_audit_exp = supported_audit.predict_exposure(
        copy.deepcopy(base_case), draw_count=1, seed=seed + 12,
        include_period_profiles=True)
    supported_audit_report = validate_minutes_exposure(
        supported_audit_exp, expected_draw_count=1)
    whole_info = whole_audit_exp["provenance"]["wholeGameFallback"]
    supported_info = supported_audit_exp["provenance"]["wholeGameFallback"]
    scenarios.append({
        "name": "whole_game_regulation_overtime_physical_contract",
        "passed": bool(
            whole_audit_report["physicalBoundsValid"]
            and whole_audit_report["regulationQuarterSumAligned"]
            and whole_info["rawDrawsAbove48"] == 3
            and whole_info["truncatedDraws"] == 3
            and whole_audit_exp["gameMinutes"][0] == REGULATION_MAX_MINUTES
            and whole_audit_exp["overtimeMinutes"][0] == 0.0
            and whole_audit_exp["gameMinutes"][1] == REGULATION_MAX_MINUTES
            and whole_audit_exp["gameMinutes"][4] == MIN_POSITIVE_MINUTES
            and any("whole_game_truncated_to_48_regulation_fallback" in flag
                    for flag in whole_audit_exp["sourceFlags"])
            and supported_audit_report["physicalBoundsValid"]
            and supported_info["truncatedDraws"] == 0
            and supported_audit_exp["gameMinutes"][0] == 55.0
            and supported_audit_exp["overtimeMinutes"][0] == 10.0
            and supported_audit_exp["regulationMinutes"][0] == 45.0),
        "evidence": {
            "rawDrawsAbove48": whole_info["rawDrawsAbove48"],
            "truncatedDraws": whole_info["truncatedDraws"],
            "truncatedFromMinutes": whole_info["truncatedFromMinutes"],
            "fallbackGameMinutes": whole_info["fallbackGameMinutes"],
            "observedSupportDraws": supported_info[
                "compatibleOvertimeSupportDraws"],
            "supportedGameMinutes": supported_audit_exp["gameMinutes"],
            "supportedOvertimeMinutes": supported_audit_exp[
                "overtimeMinutes"],
            "supportedRegulationMinutes": supported_audit_exp[
                "regulationMinutes"],
            "periodProfilesWithinBounds": whole_audit_report[
                "periodProfilesWithinBounds"],
        },
    })
    # 10. Real appearance audit-context cohort counts (role change / short game
    # / multi-OT).  This context is post-hoc audit-only and never a feature.
    if appearance_context is None and db_path is not None:
        appearance_context = extract_appearance_audit_context(db_path)
    if appearance_context is not None:
        values = list(appearance_context.values())
        role_changes = sum(1 for item in values
                           if item.get("roleChangedVsPriorAppearance"))
        starter_to_bench = sum(1 for item in values
                               if item.get("roleChangedVsPriorAppearance")
                               and item.get("previousStarter") is True
                               and item.get("starter") is False)
        bench_to_starter = sum(1 for item in values
                               if item.get("roleChangedVsPriorAppearance")
                               and item.get("previousStarter") is False
                               and item.get("starter") is True)
        short_games = sum(1 for item in values if item.get("shortGame"))
        eligibility = sum(1 for item in values if item.get("shortGameEligible"))
        multi_ot = sum(1 for item in values if item.get("multiOvertime"))
        scenarios.append({
            "name": "posthoc_appearance_audit_cohorts",
            "passed": bool(len(values) > 0),
            "evidence": {
                "auditContextOutcomes": len(values),
                "roleChangedVsPriorAppearance": role_changes,
                "starterToBenchChanges": starter_to_bench,
                "benchToStarterChanges": bench_to_starter,
                "shortGameOutcomes": short_games,
                "shortGameEligibleOutcomes": eligibility,
                "multiOvertimeOutcomes": multi_ot,
                "usageRule": ("audit-only post-hoc appearance rows; never used as "
                              "model features or origin inputs"),
                "frozenFeatureGaps": SHORT_GAME_FEATURE_NOTE,
            },
        })
    elif target_summary is not None:
        scenarios.append({
            "name": "posthoc_appearance_audit_cohorts_unavailable",
            "passed": True,
            "evidence": {
                "note": ("no appearance audit context supplied/DB path; "
                         "post-hoc audit strata are unavailable in this run"),
                "frozenFeatureGaps": SHORT_GAME_FEATURE_NOTE,
            },
        })
    return {
        "auditVersion": "part2-task4-minutes-audit-1",
        "allPassed": bool(all(item["passed"] for item in scenarios)),
        "scenarios": scenarios,
        "targetSummaryIncluded": target_summary is not None,
        "shortGameFeatureAvailable": SHORT_GAME_FEATURE_AVAILABLE,
        "shortGameFeatureNote": SHORT_GAME_FEATURE_NOTE,
    }


# ---------------------------------------------------------------------------
# CLI helpers for additive ``ml minutes-*`` commands
def _read_json_input(path):
    path = Path(path)
    if path.suffix == ".gz":
        with gzip.open(path, "rt", encoding="utf-8") as handle:
            return json.load(handle)
    return json.loads(path.read_text(encoding="utf-8"))


def _write_json_output(path, payload):
    if path is None:
        return None
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(_json_safe(payload), indent=2, sort_keys=True, allow_nan=False) + "\n",
        encoding="utf-8")
    return str(path)


def _write_targets_file(path, targets):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "targetSchemaVersion": TARGET_CONTRACT_VERSION,
        "moduleVersion": MODULE_VERSION,
        "targetCount": len(targets),
        "targets": _json_safe(targets),
    }
    text = json.dumps(payload, sort_keys=True, allow_nan=False)
    if path.suffix == ".gz":
        with gzip.open(path, "wt", encoding="utf-8") as handle:
            handle.write(text + "\n")
    else:
        path.write_text(text + "\n", encoding="utf-8")
    return str(path)


def _load_targets_file(path):
    payload = _read_json_input(path)
    if isinstance(payload, dict) and isinstance(payload.get("targets"), dict):
        return payload["targets"]
    if isinstance(payload, dict):
        return payload
    raise ValueError("targets file must contain an outcomeId-keyed object")


def _resolve_minutes_db_path(options):
    value = getattr(options, "minutes_db", None)
    if value is None:
        value = getattr(options, "db", None)
    return Path(value) if value is not None else Path(service.DEFAULT_DB)


def _resolve_minutes_targets(options):
    targets_path = getattr(options, "targets", None)
    if targets_path:
        targets = _load_targets_file(targets_path)
        source = str(targets_path)
    else:
        db_path = _resolve_minutes_db_path(options)
        targets = extract_regulation_targets(db_path)
        source = str(db_path)
    summary = summarize_regulation_targets(
        targets, coverage_threshold=REGULATION_COVERAGE_THRESHOLD,
        minimum_rows=MIN_REGULATION_ROWS)
    return targets, summary, source


def _minutes_scoring_config(options):
    scoring = str(getattr(options, "scoring", "primary") or "primary")
    if scoring == "alternate":
        return {
            "option": "alternate",
            "weights": dict(mr.ALTERNATE_WEIGHTS),
            "scoringVersion": mr.ALTERNATE_SCORING_VERSION,
            "provenance": "explicit_frozen_alternate_weights",
        }
    return {
        "option": "primary",
        "weights": dict(mr.PRIMARY_WEIGHTS),
        "scoringVersion": mr.PRIMARY_SCORING_VERSION,
        "provenance": "canonical_primary_weights_non_strict_fallback",
    }


def _load_minutes_dataset_with_targets(input_path, targets):
    dataset = mf.read_feature_dataset(input_path)
    cases = dataset["cases"]
    outcomes = attach_targets_to_outcomes(dataset["outcomes"], targets)
    for case in cases:
        if not case.get("split"):
            case["split"] = mf.split_for_date(case.get("targetDate"))
    return {
        "cases": cases,
        "outcomes": outcomes,
        "originalOutcomes": dataset["outcomes"],
        "featureColumns": dataset.get("featureColumns"),
        "manifest": dataset.get("manifest"),
    }


def _training_cases_and_outcomes(cases, outcomes):
    train_cases = [case for case in cases
                   if (case.get("split") or mf.split_for_date(case.get("targetDate")))
                   == "training"]
    ids = {str(case.get("outcomeId")) for case in train_cases}
    train_outcomes = {oid: outcomes[oid] for oid in ids if oid in outcomes}
    return train_cases, train_outcomes


def _select_audit_base_case(dataset, candidate):
    cases = list(dataset.get("cases") or [])
    preferred = []
    for case in cases:
        if is_status_override_case(case):
            continue
        features = case.get("features")
        if not isinstance(features, (list, tuple, np.ndarray)):
            continue
        if not any(_finite_number(value) is not None for value in features):
            continue
        split = case.get("split") or mf.split_for_date(case.get("targetDate"))
        strata = case.get("strata") or {}
        role = str(strata.get("roleBucket") or "").lower()
        if split == "development" and role == "starter":
            preferred.append(case)
    if not preferred:
        for case in cases:
            if is_status_override_case(case):
                continue
            features = case.get("features")
            if isinstance(features, (list, tuple, np.ndarray)) \
                    and any(_finite_number(value) is not None for value in features):
                preferred.append(case)
    if not preferred:
        raise ValueError("no eligible non-override base case available for audit")
    # Choose deterministically by descending training-free pregame expected
    # minutes proxy and earliest caseId.  Never reads outcome/target minutes.
    def score(case):
        features = case.get("features")
        for column in ("hmm_predictive_p50", "hmm_expected_minutes",
                       "ew_minutes_mean", "hist_minutes_mean_l8"):
            index = mf.FEATURE_INDEX.get(column)
            if index is not None and index < len(features):
                value = _finite_number(features[index])
                if value is not None:
                    return -float(value)
        return 0.0
    preferred.sort(key=lambda case: (score(case), str(case.get("caseId"))))
    return preferred[0]


def _compact_cli_replay_result(result, output_path):
    overall = (result.get("metrics") or {}).get("overall") or {}
    paired = {}
    for label, item in sorted((result.get("pairedComparators") or {}).items()):
        item_overall = (item.get("metrics") or {}).get("overall") or {}
        bootstrap = item.get("pairedBootstrap") or {}
        paired[label] = {
            "candidateId": item.get("candidateId"),
            "gameOverall": item_overall.get("game"),
            "regulationOverall": item_overall.get("regulation"),
            "pairedBootstrapWeekBlocks": ((bootstrap.get("weekBlockBootstrap") or {})
                                          .get("blocks")),
            "pairedBootstrapReplicates": bootstrap.get("replicates"),
        }
    return {
        "candidateId": result.get("candidateId"),
        "candidateVersion": result.get("candidateVersion"),
        "evaluationSplit": result.get("evaluationSplit"),
        "drawCount": result.get("drawCount"),
        "counts": result.get("counts"),
        "overall": overall,
        "pairedComparatorsSummary": paired,
        "capEvidence": result.get("capEvidence"),
        "roleEventCapEvents": result.get("roleEventCapEvents"),
        "roleEventCapEvidence": result.get("roleEventCapEvidence"),
        "output": output_path,
        "fullResultWritten": bool(output_path),
    }


def _compact_cli_tuning_result(result, output_path):
    return {
        "tuningVersion": result.get("tuningVersion"),
        "candidateId": result.get("candidateId"),
        "tuningTargetMode": result.get("tuningTargetMode"),
        "trainingRows": result.get("trainingRows"),
        "trainingOutcomes": result.get("trainingOutcomes"),
        "selected": result.get("selected"),
        "selectedConfig": result.get("selectedConfig"),
        "configSummary": [
            {
                "maxLeafNodes": item["maxLeafNodes"],
                "minSamplesLeaf": item["minSamplesLeaf"],
                "meanPinballLossByFold": item["meanPinballLossByFold"],
                "meanPinballLossByRows": item["meanPinballLossByRows"],
                "meanPinballLossUnweighted": item["meanPinballLossUnweighted"],
            }
            for item in result.get("configs") or []
        ],
        "elapsedSeconds": result.get("elapsedSeconds"),
        "output": output_path,
        "fullResultWritten": bool(output_path),
    }


def cli_command(options):
    """Handle additive ``minutes-*`` ML subcommands.

    Experimental only: nothing here mutates the default forecast path,
    database, API or plan files.  Source databases and datasets are opened
    read-only; all outputs are explicit caller-provided paths.
    """
    action = getattr(options, "ml_action", None)
    if isinstance(action, str) and action.startswith("minutes-oof-"):
        # A09a corrected fold-specific OOF runner/verifier (lazy import so
        # ordinary minutes/local paths never import OOF machinery).
        from . import ml_minutes_oof
        return ml_minutes_oof.cli_command(options)
    if action not in MINUTES_ACTIONS:
        raise ValueError(f"unknown minutes subcommand: {action!r}")
    if action == "minutes-extract-targets":
        db_path = _resolve_minutes_db_path(options)
        targets = extract_regulation_targets(db_path)
        summary = summarize_regulation_targets(targets)
        targets_output = getattr(options, "targets_output", None)
        targets_written = (_write_targets_file(targets_output, targets)
                           if targets_output else None)
        output_path = _write_json_output(getattr(options, "output", None), {
            "command": action,
            "moduleVersion": MODULE_VERSION,
            "db": str(db_path),
            "targetSummary": summary,
            "targetsOutput": targets_written,
            "targetsOutputSha256": (_sha256_file(Path(targets_written))
                                    if targets_written else None),
        })
        result = {
            "command": action,
            "moduleVersion": MODULE_VERSION,
            "db": str(db_path),
            "targetSummary": summary,
            "targetsOutput": targets_written,
            "targetsOutputSha256": (_sha256_file(Path(targets_written))
                                    if targets_written else None),
            "output": output_path,
        }
        return result
    if action == "minutes-tune":
        dataset = mf.read_feature_dataset(options.input)
        targets, target_summary, target_source = _resolve_minutes_targets(options)
        augmented = attach_targets_to_outcomes(dataset["outcomes"], targets)
        cases = dataset["cases"]
        for case in cases:
            if not case.get("split"):
                case["split"] = mf.split_for_date(case.get("targetDate"))
        train_cases, train_outcomes = _training_cases_and_outcomes(cases, augmented)
        scoring = _minutes_scoring_config(options)
        result = tune_minutes_head(
            train_cases, train_outcomes, feature_columns=mf.FEATURE_COLUMNS,
            metadata={
                "targetSummary": target_summary,
                "targetSource": target_source,
                "scoringVersion": scoring["scoringVersion"],
                "scoringSource": scoring["provenance"],
                "input": str(options.input),
            })
        result["targetSummary"] = target_summary
        result["targetSource"] = target_source
        result["input"] = str(options.input)
        result["scoringVersion"] = scoring["scoringVersion"]
        result["scoringSource"] = scoring["provenance"]
        output_path = _write_json_output(getattr(options, "output", None), result)
        if output_path:
            return _compact_cli_tuning_result(result, output_path)
        return result
    if action == "minutes-fit":
        dataset = mf.read_feature_dataset(options.input)
        targets, target_summary, target_source = _resolve_minutes_targets(options)
        augmented = attach_targets_to_outcomes(dataset["outcomes"], targets)
        cases = dataset["cases"]
        for case in cases:
            if not case.get("split"):
                case["split"] = mf.split_for_date(case.get("targetDate"))
        train_cases, train_outcomes = _training_cases_and_outcomes(cases, augmented)
        if not train_cases:
            raise ValueError("no training-split cases in input dataset")
        scoring = _minutes_scoring_config(options)
        settings = dict(HGB_BASE_SETTINGS)
        tuning_path = getattr(options, "tuning", None)
        if tuning_path:
            tuning_payload = _read_json_input(tuning_path)
            selected = tuning_payload.get("selectedConfig") or {}
            if "max_leaf_nodes" in selected:
                settings["max_leaf_nodes"] = int(selected["max_leaf_nodes"])
            if "min_samples_leaf" in selected:
                settings["min_samples_leaf"] = int(selected["min_samples_leaf"])
            tuning_meta = {
                "source": str(tuning_path),
                "tuningVersion": tuning_payload.get("tuningVersion"),
                "selected": tuning_payload.get("selected"),
                "selectedConfig": selected,
                "tuningTargetMode": tuning_payload.get("tuningTargetMode"),
                "selectionProtocol": tuning_payload.get("protocol"),
            }
        else:
            tuning_meta = {
                "source": "default_task2_initial_settings_not_tuned",
                "selectedConfig": {
                    "max_leaf_nodes": int(settings["max_leaf_nodes"]),
                    "min_samples_leaf": int(settings["min_samples_leaf"]),
                },
            }
        cutoff = str(getattr(options, "training_cutoff", None)
                     or mf.SPLIT_TRAINING[1])
        metadata = {
            "targetSummary": target_summary,
            "targetSource": target_source,
            "scoringVersion": scoring["scoringVersion"],
            "scoringSource": scoring["provenance"],
            "input": str(options.input),
            "tuning": tuning_meta,
            "featureLevel": FEATURE_LEVEL,
            "featureGapNotes": {
                "shortGameAndTeammates": SHORT_GAME_FEATURE_NOTE,
                "capsAndRestrictions": (
                    "only origin-verified retained role-event revisions may be "
                    "applied authoritatively post-head to exposure draws with "
                    "consumed cap identity; explicit caller caps are diagnostic; "
                    "frozen schema has only aggregate role_event_* columns, not "
                    "cap/restriction inputs"),
            },
            "capEvidenceContractVersion": CAP_EVIDENCE_CONTRACT_VERSION,
            "capEvidencePolicy": cap_evidence_policy(),
            "inputsNeverUsed": [
                "target_game_actual_minutes", "target_game_actual_starter",
                "target_game_margin", "future_injury_or_availability",
                "outcome_box_score",
            ],
        }
        candidate = MinutesBoostedCandidate(
            quantiles=DEFAULT_QUANTILES,
            feature_columns=DEFAULT_FEATURE_COLUMNS,
            hgb_settings=settings)
        mr.fit_candidate_shared(
            candidate, train_cases, train_outcomes,
            scoring_weights=scoring["weights"],
            feature_columns=mf.FEATURE_COLUMNS, training_cutoff=cutoff)
        candidate.attach_fit_metadata(metadata)
        saved = save_minutes_artifact(
            options.artifact, candidate,
            scoring_version=scoring["scoringVersion"])
        loaded = load_minutes_artifact(options.artifact)
        sample_cases = []
        for case in cases:
            if is_status_override_case(case):
                continue
            try:
                candidate._validate_prediction_evidence(case)
            except mr.ConsumerEvidenceError:
                continue
            sample_cases.append(case)
            if len(sample_cases) == 2:
                break
        roundtrip_matches = True
        for sample in sample_cases:
            seed = int(sample.get("seed", 0))
            a = candidate.predict_exposure(sample, draw_count=16, seed=seed,
                                           include_period_profiles=False)
            b = loaded.predict_exposure(sample, draw_count=16, seed=seed,
                                        include_period_profiles=False)
            if _exposure_digest(a) != _exposure_digest(b):
                roundtrip_matches = False
                break
        artifact_dir = Path(options.artifact)
        files = {}
        for name in ("artifact_manifest.json", "payload.json", "arrays.npz"):
            item = artifact_dir / name
            if item.exists():
                files[name] = {"bytes": item.stat().st_size,
                               "sha256": _sha256_file(item)}
        result = {
            "command": action,
            "moduleVersion": MODULE_VERSION,
            "capEvidenceContractVersion": CAP_EVIDENCE_CONTRACT_VERSION,
            "capEvidencePolicy": cap_evidence_policy(),
            "candidateId": candidate.candidateId,
            "candidateVersion": candidate.candidateVersion,
            "input": str(options.input),
            "targetSource": target_source,
            "targetSummary": target_summary,
            "scoringVersion": scoring["scoringVersion"],
            "scoringSource": scoring["provenance"],
            "trainingCutoff": candidate.training_cutoff,
            "trainingCases": len(train_cases),
            "trainingOutcomes": len(train_outcomes),
            "trainingSummary": candidate.training_summary,
            "tuning": tuning_meta,
            "artifact": str(artifact_dir),
            "artifactFiles": files,
            "artifactManifestContract": saved["manifest"].get("artifactContractVersion"),
            "artifactManifestSha256": saved["manifest"].get("manifestSha256"),
            "artifactArrayCount": saved["arrayCount"],
            "roundtripExposureMatches": roundtrip_matches,
            "featureCount": len(candidate.feature_columns),
            "featureLevel": FEATURE_LEVEL,
        }
        output_path = _write_json_output(getattr(options, "summary_output", None),
                                         result)
        result["summaryOutput"] = output_path
        return result
    if action == "minutes-replay":
        split = str(getattr(options, "split", "development") or "development")
        if split == "reserved_diagnostic":
            raise ValueError(
                "reserved_diagnostic is not an untouched holdout and must not be "
                "used for task-4 tuning or claims; use development")
        candidate = load_minutes_artifact(options.artifact)
        dataset = mf.read_feature_dataset(options.input)
        targets, target_summary, target_source = _resolve_minutes_targets(options)
        augmented = attach_targets_to_outcomes(dataset["outcomes"], targets)
        cases = dataset["cases"]
        for case in cases:
            if not case.get("split"):
                case["split"] = mf.split_for_date(case.get("targetDate"))
        scoring = _minutes_scoring_config(options)
        paired = {}
        if not bool(getattr(options, "skip_comparators", False)):
            train_cases, train_outcomes = _training_cases_and_outcomes(cases, augmented)
            comparators = comparator_candidates(
                quantiles=candidate.quantiles,
                feature_columns=DEFAULT_FEATURE_COLUMNS)
            for name, comparator in comparators.items():
                comparator.fit(
                    train_cases, train_outcomes,
                    case_weights=[float(case.get("caseWeight", 1.0))
                                  for case in train_cases],
                    feature_columns=mf.FEATURE_COLUMNS,
                    training_cutoff=candidate.training_cutoff,
                    metadata={"targetSummary": target_summary})
                paired[name] = comparator
        db_path = _resolve_minutes_db_path(options)
        appearance_context = None
        if not bool(getattr(options, "skip_appearance_audit", False)):
            appearance_context = extract_appearance_audit_context(db_path)
        cap_events = load_role_event_cap_events(db_path)
        cap_summary = summarize_role_event_cap_events(cap_events)
        result = run_minutes_replay(
            candidate, cases, augmented, evaluation_split=split,
            draw_count=int(getattr(options, "draw_count", 320) or 320),
            paired_candidates=paired,
            cap_events=cap_events,
            cap_authority_mode="authoritative",
            appearance_context=appearance_context,
            include_period_profiles=bool(
                getattr(options, "include_period_profiles", False)),
            bootstrap_replicates=int(
                getattr(options, "bootstrap_replicates", 1000) or 1000),
            max_cases=getattr(options, "max_cases", None),
            return_case_records=bool(getattr(options, "include_case_records", False)))
        result["targetSummary"] = target_summary
        result["targetSource"] = target_source
        result["scoringVersion"] = scoring["scoringVersion"]
        result["scoringSource"] = scoring["provenance"]
        result["artifact"] = str(options.artifact)
        result["artifactManifestSha256"] = (
            candidate.artifact_manifest or {}).get("manifestSha256")
        result["appearanceAuditContextOutcomes"] = (
            len(appearance_context) if appearance_context is not None else None)
        result["capEvidenceContractVersion"] = CAP_EVIDENCE_CONTRACT_VERSION
        result["capEvidencePolicy"] = cap_evidence_policy()
        result["roleEventCapEvents"] = len(cap_events)
        result["roleEventCapEvidence"] = cap_summary
        result["periodProfilesInReplay"] = bool(
            getattr(options, "include_period_profiles", False))
        output_path = _write_json_output(getattr(options, "output", None), result)
        if output_path:
            return _compact_cli_replay_result(result, output_path)
        return result
    if action == "minutes-export-fixtures":
        candidate = load_minutes_artifact(options.artifact)
        fixture_path = Path(
            getattr(options, "fixture_package", None)
            or (Path(__file__).resolve().parent / "fixtures" / "part2_task1"
                    / "feature_fixture.json"))
        fixture_pkg = mf.load_fixture_package(fixture_path)
        fixture_ds = mf.build_fixture_dataset(fixture_pkg, "fixture_primary")
        eligible_cases = []
        labels = []
        skipped_overrides = []
        for index, case in enumerate(fixture_ds["cases"]):
            if is_status_override_case(case):
                skipped_overrides.append(str(case.get("caseId")))
                continue
            eligible_cases.append(case)
            labels.append(f"fixture_case_{index + 1}")
        package = build_minutes_fixture_package(
            candidate, eligible_cases, draw_count=int(
                getattr(options, "draw_count", 320) or 320),
            labels=labels, include_synthetic=True,
            seed_offset=int(getattr(options, "seed_offset", 0) or 0))
        package["sourceFixturePackage"] = {
            "path": str(fixture_path),
            "sha256": _sha256_file(fixture_path),
            "fixtureVersion": fixture_pkg.get("fixtureVersion"),
            "skippedStatusOverrideCases": skipped_overrides,
            "eligibleCaseCount": len(eligible_cases),
        }
        package["artifact"] = {
            "path": str(options.artifact),
            "manifestSha256": (candidate.artifact_manifest or {}).get("manifestSha256"),
            "candidateId": candidate.candidateId,
            "candidateVersion": candidate.candidateVersion,
            "trainingCutoff": candidate.training_cutoff,
        }
        output_path = _write_json_output(options.output, package)
        summary = summarize_minutes_fixture_package(package)
        summary["output"] = output_path
        summary["outputBytes"] = Path(output_path).stat().st_size
        summary["outputSha256"] = _sha256_file(Path(output_path))
        summary["sourceFixturePackage"] = package["sourceFixturePackage"]
        summary["artifact"] = package["artifact"]
        summary_output = _write_json_output(
            getattr(options, "summary_output", None), summary)
        summary["summaryOutput"] = summary_output
        manifest_payload = {
            "fixtureVersion": package["fixtureVersion"],
            "contractVersion": package["contractVersion"],
            "moduleVersion": MODULE_VERSION,
            "candidateId": candidate.candidateId,
            "candidateVersion": candidate.candidateVersion,
            "trainingCutoff": candidate.training_cutoff,
            "artifact": package["artifact"],
            "fixturePackage": {
                "path": output_path,
                "bytes": Path(output_path).stat().st_size,
                "sha256": summary["outputSha256"],
                "scenarioCount": package["scenarioCount"],
                "exposureLabels": package["exposureLabels"],
                "drawCount": package["drawCount"],
            },
            "sharedExposureContract": mr.EXPOSURE_CONTRACT_VERSION,
            "minuteDrawsFields": ["gameMinutes", "regulationMinutes", "overtimeMinutes"],
            "periodProfileOrder": ["q1Minutes", "q2Minutes", "q3Minutes",
                                   "q4Minutes", "overtimeMinutes"],
            "assumptions": [
                "play-conditioned positive-minute exposure",
                "documented cap fixture uses caller-supplied cap assumed valid at origin",
                "synthetic multi-overtime / 48-minute scenarios are contract fixtures, not fitted claims",
                "artifact opens read-only; inference never writes to the artifact",
            ],
        }
        manifest_output = _write_json_output(
            getattr(options, "manifest_output", None), manifest_payload)
        manifest_payload["manifestOutput"] = manifest_output
        summary["manifestOutput"] = manifest_output
        if manifest_output:
            _write_json_output(getattr(options, "manifest_output", None),
                               manifest_payload)
        return summary
    if action == "minutes-audit-cases":
        candidate = load_minutes_artifact(options.artifact)
        targets, target_summary, target_source = _resolve_minutes_targets(options)
        input_path = getattr(options, "input", None)
        if input_path:
            dataset = _load_minutes_dataset_with_targets(input_path, targets)
        else:
            fixture_path = Path(
                getattr(options, "fixture_package", None)
                or (Path(__file__).resolve().parent / "fixtures" / "part2_task1"
                        / "feature_fixture.json"))
            fixture_pkg = mf.load_fixture_package(fixture_path)
            fixture_ds = mf.build_fixture_dataset(fixture_pkg, "fixture_primary")
            dataset = {"cases": fixture_ds["cases"]}
        base_case = _select_audit_base_case(dataset, candidate)
        db_path = _resolve_minutes_db_path(options)
        db_available = db_path.exists()
        appearance_context = (extract_appearance_audit_context(db_path)
                              if db_available else None)
        audit_cap_events = (load_role_event_cap_events(db_path)
                           if db_available else [])
        result = run_audit_cases(
            candidate, base_case,
            db_path=db_path if db_available else None,
            targets=targets, target_summary=target_summary,
            cap_events=audit_cap_events,
            appearance_context=appearance_context)
        result["command"] = action
        result["moduleVersion"] = MODULE_VERSION
        result["capEvidenceContractVersion"] = CAP_EVIDENCE_CONTRACT_VERSION
        result["capEvidencePolicy"] = cap_evidence_policy()
        result["roleEventCapEvidence"] = summarize_role_event_cap_events(
            audit_cap_events)
        result["candidateId"] = candidate.candidateId
        result["candidateVersion"] = candidate.candidateVersion
        result["artifact"] = str(options.artifact)
        result["artifactManifestSha256"] = (
            candidate.artifact_manifest or {}).get("manifestSha256")
        result["targetSource"] = target_source
        result["targetSummary"] = target_summary
        result["baseCase"] = {
            "caseId": base_case.get("caseId"),
            "outcomeId": base_case.get("outcomeId"),
            "origin": base_case.get("origin"),
            "targetDate": base_case.get("targetDate"),
            "gameId": base_case.get("gameId"),
            "playerId": base_case.get("playerId"),
            "seed": base_case.get("seed"),
        }
        result["appearanceAuditContextOutcomes"] = (
            len(appearance_context) if appearance_context is not None else None)
        output_path = _write_json_output(getattr(options, "output", None), result)
        result["output"] = output_path
        return result
    raise ValueError(f"unknown minutes subcommand: {action!r}")
