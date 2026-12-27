"""Inclusive attainment threshold statistics for forecasts and history.

Attainment uses ``value >= threshold`` and is intentionally separate from the
strict Lock-In comparison ``FPTS > scoreToBeat``.  Forecast probabilities are
always derived from the final weighted/resampled simulated lines that produced
the published quantiles; they are never estimated from quantiles.  Saved
fixed-threshold evidence lets retained forecasts report the standard
thresholds after full draws expire while custom thresholds remain explicitly
labelled unavailable instead of being fabricated.
"""
from __future__ import annotations

import math
from collections import defaultdict
from datetime import date

import numpy as np

VERSION = "threshold-stats-1"
HISTORY_VERSION = "threshold-history-1"
DEFAULT_FPTS_THRESHOLDS = (20.0, 22.0, 25.0, 30.0)
DEFAULT_MINUTES_THRESHOLDS = (25.0, 30.0)
OPERATOR = ">="
MAX_THRESHOLDS = 50
MIN_RELIABILITY_SAMPLE = 30
SHORT_APPEARANCE_MINUTES = 20.0
VERIFIED_NON_APPEARANCE_STATUSES = {
    "dnp", "dnd", "inactive", "nwt", "out", "did_not_play", "did not play",
}
DEFAULT_FIXED_THRESHOLDS = {
    "fpts": [float(value) for value in DEFAULT_FPTS_THRESHOLDS],
    "minutes": [float(value) for value in DEFAULT_MINUTES_THRESHOLDS],
}
RELIABILITY_BINS = 5


def _finite_number(value, label):
    if isinstance(value, bool):
        raise ValueError(f"{label} must be a finite number")
    try:
        number = float(value)
    except (TypeError, ValueError):
        raise ValueError(f"{label} must be a finite number") from None
    if not math.isfinite(number):
        raise ValueError(f"{label} must be a finite number")
    return number


def parse_thresholds(raw, *, label="thresholds", default=(), allow_negative=True):
    """Validate and normalize a threshold list from CLI/API/helper input.

    Strings are comma-separated numbers.  Duplicates are removed while
    preserving input order.  Non-finite values are always rejected; negative
    values are rejected for minutes thresholds.  An omitted/``None`` value
    returns ``default``.
    """
    if raw is None:
        return [float(value) for value in default]
    if isinstance(raw, str):
        tokens = [token.strip() for token in raw.split(",")]
        if not tokens or any(token == "" for token in tokens):
            raise ValueError(f"{label} must be a comma-separated list of finite numbers")
        items = tokens
    elif isinstance(raw, (int, float)) and not isinstance(raw, bool):
        items = [raw]
    else:
        try:
            items = list(raw)
        except TypeError:
            raise ValueError(f"{label} must be a comma-separated list of finite numbers") from None
    if not items:
        raise ValueError(f"{label} must contain at least one threshold")
    if len(items) > MAX_THRESHOLDS:
        raise ValueError(f"{label} supports at most {MAX_THRESHOLDS} thresholds")
    result = []
    for item in items:
        number = _finite_number(item, f"{label} values")
        if not allow_negative and number < 0:
            raise ValueError(f"{label} cannot be negative")
        if number not in result:
            result.append(number)
    return result


def parse_fpts_thresholds(raw):
    return parse_thresholds(
        raw, label="fptsThresholds", default=DEFAULT_FPTS_THRESHOLDS, allow_negative=True)


def parse_minutes_thresholds(raw):
    return parse_thresholds(
        raw, label="minutesThresholds", default=DEFAULT_MINUTES_THRESHOLDS,
        allow_negative=False)


def _finite_values(values):
    output = []
    for value in values or ():
        if isinstance(value, bool):
            continue
        try:
            number = float(value)
        except (TypeError, ValueError):
            continue
        if math.isfinite(number):
            output.append(number)
    return output


def _quantiles(values):
    clean = _finite_values(values)
    if not clean:
        return {"p10": None, "p25": None, "p50": None, "p75": None, "p90": None,
                "min": None, "max": None, "sampleSize": 0}
    q10, q25, q50, q75, q90 = np.quantile(clean, [.10, .25, .50, .75, .90])
    return {
        "p10": round(float(q10), 2), "p25": round(float(q25), 2),
        "p50": round(float(q50), 2), "p75": round(float(q75), 2),
        "p90": round(float(q90), 2), "min": round(float(min(clean)), 2),
        "max": round(float(max(clean)), 2), "sampleSize": len(clean),
    }


def _probability_entries(values, thresholds, *, source=None, unavailable_reason=None):
    clean = _finite_values(values)
    entries = []
    for threshold in thresholds:
        threshold = float(threshold)
        if clean:
            hits = sum(1 for value in clean if value >= threshold)
            probability = round(hits / len(clean), 6)
            entry = {
                "threshold": threshold, "operator": OPERATOR,
                "probability": probability, "rate": probability,
                "hits": hits, "draws": len(clean), "sampleSize": len(clean),
                "available": True,
            }
            if source:
                entry["source"] = source
        else:
            entry = {
                "threshold": threshold, "operator": OPERATOR,
                "probability": None, "rate": None, "hits": None,
                "draws": 0, "sampleSize": 0, "available": False,
                "reason": unavailable_reason or "NO_SIMULATED_DRAWS",
            }
        entries.append(entry)
    return entries


def _family_from_draws(values, thresholds, *, quantiles=None, source="saved_simulated_draws"):
    clean = _finite_values(values)
    summary = quantiles if quantiles is not None else _quantiles(clean)
    entries = _probability_entries(clean, thresholds, source=source)
    return {
        "available": bool(clean), "operator": OPERATOR,
        "probabilityBasis": source if clean else "unavailable",
        "source": source if clean else "none",
        "coverage": "available" if clean else "unavailable",
        "coverageReason": None if clean else "NO_SIMULATED_DRAWS",
        "thresholds": entries,
        "p10": summary.get("p10"), "p25": summary.get("p25"),
        "p50": summary.get("p50"), "p75": summary.get("p75"),
        "p90": summary.get("p90"),
        "quantiles": {key: summary.get(key) for key in ("p10", "p25", "p50", "p75", "p90")},
    }


def _base_metadata(*, scoring_version, model_version=None, issued_at=None, basis):
    return {
        "version": VERSION,
        "basis": basis,
        "operator": OPERATOR,
        "scoringVersion": scoring_version,
        "modelVersion": model_version,
        "issuedAt": issued_at,
        "separateFromStrictLockIn": (
            "Attainment uses FPTS/minutes >= threshold; Lock-In pBeatsScoreIfPlays "
            "remains strict FPTS > scoreToBeat."),
    }


def forecast_statistics(fpts_draws, minutes_draws, *, scoring_version,
                        model_version=None, issued_at=None,
                        fpts_thresholds=None, minutes_thresholds=None):
    """Compute inclusive attainment from final simulated lines.

    ``fpts_draws`` must already be scored with the league weights and
    post-calibration; ``minutes_draws`` must be aligned with those same final
    draws (for example the ``min`` values from the resampled lines).
    """
    fpts_t = parse_fpts_thresholds(fpts_thresholds)
    minutes_t = parse_minutes_thresholds(minutes_thresholds)
    fpts_clean = _finite_values(fpts_draws)
    minutes_clean = _finite_values(minutes_draws)
    fpts_summary = _quantiles(fpts_clean)
    minutes_summary = _quantiles(minutes_clean)
    fpts = _family_from_draws(fpts_clean, fpts_t, quantiles=fpts_summary)
    minutes = _family_from_draws(minutes_clean, minutes_t, quantiles=minutes_summary)
    both = fpts["available"] and minutes["available"]
    coverage = "available" if both else ("partial" if (fpts["available"] or minutes["available"])
                                         else "unavailable")
    reason = None
    if not both:
        missing = []
        if not fpts["available"]:
            missing.append("FPTS_DRAWS_UNAVAILABLE")
        if not minutes["available"]:
            missing.append("MINUTES_DRAWS_UNAVAILABLE")
        reason = ",".join(missing)
    return {
        **_base_metadata(scoring_version=scoring_version, model_version=model_version,
                         issued_at=issued_at, basis="full_game_conditional_if_plays"),
        "draws": len(fpts_clean) if fpts_clean else len(minutes_clean),
        "source": ("final_weighted_resampled_draws" if both else
                   "final_weighted_resampled_draws_partial" if (fpts_clean or minutes_clean)
                   else "none"),
        "coverage": coverage,
        "coverageReason": reason,
        "fixedThresholds": {
            "fpts": [float(value) for value in DEFAULT_FPTS_THRESHOLDS],
            "minutes": [float(value) for value in DEFAULT_MINUTES_THRESHOLDS],
        },
        "fpts": fpts,
        "minutes": minutes,
        "distributionEvidence": {
            "fpts": {"draws": len(fpts_clean), **fpts_summary},
            "minutes": {"draws": len(minutes_clean), **minutes_summary},
        },
    }


def official_zero_statistics(*, scoring_version, model_version=None, issued_at=None,
                             fpts_thresholds=None, minutes_thresholds=None):
    """Official Doubtful/Out point mass: FPTS is exactly zero; minutes unavailable."""
    fpts_t = parse_fpts_thresholds(fpts_thresholds)
    minutes_t = parse_minutes_thresholds(minutes_thresholds)
    fpts_entries = []
    for threshold in fpts_t:
        threshold = float(threshold)
        hit = 1 if 0.0 >= threshold else 0
        fpts_entries.append({
            "threshold": threshold, "operator": OPERATOR,
            "probability": float(hit), "rate": float(hit),
            "hits": hit, "draws": 1, "sampleSize": 1, "available": True,
            "deterministic": True, "source": "official_status_zero",
        })
    minutes_entries = [{
        "threshold": float(threshold), "operator": OPERATOR,
        "probability": None, "rate": None, "hits": None, "draws": 0,
        "sampleSize": 0, "available": False,
        "reason": "OFFICIAL_STATUS_ZERO_MINUTES_UNAVAILABLE",
    } for threshold in minutes_t]
    return {
        **_base_metadata(scoring_version=scoring_version, model_version=model_version,
                         issued_at=issued_at, basis="official_status_zero"),
        "draws": 0,
        "source": "official_status_zero_point_mass",
        "coverage": "partial",
        "coverageReason": "OFFICIAL_STATUS_ZERO_MINUTES_UNAVAILABLE",
        "fixedThresholds": {
            "fpts": [float(value) for value in DEFAULT_FPTS_THRESHOLDS],
            "minutes": [float(value) for value in DEFAULT_MINUTES_THRESHOLDS],
        },
        "fpts": {
            "available": True, "operator": OPERATOR,
            "probabilityBasis": "official_status_zero", "source": "official_status_zero",
            "deterministicValue": 0.0, "coverage": "available", "coverageReason": None,
            "thresholds": fpts_entries,
            "p10": 0.0, "p25": 0.0, "p50": 0.0, "p75": 0.0, "p90": 0.0,
            "quantiles": {"p10": 0.0, "p25": 0.0, "p50": 0.0, "p75": 0.0, "p90": 0.0},
        },
        "minutes": {
            "available": False, "operator": OPERATOR,
            "probabilityBasis": "unavailable", "source": "none",
            "coverage": "unavailable",
            "coverageReason": "OFFICIAL_STATUS_ZERO_MINUTES_UNAVAILABLE",
            "reason": "OFFICIAL_STATUS_ZERO_MINUTES_UNAVAILABLE",
            "thresholds": minutes_entries,
            "p10": None, "p25": None, "p50": None, "p75": None, "p90": None,
            "quantiles": {"p10": None, "p25": None, "p50": None, "p75": None, "p90": None},
        },
        "distributionEvidence": {
            "fpts": {"deterministic": True, "value": 0.0, "draws": 0},
            "minutes": {"available": False,
                        "reason": "OFFICIAL_STATUS_ZERO_MINUTES_UNAVAILABLE"},
        },
    }


def unavailable_statistics(*, scoring_version, model_version=None, issued_at=None,
                           fpts_thresholds=None, minutes_thresholds=None,
                           reason="FORECAST_UNAVAILABLE", basis="unavailable"):
    fpts_t = parse_fpts_thresholds(fpts_thresholds)
    minutes_t = parse_minutes_thresholds(minutes_thresholds)
    minutes_entries = [{
        "threshold": float(threshold), "operator": OPERATOR,
        "probability": None, "rate": None, "hits": None, "draws": 0,
        "sampleSize": 0, "available": False, "reason": reason,
    } for threshold in minutes_t]
    return {
        **_base_metadata(scoring_version=scoring_version, model_version=model_version,
                         issued_at=issued_at, basis=basis),
        "draws": 0, "source": "none", "coverage": "unavailable",
        "coverageReason": reason,
        "fixedThresholds": {
            "fpts": [float(value) for value in DEFAULT_FPTS_THRESHOLDS],
            "minutes": [float(value) for value in DEFAULT_MINUTES_THRESHOLDS],
        },
        "fpts": {
            "available": False, "operator": OPERATOR,
            "probabilityBasis": "unavailable", "source": "none",
            "coverage": "unavailable", "coverageReason": reason,
            "thresholds": [{
                "threshold": float(threshold), "operator": OPERATOR,
                "probability": None, "rate": None, "hits": None, "draws": 0,
                "sampleSize": 0, "available": False, "reason": reason,
            } for threshold in fpts_t],
            "p10": None, "p25": None, "p50": None, "p75": None, "p90": None,
            "quantiles": {"p10": None, "p25": None, "p50": None, "p75": None, "p90": None},
        },
        "minutes": {
            "available": False, "operator": OPERATOR,
            "probabilityBasis": "unavailable", "source": "none",
            "coverage": "unavailable", "coverageReason": reason,
            "thresholds": minutes_entries,
            "p10": None, "p25": None, "p50": None, "p75": None, "p90": None,
            "quantiles": {"p10": None, "p25": None, "p50": None, "p75": None, "p90": None},
        },
        "distributionEvidence": {
            "fpts": {"available": False, "reason": reason},
            "minutes": {"available": False, "reason": reason},
        },
    }


def _stored_threshold_lookup(stored_family):
    lookup = {}
    for entry in (stored_family or {}).get("thresholds") or ():
        if not isinstance(entry, dict):
            continue
        try:
            threshold = float(entry.get("threshold"))
        except (TypeError, ValueError):
            continue
        probability = entry.get("probability")
        if probability is None:
            continue
        try:
            probability = float(probability)
        except (TypeError, ValueError):
            continue
        if math.isfinite(probability):
            lookup[threshold] = entry
    return lookup


def _stored_family_for_view(stored_family, requested, *, family_name, stored_present,
                            scoring_version, model_version, issued_at, basis):
    """Serve fixed stored thresholds or explicitly label missing evidence."""
    stored_family = stored_family if isinstance(stored_family, dict) else {}
    lookup = _stored_threshold_lookup(stored_family)
    entries = []
    served = 0
    for threshold in requested:
        threshold = float(threshold)
        match = None
        for stored_threshold, entry in lookup.items():
            if abs(stored_threshold - threshold) <= 1e-9:
                match = entry
                break
        if match is not None:
            served += 1
            entries.append({
                "threshold": threshold, "operator": OPERATOR,
                "probability": round(float(match["probability"]), 6),
                "rate": round(float(match["probability"]), 6),
                "hits": match.get("hits"), "draws": match.get("draws"),
                "sampleSize": match.get("sampleSize", match.get("draws")),
                "available": True, "source": "stored_fixed_thresholds",
            })
        else:
            reason = ("THRESHOLD_NOT_IN_STORED_FIXED_EVIDENCE_DRAWS_EXPIRED"
                      if stored_present else "FORECAST_THRESHOLD_EVIDENCE_UNAVAILABLE")
            entries.append({
                "threshold": threshold, "operator": OPERATOR,
                "probability": None, "rate": None, "hits": None, "draws": None,
                "sampleSize": None, "available": False,
                "coverage": "expired" if stored_present else "unavailable",
                "reason": reason,
            })
    if served == len(requested):
        coverage = "available"
        reason = None
        source = "stored_fixed_thresholds"
    elif served > 0:
        coverage = "partial"
        reason = "SOME_THRESHOLDS_NOT_IN_STORED_FIXED_EVIDENCE"
        source = "stored_fixed_thresholds"
    elif stored_present:
        coverage = "expired"
        reason = "THRESHOLD_NOT_IN_STORED_FIXED_EVIDENCE_DRAWS_EXPIRED"
        source = "stored_fixed_thresholds"
    else:
        coverage = "unavailable"
        reason = "FORECAST_THRESHOLD_EVIDENCE_UNAVAILABLE"
        source = "none"
    summary = stored_family.get("quantiles") if isinstance(stored_family.get("quantiles"), dict) else {}
    family = {
        "available": served > 0,
        "operator": OPERATOR,
        "probabilityBasis": source if served else "unavailable",
        "source": source,
        "coverage": coverage,
        "coverageReason": reason,
        "thresholds": entries,
        "p10": summary.get("p10", stored_family.get("p10")),
        "p25": summary.get("p25", stored_family.get("p25")),
        "p50": summary.get("p50", stored_family.get("p50")),
        "p75": summary.get("p75", stored_family.get("p75")),
        "p90": summary.get("p90", stored_family.get("p90")),
        "quantiles": {key: summary.get(key, stored_family.get(key))
                      for key in ("p10", "p25", "p50", "p75", "p90")},
    }
    return family, served


def forecast_view_statistics(game, *, scoring_version=None, fpts_thresholds=None,
                             minutes_thresholds=None):
    """Return public attainment statistics for one saved forecast.

    Exact probabilities come from the saved final draws when available.  If
    full draws are missing (expired draw evidence or a legacy snapshot), only
    fixed stored thresholds are served from saved evidence; custom thresholds
    return an explicit unavailable/expired result and are never estimated from
    published quantiles.
    """
    fpts_t = parse_fpts_thresholds(fpts_thresholds)
    minutes_t = parse_minutes_thresholds(minutes_thresholds)
    stored = game.get("thresholdStats") if isinstance(game.get("thresholdStats"), dict) else None
    stored_scoring = stored.get("scoringVersion") if stored else None
    effective_scoring = scoring_version or stored_scoring
    model_version = (stored or {}).get("modelVersion") or game.get("modelVersion")
    issued_at = game.get("issuedAt") or (stored or {}).get("issuedAt")
    basis = game.get("forecastBasis")
    if basis == "official_status_zero":
        result = official_zero_statistics(
            scoring_version=effective_scoring, model_version=model_version,
            issued_at=issued_at, fpts_thresholds=fpts_t, minutes_thresholds=minutes_t)
        if stored:
            result["storedEvidence"] = {
                "present": True,
                "fixedThresholds": stored.get("fixedThresholds"),
            }
        return result
    if basis == "unavailable":
        return unavailable_statistics(
            scoring_version=effective_scoring, model_version=model_version,
            issued_at=issued_at, fpts_thresholds=fpts_t, minutes_thresholds=minutes_t,
            reason="FORECAST_UNAVAILABLE", basis="unavailable")
    if basis not in {None, "assumes_playing"}:
        return unavailable_statistics(
            scoring_version=effective_scoring, model_version=model_version,
            issued_at=issued_at, fpts_thresholds=fpts_t, minutes_thresholds=minutes_t,
            reason="UNKNOWN_FORECAST_BASIS", basis=basis)

    raw_fpts = game.get("_draws")
    raw_minutes = game.get("_minutesDraws")
    fpts_draws = _finite_values(raw_fpts) if isinstance(raw_fpts, (list, tuple)) else []
    minutes_draws = _finite_values(raw_minutes) if isinstance(raw_minutes, (list, tuple)) else []
    metadata = _base_metadata(
        scoring_version=effective_scoring, model_version=model_version,
        issued_at=issued_at, basis="full_game_conditional_if_plays")
    fixed_thresholds = {
        "fpts": [float(value) for value in DEFAULT_FPTS_THRESHOLDS],
        "minutes": [float(value) for value in DEFAULT_MINUTES_THRESHOLDS],
    }
    if stored and isinstance(stored.get("fixedThresholds"), dict):
        stored_fixed = stored["fixedThresholds"]
        fpts_fixed = stored_fixed.get("fpts")
        minutes_fixed = stored_fixed.get("minutes")
        fixed_thresholds = {
            "fpts": ([float(value) for value in fpts_fixed]
                     if isinstance(fpts_fixed, (list, tuple)) and fpts_fixed
                     else [float(value) for value in DEFAULT_FPTS_THRESHOLDS]),
            "minutes": ([float(value) for value in minutes_fixed]
                        if isinstance(minutes_fixed, (list, tuple)) and minutes_fixed
                        else [float(value) for value in DEFAULT_MINUTES_THRESHOLDS]),
        }

    if fpts_draws:
        fpts_family = _family_from_draws(
            fpts_draws, fpts_t, source="saved_simulated_draws")
        if minutes_draws:
            minutes_family = _family_from_draws(
                minutes_draws, minutes_t, source="saved_simulated_draws")
            top_coverage = "available"
            top_reason = None
            top_source = "saved_simulated_draws"
        else:
            minutes_family, served = _stored_family_for_view(
                (stored or {}).get("minutes"), minutes_t, family_name="minutes",
                stored_present=stored is not None, scoring_version=effective_scoring,
                model_version=model_version, issued_at=issued_at, basis=basis)
            if served:
                top_coverage = "available" if minutes_family["coverage"] == "available" else "partial"
                top_reason = minutes_family["coverageReason"]
                top_source = "saved_fpts_draws_plus_stored_minutes_evidence"
            else:
                minutes_family = _stored_family_for_view(
                    None, minutes_t, family_name="minutes", stored_present=False,
                    scoring_version=effective_scoring, model_version=model_version,
                    issued_at=issued_at, basis=basis)[0]
                if stored is not None:
                    minutes_family["coverageReason"] = "MINUTES_DRAWS_NOT_SAVED_OR_EXPIRED"
                    minutes_family["thresholds"] = [
                        {**entry, "reason": "MINUTES_DRAWS_NOT_SAVED_OR_EXPIRED"}
                        for entry in minutes_family["thresholds"]
                    ]
                else:
                    minutes_family["coverageReason"] = "MINUTES_DRAWS_NOT_SAVED"
                    minutes_family["thresholds"] = [
                        {**entry, "reason": "MINUTES_DRAWS_NOT_SAVED"}
                        for entry in minutes_family["thresholds"]
                    ]
                top_coverage = "partial"
                top_reason = minutes_family["coverageReason"]
                top_source = "saved_fpts_draws"
        result = {
            **metadata,
            "draws": len(fpts_draws),
            "source": top_source,
            "coverage": top_coverage,
            "coverageReason": top_reason,
            "fixedThresholds": fixed_thresholds,
            "fpts": fpts_family,
            "minutes": minutes_family,
            "distributionEvidence": {
                "fpts": {"draws": len(fpts_draws), **_quantiles(fpts_draws)},
                "minutes": ({"draws": len(minutes_draws), **_quantiles(minutes_draws)}
                            if minutes_draws else {
                                "draws": 0,
                                "available": False,
                                "reason": minutes_family.get("coverageReason"),
                            }),
            },
        }
        if stored:
            result["storedEvidence"] = {
                "present": True,
                "fixedThresholds": stored.get("fixedThresholds"),
            }
        return result

    stored_present = stored is not None
    if stored_present:
        fpts_family, fpts_served = _stored_family_for_view(
            stored.get("fpts"), fpts_t, family_name="fpts", stored_present=True,
            scoring_version=effective_scoring, model_version=model_version,
            issued_at=issued_at, basis=basis)
        minutes_family, minutes_served = _stored_family_for_view(
            stored.get("minutes"), minutes_t, family_name="minutes", stored_present=True,
            scoring_version=effective_scoring, model_version=model_version,
            issued_at=issued_at, basis=basis)
        total_served = fpts_served + minutes_served
        total_requested = len(fpts_t) + len(minutes_t)
        if total_served == total_requested:
            top_coverage = "available"
            top_reason = None
        elif total_served > 0:
            top_coverage = "partial"
            top_reason = "DRAWS_EXPIRED_FIXED_THRESHOLD_EVIDENCE_ONLY"
        else:
            top_coverage = "expired"
            top_reason = "THRESHOLD_NOT_IN_STORED_FIXED_EVIDENCE_DRAWS_EXPIRED"
        available_stored = {}
        for family_name in ("fpts", "minutes"):
            stored_family = stored.get(family_name)
            stored_entries = (stored_family.get("thresholds")
                              if isinstance(stored_family, dict) else None)
            available_stored[family_name] = [
                entry["threshold"] for entry in (stored_entries or [])
                if isinstance(entry, dict) and entry.get("probability") is not None
                and "threshold" in entry
            ]
        evidence = (stored.get("distributionEvidence") if isinstance(
            stored.get("distributionEvidence"), dict) else {})
        result = {
            **metadata,
            "draws": stored.get("draws", 0),
            "source": "stored_fixed_thresholds",
            "coverage": top_coverage,
            "coverageReason": top_reason,
            "fixedThresholdEvidenceOnly": True,
            "availableStoredThresholds": available_stored,
            "fixedThresholds": fixed_thresholds,
            "fpts": fpts_family,
            "minutes": minutes_family,
            "distributionEvidence": {
                "fpts": evidence.get("fpts", {"available": False,
                                              "reason": "DRAWS_EXPIRED"}),
                "minutes": evidence.get("minutes", {"available": False,
                                                    "reason": "DRAWS_EXPIRED"}),
            },
            "storedEvidence": {
                "present": True,
                "drawsExpiredOrUnavailable": True,
                "availableFixedThresholds": available_stored,
                "quantilesNotUsedForProbabilities": True,
            },
        }
        return result

    # Legacy snapshot without saved draws or fixed-threshold evidence: report
    # an explicit gap; never infer probabilities from published quantiles.
    return unavailable_statistics(
        scoring_version=effective_scoring, model_version=model_version,
        issued_at=issued_at, fpts_thresholds=fpts_t, minutes_thresholds=minutes_t,
        reason="FORECAST_THRESHOLD_EVIDENCE_UNAVAILABLE", basis="assumes_playing")


def compact_evidence(statistics):
    """Return the compact fixed-threshold evidence stored for retention.

    Full draws are not duplicated here.  The stored record keeps the issued
    fixed-threshold probabilities plus quantile/basis/version/issue metadata
    so standard thresholds remain readable after draw expiry.
    """
    if not isinstance(statistics, dict):
        return None
    output = {
        key: statistics.get(key)
        for key in ("version", "basis", "operator", "scoringVersion",
                    "modelVersion", "issuedAt", "draws", "source",
                    "coverage", "coverageReason", "fixedThresholds")
    }
    evidence = statistics.get("distributionEvidence")
    if isinstance(evidence, dict):
        # Compact summaries (sample count, min/max and quantiles) only; raw
        # draws are never duplicated in the retained fixed-threshold record.
        output["distributionEvidence"] = evidence
    for family_name in ("fpts", "minutes"):
        family = statistics.get(family_name)
        if not isinstance(family, dict):
            continue
        compact_family = {
            key: family.get(key)
            for key in ("available", "operator", "probabilityBasis", "source",
                        "coverage", "coverageReason", "deterministic",
                        "deterministicValue", "p10", "p25", "p50", "p75", "p90",
                        "quantiles", "reason")
            if key in family
        }
        compact_family["thresholds"] = [
            {key: entry.get(key)
             for key in ("threshold", "operator", "probability", "rate", "hits",
                         "draws", "sampleSize", "available", "deterministic",
                         "source", "coverage", "reason")
             if key in entry}
            for entry in (family.get("thresholds") or [])
            if isinstance(entry, dict)
        ]
        output[family_name] = compact_family
    return output


def _history_probability_entries(values, thresholds, *, denominator,
                                 empty_reason="NO_PLAYED_APPEARANCES",
                                 extra=None):
    clean = _finite_values(values)
    entries = []
    for threshold in thresholds:
        threshold = float(threshold)
        if clean:
            hits = sum(1 for value in clean if value >= threshold)
            entry = {
                "threshold": threshold, "operator": OPERATOR,
                "hits": hits, "sampleSize": len(clean),
                "rate": round(hits / len(clean), 6),
                "denominator": denominator, "available": True,
            }
        else:
            entry = {
                "threshold": threshold, "operator": OPERATOR,
                "hits": 0, "sampleSize": 0, "rate": None,
                "denominator": denominator, "available": False,
                "reason": empty_reason,
            }
        if extra:
            entry.update(extra)
        entries.append(entry)
    return entries


def _finite(value):
    if isinstance(value, bool) or value is None:
        return None
    try:
        number = float(value)
    except (TypeError, ValueError, OverflowError):
        return None
    return number if math.isfinite(number) else None


def _date_text(value):
    if value is None:
        return None
    if isinstance(value, date):
        return value.isoformat()
    return str(value)[:10]


def _status_is_non_appearance(row):
    status = str(row.get("status") or "").strip().casefold()
    return status in VERIFIED_NON_APPEARANCE_STATUSES


def _team_text(value):
    return None if value is None or value == "" else str(value)


def _entry_restricted_info(entries, restriction_for_day, normalized_restrictions):
    if not restriction_for_day or not normalized_restrictions:
        return 0, [], []
    count = 0
    game_ids = []
    types = []
    for entry in entries:
        day = _date_text(entry.get("date"))
        matches = restriction_for_day(normalized_restrictions, day) if day else []
        if matches:
            count += 1
            if entry.get("gameId") is not None:
                game_ids.append(str(entry.get("gameId")))
            for event in matches:
                if event.get("type") and event["type"] not in types:
                    types.append(event["type"])
    return count, game_ids, types


def history_statistics(rows, weights, n, window, *, cutoff_date, score_fn,
                       scoring_version, fpts_thresholds=None, minutes_thresholds=None,
                       team_game_rows=None, team=None, as_of=None,
                       normalized_restrictions=None, restriction_for_day=None,
                       history_window=None, db=None):
    """Historical inclusive threshold hits/rates and coverage (C15a).

    Actual appearance membership, verified minutes and fantasy-score evidence
    are separate observations with separate denominators:

    * appearance attendance is the shared selected verified-played window;
    * ``fpts`` is the authoritative score cohort (valid authoritative scored
      appearances only); ``provisionalFpts`` is the separately labelled
      diagnostic provisional cohort; unscorable/provisional/excluded counts
      are reported explicitly;
    * ``minutes`` uses every verified played minute in the selected window
      (including rows whose score is unavailable/provisional);
    * team-game outcomes remain the exact verified team-game window while
      metric rates use only valid rows for that metric (a verified DNP or
      missing score is never counted as a zero score).
    """
    from . import history_window as history_window_module

    fpts_t = parse_fpts_thresholds(fpts_thresholds)
    minutes_t = parse_minutes_thresholds(minutes_thresholds)
    cutoff_text = _date_text(cutoff_date)
    filtered = []
    for row in rows or ():
        day = _date_text(row.get("date"))
        if not day:
            continue
        if cutoff_text is not None and day > cutoff_text:
            continue
        filtered.append(row)
    filtered.sort(key=lambda row: (str(row.get("date", "")), str(row.get("game", ""))))

    if history_window is None:
        resolution = history_window_module.resolve_history_window(
            rows, n=n, window=window, weights=weights, score_fn=score_fn,
            cutoff_date=cutoff_date, as_of=as_of, team=team,
            team_game_rows=team_game_rows, db=db)
    else:
        resolution = history_window
    appearance_res = resolution.get("appearanceWindow") or {}
    team_res = resolution.get("teamGameWindow") or {}
    appearance_entries = list(appearance_res.get("_entries") or ())
    if not appearance_entries and appearance_res.get("games"):
        if history_window is not None:
            resolution = history_window_module.resolve_history_window(
                rows, n=n, window=window, weights=weights, score_fn=score_fn,
                cutoff_date=cutoff_date, as_of=as_of, team=team,
                team_game_rows=team_game_rows, db=db)
            appearance_res = resolution.get("appearanceWindow") or {}
            team_res = resolution.get("teamGameWindow") or {}
            appearance_entries = list(appearance_res.get("_entries") or ())
    team_entries = list(team_res.get("_entries") or ())

    def _played(entry):
        return (history_window_module.entry_participation_status(entry) ==
                history_window_module.PARTICIPATION_VERIFIED_PLAYED)

    def _score_status(entry):
        return history_window_module.entry_score_status(entry)

    def _finite_entry_value(entry, key):
        return _finite(entry.get(key))

    def _values(entries, key="fpts"):
        return [value for value in (_finite_entry_value(entry, key)
                                    for entry in entries)
                if value is not None]

    def _minutes(entries):
        return [value for value in (_finite_entry_value(entry, "minutes")
                                    for entry in entries)
                if value is not None]

    def _sum(values):
        return round(sum(values), 2) if values else 0.0

    selected_appearances = appearance_entries
    appearance_counts = history_window_module.entry_sample_counts(
        selected_appearances)
    played_appearances = [entry for entry in selected_appearances
                          if _played(entry)]
    authoritative_appearances = [
        entry for entry in played_appearances
        if _score_status(entry) == history_window_module.SCORE_AUTHORITATIVE
        and _finite_entry_value(entry, "fpts") is not None]
    provisional_appearances = [
        entry for entry in played_appearances
        if _score_status(entry) == history_window_module.SCORE_PROVISIONAL
        and _finite_entry_value(entry, "fpts") is not None]
    unscorable_appearances = [
        entry for entry in played_appearances
        if entry not in authoritative_appearances
        and entry not in provisional_appearances]
    fpts_auth_values = _values(authoritative_appearances)
    fpts_prov_values = _values(provisional_appearances)
    fpts_combined_values = fpts_auth_values + fpts_prov_values
    auth_fpts_summary = _quantiles(fpts_auth_values)
    prov_fpts_summary = _quantiles(fpts_prov_values)
    combined_fpts_summary = _quantiles(fpts_combined_values)
    minute_values = _minutes(played_appearances)
    auth_minute_values = _minutes(authoritative_appearances)
    prov_minute_values = _minutes(provisional_appearances)
    unscore_minute_values = _minutes(unscorable_appearances)
    minutes_summary = _quantiles(minute_values)
    auth_minutes_summary = _quantiles(auth_minute_values)
    prov_minutes_summary = _quantiles(prov_minute_values)
    unscore_minutes_summary = _quantiles(unscore_minute_values)
    auth_minutes_total = _sum(auth_minute_values)
    prov_minutes_total = _sum(prov_minute_values)
    unscore_minutes_total = _sum(unscore_minute_values)
    scored_minutes_total = round(auth_minutes_total + prov_minutes_total, 2)
    total_attendance_minutes = _sum(minute_values)

    appearance_restricted, appearance_restricted_ids, appearance_restriction_types = (
        _entry_restricted_info(played_appearances, restriction_for_day,
                               normalized_restrictions))
    short_count = sum(1 for value in minute_values
                      if value < SHORT_APPEARANCE_MINUTES)
    appearance_starts = sum(1 for entry in played_appearances
                            if entry.get("starter") is True)
    appearance_starter_known = sum(
        1 for entry in played_appearances
        if isinstance(entry.get("starter"), bool))
    appearance_coverage = "available" if played_appearances else "empty"
    appearance_reason = (None if played_appearances
                         else "NO_PLAYED_APPEARANCES_WITHIN_WINDOW")
    if not played_appearances:
        appearance_score_coverage = "empty"
        appearance_score_reason = "NO_PLAYED_APPEARANCES_WITHIN_WINDOW"
    elif len(authoritative_appearances) == len(played_appearances):
        appearance_score_coverage = "available"
        appearance_score_reason = None
    elif authoritative_appearances:
        appearance_score_coverage = "partial"
        appearance_score_reason = "SOME_PLAYED_APPEARANCES_NOT_AUTHORITATIVE"
    else:
        appearance_score_coverage = "unavailable"
        appearance_score_reason = "NO_AUTHORITATIVE_SCORED_APPEARANCES"
    if not played_appearances:
        appearance_score_evidence_coverage = "empty"
        appearance_score_evidence_reason = (
            "NO_PLAYED_APPEARANCES_WITHIN_WINDOW")
    elif not unscorable_appearances:
        appearance_score_evidence_coverage = "available"
        appearance_score_evidence_reason = None
    elif authoritative_appearances or provisional_appearances:
        appearance_score_evidence_coverage = "partial"
        appearance_score_evidence_reason = "SOME_PLAYED_APPEARANCES_UNSCORABLE"
    else:
        appearance_score_evidence_coverage = "unavailable"
        appearance_score_evidence_reason = "NO_VALID_SCORED_APPEARANCES"
    if not unscorable_appearances:
        scoring_evidence_status = (
            "provisional_unverified_discipline"
            if provisional_appearances else "verified_complete")
    elif authoritative_appearances or provisional_appearances:
        scoring_evidence_status = "mixed_available_and_unscorable"
    else:
        scoring_evidence_status = "unavailable_scoring_evidence"
    appearance_threshold_extra = {
        "attendanceSampleSize": len(played_appearances),
        "authoritativeSampleSize": len(authoritative_appearances),
        "provisionalSampleSize": len(provisional_appearances),
        "unscorableSampleSize": len(unscorable_appearances),
        "excludedProvisional": len(provisional_appearances),
        "excludedUnscorable": len(unscorable_appearances),
    }
    appearance_window = {
        "window": "appearances",
        "denominator": "played_appearances",
        "sampleSize": len(played_appearances),
        "playedAppearances": len(played_appearances),
        "attendanceSampleSize": len(played_appearances),
        "authoritativeSampleSize": len(authoritative_appearances),
        "provisionalSampleSize": len(provisional_appearances),
        "unscorableSampleSize": len(unscorable_appearances),
        "unscorablePlayedAppearances": len(unscorable_appearances),
        "scoredAppearances": len(fpts_combined_values),
        "minutesSampleSize": len(minute_values),
        "totalMinutes": total_attendance_minutes,
        "authoritativeMinutes": auth_minutes_total,
        "provisionalMinutes": prov_minutes_total,
        "unscorableMinutes": unscore_minutes_total,
        "scoredMinutes": scored_minutes_total,
        "authoritativeZeroAppearances": sum(
            1 for value in fpts_auth_values if value == 0.0),
        "provisionalZeroAppearances": sum(
            1 for value in fpts_prov_values if value == 0.0),
        "sampleCounts": appearance_counts,
        "starts": appearance_starts,
        "starterLabelsKnown": appearance_starter_known,
        "shortAppearances": short_count,
        "shortAppearanceMinutesBelow": SHORT_APPEARANCE_MINUTES,
        "sampleIncludesShortAppearances": True,
        "restrictedAppearances": appearance_restricted,
        "restrictedGameIds": appearance_restricted_ids,
        "restrictionTypes": appearance_restriction_types,
        "coverage": appearance_coverage,
        "coverageReason": appearance_reason,
        "scoreCoverage": appearance_score_coverage,
        "scoreCoverageReason": appearance_score_reason,
        "scoreEvidenceCoverage": appearance_score_evidence_coverage,
        "scoreEvidenceCoverageReason": appearance_score_evidence_reason,
        "fpts": {
            "operator": OPERATOR,
            "denominator": "authoritative_scored_appearances",
            "sampleSize": len(fpts_auth_values),
            "attendanceSampleSize": len(played_appearances),
            "authoritative": True,
            "cohort": "authoritative",
            "authoritativeSampleSize": len(fpts_auth_values),
            "provisionalSampleSize": len(fpts_prov_values),
            "unscorableSampleSize": len(unscorable_appearances),
            "excludedProvisional": len(fpts_prov_values),
            "excludedUnscorable": len(unscorable_appearances),
            "quantilesBasis": "authoritative_scored_appearances",
            "p10": auth_fpts_summary["p10"],
            "p50": auth_fpts_summary["p50"],
            "p90": auth_fpts_summary["p90"],
            "quantiles": {key: auth_fpts_summary.get(key)
                          for key in ("p10", "p25", "p50", "p75", "p90")},
            "thresholds": _history_probability_entries(
                fpts_auth_values, fpts_t,
                denominator="authoritative_scored_appearances",
                empty_reason=("NO_PLAYED_APPEARANCES"
                              if not played_appearances else
                              "NO_AUTHORITATIVE_SCORED_APPEARANCES"),
                extra=appearance_threshold_extra),
            "coverage": ("available" if fpts_auth_values else
                         ("unavailable" if played_appearances else "empty")),
            "coverageReason": (
                None if fpts_auth_values else
                ("NO_PLAYED_APPEARANCES" if not played_appearances else
                 "NO_AUTHORITATIVE_SCORED_APPEARANCES")),
        },
        "provisionalFpts": {
            "operator": OPERATOR,
            "denominator": "provisional_scored_appearances",
            "sampleSize": len(fpts_prov_values),
            "attendanceSampleSize": len(played_appearances),
            "authoritative": False,
            "diagnosticOnly": True,
            "cohort": "provisional",
            "provisionalSampleSize": len(fpts_prov_values),
            "unscorableSampleSize": len(unscorable_appearances),
            "excludedUnscorable": len(unscorable_appearances),
            "quantilesBasis": "provisional_scored_appearances",
            "p10": prov_fpts_summary["p10"],
            "p50": prov_fpts_summary["p50"],
            "p90": prov_fpts_summary["p90"],
            "quantiles": {key: prov_fpts_summary.get(key)
                          for key in ("p10", "p25", "p50", "p75", "p90")},
            "thresholds": _history_probability_entries(
                fpts_prov_values, fpts_t,
                denominator="provisional_scored_appearances",
                empty_reason="NO_PROVISIONAL_SCORED_APPEARANCES",
                extra={**appearance_threshold_extra, "authoritative": False,
                       "diagnosticOnly": True}),
            "coverage": ("available" if fpts_prov_values else "unavailable"),
            "coverageReason": (
                None if fpts_prov_values else
                "NO_PROVISIONAL_SCORED_APPEARANCES"),
        },
        "combinedFpts": {
            "operator": OPERATOR,
            "denominator": "scored_appearances_combined",
            "sampleSize": len(fpts_combined_values),
            "attendanceSampleSize": len(played_appearances),
            "authoritative": False,
            "diagnosticOnly": True,
            "cohort": "combined_scored",
            "authoritativeSampleSize": len(fpts_auth_values),
            "provisionalSampleSize": len(fpts_prov_values),
            "unscorableSampleSize": len(unscorable_appearances),
            "quantilesBasis": "scored_appearances_combined",
            "p10": combined_fpts_summary["p10"],
            "p50": combined_fpts_summary["p50"],
            "p90": combined_fpts_summary["p90"],
            "quantiles": {key: combined_fpts_summary.get(key)
                          for key in ("p10", "p25", "p50", "p75", "p90")},
            "thresholds": _history_probability_entries(
                fpts_combined_values, fpts_t,
                denominator="scored_appearances_combined",
                empty_reason="NO_SCORED_APPEARANCES",
                extra={**appearance_threshold_extra, "authoritative": False,
                       "diagnosticOnly": True}),
            "coverage": ("available" if fpts_combined_values else "unavailable"),
            "coverageReason": (
                None if fpts_combined_values else "NO_SCORED_APPEARANCES"),
        },
        "minutes": {
            "operator": OPERATOR,
            "denominator": "verified_minutes_appearances",
            "sampleSize": len(minute_values),
            "attendanceSampleSize": len(played_appearances),
            "authoritativeSampleSize": len(auth_minute_values),
            "provisionalSampleSize": len(prov_minute_values),
            "unscorableSampleSize": len(unscore_minute_values),
            "authoritativeMinutes": auth_minutes_total,
            "provisionalMinutes": prov_minutes_total,
            "unscorableMinutes": unscore_minutes_total,
            "quantilesBasis": "verified_played_appearances",
            "p10": minutes_summary["p10"],
            "p50": minutes_summary["p50"],
            "p90": minutes_summary["p90"],
            "quantiles": {key: minutes_summary.get(key)
                          for key in ("p10", "p25", "p50", "p75", "p90")},
            "thresholds": _history_probability_entries(
                minute_values, minutes_t,
                denominator="verified_minutes_appearances",
                empty_reason=("NO_PLAYED_APPEARANCES"
                              if not played_appearances else
                              "NO_VERIFIED_MINUTES"),
                extra={
                    "attendanceSampleSize": len(played_appearances),
                    "authoritativeSampleSize": len(auth_minute_values),
                    "provisionalSampleSize": len(prov_minute_values),
                    "unscorableSampleSize": len(unscore_minute_values),
                }),
            "coverage": ("available" if minute_values else "empty"),
            "coverageReason": (None if minute_values else
                               "NO_VERIFIED_MINUTES"),
        },
        "minutesByScoreCohort": {
            "authoritative": {
                "sampleSize": len(auth_minute_values),
                "totalMinutes": auth_minutes_total,
                "quantiles": {key: auth_minutes_summary.get(key)
                              for key in ("p10", "p25", "p50", "p75", "p90")},
            },
            "provisional": {
                "sampleSize": len(prov_minute_values),
                "totalMinutes": prov_minutes_total,
                "quantiles": {key: prov_minutes_summary.get(key)
                              for key in ("p10", "p25", "p50", "p75", "p90")},
            },
            "unscorable": {
                "sampleSize": len(unscore_minute_values),
                "totalMinutes": unscore_minutes_total,
                "quantiles": {key: unscore_minutes_summary.get(key)
                              for key in ("p10", "p25", "p50", "p75", "p90")},
            },
        },
        "selectedGameIds": list(appearance_res.get("selectedGameIds") or ()),
        "selectedGameIdsChronological": list(
            appearance_res.get("selectedGameIdsChronological") or ()),
        "playedZero": sum(1 for value in fpts_combined_values
                          if value == 0.0),
        "source": appearance_res.get("source"),
        "appearanceSource": appearance_res.get("appearanceSource"),
        "provisional": bool(appearance_res.get("provisional")),
        "coverageGaps": list(appearance_res.get("coverageGaps") or ()),
        "historyWindowVersion": resolution.get("version"),
        "scoringEvidenceStatus": scoring_evidence_status,
        "scoringVersion": scoring_version,
        "evidenceCounts": {
            "playedAppearances": len(played_appearances),
            "authoritativeScoredAppearances": len(authoritative_appearances),
            "provisionalScoredAppearances": len(provisional_appearances),
            "unscorablePlayedAppearances": len(unscorable_appearances),
            "scoredAppearances": len(fpts_combined_values),
            "minutesSampleSize": len(minute_values),
            "authoritativeMinutes": auth_minutes_total,
            "provisionalMinutes": prov_minutes_total,
            "unscorableMinutes": unscore_minutes_total,
            "byParticipationStatus": {
                str(status): sum(
                    1 for entry in selected_appearances
                    if (entry.get("participationStatus")
                        or history_window_module.entry_participation_status(entry))
                    == status)
                for status in sorted({
                    entry.get("participationStatus")
                    or history_window_module.entry_participation_status(entry)
                    for entry in selected_appearances})
            },
            "byScoreStatus": {
                str(status): sum(
                    1 for entry in selected_appearances
                    if (entry.get("scoreStatus")
                        or history_window_module.entry_score_status(entry))
                    == status)
                for status in sorted({
                    entry.get("scoreStatus")
                    or history_window_module.entry_score_status(entry)
                    for entry in selected_appearances})
            },
        },
    }
    # Preserve the older per-appearance evidence counters while adding C15a
    # cohort counters.
    appearance_window["evidenceCounts"].update({
        "authoritativeAppearances": sum(
            1 for entry in selected_appearances
            if entry.get("gradeAvailability") == "authoritative"
            and not entry.get("provisionalScore")),
        "provisionalUnverifiedAppearances": len(provisional_appearances),
        "pendingUnknownIncompleteAppearances": sum(
            1 for entry in selected_appearances
            if entry.get("resultState") in {
                "unknown_incomplete", "corrupt_contradictory"}),
    })

    team_played_entries = [entry for entry in team_entries
                           if _played(entry)]
    team_dnp_entries = [entry for entry in team_entries
                        if entry.get("outcome") == "verified_dnp"]
    team_missing_final_entries = [entry for entry in team_entries
                                  if entry.get("outcome") == "missing_final"]
    team_missing_outcome_entries = [entry for entry in team_entries
                                    if entry.get("outcome") == "missing_outcome"]
    team_unknown_entries = [entry for entry in team_entries
                            if entry.get("outcome") == "unknown_team_membership"]
    team_authoritative_entries = [
        entry for entry in team_played_entries
        if _score_status(entry) == history_window_module.SCORE_AUTHORITATIVE
        and _finite_entry_value(entry, "fpts") is not None]
    team_provisional_entries = [
        entry for entry in team_played_entries
        if _score_status(entry) == history_window_module.SCORE_PROVISIONAL
        and _finite_entry_value(entry, "fpts") is not None]
    team_unscorable_entries = [
        entry for entry in team_played_entries
        if entry not in team_authoritative_entries
        and entry not in team_provisional_entries]
    team_fpts_auth_values = _values(team_authoritative_entries)
    team_fpts_prov_values = _values(team_provisional_entries)
    team_fpts_combined_values = team_fpts_auth_values + team_fpts_prov_values
    team_fpts_auth_summary = _quantiles(team_fpts_auth_values)
    team_fpts_prov_summary = _quantiles(team_fpts_prov_values)
    team_fpts_combined_summary = _quantiles(team_fpts_combined_values)
    team_minute_values = _minutes(team_played_entries)
    team_auth_minute_values = _minutes(team_authoritative_entries)
    team_prov_minute_values = _minutes(team_provisional_entries)
    team_unscore_minute_values = _minutes(team_unscorable_entries)
    team_minutes_summary = _quantiles(team_minute_values)
    team_minutes_auth_summary = _quantiles(team_auth_minute_values)
    team_minutes_prov_summary = _quantiles(team_prov_minute_values)
    team_minutes_unscore_summary = _quantiles(team_unscore_minute_values)
    team_auth_minutes_total = _sum(team_auth_minute_values)
    team_prov_minutes_total = _sum(team_prov_minute_values)
    team_unscore_minutes_total = _sum(team_unscore_minute_values)
    team_scored_minutes_total = round(
        team_auth_minutes_total + team_prov_minutes_total, 2)
    team_total_minutes = _sum(team_minute_values)
    team_counts = history_window_module.entry_sample_counts(team_entries)
    team_restricted, team_restricted_ids, team_restriction_types = (
        _entry_restricted_info(team_played_entries, restriction_for_day,
                               normalized_restrictions))
    team_short = sum(1 for value in team_minute_values
                     if value < SHORT_APPEARANCE_MINUTES)
    team_starts = sum(1 for entry in team_played_entries
                      if entry.get("starter") is True)
    team_starter_known = sum(
        1 for entry in team_played_entries
        if isinstance(entry.get("starter"), bool))
    known_outcomes = team_res.get("sampleSize") or 0
    appearance_denom = team_res.get("appearanceSampleSize") or 0

    def team_threshold_entries(values, thresholds, *, cohort,
                               authoritative=True, empty_reason=None):
        clean = _finite_values(values)
        entries = []
        for threshold in thresholds:
            threshold = float(threshold)
            hits = (sum(1 for value in clean if value >= threshold)
                    if clean else 0)
            rate = (round(hits / len(clean), 6) if clean else None)
            entry = {
                "threshold": threshold, "operator": OPERATOR,
                "hits": hits,
                "rate": rate,
                "sampleSize": len(clean),
                "denominator": cohort,
                "appearanceSampleSize": appearance_denom,
                "attendanceSampleSize": len(team_played_entries),
                "teamGameSampleSize": known_outcomes,
                "appearanceDenominator": "played_appearances_in_team_game_window",
                "teamGameDenominator": "verified_team_games_with_known_outcome",
                "teamGameRate": rate,
                "appearanceRate": rate,
                "authoritative": bool(authoritative),
                "diagnosticOnly": not bool(authoritative),
                "authoritativeSampleSize": len(team_fpts_auth_values)
                if cohort != "verified_minutes_appearances"
                else len(team_auth_minute_values),
                "provisionalSampleSize": len(team_fpts_prov_values)
                if cohort != "verified_minutes_appearances"
                else len(team_prov_minute_values),
                "unscorableSampleSize": len(team_unscorable_entries),
                "excludedProvisional": len(team_provisional_entries),
                "excludedUnscorable": len(team_unscorable_entries),
                "verifiedDnpSampleSize": len(team_dnp_entries),
                "excludedVerifiedDnp": len(team_dnp_entries),
                "missingFinalSampleSize": len(team_missing_final_entries),
                "missingOutcomeSampleSize": len(team_missing_outcome_entries),
                "unknownMembershipSampleSize": len(team_unknown_entries),
                "available": bool(clean),
                "appearanceAvailable": bool(clean),
                "attendanceAvailable": bool(team_played_entries),
            }
            if not clean:
                entry["reason"] = (empty_reason or
                                   ("NO_PLAYED_APPEARANCES"
                                    if not team_played_entries else
                                    "NO_VALID_SCORED_APPEARANCES"))
            entries.append(entry)
        return entries

    if not team_played_entries:
        team_score_coverage = "empty"
        team_score_reason = "NO_PLAYED_APPEARANCES_IN_TEAM_GAME_WINDOW"
    elif len(team_authoritative_entries) == len(team_played_entries):
        team_score_coverage = "available"
        team_score_reason = None
    elif team_authoritative_entries:
        team_score_coverage = "partial"
        team_score_reason = "SOME_PLAYED_APPEARANCES_NOT_AUTHORITATIVE"
    else:
        team_score_coverage = "unavailable"
        team_score_reason = "NO_AUTHORITATIVE_SCORED_APPEARANCES"
    if not team_played_entries:
        team_score_evidence_coverage = "empty"
        team_score_evidence_reason = (
            "NO_PLAYED_APPEARANCES_IN_TEAM_GAME_WINDOW")
    elif not team_unscorable_entries:
        team_score_evidence_coverage = "available"
        team_score_evidence_reason = None
    elif team_authoritative_entries or team_provisional_entries:
        team_score_evidence_coverage = "partial"
        team_score_evidence_reason = "SOME_PLAYED_APPEARANCES_UNSCORABLE"
    else:
        team_score_evidence_coverage = "unavailable"
        team_score_evidence_reason = "NO_VALID_SCORED_APPEARANCES"
    team_window = {
        "denominator": "verified_team_games_with_known_outcome",
        "appearanceDenominator": "played_appearances_in_team_game_window",
        "available": bool(team_res.get("available")),
        "windowGames": team_res.get("windowGames") or 0,
        "verifiedTeamGames": (team_res.get("verifiedTeamGames")
                              if team_res.get("verifiedTeamGames") is not None else 0),
        "membershipVerifiedGames": (
            team_res.get("membershipVerifiedGames")
            if team_res.get("membershipVerifiedGames") is not None else 0),
        "provisionalMembershipGames": team_res.get("provisionalMembershipGames") or 0,
        "sampleSize": known_outcomes,
        "appearanceSampleSize": appearance_denom,
        "played": (team_res.get("played")
                   if team_res.get("played") is not None else len(team_played_entries)),
        "playedZero": sum(1 for value in team_fpts_combined_values
                          if value == 0.0),
        "verifiedDnp": (team_res.get("verifiedDnp")
                        if team_res.get("verifiedDnp") is not None
                        else len(team_dnp_entries)),
        "missingFinal": (team_res.get("missingFinal")
                         if team_res.get("missingFinal") is not None else 0),
        "missingOutcome": (team_res.get("missingOutcome")
                           if team_res.get("missingOutcome") is not None else 0),
        "unknownTeamMembership": (
            team_res.get("unknownTeamMembership")
            if team_res.get("unknownTeamMembership") is not None else None),
        "authoritativeSampleSize": len(team_authoritative_entries),
        "provisionalSampleSize": len(team_provisional_entries),
        "unscorablePlayedAppearances": len(team_unscorable_entries),
        "scoredAppearances": len(team_fpts_combined_values),
        "minutesSampleSize": len(team_minute_values),
        "totalMinutes": team_total_minutes,
        "authoritativeMinutes": team_auth_minutes_total,
        "provisionalMinutes": team_prov_minutes_total,
        "unscorableMinutes": team_unscore_minutes_total,
        "scoredMinutes": team_scored_minutes_total,
        "authoritativeZeroAppearances": sum(
            1 for value in team_fpts_auth_values if value == 0.0),
        "provisionalZeroAppearances": sum(
            1 for value in team_fpts_prov_values if value == 0.0),
        "sampleCounts": team_counts,
        "scoreCoverage": team_score_coverage,
        "scoreCoverageReason": team_score_reason,
        "scoreEvidenceCoverage": team_score_evidence_coverage,
        "scoreEvidenceCoverageReason": team_score_evidence_reason,
        "coverage": team_res.get("coverage") or "unavailable",
        "coverageReason": team_res.get("coverageReason"),
        "reason": team_res.get("reason"),
        "coverageGaps": list(team_res.get("coverageGaps") or ()),
        "teams": list(team_res.get("teams") or ()),
        "selectedGameIds": list(team_res.get("selectedGameIds") or ()),
        "selectedGameIdsChronological": list(
            team_res.get("selectedGameIdsChronological") or ()),
        "gameOutcomes": dict(team_res.get("outcomes") or ()),
        "excludedGames": list(team_res.get("excludedGames") or ()),
        "excludedCounts": dict(team_res.get("excludedCounts") or ()),
        "coverageCounts": dict(team_res.get("coverageCounts") or ()),
        "unknownCounts": dict(team_res.get("unknownCounts") or {}),
        "source": team_res.get("source"),
        "provisional": bool(team_res.get("provisional")),
        "historyWindowVersion": resolution.get("version"),
        "scoringVersion": scoring_version,
    }
    team_window["restrictedAppearances"] = team_restricted
    team_window["restrictedGameIds"] = team_restricted_ids
    team_window["restrictionTypes"] = team_restriction_types
    team_window["shortAppearances"] = team_short
    team_window["starts"] = team_starts
    team_window["starterLabelsKnown"] = team_starter_known
    team_window["sampleIncludesShortAppearances"] = True
    team_threshold_extra = {
        "authoritativeSampleSize": len(team_authoritative_entries),
        "provisionalSampleSize": len(team_provisional_entries),
        "unscorableSampleSize": len(team_unscorable_entries),
    }
    team_window["fpts"] = {
        "operator": OPERATOR,
        "denominator": "authoritative_scored_appearances",
        "sampleSize": len(team_fpts_auth_values),
        "appearanceSampleSize": appearance_denom,
        "attendanceSampleSize": len(team_played_entries),
        "teamGameSampleSize": known_outcomes,
        "authoritative": True,
        "cohort": "authoritative",
        "quantilesBasis": "authoritative_scored_appearances",
        "p10": team_fpts_auth_summary["p10"],
        "p50": team_fpts_auth_summary["p50"],
        "p90": team_fpts_auth_summary["p90"],
        "quantiles": {key: team_fpts_auth_summary.get(key)
                      for key in ("p10", "p25", "p50", "p75", "p90")},
        "thresholds": team_threshold_entries(
            team_fpts_auth_values, fpts_t,
            cohort="authoritative_scored_appearances",
            authoritative=True),
        "coverage": ("available" if team_fpts_auth_values else
                     ("unavailable" if team_played_entries else "empty")),
        "coverageReason": (
            None if team_fpts_auth_values else
            ("NO_PLAYED_APPEARANCES_IN_TEAM_GAME_WINDOW"
             if not team_played_entries else
             "NO_AUTHORITATIVE_SCORED_APPEARANCES")),
        **team_threshold_extra,
    }
    team_window["provisionalFpts"] = {
        "operator": OPERATOR,
        "denominator": "provisional_scored_appearances",
        "sampleSize": len(team_fpts_prov_values),
        "appearanceSampleSize": appearance_denom,
        "attendanceSampleSize": len(team_played_entries),
        "teamGameSampleSize": known_outcomes,
        "authoritative": False,
        "diagnosticOnly": True,
        "cohort": "provisional",
        "quantilesBasis": "provisional_scored_appearances",
        "p10": team_fpts_prov_summary["p10"],
        "p50": team_fpts_prov_summary["p50"],
        "p90": team_fpts_prov_summary["p90"],
        "quantiles": {key: team_fpts_prov_summary.get(key)
                      for key in ("p10", "p25", "p50", "p75", "p90")},
        "thresholds": team_threshold_entries(
            team_fpts_prov_values, fpts_t,
            cohort="provisional_scored_appearances",
            authoritative=False,
            empty_reason="NO_PROVISIONAL_SCORED_APPEARANCES"),
        "coverage": ("available" if team_fpts_prov_values else "unavailable"),
        "coverageReason": (
            None if team_fpts_prov_values else "NO_PROVISIONAL_SCORED_APPEARANCES"),
        **team_threshold_extra,
    }
    team_window["combinedFpts"] = {
        "operator": OPERATOR,
        "denominator": "scored_appearances_combined",
        "sampleSize": len(team_fpts_combined_values),
        "appearanceSampleSize": appearance_denom,
        "attendanceSampleSize": len(team_played_entries),
        "teamGameSampleSize": known_outcomes,
        "authoritative": False,
        "diagnosticOnly": True,
        "cohort": "combined_scored",
        "quantilesBasis": "scored_appearances_combined",
        "p10": team_fpts_combined_summary["p10"],
        "p50": team_fpts_combined_summary["p50"],
        "p90": team_fpts_combined_summary["p90"],
        "quantiles": {key: team_fpts_combined_summary.get(key)
                      for key in ("p10", "p25", "p50", "p75", "p90")},
        "thresholds": team_threshold_entries(
            team_fpts_combined_values, fpts_t,
            cohort="scored_appearances_combined",
            authoritative=False,
            empty_reason="NO_SCORED_APPEARANCES"),
        "coverage": ("available" if team_fpts_combined_values else "unavailable"),
        "coverageReason": (
            None if team_fpts_combined_values else "NO_SCORED_APPEARANCES"),
        **team_threshold_extra,
    }
    team_window["minutes"] = {
        "operator": OPERATOR,
        "denominator": "verified_minutes_appearances",
        "sampleSize": len(team_minute_values),
        "appearanceSampleSize": appearance_denom,
        "attendanceSampleSize": len(team_played_entries),
        "teamGameSampleSize": known_outcomes,
        "authoritativeSampleSize": len(team_auth_minute_values),
        "provisionalSampleSize": len(team_prov_minute_values),
        "unscorableSampleSize": len(team_unscore_minute_values),
        "authoritativeMinutes": team_auth_minutes_total,
        "provisionalMinutes": team_prov_minutes_total,
        "unscorableMinutes": team_unscore_minutes_total,
        "quantilesBasis": "verified_played_appearances",
        "p10": team_minutes_summary["p10"],
        "p50": team_minutes_summary["p50"],
        "p90": team_minutes_summary["p90"],
        "quantiles": {key: team_minutes_summary.get(key)
                      for key in ("p10", "p25", "p50", "p75", "p90")},
        "thresholds": team_threshold_entries(
            team_minute_values, minutes_t,
            cohort="verified_minutes_appearances", authoritative=True,
            empty_reason=("NO_PLAYED_APPEARANCES"
                          if not team_played_entries else
                          "NO_VERIFIED_MINUTES")),
        "coverage": ("available" if team_minute_values else "empty"),
        "coverageReason": (None if team_minute_values else
                           "NO_VERIFIED_MINUTES"),
    }
    team_window["minutesByScoreCohort"] = {
        "authoritative": {
            "sampleSize": len(team_auth_minute_values),
            "totalMinutes": team_auth_minutes_total,
            "quantiles": {key: team_minutes_auth_summary.get(key)
                          for key in ("p10", "p25", "p50", "p75", "p90")},
        },
        "provisional": {
            "sampleSize": len(team_prov_minute_values),
            "totalMinutes": team_prov_minutes_total,
            "quantiles": {key: team_minutes_prov_summary.get(key)
                          for key in ("p10", "p25", "p50", "p75", "p90")},
        },
        "unscorable": {
            "sampleSize": len(team_unscore_minute_values),
            "totalMinutes": team_unscore_minutes_total,
            "quantiles": {key: team_minutes_unscore_summary.get(key)
                          for key in ("p10", "p25", "p50", "p75", "p90")},
        },
    }

    team_source = team_res.get("source") or {}
    team_window_present = bool(
        team_entries
        and team_res.get("coverage") != "empty"
        and not team_source.get("fallback"))
    if team_window_present:
        outcomes = {
            "played": team_window["played"],
            "verifiedDnp": team_window["verifiedDnp"],
            "missingFinal": team_window["missingFinal"],
            "missingOutcome": team_window["missingOutcome"],
            "unknownTeamMembership": (team_window["unknownTeamMembership"]
                                      if team_window["unknownTeamMembership"] is not None
                                      else 0),
            "appearanceDenominator": appearance_denom,
            "teamGameDenominator": known_outcomes,
            "source": "verified_team_game_window",
        }
    else:
        fallback_played = sum(1 for entry in team_entries if _played(entry))
        fallback_dnp = sum(
            1 for entry in team_entries
            if entry.get("outcome") == "verified_dnp")
        fallback_missing_outcome = sum(
            1 for entry in team_entries
            if entry.get("outcome") == "missing_outcome")
        fallback_unknown = sum(
            1 for entry in team_entries
            if entry.get("outcome") == "unknown_team_membership")
        outcomes = {
            "played": fallback_played,
            "verifiedDnp": fallback_dnp,
            "missingFinal": None,
            "missingOutcome": fallback_missing_outcome,
            "unknownTeamMembership": fallback_unknown,
            "appearanceDenominator": len(played_appearances),
            "teamGameDenominator": None,
            "source": "player_rows_only",
            "scope": "all_player_rows_within_cutoff",
            "reason": team_window.get("coverageReason"),
        }

    restriction_types = []
    for kind in (*appearance_restriction_types, *team_restriction_types):
        if kind not in restriction_types:
            restriction_types.append(kind)
    restrictions_summary = {
        "present": bool(appearance_restricted or team_restricted or restriction_types),
        "restrictedAppearances": appearance_restricted,
        "restrictedAppearancesInTeamGameWindow": team_restricted,
        "shortAppearances": short_count,
        "shortAppearancesInTeamGameWindow": team_short,
        "starts": appearance_starts,
        "startsInTeamGameWindow": team_starts,
        "types": restriction_types,
        "includedInSample": True,
        "note": ("All verified played appearances, including short and minutes-restricted "
                 "games, remain in the appearance denominator and threshold rates; "
                 "restrictions are annotated rather than silently excluded."),
    }

    coverage_reasons = []
    if appearance_window["coverage"] != "available":
        coverage_reasons.append(appearance_window["coverageReason"])
    if team_window["coverage"] != "available" and team_window.get("coverageReason"):
        coverage_reasons.append("TEAM_GAMES:" + str(team_window["coverageReason"]))
    if appearance_window["coverage"] == "available" and team_window["coverage"] == "available":
        coverage = "available"
    elif (appearance_window["coverage"] in {"available", "partial"}
          or team_window["coverage"] in {"available", "partial"}):
        coverage = "partial"
    elif appearance_window["coverage"] == "empty" or team_window["coverage"] == "empty":
        coverage = "empty"
    else:
        coverage = "unavailable"
    from collections import Counter as _Counter
    evidence_state_counts = _Counter(
        str(entry.get("resultState")) for entry in selected_appearances)
    evidence_grade_counts = _Counter(
        str(entry.get("gradeAvailability")) for entry in selected_appearances)
    provisional_entries = provisional_appearances
    pending_entries = [
        entry for entry in selected_appearances
        if entry.get("resultState") in {"unknown_incomplete", "corrupt_contradictory"}]
    authoritative_entries = authoritative_appearances

    def _cohort_summary(entries, values):
        minutes = _minutes(entries)
        total_minutes = _sum(minutes)
        total_fpts = sum(values) if values else 0.0
        return {
            "sampleSize": len(entries),
            "scoredSampleSize": len(values),
            "minutesSampleSize": len(minutes),
            "minutes": total_minutes,
            "fptsTotal": round(total_fpts, 2) if values else None,
            "fptsPer36": (history_window_module.fpts_per36(
                total_fpts, total_minutes)
                if values and total_minutes > 0 else None),
            "quantiles": _quantiles(values),
        }

    return {
        "version": HISTORY_VERSION,
        "historyWindowVersion": resolution.get("version"),
        "basis": "actual_played_appearances_and_verified_team_games",
        "operator": OPERATOR,
        "scoringVersion": scoring_version,
        "cutoffDate": cutoff_text,
        "asOf": as_of,
        "lastN": n,
        "window": window,
        "fptsThresholds": [float(value) for value in fpts_t],
        "minutesThresholds": [float(value) for value in minutes_t],
        "appearanceWindow": appearance_window,
        "teamGameWindow": team_window,
        "outcomes": outcomes,
        "restrictions": restrictions_summary,
        "coverage": coverage,
        "coverageReasons": coverage_reasons,
        "selectedWindow": window,
        "selectedGameIds": list(resolution.get("selectedGameIds") or ()),
        "selectedGameIdsChronological": list(
            resolution.get("selectedGameIdsChronological") or ()),
        "selectedOutcomes": dict(resolution.get("selectedOutcomes") or ()),
        "windowCoverage": resolution.get("coverage"),
        "source": resolution.get("source"),
        "provisional": bool(resolution.get("provisional")),
        "unknownCounts": dict(resolution.get("unknownCounts") or ()),
        "sampleCounts": {
            "appearanceWindow": appearance_counts,
            "teamGameWindow": team_counts,
            "selectedWindow": history_window_module.entry_sample_counts(
                resolution.get("appearanceWindow", {}).get("_entries")
                if window == "appearances" else
                resolution.get("teamGameWindow", {}).get("_entries") or ()),
        },
        "scoreCohorts": {
            "appearanceWindow": {
                "attendance": _cohort_summary(
                    played_appearances, fpts_combined_values),
                "authoritative": _cohort_summary(
                    authoritative_entries, fpts_auth_values),
                "provisional": _cohort_summary(
                    provisional_entries, fpts_prov_values),
                "unscorable": _cohort_summary(unscorable_appearances, []),
            },
            "teamGameWindow": {
                "attendance": _cohort_summary(
                    team_played_entries, team_fpts_combined_values),
                "authoritative": _cohort_summary(
                    team_authoritative_entries, team_fpts_auth_values),
                "provisional": _cohort_summary(
                    team_provisional_entries, team_fpts_prov_values),
                "unscorable": _cohort_summary(team_unscorable_entries, []),
            },
        },
        "authoritativeWindow": {
            "recordType": "authoritative_scored_summary",
            "authoritative": True,
            "sampleSize": len(authoritative_entries),
            "attendanceSampleSize": len(played_appearances),
            "provisionalSampleSize": len(provisional_entries),
            "unscorableSampleSize": len(unscorable_appearances),
            "games": [{
                "gameId": entry.get("gameId"),
                "date": entry.get("date"),
                "authoritativeFpts": entry.get("fpts"),
                "gradeAvailability": entry.get("gradeAvailability"),
                "scoringStatus": entry.get("scoringStatus"),
                "scoringVersion": entry.get("scoringVersion") or scoring_version,
            } for entry in authoritative_entries],
        },
        "provisionalWindow": {
            "recordType": "provisional_historical_summary",
            "authoritative": False,
            "diagnosticOnly": True,
            "provisionalOnly": True,
            "reason": "DISCIPLINE_UNVERIFIED_REQUIRED",
            "appearanceSampleSize": len(provisional_entries),
            "sampleSize": len(provisional_entries),
            "minutes": _sum(_minutes(provisional_entries)),
            "games": [{
                "gameId": entry.get("gameId"),
                "date": entry.get("date"),
                "provisionalFpts": entry.get("fpts"),
                "resultState": entry.get("resultState"),
                "gradeAvailability": entry.get("gradeAvailability"),
                "scoringStatus": entry.get("scoringStatus"),
                "fptsSource": entry.get("fptsSource"),
                "provisionalScore": True,
            } for entry in provisional_entries],
            "note": ("Provisional historical box-line summaries for rows whose "
                     "required discipline evidence is unverified under the exact "
                     "league weights; never authoritative grading evidence."),
        },
        "evidenceCounts": {
            "byResultState": dict(sorted(evidence_state_counts.items())),
            "byGradeAvailability": dict(sorted(evidence_grade_counts.items())),
            "authoritativeAppearances": sum(
                1 for entry in selected_appearances
                if entry.get("gradeAvailability") == "authoritative"
                and not entry.get("provisionalScore")),
            "provisionalUnverifiedAppearances": len(provisional_entries),
            "pendingUnknownIncompleteAppearances": len(pending_entries),
            "unscorablePlayedAppearances": len(unscorable_appearances),
            "scoredAppearances": len(fpts_combined_values),
            "minutesSampleSize": len(minute_values),
            "verifiedDnpTeamGames": sum(
                1 for entry in team_entries
                if entry.get("outcome") == "verified_dnp"),
            "verifiedDnpExcludedFromScoreRates": len(team_dnp_entries),
            "missingFinalExcludedFromScoreRates": len(team_missing_final_entries),
            "provisionalExcludedFromAuthoritativeRates": len(
                provisional_appearances),
            "unscorableExcludedFromScoreRates": len(unscorable_appearances),
        },
        "separateFromStrictLockIn": (
            "Historical rates use inclusive >= attainment and are separate from "
            "strict Lock-In FPTS > scoreToBeat beat odds."),
    }


def _reliability(probabilities, outcomes, bins=RELIABILITY_BINS):
    probabilities = np.asarray(probabilities, dtype=float)
    outcomes = np.asarray(outcomes, dtype=float)
    edges = np.linspace(0.0, 1.0, bins + 1)
    result = []
    ece = 0.0
    total = len(probabilities)
    for index in range(bins):
        lower, upper = float(edges[index]), float(edges[index + 1])
        if index == bins - 1:
            mask = (probabilities >= lower) & (probabilities <= upper)
        else:
            mask = (probabilities >= lower) & (probabilities < upper)
        count = int(mask.sum())
        if count:
            predicted = float(probabilities[mask].mean())
            observed = float(outcomes[mask].mean())
            ece += count / total * abs(predicted - observed)
            result.append({
                "lower": round(lower, 2), "upper": round(upper, 2), "count": count,
                "meanPredicted": round(predicted, 5),
                "observedRate": round(observed, 5),
            })
        else:
            result.append({
                "lower": round(lower, 2), "upper": round(upper, 2), "count": 0,
                "meanPredicted": None, "observedRate": None,
            })
    return result, float(ece)


def probability_maps(game, *, scoring_version=None, fpts_thresholds=None,
                     minutes_thresholds=None):
    """Extract inclusive probabilities and coverage for saved evidence.

    Works for snapshot forecast objects (``_draws``/``_minutesDraws``) and
    compact persisted revisions (``draws``/``minutesDraws``).  Probabilities
    come only from saved final draws or stored fixed-threshold evidence; the
    published quantiles are never used to estimate them.
    """
    normalized = dict(game or {})
    if "_draws" not in normalized and "draws" in normalized:
        normalized["_draws"] = normalized.get("draws")
    if "_minutesDraws" not in normalized and "minutesDraws" in normalized:
        normalized["_minutesDraws"] = normalized.get("minutesDraws")
    view = forecast_view_statistics(
        normalized, scoring_version=scoring_version,
        fpts_thresholds=fpts_thresholds, minutes_thresholds=minutes_thresholds)
    return {
        "fpts": {float(entry["threshold"]): entry.get("probability")
                 for entry in view["fpts"]["thresholds"]},
        "minutes": {float(entry["threshold"]): entry.get("probability")
                    for entry in view["minutes"]["thresholds"]},
        "coverage": {
            "fpts": view["fpts"]["coverage"],
            "minutes": view["minutes"]["coverage"],
            "all": view["coverage"],
        },
        "reasons": {
            "fpts": view["fpts"].get("coverageReason"),
            "minutes": view["minutes"].get("coverageReason"),
            "all": view.get("coverageReason"),
        },
        "sources": {
            "fpts": view["fpts"].get("source"),
            "minutes": view["minutes"].get("source"),
        },
        "view": view,
    }


def attainment_family_summary(records, thresholds, *, family, actual_key,
                              probability_key, unavailable_reason=None):
    """Reliability summary for one inclusive attainment family.

    Missing compact evidence is reported explicitly rather than treated as a
    zero probability.  Sparse observation counts keep their own status.
    """
    values = [float(threshold) for threshold in thresholds]
    entries = reliability_entries(
        records, values, actual_key=actual_key, probability_key=probability_key)
    evidence_records = 0
    for record in records:
        mapping = record.get(probability_key) or {}
        if any(mapping.get(threshold) is not None for threshold in values):
            evidence_records += 1
    total = len(records)
    if evidence_records == 0:
        coverage = "unavailable"
        reason = unavailable_reason or "ATTAINMENT_EVIDENCE_UNAVAILABLE"
        for entry in entries:
            entry["status"] = "evidence_unavailable"
            entry["reason"] = reason
    elif evidence_records < total:
        coverage = "partial"
        reason = "SOME_REVISIONS_LACK_ATTAINMENT_EVIDENCE"
        for entry in entries:
            entry["evidenceRecords"] = evidence_records
    else:
        coverage = "available"
        reason = None
    return {
        "family": family,
        "operator": OPERATOR,
        "thresholds": entries,
        "records": total,
        "recordsWithEvidence": evidence_records,
        "coverage": coverage,
        "coverageReason": reason,
        "minimumReliableSample": MIN_RELIABILITY_SAMPLE,
    }


def reliability_entries(records, thresholds, *, actual_key, probability_key):
    """Reliability summaries for inclusive attainment observations.

    Each record supplies ``actual_key`` and ``probability_key`` (a mapping
    from threshold to probability).  Sparse samples remain explicitly marked
    instead of being presented as adequate evidence.
    """
    output = []
    for threshold in thresholds:
        threshold = float(threshold)
        pairs = []
        for record in records:
            probability = (record.get(probability_key) or {}).get(threshold)
            if probability is None:
                continue
            actual = record.get(actual_key)
            if actual is None or not math.isfinite(float(actual)):
                continue
            probability = float(probability)
            if not math.isfinite(probability):
                continue
            pairs.append((probability, 1.0 if float(actual) >= threshold else 0.0))
        n = len(pairs)
        if not n:
            output.append({
                "threshold": threshold, "operator": OPERATOR, "n": 0,
                "hits": 0, "observedRate": None, "meanPredicted": None,
                "brier": None, "ece": None, "reliability": [],
                "adequateSample": False, "status": "insufficient_observations",
                "minimumReliableSample": MIN_RELIABILITY_SAMPLE,
            })
            continue
        probabilities = np.array([pair[0] for pair in pairs], dtype=float)
        outcomes = np.array([pair[1] for pair in pairs], dtype=float)
        bins, ece = _reliability(probabilities, outcomes)
        output.append({
            "threshold": threshold, "operator": OPERATOR, "n": n,
            "hits": int(outcomes.sum()),
            "observedRate": round(float(outcomes.mean()), 5),
            "meanPredicted": round(float(probabilities.mean()), 5),
            "brier": round(float(((probabilities - outcomes) ** 2).mean()), 5),
            "ece": round(ece, 5),
            "reliability": bins,
            "adequateSample": n >= MIN_RELIABILITY_SAMPLE,
            "status": "available" if n >= MIN_RELIABILITY_SAMPLE else "sparse",
            "minimumReliableSample": MIN_RELIABILITY_SAMPLE,
        })
    return output
