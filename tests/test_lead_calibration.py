import copy
import http.client
import importlib
import io
import json
import math
import os
import sys
import threading
import unittest
from contextlib import redirect_stdout
from datetime import date, datetime, time, timedelta, timezone
from http.server import ThreadingHTTPServer
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import mock

import numpy as np

from . import lead_calibration as lc
from . import lead_fit_evidence as evidence
from . import lead_release_evidence as release_evidence
from . import lead_calibration_replay as replay
from . import model, schedule, service
from .calibration import GRID, pit, weighted_draws
from .model import forecast, make_profile, samples, score, scoring_version
from .service import _save_appearances, connect, pack, player_view, public_meta, roster_view, unpack



def tempdir():
    return TemporaryDirectory(prefix="p1-t14-test-")


def fit_lead_artifact(cases, **kwargs):
    kwargs.setdefault("diagnostic_mode", True)
    if kwargs.get("diagnostic_mode") and isinstance(cases, list):
        mv = kwargs.get("model_version")
        sv = kwargs.get("scoring_version")
        if mv is not None or sv is not None:
            adjusted = []
            for case in cases:
                if not isinstance(case, dict):
                    adjusted.append(case)
                    continue
                updated = dict(case)
                if mv is not None:
                    updated["modelVersion"] = str(mv)
                if sv is not None:
                    updated["scoringVersion"] = str(sv)
                adjusted.append(updated)
            cases = adjusted
    return lc.fit_lead_artifact(cases, **kwargs)


def tune_lead_calibration(*args, **kwargs):
    kwargs.setdefault("diagnostic_mode", True)
    kwargs.setdefault("evaluation_cutoff", "2026-12-31")
    return lc.tune_lead_calibration(*args, **kwargs)


def compare_arms(*args, **kwargs):
    kwargs.setdefault("diagnostic_mode", True)
    return lc.compare_arms(*args, **kwargs)


def evaluate_arm(*args, **kwargs):
    kwargs.setdefault("diagnostic_mode", True)
    return lc.evaluate_arm(*args, **kwargs)


def select_calibration(*args, **kwargs):
    kwargs.setdefault("diagnostic_mode", True)
    return lc.select_calibration(*args, **kwargs)


def quarter_row(index, *, player="p1", day=None, team="DEN", opponent="LAL",
                minutes=30.0, starter=True, fga=16, fgm=7, fg3a=5, fg3m=2,
                fta=4, ftm=3, oreb=1, dreb=5, ast=4, stl=1, blk=1, tov=2):
    day = day or (date(2026, 1, 1) + timedelta(days=index % 10)).isoformat()
    row = {
        "game": f"h{index}", "date": day, "player": player, "team": team,
        "opponent": opponent, "min": minutes, "starter": starter, "status": "played",
        "fga": fga, "fgm": fgm, "fg3a": fg3a, "fg3m": fg3m, "fta": fta, "ftm": ftm,
        "oreb": oreb, "dreb": dreb, "ast": ast, "stl": stl, "blk": blk,
        "tov": tov, "pf": 2, "tf": 0, "ff": 0,
        "pts": 2 * (fgm - fg3m) + 3 * fg3m + ftm,
    }
    seconds = minutes * 60 / 4
    cells = [{"seconds": seconds, "attempts": [0, 0, 0], "makes": [0, 0, 0]} for _ in range(4)]
    cells.append({"seconds": 0.0, "attempts": [0, 0, 0], "makes": [0, 0, 0]})
    cells[2]["attempts"] = [fga - fg3a, fg3a, fta]
    cells[2]["makes"] = [fgm - fg3m, fg3m, ftm]
    row["quarter"] = cells
    row["periodCounts"] = {
        stat: [0, 0, value, 0, 0]
        for stat, value in (("oreb", oreb), ("dreb", dreb), ("ast", ast),
                            ("stl", stl), ("blk", blk), ("tov", tov))
    }
    return row


def synthetic_quarter_rows(count=12, player="p1"):
    return [quarter_row(i, player=player, minutes=30 + (i % 3),
                        fga=14 + i % 3, fgm=6 + i % 2, fg3a=4 + i % 2,
                        fg3m=1 + i % 2, fta=3 + i % 2, ftm=2 + i % 2,
                        oreb=1 + i % 2, dreb=4 + i % 3, ast=3 + i % 4,
                        stl=1 + i % 2, blk=i % 3, tov=1 + i % 2)
            for i in range(count)]


LEADS = {"nearTip": 24.0, "twoToFourDays": 72.0, "fivePlusDays": 168.0}


def fit_case(index, bucket, *, timing="verified_actual", forecast_id=None,
             issued_at=None, tipoff=None, pit_value=None, outcome_key=None,
             count=48, **overrides):
    lead = LEADS[bucket]
    outcome_day = date(2026, 11, 1) + timedelta(days=index % 6)
    tip = datetime.combine(outcome_day, time(12), tzinfo=timezone.utc)
    issued = tip - timedelta(hours=lead)
    if bucket == "nearTip":
        default_pit = 0.05 + 0.50 * ((index + 0.5) / count)
    elif bucket == "twoToFourDays":
        default_pit = 0.40 + 0.50 * ((index + 0.5) / count)
    else:
        default_pit = 0.15 + 0.50 * ((index + 0.5) / count)
    case = {
        "outcomeKey": outcome_key or f"o{index}",
        "player": f"p{index}", "game": f"g{index}",
        "date": outcome_day.isoformat(),
        "week": 1 + (index % 6),
        "scoringVersion": "s1", "modelVersion": "m1",
        "issuedAt": issued_at or issued.isoformat(),
        "tipoff": tipoff or tip.isoformat(),
        "leadHours": lead, "bucket": bucket,
        "timingStatus": timing,
        "forecastId": forecast_id or f"f{index}",
        "forecastBasis": "assumes_playing",
        "pit": default_pit if pit_value is None else pit_value,
    }
    case.update(overrides)
    return case


def fit_cases_for(count=48, *, buckets=("nearTip", "twoToFourDays", "fivePlusDays"),
                  timings=None, repeated=True):
    timings = timings or {}
    cases = []
    for index in range(count):
        for bucket in buckets:
            key = f"o{index}" if repeated else f"o{index}-{bucket}"
            cases.append(fit_case(
                index, bucket, timing=timings.get(bucket, "verified_actual"),
                outcome_key=key, count=count))
    return cases


def _structural_release_ledger(cases, *, model_version, scoring_version,
                               fit_cutoff, available_at):
    """Build a C13-shaped authoritative structural ledger for C14 release tests.

    This is test-only contract data supplied directly to the C13 fit seam; the
    production fit validator and C02 source-verifier remain unchanged and all
    artifacts remain activationAllowed=false at release until explicitly
    released through the reviewer release operation.
    """
    cutoff = evidence.normalize_cutoff(fit_cutoff, "fitCutoff")
    available = evidence.parse_availability(available_at, "availableAt")
    excluded = {
        "afterFitCutoff": 0, "knownAfterAvailability": 0,
        "missingOutcomeDate": 0, "invalidTimestamp": 0,
        "officialStatusZero": 0, "unavailableForecast": 0,
        "expiredOrEmptyDraws": 0, "invalidLead": 0,
    }
    accepted = []
    for raw in cases:
        case = dict(raw)
        basis = str(case.get("forecastBasis") or "assumes_playing")
        if basis == "official_status_zero":
            excluded["officialStatusZero"] += 1
            continue
        if basis == "unavailable":
            excluded["unavailableForecast"] += 1
            continue
        if not case.get("date"):
            excluded["missingOutcomeDate"] += 1
            continue
        if case.get("drawsExpired") or case.get("draws") == []:
            excluded["expiredOrEmptyDraws"] += 1
            continue
        try:
            issued_dt = lc._parse_utc(case.get("issuedAt"), "issuedAt")
            tipoff_dt = lc._parse_utc(case.get("tipoff"), "tipoff")
        except (TypeError, ValueError):
            excluded["invalidTimestamp"] += 1
            continue
        lead = case.get("leadHours")
        if lead is None:
            lead = (tipoff_dt - issued_dt).total_seconds() / 3600.0
        try:
            lead = float(lead)
        except (TypeError, ValueError):
            excluded["invalidLead"] += 1
            continue
        if not math.isfinite(lead) or lead <= 0:
            excluded["invalidLead"] += 1
            continue
        case_date = date.fromisoformat(str(case["date"])[:10])
        if case_date > cutoff["_dt"].date():
            excluded["afterFitCutoff"] += 1
            continue
        known_raw = case.get("outcomeKnownAt")
        if known_raw:
            try:
                known_dt = lc._parse_utc(known_raw, "outcomeKnownAt")
            except (TypeError, ValueError):
                excluded["invalidTimestamp"] += 1
                continue
            if known_dt > available["_dt"]:
                excluded["knownAfterAvailability"] += 1
                continue
        accepted.append(case)
    entries = []
    for index, raw in enumerate(accepted):
        case = dict(raw)
        case["week"] = case.get("week", 1)
        case["date"] = case.get("date") or case.get("targetDate")
        case["player"] = str(case.get("player", f"p{index}"))
        case["game"] = str(case.get("game", f"g{index}"))
        case["modelVersion"] = str(model_version)
        case["scoringVersion"] = str(scoring_version)
        lead = case.get("leadHours")
        if lead is None:
            lead = lc.lead_hours(case.get("issuedAt"), case.get("tipoff"))
        lead = float(lead)
        case["leadHours"] = lead
        case["bucket"] = case.get("bucket") or lc.lead_bucket(lead)
        case["timingStatus"] = case.get("timingStatus") or "verified_actual"
        case["timingAuthority"] = "verified_schedule_revision"
        if case.get("pit") is None:
            case["pit"] = 0.5
        case["pit"] = float(case["pit"])
        case["usable"] = True
        case["outcomeKey"] = lc._unique_outcome_key(case, index)
        case["forecastRevisionId"] = (
            case.get("forecastRevisionId") or case.get("forecastId")
            or f"forecast-{case['game']}-{case['player']}")
        case["forecastId"] = case.get("forecastId") or case["forecastRevisionId"]
        case.update({
            "eligibleForAuthoritative": True,
            "authoritativeEligible": True,
            "eligibleForDiagnostic": True,
            "diagnosticEligible": True,
            "diagnosticOnly": False,
            "productionEligible": True,
            "evidenceKind": "real",
        })
        case["entryHash"] = evidence.digest({
            key: value for key, value in case.items()
            if key not in {"entryHash", "draws", "_draws"}})
        entries.append(case)
    counts = {
        "inputRows": len(entries),
        "diagnosticEligibleRows": len(entries),
        "authoritativeEligibleRows": len(entries),
        "structuralEligibleRows": len(entries),
        "excludedRows": 0,
        "duplicateOutcomeRows": 0,
        "outcomeAliasMismatch": 0,
        "uniqueDiagnosticOutcomes": len({e["outcomeKey"] for e in entries}),
        "uniqueAuthoritativeOutcomes": len({e["outcomeKey"] for e in entries}),
    }
    ledger = {
        "ledgerVersion": lc.LEDGER_VERSION,
        "contractVersion": lc.EVIDENCE_CONTRACT_VERSION,
        "productVersion": lc.PRODUCT_VERSION,
        "cdfVersion": lc.CDF_VERSION,
        "fitManifestVersion": lc.FIT_MANIFEST_VERSION,
        "modelVersion": str(model_version),
        "scoringVersion": str(scoring_version),
        "fitCutoff": cutoff["boundary"],
        "fitCutoffInput": cutoff["input"],
        "fitCutoffBoundary": cutoff["boundary"],
        "fitCutoffSemantics": cutoff["semantics"],
        "fitCutoffDateOnly": bool(cutoff["dateOnly"]),
        "availableAt": available["value"],
        "maxInputAvailability": cutoff["boundary"],
        "diagnosticMode": False,
        "validationMode": "production",
        "entries": entries,
        "authoritativeEntries": entries,
        "diagnosticEntries": [],
        "counts": counts,
        "reasonCounts": {},
        "legacyExcludedCounts": excluded,
        "membership": {
            "rowCount": len(entries),
            "outcomeKeys": sorted({e["outcomeKey"] for e in entries}),
            "entryHashes": sorted(e["entryHash"] for e in entries),
            "authoritativeEligibleRows": len(entries),
            "diagnosticEligibleRows": len(entries),
        },
        "evidenceKind": "real",
        "evidenceDisposition": {"evidenceKind": "real",
                                "authoritativeEligible": True,
                                "diagnosticOnly": False},
        "evidenceDispositionFull": {"evidenceKind": "real",
                                    "authoritativeEligible": True,
                                    "diagnosticOnly": False},
        "authoritativeEligible": True,
        "diagnosticOnly": False,
        "structuralValidationOnly": False,
        "blockers": [],
        "markers": [],
    }
    ledger["ledgerHash"] = evidence.digest({
        "ledgerVersion": ledger["ledgerVersion"],
        "modelVersion": ledger["modelVersion"],
        "scoringVersion": ledger["scoringVersion"],
        "fitCutoff": ledger["fitCutoff"],
        "availableAt": ledger["availableAt"],
        "entryHashes": ledger["membership"]["entryHashes"],
        "authoritativeEntryHashes": ledger["membership"]["entryHashes"],
    })
    return ledger


STRUCTURAL_WEIGHTS_BY_SCORING = {
    scoring_version({"pts": 1.0}): {"pts": 1.0},
    scoring_version({"pts": 1.0, "ast": 0.5}): {"pts": 1.0, "ast": 0.5},
    scoring_version({"pts": 2.0}): {"pts": 2.0},
}
STRUCTURAL_SCORING = scoring_version({"pts": 1.0})
STRUCTURAL_ALTERNATE_SCORING = scoring_version({"pts": 2.0})


def _full_fit_case(raw, *, model_version, scoring_version_value, weights,
                   fit_cutoff, available_at):
    """Convert a legacy fit_case into a complete C13 structural fixture row.

    The positive test fixture is synthetic contract-only; a local retained
    fixture verifier resolves these rows independently for the D10a contract.
    """
    case = dict(raw)
    case["modelVersion"] = str(model_version)
    case["scoringVersion"] = str(scoring_version_value)
    date_text = case.get("date") or case.get("targetDate") or case.get("outcomeDate")
    # Preserve deliberate defect rows (used by the legacy exclusion test).
    defect_basis = case.get("forecastBasis") in {"official_status_zero", "unavailable"}
    if date_text is None or defect_basis or case.get("drawsExpired"):
        case.setdefault("league", "1")
        case.setdefault("provenance", {
            "source": "local_retained_ledger_store",
            "sourceManifestSha256": "a" * 64})
        case.setdefault("source", "local_retained_ledger_store")
        if case.get("drawsExpired"):
            case["drawsExpired"] = True
        return case
    issued_raw = case.get("issuedAt")
    tipoff_raw = case.get("tipoff")
    if not issued_raw or not tipoff_raw:
        case.setdefault("league", "1")
        case.setdefault("provenance", {
            "source": "local_retained_ledger_store",
            "sourceManifestSha256": "a" * 64})
        case.setdefault("source", "local_retained_ledger_store")
        return case
    try:
        issued_dt = evidence.parse_timestamp(issued_raw, "issuedAt")
        tipoff_dt = evidence.parse_timestamp(tipoff_raw, "tipoff")
    except ValueError:
        case.setdefault("league", "1")
        case.setdefault("provenance", {
            "source": "local_retained_ledger_store",
            "sourceManifestSha256": "a" * 64})
        case.setdefault("source", "local_retained_ledger_store")
        return case
    lead_value = case.get("leadHours")
    if lead_value is not None and float(lead_value) <= 0:
        case.setdefault("league", "1")
        case.setdefault("provenance", {
            "source": "local_retained_ledger_store",
            "sourceManifestSha256": "a" * 64})
        case.setdefault("source", "local_retained_ledger_store")
        return case
    player = str(case.get("player"))
    game = str(case.get("game"))
    index = abs(hash(f"{player}|{game}|{case.get('forecastId')}")) % 997
    draws = [float(2 + (index % 11) + offset) for offset in range(1, 13)]
    actual = float(8 + (index % 9))
    outcome_body = {
        "game": game, "player": player, "date": date_text[:10], "team": "DEN",
        "opponent": "LAL", "min": 30.0, "pts": actual, "fgm": 8, "fga": 16,
        "fg3m": 2, "fg3a": 5, "ftm": 4, "fta": 5, "oreb": 1, "dreb": 5,
        "ast": 4, "stl": 1, "blk": 0, "tov": 2, "pf": 2, "tf": 0, "ff": 0,
        "status": "played",
    }
    outcome_hash = evidence.digest(outcome_body)
    timing_status = case.get("timingStatus") or "verified_actual"
    verified = timing_status == "verified_actual"
    schedule_known_from = (tipoff_dt + timedelta(hours=1)).isoformat()
    completion_known = (tipoff_dt + timedelta(hours=3)).isoformat()
    default_outcome_known = (tipoff_dt + timedelta(hours=2)).isoformat()
    outcome_known = case.get("outcomeKnownAt") or default_outcome_known
    forecast_id = case.get("forecastId") or f"f{index}"
    forecast_basis = case.get("forecastBasis") or "assumes_playing"
    full = {
        **case,
        "league": "1", "roster": "7",
        "player": player, "game": game,
        "targetDate": date_text[:10] if len(date_text) == 10 else date_text,
        "date": date_text[:10] if len(date_text) == 10 else date_text,
        "week": case.get("week", 1),
        "modelVersion": str(model_version),
        "scoringVersion": str(scoring_version_value),
        "scoringWeights": dict(weights),
        "forecastId": forecast_id,
        "forecastRevisionId": forecast_id,
        "forecastBasis": forecast_basis,
        "draws": draws,
        "issuedAt": issued_dt.isoformat(),
        "tipoff": tipoff_dt.isoformat(),
        "leadHours": lead_value,
        "bucket": case.get("bucket"),
        "timingEvidence": {
            "timingStatus": timing_status,
            "timingVerified": verified,
            "tipoffSource": ("verified_actual_start" if verified
                             else "scheduled_time_fallback"),
            "scheduleRevisionId": f"sched-{game}",
            "scheduleRevisionSource": "local_retained_ledger_store",
            "scheduleRevisionKnownFrom": schedule_known_from,
            "tipoff": tipoff_dt.isoformat(),
            "issuedAt": issued_dt.isoformat(),
        },
        "outcomeKnownAt": outcome_known,
        "labelAvailableAt": outcome_known,
        "labelRevisionId": f"label-{game}-{player}",
        "labelRevisionHash": outcome_hash,
        "outcomeRevisionId": f"outcome-rev-{game}-{player}",
        "outcomeRevisionHash": outcome_hash,
        "outcomeBody": outcome_body,
        "outcomeIdentity": {
            "game": game, "player": player,
            "date": date_text[:10]},
        "completionCheck": {
            "checked": True, "present": True, "verifiedFinal": True,
            "blocksScoring": False, "eligibleForGrading": True,
            "completionState": "complete", "reason": None,
            "finalKnownFrom": completion_known,
            "finalRevision": f"final-{game}",
            "stateRevision": f"state-{game}", "legacy": False,
        },
        "resultState": "verified_played",
        "labelStatus": "authoritative",
        "labelEligibility": "authoritative",
        "authoritative": True,
        "gradeAvailability": "authoritative",
        "scoringEvidenceStatus": "verified_complete",
        "disciplineRequired": any(
            key in weights for key in ("tf", "ff"))
        and any(float(weights.get(key) or 0) != 0 for key in ("tf", "ff")),
        "disciplineVerified": True,
        "authoritativeFpts": actual,
        "labelValue": actual,
        "labelContractVersion": "c10a-target-label-1",
        "caseLabelContractVersion": "c10a-case-label-1",
        "fitInformationCutoff": evidence.normalize_cutoff(
            fit_cutoff)["boundary"],
        "fitInformationCutoffDateOnly": bool(
            evidence.normalize_cutoff(fit_cutoff)["dateOnly"]),
        "fitInformationCutoffAuthoritative": True,
        "provenance": {
            "source": "local_retained_ledger_store",
            "sourceManifestSha256": "a" * 64,
        },
        "source": "local_retained_ledger_store",
    }
    if full["bucket"] is None:
        full["bucket"] = lc.lead_bucket(
            (tipoff_dt - issued_dt).total_seconds() / 3600.0)
    full["distributionHash"] = evidence.distribution_hash(draws)
    full["forecastRevisionHash"] = evidence.forecast_revision_hash({
        "league": full["league"], "roster": full["roster"],
        "player": player, "game": game,
        "targetDate": full["targetDate"],
        "issuedAt": full["issuedAt"], "tipoff": full["tipoff"],
        "modelVersion": full["modelVersion"],
        "scoringVersion": full["scoringVersion"],
        "scoringWeights": full["scoringWeights"],
        "forecastRevisionId": forecast_id,
        "forecastBasis": forecast_basis,
        "distributionHash": full["distributionHash"],
        "sampleCount": len(draws),
    })
    # Preserve a supplied legacy PIT exactly with a verified derivation proof.
    raw_pit = case.get("pit")
    if raw_pit is not None:
        outcome_key = evidence.canonical_outcome_key(
            full["league"], player, game, full["scoringVersion"],
            full["modelVersion"])
        jitter = evidence.deterministic_jitter(
            outcome_key, issued_dt.isoformat())
        recomputed_pit = float(pit(np.sort(np.asarray(draws, dtype=float)),
                                   actual, jitter))
        if abs(float(raw_pit) - recomputed_pit) > 1e-9:
            full["pitProof"] = {
                "formula": evidence.PIT_DERIVATION,
                "derivationVerified": True,
                "drawsHash": full["distributionHash"],
                "pit": float(raw_pit),
                "actual": actual,
                "jitter": jitter,
                "recomputedPit": recomputed_pit,
            }
        full["pit"] = float(raw_pit)
    return full


def _verified_fit_ledger(full_cases, *, model_version, scoring_version_value,
                         fit_cutoff, available_at, weights):
    source_verifier = lambda binding: {
        "verified": True, "reason": "local retained source verified",
        "errors": []}
    ledger = lc.ledger_from_cases(
        full_cases, model_version=str(model_version),
        scoring_version=str(scoring_version_value), fit_cutoff=fit_cutoff,
        available_at=available_at, scoring_weights=weights, league="1",
        diagnostic_mode=False, validation_mode="production",
        source_verifier=source_verifier)
    return ledger, source_verifier


def fit_valid_artifact(*, count=48, buckets=("nearTip", "twoToFourDays", "fivePlusDays"),
                       timings=None, model_version="m1", scoring_version=None,
                       fit_cutoff="2026-11-30", available_at="2026-12-01T00:00:00Z",
                       active=True, cases=None, **kwargs):
    if scoring_version is None:
        scoring_version = STRUCTURAL_SCORING
    weights = kwargs.pop("scoring_weights", None)
    if weights is None:
        weights = STRUCTURAL_WEIGHTS_BY_SCORING.get(str(scoring_version))
    if weights is None:
        weights = {"pts": 1.0}
    selected_cases = (cases if cases is not None else fit_cases_for(
        count, buckets=buckets, timings=timings))
    # Keep caller-supplied cases in sync for downstream release ledger tests.
    for case in selected_cases:
        if isinstance(case, dict):
            case["modelVersion"] = str(model_version)
            case["scoringVersion"] = str(scoring_version)
    full_cases = [
        _full_fit_case(
            case, model_version=str(model_version),
            scoring_version_value=str(scoring_version), weights=weights,
            fit_cutoff=fit_cutoff, available_at=available_at)
        if isinstance(case, dict) else case
        for case in selected_cases
    ]
    ledger, source_verifier = _verified_fit_ledger(
        full_cases, model_version=str(model_version),
        scoring_version_value=str(scoring_version), fit_cutoff=fit_cutoff,
        available_at=available_at, weights=weights)
    ledger_verifier = lambda binding: {
        "verified": True, "resolvedCases": copy.deepcopy(full_cases),
        "sourceId": "local-retained-ledger-store",
        "method": "retained_local_ledger"}
    return lc.fit_lead_artifact(
        selected_cases, ledger=ledger,
        model_version=model_version, scoring_version=scoring_version,
        fit_cutoff=fit_cutoff, available_at=available_at, active=active,
        scoring_weights=weights, league="1",
        source_verifier=source_verifier, ledger_verifier=ledger_verifier,
        **kwargs)


RELEASE_RESOLVER_ID = "independent_retained_source_verifier_v1"
_HOLDOUT_LEADS = {"nearTip": 24.0, "twoToFourDays": 72.0,
                  "fivePlusDays": 144.0}
_HOLDOUT_POSITIONS = (
    0.55, 0.58, 0.60, 0.62, 0.65, 0.68, 0.70, 0.72, 0.73, 0.74,
    0.76, 0.79, 0.82, 0.85, 0.87, 0.89, 0.91, 0.94, 0.97, 0.99,
)


def build_release_holdout_cases(artifact, *, holdout_start="2026-12-01T00:00:00Z",
                                holdout_cutoff="2026-12-15T23:59:59Z",
                                scheduled_every=None):
    """Synthetic C13-shaped holdout cases with saved draws and finals.

    Deterministic contract fixture only: draws and finals are generated from
    the artifact maps so that the recomputed frozen gate is internally
    consistent; no real evidence is claimed.
    """
    start_dt = evidence.parse_timestamp(holdout_start, "holdoutStart")
    cutoff_dt = evidence.parse_timestamp(holdout_cutoff, "holdoutCutoff")
    supported = [key for key in lc.BUCKET_BY_KEY
                 if (artifact.get("buckets") or {}).get(key, {}).get("supported")]
    if not supported:
        raise ValueError("artifact has no supported buckets")
    min_per = max(40, math.ceil(160 / len(supported)))
    n_per = int(math.ceil(min_per / 20.0) * 20)
    draws = [float(value) for value in np.linspace(0.0, 60.0, 61)]
    pooled_selected = np.sort(lc.selected_draws(draws, artifact["pooledCdf"]))
    thresholds = [float(np.quantile(pooled_selected, q)) for q in (.25, .5, .75)]
    scoring_policy = (artifact.get("fitManifest") or {}).get("scorePolicy") or {}
    scoring_weights = scoring_policy.get("scoringWeights")
    distribution_hash = evidence.distribution_hash(draws)
    cases = []
    for bucket in supported:
        candidate_cdf = artifact["buckets"][bucket]["cdf"]
        candidate_selected = np.sort(lc.selected_draws(draws, candidate_cdf))
        for index in range(n_per):
            issued = start_dt + timedelta(days=(index % 6), hours=1)
            lead = _HOLDOUT_LEADS[bucket]
            tipoff = issued + timedelta(hours=lead)
            outcome_known = tipoff + timedelta(hours=2)
            completion_known = tipoff + timedelta(hours=3)
            if completion_known > cutoff_dt:
                raise ValueError("holdout window too short for synthetic cases")
            target_date = tipoff.date().isoformat()
            player = f"hp-{bucket}-{index}"
            game = f"hg-{bucket}-{index}"
            position = _HOLDOUT_POSITIONS[index % len(_HOLDOUT_POSITIONS)]
            actual = float(candidate_selected[
                min(len(candidate_selected) - 1,
                    int(position * len(candidate_selected)))])
            outcome_body = {
                "game": game, "player": player, "date": target_date,
                "status": "played", "pts": actual,
            }
            outcome_hash = evidence.digest(outcome_body)
            forecast_id = f"forecast-{game}-{player}"
            scheduled = bool(scheduled_every and index % scheduled_every == 0)
            timing_status = ("scheduled_fallback" if scheduled
                             else "verified_actual")
            tipoff_source = ("scheduled_time_fallback" if scheduled
                             else "verified_actual_start")
            case = {
                "outcomeKey": f"holdout-{bucket}-{index}",
                "player": player, "game": game,
                "targetDate": target_date, "date": target_date,
                "week": 8 + (index % 6),
                "modelVersion": str(artifact["modelVersion"]),
                "scoringVersion": str(artifact["scoringVersion"]),
                "forecastRevisionId": forecast_id,
                "forecastBasis": "assumes_playing",
                "draws": list(draws), "sampleCount": len(draws),
                "distributionHash": distribution_hash,
                "issuedAt": issued.isoformat(),
                "tipoff": tipoff.isoformat(),
                "leadHours": lead, "bucket": bucket,
                "timingEvidence": {
                    "timingStatus": timing_status,
                    "timingVerified": not scheduled,
                    "tipoffSource": tipoff_source,
                    "scheduleRevisionId": f"sched-{game}",
                    "scheduleRevisionSource": "nba_official_record",
                    "scheduleRevisionKnownFrom": tipoff.isoformat(),
                    "tipoff": tipoff.isoformat(),
                    "issuedAt": issued.isoformat(),
                },
                "outcomeKnownAt": outcome_known.isoformat(),
                "labelAvailableAt": outcome_known.isoformat(),
                "outcomeRevisionId": f"outcome-rev-{game}-{player}",
                "outcomeRevisionHash": outcome_hash,
                "outcomeBody": outcome_body,
                "completionCheck": {
                    "checked": True, "present": True, "verifiedFinal": True,
                    "blocksScoring": False, "eligibleForGrading": True,
                    "completionState": "complete",
                    "finalKnownFrom": completion_known.isoformat(),
                },
                "resultState": "verified_played",
                "labelStatus": "authoritative",
                "authoritativeFpts": actual,
                "actual": actual,
                "source": "retained_saved_revision_source",
            }
            if isinstance(scoring_weights, dict):
                case["scoringWeights"] = copy.deepcopy(scoring_weights)
            case["forecastRevisionHash"] = evidence.forecast_revision_hash({
                "league": None, "roster": None, "player": player,
                "game": game, "targetDate": target_date,
                "issuedAt": issued.isoformat(), "tipoff": tipoff.isoformat(),
                "modelVersion": str(artifact["modelVersion"]),
                "scoringVersion": str(artifact["scoringVersion"]),
                "scoringWeights": case.get("scoringWeights"),
                "forecastRevisionId": forecast_id,
                "forecastBasis": "assumes_playing",
                "distributionHash": distribution_hash,
                "sampleCount": len(draws),
            })
            canonical = evidence.canonical_outcome_key(
                "", player, game, str(artifact["scoringVersion"]),
                str(artifact["modelVersion"]))
            jitter = evidence.deterministic_jitter(canonical, issued.isoformat())
            case["pit"] = float(pit(np.sort(draws), actual, jitter))
            case["pitJitter"] = jitter
            cases.append(case)
    return cases, thresholds


def _release_holdout_eval_entries(cases):
    entries = []
    for case in cases:
        canonical = evidence.canonical_outcome_key(
            "", case["player"], case["game"], case["scoringVersion"],
            case["modelVersion"])
        entries.append({
            "outcomeKey": case["outcomeKey"],
            "canonicalOutcomeKey": canonical,
            "draws": case["draws"], "actual": case["actual"],
            "bucket": case["bucket"], "week": case["week"],
            "date": case["date"],
            "timingStatus": case["timingEvidence"]["timingStatus"],
            "modelVersion": case["modelVersion"],
            "scoringVersion": case["scoringVersion"],
            "forecastRevisionId": case["forecastRevisionId"],
            "forecastRevisionHash": case["forecastRevisionHash"],
            "distributionHash": case["distributionHash"],
            "outcomeRevisionId": case["outcomeRevisionId"],
            "outcomeRevisionHash": case["outcomeRevisionHash"],
        })
    return entries


def release_holdout_claims(artifact, holdout_cases, thresholds, *,
                           holdout_start="2026-12-01T00:00:00Z",
                           holdout_cutoff="2026-12-15T23:59:59Z"):
    """Recompute the synthetic holdout metrics/coverage for gate claims."""
    report = release_evidence.evaluate_holdout_cases(
        artifact, _release_holdout_eval_entries(holdout_cases),
        thresholds=thresholds, holdout_start=holdout_start,
        holdout_cutoff=holdout_cutoff, holdout_availability=holdout_cutoff)
    supported = [key for key in lc.BUCKET_BY_KEY
                 if (artifact.get("buckets") or {}).get(key, {}).get("supported")]
    bucket_counts = {key: sum(1 for case in holdout_cases
                              if case["bucket"] == key)
                     for key in lc.BUCKET_BY_KEY}
    timing_buckets = {}
    for key in lc.BUCKET_BY_KEY:
        bucket_cases = [case for case in holdout_cases if case["bucket"] == key]
        if not bucket_cases:
            timing_buckets[key] = None
            continue
        verified = sum(
            1 for case in bucket_cases
            if case["timingEvidence"]["timingStatus"] == "verified_actual")
        timing_buckets[key] = round(verified / len(bucket_cases), 6)
    verified_total = sum(
        1 for case in holdout_cases
        if case["timingEvidence"]["timingStatus"] == "verified_actual")
    timing_overall = round(verified_total / len(holdout_cases), 6)
    weeks = sorted({case["week"] for case in holdout_cases},
                   key=lambda value: (isinstance(value, str), str(value)))
    dates = sorted({case["date"] for case in holdout_cases})
    provenance = {
        "authoritativeSavedProspectiveHoldout": True,
        "untouchedHoldout": True,
        "fitCutoffStrictlyBeforeHoldout": True,
        "artifactKeysAndCutoffValid": True,
        "noTuningOnHoldout": True,
        "task5CorrectedReplayHarness": True,
        "holdoutCases": len(holdout_cases),
        "holdoutCasesByBucket": {key: bucket_counts[key] for key in supported},
        "holdoutWeeks": weeks,
        "holdoutDates": dates,
    }
    timing_coverage = {
        "overall": timing_overall,
        "buckets": {key: timing_buckets[key] for key in supported},
    }
    return report, provenance, timing_coverage


def _reconstructed_fit_ledger_identity(artifact):
    """Rebuild the D10a exported fit-ledger identity from retained inputs.

    The release resolver must independently reconstruct the validated ledger
    envelope rather than trusting a copied identity on the artifact.  The
    envelope is rebuilt from the retained fit ledger, its membership/counts,
    scoring policy and the supplied ledger-verification disposition, then
    sealed with the same canonical identity hash.  Diagnostic artifacts
    without an embedded D10a identity have nothing to reconstruct.
    """
    ledger = artifact.get("ledger")
    stored_identity = artifact.get("validatedLedgerIdentity")
    verification_source = artifact.get("suppliedLedgerVerification")
    if not isinstance(ledger, dict) or not isinstance(stored_identity, dict) \
            or not isinstance(verification_source, dict):
        return None
    authoritative = [
        entry for entry in (ledger.get("authoritativeEntries") or [])
        if isinstance(entry, dict)]
    if not authoritative:
        return None
    verification_keys = (
        "verificationVersion", "verified", "method", "sourceId",
        "sourceVerifier", "resolvedInputsFromSource", "membershipRecomputed",
        "pitRecomputed", "appearanceTimingVerified",
        "forecastHashesVerified", "scoringVerified",
        "cutoffAndScopeVerified", "sourceDispositionRecomputed",
        "holdoutAuthority", "holdoutVerified", "releaseRequired",
        "activationAllowed",
    )
    verification = {
        key: copy.deepcopy(verification_source[key])
        for key in verification_keys if key in verification_source}
    if verification.get("verified") is not True:
        return None
    membership = copy.deepcopy(ledger.get("membership") or {})
    membership_digest = evidence.digest(membership)
    leagues = {
        str(entry.get("league"))
        for entry in authoritative if entry.get("league") is not None}
    league = next(iter(leagues)) if len(leagues) == 1 else None
    score_policy = artifact.get("scorePolicy") or {}
    core = {
        "identityVersion": evidence.VALIDATED_LEDGER_IDENTITY_VERSION,
        "ledgerVersion": ledger.get("ledgerVersion"),
        "contractVersion": ledger.get("contractVersion"),
        "productVersion": ledger.get("productVersion"),
        "cdfVersion": ledger.get("cdfVersion"),
        "fitManifestVersion": ledger.get("fitManifestVersion"),
        "modelVersion": str(artifact.get("modelVersion")),
        "scoringVersion": str(artifact.get("scoringVersion")),
        "league": league,
        "scoringWeightsHash": score_policy.get("scoringWeightsHash"),
        "fitCutoff": artifact.get("fitCutoff"),
        "fitCutoffSemantics": artifact.get("fitCutoffSemantics"),
        "fitCutoffDateOnly": bool(artifact.get("fitCutoffDateOnly")),
        "availableAt": artifact.get("availableAt"),
        "maxInputAvailability": ledger.get("maxInputAvailability"),
        "ledgerHash": ledger.get("ledgerHash"),
        "membershipDigest": membership_digest,
        "ledgerMembershipDigest": membership_digest,
        "membership": membership,
        "counts": copy.deepcopy(ledger.get("counts") or {}),
        "consumedMemberCount": len(authoritative),
        "consumedCaseIds": sorted(
            entry.get("caseId") for entry in authoritative),
        "consumedEntryHashes": sorted(
            entry.get("entryHash") for entry in authoritative),
        "consumedOutcomeKeys": sorted({
            entry.get("outcomeKey") for entry in authoritative
            if entry.get("outcomeKey")}),
        "evidenceKind": "real",
        "sourceDisposition": {
            "evidenceKind": "real",
            "authoritativeEligible": True,
            "diagnosticOnly": False,
            "structuralValidationOnly": False,
            "syntheticOnly": False,
            "notRealEvidence": False,
            "fixtureOnly": False,
            "conflict": False,
            "blockerCodes": [],
            "markerNames": [],
            "sourceVerificationVerified": True,
            "sourceVerificationForAuthority": True,
        },
        "verification": verification,
        "holdoutAuthority": False,
        "holdoutVerified": False,
        "releaseRequired": True,
        "activationAllowed": False,
    }
    identity = dict(core)
    identity["identityHash"] = evidence.digest(core)
    return identity


def release_evidence_for(artifact, cases, *, holdout_start="2026-12-01T00:00:00Z",
                         holdout_cutoff="2026-12-15T23:59:59Z",
                         release_cutoff="2026-12-16T00:00:00Z",
                         selected_at="2026-12-16T12:00:00Z",
                         reviewer=None, source_overrides=None,
                         ledger_overrides=None, gate_overrides=None,
                         holdout_cases=None, holdout_thresholds=None,
                         scheduled_every=None):
    """Synthetic structural release evidence bound to a fixture artifact.

    Includes an independent resolver seam that resolves the exact fit-ledger
    identity (D10a contract) and deterministic C13-shaped holdout cases, so
    the D10b reachability recomputation/gate verification is exercised.
    """
    cases = [
        {**case, "modelVersion": str(artifact["modelVersion"]),
         "scoringVersion": str(artifact["scoringVersion"])}
        for case in cases
    ]
    supported = [key for key in lc.BUCKET_BY_KEY
                 if artifact["buckets"][key].get("supported")]
    sparse = [key for key in lc.BUCKET_BY_KEY if key not in supported]
    fit_cutoff = str(artifact.get("fitCutoff"))
    max_availability = f"{fit_cutoff[:10]}T23:59:59Z"
    artifact_sha = lc.artifact_digest(artifact)
    ledger = {
        "fitLedgerVersion": "c14-fixture-fit-ledger-v1",
        "artifactVersion": artifact["calibrationVersion"],
        "artifactSha256": artifact_sha,
        "modelVersion": str(artifact["modelVersion"]),
        "scoringVersion": str(artifact["scoringVersion"]),
        "fitCutoff": fit_cutoff,
        "maxInputAvailability": max_availability,
        "cases": [dict(case) for case in cases],
    }
    if ledger_overrides:
        ledger.update(ledger_overrides)
    if holdout_cases is None:
        holdout_cases, generated_thresholds = build_release_holdout_cases(
            artifact, holdout_start=holdout_start,
            holdout_cutoff=holdout_cutoff, scheduled_every=scheduled_every)
        if holdout_thresholds is None:
            holdout_thresholds = generated_thresholds
    elif holdout_thresholds is None:
        raise ValueError("holdout_thresholds required with holdout_cases")
    report, provenance, timing_coverage = release_holdout_claims(
        artifact, holdout_cases, holdout_thresholds,
        holdout_start=holdout_start, holdout_cutoff=holdout_cutoff)
    gate = {
        "holdoutGateVersion": "c14-fixture-holdout-gate-v1",
        "artifactVersion": artifact["calibrationVersion"],
        "artifactSha256": artifact_sha,
        "modelVersion": str(artifact["modelVersion"]),
        "scoringVersion": str(artifact["scoringVersion"]),
        "fitCutoff": fit_cutoff,
        "holdoutStart": holdout_start,
        "holdoutCutoff": holdout_cutoff,
        "supportedBuckets": supported,
        "sparseBuckets": sparse,
        "candidateAppliedToSparse": False,
        "thresholds": list(holdout_thresholds),
        "pooledMetrics": report["pooled"],
        "candidateMetrics": report["candidate"],
        "uncertainty": report["uncertainty"],
        "provenance": provenance,
        "timingCoverage": timing_coverage,
    }
    if gate_overrides:
        gate.update(gate_overrides)
    source_evidence = {
        "sourceId": "c14-prospective-saved-revision-holdout-v1",
        "sourceKind": "prospective_saved_revision_holdout",
        "sourceManifestSha256": "b" * 64,
        "verified": True,
        "verifiedBy": RELEASE_RESOLVER_ID,
        "verifiedAt": holdout_cutoff,
        "evidenceKind": "real",
    }
    if source_overrides:
        source_evidence.update(source_overrides)
    reviewer = reviewer or {
        "id": "reviewing-codex", "role": "reviewing_codex",
        "decision": "release_approved", "approved": True,
        "reference": "c14-fixture-review-decision",
    }

    def resolver(binding, context=None):
        gate_sha = lc._digest(gate)
        source_sha = lc._digest(source_evidence)
        resolved_fit = {
            "verified": True,
            "verificationVersion": "d10a-validated-fit-ledger-1",
            "artifactVersion": artifact["calibrationVersion"],
            "artifactSha256": artifact_sha,
            "modelVersion": str(artifact["modelVersion"]),
            "scoringVersion": str(artifact["scoringVersion"]),
            "ledgerHash": (artifact.get("fitManifest") or {}).get(
                "ledgerHash"),
            "ledgerDocumentSha256": lc._digest(ledger),
            "sourceId": source_evidence.get("sourceId"),
            "sourceManifestSha256": source_evidence.get(
                "sourceManifestSha256"),
            "resolvedBy": RELEASE_RESOLVER_ID,
            "verifiedAt": source_evidence.get("verifiedAt"),
            "holdoutAuthority": False,
        }
        fit_identity = _reconstructed_fit_ledger_identity(artifact)
        if fit_identity is not None:
            resolved_fit["validatedLedgerIdentity"] = fit_identity
        return {
            "verified": True,
            "resolver": {
                "id": RELEASE_RESOLVER_ID,
                "kind": "independent_retained_source_resolver",
            },
            "verifiedAt": source_evidence.get("verifiedAt"),
            "source": {
                "verified": True,
                "sourceId": source_evidence.get("sourceId"),
                "sourceKind": source_evidence.get("sourceKind"),
                "sourceManifestSha256": source_evidence.get(
                    "sourceManifestSha256"),
                "verifiedBy": source_evidence.get("verifiedBy"),
                "verifiedAt": source_evidence.get("verifiedAt"),
                "evidenceKind": source_evidence.get(
                    "evidenceKind", "real"),
                "recordSha256": source_sha,
            },
            "fit": resolved_fit,
            "holdout": {
                "verified": True,
                "holdoutId": source_evidence.get("sourceId"),
                "sourceManifestSha256": source_evidence.get(
                    "sourceManifestSha256"),
                "holdoutStart": holdout_start,
                "holdoutCutoff": holdout_cutoff,
                "thresholds": list(holdout_thresholds),
                "cases": copy.deepcopy(holdout_cases),
            },
            "gate": {
                "verified": True,
                "gateVersion": gate.get("holdoutGateVersion"),
                "sourceId": source_evidence.get("sourceId"),
                "sourceManifestSha256": source_evidence.get(
                    "sourceManifestSha256"),
                "holdoutStart": holdout_start,
                "holdoutCutoff": holdout_cutoff,
                "documentSha256": gate_sha,
                "provenance": copy.deepcopy(gate.get("provenance") or {}),
            },
        }

    return {
        "fit_ledger": ledger,
        "holdout_gate": gate,
        "source_evidence": source_evidence,
        "reviewer": reviewer,
        "selected_at": selected_at,
        "release_cutoff": release_cutoff,
        "evidence_resolver": resolver,
    }


def release_artifact_in_db(db, artifact, cases, **kwargs):
    lc.store_artifact(db, artifact)
    params = release_evidence_for(artifact, cases, **kwargs)
    return lc.release_artifact(
        db, artifact["calibrationVersion"],
        scoring_version=str(artifact["scoringVersion"]),
        model_version=str(artifact["modelVersion"]), **params)


def make_release_record(artifact, cases, **kwargs):
    with tempdir() as tmp:
        db = connect(Path(tmp) / "c14-release.db")
        try:
            return release_artifact_in_db(db, artifact, cases, **kwargs)["record"]
        finally:
            db.close()


def evaluation_case(index, bucket, *, draw_values=(10.0, 20.0, 30.0, 40.0),
                    actual=25.0, date_text=None, week=None, timing="verified_actual",
                    issued_at="2026-12-01T12:00:00Z"):
    lead = LEADS[bucket]
    day = date_text or (date(2026, 12, 2) + timedelta(days=index % 12)).isoformat()
    return {
        "outcomeKey": f"e{index}-{bucket}",
        "player": f"p{index}", "game": f"g{index}",
        "date": day, "week": week if week is not None else 7 + (index % 6),
        "issuedAt": issued_at, "origin": issued_at,
        "tipoff": (datetime.fromisoformat(issued_at.replace("Z", "+00:00"))
                   + timedelta(hours=lead)).isoformat(),
        "leadHours": lead, "bucket": bucket,
        "timingStatus": timing,
        "actual": actual, "draws": list(draw_values),
        "forecastBasis": "assumes_playing",
    }


class LeadTimingTest(unittest.TestCase):
    def test_bucket_edges_zero_negative_and_timezone_equivalence(self):
        for hours, expected in ((0.0001, "nearTip"), (47.999, "nearTip"),
                                (48.0, "twoToFourDays"), (119.999, "twoToFourDays"),
                                (120.0, "fivePlusDays"), (168.0, "fivePlusDays")):
            self.assertEqual(lc.lead_bucket(hours), expected)
            self.assertTrue(lc.bucket_contains(expected, hours))
        self.assertEqual(lc.lead_bucket(48.0), "twoToFourDays")
        self.assertEqual(lc.lead_bucket(120.0), "fivePlusDays")
        for invalid in (0, 0.0, -1, -47.9, None, float("nan"), float("inf"),
                        True, "not-a-number"):
            self.assertIsNone(lc.lead_bucket(invalid))
        self.assertAlmostEqual(
            lc.lead_hours("2026-12-01T12:00:00Z", "2026-12-02T07:00:00-05:00"),
            24.0)
        self.assertEqual(
            lc.lead_bucket(lc.lead_hours("2026-12-01T12:00:00Z",
                                          "2026-12-02T07:00:00-05:00")),
            "nearTip")
        with self.assertRaises(ValueError):
            lc.lead_hours("2026-12-01T12:00:00", "2026-12-02T12:00:00Z")
        with self.assertRaises(ValueError):
            lc.lead_hours("2026-12-01T12:00:00Z", "2026-12-02T12:00:00")
        self.assertIsNone(lc.lead_bucket(0.0))
        self.assertIsNone(lc.bucket_definition("not-a-bucket"))
        self.assertEqual(lc.bucket_definition("nearTip")["minExclusive"], True)
        self.assertFalse(lc.bucket_definition("nearTip")["maxInclusive"])

    def _db_with_schedule(self, tmp, name="schedule.db"):
        db = connect(Path(tmp) / name)
        revision = schedule.store_schedule_revision(
            db, {"season": "2026", "games": [
                {"gameId": "g1", "week": 8, "date": "2026-12-03",
                 "tipoff": "2026-12-03T00:00:00Z", "home": "DEN", "away": "LAL"},
                {"gameId": "g2", "week": 8, "date": "2026-12-03",
                 "tipoff": "2026-12-03T06:00:00Z", "postponed": True,
                 "home": "BOS", "away": "NYK"},
            ]}, known_from="2026-11-01T00:00:00Z", season="2026")
        return db, revision

    def test_issue_timing_preserves_original_tipoff_after_schedule_change(self):
        with tempdir() as tmp:
            db, first = self._db_with_schedule(tmp)
            try:
                issued = "2026-12-01T12:00:00Z"
                before = lc.resolve_issue_timing(
                    db, "1", "g1", issued,
                    saved={"date": "2026-12-03", "week": 8,
                           "tipoff": "2026-12-03T00:00:00Z"})
                self.assertEqual(before["timingStatus"], "scheduled_fallback")
                self.assertAlmostEqual(before["leadHours"], 36.0)
                self.assertEqual(before["leadBucket"], "nearTip")
                self.assertEqual(before["tipoff"], "2026-12-03T00:00:00+00:00")
                self.assertEqual(before["scheduleRevisionId"], first["revisionId"])
                # A later schedule revision moves the game; issue-time capture
                # remains exactly as known at issue.
                schedule.store_schedule_revision(
                    db, {"season": "2026", "games": [
                        {"gameId": "g1", "week": 9, "date": "2026-12-04",
                         "tipoff": "2026-12-04T00:00:00Z", "rescheduled": True,
                         "home": "DEN", "away": "LAL"},
                        {"gameId": "g2", "week": 8, "date": "2026-12-03",
                         "tipoff": "2026-12-03T06:00:00Z", "postponed": True,
                         "home": "BOS", "away": "NYK"},
                    ]}, known_from="2026-12-02T00:00:00Z", season="2026")
                again = lc.resolve_issue_timing(
                    db, "1", "g1", issued,
                    saved={"date": "2026-12-03", "week": 8,
                           "tipoff": "2026-12-03T00:00:00Z"})
                self.assertEqual(again, before)
                paired = lc.resolve_grading_timing(
                    db, "1", "g1", issued,
                    saved={"date": "2026-12-03", "week": 8,
                           "tipoff": "2026-12-03T00:00:00Z"})
                self.assertEqual(paired["issue"]["leadBucket"], "nearTip")
                self.assertAlmostEqual(paired["issue"]["leadHours"], 36.0)
                self.assertEqual(paired["grading"]["leadBucket"], "twoToFourDays")
                self.assertAlmostEqual(paired["grading"]["leadHours"], 60.0)
                self.assertEqual(paired["grading"]["timingStatus"],
                                 "scheduled_fallback")
                self.assertTrue(paired["grading"]["scheduledFallback"])
                self.assertEqual(paired["grading"]["tipoff"],
                                 "2026-12-04T00:00:00+00:00")
                # Official verified start allows verified_actual grading later.
                schedule.store_schedule_revision(
                    db, {"season": "2026", "games": [
                        {"gameId": "g1", "week": 9, "date": "2026-12-04",
                         "tipoff": "2026-12-04T00:00:00Z",
                         "verifiedTipoff": "2026-12-04T00:35:00Z",
                         "verifiedTipoffSource": "nba_official_record",
                         "home": "DEN", "away": "LAL"},
                        {"gameId": "g2", "week": 8, "date": "2026-12-03",
                         "tipoff": "2026-12-03T06:00:00Z", "postponed": True,
                         "home": "BOS", "away": "NYK"},
                    ]}, source="nba_official_record",
                    known_from="2026-12-05T00:00:00Z", season="2026")
                verified = lc.resolve_grading_timing(
                    db, "1", "g1", issued,
                    saved={"date": "2026-12-03", "week": 8,
                           "tipoff": "2026-12-03T00:00:00Z"},
                    as_of="2026-12-05T12:00:00Z")
                self.assertEqual(verified["grading"]["timingStatus"],
                                 "verified_actual")
                self.assertTrue(verified["grading"]["timingVerified"])
                self.assertAlmostEqual(verified["grading"]["leadHours"], 60.583333)
                self.assertEqual(verified["issue"]["leadBucket"], "nearTip")
                # Postponed/unresolved and missing tipoff are reported apart.
                unresolved = lc.resolve_issue_timing(
                    db, "1", "g2", issued,
                    saved={"date": "2026-12-03", "week": 8,
                           "tipoff": "2026-12-03T06:00:00Z"})
                self.assertEqual(unresolved["timingStatus"], "unresolved")
                self.assertIsNone(unresolved["leadHours"])
                unknown = lc.resolve_issue_timing(
                    db, "1", "999", issued, saved={"date": "2026-12-03", "week": 8})
                self.assertEqual(unknown["timingStatus"], "unknown")
                self.assertIsNone(unknown["leadBucket"])
            finally:
                db.close()

    def test_task5_origin_record_seam(self):
        record = lc.build_origin_record(
            case_key="c1", issued_at="2026-12-01T12:00:00Z",
            tipoff="2026-12-02T07:00:00-05:00", history_cutoff="2026-11-30",
            schedule_version="sched-1", scoring_version="s1", model_version="m1",
            calibration_version="cal-1")
        self.assertEqual(record["caseKey"], "c1")
        self.assertEqual(record["issuedAt"], "2026-12-01T12:00:00+00:00")
        self.assertEqual(record["tipoff"], "2026-12-02T12:00:00+00:00")
        self.assertEqual(record["leadHours"], 24.0)
        self.assertEqual(record["leadBucket"], "nearTip")
        self.assertEqual(record["tipoffStatus"], "scheduled_fallback")
        self.assertEqual(record["historyCutoff"], "2026-11-30")
        self.assertEqual(record["calibrationVersion"], "cal-1")
        missing = lc.build_origin_record(
            case_key="c2", issued_at="2026-12-01T12:00:00Z", tipoff=None,
            scoring_version="s1", model_version="m1")
        self.assertEqual(missing["tipoffStatus"], "unknown")
        self.assertEqual(missing["leadBucket"], None)
        with self.assertRaises(ValueError):
            lc.build_origin_record(case_key="c3", issued_at="2026-12-01T12:00:00",
                                   tipoff="2026-12-02T12:00:00Z",
                                   scoring_version="s1", model_version="m1")


class LeadCalibrationSelectionTest(unittest.TestCase):
    def test_fit_monotone_maps_repeated_outcomes_and_bucket_support(self):
        cases = fit_cases_for(
            48, timings={"fivePlusDays": "scheduled_fallback"})
        artifact = fit_lead_artifact(
            cases, model_version="m1", scoring_version="s1",
            fit_cutoff="2026-11-30", available_at="2026-12-01T00:00:00Z",
            active=True)
        self.assertEqual(artifact["schemaVersion"], lc.SCHEMA_VERSION)
        self.assertEqual(artifact["kind"], lc.KIND)
        self.assertTrue(artifact["calibrationVersion"].startswith(
            lc.VERSION_PREFIX + ":"))
        self.assertEqual(artifact["support"]["uniqueOutcomes"], 48)
        self.assertEqual(artifact["support"]["usableRows"], 144)
        self.assertEqual(artifact["support"]["bucketRows"],
                         {key: 48 for key in lc.BUCKET_BY_KEY})
        self.assertEqual(artifact["hyperparameters"]["pooledPrior"],
                         lc.DEFAULT_PRIOR)
        grids = np.asarray(artifact["grid"])
        self.assertTrue(np.allclose(grids, GRID))
        for entry in artifact["buckets"].values():
            for key in ("cdf", "candidateCdf"):
                values = np.asarray(entry[key], dtype=float)
                self.assertTrue(np.all(np.diff(values) >= -1e-12))
                self.assertAlmostEqual(values[0], 0.0)
                self.assertAlmostEqual(values[-1], 1.0)
        near = artifact["buckets"]["nearTip"]
        two = artifact["buckets"]["twoToFourDays"]
        far = artifact["buckets"]["fivePlusDays"]
        self.assertTrue(near["supported"] and two["supported"])
        self.assertTrue(near["fitSupported"] and near["verifiedTimingSupported"])
        self.assertEqual(near["source"], "lead_specific")
        self.assertEqual(far["fitSupported"], True)
        self.assertEqual(far["verifiedTimingSupported"], False)
        self.assertEqual(far["supported"], False)
        self.assertEqual(far["source"], "pooled_fallback")
        self.assertEqual(far["fallbackReason"], lc.FALLBACK_UNVERIFIED_TIMING)
        self.assertIsNotNone(far["candidateCdf"])
        self.assertEqual(far["cdf"], artifact["pooledCdf"])
        # Supported buckets publish their shrunk map; pooled selection prefers
        # the latest-issued (near-tip) row, so the near-tip shrunk map equals
        # the pooled map here. The unverified far bucket keeps a distinct
        # pooled fallback CDF while retaining its diagnostic candidate CDF.
        self.assertEqual(near["candidateCdf"], near["cdf"])
        self.assertEqual(two["candidateCdf"], two["cdf"])
        self.assertNotEqual(far["candidateCdf"], far["cdf"])
        self.assertEqual(near["sampleSizes"]["fitOutcomes"], 48)
        self.assertEqual(near["sampleSizes"]["verifiedTimingCases"], 48)
        # Pooled map uses one selected row per repeated outcome, while each
        # bucket legitimately keeps the same outcome at its own horizon.
        self.assertEqual(artifact["sampleSizes"]["uniqueFitOutcomes"], 48)
        self.assertEqual(near["sampleSizes"]["fitRows"], 48)
        # Deterministic version/maps: a second identical fit is reproducible.
        repeat = fit_lead_artifact(
            cases, model_version="m1", scoring_version="s1",
            fit_cutoff="2026-11-30", available_at="2026-12-01T00:00:00Z",
            active=True)
        self.assertEqual(repeat["calibrationVersion"],
                         artifact["calibrationVersion"])
        self.assertEqual(repeat["buckets"]["nearTip"]["cdf"],
                         near["cdf"])
        self.assertTrue(lc.validate_artifact(artifact, model_version="m1",
                                             scoring_version="s1",
                                             origin="2026-12-02T00:00:00Z",
                                             target_date="2026-12-03")["valid"])

    def test_sparse_and_empty_buckets_fall_back_explicitly(self):
        buckets = ("nearTip", "twoToFourDays")
        cases = fit_cases_for(48, buckets=buckets)
        cases.extend(fit_case(i, "fivePlusDays", outcome_key=f"thin{i}")
                     for i in range(5))
        artifact = fit_valid_artifact(cases=cases, active=True)
        sparse = artifact["buckets"]["fivePlusDays"]
        self.assertFalse(sparse["fitSupported"])
        self.assertFalse(sparse["supported"])
        self.assertIsNone(sparse["candidateCdf"])
        self.assertEqual(sparse["fallbackReason"], lc.FALLBACK_SPARSE_BUCKET)
        self.assertEqual(sparse["cdf"], artifact["pooledCdf"])
        selected = lc.select_diagnostic_calibration(
            artifact, lead_hours_value=168.0, pooled_cdf=artifact["pooledCdf"],
            model_version="m1", scoring_version=STRUCTURAL_SCORING,
            issued_at="2026-12-02T00:00:00Z", target_date="2026-12-03")
        self.assertEqual(selected["cdf"], artifact["pooledCdf"])
        metadata = selected["metadata"]
        self.assertTrue(metadata["diagnosticOnly"])
        self.assertEqual(metadata["fallbackStatus"], "diagnostic_pooled_fallback")
        self.assertEqual(metadata["fallbackReason"], lc.FALLBACK_SPARSE_BUCKET)
        self.assertFalse(metadata["candidateApplied"])
        self.assertIsNone(metadata["calibrationVersion"])
        self.assertEqual(metadata["candidateVersion"],
                         artifact["calibrationVersion"])
        self.assertNotIn("cdf", metadata)
        self.assertEqual(metadata["sampleSizes"], sparse["sampleSizes"])
        # Completely empty far bucket behaves the same.
        empty_artifact = fit_valid_artifact(buckets=buckets, active=True)
        empty_far = empty_artifact["buckets"]["fivePlusDays"]
        self.assertEqual(empty_far["sampleSizes"]["fitOutcomes"], 0)
        self.assertEqual(empty_far["fallbackReason"], lc.FALLBACK_SPARSE_BUCKET)
        self.assertIsNone(empty_far["candidateCdf"])
        # Thresholds below the predeclared minimum are rejected.
        for kwargs in ({"min_bucket_evidence": 39},
                       {"min_bucket_blocks": 3},
                       {"min_verified_cases": 29}):
            with self.assertRaises(ValueError):
                fit_lead_artifact(
                    cases, model_version="m1", scoring_version="s1",
                    fit_cutoff="2026-11-30",
                    available_at="2026-12-01T00:00:00Z", **kwargs)
        with self.assertRaises(ValueError):
            tune_lead_calibration(
                cases, cases, model_version="m1", scoring_version="s1",
                fit_cutoff="2026-11-30",
                available_at="2026-12-01T00:00:00Z",
                min_verified_cases=29,
                prior_grid=(100,), shrinkage_grid=(.5,),
                bandwidth_grid=(None,))

    def test_selection_only_applies_supported_bucket_and_reports_fallback(self):
        cases = fit_cases_for(
            48, timings={"fivePlusDays": "scheduled_fallback"})
        artifact = fit_valid_artifact(cases=cases, active=True)
        origin = "2026-12-02T00:00:00Z"
        target = "2026-12-03"
        # Explicit diagnostic/research path retains the old research-map
        # inspection behavior while marking output non-production.
        near = lc.select_diagnostic_calibration(
            artifact, lead_hours_value=24.0,
            pooled_cdf=artifact["pooledCdf"], model_version="m1",
            scoring_version=STRUCTURAL_SCORING, issued_at=origin, target_date=target)
        self.assertEqual(near["cdf"], artifact["buckets"]["nearTip"]["cdf"])
        metadata = near["metadata"]
        self.assertTrue(metadata["diagnosticOnly"])
        self.assertEqual(metadata["fallbackStatus"], "diagnostic_only")
        self.assertIsNone(metadata["fallbackReason"])
        self.assertTrue(metadata["candidateApplied"])
        self.assertFalse(metadata["candidateActive"])
        self.assertEqual(metadata["calibrationVersion"],
                         artifact["calibrationVersion"])
        self.assertEqual(metadata["candidateVersion"],
                         artifact["calibrationVersion"])
        self.assertEqual(metadata["leadBucket"], "nearTip")
        self.assertEqual(metadata["leadHours"], 24.0)
        self.assertFalse(metadata["fallback"])
        self.assertNotIn("cdf", metadata)
        self.assertEqual(metadata["sampleSizes"],
                         artifact["buckets"]["nearTip"]["sampleSizes"])
        # Ordinary production selection never applies active=True research
        # artifacts without an explicit reviewer release record.
        production = lc.select_calibration(
            artifact, lead_hours_value=24.0,
            pooled_cdf=artifact["pooledCdf"], model_version="m1",
            scoring_version=STRUCTURAL_SCORING, issued_at=origin, target_date=target)
        self.assertFalse(production["metadata"]["candidateApplied"])
        self.assertFalse(production["metadata"]["candidateActive"])
        self.assertEqual(production["cdf"], artifact["pooledCdf"])
        self.assertEqual(production["metadata"]["fallbackStatus"],
                         "pooled_fallback")
        self.assertEqual(production["metadata"]["fallbackReason"],
                         lc.FALLBACK_RELEASE_REQUIRED)
        # Fit-supported but unverified bucket never applies in production.
        far = lc.select_diagnostic_calibration(
            artifact, lead_hours_value=168.0,
            pooled_cdf=artifact["pooledCdf"], model_version="m1",
            scoring_version=STRUCTURAL_SCORING, issued_at=origin, target_date=target)
        self.assertEqual(far["cdf"], artifact["pooledCdf"])
        self.assertEqual(far["metadata"]["fallbackStatus"],
                         "diagnostic_pooled_fallback")
        self.assertEqual(far["metadata"]["fallbackReason"],
                         lc.FALLBACK_UNVERIFIED_TIMING)
        self.assertFalse(far["metadata"]["candidateApplied"])
        self.assertIsNone(far["metadata"]["calibrationVersion"])
        # Explicit diagnostic-only research seam can inspect the candidate map,
        # but marks it non-production and candidateActive=False.
        research = lc.select_diagnostic_calibration(
            artifact, lead_hours_value=168.0,
            pooled_cdf=artifact["pooledCdf"], model_version="m1",
            scoring_version=STRUCTURAL_SCORING, issued_at=origin, target_date=target,
            allow_unverified_timing=True)
        self.assertEqual(research["cdf"],
                         artifact["buckets"]["fivePlusDays"]["candidateCdf"])
        self.assertEqual(research["metadata"]["fallbackStatus"],
                         "diagnostic_only")
        self.assertTrue(research["metadata"]["diagnosticOnly"])
        self.assertTrue(research["metadata"]["candidateApplied"])
        self.assertFalse(research["metadata"]["candidateActive"])
        self.assertEqual(research["metadata"]["calibrationVersion"],
                         artifact["calibrationVersion"])
        # Inactive/missing/missing-pooled/unknown/invalid timing cases are
        # explicitly reported on the diagnostic path.
        inactive = lc.select_diagnostic_calibration(
            artifact, lead_hours_value=24.0, pooled_cdf=artifact["pooledCdf"],
            model_version="m1", scoring_version=STRUCTURAL_SCORING, issued_at=origin,
            target_date=target, active=False)
        self.assertEqual(inactive["cdf"], artifact["pooledCdf"])
        self.assertEqual(inactive["metadata"]["fallbackStatus"],
                         "diagnostic_pooled_baseline")
        self.assertEqual(inactive["metadata"]["fallbackReason"],
                         lc.FALLBACK_CANDIDATE_INACTIVE)
        missing = lc.select_diagnostic_calibration(
            None, lead_hours_value=24.0, pooled_cdf=artifact["pooledCdf"])
        self.assertEqual(missing["metadata"]["fallbackReason"],
                         lc.FALLBACK_NO_ARTIFACT)
        no_pooled = lc.select_diagnostic_calibration(
            None, lead_hours_value=24.0)
        self.assertEqual(no_pooled["metadata"]["fallbackReason"],
                         lc.FALLBACK_NO_POOLED_MAP)
        unknown = lc.select_diagnostic_calibration(
            artifact, lead_hours_value=24.0, pooled_cdf=artifact["pooledCdf"],
            timing={"timingStatus": "unresolved"})
        self.assertEqual(unknown["metadata"]["fallbackReason"],
                         lc.FALLBACK_MISSING_TIPOFF)
        self.assertFalse(unknown["metadata"]["candidateApplied"])
        zero = lc.select_diagnostic_calibration(
            artifact, issued_at=origin, tipoff=origin,
            pooled_cdf=artifact["pooledCdf"])
        self.assertEqual(zero["metadata"]["fallbackReason"],
                         lc.FALLBACK_INVALID_LEAD)
        self.assertIsNone(zero["metadata"]["leadBucket"])
        negative = lc.select_diagnostic_calibration(
            artifact, lead_hours_value=-4.0, pooled_cdf=artifact["pooledCdf"])
        self.assertEqual(negative["metadata"]["fallbackReason"],
                         lc.FALLBACK_INVALID_LEAD)
        missing_tipoff = lc.select_diagnostic_calibration(
            artifact, issued_at=origin, pooled_cdf=artifact["pooledCdf"])
        self.assertEqual(missing_tipoff["metadata"]["fallbackReason"],
                         lc.FALLBACK_MISSING_TIPOFF)
        bad_time = lc.select_diagnostic_calibration(
            artifact, issued_at="not-a-time", tipoff=origin,
            pooled_cdf=artifact["pooledCdf"])
        self.assertEqual(bad_time["metadata"]["fallbackReason"],
                         lc.FALLBACK_INVALID_TIMESTAMP)
        # Active override without origin cannot bypass cutoff validation.
        no_origin = lc.select_diagnostic_calibration(
            artifact, lead_hours_value=24.0, pooled_cdf=artifact["pooledCdf"],
            model_version="m1", scoring_version=STRUCTURAL_SCORING, active=True)
        self.assertFalse(no_origin["metadata"]["candidateApplied"])
        self.assertEqual(no_origin["metadata"]["fallbackReason"],
                         lc.FALLBACK_ARTIFACT_CUTOFF)

    def test_artifact_key_cutoff_scoring_model_and_map_validation(self):
        artifact = fit_valid_artifact(active=True)
        self.assertTrue(lc.validate_artifact(artifact)["valid"])
        self.assertEqual(
            lc.validate_artifact(artifact, model_version="other-model")["reason"],
            lc.FALLBACK_ARTIFACT_MODEL)
        self.assertEqual(
            lc.validate_artifact(artifact, scoring_version="other-scoring")["reason"],
            lc.FALLBACK_ARTIFACT_SCORING)
        tampered = copy.deepcopy(artifact)
        tampered["modelVersion"] = "other-model"
        self.assertEqual(lc.validate_artifact(tampered)["reason"],
                         lc.FALLBACK_ARTIFACT_KEY)
        tampered = copy.deepcopy(artifact)
        tampered["pooledCdf"][5] += 0.01
        self.assertEqual(lc.validate_artifact(tampered)["reason"],
                         lc.FALLBACK_ARTIFACT_KEY)
        selected = lc.select_calibration(
            tampered, lead_hours_value=24.0, pooled_cdf=artifact["pooledCdf"],
            model_version="m1", scoring_version=STRUCTURAL_SCORING,
            issued_at="2026-12-02T00:00:00Z", target_date="2026-12-03")
        self.assertFalse(selected["metadata"]["candidateApplied"])
        self.assertEqual(selected["metadata"]["rejectionReason"],
                         lc.FALLBACK_ARTIFACT_KEY)
        self.assertEqual(selected["metadata"]["fallbackStatus"], "pooled_fallback")
        self.assertEqual(selected["metadata"]["selectionSource"], "pooled_fallback")
        self.assertEqual(selected["cdf"], artifact["pooledCdf"])
        # Structural validation runs even when the version digest is stale.
        tampered = copy.deepcopy(artifact)
        tampered["buckets"]["nearTip"]["cdf"][4] = -0.1
        self.assertEqual(lc.validate_artifact(tampered)["reason"],
                         lc.FALLBACK_ARTIFACT_INVALID)
        tampered = copy.deepcopy(artifact)
        tampered["buckets"]["nearTip"]["cdf"][-1] = 0.9
        self.assertEqual(lc.validate_artifact(tampered)["reason"],
                         lc.FALLBACK_ARTIFACT_INVALID)
        tampered = copy.deepcopy(artifact)
        tampered["buckets"]["nearTip"]["candidateCdf"][3] = 0.9
        tampered["buckets"]["nearTip"]["candidateCdf"][4] = 0.1
        self.assertEqual(lc.validate_artifact(tampered)["reason"],
                         lc.FALLBACK_ARTIFACT_INVALID)
        tampered = copy.deepcopy(artifact)
        tampered["buckets"]["nearTip"]["candidateCdf"] = None
        self.assertEqual(lc.validate_artifact(tampered)["reason"],
                         lc.FALLBACK_ARTIFACT_INVALID)
        tampered = copy.deepcopy(artifact)
        tampered["grid"] = [0.0, 0.5, 1.0]
        self.assertEqual(lc.validate_artifact(tampered)["reason"],
                         lc.FALLBACK_ARTIFACT_INVALID)
        tampered = copy.deepcopy(artifact)
        tampered["buckets"]["nearTip"]["cdf"] = "bad"
        self.assertEqual(lc.validate_artifact(tampered)["reason"],
                         lc.FALLBACK_ARTIFACT_INVALID)
        # Fresh artifacts carry valid versions for cutoff/availability tests.
        future = fit_valid_artifact(
            active=True, available_at="2026-12-05T00:00:00Z")
        origin = "2026-12-02T00:00:00Z"
        validation = lc.validate_artifact(
            future, model_version="m1", scoring_version=STRUCTURAL_SCORING, origin=origin,
            target_date="2026-12-03")
        self.assertEqual(validation["reason"], lc.FALLBACK_ARTIFACT_FUTURE)
        selected = lc.select_calibration(
            future, lead_hours_value=24.0, pooled_cdf=artifact["pooledCdf"],
            model_version="m1", scoring_version=STRUCTURAL_SCORING, issued_at=origin,
            target_date="2026-12-03")
        self.assertFalse(selected["metadata"]["candidateApplied"])
        self.assertEqual(selected["metadata"]["fallbackReason"],
                         lc.FALLBACK_ARTIFACT_FUTURE)
        # Fit cutoff equal to/after the origin date is rejected.
        cutoff = lc.validate_artifact(
            artifact, model_version="m1", scoring_version=STRUCTURAL_SCORING,
            origin="2026-11-30T12:00:00Z", target_date="2026-12-03")
        self.assertEqual(cutoff["reason"], lc.FALLBACK_ARTIFACT_CUTOFF)
        target_cutoff = lc.validate_artifact(
            artifact, model_version="m1", scoring_version=STRUCTURAL_SCORING,
            origin=origin, target_date="2026-11-30")
        self.assertEqual(target_cutoff["reason"], lc.FALLBACK_ARTIFACT_CUTOFF)
        # Malformed/future outcome facts are excluded from fitting rather than
        # leaking corrected later results into maps.
        cases = fit_cases_for(48)
        cases.append(fit_case(99, "nearTip", outcome_key="late-date",
                              date="2026-12-05", pit_value=0.5))
        late_known = fit_case(98, "nearTip", outcome_key="late-known",
                              outcomeKnownAt="2026-12-02T00:00:00Z",
                              pit_value=0.5)
        cases.append(late_known)
        cases.append(fit_case(97, "nearTip", outcome_key="missing-date",
                              date=None, pit_value=0.5))
        bad_time = fit_case(92, "nearTip", outcome_key="naive-issue",
                            pit_value=0.5)
        bad_time["issuedAt"] = "2026-11-01T00:00:00"
        cases.append(bad_time)
        cases.append(fit_case(96, "nearTip", outcome_key="status-zero",
                              forecastBasis="official_status_zero",
                              pit_value=0.5))
        cases.append(fit_case(95, "nearTip", outcome_key="unavailable",
                              forecastBasis="unavailable", pit_value=0.5))
        cases.append(fit_case(94, "nearTip", outcome_key="expired",
                              drawsExpired=True, pit_value=0.5))
        cases.append(fit_case(93, "nearTip", outcome_key="zero-lead",
                              leadHours=0.0, issued_at=None, tipoff=None,
                              pit_value=0.5))
        filtered = fit_valid_artifact(cases=cases, active=True)
        excluded = filtered["support"]["excluded"]
        self.assertEqual(excluded["afterFitCutoff"], 1)
        self.assertEqual(excluded["knownAfterAvailability"], 1)
        self.assertEqual(excluded["missingOutcomeDate"], 1)
        self.assertEqual(excluded["invalidTimestamp"], 1)
        self.assertEqual(excluded["officialStatusZero"], 1)
        self.assertEqual(excluded["unavailableForecast"], 1)
        self.assertEqual(excluded["expiredOrEmptyDraws"], 1)
        self.assertEqual(excluded["invalidLead"], 1)
        self.assertEqual(filtered["support"]["uniqueOutcomes"], 48)

    def test_bucket_tie_break_is_lexicographically_smallest_forecast_id(self):
        cases = fit_cases_for(48)
        first = fit_case(0, "nearTip", forecast_id="a-first", pit_value=0.01)
        duplicate = fit_case(0, "nearTip", forecast_id="z-later", pit_value=0.99)
        cases = [case for case in cases
                 if not (case["outcomeKey"] == "o0"
                         and case["bucket"] == "nearTip")]
        cases.extend([duplicate, first])
        artifact = fit_valid_artifact(cases=cases, active=False)
        near = artifact["buckets"]["nearTip"]
        self.assertEqual(near["sampleSizes"]["fitOutcomes"], 48)
        self.assertIn(0.01, near["fitPits"])
        self.assertNotIn(0.99, near["fitPits"])

    def test_shrinkage_monotonicity_kernel_ess_and_bad_inputs(self):
        grid = GRID
        mapped = lc.weighted_fit_map(
            [0.9, 0.1, 0.5, 0.5, 0.2], prior=20)
        self.assertTrue(np.all(np.diff(mapped) >= -1e-12))
        self.assertEqual(mapped[0], 0.0)
        self.assertEqual(mapped[-1], 1.0)
        weighted = lc.weighted_fit_map(
            [0.1, 0.9, 0.5], weights=[1.0, 2.0, 1.0], prior=0)
        self.assertTrue(np.all(np.diff(weighted) >= -1e-12))
        with self.assertRaises(ValueError):
            lc.weighted_fit_map([0.1], prior=-1)
        with self.assertRaises(ValueError):
            lc.weighted_fit_map([0.1, 0.2], weights=[1.0, -1.0])
        with self.assertRaises(ValueError):
            lc.weighted_fit_map([0.1, 0.2], weights=[1.0])
        pooled = lc.weighted_fit_map(np.linspace(.1, .9, 30), prior=100)
        bucket = lc.weighted_fit_map(np.linspace(.4, .95, 30), prior=50)
        self.assertEqual(lc.shrink_maps(pooled, bucket, 0.0), pooled)
        self.assertEqual(lc.shrink_maps(pooled, bucket, 1.0), bucket)
        half = lc.shrink_maps(pooled, bucket, 0.5)
        self.assertTrue(np.allclose(
            half, np.maximum.accumulate((np.asarray(pooled) + bucket) / 2)))
        with self.assertRaises(ValueError):
            lc.shrink_maps(pooled, bucket, 1.5)
        with self.assertRaises(ValueError):
            lc.shrink_maps(pooled, bucket[:-1], 0.5)

        # Continuous kernel with dense fit leads near the target applies.
        dense_cases = []
        for i in range(48):
            case = fit_case(i, "fivePlusDays", outcome_key=f"dense{i}")
            lead = 500.0 + i * 0.001
            tip = datetime.fromisoformat(case["tipoff"])
            case["leadHours"] = lead
            case["issuedAt"] = (tip - timedelta(hours=lead)).isoformat()
            dense_cases.append(case)
        dense_artifact = fit_valid_artifact(
            cases=dense_cases, active=True, continuous_bandwidth=0.25)
        dense = lc.select_diagnostic_calibration(
            dense_artifact, lead_hours_value=500.0,
            pooled_cdf=dense_artifact["pooledCdf"], model_version="m1",
            scoring_version=STRUCTURAL_SCORING, issued_at="2026-12-02T00:00:00Z",
            target_date="2026-12-03")
        self.assertEqual(dense["metadata"]["fallbackStatus"],
                         "diagnostic_only")
        self.assertEqual(dense["metadata"]["selectionSource"],
                         "diagnostic_continuous_lead_specific")
        self.assertTrue(dense["metadata"]["diagnosticOnly"])
        self.assertGreaterEqual(
            dense["metadata"]["continuousEffectiveSampleSize"],
            lc.MIN_CONTINUOUS_ESS)
        # A far-away lead starves the kernel of ESS and uses the bucket-shrunk
        # map with an explicit fallback status/reason.
        far_cases = []
        for i in range(48):
            case = fit_case(i, "fivePlusDays", outcome_key=f"far{i}")
            lead = (120.0 + i * 0.001) if i < 3 else (800.0 + i * 0.001)
            tip = datetime.fromisoformat(case["tipoff"])
            case["leadHours"] = lead
            case["issuedAt"] = (tip - timedelta(hours=lead)).isoformat()
            far_cases.append(case)
        far_artifact = fit_valid_artifact(
            cases=far_cases, active=True, continuous_bandwidth=0.25)
        sparse_kernel = lc.select_diagnostic_calibration(
            far_artifact, lead_hours_value=120.0,
            pooled_cdf=far_artifact["pooledCdf"], model_version="m1",
            scoring_version=STRUCTURAL_SCORING, issued_at="2026-12-02T00:00:00Z",
            target_date="2026-12-03")
        self.assertEqual(sparse_kernel["metadata"]["fallbackReason"],
                         lc.FALLBACK_CONTINUOUS_SPARSE)
        self.assertEqual(sparse_kernel["metadata"]["fallbackStatus"],
                         "diagnostic_bucket_fallback")
        self.assertTrue(sparse_kernel["metadata"]["candidateApplied"])
        self.assertEqual(sparse_kernel["cdf"],
                         far_artifact["buckets"]["fivePlusDays"]["cdf"])
        self.assertLess(
            sparse_kernel["metadata"]["continuousEffectiveSampleSize"],
            lc.MIN_CONTINUOUS_ESS)

    def test_whole_line_reweighting_preserves_minutes_and_box_score_pairing(self):
        def base_line(ident, minute, points, assists, rebounds, fgm, fga):
            return {"id": ident, "min": minute, "pts": points, "ast": assists,
                    "oreb": max(0, rebounds // 3), "dreb": rebounds - max(0, rebounds // 3),
                    "fgm": fgm, "fga": fga, "fg3m": 0, "fg3a": 0,
                    "ftm": max(0, points - 2 * fgm), "fta": max(0, points - 2 * fgm),
                    "stl": 0, "blk": 0, "tov": 1}
        lines = [
            base_line("low", 24.0, 8, 2, 3, 4, 9),
            base_line("mid1", 30.0, 18, 4, 5, 8, 16),
            base_line("mid2", 31.0, 18, 5, 6, 7, 15),
            base_line("high", 38.0, 32, 8, 10, 12, 22),
        ]
        weights = {"pts": 1.0, "ast": 2.0, "reb": 1.0}
        cdf = lc.weighted_fit_map([0.1, 0.2, 0.4, 0.8] * 5, prior=0)
        selected, indices = lc.reweight_lines(lines, weights, cdf)
        raw = [float(score(line, weights)) for line in lines]
        expected = np.asarray(weighted_draws(raw, cdf), dtype=int)
        self.assertEqual(indices.tolist(), expected.tolist())
        self.assertEqual(selected, [lines[int(i)] for i in expected])
        for line in selected:
            original = next(item for item in lines if item["id"] == line["id"])
            self.assertEqual(line, original)
            self.assertIn(line["min"], {24.0, 30.0, 31.0, 38.0})
            self.assertEqual(line["pts"], original["pts"])
            self.assertEqual(line["ast"], original["ast"])
        seeded, seeded_indices = lc.reweight_lines(lines, weights, cdf, seed=17)
        again, again_indices = lc.reweight_lines(lines, weights, cdf, seed=17)
        self.assertEqual(seeded, again)
        self.assertEqual(seeded_indices.tolist(), again_indices.tolist())
        self.assertEqual(sorted(seeded_indices.tolist()),
                         sorted(indices.tolist()))
        # Equal-score ties still select whole original rows, never mixtures.
        tied = [
            base_line("a", 20.0, 10, 1, 2, 4, 9),
            base_line("b", 25.0, 10, 2, 4, 5, 10),
            base_line("c", 35.0, 20, 4, 8, 8, 15),
        ]
        tie_selected, _ = lc.reweight_lines(
            tied, {"pts": 1.0}, lc.weighted_fit_map([0.5] * 10, prior=0))
        for line in tie_selected:
            self.assertIn(line, tied)
        # Randomized tie PIT stays inside the tie interval and is deterministic.
        draws = np.asarray([10.0, 20.0, 20.0, 30.0])
        low = pit(draws, 20.0, 0.0)
        mid = pit(draws, 20.0, 0.5)
        high = pit(draws, 20.0, 0.999999)
        self.assertAlmostEqual(low, 1 / 5)
        self.assertGreater(mid, low)
        self.assertLessEqual(high, 4 / 5)
        self.assertEqual(mid, pit(draws, 20.0, 0.5))

    def test_strict_threshold_probabilities_and_tie_brier(self):
        draws = [22.0, 22.0, 25.0, 30.0]
        strict = lc.threshold_probabilities(draws, [22.0, 25.0], strict=True)
        self.assertEqual([row["probability"] for row in strict], [0.5, 0.25])
        self.assertEqual({row["rule"] for row in strict}, {"strict_greater"})
        inclusive = lc.threshold_probabilities(draws, [22.0, 25.0], strict=False)
        self.assertEqual([row["probability"] for row in inclusive], [1.0, 0.5])
        self.assertEqual({row["rule"] for row in inclusive},
                         {"inclusive_at_least"})
        payload = lc.threshold_probabilities_payload(
            draws, [22.0], calibration_metadata={
                "calibrationVersion": "v1", "pooledCalibrationVersion": "p1",
                "leadBucket": "nearTip", "sampleSizes": {"fitOutcomes": 40},
                "fallbackStatus": "applied", "fallbackReason": None,
                "leadHours": 24.0, "scoringVersion": "s1",
                "modelVersion": "m1"})
        self.assertEqual(payload["probabilities"][0]["probability"], 0.5)
        self.assertEqual(payload["calibrationVersion"], "v1")
        self.assertEqual(payload["pooledCalibrationVersion"], "p1")
        self.assertEqual(payload["leadBucket"], "nearTip")
        self.assertEqual(payload["fallbackStatus"], "applied")
        self.assertEqual(payload["sampleSizes"], {"fitOutcomes": 40})
        self.assertEqual(payload["leadHours"], 24.0)
        # A tie at the threshold does not count as beating it.
        tie_metrics = lc.case_metrics([20.0, 22.0, 22.0, 24.0], 22.0,
                                      thresholds=[22.0])
        self.assertAlmostEqual(tie_metrics["beatBrier"], 0.0625)
        miss_metrics = lc.case_metrics([20.0, 22.0, 22.0, 24.0], 25.0,
                                       thresholds=[22.0])
        # Strict probability 0.25 vs actual True -> (0.25 - 1)^2 = 0.5625.
        self.assertAlmostEqual(miss_metrics["beatBrier"], 0.5625)


class LeadMetricsGateTest(unittest.TestCase):
    def test_compare_arms_and_paired_block_bootstrap(self):
        cases = [evaluation_case(i, bucket, actual=12.0 + (i % 7) * 4,
                                 week=7 + (i % 6))
                 for i in range(18)
                 for bucket in ("nearTip", "twoToFourDays")]
        artifact = fit_valid_artifact(active=True)
        pooled_cdf = artifact["pooledCdf"]
        comparison = compare_arms(
            cases, pooled_cdf, artifact, thresholds=[20.0, 25.0],
            scoring_version="s1", model_version="m1", resamples=200)
        self.assertEqual(comparison["caseCounts"]["overall"], 36)
        self.assertEqual(comparison["caseCounts"]["byBucket"]["nearTip"], 18)
        self.assertEqual(comparison["caseCounts"]["byBucket"]["fivePlusDays"], 0)
        self.assertEqual(comparison["caseCounts"]["byTimingStatus"]
                         ["verified_actual"], 36)
        self.assertEqual(comparison["pooled"]["overall"]["n"], 36)
        uncertainty = comparison["pairedDifference"]
        self.assertEqual(uncertainty["method"], "paired_week_block_bootstrap")
        self.assertEqual(uncertainty["blockCount"], 6)
        self.assertEqual(uncertainty["resamples"], 200)
        self.assertTrue(uncertainty["adequateBlocks"])
        for key in lc.METRIC_KEYS:
            self.assertIn(key, uncertainty["metrics"])
            entry = uncertainty["metrics"][key]
            self.assertIn("candidateMinusPooled", entry)
            if entry["candidateMinusPooled"] is not None:
                self.assertIsNotNone(entry["ci95"])
        # Deterministic seed and pairing.
        pooled_rows = evaluate_arm(cases, pooled_cdf, thresholds=[20.0])
        candidate_rows = evaluate_arm(
            cases, artifact["buckets"]["nearTip"]["cdf"], thresholds=[20.0])
        first = lc.paired_block_bootstrap(
            pooled_rows["cases"], candidate_rows["cases"],
            scoring_version="s1", model_version="m1", resamples=100)
        second = lc.paired_block_bootstrap(
            pooled_rows["cases"], candidate_rows["cases"],
            scoring_version="s1", model_version="m1", resamples=100)
        self.assertEqual(first, second)
        mismatched = copy.deepcopy(candidate_rows["cases"])
        mismatched[0]["outcomeKey"] = "different"
        with self.assertRaises(ValueError):
            lc.paired_block_bootstrap(
                pooled_rows["cases"], mismatched, scoring_version="s1",
                model_version="m1", resamples=10)
        with self.assertRaises(ValueError):
            lc.paired_block_bootstrap(
                pooled_rows["cases"][:-1], candidate_rows["cases"],
                scoring_version="s1", model_version="m1", resamples=10)
        # Date blocks are used when week is absent and all horizons stay paired.
        dated = [dict(case, week=None) for case in cases]
        dated_comparison = compare_arms(
            dated, pooled_cdf, artifact, thresholds=[25.0],
            scoring_version="s1", model_version="m1", resamples=50)
        self.assertEqual(dated_comparison["pairedDifference"]["method"],
                         "paired_date_block_bootstrap")
        self.assertEqual(dated_comparison["pairedDifference"]["blockKey"], "date")

    def test_tuning_searches_development_grid_deterministically(self):
        self.assertEqual(lc.PRIOR_GRID, (50, 100, 200))
        self.assertEqual(lc.SHRINKAGE_GRID, (0.25, 0.50, 0.75, 1.0))
        self.assertEqual(lc.CONTINUOUS_BANDWIDTH_GRID, (0.25, 0.50, 1.0))
        self.assertEqual(lc.BOOTSTRAP_RESAMPLES, 1000)
        self.assertEqual(lc.MIN_BUCKET_EVIDENCE, 40)
        self.assertEqual(lc.MIN_BUCKET_BLOCKS, 4)
        self.assertEqual(lc.MIN_BUCKET_VERIFIED_CASES, 30)
        cases = fit_cases_for(48)
        tune_cases = [
            evaluation_case(i, bucket, actual=16.0 + (i % 5) * 3,
                            week=7 + (i % 5))
            for i in range(24)
            for bucket in ("nearTip", "twoToFourDays", "fivePlusDays")
        ]
        result = tune_lead_calibration(
            cases, tune_cases, model_version="m1", scoring_version="s1",
            fit_cutoff="2026-11-30", available_at="2026-12-01T00:00:00Z",
            thresholds=[20.0, 25.0], prior_grid=(50, 100),
            shrinkage_grid=(0.5, 1.0), bandwidth_grid=(None, 0.5))
        self.assertEqual(len(result["candidates"]), 8)
        self.assertIn(result["selected"]["mode"], {"pooled", "lead_specific"})
        self.assertIn(result["selected"]["reason"],
                      {"LOWEST_DEVELOPMENT_CRPS",
                       "NO_IMPROVEMENT_OVER_POOLED_WITHIN_0.1_PERCENT",
                       "INSUFFICIENT_TUNING_EVIDENCE"})
        self.assertEqual(result["selected"]["pooledTuneCrps"],
                         result["pooled"]["tuneCrps"])
        for candidate in result["candidates"]:
            self.assertIn("prior", candidate["hyperparameters"])
            self.assertIn("shrinkage", candidate["hyperparameters"])
            self.assertIn("continuousBandwidth", candidate["hyperparameters"])
        repeat = tune_lead_calibration(
            cases, tune_cases, model_version="m1", scoring_version="s1",
            fit_cutoff="2026-11-30", available_at="2026-12-01T00:00:00Z",
            thresholds=[20.0, 25.0], prior_grid=(50, 100),
            shrinkage_grid=(0.5, 1.0), bandwidth_grid=(None, 0.5))
        self.assertEqual(repeat["selected"]["mode"],
                         result["selected"]["mode"])
        self.assertEqual(repeat["selected"]["hyperparameters"],
                         result["selected"]["hyperparameters"])
        self.assertEqual(repeat["selected"]["tuneCrps"],
                         result["selected"]["tuneCrps"])

    def test_release_gate_passes_only_full_evidence_and_never_wider_intervals_alone(self):
        pooled = {
            "crps": 1.0, "medianAbsError": 1.0, "beatBrier": 0.10,
            "interval50Coverage": 0.50, "interval50Width": 10.0,
            "interval80Coverage": 0.80, "interval80Width": 20.0,
        }
        candidate = {
            "crps": 0.90, "medianAbsError": 0.95, "beatBrier": 0.08,
            "interval50Coverage": 0.50, "interval50Width": 10.0,
            "interval80Coverage": 0.80, "interval80Width": 20.0,
        }
        pooled_metrics = {"overall": dict(pooled),
                          "buckets": {"nearTip": dict(pooled)}}
        candidate_metrics = {"overall": dict(candidate),
                             "buckets": {"nearTip": dict(candidate)}}
        uncertainty = {
            "metrics": {
                "crps": {"candidateMinusPooled": -0.1,
                         "ci95": [-0.20, -0.05]},
                "beatBrier": {"candidateMinusPooled": -0.02,
                              "ci95": [-0.03, -0.01]},
            },
            "buckets": {
                "nearTip": {
                    "crps": {"candidateMinusPooled": -0.1,
                             "ci95": [-0.20, -0.05]},
                },
            },
        }
        provenance = {
            "authoritativeSavedProspectiveHoldout": True,
            "untouchedHoldout": True,
            "fitCutoffStrictlyBeforeHoldout": True,
            "artifactKeysAndCutoffValid": True,
            "noTuningOnHoldout": True,
            "task5CorrectedReplayHarness": True,
            "holdoutCases": 200,
            "holdoutCasesByBucket": {"nearTip": 60},
            "holdoutWeeks": [8, 9, 10, 11],
            "holdoutDates": [f"2026-12-{d:02d}" for d in range(1, 8)],
        }
        timing = {"overall": 0.90, "buckets": {"nearTip": 0.90}}
        kwargs = dict(
            provenance=provenance, timing_coverage=timing,
            supported_buckets=["nearTip"],
            sparse_buckets=["twoToFourDays", "fivePlusDays"],
            candidate_applied_to_sparse=False,
            artifact_validation={"valid": True})
        passed = lc.release_gate(
            pooled_metrics, candidate_metrics, uncertainty, **kwargs)
        self.assertTrue(passed["passed"], passed["blockers"])
        self.assertEqual(passed["blockers"], [])
        self.assertTrue(passed["checks"]["minimumHoldoutCases"])
        self.assertTrue(passed["checks"]["bucketCrpsNonInferior:nearTip"])

        # Wider intervals alone cannot pass because CRPS/Brier do not improve.
        wide_metrics = {"overall": {**candidate, "crps": 1.05,
                                    "beatBrier": 0.11,
                                    "interval50Width": 15.0,
                                    "interval80Width": 30.0},
                        "buckets": {"nearTip": {**candidate, "crps": 1.05,
                                               "beatBrier": 0.11,
                                               "interval50Width": 15.0,
                                               "interval80Width": 30.0}}}
        wide_uncertainty = copy.deepcopy(uncertainty)
        wide_uncertainty["metrics"]["crps"]["ci95"] = [-0.01, 0.10]
        wide_uncertainty["metrics"]["beatBrier"]["ci95"] = [-0.01, 0.01]
        wide_uncertainty["buckets"]["nearTip"]["crps"]["ci95"] = [-0.01, 0.10]
        wide = lc.release_gate(
            pooled_metrics, wide_metrics, wide_uncertainty, **kwargs)
        self.assertFalse(wide["passed"])
        self.assertIn("OVERALL_CRPS_IMPROVEMENT_INSUFFICIENT", wide["blockers"])
        self.assertIn("OVERALL_BEAT_BRIER_IMPROVEMENT_INSUFFICIENT",
                      wide["blockers"])
        self.assertIn("INTERVAL_50_WIDTH_WORSE_THAN_POOLED:overall",
                      wide["blockers"])
        self.assertIn("INTERVAL_80_WIDTH_WORSE_THAN_POOLED:nearTip",
                      wide["blockers"])
        self.assertIn("OVERALL_CRPS_PAIRED_INTERVAL_NOT_NEGATIVE",
                      wide["blockers"])

        # Authority, timing coverage, sparse application and off-tolerance
        # calibration each fail closed with explicit blockers.
        authority = dict(provenance,
                         authoritativeSavedProspectiveHoldout=False,
                         task5CorrectedReplayHarness=False,
                         holdoutCases=10,
                         holdoutCasesByBucket={"nearTip": 10},
                         holdoutWeeks=[8, 9])
        failed = lc.release_gate(
            pooled_metrics, candidate_metrics, uncertainty,
            **{**kwargs, "provenance": authority, "timing_coverage": 0.5,
               "candidate_applied_to_sparse": True})
        self.assertFalse(failed["passed"])
        for blocker in (
                "EVIDENCE_NOT_AUTHORITATIVE_SAVED_HOLDOUT",
                "CORRECTED_TASK5_REPLAY_HARNESS_PENDING",
                "HOLDOUT_SAMPLE_BELOW_MINIMUM",
                "HOLDOUT_BUCKET_SAMPLE_BELOW_MINIMUM:nearTip",
                "VERIFIED_TIMING_COVERAGE_BELOW_MINIMUM:overall",
                "CANDIDATE_APPLIED_TO_SPARSE_OR_UNVERIFIED_BUCKET"):
            self.assertIn(blocker, failed["blockers"])
        missing_validation = lc.release_gate(
            pooled_metrics, candidate_metrics, uncertainty,
            **{**kwargs, "artifact_validation": None})
        self.assertFalse(missing_validation["passed"])
        self.assertIn("ARTIFACT_VALIDATION_FAILED",
                      missing_validation["blockers"])

        # Calibration coverage/sharpness tolerances also fail independently.
        bad_cal = copy.deepcopy(candidate_metrics)
        bad_cal["overall"]["interval50Coverage"] = 0.40
        bad_cal["overall"]["interval80Width"] = 25.0
        bad_cal["buckets"]["nearTip"]["medianAbsError"] = 2.0
        bad = lc.release_gate(
            pooled_metrics, bad_cal, uncertainty, **kwargs)
        self.assertFalse(bad["passed"])
        self.assertIn("INTERVAL_50_COVERAGE_OUT_OF_RANGE:overall",
                      bad["blockers"])
        self.assertIn("INTERVAL_80_WIDTH_WORSE_THAN_POOLED:overall",
                      bad["blockers"])
        self.assertIn("BUCKET_MEDIAN_ERROR_WORSE_THAN_POOLED:nearTip",
                      bad["blockers"])


class LeadIntegrationTest(unittest.TestCase):
    def _snapshot_payload(self, *, lead_summary, fields, issued="2026-12-17T10:00:00+00:00"):
        pid = "1627750"
        return {
            "schemaVersion": 1, "modelVersion": model.VERSION,
            "scoringVersion": "s1", "scheduleVersion": "sched-1",
            "issuedAt": issued, "dataThrough": "2026-12-15",
            "leagueId": "1", "leagueName": "L", "rosterId": "7",
            "username": "u", "currentWeek": 9,
            "sources": {}, "state": "complete", "validation": None,
            "leadCalibration": lead_summary,
            "scoringWeights": {"pts": 1.0},
            "scheduleWeeksByDate": {"2026-12-18": 9},
            "people": {pid: {"id": pid, "name": "Test Player", "team": "DEN",
                             "nbaTeamId": "1617391"}},
            "forecasts": {pid: [{
                "gameId": "g1", "date": "2026-12-18", "week": 9,
                "tipoff": "2026-12-18T00:00:00+00:00",
                "issuedAt": "2026-12-17T00:00:00+00:00",
                "forecastBasis": "assumes_playing",
                "projectedFpts": {"p10": 18, "p25": 20, "p50": 22,
                                  "p75": 24, "p90": 26},
                "_draws": [20.0, 22.0, 24.0],
                **fields,
            }]},
            "results": {pid: []}, "forms": {},
            "roster": [{"playerId": pid, "sleeperId": "s1", "name": "Test Player",
                        "snapshotStarter": True}],
        }

    def test_model_forecast_applies_candidate_preserves_zero_unavailable_and_scoring(self):
        rows = synthetic_quarter_rows()
        weights = {"pts": 1.0, "ast": 0.5}
        score_ver = scoring_version(weights)
        fit_cases = fit_cases_for(
            48, timings={"fivePlusDays": "scheduled_fallback"})
        fit_cases = [
            {**case, "modelVersion": model.VERSION,
             "scoringVersion": score_ver}
            for case in fit_cases
        ]
        artifact = fit_valid_artifact(
            cases=fit_cases,
            timings={"fivePlusDays": "scheduled_fallback"},
            model_version=model.VERSION, scoring_version=score_ver, active=True)
        release = make_release_record(artifact, fit_cases)
        player = {"id": "p1", "team": "DEN", "nbaTeamId": "DEN"}
        issued = "2026-12-17T00:00:00Z"
        game = {"id": "g1", "week": 9, "date": "2026-12-18", "home": "DEN",
                "away": "LAL", "tipoff": "2026-12-18T00:00:00Z"}
        applied = forecast(
            player, game, rows, weights, None, n=64, issued_at=issued,
            lead_calibration=artifact, lead_release=release)
        self.assertEqual(applied["forecastBasis"], "assumes_playing")
        self.assertEqual(applied["leadBucket"], "nearTip")
        self.assertEqual(applied["leadHours"], 24.0)
        self.assertTrue(applied["leadCalibration"]["candidateApplied"])
        self.assertTrue(applied["leadCalibration"]["appliedToProjection"])
        self.assertEqual(applied["leadCalibration"]["fallbackStatus"], "applied")
        self.assertEqual(applied["calibrationVersion"],
                         artifact["calibrationVersion"])
        self.assertEqual(applied["leadCalibration"]["calibrationVersion"],
                         artifact["calibrationVersion"])
        self.assertEqual(applied["leadCalibration"]["effectiveCalibrationVersion"],
                         artifact["calibrationVersion"])
        self.assertEqual(applied["leadCalibration"]["releaseVersion"],
                         release["releaseVersion"])
        self.assertEqual(applied["leadCalibration"]["appliedMapSource"],
                         "released_lead_specific")
        self.assertEqual(applied["calibrationFallbackStatus"], "applied")
        self.assertIsNone(applied["calibrationFallbackReason"])
        self.assertEqual(applied["calibrationSampleSizes"],
                         artifact["buckets"]["nearTip"]["sampleSizes"])
        self.assertNotIn("cdf", applied["leadCalibration"])
        self.assertNotIn("leadCalibrationCdf", applied)
        self.assertIn("projectedFpts", applied)
        # Fit-supported but unverified far bucket falls back to the externally
        # supplied released pooled map (none here), never the artifact pooled map.
        far = forecast(
            player, dict(game, date="2026-12-24",
                         tipoff="2026-12-24T00:00:00Z"),
            rows, weights, None, n=64, issued_at=issued,
            lead_calibration=artifact, lead_release=release)
        self.assertEqual(far["leadBucket"], "fivePlusDays")
        self.assertFalse(far["leadCalibration"]["candidateApplied"])
        self.assertFalse(far["leadCalibration"]["appliedToProjection"])
        self.assertEqual(far["calibrationFallbackStatus"], "pooled_fallback")
        self.assertEqual(far["calibrationFallbackReason"],
                         lc.FALLBACK_UNVERIFIED_TIMING)
        self.assertEqual(far["leadCalibration"]["candidateVersion"],
                         artifact["calibrationVersion"])
        self.assertIsNone(far["calibrationVersion"])
        self.assertEqual(far["leadCalibration"]["appliedMapSource"], "none")
        # Changed scoring invalidates the artifact.
        changed_weights = {"pts": 2.0, "ast": 0.5}
        changed = forecast(
            player, game, rows, changed_weights, None, n=64, issued_at=issued,
            lead_calibration=artifact, lead_release=release)
        self.assertFalse(changed["leadCalibration"]["candidateApplied"])
        self.assertEqual(changed["calibrationFallbackReason"],
                         lc.FALLBACK_ARTIFACT_SCORING)
        # Official status-zero stays exactly zero and uncalibrated.
        zero = forecast(
            player, game, rows, weights, {"status": "Out"}, n=64,
            issued_at=issued, lead_calibration=artifact, lead_release=release)
        self.assertEqual(zero["forecastBasis"], "official_status_zero")
        self.assertEqual(zero["projectedFpts"]["p50"], 0)
        self.assertFalse(zero["leadCalibration"]["appliedToProjection"])
        self.assertEqual(zero["leadCalibration"]["applicationStatus"],
                         "official_status_zero")
        self.assertEqual(zero["reasonCodes"], ["OUT"])
        doubtful = forecast(
            player, game, rows, weights, {"status": "Doubtful"}, n=64,
            issued_at=issued, lead_calibration=artifact, lead_release=release)
        self.assertEqual(doubtful["projectedFpts"]["p50"], 0)
        self.assertFalse(doubtful["leadCalibration"]["appliedToProjection"])
        # Unavailable forecasts expose metadata without fabricating draws.
        unavailable = forecast(
            player, game, [], weights, None, n=64, issued_at=issued,
            lead_calibration=artifact, lead_release=release)
        self.assertEqual(unavailable["forecastBasis"], "unavailable")
        self.assertIsNone(unavailable["projectedFpts"])
        self.assertFalse(unavailable["leadCalibration"]["appliedToProjection"])
        self.assertEqual(unavailable["leadCalibration"]["applicationStatus"],
                         "unavailable")
        self.assertEqual(unavailable["reasonCodes"], ["NO_PLAYED_HISTORY"])
        # Default no-artifact behavior: with no stored pooled map there is no
        # calibration applied; with the released pooled map both the published
        # distribution and baseline provenance remain unchanged.
        baseline = forecast(
            player, game, rows, weights, None, n=64, issued_at=issued)
        self.assertEqual(baseline["leadBucket"], "nearTip")
        self.assertFalse(baseline["leadCalibration"]["candidateApplied"])
        self.assertEqual(baseline["leadCalibration"]["fallbackStatus"],
                         "pooled_baseline")
        self.assertEqual(baseline["calibrationFallbackReason"],
                         lc.FALLBACK_NO_POOLED_MAP)
        self.assertFalse(baseline["leadCalibration"]["appliedToProjection"])
        pooled_calibration = {
            "modelVersion": model.VERSION, "through": "2026-11-30",
            "method": "rank", "cdf": artifact["pooledCdf"],
        }
        pooled_baseline = forecast(
            player, game, rows, weights, None, n=64, issued_at=issued,
            calibration=pooled_calibration)
        self.assertFalse(pooled_baseline["leadCalibration"]["candidateApplied"])
        self.assertEqual(pooled_baseline["calibrationFallbackReason"],
                         lc.FALLBACK_NO_ARTIFACT)
        self.assertEqual(pooled_baseline["calibrationVersion"],
                         lc.pooled_calibration_version(pooled_calibration))
        self.assertTrue(pooled_baseline["leadCalibration"]["appliedToProjection"])
        # An active research flag without a verified reviewer release cannot
        # activate; it falls back to the actual external pooled map.
        unreleased = forecast(
            player, game, rows, weights, None, n=64, issued_at=issued,
            calibration=pooled_calibration, lead_calibration=artifact)
        self.assertFalse(unreleased["leadCalibration"]["candidateApplied"])
        self.assertEqual(unreleased["calibrationFallbackReason"],
                         lc.FALLBACK_RELEASE_REQUIRED)
        self.assertEqual(unreleased["calibrationVersion"],
                         pooled_baseline["calibrationVersion"])
        self.assertEqual(unreleased["_draws"], pooled_baseline["_draws"])
        # An inactive stored candidate also leaves pooled output untouched.
        inactive_artifact = fit_valid_artifact(
            cases=fit_cases,
            timings={"fivePlusDays": "scheduled_fallback"},
            model_version=model.VERSION, scoring_version=score_ver, active=False)
        inactive = forecast(
            player, game, rows, weights, None, n=64, issued_at=issued,
            calibration=pooled_calibration, lead_calibration=inactive_artifact)
        self.assertFalse(inactive["leadCalibration"]["candidateApplied"])
        self.assertEqual(inactive["calibrationFallbackReason"],
                         lc.FALLBACK_CANDIDATE_INACTIVE)
        self.assertEqual(inactive["calibrationVersion"],
                         pooled_baseline["calibrationVersion"])
        self.assertEqual(inactive["_draws"], pooled_baseline["_draws"])
        # With no external map, inactive artifact output exactly matches the
        # ordinary no-artifact default distribution and draws.
        inactive_default = forecast(
            player, game, rows, weights, None, n=64, issued_at=issued,
            calibration=None, lead_calibration=inactive_artifact)
        self.assertEqual(inactive_default["projectedFpts"],
                         baseline["projectedFpts"])
        self.assertEqual(inactive_default["_draws"], baseline["_draws"])
        self.assertFalse(inactive_default["leadCalibration"]["candidateApplied"])
        self.assertFalse(inactive_default["leadCalibration"]["appliedToProjection"])

    def test_artifact_store_load_roundtrip_and_public_summary_statuses(self):
        with tempdir() as tmp:
            db = connect(Path(tmp) / "store.db")
            try:
                fit_cases = fit_cases_for(
                    48, buckets=("nearTip", "twoToFourDays"))
                artifact = fit_valid_artifact(
                    cases=fit_cases, buckets=("nearTip", "twoToFourDays"),
                    active=True)
                stored = lc.store_artifact(db, artifact)
                self.assertEqual(stored["calibrationVersion"],
                                 artifact["calibrationVersion"])
                self.assertEqual(stored["inputName"], lc.artifact_input_name(
                    STRUCTURAL_SCORING, "m1", artifact["calibrationVersion"]))
                self.assertFalse(stored["liveSelectionUpdated"])
                again = lc.store_artifact(db, artifact)
                self.assertTrue(again["idempotent"])
                # Research storage alone never creates a deployment selection.
                self.assertIsNone(lc.load_artifact(db, STRUCTURAL_SCORING, "m1"))
                loaded = lc.load_latest_artifact(db, STRUCTURAL_SCORING, "m1")
                self.assertEqual(loaded, artifact)
                self.assertTrue(lc.validate_artifact(loaded)["valid"])
                exact = lc.load_artifact(
                    db, STRUCTURAL_SCORING, "m1",
                    calibration_version=artifact["calibrationVersion"])
                self.assertEqual(exact, artifact)
                self.assertIsNone(lc.load_artifact(db, STRUCTURAL_SCORING, "m2"))
                self.assertIsNone(lc.load_artifact(db, STRUCTURAL_SCORING, "m1",
                                                   origin="2026-12-02T00:00:00Z"))
                summary = lc.public_artifact_summary(
                    loaded, origin="2026-12-02T00:00:00Z",
                    model_version="m1", scoring_version=STRUCTURAL_SCORING)
                self.assertEqual(summary["fallbackStatus"], "pooled_fallback")
                self.assertEqual(summary["fallbackReason"],
                                 lc.FALLBACK_RELEASE_REQUIRED)
                self.assertFalse(summary["active"])
                self.assertTrue(summary["validAtOrigin"])
                self.assertEqual(summary["candidateVersion"],
                                 artifact["calibrationVersion"])
                self.assertIsNone(summary["calibrationVersion"])
                self.assertTrue(summary["buckets"]["nearTip"]["supported"])
                self.assertFalse(summary["buckets"]["fivePlusDays"]["supported"])
                self.assertEqual(summary["buckets"]["fivePlusDays"]["fallbackReason"],
                                 lc.FALLBACK_SPARSE_BUCKET)
                released = release_artifact_in_db(db, artifact, fit_cases)
                loaded = lc.load_artifact(
                    db, STRUCTURAL_SCORING, "m1", origin="2026-12-17T00:00:00Z")
                self.assertIsNotNone(loaded)
                self.assertEqual(lc._artifact_view(loaded), artifact)
                self.assertIn("_release", loaded)
                self.assertEqual(loaded["_release"]["releaseVersion"],
                                 released["record"]["releaseVersion"])
                summary = lc.public_artifact_summary(
                    loaded, origin="2026-12-17T00:00:00Z",
                    model_version="m1", scoring_version=STRUCTURAL_SCORING,
                    release=loaded["_release"])
                self.assertEqual(summary["fallbackStatus"], "candidate")
                self.assertTrue(summary["active"])
                self.assertTrue(summary["validAtOrigin"])
                self.assertTrue(summary["releaseValid"])
                self.assertIsNone(summary["fallbackReason"])
                self.assertEqual(summary["calibrationVersion"],
                                 artifact["calibrationVersion"])
                self.assertEqual(summary["releaseVersion"],
                                 released["record"]["releaseVersion"])
                self.assertTrue(summary["buckets"]["nearTip"]["supported"])
                self.assertFalse(summary["buckets"]["fivePlusDays"]["supported"])
                self.assertEqual(summary["buckets"]["fivePlusDays"]["fallbackReason"],
                                 lc.FALLBACK_SPARSE_BUCKET)
                # Historical lookup before selection does not leak the future release.
                before = lc.load_release_selection(
                    db, STRUCTURAL_SCORING, "m1", origin="2026-12-02T00:00:00Z")
                self.assertFalse(before["available"])
                self.assertEqual(before["reason"], lc.FALLBACK_RELEASE_FUTURE)
                self.assertIsNotNone(before["futureRelease"])
                self.assertIsNone(lc.load_artifact(
                    db, STRUCTURAL_SCORING, "m1", origin="2026-12-02T00:00:00Z"))
                # New inactive research artifact after release never shifts deployment.
                inactive = fit_valid_artifact(
                    cases=fit_cases, buckets=("nearTip", "twoToFourDays"),
                    active=False, shrinkage=0.25,
                    available_at="2026-12-16T13:00:00Z")
                lc.store_artifact(db, inactive)
                still = lc.load_artifact(
                    db, STRUCTURAL_SCORING, "m1", origin="2026-12-17T00:00:00Z")
                self.assertEqual(still["calibrationVersion"],
                                 artifact["calibrationVersion"])
                self.assertEqual(lc.load_latest_artifact(db, STRUCTURAL_SCORING, "m1"),
                                 inactive)
                inactive_summary = lc.public_artifact_summary(
                    inactive, origin="2026-12-17T00:00:00Z",
                    model_version="m1", scoring_version=STRUCTURAL_SCORING)
                self.assertEqual(inactive_summary["fallbackStatus"],
                                 "pooled_baseline")
                self.assertEqual(inactive_summary["fallbackReason"],
                                 lc.FALLBACK_CANDIDATE_INACTIVE)
                self.assertFalse(inactive_summary["active"])
                rejected = lc.public_artifact_summary(
                    loaded, origin="2026-11-29T00:00:00Z",
                    model_version="m1", scoring_version=STRUCTURAL_SCORING,
                    release=loaded["_release"])
                self.assertEqual(rejected["fallbackStatus"], "pooled_fallback")
                self.assertFalse(rejected["validAtOrigin"])
                self.assertEqual(rejected["rejectionReason"],
                                 lc.FALLBACK_ARTIFACT_CUTOFF)
                self.assertEqual(rejected["fallbackReason"],
                                 lc.FALLBACK_ARTIFACT_CUTOFF)
                baseline = lc.baseline_calibration_summary(
                    {"modelVersion": "m1", "through": "2026-11-30",
                     "method": "rank", "cdf": artifact["pooledCdf"]},
                    model_version="m1", scoring_version=STRUCTURAL_SCORING)
                self.assertEqual(baseline["fallbackStatus"], "pooled_baseline")
                self.assertTrue(baseline["calibrationVersion"].startswith(
                    "pooled-rank-v1:"))
                self.assertEqual(baseline["pooledCalibrationVersion"],
                                 baseline["calibrationVersion"])
                # Storing invalid artifacts is rejected outright.
                broken = copy.deepcopy(artifact)
                broken["modelVersion"] = "other"
                with self.assertRaises(ValueError):
                    lc.store_artifact(db, broken)
            finally:
                db.close()

    def test_service_output_loads_artifact_without_fitting_and_lookup_metadata(self):
        with tempdir() as tmp:
            db = connect(Path(tmp) / "service.db")
            try:
                scoring_ver = STRUCTURAL_SCORING
                fit_cases = fit_cases_for(48)
                fit_cases = [
                    {**case, "modelVersion": model.VERSION,
                     "scoringVersion": scoring_ver}
                    for case in fit_cases
                ]
                artifact = fit_valid_artifact(
                    cases=fit_cases, model_version=model.VERSION,
                    scoring_version=scoring_ver, active=True)
                lc.store_artifact(db, artifact)
                with mock.patch.object(lc, "fit_lead_artifact",
                                       side_effect=AssertionError("must not fit")), \
                        mock.patch.object(lc, "tune_lead_calibration",
                                          side_effect=AssertionError("must not tune")):
                    found, summary = service._lead_calibration_output(
                        db, scoring_ver, "2026-12-02T00:00:00Z", None)
                    self.assertEqual(lc._artifact_view(found), artifact)
                    self.assertEqual(summary["fallbackStatus"],
                                     "pooled_fallback")
                    self.assertEqual(summary["fallbackReason"],
                                     lc.FALLBACK_RELEASE_REQUIRED)
                    self.assertFalse(summary["active"])
                    self.assertEqual(summary["candidateVersion"],
                                     artifact["calibrationVersion"])
                    self.assertIn(artifact["calibrationVersion"],
                                  summary["candidateVersionsLoaded"])
                    _, baseline = service._lead_calibration_output(
                        db, "s2", "2026-12-02T00:00:00Z",
                        {"modelVersion": "m1", "through": "2026-11-30",
                         "method": "rank", "cdf": artifact["pooledCdf"]})
                    self.assertEqual(baseline["fallbackStatus"],
                                     "pooled_baseline")
                released = release_artifact_in_db(db, artifact, fit_cases)
                with mock.patch.object(lc, "fit_lead_artifact",
                                       side_effect=AssertionError("must not fit")), \
                        mock.patch.object(lc, "tune_lead_calibration",
                                          side_effect=AssertionError("must not tune")):
                    _, future_summary = service._lead_calibration_output(
                        db, scoring_ver, "2026-12-02T00:00:00Z", None)
                    self.assertFalse(future_summary["active"])
                    self.assertEqual(future_summary["fallbackStatus"],
                                     "pooled_fallback")
                    self.assertEqual(future_summary["fallbackReason"],
                                     lc.FALLBACK_RELEASE_FUTURE)
                    found, summary = service._lead_calibration_output(
                        db, scoring_ver, "2026-12-17T00:00:00Z", None)
                    self.assertEqual(lc._artifact_view(found), artifact)
                    self.assertTrue(summary["releaseValid"])
                    self.assertEqual(summary["fallbackStatus"], "candidate")
                    self.assertTrue(summary["active"])
                    self.assertEqual(summary["calibrationVersion"],
                                     artifact["calibrationVersion"])
                    self.assertEqual(summary["releaseVersion"],
                                     released["record"]["releaseVersion"])
                # A newer inactive research artifact is loaded for candidate
                # metadata but never changes the released selection.
                inactive = fit_valid_artifact(
                    cases=fit_cases, model_version=model.VERSION,
                    scoring_version=scoring_ver, active=False, shrinkage=0.25,
                    available_at="2026-12-16T13:00:00Z")
                lc.store_artifact(db, inactive)
                with mock.patch.object(lc, "fit_lead_artifact",
                                       side_effect=AssertionError("must not fit")), \
                        mock.patch.object(lc, "tune_lead_calibration",
                                          side_effect=AssertionError("must not tune")):
                    found_after, summary_after = service._lead_calibration_output(
                        db, scoring_ver, "2026-12-17T00:00:00Z", None)
                    self.assertEqual(found_after["calibrationVersion"],
                                     artifact["calibrationVersion"])
                    self.assertEqual(summary_after["calibrationVersion"],
                                     artifact["calibrationVersion"])
                    self.assertEqual(summary_after["candidateVersion"],
                                     artifact["calibrationVersion"])
                    self.assertEqual(summary_after["latestCandidateVersion"],
                                     inactive["calibrationVersion"])
                    self.assertEqual(summary_after["releasedArtifactVersion"],
                                     artifact["calibrationVersion"])
                    self.assertTrue(summary_after["releaseValid"])
                    self.assertEqual(summary_after["fallbackStatus"],
                                     "candidate")
                # Seed a saved snapshot and one prior appearance for history.
                history_row = {
                    "game": "hist-1", "player": "1627750", "date": "2026-12-10",
                    "team": "DEN", "opponent": "LAL", "min": 32.0, "pts": 24,
                    "fgm": 8, "fga": 16, "fg3m": 2, "fg3a": 5, "ftm": 6, "fta": 6,
                    "oreb": 1, "dreb": 5, "ast": 4, "stl": 1, "blk": 0, "tov": 2,
                    "pf": 1, "tf": 0, "ff": 0, "status": "played",
                }
                _save_appearances(db, [history_row],
                                  "2026-12-11T00:00:00+00:00")
                fields = {
                    "calibrationVersion": artifact["calibrationVersion"],
                    "leadBucket": "nearTip", "leadHours": 24.0,
                    "calibrationSampleSizes":
                        artifact["buckets"]["nearTip"]["sampleSizes"],
                    "calibrationFallbackStatus": "applied",
                    "calibrationFallbackReason": None,
                    "leadCalibration": {
                        "calibrationVersion": artifact["calibrationVersion"],
                        "candidateVersion": artifact["calibrationVersion"],
                        "candidateApplied": True, "candidateActive": True,
                        "fallbackStatus": "applied", "fallbackReason": None,
                        "leadBucket": "nearTip", "leadHours": 24.0,
                        "sampleSizes": artifact["buckets"]["nearTip"]["sampleSizes"],
                        "applicationStatus": "assumes_playing",
                        "appliedToProjection": True,
                        "releaseVersion": released["record"]["releaseVersion"],
                    },
                }
                payload = self._snapshot_payload(
                    lead_summary=summary_after, fields=fields)
                db.execute("INSERT INTO snapshots VALUES (?,?,?,?)",
                           ("1", "7", payload["issuedAt"], pack(payload)))
                db.commit()
                value = service.snapshot(db, "1", "7")
                with mock.patch.object(lc, "fit_lead_artifact",
                                       side_effect=AssertionError("must not fit")), \
                        mock.patch.object(lc, "tune_lead_calibration",
                                          side_effect=AssertionError("must not tune")):
                    roster = roster_view(value)
                    player = player_view(value, "1627750")
                    history = service.player_history(
                        db, value, "1627750", 10, "appearances")
                for response in (roster, history):
                    self.assertEqual(response["leadCalibration"]["fallbackStatus"],
                                     "candidate")
                    self.assertEqual(
                        response["leadCalibration"]["calibrationVersion"],
                        artifact["calibrationVersion"])
                # Direct player_view carries per-game calibration metadata; the
                # API/CLI add the public snapshot meta around it.
                self.assertEqual(
                    player["games"][0]["leadCalibration"]["calibrationVersion"],
                    artifact["calibrationVersion"])
                game = roster["players"][0]["games"][0]
                for key in ("calibrationVersion", "leadBucket", "leadHours",
                            "calibrationSampleSizes", "calibrationFallbackStatus",
                            "calibrationFallbackReason", "leadCalibration"):
                    self.assertIn(key, game)
                self.assertEqual(game["calibrationVersion"],
                                 artifact["calibrationVersion"])
                self.assertEqual(game["leadBucket"], "nearTip")
                self.assertEqual(player["games"][0]["leadCalibration"]
                                 ["sampleSizes"]["fitOutcomes"], 48)
                meta = public_meta(value)
                self.assertIn("leadCalibration", meta)
                self.assertEqual(meta["leadCalibration"]["active"], True)
                self.assertEqual(meta["leadCalibration"]["releaseVersion"],
                                 released["record"]["releaseVersion"])
                # Existing snapshot bytes and distributions are unchanged by
                # storing/loading artifacts and querying projections.
                db_row = db.execute(
                    "SELECT body FROM snapshots WHERE league='1'").fetchone()[0]
                self.assertEqual(unpack(db_row), payload)
                self.assertEqual(unpack(db_row)["forecasts"]["1627750"][0]["_draws"],
                                 [20.0, 22.0, 24.0])
                self.assertEqual(service.snapshot(db, "1", "7"),
                                 payload)
            finally:
                db.close()

    def test_api_and_cli_expose_additive_lead_calibration_fields(self):
        with tempdir() as tmp:
            path = Path(tmp) / "api.db"
            db = connect(path)
            try:
                artifact = fit_valid_artifact(active=True)
                lc.store_artifact(db, artifact)
                history_row = {
                    "game": "hist-1", "player": "1627750", "date": "2026-12-10",
                    "team": "DEN", "opponent": "LAL", "min": 32.0, "pts": 24,
                    "fgm": 8, "fga": 16, "fg3m": 2, "fg3a": 5, "ftm": 6, "fta": 6,
                    "oreb": 1, "dreb": 5, "ast": 4, "stl": 1, "blk": 0, "tov": 2,
                    "pf": 1, "tf": 0, "ff": 0, "status": "played",
                }
                _save_appearances(db, [history_row],
                                  "2026-12-11T00:00:00+00:00")
                release = make_release_record(
                    artifact, fit_cases_for(48))
                summary = lc.public_artifact_summary(
                    artifact, origin="2026-12-17T10:00:00+00:00",
                    model_version="m1", scoring_version=STRUCTURAL_SCORING,
                    release=release)
                fields = {
                    "calibrationVersion": artifact["calibrationVersion"],
                    "leadBucket": "nearTip", "leadHours": 24.0,
                    "calibrationSampleSizes":
                        artifact["buckets"]["nearTip"]["sampleSizes"],
                    "calibrationFallbackStatus": "applied",
                    "calibrationFallbackReason": None,
                    "leadCalibration": {
                        "calibrationVersion": artifact["calibrationVersion"],
                        "candidateVersion": artifact["calibrationVersion"],
                        "candidateApplied": True, "candidateActive": True,
                        "fallbackStatus": "applied", "fallbackReason": None,
                        "leadBucket": "nearTip", "leadHours": 24.0,
                        "sampleSizes": artifact["buckets"]["nearTip"]["sampleSizes"],
                        "applicationStatus": "assumes_playing",
                        "appliedToProjection": True,
                    },
                }
                payload = self._snapshot_payload(
                    lead_summary=summary, fields=fields)
                db.execute("INSERT INTO snapshots VALUES (?,?,?,?)",
                           ("1", "7", payload["issuedAt"], pack(payload)))
                db.commit()
            finally:
                db.close()
            cli_main = importlib.import_module("fantasy_projections.__main__")
            # CLI projections output carries top-level and per-forecast fields.
            with mock.patch.object(sys, "argv", [
                    "fantasy_projections", "--db", str(path),
                    "projections", "--league", "1", "--roster", "7"]):
                buffer = io.StringIO()
                with redirect_stdout(buffer):
                    cli_main.cli()
                cli_output = json.loads(buffer.getvalue())
            self.assertIn("leadCalibration", cli_output)
            self.assertEqual(cli_output["leadCalibration"]["fallbackStatus"],
                             "candidate")
            cli_game = cli_output["players"][0]["games"][0]
            self.assertEqual(cli_game["calibrationVersion"],
                             artifact["calibrationVersion"])
            self.assertEqual(cli_game["leadBucket"], "nearTip")
            self.assertIn("calibrationSampleSizes", cli_game)
            # HTTP API projections/player/history plus OpenAPI documentation.
            server = ThreadingHTTPServer(("127.0.0.1", 0),
                                         cli_main.handler(str(path)))
            thread = threading.Thread(target=server.serve_forever, daemon=True)
            thread.start()
            try:
                connection = http.client.HTTPConnection(
                    "127.0.0.1", server.server_port)
                for endpoint, expected in (
                        ("/api/v1/leagues/1/rosters/7/projections", "roster"),
                        ("/api/v1/leagues/1/players/1627750/projections", "player"),
                        ("/api/v1/leagues/1/players/1627750/history?lastN=10", "history")):
                    connection.request("GET", endpoint)
                    response = connection.getresponse()
                    body = json.loads(response.read())
                    self.assertEqual(response.status, 200, body)
                    self.assertEqual(body["leadCalibration"]["calibrationVersion"],
                                     artifact["calibrationVersion"])
                    if expected == "roster":
                        game = body["players"][0]["games"][0]
                    elif expected == "player":
                        game = body["games"][0]
                    else:
                        game = None
                    if game is not None:
                        self.assertEqual(game["calibrationVersion"],
                                         artifact["calibrationVersion"])
                        self.assertEqual(game["leadCalibration"]["fallbackStatus"],
                                         "applied")
                        self.assertEqual(game["calibrationFallbackStatus"],
                                         "applied")
                connection.request("GET", "/api/v1/openapi.json")
                response = connection.getresponse()
                openapi = json.loads(response.read())
                self.assertEqual(response.status, 200)
                self.assertIn("LeadCalibrationSummary",
                              openapi["components"]["schemas"])
                forecast_props = openapi["components"]["schemas"]["Forecast"]\
                    ["properties"]
                for key in ("calibrationVersion", "leadBucket", "leadHours",
                            "calibrationSampleSizes",
                            "calibrationFallbackStatus",
                            "calibrationFallbackReason", "leadCalibration"):
                    self.assertIn(key, forecast_props)
                connection.close()
            finally:
                server.shutdown()
                server.server_close()
                thread.join(timeout=5)

    def test_saved_revision_adapter_timing_revisions_and_prospective_splits(self):
        with tempdir() as tmp:
            db = connect(Path(tmp) / "saved.db")
            try:
                schedule.store_schedule_revision(
                    db, {"season": "2026", "games": [
                        {"gameId": "g1", "week": 8, "date": "2026-12-03",
                         "tipoff": "2026-12-03T00:00:00Z", "home": "DEN",
                         "away": "LAL"},
                    ]}, known_from="2026-11-01T00:00:00Z", season="2026")
                base_game = {
                    "gameId": "g1", "date": "2026-12-03", "week": 8,
                    "tipoff": "2026-12-03T00:00:00+00:00",
                    "forecastBasis": "assumes_playing",
                    "_draws": [10.0, 20.0, 30.0],
                    "projectedFpts": {"p10": 10, "p25": 15, "p50": 20,
                                      "p75": 25, "p90": 30},
                }
                revisions = [
                    ("2026-12-02T00:00:00+00:00", 24.0, "nearTip", "cal-near", "f1"),
                    ("2026-11-29T00:00:00+00:00", 96.0, "twoToFourDays",
                     "cal-two", "f2"),
                    ("2026-11-26T00:00:00+00:00", 168.0, "fivePlusDays",
                     "cal-far", "f3"),
                ]
                for stamp, lead, bucket, version, forecast_id in revisions:
                    game = {**base_game, "issuedAt": stamp, "leadHours": lead,
                            "leadBucket": bucket, "calibrationVersion": version,
                            "calibrationFallbackStatus": "applied",
                            "calibrationFallbackReason": None,
                            "calibrationSampleSizes": {"fitOutcomes": 48},
                            "forecastId": forecast_id}
                    snapshot = {
                        "leagueId": "1", "rosterId": "7",
                        "issuedAt": stamp, "modelVersion": "m1",
                        "scoringVersion": "s1", "scoringWeights": {"pts": 1.0},
                        "roster": [{"playerId": "p1"}],
                        "forecasts": {"p1": [game]},
                    }
                    db.execute("INSERT INTO snapshots VALUES (?,?,?,?)",
                               ("1", "7", stamp, pack(snapshot)))
                excluded_snapshots = [
                    ("2026-12-02T12:00:00+00:00", "official_status_zero", [0.0]),
                    ("2026-12-02T13:00:00+00:00", "unavailable", []),
                ]
                for stamp, basis, draws in excluded_snapshots:
                    game = {**base_game, "issuedAt": stamp, "forecastBasis": basis,
                            "_draws": draws, "forecastId": f"x-{basis}"}
                    snapshot = {
                        "leagueId": "1", "rosterId": "7",
                        "issuedAt": stamp, "modelVersion": "m1",
                        "scoringVersion": "s1", "scoringWeights": {"pts": 1.0},
                        "roster": [{"playerId": "p1"}],
                        "forecasts": {"p1": [game]},
                    }
                    db.execute("INSERT INTO snapshots VALUES (?,?,?,?)",
                               ("1", "7", stamp, pack(snapshot)))
                final = {
                    "game": "g1", "player": "p1", "date": "2026-12-03",
                    "team": "DEN", "min": 32.0, "pts": 25, "fgm": 9, "fga": 18,
                    "fg3m": 2, "fg3a": 5, "ftm": 5, "fta": 6, "oreb": 1,
                    "dreb": 5, "ast": 4, "stl": 1, "blk": 0, "tov": 2,
                    "pf": 2, "tf": 0, "ff": 0, "status": "played",
                }
                _save_appearances(db, [final], "2026-12-04T00:00:00+00:00")
                before_bytes = db.execute(
                    "SELECT body FROM snapshots WHERE issued=?",
                    ("2026-12-02T00:00:00+00:00",)).fetchone()[0]
                collected = replay.collect_saved_revisions(
                    db, "1", scoring_version_filter="s1",
                    model_version_filter="m1",
                    outcome_known_by="2026-12-05T00:00:00+00:00")
                self.assertEqual(collected["counts"]["selectedRows"], 3)
                self.assertEqual(collected["counts"]["selectedUniqueOutcomes"], 1)
                self.assertEqual(collected["counts"]["repeatedOutcomesAcrossBuckets"], 1)
                self.assertEqual(collected["counts"]["officialStatusZeroExcluded"], 1)
                self.assertEqual(collected["counts"]["unavailableForecastExcluded"], 1)
                self.assertEqual(collected["buckets"],
                                 {"nearTip": 1, "twoToFourDays": 1,
                                  "fivePlusDays": 1})
                for row in collected["selectedCases"]:
                    self.assertEqual(row["timingStatus"], "scheduled_fallback")
                    self.assertEqual(row["issueTimingStatus"],
                                     "scheduled_fallback")
                    self.assertEqual(row["date"], "2026-12-03")
                    self.assertEqual(row["actual"], 25.0)
                    self.assertEqual(row["leadHours"], row["issueLeadHours"])
                    self.assertEqual(row["bucket"], row["issueLeadBucket"])
                versions = {row["bucket"]: row["calibrationVersion"]
                            for row in collected["selectedCases"]}
                self.assertEqual(versions, {
                    "nearTip": "cal-near", "twoToFourDays": "cal-two",
                    "fivePlusDays": "cal-far"})
                self.assertEqual(collected["effectiveCalibrationVersions"], {
                    "cal-near": 1, "cal-two": 1, "cal-far": 1})
                self.assertEqual(collected["timingCoverage"]["overallVerifiedCoverage"],
                                 0.0)
                self.assertEqual(collected["timingCoverage"]["scheduledFallback"], 3)
                # Outcome not yet known at the cutoff is unmatched.
                missing = replay.collect_saved_revisions(
                    db, "1", outcome_known_by="2026-12-03T12:00:00+00:00")
                self.assertGreaterEqual(missing["counts"].get("unmatchedFinals", 0), 1)
                self.assertEqual(missing["selectedCases"], [])
                # A later official verified start marks grading verified while
                # preserving the issue-time bucket/version captured earlier.
                schedule.store_schedule_revision(
                    db, {"season": "2026", "games": [
                        {"gameId": "g1", "week": 8, "date": "2026-12-03",
                         "tipoff": "2026-12-03T00:00:00Z",
                         "verifiedTipoff": "2026-12-03T00:35:00Z",
                         "verifiedTipoffSource": "nba_official_record",
                         "home": "DEN", "away": "LAL"},
                    ]}, source="nba_official_record",
                    known_from="2026-12-05T00:00:00Z", season="2026")
                verified = replay.collect_saved_revisions(
                    db, "1", scoring_version_filter="s1",
                    outcome_known_by="2026-12-05T12:00:00+00:00",
                    grading_as_of="2026-12-05T12:00:00+00:00")
                self.assertEqual(verified["timingCoverage"]["verifiedActual"], 3)
                self.assertEqual(verified["timingCoverage"]["overallVerifiedCoverage"],
                                 1.0)
                for row in verified["selectedCases"]:
                    self.assertEqual(row["issueTimingStatus"],
                                     "scheduled_fallback")
                    self.assertEqual(row["timingStatus"], "verified_actual")
                    self.assertTrue(row["timingVerified"])
                    self.assertFalse(row["scheduledFallback"])
                self.assertEqual(
                    db.execute("SELECT body FROM snapshots WHERE issued=?",
                               ("2026-12-02T00:00:00+00:00",)).fetchone()[0],
                    before_bytes)
                # Split helper keeps all dates/games/horizons disjoint.
                split_cases = []
                for day_index in range(10):
                    day = f"2026-12-{day_index + 1:02d}"
                    for i in range(6):
                        split_cases.append({
                            "date": day, "game": f"game-{day_index}-{i}",
                            "outcomeKey": f"o-{day_index}-{i}",
                            "player": f"p{i}",
                        })
                splits = replay.prospective_date_splits(split_cases)
                self.assertTrue(splits["disjointGameIds"])
                self.assertEqual(splits["gameIdOverlap"],
                                 {"fitTune": 0, "fitHoldout": 0, "tuneHoldout": 0})
                self.assertEqual(len(splits["dates"]["holdout"]), 2)
                self.assertEqual({row["date"] for row in splits["fit"]},
                                 {f"2026-12-{d:02d}" for d in range(1, 7)})
                for name in ("fit", "tune", "holdout"):
                    for day in splits["dates"][name]:
                        self.assertNotIn(day, set().union(*[
                            set(splits["dates"][other])
                            for other in ("fit", "tune", "holdout")
                            if other != name]))
            finally:
                db.close()

    def test_timing_summary_thresholds_and_window_threshold_freeze(self):
        cases = [
            {"bucket": "nearTip", "timingStatus": "verified_actual"},
            {"bucket": "nearTip", "timingStatus": "scheduled_fallback"},
            {"bucket": "twoToFourDays", "timingStatus": "unknown"},
            {"bucket": "fivePlusDays", "timingStatus": "unresolved"},
        ]
        summary = replay.timing_summary(cases)
        self.assertEqual(summary["selectedCases"], 4)
        self.assertEqual(summary["verifiedActual"], 1)
        self.assertEqual(summary["scheduledFallback"], 1)
        self.assertEqual(summary["unknown"], 1)
        self.assertEqual(summary["unresolved"], 1)
        self.assertAlmostEqual(summary["verifiedCoverage"]["overall"], 0.25)
        self.assertAlmostEqual(
            summary["verifiedCoverage"]["buckets"]["nearTip"], 0.5)
        self.assertEqual(summary["verifiedCoverage"]["buckets"]["fivePlusDays"],
                         0.0)
        # Thresholds freeze from unique fit outcomes only.
        fit_rows = [
            {"outcomeKey": "a", "actual": 10.0},
            {"outcomeKey": "a", "actual": 10.0},
            {"outcomeKey": "b", "actual": 20.0},
            {"outcomeKey": "c", "actual": 30.0},
            {"outcomeKey": "d", "actual": 40.0},
        ]
        thresholds = replay.thresholds_from_fit(fit_rows)
        self.assertEqual(thresholds,
                         replay.thresholds_from_fit(fit_rows[:1] + fit_rows[1:]))
        self.assertTrue(all(math.isfinite(value) for value in thresholds))
        self.assertEqual(replay.thresholds_from_fit([]), [22.0])
        # Recorded revision metadata survives scorecard persistence and
        # restoration without mutating snapshot distributions.
        with tempdir() as tmp:
            db = connect(Path(tmp) / "scorecard-meta.db")
            try:
                snapshot = {
                    "leagueId": "1", "rosterId": "7", "modelVersion": "m1",
                    "scoringVersion": "s1", "scoringWeights": {"pts": 1.0},
                    "issuedAt": "2026-11-30T00:00:00+00:00",
                    "roster": [{"playerId": "p1"}],
                    "forecasts": {"p1": [{
                        "gameId": "g1", "date": "2026-12-01", "week": 8,
                        "issuedAt": "2026-11-30T00:00:00+00:00",
                        "tipoff": "2026-12-02T00:00:00+00:00",
                        "forecastBasis": "assumes_playing",
                        "_draws": [20.0, 22.0, 24.0],
                        "projectedFpts": {"p10": 18, "p25": 20, "p50": 22,
                                          "p75": 24, "p90": 26},
                        "calibrationVersion": "cal-meta",
                        "leadBucket": "twoToFourDays", "leadHours": 48.0,
                        "calibrationSampleSizes": {"fitOutcomes": 44},
                        "calibrationFallbackStatus": "applied",
                        "calibrationFallbackReason": None,
                        "forecastId": "fm1",
                    }]},
                }
                db.execute("INSERT INTO snapshots VALUES (?,?,?,?)",
                           ("1", "7", "2026-11-30T00:00:00+00:00",
                            pack(snapshot)))
                from .scorecard import update_scorecard, _input_revisions
                update_scorecard(db, "1", now=datetime(
                    2026, 12, 3, tzinfo=timezone.utc))
                inputs = _input_revisions(db, "1")
                self.assertEqual(len(inputs), 1)
                self.assertEqual(inputs[0]["calibrationVersion"], "cal-meta")
                self.assertEqual(inputs[0]["leadBucket"], "twoToFourDays")
                self.assertEqual(inputs[0]["leadHoursField"], 48.0)
                self.assertEqual(inputs[0]["calibrationSampleSizes"],
                                 {"fitOutcomes": 44})
                self.assertEqual(inputs[0]["calibrationFallbackStatus"],
                                 "applied")
                self.assertEqual(inputs[0]["savedTipoff"],
                                 "2026-12-02T00:00:00+00:00")
                self.assertEqual(unpack(db.execute(
                    "SELECT body FROM snapshots").fetchone()[0]), snapshot)
            finally:
                db.close()


if __name__ == "__main__":
    unittest.main()
