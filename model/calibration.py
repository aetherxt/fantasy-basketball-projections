"""Chronological calibration of conditional score distributions.

The empirical PIT map reweights whole simulated lines. It does not stretch FPTS
independently of their component stats, and it cannot extrapolate beyond the
simulated support.
"""
from collections import Counter, defaultdict
import copy
from dataclasses import dataclass
from datetime import date, datetime, timedelta, timezone
import hashlib
import json
import math
import sqlite3

import numpy as np

from . import grading_evidence, replay_origin, revision_store
from .model import (PERIOD_COUNTS, VERSION, make_profile, samples, score,
                    scoring_version)

GRID = np.linspace(0, 1, 21)
MIN_TRAIN = 150
MIN_HOLDOUT = 65
DRAWS = 96
SCORE_GRID_QUANTILES = (.50, .75, .85, .90)

# C10a — immutable case/target-label contract shared with C10b and downstream
# calibration consumers.  Versioned metadata lets stale caches/artifacts be
# rejected or labelled rather than silently reused.
CASE_LABEL_CONTRACT_VERSION = "c10a-case-label-1"
TARGET_LABEL_CONTRACT_VERSION = "c10a-target-label-1"
FIT_METADATA_VERSION = "c10a-fit-metadata-1"
DEFAULT_MIN_PRIOR_GAMES = 14

LABEL_AUTHORITATIVE = "authoritative"
LABEL_PROVISIONAL = "provisional"
LABEL_LEGACY_DIAGNOSTIC = "legacy_diagnostic"
LABEL_PENDING = "pending"
LABEL_EXCLUDED_NONAPPEARANCE = "excluded_nonappearance"
LABEL_UNAVAILABLE = "unavailable"

_LABEL_STATUSES = (
    LABEL_AUTHORITATIVE, LABEL_PROVISIONAL, LABEL_LEGACY_DIAGNOSTIC,
    LABEL_PENDING, LABEL_EXCLUDED_NONAPPEARANCE, LABEL_UNAVAILABLE,
)
_UNSET = object()
_LABEL_META_KEYS = frozenset({
    "_known_from", "_known_until", "known_from", "knownFrom",
    "known_until", "knownUntil", "_current", "current",
    "sourceTable", "revisionSource", "revisionId", "revision_id",
    "bodySha256", "body_sha256", "_sourceTable",
})


# C11 — immutable configuration values consumed by released calibration fits.
CALIBRATION_FIT_CONFIG = {
    "algorithm": "shrunk_empirical_rank_pool",
    "minTrain": MIN_TRAIN,
    "minHoldout": MIN_HOLDOUT,
    "draws": DRAWS,
    "blockDays": 30,
    "maxCases": 720,
    "scoreGridQuantiles": list(SCORE_GRID_QUANTILES),
    "matchupCandidates": [False, True],
    "historicalWeightCandidates": [0.0, 0.25, 0.5, 0.75],
    "countStatSelection": True,
}


def released_fit_identity(histories, team_history, scoring, through, *,
                          role_events=None, pace_by_game=None, production=True,
                          fit_information_cutoff=None, fit_cutoff_source=None,
                          label_source=None, injuries=None,
                          injury_provenance=None, opportunities=None,
                          opportunity_provenance=None, schedule=None,
                          ablations=(), model_version=None,
                          index_revision_token=None, scope=None,
                          fit_config=None, manifest_identity=None):
    """Content-state identity for a released calibration fit (C11)."""
    return replay_origin.released_calibration_cache_identity(
        histories, team_history, scoring, through,
        role_events=role_events, pace_by_game=pace_by_game,
        production=production, fit_information_cutoff=fit_information_cutoff,
        fit_cutoff_source=fit_cutoff_source, label_source=label_source,
        injuries=injuries, injury_provenance=injury_provenance,
        opportunities=opportunities,
        opportunity_provenance=opportunity_provenance, schedule=schedule,
        ablations=ablations, model_version=model_version,
        calibration_contract_version=globals().get("CASE_LABEL_CONTRACT_VERSION"),
        target_label_contract_version=globals().get(
            "TARGET_LABEL_CONTRACT_VERSION"),
        fit_metadata_version=globals().get("FIT_METADATA_VERSION"),
        index_revision_token=index_revision_token,
        fit_config=(dict(CALIBRATION_FIT_CONFIG) if fit_config is None
                    else dict(fit_config)),
        include={
            "roleEvents": role_events is not None,
            "teamGames": team_history is not None,
            "paceMap": pace_by_game is not None,
            "injuries": injuries is not None,
            "opportunities": opportunities is not None,
            "schedule": schedule is not None,
        },
        scope=scope, manifest_identity=manifest_identity)


# C12 — chronological selection / untouched release-check separation.
# Selection policy, metric grid and tolerances are predeclared constants so a
# caller cannot weaken them after seeing release-check outcomes.
SELECTION_GATE_VERSION = "c12-selection-gate-1"
SELECTION_PRECLARATION_VERSION = "c12-selection-predeclaration-1"
FIT_MANIFEST_VERSION = "c12-fit-manifest-1"
GATE_VERSION = "c12-release-gate-1"
SELECTION_SPLIT_RATIOS = (.58, .78)
SELECTION_POLICY = {
    "countStatSelection": (
        "development block only; CRPS must improve by >0.2% vs no-count "
        "baseline; rare stl/blk also require non-worsening hit-rate Brier"),
    "combinedCountArm": (
        "development block only; combined count arm must have CRPS <= and "
        "thresholdBrier <= no-count selection configuration"),
    "matchupWeight": (
        "development block only; proposed matchup/historicalWeight must "
        "improve CRPS by >=0.2% vs base"),
    "cdfCalibration": (
        "fixed earlier split: map fit on training labels only, assessed on "
        "development cases; no development-label leakage in predictions"),
    "thresholds": (
        "played-game actual FPTS quantiles .50/.75/.85/.90 from training "
        "dates only"),
    "releaseGate": (
        "single prespecified component gate evaluated once on frozen "
        "candidate and reference predictions on the later matched cases"),
    "fallback": (
        "existing default prior configuration (no count channels, no "
        "matchup, historicalWeight 0, no CDF calibration)"),
}
METRIC_GRID = {
    "thresholdQuantiles": list(SCORE_GRID_QUANTILES),
    "primary": ["crps", "thresholdBrier"],
    "diagnostic": ["medianMae", "iqrCoverage", "iqrMeanWidth"],
    "beatOddsThresholdSource": "training-only scoreThresholds",
}
GATE_TOLERANCES = {
    "countChannels": {
        "crpsRatio": 1.0,
        "rareBrierRatio": 1.0,
        "rule": "existing count-stat holdout rule: CRPS <= baseline and rare stl/blk Brier <= baseline",
    },
    "combinedCountArm": {
        "referenceCrpsRatio": 1.0,
        "referenceThresholdBrierRatio": 1.0,
        "rule": "existing combined count gate: candidate CRPS <= reference and thresholdBrier <= reference",
    },
    "matchupWeight": {
        "referenceCrpsRatio": 1.01,
        "referenceThresholdBrierRatio": 1.05,
        "rule": "existing fit matchup/weight gate: 1.01 CRPS and 1.05 thresholdBrier tolerance vs default reference",
    },
    "cdfCalibration": {
        "uncalibratedCrpsRatio": 1.02,
        "iqrCoverageCloserToHalf": True,
        "rule": "existing fit calibration gate: calibrated CRPS <= 1.02 * uncalibrated and |IQR coverage - 0.5| non-worsening",
    },
}
SAMPLE_MINIMA = {
    "training": MIN_TRAIN,
    "development": MIN_HOLDOUT,
    "releaseCheck": MIN_HOLDOUT,
}


def score_thresholds(scores, quantiles=SCORE_GRID_QUANTILES):
    """League-scaled threshold candidates from strictly earlier outcomes."""
    values = np.asarray([float(value) for value in scores], dtype=float)
    if not len(values):
        return []
    thresholds = []
    for quantile in quantiles:
        threshold = round(float(np.quantile(values, quantile)), 2)
        if not thresholds or threshold != thresholds[-1]:
            thresholds.append(threshold)
    return thresholds


@dataclass(frozen=True)
class Case:
    day: str
    pid: str
    game: str
    actual: float
    base: np.ndarray
    matchup: np.ndarray | None
    empirical: np.ndarray
    pit_jitter: float
    count_trials: dict
    provenance: dict | None = None
    label: dict | None = None


class CaseList(list):
    """List of released-compatible cases with separately reported diagnostics."""

    def __init__(self, iterable=(), **attributes):
        super().__init__(iterable)
        self.__dict__.update(attributes)


def seed_for(text):
    return int(hashlib.sha256(text.encode()).hexdigest()[:16], 16)


def _row_known(item, origin_dt):
    known = replay_origin._optional_timestamp(
        item.get("_known_from", item.get("known_from", item.get("knownFrom"))))
    if known is not None and known > origin_dt:
        return False
    stop = replay_origin._optional_timestamp(
        item.get("_known_until", item.get("known_until", item.get("knownUntil"))))
    if stop is not None and stop <= origin_dt:
        return False
    return True


# ---------------------------------------------------------------------------
# Shared target-label timing, revision and scoring-evidence contract


def _strip_label_meta(row):
    if not isinstance(row, dict):
        return {}
    return {key: value for key, value in row.items()
            if key not in _LABEL_META_KEYS}


def _parse_label_timestamp(value):
    if value is None or (isinstance(value, str) and not value.strip()):
        return None
    if isinstance(value, datetime):
        dt = value
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=timezone.utc)
        return dt.astimezone(timezone.utc)
    try:
        if replay_origin._is_date_only_cutoff(value):
            resolved = replay_origin.resolve_cutoff(value, label="timestamp")
            return replay_origin.parse_timestamp(resolved["boundary"])
        return replay_origin.parse_timestamp(value)
    except (TypeError, ValueError):
        return None


def _row_availability(row, *, known_from=_UNSET, known_until=_UNSET,
                      legacy_blank=_UNSET):
    """Describe when a source revision was actually available.

    Blank legacy ``known_from`` is never backdated to the game date or treated
    as a recorded observation.  Date-only availability is conservatively the
    last representable instant of that UTC day and remains diagnostic.
    """
    raw_known = (known_from if known_from is not _UNSET else
                 row.get("_known_from", row.get("known_from",
                                                 row.get("knownFrom"))))
    if isinstance(raw_known, datetime):
        raw_known = raw_known.astimezone(timezone.utc).isoformat()
    raw_until = (known_until if known_until is not _UNSET else
                 row.get("_known_until", row.get("known_until",
                                                 row.get("knownUntil"))))
    if isinstance(raw_until, datetime):
        raw_until = raw_until.astimezone(timezone.utc).isoformat()
    force_blank = legacy_blank is True
    blank = bool(force_blank or raw_known is None
                 or (isinstance(raw_known, str) and not raw_known.strip()))
    known_until_value = None
    if raw_until is not None and not (
            isinstance(raw_until, str) and not raw_until.strip()):
        if replay_origin._is_date_only_cutoff(raw_until):
            resolved_until = replay_origin.resolve_cutoff(
                raw_until, label="label known_until")
            known_until_value = resolved_until["boundary"]
        else:
            try:
                known_until_value = replay_origin.canonical_timestamp(
                    raw_until, label="label known_until")
            except (TypeError, ValueError):
                known_until_value = None
    result = {
        "rawKnownFrom": None if blank else str(raw_known),
        "rawKnownUntil": None if raw_until in (None, "") else str(raw_until),
        "availableAt": None,
        "knownFrom": None,
        "knownUntil": known_until_value,
        "dateOnly": False,
        "evidenceQuality": "blank",
        "authoritative": False,
        "diagnosticOnly": True,
        "approximationLabels": ["LEGACY_BLANK_KNOWN_FROM"],
    }
    if blank:
        return result
    if replay_origin._is_date_only_cutoff(raw_known):
        resolved = replay_origin.resolve_cutoff(raw_known,
                                                label="label known_from")
        result.update({
            "availableAt": resolved["latestAllowedInputAvailability"],
            "knownFrom": resolved["latestAllowedInputAvailability"],
            "dateOnly": True,
            "evidenceQuality": "date_level_approximation",
            "approximationLabels": [
                "DATE_LEVEL_AVAILABILITY_APPROXIMATION",
                "DIAGNOSTIC_COHORT_ONLY",
            ],
        })
        return result
    try:
        canonical = replay_origin.canonical_timestamp(
            raw_known, label="label known_from")
    except (TypeError, ValueError):
        result.update({
            "evidenceQuality": "invalid",
            "approximationLabels": ["INVALID_LABEL_KNOWN_FROM"],
        })
        return result
    result.update({
        "availableAt": canonical,
        "knownFrom": canonical,
        "dateOnly": False,
        "evidenceQuality": "recorded_observation",
        "authoritative": True,
        "diagnosticOnly": False,
        "approximationLabels": [],
    })
    return result


def _derive_revision_identity(source, game, player, target_date,
                              known_from_raw, known_until_raw, body_sha):
    payload = {
        "source": str(source),
        "game": str(game),
        "player": str(player),
        "targetDate": str(target_date)[:10],
        "knownFrom": (None if known_from_raw in (None, "")
                      else str(known_from_raw)),
        "knownUntil": (None if known_until_raw in (None, "")
                       else str(known_until_raw)),
        "bodySha256": str(body_sha),
    }
    return f"{source}:{replay_origin.canonical_sha256(payload)}"


def _descriptor_from_row(row, *, source=None, record_known_from=_UNSET,
                         record_known_until=_UNSET, record_legacy_blank=_UNSET,
                         record_current=None, record_body_sha=None,
                         record_revision_id=None, default_player=None,
                         default_game=None, default_date=None):
    if not isinstance(row, dict):
        return None
    body = _strip_label_meta(row)
    game = str(row.get("game") or row.get("gameId") or default_game or "")
    player = str(row.get("player") or row.get("playerId")
                 or default_player or "")
    target_date = str(row.get("date") or row.get("targetDate")
                      or default_date or "")[:10]
    if not game or not player or not target_date:
        return None
    availability = _row_availability(
        row, known_from=record_known_from, known_until=record_known_until,
        legacy_blank=record_legacy_blank)
    if record_current is not None:
        current_value = record_current
    elif "_current" in row or "current" in row:
        current_value = row.get("_current", row.get("current"))
    else:
        current_value = not bool(
            row.get("_known_until", row.get("known_until",
                                           row.get("knownUntil"))))
    source_table = str(
        source or row.get("sourceTable") or row.get("revisionSource")
        or ("appearances" if current_value else "appearance_revisions"))
    body_sha = (record_body_sha or row.get("bodySha256")
                or row.get("body_sha256")
                or replay_origin.canonical_sha256(body))
    revision_id = (
        record_revision_id or row.get("revisionId") or row.get("revision_id")
        or _derive_revision_identity(
            source_table, game, player, target_date,
            availability.get("rawKnownFrom"),
            availability.get("rawKnownUntil"), body_sha))
    return {
        "game": game,
        "player": player,
        "targetDate": target_date,
        "source": source_table,
        "current": bool(current_value),
        "revisionId": str(revision_id),
        "bodySha256": str(body_sha),
        "body": body,
        "availability": availability,
        "knownUntil": availability.get("knownUntil"),
    }


def _label_revision_sort_key(descriptor):
    availability = descriptor.get("availability") or {}
    available = _parse_label_timestamp(availability.get("availableAt"))
    if available is None:
        available = datetime.min.replace(tzinfo=timezone.utc)
    return (
        available,
        1 if descriptor.get("current") else 0,
        1 if descriptor.get("source") == "appearances" else 0,
        str(descriptor.get("revisionId") or ""),
    )


def _resolve_revision_descriptors(descriptors, cutoff_meta, target_date):
    """Resolve the actual outcome revision known by the fit cutoff.

    Later corrections unknown at the cutoff are excluded while a retained
    earlier revision remains eligible.  A superseded/expired revision with no
    other eligible version is explicitly unavailable.
    """
    descriptors = [item for item in (descriptors or ()) if item]
    allowed_dt = replay_origin.parse_timestamp(
        cutoff_meta["latestAllowedInputAvailability"])
    target_day = str(target_date)[:10]
    cutoff_date_only = bool(cutoff_meta["dateOnly"])
    cutoff_latest_day = str(cutoff_meta["latestIncludedDate"])
    cutoff_boundary_day = str(cutoff_meta["boundaryDate"])
    eligible_explicit = []
    eligible_diagnostic = []
    future_ids = []
    superseded_ids = []
    diagnostic_ids = []
    legacy_excluded = []
    for descriptor in descriptors:
        availability = descriptor.get("availability") or {}
        revision_id = descriptor.get("revisionId")
        available_dt = _parse_label_timestamp(availability.get("availableAt"))
        known_until_dt = _parse_label_timestamp(descriptor.get("knownUntil"))
        if known_until_dt is not None and known_until_dt <= allowed_dt:
            superseded_ids.append(revision_id)
            continue
        if availability.get("authoritative") and available_dt is not None:
            if available_dt > allowed_dt:
                future_ids.append(revision_id)
                continue
            eligible_explicit.append(descriptor)
            continue
        if availability.get("dateOnly") and available_dt is not None:
            if available_dt > allowed_dt:
                future_ids.append(revision_id)
                continue
            eligible_diagnostic.append(descriptor)
            diagnostic_ids.append(revision_id)
            continue
        if (availability.get("evidenceQuality") in {"blank", "unknown"}
                or availability.get("rawKnownFrom") in (None, "")):
            if cutoff_date_only:
                legacy_eligible = target_day <= cutoff_latest_day
            else:
                legacy_eligible = target_day < cutoff_boundary_day
            if not legacy_eligible:
                legacy_excluded.append(revision_id)
                continue
            eligible_diagnostic.append(descriptor)
            diagnostic_ids.append(revision_id)
            continue
        legacy_excluded.append(revision_id)

    selected = None
    basis = "none"
    if eligible_explicit:
        selected = max(eligible_explicit, key=_label_revision_sort_key)
        basis = "recorded_observation"
    elif eligible_diagnostic:
        selected = max(eligible_diagnostic, key=_label_revision_sort_key)
        basis = ("date_level_approximation"
                 if selected["availability"].get("dateOnly")
                 else "legacy_blank_known_from")

    if selected is not None:
        status = "resolved"
    elif superseded_ids and not future_ids:
        status = "expired_unavailable"
    elif superseded_ids and future_ids:
        # A gap between an expired earlier revision and a correction not yet
        # known at the cutoff is an explicitly unavailable historical revision.
        status = "expired_unavailable"
    elif future_ids:
        status = "future_unknown"
    elif legacy_excluded:
        status = "legacy_blank_not_eligible"
    else:
        status = "missing_final"

    selected_availability = (selected.get("availability") or {}
                             if selected is not None else {})
    resolution = {
        "status": status,
        "selectedRevisionId": (selected.get("revisionId")
                               if selected is not None else None),
        "selectedRevisionHash": (selected.get("bodySha256")
                                 if selected is not None else None),
        "selectedRevisionSource": (selected.get("source")
                                   if selected is not None else None),
        "selectionBasis": basis,
        "labelAvailableAt": (selected_availability.get("availableAt")
                             if selected is not None else None),
        "labelKnownUntil": selected.get("knownUntil") if selected else None,
        "labelAvailabilityQuality": (
            selected_availability.get("evidenceQuality")
            if selected is not None else None),
        "labelAvailabilityAuthoritative": bool(
            selected_availability.get("authoritative")
            if selected is not None else False),
        "labelAvailabilityDateOnly": bool(
            selected_availability.get("dateOnly")
            if selected is not None else False),
        "candidateCount": len(descriptors),
        "eligibleRevisionIds": sorted({
            item.get("revisionId") for item in eligible_explicit
        } | {
            item.get("revisionId") for item in eligible_diagnostic
        }),
        "excludedFutureRevisionIds": sorted(
            {str(item) for item in future_ids if item is not None}),
        "excludedSupersededRevisionIds": sorted(
            {str(item) for item in superseded_ids if item is not None}),
        "excludedLegacyBlankRevisionIds": sorted(
            {str(item) for item in legacy_excluded if item is not None}),
        "diagnosticCandidateRevisionIds": sorted(
            {str(item) for item in diagnostic_ids if item is not None}),
        "futureBeyondFitCutoff": bool(future_ids) and selected is None,
        "laterCorrectionExcluded": bool(future_ids),
        "preservesEarlierRevision": bool(selected is not None and future_ids),
        "expiredRevisionUnavailable": status == "expired_unavailable",
        "missingFinal": status == "missing_final",
        "legacyBlankNotEligible": status == "legacy_blank_not_eligible",
        "approximationLabels": (
            list(selected_availability.get("approximationLabels") or [])
            if selected is not None else []),
    }
    return selected, resolution


def _normalize_fit_cutoff(through, fit_information_cutoff=None,
                          fit_cutoff_source=None):
    if fit_information_cutoff is None or (
            isinstance(fit_information_cutoff, str)
            and not fit_information_cutoff.strip()):
        raw = through
        source = fit_cutoff_source or "legacy_through_date_only"
        explicit = False
    else:
        raw = fit_information_cutoff
        source = fit_cutoff_source or "explicit_fit_information_cutoff"
        explicit = True
    resolved = replay_origin.resolve_cutoff(
        raw, label="fit_information_cutoff")
    authoritative = bool(explicit and not resolved["dateOnly"])
    return {
        "raw": resolved["raw"],
        "value": resolved["value"],
        "boundary": resolved["boundary"],
        "boundaryDate": resolved["boundaryDate"],
        "semantics": resolved["semantics"],
        "dateOnly": bool(resolved["dateOnly"]),
        "latestIncludedDate": resolved["latestIncludedDate"],
        "latestAllowedInputAvailability": (
            resolved["latestAllowedInputAvailability"]),
        "source": source,
        "explicit": explicit,
        "authoritativeCutoff": authoritative,
        "approximationLabels": (
            [] if authoritative else (
                ["LEGACY_DATE_ONLY_FIT_CUTOFF"]
                if resolved["dateOnly"]
                else ["LEGACY_IMPLICIT_DIAGNOSTIC_CUTOFF"])),
        "cutoffContractVersion": replay_origin.CUTOFF_CONTRACT_VERSION,
    }


def _normalize_completion_result(raw, *, as_of=None, source=None):
    base = {
        "checked": False,
        "present": False,
        "verifiedFinal": None,
        "blocksScoring": False,
        "reason": None,
        "finalKnownFrom": None,
        "finalSource": None,
        "finalRevision": None,
        "coverageStatus": None,
        "playerCoverage": None,
        "legacy": None,
        "knownAtCutoff": None,
        "futureKnown": None,
        "completionSource": source,
        "asOf": as_of,
    }
    if raw is None:
        return base
    if isinstance(raw, bool):
        base.update({
            "checked": True, "present": True, "verifiedFinal": bool(raw),
            "blocksScoring": not bool(raw),
            "reason": (None if raw else "FINAL_COMPLETION_NOT_VERIFIED"),
        })
        return base
    if isinstance(raw, dict):
        result = dict(base)
        result.update(copy.deepcopy(raw))
        blocks = bool(result.get("blocksScoring"))
        checked = bool(result.get("checked", True))
        present = bool(result.get("present", True))
        verified = result.get("verifiedFinal")
        legacy = result.get("legacy")
        if (not blocks and checked and present
                and verified is False and not legacy):
            blocks = True
        result["checked"] = checked
        result["present"] = present
        result["blocksScoring"] = blocks
        if result.get("reason") is None and blocks:
            result["reason"] = "FINAL_COMPLETION_NOT_VERIFIED"
        result["completionSource"] = result.get("completionSource") or source
        result["asOf"] = result.get("asOf") or as_of
        return result
    base.update({
        "checked": False, "reason": "INVALID_COMPLETION_CHECK_RESULT",
        "completionSource": source,
    })
    return base


def _compact_label_record(label):
    if not isinstance(label, dict):
        return None
    keys = (
        "labelContractVersion", "caseId", "gameId", "playerId",
        "targetDate", "predictionOrigin", "scoringVersion", "modelVersion",
        "labelStatus", "labelEligibility", "labelAvailableAt",
        "labelRevisionId", "labelRevisionHash", "labelRevisionSource",
        "labelValue", "authoritativeFpts", "provisionalFpts", "computedFpts",
        "authoritative", "diagnosticOnly", "provisional", "pending",
        "excludedNonappearance", "resultState", "gradeAvailability",
        "scoringEvidenceStatus", "scoringReason", "reasons",
        "approximationLabels",
    )
    return {key: copy.deepcopy(label.get(key)) for key in keys if key in label}


class _TargetLabelResolver:
    """Resolve actual outcome revisions known at ``fitInformationCutoff``."""

    def __init__(self, label_source, histories, *, cutoff_meta, scoring,
                 scoring_version_value, model_version, completion_check=None):
        self.label_source = label_source
        self.cutoff_meta = cutoff_meta
        self.scoring = scoring
        self.scoring_version = scoring_version_value
        self.model_version = model_version
        self.completion_check = completion_check
        self._db = None
        self._revision_resolver = None
        self._outcome_store = None
        self._db_cache = {}
        self._row_index_cache = None
        self._row_index_source = None
        self._history_rows = histories
        source = label_source
        if isinstance(source, sqlite3.Connection) or (
                source is not None and hasattr(source, "execute")
                and not hasattr(source, "resolve_as_of")
                and not hasattr(source, "appearance_records")):
            self._db = source
            self.source_kind = "database_label_source"
        elif source is not None and hasattr(source, "resolve_as_of"):
            self._outcome_store = source
            self.source_kind = "outcome_revision_store"
        elif source is not None and hasattr(source, "appearance_records"):
            if getattr(source, "db", None) is not None:
                self._db = source.db
                self.source_kind = "database_label_source"
            else:
                self._row_index_source = source
                self.source_kind = "evidence_index_records"
        elif source is not None:
            self._row_index_source = source
            self.source_kind = "supplied_label_rows"
        elif source is None and histories is not None:
            self._row_index_source = histories
            self.source_kind = "histories_actual_revisions"
        else:
            self.source_kind = "missing_label_source"

    # -- source helpers -------------------------------------------------
    def _db_resolver(self):
        if self._revision_resolver is None:
            self._revision_resolver = revision_store.RevisionResolver(
                self._db, kinds=(revision_store.APPEARANCE,))
        return self._revision_resolver

    def _build_row_index_from_histories(self):
        index = defaultdict(list)
        for pid, rows in (self._history_rows or {}).items():
            for row in rows or ():
                if not isinstance(row, dict):
                    continue
                descriptor = _descriptor_from_row(
                    row, default_player=str(pid),
                    default_game=str(row.get("game")),
                    default_date=str(row.get("date", ""))[:10])
                if descriptor is not None:
                    key = (descriptor["targetDate"], descriptor["game"],
                           descriptor["player"])
                    index[key].append(descriptor)
        return index

    def _build_row_index_from_source(self, source):
        index = defaultdict(list)
        if hasattr(source, "appearance_records"):
            for record in source.appearance_records or ():
                row = dict(record.get("row") or {})
                known_from = record.get("knownFrom")
                if known_from is None:
                    known_from = record.get("knownFromRaw")
                if isinstance(known_from, datetime):
                    known_from = known_from.astimezone(
                        timezone.utc).isoformat()
                known_until = record.get("knownUntil")
                if known_until is None:
                    known_until = record.get("knownUntilRaw")
                if isinstance(known_until, datetime):
                    known_until = known_until.astimezone(
                        timezone.utc).isoformat()
                descriptor = _descriptor_from_row(
                    row, source=record.get("sourceTable"),
                    record_known_from=(known_from if known_from not in (None, "")
                                       else _UNSET),
                    record_known_until=(known_until
                                        if known_until not in (None, "")
                                        else _UNSET),
                    record_current=record.get("current"),
                    record_body_sha=(record.get("bodySha256")
                                     or record.get("digest")),
                    record_revision_id=record.get("revisionId"),
                    default_player=str(record.get("player", row.get("player", ""))),
                    default_game=str(record.get("game", row.get("game", ""))),
                    default_date=str(record.get("date", row.get("date", ""))[:10]))
                if descriptor is not None:
                    index[(descriptor["targetDate"], descriptor["game"],
                           descriptor["player"])].append(descriptor)
            return index
        raw_rows = []
        if isinstance(source, dict):
            if "appearances" in source or "appearance_revisions" in source:
                for row in source.get("appearances") or ():
                    raw_rows.append((row, "appearances",
                                     bool(row.get("current",
                                                  row.get("_current", True)))))
                for row in source.get("appearance_revisions") or ():
                    raw_rows.append((row, "appearance_revisions", False))
            elif "rows" in source:
                raw_rows.extend((row, None, None)
                                for row in source.get("rows") or ())
            else:
                raw_rows.append((source, None, None))
        elif isinstance(source, (list, tuple)):
            raw_rows.extend((row, None, None) for row in source)
        for row, source_table, current in raw_rows:
            if not isinstance(row, dict):
                continue
            descriptor = _descriptor_from_row(
                row, source=source_table, record_current=current)
            if descriptor is not None:
                index[(descriptor["targetDate"], descriptor["game"],
                       descriptor["player"])].append(descriptor)
        return index

    def _load_row_index(self):
        if self._row_index_cache is None:
            source = self._row_index_source
            if source is not None:
                if isinstance(source, dict):
                    use_source = any(
                        key in source for key in (
                            "rows", "appearances", "appearance_revisions",
                            "game", "player", "gameId", "playerId"))
                else:
                    use_source = True
            else:
                use_source = False
            if use_source:
                self._row_index_cache = self._build_row_index_from_source(
                    self._row_index_source)
            else:
                self._row_index_cache = self._build_row_index_from_histories()
        return self._row_index_cache

    def _resolve_completion(self, game, player):
        as_of = self.cutoff_meta["latestAllowedInputAvailability"]
        if self.completion_check is not None:
            try:
                raw = self.completion_check(game, player, as_of)
            except TypeError:
                try:
                    raw = self.completion_check(game, player)
                except Exception as error:  # pragma: no cover - defensive
                    raw = {"checked": False,
                           "reason": f"COMPLETION_CHECK_ERROR:{type(error).__name__}"}
            except Exception as error:  # pragma: no cover - defensive
                raw = {"checked": False,
                       "reason": f"COMPLETION_CHECK_ERROR:{type(error).__name__}"}
            return _normalize_completion_result(
                raw, as_of=as_of, source="supplied_completion_check")
        if self._db is not None:
            try:
                from . import final_resolution
                raw = final_resolution.final_completion_at(
                    self._db, game, player, as_of)
                return _normalize_completion_result(
                    raw, as_of=as_of, source="final_resolution.final_completion_at")
            except Exception as error:  # pragma: no cover - defensive
                return _normalize_completion_result(
                    {"checked": False,
                     "reason": f"COMPLETION_CHECK_ERROR:{type(error).__name__}"},
                    as_of=as_of, source="final_resolution.final_completion_at")
        return _normalize_completion_result(
            None, as_of=as_of, source="not_available_in_memory_label_source")

    # -- resolution paths ----------------------------------------------
    def _resolve_from_database(self, game, player, target_date):
        cache_key = (target_date, game, player)
        if cache_key in self._db_cache:
            return self._db_cache[cache_key]
        from . import final_resolution
        allowed = self.cutoff_meta["latestAllowedInputAvailability"]
        resolver = self._db_resolver()
        resolved = final_resolution.resolve_appearance_at(
            self._db, [game], player, allowed, resolver=resolver)
        history_entries = []
        try:
            history_entries = resolver.history(
                revision_store.APPEARANCE, game, player)
        except Exception:  # pragma: no cover - defensive
            history_entries = []
        future_ids = []
        superseded_ids = []
        legacy_ids = []
        allowed_dt = replay_origin.parse_timestamp(allowed)
        for entry in history_entries:
            rid = entry.get("revisionId")
            known_from = _parse_label_timestamp(entry.get("knownFrom"))
            known_until = _parse_label_timestamp(entry.get("knownUntil"))
            if known_from is not None and known_from > allowed_dt:
                future_ids.append(rid)
            elif known_until is not None and known_until <= allowed_dt:
                superseded_ids.append(rid)
            if entry.get("legacyBlank") or not entry.get("knownFrom"):
                legacy_ids.append(rid)
        expired_history = list(resolved.get("expiredHistory") or [])
        expired_ids = [entry.get("bodySha256") or entry.get("knownFrom")
                       for entry in expired_history
                       if isinstance(entry, dict)]
        selected = None
        resolution = None
        if resolved.get("status") == "available":
            selected = _descriptor_from_row(
                resolved.get("appearance") or {},
                source=resolved.get("source") or "appearances",
                record_known_from=(resolved.get("knownFrom")
                                   if resolved.get("knownFrom") is not None
                                   else _UNSET),
                record_known_until=(resolved.get("knownUntil")
                                    if resolved.get("knownUntil") is not None
                                    else _UNSET),
                record_legacy_blank=bool(resolved.get("legacyBlank", False)),
                record_current=bool(resolved.get("current", False)),
                record_body_sha=resolved.get("bodySha256"),
                record_revision_id=resolved.get("revisionId"),
                default_player=str(player), default_game=str(game),
                default_date=str(resolved.get("date") or target_date)[:10])
            if selected is not None:
                availability = selected["availability"]
                available_dt = _parse_label_timestamp(
                    availability.get("availableAt"))
                allowed_dt = replay_origin.parse_timestamp(allowed)
                target_day = str(target_date)[:10]
                legacy_blank_ok = True
                if availability.get("evidenceQuality") in {"blank", "invalid"}:
                    if self.cutoff_meta["dateOnly"]:
                        legacy_blank_ok = (
                            target_day <= self.cutoff_meta["latestIncludedDate"])
                    else:
                        legacy_blank_ok = (
                            target_day < self.cutoff_meta["boundaryDate"])
                if (available_dt is not None and available_dt > allowed_dt
                        and not availability.get("evidenceQuality") == "blank"):
                    selected = None
                    future_ids.append(
                        resolved.get("revisionId")
                        or resolved.get("bodySha256"))
                elif not legacy_blank_ok:
                    selected = None
                    legacy_ids.append(
                        resolved.get("revisionId")
                        or resolved.get("bodySha256"))
            if selected is not None:
                availability = selected["availability"]
                basis = ("recorded_observation"
                         if availability.get("authoritative")
                         else ("date_level_approximation"
                               if availability.get("dateOnly")
                               else "legacy_blank_known_from"))
                resolution = {
                    "status": "resolved",
                    "selectedRevisionId": selected.get("revisionId"),
                    "selectedRevisionHash": selected.get("bodySha256"),
                    "selectedRevisionSource": selected.get("source"),
                    "selectionBasis": basis,
                    "labelAvailableAt": availability.get("availableAt"),
                    "labelKnownUntil": selected.get("knownUntil"),
                    "labelAvailabilityQuality": availability.get(
                        "evidenceQuality"),
                    "labelAvailabilityAuthoritative": bool(
                        availability.get("authoritative")),
                    "labelAvailabilityDateOnly": bool(
                        availability.get("dateOnly")),
                    "candidateCount": len(history_entries) or 1,
                    "eligibleRevisionIds": [selected.get("revisionId")],
                    "excludedFutureRevisionIds": sorted(
                        {str(item) for item in future_ids if item is not None}),
                    "excludedSupersededRevisionIds": sorted(
                        {str(item) for item in superseded_ids
                         if item is not None}),
                    "excludedLegacyBlankRevisionIds": sorted(
                        {str(item) for item in legacy_ids
                         if item is not None
                         and item != selected.get("revisionId")}),
                    "diagnosticCandidateRevisionIds": (
                        [selected.get("revisionId")]
                        if not availability.get("authoritative") else []),
                    "futureBeyondFitCutoff": False,
                    "laterCorrectionExcluded": bool(future_ids),
                    "preservesEarlierRevision": bool(future_ids),
                    "expiredRevisionUnavailable": False,
                    "missingFinal": False,
                    "legacyBlankNotEligible": False,
                    "approximationLabels": list(
                        availability.get("approximationLabels") or []),
                }
        if selected is None:
            resolution_status = (resolved.get("resolutionStatus")
                                 or resolved.get("status"))
            reason = resolved.get("resolutionReason")
            if resolved.get("status") == "corrupt" or resolution_status == "corrupt":
                status = "corrupt_unavailable"
            elif resolved.get("futureUnknown") or reason in {
                    revision_store.REASON_FIRST_KNOWN_AFTER_CUTOFF}:
                status = "future_unknown"
            elif (resolved.get("expired") or expired_ids
                  or resolution_status == revision_store.STATUS_EXPIRED
                  or reason == revision_store.REASON_HISTORICAL_REVISION_EXPIRED):
                status = "expired_unavailable"
            elif future_ids and not superseded_ids:
                status = "future_unknown"
            elif superseded_ids and not future_ids:
                status = "expired_unavailable"
            elif legacy_ids:
                status = "legacy_blank_not_eligible"
            else:
                status = "missing_final"
            resolution = {
                "status": status,
                "selectedRevisionId": None,
                "selectedRevisionHash": None,
                "selectedRevisionSource": None,
                "selectionBasis": "none",
                "labelAvailableAt": None,
                "labelKnownUntil": None,
                "labelAvailabilityQuality": None,
                "labelAvailabilityAuthoritative": False,
                "labelAvailabilityDateOnly": False,
                "candidateCount": len(history_entries) or len(expired_history),
                "eligibleRevisionIds": [],
                "excludedFutureRevisionIds": sorted(
                    {str(item) for item in future_ids if item is not None}),
                "excludedSupersededRevisionIds": sorted(
                    {str(item) for item in superseded_ids
                     if item is not None}),
                "excludedLegacyBlankRevisionIds": sorted(
                    {str(item) for item in legacy_ids
                     if item is not None}),
                "diagnosticCandidateRevisionIds": [],
                "futureBeyondFitCutoff": status == "future_unknown",
                "laterCorrectionExcluded": bool(future_ids),
                "preservesEarlierRevision": False,
                "expiredRevisionUnavailable": status == "expired_unavailable",
                "missingFinal": status == "missing_final",
                "legacyBlankNotEligible": status == "legacy_blank_not_eligible",
                "reason": reason,
                "expiredRevisionIds": sorted(
                    {str(item) for item in expired_ids if item is not None}),
                "approximationLabels": [],
            }
        completion = self._resolve_completion(game, player)
        result = (selected, resolution, completion)
        self._db_cache[cache_key] = result
        return result

    def _resolve_from_outcome_store(self, game, player, target_date):
        store = self._outcome_store
        cutoff_input = self.cutoff_meta["value"]
        try:
            resolved = store.resolve_as_of(
                game, player, target_date, cutoff_input,
                include_diagnostic=True, require_authoritative=False)
        except TypeError:
            resolved = store.resolve_as_of(
                game, player, target_date, cutoff_input)
        selected = None
        resolution = None
        if resolved.get("status") == "resolved" and resolved.get("outcome"):
            outcome = resolved["outcome"]
            selected_summary = resolved.get("selectedRevision") or {}
            outcome_availability = {
                "availableAt": outcome.get("revisionAvailableAt"),
                "dateOnly": bool(
                    (outcome.get("revisionProvenance") or {}).get("dateOnly")),
                "evidenceQuality": (
                    (outcome.get("revisionProvenance") or {}).get(
                        "evidenceQuality")),
                "authoritative": bool(outcome.get("authoritative")),
                "diagnosticOnly": bool(outcome.get("diagnosticOnly")),
                "approximationLabels": list(
                    outcome.get("approximationLabels") or []),
                "rawKnownFrom": outcome.get("revisionKnownFrom"),
                "rawKnownUntil": (selected_summary.get("knownUntil")
                                  or outcome.get("revisionKnownUntil")),
                "knownUntil": selected_summary.get("knownUntil"),
                "knownFrom": outcome.get("revisionAvailableAt"),
            }
            selected = {
                "game": game, "player": player,
                "targetDate": str(target_date)[:10],
                "source": outcome.get("revisionSource")
                or selected_summary.get("source") or "appearance_revisions",
                "current": bool(selected_summary.get("current", False)),
                "revisionId": (outcome.get("revisionId")
                               or selected_summary.get("revisionId")),
                "bodySha256": (selected_summary.get("bodySha256")
                               or outcome.get("revisionProvenance", {}).get(
                                   "bodySha256")),
                "body": outcome,
                "availability": outcome_availability,
                "knownUntil": outcome_availability.get("knownUntil"),
                "outcomeRecord": True,
            }
            basis = ("recorded_observation"
                     if outcome_availability.get("authoritative")
                     else ("date_level_approximation"
                           if outcome_availability.get("dateOnly")
                           else "legacy_blank_known_from"))
            resolution = {
                "status": "resolved",
                "selectedRevisionId": selected.get("revisionId"),
                "selectedRevisionHash": selected.get("bodySha256"),
                "selectedRevisionSource": selected.get("source"),
                "selectionBasis": basis,
                "labelAvailableAt": outcome_availability.get("availableAt"),
                "labelKnownUntil": outcome_availability.get("knownUntil"),
                "labelAvailabilityQuality": outcome_availability.get(
                    "evidenceQuality"),
                "labelAvailabilityAuthoritative": bool(
                    outcome_availability.get("authoritative")),
                "labelAvailabilityDateOnly": bool(
                    outcome_availability.get("dateOnly")),
                "candidateCount": resolved.get("candidateCount", 0),
                "eligibleRevisionIds": list(
                    resolved.get("eligibleRevisionIds") or []),
                "excludedFutureRevisionIds": list(
                    resolved.get("excludedFutureRevisionIds") or []),
                "excludedSupersededRevisionIds": list(
                    resolved.get("excludedSupersededRevisionIds") or []),
                "excludedLegacyBlankRevisionIds": list(
                    resolved.get("excludedNonAuthoritativeRevisionIds") or []),
                "diagnosticCandidateRevisionIds": list(
                    resolved.get("diagnosticCandidateRevisionIds") or []),
                "futureBeyondFitCutoff": False,
                "laterCorrectionExcluded": bool(
                    resolved.get("laterCorrectionExcluded")),
                "preservesEarlierRevision": bool(
                    resolved.get("laterCorrectionExcluded")),
                "expiredRevisionUnavailable": False,
                "missingFinal": False,
                "legacyBlankNotEligible": False,
                "approximationLabels": list(
                    outcome_availability.get("approximationLabels") or []),
            }
        else:
            future_ids = list(resolved.get("excludedFutureRevisionIds") or [])
            superseded = list(resolved.get("excludedSupersededRevisionIds") or [])
            if future_ids and not superseded:
                status = "future_unknown"
            elif superseded and not future_ids:
                status = "expired_unavailable"
            elif resolved.get("laterCorrectionExcluded") and superseded:
                status = "expired_unavailable"
            else:
                status = "missing_final"
            resolution = {
                "status": status,
                "selectedRevisionId": None, "selectedRevisionHash": None,
                "selectedRevisionSource": None, "selectionBasis": "none",
                "labelAvailableAt": None, "labelKnownUntil": None,
                "labelAvailabilityQuality": None,
                "labelAvailabilityAuthoritative": False,
                "labelAvailabilityDateOnly": False,
                "candidateCount": resolved.get("candidateCount", 0),
                "eligibleRevisionIds": list(
                    resolved.get("eligibleRevisionIds") or []),
                "excludedFutureRevisionIds": sorted(future_ids),
                "excludedSupersededRevisionIds": sorted(superseded),
                "excludedLegacyBlankRevisionIds": list(
                    resolved.get("excludedNonAuthoritativeRevisionIds") or []),
                "diagnosticCandidateRevisionIds": [],
                "futureBeyondFitCutoff": status == "future_unknown",
                "laterCorrectionExcluded": bool(future_ids),
                "preservesEarlierRevision": False,
                "expiredRevisionUnavailable": status == "expired_unavailable",
                "missingFinal": status == "missing_final",
                "legacyBlankNotEligible": False,
                "reason": resolved.get("status"),
                "approximationLabels": [],
            }
        completion = self._resolve_completion(game, player)
        return selected, resolution, completion

    def resolve(self, *, case_meta, opportunity=None):
        target_day = case_meta["targetDate"]
        game = case_meta["gameId"]
        player = case_meta["playerId"]
        preclassified = None
        if self._db is not None:
            selected, resolution, completion = self._resolve_from_database(
                game, player, target_day)
        elif self._outcome_store is not None:
            selected, resolution, completion = self._resolve_from_outcome_store(
                game, player, target_day)
        else:
            descriptors = self._load_row_index().get(
                (str(target_day)[:10], str(game), str(player)), [])
            selected, resolution = _resolve_revision_descriptors(
                descriptors, self.cutoff_meta, target_day)
            if selected is not None and selected.get("outcomeRecord"):
                preclassified = grading_evidence.ml_outcome_classification(
                    selected["body"], self.scoring)
            completion = self._resolve_completion(game, player)
        label = _build_label_record(
            case_meta=case_meta, selected=selected,
            resolution=resolution, cutoff_meta=self.cutoff_meta,
            scoring=self.scoring,
            scoring_version_value=self.scoring_version,
            model_version=self.model_version, completion=completion,
            preclassified=preclassified, opportunity=opportunity,
            label_source_kind=self.source_kind)
        return label


def _label_approximation_labels(selected, resolution, cutoff_meta):
    labels = []
    if not cutoff_meta.get("authoritativeCutoff"):
        labels.extend(cutoff_meta.get("approximationLabels") or [])
    labels.extend(resolution.get("approximationLabels") or [])
    if selected is not None:
        labels.extend(selected["availability"].get("approximationLabels") or [])
    return list(dict.fromkeys(label for label in labels if label))


def _build_label_record(*, case_meta, selected, resolution, cutoff_meta,
                        scoring, scoring_version_value, model_version,
                        completion, preclassified=None, opportunity=None,
                        label_source_kind="histories_actual_revisions"):
    label = {
        "labelContractVersion": TARGET_LABEL_CONTRACT_VERSION,
        "caseLabelContractVersion": CASE_LABEL_CONTRACT_VERSION,
        "caseId": case_meta["caseId"],
        "gameId": case_meta["gameId"],
        "playerId": case_meta["playerId"],
        "targetDate": case_meta["targetDate"],
        "predictionOrigin": case_meta["predictionOrigin"],
        "scoringVersion": scoring_version_value,
        "modelVersion": model_version,
        "fitInformationCutoff": cutoff_meta["value"],
        "fitInformationCutoffBoundary": cutoff_meta["boundary"],
        "fitInformationCutoffDateOnly": bool(cutoff_meta["dateOnly"]),
        "fitInformationCutoffSemantics": cutoff_meta["semantics"],
        "fitInformationCutoffSource": cutoff_meta["source"],
        "fitInformationCutoffAuthoritative": bool(
            cutoff_meta["authoritativeCutoff"]),
        "labelAvailableAt": resolution.get("labelAvailableAt"),
        "labelRevisionId": resolution.get("selectedRevisionId"),
        "labelRevisionHash": resolution.get("selectedRevisionHash"),
        "labelRevisionSource": resolution.get("selectedRevisionSource"),
        "labelKnownUntil": resolution.get("labelKnownUntil"),
        "labelStatus": LABEL_UNAVAILABLE,
        "labelEligibility": "unavailable",
        "labelAuthority": "unavailable",
        "authoritative": False,
        "diagnosticOnly": True,
        "provisional": False,
        "pending": False,
        "excludedNonappearance": False,
        "authoritativeFpts": None,
        "provisionalFpts": None,
        "computedFpts": None,
        "labelValue": None,
        "resultState": None,
        "gradeAvailability": None,
        "gradeStatus": None,
        "scoringEvidenceStatus": None,
        "scoringReason": None,
        "reasons": [],
        "evidenceFingerprint": None,
        "evidenceKey": None,
        "evidence": None,
        "boxCountEvidence": None,
        "minutes": None,
        "minutesEvidence": None,
        "verifiedPlayed": False,
        "verifiedDnp": False,
        "disciplineRequired": False,
        "disciplineVerified": None,
        "requiredInputs": [],
        "missingInputs": [],
        "invalidInputs": [],
        "postedTotalEvidence": None,
        "completionCheck": completion,
        "revisionResolution": resolution,
        "labelSourceKind": label_source_kind,
        "opportunitySource": (
            opportunity.get("opportunitySource") if opportunity else None),
        "opportunityFixedPregame": bool(
            opportunity.get("fixedPregame") if opportunity else False),
        "opportunityDiagnosticOnly": bool(
            opportunity.get("diagnosticOnly") if opportunity else True),
        "opportunityAuthoritative": bool(
            opportunity.get("authoritative") if opportunity else False),
        "opportunityApproximationLabels": list(
            (opportunity or {}).get("approximationLabels") or []),
        "approximationLabels": _label_approximation_labels(
            selected, resolution, cutoff_meta),
        "note": None,
    }
    if selected is None:
        status = resolution.get("status")
        if status == "future_unknown":
            label.update({
                "labelStatus": LABEL_UNAVAILABLE,
                "labelEligibility": "future_after_fit_cutoff",
                "labelAuthority": "unavailable_future",
                "pending": False,
                "diagnosticOnly": True,
                "reasons": ["LABEL_KNOWN_AFTER_FIT_CUTOFF"],
                "scoringReason": "LABEL_KNOWN_AFTER_FIT_CUTOFF",
                "note": ("Actual outcome revision was not known by "
                         "fitInformationCutoff; no label was backdated."),
            })
        elif status == "expired_unavailable":
            label.update({
                "labelStatus": LABEL_UNAVAILABLE,
                "labelEligibility": "unavailable_expired_revision",
                "labelAuthority": "unavailable_expired",
                "pending": False,
                "diagnosticOnly": True,
                "reasons": ["LABEL_REVISION_EXPIRED_UNAVAILABLE"],
                "scoringReason": "LABEL_REVISION_EXPIRED_UNAVAILABLE",
                "note": ("Earlier actual outcome revision expired/superseded "
                         "with no eligible version known at fit cutoff."),
            })
        elif status == "legacy_blank_not_eligible":
            label.update({
                "labelStatus": LABEL_UNAVAILABLE,
                "labelEligibility": "unavailable_legacy_blank",
                "labelAuthority": "unavailable_legacy",
                "pending": False,
                "diagnosticOnly": True,
                "reasons": ["LEGACY_BLANK_KNOWN_FROM_NOT_ELIGIBLE_AT_CUTOFF"],
                "scoringReason": "LEGACY_BLANK_KNOWN_FROM_NOT_ELIGIBLE_AT_CUTOFF",
                "note": ("Legacy blank known_from cannot be conservatively "
                         "placed before a same-day exact cutoff."),
            })
        elif status == "corrupt_unavailable":
            label.update({
                "labelStatus": LABEL_UNAVAILABLE,
                "labelEligibility": "unavailable_corrupt",
                "labelAuthority": "unavailable_corrupt",
                "reasons": [resolution.get("reason")
                            or "FINAL_BODY_DECODE_FAILED"],
                "scoringReason": (resolution.get("reason")
                                  or "FINAL_BODY_DECODE_FAILED"),
            })
        else:
            label.update({
                "labelStatus": LABEL_PENDING,
                "labelEligibility": "pending_missing_final",
                "labelAuthority": "pending",
                "pending": True,
                "diagnosticOnly": True,
                "reasons": ["MISSING_FINAL"],
                "scoringReason": "MISSING_FINAL",
                "note": "No actual final revision known by fit cutoff.",
            })
        return label

    body = selected.get("body") or {}
    source = (selected.get("source")
              or body.get("statusSource") or body.get("boxSource")
              or "appearance")
    if preclassified is not None:
        classification = preclassified
    else:
        availability = selected["availability"]
        known_for_classifier = (
            availability.get("availableAt")
            if availability.get("evidenceQuality") not in {"blank", "invalid"}
            and availability.get("availableAt") else None)
        # Keep explicit/date-only conservative availability; blank stays None.
        if availability.get("evidenceQuality") in {"blank", "invalid"}:
            known_for_classifier = None
        classification = grading_evidence.classify(
            body, scoring_weights=scoring, source=source,
            known_from=known_for_classifier,
            known_until=selected.get("knownUntil"))
    summary = grading_evidence.evidence_summary(classification)
    label.update({
        "resultState": summary.get("resultState"),
        "gradeAvailability": summary.get("gradeAvailability"),
        "gradeStatus": summary.get("gradeStatus"),
        "scoringEvidenceStatus": summary.get("scoringEvidenceStatus"),
        "scoringReason": summary.get("scoringReason"),
        "reasons": list(summary.get("reasons") or []),
        "evidenceFingerprint": summary.get("evidenceFingerprint"),
        "evidenceKey": summary.get("evidenceKey"),
        "evidence": summary,
        "boxCountEvidence": copy.deepcopy(
            classification.get("countEvidence") or {}),
        "minutes": summary.get("minutes"),
        "minutesEvidence": summary.get("minutesEvidence"),
        "verifiedPlayed": bool(summary.get("verifiedPlayed")),
        "verifiedDnp": bool(summary.get("verifiedDnp")),
        "disciplineRequired": bool(summary.get("disciplineRequired")),
        "disciplineVerified": summary.get("disciplineVerified"),
        "requiredInputs": list(summary.get("requiredInputs") or []),
        "missingInputs": list(summary.get("missingInputs") or []),
        "invalidInputs": list(summary.get("invalidInputs") or []),
        "postedTotalEvidence": copy.deepcopy(
            summary.get("postedTotalEvidence")),
        "authoritativeFpts": summary.get("authoritativeFpts"),
        "provisionalFpts": summary.get("provisionalFpts"),
        "computedFpts": summary.get("computedFpts"),
    })
    availability = selected["availability"]
    availability_authoritative = bool(availability.get("authoritative"))
    result_state = classification.get("resultState")
    scoring_status = (classification.get("scoring") or {}).get("status")
    grade = classification.get("grade") or {}
    completion_blocked = bool((completion or {}).get("blocksScoring"))
    authoritative_played = grading_evidence.is_authoritative_played(
        classification)
    provisional_played = grading_evidence.is_provisional_played(classification)
    approximation_labels = list(label["approximationLabels"])

    if completion_blocked:
        reason = ((completion or {}).get("reason")
                  or "FINAL_COMPLETION_PENDING")
        label.update({
            "labelStatus": LABEL_PENDING,
            "labelEligibility": "pending_final_completion",
            "labelAuthority": "pending",
            "pending": True,
            "diagnosticOnly": True,
            "reasons": list(dict.fromkeys([reason] + label["reasons"])),
            "scoringReason": reason,
            "note": ("Verified final completion is pending/unavailable at "
                     "fit cutoff; outcome remains pending."),
        })
    elif result_state == "verified_dnp":
        label.update({
            "labelStatus": LABEL_EXCLUDED_NONAPPEARANCE,
            "labelEligibility": "excluded_nonappearance",
            "labelAuthority": "excluded",
            "excludedNonappearance": True,
            "pending": False,
            "diagnosticOnly": False,
            "authoritative": False,
            "provisional": False,
            "labelValue": None,
            "note": "Documented DNP/nonappearance is excluded from scoring labels.",
        })
    elif result_state in {"unknown_incomplete", "missing_final"}:
        reason = (label["scoringReason"] or (label["reasons"][0]
                                             if label["reasons"] else None)
                  or "OUTCOME_PENDING_INCOMPLETE")
        label.update({
            "labelStatus": LABEL_PENDING,
            "labelEligibility": "pending_unknown_incomplete",
            "labelAuthority": "pending",
            "pending": True,
            "diagnosticOnly": True,
            "reasons": list(dict.fromkeys([reason] + label["reasons"])),
            "scoringReason": reason,
            "note": "Unavailable/partial outcome evidence remains pending.",
        })
    elif result_state == "corrupt_contradictory":
        reason = (label["scoringReason"] or (label["reasons"][0]
                                             if label["reasons"] else None)
                  or "OUTCOME_CORRUPT_CONTRADICTORY")
        label.update({
            "labelStatus": LABEL_UNAVAILABLE,
            "labelEligibility": "unavailable_corrupt_contradictory",
            "labelAuthority": "unavailable_corrupt",
            "pending": False,
            "diagnosticOnly": True,
            "reasons": list(dict.fromkeys([reason] + label["reasons"])),
            "scoringReason": reason,
        })
    elif result_state == "verified_played":
        if provisional_played or scoring_status == (
                "provisional_unverified_discipline"):
            approximation_labels.append(
                "PROVISIONAL_UNVERIFIED_DISCIPLINE_SCORING")
            label.update({
                "labelStatus": LABEL_PROVISIONAL,
                "labelEligibility": "provisional_diagnostic",
                "labelAuthority": "provisional_diagnostic_only",
                "provisional": True,
                "authoritative": False,
                "diagnosticOnly": True,
                "pending": False,
                "labelValue": None,
                "note": ("Verified played outcome but required discipline "
                         "evidence is unverified; kept in the separately "
                         "reported provisional diagnostic set."),
            })
        elif authoritative_played:
            value = summary.get("authoritativeFpts")
            if value is None or not math.isfinite(float(value)):
                label.update({
                    "labelStatus": LABEL_UNAVAILABLE,
                    "labelEligibility": "unavailable_scoring_evidence",
                    "labelAuthority": "unavailable",
                    "diagnosticOnly": True,
                    "reasons": ["AUTHORITATIVE_FPTS_UNAVAILABLE"],
                    "scoringReason": "AUTHORITATIVE_FPTS_UNAVAILABLE",
                })
            elif availability_authoritative:
                label.update({
                    "labelStatus": LABEL_AUTHORITATIVE,
                    "labelEligibility": "authoritative",
                    "labelAuthority": "authoritative",
                    "authoritative": True,
                    "diagnosticOnly": False,
                    "labelValue": float(value),
                    "note": ("Verified played outcome with complete scoring "
                             "evidence and recorded revision availability at "
                             "or before fitInformationCutoff."),
                })
            else:
                approximation_labels.append("LEGACY_DIAGNOSTIC_TARGET_LABEL")
                label.update({
                    "labelStatus": LABEL_LEGACY_DIAGNOSTIC,
                    "labelEligibility": "legacy_diagnostic",
                    "labelAuthority": "legacy_diagnostic_only",
                    "authoritative": False,
                    "diagnosticOnly": True,
                    "labelValue": float(value),
                    "note": ("Released-compatible legacy/diagnostic label: "
                             "revision availability is blank or date-only; "
                             "never counted as authoritative."),
                })
        else:
            reason = (label["scoringReason"]
                      or (label["reasons"][0] if label["reasons"] else None)
                      or "SCORING_EVIDENCE_UNAVAILABLE")
            label.update({
                "labelStatus": LABEL_UNAVAILABLE,
                "labelEligibility": "unavailable_scoring_evidence",
                "labelAuthority": "unavailable_scoring",
                "diagnosticOnly": True,
                "reasons": list(dict.fromkeys([reason] + label["reasons"])),
                "scoringReason": reason,
            })
    else:
        label.update({
            "labelStatus": LABEL_UNAVAILABLE,
            "labelEligibility": "unavailable_no_result_state",
            "labelAuthority": "unavailable",
            "diagnosticOnly": True,
        })
    label["approximationLabels"] = list(dict.fromkeys(
        label for label in approximation_labels if label))
    return label


# ---------------------------------------------------------------------------
# Revision-aware active-row slicing for pregame inputs


def _active_revision_rows(rows, *, origin_dt=None, before_day=None,
                          min_minutes_positive=False):
    stats = {
        "receivedRows": 0,
        "futureDatedRowsExcluded": 0,
        "futureKnownRowsExcluded": 0,
        "legacyBlankRowsSelected": 0,
        "revisionRowsSelected": 0,
    }
    grouped = defaultdict(list)
    for row in rows or ():
        if not isinstance(row, dict):
            continue
        stats["receivedRows"] += 1
        day_text = str(row.get("date", ""))[:10]
        if before_day is not None and day_text >= str(before_day)[:10]:
            stats["futureDatedRowsExcluded"] += 1
            continue
        if origin_dt is not None and not _row_known(row, origin_dt):
            stats["futureKnownRowsExcluded"] += 1
            continue
        key = (str(row.get("player", "")), str(row.get("game", "")),
               day_text)
        grouped[key].append(row)
    selected = []
    for items in grouped.values():
        def rank(item):
            known = replay_origin._optional_timestamp(
                item.get("_known_from", item.get("known_from",
                                                 item.get("knownFrom"))))
            if known is None:
                known = datetime.min.replace(tzinfo=timezone.utc)
            current = 1 if item.get("_current", item.get("current", False)) else 0
            return (known, current)
        chosen = max(items, key=rank)
        if min_minutes_positive:
            try:
                if float(chosen.get("min", chosen.get("minutes", 0)) or 0) <= 0:
                    continue
            except (TypeError, ValueError):
                continue
        selected.append(chosen)
        if chosen.get("_known_from", chosen.get("known_from",
                                                chosen.get("knownFrom"))) in (None, ""):
            stats["legacyBlankRowsSelected"] += 1
        else:
            stats["revisionRowsSelected"] += 1
    selected.sort(key=lambda row: (str(row.get("date", ""))[:10],
                                   str(row.get("game", "")),
                                   str(row.get("player", ""))))
    return selected, stats


def _active_team_rows(rows, *, origin_dt=None, before_day=None):
    grouped = defaultdict(list)
    for row in rows or ():
        if not isinstance(row, dict):
            continue
        day_text = str(row.get("date", ""))[:10]
        if before_day is not None and day_text >= str(before_day)[:10]:
            continue
        if origin_dt is not None and not _row_known(row, origin_dt):
            continue
        key = (str(row.get("game", "")), str(row.get("team", "")), day_text)
        grouped[key].append(row)
    selected = []
    for items in grouped.values():
        def rank(item):
            known = replay_origin._optional_timestamp(
                item.get("_known_from", item.get("known_from",
                                                 item.get("knownFrom"))))
            if known is None:
                known = datetime.min.replace(tzinfo=timezone.utc)
            current = 1 if item.get("_current", item.get("current", False)) else 0
            return (known, current)
        selected.append(max(items, key=rank))
    selected.sort(key=lambda row: (str(row.get("date", ""))[:10],
                                   str(row.get("game", "")),
                                   str(row.get("team", ""))))
    return selected


def _team_rows_at(team_history, day_text, origin_dt=None):
    by_team = getattr(team_history, "by_team", None)
    if not by_team:
        return team_history
    all_rows = []
    for items in by_team.values():
        all_rows.extend(items)
    rows = _active_team_rows(
        all_rows, origin_dt=origin_dt, before_day=day_text)
    from .context import TeamHistory
    return TeamHistory(rows)


def _pace_for_origin(team_history, team_rows, fallback_map=None):
    """Origin-known team pace map; never prefer a fit-time map value."""
    pace = {}
    if team_rows is not None:
        by_team = getattr(team_rows, "by_team", None)
        source_rows = []
        if by_team:
            for items in by_team.values():
                source_rows.extend(items)
        for row in source_rows:
            if row.get("pace") is not None:
                pace[(str(row.get("game")), str(row.get("team")))] = float(
                    row["pace"])
    if fallback_map:
        for (game, team), value in fallback_map.items():
            pace.setdefault((str(game), str(team)), float(value))
    return pace


def _text(value):
    return " ".join(str(value).split())


def _format_day(value):
    return replay_origin._date(value).isoformat()


def _calibration_prefix_models(histories, team_history, block_origin, block_day,
                               pace_by_game, role_events, cache, cache_scope=None):
    """Fit role/closing models from origin-known rows strictly before block.

    The cache key is the content-state identity of the filtered prefix rows,
    team rows, pace map and role events plus the canonical block cutoff/config
    (C11).  ``cache_scope`` is accepted for backwards compatibility only and is
    never used as a key: object ids and dates alone can alias different
    revision vintages.
    """
    origin_dt = replay_origin.parse_timestamp(block_origin)
    block_origin_iso = replay_origin.iso_timestamp(block_origin)
    prefix_histories = {}
    for pid, rows in histories.items():
        kept, _ = _active_revision_rows(
            rows, origin_dt=origin_dt, before_day=block_day.isoformat())
        if kept:
            prefix_histories[str(pid)] = kept
    prefix_team_rows = []
    by_team = getattr(team_history, "by_team", None)
    if by_team:
        all_team_rows = []
        for items in by_team.values():
            all_team_rows.extend(items)
        prefix_team_rows = _active_team_rows(
            all_team_rows, origin_dt=origin_dt,
            before_day=block_day.isoformat())
    from .context import TeamHistory
    prefix_team_history = TeamHistory(prefix_team_rows)
    prefix_pace = {}
    if pace_by_game:
        allowed_keys = {(str(row.get("game")), str(row.get("team")))
                        for items in prefix_histories.values() for row in items}
        for (game, team), value in pace_by_game.items():
            if (str(game), str(team)) in allowed_keys:
                prefix_pace[(str(game), str(team))] = float(value)
    elif prefix_team_rows:
        for row in prefix_team_rows:
            if row.get("pace") is not None:
                prefix_pace[(str(row.get("game")), str(row.get("team")))] = float(
                    row["pace"])

    from . import closing as closing_features
    from . import form as form_features
    fit_identity = replay_origin.build_fit_cache_identity(
        "calibration_block_prefix_models",
        config={
            "fitMode": "retrospective_block_start_prefix_fit",
            "blockOrigin": block_origin_iso,
            "blockDay": block_day.isoformat(),
            "fitCutoff": (block_day - timedelta(days=1)).isoformat(),
            "exclusiveCutoff": block_day.isoformat(),
            "strictProspective": False,
            "retrospective": True,
            "fitExecution": "computed_during_call_not_an_archived_artifact",
            "artifactAvailability": None,
            "production": True,
            "calibrationContractVersion": globals().get(
                "CASE_LABEL_CONTRACT_VERSION"),
            "targetLabelContractVersion": globals().get(
                "TARGET_LABEL_CONTRACT_VERSION"),
            "fitMetadataVersion": globals().get("FIT_METADATA_VERSION"),
            "modelVersions": {
                "formVersion": form_features.FORM_VERSION,
                "hmmVersion": form_features.HMM_VERSION,
                "cohortVersion": form_features.COHORT_VERSION,
                "closingVersion": closing_features.CLOSING_VERSION,
                "closingFeatureVersion": closing_features.CLOSING_FEATURE_VERSION,
            },
            "fitConfig": {
                "draws": DRAWS,
                "blockDays": 30,
            },
        },
        histories=prefix_histories, team_history=prefix_team_history,
        pace_by_game=prefix_pace, role_events=role_events or {})
    key = ("calibration_prefix", replay_origin.PREFIX_FIT_CACHE_IDENTITY_VERSION,
           block_day.isoformat(), block_origin_iso, fit_identity["cacheKey"])
    cached = cache.get(key)
    if isinstance(cached, dict):
        returned = dict(cached)
        returned["cacheStatus"] = "hit"
        return returned
    if cached is not None:
        return cached
    result = {
        "hmm": None, "rolePriors": None, "closing": None,
        "provenance": {
            "fitMode": "retrospective_block_start_prefix_fit",
            "blockOrigin": block_origin,
            "fitCutoff": (block_day - timedelta(days=1)).isoformat(),
            "exclusiveCutoff": block_day.isoformat(),
            "strictProspective": False,
            "retrospective": True,
            "approximationLabels": ["RETROSPECTIVE_BLOCK_START_PREFIX_FIT"],
            "contractVersion": CASE_LABEL_CONTRACT_VERSION,
            "fitIdentity": fit_identity,
            "fitIdentityVersion": replay_origin.PREFIX_FIT_CACHE_IDENTITY_VERSION,
        },
        "unavailable": [],
        "fitIdentity": fit_identity,
        "fitIdentityVersion": replay_origin.PREFIX_FIT_CACHE_IDENTITY_VERSION,
        "cacheStatus": "miss",
    }
    try:
        result["hmm"] = form_features.fit_hmm(
            prefix_histories, block_day, prefix_pace)
    except Exception as error:
        result["unavailable"].append({
            "evidence": "form_hmm",
            "reason": (f"FIT_UNAVAILABLE:{type(error).__name__}: {error}"),
            "fitIdentity": fit_identity,
            "availability": "unavailable"})
    try:
        result["rolePriors"] = form_features.fit_role_priors(
            prefix_histories, block_day, prefix_pace)
    except Exception as error:
        result["unavailable"].append({
            "evidence": "role_priors",
            "reason": (f"FIT_UNAVAILABLE:{type(error).__name__}: {error}"),
            "fitIdentity": fit_identity,
            "availability": "unavailable"})
    try:
        result["closing"] = closing_features.fit_close_model(
            prefix_histories, prefix_team_history, block_day)
        if result["closing"] is None:
            result["unavailable"].append({
                "evidence": "closing_model",
                "reason": "FIT_UNAVAILABLE_INSUFFICIENT_OR_DEGENERATE_DATA",
                "fitIdentity": fit_identity,
                "availability": "unavailable"})
    except Exception as error:
        result["unavailable"].append({
            "evidence": "closing_model",
            "reason": (f"FIT_UNAVAILABLE:{type(error).__name__}: {error}"),
            "fitIdentity": fit_identity,
            "availability": "unavailable"})
    result["fitAvailability"] = {
        "hmm": result["hmm"] is not None,
        "rolePriors": result["rolePriors"] is not None,
        "closing": result["closing"] is not None,
    }
    result["provenance"]["fitAvailability"] = dict(result["fitAvailability"])
    cache[key] = result
    return result


# ---------------------------------------------------------------------------
# Case enumeration, opportunity normalization and report
# ---------------------------------------------------------------------------




def _representative_rank(row):
    known = replay_origin._optional_timestamp(
        row.get("_known_from", row.get("known_from", row.get("knownFrom"))))
    if known is None:
        known = datetime.min.replace(tzinfo=timezone.utc)
    try:
        minutes = float(row.get("min", 0) or 0)
    except (TypeError, ValueError):
        minutes = 0.0
    return (known, 0 if str(row.get("status", "played")).casefold() == "played"
            else 1, -minutes, str(row.get("game", "")))


def _normalize_opportunity(opportunity, *, default_origin=None):
    if not isinstance(opportunity, dict):
        return None, "OPPORTUNITY_NOT_A_MAPPING"
    base_row = {}
    if isinstance(opportunity.get("row"), dict):
        base_row.update(opportunity["row"])
    if isinstance(opportunity.get("contextRow"), dict):
        base_row.update(opportunity["contextRow"])
    game = str(opportunity.get("gameId") or opportunity.get("game")
               or base_row.get("game") or base_row.get("gameId") or "")
    player = str(opportunity.get("playerId") or opportunity.get("player")
                 or opportunity.get("pid") or base_row.get("player") or "")
    target_day = str(opportunity.get("targetDate")
                     or opportunity.get("date") or base_row.get("date")
                     or "")[:10]
    if not game or not player or not target_day:
        return None, "OPPORTUNITY_MISSING_IDENTITY"
    origin_raw = (opportunity.get("predictionOrigin")
                  or opportunity.get("origin") or default_origin)
    if origin_raw in (None, ""):
        origin_raw = replay_origin.origin_for_day(target_day)
    try:
        origin_iso = replay_origin.iso_timestamp(origin_raw)
    except (TypeError, ValueError):
        return None, "OPPORTUNITY_INVALID_PREDICTION_ORIGIN"
    context_row = dict(base_row)
    context_row.update({
        "game": game, "player": player, "date": target_day,
    })
    for key in ("team", "opponent", "home", "away", "tipoff"):
        value = opportunity.get(key)
        if value is None and key in base_row:
            value = base_row.get(key)
        if value is not None:
            context_row[key] = value
            context_row.setdefault(key, value)
    opportunity_source = str(
        opportunity.get("opportunitySource")
        or "pregame_opportunity")
    fixed_pregame = bool(opportunity.get("fixedPregame", True))
    diagnostic_only = bool(opportunity.get(
        "diagnosticOnly", opportunity_source == "legacy_outcome_row_retrospective"))
    authoritative = bool(opportunity.get(
        "authoritative", not diagnostic_only))
    approximation_labels = list(opportunity.get("approximationLabels") or [])
    if opportunity_source == "legacy_outcome_row_retrospective":
        for label in ("OPPORTUNITY_FROM_LEGACY_OUTCOME_ROW_RETROSPECTIVE",
                      "DIAGNOSTIC_COHORT_ONLY"):
            if label not in approximation_labels:
                approximation_labels.append(label)
    normalized = {
        "caseId": opportunity.get("caseId") or replay_origin.case_id(
            origin_iso, target_day, player, game),
        "gameId": game,
        "playerId": player,
        "targetDate": target_day,
        "predictionOrigin": origin_iso,
        "team": context_row.get("team"),
        "opponent": context_row.get("opponent"),
        "home": context_row.get("home"),
        "away": context_row.get("away"),
        "tipoff": opportunity.get("tipoff") or context_row.get("tipoff"),
        "opportunitySource": opportunity_source,
        "opportunityEvidence": copy.deepcopy(
            opportunity.get("opportunityEvidence")),
        "fixedPregame": fixed_pregame,
        "authoritative": authoritative,
        "diagnosticOnly": diagnostic_only,
        "approximationLabels": list(dict.fromkeys(approximation_labels)),
        "contextRow": context_row,
        "raw": copy.deepcopy(opportunity),
    }
    return normalized, None


def _legacy_row_opportunity(pid, row):
    day = str(row.get("date", ""))[:10]
    game = str(row.get("game", ""))
    origin = replay_origin.origin_for_day(day)
    context_row = dict(row)
    context_row.setdefault("player", str(pid))
    context_row.setdefault("game", game)
    context_row.setdefault("date", day)
    opportunity = {
        "caseId": replay_origin.case_id(origin, day, str(pid), game),
        "gameId": game,
        "playerId": str(pid),
        "targetDate": day,
        "predictionOrigin": origin,
        "team": context_row.get("team"),
        "opponent": context_row.get("opponent"),
        "home": context_row.get("home"),
        "away": context_row.get("away"),
        "tipoff": context_row.get("tipoff"),
        "opportunitySource": "legacy_outcome_row_retrospective",
        "opportunityEvidence": {
            "source": "legacy_target_outcome_row",
            "retrospective": True,
            "note": ("C10a compatibility fallback for direct callers without "
                     "C10b pregame opportunities; actual team/opponent may "
                     "include postgame context and is diagnostic only."),
        },
        "fixedPregame": False,
        "authoritative": False,
        "diagnosticOnly": True,
        "approximationLabels": [
            "OPPORTUNITY_FROM_LEGACY_OUTCOME_ROW_RETROSPECTIVE",
            "DIAGNOSTIC_COHORT_ONLY",
        ],
        "contextRow": context_row,
    }
    return opportunity


def _history_source_counts(histories, cutoff_meta):
    counts = Counter()
    players = set()
    keys = set()
    allowed_dt = replay_origin.parse_timestamp(
        cutoff_meta["latestAllowedInputAvailability"])
    for pid, rows in (histories or {}).items():
        players.add(str(pid))
        for row in rows or ():
            if not isinstance(row, dict):
                continue
            counts["rows"] += 1
            availability = _row_availability(row)
            quality = availability["evidenceQuality"]
            if quality == "recorded_observation":
                counts["rowsWithExplicitTimestamp"] += 1
                if replay_origin.parse_timestamp(
                        availability["availableAt"]) > allowed_dt:
                    counts["rowsKnownAfterFitCutoff"] += 1
                else:
                    counts["rowsKnownAtOrBeforeFitCutoff"] += 1
            elif quality == "date_level_approximation":
                counts["rowsWithDateOnlyTimestamp"] += 1
            elif quality == "blank":
                counts["rowsWithBlankTimestamp"] += 1
            else:
                counts["rowsWithInvalidTimestamp"] += 1
            try:
                minutes = float(row.get("min", row.get("minutes", 0)) or 0)
            except (TypeError, ValueError):
                minutes = 0.0
            if minutes > 0:
                counts["rowsPlayed"] += 1
            else:
                counts["rowsNonPlayed"] += 1
            day = str(row.get("date", ""))[:10]
            game = str(row.get("game", ""))
            player = str(row.get("player", pid))
            if game and day and player:
                keys.add((player, game, day))
    result = dict(counts)
    result["players"] = len(players)
    result["uniqueGamePlayerDateKeys"] = len(keys)
    result["scoringVersions"] = {}
    result["opportunitySourceCounts"] = {}
    result["labelRevisionSourceCounts"] = {}
    result["labelRevisionResolutionStatusCounts"] = {}
    return result


def _empty_report(cutoff_meta, scoring_version_value, model_version,
                  source_kind):
    counts = {status: 0 for status in _LABEL_STATUSES}
    counts.update({
        "authoritative": 0,
        "provisional": 0,
        "legacyDiagnostic": 0,
        "pending": 0,
        "excludedNonappearance": 0,
        "unavailable": 0,
        "futureAfterFitCutoff": 0,
        "expiredRevisionUnavailable": 0,
        "legacyBlankNotEligible": 0,
        "corruptUnavailable": 0,
        "missingFinal": 0,
        "candidateOpportunities": 0,
        "possibleDates": 0,
        "selectedCandidates": 0,
        "inputEligibleCandidates": 0,
        "priorInsufficient": 0,
        "profileUnavailable": 0,
        "authoritativeCases": 0,
        "legacyDiagnosticCases": 0,
        "provisionalCases": 0,
        "casesReturned": 0,
    })
    return {
        "contractVersion": CASE_LABEL_CONTRACT_VERSION,
        "targetLabelContractVersion": TARGET_LABEL_CONTRACT_VERSION,
        "fitInformationCutoff": copy.deepcopy(cutoff_meta),
        "scoringVersion": scoring_version_value,
        "modelVersion": model_version,
        "labelSourceKind": source_kind,
        "cases": [],
        "authoritativeCases": [],
        "legacyDiagnosticCases": [],
        "provisionalCases": [],
        "provisionalLabels": [],
        "pendingLabels": [],
        "excludedLabels": [],
        "unavailableLabels": [],
        "counts": counts,
        "labelCounts": counts,
        "labelStatusCounts": {status: 0 for status in _LABEL_STATUSES},
        "labelEligibilityCounts": {},
        "sourceCounts": {},
        "originEvidenceCounts": {},
        "provenance": {
            "caseLabelContractVersion": CASE_LABEL_CONTRACT_VERSION,
            "targetLabelContractVersion": TARGET_LABEL_CONTRACT_VERSION,
            "fitInformationCutoff": copy.deepcopy(cutoff_meta),
            "scoringVersion": scoring_version_value,
            "modelVersion": model_version,
            "labelSourceKind": source_kind,
        },
    }


def _bump_label_counts(report, label):
    counts = report["counts"]
    status = label.get("labelStatus") or LABEL_UNAVAILABLE
    eligibility = label.get("labelEligibility") or "unavailable"
    counts[status] = counts.get(status, 0) + 1
    status_aliases = {
        LABEL_AUTHORITATIVE: "authoritative",
        LABEL_PROVISIONAL: "provisional",
        LABEL_LEGACY_DIAGNOSTIC: "legacyDiagnostic",
        LABEL_PENDING: "pending",
        LABEL_EXCLUDED_NONAPPEARANCE: "excludedNonappearance",
        LABEL_UNAVAILABLE: "unavailable",
    }
    alias = status_aliases.get(status)
    if alias and alias != status:
        counts[alias] = counts.get(alias, 0) + 1
    report["labelStatusCounts"][status] = (
        report["labelStatusCounts"].get(status, 0) + 1)
    report["labelEligibilityCounts"][eligibility] = (
        report["labelEligibilityCounts"].get(eligibility, 0) + 1)
    if eligibility == "future_after_fit_cutoff":
        counts["futureAfterFitCutoff"] += 1
    if eligibility == "unavailable_expired_revision":
        counts["expiredRevisionUnavailable"] += 1
    if eligibility == "unavailable_legacy_blank":
        counts["legacyBlankNotEligible"] += 1
    if eligibility == "unavailable_corrupt" or (
            eligibility == "unavailable_corrupt_contradictory"):
        counts["corruptUnavailable"] += 1
    if eligibility == "pending_missing_final":
        counts["missingFinal"] += 1
    source_counts = report["sourceCounts"]
    resolution = label.get("revisionResolution") or {}
    res_status = resolution.get("status") or "unknown"
    label_res = source_counts.setdefault(
        "labelRevisionResolutionStatusCounts", {})
    label_res[res_status] = label_res.get(res_status, 0) + 1
    rev_source = (resolution.get("selectedRevisionSource")
                  or label.get("labelRevisionSource") or "none")
    src_counts = source_counts.setdefault("labelRevisionSourceCounts", {})
    src_counts[rev_source] = src_counts.get(rev_source, 0) + 1
    opp_source = label.get("opportunitySource") or "none"
    opp_counts = source_counts.setdefault("opportunitySourceCounts", {})
    opp_counts[opp_source] = opp_counts.get(opp_source, 0) + 1
    if label.get("opportunityFixedPregame"):
        source_counts["opportunityFixedPregameCount"] = (
            source_counts.get("opportunityFixedPregameCount", 0) + 1)
    if label.get("opportunityDiagnosticOnly"):
        source_counts["opportunityDiagnosticOnlyCount"] = (
            source_counts.get("opportunityDiagnosticOnlyCount", 0) + 1)
    if label.get("opportunityAuthoritative"):
        source_counts["opportunityAuthoritativeCount"] = (
            source_counts.get("opportunityAuthoritativeCount", 0) + 1)
    for approximation in label.get("opportunityApproximationLabels") or ():
        opp_labels = source_counts.setdefault(
            "opportunityApproximationLabels", {})
        opp_labels[approximation] = opp_labels.get(approximation, 0) + 1


def _c10a_origin_label_hook(*, label_source, histories, evidence_index, through,
                            fit_information_cutoff, fit_cutoff_source,
                            scoring, completion_check, model_version):
    """Adapt C10a's revision-aware target-label resolver for C10b origins."""
    try:
        cutoff_meta = _normalize_fit_cutoff(
            through, fit_information_cutoff, fit_cutoff_source)
        try:
            score_version = scoring_version(scoring)
        except Exception:
            score_version = None
        source = label_source
        if source is None:
            source = evidence_index if evidence_index is not None else histories
        resolver = _TargetLabelResolver(
            source, histories, cutoff_meta=cutoff_meta, scoring=scoring,
            scoring_version_value=score_version,
            model_version=model_version or VERSION,
            completion_check=completion_check)
    except Exception:
        return None

    def hook(*, opportunity, context, outcome_row, fit_information_cutoff,
             scoring):
        opp = opportunity or {}
        ctx = context or {}
        provenance = ctx.get("provenance") or {}
        case_meta = {
            "caseId": (
                opp.get("caseId")
                or (provenance.get("opportunity") or {}).get("caseId")
                or replay_origin.case_id(
                    ctx.get("origin"), ctx.get("targetDate"),
                    ctx.get("playerId"), ctx.get("gameId"))),
            "gameId": str(opp.get("gameId") or ctx.get("gameId")),
            "playerId": str(opp.get("playerId") or ctx.get("playerId")),
            "targetDate": str(opp.get("targetDate")
                              or ctx.get("targetDate"))[:10],
            "predictionOrigin": (ctx.get("origin")
                                 or opp.get("predictionOrigin")),
        }
        return resolver.resolve(case_meta=case_meta, opportunity=opp)

    return hook


def replay_cases_report(histories, team_history, scoring, through,
                        max_cases=720, focus=None, count_stats=None, *,
                        origin=None, point_in_time=True,
                        matchup_by_case=None, production=True, block_days=30,
                        role_events=None, pace_by_game=None, model_cache=None,
                        fit_information_cutoff=None, fit_cutoff=None,
                        fit_cutoff_source=None, label_source=None,
                        completion_check=None, opportunities=None,
                        min_prior_games=DEFAULT_MIN_PRIOR_GAMES,
                        model_version=None, include_label_records=True,
                        include_provisional_cases=False,
                        include_legacy_diagnostic=True,
                        legacy_label_source=None,
                        league=None, season=None, roster=None,
                        scoring_provenance=None,
                        evidence_index=None, origin_context=False,
                        fallback_weights=None,
                        fallback_scoring_provenance=None,
                        target_dates=None, start=None, end=None,
                        origins=None, outcome_rows=None,
                        allow_legacy_diagnostic=True,
                        diagnostics=None, label_hook=None):
    """Return cases and full label/origin evidence counts.

    ``predictionOrigin`` filters only pregame inputs.  ``fitInformationCutoff``
    separately bounds target-label availability; a label observed after its
    prediction origin is eligible when its actual revision (and verified
    completion) is known by the fit cutoff.  A legacy date-only cutoff (the
    omitted-cutoff compatibility path) is conservative and diagnostic.
    """
    if evidence_index is not None or opportunities is not None or origin_context:
        from . import calibration_origin
        hook = label_hook
        if hook is None:
            hook = _c10a_origin_label_hook(
                label_source=label_source, histories=histories,
                evidence_index=evidence_index, through=through,
                fit_information_cutoff=(
                    fit_information_cutoff
                    if fit_information_cutoff is not None else fit_cutoff),
                fit_cutoff_source=fit_cutoff_source, scoring=scoring,
                completion_check=completion_check,
                model_version=model_version)
        return calibration_origin.replay_cases_origin_report(
            index=evidence_index, histories=histories,
            team_history=team_history, scoring=scoring, through=through,
            max_cases=max_cases, focus=focus, count_stats=count_stats,
            origin=origin, production=production, block_days=block_days,
            role_events=role_events, pace_by_game=pace_by_game,
            model_cache=model_cache,
            fit_information_cutoff=(
                fit_information_cutoff
                if fit_information_cutoff is not None else fit_cutoff),
            fit_cutoff_source=fit_cutoff_source, label_source=label_source,
            completion_check=completion_check, opportunities=opportunities,
            target_dates=target_dates, start=start, end=end, origins=origins,
            min_prior_games=min_prior_games, model_version=model_version,
            league=league, season=season, roster=roster,
            fallback_weights=fallback_weights,
            fallback_scoring_provenance=fallback_scoring_provenance,
            allow_legacy_diagnostic=allow_legacy_diagnostic,
            include_legacy_diagnostic=include_legacy_diagnostic,
            include_provisional_cases=include_provisional_cases,
            outcome_rows=outcome_rows, diagnostics=diagnostics,
            scoring_provenance=scoring_provenance,
            label_hook=hook)
    from . import closing as closing_features
    from . import form as form_features
    from . import profile_donors
    cutoff_meta = _normalize_fit_cutoff(
        through,
        fit_information_cutoff if fit_information_cutoff is not None
        else fit_cutoff,
        fit_cutoff_source)
    if legacy_label_source is not None and label_source is None:
        label_source = legacy_label_source
    try:
        score_version = scoring_version(scoring)
    except (TypeError, ValueError):
        score_version = None
    model_version_value = model_version or VERSION
    model_cache_value = model_cache if model_cache is not None else {}
    focus_set = {str(pid) for pid in focus} if focus else None
    source_kind_probe = _TargetLabelResolver(
        label_source, histories, cutoff_meta=cutoff_meta, scoring=scoring,
        scoring_version_value=score_version,
        model_version=model_version_value,
        completion_check=completion_check)
    report = _empty_report(
        cutoff_meta, score_version, model_version_value,
        source_kind_probe.source_kind)
    report["sourceCounts"] = _history_source_counts(histories, cutoff_meta)
    report["sourceCounts"]["scoringVersions"] = {str(score_version): 1}
    report["sourceCounts"]["labelSourceKind"] = source_kind_probe.source_kind
    report["originEvidenceCounts"] = report["sourceCounts"]

    cutoff_day = date.fromisoformat(str(through)[:10])
    oldest = (cutoff_day - timedelta(days=155)).isoformat()
    possible = defaultdict(list)
    opportunity_errors = Counter()
    if opportunities is not None:
        for raw_opportunity in opportunities:
            normalized, error = _normalize_opportunity(
                raw_opportunity, default_origin=origin)
            if normalized is None:
                opportunity_errors[error] += 1
                continue
            if focus_set and normalized["playerId"] not in focus_set:
                continue
            day = normalized["targetDate"]
            if day > str(through)[:10] or day < oldest:
                continue
            seed = seed_for(
                normalized["playerId"] + ":" + normalized["gameId"])
            possible[day].append({
                "seed": seed,
                "pid": normalized["playerId"],
                "game": normalized["gameId"],
                "target_day": day,
                "row": normalized["contextRow"],
                "opportunity": normalized,
                "opportunity_error": None,
            })
    else:
        for pid, history in histories.items():
            if focus_set and str(pid) not in focus_set:
                continue
            rows = []
            for raw_row in history or ():
                if not isinstance(raw_row, dict):
                    continue
                row = dict(raw_row)
                row.setdefault("player", str(pid))
                day = str(row.get("date", ""))[:10]
                if not day or day > str(through)[:10]:
                    continue
                try:
                    minutes = float(row.get("min", 0) or 0)
                except (TypeError, ValueError):
                    minutes = 0.0
                if minutes <= 0:
                    continue
                rows.append(row)
            representative_by_key = {}
            for row in rows:
                key = (str(row.get("game", "")), str(row.get("date", ""))[:10])
                previous = representative_by_key.get(key)
                if (previous is None
                        or _representative_rank(row) < _representative_rank(previous)):
                    representative_by_key[key] = row
            ordered = sorted(
                representative_by_key.values(),
                key=lambda row: (str(row.get("date", ""))[:10],
                                 str(row.get("game", ""))))
            for index in range(int(min_prior_games), len(ordered)):
                row = ordered[index]
                day = str(row.get("date", ""))[:10]
                if day < oldest:
                    continue
                opportunity = _legacy_row_opportunity(str(pid), row)
                normalized, error = _normalize_opportunity(
                    opportunity, default_origin=origin)
                if normalized is None:
                    opportunity_errors[error] += 1
                    continue
                seed = seed_for(str(pid) + ":" + str(row.get("game", "")))
                possible[day].append({
                    "seed": seed,
                    "pid": str(pid),
                    "game": str(row.get("game", "")),
                    "target_day": day,
                    "row": row,
                    "opportunity": normalized,
                    "opportunity_error": None,
                })
    report["counts"]["candidateOpportunities"] = sum(
        len(items) for items in possible.values())
    report["counts"]["opportunityErrors"] = sum(opportunity_errors.values())
    if opportunity_errors:
        report["sourceCounts"]["opportunityErrors"] = dict(opportunity_errors)
    report["counts"]["possibleDates"] = len(possible)
    if not possible:
        report["provenance"]["selection"] = {
            "candidateOpportunities": 0,
            "possibleDates": 0,
            "maxCases": int(max_cases),
        }
        return report
    per_day = max(2, int(max_cases) // len(possible)) if possible else 0
    ordered_days = sorted(possible)
    selected = [
        entry for day in ordered_days
        for entry in sorted(possible[day], key=lambda item: item["seed"])[:per_day]
    ]
    report["counts"]["selectedCandidates"] = len(selected)
    report["provenance"]["selection"] = {
        "candidateOpportunities": report["counts"]["candidateOpportunities"],
        "possibleDates": len(possible),
        "perDayCap": per_day,
        "selectedCandidates": len(selected),
        "maxCases": int(max_cases),
        "minPriorGames": int(min_prior_games),
    }
    scope_league = (replay_origin._scope_text(league)
                    if hasattr(replay_origin, "_scope_text")
                    else (str(league).strip() if league is not None
                          and str(league).strip() else None))
    scope_season = (replay_origin._scope_season(season)[0]
                    if hasattr(replay_origin, "_scope_season")
                    else (str(season).strip() if season is not None
                          and str(season).strip() else None))
    scope_roster = (str(roster).strip() if roster is not None
                    and str(roster).strip() else None)
    scoring_scope = (
        scoring_provenance.get("scoringWeightsSha256")
        if isinstance(scoring_provenance, dict) else None)
    cache_scope = (id(histories), id(team_history), id(role_events), block_days,
                   scope_league, scope_season, scope_roster, scoring_scope)
    events_map = role_events or {}
    # Per-call block memo avoids recomputing the consumed-state digest for
    # every case in the same block; the shared model_cache still detects
    # changed content on subsequent calls.
    block_models_by_key = {}
    resolver = _TargetLabelResolver(
        label_source, histories, cutoff_meta=cutoff_meta, scoring=scoring,
        scoring_version_value=score_version,
        model_version=model_version_value,
        completion_check=completion_check)

    def store_label_list(report_key, label):
        if include_label_records:
            report[report_key].append(label)
        else:
            report[report_key].append(_compact_label_record(label))

    for entry in selected:
        pid = entry["pid"]
        game = entry["game"]
        target_day_text = str(entry["target_day"])[:10]
        target_day = date.fromisoformat(target_day_text)
        opportunity = entry.get("opportunity")
        if origin is not None and opportunities is None:
            case_origin = replay_origin.iso_timestamp(origin)
        elif opportunity and opportunity.get("predictionOrigin"):
            case_origin = opportunity["predictionOrigin"]
        else:
            case_origin = replay_origin.origin_for_day(target_day)
        origin_dt = replay_origin.parse_timestamp(case_origin)
        # Validate pregame tipoff when an explicit verified tipoff is supplied.
        tipoff_raw = (opportunity or {}).get("tipoff")
        if tipoff_raw not in (None, ""):
            try:
                tipoff_dt = replay_origin.parse_timestamp(tipoff_raw)
            except (TypeError, ValueError):
                tipoff_dt = None
            if tipoff_dt is not None and origin_dt >= tipoff_dt:
                report["counts"]["opportunityErrors"] = (
                    report["counts"].get("opportunityErrors", 0) + 1)
                report["sourceCounts"]["opportunityErrors"] = {
                    **report["sourceCounts"].get("opportunityErrors", {}),
                    "PREDICTION_ORIGIN_NOT_BEFORE_TIPOFF": (
                        report["sourceCounts"].get(
                            "opportunityErrors", {}).get(
                                "PREDICTION_ORIGIN_NOT_BEFORE_TIPOFF", 0) + 1)}
                continue
        history_rows = (histories or {}).get(pid, [])
        prior_rows, prior_stats = _active_revision_rows(
            history_rows,
            origin_dt=origin_dt if point_in_time else None,
            before_day=target_day_text,
            min_minutes_positive=True)
        source_counts = report["sourceCounts"]
        prior_agg = source_counts.setdefault(
            "priorSlices", Counter())
        prior_agg["candidates"] += 1
        prior_agg["receivedRows"] += prior_stats["receivedRows"]
        prior_agg["futureKnownRowsExcluded"] += prior_stats[
            "futureKnownRowsExcluded"]
        prior_agg["futureDatedRowsExcluded"] += prior_stats[
            "futureDatedRowsExcluded"]
        prior_agg["legacyBlankRowsSelected"] += prior_stats[
            "legacyBlankRowsSelected"]
        prior_agg["revisionRowsSelected"] += prior_stats[
            "revisionRowsSelected"]
        prior_agg["playedPriorRowsUsed"] += len(prior_rows)
        if len(prior_rows) < int(min_prior_games):
            report["counts"]["priorInsufficient"] += 1
            continue
        report["counts"]["inputEligibleCandidates"] += 1
        case_meta = {
            "caseId": replay_origin.case_id(
                case_origin, target_day_text, pid, game),
            "gameId": game,
            "playerId": pid,
            "targetDate": target_day_text,
            "predictionOrigin": case_origin,
        }
        label = resolver.resolve(
            case_meta=case_meta, opportunity=opportunity)
        _bump_label_counts(report, label)
        status = label.get("labelStatus")
        if status == LABEL_AUTHORITATIVE:
            report["counts"]["authoritativeCases"] = (
                report["counts"].get("authoritativeCases", 0))
        if status == LABEL_PROVISIONAL:
            store_label_list("provisionalLabels", label)
            if not include_provisional_cases:
                continue
        elif status == LABEL_PENDING:
            store_label_list("pendingLabels", label)
            continue
        elif status == LABEL_EXCLUDED_NONAPPEARANCE:
            store_label_list("excludedLabels", label)
            continue
        elif status == LABEL_UNAVAILABLE:
            store_label_list("unavailableLabels", label)
            continue
        actual = (label.get("provisionalFpts")
                  if status == LABEL_PROVISIONAL
                  else label.get("labelValue"))
        if actual is None or not math.isfinite(float(actual)):
            if include_label_records:
                report["unavailableLabels"].append(label)
            continue
        context_row = dict(opportunity["contextRow"]) if opportunity else dict(entry["row"])
        context_row.setdefault("game", game)
        context_row.setdefault("player", pid)
        context_row.setdefault("date", target_day_text)
        context_row.setdefault("team", entry["row"].get("team"))
        context_row.setdefault("opponent", entry["row"].get("opponent"))
        block_provenance = None
        role_context = None
        if production:
            if origin is not None:
                block_day = replay_origin._date(replay_origin.known_date_bound(
                    origin_dt, target_day, policy="strict"))
                if block_day > target_day:
                    block_day = target_day
                block_origin = replay_origin.origin_for_day(block_day)
            else:
                block_index = max(
                    0, (target_day - date.fromisoformat(oldest)).days
                    // max(1, int(block_days)))
                block_day = date.fromisoformat(oldest) + timedelta(
                    days=block_index * max(1, int(block_days)))
                block_origin = replay_origin.origin_for_day(block_day)
            block_lookup_key = (str(block_origin), block_day.isoformat())
            if block_lookup_key in block_models_by_key:
                block_models = dict(block_models_by_key[block_lookup_key])
                block_models["cacheStatus"] = "hit"
            else:
                block_models = _calibration_prefix_models(
                    histories, team_history, block_origin, block_day,
                    pace_by_game, events_map, model_cache_value, None)
                block_models_by_key[block_lookup_key] = block_models
            block_provenance = {
                "blockOrigin": block_origin,
                "blockStart": block_day.isoformat(),
                "fitCutoff": block_models["provenance"]["fitCutoff"],
                "fitMode": block_models["provenance"]["fitMode"],
                "approximationLabels": list(
                    block_models["provenance"]["approximationLabels"]),
                "unavailable": list(block_models.get("unavailable") or []),
                "rolePriorsAvailable": block_models.get("rolePriors") is not None,
                "hmmAvailable": block_models.get("hmm") is not None,
                "closingAvailable": block_models.get("closing") is not None,
                "fitAvailability": dict(block_models.get("fitAvailability") or {}),
                "fitIdentity": block_models.get("fitIdentity"),
                "fitIdentityVersion": block_models.get("fitIdentityVersion"),
                "cacheStatus": block_models.get("cacheStatus"),
            }
            if block_models.get("hmm") is not None:
                events = []
                if isinstance(events_map, dict):
                    from . import role_events as role_event_store
                    raw_events = events_map.get(str(pid)) or events_map.get(pid) or []
                    # Resolve applicable event versions at the exact case
                    # origin; later corrections and missing known timestamps
                    # never enter historical role/HMM/calibration inputs.
                    events = list(role_event_store.resolve_rows(
                        raw_events, origin_dt)["events"])
                player_obj = {
                    "id": str(pid),
                    "team": context_row.get("team"),
                    "nbaTeamId": context_row.get("team"),
                }
                try:
                    case_team_rows = _team_rows_at(
                        team_history, target_day.isoformat(),
                        origin_dt if point_in_time else None)
                    case_pace = _pace_for_origin(
                        team_history, case_team_rows,
                        pace_by_game or {})
                    role_context = form_features.role_forecast_context(
                        prior_rows, player_obj, as_of=case_origin,
                        hmm_params=block_models["hmm"],
                        cutoff_date=target_day, target_date=target_day,
                        pace_by_game=case_pace, events=events)
                except Exception:
                    role_context = None
        profile = make_profile(prior_rows, context_row.get("team"), target_day,
                               role_context=role_context)
        if profile is None:
            report["counts"]["profileUnavailable"] += 1
            continue
        ctx_history = _team_rows_at(
            team_history, target_day.isoformat(),
            origin_dt if point_in_time else None)
        if matchup_by_case is not None:
            ctx = matchup_by_case(context_row, pid)
        else:
            ctx = ctx_history.context(
                context_row.get("team"), context_row.get("opponent"),
                context_row.get("date", target_day.isoformat()))
        closing_probability = None
        if (production and block_models.get("closing") is not None
                and profile.get("closingModel", {}).get("available")):
            home = context_row.get("home") or context_row.get("team")
            away = context_row.get("away") or context_row.get("opponent")
            try:
                closing_probability = closing_features.pregame_close_probability(
                    block_models["closing"], ctx_history,
                    str(home) if home is not None else None,
                    str(away) if away is not None else None,
                    target_day.isoformat())
            except Exception:
                closing_probability = None
        seed = entry["seed"]
        baseline_lines = samples(
            profile, seed, DRAWS, mode="quarter",
            count_stats=count_stats or (),
            closing_probability=closing_probability)
        base = np.sort([score(draw, scoring) for draw in baseline_lines])
        matchup = (np.sort([score(draw, scoring) for draw in
                            samples(profile, seed, DRAWS, mode="quarter",
                                    matchup=ctx,
                                    count_stats=count_stats or (),
                                    closing_probability=closing_probability)])
                   if ctx is not None else None)
        empirical = np.sort([score(draw, scoring) for draw in
                             samples(profile, seed, DRAWS, mode="empirical")])
        trials = {}
        if count_stats is None and (available := profile.get("countParameters")):
            trial_lines = samples(
                profile, seed, DRAWS, mode="quarter",
                count_stats=available,
                closing_probability=closing_probability)
            for stat in available:
                trials[stat] = [
                    count_quality(lines, stat, context_row.get(stat, 0))
                    for lines in (baseline_lines, trial_lines)]
        case_provenance = {
            "origin": case_origin,
            "predictionOrigin": case_origin,
            "knownDateBound": replay_origin.known_date_bound(
                case_origin, target_day, policy="strict"),
            "productionEquivalent": bool(production),
            "roleContextApplied": bool(role_context is not None),
            "matchupContextApplied": bool(ctx is not None),
            "closingProbabilityApplied": bool(
                closing_probability is not None
                and profile.get("closingModel", {}).get("available")),
            "closingProbability": closing_probability,
            "evidenceScope": {
                "contractVersion": getattr(
                    replay_origin, "SNAPSHOT_SCOPE_CONTRACT_VERSION",
                    "c24-league-season-scope-1"),
                "requestedLeague": scope_league,
                "requestedSeason": scope_season,
                "requestedRoster": scope_roster,
                "scoringSource": (
                    scoring_provenance.get("source")
                    if isinstance(scoring_provenance, dict) else None),
                "scoringStrictPointInTime": (
                    bool(scoring_provenance.get("strictPointInTime"))
                    if isinstance(scoring_provenance, dict) else False),
                "scoringWeightsSha256": scoring_scope,
                "scoringSnapshotDigest": (
                    scoring_provenance.get("snapshotDigest")
                    if isinstance(scoring_provenance, dict) else None),
            },
            "calibrationConfig": {
                "source": "uncalibrated_during_fit",
                "matchupEnabledInFit": bool(ctx is not None),
            },
            "caseId": case_meta["caseId"],
            "gameId": game,
            "playerId": pid,
            "targetDate": target_day_text,
            "scoringVersion": score_version,
            "modelVersion": model_version_value,
            "fitInformationCutoff": cutoff_meta["value"],
            "fitInformationCutoffBoundary": cutoff_meta["boundary"],
            "fitInformationCutoffDateOnly": bool(cutoff_meta["dateOnly"]),
            "fitInformationCutoffSource": cutoff_meta["source"],
            "fitInformationCutoffAuthoritative": bool(
                cutoff_meta["authoritativeCutoff"]),
            "labelAvailableAt": label.get("labelAvailableAt"),
            "labelRevisionId": label.get("labelRevisionId"),
            "labelRevisionHash": label.get("labelRevisionHash"),
            "labelStatus": status,
            "labelEligibility": label.get("labelEligibility"),
            "labelAuthority": label.get("labelAuthority"),
            "approximationLabels": list(dict.fromkeys(
                list(cutoff_meta.get("approximationLabels") or [])
                + list(label.get("approximationLabels") or [])
                + list((opportunity or {}).get("approximationLabels") or []))),
        }
        if isinstance(scoring_provenance, dict):
            case_provenance["scoringProvenance"] = {
                key: scoring_provenance.get(key)
                for key in (
                    "source", "strictPointInTime", "leagueId", "season",
                    "rosterId", "scoringVersion", "scoringWeightsSha256",
                    "snapshotDigest", "snapshotIssuedAt", "seasonProvisional",
                    "seasonBasis", "configurationClass", "scoringMode")
            }
        if opportunity is not None:
            opportunity_summary = {
                key: copy.deepcopy(opportunity.get(key))
                for key in ("caseId", "gameId", "playerId", "targetDate",
                            "predictionOrigin", "team", "opponent", "home",
                            "away", "tipoff", "opportunitySource",
                            "opportunityEvidence", "fixedPregame",
                            "authoritative", "diagnosticOnly",
                            "approximationLabels")
            }
            case_provenance["opportunity"] = opportunity_summary
            case_provenance["opportunitySource"] = opportunity.get(
                "opportunitySource")
            case_provenance["opportunityFixedPregame"] = bool(
                opportunity.get("fixedPregame"))
            case_provenance["opportunityDiagnosticOnly"] = bool(
                opportunity.get("diagnosticOnly"))
            case_provenance["opportunityAuthoritative"] = bool(
                opportunity.get("authoritative"))
            case_provenance["opportunityApproximationLabels"] = list(
                opportunity.get("approximationLabels") or [])
            case_provenance["diagnosticActualTargetMatched"] = bool(
                opportunity.get("opportunitySource")
                == "legacy_outcome_row_retrospective")
        else:
            case_provenance.setdefault(
                "opportunitySource", "legacy_outcome_row_retrospective")
            case_provenance.setdefault("opportunityFixedPregame", False)
            case_provenance.setdefault("opportunityDiagnosticOnly", True)
            case_provenance.setdefault("opportunityAuthoritative", False)
            case_provenance.setdefault(
                "opportunityApproximationLabels",
                ["OPPORTUNITY_FROM_LEGACY_OUTCOME_ROW_RETROSPECTIVE"])
            case_provenance.setdefault("diagnosticActualTargetMatched", True)
        case_provenance["targetLabel"] = label
        if block_provenance is not None:
            case_provenance["blockModels"] = block_provenance
        case = Case(
            target_day_text, pid, game, float(actual), base, matchup,
            empirical, np.random.default_rng(seed).random(), trials,
            provenance=case_provenance, label=label)
        if status == LABEL_AUTHORITATIVE:
            report["authoritativeCases"].append(case)
            report["counts"]["authoritativeCases"] += 1
            report["cases"].append(case)
            report["counts"]["casesReturned"] += 1
        elif status == LABEL_LEGACY_DIAGNOSTIC:
            report["legacyDiagnosticCases"].append(case)
            report["counts"]["legacyDiagnosticCases"] += 1
            if include_legacy_diagnostic:
                report["cases"].append(case)
                report["counts"]["casesReturned"] += 1
        elif status == LABEL_PROVISIONAL:
            report["provisionalCases"].append(case)
            report["counts"]["provisionalCases"] += 1
    # Convert Counter source counters to plain JSON-safe dictionaries.
    for key, value in list(report["sourceCounts"].items()):
        if isinstance(value, Counter):
            report["sourceCounts"][key] = dict(value)
    report["originEvidenceCounts"] = report["sourceCounts"]
    report["labelCounts"] = dict(report["counts"])
    report["provenance"]["caseCounts"] = dict(report["counts"])
    report["provenance"]["labelStatusCounts"] = dict(
        report["labelStatusCounts"])
    report["provenance"]["sourceCounts"] = copy.deepcopy(
        report["sourceCounts"])
    return report


def replay_cases(histories, team_history, scoring, through, max_cases=720,
                 focus=None, count_stats=None, *, origin=None,
                 point_in_time=True, matchup_by_case=None, production=True,
                 block_days=30, role_events=None, pace_by_game=None,
                 model_cache=None, fit_information_cutoff=None, fit_cutoff=None,
                 fit_cutoff_source=None, label_source=None,
                 completion_check=None, opportunities=None,
                 min_prior_games=DEFAULT_MIN_PRIOR_GAMES, model_version=None,
                 include_legacy_diagnostic=True, include_provisional_cases=False,
                 diagnostics=None, legacy_label_source=None,
                 league=None, season=None, roster=None,
                 scoring_provenance=None,
                 evidence_index=None, origin_context=False,
                 fallback_weights=None,
                 fallback_scoring_provenance=None,
                 target_dates=None, start=None, end=None, origins=None,
                 outcome_rows=None, allow_legacy_diagnostic=True,
                 label_hook=None):
    """Spread the sample over dates and players; each profile contains earlier games only.

    By default each target game is replayed at its chronological target-date
    origin (12:00 UTC): prior rows are filtered by appearance ``known_from``
    when present, so a later correction/revision cannot change an earlier
    case.  Legacy rows without ``known_from`` remain governed by the strict
    date cutoff.  Passing an explicit ``origin`` applies that single origin to
    every case (for bounded fixtures); production chronological replay should
    leave it unset.

    The target outcome is resolved separately as-of
    ``fit_information_cutoff`` (or a conservative date-only ``through`` for
    legacy direct callers).  Postgame targets observed after the prediction
    origin are admitted when their verified actual revision/completion was
    known by the fit cutoff.  Provisional scoring labels are returned only as
    a separately reported diagnostic set, never in the default case list.

    When ``production`` is true (the default), each case uses the same
    context as the deployment path: origin-known matchup context, a role-HMM
    fitted only from rows known strictly before the date block (passing a
    shared model cache avoids refitting the same block), and the pregame
    closing probability with closing-aware sampling.  Missing/degenerate
    prefix fits are left absent and labelled rather than substituted from
    later rows.
    """
    if evidence_index is not None or opportunities is not None or origin_context:
        from . import calibration_origin
        hook = label_hook
        if hook is None:
            hook = _c10a_origin_label_hook(
                label_source=label_source, histories=histories,
                evidence_index=evidence_index, through=through,
                fit_information_cutoff=(
                    fit_information_cutoff
                    if fit_information_cutoff is not None else fit_cutoff),
                fit_cutoff_source=fit_cutoff_source, scoring=scoring,
                completion_check=completion_check,
                model_version=model_version)
        return calibration_origin.replay_cases_origin(
            index=evidence_index, histories=histories,
            team_history=team_history, scoring=scoring, through=through,
            max_cases=max_cases, focus=focus, count_stats=count_stats,
            origin=origin, production=production, block_days=block_days,
            role_events=role_events, pace_by_game=pace_by_game,
            model_cache=model_cache,
            fit_information_cutoff=(
                fit_information_cutoff
                if fit_information_cutoff is not None else fit_cutoff),
            fit_cutoff_source=fit_cutoff_source, label_source=label_source,
            completion_check=completion_check, opportunities=opportunities,
            target_dates=target_dates, start=start, end=end, origins=origins,
            min_prior_games=min_prior_games, model_version=model_version,
            league=league, season=season, roster=roster,
            fallback_weights=fallback_weights,
            fallback_scoring_provenance=fallback_scoring_provenance,
            allow_legacy_diagnostic=allow_legacy_diagnostic,
            include_legacy_diagnostic=include_legacy_diagnostic,
            outcome_rows=outcome_rows, diagnostics=diagnostics,
            scoring_provenance=scoring_provenance,
            label_hook=hook)
    report = replay_cases_report(
        histories, team_history, scoring, through, max_cases=max_cases,
        focus=focus, count_stats=count_stats, origin=origin,
        point_in_time=point_in_time, matchup_by_case=matchup_by_case,
        production=production, block_days=block_days,
        role_events=role_events, pace_by_game=pace_by_game,
        model_cache=model_cache,
        fit_information_cutoff=fit_information_cutoff,
        fit_cutoff=fit_cutoff, fit_cutoff_source=fit_cutoff_source,
        label_source=label_source, completion_check=completion_check,
        opportunities=opportunities, min_prior_games=min_prior_games,
        model_version=model_version,
        include_label_records=bool(diagnostics is None),
        include_provisional_cases=include_provisional_cases,
        include_legacy_diagnostic=include_legacy_diagnostic,
        legacy_label_source=legacy_label_source,
        league=league, season=season, roster=roster,
        scoring_provenance=scoring_provenance,
        evidence_index=evidence_index, origin_context=origin_context,
        fallback_weights=fallback_weights,
        fallback_scoring_provenance=fallback_scoring_provenance,
        target_dates=target_dates, start=start, end=end, origins=origins,
        outcome_rows=outcome_rows,
        allow_legacy_diagnostic=allow_legacy_diagnostic,
        diagnostics=None, label_hook=label_hook)
    if diagnostics is not None:
        compact = _fit_diagnostics_from_report(
            report, cutoff_meta=report["fitInformationCutoff"],
            scoring=scoring)
        diagnostics.clear()
        diagnostics.update(compact)
    return CaseList(
        report["cases"],
        report=report,
        authoritativeCases=report["authoritativeCases"],
        legacyDiagnosticCases=report["legacyDiagnosticCases"],
        provisionalCases=report["provisionalCases"],
        provisionalLabels=report["provisionalLabels"],
        pendingLabels=report["pendingLabels"],
        excludedLabels=report["excludedLabels"],
        unavailableLabels=report["unavailableLabels"],
        counts=report["counts"],
        labelStatusCounts=report["labelStatusCounts"],
        labelEligibilityCounts=report["labelEligibilityCounts"],
        sourceCounts=report["sourceCounts"],
        fitInformationCutoff=report["fitInformationCutoff"])


def _fit_diagnostics_from_report(report, *, cutoff_meta, scoring):
    counts = dict(report.get("counts") or {})
    source_counts = copy.deepcopy(report.get("sourceCounts") or {})
    for key, value in list(source_counts.items()):
        if isinstance(value, Counter):
            source_counts[key] = dict(value)
    try:
        score_version = scoring_version(scoring)
    except (TypeError, ValueError):
        score_version = None
    return {
        "fitMetadataVersion": FIT_METADATA_VERSION,
        "caseLabelContractVersion": CASE_LABEL_CONTRACT_VERSION,
        "targetLabelContractVersion": TARGET_LABEL_CONTRACT_VERSION,
        "fitInformationCutoff": copy.deepcopy(cutoff_meta),
        "fitInformationCutoffValue": cutoff_meta.get("value"),
        "fitInformationCutoffBoundary": cutoff_meta.get("boundary"),
        "fitInformationCutoffDateOnly": bool(cutoff_meta.get("dateOnly")),
        "fitInformationCutoffSource": cutoff_meta.get("source"),
        "authoritativeCutoff": bool(cutoff_meta.get("authoritativeCutoff")),
        "scoringVersion": score_version,
        "counts": counts,
        "labelCounts": counts,
        "labelStatusCounts": dict(report.get("labelStatusCounts") or {}),
        "labelEligibilityCounts": dict(
            report.get("labelEligibilityCounts") or {}),
        "sourceCounts": source_counts,
        "labelPolicy": "authoritative_only_for_authoritative_fit",
        "legacyDiagnosticPolicy": (
            "released_compatible_diagnostic_only_when_date_only_cutoff"),
    }


def count_quality(lines, stat, actual):
    draws = np.sort([line[stat] for line in lines])
    n = len(draws)
    crps = np.abs(draws - actual).mean() - np.dot(2 * np.arange(n) - n + 1, draws) / n**2
    brier = np.mean([(float((draws >= k).mean()) - (actual >= k)) ** 2 for k in (1, 2)])
    return float(crps), float(brier)


def date_boundaries(cases):
    dates = sorted({case.day for case in cases})
    return (dates[int(len(dates) * .58)], dates[int(len(dates) * .78)]) if len(dates) >= 21 else None


def _json_safe(value):
    if isinstance(value, dict):
        return {str(key): _json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(item) for item in value]
    if isinstance(value, np.ndarray):
        return [_json_safe(item) for item in value.tolist()]
    if isinstance(value, np.generic):
        value = value.item()
    if isinstance(value, float) and not np.isfinite(value):
        return None
    return value


def _array_digest(value):
    if value is None:
        return None
    array = np.asarray(value, dtype=np.float64)
    digest = hashlib.sha256()
    digest.update(str(array.shape).encode())
    digest.update(array.astype("<f8").tobytes())
    return digest.hexdigest()


def _case_label_status(case):
    label = getattr(case, "label", None)
    if isinstance(label, dict) and label.get("labelStatus"):
        return label.get("labelStatus")
    provenance = getattr(case, "provenance", None)
    if isinstance(provenance, dict):
        if provenance.get("labelStatus"):
            return provenance["labelStatus"]
        target = provenance.get("targetLabel")
        if isinstance(target, dict) and target.get("labelStatus"):
            return target["labelStatus"]
    return None


def _case_allowed(case, *, allow_diagnostic=False):
    status = _case_label_status(case)
    if status is None:
        return True
    if status == "authoritative":
        return True
    if allow_diagnostic and status == "legacy_diagnostic":
        return True
    return False


def _case_identity(case, scoring_version_value=None):
    provenance = getattr(case, "provenance", None)
    provenance = provenance if isinstance(provenance, dict) else {}
    label = getattr(case, "label", None)
    label = label if isinstance(label, dict) else {}
    target = provenance.get("targetLabel")
    target = target if isinstance(target, dict) else {}
    case_id = (
        provenance.get("caseId") or provenance.get("case_id")
        or label.get("caseId") or target.get("caseId")
        or f"{case.day}|{case.pid}|{case.game}")
    origin = (
        provenance.get("predictionOrigin") or provenance.get("origin")
        or label.get("predictionOrigin") or target.get("predictionOrigin")
        or f"{case.day}T12:00:00+00:00")
    revision_id = (
        label.get("labelRevisionId") or provenance.get("labelRevisionId")
        or target.get("labelRevisionId"))
    revision_hash = (
        label.get("labelRevisionHash") or provenance.get("labelRevisionHash")
        or target.get("labelRevisionHash"))
    outcome_id = (
        f"{revision_id}:{revision_hash}" if revision_id or revision_hash
        else f"{case.day}|{case.game}|{case.pid}|outcome")
    scoring_value = (
        provenance.get("scoringVersion") or label.get("scoringVersion")
        or target.get("scoringVersion") or scoring_version_value)
    model_value = (
        provenance.get("modelVersion") or label.get("modelVersion")
        or target.get("modelVersion") or VERSION)
    return {
        "caseId": str(case_id),
        "gameId": str(case.game),
        "playerId": str(case.pid),
        "targetDate": str(case.day),
        "predictionOrigin": str(origin),
        "outcomeId": str(outcome_id),
        "labelStatus": _case_label_status(case),
        "scoringVersion": scoring_value,
        "modelVersion": model_value,
    }


def _sorted_cases(cases, scoring_version_value=None):
    return sorted(
        cases,
        key=lambda case: (
            str(case.day),
            _case_identity(case, scoring_version_value)["caseId"],
            str(case.game), str(case.pid)))


def _date_range(cases):
    dates = sorted({str(case.day) for case in cases})
    if not dates:
        return {"start": None, "end": None, "dateCount": 0}
    return {"start": dates[0], "end": dates[-1], "dateCount": len(dates)}


def _case_cohorts(cases, *, allow_diagnostic=False,
                  scoring_version_value=None):
    counts = Counter()
    allowed = []
    excluded = defaultdict(list)
    for case in cases:
        status = _case_label_status(case) or "unlabelled"
        counts[status] += 1
        if _case_allowed(case, allow_diagnostic=allow_diagnostic):
            allowed.append(case)
        else:
            excluded[status].append(
                _case_identity(case, scoring_version_value))
    report = {
        "labelStatusCounts": dict(sorted(counts.items())),
        "allowedCases": len(allowed),
        "excludedCases": sum(len(items) for items in excluded.values()),
        "excludedCaseIdsByStatus": {
            status: [item["caseId"] for item in items]
            for status, items in sorted(excluded.items())},
        "authoritativeCases": counts.get("authoritative", 0),
        "legacyDiagnosticCases": counts.get("legacy_diagnostic", 0),
        "provisionalCases": counts.get("provisional", 0),
        "pendingCases": counts.get("pending", 0),
        "excludedNonappearanceCases": counts.get("excluded_nonappearance", 0),
        "unavailableCases": counts.get("unavailable", 0),
        "unlabelledCompatibilityCases": counts.get("unlabelled", 0),
    }
    return allowed, report


def predeclare_selection(cases, *, through, scoring=None,
                         development_start=None, release_check_start=None,
                         frozen_before_outcomes=False,
                         source="derived_within_call", synthetic_fixture=False,
                         real_evidence=False, model_version=None,
                         historical_opened=None):
    """Predeclare the chronological selection and release-check partition.

    The returned object contains stable game/outcome identifiers, split
    cutoffs, sample minima, scoring/model identity, deterministic seed rules,
    the metric grid and the existing acceptance tolerances.  Callers may pass
    it to :func:`fit_release`; a caller-supplied predeclaration marked
    ``frozen_before_outcomes=True`` is the only way a later release block can
    be labelled as a predeclared release check rather than a retrospective
    diagnostic.
    """
    cases = list(cases)
    if development_start is not None or release_check_start is not None:
        if development_start is None or release_check_start is None:
            raise ValueError(
                "development_start and release_check_start must be supplied together")
        dev_start = date.fromisoformat(str(development_start)[:10]).isoformat()
        rel_start = date.fromisoformat(
            str(release_check_start)[:10]).isoformat()
    else:
        bounds = date_boundaries(cases)
        if bounds is None:
            return None
        dev_start, rel_start = bounds
    if dev_start >= rel_start:
        raise ValueError(
            "development partition must end before the release-check block")
    scoring_value = scoring_version(scoring) if scoring is not None else None
    ordered = _sorted_cases(cases, scoring_value)
    train = [case for case in ordered if case.day < dev_start]
    development = [
        case for case in ordered if dev_start <= case.day < rel_start]
    release = [case for case in ordered if case.day >= rel_start]

    def identities(items):
        return [_case_identity(case, scoring_value) for case in items]

    result = {
        "version": SELECTION_PRECLARATION_VERSION,
        "selectionGateVersion": SELECTION_GATE_VERSION,
        "source": source,
        "frozenBeforeOutcomes": bool(frozen_before_outcomes),
        "historicalOpened": (
            bool(historical_opened) if historical_opened is not None
            else not bool(frozen_before_outcomes)),
        "syntheticFixture": bool(synthetic_fixture),
        "realEvidence": bool(real_evidence),
        "scoringVersion": scoring_value,
        "modelVersion": model_version or VERSION,
        "through": through,
        "splits": {
            "developmentStart": dev_start,
            "releaseCheckStart": rel_start,
            "training": {
                "caseCount": len(train),
                "dateRange": _date_range(train),
                "cases": identities(train),
            },
            "development": {
                "caseCount": len(development),
                "dateRange": _date_range(development),
                "cases": identities(development),
            },
            "releaseCheck": {
                "caseCount": len(release),
                "dateRange": _date_range(release),
                "cases": identities(release),
            },
        },
        "fitCutoffs": {
            "trainingExclusiveEnd": dev_start,
            "developmentExclusiveEnd": rel_start,
            "selectionInformationCutoffExclusive": rel_start,
            "releaseCheckStart": rel_start,
            "deploymentRefitThrough": through,
        },
        "sampleMinima": dict(SAMPLE_MINIMA),
        "seeds": {
            "caseSeedRule": (
                "sha256(playerId:gameId)[:16] unless explicit origin"),
            "drawCount": DRAWS,
            "pitJitterRule": "numpy default_rng(seed).random()",
        },
        "metricGrid": copy.deepcopy(METRIC_GRID),
        "tolerances": copy.deepcopy(GATE_TOLERANCES),
        "selectionPolicy": dict(SELECTION_POLICY),
    }
    result = _json_safe(result)
    result["predeclarationSha256"] = replay_origin.canonical_sha256(result)
    return result


def _validate_predeclaration(predeclaration, allowed_cases, through, scoring):
    if not isinstance(predeclaration, dict):
        return False, "PREDECLARATION_NOT_A_MAPPING", None
    if predeclaration.get("version") != SELECTION_PRECLARATION_VERSION:
        return False, "PREDECLARATION_VERSION_MISMATCH", None
    splits = predeclaration.get("splits")
    if not isinstance(splits, dict):
        return False, "PREDECLARATION_MISSING_SPLIT", None
    try:
        dev_start = date.fromisoformat(
            str(splits.get("developmentStart"))[:10]).isoformat()
        rel_start = date.fromisoformat(
            str(splits.get("releaseCheckStart"))[:10]).isoformat()
    except Exception:
        return False, "PREDECLARATION_INVALID_SPLIT_DATE", None
    if dev_start >= rel_start:
        return False, "PREDECLARATION_NON_CHRONOLOGICAL_SPLIT", None
    scoring_value = scoring_version(scoring) if scoring is not None else None
    if (predeclaration.get("scoringVersion") is not None
            and scoring_value is not None
            and predeclaration.get("scoringVersion") != scoring_value):
        return False, "PREDECLARATION_SCORING_MISMATCH", None
    if predeclaration.get("modelVersion") not in (None, VERSION):
        return False, "PREDECLARATION_MODEL_VERSION_MISMATCH", None
    minima = predeclaration.get("sampleMinima")
    if isinstance(minima, dict):
        for key, minimum in SAMPLE_MINIMA.items():
            value = minima.get(key)
            if (isinstance(value, bool) or not isinstance(value, (int, float))
                    or value < minimum):
                return False, "PREDECLARATION_SAMPLE_MINIMA_REDUCED", None
    normalized = copy.deepcopy(predeclaration)
    normalized.setdefault("sampleMinima", dict(SAMPLE_MINIMA))
    canonical_blocks = {
        "metricGrid": METRIC_GRID,
        "tolerances": GATE_TOLERANCES,
        "selectionPolicy": SELECTION_POLICY,
        "seeds": {
            "caseSeedRule": (
                "sha256(playerId:gameId)[:16] unless explicit origin"),
            "drawCount": DRAWS,
            "pitJitterRule": "numpy default_rng(seed).random()",
        },
    }
    for key, canonical in canonical_blocks.items():
        if key in normalized and (
                replay_origin.canonical_json(_json_safe(normalized[key]))
                != replay_origin.canonical_json(_json_safe(canonical))):
            return False, f"PREDECLARATION_{key.upper()}_MISMATCH", None
        normalized.setdefault(key, _json_safe(canonical))
    ordered = _sorted_cases(allowed_cases, scoring_value)
    expected = {
        "training": [
            _case_identity(case, scoring_value)["caseId"]
            for case in ordered if case.day < dev_start],
        "development": [
            _case_identity(case, scoring_value)["caseId"]
            for case in ordered if dev_start <= case.day < rel_start],
        "releaseCheck": [
            _case_identity(case, scoring_value)["caseId"]
            for case in ordered if case.day >= rel_start],
    }
    for split, expected_ids in expected.items():
        entry = splits.get(split)
        if not isinstance(entry, dict) or "cases" not in entry:
            return False, "PREDECLARATION_MISSING_CASE_IDS", None
        declared_ids = [
            item.get("caseId") if isinstance(item, dict) else str(item)
            for item in entry.get("cases") or []]
        if declared_ids != expected_ids:
            return False, "PREDECLARATION_CASE_ID_MISMATCH", None
    normalized["splits"] = {
        **splits,
        "developmentStart": dev_start,
        "releaseCheckStart": rel_start,
    }
    return True, None, normalized


def _partition_cases(allowed_cases, predeclaration):
    splits = predeclaration["splits"]
    dev_start = splits["developmentStart"]
    rel_start = splits["releaseCheckStart"]
    ordered = _sorted_cases(allowed_cases)
    return (
        [case for case in ordered if case.day < dev_start],
        [case for case in ordered if dev_start <= case.day < rel_start],
        [case for case in ordered if case.day >= rel_start],
    )


def _source_digest(case, *, include_actual=False, include_count_trials=False,
                   scoring_version_value=None):
    payload = {
        "identity": _case_identity(case, scoring_version_value),
        "base": _array_digest(case.base),
        "matchup": _array_digest(case.matchup),
        "empirical": _array_digest(case.empirical),
        "pitJitter": round(float(case.pit_jitter), 12),
    }
    if include_actual:
        payload["actual"] = round(float(case.actual), 12)
    if include_count_trials:
        trials = {}
        for stat in sorted(getattr(case, "count_trials", {}) or {}):
            values = np.asarray(case.count_trials[stat], dtype=float)
            trials[stat] = [[round(float(x), 12) for x in row]
                            for row in values]
        payload["countTrials"] = trials
    return replay_origin.canonical_sha256(payload)


def _selection_digest(baseline_selection_cases,
                      candidate_selection_cases=None,
                      scoring_version_value=None):
    def entries(cases):
        return [
            {
                "caseId": _case_identity(
                    case, scoring_version_value)["caseId"],
                "digest": _source_digest(
                    case, include_actual=True, include_count_trials=True,
                    scoring_version_value=scoring_version_value),
            }
            for case in _sorted_cases(cases, scoring_version_value)]

    payload = {"baseline": entries(baseline_selection_cases)}
    if candidate_selection_cases is not None:
        payload["candidate"] = entries(candidate_selection_cases)
    return replay_origin.canonical_sha256(payload)


def _default_reference_config(thresholds):
    return {
        "countStats": [],
        "boxScoreCountStats": [],
        "matchupEnabled": False,
        "historicalWeight": 0.0,
        "calibrated": False,
        "cdfFrozenMap": None,
        "scoreThresholds": [float(value) for value in thresholds],
    }


def _config_manifest(config):
    cdf_map = _json_safe(config.get("cdfFrozenMap"))
    return {
        "countStats": list(config.get("countStats") or []),
        "boxScoreCountStats": list(config.get("boxScoreCountStats") or []),
        "matchupEnabled": bool(config.get("matchupEnabled")),
        "historicalWeight": float(config.get("historicalWeight") or 0.0),
        "calibrated": bool(config.get("calibrated")),
        "scoreThresholds": [
            float(value) for value in (config.get("scoreThresholds") or [])],
        "cdfFrozenMap": cdf_map,
        "cdfFrozenMapSha256": (
            replay_origin.canonical_sha256(cdf_map)
            if cdf_map is not None else None),
    }


def _distribution_for_config(case, config, *, include_calibration=True):
    matchup_flag = bool(config.get("matchupEnabled"))
    weight = float(config.get("historicalWeight") or 0.0)
    values = np.sort(np.asarray(
        distribution(case, matchup_flag, weight), dtype=float))
    if (include_calibration and config.get("calibrated")
            and config.get("cdfFrozenMap") is not None):
        values = np.sort(values[weighted_draws(
            values, config["cdfFrozenMap"])])
    return values


def _quality_from_distributions(items, threshold=22, thresholds=()):
    rows = []
    thresholds = list(thresholds)
    score_thresholds_used = list(dict.fromkeys(
        [float(threshold), *(float(value) for value in thresholds)]))
    beat_errors = {value: [] for value in score_thresholds_used}
    for actual, values in items:
        x = np.sort(np.asarray(values, dtype=float))
        n = len(x)
        if not n:
            continue
        crps = (
            np.abs(x - actual).mean()
            - np.dot(2 * np.arange(n) - n + 1, x) / n**2)
        lo, md, hi = np.quantile(x, [.25, .5, .75])
        brier = (float((x > threshold).mean()) - (actual > threshold)) ** 2
        for value in score_thresholds_used:
            beat_errors[value].append(
                (float((x > value).mean()) - (actual > value)) ** 2)
        rows.append((crps, abs(md - actual), lo <= actual <= hi, hi - lo, brier))
    if not rows:
        return {}
    result = dict(zip(
        ("crps", "medianMae", "iqrCoverage", "iqrMeanWidth", "thresholdBrier"),
        (round(float(value), 5) for value in np.mean(rows, axis=0))))
    if thresholds:
        result["beatOdds"] = [
            {
                "scoreToBeat": value,
                "brier": round(float(np.mean(beat_errors[value])), 5),
                "n": len(rows),
            }
            for value in (float(value) for value in thresholds)
        ]
    return result


def _select_fit_configuration(train, development, thresholds):
    def q(cases, *args, **kwargs):
        return quality(cases, *args, thresholds=thresholds, **kwargs)

    base = q(development)
    matchup = q(development, matchup=True)
    context_cases = sum(case.matchup is not None for case in development)
    candidates = {
        (context, weight): q(
            development, matchup=context, historical_weight=weight)
        for context in (False, True)
        if not context or context_cases >= len(development) * .8
        for weight in (0, .25, .5, .75)
    }
    proposed = min(
        candidates, key=lambda key: (candidates[key]["crps"], key))
    reasons = []
    if candidates[proposed]["crps"] >= base["crps"] * .998:
        proposed = False, 0
        reasons.append("MATCHUP_WEIGHT_NOT_IMPROVED_DEVELOPMENT")
    raw_validation = candidates[proposed]
    train_map = training_map(train, proposed[0], proposed[1])
    calibrated_validation = q(
        development, proposed[0], train_map,
        historical_weight=proposed[1])
    use_calibration = (
        abs(calibrated_validation["iqrCoverage"] - .5)
        < abs(raw_validation["iqrCoverage"] - .5)
        and calibrated_validation["crps"] <= raw_validation["crps"] * 1.015)
    if not use_calibration:
        reasons.append("CDF_CALIBRATION_NOT_SELECTED_DEVELOPMENT")
    frozen_map = (
        training_map(train + development, proposed[0], proposed[1])
        if use_calibration else None)
    selected_development = (
        calibrated_validation if use_calibration else raw_validation)
    detail = {
        "role": "development_selection",
        "selectionUsesReleaseCheckOutcomes": False,
        "baseMetrics": base,
        "matchupMetrics": matchup,
        "proposed": {
            "matchup": bool(proposed[0]),
            "historicalWeight": float(proposed[1]),
            "selectedOn": "development",
            "passedSelection": True,
            "developmentMetrics": raw_validation,
            "selectionMetrics": selected_development,
        },
        "candidates": {
            f"matchup={key[0]},historicalWeight={key[1]}": value
            for key, value in candidates.items()},
        "rawDevelopmentMetrics": raw_validation,
        "calibratedDevelopmentMetrics": calibrated_validation,
        "calibrationAssessment": {
            "fixedEarlierSplit": True,
            "mapFitRole": "training_only",
            "mapFitCases": len(train),
            "mapTrainOnlySha256": replay_origin.canonical_sha256(
                _json_safe(train_map)),
            "assessedOn": "development",
            "assessedCases": len(development),
            "selected": bool(use_calibration),
            "uncalibratedCrps": raw_validation["crps"],
            "calibratedCrps": calibrated_validation["crps"],
            "crpsToleranceRatio": 1.015,
            "coverageCloserToHalfRequired": True,
            "validationLabelsUsedOnlyForSelection": True,
        },
        "frozenMapFitRole": "training_plus_development",
        "frozenMapFitCases": len(train) + len(development),
        "frozenMapSha256": (
            replay_origin.canonical_sha256(frozen_map)
            if frozen_map is not None else None),
        "reasons": reasons,
    }
    return {
        "countStats": [],
        "boxScoreCountStats": [],
        "matchupEnabled": bool(proposed[0]),
        "historicalWeight": float(proposed[1]),
        "calibrated": bool(use_calibration),
        "cdfFrozenMap": frozen_map,
        "scoreThresholds": [float(value) for value in thresholds],
        "selectionDetail": detail,
        "selectionDevelopmentMetrics": selected_development,
    }


def _release_digest_payload(record, scoring_version_value=None):
    return {
        "identity": _case_identity(
            record["baselineCase"], scoring_version_value),
        "referenceDistributionSha256": _array_digest(record["reference"]),
        "candidateRawDistributionSha256": _array_digest(
            record["candidateRaw"]),
        "candidateDistributionSha256": _array_digest(record["candidate"]),
        "baselineSource": {
            "base": _array_digest(record["baselineCase"].base),
            "matchup": _array_digest(record["baselineCase"].matchup),
            "empirical": _array_digest(record["baselineCase"].empirical),
        },
        "candidateSource": {
            "base": _array_digest(record["candidateCase"].base),
            "matchup": _array_digest(record["candidateCase"].matchup),
            "empirical": _array_digest(record["candidateCase"].empirical),
        },
    }


def _build_frozen_release_records(release_cases, candidate_cases_by_id,
                                  candidate_config, reference_config,
                                  scoring_version_value=None):
    records = []
    unmatched = []
    for baseline_case in release_cases:
        identity = _case_identity(baseline_case, scoring_version_value)
        candidate_case = candidate_cases_by_id.get(identity["caseId"])
        if (candidate_case is None or _case_identity(
                candidate_case, scoring_version_value)["caseId"]
                != identity["caseId"]):
            unmatched.append(identity["caseId"])
            continue
        reference = _distribution_for_config(baseline_case, reference_config)
        candidate_raw = _distribution_for_config(
            candidate_case,
            {**candidate_config, "calibrated": False, "cdfFrozenMap": None},
            include_calibration=False)
        candidate = _distribution_for_config(candidate_case, candidate_config)
        record = {
            "identity": identity,
            "baselineCase": baseline_case,
            "candidateCase": candidate_case,
            "reference": reference,
            "candidateRaw": candidate_raw,
            "candidate": candidate,
        }
        payload = _release_digest_payload(record, scoring_version_value)
        record["digest"] = payload
        record["digestSha256"] = replay_origin.canonical_sha256(payload)
        records.append(record)
    return records, unmatched


def _build_fit_manifest(predeclaration, selection_summary,
                        candidate_config, reference_config, thresholds,
                        records, selection_digest_value, through,
                        scoring_version_value, source_provenance=None):
    release_digests = {
        record["identity"]["caseId"]: record["digestSha256"]
        for record in records}
    candidate_manifest = _config_manifest(candidate_config)
    reference_manifest = _config_manifest(reference_config)
    gate_settings = {
        "gateVersion": GATE_VERSION,
        "selectionGateVersion": SELECTION_GATE_VERSION,
        "sampleMinima": copy.deepcopy(predeclaration.get("sampleMinima")),
        "metricGrid": copy.deepcopy(predeclaration.get("metricGrid")),
        "tolerances": copy.deepcopy(predeclaration.get("tolerances")),
        "selectionPolicy": copy.deepcopy(
            predeclaration.get("selectionPolicy")),
        "seeds": copy.deepcopy(predeclaration.get("seeds")),
    }
    config_digests = {
        "candidateConfigSha256": replay_origin.canonical_sha256(
            _json_safe(candidate_manifest)),
        "referenceConfigSha256": replay_origin.canonical_sha256(
            _json_safe(reference_manifest)),
        "selectionSummarySha256": replay_origin.canonical_sha256(
            _json_safe(selection_summary)),
        "selectionSourceSha256": selection_digest_value,
        "predeclarationSha256": predeclaration.get("predeclarationSha256"),
        "splitsDigest": replay_origin.canonical_sha256(_json_safe({
            "splits": predeclaration.get("splits"),
            "fitCutoffs": predeclaration.get("fitCutoffs"),
        })),
        "thresholdsSha256": replay_origin.canonical_sha256(
            _json_safe([float(value) for value in thresholds])),
        "gateSettingsSha256": replay_origin.canonical_sha256(
            _json_safe(gate_settings)),
    }
    source_payload = (
        _json_safe(source_provenance)
        if source_provenance is not None else None)
    manifest = {
        "version": FIT_MANIFEST_VERSION,
        "selectionGateVersion": SELECTION_GATE_VERSION,
        "gateVersion": GATE_VERSION,
        "predeclaration": predeclaration,
        "predeclarationSha256": predeclaration.get("predeclarationSha256"),
        "scoringVersion": scoring_version_value,
        "modelVersion": VERSION,
        "through": through,
        "fitCutoffs": predeclaration.get("fitCutoffs"),
        "sampleMinima": predeclaration.get("sampleMinima"),
        "metricGrid": predeclaration.get("metricGrid"),
        "tolerances": predeclaration.get("tolerances"),
        "selectionPolicy": predeclaration.get("selectionPolicy"),
        "gateSettings": _json_safe(gate_settings),
        "candidateConfig": candidate_manifest,
        "referenceConfig": reference_manifest,
        "configDigests": _json_safe(config_digests),
        "scoreThresholds": [float(value) for value in thresholds],
        "selection": _json_safe(selection_summary),
        "selectionFrozenPredictions": {
            "digestSha256": selection_digest_value,
            "role": "training_and_development_only",
        },
        "releaseCheckFrozenPredictions": {
            "caseCount": len(records),
            "digests": release_digests,
            "digestsSha256": replay_origin.canonical_sha256(release_digests),
            "predictionSource": "candidate_and_reference_distributions_frozen_before_release_evaluation",
        },
        "sourceProvenance": source_payload,
        "sourceProvenanceSha256": (
            replay_origin.canonical_sha256(source_payload)
            if source_payload is not None else None),
        "frozenBeforeReleaseCheckEvaluation": True,
        "releaseCheckOutcomesIncludedInManifest": False,
    }
    manifest = _json_safe(manifest)
    manifest["manifestSha256"] = replay_origin.canonical_sha256(manifest)
    return manifest


def _evaluate_release_gate(records, release_cases, candidate_config,
                           reference_config, thresholds, predeclaration,
                           manifest, unmatched_release_case_ids,
                           scoring_version_value=None):
    actual_items = [
        (float(record["baselineCase"].actual), record) for record in records]
    reference_metrics = _quality_from_distributions(
        [(actual, record["reference"]) for actual, record in actual_items],
        thresholds=thresholds)
    candidate_metrics = _quality_from_distributions(
        [(actual, record["candidate"]) for actual, record in actual_items],
        thresholds=thresholds)
    candidate_raw_metrics = _quality_from_distributions(
        [(actual, record["candidateRaw"]) for actual, record in actual_items],
        thresholds=thresholds)
    unchanged = all(
        replay_origin.canonical_sha256(
            _release_digest_payload(record, scoring_version_value))
        == record["digestSha256"]
        for record in records)
    rules = []
    selected_stats = list(candidate_config.get("boxScoreCountStats") or [])
    release_channel_metrics = {}
    if selected_stats:
        channel_entries = []
        for stat in selected_stats:
            pairs = [
                case.count_trials[stat] for case in release_cases
                if stat in getattr(case, "count_trials", {})]
            rare = stat in {"blk", "stl"}
            if len(pairs) < MIN_HOLDOUT:
                entry = {
                    "stat": stat,
                    "role": "release_check",
                    "releaseCheckCases": len(pairs),
                    "requiredCases": MIN_HOLDOUT,
                    "rare": rare,
                    "passed": False,
                    "reason": "INSUFFICIENT_RELEASE_CHECK_CASES",
                }
            else:
                means = np.mean(np.asarray(pairs, dtype=float), axis=0)
                passed = bool(
                    means[1, 0] <= means[0, 0]
                    and (not rare or means[1, 1] <= means[0, 1]))
                entry = {
                    "stat": stat,
                    "role": "release_check",
                    "releaseCheckCases": len(pairs),
                    "releaseCheckCrps": means[:, 0].round(5).tolist(),
                    "releaseCheckBrierAtLeastOneOrTwo": (
                        means[:, 1].round(5).tolist()),
                    "rare": rare,
                    "passed": passed,
                    "reason": (None if passed else
                               ("RELEASE_CHECK_BRIER_NOT_NON_WORSENING"
                                if rare and means[1, 1] > means[0, 1]
                                else "RELEASE_CHECK_CRPS_NOT_NON_WORSENING")),
                }
            release_channel_metrics[stat] = entry
            channel_entries.append(entry)
        rules.append({
            "rule": "countChannels",
            "applicable": True,
            "passed": all(entry["passed"] for entry in channel_entries),
            "tolerance": copy.deepcopy(GATE_TOLERANCES["countChannels"]),
            "stats": channel_entries,
            "failedStats": [
                entry["stat"] for entry in channel_entries
                if not entry["passed"]],
        })
    else:
        rules.append({
            "rule": "countChannels",
            "applicable": False,
            "passed": True,
            "reason": "NO_COUNT_CHANNELS_SELECTED",
        })
    if candidate_config.get("countStats"):
        passed = bool(
            candidate_metrics
            and reference_metrics
            and candidate_metrics["crps"] <= reference_metrics["crps"]
            and candidate_metrics["thresholdBrier"]
            <= reference_metrics["thresholdBrier"])
        rules.append({
            "rule": "combinedCountArm",
            "applicable": True,
            "passed": passed,
            "tolerance": copy.deepcopy(GATE_TOLERANCES["combinedCountArm"]),
            "candidate": candidate_metrics,
            "reference": reference_metrics,
            "reason": (None if passed else
                       "CANDIDATE_WORSE_THAN_REFERENCE_ON_RELEASE_CHECK"),
        })
    else:
        rules.append({
            "rule": "combinedCountArm",
            "applicable": False,
            "passed": True,
            "reason": "NO_COMBINED_COUNT_ARM_SELECTED",
        })
    if (candidate_config.get("matchupEnabled")
            or candidate_config.get("historicalWeight")):
        passed = bool(
            candidate_raw_metrics
            and reference_metrics
            and candidate_raw_metrics["crps"]
            <= reference_metrics["crps"] * 1.01
            and candidate_raw_metrics["thresholdBrier"]
            <= reference_metrics["thresholdBrier"] * 1.05)
        rules.append({
            "rule": "matchupWeight",
            "applicable": True,
            "passed": passed,
            "tolerance": copy.deepcopy(GATE_TOLERANCES["matchupWeight"]),
            "candidateRaw": candidate_raw_metrics,
            "reference": reference_metrics,
            "reason": (None if passed else
                       "MATCHUP_WEIGHT_WORSE_THAN_REFERENCE_ON_RELEASE_CHECK"),
        })
    else:
        rules.append({
            "rule": "matchupWeight",
            "applicable": False,
            "passed": True,
            "reason": "NO_MATCHUP_OR_HISTORICAL_WEIGHT_SELECTED",
        })
    if candidate_config.get("calibrated"):
        passed = bool(
            candidate_metrics
            and candidate_raw_metrics
            and candidate_metrics["crps"]
            <= candidate_raw_metrics["crps"] * 1.02
            and abs(candidate_metrics["iqrCoverage"] - .5)
            <= abs(candidate_raw_metrics["iqrCoverage"] - .5))
        rules.append({
            "rule": "cdfCalibration",
            "applicable": True,
            "passed": passed,
            "tolerance": copy.deepcopy(GATE_TOLERANCES["cdfCalibration"]),
            "candidate": candidate_metrics,
            "candidateRaw": candidate_raw_metrics,
            "reason": (None if passed else
                       "CDF_CALIBRATION_WORSE_THAN_UNCALIBRATED_ON_RELEASE_CHECK"),
        })
    else:
        rules.append({
            "rule": "cdfCalibration",
            "applicable": False,
            "passed": True,
            "reason": "NO_CDF_CALIBRATION_SELECTED",
        })
    sample_ok = len(records) >= MIN_HOLDOUT
    rules.append({
        "rule": "matchedReleaseCheckSample",
        "applicable": True,
        "passed": bool(sample_ok),
        "matchedCases": len(records),
        "requiredCases": MIN_HOLDOUT,
        "unmatchedCaseCount": len(unmatched_release_case_ids),
        "reason": (None if sample_ok else
                   "INSUFFICIENT_RELEASE_CHECK_MATCHED_SAMPLE"),
    })
    if not unchanged:
        rules.append({
            "rule": "frozenPredictionIntegrity",
            "applicable": True,
            "passed": False,
            "reason": "FROZEN_PREDICTIONS_CHANGED",
        })
    applicable = [rule for rule in rules if rule.get("applicable")]
    gate_passed = bool(
        sample_ok and unchanged
        and all(rule["passed"] for rule in applicable))
    failed_reasons = [
        rule.get("reason") or rule["rule"]
        for rule in applicable if not rule["passed"]]
    candidate_changes = bool(
        candidate_config.get("countStats")
        or candidate_config.get("boxScoreCountStats")
        or candidate_config.get("matchupEnabled")
        or candidate_config.get("historicalWeight")
        or candidate_config.get("calibrated"))
    if not gate_passed:
        released_config = copy.deepcopy(reference_config)
        released_metrics = reference_metrics
        retained_default = True
        gate_status = "CANDIDATE_FAILED_RELEASE_GATE_DEFAULT_RETAINED"
    elif not candidate_changes:
        released_config = copy.deepcopy(reference_config)
        released_metrics = reference_metrics
        retained_default = True
        gate_status = "NO_CANDIDATE_SELECTED_DEFAULT_RETAINED"
    else:
        released_config = copy.deepcopy(candidate_config)
        released_metrics = candidate_metrics
        retained_default = False
        gate_status = "CANDIDATE_PASSED_RELEASE_GATE"
    untouched_claim = bool(
        predeclaration.get("source") in {
            "caller_supplied", "fixture_predeclared"}
        and predeclaration.get("frozenBeforeOutcomes")
        and not predeclaration.get("historicalOpened", False))
    synthetic = bool(predeclaration.get("syntheticFixture"))
    real_evidence = bool(predeclaration.get("realEvidence"))
    if synthetic:
        evidence_class = "synthetic_fixture_contract_only"
        accuracy_claim_status = "not_real_evidence_synthetic_fixture_only"
        independent_estimate = False
    elif untouched_claim:
        evidence_class = "predeclared_release_check"
        accuracy_claim_status = (
            "predeclared_release_check_real_evidence_declared"
            if real_evidence else
            "predeclared_release_check_no_real_evidence_declaration")
        independent_estimate = bool(real_evidence)
    else:
        evidence_class = "historical_retrospective_diagnostic"
        accuracy_claim_status = (
            "no_independent_accuracy_claim_retrospective_diagnostic")
        independent_estimate = False
    release_check = {
        "version": GATE_VERSION,
        "selectionGateVersion": SELECTION_GATE_VERSION,
        "role": "later_matched_release_check",
        "selectionRole": "training_plus_development_selection",
        "releaseCheckRole": "frozen_candidate_vs_reference_release_check",
        "untouchedReleaseCheck": untouched_claim,
        "untouchedClaimSource": (
            "caller_declared_frozen_before_outcomes"
            if untouched_claim else "not_declared_frozen_before_outcomes"),
        "historicalRetrospective": not untouched_claim,
        "syntheticFixture": synthetic,
        "realEvidence": real_evidence,
        "evidenceClass": evidence_class,
        "accuracyClaimStatus": accuracy_claim_status,
        "independentPerformanceEstimate": independent_estimate,
        "performanceClaim": "frozen_selection_model_release_check_only",
        "gateVersion": GATE_VERSION,
        "gatePassed": gate_passed,
        "gateStatus": gate_status,
        "failedReasons": failed_reasons,
        "rules": rules,
        "matchedCaseCount": len(records),
        "matchedCaseIds": [
            record["identity"]["caseId"] for record in records],
        "unmatchedCandidateCaseIds": list(unmatched_release_case_ids),
        "dateRange": _date_range(release_cases),
        "candidateMetrics": candidate_metrics,
        "referenceMetrics": reference_metrics,
        "candidateRawMetrics": candidate_raw_metrics,
        "releasedMetrics": released_metrics,
        "baselineMetrics": reference_metrics,
        "countChannelMetrics": release_channel_metrics,
        "candidateConfig": _config_manifest(candidate_config),
        "referenceConfig": _config_manifest(reference_config),
        "releasedConfig": _config_manifest(released_config),
        "retainedDefault": retained_default,
        "frozenPredictionsPreserved": unchanged,
        "frozenPredictionDigestsSha256": manifest.get(
            "releaseCheckFrozenPredictions", {}).get("digestsSha256"),
        "frozenPredictionCaseCount": len(records),
        "releaseCheckOutcomesUsedInSelection": False,
        "releaseCheckOutcomesUsedInFrozenPredictions": False,
        "deploymentRefitMetricsClaimed": False,
        "scoringVersion": scoring_version_value,
        "modelVersion": VERSION,
        "metricGrid": predeclaration.get("metricGrid"),
        "tolerances": predeclaration.get("tolerances"),
        "fitCutoffs": predeclaration.get("fitCutoffs"),
        "manifestSha256": manifest.get("manifestSha256"),
        "predeclarationSha256": predeclaration.get(
            "predeclarationSha256"),
    }
    return {
        "releaseCheck": release_check,
        "releasedConfig": released_config,
        "releasedMetrics": released_metrics,
        "referenceMetrics": reference_metrics,
        "candidateMetrics": candidate_metrics,
        "candidateRawMetrics": candidate_raw_metrics,
        "gatePassed": gate_passed,
        "gateStatus": gate_status,
        "retainedDefault": retained_default,
    }


def _deployment_refit(all_allowed_cases, released_config, through,
                      manifest, predeclaration, training_count,
                      development_count, release_count):
    if not released_config.get("calibrated"):
        return None, {
            "version": FIT_MANIFEST_VERSION,
            "performed": False,
            "conditionalOnFixedSelectionPolicy": True,
            "reason": (
                "DEFAULT_PRIOR_RETAINED" if not any((
                    released_config.get("countStats"),
                    released_config.get("boxScoreCountStats"),
                    released_config.get("matchupEnabled"),
                    released_config.get("historicalWeight"),
                    released_config.get("calibrated")))
                else "RELEASED_CONFIGURATION_UNCALIBRATED"),
            "fitCutoff": through,
            "policyFrozenManifestSha256": manifest.get("manifestSha256"),
            "usesReleaseCheckOutcomes": False,
            "performanceClaim": "none_requires_future_outcomes",
            "releaseCheckMetricsDescribeDeploymentRefit": False,
            "note": (
                "Release-check metrics describe the frozen selection-time "
                "model. A subsequently refitted model requires future "
                "outcomes for any performance claim."),
        }
    deployment_map = training_map(
        all_allowed_cases, released_config.get("matchupEnabled"),
        released_config.get("historicalWeight"))
    manifest_map = released_config.get("cdfFrozenMap")
    deployment_info = {
        "version": FIT_MANIFEST_VERSION,
        "performed": True,
        "conditionalOnFixedSelectionPolicy": True,
        "fitCutoff": through,
        "policyFrozenManifestSha256": manifest.get("manifestSha256"),
        "predeclarationSha256": predeclaration.get("predeclarationSha256"),
        "fitRole": "conditional_deployment_refit_after_release_gate",
        "casesUsed": {
            "training": training_count,
            "development": development_count,
            "releaseCheck": release_count,
            "total": len(all_allowed_cases),
        },
        "dateRange": _date_range(all_allowed_cases),
        "includesReleaseCheckOutcomes": bool(release_count),
        "usesReleaseCheckOutcomes": bool(release_count),
        "frozenSelectionMapSha256": (
            replay_origin.canonical_sha256(_json_safe(manifest_map))
            if manifest_map is not None else None),
        "deploymentCdfSha256": replay_origin.canonical_sha256(
            _json_safe(deployment_map)),
        "deploymentMapEqualsFrozenSelectionMap": bool(
            manifest_map is not None
            and replay_origin.canonical_sha256(_json_safe(manifest_map))
            == replay_origin.canonical_sha256(_json_safe(deployment_map))),
        "performanceClaim": "none_requires_future_outcomes",
        "releaseCheckMetricsDescribeDeploymentRefit": False,
        "note": (
            "Deployment CDF was refitted through the later cutoff only after "
            "the selection policy and release gate were fixed. Its "
            "performance is unclaimed until future outcomes exist."),
    }
    return deployment_map, deployment_info


def choose_count_stats(cases, *, allow_diagnostic=False, predeclaration=None):
    allowed, _ = _case_cohorts(
        cases, allow_diagnostic=allow_diagnostic)
    allowed = _sorted_cases(allowed)
    if predeclaration is not None:
        splits = (predeclaration.get("splits")
                  if isinstance(predeclaration, dict) else None)
        if not isinstance(splits, dict):
            return [], {}
        dev_start = splits.get("developmentStart")
        release_start = splits.get("releaseCheckStart")
    else:
        bounds = date_boundaries(allowed)
        if bounds is None:
            return [], {}
        dev_start, release_start = bounds
    result = {}
    selected = []
    for stat in PERIOD_COUNTS:
        development = [
            case.count_trials[stat] for case in allowed
            if dev_start <= case.day < release_start
            and stat in getattr(case, "count_trials", {})]
        rare = stat in {"blk", "stl"}
        if len(development) < MIN_HOLDOUT:
            result[stat] = {
                "selectionRole": "development",
                "developmentCases": len(development),
                "requiredCases": MIN_HOLDOUT,
                "rare": rare,
                "passed": False,
                "reason": "INSUFFICIENT_DEVELOPMENT_CASES",
            }
            continue
        means = np.mean(np.asarray(development, dtype=float), axis=0)
        accepted = bool(
            means[1, 0] < .998 * means[0, 0]
            and (not rare or means[1, 1] <= means[0, 1]))
        result[stat] = {
            "selectionRole": "development",
            "developmentCases": len(development),
            "developmentCrps": means[:, 0].round(5).tolist(),
            "developmentBrierAtLeastOneOrTwo": (
                means[:, 1].round(5).tolist()),
            "rare": rare,
            "passed": accepted,
            "reason": (None if accepted else
                       ("DEVELOPMENT_BRIER_NOT_NON_WORSENING"
                        if rare and means[1, 1] > means[0, 1]
                        else "DEVELOPMENT_CRPS_NOT_IMPROVED")),
            "selectionUsesReleaseCheckOutcomes": False,
        }
        if accepted:
            selected.append(stat)
    return selected, result


def _predeclaration_diagnostics(predeclaration, cohorts, train, development,
                                release, status_reason=None):
    return {
        "version": SELECTION_PRECLARATION_VERSION,
        "selectionGateVersion": SELECTION_GATE_VERSION,
        "predeclaration": predeclaration,
        "labelCohorts": cohorts,
        "sampleCounts": {
            "training": len(train),
            "development": len(development),
            "releaseCheck": len(release),
        },
        "sampleMinima": dict(SAMPLE_MINIMA),
        "splitDates": (
            {
                "developmentStart": predeclaration["splits"][
                    "developmentStart"],
                "releaseCheckStart": predeclaration["splits"][
                    "releaseCheckStart"],
            }
            if isinstance(predeclaration, dict) and "splits" in predeclaration
            else None),
        "diagnosticOnly": True,
        "releasedFallbackRetained": True,
        "reason": status_reason,
        "fitResultAvailable": False,
    }


def _evidence_scope_contract(league, season, roster, scoring_provenance):
    """Canonical requested-scope / scoring provenance summary (C24/C12)."""
    score_scope_league = (
        replay_origin._scope_text(league)
        if hasattr(replay_origin, "_scope_text") else
        (str(league).strip() if league is not None and str(league).strip()
         else None))
    score_scope_season = (
        replay_origin._scope_season(season)[0]
        if hasattr(replay_origin, "_scope_season") else
        (str(season).strip() if season is not None and str(season).strip()
         else None))
    score_scope_roster = (str(roster).strip() if roster is not None
                          and str(roster).strip() else None)
    return {
        "contractVersion": getattr(
            replay_origin, "SNAPSHOT_SCOPE_CONTRACT_VERSION",
            "c24-league-season-scope-1"),
        "requestedLeague": score_scope_league,
        "requestedSeason": score_scope_season,
        "requestedRoster": score_scope_roster,
        "scoringSource": (
            scoring_provenance.get("source")
            if isinstance(scoring_provenance, dict) else None),
        "scoringStrictPointInTime": (
            bool(scoring_provenance.get("strictPointInTime"))
            if isinstance(scoring_provenance, dict) else False),
        "scoringWeightsSha256": (
            scoring_provenance.get("scoringWeightsSha256")
            if isinstance(scoring_provenance, dict) else None),
        "scoringSnapshotDigest": (
            scoring_provenance.get("snapshotDigest")
            if isinstance(scoring_provenance, dict) else None),
    }


def _release_source_provenance(*, kind, league, season, roster,
                               scoring_provenance, cutoff_meta, extra=None):
    """Frozen source/cutoff/scope/scoring identity for a fit manifest."""
    payload = {
        "kind": str(kind),
        "scope": _evidence_scope_contract(
            league, season, roster, scoring_provenance),
        "fitInformationCutoff": cutoff_meta.get("value"),
        "fitInformationCutoffBoundary": cutoff_meta.get("boundary"),
        "fitInformationCutoffDateOnly": bool(cutoff_meta.get("dateOnly")),
        "fitInformationCutoffSource": cutoff_meta.get("source"),
        "fitInformationCutoffAuthoritative": bool(
            cutoff_meta.get("authoritativeCutoff")),
        "scoringProvenanceSha256": (
            replay_origin.canonical_sha256(_json_safe(scoring_provenance))
            if scoring_provenance is not None else None),
    }
    if extra:
        payload.update(_json_safe(extra))
    return _json_safe(payload)


def _prepare_release_selection(
        cases, *, through=None, scoring=None, scoring_value=None,
        predeclaration=None, allow_diagnostic=False,
        synthetic_fixture=False, real_evidence=False):
    """Shared C12 filter, predeclaration validation and chronological split.

    Used by both the direct ``fit_release`` path and the origin-aware
    ``calibration_origin.fit_release_origin`` path so both entry points
    enforce the same label-cohort, predeclaration and sample-minimum rules.
    """
    allowed, cohorts = _case_cohorts(
        cases, allow_diagnostic=allow_diagnostic,
        scoring_version_value=scoring_value)
    allowed = _sorted_cases(allowed, scoring_value)
    result = {
        "allowed": allowed,
        "cohorts": cohorts,
        "predeclaration": None,
        "reason": None,
        "train": [],
        "development": [],
        "release": [],
    }
    if predeclaration is None:
        predeclaration_value = predeclare_selection(
            allowed, through=through, scoring=scoring,
            source=("fixture_predeclared" if synthetic_fixture
                    else "derived_within_call"),
            frozen_before_outcomes=False,
            synthetic_fixture=synthetic_fixture,
            real_evidence=real_evidence)
    else:
        predeclaration_value = predeclaration
    if predeclaration_value is None:
        result["reason"] = "INSUFFICIENT_LABEL_DATE_BLOCKS"
        return result
    if predeclaration is not None:
        valid, reason, normalized = _validate_predeclaration(
            predeclaration_value, allowed, through, scoring)
        if not valid:
            result["predeclaration"] = predeclaration_value
            result["reason"] = reason
            return result
        predeclaration_value = normalized
    if predeclaration is None and synthetic_fixture:
        # Keep the fixture source label on derived predeclarations.
        predeclaration_value = copy.deepcopy(predeclaration_value or {})
        if predeclaration_value:
            predeclaration_value["source"] = "fixture_predeclared"
            predeclaration_value["syntheticFixture"] = True
            predeclaration_value.pop("predeclarationSha256", None)
            predeclaration_value["predeclarationSha256"] = (
                replay_origin.canonical_sha256(predeclaration_value))
    train, development, release = _partition_cases(
        allowed, predeclaration_value)
    result.update({
        "predeclaration": predeclaration_value,
        "train": train,
        "development": development,
        "release": release,
    })
    sample_reason = None
    if len(train) < MIN_TRAIN:
        sample_reason = "INSUFFICIENT_TRAINING_SAMPLE"
    elif len(development) < MIN_HOLDOUT:
        sample_reason = "INSUFFICIENT_DEVELOPMENT_SAMPLE"
    elif len(release) < MIN_HOLDOUT:
        sample_reason = "INSUFFICIENT_RELEASE_CHECK_SAMPLE"
    result["reason"] = sample_reason
    return result


def _select_release_candidate(
        allowed, train, development, predeclaration_value, *,
        release=None, scoring_value=None, allow_diagnostic=False,
        trial_cases_provider):
    """Shared C12 training/development-only configuration and arm selection.

    Count channels are selected from development cases only.  When channels
    are selected the combined count arm is replayed once and compared against
    the common no-count comparator on identical eligible case IDs; release
    check outcomes are never consulted.  Returns the frozen candidate and
    reference configurations, manifest selection summary and frozen source
    digests for the single later release gate.
    """
    thresholds = score_thresholds(
        [case.actual for case in train]) or [22.0]
    selection_cases = train + development
    stat_selection, count_trials = choose_count_stats(
        selection_cases, allow_diagnostic=allow_diagnostic,
        predeclaration=predeclaration_value)
    baseline_selection = _select_fit_configuration(
        train, development, thresholds)
    trial_allowed = None
    trial_selection = None
    trial_selection_cases = None
    trial_train = []
    trial_development = []
    combined_selection = {
        "role": "development_selection",
        "selectedStats": list(stat_selection),
        "stats": count_trials,
        "combinedCountArmSelected": False,
        "selectionUsesReleaseCheckOutcomes": False,
        "tolerance": copy.deepcopy(
            GATE_TOLERANCES["combinedCountArm"]),
    }
    if stat_selection:
        trial_all = trial_cases_provider(list(stat_selection))
        trial_allowed, trial_cohorts = _case_cohorts(
            trial_all, allow_diagnostic=allow_diagnostic,
            scoring_version_value=scoring_value)
        trial_allowed = _sorted_cases(trial_allowed, scoring_value)
        trial_train, trial_development, trial_release = _partition_cases(
            trial_allowed, predeclaration_value)
        trial_selection_cases = trial_train + trial_development
        combined_selection["candidateCohorts"] = trial_cohorts
        combined_selection["sampleCounts"] = {
            "training": len(trial_train),
            "development": len(trial_development),
            "releaseCheck": len(trial_release),
        }
        if (len(trial_train) < MIN_TRAIN
                or len(trial_development) < MIN_HOLDOUT):
            combined_selection["reason"] = (
                "COMBINED_COUNT_ARM_SELECTION_INSUFFICIENT_SAMPLE")
        else:
            baseline_train_ids = [
                _case_identity(case, scoring_value)["caseId"]
                for case in train]
            baseline_development_ids = [
                _case_identity(case, scoring_value)["caseId"]
                for case in development]
            trial_train_ids = [
                _case_identity(case, scoring_value)["caseId"]
                for case in trial_train]
            trial_development_ids = [
                _case_identity(case, scoring_value)["caseId"]
                for case in trial_development]
            ids_match = (
                baseline_train_ids == trial_train_ids
                and baseline_development_ids == trial_development_ids)
            baseline_train_set = set(baseline_train_ids)
            trial_train_set = set(trial_train_ids)
            baseline_development_set = set(baseline_development_ids)
            trial_development_set = set(trial_development_ids)
            combined_selection["caseIdMatch"] = {
                "identical": bool(ids_match),
                "training": {
                    "baselineCount": len(baseline_train_ids),
                    "candidateCount": len(trial_train_ids),
                    "missingCandidateCaseIds": [
                        item for item in baseline_train_ids
                        if item not in trial_train_set],
                    "unexpectedCandidateCaseIds": [
                        item for item in trial_train_ids
                        if item not in baseline_train_set],
                },
                "development": {
                    "baselineCount": len(baseline_development_ids),
                    "candidateCount": len(trial_development_ids),
                    "missingCandidateCaseIds": [
                        item for item in baseline_development_ids
                        if item not in trial_development_set],
                    "unexpectedCandidateCaseIds": [
                        item for item in trial_development_ids
                        if item not in baseline_development_set],
                },
            }
            if not ids_match:
                combined_selection["reason"] = (
                    "COMBINED_COUNT_ARM_CASE_ID_MISMATCH")
            else:
                trial_selection = _select_fit_configuration(
                    trial_train, trial_development, thresholds)
        if trial_selection is not None:
            base_dev_metrics = baseline_selection[
                "selectionDevelopmentMetrics"]
            trial_dev_metrics = trial_selection[
                "selectionDevelopmentMetrics"]
            combined_count_arm_selected = bool(
                trial_dev_metrics
                and base_dev_metrics
                and trial_dev_metrics["crps"] <= base_dev_metrics["crps"]
                and trial_dev_metrics["thresholdBrier"]
                <= base_dev_metrics["thresholdBrier"])
            combined_selection["combinedCountArmSelected"] = (
                combined_count_arm_selected)
            combined_selection["baselineDevelopmentMetrics"] = (
                base_dev_metrics)
            combined_selection["candidateDevelopmentMetrics"] = (
                trial_dev_metrics)
            if not combined_count_arm_selected:
                combined_selection["reason"] = (
                    "COMBINED_COUNT_ARM_NOT_BETTER_ON_DEVELOPMENT")
        elif combined_selection.get("reason") is None:
            combined_selection["reason"] = (
                "COMBINED_COUNT_ARM_SELECTION_INSUFFICIENT_SAMPLE")
    candidate_config = copy.deepcopy(baseline_selection)
    candidate_config.pop("selectionDetail", None)
    candidate_config.pop("selectionDevelopmentMetrics", None)
    candidate_config["boxScoreCountStats"] = list(stat_selection)
    candidate_config["countStats"] = []
    candidate_cases_by_id = {
        _case_identity(case, scoring_value)["caseId"]: case
        for case in allowed}
    combined_selected = bool(
        stat_selection and combined_selection.get(
            "combinedCountArmSelected") and trial_selection is not None
        and trial_allowed is not None)
    if combined_selected:
        candidate_config = copy.deepcopy(trial_selection)
        candidate_config.pop("selectionDetail", None)
        candidate_config.pop("selectionDevelopmentMetrics", None)
        candidate_config["boxScoreCountStats"] = list(stat_selection)
        candidate_config["countStats"] = list(stat_selection)
        candidate_cases_by_id = {
            _case_identity(case, scoring_value)["caseId"]: case
            for case in trial_allowed}
    reference_config = _default_reference_config(thresholds)
    selection_summary = {
        "role": "training_plus_development_selection",
        "countStatSelection": count_trials,
        "combinedCountSelection": combined_selection,
        "baselineFitSelection": {
            "config": _config_manifest(baseline_selection),
            "detail": baseline_selection.get("selectionDetail"),
        },
        "trialFitSelection": (
            {
                "config": _config_manifest(trial_selection),
                "detail": trial_selection.get("selectionDetail"),
            }
            if trial_selection is not None else None),
        "candidateConfig": _config_manifest(candidate_config),
        "referenceConfig": _config_manifest(reference_config),
        "scoreThresholds": [float(value) for value in thresholds],
        "thresholdSource": (
            "played-game actual FPTS quantiles .50/.75/.85/.90 from "
            "training dates only"),
        "selectionSampleCounts": {
            "training": len(train),
            "development": len(development),
            "releaseCheck": len(release or ()),
        },
        "selectionDateRange": {
            "training": _date_range(train),
            "development": _date_range(development),
        },
        "selectionUsesReleaseCheckOutcomes": False,
        "candidateSelectionCompletedBeforeReleaseCheck": True,
        "fallbackConfiguration": "default_prior",
    }
    selection_digest_value = _selection_digest(
        selection_cases, trial_selection_cases,
        scoring_version_value=scoring_value)
    return {
        "thresholds": thresholds,
        "stat_selection": stat_selection,
        "count_trials": count_trials,
        "baseline_selection": baseline_selection,
        "trial_selection": trial_selection,
        "trial_allowed": trial_allowed,
        "combined_selection": combined_selection,
        "candidate_config": candidate_config,
        "reference_config": reference_config,
        "candidate_cases_by_id": candidate_cases_by_id,
        "selection_summary": selection_summary,
        "selection_digest_value": selection_digest_value,
        "deployment_cases": (
            trial_allowed if combined_selected else allowed),
    }


def fit_release(histories, team_history, scoring, through, *, role_events=None,
                pace_by_game=None, production=True, predeclaration=None,
                allow_diagnostic=False, diagnostics=None, max_cases=720,
                focus=None, model_cache=None, synthetic_fixture=False,
                real_evidence=False, fit_information_cutoff=None,
                fit_cutoff=None, fit_cutoff_source=None, label_source=None,
                completion_check=None, opportunities=None, model_version=None,
                min_prior_games=DEFAULT_MIN_PRIOR_GAMES,
                include_legacy_diagnostic=True, league=None, season=None,
                roster=None, scoring_provenance=None, evidence_index=None,
                origin_context=False, target_dates=None, start=None, end=None,
                origins=None, count_stats=None, fallback_weights=None,
                fallback_scoring_provenance=None, outcome_rows=None,
                allow_legacy_diagnostic=True, block_days=30,
                label_hook=None, manifest_identity=None):
    """Select on earlier data, freeze, then gate once on later outcomes.

    Selection (count channels, combined count arm vs default, matchup/weight,
    CDF calibration, thresholds and fallback) uses only training and
    development cases.  Candidate and default reference distributions are
    frozen in a fit manifest before any release-check outcome is read; the
    prespecified gate is then evaluated once on the later matched cases.  A
    failed gate retains the default prior configuration.  Any CDF refit
    through the later cutoff is a separate conditional deployment refit and
    carries no release-check performance claim.

    Integrated with C10a target-label timing/evidence, C10b origin-context
    dispatch, C11 consumed-state fit identity and C24 scope provenance.
    """
    if evidence_index is not None or opportunities is not None or origin_context:
        from . import calibration_origin
        routed_cutoff = (fit_information_cutoff
                         if fit_information_cutoff is not None else fit_cutoff)
        hook = label_hook
        if hook is None:
            hook = _c10a_origin_label_hook(
                label_source=label_source, histories=histories,
                evidence_index=evidence_index, through=through,
                fit_information_cutoff=routed_cutoff,
                fit_cutoff_source=fit_cutoff_source, scoring=scoring,
                completion_check=completion_check,
                model_version=model_version)
        return calibration_origin.fit_release_origin(
            histories=histories, team_history=team_history, scoring=scoring,
            through=through, index=evidence_index, role_events=role_events,
            pace_by_game=pace_by_game, production=production,
            opportunities=opportunities, target_dates=target_dates,
            start=start, end=end, origins=origins, focus=focus,
            max_cases=max_cases, count_stats=count_stats,
            min_prior_games=min_prior_games, block_days=block_days,
            model_cache=model_cache, model_version=model_version,
            league=league, season=season, roster=roster,
            fallback_weights=fallback_weights,
            fallback_scoring_provenance=fallback_scoring_provenance,
            fit_information_cutoff=routed_cutoff, fit_cutoff=fit_cutoff,
            fit_cutoff_source=fit_cutoff_source, label_source=label_source,
            completion_check=completion_check, outcome_rows=outcome_rows,
            diagnostics=diagnostics, predeclaration=predeclaration,
            allow_diagnostic=allow_diagnostic,
            synthetic_fixture=synthetic_fixture,
            real_evidence=real_evidence,
            scoring_provenance=scoring_provenance,
            manifest_identity=manifest_identity,
            allow_legacy_diagnostic=allow_legacy_diagnostic,
            include_legacy_diagnostic=include_legacy_diagnostic,
            label_hook=hook)
    cutoff_value = (fit_information_cutoff if fit_information_cutoff is not None
                    else fit_cutoff)
    cutoff_meta = _normalize_fit_cutoff(
        through, cutoff_value, fit_cutoff_source)
    authoritative_cutoff = bool(cutoff_meta["authoritativeCutoff"])
    fit_identity = None
    try:
        fit_identity = released_fit_identity(
            histories, team_history, scoring, through,
            role_events=role_events, pace_by_game=pace_by_game,
            production=production,
            fit_information_cutoff=cutoff_value,
            fit_cutoff_source=fit_cutoff_source, label_source=label_source,
            scope=({"league": league, "season": season, "roster": roster}
                   if (league is not None or season is not None
                       or roster is not None) else None),
            manifest_identity=manifest_identity)
    except Exception:
        fit_identity = None
    score_scope_league = (
        replay_origin._scope_text(league)
        if hasattr(replay_origin, "_scope_text") else
        (str(league).strip() if league is not None and str(league).strip()
         else None))
    score_scope_season = (
        replay_origin._scope_season(season)[0]
        if hasattr(replay_origin, "_scope_season") else
        (str(season).strip() if season is not None and str(season).strip()
         else None))
    score_scope_roster = (str(roster).strip() if roster is not None
                          and str(roster).strip() else None)
    model_cache_value = model_cache if model_cache is not None else {}
    effective_allow_diagnostic = bool(
        allow_diagnostic
        or (predeclaration is None and not authoritative_cutoff
            and not synthetic_fixture and not real_evidence))
    allow_diagnostic = effective_allow_diagnostic
    replay_kwargs = {
        "role_events": role_events,
        "pace_by_game": pace_by_game,
        "model_cache": model_cache_value,
        "production": production,
        "fit_information_cutoff": cutoff_value,
        "fit_cutoff": fit_cutoff,
        "fit_cutoff_source": fit_cutoff_source,
        "label_source": label_source,
        "completion_check": completion_check,
        "opportunities": opportunities,
        "focus": focus,
        "max_cases": max_cases,
        "model_version": model_version,
        "min_prior_games": min_prior_games,
        "include_legacy_diagnostic": include_legacy_diagnostic,
        "include_provisional_cases": False,
        "legacy_label_source": None,
        "league": league,
        "season": season,
        "roster": roster,
        "scoring_provenance": scoring_provenance,
        "evidence_index": evidence_index,
        "origin_context": origin_context,
        "fallback_weights": fallback_weights,
        "fallback_scoring_provenance": fallback_scoring_provenance,
        "target_dates": target_dates,
        "start": start,
        "end": end,
        "origins": origins,
        "outcome_rows": outcome_rows,
        "allow_legacy_diagnostic": allow_legacy_diagnostic,
        "label_hook": label_hook,
    }
    replay_common = dict(replay_kwargs)
    if max_cases is not None:
        replay_common["max_cases"] = max_cases
    if focus is not None:
        replay_common["focus"] = focus
    scoring_value = scoring_version(scoring) if scoring else None
    baseline_result = replay_cases(
        histories, team_history, scoring, through,
        count_stats=None, **replay_common)
    baseline_report = getattr(baseline_result, "report", None)
    baseline_cases = list(baseline_result)
    prepared = _prepare_release_selection(
        baseline_cases, through=through, scoring=scoring,
        scoring_value=scoring_value, predeclaration=predeclaration,
        allow_diagnostic=allow_diagnostic,
        synthetic_fixture=synthetic_fixture,
        real_evidence=real_evidence)
    allowed = prepared["allowed"]
    cohorts = prepared["cohorts"]
    predeclaration_value = prepared["predeclaration"]
    if baseline_report is not None:
        report_counts = copy.deepcopy(baseline_report.get("counts") or {})
        report_label_status = copy.deepcopy(
            baseline_report.get("labelStatusCounts") or {})
        report_label_elig = copy.deepcopy(
            baseline_report.get("labelEligibilityCounts") or {})
        report_source_counts = copy.deepcopy(
            baseline_report.get("sourceCounts") or {})
    else:
        report_counts = {
            "authoritative": cohorts.get("authoritativeCases", 0),
            "legacy_diagnostic": cohorts.get("legacyDiagnosticCases", 0),
            "provisional": cohorts.get("provisionalCases", 0),
            "pending": cohorts.get("pendingCases", 0),
            "excluded_nonappearance": cohorts.get(
                "excludedNonappearanceCases", 0),
            "unavailable": cohorts.get("unavailableCases", 0),
            "unlabelled": cohorts.get("unlabelledCompatibilityCases", 0),
        }
        report_label_status = {
            key: value for key, value in report_counts.items() if value}
        report_label_elig = {}
        report_source_counts = (
            {"rows": sum(len(rows or ()) for rows in histories.values())}
            if isinstance(histories, dict) else {})
    authoritative_labels_used = sum(
        1 for case in allowed
        if _case_label_status(case) in (None, "authoritative"))
    legacy_labels_used = len(allowed) - authoritative_labels_used
    origin_source_counts = report_source_counts.get(
        "opportunitySourceCounts") or {}
    origin_approx_labels = sorted(
        (report_source_counts.get("opportunityApproximationLabels") or {}).keys())
    origin_evidence_authoritative = bool(
        report_source_counts.get("opportunityDiagnosticOnlyCount", 0) == 0
        and not origin_approx_labels
        and report_source_counts.get("opportunityFixedPregameCount", 0) > 0)
    fit_approximation_labels = list(dict.fromkeys(
        list(cutoff_meta.get("approximationLabels") or [])
        + origin_approx_labels))
    fit_metadata = {
        "version": FIT_METADATA_VERSION,
        "caseLabelContractVersion": CASE_LABEL_CONTRACT_VERSION,
        "targetLabelContractVersion": TARGET_LABEL_CONTRACT_VERSION,
        "fitStatus": (
            "fit_authoritative_labels"
            if authoritative_cutoff else "diagnostic_date_only_cutoff"),
        "authoritativeFitEligible": bool(authoritative_cutoff),
        "diagnosticOnly": bool(not authoritative_cutoff),
        "fitInformationCutoff": cutoff_meta["value"],
        "fitInformationCutoffBoundary": cutoff_meta["boundary"],
        "fitInformationCutoffSemantics": cutoff_meta["semantics"],
        "fitInformationCutoffDateOnly": bool(cutoff_meta["dateOnly"]),
        "fitInformationCutoffSource": cutoff_meta["source"],
        "latestAllowedInputAvailability": cutoff_meta[
            "latestAllowedInputAvailability"],
        "through": through,
        "scoringVersion": scoring_value,
        "modelVersion": model_version or VERSION,
        "labelCounts": dict(report_counts),
        "counts": dict(report_counts),
        "labelStatusCounts": dict(report_label_status),
        "labelEligibilityCounts": dict(report_label_elig),
        "sourceCounts": copy.deepcopy(report_source_counts),
        "originEvidenceCounts": copy.deepcopy(origin_source_counts),
        "originEvidenceAuthoritative": origin_evidence_authoritative,
        "originApproximationLabels": origin_approx_labels,
        "approximationLabels": fit_approximation_labels,
        "authoritativeCandidates": int(
            report_counts.get("authoritative", 0) or 0),
        "legacyDiagnosticCandidates": int(
            report_counts.get("legacy_diagnostic", 0) or 0),
        "provisionalDiagnosticCandidates": int(
            report_counts.get("provisional", 0) or 0),
        "fitCasesUsed": len(allowed),
        "authoritativeFitLabelsUsed": authoritative_labels_used,
        "legacyDiagnosticLabelsUsed": legacy_labels_used,
    }
    diagnostic_payload = {
        "selectionGateVersion": SELECTION_GATE_VERSION,
        "predeclarationVersion": SELECTION_PRECLARATION_VERSION,
        "fitManifestVersion": FIT_MANIFEST_VERSION,
        "gateVersion": GATE_VERSION,
        "scoringVersion": scoring_value,
        "modelVersion": VERSION,
        "labelCohorts": cohorts,
        "fitMetadataVersion": FIT_METADATA_VERSION,
        "caseLabelContractVersion": CASE_LABEL_CONTRACT_VERSION,
        "targetLabelContractVersion": TARGET_LABEL_CONTRACT_VERSION,
        "fitInformationCutoff": copy.deepcopy(cutoff_meta),
        "fitInformationCutoffValue": cutoff_meta.get("value"),
        "fitInformationCutoffBoundary": cutoff_meta.get("boundary"),
        "fitInformationCutoffDateOnly": bool(cutoff_meta.get("dateOnly")),
        "fitInformationCutoffSource": cutoff_meta.get("source"),
        "authoritativeCutoff": authoritative_cutoff,
        "fitStatus": fit_metadata["fitStatus"],
        "counts": copy.deepcopy(report_counts),
        "labelCounts": copy.deepcopy(report_counts),
        "labelStatusCounts": copy.deepcopy(report_label_status),
        "labelEligibilityCounts": copy.deepcopy(report_label_elig),
        "sourceCounts": copy.deepcopy(report_source_counts),
        "provisionalLabelsExcluded": int(
            report_counts.get("provisional", 0) or 0),
        "originEvidenceAuthoritative": origin_evidence_authoritative,
        "originApproximationLabels": origin_approx_labels,
        "approximationLabels": fit_approximation_labels,
        "fitIdentity": fit_identity,
        "fitResultAvailable": False,
        "releasedFallbackRetained": True,
        "gatePassed": False,
        "gateStatus": "NOT_EVALUATED_FIT_UNAVAILABLE",
        "failedReasons": [],
        "retainedDefault": True,
    }
    reason = prepared["reason"]
    if reason is not None:
        if reason == "INSUFFICIENT_LABEL_DATE_BLOCKS":
            if authoritative_cutoff and not allowed:
                diagnostic_payload["fitStatus"] = (
                    "UNAVAILABLE_NO_AUTHORITATIVE_VERIFIED_LABELS")
            elif authoritative_cutoff:
                diagnostic_payload["fitStatus"] = (
                    "UNAVAILABLE_INSUFFICIENT_LABEL_DATE_BLOCKS")
            diagnostic_payload.update(_predeclaration_diagnostics(
                None, cohorts, [], [], [], status_reason=reason))
        elif reason in {
                "INSUFFICIENT_TRAINING_SAMPLE",
                "INSUFFICIENT_DEVELOPMENT_SAMPLE",
                "INSUFFICIENT_RELEASE_CHECK_SAMPLE"}:
            diagnostic_payload.update(_predeclaration_diagnostics(
                predeclaration_value, cohorts, prepared["train"],
                prepared["development"], prepared["release"],
                status_reason=reason))
        else:
            diagnostic_payload.update(_predeclaration_diagnostics(
                predeclaration_value, cohorts, [], [], [],
                status_reason=reason))
        diagnostic_payload["reason"] = reason
        diagnostic_payload["failedReasons"] = [reason]
        if diagnostics is not None:
            diagnostics.clear()
            diagnostics.update(_json_safe(diagnostic_payload))
        return None
    train = prepared["train"]
    development = prepared["development"]
    release = prepared["release"]
    selection_cases = train + development
    selected = _select_release_candidate(
        allowed, train, development, predeclaration_value,
        release=release, scoring_value=scoring_value,
        allow_diagnostic=allow_diagnostic,
        trial_cases_provider=lambda selected_stats: list(replay_cases(
            histories, team_history, scoring, through,
            **{**replay_common, "count_stats": selected_stats})))
    thresholds = selected["thresholds"]
    stat_selection = selected["stat_selection"]
    count_trials = selected["count_trials"]
    baseline_selection = selected["baseline_selection"]
    trial_selection = selected["trial_selection"]
    trial_allowed = selected["trial_allowed"]
    combined_selection = selected["combined_selection"]
    candidate_config = selected["candidate_config"]
    reference_config = selected["reference_config"]
    candidate_cases_by_id = selected["candidate_cases_by_id"]
    selection_summary = selected["selection_summary"]
    selection_digest_value = selected["selection_digest_value"]
    deployment_cases = selected["deployment_cases"]

    records, unmatched_release = _build_frozen_release_records(
        release, candidate_cases_by_id, candidate_config, reference_config,
        scoring_version_value=scoring_value)
    normal_source_provenance = _release_source_provenance(
        kind="direct_replay_cases_release",
        league=league, season=season, roster=roster,
        scoring_provenance=scoring_provenance, cutoff_meta=cutoff_meta,
        extra={
            "labelSource": ("db" if label_source is not None else None),
            "production": bool(production),
            "fallbackScoringProvenanceSha256": (
                replay_origin.canonical_sha256(_json_safe(
                    fallback_scoring_provenance))
                if fallback_scoring_provenance is not None else None),
        })
    manifest = _build_fit_manifest(
        predeclaration_value, selection_summary, candidate_config,
        reference_config, thresholds, records, selection_digest_value,
        through, scoring_value, source_provenance=normal_source_provenance)
    gate_result = _evaluate_release_gate(
        records, release, candidate_config, reference_config, thresholds,
        predeclaration_value, manifest, unmatched_release,
        scoring_version_value=scoring_value)
    released_config = gate_result["releasedConfig"]
    deployment_map, deployment_info = _deployment_refit(
        deployment_cases, released_config, through, manifest,
        predeclaration_value, len(train), len(development), len(release))
    released_metrics = gate_result["releasedMetrics"]
    validation_detail = baseline_selection.get("selectionDetail") or {}
    proposed_detail = dict(validation_detail.get("proposed") or {})
    proposed_detail["calibrationSelected"] = bool(
        baseline_selection.get("calibrated"))
    proposed_detail["releaseCheckRawCandidate"] = gate_result[
        "candidateRawMetrics"]
    result = {
        "modelVersion": VERSION,
        "through": through,
        "method": "shrunk_empirical_rank_pool",
        "calibrated": bool(released_config.get("calibrated")),
        "matchupEnabled": bool(released_config.get("matchupEnabled")),
        "historicalWeight": float(
            released_config.get("historicalWeight") or 0.0),
        "scoreThresholds": [float(value) for value in thresholds],
        "scoreThresholdSource": (
            "played-game actual FPTS quantiles .50/.75/.85/.90 from "
            "training dates only"),
        "cdf": deployment_map,
        "proposed": proposed_detail,
        "trainCases": len(train),
        "validationCases": len(development),
        "holdoutCases": len(release),
        "holdoutFrom": predeclaration_value["splits"][
            "releaseCheckStart"],
        "validation": {
            "role": "development_selection",
            "base": validation_detail.get("baseMetrics"),
            "matchup": validation_detail.get("matchupMetrics"),
            "rawSelected": validation_detail.get(
                "rawDevelopmentMetrics"),
            "calibratedCandidate": validation_detail.get(
                "calibratedDevelopmentMetrics"),
            "selected": baseline_selection.get(
                "selectionDevelopmentMetrics"),
        },
        "holdout": {
            "role": "release_check_frozen_selection_model",
            "untouchedReleaseCheck": gate_result["releaseCheck"][
                "untouchedReleaseCheck"],
            "historicalRetrospective": gate_result["releaseCheck"][
                "historicalRetrospective"],
            "syntheticFixture": gate_result["releaseCheck"][
                "syntheticFixture"],
            "gatePassed": gate_result["gatePassed"],
            "base": gate_result["referenceMetrics"],
            "matchupCandidate": gate_result["candidateRawMetrics"],
            "uncalibratedSelected": gate_result["candidateRawMetrics"],
            "calibratedCandidate": gate_result["candidateMetrics"],
            "reference": gate_result["referenceMetrics"],
            "candidate": gate_result["candidateMetrics"],
            "released": released_metrics,
        },
        "countStats": list(released_config.get("countStats") or []),
        "boxScoreCountStats": list(
            released_config.get("boxScoreCountStats") or []),
        "countTrials": count_trials,
        "combinedCountSelection": combined_selection,
        "combinedCountReleaseCheck": (
            {
                key: [
                    gate_result["referenceMetrics"].get(key),
                    gate_result["candidateMetrics"].get(key),
                ]
                for key in ("crps", "thresholdBrier", "iqrCoverage")
            }
            if stat_selection else None),
        "combinedCountHoldout": (
            {
                key: [
                    gate_result["referenceMetrics"].get(key),
                    gate_result["candidateMetrics"].get(key),
                ]
                for key in ("crps", "thresholdBrier", "iqrCoverage")
            }
            if stat_selection else None),
        "selectionGate": {
            "version": SELECTION_GATE_VERSION,
            "predeclarationVersion": SELECTION_PRECLARATION_VERSION,
            "selectionGateVersion": SELECTION_GATE_VERSION,
            "gateVersion": GATE_VERSION,
            "predeclaration": predeclaration_value,
            "fitManifest": manifest,
            "selection": selection_summary,
            "candidateConfig": _config_manifest(candidate_config),
            "referenceConfig": _config_manifest(reference_config),
            "releasedConfig": _config_manifest(released_config),
            "selectionUsesReleaseCheckOutcomes": False,
            "candidateSelectionCompletedBeforeReleaseCheck": True,
            "diagnosticCohorts": cohorts,
        },
        "fitManifest": manifest,
        "releaseCheck": gate_result["releaseCheck"],
        "deploymentRefit": deployment_info,
        "legacyDiagnostics": {
            "holdoutFieldRole": (
                "labelled release-check diagnostics for the frozen "
                "selection model; historical calls are retrospective "
                "diagnostics and cannot be relabelled untouched"),
            "deploymentRefitPerformanceClaimed": False,
        },
        "replayProvenance": {
            "mode": "chronological_case_origins",
            "originRule": (
                "target date 12:00 UTC unless explicit origin"),
            "pointInTimeKnownFromFilter": True,
            "knownFromFilterApproximation": (
                "legacy rows without known_from use date cutoff; "
                "unversioned snapshots/configurations are not selected here"),
            "productionEquivalentPath": bool(production),
            "roleContext": (
                "origin-known block-start prefix HMM fit; "
                "role_HMM state applied via production make_profile"
                if production else "ablated_deliberate"),
            "closingProbability": (
                "origin-known block-start prefix closing model and "
                "closing-aware sampling; unavailable when not reconciled"
                if production else "ablated_deliberate"),
            "matchupContext": (
                "origin-known team history strictly before target"
                if production else "ablated_deliberate"),
            "roleEvents": (
                "origin-known role events" if role_events is not None else
                "not_supplied_no_manual_events"),
            "approximationLabels": (
                (["RETROSPECTIVE_BLOCK_START_PREFIX_FIT"]
                 if production else [])
                + (["RETROSPECTIVE_RELEASE_CHECK_DIAGNOSTIC"]
                   if gate_result["releaseCheck"][
                       "historicalRetrospective"] else [])
                + (["SYNTHETIC_FIXTURE_CONTRACT_ONLY"]
                   if gate_result["releaseCheck"]["syntheticFixture"]
                   else [])),
            "fitCutoff": through,
            "selectionGateVersion": SELECTION_GATE_VERSION,
            "predeclarationVersion": SELECTION_PRECLARATION_VERSION,
            "fitManifestVersion": FIT_MANIFEST_VERSION,
            "gateVersion": GATE_VERSION,
            "selectionCutoff": predeclaration_value["splits"][
                "releaseCheckStart"],
            "releaseCheckStart": predeclaration_value["splits"][
                "releaseCheckStart"],
            "deploymentRefitCutoff": through,
            "releaseCheckRole": gate_result["releaseCheck"]["role"],
            "evidenceClass": gate_result["releaseCheck"]["evidenceClass"],
            "untouchedReleaseCheck": gate_result["releaseCheck"][
                "untouchedReleaseCheck"],
            "historicalRetrospective": gate_result["releaseCheck"][
                "historicalRetrospective"],
            "syntheticFixture": gate_result["releaseCheck"][
                "syntheticFixture"],
            "accuracyClaimStatus": gate_result["releaseCheck"][
                "accuracyClaimStatus"],
            "selectionUsesReleaseCheckOutcomes": False,
            "deploymentRefitUsesReleaseCheckOutcomes": bool(
                deployment_info.get("usesReleaseCheckOutcomes")),
            "fitManifestSha256": manifest["manifestSha256"],
            "predeclarationSha256": predeclaration_value.get(
                "predeclarationSha256"),
        },
    }
    diagnostic_payload.update({
        "fitResultAvailable": True,
        "releasedFallbackRetained": not bool(
            gate_result["gatePassed"]
            and not gate_result["retainedDefault"]),
        "predeclaration": predeclaration_value,
        "fitManifestSha256": manifest["manifestSha256"],
        "gatePassed": gate_result["gatePassed"],
        "gateStatus": gate_result["gateStatus"],
        "failedReasons": gate_result["releaseCheck"]["failedReasons"],
        "retainedDefault": gate_result["retainedDefault"],
        "evidenceClass": gate_result["releaseCheck"]["evidenceClass"],
        "accuracyClaimStatus": gate_result["releaseCheck"][
            "accuracyClaimStatus"],
        "untouchedReleaseCheck": gate_result["releaseCheck"][
            "untouchedReleaseCheck"],
        "historicalRetrospective": gate_result["releaseCheck"][
            "historicalRetrospective"],
        "syntheticFixture": gate_result["releaseCheck"]["syntheticFixture"],
        "selectionSampleCounts": selection_summary[
            "selectionSampleCounts"],
        "releasedConfiguration": _config_manifest(released_config),
        "diagnosticOnly": bool(
            gate_result["releaseCheck"]["historicalRetrospective"]
            or gate_result["releaseCheck"]["syntheticFixture"]),
        "reason": None,
    })
    result["fitMetadata"] = copy.deepcopy(fit_metadata)
    result["fitIdentity"] = fit_identity
    result.setdefault("replayProvenance", {}).update({
        "fitInformationCutoff": cutoff_meta["value"],
        "fitInformationCutoffBoundary": cutoff_meta["boundary"],
        "fitInformationCutoffDateOnly": bool(cutoff_meta["dateOnly"]),
        "fitInformationCutoffSource": cutoff_meta["source"],
        "fitInformationCutoffAuthoritative": authoritative_cutoff,
        "labelContractVersion": CASE_LABEL_CONTRACT_VERSION,
        "targetLabelContractVersion": TARGET_LABEL_CONTRACT_VERSION,
        "fitMetadataVersion": FIT_METADATA_VERSION,
        "labelStatusCounts": copy.deepcopy(report_label_status),
        "labelEligibilityCounts": copy.deepcopy(report_label_elig),
        "labelsUsedAuthoritative": authoritative_labels_used,
        "labelsUsedLegacyDiagnostic": legacy_labels_used,
        "provisionalLabelsExcluded": int(
            report_counts.get("provisional", 0) or 0),
        "originEvidenceAuthoritative": origin_evidence_authoritative,
        "originApproximationLabels": origin_approx_labels,
        "fitIdentity": fit_identity,
        "evidenceScope": {
            "contractVersion": getattr(
                replay_origin, "SNAPSHOT_SCOPE_CONTRACT_VERSION",
                "c24-league-season-scope-1"),
            "requestedLeague": score_scope_league,
            "requestedSeason": score_scope_season,
            "requestedRoster": score_scope_roster,
            "scoringSource": (
                scoring_provenance.get("source")
                if isinstance(scoring_provenance, dict) else None),
            "scoringStrictPointInTime": (
                bool(scoring_provenance.get("strictPointInTime"))
                if isinstance(scoring_provenance, dict) else False),
            "scoringWeightsSha256": (
                scoring_provenance.get("scoringWeightsSha256")
                if isinstance(scoring_provenance, dict) else None),
            "scoringSnapshotDigest": (
                scoring_provenance.get("snapshotDigest")
                if isinstance(scoring_provenance, dict) else None),
        },
    })
    diagnostic_payload.update({
        "fitStatus": fit_metadata["fitStatus"],
        "fitMetadata": copy.deepcopy(fit_metadata),
        "fitIdentity": fit_identity,
        "originEvidenceAuthoritative": origin_evidence_authoritative,
        "originApproximationLabels": origin_approx_labels,
        "provisionalLabelsExcluded": int(
            report_counts.get("provisional", 0) or 0),
    })
    if diagnostics is not None:
        diagnostics.clear()
        diagnostics.update(_json_safe(diagnostic_payload))
    return _json_safe(result)




def pit(draws, outcome, jitter):
    below, through = np.searchsorted(draws, outcome, side="left"), np.searchsorted(draws, outcome, side="right")
    # A randomized rank handles repeated discrete score outcomes.
    return (below + jitter * (through - below + 1)) / (len(draws) + 1)


def fit_map(values, prior=100):
    values = np.sort(values)
    n = len(values)
    if not n:
        return list(GRID)
    cdf = (np.searchsorted(values, GRID, side="right") + prior * GRID) / (n + prior)
    cdf[0], cdf[-1] = 0., 1.
    return cdf.tolist()


def weighted_draws(raw, cdf):
    """Systematic deterministic resampling from the recalibrated FPTS ranks."""
    if cdf is None:
        return np.arange(len(raw))
    ordered = np.argsort(raw, kind="stable")
    ranks = (np.arange(len(raw)) + .5) / len(raw)
    original = np.interp(ranks, cdf, GRID)
    return ordered[np.minimum((original * len(raw)).astype(int), len(raw) - 1)]


def distribution(case, matchup, historical_weight):
    structured = case.matchup if matchup and case.matchup is not None else case.base
    if not historical_weight:
        return structured
    count = round(len(structured) * historical_weight)
    take = lambda values, n: values[((np.arange(n) + .5) / n * len(values)).astype(int)]
    return np.sort(np.concatenate((take(case.empirical, count), take(structured, len(structured) - count))))


def quality(cases, matchup=False, cdf=None, threshold=22, historical_weight=0, thresholds=()):
    rows = []
    thresholds = list(thresholds)
    score_thresholds_used = list(dict.fromkeys([float(threshold), *(float(t) for t in thresholds)]))
    beat_errors = {value: [] for value in score_thresholds_used}
    for case in cases:
        x = distribution(case, matchup, historical_weight)
        x = np.sort(x[weighted_draws(x, cdf)])
        n = len(x)
        crps = np.abs(x - case.actual).mean() - np.dot(2 * np.arange(n) - n + 1, x) / n**2
        lo, md, hi = np.quantile(x, [.25, .5, .75])
        # Lock-In counts only a strictly higher score; a tie is not a beat.
        brier = (float((x > threshold).mean()) - (case.actual > threshold)) ** 2
        for value in score_thresholds_used:
            beat_errors[value].append((float((x > value).mean()) - (case.actual > value)) ** 2)
        rows.append((crps, abs(md - case.actual), lo <= case.actual <= hi, hi - lo, brier))
    if not rows:
        return {}
    result = dict(zip(("crps", "medianMae", "iqrCoverage", "iqrMeanWidth", "thresholdBrier"),
                      (round(float(x), 5) for x in np.mean(rows, axis=0))))
    if thresholds:
        result["beatOdds"] = [
            {"scoreToBeat": value, "brier": round(float(np.mean(beat_errors[value])), 5), "n": len(rows)}
            for value in (float(t) for t in thresholds)
        ]
    return result


def training_map(cases, matchup=False, historical_weight=0):
    return fit_map([pit(distribution(case, matchup, historical_weight), case.actual, case.pit_jitter)
                    for case in cases])


def fit(cases, through, *, allow_diagnostic=False, predeclaration=None,
        diagnostics=None, synthetic_fixture=False, real_evidence=False,
        scoring=None):
    """Chronologically select, freeze, and gate the calibration configuration.

    Training and development cases choose thresholds, matchup/historical
    weight and CDF calibration; the candidate and default reference are
    frozen with prediction digests before opening the strictly later
    release-check block, and the prespecified gate runs once.  A failed gate
    retains the existing default prior configuration and any deployment CDF
    refit through ``through`` is separate with no release-check performance
    claim.
    """
    scoring_value = scoring_version(scoring) if scoring else None
    allowed, cohorts = _case_cohorts(
        cases, allow_diagnostic=allow_diagnostic,
        scoring_version_value=scoring_value)
    allowed = _sorted_cases(allowed, scoring_value)
    diagnostic_payload = {
        "selectionGateVersion": SELECTION_GATE_VERSION,
        "predeclarationVersion": SELECTION_PRECLARATION_VERSION,
        "fitManifestVersion": FIT_MANIFEST_VERSION,
        "gateVersion": GATE_VERSION,
        "scoringVersion": scoring_value,
        "modelVersion": VERSION,
        "labelCohorts": cohorts,
        "fitResultAvailable": False,
        "releasedFallbackRetained": True,
        "diagnosticOnly": True,
    }
    if predeclaration is None:
        predeclaration_value = predeclare_selection(
            allowed, through=through, scoring=scoring,
            source=("fixture_predeclared" if synthetic_fixture
                    else "derived_within_call"),
            frozen_before_outcomes=False,
            synthetic_fixture=synthetic_fixture,
            real_evidence=real_evidence)
    else:
        predeclaration_value = predeclaration
    if predeclaration_value is None:
        reason = "INSUFFICIENT_LABEL_DATE_BLOCKS"
        diagnostic_payload.update(_predeclaration_diagnostics(
            None, cohorts, [], [], [], status_reason=reason))
        diagnostic_payload["reason"] = reason
        if diagnostics is not None:
            diagnostics.clear()
            diagnostics.update(_json_safe(diagnostic_payload))
        return None
    if predeclaration is not None:
        valid, reason, normalized = _validate_predeclaration(
            predeclaration_value, allowed, through, scoring)
        if not valid:
            diagnostic_payload.update(_predeclaration_diagnostics(
                predeclaration_value, cohorts, [], [], [],
                status_reason=reason))
            diagnostic_payload["reason"] = reason
            if diagnostics is not None:
                diagnostics.clear()
                diagnostics.update(_json_safe(diagnostic_payload))
            return None
        predeclaration_value = normalized
    train, development, release = _partition_cases(
        allowed, predeclaration_value)
    sample_reason = None
    if len(train) < MIN_TRAIN:
        sample_reason = "INSUFFICIENT_TRAINING_SAMPLE"
    elif len(development) < MIN_HOLDOUT:
        sample_reason = "INSUFFICIENT_DEVELOPMENT_SAMPLE"
    elif len(release) < MIN_HOLDOUT:
        sample_reason = "INSUFFICIENT_RELEASE_CHECK_SAMPLE"
    if sample_reason is not None:
        diagnostic_payload.update(_predeclaration_diagnostics(
            predeclaration_value, cohorts, train, development, release,
            status_reason=sample_reason))
        diagnostic_payload["reason"] = sample_reason
        if diagnostics is not None:
            diagnostics.clear()
            diagnostics.update(_json_safe(diagnostic_payload))
        return None

    thresholds = score_thresholds(
        [case.actual for case in train]) or [22.0]
    selection = _select_fit_configuration(train, development, thresholds)
    candidate_config = copy.deepcopy(selection)
    candidate_config.pop("selectionDetail", None)
    candidate_config.pop("selectionDevelopmentMetrics", None)
    candidate_config["countStats"] = []
    candidate_config["boxScoreCountStats"] = []
    reference_config = _default_reference_config(thresholds)
    candidate_cases_by_id = {
        _case_identity(case, scoring_value)["caseId"]: case
        for case in allowed}
    records, unmatched_release = _build_frozen_release_records(
        release, candidate_cases_by_id, candidate_config, reference_config,
        scoring_version_value=scoring_value)
    selection_summary = {
        "role": "training_plus_development_selection",
        "baselineFitSelection": {
            "config": _config_manifest(candidate_config),
            "detail": selection.get("selectionDetail"),
        },
        "candidateConfig": _config_manifest(candidate_config),
        "referenceConfig": _config_manifest(reference_config),
        "scoreThresholds": [float(value) for value in thresholds],
        "thresholdSource": (
            "played-game actual FPTS quantiles .50/.75/.85/.90 from "
            "training dates only"),
        "selectionSampleCounts": {
            "training": len(train),
            "development": len(development),
            "releaseCheck": len(release),
        },
        "selectionDateRange": {
            "training": _date_range(train),
            "development": _date_range(development),
        },
        "selectionUsesReleaseCheckOutcomes": False,
        "candidateSelectionCompletedBeforeReleaseCheck": True,
        "fallbackConfiguration": "default_prior",
    }
    selection_digest_value = _selection_digest(
        train + development, None, scoring_version_value=scoring_value)
    manifest = _build_fit_manifest(
        predeclaration_value, selection_summary, candidate_config,
        reference_config, thresholds, records, selection_digest_value,
        through, scoring_value)
    gate_result = _evaluate_release_gate(
        records, release, candidate_config, reference_config, thresholds,
        predeclaration_value, manifest, unmatched_release,
        scoring_version_value=scoring_value)
    released_config = gate_result["releasedConfig"]
    deployment_map, deployment_info = _deployment_refit(
        allowed, released_config, through, manifest, predeclaration_value,
        len(train), len(development), len(release))
    validation_detail = selection.get("selectionDetail") or {}
    proposed_detail = dict(validation_detail.get("proposed") or {})
    proposed_detail["calibrationSelected"] = bool(
        selection.get("calibrated"))
    proposed_detail["releaseCheckRawCandidate"] = gate_result[
        "candidateRawMetrics"]
    result = {
        "modelVersion": VERSION,
        "through": through,
        "method": "shrunk_empirical_rank_pool",
        "calibrated": bool(released_config.get("calibrated")),
        "matchupEnabled": bool(released_config.get("matchupEnabled")),
        "historicalWeight": float(
            released_config.get("historicalWeight") or 0.0),
        "scoreThresholds": [float(value) for value in thresholds],
        "scoreThresholdSource": (
            "played-game actual FPTS quantiles .50/.75/.85/.90 from "
            "training dates only"),
        "cdf": deployment_map,
        "proposed": proposed_detail,
        "trainCases": len(train),
        "validationCases": len(development),
        "holdoutCases": len(release),
        "holdoutFrom": predeclaration_value["splits"][
            "releaseCheckStart"],
        "validation": {
            "role": "development_selection",
            "base": validation_detail.get("baseMetrics"),
            "matchup": validation_detail.get("matchupMetrics"),
            "rawSelected": validation_detail.get(
                "rawDevelopmentMetrics"),
            "calibratedCandidate": validation_detail.get(
                "calibratedDevelopmentMetrics"),
            "selected": selection.get("selectionDevelopmentMetrics"),
        },
        "holdout": {
            "role": "release_check_frozen_selection_model",
            "untouchedReleaseCheck": gate_result["releaseCheck"][
                "untouchedReleaseCheck"],
            "historicalRetrospective": gate_result["releaseCheck"][
                "historicalRetrospective"],
            "syntheticFixture": gate_result["releaseCheck"][
                "syntheticFixture"],
            "gatePassed": gate_result["gatePassed"],
            "base": gate_result["referenceMetrics"],
            "matchupCandidate": gate_result["candidateRawMetrics"],
            "uncalibratedSelected": gate_result["candidateRawMetrics"],
            "calibratedCandidate": gate_result["candidateMetrics"],
            "reference": gate_result["referenceMetrics"],
            "candidate": gate_result["candidateMetrics"],
            "released": gate_result["releasedMetrics"],
        },
        "countStats": [],
        "boxScoreCountStats": [],
        "selectionGate": {
            "version": SELECTION_GATE_VERSION,
            "predeclarationVersion": SELECTION_PRECLARATION_VERSION,
            "selectionGateVersion": SELECTION_GATE_VERSION,
            "gateVersion": GATE_VERSION,
            "predeclaration": predeclaration_value,
            "fitManifest": manifest,
            "selection": selection_summary,
            "candidateConfig": _config_manifest(candidate_config),
            "referenceConfig": _config_manifest(reference_config),
            "releasedConfig": _config_manifest(released_config),
            "selectionUsesReleaseCheckOutcomes": False,
            "candidateSelectionCompletedBeforeReleaseCheck": True,
            "diagnosticCohorts": cohorts,
        },
        "fitManifest": manifest,
        "releaseCheck": gate_result["releaseCheck"],
        "deploymentRefit": deployment_info,
        "legacyDiagnostics": {
            "holdoutFieldRole": (
                "labelled release-check diagnostics for the frozen "
                "selection model; historical calls are retrospective "
                "diagnostics and cannot be relabelled untouched"),
            "deploymentRefitPerformanceClaimed": False,
        },
    }
    diagnostic_payload.update({
        "fitResultAvailable": True,
        "releasedFallbackRetained": not bool(
            gate_result["gatePassed"]
            and not gate_result["retainedDefault"]),
        "predeclaration": predeclaration_value,
        "fitManifestSha256": manifest["manifestSha256"],
        "gatePassed": gate_result["gatePassed"],
        "gateStatus": gate_result["gateStatus"],
        "failedReasons": gate_result["releaseCheck"]["failedReasons"],
        "retainedDefault": gate_result["retainedDefault"],
        "evidenceClass": gate_result["releaseCheck"]["evidenceClass"],
        "accuracyClaimStatus": gate_result["releaseCheck"][
            "accuracyClaimStatus"],
        "untouchedReleaseCheck": gate_result["releaseCheck"][
            "untouchedReleaseCheck"],
        "historicalRetrospective": gate_result["releaseCheck"][
            "historicalRetrospective"],
        "syntheticFixture": gate_result["releaseCheck"]["syntheticFixture"],
        "selectionSampleCounts": selection_summary[
            "selectionSampleCounts"],
        "releasedConfiguration": _config_manifest(released_config),
        "diagnosticOnly": bool(
            gate_result["releaseCheck"]["historicalRetrospective"]
            or gate_result["releaseCheck"]["syntheticFixture"]),
        "reason": None,
    })
    if diagnostics is not None:
        diagnostics.clear()
        diagnostics.update(_json_safe(diagnostic_payload))
    return _json_safe(result)
