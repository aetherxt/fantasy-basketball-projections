"""Part II.7 adaptive ensemble challenger over paired component forecasts.

This module implements the experimental adaptive-ensemble arm for the
prospective-2027 batch.  It is deliberately self-contained and does not change
any shared contract module, production default, service or migration.

What is implemented
-------------------
* **Component panel contract** for aligned paired component forecasts
  (``score_only`` = fpts + aligned minutes draws; ``rescoreable_box`` =
  complete coherent canonical box lines + aligned minutes).  A component panel
  is validated against the canonical case set, draw IDs, scoring revision and
  draw count before any fit, update or forecast is produced.
* **Frozen simplex mixture fit**: mean-CRPS optimal weights on an earlier
  chronological out-of-fold block using the exact pairwise-draw identity
  ``CRPS(w) = w.A - 0.5 w.B w`` with sorted-draw / searchsorted terms, so ties
  are handled exactly.  The best single component is selected on the same
  fit cohort by weighted component CRPS.
* **Adaptive state**: the frozen weights are re-estimated at weekly update
  cutoffs from a pooled, exponentially recency-weighted mean of *recent
  component CRPS* over already-issued component-complete forecasts whose
  verified label revision was known before the cutoff.  The update is a
  KL-regularised reweighting of the frozen prior,
  ``w_i ~ w_fixed_i * exp(-eta * (rbar_i - min rbar))`` (zero-weight frozen
  components stay zero), followed by a water-filling weight cap.  Delayed
  labels, corrected label revisions (new revision) and exact idempotent
  replay/resume are handled by an immutable label-event feed.
* **Deterministic draw-level mixture**: for each joint draw ID ``d`` one
  compatible component is selected by deterministic stratified allocation of
  ``weights * draw_count`` (largest remainder) assigned to draw IDs through a
  case-seeded permutation; the selected component keeps its own draw at the
  *same* draw ID together with its full line/dependence semantics.  With all
  weight on one component the ensemble reproduces that component exactly.
* **Predeclared missing-component fallback**: configured positive weights are
  renormalised over available components; if none is available the declared
  best fixed component is used alone; if that is unavailable too the case is
  abstained with a distinct reason.  In ``rescoreable_box`` mode components
  that carry only direct score draws are incompatible, are renormalised away
  in the same deterministic way, and the whole selected box line is rescored
  under the active scoring weights.
* **Manifests and ledger**: an ensemble manifest binds the fit cutoff, fit
  cohort hash, frozen weights, tuning evidence, component identities and
  source hashes; validation rejects a fit cutoff that postdates any evaluation
  origin.
* **Evaluation adapter**: normalized forecast mappings for
  ``model.prospective_eval.evaluate_forecasts`` / contract records for
  ``build_retrospective_record``; full-cohort coverage accounting derives
  ensemble availability/fallback from component presence metadata.

All retrospective/diagnostic use is labelled ``retrospective_diagnostic``;
this module never creates serving or release evidence.
"""
from __future__ import annotations

import hashlib
import json
import math
from collections import Counter
from collections.abc import Mapping
from datetime import date, datetime, timedelta, timezone
from pathlib import Path

import numpy as np

from . import prospective_contract as pc
from . import prospective_eval as pe

ENSEMBLE_VERSION = "part2-task7-adaptive-ensemble-1"
MODEL_VERSION = "part2-task7-challenger-ensemble-1"
MANIFEST_VERSION = "part2-task7-ensemble-manifest-1"
COMPONENT_VERSION = "task2-retained-arm-1"
FALLBACK_POLICY = "renormalize_available_then_best_component"
UPDATE_POLICY = "kl_regularized_recent_component_crps"

SCORE_ONLY = "score_only"
RESCOREABLE = "rescoreable_box"
ENSEMBLE_KINDS = (SCORE_ONLY, RESCOREABLE)

# Canonical alphabetical component panel: the six retained paired Task 2 arms.
TASK2_COMPONENTS = (
    "hmm_current",
    "hmm_dispersion",
    "hmm_role_off",
    "online_update",
    "pooled_fixed",
    "recent_workload",
)
CALIBRATION_COMPONENTS = TASK2_COMPONENTS

# Diagnostic chronology (all Task 2 blocks were already inspected in Task 2;
# every block used here is labelled development/diagnostic).
DIAGNOSTIC_PLAN = {
    "fitBlock": "confirmation",
    "fitCutoffUtc": "2026-04-17T00:00:00Z",
    "fitFirstTargetDate": "2026-01-16",
    "fitLastTargetDate": "2026-04-12",
    # Conservative cutoff: last fit target is 2026-04-12, last fit label is
    # known from 2026-04-14T00:00:00Z (target + 2 days); 2026-04-17 is 5 days
    # after the last target and 3 days after the last label.
    "fitLastLabelKnownFromUtc": "2026-04-14T00:00:00Z",
    "devFitFirstTargetDate": "2026-01-16",
    "devFitLastTargetDate": "2026-02-22",
    "devAdaptFirstTargetDate": "2026-02-23",
    "devAdaptLastTargetDate": "2026-04-12",
    "devFitWeeks": ("2026-W03", "2026-W04", "2026-W05",
                    "2026-W06", "2026-W07", "2026-W08"),
    "devAdaptWeeks": ("2026-W09", "2026-W10", "2026-W11",
                      "2026-W12", "2026-W13", "2026-W14", "2026-W15"),
    "evaluationBlock": "final_validation",
    "evaluationEvidenceRole": "diagnostic",
    "evaluationWeeks": ("2026-W43", "2026-W44", "2026-W45", "2026-W46",
                        "2026-W47", "2026-W48", "2026-W49", "2026-W50",
                        "2026-W51"),
    "evaluationFirstTargetDate": "2026-10-21",
    "evaluationLastTargetDate": "2026-12-15",
    "labelAvailabilityLagDays": 2,
    "updateCadence": "weekly Monday 12:00Z",
    "sliceOutcomes": 833,
    "sliceCases": 2499,
}

# Tuning grid and selection rule for the adaptive update (development only).
HYPERPARAMETER_GRID = {
    "recencyHalfLifeDays": (7, 14, 28),
    "learningRate": (2.0, 4.0, 8.0, 16.0),
    "weightCap": (0.50, 0.55, 0.60, 0.65, 0.70, 0.80),
}
HYPERPARAMETER_TOLERANCE = 0.001
DEFAULT_HYPERPARAMETERS = {
    "recencyHalfLifeDays": 28,
    "learningRate": 16.0,
    "weightCap": 0.55,
    "minFeedWeight": 20.0,
}
SELECTION_RULE = (
    "minimise weighted mean dev-adapt expected CRPS over the grid; among "
    "candidates within 0.001 CRPS of the grid minimum, prefer the largest "
    "learningRate (strongest update), then the largest weightCap, then the "
    "longest recencyHalfLifeDays")
LABEL_STATES = ("verified_played", "verified_dnp", "unverified", "pending",
                "missing")
UPDATE_HISTORY_FIELDS = (
    "updateCutoffUtc", "updated", "reason", "feedCaseCount",
    "feedOutcomeCount", "feedWeight", "componentRecentCrps", "weights",
)


class EnsembleError(ValueError):
    """Base error for the adaptive ensemble challenger."""


class EnsembleContractError(EnsembleError):
    """Rejected component payload, case set, scoring identity or manifest."""


class EnsembleStateConflictError(EnsembleError):
    """Conflicting label revision or non-resumable adaptive state."""


# ---------------------------------------------------------------------------
# Case / label helpers
# ---------------------------------------------------------------------------


def case_key(case: Mapping) -> str:
    key = case.get("caseKey")
    if key:
        return str(key)
    canonical = case.get("canonicalCase") or {}
    if canonical.get("caseKey"):
        return str(canonical["caseKey"])
    raise EnsembleContractError("case is missing caseKey/canonicalCase")


def case_player_game_key(case: Mapping) -> str:
    key = case.get("playerGameKey")
    if key:
        return str(key)
    outcome_id = case.get("outcomeId")
    if outcome_id:
        return str(outcome_id)
    canonical = case.get("canonicalCase") or {}
    return pc.player_game_key(
        str(case.get("season", canonical.get("season"))),
        str(case.get("gameId", canonical.get("gameId"))),
        str(case.get("playerId", canonical.get("playerId"))))


def case_target_date(case: Mapping) -> str:
    value = case.get("targetDate")
    if value:
        return str(value)[:10]
    canonical = case.get("canonicalCase") or {}
    if canonical.get("targetDate"):
        return str(canonical["targetDate"])[:10]
    raise EnsembleContractError("case is missing targetDate")


def case_origin_utc(case: Mapping) -> str:
    value = case.get("scheduledOriginUtc") or case.get("origin")
    if value:
        return pc.iso_utc(value)
    canonical = case.get("canonicalCase") or {}
    if canonical.get("scheduledOriginUtc"):
        return pc.iso_utc(canonical["scheduledOriginUtc"])
    raise EnsembleContractError("case is missing origin/scheduledOriginUtc")


def case_weight(case: Mapping) -> float:
    value = case.get("caseWeight", case.get("case_weight"))
    return 1.0 if value is None else float(value)


def case_seed(case: Mapping) -> str:
    value = case.get("seed")
    if value is not None and str(value) != "":
        return str(value)
    return case_key(case)


def iso_week(target_date: str) -> str:
    day = date.fromisoformat(str(target_date)[:10])
    year, week, _ = day.isocalendar()
    return f"{year}-W{week:02d}"


def week_monday(week_key: str) -> date:
    try:
        year_text, week_text = str(week_key).split("-W")
        return date.fromisocalendar(int(year_text), int(week_text), 1)
    except (ValueError, TypeError) as error:
        raise EnsembleError(f"invalid ISO week key: {week_key!r}") from error


def update_cutoff_for_week(week_key: str) -> datetime:
    """Weekly update cutoff: Monday 12:00Z of the ISO week."""
    return datetime.combine(week_monday(week_key), datetime.min.time(),
                            tzinfo=timezone.utc) + timedelta(hours=12)


def label_known_from(target_date: str, *,
                     lag_days: int = DIAGNOSTIC_PLAN[
                         "labelAvailabilityLagDays"]) -> str:
    """Diagnostic label availability: ``targetDate + lag_days`` at 00:00Z.

    A scheduled target-date game is treated as having a verified final known
    from two days later; this is the predeclared Task 2 retrospective label
    availability policy used only by the bounded diagnostic.
    """
    day = date.fromisoformat(str(target_date)[:10]) + timedelta(days=int(lag_days))
    return datetime.combine(day, datetime.min.time(),
                            tzinfo=timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def normalize_label_event(event: Mapping, *, default_lag_days: int = 2) -> dict:
    """Validate and canonicalise one immutable label revision event."""
    if not isinstance(event, Mapping):
        raise EnsembleContractError("label event must be a mapping")
    pg = event.get("playerGameKey")
    if not pg:
        raise EnsembleContractError("label event missing playerGameKey")
    revision = event.get("revision")
    if isinstance(revision, bool) or not isinstance(revision, int) or revision < 1:
        raise EnsembleContractError(
            f"label event revision must be a positive integer: {revision!r}")
    state = str(event.get("outcomeState"))
    if state not in LABEL_STATES:
        raise EnsembleContractError(f"unknown label outcomeState: {state!r}")
    target = event.get("targetDate")
    if not target:
        raise EnsembleContractError("label event missing targetDate")
    target = str(target)[:10]
    date.fromisoformat(target)
    known_raw = event.get("knownFrom")
    known = (pc.iso_utc(known_raw) if known_raw is not None
             else label_known_from(target, lag_days=default_lag_days))
    known_dt = pc.parse_utc(known)
    fpts = event.get("actualFpts")
    minutes = event.get("actualMinutes")
    if state == "verified_played":
        if fpts is None or minutes is None:
            raise EnsembleContractError(
                "verified_played label requires actualFpts and actualMinutes")
        fpts = float(fpts)
        minutes = float(minutes)
        if not (math.isfinite(fpts) and math.isfinite(minutes)):
            raise EnsembleContractError("label actuals must be finite")
        if minutes < 0 or minutes > 72:
            raise EnsembleContractError("label actualMinutes out of [0, 72]")
    else:
        if fpts is not None or minutes is not None:
            raise EnsembleContractError(
                f"label state {state!r} must not carry actual stats")
    payload = {
        "playerGameKey": str(pg),
        "revision": int(revision),
        "revisionId": str(event.get("revisionId")
                          or f"{pg}:rev{int(revision)}"),
        "targetDate": target,
        "knownFrom": known,
        "outcomeState": state,
        "actualFpts": fpts,
        "actualMinutes": minutes,
    }
    if known_dt <= pc.parse_utc("1970-01-01T00:00:00Z"):
        raise EnsembleContractError("label knownFrom must be after epoch")
    return payload


def _label_fingerprint(event: Mapping) -> str:
    return pc.sha256_canonical({
        "playerGameKey": event["playerGameKey"],
        "revision": event["revision"],
        "targetDate": event["targetDate"],
        "knownFrom": event["knownFrom"],
        "outcomeState": event["outcomeState"],
        "actualFpts": event["actualFpts"],
        "actualMinutes": event["actualMinutes"],
    })


def _canonical_label_events(events) -> list[dict]:
    """Deduplicate exact replays and reject conflicting revisions."""
    by_revision: dict[tuple[str, int], tuple[str, dict]] = {}
    for raw in events:
        event = normalize_label_event(raw)
        key = (event["playerGameKey"], event["revision"])
        fingerprint = _label_fingerprint(event)
        if key in by_revision:
            existing_fp, existing = by_revision[key]
            if existing_fp != fingerprint:
                raise EnsembleStateConflictError(
                    f"conflicting label content for {key[0]} revision "
                    f"{key[1]} (delayed copy differs; corrections require a "
                    "new revision)")
            continue
        by_revision[key] = (fingerprint, event)
    return [by_revision[key][1] for key in sorted(by_revision)]


def labels_known_at(events, cutoff_utc) -> dict[str, dict]:
    """Latest revision per outcome whose knownFrom is at or before cutoff."""
    cutoff = pc.parse_utc(pc.iso_utc(cutoff_utc))
    chosen: dict[str, dict] = {}
    for event in _canonical_label_events(events):
        if pc.parse_utc(event["knownFrom"]) <= cutoff:
            current = chosen.get(event["playerGameKey"])
            if current is None or event["revision"] > current["revision"]:
                chosen[event["playerGameKey"]] = event
    return chosen


# ---------------------------------------------------------------------------
# Component panel validation
# ---------------------------------------------------------------------------


def _aligned_draw_ids(draw_count: int) -> list[int]:
    return list(range(int(draw_count)))


def _finite_array(value, *, label: str, draw_count: int):
    try:
        array = np.asarray(value, dtype=np.float64)
    except (TypeError, ValueError) as error:
        raise EnsembleContractError(f"{label} is not numeric") from error
    if array.ndim != 1 or len(array) != draw_count:
        raise EnsembleContractError(
            f"{label} must be a 1-D array of length {draw_count}, got "
            f"shape {array.shape}")
    if not np.isfinite(array).all():
        raise EnsembleContractError(f"{label} contains non-finite draws")
    return array


def _validate_box_lines(box_lines, *, label: str, draw_count: int) -> dict:
    from . import model as model_module

    if not isinstance(box_lines, Mapping):
        raise EnsembleContractError(f"{label}.boxLines must be a mapping")
    missing = [field for field in model_module.COUNTS if field not in box_lines]
    if missing:
        raise EnsembleContractError(
            f"{label}.boxLines missing canonical counts: {missing}")
    extra = [field for field in box_lines
             if field not in model_module.COUNTS]
    if extra:
        raise EnsembleContractError(
            f"{label}.boxLines has non-canonical fields: {extra}")
    resolved = {}
    for field in model_module.COUNTS:
        values = np.asarray(box_lines[field])
        if values.ndim != 1 or len(values) != draw_count:
            raise EnsembleContractError(
                f"{label}.boxLines[{field!r}] must be 1-D length {draw_count}")
        if values.dtype.kind not in ("i", "u"):
            if values.dtype.kind != "f" or not np.all(values == np.floor(values)):
                raise EnsembleContractError(
                    f"{label}.boxLines[{field!r}] must be integral counts")
        values = values.astype(np.int64)
        if (values < 0).any() or (values > 1000).any():
            raise EnsembleContractError(
                f"{label}.boxLines[{field!r}] out of range")
        resolved[field] = values
    if (resolved["fgm"] > resolved["fga"]).any():
        raise EnsembleContractError(f"{label}: fgm exceeds fga")
    if (resolved["fg3m"] > resolved["fga"]).any() or \
            (resolved["fg3m"] > resolved["fgm"]).any():
        raise EnsembleContractError(f"{label}: invalid fg3m identity")
    if (resolved["ftm"] > resolved["fta"]).any():
        raise EnsembleContractError(f"{label}: ftm exceeds fta")
    if (resolved["fg3a"] > resolved["fga"]).any():
        raise EnsembleContractError(f"{label}: fg3a exceeds fga")
    return resolved


def validate_component_payload(payload, *, case_key_value: str, component: str,
                               draw_count: int, scoring_revision: str,
                               ensemble_kind: str) -> dict:
    """Validate one component forecast for one case.

    Returns a normalized payload with ``fpts``/``minutes`` arrays,
    ``boxLines`` (or None), ``hasBoxLines`` and ``scoringVersion``.  Hard
    contract violations raise :class:`EnsembleContractError`; the only
    non-error mismatch is a score-only component in ``rescoreable_box`` mode,
    which is reported as ``hasBoxLines=False`` and handled by the declared
    fallback renormalisation.
    """
    if ensemble_kind not in ENSEMBLE_KINDS:
        raise EnsembleContractError(f"unsupported ensemble kind: {ensemble_kind}")
    if not isinstance(payload, Mapping):
        raise EnsembleContractError(
            f"component {component} case {case_key_value}: payload must be a "
            "mapping")
    declared_version = payload.get("scoringVersion")
    if declared_version is not None and not isinstance(declared_version, str):
        raise EnsembleContractError(
            f"component {component} case {case_key_value}: scoringVersion "
            "must be a string")
    draw_ids = payload.get("drawIds")
    if draw_ids is not None:
        if list(draw_ids) != _aligned_draw_ids(draw_count):
            raise EnsembleContractError(
                f"component {component} case {case_key_value}: drawIds must "
                f"be exactly 0..{draw_count - 1}")
    minutes = _finite_array(
        payload.get("minutes"), label=f"{component}:{case_key_value}.minutes",
        draw_count=draw_count)
    if (minutes < 0).any() or (minutes > 72).any():
        raise EnsembleContractError(
            f"component {component} case {case_key_value}: minutes outside "
            "[0, 72]")
    fpts = payload.get("fpts")
    normalized_fpts = None
    if fpts is not None:
        normalized_fpts = _finite_array(
            fpts, label=f"{component}:{case_key_value}.fpts",
            draw_count=draw_count)
    box_lines = payload.get("boxLines")
    resolved_box = None
    if box_lines is not None:
        resolved_box = _validate_box_lines(
            box_lines, label=f"{component}:{case_key_value}",
            draw_count=draw_count)
    if ensemble_kind == SCORE_ONLY:
        if normalized_fpts is None:
            raise EnsembleContractError(
                f"component {component} case {case_key_value}: score_only "
                "component requires fpts draws")
        if declared_version is None:
            raise EnsembleContractError(
                f"component {component} case {case_key_value}: score_only "
                "component requires explicit scoringVersion")
        if declared_version != scoring_revision:
            raise EnsembleContractError(
                f"component {component} case {case_key_value}: scoring "
                f"version mismatch {declared_version!r} != "
                f"{scoring_revision!r}; score-only draws cannot be rescored")
    else:
        if declared_version is None:
            raise EnsembleContractError(
                f"component {component} case {case_key_value}: missing "
                "scoringVersion")
        if normalized_fpts is not None:
            pass
        elif resolved_box is None:
            raise EnsembleContractError(
                f"component {component} case {case_key_value}: must carry "
                "fpts draws or complete boxLines")
    return {
        "fpts": normalized_fpts,
        "minutes": minutes,
        "boxLines": resolved_box,
        "hasBoxLines": resolved_box is not None,
        "scoringVersion": declared_version,
    }


def validate_component_panel(cases, component_forecasts, *, components=(
        TASK2_COMPONENTS), draw_count: int = pc.DRAW_COUNT,
        scoring_revision: str = pc.SCORING_REVISION,
        ensemble_kind: str = SCORE_ONLY) -> dict:
    """Validate the canonical case set and the component forecast panel.

    ``component_forecasts`` maps component -> ``{caseKey: payload or None}``.
    A missing case entry or ``None`` payload is a *missing component* that is
    handled by the declared fallback; unknown case keys, duplicate case keys,
    missing component ids and malformed payloads are rejected.
    """
    if ensemble_kind not in ENSEMBLE_KINDS:
        raise EnsembleContractError(f"unsupported ensemble kind: {ensemble_kind}")
    components = tuple(components)
    if not components:
        raise EnsembleContractError("component panel is empty")
    if len(set(components)) != len(components):
        raise EnsembleContractError("component ids must be unique")
    if isinstance(draw_count, bool) or not isinstance(draw_count, int) or \
            draw_count < 2:
        raise EnsembleContractError("draw_count must be an integer >= 2")
    if not isinstance(component_forecasts, Mapping):
        raise EnsembleContractError("component_forecasts must be a mapping")
    unknown_components = sorted(set(component_forecasts) - set(components))
    if unknown_components:
        raise EnsembleContractError(
            f"unexpected component ids: {unknown_components}")
    case_keys = [case_key(case) for case in cases]
    if len(set(case_keys)) != len(case_keys):
        raise EnsembleContractError("cases contain duplicate case keys")
    known = set(case_keys)
    normalized = {component: {} for component in components}
    present_counts = Counter()
    for component in components:
        mapping = component_forecasts.get(component) or {}
        if not isinstance(mapping, Mapping):
            raise EnsembleContractError(
                f"component {component}: forecasts must be a mapping")
        unknown = sorted(set(mapping) - known)
        if unknown:
            raise EnsembleContractError(
                f"component {component}: forecasts for unknown cases "
                f"{unknown[:5]}")
        for key, payload in mapping.items():
            if payload is None:
                continue
            normalized[component][key] = validate_component_payload(
                payload, case_key_value=key, component=component,
                draw_count=draw_count, scoring_revision=scoring_revision,
                ensemble_kind=ensemble_kind)
            present_counts[component] += 1
    return {
        "components": list(components),
        "drawCount": int(draw_count),
        "scoringRevision": str(scoring_revision),
        "ensembleKind": ensemble_kind,
        "caseCount": len(case_keys),
        "presentCounts": {c: int(present_counts.get(c, 0))
                          for c in components},
        "normalized": normalized,
    }


# ---------------------------------------------------------------------------
# CRPS and mixture terms (exact, ties handled by sorted-draw identity)
# ---------------------------------------------------------------------------


def empirical_crps(draws, actual) -> np.ndarray:
    """Empirical CRPS for (..., draw_count) draws against actual(s).

    ``CRPS = E|X - y| - 0.5 E|X - X'|`` with the exact sorted-draw identity;
    ties are handled exactly because the pairwise term is computed from the
    sorted draws with the ``(2i - n - 1)`` coefficient.
    """
    values = np.asarray(draws, dtype=np.float64)
    target = np.asarray(actual, dtype=np.float64)
    sorted_values = np.sort(values, axis=-1)
    n = sorted_values.shape[-1]
    abs_term = np.abs(sorted_values - target[..., None]).mean(axis=-1)
    coefficients = (2.0 * np.arange(1, n + 1, dtype=np.float64) - n - 1.0)
    pair_term = (sorted_values * coefficients).sum(axis=-1) * (2.0 / (n * n))
    return abs_term - 0.5 * pair_term


def _sorted_prefix(values: np.ndarray):
    sorted_values = np.sort(np.asarray(values, dtype=np.float64), axis=1)
    prefix = np.zeros((sorted_values.shape[0], sorted_values.shape[1] + 1),
                      dtype=np.float64)
    np.cumsum(sorted_values, axis=1, out=prefix[:, 1:])
    return sorted_values, prefix


def case_pair_expectation(left, right) -> np.ndarray:
    """Per-case ``mean_{a,b} |x_a - y_b|`` using exact sorted searchsorted."""
    left_sorted, left_prefix = _sorted_prefix(np.asarray(left, dtype=np.float64))
    right_sorted, _ = _sorted_prefix(np.asarray(right, dtype=np.float64))
    n, d = left_sorted.shape
    output = np.empty(n, dtype=np.float64)
    for index in range(n):
        row = left_sorted[index]
        other = right_sorted[index]
        prefix = left_prefix[index]
        positions = np.searchsorted(row, other)
        left_sum = prefix[positions]
        total = prefix[d]
        output[index] = float(
            (other * positions - left_sum + (total - left_sum)
             - other * (d - positions)).mean() / d)
    return output


def case_mixture_terms(cases, component_forecasts, *, components, labels,
                       cutoff_utc, draw_count, scoring_revision,
                       ensemble_kind=SCORE_ONLY) -> dict:
    """Per-case A, B and component CRPS for component-complete played cases.

    A ``(n, K)``: ``mean |X_ci - y_c|``; B ``(n, K, K)``: ``mean |X_ci - X_cj|``;
    ``componentsCrps`` ``(n, K)``: ``A_ci - 0.5 B_cii``.  Only cases whose
    latest label revision known at ``cutoff_utc`` is ``verified_played`` and
    whose component panel is complete are included.
    """
    components = tuple(components)
    known = labels_known_at(labels, cutoff_utc)
    panel = validate_component_panel(
        cases, component_forecasts, components=components,
        draw_count=draw_count, scoring_revision=scoring_revision,
        ensemble_kind=ensemble_kind)
    normalized = panel["normalized"]
    fit_cases = []
    actual_fpts = []
    actual_minutes = []
    excluded = Counter()
    for case in cases:
        key = case_key(case)
        event = known.get(case_player_game_key(case))
        if event is None:
            excluded["unlabeled_at_cutoff"] += 1
            continue
        if event["outcomeState"] != "verified_played":
            excluded["non_played_label"] += 1
            continue
        missing = [c for c in components if key not in normalized[c]]
        if missing:
            excluded["missing_component"] += 1
            continue
        fit_cases.append(case)
        actual_fpts.append(event["actualFpts"])
        actual_minutes.append(event["actualMinutes"])
    n = len(fit_cases)
    k_count = len(components)
    a_terms = np.empty((n, k_count), dtype=np.float64)
    b_terms = np.empty((n, k_count, k_count), dtype=np.float64)
    actual = np.asarray(actual_fpts, dtype=np.float64)
    fit_keys = [case_key(case) for case in fit_cases]
    draw_arrays = {}
    sorted_arrays = {}
    prefix_arrays = {}
    for index, component in enumerate(components):
        draws = np.stack([normalized[component][key]["fpts"]
                          for key in fit_keys]) if n else \
            np.empty((0, draw_count), dtype=np.float64)
        draw_arrays[component] = draws
        if n:
            a_terms[:, index] = np.abs(draws - actual[:, None]).mean(axis=1)
            sorted_arrays[component], prefix_arrays[component] = \
                _sorted_prefix(draws)
    for first in range(k_count):
        left_component = components[first]
        for second in range(first, k_count):
            right_component = components[second]
            if n:
                left = sorted_arrays[left_component]
                right = sorted_arrays[right_component]
                prefix = prefix_arrays[left_component]
                d = left.shape[1]
                values = np.empty(n, dtype=np.float64)
                for row in range(n):
                    other = right[row]
                    positions = np.searchsorted(left[row], other)
                    left_sum = prefix[row][positions]
                    total = prefix[row][d]
                    values[row] = float(
                        (other * positions - left_sum
                         + (total - left_sum)
                         - other * (d - positions)).mean() / d)
            else:
                values = np.empty(0, dtype=np.float64)
            b_terms[:, first, second] = values
            b_terms[:, second, first] = values
    component_crps = a_terms - 0.5 * np.einsum("nii->ni", b_terms)
    return {
        "cases": fit_cases,
        "caseKeys": [case_key(case) for case in fit_cases],
        "actualFpts": actual,
        "actualMinutes": np.asarray(actual_minutes, dtype=np.float64),
        "weights": np.asarray([case_weight(case) for case in fit_cases],
                              dtype=np.float64),
        "A": a_terms,
        "B": b_terms,
        "componentCrps": component_crps,
        "components": list(components),
        "excluded": dict(sorted(excluded.items())),
        "labelsKnownAtCutoff": len(known),
    }


# ---------------------------------------------------------------------------
# Simplex optimisation (frozen fit)
# ---------------------------------------------------------------------------


def _project_simplex_cap(weights, cap: float | None) -> np.ndarray:
    """Normalise nonnegative weights and apply a water-filling weight cap."""
    vector = np.maximum(np.asarray(weights, dtype=np.float64), 0.0)
    total = float(vector.sum())
    if total <= 0:
        raise EnsembleError("weights must have positive mass")
    vector = vector / total
    if cap is None:
        return vector
    cap = float(cap)
    if cap >= 1.0 - 1e-15:
        return vector
    support = int((vector > 0).sum())
    if support == 0:
        raise EnsembleError("weights must have positive mass")
    if cap * support < 1.0 - 1e-12:
        cap = 1.0 / support
    for _ in range(100):
        over = vector > cap + 1e-15
        if not over.any():
            break
        excess = float((vector[over] - cap).sum())
        vector[over] = cap
        free = ~over
        if not free.any():
            break
        free_sum = float(vector[free].sum())
        if free_sum <= 0:
            raise EnsembleError("cannot redistribute capped weight mass")
        vector[free] += excess * vector[free] / free_sum
    return vector / vector.sum()


def _optimize_simplex_weights(alpha, beta, *, components,
                              tolerance=1e-12) -> tuple[np.ndarray, dict]:
    """Minimise ``alpha.w - 0.5 w.beta.w`` over the simplex (multi-start)."""
    alpha = np.asarray(alpha, dtype=np.float64)
    beta = np.asarray(beta, dtype=np.float64)
    k_count = len(alpha)
    equal = np.full(k_count, 1.0 / k_count, dtype=np.float64)

    def objective(weights):
        return float(alpha @ weights - 0.5 * weights @ beta @ weights)

    def gradient(weights):
        return alpha - beta @ weights

    starts = [equal] + [np.eye(k_count)[index] for index in range(k_count)]
    records = []
    best = None
    best_record = None
    try:
        from scipy.optimize import minimize
        have_scipy = True
    except Exception:  # noqa: BLE001 - optional dependency
        have_scipy = False
    if have_scipy:
        constraints = [{
            "type": "eq",
            "fun": lambda weights: float(weights.sum() - 1.0),
            "jac": lambda weights: np.ones_like(weights),
        }]
        bounds = [(0.0, 1.0)] * k_count
        for start in starts:
            result = minimize(
                objective, start, jac=gradient, method="SLSQP",
                bounds=bounds, constraints=constraints,
                options={"ftol": 1e-14, "maxiter": 2000, "disp": False})
            weights = np.maximum(np.asarray(result.x, dtype=np.float64), 0.0)
            if weights.sum() <= 0 or not np.isfinite(weights).all():
                continue
            weights = weights / weights.sum()
            value = objective(weights)
            records.append({
                "start": [round(float(v), 6) for v in start],
                "success": bool(result.success),
                "iterations": int(getattr(result, "nit", -1)),
                "objective": value,
            })
            if best is None or value < objective(best) - 1e-15:
                best = weights
                best_record = records[-1]
        method = "scipy.optimize.minimize SLSQP multi-start (equal + corners)"
    else:
        method = "equal-weight fallback (scipy unavailable)"
    if best is None or not np.isfinite(best).all():
        best = equal
        method = "equal-weight fallback (optimizer failed)"
        best_record = None
    best = np.maximum(best, 0.0)
    # Snap numerically-zero boundary weights so the frozen support is exactly
    # the positive set (adaptive updates keep zero-weight components at zero).
    best[best < 1e-9] = 0.0
    best = best / best.sum()
    optimizer = {
        "method": method,
        "constraint": "sum(weights)=1, weights>=0",
        "starts": records,
        "selectedStart": best_record,
        "objectiveEqual": objective(equal),
        "objectiveFitted": objective(best),
        "fallbackUsed": not have_scipy or best_record is None,
    }
    return best, optimizer


def fit_fixed_ensemble(cases, component_forecasts, labels, *,
                       components=TASK2_COMPONENTS,
                       fit_cutoff_utc=DIAGNOSTIC_PLAN["fitCutoffUtc"],
                       fit_block=DIAGNOSTIC_PLAN["fitBlock"],
                       draw_count=pc.DRAW_COUNT,
                       scoring_revision=pc.SCORING_REVISION,
                       ensemble_kind=SCORE_ONLY) -> dict:
    """Fit frozen simplex mixture weights and select the best fixed component.

    The fit cohort is the set of cases whose verified played label was known
    at or before ``fit_cutoff_utc`` and for which every component forecast is
    present.  Cases missing a component are excluded from the fit and counted;
    the frozen fit is not renormalised per case.
    """
    components = tuple(components)
    terms = case_mixture_terms(
        cases, component_forecasts, components=components, labels=labels,
        cutoff_utc=fit_cutoff_utc, draw_count=draw_count,
        scoring_revision=scoring_revision, ensemble_kind=ensemble_kind)
    fit_cases = terms["cases"]
    if not fit_cases:
        raise EnsembleError("fit cohort is empty")
    case_weights = terms["weights"]
    total_weight = float(case_weights.sum())
    weight_fractions = case_weights / total_weight
    alpha = (weight_fractions[:, None] * terms["A"]).sum(axis=0)
    beta = np.einsum("n,nij->ij", weight_fractions, terms["B"])
    weights, optimizer = _optimize_simplex_weights(
        alpha, beta, components=components)
    component_crps = {
        component: float((weight_fractions
                          * terms["componentCrps"][:, index]).sum())
        for index, component in enumerate(components)}
    expected_crps = float(
        alpha @ weights - 0.5 * weights @ beta @ weights)
    best_component = min(components, key=lambda c: (component_crps[c], c))
    weeks = sorted({iso_week(case_target_date(case)) for case in fit_cases})
    fit_cohort = {
        "cases": len(fit_cases),
        "distinctOutcomes": len({case_player_game_key(case)
                                 for case in fit_cases}),
        "isoWeeks": len(weeks),
        "weekKeys": weeks,
        "weightSum": total_weight,
        "caseKeysSha256": pc.sha256_canonical(sorted(terms["caseKeys"])),
        "excluded": terms["excluded"],
        "labelsKnownAtCutoff": terms["labelsKnownAtCutoff"],
    }
    return {
        "ensembleVersion": ENSEMBLE_VERSION,
        "fitBlock": fit_block,
        "fitCutoffUtc": pc.iso_utc(fit_cutoff_utc),
        "components": list(components),
        "weights": {component: float(weights[index])
                    for index, component in enumerate(components)},
        "weightsVector": [float(value) for value in weights],
        "expectedCrps": expected_crps,
        "componentCrps": component_crps,
        "bestComponent": best_component,
        "bestComponentCrps": component_crps[best_component],
        "fitCohort": fit_cohort,
        "optimizer": optimizer,
        "alpha": [float(value) for value in alpha],
        "beta": [[float(value) for value in row] for row in beta],
    }


def fit_evidence_payload(fit: Mapping) -> dict:
    """Stable semantic payload hashed into the ensemble manifest."""
    return {
        "ensembleVersion": fit.get("ensembleVersion", ENSEMBLE_VERSION),
        "fitBlock": fit["fitBlock"],
        "fitCutoffUtc": pc.iso_utc(fit["fitCutoffUtc"]),
        "components": list(fit["components"]),
        "fitCohort": {
            "cases": fit["fitCohort"]["cases"],
            "distinctOutcomes": fit["fitCohort"]["distinctOutcomes"],
            "isoWeeks": fit["fitCohort"]["isoWeeks"],
            "weightSum": fit["fitCohort"]["weightSum"],
            "caseKeysSha256": fit["fitCohort"]["caseKeysSha256"],
        },
        "weights": {component: round(float(fit["weights"][component]), 12)
                    for component in fit["components"]},
        "bestComponent": fit["bestComponent"],
        "expectedCrps": round(float(fit["expectedCrps"]), 12),
    }


def fit_evidence_sha256(fit: Mapping) -> str:
    return pc.sha256_canonical(fit_evidence_payload(fit))


# ---------------------------------------------------------------------------
# Deterministic draw-level component selection
# ---------------------------------------------------------------------------


def allocation_counts(weights, draw_count: int) -> np.ndarray:
    """Deterministic largest-remainder allocation of draws to components."""
    vector = np.asarray(weights, dtype=np.float64)
    if vector.ndim != 1 or (vector < 0).any():
        raise EnsembleError("weights must be a nonnegative vector")
    total = float(vector.sum())
    if total <= 0:
        raise EnsembleError("weights must have positive mass")
    vector = vector / total
    raw = vector * int(draw_count)
    counts = np.floor(raw).astype(np.int64)
    remainder = int(draw_count) - int(counts.sum())
    if remainder > 0:
        fractional = raw - counts
        order = np.argsort(-fractional, kind="stable")
        counts[order[:remainder]] += 1
    if int(counts.sum()) != int(draw_count):
        raise EnsembleError("allocation counts do not sum to draw count")
    return counts


def deterministic_component_assignment(weights, *, seed, case_key_value: str,
                                       draw_count: int,
                                       components) -> tuple[np.ndarray, dict]:
    """Assign one component to each joint draw ID deterministically.

    Draw IDs are kept aligned with the selected component's own draw IDs:
    draw ``d`` of the ensemble is draw ``d`` of its selected component.  The
    allocation counts are the largest-remainder split of ``weights *
    draw_count``; the counts are placed on draw IDs through a case-seeded
    permutation, so the mapping is deterministic and reproducible.
    """
    vector = np.asarray(weights, dtype=np.float64)
    counts = allocation_counts(vector, draw_count)
    rng = np.random.default_rng(int(hashlib.sha256(
        f"{ENSEMBLE_VERSION}|{seed}|{case_key_value}|component-assignment"
        .encode()).hexdigest()[:16], 16))
    permutation = rng.permutation(int(draw_count))
    assignment = np.empty(int(draw_count), dtype=np.int64)
    cursor = 0
    for index, count in enumerate(counts):
        if count:
            assignment[permutation[cursor:cursor + int(count)]] = index
            cursor += int(count)
    if cursor != int(draw_count):
        raise EnsembleError("component assignment did not fill every draw")
    sampled = {components[index]: int(counts[index])
               for index in range(len(components))}
    return assignment, {
        "allocationCounts": sampled,
        "permutationSeed": int(hashlib.sha256(
            f"{ENSEMBLE_VERSION}|{seed}|{case_key_value}|component-assignment"
            .encode()).hexdigest()[:16], 16),
    }


# ---------------------------------------------------------------------------
# Adaptive state
# ---------------------------------------------------------------------------


def normalize_hyperparameters(hyperparameters: Mapping) -> dict:
    merged = dict(DEFAULT_HYPERPARAMETERS)
    merged.update(dict(hyperparameters or {}))
    validated = {
        "recencyHalfLifeDays": float(merged["recencyHalfLifeDays"]),
        "learningRate": float(merged["learningRate"]),
        "weightCap": float(merged["weightCap"]),
        "minFeedWeight": float(merged["minFeedWeight"]),
    }
    if not (validated["recencyHalfLifeDays"] > 0):
        raise EnsembleError("recencyHalfLifeDays must be positive")
    if validated["learningRate"] < 0:
        raise EnsembleError("learningRate must be nonnegative")
    if not (0 < validated["weightCap"] <= 1.0):
        raise EnsembleError("weightCap must be in (0, 1]")
    if validated["minFeedWeight"] < 0:
        raise EnsembleError("minFeedWeight must be nonnegative")
    return validated


class AdaptiveEnsemble:
    """Frozen-prior adaptive ensemble state over immutable label revisions.

    The weights at an update cutoff are a pure deterministic function of the
    frozen weights, the hyperparameters and the label events whose
    ``knownFrom`` is at or before the cutoff.  Updates are idempotent and
    resumable: replaying a cutoff recomputes exactly the same weights.
    """

    def __init__(self, *, components=TASK2_COMPONENTS, fixed_weights,
                 hyperparameters=None, pool_cases=(), labels=(),
                 component_forecasts=None, component_crps=None,
                 draw_count=pc.DRAW_COUNT,
                 scoring_revision=pc.SCORING_REVISION,
                 default_label_lag_days=2):
        self.components = tuple(components)
        if len(set(self.components)) != len(self.components) or \
                not self.components:
            raise EnsembleError("invalid component list")
        if isinstance(fixed_weights, Mapping):
            vector = np.asarray([float(fixed_weights.get(c, 0.0))
                                 for c in self.components], dtype=np.float64)
        else:
            vector = np.asarray(fixed_weights, dtype=np.float64)
            if len(vector) != len(self.components):
                raise EnsembleError("fixed_weights length mismatch")
        if (vector < 0).any() or not np.isfinite(vector).all():
            raise EnsembleError("fixed_weights must be finite and nonnegative")
        if abs(float(vector.sum()) - 1.0) > 1e-9:
            raise EnsembleError("fixed_weights must sum to 1")
        # Never renormalise an already-valid simplex: the fitted weights are
        # stored verbatim so state round-trips reproduce bit-identical priors.
        self.fixed_weights_vector = vector
        self.fixed_weights = {
            c: float(self.fixed_weights_vector[i])
            for i, c in enumerate(self.components)}
        self.hyperparameters = normalize_hyperparameters(hyperparameters)
        self.draw_count = int(draw_count)
        self.scoring_revision = str(scoring_revision)
        self.default_label_lag_days = int(default_label_lag_days)
        self.pool_cases = list(pool_cases)
        self.pool_by_key = {case_key(case): case for case in self.pool_cases}
        self.pool_cases_by_pg: dict[str, list[dict]] = {}
        for case in self.pool_cases:
            self.pool_cases_by_pg.setdefault(
                case_player_game_key(case), []).append(case)
        self.labels = _canonical_label_events(labels)
        self._label_fingerprints = {
            (event["playerGameKey"], event["revision"]):
                _label_fingerprint(event) for event in self.labels}
        self.component_forecasts = component_forecasts
        self._crps_cache: dict[tuple[str, str, int], np.ndarray] = {}
        if component_crps:
            for key, value in component_crps.items():
                if isinstance(key, tuple) and len(key) == 2:
                    case_key_value, revision = key
                else:
                    case_key_value, revision = key, 1
                self._crps_cache[(str(case_key_value), str(revision), -1)] = \
                    np.asarray(value, dtype=np.float64)
        self._history: dict[str, dict] = {}

    # -- label feed --------------------------------------------------------
    def add_label(self, event: Mapping) -> bool:
        """Append one label revision event; exact replay is idempotent."""
        normalized = normalize_label_event(
            event, default_lag_days=self.default_label_lag_days)
        key = (normalized["playerGameKey"], normalized["revision"])
        fingerprint = _label_fingerprint(normalized)
        if key in self._label_fingerprints:
            if self._label_fingerprints[key] != fingerprint:
                raise EnsembleStateConflictError(
                    f"conflicting label content for {key[0]} revision {key[1]}")
            return False
        self._label_fingerprints[key] = fingerprint
        self.labels.append(normalized)
        self.labels.sort(key=lambda item: (item["playerGameKey"],
                                           item["revision"]))
        self._history.clear()
        return True

    def add_labels(self, events) -> int:
        added = 0
        for event in events:
            if self.add_label(event):
                added += 1
        return added

    def known_labels_at(self, cutoff_utc) -> dict[str, dict]:
        return labels_known_at(self.labels, cutoff_utc)

    # -- component CRPS ----------------------------------------------------
    def _crps_for(self, case_key_value: str, revision: int,
                  case: Mapping, event: Mapping) -> np.ndarray:
        cache_key = (case_key_value, str(revision), -1)
        cached = self._crps_cache.get(cache_key)
        if cached is not None:
            return cached
        if self.component_forecasts is None:
            raise EnsembleError(
                "component_forecasts or component_crps must be supplied")
        actual = np.asarray([event["actualFpts"]], dtype=np.float64)
        values = np.empty(len(self.components), dtype=np.float64)
        for index, component in enumerate(self.components):
            payload = (self.component_forecasts.get(component) or {}).get(
                case_key_value)
            if payload is None:
                raise EnsembleError(
                    f"adaptive feed case {case_key_value} missing component "
                    f"{component}")
            normalized = validate_component_payload(
                payload, case_key_value=case_key_value, component=component,
                draw_count=self.draw_count,
                scoring_revision=self.scoring_revision,
                ensemble_kind=SCORE_ONLY)
            draws = normalized["fpts"]
            values[index] = float(empirical_crps(draws, actual[0]))
        self._crps_cache[cache_key] = values
        return values

    # -- adaptive weights --------------------------------------------------
    def weights_at(self, update_cutoff_utc) -> dict:
        """Compute (idempotently) the adaptive weights at one update cutoff."""
        cutoff_text = pc.iso_utc(update_cutoff_utc)
        cached = self._history.get(cutoff_text)
        if cached is not None:
            return cached
        cutoff = pc.parse_utc(cutoff_text)
        known = self.known_labels_at(cutoff_text)
        hyper = self.hyperparameters
        half_life = hyper["recencyHalfLifeDays"]
        feed_cases: list[dict] = []
        feed_events: list[dict] = []
        feed_case_weights: list[float] = []
        feed_recency: list[float] = []
        feed_outcomes: set[str] = set()
        panel = self.component_forecasts
        for case in self.pool_cases:
            key = case_key(case)
            if panel is not None and any(
                    key not in (panel.get(component) or {})
                    for component in self.components):
                continue
            event = known.get(case_player_game_key(case))
            if event is None or event["outcomeState"] != "verified_played":
                continue
            target = date.fromisoformat(case_target_date(case))
            age_days = (cutoff.date() - target).days
            if age_days < 0:
                continue
            feed_cases.append(case)
            feed_events.append(event)
            feed_case_weights.append(case_weight(case))
            feed_recency.append(0.5 ** (age_days / half_life))
            feed_outcomes.add(case_player_game_key(case))
        base_record = {
            "updateCutoffUtc": cutoff_text,
            "hyperparameters": dict(hyper),
            "fixedWeights": dict(self.fixed_weights),
        }
        feed_weight = float(np.dot(feed_case_weights, feed_recency)) \
            if feed_cases else 0.0
        if not feed_cases or feed_weight <= 0:
            record = {
                **base_record,
                "updated": False,
                "reason": "no_labels_known_before_cutoff",
                "feedCaseCount": len(feed_cases),
                "feedOutcomeCount": len(feed_outcomes),
                "feedWeight": feed_weight,
                "componentRecentCrps": None,
                "weights": dict(self.fixed_weights),
                "weightsVector": [float(v) for v in self.fixed_weights_vector],
                "renormalizedForCap": False,
                "logWeightTilt": {},
            }
            self._history[cutoff_text] = record
            return record
        if feed_weight < hyper["minFeedWeight"]:
            record = {
                **base_record,
                "updated": False,
                "reason": "insufficient_feed_weight",
                "feedCaseCount": len(feed_cases),
                "feedOutcomeCount": len(feed_outcomes),
                "feedWeight": feed_weight,
                "componentRecentCrps": None,
                "weights": dict(self.fixed_weights),
                "weightsVector": [float(v) for v in self.fixed_weights_vector],
                "renormalizedForCap": False,
                "logWeightTilt": {},
            }
            self._history[cutoff_text] = record
            return record
        weighted = np.asarray(feed_case_weights, dtype=np.float64) * \
            np.asarray(feed_recency, dtype=np.float64)
        weighted = weighted / weighted.sum()
        recent = np.zeros(len(self.components), dtype=np.float64)
        for index, (case, event) in enumerate(zip(feed_cases, feed_events)):
            values = self._crps_for(
                case_key(case), event["revision"], case, event)
            recent += weighted[index] * values
        fixed = self.fixed_weights_vector
        positive = fixed > 0
        logits = np.full(len(self.components), -np.inf, dtype=np.float64)
        reference = float(recent[positive].min())
        logits[positive] = (np.log(fixed[positive])
                            - hyper["learningRate"]
                            * (recent[positive] - reference))
        shifted = logits - np.max(logits)
        raw = np.exp(shifted)
        raw = raw / raw.sum()
        capped = _project_simplex_cap(raw, hyper["weightCap"])
        record = {
            **base_record,
            "updated": True,
            "reason": "updated_from_known_labels",
            "feedCaseCount": len(feed_cases),
            "feedOutcomeCount": len(feed_outcomes),
            "feedWeight": feed_weight,
            "componentRecentCrps": {
                component: float(recent[index])
                for index, component in enumerate(self.components)},
            "weights": {component: float(capped[index])
                        for index, component in enumerate(self.components)},
            "weightsVector": [float(value) for value in capped],
            "renormalizedForCap": bool(
                np.max(capped) <= hyper["weightCap"] + 1e-12
                and len(feed_cases) > 0),
            "logWeightTilt": {
                component: float(raw[index] - fixed[index])
                for index, component in enumerate(self.components)},
        }
        self._history[cutoff_text] = record
        return record

    def weights_for_week(self, week_key: str) -> dict:
        return self.weights_at(update_cutoff_for_week(week_key))

    def update_history(self) -> list[dict]:
        return [self._history[key] for key in sorted(self._history)]

    # -- serialization / resume -------------------------------------------
    def state_payload(self) -> dict:
        return {
            "stateVersion": ENSEMBLE_VERSION,
            "components": list(self.components),
            "fixedWeights": dict(self.fixed_weights),
            "hyperparameters": dict(self.hyperparameters),
            "labelEvents": [dict(event) for event in self.labels],
            "updateHistory": [
                {field: record.get(field) for field in UPDATE_HISTORY_FIELDS}
                for record in self.update_history()],
            "drawCount": self.draw_count,
            "scoringRevision": self.scoring_revision,
            "defaultLabelLagDays": self.default_label_lag_days,
        }

    @classmethod
    def resume(cls, payload: Mapping, *, pool_cases=(), labels=(),
               component_forecasts=None, component_crps=None,
               draw_count=None, scoring_revision=None) -> "AdaptiveEnsemble":
        """Rebuild state and verify every previously recorded weight vector.

        Raises :class:`EnsembleStateConflictError` if the supplied label feed
        differs from the recorded one or a replayed cutoff does not reproduce
        exactly the recorded weights.
        """
        if not isinstance(payload, Mapping) or \
                payload.get("stateVersion") != ENSEMBLE_VERSION:
            raise EnsembleStateConflictError("unrecognised adaptive state")
        state = cls(
            components=payload["components"],
            fixed_weights=payload["fixedWeights"],
            hyperparameters=payload["hyperparameters"],
            pool_cases=pool_cases, labels=payload.get("labelEvents", ()),
            component_forecasts=component_forecasts,
            component_crps=component_crps,
            draw_count=draw_count or payload.get("drawCount", pc.DRAW_COUNT),
            scoring_revision=scoring_revision or payload.get(
                "scoringRevision", pc.SCORING_REVISION),
            default_label_lag_days=payload.get("defaultLabelLagDays", 2))
        if labels:
            state.add_labels(labels)
        for recorded in payload.get("updateHistory", []):
            recomputed = state.weights_at(recorded["updateCutoffUtc"])
            for field in UPDATE_HISTORY_FIELDS:
                if field not in recorded:
                    continue
                recorded_value = recorded[field]
                recomputed_value = recomputed.get(field)
                if field in ("weights", "componentRecentCrps"):
                    if recorded_value is None and recomputed_value is None:
                        continue
                    if recorded_value is None or recomputed_value is None:
                        raise EnsembleStateConflictError(
                            f"resume mismatch for {field} at "
                            f"{recorded['updateCutoffUtc']}")
                    keys = set(recorded_value) | set(recomputed_value)
                    for key in keys:
                        if abs(float(recorded_value.get(key, 0.0))
                               - float(recomputed_value.get(key, 0.0))) > 1e-12:
                            raise EnsembleStateConflictError(
                                f"resume weight mismatch for {key} at "
                                f"{recorded['updateCutoffUtc']}")
                elif field in ("feedCaseCount", "feedOutcomeCount"):
                    if int(recorded_value) != int(recomputed_value):
                        raise EnsembleStateConflictError(
                            f"resume mismatch for {field} at "
                            f"{recorded['updateCutoffUtc']}")
                elif field == "feedWeight":
                    if abs(float(recorded_value) - float(recomputed_value)) > 1e-9:
                        raise EnsembleStateConflictError(
                            f"resume mismatch for {field} at "
                            f"{recorded['updateCutoffUtc']}")
                elif recorded_value != recomputed_value:
                    raise EnsembleStateConflictError(
                        f"resume mismatch for {field} at "
                        f"{recorded['updateCutoffUtc']}")
        return state


# ---------------------------------------------------------------------------
# Tuning (development only)
# ---------------------------------------------------------------------------


def tune_adaptive_hyperparameters(dev_cases, dev_component_forecasts, labels,
                                  *, fixed_weights, components=TASK2_COMPONENTS,
                                  grid=HYPERPARAMETER_GRID,
                                  tolerance=HYPERPARAMETER_TOLERANCE,
                                  min_feed_weight=DEFAULT_HYPERPARAMETERS[
                                      "minFeedWeight"],
                                  draw_count=pc.DRAW_COUNT,
                                  scoring_revision=pc.SCORING_REVISION,
                                  prior_labels=None,
                                  dev_fit_cutoff_utc=None) -> dict:
    """Tune recency half-life, update strength and weight cap on dev weeks.

    ``dev_cases`` are the development-adapt cases (already-issued forecasts);
    ``fixed_weights`` is the frozen prior fit on the earlier dev-fit weeks and
    must not use dev-adapt outcomes.  The objective is the weighted mean
    expected CRPS of the adaptive mixture over the dev-adapt weeks, using
    ``w.A - 0.5 w.B w``.  The selection rule prefers the strongest update
    among candidates within ``tolerance`` CRPS of the grid minimum.
    """
    components = tuple(components)
    dev_keys = {case_key(case) for case in dev_cases}
    filtered_forecasts = {
        component: {key: payload for key, payload in
                    (dev_component_forecasts.get(component) or {}).items()
                    if key in dev_keys}
        for component in components}
    terms = case_mixture_terms(
        dev_cases, filtered_forecasts, components=components,
        labels=labels, cutoff_utc="9999-12-31T23:59:59Z",
        draw_count=draw_count, scoring_revision=scoring_revision)
    cases = terms["cases"]
    if not cases:
        raise EnsembleError("dev tuning cohort is empty")
    labels_all = list(prior_labels or ()) + list(labels)
    weights = terms["weights"]
    weights = weights / weights.sum()
    component_crps_cache = {
        (terms["caseKeys"][index], 1): terms["componentCrps"][index]
        for index in range(len(cases))}
    pool_forecasts = filtered_forecasts
    weeks = sorted({iso_week(case_target_date(case)) for case in cases})
    week_masks = {week: np.asarray(
        [iso_week(case_target_date(case)) == week for case in cases],
        dtype=bool) for week in weeks}
    week_weight = {week: float(weights[mask].sum())
                   for week, mask in week_masks.items()}
    total_weight = float(sum(week_weight.values()))
    frozen_vector = np.asarray(
        [float(fixed_weights.get(component, 0.0)) for component in components],
        dtype=np.float64) if isinstance(fixed_weights, Mapping) else \
        np.asarray(fixed_weights, dtype=np.float64)
    if abs(float(frozen_vector.sum()) - 1.0) > 1e-9:
        raise EnsembleError("fixed_weights must sum to 1")
    frozen_vector = frozen_vector / frozen_vector.sum()

    def expected_crps_mask(mask, vector):
        return (terms["A"][mask] @ vector
                - 0.5 * np.einsum("nij,i,j->n", terms["B"][mask], vector,
                                  vector))

    frozen_crps = float(
        (weights * expected_crps_mask(np.ones(len(cases), dtype=bool),
                                      frozen_vector)).sum() / total_weight)

    def evaluate_config(hyperparameters):
        state = AdaptiveEnsemble(
            components=components, fixed_weights=frozen_vector,
            hyperparameters=hyperparameters, pool_cases=cases,
            labels=labels_all, component_forecasts=pool_forecasts,
            component_crps=component_crps_cache, draw_count=draw_count,
            scoring_revision=scoring_revision)
        per_week = {}
        total = 0.0
        updated_weeks = 0
        for week in weeks:
            record = state.weights_for_week(week)
            vector = np.asarray(record["weightsVector"], dtype=np.float64)
            mask = week_masks[week]
            values = expected_crps_mask(mask, vector)
            week_crps = float((weights[mask] * values).sum()
                              / week_weight[week])
            total += week_crps * week_weight[week]
            if record["updated"]:
                updated_weeks += 1
            per_week[week] = {
                "expectedCrps": week_crps,
                "weights": record["weights"],
                "updated": bool(record["updated"]),
                "feedCaseCount": record["feedCaseCount"],
            }
        return {
            "hyperparameters": normalize_hyperparameters(hyperparameters),
            "devCrps": total / total_weight,
            "finalWeights": per_week[weeks[-1]]["weights"],
            "updatedWeekCount": updated_weeks,
            "weightsByWeek": per_week,
        }

    candidates = []
    for half_life in grid["recencyHalfLifeDays"]:
        for learning_rate in grid["learningRate"]:
            for weight_cap in grid["weightCap"]:
                candidates.append(evaluate_config({
                    "recencyHalfLifeDays": half_life,
                    "learningRate": learning_rate,
                    "weightCap": weight_cap,
                    "minFeedWeight": float(min_feed_weight),
                }))
    minimum = min(candidate["devCrps"] for candidate in candidates)
    eligible = [candidate for candidate in candidates
                if candidate["devCrps"] <= minimum + float(tolerance) + 1e-12]
    selected = max(eligible, key=lambda candidate: (
        candidate["hyperparameters"]["learningRate"],
        candidate["hyperparameters"]["weightCap"],
        candidate["hyperparameters"]["recencyHalfLifeDays"]))
    return {
        "selectionRule": SELECTION_RULE,
        "selectionTolerance": float(tolerance),
        "grid": {key: list(value) for key, value in grid.items()},
        "gridSize": len(candidates),
        "devWeeks": weeks,
        "devCaseCount": len(cases),
        "devWeightSum": total_weight,
        "devCrpsFrozen": frozen_crps,
        "devCrpsMinimum": minimum,
        "eligibleCandidateCount": len(eligible),
        "selected": dict(selected["hyperparameters"]),
        "devCrpsSelected": selected["devCrps"],
        "selectedFinalWeights": dict(selected["finalWeights"]),
        "selectedWeightsByWeek": selected["weightsByWeek"],
        "candidates": candidates,
    }


# ---------------------------------------------------------------------------
# Ensemble forecasts
# ---------------------------------------------------------------------------


def _normalized_weights(weights, components) -> dict[str, float]:
    if isinstance(weights, Mapping):
        unknown = sorted(set(weights) - set(components))
        if unknown:
            raise EnsembleContractError(
                f"weights contain unknown components: {unknown}")
        vector = np.asarray([float(weights.get(c, 0.0)) for c in components],
                            dtype=np.float64)
    else:
        vector = np.asarray(weights, dtype=np.float64)
        if len(vector) != len(components):
            raise EnsembleContractError("weights length mismatch")
    if (vector < 0).any() or not np.isfinite(vector).all():
        raise EnsembleContractError("weights must be finite and nonnegative")
    total = float(vector.sum())
    if total <= 0:
        raise EnsembleContractError("weights must have positive mass")
    if abs(total - 1.0) > 1e-9:
        raise EnsembleContractError("weights must sum to 1")
    return {component: float(vector[index])
            for index, component in enumerate(components)}


def forecast_ensemble_case(case, component_forecasts, weights, *,
                           components=TASK2_COMPONENTS,
                           ensemble_kind=SCORE_ONLY,
                           draw_count=pc.DRAW_COUNT,
                           scoring_revision=pc.SCORING_REVISION,
                           scoring_weights=None,
                           fallback_component=None,
                           fit_cutoff_utc=None,
                           update_cutoff_utc=None) -> dict:
    """Produce one draw-level component-selected ensemble forecast for a case."""
    if ensemble_kind not in ENSEMBLE_KINDS:
        raise EnsembleContractError(f"unsupported ensemble kind: {ensemble_kind}")
    components = tuple(components)
    key = case_key(case)
    configured = _normalized_weights(weights, components)
    payloads = {}
    missing = []
    incompatible = []
    for component in components:
        raw = (component_forecasts.get(component) or {}).get(key)
        if raw is None:
            missing.append(component)
            continue
        normalized = validate_component_payload(
            raw, case_key_value=key, component=component,
            draw_count=draw_count, scoring_revision=scoring_revision,
            ensemble_kind=ensemble_kind)
        if ensemble_kind == RESCOREABLE and not normalized["hasBoxLines"]:
            incompatible.append(component)
            continue
        payloads[component] = normalized
    positive = [c for c in components if configured[c] > 0.0]
    missing_positive = sorted(c for c in positive if c in missing)
    incompatible_positive = sorted(c for c in positive if c in incompatible)
    available_positive = [c for c in positive
                          if c in payloads]
    fallback = None
    if available_positive:
        sub = {c: configured[c] for c in available_positive}
        sub_total = float(sum(sub.values()))
        effective = {c: sub[c] / sub_total for c in sub}
        fallback_used = bool(missing_positive or incompatible_positive)
        if fallback_used:
            reasons = []
            if missing_positive:
                reasons.append("missing_component_renormalized")
            if incompatible_positive:
                reasons.append("incompatible_component_renormalized")
            fallback = {
                "source": "ensemble_component_availability",
                "reason": "+".join(reasons),
                "version": ENSEMBLE_VERSION,
                "missingComponents": missing_positive,
                "incompatibleComponents": incompatible_positive,
                "configuredWeights": configured,
                "effectiveWeights": effective,
            }
        status = "fallback" if fallback_used else "issued"
    else:
        fallback_name = fallback_component
        if fallback_name is None:
            raise EnsembleContractError(
                "all configured components are unavailable and no "
                "fallback_component was declared")
        if fallback_name not in components:
            raise EnsembleContractError(
                f"fallback component {fallback_name!r} is not in the panel")
        # A fallback component is available only when its payload passed the
        # mode-compatible validation above; an incompatible score-only payload
        # in rescoreable mode is not a usable fallback.
        available_fallback = fallback_name in payloads
        if available_fallback:
            effective = {fallback_name: 1.0}
            fallback = {
                "source": "ensemble_declared_best_component",
                "reason": "all_configured_components_unavailable",
                "version": ENSEMBLE_VERSION,
                "missingComponents": missing_positive,
                "incompatibleComponents": incompatible_positive,
                "configuredWeights": configured,
                "fallbackComponent": fallback_name,
                "effectiveWeights": effective,
            }
            status = "fallback"
        else:
            return {
                "caseKey": key,
                "status": "abstained",
                "reason": "no_component_available",
                "fallback": {
                    "source": "ensemble_component_availability",
                    "reason": "no_component_available",
                    "version": ENSEMBLE_VERSION,
                    "missingComponents": sorted(set(missing_positive) | set(
                        c for c in components
                        if configured[c] > 0 and c in missing)),
                    "incompatibleComponents": incompatible_positive,
                    "configuredWeights": configured,
                    "fallbackComponent": fallback_name,
                    "effectiveWeights": {},
                },
                "configuredWeights": configured,
                "effectiveWeights": {},
                "missingComponents": missing_positive,
                "incompatibleComponents": incompatible_positive,
                "fpts": None,
                "minutes": None,
                "boxLines": None,
                "componentAssignments": None,
                "sampledComponentCounts": {},
                "drawIds": None,
                "ensembleKind": ensemble_kind,
                "components": list(components),
                "scoringRevision": str(scoring_revision),
                "fitCutoffUtc": fit_cutoff_utc,
                "updateCutoffUtc": update_cutoff_utc,
            }
    positive_effective = [c for c in components if effective.get(c, 0.0) > 0]
    positive_vector = np.asarray([effective[c] for c in positive_effective],
                                 dtype=np.float64)
    counts_all = allocation_counts(positive_vector, draw_count)
    # Components whose largest-remainder allocation is zero sample no draw;
    # the assignment indexes only the sampled components.
    sampled_components = [c for c, count in zip(positive_effective, counts_all)
                          if int(count) > 0]
    sampled_counts = {c: int(count) for c, count in
                      zip(positive_effective, counts_all) if int(count) > 0}
    sampled_vector = np.asarray(
        [sampled_counts[c] for c in sampled_components], dtype=np.float64) / \
        float(draw_count)
    effective_components = sampled_components
    assignment, selection = deterministic_component_assignment(
        sampled_vector, seed=case_seed(case), case_key_value=key,
        draw_count=draw_count, components=effective_components)
    component_index = {c: index for index, c in enumerate(effective_components)}
    draw_ids = _aligned_draw_ids(draw_count)
    fpts_out = np.empty(int(draw_count), dtype=np.float64)
    minutes_out = np.empty(int(draw_count), dtype=np.float64)
    box_fields_out = None
    if ensemble_kind == RESCOREABLE:
        from . import model as model_module
        box_fields_out = {field: np.empty(int(draw_count), dtype=np.int64)
                          for field in model_module.COUNTS}
    for component in effective_components:
        mask = assignment == component_index[component]
        if not mask.any():
            continue
        payload = payloads[component]
        minutes_out[mask] = payload["minutes"][mask]
        if ensemble_kind == RESCOREABLE:
            for field in box_fields_out:
                box_fields_out[field][mask] = payload["boxLines"][field][mask]
        else:
            fpts_out[mask] = payload["fpts"][mask]
    if ensemble_kind == RESCOREABLE:
        from . import scoring_line as scoring_line
        active_weights = dict(scoring_weights or pc.PRIMARY_WEIGHTS)
        score_version = scoring_line.model_module.scoring_version(active_weights) \
            if hasattr(scoring_line, "model_module") else None
        if score_version is not None and score_version != str(scoring_revision):
            raise EnsembleContractError(
                "scoring_weights do not match the declared scoringRevision")
        rescored = scoring_line.score_box_arrays(
            box_fields_out, active_weights, minutes=minutes_out,
            context="adaptive ensemble rescoreable box draws")
        fpts_out = np.asarray(rescored, dtype=np.float64)
        if fpts_out.ndim != 1 or len(fpts_out) != int(draw_count) or \
                not np.isfinite(fpts_out).all():
            raise EnsembleContractError(
                "rescoreable ensemble produced invalid fpts draws")
    observed_counts = {c: int((assignment == component_index[c]).sum())
                       for c in effective_components}
    if observed_counts != sampled_counts:
        raise EnsembleError("component allocation mismatch")
    return {
        "caseKey": key,
        "status": status,
        "reason": fallback["reason"] if fallback else "all_configured_components_available",
        "fallback": fallback,
        "configuredWeights": configured,
        "effectiveWeights": {c: float(effective[c]) for c in effective_components},
        "missingComponents": missing_positive,
        "incompatibleComponents": incompatible_positive,
        "fpts": fpts_out,
        "minutes": minutes_out,
        "boxLines": box_fields_out,
        "componentAssignments": assignment.astype(np.int16),
        "sampledComponentCounts": sampled_counts,
        "allocation": selection["allocationCounts"],
        "drawIds": draw_ids,
        "ensembleKind": ensemble_kind,
        "components": list(components),
        "scoringRevision": str(scoring_revision),
        "fitCutoffUtc": fit_cutoff_utc,
        "updateCutoffUtc": update_cutoff_utc,
    }


def forecast_panel(cases, component_forecasts, weights_by_case, *,
                   arm, components=TASK2_COMPONENTS,
                   ensemble_kind=SCORE_ONLY, draw_count=pc.DRAW_COUNT,
                   scoring_revision=pc.SCORING_REVISION,
                   scoring_weights=None, fallback_component=None,
                   fit_cutoff_utc=None,
                   update_cutoff_by_case=None) -> dict:
    """Forecast a whole panel; ``weights_by_case`` maps caseKey -> weights.

    ``weights_by_case`` may be a single weight mapping applied to every case.
    Returns ``{caseKey: result}`` with the arm name attached.
    """
    common = isinstance(weights_by_case, Mapping) and \
        all(isinstance(value, (int, float)) for value in weights_by_case.values())
    results = {}
    for case in cases:
        key = case_key(case)
        weights = weights_by_case if common else weights_by_case[key]
        update_cutoff = None
        if update_cutoff_by_case is not None:
            update_cutoff = update_cutoff_by_case.get(key)
        result = forecast_ensemble_case(
            case, component_forecasts, weights, components=components,
            ensemble_kind=ensemble_kind, draw_count=draw_count,
            scoring_revision=scoring_revision,
            scoring_weights=scoring_weights,
            fallback_component=fallback_component,
            fit_cutoff_utc=fit_cutoff_utc,
            update_cutoff_utc=update_cutoff)
        result["arm"] = arm
        results[key] = result
    return results


def forecast_adaptive_panel(adaptive: AdaptiveEnsemble, cases,
                            component_forecasts, *, arm="adaptive_mixture",
                            ensemble_kind=SCORE_ONLY,
                            scoring_weights=None,
                            fallback_component=None,
                            fit_cutoff_utc=None) -> tuple[dict, dict]:
    """Forecast every case with the adaptive weights of its ISO week.

    Returns ``(results, weightsByWeek)`` where the weight schedule records one
    entry per ISO week present in ``cases`` (each computed at the Monday
    12:00Z update cutoff of that week).
    """
    weights_by_case = {}
    update_cutoff_by_case = {}
    schedule = {}
    for case in cases:
        key = case_key(case)
        week = iso_week(case_target_date(case))
        record = adaptive.weights_for_week(week)
        weights_by_case[key] = record["weights"]
        update_cutoff_by_case[key] = record["updateCutoffUtc"]
        schedule[week] = record
    results = forecast_panel(
        cases, component_forecasts, weights_by_case, arm=arm,
        components=adaptive.components, ensemble_kind=ensemble_kind,
        draw_count=adaptive.draw_count,
        scoring_revision=adaptive.scoring_revision,
        scoring_weights=scoring_weights,
        fallback_component=fallback_component,
        fit_cutoff_utc=fit_cutoff_utc,
        update_cutoff_by_case=update_cutoff_by_case)
    return results, schedule


def component_arm_panel(cases, component_forecasts, component, *,
                        draw_count=pc.DRAW_COUNT) -> dict:
    """Normalized direct component arm (no ensemble weighting)."""
    mapping = {}
    for case in cases:
        key = case_key(case)
        payload = (component_forecasts.get(component) or {}).get(key)
        if payload is None:
            mapping[key] = {
                "status": "missing",
                "reason": f"component_{component}_unavailable",
                "diagnostic": True,
                "provenanceKind": "retrospective_diagnostic",
                "fpts": None,
                "minutes": None,
            }
            continue
        raw_fpts = np.asarray(payload["fpts"], dtype=np.float64)
        raw_minutes = np.asarray(payload["minutes"], dtype=np.float64)
        if raw_fpts.ndim != 1 or raw_minutes.ndim != 1 or \
                len(raw_fpts) != int(draw_count) or \
                len(raw_minutes) != int(draw_count):
            raise EnsembleContractError(
                f"component {component} case {key}: misaligned component "
                "draws")
        if not (np.isfinite(raw_fpts).all() and np.isfinite(raw_minutes).all()):
            raise EnsembleContractError(
                f"component {component} case {key}: non-finite component draws")
        mapping[key] = {
            "status": "issued",
            "reason": None,
            "diagnostic": True,
            "provenanceKind": "retrospective_diagnostic",
            "fpts": raw_fpts,
            "minutes": raw_minutes,
        }
    return mapping


def result_to_evaluation_mapping(result: Mapping) -> dict:
    """Convert one ensemble result to a normalized forecast mapping."""
    if result["status"] == "abstained":
        return {
            "status": "abstained",
            "reason": result.get("reason") or "no_component_available",
            "diagnostic": True,
            "provenanceKind": "retrospective_diagnostic",
            "fpts": None,
            "minutes": None,
            "fallback": result.get("fallback"),
        }
    return {
        "status": "fallback" if result["status"] == "fallback" else "issued",
        "reason": result.get("reason"),
        "diagnostic": True,
        "provenanceKind": "retrospective_diagnostic",
        "fpts": np.asarray(result["fpts"], dtype=np.float64),
        "minutes": np.asarray(result["minutes"], dtype=np.float64),
        "fallback": result.get("fallback"),
    }


def results_to_evaluation_mappings(results: Mapping) -> dict:
    return {key: result_to_evaluation_mapping(result)
            for key, result in results.items()}


def build_forecast_record(manifest, case, result, *, arm, model_version=(
        MODEL_VERSION), source="part-2-task-7-adaptive-ensemble",
        fit_cutoff_utc=None, forecast_revision=1):
    """Build a contract-shaped retrospective diagnostic record for one result."""
    status = result["status"]
    fpts = result["fpts"]
    minutes = result["minutes"]
    if status == "abstained":
        return pc.build_forecast_record(
            manifest=manifest, case=case["canonicalCase"], arm=arm,
            forecastRevision=forecast_revision,
            actualIssueUtc=case_origin_utc(case),
            verifiedTipoffUtc=case.get("scheduledTipoffUtc")
            or f"{case_target_date(case)}T23:00:00Z",
            scheduleRevision="task2-retrospective-schedule",
            fitCutoffUtc=fit_cutoff_utc,
            consumedSourceCutoffUtc=case_origin_utc(case),
            evidenceIds=[f"ensemble:{case_key(case)}"],
            provenance={
                "kind": "retrospective_diagnostic",
                "source": source,
                "modelVersion": model_version,
                "calibration": {"applied": False,
                                "reason": "retrospective diagnostic"},
                "consumedEvidence": {
                    "caseKey": case_key(case),
                    "componentAssignments": None,
                    "weights": result.get("effectiveWeights")},
                "ensemble": {
                    "ensembleVersion": ENSEMBLE_VERSION,
                    "ensembleKind": result.get("ensembleKind"),
                    "status": status,
                    "reason": result.get("reason"),
                    "configuredWeights": result.get("configuredWeights"),
                    "effectiveWeights": result.get("effectiveWeights"),
                    "missingComponents": result.get("missingComponents", []),
                },
            },
            status="abstained", reason=result.get("reason")
            or "no_component_available", diagnostic=True)
    fallback = None
    if status == "fallback":
        fallback_meta = result.get("fallback") or {}
        fallback = {
            "source": str(fallback_meta.get("source")
                          or "ensemble_component_availability"),
            "reason": str(fallback_meta.get("reason")
                          or "missing_component_renormalized"),
            "version": ENSEMBLE_VERSION,
        }
    record = pe.build_retrospective_record(
        manifest, case, arm, fpts, minutes,
        model_version=model_version, source=source,
        fit_cutoff=fit_cutoff_utc, forecast_revision=forecast_revision,
        status="fallback" if status == "fallback" else "issued",
        reason=(result.get("reason") if status == "fallback" else None),
        fallback=fallback,
        evidence_ids=[f"ensemble:{case_key(case)}"],
        extra_provenance={
            "ensembleVersion": ENSEMBLE_VERSION,
            "ensembleKind": result.get("ensembleKind"),
            "configuredWeights": result.get("configuredWeights"),
            "effectiveWeights": result.get("effectiveWeights"),
            "missingComponents": result.get("missingComponents", []),
            "incompatibleComponents": result.get("incompatibleComponents", []),
            "sampledComponentCounts": result.get("sampledComponentCounts"),
            "componentAssignments": (
                [int(v) for v in result["componentAssignments"]]
                if result.get("componentAssignments") is not None else None),
            "updateCutoffUtc": result.get("updateCutoffUtc"),
            "fitCutoffUtc": fit_cutoff_utc,
        })
    return record


# ---------------------------------------------------------------------------
# Full-cohort coverage accounting (no draws required)
# ---------------------------------------------------------------------------


def component_presence_from_cases(cases, components=TASK2_COMPONENTS) -> dict:
    """Derive per-component forecast presence from merged Task 2 case fields."""
    presence = {component: {} for component in components}
    for case in cases:
        key = case_key(case)
        for component in components:
            flag = case.get(f"{component}Present")
            if flag is None:
                flag = case.get(f"{component}Usable")
            if flag is None:
                raise EnsembleContractError(
                    f"case {key}: missing presence field for {component}")
            presence[component][key] = bool(flag)
    return presence


def _arm_availability(weights, presence_for_case, *, fallback_component):
    positive = [c for c, w in weights.items() if w > 0.0]
    available_positive = [c for c in positive if presence_for_case.get(c, False)]
    missing_positive = sorted(c for c in positive
                              if not presence_for_case.get(c, False))
    if available_positive:
        sub = {c: weights[c] for c in available_positive}
        total = sum(sub.values())
        effective = {c: sub[c] / total for c in sub}
        return {
            "status": "fallback" if missing_positive else "issued",
            "reason": ("missing_component_renormalized" if missing_positive
                       else "usable_all_configured_components"),
            "effectiveWeights": effective,
            "missingComponents": missing_positive,
        }
    if fallback_component and presence_for_case.get(fallback_component, False):
        return {
            "status": "fallback",
            "reason": "all_configured_components_unavailable",
            "effectiveWeights": {fallback_component: 1.0},
            "missingComponents": missing_positive,
        }
    return {
        "status": "abstained",
        "reason": "no_component_available",
        "effectiveWeights": {},
        "missingComponents": missing_positive,
    }


def full_cohort_coverage(cases, *, components=TASK2_COMPONENTS,
                         arm_weights: Mapping[str, Mapping[str, float]],
                         fallback_component: str,
                         adaptive_weights_by_week: Mapping[str, Mapping] | None = None,
                         presence=None) -> dict:
    """Coverage over the full eligible cohort using component presence only.

    ``arm_weights`` maps arm -> weights for fixed arms.  When
    ``adaptive_weights_by_week`` is given, an additional ``adaptive_mixture``
    arm uses the week's weight schedule.  Result-bearing retro diagnostics are
    reported as ``available`` (raw status ``issued``/``fallback``) separately
    from the shared evaluator's diagnostic category.
    """
    components = tuple(components)
    if presence is None:
        presence = component_presence_from_cases(cases, components)
    outcome_states = Counter()
    authoritative = 0
    outcome_keys = set()
    arm_counts = {arm: Counter() for arm in
                  list(arm_weights) + (["adaptive_mixture"]
                                       if adaptive_weights_by_week is not None
                                       else [])}
    arm_available_authoritative = Counter()
    component_presence = {component: Counter() for component in components}
    weeks = set()
    for case in cases:
        key = case_key(case)
        outcome = case.get("outcome") or {}
        state = str(outcome.get("outcomeState")
                    or case.get("outcomeState") or "missing")
        outcome_states[state] += 1
        is_authoritative = state == "verified_played"
        if is_authoritative:
            authoritative += 1
            outcome_keys.add(case_player_game_key(case))
        if case.get("targetDate"):
            weeks.add(iso_week(case_target_date(case)))
        flags = {component: bool(presence[component].get(key, False))
                 for component in components}
        for component in components:
            if flags[component]:
                component_presence[component]["present"] += 1
        arms_here = dict(arm_weights)
        if adaptive_weights_by_week is not None:
            week = iso_week(case_target_date(case))
            scheduled = adaptive_weights_by_week.get(week)
            if scheduled is None:
                raise EnsembleContractError(
                    f"adaptive weight schedule missing week {week}")
            arms_here["adaptive_mixture"] = scheduled.get(
                "weights", scheduled)
        for arm, weights in arms_here.items():
            decision = _arm_availability(
                weights, flags, fallback_component=fallback_component)
            arm_counts[arm][decision["status"]] += 1
            if is_authoritative and decision["status"] != "abstained":
                arm_available_authoritative[arm] += 1
    total = len(cases)
    return {
        "cases": total,
        "distinctOutcomes": len({case_player_game_key(case) for case in cases}),
        "isoWeeks": len(weeks),
        "outcomeStates": dict(sorted(outcome_states.items())),
        "authoritativeCases": authoritative,
        "authoritativeOutcomes": len(outcome_keys),
        "componentPresence": {
            component: {
                "presentCases": component_presence[component]["present"],
                "presentRate": (component_presence[component]["present"] / total
                                if total else None),
            } for component in components},
        "arms": {
            arm: {
                "issued": int(arm_counts[arm].get("issued", 0)),
                "fallback": int(arm_counts[arm].get("fallback", 0)),
                "abstained": int(arm_counts[arm].get("abstained", 0)),
                "forecastAvailable": int(
                    arm_counts[arm].get("issued", 0)
                    + arm_counts[arm].get("fallback", 0)),
                "forecastAvailableRate": (
                    (arm_counts[arm].get("issued", 0)
                     + arm_counts[arm].get("fallback", 0)) / total
                    if total else None),
                "fallbackRate": (arm_counts[arm].get("fallback", 0) / total
                                 if total else None),
                "authoritativeAvailable": int(
                    arm_available_authoritative.get(arm, 0)),
                "authoritativeAvailableRate": (
                    arm_available_authoritative.get(arm, 0) / authoritative
                    if authoritative else None),
            } for arm in arm_counts},
    }


# ---------------------------------------------------------------------------
# Ensemble manifest and fit-cutoff binding
# ---------------------------------------------------------------------------


def build_ensemble_manifest(*, fit, tuning, component_artifacts,
                            source_hashes, evaluation, hyperparameters=None,
                            draw_count=pc.DRAW_COUNT,
                            scoring_revision=pc.SCORING_REVISION,
                            protocol_version=1) -> dict:
    """Build and validate the ensemble manifest binding the fit cutoff."""
    components = list(fit["components"])
    hyperparameters = normalize_hyperparameters(
        hyperparameters or DEFAULT_HYPERPARAMETERS)
    fit_cutoff = pc.iso_utc(fit["fitCutoffUtc"])
    evidence_sha = fit_evidence_sha256(fit)
    artifacts = {}
    for component in components:
        info = dict(component_artifacts.get(component) or {})
        artifacts[component] = {
            "version": str(info.get("version") or COMPONENT_VERSION),
            "sha256": str(info.get("sha256")
                          or pc.sha256_canonical({"component": component,
                                                  "version": COMPONENT_VERSION})),
        }
    payload = {
        "manifestVersion": MANIFEST_VERSION,
        "ensembleVersion": ENSEMBLE_VERSION,
        "modelVersion": MODEL_VERSION,
        "protocol": {
            "id": "prospective-challenger-diagnostic",
            "version": int(protocol_version),
            "name": "Part II.7 adaptive ensemble (bounded retrospective diagnostic)",
            "status": "draft",
            "part": "part-2-task-7",
        },
        "scoring": pc.scoring_block(),
        "drawCount": int(draw_count),
        "components": components,
        "componentArtifacts": artifacts,
        "fitCutoffUtc": fit_cutoff,
        "fit": {
            "components": components,
            "fitBlock": fit["fitBlock"],
            "fitCutoffUtc": fit_cutoff,
            "fitCohort": dict(fit["fitCohort"]),
            "weights": {c: float(fit["weights"][c]) for c in components},
            "componentCrps": {c: float(fit["componentCrps"][c])
                              for c in components},
            "bestComponent": fit["bestComponent"],
            "expectedCrps": float(fit["expectedCrps"]),
            "evidenceSha256": evidence_sha,
        },
        "adaptive": {
            "policy": UPDATE_POLICY,
            "hyperparameters": hyperparameters,
            "grid": {key: list(value)
                     for key, value in HYPERPARAMETER_GRID.items()},
            "selectionRule": SELECTION_RULE,
            "selectionTolerance": float(HYPERPARAMETER_TOLERANCE),
            "tuning": {
                "devWeeks": list(tuning.get("devWeeks", [])),
                "devCaseCount": int(tuning.get("devCaseCount", 0)),
                "devCrpsFrozen": float(tuning.get("devCrpsFrozen", float("nan"))),
                "devCrpsSelected": float(tuning.get("devCrpsSelected", float("nan"))),
                "selected": dict(tuning.get("selected", {})),
                "evidenceSha256": pc.sha256_canonical({
                    "selected": tuning.get("selected"),
                    "devCrpsFrozen": tuning.get("devCrpsFrozen"),
                    "devCrpsSelected": tuning.get("devCrpsSelected"),
                    "devWeeks": tuning.get("devWeeks"),
                    "devCaseCount": tuning.get("devCaseCount"),
                }),
            },
            "fallbackPolicy": FALLBACK_POLICY,
            "fallbackComponent": fit["bestComponent"],
            "updateCadence": DIAGNOSTIC_PLAN["updateCadence"],
        },
        "labelPolicy": {
            "diagnosticLabelAvailability": (
                "knownFrom = targetDate + lag days at 00:00Z for Task 2 "
                "retrospective labels; only revisions with knownFrom <= "
                "update cutoff enter weights"),
            "knownFromLagDays": DIAGNOSTIC_PLAN["labelAvailabilityLagDays"],
            "delayedFinals": (
                "excluded from every update cutoff earlier than knownFrom"),
            "correctedFinals": (
                "new revision with later knownFrom; highest revision known "
                "at cutoff is used; earlier revision used before then"),
            "replay": "identical revision replay is idempotent",
        },
        "evaluation": {
            "evidenceBlock": DIAGNOSTIC_PLAN["evaluationBlock"],
            "evidenceRole": DIAGNOSTIC_PLAN["evaluationEvidenceRole"],
            "firstTargetDate": DIAGNOSTIC_PLAN["evaluationFirstTargetDate"],
            "lastTargetDate": DIAGNOSTIC_PLAN["evaluationLastTargetDate"],
            "firstOriginUtc": evaluation.get("firstOriginUtc"),
            "slice": dict(evaluation.get("slice") or {}),
            "fitCutoffStrictlyBeforeFirstOrigin": bool(
                evaluation.get("firstOriginUtc")
                and pc.parse_utc(fit_cutoff)
                < pc.parse_utc(evaluation["firstOriginUtc"])),
            "note": (
                "all Task 2 blocks were already inspected; this is a "
                "retrospective diagnostic and never qualifies an arm for "
                "release"),
        },
        "sourceHashes": dict(source_hashes or {}),
        "fitHashes": {
            **{component: {
                "sha256": artifacts[component]["sha256"],
                "cutoffUtc": fit_cutoff} for component in components},
            "ensemble": {"sha256": evidence_sha, "cutoffUtc": fit_cutoff},
        },
        "cutoffPolicy": {
            "fitCutoff": fit_cutoff,
            "fitCutoffEvidenceSha256": evidence_sha,
            "consumedSourceCutoff": (
                "component forecasts and verified labels known before the "
                "update cutoff; fit labels known before fitCutoffUtc"),
            "lateCorrections": (
                "retain issued forecasts; grade latest verified revision; "
                "revision enters adaptive weights only after its knownFrom"),
        },
    }
    errors = validate_ensemble_manifest(payload)
    if errors:
        raise EnsembleContractError(
            "ensemble manifest validation failed: " + "; ".join(errors))
    return payload


def validate_ensemble_manifest(manifest, *, evaluation_cases=None,
                               allow_diagnostic_future=True) -> list[str]:
    """Validate the ensemble manifest and (optionally) its fit-cutoff binding."""
    errors: list[str] = []
    if not isinstance(manifest, Mapping):
        return ["ensemble manifest must be an object"]
    required = (
        "manifestVersion", "ensembleVersion", "modelVersion", "protocol",
        "scoring", "drawCount", "components", "componentArtifacts",
        "fitCutoffUtc", "fit", "adaptive", "labelPolicy", "evaluation",
        "sourceHashes", "fitHashes", "cutoffPolicy")
    for field in required:
        if field not in manifest:
            errors.append(f"missing required field {field!r}")
    if errors:
        return errors
    if manifest["manifestVersion"] != MANIFEST_VERSION:
        errors.append(f"manifestVersion must be {MANIFEST_VERSION!r}")
    if manifest["ensembleVersion"] != ENSEMBLE_VERSION:
        errors.append(f"ensembleVersion must be {ENSEMBLE_VERSION!r}")
    components = manifest["components"]
    if not isinstance(components, list) or not components or \
            len(set(components)) != len(components):
        errors.append("components must be a non-empty unique list")
        return errors
    fit = manifest["fit"]
    if not isinstance(fit, Mapping):
        errors.append("fit must be an object")
        return errors
    try:
        if sorted(fit.get("weights", {})) != sorted(components):
            errors.append("fit.weights keys must equal components")
        else:
            vector = np.asarray([fit["weights"][c] for c in components],
                                dtype=np.float64)
            if (vector < 0).any() or abs(float(vector.sum()) - 1.0) > 1e-9:
                errors.append("fit.weights must be a simplex vector")
        if fit.get("bestComponent") not in components:
            errors.append("fit.bestComponent must be a component")
        if fit.get("fitBlock") != DIAGNOSTIC_PLAN["fitBlock"]:
            errors.append("fit.fitBlock must be the declared fit block")
        fit_cutoff = pc.iso_utc(fit.get("fitCutoffUtc"))
        if fit_cutoff != pc.iso_utc(manifest["fitCutoffUtc"]):
            errors.append("fitCutoffUtc must equal fit.fitCutoffUtc")
        if pc.iso_utc(manifest["cutoffPolicy"].get("fitCutoff")) != fit_cutoff:
            errors.append("cutoffPolicy.fitCutoff must equal the fit cutoff")
        if manifest["cutoffPolicy"].get("fitCutoffEvidenceSha256") != \
                fit.get("evidenceSha256"):
            errors.append("cutoffPolicy.fitCutoffEvidenceSha256 mismatch")
        if fit.get("evidenceSha256") != fit_evidence_sha256(fit):
            errors.append("fit.evidenceSha256 does not match fit payload")
        cohort = fit.get("fitCohort") or {}
        for field in ("cases", "distinctOutcomes", "weightSum",
                      "caseKeysSha256"):
            if field not in cohort:
                errors.append(f"fit.fitCohort missing {field!r}")
        if cohort.get("cases", 0) <= 0:
            errors.append("fit.fitCohort.cases must be positive")
    except (KeyError, TypeError, ValueError) as error:
        errors.append(f"fit block malformed: {error}")
    try:
        scoring = manifest["scoring"]
        from . import model as model_module
        version = model_module.scoring_version(scoring["weights"])
        if scoring["scoringRevision"] != version:
            errors.append("scoring.scoringRevision does not match weights")
        if version != pc.SCORING_REVISION:
            errors.append("manifest scoring revision must match the frozen "
                          "Task 2 scoring revision")
        if scoring["league"] != pc.PRIMARY_LEAGUE:
            errors.append("manifest scoring league mismatch")
    except (KeyError, TypeError, ValueError) as error:
        errors.append(f"scoring block malformed: {error}")
    try:
        adaptive = manifest["adaptive"]
        normalize_hyperparameters(adaptive["hyperparameters"])
        if adaptive.get("policy") != UPDATE_POLICY:
            errors.append("adaptive.policy mismatch")
        if adaptive.get("fallbackPolicy") != FALLBACK_POLICY:
            errors.append("adaptive.fallbackPolicy mismatch")
        if adaptive.get("fallbackComponent") != fit.get("bestComponent"):
            errors.append("adaptive.fallbackComponent must be the best "
                          "component")
        tolerance = float(adaptive.get("selectionTolerance"))
        if tolerance < 0:
            errors.append("adaptive.selectionTolerance must be nonnegative")
        tuning = adaptive.get("tuning") or {}
        expected_tuning_sha = pc.sha256_canonical({
            "selected": tuning.get("selected"),
            "devCrpsFrozen": tuning.get("devCrpsFrozen"),
            "devCrpsSelected": tuning.get("devCrpsSelected"),
            "devWeeks": tuning.get("devWeeks"),
            "devCaseCount": tuning.get("devCaseCount"),
        })
        if tuning.get("evidenceSha256") != expected_tuning_sha:
            errors.append("adaptive.tuning.evidenceSha256 mismatch")
    except (KeyError, TypeError, ValueError) as error:
        errors.append(f"adaptive block malformed: {error}")
    try:
        artifacts = manifest["componentArtifacts"]
        if sorted(artifacts) != sorted(components):
            errors.append("componentArtifacts keys must equal components")
        for component in components:
            info = artifacts.get(component) or {}
            if not isinstance(info.get("version"), str) or not info["version"]:
                errors.append(f"componentArtifacts[{component}] needs version")
            sha = info.get("sha256")
            if sha is not None and (not isinstance(sha, str) or len(sha) != 64):
                errors.append(f"componentArtifacts[{component}] bad sha256")
    except (KeyError, TypeError, ValueError) as error:
        errors.append(f"componentArtifacts malformed: {error}")
    evaluation = manifest.get("evaluation") or {}
    if not evaluation.get("fitCutoffStrictlyBeforeFirstOrigin"):
        errors.append("evaluation.fitCutoffStrictlyBeforeFirstOrigin must be "
                      "true")
    first_origin = evaluation.get("firstOriginUtc")
    if first_origin is not None:
        try:
            if pc.parse_utc(fit_cutoff) >= pc.parse_utc(first_origin):
                errors.append("fit cutoff does not strictly precede the first "
                              "evaluation origin")
        except (TypeError, ValueError):
            errors.append("evaluation.firstOriginUtc is not UTC")
    if evaluation_cases is not None:
        try:
            origins = [case_origin_utc(case) for case in evaluation_cases]
            too_early = [origin for origin in origins
                         if pc.parse_utc(origin) <= pc.parse_utc(fit_cutoff)]
            if too_early:
                errors.append(
                    "fit cutoff postdates evaluation origin(s): "
                    f"{sorted(set(too_early))[:3]}")
        except (EnsembleContractError, TypeError, ValueError) as error:
            errors.append(f"evaluation cases malformed: {error}")
    if not allow_diagnostic_future and evaluation.get("evidenceRole") != \
            "diagnostic":
        errors.append("retrospective diagnostic must label evidence diagnostic")
    return errors


def check_fit_cutoff_binding(manifest, evaluation_cases) -> dict:
    """Verify every evaluation origin is strictly after the ensemble fit cutoff."""
    errors = validate_ensemble_manifest(
        manifest, evaluation_cases=evaluation_cases)
    if errors:
        raise EnsembleContractError(
            "fit-cutoff binding failed: " + "; ".join(errors))
    origins = sorted({case_origin_utc(case) for case in evaluation_cases})
    fit_cutoff = pc.iso_utc(manifest["fitCutoffUtc"])
    return {
        "fitCutoffUtc": fit_cutoff,
        "firstEvaluationOriginUtc": origins[0] if origins else None,
        "lastEvaluationOriginUtc": origins[-1] if origins else None,
        "fitCutoffStrictlyBeforeAllOrigins": all(
            pc.parse_utc(fit_cutoff) < pc.parse_utc(origin)
            for origin in origins),
        "evaluationCaseCount": len(evaluation_cases),
        "manifestSha256": pc.sha256_canonical(manifest),
    }


def retrospective_manifest_for_arms(arms, *, fit, fit_cutoff_utc=None,
                                    artifact_versions=None,
                                    source_hashes=None) -> dict:
    """Contract-shaped store manifest with the ensemble fit cutoff bound."""
    fit_cutoff = pc.iso_utc(fit_cutoff_utc or fit["fitCutoffUtc"])
    evidence_sha = fit_evidence_sha256(fit)
    artifact_versions = dict(artifact_versions or {})
    manifest = pe.retrospective_manifest(
        list(arms),
        artifact_versions=artifact_versions,
        source_hashes=source_hashes)
    manifest["cutoffPolicy"] = {
        **manifest["cutoffPolicy"],
        "fitCutoff": fit_cutoff,
        "fitCutoffEvidenceSha256": evidence_sha,
        "adaptiveUpdateCutoffs": (
            "weekly Monday 12:00Z; only labels with knownFrom <= cutoff "
            "enter adaptive weights"),
        "fallbackPolicy": FALLBACK_POLICY,
    }
    manifest["fitHashes"] = {
        **{arm: {"sha256": pc.sha256_canonical(
            {"arm": arm, "version": artifact_versions.get(arm, "diagnostic-1"),
             "fitCutoffUtc": fit_cutoff}), "cutoffUtc": fit_cutoff}
           for arm in manifest["candidateArtifacts"]},
        "ensembleFit": {"sha256": evidence_sha, "cutoffUtc": fit_cutoff},
    }
    manifest["labels"] = {
        **dict(manifest.get("labels") or {}),
        "retrospectiveDiagnostic": True,
        "adaptiveFitCutoffBound": True,
    }
    errors = pc.validate_manifest(manifest)
    if errors:
        raise EnsembleContractError(
            "retrospective manifest validation failed: " + "; ".join(errors))
    return manifest


__all__ = [
    "AdaptiveEnsemble", "DIAGNOSTIC_PLAN", "DEFAULT_HYPERPARAMETERS",
    "ENSEMBLE_KINDS", "ENSEMBLE_VERSION", "EnsembleContractError",
    "EnsembleError", "EnsembleStateConflictError", "FALLBACK_POLICY",
    "HYPERPARAMETER_GRID", "HYPERPARAMETER_TOLERANCE", "MANIFEST_VERSION",
    "MODEL_VERSION", "RESCOREABLE", "SCORE_ONLY", "SELECTION_RULE",
    "TASK2_COMPONENTS", "UPDATE_POLICY", "allocation_counts",
    "build_ensemble_manifest", "build_forecast_record", "case_key",
    "case_mixture_terms", "case_player_game_key", "case_target_date",
    "check_fit_cutoff_binding", "component_arm_panel",
    "component_presence_from_cases", "deterministic_component_assignment",
    "empirical_crps", "fit_evidence_payload", "fit_evidence_sha256",
    "fit_fixed_ensemble", "forecast_adaptive_panel", "forecast_ensemble_case",
    "forecast_panel", "full_cohort_coverage", "iso_week", "label_known_from",
    "labels_known_at", "normalize_hyperparameters", "normalize_label_event",
    "results_to_evaluation_mappings", "retrospective_manifest_for_arms",
    "tune_adaptive_hyperparameters",
    "update_cutoff_for_week", "validate_component_panel",
    "validate_component_payload", "validate_ensemble_manifest",
]
