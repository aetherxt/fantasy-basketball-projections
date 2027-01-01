"""Evaluation-only signed median bias and conditional center adjustment (Part II.2).

This module implements Part II Task 2 of the prospective-2027 study:

* paired signed-error scorecards (``actual - forecast P50``) for the retained
  ``hmm_current`` simulator core (``released_simulator_core``), a
  ``season_to_date_median`` point arm with prior-season fallback and a
  ``recent_workload`` retained-draw arm;
* context slicing from origin-known Task 2 case labels;
* repeated-origin weighting (``1/n_leads``), ISO-week paired block bootstrap and
  scorecard aggregation;
* a predeclared, shrinkage-weighted conditional center adjustment (minutes
  center and per-minute opportunity rate at a verified role shift, shooting
  conversion fixed) that is identity when unadjusted and produces coherent
  integer box lines with exact league rescoring;
* deterministic loading/assembly helpers for the retained tracked artifacts.

Everything here is **evaluation only**.  It never changes serving defaults,
dashboards, protocols or the main database.  Evidence produced with this module
is a bounded retrospective diagnostic (``retrospective_diagnostic``,
``activationAllowed = false``): the local raw-data workspace is absent in this
checkout, so base draws are the retained Part II.4 ``hmm_current`` core draws
and the full calibrated serving path (``quarter-role-closing-6``) is not
reconstructible or evaluated.

Conversion-preservation note (review follow-up): the adjustment keeps each
draw's shooting conversion fixed (2P/3P/FT percentages) and apportions makes
over the new attempt counts with a deterministic largest-remainder rule
(:func:`apportion_makes`) so the attempts-weighted cohort conversion cannot
drift through half-up rounding.  During review an earlier per-draw rounding
implementation was found (i) with a two-point conversion diagnostic that summed
makes/attempts instead of differencing ``fgm - fg3m`` / ``fga - fg3a`` and
(ii) with up to ~1.2 percentage points of 2P and ~3.3 points of 3P cohort drift
on real fit cases under tested deltas.  Both were fixed; on a 200-case real fit
sample the apportioned transform's mean absolute cohort drift is 0.0009-0.0034
across the tested deltas, but low-attempt cases can still exceed the
predeclared 0.005 per-case audit tolerance (composition of attempt mix, not
conversion update); the audit is required to flag those and the tolerance was
not loosened.  The real diagnostic did not evaluate the adjustment (attempt
gate failed), so this caveat is recorded for any future use.

The module deliberately does not import or call the concurrently edited
``model/online_role_eval.py`` profile builders or HMM runner.  Scoring uses
``model.scoring_line.score_scoring_line`` / ``model.model.score`` for exact
parity and a reproduced vectorized fast scorer for volume; the primary weights,
thresholds and draw/seed constants are reproduced here from the frozen
prospective-2027 contract.
"""
from __future__ import annotations

import gzip
import hashlib
import json
import math
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

import numpy as np

from . import model as model_module
from . import scoring_line as sl

MODULE_VERSION = "challenger-bias-1"

# ---------------------------------------------------------------------------
# Frozen contract constants (reproduced; see the coordinator brief and manifest)
# ---------------------------------------------------------------------------
PRIMARY_LEAGUE = "1411448359499075584"
PRIMARY_WEIGHTS = {
    "ast": 0.75, "blk": 1.5, "bonus_ast_15p": 3.0, "bonus_pt_40p": 2.5,
    "bonus_pt_50p": 5.0, "bonus_reb_20p": 3.0, "dd": 1.25, "dreb": 0.5,
    "ff": -1.0, "fga": 0.15, "fgmi": -0.2, "oreb": 0.7, "pts": 0.5,
    "reb": 0.0, "stl": 1.5, "td": 2.5, "tf": -0.5, "to": -0.5, "tpm": 0.4,
}
THRESHOLDS = (10.6, 16.5, 19.95, 22.35)
DRAW_COUNT = 320
BOOTSTRAP_REPLICATES = 2000
BOOTSTRAP_SEED = 20261220
OPPORTUNITY_FTA_COEFF = 0.44
MINUTES_BOUNDS = (0.5, 58.0)
OT_MINUTES = 48.0

# Base count ordering in the retained Part II.4 ``base.npz`` artifact.
COUNT_FIELDS = (
    "fgm", "fga", "fg3m", "fg3a", "ftm", "fta", "oreb", "dreb", "ast",
    "stl", "blk", "tov", "pf", "tf", "ff", "pts",
)
OPPORTUNITY_FIELDS = ("fga", "fta", "ast")

ALIASES = {"tpm": "fg3m", "tpa": "fg3a", "to": "tov", "trb": "reb"}
BONUSES = {
    "bonus_pt_40p": ("pts", 40),
    "bonus_pt_50p": ("pts", 50),
    "bonus_ast_15p": ("ast", 15),
    "bonus_reb_20p": ("reb", 20),
}

#: Arms of the paired bias scorecard.
SCORECARD_ARMS = (
    "released_simulator_core",
    "season_to_date_median",
    "recent_workload",
)

#: Predeclared conditional center adjustment constants (see predeclaration).
ADJUSTMENT_SHRINKAGE_K = 50
ADJUSTMENT_MIN_DIRECTION_OUTCOMES = 20
ADJUSTMENT_MINUTES_CAP = 6.0
ADJUSTMENT_RATE_CAP = 0.20
MAGNITUDE_THRESHOLDS = {
    "minutes": 0.25,
    "opportunity_rate": 0.05,
    "fpts": 0.25,
}
RECURRENCE_MIN_OUTCOMES = {"fit": 100, "confirmation_late": 60}
CONVERSION_COHORT_TOLERANCE = 0.005
MEDIAN_DRIFT_TOLERANCE = 0.5
EXPECTED_OUTCOMES_PER_OUTCOME = 3

ADJUSTMENT_CHANNELS = ("minutes", "opportunity_rate", "fpts")
ADJUSTED_DIRECTIONS = ("expansion", "contraction")

#: Slice keys used by the scorecard (order is stable for reports/tests).
SLICE_KEYS = (
    "overall",
    "stable_role",
    "role_change",
    "role_expansion",
    "role_contraction",
    "first_appearances_le10",
    "first_appearances_le5",
    "debut_or_zero_history",
    "injury_return",
    "injury_return_h0",
    "injury_return_later",
    "lead_R1",
    "lead_R3",
    "lead_R7",
    "lead_near",
    "lead_mid",
    "lead_far",
    "role_bin_low",
    "role_bin_mid",
    "role_bin_high",
    "history_bin_thin",
    "history_bin_medium",
    "history_bin_deep",
    "control_hot_shooting",
    "control_overtime",
    "control_one_game_spike",
    "control_teammate_absence_opening",
    "control_debut",
    "control_early_bucket",
)

#: Scorecard slices that are reported as context/control tables in the report.
SLICE_LABELS = {
    "overall": "overall",
    "stable_role": "stable role (stableRole)",
    "role_change": "role change (roleChange)",
    "role_expansion": "role expansion",
    "role_contraction": "role contraction",
    "first_appearances_le10": "first appearances <=10",
    "first_appearances_le5": "first appearances <=5",
    "debut_or_zero_history": "debut / zero history",
    "injury_return": "injury return",
    "injury_return_h0": "injury return h0",
    "injury_return_later": "injury return later horizon",
    "lead_R1": "lead R1",
    "lead_R3": "lead R3",
    "lead_R7": "lead R7",
    "lead_near": "lead near",
    "lead_mid": "lead mid",
    "lead_far": "lead far",
    "role_bin_low": "role uncertainty low",
    "role_bin_mid": "role uncertainty mid",
    "role_bin_high": "role uncertainty high",
    "history_bin_thin": "history thin",
    "history_bin_medium": "history medium",
    "history_bin_deep": "history deep",
    "control_hot_shooting": "control: hot shooting",
    "control_overtime": "control: overtime",
    "control_one_game_spike": "control: one-game spike",
    "control_teammate_absence_opening": "control: teammate absence opening",
    "control_debut": "control: debut",
    "control_early_bucket": "control: early bucket",
}


# ---------------------------------------------------------------------------
# Small IO / hashing helpers
# ---------------------------------------------------------------------------
def sha256_file(path: str | Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def read_json(path: str | Path) -> Any:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def write_json(path: str | Path, payload: Any) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(payload, indent=2, sort_keys=True, default=_json_default) + "\n",
        encoding="utf-8",
    )


def _json_default(value: Any) -> Any:
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating,)):
        return float(value)
    if isinstance(value, np.ndarray):
        return value.tolist()
    raise TypeError(f"not JSON serializable: {type(value).__name__}")


def compact_number(value: Any, digits: int = 6) -> Any:
    """Round floats for compact evidence output; leave other values intact."""
    if isinstance(value, float):
        if math.isnan(value) or math.isinf(value):
            return None
        return round(value, digits)
    if isinstance(value, (np.floating,)):
        return compact_number(float(value), digits)
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, dict):
        return {key: compact_number(item, digits) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [compact_number(item, digits) for item in value]
    return value


def read_jsonl(path: str | Path) -> list[dict]:
    opener = gzip.open if str(path).endswith(".gz") else open
    rows = []
    with opener(path, "rt", encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


# ---------------------------------------------------------------------------
# Scoring and opportunity helpers
# ---------------------------------------------------------------------------
def opportunity_from_counts(counts: Mapping[str, Any]) -> float:
    """Opportunity = fga + 0.44*fta + ast (Task 2 definition)."""
    return (
        float(counts.get("fga", 0) or 0)
        + OPPORTUNITY_FTA_COEFF * float(counts.get("fta", 0) or 0)
        + float(counts.get("ast", 0) or 0)
    )


def opportunity_arrays(counts: np.ndarray) -> np.ndarray:
    """Vectorized opportunity for ``counts`` in :data:`COUNT_FIELDS` order."""
    arr = np.asarray(counts, dtype=np.float64)
    idx = {name: i for i, name in enumerate(COUNT_FIELDS)}
    return (
        arr[..., idx["fga"]]
        + OPPORTUNITY_FTA_COEFF * arr[..., idx["fta"]]
        + arr[..., idx["ast"]]
    )


def _integer_cents(weights: Mapping[str, float]):
    terms = []
    for key, value in dict(weights).items():
        if key not in model_module.SUPPORTED:
            continue
        if value is None or float(value) == 0.0:
            continue
        scaled = float(value) * 100.0
        if abs(scaled - round(scaled)) > 1e-9:
            return None
        terms.append((key, int(round(scaled))))
    return terms


def fast_score_counts(counts: np.ndarray,
                      weights: Mapping[str, float] = PRIMARY_WEIGHTS) -> np.ndarray:
    """Vectorized league scoring for count arrays in :data:`COUNT_FIELDS` order.

    Matches :func:`model.scoring_line.score_scoring_line` /
    :func:`model.model.score` under integer-cent weights (primary league uses
    integer cents); a float fallback keeps the helper generic.
    """
    arr = np.asarray(counts, dtype=np.float64)
    if arr.ndim == 1:
        arr = arr[None, :]
    if arr.shape[-1] != len(COUNT_FIELDS):
        raise ValueError(
            f"counts last dimension must be {len(COUNT_FIELDS)}, got {arr.shape[-1]}")
    idx = {name: i for i, name in enumerate(COUNT_FIELDS)}
    cents = _integer_cents(weights)
    use_cents = cents is not None
    terms = cents if use_cents else [
        (key, float(value)) for key, value in dict(weights).items()
        if key in model_module.SUPPORTED and value
    ]
    total = np.zeros(arr.shape[:-1], dtype=np.int64 if use_cents else np.float64)
    for key, weight in terms:
        base_key = ALIASES.get(key, key)
        if base_key in ("dd", "td"):
            pts = arr[..., idx["pts"]]
            ast = arr[..., idx["ast"]]
            stl = arr[..., idx["stl"]]
            blk = arr[..., idx["blk"]]
            reb = arr[..., idx["oreb"]] + arr[..., idx["dreb"]]
            categories = (
                (pts >= 10).astype(np.int64) + (ast >= 10).astype(np.int64)
                + (stl >= 10).astype(np.int64) + (blk >= 10).astype(np.int64)
                + (reb >= 10).astype(np.int64)
            )
            values = (categories >= (2 if base_key == "dd" else 3)).astype(np.int64)
        elif key in BONUSES:
            stat, threshold = BONUSES[key]
            if stat == "reb":
                values = (arr[..., idx["oreb"]] + arr[..., idx["dreb"]] >= threshold)
            else:
                values = (arr[..., idx[stat]] >= threshold)
            values = values.astype(np.int64)
        elif base_key == "reb":
            values = arr[..., idx["oreb"]] + arr[..., idx["dreb"]]
        elif base_key == "fgmi":
            values = arr[..., idx["fga"]] - arr[..., idx["fgm"]]
        elif base_key == "ftmi":
            values = arr[..., idx["fta"]] - arr[..., idx["ftm"]]
        else:
            values = arr[..., idx[base_key]]
        total = total + weight * values
    if use_cents:
        return total.astype(np.float64) / 100.0
    return np.asarray(total, dtype=np.float64)


def fast_score_lines(lines: Sequence[Mapping[str, Any]],
                     weights: Mapping[str, float] = PRIMARY_WEIGHTS) -> np.ndarray:
    """Vectorized equivalent of :func:`model.model.score` for line mappings."""
    n = len(lines)
    if n == 0:
        return np.asarray([], dtype=np.float64)
    counts = np.zeros((n, len(COUNT_FIELDS)), dtype=np.float64)
    for i, line in enumerate(lines):
        for j, field in enumerate(COUNT_FIELDS):
            counts[i, j] = float(line.get(field, 0) or 0)
    return fast_score_counts(counts, weights)


def arrays_to_lines(counts: np.ndarray, minutes: np.ndarray) -> list[dict]:
    """Convert count arrays and minutes to coherent score-line dictionaries."""
    counts = np.asarray(counts, dtype=np.int64)
    minutes = np.asarray(minutes, dtype=np.float64)
    lines = []
    for i in range(counts.shape[0]):
        line = {field: int(counts[i, j]) for j, field in enumerate(COUNT_FIELDS)}
        line["min"] = round(float(minutes[i]), 3)
        lines.append(line)
    return lines


def rescore_lines_exact(lines: Sequence[Mapping[str, Any]],
                        minutes: Sequence[float] | None = None,
                        weights: Mapping[str, float] = PRIMARY_WEIGHTS) -> list[float]:
    """Score every line with the released exact scorer (Decimal half-up)."""
    out = []
    for index, line in enumerate(lines):
        counts = {key: value for key, value in line.items() if key != "min"}
        minute_value = (float(minutes[index]) if minutes is not None
                        else float(line.get("min", 0.0)))
        out.append(sl.score_scoring_line(
            counts, dict(weights), minutes=minute_value,
            context=f"bias line {index}"))
    return out


# ---------------------------------------------------------------------------
# Metrics
# ---------------------------------------------------------------------------
def weighted_mean(values: Sequence[float] | np.ndarray,
                  weights: Sequence[float] | np.ndarray) -> float:
    values = np.asarray(values, dtype=np.float64)
    weights = np.asarray(weights, dtype=np.float64)
    if values.size == 0:
        return float("nan")
    total = float(weights.sum())
    if total <= 0:
        return float("nan")
    return float((values * weights).sum() / total)


def weighted_median(values: Sequence[float] | np.ndarray,
                    weights: Sequence[float] | np.ndarray) -> float:
    """Weighted median: value at the first cumulative weight >= 50% of total."""
    values = np.asarray(values, dtype=np.float64)
    weights = np.asarray(weights, dtype=np.float64)
    if values.size == 0:
        return float("nan")
    order = np.argsort(values, kind="stable")
    sorted_values = values[order]
    sorted_weights = weights[order]
    total = float(sorted_weights.sum())
    if total <= 0:
        return float("nan")
    cumulative = np.cumsum(sorted_weights)
    index = int(np.searchsorted(cumulative, 0.5 * total, side="left"))
    index = min(index, len(sorted_values) - 1)
    return float(sorted_values[index])


def bias_metrics(actual: Sequence[float], p50: Sequence[float],
                 mean: Sequence[float], weights: Sequence[float],
                 outcomes: Sequence[str] | None = None) -> dict:
    """Signed-error metrics for one arm/slice (weighted by 1/n_leads)."""
    actual = np.asarray(actual, dtype=np.float64)
    p50 = np.asarray(p50, dtype=np.float64)
    mean = np.asarray(mean, dtype=np.float64)
    weights = np.asarray(weights, dtype=np.float64)
    signed_median = actual - p50
    signed_mean = actual - mean
    finite = np.isfinite(signed_median) & np.isfinite(weights)
    count = int(finite.sum())
    if count == 0:
        return {
            "cases": 0, "distinctOutcomes": 0, "weightSum": 0.0,
            "signedMedianError": None, "medianSignedError": None,
            "meanSignedError": None, "medianMae": None,
            "fractionAboveP50": None,
        }
    w = weights[finite]
    outcome_count = len({outcomes[i] for i in range(len(outcomes)) if finite[i]}) \
        if outcomes is not None else 0
    return {
        "cases": count,
        "distinctOutcomes": int(outcome_count),
        "weightSum": float(w.sum()),
        "signedMedianError": weighted_mean(signed_median[finite], w),
        "medianSignedError": weighted_median(signed_median[finite], w),
        "meanSignedError": weighted_mean(signed_mean[finite], w),
        "medianMae": weighted_mean(np.abs(signed_median[finite]), w),
        "fractionAboveP50": weighted_mean(
            (actual[finite] > p50[finite]).astype(np.float64), w),
    }


def crps_ensemble_batch(samples: np.ndarray, actual: Sequence[float] | np.ndarray) -> np.ndarray:
    """Vectorized empirical CRPS for ``(n_cases, n_draws)`` samples."""
    samples = np.asarray(samples, dtype=np.float64)
    if samples.ndim != 2:
        raise ValueError("samples must be 2-D (cases, draws)")
    n = samples.shape[1]
    if n == 0:
        raise ValueError("samples must contain at least one draw")
    actual = np.asarray(actual, dtype=np.float64)
    if actual.shape[0] != samples.shape[0]:
        raise ValueError("actual length must match samples")
    ordered = np.sort(samples, axis=1, kind="stable")
    term1 = np.mean(np.abs(ordered - actual[:, None]), axis=1)
    # Empirical CRPS: E|X-y| - 0.5*E|X-X'|.  For sorted x_(0..n-1),
    # 0.5*E|X-X'| = dot(2*i - n + 1, x_(i)) / n^2 (matches
    # challenger_dispersion._crps_row and prospective_eval).
    coeff = 2.0 * np.arange(n, dtype=np.float64) - n + 1.0
    term2 = np.sum(ordered * coeff[None, :], axis=1) / (n * n)
    return term1 - term2


def crps_ensemble(samples: Sequence[float], actual: float) -> float:
    return float(crps_ensemble_batch(
        np.asarray(samples, dtype=np.float64)[None, :], np.asarray([actual]))[0])


def interval_coverage(samples: np.ndarray, actual: Sequence[float] | np.ndarray,
                      level: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Empirical central interval coverage and width per case."""
    samples = np.asarray(samples, dtype=np.float64)
    actual = np.asarray(actual, dtype=np.float64)
    tail = (1.0 - level) / 2.0
    lower = np.quantile(samples, tail, axis=1)
    upper = np.quantile(samples, 1.0 - tail, axis=1)
    covered = ((actual >= lower) & (actual <= upper)).astype(np.float64)
    return covered, upper - lower, lower


def strict_brier_batch(samples: np.ndarray, actual: Sequence[float] | np.ndarray,
                       thresholds: Sequence[float] = THRESHOLDS) -> np.ndarray:
    """Per-case mean strict-threshold Brier (strict ``>`` beats threshold)."""
    samples = np.asarray(samples, dtype=np.float64)
    actual = np.asarray(actual, dtype=np.float64)
    out = np.zeros(samples.shape[0], dtype=np.float64)
    for threshold in thresholds:
        probability = np.mean(samples > float(threshold), axis=1)
        event = (actual > float(threshold)).astype(np.float64)
        out += (probability - event) ** 2
    return out / max(1, len(thresholds))


def distribution_metrics_batch(scores: np.ndarray, minutes: np.ndarray,
                               actual_fpts: Sequence[float] | np.ndarray,
                               actual_minutes: Sequence[float] | np.ndarray,
                               thresholds: Sequence[float] = THRESHOLDS) -> dict:
    """Per-case distribution metrics for aligned draw matrices."""
    scores = np.asarray(scores, dtype=np.float64)
    minutes = np.asarray(minutes, dtype=np.float64)
    actual_fpts = np.asarray(actual_fpts, dtype=np.float64)
    actual_minutes = np.asarray(actual_minutes, dtype=np.float64)
    f50, fw50, _ = interval_coverage(scores, actual_fpts, 0.50)
    f80, fw80, _ = interval_coverage(scores, actual_fpts, 0.80)
    m50, mw50, _ = interval_coverage(minutes, actual_minutes, 0.50)
    m80, mw80, _ = interval_coverage(minutes, actual_minutes, 0.80)
    return {
        "fptsCrps": crps_ensemble_batch(scores, actual_fpts),
        "minutesCrps": crps_ensemble_batch(minutes, actual_minutes),
        "fptsCoverage50": f50, "fptsCoverage80": f80,
        "fptsWidth50": fw50, "fptsWidth80": fw80,
        "minutesCoverage50": m50, "minutesCoverage80": m80,
        "minutesWidth50": mw50, "minutesWidth80": mw80,
        "meanBrier": strict_brier_batch(scores, actual_fpts, thresholds),
    }


def aggregate_distribution_metrics(case_metrics: Mapping[str, np.ndarray],
                                   weights: Sequence[float] | np.ndarray) -> dict:
    """Weighted means of per-case distribution metrics."""
    weights = np.asarray(weights, dtype=np.float64)
    return {
        key: weighted_mean(np.asarray(value, dtype=np.float64), weights)
        for key, value in case_metrics.items()
    }


def case_distribution_metrics(scores: Sequence[float], minutes: Sequence[float],
                              actual_fpts: float, actual_minutes: float,
                              thresholds: Sequence[float] = THRESHOLDS) -> dict:
    """Distribution metrics for one case's aligned draws."""
    batch = distribution_metrics_batch(
        np.asarray(scores, dtype=np.float64)[None, :],
        np.asarray(minutes, dtype=np.float64)[None, :],
        np.asarray([actual_fpts], dtype=np.float64),
        np.asarray([actual_minutes], dtype=np.float64),
        thresholds,
    )
    return {key: float(value[0]) for key, value in batch.items()}


# ---------------------------------------------------------------------------
# Context and slice definitions (origin-known Task 2 case labels)
# ---------------------------------------------------------------------------
def iso_week(target_date: str) -> str:
    """ISO week label ``YYYY-Www`` for an ISO date string."""
    from datetime import date

    parsed = date.fromisoformat(str(target_date)[:10])
    year, week, _ = parsed.isocalendar()
    return f"{year}-W{week:02d}"


def context_from_task2_case(task2_case: Mapping[str, Any],
                            task4_case: Mapping[str, Any] | None = None) -> dict:
    """Origin-known context labels from the Task 2 case record (+ Task 4 strata)."""
    strata = (task4_case or {}).get("strata") or {}
    cohorts = (task4_case or {}).get("cohorts") or {}
    lead_offset = task2_case.get("leadOffsetDays")
    try:
        lead_offset = int(lead_offset) if lead_offset is not None else None
    except (TypeError, ValueError):
        lead_offset = None
    appearances = task2_case.get("priorVerifiedAppearances")
    try:
        appearances = int(appearances) if appearances is not None else None
    except (TypeError, ValueError):
        appearances = None
    return {
        "roleChange": bool(task2_case.get("roleChange")),
        "roleDirection": task2_case.get("roleDirection"),
        "roleTriggerTypes": list(task2_case.get("roleTriggerTypes") or []),
        "stableRole": bool(task2_case.get("stableRole")),
        "earlyBucket": bool(task2_case.get("earlyBucket")),
        "debut": bool(task2_case.get("debut")),
        "injuryReturn": bool(task2_case.get("injuryReturn")),
        "returnHorizon": task2_case.get("returnHorizon"),
        "priorVerifiedAppearances": appearances,
        "teammateAbsenceOpening": bool(task2_case.get("teammateAbsenceOpening")),
        "hotShootingTrigger": bool(task2_case.get("hotShootingTrigger")),
        "overtimeTrigger": bool(task2_case.get("overtimeTrigger")),
        "oneGameSpike": bool(task2_case.get("oneGameSpike")),
        "sustainedOpeningStart": bool(task2_case.get("sustainedOpeningStart")),
        "trueRookie": bool(task2_case.get("trueRookie")),
        "leadOffsetDays": lead_offset,
        "slotName": task2_case.get("slotName"),
        "leadBin": strata.get("leadBin"),
        "roleBin": strata.get("roleBin"),
        "historyBin": strata.get("historyBin"),
        "roleUncertainty": strata.get("roleUncertainty"),
        "historyDepth": strata.get("historyDepth"),
        "task4Cohorts": {key: bool(value) for key, value in cohorts.items()},
    }


def slice_memberships(context: Mapping[str, Any]) -> dict:
    """Boolean map of predeclared slices for one case context."""
    direction = context.get("roleDirection")
    appearances = context.get("priorVerifiedAppearances")
    debut = bool(context.get("debut"))
    zero_history = debut or appearances == 0
    # Task 2 manifest stores returnHorizon as string integers '0'..'5';
    # normalize h0 for 0/'0'/'h0' and treat the rest as later horizons.
    raw_horizon = context.get("returnHorizon")
    horizon = str(raw_horizon) if raw_horizon is not None else None
    is_h0 = horizon in ("0", "h0")
    injury = bool(context.get("injuryReturn"))
    lead = context.get("leadOffsetDays")
    slot = context.get("slotName")
    role_bin = context.get("roleBin")
    history_bin = context.get("historyBin")
    memberships = {
        "overall": True,
        "stable_role": bool(context.get("stableRole")),
        "role_change": bool(context.get("roleChange")),
        "role_expansion": direction == "expansion",
        "role_contraction": direction == "contraction",
        "first_appearances_le10": appearances is not None and appearances <= 10,
        "first_appearances_le5": appearances is not None and appearances <= 5,
        "debut_or_zero_history": bool(zero_history),
        "injury_return": injury,
        "injury_return_h0": bool(injury and is_h0),
        "injury_return_later": bool(injury and horizon is not None and not is_h0),
        "lead_R1": bool(lead == 1 or slot == "R1"),
        "lead_R3": bool(lead == 3 or slot == "R3"),
        "lead_R7": bool(lead == 7 or slot == "R7"),
        "lead_near": context.get("leadBin") == "near",
        "lead_mid": context.get("leadBin") == "mid",
        "lead_far": context.get("leadBin") == "far",
        "role_bin_low": role_bin == "low",
        "role_bin_mid": role_bin == "mid",
        "role_bin_high": role_bin == "high",
        "history_bin_thin": history_bin == "thin",
        "history_bin_medium": history_bin == "medium",
        "history_bin_deep": history_bin == "deep",
        "control_hot_shooting": bool(context.get("hotShootingTrigger")),
        "control_overtime": bool(context.get("overtimeTrigger")),
        "control_one_game_spike": bool(context.get("oneGameSpike")),
        "control_teammate_absence_opening": bool(context.get("teammateAbsenceOpening")),
        "control_debut": bool(context.get("debut")),
        "control_early_bucket": bool(context.get("earlyBucket")),
    }
    return memberships


# ---------------------------------------------------------------------------
# Season-to-date median arm with prior-season fallback
# ---------------------------------------------------------------------------
def build_history_index(outcomes: Iterable[Mapping[str, Any]],
                        weights: Mapping[str, float] = PRIMARY_WEIGHTS) -> dict:
    """Index verified-played outcomes for pre-origin player histories.

    Only Task 2 outcomes with ``playedVerified == True`` and
    ``positiveMinutes == True`` and a positive finite ``minutes`` enter the
    index; DNP/unverified/provisional rows are never zero-filled.  Each row
    stores the outcome's FPTS under ``weights`` and its minutes.
    """
    by_player: dict[str, list[dict]] = defaultdict(list)
    stats = Counter()
    for outcome in outcomes:
        stats["rows"] += 1
        played = (outcome.get("playedVerified") is True
                  and outcome.get("positiveMinutes") is True
                  and outcome.get("resultState") == "verified_played")
        minutes = outcome.get("minutes")
        box = outcome.get("boxScore")
        if not played or box is None or minutes is None:
            stats["excluded"] += 1
            if outcome.get("resultState") == "verified_dnp":
                stats["excludedDnp"] += 1
            continue
        minutes_value = float(minutes)
        if not (math.isfinite(minutes_value) and minutes_value > 0):
            stats["excludedNonPositiveMinutes"] += 1
            continue
        fpts = float(fast_score_lines([box], weights)[0])
        row = {
            "targetDate": str(outcome.get("targetDate"))[:10],
            "season": str(outcome.get("season")),
            "fpts": fpts,
            "minutes": minutes_value,
            "opportunity": opportunity_from_counts(box),
        }
        by_player[str(outcome.get("playerId"))].append(row)
        stats["playedRows"] += 1
    for rows in by_player.values():
        rows.sort(key=lambda row: row["targetDate"])
    return {"players": dict(by_player), "stats": dict(stats)}


def _history_window(rows: Sequence[Mapping[str, Any]], season: str,
                    origin_date: str) -> list[Mapping[str, Any]]:
    """Rows of ``season`` strictly before the origin day."""
    return [row for row in rows
            if row["season"] == season and row["targetDate"] < origin_date]


def season_to_date_median_for_case(index: Mapping[str, Any], *, player_id: str,
                                   season: str, origin_date: str,
                                   allow_prior_fallback: bool = True) -> dict:
    """Pre-origin season-to-date played median with prior-season fallback.

    Current season: verified played games with ``targetDate < origin_date``.
    Fallback: prior-season (``season - 1``) verified played games with
    ``targetDate < origin_date``; flagged ``fallback = True``.  If neither has a
    played game, status is ``unavailable`` and no forecast is issued.
    """
    rows = index["players"].get(str(player_id), [])
    current = _history_window(rows, str(season), str(origin_date))
    if current:
        return _median_prediction(current, status="available", fallback=False,
                                  season_used=str(season))
    if allow_prior_fallback:
        try:
            prior_season = str(int(str(season)) - 1)
        except (TypeError, ValueError):
            prior_season = None
        if prior_season is not None:
            prior = _history_window(rows, prior_season, str(origin_date))
            if prior:
                result = _median_prediction(prior, status="fallback", fallback=True,
                                            season_used=prior_season)
                result["currentSeasonGames"] = 0
                return result
    return {
        "available": False,
        "status": "unavailable",
        "fallback": False,
        "seasonUsed": None,
        "currentSeasonGames": len(current),
        "sampleSize": 0,
        "fptsP50": None, "fptsMean": None,
        "minutesP50": None, "minutesMean": None,
        "fptsMedian": None, "minutesMedian": None,
    }


def _median_prediction(rows: Sequence[Mapping[str, Any]], *, status: str,
                       fallback: bool, season_used: str) -> dict:
    fpts = np.asarray([row["fpts"] for row in rows], dtype=np.float64)
    minutes = np.asarray([row["minutes"] for row in rows], dtype=np.float64)
    return {
        "available": True,
        "status": status,
        "fallback": bool(fallback),
        "seasonUsed": season_used,
        "currentSeasonGames": len(rows),
        "sampleSize": len(rows),
        "fptsP50": float(np.median(fpts)),
        "fptsMean": float(np.mean(fpts)),
        "minutesP50": float(np.median(minutes)),
        "minutesMean": float(np.mean(minutes)),
        "fptsMedian": float(np.median(fpts)),
        "minutesMedian": float(np.median(minutes)),
    }


def season_to_date_median_predictions(cases: Sequence[Mapping[str, Any]],
                                      outcomes: Iterable[Mapping[str, Any]],
                                      *, weights: Mapping[str, float] = PRIMARY_WEIGHTS,
                                      allow_prior_fallback: bool = True) -> dict:
    """Predict every case with the season-to-date median arm.

    ``cases`` carry ``caseKey``, ``playerId``, ``season`` and ``origin``.
    Only outcomes dated strictly before ``origin[:10]`` are used.
    """
    index = build_history_index(outcomes, weights)
    predictions = {}
    for case in cases:
        origin_date = str(case.get("origin"))[:10]
        predictions[case["caseKey"]] = season_to_date_median_for_case(
            index, player_id=str(case.get("playerId")),
            season=str(case.get("season")), origin_date=origin_date,
            allow_prior_fallback=allow_prior_fallback)
    return {"predictions": predictions, "historyStats": index["stats"]}


# ---------------------------------------------------------------------------
# Retained recent_workload arm
# ---------------------------------------------------------------------------
def summarize_retained_arm(draws: Mapping[str, Sequence[float]]) -> dict:
    """P50/mean from a retained 320-draw arm record."""
    fpts = np.asarray(draws.get("fpts", []), dtype=np.float64)
    minutes = np.asarray(draws.get("minutes", []), dtype=np.float64)
    if fpts.size != DRAW_COUNT or minutes.size != DRAW_COUNT:
        raise ValueError(
            f"retained arm must carry {DRAW_COUNT} aligned draws; got "
            f"{fpts.size} fpts / {minutes.size} minutes")
    return {
        "available": True,
        "drawCount": int(fpts.size),
        "fptsP50": float(np.median(fpts)),
        "fptsMean": float(np.mean(fpts)),
        "minutesP50": float(np.median(minutes)),
        "minutesMean": float(np.mean(minutes)),
        "opportunityRateP50": None,  # no box lines in the retained score-only store
    }


def load_recent_workload_store(path: str | Path,
                               arm: str = "recent_workload") -> dict:
    """Load retained frozen Task 2 arm records keyed by ``caseKey``."""
    records = {}
    for row in read_jsonl(path):
        if row.get("arm") != arm or row.get("status") != "issued":
            continue
        case = row.get("case") or {}
        result = row.get("result") or {}
        case_key = case.get("caseKey")
        if not case_key:
            continue
        if case_key in records:
            raise ValueError(f"duplicate arm record for {case_key}")
        fpts = np.asarray(result.get("fpts", []), dtype=np.float64)
        minutes = np.asarray(result.get("minutes", []), dtype=np.float64)
        if fpts.size != DRAW_COUNT or minutes.size != DRAW_COUNT:
            raise ValueError(f"unexpected draw count for {case_key}: "
                             f"{fpts.size}/{minutes.size}")
        provenance = row.get("provenance") or {}
        records[case_key] = {
            "caseKey": case_key,
            "arm": arm,
            "fpts": fpts,
            "minutes": minutes,
            "targetDate": case.get("targetDate"),
            "slotName": case.get("slotName"),
            "version": provenance.get("modelVersion") or provenance.get("workloadUpdate", {}).get("modelVersion"),
            "source": provenance.get("source"),
        }
    return records


def match_recent_workload(cases: Sequence[Mapping[str, Any]],
                          primary_store: Mapping[str, Mapping[str, Any]],
                          secondary_store: Mapping[str, Mapping[str, Any]] | None = None,
                          *, min_overlap_matches: int = 1) -> dict:
    """Match retained ``recent_workload`` records onto case records by caseKey.

    Primary source wins when both stores carry a ``caseKey``; all overlap cases
    are checked for draw parity and reported.  Availability is the union of
    caseKey matches against both stores.
    """
    secondary_store = secondary_store or {}
    predictions = {}
    counts = Counter({
        "matched": 0, "unmatched": 0, "matchedPrimary": 0,
        "matchedBoth": 0, "matchedSecondaryOnly": 0,
    })
    parity = {
        "overlapCases": 0,
        "overlapMatchedInCohort": 0,
        "maxAbsFptsDiff": 0.0,
        "maxAbsMinutesDiff": 0.0,
        "allDrawsIdentical": True,
    }
    for case in cases:
        case_key = case["caseKey"]
        primary = primary_store.get(case_key)
        secondary = secondary_store.get(case_key)
        if primary is not None and secondary is not None:
            parity["overlapCases"] += 1
            fpts_diff = float(np.max(np.abs(primary["fpts"] - secondary["fpts"])))
            minutes_diff = float(np.max(np.abs(primary["minutes"] - secondary["minutes"])))
            parity["maxAbsFptsDiff"] = max(parity["maxAbsFptsDiff"], fpts_diff)
            parity["maxAbsMinutesDiff"] = max(parity["maxAbsMinutesDiff"], minutes_diff)
            if fpts_diff > 0 or minutes_diff > 0:
                parity["allDrawsIdentical"] = False
        chosen = primary if primary is not None else secondary
        if chosen is None:
            counts["unmatched"] += 1
            predictions[case_key] = {"available": False, "status": "unmatched"}
            continue
        if primary is not None:
            counts["matchedPrimary"] += 1
            if secondary is not None:
                counts["matchedBoth"] += 1
                parity["overlapMatchedInCohort"] += 1
        else:
            counts["matchedSecondaryOnly"] += 1
        counts["matched"] += 1
        summary = summarize_retained_arm(chosen)
        summary["source"] = "primary" if primary is not None else "secondary"
        summary["seedVersion"] = chosen.get("version")
        predictions[case_key] = summary
    return {
        "predictions": predictions,
        "counts": dict(counts),
        "parity": parity,
        "primaryCases": len(primary_store),
        "secondaryCases": len(secondary_store),
        "minOverlapMatches": min_overlap_matches,
    }


# ---------------------------------------------------------------------------
# ISO-week paired block bootstrap
# ---------------------------------------------------------------------------
def week_block_bootstrap(diffs: Sequence[float] | np.ndarray,
                         weights: Sequence[float] | np.ndarray,
                         week_keys: Sequence[str], *, replicates: int = BOOTSTRAP_REPLICATES,
                         seed: int = BOOTSTRAP_SEED, alpha: float = 0.05) -> dict:
    """Weighted paired mean difference with an ISO-week block bootstrap CI.

    Weeks are resampled with replacement (blocks of all cases in the week);
    weights are summed within each replicate so repeated origins never inflate
    the effective sample.  Returns point delta, percentile interval and counts.
    """
    diffs = np.asarray(diffs, dtype=np.float64)
    weights = np.asarray(weights, dtype=np.float64)
    if diffs.shape != weights.shape:
        raise ValueError("diffs and weights must be aligned")
    if len(week_keys) != len(diffs):
        raise ValueError("week_keys must align with diffs")
    if len(diffs) == 0:
        return {"point": None, "ciLow": None, "ciHigh": None, "cases": 0,
                "weeks": 0, "weekLabels": [], "replicates": 0, "seed": int(seed)}
    groups: dict[str, list[int]] = defaultdict(list)
    for index, week in enumerate(week_keys):
        groups[str(week)].append(index)
    week_labels = sorted(groups)
    week_diff = np.asarray([
        float(np.sum(diffs[groups[week]] * weights[groups[week]])) for week in week_labels
    ], dtype=np.float64)
    week_weight = np.asarray([
        float(np.sum(weights[groups[week]])) for week in week_labels
    ], dtype=np.float64)
    point = float(week_diff.sum() / week_weight.sum()) if week_weight.sum() > 0 else float("nan")
    n_weeks = len(week_labels)
    rng = np.random.default_rng(int(seed))
    draws = rng.integers(0, n_weeks, size=(int(replicates), n_weeks))
    sampled_diff = week_diff[draws].sum(axis=1)
    sampled_weight = week_weight[draws].sum(axis=1)
    with np.errstate(invalid="ignore", divide="ignore"):
        samples = np.where(sampled_weight > 0, sampled_diff / sampled_weight, np.nan)
    samples = samples[np.isfinite(samples)]
    if samples.size == 0:
        low = high = float("nan")
    else:
        low = float(np.quantile(samples, alpha / 2.0))
        high = float(np.quantile(samples, 1.0 - alpha / 2.0))
    return {
        "point": point,
        "ciLow": low,
        "ciHigh": high,
        "cases": int(len(diffs)),
        "weeks": int(n_weeks),
        "weekLabels": week_labels,
        "replicates": int(replicates),
        "seed": int(seed),
        "effectiveWeight": float(week_weight.sum()),
    }


def paired_bias_improvement_bootstrap(raw_errors: Sequence[float] | np.ndarray,
                                      adjusted_errors: Sequence[float] | np.ndarray,
                                      weights: Sequence[float] | np.ndarray,
                                      week_keys: Sequence[str], *,
                                      replicates: int = BOOTSTRAP_REPLICATES,
                                      seed: int = BOOTSTRAP_SEED,
                                      alpha: float = 0.05) -> dict:
    """Paired bootstrap of oriented bias improvement ``|raw| - |adjusted|``."""
    raw_errors = np.asarray(raw_errors, dtype=np.float64)
    adjusted_errors = np.asarray(adjusted_errors, dtype=np.float64)
    weights = np.asarray(weights, dtype=np.float64)
    if len(raw_errors) == 0:
        return {"rawBias": None, "adjustedBias": None, "improvement": None,
                "ciLow": None, "ciHigh": None, "cases": 0, "weeks": 0,
                "weekLabels": []}
    groups: dict[str, list[int]] = defaultdict(list)
    for index, week in enumerate(week_keys):
        groups[str(week)].append(index)
    week_labels = sorted(groups)
    raw_week = np.asarray([float(np.sum(raw_errors[groups[w]] * weights[groups[w]]))
                           for w in week_labels])
    adj_week = np.asarray([float(np.sum(adjusted_errors[groups[w]] * weights[groups[w]]))
                           for w in week_labels])
    weight_week = np.asarray([float(np.sum(weights[groups[w]])) for w in week_labels])
    total_weight = float(weight_week.sum())
    raw_bias = float(raw_week.sum() / total_weight) if total_weight > 0 else float("nan")
    adj_bias = float(adj_week.sum() / total_weight) if total_weight > 0 else float("nan")
    point = abs(raw_bias) - abs(adj_bias) if total_weight > 0 else float("nan")
    rng = np.random.default_rng(int(seed))
    draws = rng.integers(0, len(week_labels), size=(int(replicates), len(week_labels)))
    sampled_weight = weight_week[draws].sum(axis=1)
    with np.errstate(invalid="ignore", divide="ignore"):
        bs_raw = np.where(sampled_weight > 0, raw_week[draws].sum(axis=1) / sampled_weight, np.nan)
        bs_adj = np.where(sampled_weight > 0, adj_week[draws].sum(axis=1) / sampled_weight, np.nan)
        improvements = np.abs(bs_raw) - np.abs(bs_adj)
    finite = np.isfinite(improvements)
    if not finite.any():
        low = high = float("nan")
    else:
        low = float(np.quantile(improvements[finite], alpha / 2.0))
        high = float(np.quantile(improvements[finite], 1.0 - alpha / 2.0))
    return {
        "rawBias": raw_bias,
        "adjustedBias": adj_bias,
        "improvement": point,
        "ciLow": low,
        "ciHigh": high,
        "cases": int(len(raw_errors)),
        "weeks": int(len(week_labels)),
        "weekLabels": week_labels,
        "replicates": int(replicates),
        "seed": int(seed),
    }


def lead_only_subset(records: Sequence[Mapping[str, Any]]) -> list[Mapping[str, Any]]:
    """R1-only sensitivity subset (weight 1 for the retained R1 lead)."""
    return [record for record in records
            if record.get("slotName") == "R1" or record.get("context", {}).get("leadOffsetDays") == 1]


def outcome_balanced_weights(records: Sequence[Mapping[str, Any]]) -> np.ndarray:
    """Per-case weights ``1/n_leads`` within the analysed selection.

    Every distinct outcome in the selection carries total weight 1, so repeated
    origins never inflate the effective sample and subsets with partial lead
    availability (arm matches, slices, eligible cohorts) are not dominated by
    outcomes that happen to carry more retained leads.
    """
    counts = Counter(record["outcomeKey"] for record in records)
    return np.asarray([1.0 / counts[record["outcomeKey"]] for record in records],
                      dtype=np.float64)


# ---------------------------------------------------------------------------
# Scorecard aggregation
# ---------------------------------------------------------------------------
METRIC_DEFINITIONS = {
    "fpts_signed": lambda record, arm: record["actualFpts"] - arm["fptsP50"],
    "minutes_signed": lambda record, arm: record["actualMinutes"] - arm["minutesP50"],
    "fpts_mean_signed": lambda record, arm: record["actualFpts"] - arm["fptsMean"],
    "minutes_mean_signed": lambda record, arm: record["actualMinutes"] - arm["minutesMean"],
    "fpts_abs": lambda record, arm: abs(record["actualFpts"] - arm["fptsP50"]),
    "minutes_abs": lambda record, arm: abs(record["actualMinutes"] - arm["minutesP50"]),
    "fpts_above_p50": lambda record, arm: float(record["actualFpts"] > arm["fptsP50"]),
    "minutes_above_p50": lambda record, arm: float(record["actualMinutes"] > arm["minutesP50"]),
    "fpts_rate_signed": lambda record, arm: record["actualOpportunityRate"] - arm["opportunityRateP50"],
}


def summarize_arm(records: Sequence[Mapping[str, Any]], arm: str,
                  *, mask: Sequence[bool] | None = None,
                  labels: Mapping[str, Any] | None = None) -> dict:
    """Bias summary for one arm over the selected records available for it."""
    selected = []
    for index, record in enumerate(records):
        if mask is not None and not mask[index]:
            continue
        arm_row = (record.get("arms") or {}).get(arm)
        if not arm_row or not arm_row.get("available"):
            continue
        selected.append((record, arm_row))
    if not selected:
        return {
            "arm": arm, "cases": 0, "distinctOutcomes": 0, "weightSum": 0.0,
            "isoWeeks": [], "fpts": None, "minutes": None,
        }
    weights = [float(weight) for weight in outcome_balanced_weights(
        [record for record, _ in selected])]
    outcomes = [record["outcomeKey"] for record, _ in selected]
    weeks = sorted({record["isoWeek"] for record, _ in selected})
    fpts = bias_metrics(
        [record["actualFpts"] for record, _ in selected],
        [arm_row["fptsP50"] for _, arm_row in selected],
        [arm_row["fptsMean"] for _, arm_row in selected],
        weights, outcomes)
    minutes = bias_metrics(
        [record["actualMinutes"] for record, _ in selected],
        [arm_row["minutesP50"] for _, arm_row in selected],
        [arm_row["minutesMean"] for _, arm_row in selected],
        weights, outcomes)
    result = {
        "arm": arm,
        "cases": len(selected),
        "distinctOutcomes": len(set(outcomes)),
        "weightSum": float(sum(weights)),
        "isoWeeks": weeks,
        "fpts": fpts,
        "minutes": minutes,
    }
    if labels is not None:
        result["label"] = labels.get(arm)
    return result


def arm_availability(records: Sequence[Mapping[str, Any]], arm: str,
                     *, mask: Sequence[bool] | None = None) -> dict:
    """Availability / fallback counts for one arm over a record selection."""
    total = 0
    available = 0
    fallback = 0
    unavailable = 0
    statuses: Counter = Counter()
    for index, record in enumerate(records):
        if mask is not None and not mask[index]:
            continue
        total += 1
        arm_row = (record.get("arms") or {}).get(arm) or {}
        status = arm_row.get("status") or ("available" if arm_row.get("available") else "unavailable")
        statuses[status] += 1
        if arm_row.get("available"):
            available += 1
            if arm_row.get("fallback"):
                fallback += 1
        else:
            unavailable += 1
    return {
        "arm": arm, "cases": total, "available": available,
        "fallback": fallback, "unavailable": unavailable,
        "statuses": dict(sorted(statuses.items())),
    }


def slice_mask(records: Sequence[Mapping[str, Any]], slice_key: str) -> list[bool]:
    return [bool((record.get("slices") or {}).get(slice_key)) for record in records]


def contrast_on_arm_pair(records: Sequence[Mapping[str, Any]], arm_a: str,
                         arm_b: str, metric_name: str, *,
                         mask: Sequence[bool] | None = None,
                         replicates: int = BOOTSTRAP_REPLICATES,
                         seed: int = BOOTSTRAP_SEED) -> dict:
    """Paired ISO-week bootstrap contrast ``arm_a - arm_b`` on matched cases."""
    metric = METRIC_DEFINITIONS[metric_name]
    diffs, matched_records, weeks, outcomes = [], [], [], []
    for index, record in enumerate(records):
        if mask is not None and not mask[index]:
            continue
        row_a = (record.get("arms") or {}).get(arm_a)
        row_b = (record.get("arms") or {}).get(arm_b)
        if not row_a or not row_b or not row_a.get("available") or not row_b.get("available"):
            continue
        diffs.append(float(metric(record, row_a) - metric(record, row_b)))
        matched_records.append(record)
        weeks.append(record["isoWeek"])
        outcomes.append(record["outcomeKey"])
    weights = [float(weight) for weight in outcome_balanced_weights(matched_records)]
    boot = week_block_bootstrap(diffs, weights, weeks, replicates=replicates, seed=seed)
    point = boot["point"]
    return {
        "contrast": f"{arm_a} - {arm_b}",
        "metric": metric_name,
        "point": point,
        "ciLow": boot["ciLow"],
        "ciHigh": boot["ciHigh"],
        "cases": boot["cases"],
        "distinctOutcomes": len(set(outcomes)),
        "weeks": boot["weeks"],
        "weekLabels": boot["weekLabels"],
        "weightSum": float(sum(weights)),
        "seed": int(seed),
        "replicates": int(replicates),
    }


def build_bias_scorecard(records: Sequence[Mapping[str, Any]],
                         *, arms: Sequence[str] = SCORECARD_ARMS,
                         slice_keys: Sequence[str] = SLICE_KEYS,
                         contrasts: Sequence[tuple[str, str, Sequence[str]]] | None = None,
                         replicates: int = BOOTSTRAP_REPLICATES,
                         seed: int = BOOTSTRAP_SEED,
                         include_r1_sensitivity: bool = True) -> dict:
    """Build per-slice arm summaries, availability and paired contrasts."""
    if contrasts is None:
        contrasts = (
            ("season_to_date_median", "released_simulator_core",
             ("fpts_signed", "minutes_signed", "fpts_abs", "minutes_abs", "fpts_above_p50")),
            ("recent_workload", "released_simulator_core",
             ("fpts_signed", "minutes_signed", "fpts_abs", "minutes_abs", "fpts_above_p50")),
            ("season_to_date_median", "recent_workload",
             ("fpts_signed", "minutes_signed", "fpts_abs", "minutes_abs")),
        )
    result: dict[str, Any] = {"slices": {}, "armOrder": list(arms)}
    for slice_key in slice_keys:
        mask = slice_mask(records, slice_key)
        slice_payload: dict[str, Any] = {
            "label": SLICE_LABELS.get(slice_key, slice_key),
            "caseCount": int(sum(mask)),
            "availability": {arm: arm_availability(records, arm, mask=mask) for arm in arms},
            "summaries": {arm: summarize_arm(records, arm, mask=mask, labels=SLICE_LABELS)
                          for arm in arms},
            "contrasts": {},
        }
        if sum(mask) > 0:
            for arm_a, arm_b, metric_names in contrasts:
                key = f"{arm_a} - {arm_b}"
                slice_payload["contrasts"][key] = {
                    metric: contrast_on_arm_pair(
                        records, arm_a, arm_b, metric, mask=mask,
                        replicates=replicates, seed=seed)
                    for metric in metric_names
                }
            if include_r1_sensitivity:
                # Lead-only sensitivity: keep R1 cases only and give every case
                # weight 1 so the weight sum equals the distinct-outcome count.
                r1_records = []
                for index, record in enumerate(records):
                    if not mask[index]:
                        continue
                    if (record.get("slotName") == "R1"
                            or record.get("context", {}).get("leadOffsetDays") == 1):
                        r1_records.append({**record, "weight": 1.0})
                if r1_records:
                    r1_mask = [True] * len(r1_records)
                    slice_payload["r1Only"] = {
                        "caseCount": int(len(r1_records)),
                        "availability": {arm: arm_availability(r1_records, arm, mask=r1_mask)
                                         for arm in arms},
                        "summaries": {arm: summarize_arm(r1_records, arm, mask=r1_mask)
                                      for arm in arms},
                        "contrasts": {
                            f"{arm_a} - {arm_b}": {
                                metric: contrast_on_arm_pair(
                                    r1_records, arm_a, arm_b, metric, mask=r1_mask,
                                    replicates=replicates, seed=seed)
                                for metric in metric_names
                            }
                            for arm_a, arm_b, metric_names in contrasts
                        },
                    }
        result["slices"][slice_key] = slice_payload
    return result


# ---------------------------------------------------------------------------
# Conditional center adjustment: biases, recurrence, fit
# ---------------------------------------------------------------------------
def channel_bias_for_case(record: Mapping[str, Any], channel: str) -> float:
    """Pre-origin base signed bias for one adjustment channel."""
    base = record["base"]
    if channel == "fpts":
        return float(record["actualFpts"]) - float(base["fptsP50"])
    if channel == "minutes":
        return float(record["actualMinutes"]) - float(base["minutesP50"])
    if channel == "opportunity_rate":
        return float(record["actualOpportunityRate"]) - float(base["opportunityRateP50"])
    raise KeyError(f"unknown channel {channel}")


def _role_shift_records(records: Sequence[Mapping[str, Any]]) -> list[Mapping[str, Any]]:
    return [record for record in records
            if record.get("base", {}).get("usable", True)
            and record.get("context", {}).get("roleChange")
            and record.get("context", {}).get("roleDirection") in ADJUSTED_DIRECTIONS]


def _bias_block(records: Sequence[Mapping[str, Any]], channel: str) -> dict:
    if not records:
        return {"cases": 0, "distinctOutcomes": 0, "weightSum": 0.0,
                "signedMedianError": None, "weeks": {}}
    errors = np.asarray([channel_bias_for_case(record, channel) for record in records],
                        dtype=np.float64)
    weights = outcome_balanced_weights(records)
    weeks: dict[str, dict] = {}
    for week in sorted({record["isoWeek"] for record in records}):
        indices = [i for i, record in enumerate(records) if record["isoWeek"] == week]
        weeks[week] = {
            "cases": len(indices),
            "distinctOutcomes": len({records[i]["outcomeKey"] for i in indices}),
            "weightSum": float(weights[indices].sum()),
            "signedMedianError": weighted_mean(errors[indices], weights[indices]),
        }
    return {
        "cases": len(records),
        "distinctOutcomes": len({record["outcomeKey"] for record in records}),
        "weightSum": float(weights.sum()),
        "signedMedianError": weighted_mean(errors, weights),
        "medianSignedError": weighted_median(errors, weights),
        "fractionPositive": weighted_mean((errors > 0).astype(np.float64), weights),
        "weeks": weeks,
    }


def recurrence_assessment(fit_records: Sequence[Mapping[str, Any]],
                          confirmation_records: Sequence[Mapping[str, Any]],
                          *, thresholds: Mapping[str, float] | None = None,
                          min_outcomes: Mapping[str, int] | None = None) -> dict:
    """Predeclared recurrence/magnitude rule on the earlier blocks only."""
    thresholds = dict(thresholds or MAGNITUDE_THRESHOLDS)
    min_outcomes = dict(min_outcomes or RECURRENCE_MIN_OUTCOMES)
    fit_shift = _role_shift_records(fit_records)
    conf_shift = _role_shift_records(confirmation_records)
    sample = {
        "fit": {"cases": len(fit_shift),
                "distinctOutcomes": len({r["outcomeKey"] for r in fit_shift}),
                "weightSum": float(sum(float(r["weight"]) for r in fit_shift))},
        "confirmation_late": {"cases": len(conf_shift),
                              "distinctOutcomes": len({r["outcomeKey"] for r in conf_shift}),
                              "weightSum": float(sum(float(r["weight"]) for r in conf_shift))},
    }
    sample_ok = (
        sample["fit"]["distinctOutcomes"] >= int(min_outcomes["fit"])
        and sample["confirmation_late"]["distinctOutcomes"] >= int(min_outcomes["confirmation_late"])
    )
    combined = list(fit_shift) + list(conf_shift)
    channels: dict[str, Any] = {}
    for channel in ADJUSTMENT_CHANNELS:
        fit_block = _bias_block(fit_shift, channel)
        conf_block = _bias_block(conf_shift, channel)
        combined_block = _bias_block(combined, channel)
        week_biases = {}
        for label, block in (("fit", fit_block), ("confirmation_late", conf_block)):
            for week, week_row in block["weeks"].items():
                week_biases[week] = {"block": label, **week_row}
        fit_bias = fit_block["signedMedianError"]
        conf_bias = conf_block["signedMedianError"]
        combined_bias = combined_block["signedMedianError"]
        nonzero = (fit_bias is not None and conf_bias is not None
                   and combined_bias is not None
                   and abs(fit_bias) > 0 and abs(conf_bias) > 0 and abs(combined_bias) > 0)
        sign = 0
        if nonzero and fit_bias is not None and conf_bias is not None:
            if fit_bias > 0 and conf_bias > 0:
                sign = 1
            elif fit_bias < 0 and conf_bias < 0:
                sign = -1
        r1 = bool(nonzero and sign != 0)
        week_signs_same = bool(
            r1 and all(week_row["signedMedianError"] is not None
                       and abs(week_row["signedMedianError"]) > 0
                       and (week_row["signedMedianError"] > 0) == (sign > 0)
                       for week_row in week_biases.values()))
        r2 = bool(r1 and week_signs_same and len(week_biases) == 4)
        threshold = float(thresholds[channel])
        r3 = bool(combined_bias is not None and abs(combined_bias) >= threshold)
        r4 = bool(sample_ok)
        passes = bool(r1 and r2 and r3 and r4)
        channels[channel] = {
            "fit": fit_block,
            "confirmation_late": conf_block,
            "combined": combined_block,
            "weeks": week_biases,
            "sign": sign,
            "threshold": threshold,
            "rules": {
                "R1_sameSignFitAndConfirmation": r1,
                "R2_allFourEarlierIsoWeeksSameSign": r2,
                "R3_nonTrivialPooledMagnitude": r3,
                "R4_sampleMinima": r4,
            },
            "passes": passes,
        }
    attempt_gate = bool(all(channels[channel]["passes"] for channel in ADJUSTMENT_CHANNELS))
    return {
        "schemaVersion": "part-2-task-2-bias-recurrence-1",
        "evaluatedBlocks": ["fit", "confirmation_late"],
        "excludedBlock": "diagnostic_repeat",
        "targetCohort": "usable roleChange=true with roleDirection in {expansion, contraction}",
        "thresholds": thresholds,
        "minOutcomes": min_outcomes,
        "sample": sample,
        "channels": channels,
        "attemptGate": attempt_gate,
        "attemptGateRule": "all three channels (minutes, opportunity_rate, fpts) recur",
    }


def fit_center_adjustment(fit_records: Sequence[Mapping[str, Any]],
                          recurrence: Mapping[str, Any], *,
                          shrinkage_k: int = ADJUSTMENT_SHRINKAGE_K,
                          min_direction_outcomes: int = ADJUSTMENT_MIN_DIRECTION_OUTCOMES,
                          minutes_cap: float = ADJUSTMENT_MINUTES_CAP,
                          rate_cap: float = ADJUSTMENT_RATE_CAP) -> dict:
    """Fit frozen shrinkage-weighted channel effects on the fit slice only."""
    fit_shift = _role_shift_records(fit_records)
    by_direction: dict[str, list[Mapping[str, Any]]] = {
        direction: [record for record in fit_shift
                    if record["context"]["roleDirection"] == direction]
        for direction in ADJUSTED_DIRECTIONS
    }
    channels_payload: dict[str, Any] = {}
    effects: dict[str, dict] = {direction: {} for direction in ADJUSTED_DIRECTIONS}
    for channel in ("minutes", "opportunity_rate"):
        pooled_block = _bias_block(fit_shift, channel)
        pooled_bias = pooled_block["signedMedianError"]
        direction_rows = {}
        for direction in ADJUSTED_DIRECTIONS:
            block = _bias_block(by_direction[direction], channel)
            raw_bias = block["signedMedianError"]
            n_eff = block["weightSum"]
            if block["distinctOutcomes"] < int(min_direction_outcomes) or raw_bias is None:
                weight = 0.0
                delta = pooled_bias if pooled_bias is not None else 0.0
                shrunk_from = "pooled_only_insufficient_direction_sample"
            else:
                weight = float(n_eff) / (float(n_eff) + float(shrinkage_k))
                delta = weight * float(raw_bias) + (1.0 - weight) * float(pooled_bias)
                shrunk_from = "direction_shrunk_toward_pooled"
            cap = minutes_cap if channel == "minutes" else rate_cap
            capped = float(np.clip(delta, -cap, cap))
            direction_rows[direction] = {
                "rawBias": raw_bias,
                "nCases": block["cases"],
                "nOutcomes": block["distinctOutcomes"],
                "weightSum": n_eff,
                "shrinkWeight": weight,
                "shrinkSource": shrunk_from,
                "shrunkDelta": float(delta),
                "capped": bool(abs(delta) > cap),
                "delta": capped,
            }
            effects[direction]["deltaMinutes" if channel == "minutes" else "deltaRate"] = \
                0.0 if capped == 0 else capped
        channels_payload[channel] = {
            "pooledBias": pooled_bias,
            "pooled": pooled_block,
            "directions": direction_rows,
        }
    # Fill missing keys with zeros defensively; both channels are always fitted.
    for direction in ADJUSTED_DIRECTIONS:
        effects[direction].setdefault("deltaMinutes", 0.0)
        effects[direction].setdefault("deltaRate", 0.0)
    return {
        "schemaVersion": "part-2-task-2-bias-fit-1",
        "fitSlice": "fit",
        "fitCutoffUtc": "2026-03-29T00:00:00Z",
        "fitTargetRange": ["2026-03-20", "2026-03-29"],
        "shrinkageK": int(shrinkage_k),
        "minDirectionOutcomes": int(min_direction_outcomes),
        "caps": {"deltaMinutes": float(minutes_cap), "deltaRate": float(rate_cap)},
        "channels": channels_payload,
        "effects": effects,
        "recurrence": recurrence,
        "frozen": True,
    }


def effects_for_context(params: Mapping[str, Any] | None,
                        context: Mapping[str, Any]) -> tuple[float, float] | None:
    """Return ``(deltaMinutes, deltaRate)`` or ``None`` when identity applies."""
    if not params:
        return None
    if not context.get("roleChange"):
        return None
    direction = context.get("roleDirection")
    if direction not in ADJUSTED_DIRECTIONS:
        return None
    effect = (params.get("effects") or {}).get(direction)
    if not effect:
        return None
    delta_minutes = float(effect.get("deltaMinutes", 0.0))
    delta_rate = float(effect.get("deltaRate", 0.0))
    if abs(delta_minutes) < 1e-15 and abs(delta_rate) < 1e-15:
        return None
    return delta_minutes, delta_rate


# ---------------------------------------------------------------------------
# Conditional center adjustment transform (coherent lines, conversion fixed)
# ---------------------------------------------------------------------------
def profile_opportunity_rates(profile: Mapping[str, Any] | None) -> tuple[float, float, float]:
    """Per-minute (fga, fta, ast) rates from a retained compact profile."""
    if not profile:
        return 0.0, 0.0, 0.0
    rates = np.asarray(profile.get("rates", []), dtype=np.float64)
    fga_rate = fta_rate = 0.0
    if rates.ndim == 2 and rates.shape[1] == 3 and rates.shape[0] >= 4:
        regulation = rates[:4]
        fga_rate = float(regulation[:, 0].mean() + regulation[:, 1].mean())
        fta_rate = float(regulation[:, 2].mean())
    ast_rate = 0.0
    count_params = profile.get("countParameters") or {}
    if "ast" in count_params:
        try:
            shape, beta = count_params["ast"]
            if np.ndim(shape) == 0 and np.ndim(beta) == 0 and float(beta) > 0:
                ast_rate = max(0.0, float(shape) / float(beta))
        except (TypeError, ValueError):
            ast_rate = 0.0
    return fga_rate, fta_rate, ast_rate


def _half_up_nonnegative(values: np.ndarray) -> np.ndarray:
    return np.floor(np.asarray(values, dtype=np.float64) + 0.5).astype(np.int64)


def apportion_makes(base_makes: np.ndarray, base_attempts: np.ndarray,
                    new_attempts: np.ndarray) -> np.ndarray:
    """Integer makes preserving each draw's conversion as closely as possible.

    For draw ``i`` the target makes are ``base_makes_i * new_attempts_i /
    base_attempts_i`` (its own conversion held fixed).  Floors plus a
    deterministic largest-remainder allocation of the remaining makes give a
    cohort total equal to ``round(sum_i target_i)``, avoiding the systematic
    half-up rounding bias that independent per-draw rounding produces for
    low-attempt draws.  The attempts-weighted cohort conversion therefore moves
    only through the attempt-mix composition change, not through conversion
    drift.
    """
    base_makes = np.asarray(base_makes, dtype=np.int64)
    base_attempts = np.asarray(base_attempts, dtype=np.int64)
    new_attempts = np.asarray(new_attempts, dtype=np.int64)
    n = base_makes.shape[0]
    out = np.zeros(n, dtype=np.int64)
    valid = base_attempts > 0
    if not valid.any():
        return out
    fractional = np.zeros(n, dtype=np.float64)
    fractional[valid] = (
        base_makes[valid].astype(np.float64)
        * new_attempts[valid].astype(np.float64)
        / base_attempts[valid].astype(np.float64))
    target_total = int(math.floor(float(fractional.sum()) + 0.5))
    floors = np.clip(np.floor(fractional).astype(np.int64), 0, new_attempts)
    out = floors.copy()
    remainder = target_total - int(out.sum())
    if remainder > 0:
        need = remainder
        capacity = new_attempts - out
        candidates = np.where(capacity > 0)[0]
        if candidates.size:
            residual = fractional[candidates] - out[candidates]
            order = candidates[np.lexsort((candidates, -residual))]
            for index in order:
                if need <= 0:
                    break
                take = min(need, int(capacity[index]))
                out[index] += take
                need -= take
    elif remainder < 0:
        need = -remainder
        candidates = np.where(out > 0)[0]
        if candidates.size:
            residual = fractional[candidates] - out[candidates]
            order = candidates[np.lexsort((candidates, residual))]
            for index in order:
                if need <= 0:
                    break
                take = min(need, int(out[index]))
                out[index] -= take
                need -= take
    return np.clip(out, 0, new_attempts)


def adjust_draws(counts: np.ndarray, minutes: np.ndarray,
                 profile: Mapping[str, Any] | None = None, *,
                 delta_minutes: float = 0.0, delta_rate: float = 0.0,
                 bounds: Sequence[float] = MINUTES_BOUNDS,
                 base_scores: np.ndarray | None = None) -> dict:
    """Apply the conditional center adjustment to one case's 320 base draws.

    * minutes: ``m' = clip(m + delta_minutes, bounds)``;
    * opportunity rate: ``O' = (O/m + delta_rate) * m'`` where
      ``O = fga + 0.44*fta + ast``;
    * ``fga``/``fta``/``ast`` are scaled preserving composition to meet ``O'``;
    * non-opportunity counts scale with ``m'/m``;
    * shooting conversion is fixed on each draw's own 2P/3P/FT percentages
      (integer rounding only) and makes/points are regenerated coherently;
    * ``delta_minutes == delta_rate == 0`` returns array-identical base draws.
    """
    counts = np.asarray(counts)
    minutes = np.asarray(minutes, dtype=np.float64)
    if counts.ndim != 2 or counts.shape[1] != len(COUNT_FIELDS):
        raise ValueError("counts must be (n_draws, 16) in COUNT_FIELDS order")
    if minutes.shape[0] != counts.shape[0]:
        raise ValueError("minutes must align with counts")
    n_draws = counts.shape[0]
    lower, upper = float(bounds[0]), float(bounds[1])
    delta_minutes = float(delta_minutes)
    delta_rate = float(delta_rate)
    if not (math.isfinite(delta_minutes) and math.isfinite(delta_rate)):
        raise ValueError("adjustment deltas must be finite")
    if abs(delta_minutes) < 1e-15 and abs(delta_rate) < 1e-15:
        scores = (np.asarray(base_scores, dtype=np.float64).copy()
                  if base_scores is not None else fast_score_counts(counts))
        return {
            "adjusted": False,
            "lines": arrays_to_lines(counts, minutes),
            "counts": counts.copy(),
            "minutes": minutes.copy(),
            "scores": scores,
            "diagnostics": {
                "deltaMinutes": 0.0, "deltaRate": 0.0,
                "boundClippedDraws": 0, "baseBelowLower": int(np.sum(minutes < lower)),
                "baseAboveUpper": int(np.sum(minutes > upper)),
                "baseAbove48": int(np.sum(minutes > OT_MINUTES)),
                "adjustedAbove48": int(np.sum(minutes > OT_MINUTES)),
            },
        }
    idx = {name: i for i, name in enumerate(COUNT_FIELDS)}
    c = counts.astype(np.int64)
    m = minutes.astype(np.float64)
    m_new = np.clip(m + delta_minutes, lower, upper)
    ratio_m = np.divide(m_new, m, out=np.ones_like(m_new), where=m > 0)
    fgm = c[:, idx["fgm"]]
    fga = c[:, idx["fga"]]
    fg3m = c[:, idx["fg3m"]]
    fg3a = c[:, idx["fg3a"]]
    ftm = c[:, idx["ftm"]]
    fta = c[:, idx["fta"]]
    ast = c[:, idx["ast"]]
    # Normalize base line identities defensively before transforming.
    fg3a = np.maximum(fg3a, 0)
    fg3m = np.clip(fg3m, 0, fg3a)
    two_a = np.maximum(fga - fg3a, 0)
    two_m = np.clip(fgm - fg3m, 0, two_a)
    fta = np.maximum(fta, 0)
    ftm = np.clip(ftm, 0, fta)
    ast = np.maximum(ast, 0)
    opportunity = fga + OPPORTUNITY_FTA_COEFF * fta + ast
    rate = np.divide(opportunity, m, out=np.zeros_like(m_new), where=m > 0)
    opportunity_new = np.maximum((rate + delta_rate) * m_new, 0.0)
    positive = opportunity > 0
    scale = np.divide(opportunity_new, opportunity, out=np.zeros_like(m_new),
                      where=positive)
    fga_float = np.where(positive, fga * scale, 0.0)
    fta_float = np.where(positive, fta * scale, 0.0)
    ast_float = np.where(positive, ast * scale, 0.0)
    zero_positive = (~positive) & (opportunity_new > 0)
    if zero_positive.any():
        fga_rate, fta_rate, ast_rate = profile_opportunity_rates(profile)
        opportunity_rate = fga_rate + OPPORTUNITY_FTA_COEFF * fta_rate + ast_rate
        if opportunity_rate <= 1e-12:
            fga_rate, fta_rate, ast_rate = 0.55, 0.20, 0.25
            opportunity_rate = fga_rate + OPPORTUNITY_FTA_COEFF * fta_rate + ast_rate
        fga_float[zero_positive] = (
            opportunity_new[zero_positive] * fga_rate / opportunity_rate)
        fta_float[zero_positive] = (
            opportunity_new[zero_positive] * fta_rate / opportunity_rate)
        ast_float[zero_positive] = (
            opportunity_new[zero_positive] * ast_rate / opportunity_rate)
    fta_new = _half_up_nonnegative(fta_float)
    fg3a_new = np.where(positive, _half_up_nonnegative(fg3a * scale), 0)
    two_a_new = np.where(positive, _half_up_nonnegative(two_a * scale), 0)
    fga_new = np.where(positive, two_a_new + fg3a_new,
                       _half_up_nonnegative(np.where(zero_positive, fga_float, 0.0)))
    two_a_new = np.where(positive, two_a_new, fga_new)
    fg3a_new = np.where(positive, fg3a_new, 0)
    # Assist counts are not shooting attempts: after rounding shot attempts and
    # free throws, let ast absorb the remaining opportunity-target residual so
    # O' = fga' + 0.44*fta' + ast' meets the adjusted per-minute opportunity
    # rate as closely as integer counts allow (shooting conversion untouched).
    ast_new = _half_up_nonnegative(
        opportunity_new - fga_new - OPPORTUNITY_FTA_COEFF * fta_new)
    ast_new = np.maximum(ast_new, 0)
    # Shooting conversion is held fixed per draw: apportion each draw's makes
    # over its new attempt count with a deterministic largest-remainder rule
    # (per-draw conversion target = base makes/attempts; cohort totals avoid
    # half-up rounding bias).
    fg3m_new = apportion_makes(fg3m, fg3a, fg3a_new)
    two_m_new = apportion_makes(two_m, two_a, two_a_new)
    ftm_new = apportion_makes(ftm, fta, fta_new)
    fgm_new = two_m_new + fg3m_new
    pts_new = 2 * two_m_new + 3 * fg3m_new + ftm_new
    new_counts = np.zeros_like(c)
    new_counts[:, idx["fgm"]] = fgm_new
    new_counts[:, idx["fga"]] = fga_new
    new_counts[:, idx["fg3m"]] = fg3m_new
    new_counts[:, idx["fg3a"]] = fg3a_new
    new_counts[:, idx["ftm"]] = ftm_new
    new_counts[:, idx["fta"]] = fta_new
    new_counts[:, idx["pts"]] = pts_new
    new_counts[:, idx["ast"]] = ast_new
    for field in ("oreb", "dreb", "stl", "blk", "tov", "pf", "tf", "ff"):
        new_counts[:, idx[field]] = np.maximum(
            _half_up_nonnegative(c[:, idx[field]] * ratio_m), 0)
    new_counts = np.maximum(new_counts, 0)
    scores = fast_score_counts(new_counts)
    lines = arrays_to_lines(new_counts, m_new)
    if lines and "min" in lines[0]:
        pass
    bound_clipped = int(np.sum(((m + delta_minutes) < lower) | ((m + delta_minutes) > upper)))
    return {
        "adjusted": True,
        "lines": lines,
        "counts": new_counts,
        "minutes": m_new,
        "scores": scores,
        "diagnostics": {
            "deltaMinutes": delta_minutes,
            "deltaRate": delta_rate,
            "drawCount": int(n_draws),
            "boundClippedDraws": bound_clipped,
            "baseBelowLower": int(np.sum(m < lower)),
            "baseAboveUpper": int(np.sum(m > upper)),
            "baseAbove48": int(np.sum(m > OT_MINUTES)),
            "adjustedAbove48": int(np.sum(m_new > OT_MINUTES)),
            "identity": False,
        },
    }


def conversion_diagnostics(base_counts: np.ndarray, new_counts: np.ndarray,
                           *, start: int = 0, stop: int | None = None) -> dict:
    """Per-draw and attempts-weighted conversion drift between base/new lines."""
    base = np.asarray(base_counts, dtype=np.float64)
    new = np.asarray(new_counts, dtype=np.float64)
    idx = {name: i for i, name in enumerate(COUNT_FIELDS)}
    stop = base.shape[0] if stop is None else stop
    rows = range(start, stop)
    payload: dict[str, Any] = {}
    two_point_makes = lambda arr: arr[:, idx["fgm"]] - arr[:, idx["fg3m"]]  # noqa: E731
    two_point_attempts = lambda arr: arr[:, idx["fga"]] - arr[:, idx["fg3a"]]  # noqa: E731
    for label, makes_fn, attempts_fn in (
        ("twoPoint", two_point_makes, two_point_attempts),
        ("threePoint", lambda arr: arr[:, idx["fg3m"]],
         lambda arr: arr[:, idx["fg3a"]]),
        ("freeThrow", lambda arr: arr[:, idx["ftm"]],
         lambda arr: arr[:, idx["fta"]]),
    ):
        base_makes = makes_fn(base)
        base_attempts = attempts_fn(base)
        new_makes = makes_fn(new)
        new_attempts = attempts_fn(new)
        valid = base_attempts > 0
        base_pct = np.divide(base_makes, base_attempts, out=np.zeros_like(base_makes),
                             where=valid)
        new_pct = np.divide(new_makes, new_attempts, out=np.zeros_like(new_makes),
                            where=new_attempts > 0)
        per_draw_drift = np.abs(new_pct[valid] - base_pct[valid])
        cohort_base = (float(base_makes.sum()) / float(base_attempts.sum())
                       if base_attempts.sum() > 0 else 0.0)
        cohort_new = (float(new_makes.sum()) / float(new_attempts.sum())
                      if new_attempts.sum() > 0 else 0.0)
        payload[label] = {
            "baseMakes": float(base_makes.sum()),
            "baseAttempts": float(base_attempts.sum()),
            "adjustedMakes": float(new_makes.sum()),
            "adjustedAttempts": float(new_attempts.sum()),
            "cohortBaseConversion": cohort_base,
            "cohortAdjustedConversion": cohort_new,
            "cohortDelta": cohort_new - cohort_base,
            "attemptsWeightedMeanAbsPerDrawDrift": (
                float(np.average(per_draw_drift, weights=base_attempts[valid]))
                if valid.any() else 0.0),
            "maxAbsPerDrawDrift": float(per_draw_drift.max()) if per_draw_drift.size else 0.0,
            "drawsWithAttempts": int(valid.sum()),
        }
    return payload


def audit_adjusted_draws(base_counts: np.ndarray, base_minutes: np.ndarray,
                         base_scores: np.ndarray, result: Mapping[str, Any], *,
                         weights: Mapping[str, float] = PRIMARY_WEIGHTS,
                         minutes_bounds: Sequence[float] = MINUTES_BOUNDS,
                         exact: bool = True) -> dict:
    """Audit coherence, bounds, rescoring, conversion and identity for one case."""
    base_counts = np.asarray(base_counts)
    base_minutes = np.asarray(base_minutes, dtype=np.float64)
    base_scores = np.asarray(base_scores, dtype=np.float64)
    counts = np.asarray(result["counts"])
    minutes = np.asarray(result["minutes"], dtype=np.float64)
    scores = np.asarray(result["scores"], dtype=np.float64)
    lines = result["lines"]
    idx = {name: i for i, name in enumerate(COUNT_FIELDS)}
    adjusted = bool(result.get("adjusted"))
    n = counts.shape[0]
    lower, upper = float(minutes_bounds[0]), float(minutes_bounds[1])
    identity_equal = bool(
        np.array_equal(counts, base_counts)
        and np.array_equal(minutes, base_minutes)
        and np.array_equal(scores, base_scores))
    coherence = {
        "nonIntegerLines": 0,
        "negativeCounts": 0,
        "fgmGtFga": 0,
        "fg3mGtFg3a": 0,
        "fgmGtFgaAfterThrees": 0,
        "ftmGtFta": 0,
        "pointsIdentity": 0,
        "lineLengthMismatch": int(len(lines) != n),
    }
    for i in range(n):
        line = lines[i]
        values = [line.get(field, 0) for field in COUNT_FIELDS]
        try:
            ints = [int(value) for value in values]
            if any(float(v) != float(iv) for v, iv in zip(values, ints)):
                coherence["nonIntegerLines"] += 1
        except (TypeError, ValueError):
            coherence["nonIntegerLines"] += 1
            continue
        fgm_i, fga_i, fg3m_i, fg3a_i = (ints[idx["fgm"]], ints[idx["fga"]],
                                        ints[idx["fg3m"]], ints[idx["fg3a"]])
        ftm_i, fta_i, pts_i = ints[idx["ftm"]], ints[idx["fta"]], ints[idx["pts"]]
        if any(v < 0 for v in ints):
            coherence["negativeCounts"] += 1
        if fgm_i > fga_i:
            coherence["fgmGtFga"] += 1
        if fg3m_i > fg3a_i:
            coherence["fg3mGtFg3a"] += 1
        if fgm_i - fg3m_i > fga_i - fg3a_i:
            coherence["fgmGtFgaAfterThrees"] += 1
        if ftm_i > fta_i:
            coherence["ftmGtFta"] += 1
        if pts_i != 2 * fgm_i + fg3m_i + ftm_i:
            coherence["pointsIdentity"] += 1
    out_of_bounds = int(np.sum((minutes < lower) | (minutes > upper)))
    fast_diff = 0.0
    if len(lines):
        fast = fast_score_lines(lines, weights)
        fast_diff = float(np.max(np.abs(fast - scores)))
    rescoring = {"checkedDraws": 0, "invalidLines": 0, "maxAbsDiff": 0.0,
                 "failures": []}
    if exact:
        exact_scores: list[float] = []
        max_diff = 0.0
        invalid = 0
        failures: list[str] = []
        for i in range(n):
            line = lines[i]
            count_map = {field: int(line[field]) for field in COUNT_FIELDS}
            try:
                exact_score = sl.score_scoring_line(
                    count_map, dict(weights), minutes=float(minutes[i]),
                    context=f"adjusted draw {i}")
            except Exception as error:  # noqa: BLE001 - record every invalid line
                invalid += 1
                if len(failures) < 5:
                    failures.append(f"draw {i}: {type(error).__name__}: {error}")
                exact_scores.append(float("nan"))
                continue
            exact_scores.append(exact_score)
            max_diff = max(max_diff, abs(exact_score - float(scores[i])))
        rescoring = {
            "checkedDraws": n,
            "invalidLines": invalid,
            "maxAbsDiff": float(max_diff),
            "failures": failures,
        }
    conversion = conversion_diagnostics(base_counts, counts)
    base_median = float(np.median(base_minutes))
    adjusted_median = float(np.median(minutes))
    delta_minutes = float(result.get("diagnostics", {}).get("deltaMinutes", 0.0))
    expected_median = base_median + delta_minutes if adjusted else base_median
    median_drift = adjusted_median - expected_median
    return {
        "adjusted": adjusted,
        "draws": int(n),
        "identityEqual": identity_equal,
        "coherence": coherence,
        "bounds": {
            "lower": lower, "upper": upper,
            "minMinutes": float(minutes.min()) if n else None,
            "maxMinutes": float(minutes.max()) if n else None,
            "outOfBoundsDraws": out_of_bounds,
            "above48Draws": int(np.sum(minutes > OT_MINUTES)),
            "baseAbove48Draws": int(np.sum(base_minutes > OT_MINUTES)),
            "baseOutOfBoundsDraws": int(np.sum((base_minutes < lower) | (base_minutes > upper))),
        },
        "rescoring": {**rescoring, "fastScoreMaxDiff": fast_diff},
        "conversion": conversion,
        "medianDrift": {
            "baseMedianMinutes": base_median,
            "adjustedMedianMinutes": adjusted_median,
            "targetMedianMinutes": expected_median,
            "drift": median_drift,
            "boundClippedDraws": int(result.get("diagnostics", {}).get("boundClippedDraws", 0)),
        },
    }


def aggregate_adjustment_audits(audits: Sequence[Mapping[str, Any]], *,
                                conversion_tolerance: float = CONVERSION_COHORT_TOLERANCE,
                                median_drift_tolerance: float = MEDIAN_DRIFT_TOLERANCE,
                                rescore_tolerance: float = 1e-9) -> dict:
    """Aggregate per-case adjustment audits and evaluate the predeclared checks."""
    adjusted_audits = [audit for audit in audits if audit.get("adjusted")]
    identity_audits = [audit for audit in audits if not audit.get("adjusted")]
    totals = Counter()
    max_fast_diff = 0.0
    max_rescore_diff = 0.0
    max_abs_drift = 0.0
    drift_over_tolerance = 0
    conversion = {
        label: {"baseMakes": 0.0, "baseAttempts": 0.0, "adjustedMakes": 0.0,
                "adjustedAttempts": 0.0, "maxAbsPerDrawDrift": 0.0,
                "attemptsWeightedMeanAbsPerDrawDriftSum": 0.0,
                "drawsWithAttempts": 0}
        for label in ("twoPoint", "threePoint", "freeThrow")
    }
    for audit in adjusted_audits:
        coherence = audit["coherence"]
        for key, value in coherence.items():
            totals[key] += int(value)
        totals["draws"] += int(audit["draws"])
        totals["invalidLines"] += int(audit["rescoring"]["invalidLines"])
        totals["outOfBoundsDraws"] += int(audit["bounds"]["outOfBoundsDraws"])
        totals["above48Draws"] += int(audit["bounds"]["above48Draws"])
        totals["baseAbove48Draws"] += int(audit["bounds"]["baseAbove48Draws"])
        totals["boundClippedDraws"] += int(audit["medianDrift"]["boundClippedDraws"])
        max_fast_diff = max(max_fast_diff, float(audit["rescoring"]["fastScoreMaxDiff"]))
        max_rescore_diff = max(max_rescore_diff, float(audit["rescoring"]["maxAbsDiff"]))
        drift = abs(float(audit["medianDrift"]["drift"]))
        max_abs_drift = max(max_abs_drift, drift)
        if drift > float(median_drift_tolerance):
            drift_over_tolerance += 1
        for label in conversion:
            row = audit["conversion"][label]
            conversion[label]["baseMakes"] += float(row["baseMakes"])
            conversion[label]["baseAttempts"] += float(row["baseAttempts"])
            conversion[label]["adjustedMakes"] += float(row["adjustedMakes"])
            conversion[label]["adjustedAttempts"] += float(row["adjustedAttempts"])
            conversion[label]["drawsWithAttempts"] += int(row["drawsWithAttempts"])
            conversion[label]["attemptsWeightedMeanAbsPerDrawDriftSum"] += (
                float(row["attemptsWeightedMeanAbsPerDrawDrift"])
                * float(row["drawsWithAttempts"]))
            conversion[label]["maxAbsPerDrawDrift"] = max(
                conversion[label]["maxAbsPerDrawDrift"],
                float(row["maxAbsPerDrawDrift"]))
    conversion_summary = {}
    conversion_ok = True
    for label, row in conversion.items():
        cohort_base = (row["baseMakes"] / row["baseAttempts"]
                       if row["baseAttempts"] > 0 else 0.0)
        cohort_adjusted = (row["adjustedMakes"] / row["adjustedAttempts"]
                           if row["adjustedAttempts"] > 0 else 0.0)
        delta = cohort_adjusted - cohort_base
        draws_with_attempts = max(1, row["drawsWithAttempts"])
        conversion_summary[label] = {
            "cohortBaseConversion": cohort_base,
            "cohortAdjustedConversion": cohort_adjusted,
            "cohortDelta": delta,
            "attemptsWeightedMeanAbsPerDrawDrift": (
                row["attemptsWeightedMeanAbsPerDrawDriftSum"] / draws_with_attempts),
            "maxAbsPerDrawDrift": row["maxAbsPerDrawDrift"],
            "baseAttempts": row["baseAttempts"],
            "adjustedAttempts": row["adjustedAttempts"],
        }
        if abs(delta) > float(conversion_tolerance):
            conversion_ok = False
    identity = {
        "cases": len(identity_audits),
        "allEqual": all(bool(audit["identityEqual"]) for audit in identity_audits),
        "draws": int(sum(int(audit["draws"]) for audit in identity_audits)),
    }
    checks = {
        "identityBitForBit": bool(identity["allEqual"]),
        "coherentIntegerLines": all(
            totals[key] == 0 for key in (
                "nonIntegerLines", "negativeCounts", "fgmGtFga", "fg3mGtFg3a",
                "fgmGtFgaAfterThrees", "ftmGtFta", "pointsIdentity",
                "lineLengthMismatch")),
        "boundsRespected": bool(totals["outOfBoundsDraws"] == 0),
        "exactRescoring": bool(totals["invalidLines"] == 0
                               and max_rescore_diff <= float(rescore_tolerance)),
        "fastScoreParity": bool(max_fast_diff <= 1e-9),
        "medianDriftWithinTolerance": bool(drift_over_tolerance == 0),
        "conversionPreserved": bool(conversion_ok),
    }
    return {
        "adjustedCases": len(adjusted_audits),
        "identityCases": len(identity_audits),
        "draws": int(totals["draws"]),
        "coherenceViolations": {key: int(totals[key]) for key in (
            "nonIntegerLines", "negativeCounts", "fgmGtFga", "fg3mGtFg3a",
            "fgmGtFgaAfterThrees", "ftmGtFta", "pointsIdentity",
            "lineLengthMismatch")},
        "invalidLines": int(totals["invalidLines"]),
        "outOfBoundsDraws": int(totals["outOfBoundsDraws"]),
        "above48Draws": int(totals["above48Draws"]),
        "baseAbove48Draws": int(totals["baseAbove48Draws"]),
        "boundClippedDraws": int(totals["boundClippedDraws"]),
        "maxFastScoreDiff": max_fast_diff,
        "maxExactRescoreDiff": max_rescore_diff,
        "maxAbsMedianDrift": max_abs_drift,
        "medianDriftOverToleranceCases": int(drift_over_tolerance),
        "medianDriftTolerance": float(median_drift_tolerance),
        "identity": identity,
        "conversion": conversion_summary,
        "conversionTolerance": float(conversion_tolerance),
        "checks": checks,
    }
