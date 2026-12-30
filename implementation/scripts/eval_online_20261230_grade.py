#!/usr/bin/env python3
"""Grade the Task 2 online role-update backtest (2026-12-30 run).

Retrospective, non-authoritative scorecard for the frozen plan in
``implementation/evaluation-run-20261230/online-role-updates/evaluation-plan.md``.
The grader joins prepared cases, outcome records, the six prediction arms and
the optional episode manifest, then emits:

* ``scorecard.json`` -- coverage, headline, paired, cohort, early-response,
  false-breakout, gate-status and reproduction sections;
* ``case-labels.jsonl.gz`` -- one audit row per prepared case;
* ``tables.md`` -- concise markdown tables for the final summary.

The script never changes serving defaults and never allows activation.  It can
run on synthetic fixtures with ``--cases --outcomes --predictions --freeze
--output-dir`` (see ``tests/test_online_grade.py``).
"""

from __future__ import annotations

import argparse
import gzip
import hashlib
import io
import json
import math
import sys
import time
from collections import Counter, defaultdict
from datetime import date, datetime, timezone
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
SCRIPTS_DIR = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

from model import grading_evidence as ge  # noqa: E402
from model import ml_features as mf  # noqa: E402
from model import ml_replay as mr  # noqa: E402

import eval_common_scorecard_v2 as score  # noqa: E402

# ---------------------------------------------------------------------------
# Frozen constants (evaluation-plan.md)

ARMS = (
    "hmm_current",
    "hmm_role_off",
    "hmm_dispersion",
    "recent_workload",
    "pooled_fixed",
    "online_update",
)
BASELINE_ARM = "hmm_current"
POOLED_ARM = "pooled_fixed"
CANDIDATE_ARMS = ("hmm_dispersion", "online_update")
ARM_ROLES = {
    "hmm_current": "baseline",
    "hmm_role_off": "control",
    "hmm_dispersion": "candidate",
    "recent_workload": "reference",
    "pooled_fixed": "prior_comparator",
    "online_update": "candidate",
}
BLOCKS = ("development", "confirmation", "final_validation", "diagnostic_repeat")
GATE_BLOCKS = ("confirmation", "final_validation")
BLOCK_WINDOWS = {
    "development": ("2025-11-22", "2026-01-15"),
    "confirmation": ("2026-01-16", "2026-04-15"),
    "final_validation": ("2026-10-21", "2026-12-15"),
    "diagnostic_repeat": ("2026-12-16", "2026-12-28"),
}
BLOCK_ALIASES = {
    "development": "development",
    "dev": "development",
    "confirmation": "confirmation",
    "confirm": "confirmation",
    "final_validation": "final_validation",
    "finalvalidation": "final_validation",
    "final": "final_validation",
    "diagnostic": "diagnostic_repeat",
    "diagnostic_repeat": "diagnostic_repeat",
    "diagnosticrepeat": "diagnostic_repeat",
    "warmup": "warmup",
    "warm_up": "warmup",
}
LEAD_OFFSETS = (1, 3, 7)
PRIMARY_LEAD_OFFSET = 1
DRAW_COUNT = 320
BOOTSTRAP_REPLICATES = 2000
BOOTSTRAP_SEED = 20261220
DEFAULT_CASE_WEIGHT = 1.0 / 3.0

THRESHOLDS = tuple(score.THRESHOLDS)
PRIMARY = dict(mr.PRIMARY_WEIGHTS)

FPTS_FLAT_KEYS = (
    "crps",
    "medianMae",
    "coverage_50",
    "coverage_80",
    "width_50",
    "width_80",
    "pinball_0.10",
    "pinball_0.50",
    "pinball_0.90",
) + tuple(f"brier_{value:g}" for value in THRESHOLDS) + ("meanBrier",)
MINUTES_FLAT_KEYS = (
    "minutesMedianMae",
    "minutesCoverage50",
    "minutesCoverage80",
    "minutesWidth50",
    "minutesWidth80",
)
OPPORTUNITY_CHANNELS = ("fga", "fg3a", "fta", "ast")
OPPORTUNITY_FLAT_KEYS = tuple(
    f"{channel}Mae" for channel in OPPORTUNITY_CHANNELS
) + tuple(
    f"{channel}PerMinuteMae" for channel in OPPORTUNITY_CHANNELS
)
# Metrics reported for paired bootstrap contrasts.  Headline contrasts include
# every FPTS and minutes metric (Dec parity); cohorts use the core subset.
PAIRED_CORE_METRICS = (
    "crps",
    "medianMae",
    "meanBrier",
    "coverage_50",
    "coverage_80",
    "width_50",
    "width_80",
    "minutesMedianMae",
    "minutesCoverage50",
    "minutesCoverage80",
    "minutesWidth50",
    "minutesWidth80",
)
PAIRED_CONTRASTS = (
    ("hmm_role_off_minus_hmm_current", "hmm_role_off", "hmm_current"),
    ("hmm_dispersion_minus_hmm_current", "hmm_dispersion", "hmm_current"),
    ("recent_workload_minus_hmm_current", "recent_workload", "hmm_current"),
    ("pooled_fixed_minus_hmm_current", "pooled_fixed", "hmm_current"),
    ("online_update_minus_hmm_current", "online_update", "hmm_current"),
    ("online_update_minus_pooled_fixed", "online_update", "pooled_fixed"),
)
FOCAL_COHORTS = (
    "debut",
    "early1to5",
    "injuryReturn",
    "roleExpansion",
    "roleContraction",
)
ROOKIE_CLAIM_COHORTS = frozenset(
    ("debut", "early1", "early2", "early3", "early4", "early5",
     "early1to5", "trueRookieAll")
)
CONTROL_COHORTS = (
    "oneGameSpike",
    "overtimeTrigger",
    "hotShootingTrigger",
    "teammateAbsenceOpening",
)
CASE_LEVEL_COHORTS = ("roleExpansion",) + CONTROL_COHORTS + (
    "stableRole",
    "allEligible",
)
COHORT_ORDER = (
    "debut",
    "early1",
    "early2",
    "early3",
    "early4",
    "early5",
    "early1to5",
    "trueRookieAll",
    "sustainedOpeningStart",
    "injuryReturn",
    "absenceLength1",
    "absenceLength2to3",
    "absenceLength4to7",
    "absenceLength8plus",
    "returnH0",
    "returnH1",
    "returnH2",
    "returnH3",
    "returnH4",
    "returnH5",
    "roleExpansion",
    "roleContraction",
    "oneGameSpike",
    "overtimeTrigger",
    "hotShootingTrigger",
    "teammateAbsenceOpening",
    "stableRole",
    "allEligible",
)
COHORT_LABELS = {
    "debut": "true rookie with zero prior verified appearances",
    "early1": "true rookie with 1 prior verified appearance",
    "early2": "true rookie with 2 prior verified appearances",
    "early3": "true rookie with 3 prior verified appearances",
    "early4": "true rookie with 4 prior verified appearances",
    "early5": "true rookie with 5 prior verified appearances",
    "early1to5": "true rookie early buckets 1-5 combined",
    "trueRookieAll": "all true-rookie cases",
    "sustainedOpeningStart": (
        "analysis-only true-rookie subgroup: started at least 3 of the first "
        "5 verified played appearances"),
    "injuryReturn": "injury-return cases at horizons h0-h5",
    "absenceLength1": "injury return after 1 missed team game",
    "absenceLength2to3": "injury return after 2-3 missed team games",
    "absenceLength4to7": "injury return after 4-7 missed team games",
    "absenceLength8plus": "injury return after 8+ missed team games",
    "returnH0": "injury return game (h0)",
    "returnH1": "injury return horizon h1",
    "returnH2": "injury return horizon h2",
    "returnH3": "injury return horizon h3",
    "returnH4": "injury return horizon h4",
    "returnH5": "injury return horizon h5",
    "roleExpansion": "role expansion trigger cases",
    "roleContraction": "role contraction trigger cases",
    "oneGameSpike": "control: most recent played game was a one-game minutes spike",
    "overtimeTrigger": "control: trigger game had overtime",
    "hotShootingTrigger": "control: trigger game was a hot shooting game",
    "teammateAbsenceOpening": "control: high-minute teammate DNP in trigger game",
    "stableRole": "stable-role regression cohort",
    "allEligible": "all eligible cases",
}
OUTCOME_CATEGORY = {
    "authoritative_played": "authoritative",
    "provisional_played": "provisional",
    "verified_dnp": "dnp",
}

DEFAULT_DATA_ROOT = ROOT / "data/eval/20261230/online-role-updates"
DEFAULT_CASES = DEFAULT_DATA_ROOT / "cases/cases.jsonl.gz"
DEFAULT_OUTCOMES = DEFAULT_DATA_ROOT / "cases/outcomes.jsonl.gz"
DEFAULT_EPISODES = DEFAULT_DATA_ROOT / "cases/episodes.jsonl.gz"
DEFAULT_PREDICTIONS = DEFAULT_DATA_ROOT / "predictions/predictions.npz"
DEFAULT_FREEZE = (
    ROOT / "implementation/evaluation-run-20261230/online-role-updates/freeze.json"
)
DEFAULT_OUTPUT = DEFAULT_DATA_ROOT / "scorecard"
PLAN_PATH = (
    ROOT
    / "implementation/evaluation-run-20261230/online-role-updates/evaluation-plan.md"
)

UNAVAILABLE_TOKENS = (
    "unavailable",
    "missing",
    "error",
    "fail",
    "absent",
    "excluded",
    "none",
)


# ---------------------------------------------------------------------------
# Basic helpers


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def _display_path(path: Path) -> str:
    try:
        return str(Path(path).resolve().relative_to(ROOT.resolve()))
    except ValueError:
        return str(Path(path).resolve())


def _finite(value) -> bool:
    try:
        return value is not None and math.isfinite(float(value))
    except (TypeError, ValueError):
        return False


def _as_float(value):
    if value is None or isinstance(value, (bool, np.bool_)):
        return None
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return number if math.isfinite(number) else None


def _as_int(value):
    number = _as_float(value)
    if number is None or not number.is_integer():
        return None
    return int(number)


def _parse_datetime(value):
    if isinstance(value, datetime):
        parsed = value
    elif isinstance(value, date):
        parsed = datetime(value.year, value.month, value.day, tzinfo=timezone.utc)
    else:
        if value is None:
            return None
        text = str(value).strip()
        if not text:
            return None
        if text.endswith("Z"):
            text = text[:-1] + "+00:00"
        try:
            parsed = datetime.fromisoformat(text)
        except ValueError:
            return None
    if parsed.tzinfo is None:
        parsed = parsed.replace(tzinfo=timezone.utc)
    return parsed.astimezone(timezone.utc)


def _parse_date(value):
    if isinstance(value, datetime):
        return value.date()
    if isinstance(value, date):
        return value
    if value is None:
        return None
    text = str(value).strip()
    if len(text) < 10:
        return None
    try:
        return date.fromisoformat(text[:10])
    except ValueError:
        return None


def _date_str(value) -> str:
    parsed = _parse_date(value)
    return parsed.isoformat() if parsed is not None else ""


def _season_from_date(day: date) -> str:
    return str(day.year if day.month >= 9 else day.year - 1)


def _jsonable(value):
    if isinstance(value, dict):
        return {str(key): _jsonable(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(item) for item in value]
    if isinstance(value, np.ndarray):
        return _jsonable(value.tolist())
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating,)):
        value = float(value)
    if isinstance(value, (np.bool_,)):
        return bool(value)
    if isinstance(value, bool):
        return value
    if isinstance(value, float):
        return value if math.isfinite(value) else None
    if isinstance(value, (datetime, date)):
        return value.isoformat()
    if isinstance(value, Path):
        return str(value)
    return value


def write_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(_jsonable(payload), indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )


def _read_jsonl_gz(path: Path):
    with gzip.open(path, "rt", encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if line:
                yield json.loads(line)


def write_jsonl_gz(path: Path, rows) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "wb") as raw:
        with gzip.GzipFile(filename="", mode="wb", fileobj=raw, mtime=0) as gz:
            with io.TextIOWrapper(gz, encoding="utf-8", newline="\n") as text:
                for row in rows:
                    text.write(json.dumps(_jsonable(row), sort_keys=True) + "\n")


def _normalise_block(value) -> str:
    text = str(value or "").strip().casefold().replace(" ", "_").replace("-", "_")
    return BLOCK_ALIASES.get(text, text)


def _block_for_date(day: date | None) -> str:
    if day is None:
        return ""
    for block, (start, end) in BLOCK_WINDOWS.items():
        if date.fromisoformat(start) <= day <= date.fromisoformat(end):
            return block
    return ""


def _iso_weeks(target_dates) -> list[str]:
    keys = set()
    for value in target_dates:
        text = str(value)[:10]
        if len(text) != 10:
            continue
        try:
            keys.add(score.iso_week_key(text))
        except ValueError:
            continue
    return sorted(keys)


def _distinct_count(values) -> int:
    return len({str(value) for value in values})


def _distinct_list(values) -> list[str]:
    return sorted({str(value) for value in values if str(value)})


def _ratio(numerator, denominator):
    if numerator is None or denominator is None or denominator <= 0:
        return None
    return float(numerator) / float(denominator)


def _clean_list(values) -> list[str]:
    return sorted({str(value) for value in values if value not in (None, "")})


# ---------------------------------------------------------------------------
# Outcome classification (same contract as the Dec 16-29 grader)


def _outcome_state(outcome) -> tuple[float | None, float | None, str, str | None]:
    if not isinstance(outcome, dict):
        return None, None, "OUTCOME_RECORD_ABSENT", "OUTCOME_RECORD_ABSENT"
    actual = None
    scoring_error = None
    try:
        actual = mf.score_outcome(outcome, PRIMARY)
    except Exception as error:  # malformed line: explicit, never filled
        scoring_error = f"{type(error).__name__}: {error}"
    try:
        classification = mf.outcome_evidence(outcome, PRIMARY)
        summary = ge.evidence_summary(classification)
    except Exception as error:
        return (
            None,
            None,
            "classification_error",
            scoring_error or f"{type(error).__name__}: {error}",
        )
    result_state = str(summary.get("resultState") or "")
    reason = summary.get("reason") or summary.get("scoringReason")
    if actual is not None:
        minutes = outcome.get("minutes")
        minutes_value = float(minutes) if _finite(minutes) else None
        return float(actual), minutes_value, "authoritative_played", None
    if result_state == "verified_dnp":
        return None, None, "verified_dnp", reason
    if result_state == "verified_played":
        return None, None, "provisional_played", reason
    return None, None, result_state or "unavailable", scoring_error or reason


def _outcome_category(state: str) -> str:
    return OUTCOME_CATEGORY.get(str(state), "missing")


def _actual_opportunities(outcome, actual_fpts) -> dict[str, float]:
    values = {channel: math.nan for channel in OPPORTUNITY_CHANNELS}
    if actual_fpts is None or not isinstance(outcome, dict):
        return values
    box = outcome.get("boxScore")
    if not isinstance(box, dict):
        return values
    for channel in OPPORTUNITY_CHANNELS:
        number = _as_float(box.get(channel))
        if number is not None:
            values[channel] = number
    return values


def _opportunity_total(opp: dict[str, float]) -> float:
    fga = opp.get("fga")
    fta = opp.get("fta")
    ast = opp.get("ast")
    if fga is None or fta is None or ast is None:
        return math.nan
    if not (math.isfinite(fga) and math.isfinite(fta) and math.isfinite(ast)):
        return math.nan
    return float(fga + 0.44 * fta + ast)


def load_outcomes(path: Path) -> tuple[dict[str, dict], int]:
    records: dict[str, dict] = {}
    duplicates = 0
    for row in _read_jsonl_gz(path):
        if not isinstance(row, dict):
            continue
        outcome_id = row.get("outcomeId")
        if outcome_id is None:
            continue
        key = str(outcome_id)
        if key in records:
            duplicates += 1
        records[key] = row
    return records, duplicates


def load_cases(path: Path) -> list[dict]:
    cases = list(_read_jsonl_gz(path))
    seen = set()
    for row in cases:
        if not isinstance(row, dict):
            raise ValueError(f"non-object case row in {path}")
        case_id = str(row.get("caseId") or "")
        if not case_id:
            raise ValueError("case row without caseId")
        if case_id in seen:
            raise ValueError(f"duplicate caseId in prepared cases: {case_id}")
        seen.add(case_id)
    return cases


# ---------------------------------------------------------------------------
# Prediction classification and per-arm per-case metrics


def classify_forecast_row(present, valid_draws, status, basis) -> str:
    """Classify one forecast row into usable / fallback / unavailable.

    ``present`` is the raw prediction-row flag and is only true for usable
    forecasts in the current pipeline.  A present row whose status or basis
    contains "fallback" is classified as fallback for robustness; explicit
    unavailable/missing/error tokens and invalid draws are unavailable.
    """
    text = f"{status or ''} {basis or ''}".casefold()
    fallback = "fallback" in text
    unavailable = any(token in text for token in UNAVAILABLE_TOKENS)
    if present and valid_draws and not fallback and not unavailable:
        return "usable"
    if fallback and (present or valid_draws) and not unavailable:
        return "fallback"
    return "unavailable"


def compute_fpts_case_metrics(draws, actual) -> dict:
    """FPTS CRPS, median MAE, coverage/width and strict Brier metrics.

    Delegates to the shared December scorecard helper so formulas are
    identical (CRPS = mean absolute error minus the sorted-draw term, strict
    thresholds ``FPTS > threshold``, linear quantiles).
    """
    draws = np.asarray(draws, dtype=np.float64)
    actual = np.asarray(actual, dtype=np.float64)
    if draws.ndim != 2 or draws.shape[0] != actual.shape[0]:
        raise ValueError("draws must be (n_cases, n_draws) matching actual")
    if draws.shape[0] == 0:
        return {
            key: np.zeros(0, dtype=np.float64) for key in FPTS_FLAT_KEYS
        }
    return score.case_metrics_flat(draws, actual)["flat"]


def compute_minutes_case_metrics(draws, actual_minutes) -> dict:
    """Minutes median MAE, 50/80% coverage and width (Dec naming)."""
    draws = np.asarray(draws, dtype=np.float64)
    actual = np.asarray(actual_minutes, dtype=np.float64)
    if draws.ndim != 2 or draws.shape[0] != actual.shape[0]:
        raise ValueError("minutes draws must be (n_cases, n_draws)")
    if draws.shape[0] == 0:
        return {
            key: np.zeros(0, dtype=np.float64) for key in MINUTES_FLAT_KEYS
        }
    quantiles = np.quantile(draws, [0.10, 0.25, 0.50, 0.75, 0.90], axis=1)
    q10, q25, q50, q75, q90 = quantiles
    flat = {
        "minutesMedianMae": np.abs(q50 - actual),
        "minutesCoverage50": ((q25 <= actual) & (actual <= q75)).astype(float),
        "minutesCoverage80": ((q10 <= actual) & (actual <= q90)).astype(float),
        "minutesWidth50": q75 - q25,
        "minutesWidth80": q90 - q10,
    }
    invalid = ~np.isfinite(actual)
    if invalid.any():
        for values in flat.values():
            values[invalid] = np.nan
    return flat


def _empty_ogs(keys, n):
    return {key: np.full(n, np.nan, dtype=np.float64) for key in keys}


class ArmData:
    def __init__(self, n: int):
        self.n = n
        self.present = np.zeros(n, dtype=bool)
        self.usable = np.zeros(n, dtype=bool)
        self.fallback = np.zeros(n, dtype=bool)
        self.unavailable = np.ones(n, dtype=bool)
        self.invalid_draws = np.zeros(n, dtype=bool)
        self.status = np.full(n, "no_prediction_row", dtype=object)
        self.basis = np.full(n, "", dtype=object)
        self.fpts_flat = _empty_ogs(FPTS_FLAT_KEYS, n)
        self.minutes_flat = _empty_ogs(MINUTES_FLAT_KEYS, n)
        self.opp_flat = _empty_ogs(OPPORTUNITY_FLAT_KEYS, n)
        self.fpts_median = np.full(n, np.nan, dtype=np.float64)
        self.minutes_median = np.full(n, np.nan, dtype=np.float64)
        self.mean_opportunity = np.full(n, np.nan, dtype=np.float64)
        self.draw_count = None
        self.notes: list[str] = []


def _iter_chunks(indices: np.ndarray, size: int = 16384):
    for start in range(0, len(indices), size):
        yield indices[start:start + size]


def _vector_tokens(status, basis):
    fallback = np.zeros(len(status), dtype=bool)
    unavailable = np.zeros(len(status), dtype=bool)
    for idx, (st, ba) in enumerate(zip(status, basis)):
        text = f"{st or ''} {ba or ''}".casefold()
        fallback[idx] = "fallback" in text
        unavailable[idx] = any(token in text for token in UNAVAILABLE_TOKENS)
    return fallback, unavailable


def _process_arm(
    npz,
    arm: str,
    *,
    n_cases: int,
    mapped_ci: np.ndarray,
    actual_fpts: np.ndarray,
    actual_minutes: np.ndarray,
    actual_opp: dict[str, np.ndarray],
    authoritative: np.ndarray,
) -> ArmData:
    data = ArmData(n_cases)
    keys = set(npz.files)
    n_pred = len(mapped_ci)
    required = (
        f"{arm}_scoreDraws",
        f"{arm}_minutesDraws",
        f"{arm}_present",
        f"{arm}_status",
        f"{arm}_forecastBasis",
    )
    missing = [key for key in required if key not in keys]
    if missing:
        raise ValueError(f"predictions missing required arrays: {missing}")
    for key, label in (
        (f"{arm}_present", "present"),
        (f"{arm}_status", "status"),
        (f"{arm}_forecastBasis", "forecastBasis"),
    ):
        values = np.asarray(npz[key])
        if len(values) != n_pred:
            raise ValueError(
                f"{key} has {len(values)} rows but caseIds has {n_pred}"
            )
    present = np.asarray(npz[f"{arm}_present"], dtype=bool)
    status = np.asarray(npz[f"{arm}_status"]).astype(str)
    basis = np.asarray(npz[f"{arm}_forecastBasis"]).astype(str)
    fallback_token, unavailable_token = _vector_tokens(status, basis)
    mapped_mask = mapped_ci >= 0
    case_pos = mapped_ci[mapped_mask]

    # ---- minutes draws pass (needed for valid-draw flags and minute metrics)
    minutes_draws = np.asarray(npz[f"{arm}_minutesDraws"], dtype=np.float64)
    if minutes_draws.ndim != 2 or minutes_draws.shape[0] != n_pred:
        raise ValueError(
            f"{arm}_minutesDraws must be (N, D), got {minutes_draws.shape}"
        )
    if minutes_draws.shape[1] < 2:
        raise ValueError(f"{arm}_minutesDraws has too few draws")
    data.draw_count = int(minutes_draws.shape[1])
    minutes_finite = np.all(np.isfinite(minutes_draws), axis=1)
    prelim = present & minutes_finite & ~fallback_token & ~unavailable_token
    rows = np.flatnonzero(prelim & mapped_mask)
    for chunk in _iter_chunks(rows):
        ci = mapped_ci[chunk]
        values = minutes_draws[chunk]
        quantiles = np.quantile(
            values, [0.10, 0.25, 0.50, 0.75, 0.90], axis=1
        )
        q10, q25, q50, q75, q90 = quantiles
        data.minutes_median[ci] = q50
        actual = actual_minutes[ci]
        valid_actual = np.isfinite(actual)
        if valid_actual.any():
            target = ci[valid_actual]
            am = actual[valid_actual]
            data.minutes_flat["minutesMedianMae"][target] = np.abs(
                q50[valid_actual] - am
            )
            data.minutes_flat["minutesCoverage50"][target] = (
                (q25[valid_actual] <= am) & (am <= q75[valid_actual])
            ).astype(float)
            data.minutes_flat["minutesCoverage80"][target] = (
                (q10[valid_actual] <= am) & (am <= q90[valid_actual])
            ).astype(float)
            data.minutes_flat["minutesWidth50"][target] = (
                q75[valid_actual] - q25[valid_actual]
            )
            data.minutes_flat["minutesWidth80"][target] = (
                q90[valid_actual] - q10[valid_actual]
            )
        del values
    del minutes_draws

    # ---- score draws pass
    score_draws = np.asarray(npz[f"{arm}_scoreDraws"], dtype=np.float64)
    if score_draws.ndim != 2 or score_draws.shape[0] != n_pred:
        raise ValueError(
            f"{arm}_scoreDraws must be (N, D), got {score_draws.shape}"
        )
    if score_draws.shape[1] != data.draw_count:
        raise ValueError(
            f"{arm} score/minutes draw counts differ: "
            f"{score_draws.shape[1]} vs {data.draw_count}"
        )
    score_finite = np.all(np.isfinite(score_draws), axis=1)
    valid_draws = minutes_finite & score_finite
    bucket = np.full(n_pred, "unavailable", dtype=object)
    usable_row = present & valid_draws & ~fallback_token & ~unavailable_token
    fallback_row = (
        fallback_token & (present | valid_draws) & ~unavailable_token
    )
    bucket[usable_row] = "usable"
    bucket[fallback_row] = "fallback"

    # Map row-level flags and status to case rows.
    data.present[case_pos] = present[mapped_mask]
    data.status[case_pos] = status[mapped_mask]
    data.basis[case_pos] = basis[mapped_mask]
    data.usable[case_pos] = (bucket == "usable")[mapped_mask]
    data.fallback[case_pos] = (bucket == "fallback")[mapped_mask]
    data.unavailable[case_pos] = (bucket == "unavailable")[mapped_mask]
    data.invalid_draws[case_pos] = (present & ~valid_draws)[mapped_mask]

    rows = np.flatnonzero(usable_row & mapped_mask)
    for chunk in _iter_chunks(rows):
        ci = mapped_ci[chunk]
        values = score_draws[chunk]
        data.fpts_median[ci] = np.quantile(values, 0.5, axis=1)
        actual = actual_fpts[ci]
        valid_actual = np.isfinite(actual)
        if valid_actual.any():
            flat = compute_fpts_case_metrics(values[valid_actual], actual[valid_actual])
            target = ci[valid_actual]
            for key, metric_values in flat.items():
                data.fpts_flat[key][target] = metric_values
        del values
    del score_draws

    # ---- opportunity forecast summaries and error metrics
    mean_keys = {channel: f"{arm}_{channel}Mean" for channel in OPPORTUNITY_CHANNELS}
    median_keys = {
        channel: f"{arm}_{channel}Median" for channel in OPPORTUNITY_CHANNELS
    }
    missing_opportunity = []
    for channel in OPPORTUNITY_CHANNELS:
        if (mean_keys[channel] not in keys
                or median_keys[channel] not in keys):
            missing_opportunity.append(channel)
    if missing_opportunity:
        data.notes.append(
            f"{arm}: missing opportunity summary arrays for "
            f"{','.join(missing_opportunity)}"
        )
    if all(mean_keys[channel] in keys for channel in ("fga", "fta", "ast")):
        fga = np.asarray(npz[mean_keys["fga"]], dtype=np.float64)
        fta = np.asarray(npz[mean_keys["fta"]], dtype=np.float64)
        ast = np.asarray(npz[mean_keys["ast"]], dtype=np.float64)
        if not (len(fga) == len(fta) == len(ast) == n_pred):
            raise ValueError(f"{arm} opportunity mean arrays have wrong length")
        rows_m = np.flatnonzero(mapped_mask)
        total = fga[rows_m] + 0.44 * fta[rows_m] + ast[rows_m]
        data.mean_opportunity[mapped_ci[rows_m]] = total
    for channel in OPPORTUNITY_CHANNELS:
        key = median_keys[channel]
        if key not in keys:
            continue
        forecast_median = np.asarray(npz[key], dtype=np.float64)
        if len(forecast_median) != n_pred:
            raise ValueError(f"{key} has wrong length")
        rows_m = np.flatnonzero(usable_row & mapped_mask)
        if not len(rows_m):
            continue
        ci = mapped_ci[rows_m]
        actual = actual_opp[channel][ci]
        forecast = forecast_median[rows_m]
        ok = np.isfinite(actual) & np.isfinite(forecast)
        if not ok.any():
            continue
        target = ci[ok]
        error = np.abs(forecast[ok] - actual[ok])
        data.opp_flat[f"{channel}Mae"][target] = error
        minutes = actual_minutes[target]
        positive = minutes > 0
        if positive.any():
            data.opp_flat[f"{channel}PerMinuteMae"][target[positive]] = (
                error[positive] / minutes[positive]
            )
    return data


def process_predictions(state: dict, predictions_path: Path, warnings: list[str]) -> None:
    n_cases = state["n"]
    cases = state["cases"]
    case_index = {str(case["caseId"]): idx for idx, case in enumerate(cases)}
    with np.load(predictions_path, allow_pickle=False) as npz:
        keys = set(npz.files)
        if "caseIds" not in keys:
            raise ValueError("predictions npz missing caseIds")
        pred_case_ids = np.asarray(npz["caseIds"]).astype(str)
        if len(pred_case_ids) == 0:
            raise ValueError("predictions npz has no caseIds")
        if len(set(pred_case_ids.tolist())) != len(pred_case_ids):
            raise ValueError("predictions npz has duplicate caseIds")
        mapped_ci = np.asarray(
            [case_index.get(str(cid), -1) for cid in pred_case_ids],
            dtype=np.int64,
        )
        unmatched = int((mapped_ci < 0).sum())
        if unmatched:
            warnings.append(
                f"predictions contain {unmatched} caseIds not in prepared cases"
            )
        # Optional block array: always join block from prepared cases by caseId.
        block_mismatch = 0
        block_present = "block" in keys
        if block_present:
            pred_blocks = np.asarray(npz["block"]).astype(str)
            if len(pred_blocks) != len(pred_case_ids):
                raise ValueError("predictions block array length mismatch")
            mapped = mapped_ci >= 0
            if mapped.any():
                pred_norm = np.asarray(
                    [_normalise_block(value) for value in pred_blocks[mapped]]
                )
                case_norm = state["blocks"][mapped_ci[mapped]]
                block_mismatch = int((pred_norm != case_norm).sum())
                if block_mismatch:
                    warnings.append(
                        f"predictions block disagrees with cases for "
                        f"{block_mismatch} rows; case block is authoritative"
                    )
        else:
            warnings.append(
                "predictions npz lacks block array; joined block from cases by caseId"
            )
        arm_data: dict[str, ArmData] = {}
        draw_counts = {}
        for arm in ARMS:
            data = _process_arm(
                npz,
                arm,
                n_cases=n_cases,
                mapped_ci=mapped_ci,
                actual_fpts=state["actual_fpts"],
                actual_minutes=state["actual_minutes"],
                actual_opp=state["actual_opp"],
                authoritative=state["authoritative"],
            )
            arm_data[arm] = data
            draw_counts[arm] = data.draw_count
            warnings.extend(data.notes)
        if len(set(draw_counts.values())) != 1:
            warnings.append(
                f"arms use different draw counts: {draw_counts}"
            )
        draw_count = next(iter(draw_counts.values()))
        if draw_count != DRAW_COUNT:
            warnings.append(
                f"predictions use {draw_count} draws per arm; the frozen plan "
                f"specifies {DRAW_COUNT}"
            )
    all_usable = np.ones(n_cases, dtype=bool)
    for arm in ARMS:
        all_usable &= arm_data[arm].usable
    common_mask = (
        state["eligible"]
        & state["authoritative"]
        & np.isfinite(state["actual_fpts"])
        & np.isfinite(state["actual_minutes"])
        & all_usable
    )
    state["arm_data"] = arm_data
    state["common_mask"] = common_mask
    state["prediction_info"] = {
        "path": _display_path(predictions_path),
        "sha256": sha256_file(predictions_path),
        "bytes": predictions_path.stat().st_size,
        "rows": int(len(pred_case_ids)),
        "mappedRows": int((mapped_ci >= 0).sum()),
        "unmatchedRows": unmatched,
        "blockArrayPresent": bool(block_present),
        "blockMismatchRows": block_mismatch,
        "drawCount": int(draw_count),
        "drawCountByArm": {arm: int(value) for arm, value in draw_counts.items()},
        "arms": list(ARMS),
    }


# ---------------------------------------------------------------------------
# Case attributes, eligibility and cohorts


def _normalise_absence_bucket(value):
    if value is None:
        return None
    if isinstance(value, (int, float, np.integer, np.floating)) and not isinstance(
        value, (bool, np.bool_)
    ):
        number = int(value)
        if number <= 1:
            return "1"
        if number <= 3:
            return "2-3"
        if number <= 7:
            return "4-7"
        return "8+"
    text = str(value).strip().casefold()
    for old, new in (("–", "-"), ("—", "-"), ("_", "-"), (" ", "")):
        text = text.replace(old, new)
    if text in {"1", "1game", "1games", "one"}:
        return "1"
    if text in {"2-3", "2to3", "23", "2", "3"}:
        return "2-3"
    if text in {"4-7", "4to7", "47", "4", "5", "6", "7"}:
        return "4-7"
    if text in {"8+", "8plus", "8or more", "8ormore", "8", "9", "10+"}:
        return "8+"
    if "2" in text and "3" in text:
        return "2-3"
    if "4" in text and "7" in text:
        return "4-7"
    if "8" in text:
        return "8+"
    return None


def _role_direction(case) -> str:
    value = str(case.get("roleDirection") or "").strip().casefold()
    if value in {"expansion", "expand", "expanded", "up"} or "expan" in value:
        return "expansion"
    if value in {"contraction", "contract", "contracted", "down"} or "contract" in value:
        return "contraction"
    return ""


def _role_trigger_types(case) -> list[str]:
    raw = case.get("roleTriggerTypes")
    if raw is None:
        raw = case.get("roleTriggerType")
    if raw is None:
        return []
    if isinstance(raw, str):
        raw = [raw]
    if not isinstance(raw, (list, tuple, set)):
        return []
    return [str(item).strip().casefold() for item in raw if item is not None]


def role_channels_for_types(types: list[str], direction: str | None) -> list[str] | None:
    """Trigger channels for a role event (minutes vs opportunity).

    Returns ``None`` when no trigger types are available so callers can fall
    back to both channels.  For expansion events only up-triggers count and
    for contraction events only down-triggers count; ``starter_change`` maps
    to the minutes channel.
    """
    if not types:
        return None
    minute = False
    opportunity = False
    for raw in types:
        text = str(raw).casefold()
        is_up = "up" in text or "expan" in text
        is_down = "down" in text or "contract" in text
        if direction == "expansion" and not is_up and is_down:
            continue
        if direction == "contraction" and not is_down and is_up:
            continue
        if "opportunity" in text:
            opportunity = True
        elif "minute" in text or "starter" in text:
            minute = True
        elif is_up or is_down:
            minute = True
    channels = []
    if minute:
        channels.append("minutes")
    if opportunity:
        channels.append("opportunity")
    return channels or None


def build_case_state(
    cases: list[dict],
    outcomes: dict[str, dict],
    outcome_cache: dict[str, tuple],
    warnings: list[str],
) -> dict:
    n = len(cases)
    case_ids = np.asarray([str(case.get("caseId")) for case in cases], dtype=str)
    outcome_ids = np.asarray(
        [str(case.get("outcomeId") or "") for case in cases], dtype=str
    )
    target_dates = np.asarray(
        [_date_str(case.get("targetDate")) for case in cases], dtype=str
    )
    origins = np.asarray([str(case.get("origin") or "") for case in cases], dtype=str)
    player_ids = np.asarray(
        [str(case.get("playerId") or "") for case in cases], dtype=str
    )
    game_ids = np.asarray(
        [str(case.get("gameId") or "") for case in cases], dtype=str
    )
    weights = np.empty(n, dtype=np.float64)
    lead_offsets = np.full(n, -1, dtype=np.int64)
    blocks = np.empty(n, dtype=object)
    eligible = np.zeros(n, dtype=bool)
    eligibility_reasons: list[list[str]] = []
    target_parsed: list[date | None] = []
    origin_parsed: list[datetime | None] = []
    non_noon_origins = 0
    default_weight_cases = 0
    for index, case in enumerate(cases):
        day = _parse_date(case.get("targetDate"))
        origin = _parse_datetime(case.get("origin"))
        target_parsed.append(day)
        origin_parsed.append(origin)
        block = _normalise_block(case.get("block"))
        if not block and day is not None:
            block = _block_for_date(day)
        blocks[index] = block
        reasons: list[str] = []
        if block not in BLOCKS:
            reasons.append("block_not_scored")
        if day is None:
            reasons.append("invalid_target_date")
        elif block in BLOCK_WINDOWS:
            start = date.fromisoformat(BLOCK_WINDOWS[block][0])
            end = date.fromisoformat(BLOCK_WINDOWS[block][1])
            if not (start <= day <= end):
                reasons.append("target_outside_block_window")
        if origin is None:
            reasons.append("invalid_origin")
        elif day is not None:
            if origin.date() >= day:
                reasons.append("origin_not_strictly_before_target")
            derived_lead = (day - origin.date()).days
            field_lead = _as_int(case.get("leadOffsetDays"))
            if derived_lead not in LEAD_OFFSETS:
                reasons.append("origin_not_lead_offset")
            if field_lead is not None and field_lead != derived_lead:
                reasons.append("leadOffsetMismatch")
            if derived_lead in LEAD_OFFSETS:
                lead_offsets[index] = derived_lead
            if not (origin.hour == 12 and origin.minute == 0 and origin.second == 0):
                non_noon_origins += 1
        if not reasons and lead_offsets[index] not in LEAD_OFFSETS:
            lead = _as_int(case.get("leadOffsetDays"))
            if lead in LEAD_OFFSETS:
                lead_offsets[index] = lead
            else:
                reasons.append("origin_not_lead_offset")
        value = _as_float(case.get("caseWeight"))
        if value is None or value <= 0:
            default_weight_cases += 1
            value = DEFAULT_CASE_WEIGHT
        weights[index] = value
        eligibility_reasons.append(reasons)
        eligible[index] = not reasons
    if non_noon_origins:
        warnings.append(
            f"{non_noon_origins} origins are not at 12:00:00 UTC; the frozen "
            "plan fixes noon-UTC lead origins"
        )
    if default_weight_cases:
        warnings.append(
            f"{default_weight_cases} cases lacked a usable caseWeight; "
            f"defaulted to {DEFAULT_CASE_WEIGHT:.6f}"
        )

    # Outcome state for every case (cached per outcomeId).
    actual_fpts = np.full(n, np.nan, dtype=np.float64)
    actual_minutes = np.full(n, np.nan, dtype=np.float64)
    outcome_state = np.empty(n, dtype=object)
    outcome_reason = np.empty(n, dtype=object)
    outcome_category = np.empty(n, dtype=object)
    actual_opp = {
        channel: np.full(n, np.nan, dtype=np.float64)
        for channel in OPPORTUNITY_CHANNELS
    }
    for index, case in enumerate(cases):
        outcome_id = str(case.get("outcomeId") or "")
        cached = outcome_cache.get(outcome_id)
        if cached is None:
            outcome = outcomes.get(outcome_id)
            actual, minutes, state_name, reason = _outcome_state(outcome)
            opp = _actual_opportunities(outcome, actual)
            cached = (actual, minutes, state_name, reason, opp)
            outcome_cache[outcome_id] = cached
        actual, minutes, state_name, reason, opp = cached
        outcome_state[index] = state_name
        outcome_reason[index] = reason or ""
        outcome_category[index] = _outcome_category(state_name)
        if actual is not None:
            actual_fpts[index] = float(actual)
        if minutes is not None:
            actual_minutes[index] = float(minutes)
        for channel in OPPORTUNITY_CHANNELS:
            actual_opp[channel][index] = opp.get(channel, math.nan)
    authoritative = np.isfinite(actual_fpts)
    provisional = outcome_state == "provisional_played"
    verified_dnp = outcome_state == "verified_dnp"
    missing = ~(authoritative | provisional | verified_dnp)

    # Case attributes and cohort labels.
    true_rookie = np.zeros(n, dtype=bool)
    prior = np.full(n, -1, dtype=np.int64)
    early_bucket = np.full(n, -1, dtype=np.int64)
    debut = np.zeros(n, dtype=bool)
    early_rookie = np.zeros(n, dtype=bool)
    injury_return = np.zeros(n, dtype=bool)
    return_horizon = np.full(n, -1, dtype=np.int64)
    absence_episode = np.full(n, "", dtype=object)
    absence_bucket = np.full(n, "", dtype=object)
    role_direction = np.full(n, "", dtype=object)
    role_fc_idx = np.full(n, -1, dtype=np.int64)
    role_trigger_date = np.full(n, "", dtype=object)
    role_trigger_types: list[list[str]] = [[] for _ in range(n)]
    role_change = np.zeros(n, dtype=bool)
    one_game_spike = np.zeros(n, dtype=bool)
    overtime_trigger = np.zeros(n, dtype=bool)
    hot_shooting_trigger = np.zeros(n, dtype=bool)
    teammate_absence_opening = np.zeros(n, dtype=bool)
    sustained_opening = np.zeros(n, dtype=bool)
    stable_role = np.zeros(n, dtype=bool)
    trailing_min = np.full(n, np.nan, dtype=np.float64)
    trailing_opp = np.full(n, np.nan, dtype=np.float64)
    role_trailing_min = np.full(n, np.nan, dtype=np.float64)
    role_trailing_opp = np.full(n, np.nan, dtype=np.float64)
    control_trailing_min = np.full(n, np.nan, dtype=np.float64)
    control_trailing_opp = np.full(n, np.nan, dtype=np.float64)
    seasons = np.empty(n, dtype=object)
    rookie_seasons = np.empty(n, dtype=object)
    first_season_values = np.empty(n, dtype=object)
    for index, case in enumerate(cases):
        true_rookie[index] = case.get("trueRookie") is True
        prior_value = _as_int(case.get("priorVerifiedAppearances"))
        if prior_value is not None and prior_value >= 0:
            prior[index] = prior_value
        bucket_value = _as_int(case.get("earlyBucket"))
        if bucket_value is None:
            bucket_value = _as_int(case.get("earlyBucket"))  # explicit alias
        if bucket_value is not None:
            early_bucket[index] = bucket_value
        elif true_rookie[index] and prior[index] >= 0:
            early_bucket[index] = prior[index] if prior[index] <= 5 else -1
        debut[index] = bool(
            true_rookie[index]
            and (
                early_bucket[index] == 0
                or prior[index] == 0
                or bool(case.get("debut"))
            )
        )
        early_rookie[index] = bool(
            case.get("earlyRookie")
            if "earlyRookie" in case
            else (true_rookie[index] and 0 <= prior[index] <= 5)
        )
        horizon_value = _as_int(case.get("returnHorizon"))
        if horizon_value is not None and 0 <= horizon_value <= 5:
            return_horizon[index] = horizon_value
        if "injuryReturn" in case:
            injury_return[index] = bool(case.get("injuryReturn"))
        else:
            injury_return[index] = return_horizon[index] >= 0
        absence_episode[index] = str(case.get("absenceEpisodeId") or "")
        bucket = _normalise_absence_bucket(case.get("absenceLengthBucket"))
        if bucket is None:
            bucket = _normalise_absence_bucket(case.get("absenceLengthGames"))
        absence_bucket[index] = bucket or ""
        direction = _role_direction(case)
        role_direction[index] = direction
        forecast_index = _as_int(case.get("roleForecastIndex"))
        if forecast_index is not None and 1 <= forecast_index <= 5:
            role_fc_idx[index] = forecast_index
        role_trigger_date[index] = _date_str(case.get("roleTriggerDate"))
        types = _role_trigger_types(case)
        role_trigger_types[index] = types
        if "roleChange" in case:
            role_change[index] = bool(case.get("roleChange"))
        else:
            role_change[index] = bool(direction or role_fc_idx[index] >= 0)
        one_game_spike[index] = bool(case.get("oneGameSpike"))
        overtime_trigger[index] = bool(case.get("overtimeTrigger"))
        hot_shooting_trigger[index] = bool(case.get("hotShootingTrigger"))
        teammate_absence_opening[index] = bool(
            case.get("teammateAbsenceOpening")
        )
        sustained_opening[index] = bool(case.get("sustainedOpeningStart"))
        if case.get("stableRole") is not None:
            stable_role[index] = bool(case.get("stableRole"))
        else:
            stable_role[index] = bool(
                not early_rookie[index]
                and not injury_return[index]
                and not role_change[index]
                and not one_game_spike[index]
            )
        trailing_min[index] = _as_float(case.get("trailingMinutesMean")) or np.nan
        trailing_opp[index] = _as_float(case.get("trailingOpportunityMean")) or np.nan
        role_trailing_min[index] = (
            _as_float(case.get("roleTrailingMinutesMean")) or np.nan
        )
        role_trailing_opp[index] = (
            _as_float(case.get("roleTrailingOpportunityMean")) or np.nan
        )
        control_trailing_min[index] = (
            _as_float(case.get("controlTrailingMinutesMean")) or np.nan
        )
        control_trailing_opp[index] = (
            _as_float(case.get("controlTrailingOpportunityMean")) or np.nan
        )
        season_value = case.get("season")
        if season_value in (None, ""):
            day = target_parsed[index]
            season_value = _season_from_date(day) if day is not None else ""
        seasons[index] = str(season_value)
        first_season = _as_int(case.get("firstSeasonYear"))
        first_season_values[index] = (
            str(first_season) if first_season is not None else ""
        )
        rookie_seasons[index] = (
            str(first_season)
            if first_season is not None
            else str(season_value)
        )
    # Replace NaN via explicit finite checks (the `or` idiom above treats 0.0
    # as falsy, so re-read the fields for zero-valued baselines).
    for index, case in enumerate(cases):
        for target, field in (
            (trailing_min, "trailingMinutesMean"),
            (trailing_opp, "trailingOpportunityMean"),
            (role_trailing_min, "roleTrailingMinutesMean"),
            (role_trailing_opp, "roleTrailingOpportunityMean"),
            (control_trailing_min, "controlTrailingMinutesMean"),
            (control_trailing_opp, "controlTrailingOpportunityMean"),
        ):
            value = _as_float(case.get(field))
            if value is not None:
                target[index] = value

    actual_opp_total = np.full(n, np.nan, dtype=np.float64)
    for index in range(n):
        if authoritative[index]:
            fga = actual_opp["fga"][index]
            fta = actual_opp["fta"][index]
            ast = actual_opp["ast"][index]
            if math.isfinite(fga) and math.isfinite(fta) and math.isfinite(ast):
                actual_opp_total[index] = fga + 0.44 * fta + ast

    state = {
        "cases": cases,
        "n": n,
        "case_ids": case_ids,
        "outcome_ids": outcome_ids,
        "target_dates": target_dates,
        "origins": origins,
        "player_ids": player_ids,
        "game_ids": game_ids,
        "weights": weights,
        "lead_offsets": lead_offsets,
        "blocks": blocks,
        "eligible": eligible,
        "eligibility_reasons": eligibility_reasons,
        "target_parsed": target_parsed,
        "origin_parsed": origin_parsed,
        "outcome_state": outcome_state,
        "outcome_reason": outcome_reason,
        "outcome_category": outcome_category,
        "actual_fpts": actual_fpts,
        "actual_minutes": actual_minutes,
        "actual_opp": actual_opp,
        "actual_opp_total": actual_opp_total,
        "authoritative": authoritative,
        "provisional": provisional,
        "verified_dnp": verified_dnp,
        "missing": missing,
        "seasons": seasons,
        "rookie_seasons": rookie_seasons,
        "first_season_values": first_season_values,
    }
    attrs = {
        "true_rookie": true_rookie,
        "prior": prior,
        "early_bucket": early_bucket,
        "debut": debut,
        "early_rookie": early_rookie,
        "injury_return": injury_return,
        "return_horizon": return_horizon,
        "absence_episode": absence_episode,
        "absence_bucket": absence_bucket,
        "role_direction": role_direction,
        "role_fc_idx": role_fc_idx,
        "role_trigger_date": role_trigger_date,
        "role_trigger_types": role_trigger_types,
        "role_change": role_change,
        "one_game_spike": one_game_spike,
        "overtime_trigger": overtime_trigger,
        "hot_shooting_trigger": hot_shooting_trigger,
        "teammate_absence_opening": teammate_absence_opening,
        "sustained_opening": sustained_opening,
        "stable_role": stable_role,
        "trailing_min": trailing_min,
        "trailing_opp": trailing_opp,
        "role_trailing_min": role_trailing_min,
        "role_trailing_opp": role_trailing_opp,
        "control_trailing_min": control_trailing_min,
        "control_trailing_opp": control_trailing_opp,
    }
    state["attrs"] = attrs
    state["cohort_masks"] = build_cohort_masks(state)
    state["debut_target_dates"] = _debut_target_dates(state)
    state["return_dates"] = _return_dates(state)
    state["outcomes_by_player"] = _outcomes_by_player(outcomes)
    state["outcome_cache"] = outcome_cache
    state["outcomes"] = outcomes
    return state


def build_cohort_masks(state: dict) -> dict[str, np.ndarray]:
    attrs = state["attrs"]
    eligible = state["eligible"]
    masks = {
        "debut": eligible & attrs["true_rookie"] & attrs["early_bucket"].__eq__(0),
        "early1": eligible & attrs["true_rookie"] & attrs["early_bucket"].__eq__(1),
        "early2": eligible & attrs["true_rookie"] & attrs["early_bucket"].__eq__(2),
        "early3": eligible & attrs["true_rookie"] & attrs["early_bucket"].__eq__(3),
        "early4": eligible & attrs["true_rookie"] & attrs["early_bucket"].__eq__(4),
        "early5": eligible & attrs["true_rookie"] & attrs["early_bucket"].__eq__(5),
        "early1to5": eligible
        & attrs["true_rookie"]
        & np.isin(attrs["early_bucket"], [1, 2, 3, 4, 5]),
        "trueRookieAll": eligible & attrs["true_rookie"],
        "sustainedOpeningStart": eligible
        & attrs["true_rookie"]
        & attrs["sustained_opening"],
        "injuryReturn": eligible & attrs["injury_return"],
        "absenceLength1": eligible
        & attrs["injury_return"]
        & (attrs["absence_bucket"] == "1"),
        "absenceLength2to3": eligible
        & attrs["injury_return"]
        & (attrs["absence_bucket"] == "2-3"),
        "absenceLength4to7": eligible
        & attrs["injury_return"]
        & (attrs["absence_bucket"] == "4-7"),
        "absenceLength8plus": eligible
        & attrs["injury_return"]
        & (attrs["absence_bucket"] == "8+"),
        "roleExpansion": eligible & (attrs["role_direction"] == "expansion"),
        "roleContraction": eligible & (attrs["role_direction"] == "contraction"),
        "oneGameSpike": eligible & attrs["one_game_spike"],
        "overtimeTrigger": eligible & attrs["overtime_trigger"],
        "hotShootingTrigger": eligible & attrs["hot_shooting_trigger"],
        "teammateAbsenceOpening": eligible & attrs["teammate_absence_opening"],
        "stableRole": eligible & attrs["stable_role"],
        "allEligible": eligible,
    }
    for horizon in range(6):
        masks[f"returnH{horizon}"] = (
            eligible
            & attrs["injury_return"]
            & (attrs["return_horizon"] == horizon)
        )
    # Debut is additionally true only for true rookies; early_bucket 0 is
    # reserved for debut in the prepared-case contract.
    masks["debut"] = eligible & attrs["true_rookie"] & attrs["debut"]
    return {name: masks[name] for name in COHORT_ORDER}


def _debut_target_dates(state: dict) -> dict[str, str]:
    dates: dict[str, str] = {}
    attrs = state["attrs"]
    for index in np.flatnonzero(
        state["eligible"]
        & attrs["true_rookie"]
        & attrs["debut"]
        & (state["lead_offsets"] == PRIMARY_LEAD_OFFSET)
    ):
        player = str(state["player_ids"][index])
        day = str(state["target_dates"][index])
        if player and day and (player not in dates or day < dates[player]):
            dates[player] = day
    # Fallback to the earliest true-rookie target for players without a
    # scored debut (for example when their debut fell in the warm-up block).
    for index in np.flatnonzero(
        state["eligible"]
        & attrs["true_rookie"]
        & (state["lead_offsets"] == PRIMARY_LEAD_OFFSET)
    ):
        player = str(state["player_ids"][index])
        day = str(state["target_dates"][index])
        if player and day and (player not in dates or day < dates[player]):
            dates[player] = day
    return dates


def _return_dates(state: dict) -> dict[str, str]:
    dates: dict[str, str] = {}
    attrs = state["attrs"]
    for index in np.flatnonzero(
        state["eligible"]
        & attrs["injury_return"]
        & (attrs["return_horizon"] == 0)
        & (state["lead_offsets"] == PRIMARY_LEAD_OFFSET)
    ):
        episode = str(attrs["absence_episode"][index]) or (
            f"{state['player_ids'][index]}|{state['game_ids'][index]}"
        )
        day = str(state["target_dates"][index])
        if day and (episode not in dates or day < dates[episode]):
            dates[episode] = day
    return dates


def _outcomes_by_player(outcomes: dict[str, dict]) -> dict[str, list[tuple]]:
    index: dict[str, list[tuple]] = defaultdict(list)
    for outcome_id, row in outcomes.items():
        if not isinstance(row, dict):
            continue
        player = str(row.get("playerId") or "")
        if not player:
            continue
        day = _date_str(row.get("targetDate"))
        if not day:
            continue
        season = row.get("season")
        if season in (None, ""):
            season = _season_from_date(date.fromisoformat(day))
        index[player].append(
            (day, str(row.get("gameId") or ""), str(outcome_id), str(season))
        )
    for player, rows in index.items():
        rows.sort(key=lambda item: (item[0], item[1], item[2]))
    return dict(index)


def role_episode_key(state: dict, index: int) -> str:
    case = state["cases"][index]
    for key in ("roleEpisodeId", "episodeId", "roleTriggerEpisodeId"):
        value = case.get(key)
        if value not in (None, ""):
            return str(value)
    return (
        f"{state['player_ids'][index]}|"
        f"{state['attrs']['role_trigger_date'][index]}|"
        f"{state['attrs']['role_direction'][index]}"
    )


def return_episode_key(state: dict, index: int) -> str:
    episode = str(state["attrs"]["absence_episode"][index])
    if episode:
        return episode
    return (
        f"{state['player_ids'][index]}|"
        f"{state['attrs']['return_horizon'][index]}|"
        f"{state['target_dates'][index]}"
    )


def role_baselines(state: dict, index: int) -> tuple[float, float]:
    attrs = state["attrs"]
    minutes = attrs["role_trailing_min"][index]
    opportunity = attrs["role_trailing_opp"][index]
    if not math.isfinite(minutes):
        minutes = attrs["trailing_min"][index]
    if not math.isfinite(opportunity):
        opportunity = attrs["trailing_opp"][index]
    return float(minutes), float(opportunity)


def primary_baselines(state: dict, index: int) -> tuple[float, float]:
    attrs = state["attrs"]
    minutes = attrs["trailing_min"][index]
    opportunity = attrs["trailing_opp"][index]
    if not math.isfinite(minutes):
        minutes = attrs["control_trailing_min"][index]
    if not math.isfinite(opportunity):
        opportunity = attrs["control_trailing_opp"][index]
    return float(minutes), float(opportunity)


# ---------------------------------------------------------------------------
# Aggregation and bootstrap helpers


def counts_for_mask(mask: np.ndarray, state: dict) -> dict:
    mask = np.asarray(mask, dtype=bool)
    n = int(mask.sum())
    if n == 0:
        return {
            "cases": 0,
            "weightSum": 0.0,
            "distinctOutcomes": 0,
            "isoWeeks": 0,
            "weekKeys": [],
            "seasons": [],
            "seasonsCount": 0,
            "rookieSeasons": [],
            "rookieSeasonsCount": 0,
        }
    outcome_ids = state["outcome_ids"][mask]
    target_dates = state["target_dates"][mask]
    weeks = _iso_weeks(target_dates)
    seasons = _clean_list(state["seasons"][mask])
    rookie_seasons = _clean_list(state["rookie_seasons"][mask])
    return {
        "cases": n,
        "weightSum": float(state["weights"][mask].sum()),
        "distinctOutcomes": _distinct_count(outcome_ids),
        "isoWeeks": len(weeks),
        "weekKeys": weeks,
        "seasons": seasons,
        "seasonsCount": len(seasons),
        "rookieSeasons": rookie_seasons,
        "rookieSeasonsCount": len(rookie_seasons),
    }


def _weighted_mean(values, weights, mask) -> float | None:
    mask = np.asarray(mask, dtype=bool)
    if not mask.any():
        return None
    vals = np.asarray(values, dtype=np.float64)[mask]
    w = np.asarray(weights, dtype=np.float64)[mask]
    good = np.isfinite(vals)
    if not good.any():
        return None
    vals = vals[good]
    w = w[good]
    total = float(w.sum())
    if total <= 0:
        return None
    return float((w * vals).sum() / total)


def opportunity_payload(mask: np.ndarray, arm_data: ArmData, state: dict) -> dict:
    weights = state["weights"]
    count_mask = np.asarray(mask, dtype=bool).copy()
    for channel in OPPORTUNITY_CHANNELS:
        count_mask &= np.isfinite(arm_data.opp_flat[f"{channel}Mae"])
    per_minute_mask = np.asarray(mask, dtype=bool).copy()
    per_minute_mask &= (
        np.isfinite(state["actual_minutes"]) & (state["actual_minutes"] > 0)
    )
    for channel in OPPORTUNITY_CHANNELS:
        per_minute_mask &= np.isfinite(
            arm_data.opp_flat[f"{channel}PerMinuteMae"]
        )
    count_values = {}
    per_minute_values = {}
    if count_mask.any():
        total = float(weights[count_mask].sum())
        for channel in OPPORTUNITY_CHANNELS:
            count_values[channel] = float(
                (weights[count_mask] * arm_data.opp_flat[f"{channel}Mae"][count_mask]).sum()
                / total
            )
    if per_minute_mask.any():
        total = float(weights[per_minute_mask].sum())
        for channel in OPPORTUNITY_CHANNELS:
            per_minute_values[channel] = float(
                (
                    weights[per_minute_mask]
                    * arm_data.opp_flat[f"{channel}PerMinuteMae"][per_minute_mask]
                ).sum()
                / total
            )
    return {
        "channels": list(OPPORTUNITY_CHANNELS),
        "medianAbsoluteError": {
            channel: count_values.get(channel) for channel in OPPORTUNITY_CHANNELS
        },
        "perMinuteAbsoluteError": {
            channel: per_minute_values.get(channel)
            for channel in ("fga", "fg3a", "fta", "ast")
        },
        "countCases": int(count_mask.sum()),
        "countWeightSum": float(weights[count_mask].sum()),
        "perMinuteCases": int(per_minute_mask.sum()),
        "perMinuteWeightSum": float(weights[per_minute_mask].sum()),
        "perMinuteDenominator": "verified positive actual minutes",
        "perMinuteDefinition": (
            "weighted mean of |forecast median opportunity - actual opportunity| "
            "/ actual verified minutes over common matched cases with actual minutes > 0"
        ),
    }


def arm_metric_payload(mask: np.ndarray, arm: str, state: dict) -> dict:
    arm_data = state["arm_data"][arm]
    counts = counts_for_mask(mask, state)
    weights = state["weights"]
    fpts = {
        key: _weighted_mean(arm_data.fpts_flat[key], weights, mask)
        for key in FPTS_FLAT_KEYS
    }
    minutes = {
        key: _weighted_mean(arm_data.minutes_flat[key], weights, mask)
        for key in MINUTES_FLAT_KEYS
    }
    return {
        "counts": counts,
        "fpts": fpts,
        "minutes": minutes,
        "opportunity": opportunity_payload(mask, arm_data, state),
    }


def _arm_pair_arrays(arm_data: ArmData) -> dict[str, np.ndarray]:
    arrays = dict(arm_data.fpts_flat)
    arrays.update(arm_data.minutes_flat)
    return arrays


def make_week_design(
    target_dates,
    *,
    replicates: int = BOOTSTRAP_REPLICATES,
    seed: int = BOOTSTRAP_SEED,
) -> dict:
    week_keys = [score.iso_week_key(str(value)[:10]) for value in target_dates]
    weeks = sorted(set(week_keys))
    week_index = {week: idx for idx, week in enumerate(weeks)}
    indices = np.asarray([week_index[key] for key in week_keys], dtype=np.int64)
    if not weeks:
        draws = np.zeros((replicates, 0), dtype=np.int64)
    else:
        rng = np.random.default_rng(seed)
        draws = rng.integers(0, len(weeks), size=(replicates, len(weeks)))
    return {
        "weeks": weeks,
        "indices": indices,
        "draws": draws,
        "seed": int(seed),
        "replicates": int(replicates),
    }


def make_player_design(
    player_ids,
    *,
    replicates: int = BOOTSTRAP_REPLICATES,
    seed: int = BOOTSTRAP_SEED,
) -> dict:
    players = sorted({str(value) for value in player_ids})
    player_index = {player: idx for idx, player in enumerate(players)}
    indices = np.asarray([player_index[str(value)] for value in player_ids], dtype=np.int64)
    if not players:
        counts = np.zeros((replicates, 0), dtype=np.float64)
    else:
        rng = np.random.default_rng(seed)
        draws = rng.integers(0, len(players), size=(replicates, len(players)))
        counts = np.zeros((replicates, len(players)), dtype=np.float64)
        rows = np.repeat(np.arange(replicates), len(players))
        np.add.at(counts, (rows, draws.ravel()), 1.0)
    return {
        "players": players,
        "indices": indices,
        "counts": counts,
        "seed": int(seed),
        "replicates": int(replicates),
    }


def _bootstrap_result(
    names: list[str],
    point: np.ndarray,
    boot: np.ndarray,
) -> dict:
    lower = np.percentile(boot, 2.5, axis=0)
    upper = np.percentile(boot, 97.5, axis=0)
    one_sided = np.percentile(boot, 95.0, axis=0)
    return {
        name: {
            "point": float(point[idx]),
            "lower95": float(lower[idx]),
            "upper95": float(upper[idx]),
            "upperOneSided95": float(one_sided[idx]),
        }
        for idx, name in enumerate(names)
    }


def bootstrap_week_from_design(diff_matrix, weights, design: dict) -> dict:
    diff_matrix = np.asarray(diff_matrix, dtype=np.float64)
    weights = np.asarray(weights, dtype=np.float64)
    n_weeks = len(design["weeks"])
    n_metrics = diff_matrix.shape[1]
    names = design.get("names", [])
    total_weight = float(weights.sum())
    if n_weeks == 0 or n_metrics == 0 or total_weight <= 0:
        return {
            "seed": design["seed"],
            "replicates": design["replicates"],
            "blocks": n_weeks,
            "metrics": {},
        }
    weighted = diff_matrix * weights[:, None]
    week_sums = np.zeros((n_weeks, n_metrics), dtype=np.float64)
    np.add.at(week_sums, design["indices"], weighted)
    week_weights = np.bincount(
        design["indices"], weights=weights, minlength=n_weeks
    )
    draws = design["draws"]
    sampled = week_sums[draws].sum(axis=1)
    sampled_weights = week_weights[draws].sum(axis=1)
    with np.errstate(divide="ignore", invalid="ignore"):
        boot = sampled / sampled_weights[:, None]
    point = weighted.sum(axis=0) / total_weight
    return {
        "seed": design["seed"],
        "replicates": design["replicates"],
        "blocks": n_weeks,
        "metrics": _bootstrap_result(names, point, boot),
    }


def bootstrap_player_from_design(diff_matrix, weights, design: dict) -> dict:
    diff_matrix = np.asarray(diff_matrix, dtype=np.float64)
    weights = np.asarray(weights, dtype=np.float64)
    n_players = len(design["players"])
    n_metrics = diff_matrix.shape[1]
    names = design.get("names", [])
    total_weight = float(weights.sum())
    if n_players == 0 or n_metrics == 0 or total_weight <= 0:
        return {
            "seed": design["seed"],
            "replicates": design["replicates"],
            "blocks": n_players,
            "metrics": {},
        }
    weighted = diff_matrix * weights[:, None]
    player_weights = np.bincount(
        design["indices"], weights=weights, minlength=n_players
    )
    player_sums = np.zeros((n_players, n_metrics), dtype=np.float64)
    np.add.at(player_sums, design["indices"], weighted)
    counts = design["counts"]
    sampled = counts @ player_sums
    sampled_weights = counts @ player_weights
    with np.errstate(divide="ignore", invalid="ignore"):
        boot = sampled / sampled_weights[:, None]
    point = weighted.sum(axis=0) / total_weight
    return {
        "seed": design["seed"],
        "replicates": design["replicates"],
        "blocks": n_players,
        "metrics": _bootstrap_result(names, point, boot),
    }


def bootstrap_contrast(
    diff_flat: dict,
    weights,
    target_dates,
    player_ids,
    *,
    metric_names: tuple[str, ...] | list[str] | None = None,
    replicates: int = BOOTSTRAP_REPLICATES,
    seed: int = BOOTSTRAP_SEED,
) -> dict:
    """Paired week-block and player-cluster bootstrap for one contrast.

    Both designs use the configured seed and replicate count.  Week blocks are
    ISO weeks of target date (ratio estimator over case weights); the player
    cluster sensitivity resamples whole player IDs with case weights.
    """
    names = list(metric_names or sorted(diff_flat))
    weights = np.asarray(weights, dtype=np.float64)
    diff_matrix = np.stack(
        [np.asarray(diff_flat[name], dtype=np.float64) for name in names], axis=1
    )
    week_design = make_week_design(
        target_dates, replicates=replicates, seed=seed
    )
    week_design["names"] = names
    player_design = make_player_design(
        player_ids, replicates=replicates, seed=seed
    )
    player_design["names"] = names
    week = bootstrap_week_from_design(diff_matrix, weights, week_design)
    player = bootstrap_player_from_design(diff_matrix, weights, player_design)
    return {
        "seed": int(seed),
        "replicates": int(replicates),
        "metrics": names,
        "weekBlock": week,
        "playerCluster": player,
    }


def paired_for_mask(
    mask: np.ndarray,
    state: dict,
    metric_names: tuple[str, ...] | list[str],
    *,
    replicates: int = BOOTSTRAP_REPLICATES,
    seed: int = BOOTSTRAP_SEED,
) -> dict:
    mask = np.asarray(mask, dtype=bool)
    arm_data = state["arm_data"]
    names = list(metric_names)
    finite = np.ones(state["n"], dtype=bool)
    for arm in ARMS:
        arrays = _arm_pair_arrays(arm_data[arm])
        for name in names:
            finite &= np.isfinite(arrays[name])
    usable_mask = mask & finite
    dropped = int((mask & ~finite).sum())
    counts = counts_for_mask(usable_mask, state)
    result = {
        "definition": "left minus right on common matched usable cases",
        "cases": counts["cases"],
        "distinctOutcomes": counts["distinctOutcomes"],
        "isoWeeks": counts["isoWeeks"],
        "weightSum": counts["weightSum"],
        "nonFiniteRowsExcluded": dropped,
        "weekBlocks": 0,
        "playerBlocks": 0,
        "contrasts": {},
    }
    if counts["cases"] == 0:
        return result
    target_dates = state["target_dates"][usable_mask]
    player_ids = state["player_ids"][usable_mask]
    weights = state["weights"][usable_mask]
    week_design = make_week_design(
        target_dates, replicates=replicates, seed=seed
    )
    week_design["names"] = names
    player_design = make_player_design(
        player_ids, replicates=replicates, seed=seed
    )
    player_design["names"] = names
    result["weekBlocks"] = len(week_design["weeks"])
    result["playerBlocks"] = len(player_design["players"])
    pair_arrays = {arm: _arm_pair_arrays(arm_data[arm]) for arm in ARMS}
    for key, left, right in PAIRED_CONTRASTS:
        diff_matrix = np.stack(
            [
                pair_arrays[left][name][usable_mask]
                - pair_arrays[right][name][usable_mask]
                for name in names
            ],
            axis=1,
        )
        week = bootstrap_week_from_design(diff_matrix, weights, week_design)
        player = bootstrap_player_from_design(diff_matrix, weights, player_design)
        result["contrasts"][key] = {
            "definition": f"{left} - {right}",
            "weekBlock": week,
            "playerCluster": player,
        }
    return result


# ---------------------------------------------------------------------------
# Coverage, headline and cohorts


def coverage_for_mask(mask: np.ndarray, arm: str, state: dict) -> dict:
    mask = np.asarray(mask, dtype=bool)
    arm_data = state["arm_data"][arm]
    authoritative = state["authoritative"]
    n = int(mask.sum())
    n_auth = int((mask & authoritative).sum())
    present = int((mask & arm_data.present).sum())
    usable = int((mask & arm_data.usable).sum())
    fallback = int((mask & arm_data.fallback).sum())
    unavailable = int((mask & arm_data.unavailable).sum())
    invalid = int((mask & arm_data.invalid_draws).sum())
    auth_usable = int((mask & authoritative & arm_data.usable).sum())
    auth_present = int((mask & authoritative & arm_data.present).sum())
    auth_fallback = int((mask & authoritative & arm_data.fallback).sum())
    status_counts = Counter(str(value) for value in arm_data.status[mask])
    basis_counts = Counter(str(value) for value in arm_data.basis[mask])
    return {
        "eligibleCases": n,
        "authoritativeEligibleCases": n_auth,
        "presentCases": present,
        "usableCases": usable,
        "fallbackCases": fallback,
        "unavailableCases": unavailable,
        "invalidDrawsCases": invalid,
        "presentRateAllEligible": _ratio(present, n),
        "usableRateAllEligible": _ratio(usable, n),
        "usableRateAuthoritative": _ratio(auth_usable, n_auth),
        "authoritativePresentCases": auth_present,
        "authoritativeUsableCases": auth_usable,
        "authoritativeFallbackCases": auth_fallback,
        "statusCounts": dict(sorted(status_counts.items())),
        "forecastBasisCounts": dict(sorted(basis_counts.items())),
    }


def outcome_summary(mask: np.ndarray, state: dict) -> dict:
    mask = np.asarray(mask, dtype=bool)
    n = int(mask.sum())
    weights = state["weights"]
    outcome_ids = state["outcome_ids"]
    target_dates = state["target_dates"]
    authoritative = mask & state["authoritative"]
    provisional = mask & state["provisional"]
    dnp = mask & state["verified_dnp"]
    missing = mask & state["missing"]
    return {
        "eligibleCases": n,
        "weightSum": float(weights[mask].sum()),
        "distinctOutcomes": _distinct_count(outcome_ids[mask]),
        "outcomeStateCounts": dict(
            sorted(Counter(str(v) for v in state["outcome_state"][mask]).items())
        ),
        "outcomeCategoryCounts": dict(
            sorted(Counter(str(v) for v in state["outcome_category"][mask]).items())
        ),
        "authoritativePlayed": int(authoritative.sum()),
        "provisionalPlayed": int(provisional.sum()),
        "verifiedDnp": int(dnp.sum()),
        "missing": int(missing.sum()),
        "authoritativeDistinctOutcomes": _distinct_count(outcome_ids[authoritative]),
        "provisionalDistinctOutcomes": _distinct_count(outcome_ids[provisional]),
        "verifiedDnpDistinctOutcomes": _distinct_count(outcome_ids[dnp]),
        "missingDistinctOutcomes": _distinct_count(outcome_ids[missing]),
        "authoritativeWeightSum": float(weights[authoritative].sum()),
        "authoritativeIsoWeeks": len(_iso_weeks(target_dates[authoritative])),
        "authoritativeSeasons": _clean_list(state["seasons"][authoritative]),
        "authoritativeRookieSeasons": _clean_list(
            state["rookie_seasons"][authoritative]
        ),
        "leadOffsetCounts": {
            str(int(key)): int(value)
            for key, value in sorted(
                Counter(
                    int(v) for v in state["lead_offsets"][mask] if v >= 0
                ).items()
            )
        },
    }


def build_coverage(state: dict) -> dict:
    eligible = state["eligible"]
    blocks = state["blocks"]
    common_mask = state["common_mask"]
    by_block = {}
    for block in BLOCKS:
        block_mask = eligible & (blocks == block)
        item = outcome_summary(block_mask, state)
        item["headlineCommonMatched"] = {
            key: value
            for key, value in counts_for_mask(
                common_mask & (blocks == block), state
            ).items()
            if key in ("cases", "distinctOutcomes", "isoWeeks", "weightSum", "weekKeys")
        }
        item["perArm"] = {
            arm: coverage_for_mask(block_mask, arm, state) for arm in ARMS
        }
        by_block[block] = item
    overall = outcome_summary(eligible, state)
    overall["headlineCommonMatched"] = counts_for_mask(common_mask, state)
    overall["perArm"] = {
        arm: coverage_for_mask(eligible, arm, state) for arm in ARMS
    }
    reasons = Counter()
    for item in state["eligibility_reasons"]:
        for reason in item:
            reasons[reason] += 1
    return {
        "definitions": {
            "eligible": (
                "prepared case in a scored block whose target date is inside "
                "the frozen block window and whose origin is a noon-UTC lead "
                "origin (1/3/7 days) strictly before the target date"
            ),
            "authoritative": (
                "score_outcome(outcome, primary) returns a finite FPTS under "
                "the shared grader; provisional played, verified DNP and "
                "missing/unverified outcomes never enter authoritative accuracy"
            ),
            "commonMatched": (
                "eligible, authoritative, finite actual FPTS/minutes and usable "
                "forecasts for all six arms"
            ),
            "usable": (
                "present=true, finite scoreDraws/minutesDraws and neither "
                "status nor forecastBasis carries a fallback or "
                "unavailable/missing/error token"
            ),
            "fallback": (
                "present/fallback-token row not classified unavailable; the "
                "current prediction pipeline produces no fallback-present rows"
            ),
        },
        "byBlock": by_block,
        "overall": overall,
        "eligibility": {
            "inputCases": state["n"],
            "eligibleCases": int(eligible.sum()),
            "ineligibleCases": int((~eligible).sum()),
            "ineligibleReasonCounts": dict(sorted(reasons.items())),
            "warmupCasesExcluded": int(
                sum(1 for block in blocks if block == "warmup")
            ),
        },
    }


def build_headline(state: dict) -> dict:
    blocks = state["blocks"]
    common_mask = state["common_mask"]
    by_block = {}
    for block in BLOCKS:
        block_mask = state["eligible"] & (blocks == block)
        common = common_mask & (blocks == block)
        counts = counts_for_mask(common, state)
        arms = {
            arm: arm_metric_payload(common, arm, state) for arm in ARMS
        }
        per_arm_usable = {}
        for arm in ARMS:
            arm_data = state["arm_data"][arm]
            standalone = (
                block_mask
                & state["authoritative"]
                & arm_data.usable
                & np.isfinite(state["actual_fpts"])
                & np.isfinite(state["actual_minutes"])
            )
            per_arm_usable[arm] = arm_metric_payload(
                standalone, arm, state
            )
        by_block[block] = {
            "counts": counts,
            "arms": arms,
            "perArmUsable": per_arm_usable,
        }
    return {
        "definition": (
            "weighted metrics on the common matched set (all six arms usable, "
            "authoritative played target outcomes) for each scored block; "
            "perArmUsable uses each arm's own usable authoritative cases"
        ),
        "byBlock": by_block,
    }


def claimability_for_counts(name: str, counts: dict) -> dict:
    base = bool(
        counts.get("distinctOutcomes", 0) >= 50
        and counts.get("isoWeeks", 0) >= 4
    )
    result = {
        "general": {
            "minDistinctOutcomes": 50,
            "minIsoWeeks": 4,
            "observedDistinctOutcomes": counts.get("distinctOutcomes", 0),
            "observedIsoWeeks": counts.get("isoWeeks", 0),
            "pass": base,
        },
        "isDebutOrEarlyCohort": name in ROOKIE_CLAIM_COHORTS,
        "claimableBasis": "common matched authoritative played evidence",
    }
    rookie_ok = True
    if name in ROOKIE_CLAIM_COHORTS:
        seasons = counts.get("rookieSeasons") or counts.get("seasons") or []
        seasons_count = len(seasons)
        distinct = int(counts.get("distinctOutcomes", 0))
        rookie_ok = bool(distinct >= 20 and seasons_count >= 2)
        result["debutEarly"] = {
            "minDistinctOutcomes": 20,
            "minSeasons": 2,
            "observedDistinctOutcomes": distinct,
            "observedSeasons": seasons_count,
            "seasons": seasons,
            "pass": rookie_ok,
        }
    result["claimableSubgroup"] = bool(base and rookie_ok)
    return result


def eligible_counts_for_mask(mask: np.ndarray, state: dict) -> dict:
    mask = np.asarray(mask, dtype=bool)
    weights = state["weights"]
    outcome_ids = state["outcome_ids"]
    target_dates = state["target_dates"]
    item = {
        "cases": int(mask.sum()),
        "weightSum": float(weights[mask].sum()),
        "distinctOutcomes": _distinct_count(outcome_ids[mask]),
        "isoWeeks": len(_iso_weeks(target_dates[mask])),
        "outcomeCategoryCounts": dict(
            sorted(Counter(str(v) for v in state["outcome_category"][mask]).items())
        ),
        "outcomeStateCounts": dict(
            sorted(Counter(str(v) for v in state["outcome_state"][mask]).items())
        ),
        "leadOffsetCounts": {
            str(int(key)): int(value)
            for key, value in sorted(
                Counter(int(v) for v in state["lead_offsets"][mask] if v >= 0).items()
            )
        },
    }
    for category, mask_key in (
        ("authoritative", "authoritative"),
        ("provisional", "provisional"),
        ("verifiedDnp", "verified_dnp"),
        ("missing", "missing"),
    ):
        cat_mask = mask & state[mask_key]
        item[category] = {
            "cases": int(cat_mask.sum()),
            "weightSum": float(weights[cat_mask].sum()),
            "distinctOutcomes": _distinct_count(outcome_ids[cat_mask]),
            "isoWeeks": len(_iso_weeks(target_dates[cat_mask])),
            "seasons": _clean_list(state["seasons"][cat_mask]),
            "rookieSeasons": _clean_list(state["rookie_seasons"][cat_mask]),
        }
    return item


def usable_coverage_for_mask(mask: np.ndarray, state: dict) -> dict:
    mask = np.asarray(mask, dtype=bool)
    authoritative = state["authoritative"]
    auth_mask = mask & authoritative
    n_auth = int(auth_mask.sum())
    result = {}
    for arm in ARMS:
        arm_data = state["arm_data"][arm]
        usable_all = int((mask & arm_data.usable).sum())
        usable_auth = int((auth_mask & arm_data.usable).sum())
        result[arm] = {
            "authoritativeEligibleCases": n_auth,
            "authoritativeUsableCases": usable_auth,
            "authoritativeUsableRate": _ratio(usable_auth, n_auth),
            "allEligibleCases": int(mask.sum()),
            "allEligibleUsableCases": usable_all,
            "allEligibleUsableRate": _ratio(usable_all, int(mask.sum())),
            "authoritativeFallbackCases": int(
                (auth_mask & arm_data.fallback).sum()
            ),
            "authoritativeUnavailableCases": int(
                (auth_mask & arm_data.unavailable).sum()
            ),
        }
    return result


def build_cohorts(state: dict) -> dict:
    blocks = state["blocks"]
    cohort_masks = state["cohort_masks"]
    common_mask = state["common_mask"]
    by_block = {}
    for block in BLOCKS:
        block_data = {}
        for name in COHORT_ORDER:
            mask = cohort_masks[name] & (blocks == block)
            common = mask & common_mask
            counts = counts_for_mask(common, state)
            claim = claimability_for_counts(name, counts)
            counts["claimableSubgroup"] = claim["claimableSubgroup"]
            counts["claimableBasis"] = claim["claimableBasis"]
            eligible_counts = eligible_counts_for_mask(mask, state)
            eligible_claim = claimability_for_counts(
                name, eligible_counts["authoritative"]
            )
            arms = {
                arm: arm_metric_payload(common, arm, state) for arm in ARMS
            }
            arm_standalone = {}
            for arm in ARMS:
                arm_data = state["arm_data"][arm]
                standalone = (
                    mask
                    & state["authoritative"]
                    & arm_data.usable
                    & np.isfinite(state["actual_fpts"])
                    & np.isfinite(state["actual_minutes"])
                )
                arm_standalone[arm] = arm_metric_payload(standalone, arm, state)
            paired = paired_for_mask(
                common,
                state,
                PAIRED_CORE_METRICS,
            )
            block_data[name] = {
                "cohort": name,
                "label": COHORT_LABELS.get(name, name),
                "counts": counts,
                "eligible": eligible_counts,
                "claimability": claim,
                "eligibleClaimability": eligible_claim,
                "usableCoverage": usable_coverage_for_mask(mask, state),
                "arms": arms,
                "armStandalone": arm_standalone,
                "paired": paired,
            }
        by_block[block] = block_data
    return {
        "definition": (
            "counts and paired metrics use the common matched authoritative "
            "played set within each cohort and block; eligible counts cover all "
            "eligible outcomes (including provisional, verified DNP and "
            "missing). claimableSubgroup requires >=50 distinct outcomes and "
            ">=4 ISO weeks; debut/early claims additionally require >=20 "
            "distinct outcomes across >=2 verified rookie seasons."
        ),
        "cohorts": list(COHORT_ORDER),
        "byBlock": by_block,
    }


# ---------------------------------------------------------------------------
# Early response


def _movement_met(
    direction: str,
    channels: list[str] | None,
    minutes_value: float,
    opportunity_value: float,
    trailing_minutes: float,
    trailing_opportunity: float,
) -> bool | None:
    checks = []
    use_channels = channels if channels else ["minutes", "opportunity"]
    if "minutes" in use_channels and math.isfinite(trailing_minutes) and math.isfinite(minutes_value):
        if direction == "expansion":
            checks.append(minutes_value >= trailing_minutes + 2.0)
        else:
            checks.append(minutes_value <= trailing_minutes - 2.0)
    if "opportunity" in use_channels and math.isfinite(trailing_opportunity) and math.isfinite(opportunity_value):
        if direction == "expansion":
            checks.append(opportunity_value >= trailing_opportunity + 2.0)
        else:
            checks.append(opportunity_value <= trailing_opportunity - 2.0)
    if not checks:
        return None
    return any(checks)


def _mean_finite(values) -> float:
    arr = np.asarray(values, dtype=np.float64)
    arr = arr[np.isfinite(arr)]
    return float(arr.mean()) if len(arr) else math.nan


def _role_episode_arm_summary(state: dict, block: str, direction: str, arm: str) -> dict:
    attrs = state["attrs"]
    arm_data = state["arm_data"][arm]
    base_mask = (
        state["eligible"]
        & (state["blocks"] == block)
        & (state["lead_offsets"] == PRIMARY_LEAD_OFFSET)
        & (attrs["role_direction"] == direction)
        & (attrs["role_fc_idx"] >= 1)
        & (attrs["role_fc_idx"] <= 5)
    )
    indices = np.flatnonzero(base_mask)
    episodes: dict[str, list[int]] = defaultdict(list)
    for index in indices:
        episodes[role_episode_key(state, index)].append(int(index))
    summary = {
        "direction": direction,
        "episodesDefined": len(episodes),
        "episodesWithUsableForecast": 0,
        "episodesMissingBaseline": 0,
        "metWithin5": 0,
        "censoredByH5": 0,
        "censoredInsufficientForecasts": 0,
        "updatesDistribution": {str(h): 0 for h in range(1, 6)},
        "medianUpdatesToCriterion": None,
        "medianElapsedDays": None,
        "metWithin5Rate": None,
        "metWithin5RateAmongCompleteEpisodes": None,
        "elapsedDaysDefinition": (
            "UTC date of the first criterion-meeting forecast origin minus "
            "the role trigger date"
        ),
    }
    updates_list: list[int] = []
    elapsed_list: list[int] = []
    complete_episodes = 0
    for episode_indices in episodes.values():
        trigger_text = ""
        trailing_minutes = math.nan
        trailing_opportunity = math.nan
        channels = None
        for index in episode_indices:
            if not trigger_text:
                trigger_text = str(attrs["role_trigger_date"][index])
            m, o = role_baselines(state, index)
            if not math.isfinite(trailing_minutes) and math.isfinite(m):
                trailing_minutes = m
            if not math.isfinite(trailing_opportunity) and math.isfinite(o):
                trailing_opportunity = o
            if channels is None:
                channels = role_channels_for_types(
                    attrs["role_trigger_types"][index], direction
                )
        usable = [i for i in episode_indices if arm_data.usable[i]]
        if not usable:
            continue
        if not (
            math.isfinite(trailing_minutes) or math.isfinite(trailing_opportunity)
        ):
            summary["episodesMissingBaseline"] += 1
            continue
        summary["episodesWithUsableForecast"] += 1
        by_horizon: dict[int, list[int]] = defaultdict(list)
        for index in usable:
            by_horizon[int(attrs["role_fc_idx"][index])].append(index)
        horizon_count = len(by_horizon)
        first_met = None
        criterion_origin = None
        for horizon in sorted(by_horizon):
            indexes = by_horizon[horizon]
            minutes_value = _mean_finite(arm_data.minutes_median[indexes])
            opportunity_value = _mean_finite(arm_data.mean_opportunity[indexes])
            met = _movement_met(
                direction,
                channels,
                minutes_value,
                opportunity_value,
                trailing_minutes,
                trailing_opportunity,
            )
            if met:
                first_met = horizon
                origins = [
                    state["origin_parsed"][i] for i in indexes
                    if state["origin_parsed"][i] is not None
                ]
                if origins:
                    criterion_origin = min(origins)
                break
        if first_met is not None:
            summary["metWithin5"] += 1
            summary["updatesDistribution"][str(first_met)] += 1
            updates_list.append(first_met)
            trigger_day = _parse_date(trigger_text)
            if trigger_day is not None and criterion_origin is not None:
                elapsed_list.append((criterion_origin.date() - trigger_day).days)
        else:
            if horizon_count >= 5:
                summary["censoredByH5"] += 1
            else:
                summary["censoredInsufficientForecasts"] += 1
        if horizon_count >= 5:
            complete_episodes += 1
    eligible_episodes = summary["episodesWithUsableForecast"]
    if eligible_episodes:
        summary["metWithin5Rate"] = summary["metWithin5"] / eligible_episodes
    assessed_complete = summary["metWithin5"] + summary["censoredByH5"]
    if assessed_complete:
        summary["metWithin5RateAmongCompleteEpisodes"] = (
            summary["metWithin5"] / assessed_complete
        )
    if updates_list:
        summary["medianUpdatesToCriterion"] = float(np.median(updates_list))
    if elapsed_list:
        summary["medianElapsedDays"] = float(np.median(elapsed_list))
    return summary


def _rookie_arm_summary(
    state: dict, block: str, arm: str, *, sustained_only: bool = False
) -> dict:
    attrs = state["attrs"]
    arm_data = state["arm_data"][arm]
    pooled_data = state["arm_data"][POOLED_ARM]
    base_mask = (
        state["eligible"]
        & (state["blocks"] == block)
        & (state["lead_offsets"] == PRIMARY_LEAD_OFFSET)
        & attrs["true_rookie"]
        & attrs["early_bucket"].__ge__(1)
        & attrs["early_bucket"].__le__(5)
    )
    if sustained_only:
        base_mask = base_mask & attrs["sustained_opening"]
    eligible_players = sorted(
        {str(state["player_ids"][i]) for i in np.flatnonzero(base_mask)}
    )
    usable_mask = (
        base_mask
        & arm_data.usable
        & pooled_data.usable
        & np.isfinite(arm_data.minutes_median)
        & np.isfinite(pooled_data.minutes_median)
    )
    usable_indices = np.flatnonzero(usable_mask)
    by_player: dict[str, list[int]] = defaultdict(list)
    for index in usable_indices:
        by_player[str(state["player_ids"][index])].append(int(index))
    summary = {
        "eligiblePlayers": len(eligible_players),
        "evaluablePlayers": 0,
        "metWithin5": 0,
        "censoredByBucket5": 0,
        "censoredInsufficientForecasts": 0,
        "updatesDistribution": {str(h): 0 for h in range(1, 6)},
        "medianUpdatesToCriterion": None,
        "medianElapsedDays": None,
        "metWithin5Rate": None,
        "elapsedDaysDefinition": (
            "UTC date of the first criterion-meeting forecast origin minus "
            "the player's first verified rookie target date"
        ),
        "criterion": "arm median minutes >= pooled_fixed median minutes + 2.0",
    }
    updates_list: list[int] = []
    elapsed_list: list[int] = []
    for player, player_indices in by_player.items():
        by_bucket: dict[int, list[int]] = defaultdict(list)
        for index in player_indices:
            bucket = int(attrs["early_bucket"][index])
            if 1 <= bucket <= 5:
                by_bucket[bucket].append(index)
        if not by_bucket:
            continue
        summary["evaluablePlayers"] += 1
        first_met = None
        criterion_origin = None
        for bucket in sorted(by_bucket):
            indexes = by_bucket[bucket]
            differences = (
                arm_data.minutes_median[indexes]
                - pooled_data.minutes_median[indexes]
            )
            mean_difference = _mean_finite(differences)
            if math.isfinite(mean_difference) and mean_difference >= 2.0:
                first_met = bucket
                origins = [
                    state["origin_parsed"][i] for i in indexes
                    if state["origin_parsed"][i] is not None
                ]
                if origins:
                    criterion_origin = min(origins)
                break
        if first_met is not None:
            summary["metWithin5"] += 1
            summary["updatesDistribution"][str(first_met)] += 1
            updates_list.append(first_met)
            reference_text = state["debut_target_dates"].get(player)
            reference_day = _parse_date(reference_text)
            if reference_day is not None and criterion_origin is not None:
                elapsed_list.append((criterion_origin.date() - reference_day).days)
        else:
            if len(by_bucket) >= 5:
                summary["censoredByBucket5"] += 1
            else:
                summary["censoredInsufficientForecasts"] += 1
    if summary["evaluablePlayers"]:
        summary["metWithin5Rate"] = (
            summary["metWithin5"] / summary["evaluablePlayers"]
        )
    if updates_list:
        summary["medianUpdatesToCriterion"] = float(np.median(updates_list))
    if elapsed_list:
        summary["medianElapsedDays"] = float(np.median(elapsed_list))
    return summary


def _rookie_bucket_table(state: dict, block: str, arm: str) -> dict:
    attrs = state["attrs"]
    arm_data = state["arm_data"][arm]
    pooled_data = state["arm_data"][POOLED_ARM]
    base_mask = (
        state["eligible"]
        & (state["blocks"] == block)
        & (state["lead_offsets"] == PRIMARY_LEAD_OFFSET)
        & attrs["true_rookie"]
        & attrs["early_bucket"].__ge__(1)
        & attrs["early_bucket"].__le__(5)
        & arm_data.usable
        & pooled_data.usable
        & np.isfinite(arm_data.minutes_median)
        & np.isfinite(pooled_data.minutes_median)
    )
    table = {}
    for bucket in range(1, 6):
        mask = base_mask & (attrs["early_bucket"] == bucket)
        if not mask.any():
            table[str(bucket)] = {
                "cases": 0,
                "players": 0,
                "meanArmMinutesMedian": None,
                "meanPooledMinutesMedian": None,
                "meanDifference": None,
                "metRate": None,
            }
            continue
        differences = (
            arm_data.minutes_median[mask] - pooled_data.minutes_median[mask]
        )
        table[str(bucket)] = {
            "cases": int(mask.sum()),
            "players": _distinct_count(state["player_ids"][mask]),
            "meanArmMinutesMedian": float(
                np.mean(arm_data.minutes_median[mask])
            ),
            "meanPooledMinutesMedian": float(
                np.mean(pooled_data.minutes_median[mask])
            ),
            "meanDifference": float(np.mean(differences)),
            "metRate": float(np.mean(differences >= 2.0)),
        }
    return table


def _return_arm_summary(state: dict, block: str, arm: str) -> dict:
    attrs = state["attrs"]
    arm_data = state["arm_data"][arm]
    pooled_data = state["arm_data"][POOLED_ARM]
    base_mask = (
        state["eligible"]
        & (state["blocks"] == block)
        & (state["lead_offsets"] == PRIMARY_LEAD_OFFSET)
        & attrs["injury_return"]
        & (attrs["return_horizon"] >= 0)
        & (attrs["return_horizon"] <= 5)
    )
    episode_indices: dict[str, list[int]] = defaultdict(list)
    for index in np.flatnonzero(base_mask):
        episode_indices[return_episode_key(state, int(index))].append(int(index))
    summary = {
        "eligibleEpisodes": len(episode_indices),
        "evaluableEpisodes": 0,
        "metByH5": 0,
        "censoredByH5": 0,
        "censoredInsufficientForecasts": 0,
        "horizonsConsidered": [0, 1, 2, 3, 4, 5],
        "updatesDistribution": {str(h): 0 for h in range(6)},
        "medianFirstHorizonMet": None,
        "medianUpdatesToCriterion": None,
        "medianElapsedDays": None,
        "metRate": None,
        "elapsedDaysDefinition": (
            "UTC date of the first criterion-meeting forecast origin minus "
            "the return-game target date (h0)"
        ),
        "criterion": (
            "arm median minutes >= pooled_fixed median minutes + 2.0 OR "
            "arm median FPTS >= pooled_fixed median FPTS + 1.5"
        ),
    }
    horizons_list: list[int] = []
    elapsed_list: list[int] = []
    for episode, indexes in episode_indices.items():
        usable = [
            i for i in indexes
            if arm_data.usable[i] and pooled_data.usable[i]
            and math.isfinite(arm_data.minutes_median[i])
            and math.isfinite(pooled_data.minutes_median[i])
            and math.isfinite(arm_data.fpts_median[i])
            and math.isfinite(pooled_data.fpts_median[i])
        ]
        if not usable:
            continue
        summary["evaluableEpisodes"] += 1
        by_horizon: dict[int, list[int]] = defaultdict(list)
        for index in usable:
            by_horizon[int(attrs["return_horizon"][index])].append(index)
        first_met = None
        criterion_origin = None
        for horizon in sorted(by_horizon):
            idx = by_horizon[horizon]
            minutes_diff = _mean_finite(
                arm_data.minutes_median[idx] - pooled_data.minutes_median[idx]
            )
            fpts_diff = _mean_finite(
                arm_data.fpts_median[idx] - pooled_data.fpts_median[idx]
            )
            if (
                (math.isfinite(minutes_diff) and minutes_diff >= 2.0)
                or (math.isfinite(fpts_diff) and fpts_diff >= 1.5)
            ):
                first_met = horizon
                origins = [
                    state["origin_parsed"][i] for i in idx
                    if state["origin_parsed"][i] is not None
                ]
                if origins:
                    criterion_origin = min(origins)
                break
        if first_met is not None:
            summary["metByH5"] += 1
            summary["updatesDistribution"][str(first_met)] += 1
            horizons_list.append(first_met)
            reference_text = state["return_dates"].get(episode)
            if reference_text is None:
                dates = [
                    str(state["target_dates"][i]) for i in indexes
                    if str(state["target_dates"][i])
                ]
                reference_text = min(dates) if dates else None
            reference_day = _parse_date(reference_text)
            if reference_day is not None and criterion_origin is not None:
                elapsed_list.append((criterion_origin.date() - reference_day).days)
        else:
            if len(by_horizon) >= 6:
                summary["censoredByH5"] += 1
            else:
                summary["censoredInsufficientForecasts"] += 1
    if summary["evaluableEpisodes"]:
        summary["metRate"] = summary["metByH5"] / summary["evaluableEpisodes"]
    if horizons_list:
        summary["medianFirstHorizonMet"] = float(np.median(horizons_list))
        summary["medianUpdatesToCriterion"] = float(np.median(horizons_list))
    if elapsed_list:
        summary["medianElapsedDays"] = float(np.median(elapsed_list))
    return summary


def _return_horizon_table(state: dict, block: str, arm: str) -> dict:
    attrs = state["attrs"]
    arm_data = state["arm_data"][arm]
    pooled_data = state["arm_data"][POOLED_ARM]
    base_mask = (
        state["eligible"]
        & (state["blocks"] == block)
        & (state["lead_offsets"] == PRIMARY_LEAD_OFFSET)
        & attrs["injury_return"]
        & (attrs["return_horizon"] >= 0)
        & (attrs["return_horizon"] <= 5)
        & arm_data.usable
        & pooled_data.usable
        & np.isfinite(arm_data.minutes_median)
        & np.isfinite(pooled_data.minutes_median)
        & np.isfinite(arm_data.fpts_median)
        & np.isfinite(pooled_data.fpts_median)
    )
    table = {}
    for horizon in range(6):
        mask = base_mask & (attrs["return_horizon"] == horizon)
        if not mask.any():
            table[str(horizon)] = {
                "cases": 0,
                "episodes": 0,
                "meanMinutesDifference": None,
                "meanFptsDifference": None,
                "metRate": None,
            }
            continue
        minutes_diff = arm_data.minutes_median[mask] - pooled_data.minutes_median[mask]
        fpts_diff = arm_data.fpts_median[mask] - pooled_data.fpts_median[mask]
        met = (minutes_diff >= 2.0) | (fpts_diff >= 1.5)
        table[str(horizon)] = {
            "cases": int(mask.sum()),
            "episodes": _distinct_count(
                [return_episode_key(state, i) for i in np.flatnonzero(mask)]
            ),
            "meanMinutesDifference": float(np.mean(minutes_diff)),
            "meanFptsDifference": float(np.mean(fpts_diff)),
            "metRate": float(np.mean(met)),
        }
    return table


def build_early_response(state: dict) -> dict:
    by_block = {}
    for block in BLOCKS:
        role = {}
        for direction in ("expansion", "contraction"):
            role[direction] = {
                "arms": {
                    arm: _role_episode_arm_summary(state, block, direction, arm)
                    for arm in ARMS
                }
            }
        rookies = {
            "arms": {
                arm: _rookie_arm_summary(state, block, arm) for arm in ARMS
            },
            "sustainedOpeningStartSubgroup": {
                arm: _rookie_arm_summary(
                    state, block, arm, sustained_only=True
                )
                for arm in ARMS
            },
            "byBucket": {
                arm: _rookie_bucket_table(state, block, arm) for arm in ARMS
            },
        }
        returns = {
            "arms": {
                arm: _return_arm_summary(state, block, arm) for arm in ARMS
            },
            "byHorizon": {
                arm: _return_horizon_table(state, block, arm) for arm in ARMS
            },
        }
        by_block[block] = {
            "role": role,
            "rookies": rookies,
            "returns": returns,
        }
    return {
        "primaryLeadOnly": True,
        "definitions": {
            "role": (
                "primary 1-day lead cases with roleForecastIndex 1..5; "
                "expansion movement: arm median minutes >= role trailing "
                "minutes + 2.0, or for opportunity triggers mean forecast "
                "opportunities >= trailing opportunities + 2.0; contraction "
                "is symmetric. updatesToCriterion is the first horizon 1..5 "
                "meeting the criterion. Episodes not meeting it by horizon 5 "
                "(5 eligible horizons) are censoredByH5; episodes with fewer "
                "than five eligible horizons are censoredInsufficientForecasts."
            ),
            "rookies": (
                "true-rookie early buckets 1..5; movement: arm median minutes "
                ">= pooled_fixed median minutes + 2.0; updatesToCriterion is "
                "the first prior-appearance bucket meeting it; censoring as "
                "above (five buckets)."
            ),
            "returns": (
                "injury-return horizons h0..h5; movement: arm median minutes "
                ">= pooled_fixed median minutes + 2.0 or arm median FPTS >= "
                "pooled_fixed median FPTS + 1.5; first horizon meeting it; "
                "episodes without all six horizons and not met are censored "
                "as insufficient."
            ),
            "denominator": (
                "metWithin5Rate = met episodes / episodes with a usable "
                "forecast for that arm and an evaluable baseline; censored "
                "episodes are counted separately (never labelled failures) and "
                "episodes without any usable forecast are excluded (usable "
                "coverage is reported separately)."
            ),
            "meanOpportunities": "fga + 0.44 * fta + ast, using arm forecast means",
        },
        "byBlock": by_block,
    }


# ---------------------------------------------------------------------------
# False breakout / overreaction


def _classify_cached(state: dict, outcome_id: str):
    cache = state["outcome_cache"]
    cached = cache.get(outcome_id)
    if cached is None:
        outcome = state["outcomes"].get(outcome_id)
        actual, minutes, state_name, reason = _outcome_state(outcome)
        opp = _actual_opportunities(outcome, actual)
        cached = (actual, minutes, state_name, reason, opp)
        cache[outcome_id] = cached
    return cached


def _followup_for_episode(
    state: dict,
    player: str,
    trigger_date: str,
    season: str,
    trailing_minutes: float,
    trailing_opportunity: float,
) -> dict:
    trigger_day = _parse_date(trigger_date)
    result = {
        "status": "incomplete_followup",
        "followupPlayedGames": 0,
        "followupMeanMinutes": None,
        "followupMeanOpportunities": None,
        "followupMinutesSustained": None,
        "followupOpportunitySustained": None,
        "followupSustained": None,
        "followupDates": [],
    }
    if trigger_day is None or not player:
        result["status"] = "insufficient_baseline"
        return result
    rows = state["outcomes_by_player"].get(player, [])
    played = []
    for day_text, game_id, outcome_id, row_season in rows:
        if row_season != season:
            continue
        day = _parse_date(day_text)
        if day is None or day <= trigger_day:
            continue
        actual, minutes, state_name, _reason, opp = _classify_cached(state, outcome_id)
        if state_name == "authoritative_played" and minutes is not None:
            opp_total = _opportunity_total(opp)
            played.append((day_text, minutes, opp_total))
            if len(played) >= 5:
                break
    result["followupPlayedGames"] = len(played)
    result["followupDates"] = [item[0] for item in played]
    if len(played) < 3:
        result["status"] = "incomplete_followup"
        return result
    minutes = np.asarray([item[1] for item in played], dtype=np.float64)
    opportunities = np.asarray([item[2] for item in played], dtype=np.float64)
    mean_minutes = float(np.mean(minutes))
    mean_opportunities = (
        float(np.mean(opportunities)) if np.isfinite(opportunities).all() else math.nan
    )
    result["followupMeanMinutes"] = mean_minutes
    result["followupMeanOpportunities"] = (
        mean_opportunities if math.isfinite(mean_opportunities) else None
    )
    minutes_sustained = (
        mean_minutes >= trailing_minutes + 4.0
        if math.isfinite(trailing_minutes)
        else None
    )
    opportunity_sustained = (
        mean_opportunities >= trailing_opportunity * 1.15
        if math.isfinite(trailing_opportunity)
        and math.isfinite(mean_opportunities)
        else None
    )
    if minutes_sustained is None and opportunity_sustained is None:
        result["status"] = "insufficient_baseline"
        return result
    sustained = bool(
        (minutes_sustained if minutes_sustained is not None else True)
        and (
            opportunity_sustained
            if opportunity_sustained is not None
            else True
        )
    )
    result.update(
        {
            "status": "evaluable",
            "followupMinutesSustained": minutes_sustained,
            "followupOpportunitySustained": opportunity_sustained,
            "followupSustained": sustained,
        }
    )
    return result


def _upward_flags(
    state: dict,
    indices: np.ndarray,
    arm: str,
    cohort: str,
    trailing_minutes: np.ndarray,
    trailing_opportunity: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return (upward, minutes_up, opportunity_up) flags for case indices."""
    arm_data = state["arm_data"][arm]
    attrs = state["attrs"]
    minutes_forecast = arm_data.minutes_median[indices]
    opportunity_forecast = arm_data.mean_opportunity[indices]
    tmin = trailing_minutes[indices]
    topp = trailing_opportunity[indices]
    minutes_up = (
        np.isfinite(tmin)
        & np.isfinite(minutes_forecast)
        & (minutes_forecast >= tmin + 3.0)
    )
    opportunity_up = (
        np.isfinite(topp)
        & np.isfinite(opportunity_forecast)
        & (opportunity_forecast >= topp + 2.0)
    )
    if cohort == "roleExpansion":
        channels = [
            role_channels_for_types(
                attrs["role_trigger_types"][int(i)], "expansion"
            )
            for i in indices
        ]
        upward = np.zeros(len(indices), dtype=bool)
        for pos, channel in enumerate(channels):
            if channel is None:
                upward[pos] = minutes_up[pos] or opportunity_up[pos]
            else:
                if "minutes" in channel and minutes_up[pos]:
                    upward[pos] = True
                if "opportunity" in channel and opportunity_up[pos]:
                    upward[pos] = True
    else:
        upward = minutes_up | opportunity_up
    upward = upward & arm_data.usable[indices]
    return upward, minutes_up, opportunity_up


def _case_level_stats(
    state: dict,
    mask: np.ndarray,
    arm: str,
    cohort: str,
    *,
    trailing_minutes: np.ndarray,
    trailing_opportunity: np.ndarray,
) -> dict:
    arm_data = state["arm_data"][arm]
    weights = state["weights"]
    indices = np.flatnonzero(mask)
    eligible_mask = mask
    usable_mask = mask & arm_data.usable
    upward_flags, minutes_up, opportunity_up = _upward_flags(
        state, indices, arm, cohort, trailing_minutes, trailing_opportunity
    )
    upward_full = np.zeros(state["n"], dtype=bool)
    upward_full[indices] = upward_flags
    actual_minutes = state["actual_minutes"]
    actual_opp = state["actual_opp_total"]
    tmin = trailing_minutes
    topp = trailing_opportunity
    minutes_fail = (
        upward_full
        & np.isfinite(tmin)
        & np.isfinite(actual_minutes)
        & (actual_minutes < tmin + 4.0)
    )
    opportunity_fail = (
        upward_full
        & np.isfinite(topp)
        & np.isfinite(actual_opp)
        & (actual_opp < topp + 2.0)
    )
    false_mask = minutes_fail | opportunity_fail
    upward_mask = upward_full
    upward_mask &= usable_mask
    # Only upward flags on usable rows can be true (enforced in _upward_flags).
    false_mask &= upward_mask

    def weighted_rate(numerator_mask, denominator_mask):
        denom = float(weights[denominator_mask].sum())
        if denom <= 0 or not denominator_mask.any():
            return None
        return float(weights[numerator_mask].sum() / denom)

    def raw_rate(numerator_mask, denominator_mask):
        denom = int(denominator_mask.sum())
        if denom == 0:
            return None
        return float((numerator_mask & denominator_mask).sum() / denom)

    eligible_count = int(eligible_mask.sum())
    usable_count = int(usable_mask.sum())
    upward_count = int(upward_mask.sum())
    false_count = int(false_mask.sum())
    return {
        "eligibleCases": eligible_count,
        "eligibleWeightSum": float(weights[eligible_mask].sum()),
        "usableCases": usable_count,
        "usableWeightSum": float(weights[usable_mask].sum()),
        "upwardRevisionCases": upward_count,
        "upwardRevisionWeightSum": float(weights[upward_mask].sum()),
        "falseBreakoutCases": false_count,
        "falseBreakoutWeightSum": float(weights[false_mask].sum()),
        "upwardRevisionRateAmongUsable": weighted_rate(upward_mask, usable_mask),
        "falseBreakoutRateAmongUpward": weighted_rate(false_mask, upward_mask),
        "falseBreakoutRateAmongUsable": weighted_rate(false_mask, usable_mask),
        "falseBreakoutRatePerEligible": weighted_rate(false_mask, eligible_mask),
        "unweightedUpwardRevisionRateAmongUsable": raw_rate(upward_mask, usable_mask),
        "unweightedFalseBreakoutRateAmongUpward": raw_rate(false_mask, upward_mask),
        "unweightedFalseBreakoutRatePerEligible": raw_rate(false_mask, eligible_mask),
        "minutesUpwardCases": int((minutes_up & arm_data.usable[indices] & usable_mask[indices]).sum()),
        "opportunityUpwardCases": int((opportunity_up & arm_data.usable[indices] & usable_mask[indices]).sum()),
        "minutesBreakoutCases": int((minutes_fail & usable_mask).sum()),
        "opportunityBreakoutCases": int((opportunity_fail & usable_mask).sum()),
        "upwardRevisionDefinition": (
            "role expansion: arm median minutes >= role trailing minutes + 3.0, "
            "or for opportunity-trigger cases arm mean opportunities >= role "
            "trailing opportunities + 2.0; controls/stable/all: either channel"
        ),
        "falseBreakoutDefinition": (
            "upward revision AND (verified played minutes < trailing minutes "
            "+ 4.0 OR verified opportunities < trailing opportunities + 2.0)"
        ),
    }


def build_false_breakout(state: dict) -> dict:
    attrs = state["attrs"]
    weights = state["weights"]
    blocks = state["blocks"]
    by_block = {}
    for block in BLOCKS:
        block_eligible = state["eligible"] & (blocks == block)
        # ---- case-level event rates
        case_level = {}
        base_common = (
            block_eligible
            & state["authoritative"]
            & np.isfinite(state["actual_fpts"])
            & np.isfinite(state["actual_minutes"])
        )
        primary = state["lead_offsets"] == PRIMARY_LEAD_OFFSET
        for cohort in CASE_LEVEL_COHORTS:
            if cohort == "roleExpansion":
                tmin = np.where(
                    np.isfinite(attrs["role_trailing_min"]),
                    attrs["role_trailing_min"],
                    attrs["trailing_min"],
                )
                topp = np.where(
                    np.isfinite(attrs["role_trailing_opp"]),
                    attrs["role_trailing_opp"],
                    attrs["trailing_opp"],
                )
                cohort_mask = (
                    block_eligible & (attrs["role_direction"] == "expansion")
                )
            else:
                tmin = np.where(
                    np.isfinite(attrs["trailing_min"]),
                    attrs["trailing_min"],
                    attrs["control_trailing_min"],
                )
                topp = np.where(
                    np.isfinite(attrs["trailing_opp"]),
                    attrs["trailing_opp"],
                    attrs["control_trailing_opp"],
                )
                cohort_mask = block_eligible & state["cohort_masks"][cohort]
            baseline_mask = np.isfinite(tmin) | np.isfinite(topp)
            eligible_all = base_common & cohort_mask & baseline_mask
            no_role_change = eligible_all & ~attrs["role_change"]
            entry = {"allLeads": {}, "primaryLead": {}}
            for lead_name, lead_mask in (
                ("allLeads", np.ones(state["n"], dtype=bool)),
                ("primaryLead", primary),
            ):
                entry[lead_name]["all"] = {
                    "arms": {
                        arm: _case_level_stats(
                            state,
                            eligible_all & lead_mask,
                            arm,
                            cohort,
                            trailing_minutes=tmin,
                            trailing_opportunity=topp,
                        )
                        for arm in ARMS
                    }
                }
                if cohort != "roleExpansion":
                    entry[lead_name]["noRoleChange"] = {
                        "arms": {
                            arm: _case_level_stats(
                                state,
                                no_role_change & lead_mask,
                                arm,
                                cohort,
                                trailing_minutes=tmin,
                                trailing_opportunity=topp,
                            )
                            for arm in ARMS
                        }
                    }
            case_level[cohort] = entry
        # ---- episode-level overreaction (role expansion, primary lead)
        episode_base = (
            block_eligible
            & primary
            & (attrs["role_direction"] == "expansion")
            & (attrs["role_fc_idx"] >= 1)
            & (attrs["role_fc_idx"] <= 5)
        )
        episode_groups: dict[str, list[int]] = defaultdict(list)
        for index in np.flatnonzero(episode_base):
            episode_groups[role_episode_key(state, int(index))].append(int(index))
        episodes = []
        for key, indexes in sorted(episode_groups.items()):
            player = str(state["player_ids"][indexes[0]])
            trigger_date = ""
            trailing_minutes = math.nan
            trailing_opportunity = math.nan
            season = str(state["seasons"][indexes[0]])
            trigger_types: list[str] = []
            for index in indexes:
                if not trigger_date:
                    trigger_date = str(attrs["role_trigger_date"][index])
                m, o = role_baselines(state, index)
                if not math.isfinite(trailing_minutes) and math.isfinite(m):
                    trailing_minutes = m
                if not math.isfinite(trailing_opportunity) and math.isfinite(o):
                    trailing_opportunity = o
                if not trigger_types:
                    trigger_types = list(attrs["role_trigger_types"][index])
            followup = _followup_for_episode(
                state,
                player,
                trigger_date,
                season,
                trailing_minutes,
                trailing_opportunity,
            )
            arm_upward = {}
            for arm in ARMS:
                arm_data = state["arm_data"][arm]
                usable = [i for i in indexes if arm_data.usable[i]]
                if not usable:
                    arm_upward[arm] = False
                    continue
                idx_arr = np.asarray(usable, dtype=np.int64)
                flags, _mu, _ou = _upward_flags(
                    state, idx_arr, arm, "roleExpansion", attrs["role_trailing_min"] if False else np.where(
                        np.isfinite(attrs["role_trailing_min"]),
                        attrs["role_trailing_min"],
                        attrs["trailing_min"],
                    ), np.where(
                        np.isfinite(attrs["role_trailing_opp"]),
                        attrs["role_trailing_opp"],
                        attrs["trailing_opp"],
                    )
                )
                arm_upward[arm] = bool(flags.any())
            episodes.append(
                {
                    "episodeKey": key,
                    "playerId": player,
                    "triggerDate": trigger_date,
                    "season": season,
                    "roleTriggerTypes": trigger_types,
                    "trailingMinutesMean": (
                        trailing_minutes if math.isfinite(trailing_minutes) else None
                    ),
                    "trailingOpportunityMean": (
                        trailing_opportunity
                        if math.isfinite(trailing_opportunity)
                        else None
                    ),
                    "followup": followup,
                    "armUpwardRevision": arm_upward,
                    "primaryLeadCases": len(indexes),
                }
            )
        episode_arms = {}
        for arm in ARMS:
            upward_episodes = [e for e in episodes if e["armUpwardRevision"][arm]]
            evaluable = [
                e for e in upward_episodes if e["followup"]["status"] == "evaluable"
            ]
            sustained = [e for e in evaluable if e["followup"]["followupSustained"]]
            false_positive = [
                e for e in evaluable if not e["followup"]["followupSustained"]
            ]
            incomplete = [
                e for e in upward_episodes if e["followup"]["status"] != "evaluable"
            ]
            episode_arms[arm] = {
                "episodesTotal": len(episodes),
                "episodesWithUpwardRevision": len(upward_episodes),
                "followupEvaluableEpisodes": len(evaluable),
                "sustainedEpisodes": len(sustained),
                "falsePositiveEpisodes": len(false_positive),
                "incompleteFollowupEpisodes": len(incomplete),
                "falsePositiveRateAmongEvaluable": (
                    len(false_positive) / len(evaluable) if evaluable else None
                ),
                "falsePositiveRateAmongUpward": (
                    len(false_positive) / len(upward_episodes)
                    if upward_episodes
                    else None
                ),
            }
        by_block[block] = {
            "caseLevel": case_level,
            "episodes": {
                "expansion": {
                    "definition": (
                        "role-expansion episodes (primary 1-day lead, "
                        "roleForecastIndex 1..5); an episode qualifies for an "
                        "arm when any eligible primary-lead case has an upward "
                        "revision. Follow-up = next five played games from the "
                        "outcomes file in the same season after the trigger "
                        "date; fewer than 3 played follow-up games is "
                        "incomplete/censored. Sustained = mean follow-up "
                        "minutes >= trailing minutes + 4.0 AND (when a trailing "
                        "opportunity baseline exists) mean follow-up "
                        "opportunities >= trailing opportunities * 1.15."
                    ),
                    "arms": episode_arms,
                    "episodes": episodes,
                }
            },
        }
    return {
        "definitions": {
            "caseLevel": (
                "role-expansion case-level upward revision uses arm median "
                "minutes >= trailing minutes + 3.0 (or arm mean opportunities "
                ">= trailing opportunities + 2.0 for opportunity triggers). "
                "A false breakout is an upward-revised verified played target "
                "outcome with minutes < trailing minutes + 4.0 or "
                "opportunities < trailing opportunities + 2.0. Rates are "
                "case-weighted; unweighted counts are also recorded."
            ),
            "controls": (
                "controls report the same upward-revision and false-breakout "
                "rates. The noRoleChange subset (roleChange=false) is the "
                "control rate per eligible no-change event; the all subset is "
                "reported as well. stableRole reports the stable-role "
                "regression view."
            ),
            "denominators": (
                "eligible = authoritative played target outcome with finite "
                "trailing baseline; usable = eligible and usable forecast; "
                "falseBreakoutRateAmongUpward = weighted false cases / "
                "weighted upward cases; falseBreakoutRatePerEligible = "
                "weighted false cases / weighted eligible cases."
            ),
        },
        "byBlock": by_block,
    }


# ---------------------------------------------------------------------------
# Gate status


def _check(observed, required, passed, *, details=None) -> dict:
    payload = {
        "observed": observed,
        "required": required,
        "pass": None if passed is None else bool(passed),
        "inconclusive": passed is None,
    }
    if details:
        payload["details"] = details
    return payload


def _cohort_sample_minimum(name: str, counts: dict) -> dict:
    base = bool(
        counts.get("distinctOutcomes", 0) >= 50
        and counts.get("isoWeeks", 0) >= 4
    )
    result = {
        "minDistinctOutcomes": 50,
        "minIsoWeeks": 4,
        "observedDistinctOutcomes": counts.get("distinctOutcomes", 0),
        "observedIsoWeeks": counts.get("isoWeeks", 0),
        "pass": base,
    }
    if name in ROOKIE_CLAIM_COHORTS:
        seasons = counts.get("rookieSeasons") or counts.get("seasons") or []
        seasons_count = len(seasons)
        distinct = int(counts.get("distinctOutcomes", 0))
        rookie_ok = bool(distinct >= 20 and seasons_count >= 2)
        result["debutEarly"] = {
            "minDistinctOutcomes": 20,
            "minSeasons": 2,
            "observedDistinctOutcomes": distinct,
            "observedSeasons": seasons_count,
            "pass": rookie_ok,
        }
        result["pass"] = bool(base and rookie_ok)
    return result


def _focal_coverage_check(
    state: dict, block: str, arm: str, cohorts: dict
) -> dict:
    components = {}
    cohort_data = cohorts["byBlock"][block]
    for name in FOCAL_COHORTS:
        item = cohort_data.get(name)
        if item is None:
            components[name] = {
                "status": "not_applicable",
                "reason": "cohort_absent",
            }
            continue
        auth = item["eligible"]["authoritative"]
        if auth["cases"] == 0:
            components[name] = {
                "status": "not_applicable",
                "reason": "no_authoritative_eligible_cases",
            }
            continue
        sample = _cohort_sample_minimum(name, auth)
        arm_cov = item["usableCoverage"][arm]
        base_cov = item["usableCoverage"][BASELINE_ARM]
        arm_rate = arm_cov["authoritativeUsableRate"]
        base_rate = base_cov["authoritativeUsableRate"]
        if not sample["pass"]:
            components[name] = {
                "status": "inconclusive",
                "reason": "cohort_below_sample_minimum",
                "sampleMinimum": sample,
                "armUsableRate": arm_rate,
                "baselineUsableRate": base_rate,
            }
            continue
        if arm_rate is None or base_rate is None:
            components[name] = {
                "status": "inconclusive",
                "reason": "missing_coverage_rate",
                "sampleMinimum": sample,
                "armUsableRate": arm_rate,
                "baselineUsableRate": base_rate,
            }
            continue
        ok = bool(arm_rate >= base_rate)
        components[name] = {
            "status": "pass" if ok else "fail",
            "armUsableRate": arm_rate,
            "baselineUsableRate": base_rate,
            "usables": arm_cov["authoritativeUsableCases"],
            "eligible": arm_cov["authoritativeEligibleCases"],
            "baselineUsables": base_cov["authoritativeUsableCases"],
            "sampleMinimum": sample,
        }
    statuses = [component["status"] for component in components.values()]
    if "fail" in statuses:
        passed = False
    elif "inconclusive" in statuses:
        passed = None
    elif "pass" in statuses:
        passed = True
    else:
        passed = None
    return {
        "components": components,
        "evaluatedCohorts": [
            name for name, value in components.items() if value["status"] in ("pass", "fail")
        ],
        "inconclusiveCohorts": [
            name for name, value in components.items() if value["status"] == "inconclusive"
        ],
        "notApplicableCohorts": [
            name for name, value in components.items() if value["status"] == "not_applicable"
        ],
    }


def _core_checks(
    state: dict,
    block: str,
    arm: str,
    *,
    coverage: dict,
    headline: dict,
    paired: dict,
    cohorts: dict,
    early_response: dict,
    false_breakout: dict,
) -> dict:
    checks = {}
    arm_metrics = headline["byBlock"][block]["arms"][arm]
    base_metrics = headline["byBlock"][block]["arms"][BASELINE_ARM]
    arm_fpts = arm_metrics["fpts"]
    base_fpts = base_metrics["fpts"]
    arm_minutes = arm_metrics["minutes"]
    base_minutes = base_metrics["minutes"]
    common_counts = headline["byBlock"][block]["counts"]
    block_counts = coverage["byBlock"][block]
    block_sample = _check(
        {
            "distinctOutcomes": block_counts["authoritativeDistinctOutcomes"],
            "isoWeeks": block_counts["authoritativeIsoWeeks"],
        },
        {"minDistinctOutcomes": 500, "minIsoWeeks": 8},
        bool(
            block_counts["authoritativeDistinctOutcomes"] >= 500
            and block_counts["authoritativeIsoWeeks"] >= 8
        ),
    )
    common_sample = _check(
        {
            "distinctOutcomes": common_counts["distinctOutcomes"],
            "isoWeeks": common_counts["isoWeeks"],
        },
        {"minDistinctOutcomes": 500, "minIsoWeeks": 8},
        bool(
            common_counts["distinctOutcomes"] >= 500
            and common_counts["isoWeeks"] >= 8
        ),
    )
    checks["sampleMinimaBlock"] = block_sample
    checks["sampleMinimaCommonMatched"] = common_sample
    crps_arm = arm_fpts.get("crps")
    crps_base = base_fpts.get("crps")
    if (
        crps_arm is None
        or crps_base is None
        or not math.isfinite(crps_base)
        or crps_base <= 0
    ):
        relative = None
    else:
        relative = (crps_base - crps_arm) / crps_base
    checks["crpsImprovementAtLeast1pct"] = _check(
        relative,
        0.01,
        None if relative is None else relative >= 0.01,
        details={"baselineCrps": crps_base, "armCrps": crps_arm},
    )
    contrast = paired["byBlock"][block]["contrasts"].get(
        f"{arm}_minus_hmm_current"
    )
    upper = None
    if contrast:
        upper = contrast["weekBlock"]["metrics"].get("crps", {}).get("upper95")
    checks["pairedCrpsUpperBelowZero"] = _check(
        upper,
        0.0,
        None if upper is None else upper < 0.0,
    )
    brier_arm = arm_fpts.get("meanBrier")
    brier_base = base_fpts.get("meanBrier")
    brier_diff = (
        brier_arm - brier_base
        if brier_arm is not None and brier_base is not None
        else None
    )
    checks["strictBrierDeteriorationAtMost0.001"] = _check(
        brier_diff,
        0.001,
        None if brier_diff is None else brier_diff <= 0.001,
        details={"armMeanBrier": brier_arm, "baselineMeanBrier": brier_base},
    )
    coverage_specs = (
        (
            "fptsCoverage50ErrorDeteriorationAtMost0.02",
            "coverage_50",
            0.5,
        ),
        (
            "fptsCoverage80ErrorDeteriorationAtMost0.02",
            "coverage_80",
            0.8,
        ),
        (
            "minutesCoverage50ErrorDeteriorationAtMost0.02",
            "minutesCoverage50",
            0.5,
        ),
        (
            "minutesCoverage80ErrorDeteriorationAtMost0.02",
            "minutesCoverage80",
            0.8,
        ),
    )
    for name, key, nominal in coverage_specs:
        arm_cov = (
            arm_fpts.get(key) if key.startswith(("coverage", "minutes")) and key in arm_fpts
            else arm_minutes.get(key)
        )
        if arm_cov is None:
            arm_cov = arm_fpts.get(key) if key in arm_fpts else arm_minutes.get(key)
        base_cov = (
            base_fpts.get(key) if key in base_fpts else base_minutes.get(key)
        )
        if arm_cov is None or base_cov is None:
            deterioration = None
        else:
            deterioration = abs(arm_cov - nominal) - abs(base_cov - nominal)
        checks[name] = _check(
            deterioration,
            0.02,
            None if deterioration is None else deterioration <= 0.02,
            details={
                "armCoverage": arm_cov,
                "baselineCoverage": base_cov,
                "nominal": nominal,
            },
        )
    minutes_mae_arm = arm_minutes.get("minutesMedianMae")
    minutes_mae_base = base_minutes.get("minutesMedianMae")
    if (
        minutes_mae_arm is None
        or minutes_mae_base is None
        or minutes_mae_base <= 0
    ):
        mae_relative = None
    else:
        mae_relative = (minutes_mae_arm - minutes_mae_base) / minutes_mae_base
    checks["minutesMedianMaeDeteriorationAtMost0.5pct"] = _check(
        mae_relative,
        0.005,
        None if mae_relative is None else mae_relative <= 0.005,
        details={
            "armMinutesMedianMae": minutes_mae_arm,
            "baselineMinutesMedianMae": minutes_mae_base,
        },
    )
    # usable-forecast coverage
    arm_cov_block = coverage["byBlock"][block]["perArm"][arm]
    base_cov_block = coverage["byBlock"][block]["perArm"][BASELINE_ARM]
    arm_overall = arm_cov_block["usableRateAuthoritative"]
    base_overall = base_cov_block["usableRateAuthoritative"]
    checks["usableCoverageOverallAtLeast90pct"] = _check(
        arm_overall,
        0.90,
        None if arm_overall is None else arm_overall >= 0.90,
        details={
            "authoritativeEligibleCases": arm_cov_block["authoritativeEligibleCases"],
            "authoritativeUsableCases": arm_cov_block["authoritativeUsableCases"],
            "baselineUsableRate": base_overall,
        },
    )
    focal = _focal_coverage_check(state, block, arm, cohorts)
    focal_passed = None
    statuses = [component["status"] for component in focal["components"].values()]
    if "fail" in statuses:
        focal_passed = False
    elif "inconclusive" in statuses:
        focal_passed = None
    elif "pass" in statuses:
        focal_passed = True
    checks["usableCoverageFocalCohortsAtLeastHmmCurrent"] = _check(
        {
            name: {
                "armUsableRate": component.get("armUsableRate"),
                "baselineUsableRate": component.get("baselineUsableRate"),
                "status": component["status"],
            }
            for name, component in focal["components"].items()
        },
        "arm usable rate >= hmm_current in every focal cohort with adequate sample",
        focal_passed,
        details=focal,
    )
    # role-expansion false breakout
    role_cohort = cohorts["byBlock"][block]["roleExpansion"]
    role_sample = _cohort_sample_minimum(
        "roleExpansion", role_cohort["eligible"]["authoritative"]
    )
    fb_all = false_breakout["byBlock"][block]["caseLevel"]["roleExpansion"][
        "allLeads"
    ]["all"]["arms"]
    fb_arm = fb_all[arm]
    fb_base = fb_all[BASELINE_ARM]
    arm_rate = fb_arm["falseBreakoutRateAmongUpward"]
    base_rate = fb_base["falseBreakoutRateAmongUpward"]
    enough = bool(role_sample["pass"])
    checks["roleExpansionFalseBreakoutAtMost25pct"] = _check(
        arm_rate,
        0.25,
        None if (not enough or arm_rate is None) else arm_rate <= 0.25,
        details={
            "upwardRevisionCases": fb_arm["upwardRevisionCases"],
            "falseBreakoutCases": fb_arm["falseBreakoutCases"],
            "roleExpansionSampleMinimum": role_sample,
        },
    )
    fb_diff = (
        arm_rate - base_rate
        if arm_rate is not None and base_rate is not None
        else None
    )
    checks["roleExpansionFalseBreakoutAtMostHmmCurrentPlus10pp"] = _check(
        fb_diff,
        0.10,
        None
        if (not enough or fb_diff is None)
        else fb_diff <= 0.10,
        details={
            "armRate": arm_rate,
            "baselineRate": base_rate,
        },
    )
    # role-expansion early response
    er_arm = early_response["byBlock"][block]["role"]["expansion"]["arms"][arm]
    er_base = early_response["byBlock"][block]["role"]["expansion"]["arms"][
        BASELINE_ARM
    ]
    er_rate = er_arm["metWithin5Rate"]
    er_base_median = er_base["medianUpdatesToCriterion"]
    dr = None
    if er_rate is not None:
        dr = er_rate - 0.30
    checks["roleExpansionEarlyResponseWithinFiveAtLeast30pct"] = _check(
        er_rate,
        0.30,
        None if er_rate is None else er_rate >= 0.30,
        details={
            "episodesWithUsableForecast": er_arm["episodesWithUsableForecast"],
            "metWithin5": er_arm["metWithin5"],
            "censoredByH5": er_arm["censoredByH5"],
            "censoredInsufficientForecasts": er_arm[
                "censoredInsufficientForecasts"
            ],
            "baselineRate": er_base["metWithin5Rate"],
        },
    )
    arm_median = er_arm["medianUpdatesToCriterion"]
    if er_arm["episodesWithUsableForecast"] == 0 or er_base["episodesWithUsableForecast"] == 0:
        median_ok = None
    elif er_base_median is None:
        median_ok = None
    elif arm_median is None:
        median_ok = False
    else:
        median_ok = arm_median <= er_base_median
    checks["roleExpansionEarlyResponseMedianUpdatesNoWorseThanHmmCurrent"] = _check(
        arm_median,
        f"<= {er_base_median}" if er_base_median is not None else None,
        median_ok,
        details={
            "baselineMedianUpdates": er_base_median,
            "armMedianUpdates": arm_median,
            "baselineEpisodes": er_base["episodesWithUsableForecast"],
        },
    )
    return checks


def _dispersion_checks(
    state: dict,
    block: str,
    arm: str,
    *,
    coverage: dict,
    headline: dict,
) -> dict:
    checks = {}
    arm_metrics = headline["byBlock"][block]["arms"][arm]
    base_metrics = headline["byBlock"][block]["arms"][BASELINE_ARM]
    arm_fpts = arm_metrics["fpts"]
    base_fpts = base_metrics["fpts"]
    arm_minutes = arm_metrics["minutes"]
    base_minutes = base_metrics["minutes"]
    block_counts = coverage["byBlock"][block]
    common_counts = headline["byBlock"][block]["counts"]
    checks["sampleMinimaBlock"] = _check(
        {
            "distinctOutcomes": block_counts["authoritativeDistinctOutcomes"],
            "isoWeeks": block_counts["authoritativeIsoWeeks"],
        },
        {"minDistinctOutcomes": 500, "minIsoWeeks": 8},
        bool(
            block_counts["authoritativeDistinctOutcomes"] >= 500
            and block_counts["authoritativeIsoWeeks"] >= 8
        ),
    )
    checks["sampleMinimaCommonMatched"] = _check(
        {
            "distinctOutcomes": common_counts["distinctOutcomes"],
            "isoWeeks": common_counts["isoWeeks"],
        },
        {"minDistinctOutcomes": 500, "minIsoWeeks": 8},
        bool(
            common_counts["distinctOutcomes"] >= 500
            and common_counts["isoWeeks"] >= 8
        ),
    )
    crps_arm = arm_fpts.get("crps")
    crps_base = base_fpts.get("crps")
    deterioration = (
        (crps_arm - crps_base) / crps_base
        if crps_arm is not None
        and crps_base is not None
        and crps_base > 0
        else None
    )
    checks["dispersionCrpsDeteriorationAtMost0.5pct"] = _check(
        deterioration,
        0.005,
        None if deterioration is None else deterioration <= 0.005,
        details={"armCrps": crps_arm, "baselineCrps": crps_base},
    )
    brier_arm = arm_fpts.get("meanBrier")
    brier_base = base_fpts.get("meanBrier")
    brier_diff = (
        brier_arm - brier_base
        if brier_arm is not None and brier_base is not None
        else None
    )
    checks["dispersionStrictBrierDeteriorationAtMost0.001"] = _check(
        brier_diff,
        0.001,
        None if brier_diff is None else brier_diff <= 0.001,
        details={"armMeanBrier": brier_arm, "baselineMeanBrier": brier_base},
    )
    arm_cov_fpts = arm_fpts.get("coverage_80")
    arm_cov_minutes = arm_minutes.get("minutesCoverage80")
    base_cov_fpts = base_fpts.get("coverage_80")
    base_cov_minutes = base_minutes.get("minutesCoverage80")
    if None in (arm_cov_fpts, arm_cov_minutes, base_cov_fpts, base_cov_minutes):
        reduction = None
        arm_abs80 = None
        base_abs80 = None
    else:
        arm_abs80 = (
            abs(arm_cov_fpts - 0.8) + abs(arm_cov_minutes - 0.8)
        ) / 2.0
        base_abs80 = (
            abs(base_cov_fpts - 0.8) + abs(base_cov_minutes - 0.8)
        ) / 2.0
        reduction = base_abs80 - arm_abs80
    checks["dispersionMeanAbs80CoverageErrorReductionAtLeast2pp"] = _check(
        reduction,
        0.02,
        None if reduction is None else reduction >= 0.02,
        details={
            "armMeanAbs80Error": arm_abs80,
            "baselineMeanAbs80Error": base_abs80,
            "armFptsCoverage80": arm_cov_fpts,
            "armMinutesCoverage80": arm_cov_minutes,
            "baselineFptsCoverage80": base_cov_fpts,
            "baselineMinutesCoverage80": base_cov_minutes,
        },
    )
    return checks


def _block_status(checks: dict, prerequisites: dict) -> dict:
    applicable = list(checks)
    failed = [name for name in applicable if checks[name]["pass"] is False]
    inconclusive = [name for name in applicable if checks[name]["pass"] is None]
    sample_names = [
        "sampleMinimaBlock",
        "sampleMinimaCommonMatched",
    ]
    sample_ok = all(
        checks.get(name, {}).get("pass") is True
        for name in sample_names
        if name in checks
    )
    if not prerequisites.get("freezePresent", False):
        status = "inconclusive"
    elif not sample_ok:
        status = "inconclusive"
    elif failed:
        status = "fail"
    elif inconclusive:
        status = "inconclusive"
    else:
        status = "pass"
    return {
        "status": status,
        "failedChecks": failed,
        "inconclusiveChecks": inconclusive,
        "sampleMinimaMet": bool(sample_ok),
        "checks": checks,
    }


def _freeze_prerequisites(state: dict, freeze_info: dict) -> dict:
    opened = None
    freeze = state.get("freeze") or {}
    if isinstance(freeze, dict) and "confirmationOutcomesOpened" in freeze:
        opened = bool(freeze.get("confirmationOutcomesOpened"))
    return {
        "freezePresent": bool(freeze_info.get("present")),
        "freezePath": freeze_info.get("path"),
        "freezeSha256": freeze_info.get("sha256"),
        "freezeConfirmationOutcomesOpened": opened,
        "freezeDeclaresUnopenedConfirmation": (
            None if opened is None else (opened is False)
        ),
    }


def build_gate_status(
    state: dict,
    *,
    coverage: dict,
    headline: dict,
    paired: dict,
    cohorts: dict,
    early_response: dict,
    false_breakout: dict,
    freeze_info: dict,
) -> dict:
    prerequisites = _freeze_prerequisites(state, freeze_info)
    arms_payload = {}
    for arm in ARMS:
        role = ARM_ROLES[arm]
        candidate = arm in CANDIDATE_ARMS
        if arm == BASELINE_ARM:
            arms_payload[arm] = {
                "role": role,
                "candidate": False,
                "criteriaSet": "none",
                "blocks": {
                    block: {
                        "status": "baseline",
                        "checks": {},
                        "failedChecks": [],
                        "inconclusiveChecks": [],
                        "sampleMinimaMet": None,
                    }
                    for block in GATE_BLOCKS
                },
                "status": "not_applicable",
                "referenceStatus": "not_applicable",
                "earnsProspectiveTest": False,
                "decision": "baseline_arm",
                "reasons": ["baselineArm"],
            }
            continue
        blocks_payload = {}
        if arm in CANDIDATE_ARMS and arm == "hmm_dispersion":
            criteria_set = "dispersion"
        else:
            criteria_set = "core"
        for block in GATE_BLOCKS:
            if criteria_set == "dispersion":
                checks = _dispersion_checks(
                    state,
                    block,
                    arm,
                    coverage=coverage,
                    headline=headline,
                )
                informational = _core_checks(
                    state,
                    block,
                    arm,
                    coverage=coverage,
                    headline=headline,
                    paired=paired,
                    cohorts=cohorts,
                    early_response=early_response,
                    false_breakout=false_breakout,
                )
            else:
                checks = _core_checks(
                    state,
                    block,
                    arm,
                    coverage=coverage,
                    headline=headline,
                    paired=paired,
                    cohorts=cohorts,
                    early_response=early_response,
                    false_breakout=false_breakout,
                )
                informational = {}
            if arm == "online_update":
                arm_metrics = headline["byBlock"][block]["arms"][arm]["fpts"]
                pooled_metrics = headline["byBlock"][block]["arms"][POOLED_ARM]["fpts"]
                crps_arm = arm_metrics.get("crps")
                crps_pooled = pooled_metrics.get("crps")
                relative = (
                    (crps_pooled - crps_arm) / crps_pooled
                    if crps_arm is not None
                    and crps_pooled is not None
                    and crps_pooled > 0
                    else None
                )
                checks["onlineVsPooledCrpsImprovementAtLeast0.5pct"] = _check(
                    relative,
                    0.005,
                    None if relative is None else relative >= 0.005,
                    details={
                        "onlineCrps": crps_arm,
                        "pooledFixedCrps": crps_pooled,
                    },
                )
                contrast = paired["byBlock"][block]["contrasts"].get(
                    "online_update_minus_pooled_fixed"
                )
                upper = (
                    contrast["weekBlock"]["metrics"].get("crps", {}).get("upper95")
                    if contrast
                    else None
                )
                checks["onlineVsPooledPairedCrpsUpperBelowZero"] = _check(
                    upper,
                    0.0,
                    None if upper is None else upper < 0.0,
                )
            block_result = _block_status(checks, prerequisites)
            if arm == "hmm_dispersion" and informational:
                informational_failed = [
                    name
                    for name, value in informational.items()
                    if value["pass"] is False
                ]
                informational_inconclusive = [
                    name
                    for name, value in informational.items()
                    if value["pass"] is None
                ]
                block_result["informationalChecks"] = informational
                block_result["informationalFailedChecks"] = informational_failed
                block_result["informationalInconclusiveChecks"] = (
                    informational_inconclusive
                )
                block_result["note"] = (
                    "core criteria are informational for hmm_dispersion; the "
                    "applied decision checks are the interval-calibration "
                    "criteria plus sample minima and freeze prerequisites"
                )
            blocks_payload[block] = block_result
        statuses = [blocks_payload[block]["status"] for block in GATE_BLOCKS]
        if "fail" in statuses:
            reference_status = "fail"
        elif "inconclusive" in statuses:
            reference_status = "inconclusive"
        else:
            reference_status = "pass"
        earns = bool(candidate and reference_status == "pass")
        if not candidate:
            decision = "not_candidate"
        elif reference_status == "pass":
            decision = "earns_prospective_test"
        elif reference_status == "fail":
            decision = "does_not_earn"
        else:
            decision = "inconclusive"
        reasons = []
        if not candidate:
            reasons.append(f"notACandidateArm:{role}")
        for block in GATE_BLOCKS:
            for name in blocks_payload[block]["failedChecks"]:
                reasons.append(f"{block}:failed:{name}")
            for name in blocks_payload[block]["inconclusiveChecks"]:
                reasons.append(f"{block}:inconclusive:{name}")
        if not prerequisites["freezePresent"]:
            reasons.append("freezeMissing")
        if prerequisites.get("freezeConfirmationOutcomesOpened") is True:
            reasons.append("freezeDeclaresConfirmationOutcomesOpened")
        arms_payload[arm] = {
            "role": role,
            "candidate": candidate,
            "criteriaSet": criteria_set,
            "blocks": blocks_payload,
            "referenceStatus": reference_status,
            "status": reference_status,
            "earnsProspectiveTest": earns,
            "decision": decision,
            "reasons": sorted(set(reasons)),
        }
    return {
        "activationAllowed": False,
        "candidateArms": list(CANDIDATE_ARMS),
        "blocksEvaluated": list(GATE_BLOCKS),
        "criteriaSource": _display_path(PLAN_PATH),
        "prerequisites": prerequisites,
        "arms": arms_payload,
        "earnsProspectiveTest": {
            arm: payload["earnsProspectiveTest"]
            for arm, payload in arms_payload.items()
        },
        "notes": (
            "A candidate earns a larger prospective test only if both "
            "confirmation and final_validation blocks pass all applicable "
            "checks; insufficient samples or missing prerequisites make a "
            "block inconclusive, never a pass. activationAllowed is always "
            "false; no serving default changes."
        ),
    }


# ---------------------------------------------------------------------------
# Case labels and markdown tables


def _case_label_row(state: dict, index: int, common_mask: np.ndarray) -> dict:
    case = state["cases"][index]
    row = dict(case)
    row.update(
        {
            "caseId": str(state["case_ids"][index]),
            "outcomeId": str(state["outcome_ids"][index]),
            "targetDate": str(state["target_dates"][index]),
            "origin": str(state["origins"][index]),
            "gameId": str(state["game_ids"][index]),
            "playerId": str(state["player_ids"][index]),
            "leadOffsetDays": (
                int(state["lead_offsets"][index])
                if state["lead_offsets"][index] >= 0
                else None
            ),
            "block": str(state["blocks"][index]),
            "caseWeight": float(state["weights"][index]),
            "eligible": bool(state["eligible"][index]),
            "eligibilityReasons": state["eligibility_reasons"][index],
            "outcomeState": str(state["outcome_state"][index]),
            "outcomeReason": str(state["outcome_reason"][index]),
            "outcomeCategory": str(state["outcome_category"][index]),
            "actualFpts": (
                float(state["actual_fpts"][index])
                if np.isfinite(state["actual_fpts"][index])
                else None
            ),
            "actualMinutes": (
                float(state["actual_minutes"][index])
                if np.isfinite(state["actual_minutes"][index])
                else None
            ),
            "actualFga": (
                float(state["actual_opp"]["fga"][index])
                if np.isfinite(state["actual_opp"]["fga"][index])
                else None
            ),
            "actualFg3a": (
                float(state["actual_opp"]["fg3a"][index])
                if np.isfinite(state["actual_opp"]["fg3a"][index])
                else None
            ),
            "actualFta": (
                float(state["actual_opp"]["fta"][index])
                if np.isfinite(state["actual_opp"]["fta"][index])
                else None
            ),
            "actualAst": (
                float(state["actual_opp"]["ast"][index])
                if np.isfinite(state["actual_opp"]["ast"][index])
                else None
            ),
            "actualOpportunities": (
                float(state["actual_opp_total"][index])
                if np.isfinite(state["actual_opp_total"][index])
                else None
            ),
            "season": str(state["seasons"][index]),
            "rookieSeason": str(state["rookie_seasons"][index]),
            "roleEpisodeKey": (
                role_episode_key(state, index)
                if state["attrs"]["role_direction"][index]
                or state["attrs"]["role_fc_idx"][index] >= 0
                else None
            ),
            "returnEpisodeKey": (
                return_episode_key(state, index)
                if state["attrs"]["injury_return"][index]
                else None
            ),
            "headlineCommonMatched": bool(common_mask[index]),
        }
    )
    for arm in ARMS:
        arm_data = state["arm_data"][arm]
        row[f"{arm}Present"] = bool(arm_data.present[index])
        row[f"{arm}Usable"] = bool(arm_data.usable[index])
        row[f"{arm}Fallback"] = bool(arm_data.fallback[index])
        row[f"{arm}Unavailable"] = bool(arm_data.unavailable[index])
        row[f"{arm}Status"] = str(arm_data.status[index])
        row[f"{arm}ForecastBasis"] = str(arm_data.basis[index])
    return row


def _fmt(value, digits: int = 6) -> str:
    if value is None:
        return "—"
    if isinstance(value, (bool, np.bool_)):
        return "yes" if bool(value) else "no"
    try:
        number = float(value)
    except (TypeError, ValueError):
        return str(value)
    if not math.isfinite(number):
        return "—"
    if digits == 0:
        return f"{number:.0f}"
    return f"{number:.{digits}f}"


def _fmt_int(value) -> str:
    if value is None:
        return "—"
    try:
        return str(int(value))
    except (TypeError, ValueError):
        return str(value)


def _fmt_ci(metric: dict | None, digits: int = 5) -> str:
    if not metric:
        return "—"
    point = metric.get("point")
    lower = metric.get("lower95")
    upper = metric.get("upper95")
    return f"{_fmt(point, digits)} [{_fmt(lower, digits)}, {_fmt(upper, digits)}]"


def _metric(paired_payload: dict, contrast: str, scope: str, name: str):
    try:
        return paired_payload["contrasts"][contrast][scope]["metrics"][name]
    except (KeyError, TypeError):
        return None


def _md_table(headers: list[str], rows: list[list[str]]) -> list[str]:
    lines = [
        "| " + " | ".join(headers) + " |",
        "|" + "|".join(["---"] + ["---:"] * (len(headers) - 1)) + "|",
    ]
    for row in rows:
        lines.append("| " + " | ".join(str(cell) for cell in row) + " |")
    return lines


def build_tables(scorecard: dict) -> str:
    meta = scorecard["metadata"]
    coverage = scorecard["coverage"]
    headline = scorecard["headline"]
    paired = scorecard["paired"]
    cohorts = scorecard["cohorts"]
    early = scorecard["earlyResponse"]
    false_breakout = scorecard["falseBreakout"]
    gate = scorecard["gateStatus"]
    gate_blocks = list(GATE_BLOCKS)
    lines = [
        "# Task 2 online role-update backtest: scorecard tables",
        "",
        "**Retrospective, non-authoritative diagnostic only. "
        "`activationAllowed=false`; no serving default changes.**",
        "",
        f"Generated: {meta['generatedAtUtc']}  ",
        f"Freeze: `{meta['freeze']['path']}` "
        f"(SHA-256 `{meta['freeze']['sha256']}`)"
        if meta["freeze"].get("present")
        else f"Freeze: `{meta['freeze']['path']}` (not present at grading time)",
        "",
        "Headline and coverage tables cover every scored block. Paired, cohort, "
        "early-response, false-breakout and gate tables emphasise the two gate "
        "blocks (`confirmation`, `final_validation`); full per-block detail "
        "for `development` and `diagnostic_repeat` is in `scorecard.json`.",
        "",
        "## Coverage",
        "",
    ]
    block_rows = []
    for block in BLOCKS:
        item = coverage["byBlock"][block]
        common = item["headlineCommonMatched"]
        block_rows.append(
            [
                block,
                _fmt_int(item["eligibleCases"]),
                _fmt_int(item["distinctOutcomes"]),
                _fmt_int(item["authoritativePlayed"]),
                _fmt_int(item["provisionalPlayed"]),
                _fmt_int(item["verifiedDnp"]),
                _fmt_int(item["missing"]),
                _fmt_int(common["cases"]),
                _fmt_int(common["distinctOutcomes"]),
                _fmt_int(common["isoWeeks"]),
                _fmt(common["weightSum"], 3),
            ]
        )
    lines += _md_table(
        [
            "Block",
            "Eligible cases",
            "Distinct outcomes",
            "Authoritative",
            "Provisional",
            "Verified DNP",
            "Missing",
            "Common cases",
            "Common outcomes",
            "Common ISO weeks",
            "Common weight",
        ],
        block_rows,
    )
    lines += ["", "### Per-arm forecast coverage (overall)", ""]
    arm_rows = []
    for arm in ARMS:
        item = coverage["overall"]["perArm"][arm]
        arm_rows.append(
            [
                arm,
                _fmt_int(item["presentCases"]),
                _fmt_int(item["usableCases"]),
                _fmt_int(item["fallbackCases"]),
                _fmt_int(item["unavailableCases"]),
                _fmt_int(item["invalidDrawsCases"]),
                _fmt(item["usableRateAuthoritative"], 4),
                _fmt(item["usableRateAllEligible"], 4),
                _fmt_int(item["authoritativeUsableCases"]),
                _fmt_int(item["authoritativeEligibleCases"]),
            ]
        )
    lines += _md_table(
        [
            "Arm",
            "Present",
            "Usable",
            "Fallback",
            "Unavailable",
            "Invalid draws",
            "Usable rate (auth)",
            "Usable rate (all)",
            "Auth usable",
            "Auth eligible",
        ],
        arm_rows,
    )
    lines += ["", "## Headline (common matched authoritative played cases)", ""]
    headline_rows = []
    for block in BLOCKS:
        for arm in ARMS:
            payload = headline["byBlock"][block]["arms"][arm]
            fpts = payload["fpts"]
            minutes = payload["minutes"]
            opp = payload["opportunity"]["medianAbsoluteError"]
            headline_rows.append(
                [
                    block,
                    arm,
                    _fmt_int(payload["counts"]["cases"]),
                    _fmt(fpts.get("crps"), 5),
                    _fmt(fpts.get("medianMae"), 5),
                    _fmt(fpts.get("coverage_50"), 4),
                    _fmt(fpts.get("coverage_80"), 4),
                    _fmt(fpts.get("width_50"), 4),
                    _fmt(fpts.get("width_80"), 4),
                    _fmt(fpts.get("meanBrier"), 5),
                    _fmt(minutes.get("minutesMedianMae"), 5),
                    _fmt(minutes.get("minutesCoverage50"), 4),
                    _fmt(minutes.get("minutesCoverage80"), 4),
                    _fmt(opp.get("fga"), 4),
                    _fmt(opp.get("fg3a"), 4),
                    _fmt(opp.get("fta"), 4),
                    _fmt(opp.get("ast"), 4),
                ]
            )
    lines += _md_table(
        [
            "Block",
            "Arm",
            "Cases",
            "FPTS CRPS",
            "FPTS med MAE",
            "FPTS cov50",
            "FPTS cov80",
            "FPTS w50",
            "FPTS w80",
            "Mean Brier",
            "Min med MAE",
            "Min cov50",
            "Min cov80",
            "FGA MAE",
            "FG3A MAE",
            "FTA MAE",
            "AST MAE",
        ],
        headline_rows,
    )
    lines += [
        "",
        "Strict-threshold Brier scores by threshold are in `scorecard.json` "
        "(`headline.byBlock[*].arms[*].fpts.brier_*`). Opportunity per-minute "
        "errors and denominators are in "
        "`headline.byBlock[*].arms[*].opportunity`.",
        "",
        "## Paired differences (anchor-arm contrasts)",
        "",
        "Week-block bootstrap: ISO-week blocks of target date, 2,000 "
        "replicates, seed 20261220, case weights. Player-cluster: whole "
        "player IDs resampled with the same seed/replicates. Values are "
        "`left minus right`; negative CRPS/minutes MAE/Brier is better.",
        "",
        "### CRPS",
        "",
    ]
    crps_rows = []
    brier_rows = []
    fpts_cov_rows = []
    min_cov_rows = []
    for block in gate_blocks:
        block_paired = paired["byBlock"][block]
        for key, _left, _right in PAIRED_CONTRASTS:
            contrast = block_paired["contrasts"].get(key)
            if not contrast:
                continue
            crps = contrast["weekBlock"]["metrics"].get("crps", {})
            player_crps = contrast["playerCluster"]["metrics"].get("crps", {})
            upper = crps.get("upper95")
            crps_rows.append(
                [
                    block,
                    key,
                    _fmt(crps.get("point"), 5),
                    _fmt_ci(crps, 5),
                    _fmt_ci(player_crps, 5),
                    _fmt(upper < 0 if upper is not None else None),
                ]
            )
            brier = contrast["weekBlock"]["metrics"].get("meanBrier", {})
            mae = contrast["weekBlock"]["metrics"].get("minutesMedianMae", {})
            brier_rows.append(
                [
                    block,
                    key,
                    _fmt_ci(brier, 5),
                    _fmt_ci(mae, 5),
                ]
            )
            fpts_cov_rows.append(
                [
                    block,
                    key,
                    _fmt_ci(contrast["weekBlock"]["metrics"].get("coverage_50"), 4),
                    _fmt_ci(contrast["weekBlock"]["metrics"].get("coverage_80"), 4),
                    _fmt(contrast["weekBlock"]["metrics"].get("width_50", {}).get("point"), 4),
                    _fmt(contrast["weekBlock"]["metrics"].get("width_80", {}).get("point"), 4),
                ]
            )
            min_cov_rows.append(
                [
                    block,
                    key,
                    _fmt_ci(contrast["weekBlock"]["metrics"].get("minutesCoverage50"), 4),
                    _fmt_ci(contrast["weekBlock"]["metrics"].get("minutesCoverage80"), 4),
                    _fmt(contrast["weekBlock"]["metrics"].get("minutesWidth50", {}).get("point"), 4),
                    _fmt(contrast["weekBlock"]["metrics"].get("minutesWidth80", {}).get("point"), 4),
                ]
            )
    lines += _md_table(
        [
            "Block",
            "Contrast",
            "CRPS point",
            "Week-block 95% CI",
            "Player-cluster 95% CI",
            "Week upper < 0",
        ],
        crps_rows,
    )
    lines += ["", "### Mean Brier and minutes median MAE", ""]
    lines += _md_table(
        [
            "Block",
            "Contrast",
            "Mean Brier Δ (95% CI)",
            "Minutes MAE Δ (95% CI)",
        ],
        brier_rows,
    )
    lines += ["", "### FPTS coverage and width", ""]
    lines += _md_table(
        [
            "Block",
            "Contrast",
            "Cov50 Δ (95% CI)",
            "Cov80 Δ (95% CI)",
            "Width50 Δ",
            "Width80 Δ",
        ],
        fpts_cov_rows,
    )
    lines += ["", "### Minutes coverage and width", ""]
    lines += _md_table(
        [
            "Block",
            "Contrast",
            "Min cov50 Δ (95% CI)",
            "Min cov80 Δ (95% CI)",
            "Min width50 Δ",
            "Min width80 Δ",
        ],
        min_cov_rows,
    )
    lines += ["", "## Cohorts", ""]
    for block in gate_blocks:
        lines += [f"### {block}", ""]
        cohort_rows = []
        for name in COHORT_ORDER:
            item = cohorts["byBlock"][block][name]
            counts = item["counts"]
            if counts["cases"] == 0 and item["eligible"]["authoritative"]["cases"] == 0:
                continue
            arms = item["arms"]
            online_minus_pooled = (
                item["paired"]["contrasts"]
                .get("online_update_minus_pooled_fixed", {})
                .get("weekBlock", {})
                .get("metrics", {})
                .get("crps", {})
            )
            online_cov = item["usableCoverage"]["online_update"]
            base_cov = item["usableCoverage"][BASELINE_ARM]
            cohort_rows.append(
                [
                    name,
                    _fmt_int(item["eligible"]["authoritative"]["cases"]),
                    _fmt_int(counts["cases"]),
                    _fmt_int(counts["distinctOutcomes"]),
                    _fmt_int(counts["isoWeeks"]),
                    _fmt(counts["weightSum"], 2),
                    _fmt(item["claimability"]["claimableSubgroup"]),
                    _fmt(arms[BASELINE_ARM]["fpts"].get("crps"), 5),
                    _fmt(arms[POOLED_ARM]["fpts"].get("crps"), 5),
                    _fmt(arms["online_update"]["fpts"].get("crps"), 5),
                    _fmt_ci(online_minus_pooled, 5),
                    _fmt(arms[BASELINE_ARM]["minutes"].get("minutesMedianMae"), 5),
                    _fmt(arms["online_update"]["minutes"].get("minutesMedianMae"), 5),
                    _fmt(base_cov["authoritativeUsableRate"], 4),
                    _fmt(online_cov["authoritativeUsableRate"], 4),
                ]
            )
        if cohort_rows:
            lines += _md_table(
                [
                    "Cohort",
                    "Eligible auth cases",
                    "Common cases",
                    "Common outcomes",
                    "Common weeks",
                    "Weight",
                    "Claimable",
                    "CRPS hmm_current",
                    "CRPS pooled_fixed",
                    "CRPS online_update",
                    "online−pooled CRPS (95% CI)",
                    "MinMAE hmm_current",
                    "MinMAE online_update",
                    "Usable cov hmm_current",
                    "Usable cov online_update",
                ],
                cohort_rows,
            )
        else:
            lines.append("No eligible cohort cases in this block.")
        lines.append("")
    lines += ["## Early response", ""]
    role_rows = []
    for block in gate_blocks:
        for direction in ("expansion", "contraction"):
            for arm in ARMS:
                item = early["byBlock"][block]["role"][direction]["arms"][arm]
                role_rows.append(
                    [
                        block,
                        direction,
                        arm,
                        _fmt_int(item["episodesWithUsableForecast"]),
                        _fmt_int(item["metWithin5"]),
                        _fmt_int(item["censoredByH5"]),
                        _fmt_int(item["censoredInsufficientForecasts"]),
                        _fmt(item["metWithin5Rate"], 4),
                        _fmt(item["medianUpdatesToCriterion"], 2),
                        _fmt(item["medianElapsedDays"], 2),
                    ]
                )
    lines += ["### Role episodes (primary 1-day lead)", ""]
    lines += _md_table(
        [
            "Block",
            "Direction",
            "Arm",
            "Eligible episodes",
            "Met within 5",
            "Censored at h5",
            "Censored incomplete",
            "Met rate",
            "Median updates",
            "Median elapsed days",
        ],
        role_rows,
    )
    lines += ["", "### Rookies (early buckets 1-5)", ""]
    rookie_rows = []
    for block in gate_blocks:
        for arm in ARMS:
            item = early["byBlock"][block]["rookies"]["arms"][arm]
            rookie_rows.append(
                [
                    block,
                    arm,
                    _fmt_int(item["eligiblePlayers"]),
                    _fmt_int(item["evaluablePlayers"]),
                    _fmt_int(item["metWithin5"]),
                    _fmt_int(item["censoredByBucket5"]),
                    _fmt_int(item["censoredInsufficientForecasts"]),
                    _fmt(item["metWithin5Rate"], 4),
                    _fmt(item["medianUpdatesToCriterion"], 2),
                    _fmt(item["medianElapsedDays"], 2),
                ]
            )
    lines += _md_table(
        [
            "Block",
            "Arm",
            "Eligible players",
            "Evaluable",
            "Met",
            "Censored at bucket 5",
            "Censored incomplete",
            "Met rate",
            "Median bucket",
            "Median elapsed days",
        ],
        rookie_rows,
    )
    lines += ["", "### Injury returns (h0-h5)", ""]
    return_rows = []
    for block in gate_blocks:
        for arm in ARMS:
            item = early["byBlock"][block]["returns"]["arms"][arm]
            return_rows.append(
                [
                    block,
                    arm,
                    _fmt_int(item["eligibleEpisodes"]),
                    _fmt_int(item["evaluableEpisodes"]),
                    _fmt_int(item["metByH5"]),
                    _fmt_int(item["censoredByH5"]),
                    _fmt_int(item["censoredInsufficientForecasts"]),
                    _fmt(item["metRate"], 4),
                    _fmt(item["medianFirstHorizonMet"], 2),
                    _fmt(item["medianElapsedDays"], 2),
                ]
            )
    lines += _md_table(
        [
            "Block",
            "Arm",
            "Eligible episodes",
            "Evaluable",
            "Met by h5",
            "Censored at h5",
            "Censored incomplete",
            "Met rate",
            "Median first horizon",
            "Median elapsed days",
        ],
        return_rows,
    )
    lines += ["", "## False breakout / overreaction", ""]
    fb_rows = []
    for block in gate_blocks:
        arms_stats = false_breakout["byBlock"][block]["caseLevel"][
            "roleExpansion"
        ]["allLeads"]["all"]["arms"]
        for arm in ARMS:
            item = arms_stats[arm]
            fb_rows.append(
                [
                    block,
                    arm,
                    _fmt_int(item["eligibleCases"]),
                    _fmt_int(item["usableCases"]),
                    _fmt_int(item["upwardRevisionCases"]),
                    _fmt_int(item["falseBreakoutCases"]),
                    _fmt(item["falseBreakoutRateAmongUpward"], 4),
                    _fmt(item["falseBreakoutRatePerEligible"], 4),
                    _fmt(item["upwardRevisionRateAmongUsable"], 4),
                ]
            )
    lines += ["### Case-level role expansion", ""]
    lines += _md_table(
        [
            "Block",
            "Arm",
            "Eligible",
            "Usable",
            "Upward revisions",
            "False breakouts",
            "False/upward",
            "False/eligible",
            "Upward/usable",
        ],
        fb_rows,
    )
    lines += [
        "",
        "### Controls (noRoleChange subset, case-weighted)",
        "",
    ]
    control_rows = []
    for block in gate_blocks:
        for cohort in CONTROL_COHORTS:
            arms_stats = false_breakout["byBlock"][block]["caseLevel"][
                cohort
            ]["allLeads"]["noRoleChange"]["arms"]
            for arm in (BASELINE_ARM, "online_update"):
                item = arms_stats[arm]
                control_rows.append(
                    [
                        block,
                        cohort,
                        arm,
                        _fmt_int(item["eligibleCases"]),
                        _fmt(item["upwardRevisionRateAmongUsable"], 4),
                        _fmt(item["falseBreakoutRateAmongUpward"], 4),
                        _fmt(item["falseBreakoutRatePerEligible"], 4),
                    ]
                )
    lines += _md_table(
        [
            "Block",
            "Control cohort",
            "Arm",
            "Eligible",
            "Upward/usable",
            "False/upward",
            "False/eligible (control rate)",
        ],
        control_rows,
    )
    lines += ["", "### Episode-level overreaction (role expansion)", ""]
    episode_rows = []
    for block in gate_blocks:
        episode_arms = false_breakout["byBlock"][block]["episodes"][
            "expansion"
        ]["arms"]
        for arm in ARMS:
            item = episode_arms[arm]
            episode_rows.append(
                [
                    block,
                    arm,
                    _fmt_int(item["episodesTotal"]),
                    _fmt_int(item["episodesWithUpwardRevision"]),
                    _fmt_int(item["followupEvaluableEpisodes"]),
                    _fmt_int(item["sustainedEpisodes"]),
                    _fmt_int(item["falsePositiveEpisodes"]),
                    _fmt_int(item["incompleteFollowupEpisodes"]),
                    _fmt(item["falsePositiveRateAmongEvaluable"], 4),
                ]
            )
    lines += _md_table(
        [
            "Block",
            "Arm",
            "Episodes",
            "With upward revision",
            "Follow-up evaluable",
            "Sustained",
            "False positive",
            "Incomplete follow-up",
            "False/evaluable",
        ],
        episode_rows,
    )
    lines += ["", "## Gate status", ""]
    decision_rows = []
    for arm in ARMS:
        payload = gate["arms"][arm]
        if payload["role"] == "baseline":
            continue
        decision_rows.append(
            [
                arm,
                payload["role"],
                payload["criteriaSet"],
                payload["blocks"]["confirmation"]["status"],
                payload["blocks"]["final_validation"]["status"],
                _fmt(payload["earnsProspectiveTest"]),
                payload["decision"],
                "; ".join(payload["reasons"]) if payload["reasons"] else "—",
            ]
        )
    lines += _md_table(
        [
            "Arm",
            "Role",
            "Criteria",
            "Confirmation",
            "Final validation",
            "Earns prospective test",
            "Decision",
            "Reasons",
        ],
        decision_rows,
    )
    lines += ["", "### Candidate gate facts", ""]
    fact_rows = []
    for arm in CANDIDATE_ARMS:
        for block in gate_blocks:
            block_payload = gate["arms"][arm]["blocks"][block]
            checks = block_payload["checks"]
            def observed(name):
                value = checks.get(name, {}).get("observed")
                if isinstance(value, dict):
                    return value
                return value
            crps_check = checks.get("crpsImprovementAtLeast1pct") or checks.get(
                "dispersionCrpsDeteriorationAtMost0.5pct", {}
            )
            upper_check = checks.get("pairedCrpsUpperBelowZero", {})
            brier_check = checks.get("strictBrierDeteriorationAtMost0.001") or checks.get(
                "dispersionStrictBrierDeteriorationAtMost0.001", {}
            )
            mae_check = checks.get(
                "minutesMedianMaeDeteriorationAtMost0.5pct", {}
            )
            usable_check = checks.get("usableCoverageOverallAtLeast90pct", {})
            fb_check = checks.get(
                "roleExpansionFalseBreakoutAtMost25pct", {}
            )
            er_check = checks.get(
                "roleExpansionEarlyResponseWithinFiveAtLeast30pct", {}
            )
            er_med_check = checks.get(
                "roleExpansionEarlyResponseMedianUpdatesNoWorseThanHmmCurrent", {}
            )
            online_check = checks.get(
                "onlineVsPooledCrpsImprovementAtLeast0.5pct", {}
            )
            online_upper = checks.get(
                "onlineVsPooledPairedCrpsUpperBelowZero", {}
            )
            fact_rows.append(
                [
                    arm,
                    block,
                    block_payload["status"],
                    _fmt(crps_check.get("observed"), 5),
                    _fmt(upper_check.get("observed"), 5),
                    _fmt(brier_check.get("observed"), 6),
                    _fmt(mae_check.get("observed"), 5),
                    _fmt(usable_check.get("observed"), 4),
                    _fmt(fb_check.get("observed"), 4),
                    _fmt(er_check.get("observed"), 4),
                    _fmt(er_med_check.get("observed"), 2),
                    _fmt(online_check.get("observed"), 5),
                    _fmt(online_upper.get("observed"), 5),
                ]
            )
    lines += _md_table(
        [
            "Arm",
            "Block",
            "Status",
            "CRPS rel change",
            "CRPS upper95",
            "Brier Δ",
            "MinMAE rel Δ",
            "Usable overall",
            "FB rate",
            "ER met rate",
            "ER median updates",
            "Online vs pooled CRPS rel",
            "Online vs pooled upper95",
        ],
        fact_rows,
    )
    lines += [
        "",
        "All gate checks, failed/inconclusive names, sample minima and "
        "prerequisites are in `scorecard.json` under `gateStatus`. "
        "`activationAllowed` is **false** for every arm.",
        "",
        "## Reproduction",
        "",
        "```bash",
        *scorecard["reproduction"]["commands"],
        "```",
        "",
        "Input and output hashes are recorded in `scorecard.json` "
        "(`metadata.inputs`, `reproduction`).",
        "",
    ]
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Main


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cases", type=Path, default=DEFAULT_CASES)
    parser.add_argument("--outcomes", type=Path, default=DEFAULT_OUTCOMES)
    parser.add_argument("--episodes", type=Path, default=DEFAULT_EPISODES)
    parser.add_argument("--predictions", type=Path, default=DEFAULT_PREDICTIONS)
    parser.add_argument("--freeze", type=Path, default=DEFAULT_FREEZE)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument(
        "--tables",
        type=Path,
        default=None,
        help="markdown tables path (default: <output-dir>/tables.md)",
    )
    parser.add_argument(
        "--replicates", type=int, default=BOOTSTRAP_REPLICATES
    )
    parser.add_argument("--seed", type=int, default=BOOTSTRAP_SEED)
    return parser


def _resolve_outcomes_path(args, warnings: list[str]) -> Path:
    if args.outcomes.exists():
        return args.outcomes
    candidates = [
        args.cases.parent / "outcomes.jsonl.gz",
        args.cases.parent.parent / "dataset" / "outcomes.jsonl.gz",
    ]
    for candidate in candidates:
        if candidate.exists():
            warnings.append(
                f"outcomes path {args.outcomes} missing; using {candidate}"
            )
            return candidate
    raise FileNotFoundError(
        f"outcomes file not found: {args.outcomes} (also tried {candidates})"
    )


def _load_freeze(path: Path, warnings: list[str]) -> tuple[dict | None, dict]:
    info = {
        "path": _display_path(path),
        "sha256": None,
        "present": False,
        "bytes": None,
        "confirmationOutcomesOpened": None,
    }
    if not path.exists():
        warnings.append(f"freeze manifest not found at {path}")
        return None, info
    payload = json.loads(path.read_text(encoding="utf-8"))
    info.update(
        {
            "sha256": sha256_file(path),
            "present": True,
            "bytes": path.stat().st_size,
            "confirmationOutcomesOpened": (
                payload.get("confirmationOutcomesOpened")
                if isinstance(payload, dict)
                else None
            ),
        }
    )
    return payload, info


def main(argv: list[str] | None = None) -> int:
    parser = build_arg_parser()
    args = parser.parse_args(argv)
    started = time.perf_counter()
    warnings: list[str] = []
    output_dir = args.output_dir
    tables_path = args.tables or (output_dir / "tables.md")
    output_dir.mkdir(parents=True, exist_ok=True)
    tables_path.parent.mkdir(parents=True, exist_ok=True)

    if not args.cases.exists():
        raise FileNotFoundError(
            f"prepared cases not found: {args.cases}. The grader needs "
            "cases/cases.jsonl.gz with the documented cohort fields."
        )
    if not args.predictions.exists():
        raise FileNotFoundError(
            f"predictions not found: {args.predictions}. The grader accepts the "
            "exact npz path via --predictions."
        )
    outcomes_path = _resolve_outcomes_path(args, warnings)
    episodes_path = args.episodes if args.episodes.exists() else None
    if episodes_path is None:
        warnings.append(
            f"optional episodes manifest not found at {args.episodes}; "
            "episode-level follow-up is derived from outcomes"
        )

    cases = load_cases(args.cases)
    outcomes, duplicate_outcomes = load_outcomes(outcomes_path)
    if duplicate_outcomes:
        warnings.append(
            f"{duplicate_outcomes} duplicate outcomeId records in {outcomes_path}; last record kept"
        )
    episodes = list(_read_jsonl_gz(episodes_path)) if episodes_path else []
    freeze, freeze_info = _load_freeze(args.freeze, warnings)
    outcome_cache: dict[str, tuple] = {}
    state = build_case_state(cases, outcomes, outcome_cache, warnings)
    state["freeze"] = freeze
    state["freeze_info"] = freeze_info
    state["episodes"] = episodes
    state["replicates"] = int(args.replicates)
    state["seed"] = int(args.seed)

    process_predictions(state, args.predictions, warnings)
    coverage = build_coverage(state)
    headline = build_headline(state)
    paired = {"byBlock": {}}
    for block in BLOCKS:
        paired["byBlock"][block] = paired_for_mask(
            state["common_mask"] & (state["blocks"] == block),
            state,
            FPTS_FLAT_KEYS + MINUTES_FLAT_KEYS,
            replicates=state["replicates"],
            seed=state["seed"],
        )
    cohorts = build_cohorts(state)
    early_response = build_early_response(state)
    false_breakout = build_false_breakout(state)
    gate_status = build_gate_status(
        state,
        coverage=coverage,
        headline=headline,
        paired=paired,
        cohorts=cohorts,
        early_response=early_response,
        false_breakout=false_breakout,
        freeze_info=freeze_info,
    )

    # Input hashes.
    input_files = {
        "cases": args.cases,
        "outcomes": outcomes_path,
        "predictions": args.predictions,
    }
    if episodes_path is not None:
        input_files["episodes"] = episodes_path
    inputs_payload = {}
    for key, path in input_files.items():
        inputs_payload[key] = {
            "path": _display_path(path),
            "sha256": sha256_file(path),
            "bytes": path.stat().st_size,
        }
    inputs_payload["freeze"] = {
        "path": freeze_info["path"],
        "sha256": freeze_info["sha256"],
        "bytes": freeze_info["bytes"],
        "present": freeze_info["present"],
    }
    if PLAN_PATH.exists():
        inputs_payload["evaluationPlan"] = {
            "path": _display_path(PLAN_PATH),
            "sha256": sha256_file(PLAN_PATH),
            "bytes": PLAN_PATH.stat().st_size,
        }
    script_path = Path(__file__).resolve()
    inputs_payload["graderScript"] = {
        "path": _display_path(script_path),
        "sha256": sha256_file(script_path),
        "bytes": script_path.stat().st_size,
    }
    if episodes_path is not None:
        input_files["episodes"] = episodes_path
    if not args.freeze.exists():
        warnings.append("freeze manifest absent: gate blocks marked inconclusive")

    metadata = {
        "schemaVersion": "online-role-updates-scorecard-1",
        "generatedAtUtc": datetime.now(timezone.utc).isoformat(),
        "graderScript": _display_path(script_path),
        "graderScriptSha256": sha256_file(script_path),
        "freeze": {
            "path": freeze_info["path"],
            "sha256": freeze_info["sha256"],
            "bytes": freeze_info["bytes"],
            "present": freeze_info["present"],
            "confirmationOutcomesOpened": freeze_info["confirmationOutcomesOpened"],
        },
        "inputs": inputs_payload,
        "labels": {
            "retrospective": True,
            "nonAuthoritative": True,
            "authoritative": False,
            "diagnosticOnly": True,
            "historicalReconstruction": True,
            "activationAllowed": False,
            "releaseGateEvidence": False,
            "testOutcomesUsedForTuning": False,
            "testOutcomesUsedForTuningByBlock": {
                "development": True,
                "confirmation": False,
                "final_validation": False,
                "diagnostic_repeat": False,
            },
            "developmentOutcomesUsedForTuning": True,
            "tuningBlocks": ["development"],
            "evaluationBlocks": list(BLOCKS),
            "gateBlocks": list(GATE_BLOCKS),
        },
        "arms": list(ARMS),
        "candidateArms": list(CANDIDATE_ARMS),
        "armRoles": dict(ARM_ROLES),
        "blocks": {
            block: {
                "targetDateStart": BLOCK_WINDOWS[block][0],
                "targetDateEnd": BLOCK_WINDOWS[block][1],
                "scored": True,
                "gateBlock": block in GATE_BLOCKS,
            }
            for block in BLOCKS
        },
        "leadOffsetsDays": list(LEAD_OFFSETS),
        "primaryLeadOffsetDays": PRIMARY_LEAD_OFFSET,
        "drawCount": state["prediction_info"]["drawCount"],
        "caseWeightDefault": DEFAULT_CASE_WEIGHT,
        "predictions": state["prediction_info"],
        "episodesManifest": {
            "path": _display_path(episodes_path) if episodes_path else None,
            "present": bool(episodes_path),
            "recordCount": len(episodes),
            "recordTypes": dict(
                sorted(
                    Counter(str(row.get("recordType")) for row in episodes).items()
                )
            ),
        },
        "warnings": list(warnings),
        "definitions": {
            "caseWeight": (
                "prepared case weight (1/3 per lead origin when all three "
                "origins are present); weighted metric aggregates use it"
            ),
            "headline": (
                "common matched = eligible, authoritative played, finite actual "
                "FPTS/minutes, and usable forecasts for all six arms"
            ),
            "strictThresholds": list(THRESHOLDS),
            "strictThresholdRule": "FPTS > threshold",
            "quantiles": "numpy linear quantiles at 0.10, 0.25, 0.50, 0.75, 0.90",
            "crps": "mean |draw - actual| minus sorted-draw term (Dec helper)",
            "bootstrap": (
                "ISO-week blocks of target date; 2,000 replicates; seed "
                "20261220; ratio estimator with case weights. Player-cluster "
                "sensitivity resamples whole player IDs with the same seed and "
                "replicate count."
            ),
            "opportunity": (
                "forecast opportunity medians are the arm's exported summary "
                "arrays; count MAE over common matched cases with all four "
                "channels finite; per-minute error = |median - actual| / "
                "verified positive actual minutes"
            ),
            "injuryReturnHorizons": "h0 = return game; h1..h5 = next five verified played appearances",
            "roleHorizons": "roleForecastIndex 1..5 = first five eligible target-game forecasts after the trigger",
        },
    }

    scorecard = {
        "schemaVersion": "online-role-updates-scorecard-1",
        "metadata": metadata,
        "coverage": coverage,
        "headline": headline,
        "paired": paired,
        "cohorts": cohorts,
        "earlyResponse": early_response,
        "falseBreakout": false_breakout,
        "gateStatus": gate_status,
    }
    case_labels_path = output_dir / "case-labels.jsonl.gz"
    common_mask = state["common_mask"]
    write_jsonl_gz(
        case_labels_path,
        (_case_label_row(state, index, common_mask) for index in range(state["n"])),
    )

    commands = [
        "cd /home/aether/Documents/fantasy/fantasy-projections",
        "PYTHONDONTWRITEBYTECODE=1 model/.venv/bin/python "
        "implementation/scripts/eval_online_20261230_grade.py "
        "--cases data/eval/20261230/online-role-updates/cases/cases.jsonl.gz "
        "--outcomes data/eval/20261230/online-role-updates/cases/outcomes.jsonl.gz "
        "--episodes data/eval/20261230/online-role-updates/cases/episodes.jsonl.gz "
        "--predictions data/eval/20261230/online-role-updates/predictions/predictions.npz "
        "--freeze implementation/evaluation-run-20261230/online-role-updates/freeze.json "
        "--output-dir data/eval/20261230/online-role-updates/scorecard",
        "PYTHONDONTWRITEBYTECODE=1 model/.venv/bin/python -m "
        "unittest model.test_online_grade",
    ]
    scorecard["reproduction"] = {
        "commands": commands,
        "inputs": inputs_payload,
        "outputs": {
            "caseLabels": {
                "path": _display_path(case_labels_path),
                "sha256": None,
                "bytes": None,
            },
            "tables": {
                "path": _display_path(tables_path),
                "sha256": None,
                "bytes": None,
            },
            "scorecard": {
                "path": _display_path(output_dir / "scorecard.json"),
                "sha256": None,
                "note": "scorecard self-hash omitted; compute externally if needed",
            },
        },
        "environment": {
            "python": sys.version.split()[0],
            "numpy": np.__version__,
            "elapsedSeconds": None,
        },
    }
    tables_text = build_tables(scorecard)
    tables_path.write_text(tables_text, encoding="utf-8")
    scorecard["reproduction"]["outputs"]["caseLabels"].update(
        {
            "sha256": sha256_file(case_labels_path),
            "bytes": case_labels_path.stat().st_size,
        }
    )
    scorecard["reproduction"]["outputs"]["tables"].update(
        {
            "sha256": sha256_file(tables_path),
            "bytes": tables_path.stat().st_size,
        }
    )
    scorecard["reproduction"]["environment"]["elapsedSeconds"] = round(
        time.perf_counter() - started, 3
    )
    write_json(output_dir / "scorecard.json", scorecard)
    summary = {
        "status": "ok",
        "scorecard": str(output_dir / "scorecard.json"),
        "caseLabels": str(case_labels_path),
        "tables": str(tables_path),
        "cases": state["n"],
        "eligibleCases": int(state["eligible"].sum()),
        "commonMatchedCases": int(common_mask.sum()),
        "warnings": len(warnings),
        "elapsedSeconds": round(time.perf_counter() - started, 3),
    }
    print(json.dumps(summary, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
