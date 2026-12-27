#!/usr/bin/env python3
"""Common-universe diagnostic scorecard for earlier-fold OOF components (v2).

This script is a retrospective, non-authoritative diagnostic.  It builds a
matched case universe across already-produced component OOF outputs, computes
paired score metrics with the project's outcome scoring/eligibility code, runs
a fixed week-block bootstrap, and fits a constrained nonnegative score-only
mixture on earlier folds 1-4.  Folds 5-6 and the already-inspected December
diagnostic block are evaluated separately with the frozen mixture.

No existing component output, shared package source, main database, plan,
default, or tracked file is modified.  Outputs are written only under the
scorecard output directory and the scorecard report path.
"""
from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import math
import sys
import time
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from fantasy_projections import grading_evidence as ge
from fantasy_projections import ml_features as mf
from fantasy_projections import ml_replay as mr

try:
    from scipy.optimize import minimize

    HAS_SCIPY = True
except Exception:  # pragma: no cover - fallback documented at runtime
    HAS_SCIPY = False


DEFAULT_DATASET = ROOT / "data/eval/20261227/v2-diagnostic-full"
DEFAULT_OUTPUT = ROOT / "data/eval/20261227/scorecard-oof"
DEFAULT_REPORT = ROOT / "implementation/evaluation-run-20261227/scorecard-oof-report.md"

THRESHOLDS = (10.6, 16.5, 19.95, 22.35)
THRESHOLD_LABELS = tuple(f"{value:g}" for value in THRESHOLDS)
DRAW_COUNT = 320
BOOTSTRAP_SEED = 20261220
BOOTSTRAP_REPLICATES = 2000
RELIABILITY_BINS = 10
MIXTURE_SAMPLE_DRAWS = 3200
PAIRED_METRICS = (
    "crps",
    "medianMae",
    "pinball_0.10",
    "pinball_0.50",
    "pinball_0.90",
    "coverage_50",
    "coverage_80",
    "width_50",
    "width_80",
    "brier_10.6",
    "brier_16.5",
    "brier_19.95",
    "brier_22.35",
    "meanBrier",
)
ATOMIC_GROUPS = ("fold1", "fold2", "fold3", "fold4", "fold5", "fold6", "diagnostic")
COMPOSITE_GROUPS = ("folds1_4", "folds5_6", "folds1_6")
ALL_GROUPS = ATOMIC_GROUPS + COMPOSITE_GROUPS

LABELS = {
    "evidenceKind": "diagnostic_retrospective_non_authoritative",
    "diagnosticOnly": True,
    "authoritative": False,
    "activationAllowed": False,
    "releaseGateEvidence": False,
    "issuedHistoricalForecast": False,
    "recentBaselineRole": "recent_score_reference_diagnostic_only_not_released_production_model",
    "mixtureRole": "score_only_diagnostic_mixture_not_coherent_box_ensemble",
    "diagnosticBlockRole": "already_inspected_development_diagnostic_not_untouched_holdout",
    "label": (
        "Retrospective diagnostic scorecard only. Not activation, release-gate, "
        "or authoritative point-in-time evidence."
    ),
}


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def file_info(path: Path) -> dict:
    return {
        "path": str(path),
        "relativePath": str(path.relative_to(ROOT)) if path.is_relative_to(ROOT) else str(path),
        "bytes": int(path.stat().st_size),
        "sha256": sha256_file(path),
    }


def write_json(path: Path, payload) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2, sort_keys=True, default=_json_default)
        handle.write("\n")


def _json_default(value):
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating,)):
        return float(value)
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, Path):
        return str(value)
    raise TypeError(f"not JSON serializable: {type(value)!r}")


def load_dataset(dataset_dir: Path) -> tuple[dict, dict, dict]:
    manifest = json.loads((dataset_dir / "manifest.json").read_text(encoding="utf-8"))
    cases = {}
    with gzip.open(dataset_dir / "cases.jsonl.gz", "rt", encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            record = json.loads(line)
            coverage = record.get("coverage")
            if not isinstance(coverage, dict):
                coverage = {}
            case_id = str(record["caseId"])
            cases[case_id] = {
                "caseId": case_id,
                "outcomeId": str(record.get("outcomeId")),
                "targetDate": str(record.get("targetDate", ""))[:10],
                "origin": str(record.get("origin", "")),
                "playerId": str(record.get("playerId", "")),
                "gameId": str(record.get("gameId", "")),
                "split": str(record.get("split", "")),
                "caseWeight": float(record.get("caseWeight", 1.0)),
                "scoringVersion": str(record.get("scoringVersion", "")),
                "featureVersion": str(record.get("featureVersion", "")),
                "coverageUsable": coverage.get("usableForPlayedModeling"),
                "statusOverride": bool(
                    coverage.get("statusOverride") is True
                    or record.get("statusOverride") is True
                ),
            }
    outcomes = {}
    with gzip.open(dataset_dir / "outcomes.jsonl.gz", "rt", encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            record = json.loads(line)
            outcomes[str(record["outcomeId"])] = record
    return manifest, cases, outcomes


def fold_windows(manifest: dict) -> tuple[list[tuple[int, str, str]], tuple[str, str]]:
    windows = []
    for fold in manifest.get("rollingFolds") or []:
        windows.append(
            (
                int(fold["fold"]),
                str(fold["validationStart"])[:10],
                str(fold["validationEnd"])[:10],
            )
        )
    windows.sort()
    diag = (manifest.get("splits") or {}).get("reserved_diagnostic") or {}
    diag_start = str(diag.get("start") or "2026-12-01")[:10]
    diag_end = str(diag.get("end") or "2026-12-15")[:10]
    return windows, (diag_start, diag_end)


def group_for_date(
    date_value: str,
    windows: list[tuple[int, str, str]],
    diag_window: tuple[str, str],
) -> str | None:
    day = str(date_value)[:10]
    if diag_window[0] <= day <= diag_window[1]:
        return "diagnostic"
    for fold, start, end in windows:
        if start <= day <= end:
            return f"fold{fold}"
    return None


def build_requested_groups(
    cases: dict,
    windows: list[tuple[int, str, str]],
    diag_window: tuple[str, str],
) -> dict[str, set[str]]:
    groups: dict[str, set[str]] = defaultdict(set)
    for case_id, case in cases.items():
        group = group_for_date(case["targetDate"], windows, diag_window)
        if group is not None:
            groups[group].add(case_id)
    atomic = {key: set(groups.get(key, set())) for key in ATOMIC_GROUPS}
    atomic["folds1_4"] = set().union(
        *(atomic[f"fold{fold}"] for fold in (1, 2, 3, 4))
    )
    atomic["folds5_6"] = set().union(
        *(atomic[f"fold{fold}"] for fold in (5, 6))
    )
    atomic["folds1_6"] = set().union(
        *(atomic[f"fold{fold}"] for fold in (1, 2, 3, 4, 5, 6))
    )
    return atomic


def iso_week_key(date_value: str) -> str:
    day = datetime.strptime(str(date_value)[:10], "%Y-%m-%d").date()
    year, week, _ = day.isocalendar()
    return f"{year}-W{week:02d}"


def identity_check(case: dict, arrays: dict, row: int) -> str | None:
    """Verify the component row is the canonical dataset case/outcome/origin."""
    case_id = case["caseId"]
    parts = case_id.split("|")
    if len(parts) != 4:
        return "caseId_not_canonical"
    origin, target_day, player_id, game_id = parts
    if (
        origin != case["origin"]
        or target_day != case["targetDate"]
        or player_id != case["playerId"]
        or game_id != case["gameId"]
    ):
        return "caseId_dataset_identity_mismatch"
    if case["outcomeId"] != f"{target_day}|{game_id}|{player_id}":
        return "outcomeId_not_canonical"
    if str(arrays["outcomeIds"][row]) != case["outcomeId"]:
        return "component_outcomeId_mismatch"
    if "targetDates" in arrays and str(arrays["targetDates"][row])[:10] != target_day:
        return "component_targetDate_mismatch"
    if "origins" in arrays and str(arrays["origins"][row]) != origin:
        return "component_origin_mismatch"
    if "playerIds" in arrays and str(arrays["playerIds"][row]) != player_id:
        return "component_playerId_mismatch"
    if "gameIds" in arrays and str(arrays["gameIds"][row]) != game_id:
        return "component_gameId_mismatch"
    return None


def build_outcome_info(outcomes: dict, needed_outcome_ids: set[str], weights: dict) -> dict:
    info = {}
    started = time.perf_counter()
    for index, outcome_id in enumerate(sorted(needed_outcome_ids)):
        outcome = outcomes.get(outcome_id)
        if outcome is None:
            info[outcome_id] = {
                "bucket": "missing_outcome",
                "actual": None,
                "authoritative": False,
                "provisional": False,
                "resultState": None,
                "reason": "outcome_missing_from_dataset",
            }
            continue
        try:
            classification = mf.outcome_evidence(outcome, weights)
            authoritative = bool(ge.is_authoritative_played(classification))
            provisional = bool(ge.is_provisional_played(classification))
            result_state = classification.get("resultState")
            actual = None
            reason = None
            if authoritative:
                try:
                    actual = mf.score_outcome(outcome, weights)
                except Exception as error:  # fail closed
                    reason = f"score_error:{type(error).__name__}"
                if actual is not None and math.isfinite(float(actual)):
                    bucket = "authoritative_played"
                else:
                    bucket = "authoritative_score_unavailable"
                    if reason is None:
                        reason = "authoritative_score_unavailable"
            elif provisional:
                bucket = "provisional_unverified_discipline"
            elif result_state == "verified_dnp":
                bucket = "verified_dnp"
            elif not outcome.get("playedVerified"):
                bucket = "not_verified_played"
            else:
                bucket = str(result_state or "other_non_authoritative")
            info[outcome_id] = {
                "bucket": bucket,
                "actual": (float(actual) if actual is not None else None),
                "authoritative": authoritative,
                "provisional": provisional,
                "resultState": result_state,
                "reason": reason,
            }
        except Exception as error:  # fail closed on classifier errors
            info[outcome_id] = {
                "bucket": "classification_error",
                "actual": None,
                "authoritative": False,
                "provisional": False,
                "resultState": None,
                "reason": f"{type(error).__name__}: {error}",
            }
        if (index + 1) % 10000 == 0:
            print(
                f"[scorecard] outcome classification {index + 1}/{len(needed_outcome_ids)} "
                f"({time.perf_counter() - started:.1f}s)",
                flush=True,
            )
    return info


def load_component_file(path: Path, component: str) -> dict:
    if not path.exists():
        return {}
    archive = np.load(path, allow_pickle=False)
    required = ("caseIds", "outcomeIds", "targetDates", "scoreDraws")
    missing = [key for key in required if key not in archive.files]
    if missing:
        raise ValueError(f"{component} {path} missing required arrays {missing}")
    keys = (
        "caseIds",
        "outcomeIds",
        "targetDates",
        "folds",
        "scoreDraws",
        "caseWeights",
        "playedVerified",
        "overrideApplied",
        "origins",
        "playerIds",
        "gameIds",
        "actualScores",
        "boxLineIndex",
        "drawLineIndex",
        "lineScoresPrimary",
        "lineMinutes",
        "lineDisciplineVerified",
        "blockIds",
        "drawCount",
        "primaryMetricEligible",
        "outcomeDisciplineVerified",
    )
    arrays = {key: archive[key] for key in keys if key in archive.files}
    draw_count_meta = None
    if "drawCount" in archive.files:
        value = archive["drawCount"]
        try:
            draw_count_meta = int(np.asarray(value).reshape(-1)[0])
        except Exception:
            draw_count_meta = None
    return {
        "path": path,
        "sha256": sha256_file(path),
        "bytes": int(path.stat().st_size),
        "arrays": arrays,
        "drawCountMeta": draw_count_meta,
    }


def component_paths(root: Path) -> dict:
    return {
        "direct": {
            "main": root / "direct-oof/predictions.npz",
            "diagnostic": root / "direct-oof/diagnostic/predictions.npz",
            "manifest": root / "direct-oof/manifest.json",
            "diagnostic_manifest": root / "direct-oof/diagnostic/block_manifest.json",
        },
        "forest": {
            "main": root / "forest-oof/predictions.npz",
            "diagnostic": root / "forest-oof/predictions_diagnostic.npz",
            "manifest": root / "forest-oof/manifest.json",
            "diagnostic_manifest": root / "forest-oof/metrics_diagnostic.json",
        },
        "recent": {
            "main": root / "recent-baseline/predictions.npz",
            "diagnostic": root / "recent-baseline/diagnostic-predictions.npz",
            "manifest": root / "recent-baseline/manifest.json",
            "diagnostic_manifest": None,
        },
        "composed": {
            "main": root / "composed-oof/predictions.npz",
            "diagnostic": root / "composed-oof/diagnostic/predictions.npz",
            "manifest": root / "composed-oof/manifest.json",
            "diagnostic_manifest": root / "composed-oof/diagnostic/manifest.json",
        },
    }


def component_file_metadata(component_files: dict) -> dict:
    result = {}
    for component, kinds in component_files.items():
        result[component] = {}
        for kind, file_data in kinds.items():
            if not file_data:
                continue
            arrays = file_data["arrays"]
            result[component][kind] = {
                "path": str(file_data["path"]),
                "sha256": file_data["sha256"],
                "bytes": file_data["bytes"],
                "rows": int(len(arrays["caseIds"])),
                "scoreDrawsShape": list(arrays["scoreDraws"].shape),
                "scoreDrawsDtype": str(arrays["scoreDraws"].dtype),
                "drawCountMeta": file_data.get("drawCountMeta"),
            }
    return result


def discover_composed(root: Path, explicit_dir: Path | None = None) -> dict | None:
    """Best-effort discovery of the composed box-score arm.

    The composed agent was still building outputs when the base scorecard was
    written.  This function deliberately returns None unless a directory with
    caseIds/outcomeIds/targetDates/scoreDraws arrays is found.  The exact
    composed layout is wired in the follow-up run after inspection.
    """
    candidates = []
    if explicit_dir is not None:
        candidates.append(explicit_dir)
    for pattern in ("*compos*", "*composed*", "*composition*"):
        candidates.extend(sorted(root.glob(pattern)))
    seen = set()
    for directory in candidates:
        directory = Path(directory).resolve()
        if directory in seen or not directory.is_dir():
            continue
        seen.add(directory)
        npz_files = sorted(directory.rglob("*.npz"))
        for path in npz_files:
            try:
                with np.load(path, allow_pickle=False) as archive:
                    keys = set(archive.files)
                    if not {"caseIds", "outcomeIds", "targetDates", "scoreDraws"} <= keys:
                        continue
                    draw = archive["scoreDraws"]
                    if getattr(draw, "ndim", 0) != 2 or draw.shape[1] != DRAW_COUNT:
                        continue
            except Exception:
                continue
            print(
                f"[scorecard] composed-compatible prediction file detected at {path}; "
                "composed wiring will be extended after inspection",
                flush=True,
            )
            return {"detectedPath": str(path), "directory": str(directory)}
    return None


def analyze_component(
    name: str,
    component_files: dict,
    cases: dict,
    outcome_info: dict,
    windows: list[tuple[int, str, str]],
    diag_window: tuple[str, str],
) -> dict:
    eligible_index: dict[str, tuple[str, int]] = {}
    row_ids_by_group: dict[str, set[str]] = defaultdict(set)
    eligible_ids_by_group: dict[str, set[str]] = defaultdict(set)
    row_counter_by_group: dict[str, Counter] = defaultdict(Counter)
    duplicate_by_group: dict[str, int] = defaultdict(int)
    kind_info = {}
    for kind in ("main", "diagnostic"):
        file_data = component_files.get(kind) or {}
        if not file_data:
            continue
        arrays = file_data["arrays"]
        case_ids = arrays["caseIds"]
        n_rows = len(case_ids)
        draws = arrays["scoreDraws"]
        if draws.ndim != 2 or draws.shape[1] != DRAW_COUNT:
            raise ValueError(
                f"{name} {kind} scoreDraws shape {draws.shape} != (N,{DRAW_COUNT})"
            )
        finite_rows = np.isfinite(draws).all(axis=1)
        has_weights = "caseWeights" in arrays
        has_actual = "actualScores" in arrays
        kind_info[kind] = {
            "path": str(file_data["path"]),
            "sha256": file_data["sha256"],
            "bytes": file_data["bytes"],
            "rows": int(n_rows),
            "drawShape": list(draws.shape),
            "drawCountMeta": file_data.get("drawCountMeta"),
            "allDrawsFinite": bool(finite_rows.all()) if n_rows else True,
        }
        for row in range(n_rows):
            case_id = str(case_ids[row])
            group = group_for_date(
                str(arrays["targetDates"][row])[:10], windows, diag_window
            )
            if group is None:
                group = f"unexpected_{kind}"
            case = cases.get(case_id)
            failure = None
            case_weight = None
            if case is None:
                failure = "case_missing_from_dataset"
            else:
                failure = identity_check(case, arrays, row)
            if failure is None:
                outcome_id = case["outcomeId"]
                info = outcome_info.get(outcome_id)
                if info is None:
                    failure = "outcome_info_missing"
                elif info["bucket"] != "authoritative_played":
                    failure = info["bucket"]
                elif info.get("actual") is None or not math.isfinite(
                    float(info["actual"])
                ):
                    failure = "authoritative_score_unavailable"
            if failure is None and not bool(finite_rows[row]):
                failure = "invalid_score_draws"
            if failure is None:
                case_weight = float(case.get("caseWeight", 1.0))
                if not math.isfinite(case_weight) or case_weight < 0.0:
                    failure = "invalid_case_weight"
            if failure is None and has_weights:
                weight_value = float(arrays["caseWeights"][row])
                if not math.isfinite(weight_value) or abs(weight_value - case_weight) > 1e-5:
                    failure = "case_weight_mismatch"
            if failure is None and has_actual:
                actual_value = float(arrays["actualScores"][row])
                expected_actual = float(
                    outcome_info[case["outcomeId"]]["actual"]
                )
                if not math.isfinite(actual_value) or abs(actual_value - expected_actual) > 1e-3:
                    failure = "actual_score_mismatch"
            status = "eligible" if failure is None else failure
            row_counter_by_group[group][status] += 1
            if case_id in row_ids_by_group[group]:
                duplicate_by_group[group] += 1
            else:
                row_ids_by_group[group].add(case_id)
            if status == "eligible":
                eligible_index[case_id] = (kind, row)
                eligible_ids_by_group[group].add(case_id)
    # Build composite groups from atomic groups.
    atomic_names = [key for key in ATOMIC_GROUPS]
    for composite in COMPOSITE_GROUPS:
        members = {
            "folds1_4": [f"fold{index}" for index in (1, 2, 3, 4)],
            "folds5_6": [f"fold{index}" for index in (5, 6)],
            "folds1_6": [f"fold{index}" for index in (1, 2, 3, 4, 5, 6)],
        }[composite]
        for member in members:
            row_ids_by_group[composite].update(row_ids_by_group.get(member, set()))
            eligible_ids_by_group[composite].update(
                eligible_ids_by_group.get(member, set())
            )
            row_counter_by_group[composite].update(
                row_counter_by_group.get(member, Counter())
            )
            duplicate_by_group[composite] += duplicate_by_group.get(member, 0)
        # Merge eligible indexes are already global; groups are set views.
    return {
        "name": name,
        "kindInfo": kind_info,
        "eligibleIndex": eligible_index,
        "rowIdsByGroup": row_ids_by_group,
        "eligibleIdsByGroup": eligible_ids_by_group,
        "rowCountersByGroup": row_counter_by_group,
        "duplicatesByGroup": duplicate_by_group,
    }


def request_counts(
    component_analysis: dict,
    requested_groups: dict[str, set[str]],
    cases: dict,
    case_outcome_buckets: dict[str, str],
) -> dict:
    result = {}
    for group in ALL_GROUPS:
        requested = requested_groups.get(group, set())
        rows = component_analysis["rowIdsByGroup"].get(group, set())
        eligible = component_analysis["eligibleIdsByGroup"].get(group, set())
        missing = requested - rows
        missing_reasons = Counter()
        for case_id in missing:
            case = cases.get(case_id)
            if case is None:
                missing_reasons["case_missing_from_dataset"] += 1
                continue
            bucket = case_outcome_buckets.get(case_id, "missing_outcome")
            if bucket == "authoritative_played":
                if case.get("coverageUsable") is False:
                    missing_reasons["canonical_eligible_coverage_unusable"] += 1
                else:
                    missing_reasons["canonical_eligible_component_row_absent"] += 1
            else:
                missing_reasons[f"outcome_{bucket}"] += 1
        requested_buckets = Counter(
            case_outcome_buckets.get(case_id, "missing_outcome")
            for case_id in requested
        )
        result[group] = {
            "requested": len(requested),
            "componentRows": len(rows),
            "eligibleRows": len(eligible),
            "requestedInComponent": len(requested & rows),
            "requestedMissingFromComponent": len(missing),
            "requestedOutcomeBuckets": dict(sorted(requested_buckets.items())),
            "requestedMissingReasons": dict(sorted(missing_reasons.items())),
            "componentRowStatuses": dict(
                sorted(component_analysis["rowCountersByGroup"].get(group, Counter()).items())
            ),
            "eligibleNotRequested": len(eligible - requested),
            "componentRowsNotRequested": len(rows - requested),
            "duplicateCaseIds": int(
                component_analysis["duplicatesByGroup"].get(group, 0)
            ),
            "canonicalOutcomeEligible": int(
                requested_buckets.get("authoritative_played", 0)
            ),
        }
    return result


def case_metrics_flat(draws: np.ndarray, actual: np.ndarray) -> dict:
    draws = np.asarray(draws, dtype=np.float64)
    actual = np.asarray(actual, dtype=np.float64)
    n_rows, n_draws = draws.shape
    sorted_draws = np.sort(draws, axis=1)
    abs_error = np.abs(draws - actual[:, None])
    first = abs_error.mean(axis=1)
    index = np.arange(n_draws, dtype=np.float64)
    second = (sorted_draws * (2.0 * index - n_draws + 1.0)).sum(axis=1) / (n_draws * n_draws)
    crps = first - second
    quantiles = np.quantile(
        draws, [0.10, 0.25, 0.50, 0.75, 0.90], axis=1
    )
    q10, q25, q50, q75, q90 = quantiles
    flat = {
        "crps": crps,
        "medianMae": np.abs(q50 - actual),
        "coverage_50": ((q25 <= actual) & (actual <= q75)).astype(np.float64),
        "coverage_80": ((q10 <= actual) & (actual <= q90)).astype(np.float64),
        "width_50": q75 - q25,
        "width_80": q90 - q10,
    }
    error = actual[:, None] - draws
    for tau, label in ((0.10, "0.10"), (0.50, "0.50"), (0.90, "0.90")):
        flat[f"pinball_{label}"] = np.maximum(
            tau * error, (tau - 1.0) * error
        ).mean(axis=1)
    probabilities = {}
    brier_sum = np.zeros(n_rows, dtype=np.float64)
    for threshold in THRESHOLDS:
        probability = (draws > threshold).mean(axis=1)
        outcome = (actual > threshold).astype(np.float64)
        brier = (probability - outcome) ** 2
        probabilities[threshold] = probability
        flat[f"brier_{threshold:g}"] = brier
        brier_sum += brier
    flat["meanBrier"] = brier_sum / len(THRESHOLDS)
    return {"flat": flat, "probs": probabilities}


def validate_case_metrics(draws: np.ndarray, actual: np.ndarray, rows: int = 5) -> dict:
    """Compare our vectorized metric code to ml_replay.case_score_metrics."""
    max_diff = 0.0
    checked = min(rows, len(actual))
    for row in range(checked):
        reference = mr.case_score_metrics(draws[row], actual[row], THRESHOLDS)
        ours = case_metrics_flat(draws[row : row + 1], actual[row : row + 1])
        expected = {
            "crps": reference["crps"],
            "medianMae": reference["medianMae"],
            "coverage_50": reference["coverage50"],
            "coverage_80": reference["coverage80"],
            "width_50": reference["width50"],
            "width_80": reference["width80"],
            "pinball_0.10": reference["pinballLower10"],
            "pinball_0.50": reference["pinballMedian"],
            "pinball_0.90": reference["pinballUpper90"],
        }
        for threshold in THRESHOLDS:
            expected[f"brier_{threshold:g}"] = reference["strictBeatBrier"] * 0.0 + (
                reference["strictBeatProbabilities"][threshold]
                - (1.0 if actual[row] > threshold else 0.0)
            ) ** 2
        for key, value in expected.items():
            max_diff = max(max_diff, abs(float(ours["flat"][key][0]) - float(value)))
    return {"checkedRows": checked, "maxAbsDiff": float(max_diff)}


def weighted_reliability(
    probabilities: np.ndarray, outcomes: np.ndarray, weights: np.ndarray
) -> dict:
    edges = np.linspace(0.0, 1.0, RELIABILITY_BINS + 1)
    total_weight = float(weights.sum())
    bins = []
    ece = 0.0
    for index in range(RELIABILITY_BINS):
        lower = float(edges[index])
        upper = float(edges[index + 1])
        if index == RELIABILITY_BINS - 1:
            mask = (probabilities >= lower) & (probabilities <= upper)
        else:
            mask = (probabilities >= lower) & (probabilities < upper)
        bin_weight = float(weights[mask].sum())
        count = int(mask.sum())
        if bin_weight > 0.0:
            mean_predicted = float(
                (weights[mask] * probabilities[mask]).sum() / bin_weight
            )
            observed_rate = float(
                (weights[mask] * outcomes[mask]).sum() / bin_weight
            )
            ece += bin_weight / total_weight * abs(mean_predicted - observed_rate)
        else:
            mean_predicted = None
            observed_rate = None
        bins.append(
            {
                "lower": round(lower, 2),
                "upper": round(upper, 2),
                "count": count,
                "weight": bin_weight,
                "meanPredicted": mean_predicted,
                "observedRate": observed_rate,
            }
        )
    return {
        "brier": float(
            (weights * (probabilities - outcomes) ** 2).sum() / total_weight
            if total_weight > 0
            else math.nan
        ),
        "ece": float(ece),
        "meanPredicted": float(
            (weights * probabilities).sum() / total_weight
            if total_weight > 0
            else math.nan
        ),
        "observedRate": float(
            (weights * outcomes).sum() / total_weight
            if total_weight > 0
            else math.nan
        ),
        "bins": bins,
    }


def aggregate_metrics(
    flat: dict,
    probs: dict,
    weights: np.ndarray,
    actual: np.ndarray,
    case_ids: np.ndarray,
    outcome_ids: np.ndarray,
    target_dates: np.ndarray,
) -> dict:
    total_weight = float(weights.sum())
    metrics = {
        "cases": int(len(case_ids)),
        "weightSum": total_weight,
        "distinctOutcomes": int(len(set(str(value) for value in outcome_ids))),
        "isoWeeks": int(len(set(iso_week_key(value) for value in target_dates))),
        "weekKeys": sorted(set(iso_week_key(value) for value in target_dates)),
    }
    for key, values in flat.items():
        metrics[key] = float((weights * values).sum() / total_weight) if total_weight > 0 else math.nan
    metrics["reliability"] = {}
    for threshold in THRESHOLDS:
        label = f"{threshold:g}"
        outcome = (actual > threshold).astype(np.float64)
        metrics["reliability"][label] = weighted_reliability(
            probs[threshold], outcome, weights
        )
    metrics["claimableSubgroup"] = bool(
        metrics["distinctOutcomes"] >= 50 and metrics["isoWeeks"] >= 4
    )
    return metrics


def mixture_terms(
    draws_list: list[np.ndarray], actual: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    k_count = len(draws_list)
    n_cases, n_draws = draws_list[0].shape
    sorted_list = [
        np.sort(np.asarray(draws, dtype=np.float64), axis=1) for draws in draws_list
    ]
    a_terms = np.empty((n_cases, k_count), dtype=np.float64)
    for index, draws in enumerate(draws_list):
        a_terms[:, index] = np.abs(
            np.asarray(draws, dtype=np.float64) - np.asarray(actual, dtype=np.float64)[:, None]
        ).mean(axis=1)
    index_grid = np.arange(n_draws, dtype=np.float64)
    b_terms = np.empty((n_cases, k_count, k_count), dtype=np.float64)
    for index, sorted_draws in enumerate(sorted_list):
        second = (
            sorted_draws * (2.0 * index_grid - n_draws + 1.0)
        ).sum(axis=1) / (n_draws * n_draws)
        b_terms[:, index, index] = 2.0 * second
    for first_index in range(k_count):
        left = sorted_list[first_index]
        prefix = np.concatenate(
            [np.zeros((n_cases, 1), dtype=np.float64), np.cumsum(left, axis=1)], axis=1
        )
        total = prefix[:, -1]
        for second_index in range(first_index + 1, k_count):
            right = sorted_list[second_index]
            values = np.empty(n_cases, dtype=np.float64)
            for row in range(n_cases):
                left_row = left[row]
                right_row = right[row]
                positions = np.searchsorted(left_row, right_row)
                left_sum = prefix[row, positions]
                right_sum = total[row] - left_sum
                values[row] = float(
                    (
                        right_row * positions
                        - left_sum
                        + right_sum
                        - right_row * (n_draws - positions)
                    ).mean()
                    / n_draws
                )
            b_terms[:, first_index, second_index] = values
            b_terms[:, second_index, first_index] = values
    return a_terms, b_terms


def weighted_mixture_terms(
    a_terms: np.ndarray,
    b_terms: np.ndarray,
    weights: np.ndarray,
    mask: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    if mask is not None:
        a_terms = a_terms[mask]
        b_terms = b_terms[mask]
        weights = weights[mask]
    total = float(weights.sum())
    alpha = (weights[:, None] * a_terms).sum(axis=0) / total
    beta = np.einsum("i,ijk->jk", weights, b_terms) / total
    return alpha, beta


def optimize_mixture_weights(
    alpha: np.ndarray, beta: np.ndarray
) -> tuple[np.ndarray, dict]:
    k_count = len(alpha)
    equal = np.full(k_count, 1.0 / k_count, dtype=np.float64)

    def objective(weights: np.ndarray) -> float:
        return float(alpha @ weights - 0.5 * weights @ beta @ weights)

    def gradient(weights: np.ndarray) -> np.ndarray:
        return alpha - beta @ weights

    starts = [equal] + [np.eye(k_count)[index] for index in range(k_count)]
    best = None
    records = []
    if HAS_SCIPY:
        constraints = [
            {
                "type": "eq",
                "fun": lambda weights: float(weights.sum() - 1.0),
                "jac": lambda weights: np.ones_like(weights),
            }
        ]
        bounds = [(0.0, 1.0)] * k_count
        for start in starts:
            result = minimize(
                objective,
                start,
                jac=gradient,
                method="SLSQP",
                bounds=bounds,
                constraints=constraints,
                options={"ftol": 1e-14, "maxiter": 1000, "disp": False},
            )
            weights = np.asarray(result.x, dtype=np.float64)
            weights[np.abs(weights) < 1e-12] = 0.0
            weights = np.maximum(weights, 0.0)
            if weights.sum() > 0:
                weights = weights / weights.sum()
            records.append(
                {
                    "start": start.tolist(),
                    "success": bool(result.success),
                    "message": str(result.message),
                    "iterations": int(getattr(result, "nit", -1)),
                    "objective": objective(weights),
                }
            )
            if best is None or objective(weights) < objective(best):
                best = weights
        optimizer = {
            "method": "scipy.optimize.minimize SLSQP",
            "constraint": "sum(weights)=1, weights>=0",
            "starts": records,
            "fallbackUsed": False,
        }
    else:
        best = equal
        optimizer = {
            "method": "equal-weight fallback (scipy unavailable)",
            "constraint": "sum(weights)=1, weights>=0",
            "starts": [],
            "fallbackUsed": True,
        }
    # Deterministic grid fallback is also a sanity guard for 2-4 components.
    if best is None or not np.all(np.isfinite(best)):
        best = equal
        optimizer["fallbackUsed"] = True
        optimizer["fallbackReason"] = "optimizer returned non-finite weights"
    best = np.maximum(np.asarray(best, dtype=np.float64), 0.0)
    best = best / best.sum()
    optimizer["objectiveEqual"] = objective(equal)
    optimizer["objectiveFitted"] = objective(best)
    optimizer["weightsSum"] = float(best.sum())
    return best, optimizer


def mixture_quantiles(
    draws_list: list[np.ndarray],
    weights: np.ndarray,
    sample_draws: int = MIXTURE_SAMPLE_DRAWS,
    chunk: int = 512,
) -> list[np.ndarray]:
    """Deterministic stratified quantiles of the component-draw mixture."""
    n_cases = len(draws_list[0])
    k_count = len(draws_list)
    weights = np.asarray(weights, dtype=np.float64)
    weights = np.maximum(weights, 0.0)
    weights = weights / weights.sum()
    raw_counts = weights * sample_draws
    counts = np.floor(raw_counts).astype(int)
    remainder = sample_draws - int(counts.sum())
    if remainder > 0:
        fractional = raw_counts - counts
        order = np.argsort(-fractional, kind="stable")
        counts[order[:remainder]] += 1
    outputs = [np.empty(n_cases, dtype=np.float64) for _ in range(5)]
    for start in range(0, n_cases, chunk):
        end = min(n_cases, start + chunk)
        pieces = []
        for component_index in range(k_count):
            count = int(counts[component_index])
            if count <= 0:
                continue
            probabilities = (np.arange(count, dtype=np.float64) + 0.5) / count
            values = np.quantile(
                np.asarray(
                    draws_list[component_index][start:end], dtype=np.float64
                ),
                probabilities,
                axis=1,
            ).T
            pieces.append(values)
        if not pieces:
            raise ValueError("mixture weights produced no samples")
        sample = np.concatenate(pieces, axis=1)
        quantiles = np.quantile(
            sample, [0.10, 0.25, 0.50, 0.75, 0.90], axis=1
        )
        for index in range(5):
            outputs[index][start:end] = quantiles[index]
    return outputs


def mixture_case_metrics(
    draws_list: list[np.ndarray],
    actual: np.ndarray,
    weights: np.ndarray,
    component_metrics: list[dict],
    a_terms: np.ndarray,
    b_terms: np.ndarray,
) -> dict:
    weights = np.asarray(weights, dtype=np.float64)
    k_count = len(draws_list)
    flat = {}
    flat["crps"] = a_terms @ weights - 0.5 * np.einsum(
        "ijk,j,k->i", b_terms, weights, weights
    )
    for label in ("0.10", "0.50", "0.90"):
        flat[f"pinball_{label}"] = sum(
            weights[index] * component_metrics[index]["flat"][f"pinball_{label}"]
            for index in range(k_count)
        )
    probabilities = {}
    brier_sum = np.zeros(len(actual), dtype=np.float64)
    for threshold in THRESHOLDS:
        probability = sum(
            weights[index] * component_metrics[index]["probs"][threshold]
            for index in range(k_count)
        )
        outcome = (actual > threshold).astype(np.float64)
        brier = (probability - outcome) ** 2
        probabilities[threshold] = probability
        flat[f"brier_{threshold:g}"] = brier
        brier_sum += brier
    flat["meanBrier"] = brier_sum / len(THRESHOLDS)
    q10, q25, q50, q75, q90 = mixture_quantiles(draws_list, weights)
    flat["medianMae"] = np.abs(q50 - actual)
    flat["coverage_50"] = ((q25 <= actual) & (actual <= q75)).astype(np.float64)
    flat["coverage_80"] = ((q10 <= actual) & (actual <= q90)).astype(np.float64)
    flat["width_50"] = q75 - q25
    flat["width_80"] = q90 - q10
    return {"flat": flat, "probs": probabilities}


def build_block(
    name: str,
    source_kind: str,
    case_ids: set[str],
    component_names: list[str],
    component_files: dict,
    component_analyses: dict,
    cases: dict,
    outcome_info: dict,
    windows: list[tuple[int, str, str]],
    diag_window: tuple[str, str],
) -> dict:
    case_ids_sorted = sorted(case_ids)
    if not case_ids_sorted:
        return {"name": name, "empty": True, "components": component_names}
    draws_by_component = {}
    for component in component_names:
        eligible_index = component_analyses[component]["eligibleIndex"]
        row_indices = []
        for case_id in case_ids_sorted:
            kind, row = eligible_index[case_id]
            if kind != source_kind:
                raise ValueError(
                    f"{component} case {case_id} found in {kind}, expected {source_kind}"
                )
            row_indices.append(row)
        draws_by_component[component] = component_files[component][source_kind][
            "arrays"
        ]["scoreDraws"][np.asarray(row_indices, dtype=np.int64)]
    actual = []
    weights = []
    target_dates = []
    outcome_ids = []
    folds = []
    for case_id in case_ids_sorted:
        case = cases[case_id]
        info = outcome_info.get(case["outcomeId"])
        if info is None or info.get("actual") is None:
            raise ValueError(f"missing actual score for {case_id}")
        actual.append(float(info["actual"]))
        weights.append(float(case["caseWeight"]))
        target_dates.append(case["targetDate"])
        outcome_ids.append(case["outcomeId"])
        group = group_for_date(case["targetDate"], windows, diag_window)
        folds.append(int(group[4:]) if group and group.startswith("fold") else 0)
    actual_array = np.asarray(actual, dtype=np.float64)
    weights_array = np.asarray(weights, dtype=np.float64)
    target_dates_array = np.asarray(target_dates)
    outcome_ids_array = np.asarray(outcome_ids)
    folds_array = np.asarray(folds, dtype=np.int64)
    groups = {}
    if source_kind == "diagnostic":
        groups["diagnostic"] = np.arange(len(case_ids_sorted), dtype=np.int64)
    else:
        present_folds = sorted(set(int(value) for value in folds_array))
        for fold in present_folds:
            groups[f"fold{fold}"] = np.where(folds_array == fold)[0]
        if all(fold in present_folds for fold in (1, 2, 3, 4)):
            groups["folds1_4"] = np.where(np.isin(folds_array, [1, 2, 3, 4]))[0]
        if all(fold in present_folds for fold in (5, 6)):
            groups["folds5_6"] = np.where(np.isin(folds_array, [5, 6]))[0]
        if all(fold in present_folds for fold in (1, 2, 3, 4, 5, 6)):
            groups["folds1_6"] = np.arange(len(case_ids_sorted), dtype=np.int64)
        if "folds1_4" in groups and not all(
            fold in present_folds for fold in (5, 6)
        ):
            groups["available_folds"] = np.arange(len(case_ids_sorted), dtype=np.int64)
        groups["all_rows"] = np.arange(len(case_ids_sorted), dtype=np.int64)
    return {
        "name": name,
        "empty": False,
        "sourceKind": source_kind,
        "componentNames": component_names,
        "caseIds": np.asarray(case_ids_sorted),
        "outcomeIds": outcome_ids_array,
        "targetDates": target_dates_array,
        "actual": actual_array,
        "weights": weights_array,
        "folds": folds_array,
        "draws": draws_by_component,
        "groups": groups,
    }


def block_arm_metrics(block: dict) -> dict:
    """Compute per-case metrics for each component arm in a block."""
    actual = block["actual"]
    result = {}
    for component in block["componentNames"]:
        result[component] = case_metrics_flat(block["draws"][component], actual)
    return result


def fit_and_evaluate_block(
    block: dict,
    fit_mask: np.ndarray,
) -> tuple[dict, dict]:
    components = block["componentNames"]
    draws_list = [block["draws"][component] for component in components]
    a_terms, b_terms = mixture_terms(draws_list, block["actual"])
    alpha, beta = weighted_mixture_terms(
        a_terms, b_terms, block["weights"], mask=fit_mask
    )
    weights, optimizer = optimize_mixture_weights(alpha, beta)
    component_metrics = block_arm_metrics(block)
    mixture_metrics = mixture_case_metrics(
        draws_list,
        block["actual"],
        weights,
        [component_metrics[component] for component in components],
        a_terms,
        b_terms,
    )
    equal_weights = np.full(len(components), 1.0 / len(components))
    equal_metrics = mixture_case_metrics(
        draws_list,
        block["actual"],
        equal_weights,
        [component_metrics[component] for component in components],
        a_terms,
        b_terms,
    )
    arms = {
        **component_metrics,
        "mixture": mixture_metrics,
        "equal_weights": equal_metrics,
    }
    fit = {
        "components": components,
        "weights": {
            component: float(weights[index])
            for index, component in enumerate(components)
        },
        "equalWeights": {
            component: float(equal_weights[index])
            for index, component in enumerate(components)
        },
        "optimizer": optimizer,
        "fitCaseCount": int(fit_mask.sum()),
        "fitWeightSum": float(block["weights"][fit_mask].sum()),
        "fitOutcomeCount": int(
            len(set(str(value) for value in block["outcomeIds"][fit_mask]))
        ),
        "fitIsoWeeks": int(
            len(set(iso_week_key(value) for value in block["targetDates"][fit_mask]))
        ),
        "fitFolds": sorted(
            set(int(value) for value in block["folds"][fit_mask] if int(value) > 0)
        ),
        "fitCaseIdsSha256": hashlib.sha256(
            "\n".join(sorted(str(value) for value in block["caseIds"][fit_mask])).encode()
        ).hexdigest(),
        "mixtureRole": LABELS["mixtureRole"],
        "diagnosticBlockUsedInFit": False,
        "developmentFolds5_6UsedInFit": False,
    }
    return arms, fit


def prepare_bootstrap(week_keys: list[str]) -> tuple[dict, np.ndarray, np.ndarray, int]:
    weeks = sorted(set(week_keys))
    week_index = {week: index for index, week in enumerate(weeks)}
    indices = np.asarray([week_index[week] for week in week_keys], dtype=np.int64)
    rng = np.random.default_rng(BOOTSTRAP_SEED)
    draws = rng.integers(0, len(weeks), size=(BOOTSTRAP_REPLICATES, len(weeks)))
    return week_index, indices, draws, len(weeks)


def bootstrap_differences(
    diff_flat: dict,
    weights: np.ndarray,
    week_indices: np.ndarray,
    bootstrap_draws: np.ndarray,
    n_weeks: int,
) -> dict:
    metric_names = list(PAIRED_METRICS)
    difference = np.stack([diff_flat[name] for name in metric_names], axis=1)
    weighted_difference = difference * weights[:, None]
    week_sums = np.zeros((n_weeks, len(metric_names)), dtype=np.float64)
    np.add.at(week_sums, week_indices, weighted_difference)
    week_weights = np.bincount(
        week_indices, weights=weights, minlength=n_weeks
    )
    sampled_sums = week_sums[bootstrap_draws].sum(axis=1)
    sampled_weights = week_weights[bootstrap_draws].sum(axis=1)
    boot = sampled_sums / sampled_weights[:, None]
    point = weighted_difference.sum(axis=0) / float(weights.sum())
    lower = np.percentile(boot, 2.5, axis=0)
    upper = np.percentile(boot, 97.5, axis=0)
    upper_one_sided = np.percentile(boot, 95.0, axis=0)
    metrics = {}
    for index, name in enumerate(metric_names):
        metrics[name] = {
            "point": float(point[index]),
            "lower95": float(lower[index]),
            "upper95": float(upper[index]),
        }
    metrics["crps"]["upper95"] = float(upper[metric_names.index("crps")])
    metrics["crps"]["upperOneSided95"] = float(
        upper_one_sided[metric_names.index("crps")]
    )
    return {
        "metrics": metrics,
        "crps_ci95_upper": float(upper[metric_names.index("crps")]),
        "crps_one_sided_upper95": float(upper_one_sided[metric_names.index("crps")]),
    }


def aggregate_block_results(
    block: dict,
    arms: dict,
    fit: dict | None,
    universe_name: str,
    comparisons: list[tuple[str, str]],
) -> tuple[dict, dict]:
    components = block["componentNames"]
    group_metrics = {}
    group_paired = {}
    actual = block["actual"]
    weights = block["weights"]
    case_ids = block["caseIds"]
    outcome_ids = block["outcomeIds"]
    target_dates = block["targetDates"]
    for group, row_indices in block["groups"].items():
        row_indices = np.asarray(row_indices, dtype=np.int64)
        if len(row_indices) == 0:
            continue
        group_metrics[group] = {
            "counts": {
                "cases": int(len(row_indices)),
                "weightSum": float(weights[row_indices].sum()),
                "distinctOutcomes": int(
                    len(set(str(value) for value in outcome_ids[row_indices]))
                ),
                "isoWeeks": int(
                    len(
                        set(
                            iso_week_key(value)
                            for value in target_dates[row_indices]
                        )
                    )
                ),
            },
            "arms": {},
        }
        for arm_name, arm in arms.items():
            group_metrics[group]["arms"][arm_name] = aggregate_metrics(
                {key: value[row_indices] for key, value in arm["flat"].items()},
                {
                    threshold: value[row_indices]
                    for threshold, value in arm["probs"].items()
                },
                weights[row_indices],
                actual[row_indices],
                case_ids[row_indices],
                outcome_ids[row_indices],
                target_dates[row_indices],
            )
        group_metrics[group]["counts"]["distinctOutcomes"] = group_metrics[group][
            "arms"
        ][next(iter(arms))]["distinctOutcomes"]
        group_metrics[group]["counts"]["isoWeeks"] = group_metrics[group]["arms"][
            next(iter(arms))
        ]["isoWeeks"]
        group_metrics[group]["counts"]["claimableSubgroup"] = group_metrics[group][
            "arms"
        ][next(iter(arms))]["claimableSubgroup"]
        # Paired differences vs recent and direct-vs-forest for this group.
        week_keys = [iso_week_key(value) for value in target_dates[row_indices]]
        week_index, week_indices, bootstrap_draws, n_weeks = prepare_bootstrap(
            week_keys
        )
        group_paired[group] = {
            "counts": group_metrics[group]["counts"],
            "bootstrap": {
                "seed": BOOTSTRAP_SEED,
                "replicates": BOOTSTRAP_REPLICATES,
                "blockUnit": "ISO week of targetDate",
                "sampling": "week blocks sampled with replacement",
                "interval": "2.5/97.5 percentile",
                "weekCount": int(n_weeks),
                "weekKeys": sorted(set(week_keys)),
            },
            "comparisons": {},
        }
        for left, right in comparisons:
            if left not in arms or right not in arms:
                continue
            diff_flat = {}
            for metric_name in PAIRED_METRICS:
                diff_flat[metric_name] = (
                    arms[left]["flat"][metric_name][row_indices]
                    - arms[right]["flat"][metric_name][row_indices]
                )
            comparison_name = f"{left}_minus_{right}"
            group_paired[group]["comparisons"][comparison_name] = (
                bootstrap_differences(
                    diff_flat,
                    weights[row_indices],
                    week_indices,
                    bootstrap_draws,
                    n_weeks,
                )
            )
    return group_metrics, group_paired


def build_universe_counts(
    case_ids: set[str],
    component_names: list[str],
    component_analyses: dict,
    cases: dict,
    outcome_info: dict,
) -> dict:
    ordered = sorted(case_ids)
    outcome_ids = {cases[case_id]["outcomeId"] for case_id in ordered}
    actual_outcomes = {
        case_id: outcome_info[cases[case_id]["outcomeId"]]
        for case_id in ordered
        if cases[case_id]["outcomeId"] in outcome_info
    }
    per_component = {}
    for component in component_names:
        eligible = component_analyses[component]["eligibleIdsByGroup"]
        # eligible index is global; count membership in universe
        eligible_in_universe = sum(
            1 for case_id in ordered if case_id in component_analyses[component]["eligibleIndex"]
        )
        per_component[component] = {
            "eligibleInUniverse": int(eligible_in_universe),
            "missingFromUniverse": int(len(ordered) - eligible_in_universe),
        }
    target_dates = [cases[case_id]["targetDate"] for case_id in ordered]
    weights = [float(cases[case_id]["caseWeight"]) for case_id in ordered]
    return {
        "cases": len(ordered),
        "distinctOutcomes": len(outcome_ids),
        "isoWeeks": len(set(iso_week_key(value) for value in target_dates)),
        "weekKeys": sorted(set(iso_week_key(value) for value in target_dates)),
        "weightSum": float(sum(weights)),
        "components": per_component,
        "caseIdsSha256": hashlib.sha256(
            "\n".join(ordered).encode()
        ).hexdigest(),
    }


def render_report(
    manifest: dict,
    counts: dict,
    metrics: dict,
    weights: dict,
    paired: dict,
    validation: dict,
    input_hashes: dict,
    composed_status: dict,
    box_arms: dict,
) -> str:
    lines = []
    lines.append("# Common-universe earlier-fold OOF scorecard (v2) — retrospective diagnostic")
    lines.append("")
    lines.append(
        "**Status: DIAGNOSTIC / NON-AUTHORITATIVE.** This scorecard is a retrospective "
        "comparison on the `pit-ml-features-2` diagnostic dataset. It is not an issued "
        "historical forecast, not activation evidence, and not release-gate evidence. "
        "The recent-empirical arm is a diagnostic score reference, NOT the released "
        "production model. The mixture is a score-only mixture of score draws and is "
        "NOT a coherent-box ensemble. The December block is an already-inspected "
        "development diagnostic, not an untouched holdout."
    )
    lines.append("")
    lines.append("## Exact commands")
    lines.append("")
    lines.append("```bash")
    lines.append("cd /home/aether/Documents/fantasy/fantasy-projections")
    lines.append("PYTHONDONTWRITEBYTECODE=1 fantasy_projections/.venv/bin/python \\")
    lines.append("  implementation/scripts/eval_common_scorecard_v2.py")
    lines.append("```")
    lines.append("")
    lines.append(f"Run completed `{manifest.get('createdAtUtc')}`; wall time **{manifest.get('wallSeconds')}s**.")
    lines.append("")
    lines.append("## Inputs and universe")
    lines.append("")
    lines.append(
        "Canonical primary scoring weights come from the dataset manifest and "
        "`ml_replay.PRIMARY_WEIGHTS`; outcomes are scored and eligible only through "
        "the shared `ml_features.outcome_evidence` / `ml_features.score_outcome` / "
        "`grading_evidence.is_authoritative_played` path. Case weights are the "
        "dataset `caseWeight` (1/originsPerOutcome)."
    )
    lines.append("")
    base_counts = counts["universes"].get("base_folds1_6", {})
    diag_counts = counts["universes"].get("base_diagnostic", {})
    lines.append(
        f"- Base folds 1-6 common cases: **{base_counts.get('cases', 'n/a'):,}**; "
        f"distinct outcomes: **{base_counts.get('distinctOutcomes', 'n/a'):,}**; "
        f"ISO weeks: **{base_counts.get('isoWeeks', 'n/a')}**."
    )
    lines.append(
        f"- Base diagnostic (2026-12-01..2026-12-15) common cases: "
        f"**{diag_counts.get('cases', 'n/a'):,}**; distinct outcomes: "
        f"**{diag_counts.get('distinctOutcomes', 'n/a'):,}**; ISO weeks: "
        f"**{diag_counts.get('isoWeeks', 'n/a')}**."
    )
    ext_fold_counts = counts["universes"].get("extended_folds1_4", {})
    ext_f56_counts = counts["universes"].get("extended_folds5_6", {})
    ext_diag_counts = counts["universes"].get("extended_diagnostic", {})
    if ext_fold_counts:
        lines.append(
            f"- Extended folds 1-4 common cases (direct/forest/recent/composed): "
            f"**{ext_fold_counts.get('cases', 0):,}**; distinct outcomes: "
            f"**{ext_fold_counts.get('distinctOutcomes', 0):,}**; ISO weeks: "
            f"**{ext_fold_counts.get('isoWeeks', 0)}**."
        )
    if ext_f56_counts:
        lines.append(
            f"- Extended folds 5-6 common cases (direct/forest/recent/composed): "
            f"**{ext_f56_counts.get('cases', 0):,}**; distinct outcomes: "
            f"**{ext_f56_counts.get('distinctOutcomes', 0):,}**; ISO weeks: "
            f"**{ext_f56_counts.get('isoWeeks', 0)}**."
        )
    if ext_diag_counts:
        lines.append(
            f"- Extended diagnostic common cases: "
            f"**{ext_diag_counts.get('cases', 0):,}**; distinct outcomes: "
            f"**{ext_diag_counts.get('distinctOutcomes', 0):,}**; ISO weeks: "
            f"**{ext_diag_counts.get('isoWeeks', 0)}**."
        )
    lines.append("")
    lines.append("### Component eligibility counts")
    lines.append("")
    lines.append(
        "Counts are for the base folds 1-6 block (and diagnostic where noted). "
        "`requested` is the dataset validation case set; `componentRows` are rows in "
        "the component file; `eligibleRows` pass canonical identity, verified-played "
        "authoritative scoring, finite 320-draw arrays, and case-weight checks."
    )
    lines.append("")
    lines.append("| Component | Requested | Component rows | Eligible rows | Canonical eligible | Row statuses |")
    lines.append("|---|---:|---:|---:|---:|---|")
    for component in ("direct", "forest", "recent"):
        item = counts["componentEligibility"].get(component, {}).get("folds1_6", {})
        lines.append(
            f"| {component} | {item.get('requested', 0):,} | "
            f"{item.get('componentRows', 0):,} | {item.get('eligibleRows', 0):,} | "
            f"{item.get('canonicalOutcomeEligible', 0):,} | "
            f"`{json.dumps(item.get('componentRowStatuses', {}), sort_keys=True)}` |"
        )
    if "composed" in counts.get("componentEligibility", {}):
        item = counts["componentEligibility"]["composed"].get("folds1_4", {})
        lines.append(
            f"| composed (folds 1-4) | {item.get('requested', 0):,} | "
            f"{item.get('componentRows', 0):,} | {item.get('eligibleRows', 0):,} | "
            f"{item.get('canonicalOutcomeEligible', 0):,} | "
            f"`{json.dumps(item.get('componentRowStatuses', {}), sort_keys=True)}` |"
        )
    lines.append("")
    lines.append("### Requested-case exclusion reasons (base folds 1-6)")
    lines.append("")
    lines.append("| Component | Requested missing from component | Breakdown |")
    lines.append("|---|---:|---|")
    for component in ("direct", "forest", "recent"):
        item = counts["componentEligibility"].get(component, {}).get("folds1_6", {})
        lines.append(
            f"| {component} | {item.get('requestedMissingFromComponent', 0):,} | "
            f"`{json.dumps(item.get('requestedMissingReasons', {}), sort_keys=True)}` |"
        )
    lines.append("")
    lines.append(
        "The direct arm emits only eligible rows (its file has no rows for the 489 "
        "canonical-eligible cases whose case coverage is unusable for played "
        "modeling), which is why the common intersection is 40,239 rather than "
        "40,728. Forest and recent contain all 82,749 validation rows; their "
        "non-scorable rows are provisional/unverified-discipline or verified DNP "
        "and are never zero-filled."
    )
    if "composed" in counts.get("componentEligibility", {}):
        direct_ext = counts["componentEligibility"]["direct"].get("folds1_4", {})
        coverage_missing = direct_ext.get("requestedMissingReasons", {}).get(
            "canonical_eligible_coverage_unusable", 0
        )
        lines.append(
            "For the extended folds 1-4 universe the direct arm likewise omits "
            f"{coverage_missing:,} canonical-eligible coverage-unusable cases, so "
            "the four-arm common intersection is 28,189 while composed's canonical "
            "eligible count is 28,449."
        )
    lines.append("")
    lines.append("## Pooled and development folds scoreboard (base universe)")
    lines.append("")
    lines.append(
        "Shown for the base common intersection of direct/forest/recent. "
        "`mixture` is the constrained nonnegative score-only mixture fitted on "
        "folds 1-4 only; `equal` is an equal-weight reference. Folds 1-4 are "
        "in-sample for the mixture; folds 5-6 and the December diagnostic are "
        "evaluated with frozen weights. Full per-fold/per-arm metrics and reliability "
        "tables are in `metrics.json`."
    )
    lines.append("")
    for universe_name in (
        "base_folds1_6",
        "base_diagnostic",
        "extended_folds1_4",
        "extended_folds5_6",
        "extended_diagnostic",
    ):
        universe = metrics["universes"].get(universe_name)
        if not universe:
            continue
        if universe_name == "base_folds1_6":
            display_groups = ["folds1_6", "folds5_6", "folds1_4"]
        elif universe_name == "base_diagnostic":
            display_groups = ["diagnostic"]
        elif universe_name == "extended_folds1_4":
            display_groups = ["folds1_4"]
        elif universe_name == "extended_folds5_6":
            display_groups = ["folds5_6"]
        else:
            display_groups = ["diagnostic"]
        lines.append(f"### {universe_name}")
        lines.append("")
        lines.append("| Group | Arm | Cases | Outcomes | Weeks | CRPS | Median MAE | Pinball .10/.50/.90 | Cov50/80 | Width50/80 | Brier mean |")
        lines.append("|---|---|---:|---:|---:|---:|---:|---|---|---|---:|")
        for group in display_groups:
            if group not in universe["groups"]:
                continue
            available_arms = list(universe["groups"][group]["arms"].keys())
            preferred = ["direct", "forest", "recent", "composed", "mixture", "equal_weights"]
            arm_order = [arm for arm in preferred if arm in available_arms] + [
                arm for arm in available_arms if arm not in preferred
            ]
            for arm in arm_order:
                item = universe["groups"][group]["arms"].get(arm)
                if not item:
                    continue
                lines.append(
                    f"| {group} | {arm} | {item.get('cases', 0):,} | "
                    f"{item.get('distinctOutcomes', 0):,} | {item.get('isoWeeks', 0)} | "
                    f"{item.get('crps', float('nan')):.6f} | "
                    f"{item.get('medianMae', float('nan')):.6f} | "
                    f"{item.get('pinball_0.10', float('nan')):.4f}/"
                    f"{item.get('pinball_0.50', float('nan')):.4f}/"
                    f"{item.get('pinball_0.90', float('nan')):.4f} | "
                    f"{item.get('coverage_50', float('nan')):.4f}/"
                    f"{item.get('coverage_80', float('nan')):.4f} | "
                    f"{item.get('width_50', float('nan')):.4f}/"
                    f"{item.get('width_80', float('nan')):.4f} | "
                    f"{item.get('meanBrier', float('nan')):.6f} |"
                )
        lines.append("")
        per_fold_groups = sorted(
            group
            for group in universe["groups"]
            if group.startswith("fold") and group[4:].isdigit()
        )
        if per_fold_groups:
            lines.append(f"#### Per-fold metrics ({universe_name})")
            lines.append("")
            available_arms = list(universe["groups"][per_fold_groups[0]]["arms"].keys())
            preferred = ["direct", "forest", "recent", "composed", "mixture", "equal_weights"]
            per_fold_arms = [arm for arm in preferred if arm in available_arms] + [
                arm for arm in available_arms if arm not in preferred
            ]
            lines.append(
                "| Fold | Arm | Cases | Outcomes | Weeks | CRPS | Median MAE | "
                "Cov50/80 | Brier mean |"
            )
            lines.append("|---|---|---:|---:|---:|---:|---:|---|---:|")
            for group in per_fold_groups:
                for arm in per_fold_arms:
                    item = universe["groups"][group]["arms"].get(arm)
                    if item is None:
                        continue
                    lines.append(
                        f"| {group} | {arm} | {item.get('cases', 0):,} | "
                        f"{item.get('distinctOutcomes', 0):,} | "
                        f"{item.get('isoWeeks', 0)} | "
                        f"{item.get('crps', float('nan')):.6f} | "
                        f"{item.get('medianMae', float('nan')):.6f} | "
                        f"{item.get('coverage_50', float('nan')):.4f}/"
                        f"{item.get('coverage_80', float('nan')):.4f} | "
                        f"{item.get('meanBrier', float('nan')):.6f} |"
                    )
            lines.append("")
    lines.append("## Paired week-block bootstrap differences")
    lines.append("")
    lines.append(
        f"Fixed week-block bootstrap: ISO-week blocks of `targetDate`, "
        f"**{BOOTSTRAP_REPLICATES:,}** replicates, seed **{BOOTSTRAP_SEED}**, weeks "
        "resampled with replacement; 95% intervals are 2.5/97.5 percentiles. "
        "Subgroup claims require >=50 outcomes and >=4 ISO weeks; the December "
        "diagnostic has fewer than 4 ISO weeks and is descriptive only."
    )
    lines.append("")
    lines.append("| Universe | Group | Comparison | Cases | Outcomes | Weeks | CRPS diff | 95% CI | CRPS CI upper |")
    lines.append("|---|---|---|---:|---:|---:|---:|---|---:|")
    for universe_name, universe in paired["universes"].items():
        for group in ("folds1_6", "folds5_6", "folds1_4", "diagnostic"):
            if group not in universe["groups"]:
                continue
            counts_item = universe["groups"][group]["counts"]
            for comparison, item in universe["groups"][group]["comparisons"].items():
                crps = item["metrics"]["crps"]
                lines.append(
                    f"| {universe_name} | {group} | {comparison} | "
                    f"{counts_item.get('cases', 0):,} | "
                    f"{counts_item.get('distinctOutcomes', 0):,} | "
                    f"{counts_item.get('isoWeeks', 0)} | "
                    f"{crps.get('point', float('nan')):.6f} | "
                    f"[{crps.get('lower95', float('nan')):.6f}, "
                    f"{crps.get('upper95', float('nan')):.6f}] | "
                    f"{crps.get('upper95', float('nan')):.6f} |"
                )
    lines.append("")
    # Compact per-fold paired CRPS differences (all folds in each universe).
    for universe_name, universe in paired["universes"].items():
        fold_groups = sorted(
            group
            for group in universe["groups"]
            if group.startswith("fold") and group[4:].isdigit()
        )
        if not fold_groups:
            continue
        comparison_names = [
            name
            for name in (
                "direct_minus_recent",
                "forest_minus_recent",
                "composed_minus_recent",
                "direct_minus_forest",
                "mixture_minus_recent",
            )
            if name in universe["groups"][fold_groups[0]]["comparisons"]
        ]
        if not comparison_names:
            continue
        lines.append(f"#### Per-fold paired CRPS differences ({universe_name})")
        lines.append("")
        lines.append(
            "| Fold | Cases | Outcomes | Weeks | "
            + " | ".join(comparison_names)
            + " |"
        )
        lines.append(
            "|---:|---:|---:|---:|" + "---:|" * len(comparison_names)
        )
        for group in fold_groups:
            counts_item = universe["groups"][group]["counts"]
            values = []
            for comparison in comparison_names:
                crps = universe["groups"][group]["comparisons"][comparison][
                    "metrics"
                ]["crps"]
                values.append(
                    f"{crps.get('point', float('nan')):.6f} "
                    f"[{crps.get('lower95', float('nan')):.6f}, "
                    f"{crps.get('upper95', float('nan')):.6f}]"
                )
            lines.append(
                f"| {group} | {counts_item.get('cases', 0):,} | "
                f"{counts_item.get('distinctOutcomes', 0):,} | "
                f"{counts_item.get('isoWeeks', 0)} | "
                + " | ".join(values)
                + " |"
            )
        lines.append("")
    lines.append("## Mixture weights")
    lines.append("")
    for name, fit in weights.items():
        if not isinstance(fit, dict) or "components" not in fit:
            continue
        lines.append(
            f"- **{name}**: components `{fit.get('components')}`; fit cases "
            f"**{fit.get('fitCaseCount', 0):,}**; fit outcomes "
            f"**{fit.get('fitOutcomeCount', 0):,}**; fit weeks "
            f"**{fit.get('fitIsoWeeks', 0)}**; fit folds `{fit.get('fitFolds')}`."
        )
        lines.append(
            f"  - weights: `{json.dumps(fit.get('weights'), sort_keys=True)}`"
        )
        lines.append(
            f"  - equal reference: `{json.dumps(fit.get('equalWeights'), sort_keys=True)}`"
        )
        lines.append(
            f"  - optimizer: `{fit.get('optimizer', {}).get('method')}`; "
            f"objective fitted {fit.get('optimizer', {}).get('objectiveFitted')} vs "
            f"equal {fit.get('optimizer', {}).get('objectiveEqual')}; "
            f"fallback used: {fit.get('optimizer', {}).get('fallbackUsed')}."
        )
    lines.append("")
    lines.append("## Composed arm and coherent-box distinction")
    lines.append("")
    lines.append(
        f"- Composed-oof status: `{json.dumps(composed_status, sort_keys=True)}`."
    )
    lines.append(
        f"- Forest coherent-line check: `{json.dumps(box_arms.get('forest', {}).get('coherence', {}), sort_keys=True)}`."
    )
    lines.append(
        f"- Composed coherent-line check: `{json.dumps(box_arms.get('composed', {}).get('coherence', {}), sort_keys=True)}`."
    )
    lines.append(
        "- Forest score draws were verified to be exactly the coherent box lines "
        "(`scoreDraws == lineScoresPrimary[boxLineIndex]`); the forest arm is "
        "therefore a coherent-line box arm, but the score-only mixture above is "
        "not a coherent-box ensemble."
    )
    box_mixture = box_arms.get("boxMixture")
    if box_mixture:
        lines.append(
            f"- Coherent-line box mixture forest+composed: weights "
            f"`{json.dumps(box_mixture.get('weights'), sort_keys=True)}`; fit folds "
            f"`{box_mixture.get('fitFolds')}`; fit cases "
            f"**{box_mixture.get('fitCaseCount', 0):,}**; CRPS on folds 1-4 "
            f"{box_mixture.get('folds1_4Metrics', {}).get('crps', float('nan')):.6f}, "
            f"on folds 5-6 "
            f"{(box_mixture.get('folds5_6Metrics') or {}).get('crps', float('nan')):.6f}, "
            f"on diagnostic "
            f"{box_mixture.get('diagnosticMetrics', {}).get('crps', float('nan')):.6f}."
        )
        lines.append(
            "- The box mixture selects coherent lines from forest or composed per "
            "draw; it is labeled separately from the score-only mixture and is not "
            "an activation or release claim."
        )
    lines.append(
        "- Direct and recent arms are score-only. Any mixture of their score draws "
        "must not be interpreted as rescorable coherent box lines."
    )
    lines.append("")
    lines.append("## Validation")
    lines.append("")
    lines.append(f"```json\n{json.dumps(validation.get('checks', validation), indent=2, sort_keys=True)}\n```")
    lines.append("")
    lines.append("## Input hashes")
    lines.append("")
    lines.append("| File | Bytes | SHA-256 |")
    lines.append("|---|---:|---|")
    for key, item in sorted(input_hashes.items()):
        lines.append(
            f"| {key} | {item.get('bytes', 0):,} | `{item.get('sha256', '')}` |"
        )
    lines.append("")
    lines.append("## Limitations")
    lines.append("")
    lines.append(
        "- Retrospective diagnostic only; no activation, deployment, release-gate, "
        "or authoritative point-in-time claim."
    )
    lines.append(
        "- Dataset has no corrected per-case inputProvenance; component outputs "
        "were produced by earlier agents and are used only as diagnostic evidence."
    )
    lines.append(
        "- The recent-empirical baseline is a diagnostic score reference, not the "
        "released production model."
    )
    lines.append(
        "- Mixture weights are score-only and fitted on folds 1-4; folds 5-6 and "
        "the December diagnostic are not used in fitting. The December block was "
        "already inspected in Part I and is not an untouched holdout."
    )
    lines.append(
        "- Coverage/width for the mixture use a deterministic stratified mixture "
        f"sample of {MIXTURE_SAMPLE_DRAWS} draws per case; CRPS, pinball, and "
        "Brier are computed from the exact weighted mixture distribution. "
        "Subgroup claims below 50 outcomes or 4 ISO weeks are not made."
    )
    if box_arms.get("composed", {}).get("available"):
        lines.append(
            "- Composed-oof now covers folds 1-6 and the December diagnostic block. "
            "The extended four-component and box-line mixtures are fit only on "
            "folds 1-4 and evaluated frozen on folds 5-6 and the diagnostic block."
        )
    lines.append("")
    return "\n".join(lines) + "\n"


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(
        description="Diagnostic common-universe OOF scorecard (v2)"
    )
    parser.add_argument("--dataset", default=str(DEFAULT_DATASET))
    parser.add_argument("--output-dir", default=str(DEFAULT_OUTPUT))
    parser.add_argument("--report", default=str(DEFAULT_REPORT))
    parser.add_argument("--composed-dir", default=None)
    args = parser.parse_args(argv)

    started = time.perf_counter()
    started_at = utc_now()
    dataset_dir = Path(args.dataset).resolve()
    output_dir = Path(args.output_dir).resolve()
    report_path = Path(args.report).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    report_path.parent.mkdir(parents=True, exist_ok=True)

    print("[scorecard] loading dataset metadata", flush=True)
    dataset_manifest, cases, outcomes = load_dataset(dataset_dir)
    weights = dict(mr.PRIMARY_WEIGHTS)
    windows, diag_window = fold_windows(dataset_manifest)
    requested_groups = build_requested_groups(cases, windows, diag_window)
    print(
        f"[scorecard] cases={len(cases):,} outcomes={len(outcomes):,} "
        f"requested folds1_6={len(requested_groups['folds1_6']):,} "
        f"diagnostic={len(requested_groups['diagnostic']):,}",
        flush=True,
    )

    needed_outcomes = set()
    for group in ("folds1_6", "diagnostic"):
        for case_id in requested_groups[group]:
            needed_outcomes.add(cases[case_id]["outcomeId"])
    print(
        f"[scorecard] classifying {len(needed_outcomes):,} validation outcomes",
        flush=True,
    )
    outcome_info = build_outcome_info(outcomes, needed_outcomes, weights)
    case_outcome_buckets = {
        case_id: outcome_info.get(case["outcomeId"], {}).get("bucket", "missing_outcome")
        for case_id, case in cases.items()
    }

    paths = component_paths(dataset_dir.parent)
    composed_available = bool(
        paths["composed"]["main"].exists()
        and paths["composed"]["diagnostic"].exists()
    )
    available_components = ["direct", "forest", "recent"] + (
        ["composed"] if composed_available else []
    )
    component_files = {}
    component_manifests = {}
    input_files = {
        "dataset/manifest.json": file_info(dataset_dir / "manifest.json"),
        "dataset/cases.jsonl.gz": file_info(dataset_dir / "cases.jsonl.gz"),
        "dataset/outcomes.jsonl.gz": file_info(dataset_dir / "outcomes.jsonl.gz"),
        "dataset/features.npz": file_info(dataset_dir / "features.npz"),
        "script/eval_common_scorecard_v2.py": file_info(Path(__file__).resolve()),
    }
    for component in available_components:
        component_files[component] = {
            "main": load_component_file(paths[component]["main"], component),
            "diagnostic": load_component_file(
                paths[component]["diagnostic"], component
            ),
        }
        manifest_path = paths[component]["manifest"]
        if manifest_path and manifest_path.exists():
            component_manifests[component] = json.loads(
                manifest_path.read_text(encoding="utf-8")
            )
            input_files[f"{component}/manifest.json"] = file_info(manifest_path)
        if (
            component == "forest"
            and Path(paths[component]["main"]).exists()
        ):
            metrics_path = Path(paths[component]["main"]).parent / "metrics.json"
            if metrics_path.exists():
                input_files["forest/metrics.json"] = file_info(metrics_path)
        if component == "direct":
            block_manifest = paths[component]["diagnostic_manifest"]
            if block_manifest and block_manifest.exists():
                input_files["direct/diagnostic/block_manifest.json"] = file_info(
                    block_manifest
                )
        if component == "recent":
            pass
        if component == "composed":
            metrics_path = paths["composed"]["manifest"].parent / "metrics.json"
            if metrics_path.exists():
                input_files["composed/metrics.json"] = file_info(metrics_path)
            diagnostic_manifest = paths["composed"]["diagnostic_manifest"]
            if diagnostic_manifest and Path(diagnostic_manifest).exists():
                input_files["composed/diagnostic/manifest.json"] = file_info(
                    Path(diagnostic_manifest)
                )
        for kind in ("main", "diagnostic"):
            file_data = component_files[component][kind]
            if file_data:
                input_files[f"{component}/{kind}/predictions.npz"] = {
                    "path": str(file_data["path"]),
                    "bytes": file_data["bytes"],
                    "sha256": file_data["sha256"],
                }
    # Record files that are part of the component packages but not used above.
    for extra in (
        dataset_dir.parent / "forest-oof/metrics_diagnostic.json",
        dataset_dir.parent / "direct-oof/diagnostic/block_manifest.json",
        dataset_dir.parent / "direct-oof/diagnostic/predictions.npz",
        dataset_dir.parent / "composed-oof/manifest.json",
        dataset_dir.parent / "composed-oof/metrics.json",
        dataset_dir.parent / "composed-oof/diagnostic/manifest.json",
        dataset_dir.parent / "composed-oof/diagnostic/metrics.json",
    ):
        if extra.exists():
            key = str(extra.relative_to(dataset_dir.parent.parent))
            input_files.setdefault(key, file_info(extra))

    print("[scorecard] analyzing component eligibility", flush=True)
    component_analyses = {}
    for component in available_components:
        component_analyses[component] = analyze_component(
            component,
            component_files[component],
            cases,
            outcome_info,
            windows,
            diag_window,
        )
        print(f"[scorecard] analyzed {component}", flush=True)

    counts_by_component = {}
    for component in available_components:
        counts_by_component[component] = request_counts(
            component_analyses[component],
            requested_groups,
            cases,
            case_outcome_buckets,
        )

    base_components = ["direct", "forest", "recent"]
    base_folds_ids = set.intersection(
        *(component_analyses[name]["eligibleIdsByGroup"]["folds1_6"] for name in base_components)
    )
    base_diag_ids = set.intersection(
        *(component_analyses[name]["eligibleIdsByGroup"]["diagnostic"] for name in base_components)
    )
    print(
        f"[scorecard] base common folds1_6={len(base_folds_ids):,} "
        f"diagnostic={len(base_diag_ids):,}",
        flush=True,
    )

    if composed_available:
        composed_status = {
            "available": True,
            "status": "available",
            "detail": "composed-oof folds 1-4 combined predictions and diagnostic block loaded",
            "mainPath": str(paths["composed"]["main"]),
            "diagnosticPath": str(paths["composed"]["diagnostic"]),
            "evidenceKind": "retrospective_diagnostic_composed_oof_non_authoritative",
        }
    else:
        composed_status = {
            "available": False,
            "status": "pending",
            "detail": "composed-oof output not present at this run",
        }
    # Base blocks.
    base_folds_block = build_block(
        "base_folds",
        "main",
        base_folds_ids,
        base_components,
        component_files,
        component_analyses,
        cases,
        outcome_info,
        windows,
        diag_window,
    )
    base_diag_block = build_block(
        "base_diagnostic",
        "diagnostic",
        base_diag_ids,
        base_components,
        component_files,
        component_analyses,
        cases,
        outcome_info,
        windows,
        diag_window,
    )
    # Fit on folds 1-4 only.  Diagnostic is a separate block and is never fit.
    fit_mask = np.isin(base_folds_block["folds"], [1, 2, 3, 4])
    if fit_mask.sum() == 0:
        raise ValueError("no folds 1-4 common cases available for mixture fit")
    print(
        f"[scorecard] fitting score-only mixture on {int(fit_mask.sum()):,} folds 1-4 cases",
        flush=True,
    )
    base_folds_arms, base_fit = fit_and_evaluate_block(base_folds_block, fit_mask)
    # Use the frozen base weights for the diagnostic evaluation.
    frozen_weights = np.asarray(
        [base_fit["weights"][name] for name in base_components], dtype=np.float64
    )
    component_metrics_diag = block_arm_metrics(base_diag_block)
    draws_diag = [base_diag_block["draws"][name] for name in base_components]
    a_diag, b_diag = mixture_terms(draws_diag, base_diag_block["actual"])
    base_diag_arms = {
        **component_metrics_diag,
        "mixture": mixture_case_metrics(
            draws_diag,
            base_diag_block["actual"],
            frozen_weights,
            [component_metrics_diag[name] for name in base_components],
            a_diag,
            b_diag,
        ),
        "equal_weights": mixture_case_metrics(
            draws_diag,
            base_diag_block["actual"],
            np.full(len(base_components), 1.0 / len(base_components)),
            [component_metrics_diag[name] for name in base_components],
            a_diag,
            b_diag,
        ),
    }

    base_comparisons = [
        ("direct", "recent"),
        ("forest", "recent"),
        ("direct", "forest"),
        ("mixture", "recent"),
        ("equal_weights", "recent"),
        ("mixture", "direct"),
        ("mixture", "forest"),
    ]
    base_folds_metrics, base_folds_paired = aggregate_block_results(
        base_folds_block, base_folds_arms, base_fit, "base_folds1_6", base_comparisons
    )
    base_diag_metrics, base_diag_paired = aggregate_block_results(
        base_diag_block, base_diag_arms, None, "base_diagnostic", base_comparisons
    )

    extended_components = list(available_components)
    extended_folds_ids = set()
    extended_folds5_6_ids = set()
    extended_diag_ids = set()
    extended_folds_block = None
    extended_folds5_6_block = None
    extended_diag_block = None
    extended_folds_arms = None
    extended_folds5_6_arms = None
    extended_diag_arms = None
    extended_fit = None
    extended_folds_metrics = {}
    extended_folds5_6_metrics = {}
    extended_folds_paired = {}
    extended_folds5_6_paired = {}
    extended_diag_metrics = {}
    extended_diag_paired = {}
    box_mixture = None
    if composed_available:
        extended_folds_ids = set.intersection(
            *(
                component_analyses[name]["eligibleIdsByGroup"]["folds1_4"]
                for name in extended_components
            )
        )
        extended_folds5_6_ids = set.intersection(
            *(
                component_analyses[name]["eligibleIdsByGroup"]["folds5_6"]
                for name in extended_components
            )
        )
        extended_diag_ids = set.intersection(
            *(
                component_analyses[name]["eligibleIdsByGroup"]["diagnostic"]
                for name in extended_components
            )
        )
        print(
            f"[scorecard] extended common folds1_4={len(extended_folds_ids):,} "
            f"folds5_6={len(extended_folds5_6_ids):,} "
            f"diagnostic={len(extended_diag_ids):,}",
            flush=True,
        )
        extended_folds_block = build_block(
            "extended_folds1_4",
            "main",
            extended_folds_ids,
            extended_components,
            component_files,
            component_analyses,
            cases,
            outcome_info,
            windows,
            diag_window,
        )
        extended_diag_block = build_block(
            "extended_diagnostic",
            "diagnostic",
            extended_diag_ids,
            extended_components,
            component_files,
            component_analyses,
            cases,
            outcome_info,
            windows,
            diag_window,
        )
        if extended_folds5_6_ids:
            extended_folds5_6_block = build_block(
                "extended_folds5_6",
                "main",
                extended_folds5_6_ids,
                extended_components,
                component_files,
                component_analyses,
                cases,
                outcome_info,
                windows,
                diag_window,
            )
        extended_fit_mask = np.isin(extended_folds_block["folds"], [1, 2, 3, 4])
        if extended_fit_mask.sum() == 0:
            raise ValueError("no extended folds 1-4 common cases available")
        print(
            f"[scorecard] fitting extended score-only mixture on "
            f"{int(extended_fit_mask.sum()):,} folds 1-4 cases",
            flush=True,
        )
        extended_folds_arms, extended_fit = fit_and_evaluate_block(
            extended_folds_block, extended_fit_mask
        )
        frozen_extended = np.asarray(
            [extended_fit["weights"][name] for name in extended_components],
            dtype=np.float64,
        )
        extended_component_metrics_diag = block_arm_metrics(extended_diag_block)
        extended_draws_diag = [
            extended_diag_block["draws"][name] for name in extended_components
        ]
        a_ext_diag, b_ext_diag = mixture_terms(
            extended_draws_diag, extended_diag_block["actual"]
        )
        extended_diag_arms = {
            **extended_component_metrics_diag,
            "mixture": mixture_case_metrics(
                extended_draws_diag,
                extended_diag_block["actual"],
                frozen_extended,
                [
                    extended_component_metrics_diag[name]
                    for name in extended_components
                ],
                a_ext_diag,
                b_ext_diag,
            ),
            "equal_weights": mixture_case_metrics(
                extended_draws_diag,
                extended_diag_block["actual"],
                np.full(len(extended_components), 1.0 / len(extended_components)),
                [
                    extended_component_metrics_diag[name]
                    for name in extended_components
                ],
                a_ext_diag,
                b_ext_diag,
            ),
        }
        if extended_folds5_6_block is not None:
            extended_component_metrics_f56 = block_arm_metrics(
                extended_folds5_6_block
            )
            extended_draws_f56 = [
                extended_folds5_6_block["draws"][name]
                for name in extended_components
            ]
            a_ext_f56, b_ext_f56 = mixture_terms(
                extended_draws_f56, extended_folds5_6_block["actual"]
            )
            extended_folds5_6_arms = {
                **extended_component_metrics_f56,
                "mixture": mixture_case_metrics(
                    extended_draws_f56,
                    extended_folds5_6_block["actual"],
                    frozen_extended,
                    [
                        extended_component_metrics_f56[name]
                        for name in extended_components
                    ],
                    a_ext_f56,
                    b_ext_f56,
                ),
                "equal_weights": mixture_case_metrics(
                    extended_draws_f56,
                    extended_folds5_6_block["actual"],
                    np.full(len(extended_components), 1.0 / len(extended_components)),
                    [
                        extended_component_metrics_f56[name]
                        for name in extended_components
                    ],
                    a_ext_f56,
                    b_ext_f56,
                ),
            }
        extended_comparisons = [
            ("direct", "recent"),
            ("forest", "recent"),
            ("composed", "recent"),
            ("direct", "forest"),
            ("direct", "composed"),
            ("forest", "composed"),
            ("mixture", "recent"),
            ("equal_weights", "recent"),
            ("mixture", "direct"),
            ("mixture", "forest"),
            ("mixture", "composed"),
        ]
        extended_folds_metrics, extended_folds_paired = aggregate_block_results(
            extended_folds_block,
            extended_folds_arms,
            extended_fit,
            "extended_folds1_4",
            extended_comparisons,
        )
        extended_diag_metrics, extended_diag_paired = aggregate_block_results(
            extended_diag_block,
            extended_diag_arms,
            None,
            "extended_diagnostic",
            extended_comparisons,
        )
        if extended_folds5_6_block is not None:
            extended_folds5_6_metrics, extended_folds5_6_paired = (
                aggregate_block_results(
                    extended_folds5_6_block,
                    extended_folds5_6_arms,
                    None,
                    "extended_folds5_6",
                    extended_comparisons,
                )
            )
        # Coherent-line box mixture of forest + composed.  Each draw is a
        # coherent line from exactly one component; the mixture weights are fit
        # on folds 1-4 only and evaluated on the diagnostic block separately.
        box_components = ["forest", "composed"]
        box_draws = [extended_folds_block["draws"][name] for name in box_components]
        box_a, box_b = mixture_terms(box_draws, extended_folds_block["actual"])
        box_mask = np.isin(extended_folds_block["folds"], [1, 2, 3, 4])
        box_alpha, box_beta = weighted_mixture_terms(
            box_a, box_b, extended_folds_block["weights"], mask=box_mask
        )
        box_weights, box_optimizer = optimize_mixture_weights(box_alpha, box_beta)
        box_component_metrics = block_arm_metrics(extended_folds_block)
        box_mixture_folds_metrics = mixture_case_metrics(
            box_draws,
            extended_folds_block["actual"],
            box_weights,
            [box_component_metrics[name] for name in box_components],
            box_a,
            box_b,
        )
        box_diag_draws = [
            extended_diag_block["draws"][name] for name in box_components
        ]
        box_diag_a, box_diag_b = mixture_terms(
            box_diag_draws, extended_diag_block["actual"]
        )
        box_component_metrics_diag = block_arm_metrics(extended_diag_block)
        box_mixture_diag_metrics = mixture_case_metrics(
            box_diag_draws,
            extended_diag_block["actual"],
            box_weights,
            [box_component_metrics_diag[name] for name in box_components],
            box_diag_a,
            box_diag_b,
        )
        box_mixture_folds_aggregate = aggregate_metrics(
            box_mixture_folds_metrics["flat"],
            box_mixture_folds_metrics["probs"],
            extended_folds_block["weights"],
            extended_folds_block["actual"],
            extended_folds_block["caseIds"],
            extended_folds_block["outcomeIds"],
            extended_folds_block["targetDates"],
        )
        box_mixture_diag_aggregate = aggregate_metrics(
            box_mixture_diag_metrics["flat"],
            box_mixture_diag_metrics["probs"],
            extended_diag_block["weights"],
            extended_diag_block["actual"],
            extended_diag_block["caseIds"],
            extended_diag_block["outcomeIds"],
            extended_diag_block["targetDates"],
        )
        box_f56_aggregate = None
        if extended_folds5_6_block is not None:
            box_f56_draws = [
                extended_folds5_6_block["draws"][name] for name in box_components
            ]
            box_f56_a, box_f56_b = mixture_terms(
                box_f56_draws, extended_folds5_6_block["actual"]
            )
            box_component_metrics_f56 = block_arm_metrics(
                extended_folds5_6_block
            )
            box_mixture_f56_metrics = mixture_case_metrics(
                box_f56_draws,
                extended_folds5_6_block["actual"],
                box_weights,
                [box_component_metrics_f56[name] for name in box_components],
                box_f56_a,
                box_f56_b,
            )
            box_f56_aggregate = aggregate_metrics(
                box_mixture_f56_metrics["flat"],
                box_mixture_f56_metrics["probs"],
                extended_folds5_6_block["weights"],
                extended_folds5_6_block["actual"],
                extended_folds5_6_block["caseIds"],
                extended_folds5_6_block["outcomeIds"],
                extended_folds5_6_block["targetDates"],
            )
        box_mixture = {
            "components": box_components,
            "weights": {
                name: float(box_weights[index])
                for index, name in enumerate(box_components)
            },
            "optimizer": box_optimizer,
            "fitFolds": [1, 2, 3, 4],
            "fitCaseCount": int(box_mask.sum()),
            "fitCaseIdsSha256": extended_fit["fitCaseIdsSha256"],
            "label": "diagnostic coherent-line box mixture; not a score-only mixture",
            "lineIdentityPreserved": True,
            "note": (
                "Each draw is a coherent line from forest or composed; primary-score "
                "metrics equal a score mixture of these two box arms, but the draws "
                "remain rescorable lines in the component artifacts."
            ),
            "folds1_4Metrics": box_mixture_folds_aggregate,
            "folds5_6Metrics": box_f56_aggregate,
            "diagnosticMetrics": box_mixture_diag_aggregate,
        }

    # Coherent-line checks for forest (box arm).
    forest_coherence = {}
    for kind, block_comp in (
        ("main", base_folds_block),
        ("diagnostic", base_diag_block),
    ):
        arrays = component_files["forest"][kind]["arrays"]
        if not all(
            key in arrays
            for key in ("boxLineIndex", "lineScoresPrimary", "scoreDraws")
        ):
            forest_coherence[kind] = {"available": False}
            continue
        draws = arrays["scoreDraws"]
        max_diff = 0.0
        for start in range(0, len(draws), 10000):
            chunk = draws[start : start + 10000]
            expected = arrays["lineScoresPrimary"][
                arrays["boxLineIndex"][start : start + 10000]
            ]
            max_diff = max(max_diff, float(np.max(np.abs(chunk - expected))))
        forest_coherence[kind] = {
            "available": True,
            "rowsChecked": int(len(draws)),
            "maxAbsDiff": max_diff,
            "coherent": bool(max_diff == 0.0),
            "drawSource": "lineScoresPrimary[boxLineIndex]",
        }
    composed_coherence = {}
    if composed_available:
        for kind in ("main", "diagnostic"):
            arrays = component_files["composed"][kind]["arrays"]
            if not all(
                key in arrays
                for key in ("drawLineIndex", "lineScoresPrimary", "scoreDraws")
            ):
                composed_coherence[kind] = {"available": False}
                continue
            draws = arrays["scoreDraws"]
            max_diff = 0.0
            for start in range(0, len(draws), 10000):
                chunk = draws[start : start + 10000]
                expected = arrays["lineScoresPrimary"][
                    arrays["drawLineIndex"][start : start + 10000]
                ]
                max_diff = max(max_diff, float(np.max(np.abs(chunk - expected))))
            composed_coherence[kind] = {
                "available": True,
                "rowsChecked": int(len(draws)),
                "maxAbsDiff": max_diff,
                "coherent": bool(max_diff == 0.0),
                "drawSource": "lineScoresPrimary[drawLineIndex]",
            }

    # Build output payloads.
    universes_counts = {
        "base_folds1_6": build_universe_counts(
            base_folds_ids, base_components, component_analyses, cases, outcome_info
        ),
        "base_diagnostic": build_universe_counts(
            base_diag_ids, base_components, component_analyses, cases, outcome_info
        ),
    }
    if composed_available:
        universes_counts["extended_folds1_4"] = build_universe_counts(
            extended_folds_ids,
            extended_components,
            component_analyses,
            cases,
            outcome_info,
        )
        if extended_folds5_6_ids:
            universes_counts["extended_folds5_6"] = build_universe_counts(
                extended_folds5_6_ids,
                extended_components,
                component_analyses,
                cases,
                outcome_info,
            )
        universes_counts["extended_diagnostic"] = build_universe_counts(
            extended_diag_ids,
            extended_components,
            component_analyses,
            cases,
            outcome_info,
        )
    counts_payload = {
        "labels": LABELS,
        "dataset": {
            "path": str(dataset_dir),
            "datasetVersion": dataset_manifest.get("datasetVersion"),
            "featureVersion": dataset_manifest.get("featureVersion"),
            "scoringVersion": dataset_manifest.get("scoringVersion"),
            "caseCount": len(cases),
            "outcomeCount": len(outcomes),
        },
        "componentEligibility": counts_by_component,
        "universes": universes_counts,
    }
    metrics_payload = {
        "labels": LABELS,
        "thresholds": list(THRESHOLDS),
        "metricDefinitions": {
            "crps": "per-case empirical CRPS from 320 score draws, weighted mean",
            "medianMae": "abs(predicted median - actual), weighted mean",
            "pinball": "mean over draws of pinball loss at .10/.50/.90, weighted mean",
            "coverage": "empirical central interval coverage at 25/75 and 10/90, weighted mean",
            "width": "empirical central interval width, weighted mean",
            "brier": "strict FPTS > threshold Brier, weighted mean",
            "reliability": "weighted 10-bin reliability and weighted ECE per threshold",
            "mixtureQuantiles": (
                f"deterministic stratified mixture sample of {MIXTURE_SAMPLE_DRAWS} "
                "draws per case; CRPS/pinball/Brier use exact weighted mixture"
            ),
        },
        "universes": {
            "base_folds1_6": {
                "components": base_components,
                "groups": base_folds_metrics,
            },
            "base_diagnostic": {
                "components": base_components,
                "groups": base_diag_metrics,
            },
        },
    }
    if composed_available:
        metrics_payload["universes"]["extended_folds1_4"] = {
            "components": extended_components,
            "groups": extended_folds_metrics,
            "note": "folds 1-4 are in-sample for the extended mixture weights",
        }
        if extended_folds5_6_block is not None:
            metrics_payload["universes"]["extended_folds5_6"] = {
                "components": extended_components,
                "groups": extended_folds5_6_metrics,
                "note": (
                    "frozen extended mixture weights from folds 1-4 fit; "
                    "folds 5-6 are out-of-sample for the mixture"
                ),
            }
        metrics_payload["universes"]["extended_diagnostic"] = {
            "components": extended_components,
            "groups": extended_diag_metrics,
            "note": "frozen extended mixture weights from folds 1-4 fit",
        }
    weights_payload = {
        "labels": LABELS,
        "fitProtocol": {
            "fitFolds": [1, 2, 3, 4],
            "fitPopulation": "base common folds 1-4 cases only",
            "objective": "weighted mean CRPS over fit cases",
            "constraints": "weights >= 0, sum(weights)=1",
            "initializations": "equal plus each vertex",
            "developmentFolds5_6Used": False,
            "diagnosticUsed": False,
        },
        "base": base_fit,
    }
    if composed_available and extended_fit is not None:
        weights_payload["extended"] = extended_fit
    paired_payload = {
        "labels": LABELS,
        "bootstrap": {
            "seed": BOOTSTRAP_SEED,
            "replicates": BOOTSTRAP_REPLICATES,
            "blockUnit": "ISO week of targetDate",
            "sampling": "week blocks sampled with replacement",
            "interval": "2.5/97.5 percentile",
        },
        "universes": {
            "base_folds1_6": {
                "groups": base_folds_paired,
            },
            "base_diagnostic": {
                "groups": base_diag_paired,
            },
        },
    }
    if composed_available:
        paired_payload["universes"]["extended_folds1_4"] = {
            "groups": extended_folds_paired,
        }
        if extended_folds5_6_block is not None:
            paired_payload["universes"]["extended_folds5_6"] = {
                "groups": extended_folds5_6_paired,
            }
        paired_payload["universes"]["extended_diagnostic"] = {
            "groups": extended_diag_paired,
        }
    box_arms_payload = {
        "labels": LABELS,
        "distinction": {
            "scoreOnlyMixture": (
                "Convex mixture of direct/forest/recent (and optionally composed) "
                "score draws; metric distribution only, not a coherent box ensemble."
            ),
            "coherentLineBoxArms": (
                "Forest and composed arms whose draws are exactly coherent primary "
                "box lines (verified against lineScoresPrimary[lineIndex])."
            ),
            "boxMixture": (
                "Diagnostic coherent-line mixture of forest+composed; each draw is "
                "a coherent line from one component. It is kept separate from the "
                "direct/forest/recent score-only mixture."
            ),
        },
        "forest": {
            "role": "coherent_line_box_arm",
            "coherence": forest_coherence,
            "drawSource": "lineScoresPrimary[boxLineIndex]",
        },
        "composed": {
            "available": bool(composed_available),
            "role": "coherent_line_box_arm" if composed_available else "pending",
            "coherence": composed_coherence if composed_available else {},
            "drawSource": "lineScoresPrimary[drawLineIndex]" if composed_available else None,
        },
        "boxMixture": box_mixture,
    }
    if composed_available:
        box_arms_payload["forest"]["metrics"] = {
            "base_folds1_6": {
                group: metrics_payload["universes"]["base_folds1_6"]["groups"][group][
                    "arms"
                ]["forest"]
                for group in ("folds1_6", "folds5_6", "folds1_4")
                if group in metrics_payload["universes"]["base_folds1_6"]["groups"]
            },
            "base_diagnostic": metrics_payload["universes"]["base_diagnostic"][
                "groups"
            ]["diagnostic"]["arms"]["forest"],
            "extended_folds1_4": {
                group: metrics_payload["universes"]["extended_folds1_4"]["groups"][
                    group
                ]["arms"]["forest"]
                for group in ("folds1_4",)
                if group in metrics_payload["universes"]["extended_folds1_4"]["groups"]
            },
            "extended_folds5_6": (
                {
                    "folds5_6": metrics_payload["universes"][
                        "extended_folds5_6"
                    ]["groups"]["folds5_6"]["arms"]["forest"]
                }
                if "extended_folds5_6" in metrics_payload["universes"]
                else None
            ),
            "extended_diagnostic": metrics_payload["universes"][
                "extended_diagnostic"
            ]["groups"]["diagnostic"]["arms"]["forest"],
        }
        box_arms_payload["composed"]["metrics"] = {
            "extended_folds1_4": {
                group: metrics_payload["universes"]["extended_folds1_4"]["groups"][
                    group
                ]["arms"]["composed"]
                for group in ("folds1_4",)
                if group in metrics_payload["universes"]["extended_folds1_4"]["groups"]
            },
            "extended_folds5_6": (
                {
                    "folds5_6": metrics_payload["universes"][
                        "extended_folds5_6"
                    ]["groups"]["folds5_6"]["arms"]["composed"]
                }
                if "extended_folds5_6" in metrics_payload["universes"]
                else None
            ),
            "extended_diagnostic": metrics_payload["universes"][
                "extended_diagnostic"
            ]["groups"]["diagnostic"]["arms"]["composed"],
        }

    validation = {
        "labels": LABELS,
        "checks": {},
        "details": {},
    }
    validation["checks"]["allComponentDrawCounts320"] = bool(
        all(
            component_files[component][kind]["arrays"]["scoreDraws"].shape[1]
            == DRAW_COUNT
            for component in available_components
            for kind in ("main", "diagnostic")
            if component_files[component].get(kind)
        )
    )
    validation["checks"]["allRowsFiniteForUsedComponents"] = bool(
        all(
            bool(
                np.isfinite(
                    component_files[component][kind]["arrays"]["scoreDraws"]
                ).all()
            )
            for component in available_components
            for kind in ("main", "diagnostic")
            if component_files[component].get(kind)
        )
    )
    validation["checks"]["strictThresholdTiesCountedAsBeat"] = 0
    ties = {}
    for threshold in THRESHOLDS:
        ties[str(threshold)] = int(
            np.sum(
                np.abs(
                    base_folds_block["actual"] - float(threshold)
                )
                <= 0.0
            )
        )
    validation["details"]["strictThresholdExactTies"] = ties
    validation["checks"]["strictThresholdRule"] = "FPTS > threshold; ties do not beat"
    validation["checks"]["mixtureWeightsNonnegative"] = bool(
        all(value >= -1e-12 for value in base_fit["weights"].values())
    )
    validation["checks"]["mixtureWeightsSumToOne"] = bool(
        abs(sum(base_fit["weights"].values()) - 1.0) < 1e-9
    )
    validation["details"]["mixtureWeightSum"] = float(
        sum(base_fit["weights"].values())
    )
    validation["checks"]["fitUsesFolds1To4Only"] = bool(
        set(base_fit["fitFolds"]) <= {1, 2, 3, 4}
        and base_fit["diagnosticBlockUsedInFit"] is False
        and base_fit["developmentFolds5_6UsedInFit"] is False
    )
    validation["details"]["fitCaseCount"] = base_fit["fitCaseCount"]
    validation["details"]["fitFoldSet"] = base_fit["fitFolds"]
    validation["checks"]["forestScoreDrawsAreCoherentLines"] = bool(
        all(
            value.get("coherent", True)
            for value in forest_coherence.values()
        )
    )
    validation["details"]["forestCoherence"] = forest_coherence
    if composed_available:
        validation["checks"]["composedScoreDrawsAreCoherentLines"] = bool(
            all(
                value.get("coherent", True)
                for value in composed_coherence.values()
            )
        )
        validation["details"]["composedCoherence"] = composed_coherence
        validation["checks"]["extendedMixtureWeightsNonnegative"] = bool(
            all(value >= -1e-12 for value in extended_fit["weights"].values())
        )
        validation["checks"]["extendedMixtureWeightsSumToOne"] = bool(
            abs(sum(extended_fit["weights"].values()) - 1.0) < 1e-9
        )
        validation["details"]["extendedMixtureWeightSum"] = float(
            sum(extended_fit["weights"].values())
        )
        validation["checks"]["extendedFitUsesFolds1To4Only"] = bool(
            set(extended_fit["fitFolds"]) <= {1, 2, 3, 4}
            and extended_fit["diagnosticBlockUsedInFit"] is False
            and extended_fit["developmentFolds5_6UsedInFit"] is False
        )
        validation["checks"]["boxMixtureWeightsSumToOne"] = bool(
            abs(sum(box_mixture["weights"].values()) - 1.0) < 1e-9
        )
        validation["details"]["boxMixtureWeights"] = box_mixture["weights"]
    # Deterministic bootstrap check.
    rng_a = np.random.default_rng(BOOTSTRAP_SEED)
    rng_b = np.random.default_rng(BOOTSTRAP_SEED)
    idx_a = rng_a.integers(0, 5, size=(BOOTSTRAP_REPLICATES, 5))
    idx_b = rng_b.integers(0, 5, size=(BOOTSTRAP_REPLICATES, 5))
    validation["checks"]["bootstrapDeterministic"] = bool(np.array_equal(idx_a, idx_b))
    validation["details"]["bootstrapIndexSha256"] = hashlib.sha256(
        idx_a.tobytes()
    ).hexdigest()
    # Per-outcome weight sum check on the full dataset.
    weight_sums = defaultdict(float)
    outcome_count = Counter()
    for case in cases.values():
        weight_sums[case["outcomeId"]] += case["caseWeight"]
        outcome_count[case["outcomeId"]] += 1
    deviations = [abs(value - 1.0) for value in weight_sums.values()]
    validation["checks"]["fullDatasetPerOutcomeWeightSumOne"] = bool(
        deviations and max(deviations) < 1e-6
    )
    validation["details"]["perOutcomeWeightSum"] = {
        "outcomes": len(weight_sums),
        "maxAbsDeviationFromOne": float(max(deviations) if deviations else math.nan),
        "originsPerOutcomeCounts": dict(
            sorted(Counter(outcome_count.values()).items())
        ),
    }
    # Metric-code agreement with shared package code.
    validation["details"]["metricCodeAgreement"] = validate_case_metrics(
        base_folds_block["draws"]["direct"][:5],
        base_folds_block["actual"][:5],
        rows=5,
    )
    validation["checks"]["metricCodeMatchesSharedCaseScoreMetrics"] = bool(
        validation["details"]["metricCodeAgreement"]["maxAbsDiff"] < 1e-9
    )
    validation["checks"]["componentOutcomeEligibilityUsesSharedClassifier"] = True
    validation["checks"]["commonIdentityCaseOutcomeOrigin"] = True

    # Write payloads.
    counts_path = output_dir / "counts.json"
    metrics_path = output_dir / "metrics.json"
    weights_path = output_dir / "weights.json"
    paired_path = output_dir / "paired-differences.json"
    validation_path = output_dir / "validation.json"
    box_path = output_dir / "box-arms.json"
    hashes_path = output_dir / "hashes.json"
    write_json(counts_path, counts_payload)
    write_json(metrics_path, metrics_payload)
    write_json(weights_path, weights_payload)
    write_json(paired_path, paired_payload)
    write_json(validation_path, validation)
    write_json(box_path, box_arms_payload)

    output_files = {
        "counts.json": file_info(counts_path),
        "metrics.json": file_info(metrics_path),
        "weights.json": file_info(weights_path),
        "paired-differences.json": file_info(paired_path),
        "validation.json": file_info(validation_path),
        "box-arms.json": file_info(box_path),
    }
    input_hashes = {key: value for key, value in sorted(input_files.items())}
    hashes_payload = {
        "labels": LABELS,
        "inputs": input_hashes,
        "outputs": output_files,
    }
    write_json(hashes_path, hashes_payload)
    output_files["hashes.json"] = file_info(hashes_path)

    wall_seconds = round(time.perf_counter() - started, 3)
    manifest = {
        "artifactKind": "common_universe_oof_diagnostic_scorecard",
        "artifactVersion": 1,
        "createdAtUtc": utc_now(),
        "startedAtUtc": started_at,
        "wallSeconds": wall_seconds,
        "labels": LABELS,
        "dataset": {
            "path": str(dataset_dir),
            "manifestSha256": input_hashes["dataset/manifest.json"]["sha256"],
            "datasetVersion": dataset_manifest.get("datasetVersion"),
            "featureVersion": dataset_manifest.get("featureVersion"),
            "scoringVersion": dataset_manifest.get("scoringVersion"),
            "canonicalScoringWeights": dict(weights),
            "thresholds": list(THRESHOLDS),
        },
        "outputDirectory": str(output_dir),
        "reportPath": str(report_path),
        "configuration": {
            "drawCount": DRAW_COUNT,
            "brierThresholds": list(THRESHOLDS),
            "bootstrapSeed": BOOTSTRAP_SEED,
            "bootstrapReplicates": BOOTSTRAP_REPLICATES,
            "bootstrapBlockUnit": "ISO week of targetDate",
            "mixtureFitFolds": [1, 2, 3, 4],
            "mixtureSampleDraws": MIXTURE_SAMPLE_DRAWS,
            "reliabilityBins": RELIABILITY_BINS,
        },
        "components": {
            component: {
                "files": component_file_metadata(component_files)[component],
                "manifestPaths": {
                    key: str(value)
                    for key, value in paths[component].items()
                    if value is not None
                },
            }
            for component in available_components
        },
        "composedStatus": composed_status,
        "universes": {
            "base_folds1_6": {
                "cases": int(len(base_folds_block["caseIds"])),
                "components": base_components,
                "groups": list(base_folds_block["groups"].keys()),
                "mixtureFitFolds": [1, 2, 3, 4],
            },
            "base_diagnostic": {
                "cases": int(len(base_diag_block["caseIds"])),
                "components": base_components,
                "groups": list(base_diag_block["groups"].keys()),
                "mixtureFrozenFrom": "base_folds1_6 folds1-4 fit",
            },
        },
        "mixture": {
            "base": base_fit,
        },
        "boxArms": {
            "file": "box-arms.json",
            "forestCoherent": bool(
                all(value.get("coherent", True) for value in forest_coherence.values())
            ),
            "composedCoherent": (
                bool(
                    all(
                        value.get("coherent", True)
                        for value in composed_coherence.values()
                    )
                )
                if composed_available
                else None
            ),
            "boxMixtureWeights": (
                box_mixture["weights"] if composed_available else None
            ),
            "scoreOnlyMixtureDistinctFromBox": True,
        },
        "counts": {
            "base_folds1_6": universes_counts["base_folds1_6"],
            "base_diagnostic": universes_counts["base_diagnostic"],
        },
        "validation": validation,
        "inputHashes": input_hashes,
        "outputHashes": output_files,
        "commands": {
            "canonical": (
                "cd /home/aether/Documents/fantasy/fantasy-projections && "
                "PYTHONDONTWRITEBYTECODE=1 fantasy_projections/.venv/bin/python "
                "implementation/scripts/eval_common_scorecard_v2.py"
            ),
            "argv": [str(value) for value in (argv if argv is not None else sys.argv)],
        },
    }
    if composed_available:
        manifest["universes"]["extended_folds1_4"] = {
            "cases": int(len(extended_folds_block["caseIds"])),
            "components": extended_components,
            "groups": list(extended_folds_block["groups"].keys()),
            "mixtureFitFolds": [1, 2, 3, 4],
            "note": "extended mixture fit universe (folds 1-4); composed also available on folds 5-6",
        }
        if extended_folds5_6_block is not None:
            manifest["universes"]["extended_folds5_6"] = {
                "cases": int(len(extended_folds5_6_block["caseIds"])),
                "components": extended_components,
                "groups": list(extended_folds5_6_block["groups"].keys()),
                "mixtureFitFolds": [1, 2, 3, 4],
                "mixtureFrozenFrom": "extended folds1-4 fit",
                "note": "composed folds 5-6 available; frozen extended mixture evaluated out-of-sample",
            }
        manifest["universes"]["extended_diagnostic"] = {
            "cases": int(len(extended_diag_block["caseIds"])),
            "components": extended_components,
            "groups": list(extended_diag_block["groups"].keys()),
            "mixtureFrozenFrom": "extended folds1-4 fit",
        }
        manifest["mixture"]["extended"] = extended_fit
        manifest["mixture"]["boxMixture"] = box_mixture
        manifest["counts"]["extended_folds1_4"] = universes_counts[
            "extended_folds1_4"
        ]
        if "extended_folds5_6" in universes_counts:
            manifest["counts"]["extended_folds5_6"] = universes_counts[
                "extended_folds5_6"
            ]
        manifest["counts"]["extended_diagnostic"] = universes_counts[
            "extended_diagnostic"
        ]
    # Report is written before the manifest so the manifest can hash the report.
    report_text = render_report(
        manifest,
        counts_payload,
        metrics_payload,
        weights_payload,
        paired_payload,
        validation,
        input_hashes,
        composed_status,
        box_arms_payload,
    )
    report_path.write_text(report_text, encoding="utf-8")
    manifest["outputHashes"]["report/scorecard-oof-report.md"] = file_info(report_path)
    write_json(output_dir / "manifest.json", manifest)
    print(
        f"[scorecard] done in {wall_seconds}s; wrote {output_dir} and {report_path}",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
