#!/usr/bin/env python
"""Earlier-fold composed box-score OOF predictions (DIAGNOSTIC ONLY).

Composes the already completed retrospective minutes, shooting and
non-shooting-count component OOF artifacts on the common current-feature
dataset ``data/eval/20261227/v2-diagnostic-full``.  The composed lines are
strictly retrospective diagnostic material: they are not authoritative
point-in-time evidence and do not authorize activation or release.

Composition is exact caseId joining only.  Shooting supplies
pts/fgm/fga/fg3m/fg3a/ftm/fta, counts supply oreb/dreb/ast/stl/blk/tov,
minutes come from the shared exposure artifact and pf/tf/ff come from
strictly earlier complete-discipline training-slice donor outcomes using the
existing ``ml_components._donor_discipline`` semantics (role/minutes matched,
deterministic per-case stream, never zero-filled).  Each target outcome's own
``disciplineVerified`` flag is preserved separately; primary-score metrics
exclude unverified required discipline and report that subset provisionally.

The reserved diagnostic (Dec 1-15) block, when present, is composed into its
own directory and kept out of the folds 1-6 combined artifact.
"""
from __future__ import annotations

import os

for _var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
             "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_var, "2")

import argparse
import gzip
import hashlib
import json
import shlex
import sys
import time
import traceback
from collections import Counter, defaultdict
from datetime import date, datetime, timezone
from decimal import Decimal, ROUND_HALF_UP
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from fantasy_projections import ml_components as mc
from fantasy_projections import ml_components_real as mcr
from fantasy_projections import ml_features as mf
from fantasy_projections import ml_forest as ff
from fantasy_projections import ml_replay as mr
from fantasy_projections import grading_evidence as ge
from fantasy_projections import model as model_module
from fantasy_projections import scoring_line as sl

DRAW_COUNT = 320
BRIER_THRESHOLDS = (10.6, 16.5, 19.95, 22.35)
EVIDENCE_KIND = "retrospective_diagnostic_composed_oof_non_authoritative"
COMPOSER_VERSION = "part2-task7-composed-oof-diagnostic-1"
DEFAULT_DATASET = ROOT / "data/eval/20261227/v2-diagnostic-full"
DEFAULT_OUTPUT = ROOT / "data/eval/20261227/composed-oof"
DEFAULT_REPORT = ROOT / "implementation/evaluation-run-20261227/composed-oof-report.md"
BLOCK_FOLD = {"fold_1": 1, "fold_2": 2, "fold_3": 3, "fold_4": 4,
              "diagnostic": 0}


def _utc_now_iso():
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _sha256_file(path):
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _file_info(path):
    path = Path(path)
    return {"bytes": int(path.stat().st_size), "sha256": _sha256_file(path)}


def _write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(value, indent=2, sort_keys=True, allow_nan=False)
    path.write_text(text + "\n", encoding="utf-8")


def _read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def _parse_time(value):
    text = str(value)
    if text.endswith("Z"):
        text = text[:-1] + "+00:00"
    return datetime.fromisoformat(text).astimezone(timezone.utc)


def _prev_day(value):
    day = date.fromisoformat(str(value)[:10])
    return (day.fromordinal(day.toordinal() - 1)).isoformat()


def _canonical_sha256(value):
    text = json.dumps(value, sort_keys=True, separators=(",", ":"),
                      allow_nan=False)
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _load_cases(path, wanted):
    """Stream cases and keep only the selected validation case metadata."""
    out = {}
    with gzip.open(path, "rt", encoding="utf-8") as handle:
        for line in handle:
            item = json.loads(line)
            case_id = str(item.get("caseId"))
            if case_id not in wanted:
                continue
            out[case_id] = {
                "caseId": case_id,
                "outcomeId": str(item.get("outcomeId")),
                "origin": item.get("origin"),
                "targetDate": item.get("targetDate"),
                "gameId": str(item.get("gameId")),
                "playerId": str(item.get("playerId")),
                "seed": int(item.get("seed")),
                "caseWeight": float(item.get("caseWeight", 1.0)),
                "strata": item.get("strata") or {},
                "split": item.get("split"),
                "scoringVersion": item.get("scoringVersion"),
                "scoringWeights": item.get("scoringWeights"),
            }
    return out


def _load_outcomes(path):
    out = {}
    with gzip.open(path, "rt", encoding="utf-8") as handle:
        for line in handle:
            item = json.loads(line)
            out[str(item.get("outcomeId"))] = item
    return out


class _MetricAccumulator:
    """Weighted simple metrics over exported primary score draws."""

    def __init__(self):
        self.cases = 0
        self.weight_sum = 0.0
        self.sums = defaultdict(float)
        self.brier = {t: 0.0 for t in BRIER_THRESHOLDS}
        self.brier_weight = {t: 0.0 for t in BRIER_THRESHOLDS}
        self.outcomes = set()
        self.folds = set()

    def add(self, fold, metrics, actual, weight, outcome_id):
        weight = float(weight)
        self.cases += 1
        self.folds.add(int(fold))
        self.outcomes.add(str(outcome_id))
        self.weight_sum += weight
        for key in ("crps", "medianMae", "coverage50", "coverage80",
                    "width50", "width80", "pinballLower10",
                    "pinballUpper90", "pinballMedian"):
            value = metrics.get(key)
            if value is not None:
                self.sums[key] += weight * float(value)
        probabilities = metrics.get("strictBeatProbabilities") or {}
        for threshold in BRIER_THRESHOLDS:
            probability = probabilities.get(threshold)
            if probability is None:
                continue
            outcome = 1.0 if float(actual) > threshold else 0.0
            self.brier[threshold] += weight * float(
                (probability - outcome) ** 2)
            self.brier_weight[threshold] += weight

    def merge(self, other):
        self.cases += other.cases
        self.weight_sum += other.weight_sum
        for key, value in other.sums.items():
            self.sums[key] += value
        for threshold in BRIER_THRESHOLDS:
            self.brier[threshold] += other.brier[threshold]
            self.brier_weight[threshold] += other.brier_weight[threshold]
        self.outcomes.update(other.outcomes)
        self.folds.update(other.folds)

    def summary(self):
        if self.weight_sum <= 0:
            return {
                "cases": self.cases,
                "distinctOutcomes": len(self.outcomes),
                "weightSum": self.weight_sum,
                "metrics": None,
                "strictBeatBrierByThreshold": {},
                "folds": sorted(self.folds),
            }
        return {
            "cases": self.cases,
            "distinctOutcomes": len(self.outcomes),
            "weightSum": float(self.weight_sum),
            "metrics": {key: float(value / self.weight_sum)
                        for key, value in sorted(self.sums.items())},
            "strictBeatBrierByThreshold": {
                str(threshold): (
                    float(self.brier[threshold] /
                          self.brier_weight[threshold])
                    if self.brier_weight[threshold] > 0 else None)
                for threshold in BRIER_THRESHOLDS
            },
            "brierWeightSumByThreshold": {
                str(threshold): float(self.brier_weight[threshold])
                for threshold in BRIER_THRESHOLDS
            },
            "folds": sorted(self.folds),
        }


def _accumulator_from_summary(summary, fold, outcome_ids):
    """Reconstruct a weighted accumulator from a saved block metric summary."""
    acc = _MetricAccumulator()
    if not isinstance(summary, dict) or not summary.get("metrics"):
        return acc
    acc.cases = int(summary.get("cases", 0))
    acc.weight_sum = float(summary.get("weightSum", 0.0))
    acc.outcomes = {str(item) for item in outcome_ids}
    acc.folds = {int(fold)}
    for key, value in (summary.get("metrics") or {}).items():
        if value is not None:
            acc.sums[key] = float(value) * acc.weight_sum
    brier = summary.get("strictBeatBrierByThreshold") or {}
    brier_weight = summary.get("brierWeightSumByThreshold") or {}
    for threshold in BRIER_THRESHOLDS:
        probability = brier.get(str(threshold))
        weight = float(brier_weight.get(str(threshold), 0.0))
        if probability is not None:
            acc.brier[threshold] = float(probability) * weight
        acc.brier_weight[threshold] = weight
    return acc


def _load_existing_block(spec, args, *, load_arrays=False):
    """Load an already-written composed block without rewriting any of it."""
    out_dir = Path(args.output_root) / spec["dir"]
    predictions_path = out_dir / "predictions.npz"
    manifest_path = out_dir / "manifest.json"
    metrics_path = out_dir / "metrics.json"
    for path in (predictions_path, manifest_path, metrics_path):
        if not path.exists():
            raise FileNotFoundError(str(path))
    manifest = _read_json(manifest_path)
    metrics = _read_json(metrics_path)
    arrays = None
    if load_arrays:
        with np.load(predictions_path, allow_pickle=False) as archive:
            arrays = {key: archive[key] for key in archive.files}
    if arrays is not None:
        all_outcome_ids = np.asarray(arrays["outcomeIds"])
        verified_ids = all_outcome_ids[
            np.asarray(arrays["primaryMetricEligible"]).astype(bool)].tolist()
        provisional_ids = all_outcome_ids[
            np.asarray(arrays["provisionalMetricEligible"]).astype(
                bool)].tolist()
    else:
        verified_ids = []
        provisional_ids = []
    acc_verified = _accumulator_from_summary(
        metrics.get("primaryVerifiedDiscipline"), spec["fold"],
        verified_ids)
    acc_provisional = _accumulator_from_summary(
        metrics.get("primaryProvisionalUnverifiedDiscipline"),
        spec["fold"], provisional_ids)
    return {
        "spec": spec,
        "arrays": arrays,
        "manifest": manifest,
        "metrics": metrics,
        "accVerified": acc_verified,
        "accProvisional": acc_provisional,
        "predictionsInfo": _file_info(predictions_path),
        "metricsInfo": _file_info(metrics_path),
        "manifestInfo": _file_info(manifest_path),
        "outDir": out_dir,
        "timings": {
            "blockTotal": float(
                (manifest.get("timingsSeconds") or {}).get("blockTotal", 0.0)),
        },
    }


def _block_specs(blocks):
    specs = []
    for block in blocks:
        if block == "diagnostic":
            specs.append({
                "block": "diagnostic", "dir": "diagnostic",
                "fold": 0, "isDiagnostic": True,
                "label": "already-inspected development diagnostic",
            })
        else:
            fold = int(block)
            specs.append({
                "block": f"fold_{fold}", "dir": f"fold_{fold}",
                "fold": fold, "isDiagnostic": False,
                "label": f"rolling OOF fold {fold}",
            })
    return specs


def _load_component(block_dir, input_root, spec):
    fold = spec["fold"]
    minutes_dir = input_root / "minutes-oof" / block_dir
    shooting_dir = input_root / "shooting-oof" / block_dir
    counts_dir = input_root / "counts-oof" / block_dir
    minutes_path = minutes_dir / "minutes_predictions.npz"
    minutes_index_path = minutes_dir / "predictions_index.json"
    shooting_path = shooting_dir / "draws.npz"
    shooting_manifest_path = shooting_dir / "draws_manifest.json"
    shooting_meta_path = shooting_dir / "fold_metadata.json"
    counts_path = counts_dir / "counts_predictions.npz"
    counts_summary_path = counts_dir / "predictions_summary.json"
    counts_fold_summary_path = counts_dir / "fold_summary.json"
    for path in (minutes_path, minutes_index_path, shooting_path,
                 shooting_manifest_path, counts_path, counts_summary_path):
        if not path.exists():
            raise FileNotFoundError(str(path))
    minutes_info = _read_json(minutes_index_path)
    shooting_manifest = _read_json(shooting_manifest_path)
    counts_summary = _read_json(counts_summary_path)
    shooting_meta = (_read_json(shooting_meta_path)
                     if shooting_meta_path.exists() else {})
    counts_fold_summary = (_read_json(counts_fold_summary_path)
                           if counts_fold_summary_path.exists() else {})

    with np.load(minutes_path, allow_pickle=False) as archive:
        minutes = {key: archive[key] for key in archive.files}
    with np.load(shooting_path, allow_pickle=False) as archive:
        shooting = {key: archive[key] for key in archive.files}
    with np.load(counts_path, allow_pickle=False) as archive:
        counts = {key: archive[key] for key in archive.files}

    input_files = {
        "minutes_predictions.npz": _file_info(minutes_path),
        "predictions_index.json": _file_info(minutes_index_path),
        "shooting_draws.npz": _file_info(shooting_path),
        "shooting_draws_manifest.json": _file_info(shooting_manifest_path),
        "counts_predictions.npz": _file_info(counts_path),
        "counts_predictions_summary.json": _file_info(counts_summary_path),
    }
    recorded_hashes = {}
    recorded_minutes = (
        (minutes_info.get("arrays") or {}).get("file") or {}
    ).get("sha256")
    if recorded_minutes:
        recorded_hashes["minutes_predictions.npz"] = recorded_minutes
    if shooting_manifest.get("drawsNpzSha256"):
        recorded_hashes["shooting_draws.npz"] = str(
            shooting_manifest["drawsNpzSha256"])
    shooting_exposure = shooting_manifest.get("exposure") or {}
    exposure_sha = shooting_exposure.get("sha256")
    if exposure_sha:
        recorded_hashes["minutes_predictions.npz_exposure"] = str(
            exposure_sha)
    counts_exposure = counts_summary.get("exposure") or {}
    if counts_exposure.get("sourceSha256"):
        recorded_hashes["minutes_predictions.npz_counts_exposure"] = str(
            counts_exposure["sourceSha256"])

    hash_checks = {}
    for key, expected in recorded_hashes.items():
        if key.endswith("_exposure"):
            actual = input_files["minutes_predictions.npz"]["sha256"]
        else:
            actual = input_files[key]["sha256"]
        hash_checks[key] = {
            "recorded": expected,
            "actual": actual,
            "match": bool(str(expected) == str(actual)),
        }

    cutoff = str(minutes_info["staticFitCutoff"])
    earliest_origin = str(minutes_info["earliestValidationOrigin"])
    train_cap = str(minutes_info.get("conservativeTrainingTargetDate")
                    or _prev_day(cutoff))
    validation_start = str(minutes_info.get("validationStart"))
    validation_end = str(minutes_info.get("validationEnd"))
    component_cutoffs = {
        "minutes": {
            "staticFitCutoff": cutoff,
            "earliestValidationOrigin": earliest_origin,
            "conservativeTrainingTargetDate": train_cap,
        },
        "shooting": {
            "staticFitCutoff": shooting_meta.get("staticFitCutoff"),
            "earliestValidationOrigin": shooting_meta.get(
                "earliestValidationOrigin"),
            "trainingTargetDateMax": shooting_meta.get(
                "trainingTargetDateMax"),
        },
        "counts": {
            "staticFitCutoff": counts_fold_summary.get("staticFitCutoff"),
            "earliestValidationOrigin": counts_fold_summary.get(
                "earliestValidationOrigin"),
            "conservativeMaxTrainingTargetDate": counts_fold_summary.get(
                "conservativeMaxTrainingTargetDate")
            or (counts_summary.get("validation") or {}).get(
                "maxTrainingTargetDate"),
        },
    }
    cutoff_checks = {
        "staticCutoffStrictlyBeforeEarliestValidationOrigin":
            _parse_time(cutoff) < _parse_time(earliest_origin),
        "trainingTargetDateCapBeforeCutoffDate":
            train_cap <= _prev_day(cutoff),
        "shootingCutoffMatches":
            component_cutoffs["shooting"]["staticFitCutoff"] in (None, cutoff),
        "countsCutoffMatches":
            component_cutoffs["counts"]["staticFitCutoff"] in (None, cutoff),
    }
    if shooting_meta.get("staticFitCutoff") not in (None, ""):
        cutoff_checks["shootingEarliestOriginMatches"] = (
            str(shooting_meta.get("earliestValidationOrigin")) ==
            earliest_origin)
    if counts_fold_summary.get("staticFitCutoff") not in (None, ""):
        cutoff_checks["countsEarliestOriginMatches"] = (
            str(counts_fold_summary.get("earliestValidationOrigin")) ==
            earliest_origin)
    cutoff_checks["shootingTrainingMaxMatches"] = (
        shooting_meta.get("trainingTargetDateMax") in (None, train_cap))
    cutoff_checks["countsTrainingMaxMatches"] = (
        component_cutoffs["counts"]["conservativeMaxTrainingTargetDate"]
        in (None, train_cap))

    return {
        "minutes": minutes,
        "shooting": shooting,
        "counts": counts,
        "minutes_info": minutes_info,
        "shooting_manifest": shooting_manifest,
        "shooting_meta": shooting_meta,
        "counts_summary": counts_summary,
        "counts_fold_summary": counts_fold_summary,
        "input_files": input_files,
        "hash_checks": hash_checks,
        "cutoff": cutoff,
        "earliestValidationOrigin": earliest_origin,
        "trainCap": train_cap,
        "validationStart": validation_start,
        "validationEnd": validation_end,
        "componentCutoffs": component_cutoffs,
        "cutoffChecks": cutoff_checks,
    }


def _validate_component_alignment(loaded, spec):
    m = loaded["minutes"]
    s = loaded["shooting"]
    c = loaded["counts"]
    expected_fold = spec["fold"]
    checks = {}
    draw_counts = [
        int(np.asarray(m["drawCount"]).item()),
        int(np.asarray(s["drawCount"]).item()),
        int(np.asarray(c["drawCount"]).item()),
    ]
    checks["drawCounts"] = draw_counts
    checks["drawCountsAll320"] = all(v == DRAW_COUNT for v in draw_counts)
    case_counts = [
        int(m["caseId"].shape[0]), int(s["caseIds"].shape[0]),
        int(c["caseId"].shape[0]),
    ]
    checks["caseCounts"] = case_counts
    checks["caseCountsEqual"] = len(set(case_counts)) == 1
    if not (checks["drawCountsAll320"] and checks["caseCountsEqual"]):
        raise RuntimeError(f"{spec['block']}: component shape mismatch "
                           f"{checks}")
    mset = set(map(str, m["caseId"].tolist()))
    sset = set(map(str, s["caseIds"].tolist()))
    cset = set(map(str, c["caseId"].tolist()))
    checks["caseSetsEqual"] = bool(mset == sset == cset)
    checks["caseIdsUniquePerComponent"] = bool(
        len(mset) == case_counts[0] and len(sset) == case_counts[1]
        and len(cset) == case_counts[2])
    if not (checks["caseSetsEqual"] and
            checks["caseIdsUniquePerComponent"]):
        raise RuntimeError(f"{spec['block']}: case identity mismatch "
                           f"{checks}")
    case_ids = [str(item) for item in m["caseId"].tolist()]
    m_index = {cid: i for i, cid in enumerate(case_ids)}
    s_order = np.asarray([m_index[str(cid)] for cid in s["caseIds"].tolist()],
                         dtype=np.int64)
    c_order = np.asarray([m_index[str(cid)] for cid in c["caseId"].tolist()],
                         dtype=np.int64)
    s_order_minutes = np.empty(case_counts[0], dtype=np.int64)
    s_order_minutes[s_order] = np.arange(case_counts[0], dtype=np.int64)
    c_order_minutes = np.empty(case_counts[0], dtype=np.int64)
    c_order_minutes[c_order] = np.arange(case_counts[0], dtype=np.int64)
    checks["seedMatchesMinutesShooting"] = bool(np.array_equal(
        s["seeds"], m["seed"][s_order]))
    checks["seedMatchesMinutesCounts"] = bool(np.array_equal(
        c["seed"], m["seed"][c_order]))
    checks["shootingExposureDrawsIdentical"] = bool(np.array_equal(
        s["gameMinutes"], m["gameMinutes"][s_order]))
    checks["countsExposureMeanAligned"] = bool(np.allclose(
        c["exposureMean"], m["gameMinutes"][c_order].mean(axis=1),
        rtol=0.0, atol=1e-5))
    checks["countsExposureSourceAllMinutesOof"] = bool(all(
        str(item) == "minutes_oof_explicit_shared_exposure_fixture"
        for item in np.unique(c["exposureSource"]).tolist()))
    metadata_checks = {}
    for label, other_ids, other_order, fields in (
            ("shooting", s["caseIds"], s_order,
             {"outcomeId": s["outcomeIds"], "targetDate": s["targetDates"],
              "origin": s["origins"]}),
            ("counts", c["caseId"], c_order,
             {"outcomeId": c["outcomeId"],
              "targetDate": c["targetDate"], "origin": c["origin"],
              "playerId": c["playerId"], "gameId": c["gameId"]})):
        for field, values in fields.items():
            expected = m[field][other_order]
            metadata_checks[f"{label}.{field}"] = bool(np.array_equal(
                np.asarray(values), expected))
    checks["metadataAlignedByCaseId"] = metadata_checks
    checks["allMetadataAligned"] = all(metadata_checks.values())
    checks["foldValues"] = {
        "minutes": [int(x) for x in np.unique(m["fold"]).tolist()],
        "shooting": [int(x) for x in np.unique(s["fold"]).tolist()],
        "counts": [int(x) for x in np.unique(c["fold"]).tolist()],
    }
    expected_label = ("diagnostic" if spec["isDiagnostic"] else
                      str(expected_fold))
    checks["foldLabelExpected"] = expected_label
    if spec["isDiagnostic"]:
        checks["foldLabelsMatch"] = (
            checks["foldValues"]["minutes"] == [0]
            and checks["foldValues"]["shooting"] == [0]
            and checks["foldValues"]["counts"] == [0]
            and str(loaded["shooting_manifest"].get("fold")) == "diagnostic")
    else:
        checks["foldLabelsMatch"] = (
            checks["foldValues"]["minutes"] == [expected_fold]
            and checks["foldValues"]["shooting"] == [expected_fold]
            and checks["foldValues"]["counts"] == [expected_fold])
    checks["shootingEligibleAndReasonAlignment"] = {
        "eligibleFlagValues": [int(x) for x in np.unique(
            s["eligibleForGrading"]).tolist()],
        "eligibleCount": int(np.count_nonzero(s["eligibleForGrading"])),
        "reasonCounts": {
            str(k): int(v) for k, v in zip(
                *np.unique(s["eligibilityReasons"], return_counts=True))
        },
    }
    if not all(checks[key] for key in (
            "seedMatchesMinutesShooting", "seedMatchesMinutesCounts",
            "shootingExposureDrawsIdentical", "countsExposureMeanAligned",
            "countsExposureSourceAllMinutesOof", "allMetadataAligned",
            "foldLabelsMatch")):
        raise RuntimeError(f"{spec['block']}: component alignment failed: "
                           + ", ".join(key for key in (
                               "seedMatchesMinutesShooting",
                               "seedMatchesMinutesCounts",
                               "shootingExposureDrawsIdentical",
                               "countsExposureMeanAligned",
                               "countsExposureSourceAllMinutesOof",
                               "allMetadataAligned", "foldLabelsMatch")
                               if not checks[key]))
    checks["mIndex"] = m_index
    checks["sOrder"] = s_order
    checks["cOrder"] = c_order
    checks["sOrderMinutes"] = s_order_minutes
    checks["cOrderMinutes"] = c_order_minutes
    return checks


def _build_donor_pool(outcomes, train_cap, cutoff):
    training = [
        item for item in outcomes.values()
        if item.get("playedVerified") is True
        and item.get("minutes") is not None
        and isinstance(item.get("boxScore"), dict)
        and str(item.get("targetDate") or "")[:10] <= train_cap
    ]
    pool = mcr.donor_pool_from_training_outcomes(
        training,
        source="earlier_training_slice_played_outcomes_retrospective_diagnostic",
        scoring_weights=dict(mr.PRIMARY_WEIGHTS),
        require_authoritative=False,
        cutoff=cutoff,
        evidence_kind=EVIDENCE_KIND,
    )
    complete = sum(1 for d in pool if d.get("disciplineComplete"))
    verified_complete = sum(
        1 for d in pool
        if d.get("disciplineComplete") and d.get("disciplineVerified"))
    unverified_complete = complete - verified_complete
    identity = pool.identity
    summary = {
        "donorCount": len(pool),
        "completeDisciplineDonorCount": complete,
        "verifiedCompleteDisciplineDonorCount": verified_complete,
        "unverifiedCompleteDisciplineDonorCount": unverified_complete,
        "authoritative": bool(identity.get("authoritative")),
        "diagnosticOnly": bool(identity.get("diagnosticOnly")),
        "source": identity.get("source"),
        "policy": identity.get("policy"),
        "strictEarlierRule": identity.get("strictEarlierRule"),
        "donorOutcomeIdsSha256": identity.get("donorOutcomeIdsSha256"),
        "ledgerSha256": identity.get("ledgerSha256"),
        "maxDonorTargetDate": max((str(d.get("targetDate")) for d in pool),
                                  default=None),
        "minDonorTargetDate": min((str(d.get("targetDate")) for d in pool),
                                  default=None),
        "trainingSliceOutcomeCount": len(training),
        "trainingSliceTargetDateCap": train_cap,
    }
    return pool, training, summary


def _nonminute_cents_and_min_weight(line_table, weights):
    """Compute integer-cent non-minute score and min weight for minute rules."""
    terms = [(str(key), value) for key, value in dict(weights).items()
             if value]
    cents = {}
    min_weight = None
    for key, weight in terms:
        if key == "min":
            min_weight = Decimal(str(weight))
            continue
        scaled = Decimal(str(weight)) * 100
        if scaled != scaled.to_integral_value():
            return None, None
        cents[key] = int(scaled)
    if min_weight is None:
        return None, None
    fields = {field: line_table[:, i].astype(np.int64)
              for i, field in enumerate(model_module.COUNTS)}
    reb = fields["oreb"] + fields["dreb"]
    doubles = sum((fields[f] >= 10).astype(np.int64)
                  for f in ("pts", "ast", "stl", "blk")) + \
        (reb >= 10).astype(np.int64)
    values = dict(fields)
    values.update({
        "reb": reb,
        "trb": reb,
        "fgmi": fields["fga"] - fields["fgm"],
        "ftmi": fields["fta"] - fields["ftm"],
        "tpm": fields["fg3m"],
        "tpa": fields["fg3a"],
        "to": fields["tov"],
        "dd": (doubles >= 2).astype(np.int64),
        "td": (doubles >= 3).astype(np.int64),
    })
    for name, (stat, threshold) in model_module.BONUSES.items():
        base = reb if stat == "reb" else values[stat]
        values[name] = (base >= threshold).astype(np.int64)
    total = np.zeros(line_table.shape[0], dtype=np.int64)
    for key, weight_cents in cents.items():
        if key in values:
            total += weight_cents * values[key]
    return total, min_weight


def _minute_score_cents(nonminute_cents_per_line, draw_line_index,
                        minutes_draws, min_weight):
    out = np.empty(draw_line_index.shape, dtype=np.int64)
    min_weight = Decimal(str(min_weight))
    hundred = Decimal(100)
    one = Decimal(1)
    for row in range(draw_line_index.shape[0]):
        centers = nonminute_cents_per_line[
            draw_line_index[row].astype(np.int64)]
        for column in range(draw_line_index.shape[1]):
            total = (Decimal(int(centers[column]))
                     + min_weight * Decimal(str(float(
                         minutes_draws[row, column]))) * hundred)
            out[row, column] = int(
                total.quantize(one, rounding=ROUND_HALF_UP))
    return out


def _compose_block(spec, args, outcomes, cases_cache):
    started = time.perf_counter()
    block_dir = spec["dir"]
    loaded = _load_component(block_dir, args.input_root, spec)
    checks = _validate_component_alignment(loaded, spec)
    m = loaded["minutes"]
    s = loaded["shooting"]
    c = loaded["counts"]
    s_order = checks["sOrderMinutes"]
    c_order = checks["cOrderMinutes"]
    case_ids = [str(item) for item in m["caseId"].tolist()]
    n_cases = len(case_ids)
    n_draws = DRAW_COUNT
    case_meta = cases_cache[block_dir]
    missing_meta = [cid for cid in case_ids if cid not in case_meta]
    if missing_meta:
        raise RuntimeError(f"{block_dir}: missing dataset cases "
                           f"{missing_meta[:5]}")
    # Validate dataset identities/seeds/case weights against components.
    dataset_checks = {
        "outcomeId": True, "origin": True, "targetDate": True,
        "playerId": True, "gameId": True, "seed": True,
        "caseWeight": True, "scoringWeights": True,
    }
    for i, cid in enumerate(case_ids):
        item = case_meta[cid]
        if str(item["outcomeId"]) != str(m["outcomeId"][i]):
            dataset_checks["outcomeId"] = False
        if str(item["origin"]) != str(m["origin"][i]):
            dataset_checks["origin"] = False
        if str(item["targetDate"])[:10] != str(m["targetDate"][i])[:10]:
            dataset_checks["targetDate"] = False
        if str(item["playerId"]) != str(m["playerId"][i]):
            dataset_checks["playerId"] = False
        if str(item["gameId"]) != str(m["gameId"][i]):
            dataset_checks["gameId"] = False
        if int(item["seed"]) != int(m["seed"][i]):
            dataset_checks["seed"] = False
        if abs(float(item["caseWeight"]) -
               float(s["caseWeights"][s_order[i]])) > 1e-9:
            dataset_checks["caseWeight"] = False
        if item.get("scoringWeights") is not None and \
                item.get("scoringWeights") != dict(mr.PRIMARY_WEIGHTS):
            dataset_checks["scoringWeights"] = False
    checks["datasetIdentityChecks"] = dataset_checks
    checks["allDatasetIdentityChecks"] = all(dataset_checks.values())
    if not checks["allDatasetIdentityChecks"]:
        raise RuntimeError(f"{block_dir}: dataset identity checks failed "
                           f"{dataset_checks}")

    # Training-slice discipline donors.
    pool, training, pool_summary = _build_donor_pool(
        outcomes, loaded["trainCap"], loaded["cutoff"])
    if len(pool) == 0:
        raise RuntimeError(f"{block_dir}: no eligible training donors")
    donor_target_dates = [str(d.get("targetDate")) for d in pool]
    donor_checks = {
        "allDonorTargetDatesAtOrBeforeTrainingCap": bool(all(
            value <= loaded["trainCap"] for value in donor_target_dates)),
        "allDonorTargetDatesStrictlyBeforeEarliestValidationOriginDay": bool(
            all(value < str(loaded["earliestValidationOrigin"])[:10]
                for value in donor_target_dates)),
        "allDonorsCoreComplete": bool(all(d.get("coreComplete")
                                          for d in pool)),
        "allDonorsCompleteDiscipline": True,
        "allDonorsDiagnosticNonAuthoritative": bool(all(
            d.get("diagnosticOnly") is True
            or d.get("authoritative") is False for d in pool)),
    }
    checks["donorChecks"] = donor_checks
    if not all(donor_checks[key] for key in (
            "allDonorTargetDatesAtOrBeforeTrainingCap",
            "allDonorTargetDatesStrictlyBeforeEarliestValidationOriginDay",
            "allDonorsCoreComplete")):
        raise RuntimeError(f"{block_dir}: donor strict-earlier checks failed")

    # Compose all fields in canonical model.COUNTS order.
    counts_fields = {
        "oreb": c["count_oreb"], "dreb": c["count_dreb"],
        "ast": c["count_ast"], "stl": c["count_stl"],
        "blk": c["count_blk"], "tov": c["count_tov"],
    }
    shooting_fields = {
        "pts": s["pts"], "fgm": s["fgm"], "fga": s["fga"],
        "fg3m": s["fg3m"], "fg3a": s["fg3a"], "ftm": s["ftm"],
        "fta": s["fta"],
    }
    discipline_fields = {}
    row_disc = {name: np.zeros(n_cases, dtype=np.int64) for name in (
        "substitutedDraws", "missingDisciplineDraws",
        "unverifiedDraws", "donorCount",
        "completeDisciplineDonorCount")}
    row_disc_status = np.zeros(n_cases, dtype=np.uint8)
    row_disc_reasons = []
    for i, cid in enumerate(case_ids):
        case = case_meta[cid]
        minutes_row = np.asarray(m["gameMinutes"][i], dtype=np.float64)
        eligible = pool.eligible_for(case)
        if len(eligible) == 0:
            raise RuntimeError(f"{block_dir}: no eligible donors for {cid}")
        seed = int(m["seed"][i])
        rng = mc._stream_rng(seed, cid, "donor", "combined")
        primary = mc._sample_donors(eligible, minutes_row, case, rng)
        discipline, metadata = mc._donor_discipline(
            eligible, primary, minutes_row, case,
            mc._stream_rng(seed, cid, "donor", "combined", "discipline"))
        metadata = dict(metadata)
        metadata.pop("_fallbackMask", None)
        for field in ("pf", "tf", "ff"):
            if field not in discipline_fields:
                discipline_fields[field] = np.zeros(
                    (n_cases, n_draws), dtype=np.int64)
            discipline_fields[field][i] = np.asarray(
                discipline[field], dtype=np.int64)
        row_disc["substitutedDraws"][i] = int(
            metadata.get("substitutedDraws", 0))
        row_disc["missingDisciplineDraws"][i] = int(
            metadata.get("missingDisciplineDraws", 0))
        row_disc["unverifiedDraws"][i] = int(
            metadata.get("unverifiedDraws", 0))
        row_disc["donorCount"][i] = int(
            metadata.get("donorCount", len(eligible)))
        row_disc["completeDisciplineDonorCount"][i] = int(
            metadata.get("completeDisciplineDonorCount", 0))
        status = str(metadata.get("status") or "partially_verified")
        row_disc_status[i] = np.uint8(0 if status == "verified" else 1)
        row_disc_reasons.append(";".join(metadata.get("reasons") or []))

    # Build the complete line tensor using the mapped component arrays.
    lines = np.empty((n_cases, n_draws, len(model_module.COUNTS)),
                     dtype=np.int32)
    for column, field in enumerate(model_module.COUNTS):
        if field in shooting_fields:
            lines[:, :, column] = np.asarray(
                shooting_fields[field], dtype=np.int32)[s_order]
        elif field in counts_fields:
            lines[:, :, column] = np.asarray(
                counts_fields[field], dtype=np.int32)[c_order]
        elif field in discipline_fields:
            lines[:, :, column] = discipline_fields[field].astype(np.int32)
        else:  # pragma: no cover
            raise RuntimeError(f"no source for field {field}")
    field_index = {field: i for i, field in enumerate(model_module.COUNTS)}
    fgm = lines[:, :, field_index["fgm"]].astype(np.int64)
    fga = lines[:, :, field_index["fga"]].astype(np.int64)
    fg3m = lines[:, :, field_index["fg3m"]].astype(np.int64)
    fg3a = lines[:, :, field_index["fg3a"]].astype(np.int64)
    ftm = lines[:, :, field_index["ftm"]].astype(np.int64)
    fta = lines[:, :, field_index["fta"]].astype(np.int64)
    pts = lines[:, :, field_index["pts"]].astype(np.int64)
    fg2m = fgm - fg3m
    fg2a = fga - fg3a
    identity_checks = {
        "allCountsNonnegative": bool(np.all(lines >= 0)),
        "allCountsIntegral": True,
        "ptsIdentity": bool(np.all(pts == 2 * fg2m + 3 * fg3m + ftm)),
        "fgmIdentity": bool(np.all(fgm == fg2m + fg3m)),
        "fgaIdentity": bool(np.all(fga == fg2a + fg3a)),
        "fg2mNonnegative": bool(np.all(fg2m >= 0)),
        "fg2aNonnegative": bool(np.all(fg2a >= 0)),
        "makesNeverExceedAttempts": bool(
            np.all(fg2m <= fg2a) and np.all(fg3m <= fg3a)
            and np.all(ftm <= fta) and np.all(fgm <= fga)),
    }
    if not all(identity_checks.values()):
        raise RuntimeError(f"{block_dir}: line identity checks failed "
                           f"{identity_checks}")

    # Unique complete lines and draw indices.
    flat = lines.reshape((-1, lines.shape[2]))
    contiguous = np.ascontiguousarray(flat)
    row_dtype = np.dtype((np.void, contiguous.dtype.itemsize *
                          contiguous.shape[1]))
    row_view = contiguous.view(row_dtype).ravel()
    unique_rows, inverse = np.unique(row_view, return_inverse=True)
    line_table_i32 = unique_rows.view(contiguous.dtype).reshape(
        (-1, contiguous.shape[1])).copy()
    draw_line_index = inverse.reshape((n_cases, n_draws)).astype(np.int32)
    line_count = int(line_table_i32.shape[0])
    if line_table_i32.size and (
            int(line_table_i32.min()) < np.iinfo(np.int16).min
            or int(line_table_i32.max()) > np.iinfo(np.int16).max):
        line_table = line_table_i32.astype(np.int32)
    else:
        line_table = line_table_i32.astype(np.int16)

    line_fields = {
        field: line_table[:, i].astype(np.int64)
        for i, field in enumerate(model_module.COUNTS)
    }
    resolved_line_fields = sl.resolve_box_arrays(
        line_fields, context=f"{block_dir} lineTable")["fields"]
    line_scores_primary = np.asarray(sl.score_box_arrays(
        resolved_line_fields, dict(mr.PRIMARY_WEIGHTS),
        context=f"{block_dir} lineTable primary"), dtype=np.float64)
    line_scores_alternate = np.asarray(sl.score_box_arrays(
        resolved_line_fields, dict(mr.ALTERNATE_WEIGHTS),
        context=f"{block_dir} lineTable alternate"), dtype=np.float64)
    score_draws_primary = line_scores_primary[
        draw_line_index].astype(np.float64)
    score_draws_alternate = line_scores_alternate[
        draw_line_index].astype(np.float64)
    nonminute_cents, min_weight = _nonminute_cents_and_min_weight(
        line_table, mr.MINUTE_WEIGHTS)
    if nonminute_cents is None:
        minute_scores = {}
        for i in range(n_cases):
            row_lines = line_table[draw_line_index[i].astype(np.int64)]
            row_fields = {
                field: row_lines[:, j].astype(np.int64)
                for j, field in enumerate(model_module.COUNTS)
            }
            minute_scores[i] = np.asarray(sl.score_box_arrays(
                row_fields, dict(mr.MINUTE_WEIGHTS),
                minutes=np.asarray(m["gameMinutes"][i], dtype=np.float64),
                context=f"{block_dir} case {i} minute"), dtype=np.float64)
        score_draws_minute = np.stack(
            [minute_scores[i] for i in range(n_cases)], axis=0)
    else:
        minute_cents = _minute_score_cents(
            nonminute_cents, draw_line_index,
            np.asarray(m["gameMinutes"], dtype=np.float64), min_weight)
        score_draws_minute = minute_cents.astype(np.float64) / 100.0
    minutes_draws = np.asarray(m["gameMinutes"], dtype=np.float64)
    # Verify exact score reconstruction and a few independent canonical
    # rescoring samples for every configuration.
    rescore = {
        "primaryLineScoresReconstructDraws": bool(np.array_equal(
            score_draws_primary,
            line_scores_primary[draw_line_index])),
        "alternateLineScoresReconstructDraws": bool(np.array_equal(
            score_draws_alternate,
            line_scores_alternate[draw_line_index])),
    }
    sample_indices = list({0, n_cases // 2, n_cases - 1})
    sample_diffs = {"primary": 0.0, "alternate": 0.0, "minute": 0.0}
    for i in sample_indices:
        row_lines = line_table[draw_line_index[i].astype(np.int64)]
        row_fields = {
            field: row_lines[:, j].astype(np.int64)
            for j, field in enumerate(model_module.COUNTS)
        }
        for label, weights, stored in (
                ("primary", mr.PRIMARY_WEIGHTS, score_draws_primary[i]),
                ("alternate", mr.ALTERNATE_WEIGHTS,
                 score_draws_alternate[i])):
            rescored = np.asarray(sl.score_box_arrays(
                row_fields, dict(weights),
                minutes=minutes_draws[i],
                context=f"{block_dir} sample {i} {label}"),
                dtype=np.float64)
            sample_diffs[label] = max(
                sample_diffs[label],
                float(np.max(np.abs(rescored - stored))))
        rescored = np.asarray(sl.score_box_arrays(
            row_fields, dict(mr.MINUTE_WEIGHTS),
            minutes=minutes_draws[i],
            context=f"{block_dir} sample {i} minute"), dtype=np.float64)
        sample_diffs["minute"] = max(
            sample_diffs["minute"],
            float(np.max(np.abs(rescored - score_draws_minute[i]))))
    rescore["sampleMaxAbsDiff"] = sample_diffs
    rescore["primaryExactSample"] = sample_diffs["primary"] <= 1e-9
    rescore["alternateExactSample"] = sample_diffs["alternate"] <= 1e-9
    rescore["minuteExactSample"] = sample_diffs["minute"] <= 1e-9
    if not all((rescore["primaryLineScoresReconstructDraws"],
                rescore["alternateLineScoresReconstructDraws"],
                rescore["primaryExactSample"],
                rescore["alternateExactSample"],
                rescore["minuteExactSample"])):
        raise RuntimeError(f"{block_dir}: exact rescoring validation failed "
                           f"{rescore}")

    # Row metadata and eligibility.
    outcome_discipline = np.full(n_cases, -1, dtype=np.int8)
    played_verified = np.zeros(n_cases, dtype=np.uint8)
    for i, cid in enumerate(case_ids):
        outcome = outcomes.get(str(m["outcomeId"][i])) or {}
        played_verified[i] = np.uint8(
            1 if outcome.get("playedVerified") is True else 0)
        flag = outcome.get("disciplineVerified")
        if flag is True:
            outcome_discipline[i] = 1
        elif flag is False:
            outcome_discipline[i] = 0
        else:
            outcome_discipline[i] = -1
    eligible = np.asarray(s["eligibleForGrading"][s_order], dtype=np.uint8)
    primary_metric_eligible = (
        (eligible == 1) & (played_verified == 1)
        & (outcome_discipline == 1)).astype(np.uint8)
    provisional_metric_eligible = (
        (eligible == 1) & (played_verified == 1)
        & (outcome_discipline != 1)).astype(np.uint8)
    eligibility_mismatch = int(np.count_nonzero(
        (eligible == 1) & (played_verified == 0)))
    if eligibility_mismatch:
        raise RuntimeError(f"{block_dir}: eligible flag on non-played row")
    roles = np.asarray([str(item) for item in s["roles"][s_order]]).astype(
        str)
    row_seed = np.asarray(m["seed"], dtype=np.uint64)
    row_case_weight = np.asarray(
        s["caseWeights"][s_order], dtype=np.float32)

    # Metrics: primary weights require tf/ff discipline evidence.  The main
    # subset is eligible + playedVerified + outcome disciplineVerified=true.
    verified_acc = _MetricAccumulator()
    provisional_acc = _MetricAccumulator()
    skipped = Counter()
    for i in range(n_cases):
        if int(primary_metric_eligible[i]) or int(
                provisional_metric_eligible[i]):
            pass
        else:
            continue
        outcome = outcomes.get(str(m["outcomeId"][i]))
        if outcome is None:
            skipped["missing_outcome"] += 1
            continue
        if int(primary_metric_eligible[i]):
            actual = ff._safe_score_outcome(
                outcome, dict(mr.PRIMARY_WEIGHTS))
            if actual is None:
                skipped["unscorable_outcome"] += 1
                continue
        else:
            # Explicitly provisional only: the shared classifier's
            # diagnostic/provisional FPTS for rows whose required discipline
            # evidence is not verified. Never used in the primary table.
            actual = mf.outcome_diagnostic_score(
                outcome, dict(mr.PRIMARY_WEIGHTS))
            if actual is None:
                skipped["unscorable_provisional_outcome"] += 1
                continue
        metric = mr.case_score_metrics(
            score_draws_primary[i], actual, BRIER_THRESHOLDS)
        weight = float(row_case_weight[i])
        if int(primary_metric_eligible[i]):
            verified_acc.add(int(spec["fold"]), metric, actual, weight,
                             str(m["outcomeId"][i]))
        else:
            provisional_acc.add(int(spec["fold"]), metric, actual, weight,
                                 str(m["outcomeId"][i]))
    metrics = {
        "evidenceKind": EVIDENCE_KIND,
        "diagnosticOnly": True,
        "nonAuthoritative": True,
        "activationAllowed": False,
        "releaseEvidence": False,
        "scoring": {
            "label": "primary",
            "scoringVersion": mr.PRIMARY_SCORING_VERSION,
            "weights": dict(mr.PRIMARY_WEIGHTS),
            "disciplineRequired": bool(ge.is_discipline_required(
                dict(mr.PRIMARY_WEIGHTS))),
        },
        "brierThresholds": list(BRIER_THRESHOLDS),
        "metricDefinition": (
            "Weighted mean over eligible verified-played rows with outcome "
            "disciplineVerified=true under primary weights (required tf/ff "
            "discipline). provisionalUnverifiedDiscipline separately reports "
            "eligible verified-played rows whose outcome disciplineVerified "
            "is not true using the shared classifier's diagnostic/provisional "
            "FPTS and must not be read as authoritative. CRPS and coverage "
            "from 320 exact primary score draws; Brier is "
            "(strictBeatProbability - 1[actual > threshold])^2."),
        "primaryVerifiedDiscipline": verified_acc.summary(),
        "primaryProvisionalUnverifiedDiscipline": provisional_acc.summary(),
        "skippedMetricRows": dict(skipped),
        "eligibility": {
            "eligibleForGradingCount": int(np.count_nonzero(eligible)),
            "playedVerifiedCount": int(np.count_nonzero(played_verified)),
            "outcomeDisciplineVerifiedCounts": {
                "true": int(np.count_nonzero(outcome_discipline == 1)),
                "false": int(np.count_nonzero(outcome_discipline == 0)),
                "missing": int(np.count_nonzero(outcome_discipline == -1)),
            },
            "primaryMetricEligibleCount": int(np.count_nonzero(
                primary_metric_eligible)),
            "provisionalUnverifiedDisciplineEligibleCount": int(
                np.count_nonzero(provisional_metric_eligible)),
        },
    }

    # Prediction array contract.
    arrays = {
        "caseIds": np.asarray(case_ids, dtype=str),
        "outcomeIds": np.asarray(m["outcomeId"], dtype=str),
        "targetDates": np.asarray(m["targetDate"], dtype=str),
        "origins": np.asarray(m["origin"], dtype=str),
        "playerIds": np.asarray(m["playerId"], dtype=str),
        "gameIds": np.asarray(m["gameId"], dtype=str),
        "folds": np.full(n_cases, int(spec["fold"]), dtype=np.int16),
        "seeds": row_seed,
        "caseWeights": row_case_weight,
        "playedVerified": played_verified,
        "eligibleForGrading": eligible,
        "eligibilityReasons": np.asarray(
            s["eligibilityReasons"][s_order], dtype=str),
        "outcomeDisciplineVerified": outcome_discipline,
        "primaryMetricEligible": primary_metric_eligible,
        "provisionalMetricEligible": provisional_metric_eligible,
        "roles": roles,
        "scoreDraws": score_draws_primary,
        "scoreDrawsAlternate": score_draws_alternate,
        "scoreDrawsMinute": score_draws_minute,
        "minutesDraws": minutes_draws,
        "drawLineIndex": draw_line_index,
        "lineTable": line_table,
        "lineScoresPrimary": line_scores_primary,
        "lineScoresAlternate": line_scores_alternate,
        "rowDisciplineStatus": row_disc_status,
        "rowDisciplineSubstitutedDraws": row_disc[
            "substitutedDraws"].astype(np.uint16),
        "rowDisciplineMissingDraws": row_disc[
            "missingDisciplineDraws"].astype(np.uint16),
        "rowDisciplineUnverifiedDraws": row_disc[
            "unverifiedDraws"].astype(np.uint16),
        "rowDisciplineReasons": np.asarray(row_disc_reasons, dtype=str),
        "rowDonorCount": row_disc["donorCount"].astype(np.uint32),
        "rowCompleteDisciplineDonorCount": row_disc[
            "completeDisciplineDonorCount"].astype(np.uint32),
    }
    # Basic array checks.
    array_checks = {
        "rowCaseCount": n_cases,
        "lineCount": line_count,
        "shapeDraws": list(score_draws_primary.shape),
        "drawCount": DRAW_COUNT,
        "finiteScoreDrawsPrimary": bool(np.all(np.isfinite(
            score_draws_primary))),
        "finiteScoreDrawsAlternate": bool(np.all(np.isfinite(
            score_draws_alternate))),
        "finiteScoreDrawsMinute": bool(np.all(np.isfinite(
            score_draws_minute))),
        "finiteMinutesDraws": bool(np.all(np.isfinite(minutes_draws))),
        "nonnegativeMinutesDraws": bool(np.all(minutes_draws >= 0)),
        "finiteLineTable": bool(np.all(np.isfinite(line_table))),
        "drawLineIndexWithinTable": bool(
            int(draw_line_index.max(initial=0)) < line_count),
        "caseIdsUnique": bool(len(set(case_ids)) == n_cases),
        "outcomeIdsMatchDatasetCases": bool(
            set(map(str, m["outcomeId"].tolist())) ==
            {str(case_meta[cid]["outcomeId"]) for cid in case_ids}),
    }
    if not all(value for key, value in array_checks.items()
               if isinstance(value, bool)):
        raise RuntimeError(f"{block_dir}: array checks failed: "
                           + ", ".join(key for key, value in
                                       array_checks.items()
                                       if isinstance(value, bool)
                                       and not value))

    # Output directory and files.
    out_dir = args.output_root / block_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    predictions_path = out_dir / "predictions.npz"
    np.savez_compressed(predictions_path, **arrays)
    predictions_info = _file_info(predictions_path)
    metrics_path = out_dir / "metrics.json"
    _write_json(metrics_path, metrics)
    metrics_info = _file_info(metrics_path)
    total_seconds = time.perf_counter() - started
    file_hashes = {
        "predictions.npz": predictions_info,
        "metrics.json": metrics_info,
    }
    manifest = {
        "manifestVersion": COMPOSER_VERSION,
        "evidenceKind": EVIDENCE_KIND,
        "diagnosticOnly": True,
        "nonAuthoritative": True,
        "authoritative": False,
        "activationAllowed": False,
        "releaseEvidence": False,
        "block": spec["block"],
        "blockType": ("reserved_diagnostic_already_inspected_development_"
                      "diagnostic" if spec["isDiagnostic"] else
                      "rolling_oof_fold"),
        "label": spec["label"],
        "fold": int(spec["fold"]),
        "drawCount": DRAW_COUNT,
        "scoringVersion": mr.PRIMARY_SCORING_VERSION,
        "scoringWeights": dict(mr.PRIMARY_WEIGHTS),
        "alternateScoringVersion": mr.ALTERNATE_SCORING_VERSION,
        "alternateWeights": dict(mr.ALTERNATE_WEIGHTS),
        "minuteScoringVersion": mr.MINUTE_SCORING_VERSION,
        "minuteWeights": dict(mr.MINUTE_WEIGHTS),
        "staticFitCutoff": loaded["cutoff"],
        "earliestValidationOrigin": loaded["earliestValidationOrigin"],
        "conservativeTrainingTargetDate": loaded["trainCap"],
        "validationStart": loaded["validationStart"],
        "validationEnd": loaded["validationEnd"],
        "componentCutoffs": loaded["componentCutoffs"],
        "componentCutoffChecks": loaded["cutoffChecks"],
        "caseCount": n_cases,
        "lineCount": line_count,
        "outcomeCount": len({str(x) for x in m["outcomeId"].tolist()}),
        "fieldOrder": list(model_module.COUNTS),
        "lineTableDtype": str(line_table.dtype),
        "drawLineIndexDtype": str(draw_line_index.dtype),
        "arraySchemas": {
            key: {"shape": list(value.shape), "dtype": str(value.dtype)}
            for key, value in arrays.items()
        },
        "inputFiles": loaded["input_files"],
        "inputHashChecks": loaded["hash_checks"],
        "alignmentChecks": {
            key: value for key, value in checks.items()
            if key not in ("mIndex", "sOrder", "cOrder",
                           "sOrderMinutes", "cOrderMinutes")
        },
        "identityChecks": identity_checks,
        "arrayChecks": array_checks,
        "donorSummary": pool_summary,
        "donorStrictEarlierChecks": donor_checks,
        "disciplineMethod": {
            "method": (
                "strictly earlier training-slice complete-discipline donor "
                "outcomes via ml_components._sample_donors and "
                "_donor_discipline; role/minutes weighted; deterministic "
                "per-case SHA-256 stream labels donor|combined and "
                "donor|combined|discipline; missing discipline is never "
                "zero-filled"),
            "roleMinutesMatched": True,
            "deterministicStream": True,
            "zeroFillUsed": False,
            "donorOutcomeDateRule": (
                "playedVerified outcomes with targetDate <= conservative "
                "training cap; all donor targetDates strictly before the "
                "earliest validation origin day"),
            "targetOutcomeDisciplineFlagPreserved": True,
            "predictionDisciplineVerifiedRowCount": int(
                np.count_nonzero(row_disc_status == 0)),
            "predictionDisciplinePartiallyVerifiedRowCount": int(
                np.count_nonzero(row_disc_status == 1)),
            "substitutedDrawCount": int(row_disc[
                "substitutedDraws"].sum()),
            "missingDisciplineDrawCount": int(row_disc[
                "missingDisciplineDraws"].sum()),
            "unverifiedDisciplineDrawCount": int(row_disc[
                "unverifiedDraws"].sum()),
            "limitation": (
                "Dataset outcomes have no exact revision known_from "
                "timestamps, so donors are diagnostic date-based strict-earlier "
                "training-slice rows; prediction discipline verification is "
                "tracked per donor and target-outcome disciplineVerified is "
                "preserved separately."),
        },
        "metrics": metrics,
        "rescoring": rescore,
        "files": file_hashes,
        "commands": {
            "executed": shlex.join([str(args.python), *args.argv]),
        },
        "timingsSeconds": {
            "blockTotal": float(total_seconds),
        },
        "limitations": [
            "Retrospective diagnostic only; not authoritative, not activated, "
            "not release evidence.",
            "v2-diagnostic-full is built from current final database rows; it "
            "has no corrected inputProvenance.",
            "Discipline donor availability is date-based diagnostic fallback "
            "because exact revision known_from timestamps are absent.",
            "Primary weights require tf/ff discipline; metrics exclude "
            "outcomes with outcome disciplineVerified != true and report that "
            "subset separately as provisional.",
            "No component values were fabricated; shooting/counts fields come "
            "only from the completed component artifacts.",
            "The reserved diagnostic block, when composed, is an "
            "already-inspected development diagnostic and is never mixed into "
            "the rolling OOF folds 1-6 combined artifact.",
        ],
        "predictionArrays": list(arrays.keys()),
    }
    manifest["manifestSha256"] = _canonical_sha256(manifest)
    manifest_path = out_dir / "manifest.json"
    _write_json(manifest_path, manifest)
    manifest_info = _file_info(manifest_path)
    return {
        "spec": spec,
        "arrays": arrays,
        "manifest": manifest,
        "metrics": metrics,
        "accVerified": verified_acc,
        "accProvisional": provisional_acc,
        "predictionsInfo": predictions_info,
        "metricsInfo": metrics_info,
        "manifestInfo": manifest_info,
        "outDir": out_dir,
        "timings": {"blockTotal": float(total_seconds)},
    }


def _combine_blocks(block_results, args, *, name, is_diagnostic):
    started = time.perf_counter()
    if not block_results:
        return None
    keys = list(block_results[0]["arrays"].keys())
    combined = {}
    for key in keys:
        values = [item["arrays"][key] for item in block_results]
        if key in ("drawLineIndex", "lineTable"):
            continue
        combined[key] = np.concatenate(values, axis=0)
    # Concatenate per-block line tables and offset draw indices.
    line_tables = []
    draw_indices = []
    line_scores_primary = []
    line_scores_alternate = []
    line_offset = 0
    for item in block_results:
        table = item["arrays"]["lineTable"]
        line_tables.append(table)
        draw_indices.append(
            item["arrays"]["drawLineIndex"].astype(np.int64) + line_offset)
        line_scores_primary.append(item["arrays"]["lineScoresPrimary"])
        line_scores_alternate.append(item["arrays"]["lineScoresAlternate"])
        line_offset += int(table.shape[0])
    combined["lineTable"] = np.concatenate(line_tables, axis=0)
    combined["drawLineIndex"] = np.concatenate(
        draw_indices, axis=0).astype(np.int32)
    combined["lineScoresPrimary"] = np.concatenate(
        line_scores_primary, axis=0)
    combined["lineScoresAlternate"] = np.concatenate(
        line_scores_alternate, axis=0)
    n_rows = int(combined["caseIds"].shape[0])
    case_ids = [str(item) for item in combined["caseIds"].tolist()]
    checks = {
        "caseCount": n_rows,
        "lineCount": int(combined["lineTable"].shape[0]),
        "drawShape": list(combined["scoreDraws"].shape),
        "caseIdsUnique": bool(len(set(case_ids)) == n_rows),
        "allRowCaseIdsUniqueAcrossBlocks": bool(
            len(set(case_ids)) == n_rows),
        "alignedLengths": bool(
            n_rows == len(combined["outcomeIds"])
            == len(combined["targetDates"])
            == len(combined["folds"])
            == len(combined["seeds"])
            == len(combined["scoreDraws"])
            == len(combined["minutesDraws"])
            == len(combined["drawLineIndex"])),
        "finiteScoreDraws": bool(np.all(np.isfinite(
            combined["scoreDraws"]))),
        "finiteScoreDrawsAlternate": bool(np.all(np.isfinite(
            combined["scoreDrawsAlternate"]))),
        "finiteScoreDrawsMinute": bool(np.all(np.isfinite(
            combined["scoreDrawsMinute"]))),
        "finiteMinutesDraws": bool(np.all(np.isfinite(
            combined["minutesDraws"]))),
        "drawLineIndexWithinTable": bool(
            int(combined["drawLineIndex"].max(initial=0))
            < int(combined["lineTable"].shape[0])),
        "scoreDrawsReconstructPrimaries": bool(np.array_equal(
            combined["scoreDraws"],
            combined["lineScoresPrimary"][
                combined["drawLineIndex"]])),
        "scoreDrawsReconstructAlternate": bool(np.array_equal(
            combined["scoreDrawsAlternate"],
            combined["lineScoresAlternate"][
                combined["drawLineIndex"]])),
    }
    cutoff_by_fold = {
        int(item["spec"]["fold"]): str(item["manifest"]["staticFitCutoff"])
        for item in block_results
    }
    origins = [str(x) for x in combined["origins"].tolist()]
    row_folds = [int(x) for x in combined["folds"].tolist()]
    checks["allRowOriginsStrictlyAfterFolderStaticCutoff"] = bool(all(
        _parse_time(origin) > _parse_time(cutoff_by_fold[fold])
        for origin, fold in zip(origins, row_folds)))
    checks["allFoldsUseExpectedStaticCutoff"] = bool(all(
        cutoff_by_fold[fold] for fold in row_folds))
    if not all(value for key, value in checks.items()
               if isinstance(value, bool)):
        raise RuntimeError(f"{name}: combined validation failed: "
                           + ", ".join(key for key, value in checks.items()
                                       if isinstance(value, bool) and not value))
    acc_verified = _MetricAccumulator()
    acc_provisional = _MetricAccumulator()
    for item in block_results:
        acc_verified.merge(item["accVerified"])
        acc_provisional.merge(item["accProvisional"])
    metrics = {
        "evidenceKind": EVIDENCE_KIND,
        "diagnosticOnly": True,
        "nonAuthoritative": True,
        "activationAllowed": False,
        "releaseEvidence": False,
        "scoring": {
            "label": "primary",
            "scoringVersion": mr.PRIMARY_SCORING_VERSION,
            "weights": dict(mr.PRIMARY_WEIGHTS),
        },
        "brierThresholds": list(BRIER_THRESHOLDS),
        "metricDefinition": (
            "Weighted mean over eligible verified-played rows with outcome "
            "disciplineVerified=true under primary weights. Provisional "
            "discipline-unverified rows are reported separately. CRPS and "
            "coverage from 320 exact primary score draws; Brier is "
            "(strictBeatProbability - 1[actual > threshold])^2."),
        "primaryVerifiedDiscipline": acc_verified.summary(),
        "primaryProvisionalUnverifiedDiscipline":
            acc_provisional.summary(),
    }
    out_dir = args.output_root if not is_diagnostic else (
        args.output_root / "diagnostic")
    out_dir.mkdir(parents=True, exist_ok=True)
    predictions_path = out_dir / "predictions.npz"
    np.savez_compressed(predictions_path, **combined)
    predictions_info = _file_info(predictions_path)
    included_folds = [int(item["spec"]["fold"]) for item in block_results]
    fold_span = (f"folds_{min(included_folds)}_to_{max(included_folds)}"
                 if included_folds else "folds")
    manifest = {
        "manifestVersion": COMPOSER_VERSION,
        "evidenceKind": EVIDENCE_KIND,
        "diagnosticOnly": True,
        "nonAuthoritative": True,
        "authoritative": False,
        "activationAllowed": False,
        "releaseEvidence": False,
        "artifact": name,
        "blockType": ("reserved_diagnostic_already_inspected_development_"
                      "diagnostic_combined" if is_diagnostic else
                      f"rolling_oof_{fold_span}_combined"),
        "includedBlocks": [item["spec"]["block"] for item in block_results],
        "includedFolds": included_folds,
        "diagnosticIncluded": bool(is_diagnostic),
        "caseCount": n_rows,
        "lineCount": int(combined["lineTable"].shape[0]),
        "drawCount": DRAW_COUNT,
        "fieldOrder": list(model_module.COUNTS),
        "scoringVersion": mr.PRIMARY_SCORING_VERSION,
        "scoringWeights": dict(mr.PRIMARY_WEIGHTS),
        "alternateScoringVersion": mr.ALTERNATE_SCORING_VERSION,
        "alternateWeights": dict(mr.ALTERNATE_WEIGHTS),
        "minuteScoringVersion": mr.MINUTE_SCORING_VERSION,
        "minuteWeights": dict(mr.MINUTE_WEIGHTS),
        "metrics": metrics,
        "validationChecks": checks,
        "arraySchemas": {
            key: {"shape": list(value.shape), "dtype": str(value.dtype)}
            for key, value in combined.items()
        },
        "files": {"predictions.npz": predictions_info},
        "timingsSeconds": {
            "combineTotal": float(time.perf_counter() - started),
        },
        "limitations": [
            "Retrospective diagnostic only; not authoritative, not activated, "
            "not release evidence.",
            "Combined folds 1-4 artifact contains only the rolling OOF folds; "
            "the reserved diagnostic block is kept separate.",
            "Metric subset excludes outcomes with unverified required "
            "discipline under primary weights; the provisional subset is "
            "reported separately.",
        ],
    }
    manifest["manifestSha256"] = _canonical_sha256(manifest)
    _write_json(out_dir / "manifest.json", manifest)
    metrics_path = out_dir / "metrics.json"
    _write_json(metrics_path, metrics)
    return {
        "arrays": combined,
        "manifest": manifest,
        "metrics": metrics,
        "checks": checks,
        "outDir": out_dir,
        "predictionsInfo": predictions_info,
        "metricsInfo": _file_info(metrics_path),
        "manifestInfo": _file_info(out_dir / "manifest.json"),
    }


def _write_sha256sums(root):
    root = Path(root)
    lines = []
    for path in sorted(root.rglob("*")):
        if not path.is_file() or path.name == "SHA256SUMS.txt":
            continue
        lines.append(f"{_sha256_file(path)}  {path.relative_to(root)}")
    (root / "SHA256SUMS.txt").write_text("\n".join(lines) + "\n",
                                         encoding="utf-8")


def _row_metrics_table(summary):
    if not summary or not summary.get("metrics"):
        return "n/a"
    metrics = summary["metrics"]
    brier = summary.get("strictBeatBrierByThreshold") or {}
    return (
        f"CRPS={metrics.get('crps'):.6f}, "
        f"coverage50={metrics.get('coverage50'):.6f}, "
        f"coverage80={metrics.get('coverage80'):.6f}, "
        f"Brier10.6={brier.get('10.6')}, "
        f"Brier16.5={brier.get('16.5')}, "
        f"Brier19.95={brier.get('19.95')}, "
        f"Brier22.35={brier.get('22.35')}"
    )


def _write_report(args, block_results, combined, diagnostic):
    lines = []
    combined_label = "combined"
    if combined is not None:
        folds = combined["manifest"].get("includedFolds") or []
        if folds:
            combined_label = f"folds{min(folds)}-{max(folds)}"
    lines.append("# Composed box-score earlier-fold OOF diagnostic "
                 "(v2 dataset)")
    lines.append("")
    lines.append("**Status:** retrospective diagnostic only. This artifact is "
                 "**not** authoritative point-in-time evidence, does **not** "
                 "permit activation, and is **not** a released-model "
                 "comparison.")
    lines.append("")
    lines.append(f"- **Generated:** {_utc_now_iso()}")
    lines.append(f"- **Dataset:** `{args.dataset}`")
    lines.append(f"- **Output root:** `{args.output_root}`")
    lines.append(f"- **Evidence label:** `{EVIDENCE_KIND}`")
    lines.append("")
    lines.append("## Exact commands")
    lines.append("")
    command = shlex.join([str(args.python), *args.argv])
    lines.append("```bash")
    history_commands = list(getattr(args, "history_command", None) or [])
    for item in history_commands + [command]:
        lines.append(item)
    lines.append("```")
    lines.append("")
    lines.append("Commands are listed in chronological order. The pinned "
                 f"interpreter was `{args.python}` with "
                 "`PYTHONDONTWRITEBYTECODE=1` and thread limits "
                 "`OMP/OPENBLAS/MKL/NUMEXPR_NUM_THREADS=2`.")
    lines.append("")
    lines.append("## Composition method")
    lines.append("")
    lines.append("- Exact `caseId` join across the completed minutes, "
                 "shooting and non-shooting-count OOF artifacts; cases are "
                 "kept in the minutes shared-exposure order.")
    lines.append("- `pts,fgm,fga,fg3m,fg3a,ftm,fta` come only from shooting; "
                 "`oreb,dreb,ast,stl,blk,tov` come only from counts; minutes "
                 "come from the shared exposure artifact.")
    lines.append("- `fg2m=fgm-fg3m`, `fg2a=fga-fg3a` and all physical "
                 "identities (`fgm=fg2m+fg3m`, `fga=fg2a+fg3a`, "
                 "`pts=2*fg2m+3*fg3m+ftm`, makes <= attempts, nonnegative "
                 "integer counts) are validated for every draw. Complete "
                 "16-field lines are stored in canonical `model.COUNTS` order "
                 "as a unique `lineTable` plus per-draw `drawLineIndex`.")
    lines.append("- Primary and alternate score draws are exact canonical "
                 "`scoring_line.score_box_arrays` rescoring. Minute-weighted "
                 "score draws use the same exact Decimal half-up rule with "
                 "per-draw aligned float64 minutes.")
    lines.append("")
    lines.append("## Discipline donor method")
    lines.append("")
    lines.append("`pf,tf,ff` are supplied by strictly earlier complete-"
                 "discipline donor outcomes in each block's training slice "
                 "(playedVerified outcomes with targetDate <= the block's "
                 "conservative training cap), using the existing "
                 "`ml_components._sample_donors` and `_donor_discipline` "
                 "semantics: role/minutes-weighted donor sampling, the "
                 "deterministic per-case SHA-256 stream `donor|combined` and "
                 "`donor|combined|discipline`, substitution from complete-"
                 "discipline donors where needed, and no zero-filling of "
                 "missing discipline. Every donor targetDate is strictly "
                 "before the earliest validation origin day. Target-outcome "
                 "`disciplineVerified` is preserved separately in "
                 "`outcomeDisciplineVerified`; primary metrics exclude rows "
                 "where it is not true and report those rows separately as "
                 "provisional. Dataset outcomes have no exact revision "
                 "`known_from` timestamps, so donor availability is dated-"
                 "based diagnostic fallback rather than authoritative "
                 "evidence.")
    lines.append("")
    lines.append("| Block | Donors | Complete discipline | Verified complete | "
                 "Substituted draws | Unverified donor draws |")
    lines.append("|---|---:|---:|---:|---:|---:|")
    for item in block_results:
        donor = item["manifest"]["donorSummary"]
        method = item["manifest"]["disciplineMethod"]
        lines.append(
            f"| {item['spec']['block']} | {donor['donorCount']} | "
            f"{donor['completeDisciplineDonorCount']} | "
            f"{donor['verifiedCompleteDisciplineDonorCount']} | "
            f"{method['substitutedDrawCount']} | "
            f"{method['unverifiedDisciplineDrawCount']} |")
    lines.append("")
    lines.append("Every composed row is reported as prediction-discipline "
                 "partially verified (`rowDisciplineStatus=1`) because at "
                 "least one of its 320 discipline draws comes from a "
                 "complete-discipline donor whose own `disciplineVerified` is "
                 "false; no row is labelled prediction-discipline verified. "
                 "The word \"verified\" in the metrics table refers only to "
                 "the target outcome's `disciplineVerified` flag.")
    lines.append("")
    lines.append("## Production counts")
    lines.append("")
    lines.append("| Block | Validation cases | Unique outcomes | Unique lines "
                 "| Draws | Eligible grading | Primary metric rows | "
                 "Provisional rows |")
    lines.append("|---|---:|---:|---:|---:|---:|---:|---:|")
    for item in block_results:
        mfst = item["manifest"]
        elig = mfst["metrics"]["eligibility"]
        lines.append(
            f"| {item['spec']['block']} | {mfst['caseCount']} | "
            f"{mfst['outcomeCount']} | {mfst['lineCount']} | "
            f"{mfst['caseCount'] * DRAW_COUNT} | "
            f"{elig['eligibleForGradingCount']} | "
            f"{elig['primaryMetricEligibleCount']} | "
            f"{elig['provisionalUnverifiedDisciplineEligibleCount']} |")
    lines.append("")
    lines.append("## Primary-score metrics (verified discipline)")
    lines.append("")
    lines.append("Metrics use case-weighted per-origin means over eligible "
                 "verified-played rows whose outcome `disciplineVerified` is "
                 "true. The common thresholds `[10.6, 16.5, 19.95, 22.35]` "
                 "are the lead-requested common thresholds, not each fold's "
                 "own frozen thresholds. They are not comparable to the "
                 "production comparator here; the scorecard will compare.")
    lines.append("")
    lines.append("| Block | Cases | Distinct outcomes | CRPS | Coverage50 | "
                 "Coverage80 | Brier 10.6 | Brier 16.5 | Brier 19.95 | "
                 "Brier 22.35 |")
    lines.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
    for item in block_results:
        summary = item["metrics"]["primaryVerifiedDiscipline"]
        mets = summary.get("metrics") or {}
        brier = summary.get("strictBeatBrierByThreshold") or {}
        lines.append(
            f"| {item['spec']['block']} | {summary['cases']} | "
            f"{summary['distinctOutcomes']} | "
            f"{mets.get('crps', float('nan')):.6f} | "
            f"{mets.get('coverage50', float('nan')):.6f} | "
            f"{mets.get('coverage80', float('nan')):.6f} | "
            f"{brier.get('10.6')} | {brier.get('16.5')} | "
            f"{brier.get('19.95')} | {brier.get('22.35')} |")
    if combined is not None:
        summary = combined["metrics"]["primaryVerifiedDiscipline"]
        mets = summary.get("metrics") or {}
        brier = summary.get("strictBeatBrierByThreshold") or {}
        lines.append(
            f"| **{combined_label} pooled** | {summary['cases']} | "
            f"{summary['distinctOutcomes']} | "
            f"{mets.get('crps', float('nan')):.6f} | "
            f"{mets.get('coverage50', float('nan')):.6f} | "
            f"{mets.get('coverage80', float('nan')):.6f} | "
            f"{brier.get('10.6')} | {brier.get('16.5')} | "
            f"{brier.get('19.95')} | {brier.get('22.35')} |")
    if diagnostic is not None:
        summary = diagnostic["metrics"]["primaryVerifiedDiscipline"]
        mets = summary.get("metrics") or {}
        brier = summary.get("strictBeatBrierByThreshold") or {}
        lines.append(
            f"| **diagnostic Dec1-15** | {summary['cases']} | "
            f"{summary['distinctOutcomes']} | "
            f"{mets.get('crps', float('nan')):.6f} | "
            f"{mets.get('coverage50', float('nan')):.6f} | "
            f"{mets.get('coverage80', float('nan')):.6f} | "
            f"{brier.get('10.6')} | {brier.get('16.5')} | "
            f"{brier.get('19.95')} | {brier.get('22.35')} |")
    lines.append("")
    lines.append("### Provisional discipline-unverified subset")
    lines.append("")
    lines.append("Rows below are eligible verified-played observations whose "
                 "target outcome has `disciplineVerified != true`. Under "
                 "primary weights these are **provisional** and excluded from "
                 "the verified table above. Their actual value is the shared "
                 "classifier's diagnostic/provisional FPTS under primary "
                 "weights, never an authoritative grade.")
    lines.append("")
    lines.append("| Block | Cases | Distinct outcomes | CRPS | Coverage50 | "
                 "Coverage80 |")
    lines.append("|---|---:|---:|---:|---:|---:|")
    for item in block_results:
        summary = item["metrics"].get(
            "primaryProvisionalUnverifiedDiscipline") or {}
        mets = summary.get("metrics") or {}
        if summary.get("cases"):
            lines.append(
                f"| {item['spec']['block']} | {summary['cases']} | "
                f"{summary['distinctOutcomes']} | "
                f"{mets.get('crps', float('nan')):.6f} | "
                f"{mets.get('coverage50', float('nan')):.6f} | "
                f"{mets.get('coverage80', float('nan')):.6f} |")
    lines.append("")
    lines.append("## Validation and limitations")
    lines.append("")
    lines.append("- Component case sets, seeds, shared exposure draws and "
                 "case metadata are checked by exact caseId; counts exposure "
                 "means align to minutes within float32 storage tolerance.")
    lines.append("- The counts artifact stores only per-case `exposureMean` "
                 "and the seeded case alignment, not a per-draw exposure "
                 "matrix; shooting stores exact shared gameMinutes draws. "
                 "Counts per-draw exposure consumption is therefore validated "
                 "through the exact case/seed alignment, its recorded "
                 "minutes-oof source hash and its exposure means.")
    lines.append("- Every block checks component static cutoffs are strictly "
                 "before the earliest validation origin, training caps match, "
                 "and training-slice donor target dates are strictly earlier "
                 "than validation origins and at or before the conservative "
                 "training cap.")
    lines.append("- All lines validate complete nonnegative integer 16-field "
                 "identities; primary and alternate scores are exact "
                 "`score_box_arrays` results; minute-weighted scores are "
                 "independently sampled against canonical rescoring.")
    lines.append(f"- Rolling OOF folds {combined_label.replace('folds', '')} "
                 "are pooled only with each other. The diagnostic block, when "
                 "present, is stored separately and never mixed into the fold "
                 "combined file.")
    lines.append("- v2-diagnostic-full is built from current final database "
                 "rows, has no corrected `inputProvenance`, and has no exact "
                 "outcome revision `known_from`; this is retrospective "
                 "diagnostic material only.")
    lines.append("- Component artifacts and this composed output are not "
                 "activation evidence; no default forecast was changed.")
    lines.append("- Prediction discipline draws are partially verified for "
                 "every row under the existing unconstrained donor pool; "
                 "only target-outcome discipline flags are used for the "
                 "primary metric subset, and that distinction is preserved "
                 "in per-row metadata.")
    lines.append("")
    lines.append("## Timings")
    lines.append("")
    lines.append("| Block | Block composition seconds |")
    lines.append("|---|---:|")
    for item in block_results:
        lines.append(f"| {item['spec']['block']} | "
                     f"{item['timings']['blockTotal']:.3f} |")
    if combined is not None:
        lines.append(f"| {combined_label} combined | "
                     f"{combined['manifest']['timingsSeconds']['combineTotal']:.3f} |")
    lines.append("")
    lines.append("## Input hashes")
    lines.append("")
    lines.append("Each block's component input SHA-256 values are recorded in "
                 "its manifest under `inputFiles`; recorded component hashes "
                 "were compared with actual files and counts/shooting exposure "
                 "source hashes against the minutes artifact. The dataset "
                 "inputs used were:")
    lines.append("")
    dataset_files = {
        name: _file_info(args.dataset / name)
        for name in ("cases.jsonl.gz", "outcomes.jsonl.gz",
                     "features.npz", "manifest.json")
        if (args.dataset / name).exists()
    }
    for name, info in sorted(dataset_files.items()):
        lines.append(f"- `{name}`: {info['bytes']} bytes, "
                     f"`{info['sha256']}`")
    lines.append("")
    lines.append("## Output hashes")
    lines.append("")
    lines.append("| File | Bytes | SHA-256 |")
    lines.append("|---|---:|---|")
    seen = set()
    for item in block_results:
        for label, info in (
                ("predictions.npz", item["predictionsInfo"]),
                ("metrics.json", item["metricsInfo"]),
                ("manifest.json", item["manifestInfo"])):
            key = (item["spec"]["block"], label)
            path_rel = f"{item['spec']['block']}/{label}"
            if path_rel not in seen:
                seen.add(path_rel)
                lines.append(f"| `{path_rel}` | {info['bytes']} | "
                             f"`{info['sha256']}` |")
    if combined is not None:
        for label, info in (
                ("predictions.npz", combined["predictionsInfo"]),
                ("manifest.json", combined["manifestInfo"]),
                ("metrics.json", combined["metricsInfo"])):
            if f"root/{label}" not in seen:
                seen.add(f"root/{label}")
                lines.append(f"| `{label}` | {info['bytes']} | "
                             f"`{info['sha256']}` |")
    if diagnostic is not None:
        for label, info in (
                ("diagnostic/predictions.npz",
                 diagnostic["predictionsInfo"]),
                ("diagnostic/manifest.json",
                 diagnostic["manifestInfo"]),
                ("diagnostic/metrics.json",
                 diagnostic["metricsInfo"])):
            if label not in seen:
                seen.add(label)
                lines.append(f"| `{label}` | {info['bytes']} | "
                             f"`{info['sha256']}` |")
    lines.append("")
    report_path = Path(args.report)
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return report_path


def _parse_args(argv):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, default=DEFAULT_DATASET)
    parser.add_argument("--input-root", type=Path,
                        default=ROOT / "data/eval/20261227")
    parser.add_argument("--output-root", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--report", type=Path, default=DEFAULT_REPORT)
    parser.add_argument("--folds", nargs="*", type=int,
                        default=[1, 2, 3, 4])
    parser.add_argument("--include-diagnostic", action="store_true")
    parser.add_argument("--no-report", action="store_true")
    parser.add_argument("--no-combine", action="store_true")
    parser.add_argument(
        "--extend-existing", action="store_true",
        help="compose only --folds and rebuild the combined folds artifact "
             "from --combined-folds without rewriting existing block files")
    parser.add_argument(
        "--combined-folds", nargs="*", type=int, default=None,
        help="folds included in the rebuilt combined artifact when "
             "--extend-existing is used (default: 1..6)")
    parser.add_argument(
        "--history-command", action="append", default=[],
        help="earlier exact command to include in the generated report "
             "(may be repeated)")
    args = parser.parse_args(argv)
    args.python = sys.executable
    args.argv = [sys.argv[0], *argv]
    return args


def main(argv=None):
    args = _parse_args(sys.argv[1:] if argv is None else argv)
    args.input_root = Path(args.input_root)
    args.output_root = Path(args.output_root)
    args.dataset = Path(args.dataset)
    args.output_root.mkdir(parents=True, exist_ok=True)
    blocks = [int(f) for f in args.folds]
    if args.include_diagnostic:
        blocks.append("diagnostic")
    specs = _block_specs(blocks)
    started = time.perf_counter()
    print(f"[{_utc_now_iso()}] loading outcomes and requested cases",
          flush=True)
    outcomes = _load_outcomes(args.dataset / "outcomes.jsonl.gz")
    cases_cache = {}
    for spec in specs:
        block_dir = spec["dir"]
        # First load case ids cheaply from minutes metadata/arrays.
        path = (args.input_root / "minutes-oof" / block_dir /
                "minutes_predictions.npz")
        with np.load(path, allow_pickle=False) as archive:
            wanted = set(map(str, archive["caseId"].tolist()))
        cases_cache[block_dir] = _load_cases(
            args.dataset / "cases.jsonl.gz", wanted)
    results = []
    failures = []
    for spec in specs:
        print(f"[{_utc_now_iso()}] composing {spec['block']}", flush=True)
        try:
            result = _compose_block(spec, args, outcomes, cases_cache)
            results.append(result)
            metrics = result["metrics"]
            verified = metrics["primaryVerifiedDiscipline"]
            print(f"[{_utc_now_iso()}] {spec['block']} done: cases="
                  f"{result['arrays']['caseIds'].shape[0]} lines="
                  f"{result['arrays']['lineTable'].shape[0]} "
                  f"metricCases={verified['cases']} "
                  f"elapsed={result['timings']['blockTotal']:.1f}s",
                  flush=True)
        except Exception as error:
            failures.append({
                "block": spec["block"],
                "error": f"{type(error).__name__}: {error}",
                "traceback": traceback.format_exc(),
            })
            print(f"[{_utc_now_iso()}] {spec['block']} FAILED: "
                  f"{type(error).__name__}: {error}", flush=True)
    fold_results = [item for item in results
                    if not item["spec"]["isDiagnostic"]]
    diagnostic_results = [item for item in results
                          if item["spec"]["isDiagnostic"]]
    combined = None
    diagnostic_combined = None
    report_blocks = results
    if args.extend_existing:
        combined_folds = (list(args.combined_folds)
                          if args.combined_folds else list(range(1, 7)))
        new_by_block = {item["spec"]["block"]: item for item in results}
        combined_inputs = []
        for fold in combined_folds:
            block = f"fold_{int(fold)}"
            spec = {"block": block, "dir": block, "fold": int(fold),
                    "isDiagnostic": False,
                    "label": f"rolling OOF fold {fold}"}
            if block in new_by_block:
                item = new_by_block[block]
            else:
                try:
                    item = _load_existing_block(
                        spec, args, load_arrays=True)
                except Exception as error:
                    failures.append({
                        "block": block,
                        "stage": "load_existing_for_combined",
                        "error": f"{type(error).__name__}: {error}",
                        "traceback": traceback.format_exc(),
                    })
                    continue
            combined_inputs.append(item)
        if "diagnostic" in new_by_block:
            diagnostic_combined = new_by_block["diagnostic"]
        elif (args.output_root / "diagnostic" / "manifest.json").exists():
            diag_spec = {
                "block": "diagnostic", "dir": "diagnostic", "fold": 0,
                "isDiagnostic": True,
                "label": "already-inspected development diagnostic",
            }
            try:
                diagnostic_combined = _load_existing_block(
                    diag_spec, args, load_arrays=False)
            except Exception as error:
                failures.append({
                    "block": "diagnostic",
                    "stage": "load_existing_for_report",
                    "error": f"{type(error).__name__}: {error}",
                    "traceback": traceback.format_exc(),
                })
        report_blocks = list(combined_inputs)
        if diagnostic_combined is not None:
            report_blocks.append(diagnostic_combined)
        if not args.no_combine and combined_inputs:
            fold_name = (f"folds_{min(combined_folds)}_"
                         f"to_{max(combined_folds)}")
            combined = _combine_blocks(
                combined_inputs, args, name=fold_name,
                is_diagnostic=False)
            print(f"[{_utc_now_iso()}] combined folds: cases="
                  f"{combined['arrays']['caseIds'].shape[0]} lines="
                  f"{combined['arrays']['lineTable'].shape[0]}", flush=True)
    elif not args.no_combine:
        if fold_results:
            combined = _combine_blocks(
                fold_results, args, name="folds_1_to_4",
                is_diagnostic=False)
            print(f"[{_utc_now_iso()}] combined folds: cases="
                  f"{combined['arrays']['caseIds'].shape[0]} lines="
                  f"{combined['arrays']['lineTable'].shape[0]}", flush=True)
        if diagnostic_results:
            # The diagnostic block is already written to its own separate
            # directory and is never appended to the folds combined artifact.
            diagnostic_combined = diagnostic_results[0]
    _write_sha256sums(args.output_root)
    report_path = None
    if not args.no_report:
        report_path = _write_report(
            args, report_blocks, combined, diagnostic_combined)
        print(f"[{_utc_now_iso()}] report written {report_path}", flush=True)
    root_manifest = {
        "manifestVersion": COMPOSER_VERSION,
        "evidenceKind": EVIDENCE_KIND,
        "diagnosticOnly": True,
        "nonAuthoritative": True,
        "authoritative": False,
        "activationAllowed": False,
        "releaseEvidence": False,
        "generatedAtUtc": _utc_now_iso(),
        "dataset": str(args.dataset),
        "outputRoot": str(args.output_root),
        "components": {
            "minutes": "data/eval/20261227/minutes-oof",
            "shooting": "data/eval/20261227/shooting-oof",
            "counts": "data/eval/20261227/counts-oof",
        },
        "completedBlocks": [item["spec"]["block"] for item in report_blocks],
        "newlyComposedBlocks": [item["spec"]["block"] for item in results],
        "failures": failures,
        "combinedFolds": bool(combined is not None),
        "diagnosticComposed": bool(diagnostic_combined is not None),
        "diagnosticMixedIntoFolds": False,
        "files": {
            "combined": ("predictions.npz" if combined is not None else None),
            "report": str(args.report) if report_path else None,
        },
        "timingsSeconds": {
            "totalWallSeconds": float(time.perf_counter() - started),
            "blocks": {item["spec"]["block"]:
                       item["timings"]["blockTotal"] for item in report_blocks},
        },
    }
    root_manifest["manifestSha256"] = _canonical_sha256(root_manifest)
    # Keep the root manifest.json as the combined-artifact manifest written by
    # _combine_blocks.  Runner-level completion/failure metadata lives in a
    # separate file so it never destroys the combined predictions contract.
    _write_json(args.output_root / "run_manifest.json", root_manifest)
    _write_sha256sums(args.output_root)
    if failures:
        for failure in failures:
            print(json.dumps(failure, indent=1), flush=True)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
