#!/usr/bin/env python3
"""Persist the pre-guard vs post-guard zero-dispersion audit row (review II.4 F1).

Independent review reproduced the claim behind the zero-dispersion identity
guard: on the 9 zero-dispersion cases / 7 outcomes in ``confirmation_late``
(base minutes range <= 1e-9; primary ``diagnostic_repeat`` has none), the
pre-guard Task-2-style transform re-simulated chance counts at unchanged
exposure and scored FPTS CRPS 7.5167, while the guard returns the base
draws/scores unchanged and scores 5.7934 (same as ``raw``).  This script
recomputes both rows from the saved base artifacts and persists them in
``zero-dispersion-audit.json`` plus additive ``zeroDispersion.task2StylePreGuard``
keys in the two ``analysis-*.json`` files.  Existing metrics are not modified.

Run from the repository root::

    PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 \
        model/.venv/bin/python \
        implementation/prospective-2027/part-2-task-4/zero_dispersion_audit.py

The emulation uses the current module's ``_resimulate_lines`` (the exact
pre-guard re-simulation path: centre = median base minutes,
``new_minutes = clip(centre + factor*(m - centre), 0.5, 58)``) because no
pre-guard module snapshot was retained; for zero-dispersion bases
``new_minutes`` is identical for every factor, so the four transformed arms
produce identical pre-guard draws and metrics.  Post-guard rows call the
current ``transform_draws`` (zero-dispersion identity) and are cross-checked
against the already stored ``analysis-confirmation_late.json`` values.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from model import challenger_dispersion as cd  # noqa: E402
from model import online_role_eval as oe  # noqa: E402

EVIDENCE = Path(__file__).resolve().parent
REVIEW = ROOT / "implementation/prospective-2027/coordinator/review-ii1-ii4.md"
ARMS = ("raw", "pooled", "partially_pooled", "partially_pooled_rest_gap",
        "task2_dispersion_1p5")
METRIC_NAMES = (
    "fptsCrps", "minutesCrps", "meanBrier", "fptsCoverage50",
    "fptsCoverage80", "minutesCoverage50", "minutesCoverage80",
    "fptsMedianMae", "minutesMedianMae", "fptsWidth80", "minutesWidth80",
)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def write_json(path: Path, payload) -> None:
    path.write_text(json.dumps(payload, indent=2, sort_keys=True, default=str) + "\n",
                    encoding="utf-8")


def read_json(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def read_jsonl(path: Path) -> list[dict]:
    with open(path, encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def _reconstruct_lines(counts_row: np.ndarray, line_minutes_row: np.ndarray) -> list[dict]:
    fields = cd.LINE_FIELDS[:-1]
    lines = []
    for index in range(len(line_minutes_row)):
        line = {field: int(counts_row[index, column])
                for column, field in enumerate(fields)}
        line["min"] = float(line_minutes_row[index])
        lines.append(line)
    return lines


def _pre_guard_transform(base_lines, base_minutes, profile, factor, *, seed: int,
                         bounds) -> tuple[list[dict], np.ndarray, np.ndarray, bool]:
    """Emulate the pre-guard transform: factor != 1 always re-simulates counts.

    This mirrors ``transform_draws`` before the zero-dispersion identity guard:
    centre = median base minutes; ``new_minutes = clip(centre + d*(m-centre),
    lo, hi)``; re-simulate via ``_resimulate_lines`` whenever ``d != 1``.
    """
    m = np.asarray(base_minutes, dtype=np.float64)
    if abs(float(factor) - 1.0) < 1e-12:
        return (list(base_lines), m,
                oe.fast_score_lines(list(base_lines), oe.PRIMARY_WEIGHTS), False)
    centre = float(np.median(m)) if len(m) else 0.0
    new_minutes = np.clip(centre + float(factor) * (m - centre),
                          float(bounds[0]), float(bounds[1]))
    lines, scores = cd._resimulate_lines(base_lines, m, profile, new_minutes,
                                         int(seed))
    return lines, new_minutes, scores, True


def _summary(metrics_rows: list[dict], weights: list[float]) -> dict:
    return cd.aggregate_metrics(metrics_rows, weights, names=list(METRIC_NAMES))


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--no-inject", action="store_true",
                        help="write the audit JSON but do not add keys to analyses")
    args = parser.parse_args(argv)
    generated = datetime.now(timezone.utc).isoformat()
    params_path = EVIDENCE / "fit" / "params.json"
    params = read_json(params_path)
    primary = params["primary"]
    rest_gap = params["restGapSensitivity"]
    bounds = tuple(primary["bounds"])

    slice_dir = EVIDENCE / "confirmation_late"
    cases = read_jsonl(slice_dir / "cases.jsonl")
    profiles = {row["caseKey"]: cd.profile_from_json(row["profile"])
                for row in read_jsonl(slice_dir / "profiles.jsonl")}
    base = np.load(slice_dir / "base.npz", allow_pickle=False)
    usable = np.asarray(base["usable"], dtype=bool)
    counts = base["counts"]
    line_minutes = base["lineMinutes"]
    base_minutes = base["baseMinutes"]
    base_scores = base["baseScores"]

    selected = [(i, row) for i, row in enumerate(cases)
                if bool(usable[i]) and bool(row.get("zeroDispersion"))]
    if not selected:
        raise SystemExit("no zero-dispersion usable cases found in confirmation_late")
    weights = [float(row["weight"]) for _i, row in selected]
    weight_sum = float(sum(weights))

    pre_rows: dict[str, list[dict]] = {arm: [] for arm in ARMS}
    post_rows: dict[str, list[dict]] = {arm: [] for arm in ARMS}
    per_case = []
    for index, row in selected:
        base_lines = _reconstruct_lines(counts[index], line_minutes[index])
        m = base_minutes[index]
        base_score = base_scores[index]
        profile = profiles[row["caseKey"]]
        seed = int(row["seed"])
        actual_fpts = float(row["actualFpts"])
        actual_minutes = float(row["actualMinutes"])
        strata = row["strata"]
        factors = {
            "raw": 1.0,
            "pooled": float(primary["pooledFactor"]),
            "partially_pooled": cd.factor_for_strata(
                primary, strata, variant="partially_pooled")["factor"],
            "partially_pooled_rest_gap": cd.factor_for_strata(
                rest_gap, strata, variant="partially_pooled_rest_gap")["factor"],
            "task2_dispersion_1p5": cd.TASK2_FIXED_FACTOR,
        }
        centre = float(np.median(m))
        case_row = {
            "caseKey": row["caseKey"],
            "playerGameKey": row["playerGameKey"],
            "targetDate": row["targetDate"],
            "origin": row["origin"],
            "cell": strata.get("cell"),
            "restCell": strata.get("restCell"),
            "weight": float(row["weight"]),
            "actualFpts": actual_fpts,
            "actualMinutes": actual_minutes,
            "baseMin": float(m.min()),
            "baseMax": float(m.max()),
            "baseMedian": centre,
            "baseRange": float(m.max() - m.min()),
            "factors": factors,
            "fptsCrps": {},
        }
        for arm in ARMS:
            factor = factors[arm]
            pre_lines, pre_minutes, pre_scores, pre_resim = _pre_guard_transform(
                base_lines, m, profile, factor, seed=seed, bounds=bounds)
            pre = cd.full_metrics_for_draws(pre_scores, pre_minutes,
                                            actual_fpts, actual_minutes)
            pre_rows[arm].append(pre)
            if arm == "raw":
                post = pre
                identity = True
            else:
                result = cd.transform_draws(
                    base_lines, m, profile, factor, seed=seed, bounds=bounds,
                    center=centre, base_scores=base_score)
                identity = bool(result.get("zeroDispersionIdentity"))
                post = cd.full_metrics_for_draws(
                    result["scores"], result["minutes"], actual_fpts,
                    actual_minutes)
            post_rows[arm].append(post)
            if arm in ("raw", "pooled"):
                case_row["fptsCrps"][
                    f"{arm}.raw" if arm == "raw" else "pooled.preGuard"
                ] = float(pre["fptsCrps"])
                case_row["fptsCrps"][
                    f"{arm}.postGuard" if arm == "raw" else "pooled.postGuard"
                ] = float(post["fptsCrps"])
            if arm == "raw":
                case_row["rawResimulatedUnderPreGuard"] = pre_resim
            elif arm == "pooled":
                case_row["pooledResimulatedUnderPreGuard"] = pre_resim
                case_row["postGuardIdentity"] = identity
        per_case.append(case_row)

    before_after = {}
    for arm in ARMS:
        pre = _summary(pre_rows[arm], weights)
        post = _summary(post_rows[arm], weights)
        before_after[arm] = {
            "preGuard": {name: pre.get(name) for name in METRIC_NAMES},
            "postGuard": {name: post.get(name) for name in METRIC_NAMES},
            "deltaFptsCrpsPreMinusPost": float(pre["fptsCrps"] - post["fptsCrps"]),
            "rounded4": {
                "preGuardFptsCrps": round(float(pre["fptsCrps"]), 4),
                "postGuardFptsCrps": round(float(post["fptsCrps"]), 4),
            },
        }

    # Cross-check the post-guard rows against the stored analysis JSON.
    analysis_path = EVIDENCE / "analysis-confirmation_late.json"
    primary_analysis_path = EVIDENCE / "analysis-diagnostic_repeat.json"
    analysis = read_json(analysis_path)
    analysis_hash_before = sha256_file(analysis_path)
    primary_analysis = read_json(primary_analysis_path)
    primary_analysis_hash_before = sha256_file(primary_analysis_path)
    stored = analysis["zeroDispersion"]["zeroDispersion"]
    checks = {}
    tolerance = 1e-9
    for arm in ARMS:
        post = before_after[arm]["postGuard"]
        diffs = {}
        for name in ("fptsCrps", "minutesCrps", "meanBrier",
                     "fptsCoverage80", "fptsCoverage50",
                     "minutesCoverage80", "minutesCoverage50"):
            if name in stored[arm]:
                diffs[name] = abs(float(stored[arm][name]) - float(post[name]))
        checks[arm] = {
            "maxAbsDiff": max(diffs.values()) if diffs else None,
            "matchesStoredAnalysis": bool(all(v <= tolerance for v in diffs.values())),
        }
    primary_zero = int(primary_analysis["zeroDispersion"]["zeroDispersionCases"])
    pre_guard_pooled = before_after["pooled"]["preGuard"]["fptsCrps"]
    post_guard_pooled = before_after["pooled"]["postGuard"]["fptsCrps"]
    # Every transformed arm has identical pre-guard draws for zero-dispersion
    # bases (same new_minutes, same RNG stream); record that invariant.
    transformed_pre = [before_after[arm]["preGuard"]["fptsCrps"] for arm in ARMS
                       if arm != "raw"]
    invariant_holds = bool(max(transformed_pre) - min(transformed_pre) <= 1e-12)

    payload = {
        "schemaVersion": "prospective-2027-dispersion-zero-audit-1",
        "generatedAtUtc": generated,
        "purpose": (
            "Persist the before/after audit row behind the zero-dispersion "
            "identity guard (review II.4 finding 1): Task-2-style re-simulation "
            "at unchanged exposure vs the guard identity on the 9 "
            "zero-dispersion cases / 7 outcomes of confirmation_late.  "
            "Primary diagnostic_repeat has 0 zero-dispersion cases."),
        "reviewReference": {
            "path": str(REVIEW.relative_to(ROOT)),
            "sha256": sha256_file(REVIEW) if REVIEW.exists() else None,
            "finding": "II.4 finding 1 (pre-guard 7.5167 vs post-guard 5.7934)",
            "reviewerIndependentlyReproduced": {
                "preGuardFptsCrps": 7.5167, "postGuardFptsCrps": 5.7934,
                "cases": 9, "outcomes": 7,
            },
        },
        "slice": "confirmation_late",
        "cases": len(selected),
        "distinctOutcomes": len({row["playerGameKey"] for _i, row in selected}),
        "weightSum": weight_sum,
        "primaryDiagnostic": {
            "slice": "diagnostic_repeat",
            "zeroDispersionCases": primary_zero,
            "note": ("No zero-dispersion cases in diagnostic_repeat; the guard "
                     "did not fire and there is no pre/post difference."),
        },
        "beforeAfter": before_after,
        "keyNumbers": {
            "preGuardFptsCrpsPooled": float(pre_guard_pooled),
            "postGuardFptsCrpsAllArms": float(post_guard_pooled),
            "preGuardFptsCrpsPooledRounded4": round(float(pre_guard_pooled), 4),
            "postGuardFptsCrpsAllArmsRounded4": round(float(post_guard_pooled), 4),
            "deltaFptsCrps": float(pre_guard_pooled - post_guard_pooled),
            "minutesCrpsUnchanged": float(
                before_after["raw"]["preGuard"]["minutesCrps"]),
            "transformedArmsPreGuardIdentical": invariant_holds,
        },
        "method": {
            "preGuard": (
                "Emulated Task-2-style transform (no pre-guard module snapshot "
                "was retained): centre = median base minutes; new_minutes = "
                "clip(centre + factor*(m - centre), 0.5, 58); re-simulate via "
                "challenger_dispersion._resimulate_lines whenever factor != 1 "
                "(exact RNG stream [seed, DISPERSION_SEED] and count/shot "
                "simulation used before the guard).  For zero-dispersion bases "
                "new_minutes is identical for every factor, so the four "
                "transformed arms produce identical draws and metrics."),
            "postGuard": (
                "Current challenger_dispersion.transform_draws at the same "
                "per-case fitted factors (pooled 1.55, 16-cell/27-cell "
                "partially pooled factors, rest-gap sensitivity factors, "
                "task2_dispersion_1p5 = 1.5): zeroDispersionIdentity = True "
                "returns base lines/minutes/scores unchanged, so all five arms "
                "equal raw."),
            "metrics": ("full_metrics_for_draws FPTS CRPS / minutes CRPS / "
                        "meanBrier / coverage on the 9 cases weighted by "
                        "case weight (1/3 each; weightSum 3.0); aggregation "
                        "is outcome-level (9 cases / 7 outcomes)."),
            "reproduce": (
                "PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 "
                "model/.venv/bin/python implementation/prospective-2027/"
                "part-2-task-4/zero_dispersion_audit.py"),
        },
        "crossCheck": {
            "analysisPath": "analysis-confirmation_late.json",
            "tolerance": tolerance,
            "arms": checks,
            "allMatchStoredAnalysis": all(
                row["matchesStoredAnalysis"] for row in checks.values()),
        },
        "perCase": per_case,
        "injectedInto": [
            {
                "path": "analysis-confirmation_late.json",
                "keysAdded": ["zeroDispersion.task2StylePreGuard"],
                "analysisSha256BeforeInjection": analysis_hash_before,
                "existingMetricsUnchanged": True,
            },
            {
                "path": "analysis-diagnostic_repeat.json",
                "keysAdded": ["zeroDispersion.task2StylePreGuard"],
                "analysisSha256BeforeInjection": primary_analysis_hash_before,
                "existingMetricsUnchanged": True,
            },
        ],
        "inputs": {
            "confirmationLateBase": {
                "path": "confirmation_late/base.npz",
                "sha256": sha256_file(slice_dir / "base.npz")},
            "confirmationLateCases": {
                "path": "confirmation_late/cases.jsonl",
                "sha256": sha256_file(slice_dir / "cases.jsonl")},
            "confirmationLateProfiles": {
                "path": "confirmation_late/profiles.jsonl",
                "sha256": sha256_file(slice_dir / "profiles.jsonl")},
            "fitParams": {
                "path": "fit/params.json",
                "sha256": sha256_file(params_path)},
            "challengerModule": {
                "path": "model/challenger_dispersion.py",
                "sha256": sha256_file(ROOT / "model/challenger_dispersion.py")},
            "script": {
                "path": str(Path(__file__).resolve().relative_to(ROOT)),
                "sha256": sha256_file(Path(__file__).resolve())},
        },
    }
    audit_path = EVIDENCE / "zero-dispersion-audit.json"
    write_json(audit_path, payload)
    audit_sha = sha256_file(audit_path)

    injected = []
    if not args.no_inject:
        review_ref = {
            "review": str(REVIEW.relative_to(ROOT)),
            "reviewSha256": payload["reviewReference"]["sha256"],
            "finding": "II.4 finding 1",
        }
        audit_ref = {
            "path": "zero-dispersion-audit.json",
            "sha256": audit_sha,
            "beforeAfter": {
                arm: before_after[arm]["rounded4"] for arm in ARMS
            },
        }
        analysis["zeroDispersion"]["task2StylePreGuard"] = {
            "cases": len(selected),
            "distinctOutcomes": payload["distinctOutcomes"],
            "weightSum": weight_sum,
            "arms": {arm: before_after[arm]["preGuard"] for arm in ARMS},
            "postGuardArms": {arm: before_after[arm]["postGuard"] for arm in ARMS},
            "preGuardFptsCrpsRounded4": payload["keyNumbers"]["preGuardFptsCrpsPooledRounded4"],
            "postGuardFptsCrpsRounded4": payload["keyNumbers"]["postGuardFptsCrpsAllArmsRounded4"],
            "deltaFptsCrps": payload["keyNumbers"]["deltaFptsCrps"],
            "transformedArmsPreGuardIdentical": invariant_holds,
            "note": (
                "Task-2-style pre-guard re-simulation at unchanged exposure "
                "gave FPTS CRPS 7.5167 for all transformed arms vs 5.7934 "
                "raw/post-guard; zero-dispersion identity guard retained.  "
                "Existing post-guard metrics above are unchanged."),
            "auditArtifact": audit_ref,
            **review_ref,
        }
        primary_analysis["zeroDispersion"]["task2StylePreGuard"] = {
            "cases": 0,
            "distinctOutcomes": 0,
            "note": ("No zero-dispersion cases in diagnostic_repeat; the guard "
                     "did not fire.  See zero-dispersion-audit.json for the "
                     "confirmation_late before/after row."),
            "auditArtifact": audit_ref,
            **review_ref,
        }
        write_json(analysis_path, analysis)
        write_json(primary_analysis_path, primary_analysis)
        injected = [
            {"path": "analysis-confirmation_late.json",
             "sha256": sha256_file(analysis_path),
             "keysAdded": ["zeroDispersion.task2StylePreGuard"]},
            {"path": "analysis-diagnostic_repeat.json",
             "sha256": sha256_file(primary_analysis_path),
             "keysAdded": ["zeroDispersion.task2StylePreGuard"]},
        ]
    print(json.dumps({
        "auditArtifact": str(audit_path),
        "auditSha256": audit_sha,
        "cases": len(selected),
        "outcomes": payload["distinctOutcomes"],
        "preGuardPooledFptsCrps": round(float(pre_guard_pooled), 6),
        "postGuardAllArmsFptsCrps": round(float(post_guard_pooled), 6),
        "deltaFptsCrps": round(float(pre_guard_pooled - post_guard_pooled), 6),
        "allMatchStoredAnalysis": payload["crossCheck"]["allMatchStoredAnalysis"],
        "transformedArmsPreGuardIdentical": invariant_holds,
        "injected": injected,
    }, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
