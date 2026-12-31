#!/usr/bin/env python3
"""Build the exact arithmetic tables used in the Task 2 erratum.

Combines:
  * erratum-timing/recompute-results.json (raw recomputation, exact match to
    the frozen scorecard headline/paired/cohort numbers)
  * the frozen case-labels / scorecard for denominator sets
  * git HEAD / current hashes and the timed-batch comparison JSON

Writes erratum-timing/erratum-tables.json.
"""
from __future__ import annotations

import gzip
import hashlib
import json
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[4]
RUN = ROOT / "implementation/evaluation-run-20261230/online-role-updates"
OUT = RUN / "erratum-timing"
LABELS = RUN / "scorecard/case-labels.jsonl.gz"

ARMS = (
    "hmm_current", "hmm_role_off", "hmm_dispersion",
    "recent_workload", "pooled_fixed", "online_update",
)
HMM_ARMS = ("hmm_current", "hmm_role_off", "hmm_dispersion")
CAND_ARMS = ("recent_workload", "pooled_fixed", "online_update")
GATE_BLOCKS = ("confirmation", "final_validation")
SCORED = ("confirmation", "final_validation", "diagnostic_repeat")


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def pct(value: float, base: float) -> float:
    return 100.0 * value / base


def main() -> int:
    rec = json.loads((OUT / "recompute-results.json").read_text(encoding="utf-8"))
    batch = json.loads((OUT / "timing-batch/comparison.json").read_text(encoding="utf-8"))
    scorecard = json.loads((RUN / "scorecard/scorecard.json").read_text(encoding="utf-8"))
    head = {b: v["arms"] for b, v in scorecard["headline"]["byBlock"].items()}
    paired = scorecard["paired"]["byBlock"]

    out: dict = {"schemaVersion": "task2-erratum-tables-1"}

    # ------------------------------------------------------------------ A. exact changes
    changes = {}
    for block in GATE_BLOCKS:
        cur = head[block]["hmm_current"]
        role = head[block]["hmm_role_off"]
        online = head[block]["online_update"]
        pooled = head[block]["pooled_fixed"]
        p = paired[block]["contrasts"]
        rm = p["hmm_role_off_minus_hmm_current"]["weekBlock"]["metrics"]
        rmp = p["hmm_role_off_minus_hmm_current"]["playerCluster"]["metrics"]
        om = p["online_update_minus_hmm_current"]["weekBlock"]["metrics"]
        omp = p["online_update_minus_hmm_current"]["playerCluster"]["metrics"]
        op = p["online_update_minus_pooled_fixed"]["weekBlock"]["metrics"]
        opp = p["online_update_minus_pooled_fixed"]["playerCluster"]["metrics"]
        role_mae_delta = float(rm["minutesMedianMae"]["point"])
        online_crps_delta = float(om["crps"]["point"])
        entry = {
            "roleOffMinusCurrentMinutesMedianMae": {
                "current": cur["minutes"]["minutesMedianMae"],
                "roleOff": role["minutes"]["minutesMedianMae"],
                "delta": role_mae_delta,
                "checkDeltaFromArms": (
                    role["minutes"]["minutesMedianMae"]
                    - cur["minutes"]["minutesMedianMae"]),
                "relativePercent": pct(
                    role_mae_delta, cur["minutes"]["minutesMedianMae"]),
                "weekBlockCi": {
                    "lower95": rm["minutesMedianMae"]["lower95"],
                    "upper95": rm["minutesMedianMae"]["upper95"],
                    "upperOneSided95": rm["minutesMedianMae"]["upperOneSided95"],
                },
                "playerClusterCi": {
                    "lower95": rmp["minutesMedianMae"]["lower95"],
                    "upper95": rmp["minutesMedianMae"]["upper95"],
                },
                "roleSignalEffect": "role signal worsens (raises) minutes median MAE",
                "meetsNoWorseThan0_5Pct": (
                    role_mae_delta / cur["minutes"]["minutesMedianMae"] <= 0.005),
            },
            "onlineUpdateMinusCurrentFptsCrps": {
                "current": cur["fpts"]["crps"],
                "onlineUpdate": online["fpts"]["crps"],
                "delta": online_crps_delta,
                "checkDeltaFromArms": (
                    online["fpts"]["crps"] - cur["fpts"]["crps"]),
                "relativePercent": pct(online_crps_delta, cur["fpts"]["crps"]),
                "improvementPercent": -pct(
                    online_crps_delta, cur["fpts"]["crps"]),
                "requiredImprovementPercent": 1.0,
                "requiredAbsoluteImprovement": 0.01 * cur["fpts"]["crps"],
                "shortfallAbsolute": (
                    0.01 * cur["fpts"]["crps"] + online_crps_delta),
                "weekBlockCi": {
                    "lower95": om["crps"]["lower95"],
                    "upper95": om["crps"]["upper95"],
                    "upperOneSided95": om["crps"]["upperOneSided95"],
                },
                "playerClusterCi": {
                    "lower95": omp["crps"]["lower95"],
                    "upper95": omp["crps"]["upper95"],
                },
                "meets1PctImprovement": (
                    -online_crps_delta / cur["fpts"]["crps"] >= 0.01),
                "meetsPairedUpperBelowZero": om["crps"]["upper95"] < 0,
            },
            "onlineUpdateMinusPooledFixedCrps": {
                "pooled": pooled["fpts"]["crps"],
                "onlineUpdate": online["fpts"]["crps"],
                "delta": float(op["crps"]["point"]),
                "relativePercent": pct(
                    online["fpts"]["crps"] - pooled["fpts"]["crps"],
                    pooled["fpts"]["crps"]),
                "improvementPercent": -pct(
                    float(op["crps"]["point"]), pooled["fpts"]["crps"]),
                "weekBlockCi": {
                    "lower95": op["crps"]["lower95"],
                    "upper95": op["crps"]["upper95"],
                },
                "playerClusterCi": {
                    "lower95": opp["crps"]["lower95"],
                    "upper95": opp["crps"]["upper95"],
                },
                "meets0_5PctImprovement": (
                    -float(op["crps"]["point"]) / pooled["fpts"]["crps"] >= 0.005),
                "meetsPairedUpperBelowZero": op["crps"]["upper95"] < 0,
            },
            "minutesMaeDeterioration": {
                "current": cur["minutes"]["minutesMedianMae"],
                "onlineUpdate": online["minutes"]["minutesMedianMae"],
                "delta": float(om["minutesMedianMae"]["point"]),
                "relativePercent": pct(
                    online["minutes"]["minutesMedianMae"]
                    - cur["minutes"]["minutesMedianMae"],
                    cur["minutes"]["minutesMedianMae"]),
                "allowedPercent": 0.5,
                "meets": (
                    (online["minutes"]["minutesMedianMae"]
                     - cur["minutes"]["minutesMedianMae"])
                    / cur["minutes"]["minutesMedianMae"] <= 0.005),
            },
            "meanBrierDeterioration": {
                "current": cur["fpts"]["meanBrier"],
                "onlineUpdate": online["fpts"]["meanBrier"],
                "delta": float(om["meanBrier"]["point"]),
                "allowed": 0.001,
                "meets": float(om["meanBrier"]["point"]) <= 0.001,
            },
            # Negative = coverage error improved; criterion: error deterioration
            # <= +0.02 (2 percentage points) for all four checks.
            "coverageErrorDeltas": {
                key: -float(om[key]["point"])
                for key in ("coverage_50", "coverage_80",
                            "minutesCoverage50", "minutesCoverage80")
            },
            "allCoverageChecksPass": all(
                -float(om[key]["point"]) <= 0.02
                for key in ("coverage_50", "coverage_80",
                            "minutesCoverage50", "minutesCoverage80")),
        }
        changes[block] = entry
    out["changes"] = changes

    # ------------------------------------------------------------------ B. availability denominators
    labels = []
    with gzip.open(LABELS, "rt", encoding="utf-8") as handle:
        for line in handle:
            d = json.loads(line)
            labels.append(d)
    n = len(labels)
    blocks = [d["block"] for d in labels]
    cats = [d["outcomeCategory"] for d in labels]
    common = [bool(d["headlineCommonMatched"]) for d in labels]
    usable = {
        arm: [bool(d[f"{arm}Usable"]) for d in labels] for arm in ARMS
    }
    present = {
        arm: [bool(d[f"{arm}Present"]) for d in labels] for arm in ARMS
    }

    def summarize(rows_idx):
        idx = list(rows_idx)
        auth = [i for i in idx if cats[i] == "authoritative"]
        prov = [i for i in idx if cats[i] == "provisional"]
        dnp = [i for i in idx if cats[i] == "dnp"]
        cm = [i for i in idx if common[i]]
        entry = {
            "eligibleCases": len(idx),
            "distinctOutcomes": len({labels[i]["outcomeId"] for i in idx}),
            "authoritativeCases": len(auth),
            "authoritativeDistinctOutcomes": len({labels[i]["outcomeId"] for i in auth}),
            "provisionalCases": len(prov),
            "provisionalDistinctOutcomes": len({labels[i]["outcomeId"] for i in prov}),
            "verifiedDnpCases": len(dnp),
            "verifiedDnpDistinctOutcomes": len({labels[i]["outcomeId"] for i in dnp}),
            "missingCases": 0,
            "commonMatchedCases": len(cm),
            "commonMatchedDistinctOutcomes": len({labels[i]["outcomeId"] for i in cm}),
            "perArm": {},
        }
        for arm in ARMS:
            u = usable[arm]
            p = present[arm]
            auth_u = [i for i in auth if u[i]]
            all_u = [i for i in idx if u[i]]
            entry["perArm"][arm] = {
                "usableCasesAllEligible": len(all_u),
                "presentCasesAllEligible": sum(1 for i in idx if p[i]),
                "unavailableCasesAllEligible": len(idx) - len(all_u),
                "usableRateAllEligible": len(all_u) / max(1, len(idx)),
                "usableCasesAuthoritative": len(auth_u),
                "unavailableCasesAuthoritative": len(auth) - len(auth_u),
                "usableRateAuthoritative": len(auth_u) / max(1, len(auth)),
            }
        # distinct-outcome availability on this set (authoritative and all eligible)
        for arm in ARMS:
            u = usable[arm]
            for label, rows in (("authoritative", auth), ("allEligible", idx)):
                totals = defaultdict(int)
                uses = defaultdict(int)
                for i in rows:
                    oid = labels[i]["outcomeId"]
                    totals[oid] += 1
                    if u[i]:
                        uses[oid] += 1
                entry["perArm"][arm][f"outcomes_{label}"] = {
                    "distinctOutcomes": len(totals),
                    "withAtLeastOneUsable": sum(
                        1 for o in totals if uses[o] >= 1),
                    "withAllOriginsUsable": sum(
                        1 for o in totals if uses[o] == totals[o]),
                    "noneUsable": sum(1 for o in totals if uses[o] == 0),
                    "usableRateAtLeastOne": (
                        sum(1 for o in totals if uses[o] >= 1) / len(totals)
                        if totals else None),
                    "usableRateAllOrigins": (
                        sum(1 for o in totals if uses[o] == totals[o]) / len(totals)
                        if totals else None),
                }
        return entry

    avail = {
        "allPreparedEligible": summarize(range(n)),
        "developmentTuningOnly": summarize(
            [i for i in range(n) if blocks[i] == "development"]),
        "scoredBlocks": summarize(
            [i for i in range(n) if blocks[i] in SCORED]),
        "gateBlocks": summarize(
            [i for i in range(n) if blocks[i] in GATE_BLOCKS]),
        "byBlock": {
            b: summarize([i for i in range(n) if blocks[i] == b])
            for b in ("development",) + SCORED
        },
    }
    out["availability"] = avail

    # ------------------------------------------------------------------ C. focal cohorts
    focal_masks = {
        "debut": lambda d: bool(d["debut"]),
        "early1to5": lambda d: d["earlyBucket"] in (1, 2, 3, 4, 5),
        "injuryReturn": lambda d: bool(d["injuryReturn"]),
        "roleExpansion": lambda d: bool(d["roleChange"]) and d["roleDirection"] == "expansion",
        "roleContraction": lambda d: bool(d["roleChange"]) and d["roleDirection"] == "contraction",
    }
    focal = {}
    for name, fn in focal_masks.items():
        rows = [i for i in range(n) if fn(labels[i])]
        gate = [i for i in rows if blocks[i] in GATE_BLOCKS]
        scored_rows = [i for i in rows if blocks[i] in SCORED]
        entry = {
            "gateBlocks": summarize(gate),
            "scoredBlocks": summarize(scored_rows),
            "byBlock": {
                b: summarize([i for i in rows if blocks[i] == b])
                for b in GATE_BLOCKS
            },
        }
        # usable-outcome counts by arm on gate blocks (cases + outcomes)
        for arm in ARMS:
            u = usable[arm]
            auth = [i for i in gate if cats[i] == "authoritative"]
            all_rows = gate
            def outcomes(rows):
                totals = defaultdict(int)
                uses = defaultdict(int)
                for i in rows:
                    oid = labels[i]["outcomeId"]
                    totals[oid] += 1
                    if u[i]:
                        uses[oid] += 1
                return {
                    "outcomes": len(totals),
                    "withAtLeastOneUsable": sum(1 for o in totals if uses[o] >= 1),
                    "withAllOriginsUsable": sum(1 for o in totals if uses[o] == totals[o]),
                    "noneUsable": sum(1 for o in totals if uses[o] == 0),
                }
            entry.setdefault("gateOutcomeAvailability", {})[arm] = {
                "authoritative": outcomes(auth),
                "allEligible": outcomes(all_rows),
                "authoritativeUsableCases": sum(1 for i in auth if u[i]),
                "authoritativeEligibleCases": len(auth),
                "allEligibleUsableCases": sum(1 for i in all_rows if u[i]),
                "allEligibleCases": len(all_rows),
            }
        focal[name] = entry
    out["focalCohorts"] = focal

    # ------------------------------------------------------------------ D. cohort metric denominator comparison
    cohort_metrics = {}
    for name in ("debut", "early1to5", "sustainedOpeningStart",
                 "injuryReturn", "roleExpansion", "roleContraction",
                 "stableRole"):
        c = rec["cohorts"]["byCohort"][name]
        cohort_metrics[name] = {
            "ownPresentCases": {
                arm: c["ownPresent"][arm]["cases"] for arm in ARMS},
            "commonMatchedCases": c["commonMatched"]["hmm_current"]["cases"],
            "ownPresent": {
                arm: {k: c["ownPresent"][arm][k] for k in (
                    "crps", "minutesMedianMae", "coverage_80",
                    "minutesCoverage80")}
                for arm in ARMS},
            "commonMatched": {
                arm: {k: c["commonMatched"][arm][k] for k in (
                    "crps", "minutesMedianMae", "coverage_80",
                    "minutesCoverage80")}
                for arm in ARMS},
        }
    out["cohortMetrics"] = cohort_metrics

    # return h0/h5 and absence buckets, common vs own
    detail = {}
    for name in ("returnH0", "returnH1", "returnH2", "returnH3", "returnH4",
                 "returnH5", "absenceLength1", "absenceLength2to3",
                 "absenceLength4to7", "absenceLength8plus"):
        detail[name] = {}
        for b in GATE_BLOCKS:
            e = rec["cohorts"]["byBlock"][b][name]
            detail[name][b] = {
                "eligibleCases": e["eligible"]["authoritativeCases"],
                "commonMatchedCases": e["commonMatched"]["cases"],
                "commonMatchedDistinctOutcomes": e["commonMatched"]["distinctOutcomes"],
                "onlineOwn": {
                    k: e["armStandalone"]["online_update"][k] for k in (
                        "cases", "crps", "minutesMedianMae", "coverage_80",
                        "minutesCoverage80")},
                "onlineCommon": {
                    k: e["commonMatchedMetrics"]["online_update"][k] for k in (
                        "cases", "crps", "minutesMedianMae", "coverage_80",
                        "minutesCoverage80")},
                "hmmCommon": {
                    k: e["commonMatchedMetrics"]["hmm_current"][k] for k in (
                        "cases", "crps", "minutesMedianMae", "coverage_80",
                        "minutesCoverage80")},
            }
    out["returnDetail"] = detail

    # ------------------------------------------------------------------ E. role-off full criteria
    out["gateSummary"] = {
        arm: {
            "role": scorecard["gateStatus"]["arms"][arm]["role"],
            "decision": scorecard["gateStatus"]["arms"][arm]["decision"],
            "earnsProspectiveTest": scorecard["gateStatus"]["arms"][arm]["earnsProspectiveTest"],
            "blocks": {
                b: {
                    "status": scorecard["gateStatus"]["arms"][arm]["blocks"][b]["status"],
                    "failedChecks": scorecard["gateStatus"]["arms"][arm]["blocks"][b]["failedChecks"],
                    "inconclusiveChecks": scorecard["gateStatus"]["arms"][arm]["blocks"][b]["inconclusiveChecks"],
                }
                for b in GATE_BLOCKS
            },
        }
        for arm in ("hmm_role_off", "hmm_dispersion", "online_update")
    }

    # ------------------------------------------------------------------ F. hashes
    out["hashes"] = {
        "sourceCommitAtBatchStart": "d84d5e85300032ffa21d0ff630803e2f39f03aac",
        "predictorAtHead": sha256(ROOT / "implementation/scripts/eval_online_20261230_predict.py")
        if False else None,
    }
    # hashes recorded in frozen evidence (independent of current files)
    out["hashes"] = {
        "sourceCommitAtBatchStart": "d84d5e85300032ffa21d0ff630803e2f39f03aac",
        "originalPredictorSha256": (
            "80c2559f8a8b66d03f1e66a080b33dfd3e594db3a7d1bea5c6560ed792d2ee49"),
        "patchedPredictorSha256": sha256(
            ROOT / "implementation/scripts/eval_online_20261230_predict.py"),
        "frozenEvidence": {
            name: sha256(RUN / rel)
            for name, rel in (
                ("final-summary.md", "final-summary.md"),
                ("evaluation-plan.md", "evaluation-plan.md"),
                ("freeze.json", "freeze.json"),
                ("scorecard/scorecard.json", "scorecard/scorecard.json"),
                ("scorecard/tables.md", "scorecard/tables.md"),
                ("scorecard/case-labels.jsonl.gz", "scorecard/case-labels.jsonl.gz"),
                ("source-hashes.json", "source-hashes.json"),
                ("replay-verification.json", "replay-verification.json"),
                ("predictions-summary.json", "predictions-summary.json"),
                ("case-manifest/manifest.json", "case-manifest/manifest.json"),
                ("case-manifest/cases.jsonl.gz", "case-manifest/cases.jsonl.gz"),
            )
        },
        "retainedPredictionsMergedSha256": sha256(
            ROOT / "data/eval/20261230/online-role-updates/predictions/predictions-merged.npz"),
    }
    out["batch"] = batch["timing"]
    out["batchComparisons"] = {
        "prePatchVsPatchedIdentical": batch["prePatchVsPatchedArrays"]["identical"],
        "prePatchVsPatchedKeys": batch["prePatchVsPatchedArrays"]["keys"],
        "patchedVsRetainedIdentical": batch["patchedVsRetainedMergedArrays"]["identical"],
        "patchedVsRetainedKeys": batch["patchedVsRetainedMergedArrays"]["keysCompared"],
        "patchedVsRetainedSampleCases": batch["patchedVsRetainedMergedArrays"]["sampleCases"],
        "outputNpzByteIdentical": batch["outputNpz"]["byteIdentical"],
        "maxAbsDrawDiff": max(
            batch["prePatchVsPatchedArrays"]["maxAbsDrawDiff"],
            batch["patchedVsRetainedMergedArrays"]["maxAbsDrawDiff"]),
    }
    # expected epoch scale of the old bug for the retained full run
    from datetime import datetime, timezone
    full_bench = scorecard["metadata"].get("freeze", {})
    out["bugScale"] = {
        "retainedBaseCaseLoopSeconds": 311157060562.538,
        "retainedBaseGroupCount": 173,
        "retainedBasePerGroup": 311157060562.538 / 173,
        "retainedOverrideCaseLoopSeconds": 34173318851.689,
        "retainedOverrideGroupCount": 19,
        "retainedOverridePerGroup": 34173318851.689 / 19,
        "epochAtRetainedRunGeneratedAtUtc": datetime(
            2026, 12, 30, 4, 26, 33, tzinfo=timezone.utc).timestamp(),
        "batchPrePatchCaseLoopSeconds": batch["timing"]["prePatch"]["caseLoopSeconds"],
        "batchPrePatchPerGroup": batch["timing"]["oldCaseLoopPerGroupApprox"],
    }
    (OUT / "erratum-tables.json").write_text(
        json.dumps(out, indent=1, sort_keys=True, default=str) + "\n",
        encoding="utf-8")
    print("wrote erratum-tables.json")
    print(json.dumps({
        "changes": out["changes"],
        "batch": out["batch"],
        "comparisons": out["batchComparisons"],
        "bugScale": out["bugScale"],
    }, indent=1, default=str)[:6000])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
