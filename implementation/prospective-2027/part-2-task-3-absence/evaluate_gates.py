#!/usr/bin/env python3
"""Evaluate the predeclared decision gates for the absence diagnostic.

Reads the saved evidence under this directory and the frozen predeclaration,
then writes ``decision.json``.  Gate definitions come verbatim from
``predeclaration.json`` -> ``decisionGates``; this script only applies them.
``activationAllowed`` is always false; a passing arm could only earn a
diagnostic recommendation for a future prospective protocol.
"""
from __future__ import annotations

import json
import sys
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from model import challenger_absence as ca  # noqa: E402

EVIDENCE = Path(__file__).resolve().parent
PRIMARY = "diagnostic_repeat"
SECONDARY = "confirmation_late"

G1_MIN_CASES = 100
G1_MIN_OUTCOMES = 40
G1_MIN_WEEKS = 3
G2_FPTS_IMPROVE = -0.005
G2_MINUTES_IMPROVE = -0.03
G2_FPTS_REGRESS_LIMIT = 0.01
G2_MINUTES_REGRESS_LIMIT = 0.05
G3_OUTCOME_UPPER_LIMIT = 0.02
G4_COVERAGE_LOWER_LIMIT = -0.03
G4_BRIER_UPPER_LIMIT = 0.005
G5_CONFIRMATION_REVERSAL_LIMIT = 0.01


def read_json(name: str):
    return json.loads((EVIDENCE / name).read_text(encoding="utf-8"))


def _delta(evaluation: dict, arm: str, metric: str, field: str = "delta"):
    return evaluation["contrasts"][arm][metric].get(field)


def evaluate() -> dict:
    predeclaration = read_json("predeclaration.json")
    fit = read_json("fit.json")
    primary = read_json(f"evaluation-{PRIMARY}.json")
    secondary = read_json(f"evaluation-{SECONDARY}.json")
    audits_ok = {
        "identity": primary["audits"]["identityMismatches"] == 0,
        "physicalIdentity": bool(primary["audits"]["physicalIdentity"]["ok"]),
        "shareAudit": bool(primary["audits"]["shareAudit"]["ok"]),
        "bounds": all(bool(row["ok"]) for row in primary["audits"]["bounds"].values()),
        "rescoring": all(bool(row["withinTolerance"])
                         for row in primary["audits"]["rescoring"].values()),
        "secondaryIdentity": secondary["audits"]["identityMismatches"] == 0,
        "secondaryPhysicalIdentity": bool(secondary["audits"]["physicalIdentity"]["ok"]),
        "secondaryShareAudit": bool(secondary["audits"]["shareAudit"]["ok"]),
        "secondaryBounds": all(bool(row["ok"])
                               for row in secondary["audits"]["bounds"].values()),
        "secondaryRescoring": all(bool(row["withinTolerance"])
                                  for row in secondary["audits"]["rescoring"].values()),
    }
    cohort = primary["cohort"]
    g1 = {
        "adjustedCases": cohort["adjustedCases"],
        "minCases": G1_MIN_CASES,
        "adjustedDistinctOutcomes": cohort["adjustedDistinctOutcomes"],
        "minOutcomes": G1_MIN_OUTCOMES,
        "isoWeeks": cohort["adjustedIsoWeeks"],
        "minWeeks": G1_MIN_WEEKS,
    }
    g1["pass"] = bool(g1["adjustedCases"] >= G1_MIN_CASES
                      and g1["adjustedDistinctOutcomes"] >= G1_MIN_OUTCOMES
                      and len(g1["isoWeeks"]) >= G1_MIN_WEEKS)

    arms = [arm for arm in primary["arms"] if arm != "raw"]
    per_arm = {}
    for arm in arms:
        fpts = primary["contrasts"][arm]["fptsCrps"]
        minutes = primary["contrasts"][arm]["minutesCrps"]
        improving = []
        if fpts["delta"] is not None and fpts["delta"] <= G2_FPTS_IMPROVE:
            improving.append("fptsCrps")
        if minutes["delta"] is not None and minutes["delta"] <= G2_MINUTES_IMPROVE:
            improving.append("minutesCrps")
        g2 = {
            "fptsCrpsDelta": fpts["delta"],
            "minutesCrpsDelta": minutes["delta"],
            "fptsImproveThreshold": G2_FPTS_IMPROVE,
            "minutesImproveThreshold": G2_MINUTES_IMPROVE,
            "fptsRegressLimit": G2_FPTS_REGRESS_LIMIT,
            "minutesRegressLimit": G2_MINUTES_REGRESS_LIMIT,
            "improvingMetrics": improving,
        }
        g2["pass"] = bool(
            improving
            and fpts["delta"] <= G2_FPTS_REGRESS_LIMIT
            and minutes["delta"] <= G2_MINUTES_REGRESS_LIMIT)
        g3_details = {}
        for metric in improving:
            week = primary["contrasts"][arm][metric]["weekBlockBootstrap"]
            outcome = primary["contrasts"][arm][metric]["outcomeClusterBootstrap"]
            g3_details[metric] = {
                "weekUpper": week.get("upper"),
                "weekLower": week.get("lower"),
                "outcomeUpper": outcome.get("upper"),
                "outcomeLower": outcome.get("lower"),
                "weekStrictUpperBelowZero": bool(week.get("upper") is not None
                                                 and week["upper"] < 0.0),
                "outcomeUpperBelowLimit": bool(outcome.get("upper") is not None
                                               and outcome["upper"] < G3_OUTCOME_UPPER_LIMIT),
            }
        g3 = {
            "note": "For every metric that satisfies G2: ISO-week block-bootstrap 95% upper < 0 "
                    "and outcome-cluster 95% upper < 0.02.",
            "outcomeUpperLimit": G3_OUTCOME_UPPER_LIMIT,
            "metrics": g3_details,
        }
        g3["pass"] = bool(improving and all(
            row["weekStrictUpperBelowZero"] and row["outcomeUpperBelowLimit"]
            for row in g3_details.values()))
        g4 = {
            "fptsCoverage80Delta": _delta(primary, arm, "fptsCoverage80"),
            "minutesCoverage80Delta": _delta(primary, arm, "minutesCoverage80"),
            "meanBrierDelta": _delta(primary, arm, "meanBrier"),
            "coverageLowerLimit": G4_COVERAGE_LOWER_LIMIT,
            "brierUpperLimit": G4_BRIER_UPPER_LIMIT,
        }
        g4["pass"] = bool(
            g4["fptsCoverage80Delta"] >= G4_COVERAGE_LOWER_LIMIT
            and g4["minutesCoverage80Delta"] >= G4_COVERAGE_LOWER_LIMIT
            and g4["meanBrierDelta"] <= G4_BRIER_UPPER_LIMIT)
        confirmation_fpts = _delta(secondary, arm, "fptsCrps")
        r1 = primary["contrasts"][arm]["fptsCrps"]["r1OnlyWeekBootstrap"]
        g5 = {
            "confirmationLateFptsCrpsDelta": confirmation_fpts,
            "confirmationReversalLimit": G5_CONFIRMATION_REVERSAL_LIMIT,
            "r1OnlyFptsCrpsPoint": r1.get("point"),
            "improvingMetrics": improving,
        }
        r1_same_sign = False
        if improving:
            for metric in improving:
                r1_point = primary["contrasts"][arm][metric]["r1OnlyWeekBootstrap"].get("point")
                if r1_point is not None and r1_point < 0.0:
                    r1_same_sign = True
            g5["r1SameSignImprovement"] = r1_same_sign
        else:
            g5["r1SameSignImprovement"] = False
        g5["pass"] = bool(confirmation_fpts is not None
                          and confirmation_fpts <= G5_CONFIRMATION_REVERSAL_LIMIT
                          and r1_same_sign)
        g6 = {
            "checks": {
                "identity": audits_ok["identity"],
                "physicalIdentity": audits_ok["physicalIdentity"],
                "shareAudit": audits_ok["shareAudit"],
                "bounds": audits_ok["bounds"],
                "rescoring": audits_ok["rescoring"],
                "secondaryIdentity": audits_ok["secondaryIdentity"],
                "secondaryPhysicalIdentity": audits_ok["secondaryPhysicalIdentity"],
                "secondaryShareAudit": audits_ok["secondaryShareAudit"],
                "secondaryBounds": audits_ok["secondaryBounds"],
                "secondaryRescoring": audits_ok["secondaryRescoring"],
            },
        }
        g6["pass"] = bool(all(g6["checks"].values()))
        gates = {"G1_sample": g1, "G2_accuracy": g2, "G3_uncertainty": g3,
                 "G4_calibration": g4, "G5_consistency": g5, "G6_audits": g6}
        failed = [name for name, value in gates.items() if not value["pass"]]
        per_arm[arm] = {
            "gates": gates,
            "failedGates": failed,
            "passesAllGates": len(failed) == 0,
            "summaryDelta": {
                "fptsCrps": fpts["delta"],
                "minutesCrps": minutes["delta"],
                "minutesMedianMae": _delta(primary, arm, "minutesMedianMae"),
                "minutesMeanSignedError": _delta(primary, arm, "minutesMeanSignedError"),
                "attemptsRateSignedError": _delta(primary, arm, "attemptsRateSignedError"),
                "assistsRateSignedError": _delta(primary, arm, "assistsRateSignedError"),
                "fptsCoverage80": _delta(primary, arm, "fptsCoverage80"),
                "minutesCoverage80": _delta(primary, arm, "minutesCoverage80"),
            },
        }

    # Material-signal audit per fitted dimension (from the predeclaration rule).
    params = fit["parameters"]
    dimensions = {}
    for key in params["keys"]:
        pooled = params["pooled"][key]
        cells = [params["shrunk"][key][r][a]
                 for r in ca.ROLE_ORDER for a in ca.ROLE_ORDER]
        max_abs_cell = max(abs(value) for value in cells)
        dimensions[key] = {
            "pooledEffect": pooled,
            "maxAbsShrunkCell": max_abs_cell,
            "materialSignal": bool(abs(pooled) >= 0.01 or max_abs_cell >= 0.03),
            "selectedK": params["k"][key],
        }

    passing = [arm for arm, row in per_arm.items() if row["passesAllGates"]]
    any_arm = bool(passing)
    decision = {
        "schemaVersion": ca.SCHEMA_VERSION + "-decision",
        "generatedAtUtc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "evidenceRole": "retrospective_diagnostic",
        "activationAllowed": False,
        "predeclarationSha256": ca.sha256_file(EVIDENCE / "predeclaration.json"),
        "primaryBlock": PRIMARY,
        "secondaryBlock": SECONDARY,
        "fitSlice": "fit",
        "g1PrimaryCohort": g1,
        "arms": per_arm,
        "materialSignalByDimension": dimensions,
        "passingArmsForFutureProspectiveRecommendation": passing,
        "anyArmRecommended": any_arm,
        "decision": (
            "No arm passes all predeclared gates G1-G6 on diagnostic_repeat; "
            "retain the unadjusted baseline and make no future prospective-arm "
            "or rolling-budget recommendation."
            if not any_arm else
            "At least one arm passes G1-G6; at most a diagnostic recommendation "
            "for a future prospective protocol, never release/activation."),
        "feasibleRotationAblation": {
            "status": "deferred",
            "reason": predeclaration["decisionGates"]["feasibleRotationAblation"]["reason"],
            "revisitCondition": predeclaration["decisionGates"]["feasibleRotationAblation"]["revisitCondition"],
        },
        "freshDataClaimOpen": predeclaration["dataAvailability"]["freshDataClaimStillOpen"],
    }
    out = EVIDENCE / "decision.json"
    out.write_text(json.dumps(decision, indent=2, ensure_ascii=False,
                              allow_nan=False) + "\n", encoding="utf-8")
    print(json.dumps({
        "decision": decision["decision"],
        "anyArmRecommended": any_arm,
        "passingArms": passing,
        "arms": {arm: {
            "failedGates": per_arm[arm]["failedGates"],
            "summaryDelta": per_arm[arm]["summaryDelta"],
        } for arm in per_arm},
        "materialSignalByDimension": dimensions,
        "written": str(out),
    }, indent=2))
    return decision


if __name__ == "__main__":
    evaluate()
