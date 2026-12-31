#!/usr/bin/env python3
"""Extract the scorecard values needed to audit final-summary.md.

Reads the frozen scorecard JSON (read-only) and writes a compact JSON extract
used by the Task 2 erratum.  This script changes nothing in the frozen run.
"""
from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[4]
RUN = ROOT / "implementation/evaluation-run-20261230/online-role-updates"
OUT = RUN / "erratum-timing/scorecard-extract.json"

BLOCKS = ("confirmation", "final_validation", "diagnostic_repeat", "development")
ARMS = (
    "hmm_current", "hmm_role_off", "hmm_dispersion",
    "recent_workload", "pooled_fixed", "online_update",
)
CONTRASTS = (
    "hmm_role_off_minus_hmm_current",
    "hmm_dispersion_minus_hmm_current",
    "recent_workload_minus_hmm_current",
    "pooled_fixed_minus_hmm_current",
    "online_update_minus_hmm_current",
    "online_update_minus_pooled_fixed",
)
PAIRED_METRICS = (
    "crps", "meanBrier", "minutesMedianMae",
    "coverage_50", "coverage_80", "minutesCoverage50", "minutesCoverage80",
    "width_50", "width_80", "minutesWidth50", "minutesWidth80",
)
COHORTS = (
    "allEligible", "debut", "early1to5", "trueRookieAll",
    "sustainedOpeningStart", "injuryReturn", "returnH0", "returnH1",
    "returnH2", "returnH3", "returnH4", "returnH5",
    "roleExpansion", "roleContraction", "stableRole",
    "oneGameSpike", "overtimeTrigger", "hotShootingTrigger",
    "teammateAbsenceOpening", "absenceLength1", "absenceLength2to3",
    "absenceLength4to7", "absenceLength8plus",
)


def main() -> int:
    d = json.loads((RUN / "scorecard/scorecard.json").read_text(encoding="utf-8"))
    out: dict = {}

    # ---- block coverage / eligibility / outcomes
    cov = d["coverage"]
    out["coverage"] = {
        "definitions": cov["definitions"],
        "eligibility": cov["eligibility"],
        "overall": cov["overall"],
        "byBlock": {
            b: {
                k: cov["byBlock"][b][k]
                for k in (
                    "eligibleCases", "distinctOutcomes", "authoritativePlayed",
                    "authoritativeDistinctOutcomes", "authoritativeIsoWeeks",
                    "authoritativeWeightSum", "provisionalPlayed",
                    "provisionalDistinctOutcomes", "verifiedDnp",
                    "verifiedDnpDistinctOutcomes", "outcomeCategoryCounts",
                    "outcomeStateCounts", "leadOffsetCounts", "missing",
                    "missingDistinctOutcomes", "headlineCommonMatched",
                    "weightSum", "perArm",
                )
            }
            for b in BLOCKS
        },
    }

    # ---- headline arm metrics
    head = d["headline"]
    out["headline"] = {"definition": head["definition"], "byBlock": {}}
    for b in BLOCKS:
        blk = head["byBlock"].get(b)
        if not blk:
            continue
        out["headline"]["byBlock"][b] = {
            arm: {
                "counts": blk["arms"][arm]["counts"],
                "fpts": blk["arms"][arm]["fpts"],
                "minutes": blk["arms"][arm]["minutes"],
                "opportunity": blk["arms"][arm]["opportunity"],
            }
            for arm in ARMS
        }

    # ---- paired contrasts (point, CIs)
    out["paired"] = {"definition": d["paired"]["byBlock"]["confirmation"].get("definition"),
                     "byBlock": {}}
    for b in BLOCKS:
        blk = d["paired"]["byBlock"].get(b)
        if not blk or not blk.get("contrasts"):
            continue
        out["paired"]["byBlock"][b] = {
            "cases": blk["cases"],
            "distinctOutcomes": blk["distinctOutcomes"],
            "isoWeeks": blk["isoWeeks"],
            "weightSum": blk["weightSum"],
            "weekBlocks": blk.get("weekBlocks"),
            "playerBlocks": blk.get("playerBlocks"),
            "contrasts": {
                cname: {
                    "definition": c["definition"],
                    "weekBlock": {
                        "blocks": c["weekBlock"]["blocks"],
                        "seed": c["weekBlock"]["seed"],
                        "replicates": c["weekBlock"]["replicates"],
                        "metrics": {
                            m: c["weekBlock"]["metrics"][m]
                            for m in PAIRED_METRICS if m in c["weekBlock"]["metrics"]
                        },
                    },
                    "playerCluster": {
                        "blocks": c["playerCluster"]["blocks"],
                        "metrics": {
                            m: c["playerCluster"]["metrics"][m]
                            for m in PAIRED_METRICS if m in c["playerCluster"]["metrics"]
                        },
                    },
                }
                for cname, c in blk["contrasts"].items()
            },
        }

    # ---- cohorts
    coh = d["cohorts"]
    out["cohorts"] = {"definition": coh["definition"], "byBlock": {}}
    for b in BLOCKS:
        blk = coh["byBlock"].get(b)
        if not blk:
            continue
        out["cohorts"]["byBlock"][b] = {}
        for name in COHORTS:
            if name not in blk:
                continue
            x = blk[name]
            out["cohorts"]["byBlock"][b][name] = {
                "label": x["label"],
                "counts": x["counts"],
                "eligible": x["eligible"],
                "usableCoverage": x["usableCoverage"],
                "claimability": x["claimability"],
                "eligibleClaimability": x["eligibleClaimability"],
                "armStandalone": {
                    arm: {
                        "counts": x["armStandalone"][arm]["counts"],
                        "fpts": {
                            k: x["armStandalone"][arm]["fpts"][k]
                            for k in ("crps", "medianMae", "coverage_50",
                                      "coverage_80", "width_50", "width_80",
                                      "meanBrier")
                        },
                        "minutes": x["armStandalone"][arm]["minutes"],
                        "opportunity": {
                            k: x["armStandalone"][arm]["opportunity"][k]
                            for k in ("medianAbsoluteError", "perMinuteAbsoluteError")
                        },
                    }
                    for arm in ARMS
                },
                "paired": {
                    cname: {
                        "weekBlock": {
                            "metrics": {
                                m: c["weekBlock"]["metrics"][m]
                                for m in ("crps", "minutesMedianMae",
                                          "meanBrier", "coverage_50",
                                          "coverage_80", "minutesCoverage50",
                                          "minutesCoverage80")
                                if m in c["weekBlock"]["metrics"]
                            }
                        }
                    }
                    for cname, c in x["paired"]["contrasts"].items()
                },
            }

    # ---- early response (compact)
    er = d["earlyResponse"]
    er_keys = (
        "episodesDefined", "episodesWithUsableForecast", "eligibleEpisodes",
        "evaluableEpisodes", "metWithin5", "metByH5", "metWithin5Rate",
        "metRate", "censoredByH5", "censoredByBucket5",
        "censoredInsufficientForecasts", "medianUpdatesToCriterion",
        "medianElapsedDays",
    )

    def _er_arms(arms: dict) -> dict:
        return {
            arm: {k: vals[k] for k in er_keys if k in vals}
            for arm, vals in arms.items()
        }

    out["earlyResponse"] = {"definitions": er["definitions"], "byBlock": {}}
    for b in BLOCKS:
        blk = er["byBlock"].get(b)
        if not blk:
            continue
        out["earlyResponse"]["byBlock"][b] = {
            "role": {
                direction: {"arms": _er_arms(blk["role"][direction]["arms"])}
                for direction in ("expansion", "contraction")
                if direction in blk["role"]
            },
            "returns": {"arms": _er_arms(blk["returns"]["arms"])},
            "rookies": {"arms": _er_arms(blk["rookies"]["arms"])},
        }

    # ---- false breakout (compact)
    fb = d["falseBreakout"]
    out["falseBreakout"] = {"definitions": fb["definitions"], "byBlock": {}}
    for b in BLOCKS:
        blk = fb["byBlock"].get(b)
        if not blk:
            continue
        out["falseBreakout"]["byBlock"][b] = {
            "caseLevel": blk["caseLevel"],
            "episodes": blk["episodes"],
        }

    # ---- gate status
    g = d["gateStatus"]
    out["gateStatus"] = {
        "activationAllowed": g["activationAllowed"],
        "blocksEvaluated": g["blocksEvaluated"],
        "candidateArms": g["candidateArms"],
        "earnsProspectiveTest": g["earnsProspectiveTest"],
        "criteriaSource": g["criteriaSource"],
        "notes": g["notes"],
        "prerequisites": g["prerequisites"],
        "arms": {
            arm: {
                "role": a.get("role"),
                "decision": a.get("decision"),
                "status": a.get("status"),
                "earnsProspectiveTest": a.get("earnsProspectiveTest"),
                "reasons": a.get("reasons"),
                "blocks": {
                    b: {
                        "status": ab.get("status"),
                        "sampleMinimaMet": ab.get("sampleMinimaMet"),
                        "failedChecks": ab.get("failedChecks"),
                        "inconclusiveChecks": ab.get("inconclusiveChecks"),
                        "informationalFailedChecks": ab.get("informationalFailedChecks"),
                        "informationalInconclusiveChecks": ab.get(
                            "informationalInconclusiveChecks"),
                        "checks": {
                            name: {
                                "pass": c.get("pass"),
                                "inconclusive": c.get("inconclusive"),
                                "observed": c.get("observed"),
                                "required": c.get("required"),
                                "details": c.get("details"),
                            }
                            for name, c in {
                                **ab.get("checks", {}),
                                **ab.get("informationalChecks", {}),
                            }.items()
                        },
                    }
                    for b, ab in a.get("blocks", {}).items()
                },
            }
            for arm, a in g["arms"].items()
        },
    }

    out["metadata"] = d["metadata"]
    OUT.write_text(json.dumps(out, indent=1, sort_keys=True) + "\n", encoding="utf-8")
    print(f"wrote {OUT} ({OUT.stat().st_size} bytes)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
