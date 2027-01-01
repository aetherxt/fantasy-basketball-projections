#!/usr/bin/env python3
"""Data-free Fix 5 parity and synthetic-impact evidence for the prior update rule.

This script needs **no replay database and no ``data/`` directory**.  It:

1. Loads the pre-Fix-5 ``model/online_role_eval.py`` from the baseline commit
   (``c6a4104``) via ``git show`` and compares its profile outputs with the
   corrected default (``online-role-eval-2`` / ``v2_single_empty``) and the
   archived compatibility rule (``online-role-eval-1`` / ``v1_double_empty``)
   on populated-history and empty-history synthetic cases:
     * populated history: baseline == corrected == legacy (all numeric fields
       and aligned 320-draw digests), proving populated-history parity;
     * empty history: baseline == legacy (2x prior rates/count means), while
       corrected has rates equal to the prior rates once and count means equal
       to the prior rates (tiny non-negativity floor for zero prior rates);
       minutes draws/median are unchanged.
2. Compares the pre-Fix-5 committed fixture expectations
   (``git show c6a4104:model/fixtures/prospective-2027/prior/expected.json``)
   with the regenerated ``expected.json`` and recomputes the legacy fixture
   path: populated-history forecasts are unchanged, and only the
   ``debut_zero_history`` FPTS forecast changes; the legacy path reproduces
   the archived v1 medians exactly.
3. Derives the *analytic* impact of a corrected rerun on the archived Part II.1
   diagnostic slice from the archived v1 evidence files only (no draws/outcomes
   are available): exactly 190/1,500 cases (all debuts) have zero personal rows,
   27/550 matched outcomes are affected, and minutes metrics are invariant
   because the minutes grid does not depend on rates/count parameters.
   Real metric diffs are **not** computed here and remain data-blocked.

Run from the project root:

    PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 model/.venv/bin/python \
        implementation/prospective-2027/part-1-fix-5/prior-baseline-vs-fixed.py
"""
from __future__ import annotations

import hashlib
import json
import subprocess
import sys
import types
from collections import Counter
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from model import challenger_prior as cp  # noqa: E402
from model import online_role_eval as oe  # noqa: E402
import model.test_challenger_prior as tcp  # noqa: E402
import model.test_online_role_eval as toe  # noqa: E402

BASELINE_COMMIT = "c6a4104"
EVIDENCE_DIR = ROOT / "implementation/prospective-2027/part-2-task-1"
FIXTURE_DIR = ROOT / "model/fixtures/prospective-2027/prior"
OUT_PATH = Path(__file__).with_name("prior-baseline-vs-fixed.json")


def _sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _git_show(spec: str) -> str:
    return subprocess.check_output(
        ["git", "show", spec], cwd=str(ROOT), text=True)


def _load_baseline_oe():
    source = _git_show(f"{BASELINE_COMMIT}:model/online_role_eval.py")
    module = types.ModuleType("model._fix5_baseline_online_role_eval")
    module.__package__ = "model"
    exec(compile(source, "baseline_online_role_eval.py", "exec"),
         module.__dict__)
    return module, source


def _draw_digest(result: dict) -> str:
    payload = {
        "scores": [round(float(v), 6) for v in result["_draws"]],
        "minutes": [round(float(v), 6) for v in result["_minutesDraws"]],
    }
    return hashlib.sha256(
        json.dumps(payload, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()


def _profile_snapshot(profile: dict) -> dict:
    metadata = profile["onlineRoleMetadata"]
    return {
        "metadata": {
            key: metadata.get(key)
            for key in ("version", "priorUpdateRule", "priorSource", "mHat",
                        "sigma", "priorMinutesMean", "exposureWeight",
                        "rateExposureMinutes", "rowsUsed")
        },
        "rates": [[round(float(x), 12) for x in row]
                  for row in np.asarray(profile["rates"])],
        "conversion": [[round(float(x), 12) for x in row]
                       for row in np.asarray(profile["conversion"])],
        "countParameters": {
            key: [round(float(value[0]), 12), round(float(value[1]), 12)]
            for key, value in sorted(profile["countParameters"].items())
        },
        "countGames": dict(profile.get("countGames") or {}),
    }


def _numeric_equal(left: dict, right: dict) -> bool:
    """Compare profile numerics, ignoring only the version/rule metadata labels."""
    def strip(snapshot):
        meta = dict(snapshot["metadata"])
        meta.pop("version", None)
        meta.pop("priorUpdateRule", None)
        return {
            "metadata": meta,
            "rates": snapshot["rates"],
            "conversion": snapshot["conversion"],
            "countParameters": snapshot["countParameters"],
            "countGames": snapshot["countGames"],
        }
    return strip(left) == strip(right)


def _minutes_draws_sha256(result: dict) -> str:
    return hashlib.sha256(
        np.asarray(result["_minutesDraws"], dtype=np.float64).tobytes()
    ).hexdigest()


def eval_parity(baseline) -> dict:
    rows = toe._played_rows()
    pool = toe._prior_pool(rows)
    target = "2026-01-16"
    team = "T1"
    game = {"gameId": "target", "targetDate": target}
    cases = {
        "empty_zero_history": ([], {}, "empty"),
        "populated_full_12_rows": (rows, {}, "populated"),
        "populated_thin_2_rows": (rows[:2], {}, "populated"),
        "populated_return_10_rows": (rows[:10], {"return_case": True},
                                     "populated"),
    }
    out = {}
    for name, (history, kwargs, kind) in cases.items():
        def build(module, rule=None):
            extra = {"prior_update_rule": rule} if rule is not None else {}
            return module.build_pooled_profile(
                history, target, team, pool, toe.PARAMS, as_of_date=target,
                arm_label="fix5-evidence", **kwargs, **extra)
        baseline_profile = build(baseline)
        corrected_profile = build(oe)
        legacy_profile = build(oe, oe.LEGACY_PRIOR_UPDATE_RULE)
        snapshots = {}
        for label, profile in (("baseline", baseline_profile),
                               ("correctedV2", corrected_profile),
                               ("legacyV1", legacy_profile)):
            result = oe.simulate_profile(
                profile, player_id="p1", team=team, game=game,
                weights=oe.PRIMARY_WEIGHTS, seed=20261230)
            snap = _profile_snapshot(profile)
            snap.update({
                "drawDigest": _draw_digest(result),
                "minutesDrawsSha256": _minutes_draws_sha256(result),
                "fptsMedian": round(float(np.median(result["_draws"])), 6),
                "minutesMedian": round(
                    float(np.median(result["_minutesDraws"])), 6),
            })
            snapshots[label] = snap
        entry = {
            "kind": kind,
            "personalRows": len(history),
            "snapshots": snapshots,
            "checks": {
                "baseline_present": True,
                "legacy_matches_baseline_numerics": _numeric_equal(
                    snapshots["legacyV1"], snapshots["baseline"]),
                "legacy_matches_baseline_draw_digest": (
                    snapshots["legacyV1"]["drawDigest"]
                    == snapshots["baseline"]["drawDigest"]),
                "legacy_matches_baseline_minutes_digest": (
                    snapshots["legacyV1"]["minutesDrawsSha256"]
                    == snapshots["baseline"]["minutesDrawsSha256"]),
                "corrected_matches_baseline_numerics": _numeric_equal(
                    snapshots["correctedV2"], snapshots["baseline"]),
                "corrected_matches_baseline_draw_digest": (
                    snapshots["correctedV2"]["drawDigest"]
                    == snapshots["baseline"]["drawDigest"]),
                "corrected_matches_baseline_minutes_draws": (
                    snapshots["correctedV2"]["minutesDrawsSha256"]
                    == snapshots["baseline"]["minutesDrawsSha256"]),
            },
        }
        # Explicit prior-once vs 2x checks for the empty-history case.
        if kind == "empty":
            prior_rates = pool["priors"]["league"]["rates"]
            e0 = float(toe.PARAMS["ratePriorMinutes"])
            baseline_rate = float(np.asarray(baseline_profile["rates"])[0][0])
            corrected_rate = float(np.asarray(corrected_profile["rates"])[0][0])
            legacy_rate = float(np.asarray(legacy_profile["rates"])[0][0])
            prior_fga2 = float(prior_rates["fga2"])
            entry["checks"].update({
                "prior_fga2_rate": prior_fga2,
                "baseline_fga2_rate": baseline_rate,
                "corrected_fga2_rate": corrected_rate,
                "legacy_fga2_rate": legacy_rate,
                "baseline_is_2x_prior": abs(baseline_rate
                                            - 2.0 * prior_fga2) < 1e-12,
                "corrected_is_1x_prior": abs(corrected_rate
                                             - prior_fga2) < 1e-12,
                "legacy_is_2x_prior": abs(legacy_rate
                                          - 2.0 * prior_fga2) < 1e-12,
                "count_mean_corrected": {
                    stat: round(float(shape) / float(beta), 12)
                    for stat, (shape, beta)
                    in corrected_profile["countParameters"].items()},
                "count_mean_baseline": {
                    stat: round(float(shape) / float(beta), 12)
                    for stat, (shape, beta)
                    in baseline_profile["countParameters"].items()},
                "corrected_count_means_equal_prior_rates": all(
                    abs(float(corrected_profile["countParameters"][stat][0])
                        / float(corrected_profile["countParameters"][stat][1])
                        - float(prior_rates[stat])) < 1e-11
                    for stat in ("oreb", "dreb", "ast", "stl", "blk", "tov")),
                "baseline_count_means_2x_prior_rates": all(
                    abs(float(baseline_profile["countParameters"][stat][0])
                        / float(baseline_profile["countParameters"][stat][1])
                        - 2.0 * float(prior_rates[stat])) < 1e-11
                    for stat in ("oreb", "dreb", "ast", "stl", "blk", "tov")),
                "conversion_unchanged": (
                    snapshots["correctedV2"]["conversion"]
                    == snapshots["baseline"]["conversion"]
                    == snapshots["legacyV1"]["conversion"]),
                "mHat_sigma_unchanged": (
                    corrected_profile["onlineRoleMetadata"]["mHat"]
                    == baseline_profile["onlineRoleMetadata"]["mHat"]
                    and corrected_profile["onlineRoleMetadata"]["sigma"]
                    == baseline_profile["onlineRoleMetadata"]["sigma"]),
            })
            entry["e0_rate"] = e0
        out[name] = entry
    return out


def challenger_fixture_parity() -> dict:
    baseline_expected = json.loads(_git_show(
        f"{BASELINE_COMMIT}:model/fixtures/prospective-2027/prior/expected.json"))
    current_expected = json.loads(
        (FIXTURE_DIR / "expected.json").read_text(encoding="utf-8"))
    cases = json.loads((FIXTURE_DIR / "cases.json").read_text(encoding="utf-8"))
    artifact = cp.load_prior_artifact(
        FIXTURE_DIR / "example-prior-artifact.json")
    shrink = current_expected["shrinkage"]
    params = current_expected["params"]

    def run(spec, rule=None):
        extra = {"prior_update_rule": rule} if rule is not None else {}
        profile = cp.build_challenger_profile(
            spec.get("rows") or [], spec["targetDay"], spec["team"], artifact,
            params, player_id=spec["playerId"], cohort=spec.get("cohort"),
            use_rookie_pool=spec["useRookie"],
            return_case=spec["returnCase"],
            post_return_appearances=spec.get("postOnline", 0),
            as_of_date=spec["targetDay"], arm_label="stratified_prior",
            shrinkage=shrink, **extra)
        result = cp.simulate_challenger_profile(
            profile, player_id=spec["playerId"], team=spec["team"],
            game={"gameId": spec["gameId"], "targetDate": spec["targetDay"]},
            seed=spec["seed"])
        return profile, result

    out = {}
    for name, spec in cases.items():
        old = baseline_expected["cases"][name]
        new = current_expected["cases"][name]
        corrected_profile, corrected_result = run(spec)
        legacy_profile, legacy_result = run(spec, oe.LEGACY_PRIOR_UPDATE_RULE)
        e0 = float(params["ratePriorMinutes"])
        resolved_rates = old["rates"]
        profile_rates = new["profile"]["ratesRow0"]
        archived_rates = new["archivedV1"]["ratesRow0"]
        kind = ("empty" if not (spec.get("rows") or []) else "populated")
        entry = {
            "kind": kind,
            "personalRows": len(spec.get("rows") or []),
            "baselineExpectedForecast": old["forecast"],
            "correctedExpectedForecast": new["forecast"],
            "archivedV1Forecast": new["archivedV1"]["forecast"],
            "legacyRunForecast": {
                "fptsMedian": round(float(np.median(
                    legacy_result["_draws"])), 2),
                "minutesMedian": round(float(np.median(
                    legacy_result["_minutesDraws"])), 2),
            },
            "correctedRunForecast": {
                "fptsMedian": round(float(np.median(
                    corrected_result["_draws"])), 2),
                "minutesMedian": round(float(np.median(
                    corrected_result["_minutesDraws"])), 2),
            },
            "checks": {
                "legacy_reproduces_baseline_expected_forecast": (
                    round(float(np.median(legacy_result["_draws"])), 2)
                    == old["forecast"]["fptsMedian"]
                    and round(float(np.median(
                        legacy_result["_minutesDraws"])), 2)
                    == old["forecast"]["minutesMedian"]),
                "corrected_reproduces_current_expected_forecast": (
                    round(float(np.median(corrected_result["_draws"])), 2)
                    == new["forecast"]["fptsMedian"]
                    and round(float(np.median(
                        corrected_result["_minutesDraws"])), 2)
                    == new["forecast"]["minutesMedian"]),
                "minutes_median_unchanged_vs_baseline": (
                    new["forecast"]["minutesMedian"]
                    == old["forecast"]["minutesMedian"]),
                "minutes_draws_identical_corrected_vs_legacy": bool(
                    np.array_equal(corrected_result["_minutesDraws"],
                                   legacy_result["_minutesDraws"])),
                "fpts_forecast_changed_vs_baseline": (
                    new["forecast"]["fptsMedian"]
                    != old["forecast"]["fptsMedian"]),
            },
        }
        if kind == "empty":
            entry["checks"].update({
                "corrected_profile_rates_equal_1x_resolved": all(
                    abs(profile_rates[key] - resolved_rates[key]) < 1e-8
                    for key in ("fga2", "fga3", "fta")),
                "archived_v1_profile_rates_equal_2x_resolved": all(
                    abs(archived_rates[key] - 2.0 * resolved_rates[key])
                    < 1e-8 for key in ("fga2", "fga3", "fta")),
                "baseline_expected_fpts_median": old["forecast"]["fptsMedian"],
                "corrected_expected_fpts_median": new["forecast"]["fptsMedian"],
                "count_mean_corrected": {
                    stat: round(float(shape) / float(beta), 12)
                    for stat, (shape, beta)
                    in corrected_profile["countParameters"].items()},
                "count_shape_e0_x_prior": {
                    stat: round(float(
                        corrected_profile["countParameters"][stat][0]), 10)
                    for stat in ("oreb", "dreb", "ast", "stl", "tov")},
                "count_shape_archived_2x_e0_x_prior": {
                    stat: round(float(
                        legacy_profile["countParameters"][stat][0]), 10)
                    for stat in ("oreb", "dreb", "ast", "stl", "tov")},
            })
        else:
            entry["checks"].update({
                "baseline_expected_forecast_unchanged": (
                    old["forecast"] == new["forecast"]),
                "baseline_resolution_unchanged": (
                    old["rates"] == new["rates"]
                    and old["conversion"] == new["conversion"]
                    and old["minutes"] == new["minutes"]),
                "profile_rates_identical_corrected_vs_archivedV1": (
                    new["profile"]["ratesRow0"]
                    == new["archivedV1"]["ratesRow0"]),
                "count_parameters_identical_corrected_vs_archivedV1": (
                    new["profile"]["countParameters"]
                    == new["archivedV1"]["countParameters"]),
                "legacy_profile_numerics_equal_corrected": (
                    _numeric_equal(_profile_snapshot(corrected_profile),
                                   _profile_snapshot(legacy_profile))),
            })
        out[name] = entry
    return {
        "artifactSha256": current_expected["artifactSha256"],
        "artifactSha256UnchangedVsBaseline": (
            current_expected["artifactSha256"]
            == baseline_expected["artifactSha256"]),
        "cases": out,
    }


def _cohort_specs():
    """Mirror the cohort definitions used by run_diagnostic._cohort_specs."""
    return [
        ("all_matched", lambda c: True),
        ("final_validation", lambda c: c["block"] == "final_validation"),
        ("diagnostic_repeat", lambda c: c["block"] == "diagnostic_repeat"),
        ("debut", lambda c: bool(c["cohorts"].get("debut"))),
        ("appearance_2", lambda c: c["cohorts"].get("earlyBucket") == 1),
        ("appearance_3", lambda c: c["cohorts"].get("earlyBucket") == 2),
        ("appearance_4", lambda c: c["cohorts"].get("earlyBucket") == 3),
        ("appearance_5", lambda c: c["cohorts"].get("earlyBucket") == 4),
        ("appearance_6", lambda c: c["cohorts"].get("earlyBucket") == 5),
        ("first_through_fifth",
         lambda c: c["cohorts"].get("earlyBucket") in (0, 1, 2, 3, 4)),
        ("true_rookie_6plus",
         lambda c: bool(c["cohorts"].get("trueRookie"))
         and int(c["cohorts"].get("priorVerifiedAppearances") or 0) >= 6),
        ("injury_return", lambda c: bool(c["cohorts"].get("injuryReturn"))),
        ("injury_return_h0",
         lambda c: bool(c["cohorts"].get("injuryReturn"))
         and c["cohorts"].get("returnHorizon") == 0),
        ("injury_return_h1_5",
         lambda c: bool(c["cohorts"].get("injuryReturn"))
         and c["cohorts"].get("returnHorizon") in (1, 2, 3, 4, 5)),
        ("established",
         lambda c: not c["cohorts"].get("trueRookie")
         and not c["cohorts"].get("injuryReturn")),
        ("missing_bio", lambda c: not c.get("bioAvailable")),
    ]


def real_diagnostic_analytic_impact() -> dict:
    manifest = json.loads(
        (EVIDENCE_DIR / "slice-manifest.json").read_text(encoding="utf-8"))
    cases = manifest["cases"]
    zero = [case for case in cases if case["personalRowsAtOrigin"] == 0]
    matched = [case for case in cases
               if case["outcomeState"] == "verified_played"]
    matched_zero = [case for case in zero
                    if case["outcomeState"] == "verified_played"]
    cohorts = {}
    for name, predicate in _cohort_specs():
        subset = [case for case in matched if predicate(case)]
        affected = [case for case in matched_zero if predicate(case)]
        cohorts[name] = {
            "matchedCases": len(subset),
            "matchedZeroHistoryCases": len(affected),
            "fptsMetricsAffected": bool(affected),
            "minutesMetricsInvariant": True,
        }
    archived_scorecard = json.loads(
        (EVIDENCE_DIR / "scorecard-with-controls" / "scorecard.json")
        .read_text(encoding="utf-8"))
    arms = {}
    for arm, payload in archived_scorecard["arms"].items():
        metrics = payload["common"]["metrics"]
        arms[arm] = {
            key: round(float(metrics[key]), 6)
            for key in ("fptsCrps", "fptsMedianMae", "meanBrier",
                        "minutesMedianMae", "minutesCoverage50",
                        "minutesCoverage80")
            if key in metrics
        }
    audit = json.loads(
        (EVIDENCE_DIR / "audit-cases.json").read_text(encoding="utf-8"))
    debut_audit = audit["categories"]["debut_zero_history"]
    archived_rates = debut_audit["challengerArm"]["profile"]["profileRatesRow0"]
    return {
        "source": str(
            (EVIDENCE_DIR / "slice-manifest.json").relative_to(ROOT)),
        "labels": {
            "derivedFromArchivedV1EvidenceOnly": True,
            "rerunPerformed": False,
            "reason": ("data/ (replay DB, prepared cases, bios, predictions) "
                       "is absent from this checkout; corrected real "
                       "diagnostic metrics cannot be recomputed"),
        },
        "slice": {
            "totalCases": len(cases),
            "verifiedPlayedMatchedCases": len(matched),
            "zeroPersonalRowCases": len(zero),
            "zeroPersonalRowCasesMatched": len(matched_zero),
            "zeroPersonalRowCasesByBlock": dict(sorted(Counter(
                case["block"] for case in zero).items())),
            "zeroPersonalRowCasesMatchedByBlock": dict(sorted(Counter(
                case["block"] for case in matched_zero).items())),
            "zeroPersonalRowCasesOutcomeStates": dict(sorted(Counter(
                case["outcomeState"] for case in zero).items())),
            "zeroPersonalRowCasesAllDebut": all(
                bool(case["cohorts"].get("debut")) for case in zero),
            "zeroPersonalRowCasesEarlyBucket0": all(
                case["cohorts"].get("earlyBucket") == 0 for case in zero),
            "nonDebutZeroPersonalRowCases": sum(
                1 for case in zero
                if not case["cohorts"].get("debut")),
            "zeroPersonalRowCasesOfMatchedFraction": round(
                len(matched_zero) / max(1, len(matched)), 6),
            "populatedHistoryCasesUnchanged": len(cases) - len(zero),
            "populatedHistoryMatchedCasesUnchanged": len(matched)
            - len(matched_zero),
        },
        "cohortsAffectedInCorrectedRerun": cohorts,
        "invariants": {
            "minutesDrawsIdenticalForAllCases": (
                "empty-history branch changes only per-minute rates and count "
                "parameters; mHat, sigma and quarterRows are unchanged, so "
                "every minutes draw/metric (median MAE, coverage, width, "
                "minutes calibration) is identical under v2 for both arms"),
            "conversionUnchangedForZeroHistory": (
                "conversionPriorAttempts enters once in both rules"),
            "populatedHistoryCasesIdentical": (
                "523/550 matched cases have personal rows and produce "
                "bit-identical profiles and draws under both rules"),
            "fptsMetricsDependOnlyOnAffectedSubset": (
                "only the 27 matched zero-history debuts change FPTS draws, so "
                "overall FPTS CRPS/medMAE/Brier/coverage can move only through "
                "those 27/550 outcomes (4.909%); cohort rows flagged above "
                "include any affected outcome"),
        },
        "archivedScorecardArmsV1": arms,
        "archivedAuditDebutCase": {
            "caseKey": debut_audit.get("caseKey"),
            "playerId": debut_audit.get("playerId"),
            "personalRows": debut_audit["personalHistory"]["rowsAll"],
            "archivedV1ProfileRatesRow0": archived_rates,
            "expectedV2ProfileRatesRow0": [
                round(float(value) / 2.0, 5) for value in archived_rates],
            "note": ("archived v1 profile rates are 2x the resolved prior "
                     "rates; v2 halves them for this zero-history case. "
                     "Per-stat count shapes are not stored in the audit "
                     "artifact; the formula gives shape=e0*prior_rate, "
                     "beta=e0 in v2 (2x shape in v1)."),
        },
        "controlsImplication": {
            "retainedOnlineUpdateIsV1": True,
            "correctedBroadPoolIsV2": True,
            "reconstructionEqualityHolds": (
                "for the 523/550 matched populated-history cases only; the 27 "
                "matched zero-history debuts diverge because the retained "
                "Task 2 online_update predictions were generated under v1 "
                "(2x prior) while corrected broad_pool uses v2 (1x prior)"),
            "options": [
                "re-run the retained Task 2 online_update/pooled_fixed arms "
                "under v2 before comparing against corrected broad_pool",
                "or compare corrected broad_pool vs stratified_prior under v2 "
                "and drop/annotate the online_update equality claim for "
                "zero-history cases",
                "or run a v1-legacy comparison (prior_update_rule="
                "v1_double_empty) when exact reproduction of the archived "
                "Task 2 predictions is required",
            ],
        },
        "fullTask2AndPartII1ArmsAffected": {
            "online_role_eval_arms": ["pooled_fixed", "online_update"],
            "online_role_eval_unaffected_arms": [
                "hmm_current", "hmm_role_off", "hmm_dispersion",
                "recent_workload"],
            "partII1_arms": ["broad_pool", "stratified_prior"],
            "fullTask2ZeroHistoryCaseCount": None,
            "note": ("the archived Task 2 online-role-updates predictions "
                     "(87,153 cases) are not in this checkout, so the number "
                     "of zero-history cases in that full run cannot be "
                     "counted; only the bounded Part II.1 slice (above) is "
                     "available"),
        },
    }


def main() -> int:
    baseline, baseline_source = _load_baseline_oe()
    current_source = (ROOT / "model/online_role_eval.py").read_text(
        encoding="utf-8")
    report = {
        "schemaVersion": "part-1-fix-5-prior-baseline-vs-fixed-1",
        "labels": {
            "syntheticOnly": True,
            "notRealEvidence": True,
            "dataBlockedReruns": True,
            "note": ("data-free parity evidence for Fix 5 (empty-history "
                     "prior exposure once); baseline loaded from git "
                     f"{BASELINE_COMMIT}, corrected/legacy from working tree"),
        },
        "versions": {
            "baselineCommit": BASELINE_COMMIT,
            "baselineOnlineRoleEvalSha256": _sha256_text(baseline_source),
            "currentOnlineRoleEvalSha256": _sha256_text(current_source),
            "evalVersion": oe.EVAL_VERSION,
            "legacyEvalVersion": oe.LEGACY_EVAL_VERSION,
            "priorUpdateRule": oe.PRIOR_UPDATE_RULE,
            "legacyPriorUpdateRule": oe.LEGACY_PRIOR_UPDATE_RULE,
            "priorVersion": cp.PRIOR_VERSION,
        },
        "onlineRoleEvalParity": eval_parity(baseline),
        "challengerFixtureParity": challenger_fixture_parity(),
        "realDiagnosticAnalyticImpact": real_diagnostic_analytic_impact(),
    }
    OUT_PATH.write_text(
        json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    checks = report["onlineRoleEvalParity"]
    summary = {
        "output": str(OUT_PATH.relative_to(ROOT)),
        "outputSha256": cp.sha256_file(OUT_PATH),
        "eval": {
            name: {key: value for key, value in entry["checks"].items()
                   if isinstance(value, bool)}
            for name, entry in checks.items()},
        "challenger": {
            name: {key: value for key, value in entry["checks"].items()
                   if isinstance(value, bool)}
            for name, entry in
            report["challengerFixtureParity"]["cases"].items()},
        "slice": report["realDiagnosticAnalyticImpact"]["slice"],
    }
    print(json.dumps(summary, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
