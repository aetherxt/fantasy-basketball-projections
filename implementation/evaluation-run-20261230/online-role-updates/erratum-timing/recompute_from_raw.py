#!/usr/bin/env python3
"""Recompute Task 2 headline/paired/cohort numbers and denominators from raw data.

Inputs (read-only):
  * implementation/evaluation-run-20261230/online-role-updates/scorecard/case-labels.jsonl.gz
    (one row per eligible case; flags, actuals and cohort labels)
  * data/eval/20261230/online-role-updates/predictions/predictions-merged.npz
    (raw per-case score/minutes draws and opportunity summaries; ~1.75 GB)
  * scorecard/scorecard.json (for comparison only)

Method mirrors implementation/scripts/eval_online_20261230_grade.py:
  * per-case metrics from eval_common_scorecard_v2.case_metrics_flat for FPTS,
    quantile logic for minutes, opportunity median/per-minute absolute error;
  * weighted means over the common matched authoritative played set
    (headlineCommonMatched) with caseWeight=1/3;
  * paired contrasts use the same ISO-week-block and player-cluster bootstrap
    designs (2,000 replicates, seed 20261220) as grade.py.

Outputs:
  * erratum-timing/recompute-results.json (machine-readable evidence)
  * erratum-timing/recompute-summary.txt (human-readable audit tables)
"""
from __future__ import annotations

import gzip
import json
import sys
import time as _time
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[4]
RUN = ROOT / "implementation/evaluation-run-20261230/online-role-updates"
OUT_DIR = RUN / "erratum-timing"
LABELS = RUN / "scorecard/case-labels.jsonl.gz"
SCORECARD = RUN / "scorecard/scorecard.json"
PREDICTIONS = ROOT / "data/eval/20261230/online-role-updates/predictions/predictions-merged.npz"

ARMS = (
    "hmm_current", "hmm_role_off", "hmm_dispersion",
    "recent_workload", "pooled_fixed", "online_update",
)
CONTRASTS = (
    ("hmm_role_off_minus_hmm_current", "hmm_role_off", "hmm_current"),
    ("hmm_dispersion_minus_hmm_current", "hmm_dispersion", "hmm_current"),
    ("recent_workload_minus_hmm_current", "recent_workload", "hmm_current"),
    ("pooled_fixed_minus_hmm_current", "pooled_fixed", "hmm_current"),
    ("online_update_minus_hmm_current", "online_update", "hmm_current"),
    ("online_update_minus_pooled_fixed", "online_update", "pooled_fixed"),
)
BLOCKS = ("development", "confirmation", "final_validation", "diagnostic_repeat")
SCORED_BLOCKS = ("confirmation", "final_validation", "diagnostic_repeat")
GATE_BLOCKS = ("confirmation", "final_validation")
THRESHOLDS = (10.6, 16.5, 19.95, 22.35)
REPLICATES = 2000
SEED = 20261220

FPTS_KEYS = (
    "crps", "medianMae", "coverage_50", "coverage_80", "width_50", "width_80",
    "pinball_0.10", "pinball_0.50", "pinball_0.90",
    "brier_10.6", "brier_16.5", "brier_19.95", "brier_22.35", "meanBrier",
)
MINUTES_KEYS = (
    "minutesMedianMae", "minutesCoverage50", "minutesCoverage80",
    "minutesWidth50", "minutesWidth80",
)
PAIRED_CORE = (
    "crps", "medianMae", "meanBrier", "coverage_50", "coverage_80",
    "width_50", "width_80", "minutesMedianMae", "minutesCoverage50",
    "minutesCoverage80", "minutesWidth50", "minutesWidth80",
)
ALL_METRICS = FPTS_KEYS + MINUTES_KEYS

COHORT_SPECS = (
    ("debut", "debut"),
    ("early1to5", "early1to5"),
    ("early1", "early1"),
    ("early2", "early2"),
    ("early3", "early3"),
    ("early4", "early4"),
    ("early5", "early5"),
    ("trueRookieAll", "trueRookieAll"),
    ("sustainedOpeningStart", "sustainedOpeningStart"),
    ("injuryReturn", "injuryReturn"),
    ("returnH0", "returnH0"),
    ("returnH1", "returnH1"),
    ("returnH2", "returnH2"),
    ("returnH3", "returnH3"),
    ("returnH4", "returnH4"),
    ("returnH5", "returnH5"),
    ("absenceLength1", "absenceLength1"),
    ("absenceLength2to3", "absenceLength2to3"),
    ("absenceLength4to7", "absenceLength4to7"),
    ("absenceLength8plus", "absenceLength8plus"),
    ("roleExpansion", "roleExpansion"),
    ("roleContraction", "roleContraction"),
    ("stableRole", "stableRole"),
    ("oneGameSpike", "oneGameSpike"),
    ("overtimeTrigger", "overtimeTrigger"),
    ("hotShootingTrigger", "hotShootingTrigger"),
    ("teammateAbsenceOpening", "teammateAbsenceOpening"),
)
FOCAL_COHORTS = ("debut", "early1to5", "injuryReturn", "roleExpansion", "roleContraction")


def iso_week_key(date_value: str) -> str:
    from datetime import datetime
    day = datetime.strptime(str(date_value)[:10], "%Y-%m-%d").date()
    year, week, _ = day.isocalendar()
    return f"{year}-W{week:02d}"


def fpts_case_metrics(draws: np.ndarray, actual: np.ndarray) -> dict:
    """Verbatim copy of eval_common_scorecard_v2.case_metrics_flat."""
    draws = np.asarray(draws, dtype=np.float64)
    actual = np.asarray(actual, dtype=np.float64)
    n_rows, n_draws = draws.shape
    sorted_draws = np.sort(draws, axis=1)
    abs_error = np.abs(draws - actual[:, None])
    first = abs_error.mean(axis=1)
    index = np.arange(n_draws, dtype=np.float64)
    second = (sorted_draws * (2.0 * index - n_draws + 1.0)).sum(axis=1) / (n_draws * n_draws)
    crps = first - second
    quantiles = np.quantile(draws, [0.10, 0.25, 0.50, 0.75, 0.90], axis=1)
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
    brier_sum = np.zeros(n_rows, dtype=np.float64)
    for threshold in THRESHOLDS:
        probability = (draws > threshold).mean(axis=1)
        outcome = (actual > threshold).astype(np.float64)
        brier = (probability - outcome) ** 2
        flat[f"brier_{threshold:g}"] = brier
        brier_sum += brier
    flat["meanBrier"] = brier_sum / len(THRESHOLDS)
    return flat


def minutes_case_metrics(draws: np.ndarray, actual: np.ndarray) -> dict:
    """Verbatim copy of eval_online_20261230_grade.compute_minutes_case_metrics."""
    draws = np.asarray(draws, dtype=np.float64)
    actual = np.asarray(actual, dtype=np.float64)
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


def weighted_mean(values: np.ndarray, weights: np.ndarray, mask: np.ndarray):
    mask = np.asarray(mask, dtype=bool)
    if not mask.any():
        return None
    vals = np.asarray(values, dtype=np.float64)[mask]
    w = np.asarray(weights, dtype=np.float64)[mask]
    good = np.isfinite(vals)
    if not good.any():
        return None
    vals, w = vals[good], w[good]
    total = float(w.sum())
    if total <= 0:
        return None
    return float((w * vals).sum() / total)


def make_week_design(target_dates, replicates=REPLICATES, seed=SEED):
    week_keys = [iso_week_key(str(v)[:10]) for v in target_dates]
    weeks = sorted(set(week_keys))
    week_index = {w: i for i, w in enumerate(weeks)}
    indices = np.asarray([week_index[k] for k in week_keys], dtype=np.int64)
    rng = np.random.default_rng(seed)
    draws = rng.integers(0, len(weeks), size=(replicates, len(weeks)))
    return {"weeks": weeks, "indices": indices, "draws": draws}


def make_player_design(player_ids, replicates=REPLICATES, seed=SEED):
    players = sorted({str(v) for v in player_ids})
    player_index = {p: i for i, p in enumerate(players)}
    indices = np.asarray([player_index[str(v)] for v in player_ids], dtype=np.int64)
    rng = np.random.default_rng(seed)
    draws = rng.integers(0, len(players), size=(replicates, len(players)))
    counts = np.zeros((replicates, len(players)), dtype=np.float64)
    rows = np.repeat(np.arange(replicates), len(players))
    np.add.at(counts, (rows, draws.ravel()), 1.0)
    return {"players": players, "indices": indices, "counts": counts}


def bootstrap_point(diff: np.ndarray, weights: np.ndarray, design: dict) -> dict:
    diff = np.asarray(diff, dtype=np.float64)
    weights = np.asarray(weights, dtype=np.float64)
    total = float(weights.sum())
    weighted = diff * weights
    n_blocks = len(design["weeks"]) if "weeks" in design else len(design["players"])
    block_sums = np.zeros(n_blocks, dtype=np.float64)
    np.add.at(block_sums, design["indices"], weighted)
    block_weights = np.bincount(design["indices"], weights=weights, minlength=n_blocks)
    if "draws" in design:
        sampled = block_sums[design["draws"]].sum(axis=1)
        sampled_w = block_weights[design["draws"]].sum(axis=1)
    else:
        sampled = design["counts"] @ block_sums
        sampled_w = design["counts"] @ block_weights
    boot = sampled / sampled_w
    return {
        "point": float(weighted.sum() / total),
        "lower95": float(np.percentile(boot, 2.5)),
        "upper95": float(np.percentile(boot, 97.5)),
        "upperOneSided95": float(np.percentile(boot, 95.0)),
        "blocks": n_blocks,
    }


def main() -> int:
    t0 = _time.time()
    print("[1/6] loading case labels ...", flush=True)
    rows = []
    with gzip.open(LABELS, "rt", encoding="utf-8") as handle:
        for line in handle:
            d = json.loads(line)
            rows.append({
                "caseId": d["caseId"], "block": d["block"],
                "targetDate": d["targetDate"], "playerId": d["playerId"],
                "outcomeId": d["outcomeId"], "outcomeCategory": d["outcomeCategory"],
                "outcomeState": d["outcomeState"],
                "caseWeight": float(d["caseWeight"]),
                "actualFpts": d["actualFpts"], "actualMinutes": d["actualMinutes"],
                "actualFga": d["actualFga"], "actualFg3a": d["actualFg3a"],
                "actualFta": d["actualFta"], "actualAst": d["actualAst"],
                "headlineCommonMatched": bool(d["headlineCommonMatched"]),
                "debut": bool(d["debut"]),
                "earlyBucket": d["earlyBucket"],
                "earlyRookie": bool(d["earlyRookie"]),
                "trueRookie": bool(d["trueRookie"]),
                "injuryReturn": bool(d["injuryReturn"]),
                "returnHorizon": d["returnHorizon"],
                "absenceLengthBucket": d["absenceLengthBucket"],
                "roleChange": bool(d["roleChange"]),
                "roleDirection": d["roleDirection"],
                "stableRole": bool(d["stableRole"]),
                "sustainedOpeningStart": d["sustainedOpeningStart"],
                "oneGameSpike": bool(d["oneGameSpike"]),
                "overtimeTrigger": bool(d["overtimeTrigger"]),
                "hotShootingTrigger": bool(d["hotShootingTrigger"]),
                "teammateAbsenceOpening": bool(d["teammateAbsenceOpening"]),
                "armUsable": {arm: bool(d[f"{arm}Usable"]) for arm in ARMS},
                "armPresent": {arm: bool(d[f"{arm}Present"]) for arm in ARMS},
                "armStatus": {arm: d[f"{arm}Status"] for arm in ARMS},
            })
    n = len(rows)
    print(f"    {n} rows in {_time.time()-t0:.1f}s", flush=True)

    blocks = np.asarray([r["block"] for r in rows], dtype=object)
    cats = np.asarray([r["outcomeCategory"] for r in rows], dtype=object)
    weights = np.asarray([r["caseWeight"] for r in rows], dtype=np.float64)
    actual_fpts = np.asarray([np.nan if r["actualFpts"] is None else float(r["actualFpts"]) for r in rows], dtype=np.float64)
    actual_minutes = np.asarray([np.nan if r["actualMinutes"] is None else float(r["actualMinutes"]) for r in rows], dtype=np.float64)
    common = np.asarray([r["headlineCommonMatched"] for r in rows], dtype=bool)
    case_ids = [r["caseId"] for r in rows]
    row_by_id = {cid: i for i, cid in enumerate(case_ids)}
    arm_usable = {arm: np.asarray([r["armUsable"][arm] for r in rows], dtype=bool) for arm in ARMS}
    arm_present = {arm: np.asarray([r["armPresent"][arm] for r in rows], dtype=bool) for arm in ARMS}
    authoritative = cats == "authoritative"
    scored = np.isin(blocks, SCORED_BLOCKS)

    # ---------------------------------------------------------------- labels vs scorecard coverage
    print("[2/6] checking coverage denominators against scorecard ...", flush=True)
    scorecard = json.loads(SCORECARD.read_text(encoding="utf-8"))
    cov = scorecard["coverage"]
    denom = {"byBlock": {}, "scored": {}, "all": {}}
    for b in BLOCKS:
        m = blocks == b
        auth = m & authoritative
        prov = m & (cats == "provisional")
        dnp = m & (cats == "dnp")
        cm = m & common
        entry = {
            "eligibleCases": int(m.sum()),
            "distinctOutcomes": len({rows[i]["outcomeId"] for i in np.flatnonzero(m)}),
            "outcomeStateCounts": {
                "authoritative_played": int(auth.sum()),
                "provisional_played": int(prov.sum()),
                "verified_dnp": int(dnp.sum()),
            },
            "authoritativeDistinctOutcomes": len({rows[i]["outcomeId"] for i in np.flatnonzero(auth)}),
            "provisionalDistinctOutcomes": len({rows[i]["outcomeId"] for i in np.flatnonzero(prov)}),
            "verifiedDnpDistinctOutcomes": len({rows[i]["outcomeId"] for i in np.flatnonzero(dnp)}),
            "commonMatched": {
                "cases": int(cm.sum()),
                "distinctOutcomes": len({rows[i]["outcomeId"] for i in np.flatnonzero(cm)}),
            },
            "perArm": {},
        }
        for arm in ARMS:
            u = arm_usable[arm]
            entry["perArm"][arm] = {
                "allEligible": int((m & u).sum()),
                "authoritativeUsable": int((auth & u).sum()),
                "authoritativeEligible": int(auth.sum()),
                "authoritativeUnavailable": int((auth & ~u).sum()),
                "unavailable": int((m & ~u).sum()),
            }
        denom["byBlock"][b] = entry
    denom["scored"] = {
        "eligibleCases": int(scored.sum()),
        "distinctOutcomes": len({rows[i]["outcomeId"] for i in np.flatnonzero(scored)}),
        "authoritativePlayed": int((scored & authoritative).sum()),
        "provisionalPlayed": int((scored & (cats == "provisional")).sum()),
        "verifiedDnp": int((scored & (cats == "dnp")).sum()),
        "authoritativeDistinctOutcomes": len({rows[i]["outcomeId"] for i in np.flatnonzero(scored & authoritative)}),
        "provisionalDistinctOutcomes": len({rows[i]["outcomeId"] for i in np.flatnonzero(scored & (cats == "provisional"))}),
        "verifiedDnpDistinctOutcomes": len({rows[i]["outcomeId"] for i in np.flatnonzero(scored & (cats == "dnp"))}),
        "commonMatched": {
            "cases": int((scored & common).sum()),
            "distinctOutcomes": len({rows[i]["outcomeId"] for i in np.flatnonzero(scored & common)}),
        },
        "perArm": {
            arm: {
                "allEligibleUsable": int((scored & arm_usable[arm]).sum()),
                "allEligibleUnavailable": int((scored & ~arm_usable[arm]).sum()),
                "authoritativeUsable": int((scored & authoritative & arm_usable[arm]).sum()),
                "authoritativeEligible": int((scored & authoritative).sum()),
                "authoritativeUnavailable": int((scored & authoritative & ~arm_usable[arm]).sum()),
            }
            for arm in ARMS
        },
    }
    denom["all"] = {
        "eligibleCases": int(n),
        "distinctOutcomes": len({rows[i]["outcomeId"] for i in range(n)}),
        "authoritativePlayed": int(authoritative.sum()),
        "provisionalPlayed": int((cats == "provisional").sum()),
        "verifiedDnp": int((cats == "dnp").sum()),
        "authoritativeDistinctOutcomes": len({rows[i]["outcomeId"] for i in np.flatnonzero(authoritative)}),
        "perArm": {
            arm: {
                "allEligibleUsable": int(arm_usable[arm].sum()),
                "allEligibleUnavailable": int((~arm_usable[arm]).sum()),
                "authoritativeUsable": int((authoritative & arm_usable[arm]).sum()),
                "authoritativeEligible": int(authoritative.sum()),
                "authoritativeUnavailable": int((authoritative & ~arm_usable[arm]).sum()),
            }
            for arm in ARMS
        },
    }

    # Distinct-outcome availability on the scored blocks: count outcomes with
    # at least one usable case and with all origins usable (authoritative only).
    outcome_denom = {"scored": {}, "byBlock": {}}

    def outcome_usable_counts(mask):
        idx = np.flatnonzero(mask)
        per_outcome = defaultdict(lambda: [0, 0, 0])  # usable, total, all-usable-flag
        for i in idx:
            r = rows[i]
            key = r["outcomeId"]
            for arm in ARMS:
                pass
        return None

    for arm in ARMS:
        u = arm_usable[arm]
        # authoritative, scored block
        for label, mask in (
            ("scoredAuthoritative", scored & authoritative),
            ("scoredAllEligible", scored),
        ):
            idx = np.flatnonzero(mask)
            totals = defaultdict(int)
            usable = defaultdict(int)
            for i in idx:
                oid = rows[i]["outcomeId"]
                totals[oid] += 1
                if u[i]:
                    usable[oid] += 1
            with_any = sum(1 for oid in totals if usable[oid] >= 1)
            with_all = sum(1 for oid in totals if usable[oid] == totals[oid])
            outcome_denom["scored"].setdefault(arm, {})[label] = {
                "distinctOutcomes": len(totals),
                "outcomesWithAtLeastOneUsable": with_any,
                "outcomesWithAllOriginsUsable": with_all,
                "outcomesWithNoUsable": len(totals) - with_any,
            }

    # ---------------------------------------------------------------- raw prediction recomputation
    print("[3/6] recomputing per-case metrics from raw prediction draws ...", flush=True)
    z = np.load(PREDICTIONS, allow_pickle=False)
    pred_ids = [str(x) for x in z["caseIds"]]
    pred_row = {cid: i for i, cid in enumerate(pred_ids)}
    # map each prediction row to the label row
    pred_to_label = np.asarray([row_by_id[cid] for cid in pred_ids], dtype=np.int64)
    label_to_pred = np.full(n, -1, dtype=np.int64)
    label_to_pred[pred_to_label] = np.arange(len(pred_ids), dtype=np.int64)
    assert (label_to_pred[scored] >= 0).all()
    assert (label_to_pred[~scored] < 0).all()
    n_pred = len(pred_ids)

    metric_arrays = {
        arm: {k: np.full(n, np.nan, dtype=np.float64) for k in ALL_METRICS}
        for arm in ARMS
    }
    opp_arrays = {
        arm: {k: np.full(n, np.nan, dtype=np.float64) for k in (
            "fgaMae", "astMae", "fgaPerMinuteMae", "astPerMinuteMae",
            "fg3aMae", "ftaMae", "fg3aPerMinuteMae", "ftaPerMinuteMae")}
        for arm in ARMS
    }
    raw_checks = {"presentMismatches": {}, "usableMismatches": {}, "nonFiniteRows": {}}
    for arm in ARMS:
        present = np.asarray(z[f"{arm}_present"], dtype=bool)
        exp_present = arm_present[arm][pred_to_label]
        exp_usable = arm_usable[arm][pred_to_label]
        raw_checks["presentMismatches"][arm] = int((present != exp_present).sum())
        raw_checks["usableMismatches"][arm] = int((present != exp_usable).sum())

        score_draws = np.asarray(z[f"{arm}_scoreDraws"], dtype=np.float32)
        minutes_draws = np.asarray(z[f"{arm}_minutesDraws"], dtype=np.float32)
        nonfinite = int((~np.all(np.isfinite(score_draws), axis=1)).sum() + (~np.all(np.isfinite(minutes_draws), axis=1)).sum())
        raw_checks["nonFiniteRows"][arm] = nonfinite
        # map prediction rows that are usable
        usable_pred = np.flatnonzero(present)
        label_idx = pred_to_label[usable_pred]
        # process in chunks for memory sanity
        for start in range(0, len(usable_pred), 4096):
            sl = slice(start, start + 4096)
            lp = usable_pred[sl]
            li = label_idx[sl]
            sd = score_draws[lp].astype(np.float64)
            md = minutes_draws[lp].astype(np.float64)
            af = actual_fpts[li]
            am = actual_minutes[li]
            ok_f = np.isfinite(af)
            if ok_f.any():
                flat = fpts_case_metrics(sd[ok_f], af[ok_f])
                for k, v in flat.items():
                    metric_arrays[arm][k][li[ok_f]] = v
            ok_m = np.isfinite(am)
            if ok_m.any():
                flat = minutes_case_metrics(md[ok_m], am[ok_m])
                for k, v in flat.items():
                    metric_arrays[arm][k][li[ok_m]] = v
        del score_draws, minutes_draws

        # opportunity metrics from forecast medians and actuals
        for channel, actual_key in (("fga", "actualFga"), ("fg3a", "actualFg3a"),
                                    ("fta", "actualFta"), ("ast", "actualAst")):
            fore = np.asarray(z[f"{arm}_{channel}Median"], dtype=np.float64)
            actual = np.asarray(
                [np.nan if r[actual_key] is None else float(r[actual_key]) for r in rows],
                dtype=np.float64,
            )[pred_to_label]
            minutes = actual_minutes[pred_to_label]
            err = np.abs(fore - actual)
            ok = present & np.isfinite(err) & np.isfinite(actual)
            li = pred_to_label[ok]
            opp_arrays[arm][f"{channel}Mae"][li] = err[ok]
            pm_ok = ok & (minutes > 0)
            li_pm = pred_to_label[pm_ok]
            opp_arrays[arm][f"{channel}PerMinuteMae"][li_pm] = err[pm_ok] / minutes[pm_ok]
        print(f"    {arm} done in {_time.time()-t0:.1f}s", flush=True)

    # ---------------------------------------------------------------- headline + paired checks
    print("[4/6] verifying headline metrics, paired contrasts and bootstrap CIs ...", flush=True)
    headline_check = {"byBlock": {}, "maxAbsDiff": 0.0}
    paired_check = {"byBlock": {}, "maxAbsPointDiff": 0.0, "maxAbsCiDiff": 0.0}
    for b in SCORED_BLOCKS:
        mask = blocks == b
        m_common = mask & common
        sb = scorecard["headline"]["byBlock"][b]
        hb = {"cases": int(m_common.sum()), "arms": {}, "maxAbsDiff": 0.0}
        for arm in ARMS:
            arm_out = {"counts": {
                "cases": int((m_common & arm_usable[arm]).sum()),
                "distinctOutcomes": len({rows[i]["outcomeId"] for i in np.flatnonzero(m_common & arm_usable[arm])}),
                "weightSum": float(weights[m_common & arm_usable[arm]].sum()),
                "isoWeeks": len({iso_week_key(rows[i]["targetDate"]) for i in np.flatnonzero(m_common & arm_usable[arm])}),
            }}
            for metric in ALL_METRICS:
                val = weighted_mean(metric_arrays[arm][metric], weights, m_common)
                arm_out[metric] = val
                ref = sb["arms"][arm]["fpts" if metric in FPTS_KEYS else "minutes"][metric]
                diff = abs((val if val is not None else np.nan) - ref)
                hb["maxAbsDiff"] = max(hb["maxAbsDiff"], diff)
                headline_check["maxAbsDiff"] = max(headline_check["maxAbsDiff"], diff)
            # opportunity
            opp_out = {}
            for k in ("fgaMae", "astMae", "fgaPerMinuteMae", "astPerMinuteMae"):
                opp_out[k] = weighted_mean(opp_arrays[arm][k], weights, m_common)
            arm_out["opportunity"] = opp_out
            hb["arms"][arm] = arm_out
        headline_check["byBlock"][b] = hb

        # paired: D = left - right, common matched set, weights
        # replicate grade.py design over the block common mask in label order
        idx = np.flatnonzero(m_common)
        target_dates = [rows[i]["targetDate"] for i in idx]
        player_ids = [rows[i]["playerId"] for i in idx]
        w = weights[idx]
        week_design = make_week_design(target_dates)
        player_design = make_player_design(player_ids)
        pb = {"cases": len(idx), "contrasts": {}, "maxPointDiff": 0.0, "maxCiDiff": 0.0}
        for cname, left, right in CONTRASTS:
            cout = {}
            for metric in PAIRED_CORE:
                diff = metric_arrays[left][metric][idx] - metric_arrays[right][metric][idx]
                wk = bootstrap_point(diff, w, week_design)
                pl = bootstrap_point(diff, w, player_design)
                cout[metric] = {"weekBlock": wk, "playerCluster": pl}
                ref = scorecard["paired"]["byBlock"][b]["contrasts"][cname]
                for design, ours in (("weekBlock", wk), ("playerCluster", pl)):
                    refm = ref[design]["metrics"][metric]
                    for key in ("point", "lower95", "upper95", "upperOneSided95"):
                        d = abs(ours[key] - refm[key])
                        pb["maxCiDiff"] = max(pb["maxCiDiff"], d)
                        paired_check["maxAbsCiDiff"] = max(paired_check["maxAbsCiDiff"], d)
                    pb["maxPointDiff"] = max(pb["maxPointDiff"], abs(ours["point"] - refm["point"]))
                    paired_check["maxAbsPointDiff"] = max(paired_check["maxAbsPointDiff"], abs(ours["point"] - refm["point"]))
            pb["contrasts"][cname] = cout
        paired_check["byBlock"][b] = pb

    # ---------------------------------------------------------------- cohort recomputation
    print("[5/6] recomputing cohort denominators and own-present vs common-matched metrics ...", flush=True)

    def cohort_mask(name: str) -> np.ndarray:
        if name == "debut":
            return np.asarray([r["debut"] for r in rows], dtype=bool)
        if name == "early1to5":
            return np.asarray([r["earlyBucket"] in (1, 2, 3, 4, 5) for r in rows], dtype=bool)
        if name in ("early1", "early2", "early3", "early4", "early5"):
            bucket = int(name[-1])
            return np.asarray([r["earlyBucket"] == bucket for r in rows], dtype=bool)
        if name == "trueRookieAll":
            return np.asarray([r["trueRookie"] for r in rows], dtype=bool)
        if name == "sustainedOpeningStart":
            return np.asarray([r["sustainedOpeningStart"] is True for r in rows], dtype=bool)
        if name == "injuryReturn":
            return np.asarray([r["injuryReturn"] for r in rows], dtype=bool)
        if name.startswith("returnH"):
            horizon = int(name[-1])
            return np.asarray([r["injuryReturn"] and r["returnHorizon"] == horizon for r in rows], dtype=bool)
        if name.startswith("absenceLength"):
            mapping = {
                "absenceLength1": "1", "absenceLength2to3": "2-3",
                "absenceLength4to7": "4-7", "absenceLength8plus": "8+",
            }
            bucket = mapping[name]
            return np.asarray([r["injuryReturn"] and r["absenceLengthBucket"] == bucket for r in rows], dtype=bool)
        if name == "roleExpansion":
            return np.asarray([r["roleChange"] and r["roleDirection"] == "expansion" for r in rows], dtype=bool)
        if name == "roleContraction":
            return np.asarray([r["roleChange"] and r["roleDirection"] == "contraction" for r in rows], dtype=bool)
        if name == "stableRole":
            return np.asarray([r["stableRole"] for r in rows], dtype=bool)
        if name == "oneGameSpike":
            return np.asarray([r["oneGameSpike"] for r in rows], dtype=bool)
        if name == "overtimeTrigger":
            return np.asarray([r["overtimeTrigger"] for r in rows], dtype=bool)
        if name == "hotShootingTrigger":
            return np.asarray([r["hotShootingTrigger"] for r in rows], dtype=bool)
        if name == "teammateAbsenceOpening":
            return np.asarray([r["teammateAbsenceOpening"] for r in rows], dtype=bool)
        raise KeyError(name)

    c_masks = {name: cohort_mask(name) for name, _ in COHORT_SPECS}
    cohort_out = {"byBlock": {}, "byCohort": {}, "pairedCheck": {
        "maxAbsPointDiff": 0.0, "maxAbsCiDiff": 0.0, "byBlock": {},
    }}
    for b in SCORED_BLOCKS:
        cohort_out["byBlock"][b] = {}
        cohort_out["pairedCheck"]["byBlock"][b] = {}
        for name, _ in COHORT_SPECS:
            base = c_masks[name] & (blocks == b)
            cm = base & common
            entry = {
                "eligible": {
                    "cases": int(base.sum()),
                    "distinctOutcomes": len({rows[i]["outcomeId"] for i in np.flatnonzero(base)}),
                    "authoritativeCases": int((base & authoritative).sum()),
                    "authoritativeDistinctOutcomes": len({rows[i]["outcomeId"] for i in np.flatnonzero(base & authoritative)}),
                    "provisionalCases": int((base & (cats == "provisional")).sum()),
                    "provisionalDistinctOutcomes": len({rows[i]["outcomeId"] for i in np.flatnonzero(base & (cats == "provisional"))}),
                    "verifiedDnpCases": int((base & (cats == "dnp")).sum()),
                    "verifiedDnpDistinctOutcomes": len({rows[i]["outcomeId"] for i in np.flatnonzero(base & (cats == "dnp"))}),
                },
                "commonMatched": {
                    "cases": int(cm.sum()),
                    "distinctOutcomes": len({rows[i]["outcomeId"] for i in np.flatnonzero(cm)}),
                },
                "perArm": {},
                "armStandalone": {},
                "commonMatchedMetrics": {},
                "paired": {},
            }
            for arm in ARMS:
                u = arm_usable[arm]
                stand = base & authoritative & u & np.isfinite(actual_fpts) & np.isfinite(actual_minutes)
                entry["perArm"][arm] = {
                    "authoritativeUsableCases": int(stand.sum()),
                    "authoritativeEligibleCases": int((base & authoritative).sum()),
                    "authoritativeUnavailableCases": int((base & authoritative & ~u).sum()),
                    "allEligibleUsableCases": int((base & u).sum()),
                    "allEligibleCases": int(base.sum()),
                }
                own = {"cases": int(stand.sum()), "weightSum": float(weights[stand].sum())}
                for metric in ALL_METRICS:
                    own[metric] = weighted_mean(metric_arrays[arm][metric], weights, stand)
                entry["armStandalone"][arm] = own
                cmm = {"cases": int((cm & u).sum())}
                for metric in ALL_METRICS:
                    cmm[metric] = weighted_mean(metric_arrays[arm][metric], weights, cm & u)
                entry["commonMatchedMetrics"][arm] = cmm
            # paired contrasts on the cohort common matched set (mirrors grade.py)
            if cm.any():
                idx = np.flatnonzero(cm)
                week_design = make_week_design([rows[i]["targetDate"] for i in idx])
                player_design = make_player_design([rows[i]["playerId"] for i in idx])
                w = weights[idx]
                ref_paired = scorecard["cohorts"]["byBlock"][b][name]["paired"].get("contrasts", {})
                pcheck = {"cases": len(idx), "maxPointDiff": 0.0, "maxCiDiff": 0.0}
                for cname, left, right in CONTRASTS:
                    report = {}
                    for metric in PAIRED_CORE:
                        diff = metric_arrays[left][metric][idx] - metric_arrays[right][metric][idx]
                        wk = bootstrap_point(diff, w, week_design)
                        pl = bootstrap_point(diff, w, player_design)
                        report[metric] = {"weekBlock": wk, "playerCluster": pl}
                        ref = ref_paired.get(cname, {}).get("weekBlock", {}).get("metrics", {}).get(metric)
                        if ref is not None:
                            for key in ("point", "lower95", "upper95"):
                                d = abs(wk[key] - ref[key])
                                pcheck["maxCiDiff"] = max(pcheck["maxCiDiff"], d)
                                cohort_out["pairedCheck"]["maxAbsCiDiff"] = max(
                                    cohort_out["pairedCheck"]["maxAbsCiDiff"], d)
                            pcheck["maxPointDiff"] = max(pcheck["maxPointDiff"], abs(wk["point"] - ref["point"]))
                            cohort_out["pairedCheck"]["maxAbsPointDiff"] = max(
                                cohort_out["pairedCheck"]["maxAbsPointDiff"], abs(wk["point"] - ref["point"]))
                    entry["paired"][cname] = report
                cohort_out["pairedCheck"]["byBlock"][b][name] = pcheck
            cohort_out["byBlock"][b][name] = entry
    # cross-season weighted own-present and common-matched values
    for name, _ in COHORT_SPECS:
        entry = {"ownPresent": {}, "commonMatched": {}, "eligible": {}}
        for arm in ARMS:
            num = den = 0.0
            cases = 0
            for b in GATE_BLOCKS:
                x = cohort_out["byBlock"][b][name]["armStandalone"][arm]
                num += x["weightSum"] * (x["crps"] if x["crps"] is not None else 0.0)
                den += x["weightSum"]
                cases += x["cases"]
            entry["ownPresent"][arm] = {
                "cases": cases, "weightSum": den,
                **{
                    metric: (
                        sum(
                            cohort_out["byBlock"][b][name]["armStandalone"][arm]["weightSum"]
                            * (cohort_out["byBlock"][b][name]["armStandalone"][arm][metric] or 0.0)
                            for b in GATE_BLOCKS
                        ) / den if den else None
                    )
                    for metric in ("crps", "minutesMedianMae", "coverage_80", "minutesCoverage80")
                },
            }
        # common matched: only rows where all six are usable -> cm already is;
        # weight by the common matched union (identical for all arms)
        den = float(weights[c_masks[name] & np.isin(blocks, GATE_BLOCKS) & common].sum())
        cases = int((c_masks[name] & np.isin(blocks, GATE_BLOCKS) & common).sum())
        for arm in ARMS:
            entry["commonMatched"][arm] = {
                "cases": cases, "weightSum": den,
                **{
                    metric: (
                        sum(
                            weighted_mean(
                                metric_arrays[arm][metric], weights,
                                c_masks[name] & (blocks == b) & common,
                            ) * float(weights[c_masks[name] & (blocks == b) & common].sum())
                            for b in GATE_BLOCKS
                        ) / den if den else None
                    )
                    for metric in ("crps", "minutesMedianMae", "coverage_80", "minutesCoverage80")
                },
            }
        for b in BLOCKS:
            e = cohort_out["byBlock"].get(b, {}).get(name)
            if e:
                entry["eligible"][b] = e["eligible"]
        cohort_out["byCohort"][name] = entry

    # HMM unavailability breakdown on the scored blocks
    hmm_reason = np.asarray([str(x) for x in z["hmm_current_reason"]])
    hmm_basis = np.asarray([str(x) for x in z["hmm_current_forecastBasis"]])
    hmm_status = np.asarray([str(x) for x in z["hmm_current_status"]])
    unavail = scored & ~arm_usable["hmm_current"]
    reason_counter: dict[str, int] = defaultdict(int)
    basis_counter: dict[str, int] = defaultdict(int)
    status_counter: dict[str, int] = defaultdict(int)
    for i in np.flatnonzero(unavail):
        pi = label_to_pred[i]
        reason_counter[hmm_reason[pi]] += 1
        basis_counter[hmm_basis[pi]] += 1
        status_counter[hmm_status[pi]] += 1
    unavail_breakdown = {}
    for b in SCORED_BLOCKS:
        m = unavail & (blocks == b)
        unavail_breakdown[b] = {
            "unavailableCases": int(m.sum()),
            "authoritativeUnavailableCases": int((m & authoritative).sum()),
            "debutCases": int((m & c_masks["debut"]).sum()),
            "nonDebutCases": int((m & ~c_masks["debut"]).sum()),
            "trueRookieCases": int((m & c_masks["trueRookieAll"]).sum()),
            "injuryReturnCases": int((m & c_masks["injuryReturn"]).sum()),
            "roleChangeCases": int((m & (c_masks["roleExpansion"] | c_masks["roleContraction"])).sum()),
            "stableRoleCases": int((m & c_masks["stableRole"]).sum()),
        }
    other_unavail = {}
    for arm_name, mask in (
        ("debut", c_masks["debut"]),
        ("early1to5", c_masks["early1to5"]),
        ("trueRookieAll", c_masks["trueRookieAll"]),
        ("injuryReturn", c_masks["injuryReturn"]),
        ("roleExpansion", c_masks["roleExpansion"]),
        ("roleContraction", c_masks["roleContraction"]),
        ("stableRole", c_masks["stableRole"]),
        ("oneGameSpike", c_masks["oneGameSpike"]),
        ("overtimeTrigger", c_masks["overtimeTrigger"]),
        ("hotShootingTrigger", c_masks["hotShootingTrigger"]),
        ("teammateAbsenceOpening", c_masks["teammateAbsenceOpening"]),
    ):
        other_unavail[arm_name] = int((unavail & mask).sum())
    hmm_unavailable = {
        "scoredBlockUnavailableCases": int(unavail.sum()),
        "authoritativeUnavailableCases": int((unavail & authoritative).sum()),
        "nonAuthoritativeUnavailableCases": int((unavail & ~authoritative).sum()),
        "byBlock": unavail_breakdown,
        "cohortOverlapCounts": other_unavail,
        "reasonCounts": dict(sorted(reason_counter.items())),
        "forecastBasisCounts": dict(sorted(basis_counter.items())),
        "statusCounts": dict(sorted(status_counter.items())),
        "nonDebutCases": int((unavail & ~c_masks["debut"]).sum()),
        "unavailableCasesInDebutShare": float((unavail & c_masks["debut"]).sum()) / max(1, int(unavail.sum())),
        "authoritativeUnavailableInDebutShare": float((unavail & authoritative & c_masks["debut"]).sum()) / max(1, int((unavail & authoritative).sum())),
    }
    # common matched identity: equals HMM usable authoritative scored cases
    common_identity = {
        "commonMatchedScoredCases": int((scored & common).sum()),
        "hmmUsableAuthoritativeScoredCases": int((scored & authoritative & arm_usable["hmm_current"]).sum()),
        "identical": bool(np.array_equal(scored & common, scored & authoritative & arm_usable["hmm_current"])),
        "hmmUnavailableCasesExcludedFromCommon": int((scored & authoritative & ~arm_usable["hmm_current"]).sum()),
    }

    # debut identity: pooled_fixed vs online_update draws for debut cases
    print("[6/6] checking debut prior identity and writing results ...", flush=True)
    debut_rows = np.flatnonzero(c_masks["debut"] & scored)
    debut_pred = label_to_pred[debut_rows]
    pf = np.asarray(z["pooled_fixed_scoreDraws"], dtype=np.float32)[debut_pred]
    ou = np.asarray(z["online_update_scoreDraws"], dtype=np.float32)[debut_pred]
    pfm = np.asarray(z["pooled_fixed_minutesDraws"], dtype=np.float32)[debut_pred]
    oum = np.asarray(z["online_update_minutesDraws"], dtype=np.float32)[debut_pred]
    debut_identity = {
        "debutScoredCases": int(len(debut_rows)),
        "pooledFixedPresent": int(np.asarray(z["pooled_fixed_present"], dtype=bool)[debut_pred].sum()),
        "onlineUpdatePresent": int(np.asarray(z["online_update_present"], dtype=bool)[debut_pred].sum()),
        "hmmCurrentPresent": int(np.asarray(z["hmm_current_present"], dtype=bool)[debut_pred].sum()),
        "scoreDrawsIdentical": bool(np.array_equal(pf, ou)),
        "minutesDrawsIdentical": bool(np.array_equal(pfm, oum)),
    }

    # additional denominator checks for focal cohorts: distinct outcomes by arm
    focal_denom = {}
    for name in FOCAL_COHORTS:
        base_all = c_masks[name]
        base_scored = base_all & scored
        base_auth = base_scored & authoritative
        entry = {
            "allEligible": {
                "cases": int(base_scored.sum()),
                "distinctOutcomes": len({rows[i]["outcomeId"] for i in np.flatnonzero(base_scored)}),
                "authoritativeCases": int(base_auth.sum()),
                "authoritativeDistinctOutcomes": len({rows[i]["outcomeId"] for i in np.flatnonzero(base_auth)}),
            },
            "perArmAuthoritativeOutcomes": {},
            "perArmAllEligibleOutcomes": {},
        }
        for arm in ARMS:
            u = arm_usable[arm]
            # authoritative: outcome counted usable if any of its origins is usable
            tot_a = defaultdict(int); use_a = defaultdict(int)
            for i in np.flatnonzero(base_auth):
                oid = rows[i]["outcomeId"]; tot_a[oid] += 1
                if u[i]: use_a[oid] += 1
            tot_e = defaultdict(int); use_e = defaultdict(int)
            for i in np.flatnonzero(base_scored):
                oid = rows[i]["outcomeId"]; tot_e[oid] += 1
                if u[i]: use_e[oid] += 1
            entry["perArmAuthoritativeOutcomes"][arm] = {
                "outcomes": len(tot_a),
                "withAtLeastOneUsable": sum(1 for o in tot_a if use_a[o] >= 1),
                "withAllOriginsUsable": sum(1 for o in tot_a if use_a[o] == tot_a[o]),
            }
            entry["perArmAllEligibleOutcomes"][arm] = {
                "outcomes": len(tot_e),
                "withAtLeastOneUsable": sum(1 for o in tot_e if use_e[o] >= 1),
                "withAllOriginsUsable": sum(1 for o in tot_e if use_e[o] == tot_e[o]),
            }
        focal_denom[name] = entry

    results = {
        "schemaVersion": "task2-erratum-recompute-1",
        "inputs": {
            "caseLabels": {"path": str(LABELS.relative_to(ROOT)), "sha256": None},
            "predictions": {"path": str(PREDICTIONS.relative_to(ROOT)), "sha256": None},
            "scorecard": {"path": str(SCORECARD.relative_to(ROOT)), "sha256": None},
        },
        "rowCount": n,
        "denominators": denom,
        "outcomeAvailability": outcome_denom,
        "focalCohortDenominators": focal_denom,
        "rawChecks": raw_checks,
        "headlineCheck": headline_check,
        "pairedCheck": paired_check,
        "cohorts": cohort_out,
        "hmmUnavailable": hmm_unavailable,
        "commonMatchedIdentity": common_identity,
        "debutIdentity": debut_identity,
        "elapsedSeconds": round(_time.time() - t0, 3),
    }
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    (OUT_DIR / "recompute-results.json").write_text(
        json.dumps(results, indent=1, sort_keys=True, default=str) + "\n",
        encoding="utf-8",
    )
    print(f"wrote recompute-results.json in {_time.time()-t0:.1f}s")
    print(f"headline maxAbsDiff={headline_check['maxAbsDiff']:.3e} "
          f"paired maxPointDiff={paired_check['maxAbsPointDiff']:.3e} "
          f"paired maxCiDiff={paired_check['maxAbsCiDiff']:.3e} "
          f"cohortPaired maxPointDiff={cohort_out['pairedCheck']['maxAbsPointDiff']:.3e} "
          f"maxCiDiff={cohort_out['pairedCheck']['maxAbsCiDiff']:.3e}")
    print(f"common identity={common_identity}")
    print(f"hmm unavailable: scored={hmm_unavailable['scoredBlockUnavailableCases']} "
          f"auth={hmm_unavailable['authoritativeUnavailableCases']} "
          f"debutShare={hmm_unavailable['unavailableCasesInDebutShare']:.4f}/"
          f"{hmm_unavailable['authoritativeUnavailableInDebutShare']:.4f} "
          f"reasons={hmm_unavailable['reasonCounts']}")
    print(f"present mismatches={raw_checks['presentMismatches']} "
          f"usable mismatches={raw_checks['usableMismatches']} "
          f"nonfinite={raw_checks['nonFiniteRows']}")
    print(f"debut identity={debut_identity}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
