#!/usr/bin/env python3
"""Regenerate the deterministic Part II.4 dispersion fixtures.

Run from the repository root::

    PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 \
        model/.venv/bin/python \
        model/fixtures/prospective-2027/dispersion/build_fixtures.py

The fixtures are small, fully deterministic golden inputs for
``tests/test_challenger_dispersion.py``:

* ``cases.json``            – synthetic case/feature bundles with expected
  lead / role-uncertainty / history-depth strata and cells.
* ``transform-example.json`` – one synthetic 320-draw base case, its compact
  profile and golden transformed draws for the Task 2 default transform and a
  custom exposure-bound variant.
* ``fit-example.json``      – synthetic earlier-fold grid metrics with golden
  pooled / per-cell / shrinkage fit output.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[4]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from model import challenger_dispersion as cd  # noqa: E402
from model import online_role_eval as oe  # noqa: E402

OUT = Path(__file__).resolve().parent


def write_json(name: str, payload: dict) -> None:
    path = OUT / name
    path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n",
                    encoding="utf-8")
    print(f"wrote {path} ({path.stat().st_size} bytes)")


def build_cases() -> dict:
    cases = [
        {
            "label": "near_tip_low_uncertainty_deep_history",
            "case": {"leadHours": 36.0, "leadOffsetDays": 1,
                     "overtimeTrigger": False},
            "features": {
                "hmm_predictive_p10": 25.0, "hmm_predictive_p50": 32.0,
                "hmm_predictive_p90": 39.0,
                "hmm_state_reduced": 0.08, "hmm_state_typical": 0.84,
                "hmm_state_expanded": 0.08,
                "history_played_count": 80.0, "hist_games_l3": 3.0,
                "hist_games_l8": 8.0, "hist_games_l20": 20.0,
                "rest_days_gap": 3.0, "quarter_ot_game_rate": 0.08,
                "quarter_ot_minutes_mean": 0.4,
                "forecast_lead_hours": None,
            },
        },
        {
            "label": "mid_lead_high_uncertainty_medium_history",
            "case": {"leadHours": 84.0, "leadOffsetDays": 3,
                     "overtimeTrigger": True},
            "features": {
                "hmm_predictive_p10": 8.0, "hmm_predictive_p50": 18.0,
                "hmm_predictive_p90": 28.0,
                "hmm_state_reduced": 0.30, "hmm_state_typical": 0.35,
                "hmm_state_expanded": 0.35,
                "history_played_count": 35.0, "hist_games_l3": 3.0,
                "hist_games_l8": 8.0, "hist_games_l20": 20.0,
                "rest_days_gap": 5.0, "quarter_ot_game_rate": 0.12,
                "quarter_ot_minutes_mean": 0.7,
                "forecast_lead_hours": None,
            },
        },
        {
            "label": "far_lead_mid_uncertainty_thin_history",
            "case": {"leadHours": 180.0, "leadOffsetDays": 7,
                     "overtimeTrigger": False},
            "features": {
                "hmm_predictive_p10": 12.0, "hmm_predictive_p50": 20.0,
                "hmm_predictive_p90": 30.0,
                "hmm_state_reduced": 0.10, "hmm_state_typical": 0.70,
                "hmm_state_expanded": 0.20,
                "history_played_count": 8.0, "hist_games_l3": 3.0,
                "hist_games_l8": 6.0, "hist_games_l20": 8.0,
                "rest_days_gap": 8.0, "quarter_ot_game_rate": 0.0,
                "quarter_ot_minutes_mean": 0.0,
                "forecast_lead_hours": None,
            },
        },
        {
            "label": "near_tip_state_entropy_fallback_history_window_fallback",
            "case": {"leadHours": 30.0, "leadOffsetDays": 1,
                     "overtimeTrigger": False},
            "features": {
                "hmm_predictive_p10": None, "hmm_predictive_p50": None,
                "hmm_predictive_p90": None,
                "hmm_state_reduced": 0.50, "hmm_state_typical": 0.30,
                "hmm_state_expanded": 0.20,
                "history_played_count": None, "hist_games_l3": 3.0,
                "hist_games_l8": 6.0, "hist_games_l20": None,
                "rest_days_gap": None, "quarter_ot_game_rate": 0.0,
                "quarter_ot_minutes_mean": 0.0,
                "forecast_lead_hours": None,
            },
        },
        {
            "label": "forecast_lead_feature_fallback",
            "case": {"leadOffsetDays": 3, "overtimeTrigger": False},
            "features": {
                "hmm_predictive_p10": 20.0, "hmm_predictive_p50": 28.0,
                "hmm_predictive_p90": 36.0,
                "hmm_state_reduced": 0.10, "hmm_state_typical": 0.80,
                "hmm_state_expanded": 0.10,
                "history_played_count": 60.0, "hist_games_l3": 3.0,
                "hist_games_l8": 8.0, "hist_games_l20": 20.0,
                "rest_days_gap": 4.0, "quarter_ot_game_rate": 0.0,
                "quarter_ot_minutes_mean": 0.0,
                "forecast_lead_hours": 77.5,
            },
        },
        {
            "label": "lead_offset_days_fallback_hist_games_l20",
            "case": {"leadOffsetDays": 7, "overtimeTrigger": False},
            "features": {
                "hmm_predictive_p10": 10.0, "hmm_predictive_p50": 20.0,
                "hmm_predictive_p90": 32.0,
                "hmm_state_reduced": 0.20, "hmm_state_typical": 0.50,
                "hmm_state_expanded": 0.30,
                "history_played_count": None, "hist_games_l3": 3.0,
                "hist_games_l8": 8.0, "hist_games_l20": 12.0,
                "rest_days_gap": 10.0, "quarter_ot_game_rate": 0.0,
                "quarter_ot_minutes_mean": 0.0,
                "forecast_lead_hours": None,
            },
        },
        {
            "label": "missing_role_features_pooled_fallback",
            "case": {"leadHours": 38.0, "leadOffsetDays": 1,
                     "overtimeTrigger": False},
            "features": {
                "hmm_predictive_p10": None, "hmm_predictive_p50": None,
                "hmm_predictive_p90": None,
                "hmm_state_reduced": None, "hmm_state_typical": None,
                "hmm_state_expanded": None,
                "history_played_count": 20.0, "hist_games_l3": 3.0,
                "hist_games_l8": 8.0, "hist_games_l20": 20.0,
                "rest_days_gap": 2.0, "quarter_ot_game_rate": 0.0,
                "quarter_ot_minutes_mean": 0.0,
                "forecast_lead_hours": None,
            },
        },
        {
            "label": "near_tip_long_rest_gap_return",
            "case": {"leadHours": 31.0, "leadOffsetDays": 1,
                     "overtimeTrigger": True},
            "features": {
                "hmm_predictive_p10": 26.0, "hmm_predictive_p50": 32.0,
                "hmm_predictive_p90": 38.0,
                "hmm_state_reduced": 0.05, "hmm_state_typical": 0.90,
                "hmm_state_expanded": 0.05,
                "history_played_count": 70.0, "hist_games_l3": 3.0,
                "hist_games_l8": 8.0, "hist_games_l20": 20.0,
                "rest_days_gap": 9.0, "quarter_ot_game_rate": 0.0,
                "quarter_ot_minutes_mean": 0.0,
                "forecast_lead_hours": None,
            },
        },
    ]
    for item in cases:
        strata = cd.strata_for(item["case"], item["features"])
        item["expected"] = strata
    return {
        "schemaVersion": "prospective-2027-dispersion-cases-1",
        "description": (
            "Synthetic case/feature bundles for the Part II.4 strata contract: "
            "actual forecast lead from leadHours (with forecast_lead_hours and "
            "leadOffsetDays fallbacks), role uncertainty from hmm_predictive_* "
            "(with hmm_state_* entropy fallback) and verified history depth from "
            "history_played_count (with hist_games_* fallbacks).  rest_days_gap "
            "is recorded separately to distinguish forecast lead from days "
            "between a player's games."),
        "cases": cases,
    }


def _synthetic_profile() -> dict:
    return cd.compact_profile({
        "rates": np.asarray([
            [0.80, 0.35, 0.25],
            [0.85, 0.30, 0.22],
            [0.90, 0.38, 0.28],
            [0.70, 0.28, 0.20],
            [0.65, 0.25, 0.18],
        ]),
        "conversion": np.asarray([
            [0.50, 0.34, 0.80],
            [0.48, 0.33, 0.78],
            [0.52, 0.35, 0.82],
            [0.47, 0.32, 0.79],
            [0.49, 0.33, 0.80],
        ]),
        "countParameters": {
            "oreb": (2.0, 40.0), "dreb": (3.0, 14.0), "ast": (2.5, 16.0),
            "stl": (1.2, 30.0), "blk": (1.0, 35.0), "tov": (2.0, 20.0),
        },
    })


def _synthetic_base_minutes() -> np.ndarray:
    rng = np.random.default_rng(20261230)
    values = rng.normal(28.0, 9.0, size=oe.DRAW_COUNT)
    return np.clip(np.round(values, 4), 2.0, 46.0)


def _synthetic_base_lines(base_minutes: np.ndarray) -> list[dict]:
    lines = []
    for value in base_minutes:
        minutes = float(value)
        fga = int(round(minutes * 0.82))
        fg3a = min(fga, int(round(minutes * 0.24)))
        fgm = min(fga, int(round(fga * 0.46)))
        fg3m = min(fg3a, fgm, int(round(fgm * 0.34)))
        fta = int(round(minutes * 0.24))
        ftm = min(fta, int(round(fta * 0.80)))
        pts = 2 * (fgm - fg3m) + 3 * fg3m + ftm
        lines.append({
            "fgm": fgm, "fga": fga, "fg3m": fg3m, "fg3a": fg3a,
            "ftm": ftm, "fta": fta,
            "oreb": int(round(minutes * 0.05)),
            "dreb": int(round(minutes * 0.15)),
            "ast": int(round(minutes * 0.12)),
            "stl": int(round(minutes * 0.04)),
            "blk": int(round(minutes * 0.03)),
            "tov": int(round(minutes * 0.08)),
            "pf": int(round(minutes * 0.08)), "tf": 0, "ff": 0,
            "pts": pts, "min": round(minutes, 3),
        })
    return lines


def _transform_payload(base_lines, base_minutes, base_scores, profile, *,
                       factor: float, bounds, center=None) -> dict:
    result = cd.transform_draws(
        base_lines, base_minutes, cd.profile_from_json(profile), factor,
        seed=int(123456), bounds=bounds, center=center,
        base_scores=base_scores)
    expected = {
        "factor": result["factor"],
        "center": result["center"],
        "baseMedian": result["baseMedian"],
        "newMedian": result["newMedian"],
        "medianShift": result["medianShift"],
        "absMedianShift": result["absMedianShift"],
        "baseMin": result["baseMin"],
        "baseMax": result["baseMax"],
        "newMin": result["newMin"],
        "newMax": result["newMax"],
        "baseRange": result["baseRange"],
        "zeroDispersion": result["zeroDispersion"],
        "lowerBoundDraws": result["lowerBoundDraws"],
        "upperBoundDraws": result["upperBoundDraws"],
        "lowerClippedDraws": result["lowerClippedDraws"],
        "upperClippedDraws": result["upperClippedDraws"],
        "baseLowerBoundDraws": result["baseLowerBoundDraws"],
        "baseUpperBoundDraws": result["baseUpperBoundDraws"],
        "resimulated": result["resimulated"],
        "bounds": result["bounds"],
        "drawCount": result["drawCount"],
        "minutes": [float(v) for v in result["minutes"]],
        "scores": [float(v) for v in result["scores"]],
        "lines": [{key: (float(value) if key == "min" else int(value))
                   for key, value in line.items()} for line in result["lines"]],
        "rescoreMaxAbsDiff": float(np.max(np.abs(
            cd.rescore_lines(result["lines"]) - result["scores"]))),
    }
    return expected


def build_transform_example() -> dict:
    profile = _synthetic_profile()
    base_minutes = _synthetic_base_minutes()
    base_lines = _synthetic_base_lines(base_minutes)
    base_scores = oe.fast_score_lines(base_lines, oe.PRIMARY_WEIGHTS)
    payload = {
        "schemaVersion": "prospective-2027-dispersion-transform-1",
        "description": (
            "Synthetic 320-draw base case for the symmetric dispersion "
            "transform.  'task2_default_1p5' must match "
            "model.online_role_eval.dispersion_lines exactly; "
            "'narrow_0p6' leaves the median at the issued center; "
            "'custom_bounds_2p0' exercises exposure bounds (0.0, 60.0) where "
            "the lower bound no longer floors draws at 0.5."),
        "seed": 123456,
        "profile": profile,
        "base": {
            "baseMinutes": [float(v) for v in base_minutes],
            "baseLines": base_lines,
            "baseScores": [float(v) for v in base_scores],
        },
        "cases": {
            "task2_default_1p5": _transform_payload(
                base_lines, base_minutes, base_scores, profile,
                factor=1.5, bounds=(0.5, 58.0)),
            "narrow_0p6": _transform_payload(
                base_lines, base_minutes, base_scores, profile,
                factor=0.6, bounds=(0.5, 58.0)),
            "custom_bounds_2p0": _transform_payload(
                base_lines, base_minutes, base_scores, profile,
                factor=2.0, bounds=(0.0, 60.0)),
        },
    }
    return payload


def build_fit_example() -> dict:
    """Synthetic earlier-fold grid metrics with known optimum structure."""
    d_grid = np.asarray(cd.DEFAULT_D_GRID, dtype=np.float64)
    cell_a = "near|low|deep"
    cell_b = "far|high|thin"
    cell_rest_a = "short|low|deep"
    cell_rest_b = "long|high|thin"
    records = []

    def metrics_row(d_star: float, scale: float, *, flat: bool = False) -> dict:
        if flat:
            return {
                "fptsCrps": np.full(len(d_grid), 3.0),
                "minutesCrps": np.full(len(d_grid), 4.0),
                "meanBrier": np.full(len(d_grid), 0.11),
            }
        delta = d_grid - d_star
        return {
            "fptsCrps": 3.0 + scale * 0.55 * delta * delta,
            "minutesCrps": 4.0 + scale * 0.45 * delta * delta,
            "meanBrier": 0.11 + 0.01 * delta * delta,
        }

    def add(caseKey, playerGameKey, targetDate, cell, restCell, d_star,
            weight=1.0 / 3.0, flat=False, scale=4.0):
        row = metrics_row(d_star, scale, flat=flat)
        records.append({
            "caseKey": caseKey, "playerGameKey": playerGameKey,
            "targetDate": targetDate, "weight": weight,
            "zeroDispersion": bool(flat),
            "cell": cell, "restCell": restCell,
            "gridMetrics": {name: [float(v) for v in values]
                            for name, values in row.items()},
        })

    # Fold A (2026-03-20..2026-03-24) raw cell optima are noisy: cell A
    # averages d ~ 1.66, cell B ~ 1.09.
    fold_a_cell_a = (1.55, 1.60, 1.65, 1.70, 1.70, 1.75)
    for index, d_star in enumerate(fold_a_cell_a):
        add(f"foldA|A|{index}", f"pgA{index}", "2026-03-21", cell_a, cell_rest_a,
            d_star=d_star)
    for index, d_star in enumerate((1.00, 1.05, 1.10, 1.20)):
        add(f"foldA|B|{index}", f"pgB{index}", "2026-03-23", cell_b, cell_rest_b,
            d_star=d_star)
    # Zero-dispersion record: no information about d, must be excluded.
    add("foldA|zero|0", "pgZero", "2026-03-22", cell_a, cell_rest_a,
        d_star=1.65, flat=True)
    # Fold B (2026-03-25..2026-03-29): residuals shifted part-way from the
    # noisy fold-A cell optima (1.66 / 1.09) toward the pooled fold-A factor
    # (~1.45), so partial pooling with 0 < k < infinity is selected
    # out-of-fold on fold B (fully pooled is too strong at k = 1600).
    for index in range(5):
        add(f"foldB|A|{index}", f"pgC{index}", "2026-03-26", cell_a, cell_rest_a,
            d_star=1.52)
    for index in range(4):
        add(f"foldB|B|{index}", f"pgD{index}", "2026-03-28", cell_b, cell_rest_b,
            d_star=1.32)
    add("foldB|unsupported|0", "pgU", "2026-03-27", "mid|mid|medium",
        "medium|mid|medium", d_star=1.45, weight=1.0 / 3.0)
    params = cd.fit_dispersion(
        records, d_grid=d_grid, fold_split_date="2026-03-24",
        cell_field="cell")
    rest_params = cd.fit_dispersion(
        records, d_grid=d_grid, fold_split_date="2026-03-24",
        cell_field="restCell")
    expected = {
        "dGrid": [float(d) for d in d_grid],
        "foldSplitDate": "2026-03-24",
        "selectedShrinkageK": params["selectedShrinkageK"],
        "pooledFactor": params["pooledFactor"],
        "pooledFactorFoldA": params["pooledFactorFoldA"],
        "pooledFactorFoldB": params["pooledFactorFoldB"],
        "cellFactors": params["cellFactors"],
        "oof": params["oof"],
        "fit": params["fit"],
        "rawCellSelectionFoldA": params["rawCellSelectionFoldA"],
        "restGap": {
            "pooledFactor": rest_params["pooledFactor"],
            "selectedShrinkageK": rest_params["selectedShrinkageK"],
            "cellFactors": rest_params["cellFactors"],
        },
    }
    return {
        "schemaVersion": "prospective-2027-dispersion-fit-1",
        "description": (
            "Synthetic out-of-fold grid metrics.  Cell 'near|low|deep' prefers "
            "d~1.65 and 'far|high|thin' prefers d~1.10.  A zero-dispersion "
            "record must be excluded from learning.  Fold B carries an "
            "unsupported cell that must fall back to the pooled factor.  "
            "Shrinkage k is selected on fold B using fold-A factors only."),
        "records": records,
        "expected": expected,
    }


def main() -> int:
    write_json("cases.json", build_cases())
    write_json("transform-example.json", build_transform_example())
    write_json("fit-example.json", build_fit_example())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
