# D33b — Guard matchup adjustments against zero or invalid reference rates

**Assignment:** D33b (corrective goal D; [dispatch brief](goal-corrective-d-dispatch-brief-20261225-181422.md), roadmap [`plan/next-model-improvements.md`](../plan/next-model-improvements.md) lines 230–233; audit finding [`audit-pre-fix-final-coverage-20261225-102136.md`](audit-pre-fix-final-coverage-20261225-102136.md#matchup-adjustment-divides-by-a-valid-zero-reference-rate)).
**Status:** implementation complete in isolated track; no main source/plan edits; no candidate activation.
**Baseline:** run stamp `20261225-181422`; `fantasy_projections/subagent_work/fantasy-projections-baseline-goal-corrective-d-20261225-181422`; source tree SHA-256 `06697e766a6374be93e3655c5ffb99e4ddad8584ca7fd5cb6f9cc7c8a43f36dd`; plan SHA-256 `6cc08c85175fe881e3dec80a80f9b50f1386d06a0ad0868242137db95885d178`.
**Track:** `fantasy_projections/subagent_work/fantasy-projections-track-goal-corrective-d33b-20261225-181422`.
**Focused patch:** `implementation/goal-corrective-d33b-patch-20261226-123135.diff` (SHA-256 `f81d67edc1061285c4664e82423290b10be9bdebf5b63021c18862563ed8cefb`; 2 changed files: 1 modified source + 1 new test module).

## 1. Scope and defect fixed

**Observed before (baseline).** `context.TeamHistory.context` computed the league reference as a raw `np.mean` over prior team rows and then used `baseline["pace"]` and `baseline["def_rating"]` directly as divisors and `(bb[field] / baseline[field]) ** exponent` for `freeThrows`, `rebounds`, `steals`, `assists` and `attempts`. A valid zero event count for both teams made the league reference zero and raised `ZeroDivisionError`; a zero pace/defensive-rating reference also raised `ZeroDivisionError`; a negative opponent rate produced a complex result (`ComplexWarning: Casting complex values to real discards the imaginary part`) instead of a guarded fallback; NaN/nonfinite row values propagated NaN into every multiplier and displayed field; a missing legacy field raised `KeyError`.

**Expected/after.** A nonpositive, missing or nonfinite league reference is never used as a divisor or as a fractional-power base, and a negative/nonfinite ratio is never raised to a fractional power. A missing adjustment falls back to the neutral multiplier `1.0` and records an explicit reason (`missingAdjustments` list + `adjustmentReasons` map) while usable adjustment components remain at their normal formula values. Invalid persisted rows cannot emit NaN/inf/complex values or abort normal forecast generation. Fully valid positive-denominator rows keep the exact baseline result shape and bit-identical values.

**Reproduction probe** (synthetic in-memory contract-only rows; no real data):

```python
# /tmp/opencode/d33b-probe.py (removed after verification)
"""Synthetic contract-only D33b probe (in-memory team rows; no real data)."""
import json
from fantasy_projections.context import TeamHistory


def rows(*, opp_fta=(20.0, 24.0), opp_tov=(14.0, 16.0), opp_misses=(45.0, 42.0)):
    out = []
    for team, opponent, side in (("DEN", "LAL", 0), ("LAL", "DEN", 1)):
        for day in range(1, 6):
            out.append({
                "game": f"{team}-{day}", "date": f"2026-12-0{day}",
                "team": team, "opponent": opponent,
                "pace": 100.0 if side == 0 else 102.0,
                "off_rating": 114.0 if side == 0 else 115.0,
                "def_rating": 108.0 if side == 0 else 110.0,
                "opp_tov_per100": opp_tov[side],
                "opp_misses_per100": opp_misses[side],
                "opp_fta_per100": opp_fta[side],
            })
    return out


def show(label, rs):
    try:
        result = TeamHistory(rs).context("DEN", "LAL", "2026-12-07")
        print(label, json.dumps(result, sort_keys=True))
    except Exception as error:
        print(label, f"{type(error).__name__}: {error}")


show("control", rows())
show("zero-fta", rows(opp_fta=(0.0, 0.0)))
show("zero-tov", rows(opp_tov=(0.0, 0.0)))
show("zero-misses", rows(opp_misses=(0.0, 0.0)))
show("negative-opponent-fta", rows(opp_fta=(22.0, -10.0)))
```

Command (run from `<baseline-or-track-root>`):

```bash
OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 NUMEXPR_NUM_THREADS=2 \
PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=. \
/home/aether/Documents/fantasy/fantasy-projections/fantasy_projections/.venv/bin/python \
/tmp/opencode/d33b-probe.py
```

Before (frozen baseline):

```text
.../context.py:38: ComplexWarning: Casting complex values to real discards the imaginary part
  bound = lambda x: float(np.clip(x, .90, 1.10))
control {"assists": 1.0014707094523516, "attempts": 1.0010502861777921, "estimatedPace": 101.0, "freeThrows": 1.0102646596431586, "opponentDefensiveRating": 109.5, "opponentMissedFGPer100": 42.8, "opponentTurnoversPer100": 15.5, "rebounds": 0.9944359066526895, "sampleGames": [5, 5], "steals": 1.0105971624488983, "through": "2026-12-05", "turnovers": 1.0}
zero-fta ZeroDivisionError: division by zero
zero-tov ZeroDivisionError: division by zero
zero-misses ZeroDivisionError: division by zero
negative-opponent-fta {"assists": 1.0014707094523516, "attempts": 1.0010502861777921, "estimatedPace": 101.0, "freeThrows": 0.9, "opponentDefensiveRating": 109.5, "opponentMissedFGPer100": 42.8, "opponentTurnoversPer100": 15.5, "rebounds": 0.9944359066526895, "sampleGames": [5, 5], "steals": 1.0105971624488983, "through": "2026-12-05", "turnovers": 1.0}
```

After (track; same probe output):

```text
control {"assists": 1.0014707094523516, "attempts": 1.0010502861777921, "estimatedPace": 101.0, "freeThrows": 1.0102646596431586, "opponentDefensiveRating": 109.5, "opponentMissedFGPer100": 42.8, "opponentTurnoversPer100": 15.5, "rebounds": 0.9944359066526895, "sampleGames": [5, 5], "steals": 1.0105971624488983, "through": "2026-12-05", "turnovers": 1.0}
zero-fta {"adjustmentReasons": {"freeThrows": "league_reference_zero"}, "assists": 1.0014707094523516, "attempts": 1.0010502861777921, "estimatedPace": 101.0, "freeThrows": 1.0, "missingAdjustments": ["freeThrows"], "opponentDefensiveRating": 109.5, "opponentMissedFGPer100": 42.8, "opponentTurnoversPer100": 15.5, "rebounds": 0.9944359066526895, "sampleGames": [5, 5], "steals": 1.0105971624488983, "through": "2026-12-05", "turnovers": 1.0}
zero-tov {"adjustmentReasons": {"steals": "league_reference_zero"}, "assists": 1.0014707094523516, "attempts": 1.0010502861777921, "estimatedPace": 101.0, "freeThrows": 1.0102646596431586, "missingAdjustments": ["steals"], "opponentDefensiveRating": 109.5, "opponentMissedFGPer100": 42.8, "opponentTurnoversPer100": 0.0, "rebounds": 0.9944359066526895, "sampleGames": [5, 5], "steals": 1.0, "through": "2026-12-05", "turnovers": 1.0}
zero-misses {"adjustmentReasons": {"rebounds": "league_reference_zero"}, "assists": 1.0014707094523516, "attempts": 1.0010502861777921, "estimatedPace": 101.0, "freeThrows": 1.0102646596431586, "missingAdjustments": ["rebounds"], "opponentDefensiveRating": 109.5, "opponentMissedFGPer100": 0.0, "opponentTurnoversPer100": 15.5, "rebounds": 1.0, "sampleGames": [5, 5], "steals": 1.0105971624488983, "through": "2026-12-05", "turnovers": 1.0}
negative-opponent-fta {"adjustmentReasons": {"freeThrows": "opponent_rate_negative"}, "assists": 1.0014707094523516, "attempts": 1.0010502861777921, "estimatedPace": 101.0, "freeThrows": 1.0, "missingAdjustments": ["freeThrows"], "opponentDefensiveRating": 109.5, "opponentMissedFGPer100": 42.8, "opponentTurnoversPer100": 15.5, "rebounds": 0.9944359066526895, "sampleGames": [5, 5], "steals": 1.0105971624488983, "through": "2026-12-05", "turnovers": 1.0}
```

**Implemented.** Hardened `context.py` only:

- `TeamHistory.__init__` skips non-dict rows or rows without a usable `team` and parseable date (missing `game` defaults to `""` in the sort key); valid rows keep their original references and ordering. Date strings and date-like `.isoformat()` values normalize to comparable `YYYY-MM-DD` day text.
- Each raw field is validated before it enters any league mean or weighted team average: `pace`, `def_rating`, `off_rating` must be finite and `> 0`; `opp_tov_per100`, `opp_misses_per100`, `opp_fta_per100` must be finite and `>= 0` so verified zero event counts remain valid data. Booleans, strings, `None`, non-numeric, NaN/inf and negative values are excluded field-by-field instead of poisoning averages or raising.
- League reference means use valid observations per field; missing/nonfinite/negative/zero references are never used as divisors or fractional-power bases. Rate adjustments compute a ratio only against a positive finite reference and only raise a finite nonnegative ratio to the existing exponents (`.25`/`.35`); defensive efficiency (`attempts`, `assists`) requires a positive finite defensive-rating reference and opponent value. Displayed fields (`estimatedPace`, `opponentDefensiveRating`, `opponentTurnoversPer100`, `opponentMissedFGPer100`) are `None` rather than nonfinite when unavailable.
- Every factor that cannot be computed falls back to the neutral multiplier `1.0` and records an explicit reason. If any factor falls back, the result adds `missingAdjustments` (sorted list of multiplier names) and `adjustmentReasons` (map multiplier name to reason code). Fully valid rows keep the exact legacy result keys and values (additive fields omitted, no schema/version change).
- `model.py`, `service.py`, `replay_origin.py`, `calibration*.py`, `form_replay.py`, `ml_features.py` and all fixtures/tests other than the new module are untouched; `TeamHistory` still exposes the same `by_team`/`dates` attributes used by `closing.py` and calibration consumers.

## 2. Changed files

| Path | Change |
| --- | --- |
| `fantasy_projections/context.py` | Per-field raw-row validation before averages/shrinkage; guarded league references, ratios and fractional powers; neutral `1.0` fallback with `missingAdjustments`/`adjustmentReasons`; finite-only displayed fields; tolerant `TeamHistory` construction for malformed legacy rows (valid normal path bit-identical). |
| `fantasy_projections/test_d33b_matchup_reference_rates.py` | New focused synthetic regression module (11 tests) covering the positive control, zero-FTA/turnover/missed-FG references, zero/negative/nonfinite pace/defensive-rating references, negative opponent rates (no complex/ComplexWarning), malformed/missing legacy rows, subnormal/underflow values, forecast simulation integration and temp-SQLite persisted legacy rows through `EvidenceIndex`/`production_forecast`. |

No fixture changes and no schema/migration changes.

## 3. Implementation contract

- **Public function:** `context.TeamHistory.context(team, opponent, day)` keeps its existing return keys and adjustment formulas (`attempts`, `freeThrows`, `rebounds`, `assists`, `steals`, `turnovers` each clipped to `[0.90, 1.10]`; `estimatedPace`, `opponentDefensiveRating`, `opponentTurnoversPer100`, `opponentMissedFGPer100`, `sampleGames`, `through`). Valid positive-denominator inputs return the exact baseline dict (verified bit-identical against the frozen baseline over 50 randomized valid histories and the control fixture).
- **Field validity:** positive fields `pace`, `def_rating`, `off_rating`: finite real number `> 0`; event-rate fields `opp_tov_per100`, `opp_misses_per100`, `opp_fta_per100`: finite real number `>= 0` (zero is valid data and remains in `sampleGames`, baselines and shrinkage). Booleans, strings (including numeric strings), `None`, dicts, NaN/inf and negative values are excluded for that field; a single corrupt row field does not delete other valid fields from the same row.
- **Reference/ratio guards:** `baseline[f]` is the mean of valid reference observations (existing reference-set semantics: each team's last up-to-15 rows strictly before `day`). A missing, nonfinite, negative or zero reference never becomes a denominator or fractional-power base. A nonfinite or negative ratio is never raised to a fractional power. A missing/invalid opponent rate or defensive rating yields a neutral factor with an opponent-input reason. If pace/possessions cannot be computed, all six factors are neutral (`1.0`) with the pace reference reason.
- **Additive diagnostic fields (only when at least one factor is neutralized):**
  - `missingAdjustments`: sorted list of factor names such as `["freeThrows"]` or `["rebounds", "steals"]`.
  - `adjustmentReasons`: dict mapping each factor name to a stable lowercase reason code. Codes observed/implemented: `league_reference_zero`, `league_reference_negative`, `league_reference_nonfinite`, `league_reference_missing`, `league_reference_invalid`, `opponent_rate_missing`, `opponent_rate_negative`, `opponent_rate_zero`, `opponent_rate_nonfinite`, `opponent_rate_invalid`, `opponent_rating_missing`, `opponent_rating_negative`, `opponent_rating_nonfinite`, `opponent_rating_invalid`, `pace_input_missing`, `pace_input_zero`, `pace_input_negative`, `pace_input_invalid`, `pace_input_nonfinite`, `invalid_possessions_ratio`, `invalid_efficiency_ratio`, `negative_ratio`, `nonfinite_ratio`, `invalid_adjustment`, `nonfinite_adjustment`.
  - On a fully valid positive-denominator path both fields are absent, preserving the legacy output shape and existing consumers/digests.
- **Missing/edge semantics:** fewer than five prior rows for either team returns `None` as before; blank team/opponent or unusable day returns `None`; rows lacking usable team/date are skipped at construction. If a team's field has no valid observations, its shrunk value is `None` and the dependent factor is neutral with a reason while independent factors remain usable. Values never contain Python complex or NaN/inf; JSON serialization with `allow_nan=False` succeeds for all tested paths.
- **Schema/migration:** none added; existing snapshots/artifacts and legacy rows remain readable. No version bump.

## 4. Verification commands and results

All commands run from the track root (unless noted) with the pinned environment:

```bash
OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 NUMEXPR_NUM_THREADS=2 \
PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=. \
/home/aether/Documents/fantasy/fantasy-projections/fantasy_projections/.venv/bin/python -m unittest ...
```

- **New focused suite:** `fantasy_projections.test_d33b_matchup_reference_rates -v` → `Ran 11 tests in 0.110s — OK` (also `Ran 11 tests in 0.132s — OK` on the freshly patched `/tmp/opencode/d33b-applycheck` copy).
- **Closest existing modules / targeted consumers:**
  - `fantasy_projections.test_projections.ProjectionTest.test_team_matchup_has_strict_pregame_cutoff` + `fantasy_projections.test_c11_prefix_fit_cache -v` → `Ran 10 tests in 0.322s — OK` (strict pregame cutoff and C11 `TeamHistory` identity/cache paths).
  - `fantasy_projections.test_c10b_origin_context` + `fantasy_projections.test_ml_features -v` → `Ran 34 tests in 2.769s — OK` (origin context/replay producer and ML feature consumers of `TeamHistory.context`).
  - `fantasy_projections.test_advanced_stats` + `fantasy_projections.test_form_replay -v` → `Ran 41 tests in 7.417s — 40 OK, 1 failure` in `test_form_replay.ReplayRunnerTest.test_run_replay_short_circuits_unavailable_holdout_without_fitting` on `report["predeclaration"]["sha256Matches"]`. This is a pre-existing frozen-baseline-copy omission unrelated to D33b: `fantasy_projections/subagent_work/fantasy-projections-baseline-goal-corrective-d-20261225-181422/implementation/part-1-task-1-predeclaration-20261219-180746.md` (resolved relative to the package parent) is absent because the baseline copy contains only `implementation/{contract,fixtures,scripts}`; the main tree has the file. `test_advanced_stats` passed all 14 tests.
  - `fantasy_projections.test_form.FormModelTest.test_closing_model_and_cohort_are_strictly_pregame`, `...test_closing_fit_training_uses_only_strictly_prior_team_rows`, `...test_closing_fit_strength_uses_prior_ratings_not_mirrored_game_rows` + `fantasy_projections.test_calibration_target_labels -v` → `Ran 12 tests in 15.056s — OK` (closing/calibration consumers of `TeamHistory`).
  - `fantasy_projections.test_replay_origin.RevisionInvarianceTest.test_later_final_correction_roster_schedule_boundary_injury_role_and_artifact_leave_origin_forecast_identical` → `OK` (production forecast/evidence integration).
- **Static compile:** `PYTHONPYCACHEPREFIX=/tmp/opencode/d33b-pycache python3 -m py_compile fantasy_projections/context.py fantasy_projections/test_d33b_matchup_reference_rates.py` → exited 0 (`py_compile: OK`), cache removed.
- **Patch generation/verification:**
  - `python3 .../d-goal-tools/make_patch.py <baseline> <track> implementation/goal-corrective-d33b-patch-20261226-123135.diff` → `wrote ... (36092 bytes); 2 changed files` (`M fantasy_projections/context.py`, `A fantasy_projections/test_d33b_matchup_reference_rates.py`).
  - `sha256sum implementation/goal-corrective-d33b-patch-20261226-123135.diff` → `f81d67edc1061285c4664e82423290b10be9bdebf5b63021c18862563ed8cefb`.
  - On fresh `/tmp/opencode/d33b-applycheck` baseline copy: `git apply --check <patch>` printed nothing and exited 0; `git apply <patch>` succeeded and `diff -r` against the track printed nothing (exact match). New test module ran successfully from the patched copy. Temp copy removed.

## 5. Regression coverage

Mapped to the assignment checklist (all in `fantasy_projections/test_d33b_matchup_reference_rates.py`, synthetic contract-only fixtures):

1. **Normal positive-denominator control unchanged** — `test_normal_positive_control_unchanged_adjustments` asserts the full baseline dict (exact values for all six multipliers and diagnostics), absence of additive fields, and `json.dumps(..., allow_nan=False)`. A separate randomized check (50 valid histories) confirmed bit-identical results vs baseline during development.
2. **Zero free-throw attempts for both teams (five valid prior games each)** — `test_zero_free_throw_reference_is_neutral_with_reason`: `freeThrows == 1.0`, `missingAdjustments == ["freeThrows"]`, reason `league_reference_zero`; `attempts`, `assists`, `rebounds`, `steals`, `turnovers`, pace/opponent diagnostics unchanged from control.
3. **Zero turnovers** — `test_zero_turnover_reference_is_neutral_with_reason`: `steals == 1.0`, reason `league_reference_zero`, `opponentTurnoversPer100 == 0.0`, all other components unchanged.
4. **Zero missed field goals** — `test_zero_missed_field_goal_reference_is_neutral_with_reason`: `rebounds == 1.0`, reason `league_reference_zero`, `opponentMissedFGPer100 == 0.0`, all other components unchanged.
5. **Nonpositive/nonfinite league references never divisors** — `test_zero_and_negative_pace_or_def_rating_references_never_divide` (zero/negative pace → no `ZeroDivisionError`, `estimatedPace is None`, all six neutral with reasons; zero defensive rating → `attempts`/`assists` neutral with `league_reference_zero` while independent factors remain).
6. **NaN/inf/-inf handling** — `test_nonfinite_values_cannot_emit_nan_or_inf`: all-NaN/inf/-inf references produce neutral factors with `league_reference_nonfinite` and no NaN/inf outputs; a single corrupt row is ignored field-wise while remaining valid rows keep usable adjustments; JSON-safe.
7. **Negative rates / negative fractional-power guard** — `test_negative_opponent_rates_never_form_negative_fractional_power`: negative opponent FTA (previously complex/`ComplexWarning`) now gives neutral `freeThrows` with `opponent_rate_negative` under `warnings.simplefilter("error")`; negative opponent defensive rating neutralizes `attempts`/`assists`; all-negative rate references give `league_reference_negative`; finite JSON.
8. **Missing/malformed/retained legacy rows** — `test_missing_malformed_and_retained_legacy_rows`: legacy rows missing `opp_fta_per100` and unused `off_rating` still compute all other components with `freeThrows == 1.0` / `league_reference_missing`; `None`/string/Boolean/dict field values neutralized with explicit reference reason; malformed identity/date rows and non-dict rows skipped; insufficient prior history, blank team/day return `None`.
9. **Underflow/subnormal values** — `test_underflow_and_subnormal_rates_stay_finite`: `5e-324`, `1e-300`, `1e-12` league rates and tiny pace produce finite values within the bound/no exceptions, JSON-safe.
10. **Forecast simulation consumer** — `test_context_feeds_forecast_simulation_with_finite_draws`: zero-FTA context (neutral `freeThrows`) passed to `model.samples(..., mode="quarter", matchup=context, count_stats=("ast",))` yields 64 finite lines with expected keys.
11. **Persisted rows + public forecast path** — `test_persisted_invalid_team_rows_through_production_forecast`: temporary SQLite DB with finite negative legacy team rows saved through `service._save_team_games`; `EvidenceIndex` → `evidence` → `production_forecast` returns `trace["context"] == "applied"`, finite matched output/draws, JSON-safe matchup output, and reasons for all invalid factors; replacing persisted rows with verified zero FTA returns neutral `freeThrows` with `league_reference_zero`. Temp DB under `/tmp/opencode/d33b-int-*` auto-removed.

## 6. Limitations, handoff and merge instructions

- **Dependencies and integration order.** D33b is implemented from the frozen baseline against the documented contract; D33 raw team/box validation and D34 team duplicate resolution are separate parallel assignments and are not present in this track. Recommended order per roadmap merge instructions: merge D33b independently (it only edits `context.py` plus its new tests), then rerun matchup generation against D33/D34's accepted, disputed and legacy team fixtures before integrating D31/D32 completeness. In particular, after D33/D34 land, run their archived-team fixture through `TeamHistory.context` to confirm valid zero counts stay valid while disputed/invalid rows are rejected or neutralized as contracted; this track validated equivalent synthetic archive-shaped rows (including valid zeros, missing fields and finite-negative persisted legacy rows) because D33's fixture is not in the frozen baseline.
- **Shared-file collisions.** `context.py` is owned by D33b per the roadmap; no other assignment's code was modified. Consumers (`model.py`, `service.py`, `replay_origin.py`, `calibration*.py`, `form_replay.py`, `ml_features.py`, `closing.py`) were audited read-only: they read fixed existing keys, and the additive `missingAdjustments`/`adjustmentReasons` keys appear only when a fallback occurs, so normal forecast outputs/digests are unchanged. `calibration_origin` stores the whole context dict under `matchup` in its case context; additive keys there are diagnostics only and are JSON-safe. `replay_origin.consumed_team_rows_identity`/`TeamHistory` identity for valid rows is unchanged because original row references/order are preserved; malformed rows missing team/date are now skipped at construction instead of crashing.
- **Coordinator checks.** Run the full suite after merge; rerun `test_d33b_matchup_reference_rates`, the D33/D34 team fixtures through matchup generation, `test_c10b_origin_context`, `test_ml_features`, closing/calibration consumer tests, and JSON/API serialization of snapshots/research exports with invalid legacy team rows present. Confirm no generator changed on valid positive data (expected: exact unchanged numeric adjustments and no new keys).
- **Portable reproduction command** (from integrated source root, pinned Python/PYTHONPATH):
  ```bash
  OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 NUMEXPR_NUM_THREADS=2 \
  PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=. \
  /home/aether/Documents/fantasy/fantasy-projections/fantasy_projections/.venv/bin/python \
  -m unittest fantasy_projections.test_d33b_matchup_reference_rates -v
  ```
  Or reproduce the probe inline from §1: expect no exception, `zero-fta.freeThrows == 1.0`, `missingAdjustments == ["freeThrows"]`, `adjustmentReasons["freeThrows"] == "league_reference_zero"`, other components equal to the control values.
- **Unresolved limitations / missing real-data verification.** All verification is synthetic/contract-only; no network or real-data run was possible or required. D33's archived-team fixture is not in this frozen baseline; validation against it is a post-merge coordinator check. `model.forecast`'s public `matchup` output still copies its existing fixed key set (no reason fields there) because D33b owns `context.py` only; callers needing the explicit reason read it from `TeamHistory.context`/diagnostic context dicts. When all identity/date rows for a team are malformed, `context` returns `None` (matchup unavailable) rather than a synthetic context. Rows with partially invalid fields retain their game count (`sampleGames`) and valid fields; invalid fields contribute no observations.

Only this report and the focused patch were written in main `implementation/`; no main source, plan, DB, backup, frozen baseline, other-track or `d-goal-tools` edits were made. Temporary scratch paths `/tmp/opencode/d33b-*` were removed after verification.
