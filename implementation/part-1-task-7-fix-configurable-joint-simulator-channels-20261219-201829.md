# Part I Task 7 — Fix configurable joint-simulator channel selection

**Report date (UTC):** 2026-12-19 20:18:29  
**Track workspace:** `/home/aether/Documents/fantasy/fantasy-projections-track-p1-t7-20261219-173500`  
**Plan:** Part I task 7 in `plan/next-model-improvements.md` (plan left untouched; task not marked complete)

## Outcome

`joint.rank_reorder_lines` now treats the five stat channels (`pts`, `reb`, `ast`, `stl`, `blk`) as optional members of any non-empty duplicate-free subset, and exposes minutes (`min`) as an optional seventh reorder channel. Valid lines with `channels=("pts", "ast")` now complete without `KeyError: 'reb'`, validate every output line, preserve selected marginals, and leave unselected components untouched.

All implementation and regression work is complete. The existing joint replay was rerun on a temporary copy of the track database and still fails every promotion gate; the candidate remains inactive (`DEFAULT_ENABLED = False`) and the default forecast is unchanged. **One integration blocker remains:** this track copy has no task 5 corrected artifact-selection hook in `joint_validation.py`, so the replay rerun uses the existing latest-validation-artifact provenance and is not a corrected-harness gate result. The integrator must rerun the joint replay with task 5's corrected harness before any promotion decision.

## Scope and provenance

- Work was confined to the track workspace and `/tmp/opencode/p1-t7-*` temporary files.
- Frozen baseline `/tmp/fantasy-projections-merge-20261219-173500/baseline` was read only for diffs and pre-edit comparisons.
- Default model version remains `quarter-role-closing-6`; `joint.VERSION` remains `"joint-rank-reorder-1"`.
- Track database `data/player-projections.sqlite3` was not modified. SHA-256 before and after:
  `c4e07da2315916bfa9169c382cbb3a67411bc08c8cdb41103fc13c65f0c4571e`
- Replay and real-profile probes used temporary SQLite copies under `/tmp/opencode/p1-t7-work/`; all `/tmp/opencode/p1-t7-*` artifacts were removed after verification.
- `plan/next-model-improvements.md` is byte-identical to the frozen baseline.

## Finding reproduced

Before edits, calling `joint.rank_reorder_lines` with valid reconciled lines and `channels=("pts", "ast")` raised `KeyError: 'reb'`. The function built rank arrays only for selected channels but then unconditionally indexed `orders["reb"]` for the rebound block. It also unconditionally reordered minutes, required the `pts` channel even though the task called for configurable subsets, and validated channels/donors only after consuming donor RNG draws.

## Files changed

| File | Change |
| --- | --- |
| `fantasy_projections/joint.py` | Configurable optional channels and minutes; pre-sampling channel/donor validation; `JointConfigError`, `JointDonorError`, `normalize_channels`, `validate_donor_profile`, `blend_count`; stricter full-line validation; robust donor weight validation/normalization; deterministic blend/tie handling; additive enabled metadata fields. |
| `fantasy_projections/model.py` | Pre-sampling joint config/channel/weight validation; donor fallback to disabled-identical draws; realized effective mode/blend/mixture-share diagnostics; passes effective channels to `rank_reorder_lines`; guard for zero empirical draws in `samples` so disabled/fallback paths do not require a donor probability draw when `n_history == 0`. |
| `fantasy_projections/test_projections.py` | Added `JointChannelSelectionTest` (5 test methods) covering channel reproduction, subsets, optional minutes, validation order, donor fallback, ties, zeros, low minutes, blends, empirical mixes, diagnostics, and disabled parity. |
| `README.md` | Documented optional channel/subset semantics, default full set, minutes behavior, validation/fallback errors, realized diagnostics, and that marginal preservation is measured before subsequent score-CDF calibration. |
| `fantasy_projections/openapi.json` | Documented additive enabled `jointSimulator` fields (`minutesReordered`, `mixtureShare`, `requestedMode`, `configuredBlendWeight`), canonical `channels` semantics, and new joint reason codes. |

`fantasy_projections/joint_validation.py` was not changed.

## Design decisions and semantics

### Channel selection and validation

- Supported reorder channels are the five stat channels `pts`, `reb`, `ast`, `stl`, `blk` plus the optional seventh channel `min`.
- `rank_reorder_lines(..., channels=REORDER_CHANNELS, reorder_minutes=None)`:
  - defaults to the full original candidate set including `min`;
  - accepts any non-empty, duplicate-free subset of the six channels;
  - accepts `reorder_minutes=True` to add `min` or `reorder_minutes=False` to remove it;
  - rejects a string/bytes channel value, non-iterable, empty list, duplicate names, non-string names, unsupported names, non-boolean `reorder_minutes`, and a selection that becomes empty after removing minutes (for example `channels=("min",), reorder_minutes=False`);
  - raises `JointConfigError`, a `ValueError` subclass, before donor validation or RNG consumption.
- `forecast` performs the same validation before `structured_lines`/sampling; `joint_config` must be a mapping, `True`, `False`, or `None`. Invalid mode, fractional `blendWeight` with `mode: "joint"`, non-finite/out-of-range weights, invalid channels, or non-boolean `reorderMinutes` raise `ValueError` before sampling.
- Disabled mode (`enabled: false` or default) bypasses channel validation and keeps prior metadata keys and JSON unchanged.

### Reordering behavior and minutes

- Only selected channels are reordered. Unselected components remain attached to the same draw.
- Selecting `pts` permutes the whole shooting block `(fgm, fga, fg3m, fg3a, ftm, fta)` as one unit and recomputes `pts` from the moved shooting block.
- Selecting `reb` permutes `(oreb, dreb)` pairs as one unit and writes the recomputed total `reb = oreb + dreb`.
- `ast`, `stl`, `blk`, and `min` are permuted as independent scalar blocks using donor ranks.
- Input lines are copied; the caller's input list/dicts are not mutated. If a structured input line lacks the derived `reb` field (real `structured_lines` output does), the output copy receives `reb = oreb + dreb` before validation. Unselected `oreb`/`dreb` values are not changed.
- Minutes are optional: when `min` is selected, minutes are a separate whole block assigned by donor minutes rank alongside the selected stat blocks and are correlated with them only through the donor rank copula. When `min` is omitted, each draw keeps its original minutes, and the RNG/order sequence for selected stat blocks does not consume a minutes rank draw. This is documented in the module docstring and README.

### Validation and donor handling

- `validate_line` now requires all full-line fields including `pts` and `reb`; requires finite nonnegative values; enforces integer counts (`min` may be fractional); enforces `fgm <= fga`, `fg3m <= fga`, `fg3m <= fgm`, `ftm <= fta`; enforces the points shooting identity and `reb == oreb + dreb`; and preserves scoring/bonus identity checks through `model.score`/`events`.
- Donor validation runs before any random draw is consumed:
  - profile must be a mapping with non-empty row sequence and weights;
  - each donor row must be a mapping;
  - weights must be one-dimensional, finite, nonnegative, length-matched, with a positive finite total; extreme finite weights are scaled safely for normalization;
  - only fields needed by selected channels are required: `pts` may derive from `(fgm, fg3m, ftm)`, `reb` may derive from `(oreb, dreb)` or use raw `reb`, and `min` may be fractional; selected count fields must be nonnegative integers; booleans are rejected.
  - failures raise `JointDonorError` (a `ValueError` subclass) before RNG state changes.
- `forecast` pre-validates the selected donor profile. A donor failure falls back to the disabled-identical draw path with reason `JOINT_DONOR_HISTORY_UNAVAILABLE` and adds that reason code; metadata reports `appliedToProjection: false`, `mode: null`, and `mixtureShare: 0.0`.

### Blend and forecast diagnostics

- `joint.blend_lines` keeps whole draws from one component and validates length/weight; `joint.blend_count` validates finite weights in `[0, 1]` and keeps baseline Python `round` (banker's rounding) behavior for backward compatibility.
- Forecast behavior for enabled configurations:
  - `mode: "joint"` uses all structured draws reordered and rejects a provided fractional `blendWeight` (1.0 or omitted is accepted).
  - `mode: "blend"` defaults to weight `0.5`; `0` yields `JOINT_WEIGHT_ZERO` and disabled-identical draws; a non-zero weight that rounds to zero whole joint draws (for example `n=1`, weight `0.5`) yields `JOINT_BLEND_ZERO_DRAWS` and disabled-identical draws; a realized all-joint blend (`weight=1` or rounded count equals structured count) reports effective `mode: "joint"`.
  - Empirical-only structured count (`historicalWeight >= 1`) yields `JOINT_EMPIRICAL_ONLY`; when structured draws remain, `mixtureShare` accounts for the empirical portion and whole-draw rounding. `mixtureShare` is the realized simulated-draw joint share before any later score-CDF resampling; score calibration remains a separate downstream step.
  - Enabled metadata reports effective `channels` in canonical order, `minutesReordered`, effective `mode`/`blendWeight`, realized `mixtureShare`, `requestedMode`, and `configuredBlendWeight`. Disabled metadata keeps the original 13-key schema exactly.
- In `model.samples`, `picks` are only drawn when `n_history > 0`. This preserves valid zero-history behavior/RNG state and allows disabled/fallback comparison when a donor profile is unusable but no empirical history is requested. Baseline parity for valid inputs was verified below.

## Verification evidence

### Required audit cases and test coverage

`JointChannelSelectionTest` covers:

- reproduced `channels=("pts", "ast")` case with valid reconciled lines;
- unselected component equality per draw and input immutability;
- shooting/rebound block coherence, `pts`/`reb` recomputation, and score plus stacked bonus identities;
- full default channel set including minutes; omission of rebounds/minutes; minutes-only; `reorder_minutes` add/remove forms;
- real `structured_lines` output lacking raw `reb`;
- unknown, duplicate (`("pts", "pts")`), empty, string, non-string, `None`, and contradictory `("min",)` + `reorder_minutes=False` channel configurations rejected before RNG state changes;
- invalid donor profiles/weights/missing selected fields rejected before RNG state changes, while unselected donor fields and selected-only donor rows are accepted;
- one draw; identical donor ranks; zero steals/blocks; low-minute draws (`0.0`, `0.5`, `1.0`, `2.0`);
- empirical-only mix, `blendWeight` `0`/`0.5`/`1`, small-`n` rounding, blend-zero fallback, and mixed empirical/blend/joint diagnostics;
- invalid forecast config rejection before structured sampling; donor fallback draws equal disabled draws; real-profile diagnostics fields;
- disabled candidate JSON/`_draws` parity, exact legacy metadata key set, and unchanged default `DEFAULT_ENABLED = False`.

### Commands and results

- Targeted: `python3 -m unittest fantasy_projections.test_projections.JointChannelSelectionTest -v` → **5 tests OK** (0.040s).
- Full suite: `python3 -m unittest fantasy_projections.test_form fantasy_projections.test_projections -q` → **123 tests OK** (baseline had 118; 5 new tests).
- Compile/JSON/schema: `python3 -m py_compile fantasy_projections/*.py` succeeded; `python3 -m json.tool fantasy_projections/openapi.json` succeeded; OpenAPI load reports `openapi 3.1.0`, 10 paths, 16 schemas.
- Pre/post baseline capture parity:
  - pre-edit baseline JSON SHA-256 `5fc99b997aaf57fb2c5297c65d43be503bdc2a1e298cbbdcc4779ef5ceeaaaa3`; post-edit capture SHA-256 `ed6d8a51313bf9f30697f2860aef2bed7005a5e494e076eaf044cbdb0e4b343c`;
  - `default`, `disabled`, `default_empirical`, and `count_only` forecasts are full-JSON byte-equal to the pre-edit baseline;
  - `joint_full` and `blend_half` have identical `_draws`, `projectedFpts`, and `statsIfPlays`; metadata changes are limited to intended additive diagnostics and canonical `channels` (full enabled selection now explicitly includes `min` while preserving the same full behavior). For `blend_half` (`n=64`, weight `0.5`), new metadata reports `blendWeight: 0.5`, `mixtureShare: 0.5`, `minutesReordered: true`, `requestedMode: "blend"`, `configuredBlendWeight: 0.5`.
- Real-profile probe on a temporary replay DB copy: 5 chronological holdout players, 20 subset/full/minutes channel checks passed validation, marginal-multiset, unselected-component, identity, and deterministic checks; disabled default vs explicit disabled forecast JSON equal; subset (`["pts","ast"]`, minutes off) reported `appliedToProjection: true`, `mode: "joint"`, `minutesReordered: false`, `mixtureShare: 1.0`; blend (`0.5`) reported `mode: "blend"`, `blendWeight: 0.5`, `mixtureShare: 0.5`.

### Joint replay rerun

A temporary copy of the track database was made with SQLite's backup API and replayed with the existing harness:

`python3 -m fantasy_projections.joint_validation --db <temp-copy>`

- Sample: **156 paired cases**, **96 draws/forecast**, **128 players**, **12 dates**, **156 selected before minimum history**, `jointAppliedCases = 156`, `blendAppliedCases = 156`.
- Existing harness provenance: `calibrationConfigSource = validation:37f110a6426b573b:quarter-role-closing-5`.
- Metrics:

| Arm | CRPS | Mean strict-beat Brier | Reference-threshold Brier |
| --- | ---: | ---: | ---: |
| `current` | 3.08869 | 0.10083 | 0.06969 |
| `countOnly` | 3.07073 | 0.10281 | 0.07434 |
| `joint` | 3.11792 | 0.10304 | 0.07351 |
| `blend` | 3.10188 | 0.10270 | 0.07344 |

- Gate results: all `passed: false` (`joint` CRPS delta `+0.02923`, mean strict-beat Brier delta `+0.00221`; `blend` `+0.01319`/`+0.00186`; `countOnly` `-0.01796`/`+0.00198`). Gate decision: `promotedCandidate: null`, `defaultModelChangedByReplay: false`, `DEFAULT_KEPT_NO_CANDIDATE_PASSED_BOTH_PRIMARY_METRICS`.
- The experiment remains inactive; valid channels and passing tests do not promote it.

## Blocker and handoff

- **Corrected task 5 artifact selection not available in this track copy.** `joint_validation._load` selects `validation:<score_version>:<VERSION>` when present, otherwise the latest stored `validation:<score_version>:%` key. Since `VERSION = quarter-role-closing-6` has no stored key, it selected `quarter-role-closing-5` for the full replay. This is the same existing-harness provenance (latest saved validation artifact, not per-origin artifact availability). No corrected artifact-selection helper was found in the track copy or sibling task 5 workspace at implementation time.
- **Required integration follow-up:** connect the task 5 corrected point-in-time artifact-selection harness to `joint_validation.py` (and the related weekly/form/candidate comparisons as task 5 specifies), rerun the joint replay, and record the corrected gate result. The replay numbers above are retained only as evidence that the existing harness still fails gates and the candidate stays inactive; they must not be represented as a corrected-harness pass or failure result.
- Shared API additions for downstream callers: `joint.MIN_CHANNEL`, `joint.JointConfigError`, `joint.JointDonorError`, `joint.normalize_channels`, `joint.validate_donor_profile`, `joint.blend_count`, updated `joint.rank_reorder_lines`/`joint.blend_lines`/`joint.metadata`, and additive enabled forecast `jointSimulator` diagnostics. Existing default/disabled metadata and projections remain backward compatible.
- Temporary artifacts under `/tmp/opencode/p1-t7-*` were cleaned after verification; the track database hash remained unchanged.
