# Task 2: online role-update backtest — final summary

**Status:** retrospective, non-authoritative diagnostic only.
**`activationAllowed=false` for every arm; no serving default changed.**
No candidate met the predeclared advance criteria on both gate blocks. The
serving model `quarter-role-closing-6` remains unchanged.

- [Frozen evaluation plan](evaluation-plan.md) — SHA-256
  `54d74abcf18d1396edb42cedeed23d61623ca4f472591690883b877b8cede2b5`
- [Frozen run manifest](freeze.json) — SHA-256
  `9ea4fcf241eb0c652dbbba0501253f8ba9974221513a809b34820a45f1a0b2b2`
- [Scorecard JSON](scorecard/scorecard.json) — SHA-256
  `b322d190670277064095b28617285b2e33f472d91ea1c163497ca65f7bc64b83`
- [Markdown scorecard tables](scorecard/tables.md)
- [Case labels](scorecard/case-labels.jsonl.gz)
- [Source and artifact hashes](source-hashes.json)
- [Replay and runtime verification](replay-verification.json)
- [Prepared case manifest](case-manifest/manifest.json)

The package directory was renamed from `fantasy_projections` to `model`
during this run. Commands and new Task 2 scripts use `model/`; the frozen
predeclaration and all scored settings were unchanged by the rename.

## What was run

The study replays the shortlisted online role updates chronologically on two
NBA seasons of the captured replay database
(`data/eval/20261229/dec16-29/working/coverage.sqlite3`, SHA-256
`af3dfb9077372fdd2f6a40fff18cbf3cdc76a9b9d8d346f741a1f0af7b35493d`), using
the 135,225-case point-in-time feature dataset built over 2025-10-21..2026-12-28
(45,075 outcomes; three noon-UTC lead origins at target − 1, 3 and 7 days;
Sleeper primary scoring version `37f110a6426b573b`). True career starts were
verified from archived NBA.com player bio pages (675/676 players parsed; one
G League redirect retained as unavailable; `fromYear` used only for five
empty-`SEASONS` records). The prepared manifest contains 116,325 scored cases
(includes warm-up exclusion and all four blocks).

| Block | Target dates | Prior-pool fit | Cases | Outcomes | Authoritative played | Provisional | Verified DNP | Common matched |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Development (tuning only) | 2025-11-22..2026-01-15 | 2025-11-15T12:00Z | 29,172 | 9,724 | 11,043 | 13,245 | 4,884 | not predicted |
| Confirmation | 2026-01-16..2026-04-15 | 2026-01-09T12:00Z | 48,738 | 16,246 | 18,654 | 21,396 | 8,688 | 18,473 cases / 6,179 outcomes / 13 weeks |
| Final validation | 2026-10-21..2026-12-15 | 2026-10-14T12:00Z | 30,831 | 10,277 | 14,667 | 10,434 | 5,730 | 14,497 cases / 4,856 outcomes / 9 weeks |
| Diagnostic repeat | 2026-12-16..2026-12-28 | 2026-12-09T12:00Z | 7,584 | 2,528 | 3,174 | 3,315 | 1,095 | 3,169 cases / 1,057 outcomes / 3 weeks |

Development outcomes selected the shared candidate settings and the
dispersion factor only. Frozen settings: pooled/online minutes half-life 45
days with 2 prior games; opportunity-rate half-life 60 days with 60 prior
minutes; conversion half-life 1000 days with 100 prior attempts; residual
scale `s0=5`, `s1=15`; recent-workload reference half-lives 14/45/120 days
with 1 prior game / 120 minutes / 50 attempts; dispersion factor `1.5`.
Details and objective grids are in [tuning.json](tuning.json),
[tuning-params.json](tuning-params.json) and
[tuning-dispersion.json](tuning-dispersion.json).

Six arms were replayed with the same case seeds, 320 draws, scorer and common
uncalibrated simulation configuration: `hmm_current` (current role-HMM path in
the common configuration), `hmm_role_off` (role signal disabled),
`hmm_dispersion` (current draws with the fitted workload dispersion transform),
`recent_workload` (calendar-time EWMA reference), `pooled_fixed` (block prior
frozen at the case anchor) and `online_update` (same prior with online
updates). Origin-known inputs only were used; no confirmation or final
validation outcome entered a forecast or a fit.

**Coverage.** The current HMM path produced 0 usable debut forecasts
(1,616 unavailable cases among the 87,153 scored-block cases; development was
tuning-only and not predicted; 85,537/87,153 usable), while the candidate arms
produced 87,153/87,153 usable forecasts. On authoritative eligible cases
the usable rates are 76.02% for the HMM arms and 76.77% for the candidate arms
(36,139 vs 36,495 of 47,538). The gap is concentrated in zero-history debuts;
see the rookie section below.

## Main paired scorecard

Common matched authoritative played cases. Values are weighted means by
`1/3` case weights. Full per-threshold Brier and opportunity detail is in
`scorecard.json`.

### Confirmation (18,473 cases / 6,179 outcomes / 13 ISO weeks)

| Arm | FPTS CRPS | FPTS med MAE | FPTS cov50 | FPTS cov80 | FPTS w80 | Mean Brier | Min med MAE | Min cov50 | Min cov80 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| hmm_current | 3.1747 | 4.4200 | 0.4081 | 0.6875 | 11.575 | 0.11629 | 5.3611 | 0.2987 | 0.5375 |
| hmm_role_off | 3.1288 | 4.3935 | 0.4421 | 0.7377 | 12.281 | 0.11553 | 5.2248 | 0.3885 | 0.6677 |
| hmm_dispersion | 3.1804 | 4.4400 | 0.4478 | 0.7393 | 12.840 | 0.11604 | 5.3611 | 0.4356 | 0.7191 |
| recent_workload | 3.1238 | 4.4024 | 0.4795 | 0.7823 | 14.183 | 0.11506 | 5.2144 | 0.4945 | 0.7780 |
| pooled_fixed | 3.4103 | 4.7938 | 0.4570 | 0.7517 | 14.556 | 0.12520 | 5.7994 | 0.4531 | 0.7305 |
| online_update | 3.1835 | 4.4833 | 0.4655 | 0.7645 | 13.921 | 0.11701 | 5.4480 | 0.4599 | 0.7413 |

### Final validation (14,497 cases / 4,856 outcomes / 9 ISO weeks)

| Arm | FPTS CRPS | FPTS med MAE | FPTS cov50 | FPTS cov80 | FPTS w80 | Mean Brier | Min med MAE | Min cov50 | Min cov80 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| hmm_current | 3.2110 | 4.4422 | 0.3900 | 0.6638 | 11.352 | 0.11058 | 5.2768 | 0.2824 | 0.5056 |
| hmm_role_off | 3.1581 | 4.3918 | 0.4169 | 0.6988 | 11.686 | 0.10953 | 5.2556 | 0.3432 | 0.5996 |
| hmm_dispersion | 3.2440 | 4.4808 | 0.4247 | 0.7068 | 12.495 | 0.11207 | 5.2767 | 0.4044 | 0.6686 |
| recent_workload | 3.0924 | 4.3404 | 0.5047 | 0.7973 | 14.954 | 0.10729 | 5.1345 | 0.5470 | 0.8234 |
| pooled_fixed | 3.7190 | 5.2570 | 0.4597 | 0.7535 | 16.881 | 0.12798 | 6.3345 | 0.4735 | 0.7686 |
| online_update | 3.1799 | 4.4856 | 0.4900 | 0.7849 | 14.990 | 0.10978 | 5.4396 | 0.5211 | 0.8140 |

Paired differences versus `hmm_current` (left minus right; negative is better;
2,000-replicate ISO-week-block bootstrap, seed `20261220`; player-cluster
bootstrap in parentheses):

| Contrast | Block | CRPS Δ (95% CI) | Mean Brier Δ | Minutes MAE Δ |
|---|---|---:|---:|---:|
| hmm_role_off − hmm_current | confirmation | −0.04583 [−0.06179, −0.03028] | −0.00076 | −0.13626 |
| hmm_role_off − hmm_current | final validation | −0.05296 [−0.07109, −0.03444] | −0.00105 | −0.02118 |
| recent_workload − hmm_current | confirmation | −0.05084 [−0.07239, −0.03273] | −0.00123 | −0.14672 |
| recent_workload − hmm_current | final validation | −0.11860 [−0.16568, −0.06645] | −0.00329 | −0.14226 |
| hmm_dispersion − hmm_current | confirmation | +0.00571 [−0.00645, +0.01879] | −0.00025 | 0.00000 |
| hmm_dispersion − hmm_current | final validation | +0.03295 [−0.00920, +0.07914] | +0.00149 | −0.00011 |
| pooled_fixed − hmm_current | confirmation | +0.23562 [+0.17223, +0.29264] | +0.00891 | +0.43833 |
| pooled_fixed − hmm_current | final validation | +0.50795 [+0.35596, +0.63595] | +0.01740 | +1.05770 |
| online_update − hmm_current | confirmation | +0.00880 [−0.01267, +0.03128] | +0.00072 | +0.08695 |
| online_update − hmm_current | final validation | −0.03112 [−0.06055, +0.00129] | −0.00080 | +0.16286 |
| online_update − pooled_fixed | confirmation | −0.22682 [−0.27010, −0.17727] | −0.00819 | −0.35138 |
| online_update − pooled_fixed | final validation | −0.53907 [−0.64979, −0.39282] | −0.01820 | −0.89484 |

The paired player-cluster intervals have the same signs and direction. The
current role signal (`hmm_current`) is narrower and undercovered for both
FPTS and minutes (FPTS 80% coverage 0.688/0.664; minutes 80% coverage
0.538/0.506), while `hmm_role_off` and `recent_workload` are wider and score
better on CRPS in both blocks. On this retrospective reconstruction the
current role HMM signal improves minutes median accuracy slightly (role-off
is 0.136/0.021 minutes worse) but does not improve FPTS CRPS and worsens
interval coverage, consistent with the December 29 ablation.

Opportunity error on the common matched sets (median absolute error for FGA
and AST; per-minute error over verified positive minutes; all 18,473 and
14,497 cases have positive actual minutes):

| Block | Arm | FGA MAE | AST MAE | FGA per-minute | AST per-minute |
|---|---|---:|---:|---:|---:|
| confirmation | hmm_current | 2.869 | 1.383 | 0.2421 | 0.0990 |
| confirmation | online_update | 2.923 | 1.360 | 0.2886 | 0.1094 |
| confirmation | recent_workload | 2.868 | 1.354 | 0.2823 | 0.1067 |
| final validation | hmm_current | 2.810 | 1.401 | 0.3450 | 0.1134 |
| final validation | online_update | 2.881 | 1.354 | 0.3872 | 0.1183 |
| final validation | recent_workload | 2.781 | 1.324 | 0.3534 | 0.1168 |

`online_update` improves AST median error slightly and FGA error slightly
worsens versus `hmm_current`; its per-minute opportunity error is worse
because its minutes error is larger. `recent_workload` is the strongest
simple external comparator on both blocks.

## Cohorts

### Rookies, debuts and early appearances

True-rookie cohorts are built from verified bio career starts across two
draft/rookie seasons (2025 in confirmation, 2026 in final validation). Per
block the predeclared rookie evidence minimum requires two seasons, so each
block's rookie claim is **descriptive**; the cross-season combined view is
also reported.

- **Debut (0 prior verified appearances):** 199 authoritative eligible cases
  across the two blocks (61 confirmation / 25 distinct outcomes; 138 final /
  73 distinct outcomes); 993 eligible cases including DNP/provisional.
  `hmm_current` and the role-off/dispersion arms produced **no usable debut
  forecast** (0%), while `recent_workload`, `pooled_fixed` and `online_update`
  produced usable forecasts for all 199 (100%). Because there is no common
  matched set with the serving path, debut accuracy is shown on each
  candidate's own present set: cross-season weighted FPTS CRPS 4.589 for
  `recent_workload`, 6.626 for `pooled_fixed` and 6.626 for `online_update`;
  minutes median MAE 11.96 / 10.47 / 10.47; FPTS 80% coverage 0.558 / 0.568 /
  0.568; minutes 80% coverage 0.578 / 0.543 / 0.543. Fixed and online priors
  are identical at debut by construction. The fixed/online rookie prior was
  materially over-dispersed relative to the recent-workload reference for
  debuts.
- **Early buckets 1–5:** 536 authoritative eligible cases (114 confirmation /
  50 outcomes; 422 final / 193 outcomes), all with common matched evidence.
  Cross-season weighted FPTS CRPS: `hmm_current` 2.856, `recent_workload`
  2.930, `pooled_fixed` 5.214, `online_update` 2.968. `online_update` improves
  CRPS over the same fixed prior in both blocks (confirmation paired
  `online − pooled` −0.542 [−1.483, −0.020]; final validation −2.707
  [−3.175, −1.931]). `hmm_current` has lower minutes median MAE (5.56 vs
  `online_update` 7.15) but severely undercovered minutes intervals (80%
  coverage 0.209 vs 0.700), while `online_update` gives near-nominal minutes
  coverage and better FPTS coverage (0.746 vs 0.537). Opportunity median
  absolute error for FGA is 2.41 (`hmm_current`) vs 2.98 (`online_update`) and
  5.51 (`pooled_fixed`).
- **Sustained opening-start subgroup** (started at least 3 of first 5 career
  appearances; analysis-only label from later outcomes): 678 authoritative
  eligible cases (432 confirmation / 144 outcomes; 246 final / 82 outcomes).
  Cross-season weighted CRPS: `hmm_current` 3.571, `recent_workload` 3.525,
  `online_update` 3.637; minutes median MAE: 4.34 / 4.64 / 5.49; minutes 80%
  coverage: 0.614 / 0.875 / 0.802. `online_update` beats `pooled_fixed` in
  CRPS on both blocks (confirmation −0.050 [−0.156, +0.065]; final validation
  −0.673 [−1.168, −0.092]). The serving path has better minutes point error
  in this subgroup but again narrow intervals.

### Injury returns

- 8,082 authoritative eligible cases across the two blocks at horizons h0–h5
  (5,100 confirmation / 1,674 outcomes in the common set; 2,982 final / 987).
  All eligible counts, intervening DNPs and missing/fallback forecasts are in
  `scorecard.json`; the serving path's usable rate on authoritative return
  cases is 97.8% / 99.0% and the candidates' is 100%.
- Cross-season weighted FPTS CRPS: `hmm_current` 3.143, `recent_workload`
  3.146, `online_update` 3.287, `pooled_fixed` 3.423. `online_update` improves
  over the same fixed prior on both blocks (confirmation −0.114 [−0.145,
  −0.084]; final validation −0.179 [−0.265, −0.102]), but remains worse than
  the serving path in CRPS and minutes median MAE (5.45 vs 5.17). Coverage is
  better: FPTS 80% 0.772 vs 0.688; minutes 80% 0.760 vs 0.509.
- By absence length (confirmation / final validation CRPS, `online_update`):
  1 game 3.279 / 3.281; 2–3 games 3.217 / 2.760; 4–7 games 2.977 / 3.164;
  8+ games 3.072 / 2.934. By horizon, `online_update` is worse than
  `hmm_current` at the first return game (3.638 vs 3.219 confirmation; 3.399
  vs 3.074 final) and better by h5 (2.964 vs 3.055; 3.168 vs 3.229). The
  return prior starts too wide and only converges after several verified
  appearances.
- Early-return response (online median minutes ≥ fixed + 2 or online median
  FPTS ≥ fixed + 1.5): 1,041 eligible episodes in confirmation, 49 met the
  criterion by h5 (4.7%; 335 censored at h5, 657 incomplete); 404 episodes in
  final validation, 30 met (7.4%; 155 censored at h5, 219 incomplete). The
  fixed-prior arm is the reference for itself and therefore shows 0 by
  construction.

### Expanded and contracted roles

Role triggers were computed only from origin-known histories (established
players with ≥8 prior played appearances; tightened triggers as frozen in the
plan). Role cases overlap the injury-return and rookie outcomes; overlaps are
counted in the case manifest.

- **Expansion:** 7,690 authoritative eligible cases across the two blocks
  (4,483 confirmation / 2,174 outcomes; 3,207 final / 1,551). Cross-season
  weighted FPTS CRPS: `hmm_current` 3.401, `recent_workload` 3.283,
  `online_update` 3.376, `pooled_fixed` 3.434; minutes median MAE: 5.62,
  5.35, 5.67, 5.90; minutes 80% coverage: 0.542, 0.798, 0.761, 0.731.
  `online_update` improves over `pooled_fixed` in both blocks (confirmation
  −0.0875 [−0.1032, −0.0721]; final validation −0.0179 [−0.0480, +0.0359])
  and is mixed versus `hmm_current` (worse in confirmation, better in final
  validation).
- **Contraction:** 6,208 authoritative eligible cases (3,161 confirmation /
  1,555 outcomes; 3,047 final / 1,439). Cross-season weighted CRPS:
  `hmm_current` 3.240, `recent_workload` 3.123, `online_update` 3.198,
  `pooled_fixed` 3.272; minutes MAE 5.41, 5.14, 5.40, 5.64; minutes 80%
  coverage 0.540, 0.804, 0.783, 0.757. `online_update` beats `pooled_fixed`
  on both blocks and is mildly better than `hmm_current` in the final
  validation block.
- **Early response:** role-expansion episodes meeting the movement criterion
  within five updates: confirmation `hmm_current` 409/960 (42.6%),
  `online_update` 323/960 (33.6%), `pooled_fixed` 262/960 (27.3%),
  `recent_workload` 389/960 (40.5%); final validation `hmm_current` 273/541
  (50.5%), `online_update` 253/541 (46.8%), `pooled_fixed` 166/541 (30.7%),
  `recent_workload` 292/541 (54.0%). Median updates to criterion are 1.0 in
  every arm that reaches it; median elapsed time 1–2 days. Contraction:
  confirmation `online_update` 298/672 (44.4%) vs `hmm_current` 246/672
  (36.6%); final validation 305/525 (58.1%) vs 282/525 (53.7%).
- **False breakouts / overreaction:** role-expansion case-level upward
  revisions and false breakouts (verified played minutes below trailing
  mean + 4; or opportunity trigger below trailing + 2): confirmation
  `hmm_current` 856/1,368 = 62.6%, `online_update` 654/1,074 = 60.9%,
  `recent_workload` 649/1,119 = 58.0%, `pooled_fixed` 548/897 = 61.1%;
  final validation `hmm_current` 815/1,177 = 69.2%, `online_update`
  648/967 = 67.0%, `recent_workload` 738/1,094 = 67.5%, `pooled_fixed`
  473/668 = 70.8%. Episode-level overreaction (evaluable follow-ups with
  ≥3 played games): confirmation `hmm_current` 159/259 = 61.4% vs
  `online_update` 124/197 = 62.9%; final validation 168/237 = 70.9% vs
  134/199 = 67.3%. All arms exceed the predeclared 25% false-breakout gate;
  the high rate is a property of the broad role-expansion trigger rule and
  one-game spikes, not only the online update. Controls (no-role-change
  subset, false/upward): one-game spike 54.6%/54.8% (confirmation) and
  68.3%/63.6% (final); overtime 86.6%/81.7% and 73.3%/73.5%; hot shooting
  75.2%/68.7% and 76.2%/75.9%; teammate-absence opening 64.3%/69.2% and
  77.9%/78.7% for `hmm_current`/`online_update`.
- **Stable role / all eligible:** 53,802 stable-role cases and 116,325 total
  cases are tracked; on the common matched authoritative sets the all-eligible
  CRPS is 3.175 (`hmm_current`) vs 3.183 (`online_update`) confirmation and
  3.211 vs 3.180 final validation. Stable-role CRPS is 3.092 vs 3.117
  confirmation and 3.176 vs 3.174 final validation. Role-off and
  recent-workload remain the best CRPS arms overall.

## Gate status and decision

Gates were evaluated separately on confirmation and final validation using
the predeclared thresholds. Both blocks meet the 500-outcome / 8-week sample
minima. The focal-cohort coverage gate is `inconclusive` for debut/early1to5
only because each block contains one verified draft class; those cohorts are
descriptive per block.

| Arm | Role | Confirmation | Final validation | Earns prospective test |
|---|---|---:|---:|---:|
| `hmm_current` | baseline | — | — | no (not a candidate) |
| `hmm_role_off` | control | fail | fail | no |
| `hmm_dispersion` | candidate (calibration) | pass | fail | no |
| `recent_workload` | simple reference | fail | fail | no (not a candidate) |
| `pooled_fixed` | prior comparator | fail | fail | no (not a candidate) |
| `online_update` | candidate (core) | fail | fail | no |

**`online_update`:** confirmation fails CRPS improvement vs `hmm_current`
(observed −0.28%, required +1.0%), paired CRPS upper bound (95% upper +0.031),
minutes MAE deterioration (+1.62%, allowed ≤0.5%) and the 25% role-expansion
false-breakout limit (60.9%). Final validation falls just short of the 1%
CRPS improvement threshold (0.97% improvement, required 1.0%) and also fails
the paired upper bound (95% upper +0.0013, which includes zero), minutes MAE
(+3.09%) and false breakout (67.0%). It **passes** the online-vs-fixed prior improvement
(+6.65% confirmation, +14.50% final; paired upper −0.177/−0.393), Brier
deterioration (within +0.001), coverage-error improvement (all four FPTS and
minutes interval checks) and the ≥90% usable-coverage criterion. It is
inconclusive on the focal-cohort coverage check because the rookie cohorts
are one draft class per block.

**`hmm_dispersion`:** passes the calibration criteria on confirmation (CRPS
+0.18% within the 0.5% limit; mean Brier −0.00025; mean absolute 80% coverage
error reduced from 0.1875 to 0.0708), but on final validation CRPS deteriorates
+1.03% (limit 0.5%) and Brier +0.00149 (limit 0.001). The dispersion factor
improves interval coverage but is not a free calibration win.

**Decision:** No arm earns a larger prospective test under the frozen rule.
Keep `quarter-role-closing-6` unchanged. The most defensible next step is a
prospective confirmation test of **interval recalibration** (dispersion-only
or a pooled prior with explicit calibration) rather than changing the online
update defaults, and a separate evaluation of whether the current role HMM
signal should be retained, since role-off and recent-workload beat it on CRPS
in both retrospective blocks. Any prospective test needs fresh
contemporaneous origins, predeclared cutoffs and the existing release gates;
this run is retrospective and non-authoritative.

## Tradeoffs

- **Response vs stability:** the online update moves faster than the frozen
  prior on early-rookie and role-expansion cases and beats the same prior in
  CRPS, but it does not beat the current HMM path consistently and its larger
  widths cost point accuracy in minutes. The role signal narrows intervals
  and slightly improves minutes median error at the expense of FPTS CRPS and
  coverage.
- **False alarms:** all arms overreact to a substantial share of one-game
  minutes/opportunity jumps (60–70% of upward revisions do not sustain). The
  current 5-game role-window trigger is too broad for a 25% false-breakout
  target; a persistence-confirmed trigger or a change detector is the
  appropriate follow-up, not a looser response rule.
- **Coverage vs accuracy:** debuts have no serving forecast at all; the fixed
  rookie prior gives usable coverage but is over-dispersed relative to the
  recent-workload reference. Injury returns improve with post-return
  evidence (h5 beats the serving path) but the return-game prior is wider and
  less accurate; a pooled return prior and calibrated widths are the
  next likely gains.

## Verification, runtime and reproducibility

- **Full replay:** 87,153 scored cases in 173 block/origin groups (5 workers,
  3,891 s initial run); diagnostic rerun 7,584 cases in 520 s. Total merged
  elapsed 4,412 s. Per-case arm costs from the initial run: `hmm_current`
  33.7 ms, `hmm_role_off` 34.6 ms, `hmm_dispersion` 9.2 ms, `recent_workload`
  34.0 ms, `pooled_fixed` 40.0 ms, `online_update` 40.0 ms; evidence and
  model-attach over all groups was 1,736 s CPU. Microbenchmark after evidence
  load: pooled profile build 4.8 ms, recent profile 4.4 ms, simulation 15.3 ms,
  dispersion transform 6.7 ms (single process).
- **Determinism and state replay:** a fresh two-process replay of 8 prepared
  cases produced byte-identical score/minutes/presence/opportunity arrays.
  Retry is identical; duplicate delivery is identical after verifying-prefix
  dedupe; a corrected final changes the state (mHat 16.3259 → 16.6968) and
  rebuilding twice from the corrected prefix produces identical draws; the
  origin-known maximum date was 2026-01-08, strictly before the
  2026-01-09 origin.
- **Code note:** the first diagnostic prediction run failed 4,393 cases
  because `make_profile` exposes per-quarter count-parameter arrays when
  verified period evidence exists and the dispersion transform assumed scalar
  parameters. The transform now handles both forms; the diagnostic block was
  rerun and merged by case ID (zero failures). The initial summary is retained
  as [predictions-initial-summary.json](predictions-initial-summary.json) for
  transparency; no tuned setting changed after selection, and the freeze
  manifest was refreshed for the corrected code hashes before scoring.
  Candidate predictions were unaffected.
- **Limitations:** all pre-2026-12-16 origins use legacy appearance/team
  revision bodies and lack verified original ingestion vintages, starter
  evidence and verified period evidence; archived injury reports are
  publication-timed but non-strict (observed 2026-12-29); there are no
  `role_events` rows; calibration artifacts and origin scoring snapshots do
  not exist before 2026-12-16. The current HMM and all candidates therefore
  use the common uncalibrated config; the diagnostic block has additional
  verified period evidence that is absent in the two gate blocks. This run is
  retrospective diagnostic evidence only and cannot authorize serving
  changes.

## Reproduction

```bash
cd /home/aether/Documents/fantasy/fantasy-projections

# 1. Build the point-in-time feature dataset (read-only DB).
PYTHONDONTWRITEBYTECODE=1 model/.venv/bin/python -m model ml build-features \
  --db data/eval/20261229/dec16-29/working/coverage.sqlite3 \
  --start 2025-10-21 --end 2026-12-28 --scoring primary --origins 3 \
  --output data/eval/20261230/online-role-updates/dataset

# 2. Archived NBA player bios (already fetched; timestamped snapshot).
python3 -B implementation/scripts/eval_online_20261230_fetch_bios.py

# 3. Block-start prior pools, then prepared cases/cohorts.
PYTHONDONTWRITEBYTECODE=1 model/.venv/bin/python implementation/scripts/eval_online_20261230_priors.py
PYTHONDONTWRITEBYTECODE=1 model/.venv/bin/python implementation/scripts/eval_online_20261230_prepare_cases.py

# 4. Tune on development only, then freeze.
PYTHONDONTWRITEBYTECODE=1 model/.venv/bin/python implementation/scripts/eval_online_20261230_tune.py --workers 4
PYTHONDONTWRITEBYTECODE=1 model/.venv/bin/python implementation/scripts/eval_online_20261230_tune_dispersion.py --workers 4
PYTHONDONTWRITEBYTECODE=1 model/.venv/bin/python implementation/scripts/eval_online_20261230_freeze.py

# 5. Predict the scored blocks; the diagnostic block was rerun after the
#    count-parameter fix and merged by case ID.
PYTHONDONTWRITEBYTECODE=1 model/.venv/bin/python implementation/scripts/eval_online_20261230_predict.py \
  --workers 5 --blocks confirmation,diagnostic,final_validation
PYTHONDONTWRITEBYTECODE=1 model/.venv/bin/python implementation/scripts/eval_online_20261230_predict.py \
  --workers 5 --blocks diagnostic \
  --output data/eval/20261230/online-role-updates/predictions/predictions-diagnostic.npz \
  --summary data/eval/20261230/online-role-updates/predictions/predictions-diagnostic-summary.json
PYTHONDONTWRITEBYTECODE=1 model/.venv/bin/python implementation/scripts/eval_online_20261230_merge_predictions.py

# 6. Grade, verify deterministic replay/runtime, and run Task 2 tests.
PYTHONDONTWRITEBYTECODE=1 model/.venv/bin/python implementation/scripts/eval_online_20261230_grade.py \
  --predictions data/eval/20261230/online-role-updates/predictions/predictions-merged.npz \
  --output-dir implementation/evaluation-run-20261230/online-role-updates/scorecard
PYTHONDONTWRITEBYTECODE=1 model/.venv/bin/python implementation/scripts/eval_online_20261230_verify.py \
  --predictions-summary data/eval/20261230/online-role-updates/predictions/predictions-merged-summary.json
PYTHONDONTWRITEBYTECODE=1 model/.venv/bin/python -m unittest \
  model.test_online_role_eval model.test_online_cohorts model.test_online_grade
```

All hashes, including the frozen manifest, prepared case manifest, source
database, bios, scorecard, case labels, merged prediction draws and
replay-verification report, are recorded in [source-hashes.json](source-hashes.json)
and in the scorecard metadata.
