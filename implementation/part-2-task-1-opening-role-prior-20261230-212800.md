# Part II.1 — Comparable-player opening-role prior: adapter and bounded retrospective diagnostic

**Status: retrospective / diagnostic only. `activationAllowed=false`; no release
decision. No candidate enters the dashboard or serving defaults.** All evaluated
blocks are already-inspected Task 2 blocks: the development block was used for
fitting/tuning only, and `final_validation` + `diagnostic_repeat` are labelled
`diagnostic`. Every forecast record is a `retrospective_diagnostic` and
diagnostic evidence can never qualify an arm for release.

- Plan: [Part II.1](../plan/tasks.md#1-comparable-player-opening-role-prior) ·
  [model experiments §2](../plan/model-experiments.md#2-compare-model-changes-one-at-a-time) ·
  shared contract: [coordinator/contract.md](prospective-2027/coordinator/contract.md)
- Adapter: `model/challenger_prior.py` (SHA-256 `6e24177a9a451f83…`)
- Tests: `tests/test_challenger_prior.py` + symlink `model/test_challenger_prior.py`
  (SHA-256 `90a5b30e18fea2b3…`); 22 tests, all pass
- Fixtures: `model/fixtures/prospective-2027/prior/`
- Evidence: `implementation/prospective-2027/part-2-task-1/`
  ([hashes.json](prospective-2027/part-2-task-1/hashes.json),
  [handoff.md](prospective-2027/part-2-task-1/handoff.md),
  [prior-artifact.json](prospective-2027/part-2-task-1/prior-artifact.json))
- Baseline source commit: `30e2a02d2ea26479b86b50e9a1836b2143285b49` (untracked work;
  no commit/push performed by this task)

## Reviewer corrections applied (2026-12-31)

Independent review: [`prospective-2027/coordinator/review-ii1-ii4.md`](prospective-2027/coordinator/review-ii1-ii4.md)
§3.1 (II.1), findings 1–2, and §3.3 finding 4 (evidence-hygiene note that
II.1/II.4 reports quote file SHAs and should state the convention).
Corrections below are applied to this report and
`handoff.md` only; **no metric, contract store, scorecard, tuning result,
prior artifact or gate/decision changed** (report and handoff are not in
`hashes.json`'s evidence group by design, so `hashes.json` and all artifact
SHAs are unchanged):

1. **§3 tuning table — corrected "Best" objectives and CIs.** The previously
   shown 8.6237 / 8.6374 / 8.6377 were the *selected* candidates' objectives,
   mislabelled as best; corrected to `kappaMinutes` best 0 = 8.6081,
   `kappaRateMinutes` best 120 = 8.6052, `kappaConversionAttempts` best 0 =
   8.6172 (`coldStartSigmaScale` 0 = 8.6377 was correct). Added the paired
   Δ selected − best [95% CI] column for all four parameters and re-checked
   every cell against `tuning-shrinkage.json`. Qualified the selection
   rationale: only `kappaMinutes` (2 vs 0: +0.0156 [−0.0075, +0.0438]) is
   statistically indistinguishable from its best candidate;
   `kappaRateMinutes` (240 vs 120: +0.0322 [+0.0069, +0.0484]) and
   `kappaConversionAttempts` (200 vs 0: +0.0205 [+0.0004, +0.0471]) are
   paired-significantly worse on the development tuning set and were selected
   only because they remain within the predeclared 0.5% practical-equivalence
   band with a stronger-pooling tie-break.
2. **§6 controls table — corrected "Min cov50" cells and parity narrative.**
   The `online_update` and `recent_workload` "Min cov50" cells were their
   FPTS cov50 values; corrected to minutes cov50 (0.4745 → 0.4709; 0.4636 →
   0.5164), an explicit FPTS cov50 column was added, and the reconstruction
   narrative was corrected (mean Brier 0.09927 vs 0.09923; CRPS, median MAE,
   minutes coverage and interval widths agree). Noted that `recent_workload`
   is also stronger on minutes coverage (cov50 0.5164, cov80 0.7727).
3. **§4 wording.** Tightened "verified-debut" wording: the 190 `debut`-flagged
   cases include 126 verified DNP and 37 unverified; 27 are verified played.
4. **§11 hash convention.** Stated explicitly: evidence SHAs are file SHA-256
   unless labelled canonical; the store manifest's canonical hash
   (`e5625f6d…`, carried in records/`manifestSha256`) differs from its file
   SHA (`aebfa2de…`).

Gate/decision is unchanged: **do not advance `stratified_prior` standalone;
`recent_workload` remains the strongest simpler eligible control; no release
or activation; descriptive only.**

## 1. Question and what was compared

Does a **partially pooled opening-role prior** stratified by pre-tip position,
age band and verified draft band improve cold-start and early-appearance
forecasts over the current **broad rookie/return/league pool**, holding the
update rule, simulator, scoring, season/league and draw budget fixed?

| Arm | Prior source | Update rule | Simulator |
| --- | --- | --- | --- |
| `broad_pool` (control; exactly the Task 2 `online_update` path) | broad parent: rookie pool (all true rookies' first ≤10 career games, recency-weighted, 45-day half-life) for `trueRookie & priorVerifiedAppearances<=5`; else HMM role-cohort pool or league pool | `oe.build_pooled_profile` with frozen Task 2 pooled tuning (`minutesHalfLifeDays=45`, `priorGames=2`, `rateHalfLifeDays=60`, `ratePriorMinutes=60`, `conversionHalfLifeDays=1000`, `conversionPriorAttempts=100`, `s0=5`, `s1=15`, return `3x` half-lives / extra sigma) | `oe.simulate_profile`, 320 aligned draws, per-case seed |
| `stratified_prior` (challenger) | same parent donor universe, stratified by age band × verified draft band (and position when an origin-known map exists); effective sample-size shrinkage towards the parent learned on development folds; broad parent fallback when covariates/donors are missing | same `oe.build_pooled_profile` call with a resolved prior pool, same tuning parameters, same update rule; `coldStartSigmaScale` extra dispersion (selected 0.0) | same `oe.simulate_profile`, same case seed, 320 aligned draws |

Both arms use **identical origin-known rows**, cohort assignment
(`oe.assign_case_cohort` on `rows_fixed`), return flags (`injuryReturn` +
`returnHorizon`, `fixedThroughDate`), and the same case seed, so contrasts are
paired per outcome. The diagnostic **reconstructs** the broad arm and verifies
it against the retained Task 2 `online_update` arm (§6).

### 1.1 Position coverage — documented data gap

**0% of retrospective cases have an origin-known position.** The Task 2 replay
inputs contain no position field (coverage DB appearances/snapshots/rosters,
283 feature columns, and the archived bios all lack it); the Sleeper player
dictionary input (`inputs` table) was fetched 2026-12-29, after every
diagnostic origin, and is post-hoc. The archived bio file has no position.
The adapter supports position strata through an explicit origin-known
`position_map` (unit tests exercise `G|<=20|top3`, and its fallback), but the
retrospective strata are **position-agnostic age band × verified draft band**,
with broad parent fallback when age or draft data is missing. `position` is
reported as `None` for all selected cases; a future prospective run needs an
origin-known position snapshot supplied by the producer (open dependency).

### 1.2 Archived bio provenance and pre-tip verification

`data/eval/20261230/online-role-updates/player-bios/bios.jsonl.gz` was fetched
2026-12-29 (post-hoc career-start evidence for Task 2 cohort labels). The
challenger therefore stores and reads **only static, pre-tip-valid fields**:
`birthdate` (age at target date, only when the birthdate precedes the target)
and `draftYear`/`draftRound`/`draftNumber`/`draftStatus` (draft band, only when
the draft class completed by 30 June strictly before the target day, or the
player is statically recorded as undrafted). The artifact validator rejects any
bio record carrying non-static fields (`seasons`, `toYear`, `firstSeasonYear`,
`teamId`, fetch metadata); `case_covariates` ignores them even if injected.
`firstSeasonYear` is used only inside the shared broad `oe.fit_prior_pool`
donor-pool construction (identical for both arms), never as a per-case
forecast covariate. The drift is covered by the leakage audit (§8): for all
1500 selected cases only static fields were read, every draft band was verified
pre-tip, and all 190 debut cases had zero personal rows and
`priorVerifiedAppearances=0`.

## 2. Adapter schema and API

`model/challenger_prior.py` (`opening-role-prior-1`). Full JSON Schema:
`model/fixtures/prospective-2027/prior/prior-artifact.schema.json`.

**Prior artifact** (compact JSON; published at
`implementation/prospective-2027/part-2-task-1/prior-artifact.json`,
sha256 `29d405c5…`, fit cutoff `2026-12-09`):

```
{schemaVersion: "opening-role-prior-1",
 fitCutoff: "YYYY-MM-DD",
 fit: {method, halfLifeDays, templateRows, minStratumPlayers,
       minStratumWeightedRows, minStratumExposureMinutes, donorUniverses,
       covariates, biosFields, sourceHashes},
 bios: {playerId: {birthdate, draftYear, draftRound, draftNumber, draftStatus}},
 positions: {playerId: "G"|"F"|"C"},                  # origin-known only; empty here
 parents: {"rookie_pool"|"role_pool:<cohort>"|"league_pool":
           {source, minutes:{mean,std}, rates:{fga2,fga3,fta,ast,oreb,dreb,stl,blk,tov},
            conversion:{fg2,fg3,ft}, rowCount, playerCount, hasDonorRows, donorRows:[…]}},
 strata: {parent: {"<position|ageBand|draftBand>":
           {stats:{weightedRows, weightedMinutes, weightedMinutesSq,
                   exposureMinutes, counts, attempts, makes, rowCount, playerCount},
            donorRows:[…]}}},
 shrinkage: {kappaMinutes, kappaRateMinutes, kappaConversionAttempts,
             coldStartSigmaScale}}
```

`donorRows` are compact quarter-shaped template rows (`player, game, date,
team, min, counts[16], quarterSeconds[5], weight, ageBand, draftBand,
position`), bounded to the last `templateRows` rows in parent order so that the
broad-pool fallback reproduces `oe`'s `pool_rows[-10:]` / `[-20:]` templates
exactly. All four fold artifacts: `priors/{dev_early,dev_late,final_validation,diagnostic_repeat}.json`
with fit cutoffs `2025-11-15`, `2025-12-07`, `2026-10-14`, `2026-12-09`. All four
artifacts carry the frozen development-selected shrinkage in their `shrinkage`
field, so `resolve_prior(..., shrinkage=None)` applies the tuned values for any
fold (the diagnostic folds were frozen at tuning time; the two development
fold artifacts were frozen to the same values afterwards).

**API** (documented in the module docstring):

- `load_bios_evidence(path)` — static bio mapping only.
- `fit_challenger_prior(histories, cutoff_day, pace, *, bios, bios_evidence,
  final_rows, position_map=None, base_prior=None, …)` — reuses
  `oe.fit_prior_pool` for the parent pools/donor universes, then records
  per-stratum sufficient statistics and static covariates.
- `resolve_prior(prior, *, target_day, player_id=None, position=None,
  role_class=None, cohort=None, use_rookie_pool=False, return_case=False,
  parent_source=None, shrinkage=None)` → `{parent, roleClass, stratum,
  usedFallback, fallbackReason, covariates, shrinkage, minutes:{mean,std},
  rates, conversion, donorRows, stratumPlayers, stratumWeightedRows,
  stratumExposureMinutes, parentMinutes}`.
  - **Shrinkage** (raw donor weight `w_i = 0.5^(age_days/45)`):
    minutes mean `(Σw m + κ_min·parent_mean)/(Σw+κ_min)` with matching mixture
    variance; rates `(Σw count + κ_rate·parent_rate)/(Σw min + κ_rate)`;
    conversion `(Σw makes + κ_conv·parent_conv)/(Σw attempts + κ_conv)`;
    `coldStartSigmaScale` adds `(scale·prior_std·n_min/(exposure+n_min))²` to
    the profile sigma.
  - **Fallback chain** (per case, parent first): position×age×draft →
    position×draft → position×age → age×draft → draft-only → age-only →
    position-only → broad parent. A stratum is supported only when it has
    `≥2` donor players, `≥2` weighted donor rows and `≥30` weighted exposure
    minutes; otherwise the next key / parent is used. Missing covariate ⇒ that
    component is dropped from the key; missing bio ⇒ parent (`no_covariates`).
    Parent selection mirrors `oe._pool_prior_means`: rookies → `rookie_pool`
    (when available), returns/established → `role_pool:<cohort>` if that cohort
    pool is non-empty, else `league_pool`.
- `build_challenger_profile(rows_used, target_day, team, prior, params, *,
  player_id, cohort=None, use_rookie_pool=False, return_case=False,
  post_return_appearances=None, as_of_date=None, position=None,
  shrinkage=None)` — re-shapes the resolved prior into the exact
  `oe._pool_prior_means` contract and calls `oe.build_pooled_profile`, so the
  update rule is literally the control arm's function. Metadata is extended
  with `priorVersion`, `priorSource`, `stratum`, `usedFallback`,
  `fallbackReason`, `covariates`, `shrinkage`, `fitCutoff`.
- `simulate_challenger_profile(profile, *, player_id, team, game, seed,
  weights=None, n=320)` → `oe.simulate_profile` (alias `simulate_profile`);
  the driver calls `oe.simulate_profile` directly for both arms.
- `write_prior_artifact` / `load_prior_artifact` / `validate_prior_artifact`
  (rejects later donor rows, non-static bio fields, strata rows that do not
  match their key, bad shrinkage, missing parents). `build_fixtures.py`
  regenerates the synthetic fixtures.

**Shared update-rule quirk (flagged, not changed; out of write scope).** For
zero personal rows, `oe.build_pooled_profile`'s empty-rows branch seeds
`totals = e0·prior_rate` and then adds `e0·prior_rate` again, so the prior
per-minute rate enters a debut profile at **2×** (and count-stat shapes
similarly). Both arms inherit this identically through the shared function, so
the paired contrast is unaffected; `broad_pool` reproduces the retained Task 2
`online_update` arm exactly (which also has the quirk). Recommend a separate
review/fix by the owner of `oe` if debut rate levels are revisited; the
challenger's value is the relative stratum rate, so a future fix would change
both arms' debut rate level and need a re-run.

## 3. Chronology, folds and tuning

Every prior fit uses rows strictly before its cutoff day and is earlier than the
earliest origin it scores (no target outcome, no later bio, no target game row
can enter its own forecast; donor rows verified strictly before the fit cutoff).

| Fold | Block / role | Fit cutoff (origin) | Target window | Donors (rookies) |
| --- | --- | --- | --- | --- |
| `dev_early` | development / tuning | 2025-11-15 (2025-11-15T12:00Z) | 2025-11-22..2025-12-13 | 388 rows / 59 players |
| `dev_late` | development / tuning | 2025-12-07 (2025-12-07T12:00Z) | 2025-12-14..2026-01-15 | 527 rows / 67 players |
| `final_validation` | diagnostic | 2026-10-14 (2026-10-14T12:00Z) | 2026-10-21..2026-12-15 | 845 rows / 97 players (2025 class) |
| `diagnostic_repeat` | diagnostic | 2026-12-09 (2026-12-09T12:00Z) | 2026-12-16..2026-12-28 | 1200 rows / 159 players (2025+2026 classes) |

Parents per fold (minutes mean/std, rows/players): `rookie_pool`
14.78/10.53 (388/59), 13.58/10.25 (527/67), 14.73/12.04 (845/97),
14.00/10.71 (1200/159); `league_pool` means 21.64–22.27; role pools 9.17–30.09
by cohort. Strata: 22–27 keys for `rookie_pool`, 25–34 for each role/league
parent per fold (`prior-fit-summary.json`).

**Tuning (development only).** Tuning set = all authoritative played
first-through-fifth-appearance cases of the development block (all three lead
origins; 99 cases = 41 distinct outcomes) plus deterministic outcome-level hash
samples of 60 injury-return and 60 other outcomes (all origins; 90 + 69
authoritative cases) → **258 cases / 94 distinct outcomes / 9 ISO weeks**
(`dev_early` 114, `dev_late` 144; leads R1 80, R3 84, R7 94). Every case uses
its fold's out-of-fold prior cutoff; only authoritative played outcomes enter
accuracy tuning (Task 2 rule). Objective = weighted `fptsCrps +
minutesMedianMae`. Grid per parameter (coordinate search):

| Parameter | Grid | Best (objective) | Selected (objective) | Paired Δ selected − best [95% CI] | 0.5% band ties | Rule |
| --- | --- | --- | --- | --- | --- | --- |
| `kappaMinutes` | 0,1,2,5,10,20 | 0 (8.6081) | **2.0** (8.6237) | +0.0156 [−0.0075, +0.0438] | 0,1,2 | within 0.5% of best → prefer stronger pooling |
| `kappaRateMinutes` | 0,60,120,240,480 | 120 (8.6052) | **240.0** (8.6374) | +0.0322 [+0.0069, +0.0484] | 0,60,120,240 | same |
| `kappaConversionAttempts` | 0,25,50,100,200 | 0 (8.6172) | **200.0** (8.6377) | +0.0205 [+0.0004, +0.0471] | 0,25,50,100,200 | same |
| `coldStartSigmaScale` | 0,0.25,0.5,0.75 | 0 (8.6377) | **0.0** (8.6377) | 0.0000 [0, 0] (selected = best) | 0,0.25 | minimum objective; 0 retained |

Frozen shrinkage: **`{kappaMinutes: 2.0, kappaRateMinutes: 240.0,
kappaConversionAttempts: 200.0, coldStartSigmaScale: 0.0}`**. Candidate
values within a predeclared **0.5% practical-equivalence band** of the best
tuning objective (`0.005 × best`, absolute band ≈ 0.043) are treated as tied;
ties are broken towards the more strongly pooled prior (largest kappa; for
`coldStartSigmaScale` the minimum-objective value is kept, so 0.0 is
retained). The band is a **practical-equivalence rule, not a significance
test**, and the paired week-block bootstrap of the objective difference vs
the best candidate (1,000 replicates, seed 20261220;
`tuning-shrinkage.json`) makes the selection trade-off explicit:

- `kappaMinutes` **2 vs best 0**: +0.0156 [−0.0075, +0.0438], SE 0.0131 —
  statistically indistinguishable from the best candidate.
- `kappaRateMinutes` **240 vs best 120**: +0.0322 [+0.0069, +0.0484], SE
  0.0106 — **paired-significantly worse** on the development tuning set.
- `kappaConversionAttempts` **200 vs best 0**: +0.0205 [+0.0004, +0.0471], SE
  0.0119 — **paired-significantly worse** on the development tuning set.
- `coldStartSigmaScale` **0.0 vs best 0.0**: equal (0.25 is within the band
  but not selected; this parameter has no pooling direction).

So only `kappaMinutes` is statistically indistinguishable from its best
candidate; `kappaRateMinutes` and `kappaConversionAttempts` were deliberately
set to the more-pooled values *within the predeclared 0.5% band* even though
the tuning set mildly prefers less pooling (a small, development-only
objective loss traded for stronger shrinkage). The development metrics below
are in-sample for this selection, and the overall diagnostic effect is
non-significant, so the trade-off is immaterial to the gate (no release or
advance either way). Full candidate tables, metrics and focal subsets are in
`tuning-shrinkage.json`.

**Development-fold forecast check** (in-sample for shrinkage selection;
descriptive, not diagnostic evidence): 258 cases — broad CRPS 3.1730, medMAE
4.5105, mean Brier 0.08192, minutes medMAE 6.0750, min cov80 0.7287;
challenger CRPS 2.8836, medMAE 4.0768, Brier 0.07358, minutes medMAE 5.7541,
min cov80 0.7326. Paired diff: FPTS CRPS **−0.2893**, minutes medMAE
**−0.3210**, mean Brier −0.00834. Focal (99 cases): CRPS 3.6977→3.1005
(−0.5972), minutes medMAE 7.9101→7.3950 (−0.5152), cov80 0.586→0.646. These
gains are larger than out-of-sample diagnostic gains and are optimistically
selected on prior-sensitive cohorts; they are **not** used as evidence of a
release-worthy effect.

## 4. Diagnostic slice and coverage of the full eligible cohort

**Selection (outcome-blind, deterministic; seed `part-2-task-1`).** R1 lead
only (one origin per outcome; `caseWeight=1/3`), blocks `final_validation` +
`diagnostic_repeat` (both `evidenceRole=diagnostic`): all pre-tip debut-flagged
and first-through-fifth-appearance cases (`debut` / `earlyBucket` 0–4; 573;
note the 190 `debut`-flagged cases are not all verified played — 27 verified
played, 126 verified DNP, 37 unverified; see §9), all bio-unavailable
cases (22, the single player 1631131 with no bio/draft data), plus a
deterministic sha256 hash sample of the remaining cases (250 from the
debut-rich final-validation block, 655 from diagnostic_repeat) → **1,500 cases,
1,500 distinct outcomes, 11 ISO weeks** (779 final_validation / 721
diagnostic_repeat). The slice is **cohort-enriched** (focal 38.2% of cases vs
4.8% in R1 blocks); overall matched metrics describe this diagnostic slice,
not the R1 population. Full-cohort coverage is reported first:

**Full-cohort coverage before matching** (`cohort-coverage.json`, Task 2 case
labels; outcome states: authoritative verified played / provisional-played
(unverified) / verified DNP):

| Cohort (R1 unless noted) | final_validation | diagnostic_repeat | both blocks R1 | both blocks all leads |
| --- | ---: | ---: | ---: | ---: |
| Cases / distinct outcomes / players | 10,277 / 10,277 / 538 | 2,528 / 2,528 / 453 | 12,805 / 12,805 / 540 | 38,415 / 12,805 |
| authoritative played | 4,889 | 1,058 | 5,947 | 17,841 |
| provisional played (unverified) | 3,478 | 1,105 | 4,583 | 13,749 |
| verified DNP | 1,910 | 365 | 2,275 | 6,825 |
| verified debuts (`debut`) | 179 | 11 | 190 | 814 |
| debuts by rookie class | 2026: 179 | 2026: 11 | 2026: 190 | 2026: 814 |
| earlyBucket 0/1/2/3/4/5 | 179/108/68/74/81/57 | 11/9/9/21/13/– | 190/117/77/95/94/57 | 814/309/219/289/250/168 |
| injury returns (`injuryReturn`) | 1,622 | 546 | 2,168 | 6,528 |
| bio unavailable (missing age/draft) | 19 | 3 | 22 | 25 |

Only the 2026 rookie class debuts in these blocks; 2025-class debuts occurred
in the development/confirmation blocks and are not part of this diagnostic.
The bounded 1,500-case slice covers 573 focal cases (510 final_validation + 63
diagnostic_repeat), 22 missing-bio cases and 905 hash-fill cases; its outcome
states are 550 verified_played, 415 verified_dnp and 535 unverified, i.e.
**550 matched outcomes (36.7%)** and 11 ISO weeks. Both arms produce a usable
forecast on **1,500/1,500 (100%)** of selected cases; **0** are release-eligible
(all are diagnostic). Challenger prior resolution: **1,208/1,500 (80.5%)**
cases use a comparable-player stratum; **292 (19.5%)** fall back to the broad
parent — `insufficient_stratum_donors` 270 (all in final_validation, where the
2025-class first-game donor weights have decayed at the 2026-10-14 cutoff),
`no_covariates` 22 (missing bio). By block: final_validation 490 strata / 289
fallback (37.1%); diagnostic_repeat 718 strata / 3 fallback (0.4%). Position
coverage 0/1,500; age band known 1,478/1,500 (98.5%); draft band known
1,478/1,500 (98.5%) — top3 37+50, lottery 127+156, late_first 181+178, second
239+175, undrafted 176+159, missing 19+3.

## 5. Matched accuracy — paired scorecard (authoritative played outcomes)

Matched set: 550 cases / 550 distinct outcomes / 11 ISO weeks; 320 aligned draws
per case per arm; case weights 1/3; week-block bootstrap 2,000 replicates, seed
20261220 (`scorecard/scorecard.json`, tables in `scorecard-tables.md`).

| Arm | FPTS CRPS | FPTS med MAE | FPTS cov50 | FPTS cov80 | FPTS w80 | Mean Brier | Min med MAE | Min cov50 | Min cov80 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `broad_pool` | 3.1890 | 4.5261 | 0.4800 | 0.7582 | 14.5849 | 0.09927 | 5.8642 | 0.4709 | 0.7509 |
| `stratified_prior` | 3.1733 | 4.5105 | 0.4818 | 0.7673 | 14.4843 | 0.09898 | 5.8480 | 0.4709 | 0.7618 |

**Paired contrast `stratified_prior − broad_pool`** (negative better):

| Metric | Δ | 95% week-block CI |
| --- | ---: | --- |
| FPTS CRPS | **−0.01562** (−0.49%) | [−0.03673, +0.02977] |
| FPTS med MAE | −0.0156 | — |
| Mean Brier | −0.00028 | [−0.00102, +0.00147] |
| Minutes med MAE | **−0.01612** | [−0.07277, +0.08425] |
| FPTS cov50 / cov80 | +0.0018 / +0.0091 | — |
| Minutes cov50 / cov80 | 0.0000 / +0.0109 | — |

By block (paired FPTS CRPS Δ, 95% week CI):

| Block | Matched cases | Weeks | broad CRPS | stratified CRPS | Δ (95% CI) | Relative |
| --- | ---: | ---: | ---: | ---: | --- | ---: |
| `diagnostic_repeat` | 288 | 3 | 3.0340 | 2.9924 | **−0.04160** [−0.05073, +0.02716] | −1.37% |
| `final_validation` | 262 | 9 | 3.3593 | 3.3723 | **+0.01293** [−0.01417, +0.05038] | +0.39% |

Directional improvement in the diagnostic-repeat window (−1.4% CRPS, minutes
medMAE −0.074, minutes cov80 +0.017) and a small, non-significant degradation
in final_validation (+0.4% CRPS, minutes medMAE +0.048). Overall the 95% week
interval crosses zero; the effect is not established. Note the final_validation
result is mostly the fallback path (63% of cases use coarse age-only/draft-only
strata, 37% broad parent), because the prior fit at 2026-10-14 has only the
2025 class as rookie donors and their first-game weights are ~0.5^(330/45) or
lower; diagnostic_repeat has recent 2026-class donors and full age×draft strata.

## 6. Controls — retained Task 2 arms

`scorecard-with-controls/` re-evaluates the same 1,500 cases with our two arms
plus retained Task 2 predictions (`online_update`, `pooled_fixed`,
`recent_workload`; same case seeds and 320 draws):

| Arm | FPTS CRPS | FPTS med MAE | Mean Brier | FPTS cov50 | Min med MAE | Min cov50 | Min cov80 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `broad_pool` (reconstructed) | 3.1890 | 4.5261 | 0.09927 | 0.4800 | 5.8642 | 0.4709 | 0.7509 |
| `retained online_update` | 3.1890 | 4.5261 | 0.09923 | 0.4745 | 5.8642 | 0.4709 | 0.7509 |
| `stratified_prior` | 3.1733 | 4.5105 | 0.09898 | 0.4818 | 5.8480 | 0.4709 | 0.7618 |
| `pooled_fixed` | 3.9884 | 5.6697 | 0.12791 | 0.4291 | 6.8834 | 0.4091 | 0.7164 |
| `recent_workload` | **3.0345** | **4.2942** | **0.09224** | 0.4636 | **5.6687** | **0.5164** | **0.7727** |

Paired Δ vs `broad_pool`: `online_update` **+0.00000** CRPS [0, 0], minutes
medMAE 0.00000, FPTS medMAE 0.00000 — our reconstruction reproduces the
retained Task 2 arm on CRPS, median error and minutes. Small residual
differences remain: FPTS cov50 0.4800 vs 0.4745 (3/550 cases at a quantile
boundary) and mean Brier 0.09927 vs 0.09923 (Δ −0.00003 [−0.00011, +0.00005];
`online_update` marginally lower); FPTS cov80, interval widths and minutes
cov50/cov80 agree exactly. These residuals are consistent with float32 storage
of the retained draws at quantile/threshold boundaries and do not affect the
comparison. `recent_workload` is **stronger than both** our arms overall
(Δ −0.1544 CRPS [−0.4296, −0.0413], relative −4.84%; minutes medMAE −0.1954),
and is also stronger on **minutes coverage** (minutes cov50 **0.5164** vs
0.4709 for both broad and stratified; minutes cov80 0.7727 vs
0.7509/0.7618) and on final_validation (3.0715 vs 3.3723) — but on
diagnostic_repeat `stratified_prior` (2.9924) is slightly better than
`recent_workload` (3.0009). `pooled_fixed` is much weaker (+0.7995 CRPS).
**The strongest simpler eligible arm in this slice is `recent_workload`,
including on minutes coverage; the stratified prior does not beat it.**

## 7. Cohort tables — coverage before matched accuracy

`cohort-tables.json` (coverage counts are for the selected slice; matched
cases = verified_played; single-class results are **descriptive**, no release
inference; cohorts are label-based and not mutually exclusive). Δ =
stratified − broad on matched cases:

| Cohort | Cases | matched | broad CRPS | strat CRPS | Δ CRPS | broad minMAE | strat minMAE | broad minCov80 | strat minCov80 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| All matched | 1,500 | 550 | 3.1890 | 3.1733 | −0.0156 | 5.864 | 5.848 | 0.751 | 0.762 |
| final_validation | 779 | 262 | 3.3593 | 3.3723 | +0.0129 | 6.562 | 6.610 | 0.714 | 0.718 |
| diagnostic_repeat | 721 | 288 | 3.0340 | 2.9924 | −0.0416 | 5.229 | 5.155 | 0.785 | 0.802 |
| **Verified debut** (earlyBucket 0) | 190 | 27 | 7.7008 | 7.6390 | −0.0618 | 10.388 | 10.721 | 0.407 | 0.444 |
| 2nd appearance (bucket 1) | 117 | 22 | 3.2362 | 3.2020 | −0.0343 | 8.526 | 8.629 | 0.591 | 0.636 |
| 3rd appearance (bucket 2) | 77 | 30 | 2.6017 | 2.5894 | −0.0123 | 6.105 | 6.205 | 0.700 | 0.700 |
| 4th appearance (bucket 3) | 95 | 29 | 2.8512 | 2.8412 | −0.0100 | 7.576 | 7.524 | 0.655 | 0.655 |
| 5th appearance (bucket 4) | 94 | 34 | 3.1266 | 3.0857 | −0.0409 | 5.860 | 5.846 | 0.794 | 0.794 |
| **First-through-fifth** (bucket 0–4) | 573 | 142 | 3.8462 | 3.8147 | −0.0315 | 7.536 | 7.623 | 0.641 | 0.655 |
| True rookie, 6+ prior apps | 74 | 26 | 3.3878 | 3.3223 | −0.0655 | 6.755 | 6.770 | 0.615 | 0.654 |
| **Injury return** (all horizons) | 281 | 141 | 3.2697 | 3.2325 | −0.0371 | 6.384 | 6.296 | 0.709 | 0.723 |
| — first game back (h0) | 88 | 52 | 3.4330 | 3.3044 | **−0.1287** | 7.537 | 7.417 | 0.654 | 0.673 |
| — horizons 1–5 | 193 | 89 | 3.1742 | 3.1905 | +0.0163 | 5.710 | 5.641 | 0.742 | 0.753 |
| Other (non-rookie, non-return) | 675 | 286 | 2.9129 | 2.9078 | −0.0052 | 5.064 | 5.029 | 0.815 | 0.822 |
| Bio unavailable / missing draft | 22 | 8 | 2.9107 | 2.9107 | 0.0000 | 6.344 | 6.344 | 0.750 | 0.750 |

**Debut counts by rookie class** (selected slice): 2026 class = 190 debut cases
(179 final_validation + 11 diagnostic_repeat), of which 27 verified played
(26 + 1), 126 verified DNP and 37 unverified/provisional. No other rookie class
has a debut in these blocks. The 27 matched debut outcomes are far too few to
support a class-level claim: on them the challenger is −0.062 CRPS (7.70→7.64,
high variance) but minutes median MAE is **worse** (10.39→10.72) while 80%
minutes coverage improves (0.407→0.444). Treat all debut/early numbers as
descriptive only.

Other observations: the largest descriptive gains are on **first game back
from injury** (h0: −0.129 CRPS, −0.225 FPTS medMAE, −0.120 minutes medMAE,
minutes cov50 0.327→0.346, cov80 0.654→0.673), where comparable-player return
strata plus exposure-based personal-rate shrinkage are used; 6+ prior-appearance
true rookies also improve slightly; the h1–h5 return horizon is flat/slightly
worse on CRPS while minutes MAE/coverage improve. Missing-bio/missing-draft
cases are forecast-identical to the broad arm by construction (fallback).

## 8. Minutes calibration

`minutes-calibration.json`; matched verified-played cases, bins by forecast
median minutes:

| Arm | Cases | mean pred median | mean actual | median MAE | cov50 | cov80 | mean width80 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| broad_pool | 550 | 20.10 | 19.72 | 4.88 | 0.471 | 0.751 | 17.65 |
| stratified_prior | 550 | 20.02 | 19.72 | 4.92 | 0.471 | 0.762 | 17.64 |

By bin (broad → stratified): `<10` min n=27/29, MAE 5.73→5.10, cov80 0.704→0.724;
`10–18` n=221/225, MAE 5.82→5.78, cov80 0.679→0.693; `18–24` n=126/122, MAE
4.91→5.14, cov80 0.762→0.795; `24–30` n=101/96, MAE 4.76→4.96, cov80
0.802→0.771; `30–38` n=75/78, MAE 3.10→3.08, cov80 0.893→0.910. Overall median
MAE is slightly worse (4.883→4.923) while mean absolute error improves
(5.864→5.848) and 80% coverage improves (0.751→0.762) from the prior
dispersion reallocation; calibration in the low-minute and 18–24 bins
improves, the 24–30 bin loses some coverage. Neither arm reaches nominal 50/80
coverage in the low-minute bins.

## 9. Audit cases and no-look-ahead evidence

`audit-cases.json` (one representative verified-played case per required
category; draw medians shown):

| Category | Case | Rows at origin (all/fixed) | Prior resolution | Broad med min / FPTS | Strat med min / FPTS | Actual min / FPTS |
| --- | --- | --- | --- | --- | --- | --- |
| Verified debut, zero personal history | 1642865, 2026-10-21, final_validation | 0 / 0 | `rookie_pool`, `*\|23-24\|*` (age 24.06, draft lottery, pre-tip verified); mHat 15.56 = prior mean, exposure 0, sigma 11.73 | 15.5 / 14.28 | 16.0 / 14.43 | 28.67 / 11.25 |
| Thin-history midseason promotion (3rd appearance) | 1642927, 2026-12-26, diagnostic_repeat | 3 / 3 | `rookie_pool`, `*\|23-24\|undrafted`; mHat 9.81, minutes exposure weight 2.34 (3 prior games), prior mean 10.70; rate exposure 22.5 min, personal rate share 0.27 | 13.0 / 4.78 | 11.5 / 3.78 | 7.07 / 7.75 |
| Return with meaningful pre-injury history (h0) | 1629731, 2026-10-24, final_validation | 59 / 59 | `role_pool:1`, `*\|28+\|undrafted`; return half-life 180 d; personal rate exposure 142.2 min, personal rate share **0.70**; mHat 21.73 vs prior mean 20.73 (established workload kept, exposure-weighted) | 23.0 / 8.35 | 22.5 / 8.95 | 28.06 / 11.75 |
| Missing draft data (no bio) | 1631131, 2026-10-28, final_validation | 27 / 26 | `role_pool:2`, **fallback** `no_covariates`; age/draft/position all None; broad parent used; forecasts identical to broad | 19.25 / 9.50 | 19.25 / 9.50 | 13.73 / 10.65 |

**Leakage audit over all 1,500 selected cases** (`leakage-audit.json`;
`hashes.json` records the artifact hashes):

- 1,500/1,500: fit cutoff at or before origin; all personal rows strictly
  before origin; donor rows used by the prior strictly before fit cutoff
  (35,586 donor-row checks); target game/date absent from donor rows.
- 1,500/1,500: only static pre-tip bio fields read (empty set for missing-bio
  cases); draft band either verified pre-tip (1,478) or treated as missing
  (22, all fallback); 1,500/1,500: challenger profile built.
- 190/190 debut cases: zero personal rows in origin-known history and
  `priorVerifiedAppearances=0`; the first NBA box of the debut outcome is on
  the target date, after the fit cutoff and after the origin, and never enters
  the prior donor rows or the personal rows.
- 0 violations. Artifact validation rejects late donor rows and non-static
  bio fields (unit tests).
- 292/1,500 fallback cases: every one resolved to the broad parent, not to a
  stratum; 8/8 matched missing-bio cases have forecast draws identical to the
  broad arm, and unit tests assert exact fallback equality with the broad arm.

## 10. Interpretation, limitations and gate recommendation

**Findings.**
1. The comparable-player prior is implementable with the same update rule and
   simulator. The fallback is exact: when covariates are missing or donors are
   unsupported, the challenger reduces to the broad arm (verified draw-for-draw).
2. The reconstruction reproduces the retained Task 2 `online_update` arm
   (CRPS/MAE Δ 0.00000), so the paired comparison isolates the prior change.
3. Diagnostic evidence is **inconclusive / directionally mixed**: overall
   FPTS CRPS −0.49% (95% CI −1.15%..+0.93% relative; absolute Δ −0.0156
   [−0.0367, +0.0298]), minutes medMAE −0.016 [−0.073, +0.084]; better in
   `diagnostic_repeat` (−1.37% CRPS, −0.074 minutes medMAE, +0.017 minutes
   cov80) where recent 2026-class donors populate full age×draft strata;
   slightly worse in `final_validation` (+0.39% CRPS, +0.048 minutes medMAE),
   where the season-opening fit has only decayed 2025-class first-game donors
   and most strata are unsupported (37% fallback) or coarse (age-only /
   draft-only). No effect reaches the predeclared 1% CRPS target with a
   negative upper bound.
4. Descriptive cohort signals: first-game-back injury returns improve
   (h0 Δ −0.129 CRPS, −0.120 minutes medMAE; personal rates kept at 70%
   exposure share), and 6+ app true rookies improve slightly; debut/h1–5
   evidence is tiny or mixed. The 27 matched debut outcomes are not enough to
   claim a debut gain; minutes medMAE is slightly worse there.
5. `recent_workload` remains the strongest simpler eligible control on the
   same slice (CRPS 3.0345 vs 3.1733; Δ vs broad −0.154, CI upper < 0) and is
   also stronger on minutes coverage (cov50 0.5164 vs 0.4709; cov80 0.7727 vs
   0.7618), so the stratified prior does not beat it, although it edges
   recent_workload on `diagnostic_repeat` (2.9924 vs 3.0009).

**Limitations / caveats.**
- **Position is unavailable at origin (0%)**: the stratification axis actually
  exercised is age × verified draft band; the position path is implemented and
  unit-tested only. Do not describe this diagnostic as position-stratified.
- **Archived bios are post-hoc**; only static fields with explicit pre-tip
  verification are used. A prospective deployment needs an origin-known roster/
  bio snapshot (and position), not this archive.
- **Bounded, cohort-enriched slice**: 1,500 cases / 550 matched outcomes /
  11 weeks (diagnostic_repeat only 3 ISO weeks → its week-block CI is based on
  3 blocks and is fragile). Overall matched metrics describe the enriched
  slice, not the R1 population; coverage is reported on the full R1/all-lead
  cohorts first. Single-class (debut, 2nd–5th appearance, h0 return, missing
  draft) results are descriptive.
- **Donor recency at season open**: the shared 45-day half-life on first-career
  games makes prior-class donors nearly weightless by the next October, so the
  comparable-player prior has little effective donor support at season start
  (`final_validation`); a future iteration should consider a longer donor
  half-life or an explicitly cross-class first-appearance donor universe for
  opening-week priors. This was not tuned on diagnostic data.
- **Shared zero-history rate doubling** in `oe.build_pooled_profile` (§2)
  affects both arms identically and the retained control; flagged for owner
  review, not changed here.
- **Development tuning is in-sample for shrinkage selection** and uses a
  prior-sensitive tuning set; its larger gains (−0.289 CRPS) are optimistic
  and are not carried into the gate recommendation.
- Forward-looking uncertainty: the diagnostic never qualifies an arm; fresh
  prospective H24 evidence is required, and no prospective debut sample exists
  yet (190 debut cases in the diagnostic slice, 27 matched).

**Gate recommendation (descriptive; no release).**
- Do **not** activate or release `stratified_prior`; do not advance it as a
  standalone arm on this diagnostic. Required minima (≥500 distinct verified
  played outcomes over ≥8 ISO weeks in each gate block) are not met by a
  bounded retrospective slice and retrospective diagnostics can never qualify
  an arm.
- Keep `recent_workload` as the stronger simpler control; any future
  prior-based arm should be tested **combined with** the workload update and
  against `recent_workload`, not against the broad prior alone.
- If the reviewer wants a prospective prior test, predeclare it only after
  (a) an origin-known static bio/position snapshot is available, (b) the
  season-open donor-weight issue is addressed, and (c) fresh H24 capture yields
  enough verified debuts/early appearances (the diagnostic's 190 debut cases /
  27 matched outcomes show the current data cannot support a debut-class claim).
- Evidence status: implementation complete, real retrospective diagnostic
  delivered; release/activation **not** supported; prospective confirmation
  pending.

## 11. Reproduction commands and checks

From the project root, with `PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1`:

```sh
# 1. focused tests (22 tests)
model/.venv/bin/python -m unittest model.test_challenger_prior

# 2. regenerate synthetic fixtures
model/.venv/bin/python implementation/prospective-2027/part-2-task-1/build_fixtures.py

# 3. fit prior artifacts + tune shrinkage on development folds + run diagnostic
#    (single command; stages are independently runnable: --stage fit|tune|diagnostic)
model/.venv/bin/python implementation/prospective-2027/part-2-task-1/run_diagnostic.py --stage all

# 4. validate the contract store standalone
model/.venv/bin/python -c "from model import prospective_contract as pc; print(pc.validate_store('implementation/prospective-2027/part-2-task-1/store'))"
```

Re-running `--stage diagnostic` appends identical records to the store:
`appended=0 replayed=3000`, `recordsSha256=8b0ae6fa6d1a2ad8…` (idempotent
immutable store). Stage timings on this machine: fit ≈ 30 s, tune ≈ 4.5 min
(258 tuning cases × 20 candidates + broad pass), diagnostic ≈ 4.5 min (64
origin-evidence loads + 1,500 cases × 2 arms × 320 draws + 2 scorecards).
Read-only inputs only (`coverage.sqlite3` opened `mode=ro&immutable=1`,
`PRAGMA query_only=ON`); no main data or shared contract/model files were
modified. Scratch was not needed beyond temporary fixture/atomic-write files
under the evidence directory.

**Key hashes** (full manifest in `hashes.json`, sha256
`60f53e852c03a244…`; inputs: coverage DB `af3dfb90…`, bios `56c935d4…`,
tuning `acd01da5…`, labels `58d4ceb4…`, cases `9017aaee…`). **Convention:**
SHAs below and in `hashes.json` are file-byte SHA-256 unless labelled
canonical. The store manifest's *canonical* hash (`e5625f6d…`, carried in
records and `manifestSha256`) differs from its *file* SHA (`aebfa2de…`);
evidence JSON/Markdown artifacts are hashed by file bytes:

| Artifact | SHA-256 |
| --- | --- |
| `store/forecast-records.jsonl` (3,000 records) | `8b0ae6fa6d1a2ad8975e58da000aa88d7d067a23bf644add4515a2bb01372724` |
| `store/manifest.json` | `aebfa2de3fb13ba3500a3bcef189ec477bbfa32dc9cdc8f5ddf91d47d5a9b8dd` |
| `scorecard/scorecard.json` | `f5c2c9290ea039c36ee524f9505c2014f8cd6c3a1edfc6046646b5cc5ab6bca0` |
| `scorecard-with-controls/scorecard.json` | `3bbd5994960f23baada5a1933ca23503b93ec63c78aaca2af3718816ee2fabe6` |
| `prior-artifact.json` (= `priors/diagnostic_repeat.json`) | `29d405c5a1b22f91539c50f1837a40942e4aff4a6a2eefb42978b645a25a9947` |
| `priors/final_validation.json` | `99ca1526c8322ec6390daaa2a2d5991de02b096cee564b4f7aa322dc6caa04e7` |
| `priors/dev_early.json` / `dev_late.json` | `3b2e3360…` / `425e3af8…` |
| `audit-cases.json` / `cohort-coverage.json` / `cohort-tables.json` / `minutes-calibration.json` | `85c2d9d4…` / `1e081a80…` / `5b448475…` / `2df0bbf0…` |
| `tuning-shrinkage.json` / `prior-fit-summary.json` | `2bdc6a27…` / `916b7b72…` |
| `model/challenger_prior.py` / `tests/test_challenger_prior.py` | `6e24177a…` / `90a5b30e…` |
| `run_diagnostic.py` / `build_fixtures.py` | `9e02f7cc…` / `7900a48d…` |
| fixtures (`example-prior-artifact`, `cases`, `expected`, schema, README) | `e317be6b…`, `b9c9c7e5…`, `4bf04b32…`, `c4510e59…`, `5ecfe0e4…` |

## 12. Open dependencies

1. **Origin-known position and static bio snapshot** for prospective capture
   (Part I.3 producer / future prior fit). The retrospective data cannot
   support position stratification (0% coverage) and the archived bios are
   post-hoc; the adapter already accepts `position_map` and static bio records.
2. **Fresh prospective H24 debuts / first appearances**: only 190 debut cases
   (27 verified-played) exist in the diagnostic blocks, all 2026 class; a
   debut/opening-role claim requires prospective capture and the frozen
   protocol's sample minima.
3. **Season-open donor weighting**: decide whether first-career-game donors
   should keep a 45-day half-life (current broad shared tuning) or use a
   longer/cross-class donor window for opening-week priors; today the
   challenger mostly falls back at 2026-10-14 because prior-class donor weights
   have decayed. Thought needed before any prospective prior arm; requires a
   new protocol version if the shared donor construction changes.
4. **Shared zero-history rate doubling** in `oe.build_pooled_profile` (both
   arms and retained `online_update`): owner review; any fix requires
   re-running the control and challenger together under a new artifact version.
5. **Retained controls** (`online_update`, `pooled_fixed`, `recent_workload`)
   are used as retained Task 2 artifacts; no refit. `online_update` matches our
   broad reconstruction; `recent_workload` remains the stronger simple control.
6. **II.8 sequence benchmark** consumes `prior-artifact.json` (fit cutoff
   2026-12-09) and per-fold artifacts for earlier origins; interface documented
   in `handoff.md` and messaged to `ii8-sequence`.
