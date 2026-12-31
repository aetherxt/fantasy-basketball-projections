# Part II.1 handoff — comparable-player opening-role prior

**Task:** `task-6` (Part II.1). **Owner:** `ii1-prior`.
**Status:** implementation complete + bounded real retrospective diagnostic
delivered. **Retrospective/diagnostic only; `activationAllowed=false`; no
release; no dashboard/serving change.** No commit/push performed.

- Report: [`implementation/part-2-task-1-opening-role-prior-20261230-212800.md`](../part-2-task-1-opening-role-prior-20261230-212800.md)
- Evidence dir: `implementation/prospective-2027/part-2-task-1/`
- Baseline commit: `30e2a02d2ea26479b86b50e9a1836b2143285b49` (work is untracked on top of it)
- Message sent to `lead` and `ii8-sequence` (artifact/API); task board `task-6`
  claimed and completed.

## 1. Changed / new files (all inside my write scope)

| Path | Purpose |
| --- | --- |
| `model/challenger_prior.py` | adapter: prior artifact fit, shrinkage resolution + fallback, profile builder through `oe.build_pooled_profile`, simulator alias, artifact validation, static bio loader |
| `tests/test_challenger_prior.py` | 22 focused tests (synthetic bundle; no DB dependency) |
| `model/test_challenger_prior.py` | symlink → `../tests/test_challenger_prior.py` |
| `model/fixtures/prospective-2027/prior/prior-artifact.schema.json` | JSON Schema (draft 2020-12) for `opening-role-prior-1` |
| `model/fixtures/prospective-2027/prior/example-prior-artifact.json` | synthetic fitted artifact (722 KB; independent of the replay DB) |
| `model/fixtures/prospective-2027/prior/cases.json` | 4 audit-style synthetic cases (debut, appearance 3, return, missing draft) |
| `model/fixtures/prospective-2027/prior/expected.json` | expected resolution / profile / deterministic forecast medians |
| `model/fixtures/prospective-2027/prior/README.md` | fixture notes + regenerate command |
| `implementation/prospective-2027/part-2-task-1/run_diagnostic.py` | driver: `--stage all\|fit\|tune\|diagnostic` |
| `implementation/prospective-2027/part-2-task-1/build_fixtures.py` | regenerates the synthetic fixtures |
| `implementation/prospective-2027/part-2-task-1/priors/*.json` | 4 fitted artifacts: `dev_early` (cutoff 2025-11-15), `dev_late` (2025-12-07), `final_validation` (2026-10-14), `diagnostic_repeat` (2026-12-09) |
| `implementation/prospective-2027/part-2-task-1/prior-artifact.json` | published diagnostic-cutoff artifact (= `priors/diagnostic_repeat.json`, fit cutoff 2026-12-09, sha256 `29d405c5…`) |
| `implementation/prospective-2027/part-2-task-1/store/` | contract store: `forecast-records.jsonl` (3,000 records = 1,500 cases × 2 arms), `manifest.json`, `append-log.jsonl` |
| `implementation/prospective-2027/part-2-task-1/scorecard/` | `scorecard.json` + `scorecard-tables.md` (broad_pool vs stratified_prior, 320 paired draws) |
| `implementation/prospective-2027/part-2-task-1/scorecard-with-controls/` | same + retained Task 2 `online_update`, `pooled_fixed`, `recent_workload` |
| `implementation/prospective-2027/part-2-task-1/cohort-coverage.json` | full-cohort coverage before matching (R1 + all leads, both blocks) |
| `implementation/prospective-2027/part-2-task-1/cohort-tables.json` | cohort coverage + matched metrics + paired point diffs (debut, 2nd–5th, first-through-fifth, true-rookie 6+, returns h0/h1–5, established, missing bio) |
| `implementation/prospective-2027/part-2-task-1/minutes-calibration.json` | minutes calibration overall + predicted-median bins |
| `implementation/prospective-2027/part-2-task-1/audit-cases.json` | 4 required audit cases (debut zero history, thin-history promotion, return with meaningful history, missing draft) |
| `implementation/prospective-2027/part-2-task-1/leakage-audit.json` | case/donor-row no-look-ahead checks (0 violations) |
| `implementation/prospective-2027/part-2-task-1/tuning-shrinkage.json` | full development shrinkage grid + selected values + paired bootstrap |
| `implementation/prospective-2027/part-2-task-1/prior-fit-summary.json` | fold cutoffs, donor counts, parent summaries, artifact hashes |
| `implementation/prospective-2027/part-2-task-1/slice-manifest.json` | selected 1,500-case slice, selection rule, per-case cohorts/resolution/outcomes |
| `implementation/prospective-2027/part-2-task-1/diagnostic-summary.json` | run summary: selection, store validation, leakage audit, artifact hashes |
| `implementation/prospective-2027/part-2-task-1/hashes.json` | SHA-256 manifest of inputs/code/prior artifacts/fixtures/evidence |
| `implementation/part-2-task-1-opening-role-prior-20261230-212800.md` | final report |

Not edited (as required): `model/online_role_eval.py`, `model/thin_history.py`,
`model/prospective_contract.py`, `model/prospective_eval.py`, shared docs,
other agents' files, git state, main DB.

## 2. API / schema summary

- Artifact `opening-role-prior-1` (schema above; artifact validator
  `validate_prior_artifact`). Fitted by `fit_challenger_prior(histories,
  cutoff_day, pace, *, bios, bios_evidence, final_rows, position_map=None,
  base_prior=None, ...)`; the driver passes `base_prior=oe.fit_prior_pool(...)`
  so the parent donor universe is identical to the broad arm.
- Query: `resolve_prior(prior, *, target_day, player_id=None, position=None,
  role_class=None, cohort=None, use_rookie_pool=False, return_case=False,
  parent_source=None, shrinkage=None)` → `minutes: {mean, std}`, `rates`
  (`fga2,fga3,fta,ast,oreb,dreb,stl,blk,tov`), `conversion` (`fg2,fg3,ft`),
  `parent`, `stratum`, `usedFallback`, `fallbackReason`, `covariates`,
  `donorRows`, `shrinkage`. `role_class` ∈ `rookie|return|established`
  (metadata; parent chosen from `use_rookie_pool`/`cohort`/`return_case`).
- Profile/simulator: `build_challenger_profile(...)` calls
  `oe.build_pooled_profile` (same update rule), then
  `oe.simulate_profile`/`simulate_challenger_profile` (320 draws, same seed).
  Fallback (missing covariates / unsupported stratum) is draw-identical to the
  broad arm (unit-tested and observed on 8/8 matched missing-bio cases).
- Fallback chain: pos×age×draft → pos×draft → pos×age → age×draft → draft →
  age → pos → parent; stratum supported only if ≥2 donor players, ≥2 weighted
  rows, ≥30 weighted exposure minutes. Missing bio → parent
  (`no_covariates`). Position is **not available at origin in the Task 2
  replay data (0% coverage)**; strata are age band × verified draft band. The
  adapter supports `position_map`; unit tests cover the position path.
- Static bio rule: only `birthdate`, `draftYear`, `draftRound`, `draftNumber`,
  `draftStatus` are stored/read; draft verified only when the draft class
  completed by June 30 strictly before the target day (or statically
  undrafted). `firstSeasonYear` is used only in the shared broad donor-pool
  construction, never as a case covariate. The artifact validator rejects
  non-static bio fields and donor rows dated on/after the fit cutoff.
- Frozen shrinkage (development-tuned): `kappaMinutes=2.0`,
  `kappaRateMinutes=240.0`, `kappaConversionAttempts=200.0`,
  `coldStartSigmaScale=0.0`. Selection rule: candidates within a predeclared
  0.5% practical-equivalence band of the best tuning objective, ties to
  stronger pooling. Honest qualification (reviewer correction, report §3 and
  "Reviewer corrections applied" below): only `kappaMinutes` is statistically
  indistinguishable from its best candidate; `kappaRateMinutes` (240 vs 120:
  +0.0322 [0.0069, 0.0484]) and `kappaConversionAttempts` (200 vs 0: +0.0205
  [0.0004, 0.0471]) are paired-significantly worse on the development tuning
  set and were chosen only within the predeclared band; `coldStartSigmaScale=0`
  is the minimum-objective value.

## 3. Exact commands and test results

Run from project root with `PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1`:

```sh
model/.venv/bin/python -m unittest model.test_challenger_prior
# Ran 22 tests in ~0.9s — OK

model/.venv/bin/python implementation/prospective-2027/part-2-task-1/run_diagnostic.py --stage all
# stages: fit (artifacts + prior-fit-summary) -> tune (tuning-shrinkage.json)
#         -> diagnostic (store + scorecards + cohort/calibration/audit/hashes)

# standalone store validation
model/.venv/bin/python -c "from model import prospective_contract as pc; print(pc.validate_store('implementation/prospective-2027/part-2-task-1/store'))"
```

`--stage diagnostic` re-run on the existing store: `appended=0 replayed=3000`,
`recordsSha256=8b0ae6fa6d1a2ad8…` (idempotent). Store validation:
`recordCount=3000`, `distinctRowKeys=3000`, arms `broad_pool: 1500`,
`stratified_prior: 1500`, statuses `issued: 3000`,
`manifestSha256=e5625f6dfe7fd633…`; every record has provenance kind
`retrospective_diagnostic`, `diagnostic=true`; 0 release-eligible.

Driver timings: fit ≈ 30 s; tune ≈ 4.5 min; diagnostic ≈ 4.5 min (1,500 cases,
64 origin-evidence loads, 2 arms × 320 draws + 2 scorecards). Read-only DB
(`mode=ro&immutable=1`, `PRAGMA query_only=ON`); no DB/data writes; only
temporary atomic-write files under the evidence dir; no retained scratch.

## 4. Evidence summary (details in report)

- **Tuning (development only):** 258 authoritative cases / 94 outcomes / 9
  weeks (99 focal cases = 41 outcomes; 90 return; 69 other; folds 114/144;
  leads 80/84/94). Selected pooled shrinkage above; dev check (in-sample):
  FPTS CRPS 3.1730→2.8836, minutes medMAE 6.075→5.754 (focal 3.698→3.101,
  7.910→7.395) — optimistic, not diagnostic evidence.
- **Diagnostic slice:** 1,500 R1 cases / 1,500 distinct outcomes / 11 ISO
  weeks; cohort-enriched (all 573 focal debut+first-through-fifth, all 22
  missing-bio, 905 hash fill); `final_validation` 779 (262 matched),
  `diagnostic_repeat` 721 (288 matched); outcome states 550 verified_played /
  415 DNP / 535 unverified; forecast availability 1,500/1,500 both arms.
  Challenger strata 1,208 (80.5%), broad-parent fallback 292 (19.5%):
  `insufficient_stratum_donors` 270 (all final_validation), `no_covariates` 22.
  Position 0/1,500; age/draft known 1,478/1,500.
- **Matched overall (550 outcomes, 11 weeks):** broad CRPS 3.1890, medMAE
  4.5261, Brier 0.09927, minMAE 5.8642, minCov50 0.4709, minCov80 0.7509;
  stratified CRPS 3.1733, medMAE 4.5105, Brier 0.09898, minMAE 5.8480,
  minCov50 0.4709, minCov80 0.7618. Paired Δ: CRPS **−0.0156** [−0.0367,
  +0.0298] (−0.49%); Brier −0.00028 [−0.00102, +0.00147]; minutes medMAE
  **−0.0161** [−0.0728, +0.0843].
- **By block:** diagnostic_repeat Δ CRPS **−0.0416** [−0.0507, +0.0272]
  (−1.37%), minMAE −0.074, minCov80 +0.017; final_validation Δ +0.0129
  [−0.0142, +0.0504] (+0.39%), minMAE +0.048 (37% fallback / mostly coarse
  strata; 2025-class donor weights decayed at 2026-10-14).
- **Controls:** reconstructed `broad_pool` reproduces retained `online_update`
  on CRPS (Δ 0.00000), FPTS/minutes median MAE (Δ 0.00000), minutes
  cov50/cov80, FPTS cov80 and interval widths; small residual differences are
  FPTS cov50 0.4800 vs 0.4745 (3/550 quantile-boundary cases) and mean Brier
  0.09927 vs 0.09923 (Δ −3.3e-5, `online_update` marginally lower), consistent
  with float32 storage of the retained draws. `recent_workload` is stronger
  than both arms overall (CRPS 3.0345; Δ vs broad −0.1544 [−0.4296, −0.0413];
  minMAE −0.1954), on minutes coverage (cov50 0.5164 vs 0.4709; cov80 0.7727
  vs 0.7509/0.7618) and on final_validation (3.0715); `stratified_prior` edges
  `recent_workload` only on diagnostic_repeat (2.9924 vs 3.0009).
  `pooled_fixed` much weaker (3.9884; +0.7995).
- **Cohorts (coverage → matched; descriptive):** debut 190→27 matched
  (CRPS 7.7008→7.6390; minMAE 10.388→10.721; minCov80 0.407→0.444);
  first-through-fifth 573→142 (3.8462→3.8147; minMAE 7.536→7.623; minCov80
  0.641→0.655); returns all 281→141 (3.2697→3.2325), h0 88→52
  (3.4330→3.3044; minMAE 7.537→7.417), h1–5 193→89 (3.1742→3.1905);
  true-rookie 6+ 74→26 (3.3878→3.3223); established 675→286 (2.9129→2.9078);
  missing-bio 22→8 (identical to broad).
- **Debut counts by rookie class:** 2026 class only — 190 cases (179 final +
  11 diag repeat; 26+1 verified played, 126 DNP, 37 unverified); full R1/all
  leads 190/814 debut cases. No 2025-class debuts in these blocks.
- **Minutes calibration:** overall broad cov50 0.471 / cov80 0.751 / medMAE
  4.883 / meanAbs 5.864; stratified 0.471 / 0.762 / 4.923 / 5.848. Bin table
  in report §8 / `minutes-calibration.json` (low-minute and 18–24 improve,
  24–30 loses coverage).
- **Audit / leakage:** 4 audit cases in `audit-cases.json` (debut 1642865,
  thin 1642927, return 1629731, missing draft 1631131). 1,500/1,500: fit
  cutoff ≤ origin, personal rows < origin, donor rows < fit cutoff (35,586
  checks), target game absent from donors, only static pre-tip bio fields
  read; 190/190 debuts zero rows & zero prior apps; 0 violations.

## 5. Gate recommendation (descriptive; no release)

- **Do not release or activate** `stratified_prior`; do not advance it as a
  standalone arm on this diagnostic. Overall effect is small and the 95% week
  interval crosses zero; the diagnostic is a bounded, cohort-enriched
  retrospective slice on already-inspected blocks and can never qualify an arm.
- `recent_workload` remains the stronger simpler control; any future
  prior-based arm should be tested combined with the workload update and
  against `recent_workload`, on fresh prospective H24 origins.
- Focal gains are descriptive only (debuts 27 matched outcomes; diagnostic
  repeat has 3 ISO week blocks); the largest descriptive signal is first game
  back from injury (h0) and 6+ app rookies. Debut minutes MAE did not improve.
- Prospective prior test only after: origin-known position + static bio
  snapshot; season-open donor-weight review; fresh H24 debut/early capture
  meeting the frozen sample minima.

## 6. Artifact hashes (full list in `hashes.json`, sha256 `60f53e852c03a244…`)

- inputs: DB `af3dfb9077372fdd…`, bios `56c935d457f1bfd2…`, tuning
  `acd01da54e24a1fe…`, labels `58d4ceb446b89344…`, cases `9017aaee489dff2e…`
- code: adapter `6e24177a9a451f83…`, tests `90a5b30e18fea2b3…`, driver
  `9e02f7cca4ca63c3…`, fixture builder `7900a48d0d53710d…`
- priors (all carry frozen selected shrinkage): `dev_early` `3b2e336000d877f9…`, `dev_late` `425e3af86aa5a286…`,
  `final_validation` `99ca1526c8322ec6…`, published `prior-artifact.json` /
  `diagnostic_repeat` `29d405c5a1b22f91…`
- store: records `8b0ae6fa6d1a2ad8…` (19.8 MB, 3,000 records), manifest
  `aebfa2de3fb13ba3…`, append log `089d98fba61089b8…`
- scorecards: `scorecard/scorecard.json` `f5c2c9290ea039c3…`;
  `scorecard-with-controls/scorecard.json` `3bbd5994960f23ba…`
- evidence tables: `tuning-shrinkage.json` `2bdc6a2722341966…`,
  `prior-fit-summary.json` `916b7b72e7d77562…`, `cohort-coverage.json`
  `1e081a8049464fd0…`, `cohort-tables.json` `5b4484753d837606…`,
  `minutes-calibration.json` `2df0bbf0ef0809e3…`, `audit-cases.json`
  `85c2d9d4b62b2bc1…`, `leakage-audit.json` `c6fdd3b47bb8e2d4…`,
  `slice-manifest.json` `4b08c934cb62b9e6…`, `prior-artifact.json`
  `29d405c5a1b22f91…`, `diagnostic-summary.json` `c4110d48edd622b6…`
- fixtures: `example-prior-artifact.json` `e317be6bfdc9ab1a…`, `cases.json`
  `b9c9c7e50385ebff…`, `expected.json` `4bf04b321a2f04be…`,
  `prior-artifact.schema.json` `c4510e59eeebae5d…`, `README.md`
  `5ecfe0e4fde54a45…`

## 7. Open dependencies / notes for coordinator

1. **Position + static bio origin-known snapshot** for prospective use (and to
   exercise the position strata on real data; retrospective coverage is 0%).
   `position_map` and static-bio inputs already supported.
2. **Fresh prospective H24 debuts/first appearances** — 190 debut cases / 27
   matched outcomes in the diagnostic blocks (2026 class only) cannot support
   a debut claim; frozen-protocol minima (≥500 verified played outcomes, ≥8
   ISO weeks per gate block) are unmet and retrospective diagnostics never
   qualify an arm.
3. **Season-open donor weighting**: shared 45-day half-life on first-career
   games leaves prior-class donors nearly weightless by the next October, so
   `final_validation` mostly falls back / uses coarse strata. Decide whether
   opening-week priors should use a longer half-life or cross-class first-
   appearance donor universe; changing the shared donor construction needs a
   new protocol/artifact version (both arms + retained controls re-run).
4. **Shared `oe.build_pooled_profile` zero-history rate doubling** (both arms
   and retained `online_update`): empty-rows branch seeds totals with
   `e0·prior` and adds `e0·prior` again → debut rates at 2× prior. Flagged in
   the report; not changed (out of write scope, and changing only the
   challenger would break the "same update rule" comparison). Owner review
   recommended; if fixed, re-run both arms under a new artifact version.
5. **Retained controls** used as-is (no refit); `online_update` ≈ reconstructed
   broad; `recent_workload` remains the stronger simple control.
6. **II.8 sequence benchmark** consumes `prior-artifact.json` (fit cutoff
   2026-12-09) and the four per-fold artifacts (`priors/`), selecting the
   latest artifact with `fitCutoff < origin`; API documented above and sent to
   `ii8-sequence`. Its real-data fit for origins before 2025-11-16 has no
   leaked prior and should fall back to retained `pooled_fixed`/league prior.
7. Shared-envelope cohort-field merge: the defect I reported (`load_retrospective_envelope`
   dropped Task 2 case-label cohort fields) was fixed by lead and verified
   (`env.select(cohorts=...)` works; 190 debuts / 2,168 returns in the R1
   dev+diag slice). The diagnostic driver consumes those cohort fields
   (`debut`, `trueRookie`, `earlyBucket`, `injuryReturn`, `returnHorizon`,
   `priorVerifiedAppearances`, `fixedThroughDate`, `bioAvailable`) from the
   fixed envelope cases plus outcomes from `env.case["outcome"]`; the scorecard,
   coverage and audit artifacts here were produced against the fixed envelope.
   No open shared-contract defect from my side.

## 8. Reviewer corrections applied (2026-12-31)

Independent review: [`implementation/prospective-2027/coordinator/review-ii1-ii4.md`](../coordinator/review-ii1-ii4.md)
§3.1 (II.1), findings 1–2, plus §3.3 finding 4 (evidence-hygiene note that
II.1/II.4 reports quote file SHAs and should state the convention).
Corrections were applied to the **report** and this **handoff**
only; **no metric, contract store, scorecard, tuning result, prior artifact or
gate/decision changed**. `hashes.json`, store, scorecards, prior artifacts and
all data tables are byte-identical to the reviewed run (report and handoff are
deliberately outside `hashes.json`'s evidence group, so no hash reference
moved).

1. **Report §3 tuning table — corrected "Best" objectives.** Previously shown
   8.6237 / 8.6374 / 8.6377 were the selected candidates' objectives
   mislabelled as best; corrected to `kappaMinutes` best 0 = 8.6081,
   `kappaRateMinutes` best 120 = 8.6052, `kappaConversionAttempts` best 0 =
   8.6172 (`coldStartSigmaScale` 0 = 8.6377 was correct). Added the paired
   Δ selected − best [95% CI] column for all four parameters
   (`kappaMinutes` 2 vs 0: +0.0156 [−0.0075, +0.0438]; `kappaRateMinutes` 240
   vs 120: +0.0322 [+0.0069, +0.0484]; `kappaConversionAttempts` 200 vs 0:
   +0.0205 [+0.0004, +0.0471]; `coldStartSigmaScale`: selected = best) and
   re-checked every table cell against `tuning-shrinkage.json`. Qualified the
   selection rationale: only `kappaMinutes` is statistically indistinguishable
   from its best candidate; `kappaRateMinutes` and `kappaConversionAttempts`
   are **paired-significantly worse** on the development tuning set and were
   chosen only within the predeclared 0.5% practical-equivalence band with a
   stronger-pooling tie-break. Frozen shrinkage values and all diagnostic
   metrics are unchanged.
2. **Report §6 controls table — corrected "Min cov50" cells and parity
   narrative.** The `online_update` and `recent_workload` "Min cov50" cells
   were their FPTS cov50 values, not minutes cov50; corrected 0.4745 → 0.4709
   and 0.4636 → 0.5164. Added an explicit FPTS cov50 column (broad 0.4800,
   online_update 0.4745, stratified 0.4818, pooled_fixed 0.4291,
   recent_workload 0.4636). Corrected "only FPTS cov50 differs / agree to 5
   decimals": CRPS, FPTS/minutes median MAE, FPTS cov80, minutes cov50/cov80
   and widths agree exactly, while mean Brier differs 0.09927 vs 0.09923
   (Δ −3.3e-5 [−1.11e-4, +4.6e-5]). Noted `recent_workload` is also stronger
   on minutes coverage (cov50 0.5164 vs 0.4709; cov80 0.7727 vs
   0.7509/0.7618) — conclusion unchanged and slightly reinforced:
   `recent_workload` is the strongest simpler eligible arm on accuracy and
   minutes coverage; `stratified_prior` does not beat it.
3. **Report §4 wording.** "Verified-debut" tightened: the 190 `debut`-flagged
   cases include 27 verified played, 126 verified DNP and 37 unverified, so
   selection does not condition on the target outcome.
4. **Report §11 hash convention.** Stated that SHAs are file-byte SHA-256
   unless labelled canonical: store manifest canonical hash `e5625f6d…`
   (carried in records / `manifestSha256`) vs manifest file SHA `aebfa2de…`.
5. **Gate/decision unchanged:** descriptive only; do not advance
   `stratified_prior` standalone; keep `recent_workload` as the stronger
   simpler control; no release/activation; prospective confirmation pending.

Source of truth for the corrected numbers: `tuning-shrinkage.json`
(`stages[].candidates[].objective`, `bestValue`, `pairedBootstrap`) and
`scorecard-with-controls/scorecard.json` (`arms.*.common.metrics`), both
unchanged from the reviewed run.
