# Part I Fix 5b — zero-history prior exposure once (prior update rule)

**Status: fix + tests + versioned compatibility path complete; data-blocked
reruns reported honestly. No archived metric, report, prediction, manifest or
prior artifact byte was modified. No git commit/push performed.**

- Task: shared `task-3` (`/home/aether/Documents/fantasy-basketball-projections`,
  baseline commit `c6a4104`, clean tree at start; owner `fix5-prior`).
- Plan item: [`plan/tasks.md`](../plan/tasks.md) Part I Fix 5, "Zero-history
  prior" — correct the pooled profile path that adds the same prior
  contribution twice for empty histories; verify the prior contributes its
  specified exposure once in the empty-history case and check parity for a
  populated history; version affected artifacts and keep the archived
  comparison reproducible.
- Handoff: [`implementation/prospective-2027/part-1-fix-5/prior-empty-history-fix-handoff.md`](prospective-2027/part-1-fix-5/prior-empty-history-fix-handoff.md)
  (`0698bc64…`).
- Changed/new file manifest:
  [`implementation/prospective-2027/part-1-fix-5/prior-changed-files.json`](prospective-2027/part-1-fix-5/prior-changed-files.json)
  (`7a78eaad…`; report and manifest itself excluded to avoid circular hashes).
- Data-free parity/impact evidence:
  [`implementation/prospective-2027/part-1-fix-5/prior-baseline-vs-fixed.json`](prospective-2027/part-1-fix-5/prior-baseline-vs-fixed.json)
  (`6e42f10c…`), generator
  [`prior-baseline-vs-fixed.py`](prospective-2027/part-1-fix-5/prior-baseline-vs-fixed.py)
  (`3342f0b8…`). Baseline module loaded via `git show c6a4104:model/online_role_eval.py`
  (sha256 `4d46c0a8…`).
- Versioned provenance records:
  - [`implementation/evaluation-run-20261230/online-role-updates/fix5-prior/correction-record.json`](evaluation-run-20261230/online-role-updates/fix5-prior/correction-record.json)
    + [`README.md`](evaluation-run-20261230/online-role-updates/fix5-prior/README.md)
  - [`implementation/prospective-2027/part-2-task-1/fix5-prior/correction-record.json`](prospective-2027/part-2-task-1/fix5-prior/correction-record.json)
    + [`README.md`](prospective-2027/part-2-task-1/fix5-prior/README.md)

**Convention:** SHA-256 values are file-byte digests unless labelled canonical.

## 1. The bug (2x empty-history prior exposure)

`model/online_role_eval.py::build_pooled_profile` (pre-fix ~line 561). For
zero personal rows the empty-history branch seeded the rate totals with the
prior pseudo-counts:

```python
else:  # rows_used == []
    totals = {key: e0_rate * float(prior["rates"].get(key, 0.0) or 0.0) ...}
    # rate_exposure = 0.0
```

and the shared shrinkage block then added those pseudo-counts a second time:

```python
value = (totals[key] + e0_rate * prior_rate) / max(rate_exposure + e0_rate, 1e-9)
shape = max(0.2, totals[stat] + e0_rate * prior_rate)
beta  = max(1e-6, rate_exposure + e0_rate)
```

With `rate_exposure = 0`:

| quantity | v1 archived result | expected (prior exposure `e0` once) |
| --- | --- | --- |
| per-minute rate | `(e0·p + e0·p)/e0 = 2p` | `(0 + e0·p)/(0 + e0) = p` |
| count shape / beta | `(2·e0·p)/e0 = 2p` | `(e0·p)/e0 = p` |
| conversion | `(0 + a0·c)/(0 + a0) = c` (already once) | `c` |
| minutes mean `m_hat` | `prior minutes mean` | unchanged |
| sigma | `sqrt(s0² + s1²/(0+n_min))` (+ return term) | unchanged |
| minutes draws / quarter rows | independent of rates/counts | unchanged |

Non-negativity floors: rates use `max(0.0, value)`; count shapes use
`max(0.2, shape)`. A zero prior rate (e.g. `blk=0.0` in the synthetic fixture)
therefore hits the `0.2` shape floor in **both** rules — the 2x→1x change
applies to rates and to count means where `e0·prior_rate ≥ 0.2`; where
`prior_rate = 0`, the floored mean `0.2/e0` is identical in both rules. This is
stated explicitly so the "2x" claim is not over-applied.

### Exact demonstration (data-free, reproducible)

`model.test_online_role_eval` synthetic case (`_prior_pool` league rates
`fga2=0.16, fga3=0.06, fta=0.06`, `e0=120`, `ast=0.07, oreb=0.05, dreb=0.11,
stl=0.03, blk=0.02, tov=0.04`):

| field | v1 baseline / legacy | corrected v2 |
| --- | --- | --- |
| rates row0 (`fga2,fga3,fta`) | `[0.32, 0.12, 0.12]` (2×) | `[0.16, 0.06, 0.06]` (1×) |
| count parameters `ast` | `[16.8, 120.0]` → mean 0.14 (2×) | `[8.4, 120.0]` → mean 0.07 |
| count parameters `oreb/stl/tov` | means 0.10 / 0.06 / 0.08 (2×) | 0.05 / 0.03 / 0.04 (1×) |
| conversion row0 | `[0.5, 0.35, 0.78]` | identical (once in both) |
| `mHat` / `sigma` | `24.0` / `8.0777` | identical |
| FPTS median (seed 20261230) | `16.9` | `7.95` |
| minutes median | `25.0` | `25.0` (identical minutes draws) |
| 320-draw digest | `a5398673…` (matches pre-fix baseline exactly) | `7c6a274f…` |

Synthetic challenger fixture `debut_zero_history` (`e0=60`; resolved stratum
rates `fga2=0.5894604788, fga3=0.1718693507, fta=0.1309157203`):

| field | v1 (`archivedV1`) | corrected v2 |
| --- | --- | --- |
| profile rates row0 | `[1.1789209576, 0.3437387013, 0.2618314405]` (2×) | `[0.5894604788, 0.1718693507, 0.1309157203]` (1× resolved) |
| count shapes `ast/dreb/or/tov` | 2× (`ast` `[20.6243220805, 60.0]`, mean 0.34374) | `[10.31216104025, 60.0]` etc. (mean = prior rate) |
| `blk` (prior rate 0.0) | `[0.2, 60.0]` (floor) | `[0.2, 60.0]` (floor; unchanged) |
| conversion row0 | `[0.500000001164, 0.268033975978, 0.702054350992]` | identical (once) |
| FPTS median / P10 / P90 | `49.7 / 20.25 / 88.91` | `22.25 / 8.68 / 40.05` |
| minutes median | `29.0` | `29.0` (identical minutes draws) |

Broad arm (shared function, parent prior): same 2×→1× scaling of the parent
rookie/role/league rates and count means. Real archived audit debut case
1642865 (Part II.1): archived v1 `profileRatesRow0 = [0.37751, 0.28245,
0.17065]`; v2 would be `[0.18876, 0.14122, 0.08532]` (half = resolved prior
rates; derived analytically — rerun is data-blocked).

## 2. The fix

`model/online_role_eval.py` (current lines 585–712): the empty-history branch
now seeds observed totals with zero when the corrected rule is active, letting
the common shrinkage block contribute the prior exactly once:

```python
empty_prior_seed = (e0_rate if rule == LEGACY_PRIOR_UPDATE_RULE else 0.0)
totals = {key: empty_prior_seed * float(prior["rates"].get(key, 0.0) or 0.0) ...}
```

The populated-history branch, the shrinkage block, conversion handling, sigma
and minutes grid are untouched. `resolve_prior_update_rule()` validates the
rule; unknown values raise `ValueError`.

`model/challenger_prior.py`: `build_challenger_profile(..., prior_update_rule=None)`
forwards the rule to `oe.build_pooled_profile`. Audited for separate 2x
seeding: `challenger_prior.py` contains no `e0_rate`/`ratePriorMinutes`/
`totals` computation; it only passes resolved prior rates through the `oe`
prior-pool contract. `PRIOR_VERSION` stays `opening-role-prior-1`.

## 3. Versioning and legacy compatibility

| item | v1 (archived) | v2 (corrected default) |
| --- | --- | --- |
| `EVAL_VERSION` | `online-role-eval-1` | `online-role-eval-2` |
| prior update rule | `v1_double_empty` | `v2_single_empty` |
| prior artifact schema | `opening-role-prior-1` | `opening-role-prior-1` (unchanged; artifacts byte-identical) |
| pooled metadata | `version=online-role-eval-1` | `version=online-role-eval-2`, `priorUpdateRule=v2_single_empty` |

- `PRIOR_VERSION` was deliberately **not** bumped: the prior artifact schema,
  fit and resolution are unaffected by the profile-application fix; the four
  real-data artifacts (`priors/*.json`, `prior-artifact.json`) are byte-identical
  and valid, and cannot be refit here (no replay DB). Bumping it would
  invalidate them without any schema change.
- Legacy compatibility is an explicit **testable switch**, not a fork:
  `prior_update_rule=oe.LEGACY_PRIOR_UPDATE_RULE` (`v1_double_empty`) on
  `build_pooled_profile` / `build_challenger_profile`; legacy pooled profiles
  report `version=online-role-eval-1`. `build_recent_profile(...,
  prior_update_rule=...)` uses the flag only to select the same version label:
  its EWMA/long-run rule has no empty-history double count (`long_mean =
  league_rate` at zero rows, `pred = (0 + e0·long_mean)/(0 + e0)`), numbers are
  identical under both rules (tested).
- **Archived predictor/verify scripts pin legacy by default** (they are the
  frozen Task 2 run scripts):
  - `implementation/scripts/eval_online_20261230_predict.py`: new
    `--prior-update-rule {v2_single_empty,v1_double_empty}`, default
    `v1_double_empty`; rule stored in `_WORKER` and read by `_process_case`, so
    `_run_origin`/`_process_case` signatures and
    `model.test_online_predict_timing` are unchanged; summary records
    `priorUpdateRule`/`evalVersion`.
  - `implementation/scripts/eval_online_20261230_verify.py`: same flag/default,
    passed to the predictor subprocess and all 6 `build_pooled_profile` + 1
    `build_recent_profile` calls; report records rule/version.
  - `erratum-timing/timing-batch/predictor-at-d84d5e8.py`: **unchanged**
    (`80c2559f…`, matching `erratum-tables.json` `originalPredictorSha256`).
    New frozen copy
    `predictor-at-d84d5e8-legacy-prior.py` (`24ee7ba8…`) differs only by the
    two legacy-rule keyword arguments, the recent-arm version label and a
    header note; `commands.sh` now copies that pinned snapshot for the
    pre-patch predictor (the live patched predictor also defaults to legacy),
    so the archived timing batch remains reproducible. Archived erratum
    metrics and predictor hashes were not touched.
- `implementation/prospective-2027/part-2-task-1/run_diagnostic.py`:
  - `--prior-update-rule` default `v1_double_empty`; passed to all 5 profile
    build sites (`build_profiles` ×2, `run_tuning` broad ×1 + challenger ×2).
  - legacy mode keeps the archived version strings (`online-role-eval-1+…`,
    `opening-role-prior-1+…`, model version `…-prior-1`) and does not add a
    manifest label, so in-place `--stage diagnostic` reproduces the archived
    manifest/records on the existing evidence directory; v2 uses
    `online-role-eval-2` + `prior-update-rule=v2_single_empty`, model version
    `…-prior-2`, and a `priorUpdateRule` label.
  - new `--evidence-dir` (must be inside the repo root) writes a corrected run
    to a fresh versioned directory so archived evidence is never mutated.
- No archived evidence bytes edited: `source-hashes.json` (`b8b9cfc6…`),
  `freeze.json`, `replay-verification.json`, `final-summary.md`,
  `scorecard/*`, `erratum-tables.json`, `hashes.json` (`60f53e85…`),
  `prior-artifact.json`, `priors/*`, Part II.1 store/scorecards/cohort/
  calibration/audit tables. `sha256sum -c
  erratum-timing/frozen-evidence-sha256.txt` → all 11 files `OK`. These files
  remain historical v1 records of the v1 source bytes; live v2 hashes are in
  the correction records (`liveSourceHashesV2`).

## 4. Populated-history parity evidence

`git show c6a4104:model/online_role_eval.py` was loaded as the pre-fix module
and compared against corrected v2 and legacy on populated histories
(`prior-baseline-vs-fixed.json`; also pinned as hardcoded goldens in
`tests/test_online_role_eval.py::test_populated_history_parity_with_pre_fix_baseline`):

| case | mHat / sigma | rates row0 | draw digest (seed 20261230) | baseline == v2 == legacy |
| --- | --- | --- | --- | --- |
| 12 rows | 25.1724 / 6.9927 | `[0.223754356864, 0.102033512744, 0.102033512744]` | `cc76dff7…` | yes |
| 2 rows | 24.1754 / 7.9019 | `[0.176931950295, 0.071054094864, 0.071054094864]` | `33d3551c…` | yes |
| 10 rows, return | 26.1769 / 6.334 | `[0.238929446033, 0.111921406436, 0.111921406436]` | `2551ff99…` | yes |

Count parameters and conversion match too; the evidence script compares every
numeric profile field and the minutes-draw sha256. The challenger path is
covered by `tests/test_challenger_prior.py::test_populated_history_profiles_identical_under_both_rules`
(thin r05, injury return v01, populated missing-bio m01: rates, conversion,
count parameters, metadata numerics and aligned draws bit-identical under both
rules; only version/rule labels differ).

Empty-history sums: baseline == legacy on every numeric field and draw digest
(`a5398673…`); corrected rates = 1× prior, count means = prior rates (≥ floor),
conversion identical, `mHat`/`sigma`/minutes draws identical. Challenger
fixture legacy runs reproduce the pre-fix expected medians for all 4 cases
(`49.7/29.0`, `19.02/24.75`, `24.6/33.25`, `21.17/13.0`).

## 5. Synthetic fixtures regenerated (data-free)

`implementation/prospective-2027/part-2-task-1/build_fixtures.py` regenerated
`model/fixtures/prospective-2027/prior/`:

| file | before | after | change |
| --- | --- | --- | --- |
| `example-prior-artifact.json` | `e317be6b…` | `e317be6b…` | byte-identical (fit/schema unchanged) |
| `cases.json` | `b9c9c7e5…` | `b9c9c7e5…` | byte-identical |
| `prior-artifact.schema.json` | `c4510e59…` | `c4510e59…` | byte-identical (`opening-role-prior-1`) |
| `expected.json` | `4bf04b32…` | `6e0be9c0…` | debut forecast/rates/counts corrected; per-case `archivedV1` blocks added; populated cases' resolution/rates/conversion/minutes/forecast unchanged |
| `README.md` | `5ecfe0e4…` | `73fd91d4…` | documents v2 rule and `archivedV1` |

Only `debut_zero_history` forecast changed: `fptsMedian 49.7→22.25`, `P10
20.25→8.68`, `P90 88.91→40.05`; `minutesMedian 29.0` unchanged. Populated
cases keep identical forecasts (`thin 19.02/24.75`, `return 24.6/33.25`,
`missing 21.17/13.0`) and identical resolution blocks. The new `archivedV1`
block stores the pre-fix profile rates/count parameters and forecast medians
per case; `FixtureTests` asserts the current default reproduces the corrected
block and the legacy path reproduces `archivedV1`, and that the debut's
corrected rates equal its resolved rates while `archivedV1` rates are 2×.
`model/fixtures/prospective-2027/prior/` has no `SHA256SUMS` and is not in
`model.fixture_integrity`'s active manifests; after regeneration
`model.fixture_integrity verify` reports `ok=true`, `problems=[]` (21
manifests / 106 entries / 6 sidecars / 2 JSON manifests). `hashes.json` in
Part II.1 keeps the v1 fixture hashes as a historical manifest (see §6).

## 6. Archived comparison reproducibility

State of the archived Task 2 online-role-updates run:

- Archived predictions/scorecards were generated with `online-role-eval-1`
  (`v1_double_empty`); only `pooled_fixed` and `online_update` are affected,
  only on zero-history cases. `hmm_*` and `recent_workload` are unaffected.
- The archived predictor/verify scripts now default to the legacy pin, so when
  the missing data is restored the same archived command lines reproduce the
  v1 predictions/state digests (no CLI change is required for the archived
  run). The timing batch uses the legacy-pinned d84d5e8 copy for the pre-patch
  predictor and the default-legacy live predictor for the patched predictor.
- Verified **without data**:
  - pre-fix baseline module vs legacy: empty-history profile numerics and
    draw digest identical; populated histories identical under v2 and legacy;
  - pre-fix committed fixture expected medians (from `git show
    c6a4104:...expected.json`) are reproduced by the legacy fixture path
    (`prior-baseline-vs-fixed.json` `challengerFixtureParity`);
  - `model.test_online_predict_timing` passes after the CLI/worker changes;
  - archived frozen evidence checksum list passes; archived source/predictor
    hashes unchanged.
- **Not executed (data-blocked):** full 87,153-case predictor rerun,
  `eval_online_20261230_verify.py`, timing batch. No claim that these were
  rerun; the archived `source-hashes.json`/`freeze.json` still record v1
  source bytes (including the old predictor/module hashes), and those
  historical records were intentionally not rewritten.

## 7. Part II.1 diagnostic — what a corrected rerun would change (analytic)

The replay DB, prepared cases, bios, labels, tuning and predictions are absent,
so **no fit/tune/diagnostic stage was run**. The following is derived from
archived v1 evidence (`slice-manifest.json`, `scorecard-with-controls/scorecard.json`,
`audit-cases.json`) only (`prior-baseline-vs-fixed.json`
`realDiagnosticAnalyticImpact`; `rerunPerformed=false`):

- **Affected cases:** 190/1,500 selected cases have `personalRowsAtOrigin == 0`
  — all are debuts (`earlyBucket=0`; 179 `final_validation`, 11
  `diagnostic_repeat`; outcome states 126 verified DNP, 37 unverified, **27
  verified played**). No non-debut zero-row cases. **523/550 matched outcomes
  are populated-history and bit-identical under v1/v2**; only the 27 matched
  debuts (4.909% of matched outcomes) change FPTS draws.
- **Minutes metrics invariant:** the empty branch changes only rates/count
  parameters; `mHat`, `sigma`, quarter rows (and the 16 zero-history
  `injuryReturn` cases' return-dispersion term) are unchanged, so minutes
  draws — and therefore minutes median MAE, coverage, widths and
  minutes-calibration — are identical for all 550 matched cases under v2.
- **Zero-history changes:** both arms' `fga2/fga3/fta` rates halve to their own
  resolved prior rates; count shapes become `e0·prior_rate` over `beta=e0`
  (expected count means = prior rates, subject to the 0.2 floor); conversion
  unchanged. Expected FPTS level drops for zero-history cases in both arms
  (synthetic fixture: broad 16.9→7.95, challenger debut 49.7→22.25); the
  paired contrast changes only through the difference between parent and
  stratum prior rate levels (2× difference → 1×).
- **Cohort rows with affected FPTS metrics** (matched cases in brackets):
  `all_matched` [550/27], `debut` [27/27], `first_through_fifth` [142/27],
  `final_validation` [262/26], `diagnostic_repeat` [288/1], `injury_return`
  [141/6], `injury_return_h0` [52/5], `injury_return_h1_5` [89/1].
  Unaffected: `appearance_2` [22], `appearance_3` [30], `appearance_4` [29],
  `appearance_5` [34], `appearance_6` [1], `true_rookie_6plus` [26],
  `established` [286], `missing_bio` [8]. Real metric deltas cannot be
  computed without regenerating the store/scorecards (data absent) and are
  not estimated.
- **Retained controls:** `scorecard-with-controls` retains v1
  `online_update`/`pooled_fixed` predictions (2× on zero-history cases); a
  corrected `broad_pool` (v2) matches retained `online_update` exactly on the
  523 populated matched cases but **not** on the 27 zero-history matched
  cases. To retain the control comparison, either re-run the retained Task 2
  arms under v2 (needs data), or pin the whole comparison to v1 for exact
  archived reproduction, or annotate/drop the equality claim for zero-history.
- **Tuning nuance:** archived Task 2 `eval_online_20261230_tune.py` computes its
  pooled NLL grid directly and already uses the once-only empty-history rate
  formula (`pred = prior` when rows empty), so `tuning.json` hyperparameters
  are consistent with v2. Part II.1 `tuning-shrinkage.json` was selected by
  `run_diagnostic.run_tuning` through `build_pooled_profile` /
  `build_challenger_profile` under v1 (2× on zero-history tuning cases); a
  corrected run should re-tune (`--stage all --refit-artifacts`) or annotate
  reuse of the frozen v1 shrinkage as a stale-selection caveat. The number of
  zero-history tuning cases is not recoverable without data.
- **Run instructions (when data is restored):**
  - archived v1 reproduction: `run_diagnostic.py --stage diagnostic` (default
    legacy rule, default evidence dir) — designed to append identical records
    (`appended=0 replayed=3000`); a regenerated `hashes.json` /
    `diagnostic-summary.json` would naturally differ in code hashes/rule labels
    and is not claimed byte-identical.
  - corrected v2 run: `run_diagnostic.py --stage all --refit-artifacts
    --prior-update-rule v2_single_empty --evidence-dir
    implementation/prospective-2027/part-2-task-1/fix5-prior/v2-evidence`
    (must be a fresh directory; never write v2 records into the immutable v1
    store).

## 8. Tests and checks

Pinned interpreter `model/.venv/bin/python`, `PYTHONDONTWRITEBYTECODE=1
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1`, project root.

| Module / check | Result |
| --- | --- |
| `model.test_online_role_eval` | 10 tests OK (5 new: zero-history prior-once; legacy 2× + pre-fix draw digest `a5398673…`; populated golden parity; rule validation + recent version label) |
| `model.test_challenger_prior` | 23 tests OK (debut now 1× resolved/prior rates + count means; legacy 2×; new populated both-rules parity; fixture `archivedV1` + prior-once assertions) |
| `model.test_online_predict_timing` | 4 tests OK |
| `model.test_challenger_rotation` | 61 tests OK (after `fix5-rotation` teammate completed regeneration; earlier transient failures were their in-flight edits, not this task) |
| `model.test_challenger_joint_weekly` | 31 tests OK |
| `model.test_pretip_grade` | 33 tests OK |
| `model.test_pretip_capture` | **at handoff time 15 tests: 2 failures + 1 skipped, both in `PretipServingUnitTest`, caused by concurrent Fix 1 edits in `model/pretip_capture.py`** (new guard: `explicit publication clock override ... available only in fixture clock mode`). This module was passing before the concurrent edit; it is outside this task's write scope and untouched by Fix 5b. Re-run after Fix 1 lands. |
| `model.test_challenger_duration` / `test_challenger_robust_workload` / `test_challenger_dispersion` | 15 / 18 / 26 tests OK |
| `model.test_challenger_sequence` | 3 errors: missing fixture `model/fixtures/prospective-2027/sequence/mini_coverage.sqlite3` (only `fixture.json` is checked in — pre-existing data-blocked, independent of this change) |
| `model.fixture_integrity verify` (CLI + `verify_project`) | at the earlier checkpoint (before a concurrent teammate added a new fixture package) `ok=true`, `problems=[]`: 21 manifests / 106 entries / 6 sidecars. At the final check: 22 manifests / 117 entries / 9 sidecars; **all 21 other manifests, all 9 sidecars and both JSON manifests pass**; sole failure is the newly added `model/fixtures/prospective-2027/successor/SHA256SUMS` (`build_fixture.py` listed `880436d8…` vs computed `f4aa242a…`; concurrent Part II.2/successor teammate mid-regeneration, outside Fix 5b scope). `model/fixtures/prospective-2027/prior/` has no SHA256SUMS; its 5 files match `prior-changed-files.json` |
| `sha256sum -c erratum-timing/frozen-evidence-sha256.txt` | 11/11 archived v1 files OK |
| predictor legacy-rule routing (data-free manual check, no DB: `_worker_init` + `_process_case` on synthetic prior pool) | `_WORKER["prior_update_rule"]` carries `v1_double_empty`/`v2_single_empty`; empty-history `online_update`/`pooled_fixed` draws differ between rules (`online_update` FPTS median 16.9 v1 vs 7.95 v2, matching goldens); populated-history `online_update` draws bit-identical; predictor/verify CLI defaults pinned to `LEGACY_PRIOR_UPDATE_RULE` |
| `prior-baseline-vs-fixed.py` | all parity checks true; output `6e42f10c…` |
| `build_fixtures.py` | deterministic regeneration; artifact unchanged `e317be6b…`, expected `6e0be9c0…` |

## 9. Changed / new files (hashes)

Full manifest with per-file change notes:
`prior-changed-files.json` (`7a78eaad…`). Report/handoff/manifest themselves
excluded from the manifest to avoid circular hashes; report `—`, handoff
`0698bc64cd550ffb8ff598d545155d1415e9cd09f914cbd2ce30c3fbc3b2d5ab`.

| Path | SHA-256 | Notes |
| --- | --- | --- |
| `model/online_role_eval.py` | `e3803e1c…` | core fix, constants, legacy switch; ~49,261 B (was `4d46c0a8…` v1) |
| `model/challenger_prior.py` | `025d8c4c…` | rule pass-through, docstring; `PRIOR_VERSION` unchanged |
| `tests/test_online_role_eval.py` | `5bd714f7…` | 5 new tests, populated goldens |
| `tests/test_challenger_prior.py` | `f290e9f9…` | updated debut test, populated parity, fixture `archivedV1` |
| `implementation/prospective-2027/part-2-task-1/build_fixtures.py` | `8345f98c…` | archivedV1 + profile fields + README note |
| `implementation/prospective-2027/part-2-task-1/run_diagnostic.py` | `680a9000…` | rule/evidence-dir/version strings |
| `implementation/scripts/eval_online_20261230_predict.py` | `f2758af0…` | legacy default + worker propagation + summary fields |
| `implementation/scripts/eval_online_20261230_verify.py` | `22d4fc56…` | legacy default + pass-through + report fields |
| `implementation/evaluation-run-20261230/online-role-updates/erratum-timing/timing-batch/commands.sh` | `e5f334e6…` | uses legacy-pinned d84d5e8 snapshot |
| `model/fixtures/prospective-2027/prior/expected.json` | `6e0be9c0…` | was `4bf04b32…`; debut + archivedV1 |
| `model/fixtures/prospective-2027/prior/README.md` | `73fd91d4…` | was `5ecfe0e4…` |
| `model/fixtures/prospective-2027/prior/example-prior-artifact.json` | `e317be6b…` | unchanged |
| `model/fixtures/prospective-2027/prior/cases.json` | `b9c9c7e5…` | unchanged |
| `model/fixtures/prospective-2027/prior/prior-artifact.schema.json` | `c4510e59…` | unchanged |
| `…/timing-batch/predictor-at-d84d5e8-legacy-prior.py` (new) | `24ee7ba8…` | original `predictor-at-d84d5e8.py` `80c2559f…` unchanged |
| `implementation/evaluation-run-20261230/online-role-updates/fix5-prior/README.md` (new) | see manifest `7a78eaad…` | versioned note |
| `implementation/evaluation-run-20261230/online-role-updates/fix5-prior/correction-record.json` (new) | see manifest | versioned record |
| `implementation/prospective-2027/part-2-task-1/fix5-prior/README.md` (new) | see manifest | analytic impact + rerun instructions |
| `implementation/prospective-2027/part-2-task-1/fix5-prior/correction-record.json` (new) | see manifest | v1 evidence hashes + v2 impact |
| `implementation/prospective-2027/part-1-fix-5/prior-baseline-vs-fixed.py` (new) | `3342f0b8…` | data-free parity/impact generator |
| `implementation/prospective-2027/part-1-fix-5/prior-baseline-vs-fixed.json` (new) | `6e42f10c…` | parity/impact output |
| `implementation/prospective-2027/part-1-fix-5/prior-empty-history-fix-handoff.md` (new) | `0698bc64…` | handoff |
| `implementation/prospective-2027/part-1-fix-5/prior-changed-files.json` (new) | `7a78eaad…` | this manifest |

Archived v1 evidence (all unchanged; selected key hashes): Part II.1
`prior-artifact.json` `29d405c5…`, `priors/*` `3b2e3360…`/`425e3af8…`/
`99ca1526…`/`29d405c5…`, store records `8b0ae6fa…`, manifest `aebfa2de…`,
scorecards `f5c2c929…`/`3bbd5994…`, `hashes.json` `60f53e85…`, `audit-cases`
`85c2d9d4…`, `cohort-tables` `5b448475…`, `minutes-calibration` `2df0bbf0…`,
`tuning-shrinkage` `2bdc6a27…`, `slice-manifest` `4b08c934…`, `leakage-audit`
`c6fdd3b4…`; Task 2 online-role-updates `source-hashes.json` `b8b9cfc6…`,
`replay-verification.json` `15a1e325…`, `freeze.json` `9ea4fcf2…`,
`final-summary.md` `e5f2c56d…`, `scorecard/scorecard.json` `b322d190…`,
`tables.md` `c67e5395…`, `predictor-at-d84d5e8.py` `80c2559f…`.

## 10. Data-blocked reruns and limitations

- `data/` is absent: replay DB (`data/eval/20261229/dec16-29/working/coverage.sqlite3`),
  bios (`data/eval/20261230/online-role-updates/player-bios/bios.jsonl.gz`),
  prepared cases (`cases.jsonl.gz`), prior pools (`priors/*.pkl`),
  predictions and case labels are missing. Consequently the archived Task 2
  predictor/verify/timing-batch and the Part II.1 fit/tune/diagnostic were
  **not rerun**; real-data v2 metrics, store/manifest reproduction, and the
  full-run zero-history case count are unknown/blocked. No synthetic value is
  presented as real evidence.
- The packed `prior-artifact.json`/`priors/*.json` were not refit; given the
  unchanged fit code and inputs they should be byte-identical, but refit was
  not executed (data absent).
- `model.test_pretip_capture` failures are concurrent Fix 1 work in
  `model/pretip_capture.py` (outside this task's scope); coordinate re-run.
- `model.fixture_integrity verify` global result is blocked only
  by the concurrently added `model/fixtures/prospective-2027/successor/SHA256SUMS`
  (`build_fixture.py` hash mismatch while that fixture package is still being
  regenerated by its owner); all other manifests/sidecars/JSON manifests pass
  and Fix 5b's synthetic `prior/` fixtures have no manifest.
- `model.test_challenger_sequence` fixture DB absent (pre-existing).

## 11. Open items for lead

1. With data restored: confirm archived reproduction (`run_diagnostic.py
   --stage diagnostic`, default legacy → `appended=0 replayed=3000`; predictor
   default legacy reproduces v1 prediction bytes; timing batch with pinned
   snapshot), then run the corrected v2 diagnostic into a fresh evidence dir
   (`--stage all --refit-artifacts --prior-update-rule v2_single_empty`) and
   regenerate retained Task 2 `online_update`/`pooled_fixed` controls under v2
   for the control comparison.
2. Re-run `model.test_pretip_capture` after Fix 1 stabilises.
3. Decide whether Part II.1 shrinkage should be re-tuned under v2 (recommended
   for a corrected real run) or reused with a stale-selection caveat.
4. Do not edit shared docs (`plan/*.md`, `implementation/README.md`) or other
   agents' files; no commit made.
