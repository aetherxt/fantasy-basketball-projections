# Part I.1 — Task 2 reporting reconciliation and elapsed-timing repair

**Assignment:** Part I.1, task 1 (`plan/tasks.md` §"1. Reconcile Task 2 reporting
and repair elapsed timing"); shared task board `task-2` (owner `i1-erratum`).
**Date (UTC):** 2026-12-30T18:13:25Z (filename timestamp `20261230-181325`).
**Source baseline:** `d84d5e85300032ffa21d0ff630803e2f39f03aac` (HEAD at batch
start).
**Evidence class:** retrospective audit/correction; non-authoritative.
`activationAllowed=false` for every arm; no serving default changed; the
original decision stands.

## Deliverables

| Deliverable | Path |
| --- | --- |
| Erratum (authoritative correction) | [erratum-20261230-181325.md](../evaluation-run-20261230/online-role-updates/erratum-20261230-181325.md) |
| Raw recomputation script + results | [recompute_from_raw.py](../evaluation-run-20261230/online-role-updates/erratum-timing/recompute_from_raw.py), [recompute-results.json](../evaluation-run-20261230/online-role-updates/erratum-timing/recompute-results.json) |
| Scorecard extract + erratum tables | [extract_scorecard_claims.py](../evaluation-run-20261230/online-role-updates/erratum-timing/extract_scorecard_claims.py), [build_erratum_tables.py](../evaluation-run-20261230/online-role-updates/erratum-timing/build_erratum_tables.py), [erratum-tables.json](../evaluation-run-20261230/online-role-updates/erratum-timing/erratum-tables.json) |
| Frozen-evidence hash audit | [frozen-evidence-sha256.txt](../evaluation-run-20261230/online-role-updates/erratum-timing/frozen-evidence-sha256.txt) |
| Timed-batch evidence | [erratum-timing/timing-batch/](../evaluation-run-20261230/online-role-updates/erratum-timing/timing-batch/) (`commands.sh`, `sample-cases.jsonl.gz`, `predictor-at-d84d5e8.py`, `pre-patch-summary.json`, `patched-summary.json`, `pre-patch-run.log`, `patched-run.log`, `comparison.json`, `timing.patch`) |
| Timing patch | [implementation/scripts/eval_online_20261230_predict.py](../scripts/eval_online_20261230_predict.py) (timing-only; 5 insertions / 3 deletions) |
| Regression test + package symlink | [tests/test_online_predict_timing.py](../../tests/test_online_predict_timing.py); `model/test_online_predict_timing.py -> ../tests/test_online_predict_timing.py`; [test-output.txt](../evaluation-run-20261230/online-role-updates/erratum-timing/test-output.txt) |
| Handoff note | [prospective-2027/part-1-task-1/handoff.md](../prospective-2027/part-1-task-1/handoff.md) |

## Result summary

### 1. Exact recomputation and criteria verdicts (recomputed from raw retained draws)

`recompute_from_raw.py` reproduces the frozen scorecard exactly: headline
metrics max abs diff `0.000e+00`; all 6 paired contrasts × 19 metrics × 3
scored blocks, week-block and player-cluster, max abs diff `1.42e-13`; all 27
cohorts × 6 contrasts × 12 metrics × 3 blocks max abs diff `1.62e-13`; 0
present/usable mismatches against `case-labels.jsonl.gz`.

- **`hmm_role_off` − `hmm_current` minutes median MAE:**
  confirmation **−0.136263** min (5.224830 − 5.361093; −2.5417%), week-block
  95% CI [−0.236990, −0.058042], player [−0.207066, −0.068836];
  final validation **−0.021183** min (5.255582 − 5.276765; −0.4014%),
  week-block CI [−0.064628, +0.018923], player [−0.079153, +0.031307].
  Role-off is **better** on minutes median MAE; the current role HMM signal
  **worsens** it by 0.136/0.021 min. The original sentence ("role-off is
  0.136/0.021 minutes worse") is sign-reversed; the frozen table's negative
  values are correct. Role-off meets the "not worse than +0.5%" criterion
  (−2.54% / −0.40%). It also meets the CRPS improvement criterion
  (−1.4436% / −1.6493%; upper bounds −0.030276 / −0.034444), but as a control
  fails the 25% false-breakout gate (61.34% / 70.00%) and is inconclusive on
  focal-cohort coverage (debut 0% = 0%).
- **`online_update` − `hmm_current` FPTS CRPS:**
  confirmation **+0.008804** (3.183473 − 3.174669; **+0.2773% worse**;
  week-block CI [−0.012670, +0.031276]; player [−0.019251, +0.038578]);
  final validation **−0.031120** (3.179907 − 3.211027; **+0.9691% improvement**;
  week-block CI [−0.060546, +0.001288]; player [−0.072045, +0.008651]).
  Fails both blocks: confirmation is worse, not ≥+1.0% improvement, and upper
  bound positive; final validation improves 0.9691% < 1.0% (absolute
  improvement 0.0311196 vs required 0.0321103; shortfall 0.0009907 CRPS /
  0.0309 pp) and upper bound +0.001288 includes zero. The summary's "0.97% /
  required 1.0%" and "+0.0013 includes zero" are correct as rounded values.
  `online_update` also fails minutes MAE (+1.6219% / +3.0864% > 0.5%) and
  false-breakout (60.89% / 67.01% > 25%); passes Brier (+0.000718 / −0.000804),
  all four coverage-error checks (improve by 5.7–30.8 pp), online-vs-fixed
  (+6.65% / +14.50%; upper −0.177275 / −0.392825), and per-block ≥90%
  coverage (100% / 100%). `hmm_dispersion` passes confirmation calibration
  (CRPS +0.18%, Brier −0.000251, mean abs 80% coverage error 0.187484 →
  0.070774) and fails final validation on CRPS +1.0260% and Brier +0.001492.
  No candidate earns a larger prospective test. Decision unchanged.

### 2. Corrected forecast-availability denominators

- Eligible cases: **116,325** prepared = 29,172 development (tuning-only, not
  predicted) + **87,153 scored-block** (confirmation 48,738; final 30,831;
  diagnostic 7,584). Distinct outcomes 38,775 (all) / 29,051 (scored).
- Scored-block authoritative eligible: **36,495 cases / 12,165 distinct
  outcomes** (confirmation 18,654 / 6,218; final 14,667 / 4,889; diagnostic
  3,174 / 1,058); provisional 35,145 cases; verified DNP 15,513; missing 0.
- Per-arm scored-block availability:
  - HMM arms: **85,537 / 87,153 = 98.1458%** all eligible; **36,139 / 36,495
    = 99.0245%** authoritative (356 unavailable; 1,616 unavailable overall);
    outcomes with ≥1 usable origin 12,092 / 12,165 = 99.400% authoritative
    (28,679 / 29,051 = 98.720% all eligible); all-origins usable 11,990
    (98.561%) / 28,321 (97.487%); none usable 73 (0.600%) / 372 (1.280%).
  - Candidate arms: **87,153 / 87,153 = 100%** all eligible and **36,495 /
    36,495 = 100%** authoritative; all outcomes 100%.
- The original "76.02% / 76.77% of 47,538" are all-block authoritative ratios
  whose denominator includes **11,043 unpredicted development authoritative
  cases** counted as unavailable; they are not scored-block availability.
  Corrected scored-block rates: HMM **99.02%** and candidates **100%**
  (all scored-block eligible: 98.15% vs 100%). Per gate block: HMM 18,473 /
  18,654 = 99.03% and 14,497 / 14,667 = 98.84%; candidates 100%.
- Focal cohorts (gate blocks; case/outcome/availability): debut 993 eligible /
  447 outcomes / 199 authoritative / 98 authoritative outcomes — HMM 0
  everywhere (0/199, 0/98, 0/993, 0/447), candidates 100% everywhere;
  early1to5 1,640 / 737 / 536 / 243 — all arms 100%; injuryReturn 16,224 /
  5,408 / 8,082 / 2,694, common matched 7,939 cases / 2,661 outcomes — HMM
  7,939/8,082 = 98.23% authoritative and 15,931/16,224 = 98.19% all eligible,
  candidates 100%, per-block HMM 97.80% (4,988/5,100) and 98.96%
  (2,951/2,982); roleExpansion 7,690 / 3,725 (all arms 100%; all eligible
  16,467 / 7,803); roleContraction 6,208 / 2,994 (all arms 100%; all eligible
  13,500 / 6,386). Full per-block and scored-block breakdowns and distinct
  outcome sets are in the erratum §3.5.
- HMM unavailability composition: all 1,616 scored-block unavailable cases are
  `NO_PLAYED_HISTORY`; **1,028 true-rookie debuts** (63.6%; 204/356 = 57.3% of
  authoritative unavailable) + **588 non-rookie zero-history players** (162
  injury returns, 426 others). Original "gap concentrated in zero-history
  debuts" is directionally right but incomplete; all unavailable are
  zero-history and 36.4% are not debuts.
- Common matched = HMM usable authoritative scored cases exactly (36,139);
  common matched weight sums 6,157.667 (confirmation) and 4,832.333 (final),
  below distinct outcome counts because 44 / 57 outcomes have only 1–2 usable
  origins.

### 3. Elapsed-time defect and patch

Original `_run_origin` mixed `started = time.time()` with
`case_loop_started = time.perf_counter()` and reported `elapsedSeconds =
time.time() − started` (wall − wall; plausible but non-monotonic) and
`caseLoopSeconds = time.time() − case_loop_started` (**wall epoch − monotonic
uptime**, ≈1.7986e9 s per origin group). `evidenceSeconds`, per-arm timings and
`main()`'s `elapsedSeconds` were already `perf_counter − perf_counter` and
correct. No prediction depends on any clock.

Retained artifacts confirm the bug: `caseLoopSeconds` =
311,157,060,562.538 s over 173 groups (avg 1,798,595,725.8/group) in
`predictions-initial-summary.json` / base `predictions-summary.json`, and
34,173,318,851.689 s over 19 groups (avg 1,798,595,729.0/group) in
`predictions-diagnostic-summary.json` / override; per-group values are the
Unix epoch (~1.7986e9 at the 2026-12-30 run) minus ~8,100–8,900 s of monotonic
uptime. The true full-run monotonic case-loop totals are not recoverable from
the frozen summaries; the field is superseded. Original reports/artifacts
remain unchanged.

Patch: both reads now use `time.perf_counter()`; `main()` unchanged.
- Original predictor SHA-256: `80c2559f8a8b66d03f1e66a080b33dfd3e594db3a7d1bea5c6560ed792d2ee49`
- Patched predictor SHA-256: `fcac98c5baf7260b71a64ee0ad96a16d4298a88358b245a579fe1d8a30e347bb`
  (diff `b535ce3878beda496d8d4368cf2e927e43fe5fd39bc04079d62ce9c0e4fe9124`).

### 4. Timed batch (10 cases, 2 confirmation origin groups, `--workers 2`)

Patched vs pre-patch (`d84d5e8`) and vs retained merged predictions:

| Metric | Pre-patch | Patched |
| --- | ---: | ---: |
| summary `elapsedSeconds` (main, perf_counter) | 29.758 | 28.763 |
| `evidenceAndModelAttachSeconds` | 12.264 | 11.856 |
| `caseLoopSeconds` | **3,597,294,841.845** (~1.799e9/group) | **1.761** |
| per-group `[predict] … t=` | 7.020 s / 7.149 s | 6.774 s / 6.907 s |
| arm ms/case (hmm_current, hmm_role_off, hmm_dispersion, recent_workload, pooled_fixed, online_update) | 31.73, 29.56, 9.18, 35.18, 36.21, 36.39 | 30.62, 27.84, 9.19, 35.02, 35.00, 34.08 |

- All patched timings nonnegative/plausible; per-arm costs match the frozen
  full-run 9.2–40.0 ms/case.
- **Pre-patch vs patched:** all **134/134** output arrays identical (max abs
  draw diff 0.0); output npz SHA-256 identical
  `ca8570e91caad7a14820b24265a43ff774902fc9ef8efbe2b7cd2f0699dad0d0`.
- **Patched vs retained `predictions-merged.npz`** for the same 10 case IDs:
  all **134/134** arrays identical (score/minutes draws, presence, status,
  basis, reason, opportunity means/medians, caseIds, block); max abs draw diff
  0.0.
- Sample statuses: HMM arms 8 usable + 2 unavailable (the two debut cases,
  `NO_PLAYED_HISTORY`); candidates 10 usable.

### 5. Regression test

`tests/test_online_predict_timing.py` (+ symlink `model/test_online_predict_timing.py`),
4 tests: monotonic-only `_run_origin` timing (wall clock raises if read; exact
values), wall-clock backward jump cannot make timing negative/epoch-sized,
fixed-seed output determinism, and `main()` end-to-end summary aggregation
(plausible `caseLoopSeconds=1.0`, `evidenceAndModelAttachSeconds=0.5`, arm
ms/case). Command and result:

```sh
PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 model/.venv/bin/python \
  -m unittest model.test_online_predict_timing -v
# Ran 4 tests in 0.013s — OK
```

The tests encode the repaired behavior and fail on the original formula. No
existing test was modified; unrelated concurrent baseline/package-rename
changes were not touched.

### 6. Narrative corrections

The erratum §5 lists 21 corrected/superseded statements with quoted originals:
the sign-reversed minutes sentence; the Tradeoffs sentence ("slightly improves
minutes median error"); the stale plan hash; "116,325 scored cases"; the
76.02%/76.77% denominator; "gap concentrated in debuts"; the player-cluster
"same signs" overstatement (`hmm_dispersion` final CRPS exception); the
per-minute opportunity causal explanation; debut over-dispersion qualification;
injury-return and sustained-opening-start cross-season denominators
(own-present vs common matched); absence-length and h0 denominators; stable
role counts; runtime "CPU"/merged elapsed wording; two rounding fixes
(`hmm_dispersion` conf FPTS w80 12.839 not 12.840; `hmm_current` final FPTS
w80 11.351 not 11.352); and the legacy Task 2 paragraph qualifications in
`plan/next-model-improvements-legacy.md` (not edited; outside write scope).

## Changed files

| Path | Change | SHA-256 (after) |
| --- | --- | --- |
| `implementation/scripts/eval_online_20261230_predict.py` | modified: timing-only patch (`_run_origin` both reads `perf_counter`) | `fcac98c5baf7260b71a64ee0ad96a16d4298a88358b245a579fe1d8a30e347bb` |
| `tests/test_online_predict_timing.py` | new | `a362f1dccd6c0adabea20e88bd761a3f68992aebb7078e9c1c61411ed0b2aacb` |
| `model/test_online_predict_timing.py` | new symlink → `../tests/test_online_predict_timing.py` | — |
| `implementation/evaluation-run-20261230/online-role-updates/erratum-20261230-181325.md` | new | `80829daafce72334cb1c6bbd9252a67dc8276d5985fe3fa5fdefa9c7ff7da427` (revision 2 after review; revision 1 `d9dbe4a7…` at commit `6d0ecab`) |
| `implementation/evaluation-run-20261230/online-role-updates/erratum-timing/**` | new evidence (scripts, JSON, logs, batch, test output) | see per-file hashes below |
| `implementation/part-1-task-1-erratum-and-timing-20261230-181325.md` | new (this report) | — |
| `implementation/prospective-2027/part-1-task-1/handoff.md` | new | — |

Key evidence hashes:

| File | SHA-256 |
| --- | --- |
| `erratum-timing/recompute-results.json` | `1ee0226a15d8927e6ebf7f5a50fb0cc7e8f6c36c023b95f11e03bea560a8ff46` |
| `erratum-timing/erratum-tables.json` | `2de8f31cb3beb6ffbfa4030ed1420e6152dbe7eb12d70c787f3a745efc55f9c3` |
| `erratum-timing/frozen-evidence-sha256.txt` | `8b71506e94c1419e96b5948903681446b91aa1f3e245a172f4adf25b9f51654e` |
| `erratum-timing/test-output.txt` | `d2a5dfa246193fd32e01cda47b53655561904152a1757551740551565aa5ad41` |
| `erratum-timing/timing-batch/comparison.json` | `2ae7ffd7c8cd7d14288dd3129aee5e27acf73c8fc2008031914efed69302bab8` |
| `erratum-timing/timing-batch/timing.patch` | `b535ce3878beda496d8d4368cf2e927e43fe5fd39bc04079d62ce9c0e4fe9124` |
| `erratum-timing/timing-batch/sample-cases.jsonl.gz` | `8920c8f8fa4d73f64e9aea0583f0b48b1e889aca432b1a984b889807a407590a` |
| `erratum-timing/timing-batch/predictor-at-d84d5e8.py` | `80c2559f8a8b66d03f1e66a080b33dfd3e594db3a7d1bea5c6560ed792d2ee49` |
| `erratum-timing/timing-batch/commands.sh` | `3b22ce4cc089107cac0dd3b743ab3670de79b1e5e2723be56823652d9a4ee8d4` |
| `erratum-timing/timing-batch/compare_batch.py` | `c14b3767a4990f40647b10347fded105fbef6aa55bf53333d711714414dc9423` |
| `erratum-timing/recompute_from_raw.py` | `f27e6d12627d39a75c359f378aebd1f664ebb2c54f0c0f76f95e47f9e8994a51` |
| `erratum-timing/extract_scorecard_claims.py` | `a78800cb42c7d8bb0ad01c57bb425474e89aaa8cc1e959b157a715208f1b423b` |
| `erratum-timing/build_erratum_tables.py` | `1d102e7ec046ff586962c3e246dc0d424ccea54da2207bbaac98fef04997df22` |

Frozen evidence SHA-256 values verified unchanged (see erratum §1.2 and
`erratum-timing/frozen-evidence-sha256.txt`); `git diff --quiet d84d5e8 --`
over all frozen evidence paths exits 0.

## Exact commands run

```sh
cd /home/aether/Documents/fantasy/fantasy-projections
# 1. Extract frozen scorecard claims:
PYTHONDONTWRITEBYTECODE=1 python3 implementation/evaluation-run-20261230/online-role-updates/erratum-timing/extract_scorecard_claims.py
# 2. Recompute from raw case labels + retained merged predictions (~31 s):
PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 model/.venv/bin/python implementation/evaluation-run-20261230/online-role-updates/erratum-timing/recompute_from_raw.py
# 3. Build exact arithmetic tables / hashes / bug-scale evidence:
PYTHONDONTWRITEBYTECODE=1 python3 implementation/evaluation-run-20261230/online-role-updates/erratum-timing/build_erratum_tables.py
# 4. Timed batch (pre-patch vs patched vs retained; ~90 s total):
bash implementation/evaluation-run-20261230/online-role-updates/erratum-timing/timing-batch/commands.sh
# 5. Regression test:
PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 model/.venv/bin/python -m unittest model.test_online_predict_timing -v
# 6. Frozen evidence integrity:
git diff --quiet d84d5e8 -- implementation/evaluation-run-20261230/online-role-updates/{final-summary.md,evaluation-plan.md,freeze.json,source-hashes.json,replay-verification.json,predictions-summary.json,predictions-diagnostic-summary.json,predictions-initial-summary.json,case-manifest,scorecard}
```

Scratch (`/tmp/i1-batch.*`, logs) was removed after evidence was copied into
`erratum-timing/timing-batch/`; no large retained inputs were copied or
modified.

## Remaining work / open items

- The coordinator/reviewer should apply the corrected statements in erratum §5
  (and the legacy paragraph qualifications §5.1) when reconciling Task 2
  reporting; the frozen originals remain byte-exact for provenance.
- `final-summary.md` line 8–9's stale plan hash and `case-manifest/manifest.json`
  pre-freeze `evaluationPlan`/module/script hashes are documented, not edited.
- Exact true full-run monotonic `caseLoopSeconds` cannot be reconstructed from
  the frozen summaries; future runs record the correct field. The original
  `caseLoopSeconds` values in the retained summaries are superseded.
- No further model/cohort/criteria work is pending for Part I.1; no candidate
  decision changes. This assignment did not commit/push (per instructions);
  the working tree also contains concurrent package-rename edits by other
  agents under `model/`, `tests/`, `plan/` that are not part of this
  assignment.
