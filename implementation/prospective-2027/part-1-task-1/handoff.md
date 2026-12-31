# Part I.1 Task 1 handoff — Task 2 erratum, denominators and monotonic timing

**Owner:** `i1-erratum` (shared task board `task-2`, completed).
**Baseline:** source commit `d84d5e85300032ffa21d0ff630803e2f39f03aac`; frozen
Task 2 evidence preserved byte-exact.
**Full report:** [part-1-task-1-erratum-and-timing-20261230-181325.md](../../part-1-task-1-erratum-and-timing-20261230-181325.md)
**Erratum:** [erratum-20261230-181325.md](../../evaluation-run-20261230/online-role-updates/erratum-20261230-181325.md)
**Erratum revision:** revision 2 (2026-12-31) SHA-256 `80829daafce72334cb1c6bbd9252a67dc8276d5985fe3fa5fdefa9c7ff7da427`, applying independent-review corrections to erratum-only text (§3.4, §3.5, §4.3, §5 rows 4–6, 8, 9, 15); revision 1 (`d9dbe4a7…`) is preserved at commit `6d0ecab`. Frozen Task 2 evidence is unchanged.
**Evidence:** [erratum-timing/](../../evaluation-run-20261230/online-role-updates/erratum-timing/)

## What downstream/integration needs

1. **Corrected Task 2 reporting.** Use erratum §5 instead of the original
   wording where they differ. The main corrections:
   - `hmm_role_off` is **0.136 / 0.021 min better** (lower minutes median MAE)
     than `hmm_current`, not worse; the role signal **worsens** minutes median
     MAE. Role-off also beats `hmm_current` on FPTS CRPS (−1.44% / −1.65%).
     Role-off is a control: it fails the 25% false-breakout gate
     (61.34% / 70.00%) and focal debut coverage is inconclusive (0% = 0%).
   - `online_update` − `hmm_current` FPTS CRPS: confirmation **+0.008804
     (+0.28% worse)**, CI [−0.012670, +0.031276]; final validation
     **−0.031120 (0.9691% improvement < 1.0%)**, CI [−0.060546, +0.001288].
     Fails CRPS/paired-upper/minutes/false-breakout on both gate blocks; no
     decision change.
   - Availability denominators: scored blocks are **87,153 cases / 36,495
     authoritative eligible cases / 12,165 authoritative outcomes**. HMM arms
     cover 85,537/87,153 = **98.15%** of scored eligible cases and
     36,139/36,495 = **99.02%** of scored authoritative cases (candidates
     100%/100%). The frequently cited **76.02% / 76.77% of 47,538** include
     11,043 unpredicted development authoritative cases and are all-block
     ratios, not scored-block rates.
   - HMM unavailability: all 1,616 scored-block unavailable cases are
     `NO_PLAYED_HISTORY` — 1,028 true-rookie debuts (63.6%) + 588 non-rookie
     zero-history players (162 injury returns); authoritative 204/356 = 57.3%
     debut.
   - Focal cohorts (gate blocks): debut 199 authoritative cases / 98
     authoritative outcomes / 993 eligible cases / 447 eligible outcomes
     (HMM 0 on all, candidates 100%); early1to5 536 / 243 / 1,640 / 737;
     injuryReturn 8,082 / 2,694 / 16,224 / 5,408 with common matched 7,939
     cases / 2,661 outcomes (HMM 98.23% authoritative, 98.19% all eligible;
     candidates 100%); roleExpansion 7,690 / 3,725; roleContraction 6,208 /
     2,994.
   - Cohort metric denominators: original cross-season "own present" numbers
     for sustained opening start (hmm 647 vs candidates 678 cases) and injury
     returns (hmm 7,939 vs candidates 8,082) compare different case sets; use
     common-matched values (erratum §5 rows 8–10) for head-to-head statements.
     Absence-length numbers are common matched; h0 comparison previously mixed
     sets (correct common-matched h0: 3.240 vs 3.219 confirmation; 3.204 vs
     3.074 final; h5 unchanged 2.964 vs 3.055; 3.168 vs 3.229).
   - Minor: frozen plan hash in final-summary should be `f51f43de…` (not
     `54d74abc…`, a pre-freeze draft); two w80 rounding fixes (`hmm_dispersion`
     conf 12.839; `hmm_current` final 11.351); "1,736 s CPU" is per-group wall
     seconds over 173 initial-run groups (diagnostic rerun adds 323.597 s;
     total 2,059.810 s); "4,412 s" is the sum of the two `main()` elapsed
     times.
2. **Timing patch.** `implementation/scripts/eval_online_20261230_predict.py`
   now uses `time.perf_counter()` for `_run_origin` `started`, `elapsedSeconds`
   and `caseLoopSeconds` (previously `started = time.time()` and
   `caseLoopSeconds = time.time() − case_loop_started`, i.e. wall-clock epoch
   minus monotonic uptime ≈1.7986e9 s per origin group). `main()` was already
   monotonic. Predictions are unaffected: pre-patch vs patched on the same
   10-case sample produced byte-identical npz (all 134 keys; max draw diff
   0.0), and the patched sample output matches the retained merged predictions
   exactly for those case IDs. Patched SHA-256 `fcac98c5…`; original
   `80c2559f…`; diff `b535ce38…`.
3. **Do not re-run or "fix" the frozen summaries.** `caseLoopSeconds` in
   `predictions-initial-summary.json`, `predictions-summary.json`,
   `predictions-diagnostic-summary.json` and `predictions-merged-summary.json`
   is epoch-scale and superseded (values in erratum §4.2); the true full-run
   monotonic totals cannot be reconstructed from them. All other timing fields
   (`elapsedSeconds`, `evidenceAndModelAttachSeconds`, per-arm costs) are
   monotonic and valid.
4. **Regression test:** `PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1
   model/.venv/bin/python -m unittest model.test_online_predict_timing` →
   4 tests, OK (0.013 s). Symlink `model/test_online_predict_timing.py` added
   with the new test, per package convention.
5. **Legacy wording** (`plan/next-model-improvements-legacy.md`, Task 2
   paragraph) was not edited (outside I.1 write scope). Erratum §5.1 lists the
   qualifications to apply when the coordinator reconciles it: "beat the same
   fixed prior in every block" (point estimates yes; diagnostic week-block
   upper bound +0.0105 includes zero); "materially improved interval coverage"
   (large vs `hmm_current`, modest vs the same fixed prior); "over-dispersed"
   rookie prior (FPTS width only; minutes narrower/better MAE/lower coverage).
   No arithmetic error in the legacy paragraph.

## Changed/new files (this assignment)

- Modified: `implementation/scripts/eval_online_20261230_predict.py`
  (timing-only, 5 insertions / 3 deletions).
- New: `tests/test_online_predict_timing.py`,
  `model/test_online_predict_timing.py` (symlink),
  `implementation/evaluation-run-20261230/online-role-updates/erratum-20261230-181325.md`,
  `implementation/evaluation-run-20261230/online-role-updates/erratum-timing/**`,
  `implementation/part-1-task-1-erratum-and-timing-20261230-181325.md`,
  this handoff.
- Untouched: all frozen Task 2 evidence (`final-summary.md`,
  `evaluation-plan.md`, `freeze.json`, `source-hashes.json`,
  `replay-verification.json`, `predictions*.json`, `case-manifest/*`,
  `scorecard/*`), `plan/tasks.md`, `plan/plan.md`, legacy docs, other agents'
  files. No git commit/push.

## Verification commands

```sh
cd /home/aether/Documents/fantasy/fantasy-projections
git diff --quiet d84d5e8 -- implementation/evaluation-run-20261230/online-role-updates/{final-summary.md,evaluation-plan.md,freeze.json,source-hashes.json,replay-verification.json,predictions-summary.json,predictions-diagnostic-summary.json,predictions-initial-summary.json,case-manifest,scorecard}   # exit 0
PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 model/.venv/bin/python -m unittest model.test_online_predict_timing -v
PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 model/.venv/bin/python implementation/evaluation-run-20261230/online-role-updates/erratum-timing/recompute_from_raw.py
```

## Open items

- Coordinator/reviewer: apply erratum §5/§5.1 wording when reconciling the
  Task 2 report/legacy paragraph; decide whether to annotate
  `case-manifest/manifest.json`'s pre-freeze plan hash in a future provenance
  pass (not edited here).
- No further Part I.1 engineering work is pending. Full-suite validation is a
  coordinator/integration responsibility; the working tree carries concurrent
  package-rename and other-part edits from other agents.
