# Backtest-only model evaluation completion (2026-12-29)

**Status: complete for the user-directed backtest-only scope. No candidate is
activated.** On 2026-12-29 the user directed that the scheduled prospective
capture be skipped and that the evaluation continue with the existing
rolling-origin backtest evidence. The scheduled confirmation and holdout
capture tasks were deleted and no official capture or future collection was
started. This report finalizes the evaluation on the retained OOF evidence; it
does not claim confirmation or holdout evidence and does not open protected
outcomes.

## Scope and authority

- Goal: complete the model evaluations in `plan/tasks.md` under the available
  historical evidence.
- The user accepted the backtest methodology and directed skipping the
  scheduled prospective capture.
- This completion is **diagnostic/non-authoritative** at the historical
  provenance level, for the reasons recorded below. It makes no activation or
  production-default change.
- The released default remains
  `quarter-role-closing-6`.

## Method confirmation

The direct and forest backtests are rolling-origin out-of-fold evaluations.
Each fold was fit only on historical training cases and evaluated on cases
whose origins and target dates came later. The retained manifests record all
of the following checks as true for folds 1-6:

- static fit cutoff strictly before the earliest validation origin;
- all training origins strictly before the fit cutoff;
- all training target dates at or before the conservative target-date limit;
- no case-ID overlap and no outcome-ID overlap between training and validation;
- earlier-block calibration labels strictly before the validation origin;
- validation target dates within their declared windows.

The static fit cutoffs and effective training ends are:

| Fold | Static fit cutoff (UTC) | Effective training target-date end | Earliest validation origin (UTC) |
|---:|---|---|---|
| 1 | `2025-12-25T11:59:59.999999Z` | 2025-12-24 | `2025-12-25T12:00:00Z` |
| 2 | `2026-01-22T11:59:59.999999Z` | 2026-01-21 | `2026-01-22T12:00:00Z` |
| 3 | `2026-02-19T11:59:59.999999Z` | 2026-02-18 | `2026-02-19T12:00:00Z` |
| 4 | `2026-03-19T11:59:59.999999Z` | 2026-03-18 | `2026-03-19T12:00:00Z` |
| 5 | `2026-10-13T11:59:59.999999Z` | 2026-09-30 | `2026-10-13T12:00:00Z` |
| 6 | `2026-10-22T11:59:59.999999Z` | 2026-10-21 | `2026-10-22T12:00:00Z` |

Fold 5 has no training cases after 2026-04-12 because the diagnostic dataset
has a seasonal gap; its effective training end is the legacy 2026-09-30 end,
and its cutoff still precedes every validation origin. The score and box
mixtures were fit on folds 1-4 only and evaluated frozen on folds 5-6. Direct
hyperparameters were predeclared from earlier tuning and were not retuned on
folds 5-6.

Limitation: the feature dataset `pit-ml-features-2` is a retrospective
reconstruction from current final database rows and lacks corrected per-case
`inputProvenance`. The model-fit, label, calibration, and mixture-cutoff
discipline is verified; a fully certified point-in-time feature reconstruction
is not available. These results are therefore diagnostic, not release-gate or
authoritative point-in-time evidence.

## Independent recomputation (2026-12-29)

The retained outputs were recomputed to temporary/verification outputs without
changing the retained artifacts:

```bash
cd /home/aether/Documents/fantasy/fantasy-projections

PYTHONDONTWRITEBYTECODE=1 fantasy_projections/.venv/bin/python \
  implementation/scripts/eval_common_scorecard_v2.py \
  --output-dir /tmp/backtest-verify-20261229/scorecard-oof \
  --report /tmp/backtest-verify-20261229/scorecard-oof-report.md

PYTHONDONTWRITEBYTECODE=1 fantasy_projections/.venv/bin/python \
  implementation/scripts/eval_cohort_1268_vs_comparator.py \
  --output-dir data/eval/20261227/backtest-verify-20261229 \
  --report data/eval/20261227/backtest-verify-20261229/cohort-1268-scorecard-report.md
```

- The recomputed common-scorecard `metrics.json` was byte-identical to the
  retained file, SHA-256
  `79fcfb0d553bafdf48c1a65efff8312a60bada0ef78564efee8db9a0d56f05d7`.
- The comparator gate recomputation reproduced the retained paired difference
  and gate verdict: primary gate false, secondary gate false, development
  launch gate false, and activation disallowed.

## Development folds 5-6 results

Universe: **12,050 cases / 4,057 distinct outcomes / 7 ISO weeks**, common to
direct, forest, recent reference, and composed. Weights are the case weights;
all values are diagnostic.

| Arm | CRPS | Median MAE | Coverage 50% | Coverage 80% |
|---|---:|---:|---:|---:|
| direct | 3.289394 | 4.602171 | 0.5440 | 0.8315 |
| forest | 3.268076 | 4.618967 | 0.5033 | 0.8052 |
| composed | 3.254636 | 4.580761 | 0.4510 | 0.7372 |
| recent reference | 3.775836 | 5.209780 | 0.4083 | 0.6939 |
| base 3-arm score mixture | 3.256126 | 4.569425 | 0.5398 | 0.8330 |
| extended 4-arm score mixture | 3.231504 | 4.553633 | 0.5047 | 0.8013 |
| coherent-box mixture (forest+composed) | 3.222759 | — | — | — |

The composed head has lower CRPS than direct and forest on this common
development universe, but its 50%/80% coverage is materially below nominal.
The score mixtures are not coherent-box ensembles; the coherent-box mixture is
reported separately and is research-only. The extended mixture was fit on
folds 1-4 and evaluated frozen on folds 5-6.

Key paired CRPS differences on folds 5-6:

- direct minus forest: `+0.021317` (95% CI `[-0.008331, +0.048322]`) —
  inconclusive between direct and forest;
- forest minus composed: `+0.013440` (`[-0.016724, +0.042896]`) —
  inconclusive between forest and composed;
- extended 4-arm mixture minus composed: `-0.023132`
  (`[-0.047679, -0.009402]`);
- extended 4-arm mixture minus forest: `-0.036572`
  (`[-0.060311, -0.015611]`).

The single-cutoff fold-6 check for the fixed fold-6 artifacts used 9,504
cases / 3,175 outcomes / 6 ISO weeks and gave CRPS: direct `3.245426`,
forest `3.225673`, composed `3.192252`, base 3-arm mixture `3.217381`, and
extended 4-arm mixture `3.184840`. Fold 6 was trained with the cutoff above
and evaluated on later validation dates.

## Released-comparator diagnostic and gate verdict

The only matched released-comparator run remains the 1,268-case Task 7
diagnostic cohort (1,268 outcomes, 7 ISO weeks). The candidate CRPS was
`3.268032` versus the diagnostic comparator `3.266629`, a paired difference of
`+0.001402563` with a 95% week-block bootstrap interval of
`[-0.052786, +0.053907]`.

The gate audit failed:

- development minimum is 8 ISO weeks; the cohort has 7;
- CRPS improvement was `-0.043%`, below the required `+1%`;
- the bootstrap upper endpoint was positive, not below zero;
- secondary gates failed for pinball, per-threshold strict Brier, and Lock-In
  calibration;
- the comparator is classified
  `non_authoritative_uncalibrated_diagnostic`: 1,265 of 1,268 cases fell back,
  only 3 were usable, and it is not a verified production reference.

**Verdict:** no candidate passes the predeclared development gate, and the
available diagnostic comparison supports keeping the released model. No model
is activated and no production default changes. Confirmation, holdout, and
Lock-In gates remain uncollected/pending; the user directed skipping the
prospective capture, so no confirmation or holdout verdict is claimed.

## Evidence

- Common OOF scorecard:
  `data/eval/20261227/scorecard-oof/metrics.json`
  (SHA-256 `79fcfb0d553bafdf48c1a65efff8312a60bada0ef78564efee8db9a0d56f05d7`)
  and
  `implementation/evaluation-run-20261227/scorecard-oof-report.md`.
- Task 7 comparator scorecard:
  `data/eval/20261227/cohort-1268-scorecard/scorecard.json`
  (SHA-256 `3d94fe8c55b6f7f59cbf64f28a59113d754b1460ce2ff7df181d473d58f43d5a`)
  and
  `implementation/evaluation-run-20261227/cohort-1268-scorecard-report.md`.
- Fold metadata:
  `data/eval/20261227/direct-oof/manifest.json`
  (SHA-256 `3353f22321addfa62dad673838f50b64798c6a3085f784e43f4d73edfa329dee`)
  and
  `data/eval/20261227/forest-oof/manifest.json`
  (SHA-256 `551c8c405eaf71b5e00d6a69720ec00e302410fc3b6de329abc159062ee385ac`).
- Dataset manifest:
  `data/eval/20261227/v2-diagnostic-full/manifest.json`
  (SHA-256 `3c5cc071c5e38d51290036be7872b47c962f1bae3257e01891012f1108b6d580`).
- Prior status and limitations:
  `implementation/evaluation-status-20261227.md`.
- The prospective Stage 2 capture package remains retained but is not scheduled
  and has no official capture.
