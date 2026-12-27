# Retrospective earlier-fold OOF count-head evaluation

**Status:** completed, retrospective diagnostic only. No activation, promotion, or authoritative claim is made.

## Objective

Determine and execute earlier-fold out-of-fold non-shooting count-head (OREB/DREB/AST/STL/BLK/TOV) evaluations for folds 1-6 using `data/eval/20261227/v2-diagnostic-full` (pit-ml-features-2) and the read-only database reference. The dataset lacks corrected inputProvenance; the corrected `fit-counts-oof` path was therefore not used, and the legacy `ml_counts` fold APIs were used instead.

## Exact command

```bash
cd /home/aether/Documents/fantasy/fantasy-projections && PYTHONDONTWRITEBYTECODE=1 /home/aether/Documents/fantasy/fantasy-projections/fantasy_projections/.venv/bin/python implementation/scripts/eval_counts_oof_v2.py --input data/eval/20261227/v2-diagnostic-full --output-dir data/eval/20261227/counts-oof --folds 1,2,3,4,5,6 --draw-count 320 --scoring primary --exposure-dir data/eval/20261227/minutes-oof --report implementation/evaluation-run-20261227/counts-oof-report.md --resume --include-diagnostic
```

Interpreter: `/home/aether/Documents/fantasy/fantasy-projections/fantasy_projections/.venv/bin/python`

## Fold protocol and counts

Effective static fit cutoff = the earlier of earliest validation ORIGIN minus 1 microsecond and legacy `trainEnd` end-of-day minus 1 microsecond; training labels are capped at the cutoff date minus 1 UTC day. Folds 1-4, fold 6 and the diagnostic block are origin-bound; fold 5 is legacy-trainEnd-bound (2026-09-30T23:59:59.999999Z, training targetDate <= 2026-09-29, matching minutes-oof).

| Fold | Legacy trainEnd | Earliest validation origin | Static fit cutoff | Max training targetDate | Val cases | Legacy train cases | Static train cases | Excluded from legacy | Played train rows | Evaluated played cases | Exposure |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | 2025-12-31 | 2025-12-25T12:00:00+00:00 | 2025-12-25T11:59:59.999999+00:00 | 2025-12-24 | 16398 | 38799 | 34596 | 4203 | 28998 | 13494 | minutes_oof_explicit_shared_exposure_fixture |
| 2 | 2026-01-28 | 2026-01-22T12:00:00+00:00 | 2026-01-22T11:59:59.999999+00:00 | 2026-01-21 | 13167 | 55197 | 51195 | 4002 | 42750 | 10926 | minutes_oof_explicit_shared_exposure_fixture |
| 3 | 2026-02-25 | 2026-02-19T12:00:00+00:00 | 2026-02-19T11:59:59.999999+00:00 | 2026-02-18 | 17025 | 68364 | 63978 | 4386 | 53310 | 13989 | minutes_oof_explicit_shared_exposure_fixture |
| 4 | 2026-03-25 | 2026-03-19T12:00:00+00:00 | 2026-03-19T11:59:59.999999+00:00 | 2026-03-18 | 11112 | 85389 | 81084 | 4305 | 67437 | 9018 | minutes_oof_explicit_shared_exposure_fixture |
| 5 | 2026-09-30 | 2026-10-13T12:00:00+00:00 | 2026-09-30T23:59:59.999999+00:00 | 2026-09-29 | 6660 | 96501 | 96501 | 0 | 79947 | 4593 | minutes_oof_explicit_shared_exposure_fixture |
| 6 | 2026-10-28 | 2026-10-22T12:00:00+00:00 | 2026-10-22T11:59:59.999999+00:00 | 2026-10-21 | 18387 | 103161 | 97956 | 5205 | 80913 | 15591 | minutes_oof_explicit_shared_exposure_fixture |

Validation windows are unchanged: fold 1 2026-01-01..2026-01-28, fold 2 2026-01-29..2026-02-25, fold 3 2026-02-26..2026-03-25, fold 4 2026-03-26..2026-04-30, fold 5 2026-10-01..2026-10-28, fold 6 2026-10-29..2026-11-30.

### Separate reserved_diagnostic block (already-inspected development diagnostic)

This block is kept separate from folds 1-6: targetDate 2026-12-01..2026-12-15, static fit cutoff 2026-11-24T11:59:59.999999Z, training targetDate <= 2026-11-23, 320 draws, aligned to the diagnostic minutes exposure. It is an already-inspected development diagnostic, not an untouched holdout, and is not part of the rolling-fold OOF evaluation.

| Block | Legacy trainEnd | Earliest validation origin | Static fit cutoff | Max training targetDate | Val cases | Legacy train cases | Static train cases | Excluded from legacy | Played train rows | Evaluated played cases | Exposure |
|---|---|---|---|---|---|---|---|---|---|---|---|
| reserved_diagnostic | 2026-11-30 | 2026-11-24T12:00:00+00:00 | 2026-11-24T11:59:59.999999+00:00 | 2026-11-23 | 6090 | 121548 | 118071 | 3477 | 97263 | 5121 | minutes_oof_explicit_shared_exposure_fixture |

## Count-head evaluation

Each fold fits the module default boosted Poisson HistGradientBoosting per-minute rate heads on the static earlier slice only. Dispersion remains at the module default Poisson (`inf`) because legacy tuning uses folds 5-6 (future for folds 1-4 and includes/future for folds 5-6). Role-pooled and historical count baselines are fitted on the same static earlier slice for comparison. All metrics use verified-played, positive-minute, canonical-box validation rows with case weights.

| Fold | Scope | Model | Cases | Observed mean | Predicted mean | Bias | MAE | CRPS | Log score |
|---|---|---|---|---|---|---|---|---|---|
| 1 | ast | boosted count candidate | 13494 | 2.4740 | 2.4244 | -0.0496 | 1.3461 | 0.9235 | -1.7759 |
| 1 | ast | role-pooled baseline | 13494 | 2.4740 | 2.4509 | -0.0230 | 1.6516 | 1.1438 | -2.0022 |
| 1 | ast | historical baseline | 13494 | 2.4740 | 2.4510 | -0.0230 | 1.6034 | 1.0956 | -1.9027 |
| 1 | blk | boosted count candidate | 13494 | 0.4684 | 0.4020 | -0.0665 | 0.5204 | 0.3134 | -0.8431 |
| 1 | blk | role-pooled baseline | 13494 | 0.4684 | 0.4425 | -0.0259 | 0.5995 | 0.3469 | -0.9222 |
| 1 | blk | historical baseline | 13494 | 0.4684 | 0.4635 | -0.0049 | 0.6116 | 0.3458 | -0.9044 |
| 1 | dreb | boosted count candidate | 13494 | 3.0494 | 2.6973 | -0.3521 | 1.5615 | 1.1001 | -1.9910 |
| 1 | dreb | role-pooled baseline | 13494 | 3.0494 | 2.9832 | -0.0662 | 1.7572 | 1.2245 | -2.1115 |
| 1 | dreb | historical baseline | 13494 | 3.0494 | 3.0211 | -0.0282 | 1.7616 | 1.2158 | -2.0757 |
| 1 | oreb | boosted count candidate | 13494 | 1.0465 | 1.0975 | 0.0510 | 0.8913 | 0.5691 | -1.2916 |
| 1 | oreb | role-pooled baseline | 13494 | 1.0465 | 1.0682 | 0.0217 | 1.0170 | 0.6730 | -1.4688 |
| 1 | oreb | historical baseline | 13494 | 1.0465 | 1.1051 | 0.0586 | 1.0203 | 0.6574 | -1.4003 |
| 1 | stl | boosted count candidate | 13494 | 0.7761 | 0.5640 | -0.2121 | 0.7406 | 0.4863 | -1.2037 |
| 1 | stl | role-pooled baseline | 13494 | 0.7761 | 0.7751 | -0.0010 | 0.7480 | 0.4746 | -1.1732 |
| 1 | stl | historical baseline | 13494 | 0.7761 | 0.7887 | 0.0125 | 0.7492 | 0.4739 | -1.1694 |
| 1 | tov | boosted count candidate | 13494 | 1.2628 | 1.2096 | -0.0532 | 0.8950 | 0.5910 | -1.3744 |
| 1 | tov | role-pooled baseline | 13494 | 1.2628 | 1.2898 | 0.0270 | 0.9629 | 0.6328 | -1.4266 |
| 1 | tov | historical baseline | 13494 | 1.2628 | 1.2878 | 0.0250 | 0.9550 | 0.6259 | -1.4186 |
| 2 | ast | boosted count candidate | 10926 | 2.4662 | 2.3714 | -0.0948 | 1.3833 | 0.9559 | -1.8174 |
| 2 | ast | role-pooled baseline | 10926 | 2.4662 | 2.4620 | -0.0042 | 1.6601 | 1.1474 | -2.0102 |
| 2 | ast | historical baseline | 10926 | 2.4662 | 2.4526 | -0.0136 | 1.6305 | 1.1090 | -1.9263 |
| 2 | blk | boosted count candidate | 10926 | 0.4525 | 0.4581 | 0.0056 | 0.5404 | 0.3129 | -0.8335 |
| 2 | blk | role-pooled baseline | 10926 | 0.4525 | 0.4517 | -0.0008 | 0.6039 | 0.3442 | -0.9098 |
| 2 | blk | historical baseline | 10926 | 0.4525 | 0.4672 | 0.0147 | 0.6132 | 0.3412 | -0.8874 |
| 2 | dreb | boosted count candidate | 10926 | 3.0236 | 3.0350 | 0.0114 | 1.6033 | 1.1066 | -1.9966 |
| 2 | dreb | role-pooled baseline | 10926 | 3.0236 | 3.0003 | -0.0233 | 1.8034 | 1.2571 | -2.1321 |
| 2 | dreb | historical baseline | 10926 | 3.0236 | 3.0290 | 0.0054 | 1.8086 | 1.2430 | -2.0870 |
| 2 | oreb | boosted count candidate | 10926 | 1.0618 | 1.0392 | -0.0225 | 0.8714 | 0.5655 | -1.2974 |
| 2 | oreb | role-pooled baseline | 10926 | 1.0618 | 1.0611 | -0.0007 | 1.0163 | 0.6740 | -1.4731 |
| 2 | oreb | historical baseline | 10926 | 1.0618 | 1.0908 | 0.0290 | 1.0137 | 0.6567 | -1.4096 |
| 2 | stl | boosted count candidate | 10926 | 0.8105 | 0.7572 | -0.0533 | 0.7441 | 0.4758 | -1.1813 |
| 2 | stl | role-pooled baseline | 10926 | 0.8105 | 0.7696 | -0.0409 | 0.7533 | 0.4871 | -1.2006 |
| 2 | stl | historical baseline | 10926 | 0.8105 | 0.7779 | -0.0326 | 0.7535 | 0.4868 | -1.1961 |
| 2 | tov | boosted count candidate | 10926 | 1.2817 | 1.2594 | -0.0223 | 0.9213 | 0.6100 | -1.4022 |
| 2 | tov | role-pooled baseline | 10926 | 1.2817 | 1.2759 | -0.0058 | 0.9851 | 0.6528 | -1.4588 |
| 2 | tov | historical baseline | 10926 | 1.2817 | 1.2680 | -0.0137 | 0.9758 | 0.6474 | -1.4480 |
| 3 | ast | boosted count candidate | 13989 | 2.5068 | 2.6027 | 0.0960 | 1.3821 | 0.9362 | -1.7847 |
| 3 | ast | role-pooled baseline | 13989 | 2.5068 | 2.4969 | -0.0099 | 1.7050 | 1.1796 | -2.0456 |
| 3 | ast | historical baseline | 13989 | 2.5068 | 2.5060 | -0.0007 | 1.6752 | 1.1374 | -1.9399 |
| 3 | blk | boosted count candidate | 13989 | 0.4454 | 0.4440 | -0.0014 | 0.5308 | 0.3074 | -0.8219 |
| 3 | blk | role-pooled baseline | 13989 | 0.4454 | 0.4577 | 0.0123 | 0.6032 | 0.3411 | -0.9047 |
| 3 | blk | historical baseline | 13989 | 0.4454 | 0.4687 | 0.0233 | 0.6103 | 0.3380 | -0.8778 |
| 3 | dreb | boosted count candidate | 13989 | 2.9730 | 3.0013 | 0.0283 | 1.5414 | 1.0613 | -1.9535 |
| 3 | dreb | role-pooled baseline | 13989 | 2.9730 | 3.0494 | 0.0764 | 1.7715 | 1.2237 | -2.1016 |
| 3 | dreb | historical baseline | 13989 | 2.9730 | 3.0739 | 0.1010 | 1.7759 | 1.2106 | -2.0623 |
| 3 | oreb | boosted count candidate | 13989 | 1.0305 | 1.0696 | 0.0392 | 0.8645 | 0.5524 | -1.2693 |
| 3 | oreb | role-pooled baseline | 13989 | 1.0305 | 1.0772 | 0.0467 | 1.0047 | 0.6627 | -1.4501 |
| 3 | oreb | historical baseline | 13989 | 1.0305 | 1.1048 | 0.0743 | 1.0066 | 0.6460 | -1.3864 |
| 3 | stl | boosted count candidate | 13989 | 0.7652 | 0.7955 | 0.0303 | 0.7259 | 0.4518 | -1.1344 |
| 3 | stl | role-pooled baseline | 13989 | 0.7652 | 0.7877 | 0.0225 | 0.7332 | 0.4632 | -1.1529 |
| 3 | stl | historical baseline | 13989 | 0.7652 | 0.7956 | 0.0304 | 0.7336 | 0.4623 | -1.1496 |
| 3 | tov | boosted count candidate | 13989 | 1.2556 | 1.3857 | 0.1300 | 0.9181 | 0.5946 | -1.3793 |
| 3 | tov | role-pooled baseline | 13989 | 1.2556 | 1.2933 | 0.0377 | 0.9753 | 0.6370 | -1.4377 |
| 3 | tov | historical baseline | 13989 | 1.2556 | 1.2884 | 0.0328 | 0.9680 | 0.6332 | -1.4295 |
| 4 | ast | boosted count candidate | 9018 | 2.5230 | 2.3537 | -0.1692 | 1.4476 | 1.0111 | -1.8697 |
| 4 | ast | role-pooled baseline | 9018 | 2.5230 | 2.3937 | -0.1293 | 1.7007 | 1.1950 | -2.0561 |
| 4 | ast | historical baseline | 9018 | 2.5230 | 2.3918 | -0.1312 | 1.6753 | 1.1636 | -1.9534 |
| 4 | blk | boosted count candidate | 9018 | 0.4278 | 0.4098 | -0.0180 | 0.5045 | 0.2956 | -0.8010 |
| 4 | blk | role-pooled baseline | 9018 | 0.4278 | 0.4400 | 0.0122 | 0.5833 | 0.3297 | -0.8849 |
| 4 | blk | historical baseline | 9018 | 0.4278 | 0.4506 | 0.0228 | 0.5895 | 0.3256 | -0.8598 |
| 4 | dreb | boosted count candidate | 9018 | 2.9634 | 2.7421 | -0.2213 | 1.6119 | 1.1309 | -2.0090 |
| 4 | dreb | role-pooled baseline | 9018 | 2.9634 | 2.9205 | -0.0429 | 1.8097 | 1.2696 | -2.1414 |
| 4 | dreb | historical baseline | 9018 | 2.9634 | 2.9432 | -0.0202 | 1.8144 | 1.2589 | -2.0856 |
| 4 | oreb | boosted count candidate | 9018 | 1.0343 | 1.0140 | -0.0203 | 0.8643 | 0.5587 | -1.2760 |
| 4 | oreb | role-pooled baseline | 9018 | 1.0343 | 1.0288 | -0.0055 | 1.0134 | 0.6729 | -1.4655 |
| 4 | oreb | historical baseline | 9018 | 1.0343 | 1.0561 | 0.0219 | 1.0122 | 0.6563 | -1.3937 |
| 4 | stl | boosted count candidate | 9018 | 0.7788 | 0.7662 | -0.0126 | 0.7317 | 0.4618 | -1.1541 |
| 4 | stl | role-pooled baseline | 9018 | 0.7788 | 0.7571 | -0.0217 | 0.7400 | 0.4732 | -1.1732 |
| 4 | stl | historical baseline | 9018 | 0.7788 | 0.7637 | -0.0150 | 0.7395 | 0.4737 | -1.1701 |
| 4 | tov | boosted count candidate | 9018 | 1.2475 | 1.2310 | -0.0165 | 0.9110 | 0.6005 | -1.3860 |
| 4 | tov | role-pooled baseline | 9018 | 1.2475 | 1.2361 | -0.0114 | 0.9799 | 0.6429 | -1.4379 |
| 4 | tov | historical baseline | 9018 | 1.2475 | 1.2331 | -0.0144 | 0.9755 | 0.6392 | -1.4308 |
| 5 | oreb | boosted count candidate | 4593 | 1.0823 | 1.1210 | 0.0387 | 0.9285 | 0.5991 | -1.3408 |
| 5 | oreb | role-pooled baseline | 4593 | 1.0823 | 1.0545 | -0.0278 | 0.9879 | 0.6656 | -1.4617 |
| 5 | oreb | historical baseline | 4593 | 1.0823 | 1.0934 | 0.0111 | 0.9935 | 0.6562 | -1.4220 |
| 5 | dreb | boosted count candidate | 4593 | 2.8805 | 3.4221 | 0.5416 | 1.7718 | 1.1808 | -2.0362 |
| 5 | dreb | role-pooled baseline | 4593 | 2.8805 | 2.9997 | 0.1192 | 1.8924 | 1.3035 | -2.1551 |
| 5 | dreb | historical baseline | 4593 | 2.8805 | 3.0278 | 0.1473 | 1.8999 | 1.2829 | -2.0973 |
| 5 | ast | boosted count candidate | 4593 | 2.3129 | 2.7387 | 0.4258 | 1.5071 | 1.0000 | -1.8369 |
| 5 | ast | role-pooled baseline | 4593 | 2.3129 | 2.4748 | 0.1619 | 1.7608 | 1.1998 | -2.0417 |
| 5 | ast | historical baseline | 4593 | 2.3129 | 2.4723 | 0.1595 | 1.7433 | 1.1516 | -1.9279 |
| 5 | stl | boosted count candidate | 4593 | 0.7812 | 0.7875 | 0.0063 | 0.7502 | 0.4698 | -1.1613 |
| 5 | stl | role-pooled baseline | 4593 | 0.7812 | 0.7797 | -0.0015 | 0.7592 | 0.4793 | -1.1807 |
| 5 | stl | historical baseline | 4593 | 0.7812 | 0.7915 | 0.0103 | 0.7599 | 0.4791 | -1.1769 |
| 5 | blk | boosted count candidate | 4593 | 0.4605 | 0.5546 | 0.0942 | 0.5837 | 0.3241 | -0.8483 |
| 5 | blk | role-pooled baseline | 4593 | 0.4605 | 0.4492 | -0.0113 | 0.6184 | 0.3503 | -0.9208 |
| 5 | blk | historical baseline | 4593 | 0.4605 | 0.4648 | 0.0044 | 0.6262 | 0.3473 | -0.8980 |
| 5 | tov | boosted count candidate | 4593 | 1.3952 | 1.3496 | -0.0455 | 1.0419 | 0.6953 | -1.5067 |
| 5 | tov | role-pooled baseline | 4593 | 1.3952 | 1.2758 | -0.1193 | 1.1088 | 0.7474 | -1.5806 |
| 5 | tov | historical baseline | 4593 | 1.3952 | 1.2678 | -0.1274 | 1.1044 | 0.7427 | -1.5609 |
| 6 | oreb | boosted count candidate | 15591 | 1.0770 | 1.1950 | 0.1180 | 0.9150 | 0.5830 | -1.3154 |
| 6 | oreb | role-pooled baseline | 15591 | 1.0770 | 1.0849 | 0.0079 | 1.0132 | 0.6741 | -1.4712 |
| 6 | oreb | historical baseline | 15591 | 1.0770 | 1.0959 | 0.0190 | 1.0097 | 0.6619 | -1.4170 |
| 6 | dreb | boosted count candidate | 15591 | 2.8524 | 3.1526 | 0.3002 | 1.5763 | 1.0575 | -1.9359 |
| 6 | dreb | role-pooled baseline | 15591 | 2.8524 | 3.0915 | 0.2391 | 1.8006 | 1.2239 | -2.0892 |
| 6 | dreb | historical baseline | 15591 | 2.8524 | 3.1107 | 0.2583 | 1.8061 | 1.2074 | -2.0449 |
| 6 | ast | boosted count candidate | 15591 | 2.3937 | 2.3844 | -0.0093 | 1.3955 | 0.9479 | -1.7854 |
| 6 | ast | role-pooled baseline | 15591 | 2.3937 | 2.5524 | 0.1587 | 1.7053 | 1.1581 | -2.0029 |
| 6 | ast | historical baseline | 15591 | 2.3937 | 2.5710 | 0.1773 | 1.6670 | 1.1023 | -1.8967 |
| 6 | stl | boosted count candidate | 15591 | 0.7258 | 0.8288 | 0.1030 | 0.7269 | 0.4425 | -1.1118 |
| 6 | stl | role-pooled baseline | 15591 | 0.7258 | 0.8030 | 0.0772 | 0.7286 | 0.4506 | -1.1246 |
| 6 | stl | historical baseline | 15591 | 0.7258 | 0.8071 | 0.0813 | 0.7285 | 0.4488 | -1.1232 |
| 6 | blk | boosted count candidate | 15591 | 0.4337 | 0.4716 | 0.0379 | 0.5169 | 0.2910 | -0.7955 |
| 6 | blk | role-pooled baseline | 15591 | 0.4337 | 0.4635 | 0.0298 | 0.5911 | 0.3276 | -0.8799 |
| 6 | blk | historical baseline | 15591 | 0.4337 | 0.4702 | 0.0365 | 0.5963 | 0.3241 | -0.8639 |
| 6 | tov | boosted count candidate | 15591 | 1.2632 | 1.3569 | 0.0936 | 0.9135 | 0.5885 | -1.3678 |
| 6 | tov | role-pooled baseline | 15591 | 1.2632 | 1.3108 | 0.0476 | 0.9796 | 0.6378 | -1.4328 |
| 6 | tov | historical baseline | 15591 | 1.2632 | 1.3099 | 0.0467 | 0.9706 | 0.6317 | -1.4236 |

### reserved_diagnostic count-head metrics (already-inspected development diagnostic, not confirmatory)

| Block | Scope | Model | Cases | Observed mean | Predicted mean | Bias | MAE | CRPS | Log score |
|---|---|---|---|---|---|---|---|---|---|
| reserved_diagnostic | ast | boosted count candidate | 5121 | 2.4071 | 2.5480 | 0.1409 | 1.3492 | 0.9001 | -1.7301 |
| reserved_diagnostic | ast | role-pooled baseline | 5121 | 2.4071 | 2.5308 | 0.1237 | 1.6557 | 1.1279 | -1.9717 |
| reserved_diagnostic | ast | historical baseline | 5121 | 2.4071 | 2.5541 | 0.1470 | 1.6129 | 1.0705 | -1.8654 |
| reserved_diagnostic | blk | boosted count candidate | 5121 | 0.4528 | 0.4630 | 0.0101 | 0.5227 | 0.3040 | -0.8263 |
| reserved_diagnostic | blk | role-pooled baseline | 5121 | 0.4528 | 0.4618 | 0.0090 | 0.5862 | 0.3305 | -0.8882 |
| reserved_diagnostic | blk | historical baseline | 5121 | 0.4528 | 0.4679 | 0.0150 | 0.5927 | 0.3293 | -0.8797 |
| reserved_diagnostic | dreb | boosted count candidate | 5121 | 2.8916 | 3.0137 | 0.1221 | 1.5068 | 1.0257 | -1.9148 |
| reserved_diagnostic | dreb | role-pooled baseline | 5121 | 2.8916 | 3.0592 | 0.1676 | 1.7753 | 1.2129 | -2.0781 |
| reserved_diagnostic | dreb | historical baseline | 5121 | 2.8916 | 3.0801 | 0.1885 | 1.7800 | 1.1941 | -2.0368 |
| reserved_diagnostic | oreb | boosted count candidate | 5121 | 1.0674 | 1.1386 | 0.0713 | 0.8918 | 0.5643 | -1.2789 |
| reserved_diagnostic | oreb | role-pooled baseline | 5121 | 1.0674 | 1.0866 | 0.0193 | 1.0266 | 0.6784 | -1.4658 |
| reserved_diagnostic | oreb | historical baseline | 5121 | 1.0674 | 1.0965 | 0.0291 | 1.0229 | 0.6630 | -1.3979 |
| reserved_diagnostic | stl | boosted count candidate | 5121 | 0.7516 | 0.7586 | 0.0070 | 0.7163 | 0.4487 | -1.1262 |
| reserved_diagnostic | stl | role-pooled baseline | 5121 | 0.7516 | 0.7926 | 0.0410 | 0.7261 | 0.4555 | -1.1396 |
| reserved_diagnostic | stl | historical baseline | 5121 | 0.7516 | 0.7970 | 0.0454 | 0.7256 | 0.4559 | -1.1364 |
| reserved_diagnostic | tov | boosted count candidate | 5121 | 1.3204 | 1.3211 | 0.0007 | 0.9070 | 0.5942 | -1.3853 |
| reserved_diagnostic | tov | role-pooled baseline | 5121 | 1.3204 | 1.3120 | -0.0085 | 0.9587 | 0.6374 | -1.4434 |
| reserved_diagnostic | tov | historical baseline | 5121 | 1.3204 | 1.3152 | -0.0052 | 0.9497 | 0.6334 | -1.4372 |

## Exposure dependency

Preferred exposure artifact: `data/eval/20261227/minutes-oof`. Per-fold exposure kind used: 1=minutes_oof_explicit_shared_exposure_fixture, 2=minutes_oof_explicit_shared_exposure_fixture, 3=minutes_oof_explicit_shared_exposure_fixture, 4=minutes_oof_explicit_shared_exposure_fixture, 5=minutes_oof_explicit_shared_exposure_fixture, 6=minutes_oof_explicit_shared_exposure_fixture, 0=minutes_oof_explicit_shared_exposure_fixture.

`minutes-oof` exposure is consumed when the per-fold `minutes_predictions.npz` exists and is identity/seed/draw aligned. If it is absent, the counts module's explicit `generated_pregame_exposure_fallback_not_task4` is used only when allowed and is labelled in every per-fold summary and prediction array. The fallback is not a task-4 exposure artifact.

minutes-oof NPZ arrays were initially float32 and were corrected to float64 during integration. Counts always recomputes `gameMinutes = regulationMinutes + overtimeMinutes` in float64 to satisfy the shared exposure validator, and records the per-fold maximum stored-game delta. Observed maxima: fold 1=0.0000, fold 2=0.0000, fold 3=0.0000, fold 4=0.0000, fold 5=0.0000, fold 6=0.0000, fold 0=0.0000. The delta is recorded in `fold_<n>/predictions_summary.json` and `metrics.json`.

## Validation checks

- Fold 1: static cutoff precedes earliest validation origin; training/validation outcome IDs disjoint; no fit-manifest training outcome overlap; per-case sample predictions match the batch path; component outputs validate; all draw arrays finite, nonnegative, shape [N, 320], uint16; exposure case IDs, identity fields and case seeds align.
- Fold 2: static cutoff precedes earliest validation origin; training/validation outcome IDs disjoint; no fit-manifest training outcome overlap; per-case sample predictions match the batch path; component outputs validate; all draw arrays finite, nonnegative, shape [N, 320], uint16; exposure case IDs, identity fields and case seeds align.
- Fold 3: static cutoff precedes earliest validation origin; training/validation outcome IDs disjoint; no fit-manifest training outcome overlap; per-case sample predictions match the batch path; component outputs validate; all draw arrays finite, nonnegative, shape [N, 320], uint16; exposure case IDs, identity fields and case seeds align.
- Fold 4: static cutoff precedes earliest validation origin; training/validation outcome IDs disjoint; no fit-manifest training outcome overlap; per-case sample predictions match the batch path; component outputs validate; all draw arrays finite, nonnegative, shape [N, 320], uint16; exposure case IDs, identity fields and case seeds align.
- Fold 5: static cutoff precedes earliest validation origin; training/validation outcome IDs disjoint; no fit-manifest training outcome overlap; per-case sample predictions match the batch path; component outputs validate; all draw arrays finite, nonnegative, shape [N, 320], uint16; exposure case IDs, identity fields and case seeds align.
- Fold 6: static cutoff precedes earliest validation origin; training/validation outcome IDs disjoint; no fit-manifest training outcome overlap; per-case sample predictions match the batch path; component outputs validate; all draw arrays finite, nonnegative, shape [N, 320], uint16; exposure case IDs, identity fields and case seeds align.
- Fold 0: static cutoff precedes earliest validation origin; training/validation outcome IDs disjoint; no fit-manifest training outcome overlap; per-case sample predictions match the batch path; component outputs validate; all draw arrays finite, nonnegative, shape [N, 320], uint16; exposure case IDs, identity fields and case seeds align.

## Hashes and outputs

Dataset files and manifest: see `data/eval/20261227/counts-oof/manifest.json`.

| Artifact | SHA-256 |
|---|---|
| fold 1 predictions NPZ | `2ac73d59cc4997e86f1c53508cff167d31e70168d4e44e067686fa59cc1c3e00` |
| fold 1 fit artifact manifest | `4678d22a57943531bac9000a8b673f99c03572a8628ec05fbfcd6b93ab847014` |
| fold 2 predictions NPZ | `e6b970a6fbac45b4c4e25f3f9cd8fccc1e9ffc8485944c5d23bc553182d37b34` |
| fold 2 fit artifact manifest | `337a32f0341849d94c6af5d7c742f672b39ba3dcd2d342dece2638f124f0c39c` |
| fold 3 predictions NPZ | `fc08c36e7ba915ed306b7973049dcfc21f3ec7fa03aeee94e8f6cd04335edf53` |
| fold 3 fit artifact manifest | `768f13e040ae4f99cc252ef4a27c381992d9615066266f54af355d1c24837564` |
| fold 4 predictions NPZ | `e3a3a27288c345ecf2a8445bea6854dc07c22ff47a915e9a85a10b80de053cf5` |
| fold 4 fit artifact manifest | `f162736a12a086c43d5500d981ae0ee29f7d88ceafd1408b4c5b7b6dad9cbfc7` |
| fold 5 predictions NPZ | `11ce8323dabb5958b41011985da315d779821bb6ace481612e2ee68465aeb845` |
| fold 5 fit artifact manifest | `10bbe1ef58feb7fe936e281e69f60760d60b85dd2f86168c6293ffdd1c766aeb` |
| fold 6 predictions NPZ | `542d2680a79a82ccaac6216ef491fc09599e644d94c1c0f111c5403ca4957115` |
| fold 6 fit artifact manifest | `f0c960463462450c78cd40d3514d8781fb35b03a8b9f1c1a32a6a64953dbacc4` |
| reserved_diagnostic predictions NPZ | `9fa295494ba0f127842316534ca07a4cf94940426ce8dec42f9dbdbedd3c4ea3` |
| reserved_diagnostic fit artifact manifest | `b66b618558964220c578ef42c8cdd31bb7cdd5e68bbfc865142402b6411d65c4` |

Script: `/home/aether/Documents/fantasy/fantasy-projections/implementation/scripts/eval_counts_oof_v2.py` (SHA-256 `bd09a92489d99bf5fc0863ef370a5eb81142e6c8e1e4494714d8c3b2f303c485`).

Run manifest: `data/eval/20261227/counts-oof/manifest.json`; checksums: `data/eval/20261227/counts-oof/SHA256SUMS.txt`.

## Timings

- Dataset load: 39.9 s
- Total: 164.9 s
- Fold 1: 51.3 s total; fit 19.7 s; baseline fit 1.8 s; per-stat prediction ast=3.0s, blk=2.8s, dreb=3.0s, oreb=2.9s, stl=2.7s, tov=2.8s
- Fold 2: 55.4 s total; fit 22.9 s; baseline fit 6.3 s; per-stat prediction ast=2.5s, blk=2.2s, dreb=2.2s, oreb=1.9s, stl=2.3s, tov=2.7s
- Fold 3: 53.2 s total; fit 23.2 s; baseline fit 2.5 s; per-stat prediction ast=2.4s, blk=2.1s, dreb=2.4s, oreb=2.3s, stl=2.2s, tov=2.2s
- Fold 4: 49.6 s total; fit 26.6 s; baseline fit 4.3 s; per-stat prediction ast=1.4s, blk=1.2s, dreb=1.3s, oreb=1.3s, stl=1.3s, tov=1.3s
- Fold 5: 52.9 s total; fit 31.9 s; baseline fit 4.9 s; per-stat prediction oreb=0.7s, dreb=0.8s, ast=0.8s, stl=0.7s, blk=0.7s, tov=0.7s
- Fold 6: 67.2 s total; fit 32.4 s; baseline fit 3.8 s; per-stat prediction oreb=2.4s, dreb=2.6s, ast=2.6s, stl=2.4s, blk=2.4s, tov=2.4s
- reserved_diagnostic: 84.7 s total; fit 53.9 s; baseline fit 6.6 s; per-stat prediction ast=1.2s, blk=0.8s, dreb=1.1s, oreb=1.0s, stl=0.9s, tov=1.2s

## Limitations and blockers

- retrospective diagnostic only; not authoritative and not activated
- the separate reserved_diagnostic block (targetDate 2026-12-01..2026-12-15, fit cutoff 2026-11-24T11:59:59.999999Z, training targetDate <= 2026-11-23) is an already-inspected development diagnostic, not an untouched holdout, and is kept out of folds 1-6
- corrected fit-counts-oof path blocked on missing corrected inputProvenance and authoritative label known_from timestamps; legacy ml_counts fold APIs were used
- HGB hyperparameters left at predeclared module defaults; no future-fold tuning was used
- dispersion left at module default Poisson (shape inf) because legacy tune_count_heads uses folds 5-6 (future for folds 1-4 and includes/future for folds 5-6) and earlier-OOF tuning requires authoritative label availability
- training labels capped by targetDate only (one day before earliest validation origin); outcome revision known_from is absent/null
- exposure is either the minutes-oof shared sampled exposure artifact or an explicitly labelled generated_pregame fallback; the fallback is not a task-4 exposure artifact
- minutes-oof exposure arrays are stored as float32; counts reconciles gameMinutes = regulationMinutes + overtimeMinutes in float64 to satisfy the shared exposure contract (recorded max stored-game delta is per fold)
- no production default, service, API, database, plan file or shared package source was modified
- v2 cases/outcomes were pruned in memory to fields used by the legacy counts path to respect the shared memory budget; input files are unchanged and the pruning audit is in manifest.dataset.pruningAudit

Corrected-path blockers: the v2 dataset lacks corrected inputProvenance and authoritative outcome `known_from` timestamps; the corrected `fit-counts-oof` bundle path was not bypassed. No SQLite DB rows were modified and no production default/plan was changed.

