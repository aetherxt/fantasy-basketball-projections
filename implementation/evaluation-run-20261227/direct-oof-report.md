# Diagnostic earlier-fold OOF direct score-quantile predictions (v2 dataset)

**Status: DIAGNOSTIC / NON-AUTHORITATIVE.** This run is a retrospective reconstruction on the `pit-ml-features-2` diagnostic dataset. It is not an issued historical forecast, not activation evidence, and not release-gate evidence. The dataset has no corrected per-case `inputProvenance`.

## Commands

```bash
cd /home/aether/Documents/fantasy/fantasy-projections && PYTHONDONTWRITEBYTECODE=1 fantasy_projections/.venv/bin/python -u implementation/scripts/eval_direct_oof_v2.py

# final assembly with requested reuse/diagnostic-block flags
cd /home/aether/Documents/fantasy/fantasy-projections && PYTHONDONTWRITEBYTECODE=1 fantasy_projections/.venv/bin/python -u implementation/scripts/eval_direct_oof_v2.py --reuse-artifacts --include-diagnostic-block
```

The original full run fitted all six folds and saved each fold artifact and calibration block. Final `predictions.npz`/`manifest.json` were then assembled with `--reuse-artifacts` after correcting the seed dtype (case seeds exceed signed int64; stored as uint64). Fold 1-6 fits were not repeated. In the final run the separate `diagnostic` block (targetDate 2026-12-01..2026-12-15) was fitted/evaluated from folds 1-6 artifacts only and saved separately. It is an already-inspected development diagnostic, not an untouched holdout, and is never mixed into folds 1-6 OOF.

Final run started `2026-12-27T12:26:12.872614+00:00`; final run wall time **75.1s** (folds 1-6 artifacts reused; diagnostic block fitted or reused). Original full-fit fold times total **981.8s** (from `run.log`). Output directory: `data/eval/20261227/direct-oof/`.

## Data and configuration

- Dataset: `data/eval/20261227/v2-diagnostic-full` (127,638 cases, 42,546 outcomes, featureVersion `pit-ml-features-2`, 262 selected feature columns, scoringVersion `37f110a6426b573b`).
- Predeclared direct config (from `tuning.json`, no retune): `max_leaf_nodes=15`, `min_samples_leaf=80`, `max_iter=200`, `learning_rate=0.05`, `l2_regularization=1.0`, `early_stopping=False`, `random_state=20261220`.
- Tuning artifact caveat: `tuning.json` was produced on `pit-ml-features-1`; only its predeclared hyperparameters were used.
- Eligibility matches current module rules for verified/authoritative played outcomes under primary scoring weights. Played outcomes with unverified required discipline fields are excluded as `provisional_unverified_discipline`; this is why training/validation counts are lower than the stale tuning summaries.

## Fold cutoffs and counts

Lead correction applied: each fold's fit cutoff is a static timestamp strictly before that fold's earliest validation-case origin. Training cases are conservatively limited to `targetDate <= min(legacy trainEnd, cutoff UTC date - 1 day)`. Validation target-date windows are unchanged.

| Fold | Legacy trainEnd | Static fit cutoff | Earliest val origin | Conservative target end | Effective train end | Train eligible | Excluded lead-offset input | Excluded lead-offset eligible | Val input | Val eligible |
|---:|---|---|---|---|---|---:|---:|---:|---:|---:|
| 1 | 2025-12-31 | `2025-12-25T11:59:59.999999+00:00` | `2025-12-25T12:00:00+00:00` | 2025-12-24 | 2025-12-24 | 16,906 | 4,203 | 2,045 | 16,398 | 8,411 |
| 2 | 2026-01-28 | `2026-01-22T11:59:59.999999+00:00` | `2026-01-22T12:00:00+00:00` | 2026-01-21 | 2026-01-21 | 25,449 | 4,002 | 1,913 | 13,167 | 6,511 |
| 3 | 2026-02-25 | `2026-02-19T11:59:59.999999+00:00` | `2026-02-19T12:00:00+00:00` | 2026-02-18 | 2026-02-18 | 31,794 | 4,386 | 2,079 | 17,025 | 7,867 |
| 4 | 2026-03-25 | `2026-03-19T11:59:59.999999+00:00` | `2026-03-19T12:00:00+00:00` | 2026-03-18 | 2026-03-18 | 39,742 | 4,305 | 1,998 | 11,112 | 5,400 |
| 5 | 2026-09-30 | `2026-10-13T11:59:59.999999+00:00` | `2026-10-13T12:00:00+00:00` | 2026-10-12 | 2026-09-30 | 47,140 | 0 | 0 | 6,660 | 2,546 |
| 6 | 2026-10-28 | `2026-10-22T11:59:59.999999+00:00` | `2026-10-22T12:00:00+00:00` | 2026-10-21 | 2026-10-21 | 47,545 | 5,205 | 2,141 | 18,387 | 9,504 |

`Excluded lead-offset eligible` is the number of otherwise eligible training case rows whose targetDate was admitted by the legacy date-only `trainEnd` but excluded by the conservative static-cutoff rule. Input-row counts and exclusion breakdowns are in `manifest.json` under each fold's `excludedLeadOffsetTraining`.

## Metrics

Pinball is computed from raw direct-model quantiles on the 23-point `ml_direct.QUANTILE_GRID` (weighted by caseWeight). CRPS is computed from the 320 score draws. `scoreDraws` are calibrated for folds with an applied earlier-block PIT block and uncalibrated for fold 1.

| Fold | Val eligible | Pinball weighted (23q) | Pinball weighted (tuning 5q) | CRPS weighted (score draws) | CRPS weighted (raw draws) | PIT mean (score draws) | Calibration |
|---:|---:|---:|---:|---:|---:|---:|---|
| 1 | 8,411 | 1.3624 | 1.4991 | 3.0459 | 3.0459 | 0.4912 | none (fold_1_uncalibrated_fallback) |
| 2 | 6,511 | 1.4080 | 1.5466 | 3.1454 | 3.1459 | 0.5170 | earlier_block_pit |
| 3 | 7,867 | 1.3784 | 1.5176 | 3.0850 | 3.0802 | 0.4957 | earlier_block_pit |
| 4 | 5,400 | 1.5962 | 1.7555 | 3.5395 | 3.5604 | 0.5442 | earlier_block_pit |
| 5 | 2,546 | 1.5324 | 1.6751 | 3.4535 | 3.4212 | 0.4336 | earlier_block_pit |
| 6 | 9,504 | 1.4378 | 1.5808 | 3.2454 | 3.2148 | 0.4463 | earlier_block_pit |

## Diagnostic block (already-inspected development)

**Label: already-inspected development diagnostic; NOT an untouched holdout.** Target-date window `2026-12-01..2026-12-15` (dataset split `reserved_diagnostic`), static fit cutoff strictly before the earliest validation origin `2026-11-24T12:00:00+00:00`. This block is kept in its own subdirectory and is not mixed into folds 1-6 OOF or used for folds 1-6 weight fitting. It supplies the additional development weeks required by the at-least-8-development-week protocol while remaining an already-inspected development diagnostic.

| Block | Internal fold | Legacy trainEnd | Static fit cutoff | Earliest val origin | Conservative target end | Effective train end | Train eligible | Excluded lead-offset input | Excluded lead-offset eligible | Val input | Val eligible |
|---|---:|---|---|---|---|---|---:|---:|---:|---:|---:|
| diagnostic | 7 | 2026-11-30 | `2026-11-24T11:59:59.999999+00:00` | `2026-11-24T12:00:00+00:00` | 2026-11-23 | 2026-11-23 | 57,479 | 3,477 | 1,711 | 6,090 | 2,890 |

| Block | Val eligible | Pinball weighted (23q) | Pinball weighted (tuning 5q) | CRPS weighted (score draws) | CRPS weighted (raw draws) | PIT mean (score draws) | Calibration |
|---|---:|---:|---:|---:|---:|---:|---|
| diagnostic | 2,890 | 1.2926 | 1.4287 | 2.8972 | 2.8905 | 0.4884 | earlier_block_pit |

Diagnostic-block calibration source folds: [1, 2, 3, 4, 5, 6]; through date `2026-11-23`; included 38,528 cases / 12,922 outcomes; source target range ['2026-01-01', '2026-11-23'].

Predictions: `diagnostic/predictions.npz` (sha256 `7b276dea8ad06029f63cf14e95e8456d0511b43c1f4aa8b087db84d8815e7fbc`); artifact: `diagnostic/fold7/`; block manifest: `diagnostic/block_manifest.json` (sha256 `71dba436613a992f69bfd7cc9079d93c528abe2860567dda00ce1bae4a73f06e`).

Diagnostic-block checks:

- `cutoffPrecedesValidation`: **True**
- `trainingLabelsBeforeStaticCutoff`: **True**
- `validationWindowUnchanged`: **True**
- `noDuplicateCaseIds`: **True**
- `caseIdsDisjointFromFolds1to6`: **True**
- `drawsFinite`: **True**
- `drawsShapeCorrect`: **True**
- `alignedArrays`: **True**
- `calibrationSourceLabelsBeforeValidationOrigin`: **True**
- `notMixedIntoFolds1to6Oof`: **True**

## Calibration

Earlier-only PIT calibration was fitted from earlier-fold validation OOF records only, with source labels additionally restricted to `targetDate <= conservative cutoff date`. Calibration blocks are legacy-diagnostic: `diagnosticOnly=true`, `authoritativeFitEligible=false`, `evaluationOutcomesUsed=false`.

| Fold | Source folds | Through date | Included cases | Included outcomes | Source target range | Block sha256 |
|---:|---|---|---:|---:|---|---|
| 1 | — | — | — | — | — | none (fold_1_uncalibrated_fallback) |
| 2 | [1] | 2026-01-21 | 6,498 | 2,169 | ['2026-01-01', '2026-01-21'] | `a50900c162923a79a9147c4cae59734765d8db522e7d36996fe9ba9a8c9fae43` |
| 3 | [1, 2] | 2026-02-18 | 12,843 | 4,292 | ['2026-01-01', '2026-02-12'] | `cdd9e1256d5e048d789654ad8590556f1a7d0557b4b9a475ccb0f79d5237f3ca` |
| 4 | [1, 2, 3] | 2026-03-18 | 20,791 | 6,958 | ['2026-01-01', '2026-03-18'] | `b6e3575edb30263111202650c2dc74f34179dede3210c7834cbe503f9b523e8f` |
| 5 | [1, 2, 3, 4] | 2026-10-12 | 28,189 | 9,436 | ['2026-01-01', '2026-04-12'] | `2aff96756fc5d9056d79257b06895dc083e402df3304837156841840a8a2580b` |
| 6 | [1, 2, 3, 4, 5] | 2026-10-21 | 28,594 | 9,571 | ['2026-01-01', '2026-10-21'] | `8317a2804c95962d2308b25c894934c1df11cd2d6fa5242765033033725ac376` |

## Validation checks

- `foldCutoffsPrecedeValidation`: **True**
- `trainingLabelsBeforeStaticCutoff`: **True**
- `trainingAndValidationCaseDisjoint`: **True**
- `trainingAndValidationOutcomeDisjoint`: **True**
- `noDuplicateCaseIdsAcrossFolds`: **True**
- `scoreDrawsPresent`: **True**
- `scoreDrawsFinite`: **True**
- `scoreDrawsShapeCorrect`: **True**
- `rawScoreDrawsFinite`: **True**
- `rawQuantilesFinite`: **True**
- `seedsAligned`: **True**
- `validationWindowsUnchanged`: **True**
- `calibrationSourceLabelsBeforeValidationOrigin`: **True**

- Across completed folds: 40,239 prediction rows, 40,239 distinct case IDs, 0 duplicate case IDs; all scoreDraws shapes `(N, 320)`, rawQuantiles `(N, 23)`, all finite.

## Hashes

- Script `implementation/scripts/eval_direct_oof_v2.py`: `3f4643c78adaac55ea755d73db2733699506988a270257735aed7dca0475c9ab`
- `ml_direct.py`: `4548e9a9ef4317c80da2fad2b6b300fa81b7c1c2d3ccbc05711936271ecc80b0`
- `ml_features.py`: `bb1aacee3e1fc9579903f186ccdf40e85484a5ec92488ee58c643bfd0497b6a1`
- `tuning.json`: `0f08ac3cefddc4cad4213c14c6d819cc8fe22f5df8e1bfcd11a9a3195a56ef80`
- Dataset `manifest.json`: `3c5cc071c5e38d51290036be7872b47c962f1bae3257e01891012f1108b6d580`
- Dataset `features.npz`: `3343a1d029e687d52f91e76e0db873b7ffa2d250d0052b9e046b1767925ef16d`
- Dataset `cases.jsonl.gz`: `36677d821dadb8eee59cb28f640b41f1d78ba2e5c116cbd7008aa0ee0d63a7f6`
- Dataset `outcomes.jsonl.gz`: `18520e26af67d4391adc5da643d8b87ecc9beff2bf118e6f2843547779c54324`
- `predictions.npz`: `97041426e8148dc9dbe57169a42732442305fecaee32bcad3777bc861021129c` (48,042,388 bytes)
- Fold 1 artifact `folds/fold1/artifact_manifest.json`: `8fd3b28f4d085b884d8036dff97930b0f4ea29eeb89775b7aa6ae75aaa8d6b03`
- Fold 2 artifact `folds/fold2/artifact_manifest.json`: `a33c5d8c259b89c3657257b8eb8c72f10704822dde549a1f2b0c0ac8e53903b4`
- Fold 3 artifact `folds/fold3/artifact_manifest.json`: `dcb45ee74fd641ed609aa8417a72e8cc1c0aa28d1a8cd2d26687d17174bd86aa`
- Fold 4 artifact `folds/fold4/artifact_manifest.json`: `1a7fb700a7c1e73e19ff5c1741f8c98695a4ead5085bcb9f183e846b08f3b871`
- Fold 5 artifact `folds/fold5/artifact_manifest.json`: `798cb7c1cf31da2dc8f5237e2506e31c0948747e3f5f557fc4bc5c983c0bfe71`
- Fold 6 artifact `folds/fold6/artifact_manifest.json`: `1ede25b9515dfff5cb87d3057152d718a27721331f345ead86d7222cac75f5c4`
- Diagnostic block predictions `diagnostic/predictions.npz`: `7b276dea8ad06029f63cf14e95e8456d0511b43c1f4aa8b087db84d8815e7fbc` (3,428,441 bytes)
- Diagnostic block artifact `diagnostic/fold7/artifact_manifest.json`: `40b6c22f5b6366d63eb2e322d7e31dfe63ec5aa8d290d205c1ffae8349532cd5`
- Diagnostic block manifest `diagnostic/block_manifest.json`: `71dba436613a992f69bfd7cc9079d93c528abe2860567dda00ce1bae4a73f06e`
- Diagnostic block calibration `diagnostic/calibration.json`: `7622f2874f5dbfd463acee392c7a0bb7c999d0af3be126f114b7d61dffe1cb7d`
- `manifest.json`: `3353f22321addfa62dad673838f50b64798c6a3085f784e43f4d73edfa329dee`

## Timings

| Fold | Fit s | Save artifact s | Predict s | Calibration + calibrated draws s | Original run fold total s | Assembly fold total s |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | — | — | 4.48 | 0.00 | 69.80 | 9.89 |
| 2 | — | — | 3.69 | 0.33 | 89.60 | 8.37 |
| 3 | — | — | 4.50 | 0.42 | 107.60 | 10.46 |
| 4 | — | — | 2.89 | 0.28 | 210.50 | 7.23 |
| 5 | — | — | 1.39 | 0.13 | 229.10 | 3.06 |
| 6 | — | — | 5.28 | 0.50 | 275.20 | 12.05 |
| diagnostic | — | — | 1.57 | 0.15 | 152.70 | 4.24 |

Final reseal/assembly wall time: **75.1s**. Original full-fit fold-time sum: **981.8s**.

In reseal mode, `fitSeconds` and `saveArtifactSeconds` are not recorded for folds 1-6; original fold fit+export times are parsed from `run.log` and shown in the original-run column. Folds 1-6 assembly times cover validation/prediction/draw/metrics from saved artifacts only. The diagnostic row records its fit time when its artifact was not already present; its original-run column is the original diagnostic block total parsed from `diagnostic-run.log` when available.

## Limitations

- Retrospective diagnostic reconstruction only; outputs are not issued historical forecasts and are not activation, deployment, or release-gate evidence.
- The dataset has no corrected per-case inputProvenance; training label availability is approximated by a conservative targetDate rule rather than exact per-label availability timestamps.
- Eligibility follows current ml_direct/ml_features rules, which exclude played outcomes with unverified required discipline fields (provisional_summary_only). Counts therefore differ from the older tuning.json summaries.
- The predeclared hyperparameters come from tuning.json produced on featureVersion pit-ml-features-1; they were not retuned for this pit-ml-features-2 diagnostic run.
- Earlier-block PIT calibration blocks are legacy/diagnostic (diagnosticOnly=true, authoritativeFitEligible=false) because the OOF records lack strict label-revision and producing-fit evidence.
- Score draws are deterministic quantile-grid inverse-CDF draws on a fixed midpoint probability grid; each case seed is recorded but does not perturb the numerical grid.
- Raw quantiles are saved as float32 for compactness; calibration and draw generation used the in-memory float64 engine outputs.
- The additional diagnostic block (targetDate 2026-12-01..2026-12-15; dataset split reserved_diagnostic) is an already-inspected development diagnostic, not an untouched holdout. It is excluded from folds 1-6 OOF/weight fitting and saved under its own subdirectory.
- Diagnostic-block earlier-block PIT calibration uses folds 1-6 OOF only, filtered to source labels with targetDate <= 2026-11-23; it is likewise legacy/diagnostic and non-authoritative.

