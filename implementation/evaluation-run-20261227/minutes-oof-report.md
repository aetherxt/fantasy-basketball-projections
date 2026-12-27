# Earlier-fold minutes-head OOF diagnostic run (v2-diagnostic-full)

**Status:** retrospective diagnostic only. Not authoritative, not activated. The corrected `minutes-oof-fit` path failed closed on this dataset, so these are legacy-API fold fits.

## Exact command

```bash
PYTHONDONTWRITEBYTECODE=1 /home/aether/Documents/fantasy/fantasy-projections/fantasy_projections/.venv/bin/python implementation/scripts/eval_minutes_oof_v2.py --resume --include-diagnostic
```

## Production command sequence for this artifact set

The final artifact set was assembled incrementally (each run reused already
validated earlier-fold NPZs via `--resume`):

1. `PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4 fantasy_projections/.venv/bin/python implementation/scripts/eval_minutes_oof_v2.py`
   — generated the float64 fold 1-2 exposure NPZs; interrupted while fitting
   fold 3.
2. `PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4 fantasy_projections/.venv/bin/python implementation/scripts/eval_minutes_oof_v2.py --resume --folds 1,2,3,4`
   — generated the float64 fold 3-4 exposure NPZs; its report step failed after
   the manifest/combined files were written, and the report formatter was fixed
   before the final run.
3. `PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4 fantasy_projections/.venv/bin/python implementation/scripts/eval_minutes_oof_v2.py --resume --include-diagnostic`
   — resumed folds 1-4, generated folds 5-6 and the separate
   `reserved_diagnostic` block, and wrote the final combined exposure file,
   manifest, hash list and this report.

Earlier float32 exposure outputs were deleted after the identity-tolerance
issue was found; every exposure file now on disk is the regenerated float64
version.

## Why the corrected route failed closed

- Dataset manifest `splitManifestVersion` is `part2-task1-split-manifest-2`, not the corrected `pit-ml-split-manifest-3`.
- Cases have no per-case `inputProvenance`; corrected training membership classifies them as `missing_input_provenance`.
- Rolling fold blocks have no corrected `fitManifest`.
- No safety check was bypassed; results below use the legacy lower-level fit/predict APIs instead.

## Cutoff and exposure semantics used

- Per fold, static fit cutoff = min(earliest validation origin - 1 microsecond, legacy trainEnd end-of-day - 1 microsecond).
- Training labels/cases conservatively restricted to `targetDate <= static cutoff date - 1 day`, so a label whose target date equals the cutoff day is never used.
- Training outcomes: authoritative verified-played only (requireAuthoritative=True); targets extracted from the read-only main DB via `ml_minutes.extract_regulation_targets`.
- Validation: every case with targetDate in the fold window; deterministic 320 draws from the shared-exposure `predict_exposure` path using each case's own seed. Status-override cases and any evidence-rejected case are listed as exclusions, never fabricated.

## Target extraction and label classification

- Appearance rows: 42546; played: 35084; verified regulation: 34914; fallback: 170.
- Verified regulation coverage: 0.995154; target mode: `verified_regulation_minutes`; fallback reasons: `{'missing_quarter': 158, 'nonpositive_regulation_minutes': 12}`.
- Overtime rows: 876 (rate 0.025090221687575184); max OT 10.0 minutes.
- Outcome classifier counts: `{'excluded:result_state_verified_dnp': 7462, 'eligible_verified_played': 21628, 'eligible_authoritative': 21628, 'excluded:provisional_unverified_discipline': 13456, 'totalCandidateOutcomes': 42546, 'eligibleOutcomes': 21628, 'excludedOutcomes': 20918}`; eligible with minutes target: 21628.

## Per-fold results

| Fold | legacy trainEnd | static fit cutoff | conservative target date | earliest validation origin | train cases | train outcomes | target mode | validation cases | accepted exposure cases | excluded |
|---|---|---|---|---|---:|---:|---|---:|---:|---:|
| 1 | 2025-12-31 | `2025-12-25T11:59:59.999999+00:00` | 2025-12-24 | `2025-12-25T12:00:00+00:00` | 19182 | 6394 | verified_regulation_minutes | 16398 | 16398 | 0 |
| 2 | 2026-01-28 | `2026-01-22T11:59:59.999999+00:00` | 2026-01-21 | `2026-01-22T12:00:00+00:00` | 27765 | 9255 | verified_regulation_minutes | 13167 | 13167 | 0 |
| 3 | 2026-02-25 | `2026-02-19T11:59:59.999999+00:00` | 2026-02-18 | `2026-02-19T12:00:00+00:00` | 34164 | 11388 | verified_regulation_minutes | 17025 | 17025 | 0 |
| 4 | 2026-03-25 | `2026-03-19T11:59:59.999999+00:00` | 2026-03-18 | `2026-03-19T12:00:00+00:00` | 42222 | 14074 | verified_regulation_minutes | 11112 | 11112 | 0 |
| 5 | 2026-09-30 | `2026-09-30T23:59:59.999999+00:00` | 2026-09-29 | `2026-10-13T12:00:00+00:00` | 49689 | 16563 | verified_regulation_minutes | 6660 | 6660 | 0 |
| 6 | 2026-10-28 | `2026-10-22T11:59:59.999999+00:00` | 2026-10-21 | `2026-10-22T12:00:00+00:00` | 50139 | 16713 | verified_regulation_minutes | 18387 | 18387 | 0 |

## Reserved diagnostic block (already inspected; separate from folds 1-6)

- Label: already-inspected development diagnostic (not an untouched holdout; kept separate from folds 1-6).
- Window: 2026-12-01..2026-12-15; earliest validation origin `2026-11-24T12:00:00+00:00`.
- Static fit cutoff `2026-11-24T11:59:59.999999+00:00`; training targetDate <= 2026-11-23.
- Training cases/outcomes: 60252/20084; target mode verified_regulation_minutes.
- Validation cases accepted/excluded: 6090/0; drawCount 320; otDraws 51311.
- NPZ `data/eval/20261227/minutes-oof/diagnostic/minutes_predictions.npz`; sha256 `4b3890b0e6f3885313be6fcd7623de4ce4792a10ea57b5bdbc93479d6d59361a`; identity diff 0.0.
- This block is already-inspected December development evidence, not an untouched holdout, and is excluded from the folds 1-6 combined exposure file.

## Removed lead-offset training rows

- Fold 1: removed vs legacy train window: 686 outcomes / 2058 cases; reasons `{'after_static_fit_cutoff': 638, 'static_cutoff_day_conservatively_removed': 48}`; cases dropped for origin at/after static cutoff: 0.
- Fold 2: removed vs legacy train window: 638 outcomes / 1914 cases; reasons `{'after_static_fit_cutoff': 576, 'static_cutoff_day_conservatively_removed': 62}`; cases dropped for origin at/after static cutoff: 0.
- Fold 3: removed vs legacy train window: 700 outcomes / 2100 cases; reasons `{'after_static_fit_cutoff': 613, 'static_cutoff_day_conservatively_removed': 87}`; cases dropped for origin at/after static cutoff: 0.
- Fold 4: removed vs legacy train window: 671 outcomes / 2013 cases; reasons `{'after_static_fit_cutoff': 571, 'static_cutoff_day_conservatively_removed': 100}`; cases dropped for origin at/after static cutoff: 0.
- Fold 5: removed vs legacy train window: 0 outcomes / 0 cases; reasons `{}`; cases dropped for origin at/after static cutoff: 0.
- Fold 6: removed vs legacy train window: 762 outcomes / 2286 cases; reasons `{'static_cutoff_day_conservatively_removed': 45, 'after_static_fit_cutoff': 717}`; cases dropped for origin at/after static cutoff: 0.

## Exposure array validation

- Fold 1: valid=True, rows=16398, drawCount=320, caseIdSha256=`8997bbab0ddf48d1e894840f134007589914a0df103c050916fa3ace3a8eaf97`, max|reg+ot-game|=0.0, sourceIdentityDiff=0, maxReg=42.56187730452002, maxOT=10.0, overtimeDraws=216001, fallbackDraws=0.
  - Head batching: cases=16398, sample exactness checks=3, sample max raw-quantile diff=0.0.
- Fold 2: valid=True, rows=13167, drawCount=320, caseIdSha256=`40f5139370c21532059e5eb0902dfb73604750848269293ed6e4e7d8f22b3fe3`, max|reg+ot-game|=0.0, sourceIdentityDiff=0, maxReg=42.16807692422686, maxOT=10.0, overtimeDraws=133612, fallbackDraws=0.
  - Head batching: cases=13167, sample exactness checks=3, sample max raw-quantile diff=0.0.
- Fold 3: valid=True, rows=17025, drawCount=320, caseIdSha256=`017c6d6b026bf4a84298e98fa8034e04cbad8a926c9504c6f957efc42a968052`, max|reg+ot-game|=0.0, sourceIdentityDiff=0, maxReg=40.769926462411036, maxOT=10.0, overtimeDraws=161685, fallbackDraws=0.
  - Head batching: cases=17025, sample exactness checks=3, sample max raw-quantile diff=0.0.
- Fold 4: valid=True, rows=11112, drawCount=320, caseIdSha256=`b03ab7b64892551686e9f75314190dff1b6ebe259fae09ecc9917c3fd370f12e`, max|reg+ot-game|=0.0, sourceIdentityDiff=0, maxReg=41.934893161768706, maxOT=10.0, overtimeDraws=94731, fallbackDraws=0.
  - Head batching: cases=11112, sample exactness checks=3, sample max raw-quantile diff=0.0.
- Fold 5: valid=True, rows=6660, drawCount=320, caseIdSha256=`0cc447dec3ca5b6169e53a440c9e0e66a06aead844b3e701c2a36cb82384e88a`, max|reg+ot-game|=0.0, sourceIdentityDiff=0, maxReg=42.149002811850856, maxOT=10.0, overtimeDraws=59108, fallbackDraws=0.
  - Head batching: cases=6660, sample exactness checks=3, sample max raw-quantile diff=0.0.
- Fold 6: valid=True, rows=18387, drawCount=320, caseIdSha256=`c4e2ecf6af775a6139cf12a824c752441f3e03348fcdf1f270b015ab35435ec4`, max|reg+ot-game|=0.0, sourceIdentityDiff=0, maxReg=41.35715042577012, maxOT=10.0, overtimeDraws=147704, fallbackDraws=0.
  - Head batching: cases=18387, sample exactness checks=3, sample max raw-quantile diff=0.0.

## Array schema

`data/eval/20261227/minutes-oof/exposure_fixtures.npz` and each per-fold `minutes_predictions.npz` use row-aligned arrays:

- `caseId`, `outcomeId`, `targetDate`, `origin`, `playerId`, `gameId` (unicode)
- `fold` (int16), `seed` (uint64 case seed), `drawCount` (int32 scalar)
- `gameMinutes`, `regulationMinutes`, `overtimeMinutes` (float64 `[N, 320]`; identity exact within 1e-9)
- `overtimeFlag` (uint8 `[N, 320]`, 1 iff OT > 0), `fallbackFlag` (uint8 `[N, 320]`)

Join rows by `caseId`/`outcomeId`; fold slices and per-fold counts are in `exposure_fixtures_index.json`. Per-fold model artifacts, where saved, are under `fold_<n>/artifact/`.

## Output files and hashes

| File | Bytes | SHA-256 |
|---|---:|---|
| `corrected-cli-attempt.log` | 241 | `53f70849a03d0ce057c8bf136ff2a6b09ff6b20305129f35057c07679b9c9906` |
| `corrected-path-blocker.json` | 2191 | `d3a2daf2f9a83f351ac2db69aa69ebbe52d9608fd2a6b4f684592f13977bb508` |
| `diagnostic/artifact/arrays.npz` | 533918 | `627e9a03d174226d933cb40603699bb19301b064635b08f7615e4aadcf28704b` |
| `diagnostic/artifact/artifact_manifest.json` | 1516881 | `20dad7e984675594b3d705dcf9ed17be72b9df2d6650b4d764bb767a5de190ac` |
| `diagnostic/artifact/payload.json` | 653207 | `4f176a6b45ede775acb4600d6cc701f3fe56d03118a6bbc2f3393aed56441ad4` |
| `diagnostic/minutes_predictions.npz` | 27682659 | `4b3890b0e6f3885313be6fcd7623de4ce4792a10ea57b5bdbc93479d6d59361a` |
| `diagnostic/predictions_index.json` | 5159 | `59ef64e1604298a1dd84c6b3cfae3bcef02c1446a81ebaa64f0111f74e9d5c84` |
| `exposure_fixtures.npz` | 376367862 | `131e6412be1b3785c8eb188e11438aed8032814bd0a9de69c47fe0eb93d02281` |
| `exposure_fixtures_index.json` | 4676 | `464002b77a9e942e0db044dbf49454bb6d0482b435638a2b50176e5b6dda08dd` |
| `fold_1/artifact/arrays.npz` | 499539 | `7ad2c0e3f5619f393646716800db8158f4df5f020d33dcc4befddb39e1ff1417` |
| `fold_1/artifact/artifact_manifest.json` | 486995 | `e022f4d14851886be8f917eeee97b238988e275be17a1a06f2250627b7433c48` |
| `fold_1/artifact/payload.json` | 219766 | `a30f25b28a9aa91fb7bc711fd6ac5bdf2477ccab5ed566bf882af8d1ec504e0b` |
| `fold_1/minutes_predictions.npz` | 74719932 | `7e2091a5d716e2a6920f783f94074eee09393da26dfc6c431944922886319012` |
| `fold_1/predictions_index.json` | 5885 | `8280ccaa372fceab544200e2d851589551e0800d69763b494e717e31fd680e7e` |
| `fold_2/artifact/arrays.npz` | 507140 | `d4ca77a63166b524cc47067626c0ae58b07864db397d6044f540c4dc1a815ae9` |
| `fold_2/artifact/artifact_manifest.json` | 703533 | `292d71f78287785316dc067cf095dee17dd3bd5c10e08fbdec5127a524725952` |
| `fold_2/artifact/payload.json` | 310807 | `f50f8f48e027fe0b2e1e50cc05cc7856cc1f539bcb2a11dc1e7b4c341f6a529b` |
| `fold_2/minutes_predictions.npz` | 59888850 | `b0094c89018893dc13829ef0cd0cf69a0b57e0daf8350f6ba0052237367db1bd` |
| `fold_2/predictions_index.json` | 5834 | `d6e7c8ea8a64e44ff0fee709e458a31db5ad7a6803341f62d1d52eaef915b9ae` |
| `fold_3/artifact/arrays.npz` | 512235 | `7be9cc9ef987d0cc65a085a7af492b3e54f56c7fb0986c4c662908b2d1f4b1f3` |
| `fold_3/artifact/artifact_manifest.json` | 864973 | `c9f5e9aaff1359e8f364d71076ef7573a9e0669962e4eb07a9edaa0fe77a08ae` |
| `fold_3/artifact/payload.json` | 378860 | `a88d96fc14ceb273ec487bde8bfb7974a8aa7cdb3efa842444f0bb565dff92a3` |
| `fold_3/minutes_predictions.npz` | 77432539 | `bc425ceab93c32e160bbd7507b65b4f682d5ed9cc0c3dc83c6e0bbc874bb0b1a` |
| `fold_3/predictions_index.json` | 5918 | `6963e1702e38cfecf65a1a24810273535911e08409e40dcdb489650a47038792` |
| `fold_4/artifact/arrays.npz` | 517910 | `a5c5b130eacc055ae7d868bddd9f3435c8ac65e1f1f5f524420b3716fd14b770` |
| `fold_4/artifact/artifact_manifest.json` | 1068455 | `328e9d10bc4f0c3f1a16f1f118a803d398a28c8a78988665f8f6f4e63e8afc04` |
| `fold_4/artifact/payload.json` | 464444 | `f5b7530b9b5b47d07feab898acde4faa8d24ba28b6ec4dca625780ee095b1e76` |
| `fold_4/minutes_predictions.npz` | 50565273 | `483945272d17ff2c1a9c0a21ee5bed58ba5718ee50adec50e679a391fe64d257` |
| `fold_4/predictions_index.json` | 5868 | `4288d883c8dd9204f1e4d4e0bd2af2cc39175b1be08cfbe57d472b4861f33ee7` |
| `fold_5/artifact/arrays.npz` | 523925 | `d2778eb6142294fd406321cac4dc9b174111c465244d5b3f9b211c0c4d7b18b1` |
| `fold_5/artifact/artifact_manifest.json` | 1257093 | `a644a7132c73117096003d0f640f4b71f2a55901923efdbfc3906ad67416a314` |
| `fold_5/artifact/payload.json` | 543897 | `55415a82fae840dadb12d15329286ea0cb37a80eff74f2eba03be27f171d5615` |
| `fold_5/minutes_predictions.npz` | 30275984 | `ede2f41916c192e514c221e41fc28aff426761fcc21701e32732f8f4ae16efec` |
| `fold_5/predictions_index.json` | 5793 | `e73a01c7c0bcfd4a73b370d16bdfb5c790400e83b667fed14ec6a90f95fe8ad0` |
| `fold_6/artifact/arrays.npz` | 524993 | `08385ad9e97fed9d98aa6bec468aef1620df0720c484c1297c2f45e5d7d26423` |
| `fold_6/artifact/artifact_manifest.json` | 1268377 | `71ab29ba7568787f65b1a0206ef59ab33c8bcaa0f5de7325b088a56d95773a43` |
| `fold_6/artifact/payload.json` | 548519 | `7ede0fcddaea3bb2ef694fe05e0e23248d46168ec5d9a1ad81241f7ca4bf60a3` |
| `fold_6/minutes_predictions.npz` | 83503094 | `344ddf0a2a6df31270a48733cbe231ef6cedb227023bf34f93a4b6cf337359e6` |
| `fold_6/predictions_index.json` | 5844 | `3751b6632ddf76a2102b547579b14fcec94be978931259793c45768f3eb45d3c` |
| `manifest.json` | 15149 | `4f9f5b450f933fef9adfb20bf3eb23770f0e8fee1346e5dfd1e0676e137bb949` |

Portable hash list: `data/eval/20261227/minutes-oof/sha256sums.txt`.

## Timings

- Load dataset: 45.2s
- Extract targets: 0.9s
- Classify outcomes: 5.3s
- fold_1: fit 14.0s, exposure 75.9s (resumed existing output)
- fold_2: fit 20.0s, exposure 116.5s (resumed existing output)
- fold_3: fit 21.9s, exposure 147.6s (resumed existing output)
- fold_4: fit 22.8s, exposure 96.3s (resumed existing output)
- fold_5: fit 19.6s, exposure 74.9s, total 96.0s
- fold_6: fit 21.2s, exposure 222.0s, total 246.6s
- Total: 580.4s

## Limitations

- The current-feature dataset lacks corrected per-case `inputProvenance`; this is a retrospective diagnostic OOF, not a corrected/authoritative OOF.
- Minutes targets come from the current read-only main DB appearance rows; most appearance `known_from` values are 2026-12-16, so target revision availability cannot be certified point-in-time. The cutoff is enforced on target dates only, conservatively, as requested.
- Training uses authoritative verified-played outcomes only; provisional-unverified-discipline played outcomes are excluded from the primary diagnostic fits.
- No tuning, comparator fitting, cap post-processing, or downstream fantasy composition is performed here. Default minutes-head settings are used unchanged.
- Folds 5/6 validation target extraction has some missing targets for played outcomes (see coverage counts); exposure generation does not depend on validation labels.
