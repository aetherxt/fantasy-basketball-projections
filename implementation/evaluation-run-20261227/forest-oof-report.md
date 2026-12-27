# Forest earlier-fold OOF predictions — diagnostic/non-authoritative

- **Status:** complete for rolling folds **1-6** at **320 draws per validation case** (6/6 fits and 6/6 exports succeeded, 0 failures) **plus a separate already-inspected `diagnostic` block** for targetDate 2026-12-01..2026-12-15 (`reserved_diagnostic`) at 320 draws, saved in separate files. The diagnostic block is not part of folds 1-6 OOF predictions, metrics, pooling, or weight fitting.
- **Evidence label:** `diagnostic_retrospective_non_authoritative`. This run is retrospective diagnostic material only. It is **not** authoritative point-in-time evidence and is **not** activation, release, or gate evidence. No main SQLite DB row, plan file, model default, shared package source, or tracked source file was modified. Nothing was committed.
- **Data:** `data/eval/20261227/v2-diagnostic-full` (`part2-task1-feature-dataset-2` / `pit-ml-features-2`, `origin-only-feature-contract-1`), 127,638 cases and 42,546 outcomes. It lacks corrected per-case `inputProvenance` and was built from current final DB rows.
- **Output root:** `data/eval/20261227/forest-oof/`
- **Script:** `implementation/scripts/eval_forest_oof_v2.py` (SHA-256 `09c27208f7098f7e88e7f1a0e4549ae5c579faf8756d7927bb06d45aea56a7a2`)
- **Config (frozen before fitting):** `nEstimators=200`, `maxDepth=10`, `minSamplesLeaf=40`, `maxFeatures=0.75`, `randomState=20261220`, `nJobs=2`. **No tuning was done**; folds 5/6 were not used to choose settings for any fold. The archived depth-12/leaf-25 selection was not used.
- **Run completion:** folds 1-6 manifest `createdAtUtc` `2026-12-27T11:50:13Z`; separate diagnostic block added and manifest updated at `2026-12-27T12:18:57Z` (`updatedAtUtc`).

## Exact commands

Run from `/home/aether/Documents/fantasy/fantasy-projections`. The pinned interpreter is `fantasy_projections/.venv/bin/python`; bytecode writing is disabled and thread counts are capped at 2.

```bash
cd /home/aether/Documents/fantasy/fantasy-projections

# Initial single-fold end-to-end smoke run (fit + export + combine + manifest).
# This produced the fold-1 artifact that the full run then reused.
PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 \
  MKL_NUM_THREADS=2 NUMEXPR_NUM_THREADS=2 \
  fantasy_projections/.venv/bin/python implementation/scripts/eval_forest_oof_v2.py \
  --folds 1 --no-reuse-artifacts

# Full folds 1-6 run. It reused the matching fold-1 artifact and fit folds 2-6.
PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 \
  MKL_NUM_THREADS=2 NUMEXPR_NUM_THREADS=2 \
  fantasy_projections/.venv/bin/python implementation/scripts/eval_forest_oof_v2.py \
  --folds 1,2,3,4,5,6

# Separate reserved_diagnostic block. This reuses the folds 1-6 artifacts and
# outputs unchanged; the diagnostic artifact was fitted on the first invocation
# and reused on the final invocation (after a blockIds label-dtype correction).
PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 \
  MKL_NUM_THREADS=2 NUMEXPR_NUM_THREADS=2 \
  fantasy_projections/.venv/bin/python implementation/scripts/eval_forest_oof_v2.py \
  --diagnostic-only
```

The full folds 1-6 run finished in **2,032.1 s** (dataset load 26.1 s). The earlier single-fold smoke run finished in 218.4 s (load 38.0 s, fold-1 fit 79.7 s, fold-1 export 89.5 s). A single-fold artifact reuse check requires identical normalized config and identical static cutoff; fold 1 matched and was reused (`fitSeconds=0.0`, `artifactReused=true`).

The first diagnostic-only invocation fitted the separate diagnostic artifact in 363.5 s and exported in 129.1 s (521.3 s total). After correcting the `blockIds` label dtype, the final diagnostic-only invocation reused that artifact (fit 0.0 s) and exported in 74.5 s (106.4 s total). The diagnostic fit ID and artifact are unchanged; the final invocation rewrote the diagnostic predictions/metrics/export and updated the manifest.

## Static fold cutoffs and leakage controls

Per the lead correction, the **legacy `trainEnd` is only recorded, not used as the fit cutoff**. For each fold the script took the actual validation cases in the unchanged targetDate window, computed `earliestValidationOrigin`, and set:

- `staticFitCutoff = earliestValidationOrigin - 1 microsecond`;
- conservative training limit `targetDate <= (staticFitCutoff UTC date - 1 day)`;
- every retained training origin must be strictly before `staticFitCutoff`;
- training cases/labels use the legacy eligibility rules and only the date-limited training set; validation outcomes are never in the training outcome map.

All validation cases and origins were retained. All fold-level checks were true (see `validation.foldChecks` in `manifest.json`).

| Fold | Legacy trainEnd | Earliest validation origin | Static fit cutoff | Conservative max train targetDate | Validation window |
| ---: | --- | --- | --- | --- | --- |
| 1 | 2025-12-31 | 2025-12-25T12:00:00+00:00 | 2025-12-25T11:59:59.999999+00:00 | 2025-12-24 | 2026-01-01..2026-01-28 |
| 2 | 2026-01-28 | 2026-01-22T12:00:00+00:00 | 2026-01-22T11:59:59.999999+00:00 | 2026-01-21 | 2026-01-29..2026-02-25 |
| 3 | 2026-02-25 | 2026-02-19T12:00:00+00:00 | 2026-02-19T11:59:59.999999+00:00 | 2026-02-18 | 2026-02-26..2026-03-25 |
| 4 | 2026-03-25 | 2026-03-19T12:00:00+00:00 | 2026-03-19T11:59:59.999999+00:00 | 2026-03-18 | 2026-03-26..2026-04-30 |
| 5 | 2026-09-30 | 2026-10-13T12:00:00+00:00 | 2026-10-13T11:59:59.999999+00:00 | 2026-10-12 | 2026-10-01..2026-10-28 |
| 6 | 2026-10-28 | 2026-10-22T12:00:00+00:00 | 2026-10-22T11:59:59.999999+00:00 | 2026-10-21 | 2026-10-29..2026-11-30 |

The static-cutoff correction removed training rows that the legacy `trainEnd` would have allowed. Fold 5 had no rows to remove because the diagnostic dataset has no cases between 2026-04-12 and 2026-10-20; its earliest validation origin is nevertheless 2026-10-13, so the static cutoff is correctly later than the legacy trainEnd while still before every validation origin.

**Separate diagnostic block:** targetDate validation window **2026-12-01..2026-12-15** (`reserved_diagnostic` split), earliest actual validation origin **2026-11-24T12:00:00+00:00**, static fit cutoff **2026-11-24T11:59:59.999999+00:00**, conservative training targetDate <= **2026-11-23**, 6,090 validation cases and 2,030 validation outcomes. The naive pre-window comparison cutoff (legacy-style) was 2026-11-30; the static cutoff removed 3,477 training cases / 1,159 training outcomes, and 1,928 legacy training cases had origin at/after the static cutoff. Validation cases were verified to all carry `split=reserved_diagnostic`. This block is **already-inspected development diagnostic, not untouched/holdout**.

## Training counts, removals, and eligibility/exclusions

Counts are unique case IDs / unique outcome IDs. `Legacy` means targetDate <= legacy `trainEnd`; `Static` means targetDate <= conservative max date and origin < static cutoff. `Origin>=cutoff` counts legacy training cases whose origin was at/after the static cutoff. Fit rejections come from the legacy `ForestDonorCandidate.fit` eligibility rules.

| Fold | Legacy train cases/outcomes | Static train cases/outcomes | Removed cases/outcomes | Legacy train cases origin>=cutoff | Fit eligible cases/outcomes | Fit rejections (non-played / not usable) |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 38,799 / 12,933 | 34,596 / 11,532 | 4,203 / 1,401 | 2,058 | 25,676 / 9,144 | 5,598 / 3,322 |
| 2 | 55,197 / 18,399 | 51,195 / 17,065 | 4,002 / 1,334 | 1,881 | 39,364 / 13,714 | 8,445 / 3,386 |
| 3 | 68,364 / 22,788 | 63,978 / 21,326 | 4,386 / 1,462 | 2,004 | 49,825 / 17,212 | 10,668 / 3,485 |
| 4 | 85,389 / 28,463 | 81,084 / 27,028 | 4,305 / 1,435 | 2,039 | 63,764 / 21,884 | 13,647 / 3,673 |
| 5 | 96,501 / 32,167 | 96,501 / 32,167 | 0 / 0 | 0 | 76,160 / 26,035 | 16,554 / 3,787 |
| 6 | 103,161 / 34,387 | 97,956 / 32,652 | 5,205 / 1,735 | 2,636 | 77,018 / 26,321 | 17,043 / 3,895 |
| Diagnostic block | 121,548 / 40,516 | 118,071 / 39,357 | 3,477 / 1,159 | 1,928 | 93,073 / 31,738 | 20,808 / 4,190 |

No training case was dropped by the additional origin filter (`trainingCasesExcludedByOriginFilter=0` for all folds); the conservative targetDate limit already covers them. The `Origin>=cutoff` count is larger than the removed case count because some legacy cases with targetDate on the cutoff date had earlier origins and were still removed conservatively. Training and validation case-ID sets and outcome-ID sets were disjoint in every fold.

## Validation counts, fit identities, and timings

| Fold | Validation cases | Validation outcomes | Exported cases | Exported compact lines | Fit ID | Fit seconds | Export seconds |
| ---: | ---: | ---: | ---: | ---: | --- | ---: | ---: |
| 1 | 16,398 | 5,466 | 16,398 | 9,619 | `0b28e8104eab634f9971c13831e5b0a8` | 79.7 (smoke run) | 60.9 |
| 2 | 13,167 | 4,389 | 13,167 | 14,167 | `f34d6362f95150235ceed238df407a7a` | 137.4 | 87.9 |
| 3 | 17,025 | 5,675 | 17,025 | 17,669 | `397b0bcedd7d7a6c47ec7be4733f13bb` | 179.0 | 167.6 |
| 4 | 11,112 | 3,704 | 11,112 | 22,344 | `85bf7abd80343b52723399f63d9f61d2` | 212.5 | 132.7 |
| 5 | 6,660 | 2,220 | 6,660 | 26,465 | `cfcd0bf5c19e9a5de615c19c56a06929` | 233.2 | 96.1 |
| 6 | 18,387 | 6,129 | 18,387 | 26,784 | `6f127a33a882dd2e7fd9658732d1635d` | 328.0 | 314.9 |
| Diagnostic block (not OOF) | 6,090 | 2,030 | 6,090 | 32,163 | `cd28439d986aa902871777d7908cd71c` | 363.5 | 74.5 (final) |
| **Total** | **82,749** | — | **82,749** | **26,784 combined unique** | — | — | — |

All 82,749 OOF validation cases were exported (100% coverage); the combined `predictions.npz` deduplicates the per-fold line tables to 26,784 unique complete lines. Per-fold export counts and verification passed for all six folds. No override rows were present (`overrideAppliedRows=0`). The diagnostic block's 6,090 cases and 32,163 lines are stored separately in `predictions_diagnostic.npz` / `exports/diagnostic/` and are not merged into the OOF package.

## Per-fold simple metrics (primary scoring, weighted)

Metrics are computed from the exported 320 primary score draws over `playedVerified` rows whose outcome is authoritative-scorable under the shared central classifier; weights are the exported `caseWeight` (total training weight 1 per outcome, so weighted case count corresponds to distinct outcomes). CRPS, coverage 50/80, and threshold Brier at `[10.6, 16.5, 19.95, 22.35]` are weighted means. The same metrics unweighted, plus median MAE, widths and pinball losses, are in `metrics.json`.

| Fold | Scored rows | Distinct outcomes | Weight sum | CRPS | Coverage 50 | Coverage 80 | Brier 10.6 | Brier 16.5 | Brier 19.95 | Brier 22.35 |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 8,439 | 2,813 | 2,813.0001 | 3.083657 | 0.516293 | 0.815855 | 0.163153 | 0.129134 | 0.090190 | 0.067824 |
| 2 | 6,585 | 2,195 | 2,195.0001 | 3.232070 | 0.496887 | 0.792255 | 0.179461 | 0.134866 | 0.088165 | 0.064266 |
| 3 | 7,971 | 2,657 | 2,657.0001 | 3.132937 | 0.526157 | 0.814829 | 0.171587 | 0.127299 | 0.092277 | 0.064747 |
| 4 | 5,454 | 1,818 | 1,818.0001 | 3.591716 | 0.468280 | 0.752475 | 0.199367 | 0.158645 | 0.105629 | 0.074884 |
| 5 | 2,736 | 912 | 912.0000 | 3.484923 | 0.466374 | 0.771199 | 0.191202 | 0.130521 | 0.088035 | 0.066638 |
| 6 | 9,543 | 3,181 | 3,181.0001 | 3.234595 | 0.507702 | 0.807712 | 0.170295 | 0.122701 | 0.088505 | 0.064562 |
| **Pooled** | **40,728** | **13,576** | **13,576.0004** | **3.247655** | **0.503290** | **0.798443** | **0.175848** | **0.132239** | **0.091799** | **0.066748** |
| Diagnostic block (not OOF, already inspected) | 2,916 | 972 | 972.0000 | 2.990432 | 0.558642 | 0.838820 | 0.157799 | 0.119390 | 0.081869 | 0.060033 |

Exported `playedVerified` rows totalled 67,611; 40,728 rows were authoritative-scorable and contributed to metrics, while 26,883 `playedVerified` rows were not authoritative-scorable under the shared central classifier (unverified/incomplete scoring evidence; they were not zero-filled or relabelled). These metrics are simple diagnostics, not official gates.

For the separate diagnostic block, 2,916 rows were authoritative-scorable and 2,205 `playedVerified` rows were not authoritative-scorable. These diagnostic metrics are not included in the pooled OOF row/metrics and did not influence any forest fit or selection.

## Output files and SHA-256 hashes

Key files under `data/eval/20261227/forest-oof/`:

| File | Bytes | SHA-256 |
| --- | ---: | --- |
| `predictions.npz` | 155,092,972 | `c1b07633eb2ffc14dd368c519889fdf6af373b8966e20bcef836280254ccc88c` |
| `manifest.json` (file hash) | 120,571 | `551c8c405eaf71b5e00d6a69720ec00e302410fc3b6de329abc159062ee385ac` |
| `manifest.json` (canonical `manifestSha256`) | — | `9877638ca6338813e0e5cd272585b54602756b8dc8cf1279602f0b7d46271d18` |
| `metrics.json` | 14,951 | `ff7b25ea647fba91e6ebee9d4fde15b36993905a7c66e87b0912f3d4fcef66e2` |
| `predictions_diagnostic.npz` | 12,614,594 | `c4ff9e47111247b8e446243b97ec57823e16c497f22413151c80c271dfb94b6d` |
| `metrics_diagnostic.json` | 2,995 | `265386f3207fe1a26239c4fc1e6cec200beffe0e0a5aeae14b33cbac2e32348b` |
| `exports/fold1/manifest.json` | 6,768 | `f28fd29906a3b3f5acb61c58bddcc9f06b6cd285eeaf1f9530c784c16ecce1c8` |
| `exports/fold2/manifest.json` | 6,776 | `237f4da2b60482c28c42e9af2437e6cf9d34a69c8857ee0fe38bff981e00b2cc` |
| `exports/fold3/manifest.json` | 6,776 | `012d527927499a145457bea40270f5ddd8dcef18d69f87cdf64fd15a7f144dd8` |
| `exports/fold4/manifest.json` | 6,776 | `1d38cd8a418935e4e103d04c0eec8ef475eee9d069a90a65f40d378156e0a9cd` |
| `exports/fold5/manifest.json` | 6,769 | `e2bddc151f4e4cb30b4cf9025c0e872b05f8372671cb9f9fbd43f75af0b63ec5` |
| `exports/fold6/manifest.json` | 6,777 | `12e7cb386b40e1316f425d0c4bd7362c0f48734aeaa0d45ed980980d33eb724d` |
| `exports/diagnostic/manifest.json` | 6,775 | `5248ca97b36a6707d8533a0d5184faadeca1a8a609f9972deb42b356f741cac1` |
| `artifacts/diagnostic/artifact_manifest.json` | 2,408,023 | `91687fc18055d8fe36d6d637c04e6821b97b1018ea0d16c8e3bc43daa61554ae` |

**Input dataset hashes (verified in manifest):**

| File | Bytes | SHA-256 |
| --- | ---: | --- |
| `manifest.json` | 49,541 | `3c5cc071c5e38d51290036be7872b47c962f1bae3257e01891012f1108b6d580` |
| `cases.jsonl.gz` | 26,201,374 | `36677d821dadb8eee59cb28f640b41f1d78ba2e5c116cbd7008aa0ee0d63a7f6` |
| `features.npz` | 58,125,643 | `3343a1d029e687d52f91e76e0db873b7ffa2d250d0052b9e046b1767925ef16d` |
| `outcomes.jsonl.gz` | 4,178,945 | `18520e26af67d4391adc5da643d8b87ecc9beff2bf118e6f2843547779c54324` |

Per-fold fitted artifacts are under `artifacts/fold{1..6}/`; their artifact manifest hashes are listed in `manifest.json` under `folds[].fit.artifact.manifestSha256`. The separate diagnostic artifact is under `artifacts/diagnostic/` (canonical artifact manifest SHA-256 `b79a74445771b331df7130b048dbe5a5db5a82699bb206a763f21c3253fec200`; file SHA-256 above). The manifest's `files` map contains hashes and byte sizes for all **46** manifested output files (OOF predictions/metrics, per-fold exports and artifacts, plus the diagnostic predictions/metrics, export, and artifact). A separate read-only check re-hashed all 46 files and verified 0 mismatches, verified the canonical manifest hash, and read the NPZ headers to confirm shapes/dtypes.

`predictions.npz` (folds 1-6 OOF only) contents include: `caseIds`, `outcomeIds`, `targetDates`, `origins`, `playerIds`, `gameIds`, `folds`, `seeds`, `caseWeights`, `playedVerified`, `overrideApplied`, `fitIds`, `trainingCutoffs`, `scoreDraws` `[82749,320]` float64 (primary), `minutesDraws` `[82749,320]` float64, `boxLineIndex` `[82749,320]` uint16, `lineTable` `[26784,16]` int16, `lineMinutes` float64, `lineDisciplineVerified`, and exact `lineScoresPrimary`/`lineScoresAlternate`/`lineScoresMinute`. Rows are ordered by fold ascending, then the module's `_sort_cases_shared` order. Alternate/minute scoring and arbitrary rescoring can be reconstructed from the compact line table plus aligned minutes; all draw indices are in range.

`predictions_diagnostic.npz` has the same reconstructible structure for the separate already-inspected block: `blockIds` (all `reserved_diagnostic`), `caseIds`, `outcomeIds`, `targetDates`, `origins`, `playerIds`, `gameIds`, `seeds`, `caseWeights`, `playedVerified`, `overrideApplied`, `fitIds`, `trainingCutoffs`, `scoreDraws` `[6090,320]` float64, `minutesDraws` `[6090,320]` float64, `boxLineIndex` `[6090,320]` uint16, `lineTable` `[32163,16]` int16, `lineMinutes`, `lineDisciplineVerified`, and exact `lineScoresPrimary`/`lineScoresAlternate`/`lineScoresMinute`. Its rows were validated to match the 6,090 validation-window case IDs exactly, to use the diagnostic fit ID and static cutoff, and to be finite/reconstructible.

## Separate already-inspected diagnostic block

This block was fitted and exported after folds 1-6 and is stored entirely separately:

- **Label:** already-inspected development diagnostic; `alreadyInspected=true`, `untouched=false`; not a holdout block and not OOF evidence.
- **Split/window:** `reserved_diagnostic`, targetDate **2026-12-01..2026-12-15**.
- **Fit identity:** fit ID `cd28439d986aa902871777d7908cd71c`, static fit cutoff `2026-11-24T11:59:59.999999+00:00` (earliest actual validation origin `2026-11-24T12:00:00+00:00`), training targetDate <= 2026-11-23. Fit eligible 93,073 cases / 31,738 outcomes; fit rejections 20,808 non-played and 4,190 not usable for played modeling; 196 eligible dates (156 growth, 40 donor).
- **Counts:** 6,090 validation cases / 2,030 validation outcomes; all 6,090 exported; 32,163 unique compact complete lines; 320 draws per case; 0 override rows.
- **Metrics:** 2,916 authoritative-scorable rows / 972 outcomes; weighted CRPS 2.990432, coverage50 0.558642, coverage80 0.838820, threshold Brier 0.157799 / 0.119390 / 0.081869 / 0.060033 at 10.6 / 16.5 / 19.95 / 22.35. See the metrics table above.
- **Files:** `predictions_diagnostic.npz`, `metrics_diagnostic.json`, `exports/diagnostic/`, and `artifacts/diagnostic/`; all listed with hashes in the manifest's top-level `diagnosticBlock` and `files`. The legacy exporter requires an integer fold key, so a **pseudo export fold id 0** was used; it is a diagnostic sentinel and not one of OOF folds 1-6.
- **Isolation:** it is not included in the folds 1-6 `predictions.npz`, `metrics.json`, pooled OOF metrics, or OOF weight fitting. Re-running `--diagnostic-only` did not change the OOF `predictions.npz` (SHA-256 `c1b07633...`) or `metrics.json` (SHA-256 `ff7b25ea...`); only the diagnostic files and the manifest were updated.
- **Checks:** all diagnostic cutoff/leakage checks and all diagnostic prediction checks were true (6,090 case IDs match the validation window exactly, no duplicates, all origins strictly after static cutoff, all rows use the static cutoff and diagnostic fit ID, finite/reconstructible draws, export verification true).

Operational logs `run-fold1.log` and `run-all.log` are adjacent to the outputs but are not part of the manifested prediction package.

## Validation summary

All of the following were verified in the script and recorded in `manifest.json`:

- **Cutoff strictness:** every fold's `staticFitCutoff` is strictly before its earliest validation origin and before every validation case origin; all 82,749 exported row origins are strictly after their fold cutoff (`allRowOriginsStrictlyAfterStaticCutoff=true`). The legacy `trainEnd` is recorded but was never used as the fit cutoff.
- **No leakage:** all training case origins are strictly before the static cutoff; all training case and outcome targetDates are on or before the conservative max date; training and validation case IDs and outcome IDs are disjoint; validation outcomes are absent from training outcome maps.
- **Identities and alignment:** 82,749 cases, 82,749 unique case IDs, no duplicates within or across folds, aligned lengths across case metadata/score draw/minutes/box-index arrays, 320 draws on every row.
- **Finiteness and reconstructibility:** all score draws, minutes draws, line values, and line minutes are finite; `scoreDraws == lineScoresPrimary[boxLineIndex]` and `minutesDraws == lineMinutes[boxLineIndex]` exactly; per-fold export line scores match the global remapped line table exactly (`maxScoreDiffsAfterRemap=0` for primary/alternate/minute).
- **Per-fold exports:** all six `verify_development_export` checks returned `verified=true`; export manifest file hashes and canonical hashes are recorded in the manifest.
- **Separate diagnostic block:** its own cutoff/leakage checks and predictions validation were all true: 6,090 unique case IDs exactly matching the 2026-12-01..2026-12-15 validation window, all origins strictly after the 2026-11-24T11:59:59.999999 cutoff, all rows using that cutoff and fit ID `cd28439d...`, aligned arrays, 320 draws, finite/reconstructible draws, and export verification `verified=true`.

## Limitations

1. **Diagnostic only / not authoritative.** `v2-diagnostic-full` has no corrected per-case `inputProvenance`; it was built from current final database rows and declared diagnostic retrospective material. This report and its artifacts cannot support an authoritative point-in-time, activation, release, or gate claim.
2. **Static cutoff derivation is a conservative diagnostic rule.** Cutoffs are derived from the earliest actual validation origin and training labels are limited to the preceding targetDate; outcomes in this dataset carry no `revisionKnownFrom` timestamps. Even with strict origin-before-cutoff checks, underlying feature availability/evidence quality remains the dataset's retrospective diagnostic quality.
3. **Candidate fallbacks are included.** The fitted artifact is the legacy `forest_historical_box_score_simulator` candidate, which internally mixes a recency/role raw simulator for thin-support cases and uses raw fallback for zero-donor cases. The exported draws are the candidate's coherent outputs, not a pure forest-only simulation.
4. **Metric coverage is a subset of played rows.** Only rows whose outcomes pass the shared authoritative scoring classifier contribute to metrics (40,728 of 67,611 `playedVerified` rows). The remaining 26,883 played rows are exported with draws but lack authoritative scoring evidence, so their metric contribution is absent rather than imputed. Metrics are simple diagnostic summaries, not official evaluation gates.
5. **No tuning / no comparator.** No hyperparameter or comparator selection was performed. Archived depth-12/leaf-25 settings were not used. Folds 5/6 were fitted only after the frozen config was applied to folds 1-4 and were not used for selection.
6. **Fold-1 reuse.** The fold-1 artifact was produced by the single-fold smoke run with the same frozen config and corrected static cutoff, then reused in the full run. The fold-1 fit ID is recorded above; all other folds were fitted in the full run.
7. **Diagnostic block is already inspected, not untouched.** The reserved_diagnostic window is explicitly already-inspected development diagnostic material; it is not a holdout or untouched confirmation block and its metrics are not pooled with folds 1-6 OOF metrics or used for weight fitting.
8. **Pseudo export fold id 0.** The diagnostic block uses legacy export fold id 0 only because the exporter requires an integer key. It is stored under `exports/diagnostic/` and clearly marked; it must not be treated as a seventh OOF fold.
