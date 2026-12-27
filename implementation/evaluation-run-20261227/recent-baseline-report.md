# Recent-score baseline reference — v2-diagnostic-full (folds 1-6 + diagnostic block)

**Role: recent-score reference / diagnostic only.** This is the Part II
`fantasy_projections.ml_replay.RecentEmpiricalBaseline` diagnostic score
reference. It is **not** the released production model and must not be used as
a production comparator, fitted forecast, or authoritative production
reference. The fold block is labelled `recent_score_reference_diagnostic_only`
and the separate reserved-diagnostic block is labelled
`development_diagnostic_recent_score_reference`; both are
`diagnosticOnly: true`, `productionEquivalent: false`, and
`authoritative: false`.

Generated at `2026-12-27T12:19:26+00:00` (manifest `createdAt`), artifact
version `recent-empirical-baseline-oof-v2-2-diagnostic-block`. Full run wall
time `197.627 s` on the pinned interpreter.

## Outputs

| Artifact | Bytes | SHA-256 |
|---|---:|---|
| `data/eval/20261227/recent-baseline/predictions.npz` (folds 1-6 only) | 34,529,450 | `f1fb250484bf27333fd8c19af4a39c95cabc06b7c75fb1f230bb12690bc540f3` |
| `data/eval/20261227/recent-baseline/diagnostic-predictions.npz` (separate diagnostic block) | 2,572,888 | `f42d815f3e90ebb3be35adee7da0f87078287832687e4c8987420bf6156282cd` |
| `data/eval/20261227/recent-baseline/manifest.json` | 822,379 | `aa38529179747aaf290877cd19d494d8b35569aec76d700354f4de4c59a04631` |
| `implementation/scripts/eval_recent_baseline_oof_v2.py` | — | `44817197763cc2b5db836824771cad51e1567cc6e688fbe4fa9d564beed0eb02` |

The folds 1-6 `predictions.npz` was unchanged by adding the separate
diagnostic block (same arrays and same SHA-256 as before). The diagnostic block
is **not** mixed into that file.

`predictions.npz` is aligned fold-ascending (1, 2, 3, 4, 5, 6), then
`cases.jsonl.gz` input order within each fold. Arrays:

- Required: `caseIds` (`<U55`), `outcomeIds` (`<U29`), `targetDates` (`<U10`),
  `folds` (`int8`), `seeds` (`uint64`), `scoreDraws` (`float32`, shape
  `(82749, 320)`).
- Per-case baseline metadata: `coverageStatus`, `coverageSource`,
  `historyOutcomes` (`int32`), `sampledCandidates` (`int32`),
  `moduleStrictDateCutoff`, `foldStaticEvidenceCutoffExclusive`,
  `latestSelectedHistoryDate`.
- Scalars/constants: `baselineKind`, `baselineLabel`, `scoringVersion`,
  `drawCount`, `metricThresholds`.

`diagnostic-predictions.npz` has the same aligned classification/prediction
schema for its own 6,090 cases, in `cases.jsonl.gz` input order within
`targetDate 2026-12-01..2026-12-15` (split `reserved_diagnostic`), with these
keys: `caseIds`, `outcomeIds`, `targetDates`, `seeds`, `scoreDraws`
(`float32`, shape `(6090, 320)`), `coverageStatus`, `coverageSource`,
`historyOutcomes`, `sampledCandidates`, `moduleStrictDateCutoff`,
`foldStaticEvidenceCutoffExclusive`, `latestSelectedHistoryDate`,
`baselineKind`, `baselineLabel`, `blockLabel`, `scoringVersion`, `drawCount`,
`metricThresholds`, `reservedDiagnosticMetricThresholds`.

All arrays are finite/valid: 320 draws per case, no duplicate `caseIds`, and
all shapes match their case counts. No outcome or played line was fabricated.

## Exact generation command

```bash
cd /home/aether/Documents/fantasy/fantasy-projections
PYTHONDONTWRITEBYTECODE=1 fantasy_projections/.venv/bin/python \
  implementation/scripts/eval_recent_baseline_oof_v2.py \
  --dataset data/eval/20261227/v2-diagnostic-full \
  --output data/eval/20261227/recent-baseline
```

The resolved interpreter was `/usr/bin/python3.14`; package versions recorded
in the manifest are Python `3.14.10`, NumPy `2.5.5`, SciPy `1.18.1`, PyArrow
`26.0.1`. The script reads the dataset in read-only mode and writes only under
`data/eval/20261227/recent-baseline/`; it does not modify the database, plans,
defaults, or shared package source.

Hash check command:

```bash
cd /home/aether/Documents/fantasy/fantasy-projections
sha256sum data/eval/20261227/recent-baseline/predictions.npz \
  data/eval/20261227/recent-baseline/diagnostic-predictions.npz \
  data/eval/20261227/recent-baseline/manifest.json
```

## Inputs and fold selection

- Dataset: `data/eval/20261227/v2-diagnostic-full`
  (`part2-task1-feature-dataset-2`, `featureVersion=pit-ml-features-2`,
  `featureContractVersion=origin-only-feature-contract-1`).
- 127,638 cases, 42,546 outcome records, feature matrix `(127638, 283)`,
  feature-column hash
  `f4c64fb0c4049f254058c0ae9035266ad4698026638968f4c6d232be87c7246d`.
- Canonical primary scoring weights from
  `manifest.canonicalScoringWeights.primary` (`scoringVersion`
  `37f110a6426b573b`; weights hash
  `37f110a6426b573bd1e42b5d6234e085c25ab31bffbf1e705c93c9050830ec10`).
- Fold validation windows are **unchanged** from the manifest's
  `rollingFolds[].validationStart..validationEnd` target-date windows. All
  82,749 selected cases and 27,583 unique outcome IDs match the manifest's
  per-fold `validationCaseCount`, `validationOutcomeCount`, and
  `validationOutcomeIdsSha256`; fold outcome-ID sets are disjoint and case IDs
  are unique.
- Separate diagnostic block: 6,090 cases / 2,030 unique outcomes with target
  dates `2026-12-01..2026-12-15` and split `reserved_diagnostic`; its sorted
  outcome-ID hash matches the dataset split
  `86aea20ad809aa4f891534504c257976257c1178b8c7096b59811634df4b37ed`.
- Dataset split labels are not the rolling folds: folds 1-4 validation windows
  are in dataset `training` dates (57,702 cases); folds 5-6 are in dataset
  `development` dates (25,047 cases). The diagnostic block is the full
  `reserved_diagnostic` split (6,090 cases). Its dataset manifest
  `restrictionReason` is “Earlier December results were inspected in Part I;
  pending a fresh future block” and `untouchedHoldout: false`.

## Evidence cutoffs (lead correction applied)

For each fold, the outcome pool supplied to `RecentEmpiricalBaseline` is
pre-filtered to outcome target dates strictly before a **fold-static** cutoff:

```text
staticEvidenceCutoffExclusive =
    min(module strict origin-date bound of the earliest validation origin,
        legacyTrainEndInclusive + 1 day)
```

The module's own per-case origin bound remains active. The earliest origin is
fold 1's `2025-12-25T12:00:00+00:00` (strict bound `2025-12-25`), not its
target-date validation start. For fold 5 the legacy trainEnd (`2026-09-30`) is
earlier than its earliest validation origin (`2026-10-13`), so the stricter
legacy trainEnd was used.

| Fold | Legacy trainEnd (inclusive) | Earliest validation origin | Earliest-origin strict bound (exclusive) | Static cutoff used (exclusive) | Static cutoff source |
|---:|---|---|---|---|---|
| 1 | 2025-12-31 | 2025-12-25T12:00:00+00:00 | 2025-12-25 | 2025-12-25 | earliestValidationOriginStrictBound |
| 2 | 2026-01-28 | 2026-01-22T12:00:00+00:00 | 2026-01-22 | 2026-01-22 | earliestValidationOriginStrictBound |
| 3 | 2026-02-25 | 2026-02-19T12:00:00+00:00 | 2026-02-19 | 2026-02-19 | earliestValidationOriginStrictBound |
| 4 | 2026-03-25 | 2026-03-19T12:00:00+00:00 | 2026-03-19 | 2026-03-19 | earliestValidationOriginStrictBound |
| 5 | 2026-09-30 | 2026-10-13T12:00:00+00:00 | 2026-10-13 | 2026-10-01 | legacyTrainEnd |
| 6 | 2026-10-28 | 2026-10-22T12:00:00+00:00 | 2026-10-22 | 2026-10-22 | earliestValidationOriginStrictBound |

**Separate diagnostic block cutoff:** target-date window
`2026-12-01..2026-12-15`; earliest diagnostic origin
`2026-11-24T12:00:00+00:00`; earliest-origin strict bound and static cutoff
`2026-11-24` (exclusive; allowed outcome dates through `2026-11-23`). There is
no rolling legacy trainEnd for this split. The module per-case origin bound
remains active.

Per-case `moduleStrictDateCutoff` (origin bound), `foldStaticEvidenceCutoffExclusive`,
and `latestSelectedHistoryDate` are stored in both NPZ files. Per-fold and
diagnostic ranges are in the manifest. The actual latest selected history date
is always strictly before the applicable static cutoff.

No validation-window outcome is used: for every fold the static cutoff is at or
before `validationStart`, the fold baseline pool's maximum outcome date is
strictly before `validationStart`, and for the diagnostic block the static
cutoff is `2026-11-24`, the baseline pool's maximum outcome date is
`2026-11-23`, and the diagnostic target-date window starts `2026-12-01`.

### Leak audit

The script asserts, and reports in the manifest, that the actual fold and
diagnostic pools contain **zero** outcomes at/after their static cutoff and
**zero** outcomes at/after the earliest validation/diagnostic origin date.
Actual selected history rows at or after either boundary are also **zero**, and
no selected history row equals the case's own target outcome.

For transparency, the manifest records a counterfactual audit using a
full-outcomes baseline with the same per-case origin bounds. These are the
authoritative outcome rows that `RecentEmpiricalBaseline` *would* have selected
if the full outcomes file had been supplied; they were excluded by the static
pre-filter. The full sorted outcome-ID lists are in
`manifest.folds[fold].leakAudit.wouldHaveLeakedUnderFullOutcomesPerCaseRule.outcomeIds`
and
`manifest.diagnostic.leakAudit.wouldHaveLeakedUnderFullOutcomesPerCaseRule.outcomeIds`.

| Block | Distinct would-leak authoritative rows | Case references | Cases with any would-leak row | Rows at/after earliest origin date | Rows through legacy trainEnd |
|---|---:|---:|---:|---:|---:|
| Fold 1 | 3,278 | 93,926 | 14,463 | 3,278 | 686 |
| Fold 2 | 2,527 | 92,615 | 11,335 | 2,527 | 638 |
| Fold 3 | 3,123 | 141,553 | 15,123 | 3,123 | 700 |
| Fold 4 | 2,260 | 65,297 | 9,247 | 2,260 | 671 |
| Fold 5 | 630 | 48,072 | 1,754 | 630 | 0 |
| Fold 6 | 3,691 | 120,187 | 16,872 | 3,691 | 762 |
| Diagnostic | 1,361 | 18,048 | 4,437 | 1,361 | n/a |

The legacy-trainEnd-only gap (rows that a baseline statically cut at the old
trainEnd would include but the origin-bound pre-filter excludes) was 1,401 /
1,334 / 1,462 / 1,435 / 0 / 1,735 total outcome rows and 686 / 638 / 700 / 671
/ 0 / 762 authoritative scoreable rows for folds 1-6 respectively. Manifest
hashes for the full would-leak ID lists are in each block's `leakAudit`.
Diagnostic leak-list SHA-256:
`e29a03e1fb46ef659b7dbc821d16dc3a07728e0700279447866f47dafd516394`.

## Counts and coverage

Baseline history counts are authoritative scoreable outcomes strictly before
the relevant static cutoff. The module's constructor only admits authoritative
verified-played scoring lines. Provisional rows are counted and excluded; DNP
rows are counted and never zero-filled.

### Folds 1-6

| Fold | Legacy training cases / outcomes | Validation cases / unique outcomes | Authoritative metric cases / unique outcomes | Provisional cases | DNP cases | Baseline history outcomes / players | Usable | Fallback |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 38,799 / 12,933 | 16,398 / 5,466 | 8,439 / 2,813 | 5,055 | 2,904 | 6,394 / 497 | 16,062 | 336 |
| 2 | 55,197 / 18,399 | 13,167 / 4,389 | 6,585 / 2,195 | 4,341 | 2,241 | 9,255 / 510 | 12,771 | 396 |
| 3 | 68,364 / 22,788 | 17,025 / 5,675 | 7,971 / 2,657 | 6,018 | 3,036 | 11,388 / 525 | 16,179 | 846 |
| 4 | 85,389 / 28,463 | 11,112 / 3,704 | 5,454 / 1,818 | 3,564 | 2,094 | 14,074 / 559 | 10,755 | 357 |
| 5 | 96,501 / 32,167 | 6,660 / 2,220 | 2,736 / 912 | 1,857 | 2,067 | 16,563 / 577 | 5,607 | 1,053 |
| 6 | 103,161 / 34,387 | 18,387 / 6,129 | 9,543 / 3,181 | 6,048 | 2,796 | 16,713 / 592 | 16,629 | 1,758 |
| **All** | — | **82,749 / 27,583** | **40,728 / 13,576** | **26,883** | **15,138** | — | **78,003** | **4,746** |

### Separate diagnostic block

| Block | Split caseCount / outcomeCount | Diagnostic cases / unique outcomes | Authoritative metric cases / unique outcomes | Provisional cases | DNP cases | Baseline history outcomes / players | Usable | Fallback |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Diagnostic (2026-12-01..2026-12-15) | 6,090 / 2,030 | 6,090 / 2,030 | 2,916 / 972 | 2,205 | 969 | 20,084 / 645 | 6,024 | 66 |

Coverage fallback occurs when the player has no authoritative history before
the block static cutoff; the module then samples the last 200 league-pool rows
strictly before the per-case origin. Fold fallback fractions were 2.05% /
3.01% / 4.97% / 3.21% / 15.81% / 9.56% (overall 5.73%); the diagnostic block's
fallback fraction was 1.08%. Sampled candidate counts are 1-20 for player
history and 200 for league fallback.

## Metrics

Definition: unweighted per-case means over the authoritative verified-played
scoring subset only. Provisional/unverified and DNP outcomes are excluded and
never coerced to zero. CRPS uses the module's empirical CRPS; coverage50/80
are empirical central-interval coverage at the 25th/75th and 10th/90th sample
quantiles; strict Brier uses `FPTS > threshold` (ties do not beat). Selected
case weights are all `1/3`, so these unweighted case-level means equal
case-weight-weighted means; each outcome contributes through its three origins.

### Folds 1-6, common thresholds `[10.6, 16.5, 19.95, 22.35]`

| Fold | Metric cases | CRPS | Coverage50 | Coverage80 | Brier 10.6 | Brier 16.5 | Brier 19.95 | Brier 22.35 | Mean Brier |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 8,439 | 3.410208 | 0.431568 | 0.693210 | 0.178141 | 0.139640 | 0.097313 | 0.071468 | 0.121640 |
| 2 | 6,585 | 3.479564 | 0.447380 | 0.718451 | 0.194803 | 0.137313 | 0.089036 | 0.065149 | 0.121576 |
| 3 | 7,971 | 3.506154 | 0.432944 | 0.710199 | 0.194521 | 0.137433 | 0.094400 | 0.067187 | 0.123385 |
| 4 | 5,454 | 3.907554 | 0.402457 | 0.672901 | 0.217508 | 0.166733 | 0.108688 | 0.078675 | 0.142901 |
| 5 | 2,736 | 3.702752 | 0.418494 | 0.717836 | 0.205049 | 0.142052 | 0.096094 | 0.072405 | 0.128900 |
| 6 | 9,543 | 3.828803 | 0.402284 | 0.685529 | 0.206559 | 0.148778 | 0.099568 | 0.068752 | 0.130914 |
| **All folds** | **40,728** | **3.624534** | **0.422756** | **0.697751** | **0.197779** | **0.144763** | **0.097374** | **0.070000** | **0.127479** |

### Separate diagnostic block

| Block | Metric cases | CRPS | Coverage50 | Coverage80 | Brier 10.6 | Brier 16.5 | Brier 19.95 | Brier 22.35 | Mean Brier |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Diagnostic (common thresholds) | 2,916 | 3.219768 | 0.472908 | 0.768519 | 0.171871 | 0.129704 | 0.085914 | 0.063436 | 0.112731 |

The diagnostic block additionally reports the dataset manifest's
`reserved_diagnostic` frozen thresholds `[10.55, 16.5, 19.95, 22.35]` in
`manifest.diagnostic.metricsReservedDiagnosticThresholds`: Brier at 10.55 is
`0.173710`, at 16.5 `0.129704`, at 19.95 `0.085914`, at 22.35 `0.063436`
(mean across those four thresholds `0.113191`); CRPS and coverage are
unchanged by the threshold set. These are diagnostic recent-score reference
numbers, not production-model metrics.

## Timings

Stage timings (seconds) from the manifest:

- inputs/manifest validation: `0.463`
- outcomes load: `1.087`
- validation-case selection (streaming all 127,638 cases): `10.860`
- outcome evidence/actual precomputation: `10.665`
- full-outcomes audit baseline initialization: `9.464`
- fold outputs save/verify: `6.494`
- diagnostic block processing: `9.596` (baseline init `5.908`,
  prediction+metrics `3.397`, leak audit `0.149`)
- diagnostic outputs save/verify: `0.613`
- per-fold total: fold 1 `14.654`, fold 2 `14.949`, fold 3 `31.371`,
  fold 4 `23.997`, fold 5 `30.808`, fold 6 `30.405`
- total run: `197.627`

Per-fold sub-timings (baseline init / prediction+metrics / leak audit) are in
`manifest.folds[fold].timingsSeconds`.

## Validation performed

The generation script ran the following checks and failed closed on any
failure:

1. Dataset version, feature version, feature contract, scoring version, case
   count, split counts, and feature-column hash match the pinned dataset
   manifest.
2. Fold selection uses the unchanged target-date windows; every fold's case
   count, unique outcome count, and sorted outcome-ID SHA-256 match the dataset
   manifest; all case IDs are unique; fold outcome sets are disjoint; every
   selected outcome exists.
3. The separate diagnostic selection is exactly the 6,090-case / 2,030-outcome
   reserved_diagnostic block for target dates `2026-12-01..2026-12-15`; its
   outcome-ID SHA-256 matches the dataset split hash; diagnostic cases do not
   overlap the fold validation outcome set.
4. Fold static cutoff equals
   `min(earliest validation origin strict bound, legacyTrainEnd + 1 day)`;
   diagnostic static cutoff equals the earliest diagnostic origin strict bound
   (`2026-11-24`); the module per-case origin bound is not before the static
   cutoff; each pool has zero outcome rows at/after its static cutoff or
   earliest origin date; baseline league/player pools contain no outcome
   at/after those boundaries.
5. Each case uses its stored seed and 320 draws; every draw array is finite
   `float32` of shape `(320,)`; provenance source/status/history counts match
   an independent recomputation of the module's last-20-player / last-200-league
   selection; selected history dates are strictly before the case origin
   cutoff; no selected history outcome equals the case target outcome.
6. Both saved NPZ files are re-opened and checked for shapes, dtypes,
   finiteness, unique case IDs, fold range (for folds), and aligned lengths;
   output and input file SHA-256 values are recorded in the manifest.

A separate read-only lightweight artifact check confirmed the saved fold and
diagnostic NPZ SHA-256 values, input file hashes, `(82749, 320)` and
`(6090, 320)` finite `float32` draw shapes, unique case IDs, per-fold and
per-diagnostic array counts/coverage counts, static cutoffs, and that every
per-case latest-selected-history date is strictly before both the applicable
static cutoff and the target date. The manifest records the full would-leak row
lists and hashes for audit.

## Limitations

- This is a recent-score diagnostic baseline, not the released production
  model, not a fitted forecast, and not an authoritative production comparator.
- Predictions are score distributions conditioned on the player appearing; the
  baseline does not model DNP/non-appearance probability. DNP/provisional rows
  are excluded from metrics and never zero-filled.
- Metrics use only authoritative verified-played scoring evidence. For folds
  1-6, 26,883 provisional/unverified cases and 15,138 verified-DNP cases are
  reported but excluded from metric means; the diagnostic block excludes 2,205
  provisional and 969 verified-DNP cases from its 2,916 metric cases.
- Fold-static cutoffs intentionally remove in-window rolling updates: cases
  late in a validation window cannot use authoritative outcomes that occurred
  earlier in that same window. This is stricter than pure per-case rolling
  history and was required by the lead correction.
- Fold 5's legacy `trainEnd` is earlier than its earliest validation origin;
  the static cutoff follows the earlier legacy trainEnd. The manifest records
  all three cutoffs and the cutoff source.
- The separate diagnostic block uses the reserved_diagnostic split, which the
  dataset manifest marks `diagnosticOnly` and `untouchedHoldout: false` (the
  earlier December results were inspected in Part I); it is a development
  diagnostic/recent-score reference, not a fresh untouched future holdout. It
  has no rolling legacy trainEnd and uses the earliest diagnostic origin strict
  bound.
- The four common strict-Brier thresholds `[10.6, 16.5, 19.95, 22.35]` were
  requested for this reference and are not each fold's own frozen thresholds;
  the diagnostic block additionally reports the reserved_diagnostic frozen
  thresholds `[10.55, 16.5, 19.95, 22.35]`.
- Outcome evidence is grading-only final evidence from `outcomes.jsonl.gz`;
  revision-known timestamps are not consulted beyond the module's existing
  outcome-date/origin-bound eligibility logic.
- The baseline does not use the feature matrix; it is a score-only reference
  over the same cases.
- Per-case `historyOutcomes` is 1-20 for player history or 200 for league
  fallback; fallback predictions draw from a league pool and are labelled
  `coverageStatus=fallback` / `coverageSource=league_pool_fallback_scores`.
