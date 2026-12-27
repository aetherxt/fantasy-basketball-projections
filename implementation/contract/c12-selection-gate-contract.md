# C12 chronological selection / release-check contract

Machine-readable contract: `contract/c12-selection-gate-contract.json`
(`c12-selection-gate-1`, predeclaration `c12-selection-predeclaration-1`,
fit manifest `c12-fit-manifest-1`, release gate `c12-release-gate-1`).
Synthetic controlled fixtures: `fixtures/c12/` (**not real evidence**; never
eligible for real coverage, OOF folds, gates or promotion).

## Producer behavior (`fantasy_projections/calibration.py`)

- **`predeclare_selection(cases, *, through, scoring=None, ...)`** creates one
  chronological partition: `training` (`day < developmentStart`),
  `development` (`developmentStart <= day < releaseCheckStart`) and strictly
  later `releaseCheck` (`day >= releaseCheckStart`). It records stable
  game/outcome IDs (`caseId`, `gameId`, `playerId`, `targetDate`,
  `predictionOrigin`, `outcomeId`, label status, scoring/model versions),
  fit cutoffs, unchanged sample minima (150/65/65), deterministic seed rules,
  metric grid, existing tolerances and selection policy, plus
  `predeclarationSha256`. A caller-supplied predeclaration is validated for
  version, chronology, scoring/model identity, unchanged minima/tolerances/
  metric grid and exact case-ID membership; weakened predeclarations fail
  closed.
- **`choose_count_stats(cases, *, allow_diagnostic=False, predeclaration=None)`**
  selects individual count channels on the development block only: trial CRPS
  must improve by >0.2% vs baseline, and rare `stl`/`blk` also require
  non-worsening hit-rate Brier. Release-check cases are never consulted;
  metrics/reasons are development-role labelled.
- **`fit_release(histories, team_history, scoring, through, ...)`** selects
  count channels, combined count arm vs default, matchup/historicalWeight, CDF
  calibration and thresholds on training+development only. CDF assessment uses
  the fixed earlier split: map fitted on training only, assessed on
  development (no development-label leakage in predictions). Candidate and
  default reference configurations/maps/predictions are frozen in
  `fitManifest` with `manifestSha256` before any release-check outcome value is
  read. The prespecified component gate is then evaluated once on later
  matched release-check cases. A failed gate returns the existing default
  prior configuration (`countStats=[]`, `boxScoreCountStats=[]`,
  `matchupEnabled=false`, `historicalWeight=0`, `calibrated=false`, `cdf=null`;
  `releaseCheck.retainedDefault=true`). Any CDF refit through the later cutoff
  happens afterwards as `deploymentRefit` with
  `performanceClaim="none_requires_future_outcomes"`.
- **`fit(cases, through, ...)`** applies the same separated selection / freeze
  / single-gate / default-fallback / separate-deployment-refit behavior to
  the single configuration path (matchup/weight and CDF calibration).

## Gate rules (existing tolerances preserved)

| Rule | Applicable | Check |
| --- | --- | --- |
| `countChannels` | `boxScoreCountStats` non-empty | Release-check individual stat trial CRPS <= baseline; rare `stl`/`blk` Brier <= baseline; >=65 cases |
| `combinedCountArm` | `countStats` non-empty | Frozen candidate CRPS <= reference and thresholdBrier <= reference |
| `matchupWeight` | matchup enabled or weight != 0 | Raw candidate CRPS <= reference*1.01 and thresholdBrier <= reference*1.05 |
| `cdfCalibration` | calibrated true | Calibrated CRPS <= raw*1.02 and IQR coverage closer to .5 than raw |
| `matchedReleaseCheckSample` | always | Matched release-check cases >=65 |
| `frozenPredictionIntegrity` | digest check | Recomputed frozen distribution digests equal manifest digests |

## Report roles and false-claim guard

- `selectionGate`: predeclaration, frozen `fitManifest` (`candidateConfig`,
  `referenceConfig`, `scoreThresholds`, selection metrics, frozen prediction
  digests, `manifestSha256`), selection role and separately reported
  diagnostic label cohorts (provisional/pending/excluded/unavailable and
  excluded legacy diagnostics never enter selection/gate).
- `releaseCheck`: `role=later_matched_release_check`,
  `selectionRole=training_plus_development_selection`, gate pass/fail/status/
  failed reasons/rules, matched case IDs/count/date range, baseline and
  candidate metrics (raw/calibrated), released config/metrics,
  `retainedDefault`, `frozenPredictionsPreserved`, scoring/model identity,
  metric grid, tolerances, cutoffs and manifest/predeclaration hashes.
- **Historical/already-opened blocks are never relabelled untouched.** Derived
  predeclarations (`source="derived_within_call"`) and any call without an
  explicit frozen-before-outcomes predeclaration report
  `historicalRetrospective=true`, `untouchedReleaseCheck=false`,
  `evidenceClass="historical_retrospective_diagnostic"` and
  `accuracyClaimStatus="no_independent_accuracy_claim_retrospective_diagnostic"`.
  Caller-supplied frozen predeclarations are labelled with
  `untouchedClaimSource="caller_declared_frozen_before_outcomes"`; synthetic
  fixtures always report `syntheticFixture=true`,
  `evidenceClass="synthetic_fixture_contract_only"`,
  `accuracyClaimStatus="not_real_evidence_synthetic_fixture_only"` and
  `independentPerformanceEstimate=false`. No synthetic result may activate a
  model.
- `deploymentRefit`: separate conditional refit through `through` after the
  selection policy/gate is fixed; `usesReleaseCheckOutcomes=true` only when a
  calibrated candidate passes and is refitted; `releaseCheckMetricsDescribeDeploymentRefit=false`;
  performance remains unclaimed until future outcomes.

## Fixtures (synthetic contract-only)

`fixtures/c12/conflicting-count-arm-cases.json` and
`fixtures/c12/cdf-calibration-selection-cases.json` each contain 31 distinct
dates, 310 cases and meet existing 150/65/65 minima. The conflict mutation
changes only release-check actual outcomes/count errors; selected subset,
matchup/weight, CDF choice, threshold grid, predeclaration, fit manifest hash
and frozen prediction digests are unchanged while only release metrics/gate
decision flip. See `fixtures/c12/README.md` and `SHA256SUMS`.

## Consumer handoff

- **C14:** gate any released/deployment pointer on `releaseCheck.gatePassed`,
  `evidenceClass`, `retainedDefault`, `deploymentRefit` and `fitManifest`
  identity; synthetic/historical diagnostics are not independent real
  performance and inactive lead candidates remain inactive.
- **C05:** use role/evidence/accuracy fields and hashes to label historical
  vs predeclared evidence; never relabel already-opened/legacy blocks.
- **Gate consumers:** read `releaseCheck.rules`, matched sample counts/IDs,
  metrics and tolerances; no alternate subset/threshold/calibration search on
  the same release block; a failed gate keeps the default prior.
- **C10a/C10b/C11/C18:** integrate authoritative label cohort filtering and
  source/provider provenance additively; keep selection/release cutoffs and
  cache identity bound to `manifestSha256`/`predeclarationSha256`; no
  tolerance/default/gate weakening.

Preserved unchanged: strict Lock-In `FPTS > scoreToBeat`, official
Doubtful/Out zero, Sleeper bonuses, refresh on request, pruning off by
default, raw play-by-play temporary only, no auto-fit, experimental/inactive
candidates, defaults and scoring/constraints.
