# C12 — Separate calibration/count-arm selection from untouched release-check outcomes

**Assignment:** C12 (second post-merge corrective goal)
**Date (UTC):** 2026-12-24T06:40:38Z
**Track:** `fantasy_projections/subagent_work/fantasy-projections-track-goal-corrective-c12-20261223-180348`
**Baseline (read-only):** `fantasy_projections/subagent_work/fantasy-projections-baseline-goal-corrective-c-20261223-180348`
**Shared contract/fixture root:** `fantasy_projections/subagent_work/fantasy-projections-goal-corrective-c-shared-20261223-180348`
**Focused patch:** `implementation/goal-corrective-c12-patch-20261224T064038Z.diff` (SHA-256 `b069593f8879191a3542f581be04c255538b160baa9ba853348259a19099330f`, 3,041 lines)
**Status:** Implementation and synthetic controlled-fixture tests complete. Main/plan/shared existing files and baseline DB were not edited; no model candidate is activated. Real untouched predictive evidence remains unavailable and is recorded separately below.

## Scope

Corrected the released online calibration path in `calibration.choose_count_stats`, `calibration.fit_release` and `calibration.fit`:

1. **Predeclared chronological partition.** `predeclare_selection` defines one chronological `training < development < releaseCheck` partition with stable case/game/outcome identities, fit cutoffs, unchanged sample minima (150/65/65), scoring/model identity, seed rules, metric grid and existing tolerances. Caller predeclarations are validated for chronology, scoring/model identity, unchanged minima/policy/tolerances and exact case-ID membership; weakened predeclarations fail closed.
2. **Selection-only earlier data.** Individual count channels (CRPS >0.2% improvement; rare `stl`/`blk` also non-worsening hit-rate Brier), combined count arm vs default, matchup/historicalWeight, CDF calibration and thresholds are all chosen on training+development only. CDF assessment uses the fixed earlier split: map fitted on training only and assessed on development, with no development-label leakage in predictions. Diagnostic label cohorts (provisional/pending/excluded/unavailable and non-allowed legacy diagnostics) are excluded from selection/gate and preserved separately.
3. **Frozen candidate/reference and single prespecified gate.** Candidate and default reference configurations/maps/predictions are frozen in `fitManifest` with `manifestSha256` before release-check outcome values are read. One prespecified component gate (`countChannels`, `combinedCountArm`, `matchupWeight`, `cdfCalibration`, `matchedReleaseCheckSample`, `frozenPredictionIntegrity`) is evaluated once on later matched release-check cases using existing tolerances. A failed gate returns the existing default prior configuration (`countStats=[]`, `boxScoreCountStats=[]`, `matchupEnabled=false`, `historicalWeight=0`, `calibrated=false`, `cdf=null`); no alternate subset/threshold/calibration search is performed on the block.
4. **Separate conditional deployment refit.** After the policy/gate is fixed, a calibrated released configuration may refit its CDF through the later cutoff as `deploymentRefit`, explicitly recording `usesReleaseCheckOutcomes`, `performanceClaim="none_requires_future_outcomes"` and `releaseCheckMetricsDescribeDeploymentRefit=false`.
5. **Honest evidence labels.** Derived/historical calls report `historicalRetrospective=true`, `untouchedReleaseCheck=false`, `evidenceClass="historical_retrospective_diagnostic"` and `accuracyClaimStatus="no_independent_accuracy_claim_retrospective_diagnostic"`. Only caller-supplied predeclarations marked frozen before outcomes can be labelled predeclared; synthetic fixtures remain `synthetic_fixture_contract_only` with `independentPerformanceEstimate=false`.

Preserved unchanged: strict Lock-In `FPTS > scoreToBeat`, official Doubtful/Out zero, Sleeper bonuses, refresh-on-request, pruning off by default, raw play-by-play temporary only, no auto-fit, inactive experimental candidates, default model/scoring/constraints, no activation.

## Baseline and changed-file hashes

- `BASELINE.json` SHA-256: `879c156bfafc122edc8ee0c9784ab0034d8c2c4bebced3009f99bb2388193522`
- Baseline `calibration.py` SHA-256: `6a8fd9f3b4636e7414e40b8afa020de5f20ddda9673ddb80ecbaaca12b664b83`
- Baseline/consistent backup DB SHA-256: `0b3f8b7a8205bc03312904da81fcfafc675606450a8d447ca5ff39330f621987`
- Main DB raw SHA-256 (unchanged): `a5f342656247c9b13bef61624edf07a6d06453a551af69b5c4ab7b5f8128418e`
- Track `calibration.py` SHA-256: `7101296afd69f20eedd578ca3f2254198a11bf51cdee5dd0e8c3c30bcc3b5e92`
- Track `test_calibration_selection_gate.py` SHA-256: `7dca0e0c4385e7a28c377866ed8d9f5332a10c971721dfbb108419d1707a5d6a`
- Track fixtures:
  - `fixtures/c12/conflicting-count-arm-cases.json`: `739d24ac8475304f3fa24e1b6391eff9463f183b137253c79ae5d4dcb997948a`
  - `fixtures/c12/cdf-calibration-selection-cases.json`: `46142ce7cfe4ac087adf080c9ac1c351d95cf4682e9b2f8829a5bee0c17282e5`
  - `fixtures/c12/README.md`: `bfc2664ef20752f404bd0f0dbdb0391e4369a140250d9be4520254ec84e3f392`

## Reproduction before/after

The audit probe used 30 dates starting `2026-10-01`, 12 cases per date, with `ast` trial metrics `[[1.0, 0.2], [0.8, 0.1]]` on all dates; only final-block trial metrics were changed to `[[1.0, 0.2], [1.2, 0.3]]`. Command (pinned venv, threads=2):

```sh
PYTHONPATH=. OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 PYTHONDONTWRITEBYTECODE=1 \
  fantasy_projections/.venv/bin/python /tmp/opencode/c12_audit_repro.py \
  fantasy_projections/subagent_work/<baseline-or-track>
```

**Baseline (before):**

```text
bounds: ('2026-10-18', '2026-10-24')
base selected: ['ast']
final-block-mutated selected: []
```

**Track (after):**

```text
bounds: ('2026-10-18', '2026-10-24')
base selected: ['ast']
final-block-mutated selected: ['ast']
```

The same final-block-only mutation invariance is tested for `fit_release` and `fit` on the controlled fixtures: candidate subset, matchup/weight, CDF choice/map, threshold grid, predeclaration, `fitManifest.manifestSha256` and frozen prediction digests remain identical; only release-check metrics/gate decision change.

## Changed files, functions, schema and API

No database schema/migration change, no API/OpenAPI route change, no main/plan edit, no existing shared file edit, and no activation control change.

- `fantasy_projections/calibration.py`
  - New constants: `SELECTION_GATE_VERSION="c12-selection-gate-1"`,
    `SELECTION_PRECLARATION_VERSION="c12-selection-predeclaration-1"`,
    `FIT_MANIFEST_VERSION="c12-fit-manifest-1"`, `GATE_VERSION="c12-release-gate-1"`,
    `SELECTION_POLICY`, `METRIC_GRID`, `GATE_TOLERANCES`, `SAMPLE_MINIMA`.
  - New helpers: `_json_safe`, `_array_digest`, `_case_label_status`,
    `_case_allowed`, `_case_identity`, `_sorted_cases`, `_date_range`,
    `_case_cohorts`, `predeclare_selection`, `_validate_predeclaration`,
    `_partition_cases`, `_source_digest`, `_selection_digest`,
    `_default_reference_config`, `_config_manifest`,
    `_distribution_for_config`, `_quality_from_distributions`,
    `_select_fit_configuration`, `_release_digest_payload`,
    `_build_frozen_release_records`, `_build_fit_manifest`,
    `_evaluate_release_gate`, `_deployment_refit`,
    `_predeclaration_diagnostics`.
  - Changed `choose_count_stats`: development-block only selection, explicit
    reasons/sample counts, no release-check read; return shape remains
    `(selected_stats, metrics_by_stat)`.
  - Changed `fit_release`: separated selection → manifest freeze → single gate
    → default fallback → separate deployment refit; additive kwargs
    `predeclaration`, `allow_diagnostic`, `diagnostics`, `focus`, `max_cases`,
    `model_cache`, `synthetic_fixture`, `real_evidence`; existing positional
    and `role_events`/`pace_by_game`/`production` callers remain valid.
  - Changed `fit`: separated selection/freeze/gate/default fallback/deployment
    refit; additive kwargs `allow_diagnostic`, `predeclaration`, `diagnostics`,
    `synthetic_fixture`, `real_evidence`, `scoring`.
  - Preserved existing result keys (`modelVersion`, `through`, `method`,
    `calibrated`, `matchupEnabled`, `historicalWeight`, `scoreThresholds`,
    `scoreThresholdSource`, `cdf`, `proposed`, `trainCases`, `validationCases`,
    `holdoutCases`, `holdoutFrom`, `validation`, `holdout`, `countStats`,
    `boxScoreCountStats`, `countTrials`, `combinedCountHoldout`,
    `replayProvenance`) while adding `combinedCountSelection`,
    `combinedCountReleaseCheck`, `selectionGate`, `fitManifest`,
    `releaseCheck`, `deploymentRefit`, `legacyDiagnostics` and additive
    provenance labels/fields.
  - Existing `date_boundaries`, `quality`, `fit_map`, `pit`, `weighted_draws`,
    `distribution`, `training_map`, `score_thresholds` unchanged.
- `fantasy_projections/test_calibration_selection_gate.py` (new): 17 focused tests covering audit probe, development-only selection, rare `stl`/`blk`, individual arms vs combined arm, conflicting combined arm, manifest/frozen-prediction invariance, failed gate default retention, CDF fixed earlier split + deployment refit, matchup/historical weight, insufficient samples/minima weakening, diagnostic cohorts, scoring identity multiplicity, deterministic origin order, report evidence labels, and an unmocked real `replay_cases` + `fit_release` fixture integration.
- `fantasy_projections/fixtures/c12/` (new): two controlled synthetic fixtures + README (31 dates, 310 cases, 170/70/70 splits meeting existing 150/65/65 minima; explicitly non-real).
- Shared handoff (new unique paths only): `contract/c12-selection-gate-contract.json` (`35698e0291cef7e6e7c966942559313b2451f0f6ba40086654ba481a77f70bac`), `contract/c12-selection-gate-contract.md` (`3b7a7d58387cddeeef6dac5f00c46e3db3012d005ab6ccf7875faac9692f1258`), `fixtures/c12/*` (`SHA256SUMS` `868961d7b874c2cc94155886bb517fab1eccb907ae063ce0e31592939e2eaf96`), `manifest/c12-selection-gate-manifest-20261224T064038Z.json` (`ef4b68e8487358a88d24aafea8e786f3ec40de868ad67593dde53aefe75d9ca4`, sidecar `04b3999abf8109f12a98cfb22e2fcabf4b3acd742bc71f9de238d9fda17ca0cc`).

Result/report schema summary:

- `selectionGate`: `predeclaration` (incl. `predeclarationSha256`, splits, IDs, cutoffs, minima, seeds, grid, tolerances, policy), frozen `fitManifest` (`candidateConfig`, `referenceConfig`, `scoreThresholds`, selection metrics, `selectionFrozenPredictions`, `releaseCheckFrozenPredictions`, `manifestSha256`), `selection`, `diagnosticCohorts`, `selectionUsesReleaseCheckOutcomes=false`, `candidateSelectionCompletedBeforeReleaseCheck=true`.
- `releaseCheck`: role (`later_matched_release_check`), selection role, `gatePassed/gateStatus/failedReasons/rules`, matched sample count/IDs/date range, baseline/reference and candidate raw/calibrated metrics, count-channel metrics, frozen/released configs, `retainedDefault`, `frozenPredictionsPreserved`, `frozenPredictionDigestsSha256`, evidence/accuracy/untouched/retrospective/synthetic fields, scoring/model identity, metric grid/tolerances/cutoffs, manifest/predeclaration hashes.
- `deploymentRefit`: separate post-gate refit provenance, `performed`, `conditionalOnFixedSelectionPolicy=true`, `fitCutoff`, cases/date range, `usesReleaseCheckOutcomes`, frozen/deployment CDF hashes, `performanceClaim="none_requires_future_outcomes"`, `releaseCheckMetricsDescribeDeploymentRefit=false`.

## Verification commands and results

All commands use pinned `/home/aether/Documents/fantasy/fantasy-projections/fantasy_projections/.venv/bin/python`, `OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 PYTHONDONTWRITEBYTECODE=1`.

1. **py_compile**: `python -m py_compile fantasy_projections/calibration.py fantasy_projections/test_calibration_selection_gate.py` → success.
2. **Focused tests** (in track):
   `python -m unittest fantasy_projections.test_calibration_selection_gate -v`
   → `Ran 17 tests in 3.770s`, `OK`.
3. **Targeted regression** (in track):
   `python -m unittest fantasy_projections.test_calibration_selection_gate fantasy_projections.test_projections fantasy_projections.test_replay_origin fantasy_projections.test_form_replay fantasy_projections.test_final_coverage fantasy_projections.test_injury_report_history fantasy_projections.test_import_integrity fantasy_projections.test_thresholds fantasy_projections.test_revision_store fantasy_projections.test_ml_counts`
   → `Ran 331 tests in 38.728s`, `OK (skipped=4)`.
4. **Full suite** (pinned venv; run in `/tmp/opencode/c12-fullsuite`, a writable copy of the track with identical `calibration.py` SHA-256 `7101296a...` and test SHA-256 `7dca0e0c...`, because the track's baseline `implementation/` copy is read-only mode 555):
   ```sh
   mods=$(ls fantasy_projections/test_*.py | sed 's#/#.#g; s#\.py$##' | tr '\n' ' ')
   PYTHONPATH=. OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 PYTHONDONTWRITEBYTECODE=1 \
     /home/aether/Documents/fantasy/fantasy-projections/fantasy_projections/.venv/bin/python \
     -m unittest $mods
   ```
   → `Ran 1176 tests in 398.766s`, `OK (skipped=7)`.
5. **Audit reproduction** (before/after): exact commands/output above; baseline flips `['ast'] -> []`, corrected track keeps `['ast']`.
6. **DB preservation / real-data probe** (read-only copy `/tmp/opencode/c12-real-db.sqlite3`, deleted after probe):
   - Baseline DB SHA-256 before/after: `0b3f8b7a8205bc03312904da81fcfafc675606450a8d447ca5ff39330f621987` (unchanged).
   - Main DB raw SHA-256 after: `a5f342656247c9b13bef61624edf07a6d06453a551af69b5c4ab7b5f8128418e` (unchanged).
   - Copy probe counts: `appearances=42546` (date range `2025-10-21..2026-12-15`), `snapshots=10`, `inputs=11` (4 legacy `validation:*` records for `quarter-conditional-2/3/4/5`; 0 `artifact:*calibration*` records), `team_games=3224`, `role_events=0`, `schedule_revisions=0`, `matchup_week_boundaries=0`, `final_game_coverage=0`, `scorecard_inputs=0`, `scorecard_records=0`, `lock_in_decisions=0`.
   - Historical 2025-10-21..2026-12-15 outcomes are already observed/opened; no frozen predeclared future untouched release-check outcomes exist, so a default run correctly reports historical retrospective diagnostic status and no independent accuracy claim.
7. **Cleanup:** temporary probes/copies `/tmp/opencode/c12-*`, writable suite copy, patch test copy, `__pycache__` removed; baseline/main/plan/shared-existing files untouched; no activation.

## Limitations, blockers and missing real evidence

- **No real untouched release-check evidence.** The saved DB history ends at `2026-12-15` and is already opened historical data; no predeclared frozen future block with outcomes exists. All real-path/historical reports are labelled `historical_retrospective_diagnostic` (`untouchedReleaseCheck=false`, `accuracyClaimStatus=no_independent_accuracy_claim_retrospective_diagnostic`). No real candidate performance claim and no activation are made.
- **Fixtures are synthetic contract-only** (31 dates/310 cases/controlled predictions; `notRealEvidence=true`) and never count toward real coverage, OOF folds, release gates or promotion.
- **C10a/C10b/C11/C18 dependencies** are consumed via shared handoff contracts, not merged into this baseline slice. This track reproduces C10a-compatible label-status filtering (authoritative allowed; provisional/pending/excluded/unavailable/legacy diagnostic excluded and reported separately; unlabelled compatibility retained as in C10a), and keeps source/cutoff/cache/donor provenance hooks additive for integration. Full C10a `replay_cases_report`/`fitMetadata`, C10b pregame opportunities, C11 consumed-state cache identity and C18 validated donor filtering require reconciliation at merge (documented in `contract/c12-selection-gate-contract.*`).
- **Historical retrospective status vs future deployment:** release-check metrics describe the frozen selection-time model. Any subsequently refitted deployment CDF requires future outcomes for performance claims; this is enforced in `deploymentRefit` provenance.

## Integration and consumer handoff

- **C14:** gate released/default pointer decisions on `releaseCheck.gatePassed/gateStatus`, `releaseCheck.evidenceClass`, `releaseCheck.retainedDefault`, `fitManifest.manifestSha256` and `deploymentRefit`; never promote synthetic or retrospective-diagnostic results; inactive lead artifacts remain inactive.
- **C05:** use `releaseCheck.role/selectionRole/untouchedReleaseCheck/historicalRetrospective/accuracyClaimStatus/realEvidence`, `untouchedClaimSource`, `fitManifestSha256` and `predeclarationSha256` to label historical vs predeclared evidence; never relabel already-opened blocks or legacy diagnostics untouched.
- **Gate consumers:** read `releaseCheck.rules`, `matchedCaseCount/Ids`, `dateRange`, `candidateMetrics/referenceMetrics/candidateRawMetrics`, `countChannelMetrics`, tolerances and `retainedDefault`; on failure keep default prior and do not search alternate subsets/thresholds/calibration on the same block.
- **C10a/C10b:** merge authoritative label cohort resolution/opportunities with C12 orchestration; selection calls should use the selection cutoff and release-check labels only after manifest freeze; preserve `diagnosticCohorts` counts/IDs.
- **C11:** bind prefix cache/reuse identity to `manifestSha256`, `predeclarationSha256`, scoring/model/case identity and consumed fit state; never reuse a cached selection across changed split/config.
- **C18:** use validated profile/donor path and optional profile digest provenance; do not alter gate tolerances/defaults.
- **C07:** shared `fixtures/c12`, `contract/c12-*` and `manifest/c12-*` are synthetic-only and checksum-pinned in the shared manifest/sidecar. No existing shared files were edited; no main/plan edits.
