# Part II task 7 — coherent box-score composer (fixture/mock implementation)

- **Created (UTC):** 2026-12-20T13:06:48Z
- **Track:** `fantasy_projections/subagent_work/fantasy-projections-track-p2-t7-20261220-073300`
- **Evidence kind:** `fixture_mock` / deterministic mock heads only
- **Status:** experimental, inactive; default forecast unchanged
- **Real-head integration:** pending (see [Blockers and pending integration](#blockers-and-pending-integration))

## Outcome

Implemented the owned task 7 composer `fantasy_projections/ml_components.py` against
the frozen Part II task 1 shared contracts and added focused tests
`fantasy_projections/test_ml_components.py`. Additive experimental `ml` CLI commands
are wired in the track copy of `fantasy_projections/__main__.py` with lazy imports, so
the ordinary forecast/default import path does not load any ML module.

This track did **not** have the real task 4–6 head modules or a real-head handoff, and
the read-only shared handoff was not modified. Every fixture/mock output explicitly
identifies itself as `fixture_mock`, marks real-head composition/evaluation as pending
and makes no real-head performance, ablation-selection or activation claim. A compact
placeholder task 8 handoff artifact was generated for contract wiring and must be
replaced after real heads are integrated.

## Files added/changed (track copy only)

| Path | Change |
| --- | --- |
| `fantasy_projections/ml_components.py` | New experimental composer, validators, strict donor pool/discipline selection, dependence estimators/copula, fixture/mock heads, candidate adapter, fixture runner, task 8 export and CLI dispatch. |
| `fantasy_projections/test_ml_components.py` | New 31-test offline suite covering the task 7 audit cases and fixture/replay/CLI/export wiring. |
| `fantasy_projections/__main__.py` | Additive `ml components-fixture` and `ml components-compose-fixture` parsers; lazy dispatch imports `ml_components` only for those actions. Existing `ml` actions still dispatch through `ml_replay`. |
| `implementation/part-2-task-7-fixture-mock-20261220-130204/` | Compact fixture/mock evidence and placeholder task 8 handoff artifacts (contents and checksums below). |

No main sources, shared handoff files, frozen baselines, plan files, shared dataset
directory, other tracks or the track SQLite database were edited or refreshed.

## Contracts implemented

### Versions, arms and provenance

- `COMPOSER_VERSION = "part2-task7-components-1"`
- `CANDIDATE_ID = "boosted_components_composer"`, `CANDIDATE_VERSION = "part2-task7-mock-fixture-1"`
- `HEAD_ADAPTER_CONTRACT = "part2-task7-head-adapter-1"`
- `DEPENDENCE_CONTRACT = "part2-task7-dependence-1"`
- `PREDICTIONS_EXPORT_VERSION = "part2-task7-fixture-predictions-1"`
- Arms: `current_simulator`, `independent_heads`, `residual_dependence`
- Ablations: `minutes_only`, `shooting_only`, `non_shooting_only`, `combined`
  (`current_simulator` and `residual_dependence` accept `combined` only).
- Fallback policies: `exclude` and explicit all-empirical `empirical_donor`.
- Dependence modes: `oof_residual_rank`, `donor_rank`.
- Candidate outputs are rescoreable 16-field box draws (`model.COUNTS`), scored with
  `model.score` and `model.scoring_version`; no custom bonus or penalty logic.
- Outputs carry `experimental=True`, `defaultForecastChanged=False`,
  `provenance.activationStatus="inactive_experimental"`, `evidenceKind="fixture_mock"`,
  fit/fallback/dependence provenance and source versions.
- Paired `pairedOutputs` come from `thresholds.forecast_statistics` with the
  `threshold-stats-1` version, `modelVersion` set to the composer version, aligned
  FPTS/minutes quantiles and threshold probabilities, and the explicit inclusive
  attainment versus strict Lock-In distinction.

### Head adapters and fixed pregame context

- `build_feature_context(case)` creates one sanitized fixed pregame context (explicit
  allowlisted fields: case/player/game/origin/target/league/feature version,
  sanitized numeric-or-null features, missingness, strata, known status, coverage,
  source versions and case weight). Outcome/actual fields are excluded.
- Every head receives deep copies of the same context, metadata (context hash,
  composer version, arm/ablation) and the exact same shared exposure.
- Minutes/exposure head: `expose` (aliases `sample_exposure`, `predict_exposure`,
  `predict`, `draw`, `sample`) returning a validated `shared-exposure-1` fixture.
- Shooting/counts heads: `predict_fragment` (aliases `predict_shooting`/`predict_counts`,
  `draw`, `predict`) receiving `case`, shared `exposure`, seed, weights and context.
- Current simulator head: `predict` (aliases `simulate`, `draw_boxes`) returning
  complete coherent 16-field box draws plus optional aligned minutes/scenario IDs.
- Argument binding is signature-aware and passes deep copies; tests verify head-side
  mutation of its exposure/context copy cannot affect other heads or final output.

### Validation and coherence

- Shooting fragments require `fgm,fga,fg3m,fg3a,ftm,fta`; reject negative,
  fractional, boolean, length-mismatched, conflicting or impossible values; always
  recompute `pts = 2*fgm + fg3m + ftm` and reject mismatched supplied points.
- Counts fragments require `oreb,dreb,ast,stl,blk,tov`; reject unsupported fields and
  invalid values; optional `reb` must equal `oreb + dreb` and is never used to derive
  either rebound component.
- Current box fragments are validated through the shared `resolve_component_fields`
  identities. Every output also passes `validate_exposure_fixture` (including
  `exposure.seed == prediction seed`), component resolution and
  `ml_replay.validate_candidate_output` before being returned.
- Every draw is one coherent complete box line aligned with one shared exposure
  scenario; unique non-empty `scenarioIds` are preserved/validated.
- `model.score`/`model.events` reproduce source totals including negative scores,
  double-double/triple-double stacking, shooting/rebound/discipline terms, and primary
  plus alternate-weighted rescoring from the same raw box lines.
- The official status-zero override is outside the played-game simulator:
  `coverage.statusOverride` (or a `knownStatus.override=True`) raises
  `ComponentUnavailableError(code="STATUS_OVERRIDE_OUTSIDE_SIMULATOR")` before any
  empirical fallback can occur. Replay skips `predict` and applies its existing
  official zero override, verified with a predict-forbidding spy.

### Strictly-earlier donors, discipline flags and fallback

- Donors come only from played-verified outcomes with positive minutes and complete
  valid core stats, or from played fixture appearances. Missing/invalid discipline
  fields are kept absent and never zero-filled; incomplete donors remain eligible for
  core sampling but are flagged explicit.
- Donor availability is strict: `revisionKnownFrom < origin` when known, otherwise
  `donor.targetDate < origin` day, and always `donor.targetDate < case.targetDate`.
- Donor sampling is role/minutes weighted (exponential minutes distance, role weight
  1.0 matched / 0.2 mismatched / 0.5 unknown role).
- Discipline selection uses the matched primary donor when complete; otherwise skips
  its missing fields and samples a separate complete-discipline donor, recording
  `DISCIPLINE_FIELDS_MISSING_SKIPPED`, `DISCIPLINE_SUBSTITUTE_DONOR_USED` and
  `DISCIPLINE_PARTIALLY_VERIFIED`. Unverified-but-complete discipline records
  `DISCIPLINE_PARTIALLY_VERIFIED`. With no complete discipline donor anywhere it
  raises `NO_COMPLETE_DISCIPLINE_DONOR` rather than fabricating zeros.
- A missing or unavailable head raises `ComponentUnavailableError` under
  `fallback_mode="exclude"` (replay reports it as excluded). Under explicit
  `fallback_mode="empirical_donor"`, all draws are complete strictly-earlier donor
  lines, every `fallbackFlags` entry is true, `coverage.status="fallback"`,
  `coverage.reason="all_empirical_donor_fallback"` and
  `forecastBasis="empirical_donor_fallback"`; no complete donor raises
  `ALL_EMPIRICAL_FALLBACK_UNAVAILABLE`.
- Component ablations use explicitly separated exposures:
  `minutes_only` = minutes head exposure + intact donor box lines;
  `shooting_only` = explicit baseline exposure + shooting head + donor counts/discipline;
  `non_shooting_only` = explicit baseline exposure + counts head + donor shooting/discipline;
  `combined` = minutes head exposure + shooting head + counts head + donor discipline.
  Single-component ablations require an explicit `baseline_exposure_provider`.

### Dependence restoration

- `estimate_oof_residual_correlation` requires every supplied row to declare
  `outOfFold=True` (otherwise a hard leakage-guard error), excludes rows whose target
  date is on/after the cutoff, whose known/available time is on/after the origin, or
  whose origin is on/after the forecast origin, and uses rate residuals
  (`residualRates` or `(actual - predicted) / minutes`).
- `estimate_donor_rank_correlation` uses only strictly-earlier available core-complete
  donors, role-matched strata then all roles, widening minutes windows `(4, 8, 16, None)`
  until `min_rows` is met, and skips constant-variance strata so a wider eligible
  stratum can still be found. Insufficient coverage returns `available=false`.
- Rank vectors use deterministic seeded tie jitter. Correlation is shrunk toward
  identity, eigen-clipped to positive definite, renormalized to unit diagonal and
  checked PSD; invalid matrices are rejected or repaired explicitly.
- Gaussian-copula latent uniforms (lazy `scipy.special.ndtr` import) reorder only
  within equal-count sampled-minute strata: complete shooting blocks move intact by
  points rank, `(oreb, dreb)` rebound pairs move intact, and scalar
  `ast/stl/blk/tov` values are permuted. Post-checks verify block multisets, shooting
  points identity, minutes and discipline arrays are unchanged.
- If coverage is insufficient (or SciPy is unavailable), the arm reports
  `available=false`, `independentReferenceRetained=true`, keeps `coverage.status="usable"`
  and uses a basis string containing `independent_reference` and
  `dependence_unavailable` (no `fallback` substring), so replay classifies it as usable
  independent reference rather than fallback.

### Fixture heads, CLI and task 8 export

- Fixture/mock heads: `FixtureMinutesHead`, `FixtureBaselineMinutesHead`,
  `FixtureShootingHead`, `FixtureCountsHead`, `FixtureCurrentSimulatorHead`. All are
  deterministic from seed/case/stream labels, labelled `fixture_mock`, and use the
  shared exposure/component contracts.
- `ml components-fixture` runs both fixture leagues (or selected league keys via API)
  over arms/ablations, optionally writes the compact summary JSON (`--output`) and
  optional placeholder export (`--export-dir`, `--export-arm`, `--export-ablation`).
  Default: 32 draws, 10 bootstrap replicates, `donor_rank` dependence, `exclude`
  fallback.
- `ml components-compose-fixture` composes one fixture case; prints a compact summary
  (without raw draws) and optionally writes the full candidate JSON (`--output`) or
  echoes full draws (`--include-draws`).
- `export_predictions_artifacts` skips statusOverride cases (records them under
  `skippedStatusOverrideCases`), writes compressed `predictions.npz` (36 arrays:
  primary/alternate score, minutes and 16 box fields), `predictions_manifest.json`,
  a `candidate_fit/` artifact via `ml_replay.save_artifact`, `README.md` and
  `SHA256SUMS`. The manifest/artifact explicitly state `evidenceKind="fixture_mock"`,
  `realHeadsPresent=false`, `realHeadsPendingIntegration=true`,
  `selectionStatus="component selection pending real-head replay; fixture/mock placeholder only"`.

## Fixture/mock evidence obtained

Generated with the pinned interpreter
`/home/aether/Documents/fantasy/fantasy-projections/fantasy_projections/.venv/bin/python`
and thread limits (`OMP_NUM_THREADS=2`, `OPENBLAS_NUM_THREADS=2`, `MKL_NUM_THREADS=2`,
`NUMEXPR_NUM_THREADS=2`), from the track root:

```bash
PYTHONPATH=. <pinned-python> -m fantasy_projections ml components-fixture \
  --draw-count 32 --bootstrap-replicates 10 \
  --output implementation/part-2-task-7-fixture-mock-20261220-130204/fixture_components_summary.json \
  --export-dir implementation/part-2-task-7-fixture-mock-20261220-130204/task8_fixture_export

PYTHONPATH=. <pinned-python> -m fantasy_projections ml components-compose-fixture \
  --arm residual_dependence --dependence-mode donor_rank --draw-count 32 \
  --output implementation/part-2-task-7-fixture-mock-20261220-130204/single_case_residual_dependence_output.json
```

Observed fixture/mock results (code-contract/wiring evidence only — **not real-head
performance, selection or activation evidence**):

- Fixture package: `part2-task1-fixture-1`, SHA-256
  `f109622e050eb468fbe6b78f8bc30a08a3dcb0ad92fdfe78e7690ffb6ec5d0a0`;
  25 fixture appearances build 25 donors (20 strictly eligible for case 0).
- Both `fixture_primary` (`fixture-league-primary`, scoring version
  `37f110a6426b573b`) and `fixture_alternate` (`fixture-league-alternate`, scoring
  version `4effbd2a355f2e82`) produced all 6 arm/ablation runs over 15 cases and 5
  outcomes each (180 total case predictions).
- Every arm/run had `usablePredictionCases=15`, `fallbackPredictionCases=0`,
  `excludedPredictionCases=0`, `statusOverrideCases=1`, `usableScoredCases=12`,
  `outcomeExcludedNonPlayed=3`, `excludedReasons={}`, `fallbackReasons={}`, and
  non-null pooled/usable metrics and baseline comparison (common scored cases 5).
  Fixture/mock CRPS/error values exist only as diagnostic artifacts and are not a
  real-head validation result.
- Single-case residual check (primary case 0, 32 draws):
  `forecastBasis=boosted_components_residual_dependence_combined`,
  `coverage.status=usable`, `dependence.available=true`,
  `dependence.applied=true`, mode `donor_rank`, 20 eligible donors (20 complete
  discipline), no fallback draws, paired outputs available (32 draws, version
  `threshold-stats-1`, model version `part2-task7-components-1`), 32 unique
  scenario IDs and 32 coherent box lines. Box-draw SHA-256
  `362a53c887e41f4311be0044302e349e650b99511a585c14e5ca7a9140471cc3`
  (also stored in the single-case output/summary).

### Durable artifacts

Directory `implementation/part-2-task-7-fixture-mock-20261220-130204/`
(outer `SHA256SUMS` verified OK; nested export `SHA256SUMS` verified OK):

- `fixture_components_summary.json` — 246 KB compact CLI fixture run summary
  (all arms/ablations, both leagues, `task8Export` metadata).
- `single_case_residual_dependence_summary.json` and
  `single_case_residual_dependence_output.json` — single-case residual-dependence
  summary and full 32-draw output.
- `task8_fixture_export/`:
  - `predictions.npz` — SHA-256
    `383f27544a51ac2d2987684308e4ac5f82f54c137ce1b8c074dc88cec3316ba7`
  - `predictions_manifest.json` — contract `part2-task7-fixture-predictions-1`,
    14 simulated cases per league (15 evaluation cases minus 1 statusOverride
    case each), 36 NPZ arrays, file hashes and pending-real-head labels.
  - `candidate_fit/payload.json` and `candidate_fit/artifact_manifest.json` — loadable
    `part2-task1-artifact-1` placeholder artifact for `boosted_components_composer`
    (`fixture_mock`, `realHeadsPresent=false`,
    `task8Usage.status="fixture_mock_placeholder_only"`,
    `noRealHeadPerformanceClaim=true`).
  - `README.md` and `SHA256SUMS`.
- `SHA256SUMS` — outer checksums for all eight artifact files.

Full manifest/case metadata and per-array hashes are in
`task8_fixture_export/predictions_manifest.json`; do not use this placeholder for
ensemble weight fitting before replacing it with real-head development predictions.

## Verification commands and results

All commands run from the track copy with `PYTHONPATH=.` and thread limits:

| Check | Command | Result |
| --- | --- | --- |
| New focused suite | `python -m unittest fantasy_projections.test_ml_components -v` | **31 tests, OK** (1.86 s; covers validation/identities, negative scores, DD/TD/bonuses, OT 0/multiple, shared exposure/context isolation, status override, donors/missing discipline, empirical fallback, dependence PSD/leakage/insufficient coverage/copy block integrity, ablations, current simulator, fit isolation, seeded reproducibility, replay wiring, CLI, export, lazy default path). |
| Full suite (all 10 test modules) | `python -m unittest fantasy_projections.test_projections fantasy_projections.test_form fantasy_projections.test_replay_origin fantasy_projections.test_thresholds fantasy_projections.test_advanced_stats fantasy_projections.test_lead_calibration fantasy_projections.test_form_replay fantasy_projections.test_ml_features fantasy_projections.test_ml_replay fantasy_projections.test_ml_components` | **Ran 355 tests, OK** (16.83 s). Existing baseline modules were 324 tests; new task 7 tests add 31. |
| Byte-compile changed files | `python -m py_compile fantasy_projections/ml_components.py fantasy_projections/__main__.py fantasy_projections/test_ml_components.py` | **OK** |
| Strict JSON | `json.dumps(..., allow_nan=False)` on fixture summary, single-case summary/output, and candidate outputs; CLI summary stdout/file parsed equal content | **OK** (no NaN/Inf; full draws omitted from compact fixture/compose summaries by default). |
| Export/manifest verification | `sha256sum -c` in export dir and artifact dir; `ml_replay.load_artifact(candidate_fit)`; NPZ load with `allow_pickle=False` and array shape/hash checks | **OK** (all checksum entries OK; 36 array keys; 14 cases/league; 3 manifest file hashes and 5 export `SHA256SUMS` entries verified; artifact manifest verified). |
| Track DB integrity | `sha256sum data/player-projections.sqlite3` after tests/artifact generation | `773fa1f4f08cc8210842f5dff3a146994655d67ce6ea27f05dbd2e26f06bcfde` (unchanged; no refresh/migration/write). |
| Shared handoff integrity | `cd ../fantasy-projections-p2-shared-20261220-073300 && sha256sum -c SHA256SUMS` | All **45 entries OK** (no shared files modified). |
| Temporary files | `rm -rf /tmp/opencode/p2-t7-*` | Cleaned; no raw/sample temporary files retained. |

## Blockers and pending integration

- Real Part II tasks 4–6 head implementations were not present in this track or in
  the frozen shared handoff; parallel track output is not owned/merged here and was
  not modified or copied. No real `ml_minutes.py`, `ml_shooting.py` or `ml_counts.py`
  wiring could be integrated or evaluated in this track.
- Consequently the following remain **open/pending** and are explicitly reported as
  such in every output/artifact:
  1. Replacing deterministic fixture/mock heads with real task 4–6 modules through
     the documented head adapter contract and real fit/training artifacts/cutoffs;
  2. Real chronological development/OOF replay of the composed candidate and
     component ablations, including separately graded `independent_heads` and
     `residual_dependence` arms and real-head calibration/dependence residuals;
  3. Real selected development-arm prediction/export plus candidate/fit manifests for
     task 8, and all task 8/confirmation/holdout gate decisions.
- No activation, predictive improvement, selection or holdout claim is made here.
- No plan edits, no marking the task complete and no production/default behavior
  changes were made. Default forecasts, Doubtful/Out official zero override, strict
  Lock-In `>`, Sleeper bonuses, refresh-on-request, pruning-off default and raw PBP
  temporary-only behavior were not touched; the existing full suite passes.

## Task 8 handoff notes

- Use `task8_fixture_export/` only to verify interface/manifest/checksum wiring; it is
  a `fixture_mock` placeholder with `realHeadsPresent=false` and
  `selectionStatus` explicitly pending real-head replay.
- After tasks 4–6 are integrated, re-run the same CLI with the real heads wired into
  `ComponentsCandidate` (or owner-approved integration code), evaluate both arms and
  ablations over the chronological matched folds, choose the development arm only
  under the task 7/8 gates, and replace/export real predictions under the task 8
  contract. The placeholder `predictions.npz` must not be used to fit or validate
  ensemble weights.
- The composer's `fit` method forwards shared case weights/feature columns/scoring
  weights/cutoff to each head that implements `fit` using deep-copied inputs; real
  integration should supply real training cases/outcomes and a concrete training
  cutoff. OOF residual dependence requires explicitly `outOfFold=True` rows strictly
  earlier than the forecast origin/cutoff; donor-rank dependence remains available as
  a strictly-earlier fallback estimator without using future outcomes.
