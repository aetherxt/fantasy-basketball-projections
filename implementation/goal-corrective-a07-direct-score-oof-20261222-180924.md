# Corrective goal A07 — Direct score OOF fitting/export

- **Assignment:** **A07 — Direct score OOF fitting/export** in
  [`plan/corrective-audit/direct-model-oof.md`](../../../../../plan/corrective-audit/direct-model-oof.md)
  (own corrected fold-specific direct estimator, earlier-only tuning/PIT fit,
  compact score-only OOF and development package; report coverage and
  provenance).
- **Track (only writable area):**
  `fantasy_projections/subagent_work/fantasy-projections-track-goal-corrective-a07-20261221-022627`
- **Frozen integration source (READ-ONLY, checkpoint 3):**
  `fantasy_projections/subagent_work/fantasy-projections-track-merge-goal-corrective-20261221-022627`
  - Source tree hash: `1162d4f84a34a7f002d748fbe95eab47df82f779afda7e621c203090c12f8be8`
  - Integration manifest: `implementation/integration-source-manifest-20261222T132741Z.json`
    raw SHA-256 `c38fded880a34820906b9a3c1630a084a5ade4e8cb433bd927fd28e8f41902f4`
  - Frozen contracts consumed: `FEATURE_VERSION=pit-ml-features-2`,
    `FEATURE_CONTRACT_VERSION=origin-only-feature-contract-1`,
    `DATASET_VERSION=part2-task1-feature-dataset-2`,
    `SPLIT_MANIFEST_VERSION=part2-task1-split-manifest-2`,
    `ARTIFACT_CONTRACT_VERSION=part2-task1-artifact-2`,
    `FIT_MANIFEST_VERSION=pit-fit-manifest-1`,
    `CUTOFF_CONTRACT_VERSION=pit-cutoff-1`, 283 columns
    (`featureColumnsSha256=f4c64fb0c4049f254058c0ae9035266ad4698026638968f4c6d232be87c7246d`),
    primary scoringVersion `37f110a6426b573b`, strict threshold `FPTS > threshold`,
    strict Lock-In `FPTS > scoreToBeat`, inactive experimental defaults.
- **Frozen baseline DB (read-only; unchanged):**
  `fantasy_projections/subagent_work/fantasy-projections-baseline-goal-corrective-20261221-022627/data/player-projections.sqlite3`
  SHA-256 `28b9d07a1a2c5fe6a1c858c5ba2374b116fd650cbea5a48286b108bc3926a1c7`
  (`77,225,984` bytes; re-verified unchanged before/after all work).
- **Status:** A07 implementation, fixture/tests and bounded synthetic
  end-to-end verification complete. **No real candidate fitting/export was
  performed**: checkpoint-3 authorization forbids fitting final candidates on
  unfrozen/non-authoritative data, and the frozen evidence lacks an
  authoritative historical corrected dataset and a genuine released comparator
  package. All candidates remain experimental/inactive; default forecast,
  scoring, thresholds, constraints, refresh and retention behavior unchanged.
- **Durable report:** this file.
- **Focused integration-source-relative patch:**
  `implementation/goal-corrective-a07-patch-20261222-180924.diff`
  (`6,040` lines, `300,839` bytes, SHA-256
  `49fed12746bb5072fe3659ef7eb784fb17d5754b20d82092b4f66338a3d3ebfa`;
  only A07 source/tests/fixtures; excludes implementation reports/artifacts,
  data and caches).

## 1. Changed source, tests and fixtures (patch contents)

| File (track-relative) | Lines | Raw SHA-256 | Change |
| --- | ---: | --- | --- |
| `fantasy_projections/ml_direct_oof.py` (new) | 4,340 | `2c1e43efe600028c56711578dc8424f5f0bec998cdd73e5dcf1028b180e85a5a` | Corrected fold-specific direct-score OOF fit/export, loader/reconstruction, comparator/reference grading, A10a component adapter and CLI. |
| `fantasy_projections/test_ml_direct_oof.py` (new) | 1,508 | `260d7dbf3630078346039f3b8153736591084b4ca90d0d24ca9fa95cc091080f` | 11 synthetic contract/integration tests (see §4). |
| `fantasy_projections/__main__.py` | 1,369 | `a2061432d126ca287b9ea54dfa9afd5c5db5de34a80a1f73169af264726b5f0f` | Additive `ml direct-oof-export` and `ml direct-oof-grade` subparsers and lazy dispatch (previously 1,329 lines; only A07 hunks against integration source). |
| `fantasy_projections/fixtures/a07_direct_oof/direct_oof_synthetic_fixture.json` (new) | 99 | `f9f10be2cd4a6cf2ff4565120a8fb2610b2c8514b5804f74d59c321e0925a161` | Synthetic-only scenario/contract fixture (`a07-direct-oof-synthetic-fixture-1`). |
| `fantasy_projections/fixtures/a07_direct_oof/README.md` (new) | 14 | `1a921976888f519ac0b2d37032273d3675065a501de34ca7c7559629cba157d3` | Fixture scope/checksum note. |
| `fantasy_projections/fixtures/a07_direct_oof/SHA256SUMS` (new) | 2 | `1af5823b1c1d909723d8f3575921e51486f6a53efad76e3ab8fcc9cd500c6d5b` | Checksums of the fixture README/JSON. |

No edits were made to `ml_direct.py`, `ml_features.py`, `ml_replay.py`,
`replay_origin.py`, `scoring_line.py`, `ml_prediction_contract.py`,
`ml_ensemble*.py`, `model.py`, services, migrations, schema, OpenAPI, defaults
or prior shared fixtures. The patch was dry-run/applied to a fresh integration
copy with `patch -p1` and matched the track files byte-for-byte.

## 2. Implementation summary

### 2.1 Corrected fold-specific fitting and earlier-only tuning/calibration

`ml_direct_oof.fit_and_export_corrected_oof` consumes the A01b corrected split
manifest (`splitManifestVersion=part2-task1-split-manifest-2`, feature contract
and 283-column hash, scoring version) plus the prepared corrected dataset
(cases/outcomes/features) and optional read-only revision store/DB for as-of
training-label snapshots.

- **Blocks:** earlier rolling folds `fold_1`–`fold_4` (canonical rolling fold
  windows, split `fold_validation`) and corrected development/diagnostic blocks
  `fold_5`, `fold_6` and `diagnostic_extension` (split `development`; dates
  outside the rolling windows e.g. Dec 1–15 get no pseudo fold label). Each
  block uses the corrected manifest's static fit cutoff / fit manifest
  boundaries; cutoffs are validated against actual case origins, canonical fold
  trainEnd/validationStart constraints and no target outcome overlap.
- **Training membership:** training labels come from the as-of training-label
  snapshot at the block cutoff (revision store or recorded-`revisionKnownFrom`
  fallback) and cases whose origins precede the cutoff boundary and whose input
  provenance is eligible. Earlier-fold snapshots must match the corrected
  manifest's training outcome IDs and case-ID hash. Development/diagnostic
  models are conservatively restricted to training-split labels (`<= 2026-09-30`)
  known at the block cutoff, so no development-split evaluation outcome ever
  enters a development/diagnostic fit, tuning or calibration map (A10a
  split-level disjointness). Exact training case/outcome IDs are recorded in
  each fit manifest and membership sidecar.
- **Corrected fit manifests:** each exported block gets a fresh
  `pit-fit-manifest-1` built with A01a primitives (`replay.make_fit_manifest`,
  validated via `replay.validate_fit_manifest`) recording cutoff/boundary,
  training outcome IDs/date range, aggregated snapshot + training-case input
  provenance and max input availability, model/preprocessing versions,
  retrospective fit type, execution timestamp, `artifactCutoffs` roles
  (`component`, `threshold_grid`, ..., plus `calibration_transform` when
  calibrated) and calibration cutoff. The manifest is validated at the block's
  earliest origin against all block evaluation outcome IDs; training/validation
  overlap, cutoff leakage and non-authoritative real fits fail closed.
- **Earlier-only hyperparameters:** a cached 2×2 tuning grid
  `max_leaf_nodes ∈ {15,31}` × `min_samples_leaf ∈ {40,80}` at the shared HGB
  settings (`max_iter=200`, `learning_rate=0.05`, `l2=1.0`, fixed seed
  `20261220`, `early_stopping=False`) is fitted on each earlier fold. For each
  exported block only earlier-fold validation rows with target dates strictly
  before the block's earliest origin day may be used. Fold 1 has no earlier
  rows and therefore uses the predeclared default configuration
  (`15` leaves / `40` min leaf) with no tuning; folds 2–4 use folds `1..k-1`;
  development/diagnostic blocks use folds `1–4`. Exact source fold IDs,
  source case/outcome IDs and hashes, through-date, rankings and selected
  config are recorded per block and per case via `tuningSelectionIndex`.
- **Earlier-only PIT calibration:** fold 1 is exported uncalibrated
  (`mode=none`). Folds 2–4 fit their PIT inverse map only on raw OOF records
  from strictly earlier folds whose target dates are strictly before the
  exported block's earliest origin. Development/diagnostic blocks use only
  folds 1–4 (disjoint from development outcomes). The map is
  `Q_cal(u)=Q_raw(H^{-1}(u))` with the shared 1001-knot weighted empirical PIT
  grid and `evaluationOutcomesUsed=false`; calibration cutoff/boundary and
  exact source case/outcome IDs and hashes are recorded. A map learned on
  folds 1–4 is never applied to folds 1–4; fold 1 raw and calibrated draws are
  identical, and calibrated draws differ on later folds where a map applies.
- **Model state hashes:** each block records `modelStateSha256` over the
  fitted flat-tree arrays, config, feature contract, quantile grid and scoring
  version (dev blocks that share identical training rows/config reuse the same
  fitted state while retaining distinct block fit manifests/cutoffs).

### 2.2 Compact score-only export, artifact contract and membership

The export directory is a portable A01a/A16b artifact written via
`ml_replay.save_artifact` (`part2-task1-artifact-2`) plus deterministic
sidecars:

- `artifact_manifest.json`, `payload.json`, `arrays.npz` (current contract v2
  with raw-file hashes and canonical `manifestSha256`), `membership.json.gz`,
  `outcomes.jsonl.gz`, and `direct-oof-run-manifest.json`
  (`a07-direct-oof-run-manifest-1`, relative paths, `checksumSemantics`
  distinguishing raw-file vs canonical-JSON SHA-256, file/canonical hashes and
  location-independent `identitySha256`).
- **Arrays:** canonical `caseIds`, `outcomeIds`, `playerIds`, `gameIds`,
  `origins`, `targetDates`, `foldNumbers`, `splitNames`, stratum buckets
  (`roleBuckets`, `historyBuckets`, `leadBuckets`), `caseWeights`, canonical
  `seeds` (`mf.case_seed(origin,targetDate,gameId,playerId,scoringVersion,
  featureVersion)`), `playedVerified`, `actualScoreCents` (sentinel
  `-2147483648` for unplayed/unavailable), deterministic 320-draw
  `rawDrawsCents`/`calibratedDrawsCents` in compact score cents (`int16` when
  all values fit, else `int32`; excluded rows use sentinel draws forcing
  `int32`), sorted `rawQuantiles`/`calibratedQuantiles` (float64 over the shared
  23-point grid), `rawQuantileCrossingCount`, raw/calibrated status and
  reason codes, and per-case membership indices (`fitBlockIndex`,
  `tuningSelectionIndex`, `calibrationMapIndex`, `calibrationModeCode`).
- **Payload:** schema/export/package versions, candidate identity, evidence
  kind and explicit synthetic/non-real flags, scoring version/weights,
  feature/contract hashes, quantile grid, draw probability grid, score
  encoding (cents scale/decode, half-up rounding, sentinels, no fabricated
  zeros, no raw boxes/minutes), interpolation (monotone rearrangement, flat
  `.01/.99` tails, negative scores kept, strict `>` ties, calibration inverse
  map and fold-separation rule), per-block fit manifests, model configs,
  tuning selections, calibration maps with full knots/outcome IDs, thresholds,
  per-fold raw/calibrated/status/reason/exclusion counts (raw window vs
  canonical cohort vs missing/excluded), fit/model hashes, sidecar hashes,
  sealed prospective block status (`confirmation`/`untouched_holdout` never
  fit/tuned/calibrated/graded), limitations and blockers.
- **Membership:** `membership.json.gz` records exact per-block training case
  IDs/outcome IDs (plus eligible fitted outcome IDs and snapshot hashes), exact
  tuning source case/outcome IDs and hashes/config, exact calibration source
  case/outcome IDs, outcome IDs and knots hash, and the per-case index mapping.
  `outcomes.jsonl.gz` carries the cohort's canonical outcome records so A10 can
  validate/mix without any old track.
- **Loader/reconstruction:** `load_corrected_oof_export` verifies artifact
  hashes, schema/version/candidate/feature/scoring contracts, sidecar hashes,
  run-manifest relative files/canonical hashes/identity, canonical identity and
  seeds, duplicate case rejection, status/draw/quantile encoding consistency,
  monotone quantiles, excluded-sentinel/NaN rules, official-zero rules,
  fit-manifest cutoff/origin/target/outcome-overlap rules per row, calibration
  cutoff and fold separation/membership, and prospective/target leakage.
  `reconstruct_score_draws`/`reconstruct_draws_cents`/`reconstruct_quantiles`
  return exact reconstructions (`cents / 100.0`, no precision loss).

### 2.3 Comparator/reference grading and A10a handoff

- `grade_corrected_oof_export` / `ml direct-oof-grade`:
  - Computes per-case and weighted pooled/subgroup CRPS, strict-beat Brier and
    per-threshold Brier, 50%/80% coverage and widths, median MAE, P10/P90
    errors, lower/median/upper pinball and full 23-quantile pinball loss,
    per-block and role/history/lead subgroup summaries, coverage/status/reason
    accounting, and paired block-bootstrap differences (default 2,000
    replicates, seed `20261220`) for both raw and calibrated arms.
  - Uses the A03b released comparator export API: `load_comparator_export` /
    `validate_comparator_export`, requires an identical sorted case set and
    matching scoring version, and evaluates `comparator_gate_status(require_
    production_reference=True)` (historical reference allowed only with
    explicit flag). Fixture stubs/uncalibrated or mismatched exports fail
    closed; without a passing genuine comparator, no comparator metrics are
    reported and the result is explicitly blocked. A clearly labelled
    `allow_diagnostic_comparator` mode exists only for synthetic contract tests.
  - Grades the `RecentEmpiricalBaseline` separately as
    `recentEmpiricalReference` with `diagnosticOnly=true` /
    `releasedComparator=false`, never as the released baseline.
- `build_a10_component_bundle` converts an export directory into an A10a
  `part2-task8-ensemble-input-2` score-only component bundle (`componentId=
  task2_direct_score`, raw or calibrated draws) with per-case fit manifests/
  artifact cutoffs, canonical fold/split identity and local outcome records.
  A synthetic baseline package built from this bundle passed
  `ml_ensemble_evidence.validate_ensemble_package` (folds 1–4 coverage,
  usable/fallback accounting, score-only representation) and was rejected with
  `score_only_in_rescoreable_ensemble` when placed in a rescoreable-box
  ensemble. A10b can compute mixture losses from the exported distributions
  and this bundle without any legacy track path.

### 2.4 CLI additions

Through the integrated `fantasy_projections.__main__` (`python -m
fantasy_projections ml ...`, lazy imports only on the action):

```text
direct-oof-export --input <prepared corrected dataset dir>
  [--corrected-manifest <A01b manifest json>] [--revision-db <read-only sqlite copy>]
  --output <artifact dir> [--scoring primary|alternate|minute|minute_weighted]
  [--draw-count 320] [--evidence-kind real|synthetic_fixture]
  [--require-authoritative] [--max-iter <bounded test override>]
  [--execution-timestamp <ISO/date>] [--output-json <summary path>]

direct-oof-grade --export <artifact dir>
  [--comparator-export <A03b export json>] [--input <prepared dataset dir>]
  [--allow-diagnostic-comparator] [--allow-historical-reference]
  [--skip-recent-reference] [--bootstrap-replicates 2000]
  [--bootstrap-seed 20261220] [--output <grade json>]
```

Defaults are fail-closed: `direct-oof-export` defaults to
`--evidence-kind real` (which rejects synthetic/non-authoritative manifests
and requires authoritative fold manifests), and `direct-oof-grade` requires a
genuine comparator export passing the gate for comparator metrics. All
candidates remain inactive and default/API/forecast behavior is unchanged;
importing ordinary production modules does not import `ml_direct_oof` or
`sklearn` (tested in subprocess).

## 3. Synthetic fixture and exported fixture artifact

The committed fixture package is
`fantasy_projections/fixtures/a07_direct_oof/` (`SHA256SUMS` verified
`README.md` + `direct_oof_synthetic_fixture.json`, both synthetic-only). Tests
build the synthetic corrected dataset/cases/outcomes at run time from the
fixture JSON (no binary fixture bytes committed).

A compact synthetic-only handoff artifact was generated in the track (excluded
from the patch; never real evidence, never for activation/gates):

- Directory: `implementation/artifacts/a07_direct_oof_synthetic_fixture_export/`
  - `payload.json` — SHA-256 `9789a4fde4f60b5da7b9b378eee320d0a223ea0903569719c47cfa415a36a3e8`
  - `arrays.npz` — SHA-256 `18a50387abb0841ffb27f49a404c3e051128cf02286972c3e9ebf8fd55d88f6b`
  - `artifact_manifest.json` — SHA-256 `04d1617e27638bac93a7d22e5b2b07b1bc95e038ecbb845ab1a9b8f24f944277`
  - `membership.json.gz` — SHA-256 `22d75d0f13b3436911f23b09f730771044ad84186493e6069cc67ada3c424466`
  - `outcomes.jsonl.gz` — SHA-256 `2785af3cf15c690bae40e4f179b9f3008325ff4ce25bb83d49d061e702997c1a`
  - `direct-oof-run-manifest.json` — SHA-256 `e572a4ea0dceebaf87fe499627351505bb5a61f2cf9cb95f5066bb0d59f9f580`
    (identity `a5743175b629a7aed2dd5ed1308278c3f6d003c290f6414a81835b5505936498`)
- Compact summary: `implementation/artifacts/a07_direct_oof_synthetic_fixture_export_summary.json`
  — SHA-256 `37ca9d6d895296f1d4546162f478fa8e34844275fc796fc338b45ee6863d12de`
- Blocked/comparator-less grade output (with synthetic recent-score diagnostic):
  `implementation/artifacts/a07_direct_oof_synthetic_fixture_grade.json`
  — SHA-256 `95ef6d53f59c4af9a4e7b228671a31d3fb0951878449a5fa2eb756e18a726254`

Fixture export facts (synthetic only): 13 canonical cohort cases / 13 played
verified / 13 distinct outcomes; blocks `fold_1: 2`, `fold_2: 2`, `fold_3: 2`,
`fold_4: 2`, `fold_5: 1`, `fold_6: 3`, `diagnostic_extension: 1`; 320
deterministic draws (`int32` because two excluded rows carry sentinel draws);
raw and calibrated status counts `usable: 11`, `excluded: 2` (reasons
`coverage_unusable_for_played_modeling`, `no_valid_features`); fold-1
calibration mode `none` with identical raw/calibrated arrays; fold-2/3/4
calibration sources `[1]`, `[1,2]`, `[1,2,3]`; fold-5/6/diagnostic sources
`[1,2,3,4]`; tuning sources `[]`, `[1]`, `[1,2]`, `[1,2,3]`, `[1,2,3,4]` per
block as declared in the fixture; fold-5 raw window 2 cases (1 official Out
non-cohort excluded from canonical cohort), fold-6 raw window 3, diagnostic
extension raw window 1; A01b fold-6 raw manifest includes a development
outcome that A07 correctly excludes from the fold-6 training manifest; grade
status `candidate_diagnostics_only_comparator_blocked` with blocker
`released_comparator_package_blocked` and separately labelled recent-score
diagnostic (`13` scored synthetic cases, raw candidate `11` scored cases).
The committed synthetic fixture artifact was produced with:

```bash
cd <track>
OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2 NUMEXPR_NUM_THREADS=2 \
PY=/home/aether/Documents/fantasy/fantasy-projections/fantasy_projections/.venv/bin/python
"$PY" -m fantasy_projections ml direct-oof-export \
  --input /tmp/opencode/a07-artifact/dataset \
  --output implementation/artifacts/a07_direct_oof_synthetic_fixture_export \
  --scoring primary --draw-count 320 --evidence-kind synthetic_fixture \
  --max-iter 1 --execution-timestamp 2026-12-22T00:00:00+00:00 \
  --output-json implementation/artifacts/a07_direct_oof_synthetic_fixture_export_summary.json
"$PY" -m fantasy_projections ml direct-oof-grade \
  --export implementation/artifacts/a07_direct_oof_synthetic_fixture_export \
  --input /tmp/opencode/a07-artifact/dataset --bootstrap-replicates 200 \
  --output implementation/artifacts/a07_direct_oof_synthetic_fixture_grade.json
```

(The temporary synthetic dataset under `/tmp/opencode/a07-artifact` was built
from the committed fixture JSON via `test_ml_direct_oof.build_synthetic_fixture`
and `ml_features.write_feature_dataset`; it was removed during final cleanup.)

## 4. Tests and exact verification results

All Python commands used the pinned venv
`/home/aether/Documents/fantasy/fantasy-projections/fantasy_projections/.venv/bin/python`,
thread caps `OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2
NUMEXPR_NUM_THREADS=2`, `PYTHONDONTWRITEBYTECODE=1`, and
`PYTHONPYCACHEPREFIX=/tmp/opencode/a07-pycache` (cleaned). A07 targeted module:

```bash
cd <track>
"$PY" -m unittest fantasy_projections.test_ml_direct_oof -v
# Ran 11 tests in 32.280s — OK
```

Coverage in `test_ml_direct_oof.py`:

1. fold-specific fit manifests/cutoffs/membership, origin and target/duplicate
   leakage rejection, phase seal/cohort counts, corrected manifest late-cutoff
   rejection, duplicate outcome-origin rejection, membership sidecar checks;
2. empty earlier fold is an explicit `empty_earlier_fold` blocker with no
   substitution and no artifact written;
3. earlier-only tuning/calibration separation (`fold_1` predeclared default;
   folds 2–4 only earlier folds; development only folds 1–4; fold-1
   uncalibrated; calibration cutoff before every origin; tampered same-fold
   calibration map and overlapping calibration source rejected; calibrated
   draws actually differ);
4. compact representation/exact reconstruction/determinism: exact score-cents
   decode, independent recomputation from sorted quantiles + calibration
   block for every row, canonical seeds, crossing/status invariants,
   independent HGB refit per block sample compared to exported draws,
   API-vs-CLI identity/array/sidecar equality, relocation portability, artifact
   tamper rejection;
5. invalid-feature/coverage-unusable excluded status/sentinel/NaN/reason
   codes and official status-zero encoding (status 4, explicit zero draws and
   zero quantiles, no fabricated zero draws for excluded rows);
6. scoring variants: negative/fractional actual retention, strict threshold
   tie at 22 (`22.00` loses, Brier 0.0625), negative ROUND_HALF_UP quantize,
   alternate-weight full export with distinct scoringVersion, scoring
   mismatch rejection, minute-aware scoring check and score-only rescoring
   rejection;
7. real-evidence fail-closed blocker on synthetic/unfrozen manifests and
   comparator-less grading blocker;
8. synthetic fixture-stub comparator diagnostic grading (gate fails, explicit
   blocker; labelled diagnostic metrics + paired bootstrap; identical case-set
   requirement; mismatched case set rejected) and separately labelled
   recent-score reference;
9. A10a component bundle validation (folds 1–4, 13 cases, 11 usable strict,
   exact outcome records, calibrated variant, rejection in rescoreable-box
   ensemble);
10. CLI help/lazy imports/`direct-oof-grade` blocked output/real-mode CLI
    fail-closed;
11. fixture package checksums/synthetic scope.

Targeted existing integrated suites plus A07:

```bash
"$PY" -m unittest fantasy_projections.test_ml_direct \
  fantasy_projections.test_ml_replay_runner fantasy_projections.test_ml_direct_oof -q
# Ran 41 tests in 108.080s — OK
```

Compile and fixture checks:

```bash
"$PY" -m py_compile fantasy_projections/ml_direct_oof.py \
  fantasy_projections/test_ml_direct_oof.py fantasy_projections/__main__.py
# PY_COMPILE_OK
(cd fantasy_projections/fixtures/a07_direct_oof && sha256sum -c SHA256SUMS)
# README.md: OK; direct_oof_synthetic_fixture.json: OK
```

Focused patch apply check:

```bash
# fresh integration copy of fantasy_projections/
(cd /tmp/opencode/a07-patch-check && patch -p1 --dry-run < <patch> && patch -p1 < <patch>)
# checking 6 files; applied cleanly; resulting fantasy_projections matched track byte-for-byte
```

Full merged suite (final code, all `fantasy_projections/test_*.py` modules in
track, pinned env + baseline DB env for the optional restored-baseline test):

```bash
cd <track>
OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2 NUMEXPR_NUM_THREADS=2 \
PYTHONDONTWRITEBYTECODE=1 PYTHONPYCACHEPREFIX=/tmp/opencode/a07-pycache \
FANTASY_PROJECTIONS_BASELINE_DB=<baseline>/data/player-projections.sqlite3 \
"$PY" -m unittest $(ls fantasy_projections/test_*.py | sed 's#/#.#g; s#\.py$##')
# Ran 989 tests in 680.622s — OK (skipped=2); FULL_SUITE_RC=0
```

Log: `implementation/a07-full-regression-test.log` (track-only, excluded from
patch; SHA-256 `8a48ae77be105f8138a2b14ef1138682ebbf9f57cd3cc86869776a402e1a4d9c`;
the two skips are the same optional stale-legacy `pit-ml-features-1` real-head
integration tests recorded at checkpoint 3). Baseline DB SHA-256 re-verified
`28b9d07a1a2c5fe6a1c858c5ba2374b116fd650cbea5a48286b108bc3926a1c7` before/after;
track `data` symlink untouched; no main/integration/shared/plan edits.

## 5. Real-data coverage and explicit blockers (checkpoint 3)

No real candidate direct-score OOF export was generated. This is required by
the checkpoint-3 freeze authorization
(`implementation/goal-corrective-checkpoint3-20261222T132741Z/freeze-manifest.json`):

- `mayFitFinalCandidatesOnUnfrozenOrNonAuthoritativeData=false`;
- `mayClaimAuthoritativePointInTimeOrReleaseGatePass=false`;
- available evidence lacks authoritative historical origin-roster/schedule
  revisions (`schedule_revisions=0`, `team_game_revisions=0`); all 127,638
  A12b real diagnostic cases are retrospective `fallback` coverage
  (122,897 schedule unavailable + 4,741 unknown identity) and are **not PIT
  authoritative**; full A12b real dataset files are absent from integration;
- 13,456/35,084 verified-played appearances are provisional-summary-only under
  active scoring weights due unverified required discipline (21,628
  authoritative scorable), and historical revision timestamps are absent for
  all 42,546 prepared outcomes;
- the real released comparator package is blocked (no authoritative real
  case/split manifest, no verified production reference, no matching saved
  pre-tip distributions); fixture packages and diagnostic probes are not
  production evidence;
- current-contract fitted direct head artifacts are absent; legacy
  `pit-ml-features-1` artifacts are rejected; no activation/gate pass is
  claimed.

A bounded attempt to build a tiny real corrected feature slice from a
read-only temp DB copy (`ml build-corrected-features --start 2026-10-20 --end
2026-10-21 --origins 1`) did not complete within a 240s bounded timeout and was
removed with its temp DB copy; no real dataset or export artifact was produced.
The exact blocker remains the absence of an authoritative frozen corrected
dataset/comparator, not a code workaround.

### Expected real run commands once authorized evidence exists

The coordinator/reviewer must freeze an A01b corrected dataset built only from
authoritative recorded historical inputs (or supplied separately as-of
revision snapshots) and mark the frozen manifest with explicit real evidence
authorization (e.g. `evidenceKind="real"` / `"frozen_real"`, or
`frozenAuthorized=true`), with every earlier-fold fit manifest
`authoritative=true` (or pass a read-only restored revision DB for as-of label
snapshots). Then from the integrated source:

```bash
cd <integrated tree>
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2 NUMEXPR_NUM_THREADS=2
PY=/home/aether/Documents/fantasy/fantasy-projections/fantasy_projections/.venv/bin/python
# Requires: frozen corrected dataset dir + A01b corrected manifest (embedded or
# --corrected-manifest), authoritative inputs/labels, optional read-only DB copy.
"$PY" -m fantasy_projections ml direct-oof-export \
  --input <FROZEN_CORRECTED_DATASET_DIR> \
  --revision-db <READ_ONLY_RESTORED_DB_COPY> \
  --output <A07_OOF_EXPORT_DIR> \
  --scoring primary --draw-count 320 --evidence-kind real --require-authoritative
# Requires: genuine A03b/A03a released comparator export on the identical
# canonical case set and scoring version that passes comparator_gate_status
# (require_production_reference=True; no fixture stub).
"$PY" -m fantasy_projections ml direct-oof-grade \
  --export <A07_OOF_EXPORT_DIR> \
  --comparator-export <A03B_RELEASED_COMPARATOR_EXPORT_JSON> \
  --input <FROZEN_CORRECTED_DATASET_DIR> \
  --bootstrap-replicates 2000 --bootstrap-seed 20261220 \
  --output <A07_GRADE_JSON>
```

The runner will refuse (`non_authoritative_or_unfrozen_dataset`,
`non_authoritative_fit_evidence`, `fit_cutoff_leakage`, `target_leakage`,
`empty_earlier_fold`, etc.) unless all of those prerequisites hold. It never
fits/tunes/calibrates/grades prospective confirmation or untouched holdout
blocks (they remain sealed, `prospectiveOutcomesEvaluated=0`), and it reports
a missing genuine comparator explicitly rather than substituting the
recent-score reference or fixture stub.

**Cross-assignment integration note (A06a):** the integrated
`ml_replay_runner.py` still hardcodes `ARTIFACT_CONTRACT_VERSION =
"part2-task1-artifact-1"` (its task-2 dev-draws validator rejects the current
`part2-task1-artifact-2` contract with
`artifactContractVersion must be part2-task1-artifact-1, got
part2-task1-artifact-2`). A07 uses the current frozen A01a/A16b artifact
contract v2 and A06a's portable run-manifest/checksum conventions; the A06a
task-2 validator constant needs reconciliation by the coordinator (A06a-owned
file; not modified by A07's focused patch). Moving the A07 export under a
different root and reloading preserves identity/arrays, and the artifact is
readable/reproducible without any old track path.

## 6. Limitations

- All generated artifacts/tests are synthetic contract data only
  (`syntheticOnly=true`, `notRealEvidence=true`); predictive metrics on the
  fixture are not real performance claims and are excluded from any gate.
- Direct candidate outputs are score-only; they never emit box lines or
  minutes and cannot enter a rescoreable-box ensemble. Genuine fallback
  distributions for direct are not fabricated: failures become structured
  excluded/unavailable rows with no draws; official Out/Doubtful is explicit
  `official_status_zero`; unplayed outcomes are never zero-filled.
- The canonical corrected cohort follows A01b eligible membership entries
  (verified played authoritative outcomes); non-cohort rows (e.g. official Out
  or unverified/leaky rows) and DNP are reported in per-block raw/canonical/
  missing counts rather than exported as played predictions. Official-zero
  encoding is still covered by direct candidate/collector tests.
- Real comparator grading requires a genuine A03b export on the identical case
  set passing the production gate; fixture-stub diagnostic grading is labeled
  non-production and never a release comparator. Recent-score reference is a
  separate diagnostic requiring outcome history (dataset input or sidecar).
- Bounded fixture tests use `--max-iter 1` only to keep HGB fits fast; default
  production settings (`max_iter=200`, shared grid/tuning quantiles) are
  unchanged for real runs.

## 7. Handoff / apply instructions

**A07 patch** (apply to the frozen integration tree; only A07 files):

```bash
cd <integration or main-compatible tree>
git apply --check /home/aether/Documents/fantasy/fantasy-projections/fantasy_projections/subagent_work/fantasy-projections-track-goal-corrective-a07-20261221-022627/implementation/goal-corrective-a07-patch-20261222-180924.diff
git apply /home/aether/Documents/fantasy/fantasy-projections/fantasy_projections/subagent_work/fantasy-projections-track-goal-corrective-a07-20261221-022627/implementation/goal-corrective-a07-patch-20261222-180924.diff
# or: patch -p1 < .../goal-corrective-a07-patch-20261222-180924.diff
```

Included files: `fantasy_projections/ml_direct_oof.py`,
`fantasy_projections/test_ml_direct_oof.py`, `fantasy_projections/__main__.py`
(additive A07 CLI hunks), `fantasy_projections/fixtures/a07_direct_oof/{direct_oof_synthetic_fixture.json,README.md,SHA256SUMS}`.
Excluded: `implementation/` reports/artifacts, `data/`, caches.

Post-apply verification:

```bash
"$PY" -m py_compile fantasy_projections/ml_direct_oof.py fantasy_projections/test_ml_direct_oof.py fantasy_projections/__main__.py
"$PY" -m unittest fantasy_projections.test_ml_direct_oof
(cd fantasy_projections/fixtures/a07_direct_oof && sha256sum -c SHA256SUMS)
```

**For A10a/A10b coordinator:** use `oof.build_a10_component_bundle(<export
dir>, draws="raw" or "calibrated")` (or load via
`oof.load_corrected_oof_export`). The bundle is score-only, carries exact
per-case fit manifests/cutoffs, membership, local outcomes and all 320 draws
per case; it validated with `ml_ensemble_evidence.validate_ensemble_package`.
Raw draws are the uncalibrated OOF direct component; calibrated draws use only
strictly earlier disjoint fold maps (fold 1 identical to raw). Do not use the
direct score-only component in a rescoreable-box ensemble. The track synthetic
fixture export artifact under
`implementation/artifacts/a07_direct_oof_synthetic_fixture_export/` is
explicitly non-real and provided only for inspect/reproduce; it must not be
copied into production evidence or counted toward coverage/gates.
