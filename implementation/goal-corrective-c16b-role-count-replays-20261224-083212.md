# C16b — Correct role, thin-history and short-game replay labels and gates

**Assignment:** C16b (second post-merge corrective goal / corrective-second-followup)
**Run stamp:** `20261223-180348`
**Baseline (read-only):** `/home/aether/Documents/fantasy/fantasy-projections/fantasy_projections/subagent_work/fantasy-projections-baseline-goal-corrective-c-20261223-180348`
**Baseline DB SHA-256:** `0b3f8b7a8205bc03312904da81fcfafc675606450a8d447ca5ff39330f621987` (size 106,127,360; unchanged after verification)
**Plan SHA-256:** `4be4d68565b7d3b95990f45347c1b4dd916f9d2cb600454d2fe325997d0c9ac8`
**Shared label contract:** `c16-replay-label-1` (`fantasy_projections/replay_labels.py`)

## 1. Scope and result

Implemented the C16b replay-label correction for the three normal entry points
`role_validation.replay`, `thin_history.replay`/`replay_block` and
`short_game.replay`/`replay_block`, through one shared historical
target-label adapter intended for C16a/C16c reuse.

- Actual outcome revisions are resolved as of an explicit or recorded
  **grading cutoff** (`--grading-cutoff` / `grading_cutoff=`) with A13a
  revision history and B02 completion checks, and classified through the
  shared A17a/A17b `result_evidence`/`grading_evidence` scorer.
- Only labels with `labelStatus == "authoritative"` and a finite verified
  authoritative FPTS value enter authoritative threshold grids, selection,
  CRPS/Brier/coverage/paired metrics and release gates. Provisional
  (unverified required `tf`/`ff` discipline), legacy-blank-availability,
  pending (missing counts/status/completion), DNP/nonappearance,
  future-after-cutoff, expired and corrupt outcomes are explicitly separated.
- Independently verified minutes and valid normalized box counts remain
  available with metric-specific denominators/missing reasons when the full
  fantasy score is unavailable; DNP is never converted to zero FPTS.
- Retrospective played cohorts are explicitly labelled conditional on
  verified actual played outcomes; prior features/origins still come from
  origin-known evidence, and outcome value/after-cutoff corrections do not
  change forecast inputs or forecast draw hashes.
- Existing gates/minima/tolerances/experimental status, default model,
  scoring defaults, inactive candidates and data are preserved. No candidate
  was activated/selected; no main/plan edit was made.

No database schema migration or write is introduced by this slice.

## 2. Defect reproduction (before)

Before edits, using the pinned venv and the shared `test_grading_consumers.row_for`
provisional row (`status=played`, complete counts, `disciplineVerified=False`,
`SELECTED_WEIGHTS` with `tf=-0.5`, `ff=-1.0`):

- `grading_evidence.classify(...)` reported
  `gradeAvailability=provisional_summary_only`,
  `scoringEvidenceStatus=provisional_unverified_discipline`,
  `provisionalFpts=25.1`, `authoritativeFpts=null`.
- Despite that, the raw replay consumers produced authoritative-looking values:
  `model.score(row, SELECTED_WEIGHTS)` → `25.1`;
  `thin_history.frozen_thresholds({'p1':[row]}, SELECTED_WEIGHTS, '2026-12-09')`
  → grid `[25.1]`, `trainingGames=1`;
  `short_game.frozen_thresholds(...)` → grid `[25.1]`, `trainingGames=1`;
  `short_game.line_case_metrics([row], row, SELECTED_WEIGHTS, [22.0], 22.0)`
  computed actual FPTS `25.1` and returned zero-error FPTS metrics.
- `replay_origin.load_outcomes`/raw appearance loads enumerated current outcome
  rows without a declared grading cutoff or revision resolution, and target
  scoring called `model.score(target, scoring)` directly in
  `role_validation.replay`, `thin_history.replay_block` and
  `short_game.replay_block` (also threshold/prior fits).

After correction the same provisional row is `labelStatus=provisional`,
`labelEligibility=provisional_diagnostic`, `authoritative=false`,
`labelValue=null`, `diagnosticFpts=25.1`, `verifiedMinutes=30.0`, and is
excluded from authoritative grids/metrics/gates while retained in
`diagnosticCohorts.provisional`.

## 3. Changed files, functions, contracts and API (own slice only)

### New shared module `fantasy_projections/replay_labels.py` (1,719 lines)

- Constants/contract: `CONTRACT_VERSION = "c16-replay-label-1"`,
  `TARGET_LABEL_VERSION`, explicit status constants and `LABEL_STATUSES`.
- Cutoff and accessors: `normalize_grading_cutoff`,
  `is_authoritative_label`, `authoritative_fpts`, `diagnostic_fpts`,
  `verified_minutes`, `verified_box_counts`, `missing_label_reasons`,
  `label_public_view`.
- Revision/completion/classification:
  `ReplayLabelAdapter.label_for_row` (in-memory/evidence rows with digest-keyed
  cache), `ReplayLabelAdapter.label_for_game` (DB A13a `resolve_appearance_at`
  + B02 `final_completion_at`, or C09 `resolve_grading_evidence_at` /
  `completion_check_at` automatically when merged), `_label_from_c09`,
  `_normalize_completion`, `_build_label`,
  `_revision_resolution_from_resolver`.
- Outcome slicing/counts: `appearance_keys` (appearances, revisions,
  `source_revision_meta`/`source_revision_expirations` for expired/pruned
  outcomes), `resolve_target_labels`, `label_counts`, `merge_label_counts`,
  `outcome_exclusion_counts`.
- Label record fields include stable `gameId`/`playerId`/`targetDate`/
  `caseId`/`outcomeIdentity` (revision ID/hash/availability),
  `gradingCutoff*`, `labelStatus`/`labelEligibility`/`labelAuthority`,
  `authoritative`/`provisional`/`pending`/`excludedNonappearance`,
  `labelValue`/`authoritativeFpts`/`provisionalFpts`/`computedFpts`/
  `diagnosticFpts`, `resultState`/`gradeAvailability`/`gradeStatus`/
  `scoringEvidenceStatus`/`scoringReason`/`reasons`, `evidence`/evidence
  fingerprint, `boxCountEvidence` (normalized counts + missing/invalid
  fields), `minutes`/`minutesEvidence`/`verifiedMinutes`/`minutesAuthority`,
  `verifiedPlayed`/`verifiedDnp`/`playedVerified`, completion/revision
  resolution blocks and `approximationLabels`.
- Grading cutoff defaults to the recorded evaluation wall clock when omitted;
  explicit ISO timestamps are canonical UTC; date-only values are conservative
  end-of-day diagnostic boundaries and never silently authoritative.

### `fantasy_projections/role_validation.py`

- Changed `_case_metrics`, `_aggregate`, `_paired`, `release_gate`, `replay`,
  `main`.
- `role_validation.replay(..., grading_cutoff=None)` resolves block outcome
  keys through `ReplayLabelAdapter` at the declared cutoff, requires origin
  identity before candidate forecast (missing/ambiguous identity excluded and
  counted), grades only authoritative FPTS, retains verified minutes in a
  separate `minutesAbsError` denominator, and computes provisional/legacy
  diagnostics separately.
- Added additive report fields: `labelContractVersion`, `gradingCutoff`,
  `sourceMode`, `diagnosticOnly`, `outcomeSelection`, `labels`, `readiness`,
  `diagnosticCohorts`, `caseLedger` (case ID, label/revision, actual values,
  forecast draw SHA-256 per arm), and label/readiness/outcome/identity counts
  in `sample`/`provenance`. `release_gate` now fails closed with
  `INSUFFICIENT_AUTHORITATIVE_FPTS_SAMPLE` when readiness is false and checks
  per-field paired denominators.
- CLI gained `--grading-cutoff`; connection is closed cleanly in `main`.

### `fantasy_projections/thin_history.py`

- Changed `frozen_thresholds`, `fit_prior_pool`, `_select_cases`,
  `replay_block`, `_cohort_gate`, `gate_decision`, `replay`, `main`.
- Frozen threshold grids and role/league prior fits use only authoritative
  earlier training labels when strict DB mode is requested; strict mode
  excludes legacy-blank/unrecorded availability from prior fits and reports
  explicit `priorFit.status=UNAVAILABLE_NO_AUTHORITATIVE_PRIOR_LABELS`
  instead of crashing when no strict priors exist.
- Target enumeration comes from resolved verified-played labels (including
  pending-score cases when participation/minutes are independently verified)
  instead of `load_outcomes` current rows. Case loop uses authoritative FPTS
  only; minutes metrics remain on verified minutes; provisional/legacy rows
  populate `diagnosticCohorts` only.
- Added `grading_cutoff` through `replay`/`replay_block`, CLI flag, per-field
  metric denominators (`fieldCounts`, `nMinutes`), `caseLedger`,
  `readiness`, `labels`, `diagnosticCohorts`, `outcomeSelection`, and
  in-memory tuple mode marked `diagnosticOnly=true` with diagnostic-only gate
  refusal. Gate minima/reasons preserved; authoritative sample required.

### `fantasy_projections/short_game.py`

- Changed `fit_pooled_short`, `line_case_metrics`, `_aggregate`, `_paired`,
  `frozen_thresholds`, `_select_cases`, `replay_block`, `gate_decision`,
  `replay`, `main`.
- Pooled short-rate fit accepts strict label filtering (`label_filter`,
  scoring, cutoff, recorded-availability requirement) with kept/label counts;
  zero kept strict pool rows produce `pooledShortFit.available=false` and
  `UNAVAILABLE_NO_AUTHORITATIVE_SHORT_POOL_LABELS` readiness blocker.
- `line_case_metrics` fails closed on non-authoritative FPTS (returns None
  FPTS fields plus missing reasons), preserves verified minutes, and supports
  explicitly flagged `diagnostic_only` metrics for provisional/legacy cohorts
  only. Normal replay passes canonical target labels; short/ordinary
  classification uses verified outcome minutes; pregame prior screening/draws
  come from origin evidence.
- Added per-field denominators, `caseLedger` (including forecast line hashes),
  `readiness`, `labels`, `diagnosticCohorts`, `outcomeSelection`,
  `grading_cutoff`/CLI flag, and authoritative sample counts for existing
  gate minima. `gateDecision` fails closed on diagnostic input/missing
  authoritative readiness; existing primary metrics/tolerances unchanged.

### New tests `fantasy_projections/test_replay_labels_c16b.py` (952 lines)

14 focused tests covering the shared adapter statuses/accessors, strict frozen
thresholds, and for each of the three normal entry points: authoritative vs
provisional vs zero-discipline vs missing-counts/verified-minutes vs DNP;
mixed authoritative+provisional denominators/paired metrics/diagnostic
cohorts; after-cutoff correction/earlier-revision retention/future-only and
expired revisions; missing origin identity; membership/forecast-draw
invariance under outcome value correction; CLI invocation against temporary
fixtures. All fixture databases are temporary synthetic SQLite files.

### Focused patch (own slice)

`implementation/goal-corrective-c16b-patch-20261224-083212.diff`
(SHA-256 `f395c59c063ae3c83f90e9476c43517b2ad66ac6c76eb470277b48fe8dd3fd78`,
249,263 bytes; 5 files only: new `replay_labels.py`, modified
`role_validation.py`/`thin_history.py`/`short_game.py`, new
`test_replay_labels_c16b.py`; dry-run `patch -p1 --dry-run` against baseline
files succeeds).

### Shared fixtures/manifest (synthetic only, outside track patch)

Under
`fantasy_projections/subagent_work/fantasy-projections-goal-corrective-c-shared-20261223-180348/`:

- `fixtures/c16b/c16b-replay-label-scenarios.json` —
  SHA-256 `e0c78ca4af32b5cad8d4b61c1d819a1287e914708c499d02678a773d51475e86`,
  49,653 bytes, version `c16b-replay-label-fixture-1`
  (`syntheticOnly=true`, `contractFixtureOnly=true`, `notRealEvidence=true`,
  `realEvidence=false`, `activationAllowed=false`).
- `fixtures/c16b/README.md` —
  SHA-256 `6d3cadd35351c599bc4c359b97dfe6239d463baa2bbcb29b80a008230da2d19f`.
- `manifest/c16b-replay-labels-manifest-20261224-082824.json` —
  SHA-256 `b0850dfc8bea59887987f0f3402d49d0a47be9f20f68a53568a671a6fed53dfe`;
  sidecar `.json.sha256` SHA-256
  `e959ddf45e731064e78e190fa838e80ad2e6cecbbb019a18554ccfa759292ae3`.
  Manifest lists the fixture files, hashes/sizes, baseline/plan hashes,
  assignment/contract versions and handoff consumers.

## 4. Verification commands and results

All Python commands use pinned
`/home/aether/Documents/fantasy/fantasy-projections/fantasy_projections/.venv/bin/python`
with `OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 PYTHONDONTWRITEBYTECODE=1`,
run from the isolated track root unless noted.

1. Static compile:
   `python -m py_compile fantasy_projections/replay_labels.py fantasy_projections/role_validation.py fantasy_projections/thin_history.py fantasy_projections/short_game.py fantasy_projections/test_replay_labels_c16b.py`
   → success (exit 0).
2. Focused C16b tests:
   `python -m unittest fantasy_projections.test_replay_labels_c16b -v`
   → `Ran 14 tests in 1.916s` on the final tree, `OK` (exit 0; earlier run
   after the same feature changes was 1.310s).
3. Targeted regression (new + affected modules):
   `python -m unittest fantasy_projections.test_replay_labels_c16b fantasy_projections.test_form fantasy_projections.test_replay_origin fantasy_projections.test_closing_evidence fantasy_projections.test_grading_consumers fantasy_projections.test_result_evidence fantasy_projections.test_history_window fantasy_projections.test_projections fantasy_projections.test_finalization_asof fantasy_projections.test_game_set_coverage -v`
   → `Ran 312 tests in 120.747s`, `OK` (exit 0).
4. Full suite (explicit module list because `fantasy_projections` is a
   namespace package; `mods=$(ls fantasy_projections/test_*.py | sed 's#/#.#g; s#\.py$##' | tr '\n' ' '); python -m unittest $mods`,
   log `/tmp/opencode/c16b-full-suite.log`):
   → `Ran 1173 tests in 517.216s`, `OK (skipped=7)`, exit 0 (log/temporary
   probes cleaned after recording).
5. Actual CLI replay against temporary fixtures (three separate temp DBs;
   JSON parsed after commands; details above):
   - `python -m fantasy_projections.role_validation --db /tmp/opencode/c16b-cli-role.sqlite3 --start 2026-12-01 --end 2026-12-01 --max-cases 2 --draws 4 --focus-player p0 --grading-cutoff 2026-12-20T00:00:00+00:00`
     → exit 0; `labelContractVersion=c16-replay-label-1`,
     `gradingCutoff.source=explicit_argument`, readiness authoritative cases 1,
     labels authoritative 1, gate `CANDIDATE_DOES_NOT_IMPROVE_CURRENT_RELEASE_GATE`,
     `defaultModelChangedByReplay=false`.
   - `python -m fantasy_projections.thin_history --db /tmp/opencode/c16b-cli-thin.sqlite3 --max-cases 2 --draws 4 --grading-cutoff 2026-12-20T00:00:00+00:00`
     → exit 0; holdout readiness authoritative 1, labels authoritative 1,
     gate `DEFAULT_KEPT_NO_THIN_HISTORY_CANDIDATE_PASSED_GATE`.
   - `python -m fantasy_projections.short_game --db /tmp/opencode/c16b-cli-short.sqlite3 --max-cases 2 --draws 4 --no-archive --grading-cutoff 2026-12-20T00:00:00+00:00`
     → exit 0; readiness authoritative 1, labels authoritative 1,
     holdout sample eligible 1/short 1, gate `INSUFFICIENT_HOLDOUT_SAMPLE`.
6. Read-only current-evidence probe on a temporary copy of the frozen baseline
   DB (`/tmp/opencode/c16b-baseline.sqlite3`, then separate writable copy
   `/tmp/opencode/c16b-real-role.sqlite3` for the writable-connect role CLI;
   baseline original hash verified unchanged):
   - `role_validation` on `2026-12-08` with `--max-cases 1 --draws 4 --
     grading-cutoff 2026-12-24T00:00:00+00:00` → exit 0; target labels:
     42 authoritative / 8 excluded_nonappearance, no provisional/pending under
     the predeclared fallback weights available at that origin; readiness
     authoritative 1; forecast origin evidence explicitly labels
     `APPEARANCE_ROWS_WITH_BLANK_KNOWN_FROM_LEGACY`,
     `NO_ORIGIN_SNAPSHOT_FALLBACK_LEAGUE_WEIGHTS`,
     `SAVED_SCHEDULE_FETCHED_AFTER_ORIGIN_NO_DATED_VINTAGE`,
     `TEAM_ID_MAP_FROM_AFTER_ORIGIN_SCHEDULE`,
     `ROSTER_AT_ORIGIN_UNAVAILABLE`, `RETROSPECTIVE_PREFIX_FIT`,
     `UNCALIBRATED_FALLBACK_MISSING_ARTIFACT`; gate kept default.
   - `thin_history` with `--max-cases 1 --draws 4 --grading-cutoff
     2026-12-24T00:00:00+00:00` → exit 0; both blocks explicitly report
     `priorFit.available=false` /
     `UNAVAILABLE_NO_AUTHORITATIVE_PRIOR_LABELS` (no strictly recorded
     availability rows for prior role-prior fitting at Oct 20/Dec 1 origins),
     label counts resolved (confirmation 6,728 authoritative / 1,621 DNP;
     holdout 1,707 / 323) but 0 eligible forecast cases and gate default-kept.
   - `short_game --max-cases 1 --draws 4 --no-archive --grading-cutoff
     2026-12-24T00:00:00+00:00` → exit 0; holdout labels 1,707 authoritative /
     323 DNP, pooled short label filter evaluated 40,516 rows with 0 kept
     strict recorded-availability rows (33,377 legacy_diagnostic, 7,139 DNP),
     `pooledShortFit.available=false` / readiness
     `UNAVAILABLE_NO_AUTHORITATIVE_SHORT_POOL_LABELS`, gate
     `INSUFFICIENT_HOLDOUT_SAMPLE`.
   - No real-evidence activation or predictive claim is made; final baseline DB
     SHA-256 remains `0b3f8b7a8205bc03312904da81fcfafc675606450a8d447ca5ff39330f621987`.

7. Fixture/manifest hashes and baseline/plan hashes are listed in §3 above;
   verify with `sha256sum` on the shared paths and baseline DB/plan.

## 5. Limitations / blockers

- All new tests and shared fixture are synthetic contract-only; passing them
  establishes label/gate behavior, not predictive improvement. No candidate was
  activated or selected and default released model is unchanged.
- Current main/baseline evidence has no origin snapshot scoring weights before
  the Dec 16–17 snapshots: replay origins use explicitly labelled predeclared
  fallback weights (not active league scoring), and legacy blank `known_from`
  rows are not certifiable as recorded availability. Strict prior/pool fits
  therefore report unavailable on current evidence rather than using legacy/
  unlabelled rows; this is an explicit evidence blocker, not a hidden fallback.
- Under active scoring weights (tf/ff nonzero), 13,456 recorded rows with
  unverified discipline remain provisional diagnostics; 7,462 legacy blank
  rows remain legacy diagnostics and are excluded from authoritative FPTS
  grids/metrics/gates. Verified minutes/box counts remain available with
  metric-specific denominators.
- C16a/C16c shared-adapter integration and C09/C10a/C10b contract merges are
  pending coordinator integration. `replay_labels` automatically uses C09's
  `resolve_grading_evidence_at`/`completion_check_at` when present and falls
  back to baseline B02/A17 helpers otherwise; C10b origin helper changes were
  not present in this frozen baseline and origin evidence paths were preserved.
- No real matched prospective cohort or untouched holdout was opened or
  claimed; gates remain fail-closed and inactive candidates remain inactive.

## 6. Integration / consumer handoff

- **C16a/C16c:** import `fantasy_projections.replay_labels`
  (`ReplayLabelAdapter`, `normalize_grading_cutoff`, `resolve_target_labels`,
  `authoritative_fpts`, `diagnostic_fpts`, `verified_minutes`,
  `label_counts`, `merge_label_counts`, `missing_label_reasons`). Use
  `labelStatus == "authoritative"` / `authoritative_fpts()` for all FPTS
  thresholds, target/weekly labels, paired metrics and gates; use
  `diagnostic_fpts()` only in separately labelled `diagnosticOnly` cohorts and
  `verified_minutes()`/`verified_box_counts()` for metric-specific valid
  targets. Keep `grading_cutoff` explicit in CLI/API and report
  `labelContractVersion=c16-replay-label-1`.
- **C09/C10a/C10b:** adapter consumes C09 completion evidence when present and
  emits C10a-compatible statuses/fields; C10b origin opportunity slices remain
  authoritative for forecast inputs (this slice does not alter origin
  identity/evidence builders).
- **Coordinator:** apply the focused patch in
  `implementation/goal-corrective-c16b-patch-20261224-083212.diff` (5 files:
  new `replay_labels.py`, modified `role_validation.py`, `thin_history.py`,
  `short_game.py`, new `test_replay_labels_c16b.py`); merge shared fixture
  directory `fixtures/c16b/` and `manifest/c16b-*` without overwriting existing
  shared contracts; rerun C16a/C16c/cross-consumer tests and full suite after
  merging C09/C10a/C10b.
- **C07:** shared fixture/manifest hashes are recorded above and in
  `manifest/c16b-replay-labels-manifest-20261224-082824.json` (+ `.sha256`).
- **Cleanup:** temporary `/tmp/opencode/c16b-*` DBs/probe files/logs and track
  `__pycache__` are removed after verification; report/patch remain in the
  isolated track `implementation/` and shared fixture/manifest in the shared
  directory.
