# A01b — Revision-aware dataset, chronological split builder and corrected replay dispatch

Track: `fantasy_projections/subagent_work/fantasy-projections-track-goal-corrective-a01b-20261221-022627`  
Baseline: `fantasy-projections-baseline-goal-corrective-20261221-022627`  
Report timestamp: `2026-12-22T03:18:48Z` (`20261222-031848`)  
Status: **draft integration contract/source slice** — built against the published
A01a contract (`pit-cutoff-1` / `pit-fit-manifest-1`) in this track. The shared
dataset/manifest is intentionally **not frozen**: corrected historical source
revisions (A12a–b, A13a–b, A16a, A17a and available authoritative source
history) are not yet integrated, and the restored baseline DB has no
authoritative pregame appearance/team/schedule/scoring history before
`2026-12-16`. No production model was activated and no default/scoring/contract
constraint changed.

## 1. Handoff artifacts

| Artifact | Path |
| --- | --- |
| Durable report | `implementation/goal-corrective-a01b-revision-aware-dataset-split-20261222-031848.md` |
| Baseline-relative A01b patch (owned slice only) | `implementation/goal-corrective-a01b-patch-20261222-031848.diff` |
| Track contract fixture package | `fantasy_projections/fixtures/pit_revision/{contract.json,fixtures.json,test_contract.py,README.md,SHA256SUMS}` |
| Published shared fixture package | `fantasy_projections/subagent_work/fantasy-projections-goal-corrective-shared-20261221-022627/fixtures/a01b/pit-ml-revision-contract-20261222/` |

The A01b patch contains only A01b-owned files/hunks: `ml_features.py`,
`ml_replay.py` (below the A01a contract hunks), `__main__.py`, the new A01b
tests and `fixtures/pit_revision/`. A01a-owned files/hunks (`replay_origin.py`,
`ml_ensemble.py`, `ml_components*.py`, A01a tests/`fixtures/pit_cutoff/`, and
the A01a `ml_replay.py` top hunks) were stripped from the patch. **Apply order:**
A01a patch first, then this A01b patch. Verified in `/tmp/opencode/a01b-patchtest`:
A01a patch applied cleanly, A01b patch applied cleanly (three `ml_replay.py`
hunks offset by the A01a insertions), and the resulting tree matched the track
for all source/test/fixture files (excluding `__pycache__`).

Shared fixture SHA256SUMS (`sha256sum -c` all OK):

```
fa009a21b4011825b38e9f54fa19b77d7ad4c71ecf490cc91936b62c4580ae38  contract.json
08955982adfe62e941ad29e218a0aab4e9532b336aaef31e4126d9a5754876b2  fixtures.json
0b754473ed016474984316e05931ce77014223f13a4233d9e1434d67baa191ab  test_contract.py
fbb50a71a3bb50d560d5ac1cf97ffd303c190a723acef762c5ad59d9b17419cc  README.md
```

The shared package carries `syntheticOnly: true` and `notRealEvidence: true`
and is a draft contract fixture for consumers (A01c/downstream); it contains no
real timestamps, fitted model or performance claim.

## 2. Source changes and APIs

### 2.1 `fantasy_projections/ml_features.py`

- **Version constants added (legacy constants unchanged):**
  `REVISION_CONTRACT_VERSION="pit-ml-revision-contract-1"`,
  `OUTCOME_REVISION_VERSION="pit-ml-outcome-revision-1"`,
  `TRAINING_LABEL_SNAPSHOT_VERSION="pit-ml-training-label-snapshot-1"`,
  `INPUT_PROVENANCE_VERSION="pit-ml-input-provenance-1"`,
  `GRADING_FINAL_VERSION="pit-ml-grading-final-1"`,
  `CORRECTED_DATASET_VERSION="pit-ml-feature-dataset-2"`,
  `CORRECTED_FEATURE_CONTRACT_VERSION="pit-ml-features-2"`. Legacy
  `FEATURE_VERSION="pit-ml-features-1"`, `DATASET_VERSION="part2-task1-feature-dataset-1"`,
  `OUTCOME_VERSION="part2-task1-outcome-record-1"` and the 283-column feature
  vector are unchanged.
- **Separated revision views:** `OutcomeRevisionStore` indexes
  `appearances` (current verified finals) and `appearance_revisions`
  (historical corrections with known-from/known-until windows) from a SQLite
  connection, `EvidenceIndex`, or synthetic rows. `resolve_as_of` resolves the
  training-label revision known at a fit cutoff (inclusive of the cutoff's
  allowed availability; date-only cutoffs inclusive through end of UTC day);
  `resolve_grading_final` reuses current verified finals for grading only.
  Revision descriptors and outcome records carry source revision id, known-from,
  known-until, evidence quality, authoritative/diagnostic flags, cohort tag,
  revision chain, correction transition count and DNP transition count.
- **Training-label snapshot:** `build_training_label_snapshot` produces the
  separate as-of-fit snapshot. Authoritative recorded timestamps only by
  default; blank or date-only known-from becomes conservative end-of-UTC-day
  `date_level_approximation`, non-authoritative/diagnostic, kept in a separate
  `diagnosticCohort` and excluded from default training. Default training
  includes verified played regular-season outcomes with complete box lines;
  DNPs/non-played/non-regular-season rows are excluded and DNP transitions are
  preserved in the resolution chain. `include_diagnostic_cohort` remains
  explicitly tagged non-authoritative. Each snapshot records cutoff/boundary,
  outcome IDs, date range, max input availability, worst quality, per-source
  aggregate inputs, counts (unavailable/unverified/diagnostic/non-played/
  non-regular-season/correction/DNP transitions) and `snapshotSha256`.
- **Case input provenance:** `build_case_input_provenance`,
  `make_case_input_provenance`, `validate_case_input_provenance` retain
  per-source (`appearances`, `teamGames`, `roleEvents`, `injuries`, `schedule`,
  `scoring`, `hmm`, optional `advancedStats`/`opportunityFeatures`) source
  revision identity/digest, availability/known-from timestamp, evidence quality,
  authoritative/diagnostic flags, aggregate max availability and component
  summaries. `validate_case_input_provenance` validates every input timestamp
  plus HMM `fitInformationCutoff` and `maxInputAvailability` with the shared
  A01a `replay_origin.validate_information_cutoff` strictly before origin;
  equality/leakage is rejected (`input_leakage`), date-only values are
  normalized to end-of-day and tagged non-authoritative.
- **Revision-aware feature builder:** `FeatureDatasetBuilder(..., revision_aware=True)`
  and `build_fixture_dataset(..., revision_aware=True)` attach
  `inputProvenance`, `pointInTime` validation, corrected outcome grading
  records and revision-store metadata; ineligible/leaked cases are excluded by
  default and counted (`input_leakage`, `non_authoritative_or_diagnostic`).
  `hmm_for_origin_strict` ensures HMM prefix fits have a fit information cutoff
  strictly before the case origin; `hmm_for_month` now records prefix input
  availability/digest/quality. Optional advanced/opportunity block detail
  records availability metadata. Legacy behavior remains the default
  (`revision_aware=False`).

### 2.2 `fantasy_projections/ml_replay.py`

- **Version constants added:** `CORRECTED_SPLIT_MANIFEST_VERSION="pit-ml-split-manifest-2"`,
  `CORRECTED_REPLAY_VERSION="pit-ml-replay-2"`,
  `CORRECTED_PREDECLARATION_VERSION="pit-ml-predeclaration-2"`,
  `CORRECTED_REFIT_POLICY_VERSION="pit-ml-refit-periods-1"`.
  Legacy `SPLIT_MANIFEST_VERSION`, `REPLAY_VERSION`, `build_split_manifest` and
  `run_replay(corrected=False)` are unchanged.
- **Predeclaration helpers:** `corrected_split_definitions`,
  `split_for_corrected_date`, `represented_iso_weeks` define training
  (`2025-10-21..2026-09-30`), corrected retrospective development extension
  (`2026-10-01..2026-12-15`, Dec 1–15 reclassified from reserved diagnostic to
  development/diagnostic, never untouched, 8 represented-week minimum),
  confirmation (`2026-12-16..2027-01-31`, never used for tuning), untouched
  holdout (`2027-02-01..2027-03-31`). The six rolling fold target-date windows
  are preserved verbatim as `historicalReference` fields.
- **Corrected fit manifests:** `build_corrected_fit_manifest` wraps A01a
  `make_fit_manifest`/`validate_fit_manifest` and records fit cutoff/boundary,
  aggregated label-revision + training-case inputs, max input availability,
  training outcome IDs/date range, model/calibration/preprocessing versions,
  `retrospective_reconstruction` vs `contemporaneous_saved_artifact`,
  separate execution timestamp, calibration cutoff and all eight
  `FIT_ARTIFACT_ROLES` cutoffs strictly before earliest validation origin.
  Fit manifest validation includes no evaluated outcome in training IDs and no
  threshold-source/validation overlap.
- **Corrected split manifest:** `build_corrected_split_manifest`:
  - validates unique `caseId`, unique `(outcomeId, origin)`, canonical
    outcome/origin identity, outcome/game-date split assignment and rejects
    training/evaluation, cross-split and cross-fold validation outcome overlap;
  - preserves six rolling fold windows; for each fold selects
    `staticFitCutoff = earliest validation forecast origin - 1µs` (bounded by
    the preserved fold `trainEnd` end-of-day as an additional A01a fold
    constraint when a validation window has an opening gap, e.g. real fold 5),
    strictly before the earliest validation origin; records raw training/
    validation counts, counts after fit cutoff, later-label exclusion,
    unverified/diagnostic/non-played/non-regular-season exclusion, training
    case origin/provenance exclusions, and legacy origin leakage counts;
  - freezes thresholds only from earlier eligible training-label revisions
    known at the fit cutoff (never final target outcomes; threshold source IDs
    disjoint from validation outcomes), separately for every fold and
    development/confirmation/holdout split;
  - recomputes per-outcome origin weights to sum to one after the common
    eligible-cohort filter (authoritative input provenance strictly before
    origin + verified played regular-season complete-box outcome); repeated
    lead origins share `outcomeId` with distinct `caseId`s and each outcome's
    included origins sum to 1. Diagnostic cohorts are recorded separately;
  - records common case/origin/outcome keys, lead buckets, fit/training
    membership, per-fold coverage loss, split coverage/gates (including explicit
    development eight-week gate failure records and confirmation/holdout
    coverage gaps), content-addressed manifest digest and extraction command;
  - supports alternative predeclared refit periods (`refit_periods`, default
    predeclared groups aligned with fold windows), one artifact per chronological
    group fitted only on earlier available evidence with the same fit manifest
    and cutoff validation.
- **Corrected replay dispatch and per-case guard:**
  `validate_corrected_case_artifacts` validates case input provenance and
  estimator fit manifest, separate calibration manifest, and v2 artifact
  manifest via A01a shared validators strictly before each origin, rejects
  legacy artifact contract v1/placeholders/missing fit manifests, independently
  asserts `maxInputAvailability < origin`, fit cutoff boundary `< origin`, and
  no evaluated outcome in fit/calibration/artifact training IDs.
  `run_replay(..., corrected=True)`/`run_corrected_replay` requires a fit
  manifest and training-label snapshot (or revision store); fits only on
  snapshot labels known at the fit cutoff and training cases with origins/input
  provenance before the cutoff; evaluates grading finals only for scoring;
  rejects leaked rows individually with reasons; recomputes weights over
  accepted scoring rows; records per-accepted-row assertions and rejects old
  artifacts/calibration after origin.
- **Extraction/audit helpers:** `build_corrected_dataset_from_db` builds the
  immutable dataset+manifest read-only from a restored DB;
  `audit_restored_database` runs the real-data leakage/coverage audit using the
  same manifest builder and reports missing authoritative history without
  inventing timestamps. CLI commands added in `ml_replay.cli_command`:
  `corrected-label-snapshot`, `corrected-manifest`,
  `build-corrected-features`, `corrected-audit`, `corrected-replay`.
  Reproducible extraction command is recorded in every corrected manifest:
  `python -m fantasy_projections ml build-corrected-features --db <restored_read_only_db_copy> --start <YYYY-MM-DD> --end <YYYY-MM-DD> --fit-cutoff <ISO-OR-DATE> --output <immutable_dataset_dir>`.

### 2.3 `fantasy_projections/__main__.py`

Added additive `ml` subcommands/arguments (`corrected-label-snapshot`,
`corrected-manifest`, `build-corrected-features`, `corrected-audit`,
`corrected-replay`) and extended the existing lazy `from . import ml_replay`
dispatch to map `--db` for these commands. No new eager import; the lazy import
test constraints remain satisfied.

### 2.4 Tests and fixtures added

- `fantasy_projections/test_ml_corrected_dataset.py` (20 tests): revision
  as-of/grading separation, DNP transitions, date-only/blank diagnostic cohort,
  future correction invariance, Oct 29 origins Oct 24/29 with Oct 28 fit,
  exact equality/UTC offsets/date-only boundaries, artifact+calibration after
  origin, legacy v1 rejection, development extension/predeclaration/gate pass
  and explicit failure, fold historical windows/static cutoff/coverage loss,
  repeated lead weights, frozen thresholds, cross-fold/cross-split/duplicate
  case rejection, predeclared refit periods, corrected replay as-of labels and
  weights, manifest/snapshot requirements, later correction mutation
  invariance, CLI help/lazy imports and legacy defaults unchanged.
- `fantasy_projections/fixtures/pit_revision/` + top-level
  `test_pit_revision_fixture.py` (7 contract tests): self-contained declarative
  producer/consumer tests of `contract.json`/`fixtures.json`/SHA256SUMS covering
  all revision/as-of cases, all fit-cutoff/origin boundary cases, split
  predeclaration/weights/refit/coverage reference constants and legacy default
  separation.

## 3. Verification results

Pinned interpreter:
`/home/aether/Documents/fantasy/fantasy-projections/fantasy_projections/.venv/bin/python`  
Thread caps: `OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2 NUMEXPR_NUM_THREADS=2`.

| Check | Command / scope | Result |
| --- | --- | --- |
| Syntax | `py_compile` changed source/tests/fixture test | `PY_COMPILE_OK` |
| New A01b tests | `-m unittest fantasy_projections.test_ml_corrected_dataset fantasy_projections.test_pit_revision_fixture -q` | **27 tests OK** |
| Legacy/contract targeted | `test_ml_features`, `test_ml_replay`, `test_pit_cutoff_fixture` | **57 tests OK** |
| Fixture package sums | `sha256sum -c SHA256SUMS` (track & shared) | **all OK** |
| Patch application | baseline copy + A01a patch + A01b patch, diff vs track | **applied; matches track** |
| Full suite | explicit 20-module suite listed in §3.1 | **516 tests in 43.683s: 514 OK, 2 pre-existing failures** |

### 3.1 Full-suite residual failures (pre-existing, not A01b regressions)

1. `FAIL test_form_replay.ReplayRunnerTest.test_run_replay_short_circuits_unavailable_holdout_without_fitting`
   — `report["predeclaration"]["sha256Matches"]` is `False` (same baseline/A01a
   failure; `form_replay.py` untouched).
2. `ERROR setUpClass test_ml_components_real.RealComponentsIntegrationTests`
   — missing copied Part II fitted head artifacts under
   `implementation/artifacts/part2/task4-minutes/head_artifact`,
   `task5-shooting/training_split` and `task6-counts/model` (same baseline/A01a
   environment failure; no artifacts created/modified).

Full-suite modules run:
`test_advanced_stats`, `test_form`, `test_form_replay`, `test_lead_calibration`,
`test_ml_components`, `test_ml_components_real`, `test_ml_counts`,
`test_ml_corrected_dataset`, `test_ml_direct`, `test_ml_ensemble`,
`test_ml_features`, `test_ml_forest`, `test_ml_minutes`, `test_ml_replay`,
`test_ml_shooting`, `test_pit_cutoff_fixture`, `test_pit_revision_fixture`,
`test_projections`, `test_replay_origin`, `test_thresholds`.

## 4. Real-data leakage/coverage audit (restored baseline DB, read-only)

Restored copy used at `/tmp/opencode/a01b-audit/db.sqlite3` (copy of baseline
`data/player-projections.sqlite3`); baseline DB remained at
SHA256 `28b9d07a1a2c5fe6a1c858c5ba2374b116fd650cbea5a48286b108bc3926a1c7`
(verified before and after; unchanged). Commands run from the track with the
pinned venv/thread caps:

```bash
python -m fantasy_projections ml corrected-label-snapshot \
  --db /tmp/opencode/a01b-audit/db.sqlite3 \
  --fit-cutoff 2026-10-22T11:59:59.999999+00:00 \
  --output /tmp/opencode/a01b-audit/label_snapshot_fold6.json

python -m fantasy_projections ml corrected-audit \
  --db /tmp/opencode/a01b-audit/db.sqlite3 \
  --output /tmp/opencode/a01b-audit/audit.json
```

### 4.1 Recorded timestamp inventory / missing authoritative history

- `appearances`: 42,546 current rows; dates `2025-10-21..2026-12-15`;
  statuses: played 35,084, dnp 5,933, dnd 1,080, inactive 365, nwt 84;
  recorded `known_from`: 35,084 rows, earliest `2026-12-16T11:25:07+00:00`,
  latest `2026-12-16T12:30:02+00:00`; blank `known_from`: 7,462 rows.
- `appearance_revisions`: 70,010 rows; blank `known_from`: 35,084 rows;
  recorded `known_from`: 34,926 rows (`2026-12-16T11:25:07..12:30:02`);
  `known_until` blank 0 from `2026-12-16T11:25:07` to `2026-12-16T12:30:02`.
- `appearance_coverage`: all `first_known_from` blank (probe); `team_games`:
  3,224 rows with `team_game_availability` **0 rows**; `team_game_revisions`
  0 rows; snapshots: 10 rows issued `2026-12-16T11:14:37..2026-12-17T10:27:02`;
  inputs schedule legacy fetched `2026-12-16T12:31:32+00:00`;
  `role_events`, `player_advanced_features`, `team_advanced_features`,
  `opportunity_features`: 0 rows (optional tables empty/unavailable).
- Therefore authoritative pregame input history is **unavailable** before the
  recorded boundary `2026-12-16`; blank known-from rows are only conservative
  date-level diagnostic approximations (non-authoritative) and the legacy
  schedule fetch timestamp is after every historical forecast origin and cannot
  be back-projected. No timestamps were invented.

### 4.2 Snapshot at static fold-6 cutoff

`corrected-label-snapshot --fit-cutoff 2026-10-22T11:59:59.999999+00:00`:
candidate outcomes 32,720; authoritative included outcomes **0**; diagnostic
revisions resolved 32,652 (26,971 played regular-season diagnostic rows excluded
from default training, 5,681 non-played excluded); unavailable revision 68;
correction transitions observed 54,030; `authoritative=false`,
`maxInputAvailability=null`; `snapshotSha256=fe935642d4240ee29596b5408ec5ff74d707b94dcd6ebfd6ea178dddd908e9dc`.

### 4.3 Case leakage audit and fold coverage

`corrected-audit` (127,638 pseudo-cases = 42,546 current outcomes × 3 lead
origins): authoritative input cases **0**; non-authoritative input cases
127,638 (appearances 124,920, teamGames 124,920, HMM 124,920, scoring 127,638,
schedule 127,638); input leakage cases 127,638, all due to legacy saved schedule
`knownFrom=2026-12-16T12:31:32` after historical origins (no missing provenance
cases); `unavailableAuthoritativeHistory=true`. Consequently corrected
validation/split eligible counts are 0 and all corrected fit manifests are
non-authoritative (`fitManifestAuthoritative=false`) — the corrected gate
correctly rejects rather than silently scoring unavailable history.

| Fold | Historical target window (preserved) | Legacy trainEnd | Earliest validation origin | Static corrected fit cutoff | Raw validation cases/outcomes | Legacy origin-leak cases (≤ trainEnd) | Eligible corrected cases/outcomes | Training coverage loss (raw → after cutoff) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1 | 2026-01-01..2026-01-28 | 2025-12-31 | 2025-12-25T12:00:00Z | 2025-12-25T11:59:59.999999Z | 16,398 / 5,466 | 2,189 | 0 / 0 | outcomes 12,933 → 0 (later 1,265; unverified/diagnostic 11,668; unavailable 136) |
| 2 | 2026-01-29..2026-02-25 | 2026-01-28 | 2026-01-22T12:00:00Z | 2026-01-22T11:59:59.999999Z | 13,167 / 4,389 | 2,212 | 0 / 0 | outcomes 18,399 → 0 (later 1,121; unverified/diagnostic 17,278; unavailable 213) |
| 3 | 2026-02-26..2026-03-25 | 2026-02-25 | 2026-02-19T12:00:00Z | 2026-02-19T11:59:59.999999Z | 17,025 / 5,675 | 2,113 | 0 / 0 | outcomes 22,788 → 0 (later 1,198; unverified/diagnostic 21,590; unavailable 264) |
| 4 | 2026-03-26..2026-04-30 | 2026-03-25 | 2026-03-19T12:00:00Z | 2026-03-19T11:59:59.999999Z | 11,112 / 3,704 | 1,950 | 0 / 0 | outcomes 28,463 → 0 (later 1,226; unverified/diagnostic 27,237; unavailable 209) |
| 5 | 2026-10-01..2026-10-28 | 2026-09-30 | 2026-10-13T12:00:00Z | 2026-09-30T23:59:59.999999Z (bounded by preserved fold trainEnd; strictly < earliest actual origin after Oct opening gap) | 6,660 / 2,220 | 0 | 0 / 0 | outcomes 32,167 → 0 (later 0; unverified/diagnostic 32,167; unavailable 0) |
| 6 | 2026-10-29..2026-11-30 | 2026-10-28 | 2026-10-22T12:00:00Z | 2026-10-22T11:59:59.999999Z | 18,387 / 6,129 | 2,019 | 0 / 0 | outcomes 34,387 → 0 (later 1,667; unverified/diagnostic 32,720; unavailable 68) |

Fold 1–4 legacy origin-leak counts (2,189 / 2,212 / 2,113 / 1,950) and fold 6
(2,019 of 18,387) match the corrective finding. Static cutoffs are strictly
before every validation origin for all six folds; fit manifest training IDs are
disjoint from validation outcomes; frozen threshold sources use only earlier
eligible labels at the fit cutoff.

### 4.4 Split predeclaration/coverage audit

- `development`: extended window `2026-10-01..2026-12-15`, diagnosticOnly=true,
  retrospective development extension never untouched; original Oct 1–Nov 30
  block represented **7** ISO weeks (`2026-W43..W49`); extension Dec 1–15
  spans 3 ISO weeks (`2026-W49..W51`, adding W50–W51), total **9** weeks
  (`W43..W51`), eight-week minimum met (`coverageStatus="pass"`,
  `eightWeekMinimumMet=true`). Raw cases 31,137 / outcomes 10,379; eligible 0
  due unavailable authoritative history.
- `confirmation` (`2026-12-16..2027-01-31`): 0 observed outcome dates in the
  baseline DB (DB ends 2026-12-15); recorded coverage gap
  `gap_no_observed_outcomes`; never used for tuning; eligible 0.
- `untouched_holdout` (`2027-02-01..2027-03-31`): 0 observed outcome dates;
  recorded coverage gap; `untouchedHoldout=true`, `consumedForTuning=false`;
  eligible 0.
- Six predeclared alternative refit periods recorded; manifest digest
  `cf4a53dd452cb6904b35c392ca74348f25be991156914af62b51945c9d21703b` for the
  audit run.

### 4.5 Remaining blockers / handoff notes

- A12a–b/A13a–b/A16a/A17a corrected source evidence is not yet frozen; shared
  dataset/manifest must be regenerated/frozen after those sources are
  available using `build-corrected-features` and pinned checksums. The draft
  contract fixture is published now for consumers.
- Authoritative historical appearance/team/scoring/schedule evidence is absent
  in the restored DB before `2026-12-16`; the corrected gate reports this
  honestly (zero authoritative eligible rows) rather than inventing timestamps.
- Confirmation and untouched holdout windows have no observed outcomes in the
  restored DB (dates after DB end).
- Pre-existing full-suite failures noted in §3.1 are unrelated to A01b.
- All temporary `/tmp/opencode/a01b-*` directories/files were removed after
  verification; baseline DB SHA256 was re-verified unchanged.
