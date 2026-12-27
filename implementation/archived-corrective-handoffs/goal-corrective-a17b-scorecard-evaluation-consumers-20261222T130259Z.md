# A17b — Scorecard, evaluation and grade consumers

- **Assignment:** corrective goal **A17b** in
  [`plan/corrective-audit/verified-final-and-scoring-evidence.md`](../../../../plan/corrective-audit/verified-final-and-scoring-evidence.md)
  (consumer integration for A17a shared result/scoring-evidence classifier).
- **Report UTC timestamp:** `2026-12-22T13:02:59Z` (`20261222-130259`).
- **Track (only writable area):**
  `/home/aether/Documents/fantasy/fantasy-projections/fantasy_projections/subagent_work/fantasy-projections-track-goal-corrective-a17b-20261221-022627`
- **Frozen baseline (read-only):**
  `/home/aether/Documents/fantasy/fantasy-projections/fantasy_projections/subagent_work/fantasy-projections-baseline-goal-corrective-20261221-022627`
  (`runStamp=20261221-022627`).
  - Baseline DB SHA-256: `28b9d07a1a2c5fe6a1c858c5ba2374b116fd650cbea5a48286b108bc3926a1c7`
    (`77,225,984` bytes; verified unchanged before/after).
  - Main raw DB SHA-256: `9db32d971b175486f56f3b6ee711ff2df8b60e0a9b5e7d18ce0d271f95474a03`
    (verified unchanged).
- **Dependency-integrated patch base:** coordinator merge tree
  `fantasy-projections-track-merge-goal-corrective-20261221-022627` commit
  `22797de1ee8b0731ddec6fbd7615be6858e50e69` (`a10b`; frozen copy captured as
  `/tmp/opencode/a17b-depbase` for apply verification). It already carries the
  completed dependency slices A01a/A01b/A01c, A02a/A03a/A03b, A04a/A04b,
  A05, A06a/A06b, A10a/A10b, A11a/A11b/A11c, A12a/A12b, A13a/A13b/A13c,
  A14a/A14b/A14c, A15, A16a/A16b, A17a, A18a/A18b/A18c, A19a/A19b (including
  `result_evidence.py`, `scoring_line.py`, `ml_scoring_adapters.py`,
  `final_resolution.py`, `history_window.py`, `game_sets.py`,
  `input_retention.py`). The A17b patch contains **only A17b-owned files/hunks**
  relative to that dependency-integrated base (no dependency source,
  `implementation/`, `data/`, `__pycache__/` or artifacts are included).
- **Pinned Python:**
  `/home/aether/Documents/fantasy/fantasy-projections/fantasy_projections/.venv/bin/python`
  with `OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2 NUMEXPR_NUM_THREADS=2`.
- **Unified owned-slice patch:**
  `implementation/goal-corrective-a17b-patch-20261222-130259.diff`
  (4,377 lines, 25 files, SHA-256
  `53e7b286bee858a73ecc4aae42d60bea0b25a06856d61bbaf745cf33d2ed6b07`).
- **Restored-DB probe artifacts (track-only, excluded from patch):**
  `implementation/goal-corrective-a17b-restored-db-probe-20261222-130035Z.py`
  (SHA-256 `1d229fa5e03bdd7bd694b275f335d90bc7354fba7bea648115d3e9c49981fa43`)
  and `implementation/goal-corrective-a17b-restored-db-coverage-20261222-130035Z.json`
  (SHA-256 `0b57194927af0cc167630e27824316f2db6253e59bd2ede87b16de2959fea8e3`).
- **Model activation / scoring changes:** none. Sleeper scoring weights are
  copied verbatim; strict Lock-In `FPTS > scoreToBeat`, official Doubtful/Out
  zero forecasts, Sleeper bonuses/DD/TD, refresh-on-request, scorecard draw
  pruning off by default, temporary-only raw PBP and all experimental
  candidates remain inactive/unchanged. No OpenAPI change was needed (existing
  response schemas accept additive fields; JSON parses and all 28 local `$ref`s
  resolve).

## 1. Scope, changed files and APIs

A17b integrates the shared A17a classifier (`result_evidence.classify_result`,
`map_source_status`, `provisional_summary`, `authoritative_grade`,
`evaluate_beat_threshold`, `classify_transition`) into scorecard, evaluation,
Lock-In helper grading, history/display, retention and ML outcome/cohort/
package validation consumers. It adds a thin consumer adapter
`grading_evidence.py` (no classifier duplication) and consumer tests.

| File | Change / key functions |
| --- | --- |
| `fantasy_projections/grading_evidence.py` (new) | Consumer glue: `classify`, `classify_with_view`, `evidence_summary`, `authoritative_grade`, `provisional_summary`, `evaluate_beat_threshold`, `is_authoritative_played`, `is_provisional_played`, `ml_outcome_classification`, `partition_outcomes`, `transition`. JSON-safe summary uses the same `resultState` / `scoringStatus` / `gradeAvailability` vocabulary as A17a/A18b. |
| `fantasy_projections/scorecard.py` | `_current_result_revision` preserves raw hash/status/source; `_resolve_revision_outcome` classifies every final (missing/pending, unknown/incomplete pending evidence, corrupt unavailable, documented DNP excluded, verified played provisional vs authoritative, posted-total authoritative score, non-finite guard); `_candidate_from_revision` separates provisional diagnostic candidates, pending-evidence exclusions and evidence metadata; `_scan_revisions` / `_scan_report` expose `provisionalSummaryOnly`, `provisionalByReason`, `provisionalRevisions`, `pendingEvidenceExcluded`, `pendingEvidenceByReason`, `gradeAvailabilityCounts`, `unavailableByResultState`; `build_provisional_summary` provides separately labelled diagnostic metrics (`recordType="provisional_historical_summary"`, `authoritative=false`, `diagnosticOnly=true`) and per-revision `provisionalFpts` provenance; `_persist_revision_state` appends audit events for `removed_scoring_provisional` / `provisional_summary_only` / `removed_unknown_evidence` while invalidating stale current grades and preserving prior audit payloads; `_grid_for` includes only authoritative verified-played rows (no provisional/unknown/corrupt/DNP historical scores); `update_scorecard` returns provisional/pending/removal counts; `summarise` exposes provisional summary and per-model counts; `_load_record_bundle_meta` builds the diagnostic summary separately. |
| `fantasy_projections/evaluation.py` | `_evaluation_row` carries evidence fields; `evaluate` separates authoritative candidates from provisional candidates and unknown/corrupt/pending evidence, adds top-level `provisionalSummary` (`authoritative=false`, `diagnosticOnly=true`), `provisionalRevisions`, `provisionalByReason`, `provisionalSummaryOnly`, `pendingEvidenceExcluded/ByReason`, `gradeAvailabilityCounts`, `unavailableByResultState`, per-model `provisionalSummaryOnly`/`provisionalByReason`, and includes provisional-only scoring versions in diagnostic summary without entering authoritative `models`. |
| `fantasy_projections/thresholds.py` | Keeps A15 history-window denominators; adds additive per-row evidence counts + `provisionalWindow` (`recordType="provisional_historical_summary"`, `authoritative=false`) and `appearanceWindow.authoritativeSampleSize/provisionalSampleSize/scoringEvidenceStatus`, plus safe handling of invalid minutes strings for history fallback (no crash / never treated as played). |
| `fantasy_projections/model.py` | Keeps A15 `history_window` evidence entries (`resultState`, `scoringStatus`, `gradeAvailability`, `fptsSource`, `provisionalScore`); adds additive `evidenceCounts` and `provisionalSummary` to `history()` output; safely ignores non-numeric/invalid minutes and documented nonappearance statuses in the legacy weekly/role played list. |
| `fantasy_projections/service.py` | Snapshot `results` entries use shared classification: `resultState`, `gradeAvailability`, `gradeStatus`, `scoringEvidenceStatus`/`scoringEvidenceReason`, `provisionalFpts`, `computedFpts`, `authoritativeFpts`, `provisional`, `authoritative`; unverified discipline results keep `fpts=null` and carry provisional evidence instead of `"scored"`. |
| `fantasy_projections/retention.py` | `_appearance_evidence_state` classifies current finals with shared evidence before expiry protection: missing/unknown/corrupt finals keep draws protected (never coerced to DNP), provisional unverified discipline may expire once compact histogram evidence is retained, authoritative played finals still protect ungraded rows, legacy schema without `known_from` supported; new counters `unknownEvidenceInputsProtected`, `corruptEvidenceInputsProtected`, `gradesRemovedProvisional`, `gradesRemovedUnknownEvidence`, `provisionalSummaries`, `pendingEvidenceInputs`. |
| `fantasy_projections/lock_in.py` | `_classify_appearance` now uses `result_evidence.map_source_status` + finite minutes: only documented nonappearance yields `dnp`, unknown/blank/unrecognized status or missing/zero minutes for played stays `unknown` (fixes `{"min":0,"status":"unrecognized"}` -> DNP bug). Full finalization already uses A18b shared resolver/classifier (verified in tests). |
| `fantasy_projections/form_replay.py` | `_weekly_grade_selected` uses shared classification: only authoritative verified-played rows score; verified DNP is DNP; unverified discipline/unknown/corrupt become ambiguous/pending, never silently scored. |
| `fantasy_projections/ml_features.py` | `build_outcome_record` classifies the original source row (preserves `resultState`/`appearanceEvidence` and `evidenceRecord` for corrupt/unknown contradictions), marks `playedVerified` only for verified played; `score_outcome` requires shared authoritative evidence (verified played + complete required scoring inputs; unverified required discipline/missing minutes/DNP/unknown/corrupt return `None`, malformed counts still raise typed `ScoringLineError`); new `outcome_evidence`, `outcome_evidence_summary`, `outcome_authoritative`, `outcome_provisional`, `outcome_diagnostic_score`, `partition_outcomes`; `build_training_label_snapshot(..., scoring_weights=...)` excludes provisional/unknown/corrupt from authoritative primary labels and exposes separately tagged `provisionalScoringCohort` + counts (zero-discipline configs admit the same unverified rows authoritatively). |
| `fantasy_projections/ml_replay.py` | `freeze_thresholds` scores only authoritative outcomes and reports provisional/excluded counts + diagnostic provisional thresholds; `_classify_outcome(outcome, scoring_weights=...)`, `_membership_for_cases`/`_group_block`/`build_corrected_split_manifest` filter provisional/unknown/corrupt and expose separate `provisionalScoringCohort`; `run_replay` excludes provisional/unknown/corrupt/DNP from authoritative scored metrics, records `outcomeExcludedProvisional/UnverifiedRequiredDiscipline/UnknownIncomplete/CorruptContradictory/VerifiedDnp` and `provisionalDiagnosticCases`, and emits separate `outcomeEvidence`, `provisionalSummary`, `diagnosticCohorts.provisionalScoring` with diagnostic metrics; `_fallback_training_label_snapshot` and `_snapshot_for_cutoff` propagate scoring weights and separate provisional cohort; `RecentEmpiricalBaseline` excludes provisional/unknown/corrupt outcomes from authoritative score pool and retains a diagnostic provisional list; `_frozen_thresholds_from_snapshot` source IDs require authoritative score. |
| `fantasy_projections/ml_ensemble.py` | `_normalize_outcome` classifies outcomes (provisional -> `actual=None`, `provisionalActual` diagnostic, `outcomeAuthoritative=false`, `gradeAvailability=provisional_summary_only`, no invented score); `build_cohort` requires matching evidence state across components, marks unverified cases ineligible with `ineligibleReason="provisional_unverified_discipline"` and retains them in labelled `provisionalSummary`; synthetic fixture builder carries `disciplineVerified` explicit. |
| `fantasy_projections/ml_components.py` | `donor_pool_from_outcomes(..., scoring_weights=None, require_authoritative=False)` attaches shared evidence metadata to donors when weights provided and can exclude non-authoritative donors for authoritative training/real pools while preserving existing diagnostic composer partial-discipline behavior. |
| `fantasy_projections/ml_components_real.py` | `select_chronological_cohort(..., scoring_weights=None)` classifies outcomes with status/box evidence under canonical weights, excludes provisional/unknown/corrupt rows (`provisional_unverified_discipline`, `outcome_evidence_*`) and exposes `meta.provisionalScoringCohort` (authoritative=false, diagnosticOnly=true); `donor_pool_from_training_outcomes` supports optional scoring weights/authoritative filter. |
| `fantasy_projections/ml_direct.py` | Training-array/export target collection checks shared evidence before scoring: provisional unverified discipline excluded with explicit `provisional_unverified_discipline` count, missing minutes preserved as `missing_minutes`, unknown/corrupt excluded by reason, never silently graded. |
| `fantasy_projections/test_grading_consumers.py` (new) | 13 A17b acceptance tests covering verified played + discipline counts, unverified zero/nonzero discipline, zero-discipline weights, exact threshold tie with potential unknown penalty, documented DNP, unknown/blank/invalid/contradictory evidence, late retained+expired scorecard corrections with append-only audit/regrade, scorecard/evaluation/Lock-In/history agreement, ML `score_outcome`/training snapshot/freeze/replay diagnostic cohorts, component/comparison validation, and development cohort coverage. |
| `fantasy_projections/test_projections.py`, `test_ml_replay.py`, `test_ml_direct.py`, `test_ml_scoring_line.py`, `test_ml_scoring_adapters.py`, `test_ml_shooting.py`, `test_ml_minutes.py` | Intentional fixture/expectation alignment with A17a evidence contract: synthetic played rows carry explicit `status="played"` / `disciplineVerified=True`; DNP fixtures use documented `status="dnp"`; A16a/A16b defect-row tests add explicit discipline evidence; missing-minutes non-minute scoring now asserts explicit unavailable (`None`) per A17a verified-played contract. |
| `README.md`, `usage.md` | Additive A17b documentation of shared evidence states, provisional summaries/diagnostic cohorts, zero-discipline behavior and unchanged strict/default behavior. |

## 2. Reproduction before/after (synthetic and restored DB)

Before (frozen baseline behavior reproduced by A17a/A17b probes):

| Input / call | Before (baseline) | After (A17b consumers) |
| --- | --- | --- |
| `lock_in._classify_appearance({"min":0,"status":"unrecognized"})` | `"dnp"` | `"unknown"` (pending, not DNP) |
| Selected weights `tf=-0.5, ff=-1.0`, verified played row with `disciplineVerified=false`, `tf=0/1`, `ff=0/1` | scorecard/evaluation scored `25.1` as current authoritative record; ML `score_outcome` returned numeric | scorecard `recordCount=0`, `provisionalSummaryOnly=1`, `provisionalByReason={"DISCIPLINE_UNVERIFIED_REQUIRED": 1}`, `provisionalSummary.revisions[0].provisionalFpts=25.1`, `authoritativeFpts=null`; evaluation `models=[]`, provisional summary present; history row `gradeAvailability="provisional_summary_only"`, `fptsSource="provisional"`, `provisionalScore=true`; ML `score_outcome=None` |
| Same row under zero-discipline weights (`tf=0, ff=0`) | scored as authoritative | authoritative everywhere (`scorecard_records` written, `playedGames=1`, `score_outcome=26.6`/expected box score) |
| Final `status="unrecognized"/""` with `min=0` | scorecard `excluded_nonappearance` (`min <= 0`), Lock-In DNP | `unknown_incomplete` / pending (`pendingEvidenceByReason`), `pending_unknown_incomplete` in all consumers, never DNP |
| Final `status="dnp", min=32` (contradictory) | treated as DNP/nonappearance by scorecard | `corrupt_contradictory` / `unavailable_corrupt_contradictory` (`NONAPPEARANCE_STATUS_POSITIVE_MINUTES`), Lock-In pending |
| Documented `status="dnp", min=0` | excluded nonappearance | verified DNP / `excluded_verified_nonappearance` everywhere; never scored zero; audit `removed_nonappearance` |
| Late correction played(verified) -> unverified discipline after draw expiry | stale current grade remained / removed without provisional summary | current record removed with audit `removed_scoring_provisional` retaining already-appended grade; `provisionalSummary` built from retained compact histogram; correction back to verified regrades from histogram (`histogramEvaluated=1`) and appends `current`; prior audit rows unchanged |
| ML replay/training with 1 verified + 2 unverified-discipline + DNP/unknown/corrupt outcomes | unverified rows scored in labels/thresholds/holdout | authoritative candidates/thresholds/metrics count only verified played + verified complete (`scoredPlayedCases=1`); `outcomeExcludedProvisional=2`, `provisionalSummary.outcomeCount=2`, separately labelled `diagnosticCohorts.provisionalScoring`; zero-discipline weights score all 3; training snapshot excluded 2 provisional + 1 DNP + 1 unknown + 1 corrupt with explicit counts and `provisionalScoringCohort` |

## 3. Restored-baseline DB coverage (read-only temp copy)

Command (copy hash verified
`28b9d07a1a2c5fe6a1c858c5ba2374b116fd650cbea5a48286b108bc3926a1c7`,
77,225,984 bytes; copy removed after probe):

```sh
cp <baseline>/data/player-projections.sqlite3 /tmp/opencode/a17b-probe/db.sqlite3
PY=/home/aether/Documents/fantasy/fantasy-projections/fantasy_projections/.venv/bin/python
cd <track>
$PY implementation/goal-corrective-a17b-restored-db-probe-20261222-130035Z.py \
  /tmp/opencode/a17b-probe/db.sqlite3 \
  > implementation/goal-corrective-a17b-restored-db-coverage-20261222-130035Z.json
```

Measured coverage (accounting only; **none of the 13,456 rows is declared wrong**,
no scores invented, no writes):

- Tables: `appearances=42,546`; `appearance_revisions=70,010`;
  `team_games=3,224`; `scorecard_inputs=0`, `scorecard_records=0`,
  `scorecard_distribution_evidence=0`, `scorecard_grade_audit=0`,
  `scorecard_grid_evidence=0`, `scorecard_thresholds=0`;
  `lock_in_decisions=0`, `lock_in_decision_results=0`; no
  `final_game_coverage`/`final_player_coverage` tables in the frozen DB.
- Raw statuses/minutes: `played=35,084` (positive minutes), documented
  nonappearance `dnp=5,933`, `dnd=1,080`, `inactive=365`, `nwt=84`
  (7,462 zero-minute rows); missing/blank status = 0; invalid minutes = 0.
- Selected real league weights (`scoringVersion=37f110a6426b573b`, verbatim):
  - `verified_played=35,084`; `verified_dnp=7,462`.
  - authoritative grade eligibility: **21,628** (61.65% of played;
    `disciplineVerified=true`);
  - `provisional_summary_only` (`DISCIPLINE_UNVERIFIED_REQUIRED`):
    **13,456** (38.35% of played; 12,637 zero-filled `tf=ff=0`, 819 nonzero
    unverified discipline rows — retained provisional, not asserted erroneous);
  - unknown/incomplete = 0; corrupt = 0; missing = 0.
- Zero-discipline comparison configuration (`tf=0, ff=0`, all other weights
  identical, `scoringVersion=f1907f28a062d5b8`):
  - authoritative grade eligibility **35,084** (100% of verified played);
    provisional 0; verified DNP excluded 7,462.
- History revisions (`appearance_revisions=70,010`):
  - selected weights: **43,121** authoritative (61.59%), **26,889**
    provisional-only (38.41%);
  - zero-discipline weights: **70,010** authoritative.
- ML outcome coverage (outcomes built from current appearance rows via
  `build_outcome_record`; no persistent ML outcome table exists):
  - selected weights: authoritative scorable **21,628**, provisional
    unverified-discipline **13,456**, verified DNP excluded **7,462**, unknown
    0, corrupt 0, build errors 0;
  - zero-discipline weights: authoritative scorable **35,084**, provisional 0,
    verified DNP excluded 7,462.
- Stored scorecard/Lock-In coverage: 0 saved scorecard inputs/records/grades or
  Lock-In decisions/results in the frozen DB, so there are no historical stored
  grades to regrade. The probe establishes expected future grade availability
  (21,628 authoritative / 13,456 provisional / 7,462 excluded selected weights;
  35,084 authoritative / 7,462 excluded zero-discipline). Synthetic tests
  exercise stored grade/invalidation/regrade paths in temp DBs.
- Source reconciliation: baseline DB has no `player_game_status` or
  `nba_final_box` tables; appearance bodies have no `postedTotal`,
  `statusSource`, `statusRaw` keys (0 rows), and no discipline source table.
  These fields remain explicitly unknown pending A14a source ingestion
  (A14a reports direct remote endpoints returned HTTP 403 in this
  environment); no posted totals or penalties were assumed or fabricated.

## 4. Tests, commands and results

All Python commands used the pinned venv and
`OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2 NUMEXPR_NUM_THREADS=2`
with `TMPDIR=/tmp/opencode PYTHONDONTWRITEBYTECODE=1` from the track root.

- **Compile:** `py_compile` of all 17 changed source modules + 7 changed test
  modules + `grading_evidence.py` + `test_grading_consumers.py` →
  `PY_COMPILE_OK`.
- **A17b acceptance module:**
  `python -m unittest fantasy_projections.test_grading_consumers -v`
  → **Ran 13 tests — OK** (also re-run in a fresh applied-patch copy: 13 OK).
  Covers all audit acceptance cases listed in §1 (verified discipline/bonus
  counts, unverified zero/nonzero discipline, zero discipline weights, exact
  strict threshold tie with potential unknown penalty, documented DNP,
  unknown/blank/invalid minutes, contradictory status/positive minutes,
  retained and expired late corrections with append-only audit/regrade,
  scorecard/evaluation/Lock-In/history agreement, corrected ML labels/holdout
  metrics, separately labeled diagnostic cohorts and coverage comparison).
- **Targeted integrated suites (track/all dependency modules):**
  - `test_ml_features test_ml_replay test_ml_direct test_ml_ensemble
    test_ml_forest test_ml_minutes test_ml_shooting test_ml_counts
    test_ml_components test_ml_components_real test_ml_corrected_dataset
    test_ml_scoring_adapters test_ml_scoring_line` → **261 tests OK** (1 skipped;
    earlier work3 run; updated test_ml_scoring_adapters 11/11 OK after fixture
    alignment).
  - `test_projections test_form_replay test_thresholds test_history_window
    test_grading_consumers test_ml_scoring_adapters test_ml_scoring_line` →
    **233 tests, 231 OK, 1 skipped, 2 pre-existing failures**:
    `test_form_replay.ReplayRunnerTest.test_run_replay_short_circuits_unavailable_holdout_without_fitting`
    (baseline omits `implementation/part-1-task-1-predeclaration-20261219-180746.md`;
    reproduced on untouched baseline/dependency tree) and
    `test_ml_scoring_line.ReplayCanonicalContractTest.test_legacy_artifact_read_only_and_current_versions`
    (reproduced on dependency-integrated base `22797de` before A17b: A16b
    read-only legacy artifact policy vs A16a/A01a legacy rejection assertion).
  - `test_finalization_asof test_revision_store test_input_retention
    test_result_evidence test_game_set_coverage` → **72 tests OK** (1 skipped)
    on the dependency-complete work3 tree after restoring A19a service context
    (the earlier 1 failure was caused by a stale temporary copy, not A17b).
- **Full suite (all 50 `fantasy_projections/test_*.py` modules in track):**
  `Ran 978 tests in 205.535s — 960 OK, 3 failures, 12 errors, 3 skipped`.
  - 3 failures: `test_form_replay.ReplayRunnerTest.test_run_replay_short_circuits_unavailable_holdout_without_fitting`
    (missing `implementation/part-1-task-1-predeclaration-20261219-180746.md`),
    `test_ml_scoring_line.ReplayCanonicalContractTest.test_legacy_artifact_read_only_and_current_versions`
    and `test_feature_revisions.FeatureRevisionTest.test_archive_import_conflict_rolls_back_partial_rows_and_keeps_audit`
    — all three reproduced identically on dependency base `22797de` before A17b.
  - 12 errors: 11 `test_ml_replay_runner` cases fail because the isolated
    track lacks the dependency-only `implementation/fixtures/a06a_portable_replay_bundle/run-manifest.json`
    artifact (the same tests pass on dependency base `22797de` where the
    bundle exists; tracked source is unaffected by A17b), and
    `test_source_coverage.SourceCoverageCacheTest.test_conflicting_revisions_as_of_and_observed_before`
    reproduced identically on dependency base `22797de` (A13b
    feature-revision conflict path).
  - Skipped: 3 optional environment/artifact cases.
  - Re-run in the track after full suite: `test_grading_consumers` +
    `test_ml_scoring_adapters` → 24 tests OK. No A17b-owned test or changed
    consumer module has a failure.
- **Patch apply check:** fresh copy of dependency base `/tmp/opencode/a17b-apply`;
  `git apply --check` and `git apply` of the patch → both exit 0; all 25 files
  byte-identical to track; `test_grading_consumers` 13 OK on applied copy.
- **OpenAPI validation:** `openapi.json` parses (`openapi 3.1.0`, 11 paths,
  31 schemas, 28 local `$ref`s, missing `[]`); A17b did not modify OpenAPI.
- **Fixture integrity:** shared A17a package
  `../fantasy-projections-goal-corrective-shared-20261221-022627/fixtures/a17a`
  `sha256sum -c SHA256SUMS` → both OK; `result_evidence_fixture.json` SHA-256
  `801bbc3a436fbf4cf5cc6e98925dd401c305d6ac1a5125261d4ba9d0d710ae03`.
  A17b introduces no new shared fixture; its test data is synthetic in
  `test_grading_consumers.py` (temp DBs only).
- **Database integrity:** baseline and main DB SHA-256 values unchanged
  (listed at top); temp probe DB and `/tmp/opencode/a17b-*` scratch removed
  after verification.

## 5. Apply order / integration instructions

1. Start from the frozen baseline plus the completed dependency slices in the
   coordinator order (current merge tree commit `22797de` includes A01a/A01b/
   A01c, A02a/A03a/A03b, A04a/A04b, A05, A06a/A06b, A10a/A10b, A11a/A11b/A11c,
   A12a/A12b, A13a/A13b/A13c, A14a/A14b/A14c, A15, A16a/A16b, A17a,
   A18a/A18b/A18c, A19a/A19b). Do **not** copy dependency files from this
   track; its patch is owned-slice only relative to that dependency base.
2. Apply the A17b patch from the repository root (use `git apply` for binary
   safety, though the patch is text-only):
   ```sh
   git apply --check <track>/implementation/goal-corrective-a17b-patch-20261222-130259.diff
   git apply <track>/implementation/goal-corrective-a17b-patch-20261222-130259.diff
   ```
3. Verify with pinned venv/thread caps:
   ```sh
   export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2 NUMEXPR_NUM_THREADS=2
   PY=/home/aether/Documents/fantasy/fantasy-projections/fantasy_projections/.venv/bin/python
   $PY -m py_compile fantasy_projections/grading_evidence.py fantasy_projections/test_grading_consumers.py \
     fantasy_projections/scorecard.py fantasy_projections/evaluation.py fantasy_projections/retention.py \
     fantasy_projections/thresholds.py fantasy_projections/model.py fantasy_projections/lock_in.py \
     fantasy_projections/form_replay.py fantasy_projections/ml_features.py fantasy_projections/ml_replay.py \
     fantasy_projections/ml_ensemble.py fantasy_projections/ml_components.py fantasy_projections/ml_components_real.py \
     fantasy_projections/ml_direct.py fantasy_projections/service.py
   $PY -m unittest fantasy_projections.test_grading_consumers -v
   ```
4. Service/consumer seams:
   - **A17a:** consumed unchanged (`result_evidence.py`); no edits.
   - **A13c/A13a:** retention uses A13a revision/coverage rows and preserves
     protected compact inputs; our retention patch only classifies finals and
     protects unknown/corrupt/pending evidence, preserving A13c default expiry
     off / lossless revocation rules.
   - **A16a/A16b:** `ml_features.score_outcome` remains canonical minute-aware
     scoring for authoritative outcomes; A16b adapter tests updated only at
     synthetic fixture fields (`status`/`disciplineVerified`) to satisfy the
     shared evidence contract; no adapter source changed.
   - **A18b/A18a/A19a/A19b:** Lock-In finalization continues to use
     `final_resolution`; A17b fixes only the legacy `_classify_appearance`
     helper and weekly replay grader; no decision/odds/schema/version change.
   - **A15:** history/window resolver remains the single history source; A17b
     adds only additive provisional/evidence summaries and safe invalid-minute
     handling.
   - **A01b/A01c:** training snapshot/cohort/cutoff behavior preserved;
     `build_training_label_snapshot` now accepts `scoring_weights` and filters
     provisional required discipline while maintaining diagnostic cohorts.
5. Optional reproduction of restored-DB coverage: copy baseline DB to
   `/tmp/opencode/a17b-probe/db.sqlite3`, run the probe script in §3, then
   delete the temp copy; never point the probe at the production/baseline DB.

## 6. Limitations, explicit unknown states and blockers

- No scoring preference was altered; `tf=-0.5` and `ff=-1.0` were preserved
  exactly. The 13,456 selected-weight unverified-discipline rows (12,637
  zero-filled, 819 nonzero counts) are provisional/approximate for authoritative
  grading, not proven erroneous; source reconciliation/posting totals are
  unavailable in the frozen DB and remain explicitly unknown pending A14a
  ingestion.
- No real saved scorecard grades or Lock-In decisions exist in the frozen DB
  (0 rows); synthetic temporary-DB tests cover late corrections, retained
  draws, expired compact histograms, audit preservation and regrade/invalid/
  remove transitions. No production/baseline DB writes were made.
- Real historical revision timestamps remain absent/legacy as documented by
  A01b/A13c/A14a; A17b did not invent timestamps or posted totals.
- No full real-data ML model fitting, calibration/ensemble selection or
  activation was performed; candidate paths remain experimental/inactive.
- Full-suite residual failures are dependency-tree/pre-existing environment
  issues (missing predeclaration file, pre-existing legacy-artifact assertion
  conflict, A13b feature-revision/source-coverage conflict, and absent
  dependency implementation fixture bundle in isolated track); exact counts and
  dependency-base reproductions are recorded in §4. For a clean isolated run
  of dependency-only artifact tests, run the same suite in the dependency
  base/coordinator merge tree; track scope intentionally excludes other tracks'
  `implementation/` artifacts.
