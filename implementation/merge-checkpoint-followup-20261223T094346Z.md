# Follow-up corrective goal — integration checkpoint (F0–F4)

- **Generated (UTC):** 2026-12-23T09:43:46Z (`20261223T094346Z`)
- **Run stamp:** `20261223-041941`
- **Coordinator:** follow-up integration coordinator (`ses_d5df593feffeqxuUbIjSNJ1Fis`)
- **Baseline (read-only):** `fantasy_projections/subagent_work/fantasy-projections-baseline-goal-corrective-b-20261223-041941`
- **Integration copy (write area):** `fantasy_projections/subagent_work/fantasy-projections-track-merge-goal-corrective-20261223-041941`
- **Shared fixture/contract root (read-only package files):** `fantasy_projections/subagent_work/fantasy-projections-goal-corrective-b-shared-20261223-041941`
- **Status:** F0–F4 engineering integration passed; all 10 assignments integrated; full merged suite passes; candidates remain inactive and the released default `quarter-role-closing-6` is unchanged. Real predictive validation and activation remain blocked by missing authoritative evidence (see §8).

## 1. F0 — contract freeze, owners, hashes

- Baseline source manifest `MANIFEST.sha256`: **268/268 OK**, SHA-256 `bf57c1003c029b51d658609d5934ecce53fe219de6a58c76413765d3cc9e49a6`; `BASELINE.json` SHA-256 `2d1720dfb06c6597851e642165bc7d1209626bd1dac4d3268b1287e429fddc72`.
- Baseline DB / pre-run main backup: `f98529d907c76bb13e90ce779d888662f7f18790eb7927477d831fdbcaeefff7` (106,082,304 bytes); main pre-run DB raw SHA-256 `cf735fab082458ae36fab7c4fb4e422d3219eb929bae6722f10d113312b62d31`; durable historical baseline `data/backups/player-projections-main-backup-20261221-022627.sqlite3` SHA-256 `28b9d07a1a2c5fe6a1c858c5ba2374b116fd650cbea5a48286b108bc3926a1c7`.
- Baseline data cutoff `2026-12-15`; primary league `1411448359499075584`; scoring version `37f110a6426b573b`; released default `quarter-role-closing-6`.

| Assignment | Owner session | Track | Report (SHA-256) | Patch (SHA-256) |
| --- | --- | --- | --- | --- |
| B01 | ses_d5edd3160ffdSiFRQCk3WNBldQ | fantasy_projections/subagent_work/fantasy-projections-track-goal-corrective-b01-20261223-041941 | `implementation/goal-corrective-b01-backdated-revisions-20261223-071547.md` (`ad4f66e8e33e…`) | `implementation/goal-corrective-b01-patch-20261223T071547Z.diff` (`730216ff2bf3…`) |
| B02 | ses_d5edd3160ffc9J555Ru427RK7o | fantasy_projections/subagent_work/fantasy-projections-track-goal-corrective-b02-20261223-041941 | `implementation/goal-corrective-b02-final-completion-history-20261223-082822.md` (`f92abecf0088…`) | `implementation/goal-corrective-b02-patch-20261223-082822.diff` (`1178e37207c4…`) |
| B03A | ses_d5edd315fffdNt0M9DeA1jLIfO | fantasy_projections/subagent_work/fantasy-projections-track-goal-corrective-b03a-20261223-041941 | `implementation/goal-corrective-b03a-case-provenance-membership-20261223-081019.md` (`614ce1571b62…`) | `implementation/goal-corrective-b03a-patch-20261223-081019.diff` (`2f7d5ac8df9c…`) |
| B03B | ses_d5edd3156ffdL2sHzKGG1gZ7no | fantasy_projections/subagent_work/fantasy-projections-track-goal-corrective-b03b-20261223-041941 | `implementation/goal-corrective-b03b-origin-universe-20261223-080804.md` (`ce19f3174cdd…`) | `implementation/goal-corrective-b03b-patch-20261223-082245.diff` (`f469a34ed332…`) |
| B04 | ses_d5edd3156ffcE5WKmL2NCfW5pQ | fantasy_projections/subagent_work/fantasy-projections-track-goal-corrective-b04-20261223-041941 | `implementation/goal-corrective-b04-fit-ledger-provenance-20261223-080452.md` (`e46c2d3cc263…`) | `implementation/goal-corrective-b04-patch-20261223-080452.diff` (`c7095eba5964…`) |
| B05 | ses_d5edd3155ffeZt7fpfajtnCSO3 | fantasy_projections/subagent_work/fantasy-projections-track-goal-corrective-b05-20261223-041941 | `implementation/goal-corrective-b05-release-gates-20261223-080645.md` (`9aa7b55afe56…`) | `implementation/goal-corrective-b05-patch-20261223-080645.diff` (`c1a29929bfcd…`) |
| B06 | ses_d5edd3155ffdOY63bIkrJocgYj | fantasy_projections/subagent_work/fantasy-projections-track-goal-corrective-b06-20261223-041941 | `implementation/goal-corrective-b06-decision-evidence-20261223-065214.md` (`357c1736ae34…`) | `implementation/goal-corrective-b06-patch-20261223-065214.diff` (`651d6581e42b…`) |
| B07 | ses_d5edd3155ffcl0usUTdg80G2dV | fantasy_projections/subagent_work/fantasy-projections-track-goal-corrective-b07-20261223-041941 | `implementation/goal-corrective-b07-historical-finalization-idempotence-20261223-071354.md` (`56ccdb64cd88…`) | `implementation/goal-corrective-b07-patch-20261223-071354.diff` (`e6cccc243782…`) |
| B08 | ses_d5edd3154ffeduZeL9197wq7Di | fantasy_projections/subagent_work/fantasy-projections-track-goal-corrective-b08-20261223-041941 | `implementation/goal-corrective-b08-injury-history-disposition-20261223T065135Z.md` (`40f4632b031b…`) | `implementation/goal-corrective-b08-patch-20261223T065135Z.diff` (`9ae27900ecbb…`) |
| B09 | ses_d5edd3154ffdR9I1zhrkNrwfhL | fantasy_projections/subagent_work/fantasy-projections-track-goal-corrective-b09-20261223-041941 | `implementation/goal-corrective-b09-portable-fixtures-20261223-054233.md` (`0f21ebbddf9d…`) | `implementation/goal-corrective-b09-patch-20261223-054233.diff` (`2d2187c849d3…`) |

- B04 focused `ml_ensemble.py` reconciliation patch: `implementation/goal-corrective-b04-ml_ensemble-focused-20261223-080452.diff` (`33030e31ad9d4bfae3c6118a0ddaed3c8dcacb7f17325252577151045fbeb7f9`).
- Full handoff patch/report hashes are recorded in `implementation/followup-integration-evidence-20261223T094346Z/handoff-hashes.txt` and the merge log JSON.

### Frozen contract/version choices

| Area | Versions / contracts |
| --- | --- |
| B01 | `a13a-revision-store-1` provenance/interval contract; no new migration; verified / legacy_uncertain / unavailable statuses |
| B02 | `b02-final-coverage-history-2`, schema v2 `b02_final_coverage_history`, resolver `b02-final-resolution-2` |
| B03a | `b03a-case-provenance-binding-1`, `pit-ml-input-provenance-1`, `origin-only-case-universe-1`, `pit-ml-case-manifest-1` |
| B03b | `origin-universe-1`, `pit-ml-outcome-attachment-1`, `pit-ml-feature-dataset-2` / `pit-ml-features-2` (feature-columns SHA-256 `f4c64fb0…7246d`), corrected split/predeclaration/replay **v3** (`pit-ml-split-manifest-3`, `pit-ml-predeclaration-3`, `pit-ml-replay-3`) after B05 |
| B04 | `a10b-fit-consumed-input-ledger-1`, `a10b-fit-input-ledger-contract-1`, `a10b-fit-artifact-binding-1` |
| B05 | `part2-task8-release-gate-policy-b05-1`, frozen criteria SHA-256 `8a99172c…51e7e`, ensemble **-3** versions, membership declaration `pit-ml-membership-declaration-3`, case-manifest binding `pit-ml-case-manifest-binding-3`, A10b pipeline `part2-task8-ensemble-a10b-pipeline-2`/run manifest `a10b-ensemble-run-manifest-2`; frozen grid `[10.6,16.5,19.95,22.35]`, 2,000 bootstrap replicates, seed `20261220`, ≥320 draws |
| B06 | `lock-in-evidence-record-2`, `lock-in-evidence-verification-2`, `lock-in-decision-evidence-2`, `lock-in-prospective-eligibility-2`, `a18c-prospective-sample-2`, schema v3; supported channels `sleeper_official_export`, `trusted_retained_artifact` |
| B07 | `b07-result-idempotency-1`, `b07-result-audit-1`, result schema v1 (5 additive result columns + partial unique identity index + append-only audit table) |
| B08 | `b08-injury-history-disposition-1` (accepted/duplicate/conflict/future_rejected/unavailable/transient_failure/explicit_error) |
| B09 | `FANTASY_PROJECTIONS_BASELINE_DB` override + durable project-relative backup `data/backups/player-projections-main-backup-20261221-022627.sqlite3` |

## 2. Applied patches, shared-file reconciliation and omitted hunks

### 1. B01 — implementation/goal-corrective-b01-patch-20261223T071547Z.diff

- **Apply result:** clean (7 files).
- **Files:** `revision_store.py`, `service.py`, `final_coverage.py`, `test_revision_store.py`, `test_final_coverage.py`, `test_periods.py`, `test_replay_origin.py`.
- **Resolution:** No rejects. Time-ordered revision intervals and observed-time predecessor reconciliation kept; no new migration (a13a_revision_store_v1 existing).

### 2. B02 — implementation/goal-corrective-b02-patch-20261223-082822.diff

- **Apply result:** clean with fuzz on final_coverage.py contexts shifted by B01; no rejects.
- **Files:** `final_coverage.py`, `final_resolution.py`, `history_window.py`, `model.py`, `thresholds.py`, `test_final_coverage.py`, `test_finalization_asof.py`, `test_history_window.py`.
- **Resolution:** Verified B01 reconcile_row/apply_official_final provenance behavior retained inside B02 v2 revision writers/resolver; 148 B01+B02 foundation tests passed.

### 3. B06 — implementation/goal-corrective-b06-patch-20261223-065214.diff

- **Apply result:** clean (10 files).
- **Files:** `lock_in.py`, `lock_in_migrations.py`, `prospective_sample.py`, `form_replay.py`, `readiness.py`, `__main__.py`, `openapi.json`, `test_lock_in_evidence.py`, `test_prospective_sample.py`, `test_finalization_asof.py`.
- **Resolution:** Evidence schema v3/verification contract integrated; B02 additions in test_finalization_asof retained alongside B06 provider-export fixtures.

### 4. B08 — implementation/goal-corrective-b08-patch-20261223T065135Z.diff

- **Apply result:** clean (injury-only service hunks offset after B01; no rejects).
- **Files:** `injury_report_history.py`, `service.py`, `import_integrity.py`, `openapi.json`, `test_injury_report_history.py`.
- **Resolution:** B01 appearance/revision hunks in service.py preserved; B06 openapi additions in distinct sections preserved.

### 5. B09 — implementation/goal-corrective-b09-patch-20261223-054233.diff

- **Apply result:** clean (4 files).
- **Files:** `test_injury_report_history.py`, `test_ml_scoring_line.py`, `README.md`, `usage.md`.
- **Resolution:** B08 disposition tests and B09 durable baseline resolver both retained; three real fixture tests execute and pass with the durable baseline path (FANTASY_PROJECTIONS_BASELINE_DB override in integration layout).

### 6. B03A — implementation/goal-corrective-b03a-patch-20261223-081019.diff

- **Apply result:** clean (17 files).
- **Files:** `ml_features.py`, `ml_replay.py`, `ml_ensemble_evidence.py`, `ml_ensemble_a10b.py`, `ml_minutes_oof.py`, `ml_counts_oof.py`, `ml_shooting.py`, `fixtures/a09c/synthetic_fold_contract.json`, `fixtures/pit_revision/test_contract.py`, `fixtures/pit_revision/SHA256SUMS`, `7 test modules`.
- **Resolution:** Canonical provenance recomputation/universe validation/real package binding preserved through B03b/B04/B05/B07 merges.

### 7. B03B — implementation/goal-corrective-b03b-patch-20261223-082245.diff

- **Apply result:** 5 files; 2 rejects in ml_features.py (redundant provenance hunk additions).
- **Files:** `__main__.py`, `ml_features.py`, `ml_replay.py`, `test_ml_origin_universe.py`, `fixtures/goal_corrective_b03b/origin_universe_fixture.json`.
- **Resolution:** Omitted B03b rejected hunks in make/build_case_input_provenance that duplicated B03a's additive requiredInputSources/optionalMissingSources fields (B03a implementation already emitted both, verified by integration tests).
- **Resolution:** Deduplicated duplicate canonical-manifest helper definitions (CANONICAL_CASE_MANIFEST_VERSION, CASE_MANIFEST_OUTCOME_FIELDS, corrected_split_for_day, _case_manifest_outcome_snapshot, _case_manifest_primary_membership, build_canonical_case_manifest): kept B03b's extended producer builder (datasetMode/originUniverseReport/pregameOpportunityMembership/selectionLimitations) with B03a's canonical provenance validation helpers and stricter discipline-aware primary membership; retained canonical_case_provenance.
- **Resolution:** B03b full origin-universe manifest non-primary null-outcome rows remain allowed by B03a's real case validator; B03a exported-package binding accepts the observed-outcome subset while preserving full frozen pregame membership.
- **Resolution:** Renamed B03a/B03b dict-returning fold helper to canonical_fold_spec_for_day after B05 introduced the gate helper canonical_fold_for_day returning integer fold numbers; updated B03a validator and B03b builder callers.

### 8. B04 — implementation/goal-corrective-b04-patch-20261223-080452.diff

- **Apply result:** all ml_ensemble_a10b/ml_ensemble hunks applied; 2 rejects in ml_ensemble_evidence.py and 1 rejected test hunk reconciled manually.
- **Files:** `ml_ensemble_fit_ledger.py`, `ml_ensemble_a10b.py`, `ml_ensemble_evidence.py`, `ml_ensemble.py`, `test_ml_ensemble_fit_ledger.py`, `test_ml_ensemble_evidence.py`.
- **Resolution:** Added B04 rejected helper functions package_synthetic_markers and _ledger_case_map_for_validation plus _validate_component_fit_evidence return fields (manifest summaries, max input availability, authoritative, inputs).
- **Resolution:** Kept B03a canonical package binding in real path; adapted _ledger_case_map_for_validation to compare against B03a canonical bound provenance/universe (fixes input_provenance_digest_mismatch when package artifacts are revalidated).
- **Resolution:** Aligned B03a synthetic marker check with B04 marker policy (removed generic sourceVersions-dict key and weights/calibration evidenceKind false positives); B03a test contract package provenance renamed to real-shaped observations and uses 320 draws/2000 bootstrap for B05 compatibility.
- **Resolution:** B04 consumed-input ledger, deterministic hashes, per-fold lambda scale and authoritative fit/calibration validation retained; B05 gate policy composed on top.

### 9. B07 — implementation/goal-corrective-b07-patch-20261223-071354.diff

- **Apply result:** 2 rejects in lock_in_migrations.py and 1 reject in lock_in.py imports reconciled manually.
- **Files:** `lock_in.py`, `lock_in_migrations.py`, `__main__.py`, `retention.py`, `test_b07_finalization_idempotence.py`.
- **Resolution:** Merged B07 imports (time, timedelta), result constants and result audit schema/ensure_result_schema into B06 schema v3 lock_in_migrations.py; kept SCHEMA_VERSION=3 and B06 evidence migration plus B07 resultSchemaVersion=1/result columns/audit return metadata.
- **Resolution:** migrate() calls ensure_result_schema(db) before evidence migration; repeated migrations are idempotent and B06/B07 test suites pass (62 lock-in tests).
- **Resolution:** B07 canonical result identity excludes B02 availability interval-end metadata and B06 verification disposition is preserved.

### 10. B05 — implementation/goal-corrective-b05-patch-20261223-080645.diff

- **Apply result:** most hunks applied cleanly; 6 rejects in ml_ensemble_a10b.py and 1 comment-only reject in ml_ensemble_evidence.py reconciled manually.
- **Files:** `ml_features.py`, `ml_replay.py`, `ml_ensemble.py`, `ml_ensemble_a10b.py`, `ml_ensemble_evidence.py`, `ml_direct_oof.py`, `ml_forest_oof.py`, `ml_minutes_oof.py`, `ml_shooting.py`, `ml_components_a09d.py`, `replay_origin.py`, `fixtures/pit_revision/contract.json`, `fixtures/pit_revision/SHA256SUMS`, `6 test modules`, `test_ml_release_gates_b05.py`.
- **Resolution:** ml_replay.py builder merges B03b producer fields (datasetMode/originUniverse/companionManifests) with B05 v3 membershipDeclaration/predeclarationSha256/frozen gate-policy/historical declarations and corrected development diagnostic subset.
- **Resolution:** Resolved canonical_fold_for_day duplicate: B05 integer helper kept for membership/gate code; B03a/B03b dict helper renamed canonical_fold_spec_for_day.
- **Resolution:** B05 gate validator integrated into the B03a real-binding path after exported-package/record binding, validating the full canonical case-manifest membership (so B03b non-primary null-outcome rows stay frozen without forcing them into exported packages); real split summaries expose predeclaration/gate/membership fields.
- **Resolution:** ml_ensemble_a10b.py rejects reconciled by preserving B04 consumed-input ledger/build_calibration ledger implementation while adding B05 frozen real gate parameters, draw/bootstrap/seed/grid/lambda enforcement, split/predeclaration binding, authoritative fit/calibration checks, weekly Lock-In evidence requirements and gate metadata fields (calibration identity/return gate policy/version fields added).
- **Resolution:** Kept B04 lambda_scale_by_fold in ml_ensemble.py while applying all B05 frozen gate policy/version checks.
- **Resolution:** validate_block_membership allows an empty planned real block with an explicitly declared empty membershipEntries list (so real pipeline returns pending missing confirmation/holdout instead of raising); populated blocks still require immutable non-empty membership entries.
- **Resolution:** Adapted integration-only test fixtures: B04 ledger fixture uses 320 draws/2000 bootstrap and frozen threshold provenance fields; B03a contract package uses real-shaped observations/anchor provenance; B05 duplicate-case test message now includes authoritative in B04 synthetic conflict text; all focused suites pass.

### Summary of reconciled shared-file conflicts

- **`final_coverage.py` (B01→B02):** B01 `reconcile_row`/`apply_official_final` provenance hooks preserved inside B02 v2 interval writers/resolver; no overlapping schema; B02 migration adds new tables only.
- **`service.py` (B01→B08):** injury-only B08 helpers/refresh block kept alongside B01 appearance/revision writers; no appearance/revision/final-coverage logic altered by B08.
- **`test_finalization_asof.py` (B02+B06), `test_injury_report_history.py` (B08+B09), `openapi.json` (B06+B08):** additive test/doc sections merged; all tests pass.
- **`ml_features.py` / `ml_replay.py` (B03a+B03b+B05):** B03a canonical provenance/validation, B03b origin-universe producer/CLI + inclusive null-outcome case manifest, and B05 v3 membership declaration/predeclaration/gate policy + `validate_corrected_split_manifest` coexist. Duplicate canonical manifest definitions were removed; B03b producer builder is authoritative for canonical case manifests with B03a's canonical validation helpers; `canonical_fold_for_day` (integer for B05 gates) and `canonical_fold_spec_for_day` (dict spec for B03a/B03b manifest validators) are separate helpers.
- **`ml_ensemble.py` / `ml_ensemble_evidence.py` / `ml_ensemble_a10b.py` (B03a+B04+B05):** B03a exact split/case membership/provenance binding executes before fit/evaluation; B04 consumed-input ledger and deterministic artifact binding remain authoritative for real fits/calibration; B05 frozen real gate policy/version/activation criteria, weekly Lock-In requirement and v3 split/predeclaration binding execute on top. Real package validation validates the full canonical case manifest (including B03b non-primary null-outcome rows) while exported packages may contain the observed-outcome subset recorded by the outcome attachment manifest.
- **`lock_in.py` / `lock_in_migrations.py` (B02+B06+B07):** B06 schema v3 + conservative evidence reclassification and B07 result identity/idempotency/audit columns/index/table merged into one idempotent `migrate()`; B02 historical completion resolver consumed as-of; `SCHEMA_VERSION=3`, `RESULT_SCHEMA_VERSION=1`. No rows rewritten/deleted; legacy duplicate audit preserves rows.
- **Contract versions:** B03a references to v2 split/predeclaration and B03b's v2 manifest producer were updated to the B05 v3 contract (`pit-ml-split-manifest-3` / `pit-ml-predeclaration-3` / `pit-ml-replay-3`); old v2/legacy split manifests are rejected as active artifacts while historical Oct 1–Nov 30 declarations remain readable.

## 3. F1/F3 — database migration evidence

- Fresh restored baseline DB copy: `/tmp/opencode/fup-int-20261223T083728Z/db/player-projections.sqlite3` (SHA-256 `f98529d907c76bb13e90ce779d888662f7f18790eb7927477d831fdbcaeefff7`).
- Command: normal `service.connect(copy)` migration path twice, plus direct `final_coverage.migrate(db)` and `lock_in_migrations.migrate(db)` repeats; see `implementation/followup-integration-evidence-20261223T094346Z/db-migration.log`.
- **Result:** `PRAGMA integrity_check = ok`, `foreign_key_check` rows = 0; 42,546 appearances, 70,010 appearance revisions, 10 snapshots, 11 inputs, 3,224 team games preserved byte-for-byte (ordered-row hashes unchanged); all Lock-In/evidence/scorecard/final-coverage/closing tables remain 0 rows.
- **Applied migrations:** B02 `b02_final_coverage_history` v2 added `final_game_coverage_revisions`, `final_player_coverage_revisions`, `final_coverage_conflicts` (+2 indexes); B06/B07 Lock-In schema v3/result schema 1 added 5 result columns (`finalization_cutoff`, `result_identity`, `result_mode`, `cutoff_source`, `result_revision`), partial unique identity index, and `lock_in_decision_result_audit`; existing B06 evidence columns preserved.
- **Idempotency:** second `service.connect`, repeated direct `final_coverage.migrate` (`applied: false`) and repeated `lock_in_migrations.migrate` returned identical metadata/schema with unchanged migration ledger counts and all row hashes.
- **Main and baseline DB untouched:** main DB SHA-256 remains `cf735fab…62d31`; baseline/pre-run backup remains `f98529d9…fff7`; integration `data` symlink still targets the read-only baseline data directory.

## 4. Reproductions through integrated normal entry points

All state-changing probes used temporary SQLite databases under `/tmp/opencode/fup-int-20261223T083728Z/`; logs are preserved under `implementation/followup-integration-evidence-20261223T094346Z/`.

- **B01 (`acceptance-repro.log`):** Dec 13 19-point verified/starter row saved at T3, verified backdated Dec 12 17-point row saved at T2 (`backdated=1, corrected=0`). Resolve at T2: `pts=17, fgm=6, disciplineVerified=false, starterPresent=false, quarterPresent=false, closingPresent=false, provenanceStatus=verified`, interval `[T2,T3)`; T3 unchanged `pts=19, disciplineVerified=true, starter=true`, current. New game/player identical coherent row saved T3 then verified backdated T2: `backdated=1`, resolve T2 `available` interval `[T2,T3)`. History API/interval tests in `test_revision_store` pass.
- **B02 (`acceptance-repro.log` + `test_final_coverage`):** Dec 2 official final applied; Dec 1 cutoff blocks (`verified_completion_not_yet_observed`); Dec 3 cutoff unblocked with `finalKnownFrom=2026-12-02T12:00:00+00:00`; Dec 4 identical re-fetch `rechecked=1, corrections=0`, revision and `finalKnownFrom` unchanged, Dec 3 `stateRevision` unchanged; Dec 5 played→DNP correction `corrections=1`, Dec 6 resolves `finalKnownFrom=2026-12-05T12:00:00+00:00`, player status `dnp`, different state revision, while Dec 3 remains original evidence (never zero grade).
- **B03a (`acceptance-repro.log` + `test_ml_corrected_dataset`/`test_ml_ensemble_evidence`):** date-only provenance from `make_case_input_provenance` with only aggregate `authoritative=True` edited is classified `rejected_inconsistent_provenance` (`authoritative=false`, reasons `inconsistent_authoritative_flag`, `inconsistent_cohort_tag`, `inconsistent_diagnostic_only_flag`); duplicate canonical case manifest row rejected with `case_manifest_duplicate_case`; case with `forecastOpportunity=false`/`authoritativeActivationEligible=false` rejected `case_universe_ineligible`; tampered source observations/outcome revision/provenance/membership tests pass.
- **B03b (`acceptance-repro.log`, `b03b-saved-db-probe.log`, `test_ml_origin_universe`):** fixture CLI `ml build-corrected-features` produced `datasetMode=origin_universe`, `authoritativeCaseCount=24`, `diagnosticCaseCount=0`; removing target outcome rows left `pregameOpportunityMembership` entries/caseId hashes/membership hash identical while attachment counts changed (missing 9, played 2, paired cases 5; outcome-dependent membership only). Reordering/correcting outcomes similarly preserves membership; retrospective mode explicit diagnostic non-authoritative. On a fresh restored baseline copy, strict CLI (`--start 2026-12-15 --end 2026-12-15 --league 1411448359499075584 --season 2027`) produced 0 cases, 0 authoritative cases, `originUniverseAuthoritative=false`, 3/3 origins `diagnostic_retrospective_schedule_non_authoritative` (`ORIGIN_SCHEDULE_NON_AUTHORITATIVE`, `SCHEDULE_AFTER_ORIGIN_PROVISIONAL`).
- **B04 (`acceptance-repro.log`, `b07-b08-b04-b05-repro.log`):** real-labeled synthetic package rejected before fit by pipeline (`synthetic_real_evidence_conflict`), CLI `ml ensemble-fit --evidence-kind real --bootstrap-replicates 2000` returned exit 1 with `synthetic_real_evidence_conflict`, and direct earlier-fold fitter raised `FitLedgerError(synthetic_real_evidence_conflict)`; derived-bound/equality-at-origin/wrong-case/mutated-hash refusal tests pass; valid authoritative synthetic-contract ledger with 320 draws/2000 bootstrap succeeds with authoritative weights/calibration and `activationAllowed=false`.
- **B05 (`b07-b08-b04-b05-repro.log`, `test_ml_release_gates_b05` 17 tests):** corrected boundaries: Nov 30/Dec 1/Dec 15 → development, Dec 16/Jan 31 → confirmation, Feb 1/Mar 31 → untouched_holdout, Apr 1 → outside_contract; historical Oct 1–Nov 30 preserved; Dec 1 case accepted in corrected development; 7-week development fails, Dec extension yields 8+ weeks; draw 1/319, bootstrap 1, wrong seed, wrong grid, weakened tolerances, lambda changes, diagnostic options for real, synthetic promotion, `requireSavedWeeklyLockIn=false`/omitted bypass and unverified/manual/legacy/partial weekly events are rejected; verified events pass candidate-only gate while default remains unchanged.
- **B06 (`acceptance-repro.log`, `test_lock_in_evidence`/`test_prospective_sample`):** `evidence_payload(sourceEvidenceId='unverified-manual-claim', detail=None)` imported at Dec 20 12:05 yields `verified=false`, `verificationStatus=self_reported_unverified`, `verificationMethod=claim_only_declaration`, blockers `[NO_BACKING_ARTIFACT]`; linked decision recorded at 12:10 is `evidenceClass=retrospective_local`, `authoritativeVerified=false`, `authoritativeProspectiveEligible=false`, blockers `[NOT_CONTEMPORANEOUS, RECORDED_AT_OR_AFTER_RELEVANT_CUTOFF]`; verified provider/retained artifact paths and conservative legacy migration tests pass.
- **B07 (`b07-b08-b04-b05-repro.log`):** historical finalize after Dec 13 correction: Dec 12 20-point grade then Dec 13 25-point correction; repeated Dec 12 finalize returns original 20-point result with `appended=false`/`persisted=true`/read-only mode (no duplicate rows, true execution timestamps); current Dec 13 grade remains latest; as-of Dec 12/Dec 13 resolution differs; legacy duplicate audit preserves original rows; concurrency/retry/CLI/API tests pass.
- **B08 (`b07-b08-b04-b05-repro.log`, `test_injury_report_history`):** forced `history.ingest_edition` `RuntimeError('fixture persistence failure')` yields `sources.injuries.status=ok`, `historyDisposition=transient_failure`, `failureClass=persistence_failure`, `retryable=true`, `historicalEvidenceVerified=false`, `durableEditions=0`, zero edition rows, valid live Out row still gates forecast (`official_status_zero`, zero projected FPTS); retry stores canonical edition at retry observation time without backfilling earlier origin; conflict/duplicate/future/rollback/clearing tests pass.
- **B09 (`b09-real-tests.log`):** with `FANTASY_PROJECTIONS_BASELINE_DB=/home/aether/Documents/fantasy/fantasy-projections/data/backups/player-projections-main-backup-20261221-022627.sqlite3` (durable backup hash unchanged), the three real tests `test_restored_baseline_copy_migration_twice_and_historical_reads`, `test_real_report_parser_counts_and_latest_injuries_opt_in`, `test_optional_real_a11b_adapter_payload_dedupes_live_parse` all executed and passed (3/3 OK, no skips); full `test_injury_report_history` + `test_ml_scoring_line` ran 51 tests OK (1 pre-existing optional stale artifact skip). Integration `implementation/` copy made owner-writable to remove track-only read-only fixture copy permission errors.

## 5. Test and static verification summary

- **Full merged suite:** `1180` tests in `394.318` s — **OK** (skipped=2); log `implementation/followup-integration-evidence-20261223T094346Z/full-suite.log`. All `fantasy_projections/test_*.py` modules plus `fixtures.pit_revision.test_contract` and `fixtures.pit_cutoff.test_contract`; includes the 3 real retained-fixture tests with durable baseline override.
- **Affected ML/OOF broad suite:** 283 tests, 141.285 s — OK (skipped=1, pre-existing optional stale `pit-ml-features-1` real-head artifact check).
- **Focused ensemble/gate suite:** 88 tests — OK (B05 release gates 17, B04 fit ledger 10, B03a/b evidence/a10b/ensemble).
- **Lock-in/evidence/migration tests:** 62 tests — OK (B07+B06+B02+B01 integration).
- **Static validation:** Python compile check passed for 138 modules; 54 JSON files parsed strictly; `openapi.json` valid OpenAPI 3.1.0 with 11 paths and additive B06/B08 evidence/diagnostic documentation; `fixtures/pit_revision/SHA256SUMS` 4/4 OK.
- **Defaults/constraints:** `model.VERSION=quarter-role-closing-6`; strict Lock-In `FPTS > scoreToBeat` (`ties do not count as a beat`); official Doubtful/Out zero; Sleeper bonuses; refresh-on-request; pruning off by default; raw PBP temporary-only; no auto fit on reads; `activationAllowed=false`; all experimental candidates inactive. Covered by the full suite tests `test_league_scoring_and_stacked_bonus`, `test_doubtful_excluded_even_against_negative_score`, `test_validate_line_rejects_invalid_and_scores_bonuses`, `test_retention_is_off_by_default_and_resolves_explicit_windows`, `test_lock_in_pending_dnp_strict_ties_and_append_only_supersession` and existing refresh/read tests.

## 6. Durable copies, manifests and published artifacts

- Copied 21 assignment deliverables into integration `implementation/` with exact names: 10 reports, 10 patches, and B04 focused diff (verified byte-identical to sources; originals left untouched).
- Copied shared `contract/`, `fixtures/` and `manifest/` into `implementation/goal-corrective-b-shared-20261223-041941/` (85 files copied + generated `SHA256SUMS` with 83 verified entries; byte-identical to shared originals).
- Existing integration `implementation/` files preserved: 146 baseline files, 0 changed, 0 missing; new files are additive (107 files incl. copied docs/shared package before publication artifacts).
- Final source manifest: `implementation/integration-source-manifest-followup-20261223T094346Z.json` (`0ee42c8f677af2da9cfcc58c8bf0282730365be7d762d62fe812104c1b7f7a6e`), sidecar `implementation/integration-source-manifest-followup-20261223T094346Z.json.sha256` (`0ee42c8f677af2da9cfcc58c8bf0282730365be7d762d62fe812104c1b7f7a6e  integration-source-manifest-followup-20261223T094346Z.json`)
- Merge log JSON: `implementation/merge-log-followup-20261223T094346Z.json` (`ae7fe50db8a29976e380a958885f7bf0753f5a32848ad09e1704a0e3a4cabafd`).
- Evidence bundle: `implementation/followup-integration-evidence-20261223T094346Z/` (logs/scripts/summary JSONs listed inside).
- Handoff JSON + SHA-256: `implementation/followup-integration-handoff-20261223T094346Z.json` + sidecar `implementation/followup-integration-handoff-20261223T094346Z.json.sha256`.
- Integration source tree hash: `94bc02b1afc67f5cac4a7fd79883c54c744131bd6c9d378b2e58eefe8435782c` over 238 files; support tree hash `f9606b8f3656c7d9e798271c0d5ceda2e815bdd787840aff1fb075a0ab54771d` over 268 files.

## 7. Checkpoint status

| Checkpoint | Status | Evidence |
| --- | --- | --- |
| F0 — contract freeze | PASS | Owners/patches/contracts hashes recorded; baseline manifest 268/268 and DB hashes verified; shared fixtures/contracts copied; versions frozen. |
| F1 — state/evidence foundations | PASS | B01/B02/B06/B08/B09 applied and reconciled; fresh restored DB migrations idempotent/integrity OK/rows preserved; B01/B02/B06/B08/B09 reproductions and B09 real tests pass. |
| F2 — ML case foundation | PASS | B03a/B03b deduped/reconciled; normal CLI origin-universe 24 authoritative cases, outcome-mutation membership invariance, tampered provenance/manifest rejection, saved DB 0 authoritative cases; B03 tests pass. |
| F3 — downstream corrections | PASS | B04 ledger + B05 v3 gates/weekly evidence + B06/B07 finalization merged; 88 focused ensemble/gate tests and 62 lock-in tests pass; no false activation. |
| F4 — integrated review/main handoff | PASS (engineering) | 1180 merged tests OK (skipped=2); full acceptance reproductions recorded; defaults preserved; durable docs/manifests/handoff published; cleanup targets prepared. Real-evidence blockers remain for reviewer, and main merge/cleanup is the next step. |

## 8. Remaining real-evidence blockers (unchanged; candidates inactive)

- No authoritative frozen corrected origin-universe dataset/case manifest or historical origin schedule/roster revisions (schedule_revisions=0, matchup_week_boundaries=0, team_game_revisions=0); saved-DB strict origin-universe build yields 0 authoritative cases.
- No genuine earlier-fold 1-4 matched OOF/component exports for direct/forest/head/composed models and no genuine A03a/A03b released comparator package or usable rescoreable baseline comparator box; legacy head artifacts rejected; real ensemble fit/calibration fails closed without authoritative B04 consumed-input ledgers.
- No saved scorecard records, prospective Lock-In decisions, or independently verified contemporaneous Lock-In events; no future untouched confirmation (2026-12-16..2027-01-31) or untouched holdout (2027-02-01..2027-03-31) outcomes; real development cohort remains 1,268 cases over 7 weeks below the 8-week minimum.
- No closing evidence (0 rows; CLOSING_HISTORY_UNAVAILABLE), no verified Sleeper matchup calendar (0 verified boundaries), no advanced/opportunity/report-edition history coverage, no final-game/player coverage rows, and verified discipline/posting evidence remains incomplete (13,456 provisional-summary-only scored rows).
- All experimental candidates remain inactive; released default quarter-role-closing-6 remains active; no activation or real comparison claim is made.

No candidate may be activated while its required evidence or gates are missing; this engineering integration makes no real predictive performance or activation claim. Historical/future thresholds remain frozen and may only be revised by a new reviewer predeclaration recorded before opening untouched outcomes.

## 9. Cleanup target list and handoff to main merge/cleanup

Assignment tracks, baseline/shared/integration copies and state file were **not removed** by the coordinator per instructions. The main-merge/cleanup step should archive/copy the published docs/manifests into main `implementation/`, update the legacy roadmap, then remove these redundant temporary paths (pre-cleanup sizes):

| Target | Size (pre-cleanup) |
| --- | --- |
| `fantasy_projections/subagent_work/fantasy-projections-track-goal-corrective-b01-20261223-041941` | 21M |
| `fantasy_projections/subagent_work/fantasy-projections-track-goal-corrective-b02-20261223-041941` | 36M |
| `fantasy_projections/subagent_work/fantasy-projections-track-goal-corrective-b03a-20261223-041941` | 36M |
| `fantasy_projections/subagent_work/fantasy-projections-track-goal-corrective-b03b-20261223-041941` | 21M |
| `fantasy_projections/subagent_work/fantasy-projections-track-goal-corrective-b04-20261223-041941` | 37M |
| `fantasy_projections/subagent_work/fantasy-projections-track-goal-corrective-b05-20261223-041941` | 36M |
| `fantasy_projections/subagent_work/fantasy-projections-track-goal-corrective-b06-20261223-041941` | 21M |
| `fantasy_projections/subagent_work/fantasy-projections-track-goal-corrective-b07-20261223-041941` | 36M |
| `fantasy_projections/subagent_work/fantasy-projections-track-goal-corrective-b08-20261223-041941` | 21M |
| `fantasy_projections/subagent_work/fantasy-projections-track-goal-corrective-b09-20261223-041941` | 21M |
| `fantasy_projections/subagent_work/fantasy-projections-baseline-goal-corrective-b-20261223-041941` | 122M, read-only frozen baseline; after main merge/archive |
| `fantasy_projections/subagent_work/fantasy-projections-goal-corrective-b-shared-20261223-041941` | 4.3M; durable copies published in integration implementation and to be merged/archived |
| `fantasy_projections/subagent_work/fantasy-projections-track-merge-goal-corrective-20261223-041941` | integration copy, after durable merge/publication |
| `fantasy_projections/subagent_work/fantasy-projections-merge-goal-corrective-b-20261223-041941-state.json` | 8K |
| `/tmp/opencode/fup-int-20261223T083728Z` | temporary DB/logs/git, ~700M tmpfs |

**Retain:**
- data/backups/player-projections-main-backup-20261223-041941.sqlite3 (sha256 f98529d9...fff7 pre-run baseline copy)
- data/backups/player-projections-main-backup-20261221-022627.sqlite3 (sha256 28b9d07a...a1c7 durable historical baseline required by real tests)
- implementation/ archived-corrective-handoffs, historical-work-archive, published follow-up reports/patches/shared fixtures/manifests/handoff/evidence bundle
- fantasy_projections/.venv pinned environment and parent-layout symlinks (data, research, fantasy-web) + subagent_work/README.md

**Cleanup safety:**
- Do not follow symlinks when removing copies; never delete linked parent workspace data.
- Before removing tracks/shared/baseline, copy/merge integration implementation docs and manifests into main implementation and archive assignment reports in legacy roadmap per cleanup checklist.
- Run affected and full tests from main with temporary trees absent using FANTASY_PROJECTIONS_BASELINE_DB or project-relative durable backup.
- Verify main DB integrity/backup and preserve durable backups; record removed paths, archive references/checksums, pre/post storage in main merge report.

### Main merge checklist

1. Apply the integrated source diff/merged tree from this integration copy to main (or equivalent integrated copy); copy durable B reports/patches/shared fixtures/manifests and published merge report/manifest/handoff/evidence into main `implementation/` additively (do not overwrite package files).
2. Restore a consistent main DB backup and run idempotent migrations once on the main DB path (or follow main's migration rehearsal); verify integrity/FK and existing snapshots/decisions; preserve `data/backups/player-projections-main-backup-20261223-041941.sqlite3` and durable `player-projections-main-backup-20261221-022627.sqlite3`.
3. Run the full merged test suite from main with temporary trees absent; ensure the three real fixture tests execute with `FANTASY_PROJECTIONS_BASELINE_DB` unset (durable project-relative backup) or explicit override; verify ordinary CLI/API defaults and constraints.
4. Archive B01–B09 reports/results in the legacy roadmap and remove temporary work copies per cleanup checklist; do not delete linked parent workspace data, durable backups, or the shared pinned `.venv`; record removed paths, archive references/checksums and lint/storage in the main merge report.

