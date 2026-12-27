# Corrective goal — integration merge checkpoint `20261222T132741Z`

- **Status:** Integration of all completed corrective-goal assignment handoffs complete; **A17b completed and integrated**, `a07`/`a08`/`a09a–d` remain pending and are not integrated. Checkpoint-3 freeze published for the evidence actually available, with explicit authoritative-evidence blockers.
- **Run stamp:** `20261221-022627`
- **Baseline (read-only):** `/home/aether/Documents/fantasy/fantasy-projections/fantasy_projections/subagent_work/fantasy-projections-baseline-goal-corrective-20261221-022627` (frozen baseline DB SHA-256 `28b9d07a1a2c5fe6a1c858c5ba2374b116fd650cbea5a48286b108bc3926a1c7`, manifest 124/124 files verified)
- **Integration copy:** `/home/aether/Documents/fantasy/fantasy-projections/fantasy_projections/subagent_work/fantasy-projections-track-merge-goal-corrective-20261221-022627` (temporary `.git` removed; no `__pycache__`/`.pyc`/`.rej`)
- **Integration data:** symlink still points to read-only baseline data: `/home/aether/Documents/fantasy/fantasy-projections/fantasy_projections/subagent_work/fantasy-projections-baseline-goal-corrective-20261221-022627/data`
- **State snapshot:** `/home/aether/Documents/fantasy/fantasy-projections/fantasy_projections/subagent_work/fantasy-projections-merge-goal-corrective-20261221-022627-state.json` SHA-256 `9c38756c63d35a78b25fecf1f34f3f11ea883a7ea01ffb35f69789be2a96dc71` (mtime `2026-12-22T13:10:29Z`): 35 completed, 6 pending; at this snapshot `a17b=completed`, `a07/a08/a09a-d=pending`.
- **Source manifest:** `implementation/integration-source-manifest-20261222T132741Z.json` (raw SHA-256 `c38fded880a34820906b9a3c1630a084a5ade4e8cb433bd927fd28e8f41902f4`; `sourceTreeHash=1162d4f84a34a7f002d748fbe95eab47df82f779afda7e621c203090c12f8be8`, `supportTreeHash=5dbca32e13ad8574b9679849c41c76ffc0315aeddf923e1856832e499662aed8`, 231 source files + 38 support files)
- **Checkpoint 0–3 handoff manifest:** `implementation/goal-corrective-checkpoint-handoffs-20261222T132741Z.json` (SHA-256 `2762252f373448dd40483798c00c6a9616f04cd582d0a529a56f86fbebe8014a`)
- **Checkpoint 3 freeze bundle:** `implementation/goal-corrective-checkpoint3-20261222T132741Z/` (`SHA256SUMS` SHA-256 `7a435cd4d2ce24216057bd7c0a5a1fb5724025054794c26abaf305de2ac99fa1`; freeze manifest SHA-256 `934231d22fdacb2d44dd5cd709554c6a578698679404e7b9d4d951fc019ae9fa`; membership SHA-256 `59ebf535df5eb6017e6aa8e3d04d7719a202740fc6aff466bb113c2af581bbb5`)
- **Downstream state note:** `implementation/state-note-a07-a08-a09-20261222T132741Z.md`

## 1. Checkpoints 0–3 handoff status

| Checkpoint | Status | Exit evidence | Explicit gaps |
| --- | --- | --- | --- |
| 0. Shared contract first | Published available contract/fixture packages | Shared root+packages verified by SHA256SUMS; contract versions in handoff manifest; producer/consumer fixture contract tests pass in full suite | None for published contracts |
| 1. Durable evidence and imports | Migrated restored DB verified with explicit source gaps | Fresh baseline copy migrated twice: integrity `ok`, FK check empty, 24→69 tables, all pre-existing counts/snapshot/decision rows preserved; source/revision coverage manifest records cutoff `2026-12-17T10:27:02+00:00` / dataThrough `2026-12-15` | No authoritative historical origin roster/schedule revisions, closing vintages, advanced/opportunity/injury archive, or final status/posted-total evidence; 13,456/35,084 played rows provisional due unverified required discipline; no unverified source relabeled authoritative |
| 2. Forecast/scoring, lookup and decision contracts | Integrated and regression-passed | Full merged suite 978 tests OK (2 skipped optional stale-legacy-artifact tests); production CLI defaults unchanged; OpenAPI/JSON/fixtures valid; strict Lock-In `FPTS > scoreToBeat`; retention off; no `_research`; read commands did not mutate DB after migrations | A07/A08/A09a-d pending (checkpoint 4); candidates inactive |
| 3. Corrected dataset freeze | Frozen available evidence with explicit authoritative blockers | Synthetic dataset membership + manifest frozen (15 cases/5 outcomes); real A12b 127,638-case/42,546-outcome diagnostic reference hash/counts/folds preserved; scoring/thresholds/cutoffs/seeds/code/feature contract frozen; restored-baseline grade coverage evidence recorded; comparator fixture validation passed | Real authoritative dataset bytes absent and all A12b rows diagnostic retrospective fallback (not PIT); real released comparator package blocked (no authoritative case/split manifest, no verified production reference); full real files only reproducible via commands; no final candidate fitting/activation authorized |

## 2. Ordered assignment merge log

Per-assignment full patch/report SHA-256, bytes, paths and state snapshot are in `implementation/goal-corrective-checkpoint3-20261222T132741Z/merge-log.json` and the source manifest. All 35 completed assignments were integrated in this order; pending assignments were not copied or integrated.

| # | Assignment | Patch SHA-256 (prefix) | Key resolution / shared-file note |
| --- | --- | --- | --- |
| 1 | `a01a` | `249400a35d3a`… (full in source manifest) | Published cutoff/identity/artifact v2 contract and shared fixtures; later reconciled with A03b/A16b legacy artifact policy. |
| 2 | `a01b` | `3bfda9609692`… (full in source manifest) | Revision-aware dataset/split builder; current feature/dataset/split manifest versions; static legacy fixture binaries regenerated for tests and kept only as checksum fixtures. |
| 3 | `a12a` | `d913f938718f`… (full in source manifest) | Origin-only team identity resolver; shared replay/feature seams preserved. |
| 4 | `a13a` | `3e51670caef8`… (full in source manifest) | Durable appearance/team revisions and migration; service snapshot/revision hooks merged with A02b/A14c/A17b. |
| 5 | `a13b` | `21a7605d7f9d`… (full in source manifest) | Feature revisions store and closing mirror in service.py; added A11b derived presentation keys to semantic digest ignore set to prevent false same-timestamp conflicts; archive conflict rollback audit restored. |
| 6 | `a02a` | `e8b75aa40ac9`… (full in source manifest) | Quarter/period revision archive reconciliation; preserving A02b closing seam. |
| 7 | `a02b` | `2c26387d5bba`… (full in source manifest) | Closing evidence revisions; dual closing_evidence + feature_revisions mirror; rollback audit re-recorded through A14c. |
| 8 | `a11a` | `a155d9e378fd`… (full in source manifest) | Verified calendar/timing source interface integrated. |
| 9 | `a11b` | `9c4b722ba045`… (full in source manifest) | Advanced report edition sources; service source wiring merged; derived PBP-Stats projection metadata excluded from feature body digest. |
| 10 | `a17a` | `78055c09438d`… (full in source manifest) | Shared result/status/scoring evidence classifier; unchanged base for A14a/A17b consumers. |
| 11 | `a14b` | `c58a4e02bcdc`… (full in source manifest) | Injury report history schema/ingestion; service import path merged with A14a/A14c. |
| 12 | `a14a` | `c20829abf858`… (full in source manifest) | Final coverage/catch-up; reconcile_row wrapped into service save/import paths. |
| 13 | `a13c` | `9bde694e47a5`… (full in source manifest) | Input retention schema/hooks; pruning off by default; scorecard retention default preserved. |
| 14 | `a16a` | `c30884e6eee4`… (full in source manifest) | Canonical complete count line + aligned fractional minutes; shared replay/model consumers reconciled with A03a/A16b/A17b; synthetic lines coherent. |
| 15 | `a12b` | `c98a60ddacd6`… (full in source manifest) | Origin-only 283-column feature contract/case-universe leak audit; real diagnostic audit summary preserved; fixture binaries regenerated under current contract. |
| 16 | `a05` | `af303ae447dd`… (full in source manifest) | Regulation/overtime exposure provider; canonical scoring line fixture aligned. |
| 17 | `a01c` | `8e013333e42b`… (full in source manifest) | Consumer-time feature/artifact contract validation; applied across integrated consumers. |
| 18 | `a03a` | `cb66dff3ce5f`… (full in source manifest) | Released score-line export opt-in; model.py seam reconciled with A03b provider and A16b canonical validation. |
| 19 | `a03b` | `276e2f7d57b7`… (full in source manifest) | Production replay adapter + checkpoint-0 fixture stub; replay_origin/ml_replay seams reconciled with A01a/A16b. |
| 20 | `a04a` | `0f1b67a4ddf5`… (full in source manifest) | Fallback outcome contract and stub provider; prediction contract fixtures aligned with A04b/A16b. |
| 21 | `a04b` | `fe778af16864`… (full in source manifest) | Candidate fallback adapters on integrated scoring/fallback contract; test collisions resolved. |
| 22 | `a10a` | `0d075a6c9738`… (full in source manifest) | Ensemble package/evidence validator integrated before runner/pipeline. |
| 23 | `a06a` | `0f81fba4c8ae`… (full in source manifest) | Portable replay runner/bundle; service/CLI seams reconciled with A04/A10. |
| 24 | `a06b` | `960da3d48647`… (full in source manifest) | Checksum/storage convention; restored part2_task5 README seed text to match fixture and SHA256SUMS. |
| 25 | `a18a` | `cf4749c14e37`… (full in source manifest) | Lock-in decision evidence schema v2/recording. |
| 26 | `a19a` | `58c00a316101`… (full in source manifest) | Game-set coverage resolver integrated into lock-in/service paths. |
| 27 | `a18b` | `c4e497775cf0`… (full in source manifest) | As-of decision finalization/result resolver; shared service tables isolated in tests. |
| 28 | `a19b` | `df4f45a5db4f`… (full in source manifest) | Exact weekly independent probability weekly-lockin-independent-2; default decision ID stability preserved. |
| 29 | `a14c` | `8956ea2e6d04`… (full in source manifest) | Atomic import unit/retry/audit wrapper in service._import_archive; record_exception_audits now recurses feature_revision_error so closing-mirror conflict audit persists after rollback. |
| 30 | `a15` | `9692c16a4f38`… (full in source manifest) | Shared team-game history window resolver merged into service.player_history with A13a coverage preserved and sanitized. |
| 31 | `a11c` | `aaac9c3c6138`… (full in source manifest) | Part I readiness/replay adapters; shared readiness seam merged. |
| 32 | `a18c` | `5d08d9f0c738`… (full in source manifest) | Prospective sample identity/counting plus readiness companion; temp-copy baseline test adaptation. |
| 33 | `a16b` | `4ad1e000aaeb`… (full in source manifest) | Scoring adapters; merged baseline predict and legacy policy accepting intact non-authoritative/no-fit v1 manifests read-only; authoritative/tampered legacy and origin validation reject; tests aligned. |
| 34 | `a10b` | `0cb56f2438fd`… (full in source manifest) | Ensemble optimizer/pipeline applied cleanly on A10a/A04b/A16a; fixture training cutoff made valid. |
| 35 | `a17b` | `53e7b286bee8`… (full in source manifest) | Scorecard/evaluation/Lock-In/history/retention/ML grading consumers route through shared A17a classifier via grading_evidence.py; patch applied cleanly after integration fixes and fixture expectations aligned. |

### Shared-file conflict resolutions (function/schema level)

- **Artifact contract v2 vs legacy read-only compatibility (A01a/A03b/A16b):** merged authoritative contract rejects legacy `part2-task1-artifact-1`; intact-hash non-authoritative/no-fit legacy v1 manifests remain loadable read-only for adapter identification/rescore only, are never origin-validated as authoritative, and authoritative/tampered legacy manifests still reject. `test_ml_scoring_line` updated to that reconciled policy; A16b/A01a tests pass.
- **Dual revision stores (A02b + A13b):** `closing_revisions` remains owner of legacy closing evidence/meta/revisions/conflicts/rejections, mirrored into `feature_revisions` via `service._sync_closing_feature_revisions` / `_mirror_closing_error_to_feature_revisions`. Archive rollback re-records both audit rows.
- **Atomic import rollback + audit persistence (A14c + A13b/A02b):** `service._save_appearances` wraps `revision_store.save_appearances` in a savepoint, merges via A14a `final_coverage.reconcile_row`, and records A13a conflict/backdated audit. `import_integrity.record_exception_audits` now also recurses on `error.feature_revision_error` so the closing-mirror conflict audit survives rollback (fixes `test_feature_revisions` archive-conflict test).
- **Same-timestamp reimport false conflict (A11b + A13b):** A11b derived presentation keys (`revisionIndex`, `revisionsForGamePlayer`, `supersedesAvailableFrom`) are excluded from `feature_revisions` semantic digest, so re-importing the same provider observation after additional revisions does not create a false conflict (fixes `test_source_coverage` conflict-reimport test).
- **Shared history window (A15 + A13a/A17b):** A15 resolver integrated into `service.player_history` with `history_window.py`, preserving A13a appearance coverage and sanitization; A17b adds additive evidence/provisional summaries and safe invalid-minute handling without changing resolver ownership.
- **Lock-In/weekly stack (A18a/A18b/A19a/A19b/A18c/A17b):** evidence schema v2 → as-of finalization → game-set coverage → exact weekly probability (`weekly-lockin-independent-2`, method `exact_empirical_cdf`) → prospective sample/readiness companion. Default decision identity remains baseline-stable when season/matchup/case/revision omitted; explicit fields extend identity. A17b routes scorecard/evaluation/Lock-In/history/retention/ML grading through the shared A17a classifier via `grading_evidence.py`; A17b applied cleanly with zero rejects after integration fixes.
- **A10/A16/A04 scoring/ensemble seams (A10a/A10b/A16a/A16b/A04a/A04b/A01a):** ensemble pipeline applied on A10a/A04b/A16a; merged `_baseline_predict`/legacy artifact policy and scoring adapters; synthetic fixtures made coherent for canonical lines/period cuts without weakening validators. `A17b` synthetic fixtures also carry explicit status/discipline evidence.
- **Receipt/fixture checksum repair:** restored `part2_task5/README.md` seed text to match the frozen fixture output and `SHA256SUMS`; all fixture checksum packages pass.

## 3. Verification results

- **Full merged suite:** `50` top-level `fantasy_projections/test_*.py` modules, **`Ran 978 tests in 299.277s — OK (skipped=2)`** (0 failures, 0 errors). Run with pinned venv, thread caps, `PYTHONDONTWRITEBYTECODE=1`, `PYTHONPYCACHEPREFIX=/tmp/opencode/int-pycache`, and `FANTASY_PROJECTIONS_BASELINE_DB` set for the optional restored-baseline test. Skips: test_ml_components_real.RealComponentsIntegrationTests: stale legacy real-head artifacts rejected by corrected contract (pit-ml-features-1; requires rebuild pit-ml-features-2)., test_ml_scoring_line.HeadMinuteOutputsTest.test_real_components_export_independent_minute_rescore: only stale legacy real-head artifacts present (pit-ml-features-1; requires rebuild pit-ml-features-2).. Log copied to `goal-corrective-checkpoint3-20261222T132741Z/full-regression-test.log` (SHA-256 `05a652ce5bbfb8b3f55d5332cae3819f6ff124f65e49d3c8dca755988a523e1f`).
- **Targeted verification:** A17b + integrated core modules `177` tests `OK (skipped=1)`; key integration-fix set `29` tests `OK`; optional restored-baseline input-retention test passed with explicit baseline env.
- **Compile:** `py_compile` of all `125` integration Python files succeeded (cache prefix external).
- **Strict JSON/OpenAPI:** `88` JSON files parsed with no non-finite tokens; OpenAPI `3.1.0` has 11 paths, 31 schemas, 54 local `$ref`s, missing `[]`.
- **Fixture checksums:** `22` integration/shared SHA256SUMS manifests, `118` entries verified OK; baseline `MANIFEST.sha256` `124` entries OK.
- **DB migrations (fresh baseline copy, twice):** baseline SHA-256 unchanged `28b9d07a1a2c5fe6a1c858c5ba2374b116fd650cbea5a48286b108bc3926a1c7`; integrity `ok`; FK check `[]`; tables 24→69; existing counts preserved exactly (`appearances=42546`, `appearance_revisions=70010`, `appearance_coverage=42546`, `team_games=3224`, `snapshots=10`, decisions/results/scorecard 0); snapshot and decision row hashes unchanged; new tables empty (`lock_in_decision_evidence`, `lock_in_evidence_records`, `feature_revisions`); each migration ledger one row after repeated migrators.
- **Production defaults on temp restored copy:** model `quarter-role-closing-6`; joint disabled; retention default `None` (pruning off); strict Lock-In `FPTS > scoreToBeat`; weekly probability version `weekly-lockin-independent-2`; feature `pit-ml-features-2`; artifact `part2-task1-artifact-2`; experimental candidates inactive. CLI projections/lookup/history/scorecard/lock-in list returned normal wrapped JSON with no `_research`; DB hash unchanged before/after reads after migration; refresh remains request-driven.
- **Preservation:** baseline DB SHA-256 `28b9d07a1a2c5fe6a1c858c5ba2374b116fd650cbea5a48286b108bc3926a1c7`; main raw DB SHA-256 `9db32d971b175486f56f3b6ee711ff2df8b60e0a9b5e7d18ce0d271f95474a03` matches `BASELINE.json`; baseline manifest 124/124 OK; shared root SHA256SUMS OK; integration data symlink untouched; integration `.git` removed; zero `__pycache__`/`.pyc`/reject/orig files.

## 4. Checkpoint 3 freeze and evidence blockers

Frozen artifacts and full details are in `implementation/goal-corrective-checkpoint3-20261222T132741Z/` (verify with `sha256sum -c SHA256SUMS`). Key facts:

- **Frozen contracts:** `FEATURE_VERSION=pit-ml-features-2`, `FEATURE_CONTRACT_VERSION=origin-only-feature-contract-1`, `CONTRACT_VERSION=part2-task1-shared-contract-2`, `DATASET_VERSION=part2-task1-feature-dataset-2`, `OUTCOME_VERSION=part2-task1-outcome-record-2`, `FIXTURE_VERSION=part2-task1-fixture-2`, `SPLIT_MANIFEST_VERSION=part2-task1-split-manifest-2`, `ARTIFACT_CONTRACT_VERSION=part2-task1-artifact-2`; 283 feature columns, `featureColumnsSha256=f4c64fb0c4049f254058c0ae9035266ad4698026638968f4c6d232be87c7246d`.
- **Synthetic fixture dataset:** 15 cases / 5 outcomes, 3 origins per outcome, weights 1/3 per case, 5.0 total weight, split `fixture_validation`, frozen fixture threshold grid empty (zero earlier observations; explicit not fabricated). Synthetic only — never real evidence.
- **Real diagnostic reference (A12b):** 127,638 cases / 42,546 outcomes, 6 rolling folds, observed file hashes recorded in `a12b_real_audit_summary.json`; full files not present in integration. All rows are `fallback` coverage; cohorts: 122,897 schedule unavailable + 4,741 unknown identity. Explicitly retrospective diagnostic, **not authoritative PIT**.
- **Actual restored-baseline evidence:** 10 snapshots through `2026-12-17T10:27:02+00:00` (dataThrough `2026-12-15`, week `9`, saved model `quarter-role-closing-5`); 42,546 appearance rows / 70,010 revisions / 3,224 team games; 35,084 verified played, 7,462 verified DNP; under active weights only **21,628** authoritative scorable and **13,456** provisional-summary-only (unverified required discipline: 819 nonzero, 12,637 zero-filled); history revisions 43,121 authoritative / 26,889 provisional; zero-discipline comparison yields 35,084 authoritative but does not change active weights. No saved scorecard/decisions.
- **Prospective blocks:** sealed; 0 lock-in decisions/results and 0 scorecard inputs/records in baseline; no prospective outcomes evaluated.
- **Explicit blockers:** no authoritative origin roster/schedule revisions; no closing vintages/advanced/opportunity/injury archive/final status/posted totals/nba_final_box; full A12b dataset files absent and diagnostic-only; real released comparator package blocked; current-contract fitted heads absent and legacy `pit-ml-features-1` artifacts rejected; no final fitting/activation authorized on unfrozen or non-authoritative evidence.
- **Released comparator:** fixture packages (A03a/A03b/A16a/A16b) verify exact whole-line rescore under primary/alternate/minute weights, aligned minutes, canonical identity, views/cache/tamper, and non-production gate behavior. Real package is explicitly blocked per existing A03a manifest and freeze manifest.

## 5. Downstream handoff (A07/A08/A09a–d)

See `implementation/state-note-a07-a08-a09-20261222T132741Z.md` and checkpoint handoff manifest. A17b is complete/integrated; A07/A08/A09a–c remain pending for checkpoint 4 and A09d awaits their real head handoffs. Use only this integrated source manifest and frozen contracts; preserve all explicit evidence blockers and diagnostic/non-authoritative labels; do not fit final candidates on unfrozen/unavailable data or claim release-gate pass.

## 6. Reproduce verification

```bash
# full suite (pinned env)
cd /home/aether/Documents/fantasy/fantasy-projections/fantasy_projections/subagent_work/fantasy-projections-track-merge-goal-corrective-20261221-022627
OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2 NUMEXPR_NUM_THREADS=2 \
PYTHONDONTWRITEBYTECODE=1 PYTHONPYCACHEPREFIX=/tmp/opencode/int-pycache \
FANTASY_PROJECTIONS_BASELINE_DB=/home/aether/Documents/fantasy/fantasy-projections/fantasy_projections/subagent_work/fantasy-projections-baseline-goal-corrective-20261221-022627/data/player-projections.sqlite3 \
/home/aether/Documents/fantasy/fantasy-projections/fantasy_projections/.venv/bin/python -m unittest $(ls fantasy_projections/test_*.py | sed 's#/#.#g; s#\.py$##')

# freeze bundle verify
cd /home/aether/Documents/fantasy/fantasy-projections/fantasy_projections/subagent_work/fantasy-projections-track-merge-goal-corrective-20261221-022627/implementation/goal-corrective-checkpoint3-20261222T132741Z && sha256sum -c SHA256SUMS

# source manifest verify
cd /home/aether/Documents/fantasy/fantasy-projections/fantasy_projections/subagent_work/fantasy-projections-track-merge-goal-corrective-20261221-022627/implementation && sha256sum -c integration-source-manifest-20261222T132741Z.sha256
```

Temporary DB copies and logs were kept under `/tmp/opencode/int-*` and integration scratch copies were cleaned; baseline/main/shared/tracks/plan were not written.
