# C22 — Canonical UTC ordering for retention and appearance expiry

- **Assignment:** C22 (second post-merge corrective goal)
- **Brief:** `plan/corrective-second-followup/c22-retention-utc.md`
- **Active plan link:** `plan/next-model-improvements.md` (C22; second post-merge corrective audit)
- **Audit finding:** `implementation/audit-candidate-training-and-retention-20261223-172815.md#c22--retention-compares-timestamp-spellings-instead-of-chronological-instants-high-for-retained-evidence`
- **Baseline:** `fantasy_projections/subagent_work/fantasy-projections-baseline-goal-corrective-c-20261223-180348`, run stamp `20261223-180348`
- **Baseline DB SHA-256:** `0b3f8b7a8205bc03312904da81fcfafc675606450a8d447ca5ff39330f621987` (consistent backup `data/backups/player-projections-main-backup-20261223-180348.sqlite3`)
- **Main DB raw SHA-256 before/after:** `a5f342656247c9b13bef61624edf07a6d06453a551af69b5c4ab7b5f8128418e` (unchanged; main was read-only during implementation)
- **Isolated track:** `fantasy_projections/subagent_work/fantasy-projections-track-goal-corrective-c22-20261223-180348`
- **Focused patch:** `implementation/goal-corrective-c22-patch-20261223-202634.diff` (SHA-256 `913a24ea3fb1eaa6241bc200962a83eb94978f69c302efb1a6a2c5ce197fb71d`; `patch -p1 --dry-run` against baseline succeeded)
- **Shared contract/fixtures:** `fantasy_projections/subagent_work/fantasy-projections-goal-corrective-c-shared-20261223-180348/contract/c22-retention-utc-contract.{md,json}`, `fixtures/c22/c22-legacy-offset-fixture.json`, `fixtures/c22/c22_repro_legacy_offsets.py`
- **Shared manifest:** `manifest/c22-retention-utc-manifest-20261223-202432.json` (SHA-256 `4334175ebe4614839349ca8e57a619e03f58370e31671acd520ab2b895a0a886`)
- **Verification mode:** temporary fixture DBs/restored temporary copy only; no main DB writes, no main cleanup, no activation.

## 1. Scope and outcome

Implemented canonical UTC instant ordering for snapshot retention, appearance revision expiry, scorecard cutoff/context ordering, form-state cleanup, compact-input expiry, and retention protection seams. Raw SQL text ordering/comparison on legacy offset timestamp spellings (`ORDER BY issued`, `MIN(issued)`, `known_until <= bound`, form-state text cutoff, role-event/versioned revision ordering) was replaced with the existing canonical UTC parser wrapped by a small `utc_order` helper module. Invalid/unparseable rows are retained with explicit warnings rather than ordered for deletion. Existing rolling 24 snapshot policy, opt-in draw/compact retention defaults, pending-decision protections, frozen/unfrozen grid protections, scoring/model defaults, no auto-fit and inactive candidates are unchanged. No database tables/columns or migrations were added; no existing rows were rewritten except authorized opt-in expiry/cleanup paths (tests and repaired startup coverage backfill for missing rows only).

## 2. Reproduction before/after

Fixture command (same script against frozen baseline and isolated track):

```bash
OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 PYTHONDONTWRITEBYTECODE=1 \
  /home/aether/Documents/fantasy/fantasy-projections/fantasy_projections/.venv/bin/python \
  /tmp/opencode/c22_repro.py <baseline-or-track-root>
```

Before (frozen baseline `20261223-180348`):

```text
latest issuedAt before prune: 2026-12-01T23:00:00+00:00
prune_snapshots: {'deleted': 1, 'retained': 1, 'protectedIssued': []}
remaining snapshots: ['2026-12-02T00:30:00+05:00']
latest issuedAt after prune: 2026-12-02T00:30:00+05:00
appearance at 19:30Z before prune: available 19
prune_appearance_revisions deleted: 1
appearance at 19:30Z after prune: expired None
remaining appearance revisions: []
expirations: [('appearance', '2026-12-01T18:00:00+00:00', '2026-12-01T21:00:00+00:00')]
```

After (isolated track):

```text
latest issuedAt before prune: 2026-12-01T23:00:00+00:00
prune_snapshots: {'deleted': 1, 'retained': 1, 'protectedIssued': []}
remaining snapshots: ['2026-12-01T23:00:00+00:00']
latest issuedAt after prune: 2026-12-01T23:00:00+00:00
appearance at 19:30Z before prune: available 19
prune_appearance_revisions deleted: 0
appearance at 19:30Z after prune: available 19
remaining appearance revisions: [('2026-12-01T18:00:00Z', '2026-12-01T21:00:00Z')]
expirations: []
```

The baseline defect is fixed: `prune_snapshots(keep=1)` keeps the actual latest `23:00Z` revision and the retained `19:30Z` snapshot still resolves the 19-point prior appearance revision.

## 3. Changed files, functions, schema/API

| File | Change |
| --- | --- |
| `fantasy_projections/utc_order.py` (new) | Shared canonical UTC ordering helpers: `parse_instant`, `canonical_text`, `cutoff_identity` (preserves date-only cutoffs), `utc_date_text` (UTC cutoff date policy), `same_instant`, `compare_instants`, `sort_rows_by_timestamp`, `sort_values_by_timestamp`. |
| `fantasy_projections/retention.py` | `prune_snapshots` orders by parsed UTC instant; groups equivalent offset spellings as one unique immutable revision while keeping exact stored keys; preserves pending-decision snapshot/forecast protections; retains conflicting equivalent-instant payloads with warning and idempotent `publication_conflicts` audit; retains invalid timestamps with warnings; deterministic raw-text tie-break; transactional savepoint for delete; additive result keys `warnings`, `invalidIssued`, `conflictingIssued`, `retainedBeyondWindow`. Added `snapshot_timestamp_inventory`. `_pending_decision_ids` latest-result selection sorts parsed cutoff/recorded instants rather than raw SQL order. |
| `fantasy_projections/scorecard.py` | `_issued_key`/`_origin_iso` use canonical UTC parser; `_snapshot_revisions`, `_input_revisions`, `_snapshot_draws_for_revision`, `update_scorecard` revision loop and `_load_record_bundle_meta`/`matching` sort canonical instants; `_grid_for` uses canonical cutoff identity and UTC cutoff date; `_grid_evidence`/`_store_grid_evidence`/`_unfrozen_grid_contexts` normalize full timestamp cutoffs to canonical identity while preserving date-only cutoffs; `_known_by_cutoff` compares parsed instants/UTC date policy and rejects unparseable values; rewrote `prune_appearance_revisions` around earliest needed cutoff (earliest retained snapshot across all scopes + pending-decision forecast origins), parsed exclusive interval end, invalid-row warnings, equivalent-start payload conflict retention/audit, unfrozen missing-evidence grid protection, transactional savepoint, exact stored-key delete and expiry audit. Added `prune_appearance_revisions_with_report` and optional `report={}` kwarg; default return remains deleted count int. |
| `fantasy_projections/service.py` | `_backfill_appearance_coverage` computes canonical earliest known vintage (blank legacy earliest; existing coverage rows preserved, missing rows inserted); `snapshot` uses deterministic parsed-instant + raw-text tie-break for both as-of and latest; `_cleanup_form_states_for_retained_snapshots` uses canonical cutoff date or exact retained snapshot canonical identity, skips on invalid snapshot timestamp, retains invalid form-state timestamps with warnings; `_apply_refresh_retention` exposes `formStateCleanup`/warnings and still never prunes compact revisions on normal refresh; `closing_audit` latest-per-scope snapshot selection sorted canonically; `attach_advanced_context` uses UTC cutoff date. |
| `fantasy_projections/input_retention.py` | `_expiry_candidates` compares parsed UTC instants, retains/warns invalid timestamp rows, never expires same-instant versioned ties (equivalent offset spellings); `_simple_table_stats` computes canonical min/max versions in Python (no SQL lexical MIN/MAX) and adds `invalidVersionRows`; grid fallback pins use UTC cutoff date; kind reports/top-level output include pruning warnings; `_expiration_records` sorts by parsed expiry instant; `compact_input_coverage` exposes warnings and `invalidVersionRows`. Dry-run remains read-only; expiry off by default. |
| `fantasy_projections/revision_store.py` | Added `safe_normalize_known_from`; resolver load/resolve/history and `_first_known_value` preserve invalid legacy raw keys as diagnostics instead of raising (no schema/API break). |
| `fantasy_projections/test_retention_utc.py` (new) | 18 regressions covering snapshot offset/text/subsecond/equivalent/conflict/invalid/latest-N; appearance prior-snapshot reproduction, ended-interval deletion/audit, invalid/conflict/transaction rollback/idempotent retry, pending-decision cutoff; grid UTC date/date-only/unfrozen context; `_known_by_cutoff`; scorecard ordering/identity; form-state cutoff/exact identity/multi-scope; input retention feature/event ordering/ties/invalid/dry-run/pins/coverage; normal refresh + CLI maintenance with protected snapshots; restored baseline DB probe. |

**Schema/migration:** No schema tables/columns or migrations changed; no new migration order requirement. `service.connect` still runs existing idempotent migrations; `_backfill_appearance_coverage` only fills missing coverage rows using canonical earliest values.

**API additions (backwards-compatible):** `utc_order` module/helpers; `retention.snapshot_timestamp_inventory`; additive `prune_snapshots` result keys; `scorecard.prune_appearance_revisions(..., report=None)` and `prune_appearance_revisions_with_report`; additive form cleanup report under snapshot summary; `input_retention` warning/`invalidVersionRows` fields; `revision_store.safe_normalize_known_from`. Existing return types/keys/defaults preserved.

## 4. Verification commands and results

All commands used pinned venv `/home/aether/Documents/fantasy/fantasy-projections/fantasy_projections/.venv/bin/python`, `OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 PYTHONDONTWRITEBYTECODE=1`.

1. **Syntax check:**

```bash
.../python -m py_compile fantasy_projections/utc_order.py fantasy_projections/retention.py \
  fantasy_projections/scorecard.py fantasy_projections/service.py \
  fantasy_projections/input_retention.py fantasy_projections/revision_store.py \
  fantasy_projections/test_retention_utc.py
```

Result: exit 0 (`py_compile` OK).

2. **Focused C22 tests + existing retention/revision/scorecard suites** (from track root):

```bash
FANTASY_PROJECTIONS_BASELINE_DB=/home/aether/Documents/fantasy/fantasy-projections/data/backups/player-projections-main-backup-20261223-180348.sqlite3 \
  .../python -m unittest fantasy_projections.test_retention_utc \
  fantasy_projections.test_revision_store fantasy_projections.test_projections
```

Result: `Ran 165 tests in 43.533s` — `OK` (includes 18 new C22 tests, restored-baseline temp-copy probe kept 2 newest snapshots and deleted 8 older snapshots while preserving all 70,010 appearance revisions and `PRAGMA integrity_check=ok`).

3. **Existing input retention suite (including restored baseline test):**

```bash
FANTASY_PROJECTIONS_BASELINE_DB=/home/aether/Documents/fantasy/fantasy-projections/data/backups/player-projections-main-backup-20261223-180348.sqlite3 \
  .../python -m unittest fantasy_projections.test_input_retention
```

Result: `Ran 8 tests in 46.819s` — `OK`.

4. **Full suite (all `fantasy_projections/test_*.py` modules, pinned venv, threads=2):**

```bash
FANTASY_PROJECTIONS_BASELINE_DB=/home/aether/Documents/fantasy/fantasy-projections/data/backups/player-projections-main-backup-20261223-180348.sqlite3 \
  .../python -m unittest <all 62 fantasy_projections.test_* modules>
```

Track run result: `Ran 1177 tests in 833.424s` — 1171 passed/5 skipped and 6 `test_ml_replay_runner` errors/failures, all six caused only by the harness-mounted read-only track `implementation/` fixture tree (`shutil.copytree` preserved `r-x`/`r--` modes for `/tmp/a06a-*` fixture copies). Running those exact six tests from a writable temporary copy of the final tree (`implementation/` chmod u+w) gave `Ran 6 tests in 15.282s — OK`. A second full-suite run from that writable copy (`Ran 1175 tests in 666.095s`) passed everything except two documentation-assertion tests that needed `README.md`/`usage.md` copied into the temp root; those exact two tests passed (`Ran 2 tests in 0.003s — OK`) once the docs were present. No C22 or non-environment test failed; no source failure remains.

5. **Patch dry-run:** `patch -p1 --dry-run < implementation/goal-corrective-c22-patch-20261223-202634.diff` from frozen baseline — exit 0 (all 7 changed/new package files apply cleanly).

6. **Data integrity/hash:** Baseline DB SHA-256 `0b3f8b7a...`; main DB raw SHA-256 `a5f342656247c9b13bef61624edf07a6d06453a551af69b5c4ab7b5f8128418e` unchanged after work. Temporary copies under `/tmp/opencode/c22-*` removed after probes.

## 5. Fixtures/manifest hashes

Shared paths under `fantasy_projections/subagent_work/fantasy-projections-goal-corrective-c-shared-20261223-180348`:

| Artifact | SHA-256 |
| --- | --- |
| `contract/c22-retention-utc-contract.md` | `b08499b296fe376ed795b3325f1e756fe1444f866d3b8482502e8755c1b9b064` |
| `contract/c22-retention-utc-contract.json` | `1dd023b5d05e8f88d2425be62ffc9fcee2d7437c441010c5391eb873bb1ec727` |
| `fixtures/c22/c22-legacy-offset-fixture.json` | `136289836e5ecc69d9f9a8fa791350fe76c07de55acb7bc2b0986eb1bbf6caf1` |
| `fixtures/c22/c22_repro_legacy_offsets.py` | `5336e2a48e22e75d5c6719be05ca4d8b729dbefa73f0e04f7e1728effe9025e6` |
| `manifest/c22-retention-utc-manifest-20261223-202432.json` | `4334175ebe4614839349ca8e57a619e03f58370e31671acd520ab2b895a0a886` |

`manifest/c22-retention-utc-manifest-20261223-202432.json.sha256` records `4334175ebe4614839349ca8e57a619e03f58370e31671acd520ab2b895a0a886`.

## 6. Limitations and blockers

- No real data, model artifacts, forecasts, decisions, OOF exports or activation were produced or changed. Shared fixtures are explicitly synthetic/contract-only (`syntheticOnly=true`, `notRealEvidence=true`) and never count as real evidence.
- C05 (decision as-of evidence resolver), C09 (shared final completion/cutoff), C15a/b (history aggregates) and C17 (append-only role event revisions) own their full feature semantics in parallel tracks. C22 preserves/retains their queryable evidence seams, protects pending decision snapshots/origins, exposes canonical `utc_order` helpers and publishes the shared contract/fixtures; integration should reconcile function-level hunks in shared `scorecard.py`/`service.py`/`revision_store.py` and keep C05/C09/C15/C17 APIs.
- Non-owned helper queries outside this slice that still read snapshot timestamps by raw SQL text (for example `form_replay.load_snapshot_config`, `lead_calibration_replay._latest_scoring`, `weekly_validation._default_league`, `final_coverage` snapshot context, `ml_replay` snapshot min/max metadata, `absence_pilot`) were inspected but intentionally not edited to keep this patch within C22 ownership; integration owners can adopt `utc_order`/`snapshot_timestamp_inventory` where those paths consume legacy offset snapshots. `replay_origin.EvidenceIndex` already re-sorts parsed snapshots; `final_resolution` already parses `known_until`.
- Existing test-suite `ResourceWarning` for an unclosed SQLite connection (seen also in the pre-implementation audit) remains unrelated to C22 logic; no schema/data loss or failed test resulted.
- No blockers for C22 acceptance on fixture/restored-DB behavior; reviewer real predictive validation and candidate release gates remain pending and untouched.

## 7. Integration handoff

- Apply `implementation/goal-corrective-c22-patch-20261223-202634.diff` against baseline `20261223-180348`; patch touches only `fantasy_projections/{utc_order,retention,scorecard,service,input_retention,revision_store,test_retention_utc}.py`. Coordinate function ownership in shared `scorecard.py`, `service.py`, `revision_store.py` with C05/C09/C15/C17.
- Shared contract/fixtures are listed in §5 and manifest; no plan files, main data, main implementation existing files, other tracks or shared existing files were edited.
- Re-run after merge: focused `test_retention_utc`, `test_revision_store`, `test_projections`, `test_input_retention`, plus full suite and normal refresh/CLI maintenance checks on a restored consistent DB copy; verify main DB hash and retention defaults remain unchanged.
