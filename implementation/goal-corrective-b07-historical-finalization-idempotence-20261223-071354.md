# B07 — Keep historical decision grades immutable and idempotent

- **Assignment:** B07 — Historical decision finalization idempotence
  ([brief](../plan/corrective-followup/b07-finalization-idempotence.md),
  [audit](audit-corrective-goal-20261223-031327.md)).
- **Generated (UTC):** `2026-12-23T07:13:54Z` (`20261223-071354`).
- **Track (only writable workspace copy):**
  `/home/aether/Documents/fantasy/fantasy-projections/fantasy_projections/subagent_work/fantasy-projections-track-goal-corrective-b07-20261223-041941`
- **Frozen baseline (read-only, unchanged):**
  `/home/aether/Documents/fantasy/fantasy-projections/fantasy_projections/subagent_work/fantasy-projections-baseline-goal-corrective-b-20261223-041941`
  — `data/player-projections.sqlite3` SHA-256
  `f98529d907c76bb13e90ce779d888662f7f18790eb7927477d831fdbcaeefff7`
  (`106,082,304` bytes) unchanged before/after; no main, plan, shared
  existing-file or other-track edits.
- **Pinned Python:** `/home/aether/Documents/fantasy/fantasy-projections/fantasy_projections/.venv/bin/python`
  with `OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2 NUMEXPR_NUM_THREADS=2`.
- **Focused patch:** `implementation/goal-corrective-b07-patch-20261223-071354.diff`
  (`2,799` lines, `136,575` bytes, SHA-256
  `e6cccc243782df9c55ee3b7fd1b561c111fa70373de400d53620b6181fdef67c`).
  Dry-run applies cleanly with `patch --dry-run -p1` on baseline files.
- **Shared contract/fixtures:**
  `/home/aether/Documents/fantasy/fantasy-projections/fantasy_projections/subagent_work/fantasy-projections-goal-corrective-b-shared-20261223-041941/fixtures/b07/`
  (`result-idempotency-contract-20261223.{json,md}`,
  `audit-repro-historical-replay-20261223.json`,
  `legacy-corrupted-duplicates-20261223.json`,
  `replay-modes-concurrency-edges-20261223.json`, `README.md`,
  `SHA256SUMS`).
- **Activation/defaults:** no model activation, scoring-rule, bonus, Doubtful/
  Out, refresh, pruning or raw-PBP behavior change. Strict Lock-In
  `FPTS > scoreToBeat`, pruning off/raw PBP temporary-only, released default
  and inactive experimental candidates are unchanged. All write/migration
  probes used temporary SQLite databases under `/tmp/opencode/`; no main or
  production DB write was performed.

## 1. Outcome

Reproduced the audit defect on baseline: Dec 12 grade 20 points, Dec 13
official correction 25 points, then `finalize(now=Dec12)` twice produced
**four rows** and two extra rows at invented `recordedAt` microsecond stamps
(`2026-12-12T12:00:00.000001+00:00`, `...000002+00:00`) while reporting
`appended=True` both times.

After B07, the same sequence keeps exactly **two rows** with true wall-clock
execution timestamps (`2026-12-23T05:41:15.958773+00:00` and
`2026-12-23T05:41:15.960778+00:00` in the reproduction), the Dec 12 replay
returns the original 20-point result with `appended=false`, `changed=false`,
`persisted=true`, `historicalReplay=true` and the original stored
`recordedAt`; the latest authoritative result remains the Dec 13 25-point
correction. Dec 12 and Dec 13 cutoffs are independently resolvable via
`list_decisions(..., as_of=...)` and the read-only `grade_as_of` API/CLI.

Implemented contract:

1. **Separate evidence cutoff and execution time.** `finalization_cutoff`
   stores the requested/default as-of cutoff; `recorded_at` stores the true
   UTC wall-clock execution/recording time. Legacy rows retain their original
   `recorded_at` and expose an explicit inferred cutoff/semantics. No
   microsecond offset is derived from a replay cutoff.
2. **Canonical identity and whole-history dedup.** Result identity
   `b07-result-idempotency-1:<sha256>` covers decision identity, canonical
   grade/evidence revision (including appearance revision metadata and B06
   enriched decision evidence) and applicable cutoff semantics, excluding
   record metadata, additive coverage, B02 availability-interval end metadata
   and legacy A18b additive keys when comparing pre-A18b rows. Dedup searches
   the full stored history, so exact repeats are idempotent even after later
   corrections and never only compare against the global latest row.
3. **Read-only historical replay by default.** Out-of-order historical
   finalization with no matching stored row returns a computed payload labelled
   `resultMode=as_of_read_only`, `persisted=false`, `recordedAt=null`,
   `computedAt=<real time>`, `finalizationCutoff=<cutoff>`,
   `historicalReplay=true`, `appended=false`. Explicit persistence via
   `persist_replay=True` (CLI `--persist-replay`) stores at most one distinct
   `resultMode=historical_replay` row at the true execution time, with its true
   cutoff recorded separately.
4. **Ordering and authoritative supersession.** Results order by effective
   evidence cutoff ascending, then new revision ordinal / legacy recorded time,
   then execution time. Historical replays recorded later never replace a later
   authoritative current grade; `supersededByLaterResult` and
   `authoritativeCurrent` expose supersession explicitly. `retention.py`
   pending-decision protection uses `finalization_cutoff` ordering when present
   and falls back to legacy `recorded_at`.
5. **Transactional deterministic writes.** Finalize computes read-only, then
   opens `BEGIN IMMEDIATE` (or a savepoint when the caller is already in a
   transaction), re-checks dedup inside the transaction, inserts with the
   canonical `result_identity` under the partial unique index, and commits.
   `IntegrityError`/locked-or-busy conflicts deterministically return the
   matching existing revision or retry (bounded), so concurrent/retry attempts
   append at most one row per canonical revision and all callers receive the
   same identity/recorded time.
6. **Legacy duplicate preservation and audit.** Existing result rows are never
   rewritten/deleted. `lock_in_decision_result_audit` records canonical
   duplicate legacy rows (`corrupted_duplicate_historical_replay` for exact
   payload copies differing only by invented microsecond offsets, otherwise
   `duplicate_canonical_result_retained`) and points at the retained original.
   Migration/audit are idempotent.

## 2. Files changed and API/CLI contract

| File | Change | SHA-256 |
| --- | --- | --- |
| `fantasy_projections/lock_in.py` | Result metadata/identity/canonical dedup helpers; `_compute_finalization`; cutoff/execution separation; transactional idempotent `finalize(..., persist_replay=False)`; read-only `grade_as_of`; `result_audit`; `list_decisions(..., as_of=...)`; B06 evidence field/disposition propagation and enriched canonical `decisionEvidence`; B02 interval-end exclusion in canonical identity. | `1147fff4a2b910996ab166c8ebf7eda182242aaf76ed1543eb77411407fb629f` |
| `fantasy_projections/lock_in_migrations.py` | Additive result columns (`finalization_cutoff`, `result_identity`, `result_mode`, `cutoff_source`, `result_revision`), partial unique identity index, append-only duplicate audit table, idempotent legacy duplicate audit scan, `ensure_result_schema(db)`; preserves original PK `(decision_id, recorded_at)` and legacy `SCHEMA_VERSION` in isolated patch. | `e23e2389b14d29a7542ce6abef07f39f8ff1f4f9cfc59dfa389f78c23645a645` |
| `fantasy_projections/__main__.py` | `lock-in finalize [--as-of ISO] [--persist-replay]`, new `lock-in grade-as-of --decision-id ID [--as-of ISO]`, `lock-in list [--as-of ISO]` additive flags. | `80a700f2f0544715ba942f91fbae59db1c4fdc3ca9cf002a2fa83d89d1c3c337` |
| `fantasy_projections/retention.py` | Pending decision protection selects latest result by `finalization_cutoff` when the B07 column exists (legacy fallback `recorded_at`), preventing a later-recorded historical replay from changing pending-protection decisions. | `70fdcf63a8f154c00a79a72575d759f1166a0e3853a02bda18ce2ee5f2322a33` |
| `fantasy_projections/test_b07_finalization_idempotence.py` | New 10-test focused fixture (audit repro, read-only/persisted replay, tie/loss/UTC equivalence, DNP clear/restore, pending/unknown/scoring/expired, legacy duplicate audit, concurrency/retry, B06 evidence revision, CLI current/as-of, B02 repeated-identical-final integration). | `43307d92add3a21b7a4cc564a418b213fd4b4c4e302f917dfeac02fbc67986bf` |

### Result API return/label contract

- `finalizationCutoff` / `evidenceCutoff` (as-of evidence cutoff),
  `requestedCutoff` / `evaluatedCutoff` (normalized cutoff of this call),
  `finalizationCutoffSource` (`requested` | `execution_time_default` |
  `legacy_recorded_at_inferred` | `legacy_payload_cutoff`).
- `recordedAt` (true execution time for new rows; original value for legacy
  rows), `executedAt` (same for new rows, `null` legacy/read-only),
  `recordedTimeSemantics` (`execution_time` | `legacy_recorded_at` |
  `not_recorded_read_only`), `computedAt` (true call execution time).
- `resultIdentity`, `resultMode` (`current` | `historical_replay` |
  `legacy_unknown` | `as_of_read_only`), `resultRevision`,
  `resultIdempotencyVersion`.
- `historicalReplay`, `persisted`, `appended`, `changed`,
  `supersededByLaterResult`, `authoritativeCurrent`, `authoritativeAsOf`,
  `storedResultPresent` / `storedResultRecordedAt` /
  `storedResultFinalizationCutoff` / `storedResultResultIdentity`.
- `list_decisions(..., as_of=ISO)` filters stored results with effective cutoff
  `<= as_of`, sets `latestResult` from that visible history, and adds `asOf`,
  `totalResultCount`, `hiddenFutureResultCount`, per-result `authoritativeAsOf`.

## 3. Shared fixtures and manifest artifacts

Shared `fixtures/b07/` files (all synthetic-only, not real evidence):

| File | SHA-256 |
| --- | --- |
| `result-idempotency-contract-20261223.json` | `6418cc4bd793465e78ea1f6223d20cb83dc63f098d5947ac2ed7650169e2f1ce` |
| `result-idempotency-contract-20261223.md` | `0184bb19e90b7738bb738e53ef7f2f2192274ed3d45cbaaa62db3e8c4d943d08` |
| `audit-repro-historical-replay-20261223.json` | `361d941b8fdf35877751d06f99a82c6b1d49a5672d80428bb703a9810d594a80` |
| `legacy-corrupted-duplicates-20261223.json` | `979977fb293e0eb16ac3a289ff6878b45e7d480f9496e9fc4587c4539b339bb5` |
| `replay-modes-concurrency-edges-20261223.json` | `2bd660799494f090829d90371ae5352a95561e3d024b6ec58ef8477a4ee8307f` |
| `README.md` | `ccdc71ffda4a1b4a1bed28b1b44b3fffe7c7f67d916faf6fe23844fc1aae99f9` |

Manifest/log artifacts are written under the shared root's `manifest/` with
`b07-*` names (result/idempotency manifest, full-suite log, targeted log,
integration dry-run log and fixture checksums).

## 4. Verification performed

All commands from the B07 track with the pinned Python and `*_NUM_THREADS=2`
environment unless noted.

1. **Reproduction before fix:** four stored result rows after the audit
   sequence, including invented `.000001`/`.000002` timestamps; after fix two
   rows with true execution timestamps and `appended=false` on both historical
   replays (verified by `test_historical_replay_after_correction_is_idempotent_true_record_time`).
2. **B07 focused tests:**
   `python -m unittest fantasy_projections.test_b07_finalization_idempotence -v`
   — **10 tests** (9 pass + B02 integration test skipped with explicit reason
   on isolated baseline because B02's historical completion resolver is not yet
   merged into this track).
3. **Targeted regression suite:** modules
   `test_b07_finalization_idempotence`, `test_finalization_asof`,
   `test_lock_in_evidence`, `test_prospective_sample`,
   `test_grading_consumers`, `test_game_set_coverage`,
   `test_projections.LockInDecisionTest`,
   `test_projections.RetentionTest`, `test_exact_weekly_probability`,
   `test_readiness`, `test_final_coverage`, `test_history_window`,
   `test_revision_store` — **192 tests, OK (1 skipped: B02 integration only)**,
   `96.806s`.
4. **Full suite:** `python -m unittest <all 68
   fantasy_projections.test_*.py module names>` from the track —
   **1,075 tests in `282.827s`, OK (8 skipped)**. (Track's
   `implementation/` directory was made owner-writable before this run so the
   existing `test_ml_replay_runner` temporary-copy fixture tests could write
   their copied bundles; no source behavior affected.)
5. **Syntax:** `python -m py_compile` on `lock_in.py`,
   `lock_in_migrations.py`, `__main__.py`, `retention.py`,
   `test_b07_finalization_idempotence.py` — OK.
6. **Patch check:** `patch --dry-run -p1` of the focused patch on a temporary
   copy of the four baseline source files — OK.
7. **Producer/consumer integration dry-run (temporary sandbox under
   `/tmp/opencode/`):** merged B07 with the then-current B02 track files
   (`final_coverage.py` SHA-256 `0c7ae3d0…`, `final_resolution.py`
   `d7f63d51…`, `history_window.py` `42c4f1ec…`) and B06 track files
   (`lock_in.py` `e2e78369…`, `lock_in_migrations.py` `c7e549e8…`,
   `__main__.py` `bed7d1d2…`; B06 schema v3 + B07 `ensure_result_schema`
   merged) using a three-way merge. Focused tests
   `test_b07_finalization_idempotence`, `test_lock_in_evidence`,
   `test_finalization_asof`, `test_prospective_sample` — **61 tests, OK
   (1 skipped: restored baseline DB unavailable in the temp sandbox)**,
   `3.767s`. This includes the B02 repeated-identical-final fixture passing
   (no skip) and B06 evidence verification/classification tests plus the
   B07 conditional `evidenceVerificationDisposition` assertions. A refreshed
   overlay against the then-latest B02 files (`final_coverage.py` SHA-256
   `00418e44…`, `final_resolution.py` `febcd104…`, `history_window.py`
   `42c4f1ec…`, `model.py` `c0362937…`, `thresholds.py` `6d4a7ed6…`) passed the
   same **61 tests in `3.418s`, OK (1 skipped baseline DB)**.
   **Note:** B02 was still running when this handoff was written, so the
   coordinator must rerun this integration contract test after final B02/B06
   reconciliation.

## 5. B02 / B06 / B05 / B08 handoff and blockers

- **B02 handoff:** `lock_in` consumes
  `final_resolution.final_completion_at(db, game_id, player_id, as_of)` and
  therefore B02's chronological coverage resolver without code changes.
  `test_b02_repeated_identical_final_fixture_integration` exercises the
  repeated-identical-final fixture (Dec 2 final 20, Dec 4 identical re-fetch,
  Dec 3 unblocked/repeat idempotent, Dec 1 pending, Dec 5 correction keeps
  Dec 3 original 20 and Dec 6 corrected 25, repeated Dec 3 after correction
  idempotent). It skips only with an explicit reason while B02 is absent and
  passed in the dry-run overlay. B02's later interval closure adds
  `verifiedCompletion.availabilityUntil`; B07 excludes that interval-end
  metadata from canonical identity so an exact earlier replay stays idempotent
  after a later correction.
- **B06 handoff:** B07 copies B06 decision evidence fields to finalize/
  grade_as_of outputs, calls optional
  `lock_in.decision_evidence_verification_disposition(decision)` when present
  and exposes it as `evidenceVerificationDisposition`, and enriches canonical
  `decisionEvidence` with verification/provenance fields so evidence revision
  or reclassification appends a distinct result revision while preserving
  original rows/claim/record times. Claim-only evidence stays unverified under
  B06 and never becomes authoritative through finalization. Contract consumed:
  `shared/contract/b06-evidence-verification-contract.{json,md}`.
- **B05 handoff:** immutable result/evidence cutoff history, revision
  identity, current-vs-historical result flags and B06 verification
  disposition are exposed for prospective gate consumers. No gate threshold or
  activation logic changed; candidates remain inactive.
- **B08 handoff:** no injury/refresh behavior changed. `retention.py`'s
  pending-decision latest-result ordering now prefers B07 `finalization_cutoff`
  when present (legacy fallback preserved).
- **Blockers:** none for B07 engineering. Isolated-track B02 integration test
  is expected to run after B02 is merged; coordinator reconciliation of
  `lock_in_migrations.py` should keep B06 schema v3, call
  `ensure_result_schema(db)` from the merged `migrate(db)`, and retain both
  modules' return metadata. Missing real-data/release evidence remains as in
  the audit and is unchanged by B07; no candidate activation is claimed.

## 6. Cleanup and preservation

Temporary probe databases/sandboxes under `/tmp/opencode/b07-*` and probe
scripts are removed during handoff after publishing the shared manifest/logs.
The baseline SQLite hash is unchanged; no main/plan/shared existing-file or
other-track files were edited. The track's `implementation/` directory was
made writable only to create this report/patch and logs under `manifest/b07-*`.
