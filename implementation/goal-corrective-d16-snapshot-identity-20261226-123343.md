# D16 — Resolve equivalent and conflicting snapshot identities consistently

**Assignment:** D16 — Resolve equivalent and conflicting snapshot identities consistently (`plan/next-model-improvements.md` lines 117–121; [dispatch brief](goal-corrective-d-dispatch-brief-20261225-181422.md)).
**Status:** implementation complete in isolated track; no main source/plan edits; no candidate activation.
**Baseline:** run stamp `20261225-181422`; `fantasy_projections/subagent_work/fantasy-projections-baseline-goal-corrective-d-20261225-181422`; source tree SHA-256 `06697e766a6374be93e3655c5ffb99e4ddad8584ca7fd5cb6f9cc7c8a43f36dd` (282 files); plan SHA-256 `6cc08c85175fe881e3dec80a80f9b50f1386d06a0ad0868242137db95885d178`.
**Track:** `fantasy_projections/subagent_work/fantasy-projections-track-goal-corrective-d16-20261225-181422`.
**Focused patch:** `implementation/goal-corrective-d16-patch-20261226-123343.diff` (SHA-256 `00f6827bac840c130d9cf8ddbd15276f54057f1dd28e6af50de9be4bf8d938ad`; 7 changed files: 5 modified source files + 1 new resolver module + 1 new focused test module).

## 1. Scope and defect fixed

Saved snapshot lookup was implemented independently in each consumer and disagreed on malformed timestamps, equivalent UTC/offset spellings, distinct bodies at one canonical instant, and rows whose stored `issued` key disagreed with the snapshot payload `issuedAt`. Before D16:

- `service.snapshot` ordered raw rows by parsed key but ignored payload timestamps and conflicts, silently returning one body (or a row/payload-disagreeing body) without any conflict status.
- `lock_in._snapshots` crashed on a malformed stored `issued` key (`ValueError: snapshot issued must be a timezone-qualified ISO 8601 timestamp`) even when a valid older snapshot existed. Explicit `forecastIssuedAt` requests matched any of row/payload timestamps, so a row stamped 11:00 holding a 13:00 payload was accepted by an explicit 11:00 request while implicit noon selection excluded it.
- Conflicting bodies at one canonical instant were both enumerated by `scorecard._snapshot_revisions`; `service.snapshot` chose lexically while Lock-In/weekly-gate chose by insertion/canonical key, so consumers disagreed and reversed insertion could change the winner.
- Durable `publication_identity` evidence was not consulted; a published body lost to a lexically larger conflict row.
- Retention deleted a row/payload-conflict row once it fell outside the rolling window without recording identity-conflict evidence.

Expected/after (implemented): one canonical resolver (`snapshot_identity.py`) resolves every retained snapshot row to `(league, roster, canonical UTC issued instant)` identities. Equivalent timestamp spellings of one semantic body resolve as one identity while preserving both stored keys/bodies. Distinct bodies at one instant, row/payload timestamp disagreement, malformed stored keys, malformed payload `issuedAt` and undecodable bodies produce specific `SNAPSHOT_*` conflict/ineligible codes unless durable published `publication_identity` evidence (matching key/canonical instant, semantic body digest and payload `issuedAt`) resolves one body. Implicit/as-of selection may return an older valid snapshot only with explicit fallback labels/skipped-candidate metadata; exact-explicit requests never fall back and pass the same eligibility checks. Roster/player views, Lock-In record/finalize, scorecard/replay enumeration, weekly-gate baseline resolution, `revision_status` and retention all use the resolver. No stored row, key or body is rewritten.

**Reproduction probe** (`/tmp/opencode/d16-probe.py`, synthetic contract-only temporary SQLite fixtures; run from baseline then track with the pinned environment):

```bash
cd <baseline-or-track-root>
OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 NUMEXPR_NUM_THREADS=2 \
PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=. \
/home/aether/Documents/fantasy/fantasy-projections/fantasy_projections/.venv/bin/python \
/tmp/opencode/d16-probe.py
```

Before (frozen baseline), relevant output:

```text
== 1. row stamped 11:00 holding a 13:00 payload, query at noon ==
service.snapshot@noon      tag='future_payload' issuedAt='2026-12-01T13:00:00+00:00' resolution=None
lock_in implicit@noon      tag='older' issuedAt='2026-12-01T08:00:00+00:00' resStatus=None fallback=None labels=None
lock_in explicit@11:00     tag='future_payload' issuedAt='2026-12-01T13:00:00+00:00' resStatus=None fallback=None labels=None
weekly_gate exact@11:00    tag='future_payload'
scorecard snapshot tags    ['f-future_payload', 'f-older']
retention.revision_status  {'status': 'available', 'code': None, 'source': 'snapshot'}
== 2. malformed stored timestamp beside a valid older snapshot ==
lock_in implicit@noon      ERROR ValueError code=None msg='snapshot issued must be a timezone-qualified ISO 8601 timestamp'
== 3. conflicting UTC/offset bodies at one instant, reversed insertion order ==
order=ab service.snapshot   tag='conflict_a' issuedAt='2026-12-02T04:00:00+05:00' resolution=None
order=ab lock_in implicit   tag='conflict_b' issuedAt='2026-12-01T23:00:00+00:00' resStatus=None fallback=None labels=None
order=ab weekly_gate exact  tag='conflict_b'
order=ab scorecard tags     ['f-conflict_a', 'f-conflict_b']
== 4. conflicting bodies resolved by durable publication identity ==
order=ab service.snapshot   tag='conflict_a' issuedAt='2026-12-02T04:00:00+05:00' resolution=None
== 5. actual retention expiry and conflict retention beyond window ==
prune conflict row         {'deleted': 1, 'retained': 1} remaining ['2026-12-01T11:00:00+00:00'] identityConflicts 0 audit 0
```

After (track), same probe:

```text
== 1. row stamped 11:00 holding a 13:00 payload, query at noon ==
service.snapshot@noon      tag='older' issuedAt='2026-12-01T08:00:00+00:00' resolution=('fallback_older_valid', True, 'SNAPSHOT_ROW_PAYLOAD_TIMESTAMP_CONFLICT', ['OLDER_VALID_SNAPSHOT_FALLBACK_AFTER_INELIGIBLE_LATEST'])
lock_in implicit@noon      tag='older' issuedAt='2026-12-01T08:00:00+00:00' resStatus='fallback_older_valid' fallback=True labels=['OLDER_VALID_SNAPSHOT_FALLBACK_AFTER_INELIGIBLE_LATEST']
lock_in explicit@11:00     ERROR SnapshotIdentityError code=SNAPSHOT_ROW_PAYLOAD_TIMESTAMP_CONFLICT
weekly_gate exact@11:00    tag=None status='unavailable_conflict' code='SNAPSHOT_ROW_PAYLOAD_TIMESTAMP_CONFLICT'
weekly_gate exact@13:00    tag=None status='unavailable_conflict' code='SNAPSHOT_ROW_PAYLOAD_TIMESTAMP_CONFLICT'
scorecard snapshot tags    ['f-older']
retention.revision_status  {'status': 'conflict', 'code': 'SNAPSHOT_ROW_PAYLOAD_TIMESTAMP_CONFLICT', 'source': 'snapshot_identity'}
== 2. malformed stored timestamp beside a valid older snapshot ==
service.snapshot@noon      tag='older_valid' issuedAt='2026-12-01T08:00:00+00:00' resolution=('available_degraded', False, None, ['MALFORMED_SNAPSHOT_ROWS_SKIPPED'])
lock_in implicit@noon      tag='older_valid' issuedAt='2026-12-01T08:00:00+00:00' resStatus='available_degraded' fallback=False labels=['MALFORMED_SNAPSHOT_ROWS_SKIPPED']
lock_in explicit@09:30     ERROR SnapshotIdentityError code=SNAPSHOT_ISSUED_TIMESTAMP_INVALID
weekly_gate exact@09:30    tag=None status='unavailable_ineligible' code='SNAPSHOT_ISSUED_TIMESTAMP_INVALID'
== 3. conflicting UTC/offset bodies at one instant, reversed insertion order ==
order=ab service.snapshot   ERROR SnapshotIdentityError code=SNAPSHOT_IDENTITY_CONFLICT
order=ab lock_in implicit   ERROR SnapshotIdentityError code=SNAPSHOT_IDENTITY_CONFLICT
order=ab weekly_gate exact  tag=None status='unavailable_conflict' code='SNAPSHOT_IDENTITY_CONFLICT'
order=ab scorecard tags     []
(order=ba identical)
== 4. conflicting bodies resolved by durable publication identity ==
order=ab service.snapshot   tag='conflict_b' issuedAt='2026-12-01T23:00:00Z' resolution=('available_degraded', False, None, ['SNAPSHOT_IDENTITY_CONFLICT_RESOLVED_BY_PUBLICATION_IDENTITY'])
order=ab lock_in implicit   tag='conflict_b' issuedAt='2026-12-01T23:00:00+00:00' resStatus='available_degraded' fallback=False labels=['SNAPSHOT_IDENTITY_CONFLICT_RESOLVED_BY_PUBLICATION_IDENTITY']
order=ab weekly_gate exact  tag='conflict_b' status='available_degraded'
(order=ba identical)
== 5. actual retention expiry and conflict retention beyond window ==
service.snapshot asOf t1+  ERROR LookupError
lock_in implicit t1+30m    ERROR LookupError
lock_in explicit t1        ERROR ForecastRevisionExpired code=FORECAST_REVISION_EXPIRED
weekly_gate exact t1       tag=None status='unavailable_missing' code='SNAPSHOT_REVISION_NOT_FOUND'
retention.revision_status  {'status': 'expired', 'code': 'FORECAST_REVISION_EXPIRED'}
prune conflict row         {'deleted': 0, 'retained': 2} remaining ['2026-12-01T10:00:00+00:00', '2026-12-01T11:00:00+00:00'] identityConflicts 1 audit 1
```

**Implemented.** Added `snapshot_identity.py` and routed `service.snapshot`, `lock_in` (`_snapshots`, `_select_snapshot`, `_snapshot_for_decision`, record `snapshotSelection`), `scorecard` (`_snapshot_revisions`, `_snapshot_draws_for_revision`), `weekly_gate._snapshot_row`/`_resolve_baseline_forecast`, `retention.revision_status` and `retention.prune_snapshots` through it. Added the focused regression module `test_d16_snapshot_identity.py` (8 tests).

## 2. Changed files

| Path | Change |
| --- | --- |
| `fantasy_projections/snapshot_identity.py` | **New.** Canonical snapshot identity resolver: row parsing/digests, durable `publication_identity` matching, conflict/ineligible statuses, equivalent-key merging, fallback/explicit selection, typed `SnapshotIdentityError`, read-only conflict evidence. |
| `fantasy_projections/service.py` | `snapshot` uses `snapshot_identity.lookup_snapshot` (deep-copied payload, additive `snapshotResolution` only when degraded/fallback/conflict-resolved); `public_meta` exposes `snapshotResolution`. |
| `fantasy_projections/lock_in.py` | `_entry_from_identity`; `_snapshots`/`_snapshot_matches_issued`/`_select_snapshot`/`_snapshot_for_decision` use resolver; explicit and implicit selection share identity rules; additive resolution fields in recorded `snapshotSelection`. |
| `fantasy_projections/scorecard.py` | `_snapshot_revisions` enumerates only eligible canonical identities (equivalent spellings once; conflicts/ineligible excluded); `_snapshot_draws_for_revision` consults only eligible identities. |
| `fantasy_projections/weekly_gate.py` | `_snapshot_row` resolves exact revision through resolver (4-tuple selection); `_resolve_baseline_forecast` reports specific `snapshot_identity_conflict`/`snapshot_identity_ineligible` + `snapshot_identity_reason:<CODE>` blockers and additive `snapshotIdentityResolution`. |
| `fantasy_projections/retention.py` | `prune_snapshots` detects identity conflict/ineligible groups, retains all conflicting rows beyond window, records audit (`identityConflicts`, resolution `snapshot_identity_conflict_retained`/existing conflict resolution, idempotent); `revision_status` uses exact resolver selection and returns `conflict`/`ineligible` statuses with `snapshotResolution`. |
| `fantasy_projections/test_d16_snapshot_identity.py` | **New.** 8 focused regression tests (931 lines; synthetic contract fixtures). |

## 3. Implementation contract

- **Contract version:** `snapshot_identity.CONTRACT_VERSION = "d16-snapshot-identity-1"` (returned in `resolve_snapshot_rows`, selection/resolution metadata and Lock-In `snapshotSelection`).
- **Identity key:** `(league, roster, canonical UTC issued instant)` parsed with the shared `utc_order.parse_instant` / `revision_store.parse_timestamp` UTC parser (D07/C22). Equivalent stored spellings (`Z`, `+00:00`, non-UTC offsets, fractional seconds) at one instant belong to one group.
- **Rows are never rewritten.** `snapshots` keys and packed bodies stay byte-for-byte unchanged; read paths never insert into `publication_conflicts`/`source_revision_conflicts`. **No schema or migration was added**; existing `snapshots`, `publication_identity`, `publication_conflicts` and `source_revision_conflicts` tables are reused read-only (retention keeps its existing writer for conflict audit rows).
- **Specific reason codes:** `SNAPSHOT_ISSUED_TIMESTAMP_INVALID` (unparseable stored `issued`), `SNAPSHOT_BODY_INVALID` (undecodable/non-object body), `SNAPSHOT_PAYLOAD_ISSUED_TIMESTAMP_INVALID` (malformed payload `issuedAt`), `SNAPSHOT_ROW_PAYLOAD_TIMESTAMP_CONFLICT` (row key and payload `issuedAt` disagree), `SNAPSHOT_IDENTITY_CONFLICT` (distinct bodies at one canonical instant / conflicting sibling), `SNAPSHOT_REVISION_NOT_FOUND` (missing explicit/as-of revision). `SnapshotIdentityError` subclasses `ValueError` with `.code`, `.status` (`conflict`/`ineligible`), `.details`, `.issuedAt`, `.leagueId`, `.rosterId`; CLI error JSON includes them.
- **Resolution labels:** `EQUIVALENT_TIMESTAMP_SAME_BODY_RESOLVED_AS_ONE_IDENTITY`, `OLDER_VALID_SNAPSHOT_FALLBACK_AFTER_INELIGIBLE_LATEST`, `CONFLICTING_SNAPSHOT_CANDIDATE_AT_SAME_INSTANT_SKIPPED`, `MALFORMED_SNAPSHOT_ROWS_SKIPPED`, `SNAPSHOT_ROW_PAYLOAD_TIMESTAMP_CONFLICT_RESOLVED_BY_PUBLICATION_IDENTITY`, `SNAPSHOT_IDENTITY_CONFLICT_RESOLVED_BY_PUBLICATION_IDENTITY`.
- **Equivalent same-body identity:** all stored keys reported in `storedKeys`/`equivalentStoredKeys`; representative key is deterministic and insertion-order independent (prefers the stored key equal to canonical ISO text, else lexicographically smallest stored key); group status `eligible` with label.
- **Durable publication identity resolution:** a row is resolved only by a `publication_identity` row with status `published`, matching stored key or canonical instant, matching canonical semantic body digest (`revision_store.publication_digest`) and equivalent `payload_issued_at`. Exactly one distinct durable digest can resolve a group; otherwise distinct bodies/row-payload disagreement stay conflict/ineligible (pending/unpublished/mismatched identities do not resolve).
- **Selection statuses/basis:** `available`, `available_degraded`, `fallback_older_valid`, `unavailable_conflict`, `unavailable_ineligible`, `unavailable_missing`; bases `explicit_request`, `implicit_latest`, `implicit_as_of`, `fallback_older_valid`. `fallback` only occurs for implicit/as-of selection with `allow_fallback=True` and newer visible conflicted/ineligible candidates; it is labelled with `fallback=True`, `fallbackReason` code, skipped-candidate summaries and `selectedIssuedAt` of the older valid identity. Exact/explicit requests (`lock_in` explicit `forecastIssuedAt`, `weekly_gate._snapshot_row`, `retention.revision_status`) disable fallback and never substitute a later or different revision. Explicit selection applies the same identity eligibility checks as implicit selection (both row key and payload instant of a conflicted row fail with its specific code).
- **Cutoff/explicit parsing:** `normalize_instant` requires timezone-qualified ISO timestamps; naive strings/datetimes and malformed values raise `ValueError` (consistent with `service.ts`/Lock-In/weekly-gate contracts). `select_snapshot` rejects combining `as_of` and explicit request.
- **Missing-value/legacy behaviour:** a payload without `issuedAt` uses the stored row instant (legacy compatible); a payload without/with parsed `issuedAt` equal to the row instant is eligible; unparseable stored rows are listed in `invalidRows` and never order/consume selection or retention windows.
- **Consumer fields:** `service.snapshot` returns the unchanged payload copy plus additive `snapshotResolution` only when degraded/fallback/resolved (exposed by `public_meta`); ordinary valid snapshots keep the previous shape. Lock-In `snapshotSelection` adds `contractVersion`, `resolutionStatus`, `selectionBasis`, `selectedStoredIssued`, `selectedStoredKeys`, `equivalentStoredKeys`, `fallback`, `fallbackReason`, `resolvedByPublicationIdentity`, `rowPayloadTimestampConflictResolved`, `labels`, `skippedCandidates` while preserving existing mode/selection fields. Weekly-gate snapshot info adds `storedIssuedKey`/`storedIssuedKeys`/`equivalentStoredKeys`/`resolutionStatus`/`resolvedByPublicationIdentity`, baseline adds `snapshotIdentityResolution`. Retention `revision_status` available/missing/expired shapes are preserved with additive `snapshotResolution`/`equivalentStoredKeys`/`selectedStoredIssued`; identity conflicts return `status` `conflict`/`ineligible` plus `code`/`error`/`detail`/`snapshotResolution`. Retention `prune_snapshots` adds `identityConflicts` and retains conflict/ineligible groups beyond window with idempotent audit rows.

## 4. Verification commands and results

All commands used the pinned Python `/home/aether/Documents/fantasy/fantasy-projections/fantasy_projections/.venv/bin/python` from the track root with `OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 NUMEXPR_NUM_THREADS=2 PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=.` (abbreviated `<pinned> -m unittest ...`).

| Command | Result |
| --- | --- |
| `<pinned> -m unittest fantasy_projections.test_d16_snapshot_identity -v` | `Ran 8 tests in 1.669s` — **OK** |
| `<pinned> -m unittest fantasy_projections.test_retention_utc fantasy_projections.test_revision_store fantasy_projections.test_c04_weekly_gate_binding` | `Ran 48 tests in 16.366s` — **OK** |
| `<pinned> -m unittest fantasy_projections.test_lock_in_evidence fantasy_projections.test_b07_finalization_idempotence fantasy_projections.test_c05_decision_evidence_asof` | `Ran 50 tests in 16.401s` — **OK** |
| `<pinned> -m unittest fantasy_projections.test_thresholds` | `Ran 20 tests in 1.411s` — **OK** (first sandbox run hit `PermissionError` only when the existing test bound its ephemeral 127.0.0.1 loopback server; rerun with loopback permission passed all 20) |
| `<pinned> -m unittest` 11 targeted `test_projections` snapshot/retention/Lock-In/scorecard tests (`ProjectionTest.test_prospective_scorecard_survives_snapshot_expiry`, `test_scorecard_persists_pending_revisions_and_late_finals_after_expiry`, `test_official_status_revision_excludes_older_forecast_before_and_after_expiry`, `test_matched_comparisons_search_retained_revisions_for_comparable_leads`, `test_unfrozen_grid_evidence_is_preserved_before_pruning`; `RetentionTest.test_pending_decisions_protect_revisions_and_report_expired_semantics`, `test_pending_snapshot_refs_protect_without_forecast_ids_and_multi_model_expiry`; `LockInDecisionTest.test_lock_in_exact_revision_selection_and_no_later_forecast`, `test_lock_in_revision_expired_errors_preserve_decision_and_results`, `test_lock_in_cli_record_list_finalize_and_expired_error`; `VersionedIdentityAndMatchingTest.test_direct_and_persistent_apis_agree_on_identity_revisions_and_coverage`) | `Ran 11 tests in 4.977s` — **OK**; the remaining targeted loopback HTTP test `LockInDecisionTest.test_task2_cli_api_shared_resolver_and_snapshot_expiry_immutability` passed separately (`Ran 1 test in 14.594s` — **OK**, loopback permission required) |
| `<pinned> -m py_compile fantasy_projections/snapshot_identity.py fantasy_projections/lock_in.py fantasy_projections/retention.py fantasy_projections/service.py fantasy_projections/weekly_gate.py fantasy_projections/scorecard.py fantasy_projections/test_d16_snapshot_identity.py` | **PY_COMPILE_OK** |
| `python3 .../subagent_work/d-goal-tools/make_patch.py <baseline> <track> implementation/goal-corrective-d16-patch-20261226-123343.diff` | `wrote ... (131623 bytes); 7 changed files` (5 M, 2 A) |
| `sha256sum implementation/goal-corrective-d16-patch-20261226-123343.diff` | `00f6827bac840c130d9cf8ddbd15276f54057f1dd28e6af50de9be4bf8d938ad` |
| fresh baseline copy `/tmp/opencode/d16-applycheck`: `git apply --check <patch>`, `git apply <patch>`, `diff -r <fresh-copy>/fantasy_projections <track>/fantasy_projections` | `APPLY_CHECK_OK`, `APPLIED_OK`, `DIFF_R_OK` |

## 5. Regression coverage

`fantasy_projections/test_d16_snapshot_identity.py` (8 tests, synthetic temporary SQLite fixtures under `/tmp/opencode/d16-test-*`, auto-cleaned):

1. **Equal-instant same-body equivalence (both insertion orders)** — offset and `Z` spellings of one body resolve to one identity with both keys/bodies preserved, deterministic representative key, `EQUIVALENT_TIMESTAMP_SAME_BODY_RESOLVED_AS_ONE_IDENTITY` label, degraded `snapshotResolution` from `service.snapshot`, one Lock-In `_snapshots` entry, implicit and equivalent-spelling explicit Lock-In agreement, weekly-gate exact resolution, one scorecard revision, and retention keeping both keys together with no conflict/audit.
2. **Conflicting UTC/offset bodies with reversed insertion order** — both orders give `SNAPSHOT_IDENTITY_CONFLICT` across `service.snapshot` (latest and as-of), implicit and explicit Lock-In, weekly-gate `_snapshot_row`, empty scorecard enumeration; raw stored bodies preserved; retained older valid snapshot yields identical explicitly labelled fallback (`fallback_older_valid`, `fallbackReason=SNAPSHOT_IDENTITY_CONFLICT`, skipped candidates) in both orders; durable `publication_identity` for one body resolves to that published body with `SNAPSHOT_IDENTITY_CONFLICT_RESOLVED_BY_PUBLICATION_IDENTITY` and reports the other stored key as skipped (both orders, both keys retained).
3. **Row stamped 11:00 holding a 13:00 payload queried at noon** — conflict at row instant with `SNAPSHOT_ROW_PAYLOAD_TIMESTAMP_CONFLICT`, no future-payload leak; `service.snapshot` at noon/14:00/latest, implicit and explicit Lock-In at 11:00 and 13:00, weekly-gate exact 11:00/13:00, scorecard exclusion and `revision_status` at 11:00/13:00 all agree on the specific conflict status; with an older valid snapshot, noon returns that older snapshot as labelled fallback while explicit 11:00/13:00 still fail; durable publication identity at the row instant resolves the row/payload conflict (`rowPayloadTimestampConflictResolved`, `SNAPSHOT_ROW_PAYLOAD_TIMESTAMP_CONFLICT_RESOLVED_BY_PUBLICATION_IDENTITY`), all readers serve the resolved body, and the resolved identity expires normally once beyond retention window with no conflict audit.
4. **Malformed timestamps/bodies/payload `issuedAt`** — unparseable stored `issued`, non-gzip body, gzip non-object body and `"garbled"` payload `issuedAt` are reported as `SNAPSHOT_ISSUED_TIMESTAMP_INVALID`/`SNAPSHOT_BODY_INVALID`/`SNAPSHOT_PAYLOAD_ISSUED_TIMESTAMP_INVALID`; implicit selection/roster lookup/Lock-In skip them with explicit labels/skipped candidates instead of crashing; explicit/weekly-gate/revision-status report ineligible/conflict codes; payload without `issuedAt` uses stored row instant (legacy compatible); a database containing only malformed rows returns specific ineligible status everywhere.
5. **Actual retention expiry** — after `prune_snapshots(keep=1)` deletes the older valid row, `service.snapshot(as_of=...)` and implicit Lock-In raise missing (`LookupError`), explicit Lock-In raises `FORECAST_REVISION_EXPIRED`, weekly-gate exact request reports `unavailable_missing`/`SNAPSHOT_REVISION_NOT_FOUND` and `_resolve_baseline_forecast` reports `forecast_snapshot_revision_expired_or_missing`/`absent_retention_evidence`, scorecard enumerates only the retained revision, and `revision_status` returns `expired`.
6. **Conflict/ineligible rows retained beyond window with audit** — an equivalent-instant distinct-body conflict and a row/payload-conflict row older than the kept window are both retained (all raw bytes preserved) with `identityConflicts` entries for `SNAPSHOT_IDENTITY_CONFLICT` and `SNAPSHOT_ROW_PAYLOAD_TIMESTAMP_CONFLICT`, warnings, two audit rows (`equivalent_timestamp_payload_conflict_retained` and `snapshot_identity_conflict_retained`) and idempotent retry (no duplicate audit).
7. **Public entry points agree** — `service.snapshot`/`roster_view`/`player_view`/`public_meta`, CLI `projections` (roster) and `player-lookup` (individual) all return the same older fallback payload/`fallback_older_valid`/`fallbackReason` and exclude the conflicted body; Lock-In implicit record stores the fallback selection metadata and `lock_in.finalize` succeeds on the exact recorded older revision; explicit Lock-In conflict request raises the specific code, explicit older request records an `available` selection; `weekly_gate._resolve_baseline_forecast` on the recorded decision returns no blockers and the same snapshot row, while a conflicted-instant decision yields `snapshot_identity_conflict` + `snapshot_identity_reason:SNAPSHOT_ROW_PAYLOAD_TIMESTAMP_CONFLICT`.
8. **Resolver contract, cutoffs, explicit requests and read-only** — contract version/reason helpers, naive datetime/string rejection, explicit and as-of cutoff selection, missing explicit request never substitutes a later revision (`laterRevisionExists=True`, `neverSelectsLaterRevision`), combining `as_of`+request rejected, `selection_error` typed details, and no row/audit writes from resolution/selection.

## 6. Limitations, handoff and merge instructions

- **Dependencies / integration order:** D16 uses the baseline shared `utc_order` parser (C22) and `revision_store.publication_identity`/`publication_conflicts` evidence. It does not require another assignment's code to apply, but should be integrated alongside **D07** (UTC parsing/canonical ordering) and **D12** (cutoff vs publication availability) as the roadmap requires. Recommended order: merge D07 and D12 first, then apply D16 and reconcile shared-file hunks; rerun D16 tests plus D07/D12 tests. D07 currently does not modify `utc_order.py`, so no parser conflict is expected; if its snapshot-ordering/`absence_pilot`/`final_coverage`/`replay_labels` changes are present, preserve its canonical stored-key reporting (D16 does not alter those modules).
- **D12 publication contract coordination:** D16 treats existing `publication_identity` rows (status `published`, canonical instant, semantic digest, payload `issuedAt`) and conflict audit rows as *identity* evidence only; it does not define forecast cutoff vs first-publication eligibility. D12 has extensive edits in `revision_store.py`, `lock_in.py`, `service.py`, `scorecard.py`, `weekly_gate.py`, `replay_origin.py`, `readiness.py`, `lead_calibration_replay.py`, `lead_fit_evidence.py`. Shared-file collision points to reconcile at function level:
  - `service.py`: `snapshot()` (D16 replaced raw query with `snapshot_identity.lookup_snapshot` and added `snapshotResolution`; D12 likely touches snapshot/publication availability and refresh nearby) and `public_meta()` (`snapshotResolution` additive field). Preserve D12's publication-availability fields and D16 resolution labels together; if D12 adds a publication gate to snapshot visibility, apply it before/inside identity selection rather than bypassing the resolver.
  - `lock_in.py`: D16 hunks in `_entry_from_identity`/`_snapshots`/`_snapshot_matches_issued`/`_select_snapshot`/`_snapshot_for_decision` and the `snapshotSelection` block inside `record()`. D12 also edits `lock_in.py` (snapshot/publication handling) — reconcile `_select_snapshot` and record snapshot metadata carefully; D12's publication cutoffs must not reintroduce per-consumer raw snapshot queries.
  - `scorecard.py`: D16 changed `_snapshot_revisions` and `_snapshot_draws_for_revision` only; keep D12/D24/D26 edits elsewhere in the file.
  - `weekly_gate.py`: D16 changed `_snapshot_row` (return tuple now 4 elements) and `_resolve_baseline_forecast` (specific identity blockers + `snapshotIdentityResolution`); D12 has a small weekly_gate hunk — reconcile around these functions.
  - `retention.py`: D16 changes `prune_snapshots` conflict detection/retention and `revision_status` snapshot resolution; no other D assignment listed as sharing this file in D12's midway, but integration coordinator should check any retention ownership overlap (e.g. D09/D26) at the function level.
- **D14 API documentation:** D16 adds additive fields `snapshotResolution` (public snapshot payload/`public_meta`), `snapshotIdentityResolution` (weekly-gate baseline), and additive Lock-In `snapshotSelection` fields. Existing `openapi.json` response schemas generally allow additional properties; coordinate with D14 when validating refreshed/legacy payloads so the additive fields are documented/allowed and conflict error codes (`SNAPSHOT_*`) are not rejected.
- **Other consumers deliberately unchanged:** `replay_origin.EvidenceIndex` retains its separate C24/D01b snapshot-scope selection contract (it was not rerouted through `snapshot_identity`); `scorecard._unfrozen_grid_contexts` retains its raw retention-protection scan to preserve existing grid-evidence pruning behaviour (verified by `test_retention_utc.test_grid_cutoff_utc_date_and_unfrozen_evidence_pruning`). `final_coverage`, `absence_pilot`, `replay_labels`, `readiness` snapshot reads remain their owners' (D07/C24) code. If the coordinator wants replay_origin scope rejection diagnostics to emit D16 codes, that is a follow-up integration task, not implemented here.
- **Coordinator reruns:** full test suite after merge; specifically `fantasy_projections.test_d16_snapshot_identity`, `test_retention_utc`, `test_revision_store`, `test_c04_weekly_gate_binding`, `test_lock_in_evidence`, `test_b07_finalization_idempotence`, `test_c05_decision_evidence_asof`, `test_thresholds`, plus the targeted `test_projections` snapshot/retention/Lock-In tests above (and D07/D12/D14 tests after reconciliation). Verify `retention.prune_snapshots` conflict-audit idempotence on restored legacy DB copies and that `_snapshot_row`'s 4-tuple has no other callers (grep confirmed only weekly_gate line ~1681 in this track).
- **Portable reproduction command** (from integrated source root, pinned Python/PYTHONPATH):
  ```bash
  OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 NUMEXPR_NUM_THREADS=2 \
  PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=. <pinned-python> -m unittest \
  fantasy_projections.test_d16_snapshot_identity -v
  ```
  Expected `Ran 8 tests ... OK`; probe expected key lines as in §1 (conflict/fallback codes rather than silent selection).
- **Limitations / missing real-data verification:** all new regression data are synthetic contract fixtures; no real-data, network, historical replay or candidate activation was performed. The new CLI integration test invokes the public CLI via subprocess (no network); existing loopback HTTP tests required loopback permission in this restricted sandbox. No schema/migration was added; no main DB was written. Temp scratch paths `/tmp/opencode/d16-*` were removed after verification (probe outputs were captured before cleanup).

Only this report and the focused patch were written in main `implementation/`; no main source, `plan/`, main DB, backups, frozen baseline, other tracks, `d-goal-tools` or roadmap edits were made.
