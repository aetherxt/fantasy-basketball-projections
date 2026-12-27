# C22 retention UTC ordering contract (contract-only)

Assignment: C22 — Canonical UTC ordering for retention and appearance expiry.
Baseline: `fantasy-projections-baseline-goal-corrective-c-20261223-180348`.
Status: implementation contract/fixtures only; synthetic examples are not real
evidence, do not activate candidates and do not change scoring/defaults.

## Canonical timestamp identity

- Use the existing canonical UTC parser (`revision_store.parse_timestamp` /
  `optional_timestamp`), wrapped by the new `utc_order` helper module.
- Valid `Z`/offset/fractional timestamps parse to aware UTC instants; two
  equivalent offset spellings denote one instant. Naive values follow the
  existing migration/resolver convention (UTC). Blank/unparseable/unknown
  values return `None` and are never ordered lexically for deletion.
- Never rewrite stored snapshot/revision keys or payloads. Deletions address the
  exact stored primary key. Expiry audit writes retain canonical UTC text via
  `revision_store.record_expired_revisions`.
- Deterministic tie-break for equal instants is stored raw text (descending for
  latest-first selection, preserving previous canonical UTC SQL ordering).
- Date bucketing: cutoff calendar date is the UTC date of the actual forecast
  origin instant (`utc_order.utc_date_text`); appearance/game dates remain
  stored game-local dates. Date-only cutoffs retain the existing inclusive
  whole-date policy and are not rewritten to midnight timestamps.

## Snapshot retention (`retention.prune_snapshots`)

- Per `(league, roster)` keep the latest `keep` (default 24) **unique canonical
  instants** in ascending/descending UTC instant order. Equivalent offset
  spellings of one instant count as one immutable revision and both stored
  keys are kept together.
- Pending Lock-In decisions continue to protect their exact snapshot revision
  (matched by canonical instant) and referenced forecast IDs.
- Conflicting payloads at one canonical instant are all retained with an
  explicit warning and one idempotent `publication_conflicts` audit row
  (`resolution = equivalent_timestamp_payload_conflict_retained`).
- Unparseable snapshot timestamps are retained with explicit warnings and do
  not consume a latest-N valid slot.
- Additive result keys: `warnings`, `invalidIssued`, `conflictingIssued`,
  `retainedBeyondWindow`. Existing keys/types preserved.
- `retention.snapshot_timestamp_inventory(db, league=None, roster=None)` returns
  parsed valid/invalid rows and warnings for shared consumers.

## Appearance revision expiry (`scorecard.prune_appearance_revisions`)

- Earliest needed cutoff = minimum actual parsed instant across all retained
  snapshots across leagues/rosters plus any earlier pending-decision protected
  forecast origin (`snapshotRefs`/`inputRefs`/`playerIssuedKeys`/
  `revisionKeys`).
- If any retained snapshot has an unparseable issued timestamp, prune nothing,
  return 0 and emit explicit warnings.
- Candidate deletion only when the interval's exclusive end is valid and
  `known_until <= earliest_needed_cutoff` (parsed instants). Blank `known_from`
  is the documented legacy earliest vintage; unparseable `known_from`/
  `known_until` or blank `known_until` rows are retained with explicit warnings.
- Equivalent canonical start timestamps with differing payloads are all
  retained with warnings and an idempotent `source_revision_conflicts` audit row
  (`resolution = equivalent_timestamp_payload_conflict_retained`).
- Unfrozen threshold-grid cutoffs are normalized to canonical UTC cutoff
  identity; `preserve_grid_evidence` materializes evidence using UTC cutoff
  dates. Revisions still active at a missing-evidence cutoff (date < cutoff UTC
  date, parsed interval covers effective cutoff instant) stay protected. Frozen
  `scorecard_thresholds` rows and existing grid evidence remain untouched.
- Deletion is transactional (nested savepoint) with
  `revision_store.record_expired_revisions(..., reason =
  "opt_in_prune_before_oldest_retained_snapshot")`; retry deletes 0 and does not
  duplicate audit. Default return remains integer deleted count for backwards
  compatibility. Optional `report={}` / `prune_appearance_revisions_with_report`
  returns `deleted`, `protected`, `candidateRows`, `expiredRows`,
  `invalidTimestampRowsRetained`, `conflictingRowsRetained`,
  `earliestNeededCutoff`, `snapshotCount`, `warnings`.

## Scorecard ordering/cutoffs

- `_snapshot_revisions`, `_input_revisions`, `_snapshot_draws_for_revision`,
  `update_scorecard` revision processing and `_load_record_bundle_meta`/
  `matching` sort/compare via canonical instants; valid canonical UTC order is
  unchanged.
- `_issued_key` delegates to canonical parser; `_origin_iso` uses canonical UTC
  ISO text; `_revision_identity` continues to deduplicate equivalent origin
  spellings.
- `_unfrozen_grid_contexts`, `_store_grid_evidence`, `_grid_evidence` normalize
  full timestamp cutoffs to canonical UTC text while preserving date-only
  cutoffs; `_grid_for` uses the UTC cutoff date for strict earlier appearance
  date selection. `_known_by_cutoff` compares parsed UTC instants (date-only
  cutoffs keep UTC-date inclusive policy; invalid/unknown values return False;
  blank legacy known_from remains earliest).

## Service helpers

- `service._backfill_appearance_coverage` selects canonical earliest known
  vintage (blank legacy earliest, valid parsed earliest, deterministic invalid
  fallback) and only inserts missing coverage rows, preserving existing rows.
- `service.snapshot` selects latest/as-of revisions by parsed UTC instant with
  deterministic raw-text tie-break for equivalent stored spellings.
- `service._cleanup_form_states_for_retained_snapshots`:
  - if any retained snapshot timestamp is invalid: skip deletion with warning;
  - when `prune_snapshots` reports protected/conflicting/retained-beyond-window
    rows: exact retained-snapshot canonical identity mode (form-state `as_of`
    canonical instant must equal a retained snapshot instant; raw text cutoff is
    not used; invalid form-state `as_of` retained with warning);
  - otherwise delete only parseable form states older than the actual earliest
    retained snapshot instant across all scopes; invalid `as_of` retained with
    warning.
  - report exposed as `snapshot_prune["formStateCleanup"]` and merged into
    `snapshot_prune["warnings"]`; normal refresh still never prunes compact
    appearance/feature/event revisions; retention defaults unchanged.

## Input retention (`input_retention`)

- Revision/versioned expiry compares parsed UTC instants; same-instant
  versioned ties and invalid timestamp rows are never expired (invalid emits
  explicit warnings in run/kind reports and coverage; `invalidVersionRows`
  reported). Equivalent-offset explicit intervals use parsed start/end.
- `_simple_table_stats` computes canonical min/max version timestamps in Python
  (no SQL lexical MIN/MAX) and reports `invalidVersionRows`.
- Snapshot pins and grid-fallback pins use parsed UTC instants/UTC cutoff dates;
  dry-run remains strictly read-only and expiry defaults remain off.

## Revision store compatibility hardening

- `revision_store.safe_normalize_known_from` and resolver load/resolve/history
  preserve unparseable legacy raw keys as diagnostics instead of raising.
  No schema tables/columns/migrations were added by C22.

## Cross-assignment seams

- **C05** decision history: pending decision snapshot refs/forecast origins are
  included in snapshot and appearance cutoff protection; decision/result rows
  are never deleted; latest-result pending selection compares parsed UTC
  cutoffs/recorded times. `lock_in.py` as-of resolver can reuse canonical
  `utc_order`/`revision_store` parsing.
- **C09** historical completion/cutoff: retained snapshot appearance versions
  stay queryable; threshold grid cutoffs use UTC dates and canonical keys;
  frozen/unfrozen grid evidence unaffected; C09 owns outcome completion logic.
- **C15** history: history reads resolve via shared canonical revision resolver;
  earliest retained snapshot evidence is preserved and game-local appearance
  dates are not converted by C22.
- **C17** role event revisions: C22 does not change the role event schema;
  `role_events` versioned expiry already orders parsed `known_from`, preserves
  same-instant equivalent-offset ties and retains invalid rows with warnings,
  providing a compatible seam for C17's append-only revisions.

## Unchanged policy/defaults

- Rolling snapshot keep=24; snapshot/draw/compact pruning opt-in rules
  unchanged; draw/appearance/compact expiry off by default.
- Scoring weights/formula, model default (`quarter-role-closing-6`),
  strict `FPTS > scoreToBeat`, Doubtful/Out zero, official constraints,
  no auto-fit, no candidate activation, existing records preserved.
