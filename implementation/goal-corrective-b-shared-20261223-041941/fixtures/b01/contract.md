# B01 resolver/provenance contract handoff for B02

**Assignment:** B01 — Preserve observation-time appearance and feature intervals  
**Contract version:** `a13a-revision-store-1` (existing schema; B01 adds no DB migration)  
**Fixture:** `fixtures/b01/resolver_provenance_fixture.json`  
**Producer:** B01 track `fantasy_projections/service.py`, `revision_store.py`, `final_coverage.py`

This is a synthetic contract handoff for B02 final-completion history. It does
not certify real historical coverage or authorize activation.

## Observation-time resolver

1. Canonicalize the proposed observation time to aware UTC before any lookup
   or reconciliation (`revision_store.canonical_timestamp`). UTC-equivalent
   offset spellings denote one instant.
2. Resolve the version applicable at that observation with
   `revision_store.resolve_observation_predecessor(db, kind, game, subject,
   observed_at, resolver=...)` (or `RevisionResolver.resolve`). Intervals are
   half-open `[knownFrom, knownUntil)`: a version is eligible when
   `knownFrom <= asOf < knownUntil`; blank legacy `knownFrom == ""` is the
   earliest vintage.
3. A first observation before any version returns `future_unknown` or
   `missing`, `available=false`, `predecessorAvailable=false`,
   `predecessor=null`. Do not substitute a later current row as predecessor.
4. Resolver results include `provenanceStatus` / `provenance_status` and a
   structured `provenance` object (`status`, `source`, `verified`,
   `legacyBlank`, `backdated`, `knownFrom`, `knownUntil`, `revisionId`,
   `bodySha256`, `current`).
   - `verified`: accepted metadata (`verified=1`), known non-legacy source,
     explicit known-from instant, not legacy-blank.
   - `legacy_uncertain`: migrated/raw legacy rows (`legacy_pre_a13a`,
     `legacy_unknown`, unverified metadata, or blank legacy known-from). These
     rows are classified, never rewritten or promoted to verified.
   - `unavailable`: no eligible version (future_unknown, expired, missing).

## Writer interval rules (appearances and team games)

- Exact same-observation (`issued` canonical instant) same digest: idempotent
  `unchanged`/`duplicates`; differing digest: `RevisionConflictError` with
  `source_revision_conflicts` audit and no row changes.
- Forward correction (`current.known_from < issued`): close current into the
  prior revision interval `[old, issued)` and write the new current row; exact
  same body is unchanged.
- Time ordering precedes digest deduplication for earlier observations:
  - Unverified earlier observation (`verified_backdated=False` and no explicit
    verified source): `BackdatedRevisionError` with rejection audit, even if
    its body equals the later current version.
  - Verified earlier observation, no predecessor: insert revision interval
    `[issued, successor)` with provenance metadata, update
    `first_known_from` to the earliest supported start, keep later current row
    untouched.
  - Verified earlier differing body with predecessor: split predecessor at
    `issued`, insert `[issued, successor)`, preserve intermediate revisions.
  - Verified earlier identical body with predecessor: extend the predecessor
    interval to successor when needed; if already covered, no new duplicate
    row; repair missing/later coverage to earliest supported start. Never
    modify a later current row.
- Metadata (`source_revision_meta`) tracks canonical `known_from`/`known_until`,
  source, `verified`, `legacy_blank`, `backdated`; coverage tracks earliest
  supported `first_known_from`.
- Retention: normal refresh retains revisions; opt-in expiry records
  `source_revision_expirations` with digest/source and deletes matching meta.
  Pruning remains off by default.

## Field provenance used during reconciliation

`service._save_appearances` and `final_coverage.apply_official_final` resolve
the predecessor at observation time and pass its provenance to
`final_coverage.reconcile_row(old_row, incoming_row, old_provenance=...,
observed_at=...)`:

- Box/status/team fields come from the incoming observation; later box
  corrections never enrich an earlier body.
- `starter`: inherited only when present/non-null in an eligible verified
  predecessor; explicit/missing unknown stays unknown.
- `disciplineVerified`: only an explicit `true` in an eligible verified
  predecessor with matching `tf`/`ff` may be preserved; `false`/missing remains
  unknown/unverified.
- `quarter` / `periodCounts`: preserved only when structurally valid and, if
  `periodEvidence` is present, its group status is `verified`/`partial`
  (legacy valid arrays are labelled `preservedFrom` `legacy-unversioned`);
  explicit rejected/missing evidence is not carried.
- `closing`: preserved only when `closing.is_usable_closing` (current feature
  version reconciled) and compatible with the incoming box/quarter totals.
- Historical (`current=false`) predecessor with `legacy_uncertain` provenance
  is not used to enrich a backdated body. Forward corrections may still carry
  compatible field-level verified values from the current row and record the
  provenance status in the reconciliation report.
- `final_coverage.apply_official_final` now reconciles against the predecessor
  resolved at `now_iso` (not current coverage row bytes). B02 can build its
  final-completion state resolver on the same observation-time semantics.

## B02 consumption and integration order

- Apply B01 before B02 (Checkpoint F1). B01 changes `service.py`,
  `revision_store.py` and `final_coverage.py`; reconcile `service.py` hunks
  with B08 (injury/report disposition only) and B02's `final_coverage.py` /
  `final_resolution.py` / `history_window.py` changes.
- B01 adds **no new schema or migration**: existing
  `a13a_revision_store_v1` sidecar tables are sufficient. Legacy rows from
  baseline/migration remain `legacy_pre_a13a`/`verified=0` and classify as
  `legacy_uncertain`. B02 owns any new completion-history tables/migrations;
  apply migrations twice on a restored copy and verify integrity/FK and
  unchanged previous rows/snapshots.
- Use the fixture to assert observation-time lookup, provenance status,
  half-open intervals, first-known indicators, and unchanged later current
  rows. The fixture is synthetic and must not count as real coverage.
- Preserve default forecast/inactive candidates, strict Lock-In, Doubtful/Out
  zero, Sleeper bonuses, refresh-on-request, pruning-off default, and raw PBP
  temporary-only.
