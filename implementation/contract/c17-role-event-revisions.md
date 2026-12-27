# C17 — Role event observation-time revisions contract (v1)

**Contract version:** `c17-role-event-revisions-1`
**Migration:** `c17_role_event_revisions_v1` (store version `1`)
**Published by:** C17 (`role_events.py`, `service.add_role_event`, `replay_origin.EvidenceIndex`, `service.player_history`)
**Fixture:** `fixtures/c17/role_event_revision_fixture.json` (synthetic contract-only, never real evidence)
**Downstream consumers:** C01, C08 (context), C10b, C11, C15b, C22

## 1. Storage and identity

The legacy `role_events` table keeps its original five columns
`(player, effective_date, event_type, known_from, body)` and remains readable
for older callers/tests. It now mirrors the latest documented body for
compatibility. The authoritative append-only store is `role_event_versions`:

| Column | Meaning |
| --- | --- |
| `player`, `effective_date`, `event_type` | Documented event entity fields. |
| `claimed_known_from` | Canonical claimed publication time (`knownFrom` in body); raw/blank legacy text preserved. |
| `known_from` | Effective availability start used by the resolver (half-open inclusive). `''` means unknown legacy time (not applied at timed cutoffs). |
| `known_until` | Exclusive end of the version interval (`NULL` = current open interval). |
| `observed_at` | Actual observation time; `''` when no observation time was supplied/proven (legacy and initial compatibility entries). |
| `recorded_at` | Actual local import/recording timestamp; `''` for pre-migration legacy rows. |
| `source`, `verified` | Source label and explicit verification flag. Ordinary user input remains `verified=0`. |
| `legacy`, `legacy_blank` | Migration/legacy markers. |
| `provenance`, `availability_basis` | Truthful source/observation quality and basis. |
| `body_sha256`, `revision_id` | Semantic canonical JSON SHA-256 and deterministic `role-rev-<24hex>` identity. |
| `body` | Unchanged compressed documented event body. |

Primary key: `(player, effective_date, event_type, claimed_known_from, known_from)`.
Documented identity key is `(player, effective_date, event_type, claimed_known_from)`;
`known_from` distinguishes append-only observation versions (same-key same-time
differing content is a conflict, never an overwrite). Audit tables:
`role_event_conflicts`, `role_event_rejections`, `role_event_migrations`.

Timestamps are canonical aware UTC ISO-8601 (`+00:00`); intervals are
`[known_from, known_until)` and were never lexically compared in C17. Existing
`role_events` rows/notes are copied into the sidecar as legacy versions
(`legacy=1`, `observed_at=''`, `recorded_at=''`) without modification or
deletion; migration is idempotent.

## 2. Writer semantics (`service.add_role_event` / `role-event` CLI)

Signature additions (all optional, backward compatible):

- `observed_at`: actual observation time of this documented input (timezone-aware ISO).
- `recorded_at`: local recording timestamp (default now; stored separately).
- `verified_backdated`: explicitly independently verified earlier observation.
- `source`: provenance label; `verified_publication`/`verified_backdated_source` etc. mark verified only when explicit.

CLI flags: `--observed-at`, `--recorded-at`, `--source`, `--verified-backdated`
on the existing `role-event` command.

Rules:

1. Validate player ID, event type, effective date, timezone-qualified
   `knownFrom`, `endDate >= effectiveDate`, and `knownFrom` date not after
   effective date (except `trade`). Same-date `knownFrom == effectiveDate` and
   `endDate == effectiveDate` are valid.
2. `knownFrom` in the body remains the **claimed publication time**. It is not
   silently promoted to actual observation time or verification.
3. Initial user-documented input with no explicit `observed_at` retains the
   documented `knownFrom` availability interval for compatibility, but is
   labelled `provenance=documented_claim_unverified`, `evidenceQuality=documented_claim_unverified`,
   `verified=false`, `observed_at=null`.
4. Explicit ordinary observation: `known_from = max(claimed_known_from, observed_at)`
   (never before publication and never before actual observation). A future
   publication claim remains hidden until `claimed_known_from`.
5. Later corrections without explicit `observed_at` use the actual recording
   time (`recorded_at`), never the old claimed time, so earlier origins retain
   the prior version. Corrections of earlier effective dates are allowed
   without relabelling time.
6. `verified_backdated=True` (or explicit verified source) may populate an
   earlier interval starting at the verified claimed publication time while
   preserving later versions and the later legacy mirror (B01 semantics).
7. Exact same observation/content retry (same documented key, availability
   instant and semantic body) is idempotent. Same availability instant with a
   differing body records `role_event_conflicts` and raises
   `RoleEventConflictError`. An unverified observation older than the current
   version records `role_event_rejections` and raises
   `RoleEventBackdatedError`. Genuine later changed content appends a new
   version and closes the prior interval; the original body/note is preserved.

## 3. Shared as-of resolver

Module `fantasy_projections.role_events`:

- `resolve_model(db, as_of, player=None)` → `{events, eventsByPlayer, provenance, unknownEvents}`
- `resolve_records(records, as_of, player=None)` / `resolve_rows(rows, as_of, player=None)` for in-memory fixtures/version timelines
- `resolve_events(db, as_of, player=None)`
- `load_version_rows(db)` (sidecar + unmirrored legacy rows; read-only)
- `revision_history(db, player=None, effective_date=None, event_type=None)`
- `event_is_available(event, as_of)` / `event_availability_timestamp(event)`
- `provenance_with_extra_events(provenance, extra_events, derived_trade_count=None)`

Selection: group by documented key; select the unique version active at exact
`as_of` (`known_from <= as_of < known_until`), latest start deterministically
if malformed overlaps. Rows with missing/unparseable time (`known_from=''`) are
never selected; they increment `manualEventsMissingKnownFrom`, populate
`unknownEvents`, set `strictPointInTime=false`, and cause
`ROLE_EVENT_KNOWN_FROM_UNKNOWN_LEGACY` approximation when role events are
included. Verified authority requires explicit source verification, an actual
availability timestamp, and a matching selected version — never merely
`strictPointInTime=True` with missing `knownFrom`.

Selected event output preserves original body fields and adds: `claimedKnownFrom`,
`availableFrom`, `availableUntil`/`knownUntil`, `observedAt`, `recordedAt`,
`revisionId`, `roleEventRevisionId`, `bodySha256`, `source`, `verified`, `legacy`,
`legacyBlank`, `provenanceStatus`, `evidenceQuality`, `availabilityBasis`,
`current`, `interval`.

Provenance labels / `evidenceQuality` mapping:

| `provenanceStatus` | `evidenceQuality` | Verified | Meaning |
| --- | --- | --- | --- |
| `verified_publication` | `verified_publication` | true | Explicit verified publication/earlier observation. |
| `recorded_observation` | `recorded_observation` | false unless explicit | Availability from actual observation/recording time. |
| `documented_claim_unverified` | `documented_claim_unverified` | false | User-supplied claimed `knownFrom` only (initial compatibility or future publication). |
| `legacy_unverified_claim` | `documented_claim_unverified` | false | Migrated/direct legacy row with valid claimed time. |
| `legacy_unverified_date_only_claim` | `date_level_approximation` | false | Legacy date-only publication claim. |
| `legacy_unknown_time` | `unknown` | false | Missing/unparseable time preserved only as diagnostic. |
| `derived_conservative_bound` | `derived_conservative_bound` | false | Derived trade from team change. |

Resolver provenance carries: `manualEventsKnown`, `manualEventsMissingKnownFrom`,
`eventsFutureExcluded`, `eventsSupersededVersions`, `eventsSelected`,
`eventsVerified`, `eventsLegacyUncertain`, `eventsDerived`,
`selectedEventRevisionIds`, `selectedEventVersionDigest`, `eventVersions`
(selected version metadata), `unknownEvents`, `hasUnknownTimeEvents`,
`knowledgeStatus`, `strictPointInTime`, `reason`, current/historical counts and
`sourceQualityCounts`.

**Selected-version digest (C11 cache identity):**

```
canonical_sha256({
  "contractVersion": "c17-role-event-revisions-1",
  "revisions": [
    {"revisionId": ..., "bodySha256": ..., "availableFrom": ...},
    ... sorted by (player, effectiveDate, type, revisionId)
  ]
})
```

Future corrections that only close an earlier version's `knownUntil` do not
change the digest for an origin still selecting the same version. Selected
derived trades are merged with `provenance_with_extra_events` and included.

## 4. Consumer wiring in C17

- `EvidenceIndex._role_events_at`: uses the shared DB/in-memory resolver; exposes
  selected versions in `evidence["roleEvents"]` / `evidence["sources"]["roleEvents"]`.
- `service.player_history`: resolves events at snapshot `issuedAt`, returns
  additive `roleEventProvenance`.
- `form` (`_event_known`), `player_outputs.normalize_restrictions` (additive
  version metadata), `player_schedule` (snapshot/DB event loading, trade
  availability) use effective availability and fail closed on missing time.
- `form_replay.LocalRollingOriginBuilder`: resolves all stored versions at the
  exact issue time; provenance reports selected revisions/digest.
- `calibration.replay_cases`: resolves all supplied event version rows at each
  case origin; future-known corrections never enter historical role/HMM fits.
- `ml_features._role_event_member`: uses selected availability/revision/body
  hash and provenance quality; unverified documented/legacy claims map to
  `unknown` with explicit labels; stored selected revision id is
  `roleEvents:<revisionId>`. Derived team-change events keep the historical
  body-identity member format (with availability raised to the actual
  appearance revision source time) to preserve existing contract-fixture
  identities while still exposing event-level `revisionId`/`sourceRevisionId`.
- `ml_minutes.load_role_event_cap_events` / `find_applicable_cap`: loads sidecar
  versions read-only, enforces availability intervals and superseded-version
  exclusion.
- Derived team changes use the earlier-known appearance revision and
  `availableFrom = max(next-day noon UTC after game date, actual appearance
  revision known_from)`, with `sourceRevisionId` and
  `provenanceStatus=derived_conservative_bound` (never verified publication).

## 5. Downstream handoff

### C01 — source identity/completeness

Consume selected role-event version identity rather than raw current rows:
`revisionId` (mapped by `_role_event_member` to `roleEvents:<revisionId>` for
stored versions; derived trades retain the historical body-identity member
format), `bodySha256`, `availableFrom`/`availableUntil`, `observedAt`,
`verified`, `evidenceQuality`, `provenanceStatus`. `evidence["sources"]["roleEvents"]`
provides `eventVersions`, `selectedEventRevisionIds`,
`selectedEventVersionDigest`, quality counts and unknown diagnostics.
Ordinary user-supplied `knownFrom` alone / migrated legacy rows are
non-authoritative (`documented_claim_unverified`, mapped to `unknown` by
`_role_event_member`); only explicit verified sources are authoritative.
Do not require additional coaching inputs; a genuine no-role-event history is
explicitly `no_events_known_at_origin`.

### C10b — released calibration origin context

For every case origin call `role_events.resolve_model(db, origin)` or
`resolve_rows(all_version_rows, origin)`; do not filter only by claimed
`knownFrom`, and do not use the refresh-origin selected list as if it were
historical. `resolve_origin_membership` and derived trade selection use the same
availability rules. Missing-time events are excluded with explicit diagnostics.

### C11 — prefix-fit cache identity

Include `sources.roleEvents.selectedEventVersionDigest` (and/or the selected
revision IDs/body hashes) in `prefix_calibration` / block-fit caches whenever
role events are consumed, including role context in `calibration.replay_cases`.
The digest changes only when the selected event version for that origin changes
(new body/revision/availability start), not merely because a future correction
closes an older interval. Use the same identity for negative/failed fits.

### C15b — weekly highs, floor reference and role summaries

Use only applicable restrictions selected at the snapshot/case cutoff (the
resolver path already feeds `service.player_history` →
`model.history`/`player_outputs`). Restriction entries now carry additive
`availableFrom`, `availableUntil`, `observedAt`, `revisionId`, `bodySha256`,
`provenanceStatus`, `evidenceQuality`, `verified`. Exclude future-known
corrections from qualifying weeks, floor reference minutes and role comparison
counts; never treat unknown-time legacy events as authoritative restrictions.
Preserve the existing local user notes/role input utility and existing
weekly/role response keys.

### C22 — retention semantics

Treat `role_event_versions` as the authoritative append-only event revision
store with entity key `(player, effective_date, event_type, claimed_known_from)`,
inclusive `known_from`, exclusive `known_until`, canonical UTC timestamps and
`body_sha256`/`revision_id`. `role_events` is the legacy projection/notes table
that must remain preserved. Retention/expiry must sort/compare actual UTC
instants, protect intervals required by retained snapshots/decisions/manifests,
record explicit expiry audit with original note/body preservation, retain
unknown/unparseable-time rows with diagnostics, and keep pruning off by
default. C17 did not change retention policy or prune any rows; the opt-in
input-retention registry should include `role_event_versions` when C22
integrates event expiry (existing `role_events` registry behavior remains
compatible).

## 6. Limitations / real evidence

The fixture and all C17 tests are synthetic/contract-only. The frozen baseline
database contains `role_events=0`; there are no real documented role/restriction
events or historical observation vintages to validate real-model effect or
calibration improvement. No activation, scoring/default change, refresh
behavior change, pruning enablement or raw-PBP persistence was performed.
