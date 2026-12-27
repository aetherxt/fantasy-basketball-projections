# C25 — Authoritative training-label source snapshot and fallback contract

**Assignment:** C25 (second post-merge corrective goal, run stamp
`20261223-180348`)
**Source contract version:** `c25-training-label-source-1`
**Frozen source manifest version:** `c25-training-label-source-manifest-1`
**Outcome payload digest version:** `c25-outcome-payload-digest-1`
**Compatible snapshot wire version:** `pit-ml-training-label-snapshot-1`
**Shared fixtures:** `fixtures/c25/` (synthetic contract fixtures only)
**Manifest:** `manifest/c25-training-label-source-binding-manifest-*.json` + `.sha256`

All shared fixtures are **synthetic/contract-fixture structural data only**.
They never represent real player/game evidence, real OOF validation, release
authority or model activation. Defaults, scoring rules, constraints and
inactive/default models are unchanged.

## 1. Scope and core rule

A real/authoritative training label must be produced from actual independently
identifiable retained outcome revision records (`appearances` /
`appearance_revisions` rows through `OutcomeRevisionStore`) or a frozen
verified export manifest that preserves exact revision IDs, original
game/player/date/scoring identity, actual row content digest, source
observation ID, known-from/until interval and evidence quality/authority and can
be checked against retained source/revision evidence.

Explicit `revisionKnownFrom`, coherent box/status fields, self-asserted
`authoritative`, or an outcome ID are **not** proof of authority. The legacy
no-revision-store fallback now emits only explicitly diagnostic snapshots,
with time limits and score evidence labels, and **never** real training
authority or real OOF validation. With `require_authoritative=True` it yields
zero primary/authoritative outcomes and precise missing-source reasons.

## 2. Source validation (`ml_features.py`)

### `OutcomeRevisionStore`

Retained source rows are validated at collection:

- body/source row identity (`game`, `player`, `date`) must agree with the
  store key; the content digest is the canonical SHA-256 of the stripped row
  body (`revisionBodySha256`/`bodySha256`);
- revision identity is `appearances:<hash>` / `appearance_revisions:<hash>`
  derived from source table + row content + known-from/until interval (never
  invented from `outcomeId`);
- `sourceObservationId` binds source table, identity, body digest and interval;
- recorded non-date-only `known_from` in UTC is required for authoritative
  quality `recorded_observation`; blank, date-only or invalid timestamps are
  diagnostic `date_level_approximation`/`unknown` and never authoritative;
- `known_from < targetDate`, invalid `known_from`, non-positive/invalid
  `known_until` interval, unknown source table, identity conflicts and
  conflicting duplicate revision identities are recorded as `sourceIssues`
  and excluded from authoritative selection;
- C02 fixture markers in source containers/rows mark the whole store
  diagnostic (`sourceEvidenceKind`: `contract_fixture` / `synthetic_fixture` /
  `diagnostic_fixture`), and cannot be relabeled real;
- `store.connection` preserves an optional read-only SQLite connection for the
  C09 completion gate; `store.summary()` reports source contract/evidence
  kind/fixture markers/source validation issue counts/digest.

Descriptor/outcome fields added/preserved: `revisionId`, `revisionSource`,
`revisionBodySha256`, `sourceObservationId`, `revisionAvailableAt`,
`revisionKnownFrom`, `revisionProvenance` (source, revisionId,
sourceObservationId, sourceContractVersion, bodySha256, availability, quality,
sourceIssues, rowFixtureMarkers, ...), `sourceIssues`, `rowFixtureMarkers`,
`authoritative`, `diagnosticOnly`.

### `build_training_label_snapshot(source=None, *, fit_cutoff, ...)`

Signature-compatible additions: `evidence_kind=None`, `source_verifier=None`,
`retained_source=None`. `source` or `store` may be a retained
`OutcomeRevisionStore`/rows/SQLite connection or a validated frozen source
manifest (`manifestVersion == c25-training-label-source-manifest-1`).

When built from a real retained source, the snapshot carries a C25 source
binding and `authoritative=True` only when every primary outcome has valid
recorded source metadata, matching row/body/observation identity, known time
within the fit cutoff, scoring evidence under the supplied exact weights
(unless unscored structural snapshot is later bound by fit weights), and
consistent per-entry league/season identity. Date-only/blank/provisional/DNP
distinctions remain explicit (provisional is in `provisionalScoringCohort`,
date-only in `diagnosticCohort`, DNP non-played outcomes are never zeroed).
Fixture/contract/diagnostic evidence kinds force non-authoritative diagnostic
snapshots (`sourceEvidenceKind`, `sourceFixtureMarkers`, `C02_FIXTURE_SOURCE_
DIAGNOSTIC_ONLY`, `diagnosticOnly=True`).

Optional C09 completion gate: when the store holds a SQLite connection whose
`final_game_coverage` table has rows, `final_resolution.completion_check_at`
(or baseline `final_completion_at`) is consulted at the fit cutoff; blocked
completion increments `counts["completionBlockedExcluded"]` and excludes the
label.

### Frozen source manifest

- `build_training_label_source_manifest(source=None, *, verified=True, evidence_kind=None, generated_at_utc=None)`
  returns a compact reproducible manifest: manifest/source contract versions,
  source kind/evidence kind/fixture markers/synthetic flags, generation time,
  store digest, sorted entries containing `rowBody`, `revisionId`,
  `sourceObservationId`, `revisionBodySha256`, identity, known-from/until raw +
  resolved interval, dateOnly/evidenceQuality/authoritative/diagnostic flags,
  source issues and fixture markers, verification block and
  `sourceManifestSha256`.
- `validate_training_label_source_manifest(manifest, *, source=None, verifier=None, require_verified=True)`
  recomputes hashes/identities/row digests, rejects duplicates, invalid rows,
  unverified manifests, fixture manifests conferring real authority, and
  conflicts with a supplied retained source/store or verifier. Returns
  `valid`, `authoritative`, `diagnosticOnly`, `evidenceKind`, `fixtureMarkers`,
  `entries`, `issues`, `reasons`.

### Snapshot validation

- `validate_training_label_snapshot(snapshot, *, fit_cutoff=None, training_cases=(), scoring_weights=None, source=None, verifier=None, require_authoritative=False, allow_diagnostic=True, expected_league=None, expected_season=None, context=...)`
  independently recomputes:
  - cutoff consistency (`fitInformationCutoff*`, `latestAllowedInputAvailability`);
  - member set equality (`outcomes` keys == `outcomeIds` ==
    `trainingOutcomeIds`, no duplicate members);
  - snapshot hash from canonical core fields + source entries + scoring/scope;
  - each source entry's revision ID/body hash/observation ID/identity/known
    interval/quality against canonical row/metadata recomputation, outcome
    payload digest and reconstruction from `rowBody`;
  - aggregate `inputs`, `maxInputAvailability`, authority flags and fixture/
    diagnostic source claims;
  - scaling/version identity and computed label values (`c25_label_value`,
    A17/C10a-compatible `labelStatus`/`labelValue`);
  - league/season identity consistency and optional expected scope;
  - training case IDs/outcome IDs/identity/scoring binding;
  - optional external retained source/store or frozen manifest/verifier.
  Caller-rehashed summaries do not bypass payload/source checks. A filtered
  subset view (forest/counts projection) must preserve the original full
  snapshot hash in `sourceBinding.fullSnapshotSha256` and every retained
  outcome is revalidated against its source entry. Old/legacy snapshots without
  `sourceContractVersion`/source binding are rejected with
  `incompatible_training_label_source_contract` or
  `missing_training_label_source_binding`.
- `filter_training_label_snapshot_subset(snapshot, used_outcome_ids)` produces
  a consumer projection preserving full snapshot identity.
- `validate_training_label_snapshot(... require_authoritative=True)` raises
  `ValueError` with `.training_label_validation` when not valid/authoritative.
  With `require_authoritative=False`, explicitly diagnostic snapshots return
  `valid=True`, `authoritative=False`, `diagnosticOnly=True`,
  `structuralValidationOnly=True` where applicable.

### Snapshot schema highlights

Top-level: `snapshotVersion`, `sourceContractVersion`, `revisionContractVersion`,
`cutoffContractVersion`, cutoff fields, `sourceKind`, `sourceEvidenceKind`,
`sourceFixtureMarkers`, `scoringVersion`, `scoringWeights`,
`scoringWeightsSha256`, `scoringEvaluated`, `leagueId`, `season`,
`outcomeSetSha256`, `inputsSha256`, `sourceBinding`, `outcomes`, `outcomeIds`,
`trainingOutcomeIds`, `diagnosticCohort`, `provisionalScoringCohort`,
`dateRange`, `maxInputAvailability`, `maxInputAvailabilitySource`,
`maxInputAvailabilityEvidenceQuality`, `authoritative`, `diagnosticOnly`,
`inputs`, `counts`, `revisionStoreSummary`, `snapshotSha256`.

`sourceBinding`: `contractVersion`, `sourceKind`, `sourceManifestVersion`,
`sourceManifestSha256`, `sourceStoreDigest`, `sourceStoreSummary`,
`memberOutcomeIds`, `entries`, scoring/scope/fixture/evidence fields,
`snapshotSha256`, `fullSnapshotSha256`; diagnostic unbound fallbacks additionally
carry `rejectedCandidates` and `diagnosticReasons`.

Each source entry: `sourceContractVersion`, `sourceTable`, `revisionId`,
`revisionBodySha256`, `sourceObservationId`, `rowBody`, `gameId`, `playerId`,
`targetDate`, `outcomeId`, `knownFromRaw`, `knownUntilRaw`, `knownFrom`,
`availableAt`, `knownUntil`, `dateOnly`, `evidenceQuality`, `authoritative`,
`diagnosticOnly`, `approximationLabels`, `cohortTag`, `current`, `status`,
`playedVerified`, `sourceIssues`, `rowFixtureMarkers`,
`outcomePayloadSha256`, `outcomePayloadDigestVersion`, `scoringVersion`,
`scoringWeightsSha256`, `scoringEvaluated`, `leagueId`, `season`,
`labelStatus`, `labelValue`, `resultState`, `gradeAvailability`,
`scoringEvidenceStatus`, `disciplineVerified`, `sourceKind`, and optional
`bindingMode`/`diagnosticClaimedKnownFrom`/`diagnosticReasons` for diagnostic
unbound outcomes.

## 3. Fallback diagnostic path (`ml_replay._fallback_training_label_snapshot`)

Signature-compatible additions: `evidence_kind=None`,
`include_diagnostic_cohort=False`, `source_verifier=None`.

- Never produces authoritative labels or `recorded_observation` inputs.
- `require_authoritative=True`: primary `outcomes`/`outcomeIds`/
  `trainingOutcomeIds`/`inputs` are empty; rejected candidates/reasons are
  reported in `sourceBinding.rejectedCandidates`, `diagnosticReasons`,
  `diagnosticCohort` and counts:
  `missingAuthoritativeTrainingLabelSourceCount`,
  `unboundOutcomeRejectedCount`, `missingSourceRevisionIdCount`,
  `missingSourceRevisionProvenanceCount`, `missingRevisionKnownFromCount`,
  `dateOnlyRevisionClaimCount`, `laterRevisionThanFitCutoffExcluded`.
- `require_authoritative=False`: explicit diagnostic snapshot
  (`sourceKind="diagnostic_unbound_outcomes"`, `authoritative=False`,
  `diagnosticOnly=True`, `realTrainingAuthority=False`,
  `realOofValidation=False`, `diagnosticTimeLimit=latestAllowed...`), with
  `evidenceQuality="unknown"`/`date_level_approximation`, score evidence labels,
  and outcomes lacking a valid claimed `revisionKnownFrom`, identity or basic
  structure excluded. Fixture-marked outcomes get
  `sourceEvidenceKind` fixture/diagnostic disposition. It is usable only for
  non-promoting fixture/diagnostic paths.

## 4. Fit manifest binding producer/consumer seam (`ml_replay.py`)

- `build_corrected_fit_manifest(..., scoring_weights=None, label_source=None,
  source_verifier=None, evidence_kind=None, expected_league=None,
  expected_season=None)` validates any caller-supplied snapshot (and optional
  `revision_store`/`label_source`/verifier) before building the manifest. A
  valid source-bound manifest records:
  - top-level `trainingLabelSnapshotVersion`, `trainingLabelSnapshotSha256`,
    `trainingLabelSourceContractVersion`, `trainingLabelSourceKind`,
    `trainingLabelSourceEvidenceKind`, `trainingLabelRevisionMembershipSha256`,
    `trainingLabelScoringVersion`, `trainingLabelScoringWeightsSha256`,
    `trainingLabelCaseIdsSha256`, `trainingLabelComputedValuesSha256`;
  - `trainingLabelBinding`: contract/snapshot/full snapshot hash, subset flag,
    source kind/evidence kind/sourceBindingVerified, source manifest hash,
    revision membership hash and `revisionOutcomeIds`, computed label values
    hash and values, training outcome IDs/hash, training case IDs/hash,
    scoring version/weights hash, league/season, max input availability,
    authority/diagnostic flags, fixture markers and source/diagnostic reasons;
  - `trainingLabelValidation`: structural/authority validation summary.
- `validate_fit_manifest_label_binding(manifest, *, snapshot=None,
  fit_cutoff=None, scoring_weights=None, training_cases=(), source=None,
  verifier=None, require_authoritative=False, context=...)` rejects legacy
  manifests lacking `trainingLabelBinding` (for real/authoritative use) with
  `missing_fit_manifest_training_label_binding`, checks snapshot/member/
  revision/scoring/case hashes against the independent snapshot validator and
  returns `{valid, issues, reasons, authoritative, binding}`; raises with
  `.label_binding_validation` on mismatch.
- `run_corrected_replay` validates the caller/rebuilt snapshot and the fit
  manifest label binding (including independent retained source when supplied)
  before fitting or scoring; old incompatible real artifacts are rejected with
  explicit reasons.
- `_make_corrected_fit_manifest` / `_fit_manifest_for_block` /
  `_snapshot_for_cutoff` propagate scoring weights and label source through
  normal corrected split-manifest construction.
- `build_corrected_split_manifest(..., store=...)` uses source-bound snapshots;
  with unbound/blank labels strict training membership remains empty/
  non-authoritative and normal `build-corrected-features --require-authoritative`
  output reports zero authoritative cases rather than accepting unbound labels.

## 5. Real evidence blocker (explicit, unchanged)

Main/current restored data still lacks genuine source-verified historical
training-label authority for all required labels: the real DB has zero
`final_game_coverage` / `final_player_coverage` rows (C09 final completion
evidence unavailable), many current `appearances` rows have blank
`known_from`, and there is no independently verified frozen real label-source
export manifest. Therefore **real corrected candidate fit/export remains
blocked**; C25 engineering tests prove structural source binding and refusal
using synthetic fixtures only. No real training, OOF validation, promotion,
activation or default model change was performed. A reviewer must assess real
comparison availability independently; no fabricated labels/OOF are provided.

## 6. Consumer handoff (C01/C02/C09/C10a/C24 and C19–C23/B04)

- **C01**: case feature/source completeness remains in
  `validate_case_input_provenance`; C25 label source validation is independent
  and both must pass for authoritative fit/export.
- **C02**: fixture markers propagate through store/snapshot/fit manifest
  (`sourceEvidenceKind`, `sourceFixtureMarkers`, `fixtureMarkers`,
  `diagnosticOnly`, `structuralValidationOnly`); fixture-only stores/snapshots
  are diagnostic and cannot be relabeled real. `ml_evidence_kind` fixture
  disposition must override any verifier for authority.
- **C09**: `build_training_label_snapshot` optionally calls
  `final_resolution.completion_check_at` when a retained DB connection has
  final coverage rows; blocked completion excludes labels with
  `completionBlockedExcluded`. Consumers keep C09 completion gates for
  evaluation/grading.
- **C10a/C24**: snapshot entries carry `labelStatus`/`labelValue` (A17/C10a
  classifier semantics), scoring version/weights hash, league/season identity.
  Callers can pass `expected_league`/`expected_season` for strict scope
  binding; no cross-league misattribution is allowed.
- **C19a/C19b**: selectors must consume only source-bound snapshots/validated
  fit manifests; call `validate_training_label_snapshot` and
  `validate_fit_manifest_label_binding`; unbound/no-store real labels return
  zero eligible rows/blocks with explicit reasons. Preserve non-promoting
  synthetic fixture paths (`evidence_kind` synthetic/contract_fixture;
  `synthetic_only`, `diagnosticOnly`, `syntheticOnly` artifact flags).
- **C20**: owns separate verified opportunity denominator/unit proof; C25 label
  binding does not substitute for opportunity evidence.
- **C21a/C21b**: earlier-label tuning/calibration must resolve labels from the
  frozen retained source/validator at the exact block cutoff, binding actual
  revision IDs/body hashes/label values (`revisionOutcomeIds`,
  `computedLabelValues`, `revisionMembershipSha256`); never use current outcome
  map or late corrections for earlier selection. Missing proof excludes labels.
- **C23a/C23b**: donor/residual pools require source-bound earlier labels and
  fit manifests; reject missing/date-only/unbound labels, exact revision
  membership and scoring identity in donor/residual ledgers; preserve
  diagnostic-only fixture behavior.
- **B04 ensemble fit ledger**: bind fit manifests including
  `trainingLabelBinding`/snapshot/revision/scoring/case IDs to consumed-input
  ledgers; reject legacy manifests lacking C25 binding for real/authoritative
  use and preserve diagnostic contract-fixture mode.
- **Head consumers**: count/direct/forest/minutes/shooting/composer real paths
  refuse unbound labels (shared fallback returns zero primary labels; fit
  manifest builder/validator reject invalid caller snapshots/bindings). A
  non-promoting synthetic fixture compatibility path remains for existing
  CLI/bundle tests and is explicitly labelled synthetic/not real.
