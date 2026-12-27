# C11 content-state cache identity contract

**Contract version:** `c11-prefix-fit-cache-1`
**Status:** Synthetic contract/fixture publication; implementation complete on
the isolated C11 track; real evidence absent; no activation.
**Classification:** `synthetic_contract_only_not_real_evidence`.

## 1. Purpose and defect

`EvidenceIndex.evidence(..., calibration_mode='prefix')` previously keyed the
prefix calibration fit by scoring/model version, latest history date (`through`)
and scoring hash. A coherent later correction on the same date (row 19 known
2026-12-12T01:00Z, corrected row 17 known 14:00Z) was fitted at origin 16:00
(17/17) and then wrongly reused when querying origin 13:00 (history 19 but
probe 17, one fit total). `EvidenceIndex.fit_prefix_models` used
`id(histories)`/`id(team_history)` and calibration block caches used
`id(histories), id(team_history), id(role_events), block_days`; released Python
ids or in-place mutations could alias different vintages.

## 2. Cache identity algorithm

Every cache key uses a deterministic SHA-256 of canonical JSON material:

```
cacheKey = sha256(canonical JSON {
  identityVersion, contractVersion, fitKind, config, content
})
```

* `content` contains digests/counts only for the exact consumed state:
  normalized sorted histories (row body, availability metadata, revision/body
  hashes, closing/quarter/period features inside rows), normalized sorted team
  rows, normalized pace map, role events plus C17
  `selectedEventVersionDigest`, injuries plus C08 `revisionDigest`/policy/
  availability, C10b opportunities/provenance when consumed, and applicable
  schedule revision/boundary identity.
* `config` contains canonical cutoffs (origin/fitInformationCutoff, through,
  bound, blockOrigin/blockDay/exclusiveCutoff), scoring values/version/
  provenance, model/feature versions, fit kind/mode, retrospective vs
  contemporaneous execution labels, policy, sorted ablations, include flags,
  C10a contract versions/label source, C24 scope and the index source-revision
  token. `strictProspective=false`, `fitExecution=computed_during_call_not_an_archived_artifact`
  and `artifactAvailability=null` keep fit execution distinct from actual
  observation/as-issued artifact availability.
* Inputs are sorted and canonicalized; identical content in fresh containers
  reuses a cache hit; mutating a consumed row/team/pace/role/injury in place or
  mutating a copied container changes the digest and misses; reused Python
  object ids cannot alias because `id()` is never keyed. Negative/empty/error
  fits are cached under the same correct identity.
* Cache keys/identity diagnostics store only digests, counts and small config;
  raw histories/team rows/pace/role/injury tables are never copied into cache.
* Lifetime is the `EvidenceIndex` instance or caller-supplied shared
  `model_cache`. `EvidenceIndex.source_revision_token()` binds the loaded
  source revision bodies/availability; a new index is a new snapshot and a
  source state change requires a new index (normal refresh/replay paths create
  one). `replay_cases`/reports memoize block models per block within one call
  to avoid rehashing the same slice for every case; shared model caches still
  recompute content identity on each new call.

## 3. Consumers and diagnostics

* `EvidenceIndex.evidence(calibration_mode='prefix')`:
  key tuple `("prefix_calibration", "c11-prefix-fit-cache-1", scoringVersion,
  modelVersion, through, computedScoringVersion, identity.cacheKey)`.
  Diagnostics are attached to `calibration.fitIdentity`,
  `calibration.fitAttempt`, `calibration._artifact` (`fitIdentity`,
  `fitIdentityVersion`, `cacheHit`, `cacheStatus`), `calibrationSelection`
  (`fitIdentity`, `fitAttempt`, `cacheHit`, `cacheStatus`, `fitCutoff`,
  `source`, `retrospective`, `strictProspective`) and `unavailable` entries.
  The C10a bridge detects C10a fit parameters/constants and passes
  `fit_information_cutoff=origin_iso`, `fit_cutoff_source="replay_origin"`,
  `label_source=db`, and a diagnostics dict.
* `EvidenceIndex.fit_prefix_models`: per-kind key
  `("prefix_fit", "c11-prefix-fit-cache-1", kind, cutoffDay, identity.cacheKey)`.
  `form_hmm`/`role_priors` consume histories+pace digests and form/HMM/cohort
  versions; `closing_model` consumes histories+team rows digests and
  closing/closing-feature versions. Provenance/result carry `fitIdentity`,
  `fitIdentityVersion`, `fitStatus`, `availability`, `cacheStatus`;
  unavailable entries carry the same correct identity.
* `calibration._calibration_prefix_models` / `replay_cases`: key
  `("calibration_prefix", "c11-prefix-fit-cache-1", blockDay, blockOrigin,
  identity.cacheKey)` over the filtered prefix histories/team rows/pace/role
  events plus block cutoff/config/versions. The legacy `cache_scope` argument
  is accepted and ignored. Case `provenance.blockModels` exposes `fitIdentity`,
  `fitIdentityVersion`, `cacheStatus`, `fitAvailability`, `hmmAvailable`,
  `closingAvailable`, `rolePriorsAvailable` and unavailable entries.
  `calibration.fit_release` attaches `fitIdentity` to result,
  `replayProvenance` and (with C10a) `fitMetadata`/diagnostics.
* Public helpers: `replay_origin.consumed_*_identity`,
  `replay_origin.build_fit_cache_identity`,
  `replay_origin.calibration_fit_cache_identity`,
  `replay_origin.prefix_calibration_cache_identity`,
  `replay_origin.released_calibration_cache_identity`,
  `EvidenceIndex.source_revision_token`,
  `calibration.released_fit_identity`, `calibration.CALIBRATION_FIT_CONFIG`.

## 4. Coordination

* **C08**: `evidence.injuryProvenance` `revisionDigest`/policy/mode/
  availability/strict/rowsKnown are included together with canonical injury
  rows. `replay_origin.injury_cache_identity` remains the producer helper.
* **C17**: `sources.roleEvents.selectedEventVersionDigest` and selected
  revision IDs are included with actual role event contents.
* **C18**: origin-known validated donor rows/availability flow through
  histories/team digests; `profile_donors.source_rows_digest`/
  `profileIdentity.sourceDigest` semantics are preserved; production
  `profile_cache` identity remains C18-owned.
* **C24**: league/season(/roster) scope, scoring snapshot/weights/observation
  provenance, schedule revision/boundary identity and index revision token are
  key inputs; callers can extend `scope` with roster fields.
* **C10a**: identity includes `CASE_LABEL_CONTRACT_VERSION`,
  `TARGET_LABEL_CONTRACT_VERSION`, `FIT_METADATA_VERSION`, canonical
  `fitInformationCutoff`, source and label source; the C10a prefix call
  interface is exercised in an isolated integration overlay.
* **C10b**: pregame opportunities content/provenance and origin-known
  histories/team/role/injury/scoped rows must be supplied; C10b's block cache
  should route through `replay_origin.build_fit_cache_identity` or include
  model/feature versions, fit mode/config and all consumed evidence/scope
  fields; `fit_release_origin` should attach `released_fit_identity`. C10b's
  shared contract was not yet published at C11 publication; integrate at merge.
* **C12**: consume stable fitted results and `fitIdentity`/cutoff/availability
  diagnostics; `manifest_identity` binds `manifestSha256`/`fitManifestDigest`/
  `predeclarationSha256`/selected configuration/case identity digest without
  copying large frozen payloads into cache; C11 changes no selection, gates or
  tolerances.

## 5. Preserved constraints and missing real evidence

Defaults/scoring unchanged: released model `quarter-role-closing-6`,
strict Lock-In `FPTS > scoreToBeat`, official Doubtful/Out zero, Sleeper
bonuses, refresh-on-request, pruning off, raw play-by-play temporary only,
no auto-fit, inactive candidates; no main/plan edits and no activation.
Fixtures are synthetic contract-only and never real evidence. Real evidence
remains blocked by absent authoritative historical origin revisions,
verified outcome/discipline history and untouched future confirmation/
holdout outcomes.

## 6. Fixtures and manifest

* `fixtures/c11/c11_prefix_fit_cache_identity_fixture.json` (SHA-256
  `742633d468add276d8a9b92b718c1edc68b82b47053fabbff863ef39bb9554d7`)
* `fixtures/c11/README.md` (SHA-256 `4061773917c6f10cfa76cbaff41769437037c241b46bc4f2b06771e80171878f`)
* Generated at `2026-12-24T07:21:36Z`; baseline hashes are recorded in the contract
  and manifest.
