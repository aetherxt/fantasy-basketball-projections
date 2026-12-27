# C23a/C23b shared composed-head earlier-evidence cutoff and donor contract

**Versions:** `c23-composer-earlier-evidence-1`,
`c23-composer-evidence-cutoff-1`, `c23a-composed-donor-manifest-1`,
`c23a-composed-donor-ledger-1`, shared residual ledger version
`c23b-composed-residual-ledger-1`.
**Canonical helper module:** `fantasy_projections/ml_composer_evidence.py`
(owned by C23a; C23b and C19/C21 consumers may import its cutoff/evidence
helpers without importing the composer).
**Status:** synthetic contract-only; no real donor/OOF evidence supplied and
no candidate activation. Machine-readable companion:
`contract/c23a-composer-donor-evidence-contract.json`.

## 1. Shared cutoff and availability semantics (C23a + C23b)

- **Fit cutoff** is the actual applicable fit information cutoff: exact UTC
  instant, inclusive for outcome-revision availability at the cutoff.
  Independent donor manifests and direct pool cutoffs require exact UTC cutoffs;
  legacy date-only head/source fit cutoffs are conservatively resolved to their
  last allowed UTC-day instant (`latestAllowedInputAvailability =
  23:59:59.999999`) for donor availability filtering with next-midnight origin
  boundaries and recorded as `sourceFitCutoffDateOnly=true`.
  `require_exact=True` in the shared helper still rejects date-only cutoffs.
- **Evaluated origins** must be strictly later than the fit cutoff boundary.
  Same-origin equality is rejected (`same_origin_equality`).
- **Observation timestamps** must be exact canonical UTC instants. Date-only
  and unknown observation times are diagnostic only (`availabilityKind="date_only"` /
  `"unknown"`, `strictEarlierEligible=false`) and can never establish a
  strict-earlier claim or enter a real dependence/donor fit as strict history.
  Conservative date-only head/source cutoffs are not observation timestamps;
  donor rows still require exact observation availability at/before the resolved
  conservative cutoff instant.
- **Effective donor cutoff** is computed independently as the minimum of every
  selected source's own fit cutoff and its own `maxInputAvailability` boundary,
  or an independently declared donor manifest's verified fit-ledger cutoff. A
  raw max-head-cutoff shortcut is not accepted without checking each selected
  source's own information boundary.
- Helpers (JSON-safe unless explicitly noted):

```python
mce.classify_availability(value)
mce.resolve_evidence_cutoff(value, require_exact=False)
mce.combine_source_cutoff_boundaries(sources, require_exact=False)
mce.validate_cutoff_before_origins(cutoff, origins)
mce.extract_revision_metadata(outcome)
mce.validate_authoritative_outcome(outcome, scoring_info=..., cutoff=..., ...)
mce.resolve_outcome_from_revision_store(store, identity, cutoff=...)
mce.build_donor_evidence_manifest(outcomes, ...)
mce.validate_donor_manifest(manifest, ...)
mce.inspect_evidence_document(document)   # C02 delegation when present
```

## 2. Authoritative donor requirements

`build_fold_donor_pool(..., require_authoritative=True)`,
`RealDonorPool.from_outcomes`, `donor_pool_from_training_outcomes`,
`donor_pool_from_outcomes`, `donor_available` and per-case `eligible_for`
enforce end to end:

1. exact coherent 16-field canonical scoring line and positive finite minutes;
2. verified played participation and completion (explicit pending/stale/
   incomplete/unverified completion rejected; C09 `completion_check` hook seam);
3. exact active league scoring config (`scoringVersion` +
   `scoringWeightsSha256`); unverified/missing discipline rejected when the
   weights require it, only explicit zero/zero weights permit missing discipline
   while keeping `disciplineComplete=false` and never zero-filling sample lines;
4. nonempty coherent outcome/game/player/target identity and optional expected
   league/season scope match;
5. explicit revision id + outcome revision hash/body hash + exact observation
   timestamp, resolved from a frozen `OutcomeRevisionStore` as of the donor
   cutoff or an independently verified manifest (never the latest corrected
   body in the current outcome map);
6. head training membership intersection, never a silent union; disjoint from
   all evaluated/heldout outcome IDs; independently declared donor pool/manifest
   carries its own verified fit ledger/cutoff/disjoint membership;
7. model/scoring identity consistent with expected inputs and no C02
   fixture/synthetic/diagnostic markers.

Missing shared training intersection returns explicit
`empty_head_training_intersection`/`missingSharedDonorSet=true` and
`headTrainingUnionUsed=false`; no donor line is fabricated. Missing required
donors yield no usable arm or explicit diagnostic fallback where allowed.

## 3. Persisted donor ledger and export binding

- Donor identity persists exact ledger references (`ledgerVersion`,
  `ledgerSha256`, compact `ledger` entries with revisionId/hash/availability/
  lineSha256 and no duplicated raw lines), selected membership/hash, max
  availability, fit cutoff and source boundaries, scope, score config,
  representation, model identity, evidence kind and C02 marker disposition.
- Export `export_manifest.json`, `arm_manifest.json` and per-case records bind
  `artifactIdentities.donorSources`, `donorEvidence`, per-case
  `donorIdentitySha256`/`donorEvidenceBinding` and every fallback metadata's
  `donorIdentitySha256`, `donorSourceIdentity`, `donorLedgerSha256` and
  `donorAuthoritative`. Authoritative arms must be rescoreable box lines, never
  score-only or mislabeled diagnostic arms.
- Current export/arm versions are `goal-corrective-a09d-export-2` /
  `goal-corrective-a09d-arm-manifest-2`. Legacy
  `goal-corrective-a09d-export-1` / `arm-manifest-1` or new manifests missing
  donor ledger/bindings validate only as non-authoritative diagnostic
  (`donorEvidenceValidation.status="legacy_incomplete_diagnostic"`);
  `require_authoritative=True` or an authoritative claim rejects with
  `legacy_incomplete_donor_manifest`, and tampered hashes/bindings reject.

## 4. C23b residual/dependence handoff

C23b should reuse `ml_composer_evidence` cutoff/availability/revision helpers
and compatible ledger versions/fields (`contractVersion`,
`cutoffContractVersion`, `ledgerVersion`, fit cutoff/boundaries, max
availability, disjoint membership, source artifact/fit digest, outcome
revision availability/hash, fixture disposition, scope/score/model). Missing or
date-only observation timestamps in residual rows are diagnostic only
(`authoritative=false`, explicit unavailable reason) and must never assert
strict earlier history or enter real dependence fits. No raw dataset
duplication; keep compact references and deterministic selection/sampling.

## 5. Known blockers

This run supplies synthetic contract fixtures only. No genuine authoritative
real composed-head donor pool, frozen real earlier-fold component artifacts or
real OOF donor ledger exists; real runs remain reviewer-owned and blocked.
Default forecast, scoring, exposure, representation, artifacts, retention and
activation policy remain unchanged.
