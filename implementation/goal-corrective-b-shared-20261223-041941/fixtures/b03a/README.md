# B03a case provenance and canonical ensemble membership contract

Shared contract published by B03a (`b03a-case-provenance-binding-1`) for B03b
(producer) and B04/B05 (consumers).  All fixture values are synthetic contract
data, never real player/game evidence or real OOF.

## B03b producer obligations

1. Corrected dataset cases built through the origin-universe entry point must
   carry origin-universe records (`caseUniverse`, optional `originUniverse`) and
   canonical `inputProvenance` with `requiredInputSources`; origin-universe
   eligibility requires `targetIdentificationSource=origin_known_player_game_universe`,
   `forecastOpportunity=true`, `originIdentityCertified=true`,
   `originMatchupCertified=true`, `diagnosticRetrospective=false`,
   `authoritativeActivationEligible=true`, `cohort=origin_known_authoritative_matchup`,
   version `origin-only-case-universe-1` and matching coverage/team resolution.
2. Emit the corrected split manifest with
   `splitManifestVersion=pit-ml-split-manifest-2`, complete `splits` membership
   entries (`include_membership_entries=True`) and immutable
   `immutability.generatedManifestSha256`.
3. Emit the canonical case manifest with
   `mr.build_canonical_case_manifest(cases, outcomes, split_manifest=split_manifest,
   scoring_weights=..., scoring_version=..., league_id=...,
   require_authoritative_cases=True)` (version `pit-ml-case-manifest-1`).  It
   binds exact case membership, origin/game/player identity, scoring version,
   fold/split, outcome revision/status, full canonical `inputProvenance`,
   canonical `sourceObservations` and `caseUniverse`/`originUniverse`.
4. For each exported real-mode ensemble component case include `inputProvenance`,
   `caseUniverse`, `sourceObservations`, outcome revision/status fields
   (`revisionId`, `status`, `playedVerified`, `revisionKnownFrom`, etc.),
   identity, fold/split, team/opponent and caseWeight matching the frozen case
   manifest.  Exporters must not self-assert authority flags or membership: the
   validator recomputes them from recorded entries and requires exact
   membership/hash/manifest binding.
5. Legacy/synthetic packages keep the explicit diagnostic/fixture path
   (`diagnosticFixturePath=true`, `realEvidenceBound=false`); they cannot claim
   real evidence or enter release gates.

## Consumers (B04/B05)

`validate_ensemble_package` returns validated `caseManifest` (full frozen
manifest), `splitManifestValidated`, per-case provenance/universe/source
observation/outcome-revision digests in `caseEvidence`, `cohort.cases`,
`canonicalCases`, and summary fields `realEvidenceBound`,
`authoritativeEligible`, `diagnosticFixturePath`, `caseManifest`,
`splitManifest`.  Use these identities rather than caller summaries.  Real
packages with missing/tampered bindings fail with `EnsembleEvidenceError`
before fitting/evaluation; blocker codes are listed in the contract JSON.

## Fixtures

- `fixtures/b03a/provenance_contract_examples.json` — valid authoritative,
  date-only diagnostic fallback, edited aggregate authority (invalid),
  incorrect maximum, changed digest, changed origin, omitted required source,
  future timestamp, valid/ineligible/retrospective universes.
- `fixtures/b03a/real_package_binding_contract_fixture.json` — full contract
  fixture package with embedded split and canonical case manifests.
- `manifest/b03a-canonical-case-manifest-example.json` and
  `manifest/b03a-corrected-split-manifest-example.json` — standalone frozen
  manifests.

## B03b full origin-universe manifest compatibility (reconciled)

The validator also accepts B03b's full frozen origin-universe case manifest where
scheduled opportunities with no observed outcome are non-primary rows with
`outcome=null` and `primarySplitMembership=false`.  A real A10 package exports
exactly the frozen rows that have an observed outcome mapping; manifest counts
and hashes still cover the full frozen membership, and
`pregameOpportunityMembership` (when present) must have entries/caseIds/counts
and `caseInputProvenanceSha256` bound to the same case membership.  This allows
B03b's `case_manifest.json` (full membership) to bind a package built from the
observed-outcome subset without outcome-conditioned membership drift.  Verified
against B03b's shared fixture outputs at
`/tmp/opencode/b03b-b03a-out/` (`manifest.json`, `case_manifest.json` 24 rows
with 7 null-outcome non-primary rows, `case_manifest_observed.json` 17 rows).
