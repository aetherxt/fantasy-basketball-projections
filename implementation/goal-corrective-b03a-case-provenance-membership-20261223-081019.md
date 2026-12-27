# Goal-corrective B03a — recompute authoritative provenance and authenticate ensemble membership

- **Assignment:** B03a (audit findings B03a)
- **Baseline:** `/home/aether/Documents/fantasy/fantasy-projections/fantasy_projections/subagent_work/fantasy-projections-baseline-goal-corrective-b-20261223-041941` (run stamp `20261223-041941`)
- **Track:** `/home/aether/Documents/fantasy/fantasy-projections/fantasy_projections/subagent_work/fantasy-projections-track-goal-corrective-b03a-20261223-041941`
- **Patch:** `implementation/goal-corrective-b03a-patch-20261223-081019.diff` (SHA-256 `2f7d5ac8df9cf246e174d40b2be6db09f924163c0d444a58e995c30acff92d23`, 17 files)
- **Generated:** `2026-12-23T08:10:19Z`
- **Model/scoring/activation:** No model, scoring rule, default forecast or activation state changed; `activationAllowed=false`, all challengers remain inactive. No main/plan/shared-existing edits.
- **Data:** Baseline DB not modified. `data/player-projections.sqlite3` SHA-256 `f98529d907c76bb13e90ce779d888662f7f18790eb7927477d831fdbcaeefff7` matches `BASELINE.json` (`baselineDbSha256`). No DB probe copy was required for these source/fixture tests; no temp DB remains.

## Defect reproduced

1. `ml_features.validate_case_input_provenance` trusted caller aggregate `authoritative`, only timestamp-checked inputs, and ignored supplied maxima/digests/identity/source conflicts. A date-only provenance built with `make_case_input_provenance` (`authoritative=False`, input `authoritative=False`) became `authoritative_eligible` with `authoritativeEligible=True` after editing only `authoritative=True`.
2. `ml_replay._classify_case_input` returned `category="authoritative"` for a case with `forecastOpportunity=False` and `authoritativeActivationEligible=False` whenever timestamps were valid, and ignored missing/inconsistent origin-universe records.
3. `ml_ensemble_evidence.validate_ensemble_package` accepted real-evidence packages without corrected dataset/split and canonical case manifests, so summary flags or package membership were not bound to frozen case provenance/identity/outcome/fold/source observations.

## Implementation summary (schema / API changes)

### 1. Canonical provenance recomputation (`ml_features.py`)

- Added `recompute_case_input_provenance(prov, *, origin=None, expected_identity=None, player_id=None, game_id=None, target_date=None, require_identity=False, required_sources=None, case=None, allow_legacy=True)` returning canonical normalized inputs, recomputed maxima/quality/source lists/digest/authority/cohort flags, identity checks, explicit issues and status. It derives authority solely from recorded source/revision/availability/quality facts using `replay.normalize_input_provenance`; date-only availability stays end-of-day UTC, `date_level_approximation`, non-authoritative/diagnostic.
- Recomputes nested aggregate components (`componentCount`, `componentRevisionIdsSha256`, min/max availability, missing component count, worst quality, `aggregateAuthoritative`), validates fit artifact cutoffs (`fitInformationCutoff`/`fitCutoff` on inputs and components) with `replay_origin.validate_information_cutoff` strictly before origin, and rejects equal/future timestamps as leakage.
- Rejects empty/malformed input lists, missing source/revision identity, duplicate/conflicting sources or revisions, source-map conflicts, missing `requiredInputSources` entries, origin/player/game/target identity mismatches, and inconsistent caller aggregate flags (`authoritative`, `diagnosticOnly`, `cohortTag`), `maxInputAvailability`/source/quality, `worstInputEvidenceQuality`, missing/non-authoritative source lists, `approximationLabels` and `revisionDigest`.
- Optional `advancedStats`/`opportunityFeatures` absence with explicit source status and documented missingness fallback remains valid/authoritative for recorded inputs; claiming optional features observed without recorded evidence (`optional_input_silently_observed`) or conflicting missingness (`optional_input_missingness_conflict`) rejects.
- Legacy/unsupported `inputProvenanceVersion` produces explicit `legacy=true`, `status=diagnostic_legacy_provenance` (never authoritative; `rejected_non_authoritative` under `require_authoritative=True`) rather than silently trusting flags.
- Rewrote `validate_case_input_provenance` with canonical recomputation result fields (`canonical`, `recomputed`, `issues`, `rejectionReasons`, `canonicalInputsAuthoritative`, legacy fields), preserving existing return keys (`authoritative`, `eligible`, `authoritativeEligible`, `status`, leakage/missing fields). Added `raise_on_inconsistency`, expected identity/case/required-sources/legacy options.
- Added `canonical_source_observations(prov)` deterministic observation summary, `make_origin_universe_record(...)`/`make_origin_universe_coverage(...)`, and `validate_case_universe(...)`.
- `build_case_input_provenance` and `make_case_input_provenance` now emit additive `requiredInputSources`, `optionalMissingSources` and (for maker) optional `required_sources` parameter; canonical normalization/digest/max rules unchanged in wire version (`pit-ml-input-provenance-1`).

### 2. Independent case classification and rejection reasons (`ml_replay.py`, `ml_shooting.py`)

- `validate_case_universe` independently recomputes origin-universe flags from `originIdentityCertified`/`originMatchupCertified`/target source/diagnostic status, cross-checks `caseUniverse` vs `coverage.caseUniverse` and `teamResolution`/schedule/team identity, and rejects conflicting self-asserted flags. Authoritative requires `targetIdentificationSource=origin_known_player_game_universe`, `forecastOpportunity=true`, `originIdentityCertified=true`, `originMatchupCertified=true`, `diagnosticRetrospective=false`, `retrospectiveMatchedCohort=false`, `authoritativeTeamClaimEligible=true`, `authoritativeMatchupClaimEligible=true`, `authoritativeActivationEligible=true`, `cohort=origin_known_authoritative_matchup`, current `origin-only-case-universe-1`, and nonempty team/opponent identity. Missing universe is never authoritative; outcome-derived retrospective targets are diagnostic-only.
- `_classify_case_input(case, *, origin=None, required_sources=None, allow_diagnostic=True)` applies canonical input provenance and universe validation independently and returns `category`, `eligibleAuthoritative`, `eligibleDiagnostic`, `inputEligibleAuthoritative`, `universeEligibleAuthoritative`, `inputReasons`, `universeReasons`, `rejectionReasons`, `inputCategory`, `universeCategory`, `validation` and `universeValidation`. Authoritative category requires both checks; input-invalid/universe-invalid/leakage categories reject diagnostics too.
- `_membership_for_cases` summary now reports `universeCategories`, `inputRejectionReasons`, `universeRejectionReasons`; entry rows include independent reasons and `inputProvenanceDigest`; diagnostic cohort entries include categories/reasons. Retrospective/date-only diagnostics remain separate and never authoritative; `require_authoritative=True` excludes them.
- `validate_corrected_case_artifacts` passes case identity/case into provenance validation, records `caseUniverseStatus`/reasons, and rejects authoritative cases with ineligible/missing universe.
- `ml_shooting._case_input_category` now delegates to shared `mr._classify_case_input` (no duplicate self-asserted classifier).

### 3. Canonical case manifest and real A10 package binding (`ml_replay.py`, `ml_ensemble_evidence.py`, `ml_ensemble_a10b.py`)

- Added `CANONICAL_CASE_MANIFEST_VERSION = "pit-ml-case-manifest-1"` and `build_canonical_case_manifest(cases, outcomes, *, split_manifest=None, scoring_weights=None, scoring_version=None, league_id=None, evaluation_splits=None, generated_at_utc=None, source_metadata=None, require_authoritative_cases=False)`.
  - Row fields: `caseId`, `outcomeId`, `origin`, `targetDate`, `gameId`, `playerId`, `team`, `opponent`, `leagueId`, `scoringVersion`, `featureVersion`, `originVersion`, `split`/`evaluationSplit`, `correctedSplit`, `fold`/`foldInfo`, `weekBlock`, `caseWeight`, `caseUniverse`, optional `originUniverse`, canonical `inputProvenance`, `inputProvenanceDigest/Status/Authoritative/Reasons`, `sourceObservations` + digest, `outcome` revision/status snapshot + flattened keys, `primarySplitMembership`, `caseSha256`.
  - Top-level binds `datasetVersion`, `featureVersion`/`featureColumnsSha256`, `revisionContractVersion`, `inputProvenanceVersion`, `caseUniverseVersion`/`originUniverseVersion`, `splitManifestVersion`/`splitManifestSha256`, scoring/league, exact `counts` (case/outcome/primary/non-primary/bySplit/byCorrectedSplit/byFold/byScoringVersion/byLeague), `caseIds`/`caseIdsSha256`, `membershipSha256`, `casesSha256`, `cases`, and immutable `caseManifestSha256` + `immutability.generatedManifestSha256`.
  - Builder cross-checks primary membership against split manifest membership entries and emits exact membership counts.
- `validate_ensemble_package` now:
  - **Real evidence** (`real`/`observed_real`/`genuine_real`): fails closed on synthetic/fixture markers (`synthetic_real_evidence_conflict`); requires `splitManifest` and `caseManifest` before component parsing/fitting (`missing_corrected_dataset_manifest`, `missing_case_manifest`); validates corrected split manifest version (`pit-ml-split-manifest-2`), dataset/feature/revision/scoring/league fields, immutable hash, canonical rolling folds 1–6, corrected splits and exact membership entries, exact outcome IDs and counts (`split_manifest_*`, `missing_split_membership`); validates canonical case manifest version/hash/dataset/split linkage, exact case rows/case digests/counts/membership/outcome identity/revision/status/fold/split/provenance/universe/source observations (`case_manifest_*`) and cross-checks split membership and rolling fold membership (with explicit accounting for cleared non-authoritative fold fit membership). Every exported component case must carry canonical authoritative `inputProvenance` (with expected identity), independently eligible `caseUniverse`/optional `originUniverse`, exported `sourceObservations`, `outcome` revision/status fields, and match frozen manifest identity, origin, game/player, scoring version, split/fold, case weight, source observations, full provenance and universe exactly (`case_provenance_invalid`, `case_input_leakage`, `case_universe_ineligible`, `missing_case_input_provenance`, `missing_case_universe`, `case_manifest_*_mismatch`). Exact exported case set must equal manifest set; counts alone or self-asserted IDs fail.
  - Validated real output includes full `caseManifest`, `splitManifestValidated`, summary `caseManifest`/`splitManifest`, `realEvidenceBound=true`, `realEvidenceBindingRequired=true`, `diagnosticFixturePath=false`, `authoritativeEligible=true`, per-case provenance/universe/source-observation/outcome-revision digests in `caseEvidence`, `cohort.cases` and `canonicalCases`; manifest identity payload binds real manifest hashes/case digests/outcome revisions.
  - **Synthetic/legacy path** remains explicitly diagnostic (`diagnosticFixturePath=true`, `realEvidenceBound=false`, `authoritativeEligible=false`) with existing lightweight split manifest checks preserved; real-marked synthetic packages fail conflict.
- `ml_ensemble_a10b.should_handle_package` routes inputs with `caseManifest`/`canonicalCaseManifest`/`correctedCaseManifest` or explicit real `evidence_kind` through strict validation; `build_prefit_report`, compact validation metadata, pipeline metadata and result expose `caseManifest`, `splitManifest`, real-evidence binding, diagnostic path and `authoritativeEligible`. Pipeline rejects real packages missing/tampered bindings with typed `EnsembleEvidenceError` before fitting/evaluation; validated real fixture carries prefit binding report and `activationAllowed=false`.

### 4. Test and synthetic-fixture contract updates

- Added regression coverage in `test_ml_corrected_dataset.py` (canonical provenance/max/identity/digest/origin/required/future/duplicates/optional fallback/legacy/classification/universe/artifact/membership reasons), `test_ml_ensemble_evidence.py` (real package binding, missing manifests, duplicate/omitted/substituted/count/fold/tampered manifest, date-only edited aggregate, changed identity/universe/source observations/outcome/provenance/membership/split manifest, missing case bindings), `test_ml_ensemble_a10b.py` (normal `run_package_pipeline` with real binding, blockers before fit, synthetic diagnostic path), `test_origin_feature_audit.py` (origin-universe + canonical provenance classification, retrospective diagnostic, forecastOpportunity/activation false gate failure).
- Updated existing synthetic contract fixtures to carry authoritative origin-universe records and provenance identity where they exercise authoritative corrected/OOF paths: `ml_minutes_oof.build_synthetic_minutes_corrected_fixture`, `ml_counts_oof.build_synthetic_fold_fixture`, `test_ml_shooting_oof.py`, `test_ml_direct_oof.py`, `test_ml_forest_oof.py`, `fixtures/pit_revision/test_contract.py`. Updated corresponding published fixture hashes (`fixtures/a09c/synthetic_fold_contract.json`, `fixtures/pit_revision/SHA256SUMS`). No production default/scoring/activation changes.

## Changed files

- `fantasy_projections/ml_features.py`
- `fantasy_projections/ml_replay.py`
- `fantasy_projections/ml_ensemble_evidence.py`
- `fantasy_projections/ml_ensemble_a10b.py`
- `fantasy_projections/ml_minutes_oof.py`
- `fantasy_projections/ml_counts_oof.py`
- `fantasy_projections/ml_shooting.py`
- `fantasy_projections/test_ml_corrected_dataset.py`
- `fantasy_projections/test_ml_ensemble_evidence.py`
- `fantasy_projections/test_ml_ensemble_a10b.py`
- `fantasy_projections/test_origin_feature_audit.py`
- `fantasy_projections/test_ml_shooting_oof.py`
- `fantasy_projections/test_ml_direct_oof.py`
- `fantasy_projections/test_ml_forest_oof.py`
- `fantasy_projections/fixtures/pit_revision/test_contract.py`
- `fantasy_projections/fixtures/pit_revision/SHA256SUMS`
- `fantasy_projections/fixtures/a09c/synthetic_fold_contract.json`

## Shared contract, fixtures, manifests (B03a/B03b/B04/B05)

Published to `/home/aether/Documents/fantasy/fantasy-projections/fantasy_projections/subagent_work/fantasy-projections-goal-corrective-b-shared-20261223-041941`:

- Contract: `contract/b03a-case-provenance-contract.json` SHA-256 `78747c2b2ad1ee9c1b0e4849dabdb58e4a1720a3b60b8c3f5108bbd5fa1accbe`
- Fixtures:
  - `fixtures/b03a/README.md`
  - `fixtures/b03a/SHA256SUMS`
  - `fixtures/b03a/provenance_contract_examples.json` SHA-256 `42735e557cbcdeed3df2ef72359790404b443b2a12c3468bede3c70e33b7a792`
  - `fixtures/b03a/real_package_binding_contract_fixture.json` SHA-256 `583d1feb9c148c96e0b7d1231abb0fbb7c545f93fd932135da1ca1d83e6f6fc6` (validates with `min_draw_count=4`; all values synthetic contract fixture data, never real evidence)
- Manifests:
  - `manifest/b03a-case-provenance-manifest.json` (+ `.sha256`) SHA-256 `870614bb337381e5ebea15c83ba36571fac90d13697ab5f1d36cc69ef87fcb5d`
  - `manifest/b03a-canonical-case-manifest-example.json` SHA-256 `91fb3cab68984fa961d1df1405ebce5a22caf81b568744231cc0f1047c0c2119`
  - `manifest/b03a-corrected-split-manifest-example.json` SHA-256 `543cde1f310b2cde4a8cf41bdb1caba177b4665a457b61c8f93a290314561025`
  - Example manifest identities: split `pit-ml-split-manifest-2` SHA-256 `1e29a6aeb65300bf0edf9bc8067de76df1f3ab8d97fb442cd066721e7b2f554d`; case `pit-ml-case-manifest-1` SHA-256 `3f7a85bd5c28ee6f8cabfef1cedd29e963086370587911643a829d8f636e6d67`; counts `caseCount=15`, `outcomeCount=14`, `primaryMembershipCaseCount=13`, `nonPrimaryCaseCount=2`.

### B03b coordination

- Inspected B03b track read-only (no edits): it now emits `originUniverse` payload plus extended `caseUniverse` fields; B03a validator accepts these additive fields and case manifest builder captures optional `originUniverse` (package record equality enforced when exported).
- Reconciled B03b's full origin-universe manifest contract: `_validate_real_case_manifest` accepts non-primary scheduled opportunities with `outcome=null`/`primarySplitMembership=false`; real package membership must equal exactly the frozen rows with observed outcome mappings; `pregameOpportunityMembership` entries/counts/caseIdsSha256/inputProvenance linkage are validated when present; `datasetMode` must be `origin_universe` and `retrospectiveMatchedCohort` false for real release evidence. Verified directly against B03b's shared fixture outputs (`/tmp/opencode/b03b-b03a-out/manifest.json`, full `case_manifest.json` 24 rows with 7 null-outcome non-primary rows, and `case_manifest_observed.json` 17 rows): split manifest + both full and observed case manifests pass B03a validation. Contract/README updated accordingly.
- B03b remains producer owner for origin-universe enumeration/build/CLI and real manifest production. It must emit (1) corrected split manifest with full `splits` membership entries, immutable hash and canonical rolling folds, and (2) canonical case manifest via `mr.build_canonical_case_manifest(..., split_manifest=split_manifest, require_authoritative_cases=...)`. All fixture/provenance examples and exact schema are in the shared contract above. Integration coordinator must reconcile B03b's `build_pregame_case`/CLI with B03a's validator and manifest builder; no B03b files edited here.

## B04/B05 handoff and blockers

- **B04 (fit/weights/calibration):** consume `validated["caseManifest"]` (full frozen manifest), `validated["splitManifestValidated"]`, `validated["cohort"]["cases"]` / `caseEvidence` / `canonicalCases` per-case `inputProvenance`, `inputProvenanceDigest`, `caseUniverse`, `sourceObservations`/`sourceObservationDigest`, `outcomeRevisionId/status/revisionKnownFrom`, `caseManifestCaseSha256`, and summary `realEvidenceBound`, `authoritativeEligible`. Bind fit training cases/rows to these exact case IDs/digests; reject non-authoritative fit evidence and mismatched consumed-row sets.
- **B05 (split/gates):** consume exact manifest split/fold/outcome membership and canonical case IDs; keep synthetic/legacy diagnostic paths separate from real release evidence. Real activation remains blocked: no genuine corrected origin-universe frozen dataset/case manifest exists yet in this track (fixtures are contract-only), no genuine earlier-fold OOF/confirm/untouched outcomes, and default remains unchanged. B05/B04 must reconcile split manifest version `pit-ml-split-manifest-2` and gate code separately.
- **Unresolved data blockers:** no real origin-universe authoritative dataset (B03b reports zero authoritative cases on restored DB if source revisions absent), no real matched ensemble/OOF/comparator inputs; no model activation or performance claim.

## Verification commands and results

- `python -m py_compile fantasy_projections/ml_features.py fantasy_projections/ml_replay.py fantasy_projections/ml_ensemble_evidence.py fantasy_projections/ml_ensemble_a10b.py fantasy_projections/ml_ensemble.py fantasy_projections/ml_minutes_oof.py fantasy_projections/ml_counts_oof.py fantasy_projections/ml_shooting.py` — passed.
- Targeted: `python -m unittest fantasy_projections.test_ml_corrected_dataset fantasy_projections.test_ml_ensemble_evidence fantasy_projections.test_ml_ensemble_a10b fantasy_projections.test_origin_feature_audit fantasy_projections.test_ml_ensemble` — 101 tests OK.
- OOF/fixture consumption: `python -m unittest fantasy_projections.test_ml_minutes_oof fantasy_projections.test_ml_components_a09d` — 23 tests OK; `test_ml_direct_oof test_ml_forest_oof` — 21 tests OK; `test_ml_counts_oof test_ml_shooting_oof test_ml_shooting fixtures.pit_revision.test_contract` — 71 tests OK.
- Planned shared fixture validation: `validate_ensemble_package(real_package_binding_contract_fixture.json, min_draw_count=4)` — valid, `caseCount=15`, `authoritativeEligible=True`, `realEvidenceBound=True`; provenance contract examples statuses verified (valid authoritative `authoritative_eligible`; date-only/edited/invalid max/digest/origin/required/future cases rejected with explicit reason lists).
- B03b producer-output compatibility check: B03a `_validate_real_split_manifest` + `_validate_real_case_manifest` accepted B03b `manifest.json` and both 24-row full `case_manifest.json` (7 null-outcome non-primary rows) and 17-row `case_manifest_observed.json`.
- Full suite in track (final code): all 56 test modules plus `fixtures.pit_revision.test_contract` and `fixtures.pit_cutoff.test_contract` with threads=2: **Ran 1098 tests in 285.401s — OK (skipped=7)**. (Track copy of `implementation/` was made user-writable for legacy a06a fixture tests because the baseline implementation tree is read-only and `shutil.copytree` preserves 0555/0444 modes; baseline source content unchanged. Baseline itself fails those a06a tests for the same filesystem-permission reason.)
- Baseline DB hash rechecked unchanged (`f98529...`); no main/plan/shared-existing edits; baseline untouched. `/tmp/opencode` probe scripts/logs removed after verification; no DB probe copies remain; shared writes limited to new B03a paths.

## Remaining risks / next steps

1. Coordinator reconcile B03b producer changes with B03a canonical manifest schema/version and regenerate real shared fixtures from the actual producer before any fit/gate run.
2. B04/B05 implement consumer-side fit ledger and gate checks against the published manifest/provenance contract (B04 fit evidence authority + B05 chronological/gate criteria).
3. Obtain genuine authoritative origin/schedule/roster, corrected dataset/split + canonical case manifest, earlier-fold matched OOF exports and future confirmation/holdout outcomes; until then release evidence remains blocked and experimental candidates inactive.
