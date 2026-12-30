# A12b — Origin-only leak-audit fixture and real audit summary

This package stages the A12b handoff artifacts for coordinator publication under
the shared contract directory `fixtures/a12b/`. The shared directory was
read-only for the A12b track, so the files are delivered here with checksums.

- `leak_audit_fixture.json` — **synthetic contract-only fixture** (not real
  evidence, not a model, not a performance claim). It records the
  `pit-ml-features-2` / `origin-only-feature-contract-1` schema, retired
  leaked names `team_origin_confirmed` and `team_identity_outcome_fallback`,
  origin-only replacements `origin_schedule_matchup_confirmed` and
  `origin_team_membership_verified`, cohort expectations for the A12a
  synthetic scenarios, outcome-mutation invariants (pregame fields invariant;
  only grading labels/eligibility change), and stale-artifact rejection
  patterns.
- `real_audit_summary.json` — **real historical audit of the corrected origin
  feature matrix** rebuilt on a temporary copy of the frozen baseline DB
  (`28b9d07a1a2c5fe6a1c858c5ba2374b116fd650cbea5a48286b108bc3926a1c7`,
  77,225,984 bytes; rebuilt dataset: 127,638 cases, 42,546 outcomes, 283
  columns). It is an engineering coverage/missingness/leak audit only, not
  predictive evidence. It contains the full column/source leak audit,
  missingness flag counts, trade/rookie/rest/lead strata counts, cohort
  counts, grading-exclusion counts, key feature missing rates and dataset
  file hashes. No fitted model was trained, selected or activated.

## Synthetic vs real boundary

- Never import fixtures into a production/real evidence database or count
  them toward an authoritative prospective sample or release gate.
- `real_audit_summary.json` reports historical database counts only; it does
  not authorize any activation claim. All 127,638 rebuilt retrospective cases
  are `diagnosticRetrospective=true` because the frozen database has no
  origin-known roster snapshot at any origin and no origin-authoritative
  schedule revision (`schedule_revisions=0`; the saved schedule was fetched
  after every origin). No origin matchup/tipoff/home-away is asserted.

## Schema/version summary

- `FEATURE_VERSION = pit-ml-features-2`
- `FEATURE_CONTRACT_VERSION = origin-only-feature-contract-1`
- `DATASET_VERSION = part2-task1-feature-dataset-2`
- `SPLIT_MANIFEST_VERSION = part2-task1-split-manifest-2`
- 283 columns; `featureColumnsSha256 =
  f4c64fb0c4049f254058c0ae9035266ad4698026638968f4c6d232be87c7246d`
- `LEGACY_LEAKED_FEATURE_VERSIONS = ("pit-ml-features-1",)`
- `LEAKED_FEATURE_COLUMNS = ("team_origin_confirmed",
  "team_identity_outcome_fallback")`

## Verification

```bash
cd <this-directory>
sha256sum -c SHA256SUMS
```

Tests: `python -m unittest fantasy_projections.test_origin_feature_audit
fantasy_projections.test_ml_features fantasy_projections.test_origin_identity`.
