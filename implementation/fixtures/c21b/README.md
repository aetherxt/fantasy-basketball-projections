# C21b synthetic contract fixture

`c21b-forest-tuning-label-cutoff-fixture.json` is a **synthetic contract-only**
fixture for assignment C21b (forest tuning uses label revisions known at the
selecting block cutoff). It carries explicit C02 markers (`contractFixtureOnly`,
`syntheticOnly`, `notRealEvidence`, `diagnosticOnly`, `evidenceKind=contract_fixture`)
and can never count as real evidence, OOF coverage, comparison input, release
gate or activation authority.

It records:

- a fold-1 validation game target `2026-01-05` initially scored X and corrected
  to Y after the fold-2 cutoff (`2026-01-28T23:59:59.999999+00:00`) and before
  the fold-3 cutoff (`2026-02-25T23:59:59.999999+00:00`);
- expected fold-2 selection using retained X and fold-3 selection using Y;
- late-label mutation invariance expectations for the earlier selecting block;
- missing timestamp, provisional discipline, completion-blocked, no-retained-
  prior and no-revision-store exclusion reasons;
- fair paired weighting example (different missing predictions per config,
  repeated-origin weight normalization to one per outcome);
- prediction/grade cache identity and manifest field expectations;
- explicit unavailable-real-input authority fields.

Unit tests live in
`fantasy_projections/test_ml_forest_tuning_cutoffs.py` and build the same
fixture deterministically in memory; they never read the production database
or claim real tuning authority. A read-only baseline DB copy probe showed all
recorded appearance/revision timestamps are bulk-refresh times on
2026-12-16 (after historical target dates through 2026-12-15) and no frozen
origin-universe dataset/manifest exists, so real cutoff-bound historical
tuning labels remain unavailable.

Shared manifest: `manifest/c21b-forest-tuning-label-cutoffs-manifest-*.json`
plus `.sha256`.
