# C25 training-label source binding fixtures

**Synthetic contract fixtures only — NOT real evidence, NOT real OOF, NOT
release authority, activation remains false.**

- `c25-source-backed-contract-fixture.json`: synthetic retained-shape revision
  rows plus a contract-fixture diagnostic snapshot/source manifest/fit manifest.
  The snapshot is structurally valid but `authoritative=False` and
  `structuralValidationOnly=True`; fixture labels are never real training
  authority.
- `c25-reproduction-unbound-outcome.json`: audit reproduction for a coherent
  stripped outcome carrying only a claimed `revisionKnownFrom`;
  `_fallback_training_label_snapshot(require_authoritative=True)` returns zero
  authoritative labels and the diagnostic fallback never emits
  `recorded_observation`.
- `c25-rejection-matrix.json`: expected rejection/acceptance cases for tampered
  snapshot payload/summary hashes, revision/body/identity mismatches, unknown or
  date-only/future revisions, cutoff boundary inclusion, multiple scoring
  versions, duplicates, unverified discipline, fixture relabeling and legacy
  artifacts.

Generated from the C25 track implementation using the pinned venv; see
`contract/c25-training-label-source-binding-contract.md` for schema/API.
