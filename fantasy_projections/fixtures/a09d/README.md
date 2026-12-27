# Goal-corrective A09d contract fixture (synthetic-only)

**SYNTHETIC CONTRACT METADATA ONLY — NOT REAL OOF OR REAL EVIDENCE.**

This package contains compact contract metadata for A09d real-head
composition/export (`fantasy_projections/ml_components_a09d.py`). It contains
no real player/game rows, no fitted weights and no real evidence. Synthetic
head artifacts used by tests are built at runtime via
`ml_components_a09d.build_synthetic_matched_head_bundle` and are explicitly
labelled `synthetic_fixture_only_not_real_oof`.

- Contract metadata: `contract.json` (predeclared arms, scoring configurations,
  common-manifest version, default thresholds/cutoffs, synthetic-only labels,
  real-evidence blockers and expected real commands).
- Former-27 exposure failure-mode recheck uses the published A16a/A05 canonical
  scoring-line/exposure fixture at
  `fantasy_projections/fixtures/a16a/canonical_scoring_line_fixture.json`
  (synthetic-only; SHA-256
  `4a8d93806a9e5cdf6e14ec7012858e946f8363afaa0ac308dbcf7361a73c2ad8`).
- Real fold-specific A09a/A09b/A09c artifacts and a genuine released whole-line
  comparator remain blocked under checkpoint-3 authorization; this module never
  fabricates real evidence, never selects an arm from validation outcomes and
  never activates a candidate.
- C23b binds earlier-OOF residual/dependence rows and ledgers to frozen
  prediction packages, exact earlier outcome revision timestamps/hashes and the
  shared C23a/C23b cutoff contract (`c23-composer-evidence-cutoff-1`,
  `c23b-composed-residual-ledger-1`); fixture/synthetic rows are diagnostic
  only and never authoritative.

Verify checksums: `(cd fantasy_projections/fixtures/a09d && sha256sum -c SHA256SUMS)`.
