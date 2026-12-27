# A09b synthetic shooting fold OOF fixture

**SYNTHETIC CONTRACT FIXTURES ONLY — NOT REAL EVIDENCE.**

These files exercise the A09b fold-specific shooting head runner, strictly earlier fold membership/cutoffs, earlier out-of-fold Gamma/Beta dispersion calibration, deterministic draws, canonical scoring and the A09a shared-exposure inference seam. Every player, game, date, box line, outcome, minutes array and exposure is synthetic (`syntheticOnly: true`, `notRealEvidence: true`). They must never be imported into a production/real evidence database, counted toward coverage/OOF/release gates, or labeled real OOF.

- `synthetic_fold_oof_fixture.json` — 48 pre-fold-1 training outcomes, 105 fold-1 validation outcomes (overdispersed to exercise earlier-OOF Gamma/Beta dispersion selection), 6 validation outcomes for each of folds 2-6 with repeated lead origins, excluded DNP/provisional/non-regular-season rows, sparse feature templates and case specifications. Fold membership and rolling fold windows follow the frozen `mf.ROLLING_FOLDS` contract.
- `a09a_synthetic_exposure_package.json` — A09a-compatible `shared-exposure-1` exposure fixtures for two validation cases per fold (fractional minutes, regulated overtime <= 48 + OT, period profiles, one explicit exposure-fallback draw, unique scenario IDs). A09b only consumes these arrays; it never samples minutes.
- `SHA256SUMS` — raw-file SHA-256 checksums.

Verify with `cd fantasy_projections/fixtures/a09b && sha256sum -c SHA256SUMS`.
