# A07 corrected direct-score OOF synthetic fixture

`syntheticOnly: true`, `notRealEvidence: true` contract fixture for A07.

- `direct_oof_synthetic_fixture.json` is a synthetic scenario specification
  (dates, scoring outcomes, negative/fractional lines, coverage-unusable and
  invalid-feature cases, a non-cohort official Out row, and expected block /
  status / calibration / tuning memberships). It is used only by
  `fantasy_projections/test_ml_direct_oof.py` and must never be imported into a
  production or real evidence database, counted toward coverage, or used for
  activation or release-gate claims.
- Tests build the synthetic corrected dataset/cases/outcomes from this file at
  run time so no binary fixture bytes or fitted artifacts are committed.
- Verify package checksums with `sha256sum -c SHA256SUMS`.
