# Corrective A09a — corrected minutes/OOF artifact contract metadata

This package contains only the small contract metadata for corrective
assignment **A09a — Minutes and exposure OOF** (`contract.json`). It is not
real evidence and contains no fitted model weights or player/game rows.

- Producer/consumer module: `fantasy_projections/ml_minutes_oof.py`
- CLI commands (additive, inactive): `minutes-oof-fit`,
  `minutes-oof-export-fixtures`, `minutes-oof-verify`,
  `minutes-oof-build-synthetic-fixture`
- Production inference interface for A09d:
  `load_minutes_fold_artifact(path, ...)` returning `MinutesOOFHead` with
  `predict_exposure`, `predict` and `validate_output`; bundle verification via
  `verify_minutes_oof_bundle(root)`.
- Synthetic-only working fixture artifacts are generated deterministically
  (not stored in this package because they contain binary `.npz` arrays) under
  the track handoff path
  `implementation/fixtures/a09a_minutes_oof_synthetic_bundle/` with
  `syntheticOnly=true`, `notRealEvidence=true` and
  `evidenceKind=synthetic_fixture_not_real_oof`. The production loader rejects
  them unless `allow_synthetic_fixture=True` is explicitly requested.

Real fold artifacts must be fitted from an authorized frozen corrected dataset
and corrected split manifest with earlier-only membership/tuning; checkpoint 3
lacks that authoritative dataset (see the A09a report blockers and exact
verification/fit commands).

Verify checksums from this directory:

```bash
sha256sum -c SHA256SUMS
```
