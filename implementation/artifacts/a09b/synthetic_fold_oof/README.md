# A09b synthetic shooting fold OOF artifacts (NOT REAL EVIDENCE)

Generated deterministically by `implementation/goal-corrective-a09b-fixture-generator-20261222T165915Z.py` from `fantasy_projections/fixtures/a09b/` synthetic fixtures with `syntheticOnly=true`, `notRealEvidence=true`, fixed execution timestamp `2026-12-22T16:59:15+00:00` and fixed artifact seed inputs.

- `fold_1`..`fold_6`: per-fold `artifact_manifest.json`, `payload.json` and `models.pkl` (A09b `a09b-shooting-fold-artifact-1`, fit cutoff strictly before each fold's earliest validation origin, earlier-OOF Gamma/Beta dispersion calibration, fold/tuning/evidence/provenance metadata, boosted Poisson attempts and logistic conversion heads).
- `oof_manifest.json`: deterministic fold manifest (hashes, fit cutoffs, training/validation coverage, calibration summaries).
- `exposure_package.json`: byte copy of the synthetic A09a-compatible shared exposure package consumed by the inference seam.
- `predictions_compact.json`: compact per-case distributions for the 12 selected fold validation cases (2 per fold; 6 usable, 6 explicit exposure-fallback).
- `predictions_draws.jsonl.gz`: deterministic gzip JSON lines with aligned shooting draws/minutes/scores for A09d composition checks.
- `SHA256SUMS`: raw-file SHA-256 checksums.

These are synthetic contract artifacts only, not real point-in-time OOF evidence, not fitted minutes-head outputs, and never countable toward review gates or model activation.
