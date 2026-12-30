# A10b synthetic fixture package

`syntheticOnly: true`, `notRealEvidence: true`. Contains deterministic
synthetic contract cases for the A10b exact CRPS mixture/optimizer checks,
strict-threshold tie semantics, saved weekly Lock-In strict-beat grading and
predeclared gate/bootstrap settings. It contains no real observations, fitted
model, or performance claim, must never be imported into a production/real
evidence database, and must never count toward a real prospective sample or
release gate.

`a10b_synthetic_fixture.json` is loaded read-only by
`test_ml_ensemble_a10b.py`; no production code path reads this directory.
