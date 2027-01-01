# Prospective-2027 absence redistribution fixture

Synthetic, deterministic fixture for the evaluation-only adapter
`model/challenger_absence.py` (Part II Task 3).  It is **not** real NBA data and
is used only for code-behavior tests; the retained-data diagnostic lives under
`implementation/prospective-2027/part-2-task-3-absence/`.

## Files

- `cases.json` — 16 selection scenarios: single/multiple absent teammates,
  late report starting on the target date, return-to-lineup, trade/team change,
  played conflict, recipient exclusion, duplicate episodes, unknown/partial
  roles, missing episode coverage, recipient role fallback, other-team episode,
  no-absence control and role-bin boundaries.  Each item carries its own
  episode/outcome rows and the expected `select_case_absence` result.
- `fit-example.json` — synthetic fit cohort (controls, single-absence cells,
  multi-role share mixes, repeated origins with weight 1/3, ignored fallback
  rows) plus the expected `fit_absence_model` result (control shrinkage,
  share-weighted cells, pooled effect, OOF shrinkage selection, shrunk cells).
- `apply-example.json` — five synthetic 320-draw-compatible cases (5 draws) and
  three parameter sets (base, extreme-cap, zero-effect) with expected
  `quiet` multipliers, identity flags, coherent counts, minutes and scores for
  each arm.
- `manifest.json` — fixture identity, versions and file hashes.
- `SHA256SUMS` — raw-file digests verified by `load_absence_fixture()` and
  `python -m model.fixture_integrity verify`.
- `build_fixtures.py` — deterministic builder.

## Reproduce

```sh
PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 model/.venv/bin/python \
  model/fixtures/prospective-2027/absence/build_fixtures.py
PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 model/.venv/bin/python \
  -m model.test_challenger_absence
```
