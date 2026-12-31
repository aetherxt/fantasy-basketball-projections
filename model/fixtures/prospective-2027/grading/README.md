# Part I.4 grading fixture

Synthetic, self-contained grading fixture for the prospective H24 grader
(`model/pretip_grade.py`). It contains no real player data and no DB access;
it is a dry-run fixture only and can never qualify a model for release.

Contents:

- `store/` — immutable forecast store copied from the Part I.3 capture
  fixture (`model/fixtures/prospective-2027/capture/store/`): 15 records /
  8 cases, both arms (`released_baseline`, `recent_workload`), provenance
  kind `fixture` (so the dry-run comparator is not release-eligible).
- `universe.jsonl`, `capture-manifest.json` — eligible universe and slot
  manifest copied from the capture fixture (grading-fixture provenance note
  added to the capture manifest).
- `final-labels/` — separate canonical final-label package built from the
  capture fixture `labelHint`s: normal pair (`900001` verified played),
  official zero (`900002` verified DNP), baseline abstention + candidate-only
  debut (`900003` verified played), fallback pair pending (`900004` pending),
  missing final (`900005` missing), late-issuance pair (`900006` verified
  played; excluded from the primary score at the record level),
  revised-tipoff pair (`900007` verified played with
  `scheduleIdentity=revised` and final tipoff 21:30Z; excluded as revised
  game identity), candidate missing forecast (`900008` verified played), plus
  three follow-up appearances for `900001` (2027-01-02..04) used only for the
  I.2 episode persistence label.
- `cohorts.json` — origin-known cohort flags for the 8 cases (debut for
  `900003`, role expansion for `900001`, stable role otherwise).
- `episodes.json` — one origin-known role-expansion trigger for `900001`
  (known 2026-12-30T14:16:22Z; next team game is the captured 12/31 target).
- `expected.json` — independently counted denominators (full/primary eligible
  outcomes and states, coverage buckets per arm, matched pair count,
  standalone counts, official-zero policy table, exclusions, episode count).
- `build_fixture.py` — deterministic builder. Re-run from the project root:

```sh
PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 model/.venv/bin/python \
  model/fixtures/prospective-2027/grading/build_fixture.py
```

The fixture bytes are pinned in the frozen protocol's `artifacts.fixtureHashes`
(hashes in `implementation/prospective-2027/part-1-task-4/source-and-artifact-hashes.txt`).

Tests: `tests/test_pretip_grade.py` (`FixtureGradeTests` asserts every
`expected.json` value; other test classes build their own synthetic stores in
temporary directories for strict ties, DNP/pending/missing, official zero,
latest common origin, rescheduling, corrected final, invalid comparator,
leakage, duplicate replay and DB ingestion).

Dry-run grade command:

```sh
PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 model/.venv/bin/python -m model.pretip_grade grade \
  --fixture model/fixtures/prospective-2027/grading \
  --protocol implementation/prospective-2027/protocol/protocol.draft.json \
  --out-root data/eval/prospective-2027/grading/dry-run
```
