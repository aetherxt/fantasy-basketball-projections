# Part I.5 audit fixes — Fix 2 release provenance and Fix 3 interrupted-slot recovery

**Completed (UTC):** 2026-12-31T18:09:25Z
**Baseline commit:** `d3a568c98748bcbc8b8fae73c08344942787d930`
**Plan:** [Part I Fixes 2 and 3](../plan/tasks.md#p5-prospective-capture-and-grading-audit-fixes)
**Scope:** `model/pretip_grade.py`, `model/pretip_capture.py`,
`tests/test_pretip_grade.py`, `tests/test_pretip_capture.py`. No frozen
protocol, capture-store record, final-label package, grade, serving default or
dashboard file was edited. Fix 1's live-clock implementation and Fix 4's
successor-protocol freeze remain separate assignments.

## Fix 2 — consistent capture provenance for release eligibility

`model.pretip_grade.run_grade` now builds a release-eligibility decision
before forming release pairs.  Diagnostic selection, coverage denominators,
matched pairs and the episode/strata reports are unchanged; a bad package
keeps valid diagnostic grading and receives explicit release reasons instead.

The release path verifies:

- the frozen protocol id/version/status/frozenAtUtc/rulesSha256 and on-disk
  protocol sha256 against the store manifest and capture manifest, including
  missing protocol identity/hash fields;
- the store manifest (`storeManifestSha256`, protocol, scoring) and the
  capture-manifest store link; record validation remains the contract
  package's own integrity check;
- the selected slot's capture-manifest entry: case-key roster/count/hashes,
  per-slot universe-row count and canonical-row hash, tiered record count and
  record-file hash (a historical whole-store hash is accepted only when it is
  a recorded store append-log snapshot, so an earlier valid slot stays valid
  after a later slot is appended), game ids and publication flags;
- the loaded universe file hash/row count and the case roster/case metadata
  persisted in records, including slot universes that are missing, partial or
  omit the slot entirely;
- actual issue **and** distinct commit evidence (record/timing/publication
  aliases, capture-manifest slot fallback) against the protocol freeze time,
  the origin-known H24 ±30-minute window, the origin-known tipoff and the
  resolved final tipoff; a commit that crosses a boundary is ineligible even
  when the pre-write issue timestamp was inside it;
- each selected arm record's `fitCutoffUtc`: the v1 strict-before-first-origin
  rule, or a successor protocol's declared fixed cutoff / rolling per-origin
  rule with an optional floor (`fitCutoffPolicy`, `fitCutoffRule`, `fitPolicy`
  under the protocol/eligibility/h24/gates blocks, plus dict/date aliases);
- label-leakage findings as a hard release gate, alongside a
  `releaseProvenanceConsistent` gate check and explicit
  `releaseEligibility` package/slot/denial reasons in the scorecard.

The frozen grading fixture's draft protocol, fixture provenance, wrong or
missing protocol/store/universe evidence, a missing or wrong slot entry,
wrong case roster/hashes, publication/commit timing failures, leakage and
illegal fit cutoffs all reduce `matched.releaseEligiblePairs` to zero.  A
valid frozen fixture pair keeps its release pair; an unrelated valid slot in
a two-slot package stays eligible when the other slot's universe metadata is
wrong, and replacing that package with the correct one restores both pairs.
The `grade` CLI path is covered as well as the helper.

## Fix 3 — recover metadata for the requested interrupted slot

`model.pretip_capture.run_resume` now verifies the requested slot's immutable
records, universe rows and capture-manifest entry instead of treating any
existing capture manifest as sufficient for replay.

- A complete, matching records/universe/manifest set returns the read-only
  `replayed` report; a second successful resume leaves records, universe,
  capture manifest and staging byte-identical.
- If slot A was published and slot B was interrupted after its immutable
  record append (before the universe write) or after the universe write
  (before the capture-manifest update), resume rebuilds only the missing B
  metadata.  A's manifest entry and rows are retained, forecast record bytes
  are untouched, and the original issue/commit/publication evidence is
  preserved.  Recovery time, evidence source and prior-recovery history are
  recorded separately under `recoveredMetadata` / `recovery` and in the
  report.
- Recovery validates agreement first: staging protocol/store identity,
  stored-row fingerprints, case metadata, universe rows/hashes, manifest
  entry counts/hashes/publication flags and manifest-level hashes.  A valid
  manifest listing B with an incomplete universe is repaired when staging
  supplies the exact rows; when staging is gone and the recorded universe
  hash cannot be reproduced from stored record cases, resume returns an
  explicit `metadata_conflict` without writing.
- Missing staging can be recovered from validated stored records (record-based
  universe reconstruction); conflicting staging identity is reported as
  `metadata_conflict`, conflicting staged predictions are rejected by the
  existing duplicate check, and `--check-only` reports the recoverable gap
  without writing.
- Recovered and unrecoverable states were run through the grader: a recovered
  two-slot package is consistent and release-eligible, while the same package
  after an unrecoverable slot conflict reports release ineligibility without
  crashing.

## Verification

Run from the project root with the pinned interpreter
`model/.venv/bin/python`:

```sh
PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 \
  model/.venv/bin/python -m unittest model.test_pretip_grade
PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 \
  model/.venv/bin/python -m unittest model.test_pretip_capture
PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 \
  model/.venv/bin/python -m unittest \
  model.test_prospective_contract model.test_prospective_eval
PYTHONDONTWRITEBYTECODE=1 model/.venv/bin/python \
  -m model.fixture_integrity verify
```

Observed results (rechecked after the final edits):

- `model.test_pretip_grade`: 33 tests OK.
- `model.test_pretip_capture`: 21 tests OK (including the two-slot recovery
  and grader-flow tests).
- `model.test_prospective_contract model.test_prospective_eval`: 36 tests OK.
- `model.test_prospective_capture`: 22 tests OK.
- `model.fixture_integrity verify`: `ok=true`, 0 problems.
- A scratch regrade of the original live first-pair store against the current
  label package reports no protocol-check issues, both release package and
  slot checks eligible, 0 matched/release pairs (outcomes remain pending), and
  makes no writes to the live capture store or grading root.

## Retained evidence and clean-up

All tests use temporary directories; no run-owned temporary tree was retained.
The original first-pair forecast records, frozen protocol bytes and previous
grade artifacts were not modified.

Changed-file SHA-256 at completion:

| File | SHA-256 |
| --- | --- |
| `model/pretip_grade.py` | `0d5c64c59b4e8fb58e45bebbebeac0fd37fd86ae85f93544c702e165239ee0fc` |
| `model/pretip_capture.py` | `3f89d062273afba9cb8686848717b3e3ae997aabf3fd7ff0ffc5d6c0987217db` |
| `tests/test_pretip_grade.py` | `8de84cc7a75597829525bf88d55a8ed08cc3944b15be02a2abe851a40cbeec53` |
| `tests/test_pretip_capture.py` | `ace31eb35939632ed14ec09d98917e315d3425a201aefa45125ee55ce1bd87e0` |
