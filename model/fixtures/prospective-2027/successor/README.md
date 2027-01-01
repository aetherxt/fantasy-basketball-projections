# Successor (protocol v2) synthetic H24 fixture

Deterministic, entirely synthetic dry-run fixture for the Part I Fix 4
successor protocol (`protocol.version=2`, `firstEligibleSlotUtc=2027-01-01T18:00:00Z`).
No database, capture store or real player data is read; the footer marks the
fixture `syntheticOnly`/`notRealEvidence` and it can never qualify a model for
release.

Contents:

- `store/` — synthetic two-slot forecast store (24 records / 12 cases, both
  arms).  Records carry the Fix 1 origin-known issue evidence contract and
  serving/non-diagnostic provenance; the distinct publication commit time is
  on the capture-manifest slot (`actualCommitUtc` / `publishedAtUtc` /
  `publication.actualCommitUtc` / `timing.actualCommitUtc`).
- `universe.jsonl`, `capture-manifest.json` — 12 universe rows over two
  captured H24 slots in the v2 study window:
  `H24@2027-01-01T18:00:00Z` (game `0022600492`, target `2027-01-02`, 8 cases)
  and `H24@2027-01-02T00:00:00Z` (game `0022600493`, target `2027-01-03`,
  4 cases).
- `final-labels/` — separate final-label package (16 labels): 9 verified
  played outcomes, 1 verified DNP, 2 pending captured targets, 1 follow-up on a
  captured game (not a missed slot), 1 follow-up before the v2 study start
  (predecessor-gap region, not a v2 missed slot), and 2 labels for the
  uncaptured game `0022600494` (tipoff `2027-01-02T22:00:00Z`, H24 origin
  `2027-01-01T22:00:00Z`) that derive one missed H24 slot inside the v2
  window.
- `cohorts.json` — origin-known cohort flags for the 12 cases (one debut
  `960005`, one role expansion `960002`, stable role otherwise).
- `expected.json` — independently counted denominators and expectations,
  including draft vs frozen release pair counts, the three release-denial
  cases and the missed-slot/accountancy counts.
- `build_fixture.py` — deterministic builder.  Re-run from the project root:

```sh
PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 model/.venv/bin/python \
  model/fixtures/prospective-2027/successor/build_fixture.py
```

The builder also accepts a frozen v2 protocol + on-disk sha256
(`build_package(tmp, protocol=frozen, protocol_sha256=..., protocol_path=...)`)
so tests can rebuild the same synthetic package in a temporary directory for
release-eligibility assertions.

Release semantics exercised:

- Under the **draft** v2 protocol dry-run: 8 diagnostic matched pairs and 0
  release-eligible pairs (`protocol_not_frozen` global reason); fit/timing
  denial reasons are still attached to the three bad baseline records.
- Under a **frozen** v2 protocol: 8 diagnostic matched pairs and 5
  release-eligible pairs; the three baseline records stay release-denied:
  - `960007`: `fitCutoffUtc` equals the record origin
    (`fit_cutoff_not_before_record_origin`);
  - `960009`: record-level commit evidence `2027-01-01T18:35:00Z` crosses the
    +/-30 min publication window (`publication_commit_outside_origin_window`);
  - `960013`: baseline `fitCutoffUtc=2026-12-14T23:59:59Z` is below the
    baseline rolling floor `2026-12-15T00:00:00Z`
    (`fit_cutoff_before_declared_floor`).
- Baseline component fallbacks: 4 fallback rows (`DISCIPLINE_PARTIALLY_VERIFIED`
  3, `GAME_TOTALS_FALLBACK` 1) and 1 abstention (`abstained_no_personal_history`,
  not covered, not zero-filled); component statuses: closing 9 applied / 3
  unavailable, role 10 / 2, matchup 12 / 0.
- Missed slots: 1 label-derived missed slot in the v2 window
  (`H24@2027-01-01T22:00:00Z`, 2 label-derived cases lower bound), reported
  separately from the capture-conditional coverage denominators (12 captured
  cases); the protocol's declared predecessor gap (10 slots, 9 uncaptured,
  306/354 v1-eligible cases through 2026-12-31T02:00:00Z, 23:00Z v1 first
  pair captured) is reported as historical gap evidence only.

Dry-run command:

```sh
PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 model/.venv/bin/python \
  -m model.pretip_grade grade \
  --fixture model/fixtures/prospective-2027/successor \
  --protocol implementation/prospective-2027/protocol/protocol.v2-draft.json \
  --out-root data/eval/prospective-2027/grading/dry-run-v2
```
