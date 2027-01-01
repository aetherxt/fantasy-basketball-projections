# Part I Fix 1 handoff — enforce the live publication clock and freeze boundary

**Owner:** `fix1-clock` (shared task `task-1`).
**Baseline:** `c6a4104` (clean tree at start; no `data/` directory in checkout).
**Completed (UTC):** 2027-01-01T16:17:05Z.
**Plan:** [Part I Fix 1](../plan/tasks.md#fix-1-enforce-the-live-publication-clock-and-freeze-boundary).
**Report:** [part-1-fix-1-live-publication-clock-20270101-161705Z.md](../part-1-fix-1-live-publication-clock-20270101-161705Z.md).
**Timing contract:** [timing-contract.md](timing-contract.md).

## Changed files (frozen for v2 sourceHashes)

| File | SHA-256 | Notes |
| --- | --- | --- |
| `model/pretip_capture.py` | `38c07e87e913ab84441836598395905f64a8c3d5b1f4a669f9a222580f853166` | clock modes, live/fixture enforcement, freeze/first-eligible/window/tipoff, commit evidence, protocol-aware v2 store manifest, preflight, replay/recovery evidence |
| `model/pretip_serving.py` | `db43c179b319df11ad0716ab34f66e435207e7c71b58aef177ef774ca7e10f23` | `records_from_predictions`: strict pre-tip `lateIssuance`, issue-only provenance timing, diagnostic provenance for fixture/override captures |
| `tests/test_pretip_capture.py` | `80a45dea8ea61f19a6dbd1e5a9f1f7545ba455726d5266833c42428f649b6623` | updated normal fixtures to valid frozen/early-freeze protocols; added `LivePublicationClockTests` (10 tests) and resume/commit assertions |

No edits to `model/pretip_grade.py`, `model/prospective_protocol.py`, protocol
artifacts, `plan/*.md`, `implementation/README.md`, `plan/runbook.md`, or other
agents' files. No git commit was made.

Deliverables under `implementation/prospective-2027/part-1-fix-1/`:
`reproduce_fix1.py`, `reproduction-baseline.json`,
`reproduction-fixed.json`, `reproduction-comparison.json`,
`timing-contract.md`, `handoff.md`.

## What was wrong (baseline reproduction)

With a frozen protocol declaring `frozenAtUtc=2026-12-30T20:15:00Z`, H24 origin
`2026-12-30T20:00:00Z`, and `capture --now 2026-12-30T20:01:00Z`, baseline
`run_capture` used `serving.iso_now(args.now)` for issue evidence and saved
serving (non-diagnostic) records with `actualIssueUtc=2026-12-30T20:01:00Z`
and `withinPublicationWindow=true`. That issue timestamp predates the freeze,
the `--now` clock override was available on the live path, and the actual write
happened on 2027-01-01T14:56:44Z (slot `publishedAtUtc`), yet nothing in the
capture path rejected or marked the forged clock. See
`reproduction-baseline.json` and the comparison table in the report.

## What changed

1. **Actual wall clock on every live path.** Live issue and commit evidence
   come from `_wall_clock_now()` (actual wall clock); `--now` / explicit
   `actual_issue_utc` / `fixture_commit_utc` are rejected outside the explicit
   fixture clock mode. Live rules apply to all capture roots
   (`_is_live_root` is informational only).
2. **Explicit fixture-only clock path.** `--fixture-clock` /
   `--clock-mode fixture` allows `--now` and marks every record
   `diagnostic=true` with `provenance.kind="retrospective_diagnostic"`, and the
   slot `diagnostic=true`, `clockMode="fixture"`. Fixture clock is refused on
   the live prospective capture area (`data/eval/prospective-2027/`, including
   `capture-v2`). A fixture-clock staging attempt cannot be resumed live
   (`metadata_conflict`, no writes).
3. **Frozen protocol + freeze boundary.** Live capture/resume requires a
   frozen protocol with canonical `protocol.frozenAtUtc` (non-canonical or
   missing rejected). `issue <= frozenAtUtc` is rejected before any write, even
   with `--allow-outside-window` or fixture clock. A draft protocol is allowed
   only with `--fixture-clock --allow-draft` diagnostic exercises.
4. **First eligible slot + protocol tolerance.** `origin >=
   protocol.firstEligibleSlotUtc` and `h24.publicationToleranceMinutes` are read
   from the protocol; v2 is accepted without hard-coded version/origin values.
5. **Strict pre-tip + window on issue and commit.** Both the pre-write issue
   and the post-append commit must be inside the window, after freeze (except
   override diagnostics), and strictly before the earliest origin-known tipoff
   (`<`, not `<=`). `lateIssuance` in records and slot issue flags use `>=`.
6. **Distinct post-append commit evidence.** Records are immutable and appended
   before commit is measurable, so records carry issue evidence only; commit is
   measured after the atomic append and post-append read and stored in the
   capture-manifest slot (`actualCommitUtc`, `publishedAtUtc`,
   `publication.actualCommitUtc`/`committedAtUtc`, `timing.actualCommitUtc`) and
   staging `publication` (persisted immediately after commit, before metadata
   writes). Tested ordering: issue clock -> atomic append -> commit clock.
7. **Write crossing the window/tipoff.** If the post-append commit crosses
   ±30 min or reaches tipoff, the slot records the real commit and
   `commitWithinWindow=false`/`bothWithinWindow=false`/`bothBeforeTipoff`/
   `qualifiesForRelease=false`; without `--allow-outside-window` the capture
   raises after recording the non-qualifying evidence (the immutable rows stay,
   the grader denies release with `publication_commit_outside_origin_window` /
   `publication_commit_at_or_after_origin_known_tipoff`); with the audited
   override the capture is diagnostic and never release-eligible.
8. **Audited override is diagnostic.** Passing `--allow-outside-window` itself
   makes the capture diagnostic (even if issue/commit happen to be in-window),
   with `auditedTimingOverride=true`, `provenance.kind="retrospective_diagnostic"`,
   and `qualifiesForRelease=false`.
9. **Replay and recovery preserve original evidence.** `_publish_predictions`
   replay path and `run_resume`/`run_capture` replay are read-only, sample no
   clock, rewrite no byte, and report `originalPublication` issue/commit/
   verdicts. Crash recovery preserves original issue + commit evidence from
   manifest/staging; when commit evidence was lost entirely, recovery keeps the
   issue but records no commit and does not qualify (no fabricated commit).
10. **Protocol-aware store manifest for v2+.** v1 store manifest bytes are
    unchanged (asserted SHA-256 `d053b38f...`); v2+ stores emit a structured
    `cutoffPolicy.fitCutoffPolicy`, accurate fit-cutoff prose,
    `firstEligibleSlotUtc`, protocol tolerance and updated fitHashes policy
    text.
11. **Preflight stays read-only, uses real wall clock.** Reports protocol
    freeze/first-eligible/tolerance and origin window/tipoff; errors when a
    frozen protocol has `now <= frozenAtUtc` or origin predates
    `firstEligibleSlotUtc`; warns for outside-window/post-tip; reads no clock
    override.

## Verification (final bytes)

Commands run from the project root with the pinned interpreter:

```sh
PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 \
  model/.venv/bin/python -m unittest \
  model.test_pretip_capture model.test_pretip_grade \
  model.test_prospective_capture model.test_prospective_contract \
  model.test_prospective_eval
PYTHONDONTWRITEBYTECODE=1 model/.venv/bin/python \
  -m model.fixture_integrity verify
PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 \
  model/.venv/bin/python \
  implementation/prospective-2027/part-1-fix-1/reproduce_fix1.py \
  --label fixed \
  --out implementation/prospective-2027/part-1-fix-1/reproduction-fixed.json
```

Observed on final bytes:

- `model.test_pretip_capture`: **25 tests OK (1 skipped)** (baseline 15, +10
  `LivePublicationClockTests`; the skip is the DB integration class because
  `data/` is absent).
- `model.test_pretip_grade`: **33 tests OK**.
- `model.test_prospective_capture`: **22 tests OK**; `model.test_prospective_contract
  model.test_prospective_eval`: **36 tests OK**.
- Combined: **116 tests OK (3 skipped)**; baseline combined was 106 (3 skipped).
- `model.fixture_integrity verify`: exit 0, `ok=true`, 0 problems (counts in the
  final run reflect concurrent worktree additions by other agents; all listed
  checksums verified).
- Reproduction re-run on fixed code: `forged_live_now`, `forged_fixture_clock_
  before_freeze`, `forged_fixture_clock_at_freeze` -> rejected; `fixture_clock_
  after_freeze` -> diagnostic published, grader `(explicitPairs=0,
  releaseEligiblePairs=0)`; `live_real_clock_no_override` -> rejected;
  `live_real_clock_audited_override` -> diagnostic published, grader `(0, 0)`.
- No `data/` directory was created in the checkout; all tests use temporary
  directories.

## Data-availability limitations

- This checkout has no `data/` tree (no main DB, no live capture store, no
  fresh snapshot). Reproduction and all new tests use the existing synthetic
  helpers (`_synthetic_slot`, temp capture roots, `_publish_predictions`,
  `_write_protocol_file`, `tests.test_pretip_grade._frozen_protocol_file`).
  `reproduce_fix1.py` mocks `_prepare_slot` to the synthetic slot and hashes a
  tiny placeholder DB file only; it never opens or writes a real database.
- The three integration tests that need the main DB remain skipped, as at
  baseline. The existing resume-recovery and grader-flow tests exercise live-like
  valid timing via patched live clock sequences.
- First-pair live evidence, the frozen protocol artifact and existing grades
  were not modified; the real v1 protocol file is unchanged.

## Handoff to Fix 2 / Fix 3 / Fix 4

- **Fix 2 / Fix 3:** timing contract in
  [timing-contract.md](timing-contract.md) lists every emitted field/container
  and semantics. `pretip_grade.py` was not edited and needed no change: normal
  live capture grades to 1 release-eligible pair; commit crossing, commit at
  tipoff, pre-freeze, fixture-clock and audited-override captures yield 0
  release-eligible pairs with the expected denial reasons; replay preserves the
  original issue and commit evidence; recovery preserves valid commit evidence
  and marks unknown-commit recovery non-qualifying.
- **Fix 4:** v2 protocol fields consumed: `firstEligibleSlotUtc`, canonical
  `frozenAtUtc`, `h24.publicationToleranceMinutes`, `fitCutoffPolicy`. v2 store
  manifest is protocol-aware (`cutoffPolicy.fitCutoffPolicy`, accurate prose,
  `firstEligibleSlotUtc`, fitHashes policy, tolerance). Non-default capture
  roots get full live rules; origin == firstEligibleSlotUtc is accepted; origin
  before it is refused; fixture clock is refused on `data/eval/prospective-2027/`
  roots. Note for Fix 4's grader: live slots emit `clockMode="live"` (records
  and slot), and combined flags as documented; no grader change requested.
- **No grader defects found** in this work; no issues escalated to lead
  requiring `pretip_grade.py` edits.

## Clean-up

All test/reproduction temporary directories are created with `tempfile` and
removed in `finally`/`TemporaryDirectory` teardown. No run-owned scratch tree
was retained. Working tree also contains other agents' concurrent changes
(Fix 4, Fix 5, Part II); only the three files above plus the Fix 1 deliverables
are owned by this task.
