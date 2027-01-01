# Part I Fix 1 — enforce the live publication clock and freeze boundary

**Completed (UTC):** 2027-01-01T16:17:05Z
**Baseline commit:** `c6a4104` (clean tree at start; no `data/` directory present)
**Plan:** [Part I Fix 1](../plan/tasks.md#fix-1-enforce-the-live-publication-clock-and-freeze-boundary)
**Handoff:** [implementation/prospective-2027/part-1-fix-1/handoff.md](prospective-2027/part-1-fix-1/handoff.md)
**Timing contract:** [implementation/prospective-2027/part-1-fix-1/timing-contract.md](prospective-2027/part-1-fix-1/timing-contract.md)
**Scope:** `model/pretip_capture.py`, `model/pretip_serving.py`
(`records_from_predictions` only), `tests/test_pretip_capture.py`, Fix 1
deliverables. No edits to `model/pretip_grade.py`,
`model/prospective_protocol.py`, protocol artifacts, frozen fixtures,
`plan/*.md`, `implementation/README.md`, `plan/runbook.md` or other agents'
files. No git commit.

## Summary

Live publication now uses the actual wall clock for both the pre-write issue
time and the post-append commit time. An explicit clock override (`--now` or
API equivalent) exists only in an explicit fixture clock mode
(`--fixture-clock` / `--clock-mode fixture`), whose output is always
diagnostic (`diagnostic=true`, `provenance.kind="retrospective_diagnostic"`)
and never release-eligible. The freeze boundary is hard (`issue >
frozenAtUtc`; issue at or before freeze is rejected pre-write, even with an
audited override). A frozen protocol with canonical `frozenAtUtc` is required
on every live path (draft only with fixture clock + `--allow-draft`).
Publication must satisfy the frozen protocol's tolerance window, strict
pre-tip cutoff and first-eligible origin for **both** issue and post-append
commit. The real commit is retained as distinct evidence in the
capture-manifest slot and staging publication, while immutable forecast
records carry issue evidence only. Replay is read-only and preserves the
original issue/commit/verdict evidence; recovery preserves valid evidence and
never fabricates a commit from issue. `build_store_manifest` is protocol-aware
for successor (v2+) protocols while keeping v1 manifest bytes unchanged.

## Baseline vs fixed reproduction

Reproduction command (no `data/` needed; `_prepare_slot` is mocked to the
synthetic slot and only a placeholder DB file is hashed):

```sh
PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 \
  model/.venv/bin/python \
  implementation/prospective-2027/part-1-fix-1/reproduce_fix1.py \
  --label baseline|fixed \
  --out implementation/prospective-2027/part-1-fix-1/reproduction-<label>.json
```

Protocol: frozen Part I.4 test protocol, `frozenAtUtc=2026-12-30T20:15:00Z`;
H24 origin `2026-12-30T20:00:00Z`; origin-known tipoff
`2026-12-31T20:00:00Z`; synthetic case `900001` (both arms issued); real wall
clock during the runs was 2027-01-01T14:56:44Z (baseline) and
2027-01-01T16:14:48Z (fixed). Full evidence:
`reproduction-baseline.json`, `reproduction-fixed.json`,
`reproduction-comparison.json`.

| Scenario | Baseline (`c6a4104`) | Fixed |
| --- | --- | --- |
| `capture --now 2026-12-30T20:01:00Z` (live path; forged clock before freeze) | **Published** serving records: `actualIssueUtc=2026-12-30T20:01:00Z`, `withinPublicationWindow=true`, `diagnostic=false`; slot `publishedAtUtc=2027-01-01T14:56:44Z` (write happened in 2027); grader `(explicit=1, release=0)` because Fix 2 read the 2027 commit | **Rejected**: `--now is available only with --fixture-clock / --clock-mode fixture; live publication always uses the actual wall clock...`; no store/manifest/staging created |
| `capture --fixture-clock --now 2026-12-30T20:01:00Z` (issue before freeze 20:15Z) | Published serving records `issue=20:01:00Z`, `withinPublicationWindow=true`, `diagnostic=false`; commit 2027; grader `(1, 0)` | **Rejected** at freeze boundary: `publication issue time ... is at or before the frozen protocol boundary frozenAtUtc=2026-12-30T20:15:00Z`; no store |
| `capture --fixture-clock --now 2026-12-30T20:15:00Z` (issue == freeze) | Published serving records `issue=20:15:00Z`, `withinPublicationWindow=true`; commit 2027; grader `(1, 0)` | **Rejected** at freeze boundary; no store |
| `capture --fixture-clock --now 2026-12-30T20:20:00Z` (after freeze, in window) | Published serving/`diagnostic=false` records; slot `publishedAtUtc=2027-...`; grader `(explicit=1, release=0)` only because of the 2027 commit | Published **diagnostic**: records `diagnostic=true`, `provenance.kind=retrospective_diagnostic`; slot `actualCommitUtc=2026-12-30T20:20:01Z`, `diagnostic=true`, `clockMode=fixture`, `qualifiesForRelease=false`; grader `(explicit=0, release=0)` |
| `capture` live real wall clock, no override | Rejected: `publication time 2027-... is 2576.7 min late ... refusing to publish outside the H24 publication window` | Rejected pre-write: `publication issue time 2027-... is ... late ...; refusing live publication outside the H24 publication window / strict pre-tip cutoff`; no store |
| `capture --allow-outside-window` live real wall clock | Published serving records (`diagnostic=false`) with 2027 issue/commit; grader `(0, 0)` from timing | Published **diagnostic** (`diagnostic=true`, `provenance.kind=retrospective_diagnostic`, `auditedTimingOverride=true`, `qualifiesForRelease=false`); slot commit evidence `2027-01-01T16:14:48Z`; grader `(0, 0)` |

The baseline defect is visible in the first three rows: records were saved
with a pre-freeze `20:01Z`/`20:15Z` issue timestamp and
`withinPublicationWindow=true` even though the protocol froze at `20:15Z` and
the real write happened in 2027. The fixed capture either rejects the forged
clock before writing (live rules) or marks fixture-clock output diagnostic and
ineligible before it can reach a release pair.

## Implementation

Detailed field-by-field contract: [timing-contract.md](prospective-2027/part-1-fix-1/timing-contract.md).

- **Clock modes:** live is the default for every capture path (including
  alternate/successor roots); live rules no longer depend on `_is_live_root`.
  Explicit overrides require fixture clock mode; fixture clock is refused for
  roots under the live `data/eval/prospective-2027/` area. Fixture-clock
  staging cannot be resumed live (`metadata_conflict`, no writes).
- **Freeze / protocol:** `load_protocol` requires a canonical
  `frozenAtUtc` for frozen protocols; live publication/resume requires a
  frozen protocol; `issue <= frozenAtUtc` is rejected pre-write even with
  `--allow-outside-window`; `origin >= firstEligibleSlotUtc`; tolerance from
  `h24.publicationToleranceMinutes`.
- **Strict timing:** issue and post-append commit must both satisfy
  `t > freeze`, `|t - origin| <= tolerance`, `t < earliest origin-known
  tipoff`, and `commit >= issue`. `lateIssuance`/`beforeTipoff` use strict
  `>=`/`<` tipoff semantics matching the grader.
- **Commit evidence (distinct from issue):** measured after the atomic store
  append and post-append read. Records are immutable and pre-append, so they
  carry issue evidence only; commit is recorded in capture-manifest slot
  (`actualCommitUtc`, `publishedAtUtc`, `publication.actualCommitUtc`/
  `committedAtUtc`, `timing.actualCommitUtc`) and staging `publication`
  (persisted immediately after commit). A test asserts the order
  `issue clock -> append -> commit clock`.
- **Write crossing window/tipoff:** manifest publication records the real
  commit and combined verdict flags (`commitWithinWindow=false`,
  `bothWithinWindow=false`, `bothBeforeTipoff=false` at tipoff,
  `qualifiesForRelease=false`); without the audited override the capture
  raises after writing that non-qualifying evidence (immutable rows remain,
  grader denies release); with the override it completes as diagnostic.
- **Audited override:** `--allow-outside-window` itself makes the capture
  diagnostic/ineligible, even when sampled times are in-window.
- **Replay/recovery:** replay paths are read-only, sample no clock, write no
  byte, and report `originalPublication` (issue, commit, evidence source,
  verdicts). Recovery preserves original issue/commit/publication evidence;
  missing commit evidence is not inferred from issue (slot records null commit
  and does not qualify).
- **v2-aware store manifest:** v1 bytes unchanged
  (`d053b38f51c16287b3077761f2e32e4a4443d61bd2d72d6214c5699d3956e81b`); v2+
  emits `cutoffPolicy.fitCutoffPolicy`, accurate fit-cutoff prose,
  `firstEligibleSlotUtc`, protocol tolerance and fitHashes policy text.
- **Preflight:** read-only, real wall clock, reports freeze/first-eligible/
  window/tipoff; errors if frozen protocol has `now <= frozenAtUtc` or origin
  predates `firstEligibleSlotUtc`; warns outside window/post-tip.
- **Normal test fixtures:** `_protocol_dict` / `_write_protocol_file` now
  default to frozen protocols with an early freeze
  (`2026-12-29T00:00:00Z`) and explicit `firstEligibleSlotUtc
  =2026-12-30T20:00:00Z`, so normal publications are valid; dedicated tests
  cover pre-freeze/at-freeze, draft-on-live, forged clock and commit
  boundaries.

## Acceptance evidence (tests)

`tests/test_pretip_capture.py::LivePublicationClockTests` (10 tests) plus
updated existing resume/grader tests cover each acceptance item:

| Acceptance item | Test / evidence |
| --- | --- |
| Normal H24 commit (live, release-eligible through grader) | `test_normal_live_h24_issue_and_post_append_commit_evidence`: issue 20:01:00Z, commit 20:01:02Z, order issue -> append -> commit, slot evidence fields, grader `explicitPairs=1`, `releaseEligiblePairs=1`, slot eligible, no denied reasons |
| Forged clock must not yield release-eligible output | `test_forged_clock_rejected_live_and_fixture_output_is_diagnostic` (live `--now`/explicit issue rejected pre-write; fixture clock diagnostic + grader `(0, 0)`), `test_issue_at_or_before_freeze_rejected_and_store_unchanged` (fixture `--now 20:01Z` against freeze 20:15Z rejected), `test_run_capture_cli_forged_clock_freeze_and_fixture_diagnostic` (CLI path), `test_fixture_clock_staging_cannot_resume_as_live_publication` (fixture staging resumed live -> `metadata_conflict`, no writes; fixture resume diagnostic) |
| Issue before/equal freeze rejected, store unchanged | `test_issue_at_or_before_freeze_rejected_and_store_unchanged`: 20:01Z, 20:15Z, 20:15Z+override all rejected; snapshot of records/store manifest/append log/universe/capture manifest/staging byte-identical; live outside-window and live `--now` CLI attempts also leave store byte-identical |
| Commit crossing window / at tipoff not qualifying | `test_commit_crossing_window_or_at_tipoff_does_not_qualify`: (a) commit 20:45Z -> raises after evidence; grader denied `publication_commit_outside_origin_window`, `releaseEligiblePairs=0`; replay preserves commit read-only; (b) commit exactly 2026-12-31T20:00:00Z -> denied `publication_commit_at_or_after_origin_known_tipoff`, `releaseEligiblePairs=0`; (c) commit crossing with override -> diagnostic, grader `(0, 0)` |
| Already-ineligible diagnostic capture -> zero release pairs | `test_forged_clock_rejected_live_and_fixture_output_is_diagnostic` (fixture-clock) and `test_audited_override_is_diagnostic_and_grades_to_zero_release` (override in-window and late): grader `releaseEligiblePairs=0` (in-window override also `explicitPairs=0` with `diagnostic_provenance`/`provenance_not_serving:retrospective_diagnostic` denied) |
| Rejected live attempt leaves prospective store byte-unchanged | `test_issue_at_or_before_freeze_rejected_and_store_unchanged` (byte snapshots for records, store manifest, append log, universe, capture manifest, staging); freeze/off-window/`--now` rejections all occur before staging/append |
| Replay keeps original issue + commit evidence | `test_replay_preserves_original_issue_and_commit_without_sampling_clock` (clock patched to raise during replay; both `run_resume` and `_publish_predictions` replay are read-only; `originalPublication` reports original issue/commit/verdict; snapshot identical); existing `test_interruption_before_publication_resume_and_replay`, `test_resume_recovers_second_slot_after_append_before_universe` (pre-recovery staging commit evidence, recovery preserves distinct issue+commit, `commitSource=post_append_wall_clock`, replay evidence) |
| Resume recovery still passes after changes | Existing Fix 3 tests updated for frozen protocols and commit evidence; `test_recovered_and_unrecoverable_slots_flow_through_grader` still gives `explicitPairs=4`, `releaseEligiblePairs=4`; missing-commit recovery explicitly non-qualifying (`test_resume_missing_and_conflicting_staging_states`) |
| v2 protocol / alternate root / first eligible | `test_v1_store_manifest_bytes_unchanged_and_v2_policy_and_first_eligible`: v1 hash unchanged; v2 rolling `fitCutoffPolicy` manifest, `firstEligibleSlotUtc`, tolerance; v2 live capture on non-default root at origin == firstEligible accepted with release timing qualified; origin before firstEligible refused |
| Canonical freeze / draft restrictions | `test_frozen_protocol_requires_canonical_freeze_boundary`: non-canonical/missing freeze rejected; live draft rejected; fixture+draft allowed; fixture clock on live store area refused (default and `capture-v2` paths) |

## Verification (final bytes)

Run from the project root with `model/.venv/bin/python`:

```sh
PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 \
  model/.venv/bin/python -m unittest \
  model.test_pretip_capture model.test_pretip_grade \
  model.test_prospective_capture model.test_prospective_contract \
  model.test_prospective_eval
PYTHONDONTWRITEBYTECODE=1 model/.venv/bin/python \
  -m model.fixture_integrity verify
```

Observed on the final frozen bytes:

- `model.test_pretip_capture`: **25 tests OK (1 skipped)**.
- `model.test_pretip_grade`: **33 tests OK**.
- `model.test_prospective_capture`: **22 tests OK**; `model.test_prospective_contract
  model.test_prospective_eval`: **36 tests OK**.
- Combined: **116 tests OK (3 skipped)** (baseline combined: 106 tests OK,
  3 skipped; +10 Fix 1 tests). The 3 skips are the DB-dependent integration
  tests because `data/` is absent.
- `model.fixture_integrity verify`: exit 0, `ok=true`, 0 problems. Counts in
  the final run reflect concurrent worktree additions by other agents
  (117 checksum entries / 22 manifests / 9 sidecars verified); baseline at
  task start was 106 / 21 / 5, also `ok=true`.
- Reproduction re-run on final code (see table above); all temp directories
  removed; no `data/` directory created.

## Changed-file SHA-256

Code/tests frozen for Fix 4 v2 `sourceHashes`:

| File | SHA-256 |
| --- | --- |
| `model/pretip_capture.py` | `38c07e87e913ab84441836598395905f64a8c3d5b1f4a669f9a222580f853166` |
| `model/pretip_serving.py` | `db43c179b319df11ad0716ab34f66e435207e7c71b58aef177ef774ca7e10f23` |
| `tests/test_pretip_capture.py` | `80a45dea8ea61f19a6dbd1e5a9f1f7545ba455726d5266833c42428f649b6623` |

Fix 1 evidence/report files:

| File | SHA-256 |
| --- | --- |
| `implementation/prospective-2027/part-1-fix-1/reproduce_fix1.py` | `02b3ec8cde893cd924ec5e22587e8ea716cfc6a50e8be2ecd65e10679cde24af` |
| `implementation/prospective-2027/part-1-fix-1/reproduction-baseline.json` | `24d222cb7c01f9cba6c37865e115996d8aabd648da90ecf5bb4b8a994d74ca63` |
| `implementation/prospective-2027/part-1-fix-1/reproduction-fixed.json` | `95e8b6b55f1389a3df44fca5e94202679f2245c4a3b8020aa9e680d11da43ab4` |
| `implementation/prospective-2027/part-1-fix-1/reproduction-comparison.json` | `2b91a420951bb56652281ce137c90ae2032337fe36ecf81d14e10023ad898ead` |
| `implementation/prospective-2027/part-1-fix-1/timing-contract.md` | `2edc93c5fb62235c18752d26bed40488dbbf7bdfd0624f59484dbcaee32173f4` |
| `implementation/prospective-2027/part-1-fix-1/handoff.md` | `760939798347418cfda316b22ab764f849f1fbdbb0700fc19ef349fea655f6b9` |

`model/pretip_grade.py` was not edited by Fix 1 (worktree shows concurrent
Fix 4 edits; hash not owned here). The `model/test_pretip_capture.py` and
`model/test_pretip_grade.py` paths are symlinks to `tests/`.

## Data-availability limitations

- No `data/` directory exists in this checkout: no main DB, no live capture
  store, no fresh snapshot. Reproduction and all new tests use the existing
  synthetic helpers in `tests/test_pretip_capture.py` and
  `tests/test_pretip_grade.py`; `reproduce_fix1.py` mocks `_prepare_slot` to
  the synthetic slot and only hashes a placeholder DB file, never opening a
  real database.
- DB-dependent integration tests remain skipped as at baseline; the
  resume/grader-flow tests exercise live-like timing through the live clock
  path with deterministic clock sequences.
- First-pair live records, frozen protocol files and previous grades were not
  modified. Real first-pair capture under the v2 protocol remains Fix 4's
  live-capture step after the freeze.
- The worktree also contains concurrent changes from other agents (Fix 4
  protocol/grader, Fix 5, Part II); `model.fixture_integrity verify` verified
  all checksums in that mixed state.

## Issues handed to Fix 4 / lead

- **No grader defects found** in this work; no `pretip_grade.py` change was
  requested.
- **Commit evidence for Fix 4 successor tests:** capture output uses
  slot-level commit evidence (`capture-manifest.slot.actualCommitUtc`,
  `publishedAtUtc`, `publication.actualCommitUtc`/`committedAtUtc`,
  `timing.actualCommitUtc`); forecast records intentionally carry issue-only
  evidence because they are immutable and appended before commit measurement.
  The existing grader's `_record_commit_evidence` slot fallback accepts this.
- **v2 protocol inputs relied on:** `firstEligibleSlotUtc` (top-level, fallback
  `eligibility.*`), canonical `frozenAtUtc`, `h24.publicationToleranceMinutes`,
  `fitCutoffPolicy`. v2 live capture root
  `data/eval/prospective-2027/capture-v2` gets full live rules; fixture clock
  is refused there. `build_store_manifest` v2 output is protocol-aware
  (`cutoffPolicy.fitCutoffPolicy`, accurate prose, `firstEligibleSlotUtc`,
  fitHashes policy, tolerance, `eligibility.firstEligibleSlotUtc`).
- **Clock labels:** live slots emit `clockMode="live"` on slot, records
  (`provenance.timing` and `consumedEvidence.publication`) and staging;
  fixture emits `"fixture"`; audited override keeps `clockMode="live"` with
  `auditedTimingOverride=true`/`diagnostic=true`.
- **Combined vs issue-side flags:** slot `publication.withinWindow`,
  `beforeTipoff`, `lateIssuance` remain issue-side to match
  `_slot_release_checks` recomputation exactly and avoid spurious evidence-
  conflict reasons; the combined both-issue-and-commit verdict is
  `publication.{commitWithinWindow,bothWithinWindow,bothBeforeTipoff,
  qualifiesForRelease}` and `timing.qualifiesForRelease`. Fix 4's
  defense-in-depth grader reads the commit timestamp, so commit crossing still
  yields zero release-eligible pairs.
- **Replay/recovery note:** a recovered slot with no surviving commit evidence
  (staging deleted and never manifested) keeps the original issue but records
  no commit and is not release-eligible; this is intentional to avoid
  fabricating commit = issue.
- **Coordination messages:** status/design sent to lead and `fix4-protocol`;
  final frozen hashes sent to both at 16:15Z.

## Clean-up / commit readiness

All temporary test/reproduction directories were created under `tempfile` and
removed in teardown; no run-owned scratch tree is retained. Fix 1 changed
files for commit: `model/pretip_capture.py`, `model/pretip_serving.py`,
`tests/test_pretip_capture.py`, plus new files:
`implementation/prospective-2027/part-1-fix-1/{reproduce_fix1.py,
reproduction-baseline.json,reproduction-fixed.json,
reproduction-comparison.json,timing-contract.md,handoff.md}` and this report.
No git commit was made (lead integrates).
