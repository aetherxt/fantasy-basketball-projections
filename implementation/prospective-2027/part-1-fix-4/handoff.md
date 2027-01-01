# Part I Fix 4 handoff — successor H24 protocol v2, missed-slot accountancy, fit/fallback/leakage enforcement

Task: `plan/tasks.md` Part I Fix 4 "Verify the successor H24 protocol before
live capture" (shared task `task-4`). Owner: `fix4-protocol`. Baseline commit:
`c6a4104` (clean tree; work uncommitted by instruction). Fix 1's capture clock,
freeze-boundary and commit-evidence changes are a separate workstream owned by
`fix1-clock`; no file owned by Fix 1, Fix 5 or Part II was edited here.

**Status.** The data-free deliverables are complete and the successor protocol
is **frozen**: v2 `protocol.json` (`5fd85b11…`, `rulesSha256 e569279a…`,
`frozenAtUtc=2027-01-01T16:19:58Z`, `firstEligibleSlotUtc=2027-01-01T18:00:00Z`),
with a new store declaration (`prospective-2027-h24-v2` at
`data/eval/prospective-2027/capture-v2`). The v1 artifact is archived
byte-identically (`41e92e5d…`). Code, grader enforcement, the deterministic
synthetic successor fixture, `tests/test_prospective_protocol_successor.py`
(22 tests, 138 tests total OK) and the data-free frozen rehearsal are green;
`model.fixture_integrity verify` is `ok=true` with 0 problems.

The **live** steps are **blocked on data availability**, not on code: this
checkout has **no `data/` directory** — no main DB, no fresh origin-known
snapshot, no v1 capture store (`data/eval/prospective-2027/capture/`), no
original first-pair grade or final-label package, no verified finals and no v2
capture store. Therefore the fresh-snapshot capture, the live preflight of the
next eligible slot (`2027-01-01T18:00:00Z`), the v2 live grade and the regrade
of the original pair under its original v1 protocol **were not run and no live
evidence is claimed**. Exact ready-to-run commands are in
[runbook-v2-commands.md](runbook-v2-commands.md) and below.

Report: [`implementation/part-1-fix-4-successor-protocol-20270101-161958Z.md`](../../part-1-fix-4-successor-protocol-20270101-161958Z.md).

## Deliverables

| Deliverable | Path |
| --- | --- |
| Successor project protocol (frozen v2) + sidecar + manifest | `implementation/prospective-2027/protocol/protocol.json`, `protocol.sha256`, `manifest.json`, `manifest.sha256` |
| Retained v2 draft (dry-run/freeze input) | `implementation/prospective-2027/protocol/protocol.v2-draft.json` (+ `.sha256`) |
| Archived v1 frozen artifact + manifest (byte-identical) | `protocol.v1-frozen-20261230T220657Z.json`, `manifest.v1-frozen-20261230T220657Z.json` (each with `.sha256` sidecar) |
| Protocol builder/validator/freeze lifecycle (v1+v2) | `model/prospective_protocol.py` |
| Grader: fit rule, leakage, missed-slot accountancy, baseline fallbacks, diagnostic-clock denials, v2 freeze hashes | `model/pretip_grade.py` |
| Successor tests | `tests/test_prospective_protocol_successor.py` (+ symlink `model/test_prospective_protocol_successor.py`) |
| Deterministic synthetic successor fixture/store | `model/fixtures/prospective-2027/successor/` (`build_fixture.py`, `README.md`, `store/`, `universe.jsonl`, `capture-manifest.json`, `final-labels/`, `cohorts.json`, `expected.json`, `SHA256SUMS`) |
| Retained v2 dry-run evidence | `implementation/prospective-2027/part-1-fix-4/dry-run-v2/` |
| Frozen-v2 data-free rehearsal + verifier | `frozen-rehearsal-summary.json`, `verify_successor_frozen.py` |
| Test output / fixture-integrity report | `tests-output.txt`, `fixture-integrity-verify.json` |
| Runbook commands for data-restored live steps | [runbook-v2-commands.md](runbook-v2-commands.md) |
| v1 record pointer | `implementation/prospective-2027/part-1-task-4/successor-v2-addendum.md` |
| Changed-file hashes | [source-and-artifact-hashes.txt](source-and-artifact-hashes.txt) |

## Frozen protocol v2 (authoritative artifact)

| Field | Value |
| --- | --- |
| File / SHA-256 | `implementation/prospective-2027/protocol/protocol.json` — **`5fd85b119a4096ef984f0afe238e732d67c4558029949e0caf20ae079e52bb93`** |
| `protocol` header | `id="prospective-workload-2027"`, `version=2`, `part="I.4"`, `name="… (H24 primary, successor v2)"`, `status="frozen"`, `frozenAtUtc="2027-01-01T16:19:58Z"` |
| `rulesSha256` | **`e569279a0febf82582bc65cfe59958c8419d1bc565e7b098897305fbaacdfa4b`** |
| `firstEligibleSlotUtc` | **`2027-01-01T18:00:00Z`** (H24 origin of game `0022600492`, target `2027-01-02`, per review §7.2) |
| `fitCutoffPolicy` | rolling: `floorUtc=2026-12-09T12:00:00Z`; `perArmFloorUtc={released_baseline: 2026-12-15T00:00:00Z, recent_workload: 2026-12-09T12:00:00Z}`; strict-before-origin, not-after-issue, not-after-commit |
| `store` | `storeVersion="prospective-2027-h24-v2"`, `captureRoot="data/eval/prospective-2027/capture-v2"` (`store/`, `universe.jsonl`, `capture-manifest.json`), fresh origin-known snapshot required |
| `freeze` | `firstEligiblePublicationUtc=null`; `captureStoreAtFreeze={present:false, h24RecordCount:0, earliestH24IssueUtc:null, storeDir:"data/eval/prospective-2027/capture-v2/store"}`; frozen strictly before the first eligible slot |
| Manifest | `manifest.json` SHA-256 `fedfc8faa44dcdb943ffb6cd108d214f69592b01ea1b5c3b6640b154534878e9`; `manifest.sha256` matches |
| `artifacts.sourceHashes` (7) | `model/pretip_grade.py` `7ce814fc…`, `model/prospective_protocol.py` `0ff54ad4…`, `model/pretip_capture.py` `38c07e87…`, `model/pretip_serving.py` `db43c179…`, `tests/test_pretip_grade.py` `8de84cc7…`, `tests/test_pretip_capture.py` `80a45dea…`, `tests/test_prospective_protocol_successor.py` `e9945cb4…` — **0 mismatches at freeze** |
| `artifacts.fixtureHashes` (11) | every file in `model/fixtures/prospective-2027/successor/` (store manifest/records/append log, universe, capture manifest, final labels/manifest, cohorts, expected, README, builder, SHA256SUMS) |
| `artifacts.contractHashes` (6) | `prospective_contract`, `prospective_eval`, `episode_grade`, `scoring_line`, `result_evidence`, `grading_evidence` |

The v2 draft used for the dry-run/freeze is retained at
`implementation/prospective-2027/protocol/protocol.v2-draft.json` (SHA-256
`cc3d366eb994882844bcfe837b3c9e193fa0b708e38519f1b5641ce371b281d6`,
`rulesSha256 e569279a…`, `protocolStatus=draft`). It differs from the frozen
artifact only in the freeze envelope (`status`, `frozenAtUtc`, `artifacts`,
`freeze`); `rulesSha256` is identical. `build_protocol()` still returns v1
(v1 rules `11f4fd7f…`, bytes unchanged); `build_protocol(version=2)` builds the
successor, so existing v1 fixture/tests were not disturbed.

### v1 archive (preserved byte-identically)

- `protocol.v1-frozen-20261230T220657Z.json` = exact old `protocol.json`
  (SHA-256 **`41e92e5db1c17bbb05c3927880f9fcfb03ddf5005304593e969b6802645110cf`**,
  `version=1`, `frozenAtUtc=2026-12-30T22:06:57Z`, `rulesSha256 11f4fd7f…`,
  `firstEligibleSlotUtc=2026-12-30T20:00:00Z`); validates cleanly.
- `protocol.v1-frozen-20261230T220657Z.json.sha256` records the **old
  `protocol.sha256` digest** (`41e92e5d…`) with its target renamed to the
  archived file, so the old digest stays valid for the archived v1 bytes.
- `manifest.v1-frozen-20261230T220657Z.json` = exact old `manifest.json`
  (SHA-256 `57c2f70c…`, matching the old `manifest.sha256`), plus sidecar.
- `protocol.draft.json` (old v1 draft, `4628d7ef…`) and
  `protocol.v1-superseded-20261230T215652Z.json` are untouched.
- `protocol.json` / `protocol.sha256` / `manifest.json` / `manifest.sha256`
  now describe v2; `model.fixture_integrity verify` checks every sidecar and
  all resolve to the intended files.

## Design decisions

### D1 — Successor start, capture-conditional coverage and missed slots

- **First eligible slot `2027-01-01T18:00:00Z`** (review §7.2, pinned
  `sched-2026-310cc487147829e0`: game `0022600492`, origin-known tipoff
  `2027-01-02T18:00:00Z`, target `2027-01-02`). It is the first H24 origin
  after the freeze that can be captured cleanly; the freeze
  (`16:19:58Z`) is strictly before it. All earlier H24 slots were either
  captured under v1, held for the v1 freeze, or missed before the successor
  freeze and cannot be retro-published. `firstEligibleSlotUtc` is the declared
  study-start cutoff: cases with `scheduledOriginUtc < 2027-01-01T18:00:00Z`
  are `excluded_outside_study_start` (existing `_case_fec_prefilter` path).
  If the restored schedule has no game at exactly `18:00:00Z`, the next H24
  slot with origin >= that cutoff is still eligible without re-freezing; the
  dry-run/preflight commands document how to confirm the actual slot.
- **Capture-conditional basis.** Coverage rates, matched pairs and gates use
  only captured universe cases (unchanged from v1 semantics), and the scorecard
  states this explicitly for v2 (`study.coverageBasis`, `coverage.accountancy`).
- **Predecessor gap (declared at freeze; not v2 denominators).**
  `coverageAccountancy.predecessorGap` lists all ten v1-era H24 slots before
  the v2 start:

  | H24 origin (UTC) | Games | Target | Cases | Status |
  | --- | --- | --- | --- | --- |
  | 2026-12-30T20:00:00Z | 478/479/480 | 2026-12-31 | 134 | uncaptured (held for freeze) |
  | 2026-12-30T21:00:00Z | 481 | 2026-12-31 | 45 | uncaptured (held for freeze) |
  | 2026-12-30T23:00:00Z | 482 | 2026-12-31 | 48 | **captured v1 first pair** (retained immutably in v1 store) |
  | 2026-12-31T01:00:00Z | 483/484 | 2026-12-31 | 84 | missed (window closed) |
  | 2026-12-31T02:00:00Z | 485 | 2026-12-31 | 43 | missed (window closed) |
  | 2026-12-31T22:00:00Z | 486 | 2027-01-01 | 44 | uncaptured (v1 continuation) |
  | 2027-01-01T00:30:00Z | 487/488 | 2027-01-01 | null | uncaptured (v1 continuation) |
  | 2027-01-01T01:00:00Z | 489 | 2027-01-01 | null | uncaptured (v1 continuation) |
  | 2027-01-01T01:30:00Z | 490 | 2027-01-01 | null | uncaptured (v1 continuation) |
  | 2027-01-01T02:30:00Z | 491 | 2027-01-01 | null | uncaptured (v1 continuation) |

  Summary: 10 slots listed, 1 captured (v1), 9 uncaptured; 354 eligible cases
  and 306 uncaptured through `2026-12-31T02:00:00Z` (review §7.2); the known
  44 cases at `2026-12-31T22:00:00Z` are added (350 known uncaptured cases
  across the nine slots; the four 2027-01-01 early-slot counts were not pinned
  in the review and are recorded as `null`, never guessed).
  `H24@2026-12-30T18:00:00Z` (game 477) was outside v1 study start and is
  recorded as `preStudyStartSlot` only.
- **In-window missed slots.** `coverageAccountancy.declaredMissedSlots` is
  empty at freeze (all v2-window slots were future at `16:19:58Z`). The grader
  derives in-window missed slots at grade time from:
  1. `final-label` evidence: regular-season 2027 labels with a known tipoff
     and non-revised schedule identity; origin = `verifiedTipoffUtc - 24 h`
     (tipoff may be final-verified or origin-known scheduled); slots before
     `firstEligibleSlotUtc`, captured games/slots (within the H24 tolerance),
     and targets after `stopDate` are excluded. Label-derived slots/cases are
     a **lower bound** because the label package covers captured cases and
     case-player follow-ups only.
  2. optional capture-manifest `expectedSlots` / `scheduleSlots` /
     `expectedH24Slots` entries (future producer evidence; current capture
     does not emit them) — any entry without capture/universe evidence is
     missed.
  3. capture-manifest slots with **no universe rows/records** — reported under
     `missedSlots.capturedSlotsWithoutUniverseEvidence` and merged into the
     missed list; never silently counted as captured coverage.
  4. protocol `declaredMissedSlots` (entries must be >= first eligible slot;
     predecessor-gap slots belong under `predecessorGap`; a declared slot that
     does have capture evidence is reported as `declaredButCaptured`, not
     missed).
- **Scorecard shape.** `coverage.accountancy` = `{basis, studyWindow,
  missedSlotDefinition, capturedSlots[], capturedSlotsWithoutUniverseEvidence[],
  outOfStudyWindowEvidenceSlots[], missedSlots{declared[], declaredButCaptured[],
  derivedFromLabels[], derivedFromCaptureManifestExpectedSlots[],
  capturedSlotsWithoutUniverseEvidence[], all[], counts{}, reasons{}, note},
  predecessorGap{scope, inV2StudyWindow:false, slots[], counts{}, note},
  reconciliation{..., coverageDenominators{fullEligibleCases,
  primaryEligibleCases, capturedSlots, capturedUniverseCases},
  expectedEligibleCasesKnownLowerBound, missedSlotsEnterCoverageDenominators:
  false, missedSlotsEnterMatchedPairs:false, missedSlotsEnterGates:false,
  retroactivePublicationAllowed:false, ...}}`.
  Counts expose `capturedSlots`, `capturedEligibleCases`,
  `capturedSlotsWithoutUniverseEvidence`, `declaredMissedSlots`,
  `declaredMissedCases`, `labelDerivedMissedSlots`,
  `labelDerivedMissedCasesLowerBound`, `captureManifestExpectedMissedSlots`,
  `totalMissedSlots`, `missedCasesKnownLowerBound`, and per-reason counts.
  A reporting-only `gates.checks.coverageAccountancy` (`reportingOnly=true`,
  never in `failedChecks`/`pendingChecks`, never affects
  `releaseConclusion`) records `pass` when the accountancy is computed.
  Manifest `counts.coverageAccountancy` mirrors the counts and
  `coverageBasis`; tables include a "Coverage accountancy — missed slots"
  section; CLI output includes `coverageAccountancy`.
- **Limitation (documented, not a silent gap).** For the current capture
  producer, future in-window missed slots that involve no captured case player
  will not appear in follow-up labels; they are captured in the lower bound
  only. Full enumeration requires either capture/preflight to record
  `expectedSlots` in the capture manifest (a producer enhancement owned by
  Fix 1/future work) or an explicit declared gap in a new protocol version.
  The grader supports both; this freeze declares the known gaps and reports
  the label-derived lower bound for the rest. Do not hand-edit the frozen
  protocol or capture manifest.

### D2 — Fit-cutoff policy (resolves review D2)

`protocol.fitCutoffPolicy` is a structured **rolling** rule:

```json
{"mode": "rolling",
 "floorUtc": "2026-12-09T12:00:00Z",
 "perArmFloorUtc": {"released_baseline": "2026-12-15T00:00:00Z",
                    "recent_workload": "2026-12-09T12:00:00Z"},
 "requireStrictlyBeforeOrigin": true,
 "requireNotAfterIssue": true,
 "requireNotAfterCommit": true, "rule": "…", "justification": "…"}
```

- Why rolling rather than fixed: continuing capture needs each origin's fit to
  use the latest origin-known data before that origin; baseline prefix-fitted
  components legitimately advance with the known-date bound (record
  `fitCutoffUtc = 2026-12-31T00:00:00Z` for a 2027-01-01 origin,
  `2027-01-01T00:00:00Z` for a 2027-01-02 origin). A fixed cutoff would deny
  legitimate later fits; a global floor of `2026-12-30T00:00:00Z` would deny
  the candidate's pinned artifact cutoff `2026-12-09T12:00:00Z`. The rolling
  rule forbids look-ahead per record and keeps a declared floor.
- Grader enforcement (`_fit_cutoff_policy`, `_fit_cutoff_release_reasons`,
  `_apply_release_eligibility`):
  - every mode: `fitCutoffUtc` strictly before the record's own
    `scheduledOriginUtc` (`fit_cutoff_not_before_record_origin`), not after
    `actualIssueUtc` (`fit_cutoff_after_actual_issue`), and not after the
    resolved publication commit time (`fit_cutoff_after_publication_commit`;
    commit from record evidence or capture-manifest slot per Fix 1);
  - rolling: with `perArmFloorUtc`, the arm's floor applies, else the global
    `floorUtc`; below floor → `fit_cutoff_before_declared_floor`; a rolling
    policy with no floor at all is invalid (`fit_cutoff_policy_invalid` global
    + `fit_cutoff_floor_missing`);
  - fixed: `cutoff > cutoffUtc` → `fit_cutoff_after_declared_fixed_cutoff`
    (fixed mode still supported by the grader and by existing v1-protocol
    tests that declare it; v2 validation pins rolling);
  - v1 (`protocol.version=1` with no structured policy) keeps the
    `strict_before_first_origin` rule with `firstOriginUtc=2026-12-30T20:00:00Z`
    unchanged, so the v1 first pair regrade semantics are untouched.
- Verified with `tests/test_prospective_protocol_successor.py` (per-arm floor
  denial, commit-window denial, rolling-without-floor, global floor fallback,
  fixed mode, commit-after check) and the retained successor fixture
  (`960007` cutoff=origin, `960009` commit crosses the window, `960013` below
  baseline floor). Existing `tests/test_pretip_grade.py` fit tests still pass.

### D3 — Baseline component fallbacks (resolves review D3)

`protocol.baselineComponentFallbacks` declares:

- **Policy**: fallback rows are declared forecasts (`status=fallback` with
  `fallback.reason/source`), remain covered and release-eligible under serving
  non-diagnostic provenance and passing timing/fit rules; they are reported in
  coverage fallback counts and in `scorecard.baselineComponentFallbacks`, never
  silently treated as issued or dropped. Abstentions/errors are not forecasts,
  not covered, never zero-filled, and reported separately.
- **Components**: `closing`, `role`, `matchup`, `injury` with evidence field
  paths (`provenance.fitComponents.<name>`, flat `*Status` and
  `provenance.configuration.applied`), applied values and known unavailable
  reasons.
- **Historical evidence (explicitly not v2 live counts)**:
  - `knownFirstPairEvidence` (v1 first pair, 48 cases, grade
    `grade-d0dd6f6d3bf03bd3`): baseline fallback 47
    (`DISCIPLINE_PARTIALLY_VERIFIED: 47`), abstained 1
    (`abstained_no_personal_history`, player `1627732`); component applied
    closing 42 / role 47 / matchup 48, unavailable 6 / 1 / 0 (closing
    unavailable players `1627732`, `1629610`, `1641815`, `1642284`,
    `1642951`, `203967`; role unavailable `1627732`); candidate 48 issued.
  - `scratchEvidence` (review §7.3 scratch 22:00Z capture, 44 cases, not
    protocol-eligible evidence): baseline fallback 43
    (`DISCIPLINE_PARTIALLY_VERIFIED: 42`, `GAME_TOTALS_FALLBACK: 1` for
    `1641736`), abstained 1 (`1643519`); closing applied 35 / unavailable 9.
  - `successorLiveCounts.status="pending_data_restore"` — v2 live counts are
    data-blocked and not claimed.
- **Grader reporting** (`scorecard.baselineComponentFallbacks`): extracts
  per-record `provenance.fitComponents` / flat statuses and `fallback` reasons
  from the graded store's selected baseline records on the full eligible
  cohort; reports `fallbackCount`, `fallbackReasons`, `abstainedCount`,
  `abstentionReasons`, `recordsWithComponentEvidence`, per-component
  `applied`/`unavailable`/`notApplicable`/`statuses`; a store with no component
  evidence reports `evidenceRecords=0`/`componentEvidenceAvailable=false` and
  does **not** borrow the historical counts (tested). Manifest
  `counts.baselineComponentFallbacks` mirrors the actual store counts; tables
  and CLI output include the section. On the successor fixture the grader
  reports 4 fallbacks (3 `DISCIPLINE_PARTIALLY_VERIFIED`, 1
  `GAME_TOTALS_FALLBACK`), 1 abstention, closing 9/3, role 10/2, matchup 12/0,
  injury not-applicable 12. Live v2 counts remain pending data restore.

### D4 — Leakage and diagnostic-timing hard gates (resolves review D6)

- `check_no_label_leakage` now walks the **entire** forecast record
  recursively: forbidden final/label keys (`finalEvidenceIds`, `outcomeState`,
  `actualFpts`, `actualMinutes`, `finalRevision`, `labelRevisionId`,
  `boxScore`) at any depth, and every string value for label revision ids and
  final evidence ids (long tokens also matched embedded; `ev:schedule:*`
  origin-known evidence remains allowed). A leak anywhere in the store — even
  in an abstained or non-selected record — becomes a global release reason
  (`label_leakage_findings:N`), fails `gates.checks.leakageClean`, sets
  `packageEligible=false`, and zeroes release-eligible pairs while diagnostic
  grading/denominators are preserved. Tested for nested forbidden fields,
  embedded revision tokens, a leaked abstained record and top-level
  `finalEvidenceIds`.
- Defense in depth for Fix 1's diagnostic clock contract: slot and record
  evidence with `clockMode` containing `fixture/forged/override/audited/test/
  mock/fake/simulat/diagnostic/manual/synthetic`, or `diagnosticCapture=true`,
  `auditedTimingOverride=true`, slot `diagnostic=true`, or a record with
  `diagnostic=true`, is denied (`capture_manifest_slot_*` /
  `publication_*` / `record_diagnostic`). Live `clockMode="live"` (or absent)
  is allowed; Fix 1 emits `live` for live capture and `fixture` +
  `diagnostic=true`/`kind=retrospective_diagnostic` for fixture/audited
  captures. Tested at slot and record level.
- The existing `releaseProvenanceConsistent` gate and `_release_eligibility`
  global/slot reasons remain; both diagnostic grading and release eligibility
  are computed independently.

### Store version and Fix 1 integration

- **Fix 1 timing contract consumed by Fix 4** (from
  `model/pretip_capture.py`/`pretip_serving.py`; see
  `implementation/prospective-2027/part-1-fix-1/`): live publication uses the
  real wall clock; freeze/window/tipoff checks read the protocol's
  `firstEligibleSlotUtc` and `h24.publicationToleranceMinutes` (v2 accepted;
  origin == first eligible slot allowed); all capture paths are live by
  default, and only an explicit fixture clock (refused on the live
  prospective area) is diagnostic. Forecast records carry origin-known issue
  evidence only (`actualIssueUtc` plus
  `provenance.consumedEvidence.publication.{actualIssueUtc,wallClockUtc,
  clockMode,diagnosticCapture,auditedTimingOverride,…}` and
  `provenance.timing.{actualIssueUtc,clockMode,issueSource,commitEvidence}`);
  the distinct commit time is measured after the atomic append and written on
  the capture-manifest slot (`actualCommitUtc`, `publishedAtUtc`,
  `publication.actualCommitUtc/committedAtUtc`, `timing.actualCommitUtc`).
  Slot publication flags (`withinWindow`, `beforeTipoff`, `lateIssuance`,
  `wallClockUtc`) are **issue-side**, matching `_slot_release_checks`
  recomputation; commit crossing is denied separately through
  `publication_commit_outside_origin_window`/`publication_commit_at_or_after_*`
  in `_release_timing_reasons`. Fixture/audited captures set
  `diagnostic=true`, `provenance.kind="retrospective_diagnostic"`, slot
  `diagnostic=true`/`clockMode`/`auditedTimingOverride` and
  `qualifiesForRelease=false`; the grader additionally denies such evidence at
  slot and record level (D4). The successor fixture models this contract: all
  records are issue-only and the valid commit times live on the slot; only the
  synthetic denial case `960009` carries a record-level commit override.
- v2 declares `storeVersion=prospective-2027-h24-v2` and capture root
  `data/eval/prospective-2027/capture-v2`; it never reads/appends the v1 store
  (`data/eval/prospective-2027/capture/`, snapshot `a5ec3230…`,
  `2026-12-30T14:16Z`) which stays immutable for the v1 first pair. The
  protocol/capture manifests pin protocol id/version=2/sha; capture refuses to
  mix snapshots and `--fixture-clock` is refused on the live prospective area
  (Fix 1).
- Grader default store paths now point at the v2 capture root and
  `DEFAULT_PROTOCOL` is `protocol.json` (v2 after freeze). The v1 first pair
  is graded/regraded only with explicit v1 store paths plus the archived v1
  protocol (`--protocol …/protocol.v1-frozen-20261230T220657Z.json`), so its
  embedded sha `41e92e5d…` still matches.
- Fix 1's `build_store_manifest` is protocol-aware for v2: store manifest
  `cutoffPolicy.fitCutoffPolicy`, `firstEligibleSlotUtc` and fit/origin policy
  prose reflect the v2 rolling rule (v1 bytes unchanged). The grader enforces
  `protocol.fitCutoffPolicy`; it does not need to parse the store-manifest
  prose. Fix 1's capture manifest slots carry `actualCommitUtc`,
  `publishedAtUtc`, `publication.actualCommitUtc/committedAtUtc` and
  `timing.actualCommitUtc`; records carry origin-known issue evidence only.
  The grader's `_record_commit_evidence`/`_slot_release_checks` read the slot
  fallback (and accept record-level commit keys for hand-built packages); the
  successor fixture mirrors the Fix 1 shape (only the intentional `960009`
  denial case carries a record-level commit override).

## Dry-run pins (frozen in `freeze.dryRun`)

Command run from the project root
(`PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1`):

```sh
model/.venv/bin/python -m model.pretip_grade grade \
  --fixture model/fixtures/prospective-2027/successor \
  --protocol implementation/prospective-2027/protocol/protocol.v2-draft.json \
  --out-root implementation/prospective-2027/part-1-fix-4/dry-run-v2
```

| Pin | Value |
| --- | --- |
| `rulesSha256` | `e569279a0febf82582bc65cfe59958c8419d1bc565e7b098897305fbaacdfa4b` |
| draft protocol SHA-256 | `cc3d366eb994882844bcfe837b3c9e193fa0b708e38519f1b5641ce371b281d6` |
| `gradeKey` | `grade-2a5dea335f3ffd8d` |
| `scorecardSha256` (`contentSha256`) | `558ba983130308efde945cd4a7e22c7f9a3915e021fe05a6fec9e804407f9f5b` |
| `fixtureStoreSha256` | `2961498430acfde49f48b70df0e03cb33feb0d4787577b6ca0cee3b1209d5aff` (`store/forecast-records.jsonl`) |
| fixture store manifest | `50cf2e02877171a40461e84818608a4496754bd031f6b24b334e20f94c555220` |
| fixture universe | `5024301320bec8ca21200f58e3024350c306b28f2fe70bacc7123743409e4336` |
| fixture capture manifest | `0302d0b3a428540022d09b3f1102b41d76578a45927030c5ce92059a14094bc5` |
| fixture labels | `9b6fbda9bc92f01fe43c33481d59ed6f1d3921c95cc543aae9b9fc14ae4d78ab` (`labelRevisionKey lbl-d610199f8dbd31a4`) |
| `runAtUtc` | `2027-01-01T16:12:58Z` |
| `testResult` | `model.test_pretip_capture: Ran 25 tests in 0.671s - OK (skipped=1); model.test_pretip_grade: Ran 33 tests in 0.949s - OK; model.test_prospective_contract+model.test_prospective_eval: Ran 36 tests in 0.268s - OK (skipped=2); model.test_prospective_capture: Ran 22 tests in 0.011s - OK; model.test_prospective_protocol_successor: Ran 22 tests in 2.284s - OK` |
| `command` | `model.pretip_grade grade --fixture model/fixtures/prospective-2027/successor --protocol implementation/prospective-2027/protocol/protocol.v2-draft.json --out-root implementation/prospective-2027/part-1-fix-4/dry-run-v2` |

Retained dry-run files: `dry-run-v2/grades/grade-2a5dea335f3ffd8d/{grade-manifest.json
(d129aef4…), scorecard.json (d0f72ec8…), scorecard-tables.md (e87c099d…)}` and
`dry-run-v2/grades/latest.json` (3138c979…). Re-running the command replays the
same `gradeKey`/`contentSha256` (`replayed=true`).

Dry-run result (draft protocol; never release evidence): full eligible =
primary eligible = **12** outcomes (9 verified played, 1 verified DNP,
2 pending; 1 ISO week `2026-W53`); 0 cohort exclusions; coverage full=primary:
baseline issued 7 / fallback 4 / abstained 1, candidate issued 12; fallback
reasons baseline `DISCIPLINE_PARTIALLY_VERIFIED: 3`, `GAME_TOTALS_FALLBACK: 1`;
matched pairs 8 (diagnostic), release-eligible pairs 0 (draft global reason
`protocol_not_frozen`); `releaseConclusion=pending_no_release_eligible_pairs`;
episode endpoint `no_episodes` (fixture has no episodes file); leakage clean.
The three fit/timing denials are attached even in the draft
(`960007` fit cutoff = origin, `960009` commit crosses the ±30 min window,
`960013` baseline cutoff below floor). Missed-slot accountancy: 2 captured
slots / 12 captured cases; 1 label-derived missed slot
(`H24@2027-01-01T22:00:00Z`, game `0022600494`, 2 label-derived cases lower
bound, source `final_label_evidence`, reason
`no_capture_or_universe_evidence`, not denominator-eligible); predecessor gap
10 slots / 1 captured (v1 23:00Z) / 9 uncaptured / 350 known uncaptured cases
(306/354 through `2026-12-31T02:00:00Z`); expected eligible cases known lower
bound 14; coverage denominators remain 12. Baseline component fallbacks: 4
fallback rows, 1 abstention, 12/12 records with component evidence, closing
9/3, role 10/2, matchup 12/0, injury not-applicable 12; live v2 counts
`pending_data_restore`.

## Frozen-v2 rehearsal (data-free, synthetic; not live evidence)

`verify_successor_frozen.py` reads the frozen v2 protocol + archived v1,
rebuilds the same synthetic successor package in a temp dir under the frozen
v2 protocol (store/capture manifests rewritten to the frozen identity+sha; no
`data/` access), grades it with `run_grade`, and asserts the expected
accounting. Result (`frozen-rehearsal-summary.json`, `a0da386d…`, all
assertions true):

- 12 full/primary eligible; 8 explicit/diagnostic matched pairs; **5
  release-eligible pairs** (960001, 960002, 960006, 960011, 960012);
  `releaseConclusion=pending_headline_minimum` (5 < 500 outcomes, 1 < 8 ISO
  weeks), `releaseEligible=false`, `activationAllowed=false` — synthetic
  fixture only.
- Exact release denials (only these three records):
  `960007:released_baseline:fit_cutoff_not_before_record_origin`;
  `960009:released_baseline:publication_commit_outside_origin_window`;
  `960013:released_baseline:fit_cutoff_before_declared_floor`.
- `releaseProvenanceConsistent=pass`, `leakageClean=pass`,
  `coverageAccountancy=pass`, `usableCoverageOverall=pass`,
  `validComparatorAndProvenance=pass`; release-eligible coverage baseline
  issued 4 / fallback 4 / abstained 0, candidate issued 12.
- Accountancy: captured 2 slots/12 cases; 1 missed slot (2 label-derived cases
  lower bound); denominators 12; predecessor gap unchanged.
- Baseline fallbacks: 4 (`DISCIPLINE_PARTIALLY_VERIFIED: 3`,
  `GAME_TOTALS_FALLBACK: 1`), 1 abstention, components closing 9/3, role 10/2,
  matchup 12/0, injury not-applicable 12; historical first-pair evidence 47/1
  reported separately; live counts `pending_data_restore`.

## Open items, deviations and honest limitations

1. **Data-blocked live steps** (no `data/` in checkout; not fabricated):
   fresh origin-known snapshot, live preflight of the next eligible slot
   (`H24@2027-01-01T18:00:00Z`, expected game `0022600492`), v2 capture/grade,
   and regrade of the original v1 pair under the archived v1 protocol once
   verified finals exist. Exact commands: [runbook-v2-commands.md](runbook-v2-commands.md).
2. **Original v1 pair evidence absent.** The v1 store
   (`data/eval/prospective-2027/capture/`), original first-pair grade
   (`grade-d0dd6f6d3bf03bd3`), label package `lbl-53f1c103da8754a4` and DB
   snapshot are not present in this checkout; first-pair counts used in the
   v2 fallback declaration are the historical v1 evidence from
   `part-1-task-4/first-pair-summary.json` / review D3, labelled as such. The
   pending grade and original forecasts are untouched (nothing was written to
   `data/`).
3. **Archived v1 `protocol.sha256` semantics.** The old sidecar content was
   `41e92e5d…  protocol.json`; because `protocol.json` now holds v2, the old
   digest is preserved in
   `protocol.v1-frozen-20261230T220657Z.json.sha256` with the target renamed to
   the archived v1 file (and analogously for the old manifest sidecar). The
   archived v1 bytes and old digests are unchanged; v1 validation passes.
   `protocol.v2-draft.json` is the retained v2 draft; the v1
   `protocol.draft.json` is untouched as instructed.
4. **Dry-run evidence location.** v1 dry-run evidence lived under
   `data/eval/prospective-2027/grading/dry-run` (absent here). The v2 dry-run
   evidence is retained under
   `implementation/prospective-2027/part-1-fix-4/dry-run-v2/` so the pinned
   command and scorecard are auditable without a `data/` tree.
5. **Missed-slot lower bound.** Label-derived in-window missed slots/cases are
   a lower bound; full schedule enumeration for future missed slots needs
   capture/preflight `expectedSlots` evidence (producer enhancement, not in
   this freeze) or a new protocol version declaring the gap. The grader
   reports the lower bound and the declared predecessor gap explicitly; it
   never silently drops manifest/universe/label/declared slots.
6. **Store-manifest prose.** Fix 1 made `build_store_manifest` protocol-aware
   for v2 (`cutoffPolicy.fitCutoffPolicy`, `firstEligibleSlotUtc`, fit/origin
   policy text); the frozen v2 protocol pins Fix 1's final
   `pretip_capture.py`/`pretip_serving.py` hashes and the grader enforces
   `protocol.fitCutoffPolicy`, so the store-manifest prose is informational
   for v2 (v1 bytes unchanged).
7. **Source-hash pinning includes Fix 1 files.** `artifacts.sourceHashes` pins
   Fix 1's final `model/pretip_capture.py` `38c07e87…`,
   `model/pretip_serving.py` `db43c179…` and `tests/test_pretip_capture.py`
   `80a45dea…` alongside the Fix 4 and grader files; 0 mismatches at freeze.
   Do not edit these files after the freeze without recording a deviation or
   issuing a new protocol version. Docs-only edits are safe.
8. **`tests/test_pretip_grade.py` was not edited** (33 tests unchanged and
   passing). New successor tests live in
   `tests/test_prospective_protocol_successor.py`; the existing v1 fixture
   dry-run, v1 release package tests and v1 archive behavior still pass.
9. **No git commit** (lead commits at milestone). No plan/runbook/shared index
   file was edited; `implementation/prospective-2027/part-1-task-4/*` v1
   records are untouched apart from a new pointer addendum.
10. **Reviewer/live collection remaining.** Reviewer recomputes live
    prospective metrics and owns release; v2 collection must run through
    `2027-04-11` to approach 500 outcomes / 8 ISO weeks. Earlier slots cannot
    be retro-published; missed accounts stay separate from
    capture-conditional coverage.

## Verification commands and observed results (post-freeze)

```sh
export PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
PY=model/.venv/bin/python

# 1. All regression tests: 138 tests OK (3 skipped)
$PY -m unittest model.test_pretip_capture model.test_pretip_grade \
  model.test_prospective_contract model.test_prospective_eval \
  model.test_prospective_capture model.test_prospective_protocol_successor
# -> Ran 138 tests in 4.150s - OK (skipped=3)
#    test_pretip_capture 25 (1 skipped); test_pretip_grade 33;
#    prospective_contract 18; prospective_eval 18 (2 skipped);
#    prospective_capture 22; prospective_protocol_successor 22

# 2. Fixture/sidecar integrity: ok=true, 0 problems
$PY -m model.fixture_integrity verify
# -> ok=true; 23 SHA256SUMS manifests (successor: 11/11 verified), 9 sidecars
#    (protocol.json, protocol.sha256, manifest.json, manifest.sha256,
#     v2 draft, archived v1 protocol + manifest, v1 draft)

# 3. Protocol validation: v2 frozen valid; archived v1 valid
$PY -m model.prospective_protocol validate \
  --protocol implementation/prospective-2027/protocol/protocol.json
# -> status frozen, version 2, sha 5fd85b11…, rules e569279a…, valid true
$PY -m model.prospective_protocol validate \
  --protocol implementation/prospective-2027/protocol/protocol.v1-frozen-20261230T220657Z.json
# -> status frozen, version 1, sha 41e92e5d…, rules 11f4fd7f…, valid true
$PY -m model.prospective_protocol show
# -> identity v2 frozen 2027-01-01T16:19:58Z; dryRun pins; store/accountancy/fallback

# 4. Frozen-v2 data-free rehearsal (all assertions true)
$PY implementation/prospective-2027/part-1-fix-4/verify_successor_frozen.py \
  --out implementation/prospective-2027/part-1-fix-4/frozen-rehearsal-summary.json

# 5. Archive/byte checks
sha256sum implementation/prospective-2027/protocol/protocol.v1-frozen-20261230T220657Z.json
# -> 41e92e5db1c17bbb05c3927880f9fcfb03ddf5005304593e969b6802645110cf
sha256sum implementation/prospective-2027/protocol/manifest.v1-frozen-20261230T220657Z.json
# -> 57c2f70c40430aec552afd91d40785893e80eb47ecce6208ad1239ad924382e6
```

Changed-file SHA-256 at completion: [source-and-artifact-hashes.txt](source-and-artifact-hashes.txt).
