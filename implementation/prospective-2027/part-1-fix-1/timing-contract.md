# Part I Fix 1 timing contract (capture -> capture manifest -> grader)

**Owner:** `fix1-clock` (task-1). **Status:** final for Fix 1; frozen at the
SHA-256 set in [handoff.md](handoff.md).
**Scope:** `model/pretip_capture.py`, `model/pretip_serving.py`
(`records_from_predictions`), `tests/test_pretip_capture.py`.
`model/pretip_grade.py` was **not** edited; this document maps the emitted
evidence onto the existing Fix 2 grader checks.

## 1. Clock modes

| Mode | Selection | Issue clock | Commit clock | Output |
| --- | --- | --- | --- | --- |
| **live** (default) | no flag / `--clock-mode live` | actual wall clock immediately before publication (`capture._wall_clock_now`) | actual wall clock after the atomic store append + post-append read | production evidence; release-eligible only if all timing rules pass |
| **fixture** | `--fixture-clock` or `--clock-mode fixture` (CLI); `clock_mode="fixture"` / `fixture_clock=True` (API) | `--now`/`actual_issue_utc` if supplied; otherwise wall clock | `fixture_commit_utc` if supplied; else issue + 1 s when an explicit fixture issue is supplied; else wall clock | always `diagnostic=true`, `provenance.kind="retrospective_diagnostic"`; **never release-eligible** |
| **audited override** | `--allow-outside-window` / `allow_outside_window=True` | live wall clock (or fixture clock in fixture mode) | as above | always `diagnostic=true` (even if the sampled times happen to be in-window); **never release-eligible** |

Rules enforced by `capture`/`resume`:

1. `--now` / explicit `actual_issue_utc` / `fixture_commit_utc` are rejected
   outside fixture clock mode (`PretipCaptureError`, before any write).
2. Live rules apply to **every** capture path, including alternate and
   successor roots (`--capture-root data/eval/prospective-2027/capture-v2`).
   `_is_live_root` is informational only.
3. Fixture clock mode is refused for any capture root under the live
   prospective area (`data/eval/prospective-2027/`); use a temporary/scratch
   root. `--allow-draft` is permitted only with fixture clock mode.
4. Live publication/resume requires a **frozen** protocol with a canonical
   `protocol.frozenAtUtc` (`YYYY-MM-DDTHH:MM:SSZ`; non-canonical or missing is
   rejected). A draft protocol loads only for `--fixture-clock --allow-draft`
   diagnostic exercises.
5. `origin >= protocol.firstEligibleSlotUtc` (top-level, fallback
   `eligibility.firstEligibleSlotUtc`, then `prospective_protocol.FIRST_ELIGIBLE_SLOT_UTC`
   when absent; enforced when declared or frozen).
6. Tolerance comes from `protocol.h24.publicationToleranceMinutes` (fallback
   `h24.commonOriginToleranceMinutes`, then 30.0 min).
7. A fixture-clock staging attempt cannot be resumed live: `run_resume`
   returns `action="metadata_conflict"`, `ok=false`, and writes nothing; resume
   it with fixture clock mode (stays diagnostic) or remove the staging.
8. `preflight` always uses the real wall clock and is read-only. It reports
   `checks.protocol.{status,frozenAtUtc,firstEligibleSlotUtc,publicationToleranceMinutes,frozenBoundaryOk}`
   and `checks.origin.publication.{nowUtc,withinWindow,beforeTipoff,lateIssuance,toleranceMinutes,...}`;
   it errors when a frozen protocol's `now <= frozenAtUtc` or the origin
   predates `firstEligibleSlotUtc`, and warns for outside-window / post-tip
   timing.

## 2. Exact release timing rules (both issue and commit)

For a record/slot with `scheduledOriginUtc = O`, `originKnownTipoffUtc = T`
(record `verifiedTipoffUtc` / case `scheduledTipoffUtc`; earliest tipoff across
the slot's universe rows), `protocol.frozenAtUtc = F`, tolerance `W`:

| Time | Must satisfy |
| --- | --- |
| pre-write issue `actualIssueUtc = I` | `I > F` (hard), `|I - O| <= W`, `I < T` |
| post-append commit `actualCommitUtc = C` | `C > F`, `|C - O| <= W`, `C < T`, `C >= I` |
| final tipoff `T_final` (grader only, from resolved label) | `I < T_final`, `C < T_final` |

Boundary semantics are **strict** on freeze and tipoff and inclusive on the
window: `t == F` rejected; `t == T` rejected; `|t - O| == W` allowed (grader
uses `> tolerance + 1e-9` to reject). A missing commit never qualifies.

Capture enforcement:

- `I <= F`: hard reject **before any write**, even with
  `--allow-outside-window` or fixture clock; existing store/bytes unchanged.
- `I` outside window / `I >= T` (and not override): reject **before any write**.
- `C` violation (outside window, `C >= T`, `C <= F`, or `C < I`) with no
  override: metadata is completed with the real commit evidence and
  `qualifiesForRelease=false`, then `PretipCaptureError` is raised (the error
  carries `.report`; the CLI error JSON includes `details`). The immutable rows
  were already appended and are not rolled back; the grader denies release.
- Same `C` failure with `--allow-outside-window`: completes as a diagnostic
  capture (`qualifiesForRelease=false`), no error.
- Issue/commit violations and the combined verdict are always computed from
  both timestamps — never from the pre-write issue alone.

## 3. Forecast record evidence (immutable, pre-append)

Built by `model.pretip_serving.records_from_predictions(...)`, appended
atomically by `pc.append_forecast_records`:

- `actualIssueUtc`: canonical pre-write issue time `I`.
- `lateIssuance: true` iff `I >= T` (**strict** pre-tip; the grader excludes
  `>= tipoff`). Contract validation still passes at `I == T` with the flag.
- `diagnostic: true` and `provenance.kind: "retrospective_diagnostic"` for
  every fixture-clock or audited-override capture (otherwise `diagnostic:
  false`, `provenance.kind: "serving"`).
- `provenance.consumedEvidence.publication`:
  `actualIssueUtc`, `wallClockUtc` (= `I`), `withinPublicationWindow` (issue
  window), `beforeVerifiedTipoff` (`I < T`), `lateIssuance` (`I >= T`),
  `clockMode` (`live|fixture`), `diagnosticCapture`,
  `auditedTimingOverride`, `consumedSourceCutoffUtc`,
  `monotonicStartedSeconds`/`monotonicEndedSeconds`/`elapsedMonotonicSeconds`.
- `provenance.timing`:
  `{actualIssueUtc: I, clockMode, issueSource, diagnosticCapture,
  auditedTimingOverride, commitEvidence:
  "capture-manifest.slot.actualCommitUtc", note}`.
  `issueSource` is `pre_write_wall_clock`, `fixture_clock`,
  `wall_clock_in_fixture_mode`, or `original_issue_from_existing_rows`
  (partial-slot extension).
- **No commit keys** (`actualCommitUtc`/`commitUtc`/`committedAtUtc`, etc.)
  appear in records or their `publication`/`timing` blocks: records are
  immutable and appended before the commit can honestly be measured. The
  grader's `_record_commit_evidence` falls back to the capture-manifest slot
  (section 4); this is the intended contract for capture output.

## 4. Capture-manifest slot evidence

Written by `capture._slot_entry_from_publication`; `capture-manifest.json`
slot fields:

- `actualIssueUtc = I` (all records of a slot share one issue time).
- `actualCommitUtc = C` (top-level; measured after append).
- `publishedAtUtc = C` (compatibility alias; same value).
- `diagnostic` (bool), `clockMode` (`live|fixture`),
  `auditedTimingOverride` (bool).
- `publication` object (legacy keys are **issue-side** and are recomputed and
  compared by `_slot_release_checks`; combined verdict keys are additional):
  - issue-side (must match grader recomputation): `withinWindow` (`|I-O|<=W`),
    `beforeTipoff` (`I < T`, strict), `lateIssuance` (`I >= T`),
    `toleranceMinutes` (= protocol tolerance), `wallClockUtc` (= `I`),
    `actualIssueDeltaMinutes`.
  - commit-side: `actualCommitUtc`, `committedAtUtc` (same `C`),
    `commitWithinWindow`, `commitBeforeTipoff`, `commitAfterFreeze`,
    `commitNotBeforeIssue`, `commitDeltaMinutes`,
    `commitAtOrAfterTipoff` (`C >= T`), `commitEvidencePresent`.
  - combined verdict (both issue and commit): `issueWithinWindow`,
    `issueBeforeTipoff`, `issueAfterFreeze`, `bothWithinWindow`,
    `bothBeforeTipoff`, `bothAfterFreeze`, `timingQualified` (no timing
    violations), `qualifiesForRelease` (timing ok AND not diagnostic AND not
    audited override AND not fixture clock), `timingViolations` (codes:
    `issue_at_or_before_protocol_freeze`, `issue_outside_origin_window`,
    `issue_at_or_after_origin_known_tipoff`, `commit_at_or_before_protocol_freeze`,
    `commit_outside_origin_window`, `commit_at_or_after_origin_known_tipoff`,
    `commit_before_issue`, `commit_evidence_missing`),
    `timingReleaseReasons`, `diagnostic`, `auditedOverride`, `clockMode`,
    `source` (slot source kind).
- `timing`: full timing evidence block: `actualIssueUtc`, `actualCommitUtc`,
  `commitEvidencePresent`, `protocolFrozenAtUtc`, `scheduledOriginUtc`,
  `originKnownTipoffUtc`, `toleranceMinutes`, all `issue*`/`commit*`/`both*`
  booleans, `commitNotBeforeIssue`, `timingQualified`, `qualifiesForRelease`,
  `violations`, `releaseReasons`, `clockMode`, `issueSource`, `commitSource`
  (`post_append_wall_clock`, `fixture_clock_post_append`,
  `fixture_clock_explicit_commit`, or `commit_evidence_missing`),
  `diagnostic`, `auditedTimingOverride`, `fixtureClock`.
- `source`: existing provenance plus `clockMode`, `diagnostic`,
  `auditedTimingOverride`, `protocolFrozenAtUtc`.

**Why `withinWindow`/`beforeTipoff`/`lateIssuance` stay issue-side:** the
existing Fix 2 grader's `_slot_release_checks` recomputes those three keys from
`entry.actualIssueUtc` only and adds `capture_manifest_publication_*_conflict`
denial reasons for any mismatch. Keeping them issue-side avoids spurious
evidence-conflict reasons on a clean commit-crossing capture; the combined
publication verdict is carried explicitly by `bothWithinWindow`,
`bothBeforeTipoff`, `qualifiesForRelease`, `timing.qualifiesForRelease` and
`commitWithinWindow`/`commitBeforeTipoff`. Commit crossing is denied cleanly by
`publication_commit_outside_origin_window` /
`publication_commit_at_or_after_origin_known_tipoff`.

## 5. Staging publication evidence

`staging/<slotKey>.json.gz`:

- Pre-append payload: `actualIssueUtc`, `issueSource`, `clockMode`,
  `diagnosticCapture`, `auditedTimingOverride`, `protocolFrozenAtUtc`,
  `sourceKind`, `storage`, `slotPredictions`.
- After the atomic append, the real commit is persisted immediately (before
  universe/capture-manifest writes) under `publication`:
  `actualCommitUtc`, `committedAtUtc`, `publishedAtUtc` (all `C`),
  `actualIssueUtc` (`I`), `clockMode`, `diagnosticCapture`,
  `auditedTimingOverride`, `commitSource`, `appended`, `replayed`,
  `recordsSha256`, `storeManifestSha256`.
- This ordering lets crash recovery after the append preserve the original
  issue **and** commit evidence.

## 6. Replay and recovery

- `_publish_predictions` replay path and `run_resume`/`run_capture` replay are
  **read-only**: they verify store protocol identity and existing rows, sample
  no clock, rewrite no record/manifest/staging byte, and report
  `originalPublication.{actualIssueUtc, actualCommitUtc, publishedAtUtc,
  commitEvidence, qualifiesForRelease, releaseReasons, timing, publication}`.
  `commitEvidence` is `captureManifest.slot.actualCommitUtc` for Fix 1 slots.
- Recovery (`_verify_or_recover_slot_metadata`): restores missing universe /
  capture-manifest slot metadata without touching forecast record bytes.
  Original issue + commit evidence is taken from `_original_commit_evidence`
  (manifest slot -> staging publication -> `publishedAtUtc` fallback for legacy
  slots) and preserved in the rebuilt slot (`actualIssueUtc`, `actualCommitUtc`,
  `publishedAtUtc`, `publication`, `timing`, `diagnostic`, `clockMode`,
  `auditedTimingOverride`); `recovery` records `recoveredAtUtc`,
  `originalIssueUtc`, `originalPublishedAtUtc`, `actualCommitUtc`,
  `commitEvidencePresent`, `commitEvidence`, clock/diagnostic flags and
  `qualifiesForRelease`; `originalPublication` mirrors it.
- If no commit evidence exists anywhere (e.g. staging lost/deleted and the
  slot was never manifested), recovery **does not fabricate** commit = issue:
  the slot records `actualCommitUtc=null`, `publishedAtUtc=null`,
  `timing.commitEvidencePresent=false`, `qualifiesForRelease=false`,
  `publication.qualifiesForRelease=false`, and the grader denies release with
  `capture_manifest_commit_time_missing` / `publication_commit_missing`.
- Conflicting commit evidence between records/staging/manifest raises
  `metadata_conflict` on recovery and a conflict verification on replay.

## 7. Grader agreement (no grader edits)

- `pretip_grade._record_commit_evidence(record, slot_entry)`: records have no
  commit keys -> uses `captureManifest.slot.actualCommitUtc` (first key in
  `_COMMIT_EVIDENCE_KEYS`) / `publication.actualCommitUtc` / `publishedAtUtc`.
- `pretip_grade._release_timing_reasons`: checks issue and commit against
  freeze/window/origin-known tipoff/final tipoff and `commit >= issue`; emits
  `publication_before_protocol_freeze` / `publication_outside_origin_window` /
  `publication_at_or_after_*_tipoff` and the corresponding
  `publication_commit_*` reasons. It also recomputes the claimed
  `publication.withinPublicationWindow` / `beforeVerifiedTipoff` /
  `lateIssuance` from `actualIssueUtc` and matches our issue-side values.
- `pretip_grade._slot_release_checks`: recomputes issue-side flags from
  `entry.actualIssueUtc` (strict `< tipoff`) and compares to `publication`;
  reads slot commit evidence and adds `capture_manifest_commit_time_missing`
  when absent; checks `publication.wallClockUtc == actualIssueUtc`.
- `pretip_grade._calibration_status`: rejects every diagnostic record
  (`diagnostic_provenance`, `provenance_not_serving:retrospective_diagnostic`).
  Fixture-clock and audited-override records therefore never enter release
  pairs; in-window override/diagnostic captures show `explicitPairs=0`,
  `releaseEligiblePairs=0`.
- `_slot_entry_conflicts` (capture-side replay/recovery verification) checks
  the same issue-side flags + commit evidence consistency + combined timing
  flags against the protocol freeze/tolerance, so tampered evidence is
  reported as `metadata_conflict` instead of being replayed.

## 8. Store manifest (v1 vs v2+)

- **v1:** output is byte-identical to baseline `c6a4104` (test asserts
  `d053b38f51c16287b3077761f2e32e4a4443d61bd2d72d6214c5699d3956e81b` for the
  unit protocol/synthetic slot); `cutoffPolicy` keeps the v1 prose.
- **v2+ (`protocol.version >= 2`):** `build_store_manifest` is protocol-aware:
  - `cutoffPolicy.fitCutoffPolicy`: normalized declared policy from
    protocol `fitCutoffPolicy`/`fitCutoffRule`/`fitPolicy` (top-level,
    `eligibility`, `h24`, `gates`, or `cutoffPolicy.fitCutoff`), with
    `mode` (`rolling`/`fixed`/`declared`), `floorUtc`/`cutoffUtc`, rule text;
  - `cutoffPolicy.fitCutoff`: accurate prose for the declared rule (rolling
    per-origin with floor, or fixed cutoff) — no stale "strictly before the
    first H24 origin" text;
  - `cutoffPolicy.firstEligibleSlotUtc` and
    `eligibility.firstEligibleSlotUtc`;
  - `fitHashes.<arm>.policy`: v1 base text + declared rule summary;
  - `originPolicy.publicationToleranceMinutes`: protocol tolerance;
  - `capturePolicy.{actualIssueUtc,actualCommitUtc,publicationWindow,clockPolicy,firstEligibleSlotUtc}`.
  - The grader enforces `protocol.fitCutoffPolicy` directly (not the manifest
    prose); the manifest text is evidence/documentation.
- Capture manifest `capturePolicy` documents live/fixture/override/commit
  evidence and the strict pre-tip + both-issue-and-commit window rules.

## 9. Boundaries exercised by tests

| Case | Capture behaviour | Grader result |
| --- | --- | --- |
| Normal H24 live: `I=20:01:00Z`, `C=20:01:02Z`, freeze 19:00Z, origin 20:00Z, tipoff next day 20:00Z | published; clock order issue -> append -> commit; slot commit evidence distinct from issue; `qualifiesForRelease=true` | `explicitPairs=1`, `releaseEligiblePairs=1`, slot eligible |
| Forged live `--now` / explicit `actual_issue_utc` | rejected before write (`fixture clock` error); store absent | n/a |
| `--fixture-clock --now 20:01Z`, freeze 20:15Z | rejected at freeze boundary before write | n/a |
| `--fixture-clock --now 20:20Z`, freeze 20:15Z (in window, after freeze) | published diagnostic; `diagnostic=true`, kind `retrospective_diagnostic`, `clockMode=fixture`, commit 20:20:01Z | `explicitPairs=0`, `releaseEligiblePairs=0` |
| Issue before freeze / `issue == freeze` (also with override / fixture clock) | rejected before write; existing store/manifest/universe/staging byte-identical | n/a |
| Live outside-window issue without override | rejected before write; existing store byte-identical | n/a |
| Issue in window, commit crosses +30 min (`20:45Z`) | appended rows + commit evidence written; raises with report; `publication.withinWindow=true` (issue), `commitWithinWindow=false`, `bothWithinWindow=false`, `qualifiesForRelease=false` | `explicitPairs=1`, `releaseEligiblePairs=0`, denied `publication_commit_outside_origin_window`; replay preserves commit and is read-only |
| Issue in window, commit exactly at tipoff | as above with `commit_at_or_after_origin_known_tipoff`, `bothBeforeTipoff=false`, `commitAtOrAfterTipoff=true` | `releaseEligiblePairs=0`, denied `publication_commit_at_or_after_origin_known_tipoff` |
| Commit crosses with `--allow-outside-window` | published diagnostic; `auditedTimingOverride=true`, `qualifiesForRelease=false` | `explicitPairs=0`, `releaseEligiblePairs=0` |
| Audited override with in-window issue/commit (no timing violation) | still diagnostic (`audited_timing_override` + `diagnostic_capture`) | `explicitPairs=0`, `releaseEligiblePairs=0` |
| Fixture-clock staging resumed live | `run_resume` -> `metadata_conflict`, `ok=false`, no bytes written | n/a (nothing published) |
| Fixture-clock staging resumed with fixture clock | published diagnostic; issue from staging, commit = issue+1s | `explicitPairs=0`, `releaseEligiblePairs=0` |
| Missing staging + missing manifest slot (commit evidence lost) | recovery preserves issue, `actualCommitUtc=null`, `qualifiesForRelease=false`; no fabricated commit | grader denies (`capture_manifest_commit_time_missing` / `publication_commit_missing`) |
| Replay (`run_resume` / `_publish_predictions`) | read-only, no clock sampled, original issue+commit+verdicts reported | unchanged scorecard |
| v2 protocol on non-default root, origin == `firstEligibleSlotUtc=2027-01-01T18:00:00Z` | accepted; v2 protocol-aware manifest; `qualifiesForRelease=true`; origin before first eligible rejected | (v2 grader owned by Fix 4) |

## 10. Handoff notes

- **Fix 2 / Fix 3:** the grader and recovery code were not changed. Existing
  Fix 2 checks accept the emitted evidence (normal live capture grades to
  release-eligible; commit crossing/tipoff/freeze/fixture/override all yield 0
  release-eligible pairs). Fix 3 recovery tests were updated to assert the
  preserved commit evidence; missing-commit recovery is deliberately
  non-qualifying rather than fabricating a commit from issue.
- **Fix 4:** v2 protocol may declare `firstEligibleSlotUtc`, `h24.
  publicationToleranceMinutes`, `fitCutoffPolicy` (`mode:"rolling"`,
  `floorUtc`, rule). Capture enforces `origin >= firstEligibleSlotUtc`, issue
  > freeze, both issue/commit inside tolerance and strictly pre-tip, and emits
  protocol-aware v2 store manifest `cutoffPolicy`. Live v2 capture root
  `data/eval/prospective-2027/capture-v2` gets full live rules; fixture clock
  is refused there. The grader's defense-in-depth clock labels accept our
  live `clockMode:"live"`.
- **No grader issues found:** all captured evidence shapes are accepted and
  invalid evidence is rejected; no `pretip_grade.py` change requested.
