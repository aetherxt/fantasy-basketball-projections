# Part I Fix 4 — successor H24 protocol v2: freeze, missed-slot accountancy, fit/fallback/leakage enforcement

**Completed (UTC):** 2027-01-01T16:19:58Z (v2 freeze; report finalized 2027-01-01T16:40Z)
**Baseline commit:** `c6a4104` (clean tree at start; work uncommitted by instruction)
**Plan:** [Part I Fix 4](../plan/tasks.md#fix-4-verify-the-successor-h24-protocol-before-live-capture)
**Scope:** `model/prospective_protocol.py`, `model/pretip_grade.py`,
`tests/test_prospective_protocol_successor.py`,
`model/fixtures/prospective-2027/successor/`,
`implementation/prospective-2027/protocol/` (v2 artifacts + v1 archive),
`implementation/prospective-2027/part-1-fix-4/` (handoff/runbook/evidence) and
`implementation/prospective-2027/part-1-task-4/successor-v2-addendum.md`.
`tests/test_pretip_grade.py` was not edited (33 tests still pass); no
`pretip_capture.py`, `pretip_serving.py`, `online_role_eval.py`,
`challenger_*` or plan/index document was edited. The v1 frozen protocol,
first-pair evidence, original forecasts and earlier grades were not modified.

**Status: data-free deliverables complete and frozen; live steps blocked on
data availability.** The successor protocol v2 is frozen and validated, the
grader enforces the declared rolling fit rule, leakage, diagnostic-timing and
missed-slot/fallback accountancy, the deterministic synthetic successor fixture
exercises two captured slots + a label-derived missed slot + three fit/timing
release denials, and the data-free frozen-v2 rehearsal and all tests pass. The
live steps — fresh origin-known snapshot, live preflight of the next eligible
slot, v2 capture/grade, and regrading the original pair under the archived v1
protocol once verified finals exist — **were not run and no live evidence is
claimed**: this checkout has no `data/` directory (no DB, no snapshot, no v1
capture store, no original first-pair grade/label package, no verified finals,
no v2 store). Exact commands are in
[part-1-fix-4/runbook-v2-commands.md](prospective-2027/part-1-fix-4/runbook-v2-commands.md);
the full handoff is
[part-1-fix-4/handoff.md](prospective-2027/part-1-fix-4/handoff.md).

## Frozen successor protocol v2

| Field | Value |
| --- | --- |
| Artifact | `implementation/prospective-2027/protocol/protocol.json` |
| SHA-256 | **`5fd85b119a4096ef984f0afe238e732d67c4558029949e0caf20ae079e52bb93`** |
| Header | `id=prospective-workload-2027`, `version=2`, `part=I.4`, `status=frozen`, `frozenAtUtc=2027-01-01T16:19:58Z` |
| `rulesSha256` | **`e569279a0febf82582bc65cfe59958c8419d1bc565e7b098897305fbaacdfa4b`** |
| `firstEligibleSlotUtc` | **`2027-01-01T18:00:00Z`** (game `0022600492`, target `2027-01-02`, per review §7.2) |
| `fitCutoffPolicy` | rolling; global floor `2026-12-09T12:00:00Z`; per-arm floors baseline `2026-12-15T00:00:00Z`, candidate `2026-12-09T12:00:00Z`; strict-before-origin, not-after-issue, not-after-commit |
| `store` | `storeVersion=prospective-2027-h24-v2`, `captureRoot=data/eval/prospective-2027/capture-v2` (fresh origin-known snapshot; v1 store immutable) |
| `freeze` | `firstEligiblePublicationUtc=null`; `captureStoreAtFreeze={present:false, h24RecordCount:0, earliestH24IssueUtc:null}`; frozen strictly before the first eligible slot |
| Manifest | `manifest.json` SHA-256 `fedfc8faa44dcdb943ffb6cd108d214f69592b01ea1b5c3b6640b154534878e9`; `manifest.sha256` matches |
| Draft | `protocol.v2-draft.json` `cc3d366e…` (rules `e569279a…`; retained for dry-run/freeze audit) |
| Source pins | `model/pretip_grade.py` `7ce814fc…`, `model/prospective_protocol.py` `0ff54ad4…`, `model/pretip_capture.py` `38c07e87…`, `model/pretip_serving.py` `db43c179…`, `tests/test_pretip_grade.py` `8de84cc7…`, `tests/test_pretip_capture.py` `80a45dea…`, `tests/test_prospective_protocol_successor.py` `e9945cb4…` — 0 artifact mismatches at freeze |

The v1 artifact is archived byte-identically at
`protocol.v1-frozen-20261230T220657Z.json`
(`41e92e5db1c17bbb05c3927880f9fcfb03ddf5005304593e969b6802645110cf`,
`version=1`, frozen `2026-12-30T22:06:57Z`, rules `11f4fd7f…`,
first slot `2026-12-30T20:00:00Z`) with
`manifest.v1-frozen-20261230T220657Z.json` (`57c2f70c…`); the old
`protocol.sha256` digest is preserved in the archive sidecar with its target
renamed to the archived file, so the old digest stays valid for the archived
bytes. `protocol.draft.json` (v1, `4628d7ef…`) and the superseded v1 file are
untouched. `build_protocol()` still returns v1; `build_protocol(version=2)`
builds the successor, and `validate_protocol` accepts both versions while
pinning each version's rules (v1 rules/content unchanged).

## What was enforced and reported

- **Successor start / cohort.** `firstEligibleSlotUtc=2027-01-01T18:00:00Z`
  drives eligibility (`excluded_outside_study_start` for earlier origins; v1
  keeps `2026-12-30T20:00:00Z`). The 10 v1-era H24 slots are declared in
  `coverageAccountancy.predecessorGap`: 1 captured v1 first pair (`23:00Z`,
  48 cases), 9 uncaptured; 306 of 354 v1-eligible cases through
  `2026-12-31T02:00:00Z` uncaptured, plus the known 44 at `22:00Z` (350 known
  uncaptured; four early `2027-01-01` counts not pinned → `null`, not
  guessed). No retro-publication.
- **Missed slots vs capture-conditional coverage.** `scorecard.coverage.accountancy`
  reports captured slots/cases, label-derived in-window missed slots/cases
  (lower bound; tipoff − 24 h from final-label evidence), optional
  capture-manifest `expectedSlots`, manifest slots with no universe evidence,
  declared missed slots (empty at freeze; a declared slot that has evidence is
  `declaredButCaptured`), predecessor gap, per-reason counts and
  reconciliation. Missed slots/cases never enter `coverage.fullEligible`/
  `primaryEligible` denominators, matched pairs or gates
  (`missedSlotsEnterCoverageDenominators/MatchedPairs/Gates=false`); a
  reporting-only `gates.checks.coverageAccountancy` (`reportingOnly=true`)
  records the report; manifest `counts.coverageAccountancy`, tables and CLI
  output expose the counts. Label-derived counts are explicitly a lower bound
  (documented limitation; full future enumeration needs capture `expectedSlots`
  evidence or a new protocol version declaring the gap).
- **Fit rule (review D2).** Structured rolling `fitCutoffPolicy` enforced per
  record: cutoff strictly before its own origin, `>=` arm floor (global floor
  fallback), not after issue, and not after the publication commit time
  (`fit_cutoff_after_publication_commit`); rolling without a floor is invalid
  (`fit_cutoff_policy_invalid` + `fit_cutoff_floor_missing`); fixed policy
  remains supported/enforced (`fit_cutoff_after_declared_fixed_cutoff`); v1
  strict-before-first-origin behavior is unchanged. Rolling with per-arm floors
  was chosen over a fixed cutoff because baseline prefix fits legitimately
  advance with the known-date bound and because a global `2026-12-30` floor
  would deny the candidate's pinned `2026-12-09T12:00:00Z` cutoff; the declared
  floors keep candidate `2026-12-09T12:00:00Z` and baseline `>= 2026-12-15`
  valid.
- **Leakage hard gate (review D6).** `check_no_label_leakage` now walks the
  whole record recursively for forbidden final/label keys and every string for
  label revision ids/final evidence ids (`ev:schedule:*` allowed); a finding
  anywhere (including an abstained/non-selected record) adds
  `label_leakage_findings:N` to global release reasons, fails
  `gates.checks.leakageClean`, sets `packageEligible=false` and zeroes
  release-eligible pairs while preserving diagnostic grading. Fix 1's
  diagnostic-clock contract is additionally denied at slot and record level
  (`clockMode` containing fixture/forged/override/audited/test/…,
  `diagnosticCapture`, `auditedTimingOverride`, slot/record `diagnostic`);
  live `clockMode="live"` is accepted.
- **Baseline component fallbacks (review D3).**
  `protocol.baselineComponentFallbacks` declares the fallback policy + known
  historical evidence (first pair: 47 `DISCIPLINE_PARTIALLY_VERIFIED` + 1
  abstained from 48; closing 42/6, role 47/1, matchup 48/0 applied/unavailable;
  scratch 22:00Z: 42 `DISCIPLINE_PARTIALLY_VERIFIED` + 1 `GAME_TOTALS_FALLBACK`
  + 1 abstained from 44, closing 35/9) explicitly labelled *not v2 live
  counts*; `successorLiveCounts.status="pending_data_restore"`.
  `scorecard.baselineComponentFallbacks` extracts the actual per-store
  `provenance.fitComponents`/flat statuses and fallback reasons from selected
  baseline records; a store without component evidence reports
  `evidenceRecords=0` and does not borrow historical counts. Live v2 counts
  are data-blocked.
- **Fix 1 timing contract.** v2 integrates with Fix 1's live clock: records
  carry origin-known issue evidence only; distinct commit evidence lives on the
  capture-manifest slot (`actualCommitUtc`/`publishedAtUtc`/
  `publication.actualCommitUtc`/`committedAtUtc`/`timing.actualCommitUtc`);
  slot issue-side flags and `wallClockUtc` match `_slot_release_checks`;
  commit crossing is denied separately; fixture/audited captures are
  diagnostic/ineligible; `build_store_manifest` is protocol-aware for v2
  (rolling `cutoffPolicy.fitCutoffPolicy`, `firstEligibleSlotUtc`, fit/origin
  policy text; v1 bytes unchanged). Final Fix 1 hashes are pinned in the v2
  source hashes; Fix 1's `timing-contract.md`/handoff are in
  `implementation/prospective-2027/part-1-fix-1/`.

## Dry-run pins and synthetic successor fixture

Retained dry-run (draft v2 protocol; never release evidence):
`implementation/prospective-2027/part-1-fix-4/dry-run-v2/`.

```sh
PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 \
  model/.venv/bin/python -m model.pretip_grade grade \
  --fixture model/fixtures/prospective-2027/successor \
  --protocol implementation/prospective-2027/protocol/protocol.v2-draft.json \
  --out-root implementation/prospective-2027/part-1-fix-4/dry-run-v2
```

- `gradeKey=grade-2a5dea335f3ffd8d`; scorecard content SHA-256
  `558ba983130308efde945cd4a7e22c7f9a3915e021fe05a6fec9e804407f9f5b`;
  `rulesSha256=e569279a…`; draft SHA `cc3d366e…`;
  `fixtureStoreSha256=2961498430acfde49f48b70df0e03cb33feb0d4787577b6ca0cee3b1209d5aff`;
  `runAtUtc=2027-01-01T16:12:58Z`; re-run replays the same key/hash.
- Result: 12 full/primary eligible outcomes (9 verified played, 1 DNP,
  2 pending); 8 diagnostic matched pairs; **0 release-eligible pairs**
  (`protocol_not_frozen`); conclusion `pending_no_release_eligible_pairs`;
  baseline coverage issued 7 / fallback 4 / abstained 1; fallback reasons
  `DISCIPLINE_PARTIALLY_VERIFIED: 3`, `GAME_TOTALS_FALLBACK: 1`; candidate
  issued 12; leakage clean; episode endpoint `no_episodes`.
- Missed-slot accountancy: 2 captured slots / 12 cases; 1 label-derived missed
  slot `H24@2027-01-01T22:00:00Z` (game `0022600494`) with 2 label-derived
  cases lower bound, reason `no_capture_or_universe_evidence`, not
  denominator-eligible; denominator stays 12; expected eligible cases known
  lower bound 14; predecessor gap 10 slots / 1 captured / 9 uncaptured / 350
  known uncaptured cases (306/354 through `2026-12-31T02:00:00Z`). The v1
  `23:00Z` slot and an outside-window follow-up label are not counted as v2
  missed.
- Baseline component fallbacks: 4 fallback rows, 1 abstention (`abstained_no_personal_history`),
  closing 9 applied / 3 unavailable, role 10 / 2, matchup 12 / 0, injury
  not-applicable 12; `liveCounts.status="pending_data_restore"`.
- Fit/timing denial reasons attached in the draft: `960007` baseline
  `fit_cutoff_not_before_record_origin`; `960009` baseline
  `publication_commit_outside_origin_window`; `960013` baseline
  `fit_cutoff_before_declared_floor`.

Frozen-v2 rehearsal (`verify_successor_frozen.py` → `frozen-rehearsal-summary.json`,
synthetic/data-free, not live evidence): rebuilding the same fixture under the
frozen v2 protocol gives 8 explicit/diagnostic pairs, **5 release-eligible
pairs** (960001, 960002, 960006, 960011, 960012), exactly the three denials
above, `releaseConclusion=pending_headline_minimum`,
`releaseEligible=false`, `activationAllowed=false`; checks
`releaseProvenanceConsistent/leakageClean/coverageAccountancy/
usableCoverageOverall/validComparatorAndProvenance = pass`; all rehearsal
assertions true. Leakage hard-gate variants (nested forbidden field, embedded
revision token, leak in abstained record, top-level `finalEvidenceIds`),
per-arm floor, commit-crossing, fixed/global-floor/no-floor/commit-after fit
cases, first-slot gating, missed-slot variants, diagnostic-clock denials and
freeze flow are covered by the 22 successor tests.

## Verification (post-freeze)

- `model.test_pretip_capture model.test_pretip_grade
  model.test_prospective_contract model.test_prospective_eval
  model.test_prospective_capture model.test_prospective_protocol_successor`
  → **138 tests OK (3 skipped)**; per module: 25 (1 skipped), 33, 18, 18
  (2 skipped), 22, 22. `tests/test_pretip_grade.py` untouched (33 pass).
- `model.fixture_integrity verify` → `ok=true`, 0 problems; 23 SHA256SUMS
  manifests (successor fixture 11/11 verified) and 9 sidecars (v2
  protocol/manifest, v2 draft, archived v1 protocol/manifest, v1 draft).
- `model.prospective_protocol validate` → v2 frozen valid (sha `5fd85b11…`,
  rules `e569279a…`); archived v1 valid (sha `41e92e5d…`, rules `11f4fd7f…`);
  `show` reports v2 identity, dry-run pins, rolling fit policy, store and
  pending live counts.
- Archived v1 hashes: protocol `41e92e5d…`; manifest `57c2f70c…`; old v1
  draft `4628d7ef…`. Frozen artifact pins: 0 mismatches across 7 source, 6
  contract and 11 fixture hashes.
- Frozen rehearsal: all assertions true (see above); summary
  `a0da386d…`.
- Full changed-file hash manifest:
  [part-1-fix-4/source-and-artifact-hashes.txt](prospective-2027/part-1-fix-4/source-and-artifact-hashes.txt).

## Data blockers and exact commands when data is restored

Blocked here (no `data/`): fresh origin-known snapshot; live preflight of
`H24@2027-01-01T18:00:00Z`; v2 capture into
`data/eval/prospective-2027/capture-v2/`; v2 live grade; original-pair v1
regrade (v1 store, pending grade, label package, verified finals absent). No
live artifact was fabricated. Ready-to-run commands with expected checks:
[part-1-fix-4/runbook-v2-commands.md](prospective-2027/part-1-fix-4/runbook-v2-commands.md).
Condensed:

```sh
export PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
PY=model/.venv/bin/python
V1_PROTOCOL=implementation/prospective-2027/protocol/protocol.v1-frozen-20261230T220657Z.json
V2_PROTOCOL=implementation/prospective-2027/protocol/protocol.json

# (1) Regrade original v1 pair once <SNAPSHOT_V1> has verified 12/31 finals.
#     Archived v1 protocol + v1 store paths; pending grade/forecasts preserved.
$PY -m model.pretip_grade ingest-labels \
  --store data/eval/prospective-2027/capture/store \
  --universe data/eval/prospective-2027/capture/universe.jsonl \
  --capture-manifest data/eval/prospective-2027/capture/capture-manifest.json \
  --db <SNAPSHOT_V1> --as-of 2027-01-01T12:00:00Z --protocol "$V1_PROTOCOL"
$PY -m model.pretip_grade grade \
  --store data/eval/prospective-2027/capture/store \
  --universe data/eval/prospective-2027/capture/universe.jsonl \
  --capture-manifest data/eval/prospective-2027/capture/capture-manifest.json \
  --db <SNAPSHOT_V1> --as-of 2027-01-01T12:00:00Z \
  --labels-dir data/eval/prospective-2027/grading/final-labels/<new-lbl-key> \
  --protocol "$V1_PROTOCOL"
# expected on all-verified 48: 47 matched/release pairs, pending_headline_minimum

# (2) Read-only preflight of the next eligible v2 slot (at/after 18:00Z; fresh snapshot).
$PY -m model.pretip_capture preflight --origin 2027-01-01T18:00:00Z --slot H24 \
  --db <SNAPSHOT_V2> --protocol-file "$V2_PROTOCOL" \
  --capture-root data/eval/prospective-2027/capture-v2 --require-frozen \
  --json-out implementation/prospective-2027/part-1-fix-4/live-preflight-next-slot.json

# (3) Capture the v2 slot (real wall clock, inside [17:30Z,18:30Z], ~+1 min) and replay-check.
$PY -m model.pretip_capture capture --origin 2027-01-01T18:00:00Z --slot H24 \
  --db <SNAPSHOT_V2> --protocol-file "$V2_PROTOCOL" \
  --capture-root data/eval/prospective-2027/capture-v2 \
  --json-out implementation/prospective-2027/part-1-fix-4/live-capture-first-v2-slot.json
$PY -m model.pretip_capture resume --origin 2027-01-01T18:00:00Z --slot H24 \
  --db <SNAPSHOT_V2> --protocol-file "$V2_PROTOCOL" \
  --capture-root data/eval/prospective-2027/capture-v2

# (4) Ingest verified finals and grade v2 (frozen v2 protocol + v2 paths).
$PY -m model.pretip_grade ingest-labels \
  --store data/eval/prospective-2027/capture-v2/store \
  --universe data/eval/prospective-2027/capture-v2/universe.jsonl \
  --capture-manifest data/eval/prospective-2027/capture-v2/capture-manifest.json \
  --db <SNAPSHOT_V2> --as-of <AS_OF> --protocol "$V2_PROTOCOL"
$PY -m model.pretip_grade grade \
  --store data/eval/prospective-2027/capture-v2/store \
  --universe data/eval/prospective-2027/capture-v2/universe.jsonl \
  --capture-manifest data/eval/prospective-2027/capture-v2/capture-manifest.json \
  --db <SNAPSHOT_V2> --as-of <AS_OF> --protocol "$V2_PROTOCOL"
```

If the restored schedule has no game at exactly `18:00:00Z`, run the same
commands for the next H24 slot with `origin >= 2027-01-01T18:00:00Z` from
`sched-2026-310cc487147829e0`; no re-freeze is needed while the origin is at or
after the declared first eligible slot. Do not use `--now`, fixture-clock,
`--allow-draft` or `--allow-outside-window` on the live area; never
retro-publish; never hand-edit the frozen protocol/store/labels; do not reuse
the v1 snapshot for v2.

## Notes, deviations and open items

1. **No live evidence.** All v2 live counts (missed in-window slots beyond the
   label-derived lower bound, baseline component fallback counts, matched
   outcomes) are pending data restore; the protocol's historical first-pair and
   scratch counts are labelled as historical v1 evidence, not v2 counts.
2. **Missed-slot lower bound.** Label-derived missed slots/cases are a lower
   bound; full future enumeration needs capture-manifest `expectedSlots`
   evidence (producer enhancement, not in this freeze) or a new protocol
   version declaring the gap. The grader reports both routes, never silently
   drops manifest/universe/label/declared slots, and keeps missed counts out of
   capture-conditional denominators/matched pairs/gates.
3. **Archive sidecars.** The old `protocol.sha256`/`manifest.sha256` digests
   (`41e92e5d…`, `57c2f70c…`) are preserved in the archive sidecars with targets
   renamed to the archived v1 files because `protocol.json`/`manifest.json` now
   hold v2; archived bytes, old digests and v1 validation are intact.
   `protocol.v2-draft.json` is retained as the v2 draft; v1
   `protocol.draft.json` is untouched.
4. **Dry-run evidence location.** Retained under
   `implementation/prospective-2027/part-1-fix-4/dry-run-v2/` instead of the
   absent `data/eval/prospective-2027/grading/dry-run`.
5. **Fix 1 integration.** Final Fix 1 code/test hashes were pinned at freeze
   (`pretip_capture 38c07e87…`, `pretip_serving db43c179…`,
   `test_pretip_capture 80a45dea…`); Fix 1 then confirmed docs-only work and no
   further edits to those files. If any pinned source/test changes later,
   record a post-freeze deviation or issue a new protocol version; docs-only
   edits are safe.
6. **Remaining work:** restore data and run (1)–(4); v2 collection continues
   through `2027-04-11` toward 500 outcomes / 8 ISO weeks; reviewer recomputes
   live metrics and owns release (`activationAllowed=false` always); lead
   commits the artifacts.
