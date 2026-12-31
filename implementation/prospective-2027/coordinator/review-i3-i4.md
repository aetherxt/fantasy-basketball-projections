# Independent review — Part I.3 (pre-tip producer/capture) and Part I.4 (grader/frozen H24 protocol/first pair)

Reviewer: `review-i3-i4` (independent; read-only). Task board: `task-15`.
Review UTC: 2026-12-31T04:29Z. Workspace: `/home/aether/Documents/fantasy/fantasy-projections`.
Scope: independent audit of `implementation/part-1-task-3-pretip-producer-20261230-231000Z.md`,
`implementation/part-1-task-4-pretip-grader-and-frozen-h24-protocol-20261230-221500.md`,
their evidence directories, `model/pretip_capture.py`, `model/pretip_serving.py`,
`model/pretip_grade.py`, `model/prospective_protocol.py`, tests, fixtures, the
frozen protocol, the live capture store and the first-pair grade.

No code, evidence, test, plan, protocol or fixture was edited; no live capture,
no label ingestion or grade into the live grading root, no main-DB write was
performed. All write-like checks ran into `/tmp` copies. Final-state hashes were
re-checked unchanged at 04:29Z (see §6).

## 1. Verdicts

| Scope | Verdict | Basis |
| --- | --- | --- |
| I.3 producer / serving / capture / store / first publication | **PASS** | Store, hashes, record semantics, resume replay, first pair and no-main-DB-write all verified. Report has minor factual slips (baseline component fallbacks; stale shared-module hash) and the continuation fit-cutoff wording noted in §5. |
| I.4 protocol freeze, grader, fixtures, first-pair grade | **PASS with caveats** | Freeze ordering, rules, hashes, labels, coverage denominators, grader paths, audit tests and replay all verified. First-pair grade is valid: `pending_no_verified_played_outcomes`, coverage-only. Caveats are about **continuation**, not the 23:00Z pair: FEC is capture-conditional (§5 D1), baseline fit cutoff advances past the first origin (§5 D2), leakage is flagged but not gated (D6), and scorecard content hash is root/path-dependent (D4). |
| First pair (23:00Z, game `0022600482`) | **Valid capture + valid coverage-only grade** | 48 cases / 96 rows; baseline 47 fallback + 1 abstained = 97.92%; candidate 48 issued = 100%; all 48 outcomes pending; 0 matched pairs; `comparator.valid=null`; `releaseConclusion=pending_no_verified_played_outcomes`; `releaseEligible=false`; `activationAllowed=false`. Not release evidence. |
| Continuation readiness | **Ready for the next window mechanically; 3 items need a decision before extending the study** | Next eligible window is **2026-12-31T22:00:00Z** (game `0022600486`, target 2027-01-01), 44 cases / 88 rows. A scratch capture at that origin succeeded under the frozen protocol and pinned snapshot (55 s). However: (i) 01:00Z/02:00Z slots are already past and uncaptured; (ii) the frozen `firstEligibleSlotUtc=2026-12-30T20:00:00Z` makes the scorecard FEC capture-conditional; (iii) a rolling baseline fit cutoff exceeds the first origin for target dates after 2026-12-31. A fresh DB snapshot is required for a multi-week 500-outcome/8-week study (pinned snapshot is 14:16Z Dec 30; latest verified final is 2026-12-29) and a fresher snapshot requires a new protocol/store version. |

**Freeze-before-first-publication verdict: PASS.** Both freezes occurred with
no capture store and no H24 publication (`captureStoreAtFreeze.present=false`,
`h24RecordCount=0`, `firstEligiblePublicationUtc=null`); v2
`frozenAtUtc=2026-12-30T22:06:57Z` < first/only H24 publication
`actualIssueUtc=2026-12-30T23:01:03Z`. No earlier publication exists (single
append event, single slot, staging only for 23:00Z). v1 (`f045959a…`) was
superseded before any publication, is not embedded in the store or capture
manifest, and differs from v2 only in the two pinned source hashes, dry-run
result and freeze timestamps — `rulesSha256` is identical
(`11f4fd7f…`, independently recomputed).

## 2. Evidence inspected

- Plan/workflow: `plan/tasks.md` (Part I.3, I.4, merge instructions),
  `plan/workflow.md`, `plan/next-model-improvements-legacy.md` (gate origins),
  `implementation/evaluation-run-20261230/online-role-updates/evaluation-plan.md`
  (1% CRPS, Brier/minutes/coverage tolerances origin), Task 2 report
  `implementation/part-1-task-2-role-episode-grading-20261230-202751.md`
  (episode rule and 25% decision), `coordinator/contract.md`.
- Reports: `implementation/part-1-task-3-pretip-producer-20261230-231000Z.md`,
  `implementation/part-1-task-4-pretip-grader-and-frozen-h24-protocol-20261230-221500.md`.
- I.3 evidence: `part-1-task-3/{handoff.md,runbook-addendum.md,preflight/,dry-run/,first-pair/,fixture-manifest.json,private-db-copy-20261230.json}`.
- I.4 evidence: `part-1-task-4/{handoff.md,runbook-addendum.md,commands.md,post-freeze-patch.md,source-and-artifact-hashes.txt,first-pair/ (final + pre-patch + post-episode-patch + replay),dry-run/,rehearsal/}`.
- Code: `model/pretip_capture.py`, `model/pretip_serving.py`,
  `model/pretip_grade.py`, `model/prospective_protocol.py`,
  `model/prospective_contract.py`, `model/prospective_eval.py`,
  `model/episode_grade.py`, `model/replay_origin.py`; tests
  `tests/test_pretip_capture.py`, `tests/test_pretip_grade.py`.
- Data: `implementation/prospective-2027/protocol/` (protocol.draft/json,
  v1-superseded, manifest, sha files), `implementation/prospective-2027/protocol/`,
  `data/eval/prospective-2027/capture/**`, `data/eval/prospective-2027/grading/**`,
  fixture `model/fixtures/prospective-2027/capture/**` and `.../grading/**`,
  read-only DB `data/player-projections.sqlite3` and private copy
  `data/eval/prospective-2027/working/pretip-20261230T1400Z.sqlite3`.

## 3. Independent verification — protocol freeze integrity

- `python -m model.prospective_protocol validate --protocol implementation/prospective-2027/protocol/protocol.json`
  → `valid=true`, `errors=[]`, `status="frozen"`,
  sha256 `41e92e5db1c17bbb05c3927880f9fcfb03ddf5005304593e969b6802645110cf`,
  rulesSha256 `11f4fd7f5f4f8c8374b45d609a762bd4bec89c078add5da8a4db2ad7772265c5`.
- `sha256sum -c protocol.sha256 manifest.sha256 protocol.draft.sha256` → all OK
  (`protocol.json` `41e92e5d…`, `manifest.json` `57c2f70c…`,
  `protocol.draft.json` `4628d7ef…`).
- `protocol.json` bytes equal canonical pretty JSON (`sort_keys, indent=2`);
  manifest pins 27,556 bytes, protocol sha, rules sha, `frozenAtUtc`, dry-run
  key/hash and `captureStoreAtFreeze` (absent, 0 H24 records).
- Rules hash independently recomputed as
  `sha256(canonical(protocol minus {protocol,artifacts,freeze,rulesSha256}))`
  = `11f4fd7f…`; same for v1.
- v1 (`protocol.v1-superseded-20261230T215652Z.json`, `f045959a…`, frozen
  21:56:52Z) vs v2 diff = only `artifacts.sourceHashes.{model/pretip_grade.py,
  tests/test_pretip_grade.py}`, `freeze.dryRun.*`, `freeze.dryRunUtc`,
  `freeze.frozenAtUtc`, `protocol.frozenAtUtc`. No rule, threshold, cohort,
  gate, strata or episode-policy difference. v1 sha absent from store
  manifest, capture manifest, records, universe and append log.
- Store and capture manifests both embed protocol sha `41e92e5d…`, rules sha
  `11f4fd7f…`, `frozenAtUtc=2026-12-30T22:06:57Z`, status frozen, version 1.
  `capture-manifest.protocolSha256` and `capture-manifest.protocol.sha256`
  agree; `store/manifest.json` protocol block agrees; 96/96 records carry
  `manifestSha256 = 26d7caff…` = canonical store manifest sha.
- Freeze ordering relative to publication: `frozenAtUtc` 22:06:57Z <
  `earliest/only H24 actualIssueUtc` 23:01:03Z; `freeze-ordering.json`
  (`frozenBeforeFirstPublication=true`) matches my own recomputation from
  store/capture-manifest. Only one append event (`atUtc=23:01:03Z`,
  `requested=96`, `appended=96`), one staging file, one slot in
  `capture-manifest.slots`.
- Protocol has `firstEligibleSlotUtc=2026-12-30T20:00:00Z` and
  `freeze.firstEligiblePublicationUtc=null`. Note this slot predates the freeze
  by ~2 h; see §5 D1.

### Frozen rule checklist (all present and matching the brief)

- H24 definition = origin-known tipoff − 24 h; common input origin must be
  within ±30 min of that slot (`commonOriginToleranceMinutes=30`); actual
  publication within ±30 min of the slot (`publicationToleranceMinutes=30`);
  actual publication before final tipoff (`requirePublicationBeforeFinalTipoff`) and
  before origin-known tipoff; `lateIssuance=true` excluded as
  `excluded_late_issuance`.
- Latest common eligible origin: `latestCommonEligibleOrigin` selects latest
  `scheduledOriginUtc` where every primary arm has a structurally eligible
  record, latest eligible revision per arm (`actualIssueUtc`, then
  `forecastRevision`, then content). Implemented in `select_h24`.
- Exclusion of revised game identity (`scheduleIdentity=revised`, final
  verified tipoff differs > 30 min, target date differs) and unverified tipoff
  from the primary cohort, with distinct reasons; secondary H3/H48 windows kept
  outside H24 primary aggregates.
- Headline minimum 500 distinct verified played outcomes over 8 ISO weeks;
  focal minima 20/2 (`debut`, `firstAppearances`, descriptive) and 50/4
  (`injuryReturn`, `sustainedExpansion`, `sustainedContraction`); subgroup
  50/4; small cohorts descriptive.
- Primary metric: FPTS CRPS relative improvement ≥ 1.0% **and** paired 95%
  week-block bootstrap upper bound < 0 (2,000 reps, seed 20261220; ISO week
  block; player-cluster sensitivity reported, not a gate). Negative difference
  = candidate better; sign verified in `prospective_eval._contrast`
  (left=candidate, right=control; `relativeFptsCrpsPct = 100*(cand−base)/base`;
  `pretip_grade` negates it to a positive improvement).
- Minutes median MAE relative deterioration ≤ 0.5%; mean strict-threshold
  Brier deterioration ≤ +0.001 absolute; coverage error ≤ 2 pp worse than
  baseline for 50%/80% FPTS and minutes (widths reported); usable coverage
  ≥ 90% overall and ≥ baseline in focal cohorts with adequate sample.
- Strict Brier: thresholds `(10.6, 16.5, 19.95, 22.35)`, strict `FPTS > t`.
  Verified in `prospective_eval.fpts_flat_metrics` (`draws > threshold`,
  `actual > threshold`) and independently via the strict-tie test arithmetic
  (candidate 11.0 vs actual 10.6 → meanBrier 0.125, not 0).
- Stop date `2027-04-11`; regular-season only (`002…` 10-digit NBA game id);
  season 2027; `firstEligibleSlotUtc` study start; diagnostic/fixture
  provenance can never qualify release; `activationAllowed=false` always.
- Episode rule: module `model.episode_grade`; `EpisodePolicy` fields match the
  I.2 definitions and recommendation (`minutes_forecast_trigger=3.0`,
  `minutes_realized_cutoff=4.0`, `sustained_minutes_delta=4.0`,
  `opportunity_* 2.0`, `sustained_opportunity_multiplier=1.15`,
  `followup_window=5`, `min_followup_observed=3`,
  `followup_requires_authoritative=false`, `horizon_mode=first_targets`,
  `max_targets=5`, `primary_lead_offset_days=1`, `fpts_sustain_min_delta=null`);
  `trigger_known_rule="timestamp"` is explicitly frozen (I.2 default `auto`
  uses the timestamp rule when timestamps are present; the frozen rule is
  stricter: requires both timestamps, `origin >= triggerKnownAt`). Original
  25% false-breakout gate carried forward as failed for all arms; endpoint
  descriptive; suggested consistency gate (≥50 evaluable alerts, ≥50 sustained
  episodes, false-alert ≤25%, missed not worse than baseline) matches I.2's
  recommendation. `_episode_policy` passes protocol policy directly to
  `EpisodePolicy`; no unknown fields.

## 4. Independent verification — capture store, records and producer

All checks read-only on `data/eval/prospective-2027/capture/`.

- `pc.validate_store('data/eval/prospective-2027/capture/store')`:
  `recordCount=96`, `distinctRowKeys=96`, `armCounts={released_baseline:48,
  recent_workload:48}`, `statusCounts={fallback:47, abstained:1, issued:48}`,
  `manifestSha256=26d7caffbcb06850fd99e955c288c251a2e0229b3390ac2f9ec3410cfa84eb4f`,
  `recordsSha256=5ec4d12101001e192841dac051d5b31ec614750efa5c97f549a04c9cc5e69d03`.
- File hashes (live, re-checked 04:29Z): store manifest `3eff6ebd…` (canonical
  `26d7caff…`), records `5ec4d121…`, universe `0fb1cb67…`, capture manifest
  `ede0cc5a…`, staging `69f9703b…`, append log `795b5a5e…`, protocol
  `41e92e5d…`. Main DB `ce5e85d2…`; private snapshot copy `a5ec3230…`
  (pinned in store manifest `sourceHashes.database`, every record's
  `consumedEvidence.databaseSha256`, and capture-manifest slot `source`).
  Evidence copies in `part-1-task-3/first-pair/` are byte-identical to the
  live store manifest, records, append log, universe, capture manifest and
  staging; `SHA256SUMS.txt` checks OK.
- 48 distinct cases (game `0022600482`, target 2026-12-31, origin slot
  `H24@2026-12-30T23:00:00Z`), 96 rows, all 48 cases have both arms; 95
  result-bearing rows with `drawIds = [0..319]` exactly, 1 abstained row with
  no result/fallback. All 96 `contentSha256` equal
  `pc.forecast_content_sha256(record)`; all `manifestSha256` equal canonical
  store manifest; all `forecastRevision=1`; `diagnostic=false` and
  `provenance.kind="serving"` for all 96; `lateIssuance` absent (false) on all.
- Status semantics: candidate 48 issued, reason null; baseline 47 fallback +
  1 abstained (`1627732`, `abstained_no_personal_history`, no result). All 47
  fallback rows carry `fallback={source:"released_production_comparator",
  reason:"DISCIPLINE_PARTIALLY_VERIFIED", version:"quarter-role-closing-6"}`
  and 320 draws. Baseline calibration on all 48: `applied=true`,
  `version=quarter-role-closing-5`,
  `artifactKey=validation:37f110a6426b573b:quarter-role-closing-5`,
  `fitCutoffUtc=2026-12-15T00:00:00Z`,
  `source=historical_released_artifact_reference`,
  `classification=historically_reconstructable_reference`,
  `historicalReference=true`, `diagnosticOnly=false`, 8 approximation labels
  (incl. `UNCALIBRATED_FALLBACK_MISSING_ARTIFACT`,
  `HISTORICAL_RELEASE_ARTIFACT_REFERENCE`,
  `HISTORICAL_ARTIFACT_MODEL_VERSION_MISMATCH:quarter-role-closing-5`).
  Candidate calibration on all 48: `applied=false`,
  `reason="pinned Task 2 artifact, uncalibrated"`, `priorPoolBlock="diagnostic"`,
  `priorPoolSha256=2392b9ed…`, `tuningSha256=acd01da5…`, `refit=false`,
  `priorFitCutoffUtc=2026-12-09T12:00:00Z`. Zero-history debut `1627732`:
  candidate issued from retained prior donor fallback (`fallbackUsed=true`,
  `rowsUsed=0`, `mHat=22.1718`, `sigma=11.1803`); baseline abstains. ✓
- Timings/cutoffs: all rows `actualIssueUtc=2026-12-30T23:01:03Z` (+1.05 min
  after origin, within ±30 min; before origin-known tipoff
  2026-12-31T23:00:00Z); `verifiedTipoffUtc` = origin + 24 h; baseline
  `fitCutoffUtc=2026-12-30T00:00:00Z`, candidate
  `fitCutoffUtc=2026-12-09T12:00:00Z`; both < scheduled origin (and ≤ actual
  issue); `consumedSourceCutoffUtc=2026-12-30T14:16:42Z` ≤ origin. Publication
  metadata (`beforeVerifiedTipoff`, `withinPublicationWindow`, monotonic
  elapsed 62.75 s, wall start/end) logged in `consumedEvidence.publication`.
- No target final/outcome evidence in forecast inputs: raw store scan finds no
  `dbfinal-`, `lbl-`, `finalEvidence`, `verified_played`, `boxScore`,
  `outcomeState`, `final_game_coverage` tokens; `evidenceIds` prefixes are only
  `schedule:`, `snapshot:`, `injury-replay:`, `scoring:`, `artifact:`; 0
  findings from `check_no_label_leakage` (2,591 tokens checked). The pinned
  14:16Z DB has 0 verified finals for 2026-12-31 (latest verified-complete date
  2026-12-29; games 482–485 are `scheduled`), and both code paths use strict
  origin evidence with `_played_rows(..., target_day)` / target-day exclusion;
  the dedicated test injects a target-date final and a late same-date row into
  a private DB copy and confirms both arms' predictions are byte-identical to
  the clean copy.
- Resume/idempotence: copied the full live capture root to
  `/tmp/review-i3i4-resume/capture` and ran
  `resume --origin 2026-12-30T23:00:00Z --slot H24 --capture-root <copy>
  --db <private copy>` → `action="replayed"`, `replayed=96`, `appended=0`,
  `ok=true`; records/manifest/capture-manifest hashes identical before/after;
  `diff -r` against live root shows no differences. Live store not mutated.
- Tests: `model.test_pretip_capture` → **Ran 16 tests in 197.536s — OK**
  (includes 10 mechanics + 6 integration tests: eligible pair, debut baseline
  abstention, official Doubtful/Out zero both arms, revised tipoff, post-tip
  issuance, duplicate replay, conflicting duplicate rejection, interruption
  before publication + staging recovery, main-DB read-only proof, no target
  final in inputs). `model.test_pretip_grade` → **Ran 26 tests in 0.408s — OK**
  (protocol freeze/rules hash, denominators, coverage, matched/standalone,
  episode+sustained, gate/comparator, replay idempotency, strict ties, DNP vs
  pending vs missing, candidate-only debut, official zero, H24 window/late/
  secondary/stop, latest common origin, revised identity/unverified tipoff/
  pending, corrected-final regrade, invalid comparator/diagnostic arm,
  pre-final pending, leakage, as-of ingestion, freeze flow).
- Producer code: both arms share the canonical case, Task 2 case-seed rule,
  scoring revision, origin strict evidence and the official Doubtful/Out rule
  (out/doubtful → both arms `official_status_zero`, 320 zero draws; ambiguity
  alone never triggers). Baseline uses `ReleasedProductionComparatorProvider`
  + `production_forecast`; candidate uses pinned `build_recent_profile` +
  `simulate_profile` with no prospective refit. Both open the DB read-only.

## 5. Independent verification — grader, first-pair grade, patches and findings

### 5.1 First-pair grade (live store, stored final grade)

`data/eval/prospective-2027/grading/grades/grade-d0dd6f6d3bf03bd3/`
(scorecard/manifest/episode-summary byte-identical to
`part-1-task-4/first-pair/` evidence):

- `gradeKey=grade-d0dd6f6d3bf03bd3`; `contentSha256=9c02dd89e11f9b76d2073e4e0b53cdb877a2114abf707431ed362104141e9945`,
  independently recomputed as `sha256(canonical(scorecard) minus
  generatedAtUtc/contentSha256)` ✓. Grader source `5a38873b…`; protocol sha
  `41e92e5d…`, rules `11f4fd7f…`, frozen 22:06:57Z; label package
  `lbl-53f1c103da8754a4` (`labelsSha256=3d77bdce…`, 867 labels).
- Labels: 48 pending targets + 819 follow-up player-games; outcome states
  `{pending:48, verified_played:471, verified_dnp:117, unverified:231}`. All 48
  target labels: `pending`, `reason=pending_final`, null minutes/box/fpts,
  `verifiedTipoffUtc=null`, `scheduleIdentity=original`,
  `knownFrom=2026-12-30T14:16:42Z`. Verified-finial ingestion is read-only
  (`file:...?mode=ro`, `PRAGMA query_only=ON`); labels come from the A17a
  `result_evidence.classify_result` classifier plus canonical box validation
  and exact rescoring, with as-of revision tables and knownFrom from evidence
  timestamps only.
- Cohort: full = primary = 48 distinct outcomes, 1 ISO week (`2026-W53`), 1
  game; excluded 0, outside cohort 0, secondary 0, no superseded origins, 96
  records, 0 ineligible records.
- Coverage (full = primary): baseline `fallback 47 + abstained 1` → covered
  **47/48 = 0.9791667 (97.92%)**, usable 47, release-eligible covered 47,
  absence `abstained_no_personal_history:1`, fallback
  `DISCIPLINE_PARTIALLY_VERIFIED:47`; candidate `issued 48` → covered
  **48/48 = 1.0 (100%)**, usable/release-eligible 48; 0 official zero, 0
  diagnostic, 0 error, 0 missing, 0 excluded. Matches the brief exactly.
- Matched: 0 pairs, 0 release pairs, standalone 0, arm metrics empty; official
  zero policy table empty; player-cluster sensitivity unavailable (no pairs).
- Comparator/gates: `comparator.valid=null`,
  `reasons=["no_verified_played_outcomes_yet"]`,
  `candidateReasons=["no_candidate_usable_forecasts_on_verified_played_cases"]`,
  `verifiedPlayedCases=0`; `releaseConclusion="pending_no_verified_played_outcomes"`,
  `releaseEligible=false`, `activationAllowed=false`; `usableCoverageOverall:
  pass`; focal cohorts inconclusive (below minima); headline minimum,
  CRPS, Brier, minutes, coverage and valid-comparator checks pending;
  `failedChecks=[]`; `pendingChecks` lists the seven expected checks.
- Episode endpoint (P1-fixed, descriptive): 31 origin-known episodes
  (`overtimeTrigger 26`, `roleExpansion 3`, `roleContraction 1`,
  `oneGameSpike 1`) → 31 I.2 episode targets (one per episode, the 12/31 case),
  62 episode×arm roster rows, **13 fired alerts** (baseline 8 = 7 overtime + 1
  role-expansion; candidate 5 = all overtime), 49 `no_alert`; all 31 follow-ups
  censored (`followupObservedDistribution {"0":31}`; `pendingSkipped=31`), so
  false-alert/missed-change rates are not evaluable; `status="ok"`, role
  secondary/descriptive. Independently tallied from `episode-summary.json`
  `byBlock`.
- Strata match the report: `roleExpansion 19`, `roleContraction 5`,
  `overtimeTrigger 38`, `oneGameSpike 4`, `stableRole 24`,
  `debutOrNoPriorPlayed 1`, `debut 0`, `firstAppearances 0`, `injuryReturn 0`,
  `hotShootingTrigger 0`, `teammateAbsenceOpening 0` (all pending, 0 played).
- Leakage: `checked=true`, `findings=[]`, `tokensChecked=2591`.
- Replay evidence: `first-pair/replay/grade-command.json` (`replayed=true`,
  same `gradeKey`, `contentSha256=9c02dd89…`), `ingest-labels.json`
  (`replayed=true`, same `lbl-53f1…`, `labelsSha256=3d77bdce…`).

### 5.2 Independent regrade from the current live store + DB into /tmp

- Fresh `ingest-labels` + `grade` into `/tmp/review-i3i4-grade` from the live
  store, capture-manifest, universe and read-only main DB:
  - `ingest-labels`: `labelRevisionKey=lbl-53f1c103da8754a4`, `labelCount=867`,
    `outcomeStates={pending:48, unverified:231, verified_dnp:117,
    verified_played:471}`, `labelsSha256=3d77bdce…` (same content as stored),
    `dbAsOfUtc=2026-12-31T03:35:51Z`.
  - `grade`: `gradeKey=grade-d0dd6f6d3bf03bd3` (same), **48 pending**, matched
    0, release pairs 0, `comparator.valid=null`,
    `releaseConclusion=pending_no_verified_played_outcomes`,
    `activationAllowed=false` → **the current DB state still yields the same
    valid pending result** (no 12/31 finals have arrived; latest
    verified-complete date remains 2026-12-29).
  - Re-running `grade` in the same `/tmp` root: `replayed=true`, identical
    bytes/content hash (`71b2ccb4…`); re-running `ingest-labels`:
    `replayed=true`, same package. Replay within a root is idempotent.
- Content-hash portability caveat (D4): the fresh /tmp scorecard differs from
  the stored scorecard only in `generatedAtUtc`, `contentSha256`,
  `inputs.labels.directory` (`/tmp/...` vs the live absolute label directory)
  and `inputs.labels.manifestSha256` (the freshly-ingested label manifest
  includes `packageDir`, `generatedAtUtc`, `dbAsOfUtc` and the ingesting
  grader's `sourceHashes`, plus the fresh package's wall-clock fields). A
  second fresh run pinned to the live label package via `--labels-dir
  data/eval/.../lbl-53f1c103da8754a4` differed from stored only in
  `inputs.labels.directory` (relative vs stored absolute path),
  `generatedAtUtc` and `contentSha256`; all cohort/coverage/matched/strata/
  episodes/gates/leakage/study sections were identical. Therefore
  `9c02dd89…` is reproducible only with the same grading root/path
  representation and label package; the report's "regrade replay identical
  bytes" holds for replay in place, not across output roots. Not a correctness
  defect (gradeKey is root-independent and stable), but the content hash should
  not be used as a portable cross-root fingerprint; pinning `--labels-dir` as
  an absolute path would reproduce `9c02dd89…` (all other content fields
  verified equal).

### 5.3 Post-freeze patches P1–P3 (grader-only; verified)

- Frozen protocol bytes/rules unchanged: `protocol.json` `41e92e5d…`, rules
  `11f4fd7f…`, manifest `57c2f70c…`; capture store/capture-manifest/universe
  hashes unchanged (`3eff6ebd…`, `5ec4d121…`, `ede0cc5a…`, `0fb1cb67…`);
  staging unchanged.
- Frozen `artifacts.sourceHashes` pin freeze-time `model/pretip_grade.py`
  `554959f0…` and `tests/test_pretip_grade.py` `413ac4d1…`; current files are
  `5a38873b…` and `4fc7d45e…`, exactly as documented in
  `post-freeze-patch.md`. My artifact check shows **exactly those two
  mismatches**; `model/prospective_protocol.py` (`74b101ef…`), all contract
  hashes (`episode_grade`, `grading_evidence`, `prospective_contract`,
  `prospective_eval`, `result_evidence`, `scoring_line`) and all fixture hashes
  match pinned values. These are explained, not silent deviations.
- Label content: pre-patch package `lbl-214a606ed543ab77` vs final
  `lbl-53f1…` — same 867 `playerGameKey`s; zero differences in
  `outcomeState`, `reason`, `minutes`, `boxScore`, `fpts`, `targetDate`,
  `verifiedTipoffUtc`, `scheduleRevision`, `scheduleIdentity`,
  `finalEvidenceIds`; only `knownFrom` (867), `revisionId` (867), provenance
  and `contentSha256` changed, exactly as P2 documents.
- Pre-patch grade `grade-82b3612e7d3f091a` vs final: `cohort`, `coverage`,
  `matched`, `strata`, `diagnosticComparators`, `leakage`, `study`, `notes`
  identical; `gates.checks` differ only in
  `episodeEndpoint.observed.alertCount` (62 → 13); `episodes` changed as
  documented (`targetCount 7→31`, `alertCount 62→13`, `alertRosterRows 2`,
  `alertStatusCounts {"alert":13,"no_alert":49}`); `inputs` changed (source
  strings/as-of). This confirms P1–P3 changed no headline/cohort/coverage/
  matched/strata/gate-status result.
- Current tree counts: `pretip_capture` 16 OK; `pretip_grade` 26 OK.

### 5.4 Discrepancies and gaps (specific)

**D1 — Full eligible cohort is capture-conditional; `firstEligibleSlotUtc` predates the freeze (material for the study/continuation).**
The frozen protocol sets `eligibility.fullEligibleCohort` to every distinct
`playerGameKey` H24 outcome from `firstEligibleSlotUtc=2026-12-30T20:00:00Z`
through `stopDate`, "independent of whether an arm forecasts". But the protocol
was frozen at 22:06:57Z, after the 20:00Z and 21:00Z windows had closed, so
those origins could not be captured under the frozen protocol; and the grader
builds the FEC from `capture_inputs["cases"]` (the capture store/universe
only), so uncaptured slots are invisible to `cohort`, `coverage` and
`originCounts`. For the first pair, the scorecard's "full eligible cohort = 48"
counts only the single captured 23:00Z slot (48 cases), while the
protocol-eligible cohort from 20:00Z through the currently closed 02:00Z slot
is: 20:00Z games 478/479/480 = 134 cases (not captured; held for freeze),
21:00Z game 481 = 45 cases (not captured; held for freeze), 23:00Z game 482 =
48 cases captured, 01:00Z games 483/484 = 84 cases (not captured; window closed
01:30Z), 02:00Z game 485 = 43 cases (not captured; window closed 02:30Z) →
**306 of 354 study-eligible cases (through 02:00Z) were never captured**, and
none of those 306 appear in the scorecard's FEC or coverage denominators. The
first-pair coverage rates (47/48, 48/48) are therefore correct **conditional on
the captured universe**, but "full eligible cohort" and "0 outside cohort"
are not the study-level cohort implied by the frozen protocol. The same issue
affects episode targets: `derive_episodes` explicitly only admits an episode
when the player's next team game is a *captured* H24 target, so missed slots
change episode eligibility.
*Recommendation:* before extending collection, create a protocol version (v2)
that sets `firstEligibleSlotUtc` to the first actually captured/resumed slot
(or explicitly defines the FEC as the captured universe and records missed
slots as a declared capture gap), and keep the missed 20:00Z/21:00Z/01:00Z/
02:00Z slots documented as non-captured in the final report. Do not edit the
frozen protocol in place; the first pair remains valid under v1 for its one
captured slot.

**D2 — Baseline fit cutoff advances past the first origin for target dates after 2026-12-31 (material for continuation).**
Protocol `arms.definitions.released_baseline.fitArtifactNote` says "effective
fit cutoff must be strictly before the first origin". For the first pair all
baseline records have `fitCutoffUtc=2026-12-30T00:00:00Z` < first origin
20:00Z, so the first pair satisfies it. A scratch capture of the next future
window (2026-12-31T22:00Z, target 2027-01-01; see §7) produced baseline records
with `fitCutoffUtc=2026-12-31T00:00:00Z` (knownDateBound 2026-12-31), which is
after the first origin 2026-12-30T20:00Z and after the first publication
23:01:03Z. In addition the record's effective fit cutoff overstates the actual
model artifact cutoff: `prefixFits.modelProvenance` shows archived artifacts
with `fitCutoff="2026-12-30"`, `availableAt=2026-12-30T14:16:22Z` (rows through
2026-12-29; the snapshot contains no 2026-12-30 finals), while
`effectiveFitCutoffUtc`/`fitCutoffUtc` claim 2026-12-31T00:00:00Z. The grader
never reads `fitCutoffUtc` in `_calibration_status`, `select_h24` or
`evaluate_gates`, so this is not enforced at all.
*Recommendation:* for any continuation, either (a) fix the baseline fit
identity/cutoff (e.g. keep the prefix-fit cutoff at 2026-12-30T00:00:00Z for
all study origins and state that in a v2 protocol), or (b) make the v2 protocol
say "strictly before each record's origin" and make the producer record the
true artifact data cutoff (`2026-12-30` for the archived artifacts) rather than
the origin's knownDateBound; add a fit-cutoff check to the grader
(`fitCutoffUtc <= min(actualIssue, origin)` and against the study fit floor)
so the rule is not merely prose. This is conservative (no look-ahead; the
snapshot has less data than the declared cutoff), but the provenance claim and
the frozen wording do not match.

**D3 — Report overstates baseline component application (minor factual).**
The I.3 report says "role/matchup/closing applied". Live first-pair baseline
records: `closingStatus` = applied 42/48, **unavailable 6/48** (incl. abstained
debut `1627732`, plus `1629610`, `1641815`, `1642284`, `1642951`, `203967`);
`roleStatus` = applied 47/48, `unavailable_no_valid_minutes` 1/48 (the abstained
debut); `matchupStatus` applied 48/48. `fitComponents.closing` agrees
(42/48 applied). The scratch 22:00Z capture has `closing` applied 35/44,
unavailable 9/44, and one `GAME_TOTALS_FALLBACK` (player `1641736`) where the
first pair had 0. These are provider fallbacks and all fallback rows remain
protocol-eligible (fallbackEligible=true; calibration provenance remains
`historically_reconstructable_reference`, `diagnosticOnly=false`), but the
report/handoff should disclose component fallback rates rather than say
closing/role applied. Not disqualifying for the first pair.

**D4 — Scorecard content hash is root/label-package dependent (minor reproducibility).**
See §5.2. `contentSha256` hashes `inputs.labels.directory` and
`inputs.labels.manifestSha256`; the label manifest contains `packageDir`,
wall-clock `generatedAtUtc`/`dbAsOfUtc` and ingesting-grader `sourceHashes`.
Replay in the same root is byte-identical (`replayed=true`), and `gradeKey` is
stable across roots (it does not hash those fields), but a fresh ingest+grade
in another root yields the same `gradeKey` and identical substantive sections
with a different `contentSha256` (`71b2ccb4…`; pinned-label run `bde68c09…` vs
stored `9c02dd89…`). Document this; use `gradeKey` + pinned label dir (and
absolute path if the exact content hash is needed) for cross-root reproduction.

**D5 — Freeze-time dry-run output is stale relative to the current tree (minor docs).**
`protocol.json` / `manifest.json` record dry-run `gradeKey=grade-a3c8aefbf67eb588`,
`scorecardSha256=64f222cc…`, and `commands.md` §1 prints those. That was the
freeze-time (pre-P1) run: its scorecard had `targetCount=7` (raw case targets),
`alertCount=2` equal to roster rows, no `alertRosterRows`/`alertStatusCounts`.
Re-running the documented command now yields `gradeKey=grade-bffd7cb1b3ede593`,
`contentSha256=7274cf44…` (P1-P3: episode target wiring, unified `lbl-` key,
grader source in grade key) with `targetCount=1`, `alertCount=2`,
`alertRosterRows=2`, `alertStatusCounts={"alert":2}`; all non-episode sections
(cohort/coverage/matched/strata/diagnosticComparators/leakage/study/gates) are
identical to the recorded dry-run, and `releaseConclusion=invalid_comparator`
remains correct for fixture provenance. Report §4 mixes the freeze-time hash
with the post-P1 episode outcome; annotate the historical dry-run vs current
repro. Also `commands.md` §1 omits `--allow-draft` although the freeze
manifest's recorded command includes it; the command still exits 0 without it.

**D6 — Leakage findings are reported but not gated (minor grader gap).**
`check_no_label_leakage` is called in `run_grade` and written to
`scorecard["leakage"]`, but `evaluate_gates` never receives it, and no gate
fails on `findings` non-empty. The leakage test passes partly because one
case is far below the headline minimum (`releaseEligible=false` for sample
reasons), not because leakage blocks release; a ≥500-outcome/8-week store with
a valid comparator, all gates passing and non-empty leakage findings could
return `candidate_passes_gates_reviewer_decision` / `releaseEligible=true`
with leakage reported. The live store is clean (0 findings/2,591 tokens), so
the first-pair grade is unaffected. Add leakage as a hard gate (and/or
`invalid_comparator`-style failure) in the next grader/protocol revision.

**D7 — Runbook upcoming-slot table is inaccurate after 2026-12-31T01:00Z (minor docs).**
`part-1-task-3/runbook-addendum.md` lists `2027-01-01T18:00:00Z → 0022600487`;
per the pinned schedule, game `0022600487` tips `2027-01-02T00:30:00Z` →
H24 origin `2027-01-01T00:30:00Z`; game `0022600486` (target 2027-01-01) has
origin **2026-12-31T22:00:00Z**; game `0022600492` is at 2027-01-01T18:00Z
(target 2027-01-02). The 01:00Z/02:00Z rows are no longer "next eligible"
(§7).

**D8 — Stale shared-module hashes in docs (minor).**
`part-1-task-3` report table lists `model/prospective_contract.py` as
`c43af0bd…` ("unedited"); actual working-tree hash is `9e6c1046…` (which is
what `coordinator/contract.md` and the frozen protocol pin). `contract.md`
lists `model/prospective_eval.py` as `a363eb8d…`; actual and protocol-pinned
hash is `dd835ed3…`. Other contract.md fixture hashes
(`d6543bb9…`/`e42e00d2…`/`b5de9178…`) match the current fixtures. These are
documentation drift only; the frozen protocol pins the actual working-tree
hashes.

## 6. Final-state integrity (04:29Z)

| Artifact | SHA-256 (unchanged since publication) |
| --- | --- |
| protocol `protocol.json` | `41e92e5db1c17bbb05c3927880f9fcfb03ddf5005304593e969b6802645110cf` |
| protocol `manifest.json` | `57c2f70c40430aec552afd91d40785893e80eb47ecce6208ad1239ad924382e6` |
| store `manifest.json` | `3eff6ebdb07922a80a9c1d5b3844784b2e1f4b17c600f189a204e9f7d4786e69` (canonical `26d7caff…`) |
| store `forecast-records.jsonl` | `5ec4d12101001e192841dac051d5b31ec614750efa5c97f549a04c9cc5e69d03` |
| `universe.jsonl` | `0fb1cb67e8cbccab3c156422d37d7e6457803d95b0cf5bbbb65de342eeef28ab` |
| `capture-manifest.json` | `ede0cc5a8b614cadde7bbf4ba6716ab00d251b11d16d0415c2a170c024b48fc5` |
| staging `H24_20261230T230000Z.json.gz` | `69f9703b66378ca891bbf6fb1c5c36b300d5eaca5fe29eb3579f184df4b6d187` |
| main DB | `ce5e85d255fc4dfaae1534aa696c6cf68f0dcd38e9a3e9968400148cef70d769` |
| private snapshot DB | `a5ec3230248fe7f015d77e5be6e26f330c5783b55133f78a65bda59895e01a28` |

Live grading root unchanged: `grades/` still has the four historical grades
with `latest.json` → `grade-d0dd6f6d3bf03bd3`; `final-labels/` still has the
three packages with `current.json` → `lbl-53f1…`. The only files this review
created are `/tmp/review-i3i4-*` scratch and this report.

## 7. First-pair status and ready-to-run continuation plan

### 7.1 First-pair status

Valid first capture under the frozen protocol (v2, frozen 22:06:57Z; first
eligible H24 publication 23:01:03Z, game `0022600482`, 48 cases/96 rows).
Coverage-only grade (`grade-d0dd6f6d3bf03bd3`): all 48 outcomes pending;
0 matched pairs; `comparator.valid=null`;
`releaseConclusion=pending_no_verified_played_outcomes`; `releaseEligible=false`;
`activationAllowed=false`; usable coverage pass (baseline 97.92%, candidate
100%); episode endpoint descriptive (31 episodes, 31 targets, 13 fired alerts,
all follow-ups censored). No release claim is possible or made; baseline
calibration is `historically_reconstructable_reference` (production-equivalent,
non-diagnostic) and candidate is a pinned uncalibrated Task 2 reference, as
declared.

### 7.2 Missed and next windows (from pinned `sched-2026-310cc487147829e0`)

As of 2026-12-31T04:29Z:

| H24 origin (UTC) | Games | Target date | Status |
| --- | --- | --- | --- |
| 2026-12-30T18:00Z | 477 | 2026-12-31 | Outside study start (before `firstEligibleSlotUtc=20:00Z`); not captured. |
| 2026-12-30T20:00Z | 478/479/480 (134 cases) | 2026-12-31 | Window closed; held for freeze; not captured; cannot be retro-published. |
| 2026-12-30T21:00Z | 481 (45 cases) | 2026-12-31 | Window closed; held for freeze; not captured; cannot be retro-published. |
| 2026-12-30T23:00Z | 482 (48 cases) | 2026-12-31 | **CAPTURED 23:01:03Z** (only publication). |
| 2026-12-31T01:00Z | 483/484 (84 cases) | 2026-12-31 | **Missed**: window closed 01:30Z; store has 0 rows (preflight 168 rows missing). |
| 2026-12-31T02:00Z | 485 (43 cases) | 2026-12-31 | **Missed**: window closed 02:30Z; store has 0 rows (preflight 86 rows missing). |
| **2026-12-31T22:00Z** | **486 (44 cases)** | **2027-01-01** | **Next eligible window** (~17.5 h from review time). |
| 2027-01-01T00:30Z | 487/488 | 2027-01-01 | Next after 22:00Z. |
| 2027-01-01T01:00Z | 489 | 2027-01-01 | Next. |
| 2027-01-01T01:30Z | 490 | 2027-01-01 | Next. |
| 2027-01-01T02:30Z | 491 | 2027-01-01 | Next. |
| 2027-01-01T18:00Z | 492 | 2027-01-02 | Next day. |

The 01:00Z/02:00Z slots from the lead's/runbook's "next" list are already in
the past and cannot be added to the primary H24 cohort: publishing now would be
outside the ±30 min window and, after tipoff (`2027-01-01T01:00Z`/`02:00Z`),
would set `lateIssuance=true`, which the grader excludes from primary H24
coverage/matched performance. Do not retro-publish them; record them as missed.

### 7.3 Mechanically ready for 2026-12-31T22:00Z under the current frozen protocol/store/snapshot

Read-only preflight for 22:00Z (`--db private copy`): `ok=true`, `errors=[]`,
games `0022600486`, 44 eligible cases / 88 expected rows, 0 existing rows,
`knownDateBound=2026-12-31`, `observedSourceCutoffUtc=2026-12-30T14:16:42Z`,
`databasePinned=true`, `protocolMatches=true`, `readOnlyProof.ok=true`,
`withinWindow=false` (opens 22:00Z), ~20.7 GB free. I also ran a **scratch**
capture into `/tmp/review-i3i4-future-capture` (outside live root,
`--allow-outside-window --now 2026-12-31T04:05:00Z`, private DB read-only,
frozen protocol file; no live store/DB touched):
- `action="published"`, 88 appended, 44 cases, `actualIssueUtc=2026-12-31T04:05:00Z`,
  `lateIssuance=false`, elapsed 55.0 s, protocol sha `41e92e5d…`, DB sha
  `a5ec3230…`, consumed cutoff `2026-12-30T14:16:42Z`, target date 2027-01-01,
  tipoff `2027-01-01T22:00:00Z`;
- baseline 43 fallback (`42 DISCIPLINE_PARTIALLY_VERIFIED` +
  `1 GAME_TOTALS_FALLBACK`) + 1 abstained (`1643519`, no personal history),
  closing 35 applied / 9 unavailable; candidate 44 issued, 0 abstained;
- baseline `fitCutoffUtc=2026-12-31T00:00:00Z` (see D2),
  candidate `2026-12-09T12:00:00Z`; all `knownFrom`/source cutoffs honest.

So the next window **can** be captured with the existing frozen protocol, the
pinned 14:16Z snapshot and the existing store; capture will append a second
slot (`H24@2026-12-31T22:00:00Z`) to the immutable store, and the next grade
will add those cases to the capture-based FEC. Before doing so, decide D1/D2
(and ideally D6) — see §7.5.

Command for the 22:00Z window (run at/after 22:00:00Z, from project root,
same as the first pair):

```sh
export PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1
PY=model/.venv/bin/python
# read-only preflight (optional, ~45 s)
$PY -m model.pretip_capture preflight --origin 2026-12-31T22:00:00Z --slot H24 \
  --db data/eval/prospective-2027/working/pretip-20261230T1400Z.sqlite3
# capture (real wall clock; takes ~60-90 s; publishes ~+1-2 min after origin)
$PY -m model.pretip_capture capture --origin 2026-12-31T22:00:00Z --slot H24 \
  --db data/eval/prospective-2027/working/pretip-20261230T1400Z.sqlite3 \
  --json-out implementation/prospective-2027/part-1-task-3/first-pair/capture-report-22z.json
# replay/idempotence check (read-only; 96 -> 184 rows)
$PY -m model.pretip_capture resume --origin 2026-12-31T22:00:00Z --slot H24
```

(Scratch `/tmp` testing-only variant adds `--capture-root <tmp>` and, only
outside the live root, `--allow-outside-window --now <UTC>`; do not use those
on the live root.)

### 7.4 Regrade plan when verified 12/31 finals land

Current DB (main `ce5e85d2…`, snapshot as of 14:16Z Dec 30) has **no verified
finals for game 482 or any 12/31 game**; latest verified-complete game date is
2026-12-29. Regrading now only reproduces the pending grade (verified in
§5.2). When a DB snapshot contains verified finals for `0022600482`:

```sh
export PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1
PY=model/.venv/bin/python
DB=<consistent-snapshot-with-verified-12-31-finals.sqlite3>
AS_OF=2027-01-01T12:00:00Z    # or a cutoff after the verified finals were known
# 1. ingest labels from the verified DB (read-only; new lbl-... package)
$PY -m model.pretip_grade ingest-labels \
  --store data/eval/prospective-2027/capture/store \
  --universe data/eval/prospective-2027/capture/universe.jsonl \
  --capture-manifest data/eval/prospective-2027/capture/capture-manifest.json \
  --db "$DB" --as-of "$AS_OF" \
  --protocol implementation/prospective-2027/protocol/protocol.json
# 2. grade against the pinned label package (deterministic content)
$PY -m model.pretip_grade grade \
  --store data/eval/prospective-2027/capture/store \
  --universe data/eval/prospective-2027/capture/universe.jsonl \
  --capture-manifest data/eval/prospective-2027/capture/capture-manifest.json \
  --db "$DB" --as-of "$AS_OF" \
  --labels-dir data/eval/prospective-2027/grading/final-labels/<new-lbl-key> \
  --protocol implementation/prospective-2027/protocol/protocol.json
# 3. verify pointers and replay in place
$PY -m model.pretip_grade show
$PY -m model.pretip_grade show-labels
# repeat steps 1-2: ingest-labels replayed=true, grade replayed=true, same bytes
```

Notes:
- `--as-of` (on both commands; also pass `--labels-dir` to pin the package)
  selects evidence visible at that cutoff. Label content is deterministic for a
  fixed DB state (knownFrom comes from evidence timestamps, not wall clock);
  the label manifest still records `dbAsOfUtc`/`generatedAtUtc` — see D4.
- Expected on an all-verified-played 48/48 outcome set: new label package
  `lbl-…`, new `gradeKey` (old `grade-d0dd…` directory retained), 48
  `verified_played`, matched pairs = **47** (46 baseline fallback + 1 baseline
  abstained on `1627732`; candidate 48 issued; the `1627732` case is
  candidate-only standalone), `comparator.valid=true`, `releaseEligiblePairs=47`,
  `releaseConclusion="pending_headline_minimum"` (47 < 500; 1 ISO week < 8),
  `releaseEligible=false`, `activationAllowed=false`; any verified DNP is
  excluded from accuracy and never zero-filled; official-zero policy table
  remains empty for this store. The headline minimum will not be met until the
  collection spans 500 distinct verified played outcomes over 8 ISO weeks.
- Do not hand-edit label packages, grade directories or the forecast store;
  a later corrected final produces another new revision/package/grade while
  preserving the prior ones. `--as-of` on only one of the two commands is
  workable (fixed DB → same labels) but pinning both is recommended for a
  reproducible cutoff; the runbook example passes it only to `ingest-labels`.

### 7.5 Blockers/decisions for continuing prospective collection

1. **Protocol v2/store version needed for a study-grade multi-week collection.**
   - D1: set `firstEligibleSlotUtc` to the first captured/resumed slot and
     record missed 20:00Z/21:00Z/01:00Z/02:00Z slots explicitly (or define the
     FEC as captured universe); the current scorecard cannot count uncaptured
     cases.
   - D2: pin the baseline fit identity/cutoff for the study (e.g. all origins
     use fit cutoff 2026-12-30T00:00:00Z, whose actual archived prefix
     artifacts are available at 2026-12-30T14:16:22Z) or state a rolling
     per-record cutoff rule and record the true artifact cutoff; add a grader
     fit-cutoff check.
   - D6: add leakage as a hard gate.
   Any change to eligibility/cutoff policy after v1 freeze should be a new
   protocol version with a new manifest/store, keeping v1 and its 23:00Z pair
   immutable.
2. **Fresh DB snapshot required for 500 outcomes / 8 ISO weeks (through
   2027-04-11).** The pinned snapshot is from 2026-12-30T14:16Z; it contains no
   12/30 or 12/31 finals, no durable injury reports for the 12/31 games (0
   official zeros in the first pair), and roster/schedule/injury evidence is
   frozen at that instant. Capture refuses to mix snapshots
   (`_check_db_pinned`: store manifest pins `a5ec3230…`), so extending with a
   fresher snapshot requires a new store root (and, per the snapshot-pinned
   protocol/design, a new protocol/store version). Refresh path:
   `python -m model --db <scratch-copy.sqlite3> refresh --league
   1411448359499075584 --username aetherxt` (add `--reuse-calibration` if
   keeping current calibration); prior rehearsal took ~1,546 s (~26 min) and
   the 12/30 live refresh attempt failed; Sleeper API was reachable, NBA
   archive/CDN returned 403 through the refresh path. Run the refresh on a
   scratch copy, verify verified finals/coverage/dates, then take a consistent
   snapshot and start the v2 store. Without a refresh, continuing on the stale
   snapshot is mechanically possible for near-term slots (proved by the 22:00Z
   scratch capture) but gives stale rosters/injuries, 0 official zeros and
   advancing fit cutoffs — not adequate for the 8-week/500-outcome study.
3. **Missed slots and episode eligibility.** 306 of 354 protocol-eligible
   cases through 02:00Z were not captured; `derive_episodes` only admits
   episodes whose next team game is a captured H24 target, so future episode
   denominators will also be capture-conditional. Document both; consider
   capturing H3/H48 secondary windows only as separate evidence (they stay
   outside H24 primary aggregates).
4. **Operational:** ensure the next capture starts promptly at the origin
   (first-pair issue was +1.05 min; window is ±30 min; a scratch future-origin
   run took ~55 s). Run `preflight` beforehand, keep the private DB read-only,
   and verify `resume` replay after publication. Do not capture a slot at a
   non-slot time on the live root.

## 8. Bottom line

- **Freeze integrity: PASS.** Protocol v2 is frozen at 22:06:57Z, canonical,
  hash-verified (`41e92e5d…`, rules `11f4fd7f…`), embedded consistently in
  store and capture manifests, precedes the only H24 publication (23:01:03Z),
  and v1 was never used or embedded. The frozen rules match the brief
  (H24 ±30 min, latest common origin, pre-tipoff publication, revised/unverified
  exclusions, secondary windows outside primary, 500/8-week and focal minima,
  1% CRPS + paired upper bound < 0, minutes/Brier/coverage tolerances, strict
  Brier, stop date, eligibility, I.2 episode rule).
- **Store/capture: PASS.** 96 records / 48 cases, all hashes and record
  semantics verified; 47 fallback + 1 abstained baseline, 48 issued candidate;
  320 aligned draws; pinned private DB (`a5ec3230…`) used; main DB unchanged
  (`ce5e85d2…`); resume replay idempotent; no target final evidence in inputs;
  16 capture tests pass.
- **Grader/first pair: PASS (coverage-only, pending).** `grade-d0dd6f6d3bf03bd3`,
  content `9c02dd89…` independently recomputed; exact coverage 47/48 (97.92%)
  and 48/48 (100%); all 48 pending; 0 matched; `comparator.valid=null`;
  `pending_no_verified_played_outcomes`; `releaseEligible=false`;
  `activationAllowed=false`; 26 grader tests pass; replay idempotent; P1-P3
  are explained grader-only changes that leave rules, store, label content and
  all headline sections unchanged.
- **Corrections/recommendations (not blocking acceptance of the first pair):**
  D1/D2 protocol-version decisions before extending the study; refresh for a
  fresh snapshot and new protocol/store for multi-week collection; D3 report
  wording on baseline closing/role fallbacks; D4 content-hash portability
  note; D5 stale freeze-time dry-run outputs; D6 leakage gate; D7 runbook slot
  table; D8 stale shared-module hashes.
- **Continuation:** 01:00Z/02:00Z slots are missed; next eligible window is
  **2026-12-31T22:00:00Z**, game `0022600486`, 44 cases / 88 rows, with the
  command in §7.3; first-pair regrade commands in §7.4; study-level blockers
  and refresh note in §7.5.
