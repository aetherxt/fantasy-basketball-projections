# Final provisional predeclaration — Stage 2 pre-capture package

**Status:** finalized provisional predeclaration and serving evidence. A
conditional Stage 2 approval decision, made under the delegated decision
authority below, is recorded at
`implementation/stage2-pre-capture-20261228/stage2-approval-decision-20261228.md`.
**Live capture is not yet authorized until its pre-first-origin conditions are
verified; no scored cases have been collected and no protected outcomes have
been opened.**

- **Decision authority:** reviewer direction in `plan/tasks.md` (2026-12-28
  handoff) plus the execution-agent decisions documented in
  [stage2-provisional-protocol-decisions-20261228.md](stage2-provisional-protocol-decisions-20261228.md),
  made under the user's instruction to make and document decisions for the
  remainder of the goal.
- **Code baseline:** commit
  `edc16cff5eeeec8107aa42cfc078ed216e134335` (Stage 2 serving package,
  candidate bundles, ledgers and scripts). This document records the code
  baseline; later commits may add only approval metadata or explicit protocol
  amendments. Amendment 1 in §8 records the later implementation commit used
  for live capture; the candidate line-up, artifacts, windows, thresholds and
  gates are unchanged.
- **Stage 2 package:** [stage2-pre-capture-report.md](stage2-pre-capture-20261228/stage2-pre-capture-report.md)
  and `implementation/stage2-pre-capture-20261228/`.
- **Status snapshot:** [evaluation-status-20261227.md](evaluation-status-20261227.md).

## 1. Objective and activation status

This is a **provisional blind comparison**. The authoritative developmental
intersection remains 0 cases; the development gate is unmet and **activation is
impossible** from this provisional run. The default remains the released
`quarter-role-closing-6` model. No candidate is active, and no serving,
scoring, Doubtful/Out, Lock-In or retention rule changes are authorized.

## 2. Windows and deadlines

| Block | Window | Minimum | Notes |
|---|---|---:|---|
| Confirmation | `2027-01-04T00:00Z..2027-01-31T23:59:59Z` | >=200 distinct matched played outcomes over >=4 ISO weeks | Includes the first H24 capture at 2027-01-04T00:00Z for the earliest 2027-01-04 game tipoff |
| Holdout | `2027-02-01..2027-03-31` | >=200 outcomes over >=4 ISO weeks | Holdout forecasts captured on schedule; outcomes remain sealed until confirmation passes |

The first H24 capture requires the pre-first-origin conditions in the Stage 2
approval decision to be verified, including a working origin-known source
adapter and a recorded final live-capture start confirmation, before
`2027-01-04T00:00:00Z`. If these are not ready, this window is withdrawn and a
new future window is proposed and frozen with sufficient room. The original
`2026-12-16..2027-01-03` period is excluded from this challenger comparison
because no frozen side-by-side captures exist.

## 3. Frozen lineup

- **Released comparator:** `quarter-role-closing-6`, ordinary
  production-equivalent path (A03b provider for capture; independently verified
  against direct `production_forecast` at the fresh origin).
- **Direct:** `direct_gbdt_score_quantile` / `part2-task2-direct-quantile-2`,
  fold-6 artifact plus fold-6 earlier-block PIT calibration, score-only, 320
  draws.
- **Forest:** `forest_historical_box_score_simulator` /
  `part2-task3-forest-weighted-box-lines-2`, fold-6 artifact, coherent 16-field
  box lines and aligned minutes, 320 draws.
- **Lead challenger:** **forest**. Composed is excluded from the Stage 2 live
  lineup because no frozen compatible serving bundle is available; direct and
  forest serving calls passed verification. The coherent-box mixture and other
  blends remain retrospective diagnostics and are excluded because their
  frozen capture path/gate representation is not ready.
- Any later addition requires a documented freeze amendment and a new package
  verification.

Exact artifact/calibration hashes, bundle paths and the consumed-evidence ledger:
[stage2/pre-capture report](stage2-pre-capture-20261228/stage2-pre-capture-report.md),
`implementation/stage2-pre-capture-20261228/candidate-freeze-manifest.json`, and
`implementation/stage2-consumed-evidence-ledger-20261228.json`.

## 4. Case universe, origin and sources

- **Identity:** `caseId = origin|targetDate|playerId|gameId` (`replay_origin.case_id`),
  `outcomeId = targetDate|gameId|playerId`, scoring version
  `37f110a6426b573b`, unique `(outcomeId, origin)`.
- **Population:** all players in the canonical player mapping with an
  origin-known team assignment and a scheduled NBA regular-season game at the
  origin. The user's Sleeper roster is reported separately. Two-way players on
  origin-known NBA rosters are included; G-League-only and no-team players are
  excluded with reasons. Suspended/inactive/Out/Doubtful players remain in the
  requested universe and are classified by status.
- **Games:** regular-season games only, using the origin-known official schedule
  revision. Pre-origin postponed games are not opportunities. After-capture
  postponements/reschedules preserve the capture and are graded only under the
  canonical final game identity with final tipoff after publication; otherwise
  they are excluded with reason.
- **Horizon:** **H24 only**, target 24 hours before scheduled tipoff. A primary
  origin requires the shared source snapshot and completed publication within
  ±30 minutes of H24 and before tipoff. H2 is not part of this provisional
  protocol. Captures outside tolerance are recorded with reason and excluded
  from primary metrics.
- **Source rules:** official NBA schedule, finals/box scores, team/roster
  snapshots, official injury-report editions, Sleeper scoring settings, and
  role/closing/calibration artifacts are captured at the origin with retrieval
  time, any supported publication/Last-Modified time, hashes and fields used.
  Later observations are never backdated. Date-only evidence is conservative and
  labelled non-authoritative. Protected outcome payloads are never used for
  tuning; endpoints that can contain protected outcomes are accessed for
  metadata only until reviewer-approved grading.
- **Publication:** all arms must be written and hashed before tipoff and within
  the H24 tolerance. Record actual issuance clock and per-arm coverage. Late,
  duplicate/conflicting or post-tip publications are ineligible.

## 5. Scoring, metrics, minima and gates

- Canonical primary Sleepers weights for scoring version `37f110a6426b573b`:
  exact map `pts 0.5`, `reb 0.0`, `ast 0.75`, `stl 1.5`, `blk 1.5`, `to -0.5`,
  `tpm 0.4`, `fga 0.15`, `fgmi -0.2`, `oreb 0.7`, `dreb 0.5`, `dd 1.25`,
  `td 2.5`, `tf -0.5`, `ff -1.0`, `bonus_ast_15p 3.0`, `bonus_pt_40p 2.5`,
  `bonus_pt_50p 5.0`, `bonus_reb_20p 3.0` (no separate `ftm` or `pf` weight).
  The served manifest weight hash governs.
- **ISO week blocks** are binding for sample counts and paired bootstrap; NBA
  schedule weeks are reported alongside. Fixed strict Brier grid
  `[10.6, 16.5, 19.95, 22.35]` with `FPTS > threshold`; future-block threshold
  refreeze belongs to an activation-eligible predeclaration.
- Primary metrics: paired CRPS, median MAE, pinball at 0.10/0.50/0.90,
  50%/80% coverage and width, strict-threshold Brier/reliability; paired
  week-block bootstrap 2,000 replicates, seed `20261220`. Subgroup claims require
  >=50 distinct outcomes and >=4 weeks; reported canonical strata from the
  existing feature builder.
- Gate tolerances and minima are those in `plan/tasks.md`: confirmation/holdout
  >=200 outcomes and >=4 ISO weeks each; primary CRPS improvement >=1%, strict
  Brier deterioration <=0.001, coverage error deterioration <=0.02 at 50% and
  80%, bootstrap CRPS upper endpoint <0; all secondary criteria (median MAE,
  pinball, per-threshold Brier, Lock-In Brier/calibration, worst subgroup) must
  pass. Development remains unmet (0 authoritative cases), so activation is
  blocked regardless of this provisional result.
- **Lock-In** gates remain pending. No synthetic/backfilled decisions are
  created. Once genuinely contemporaneous decisions exist, use the existing
  CLI/API and require independent timing evidence; activate only after its
  predeclared minima and all other gates pass.

## 6. Outcome policy and opening sequence

Verified final revisions use the shared authoritative classifier and final
coverage evidence. Later valid corrections supersede earlier revisions as of the
declared grading cutoff, preserving audit and recomputing affected cases from
saved draws. Missing/pending/unverified finals are counted and excluded, never
zero-filled; genuine DNPs are classified separately; official Out/Doubtful zero
is the separate status override.

1. Complete and verify the pre-first-origin conditions in the Stage 2 approval
   decision (origin-known source adapter/scheduler, storage/retention capacity
   check, final serving smoke test and final freeze/hash verification) and record
   the final live-capture start confirmation.
2. Do not start live capture until those conditions pass and are recorded.
3. Capture confirmation and, later, holdout forecasts on schedule before tipoff;
   holdout outcomes remain sealed.
4. After the confirmation window closes, verify capture coverage and, only after
   approval, open confirmation outcomes. If the confirmation gate fails or has
   fewer than 200 outcomes or fewer than 4 usable ISO weeks, stop; do not open
   holdout; do not tune on it.
5. Only after confirmation passes may the reviewer open holdout outcomes. If
   holdout fails, no activation. Activation is a separate decision and remains
   blocked by the development gate, pending Lock-In and missing verified
   production comparator.

## 7. Stage 2 verification and remaining live prerequisites

The committed Stage 2 package delivered:
- runnable released/direct/forest serving adapters and operator CLI;
- complete direct and forest artifact bundles with calibration and hashes;
- consumed-evidence ledgers, main DB/v2 dataset hashes and code/artifact hashes;
- a fresh-origin (2026-12-01, target 2026-12-02) actual-serving dry run on six
  development cases: released provider 6/6 verified against direct
  `production_forecast` (max diff 0.0), direct/forest invoked, 320 draws,
  append-only capture, idempotent recapture, late/conflict/missing-arm and
  corrected/missing-final checks, and all 18 Stage 2 checks passing;
- the released provider classification recorded as
  `non_authoritative_uncalibrated_diagnostic` at that historical origin.
- a fixture/rehearsal origin-known source adapter pass
  (`implementation/scripts/stage2_origin_source_adapter_20261228.py`) using a
  synthetic origin-universe fixture shifted to the fresh development origin
  2026-12-03T00:30Z / target 2026-12-04: seven origin-known cases, 283
  feature columns, zero outcome rows, all three arms invoked with 320 draws,
  production-path verification and append-only store checks all passing. This
  validates the adapter -> case bundle -> serving -> capture chain but does not
  implement live NBA/Sleeper fetching or scheduling.
- a live-input rehearsal (metadata only) that fetched the current official NBA
  schedule and Sleeper user/league/rosters/players, copied the main DB read-only
  and restricted history to through 2026-12-15, inserted the live schedule
  revision and a 579-person origin snapshot only in a temporary DB, and built
  676 certified origin-known cases for targets 2027-01-04..2027-01-05 (273 +
  403; 15 games; 602 players; 283 feature columns; zero outcome rows). A
  bounded six-case subset was served through all three Stage 2 arms with 320
  draws and the released production path verified 6/6. No result/box-score/
  injury endpoint was fetched, no official capture-store publication occurred,
  and the main DB remained unchanged.

Remaining live prerequisites: an origin-time refetch and immutable source-
snapshot capture for schedule, roster, injury and scoring evidence (the
metadata-only rehearsal does not prove origin-time publication), injury-report
ingestion/validation, an H24 scheduler/trigger, storage capacity/retention
record for `data/eval/prospective-2027/{confirmation,holdout}`, a final
live-source serving smoke check, final freeze/hash verification and recorded
final live-capture start confirmation, a verified production comparator
(current historical comparator is non-authoritative), and sealed holdout/
Lock-In handling. No live collection or activation is authorized by this
document until those are completed and recorded.

## 8. Amendment 1 — implementation fixes and live runner (2026-12-28)

The live capture implementation required fixes to the existing refresh/final-
coverage path and a new runner. This amendment records that change explicitly;
it does not alter the provisional protocol design:

- **Unchanged:** windows, H24 horizon and ±30-minute tolerance, three-arm
  lineup, forest lead, candidate artifact hashes and calibration, scoring
  version `37f110a6426b573b`, metrics, minima, gates, threshold grid, ISO-week
  bootstrap and holdout seal.
- **Core fix:** commit `a745c60` fixes archive/final-coverage schedule metadata
  consistency and same-instant conflicts. The fixes include schedule-before-
  archive ordering, end-year/start-year coverage lookup alignment, idempotent
  schedule status-text normalization, preservation of verified final player
  coverage during schedule sync, and schedule-derived metadata on archive
  complete and missing-player final states. The production-equivalent released
  comparator now fits and serves through the corrected path; direct and forest
  artifacts are unchanged.
- **Live runner:** `implementation/scripts/stage2_live_capture_20261228.py`
  implements prepare, capture and rehearsal modes, outcome-safe source-snapshot
  retention, candidate/code freeze checks, H24 validation, three-arm serving,
  append-only publication and content-addressed source/prepared-bundle storage.
  Implementation decisions are recorded in
  `stage2-live-capture-implementation-decisions-20261228.md`.
- **Outcome-safe source projections:** raw NBA schedule scores/standings and
  raw Sleeper roster fantasy totals/wins/losses are hashed and logged but not
  retained in the capture store; metadata projections are retained instead so
  sealed outcomes remain sealed. The private working DB is outside the capture
  stores and may contain authorized history for automated feature construction.
- **Per-case missing arms:** if an included arm returns no score draws for an
  individual forecast opportunity (for example, no played history), the case is
  retained and that arm is stored as an explicit missing record with its
  coverage reason. The batch fails only if an included arm has no present
  forecasts at all or if released direct-production-path verification fails.
- **Freeze:** the final live-capture code baseline comprises the core fix
  commit `a745c60` and the final live-runner commit `3133ac8` (which includes
  this amendment, the runner and its tests; it supersedes the initial runner
  commit `75f7451`). The live runner refuses publication when critical code is
  uncommitted and verifies the candidate freeze manifest before serving. The
  readiness report records the code-hash values that the live runner verifies
  at capture time.
- **Refresh lead time:** the ordinary production refresh recomputes prefix
  models and the full snapshot and measured 50.5 minutes on the first full
  preparation refresh. The live process may therefore begin its refresh at
  22:30-23:59 UTC on the preceding date; the completed state is frozen at the
  batch date's 00:00 UTC (or later completion) as the shared origin. Raw source
  observations all precede that origin and their retrieval times are recorded.
  The H24 ±30-minute rule and pre-tip rule are unchanged; 23:10 UTC is the
  recommended warm-run start.
- **Scheduler:** no daily scheduled task has been created. The protocol still
  requires an explicit scheduled-task authorization or an operator-run trigger
  before the first live origin.
