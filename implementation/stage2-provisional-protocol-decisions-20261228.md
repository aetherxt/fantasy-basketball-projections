# Stage 2 provisional protocol decisions (2026-12-28)

This file records the execution agent's decisions made within the reviewer
direction now present in `plan/tasks.md`. It authorizes only Stage 2 preparation
and fixture-based verification. **It does not authorize live capture, opening
protected outcomes, or model activation.** A separate explicit live-capture
approval is required before the first scored origin.

## Path and scope

- **Provisional blind comparison:** accepted. Because the authoritative
  development gate remains unmet (0 authoritative historical cases), activation
  remains blocked regardless of this season's prospective result. An
  activation-eligible run would require a separate predeclaration and a new
  prospective development block.
- **Windows:** confirmation `2027-01-04T00:00Z..2027-01-31T23:59:59Z`; holdout
  `2027-02-01..2027-03-31`. The first H24 capture for the first January 4 game
  is `2027-01-04T00:00:00Z`. Final freeze verification and explicit
  live-capture approval must precede it. If that deadline is missed, new future
  windows will be proposed and frozen with enough room to meet the minima.
- **Opening rule:** holdout forecasts will be captured on schedule under the
  same freeze while holdout outcomes remain sealed. Holdout outcomes open only
  after the confirmation review passes. Confirmation failure leaves holdout
  outcomes sealed.

## Final Stage 2 lineup and lead

- **Included:** released comparator `quarter-role-closing-6` through the
  production-equivalent path; direct head `part2-task2-direct-quantile-2`
  (fold-6 artifact); forest head `part2-task3-forest-weighted-box-lines-2`
  (fold-6 artifact).
- **Lead:** **forest**. Composed is excluded from the Stage 2 live lineup
  because its complete compatible serving bundle is not available in the
  retained artifacts; the dry-run serving check confirmed the released
  comparator, direct and forest, but not composed.
- **Excluded from live capture:** composed, the coherent-box mixture, the
  score-only mixtures, and the recent reference. They remain retrospective
  diagnostic results only. The optional coherent-box mixture has no
  release-gate credit and no ready frozen capture path. Adding any arm later
  requires a documented freeze amendment.
- The live lineup is frozen as three arms only: released comparator, direct,
  forest.

## Horizon and measurement rules

- **Forecast horizon:** `H24` only, target 24 hours before scheduled tipoff;
  primary-origin eligibility requires the shared source snapshot and completed
  publication within **±30 minutes** of that target, and in all cases before
  tipoff. H2 is excluded from this provisional evaluation. Lead-time reporting
  uses the H24 stratum plus the actual lead-hour stratum.
- **Case identity:** `caseId = origin|targetDate|playerId|gameId`,
  `outcomeId = targetDate|gameId|playerId`, shared scoring version
  `37f110a6426b573b`, one canonical case per player/game/origin. Player set and
  game set are enumerated from origin-known evidence before outcomes.
- **Week rule:** ISO week blocks are binding for primary sample counts and the
  paired bootstrap; NBA schedule weeks are reported separately. The proposed
  windows currently give 4 and 9 weeks under both conventions.
- **Threshold rule:** use the fixed strict Brier grid `[10.6, 16.5, 19.95,
  22.35]` and strict `FPTS > threshold` for this provisional protocol.
  Threshold refreezing from pre-block outcomes belongs to a future
  activation-eligible predeclaration.
- **Sample minima and gates:** confirmation and holdout each require at least
  200 distinct matched played outcomes over at least 4 ISO week blocks; the
  existing primary/secondary gate tolerances apply. No candidate can activate
  under the provisional path.
- **Lock-In:** gates remain pending; provisional fantasy-score evaluation may
  proceed with zero independently verified Lock-In decisions. Genuinely
  contemporaneous decisions recorded through the existing CLI/API will be
  retained, but no synthetic/backfilled decisions will be created.

## Source, audit and storage decisions

- The source audit's disclosure is accepted: NBA/ESPN scoreboard payloads were
  fetched for game-count metadata only; no score fields were extracted, stored
  or used. Box-score endpoint checks used HTTP metadata only, and HTTP 200 was
  never treated as verified finality. Future checks on endpoints that can
  contain protected outcomes must use metadata/HEAD where possible.
- The historical authoritative intersection remains 0 cases; no source checked
  in the audit supplied origin-known historical revisions. The provisional
  comparison therefore does not claim authoritative provenance.
- **Live capture storage root:** `data/eval/prospective-2027/`, with separate
  append-only `confirmation/` and `holdout/` stores. Each store uses immutable
  capture manifests plus content-addressed blobs and a hash index; no existing
  capture may be overwritten. A capacity check and restore/retention record are
  required before live capture.
- The main DB remains read-only for preparation. Any write-path rehearsal uses
  an isolated restored copy. Source snapshots, model/code hashes, DB/dataset
  hashes and the consumed-evidence ledger must be included in the Stage 2
  package.

## Stage 2 package required before live-capture approval

1. Clean committed code version with runnable released, direct and forest
   serving adapters and the capture/grading workflow.
2. Complete packaged artifacts for each included candidate, with exact file
   hashes, fit cutoffs, calibration cutoffs, seeds and consumed-evidence
   ledger.
3. Main DB hash, source-v2 dataset hashes, artifact/script hashes and the
   candidate freeze manifest.
4. A fresh end-to-end fixture-only dry run through the new serving adapters and
   append-only store, including:
   - actual released-model production-equivalent path at a fresh origin,
   - actual direct and forest fold-6 serving calls,
   - publication/time/idempotency/conflict/missing-arm/final-policy checks,
   - grading reproduction against the same development outcomes,
   - explicit missing records for excluded arms.
5. A package manifest/report listing exact commands, outputs, hashes and all
   remaining live-capture prerequisites.

No live collection, no protected outcome opening and no activation has occurred
or is authorized by these decisions.
