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

## Capture cadence and history policy (added for live-source implementation)

- **Daily H24 batch:** the operator/scheduler runs one capture batch each day at
  `00:00 UTC`. A game is in that batch only if its origin-known scheduled tipoff
  is in the `00:00-00:30 UTC` window on the following UTC day (the main
  East-Coast evening slate), and only if the actual publication time gives lead
  time within 24 hours ±30 minutes and before tipoff. The audited schedule has
  77 such games over 4 ISO weeks in the proposed confirmation window and 130
  over 9 ISO weeks in the holdout window, which is sufficient planned volume
  above the 200-outcome/4-week minimum. Games outside a batch's H24 window are
  excluded with reason; they are not retroactively captured.
- **Refresh lead time:** because the ordinary production refresh recomputes the
  prefix models and full snapshot (measured 50.5 minutes for the first full
  preparation refresh on 2026-12-28), the operator begins the refresh during a
  prep window from 22:30-23:59 UTC on the preceding date. The completed state
  is held unchanged until the batch date's 00:00 UTC (or until completion if
  later), which is the shared origin/freeze. All raw source observations
  precede the origin and their retrieval times are recorded. The H24 per-game
  origin/publication rule is unchanged; this avoids failing the window solely
  because of the production refresh runtime. A start around 23:10 UTC is the
  recommended warm-run lead time.
- **Origin and publication:** the batch's shared origin is the timestamp at
  which its source snapshot is frozen. The actual publication wall-clock is
  recorded, must be before tipoff, and must fall within the per-game H24
  ±30-minute lead-time tolerance. A batch that misses the window does not
  backfill.
- **Point-in-time history:** the automated feature builder may consume NBA
  results/finals known before each origin, including prior games within the
  same confirmation or holdout block, because those are legitimate
  point-in-time model inputs for later origins. This is distinct from grading:
  the evaluation agent will not inspect protected outcome values, report them
  or use them for candidate tuning/selection until the reviewer opens the
  corresponding block for grading. No target-game or after-origin result may
  enter a case's features. If a stricter block-start history freeze is
  intended, it must be decided and documented before the first live capture.
- **Scheduling:** the daily trigger is an operator/scheduler responsibility
  until an approved scheduled-task mechanism is explicitly authorized and
  configured. The source adapter may be run manually by an operator at the
  capture time.

## Source-adapter status

The reference origin-known source adapter is implemented and verified in
fixture/rehearsal mode (synthetic origin-universe fixture, synthetic data,
zero outcome rows). The fixture adapter itself is not a live fetcher; the live
runner described below implements live fetching, durable origin snapshots,
injury ingestion and H24 timing. Final rehearsal evidence and the absence of a
scheduled trigger remain prerequisites before the first scored capture.

## Live implementation decisions added 2026-12-28

The implementation decisions for the live runner are recorded in
`stage2-live-capture-implementation-decisions-20261228.md`. In summary:

- The runner is `implementation/scripts/stage2_live_capture_20261228.py` with
  prepare, capture and labelled rehearsal modes. It promotes a private working
  DB under `data/eval/prospective-2027/working/` and never writes the main DB.
- Official stores are `data/eval/prospective-2027/confirmation/` and
  `data/eval/prospective-2027/holdout/`, using the existing append-only
  `index.jsonl` + capture-manifest + content-addressed blob format plus
  content-addressed source and prepared-bundle artifacts.
- To keep sealed block outcomes from becoming readable through the capture
  store, raw NBA schedule scores/standings and raw Sleeper roster fantasy
  totals/wins/losses are hashed and logged but **not** retained. Metadata
  projections, raw non-outcome metadata (player directory and injury reports),
  a Sleeper-user identity projection with account fields redacted, and raw
  hashes are retained with retrieval/publication evidence.
  Box-score and archive bodies remain out of the capture store. The private
  working DB may contain history and prior block results for automated
  point-in-time feature construction, as already authorized, and is not part
  of the capture stores.
- The shared origin is the source-snapshot freeze time after the live refresh.
  For each included game, origin and actual publication must be within 24h
  +/-30 minutes of the origin-known scheduled tipoff and publication before
  tipoff. One batch is allowed per window/target date; later invocations do
  not backfill.
- The runner verifies the candidate freeze manifest and records all production
  code hashes plus the Git commit. Live capture requires clean critical code.
- A daily scheduled task has **not** been created; the harness and reviewer
  direction require an explicit scheduled-task request before configuring one.
