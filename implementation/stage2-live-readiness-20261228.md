# Stage 2 live-capture readiness (2026-12-28 UTC)

**Status:** the technical pre-first-origin preparation is complete and the
live-capture path has passed a fresh-origin, non-official rehearsal. The first
official origin is `2027-01-04T00:00:00Z`. No official capture has been
published, no scheduled task has been created, no protected outcome has been
opened or graded, and no activation or production-default change has been made.
The remaining execution prerequisites are the operator/scheduler trigger, the
live-start confirmation recorded at the actual start, and the future protected
evaluation windows.

## 1. Frozen protocol, lineup, and timing

These values come from the reviewer decisions and the committed implementation
amendments; this report does not change them.

- **Window:** confirmation `2027-01-04T00:00:00Z..2027-01-31T23:59:59Z`;
  holdout `2027-02-01..2027-03-31`.
- **First origin:** `2027-01-04T00:00:00Z`; the recommended process start is
  about `2027-01-03T23:10:00Z` (the accepted preparation window is 22:30-23:59
  UTC on the preceding UTC date).
- **Lineup:** released comparator `quarter-role-closing-6`, direct fold-6, and
  forest fold-6. **Forest is the designated lead challenger.** Composed, the
  coherent-box mixture, the score-only mixtures, and the recent reference are
  excluded from live capture.
- **Horizon and batch:** H24 only. One daily batch at the shared origin selects
  games whose origin-known scheduled tipoff is `00:00-00:30 UTC` on the
  following UTC day; origin and publication must both be within 24 hours
  +/-30 minutes of tipoff and publication must precede tipoff. A missed window is
  not backfilled.
- **Measurement:** fixed strict Brier grid `[10.6, 16.5, 19.95, 22.35]`;
  frozen scoring version `37f110a6426b573b`; ISO weeks are the primary blocks
  with NBA weeks reported.
- **Path:** provisional blind fantasy-score comparison. Activation is not
  authorized: the authoritative development gate is unmet, Lock-In gates
  remain pending, and the historical comparator remains
  `non_authoritative_uncalibrated_diagnostic`. Holdout outcomes stay sealed
  until the confirmation review passes.
- **Current slate audit (schedule metadata only, active revision
  `sched-2026-0e33a8afb90ed274-51eecab4`, known from
  `2026-12-28T12:50:34Z`):** the confirmation window has 77 H24-selected games
  on 27 dates across ISO weeks 1-4; the holdout window has 130 games on 48
  dates across ISO weeks 5-13. The first batch for target date `2027-01-04`
  expects two games, `0022600510` CHI at IND and `0022600511` ATL at PHI, both
  with scheduled tipoff `2027-01-05T00:00:00Z`. The zero-game dates are
  `2027-01-17` in confirmation and `2027-02-14`, `2027-02-19..24`,
  `2027-02-27`, `2027-03-13`, `2027-03-21` and `2027-03-28` in holdout; no
  missed window is backfilled. This is a metadata snapshot, not a guarantee
  against a later schedule revision.
- **Authority:** conditional Stage 2 approval in
  `implementation/stage2-pre-capture-20261228/stage2-approval-decision-20261228.md`;
  protocol decisions in
  `implementation/stage2-provisional-protocol-decisions-20261228.md`; final
  predeclaration in
  `implementation/prospective-predeclaration-stage2-20261228.md`.

## 2. Code and artifact freeze

Verified on 2026-12-28 at `3133ac830fc471fc7fc682fa878d8a378d62793c`
(branch `main`):

| Item | Value |
|---|---|
| Core refresh/final-coverage fix | commit `a745c60` |
| Final live-runner/freeze commit | commit `3133ac8` |
| Dirty critical files | 0 |
| Critical code files in the freeze set | 98 |
| Aggregate critical-code SHA-256 | `7b709f11ecd6ba7de4718457dccc05b371c4fffa06404d6c8b7c397540458530` |
| Live runner SHA-256 | `d61bf1079823c36eec4f55a36ddaf4d40a730937f94dc4c7f6b6aa3282bc068d` |
| Candidate freeze manifest SHA-256 | `ec1b28cc08356391b8b644f9eb75cef122a3d3ff073517efb4d8ca0716b253e5` |
| Direct `artifact_manifest.json` SHA-256 | `1ede25b9515dfff5cb87d3057152d718a27721331f345ead86d7222cac75f5c4` |
| Direct calibration SHA-256 | `4ccdb164addc689ff596c3df17380b117ff2afc0d184313efbcdfd79324b312c` |
| Forest `artifact_manifest.json` SHA-256 | `02f7a2655a57428b5ed9e681e4b5e3818f45cab22c3dc273e8227ef278ef9cc0` |
| Frozen scoring version | `37f110a6426b573b` |
| Focused test file SHA-256 | `feb0d431b5ac5185f902288fa718116b174a43f04544b6bc23cfb491cac49009` |

The runner recomputes the critical-code object and refuses publication when
critical files are dirty. Documentation and evidence files, including this
report, are not in the critical-code set and are committed as a separate
evidence commit. The live capture will record its own final Git commit and
critical-code hash in its manifest. Do not modify the runner, model-serving
code, candidate artifacts, or the candidate freeze manifest after this
baseline without a new verified commit and new smoke.

## 3. Source, origin, and serving evidence

The final rehearsal command is recorded in
`implementation/evaluation-run-20261228/live-capture-smoke-report.md`. It used
the actual source refresher and source adapter, a future rehearsal origin of
`2026-12-29T00:00:00Z`, a simulated publication timestamp, and the private
working DB. It wrote only under
`data/eval/20261228/stage2-live-capture-smoke-2/`.

- Certified origin-known cases for the rehearsal target: **406**; H24-selected
  final cases: **137**, **137** players, **3** games; one shared origin
  `2026-12-29T00:00:00Z`; target date `2026-12-29`.
- Feature version `pit-ml-features-2`, **283** feature columns; prepared
  outcomes file empty; no outcome fields in the capture.
- Source refresh: 13 fetch entries, 0 failures; active schedule revision,
  Sleeper league/rosters/player directory, scoring snapshot and NBA secondary
  injury source retained with retrieval/publication metadata and hashes.
  Raw outcome-bearing schedule/roster bodies are not retained; the Sleeper user
  projection keeps identity fields only. NBA injury report ingestion produced
  11 report rows; the Sleeper primary injury observation was recorded as
  `unavailable_observed_after_cutoff` and the verified NBA report was used.
- Arms: released comparator present 132 / missing 5 (130 fallback, 2 usable);
  direct present 132 / missing 5; forest present 137 / missing 0. Excluded arms
  are explicit missing records for all 137 cases. Missing arms were retained,
  not silently dropped.
- Production-path verification: **132/132** present released-comparator cases
  verified against direct `production_forecast`; all 132 records passed, score
  draws and box lines matched exactly, and the captured draws matched the
  verification draws.
- Store audit: all content hashes match; 1 capture, 3 blobs, 401 rows, 11 source
  files and 4 prepared artifacts verified; outcome-field check false;
  verification all OK.
- Main DB SHA-256 remained
  `3b8ae1819d50515bc90b14da9da36d4eda9c64871c50eab850010fc5bb916693`.
- Final captured-store ID:
  `3e7dcf153669ea929c79db5f87998c66ce443c50a055f62dd71b1ba4d6bea16e`; manifest
  SHA-256
  `99f85500d99c44c09e7ea16acb021de4463763fb3fb0b0cde80ff86c31b21e1a`;
  source-bundle SHA-256
  `2c9a1ac414a623d2fccac31d45e662dd8fb3a766fdeaea63b4da784f78472687`.
- Run: started `2026-12-28T12:49:29.001492Z`, refresh finished
  `2026-12-28T13:23:03.340892Z` (2,013.408 s), run finished
  `2026-12-28T13:25:08.377873Z`. Serving took about 78 s.
- The rehearsal source age at the synthetic future origin was 38,216.659 s
  (about 10.6 h). That is an artifact of using a future rehearsal origin; the
  live preparation starts about 23:00 UTC on the preceding date, so the live
  source age at the origin is set by the refresh duration and is recorded in
  the capture's origin evidence.
- Verification on 2026-12-28 UTC: the focused `test_stage2_live_capture` module
  passed 12/12 tests; the new `test_stage2_live_preflight` module passed 10/10
  tests; the broader Stage 2/core regression set passed 163/163 tests in 45.3 s;
  the read-only store audit exited 0 and reproduced the hashes and counts above.

The source audit and dry-run evidence remain in
`implementation/evaluation-run-20261228/`; the production-path release-gate
status is unchanged.

## 4. Storage, capacity, retention, and restore

The official stores
`data/eval/prospective-2027/confirmation/` and
`data/eval/prospective-2027/holdout/` do not exist yet as of this report; no
official capture has been published. Rehearsal data is isolated under
`data/eval/20261228/`.

- Filesystem free space at verification: **5,893,607,424 bytes (~5.5 GiB)**;
  the rehearsal run recorded 5,707,612,160 bytes after publication. The
  filesystem is near 95-96% usage and must be rechecked before every live batch.
- Capacity guard: the runner refuses publication if free space after refresh is
  below `--min-free-bytes` (default and planned live use: 1,073,741,824 bytes).
- Measured final rehearsal store: about 5.6 MiB; the run directory about
  2.3 MiB. Conservative planning bound: about 20 MiB per daily batch at up to
  roughly 700 cases, under 1.8 GiB across 87 planned dates before the refresh
  peak and reserve.
- Retention: retain all published captures, manifests, blobs, sources, prepared
  artifacts and run/audit directories through the confirmation and holdout
  reviews and the final evaluation report. No automatic pruning or rewriting.
  The mutable working DB is not an official evidence source.
- Restore/rollback: the main DB is read-only and hash-checked before/after;
  the working DB can be rebuilt with `--mode prepare`; official-store integrity
  is verified from the append-only index and content hashes. Full detail and
  the initial preparation PII-purge note are in
  `implementation/stage2-storage-retention-20261228.md`.

## 5. Pre-first-origin condition status

| Approval condition | Status | Evidence / remaining action |
|---|---|---|
| 1. Origin-known source adapter, source snapshots and H24 timing | Implemented and verified; trigger open | Actual-source adapter fixture, live-input rehearsal, and final live-source rehearsal passed. A daily scheduled task has **not** been created; an operator-run trigger or explicit scheduled-task authorization is still required. |
| 2. Capacity, retention and restore record | Verified | See section 4 and `stage2-storage-retention-20261228.md`. Recheck free space and working-DB state at the live start. |
| 3. Final live serving smoke at a fresh non-protected origin | Verified at rehearsal level | Final smoke used the actual source path with a future non-protected rehearsal origin and simulated publication; all 132 present released cases matched the production path. No official origin has been captured yet. |
| 4. Final code/artifacts committed; package hashes re-verified | Critical baseline committed | Critical baseline is `3133ac8`; candidate freeze manifest is re-verified. This report's evidence commit does not alter critical files. Re-run the critical-code check at the live start. |
| 5. Final live-capture start confirmation with exact origin and storage state | **Open until actual start** | Read-only preflight tooling is ready and its inspect run passes against the current state; baseline record: [live-preflight-20261228.json](evaluation-run-20261228/live-preflight-20261228.json), SHA-256 `b9e38018f3d5777cf28dc53e1f3545e6ccd9cfd380986491e2440a25964910c6`. The actual confirmation must still be recorded before the first official publication with the live start time, origin, DB hashes, free space, store state and runner command. Use the preflight command in the runbook and section 6. |

## 6. Operator live-start procedure

At about `2027-01-03T23:00Z` (no later than the preparation window), from
`/home/aether/Documents/fantasy/fantasy-projections`:

1. Run the read-only preflight utility to check the frozen critical files,
   candidate/package manifests, main-DB hash, working-DB `PRAGMA quick_check`,
   free-space reserve and official-store state:

   ```bash
   PYTHONDONTWRITEBYTECODE=1 fantasy_projections/.venv/bin/python \
     implementation/scripts/stage2_live_preflight_20261228.py \
     --window confirmation --mode inspect --first-capture
   ```

   Expected: exit 0 with zero dirty critical files, runner SHA-256
   `d61bf1079823c36eec4f55a36ddaf4d40a730937f94dc4c7f6b6aa3282bc068d`, candidate
   freeze manifest SHA-256
   `ec1b28cc08356391b8b644f9eb75cef122a3d3ff073517efb4d8ca0716b253e5`,
   package manifest SHA-256
   `f56e2f99c94559bdc8b72d3f68777722f243f73a1ace4aff25929cb4b9703b2e`
   and no published official captures. The aggregate code-object hash includes
   the Git commit and is recomputed for the actual live HEAD; at baseline
   `3133ac8` it was
   `7b709f11ecd6ba7de4718457dccc05b371c4fffa06404d6c8b7c397540458530`. Later
   documentation/evidence commits change that aggregate hash but must not
   change the critical-file hashes above. Do not open protected outcome values.

2. At the actual start, record the live-start confirmation before publishing
   the first capture:

   ```bash
   PYTHONDONTWRITEBYTECODE=1 fantasy_projections/.venv/bin/python \
     implementation/scripts/stage2_live_preflight_20261228.py \
     --window confirmation --mode confirm-start \
     --expected-batch-date 2027-01-04 --first-capture
   ```

   This requires the actual UTC start window and writes a timestamped
   `pre-start-confirmation-<batchDate>-<timestamp>.json` plus `.sha256` under
   `data/eval/prospective-2027/runs/confirmation/`. It records the live start
   time, batch date/origin, Git HEAD, full critical-code hash object, main/working
   DB hashes and integrity, free bytes, official-store state and the capture
   command. For later batches omit `--first-capture`; use `--window holdout` for
   holdout. If this exits nonzero, do not start the capture.

3. Start the capture during the preparation window. For confirmation:

   ```bash
   PYTHONDONTWRITEBYTECODE=1 fantasy_projections/.venv/bin/python \
     implementation/scripts/stage2_live_capture_20261228.py \
     --mode capture --window confirmation --min-free-bytes 1073741824
   ```

   For holdout use `--window holdout`. The runner selects the next UTC batch
   date, refreshes into an isolated DB, waits for the batch 00:00 UTC freeze if
   needed, serves the three arms, verifies the production comparator path and
   publishes only a complete valid capture.

4. Retain the pre-start confirmation record and sidecar. After the run, record
   only the run summary, capture ID, manifest SHA-256, source-bundle SHA-256,
   case/game counts, arm present/missing counts, verification result and store
   audit result. Do not inspect or grade protected outcomes.

## 7. Remaining work and stop conditions

No further fitting, tuning, or protected-block opening is authorized or needed
for this preparation step. The remaining execution work is time-bound:

- the operator/scheduler trigger and live-start confirmation for the first
  official batch at `2027-01-04T00:00:00Z` (or a replacement future window if
  missed);
- daily capture through the confirmation window, then reviewer-approved opening
  of confirmation outcomes after the window closes;
- if confirmation passes, reviewer-approved opening of holdout outcomes; if it
  fails, holdout remains sealed;
- separate activation review, which cannot pass under the present unmet
  development gate and pending Lock-In evidence.

Until an explicit scheduled-task request is made, an operator must run the
documented command manually. This report does not create a schedule and does
not authorize any protected outcome inspection.
