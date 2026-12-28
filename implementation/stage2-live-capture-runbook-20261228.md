# Stage 2 live-capture operator runbook (2026-12-28)

**Status:** operator/scheduler runbook. No scheduled task has been created. The
technical capture path is exercised by the final rehearsal smoke; the first
official capture is still gated on the operator/scheduler trigger and the
pre-start confirmation record.

## Paths

- Project root: `/home/aether/Documents/fantasy/fantasy-projections`
- Runner: `implementation/scripts/stage2_live_capture_20261228.py`
- Read-only preflight/start-confirmation tool:
  `implementation/scripts/stage2_live_preflight_20261228.py`
- Main DB (never written by the runner):
  `data/player-projections.sqlite3`
- Private working DB:
  `data/eval/prospective-2027/working/coverage.sqlite3`
- Official stores:
  - `data/eval/prospective-2027/confirmation/`
  - `data/eval/prospective-2027/holdout/`
- Run summaries/source staging:
  `data/eval/prospective-2027/runs/<window>/<runId>/`
- Decisions and policy:
  - `implementation/stage2-provisional-protocol-decisions-20261228.md`
  - `implementation/stage2-live-capture-implementation-decisions-20261228.md`
  - `implementation/prospective-predeclaration-stage2-20261228.md`
  - `implementation/stage2-storage-retention-20261228.md`

## Required timing

The ordinary production refresh takes roughly 35-50 minutes (measured: 50.5
min for the first preparation including both archive seasons; 34.3 min for a
warm current-season run). The runner therefore starts during a pre-batch window
and holds the completed refresh state until the batch date's 00:00 UTC (or
until completion if later). The shared origin is the freeze time.

- **Recommended start:** around **23:00-23:10 UTC on the preceding UTC date**.
  A start from 22:30-23:59 targets the next UTC date; a start from 00:00-00:30
  targets the current date.
- **First official origin:** `2027-01-04T00:00:00Z` for target date
  `2027-01-04`. The process should be started around **2027-01-03 23:00 UTC**.
- The batch includes games whose origin-known scheduled tipoff is
  `00:00-00:30 UTC` on the following UTC day. The origin/freeze and completed
  publication must both be within 24 hours +/-30 minutes of each tipoff and
  publication must be before tipoff.
- The script waits until the planned freeze if the refresh finishes early. Do
  not launch a capture at 00:00 UTC expecting a full refresh to finish by
  00:30.
- A missed window is not backfilled.

## Commands

Set the working directory and use the pinned venv Python:

```bash
cd /home/aether/Documents/fantasy/fantasy-projections
export PYTHONDONTWRITEBYTECODE=1
```

### Prepare / warm the working DB (optional but useful before a refit)

Run this earlier in the day if the working DB is missing, stale or you want to
verify a refresh before the batch. It refreshes the private working DB and
writes a run summary; it never publishes a capture.

```bash
fantasy_projections/.venv/bin/python \
  implementation/scripts/stage2_live_capture_20261228.py \
  --mode prepare
```

The initial prepared working DB hash recorded on 2026-12-28 was
`9cd9dbbe5f66c17cf4d864934373d351e85f40a314ae7a785fb298a27e7eff67`.

### Confirmation window (target dates 2027-01-04..2027-01-31)

Start around 23:00 UTC on the preceding date:

```bash
fantasy_projections/.venv/bin/python \
  implementation/scripts/stage2_live_capture_20261228.py \
  --mode capture --window confirmation \
  --min-free-bytes 1073741824
```

### Holdout window (target dates 2027-02-01..2027-03-31)

Start around 23:00 UTC on the preceding date:

```bash
fantasy_projections/.venv/bin/python \
  implementation/scripts/stage2_live_capture_20261228.py \
  --mode capture --window holdout \
  --min-free-bytes 1073741824
```

The runner determines the batch date from the start time. It writes the
capture to `data/eval/prospective-2027/<window>/` and writes the run summary
under `data/eval/prospective-2027/runs/<window>/<runId>/run-summary.json`.
The summary prints the `captureId`, `origin`, `targetDate`, `publishedAt`,
`caseCount` and `error` fields. The command exits 0 for `completed` or
`already_captured`, and 1 for a failed/missed batch.

### Rehearsal command (labels, no official store)

```bash
fantasy_projections/.venv/bin/python \
  implementation/scripts/stage2_live_capture_20261228.py \
  --mode capture --rehearsal \
  --origin 2026-12-29T00:00:00Z --target-date 2026-12-29 \
  --rehearsal-published-at 2026-12-29T00:00:00Z \
  --verify-all \
  --store-root data/eval/20261228/stage2-live-capture-smoke-2/store \
  --run-root data/eval/20261228/stage2-live-capture-smoke-2/runs
```

Rehearsal output is non-official and never counts as scored evidence.

## Preflight and start confirmation

Run the read-only preflight utility before capture. It never fetches sources,
publishes captures, or reads outcomes. It verifies the frozen critical-code and
candidate/package hashes, main-DB hash, working-DB `PRAGMA quick_check`, free
space reserve, official-store state and UTC start window. A passing
`confirm-start` run writes a timestamped JSON start-confirmation record and
`.sha256` sidecar; a failing run exits 1 and writes no confirmation record.

Safe inspection any time before the start window:

```bash
PYTHONDONTWRITEBYTECODE=1 fantasy_projections/.venv/bin/python \
  implementation/scripts/stage2_live_preflight_20261228.py \
  --window confirmation --mode inspect --first-capture
```

At the actual first start, during the preparation window:

```bash
PYTHONDONTWRITEBYTECODE=1 fantasy_projections/.venv/bin/python \
  implementation/scripts/stage2_live_preflight_20261228.py \
  --window confirmation --mode confirm-start \
  --expected-batch-date 2027-01-04 --first-capture
```

This writes the start confirmation under
`data/eval/prospective-2027/runs/confirmation/pre-start-confirmation-<batchDate>-<timestamp>.json`
and prints its path and SHA-256. For a later batch omit `--first-capture`; for
the holdout window use `--window holdout`. If the first batch was missed, use
`--first-capture` with the actual first batch date. Do not run the capture if
preflight exits nonzero.

## Pre-flight and post-flight

- Run the preflight utility above and `df -h`; verify the free-space reserve.
  The runner also refuses publication if free space is below
  `--min-free-bytes` after the refresh.
- Live capture rejects dirty critical code files. Do not modify the runner,
  model code, candidate artifacts or the candidate freeze manifest after the
  final freeze without a new commit and verification.
- Do not open protected outcome values in the working DB, main DB or raw
  assets. The source fetch log records aggregate retrieval metadata only.
- After a live capture, inspect only the run summary and store integrity. If
  the status is `completed`, record the captureId, origin, targetDate,
  publishedAt, case/game counts, arm present/missing counts and manifest hash.
  If the status is `failed`, inspect the run summary error and decide whether a
  retry is still inside the H24 window. Never edit or delete a published
  capture.
- Validate the append-only store with
  `eval_capture_dryrun_20261228.load_capture_store_for_grading`; do not grade
  unless the reviewer has opened the corresponding block.

## Scheduling status and sample prompt

No scheduled task has been created in this session. The reviewer decision and
the harness scheduling rule require an explicit scheduled-task request before
configuring one. If the user explicitly authorizes a schedule, use separate
confirmation and holdout daily tasks (or one prompt that selects the window by
batch date) timed for the 23:00 UTC preparation window. The prompt must run the
exact command above, must not grade or open outcomes, and must report the run
summary. Suggested prompt text:

```text
Run the Stage 2 live capture for the next UTC batch in
/home/aether/Documents/fantasy/fantasy-projections. Use
fantasy_projections/.venv/bin/python implementation/scripts/stage2_live_capture_20261228.py
--mode capture --window confirmation --min-free-bytes 1073741824 (for batch
dates 2027-01-04..2027-01-31) or --window holdout (for batch dates
2027-02-01..2027-03-31). Start now if it is around 23:00 UTC; the runner will
select the next UTC batch date and wait for the origin freeze. Do not grade,
open protected outcomes, change production defaults, or edit published
captures. Report the JSON summary and any failure.
```

Until a scheduled task is explicitly authorized and verified, an operator must
start the command manually at the preparation time. No official capture has
been published by this runbook.
