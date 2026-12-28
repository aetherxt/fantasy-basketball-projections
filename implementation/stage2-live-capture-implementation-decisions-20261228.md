# Stage 2 live capture implementation decisions (2026-12-28)

This document records execution-agent implementation decisions made under the
reviewer direction and delegated authority for the remainder of the goal. It
does not authorize activation, outcome grading, or creation of a scheduled task.

## Runner and entry points

- **Runner:** `implementation/scripts/stage2_live_capture_20261228.py`.
- **Prepare mode:** `--mode prepare` refreshes a private copy of the main DB
  against live official NBA/Sleeper sources and promotes the refreshed copy to
  `data/eval/prospective-2027/working/coverage.sqlite3`. The main DB is only
  opened through a read-only SQLite backup.
- **Capture mode:** `--mode capture --window confirmation|holdout` refreshes a
  private copy, freezes the source-snapshot origin, enumerates certified
  origin-known cases, serves the frozen three-arm lineup, checks H24 timing and
  pre-tip publication, and publishes one immutable capture to the window store.
- **Rehearsal mode:** `--rehearsal` (with optional `--origin`,
  `--target-date`, and `--rehearsal-published-at`) uses the same source adapter
  and serving path but publishes only to an explicitly non-official rehearsal
  store. `--rehearsal-published-at` is labelled `rehearsal_simulated`; the
  actual invocation wall-clock is recorded separately.
- The runner never writes the main DB and never activates a model.

## Timing and batch selection

- A live batch starts at 00:00-00:30 UTC (or may be launched after 23:30 UTC
  and wait for the next UTC midnight). The batch date is the UTC date of the
  origin.
- Target games are the origin-known scheduled games whose scheduled tipoff is
  00:00-00:30 UTC on the following UTC day. Games outside this window are
  excluded and recorded; they are never backfilled.
- The source snapshot freeze time is the origin. The actual publication time is
  recorded. For every included game, both origin and publication must be within
  24 hours +/-30 minutes of its scheduled tipoff and publication must precede
  tipoff.
- If serving pushes some preselected games outside the H24 window, those games
  are removed before the capture manifest is published. If no games remain,
  nothing is published.
- One published batch per window/target date is enforced. An existing batch
  stops a later live invocation with `already_captured`.

## Outcome-safe source snapshots

Sealed target/block outcomes must not become readable through the capture
store. Therefore the runner stores metadata projections rather than raw
outcome-bearing payloads:

- **NBA schedule:** the raw payload contains team scores and season
  wins/losses/standings. The raw response is hashed and logged for availability,
  but only a schedule-metadata projection (game ids, dates, UTC tipoffs,
  statuses, team ids/tricodes, week numbers) is retained.
- **Sleeper rosters:** raw rosters contain fantasy points, wins/losses and
  other fantasy outcome fields in `settings`/`metadata`. Only membership fields
  (roster id/owner, players, starters, reserve/taxi, keepers) are retained.
- **Sleeper league:** only league/scoring configuration and roster-position
  metadata are retained.
- **Sleeper player directory, user, and NBA injury report index/PDF:** retained
  as source snapshots (they contain no observed game outcomes); raw hashes and
  retrieval times are logged.
- **Box scores and history archive parquet:** fetched by the production refresh
  for automated history ingestion, but their bodies are neither retained in the
  source bundle nor copied into a capture store. Their URLs, retrieval times,
  sizes and raw hashes are logged.
- The private working DB necessarily contains history and may contain prior
  block results, which is permitted for automated point-in-time feature
  construction. It is outside the capture stores and must not be inspected for
  protected outcome values before the relevant reviewer opening.

Each capture manifest records raw source hashes, retrieval times, stored
projection hashes, the scoring snapshot, injury-report edition metadata, and
the source fetch log. The fetch log explicitly records that outcome-bearing
bodies were not retained.

## Store layout and retention

The official stores are exactly:

- `data/eval/prospective-2027/confirmation/`
- `data/eval/prospective-2027/holdout/`

Each store uses the existing append-only `CaptureStore` layout:

- `index.jsonl` — append-only event index,
- `captures/<captureId>.json` — immutable capture manifests,
- `blobs/<sha256>.npy` — content-addressed score-draw arrays,
- `sources/<sha256>.gz` — content-addressed retained source snapshots,
- `artifacts/<sha256>.<ext>` — content-addressed prepared feature bundles.

Existing capture manifests, blobs, sources and artifacts are never overwritten.
Reusing an identical capture is idempotent; changed content at the same origin
or a duplicate batch is rejected. The runner refuses publication when free
space is below `--min-free-bytes` (default 1 GiB). Source and artifact files
written before a rejected publication are content-addressed and are not listed
as published captures; only `index.jsonl` published events define captures.

The working DB is mutable private lineage state, not an official store. Restore
and rollback use the unchanged main DB plus a prepare refresh; the main DB hash
is recorded before and after each run. No automatic pruning/deletion policy is
applied to the official stores; they remain intact for the final review and
retention decision.

## Candidate and code freeze

The runner verifies the candidate freeze manifest before serving:

- lineup `released_comparator`, `direct`, `forest`; lead `forest`,
- released version `quarter-role-closing-6`,
- direct artifact files and the direct fold-6 calibration file hashes,
- forest artifact file hashes.

It records hashes of all production Python modules, the live-capture and
serving scripts, and the Stage 2 freeze/package manifests, plus the Git commit.
Live capture refuses to proceed if critical code files have uncommitted changes.
The core refresh/coverage conflict fix is committed separately before live use.

## Serving and publication checks

- All certified forecast opportunities for eligible target games are served,
  including frozen fallback cases.
- The released comparator is invoked through its production-equivalent
  provider path. A deterministic subset of cases (or all with `--verify-all`)
  is independently checked against direct `production_forecast`.
- Direct and forest fold-6 artifacts are invoked with their declared
  calibration/artifact metadata.
- Excluded arms are represented as explicit missing-arm records with reasons.
- Capture publication verifies the content id, pre-tip rule, input hashes,
  source/artifact presence and index hash before and after writing.
- Rehearsal publications are labelled non-official and cannot count as scored
  evidence.

## Scheduling decision

No scheduled task has been created. The reviewer decision and the harness rule
require an explicit scheduled-task request before a daily trigger is
configured. Live capture therefore remains an operator-run command using
`prepare` before the batch and `capture` at/around 00:00 UTC until that
authorization is supplied or a new future window is frozen.
