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

- A live batch's target date is the UTC date of the batch. Its refresh may
  start during the prep window 22:30-23:59 UTC on the preceding date; the
  shared origin/freeze is the batch date's 00:00 UTC or the post-refresh
  completion time if later. Starts from 00:00-00:30 UTC target the current
  date. See "Operational refresh lead time" below.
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

### Operational refresh lead time (added after the first prepare measurement)

The ordinary production refresh recomputes the prefix form/role/closing models
and the full user-facing snapshot on every refresh. The live preparation run on
2026-12-28 took **3,033.1 s (50.5 min)** including both archive partitions; the
heavy model/snapshot fitting alone took roughly 28 minutes. A full refresh
started at 00:00 UTC would therefore not reliably freeze and publish within the
per-game H24 +/-30-minute window.

The live runner therefore begins the refresh during a prep window before the
nominal UTC midnight: starts from 22:30-23:59 UTC target the next UTC date, and
starts from 00:00-00:30 UTC target the current date. The completed refresh
state is held unchanged until the batch date's **00:00 UTC** (or until the
refresh completes, if later). The shared origin is that freeze time. All raw
source observations precede the freeze and their actual retrieval times are
recorded; no post-origin source data are used. The H24 per-game check still
requires both the origin/freeze and completed publication to be within 24h
+/-30m of tipoff and publication before tipoff. A batch that misses this
window is not backfilled.

This is a deliberate conservative timing decision: the snapshot can be older
than a hypothetical literal 00:00 fetch by the refresh runtime, but every
observation was known before the origin and the origin/publication window is
met. A start earlier than 23:00 UTC gives additional margin for a slow
refit/first run; the operator should start around 23:10 UTC for a normal warm
run. This decision was made under the delegated authority to document
operational decisions; it does not change the H24 window or the origin-known
rule. If a future reviewer requires raw source retrieval at the exact origin,
the refresh path would need a persistent prefix-fit/snapshot cache or a
different approved serving path before that can be satisfied.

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
- **Sleeper user:** only the identity projection (`user_id`, `display_name`,
  `username`, `is_bot`) is retained; account/email/session fields are redacted.
  Raw hashes and retrieval times are logged.
- **Sleeper player directory and NBA injury report index/PDF:** retained as
  source snapshots (they contain no observed game outcomes); raw hashes and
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
  including frozen fallback cases. An included arm can legitimately return no
  score draws for an individual forecast opportunity (for example, a player
  with no played history). The runner records that case/arm as an explicit
  `missing` arm with the coverage reason (`NO_SCORE_DRAWS:<reason>`) and keeps
  the case in the capture; it does not abort the whole batch. A serving
  exception is recorded as `SERVING_ERROR:<Type>` with the same explicit
  missing status. At least one present case is required for each included arm
  before the batch can be published.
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
