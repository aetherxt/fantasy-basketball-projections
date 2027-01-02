# Part I Fix 4 live run — data rebuild, v2 H24 capture and v1 regrade

**Date (UTC):** 2027-01-01/02
**Follows:** [Fix 4 successor protocol report](part-1-fix-4-successor-protocol-20270101-161958Z.md) ·
[Fix 4 handoff](prospective-2027/part-1-fix-4/handoff.md) ·
[implementation-agent notes](../plan/implementation-agent.md)
**Protocol:** v2 `5fd85b119a4096ef984f0afe238e732d67c4558029949e0caf20ae079e52bb93`
(`rulesSha256 e569279a…`, frozen `2027-01-01T16:19:58Z`, first eligible slot
`2027-01-01T18:00:00Z`); archived v1 `41e92e5d…` unchanged.

## What was done

The checkout initially had no `data/` tree, so the Fix 4 live steps were
blocked. The local data was rebuilt from reachable public sources and the
live steps were executed:

1. **Data fetch and offline refresh** via
   [fetch_local_data.py](scripts/fetch_local_data.py) (Sleeper saved inputs +
   archive Parquet + synthesized `schedule.json`) and
   `python -m model refresh --offline --archive-dir data/archive`.
   All local data now lives inside this checkout's gitignored `data/` tree
   (`data/archive/`, `data/sleeper/`, `data/schedule.json`,
   `data/fetch-report.json`, `data/player-projections.sqlite3`, snapshots and
   stores); the inputs were initially fetched to the parent Documents folder
   and moved into `data/` on 2027-01-02. Result:
   `data/player-projections.sqlite3` (233,627,648 bytes; 45,687 appearances,
   3,470 team-games, 2,460 final-coverage rows, archive through 2026-12-31;
   game `0022600482` verified final and complete). The consistent capture
   snapshot is
   `data/eval/prospective-2027/working/pretip-v2-20270101T2200Z.sqlite3`
   (SHA-256 `dfc8c5be…`).
2. **Locally reconstructed diagnostic prior pool.** The archived Task 2 prior
   pickle was absent; a local diagnostic-block pool was rebuilt from the
   rebuilt DB at the declared prior-fit origin `2026-12-09T12:00:00Z`
   (`known_from` backdated for rows before the origin; bios absent so
   `rookiePoolStatus=fallback_league_pool`). SHA-256
   `312705d8…` (archived Task 2 pool `2392b9ed…`). The pickle and its
   re-pinned metadata live under
   `data/eval/prospective-2027/working/priors-local/`
   (`diagnostic-local.pkl`, `prior-pools-local.json`, copy in the live
   evidence directory); the default archived path was left absent so nothing
   pretends to be the pinned Task 2 artifact, and capture/preflight/resume
   received explicit `--prior-pool`/`--prior-pool-meta` arguments. This is a
   documented limitation, not the archived Task 2 artifact.
3. **Live v2 H24 capture** for the next eligible slot
   `H24@2027-01-01T22:00:00Z` (game `0022600493`, target `2027-01-02`):
   preflight `ok=true` (45 eligible cases / 90 expected rows, 23.3 min inside
   window, before tipoff); capture `published` with real wall-clock
   issue/commit `2027-01-01T22:26:10Z`, `clockMode=live`, `diagnostic=false`,
   `withinPublicationWindow=true`, `lateIssuance=false`,
   `qualifiesForRelease=true`; 90 rows appended (baseline 44 fallback + 1
   abstained, candidate 45 issued, 0 official zeros). Store SHA-256s: records
   `0d901e33…`, capture manifest `1c168f95…`, universe `94f3ac22…`, store
   manifest `a5f8e8a4…`.
4. **Replay verification**: `resume` returned `replayed`, appended 0, same
   record bytes (`0d901e33…`), preserving original issue/commit evidence
   (`actualCommitUtc=22:26:10Z`, commit evidence
   `captureManifest.slot.actualCommitUtc`, `qualifiesForRelease=true`).
5. **v2 grade** (pending outcomes): grade `grade-e1c3ff80677e99e8`, label
   package `lbl-5ac143ad0074a8af`; protocol checks consistent against v2; 45
   full/primary eligible cases, 45 pending outcomes, 0 matched/release pairs,
   `releaseConclusion=pending_no_verified_played_outcomes`,
   `activationAllowed=false`. Store/scoring/leakage/provenance-consistency
   checks pass, but each baseline record is denied release on **calibration
   provenance** (`non_authoritative_uncalibrated_diagnostic`): the rebuilt DB
   has no archived calibration artifacts/pooled maps, so the baseline served
   its uncalibrated fallback. Live component fallbacks extracted:
   closing 39 applied / 6 unavailable, role 44/1, matchup 45/0, injury n/a 45;
   44 fallback + 1 abstained.
   Accountancy: 1 captured slot/45 cases; 0 derived missed in-study slots
   (the earlier `18:00Z` slot game `0022600492` has no captured cases/labels,
   so it is not label-derivable); predecessor gap 10 slots/1 captured v1/
   9 uncaptured/350 known uncaptured cases; missed slots never enter
   denominators or gates.
6. **Original-pair v1 regrade** from the tracked immutable first-pair
   evidence (reconstructed scratch store; hashes matched
   `store-sha256-at-grade.txt`: manifest `3eff6ebd…`, records `5ec4d121…`,
   universe `0fb1cb67…`, capture-manifest `ede0cc5a…`), archived v1 protocol
   + rebuilt DB: label package `lbl-07da86cccbd6b07a`, grade
   `grade-7603562ab76bdf77`; protocol checks consistent against v1; 48 cases;
   **27 verified played, 21 missing, 0 pending**; 27 matched pairs and
   **27 release-eligible pairs**; `releaseConclusion=pending_headline_minimum`;
   `activationAllowed=false`; no release denials for eligible pairs. The 21
   missing outcomes are roster players absent from the archive's status/box
   rows for game `0022600482` (archive status has 35 rows: 27 played,
   8 inactive); the original DB snapshot had broader DNP evidence.

## Second v2 live slot — `H24@2027-01-02T00:00:00Z`

After the first capture, the next eligible H24 origin was
`2027-01-02T00:00:00Z` (games `0022600494`/`0022600495`, target `2027-01-03`).
Preflight `ok=true` (85 eligible cases / 170 rows, 10.8 min before origin,
within window, before tipoff). Capture published at issue/commit
`2027-01-01T23:52:00Z` on the live wall clock (`clockMode=live`,
`diagnostic=false`, `withinPublicationWindow=true`, `lateIssuance=false`,
`qualifiesForRelease=true`; 170 rows appended; baseline 82 fallback + 3
abstained, candidate 85 issued, 0 official zeros; records SHA-256
`78e0b24e…`). Resume replayed with 0 appended, same record bytes and original
issue/commit evidence preserved.

Cumulative v2 grade for the two-slot store: `grade-951f961f5b9d0f81`
(`lbl-de38f20263c1e6d0`), protocol consistent against v2; 130 full/primary
eligible cases (45 + 85), 130 pending outcomes, 0 matched/release pairs,
`pending_no_verified_played_outcomes`; accountancy captured 2 slots/130 cases,
0 derived missed in-study slots, predecessor gap unchanged; baseline
calibration provenance still denies release
(`non_authoritative_uncalibrated_diagnostic`). Evidence is in
`live-20270101/v2-slot2/` and `live-run-summary.json` (`v2LiveCaptureSlot2`);
the first-slot artifacts remain for history.

## Slots 3 and 4 — `2027-01-02T00:30:00Z` and `2027-01-02T01:00:00Z`

Two further eligible windows were captured while open, reusing the pinned
snapshot/store/prior pool:

- **`H24@2027-01-02T00:30:00Z`** (game `0022600496`, target `2027-01-03`):
  preflight `ok=true` (48 cases/96 rows, 19.75 min after origin, within
  window); capture published at issue/commit `2027-01-02T00:51:45Z`
  (`clockMode=live`, `qualifiesForRelease=true`, 96 rows; baseline 46 fallback
  + 2 abstained, candidate 48 issued; records SHA-256 `4be59770…`). No
  separate resume run was recorded for this slot; the cumulative store replay
  and grade covered it.
- **`H24@2027-01-02T01:00:00Z`** (games `0022600497`/`0022600498`, target
  `2027-01-03`): preflight `ok=true` (99 cases/198 rows, 7.35 min before
  origin, within window); capture published with **distinct** issue
  `2027-01-02T00:55:24Z` and commit `2027-01-02T00:55:25Z`
  (`clockMode=live`, `qualifiesForRelease=true`, 198 rows; baseline 95
  fallback + 4 abstained, candidate 99 issued; records SHA-256
  `32adb9b3…`); resume replayed with 0 appended and original issue/commit
  preserved.
- **Cumulative four-slot grade:** `grade-ae2c936830217551`
  (`lbl-a4e7a47e1a67752c`), protocol consistent against v2; captured slots
  `22:00Z`, `00:00Z`, `00:30Z`, `01:00Z`; **277** primary eligible cases /
  277 pending outcomes; 0 matched/release pairs; accountancy captured 4
  slots/277 cases, 0 derived missed in-study slots, predecessor gap unchanged;
  baseline calibration provenance still denies release
  (`non_authoritative_uncalibrated_diagnostic`). Evidence:
  `live-20270101/v2-slot3-4/` and `live-run-summary.json`
  (`v2LiveCaptureSlot3`, `v2LiveCaptureSlot4`, `v2LiveCaptureMulti`).

## Evidence retained

`implementation/prospective-2027/part-1-fix-4/live-20270101/`
(`live-run-summary.json` has all digests and counts):

- `fetch-report.json` — fetched archive/Sleeper/schedule inputs and digests.
- `prior-pools-local.json` — locally re-pinned prior-pool metadata.
- `v2/` — first-slot (`22:00Z`) preflight, capture and replay reports; capture
  manifest, universe, store manifest/records/append-log; first-slot grade
  manifest, scorecard and tables, label manifest, grade log.
- `v2-slot2/` — second-slot (`2027-01-02T00:00:00Z`) preflight, capture and
  replay reports; cumulative two-slot capture manifest, universe, store
  manifest/records/append-log; cumulative grade manifest, scorecard and
  tables, label manifest, logs.
- `v2-slot3-4/` — third/fourth-slot (`00:30Z`, `01:00Z`) preflight, capture
  and replay reports; cumulative four-slot capture manifest, universe, store
  manifest/records/append-log; cumulative four-slot grade manifest, scorecard
  and tables, label manifest, logs.
- `v1/` — ingest/grade logs, grade manifest, scorecard and tables, label
  manifest.

Live data stays under the gitignored `data/` tree
(`capture-v2/`, `grading/`, `working/`, `reconstructed-v1/`,
`data/eval/prospective-2027/working/priors-local/diagnostic-local.pkl`, with
its `prior-pools-local.json`); the tracked
first-pair evidence under `implementation/prospective-2027/part-1-task-3/first-pair/`
and `part-1-task-4/first-pair/` is byte-unchanged.

## Remaining open items (external artifacts / future events)

- A **release-eligible v2 baseline** needs the archived calibration
  artifacts/pooled maps (or the original DB history that produced them); the
  current live capture is valid in timing/store/universe/protocol terms but
  the baseline is an uncalibrated fallback. No release is claimed.
- v2 outcomes for target `2027-01-02` are pending until the archive advances;
  re-fetch with `--force`, refresh a fresh snapshot, and regrade the same
  store. A fresh snapshot is also required before any later v2 capture (the
  v2 store pins its DB snapshot).
- The missed in-study `18:00Z` slot is not derivable from labels while
  uncaptured; a capture-manifest `expectedSlots` enhancement (or protocol
  revision) would record it before labels exist.
- Real rotation v2 regeneration + Part II.6 rerun (replay coverage DB absent)
  and real Task 2/Part II.1 reruns (predictions/prior pickle/run sources
  absent) remain blocked as recorded in
  `part-1-fix-5/rotation-version-gate.json` and
  `evaluation-run-20261230/online-role-updates/fix5-prior/correction-record.json`.
