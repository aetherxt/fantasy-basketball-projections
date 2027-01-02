# Implementation-agent notes: local data, rebuilds, and workflow

Audience: the implementing agent working in this checkout (and any future agent
asked to refresh or rebuild the project's local data). Keep this file next to
[workflow.md](workflow.md) and [runbook.md](runbook.md); it records the
data-acquisition path that actually works from this environment plus
workflow-adjacent notes worth carrying between sessions. For moving or
reconciling the local tree between machines, use the [DB and data
consolidation plan](db-consolidation.md).

## 1. What is local-only (gitignored) and why the checkout starts empty

The project's runtime data lives under the gitignored `data/` tree inside this
checkout; a fresh checkout therefore has **no** database, capture store,
replay database or Task 2 artifacts.

- `.gitignore` ignores `/data/` and `*.sqlite3` (plus `*.sqlite3-wal`,
  `*.sqlite3-shm`). `git check-ignore` confirms every live path under
  `data/eval/...` and `data/player-projections.sqlite3` is ignored by
  `/data/`; no `data/` file was ever committed (`git log --all -- data/` is
  empty).
- **Data-location rule (2027-01-02): all local data lives inside the session
  workspace under `<project>/data/` (gitignored), never in the parent
  `/home/aether/Documents` folder.** `sources.PROJECT_ROOT` is this checkout;
  `sources.DATA_ROOT = PROJECT_ROOT / "data"` is the canonical data root;
  `sources.WORKSPACE_ROOT` remains the parent path only for historical
  sibling-workspace links (`fantasy-web`, `research`), which are not data.
  The offline refresh reads saved Sleeper inputs from
  `data/sleeper/<league>/` and the schedule fallback from
  `data/schedule.json`; the archive directory is `data/archive/`. The
  `model/subagent_work/data` symlink points to `../../data` (this checkout's
  data tree). Loaded layout: `data/player-projections.sqlite3`,
  `data/archive/`, `data/sleeper/1411448359499075584/`, `data/schedule.json`,
  `data/fetch-report.json`, `data/eval/...`. (The initial 2027-01-01 fetch
  happened in the parent Documents folder; everything was moved into
  `<project>/data/` on 2027-01-02 and the old external folder removed.)
- Historical evidence copies are tracked and immutable: the first-pair
  records/manifests/universe are under
  `implementation/prospective-2027/part-1-task-3/first-pair/`
  (`SHA256SUMS.txt` verifies 18/18), and pending-grade evidence under
  `implementation/prospective-2027/part-1-task-4/first-pair/`. Task 2 case
  manifests/labels/scorecards are tracked under
  `implementation/evaluation-run-20261230/online-role-updates/`. The
  `implementation/artifacts/historical-work-archive/completed-work.zip` bundle
  and the old `archive/fantasy-projections/pre-git-work-20261222/` directory
  are ignored/external and absent here.

## 2. What is reachable from this environment (checked 2027-01-02 UTC)

| Source | Status | Notes |
| --- | --- | --- |
| `https://api.sleeper.app/v1` | reachable (200) | league `1411448359499075584`, users/rosters, `/players/nba` (~2.5 MB), `/user/aetherxt`. Current league `season` is `"2026"` (NBA season end year `2027`). |
| `https://basketball-data.billmill.org/nba/stats` | reachable (200) | Public NBA Parquet archive: `player_game_logs`, `player_game_status`, `game_rotations`, `game_events`, `injury_report`, `team_game_logs`, plus `games` and `schedule` per `season=<end-year>`. Season partitions 2025/2026/2027 exist; 2027 data was current through **2026-12-31** (verified finals for game `0022600482` are present), `schedule` through `2027-04-11`. |
| `https://cdn.nba.com/static/json/...` | **403** | Blocks official schedule (`staticData/scheduleLeagueV2_1.json`), scoreboard and box scores from this IP. |
| `https://www.nba.com/players/injury-report` and `https://ak-static.cms.nba.com/...` | **403** | Official injury-report HTML/PDF fetch is unavailable; online refresh treats this as `source_unavailable` and falls back to archive/durable reports. |

Consequences:

- Use `--offline` refresh with the archive directory (`data/archive`) plus
  the synthesized `data/schedule.json`; do not rely on `cdn.nba.com` or the
  injury-report PDF endpoints.
- The archive is current **through the previous Eastern day**; games played
  after its latest partition date are not final yet. For a same-day live
  capture, that is fine: origin-known inputs (schedule, rosters, durable
  injury replay) are what the pre-tip capture consumes. A fresh verified-finals
  DB snapshot for a later regrade needs the archive to have advanced (rerun
  the fetch + refresh then).

## 3. Rebuilding the local data from scratch

Run from the project root with the pinned interpreter:

```sh
cd /home/aether/Documents/fantasy-basketball-projections
export PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
PY=model/.venv/bin/python

# 1. Fetch Sleeper saved inputs, archive Parquet partitions and synthesize the
#    NBA schedule payload; everything is written under this project's
#    gitignored data/ tree.
$PY implementation/scripts/fetch_local_data.py \
  --json-out data/fetch-report.json

# 2. Build a fresh database through the normal offline refresh path.
$PY -m model --db data/player-projections.sqlite3 refresh \
  --league 1411448359499075584 --username aetherxt \
  --offline --archive-dir data/archive
```

Nothing is written to `data`; all data folders live in
`<project>/data/`.

`fetch_local_data.py` writes:

- `data/sleeper/1411448359499075584/league-2026.json`
  and `rosters.json` (the `saved_inputs` shape: `{"rosters":[{roster_id,
  owner_id, username, players:[{player_id,name,nba_team,roster_slot}]}]}`;
  Sleeper user IDs map to `display_name` such as `aetherxt`).
- `data/archive/fantasy-{table}-{season}.parquet` for
  `player_game_logs`, `player_game_status`, `game_rotations`, `game_events`,
  `injury_report`, `team_game_logs` (the `--archive-dir` contract), plus
  `raw-schedule-{season}.parquet`.
- `data/schedule.json` in the
  `leagueSchedule.{seasonYear,weeks,gameDates[].games[]}` shape expected by
  `model.schedule.parse_nba_schedule`: regular-season `002...` games, UTC
  tipoff, ET game date, status (`final`=3, `scheduled`=1), Monday-anchored
  `weekNumber`/`weeks` (week 1 = Monday of the first regular-season week;
  verified against `model/fixtures/task5/nba_schedule_raw.json`: week 8 starts
  2026-12-07 and week 11 covers 2026-12-28..2027-01-04 for 2026-27), and team
  blocks built from `model.advanced_stats.TEAM_ABBR_TO_ID` plus the static
  team-name table in the script.
- `data/fetch-report.json`: paths (project-relative), byte counts,
  SHA-256 digests and counts for every fetched/built input.

Notes and caveats:

- `fetch_local_data.py` skips existing archive files unless `--force` is
  passed. For a **data update**, re-run with `--force` (or delete the target
  `fantasy-*.parquet` / `raw-schedule-*.parquet` files) and re-run refresh.
- Season labels: archive `season=2027` is the NBA 2026-27 season (started
  2026-10-20, ends 2027-04-11); Sleeper league `season` is the start year
  `"2026"`, so `seasonEndYear = int(season) + 1 = 2027`. A new season needs
  `--seasons <end-1> <end>` and a fresh lease on the league/username inputs.
- The offline refresh imports archive seasons `(2027-1, 2027)` = 2026 and 2027
  by default (`_import_archive`), plus all regular-season games from
  `schedule.json`; it skips NBA CDN and injury-PDF fetches and skips live
  Sleeper injury snapshots. Injury replay therefore comes from the archive
  `injury_report` table plus durable replay rows. Official zeros may be sparse
  if archived reports do not link to games; do not fabricate them.
- Refresh is heavy (archive import for two seasons: ~13k+30k player rows,
  ~16 MB events, closing/period reconciliation) and took several minutes;
  watch `data/player-projections.sqlite3-wal` growth rather than assuming a
  hang. The refresh lock file is `data/player-projections.refresh.lock`.
- Do not reuse the v1 private snapshot hash (`a5ec3230…`) or the first-pair
  store pin for v2 capture: a rebuilt DB has a new SHA-256. `capture` checks
  the store's pinned DB snapshot (`_check_db_pinned`), so v2 capture must use
  the new `capture-v2/` store (or a new protocol/store version); never mix
  snapshots into the old store.

### Verifying the rebuilt database

```sh
$PY - <<'EOF'
import sqlite3
con = sqlite3.connect("data/player-projections.sqlite3")
for table in ("appearances", "team_games", "final_game_coverage",
              "schedule_revisions", "snapshots", "people"):
    try:
        n = con.execute(f"SELECT COUNT(*) FROM {table}").fetchone()[0]
    except sqlite3.Error as error:
        n = f"missing: {error}"
    print(f"{table}: {n}")
print("verified finals sample:",
      con.execute("SELECT game, date, verified_final, box_complete, "
                  "player_coverage_complete FROM final_game_coverage "
                  "WHERE game='0022600482'").fetchall())
print("max appearance date:",
      con.execute("SELECT MAX(date) FROM appearances").fetchone())
EOF
```

Expected after the 2027-01-02 rebuild: appearances cover through 2026-12-31;
game `0022600482` (target 2026-12-31, the v1 first-pair game) is
`verified_final=1` with complete box/player coverage; `schedule.json` carries
the 2027-01-01/02 games so the next H24 slot can be preflighted.

## 4. Using the rebuilt data for the blocked Part I steps

Once `data/player-projections.sqlite3` exists, the Fix 4 commands in
[prospective-2027/part-1-fix-4/runbook-v2-commands.md](../implementation/prospective-2027/part-1-fix-4/runbook-v2-commands.md)
apply, with two practical notes:

1. **Original-pair v1 regrade (no live v1 store needed).** The v1 first-pair
   records/universe/manifests are tracked under
   `implementation/prospective-2027/part-1-task-3/first-pair/`. Reconstruct a
   scratch v1 store by copying `store-manifest.json` →
   `store/manifest.json`, `forecast-records.jsonl` and `append-log.jsonl` into
   a `store/` directory, then run `pretip_grade ingest-labels` and `grade`
   with `--store <scratch>/store --universe <tracked universe.jsonl>
   --capture-manifest <tracked capture-manifest.json> --db
   data/player-projections.sqlite3 --protocol
   implementation/prospective-2027/protocol/protocol.v1-frozen-20261230T220657Z.json`.
   Do **not** overwrite the tracked capture copies; if the tracked
   capture-manifest's `storeDir` points at the absent live path, grading uses
   the explicit `--store`/`--universe`/`--capture-manifest` arguments and
   `load_capture_inputs` hashes the supplied bytes. Expect 48 played outcomes
   for the 48 cases, 47 matched/release pairs (baseline has one abstained
   debut), and `pending_headline_minimum`; the original pending grade evidence
   is preserved in `implementation/prospective-2027/part-1-task-4/first-pair/`.
2. **v2 live capture.** Use a **fresh copy** of the rebuilt DB as the
   consistent snapshot (store pins its SHA); do not write to the DB used for
   capture. The frozen v2 protocol declares `firstEligibleSlotUtc =
   2027-01-01T18:00:00Z`; capture must use the actual wall clock within
   ±30 min of the chosen slot origin and strictly before tipoff, with no
   `--now`, `--fixture-clock` or `--allow-outside-window`. Check the next H24
   origins from `data/schedule.json` or the archive schedule table
   (`origin = tipoff - 24h`); if the nominal first slot has passed, any later
   H24 origin ≥ `firstEligibleSlotUtc` is eligible without re-freezing, and
   uncaptured earlier slots are reported as missed in
   `scorecard.coverage.accountancy` (never backfilled).
3. **Rotation v2 regeneration + II.6.** Needs the replay coverage DB at
   `data/eval/20261229/dec16-29/working/coverage.sqlite3` (a historical
   snapshot built from the Dec 16-29 evaluation; not the fresh DB). That
   snapshot is not reconstructible from the current archive because it
   reflects the Dec 29 refresh vintage; if it is unavailable, keep the
   archived v1 rotation package untouched (`reuseAllowed=false`) and record
   the blocker. The builder accepts `--db`, `--out`, `--fixture-root` and
   `--replace-fixture`; see
   `implementation/prospective-2027/part-1-fix-5/rotation-version-gate.json`.
4. **Task 2 / Part II.1 reruns.** Need `data/eval/20261230/online-role-updates/`
   (`priors/diagnostic.pkl`, `predictions/predictions-merged.npz`,
   `cases/*.jsonl.gz`) and the `data/eval/20261229/dec16-29/refresh-runs/...`
   sources; those are historical run artifacts, not rebuilt by the fresh
   archive. The legacy/archived reproduction path is pinned with
   `--prior-update-rule v1_double_empty` (default in the archived scripts).

## 5. Workflow-adjacent notes for future sessions

These are the things that cost time or caused near-misses and are worth
keeping:

- **Concurrent sessions share this working tree.** During the Part I.5 work a
  second coordinator session ran Part II Tasks 2-3 in the same checkout.
  Before staging, check `git status --short` and stage **explicit paths**; never
  `git add -A`. Leave other sessions' untracked paths out of your commit. A
  coordination note lives at
  `implementation/prospective-2027/coordinator/part-1-fixes-coordination-note.md`.
- **Avoid history rewriting.** `git commit --amend` was rejected by the
  operator during this work; record follow-up corrections (e.g. the commit
  hash in a merge report) with an ordinary small follow-up commit.
- **Root docs are shared.** `plan/tasks.md`, `plan/next-model-improvements-legacy.md`,
  `plan/runbook.md`, `plan/plan.md`, `implementation/README.md`, `tests/README.md`
  and `implementation/prospective-2027/coordinator/merge-log.md` are touched by
  multiple sessions. Re-read immediately before applying a patch and keep
  edits to your own sections.
- **Preserve frozen/archived evidence bytes.** Never edit frozen protocol
  bytes, label packages, grade directories, archived comparison evidence,
  fixture bytes, or `SHA256SUMS`/sidecar files to make a check pass. Create a
  new versioned artifact and record the old one as archived/superseded
  (`reuseAllowed=false`). Verify with `model.fixture_integrity verify` and the
  per-task hash manifests.
- **Synthetic versus real evidence must stay labelled.** Synthetic test DBs,
  fixtures and rehearsals are useful for data-free verification but never
  substitute for real diagnostics; write the blocker honestly (see
  `part-1-fix-5/rotation-version-gate.json` and the Fix 4 handoff).
- **Bounded synthetic SQLite in Git.** `*.sqlite3` is ignored; the Fix 5a
  rehearsal DB (`implementation/prospective-2027/part-1-fix-5/rotation-synthetic/synthetic-coverage.sqlite3`,
  1.16 MB) was force-added with `git add -f` so the version-gate tests pass in
  a clean checkout. Keep any future tracked SQLite synthetic, small,
  deterministic and labelled; do not force-add real data.
- **Pinned interpreter and environment.** Tests and commands use
  `model/.venv/bin/python` (Python 3.14, NumPy 2.6.0, PyArrow 27.0.0 in this
  environment) with `PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1
  OMP_NUM_THREADS=1`. System `python3` has no NumPy/PyArrow.
- **Auto-review/service flakiness is not a test failure.** Tool calls
  occasionally fail with `auto-review` 500/timeouts or because a large JSON
  output hits the reviewer's token limit; redirect verbose output to a log file
  and print a compact summary. Re-run the call rather than treating it as a
  code failure.
- **Live clock constraints for H24 capture.** H24 origin = origin-known tipoff
  − 24 h. Capture is accepted only within ±30 min of the origin, strictly
  after `frozenAtUtc`, and strictly before tipoff, on the **real** wall clock
  (the pre-write issue and post-append commit both matter). Plan the data
  rebuild before a window opens: a full offline refresh takes several minutes
  and the next slot may be only tens of minutes away. If a window passes,
  pick the next H24 origin ≥ `firstEligibleSlotUtc`; missed slots are recorded
  in the scorecard's accountancy section, not retro-published.
- **First-pair facts to keep straight.** The v1 first pair is slot
  `H24@2026-12-30T23:00:00Z` / game `0022600482` (SAC-BKN), issue
  `2026-12-30T23:01:03Z`, 48 cases / 96 records, baseline 47 fallback + 1
  abstained, candidate 48 issued, pre-final grade `grade-d0dd6f6d3bf03bd3`
  (pending), labels `lbl-53f1c103da8754a4`; archived v1 protocol SHA-256
   `41e92e5d…`. Successor v2 protocol SHA-256 `5fd85b11…` (`rulesSha256
  e569279a…`, frozen `2027-01-01T16:19:58Z`, `firstEligibleSlotUtc
  2027-01-01T18:00:00Z`) captured its first live slot
  `H24@2027-01-01T22:00:00Z` (game `0022600493`, 45 cases / 90 records,
  issue/commit `2027-01-01T22:26:10Z`, 44 baseline fallback + 1 abstain,
  45 candidate issued; grade `grade-e1c3ff80677e99e8`, label package
  `lbl-5ac143ad0074a8af`, 45 outcomes pending; release denied on baseline
  calibration provenance because the rebuilt DB lacks archived calibration
  artifacts). The v1 original pair was regraded from tracked evidence with
  the rebuilt DB: grade `grade-7603562ab76bdf77`, label package
  `lbl-07da86cccbd6b07a`, 27 verified played / 21 missing, 27 release-eligible
  pairs, `pending_headline_minimum`. Evidence is in
  `implementation/prospective-2027/part-1-fix-4/live-20270101/` and
  `implementation/part-1-fix-4-successor-protocol-live-run-20270102.md`.
- **Update this file when you learn something durable.** Add the exact
  commands, paths, digests, timings and gotchas from any future data refresh
  or live capture run here (or in the linked handoff and link it from here) so
  the next session does not repeat the reconnaissance.

## 6. Data-update log — 2027-01-01/02 rebuild and live run (what actually happened)

This is the concrete record of the rebuild that unblocked the Part I live
steps after the checkout started with no `data/` tree. Repeat the section 3
commands for future updates; expect the same gotchas.

### 6.1 Inputs fetched and digests

- `implementation/scripts/fetch_local_data.py --json-out
  data/fetch-report.json` — wrote 14 archive
  partitions (`player_game_logs`, `player_game_status`, `game_rotations`,
  `game_events`, `injury_report`, `team_game_logs`, plus raw `schedule`, for
  seasons 2026 and 2027), saved Sleeper inputs (league `season="2026"`,
  8 rosters, 2,177 players in the directory) and `data/schedule.json`
  (1,230 regular-season games: 505 final, 725 scheduled, first 2026-10-20,
  last 2027-04-11, 26 Monday-anchored weeks; SHA-256
  `e24b9a116ba54b804e4e679974d3cd31129d1fde8f860265684e4841e9052d26`).
- Archive 2027 data covered through **2026-12-31**; game `0022600482`
  (v1 first-pair game) was `verified_final=1`, `box_complete=1`,
  `player_coverage_complete=1`, `coverage_status=complete`.
- Offline refresh: `model --db data/player-projections.sqlite3 refresh
  --league 1411448359499075584 --username aetherxt --offline
  --archive-dir data/archive` ran **~32 minutes**
  (21:27→21:59Z), peak WAL ~222 MB, final DB 233,627,648 bytes; wrote
  `appearances` 45,687, `team_games` 3,470, `final_game_coverage` 2,460,
  `schedule_revisions` 1 (`sched-2026-da355b4e5b342b0a`, known from
  `2027-01-01T21:27:37Z`), `snapshots` 1, `injury_report_editions` 1,283,
  max appearance date `2026-12-31`.
- Consistent capture snapshot: copied the DB to
  `data/eval/prospective-2027/working/pretip-v2-20270101T2200Z.sqlite3`
  (SHA-256 `dfc8c5be4117d71d6658cff4480b1d42999a17330421d361f9a437b5072415ea`).

### 6.2 Prior-pool reconstruction (needed for capture/preflight)

`model.pretip_serving` requires `data/eval/20261230/online-role-updates/priors/diagnostic.pkl`
(the archived Task 2 diagnostic-block prior pool). It is not tracked and could
not be rebuilt byte-identically because the replay DB, `player-bios/bios.jsonl.gz`
and Task 2 prior-pool pickle are absent. What was done instead:

1. Copy the rebuilt DB to scratch; set `appearances.known_from =
   date || 'T23:59:00Z'` for rows dated before `2026-12-09` so
   `replay_origin.EvidenceIndex` can serve the historical prior-fit origin
   `2026-12-09T12:00:00Z` (fresh rows otherwise all carry the refresh issue
   time and are excluded).
2. Call `oe.fit_prior_pool(histories, cutoff_day, pace, bios={},
   final_rows=oe.final_rows_by_player(db, through='2026-12-08'))` with
   the diagnostic block (`start=2026-12-16`, `priorFitOrigin=2026-12-09T12:00:00+00:00`),
   `policy="strict"`, `calibration_mode="none"`, `include_team=True`, other
   evidence toggles `False`.
3. Result: 673 histories/players, `rookiePoolStatus=fallback_league_pool`
   (bios absent), 8,891,010 bytes, SHA-256
   `312705d85945ba55d382e3ed76106a8b6e4d71dfee3496e1fbb6b72844e28518`
   (archived Task 2 pool was `2392b9ed164294d5ba61290f48a5c64b764828e41eed18b4d574697f1b8087c9`).
4. Write the pickle and a local re-pinned metadata file under
   `data/eval/prospective-2027/working/priors-local/`
   (`diagnostic-local.pkl` and `prior-pools-local.json`; the metadata is a
   copy of the tracked `prior-pools.json` with `blocks.diagnostic.sha256`
   updated and an `archivedTask2Sha256` + `localReconstruction` note), keep
   the default archived path absent so nothing pretends to be the pinned
   Task 2 artifact, and pass
   `--prior-pool data/eval/prospective-2027/working/priors-local/diagnostic-local.pkl
   --prior-pool-meta data/eval/prospective-2027/working/priors-local/prior-pools-local.json`
   to `preflight`/`capture`/`resume`.

**Treat this as a locally reconstructed Task 2 prior pool, not the archived
one.** The store manifest records the new hash; the v2 protocol's candidate
fit-cutoff floor (`2026-12-09T12:00Z`) is satisfied and no post-cutoff data
enters the fit, but a release claim should disclose the substitution and the
missing rookie pool. If the original pickle or Task 2 artifacts are restored,
use them instead and re-pin accordingly.

### 6.3 Live v2 capture, replay and grade

The next eligible H24 origin after the freeze was `2027-01-01T22:00:00Z`
(game `0022600493`, tipoff `2027-01-02T22:00:00Z`). The earlier
`2027-01-01T18:00:00Z` slot (game `0022600492`) had already passed, so it is a
missed v2 slot; it is not label-derivable while uncaptured (see 6.5).

```sh
DB=data/eval/prospective-2027/working/pretip-v2-20270101T2200Z.sqlite3
CAP=data/eval/prospective-2027/capture-v2
POOL=data/eval/prospective-2027/working/priors-local/diagnostic-local.pkl
META=data/eval/prospective-2027/working/priors-local/prior-pools-local.json

$PY -m model.pretip_capture preflight --origin 2027-01-01T22:00:00Z --slot H24 \
  --db "$DB" --capture-root "$CAP" \
  --protocol-file implementation/prospective-2027/protocol/protocol.json \
  --require-frozen --prior-pool "$POOL" --prior-pool-meta "$META"

$PY -m model.pretip_capture capture --origin 2027-01-01T22:00:00Z --slot H24 \
  --db "$DB" --capture-root "$CAP" \
  --protocol-file implementation/prospective-2027/protocol/protocol.json \
  --prior-pool "$POOL" --prior-pool-meta "$META" \
  --json-out /tmp/capture-2200.json

$PY -m model.pretip_capture resume --origin 2027-01-01T22:00:00Z --slot H24 \
  --db "$DB" --capture-root "$CAP" \
  --protocol-file implementation/prospective-2027/protocol/protocol.json \
  --prior-pool "$POOL" --prior-pool-meta "$META"

$PY -m model.pretip_grade grade \
  --store "$CAP/store" --universe "$CAP/universe.jsonl" \
  --capture-manifest "$CAP/capture-manifest.json" \
  --db "$DB" --protocol implementation/prospective-2027/protocol/protocol.json
```

Observed (2027-01-01T22:23–22:29Z):

- Preflight `ok=true`, 45 eligible cases / 90 expected rows, delta 23.3 min
  inside window, before tipoff, `frozenBoundaryOk=true`.
- Capture `published`: issue/commit `2027-01-01T22:26:10Z`
  (`pre_write_wall_clock` / `post_append_wall_clock`, same second),
  `clockMode=live`, `diagnostic=false`, `withinPublicationWindow=true`,
  `lateIssuance=false`, `qualifiesForRelease=true`, 90 appended;
  baseline 44 fallback + 1 abstained, candidate 45 issued; 0 official zeros.
  Store records SHA-256 `0d901e33f3ee325d1b5893f29e834b5432b7dd22b451bed4a5ec05e0ceb83cb0`;
  capture-manifest SHA-256 `1c168f95a672d47c2837a5b0dff75c4f87e9ac4d3b223890c8e6a1c658af9385`;
  universe SHA-256 `94f3ac22201e955630dc4a5710b681f88e83126b38fee76c65755ad07a199d03`;
  store manifest SHA-256 `a5f8e8a403dcd6775c9dacfe7a76ced221d138921569ae1ccef0993aeda046ba`.
- Resume replay: `action=replayed`, `appended=0`, `recordCount=90`,
  same records SHA; `originalPublication` preserved issue/commit/published
  `22:26:10Z`, commit evidence `captureManifest.slot.actualCommitUtc`,
  `qualifiesForRelease=true`, `clockMode=live`, `diagnostic=false`.
- Grade: `grade-e1c3ff80677e99e8` (`lbl-5ac143ad0074a8af`),
  protocolCheck consistent against v2 (`5fd85b11…`), 45 full/primary eligible
  cases, 45 pending outcomes, 0 matched/release pairs,
  `releaseConclusion=pending_no_verified_played_outcomes`,
  `activationAllowed=false`; release provenance consistent overall, but each
  baseline record is denied on **calibration provenance**
  (`non_authoritative_uncalibrated_diagnostic` — archived calibration
  artifacts/pooled maps were not in the rebuilt DB, so the baseline served
  its uncalibrated fallback). Component fallback evidence extracted live:
  closing applied 39 / unavailable 6, role applied 44 / unavailable 1,
  matchup 45/0, injury not applicable 45; 44 fallback + 1 abstained.
  Accountancy: captured 1 slot / 45 cases, 0 missed in-study slots derived,
  predecessor gap 10 slots/1 captured v1/9 uncaptured/350 known uncaptured
  cases; missed slots do not enter denominators/gates.
- Evidence copies: `implementation/prospective-2027/part-1-fix-4/live-20270101/v2/`
  and `live-run-summary.json`.
- **Slots 3 and 4** while their windows were open: `H24@2027-01-02T00:30:00Z`
  (game `0022600496`; 48 cases/96 rows; issue/commit `2027-01-02T00:51:45Z`;
  baseline 46 fallback + 2 abstained; records `4be59770…`) and
  `H24@2027-01-02T01:00:00Z` (games `0022600497`/`0022600498`; 99 cases/198
  rows; distinct issue `00:55:24Z` / commit `00:55:25Z`; baseline 95 fallback
  + 4 abstained; records `32adb9b3…`). Both live-clock
  `qualifiesForRelease=true`; cumulative four-slot grade
  `grade-ae2c936830217551` (277 pending outcomes, 277 primary eligible cases,
  accountancy captured 4 slots/277 cases); evidence
  `live-20270101/v2-slot3-4/`. The store pinned the same snapshot for all four
  slots (same DB sha); a fresh snapshot is needed before later captures.
- **Second live slot `H24@2027-01-02T00:00:00Z`** (after the first capture;
  next eligible origin = H24 of games `0022600494`/`0022600495`, target
  `2027-01-03`): preflight `ok=true` (85 cases/170 rows, 10.8 min before
  origin); capture published at issue/commit `2027-01-01T23:52:00Z`
  (`clockMode=live`, `qualifiesForRelease=true`, 170 appended; baseline 82
  fallback + 3 abstained, candidate 85 issued; records SHA-256 `78e0b24e…`);
  replay preserved evidence. Cumulative v2 grade
  `grade-951f961f5b9d0f81` (`lbl-de38f20263c1e6d0`): 130 primary eligible
  cases, 130 pending outcomes, 0 matched/release pairs; evidence in
  `live-20270101/v2-slot2/`. Same snapshot/store/prior pool were reused; the
  store pins the snapshot so later captures still need a fresh snapshot or
  new store. Capture takes ~1–3 min and must start within ±30 min of the
  origin (both runs used live-wall-clock issue/commit and passed).

### 6.4 Original-pair v1 regrade from tracked evidence

The v1 live store directory was absent, so a scratch store was reconstructed
from the tracked immutable first-pair evidence (SHA-256s matched
`store-sha256-at-grade.txt`: manifest `3eff6ebd…`, records `5ec4d121…`,
universe `0fb1cb67…`, capture-manifest `ede0cc5a…`) under
`data/eval/prospective-2027/reconstructed-v1/`, then:

```sh
V1P=implementation/prospective-2027/protocol/protocol.v1-frozen-20261230T220657Z.json
$PY -m model.pretip_grade ingest-labels \
  --store data/eval/prospective-2027/reconstructed-v1/store \
  --universe data/eval/prospective-2027/reconstructed-v1/universe.jsonl \
  --capture-manifest data/eval/prospective-2027/reconstructed-v1/capture-manifest.json \
  --db data/player-projections.sqlite3 --protocol "$V1P"
$PY -m model.pretip_grade grade \
  --store data/eval/prospective-2027/reconstructed-v1/store \
  --universe data/eval/prospective-2027/reconstructed-v1/universe.jsonl \
  --capture-manifest data/eval/prospective-2027/reconstructed-v1/capture-manifest.json \
  --db data/player-projections.sqlite3 --protocol "$V1P"
```

Observed: label package `lbl-07da86cccbd6b07a`, grade
`grade-7603562ab76bdf77`, protocolCheck consistent against archived v1
(`41e92e5d…`); 48 cases; outcome states **27 verified_played, 21 missing,
0 pending**; 27 matched pairs, **27 release-eligible pairs**;
`releaseConclusion=pending_headline_minimum`; `activationAllowed=false`;
no release denials recorded for the eligible pairs. Evidence copies:
`implementation/prospective-2027/part-1-fix-4/live-20270101/v1/`.

Why not 48 played / 47 pairs: the archive's `player_game_status` for game
`0022600482` has 35 rows (27 played, 8 inactive) and `player_game_logs` has
27 box rows; the 48-case origin universe (from the origin roster snapshot)
includes players with no archived status/box row, which become `missing`
outcomes rather than verified DNP. The original DB snapshot had broader DNP
evidence. This is a data-vintage limitation of the archive rebuild, not a
grader defect; do not fabricate DNP rows.

### 6.5 Other findings and remaining gaps after the rebuild

- **Baseline calibration provenance.** A from-scratch DB has no prior
  snapshots/decisions/calibration artifacts, so the released baseline runs
  with `pooled-rank-v1:ac715c17d5b7ecd6` uncalibrated fallback
  (`artifactPresent=false`, `calibrationFallbackReason=NO_POOLED_MAP`) and the
  grader correctly denies release on calibration provenance. Timing, store,
  universe, protocol and leakage checks pass. To obtain a release-eligible
  baseline, restore the original DB/history/calibration artifacts or run the
  documented historical calibration build on a DB that carries the needed
  history; do not relax the provenance rule.
- **Missed v2 slot `2027-01-01T18:00:00Z`.** It passed before the first v2
  capture. Because no cases from game `0022600492` were captured, no label
  evidence exists for that slot, so `coverage.accountancy.missedSlots` reports
  0 derived missed slots while `predecessorGap` lists the 9 uncaptured v1-era
  slots. A future protocol/store enhancement (capture-manifest `expectedSlots`
  from the origin-known schedule) would let the grader derive in-study missed
  slots before their labels exist.
- **v2 grading is pending.** Target games are `2027-01-02`, after the archive's
  `2026-12-31` cutoff, so the 45 outcomes are pending. Re-run the fetch with
  `--force` and refresh a fresh snapshot once the archive advances, then
  regrade the same v2 store; also refresh the DB to make later v2 captures.
- **Rotation v2 regenerated from the rebuilt DB (2027-01-02 UTC).** With the
  main DB rebuilt, the real v2 diagnostic/fixture ran successfully with
  `build_diagnostic.py --db data/player-projections.sqlite3 --out
  implementation/prospective-2027/part-2-task-5/diagnostic-2 --fixture-root
  model/fixtures/prospective-2027/rotation --replace-fixture` (68.24 s;
  `--check` reproducible, 24 artifact entries ok). Active fixture is now
  `prospective-2027-rotation-fixture-2` (`manifest.json` `fb442881…`,
  `fixtureDataSha256` `0174711d…`; real-game OT draws `{0:294,1:17,2:9}` and
  `{0:318,1:2}` per team), and v1 was copied byte-identically to
  `implementation/prospective-2027/part-1-fix-5/rotation-fixture-v1/`
  (`7373bc82…`) first. Provenance caveat: the original Dec 16-29 replay DB is
  still absent, so this is a rebuilt-archive-DB run, not the original replay
  vintage. The full Part II.6 rerun/re-pin still needs Task 2
  `predictions-merged.npz` and Dec 29 Sleeper run sources; archived II.6
  outputs remain v1-only. A partial v2 recheck was run with
  `part-2-task-6/rotation_v2_recheck.py` (fixture evaluation unchanged;
  `ii5-feasible-real-games` reproduces 68 player-games/44 supported with all 5
  arms slightly changed: weekly-high CRPS 3.104713→3.113891, meanBrier
  0.084984→0.085152; scenario A blocked on Task 2 predictions/Sleeper sources).
- **Task 2/Part II.1 reruns remain blocked on historical artifacts:** Task 2
  predictions merged/prior pickle and Dec 29 Sleeper run sources are not
  reconstructible from the current archive vintage. Everything else (v2 live
  capture/replay/grade for two slots, v1 regrade and rotation v2 regeneration)
  is executed and recorded.
