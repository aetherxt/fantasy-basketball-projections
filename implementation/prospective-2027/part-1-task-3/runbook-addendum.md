# Runbook addendum — Part I.3 pre-tip producer and capture

Owner: i3-capture (Part I.3). Put these commands next to `plan/runbook.md`
(do not edit the shared runbook from this task). Interpreter and environment:
`PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 model/.venv/bin/python`
from the project root. The **main database is never written**; every command
opens it read-only (`mode=ro`, `PRAGMA query_only=ON`) and live capture runs
against a private consistent copy under `data/eval/prospective-2027/working/`.

## What is captured

One **H24 origin slot** covers every origin-known scheduled game whose
origin-known tipoff minus 24 h equals the scheduled origin
(`scheduledOriginUtc`). At that origin the producer builds the eligible
player-game universe and both study arms from the same origin-known inputs:

| Arm | Path | Fit identity / cutoff |
| --- | --- | --- |
| `released_baseline` | deployed `quarter-role-closing-6` via `ReleasedProductionComparatorProvider` + `production_forecast` (`model.pretip_serving.PROVIDER_CONFIG`, production-equivalent released settings/calibration path) | released model + calibration artifact/historical reference fit cutoff `2026-12-15`; prefix-fitted role/closing/prior components at the origin's known-date bound (effective `fitCutoffUtc` = max component cutoff, e.g. `2026-12-30T00:00:00Z` for 2026-12-30T20:00Z/21:00Z origins) |
| `recent_workload` | retained Task 2 reference: tuning `recent` params (`tuning.json` sha256 `acd01da5…`), retained `diagnostic` prior pool (`diagnostic.pkl` sha256 `2392b9ed…`, `priorFitOrigin` `2026-12-09T12:00:00Z`), `oe.build_recent_profile`, `oe.simulate_profile`; no prospective refit | pinned `recent-workload-task2-diagnostic-prior-1`; `fitCutoffUtc` = `2026-12-09T12:00:00Z` |

Both arms share: the canonical case (`pc.build_case`), the deterministic Task 2
case seed rule (`model.ml_features.case_seed(origin=scheduledOriginUtc,
target_date=targetDate, game_id=gameId, player_id=playerId,
scoring_version=scoringRevision)`), scoring revision
`37f110a6426b573b` / weights hash, paired `drawIds 0..319`, 320 draws, the
origin-known evidence snapshot and the official Doubtful/Out rule.

### Official Doubtful/Out rule (both arms)

The origin-known durable injury replay (`EvidenceIndex.evidence(...,
include_injuries=True)`) is evaluated for `(gameId, playerId)` with the same
rule as `model.model.forecast`: a verified non-empty raw status whose
normalized form is `out` or `doubtful` triggers the official zero override
(ambiguity alone never does). When it applies, **both** arms emit
`status="official_status_zero"`, `reason="official_doubtful_or_out"` and 320
all-zero minutes/FPTS draws. `provenance.originKnown.officialStatus` and
`officialOverride` record the status/provenance. Note: at the 2026-12-30
14:16Z snapshot no durable injury reports exist yet for 2026-12-31 games (the
archive's latest edition is 2026-12-30T03:15Z covering Dec 29–30 games), so
H24 captures from that snapshot legitimately contain zero official zeros; the
rule is exercised by the synthetic fixture (player 900002) and the audit tests
(both arms, real evidence + injected origin-known status).

### Status mapping

* `released_baseline`: provider `forecastBasis="assumes_playing"` →
  `issued` when provider `coverage.status="usable"`, `fallback` (with
  `fallback:{source,reason,version}`) when provider reports a declared
  fallback such as `DISCIPLINE_PARTIALLY_VERIFIED`; unavailable
  `NO_PLAYED_HISTORY` → `abstained` `abstained_no_personal_history`; other
  unavailable reasons → `abstained_<code>`; exceptions → `error`.
* `recent_workload`: `assumes_playing` → `issued`; `build_recent_profile`
  returning `None` → `abstained` `abstained_no_profile_templates`;
  zero-history debuts use the retained prior pool's league/rookie donor
  fallback inside `build_recent_profile` and therefore issue (logged as
  `provenance.profile.fallbackUsed=true`, `rowsUsed=0`); official rule →
  `official_status_zero`; exceptions → `error`.
* Every eligible universe case gets an explicit row per arm; `missing` rows
  only arise for fixture/tamper tests, not from the producer.

## Universe rule (frozen)

For a slot `(slotName, scheduledOriginUtc)` with offset `offsetHours`
(`H24=24`, `H3=3`, `H48=48`; override with `--offset-hours`):

1. Resolve the **origin-known schedule revision** (`schedule_revisions` known
   at the origin; e.g. `sched-2026-310cc487147829e0`, known from
   `2026-12-30T14:16:42Z`) and select all scheduled games whose origin-known
   tipoff (`verifiedTipoff or tipoff`) minus `offsetHours` equals the
   scheduled origin.
2. Exclude postponed/cancelled games; keep rescheduled games using the
   **origin-known** tipoff and flag `rescheduled=true`.
3. Enumerate every player-game on that target date from the origin roster
   snapshot plus origin-known team spells/transactions via
   `model.ml_features.enumerate_origin_universe(evidence, target_date)`
   (strict origin evidence at the origin; no target appearance/outcome rows
   are read). This is independent of whether either arm can forecast a player:
   zero-history debuts and unmodeled players are in the universe; the
   enumeration also reports unknown/ambiguous identity candidates
   (`unknownCandidates` in the slot manifest).
4. `targetDate` is the NBA game date from the schedule revision; UTC tipoff
   may fall on the next UTC day.
5. Canonical case: `season="2027"`, `league="1411448359499075584"`,
   `scoringRevision="37f110a6426b573b"`, `slotName`, `scheduledOriginUtc`,
   `scheduledTipoffUtc` (origin-known tipoff), `targetDate`,
   `originSlot=<slotName>@<scheduledOriginUtc>`,
   `caseKey=season|gameId|playerId|scoringRevision|originSlot`.

## Output layout

Live capture root: `data/eval/prospective-2027/capture/`
(fixture root: `model/fixtures/prospective-2027/capture/`).

```
store/manifest.json            contract manifest (pc.build_manifest); written once at first publication and pinned
store/forecast-records.jsonl   immutable contract records (one row per arm/case/forecastRevision=1); append-only
store/append-log.jsonl         append / replay / rejection log
universe.jsonl                 eligible player-game universe per captured slot (merged atomically)
capture-manifest.json          per-slot universe/game/issue/publication index (append-only slots, atomic)
staging/<slotKey>.json.gz      staged predictions + publication metadata for resume/audit
```

### Forecast record (contract `pc.build_forecast_record`, `recordVersion=prospective-2027-forecast-record-1`)

* `case` canonical; `arm` ∈ {`released_baseline`, `recent_workload`};
  `forecastRevision=1`; `manifestSha256`; `contractVersion`.
* `actualIssueUtc` = **real wall-clock UTC at publication** (records in one
  slot append share the same value; computed after prediction immediately
  before the atomic append; wall clock logged with monotonic start/end and
  elapsed in `provenance.consumedEvidence.publication`). Must lie within
  ±30 min of the scheduled origin for H24 primary; publication after the
  origin-known tipoff sets `lateIssuance=true` (refused by the CLI unless
  `--allow-outside-window`; never retro-edited).
* `verifiedTipoffUtc` = origin-known tipoff from the resolved schedule
  revision; `scheduleRevision` = that revision id.
* `fitCutoffUtc`: baseline = max(calibration artifact cutoff, origin
  known-date-bound midnight); recent = `2026-12-09T12:00:00Z`.
* `consumedSourceCutoffUtc` = min(scheduled origin, max(snapshot issued-at,
  schedule known-from, injury replay selected-availability)) — e.g.
  `2026-12-30T14:16:42Z` for the 14:16Z snapshot; never after origin or actual
  issue.
* `evidenceIds` = `["schedule:<rev>", "snapshot:<digest>",
  "injury-replay:<digest>", "scoring:<rev>", "artifact:<arm>:<identity>"]`.
* `provenance`: `kind="serving"` for both arms (never
  `retrospective_diagnostic` for release-eligible arms); `diagnostic=false`;
  `source`, `modelVersion`, `calibration` (baseline: `applied`, `version`,
  `artifactKey`, `fitCutoffUtc`, `source`, `classification`,
  `historicalReference`, `diagnosticOnly`, `approximationLabels`,
  `approximations`, `calibrationStatus`; recent: `applied=false`, reason
  `pinned Task 2 artifact, uncalibrated`, fit cutoff); `consumedEvidence`
  (evidence IDs, snapshot/schedule/injury IDs + availability, database sha256,
  publication block); `configuration` (classification/reasons/applied/
  approximations/unavailable); `fitComponents`; `originKnown`;
  `caseSeed`; `drawCount`; `universeVersion`.
* `result` (result-bearing statuses): `drawIds=[0..319]`, 320 finite
  `minutes` in `[0,72]` and 320 finite `fpts`; paired/aligned across arms.
* `fallback` present only for `status="fallback"`.

### `universe.jsonl` row

```json
{"caseKey":"2027|0022600481|1626145|37f110a6426b573b|H24@2026-12-30T21:00:00Z",
 "season":"2027","gameId":"0022600481","playerId":"1626145",
 "league":"1411448359499075584","scoringRevision":"37f110a6426b573b",
 "slotName":"H24","scheduledOriginUtc":"2026-12-30T21:00:00Z",
 "scheduledTipoffUtc":"2026-12-31T21:00:00Z","targetDate":"2026-12-31",
 "originSlot":"H24@2026-12-30T21:00:00Z",
 "scheduleRevision":"sched-2026-310cc487147829e0",
 "scheduleKnownFrom":"2026-12-30T14:16:42.566583+00:00",
 "team":"1610612743","teamAbbr":"DEN","opponent":"1610612750","opponentAbbr":"MIN",
 "homeAway":0.0,"week":11,"membershipStatus":"verified",
 "membershipVerified":true,"teamSource":"origin_history",
 "scheduledGameRescheduled":false,"universeVersion":"origin-universe-1",
 "universeRevisionId":"origin-universe:…","source":"origin_known_roster_snapshot_x_schedule_revision"}
```

### `capture-manifest.json`

`schemaVersion="prospective-2027-capture-manifest-1"`; `storeDir`,
`storeManifestSha256`, `protocol` (id/version/status/frozenAtUtc/sha256/…),
`protocolSha256`, `arms`, `drawCount`, `scoringRevision`,
`universe{path,sha256,rowCount}`, `capturePolicy`, and `slots[]` sorted by
`(scheduledOriginUtc, slotName)`. Each slot:

```json
{"slotName":"H24","scheduledOriginUtc":"2026-12-30T21:00:00Z",
 "originSlot":"H24@2026-12-30T21:00:00Z","offsetHours":24.0,
 "scheduledTipoffUtc":"2026-12-31T21:00:00Z","targetDate":"2026-12-31",
 "targetDates":["2026-12-31"],
 "scheduleRevision":"sched-2026-310cc487147829e0",
 "scheduleKnownFrom":"2026-12-30T14:16:42.566583+00:00",
 "schedulePayloadHash":"…","gameIds":["0022600481"],
 "games":[{"gameId":"0022600481","scheduledTipoffUtc":"2026-12-31T21:00:00Z",
           "targetDate":"2026-12-31","home":"…","away":"…","rescheduled":false,
           "eligiblePlayerCount":45}],
 "excludedGames":[],"eligiblePlayers":["…"],"eligibleCaseCount":45,
 "caseKeys":["…"],"caseKeysSha256":"…",
 "actualIssueUtc":"2026-12-30T21:01:2xZ","publishedAtUtc":"…",
 "consumedSourceCutoffUtc":"2026-12-30T14:16:42Z",
 "publication":{"withinWindow":true,"beforeTipoff":true,"lateIssuance":false,
                "toleranceMinutes":30.0,"actualIssueDeltaMinutes":1.5,
                "wallClockUtc":"…"},
 "source":{"kind":"prospective_live_capture","databasePath":"…",
           "databaseSha256":"…","snapshotRevision":"snap:…",
           "snapshotIssuedAt":"…","injuryReplayDigest":"…",
           "injurySelectedAvailability":"…","observedSourceCutoffUtc":"…",
           "baseline":"released_production_comparator+production_forecast",
           "candidate":"recent_workload (Task 2 pinned artifacts)"},
 "universeVersion":"origin-universe-1","universeRowCount":45,
 "universeRowsSha256":"…",
 "records":{"count":90,"recordsSha256":"…"},
 "statusCounts":{"released_baseline":{"abstained":1,"fallback":44},
                 "recent_workload":{"issued":45}},
 "staging":{"path":"…","sha256":"…"}}
```

## Commands

### 1. Private consistent DB copy (never write the main DB)

```sh
PYTHONDONTWRITEBYTECODE=1 model/.venv/bin/python - <<'PY'
import sqlite3, hashlib
from pathlib import Path
root = Path(".")
src = root/"data/player-projections.sqlite3"
dst = root/"data/eval/prospective-2027/working/pretip-20261230T1400Z.sqlite3"
con = sqlite3.connect("file:"+str(src)+"?mode=ro", uri=True); con.execute("PRAGMA query_only=ON")
dest = sqlite3.connect(str(dst)); con.backup(dest); dest.execute("PRAGMA wal_checkpoint(TRUNCATE)"); dest.commit(); dest.close(); con.close()
PY
sha256sum data/player-projections.sqlite3 data/eval/prospective-2027/working/pretip-*.sqlite3
```

The created copy is recorded in
`data/eval/prospective-2027/working/private-db-copy-20261230.json` (source sha
before/after identical). Network refresh assessment: Sleeper API, NBA CDN and
the archive parquet endpoints are reachable through `model.sources.http_bytes`
(a bare `curl` probe returned 403 because of header requirements), but a prior
stage2 live refresh rehearsal took ~1546 s (~26 min) and its live refresh
attempt failed; a full refresh was therefore not attempted inside the H24
window/23:00Z deadline. Capture uses the consistent 14:16Z snapshot with
honest consumed-source cutoff `2026-12-30T14:16:42Z`; consequence: no
origin-known durable injury reports for 2026-12-31 games at that snapshot, so
first-pair official-zero count is 0 (the rule is covered by the fixture and
tests, and a later refresh from a newer snapshot can supply reports).

### 2. Read-only live preflight (no writes)

```sh
PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 model/.venv/bin/python \
  -m model.pretip_capture preflight \
  --origin 2026-12-30T21:00:00Z --slot H24 \
  --db data/eval/prospective-2027/working/pretip-20261230T1400Z.sqlite3
```

Validates: protocol artifact identity/frozen status; DB readable read-only and
hash; store integrity/pinned snapshot and protocol match; origin schedule
revision, eligible games/universe, existing/missing row coverage and
publication-window status; arm artifact hashes; storage headroom; and proves
read-only behaviour by hashing every watched file before/after
(`checks.readOnlyProof`). Exit 0 when `ok=true`. Runs no writes anywhere
(`--json-out` would write only the requested report; omit for strict
read-only).

### 3. Capture one slot (production, real wall clock)

```sh
PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 model/.venv/bin/python \
  -m model.pretip_capture capture \
  --origin 2026-12-30T21:00:00Z --slot H24 \
  --db data/eval/prospective-2027/working/pretip-20261230T1400Z.sqlite3
```

* Takes ~85 s (evidence + baseline first-case prefix fit + 45 cases). Start at
  the scheduled origin (`21:00:00Z`); `actualIssueUtc` is recorded as the real
  wall clock at append (~`21:01:30Z`), within `[origin, origin+30min]` and
  before the origin-known tipoff. Refuses to publish outside ±30 min unless
  `--allow-outside-window` (audited post-tip exercise only); refuses on the
  live root unless `implementation/prospective-2027/protocol/protocol.json` has
  `protocol.status="frozen"` (Part I.4 owns the freeze).
* Runtime: evidence build ~12 s; baseline provider init ~15 s + first case
  ~33 s then ~0.1 s/case; candidate ~0.03–0.07 s/case; dry run 45 cases =
  83.9 s wall, peak RSS < 2.5 GB, one process.
* Optional: `--consumed-cutoff <UTC>` override (must be ≤ origin),
  `--json-out <path>` to save the report, `--capture-root <dir>` for scratch
  dry runs, `--protocol-file <path>`.
* Scratch dry run without touching the live root (draft protocol allowed
  outside the live root; `--now` is testing-only):
  `... capture --origin 2026-12-30T21:00:00Z --slot H24 --capture-root /tmp/capture-test --protocol-file /tmp/capture-test/protocol.draft.json --db data/eval/prospective-2027/working/pretip-20261230T1400Z.sqlite3`.

### 4. Resume / idempotent replay / recovery

```sh
PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 model/.venv/bin/python \
  -m model.pretip_capture resume \
  --origin 2026-12-30T21:00:00Z --slot H24
```

* If all expected rows for the slot already exist: verifies the store against
  the staged predictions and manifest, reports `action="replayed"`,
  `appended=0`; no row is rewritten; works without touching the DB (derives
  the universe from the immutable rows + staging).
* If the previous run was interrupted **before** the atomic store append:
  staging holds the predictions; resume republishes them at the real resume
  time (atomic append; conflict-checked); the store was untouched by the
  failed attempt.
* If metadata (universe/capture-manifest) was interrupted after publication:
  resume rebuilds the metadata from the immutable rows + staging.
* Conflicting duplicate (same `arm|caseKey|rev1` with different content):
  rejected with `ConflictingDuplicateError` (exit code 3), store untouched.
* `--check-only` verifies without writing. `--allow-outside-window` permits an
  audited late resume (sets `lateIssuance=true` if after tipoff).

### 5. Synthetic capture fixture (Part I.4 input; regenerate any time)

```sh
PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 model/.venv/bin/python \
  -m model.pretip_capture fixture \
  --output model/fixtures/prospective-2027/capture --overwrite
```

Writes `store/` + `universe.jsonl` + `capture-manifest.json` +
`fixture-manifest.json` + `protocol.fixture.json` + `README.md`. All rows carry
`provenance.kind="fixture"` (never release-eligible). See the fixture README
for the 8 scenarios and label hints.

### 6. Tests

```sh
PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 model/.venv/bin/python \
  -m unittest model.test_pretip_capture
```

(10 unit/mechanics tests + 6 integration tests over a private read-only copy of
the main DB; ~3 min; the integration class copies the DB to a temp dir and
verifies the main DB sha before/after.) `tests/test_pretip_capture.py` is
symlinked as `model/test_pretip_capture.py`.

## Scheduling upcoming H24 windows (from the 14:16Z snapshot schedule)

| Origin (UTC) | Games (origin-known tipoff − 24 h) | Target date |
| --- | --- | --- |
| 2026-12-30T18:00:00Z | 0022600477 (CHA-SAS, tip 18:00Z) | 2026-12-31 (window closed before pipeline ready) |
| 2026-12-30T20:00:00Z | 0022600478/479/480 (tip 20:00Z) | 2026-12-31 (not captured: protocol not frozen; HOLD per I.4) |
| 2026-12-30T21:00:00Z | 0022600481 (MIN-DEN, tip 21:00Z) | 2026-12-31 (not captured: HOLD per I.4 — grader regression tests not yet complete; protocol freeze ETA 21:05–21:15Z) |
| **2026-12-30T23:00:00Z** | **0022600482 (SAC-BKN, tip 23:00Z)** | **2026-12-31 — FIRST PAIR CAPTURED 2026-12-30T23:01:03Z (48 cases, 96 rows; baseline 47 fallback + 1 abstained `1627732`, candidate 48 issued; frozen protocol v2 sha `41e92e5d…`)** |
| 2026-12-31T01:00:00Z | 0022600483/484 (tip 2027-01-01T01:00Z) | 2026-12-31 — **NOT captured** (window closed 01:30Z before continuation; do not retro-publish as H24) |
| 2026-12-31T02:00:00Z | 0022600485 (tip 2027-01-01T02:00Z) | 2026-12-31 — **NOT captured** (window closed 02:30Z) |
| 2026-12-31T22:00:00Z | 0022600486 (tip 2027-01-01T22:00Z) | 2027-01-01 — next eligible window; preflight preview 44 cases / 88 rows. Requires protocol v2 (see below) |
| 2027-01-01T00:30:00Z | 0022600487/488 (tip 2027-01-02T00:30Z) | 2027-01-02 — requires protocol v2 |
| 2027-01-01T01:00:00Z | 0022600489 (tip 2027-01-02T01:00Z) | 2027-01-02 — requires protocol v2 |
| 2027-01-01T01:30:00Z | 0022600490 (tip 2027-01-02T01:30Z) | 2027-01-02 — requires protocol v2 |
| 2027-01-02T02:30:00Z | 0022600491 (tip 2027-01-02T02:30Z) | 2027-01-02 — requires protocol v2 |
| 2027-01-01T18:00:00Z | 0022600492 (tip 2027-01-02T18:00Z) etc. | 2027-01-02 — requires protocol v2 |

**Before the next slot, open protocol v2 (do not reuse the frozen v1 for new
origins):** the independent review (`review-i3-i4.md`) found that (D1)
`firstEligibleSlotUtc=20:00Z` predates the v1 freeze and the 20:00Z/21:00Z
slots were not captured, and (D2) the baseline prefix-fit cutoff rolls forward
with the origin (e.g. `2026-12-31T00:00Z` for a `2026-12-31T22:00Z` origin),
postdating the first origin/publication and conflicting with v1's "effective
fit cutoff strictly before first origin" wording. v2 should set
`firstEligibleSlotUtc` to the first captured/resumed slot, declare missed
slots explicitly, pin a baseline fit floor (e.g. `2026-12-30T00:00:00Z`) or
freeze a rolling-fit rule, and add a grader fit-cutoff/leakage hard check.
Targets after 2026-12-31 also need a fresher snapshot (a new data-vintage
identity) and a new store version; the 14:16Z snapshot has no finals for
12/30-12/31 or current injury reports.

Capture command per row: replace `--origin` (and keep `--slot H24`); the
private DB copy is reused so the manifest/snapshot stay pinned. The capture
window is `[origin, origin+30min]`; start the ~85 s command a few seconds
after the origin so `actualIssueUtc` lands inside the window and before tipoff.
If a capture is missed for a slot, do **not** publish it late as H24 (the
grader excludes outside-window/post-tip rows); move to the next origin.

## Failure modes and recovery

| Situation | Behaviour |
| --- | --- |
| Protocol missing/draft on live root | `capture`/`resume` refuse (`capture_error`, exit 2) |
| Publication outside ±30 min | refused unless `--allow-outside-window`; post-tip rows get `lateIssuance=true` |
| Crash before store append | store records/manifest unchanged; `staging/<slot>.json.gz` remains; `resume` publishes at resume time |
| Crash after store append before metadata/index | `resume` rebuilds `universe.jsonl` + `capture-manifest.json` from immutable rows + staging (`action="metadata_recovered"`) |
| Same row key, different content | `ConflictingDuplicateError` (exit 3); store untouched |
| Different DB snapshot with existing store | `capture` refuses (manifest pinned); start a new protocol/store version; `resume` can still replay/copy staged rows |
| Official Out/Doubtful in origin-known durable replay | both arms `official_status_zero`, all-zero 320 draws, reason `official_doubtful_or_out` |
| Baseline no history (debut) | baseline `abstained`/`abstained_no_personal_history`; candidate issues from retained prior-pool donor fallback |
| Candidate no donor templates | candidate `abstained`/`abstained_no_profile_templates`; baseline as ordinary path |
| Per-case exception | explicit `error` row for that arm; other cases unaffected |
