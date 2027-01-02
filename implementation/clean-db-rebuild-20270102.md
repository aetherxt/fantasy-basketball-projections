# Clean database rebuild from the original-machine guide (2027-01-02)

Applied the new clean-rebuild instructions added in commit `26ea4e0`
([`plan/implementation-agent.md`](../plan/implementation-agent.md) §3–§4) on
this machine, then promoted the verified database following the
[DB/data consolidation plan](../plan/db-consolidation.md). Tracked evidence is
under
[`prospective-2027/clean-rebuild-20270102/`](prospective-2027/clean-rebuild-20270102/).

The original machine's historical artifacts (§4 transfer list) are **not
present on this machine**, so exact Dec. 29/Task 2 historical reruns remain
blocked; see "Historical-artifact transfer status" below.

## 1. Inputs, old-vintage backup, and fetch

Before `--force` replaced the raw inputs, the prior vintage was preserved under
`data/backups/pre-rebuild-20270102T064900Z/` (all paths under the gitignored
`data/` tree):

| Backup item | Bytes | SHA-256 |
| --- | ---: | --- |
| `player-projections.sqlite3` (consistent `.backup` of old main DB) | 233,627,648 | `7c6f5c09069af884cb65f4dacc498345e2c6542f763a58481856ad844800a0e2` |
| `player-projections-live-dfc8c5be.sqlite3` (raw old main DB; equals the pinned v2 snapshot) | 233,627,648 | `dfc8c5be4117d71d6658cff4480b1d42999a17330421d361f9a437b5072415ea` |
| `raw/archive/` (14 old Parquet files) | 20,481,240 | recorded in old `raw/fetch-report.json` |
| `raw/sleeper/1411448359499075584/{league-2026.json,rosters.json}` | 2,572 / 21,201 | `eadce027cb13…` / `23ce22e019e9…` |
| `raw/schedule.json` | 850,372 | `e24b9a116ba54b804e4e679974d3cd31129d1fde8f860265684e4841e9052d26` |
| `raw/fetch-report.json` (old canonical) | 5,011 | `7011028b04b5b92fd99ac4f6e0faaa3302e98882f5ed24161c99a201bfbaaa37` |

The backup's own `SHA256SUMS` covers the two DB copies and raw schedule/fetch
report and is copied to
[`pre-rebuild-backup-SHA256SUMS.txt`](prospective-2027/clean-rebuild-20270102/pre-rebuild-backup-SHA256SUMS.txt).

Command from the guide (run at commit `26ea4e0`, pinned environment Python
3.14.10 / NumPy 2.5.5 / PyArrow 26.0.1):

```sh
export PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
PY=model/.venv/bin/python
STAMP=20270102T065500Z
"$PY" implementation/scripts/fetch_local_data.py \
  --league 1411448359499075584 --username aetherxt --force \
  --json-out "data/fetch-report-${STAMP}.json"
```

Fetch report `data/fetch-report-20270102T065500Z.json` (5,724 bytes, SHA-256
`ef9fcdd1a879ba62ba8044258b453abf77aba1b703c3ac0e26bea3cbb04d1383`):
`generatedAtUtc=2027-01-02T06:51:18.328743+00:00`, seasons `[2026, 2027]`,
`readyForOfflineRefresh=true`. Seven 2027 archive partitions and the schedule
and Sleeper inputs advanced; the 2026 partitions and archive/schedule 2026
unchanged:

| Input | Old bytes | New bytes |
| --- | ---: | ---: |
| `game_events:2027` | 4,997,002 | 5,049,748 |
| `game_rotations:2027` | 266,667 | 269,156 |
| `injury_report:2027` | 97,481 | 98,684 |
| `player_game_logs:2027` | 782,842 | 786,619 |
| `player_game_status:2027` | 33,422 | 33,667 |
| `schedule:2027` | 17,557 | 17,545 |
| `team_game_logs:2027` | 83,455 | 83,964 |

New raw-input hashes:

- Archive: 14 files, **20,542,197 bytes**; all 14 match the new fetch report.
- `data/schedule.json`: 850,348 bytes, SHA-256
  `9220065f7ee3845840f314df6acaf02678973e3dd55ab65b54cf752ba1219bb6`; 1,230
  games, **511 final / 719 scheduled** (was 505 final / 725 scheduled), first
  game 2026-10-20, last 2027-04-11, 26 weeks. The new finals include games
  `0022600483`–`0022600491`; v2 target games `0022600492`+ remain scheduled.
- Sleeper: `league-2026.json` 2,609 bytes
  `dd787bf72bb8fdb8414ccd83b17386f126de8f5cb047497f2f2470375facc7ba`;
  `rosters.json` 21,059 bytes
  `9570d73e2abec6528d2723983786eb8e118d620909e5949be3dba09248207054`
  (8 rosters, 2,177 players in directory).
- Archive coverage: `player_game_logs-2027` `max(game_date)=2027-01-01`
  (13,278 rows).

The guide's verification script (17 source hashes verified, DB
integrity/FK, row counts, saved forecast) ran against the timestamped DB with
the timestamped fetch report; output is copied as
[`verify-new-db-20270102T065500Z.txt`](prospective-2027/clean-rebuild-20270102/verify-new-db-20270102T065500Z.txt).

## 2. Rebuild

```sh
"$PY" -m model --db "data/player-projections-rebuild-${STAMP}.sqlite3" refresh \
  --league 1411448359499075584 --username aetherxt \
  --offline --archive-dir data/archive
```

The refresh started `2027-01-02T06:51:47Z` and wrote the final DB at
`07:31:49Z` (log closed `07:31:51Z`), about **40 minutes**; refresh log at
`data/rebuild-refresh-20270102T065500Z.log` (32 MB, one long debug JSON line,
not copied to tracked evidence). Peak WAL reached ~223 MB.

New database: `data/player-projections-rebuild-20270102T065500Z.sqlite3`,
234,086,400 bytes, SHA-256
`4963e0fc077bc0db85044811ad1d75fa22d2759bd1ff013925a0a17699027c9d`.

Verification result:

```text
Verified 17 source hashes
appearances 45837
team_games 3482
final_game_coverage 2460
schedule_revisions 1
snapshots 1
injury_report_editions 1291
latest appearance 2027-01-01
verified finals (1741, '2027-01-01')
saved forecast 2027-01-02T06:51:47.708950+00:00 quarter-role-closing-6 37f110a6426b573b roster players 17
database file SHA-256 4963e0fc077bc0db85044811ad1d75fa22d2759bd1ff013925a0a17699027c9d
```

Additional counts: `final_player_coverage=45,837`,
`source_revision_meta=49,319`, `publication_identity=1` (`published`, same
issued/published timestamp). Previous vintage had 45,687 appearances, 3,470
team-games, 1,283 injury editions and latest appearance 2026-12-31; the new
refresh adds 2027-01-01 history (+150 appearances, +12 team-games, +8 injury
editions, +6 verified finals).

## 3. Promotion on the existing target

The guide says to take a consistent backup and follow the consolidation plan
before changing the serving path; that is what was done. No writers were
active. Commands (after stopping writers and checkpointing the old DB):

```sh
PRE=data/backups/pre-rebuild-20270102T064900Z
sqlite3 data/player-projections.sqlite3 "PRAGMA wal_checkpoint(TRUNCATE);"
cp -a data/player-projections.sqlite3 "$PRE/player-projections-live-dfc8c5be.sqlite3"
rm -f data/player-projections.sqlite3-wal data/player-projections.sqlite3-shm \
      data/player-projections.refresh.lock
cp -a data/player-projections-rebuild-20270102T065500Z.sqlite3 data/player-projections.sqlite3
cp -a data/fetch-report-20270102T065500Z.json data/fetch-report.json
```

Post-promotion state:

- `data/player-projections.sqlite3`: 234,086,400 bytes, SHA-256
  `4963e0fc077bc0db85044811ad1d75fa22d2759bd1ff013925a0a17699027c9d`;
  verification output matches the timestamped DB (copied as
  [`verify-promoted-db-20270102T065500Z.txt`](prospective-2027/clean-rebuild-20270102/verify-promoted-db-20270102T065500Z.txt)).
- `data/fetch-report.json`: now byte-identical to
  `data/fetch-report-20270102T065500Z.json` (SHA-256 `ef9fcdd1…`); the old
  canonical report is preserved in the pre-rebuild backup.
- The timestamped rebuild DB is kept alongside the canonical copy.
- **Unchanged immutable evidence** (verified hashes after promotion):
  pinned snapshot `data/eval/prospective-2027/working/pretip-v2-20270101T2200Z.sqlite3`
  `dfc8c5be…`; capture-v2 `store/manifest.json` raw `a5f8e8a4…`, capture
  manifest `b83bc1c8…`, records `32adb9b3…`; grading pointers still select
  `lbl-a4e7a47e1a67752c` / `grade-ae2c936830217551`; priors-local and
  `reconstructed-v1/` untouched. The canonical DB is now a **newer vintage**
  than the pinned snapshot (`4963e0fc…` vs `dfc8c5be…`); capture continuation
  must still pass the pinned snapshot explicitly, as documented in the
  consolidation plan.

Rollback: stop writers and restore
`data/backups/pre-rebuild-20270102T064900Z/{player-projections-live-dfc8c5be.sqlite3,raw/archive,raw/sleeper,raw/schedule.json,raw/fetch-report.json}`
to their canonical paths, removing the new DB's sidecars.

## 4. v1 regrade on the rebuilt DB

Per guide §4, copied the tracked first-pair store to a dedicated replay root
and ran `pretip_grade grade` with the rebuilt DB (read-only), writing to a
dedicated output root so canonical grading evidence was not modified:

```sh
PAIR=implementation/prospective-2027/part-1-task-3/first-pair
V1=implementation/prospective-2027/protocol/protocol.v1-frozen-20261230T220657Z.json
REPLAY=data/eval/prospective-2027/regrade-v1-20270102T065500Z
(cd "$PAIR" && sha256sum -c SHA256SUMS.txt)        # 18/18 OK
mkdir -p "$REPLAY/store"
cp "$PAIR/store-manifest.json" "$REPLAY/store/manifest.json"
cp "$PAIR/forecast-records.jsonl" "$PAIR/append-log.jsonl" "$REPLAY/store/"
"$PY" -m model.pretip_grade grade \
  --store "$REPLAY/store" --universe "$PAIR/universe.jsonl" \
  --capture-manifest "$PAIR/capture-manifest.json" \
  --protocol "$V1" --db data/player-projections-rebuild-20270102T065500Z.sqlite3 \
  --out-root "$REPLAY/grading"
```

Observed:

- Label package `lbl-71099a3a11b06196` (867 labels; labels SHA-256
  `928598f74d083f595c21a9fbf78a62cdad602efee4aed4592159d816c8a5c8c3`;
  final manifest SHA-256
  `699e53e1e29dadf1893be85fa9565f89995ad87edc6abd707e7b67340efa26d8`);
  `dbAsOfUtc=2027-01-02T07:33:50Z`.
- Grade `grade-9086890e3a5138ee` (content SHA-256
  `07397b11b22d8c758c55a6ebe51b78288dd6db3034f4dd60062fe35e5302f8e1`;
  grade-manifest SHA-256
  `de25aed036161dd53ba5b28e3361ccb3570fd3972e97d0208ab353f2bb1357dc`).
- Protocol: archived v1 `41e92e5d…`, frozen; evidence kind
  `prospective_h24`; **48** full/primary eligible distinct outcomes;
  outcome states **27 verified_played, 21 missing**, 0 pending;
  **27 matched pairs, 27 release-eligible pairs**;
  `releaseConclusion=pending_headline_minimum`, `releaseEligible=false`,
  `activationAllowed=false`; baseline samples 47 fallback + 1 abstained,
  candidate 48 issued.
- The previous canonical v1 regrade (`lbl-07da86cccbd6b07a` /
  `grade-7603562ab76bdf77`) and all earlier grading/capture evidence remain
  untouched. The new label/grade keys changed with the newer DB vintage; the
  matched/missing counts are unchanged at 27/21.

Durable copies of the regrade outputs are in
[`prospective-2027/clean-rebuild-20270102/v1-regrade/`](prospective-2027/clean-rebuild-20270102/v1-regrade/)
(with the exact command in
[`v1-regrade-command-20270102T065500Z.txt`](prospective-2027/clean-rebuild-20270102/v1-regrade-command-20270102T065500Z.txt)).
The local output root remains under
`data/eval/prospective-2027/regrade-v1-20270102T065500Z/`.

## 5. Historical-artifact transfer status

The guide's §4 transfer check was run from the project root:

```sh
sha256sum -c <<'EOF'
af3dfb9077372fdd2f6a40fff18cbf3cdc76a9b9d8d346f741a1f0af7b35493d  data/eval/20261229/dec16-29/working/coverage.sqlite3
2392b9ed164294d5ba61290f48a5c64b764828e41eed18b4d574697f1b8087c9  data/eval/20261230/online-role-updates/priors/diagnostic.pkl
1ae132e0d7d08e96faae08830fb00e8255c73acffaea856c2789700749d395f0  data/eval/20261230/online-role-updates/predictions/predictions-merged.npz
EOF
```

All three paths are absent on this machine (no original Dec. 29 replay DB,
Task 2 prior/merged predictions, original `data/eval/prospective-2027/capture/`
v1 store, or retained `data/backups/` restore points). The tracked
`reconstructed-v1/` remains a local substitute, not the original store. No
artifact was fabricated or copied from an unverified source.

Consequences: the outstanding Task 2/Part II.1 historical comparisons and
full Part II.6 scenario-A rerun remain blocked on the original machine's
checksum-verified files; the rotation gate's absent-path assertion still holds
on this machine. Copy the full original directories preserving relative paths
and rerun the §4 hash check; if the rotation version-gate test fails on its
absence assertion after transfer, that is the known test-portability bug
(Fix 8), not data corruption.

## 6. Verification summary and evidence classification

- Guide §3 verification: **17/17** source hashes; DB `integrity_check=ok`; no
  FK violations; counts and saved forecast match above; database SHA
  `4963e0fc…`.
- Post-promotion verification repeated with canonical `data/fetch-report.json`
  and `data/player-projections.sqlite3`: same output.
- Targeted tests: **155 tests OK (2 data-dependent skips)** in 122.2 s
  (`model.test_saved_forecast_reads`, `model.test_pretip_capture`,
  `model.test_pretip_grade`, `model.test_model_readiness`,
  `model.test_schedule_import`).
- Broader prospective/rotation tests: **178 tests OK (2 skips)** in 26.4 s
  (`model.test_prospective_capture`, `model.test_prospective_contract`,
  `model.test_prospective_eval`, `model.test_prospective_protocol_successor`,
  `model.test_challenger_rotation`, `model.test_challenger_joint_weekly`).
- `model.fixture_integrity verify`: `ok=true`, no problems.
- Latest v2 slot `resume --check-only`: `replayed`, `ok=true`,
  `metadata.complete=true`, database pin `dfc8c5be…`, no writes.
- `pretip_grade show` through the unchanged pointer:
  `grade-ae2c936830217551 pending_no_verified_played_outcomes 277 0`.

This is a **data/code-verification milestone**, not release evidence. The new
DB is a newer archive vintage; it does not supply archived calibration
artifacts, so a release-eligible baseline is still absent. The existing four
v2 slots remain pending/diagnostic under their original pinned snapshot
(`dfc8c5be…`) and substitute prior; no new capture store, protocol freeze or
live capture was created. Historical diagnostics still require the original
machine's artifacts.

## 7. Files and follow-ups

- Tracked report: this file.
- Tracked evidence (2.5 MB): `implementation/prospective-2027/clean-rebuild-20270102/`
  — `fetch-report-20270102T065500Z.json`, verification outputs, test summary,
  v1 regrade grading copies, pre-rebuild backup SHA256SUMS, and `SHA256SUMS.txt`
  (14/14 verified).
- Gitignored local artifacts: new/timestamped DB and fetch report, canonical
  DB/fetch report, pre-rebuild backup, rebuild logs, v1 regrade output root.
- Living docs updated to the new canonical vintage:
  [`plan/implementation-agent.md`](../plan/implementation-agent.md),
  [`plan/db-consolidation.md`](../plan/db-consolidation.md),
  [`plan/runbook.md`](../plan/runbook.md),
  [`plan/directory.md`](../plan/directory.md), and
  [`implementation/README.md`](README.md).
- Next: transfer the original historical directories from the original
  machine and run the blocked historical checks; when verified finals for the
  v2 target games arrive, regrade the existing v2 store against a newer DB
  snapshot without modifying the pinned capture evidence. Any new live study
  needs a new protocol/store freeze with verified artifact availability
  (Debugging Fix 6 / Modeling Task 1).
