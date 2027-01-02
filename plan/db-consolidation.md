# Database and data consolidation between machines

Audience: anyone moving the gitignored `data/` tree between machines or
reconciling two local copies of this project.

Related documents: [implementation-agent notes](implementation-agent.md) (what
is local-only and the rebuild/update recipe), [runbook](runbook.md#prospective-h24-capture-grading-and-first-pair-regrade),
[directory map](directory.md), [workflow](workflow.md), and the
[successor live-run report](../implementation/part-1-fix-4-successor-protocol-live-run-20270102.md).

Inventory in §3 reflects the canonical state after the 2027-01-02T06:51Z clean
rebuild applied at commit `26ea4e0`; the pre-rebuild vintage is preserved in
`data/backups/pre-rebuild-20270102T064900Z/`. See the
[clean rebuild report](../implementation/clean-db-rebuild-20270102.md).

## 1. Rules

- **One canonical data tree.** All local runtime data lives inside
  `<project>/data/` (gitignored); nothing in `data/` travels with Git.
  `sources.DATA_ROOT` and every prospective tool resolve paths from the
  checkout root. Keep sync staging and tarballs inside the workspace too, for
  example `data/sync/<UTC>/`, and remove them after verification.
- **Never merge two SQLite databases with ad-hoc SQL.** Pick one canonical
  lineage (or rebuild from raw inputs on the canonical machine) and preserve
  the other as a dated archive. Do not `ATTACH`/`INSERT` rows between
  `player-projections.sqlite3` files, and do not concatenate capture stores.
- **One writer per lineage.** Designate a primary machine for
  `model refresh` and live `pretip_capture`. A second machine is a replica
  (read-only, updated by re-running this plan) or starts a new protocol/store
  version; it must not independently append to the same capture lineage.
- **Immutable evidence stays immutable.** Capture records, store manifests,
  capture manifests, universes, label packages, grade directories, frozen
  protocols and tracked evidence under `implementation/` are copied or
  preserved byte-for-byte, never hand-edited. Only the two grading pointer
  files (`current.json`, `latest.json`) are machine-local indexes.
- **Keep a dated backup of the losing side.** Before replacing data on the
  target, move the old tree under `data/backups/consolidation-<UTC>/` until
  the import is verified. Re-run this plan when a refresh or new capture
  changes the canonical tree.
- **Different code commits, different data.** Align Git on both machines
  before importing data. Schema migrations on write paths are idempotent, but
  old code should not be run against newer evidence, and tracked evidence
  travels through Git, not through the data bundle.

## 2. What is in `data/` and how authoritative it is

| Layer / paths | Role | Authority / rebuild | How to consolidate |
| --- | --- | --- | --- |
| `data/player-projections.sqlite3` (+ `-wal`, `-shm`, `refresh.lock`) | Serving/refresh DB: 80 tables, including append/version tables, injury history, schedule revisions, snapshot/publication identity and scorecard evidence. Prospective commands read it read-only. | Rebuildable from raw inputs with `model refresh --offline` (~32 min), or copy one canonical DB. Do not merge rows from two DBs. | Export one consistent copy; archive the other DB as a dated backup. Remove stale `-wal`/`-shm` before placing the file. |
| `data/eval/prospective-2027/working/pretip-v2-20270101T2200Z.sqlite3` | Read-only origin-known snapshot pinned by the `capture-v2` store (`sourceHashes.database = dfc8c5be…`). | Immutable for this store; do not overwrite with a newer refresh. A newer refresh is a *new* snapshot for future work, never a replacement for this pin. | Copy raw bytes; verify hash. Keep the path exactly as recorded in `store/manifest.json` and the capture manifest slots (`producer.database`/`databasePath`). |
| `data/eval/prospective-2027/working/priors-local/` | Locally reconstructed Task 2 diagnostic prior pool pinned by `capture-v2` (`priorPool = 312705d8…`, `priorPoolMeta = e0b38a7c…`). | Reconstruction substitute; the archived Task 2 pickle (`2392b9ed…`) is absent here. The frozen store pins these exact hashes. | Copy both files with the store. Pass `--prior-pool`/`--prior-pool-meta` explicitly. Do not swap pools under an existing store. |
| `data/archive/` (14 Parquet files), `data/sleeper/1411448359499075584/` (`league-2026.json`, `rosters.json`), `data/schedule.json`, `data/fetch-report.json` | Public archive partitions, saved Sleeper inputs, synthesized schedule and fetch manifest. | Rebuildable with [`fetch_local_data.py`](../implementation/scripts/fetch_local_data.py). `fetch-report.json` records byte counts and SHA-256s, and also source-machine absolute paths. | Copy the whole set or re-fetch with `--force` on the primary. Do not mix Parquet partitions from different fetch times. Compare hashes against `fetch-report.json` by local filename. |
| `data/eval/prospective-2027/capture-v2/` (`capture-manifest.json`, `universe.jsonl`, `store/manifest.json`, `store/forecast-records.jsonl`, `store/append-log.jsonl`, `store/.lock`, `staging/*.json.gz`) | Immutable append-only v2 H24 forecast store: 4 slots, 554 records (90+170+96+198), 277 cases. | Single canonical store per protocol/snapshot lineage. `store/manifest.json` is written once; `storeRecordsSha256` and `recordsSha256` are prefix hashes of the store after each append. `store/.lock` is ephemeral. | Copy the whole root including `staging/` (referenced by the capture manifest); omit `store/.lock`. Never splice JSONL rows or rewrite manifests. |
| `data/eval/prospective-2027/grading/final-labels/lbl-*` and `grading/grades/grade-*` | Content-addressed verified-final label packages (`final-labels.jsonl`, `final-manifest.json`) and grades (`grade-manifest.json`, `scorecard.json`, `scorecard-tables.md`, `episode-summary.json`). | Immutable evidence. Keys are derived from content (`lbl-<hash>`, `grade-<hash>`). Distinct directories can be unioned; the same key with different content is a conflict to investigate. | Copy directories byte-for-byte; union missing keys from the other side. Manifests and scorecards embed source absolute paths as provenance. |
| `data/eval/prospective-2027/grading/final-labels/current.json`, `grading/grades/latest.json` | Machine-local pointers to the current label package and latest grade. | Regenerable index files; they embed absolute `packageDir`/`gradeDir`. | Rebase the two path fields if the target checkout path differs; leave the hash/key fields unchanged. |
| `data/eval/prospective-2027/reconstructed-v1/` | Scratch v1 store rebuilt from tracked first-pair evidence for the v1 regrade (`grade-7603562ab76bdf77`, label package `lbl-07da86cccbd6b07a`). | Reproducible from tracked evidence; optional in a bundle. | Copy if space allows; do not confuse with the original v1 store at `capture/`. |
| Historical artifacts if present on another machine: `data/eval/20261229/`, `data/eval/20261230/`, `data/eval/prospective-2027/capture/` (v1), `data/backups/` | Original replay DB, Task 2 artifacts/archived prior pickle (`data/eval/20261230/online-role-updates/priors/diagnostic.pkl`), original v1 live store and retained restore points. | Irreplaceable when present; absent on this machine. | Import alongside the canonical tree preserving relative paths. Do not merge these DBs into the main DB. |

Do not include in a bundle: `*.sqlite3-wal`, `*.sqlite3-shm`, `*.lock`
(including `player-projections.refresh.lock` and `capture-v2/store/.lock`),
`data/sync/` staging, `data/backups/` (unless you deliberately want old restore
points), `model/.venv/`, `__pycache__/` or `.git/`.

### Portable vs machine-local paths

- **Relative and portable** (resolve from the checkout root on any machine):
  `sources.DATA_ROOT`, `pretip_grade.ROOT`, `pretip_capture.ROOT`, capture
  manifest `storeDir`/`staging[].path`/`databasePath`/`universe.path`, store
  manifest `producer.database`/`protocol.path`, and all command paths in the
  runbook. Preserve the layout under `data/` and these continue to work.
- **Absolute and machine-local**: `grading/final-labels/current.json`
  (`packageDir`), `grading/grades/latest.json` (`gradeDir`),
  `final-manifest.json` (`packageDir`), the label package path recorded inside
  `scorecard.json`, and the absolute paths inside `data/fetch-report.json`.
  These are source-machine provenance records; do not rewrite them. Rebase only
  the two pointers when the target path differs. If target uses the same
  absolute checkout path, pointers work unchanged.

### What `resume --check-only` does and does not check

`resume --check-only` validates the **latest** captured slot against the
current store and returns `action="replayed"`, `ok=true`,
`metadata.complete=true`, writing nothing. Running it for an **earlier** slot
currently returns `action="metadata_conflict"` (`records.recordsSha256` from
the manifest at that append vs the expected current cumulative store hash)
because later slots have appended since; that is expected and is not evidence
of corruption. Verify earlier slots through the manifest/append-log prefix
chain in Appendix A instead.

## 3. Current inventory (machine A, 2027-01-02 UTC, commit `26ea4e0`)

### 3.1 Main database and snapshots

| Artifact | Bytes | SHA-256 | Notes |
| --- | ---: | --- | --- |
| `data/player-projections.sqlite3` | 234,086,400 | `4963e0fc077bc0db85044811ad1d75fa22d2759bd1ff013925a0a17699027c9d` | 80 tables; `integrity_check=ok`; no FK violations; appearances 45,837; team_games 3,482; final_game_coverage 2,460; final_player_coverage 45,837; injury_report_editions 1,291; source_revision_meta 49,319; `snapshots=1`, `publication_identity=1` (issued/published `2027-01-02T06:51:47.708950+00:00`). |
| `data/eval/prospective-2027/working/pretip-v2-20270101T2200Z.sqlite3` | 233,627,648 | `dfc8c5be4117d71d6658cff4480b1d42999a17330421d361f9a437b5072415ea` | Pinned capture-v2 snapshot from the earlier 2027-01-01 rebuild. Now an older vintage than the canonical main DB (`dfc8c5be…` vs `4963e0fc…`). Keep immutable. |
| `data/eval/prospective-2027/working/pretip-v2-20270101T2300Z.sqlite3` | 233,627,648 | `dfc8c5be4117d71d6658cff4480b1d42999a17330421d361f9a437b5072415ea` | Duplicate copy of the 2200Z snapshot, referenced by nothing under `data/`. Optional dedupe: remove it (and its sidecars) to save 223 MiB before bundling. |
| `data/eval/prospective-2027/working/priors-local/diagnostic-local.pkl` | 8,891,010 | `312705d85945ba55d382e3ed76106a8b6e4d71dfee3496e1fbb6b72844e28518` | Pinned by `capture-v2/store/manifest.json` `sourceHashes.priorPool`. |
| `data/eval/prospective-2027/working/priors-local/prior-pools-local.json` | 7,244 | `e0b38a7c408088a30fc2be77df1f2bbf6a2facd93592b85ab743b009f2ccdd99` | Pinned by `sourceHashes.priorPoolMeta`. |

Export note: a SQLite `.backup` produces a consistent standalone copy but its
SHA-256 can differ from the live file even when the logical content is
identical (for the pre-rebuild DB the raw file/snapshot was `dfc8c5be…` while
`.backup` produced `7c6f5c09…`). Record `mainDb.live` and `mainDb.bundle`
separately in the bundle manifest; do not expect the bundle copy to equal a
raw DB or snapshot hash. The pinned snapshot is copied as raw bytes and must
stay `dfc8c5be…`.

**Pre-rebuild backup (2027-01-02T06:51Z rebuild).** The previous canonical
vintage is preserved under `data/backups/pre-rebuild-20270102T064900Z/`:
`player-projections.sqlite3` (`.backup`, `7c6f5c09…`), raw old main DB
`player-projections-live-dfc8c5be.sqlite3` (`dfc8c5be…`), `raw/archive/`,
`raw/sleeper/`, `raw/schedule.json` (`e24b9a11…`) and `raw/fetch-report.json`
(`7011028b…`), with `SHA256SUMS`. Restore from there to roll back the rebuild.

### 3.2 Raw inputs

| Artifact | Bytes | Verification |
| --- | ---: | --- |
| `data/archive/` (14 files) | 20,542,197 total | All 14 SHA-256s match `data/fetch-report.json` (2027-01-01 coverage). |
| `data/sleeper/1411448359499075584/league-2026.json` | 2,609 | `dd787bf72bb8fdb8414ccd83b17386f126de8f5cb047497f2f2470375facc7ba` |
| `data/sleeper/1411448359499075584/rosters.json` | 21,059 | `9570d73e2abec6528d2723983786eb8e118d620909e5949be3dba09248207054` |
| `data/schedule.json` | 850,348 | `9220065f7ee3845840f314df6acaf02678973e3dd55ab65b54cf752ba1219bb6` (1,230 games, 511 final, 719 scheduled) |
| `data/fetch-report.json` | 5,724 | `ef9fcdd1a879ba62ba8044258b453abf77aba1b703c3ac0e26bea3cbb04d1383`; identical to the retained `data/fetch-report-20270102T065500Z.json`; contains workspace absolute paths (informational). The old report is in the pre-rebuild backup. |

### 3.3 v2 capture store (`capture-v2`)

| Artifact | Bytes | SHA-256 / value |
| --- | ---: | --- |
| `capture-manifest.json` | 51,217 | `b83bc1c8eab8f6407db1f189edf0ce85c9e62afbf0c3f7280a0a0b08f65b7f96` |
| `universe.jsonl` | 257,376 | `f77975a1cbf2edb9bf040460fdc283efa97eb1b1c23d4e7453cbd862ec8dcba9` (277 rows) |
| `store/manifest.json` | 10,069 raw | raw `a5f8e8a403dcd6775c9dacfe7a76ced221d138921569ae1ccef0993aeda046ba`; **canonical** `pc.manifest_sha256(...)` = `233fe2caf36ce6a16354628cee284387735d82abd1714ac697bb6efec7f7fc31` (matches `capture-manifest.storeManifestSha256`) |
| `store/forecast-records.jsonl` | 5,747,986 | `32adb9b39eb9acf1a0e6f0b2cfa22f0776ae7de1acb82c8ef81568298bca8db3` (554 lines) |
| `store/append-log.jsonl` | 50,668 | `21da7c89200b51bfdcdd713859393e9c3ffd540d69b7a2e0966351e793563ecb` (4 append rows) |
| `staging/H24_*.json.gz` (4 files) | 612,856 total | Referenced by the capture manifest; include in the bundle. |
| `store/.lock` | ephemeral | Exclude from the bundle. |

Slots (in append order):

| `originSlot` | Records | `actualIssueUtc` | `actualCommitUtc` | `recordsSha256` (= store prefix hash) |
| --- | ---: | --- | --- | --- |
| `H24@2027-01-01T22:00:00Z` | 90 | `2027-01-01T22:26:10Z` | `2027-01-01T22:26:10Z` | `0d901e33…` |
| `H24@2027-01-02T00:00:00Z` | 170 | `2027-01-01T23:52:00Z` | `2027-01-01T23:52:00Z` | `78e0b24e…` |
| `H24@2027-01-02T00:30:00Z` | 96 | `2027-01-02T00:51:45Z` | `2027-01-02T00:51:45Z` | `4be59770…` |
| `H24@2027-01-02T01:00:00Z` | 198 | `2027-01-02T00:55:24Z` | `2027-01-02T00:55:25Z` | `32adb9b3…` |

The `capture-v2` store pins: `sourceHashes.database = dfc8c5be…`,
`priorPool = 312705d8…`, `priorPoolMeta = e0b38a7c…`,
`protocol.sha256 = 5fd85b11…` (frozen v2), `protocol.path =
implementation/prospective-2027/protocol/protocol.json`, and
`producer.database = data/eval/prospective-2027/working/pretip-v2-20270101T2200Z.sqlite3`.
`resume` for existing rows derives the database pin from the store manifest;
`preflight`/`capture` must be passed the pinned snapshot explicitly.

### 3.4 Grading evidence

| Package | Kind | Content |
| --- | --- | --- |
| `lbl-07da86cccbd6b07a` | final labels | 867 labels; labels SHA `5bf248775f4d749a…`; manifest SHA `1b14ec37fb1f4d66…` |
| `lbl-5ac143ad0074a8af` | final labels | 965 labels; labels SHA `0323cc58f7adf56a…`; manifest SHA `5bdeb7e1e718bf14…` |
| `lbl-a4e7a47e1a67752c` | final labels | 5,774 labels; labels SHA `85e2f6308965b0fef670ec960533b29bb30e73ca4d66a1813eb92aca8e42ebce`; manifest SHA `be0b46402e1011cc9f3ec5d5745b7e1ca21ad8d886827ec294c3a0c817f0f176` |
| `lbl-de38f20263c1e6d0` | final labels | 2,947 labels; labels SHA `8f949ece85cab8dc…`; manifest SHA `159e4ce5b40c1294…` |
| `grade-7603562ab76bdf77` | v1 regrade | labels `lbl-07da…`; conclusion `pending_headline_minimum`; manifest SHA `5927bf0cdce374e6…` |
| `grade-951f961f5b9d0f81` | v2 grade | labels `lbl-de38…`; conclusion `pending_no_verified_played_outcomes`; manifest SHA `bc6ef751b3820fa0…` |
| `grade-ae2c936830217551` | cumulative v2 grade (current latest) | labels `lbl-a4e7…`; 277 full-eligible/captured cases, 0 matched pairs; conclusion `pending_no_verified_played_outcomes`; content SHA `f94859ae01b671ac752589962aac8b7f5d46b4c3df278000748850e9853ddb0c`; manifest SHA `b7e4574f9a6b079022a618afd392dc7582377a14823ea3345fda91286a6dbddf` |
| `grade-e1c3ff80677e99e8` | v2 grade | labels `lbl-5ac1…`; conclusion `pending_no_verified_played_outcomes`; manifest SHA `99f74350bbf1a275…` |
| `final-labels/current.json` | pointer | `labelRevisionKey=lbl-a4e7…`; `packageDir` absolute; `generatedAtUtc=2027-01-02T00:57:19Z` |
| `grades/latest.json` | pointer | `gradeKey=grade-ae2c…`; `gradeDir` absolute; `releaseConclusion=pending_no_verified_played_outcomes` |

`final-labels/lbl-a4e7…/final-manifest.json` and
`grades/grade-ae2c…/scorecard.json` contain the absolute source checkout path
(`/home/aether/Documents/fantasy-basketball-projections/...`). That is
historical provenance; rebase only the pointers when importing at a different
path. `ingest-labels` replay preserves an existing package's manifest and
rewrites `current.json` for the target root; `grade` includes the label
package absolute path in its scorecard, so replaying an existing grade on a
different checkout path can report a content-hash difference (see §5.4).

### 3.5 Not present on this machine (import from the archive machine if it has them)

- Original replay DB `data/eval/20261229/dec16-29/working/coverage.sqlite3`
  (if present on the other machine).
- Task 2 artifacts under `data/eval/20261230/online-role-updates/`, including
  the archived diagnostic prior pool
  `data/eval/20261230/online-role-updates/priors/diagnostic.pkl` (SHA-256
  `2392b9ed…`).
- Original v1 capture store `data/eval/prospective-2027/capture/` and the
  original pending grade/label package (`grade-d0dd6f6d3bf03bd3`,
  `lbl-53f1c103da8754a4`).
- Original-machine retained restore points under `data/backups/` (none here;
  the only local backup is the pre-rebuild vintage described in §3.1).
- `reconstructed-v1/` is a local substitute for the v1 store, not the original
  evidence.

### 3.6 Environment

Python `3.14.10`, NumPy `2.5.5`, SciPy `1.18.1`, scikit-learn `1.10.0`,
PyArrow `26.0.1`; `requirements.txt` SHA-256
`2c0eb87fdf9a28b6396615fafcd1aa34bfbd9c400f286b81a9e0fdd0e9ee4102`;
`model/.venv` is not copied by the bundle.

## 4. Which machine is canonical?

### 4.1 Compare both machines first

Run on each machine from the project root (all reads are read-only):

```sh
git rev-parse HEAD
git status --porcelain
sha256sum data/player-projections.sqlite3
ls -l data/eval/prospective-2027/working/*.sqlite3
ls data/eval/prospective-2027/grading/final-labels data/eval/prospective-2027/grading/grades
$PY -c "import json; from model import prospective_contract as pc; print(pc.manifest_sha256(json.load(open('data/eval/prospective-2027/capture-v2/store/manifest.json'))))"
$PY -c "import json; cm=json.load(open('data/eval/prospective-2027/capture-v2/capture-manifest.json')); print([(s['originSlot'], s['records']['count']) for s in cm['slots']])"
```

Compare with §3 and fill in the decision table below in the merge log. Also
check for unique historical directories from §3.5.

### 4.2 Decision matrix

| Situation | Canonical choice | Action |
| --- | --- | --- |
| Main DBs are byte-identical (or logically identical by counts/coverage) | Either; use the machine that owns the active capture store | No DB merge needed. Sync the evidence tree (grading/capture/priors/raw inputs) if missing; archiving the redundant DB is unnecessary. |
| One DB is a verified superset/newer refresh (more verified finals, same schema/integrity) | The newer DB | Back up the older DB under `data/backups/`, replace the inactive main DB, keep the pinned capture snapshot untouched. Re-run the §5.5 checks. |
| One DB has unique history/calibration artifacts (e.g., original replay/calibration history), the other is a rebuilt DB | **Do not row-merge.** Prefer the rebuilt DB for the v2 continuation it already supports (`dfc8c5be…`), and preserve the history-bearing DB as a dated backup/archive; if it is a superset that passes the current code's checks, it may instead become canonical after backup and verification. | Copy the history-bearing DB and its artifacts into `data/backups/` (and its unique directories into `data/eval/...`), and record which evidence belongs to which DB. Historical reproduction/calibration can run explicitly against the archived DB; do not swap it under pinned v2 evidence. |
| Both machines refreshed/captured independently | The machine that owns the active capture lineage (the store's pinned snapshot, currently `dfc8c5be…`) | Archive the other main DB; do not merge. Union distinct content-addressed `lbl-*`/`grade-*` dirs. Keep separate capture stores separate; only recover a shared-lineage store through the tool (below). |
| `capture-v2` stores differ | The store with the complete lineage | If and only if both store manifests have the same canonical hash and the same pinned snapshot hash, missing slots may be recoverable by copying the other machine's `staging/` payload into the canonical store and running `resume --check-only` then `resume` for that origin (single writer, no hand edits). If store manifests differ or staging is missing, keep both stores as separate evidence and grade each separately or start a new protocol/store version. Never concatenate records/append logs/manifests. |
| Grading dirs differ | Union | Copy missing `lbl-*`/`grade-*` dirs byte-for-byte; content keys should match content hashes. Same key with different bytes is a conflict — stop and investigate, do not overwrite. Regenerate/rebase pointers per §5.4. |
| Raw inputs differ | Newer complete set or fresh fetch | On the primary run `fetch_local_data.py --force`, then offline refresh (or copy the newer complete archive/Sleeper/schedule set). Do not combine Parquet partitions from different fetch times. |
| Archived Task 2/Dec 29 evidence exists only on the secondary | Secondary's evidence is unique | Import those directories alongside the canonical tree, preserving relative paths. Do not replace the pinned local prior pool under `capture-v2`; the archived pool can unskip `PretipServingIntegrationTest` and serve new runs/protocol revisions. |
| Target checkout path differs from source | Source's data remains canonical | Copy evidence; rebase only the two grading pointers; leave manifests/scorecards/fetch-report paths as provenance. |

**If undecided:** keep the current rebuilt lineage (`dfc8c5be…`) canonical for
the active v2 store, preserve the other machine's tree in `data/backups/` (and
its unique directories/artifacts), and do not delete anything until the target
is verified and the user has reviewed both inventories.

## 5. Playbook: move the canonical tree from machine A to machine B

Assumptions: A is the canonical source; B is the target; both are at the same
Git commit; no live capture window is in progress; all work happens under
`<project>/data/`. Commands run from the project root with the pinned
interpreter:

```sh
export PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
PY=model/.venv/bin/python
```

### 5.1 Prepare and freeze both machines

1. Align Git (`git rev-parse HEAD` on both; update B to the commit recorded in
   the bundle manifest). Make sure `git status --porcelain` is clean before
   exporting.
2. Stop writers on A and B: API/refresh processes, grading, and any
   `pretip_capture` run. Wait for a live capture window to finish rather than
   freezing mid-capture. Check for active processes and locks:

```sh
pgrep -af 'model\.pretip|python.*-m model( |$)|implementation/scripts' || true
ls -l data/player-projections.refresh.lock data/player-projections.sqlite3* 2>/dev/null || true
```

3. On A, flush the WAL and confirm the live DB is healthy (read-only check):

```sh
sqlite3 data/player-projections.sqlite3 "PRAGMA wal_checkpoint(TRUNCATE);"
sqlite3 data/player-projections.sqlite3 "PRAGMA integrity_check;"
```

### 5.2 Build the canonical bundle on A

```sh
TS=$(date -u +%Y%m%dT%H%M%SZ)
SYNC=data/sync/$TS
PK="$SYNC/payload/data"
mkdir -p "$SYNC/payload/data/eval/prospective-2027/working"

# 1) Consistent standalone copy of the main DB (do not copy *.sqlite3-wal/-shm).
sqlite3 data/player-projections.sqlite3 ".backup '$SYNC/payload/data/player-projections.sqlite3'"
sqlite3 "$SYNC/payload/data/player-projections.sqlite3" "PRAGMA integrity_check;"

# 2) Copy the canonical evidence tree, preserving relative paths.
cp -a data/archive "$PK/archive"
cp -a data/sleeper "$PK/sleeper"
cp -a data/schedule.json data/fetch-report.json "$PK/"
cp -a data/eval/prospective-2027/working/pretip-v2-20270101T2200Z.sqlite3 "$PK/eval/prospective-2027/working/"
cp -a data/eval/prospective-2027/working/priors-local "$PK/eval/prospective-2027/working/"
cp -a data/eval/prospective-2027/capture-v2 "$PK/eval/prospective-2027/"
cp -a data/eval/prospective-2027/grading "$PK/eval/prospective-2027/"
cp -a data/eval/prospective-2027/reconstructed-v1 "$PK/eval/prospective-2027/"

# 3) Include unique historical artifacts if present on A.
for extra in eval/20261229 eval/20261230 eval/prospective-2027/capture; do
  [ -e "data/$extra" ] && mkdir -p "$PK/$(dirname "$extra")" && cp -a "data/$extra" "$PK/$extra"
done

# 4) Drop ephemeral locks and sidecars from the payload.
find "$SYNC/payload" \( -name '*.lock' -o -name '*.sqlite3-wal' -o -name '*.sqlite3-shm' \) -delete
```

If you want the main DB bytes to remain identical to the source instead of a
`.backup` copy, copy `data/player-projections.sqlite3` directly **after**
`wal_checkpoint(TRUNCATE)` with all writers stopped; record either export's
SHA-256 in the manifest.

Write `BUNDLE-MANIFEST.json` using the pinned environment (records Git commit,
Python version, live and bundle DB hashes, pinned snapshot, store canonical
hash, slots, grading keys and raw-input sizes):

```sh
$PY - "$SYNC/payload" <<'PY'
import hashlib, json, platform, subprocess, sys
from datetime import datetime, timezone
from pathlib import Path
from model import prospective_contract as pc

payload = Path(sys.argv[1]).resolve()
root = Path.cwd()

def sha(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()

def info(path):
    path = Path(path)
    return {"bytes": path.stat().st_size, "sha256": sha(path)}

data = payload / "data"
cm = json.loads((data / "eval/prospective-2027/capture-v2/capture-manifest.json").read_text())
sm = json.loads((data / "eval/prospective-2027/capture-v2/store/manifest.json").read_text())
cur = json.loads((data / "eval/prospective-2027/grading/final-labels/current.json").read_text())
lat = json.loads((data / "eval/prospective-2027/grading/grades/latest.json").read_text())
manifest = {
    "schema": "project-data-sync-1",
    "createdAtUtc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
    "source": {
        "path": str(root),
        "gitCommit": subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
        "gitStatus": subprocess.check_output(["git", "status", "--porcelain"], text=True).strip(),
        "python": platform.python_version(),
        "requirementsSha256": sha(root / "requirements.txt"),
    },
    "mainDb": {
        "live": info(root / "data/player-projections.sqlite3"),
        "bundle": info(data / "player-projections.sqlite3"),
    },
    "pinnedSnapshot": {
        "path": "data/eval/prospective-2027/working/pretip-v2-20270101T2200Z.sqlite3",
        **info(data / "eval/prospective-2027/working/pretip-v2-20270101T2200Z.sqlite3"),
    },
    "captureV2": {
        "captureManifest": info(data / "eval/prospective-2027/capture-v2/capture-manifest.json"),
        "storeManifestRaw": info(data / "eval/prospective-2027/capture-v2/store/manifest.json"),
        "storeManifestCanonicalSha256": pc.manifest_sha256(sm),
        "records": info(data / "eval/prospective-2027/capture-v2/store/forecast-records.jsonl"),
        "appendLog": info(data / "eval/prospective-2027/capture-v2/store/append-log.jsonl"),
        "slots": [
            {"originSlot": s.get("originSlot"), "records": (s.get("records") or {}).get("count"),
             "issue": s.get("actualIssueUtc"), "commit": s.get("actualCommitUtc")}
            for s in cm["slots"]
        ],
    },
    "grading": {
        "currentLabelKey": cur.get("labelRevisionKey"),
        "currentFinalManifestSha256": cur.get("finalManifestSha256"),
        "latestGradeKey": lat.get("gradeKey"),
        "latestGradeManifestSha256": lat.get("gradeManifestSha256"),
        "latestReleaseConclusion": lat.get("releaseConclusion"),
    },
    "rawInputs": {
        "fetchReport": info(data / "fetch-report.json"),
        "schedule": info(data / "schedule.json"),
        "archiveFiles": len(list((data / "archive").glob("*"))),
        "archiveBytes": sum(p.stat().st_size for p in (data / "archive").glob("*")),
        "sleeperFiles": len(list((data / "sleeper").rglob("*.json"))),
    },
}
(payload / "BUNDLE-MANIFEST.json").write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n")
print("wrote", payload / "BUNDLE-MANIFEST.json")
PY
```

Then create checksums and the tarball:

```sh
( cd "$SYNC/payload" && find . -type f ! -name SHA256SUMS -print0 | sort -z | xargs -0 sha256sum > SHA256SUMS )
tar --zstd -cf "$SYNC/consolidated-data.tar.zst" -C "$SYNC" payload
( cd "$SYNC" && sha256sum consolidated-data.tar.zst > consolidated-data.tar.zst.sha256 )
du -h "$SYNC/consolidated-data.tar.zst"
```

The full payload is roughly 500 MiB uncompressed (main DB + pinned snapshot
dominate); dedupe the duplicate `2300Z` snapshot first if you want to save
space. Keep the bundle in `data/sync/$TS/` until B is verified.

### 5.3 Transfer to B

Copy `consolidated-data.tar.zst` and `consolidated-data.tar.zst.sha256` into
B's `data/sync/$TS/` (scp/sftp/USB/ssh; `rsync` is not installed here). On B:

```sh
SYNC=data/sync/<TS>          # same timestamp directory under B's data/
( cd "$SYNC" && sha256sum -c consolidated-data.tar.zst.sha256 \
  && tar --zstd -xf consolidated-data.tar.zst \
  && cd payload && sha256sum -c SHA256SUMS )
```

Confirm the bundle manifest's `source.gitCommit` matches B's `git rev-parse
HEAD` and that B's Python/requirements match (§3.6) before proceeding. Keep
`SYNC` (and `PY`) set in the shell used for §5.4/§5.5; all commands below run
from the project root.

### 5.4 Apply on B

Stop all writers on B first. Move B's existing active data aside (under
`data/backups/`, which is not moved), then install the bundle. This keeps B's
old tree available for rollback and for restoring any unique evidence that
the bundle did not contain.

```sh
BACKUP=data/backups/consolidation-<TS>
mkdir -p "$BACKUP"
for item in player-projections.sqlite3 player-projections.sqlite3-wal \
            player-projections.sqlite3-shm schedule.json fetch-report.json \
            archive sleeper eval; do
  [ -e "data/$item" ] && mv "data/$item" "$BACKUP/"
done
rm -f data/player-projections.refresh.lock

# Install the canonical bundle.
rm -f data/player-projections.sqlite3-wal data/player-projections.sqlite3-shm
cp -a "$SYNC/payload/data/player-projections.sqlite3" data/player-projections.sqlite3
mkdir -p data/eval/prospective-2027/working
cp -a "$SYNC/payload/data/eval/prospective-2027/working/." data/eval/prospective-2027/working/
cp -a "$SYNC/payload/data/archive" data/archive
cp -a "$SYNC/payload/data/sleeper" data/sleeper
cp -a "$SYNC/payload/data/schedule.json" data/schedule.json
cp -a "$SYNC/payload/data/fetch-report.json" data/fetch-report.json
cp -a "$SYNC/payload/data/eval/prospective-2027/capture-v2" data/eval/prospective-2027/capture-v2
cp -a "$SYNC/payload/data/eval/prospective-2027/grading" data/eval/prospective-2027/grading
cp -a "$SYNC/payload/data/eval/prospective-2027/reconstructed-v1" data/eval/prospective-2027/reconstructed-v1
```

`fetch-report.json` keeps the source machine's absolute paths as a fetch
record; do not edit it. Local verification compares archive/Sleeper hashes by
filename.

**Restore any unique target evidence from `$BACKUP` that the bundle lacked**
(never overwrite imported canonical files):

```sh
# Historical directories (replay DB, Task 2 artifacts, original v1 capture store).
for extra in eval/20261229 eval/20261230 eval/prospective-2027/capture; do
  if [ -e "$BACKUP/$extra" ] && [ ! -e "data/$extra" ]; then
    mkdir -p "data/$(dirname "$extra")"
    cp -a "$BACKUP/$extra" "data/$extra"
  fi
done

# Additional snapshots under working/ (e.g., for an old store/protocol).
for f in "$BACKUP"/eval/prospective-2027/working/*.sqlite3; do
  [ -e "$f" ] || continue
  name=$(basename "$f")
  [ -e "data/eval/prospective-2027/working/$name" ] || cp -a "$f" "data/eval/prospective-2027/working/$name"
done
# Repeat similarly for any other unique files under working/ (e.g., an old
# prior pool) that the bundle did not include.

# Union content-addressed label/grade dirs missing from the bundle.
for kind in final-labels grades; do
  for d in "$BACKUP"/eval/prospective-2027/grading/$kind/*/; do
    [ -d "$d" ] || continue
    name=$(basename "$d")
    [ -e "data/eval/prospective-2027/grading/$kind/$name" ] || cp -a "$d" "data/eval/prospective-2027/grading/$kind/$name"
  done
done
```

If the same `lbl-*`/`grade-*` key exists in both trees with different bytes,
stop and compare; content-addressed keys should match. Do not copy backup
pointer files (`current.json`, `latest.json`); the bundle's pointers select
the canonical current/latest, unless you deliberately choose a different
current grade and record why.

**Rebase the two grading pointers** (safe to run even when the target path is
the same as the source; it is a no-op then). Run only after the target
packages/grades are in place:

```sh
$PY - <<'PY'
import json
from pathlib import Path
root = Path("data/eval/prospective-2027/grading").resolve()
p = root / "final-labels" / "current.json"
d = json.loads(p.read_text())
d["packageDir"] = str(root / "final-labels" / d["labelRevisionKey"])
p.write_text(json.dumps(d, indent=2, sort_keys=True) + "\n")
p = root / "grades" / "latest.json"
d = json.loads(p.read_text())
d["gradeDir"] = str(root / "grades" / d["gradeKey"])
p.write_text(json.dumps(d, indent=2, sort_keys=True) + "\n")
print("rebased pointers to", root)
PY
```

Do **not** rewrite `final-manifest.json` or `scorecard.json`; they record the
source absolute path as provenance. On the same absolute checkout path,
pointers already resolve as copied. On a different path, future new label
packages/grades created under the target path work normally. Re-running
`ingest-labels` for an existing package replays the package and rewrites
`current.json` with the target path. Re-running `grade` for an existing grade
on a different root can report a content-hash difference because the scorecard
includes the label package path; if that happens, do not pass `--force` to
rewrite evidence — keep the copied evidence and rebased pointers, or grade
into a separate `--out-root`.

**Capture continuation on B:** `capture-v2` pins
`data/eval/prospective-2027/working/pretip-v2-20270101T2200Z.sqlite3`
(`dfc8c5be…`), not the main DB. Always pass `--db` = that snapshot (and the
local `--prior-pool`/`--prior-pool-meta` paths) to `preflight`/`capture`; do not
rely on the default `--db data/player-projections.sqlite3`, especially after a
`.backup` export whose hash differs. `resume` for existing rows derives the pin
from the store manifest.

### 5.5 Verify B

1. Verify the imported payload checksums, then run the verification snippet in
   Appendix A. Expected results include:
   - main DB `integrity_check=ok`, no FK violations, 80 tables, key row counts
     `(45837, 3482, 1, 1)`;
   - pinned snapshot SHA `dfc8c5be…`; store canonical hash `233fe2ca…` and
     records SHA `32adb9b3…`; all four slots present in order;
   - prior pool `312705d8…` and prior metadata `e0b38a7c…` match store pins;
   - `current.json` → `lbl-a4e7…`, `latest.json` → `grade-ae2c…`, both
     manifests match pointer hashes;
   - all 14 archive hashes, schedule, and Sleeper hashes match
     `fetch-report.json`.
2. Confirm the main DB copy equals the bundle manifest's `mainDb.bundle`
   hash (it will generally differ from `mainDb.live`/snapshot after a
   `.backup` export):

```sh
$PY -c "import hashlib,json; from pathlib import Path; m=json.load(open('$SYNC/payload/BUNDLE-MANIFEST.json')); print('main DB matches bundle', hashlib.sha256(Path('data/player-projections.sqlite3').read_bytes()).hexdigest()==m['mainDb']['bundle']['sha256'])"
```

3. Check the latest v2 slot is replay-complete and read-only (see the caveat
   about earlier slots in §2):

```sh
SNAP=data/eval/prospective-2027/working/pretip-v2-20270101T2200Z.sqlite3
CAP=data/eval/prospective-2027/capture-v2
POOL=data/eval/prospective-2027/working/priors-local/diagnostic-local.pkl
META=data/eval/prospective-2027/working/priors-local/prior-pools-local.json
$PY -m model.pretip_capture resume --origin 2027-01-02T01:00:00Z --slot H24 \
  --db "$SNAP" --capture-root "$CAP" \
  --protocol-file implementation/prospective-2027/protocol/protocol.json \
  --prior-pool "$POOL" --prior-pool-meta "$META" --check-only
```

Expect `action="replayed"`, `ok=true`, `metadata.complete=true`,
`databaseSha256=dfc8c5be…` and `appended=0`. Do not expect the same for the
earlier origins (see §2); their metadata is checked by the Appendix A prefix
chain instead.

4. Inspect the grade through the rebased pointer (compact summary so the
   5,774-ID label list is not printed):

```sh
$PY -m model.pretip_grade show | $PY -c 'import json,sys; d=json.load(sys.stdin); print(d["gradeKey"], d["releaseConclusion"], d["counts"]["fullEligibleDistinctOutcomes"], d["counts"]["matchedPairs"])'
```

Expect `grade-ae2c936830217551 pending_no_verified_played_outcomes 277 0`.

5. Run the targeted tests and fixture integrity check with the pinned
   environment:

```sh
$PY -m unittest model.test_saved_forecast_reads model.test_pretip_capture \
  model.test_pretip_grade model.test_model_readiness \
  model.test_schedule_import
$PY -m model.fixture_integrity verify
```

At this data state the suites run ~155 tests and pass with only the known
data-dependent skips (archived prior pool / historical baseline); `fixture
integrity verify` reports `ok=true`, no problems. Also confirm `git status
--porcelain` is clean and `git check-ignore data/player-projections.sqlite3`
still reports ignored.

6. If B's target tree contains restored unique evidence, also verify that
   evidence separately (`show-labels` summary, v1 regrade paths, archived
   replay DB integrity) rather than assuming the Appendix A checks cover it.

### 5.6 Rollback

If verification fails, stop writers and restore B's old tree from
`$BACKUP`; keep the imported files aside rather than deleting them:

```sh
# Confirm BACKUP resolves under data/backups/consolidation-<TS> first.
mkdir -p data/rollback-<TS>
for item in player-projections.sqlite3 player-projections.sqlite3-wal \
            player-projections.sqlite3-shm schedule.json fetch-report.json \
            archive sleeper eval; do
  [ -e "data/$item" ] && mv "data/$item" "data/rollback-<TS>/"
done
cp -a "$BACKUP"/. data/
rm -f data/player-projections.refresh.lock
```

Then verify the restored main DB (`PRAGMA integrity_check`, FK check, row
counts, snapshot/capture/grading pointers). Do not delete `$BACKUP`, the
payload, or the tarball until B's verification and any unique-evidence check
pass.

### 5.7 After success

- Remove `data/sync/$TS/payload` (and optionally the tarball) after the
  rollback window; keep `BUNDLE-MANIFEST.json`/`SHA256SUMS` in the backup or
  record their hashes in the merge log if you want a durable sync receipt.
- Record in `plan/implementation-agent.md`'s data-update log (or the relevant
  merge report): source/target machines, timestamp, Git commit, main DB backup
  hash, snapshot hash, store slots, grading keys and any restored unique
  evidence.
- Leave B's `$BACKUP` under `data/backups/consolidation-<TS>/` until the next
  known-good sync; then prune older backups per the
  [workflow cleanup rules](workflow.md).

## 6. Lighter options and advancing DB coverage

- **DB-only refresh** (target already has matching raw inputs, snapshot, store
  and grading): copy only the source's consistent DB backup (plus
  `archive/`/`sleeper/`/`schedule.json` if raw inputs changed), stop writers,
  move the old DB and its `-wal`/`-shm` to a dated backup, place the new DB,
  verify integrity and rerun the Appendix A DB checks. Do not replace
  `pretip-v2-20270101T2200Z.sqlite3`; keep it paired with the store.
- **Advance coverage with newer finals:** on the primary (writers stopped),
  back up the current DB, then:

  ```sh
  $PY implementation/scripts/fetch_local_data.py --force --json-out data/fetch-report.json
  $PY -m model --db data/player-projections.sqlite3 refresh \
    --league 1411448359499075584 --username aetherxt \
    --offline --archive-dir data/archive
  ```

  This takes about 32 minutes and rewrites `data/fetch-report.json` and the
  archive partitions. The existing `capture-v2` store remains pinned to
  `pretip-v2-20270101T2200Z.sqlite3` (`dfc8…`); do not overwrite that file.
  Grade the old store against the refreshed main DB with
  `python -m model.pretip_grade ingest-labels ... --db data/player-projections.sqlite3`
  and then `grade`; a newer DB state creates a new label package and grade
  directory while old directories are retained. For new capture windows,
  create a **new** consistent snapshot with a new filename and new store/
  protocol handling as appropriate. Record the new snapshot/store pins and
  re-run consolidation if the canonical tree changes.
- **Split captures on two machines:** if one machine captured later slots into
  a copy of the same store, prefer the copy with the most complete lineage.
  Only when both store manifests have the same canonical hash and pinned
  snapshot may you place the other machine's `staging/` payloads into the
  canonical `staging/` and let `resume` append the missing origins (run
  `--check-only` first; single writer). If the store manifests differ, keep
  both stores as separate evidence, grade each store against the same DB, and
  union the content-addressed grading dirs; do not hand-edit records/manifests.
- **Restoring the archived Task 2 prior pool:** copy
  `data/eval/20261230/online-role-updates/priors/diagnostic.pkl` (and its
  metadata) into place if another machine has it. This unskips the archived-pool
  integration test and enables the archived pool for new runs, but it must not
  replace `priorPool=312705d8…` under the already-pinned `capture-v2` store.
  A new protocol/store revision can pin the archived pool.

## 7. Do not

- Do not `git add data/` or expect Git to transfer data; do not store data in
  `Documents/data` or any sibling folder outside the workspace.
- Do not merge SQLite databases with `ATTACH`/`INSERT`/`dump` or splice JSONL
  records, append logs, capture manifests or store manifests by hand.
- Do not copy a live DB with active writers or stale `-wal`/`-shm` sidecars;
  remove sidecars before replacing a DB file, and remove stale lock files.
- Do not overwrite the pinned snapshot `pretip-v2-20270101T2200Z.sqlite3` with
  a newer refresh; do not change its relative path while the store exists.
- Do not swap prior pools, tuning or artifacts under an existing pinned store;
  do not pass a different `--db` snapshot to `preflight`/`capture` for
  `capture-v2`.
- Do not run `ingest-labels`/`grade --force` to paper over an absolute-path
  content-hash difference; keep copied evidence and rebase pointers instead.
- Do not treat `storeManifestSha256` as the SHA-256 of the `manifest.json`
  file; compare it with `pc.manifest_sha256(json.load(open(...)))` (raw file hash
  is different: `a5f8e8a4…` vs canonical `233fe2ca…` here).
- Do not delete the non-canonical DB, backups, or staging bundle until the
  target is verified and any unique evidence has been preserved.
- Do not run two machines writing the same capture lineage; one primary does
  refresh and live capture.

## 8. Checklist

- [ ] Both machines on the same Git commit and clean tree; writers stopped.
- [ ] Inventory from §4.1 compared; canonical source chosen and recorded.
- [ ] Main DB exported with `.backup` (or raw copy after checkpoint); hashes
      recorded; pinned snapshot kept byte-identical.
- [ ] Bundle includes raw inputs, snapshot, priors-local, capture-v2
      (including staging), grading dirs, optional reconstructed-v1/historical
      artifacts; no locks or `-wal`/`-shm`.
- [ ] `BUNDLE-MANIFEST.json`, `SHA256SUMS`, tarball and tarball checksum
      generated; tarball checksum verified on target.
- [ ] `SHA256SUMS` verified in extracted payload; Git commit and environment
      match on target.
- [ ] Target's old data moved under `data/backups/consolidation-<TS>/`; unique
      target evidence restored; bundle installed; stale sidecars/locks removed.
- [ ] Grading pointers rebased (or confirmed unchanged on same path).
- [ ] Appendix A checks pass; latest-slot resume `--check-only` returns
      `replayed`/`ok=true`; `pretip_grade show` summary and targeted tests pass.
- [ ] Capture continuation on target uses pinned snapshot + local prior pool
      explicitly.
- [ ] Sync recorded in the data-update log; old backups pruned only after the
      next known-good sync.

## Appendix A: local-data verification snippet

Run from the project root with the pinned environment after import. It writes
nothing (SQLite is opened read-only). Any `FAIL` prints `PROBLEMS [...]` and
exits non-zero.

```sh
$PY - <<'PY'
import hashlib, json, sqlite3
from pathlib import Path
from model import prospective_contract as pc

def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()

problems = []
def check(name, ok, detail=""):
    if not ok:
        problems.append(name)
    print(("OK  " if ok else "FAIL"), name, detail)

con = sqlite3.connect("file:data/player-projections.sqlite3?mode=ro", uri=True)
check("main DB integrity", con.execute("PRAGMA integrity_check").fetchone()[0] == "ok")
check("main DB foreign keys", not con.execute("PRAGMA foreign_key_check").fetchall())
check("main DB tables=80", con.execute("SELECT COUNT(*) FROM sqlite_master WHERE type='table'").fetchone()[0] == 80)
counts = con.execute(
    "SELECT (SELECT COUNT(*) FROM appearances),(SELECT COUNT(*) FROM team_games),"
    "(SELECT COUNT(*) FROM snapshots),(SELECT COUNT(*) FROM publication_identity)").fetchone()
check("main DB row counts", counts == (45837, 3482, 1, 1), str(counts))
con.close()

snap = Path("data/eval/prospective-2027/working/pretip-v2-20270101T2200Z.sqlite3")
check("pinned snapshot sha", sha(snap) == "dfc8c5be4117d71d6658cff4480b1d42999a17330421d361f9a437b5072415ea")

cap = Path("data/eval/prospective-2027/capture-v2")
cm = json.loads((cap / "capture-manifest.json").read_text())
sm = json.loads((cap / "store/manifest.json").read_text())
check("store canonical hash", pc.manifest_sha256(sm) == cm.get("storeManifestSha256") == "233fe2caf36ce6a16354628cee284387735d82abd1714ac697bb6efec7f7fc31")
check("store pins snapshot", sm["sourceHashes"]["database"] == sha(snap))
raw = (cap / "store/forecast-records.jsonl").read_bytes()
check("records sha", hashlib.sha256(raw).hexdigest() == "32adb9b39eb9acf1a0e6f0b2cfa22f0776ae7de1acb82c8ef81568298bca8db3")
lines = raw.splitlines(keepends=True)
cum, chain_ok = 0, True
for slot in cm["slots"]:
    cum += slot["records"]["count"]
    if hashlib.sha256(b"".join(lines[:cum])).hexdigest() != slot.get("storeRecordsSha256"):
        chain_ok = False
check("store prefix hashes", chain_ok and cum == len(lines), f"{cum} records")
check("capture slots", [(s["originSlot"], s["records"]["count"]) for s in cm["slots"]] == [("H24@2027-01-01T22:00:00Z", 90), ("H24@2027-01-02T00:00:00Z", 170), ("H24@2027-01-02T00:30:00Z", 96), ("H24@2027-01-02T01:00:00Z", 198)])

pp = Path("data/eval/prospective-2027/working/priors-local/diagnostic-local.pkl")
pm = Path("data/eval/prospective-2027/working/priors-local/prior-pools-local.json")
check("prior pool pinned", sha(pp) == sm["sourceHashes"]["priorPool"])
check("prior meta pinned", sha(pm) == sm["sourceHashes"]["priorPoolMeta"])

g = Path("data/eval/prospective-2027/grading")
cur = json.loads((g / "final-labels/current.json").read_text())
lat = json.loads((g / "grades/latest.json").read_text())
pkg, gd = Path(cur["packageDir"]), Path(lat["gradeDir"])
check("current label package", pkg.is_dir() and cur["labelRevisionKey"] == "lbl-a4e7a47e1a67752c")
check("current manifest sha", pkg.is_dir() and sha(pkg / "final-manifest.json") == cur["finalManifestSha256"])
check("latest grade dir", gd.is_dir() and lat["gradeKey"] == "grade-ae2c936830217551")
check("latest grade manifest sha", gd.is_dir() and sha(gd / "grade-manifest.json") == lat["gradeManifestSha256"])

fr = json.loads(Path("data/fetch-report.json").read_text())
report = {Path(v["path"]).name: v["sha256"] for v in fr["archive"]["files"].values()}
arch = list(Path("data/archive").iterdir())
check("archive hashes", len(arch) == 14 and all(sha(p) == report.get(p.name) for p in arch))
check("schedule sha", sha("data/schedule.json") == fr["schedule"]["sha256"])
s = fr["sleeper"]
check("sleeper hashes",
      sha("data/sleeper/1411448359499075584/league-2026.json") == s["settingsSha256"]
      and sha("data/sleeper/1411448359499075584/rosters.json") == s["rostersSha256"])

print("PROBLEMS", problems)
raise SystemExit(1 if problems else 0)
PY
```
