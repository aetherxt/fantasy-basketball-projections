# A06b — Checksum and storage reproducibility

- **Generated (UTC):** `2026-12-21T04:25:00Z`
- **Assignment:** corrective goal **A06b** in [`plan/corrective-audit/portable-replay-and-checksums.md`](../../../../plan/corrective-audit/portable-replay-and-checksums.md)
- **Track (only writable area):** `/home/aether/Documents/fantasy/fantasy-projections/fantasy_projections/subagent_work/fantasy-projections-track-goal-corrective-a06b-20261221-022627`
- **Baseline (read-only):** `/home/aether/Documents/fantasy/fantasy-projections/fantasy_projections/subagent_work/fantasy-projections-baseline-goal-corrective-20261221-022627`
- **Pinned Python:** `/home/aether/Documents/fantasy/fantasy-projections/fantasy_projections/.venv/bin/python`
- **Status:** implementation, verification, docs and patch complete in the isolated track. No merge, activation, default change, refresh or destructive cleanup was performed.

## 1. Scope and constraints

Implemented in the isolated track:

- standalone raw-file vs canonical-JSON SHA-256 utility, API and CLI in `fantasy_projections/checksums.py`;
- regression tests in `fantasy_projections/test_checksums.py` (18th test module);
- checksum semantics, sidecar, dependency/disk-budget and retention guidance in `README.md` and `usage.md`;
- verification of the frozen Part I task 5 predeclaration sidecar with the real canonical loader;
- a restored-fixture/temp-DB integration probe using the existing sidecar;
- explicit coordination conventions for A06a and A13c, and this report plus the unified patch.

Constraints preserved: baseline, main implementation, shared tracks, plan and frozen historical reports were treated read-only; `plan/` was not edited; the main DB was not migrated, refreshed or written; no synthetic data was written to main; extension/retention/default/activation behavior was not changed; no old tracks, backups or unique evidence were deleted. Temporary probes were confined to `/tmp/opencode/a06b-*` and removed.

## 2. Baseline and preserved-file identity

Baseline copy rechecked at `2026-12-21T04:09Z`: `sha256sum -c MANIFEST.sha256` in the baseline directory returned **124 OK / 0 other lines (rc 0)**.

| File / identity | Value |
| --- | --- |
| Baseline `BASELINE.json` raw SHA-256 | `e07b5ce853b1218a3401e028777a3eeeb2229dedcb03ffd9f2ab563bef60ae1a` |
| Baseline `MANIFEST.sha256` raw SHA-256 | `05a1100e64d639bfb805c05d0f00ef6da3c65a05b1153af01002c823c3d9092f` |
| Baseline DB raw SHA-256 / size | `28b9d07a1a2c5fe6a1c858c5ba2374b116fd650cbea5a48286b108bc3926a1c7` / `77,225,984` bytes |
| Main DB raw SHA-256 / size (unchanged) | `9db32d971b175486f56f3b6ee711ff2df8b60e0a9b5e7d18ce0d271f95474a03` / `77,225,984` bytes |
| Main backup (created before this run) | `data/backups/player-projections-main-backup-20261221-022627.sqlite3`, raw SHA-256 `28b9d07a1a2c5fe6a1c858c5ba2374b116fd650cbea5a48286b108bc3926a1c7` |
| Frozen Part I task 5 manifest raw SHA-256 | `5c03656bf45f66cac26886731f5f61e332376fbf0a0223c1bb74169b60d628ab` |
| Frozen Part I task 5 canonical-JSON SHA-256 | `0e5abc8660a362f48015f9dab61001ce462901769c11fb4a29c5946ad5f424c3` |
| Frozen task 5 `.sha256` sidecar raw SHA-256 | `2e024aaf4e6bce0092a433e7bdacd447ae5a7f5055c141028cf478eab0492d94` |
| `plan/next-model-improvements.md` raw SHA-256 (unchanged) | `86fe91861cd497ee8506f9a6596d7b1ae4d01ccf3920c11ff7f44eab3f678688` |
| Baseline `README.md` raw SHA-256 | `2bb889af36c35ce8e94f5426332957406e30622188d83f39628e1b966fd9b95c` |
| Baseline `usage.md` raw SHA-256 | `c847618a495b6c046c17bb4aa74a208438b0dc16c3d360510cc57c90894cf341` |
| Baseline `fantasy_projections/replay_origin.py` raw SHA-256 | `2c6ba2c453e1682eda23000410775035840be4ccd57af0c8c9eff3d1e87798cc` |
| Baseline `fantasy_projections/__main__.py` raw SHA-256 | `0980c565c64a1510403104f9e42efe1dbd76b1baf819af226b3aacf466552b71` |
| Baseline `fantasy_projections/ml_replay.py` raw SHA-256 | `fb7d4c3c85d98e634f91445fe5d3d999988eaa35104ddb7f7062e0bd2483d440` |
| Baseline `requirements.txt` | `numpy>=1.26`, `pyarrow>=14` (24 bytes, unchanged) |

The main DB, frozen task 5 manifest/sidecar and baseline DB hashes were unchanged after the integration probe and test runs. The frozen historical merge report was not edited.

## 3. Utility, API and CLI

New files:

| File | Lines | Raw SHA-256 |
| --- | ---: | --- |
| `fantasy_projections/checksums.py` | 437 | `382d089103f20a1279139a8759fc25006626dca1c2d180e8d2ee72fda4b74d1e` |
| `fantasy_projections/test_checksums.py` | 340 | `4c8056c02eb2ff93821ef0dd3b0ce05a328332b69b906c58ae08a4b43addfb76` |

`fantasy_projections/checksums.py` uses only the standard library and the existing `replay_origin` module; importing it does not load optional `fantasy_projections.ml*` modules (covered by a subprocess test). It never writes to the files it inspects.

### Checksum semantics

| Semantics | Definition | Actual users in main |
| --- | --- | --- |
| `raw-file-sha256` | SHA-256 over the exact stored bytes, streamed in 1 MiB chunks | `sha256sum`/`SHA256SUMS` lists, payload/export files (`.json`, `.npz`, `.pkl`, `.jsonl.gz`), per-file `files` entries in artifact manifests, and the Part II task 1/8 `.sha256` sidecars (including the task 8 `.patch.sha256` non-JSON file) |
| `canonical-json-sha256` | SHA-256 of UTF-8 bytes of `json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))` | the frozen Part I task 5 predeclaration `.sha256` sidecar checked by `replay_origin.load_predeclaration`, and embedded `manifestSha256` in self-hashing artifact manifests |

- The canonicalization rule is reused directly from `replay_origin.canonical_json`/`replay_origin.canonical_sha256` and asserted equal in tests.
- For a self-hashing artifact manifest, `manifestSha256` is canonical-JSON SHA-256 of the manifest **excluding top-level `manifestSha256`**, matching `ml_replay.load_artifact`; each digest under `files` is raw-file SHA-256.
- A `.sha256` suffix alone does **not** identify the semantics: Part I task 5 is canonical while Part II task 1/8 sidecars in main are raw. The CLI/API requires an explicit mode rather than guessing.
- JSON parsing is strict: non-standard `NaN`/`Infinity` constants are rejected; invalid JSON has no canonical digest and verification in canonical mode fails (CLI exit 2).
- Sidecars supported by `parse_sidecar_text`/`parse_sidecar_file`: a single plain hex digest (optional newline), a `sha256sum` line (`<digest>  <filename>`, optional `*` binary marker), or a JSON object with a string `sha256` field (optional `filename`/`path`). Malformed/empty/multi-line non-JSON sidecars are rejected. A sidecar filename mismatch is reported (`sidecarFilenameMatches`) without silently changing the explicit target.

### API (`fantasy_projections.checksums`)

- `strict_json_loads(text)` — strict JSON parser rejecting `NaN`/`Infinity`.
- `raw_file_sha256(path)` — streaming raw-file digest.
- `canonical_json_bytes(value)`, `canonical_json_sha256(value)` — canonical bytes/digest via `replay_origin`.
- `load_json_file(path, *, exclude_top_level_keys=())` — strict JSON load with optional top-level exclusion.
- `canonical_file_sha256(path, *, exclude_top_level_keys=())` — canonical digest of a JSON file.
- `inspect_file(path, *, exclude_top_level_keys=())` — reports raw and canonical digests, byte size, `semanticsDiffer`, and `canonicalError` for non-JSON/invalid JSON files.
- `parse_sidecar_text(text, *, source=None)`, `parse_sidecar_file(path)` — sidecar parser with format metadata.
- `verify_file_checksum(path, *, mode, expected=None, sidecar=None, exclude_top_level_keys=())` — exactly one of `expected`/`sidecar`; `mode` must be `raw` or `canonical`; returns `ok`, `expected`, `computed`, `reason` (`MATCH`, `MISMATCH`, `MISMATCH_WRONG_SEMANTICS`), `wrongSemanticsMatch`, and the other-semantics digest when computable. A canonical sidecar compared with raw bytes fails and is flagged as wrong semantics.
- `require_valid_checksum(...)` — returns the result on match, otherwise raises `ChecksumMismatchError` (a `ValueError`).
- Constants: `RAW_FILE_SEMANTICS = "raw-file-sha256"`, `CANONICAL_JSON_SEMANTICS = "canonical-json-sha256"`, `CANONICALIZATION_RULE`.

### CLI (`python3 -m fantasy_projections.checksums`)

```sh
PY=/home/aether/Documents/fantasy/fantasy-projections/fantasy_projections/.venv/bin/python
$PY -m fantasy_projections.checksums raw FILE
$PY -m fantasy_projections.checksums canonical FILE [--exclude-top-level-key manifestSha256]
$PY -m fantasy_projections.checksums inspect FILE [--exclude-top-level-key KEY]
$PY -m fantasy_projections.checksums verify FILE --mode raw|canonical \
  (--expected HEX | --sidecar FILE.sha256) [--exclude-top-level-key KEY]
```

JSON is written to stdout (errors to stderr). Exit codes: **0** match/success, **1** checksum mismatch (including wrong semantics), **2** invalid input such as missing file, malformed digest/sidecar or invalid JSON under canonical mode. The CLI is read-only; no shared `__main__.py` edit was needed.

## 4. Part I task 5 sidecar verification and sidecar audit

Canonical loader verification on the restored fixture copy (and on main directly):

```sh
$PY - <<'PY'
import sys
sys.path.insert(0, ".")
from fantasy_projections import replay_origin
m = replay_origin.load_predeclaration(
    "implementation/part-1-task-5-replay-audit-predeclaration-20261220-043607.json")
print(m["criteriaVersion"], m["seed"])
PY
# part1-task5-origin-replay-rolling-audit-1 20261220
```

Tool verification results for the frozen task 5 files:

| Check | Result |
| --- | --- |
| `inspect` bytes | `7,489`; raw `5c03656b…d628ab`; canonical `0e5abc86…f424c3`; `semanticsDiffer: true` |
| `verify --mode canonical --sidecar …json.sha256` | **exit 0**, `MATCH`, expected = computed = `0e5abc8660a362f48015f9dab61001ce462901769c11fb4a29c5946ad5f424c3` |
| `verify --mode raw --sidecar …json.sha256` | **exit 1**, `MISMATCH_WRONG_SEMANTICS`, computed `5c03656b…d628ab`, other-semantics digest matches expected |
| `verify --mode canonical --expected 000…000` | **exit 1**, `MISMATCH` |
| `verify --mode raw --expected 000…000` | **exit 1**, `MISMATCH` |
| Deliberately tampered copy (`seed + 1`, original sidecar) | canonical `verify` returns `ok: false`, `reason: MISMATCH`; `replay_origin.load_predeclaration` raises `ValueError: predeclaration sha256 sidecar mismatch` |
| `replay_origin.load_predeclaration` on frozen/restored copy | passes; `criteriaVersion = part1-task5-origin-replay-rolling-audit-1`, `seed = 20261220` |

All seven `.sha256` sidecars under main `implementation/` were audited with the new utility:

| Sidecar | Format | Matching semantics |
| --- | --- | --- |
| `part-1-task-5-replay-audit-predeclaration-20261220-043607.json.sha256` | plain hex | **canonical** (`0e5abc86…`) |
| `part-2-task-1-shared-contract-manifest-20261220-090328.json.sha256` | plain hex | raw (`e2741018…`) |
| `part-2-task-1-shared-feature-replay-predeclaration-20261220-090328.json.sha256` | plain hex | raw (`36b2f486…`) |
| `part-2-task-8-fixture-audit-20261220-123516.json.sha256` | `sha256sum` line | raw (`fb9ec4f8…`) |
| `part-2-task-8-main-cli-handoff-20261220-123516.patch.sha256` | `sha256sum` line | raw (`49f4a177…`), target is a non-JSON patch |
| `part-2-task-8-predeclaration-20261220-123516.json.sha256` | `sha256sum` line | raw (`97f5b31a…`) |
| `part-2-task-8-synthetic-evidence-20261220-123516.json.sha256` | `sha256sum` line | raw (`28c11107…`) |

**Roadmap/report false-alarm correction (report-only):** `implementation/merge-20261220-191919.md` §4.1 ("Sidecar verification…") and §6 finding #5 compared the **raw** task 5 manifest digest (`5c03656b…`) against a **canonical-JSON** sidecar (`0e5abc86…`) and concluded the sidecar did not match its target. That is a false alarm: the sidecar matches the canonical digest and the production loader passes. The frozen historical merge report and frozen sidecar/manifest were preserved byte-for-byte; the correction is recorded here and in README/usage only. `plan/next-model-improvements.md` already contains the "Checksum verification clarification" and was not edited (SHA-256 unchanged, `86fe9186…`).

## 5. Tests and exact commands/results

Environment prefix used for every Python test command:

```sh
PY=/home/aether/Documents/fantasy/fantasy-projections/fantasy_projections/.venv/bin/python
export PYTHONDONTWRITEBYTECODE=1
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2 NUMEXPR_NUM_THREADS=2
cd /home/aether/Documents/fantasy/fantasy-projections/fantasy_projections/subagent_work/fantasy-projections-track-goal-corrective-a06b-20261221-022627
```

| Command | Result |
| --- | --- |
| `$PY -m unittest fantasy_projections.test_checksums` | **9 tests, OK** (`1.704s`) |
| `$PY -m unittest fantasy_projections.test_checksums fantasy_projections.test_replay_origin fantasy_projections.test_ml_replay` | **49 tests, OK** (`3.576s`) |
| `$PY -m py_compile fantasy_projections/checksums.py fantasy_projections/test_checksums.py` | **rc 0**, both compiled (`py_compile_ok=2`) |
| Track-only full suite, 18 modules (list below) | `Ran 476 tests in 42.719s`, **FAILED (failures=1, errors=1)** — both are baseline-isolation environment gaps, see below |
| Merged verification copy: track source/tests + main `implementation/` copied to `/tmp/opencode/a06b-final-fullsuite-*`, same 18 modules | **`Ran 482 tests in 51.878s`, OK** (`rc 0`; 473 existing + 9 new tests) |
| Read-only baseline check of the same two affected tests | reproduces the same failure/error (`rc 1`); not introduced by A06b |

The two track-only full-suite discrepancies are pre-existing consequences of the isolated baseline copy having an empty `implementation/` directory (no main historical reports/artifacts copied):

1. `test_form_replay.ReplayRunnerTest.test_run_replay_short_circuits_unavailable_holdout_without_fitting` expects `implementation/part-1-task-1-predeclaration-20261219-180746.md` under the project root (`sha256Matches` false when absent).
2. `test_ml_components_real.RealComponentsIntegrationTests.setUpClass` requires the copied Part II fitted-head artifacts under `implementation/artifacts/part2/task4-minutes/head_artifact`, `task5-shooting/training_split`, and `task6-counts/model`; baseline `implementation/` is empty.

Copying main `implementation/` into a temporary merged copy (without copying `data/` or a venv) makes all 482 tests pass. Test coverage includes raw-vs-canonical distinction, whitespace/key-order invariance of canonical hash, streaming raw hash, strict JSON NaN rejection, all three sidecar formats and malformed inputs, manifest self-hash with top-level key exclusion, deliberate invalid raw and canonical hashes failing both API and CLI, CLI exit codes 0/1/2, `load_predeclaration` canonical pass and tamper rejection, import without optional ML modules, and the frozen task 5 sidecar when present.

The 18-module full-suite list:

```text
fantasy_projections.test_advanced_stats fantasy_projections.test_checksums
fantasy_projections.test_form fantasy_projections.test_form_replay
fantasy_projections.test_lead_calibration fantasy_projections.test_ml_components
fantasy_projections.test_ml_components_real fantasy_projections.test_ml_counts
fantasy_projections.test_ml_direct fantasy_projections.test_ml_ensemble
fantasy_projections.test_ml_features fantasy_projections.test_ml_forest
fantasy_projections.test_ml_minutes fantasy_projections.test_ml_replay
fantasy_projections.test_ml_shooting fantasy_projections.test_projections
fantasy_projections.test_replay_origin fantasy_projections.test_thresholds
```

## 6. Integration probe (restored fixture + temp DB + existing sidecar)

Probe root: `/tmp/opencode/a06b-final-probe-20261221T040305Z` (removed after collecting results). Run from the track with the pinned Python and thread limits.

Setup and exact results:

```sh
cp "$BASELINE/data/player-projections.sqlite3" "$TMP/db/probe.sqlite3"
chmod u+w "$TMP/db/probe.sqlite3"
cp implementation/part-1-task-5-replay-audit-predeclaration-20261220-043607.json \
   implementation/part-1-task-5-replay-audit-predeclaration-20261220-043607.json.sha256 \
   fantasy_projections/fixtures/task5/schedule_contract.json "$TMP/restored_fixture/"
cp -a fantasy_projections/fixtures/part2_task1/. "$TMP/fixture_p2_t1/"
```

- Restored hashes matched main frozen files: manifest raw `5c03656b…d628ab`, sidecar raw `2e024aaf…492d94`, temp DB pre-probe raw `28b9d07a…26a1c7`.
- `(cd "$TMP/fixture_p2_t1" && sha256sum -c SHA256SUMS)` → **13 entries OK**.
- `checksums inspect` on restored manifest → bytes `7,489`, raw `5c03656b…d628ab`, canonical `0e5abc86…f424c3`, `semanticsDiffer: true`.
- `checksums verify … --mode canonical --sidecar …json.sha256` → **rc 0**, `MATCH`.
- `checksums verify … --mode raw --sidecar …json.sha256` → **rc 1**, `MISMATCH_WRONG_SEMANTICS`.
- `checksums verify … --mode canonical --expected 000…000` → **rc 1**, `MISMATCH`; raw mode with `000…000` → **rc 1**, `MISMATCH`.
- `replay_origin.load_predeclaration(restored_manifest)` → `criteriaVersion: part1-task5-origin-replay-rolling-audit-1`, `seed: 20261220`, `dataSnapshotSha256: c4e07da2315916bfa9169c382cbb3a67411bc08c8cdb41103fc13c65f0c4571e`, canonical sidecar equality `true`.
- Tampered copy (`seed + 1` with original sidecar) → `checksums verify --mode canonical` `ok: false`, `reason: MISMATCH`; `replay_origin.load_predeclaration` rejected with `predeclaration sha256 sidecar mismatch`.

Temp-DB restore/use (`--db` pointed only at the temp copy):

```sh
$PY -m fantasy_projections.schedule --db "$TMP/db/probe.sqlite3" migrate
# {"schemaVersion": 1, "tables": ["matchup_week_boundaries", "schedule_revisions"]}

$PY -m fantasy_projections.schedule --db "$TMP/db/probe.sqlite3" import-fixture \
  --file "$TMP/restored_fixture/schedule_contract.json" --league 1411448359499075584
# scheduleVersion=task5-contract-2026-synthetic-r1, knownFrom=2026-12-06T12:00:00+00:00,
# source=synthetic_local_fixture, games=3, boundaries=2,
# boundaryRevisionId=bnd-2026-ce6ac0471522187e

$PY -m fantasy_projections.schedule --db "$TMP/db/probe.sqlite3" show \
  --league 1411448359499075584 --season 2026 --game-id 0022600805
# resolved game 0022600805 week=8; 2 boundary rows; provisional=true,
# boundariesVerified=false, coverageGaps includes UNVERIFIED_MATCHUP_BOUNDARIES
# (synthetic/local fixture; never treated as verified real data)

$PY -m fantasy_projections --db "$TMP/db/probe.sqlite3" projections \
  --league 1411448359499075584 --roster 7
# rc 0; 1,492,805-byte JSON; 17 players; modelVersion=quarter-role-closing-5;
# scoringVersion=37f110a6426b573b; currentWeek=9; dataThrough=2026-12-15
```

SQLite read-only check on the temp DB: `PRAGMA integrity_check = ok`, `schedule_revisions = 2`, `matchup_week_boundaries = 2`. Temp DB raw SHA-256 changed from `28b9d07a…26a1c7` to `da38dabe48e6df41f5a5d796da4cf95d62e8b628e940bfe70110e1741d6efe83`, proving writes went only to the temp copy. Main DB remained `9db32d97…5474a03` and baseline DB remained `28b9d07a…26a1c7`; all probe files were deleted.

## 7. Disk, dependency and retention budget

Single timestamped snapshot (UTC `2026-12-21T04:10:55Z` for filesystem values; directory sizes measured within the same minute; concurrent tracks/backups can change bytes):

| Measurement | Exact bytes | Notes |
| --- | ---: | --- |
| Root FS `/dev/nvme0n1p6` total | `124,962,979,840` | 97% used |
| Root FS used | `114,234,658,816` | |
| Root FS available | `4,333,073,088` | ~4.04 GiB free |
| `/tmp` tmpfs total / used / available | `16,351,404,032` / `671,899,648` / `15,679,504,384` | 5% used; separate from root |
| `fantasy_projections/subagent_work` | `3,678,072,328` | all tracks/shared/baseline copies |
| `data/` | `384,852,331` | includes DB + backups |
| `data/backups/` | `307,593,579` | do not delete |
| `data/player-projections.sqlite3` | `77,225,984` | unchanged main DB |
| `implementation/` | `44,872,733` | compact reports/artifacts/scripts |
| `implementation/artifacts/part2/` | `42,934,997` | compact retained artifacts |
| `fantasy_projections/.venv` | `451,502,889` | single shared pinned env |
| `...p2-shared-20261220-073300` | `78,736,417` | shared dataset/contracts |
| `...p2-shared.../dataset/full_prepared` | `77,500,211` | immutable shared dataset |
| `...ml-env-20261219-173500` | `275,773,726` | old environment copy; not deleted |
| Baseline copy | `84,133,896` | read-only source snapshot |
| A06b track | `6,938,094` | measured before report/patch |
| Other tracks/shared remainder | `~3,232,490,195` | includes old isolated evidence (~3.1 GB per audit); cleanup pending authorization |

During this run other agents concurrently created backups/tracks (for example `data/` grew from `384,786,795` to `384,852,331` bytes and root free moved from `4,923,203,584` to `4,333,073,088` bytes over about an hour). Each report must record its own timestamped check; do not treat a stale free-byte number as current.

Dependency budget: no new packages; `requirements.txt` remains `numpy>=1.26` / `pyarrow>=14`; shared pinned `.venv` is Python `3.14.10`, numpy `2.5.5`, pyarrow `26.0.1`; checksum utility/tests use stdlib + `replay_origin` + unittest. Keep exactly one shared `.venv` and one immutable shared dataset; do not copy venvs, full datasets or nested track trees into new tracks.

Retention/compaction conventions:

- **Retain:** versioned predeclarations, contracts, manifests, compact summaries, canonical case/outcome IDs, scoring/model/origin metadata, and checksum sidecars (including frozen historical files byte-for-byte). Compact Part II artifacts under `implementation/artifacts/part2/` are ~43 MB.
- **Temporary:** raw per-case draw/line arrays are temporary. For A07–A10, write deterministic compressed chunks under `/tmp/opencode/...` (guidance: one chunk per bounded week/arm, ≤50 MiB compressed per chunk, ≤500 MiB combined scratch per run), record hashes, and remove only confirmed temporary chunks after verification.
- **Never delete:** unique training evidence, user snapshots, backups, frozen historical reports/sidecars, or pending Lock-In evidence. Old isolated tracks/evidence cleanup is pending explicit coordinator authorization and was **not** performed.
- **Safe budget/preflight:** check `df -B1 .`, `df -B1 /tmp/opencode` and `du -sb <target>` before expensive fits/replays/exports; record timestamp and bytes in the run report. Keep at least **1 GiB** free on the root filesystem at all times (currently ~4.0 GiB) and require `free >= anticipated_peak + 512 MiB` before starting; stop and report if below. Serialize heavy replay/fit/export jobs (one per agent at a time) and prefer compact summaries over retained draws.
- Retention/pruning remains **off by default**; refresh remains **on request**; no activation/default changes.

## 8. Documentation changed

| File | Lines | Raw SHA-256 | Changes |
| --- | ---: | --- | --- |
| `README.md` | 241 | `e519f61b18a19e78c5fe28ccc9bfd4c9ac7ddf9f0e86d13a2f38cfab660fcb90` | Added `### Checksum semantics, sidecars and storage budget` under Storage and validation: explicit raw vs canonical definitions, `.sha256` semantics ambiguity (Part I task 5 canonical vs Part II task 1/8 raw), manifest self-hash rule, sidecar formats, CLI/API usage and exit codes, frozen task 5 verification hashes and false-alarm clarification, timestamped disk/dependency budget, retention and A06a/A13c handoff conventions. |
| `usage.md` | 126 | `9b6c8db84c7ce828000669f56d740e880e5b1635883bed621979505800489bee` | Added `## Checksum semantics and storage handoff`: raw/canonical definitions and actual users, explicit `--mode` requirement, sidecar format/semantics caveat, frozen task 5 verification result and false-alarm clarification, commands, dependency/disk snapshot and retention/pruning safety rules. |

No other main/plan/historical docs were changed.

## 9. Coordination handoff for A06a and A13c

**A06a (portable runner path/input manifests):**

- Version input/run manifests and resolve paths relative to the manifest or explicit project root; never depend on an old track location.
- Label every digest field with `checksumSemantics`: `raw-file-sha256` for file bytes/`SHA256SUMS`/manifest `files` entries; `canonical-json-sha256` only for fields verified by a canonical loader (`replay_origin.load_predeclaration`, `manifestSha256` excluding top-level field).
- Validate input paths, versions, cutoffs and checksums with `fantasy_projections.checksums` (or the same explicit rules) **before writing outputs**; fail explicitly on missing input, wrong/stale hash or conflicting arguments. Do not infer sidecar semantics from `.sha256`.
- Keep the Part I task 5 canonical sidecar distinction and frozen files intact. No auto refresh, default model change or activation.

**A13c (compact manifests/exports and retention/compaction):**

- Retain the compact manifest/summary/predeclaration/sidecar/canonical-ID set; compact exports may omit raw draws when rebuildable, but preserve unique evidence, snapshots, backups and frozen historical files byte-for-byte until independent verification.
- Keep raw draw/line outputs temporary/bounded compressed chunks under `/tmp/opencode/...` (≤50 MiB per chunk, ≤500 MiB per run target); verify checksums before removing only confirmed redundant temporary chunks as authorized. Never delete old tracks/evidence/backups in this assignment.
- Record disk peak, retained artifacts, rebuild commands and pending cleanup; preflight `df -B1`/`du -sb` with ≥1 GiB root reserve and `free >= peak + 512 MiB`; do not enable pruning/retention by default or change refresh/defaults.

Sharing: README/usage now contain the canonical wording; A06a/A13c patches should preserve these conventions or explicitly reconcile any changed field names.

## 10. Limitations and blockers

- The isolated baseline copy has an empty `implementation/` directory, so two existing full-suite tests that depend on main historical `implementation/` files/artifacts fail in the track (`test_form_replay` predeclaration and `test_ml_components_real` fitted heads). The same failure/error reproduces on read-only baseline; a merged temp copy with main `implementation/` passes all **482/482** tests. This is an isolation/environment gap, not a regression from A06b.
- A06a runner path/manifest rewrites and A13c compaction/pruning automation are outside A06b ownership; only the checksum utility/tests and storage/coordination conventions are delivered here.
- No real-data matched replay/refit was run in A06b (A06a/A07–A10 scope). The integration probe uses the synthetic/local task 5 schedule fixture and a temporary DB copy; it does not treat synthetic boundaries as verified data or satisfy any predictive/activation gate.
- Sidecar semantics must be declared by the producer/loader; the utility intentionally requires an explicit `--mode` and reports `MISMATCH_WRONG_SEMANTICS` instead of guessing.
- Old tracks/evidence (~3.1+ GB within `subagent_work`) and root free space (~4.0 GiB, 97% used at snapshot) remain as found; cleanup requires coordinator authorization, and future heavy runs must preflight/serialize. Concurrent agents can change free bytes/backups quickly.

## 11. Apply and integration instructions

Patch: `implementation/goal-corrective-a06b-patch-20261221T042500Z.diff` (unified diff against baseline; includes `README.md`, `usage.md`, `fantasy_projections/checksums.py`, `fantasy_projections/test_checksums.py`, and this report). It excludes `data/`, all `__pycache__/`, `implementation/artifacts/`, baseline/track metadata files (`BASELINE.json`, `BASELINE_PATH.txt`, `MANIFEST.sha256`), and the patch file itself. Verify with a dry run first:

```sh
cd /home/aether/Documents/fantasy/fantasy-projections
patch -p1 --dry-run < fantasy_projections/subagent_work/fantasy-projections-track-goal-corrective-a06b-20261221-022627/implementation/goal-corrective-a06b-patch-20261221T042500Z.diff
# then, when authorized:
patch -p1 < fantasy_projections/subagent_work/fantasy-projections-track-goal-corrective-a06b-20261221-022627/implementation/goal-corrective-a06b-patch-20261221T042500Z.diff
# (or `git apply` if applying in a git checkout)
```

The patch does not touch the main DB, frozen files/sidecars, historical reports, `plan/`, existing main `implementation/` files or `.venv`. After applying to main, run:

```sh
PY=/home/aether/Documents/fantasy/fantasy-projections/fantasy_projections/.venv/bin/python
cd /home/aether/Documents/fantasy/fantasy-projections
export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2 NUMEXPR_NUM_THREADS=2
$PY -m py_compile fantasy_projections/checksums.py fantasy_projections/test_checksums.py
$PY -m unittest fantasy_projections.test_checksums fantasy_projections.test_replay_origin fantasy_projections.test_ml_replay
$PY -m fantasy_projections.checksums verify \
  implementation/part-1-task-5-replay-audit-predeclaration-20261220-043607.json \
  --mode canonical --sidecar \
  implementation/part-1-task-5-replay-audit-predeclaration-20261220-043607.json.sha256
# expected: rc 0, MATCH (0e5abc86…f424c3)
$PY -m fantasy_projections.checksums verify \
  implementation/part-1-task-5-replay-audit-predeclaration-20261220-043607.json \
  --mode raw --sidecar \
  implementation/part-1-task-5-replay-audit-predeclaration-20261220-043607.json.sha256
# expected: rc 1, MISMATCH_WRONG_SEMANTICS (5c03656b…d628ab)
```

Run the 18-module suite listed in §5 (or merged full suite with main `implementation/`). Verify `sha256sum data/player-projections.sqlite3` remains `9db32d97…5474a03`, frozen task 5 manifest/sidecar raw hashes remain `5c03656b…d628ab` / `2e024aaf…492d94`, and `plan/` remains unchanged. Temporary probe scratch was removed; no old tracks/evidence were deleted.
