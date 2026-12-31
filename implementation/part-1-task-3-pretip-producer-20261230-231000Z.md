# Part I.3 — Pre-tip producer, serving adapters, capture command and synthetic fixture

Owner: i3-capture. Baseline commit at start: `30e2a02`. Report UTC:
2026-12-30T23:10Z (first-pair addendum appended after the 23:00Z capture; see
§7 and `implementation/prospective-2027/part-1-task-3/first-pair/`). Evidence
directory: `implementation/prospective-2027/part-1-task-3/` (`handoff.md`,
`runbook-addendum.md`, `preflight/`, `dry-run/`, `first-pair/`, test log).
Task board: task-4.

## 1. Outcome

* **Producer + serving adapters**: `model/pretip_serving.py` builds both study
  arms from the same origin-known inputs at an H24 (or H3/H48) origin slot:
  `released_baseline` = deployed `quarter-role-closing-6` through the ordinary
  released settings/calibration path (`ReleasedProductionComparatorProvider` +
  `production_forecast` over strict origin evidence, origin-snapshot scoring,
  released calibration selection); `recent_workload` = retained Task 2
  reference pinned to the `diagnostic` prior pool (`priorFitOrigin`
  2026-12-09T12:00:00Z), retained `recent` tuning parameters,
  `oe.build_recent_profile` and `oe.simulate_profile`, no prospective refit.
  Both arms share the canonical case, the Task 2 case-seed rule
  (`ml_features.case_seed` over the canonical case fields), scoring revision
  `37f110a6426b573b`, paired `drawIds 0..319`, the origin-known evidence
  snapshot and the official Doubtful/Out rule (both arms emit
  `official_status_zero` with all-zero draws when the origin-known durable
  injury replay reports Out/Doubtful).
* **Capture command**: `model/pretip_capture.py`
  (`python -m model.pretip_capture preflight|capture|resume|fixture`).
  Enumerates the eligible player-game universe from the origin-known schedule
  revision × origin roster snapshot/team spells independently of whether an
  arm can forecast; writes immutable contract records/abstentions via
  `model.prospective_contract` into the isolated store
  `data/eval/prospective-2027/capture/store`; records real wall-clock
  `actualIssueUtc` (with monotonic timing), origin-known `verifiedTipoffUtc`
  and `scheduleRevision`, fit/consumed cutoffs, evidence IDs and calibration
  provenance; exports `universe.jsonl` + `capture-manifest.json`; supports
  idempotent resume/replay, conflict rejection atomicity, interruption
  recovery via staging, and post-tip `lateIssuance` flagging; includes a
  read-only live preflight that proves no file changed.
* **Audit exercises + fixture**: 16 tests in `tests/test_pretip_capture.py`
  (symlink `model/test_pretip_capture.py`), all pass; synthetic
  contract-shaped fixture for Part I.4 under
  `model/fixtures/prospective-2027/capture/`.
* **First real pair**: see §7 — 23:00Z slot (game 0022600482) captured under
  the frozen Part I.4 protocol (or exact blocker + ready-to-run commands if
  the window could not be captured). 20:00Z and 21:00Z origins were held for
  the protocol freeze at Part I.4's direction and were not retro-published.

## 2. Files and hashes

| Artifact | sha256 |
| --- | --- |
| `model/pretip_serving.py` | `5cf3a85d2d4c67cd692c565cf0c226edc661087166bc22d96819e328ad476dab` |
| `model/pretip_capture.py` | `9e5323705100ca7853fd9cbdc9a6eb8cf65534ebf824c2674c63fc2f17c21998` |
| `tests/test_pretip_capture.py` | `cc9525d2c7488da7a85c535a2e709245ae55ae5176e4851433de72f4259363f9` |
| `model/fixtures/prospective-2027/capture/store/manifest.json` | `8f3ea9be09d0e6335a1b25d40f70b1fbff44f38cd62149e2f8b4130db8367fbe` |
| `model/fixtures/prospective-2027/capture/store/forecast-records.jsonl` | `d0d659b8565cc4ffa23eec037183a10f378bca1f0ca4d42278efeb8d0ae941e3` |
| `model/fixtures/prospective-2027/capture/universe.jsonl` | `dd2bee829ceed7c403528eeca337b4e3975a8e8ff93188ad870cf69dfba9b826` |
| `model/fixtures/prospective-2027/capture/capture-manifest.json` | `918a54961de5ec526b2ada67c93db3e488419b3d3cc222c8b8d491b2ae6d6b66` |
| private DB copy `data/eval/prospective-2027/working/pretip-20261230T1400Z.sqlite3` | `a5ec3230248fe7f015d77e5be6e26f330c5783b55133f78a65bda59895e01a28` |
| main DB `data/player-projections.sqlite3` (unchanged before/after) | `ce5e85d255fc4dfaae1534aa696c6cf68f0dcd38e9a3e9968400148cef70d769` |
| retained tuning `tuning.json` | `acd01da54e24a1fe190f0d596014a8b6a7d9efe84275d43c880aaffa9f82e924` |
| retained prior pool `diagnostic.pkl` | `2392b9ed164294d5ba61290f48a5c64b764828e41eed18b4d574697f1b8087c9` |
| shared `model/prospective_contract.py` (unedited) | `9e6c1046d33c12516c87c7a209125c91245df939abee0083b9b2fe5e4dbd2ab0` |

Changed/added files: `model/pretip_serving.py`, `model/pretip_capture.py`,
`tests/test_pretip_capture.py`, `model/test_pretip_capture.py` (symlink),
`model/fixtures/prospective-2027/capture/**`,
`implementation/prospective-2027/part-1-task-3/**`,
`implementation/part-1-task-3-pretip-producer-20261230-231000Z.md`,
`data/eval/prospective-2027/capture/**`,
`data/eval/prospective-2027/working/**`. No shared contract module, plan,
shared doc or other agent's file was edited; no git commit/push was made.

## 3. Serving design and calibration provenance

Both arms are computed from the same strict origin evidence at the origin slot
(`policy="strict"`, origin-snapshot scoring `37f110a6426b573b`). The candidate
consumes `evidence["histories"]` filtered with `oe._played_rows(..., target_day)`
(no target-date or post-origin rows); the baseline provider builds its own
ordinary-path evidence over the same read-only DB with the same strict policy
and the same origin-known durable injury replay.

**Baseline** (`released_baseline`): `ReleasedProductionComparatorProvider`
with the production-equivalent `SERVING_PROVIDER_CONFIG` (strict origin
evidence, origin-snapshot scoring, `artifact_then_uncalibrated`,
historical-reference enabled, prefix fits enabled, role/closing/context/team/
role-events/injuries included, calibration included) → `production_forecast`
with `issued_at = scheduledOriginUtc`, `research_export={"caseId": caseKey}`,
`seed = caseSeed`. The record logs the *actual* selection at the 14:16Z
snapshot:

* calibration: `applied=true`, `version=quarter-role-closing-5`,
  `artifactKey=validation:37f110a6426b573b:quarter-role-closing-5`,
  `fitCutoffUtc=2026-12-15T00:00:00Z`,
  `source=historical_released_artifact_reference`,
  `classification=historically_reconstructable_reference`,
  `historicalReference=true`, `diagnosticOnly=false`, approximation labels
  (`UNCALIBRATED_FALLBACK_MISSING_ARTIFACT`, `RETROSPECTIVE_PREFIX_FIT`,
  `HISTORICAL_RELEASED_ARTIFACT_REFERENCE`,
  `HISTORICAL_ARTIFACT_MODEL_VERSION_MISMATCH:quarter-role-closing-5`, …).
* configuration: `classification=historically_reconstructable_reference`
  (productionEquivalent/authoritative, non-diagnostic); role/matchup/closing
  applied; `injury=unknown_not_listed` (no origin-known Dec-31 report at this
  snapshot). **Component-level disclosure (added 2026-12-31 after independent
  review):** these are aggregate labels; per-record first-pair statuses are
  matchup applied 48/48, role applied 47/48 (1 `unavailable_no_valid_minutes`,
  the abstained debut 1627732) and closing applied 42/48 (6 `unavailable`: the
  abstained debut + 5 declared-fallback cases). The 47 `fallback` contract
  rows are the provider's `DISCIPLINE_PARTIALLY_VERIFIED` coverage label, not
  closing failures; component statuses are recorded per record and are
  eligible per the frozen protocol.
* components: calibration artifact cutoff `2026-12-15`; prefix-fitted
  role-HMM/role-priors/closing at the origin known-date bound
  (`2026-12-30` → `2026-12-30T00:00:00Z`); effective record
  `fitCutoffUtc=2026-12-30T00:00:00Z`.
* coverage mapping: provider `assumes_playing` + `coverage.status=fallback`
  (`DISCIPLINE_PARTIALLY_VERIFIED`) → contract `fallback` with
  `fallback:{source:"released_production_comparator",
  reason:"DISCIPLINE_PARTIALLY_VERIFIED", version:"quarter-role-closing-6"}`;
  `usable` → `issued`; `NO_PLAYED_HISTORY` → `abstained`
  `abstained_no_personal_history`.

**Candidate** (`recent_workload`): `oe.build_recent_profile(rows_all,
target_day, team, prior_pool, recent_params, arm_label="recent_workload")` +
`oe.simulate_profile` (quarters, `PRIMARY_WEIGHTS`, same case seed). No
prospective refit: `fitCutoffUtc=2026-12-09T12:00:00Z` (`priorFitOrigin` of
the retained `diagnostic` prior pool), `calibration.applied=false` with reason
`pinned Task 2 artifact, uncalibrated`, `refit=false`; provenance logs tuning
and prior-pool hashes and profile metadata (`rowsUsed`, `fallbackUsed`,
`mHat`, `sigma`, …). Zero-history debuts build from the retained prior pool's
league/rookie donor templates and therefore issue (`fallbackUsed=true`,
`rowsUsed=0`); `profile=None` would abstain as
`abstained_no_profile_templates`.

**Shared official rule**: entry from `evidence["injuries"][(gameId, playerId)]`;
non-empty raw status normalized to `out`/`doubtful` (ambiguity alone never
triggers) → both arms `official_status_zero`, reason
`official_doubtful_or_out`, 320 all-zero minutes/FPTS draws, rule/status
logged in `provenance.originKnown`. Because the 14:16Z snapshot has no durable
injury reports for 2026-12-31 games, H24 captures from it legitimately record
0 official zeros; the rule is covered by the fixture (player 900002) and the
tests (both arms, real evidence + injected origin-known status, proving the
shared rule overrides the baseline provider's raw `assumes_playing`).

## 4. Capture design

* Universe rule, schema, commands and failure/recovery matrix:
  `implementation/prospective-2027/part-1-task-3/runbook-addendum.md` and
  `handoff.md` §2–§5.
* Store: `data/eval/prospective-2027/capture/store` (`pc.append_forecast_records`
  atomic temp-file + `os.replace` with lock; `append-log.jsonl`); manifest
  written once at first publication, pinning protocol sha256 and the DB
  snapshot. Universe + capture-manifest written atomically; staging file
  written before the append so an interruption before publication leaves the
  store untouched and `resume` can publish the staged predictions.
* Publication window: symmetric ±30 min around the scheduled origin; capture
  refuses outside the window unless `--allow-outside-window`; actual issue
  after the origin-known tipoff sets `lateIssuance=true`. Real wall clock only
  on the live path (`--now` exists for scratch dry runs).
* Read-only guarantees: DB opened `mode=ro` + `PRAGMA query_only=ON`; live
  capture uses the private consistent copy; preflight hashes the DB, store,
  universe, capture-manifest and protocol before/after and reports
  `readOnlyProof`; tests assert the main DB sha is unchanged.

## 5. Tests

`PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 model/.venv/bin/python -m
unittest model.test_pretip_capture` → **Ran 16 tests in 203.435s — OK**
(`implementation/prospective-2027/part-1-task-3/test-run-full-20261230T2105Z.log`;
10 unit/mechanics tests + 6 integration tests over a private read-only DB copy
with a real 45-case producer analysis, an injected later-final DB copy and a
main-DB read-only preflight). Audit exercises map: eligible pair; debut
baseline abstention candidate-only; official Doubtful/Out zero both arms;
revised tipoff; post-tip issuance; duplicate replay idempotency; conflicting
duplicate rejection (direct append + tampered-store resume); interruption
before publication (store unchanged, staging recovery, replay); no main-DB
write; target final/later observation never in forecast inputs. Details in
`handoff.md` §6.

## 6. Dry runs and preflight evidence

* Private copy `pretip-20261230T1400Z.sqlite3` sha `a5ec3230…` from main DB sha
  `ce5e85d2…` (unchanged). Refresh assessed and rejected for the window
  (Sleeper/CDN/archive reachable via `sources.http_bytes`, but prior refresh
  rehearsal ~26 min and a live refresh failed); consumed cutoff honest
  `2026-12-30T14:16:42Z`.
* Scratch dry run 21:00Z slot (main DB read-only, fixed `--now` for testing):
  45 eligible cases game 0022600481 → baseline 44 fallback + 1 abstained
  (`1642926`), candidate 45 issued, 0 official zeros; 83.9 s.
* Scratch dry run 23:00Z slot (private copy): 48 eligible cases game
  0022600482 → baseline 47 fallback + 1 abstained (`1627732`,
  `abstained_no_personal_history`), candidate 48 issued, 0 official zeros;
  91.6 s.
* Preview read-only preflights: `ok=true`, `errors=[]`, readOnlyProof ok; 21:00Z
  45 cases/90 rows (`preflight-preview-20261230T204525Z.json`); 23:00Z 48
  cases/96 rows (`preflight-preview-23z-20261230T205506Z.json`); live-root
  preview (capture root untouched) `ok=true`, 48 cases/96 expected rows
  (`preflight-live-root-preview-20261230T211353Z.json`).
* Frozen-protocol dry run of the complete 23:00Z path (scratch root, private
  copy, frozen-preview placeholder protocol, fixed `--now` testing only): 48
  cases, 96 records (48 issued + 47 fallback + 1 abstained), `validate_store`
  ok, 74.6 s, protocol sha embedded in store/capture manifests
  (`dry-run/summary-frozen-preview-23z.json`).

## 7. First-pair addendum (live capture under the frozen protocol)

See the end of this report and `implementation/prospective-2027/part-1-task-3/first-pair/`
for the actual result, hashes and coverage; it is filled in immediately after
the 23:00Z capture attempt.

* 18:00Z origin (game 0022600477): window closed before the pipeline was ready;
  not captured.
* 20:00Z origin (games 0022600478/479/480, 134 cases): held per Part I.4
  (protocol/grader not yet verified); i4 recorded 20:00Z as not captured
  (protocol not yet frozen).
* 21:00Z origin (game 0022600481, 45 cases): held per Part I.4 (grader
  regression tests not complete; protocol freeze pins test/source hashes).
* 23:00Z origin (game 0022600482, 48 cases): **first eligible publication**
  under the frozen Part I.4 protocol. Freeze history: v1 frozen 21:56:52Z
  (sha `f045959a…`, superseded before any publication, preserved as
  `protocol.v1-superseded-20261230T215652Z.json`); **v2 frozen
  22:06:57Z**, verified from disk: `implementation/prospective-2027/protocol/
  protocol.json`, 27,556 bytes, sha256
  `41e92e5db1c17bbb05c3927880f9fcfb03ddf5005304593e969b6802645110cf`,
  `protocol.status="frozen"`, `protocol.frozenAtUtc="2026-12-30T22:06:57Z"`,
  `rulesSha256="11f4fd7f…"` (unchanged), no H24 records at freeze. Live
  read-only preflight with v2 at 22:16:40Z: `ok=true`, `errors=[]`,
  readOnlyProof ok, 48 eligible cases / 96 expected rows, capture root
  untouched (`preflight/preflight-live-v2-20261230T2217Z.json`; the 22:00Z v1
  preflight is superseded). Capture starts at 23:00:00Z with real wall clock
  and the private DB copy; final preflight at 22:57Z re-reads protocol.json
  (v2) from disk.

## 8. Open items / dependencies

* Part I.4 owns the frozen protocol (`implementation/prospective-2027/protocol/`)
  and the grader/final-label package; producer reads the frozen protocol file
  and refuses live publication without it.
* First pair at 23:00Z pending protocol freeze (ETA ~21:05–21:15Z) and the
  capture result (in the addendum).
* First-pair official-zero count is expected 0 from the 14:16Z snapshot (no
  origin-known Dec-31 durable injury reports); coverage categories are
  exercised by fixture + tests. A fresher refresh/snapshot later in the
  collection can supply official zeros; store/manifest then requires a new
  protocol/store version (snapshot-pinned).
* Baseline calibration is `historically_reconstructable_reference` (released
  historical reference `quarter-role-closing-5`); approximation labels
  reported; non-diagnostic. If a strict `quarter-role-closing-6` calibration
  artifact becomes available in a later snapshot, a new-store capture would
  record `verified_production_reference`.
* Baseline records are contract `fallback` when the provider reports
  `DISCIPLINE_PARTIALLY_VERIFIED` (47/48 in the 23:00Z dry run); eligible per
  i4 agreement, reported separately in coverage.
* Manifest fit cutoff vs later origins: for target date 2026-12-31 slots
  (all origins 2026-12-30T18:00Z..2026-12-31T02:00Z) the baseline record
  `fitCutoffUtc=2026-12-30T00:00:00Z` equals the manifest first-origin floor;
  for target dates after 2026-12-31 the per-origin knownDateBound can advance
  (`2026-12-31T00:00:00Z`/`2027-01-01T00:00:00Z`), so per-record
  `fitCutoffUtc` is authoritative and the manifest value is a first-origin
  floor (documented in `handoff.md` §9; flagged to i4-grader).
* Secondary slots H3/H48 are parameterized and listed in manifest
  `originPolicy.secondarySlots`; not captured for the first pair (H24 primary
  only) and kept outside H24 primary aggregates.

---

## First-pair addendum — recorded 2026-12-30T23:10Z

**Status: CAPTURED under frozen protocol v2; first eligible H24 publication =
2026-12-30T23:01:03Z.** 20:00Z (games 478/479/480) and 21:00Z (game 481)
origins were held for the Part I.4 protocol freeze and were not
retro-published.

### Frozen protocol used

`implementation/prospective-2027/protocol/protocol.json`, 27,556 bytes, sha256
`41e92e5db1c17bbb05c3927880f9fcfb03ddf5005304593e969b6802645110cf`,
`protocol.id="prospective-workload-2027"`, `version=1`, `part="I.4"`,
`status="frozen"`, `frozenAtUtc="2026-12-30T22:06:57Z"`,
`rulesSha256="11f4fd7f5f4f8c8374b45d609a762bd4bec89c078add5da8a4db2ad7772265c5"`.
(v1 sha `f045959a…` frozen 21:56:52Z was superseded by i4 at 22:06:57Z before
any publication; archived by i4 as
`protocol.v1-superseded-20261230T215652Z.json`; never embedded.) No H24
records existed at either freeze (`freeze.captureStoreAtFreeze.present=false`).
Embedded verbatim in `store/manifest.json` `protocol` and
`capture-manifest.json` `protocol` + `protocolSha256`.

### Slot and universe

* `originSlot="H24@2026-12-30T23:00:00Z"`, scheduled origin
  `2026-12-30T23:00:00Z`, origin-known tipoff `2026-12-31T23:00:00Z`.
* Only game with origin-known `tipoff − 24 h = 2026-12-30T23:00:00Z` in
  `sched-2026-310cc487147829e0`: **`0022600482` (SAC-BKN)**, target date
  `2026-12-31`.
* Eligible universe: **48 player-games** (origin-known roster snapshot ×
  schedule revision; includes one zero-history debut `1627732`), written to
  `data/eval/prospective-2027/capture/universe.jsonl` (sha256
  `0fb1cb67e8cbccab3c156422d37d7e6457803d95b0cf5bbbb65de342eeef28ab`, 48 rows).
* Schedule revision `sched-2026-310cc487147829e0`, known from
  `2026-12-30T14:16:42.566583Z`; snapshot `snap:3f6c8af6375f7cb2` issued
  `2026-12-30T14:16:22.963343Z`; injury replay digest `871a9af7…`.

### Publication

* Command: `PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1
  model/.venv/bin/python -m model.pretip_capture capture --origin
  2026-12-30T23:00:00Z --slot H24 --db
  data/eval/prospective-2027/working/pretip-20261230T1400Z.sqlite3 --json-out
  implementation/prospective-2027/part-1-task-3/first-pair/capture-report.json`
* Started `2026-12-30T23:00:01Z`; **actual wall-clock issue
  `actualIssueUtc="2026-12-30T23:01:03Z"`** (all 96 rows; +1.05 min after
  origin, inside `[23:00, 23:30]`, before origin-known tipoff
  `2026-12-31T23:00:00Z`); `publishedAtUtc="2026-12-30T23:01:04Z"`; elapsed
  monotonic 62.97 s (wall start/end + monotonic start/end logged in each
  record's `provenance.consumedEvidence.publication`).
* `verifiedTipoffUtc="2026-12-31T23:00:00Z"`,
  `scheduleRevision="sched-2026-310cc487147829e0"`,
  `consumedSourceCutoffUtc="2026-12-30T14:16:42Z"`, baseline
  `fitCutoffUtc="2026-12-30T00:00:00Z"`, candidate
  `fitCutoffUtc="2026-12-09T12:00:00Z"`; `lateIssuance` rows 0; all records
  `diagnostic=false`, `provenance.kind="serving"`.

### Records, coverage and provenance (96 rows / 48 cases, both arms present, 0 missing, 0 error)

| Arm | issued | fallback | official_status_zero | abstained | error | missing |
| --- | --- | --- | --- | --- | --- | --- |
| `released_baseline` | 0 | **47** | 0 | **1** (`1627732`, `abstained_no_personal_history`) | 0 | 0 |
| `recent_workload` | **48** | 0 | 0 | 0 | 0 | 0 |

* Baseline 47 fallback: `fallback={source:"released_production_comparator",
  reason:"DISCIPLINE_PARTIALLY_VERIFIED", version:"quarter-role-closing-6"}`,
  320 paired draws each. Calibration (all baseline rows): `applied=true`,
  `version="quarter-role-closing-5"`,
  `artifactKey="validation:37f110a6426b573b:quarter-role-closing-5"`,
  `source="historical_released_artifact_reference"`,
  `classification="historically_reconstructable_reference"`,
  `historicalReference=true`, `diagnosticOnly=false`,
  `fitCutoffUtc="2026-12-15T00:00:00Z"`, 8 approximation labels. Baseline
  comparator is production-equivalent, authoritative, non-diagnostic;
  approximation labels are the declared limitation (no strict
  `quarter-role-closing-6` calibration artifact at this DB vintage).
* Candidate 48 issued: uncalibrated pinned Task 2 reference
  (`calibration.applied=false`, reason `pinned Task 2 artifact, uncalibrated`,
  `fitCutoffUtc="2026-12-09T12:00:00Z"`, `refit=false`, tuning sha
  `acd01da5…`, prior pool sha `2392b9ed…`). The single zero-history debut
  `1627732` is issued by the candidate from the retained prior-pool donor
  fallback (`fallbackUsed=true`, `rowsUsed=0`, `priorMinutesMean=22.1718`,
  `sigma=11.1803`) while the baseline abstains.
* Official zeros: **0**; late issuance: **0**; revised identities: **0**.
  (The 14:16Z snapshot has no origin-known durable Dec-31 injury reports; the
  official-zero rule is exercised by the fixture and tests.)
* Expected H24 coverage: baseline 47/48 usable (fallback) + 1 abstained;
  candidate 48/48 issued. All 48 outcomes are unplayed/pending at capture
  time; formal grade/coverage/conclusion is Part I.4's
  (`pending_no_verified_played_outcomes`).

### Store and evidence hashes

| Artifact | sha256 |
| --- | --- |
| store manifest canonical (`pc.manifest_sha256`) | `26d7caffbcb06850fd99e955c288c251a2e0229b3390ac2f9ec3410cfa84eb4f` |
| `store/manifest.json` file | `3eff6ebdb07922a80a9c1d5b3844784b2e1f4b17c600f189a204e9f7d4786e69` |
| `store/forecast-records.jsonl` | `5ec4d12101001e192841dac051d5b31ec614750efa5c97f549a04c9cc5e69d03` |
| `capture-manifest.json` | `ede0cc5a8b614cadde7bbf4ba6716ab00d251b11d16d0415c2a170c024b48fc5` |
| `universe.jsonl` | `0fb1cb67e8cbccab3c156422d37d7e6457803d95b0cf5bbbb65de342eeef28ab` |
| `staging/H24_20261230T230000Z.json.gz` | `69f9703b66378ca891bbf6fb1c5c36b300d5eaca5fe29eb3579f184df4b6d187` |
| `store/append-log.jsonl` | `795b5a5e257294e53c5cf5f1c50428afa4d0475905a18dabad45d9992d5ba3ee` |
| protocol (`protocol.json`) | `41e92e5db1c17bbb05c3927880f9fcfb03ddf5005304593e969b6802645110cf` |
| private DB copy (pinned in manifest) | `a5ec3230248fe7f015d77e5be6e26f330c5783b55133f78a65bda59895e01a28` |
| main DB (unchanged) | `ce5e85d255fc4dfaae1534aa696c6cf68f0dcd38e9a3e9968400148cef70d769` |

Compact evidence copied to
`implementation/prospective-2027/part-1-task-3/first-pair/`:
`store-manifest.json`, `forecast-records.jsonl`, `append-log.jsonl`,
`universe.jsonl`, `capture-manifest.json`, `H24_20261230T230000Z.json.gz`,
`protocol-identity.json`, `first-pair-summary.json`, `capture-report.json`,
`capture.log`, `resume-report.json`, `preflight-after-capture.json`,
`SHA256SUMS.txt` (the live store under `data/eval/prospective-2027/capture/`
is authoritative and immutable; evidence is a byte-identical copy of the
compact artifacts).

### Verification (all read-only after append; store bytes never rewritten)

* `pc.validate_store`: 96 records, 96 distinct row keys, arm counts 48/48,
  status counts `{abstained:1, fallback:47, issued:48}`;
  `pc.load_forecast_package` validates the manifest + all records.
* `resume --origin 2026-12-30T23:00:00Z --slot H24`: `action="replayed"`,
  `replayed=96`, `appended=0`, records sha still `5ec4d121…`
  (`first-pair/resume-report.json`).
* Post-capture read-only `preflight`: `ok=true`, `errors=[]`, `warnings=[]`,
  protocol matches (`41e92e5d…`, frozen 22:06:57Z < 23:01:03Z), DB pinned,
  store 96/96 rows, `withinWindow=true` (+3.4 min at check time),
  `readOnlyProof.ok=true`, `changed=[]`
  (`first-pair/preflight-after-capture.json`).
* Main DB sha before/after all work unchanged `ce5e85d2…`; capture ran on the
  private snapshot copy `a5ec3230…`.
* Part I.4's formal grade runs on this store against the frozen protocol
  (i4-grader `ingest-labels` + `grade`); scorecard lives under
  `data/eval/prospective-2027/grading/` (i4 owns). At capture time all 48
  outcomes are pending/unplayed; expected conclusion
  `pending_no_verified_played_outcomes`.

### Next slots (same pinned private snapshot/manifest; not captured by this task after handoff)

`2026-12-31T01:00:00Z` origin for games `0022600483/0022600484`; `02:00:00Z`
for `0022600485`; then 2027-01-01 origins. Command: same capture line with the
new `--origin` and `--slot H24`; private DB copy
`pretip-20261230T1400Z.sqlite3` remains pinned (14:16Z snapshot is
origin-known for all later origins). A fresher snapshot/injury archive or
target dates after 2026-12-31 require a new protocol/store version
(snapshot-pinned manifest; per-origin prefix-fit cutoff note in handoff §9).

### Formal first-pair grade (Part I.4 — FINAL, recorded by i4-grader 23:33Z)

Run against the immutable live store + frozen protocol v2 by i4-grader
(`ingest-labels` + `grade`); artifacts under
`data/eval/prospective-2027/grading/grades/grade-d0dd6f6d3bf03bd3/` and
`implementation/prospective-2027/part-1-task-4/first-pair/` (i4 owns).
**Final grade:** `grade-d0dd6f6d3bf03bd3`, scorecard content
`9c02dd89e11f9b76d2073e4e0b53cdb877a2114abf707431ed362104141e9945`, label
package `lbl-53f1c103da8754a4`, grader source
`5a38873b19a6f84fe90af529b024fdfd19a0e9e99bc9e35072d2ec142948edb8`;
replay of `ingest-labels` + `grade` is deterministic (`replayed=true`,
scorecard bytes identical).

* Evidence kind `prospective_h24`; `releaseEligible=false`,
  `releaseConclusion="pending_no_verified_played_outcomes"`,
  `activationAllowed=false` (all 48 outcomes unplayed/pending at grade time;
  no release decision can be made from an all-pending first pair).
* Freeze ordering verified: `frozenAtUtc=2026-12-30T22:06:57Z` <
  `earliestH24IssueUtc=2026-12-30T23:01:03Z` (`frozenBeforeFirstPublication`
  true); `captureProtocolShaMatchesFrozenFile=true`,
  `storeProtocolShaMatchesFrozenFile=true`,
  `captureStoreManifestShaMatches=true`; 96 H24 records, 1 slot, 48 cases;
  consumed cutoff `2026-12-30T14:16:42Z`; baseline fit cutoff
  `2026-12-30T00:00:00Z`, candidate `2026-12-09T12:00:00Z`; `lateIssuance`
  rows 0; `diagnosticCount=0`; label-leakage check: 2,591 tokens, 0 findings.
* Coverage (full eligible cohort, 48 cases / 48 distinct outcomes):
  * `released_baseline`: covered 47/48 = 97.92% (47 fallback
    `DISCIPLINE_PARTIALLY_VERIFIED` + 1 abstained
    `abstained_no_personal_history`; 0 issued, 0 official zero, 0 error,
    0 missing); release-eligible usable 47.
  * `recent_workload`: covered 48/48 = 100% (48 issued; 0 fallback, 0
    abstained, 0 official zero, 0 error, 0 missing); release-eligible usable
    48.
* Matched performance: 0 matched pairs yet (all outcomes pending); gates:
  `usableCoverageOverall` pass (candidate ≥ baseline);
  `validComparatorAndProvenance` pending (`comparator.valid=null`;
  `no_verified_played_outcomes_yet` — not `invalid_comparator`; the v2
  re-freeze fixed the all-pending comparator handling); headline sample
  minimum pending (0/500 verified played outcomes); focal cohorts
  inconclusive.
* **Episode endpoint (secondary/descriptive; corrected post-freeze grader
  patch P1):** **31 episodes → 31 eligible I.2 episode targets** (one per
  episode; the 2026-12-31 case), 62 episode×arm roster rows, **13 fired
  alerts** (`alertStatusCounts={"alert":13,"no_alert":49}`): baseline 8
  (7 `overtimeTrigger` + 1 `roleExpansion`), candidate 5 (all
  `overtimeTrigger`). All 31 follow-ups are censored (pending outcomes
  skipped), so false-alert and missed-change rates are not evaluable. The
  pre-patch grade `grade-82b3612e7d3f091a` had shown 31 episodes / 62 roster
  rows / 0 fixed-target alerts (episode adapter bug; no I.2
  `build_episode_targets` call) and is preserved at
  `implementation/prospective-2027/part-1-task-4/first-pair/pre-patch/`.
* Post-freeze grader-only patch log: `implementation/prospective-2027/
  part-1-task-4/post-freeze-patch.md` (P1 episode adapter; P2 label
  determinism/`lbl-` key unification; P3 deterministic scorecard + grader
  source SHA in `gradeKey`). Frozen protocol bytes (`protocol.json` sha
  `41e92e5d…`, rules `11f4fd7f…`), capture store, capture manifest, label
  content and all headline grade sections are unchanged; earlier grade
  directories retained. No producer/capture file or store artifact changed
  after first publication.
* Store hashes at final grade matched the published hashes exactly
  (`store-sha256-at-grade.txt`): manifest file `3eff6ebd…`, records
  `5ec4d121…`, universe `0fb1cb67…`, capture-manifest `ede0cc5a…`, protocol
  `41e92e5d…`, DB `ce5e85d2…`; live store re-checked unchanged at 23:35Z
  after the final grade.

First-pair outcome in one line: **valid first capture under the frozen
protocol, both arms covered (baseline 47/48 usable, candidate 48/48 issued),
0 official zeros/late/error/missing, 48 pending outcomes → formal grade is
coverage-only and `pending_no_verified_played_outcomes`; matched performance
awaits the 2026-12-31 games' verified finals; episode endpoint descriptive
(31 episodes, 31 targets, 13 fired alerts, follow-ups censored).**
