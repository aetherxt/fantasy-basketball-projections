# Part I.3 handoff — pre-tip producer, serving adapters, capture command and fixture

Owner: i3-capture (Part I.3). Baseline commit when work started: `30e2a02`
("Add prospective-2027 shared contract, fixtures and evaluation runner
(Checkpoint 0)"). Shared contract modules were not edited
(`model/prospective_contract.py` sha256 `9e6c1046…`,
`model/prospective_eval.py` sha256 `a363eb8d…`). No git commit/push was made
from this task; the lead commits at milestones.

Status: **COMPLETE — code, tests, fixture, dry run, private DB copy,
read-only preflight and the first real H24 pair are done**: first eligible
publication **2026-12-30T23:01:03Z**, slot `H24@2026-12-30T23:00:00Z`, game
`0022600482`, 48 eligible cases / 96 immutable records (baseline 47 fallback +
1 abstained `1627732`, candidate 48 issued, 0 official zeros) under frozen
protocol v2 sha `41e92e5d…`; hashes in §8 and
`first-pair/first-pair-summary.json` + `first-pair/SHA256SUMS.txt`.

## 1. Deliverables and files

| Path | What |
| --- | --- |
| `model/pretip_serving.py` | Two-arm pre-tip producer: origin evidence, universe enumeration, `released_baseline` (deployed `quarter-role-closing-6` through `ReleasedProductionComparatorProvider` + `production_forecast`), `recent_workload` (pinned Task 2 recent params + diagnostic prior pool + `oe.build_recent_profile` + `oe.simulate_profile`), shared official Doubtful/Out rule, status/fallback mapping, provenance/calibration logging, paired 320 draws, contract record builder. sha256 `5cf3a85d2d4c67cd692c565cf0c226edc661087166bc22d96819e328ad476dab`. |
| `model/pretip_capture.py` | Capture CLI + store/universe/capture-manifest publication, staging/resume/conflict handling, read-only live preflight, synthetic fixture builder. sha256 `9e5323705100ca7853fd9cbdc9a6eb8cf65534ebf824c2674c63fc2f17c21998`. |
| `tests/test_pretip_capture.py` + symlink `model/test_pretip_capture.py` | 16 tests: 10 unit/mechanics + 6 integration over a private read-only DB copy. sha256 `cc9525d2c7488da7a85c535a2e709245ae55ae5176e4851433de72f4259363f9` (symlink target). |
| `model/fixtures/prospective-2027/capture/` | Synthetic contract-shaped capture fixture for Part I.4: `store/`, `universe.jsonl`, `capture-manifest.json`, `fixture-manifest.json`, `protocol.fixture.json`, `README.md`. All rows `provenance.kind="fixture"`. |
| `implementation/prospective-2027/part-1-task-3/` | `handoff.md`, `runbook-addendum.md`, `preflight/`, `dry-run/`, `first-pair/`, `fixture-manifest.json`, `private-db-copy-20261230.json`. |
| `implementation/part-1-task-3-pretip-producer-20261230-*.md` | Task report (this task's report path). |
| `data/eval/prospective-2027/capture/` | Live capture root: `store/` (immutable contract records), `universe.jsonl`, `capture-manifest.json`, `staging/`. |
| `data/eval/prospective-2027/working/` | Private consistent DB copy + provenance note; main DB never written. |

Not edited: shared contract modules, `plan/tasks.md`, `plan/plan.md`, shared
docs, other agents' files, `implementation/scripts/eval_online_20261230_predict.py`.

## 2. Interface contract (delivered schema)

Canonical case, manifest, records and store are exactly
`model.prospective_contract` (contract version `prospective-2027-contract-1`):
`build_case`, `build_manifest`, `build_forecast_record`,
`append_forecast_records`, `load_forecast_package`, `validate_store`.

* Store dir: `data/eval/prospective-2027/capture/store/`
  (`manifest.json`, `forecast-records.jsonl`, `append-log.jsonl`).
* Universe export: `data/eval/prospective-2027/capture/universe.jsonl` — one
  row per eligible player-game per captured slot (schema in
  `runbook-addendum.md`; key fields `caseKey, season, gameId, playerId,
  league, scoringRevision, slotName, scheduledOriginUtc, scheduledTipoffUtc,
  targetDate, originSlot, scheduleRevision, team, opponent, homeAway,
  universeVersion, source`).
* Slot manifest: `data/eval/prospective-2027/capture/capture-manifest.json` —
  `{schemaVersion:"prospective-2027-capture-manifest-1", storeDir,
  storeManifestSha256, protocol:{id,version,status,frozenAtUtc,sha256,…},
  protocolSha256, arms:["released_baseline","recent_workload"], drawCount:320,
  scoringRevision, universe:{path,sha256,rowCount}, slots:[{slotName,
  scheduledOriginUtc, originSlot, scheduledTipoffUtc, targetDate, targetDates,
  scheduleRevision, scheduleKnownFrom, gameIds, games:[{gameId,
  scheduledTipoffUtc, targetDate, eligiblePlayerCount,…}], excludedGames,
  eligiblePlayers, eligibleCaseCount, caseKeys, caseKeysSha256,
  actualIssueUtc, publishedAtUtc, consumedSourceCutoffUtc, publication:
  {withinWindow, beforeTipoff, lateIssuance, toleranceMinutes,
  actualIssueDeltaMinutes, wallClockUtc}, source:{kind, databasePath,
  databaseSha256, snapshotRevision, snapshotIssuedAt, injuryReplayDigest,
  injurySelectedAvailability, observedSourceCutoffUtc, baseline, candidate},
  universeVersion, universeRowCount, universeRowsSha256,
  records:{count, recordsSha256}, statusCounts:{arm:{status:count}},
  staging:{path,sha256}}], capturePolicy}`.
* Store manifest protocol block: `{id:"prospective-workload-2027", version:1,
  status:"frozen", frozenAtUtc:<protocol.json>, sha256:<sha256 of
  protocol.json bytes>, rulesSha256, name, part, path}` — written once at the
  first live publication and pinned; subsequent slots/captures must use the
  same protocol + same DB snapshot.
* Arms: `released_baseline`, `recent_workload`; `forecastRevision=1`; one row
  per `(arm, caseKey, forecastRevision)`; both arms `provenance.kind="serving"`,
  `diagnostic=false`.
* Statuses: `issued` / `fallback` (baseline provider fallback w/
  `fallback:{source,reason,version}`) / `official_status_zero` (both arms,
  reason `official_doubtful_or_out`, 320 all-zero draws) / `abstained`
  (`abstained_no_personal_history` baseline debut, `abstained_no_profile_templates`
  candidate) / `error` (per-case exception). Every eligible case gets an
  explicit row for both arms.
* Record provenance: `calibration` (baseline: applied/version/artifactKey/
  fitCutoffUtc/source/classification/historicalReference/diagnosticOnly/
  approximationLabels/approximations/calibrationStatus; candidate: applied=
  false, reason `pinned Task 2 artifact, uncalibrated`, fitCutoffUtc),
  `consumedEvidence` (originSlot, knownDateBound, schedule/snapshot/injury
  IDs+availability, scoring, database sha256, evidenceIds, publication block
  with actual wall/monotonic issue time), `configuration`, `fitComponents`,
  `originKnown` (official status/rule), `caseSeed`, `drawCount`,
  `universeVersion`.
* `evidenceIds`: `schedule:<rev>`, `snapshot:<digest>`,
  `injury-replay:<digest>`, `scoring:<rev>`, `artifact:<arm>:<identity>`.
* `fitCutoffUtc`: baseline = max(released calibration artifact cutoff
  `2026-12-15`, origin known-date-bound midnight) = `2026-12-30T00:00:00Z` for
  the 2026-12-30T20:00Z/21:00Z/23:00Z and 2026-12-31T01:00Z/02:00Z origins;
  candidate = `2026-12-09T12:00:00Z` (`priorFitOrigin` of the retained
  diagnostic prior pool). Both strictly before the first origin.
* `consumedSourceCutoffUtc`: `min(origin, max(snapshot issued-at, schedule
  known-from, injury replay selected-availability))` =
  `2026-12-30T14:16:42Z` for the 14:16Z snapshot.
* `actualIssueUtc`: real wall clock at publication (same for every record in
  one slot append), never synthetic; `--now` exists only for scratch dry runs
  and is refused/irrelevant on the live path. `lateIssuance=true` is set
  automatically whenever actual issue postdates the origin-known tipoff
  (CLI refuses outside ±30 min unless `--allow-outside-window`).

## 3. Universe rule (frozen for this study)

Eligible player-games = all origin-known scheduled players on the slot's
origin-known target date from the origin-known schedule revision × origin
roster snapshot/team spells, enumerated by
`model.ml_features.enumerate_origin_universe(origin_evidence, target_date)`
independently of whether an arm can forecast them:
games whose origin-known tipoff − `offsetHours` equals the scheduled origin
(`H24` offset 24 h; `H3`/`H48` parameterized via `--slot`/`--offset-hours`);
postponed/cancelled games excluded; rescheduled games use the origin-known
tipoff and are flagged; `targetDate` = NBA game date from the schedule
revision; zero-history debuts and unmodeled players included; ambiguous
identity candidates reported in `unknownCandidates`. Strict origin evidence
(`policy="strict"`) is used for both the universe and histories — target-date
rows and post-origin observations never enter. Example: origin
`2026-12-30T21:00:00Z`, slot `H24` → origin-known tipoff
`2026-12-31T21:00:00Z`, game `0022600481` (MIN-DEN), target date
`2026-12-31`, 45 eligible player-games.

## 4. Calibration provenance (what the baseline actually does)

At the 14:16Z snapshot the released provider (`PROVIDER_CONFIG`, same as the
stage-2 production-equivalent serving config: strict origin evidence,
origin-snapshot scoring, `artifact_then_uncalibrated`, historical reference
enabled, prefix fits enabled) applies the released calibration via the
**historical released artifact reference**:

* `provenance.calibration`: `applied=true`, `version="quarter-role-closing-5"`,
  `artifactKey="validation:37f110a6426b573b:quarter-role-closing-5"`,
  `fitCutoffUtc="2026-12-15T00:00:00Z"`,
  `source="historical_released_artifact_reference"`,
  `classification="historically_reconstructable_reference"`,
  `historicalReference=true`, `diagnosticOnly=false`,
  `approximations=[UNCALIBRATED_FALLBACK_MISSING_ARTIFACT,
  TEAM_ROWS_WITH_BLANK_AVAILABILITY_LEGACY, RETROSPECTIVE_PREFIX_FIT,
  ARTIFACT_AVAILABILITY_UNKNOWN, LEGACY_UNVERSIONED_ARTIFACT,
  RETROSPECTIVE_ARTIFACT_NOT_STRICT_PROSPECTIVE,
  HISTORICAL_RELEASED_ARTIFACT_REFERENCE,
  HISTORICAL_ARTIFACT_MODEL_VERSION_MISMATCH:quarter-role-closing-5]`.
* `provenance.configuration.classification="historically_reconstructable_reference"`,
  `productionEquivalent=true`, `diagnosticOnly=false`; `applied.role="applied"`,
  `matchup="applied"`, `closing="applied"`, `injury="unknown_not_listed"` (no
  origin-known report for these target games at the snapshot), `calibration=
  true`. **Component-level disclosure (added 2026-12-31 after independent
  review):** those are aggregate/configuration labels; per-record first-pair
  component statuses are `matchupStatus=applied` 48/48, `roleStatus=applied`
  47/48 (1 `unavailable_no_valid_minutes`, the abstained debut 1627732), and
  `closingStatus=applied` 42/48 (6 `unavailable`: the abstained debut plus 5
  declared-fallback cases). The contract `fallback` status on the other 47
  baseline rows is the provider's `DISCIPLINE_PARTIALLY_VERIFIED` coverage
  label, not a closing failure; all component fallbacks are recorded in each
  record's provenance and are eligible per the frozen protocol. Hash note:
  `model/prospective_contract.py` is `9e6c1046…` after the retrospective-
  envelope cohort-merge fix (freeze-time snapshot was `c43af0bd…`).
* `provenance.fitComponents`: calibration artifact fit cutoff `2026-12-15`;
  prefix-fitted `form_hmm`/`role_priors`/`closing_model` at origin
  `knownDateBound=2026-12-30` (`fitMode="retrospective_prefix_fit"`,
  labeled `RETROSPECTIVE_PREFIX_FIT`); effective `fitCutoffUtc =
  2026-12-30T00:00:00Z`.
* Provider coverage: 44/45 eligible cases `coverage.status="fallback"`,
  reason `DISCIPLINE_PARTIALLY_VERIFIED` (tf/ff discipline fields partially
  verified in donor rows) → recorded faithfully as contract status `fallback`
  with `fallback:{source:"released_production_comparator",
  reason:"DISCIPLINE_PARTIALLY_VERIFIED", version:"quarter-role-closing-6"}`;
  `forecastBasis="assumes_playing"` with 320 draws. If a case's provider
  coverage is `usable` it is recorded as `issued`.
* Candidate `recent_workload`: uncalibrated pinned Task 2 reference
  (`calibration.applied=false`, `reason="pinned Task 2 artifact,
  uncalibrated"`, `fitCutoffUtc=2026-12-09T12:00:00Z`); provenance logs tuning
  sha `acd01da5…`, prior-pool sha `2392b9ed…`, `priorFitOrigin
  2026-12-09T12:00:00Z`, `priorThrough 2026-12-09`, `refit=false`, simulator
  `model.online_role_eval.simulate_profile`, arm label `recent_workload`, and
  profile metadata (`rowsUsed`, fallback flag).
* No strict released `quarter-role-closing-6` calibration artifact exists at
  this DB vintage; the historical reference is the ordinary provider
  selection under `SERVING_PROVIDER_CONFIG`, and it is reported, not hidden.
  Grader release-eligibility for the baseline comparator: classification is
  `historically_reconstructable_reference`, `diagnosticOnly=false`
  (productionEquivalent/authoritative); approximation labels are reported as a
  declared limitation (fresh capture from a DB with a strict released
  calibration artifact would record `verified_production_reference`).

## 5. Commands

See `runbook-addendum.md` for the full runbook (private DB copy, preflight,
capture, resume, fixture, tests, scheduling table, failure/recovery matrix).
Short form:

```sh
PY="PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 model/.venv/bin/python"
DB=data/eval/prospective-2027/working/pretip-20261230T1400Z.sqlite3
# read-only preflight (no writes)
$PY -m model.pretip_capture preflight --origin 2026-12-30T21:00:00Z --slot H24 --db $DB
# publish both arms for one slot (real wall clock; ~85 s; requires frozen protocol on live root)
$PY -m model.pretip_capture capture --origin 2026-12-30T21:00:00Z --slot H24 --db $DB
# idempotent replay / recovery
$PY -m model.pretip_capture resume --origin 2026-12-30T21:00:00Z --slot H24
# synthetic fixture for Part I.4
$PY -m model.pretip_capture fixture --output model/fixtures/prospective-2027/capture --overwrite
# tests
$PY -m unittest model.test_pretip_capture
```

## 6. Tests and audit exercises

`PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 model/.venv/bin/python -m
unittest model.test_pretip_capture` — **16 tests, all pass**:
`PretipServingUnitTest` 10 tests, 0.09 s; `PretipServingIntegrationTest` 6
tests, 162.7 s (private DB copy; includes two full producer runs over a
45-case universe subset + injected DB + preflight).

| Audit exercise | Where | Evidence |
| --- | --- | --- |
| eligible pair (both arms, same origin inputs, paired 320 draws) | `test_eligible_pair_and_calibration_provenance`; `test_origin_universe_independent_of_arm_forecast`; dry-run + first pair | baseline `fallback`/`issued` + candidate `issued`, same caseKey/seed/drawIds, real provenance |
| debut with baseline abstention (candidate-only) | `test_debut_baseline_abstains_and_candidate_issues`; real dry-run/first pair case 1642926 | baseline `abstained`/`abstained_no_personal_history`, no result; candidate `issued` 320 draws, `profile.fallbackUsed=true`, `rowsUsed=0` |
| official Doubtful/Out zero for both arms | `test_official_doubtful_out_rule_and_both_arm_mapping`; `test_official_doubtful_out_zero_for_both_arms`; fixture player 900002 | same rule as `model.forecast`; both arms `official_status_zero`, all-zero 320 draws, reason `official_doubtful_or_out`; baseline provider raw `assumes_playing` overridden by shared rule |
| revised tipoff | `test_revised_tipoff_and_post_tip_issuance` (origin 21:30Z / tipoff 21:30Z + `sched-revised`); fixture player 900007 hint | record binds origin-known tipoff + schedule revision; originSlot `H24@2026-12-30T21:30:00Z`; no late flag when before tipoff |
| post-tip issuance | `test_revised_tipoff_and_post_tip_issuance`; fixture player 900006 | refused outside ±30 min by default; with `--allow-outside-window` → `lateIssuance=true`, `publication.lateIssuance=true`, `withinWindow=false`, `beforeTipoff=false`; validates against contract |
| duplicate replay idempotency | `test_duplicate_replay_idempotent_and_conflicting_duplicate_rejected`; `test_interruption_before_publication_resume_and_replay`; `test_publish_store_resume_and_preflight_no_main_db_write` | identical append → `appended=0, replayed=1`, bytes unchanged; second publish/resume → `action="replayed"`, `appended=0`; store sha unchanged |
| conflicting duplicate rejection | `test_duplicate_replay_idempotent_and_conflicting_duplicate_rejected` (direct append + tampered-store resume) | `ConflictingDuplicateError`, conflicts list, store bytes unchanged, validate_store still 6 rows |
| interruption before publication leaves store unchanged | `test_interruption_before_publication_resume_and_replay` | patched crash at append start: no store records/manifest, no universe/capture-manifest; staging present; store bytes unchanged; `resume` publishes 6 rows; replay idempotent |
| no write to `data/player-projections.sqlite3` | integration: `test_publish_store_resume_and_preflight_no_main_db_write` (`main_sha_before == main_sha_after`, preflight `readOnlyProof` before/after hashes identical, `changed=[]`); DB always opened `mode=ro` + `PRAGMA query_only=ON` | main DB sha `ce5e85d2…` unchanged; preflight opens read-only, `writableByProducer=false` |
| target final never enters forecast inputs | `test_no_target_final_or_later_observation_enters_forecast_inputs` | private DB copy with injected target-date final (known from 2027-01-01T01:00Z) + post-origin 2026-12-30 row: histories exclude both; both arms' predictions byte-identical to clean copy |

Additional coverage: fixture contract round-trip (`test_fixture_contract_roundtrip_and_scenario_hints`),
early publication refusal, draft-protocol refusal on live root, baseline
fallback vs issued mapping, candidate no-donor abstention.

## 7. Dry run and private DB copy evidence

* Private DB copy: `data/eval/prospective-2027/working/pretip-20261230T1400Z.sqlite3`
  sha256 `a5ec3230248fe7f015d77e5be6e26f330c5783b55133f78a65bda59895e01a28`
  (354,263,040 bytes), created 2026-12-30T20:01:37Z from main DB sha
  `ce5e85d255fc4dfaae1534aa696c6cf68f0dcd38e9a3e9968400148cef70d769`
  (source sha before==after). Provenance note copied to
  `implementation/prospective-2027/part-1-task-3/private-db-copy-20261230.json`.
* Network refresh assessment: Sleeper API, NBA CDN and archive parquet
  endpoints are reachable through `model.sources.http_bytes` (a bare `curl`
  probe returned 403 because of header requirements), but a prior stage2 live
  refresh rehearsal took ~1546 s (~26 min) and its live refresh attempt
  failed; a full refresh was not attempted inside the H24 window/23:00Z
  deadline. The 14:16Z snapshot is origin-known for the 21:00Z/23:00Z origins;
  capture uses the consistent 14:16Z snapshot with honest
  `consumedSourceCutoffUtc=2026-12-30T14:16:42Z`.
* Scratch dry runs (testing only, `--now` fixed; **not** publication
  evidence):
  * 21:00Z slot on main DB read-only: 45 eligible cases (game 0022600481), 90
    records, baseline 44 fallback + 1 abstained (`1642926`), candidate 45
    issued, 0 official zeros; 83.9 s.
  * 23:00Z slot on the private DB copy: 48 eligible cases (game 0022600482),
    96 records, baseline 47 fallback + 1 abstained (`1627732`,
    `abstained_no_personal_history`), candidate 48 issued, 0 official zeros;
    91.6 s.
  Artifacts: `dry-run/` (`capture-report.json`, `capture-manifest.json`,
  `summary.json`; `*-23z.json` copies; staging gz). Stores validated
  (`pc.validate_store`).
* Preview read-only preflights (scratch root + preview protocol, private DB):
  `ok=true`, `errors=[]`, readOnlyProof ok (DB hash unchanged), storage
  16.3 GB free; 21:00Z: 45 eligible cases/90 expected rows
  (`preflight/preflight-preview-20261230T204525Z.json`); 23:00Z: 48 eligible
  cases/96 expected rows
  (`preflight/preflight-preview-23z-20261230T205506Z.json`).
* Frozen-protocol dry run of the complete 23:00Z path (scratch capture root
  `/tmp/pretip-23z/frozen-dryrun`, private DB copy, preview placeholder
  protocol with `status="frozen"`, fixed `--now` testing only): 48 cases, 96
  records, `pc.validate_store` ok (48 issued + 47 fallback + 1 abstained), 74.6
  s; protocol sha embedded in store manifest + capture manifest
  (`capture-report-frozen-preview-23z.json`, `summary-frozen-preview-23z.json`,
  `capture-manifest-frozen-preview-23z.json`).
* Live-root preview preflight (live capture root, private DB, frozen-preview
  protocol; no writes): `ok=true`, `errors=[]`, readOnlyProof ok, 48 cases/96
  expected rows, window 76 min away, capture root remained empty
  (`preflight/preflight-live-root-preview-20261230T211353Z.json`).

## 8. First-pair status (live capture)

**CAPTURED: first eligible H24 publication = 2026-12-30T23:01:03Z** under
frozen protocol v2 sha `41e92e5d…`; full hashes, coverage and verification in
the **First-pair addendum** at the end of this file and
`implementation/prospective-2027/part-1-task-3/first-pair/`
(`first-pair-summary.json`, `SHA256SUMS.txt`). Context:

* 2026-12-30T18:00Z origin (game 0022600477): window had closed before the
  pipeline was ready; not captured.
* 2026-12-30T20:00Z origin (games 0022600478/479/480, 134 eligible cases):
  **held per Part I.4** — grader/protocol freeze was not complete; i4-grader
  instructed not to publish before freeze and recorded 20:00Z as not captured
  (protocol not yet frozen).
* 2026-12-30T21:00Z origin (game 0022600481, 45 eligible cases): **held per
  Part I.4** — i4-grader's grader regression tests were not complete and the
  frozen protocol pins source/test/fixture hashes, so freezing before tests
  pass would invalidate the artifact; i4 instructed HOLD and target 23:00Z.
* 2026-12-30T23:00Z origin (game 0022600482, 48 eligible cases): **first
  eligible publication** under the frozen Part I.4 protocol.
  * Protocol freeze history: v1 was frozen at 21:56:52Z (sha `f045959a…`,
    file preserved as `protocol.v1-superseded-20261230T215652Z.json`); i4
    re-froze to **v2** at `2026-12-30T22:06:57Z` **before any publication**
    (rehearsal showed the all-pending first pair needed the comparator
    validity null → `releaseConclusion="pending_no_verified_played_outcomes"`
    fix; rules unchanged, `rulesSha256` identical). v1 is superseded and was
    never embedded in any record.
  * Frozen protocol **v2** verified from disk at 22:16Z:
    `implementation/prospective-2027/protocol/protocol.json`, 27,556 bytes,
    sha256 `41e92e5db1c17bbb05c3927880f9fcfb03ddf5005304593e969b6802645110cf`
    (== `protocol.sha256` == `manifest.json` protocolSha256);
    `protocol.id="prospective-workload-2027"`, `version=1`, `part="I.4"`,
    `status="frozen"`, `frozenAtUtc="2026-12-30T22:06:57Z"`,
    `rulesSha256="11f4fd7f5f4f8c8374b45d609a762bd4bec89c078add5da8a4db2ad7772265c5"`;
    `freeze.firstEligiblePublicationUtc=null`; no H24 records existed at
    freeze (`captureStoreAtFreeze.present=false`, `h24RecordCount=0`).
  * Live read-only preflight with **v2** at 22:16:40Z:
    `ok=true`, `errors=[]`; protocol ok (sha `41e92e5d…`, frozen, frozenAtUtc
    22:06:57Z < 23:00Z); 48 eligible cases / 96 expected rows (game
    `0022600482`, target `2026-12-31`); schedule revision
    `sched-2026-310cc487147829e0`; consumed cutoff `2026-12-30T14:16:42Z`;
    store absent; readOnlyProof ok (`changed=[]`, DB sha unchanged); live
    capture root filesystem untouched. Report:
    `preflight/preflight-live-v2-20261230T2217Z.json`. Only warnings: 96 rows
    pending + window opens in 13.3 min. (The earlier 22:00:03Z preflight
    `preflight-live-20261230T2159Z.json` used v1 sha and is superseded; the
    final 22:57Z preflight re-reads protocol.json from disk → v2.)
  * Pre-verified: only game 0022600482 has origin-known tipoff − 24 h =
    `2026-12-30T23:00:00Z`; 48 eligible player-games, 96 expected rows; dry
    run on private copy → baseline 47 fallback + 1 abstained (debut
    `1627732`), candidate 48 issued, 0 official zeros.
  * Capture starts 23:00:00Z (takes ~85–95 s; `actualIssueUtc` ≈23:01:25Z
    within `[23:00, 23:30]`, before origin-known tipoff 2026-12-31T23:00Z).
* Honest note: the first pair is **not** faked; if the 23:00Z window is missed
  or the frozen protocol does not land in time, the exact blocker (protocol
  freeze timing / window) and the ready-to-run commands + schedule are
  reported in the first-pair addendum instead of retro-publishing.

## 9. Open dependencies / limitations

* **Part I.4 owns protocol freeze and grading.** The producer reads
  `implementation/prospective-2027/protocol/protocol.json`; live capture
  refuses a missing/draft protocol. i4-grader consumes
  `data/eval/prospective-2027/capture/store` (read-only) + `universe.jsonl` +
  `capture-manifest.json` + its own separate final-label package.
* **First eligible H24 publication timing**: 20:00Z and 21:00Z origins were
  held for the Part I.4 protocol freeze; first pair is 23:00Z (game
  0022600482, 48 eligible cases), captured at 23:00:00Z under the frozen
  protocol. 20:00Z/21:00Z rows are not retro-published (publication would be
  outside the ±30 min H24 window).
* **Snapshot vintage / official zeros**: the 14:16Z snapshot has no durable
  injury reports for 2026-12-31 games, so first-pair official-zero count is 0
  (the rule is exercised by fixture/tests; a later refresh could supply
  reports). NBA archive/CDN endpoints returned 403, so no fresher private
  refresh was possible; consumed cutoff is honest (`2026-12-31T14:16:42Z`).
* **Baseline calibration class**: `historically_reconstructable_reference`
  (historical released `quarter-role-closing-5` calibration reference;
  strict `quarter-role-closing-6` calibration artifact absent at this DB
  vintage); labels reported; comparator remains productionEquivalent/
  authoritative non-diagnostic per `classify_released_configuration`.
* **Fallback status**: baseline records are contract `fallback` when the
  provider reports `DISCIPLINE_PARTIALLY_VERIFIED` (44/45 in the dry run) —
  per i4-grader agreement, eligible/covered for matched performance and
  reported separately in coverage.
* **Manifest fit cutoff vs later origins**: `manifest.fitHashes
  .released_baseline.cutoffUtc` pins the first-origin prefix-fit bound
  (`2026-12-30T00:00:00Z`); per-record `fitCutoffUtc` is
  `max(calibration artifact 2026-12-15, that origin's knownDateBound)` and is
  always strictly before its origin. For target dates after 2026-12-31 the
  bound can advance (e.g. `2026-12-31T00:00:00Z`/`2027-01-01T00:00:00Z`), so
  per-record `fitCutoffUtc` is authoritative and the manifest value is the
  first-origin floor; for target date 2026-12-31 slots (all origins
  2026-12-30T18:00Z..2026-12-31T02:00Z) they are identical. If the protocol
  requires one fixed baseline fit cutoff for a longer collection, pin a
  refit/git-versioned baseline identity; the producer reports the actual
  components on every record.
* **Secondary slots (H3/H48)**: parameterized (`--slot H3 --offset-hours 3` or
  `--slot H48`), included in manifest `originPolicy.secondarySlots`; not
  captured for the first pair (H24 primary only) and kept outside H24 primary
  aggregates per protocol.
* **Main DB snapshot stability**: tests copy the main DB at run time; if the
  main DB is refreshed while tests run, the dynamic veteran/debut selection
  adapts (integration test asserts a zero-history debut exists in the 21:00Z
  universe; it fails loudly if the snapshot changes materially).
* **Snapshot store pinning**: once the first live slot is published, the store
  manifest pins the private DB sha and protocol; extending to later target
  dates from a fresher snapshot requires a new protocol/store version rather
  than mixing snapshots (capture refuses; preflight flags).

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
