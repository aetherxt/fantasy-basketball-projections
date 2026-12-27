# C11 — Content-state cache identity for prefix fits

**Assignment:** C11 (second post-merge corrective goal)
**Date (UTC):** 2026-12-24T07:26:29Z
**Track:** `fantasy_projections/subagent_work/fantasy-projections-track-goal-corrective-c11-20261223-180348`
**Baseline (read-only):** `fantasy_projections/subagent_work/fantasy-projections-baseline-goal-corrective-c-20261223-180348`
**Shared contract/fixture root:** `fantasy_projections/subagent_work/fantasy-projections-goal-corrective-c-shared-20261223-180348`
**Focused patch:** `implementation/goal-corrective-c11-patch-20261224-072136.diff` (SHA-256 `74fb51bb36a384770ccaf063d304f1bf70d7dba264b4a03c4f671f5f0a8710d8`, 2,526 lines, 3 files)
**Status:** Implementation and synthetic contract tests complete; C10a integration interface exercised in a temporary overlay; C10b shared contract was not yet published at handoff; real predictive/calibration evidence remains absent; no candidate activated. Main source, baseline/plan, other tracks and existing shared files were not edited.

## Scope

Fixed all C11 prefix-fit cache aliasing paths in the isolated track:

1. `replay_origin.EvidenceIndex.evidence(..., calibration_mode="prefix")` no longer keys the calibration fit by latest `through` date/scoring hash alone. Its key is now based on deterministic content-state digests of the normalized consumed histories (including row bodies, `known_from`/`known_until`, and closing/quarter/period evidence inside rows), team rows, pace map, role events plus C17 provenance, injuries plus C08 provenance, opportunities/provenance when consumed, schedule/boundary identity when applicable, canonical fit cutoff/origin (`fitInformationCutoff`), scoring values/version/source/provenance, model/feature versions, policy/ablations/include flags, C10a contract versions/label source, C24 scope, index source-revision token, and optional C12 manifest/predeclaration identity. A later revision vintage on the same latest date now gets a separate identity; repeated identical origin uses one fit; reverse/shuffled order produces the same per-origin output and identity.
2. `replay_origin.EvidenceIndex.fit_prefix_models` no longer uses `id(histories)`/`id(team_history)`. Each kind (`form_hmm`, `role_priors`, `closing_model`) uses its exact consumed dependency set (histories+pace digest and form/HMM/cohort versions for role models; histories+team-row digest and closing/closing-feature versions for closing) plus canonical cutoff/config. Failed (`error`), empty (`None`), and successful fits are all cached under the same content identity; changed valid content gets a new identity and refits.
3. `calibration._calibration_prefix_models` / `replay_cases` block cache no longer uses `cache_scope = (id(histories), id(team_history), id(role_events), block_days)`. It keys the filtered origin-known prefix histories/team rows/pace map, role events/provenance, block cutoff/config/versions and (when present) C10a contract versions. `cache_scope` remains accepted for compatibility but is ignored. `replay_cases` memoizes block models per block within one call to avoid rehashing the same slice for every case, while shared `model_cache` across calls still recomputes content identity and detects mutations.
4. Cache identity, hit/miss status and fit availability are returned/persisted additively in calibration/model diagnostics (`fitIdentity`, `fitIdentityVersion`, `cacheHit`, `cacheStatus`, `fitAttempt`, `fitAvailability`, `hmmAvailable`, `closingAvailable`, `rolePriorsAvailable`, provenance model fit identity). Retrospective fits remain labelled `retrospective_prefix_fit`, `strictProspective=false`, `availableAt=null`; `fitExecution="computed_during_call_not_an_archived_artifact"` and `artifactAvailability=null` prevent mistaking computed fits for as-issued artifacts. Cache keys/identities retain only digests/counts/small config, never duplicated raw training rows.
5. Added compact C12 `manifest_identity` binding (`manifestSha256`/`predeclarationSha256`/`fitManifestDigest`/selected configuration/case identity digest); large frozen manifest payloads are digested, not copied into cache.
6. `calibration.fit_release` attaches `fitIdentity` to its result/`replayProvenance` (and C10a integration attaches it to `fitMetadata`/diagnostics); baseline and C10a-compatible optional `manifest_identity` is threaded through.

Preserved constraints: default released model `quarter-role-closing-6`, strict Lock-In `FPTS > scoreToBeat`, official Doubtful/Out zero, Sleeper bonuses, refresh-on-request, pruning off by default, raw play-by-play temporary only, no auto-fit, all experimental candidates inactive; no activation performed; no main/plan edits; no database schema/migration or API route change.

## Baseline hashes (frozen, unchanged)

- `BASELINE.json`: `879c156bfafc122edc8ee0c9784ab0034d8c2c4bebced3009f99bb2388193522`
- Baseline DB (`baseline/data/player-projections.sqlite3`): `0b3f8b7a8205bc03312904da81fcfafc675606450a8d447ca5ff39330f621987`
- Main raw DB (`data/player-projections.sqlite3`): `a5f342656247c9b13bef61624edf07a6d06453a551af69b5c4ab7b5f8128418e`
- Baseline `fantasy_projections/calibration.py`: `6a8fd9f3b4636e7414e40b8afa020de5f20ddda9673ddb80ecbaaca12b664b83`
- Baseline `fantasy_projections/replay_origin.py`: `3f95a5ceb6685658e5cd5a304b937b313ed322c3919d1236755666cc60120d50`
- Track changed files:
  - `fantasy_projections/calibration.py`: `4b069600db2ccdcaccdc6c08c4c4e173b2b0e8654124e4d133a8a13b9edc125c`
  - `fantasy_projections/replay_origin.py`: `cbb489033a0c1f4e4170315a3067745344f615cc6098bbf6a3387c9ad23be7d3`
  - `fantasy_projections/test_c11_prefix_fit_cache.py` (new): `be57c7ca60ad48bf84079f4e4a1b40c19bf83092d51f43168847865cf2f1ea32`

## Reproduction before/after

### Audit reproduction (same temporary DB fixture)

Temporary DB built with `service.connect`, `_save_appearances(db, [app_row(19, day="2026-12-11")], "2026-12-12T01:00:00+00:00")` then coherent correction `_save_appearances(db, [dict(app_row(17, day="2026-12-11"), fgm=6)], "2026-12-12T14:00:00+00:00")`. One `EvidenceIndex`, target date `2026-12-12`, strict policy, scoring `{"pts": 1}`, `calibration_mode="prefix"`, team/events/injury/schedule disabled; `calibration.fit_release` mocked to return `probe=histories["p1"][0]["pts"]`, `through`, `cdf=None`. Query origin `16:00` then `13:00`.

**Before (frozen baseline):**

```text
origin=2026-12-12T16:00:00+00:00 actual=17 probe=17 calls=1 cacheKeys=[('prefix_calibration', 'b1a5cdcf3afe4356', 'quarter-role-closing-6', '2026-12-11', 'b1a5cdcf3afe4356')]
origin=2026-12-12T13:00:00+00:00 actual=19 probe=17 calls=1 cacheKeys=[same date-only key]
calls: [{'probe': 17, 'through': '2026-12-11', 'origin': None}]
```

Confirmed the audit defect: history 19 at 13:00 received the later-vintage probe 17; one fitter call total.

**After (C11 track):**

```text
origin=2026-12-12T16:00:00+00:00 actual=17 probe=17 calls=1 cacheKeys=[('prefix_calibration', 'c11-prefix-fit-cache-1', 'b1a5cdcf3afe4356', 'quarter-role-closing-6', '2026-12-11', 'b1a5cdcf3afe4356', 'b9129e33d16c15fe9e92aced25bb079ed4ded5ebe53764f75e2538298446eaa4')]
origin=2026-12-12T13:00:00+00:00 actual=19 probe=19 calls=2 cacheKeys=[first key and new ('prefix_calibration', 'c11-prefix-fit-cache-1', 'b1a5cdcf3afe4356', 'quarter-role-closing-6', '2026-12-11', 'b1a5cdcf3afe4356', 'a9a71134851e747406b5274e724b911efacb4e8f42ed55d6b2b5706d8cd293c0')]
calls: [{'probe': 17, ...}, {'probe': 19, ...}]
```

Result: 17/17 then 19/19 with separate cache identities; repeating an identical origin is a hit (one fit); reverse order gives the same per-origin output and identity (asserted in the regression test, plus fixture audit probe). The fixture audit probe in `fixtures/c11/c11_prefix_fit_cache_identity_fixture.json` uses explicit `scoring_version_value="probe-score-v1"` and records the exact expected keys/statuses (`4df6547a...` for 16:00, `20628d7d...` for 13:00; `fitCalls=4` across fresh-index forward/reverse probes, i.e. one fit per distinct origin per index).

### Mutation/object-reuse and block-cache probe

Command (same probe run against baseline and track with mocked `form.fit_hmm`, `form.fit_role_priors`, `closing.fit_close_model`):

```bash
PYTHONPATH=. OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 PYTHONDONTWRITEBYTECODE=1 \
  fantasy_projections/.venv/bin/python /tmp/opencode/c11/c11_probe_mutation.py
```

**Before (baseline):**

```text
first 19 109.0 calls {'hmm': 1, 'priors': 1, 'closing': 1}
after_history_mutation 19 calls {'hmm': 1, 'priors': 1, 'closing': 1}   # stale alias via same object id
after_team_mutation 109.0 calls {'hmm': 1, 'priors': 1, 'closing': 1}    # stale alias
identical_new_object 17 calls {'hmm': 2, 'priors': 2, 'closing': 2}      # new id -> refit
cache_keys [(... id-like 140689032621376/140689029514976 ...)]
block_probe 19 19 block_cache_keys 1 ...                                 # same-container mutation aliased block cache
```

**After (C11 track):**

```text
first 19 109.0 calls {'hmm': 1, 'priors': 1, 'closing': 1}
after_history_mutation 17 calls {'hmm': 2, 'priors': 2, 'closing': 2}
after_team_mutation 112.0 calls {'hmm': 2, 'priors': 2, 'closing': 3}    # closing only depends on team rows
identical_new_object 17 calls {'hmm': 2, 'priors': 2, 'closing': 3}     # identical content hits
cache_keys [('prefix_fit', 'c11-prefix-fit-cache-1', 'form_hmm', '2026-12-12', '<sha256>'), ...]
block_probe 19 17 block_cache_keys 2 ...                                 # in-place mutation refits
```

Additional cases covered by tests: pace-map mutation misses only role models; role-event content/provenance, injury status/C08 digest, scoring value with fixed explicit scoring version, ablation/policy, scope/C10a contract version and cutoff/origin changes all change identity; failed exception and negative `None` fits are cached under the correct identity and later changed valid data refits; a copied mutated container misses; object-id reuse cannot hit stale content because no id is keyed; cache identity contains no raw row sentinel (`C11_RAW_ROWS_NOT_CACHED`) or role/block sentinel.

### Copied baseline/main DB probe (read-only source; temp copy only)

Copied `data/backups/player-projections-main-backup-20261223-180348.sqlite3` to `/tmp/opencode/c11-db-probe.sqlite3`, opened with `service.connect`, then deleted. Observed counts: `appearances=42546`, `appearance_revisions=70010`, `team_games=3224`, `snapshots=10`. `EvidenceIndex.source_revision_token()` is deterministic across repeated calls (lazy, digest over existing stored body hashes/availability; optimized from 1.54s to 0.123s on 112,556 records), prefix `evidence` on the copy made one mocked fit call (`miss` then `hit` on repeat), identity JSON ~3.6KB (digests/config only), and the copied DB SHA-256 was unchanged before/after.

## Changed files, functions, schema and API

No database schema/migration change; no API/OpenAPI route change; no plan/main edit; no activation control change.

- `fantasy_projections/replay_origin.py`
  - Added C11 constants and helpers: `PREFIX_FIT_CACHE_IDENTITY_VERSION`/`PREFIX_FIT_CACHE_CONTRACT_VERSION` (`c11-prefix-fit-cache-1`), `consumed_histories_identity`, `consumed_team_rows_identity`, `consumed_pace_identity`, `consumed_role_events_identity`, `consumed_injury_identity`, `consumed_schedule_identity`, `consumed_opportunities_identity`, `build_fit_cache_identity`, `_compact_manifest_identity`, `calibration_fit_cache_identity`, `prefix_calibration_cache_identity`, `released_calibration_cache_identity`.
  - Added `EvidenceIndex.source_revision_token()` (lazy digest of loaded appearance/team revision bodies/availability hashes; new index for new snapshot).
  - `EvidenceIndex.evidence` prefix branch: content-state cache key, C10a-compatible `fit_release` call detection (`fit_information_cutoff=origin_iso`, `fit_cutoff_source="replay_origin"`, `label_source=self.db`, `diagnostics`), cached diagnostics, additive identity/hit/miss/availability on `calibration`, `_artifact`, `calibrationSelection`, `unavailable`; accepts additive `manifest_identity=None`.
  - `EvidenceIndex.fit_prefix_models`: exact per-kind content dependency sets/keys and identity/status/availability diagnostics; cached error/empty/ok values under content identity.
  - `build_origin_evidence`: forwards additive `manifest_identity`.
- `fantasy_projections/calibration.py`
  - Added `CALIBRATION_FIT_CONFIG`, `released_fit_identity(...)` (including optional `manifest_identity`).
  - `_calibration_prefix_models`: rewritten to filter prefix inputs then build content-state identity over filtered histories/team rows/pace/role events + block cutoff/config/versions; legacy `cache_scope` accepted but ignored; returns fit identity/status/availability diagnostics.
  - `replay_cases`: removed `id(...)` cache scope; per-call block-model memo; block provenance carries `fitIdentity`, `fitIdentityVersion`, `cacheStatus`, `fitAvailability`, `hmmAvailable`, `closingAvailable`, `rolePriorsAvailable`.
  - `fit_release`: computes/attaches `fitIdentity` to result and `replayProvenance`; accepts additive `manifest_identity=None`. (C10a integration attaches it to `fitMetadata`/diagnostics as documented in handoff.)
- `fantasy_projections/test_c11_prefix_fit_cache.py` (new)
  - 9 focused regression tests covering the audit reproduction, hit/miss/identity diagnostics, forward/reverse order determinism, team/pace/role/injury/scoring/ablation/scope/contract-version changes, C08/C17/C24 provenance binding, failed/negative fits then changed valid data, object-id reuse/mutated copied containers, deterministic identical-content reuse, calibration block cache and normal `calibration.replay_cases`/`fit_release` entry points, and C12 compact manifest identity.
- Additive API surface: optional `manifest_identity` keyword on `EvidenceIndex.evidence`, `build_origin_evidence`, `calibration.fit_release`/`released_fit_identity`; additive `fitIdentity`/`cacheStatus`/`fitAttempt`/`fitAvailability` fields in returned diagnostics/provenance. No existing defaults/signatures removed.

## Fixtures, contract and manifest (shared)

Classification: `synthetic_contract_only_not_real_evidence`; synthetic fixtures are never real coverage/OOF/comparison/release-gate evidence.

- `contract/c11-prefix-fit-cache-identity-contract.json` — SHA-256 `e7e0f01026be2496b73e9d3698581d0852532dd81910023f29fcf83249f76dd7` (22,820 bytes)
- `contract/c11-prefix-fit-cache-identity-contract.md` — SHA-256 `7376966cd19cba9aa1fd2b8a56fc8bc936c6ab5027b42b8176ed363f308a8927` (8,387 bytes)
- `fixtures/c11/c11_prefix_fit_cache_identity_fixture.json` — SHA-256 `742633d468add276d8a9b92b718c1edc68b82b47053fabbff863ef39bb9554d7` (18,526 bytes)
- `fixtures/c11/README.md` — SHA-256 `4061773917c6f10cfa76cbaff41769437037c241b46bc4f2b06771e80171878f` (1,444 bytes)
- `manifest/c11-prefix-fit-cache-identity-manifest-20261224-072136.json` — SHA-256 `17b74c709933f32552a05ab517552d0f44a71a6781acf66043f68e5db03db532` (3,257 bytes; sidecar `.sha256` matches; all listed file sizes/hashes verified).

Fixture/contract include digest vectors, audit reproduction expected results/keys, identity-change cases, consumer diagnostics, preserved constraints, missing real evidence and C08/C10a/C10b/C17/C18/C24/C12 coordination fields. `fixtures/c11/` and `manifest/c11-*` are new/unique to C11; existing shared files were not modified.

## Exact verification commands and results

All commands used pinned `/home/aether/Documents/fantasy/fantasy-projections/fantasy_projections/.venv/bin/python`, `PYTHONPATH=.`, `OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 PYTHONDONTWRITEBYTECODE=1` (full suite also `MKL_NUM_THREADS=2 NUMEXPR_NUM_THREADS=2 JOBLIB_NUM_THREADS=2`).

1. Syntax compile:
   ```bash
   python -m py_compile fantasy_projections/replay_origin.py fantasy_projections/calibration.py fantasy_projections/test_c11_prefix_fit_cache.py
   ```
   → exit 0 (`PY_COMPILE_OK`).
2. New focused tests:
   ```bash
   python -m unittest -v fantasy_projections.test_c11_prefix_fit_cache
   ```
   → `Ran 9 tests in 0.221s — OK`.
3. Targeted regression (C11 + replay origin + form replay + final coverage + grading consumers + result evidence + projections + revision store + input retention):
   ```bash
   python -m unittest fantasy_projections.test_c11_prefix_fit_cache \
     fantasy_projections.test_replay_origin fantasy_projections.test_form_replay \
     fantasy_projections.test_final_coverage fantasy_projections.test_grading_consumers \
     fantasy_projections.test_result_evidence fantasy_projections.test_projections \
     fantasy_projections.test_revision_store fantasy_projections.test_input_retention
   ```
   → `Ran 279 tests in 27.395s — OK (skipped=1)`.
4. Full suite (61 explicit test modules; discovery not used for namespace layout):
   ```bash
   mods=$(ls fantasy_projections/test_*.py | sed 's#/#.#g; s#\.py$##' | tr '\n' ' ')
   python -m unittest $mods
   ```
   → `Ran 1168 tests in 418.624s — OK (skipped=7)`, exit 0 (`/tmp/opencode/c11/full_suite_final.log`; scratch later cleaned).
5. Corrected C10a interface integration overlay (temporary copy under `/tmp/opencode/c11/integrated-c10a` built from C10a track implementation plus C11 patch; read-only source tracks untouched):
   ```bash
   python -m unittest fantasy_projections.test_c11_prefix_fit_cache \
     fantasy_projections.test_calibration_target_labels \
     fantasy_projections.test_replay_origin fantasy_projections.test_form_replay \
     fantasy_projections.test_final_coverage
   ```
   → `Ran 97 tests in 11.584s — OK`. Also ran the audit repro against the overlaid tree with a mock accepting C10a kwargs: origin 16:00 → 17/17 miss, origin 13:00 → 19/19 miss with separate identities, repeat 16:00 → hit; mock observed `fit_information_cutoff=origin`, `fit_cutoff_source="replay_origin"`, `label_source` DB supplied. C10b shared contract was not yet published at handoff (track still in progress), so its interface is documented in the contract/handoff rather than executed.
6. Database preservation:
   - Baseline DB SHA-256 `0b3f8b7a8205bc03312904da81fcfafc675606450a8d447ca5ff39330f621987` unchanged.
   - Main raw DB SHA-256 `a5f342656247c9b13bef61624edf07a6d06453a551af69b5c4ab7b5f8128418e` unchanged.
   - Temp copied DB probe verified content hash unchanged before/after and was deleted.
7. Shared manifest/file hash verification via Python SHA-256 comparison of every `files[]` entry and manifest sidecar → all `OK`, `all_ok True`.
8. Cleanup: removed track `__pycache__`; removed `/tmp/opencode/c11` scratch/integrated overlay and `/tmp/opencode/c11-db-probe.sqlite3` after report generation; only track implementation report/patch and shared C11 files remain.

## Limitations, blockers and missing real evidence

- **No genuine real evidence was created or claimed.** Fixtures/tests are synthetic contract-only. Real calibration/prefix-fit performance, OOF, comparator pairing and release gates remain blocked by absent authoritative historical origin roster/schedule/calendar revisions, absent verified outcome/discipline historical label evidence, and absent untouched future confirmation/holdout outcomes after 2026-12-15. No candidate is active.
- **C10b shared contract not yet published at handoff.** C10b's in-progress `calibration_origin.py` has a separate `consumedEvidenceDigest` block cache (`c10b-block:...`) that must be reconciled at merge with C11's contract: route through `replay_origin.build_fit_cache_identity` or include model/feature versions (form/HMM/cohort/closing/closing-feature), fit mode/config/production, all consumed evidence/opportunity/scope fields; `fit_release_origin`/`replay_cases_origin` must attach `released_fit_identity` and propagate `fitIdentity`/cutoff/availability diagnostics. C10b's `evidence` roster/scope additions must feed C11 `scope` (including roster) and opportunities/provenance into identity.
- **C10a overlay validation used a temporary merged copy**, not the main tree; C10a's actual `fit_release` integration must add `fitIdentity` to `fitMetadata`, result, `replayProvenance` and diagnostics (shown in the temporary overlay and handoff).
- **C12 integration** accepts optional compact `manifest_identity`; C12's future fit manifest/predeclaration fields need to be passed by its callers so selection/manifest changes invalidate cache identity without copying large frozen payloads.
- No off-by-default behavior changes; no activation was performed; main/baseline/plan/shared existing/other tracks were not edited.

## Integration handoff (for coordinator / G3/G6)

1. Apply focused patch `implementation/goal-corrective-c11-patch-20261224-072136.diff` against the frozen baseline, then reconcile with C10a/C10b/C08/C17/C18/C24/C12 by function:
   - `replay_origin.EvidenceIndex.evidence` prefix branch: keep C10a `fit_release` kwargs/diagnostics and C10b `evidence_index`/`league`/`season`/`roster` additions; keep our `prefix_identity`/cache key/diagnostics; extend `scope` with `roster` when C10b adds it; pass `manifest_identity` from C12. Replace C10a/C10b interim date/origin-only cache keys with our content-state key.
   - `replay_origin.EvidenceIndex.fit_prefix_models`: keep our per-kind content keys/diagnostics; thread optional `source_revision_token`/`scope` if integrating into evidence.
   - `calibration._calibration_prefix_models`: preserve C10a `_active_revision_rows`/`_active_team_rows` and C10b origin pace/team filtering, but compute C11 content identity and use our cache key; ignore/remove `cache_scope` id tuple in C10a `replay_cases_report`; propagate `fitIdentity`/`cacheStatus`/`fitAvailability` block provenance. Keep per-call block memo.
   - `calibration.fit_release`: in C10a's rewritten version compute `released_fit_identity(histories, team_history, scoring, through, role_events=..., pace_by_game=..., production=..., fit_information_cutoff=cutoff_meta["value"], fit_cutoff_source=cutoff_meta["source"], label_source=label_source, opportunities=opportunities, model_version=model_version, fit_config=..., manifest_identity=...)` and attach to result/`replayProvenance`/`fitMetadata`/diagnostics.
   - `calibration_origin._block_models_at` / `fit_release_origin` (C10b): adopt C11 identity helper or include required versions/config/scope/opportunity digest, expose `fitIdentity`/availability/cutoff diagnostics, and preserve retrospective labelling.
   - `profile_cache` identity remains C18-owned; pass C08 `injuryProvenance.revisionDigest`, C17 `selectedEventVersionDigest`, C18 validated rows/source digests and C24 scope through consumed evidence so C11 keys bind them.
2. Re-run C11 focused tests, C10a/C10b/C08/C17/C18/C24/C12 tests, targeted `test_replay_origin`/`test_form_replay`/`test_final_coverage`, then the full suite on the merged tree; verify baseline/main DB hashes and defaults/inactive constraints remain.
3. Retain shared contract/fixture/manifest hashes above; regenerate C07 live manifest/checksum verification after merge; keep real-evidence blockers separate from implementation completion and do not activate any candidate.
