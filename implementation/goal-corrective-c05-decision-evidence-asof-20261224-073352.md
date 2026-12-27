# C05 — Resolve decision evidence and existence at the historical cutoff

**Assignment:** C05 (second post-merge corrective goal; audit B06/B07 residual as-of decision evidence finding)  
**Date (UTC):** 2026-12-24T07:33:52Z (`20261224-073352`)  
**Track (write):** `fantasy_projections/subagent_work/fantasy-projections-track-goal-corrective-c05-20261223-180348`  
**Baseline (read-only):** `fantasy_projections/subagent_work/fantasy-projections-baseline-goal-corrective-c-20261223-180348`  
**Shared contract/fixture root:** `fantasy_projections/subagent_work/fantasy-projections-goal-corrective-c-shared-20261223-180348`  
**Focused patch:** `implementation/goal-corrective-c05-patch-20261224-073352.diff` (SHA-256 `91b859f22c0d35d724490af98b4eb40c02a72dd6b4272ba0ce64138ad14c18bd`, 3,266 lines / 161,422 bytes)  
**Status:** implementation and synthetic contract tests complete; real independently verified decision evidence remains unavailable (`INDEPENDENT_SOURCE_UNAVAILABLE`) and no candidate is activated. Main source/plan/shared existing files were not edited. The patch is a delta over the C03-integrated slice (dependency patch `implementation/goal-corrective-c03-patch-20261223-204327.diff`, SHA-256 `3bca30e14d7d60a1f61a2076707071a1e95fd49b3375a24a4aefab68e525cca3`); apply C03 then C05.

## Scope

C05 fixes the high-severity historical as-of decision evidence defect where attaching later evidence rewrote earlier list/grade reads. Implemented a shared canonical cutoff-aware decision/evidence resolver and threaded it through `list_decisions(as_of=...)`, `grade_as_of`, historical `finalize`, result evidence/dedup selection, `prospective_sample` and `form_replay` historical replay consumers.

Key behavior:

1. **Decision existence uses local `recordedAt` availability.** With `as_of` before a decision was recorded, general listing hides it; direct `decision_id` lookup returns no decision plus explicit `historicalUnavailable` (`DECISION_NOT_RECORDED_AT_CUTOFF`); `resolve_decision_state` reports unavailable with no later timestamps/details; `grade_as_of`/`finalize(now=...)` raise `HistoricalDecisionUnavailable` (`DECISION_NOT_RECORDED_AT_CUTOFF`, or `DECISION_RECORDED_AT_UNKNOWN` for unknown local timing). Cutoff before claimed `decisionAt` still raises `FINALIZATION_BEFORE_DECISION`; snapshot expiry still raises `ForecastRevisionExpired`.
2. **Evidence revision selection is cutoff-aware and inclusive at exact UTC boundaries.** Revisions are visible only when persisted at/before `asOf`, payload attachment time is at/before `asOf`, and linked source records were imported by `asOf` (and verified/not expired for authority). Canonical UTC comparison handles `Z`/`+00:00`/offset spellings; among visible revisions the highest append-only revision wins with stable ordering. Unknown persisted-time rows are flagged uncertain and never authoritative; missing old revision rows never fall back to a later revision (explicit legacy/unavailable state). Old snapshots fail explicitly without a latest-evidence fallback.
3. **Historical classification is preserved separately from current safety.** `historicalClassification` retains the selected revision's recorded class/timing/verification/authority metadata (including preserved pre-C03 migration revision 1). `currentSafety` applies C03 current v3 non-fixture independent proof plus cutoff import/verification/retention eligibility; archived unsupported authority is excluded (`CURRENT_SAFETY_DOWNGRADED` + C03 blockers) while history/audit remain visible. `retrospectiveValidation` reports actual later import/verification/attachment timestamps separately from source-event/claimed time and never backdates them.
4. **Prospective summaries cannot be undone by latest reads.** `prospective_sample` threads `as_of` through linked-record status and decision evaluation; decisions recorded after cutoff are excluded; archived authority, future/expired records and unknown timing are blocked; `form_replay.prospective_report(db, now=...)` uses the same cutoff.
5. **Result cutoff vs execution time.** `list_decisions(as_of)` keeps actual result `recordedAt`/`executedAt`, labels `resultRecordedAt`, `resultRecordedAtCanonical`, `actualExecutionTime`, `storedAfterRequestedAsOf`, `reconstructedStoredLater`, uses cutoff-selected `decisionEvidence` instead of overlaying latest evidence, and `grade_as_of` separates `storedResultRecordedAt` from `storedResultFinalizationCutoff`. Result identity/dedup uses the cutoff-selected evidence and visible history count, so repeating an old grade after a later attachment appends no new grade; new evidence can change current metadata/eligibility without changing previously saved score. No-cutoff API keeps the latest view and existing keys (additive fields only).

Preserved constraints: strict Lock-In `FPTS > scoreToBeat`, official Doubtful/Out zero, Sleeper bonuses, refresh-on-request, pruning off by default, raw play-by-play temp-only, no auto-fit, inactive candidates, default `quarter-role-closing-6`; no activation, winner selection or real gate claim.

## Baseline hashes and reproduction before/after

- Baseline `BASELINE.json` SHA-256: `879c156bfafc122edc8ee0c9784ab0034d8c2c4bebced3009f99bb2388193522`
- Baseline `MANIFEST.sha256` SHA-256: `0d295938a104956e41ee19c0c7dc0aa06992875be6cfeb6d9cd0e7118bc28f05`
- Baseline DB `data/player-projections.sqlite3` SHA-256: `0b3f8b7a8205bc03312904da81fcfafc675606450a8d447ca5ff39330f621987` (unchanged; rechecked after work)
- Baseline key source hashes: `lock_in.py bdd02d175df1530a381a440ede0ca7ba8d38a5ce7e33a706b66b7654fe3badf1`, `prospective_sample.py 1eafb5f76b694b44fec55ffa539a71e070ea58e7dc3abdb82dcd9f64931bc045`, `form_replay.py 12448330ce58351593373fd202a92041fd4e43b2999fc943fde5ef4ac9f4d267`; C03-integrated dependency hashes are recorded in the manifest.

### Audit reproduction (before: baseline; after: C03+C05 track)

Exactly as in the brief/audit: temporary standard snapshot; record decision at `2026-12-20T12:00:00+00:00` (decisionAt `2026-12-10T12:00:00+00:00`); read `list_decisions` and `grade_as_of` at `2026-12-20T12:03:00+00:00`; import evidence at `12:05`, attach at `12:10`; repeat the same `12:03` reads; check current no-cutoff view. Baseline probe command:

```bash
PYTHONPATH=. PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 NUMEXPR_NUM_THREADS=2 \
  fantasy_projections/.venv/bin/python /tmp/opencode/c05_probe.py
```

**Baseline before attach:** list `evidenceClass=retrospective_local`, revision `1`, count `1`; grade `retrospective_local`, revision `1`; odds sha256 `74f9c6388ffb4408ed1001a3eb2e397896c3539b85b7226c2468a784f033e296`.  
**Baseline after later attachment (bug):** at the same `12:03` cutoff both list and grade reported `independently_verified_contemporaneous`, revision `2`, count `2`; imported verified `true`; current revision `2`, `authoritativeProspectiveEligible=true`; odds unchanged (`74f9c638...`). Output log SHA-256 `8ac5c8416d413839b36f9e1e8dd17aa939246138c9a2bc12e17b805a348b97bf`.

**After C03+C05 (track fixture verification adapter):** at `12:03` before and after the `12:10` attachment both list and grade stay `retrospective_local`, revision `1`, count `1`, history `["retrospective_local"]`, `authoritativeVerified=false`, same odds; at exact attach `12:10` and later/current reads resolve revision `2` `independently_verified_contemporaneous` (fixture adapter diagnostic marker `C05_TEST_ONLY_FIXTURE_VERIFIER`, method `c05_fixture_verifier_adapter`; synthetic test-only, not real evidence); `12:03` remaining revision 1 after attachment verified in `test_c05_decision_evidence_asof`; historical summary at `12:03` reports 0 authoritative/authoritative-prospective decisions and provenance `retrospective_local=1`; current summary reports 1 authoritative and provenance `independently_verified_contemporaneous=1`. `retrospectiveValidation` retains source event `2026-12-10T12:00:00+00:00`, `verifiedAt/importedAt 2026-12-20T12:05:00+00:00`, `evidenceAttachedAt 2026-12-20T12:10:00+00:00`, `recordedAt 2026-12-20T12:00:00+00:00`, `verifiedLaterThanSourceEvent=true`, `verifiedLaterThanDecisionRecord=true`. Track probe output SHA-256 `8c0408c8e0ab1a6175288e9385d293a89e364475e82e5f48d83210dc941ce63d`.

Additional reproduced/verified cases in `test_c05_decision_evidence_asof` (14 tests): cutoff before record, exact record/attach boundaries, offset-equivalent cutoffs, C03 fabricated inline export/fixture-only never authority, import/attach eligibility with rewound attachment, later retrospective source recertification with earlier event timestamp, missing old revision no-later-synthesis, expired source record and missing linked record, same-timestamp ordering with equivalent UTC offsets, C03 v2 migration downgrade preserving historical metadata but excluding archived authority, repeated historical grade dedup after later attachment, unknown-timing legacy rows, old snapshot expiry without latest fallback, stored result cutoff vs actual execution labels, prospective summary/form_replay cutoff, read-only DB hash/count stability and CLI `list --as-of` / `grade-as-of --as-of` / current list paths.

## Changed files, functions, schema, migrations, API

### Code slice

- `fantasy_projections/lock_in.py`
  - Added `EVIDENCE_ASOF_CONTRACT_VERSION="c05-decision-evidence-asof-1"`, availability/blocker constants and `HistoricalDecisionUnavailable(DecisionEvidenceError)` (`DECISION_NOT_RECORDED_AT_CUTOFF`/`DECISION_RECORDED_AT_UNKNOWN`).
  - Added shared resolver helpers: `_optional_canonical_ts`, `_decision_recorded_status`, `_linked_evidence_ids_from_payload`, `_evidence_record_timing_status`, `_evidence_revision_cutoff_status`, `_decision_evidence_selection`, `_history_entry_from_info`, `_build_evidence_retrospective_validation`, `_current_linked_evidence_safety`, `resolve_decision_state`.
  - Made `_fetch_decision_evidence`, `_fetch_decision_evidence_history`, `_decision_with_evidence`, `_fetch_decision` cutoff-aware (`as_of`); added `evidenceAvailability`, timing uncertainty, `historicalClassification`, `currentSafety`, `retrospectiveValidation`, effective authority/prospective flags/blockers and historical visibility filtering.
  - `list_decisions(as_of=...)`: filters decisions by local `recordedAt`, resolves historical evidence per decision, exposes `historicalUnavailable`, filters evidence history, overrides stored-result `decisionEvidence` with cutoff-selected summary, labels reconstructed/execution times, annotates prospective sample with `as_of`.
  - `_compute_finalization`/`finalize`/`grade_as_of`: resolve raw decision at requested cutoff before snapshot/evidence payload/result identity; explicit historical unavailability; unchanged C06-owned ordering fields; `grade_as_of` still read-only; finalize `persist_replay` unchanged.
  - `_summary`: counts effective authority/prospective flags and downgraded source label state while preserving keys.
- `fantasy_projections/prospective_sample.py`
  - Added cutoff blockers to `SAMPLE_BLOCKERS`/`ERROR_OUTCOME_REASONS`; `_linked_evidence_record_status(..., as_of)` checks linked record import/verification/observation/retention availability at cutoff and returns cutoff blockers/expiry flags; `evaluate_decision_pre_outcome`, `analyze_decisions`, `annotate_decisions`, `summarize_decisions` accept `as_of`; decisions recorded after cutoff are excluded; archived authority/unknown timing cannot qualify; local self-reported decision behavior preserved.
- `fantasy_projections/form_replay.py`
  - `grade_decision` resolves stored decision/evidence at the same `now` cutoff via `lock_in.resolve_decision_state` (preserving `FINALIZATION_BEFORE_DECISION` for cutoff before claimed decisionAt and raising explicit cutoff unavailability); `prospective_report` threads `now` as `as_of` into `list_decisions` and `prospective_sample.analyze_decisions`.
- `fantasy_projections/__main__.py`
  - Updated `lock-in list/finalize/grade-as-of --as-of` help documenting local decision/evidence availability cutoff, explicit unavailability, reconstructed result labels and no-later-revision synthesis.
- `fantasy_projections/openapi.json`
  - Documented C05 resolver contract and additive fields (`evidenceAsOfContractVersion`, `evidenceAvailability`, `evidenceTimingUncertain`, `decisionTimingUncertain`, `evidenceAsOf`, `historicalClassification`, `currentSafety`, `retrospectiveValidation`) on `LockInDecisionEvidence`; valid JSON.
- Tests: new `fantasy_projections/test_c05_decision_evidence_asof.py` (14 tests). Existing tests updated for the new historical local-availability semantics: `test_finalization_asof.py`, `test_prospective_sample.py`, `test_form_replay.py`, `test_lock_in_evidence.py`, `test_projections.py`, `test_grading_consumers.py`, `test_game_set_coverage.py`, `test_exact_weekly_probability.py` (record fixture times now explicit/earlier than grading cutoffs; old future-evidence error test updated to explicit decision-unavailable plus historical rev1 visibility; prospective report before-record expectation updated to zero visible decisions). No assertions about scoring/defaults/activation weakened.

### Schema / migrations

No new C05 schema change or migration; C05 consumes C03 schema v4 (`lock-in-evidence-record-3`, `lock-in-evidence-verification-3`, append-only migration audit). Rehearsed `lock_in_migrations.migrate` twice on a temporary copy of the consistent baseline DB (`/tmp/opencode/c05-baseline-copy.sqlite3`, cleaned): schema `4` both times, `verificationContractVersion=lock-in-evidence-verification-3`, `migrationPolicy=append_only_conservative_downgrade`, all contract keys equal across runs, `integrity=ok`, `foreignKeyViolations=0`, baseline tables `74` → post `75` (new `lock_in_evidence_migration_audit` 0 rows), `lock_in_decisions=0`, `lock_in_evidence_records=0`, second counts stable; baseline original DB SHA-256 remained `0b3f8b7a...`. C03 migration behavior (original revision/audit preservation + conservative downgrade appended at actual migration time) verified in C05 historical test: pre-migration cutoff shows original class as metadata with effective authority false (`CURRENT_SAFETY_DOWNGRADED`, `NO_INDEPENDENT_CAPTURE_PROOF`), at/after migration selects appended `contemporaneous_local` revision, original/revision-2 rows unchanged and audit payload exact.

## Exact commands and results (pinned venv, threads=2)

Pinned Python: `fantasy_projections/.venv/bin/python` (Python 3.14.10); `OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2 NUMEXPR_NUM_THREADS=2 PYTHONDONTWRITEBYTECODE=1`.

1. **py_compile** (13 changed/new Python modules):
   ```
   python -m py_compile fantasy_projections/lock_in.py fantasy_projections/prospective_sample.py fantasy_projections/form_replay.py fantasy_projections/__main__.py fantasy_projections/test_c05_decision_evidence_asof.py fantasy_projections/test_finalization_asof.py fantasy_projections/test_prospective_sample.py fantasy_projections/test_form_replay.py fantasy_projections/test_lock_in_evidence.py fantasy_projections/test_projections.py fantasy_projections/test_grading_consumers.py fantasy_projections/test_game_set_coverage.py fantasy_projections/test_exact_weekly_probability.py
   ```
   Result: exit `0` (`py_compile_ok`; empty log SHA-256 `e3b0c442...`). OpenAPI/contract JSON validated with `json.load`.

2. **Targeted suite**:
   ```
   python -m unittest fantasy_projections.test_c05_decision_evidence_asof fantasy_projections.test_c03_source_verification fantasy_projections.test_lock_in_evidence fantasy_projections.test_prospective_sample fantasy_projections.test_finalization_asof fantasy_projections.test_b07_finalization_idempotence fantasy_projections.test_form_replay fantasy_projections.test_readiness fantasy_projections.test_ml_release_gates_b05 fantasy_projections.test_grading_consumers fantasy_projections.test_game_set_coverage fantasy_projections.test_exact_weekly_probability fantasy_projections.test_projections -q
   ```
   Result: `Ran 320 tests in 84.448s` — **OK** (log SHA-256 `5b3388e94c11ab96d81ff5e4fffa900dde05aef7ad6b325afd3b371367429cbc`).

3. **Full merged suite** (all 62 `fantasy_projections/test_*.py` modules, including C03/C05 tests):
   ```
   python -m unittest <all 62 test modules>   # log: /tmp/opencode/c05-full-suite.log
   ```
   Result: `Ran 1182 tests in 479.134s` — **OK (skipped=7)**, exit `0` (log SHA-256 `b3c9481d9b4d77cefb2a58d959fe5ff07ce590459a7979b975bb91543ae6c0c9`). The track `implementation/` copy was made writable (`chmod -R u+w`) to avoid unrelated read-only `copytree` failures in `test_ml_replay_runner`; source content unchanged.

4. **Baseline copy migration twice** on `/tmp/opencode/c05-baseline-copy.sqlite3` (then removed): result in Migration section; baseline DB SHA unchanged `0b3f8b7a8205bc03312904da81fcfafc675606450a8d447ca5ff39330f621987`.

5. **Patch validation**: `patch -p1 --dry-run` of `goal-corrective-c05-patch-20261224-073352.diff` on a fresh copy of the C03-integrated `fantasy_projections/` slice checked all 14 files cleanly. Shared manifest `.sha256` verified.

## Shared fixtures/contract/manifest and patch paths/hashes

Shared root: `fantasy_projections/subagent_work/fantasy-projections-goal-corrective-c-shared-20261223-180348/`

- `contract/c05-historical-asof-contract.json` SHA-256 `cba8ae55468ffc385d1817742da3e9d20e2af4a4691532caaf19d76f6bdb6e8a`
- `contract/c05-historical-asof-contract.md` SHA-256 `3bb408bb4596970efd9002f48c216b6b655004a1a9576abcc91710bb6924d36a`
- `fixtures/c05/c05-historical-asof-fixtures.json` SHA-256 `92919dda300dd5340c44ecf1cdac39f685df221996639a88acc610c878b22137` (explicit `syntheticOnly=true`, `notRealEvidence=true`, `notRealGates=true`; audit timeline, fabricated inline no-authority, missing old revision, expired source record, same-timestamp/UTC-offset cases; diagnostic test-only adapter marker `C05_TEST_ONLY_FIXTURE_VERIFIER`)
- `fixtures/c05/README.md` SHA-256 `26372b256cb98be99bc70b2e88c18270365efbdd90afb068376e42bb573372d0`
- `manifest/c05-historical-asof-manifest-20261224-073352.json` SHA-256 `1906021697ecea236282b5eabcfa31b2896f10ac2dee8e9ad76c3f45d325da42` (+ `.sha256` matching)
- Report: this file
- Patch: `implementation/goal-corrective-c05-patch-20261224-073352.diff` SHA-256 `91b859f22c0d35d724490af98b4eb40c02a72dd6b4272ba0ce64138ad14c18bd` (14 files: `__main__.py`, `form_replay.py`, `lock_in.py`, `openapi.json`, `prospective_sample.py`, new `test_c05_decision_evidence_asof.py`, and the eight updated existing test modules; excludes shared/report/artifacts/data/caches)

## Limitations and blockers

- **Real independent evidence unavailable (`INDEPENDENT_SOURCE_UNAVAILABLE`):** no Sleeper Lock-In decision-record endpoint, provider signature or independently captured real decision artifact exists in this environment; default C03 disposition remains `self_reported_unverified`. The C05 trusted verifier adapter is synthetic diagnostic-only and never counts toward real prospective samples, weekly gates or activation. Do not promote fixture outputs as real evidence or activate any candidate.
- C05 does not implement C04 weekly gate source binding or C06 response ordering; see handoff below. C06 owns `resultOrder`, `supersededByLaterResult`, `authoritativeCurrent` on newly persisted historical replay results (left unchanged by C05).
- No model/scoring/default/retention/refresh/raw-PBP changes; pruning remains off, refresh-on-request, strict Lock-In `>`, Doubtful/Out zero, bonuses preserved, inactive candidates/default model preserved.
- No main source/plan/shared existing files modified. Only required report/patch in main `implementation/` and unique C05 shared files were written.

## Integration and consumer handoff

- **C04:** use `lock_in.resolve_decision_state(db, decision_id, as_of=event_cutoff)` / `list_decisions(as_of=...)` / `grade_as_of(now=...)` for actual decision/evidence/grade binding at weekly event cutoffs. Count only `currentSafety.effectiveAuthoritativeVerified=true` / `authoritativeProspectiveEligible=true` with C03 current v3 non-fixture independent linked proof (structural/capture/digest/sourceRecordId/empty blockers); keep `historicalClassification` as metadata only; exclude fixture/synthetic/downgraded/expired/later-verified/future-imported records with explicit blockers; use `finalizationCutoff` vs actual `recordedAt` separately for stored vs reconstructed grades.
- **C06:** rebase ordering fix on C03+C05 `lock_in.finalize`/`grade_as_of`/`_result_dedup_response`. C05 changed evidence resolution before payload/identity construction and added historical as-of labels but did not touch C06-owned ordering fields. Preserve historical evidence selection, no later-revision leakage, result identity stability/dedup across later attachments, and read-only vs persisted historical replay labeling.
- **C09:** consume `fixtures/c09/c09_c05_asof_handshake.json` time contract: `asOf` is requested local/state cutoff; `recordedAt`/`executedAt`/`storedResultRecordedAt` remain actual execution times; B02/C09 `completion_check_at` eligibility remains authoritative at cutoff; historical `grade_as_of`/read-only `finalize` do not write; reconstructed results stored later are labelled. C09 helpers untouched.
- **Integration order:** apply C03 patch (schema v4/verification contract v3) then C05 patch on the same frozen baseline; reconcile shared `lock_in.py`/`prospective_sample.py`/`form_replay.py`/`openapi.json`/test hunks by function with C04/C06/C09; rerun C03+C05 targeted/full suites and migration twice on restored backups.

## Cleanup

Temporary `/tmp/opencode/c05-*` probe outputs, logs, baseline copy, patch scratch and dry-run apply copy are removed after final verification; only the isolated track (source/tests), shared unique C05 contract/fixture/manifest files, and main report/patch remain. Baseline/main/plan/other tracks/shared existing files were not modified.
