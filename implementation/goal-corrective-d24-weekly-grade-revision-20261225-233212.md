# D24 — Resolve and verify exact persisted weekly grade revisions

**Assignment:** D24 (corrective goal D; [dispatch brief](goal-corrective-d-dispatch-brief-20261225-181422.md), [roadmap](../plan/next-model-improvements.md#d24--resolve-and-verify-exact-persisted-weekly-grade-revisions)).
**Status:** implementation complete in isolated track; no main source/plan edits; no candidate activation.
**Baseline:** `fantasy_projections/subagent_work/fantasy-projections-baseline-goal-corrective-d-20261225-181422`, run stamp `20261225-181422`, source tree SHA-256 `06697e766a6374be93e3655c5ffb99e4ddad8584ca7fd5cb6f9cc7c8a43f36dd`, plan SHA-256 `6cc08c85175fe881e3dec80a80f9b50f1386d06a0ad0868242137db95885d178`; main DB SHA-256 `f548e75e8bcf843764383670bcb01f878059915d5e4576bc40f0d13901cf01b3` (unchanged after run).
**Track:** `fantasy_projections/subagent_work/fantasy-projections-track-goal-corrective-d24-20261225-181422`.
**Focused patch:** `implementation/goal-corrective-d24-patch-20261225-233212.diff` (SHA-256 `6953c7a6ca598215898fb4c532ba434daaebe1a9251114b8a73ece7efc0e42ec`; 2 changed files: `fantasy_projections/weekly_gate.py` modified, `fantasy_projections/test_d24_weekly_grade_revision.py` added).
**Contract version:** `weekly-grade-result-revision-1` (`weekly_gate.GRADE_RESULT_REVISION_CONTRACT_VERSION`, additive to `weekly-lockin-source-resolver-1`).

## 1. Scope and defect fixed

Before D24, `weekly_gate._resolve_grade` compared declared `gradeRevision`/`gradeRevisionId` only with a fresh `lock_in._compute_finalization` payload at the grade cutoff. That fresh payload has no persisted `resultRevision`, so a valid saved revision 1 was accepted when the event omitted a reference but rejected (`grade_revision_number_mismatch`) when the event supplied the correct explicit `gradeRevision: 1`. The persisted-result consistency check also read `stored.get("payload")` on the outer row wrapper from `_result_rows` (the decoded payload lives under `stored["values"]["payload"]`), so a stored result payload carrying contradictory `historicalReplay`/`authoritativeCurrent`/`supersededByLaterResult` flags was accepted.

Implemented:

- `weekly_gate._resolve_grade` now resolves any declared result revision number (`gradeRevision`) and identity (`gradeRevisionId`/`resultRevisionId`) against the canonical Lock-In result history for the same decision via `lock_in._result_history` (`_result_sort_key` ordering: finalization cutoff, result revision ordinal, recordedAt), matched by `recordedAt` to the exact decoded retained row from `_result_rows` for its row hash.
- A fresh computation at the declared adjudication (grade) cutoff is compared with the resolved stored row (`lock_in._results_equivalent`, game-set checks). Without an explicit reference, the authoritative cutoff-visible result is auto-resolved and bound; if no persisted result is cutoff-visible, fresh recomputation remains a labelled diagnostic/reconstruction path with `resultRevision: null` and no invented persisted number.
- The exact visible matching row is bound by `resultRowSha256`, `resultPayloadSha256`, `resultIdentity`, `resultRevision`, `resultRecordedAt` and `resultFinalizationCutoff` in `canonicalBinding.grade`, `gradingEvidence`, event result fields and `sourceRowHashes` (`gradeResultRevision:<decisionId>:<revision>` or `gradeResult:<decisionId>:<recordedAt>` when the row has no revision number; `latestResult:<decisionId>` now uses canonical latest history row).
- Explicit blockers: `grade_result_revision_unknown`, `grade_result_revision_out_of_time` (result finalization cutoff after the declared grade cutoff), `grade_result_recorded_after_cutoff` (future-recorded result execution after the declared grade cutoff), `grade_result_revision_superseded_at_cutoff` (a later cutoff-visible revision, including same-cutoff corrections, is authoritative at the cutoff), `grade_result_contradictory` (fresh computation at cutoff disagrees with stored payload), `grade_result_game_set_mismatch` (stored row game set differs from decision/fresh game set), `grade_result_revision_reference_conflict` (declared number and identity disagree), `invalid_declared_grade_revision_number`, plus preserved `grade_revision_mismatch`/`grade_revision_number_mismatch` compatibility codes and `inconsistent_historical_replay_response_labels`.
- The consistency check now examines the decoded result payload from each retained row (`_result_rows` `values.payload`) and validates present `historicalReplay`/`authoritativeCurrent`/`supersededByLaterResult` labels against canonical global current authority (last row in full history), while cutoff visibility/authority is computed separately from `finalizationCutoff <= gradeCutoff` and canonical order. A row globally superseded by a later-cutoff correction still passes at the earlier cutoff; it is rejected only when superseded by a row visible at that cutoff. Resolvers remain read-only and non-mutating; synthetic/structural resolutions remain diagnostic-only and real evidence requirements are unchanged.

### Reproduction probe (before/after)

Synthetic probe run with the pinned Python from `/tmp/opencode` (baseline) and the track root (after): C04's `make_fixture`, `lock_in.finalize` with `_utc_now_iso` frozen to `GRADE_CUTOFF` (`2026-12-14T12:00:00+00:00`), refreshed frozen-store SHA-256, then `weekly_gate.resolve_reference_manifest` for (a) no result reference, (b) `events[0].gradeRevision = 1`, and (c) stored payload mutated with only the three audit flags set true.

Command pattern:

```bash
cd /tmp/opencode   # baseline run; track root for after run
OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 \
NUMEXPR_NUM_THREADS=2 PYTHONDONTWRITEBYTECODE=1 \
PYTHONPATH=<baseline-or-track-root> \
/home/aether/Documents/fantasy/fantasy-projections/fantasy_projections/.venv/bin/python \
  /tmp/opencode/d24-probe.py
```

Probe body (synthetic contract-only):

```python
from pathlib import Path
import copy, json, sqlite3, tempfile
from fantasy_projections import lock_in, weekly_gate as wg
from fantasy_projections.service import connect
from fantasy_projections.test_c04_weekly_gate_binding import (
    GRADE_CUTOFF, _refresh_fixture, make_fixture)

tmp = Path(tempfile.mkdtemp(dir="/tmp/opencode", prefix="d24-probe-"))
fixture = make_fixture(tmp)
db = connect(fixture["dbPath"])
decision_id = fixture["primaryDecision"]["decisionId"]
original_now = lock_in._utc_now_iso
lock_in._utc_now_iso = lambda: GRADE_CUTOFF
try:
    out = lock_in.finalize(db, decision_id, now=GRADE_CUTOFF)
finally:
    lock_in._utc_now_iso = original_now
db.commit()
row = db.execute("SELECT result_revision, recorded_at, finalization_cutoff "
                 "FROM lock_in_decision_results WHERE decision_id=?",
                 (decision_id,)).fetchone()
print("FINALIZE", json.dumps({k: out.get(k) for k in (
    "resultRevision", "resultIdentity", "finalizationCutoff",
    "recordedAt", "authoritativeCurrent", "resultOrder")}, sort_keys=True))
print("ROW", tuple(row))
db.close()
_refresh_fixture(fixture)

def reasons(res):
    return [r for item in res.get("rejected", [])
            for r in item.get("reasons", [])]

res = wg.resolve_reference_manifest(
    fixture["manifest"], evidence_kind="synthetic_fixture", base_dir=tmp)
print("NO_REF usable=%d reasons=%s" % (res["usableEvents"], reasons(res)))
manifest = copy.deepcopy(fixture["manifest"])
manifest["events"][0]["gradeRevision"] = 1
res = wg.resolve_reference_manifest(
    manifest, evidence_kind="synthetic_fixture", base_dir=tmp)
print("REV1 usable=%d reasons=%s" % (res["usableEvents"], reasons(res)))
conn = sqlite3.connect(fixture["dbPath"])
stored = conn.execute("SELECT payload FROM lock_in_decision_results "
                      "WHERE decision_id=?", (decision_id,)).fetchone()[0]
payload = json.loads(stored)
payload.update({"historicalReplay": True, "authoritativeCurrent": True,
                "supersededByLaterResult": True})
conn.execute("UPDATE lock_in_decision_results SET payload=? WHERE decision_id=?",
             (json.dumps(payload), decision_id))
conn.commit(); conn.close()
_refresh_fixture(fixture)
res = wg.resolve_reference_manifest(
    fixture["manifest"], evidence_kind="synthetic_fixture", base_dir=tmp)
print("STORED_FLAGS usable=%d reasons=%s" % (res["usableEvents"], reasons(res)))
```

Before (baseline):

```
FINALIZE {"authoritativeCurrent": true, "finalizationCutoff": "2026-12-14T12:00:00.000000+00:00", "recordedAt": "2026-12-14T12:00:00.000000+00:00", "resultIdentity": "b07-result-idempotency-1:8d704be0d2595e576fff46d7b436482b6b04215ce77dd746c95db2164cd57449", "resultOrder": 0, "resultRevision": 1}
ROW (1, '2026-12-14T12:00:00.000000+00:00', '2026-12-14T12:00:00.000000+00:00')
NO_REF usable=1 reasons=[]
REV1 usable=0 reasons=['grade_revision_number_mismatch']
STORED_FLAGS usable=1 reasons=[]
```

After (track):

```
FINALIZE {"authoritativeCurrent": true, "finalizationCutoff": "2026-12-14T12:00:00.000000+00:00", "recordedAt": "2026-12-14T12:00:00.000000+00:00", "resultIdentity": "b07-result-idempotency-1:8d704be0d2595e576fff46d7b436482b6b04215ce77dd746c95db2164cd57449", "resultOrder": 0, "resultRevision": 1}
ROW (1, '2026-12-14T12:00:00.000000+00:00', '2026-12-14T12:00:00.000000+00:00')
NO_REF usable=1 reasons=[]
REV1 usable=1 reasons=[]
STORED_FLAGS usable=0 reasons=['inconsistent_historical_replay_response_labels']
```

Observed vs expected: baseline accepted the persisted revision without a reference yet rejected the correct explicit `gradeRevision=1` and ignored forged stored labels; after the fix both no-reference and explicit `gradeRevision=1` resolve and bind the exact persisted revision 1 row/hash, and forged contradictory stored labels are rejected with `inconsistent_historical_replay_response_labels`.

## 2. Changed files

| Path | Change |
| --- | --- |
| `fantasy_projections/weekly_gate.py` | D24 canonical grade result revision resolution and binding: `GRADE_RESULT_REVISION_CONTRACT_VERSION`, label keys/row-hash prefix constants; `_normalize_result_revision_number`, `_result_identity_match_candidates`, `_results_equivalent`, `_intrinsic_result_label_blockers`, `_stored_result_label_blockers`, `_fallback_result_view`, `_canonical_result_history_rows`; revised `_resolve_grade` reference resolution/classification/fresh comparison; extended `_resolve_event_reference` row-hash binding and `gradingEvidence`/event/`canonicalBinding.grade` additive metadata. |
| `fantasy_projections/test_d24_weekly_grade_revision.py` | New 9-test focused synthetic regression module covering saved revision 1 resolution (with/without reference, identity forms), structural diagnostic evaluation, unknown/wrong/invalid references, unpersisted reconstruction, legacy row without revision number, future-recorded/out-of-time results, cutoff visibility vs current authority, same-cutoff corrections, differing game set, contradictory payload, forged stored labels (including valid replay labels), reference conflicts, declared row-hash binding, CLI entry point and non-mutating behavior. |

No fixture files were changed. No main source, plan, shared `/tmp` artifact, DB, backup or other-track files were written; only this report and the focused patch were added under main `implementation/`.

## 3. Implementation contract

- **Version:** `weekly-grade-result-revision-1` (`weekly_gate.GRADE_RESULT_REVISION_CONTRACT_VERSION`); existing `weekly-lockin-source-resolver-1`, summary binding, canonical event-set hash shape and `validate_weekly_gate_summary` required fields are preserved (additive fields only).
- **Resolution inputs:** `event.gradeRevision` (integer result revision number), `event.gradeRevisionId` or `event.resultRevisionId` (full `b07-result-idempotency-1:<digest>` identity, digest suffix, or numeric revision string compatibility), optional event `gradeCutoff`/manifest `gradeCutoff` (declared adjudication cutoff).
- **Canonical history:** consumed from `lock_in._result_history` (B07/C06 ordering by `_result_sort_key`, `resultRevision` from column or payload, `finalizationCutoff`, `recordedAt`, global `authoritativeCurrent`/`supersededByLaterResult`), decoded row payload and exact `rowSha256` from `weekly_gate._result_rows` matched by `recordedAt`. Cutoff visibility: `finalizationCutoff <= gradeCutoff`; cutoff authority: last cutoff-visible row in canonical order; contemporaneous recording requires `recordedAt <= gradeCutoff`. No writes/mutations are performed by resolution.
- **Match semantics:** revision number matches stored `resultRevision`; identity matches stored `resultIdentity`/digest suffix/numeric revision; both supplied must select the same row. If no stored rows exist: an explicit identity matching the fresh computation identity is accepted as `resultPersistence="unpersisted_recomputation"` with `resultRevision=null`; an explicit number is `grade_result_revision_unknown` + `grade_revision_number_mismatch`.
- **Result metadata (additive):** in `grade`/`canonicalBinding.grade`/`gradingEvidence`/event: `resultRevisionContractVersion`, `resultPersistence` (`persisted_result_row` or `unpersisted_recomputation`), `resultRevisionStatus` (`visible_authoritative_at_cutoff`, `reconstruction_no_visible_persisted_result`, `reconstruction_no_cutoff_visible_result`, `reconstruction_declared_identity_matched_fresh`, or `rejected_result_revision`), `resultRevisionBasis` (`authoritative_visible_result_at_cutoff`, `revision_number`, `result_identity`, `revision_number_and_identity`, `fresh_recomputation_identity`), `resultRowSha256`, `resultPayloadSha256`, `resultRecordedAt`, `resultFinalizationCutoff`; existing `resultIdentity`, `resultRevision`, `payloadSha256`, `finalizationCutoff` keep their prior meanings (`payloadSha256` remains the fresh computed canonical grade payload hash; `resultRevision` is `null` when unpersisted/legacy row has no persisted number).
- **Row hash binding:** `sourceRowHashes["gradeResultRevision:<decisionId>:<revision>"]` (or `sourceRowHashes["gradeResult:<decisionId>:<recordedAt>"]` when no persisted revision number exists) = exact retained row SHA-256; `latestResult:<decisionId>` = canonical latest history row SHA-256; also embedded in `canonicalBinding.grade`/`gradingEvidence` and resolution `binding.sourceRowHashes` for declared `sourceStore.rowHashes` verification.
- **Blockers:** `grade_result_revision_unknown`, `grade_result_revision_out_of_time`, `grade_result_recorded_after_cutoff`, `grade_result_revision_superseded_at_cutoff`, `grade_result_contradictory`, `grade_result_game_set_mismatch`, `grade_result_revision_reference_conflict`, `invalid_declared_grade_revision_number`, `inconsistent_historical_replay_response_labels`; preserved `grade_revision_mismatch`/`grade_revision_number_mismatch` for compatibility. Stored labels are checked on the decoded retained payload: `historicalReplay=true` with `authoritativeCurrent=true`, `authoritativeCurrent=true` with `supersededByLaterResult=true`, labels disagreeing with canonical global current authority, or `historicalReplay=true` on globally current authority are contradictory. Labels are not required on normal stored rows; absent flags pass.
- **Missing/legacy behaviour:** no stored results → diagnostic reconstruction with no invented revision number; stored row without revision number → `resultRevision=null`, hash bound by recordedAt; out-of-time rows are not visible at earlier cutoff (explicit reference rejected, auto resolution reconstructs); future-recorded cutoff-visible rows are rejected explicitly; real evidence still requires C03/C05/C09 and frozen-store verification and synthetic fixtures remain diagnostic-only.
- **Schema/migrations:** none added or changed; existing `lock_in_decision_results` columns/rows are read read-only. No candidate/model/scoring version change.

## 4. Verification commands and results

All commands from the track root with pinned Python `/home/aether/Documents/fantasy/fantasy-projections/fantasy_projections/.venv/bin/python` and `OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 NUMEXPR_NUM_THREADS=2 PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=.`:

- Static: `python -m py_compile fantasy_projections/*.py` → `PY_COMPILE_ALL_OK`.
- New focused module: `python -m unittest fantasy_projections.test_d24_weekly_grade_revision -v` → **Ran 9 tests, OK** (all pass).
- Closest existing modules (focused runs, not full suite):
  - `python -m unittest fantasy_projections.test_c04_weekly_gate_binding fantasy_projections.test_b07_finalization_idempotence fantasy_projections.test_c06_replay_response_order` → **Ran 31 tests, OK**.
  - `python -m unittest fantasy_projections.test_c05_decision_evidence_asof fantasy_projections.test_c09_final_completion fantasy_projections.test_finalization_asof` → **Ran 34 tests, OK**.
  - `python -m unittest fantasy_projections.test_lock_in_evidence` → **Ran 26 tests, OK**.
  - `python -m unittest fantasy_projections.test_ml_ensemble_a10b` → **Ran 11 tests, OK**.
  - `python -m unittest fantasy_projections.test_ml_ensemble_evidence` → **Ran 32 tests, OK**.
  - Why: C04 owns weekly reference resolution/evaluation summary, C05/C06/B07 own decision/evidence/result history/cutoff/idempotency contracts, C09/finalization own grading completion, `test_lock_in_evidence` covers Lock-In evidence/storage, A10b/ensemble evidence are the downstream weekly gate consumers.
- Probe before/after: exact output in §1 (baseline `REV1 usable=0 grade_revision_number_mismatch`, `STORED_FLAGS usable=1`; track `REV1 usable=1`, `STORED_FLAGS usable=0 inconsistent_historical_replay_response_labels`).
- Patch verification: `git apply --check implementation/goal-corrective-d24-patch-20261225-233212.diff` on a fresh baseline copy (`/tmp/opencode/d24-applycheck`) printed nothing and exited 0; `git apply` then `diff -r <track> /tmp/opencode/d24-applycheck` matched after removing the scratch baseline `__pycache__`.
- Integrity: main DB SHA-256 `f548e75e8bcf843764383670bcb01f878059915d5e4576bc40f0d13901cf01b3` and plan SHA-256 `6cc08c85175fe881e3dec80a80f9b50f1386d06a0ad0868242137db95885d178` unchanged from baseline manifest; patch SHA-256 recorded above.

## 5. Regression coverage

`fantasy_projections/test_d24_weekly_grade_revision.py` (9 tests) maps to the D24 checklist:

- Valid saved revision 1 accepted without reference (auto-bound authoritative cutoff-visible row) and with explicit `gradeRevision: 1`, full identity, digest suffix, `resultRevisionId`, and combined number+identity; exact correct visible reference passes structural diagnostic fixture and binds recordedAt/finalizationCutoff/row hash/sourceRowHashes.
- Unpersisted recomputation documented diagnostic path: `resultRevision=null`, `resultPersistence="unpersisted_recomputation"`, reconstruction status, no invented number and no row-hash key; explicit identity matching fresh identity accepted; explicit number or unknown identity rejected (`grade_result_revision_unknown`, `grade_revision_number_mismatch`, `grade_revision_mismatch`); invalid non-integer/boolean numbers rejected.
- Legacy stored row with `result_revision` NULL / payload revision removed: auto resolution binds row hash without inventing a revision number (`resultRevision=null`), explicit number unknown, identity reference pass.
- Future-recorded result (`recordedAt > gradeCutoff`, cutoff-visible) rejected `grade_result_recorded_after_cutoff` for auto and explicit paths; out-of-time result (`finalizationCutoff > gradeCutoff`) rejected `grade_result_revision_out_of_time` explicitly, while auto path at earlier cutoff uses unpersisted reconstruction with no revision number.
- Visibility vs current authority: older revision globally superseded by a later-cutoff revision still passes at the earlier cutoff with exact row hash, while later cutoff selects revision 2 and rejects revision 1 as `grade_result_revision_superseded_at_cutoff`.
- Same-cutoff correction: revision 2 with equal `finalizationCutoff` and higher canonical revision ordinal supersedes revision 1; explicit/identity reference to revision 1 rejected `grade_result_revision_superseded_at_cutoff`; revision 2 and auto resolution pass with corrected outcome and bound revision 2 row hash.
- Differing game set in stored row (`selectedGameIds`/`eligibleGameIds`/`games` mismatch) rejected `grade_result_game_set_mismatch`; altered stored outcome payload rejected `grade_result_contradictory`.
- Forged contradictory stored flags (all three audit flags; historicalReplay+authoritativeCurrent; authoritativeCurrent+supersededByLaterResult; forged `authoritativeCurrent=true` on a globally superseded row) rejected `inconsistent_historical_replay_response_labels` from the decoded retained payload; valid superseded replay labels (`historicalReplay=true`, `authoritativeCurrent=false`, `supersededByLaterResult=true`) pass; caller `storedResultView` forged flags remain rejected.
- Reference conflict (number and identity selecting different rows, unknown number with valid identity) rejected `grade_result_revision_reference_conflict`; declared `sourceStore.rowHashes` for `gradeResultRevision:<decisionId>:1` and `gradePayload:<decisionId>` verify, and tampering rejects `source_row_hash_mismatch:<key>`.
- Public CLI integration (`weekly_gate.cli_command` and `python -m fantasy_projections ml weekly-lockin-evaluate --input ... --evidence-kind synthetic_fixture --output ...`) resolves persisted revision 1 and reports diagnostic-only pass; accepted and rejected resolutions leave DB file hash, result row count and audit row count unchanged (non-mutating/read-only); synthetic fixture never grants `fullEvidencePass`/`realEvidenceBound`/`authoritativeEligible`/`activationAllowed`.

## 6. Limitations, handoff and merge instructions

- **Dependencies / ordering:** D24 consumes the existing C05/C06/B07 Lock-In result-history contract in the baseline (`lock_in._result_history`, `_result_sort_key`, `_results_equivalent`, exact cutoff visibility semantics) and does not assume any other D assignment's code. Per the roadmap, integrate D24 **before D04b/c final weekly release checks**, after/alongside D12/D16 visibility changes and with C05/C06 result history; verify D24 against the integrated final/grade resolver. D12/D16 and D04b/c are not present in this track, so their contract interaction was verified only against the baseline C05/C06 resolver and synthetic fixtures.
- **Shared-file collisions:** `weekly_gate.py` is shared with D04b/c (weekly release verdict/resolution/summary validation) and possibly D12/D16/D20 weekly consumers. D24's hunks: top constants (`GRADE_RESULT_REVISION_CONTRACT_VERSION`, `GRADE_RESULT_LABEL_KEYS`, `GRADE_RESULT_ROW_HASH_PREFIX`), new helpers inserted before `_resolve_grade`, replacement inside `_resolve_grade` (grade reference resolution/binding), and additive fields/hash binding in `_resolve_event_reference` (`gradingEvidence`, event fields, `canonicalBinding.grade`, `sourceRowHashes`). Recommended merge order: apply D24's function-local hunks after reconciling same-function edits in `_resolve_grade`/`_resolve_event_reference`, then integrate D04b/c's evaluator/summary checks; preserve additive fields and rerun producer/consumer tests.
- **Coordinator checks to rerun after merging:** `test_d24_weekly_grade_revision`, `test_c04_weekly_gate_binding`, `test_b07_finalization_idempotence`, `test_c06_replay_response_order`, `test_c05_decision_evidence_asof`, `test_c09_final_completion`, `test_finalization_asof`, `test_lock_in_evidence`, `test_ml_ensemble_a10b`, `test_ml_ensemble_evidence`, plus D04b/c and D12/D16 integration tests and a restored-DB read-only probe.
- **Portable reproduction from integrated source:** from the integrated root with the same environment: `PYTHONPATH=. /home/aether/Documents/fantasy/fantasy-projections/fantasy_projections/.venv/bin/python -m unittest fantasy_projections.test_d24_weekly_grade_revision -v` (9 tests; covers exact persisted revision 1, classifications, CLI, non-mutation). The synthetic probe in §1 can be run from `/tmp/opencode` against the integrated root for the before/after `NO_REF`/`REV1`/`STORED_FLAGS` lines.
- **Unresolved limitation / missing real data:** main DB has zero saved Lock-In decisions/results (and no real frozen weekly reference manifests), so no genuine persisted revision was available for real-data verification. All D24 verification is synthetic contract-only; real weekly release evidence remains blocked on genuine independent Lock-In decisions/results and reviewer-owned evidence acquisition. No candidate activation or model/scoring change occurred. D12/D16 delayed-publication/visibility integration must be checked by the coordinator once those tracks merge.
- **Cleanup:** temporary probe script/DBs (`/tmp/opencode/d24-probe*`), apply-check copy (`/tmp/opencode/d24-applycheck`) and track `__pycache__` were removed; track contains only `weekly_gate.py` modification and the new test module beyond the baseline; only this report and the patch were written in main `implementation/`; no main source, plan, DB, backup, frozen baseline or other-track edits were made.
