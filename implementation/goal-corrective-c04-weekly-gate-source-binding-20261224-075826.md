# C04 — Bind weekly Lock-In gate events to verified decisions, forecasts and grades

**Assignment:** C04 (second post-merge corrective goal), run stamp `20261223-180348`.  
**Report timestamp:** `20261224-075826` UTC.  
**Baseline:** `fantasy-projections-baseline-goal-corrective-c-20261223-180348`; baseline DB SHA-256 `0b3f8b7a8205bc03312904da81fcfafc675606450a8d447ca5ff39330f621987` (unchanged after all probes/tests); main raw DB SHA-256 `a5f342656247c9b13bef61624edf07a6d06453a551af69b5c4ab7b5f8128418e` (read-only probe unchanged).  
**Track:** `fantasy-projections-track-goal-corrective-c04-20261223-180348` (write scope + temp only; main/plan/baseline/other tracks/shared existing untouched except unique shared C04 files and this report/patch).  
**Contract:** `weekly-lockin-gate-source-binding-1`; manifest `weekly-lockin-evaluation-manifest-1`; candidate export `weekly-lockin-candidate-forecasts-1`; evaluation `weekly-lockin-canonical-evaluation-1`; summary binding `weekly-lockin-summary-binding-1`.

## 1. Scope and defect reproduced

The real weekly release gate accepted bare caller-authored event mappings as proof of independently verified Lock-In decisions, odds and final grades. `ml_ensemble_a10b.evaluate_weekly_lock_in_events(... evidence_kind="real")` returned `evaluated_passed`, `fullEvidencePass=True`, `verifiedProspectiveEvidence=True`, `verifiedProspectiveEvents=3`, `usableSavedEvents=3` from `test_ml_release_gates_b05._verified_weekly_events()` (fake provider IDs, digest `a*64`, non-NBA game IDs, arbitrary odds), and deleting every `deadline` produced the same pass.

**Before (baseline/track reproduction):**

```sh
cd fantasy_projections/subagent_work/fantasy-projections-track-goal-corrective-c04-20261223-180348
OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2 NUMEXPR_NUM_THREADS=2 \
PYTHONDONTWRITEBYTECODE=1 fantasy_projections/.venv/bin/python - <<'PY'
import copy, json
from fantasy_projections import ml_ensemble_a10b as a10b
from fantasy_projections.test_ml_release_gates_b05 import _verified_weekly_events
ev = _verified_weekly_events()
r = a10b.evaluate_weekly_lock_in_events(ev, evidence_kind='real')
print(json.dumps({k: r.get(k) for k in ('status','fullEvidencePass','verifiedProspectiveEvidence','verifiedProspectiveEvents','usableSavedEvents','passed','partial')}, sort_keys=True))
ev2 = copy.deepcopy(ev)
for e in ev2: e.pop('deadline', None)
r2 = a10b.evaluate_weekly_lock_in_events(ev2, evidence_kind='real')
print(json.dumps({k: r2.get(k) for k in ('status','fullEvidencePass','verifiedProspectiveEvidence','verifiedProspectiveEvents','usableSavedEvents','passed','partial')}, sort_keys=True))
PY
```

Observed before:

```json
{"fullEvidencePass": true, "partial": false, "passed": true, "status": "evaluated_passed", "usableSavedEvents": 3, "verifiedProspectiveEvents": 3, "verifiedProspectiveEvidence": true}
{"fullEvidencePass": true, "partial": false, "passed": true, "status": "evaluated_passed", "usableSavedEvents": 3, "verifiedProspectiveEvents": 3, "verifiedProspectiveEvidence": true}
```

**After (same probe):**

```json
{"fullEvidencePass": false, "partial": true, "passed": null, "realEvidenceBlocker": "weekly_reference_manifest_required", "status": "pending_unverifiable_saved_weekly_lock_in_events", "usableSavedEvents": 0, "verifiedProspectiveEvents": 0, "verifiedProspectiveEvidence": false}
{"fullEvidencePass": false, "partial": true, "passed": null, "realEvidenceBlocker": "weekly_reference_manifest_required", "status": "pending_unverifiable_saved_weekly_lock_in_events", "usableSavedEvents": 0, "verifiedProspectiveEvents": 0, "verifiedProspectiveEvidence": false}
```

Diagnostic arithmetic still evaluates (`evaluated_passed`, `passed=true`, `usableSavedEvents=3`) but explicitly reports `fullEvidencePass=false`, `verifiedProspectiveEvidence=false`, `realEvidenceBound=false`, `authoritativeEligible=false`, `activationAllowed=false`; the C02-marked fictional fixture raises `synthetic_real_evidence_conflict` in real mode (`synthetic/fixture` marker conflict).

## 2. Changes (own slice only)

New files:
- `fantasy_projections/weekly_gate.py` — canonical read-only weekly reference resolver, manifest/candidate-export/store validation, C02/C03/C05/C06/C09/C24 integration adapters, exact strict-beat derivation, canonical event builder/deduplication, summary binding and re-resolution validator, CLI handler (`weekly_gate.resolve_reference_manifest`, `evaluate_reference_manifest`, `validate_weekly_gate_summary`, `load_reference_manifest`, `cli_command`, `inspect_evidence` C02 delegation, `record_verified_independently`, etc.).
- `fantasy_projections/test_c04_weekly_gate_binding.py` — 14 targeted tests covering the C04 acceptance matrix on temporary synthetic source stores only.
- Shared files (unique C04 paths):
  - `contract/c04-weekly-gate-source-binding-contract.md`
  - `fixtures/c04/README.md`
  - `fixtures/c04/c04-weekly-gate-contract-fixture.json`
  - `manifest/c04-weekly-gate-source-binding-manifest-20261224-075826.json` (+ `.sha256`)

Modified files:
- `fantasy_projections/ml_ensemble_a10b.py`
  - Renamed legacy arithmetic evaluator to `_evaluate_weekly_lock_in_events_legacy`.
  - New `evaluate_weekly_lock_in_events` wrapper: C02 marker inspection before grading (real conflict raises `EnsembleEvidenceError`/C02 conflict), frozen tolerance/verification early checks, real raw event lists/mappings explicitly rejected as `pending_unverifiable_saved_weekly_lock_in_events` (`weekly_reference_manifest_required`), canonical reference manifests dispatched to `weekly_gate.evaluate_reference_manifest`, non-real/legacy arithmetic always forced non-authoritative (`fullEvidencePass=false`, `verifiedProspectiveEvidence=false`, `activationAllowed=false`).
  - `evaluate_candidate_a10b`: validates weekly summary binding via `weekly_gate.validate_weekly_gate_summary`; real gate cannot pass on diagnostic/non-real or unbound/forged summaries; added `weeklyGateSummaryValidation`.
  - `run_package_pipeline`: prefers `weeklyLockInReferences` / reference-manifest mapping, resolves relative paths from package/manifest base dir, keeps `weeklyLockInRequired` guard. `MANIFEST_OPTION_KEYS` adds `weeklyLockInReferences`.
- `fantasy_projections/ml_ensemble.py`
  - `evaluate_activation_candidate` validates weekly summary binding and treats non-real/diagnostic weekly summaries as partial/pending for real candidates.
  - Legacy `run_package_pipeline` consumes `weeklyLockInReferences` / reference manifest mapping and passes base dir.
  - `save_ensemble_metadata` / `load_ensemble_metadata` validate persisted `weeklyLockIn`/`gateReport.weeklyLockIn`/nested weekly summaries and reject forged/unbound full passes or `activationAllowed=true` without a valid real canonical summary binding.
- `fantasy_projections/__main__.py`
  - Normal CLI `ml weekly-lockin-evaluate --input <reference-manifest.json> [--evidence-kind ...] [--output ...]`; `ml ensemble-fit --weekly-lockin-references <path>`.
- `fantasy_projections/test_ml_release_gates_b05.py`
  - Updated false-positive tests: bare fictional events in real mode stay pending/partial with `weekly_reference_manifest_required`; diagnostic arithmetic retains strict/tie/field-contract checks while failing real eligibility/activation; forged/diagnostic weekly summaries cannot satisfy a real candidate gate.

Schema/API additions: no database schema migrations and no scoring/default changes. New versioned manifest/reference format is documented in the shared contract; existing bare package lists remain diagnostic-only. All candidate/decision/forecast/grade references must resolve from a frozen read-only SQLite source store (`mode=ro`, `PRAGMA query_only=ON`, file SHA-256 and optional exact row hashes) plus immutable candidate forecast export SHA-256.

### Implemented resolution semantics
- Real mode requires current C03 contracts (`lock-in-decision-evidence-3`, `lock-in-evidence-record-3`, `lock-in-evidence-verification-3`), linked non-fixture independently verified evidence with 64-hex artifact digest/sourceRecordId/captureId or providerProof, cutoff-visible import/verification/expiry, and evidence observed before relevant cutoff; v2 inline/retained, fixture-only, and migration-downgraded authority stay non-authoritative.
- C05 as-of: decision availability by `recordedAt <= cutoff`, highest append-only evidence revision with `recorded_at`/`evidenceAttachedAt <= cutoff`; cross-checks `lock_in.resolve_decision_state` when present (`decisionAvailable`, selected revision, `currentSafety` effective flags/blockers); later attachments do not rewrite earlier cutoffs.
- C09 grade: `_compute_finalization`/`grade_as_of` at declared grade cutoff; prefers C09 `completion_check_at` / `resolve_grading_evidence_at` when present; pending/completion-blocked/missing outcomes stay pending; verified DNPs reported separately as known nonappearances, never zero scores; missing outcomes never imputed as DNP; strict `>` tie loses; realized best derived from authoritative per-game FPTS at cutoff and verified against any supplied value.
- C06: rejects inconsistent `historicalReplay=true` + `authoritativeCurrent=true` + `supersededByLaterResult=true` stored/returned result labels and grade revision mismatches; canonical grade identity computed via `lock_in._result_identity`.
- C24: consumes scoped `EvidenceIndex.scoring_at` when available; period verification requires verified Sleeper matchup-week boundary metadata in snapshot calendar or scoped `schedule.boundary_revision_for_cutoff`; listed game tipoffs must fall inside the declared week boundary.
- Baseline/candidate forecasts: exact immutable snapshot revision and candidate export rows, same player/league/roster/season/week/games/tipoff/threshold/scoring weights/version, pre-tip issue time and fit cutoff strictly before decision origin; both probabilities derived from exact draws with `weekly.strict_beat_probability` (ties lose); supplied odds/probabilities/actuals are verification-only and mismatch rejects; missing comparable candidate forecast rows leave gate pending; candidate forecast/summary cannot replace derivation.
- C02 markers: `inspect_evidence` delegates to canonical `ml_evidence_kind` when integrated; explicit fixture markers in real mode raise conflict before grading; fixtures always non-authoritative.
- Dedup: exact duplicate decision references, complete decision groups (`groupKey`) and source record identities count once; duplicates reported in `deduplicated` and force real gate partial.

## 3. Verification commands and results

Pinned venv: `fantasy_projections/.venv/bin/python`; all commands with `OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2 NUMEXPR_NUM_THREADS=2 PYTHONDONTWRITEBYTECODE=1`.

- `python -m py_compile fantasy_projections/weekly_gate.py fantasy_projections/ml_ensemble_a10b.py fantasy_projections/ml_ensemble.py fantasy_projections/__main__.py fantasy_projections/test_c04_weekly_gate_binding.py fantasy_projections/test_ml_release_gates_b05.py` — **OK**; all `fantasy_projections/*.py` compile **OK**.
- Targeted C04: `python -m unittest fantasy_projections.test_c04_weekly_gate_binding -v` — **Ran 14 tests — OK** (includes fictional fixture real rejection/deadline deletion, canonical diagnostic paired arithmetic, missing/corrupted deadline/tipoff, false digest/record/forecast IDs/row hash, supplied probability/actual tampering, arbitrary baseline odds/changed outcome/grade revision, game-set mismatch/missing pre-tip forecast/wrong scoring/threshold, period boundary missing/out-of-period/invalid week, duplicate decision/group/source identity, retention expiry/missing outcome/DNP-vs-missing/later correction/one-game tie, C09 blocked completion, C03 downgrade/C05 late attachment, C06 labels/forged summary/pipeline/CLI/main read-only probe, forged candidate gate + defaults preserved).
- Existing affected suites: `test_ml_release_gates_b05` **Ran 17 tests — OK**; `test_ml_ensemble_a10b`, `test_ml_ensemble_fit_ledger`, `test_ml_ensemble` **Ran 39 tests — OK**; `test_lock_in_evidence`, `test_prospective_sample`, `test_finalization_asof`, `test_grading_consumers`, `test_final_coverage`, `test_exact_weekly_probability` **Ran 105 tests — OK**; `test_ml_ensemble_evidence`, `test_ml_candidate_fallbacks` **Ran 78 tests — OK**.
- Integration compatibility smoke on temporary copy `/tmp/opencode/c04-integration` overlaying completed C02 `ml_evidence_kind.py`, C03/C05 `lock_in.py`/`lock_in_migrations.py`/`prospective_sample.py`, C09 `final_resolution.py`, C24 `replay_origin.py`/`schedule.py`: `python -m unittest fantasy_projections.test_c04_weekly_gate_binding` — **Ran 14 tests — OK** (all synthetic/non-real; no real evidence claim).
- Full suite: `python -m unittest <all 61 fantasy_projections.test_*.py modules> fantasy_projections.fixtures.pit_revision.test_contract fantasy_projections.fixtures.pit_cutoff.test_contract` — **Ran 1194 tests in 345.793s — FAILED (failures=1, errors=5, skipped=7)**, exit 1; log SHA-256 `063ea6d722bd49338f4ed8cb44fda5c74197ca4f60caf210635d25850f75d6da`. Every one of the 6 failures/errors is `PermissionError` in `fantasy_projections.test_ml_replay_runner` writing into the isolated track's read-only `implementation/` directory (copied read-only fixture layout), unrelated to C04 code (no C04 modules implicated; 1,181 other tests passed and 7 optional legacy tests skipped). Re-ran `python -m unittest fantasy_projections.test_ml_replay_runner` on a temporary writable copy of the same track source at `/tmp/opencode/c04-writable-track` (`chmod -R u+rwX implementation`): **Ran 11 tests in 6.139s — OK**. The C04 tests and all other modules passed in the read-only track without modification.
- Baseline/main DB hashes remained `0b3f8b7a...987` and `a5f34265...18e`; read-only main probe opened `mode=ro&query_only=ON`, left main DB hash unchanged, zero Lock-In decisions returned `pending_no_saved_weekly_lock_in_decisions` (not pass).

## 4. Fixtures / manifest hashes

- `contract/c04-weekly-gate-source-binding-contract.md` SHA-256 `051b39846d158cf2ce8eafb3de3bab8058e6b09a5f0b76b969b559fc59b65566`
- `fixtures/c04/README.md` SHA-256 `6146127e4a23bd8ea49dc8ae84eab433ac6241ae63548ee86feb4ea051944546`
- `fixtures/c04/c04-weekly-gate-contract-fixture.json` SHA-256 `53fec98e4caa9debe3a156e13448b3d4cb614d0455272dc82f0e435bcc1f6bc1`
- `manifest/c04-weekly-gate-source-binding-manifest-20261224-075826.json` SHA-256 `4d0758fee2ac6c036b5d8553c07c005496c8bc918d1041fbe37dcea8dee6b7a9`
- `manifest/c04-weekly-gate-source-binding-manifest-20261224-075826.json.sha256` SHA-256 `5e33143bf5c9700564c9c79dc783586589e64df83ae0d56dae1b50b342252793` (verifies manifest with `sha256sum -c`).
- Patch: `implementation/goal-corrective-c04-patch-20261224-075826.diff` SHA-256 `a1daf33921a898dba57f4d4753c6fb0d7ae327d86b6b9681e4449693d5882f12` (own six changed/new source/test files only; excludes reports/artifacts/data/caches; `patch --dry-run -p1` against baseline OK).
- Shared fixture is synthetic contract-only (`syntheticOnly=true`, `notRealEvidence=true`, `notRealGates=true`) and includes manifest schema, exact baseline/candidate distribution example, expected diagnostic metrics and negative-case reason codes.

## 5. Limitations / blockers

- No genuine independently verified Sleeper Lock-In decision/capture evidence exists in this environment (`INDEPENDENT_SOURCE_UNAVAILABLE`); baseline v2 inline/retained records are never authoritative, and all C04 tests are synthetic/contract-only with `realEvidenceBound=false`, `authoritativeEligible=false`, `fullEvidencePass=false`, `activationAllowed=false`.
- No matched candidate saved pre-tip forecast export exists; any real reference manifest without genuine verified decisions/candidate forecasts returns explicit pending/blocker (`weekly_reference_manifest_required` / `no_usable...`) rather than a pass.
- Current main has zero `lock_in_decisions`/Lock-In results and zero verified calendar/final-coverage evidence; read-only probe stays pending. Real calendar boundaries (C24) and C09 final coverage remain absent external evidence.
- Full real pass requires C03/C05/C09 contracts integrated (verified in temporary compatibility smoke, not asserted real), genuine frozen source store + candidate export, and reviewer real run. No candidate activation/winner selection was performed; default `quarter-role-closing-6`, strict Lock-In `>`, Doubtful/Out zero, Sleeper bonuses, refresh-on-request, pruning off, raw-PBP temp-only, no auto-fit and inactive candidates are preserved.

## 6. Integration and consumer handoff

- Reconcile `ml_ensemble_a10b.py`/`ml_ensemble.py`/`__main__.py` hunks by function with C02 (weekly marker conflict + evidence disposition), C05 (as-of lock_in), C06 (result ordering) and C09/C24 if they touch same files; C04 owns only the wrapper/resolver hook, canonical summary validation, metadata validation and CLI reference input.
- C02: `weekly_gate.inspect_evidence` delegates to `ml_evidence_kind` once merged; ensure C02's weekly marker fields/conflict message remain compatible with wrapper (C02 unit test expects `synthetic_real_evidence_conflict` and `synthetic/fixture`).
- C03/C05: keep current v3 evidence/record contract and `resolve_decision_state`/`recorded_at`/`evidenceAttachedAt`/import-verified-retention semantics; C04 reads raw immutable rows conservatively and cross-checks `currentSafety`.
- C06: preserve canonical result ordering/authority fields; C04 rejects inconsistent historical replay labels and binds grade result identities.
- C09: consume `completion_check_at`/`resolve_grading_evidence_at` (adapter handles both absent/present); keep DNP nonappearance separate from missing/pending completion.
- C07: add new package fixture/contract? Shared files live under shared paths; after integration update active checksums/manifests if required by C07 policy.
- Consumer API: `ml weekly-lockin-evaluate --input <manifest.json>` or `ml ensemble-fit --weekly-lockin-references <manifest.json>`; package JSON may embed `weeklyLockInReferences` (or `weeklyLockInEvents` mapping with manifest version). Bare legacy `savedWeeklyLockInEvents`/`savedLockInDecisions` remain diagnostic-only with precise real blocker.
