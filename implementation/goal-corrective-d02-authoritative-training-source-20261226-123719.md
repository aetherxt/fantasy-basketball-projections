# D02 — Bind authoritative training outcomes to retained source evidence

**Assignment:** D02 (corrective goal D; [dispatch brief](goal-corrective-d-dispatch-brief-20261225-181422.md), roadmap [`plan/next-model-improvements.md`](../plan/next-model-improvements.md) lines 24–29; linked audit [audit-corrective-c-20261225-044155.md](audit-corrective-c-20261225-044155.md) D02 row).
**Status:** implementation complete in isolated track; no main source/plan edits; no candidate activation.
**Baseline:** run stamp `20261225-181422`; `fantasy_projections/subagent_work/fantasy-projections-baseline-goal-corrective-d-20261225-181422`; source tree SHA-256 `06697e766a6374be93e3655c5ffb99e4ddad8584ca7fd5cb6f9cc7c8a43f36dd` (282 files); plan SHA-256 `6cc08c85175fe881e3dec80a80f9b50f1386d06a0ad0868242137db95885d178`.
**Track:** `fantasy_projections/subagent_work/fantasy-projections-track-goal-corrective-d02-20261225-181422`.
**Focused patch:** `implementation/goal-corrective-d02-patch-20261226-123719.diff` (SHA-256 `20ea103e3f19a8bb3fe75d32156f8416f76b7df2df1be5b8183fa3bd3c27b491`; 168,112 bytes; 24 changed files: 7 source files, 1 new focused test module, 14 existing test-module updates, 2 `pit_revision` contract-fixture updates).

## 1. Scope and defect fixed

**Observed before (baseline).** One coherent synthetic played row created entirely in memory and wrapped in `OutcomeRevisionStore({"rows": [row]})` produced a source manifest whose own `verification.verified` flag was `True`; validating that manifest with `source=None` returned `valid=true, authoritative=true, externalVerified=null`; validating it by comparing it to itself (`source=manifest`) returned `authoritative=true, externalVerified=true`. Passing either the raw in-memory store or the manifest to `build_training_label_snapshot(..., require_authoritative=True)` produced an authoritative snapshot containing the synthetic outcome. A caller mapping was therefore accepted as self-certifying training-outcome authority.

**Expected/after.** Structural manifest/snapshot validation is separate from authority. A caller mapping, its own `verification.verified` flag, a duplicate/cloned manifest, and a comparison against itself are insufficient. An unbound mapping/store defaults to diagnostic. Authority requires resolving exact key/revision, source observation, availability interval, body bytes, evidence kind and scope against an independent retained SQLite database or a trusted verifier that checks the retained record. Strict-mode results always carry an explicit `externalVerification` outcome (`verified`, `failed`, or `not_performed`). Old unbound authority claims reload as diagnostic; genuinely bound eligible rows (retained SQLite fixture/DB) still produce authoritative snapshots, fit manifests and fits; cutoff, correction, DNP, discipline, scoring and fixture-marker semantics are preserved.

**Reproduction probe** (`/tmp/opencode/d02-probe.py`, synthetic contract-only; run from the baseline root, then from the track root):

```python
# /tmp/opencode/d02-probe.py (synthetic contract-only probe for D02)
import json
from fantasy_projections import ml_features as mf
from fantasy_projections.test_c25_training_label_source_binding import _outcome

row = _outcome("1", "2025-11-01", game="0022500001",
               known_from="2025-11-02T01:00:00Z")
oid = mf.outcome_id("2025-11-01", "0022500001", "1")
store = mf.OutcomeRevisionStore({"rows": [row]})
manifest = mf.build_training_label_source_manifest(store)

def summary(v):
    return {key: v.get(key) for key in
            ("valid", "authoritative", "externalVerified")} | {
        "outcome": (v.get("externalVerification") or {}).get("outcome"),
        "reasons": v.get("reasons") or v.get("authorityReasons"),
    }

print("manifest.verification.verified:", manifest["verification"].get("verified"))
print("manifest.authorityBasis:", manifest.get("authorityBasis"))
print("validate(source=None):", json.dumps(summary(
    mf.validate_training_label_source_manifest(manifest)), sort_keys=True))
print("validate(source=manifest):", json.dumps(summary(
    mf.validate_training_label_source_manifest(manifest, source=manifest)),
    sort_keys=True))
for label, source in (("store", store), ("manifest", manifest)):
    snap = mf.build_training_label_snapshot(
        source=source, fit_cutoff="2025-12-20T12:00:00Z",
        require_authoritative=True, scoring_weights={"pts": 1})
    print(f"snapshot[{label}]: authoritative={snap['authoritative']} "
          f"diagnosticOnly={snap['diagnosticOnly']} "
          f"containsOid={oid in snap['outcomeIds']} "
          f"externalOutcome={(snap.get('externalVerification') or {}).get('outcome')} "
          f"sourceKind={(snap.get('sourceBinding') or {}).get('sourceKind')}")
```

Command:

```bash
cd <baseline-or-track-root>
OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 NUMEXPR_NUM_THREADS=2 \
PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=. \
/home/aether/Documents/fantasy/fantasy-projections/fantasy_projections/.venv/bin/python \
/tmp/opencode/d02-probe.py
```

Before (baseline):

```text
manifest.verification.verified: True
manifest.authorityBasis: None
validate(source=None): {"authoritative": true, "externalVerified": null, "outcome": null, "reasons": null, "valid": true}
validate(source=manifest): {"authoritative": true, "externalVerified": true, "outcome": null, "reasons": null, "valid": true}
snapshot[store]: authoritative=True diagnosticOnly=False containsOid=True externalOutcome=None sourceKind=verified_revision_store
snapshot[manifest]: authoritative=True diagnosticOnly=False containsOid=True externalOutcome=None sourceKind=frozen_label_source_manifest
```

After (track):

```text
manifest.verification.verified: False
manifest.authorityBasis: unbound_structural_only
validate(source=None): {"authoritative": false, "externalVerified": false, "outcome": "failed", "reasons": ["source_manifest_external_verification_missing"], "valid": false}
validate(source=manifest): {"authoritative": false, "externalVerified": false, "outcome": "failed", "reasons": ["source_manifest_comparison_not_independent", "source_manifest_external_verification_failed"], "valid": false}
snapshot[store]: authoritative=False diagnosticOnly=True containsOid=False externalOutcome=failed sourceKind=diagnostic_unverified_source
snapshot[manifest]: authoritative=False diagnosticOnly=True containsOid=False externalOutcome=failed sourceKind=unverified_frozen_label_source_manifest
```

**Implemented.** Split structural and external-verification issues/results in `validate_training_label_source_manifest` and `validate_training_label_snapshot`; default all unbound mapping/list stores to diagnostic; require independent retained SQLite re-resolution or a trusted verifier for authority; add explicit external-verification records to manifests, snapshots, fallback snapshots and fit-manifest label bindings; mark diagnostic outcomes with authority reasons and keep them readable in the diagnostic/fixture cohort; downgrade pre-D02 unbound snapshot/manifest authority claims to diagnostic on reload and propagate non-authority into fit manifests and label binding checks; propagate retained source/verifier identity through counts, minutes, forest, shooting, replay and composed-evidence consumers; keep read-only connections used as retained authority alive on loaders so validation can re-resolve; update fixture/tests that used unbound row maps as authoritative fixtures to use in-memory or temporary-file retained SQLite fixtures (engineering evidence only).

## 2. Changed files

| Path | Change |
| --- | --- |
| `fantasy_projections/ml_features.py` | Separate structural manifest validation from external authority; implement independent retained-SQLite/trusted-verifier resolution and comparison keyed by revision/observation/interval/body bytes/evidence kind/scope; default unbound stores to diagnostic; add `TRAINING_LABEL_EXTERNAL_VERIFICATION_VERSION`, `externalVerification`, `authorityReasons`, `downgradedToDiagnostic`, structural/verification issue lists; downgrade old unbound snapshot/manifest claims; keep diagnostic cohorts readable; add `_c25_engineering_sqlite_fixture_store`; record raw row-byte digests and retained-source metadata on `OutcomeRevisionStore`; have `build_fixture_revision_store` materialize an in-memory retained SQLite fixture. |
| `fantasy_projections/ml_replay.py` | Add explicit external verification to `_fallback_training_label_snapshot`; propagate external verification/authority fields through corrected fit manifest label bindings/validation; downgrade non-authoritative snapshot input provenance so diagnostic snapshots cannot produce authoritative manifests; require `externalVerified` + verified outcome in `validate_fit_manifest_label_binding(require_authoritative=True)` and report `externalVerified`. |
| `fantasy_projections/ml_composer_evidence.py` | `resolve_outcome_from_revision_store` now returns explicit `authoritative`, `diagnosticOnly`, `externalVerified`, `externalVerification`, `sourceBasis` and `authorityReasons`, refuses non-externally-verified revisions in authoritative mode, and reports refusal reasons. |
| `fantasy_projections/ml_counts_oof.py` | Propagate `label_source`/`source_verifier` to corrected fit manifests; diagnostic fixture-only snapshots may use `revisionAvailableAt` for cutoff checks only when the row was downgraded solely by synthetic fixture markers (blank/date-only rows still excluded); fixture builder/store uses retained SQLite fixture; JSON loader marks synthetic metadata and keeps read-only DB connection alive; default count label snapshot stays fail-closed. |
| `fantasy_projections/ml_forest_oof.py` | Thread `source_verifier` into block training snapshots; pass `label_source`/`source_verifier` into corrected fit manifests; keep read-only revision DB connection alive in `_load_revision_store_db`. |
| `fantasy_projections/ml_minutes_oof.py` | Materialize synthetic fixture rows via `_c25_engineering_sqlite_fixture_store` so authoritative positive fixtures use the retained-record path. |
| `fantasy_projections/ml_shooting.py` | Pass `label_source=store` into corrected fit manifests for shooting folds; keep read-only revision DB connection alive for validation. |
| `fantasy_projections/fixtures/pit_revision/test_contract.py` | Use `_c25_engineering_sqlite_fixture_store` for the shared revision-contract fixture's in-memory row cases (D02 requires a retained SQLite source for recorded-observation authority). |
| `fantasy_projections/fixtures/pit_revision/SHA256SUMS` | Update `test_contract.py` digest to `fb48961e6bcde62090128e4850546dcdbe924e55f62482c2e736dcc1e0217707` (fixture package remains self-consistent). |
| `fantasy_projections/test_d02_authoritative_training_source.py` | New focused D02 regression suite (7 tests): audit probe, self/clone/raw-dict refusal, synthetic relabeling, verifier refusal/exception, retained SQLite positive control, changed retained bytes/content rejection, legacy unbound snapshot/manifest downgrade, fit-manifest/composer/consumer integration. |
| `fantasy_projections/test_c25_training_label_source_binding.py` | Update C25 fixture helper `_store` to an in-memory retained SQLite engineering fixture; pass `label_source`/`retained_source` where required. |
| `fantasy_projections/test_ml_corrected_dataset.py` | Add retained SQLite fixture helper; pass `label_source`/`revision_store` to fit manifest/correction validation fixtures. |
| `fantasy_projections/test_ml_counts_case_eligibility.py`, `test_ml_counts_oof.py`, `test_ml_direct_label_cutoffs.py`, `test_ml_direct_oof.py`, `test_ml_ensemble_evidence.py`, `test_ml_ensemble_fit_ledger.py`, `test_ml_forest_tuning_cutoffs.py`, `test_ml_release_gates_b05.py`, `test_ml_shooting_oof.py`, `test_grading_consumers.py`, `test_ml_c23a_composer_donor_evidence.py` | Point authoritative synthetic fixtures at the retained SQLite engineering fixture store instead of unbound row maps (behaviour assertions otherwise unchanged). |
| `fantasy_projections/test_ml_forest_oof.py` | Add helper writing a temporary retained SQLite revision fixture; the bounded forest CLI test now supplies `--revision-db` instead of unbound `--revision-store-rows` for its `--require-authoritative` run. |

## 3. Implementation contract

- **Versions:** `TRAINING_LABEL_EXTERNAL_VERIFICATION_VERSION = "d02-training-label-external-verification-1"` (new). `TRAINING_LABEL_SOURCE_CONTRACT_VERSION` remains `c25-training-label-source-1`; source manifest version `c25-training-label-source-manifest-1` and snapshot version unchanged (all additive fields).
- **Source manifest validation** (`validate_training_label_source_manifest`): returns `valid`, `structuralValid`, `authoritative`, `diagnosticOnly`, `externalVerified` (bool), `externalVerification` `{version, required, performed, verified, outcome, method, reasons}`, `structuralIssues`, `verificationIssues`, `issues`, `reasons`, `authorityReasons`, `entries`, `entryCount`, `storeDigest`, `evidenceKind`, `fixtureMarkers`. `outcome` is `"verified"`, `"failed"` or `"not_performed"`. Structural checks (version/hash/identity/count/duplicates) never confer authority. External verification resolves fresh entries from (a) a `sqlite3.Connection` (queried live for `appearances`/`appearance_revisions`, comparing revisionId, sourceObservationId, body/raw-byte digests, game/player/date, known-from/known-until windows, availability/dateOnly/evidenceQuality, authoritative/diagnostic flags, current/status/playedVerified/outcomeId) or (b) a `sqlite3.Connection`-backed/retained-source `OutcomeRevisionStore`, or (c) a callable trusted verifier invoked with `manifest=..., entries=..., source=...` (fallback `verifier(manifest)`). Caller dicts/lists/manifests, self-comparisons and clones are rejected (`source_manifest_comparison_not_independent`, `source_manifest_source_not_independent`, `source_manifest_external_verification_missing`); unavailable retained DBs fail closed (`source_verification_source_unavailable`). Fixture/diagnostic markers/fixture evidence kinds always block authority (`fixture_source_manifest_diagnostic_only`). Caller `verification.verified=True` is never sufficient; manifest building records the caller claim as `verification.callerClaimedVerified` and sets `authorityBasis` to `retained_sqlite_source_verified`, `fixture_structural_only` or `unbound_structural_only`.
- **Snapshot building** (`build_training_label_snapshot`): `OutcomeRevisionStore` source bases are `retained_sqlite_database` (`authority_eligible=True`), `unbound_in_memory_source` (diagnostic), `externally_verified_frozen_label_source_manifest`, `unverified_frozen_label_source_manifest`, `trusted_source_verifier`; fixture-marked stores are diagnostic. Snapshots carry top-level `externalVerification` `{version, required, performed, verified, outcome, method, basis, reasons}`, `authorityReasons`, `downgradedToDiagnostic` and `sourceBinding.{sourceBasis, externalVerification, authorityReasons}`. Unverified/unbound sources produce diagnostic snapshots: `outcomeIds=[]`, `trainingOutcomeIds=[]`, readable `diagnosticCohort` (fixture-marked sources retain fixture-diagnostic rows in `outcomes` tagged `diagnostic_fixture_source`), with counts `unverifiedSourceDiagnosticResolved`, `unverifiedSourceResolvedCount`, `unverifiedSourceExcludedFromPrimary`. Explicit `evidence_kind="real"`/`synthetic_fixture` cannot promote an unbound source to real (`sourceEvidenceKind="diagnostic_unverified_source"`); fixture evidence kinds are never authoritative. Snapshot `sourceKind` values: `verified_revision_store`, `frozen_label_source_manifest`, `diagnostic_unverified_source`, `unverified_frozen_label_source_manifest`, `diagnostic_fixture_source`.
- **Snapshot validation** (`validate_training_label_snapshot`): returns the C25 fields plus `externalVerified`, `externalVerification`, `authorityReasons`, `downgradedToDiagnostic`, `structuralValidationOnly`, `sourceBindingVerified`. Supplying an independent retained source/verifier re-resolves exact records; supplying nothing (or a mapping/self/clone) downgrades a pre-D02 unbound authority claim to diagnostic (`valid=true`, `authoritative=false`, `downgradedToDiagnostic=true`, `externalVerification.outcome="failed"`, reason `training_label_external_verification_not_established`); strict `require_authoritative=True` raises `ValueError` with `training_label_external_verification_failed`, `training_label_source_verifier_rejected/error`, or `training_label_source_unavailable` as applicable. Changed retained row bytes or decoded content invalidates (`training_label_source_binding_mismatch`/`training_label_source_revision_missing`/`training_label_source_binding_mismatch`). `filter_training_label_snapshot_subset` keeps full-snapshot hash binding and revalidates as a subset view with the same external source.
- **Fit manifest / label binding** (`build_corrected_fit_manifest`, `validate_fit_manifest_label_binding`): `trainingLabelBinding` and `trainingLabelValidation` add `externalVerified`, `externalVerification`, `authorityReasons`, `sourceBasis`, `downgradedToDiagnostic`. A diagnostic/downgraded snapshot downgrades fit input provenance (no authoritative top-level manifest from non-authoritative labels). Authoritative binding checks require `binding.authoritative=True`, `binding.sourceBindingVerified=True`, `binding.externalVerified=True` and `binding.externalVerification.verified=True`; old/forged bindings that only claim authority/source binding fail with `fit_manifest_training_labels_external_verification_missing`.
- **Fallback snapshot** (`mr._fallback_training_label_snapshot`): remains diagnostic-only with explicit `externalVerification` (`outcome="failed"` when authoritative requested else `"not_performed"`, reason `unbound_outcome_dict_no_retained_source_binding`).
- **Composed-evidence resolution** (`ml_composer_evidence.resolve_outcome_from_revision_store`): success/refusal results include `authoritative`, `diagnosticOnly`, `externalVerified`, `externalVerification`, `sourceBasis`, `authorityReasons`, `resolved`, `reason`. With `require_authoritative=True`, unbound/non-external stores refuse with `no_authoritative_revision_known_at_cutoff` or `non_authoritative_revision_selected` (or `date_only_or_missing_revision_availability`); retained SQLite resolution returns `authoritative=True`.
- **Store/loader semantics:** `OutcomeRevisionStore` accepts a `sqlite3.Connection` (retained, authority-eligible), an existing store (copied), a frozen manifest (verified only with `retained_source`/`source_verifier`), or row dicts/lists (diagnostic, never authoritative). JSON row loaders (`forest --revision-store-rows`, counts JSON without `--db`) remain diagnostic-only; read-only DB loaders in counts/forest/shooting keep the connection alive while the store is in use so external re-resolution works. No schema or migration was added; all additions are in-memory/serialized artifact fields. Missing values/older artifacts without the new fields are treated as unverified/diagnostic, never promoted.

## 4. Verification commands and results

All commands run from the track root with the pinned Python (`/home/aether/Documents/fantasy/fantasy-projections/fantasy_projections/.venv/bin/python`) and `PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=. OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 NUMEXPR_NUM_THREADS=2`.

- **Static compile:** compiled all 184 `.py` files under `fantasy_projections/` via `py_compile` → `compiled 184 files, failures: 0`.

- **Final focused + closest existing modules (single command):**

```bash
<env> /home/aether/Documents/fantasy/fantasy-projections/fantasy_projections/.venv/bin/python -m unittest \
  fantasy_projections.test_d02_authoritative_training_source \
  fantasy_projections.test_c25_training_label_source_binding \
  fantasy_projections.test_ml_corrected_dataset \
  fantasy_projections.test_grading_consumers \
  fantasy_projections.test_ml_c23a_composer_donor_evidence \
  fantasy_projections.test_ml_counts_case_eligibility \
  fantasy_projections.test_ml_counts_oof \
  fantasy_projections.test_ml_direct_label_cutoffs \
  fantasy_projections.test_ml_direct_oof \
  fantasy_projections.test_ml_ensemble_evidence \
  fantasy_projections.test_ml_ensemble_fit_ledger \
  fantasy_projections.test_ml_forest_oof \
  fantasy_projections.test_ml_forest_tuning_cutoffs \
  fantasy_projections.test_ml_release_gates_b05 \
  fantasy_projections.test_ml_shooting_oof \
  fantasy_projections.test_pit_revision_fixture \
  fantasy_projections.test_pit_cutoff_fixture
```

Observed: `Ran 255 tests in 697.391s` — `OK` (exit 0). Includes the new D02 7-test module (`Ran 7 tests in 0.067s ... OK` standalone).

- **Additional closest affected modules (separate run):** `test_ml_features`, `test_ml_minutes_oof`, `test_ml_shooting`, `test_revision_store`, `test_ml_evidence_kind_c02`, `test_ml_core_source_completeness`, `test_c09_final_completion`, `test_ml_components`, `test_ml_components_a09d` (207 tests together with `test_ml_corrected_dataset`). Initial run: 205 passed; `test_ml_corrected_dataset` had one fixture-helper omission (`label_source` not passed in the test), fixed and module rerun `Ran 26 tests in 2.002s — OK` (then included in the 255-test run); `test_c09_final_completion.C09FinalCompletionTest.test_cli_api_as_of_and_ordinary_consumers` hit `PermissionError: [Errno 1] Operation not permitted` creating its loopback HTTP server in the sandbox, and passed when rerun with loopback permission (`Ran 1 test in 1.741s — OK`).

- **Patch verification:**

```bash
cp -a <baseline> /tmp/opencode/d02-applycheck2
cd /tmp/opencode/d02-applycheck2
git apply --check /home/aether/Documents/fantasy/fantasy-projections/implementation/goal-corrective-d02-patch-20261226-123719.diff  # exit 0, no output
git apply /home/aether/Documents/fantasy/fantasy-projections/implementation/goal-corrective-d02-patch-20261226-123719.diff        # exit 0
diff -r fantasy_projections <track>/fantasy_projections                                                                          # exit 0, identical
```

- **Probe:** before/after outputs are in §1; the track output is reproducible with the §1 command.

## 5. Regression coverage

| Assignment checklist item | Covered by |
| --- | --- |
| Single coherent in-memory played row audit probe (manifest `verified` flag, `source=None`, `source=manifest`, raw store + manifest snapshots) | `test_d02...InMemoryAuthorityDefectTests.test_audit_probe_in_memory_row_and_manifest_default_diagnostic` |
| No verifier / default unbound mapping store diagnostic; readable diagnostic cohort + exclusion reasons; strict validation failure | same test; `test_raw_dictionary...` |
| Self-comparison, cloned manifest, raw dictionary, unbound store, manifest comparison insufficient | `test_raw_dictionary_and_self_cloned_manifest_comparisons_insufficient` |
| Synthetic relabeling (`evidence_kind="real"`), fixture markers + accepting verifier, verifier refusal, verifier exception | `test_synthetic_relabeling_and_verifier_refusal_or_exception` |
| Retained SQLite positive control: snapshot → fit manifest → `validate_fit_manifest_label_binding`; manifest positive/self/clone/no-source; retained-source manifest reload; manifest-backed store re-resolution; subset view | `RetainedSqlitePositiveControlTests.test_retained_sqlite_positive_snapshot_manifest_and_fit_binding` |
| Changed retained row bytes (same decoded body, different BLOB bytes) and changed content rejected | `test_retained_sqlite_changed_row_bytes_and_content_rejected` |
| Old unbound C25 snapshot and manifest authority claims downgrade to diagnostic; forged authority-without-external-verification binding refused | `test_old_unbound_snapshot_and_manifest_claims_downgrade_to_diagnostic` |
| Representative real-mode consumers: direct snapshot, forest snapshot, counts snapshot, composer resolution; unbound store refusal in counts/composer | `test_positive_fit_manifest_and_real_mode_consumer_entry_points` |
| Cutoff/correction/DNP/discipline/scoring/fixture-marker preservation, full fit/CLI paths | `test_c25_training_label_source_binding`, `test_ml_corrected_dataset`, `test_ml_counts_oof`, `test_ml_counts_case_eligibility`, `test_ml_direct_oof`, `test_ml_forest_oof`, `test_ml_forest_tuning_cutoffs`, `test_ml_shooting_oof`, `test_ml_minutes_oof`, `test_ml_release_gates_b05`, `test_pit_revision_fixture`, `test_pit_cutoff_fixture` |

## 6. Limitations, handoff and merge instructions

- **Dependencies / integration order.** Roadmap merge sequence: merge **D02 before D01a integration checks**, alongside D03/D07/D08. D02 was implemented against the frozen baseline; no other assignment's code is in this track.
- **Shared-file collisions for the integration coordinator.**
  - `ml_features.py` is D02-owned and is explicitly named as a shared provenance/lookup reconciliation file in the roadmap; D06 (source-identity conventions), D17 (shared source binding), D03/D07/D08 (if their patches touch `ml_features.py`) must be reconciled function-level. D02's hunks are localized to constants (~4643), source manifest helpers (~5243–5840), `validate_training_label_snapshot` (~5930–6915), `filter_training_label_snapshot_subset`, `collect_outcome_revisions` raw-byte digests (~6968–7225), `_c25_descriptors_from_source_manifest`/`OutcomeRevisionStore` (~7289–7935), `build_training_label_snapshot` (~7943–8585), and `_c25_engineering_sqlite_fixture_store`/`build_fixture_revision_store` (~8587–8665).
  - `ml_replay.py`: hunk-localized to `_fallback_training_label_snapshot` (~8366), `_make_corrected_fit_manifest` (~8424), `validate_fit_manifest_label_binding` (~8607). Reconcile with D07/D08/D10b or any assignment touching replay/fit-manifest helpers.
  - `ml_composer_evidence.py` (`resolve_outcome_from_revision_store` ~1036): reconcile with D17/D23 donor-binding work and D06 identity conventions.
  - `ml_counts_oof.py` (`classify_count_outcome` ~915, fixture builder ~6540, `load_count_oof_input` ~6700, fit manifest call ~3597), `ml_forest_oof.py` (`_prepare_training_snapshot`, `_make_fit_manifest_builder`, `fit_context_candidate`, `_load_revision_store_db`), `ml_minutes_oof.py` (~2513), `ml_shooting.py` (~5074/5283/6316): all are small call-site/loader propagations; reconcile with any assignment touching these OOF/export consumers.
  - `fantasy_projections/fixtures/pit_revision/test_contract.py` + `SHA256SUMS`: fixture support files changed; update the coordinator's source manifest per-file hashes (new `test_contract.py` SHA-256 `fb48961e6bcde62090128e4850546dcdbe924e55f62482c2e736dcc1e0217707`). The package's internal `SHA256SUMS` test passes.
- **Schema/migrations:** none added. No database writes were performed; all DB fixtures are in-memory or temporary-file SQLite under test scratch dirs. No main DB/backups touched.
- **Coordinator checks:** after merging with D03/D07/D08/D06/D01a, rerun the 17-module command in §4 plus D06/D17/D18/D19/D23 affected tests; run the full suite with package-qualified names and loopback-enabled runner for HTTP tests; verify the fixture support-file hashes in the new source manifest; confirm no candidate activation/live refresh.
- **Portable reproduction command** (from integrated project/track root, synthetic contract-only; expected output in §1):

```bash
OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 NUMEXPR_NUM_THREADS=2 \
PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=. \
/home/aether/Documents/fantasy/fantasy-projections/fantasy_projections/.venv/bin/python \
-m unittest fantasy_projections.test_d02_authoritative_training_source -v
```

- **Unresolved limitations.** All evidence is synthetic engineering/contract-only; no real-data or network verification was performed and no activation claim is made. An explicit `sqlite3.Connection` (including an in-memory engineering fixture connection) is the accepted "independent retained database" interface for authority; Python cannot cryptographically prove a caller-supplied connection's provenance beyond re-querying it, so production trust rests on callers supplying the retained main-DB connection or a trusted verifier. JSON row stores remain diagnostic-only by design (forest CLI test switched to a temporary retained SQLite fixture; counts synthetic CLI continues to fit diagnostic fixture-marked rows only under the explicit synthetic flag). Diagnostic-cohort outcomes stay readable and reason-tagged but snapshot validation continues to validate primary outcome members (existing C25 convention). Unclosed in-memory SQLite connections in some test fixtures emit `ResourceWarning`s only. `test_c09` HTTP test requires loopback permission in the sandbox (environmental, unrelated to D02).

Only this report and the focused patch were written in main `implementation/`; no main source, plan, DB, backup, frozen baseline or other-track edits were made. Temporary scratch paths `/tmp/opencode/d02-*` were removed after verification.
