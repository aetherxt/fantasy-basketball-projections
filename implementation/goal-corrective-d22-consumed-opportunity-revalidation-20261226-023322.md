# D22 — Revalidate consumed opportunity evidence when restoring count heads

**Assignment:** D22 (corrective goal after the C merge; [roadmap](../plan/next-model-improvements.md) lines 147–151, [dispatch brief](goal-corrective-d-dispatch-brief-20261225-181422.md)).
**Status:** implementation complete in isolated track; no main source/plan edits; no candidate activation.
**Baseline:** frozen baseline `fantasy_projections/subagent_work/fantasy-projections-baseline-goal-corrective-d-20261225-181422`, run stamp `20261225-181422`; baseline source tree SHA-256 `06697e766a6374be93e3655c5ffb99e4ddad8584ca7fd5cb6f9cc7c8a43f36dd`; plan SHA-256 `6cc08c85175fe881e3dec80a80f9b50f1386d06a0ad0868242137db95885d178`; main DB raw SHA-256 `f548e75e8bcf843764383670bcb01f878059915d5e4576bc40f0d13901cf01b3` (unchanged after run).
**Track:** `fantasy_projections/subagent_work/fantasy-projections-track-goal-corrective-d22-20261225-181422`.
**Focused patch:** `implementation/goal-corrective-d22-patch-20261226-023322.diff` (SHA-256 `2fbad46c599168393d33d31c976b7956d1a19ba6c463765c3ce446fadd2debf6`; 126,806 bytes; 4 changed files).

## 1. Scope and defect fixed

**Observed before (baseline).** C20 `opportunity_denominator.validate_ledger_binding` verified only ledger version, entry/ledger SHA-256 integrity, the optional cutoff equality, `unit == "game_count"` and that `stat != "tov"`. It did not revalidate entry semantics or metadata membership. A diagnostic fold count head could be saved with a hash-consistent ledger whose single `ast` entry had `value=-7`, `observedAt`/`effectiveAvailability="2099-01-01T00:00:00+00:00"`, no retained source/label evidence and a claimed authority flag; `load_fold_artifact` accepted it and reported `opportunity_authority=True` (and the direct `CountHeadModel.load_artifact` loader had the same gap). The ledger digest proved only content integrity, not that the consumed opportunity evidence was valid or that claimed authority was supported by retained evidence.

**Reproduction probe.** Temporary script `/tmp/opencode/d22-repro.py` (synthetic C20 fold fixture; fit diagnostic fold head with `opportunity_min_rows=4`; replace its ledger with a rehashed single-entry negative/future variant while keeping the actual fit cutoff; claim authority; ordinary `save_artifact` + `load_fold_artifact`). Exact command from each tree root:

```bash
OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 NUMEXPR_NUM_THREADS=2 \
PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=. \
/home/aether/Documents/fantasy/fantasy-projections/fantasy_projections/.venv/bin/python \
/tmp/opencode/d22-repro.py
```

Before (frozen baseline):

```text
NEGATIVE_AST validate=(True, None) load=LOADED syntheticOnly=True opportunity_authority=True
FUTURE_2099 validate=(True, None) load=LOADED syntheticOnly=True opportunity_authority=True
```

After (this track):

```text
NEGATIVE_AST validate=(False, 'opportunity_consumed_ledger_negative_value') load=REJECTED ConsumerEvidenceError: invalid_opportunity_ledger
FUTURE_2099 validate=(False, 'opportunity_consumed_ledger_observed_after_cutoff') load=REJECTED ConsumerEvidenceError: invalid_opportunity_ledger
```

**Implemented.** `opportunity_denominator.py` now revalidates every consumed ledger row before loading (and exposes `audit_opportunity_consumed_ledger` and `validate_opportunity_ledger_metadata`). Both count loaders (`ml_counts.CountHeadModel.load_artifact` and `ml_counts_oof._populate_model_from_payload`/`load_fold_artifact`) call the audit, cross-check the artifact payload/fit-manifest ledger copies, training membership, per-stat opportunity metadata (denominator/scope/unit/source field, consumed fields/source IDs/revisions/record/content hashes, label revisions, observed times, ledger digests and binding, evidence kind, authority and fixture flags), and enforce the estimator/ledger pair. Authority claims require an independent retained-evidence verifier; without one, strict loads fail closed and ordinary diagnostic loads downgrade the opportunity authority state and withhold unverified real-claim heads in favor of the existing per-minute fallback. Valid synthetic/diagnostic ledgers remain explicit and usable for diagnostic prediction; production per-minute fallback for missing opportunity sources is unchanged.

## 2. Changed files

| Path | Change |
| --- | --- |
| `fantasy_projections/opportunity_denominator.py` | `ledger_entry` adds `realizedEventCount`; new `_ledger_entry_reason`, `_verify_ledger_authority_entry`, `audit_opportunity_consumed_ledger` and `validate_opportunity_ledger_metadata`; strengthened `validate_ledger_binding` revalidates identity/scope/stat denominator/consumed field/game-count value/informative zero/event subset/source IDs/hashes/observed time/label revision/fit cutoff/duplicate rows/byStat summaries and authority verification. |
| `fantasy_projections/ml_counts.py` | `CountHeadModel.load_artifact` accepts optional `opportunity_evidence_verifier`; revalidates ledger + metadata before loading/applying heads, enforces estimator/ledger pairs, downgrades unverified authority claims (strict fail-closed) and withholds their heads for per-minute fallback; `_opportunity_head_allowed` guard in `_predict_stat`; fit/load authority-state flags; additive authority/ledger-revalidation metadata in prediction provenance, `model_summary` and `artifact_payload`. |
| `fantasy_projections/ml_counts_oof.py` | Same D22 loader/metadata/authority/head-pair enforcement in `_populate_model_from_payload`, `load_fold_artifact`, `FoldCountHeadModel.load_artifact` and `verify_fold_artifact` (all accept optional `opportunity_evidence_verifier`); withheld-head handling in array validation; guard in fold `_predict_stat`; fit authority-state flags; additive metadata in `_enrich_result`, provenance, `fold_summary` and `artifact_payload`. |
| `fantasy_projections/test_d22_consumed_opportunity_revalidation.py` | New focused regression module (10 tests) covering the reproduction, both loaders, ordinary valid diagnostics, authority seam, and every edge case below. |

No database schema or migration was added or changed. No existing test module or fixture file was modified.

## 3. Implementation contract

- **Unchanged existing contract versions:** `c20-opportunity-denominator-1`, record `c20-opportunity-evidence-1`, ledger `c20-opportunity-consumed-ledger-1`, definitions `c20-source-native-denominators-1`. `AUTHORITATIVE_OPPORTUNITY_SOURCE_AVAILABLE` remains `False`.
- **Additive ledger entry field:** `realizedEventCount` (nonnegative integer or `null` for older entries) is written by `ledger_entry` from the resolved evidence; `entrySha256`/`entriesSha256`/`ledgerSha256` continue to cover the full serialized content. Existing positive-exposure entries without `realizedEventCount` remain structurally loadable as non-authoritative diagnostics; a zero-exposure entry without a retained realized-event count is rejected as unverifiable (`opportunity_consumed_ledger_zero_events_unverified`), and authority verification must supply/verify the realized event count when absent.
- **`od.audit_opportunity_consumed_ledger(ledger, *, fit_cutoff=None, source_verifier=None)`** returns a detailed result with `valid`, `reason`, `ledgerSha256`, `fitCutoff`, `entryCount`, `authoritativeEntryCount`, `fixtureEntryCount`, `claimsRealAuthority`, `authorityVerified`, `authorityWithheld`, `authorityReason`, `derivedEvidenceKind`, `byStat`, `rejectionReasonsByStat`.
- **Per-row revalidation (all failures reject as `invalid_opportunity_ledger` in loaders):**
  - versions, entry digest, stat supported (`tov`/unknown forbidden), stat-specific denominator key, source-native field, scope, `game_count` unit, allowed `consumedField`;
  - finite nonnegative integer game-count `value`; boolean `informativeZero` consistent with zero value/nonzero value; `realizedEventCount` nonnegative integer, non-zero realized events cannot accompany zero exposure, and realized events cannot exceed exposure (`opportunity_consumed_ledger_subset_bounds_violation`);
  - complete contract-scope identity (`gameId`, `playerId`, `targetDate`, `teamId` or `opponentTeamId` for opponent-team scope), valid `outcomeId`;
  - exact non-date-only `labelRevisionKnownFrom` and 64-hex `labelRevisionSha256`; `labelRevisionKnownFrom <=` fit cutoff allowed boundary;
  - non-placeholder `sourceId`/`sourceRevisionId`, non-zero 64-hex `sourceRecordSha256`/`contentSha256`;
  - exact non-date-only `observedAt`/`effectiveAvailability`, `effectiveAvailability >= observedAt`, both `<=` fit cutoff allowed availability;
  - evidence-kind/fixture/verification/authority flag consistency; fixture rows can never claim `sourceVerified`/`opportunityAuthority`;
  - duplicate rows rejected by duplicate `entrySha256`, duplicate `(stat, outcomeId)`, or duplicate `(stat, gameId, playerId, targetDate)`;
  - ledger-level `fitCutoff` required, valid, equal to the loader/artifact resolved cutoff and every entry `fitCutoff`; `entryCount`, `definitionVersion`, `labelRevisionField`, repository authority flag and recomputed `byStat` summaries must match.
- **Metadata cross-check (`od.validate_opportunity_ledger_metadata`):** payload and fit-manifest ledger copies must both be present and canonical-identical to the validated ledger; manifest/payload ledger digests and payload binding summary must match; fit-manifest/payload authority flags and evidence kind must equal ledger-derived values; artifact synthetic flags cannot claim authority; every consumed `outcomeId` must be in `fitManifest.trainingOutcomeIds` when present; each per-stat opportunity metadata row must match ledger `byStat` denominator/scope/unit/source field, ledger SHA, cutoff, entries hash, consumed fields/source IDs/revisions/record/content hashes/label-revision/observed-at values, fixture flag, authority/support and available-row support.
- **Authority seam and downgrade:** any row with `opportunityAuthority=True` requires `source_verifier(binding)` returning `{"verified": True, ...}` matching `sourceId`, `sourceRevisionId`, `sourceRecordSha256`, `contentSha256` and supplied identity/stat/denominator/unit/value/observedAt/outcomeId/label/fit/realized-event fields. Without a verifier (or on verifier refusal/error/mismatch):
  - `require_authoritative=True` raises `ConsumerEvidenceError("opportunity_authority_unverified", ...)`;
  - ordinary diagnostic load sets `model.opportunity_authority=False`, `opportunity_authority_claimed=True`, `opportunity_authority_verified=False`, `opportunity_evidence_kind="unverified_real_claim"`, records `opportunity_authority_reason="opportunity_ledger_authority_requires_retained_evidence"`, marks affected metadata unavailable with `opportunity_authority_requires_retained_evidence_per_minute_fallback`, and skips loading their estimator arrays so prediction uses the per-minute fallback;
  - with a verifying retained-evidence callback, authority is `True`, kind `verified_real`, and the opportunity head remains applicable.
- **Loader API additions:** optional keyword `opportunity_evidence_verifier=None` on `CountHeadModel.load_artifact`, `FoldCountHeadModel.load_artifact`, `load_fold_artifact` and `verify_fold_artifact`; existing positional/keyword behavior is preserved. Additive authority metadata keys: `opportunityAuthorityClaimed`, `opportunityAuthorityVerified`, `opportunityAuthorityReason`, `opportunityLedgerRevalidated` in model/prediction/fold/artifact metadata; `opportunityAuthority`, `opportunityLedgerSha256`, `opportunityEvidenceKind`, `opportunityLedger`, and existing per-stat fields are preserved.
- **Estimator/ledger pairing:** an available opportunity metadata head requires its `opp_count_<stat>` array; estimator arrays are forbidden for unavailable/unsupported stats; `opp_denom_<stat>` requires the count estimator and must match `denominatorModelFitted`; opportunity arrays without any ledger are rejected as `missing_opportunity_consumed_ledger`.

## 4. Verification commands and results

All commands used the pinned Python `/home/aether/Documents/fantasy/fantasy-projections/fantasy_projections/.venv/bin/python`, `OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 NUMEXPR_NUM_THREADS=2 PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=.` from the track root.

- **Static compile:** `PYTHONPYCACHEPREFIX=/tmp/opencode/d22-pycache <python> -m py_compile fantasy_projections/opportunity_denominator.py fantasy_projections/ml_counts.py fantasy_projections/ml_counts_oof.py fantasy_projections/test_d22_consumed_opportunity_revalidation.py` → `PY_COMPILE_OK`.
- **New D22 regression tests:** `<python> -m unittest fantasy_projections.test_d22_consumed_opportunity_revalidation -v` → `Ran 10 tests in 26.180s`, `OK`.
- **Closest related existing modules (focused, not full suite):** `<python> -m unittest fantasy_projections.test_d22_consumed_opportunity_revalidation fantasy_projections.test_opportunity_denominator_c20 fantasy_projections.test_ml_counts fantasy_projections.test_ml_counts_case_eligibility fantasy_projections.test_ml_counts_oof` → `Ran 87 tests in 395.425s`, `OK`. (C20 coverage, both count loaders/fit producers, C19b case eligibility, count OOF fit/prediction/artifact regression.)
- **Patch generation and application verification:**
  - `python3 .../subagent_work/d-goal-tools/make_patch.py <baseline> <track> implementation/goal-corrective-d22-patch-20261226-023322.diff` → `wrote ... (126806 bytes); 4 changed files` (`ml_counts.py`, `ml_counts_oof.py`, `opportunity_denominator.py` modified; `test_d22_consumed_opportunity_revalidation.py` added).
  - `sha256sum implementation/goal-corrective-d22-patch-20261226-023322.diff` → `2fbad46c599168393d33d31c976b7956d1a19ba6c463765c3ce446fadd2debf6`.
  - Fresh copy: `rm -rf /tmp/opencode/d22-applycheck && cp -a <baseline> /tmp/opencode/d22-applycheck && cd /tmp/opencode/d22-applycheck && git apply --check <patch>` → no output, exit 0 (`APPLY_CHECK_OK`); `git apply <patch>` then `diff -r fantasy_projections <track>/fantasy_projections` → no output (`DIFF_MATCH_OK`).
- **Main DB unchanged:** `sha256sum data/player-projections.sqlite3` → `f548e75e8bcf843764383670bcb01f878059915d5e4576bc40f0d13901cf01b3` (matches baseline manifest). No main source, plan, DB, baseline or other-track files were modified.

## 5. Regression coverage

`test_d22_consumed_opportunity_revalidation.py` (10 tests, synthetic/contract-only):

1. `test_reproduction_negative_ast_exposure_and_2099_observation` — ordinary save/load of the diagnostic fold head with `-7` AST exposure and 2099 observation (hash-consistent ledger and claimed authority) rejected by both loaders; positive-count/2099-only ledger rejected with `observed_after_cutoff`; direct `CountHeadModel` loader rejects negative/future ledger.
2. `test_valid_synthetic_diagnostics_and_per_minute_fallback_roundtrip` — valid fold and direct synthetic diagnostics explicit (`opportunityAuthority=False`, claimed/verified false, kind `synthetic_fixture`, ledger revalidated, fixture metadata labels, predictions keep per-minute/diagnostic metadata); empty-opportunity production artifact loads and predicts per-minute fallback.
3. `test_mismatched_source_identities_and_metadata_claims_rejected` — ledger `sourceId` drift vs per-stat metadata source lists; metadata-only source list tamper; payload/fit-manifest ledger copy drift; payload binding tamper; hash-consistent fixture ledger claiming authority rejected (never loaded as authoritative).
4. `test_missing_fit_cutoff_and_cutoff_mismatch_rejected` — ledger `fitCutoff` missing, entry `fitCutoff` missing, ledger/entry cutoff differing from the artifact cutoff.
5. `test_impossible_zero_subset_bounds_and_stale_correction_rejected` — zero exposure without informative zero, zero exposure with positive realized events, zero exposure without realized count, exposure smaller than realized events, genuine 0/0 informative zero accepted; observed/effective availability after cutoff, label revision after cutoff, availability before observedAt rejected.
6. `test_wrong_stat_field_unit_and_source_identities_rejected` — wrong `consumedField`, denominator, source-native field, scope, `per100` unit, `tov`, unknown stat, blank/placeholder source IDs/revisions, invalid/zero source/content digests, missing identity field; loader rejection of wrong-unit ledger.
7. `test_duplicate_rows_and_outcomes_rejected` — exact duplicate entry, duplicate outcome under changed revision, duplicate stat identity under different outcome ID, loader-level duplicate rejection.
8. `test_missing_estimator_ledger_pair_rejected` — both ledger copies removed, fit-manifest ledger missing, payload ledger missing, count estimator missing (fold and direct loaders), denominator estimator missing when metadata says fitted, estimator present while metadata says unavailable.
9. `test_resolved_earlier_fixture_and_authority_requires_retained_evidence` — late snapshot correction resolved by genuinely earlier matching revision accepted with `lateClaimsIgnored=1`; late-only rejected `verified_opportunity_after_fit_cutoff`; authority ledger rejected without retained verifier, accepted with matching verifier, rejected on verifier mismatch/refusal/error; subset-bound verification of `realizedEventCount`.
10. `test_loader_rejects_unverified_authority_and_accepts_retained_verifier` — engineering real-shaped fold fixture (synthetic verifier seam only): diagnostic load downgrades unverified authority to `unverified_real_claim`, withholds the head and predicts per-minute fallback with explicit reason; strict load raises `opportunity_authority_unverified`; supplied retained-evidence verifier restores verified authority and available head.

## 6. Limitations, handoff and merge instructions

- **No real authoritative opportunity source exists in this repository.** `AUTHORITATIVE_OPPORTUNITY_SOURCE_AVAILABLE=False`; all tests are synthetic/contract or engineering-seam fixtures and never confer real authority, activation or release qualification. A real authority claim needs an independent retained source/verifier wired by the reviewer/integration coordinator.
- **Dependencies and ordering:**
  - **D02 (source authority):** D22 implements against the documented independent-verifier contract (`source_verifier(binding)` returning verified matching identity fields). Once D02's retained-source adapter/verifier is merged, wire it into `opportunity_evidence_verifier` at count-artifact load/consumer call sites; do not promote stored `opportunityAuthority`/`sourceVerified` flags without that verifier. D22's ledger audit revalidates retained structural fields; D02 owns broader source authority conventions.
  - **D17 (strict artifact loading):** D22 does not edit `ml_replay.py`. Both count loaders continue to forward `origin`/`require_authoritative` to `ml_replay.load_artifact`; D22's strict check fires for opportunity authority claims as well. After D17 merges, ensure strict/no-origin loads still reach the count loader (or pass `opportunity_evidence_verifier` through any new wrapper) and rerun D22 tests with D17's strict-loader changes.
  - **D23 (donor resolution):** independent files/modules; no hunk overlap. Merge D22 and D23 independently as roadmap directs, then validate both in the composed fallback/package consumer.
  - **Final candidate export/package checks (C07/C19/C24/D04c/D06):** rerun count export/load and candidate-package checks after merge. The additive `realizedEventCount` ledger field changes ledger/entry digests for newly fitted heads; regenerate/verify affected diagnostic manifests as needed. Older positive-exposure C20 ledgers without `realizedEventCount` remain loadable as non-authoritative diagnostics, but any legacy informative-zero ledger without a retained realized-event count is now rejected and must be re-exported or verified against retained evidence.
- **Shared-file collision points:** `opportunity_denominator.py` (`ledger_entry`, new audit/metadata helpers, `validate_ledger_binding`); `ml_counts.py` (`__init__`, `_eligible_training_rows`, `_opportunity_head_allowed`, `_predict_stat`, prediction metadata/provenance, `artifact_payload`, `model_summary`, `load_artifact`); `ml_counts_oof.py` (same concepts in `fit_fold_count_head` flags, `_predict_stat`, `_enrich_result`, `fold_summary`, `artifact_payload`, `_populate_model_from_payload`, `load_fold_artifact`, `verify_fold_artifact`). Reconcile at function level if other D tracks touch these files; preserve new verifier keyword and metadata keys.
- **Coordinator must rerun:** D22 new tests; `test_opportunity_denominator_c20`; `test_ml_counts`; `test_ml_counts_case_eligibility`; `test_ml_counts_oof`; D02/D17 integration strict-load tests; D23/composed fallback and final candidate export checks; full suite in a writable integrated tree. No migration rehearsal is required (no schema changes).
- **Portable reproduction command (from any tree root with the D22 code installed):**
  `OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 NUMEXPR_NUM_THREADS=2 PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=. <pinned-python> -m unittest fantasy_projections.test_d22_consumed_opportunity_revalidation.D22ConsumedOpportunityRevalidationTests.test_reproduction_negative_ast_exposure_and_2099_observation -v`
- **Cleanup:** removed `/tmp/opencode/d22-probe.py`, `/tmp/opencode/d22-repro.py`, `/tmp/opencode/d22-repro-before.txt`, `/tmp/opencode/d22-repro-after.txt`, `/tmp/opencode/d22-related-tests.log`, `/tmp/opencode/d22-pycache`, `/tmp/opencode/d22-applycheck` and track `__pycache__`; no temporary databases or probe artifacts remain in the track. Main DB, backup, frozen baseline and other tracks untouched.

Only this report and `implementation/goal-corrective-d22-patch-20261226-023322.diff` were written in main `implementation/`; no main source, plan, DB or other-track edits were made.
