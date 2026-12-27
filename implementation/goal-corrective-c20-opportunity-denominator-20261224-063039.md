# C20 — Genuine opportunity denominators, units and consumed-source ledger

**Assignment:** C20 (second post-merge corrective goal; [brief](../plan/corrective-second-followup/c20-opportunity-denominator.md), [audit](audit-candidate-training-and-retention-20261223-172815.md#c20--opportunity-count-head-treats-the-observed-event-count-as-its-own-denominator-high)).
**Status:** implementation complete in isolated track; no activation; no main/plan/shared-existing edits.
**Contract versions:** `c20-opportunity-denominator-1`, record `c20-opportunity-evidence-1`, ledger `c20-opportunity-consumed-ledger-1`, definitions `c20-source-native-denominators-1`.
**Baseline:** `fantasy_projections/subagent_work/fantasy-projections-baseline-goal-corrective-c-20261223-180348`, run stamp `20261223-180348`, baseline manifest SHA-256 `0d295938a104956e41ee19c0c7dc0aa06992875be6cfeb6d9cd0e7118bc28f05`, backup DB SHA-256 `0b3f8b7a8205bc03312904da81fcfafc675606450a8d447ca5ff39330f621987`, main DB raw SHA-256 `a5f342656247c9b13bef61624edf07a6d06453a551af69b5c4ab7b5f8128418e` (both unchanged after run).
**Track:** `fantasy_projections/subagent_work/fantasy-projections-track-goal-corrective-c20-20261223-180348`.
**Focused patch:** `implementation/goal-corrective-c20-patch-20261224-063039.diff` (SHA-256 `15291abf7803c920066bd47ac9d5de198eba521abd8b73913ad2c71484d71248`; 6 own-slice files, 250,674 bytes).
**Shared contract/fixture/manifest:** `fantasy_projections/subagent_work/fantasy-projections-goal-corrective-c-shared-20261223-180348/contract/c20-*`, `fixtures/c20/*`, `manifest/c20-opportunity-denominator-manifest-20261224-063039.json` (+ `.sha256`).

## 1. Scope and defect fixed

Before C20, `ml_counts_oof._opportunity_value_from_outcome` searched `[stat, denominator key, aliases]` in opportunity containers and at outcome root. For each ast/oreb/dreb/stl/blk, a row containing only `{stat: 4, opportunityVerified: True, opportunityAvailableAt: '2026-10-01T12:00:00Z'}` returned `(4.0, None)`. `ml_counts.outcome_opportunity_exposure` had the same defect. `Per100` aliases were also accepted as game-count exposure; `opportunityVerified` plus a dimensional cutoff was trusted without source identity, digest, units, identity binding, subset sanity or consumed-source ledger; and inference could directly convert a per-100 feature to `feature * minutes / 48`.

Implemented in this slice:

- New stdlib leaf module `fantasy_projections/opportunity_denominator.py`:
  - Source-native contracts for ast (`potentialAssists`, player-game count), oreb/dreb (shared provider total `reboundChances` with documented shared-definition conversion context; both separate realized subsets), stl (`opponentLiveBallTurnovers`, opponent team-game count), blk (`opponentNearRimFga`, opponent team-game count) and tov (unsupported; per-minute only). Each contract records source field, PROVIDER definition, scope/scope fields, unit (`game_count`), subset rule, and prohibited/rate predictor fields.
  - Structured record validation (`extract_opportunity_exposure`, `inspect_opportunity_evidence`, `resolve_opportunity_stat_evidence`): canonical root keys only; typed per-stat shorthand only with `keySemantics="per_stat_canonical_denominator"`, matching `statDefinitions`, explicit game-count units and source proof; never target-stat fields or legacy aliases; source id/revision/record SHA-256, observed availability (non-date-only, `<= cutoff`), canonical game/player/team/date/opponent identity, unit checks, value finiteness/nonnegativity/integrality/subset checks, and canonical `contentSha256` binding values/units/identity/revision/observed timestamp.
  - Rejections: negative/nonfinite/nonnumeric/noninteger counts, zero opportunities with positive events, impossible denominator smaller than verified realized events, unknown-event zero opportunities, missing/ambiguous/conflicting denominator fields, Per100/rate units (`per100` retained as predictor/per-minute fallback only; verified-possession conversion rejected because no documented training+inference conversion exists), identity/digest/availability mismatches, legacy containers, fixture-real conflicts, and unverified real claims.
  - Genuine zero-opportunity / verified-zero-event rows are informative zeros `(0.0, None)`: retained in the ledger with `informativeZero=true`, zero Poisson exposure weight in event-rate fitting (never divides by zero or invents exposure), and the per-minute head is retained when no positive-exposure rows exist.
  - Fail-closed independent source verification seam: real/unmarked records require `source_verifier(binding)` returning verified matching identity fields; no verifier rejects `opportunity_source_unverified`. Fixture markers always override verification and never confer authority. Current main has no authoritative opportunity source (`AUTHORITATIVE_OPPORTUNITY_SOURCE_AVAILABLE=False`), so strict real opportunity heads remain unavailable.
  - Snapshot/attached/supplied/passed claim resolution: agreeing available revisions are accepted; disagreeing available revisions reject `opportunity_source_revision_conflict`; invalid claims mixed with valid claims reject `opportunity_evidence_conflict_unverifiable`; a late-observed correction is ignored only when an earlier matching revision is available at cutoff, otherwise rejected `verified_opportunity_after_fit_cutoff`.
  - Consumed-source ledger (`ledger_entry`, `build_opportunity_consumed_ledger`, `ledger_binding_summary`, `validate_ledger_binding`): exact consumed stat field/value/unit/scope, canonical identity, label revision (`revisionKnownFrom` + digest), observed availability, fit cutoff, source id/revision/record hash, content hash, evidence kind/authority/verification and per-entry/per-ledger digests + per-stat summaries + rejection reasons.
  - Contract fixture builder `build_opportunity_record` computes source/content hashes (synthetic fixtures explicitly marked).

- `fantasy_projections/ml_counts_oof.py`:
  - `_opportunity_value_from_outcome`, `outcome_has_opportunity_evidence`, `extract_verified_opportunity_exposure` now delegate to C20 canonical validation (audit regression returns missing source/denominator, not 4.0).
  - `_select_training_rows` inspects snapshot/supplied/passed opportunity claims, uses `od.resolve_opportunity_stat_evidence` with `require_independent_source=True`, allows fixture/diagnostic records only for explicitly synthetic-only/diagnostic artifacts, records `eligibleRowsByStat`, `verifiedRowsByStat`, `informativeZeroRowsByStat`, `rejectedReasonsByStat` and builds/attaches the consumed ledger and compact binding.
  - `_fit_strict_opportunity_head`: fits only verified eligible positive-exposure rows; handles informative zeros explicitly; fits team-game denominators directly in team-game count units (no player-minute scaling) and player-game denominators as exposure/minute times sampled exposure; removes direct per100 feature denominator fallback (predictor-only reporting retained); metadata includes denominator contract/unit/scope, ledger hashes, source/hash/label-revision/observed-at bindings, evidence kind/authority, rejection reasons and `opportunityActivationAllowed=False`/`defaultModelUnchanged=True`.
  - `fit_fold_count_head` / `fit_fold_count_oof_bundle`: thread optional `opportunity_source_verifier` seam; attach `opportunityConsumedLedger`, `opportunityConsumedLedgerSha256`, `opportunityEvidenceKind`, `opportunityAuthority` to fit manifest; preserve ledger/binding in model training metadata and artifact payload; load validates ledger digest/bindings and rejects legacy/fixture opportunity heads without a valid C20 ledger.
  - `_predict_stat`/`_enrich_result`: origin-known-feature + sampled-exposure denominator distributions in compatible `game_count` units with explicit team-game vs player-game formula; explicit per-minute fallback with reason; prediction metadata carries `opportunityLedger` binding+exact entries, per-stat consumed fields/source/record/content hashes, label-revision/observed-at bindings, `opportunityAuthority`, `predictedOpportunitiesGeneratedBeforeTargetOutcomes=True`, `targetGameOpportunitiesUsedAsPredictors=False`, `opportunityForecastInputs` flags and `opportunityActivationAllowed=False`.
  - Updated synthetic fixture builder to use explicitly synthetic-only structured opportunity records sized safely above realized events; kept original diagnostic fixtures explicitly non-real.

- `fantasy_projections/ml_counts.py`:
  - `OPPORTUNITY_SPECS` enriched with C20 contract versions, units/scopes, shared rebound definition, prohibited aliases and per-100 predictor policy; `outcome_opportunity_exposure` delegates to C20 validation (no target-stat/alias/per100 fallback).
  - `CountHeadModel._eligible_training_rows`/`fit` build verified opportunity rows and consumed ledger, attach ledger to consumer fit manifest extra and training metadata; `_fit_opportunity_head` uses same subset/zero/team-scope semantics and writes contract/unit/authority/ledger metadata; `_predict_stat`/`_batch_predict_stat` use compatible-unit denominator forecast or explicit per-minute fallback and never convert per100 features directly; artifact payload/load preserve/validate ledger and reject legacy opportunity heads without valid ledger.
  - No module/candidate/artifact version bump; existing scoring, exposure and box-representation contracts unchanged; additive metadata only.

- Tests: new `test_opportunity_denominator_c20.py` (10 tests) covering audit regression all heads, valid canonical/root/typed shorthand, informative zero/invalid counts, aliases/conflicts/per100 with/without verified possessions/identity/missing source/digest/late corrections, verifier fail-closed/override/conflict/late resolution, diagnostic fit ledger membership/prediction metadata/artifact round-trip/tamper rejection, independent-verifier real-claim fit membership (test-only seam), strict authoritative rejection of fixture/source-unverified claims, and ml_counts ledger/legacy path. Updated existing count fixture/tests to structured synthetic records and predictor-only per100 expectation.

No database schema/migration changes. No gate/model approval or activation from synthetic opportunity data.

## 2. Reproduction before/after

Exact probe (temporary copy `/tmp/opencode/c20-probe/baseline.sqlite3` was created for DB checks and cleaned; no DB writes):

```bash
cd .../fantasy-projections-track-goal-corrective-c20-20261223-180348
OMP_NUM_THREADS=2 PYTHONDONTWRITEBYTECODE=1 PYTHONPYCACHEPREFIX=/tmp/opencode/c20-pycache \
  /home/aether/Documents/fantasy/fantasy-projections/fantasy_projections/.venv/bin/python - <<'PY'
from fantasy_projections import ml_counts_oof as mo, ml_counts as mc
for stat in ("ast","oreb","dreb","stl","blk"):
    row = {stat: 4, "opportunityVerified": True, "opportunityAvailableAt": "2026-10-01T12:00:00Z"}
    print(stat, "oof", mo.extract_verified_opportunity_exposure(row, stat, cutoff="2026-10-02"), "legacy", mc.outcome_opportunity_exposure(row, stat))
PY
```

Before (baseline, identical probe):
```
ast oof (4.0, None) legacy 4.0
oreb oof (4.0, None) legacy 4.0
dreb oof (4.0, None) legacy 4.0
stl oof (4.0, None) legacy 4.0
blk oof (4.0, None) legacy 4.0
```

After (track):
```
ast oof (None, 'opportunity_denominator_source_record_missing') legacy None
oreb oof (None, 'opportunity_denominator_source_record_missing') legacy None
dreb oof (None, 'opportunity_denominator_source_record_missing') legacy None
stl oof (None, 'opportunity_denominator_source_record_missing') legacy None
blk oof (None, 'opportunity_denominator_source_record_missing') legacy None
```

Shared fixture probe (`c20_repro_probe.py`) result: `all 36 synthetic contract fixture cases passed`, `syntheticOnly=true notRealEvidence=true activationAllowed=false`. Covers valid counts, typed shorthand, ambiguous nested aliases, conflicts, per100 with/without verified possessions, identity mismatch, fake verified flag/timestamp, missing source/hash, digest mismatch, late correction, zero/zero informative zero, zero/positive, negative/nonfinite/noninteger/impossible counts, unverified real claim, fixture-marker authoritative rejection, and snapshot/external conflict + late-resolution examples.

## 3. Changed files, functions, schema/API

Track files and hashes (all in focused patch):
- `fantasy_projections/opportunity_denominator.py` (new; SHA-256 `e087b9bbdbde875a31449ff1a7d2116ec6ed099a3ce374980d9e772acddf4a1d`): contracts/validation/ledger API listed above; constants `CONTRACT_VERSION`, `RECORD_CONTRACT_VERSION`, `LEDGER_VERSION`, `DENOMINATOR_DEFINITION_VERSION`, `AUTHORITATIVE_OPPORTUNITY_SOURCE_AVAILABLE=False`.
- `fantasy_projections/ml_counts_oof.py` (SHA-256 `f4ff8bbbcb1f38fffdb2aa7d726d013b70ec88514bf044b48d054d97e134dfbf`): functions `_opportunity_value_from_outcome`, `outcome_has_opportunity_evidence`, `extract_verified_opportunity_exposure`, `_select_training_rows`, `_strict_opportunity_metadata_base`, `_fit_strict_opportunity_head`, `fit_fold_count_head`, `fit_fold_count_oof_bundle`, `FoldCountHeadModel._predict_stat`, `_enrich_result`, `fold_summary`, `artifact_payload`, `_populate_model_from_payload`, `build_synthetic_fold_fixture`.
- `fantasy_projections/ml_counts.py` (SHA-256 `599213d2f75f8e2fba482c4bc0fdc34ba11f627d716bb71e5677b19b1a57e9cf`): `OPPORTUNITY_SPECS`, `outcome_opportunity_exposure`, `CountHeadModel._eligible_training_rows`, `_opportunity_metadata_base`, `_fit_opportunity_head`, `fit`, `_predict_stat`, `_batch_predict_stat`, `artifact_payload`, `load_artifact`, `fit_count_model`.
- `fantasy_projections/test_opportunity_denominator_c20.py` (new; SHA-256 `a2b0a2f8c76182da977c08fa2d3e7c564076d281e2ac791accd606bfecf3794f`).
- `fantasy_projections/test_ml_counts.py` (SHA-256 `50e45fa9e5941d7b8b4f40d0dc3396adc3373968214ce229d5f901a0e0c6cab0`): structured synthetic opportunity records; predictor-only per100 fallback assertion.
- `fantasy_projections/test_ml_counts_oof.py` (SHA-256 `23ffd1d555d47a25c4c159536419e4d57a2365bb02fe7e1d40a3a399b07ad221`): structured fixture marker; missing-availability test removes record observedAt too.

Schema/API additions (additive; existing versions unchanged):
- `OPPORTUNITY_SPECS[stat]` adds contract/unit/scope/teamGame/shared/prohibited alias/definition fields; existing `key`, `denominator`, `feature`, `description` preserved.
- Fit manifest adds `opportunityConsumedLedger`, `opportunityConsumedLedgerSha256`, `opportunityEvidenceKind`, `opportunityAuthority` (extra fields preserved by existing fit-manifest validator).
- Artifact payload adds `opportunityLedger`, `opportunityLedgerBinding`, `opportunityLedgerSha256`, `opportunityEvidenceKind`, `opportunityAuthority`, `opportunitySummaryData` (and full ledger remains inside `fitManifest`); load validates digests/binding/version/unit/stat and rejects legacy/fixture opportunity head without valid ledger.
- Prediction metadata adds `opportunityLedger` (binding + exact entries), `opportunityEvidenceKind`, `opportunityAuthority`, `opportunityLedgerSha256`, `predictedOpportunitiesGeneratedBeforeTargetOutcomes=True`, `opportunityForecastInputs`, `opportunityActivationAllowed=False`, `defaultModelUnchanged=True`, `authoritativeOpportunitySourceAvailableInRepository=False`; perStat adds denominator contract/version/unit/scope, consumed fields/source/revision/record/content/label-revision/observed-at bindings, origin-known-only flags, and team-game/player-game denominator distribution labels. Existing metadata keys preserved.
- `ml_counts_oof.extract_verified_opportunity_exposure` keeps signature with optional keyword additions (`source_verifier`, `allow_fixture`, `require_independent_source`, `expected_identity`, `realized_event_count`); `ml_counts.outcome_opportunity_exposure` adds optional `cutoff`, `source_verifier`, `require_independent_source`.

## 4. Exact commands and results

Targeted suite (pinned venv, threads=2, deterministic pycache under `/tmp/opencode`):
```bash
cd .../fantasy-projections-track-goal-corrective-c20-20261223-180348
OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2 PYTHONDONTWRITEBYTECODE=1 \
PYTHONPYCACHEPREFIX=/tmp/opencode/c20-pycache PYTHONPATH=. \
/home/aether/Documents/fantasy/fantasy-projections/fantasy_projections/.venv/bin/python -m unittest \
fantasy_projections.test_opportunity_denominator_c20 fantasy_projections.test_ml_counts \
fantasy_projections.test_ml_counts_oof fantasy_projections.test_ml_scoring_line -v
```
Result: `Ran 83 tests in 68.819s`, `OK (skipped=1)` (skip is existing stale legacy real-head artifact expectation in `test_ml_scoring_line`).

New C20 tests alone (final): `Ran 10 tests in 6.797s`, `OK`.

Full suite (all test modules enumerated from `fantasy_projections/test_*.py`):
```bash
MODULES=$(ls fantasy_projections/test_*.py | sed 's#/#.#g; s#\.py$##' | tr '\n' ' ')
OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2 NUMEXPR_NUM_THREADS=2 \
PYTHONDONTWRITEBYTECODE=1 PYTHONPYCACHEPREFIX=/tmp/opencode/c20-pycache PYTHONPATH=. \
/home/aether/Documents/fantasy/fantasy-projections/fantasy_projections/.venv/bin/python -m unittest $MODULES
```
Result on the final core implementation (before the last additive typed-container test case): `Ran 1169 tests in 560.801s`, `FAILED (failures=1, errors=5, skipped=7)`; all 6 non-passing tests are in `test_ml_replay_runner` (`FixtureBundleAndPortabilityTest`/`ValidationAndBoundaryTest`) and fail with `PermissionError`/`FileNotFoundError` writing under `implementation/` because the isolated track/baseline `implementation/` tree is read-only (`shutil.copytree` preserves read-only fixture permissions). Baseline reproduces the same failure (verified: baseline single test `test_fixture_rejected_for_actual_runs_and_real_evidence_required` fails with `PermissionError` on `/tmp/a06a-actual-*/bundle/fake-real-manifest.json`). All other 1156 tests passed + 7 skipped; no C20/count/scoring failure.

`py_compile`: `PY_COMPILE_OK` for all six changed/new Python files.

Baseline DB unchanged: `sha256sum .../baseline/.../player-projections.sqlite3` = `0b3f8b7a...`; main DB unchanged `a5f34265...`. Temporary probe DB copy `/tmp/opencode/c20-probe` and probe/probe logs cleaned after run; no main/plan/shared-existing edits.

## 5. Fixtures and manifest hashes

Shared files under `fantasy_projections/subagent_work/fantasy-projections-goal-corrective-c-shared-20261223-180348/`:
- `contract/c20-opportunity-denominator-contract.json` — SHA-256 `1dd6876bce277c66f6cf14d3050946b5ae657a878852731ce53964e073af643d` (23,461 bytes)
- `contract/c20-opportunity-denominator-contract.md` — SHA-256 `e52ff900fb111bfa996655d6ddffbeb995b9a346a394e0a59f8a8dbbf1425f2d` (12,951 bytes)
- `fixtures/c20/README.md` — SHA-256 `ceca0afb7509c1e443801d670f0c6f8148ba8147d2f95b9819c50eff20ac05cf` (1,112 bytes)
- `fixtures/c20/c20-opportunity-denominator-fixture.json` — SHA-256 `bd836d8a4411ba839ba18944b5ab219df1102776423cd38ac7d5d53a1e6f9818` (74,524 bytes; 36 synthetic cases)
- `fixtures/c20/c20_repro_probe.py` — SHA-256 `f560873afb609940c9419597838ac2065b949db698c85a5852f08f001b82757e` (3,105 bytes)
- `manifest/c20-opportunity-denominator-manifest-20261224-063039.json` — SHA-256 `0719c92bb764960ff0e3110c2632ecc1176de1b4bbc38ea53f0f6837be6d951e`
- `manifest/c20-opportunity-denominator-manifest-20261224-063039.json.sha256` — contains `0719c92b...  c20-opportunity-denominator-manifest-20261224-063039.json`

All fixture records carry `syntheticOnly=true`, `notRealEvidence=true`, `authoritativeEligible=false`, `activationAllowed=false`; fixture is contract-only.

## 6. Limitations and blockers

- **No authoritative real opportunity source exists in current main.** Advanced/opportunity table coverage is zero for default opportunity evidence; NBA Stats tracking `potentialAssists`/`reboundChances` are unavailable in the local environment (existing `advanced_stats.TRACKING_UNAVAILABLE`). Strict real opportunity heads therefore remain unavailable (fail closed `opportunity_source_unverified` / per-minute fallback); only explicitly synthetic diagnostic fixtures exercise opportunity-head code paths, and they can never grant authority or activation. A real source run requires a genuine provider archive plus an independent source verifier binding (source id/revision/record/content digest/observed availability) and reviewer real-evidence validation.
- **C19b shared changes were not yet published in shared when C20 completed.** C19b's isolated track has in-progress changes overlapping `ml_counts_oof.py` (`_select_training_rows` signature/body, `countHeadTrainingBinding`, `_validate_prediction_evidence`, artifact/load) and `test_ml_counts_oof.py`; integration must reconcile (see handoff below). C20 does not own C19b case/universe eligibility; C19b's case classifier must remain authority for case-level eligibility.
- **Full suite pre-existing environment artifact:** 6 `test_ml_replay_runner` failures are due read-only baseline/track `implementation/` fixture permissions (reproduced on baseline), not C20 code; rerun in a normal writable checkout/main tree if a clean full-suite green is required.
- No real model comparison or activation was performed; no synthetic opportunity data was used for gates/model approval.

## 7. Integration/consumer handoff

- **C19b (count training case eligibility):** merge C19b's canonical case/universe classification and diagnostic-fixture mode first; insert the C20 per-stat `od.resolve_opportunity_stat_evidence` block (including snapshot/supplied/passed claims, synthetic-only allow_fixture gating, source verifier threading) inside C19b's `_select_training_rows` opportunity block; preserve C19b's `countHeadTrainingBinding` and extend it (or add sibling fields) to bind `opportunityConsumedLedgerSha256`, `opportunityLedgerBinding`, `opportunityEvidenceKind`, `opportunityAuthority` and per-stat rejected reasons. Keep C20 ledger attachment on fit manifest after C19b binding validation or include ledger digest in the binding; preserve C19b's prediction `countHeadTrainingBindingSha256` metadata while adding C20 prediction ledger metadata. Merge C20 synthetic fixture records into C19b's updated tests (C19b test calls pass `snapshot["outcomes"]`; C20 structured records are preserved in snapshot). No shared C19b contract/fixture existed to consume; this is the agreed reconciliation seam.
- **C16c (absence/advanced/opportunity label consumers):** consume `extract_verified_opportunity_exposure` / `od.resolve_opportunity_stat_evidence` and `fixtures/c20/c20-opportunity-denominator-fixture.json`; never treat bare realized `ast/oreb/dreb/stl/blk` fields or per-100 rate fields as genuine game-count denominators; when real opportunity source is absent retain labelled per-minute/explanatory fallback and report blocker without promoting full-fantasy-score claims.
- **C01/C02/C24:** connect structural source verification to C01 source completeness/fixture classification and C02 independent source-identity verifier semantics (`source_verifier` seam); keep fixture markers overriding verifiers and C24 league/season/team identity scope. C20 record identity/unit/source contract is additive to C01 source maps (an opportunity record can be represented as a consumed source entry).
- **C07 / integration coordinator:** register `contract/c20-*`, `fixtures/c20/*` and `manifest/c20-*` in final live manifest checksums and re-run C20 audit regression + count/scoring tests after merge; rerun full suite in writable integrated tree; no activation or main default changes permitted.
