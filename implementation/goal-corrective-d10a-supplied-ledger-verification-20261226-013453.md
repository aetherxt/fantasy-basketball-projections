# D10a — Verify supplied lead-fit ledgers independently

- **Assignment:** D10a — Verify supplied lead-fit ledgers independently (`plan/next-model-improvements.md` lines 77–81; dispatch brief `implementation/goal-corrective-d-dispatch-brief-20261225-181422.md`).
- **Status:** implementation complete in isolated track; no main source/plan/DB edits; no candidate activation; no holdout/release authority conferred.
- **Baseline:** run stamp `20261225-181422`; baseline `fantasy_projections/subagent_work/fantasy-projections-baseline-goal-corrective-d-20261225-181422`; source tree SHA-256 `06697e766a6374be93e3655c5ffb99e4ddad8584ca7fd5cb6f9cc7c8a43f36dd`; plan SHA-256 `6cc08c85175fe881e3dec80a80f9b50f1386d06a0ad0868242137db95885d178` (from `implementation/goal-corrective-d-baseline-manifest-20261225-181422.json`).
- **Track:** `fantasy_projections/subagent_work/fantasy-projections-track-goal-corrective-d10a-20261225-181422`.
- **Focused patch:** `implementation/goal-corrective-d10a-patch-20261226-013453.diff` (SHA-256 `e64c01a9ca2f35f0064ed96f4dd28e96694af8defdf3cce5b80c63fc1bb0b2ab`, 115,603 bytes, 5 changed files).

## 1. Scope and defect fixed

Before D10a, `lead_calibration.fit_lead_artifact(..., ledger=<prebuilt>)` trusted the supplied ledger's own `authoritativeEligible`/`evidenceDispositionFull.authoritativeEligible` flags and `authoritativeEntries` after only model/scoring/cutoff/availableAt envelope checks. The C14 structural fixture (`_structural_release_ledger` passed through the public fit function) therefore returned an artifact with `authoritativeEligible=true`, `productionEligible=true`, `diagnosticOnly=false`, `structuralValidationOnly=false`, `fitStatus=authoritative_fit_pending_release`, and 144 usable rows, bypassing the ordinary C13 row/hash/PIT/timing/appearance/source-disposition checks entirely.

Expected/after: a supplied ledger in production mode is never qualified by its own flags or matching caller arguments. It must be independently verified through a trusted `ledger_verifier(binding)` that resolves the exact same inputs from a retained source; the resolved inputs are replayed through the shared C13 producer (`ledger_from_cases`), and the supplied ledger is accepted only when its recomputed consumed members, timestamped appearance/timing evidence, forecast/distribution hashes, scoring policy, PIT inputs, membership/counts/ledger hash, cutoff/scope and recomputed source disposition match exactly. Unverified supplied ledgers fail closed to an explicitly non-deployable diagnostic/pending artifact (`authoritativeEligible=false`, `productionEligible=false`, `diagnosticOnly=true`, `structuralValidationOnly=true`, zero usable rows, explicit blockers, no validated ledger identity). Explicit `diagnostic_mode=True` / `validation_mode="contract_fixture"` preserves labelled structural/diagnostic arithmetic through an explicitly inactive mode. A successfully verified ledger exports a deterministic `validatedLedgerIdentity` for D10b with `holdoutAuthority=false`, `holdoutVerified=false`, `releaseRequired=true`, `activationAllowed=false` — it does not confer holdout/release authority.

### Reproduction probe (baseline before vs track after)

Probe script (temporary `/tmp/opencode/d10a-repro.py`, removed after capture) constructs the C14 structural prebuilt ledger via `_structural_release_ledger(matching_fit_cases(audit_fixture()), ...)` and passes it to public `fit_lead_artifact(..., active=False)`.

```bash
cd <baseline-or-track>
OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 NUMEXPR_NUM_THREADS=2 \
  PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=. \
  /home/aether/Documents/fantasy/fantasy-projections/fantasy_projections/.venv/bin/python \
  /tmp/opencode/d10a-repro.py
```

Baseline (before, exit 0):

```json
{
  "authoritativeEligible": true,
  "productionEligible": true,
  "diagnosticOnly": false,
  "structuralValidationOnly": false,
  "fitStatus": "authoritative_fit_pending_release",
  "pending": false,
  "activationAllowed": false,
  "usableRows": 144,
  "nearTipSupported": true,
  "validatedLedgerIdentity": false,
  "suppliedLedgerVerificationVerified": null,
  "blockersSample": []
}
```

Track (after, exit 0):

```json
{
  "authoritativeEligible": false,
  "productionEligible": false,
  "diagnosticOnly": true,
  "structuralValidationOnly": true,
  "fitStatus": "PENDING_AUTHORITATIVE_LEAD_OUTCOME_SUPPORT",
  "pending": true,
  "activationAllowed": false,
  "usableRows": 0,
  "nearTipSupported": false,
  "validatedLedgerIdentity": false,
  "suppliedLedgerVerificationVerified": false,
  "blockersSample": [
    "missingActual", "missingCompletionEvidence", "missingDistribution",
    "missingLeague", "missingScoringPolicy"
  ]
}
```

Implemented:

- **`fit_lead_artifact` supplied-ledger branch** (`lead_calibration.py`): new `ledger_verifier` keyword; production supplied ledgers call `verify_supplied_ledger` and use only the independently resolved canonical ledger when verified. Unverified production supplied ledgers are forced pending/diagnostic/structural with explicit `suppliedLedgerVerification` and blockers; explicit `diagnostic_mode=True` or `validation_mode="contract_fixture"` preserves labelled inactive arithmetic. Verified artifacts export `validatedLedgerIdentity`, `fitManifest.validatedLedgerIdentityHash`, and `cacheKeyComponents.validatedLedgerIdentityHash`; `validate_artifact` re-validates identity/hash/flags consistency and rejects tampered authority/hash/verification fields. No schema or migration added.
- **C13 ledger provenance verification** (`lead_fit_evidence.py`): `verify_supplied_ledger` recomputes ledger envelope/version/scope/cutoff, exact entry hashes, distribution hashes from draws, forecast revision hashes, scoring policy weights/version hashes, timestamped schedule/appearance/completion evidence with exact cutoff checks, deterministic PIT recomputation from draws/actual/jitter, canonical dedup counts, membership, ledger hash and max input availability; invokes the trusted `ledger_verifier` and replays `resolvedCases` through shared `ledger_from_cases` with recomputed C02 source disposition. Added `build_lead_fit_cases_from_db` (factored from `build_lead_fit_ledger_from_db`, behavior preserved) and re-exports `build_lead_fit_cases_from_db`, `verify_supplied_ledger`, `VALIDATED_LEDGER_IDENTITY_VERSION`. Added stable reason codes.

## 2. Changed files

| Path | Change |
| --- | --- |
| `fantasy_projections/lead_fit_evidence.py` | Added D10a supplied-ledger verification, PIT/hash/membership/source-disposition recomputation, validated ledger identity + validator, reason codes, and `build_lead_fit_cases_from_db` extraction/re-export; preserved DB ledger builder behavior. |
| `fantasy_projections/lead_calibration.py` | Hardened `fit_lead_artifact` supplied-ledger branch with `ledger_verifier`, explicit inactive diagnostic/structural mode, non-deployable unverified artifact behavior, `validatedLedgerIdentity`/`suppliedLedgerVerification` export and `validate_artifact` consistency checks; re-exported D10a helpers. |
| `fantasy_projections/test_d10a_supplied_ledger.py` | New 11-test focused regression module (synthetic contract-only local fixture). |
| `fantasy_projections/test_lead_calibration.py` | Updated `fit_valid_artifact` to use a verified local-retained fixture path (real scoring policy and full C13 evidence rows) instead of the old unverified structural ledger; adjusted scoring constants and existing expectations to the verified fixture contract. |
| `fantasy_projections/test_lead_release_selection.py` | Passed fixture `scoring_weights` into the verified fixture helper for the offline refresh candidate regression. |

## 3. Implementation contract

- **Supplied-ledger verification API:** `fit_lead_artifact(..., ledger=..., ledger_verifier=callable, source_verifier=None, requested_evidence_kind=None)`.
  - `ledger_verifier(binding)` receives a deterministic binding containing `verificationVersion="d10a-supplied-ledger-verification-1"`, supplied `ledger`/`ledgerHash`/`membershipDigest`, fit model/scoring/cutoff/availableAt/weights hash/league/requested kind and authoritative case IDs/entry hashes. It must return a mapping with `verified=True` and non-empty `resolvedCases` freshly resolved from the retained source, plus optional `sourceId`, `method`, `reason`, `errors`. Exceptions/refusals/missing inputs fail closed (`suppliedLedgerVerifierError`/`suppliedLedgerVerifierRefused`/`suppliedLedgerResolvedInputsMissing`).
  - Resolved cases are replayed through shared `ledger_from_cases` in production mode with recomputed C02 disposition (`source_verifier` if supplied, otherwise canonical module-level `independent_ledger_verifier_source` with fixed reason `independent_ledger_verifier_verified`). If an external `source_verifier` was used to build the supplied ledger, pass the same callable to `fit_lead_artifact` for exact entry/source-disposition hash reproduction.
  - Fail-closed reasons use `suppliedLedger*` codes (e.g. `suppliedLedgerIndependentVerificationRequired`, `suppliedLedgerEntryHashMismatch`, `suppliedLedgerPitMismatch`, `suppliedLedgerDistributionHashMismatch`, `suppliedLedgerForecastHashMismatch`, `suppliedLedgerScoringMismatch`, `suppliedLedgerTimingEvidenceInvalid`, `suppliedLedgerAppearanceEvidenceMissing`, `suppliedLedgerLedgerHashMismatch`, `suppliedLedgerMembershipMismatch`, `suppliedLedgerConsumedMembersMismatch`, `suppliedLedgerSourceDispositionMismatch`, `suppliedLedgerScopeMismatch`), plus resolved-source C13 blockers.
  - Envelope mismatches (supplied ledger model/scoring/fitCutoff/availableAt do not match fit arguments) retain `ValueError`; verification failures return the non-deployable pending artifact (`PENDING_AUTHORITATIVE_LEAD_OUTCOME_SUPPORT`, `diagnosticOnly=true`, `structuralValidationOnly=true`, `usableRows=0`, no `validatedLedgerIdentity`).
  - Explicit inactive mode: `diagnostic_mode=True` or `validation_mode="contract_fixture"` allows labelled structural/diagnostic arithmetic from a supplied ledger, always `authoritativeEligible=false`/`productionEligible=false`/`activationAllowed=false`, `suppliedLedgerVerification.verified=false`, no validated identity.
- **Validated ledger identity:** `identityVersion="d10a-validated-ledger-identity-1"`, deterministic `identityHash` over all other identity fields; binds `ledgerVersion`/`contractVersion`/`productVersion`/`cdfVersion`/`fitManifestVersion`, model/scoring/league/scoringWeightsHash, exact `fitCutoff*` semantics, `availableAt`, `maxInputAvailability`, `ledgerHash`, `membershipDigest`/`ledgerMembershipDigest`, membership/counts, consumed case IDs/entry hashes/outcome keys, `evidenceKind="real"`, recomputed source disposition summary, and verification flags (`verified=true`, `membershipRecomputed`, `pitRecomputed`, `appearanceTimingVerified`, `forecastHashesVerified`, `scoringVerified`, `cutoffAndScopeVerified`, `sourceDispositionRecomputed`, `resolvedInputsFromSource`). Explicitly `holdoutAuthority=false`, `holdoutVerified=false`, `releaseRequired=true`, `activationAllowed=false`. Exported at artifact top level and bound via `fitManifest.validatedLedgerIdentityHash` and `cacheKeyComponents.validatedLedgerIdentityHash`.
- **Artifact validation:** `validate_artifact` rejects inconsistency between `suppliedLedgerVerification`, `validatedLedgerIdentity`, authority flags, fit manifest/cache key identity hash, ledger hash and compact-ledger membership digest; tampering identity flags/hash (even after recomputing `calibrationVersion`) fails metadata validation. Default no-artifact forecast metadata/digests unchanged.
- **No schema/migration:** no tables/columns/API/CLI routes added; additive artifact/ledger fields only. Existing diagnostic/structural C13 fixtures and older artifact shapes remain readable; verified-ledger identity is additive.

## 4. Verification commands and results

Pinned Python: `/home/aether/Documents/fantasy/fantasy-projections/fantasy_projections/.venv/bin/python`; env `OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 NUMEXPR_NUM_THREADS=2 PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=.`, run from track root.

```bash
<track> $ python -m py_compile fantasy_projections/*.py
# PY_COMPILE_OK

<track> $ python -m unittest \
  fantasy_projections.test_d10a_supplied_ledger \
  fantasy_projections.test_lead_fit_evidence_c13 \
  fantasy_projections.test_lead_calibration \
  fantasy_projections.test_lead_release_selection
# Ran 57 tests in 118.253s — OK

<track> $ python -m unittest \
  fantasy_projections.test_c24_league_season_scope \
  fantasy_projections.test_ml_scoring_adapters.A16bScoringAdaptersTest.test_default_forecast_unchanged_and_canonical_scoring_parity
# Ran 17 tests in 1.869s — OK
```

Patch verification on fresh baseline copy:

```bash
cp -a <baseline> /tmp/opencode/d10a-applycheck
cd /tmp/opencode/d10a-applycheck
git apply --check implementation/goal-corrective-d10a-patch-20261226-013453.diff
git apply implementation/goal-corrective-d10a-patch-20261226-013453.diff
diff -r --exclude=__pycache__ /tmp/opencode/d10a-applycheck/fantasy_projections <track>/fantasy_projections
# APPLY_CHECK_OK / DIFF_CLEAN (no output from diff)
```

## 5. Regression coverage

`test_d10a_supplied_ledger.py` (11 tests) covers:

- Positive independently verified local synthetic fixture through public `fit_lead_artifact`: exact membership/hash/PIT/scoring/timing/appearance/source-disposition recomputation, supported buckets, deterministic repeat version, exported `validatedLedgerIdentity` flags, `validate_artifact` valid, production selection still requires explicit release proof (no holdout/activation authority).
- C14 structural helper (`_structural_release_ledger`) apparently authoritative prebuilt ledger through public fitting: fails closed as pending/diagnostic/structural, zero usable rows, no validated identity.
- Fit-ledger copy without retained source/verifier: `suppliedLedgerIndependentVerificationRequired`, non-deployable pending artifact.
- Verifier refusal, verifier exception, verified with empty resolved inputs.
- Altered PIT and altered draws (both naive tamper and full content-hash/membership/ledger-hash recomputation) rejected by independent source comparison.
- Model/scoring/cutoff/availableAt envelope mismatch (`ValueError`) and verifier-resolved model/scoring/cutoff mismatches fail closed; entry-level league/scope tampering rejected.
- Source disposition recomputation: external source verifier refusal and resolved fixture-marked rows rejected even with positive verifier.
- Explicit diagnostic/structural inactive mode retains labelled arithmetic with unsupported authority/identity export.
- Tampered `validatedLedgerIdentity` (authority flag, ledger hash, supplied verification flag) rejected after recomputing `calibrationVersion`.
- Store/load round-trip of verified artifact in temporary DB, public summary still requires release, no live selection update; exported DB case builder/verifier helpers exist.

Existing tests updated for the new contract: `test_lead_calibration` / `test_lead_release_selection` fixture helper now produces a verified local fixture artifact (no longer relies on the unverified prebuilt ledger branch); all 29 tests in those modules pass alongside C13 (17) and new D10a (11).

## 6. Limitations, handoff and merge instructions

- **Real evidence unavailable:** main/baseline DB has zero final-coverage rows, scorecard inputs/schedule revisions; no genuine independently verified lead-fit ledger/holdout exists. All positive verification tests use a synthetic local retained-fixture verifier (contract-only) and do not count as real evidence, OOF folds, release gates or activation. Production fit on saved DB rows remains explicitly pending (`PENDING_AUTHORITATIVE_LEAD_OUTCOME_SUPPORT`), default pooled behavior unchanged, no candidate activated.
- **D10b dependency:** D10b should consume `artifact["validatedLedgerIdentity"]` (require `verified=true`, `identityHash`, `ledgerHash`, `membershipDigest`, fit cutoff/scope matching, and `holdoutAuthority=false`/`holdoutVerified=false`) plus `fitManifest.validatedLedgerIdentityHash`; it must independently resolve the holdout before approving a release. A valid fit ledger still does not prove holdout quality.
- **Shared-file collision:** `lead_calibration.py` is owned by both D10a and D10b (release operation/loader). Merge D10a before D10b; D10a's hunks are in `fit_lead_artifact` and `validate_artifact` (plus constants/re-exports), while D10b owns `release_artifact`/release loader/production selection contract. `lead_fit_evidence.py` changes are additive after `ledger_from_cases` and in the DB builder refactor (`build_lead_fit_cases_from_db`); preserve C13/C14 behavior. `test_lead_calibration.py`/`test_lead_release_selection.py` helper updates (verified fixture path, real scoring constants) should be applied before D10b's release-test rewrites; resolve hunk collisions by function.
- **Portable reproduction:** run `test_d10a_supplied_ledger.VerifiedSuppliedLedgerTest.test_structural_prebuilt_ledger_without_retained_source_is_non_deployable` from the merged track, or the probe in §1; expected non-deployable pending diagnostic artifact with zero usable rows and explicit blockers.
- **Coordinator checks:** rerun D10a tests plus `test_lead_fit_evidence_c13`, `test_lead_calibration`, `test_lead_release_selection`, `test_c24_league_season_scope`, default forecast digest parity, and full suite after D10b merge; verify main DB/source/plan hashes unchanged and no temp/probe files left. No main source, plan, DB or other-track edits were made; only `implementation/goal-corrective-d10a-patch-20261226-013453.diff` and `implementation/goal-corrective-d10a-supplied-ledger-verification-20261226-013453.md` were written in main `implementation/`.
