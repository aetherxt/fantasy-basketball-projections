# D10b — Require reproducible lead release evidence and verify it on load

**Assignment:** D10b (corrective goal D; [dispatch brief](goal-corrective-d-dispatch-brief-20261225-181422.md), roadmap [`plan/next-model-improvements.md`](../plan/next-model-improvements.md) lines 82–86).
**Status:** implementation complete in isolated track; no main source/plan edits; no candidate activation.
**Baseline:** run stamp `20261225-181422`; `fantasy_projections/subagent_work/fantasy-projections-baseline-goal-corrective-d-20261225-181422`; source tree SHA-256 `06697e766a6374be93e3655c5ffb99e4ddad8584ca7fd5cb6f9cc7c8a43f36dd` (282 files); plan SHA-256 `6cc08c85175fe881e3dec80a80f9b50f1386d06a0ad0868242137db95885d178`.
**Track:** `fantasy_projections/subagent_work/fantasy-projections-track-goal-corrective-d10b-20261225-181422`.
**Focused patch:** `implementation/goal-corrective-d10b-patch-20261226-110612.diff` (SHA-256 `33b0f0cc10a6514343c53b3335c4088eb78d8bb1b7fb1131e5acdb9babf25ff7`; 5 changed files: 1 modified source, 1 new source module, 1 new test module, 2 modified test modules).

## 1. Scope and defect fixed

**Observed before (baseline).** `lead_calibration.release_artifact` validated the caller-supplied `fit_ledger`, `holdout_gate` and `source_evidence` mappings structurally and by their own claimed aggregate numbers. It accepted self-asserted source verification (`source_evidence.verified=True`), a holdout ID/digest that corresponded to no retained record, no saved holdout distributions or finals at all, and hand-typed favorable pooled/candidate/uncertainty metrics. A reviewer call could therefore append a release record and move the live selection pointer to an unreproducible release; subsequent `load_release_selection`, `select_calibration` and `model.forecast` applied the candidate map. Loading an archived release record also performed no independent evidence-chain check.

**Expected/after.** A production release now requires a callable independent `evidence_resolver` that returns the retained source/gate/fit/holdout evidence. The release operation verifies the D10a validated fit-ledger identity (including the sealed `identityHash` when exported), resolves the exact holdout cases (matched saved distributions, forecast revision hashes, outcome revisions/finals, timing evidence, completion and authority), recomputes outcome/game coverage, verified timing coverage, fit/holdout disjointness, blockwise paired uncertainty and frozen pooled/candidate metrics with the existing C14 `compare_arms`/`release_gate` machinery, and binds the actual source/gate record digests, full timestamp cutoffs, recomputed gate result and explicit reviewer decision into the immutable release record (`evidenceChain` plus `evidenceBinding` chain fields). Load-time `validate_release_selection` verifies that chain, the artifact binding and the recomputed gate; legacy/archived release records without a verified chain stay readable in `diagnosticReleases` (and in `candidates`) but never deploy, returning the new reason `ARTIFACT_RELEASE_EVIDENCE_UNVERIFIED`. Tampered/inconsistent chains are rejected as `ARTIFACT_RELEASE_EVIDENCE_INVALID`. Rejected release requests leave all existing release records, selection pointers and serving selections unchanged; inactive or unsupported lead variants stay on the eligible pooled baseline; no main candidate is promoted.

**Reproduction probe** (synthetic contract-only; run from the baseline root and then from the track root). It starts with a fit artifact accepted by the structural seam and asks for a release with an unresolved holdout ID/digest, a self-claimed verified source, and favorable aggregate metrics, without any independent resolver:

```python
# /tmp/opencode/d10b-probe.py (synthetic contract-only probe)
from pathlib import Path
from fantasy_projections import lead_calibration as lc, model
from fantasy_projections.service import connect
from fantasy_projections.test_lead_calibration import (
    fit_valid_artifact, fit_cases_for, tempdir)

SCORING = "s1"
cases = fit_cases_for(48, buckets=("nearTip", "twoToFourDays", "fivePlusDays"))
cases = [{**case, "modelVersion": model.VERSION, "scoringVersion": SCORING}
         for case in cases]
artifact = fit_valid_artifact(cases=cases, model_version=model.VERSION,
                              scoring_version=SCORING, active=False)
artifact_sha = lc.artifact_digest(artifact)
supported = [key for key in lc.BUCKET_BY_KEY
             if artifact["buckets"][key].get("supported")]
sparse = [key for key in lc.BUCKET_BY_KEY if key not in supported]
fit_cutoff = str(artifact.get("fitCutoff"))
ledger = {
    "fitLedgerVersion": "c14-fixture-fit-ledger-v1",
    "artifactVersion": artifact["calibrationVersion"],
    "artifactSha256": artifact_sha,
    "modelVersion": str(artifact["modelVersion"]),
    "scoringVersion": str(artifact["scoringVersion"]),
    "fitCutoff": fit_cutoff,
    "maxInputAvailability": f"{fit_cutoff[:10]}T23:59:59Z",
    "cases": [dict(case) for case in cases],
}
pooled = {"crps": 1.0, "medianAbsError": 1.0, "beatBrier": 0.10,
          "interval50Coverage": 0.50, "interval50Width": 10.0,
          "interval80Coverage": 0.80, "interval80Width": 20.0}
candidate = {"crps": 0.90, "medianAbsError": 0.95, "beatBrier": 0.08,
             "interval50Coverage": 0.50, "interval50Width": 10.0,
             "interval80Coverage": 0.80, "interval80Width": 20.0}
uncertainty = {
    "metrics": {"crps": {"candidateMinusPooled": -0.10, "ci95": [-0.20, -0.05]},
                "beatBrier": {"candidateMinusPooled": -0.02, "ci95": [-0.03, -0.01]}},
    "buckets": {key: {"crps": {"candidateMinusPooled": -0.10, "ci95": [-0.20, -0.05]}}
                for key in supported},
}
gate = {
    "holdoutGateVersion": "c14-fixture-holdout-gate-v1",
    "artifactVersion": artifact["calibrationVersion"],
    "artifactSha256": artifact_sha,
    "modelVersion": str(artifact["modelVersion"]),
    "scoringVersion": str(artifact["scoringVersion"]),
    "fitCutoff": fit_cutoff,
    "holdoutStart": "2026-12-01T00:00:00Z",
    "holdoutCutoff": "2026-12-15T23:59:59Z",
    "supportedBuckets": supported,
    "sparseBuckets": sparse,
    "candidateAppliedToSparse": False,
    "pooledMetrics": {"overall": dict(pooled),
                      "buckets": {key: dict(pooled) for key in lc.BUCKET_BY_KEY}},
    "candidateMetrics": {"overall": dict(candidate),
                         "buckets": {key: dict(candidate) for key in lc.BUCKET_BY_KEY}},
    "uncertainty": uncertainty,
    "provenance": {
        "authoritativeSavedProspectiveHoldout": True, "untouchedHoldout": True,
        "fitCutoffStrictlyBeforeHoldout": True, "artifactKeysAndCutoffValid": True,
        "noTuningOnHoldout": True, "task5CorrectedReplayHarness": True,
        "holdoutCases": 200,
        "holdoutCasesByBucket": {key: 60 for key in supported},
        "holdoutWeeks": [8, 9, 10, 11],
        "holdoutDates": [f"2026-12-{day:02d}" for day in range(1, 7)],
    },
    "timingCoverage": {"overall": 0.90,
                       "buckets": {key: 0.90 for key in supported}},
}
source = {
    "sourceId": "unresolved-holdout-id-0000",   # no retained record exists
    "sourceKind": "prospective_saved_revision_holdout",
    "sourceManifestSha256": "f" * 64,           # never resolved from storage
    "verified": True,                           # self-claimed by caller
    "verifiedBy": "independent_revision_verifier_v1",
    "verifiedAt": "2026-12-15T23:00:00Z",
    "evidenceKind": "real",
}
reviewer = {"id": "reviewing-codex", "role": "reviewing_codex",
            "decision": "release_approved", "approved": True,
            "reference": "probe-review-decision"}
with tempdir() as tmp:
    db = connect(Path(tmp) / "probe.db")
    try:
        lc.store_artifact(db, artifact)
        try:
            released = lc.release_artifact(
                db, artifact["calibrationVersion"], scoring_version=SCORING,
                model_version=model.VERSION, fit_ledger=ledger,
                holdout_gate=gate, source_evidence=source, reviewer=reviewer,
                selected_at="2026-12-16T12:00:00Z",
                release_cutoff="2026-12-16T00:00:00Z")
            print("release: ACCEPTED", released["releaseVersion"],
                  "selected=", released.get("selected"))
            sel = lc.load_release_selection(db, SCORING, model.VERSION,
                                            origin="2026-12-17T00:00:00Z")
            print("live-selection:", sel["status"], "available=", sel["available"],
                  "artifact=", sel["calibrationVersion"])
            applied = lc.select_calibration(
                artifact, lead_hours_value=24.0, pooled_cdf=artifact["pooledCdf"],
                model_version=model.VERSION, scoring_version=SCORING,
                issued_at="2026-12-17T00:00:00Z", target_date="2026-12-18",
                release=released["record"])
            print("candidateApplied:", applied["metadata"]["candidateApplied"])
        except ValueError as error:
            print("release: REFUSED", str(error))
            print("release-records:",
                  len(lc.list_release_records(db, SCORING, model.VERSION)))
            sel = lc.load_release_selection(db, SCORING, model.VERSION,
                                            origin="2026-12-17T00:00:00Z")
            print("live-selection:", sel["status"], "available=", sel["available"])
    finally:
        db.close()
```

Command (from `<baseline-or-track-root>`):

```bash
OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 NUMEXPR_NUM_THREADS=2 \
PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=. \
/home/aether/Documents/fantasy/fantasy-projections/fantasy_projections/.venv/bin/python \
/tmp/opencode/d10b-probe.py
```

Before (baseline):

```text
release: ACCEPTED lead-release-v1:5fe7fb93fc443d28 selected= True
live-selection: released available= True artifact= lead-rank-v2:7d538537632a7920
candidateApplied: True
```

After (track):

```text
release: REFUSED lead release evidence rejected: independent release evidence resolver required before a release can change the pointer
release-records: 0
live-selection: unavailable available= False
```

**Implemented.**

- Added `fantasy_projections/lead_release_evidence.py` (new module): independent release-evidence resolution and recomputation, immutable evidence-chain construction, and load-time chain verification.
- `lead_calibration.release_artifact` now accepts `evidence_resolver` and optional `fit_ledger_verification`, requires a callable resolver before any release record/pointer write, builds `evidenceChain` and chain binding fields, performs final release-record validation (including the chain check) before inserting the immutable record, and leaves existing selections untouched on any rejection.
- `lead_calibration.validate_release_selection` now calls `lead_release_evidence.validate_evidence_chain` on load; `load_release_selection` exposes `diagnosticReleases`, `diagnosticOnly`/`readable`/`evidenceChainPresent` candidate fields and `evidenceChainVersion`/`evidenceChainSha256` on available payloads; `_extend_release_metadata` and `_select_calibration_production` expose `releaseEvidenceVersion`/`releaseEvidenceChainVerified`.
- D10a compatibility: D10b accepts the exported D10a `validatedLedgerIdentity` shape (nested `verification.verified`, `identityHash`, `holdoutAuthority=False`, `fitManifest.validatedLedgerIdentityHash`) as well as the explicit/resolved fit identity envelope; holdout-authority claims, tampered identity hashes and mismatched artifact identity bindings fail closed.
- Updated the two existing lead test modules to supply the new deterministic recomputed holdout fixture/resolver instead of the old hand-typed static metrics, and added the focused `test_d10b_lead_release_evidence.py` regression suite.

## 2. Changed files

| Path | Change |
| --- | --- |
| `fantasy_projections/lead_release_evidence.py` | New module (~2,100 lines): `ReleaseEvidenceError`, `build_release_evidence`, `evaluate_holdout_cases`, `validate_evidence_chain`, D10a validated-ledger identity handling (`identityHash`, nested verification, `holdoutAuthority` rejection), holdout case normalization/coverage/timing/disjointness/recomputation and gate verification. |
| `fantasy_projections/lead_calibration.py` | Import new module; add `FALLBACK_RELEASE_EVIDENCE_UNVERIFIED`; chain verification in `validate_release_selection`; release metadata fields; diagnostic release exposure in `load_release_selection`; `release_artifact(..., evidence_resolver=None, fit_ledger_verification=None)` requires independent resolver and builds/validates the immutable evidence chain before pointer writes. |
| `fantasy_projections/test_d10b_lead_release_evidence.py` | New focused regression suite (9 tests): unresolved source/holdout refusal + non-application, changed cases/finals/draws/counts, changed artifact/wrong scoring/fit identity, D10a identity binding, fit/holdout leak/timing/cutoff rejection, mixed timing coverage recomputation, positive origin before/after release + inactive pooled fallback, rejected request preserving serving selection, archived/tampered chain diagnostic behavior. |
| `fantasy_projections/test_lead_calibration.py` | Replaced static hand-typed release metrics with deterministic synthetic holdout cases (`build_release_holdout_cases`, `release_holdout_claims`) and an independent resolver fixture (`release_evidence_for`) used by existing C14 release tests; synthetic only. |
| `fantasy_projections/test_lead_release_selection.py` | Adapted existing release-selection fixtures/calls to the recomputed holdout claims + resolver contract (removed reliance on static favorable metrics; adjusted date-only future release fixture and gate-failure mutation). |

## 3. Implementation contract

- **No schema migration was added.** Release records remain immutable `inputs` rows (`lead_calibration_release:<scoring>:<model>:<releaseVersion>`) plus the existing selection pointer row; all new fields are additive JSON fields.
- **Versions/identifiers:** `lead_release_evidence.RELEASE_EVIDENCE_VERSION = "lead-release-evidence-1"`, `RELEASE_EVIDENCE_METHOD = "matched_saved_distributions_and_finals_v1"`, `FIT_LEDGER_VERIFICATION_VERSION = "d10a-validated-fit-ledger-1"`. Accepted D10a exported identity version `d10a-validated-ledger-identity-1` (fields `identityVersion`, `verification.verified`, `identityHash`, `holdoutAuthority=False`, `fitManifest.validatedLedgerIdentityHash`).
- **Release API:** `lead_calibration.release_artifact(db, calibration_version, *, scoring_version, model_version, fit_ledger, holdout_gate, source_evidence, reviewer, selected_at, release_cutoff, source_verifier=None, validation_mode="production", evidence_resolver=None, fit_ledger_verification=None)`. In production a callable `evidence_resolver(binding, context="lead_release_evidence")` is mandatory; it receives the bound `modelVersion`, `scoringVersion`, `calibrationVersion`, `artifactSha256`, `fitCutoff`, `maxInputAvailability`, `holdoutStart`, `holdoutCutoff`, `releaseCutoff`, `selectedAt`, `fitLedgerSha256`, `sourceEvidence`, `holdoutGate` and `reviewerDecision`. It must return `verified=True`, resolver identity (`resolver`/`resolvedBy`/...), `verifiedAt` (full timezone-qualified timestamp between holdout cutoff and release cutoff/selection), resolved `source` (`verified=True`, `sourceId`, `sourceKind`, matching `sourceManifestSha256`, `verifiedBy`, matching `verifiedAt`, non-fixture `evidenceKind`), resolved `fit` (D10a validated ledger identity sealed by `identityHash` or explicit binding fields: matching `ledgerHash`, artifact version/digest or stored identity hash, model/scoring, source identity, ledger document digest `fitLedgerSha256`, `verifiedAt <= release/selection`, `holdoutAuthority/holdoutVerified` must not be true), resolved `holdout` (`verified=True`, matching holdout/source ID and manifest SHA, full `holdoutStart`/`holdoutCutoff`, threshold list matching the gate if supplied, non-empty `cases` with saved `draws`, `distributionHash`, `forecastRevisionId`/`forecastRevisionHash`, `outcomeRevisionId`/`outcomeRevisionHash`/`outcomeBody`, `actual`/`authoritativeFpts`, `issuedAt`/`tipoff`, `targetDate`, timing proof `verified_actual` or `scheduled_fallback`, `resultState`/`labelStatus`, optional PIT/jitter consistency) and resolved `gate` (`verified=True`, matching source/holdout identity, gate version and record digest when present, all six required provenance attestations true).
- **Recomputation and rejection rules:** date-only/naïve cutoffs are rejected (`full timezone-qualified timestamp` required); fit cutoff must strictly precede holdout start; holdout window must end at/before release cutoff; duplicate outcome/bucket rows, missing supported-bucket cases, outcome/game/forecast-revision/hash overlaps with fit membership, holdout origins/finals at/before fit cutoff, date-only/out-of-window target dates, wrong model/scoring/weights, fixture/diagnostic markers, drawing/hash/host mismatch, PIT mismatch, completion blocks, non-authoritative labels, changed final/draw/distribution/case count, claimed provenance count/bucket/week/date/timing mismatch, claimed metric difference beyond `1e-5` (coverage `1e-6`), failed recomputed `release_gate` or candidate-on-sparse flags all raise `ValueError("lead release evidence rejected: ...")` before any record or pointer write. Metrics/uncertainty are recomputed by `evaluate_holdout_cases` through `lead_calibration.compare_arms` with `BOOTSTRAP_RESAMPLES` and the normalized holdout cases; the recomputed gate uses `lead_calibration.release_gate`.
- **Immutable release record additions:** `record["evidenceChain"]` contains `evidenceVersion`, `method`, `verified`, `resolver`, `resolvedAt`, full `fitCutoff`/`holdoutStart`/`holdoutCutoff`/`releaseCutoff`/`selectedAt`, nested full `cutoffs`, normalized `source` (with `recordSha256`), normalized `fit` (with `identitySha256`, D10a `identityHash`, `holdoutAuthority=False`), `holdout` (row/unique outcome/game counts, bucket counts, weeks/dates, timing coverage/counts, thresholds, `casesDigest`/`finalsDigest`/`distributionsDigest`/`membershipDigest`, verified fit-disjointness block), `gate` (version, source/holdout identity, `documentSha256`, supported/sparse buckets, thresholds, recomputed provenance/timing/artifact validation, frozen metrics, recomputation digests/checks, `gatePassed`), `reviewerBinding` and `reviewerDecisionSha256`. `record["evidenceBinding"]` adds `evidenceChainVersion`, `evidenceChainSha256`, `evidenceResolutionVerified`, `recomputedGatePassed`, `recomputedGateSha256`, `resolvedSourceId`, `resolvedHoldoutDigest`, `resolvedFitIdentitySha256`, `reviewerDecisionSha256`, `fullTimestampCutoffs`.
- **Load-time verification:** `validate_release_selection` validates the immutable record digest/version/status/gate/binding/reviewer/timestamps plus `validate_evidence_chain`: missing chain yields `valid=False, reason="unverified"` → `FALLBACK_RELEASE_EVIDENCE_UNVERIFIED`; present chain must match `evidenceChainSha256`, chain version/verified/gatePassed, artifact version/digest, release/selected timestamps, ordered full cutoffs, source record/id/manifest/verifiedAt, fit version/digest/identity digest/ledger hash/model/scoring/holdoutAuthority false, holdout id/source digest/cases digest/disjointness/window/counts/buckets/thresholds, gate record/identity/recomputation/metrics digest/provenance/buckets/artifact validation, recomputed `release_gate` and frozen gate result digest, and reviewer binding/decision/digest. `load_release_selection` returns `diagnosticReleases` entries (`diagnosticOnly=True`, `readable=True`, reason/detail, deep-copied release and attached artifact) for non-future stored-artifact invalid/unverified releases while still selecting the latest eligible verified release; archived releases are never deployed. Successful validation/selection adds `evidenceVersion`/`evidenceChainSha256` and serving metadata `releaseEvidenceVersion`/`releaseEvidenceChainVerified` (defaults `None`/`False` for older artifacts).
- **Compatibility/edge behavior:** existing legacy pointer and historical origin isolation behavior is preserved; older archived release records remain readable/listable as diagnostic only; identical repeat release remains idempotent and does not rewrite rows; inactive/unsupported lead variants still fall back to the eligible pooled baseline; main candidate activation state is unchanged (`activationAllowed` in the release record is existing selection eligibility metadata, not candidate promotion).

## 4. Verification commands and results

All commands run from the track root with the pinned environment unless noted:

```bash
OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 NUMEXPR_NUM_THREADS=2 \
PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=. \
/home/aether/Documents/fantasy/fantasy-projections/fantasy_projections/.venv/bin/python -m unittest <module> -v
```

- `fantasy_projections.test_d10b_lead_release_evidence -v` → **Ran 9 tests in 10.517s — OK** (all 9 new tests).
- `fantasy_projections.test_lead_release_selection -v` → **Ran 9 tests in 12.558s — OK**.
- `fantasy_projections.test_lead_calibration fantasy_projections.test_lead_fit_evidence_c13` → **Ran 37 tests in 17.207s — 36 OK, 1 error** (`test_api_and_cli_expose_additive_lead_calibration_fields`: `PermissionError: [Errno 1] Operation not permitted` binding loopback `ThreadingHTTPServer` inside the sandbox; rerunning that single test with loopback socket permission allowed: **Ran 1 test in 1.743s — OK**, HTTP 200 responses for roster/player/history/openapi).
- Static compile: `PYTHONDONTWRITEBYTECODE=1 <pinned-python> -m py_compile fantasy_projections/lead_calibration.py fantasy_projections/lead_release_evidence.py fantasy_projections/test_d10b_lead_release_evidence.py fantasy_projections/test_lead_calibration.py fantasy_projections/test_lead_release_selection.py` → **PY_COMPILE_OK**.
- Defect probe before/after outputs are recorded in §1 (baseline ACCEPTED/deployed/candidateApplied=True; track REFUSED/0 records/unavailable).
- Patch verification on a fresh baseline copy (`/tmp/opencode/d10b-applycheck`): `git apply --check <patch>` → **APPLY_CHECK_OK** (empty output, exit 0); `git apply <patch>` then `diff -r /tmp/opencode/d10b-applycheck <track>` → **DIFF_R_MATCH** (empty output). Patch SHA-256 `33b0f0cc10a6514343c53b3335c4088eb78d8bb1b7fb1131e5acdb9babf25ff7`.

## 5. Regression coverage

1. **Unresolved holdout ID/digest with claimed verified source and favorable aggregate metrics** — `release_artifact` without resolver raises `independent release evidence resolver required...`; zero release records, no pointer, `load_release_selection` unavailable, `load_artifact` None, service `_lead_calibration_output` inactive/not released; resolver returning `verified=False` also fails closed (`test_unresolved_holdout_source_refused_and_live_reads_cannot_apply`).
2. **Resolved holdout source with changed holdout cases/counts/finals/draws** — changed final actual, changed draws without updated distribution hash, removed case, inflated claimed counts and timing coverage all rejected before writes (`test_resolved_source_with_changed_holdout_cases_or_counts_rejected`, `test_resolved_source_with_mixed_verified_timing_recomputes_coverage`).
3. **Changed candidate artifact / wrong scoring / fit identity** — resolved fit artifact digest/version mismatch, holdout scoring version mismatch, resolved fit scoring mismatch, missing verified identity, wrong fit ledger hash rejected; added D10a exported validated identity positive binding (nested `verification.verified`, sealed `identityHash`, holdoutAuthority false), holdout-authority claim rejection, tampered identity hash rejection and stored-artifact identity hash mismatch rejection (`test_changed_candidate_artifact_wrong_scoring_and_fit_identity`, `test_d10a_exported_validated_ledger_identity_binding`).
4. **Earlier holdout/fit leak, timing proof and cutoffs** — outcome-key leak from fit, holdout issued before holdout start, fake `timingVerified`/scheduled-fallback proof, date-only holdoutStart, resolved holdout ID mismatch rejected (`test_holdout_fit_leak_and_wrong_timing_or_cutoffs_rejected`).
5. **Mixed verified timing recomputation** — scheduled-fallback holdout subset recomputes timing coverage below 1.0 but ≥ 0.8, blocks verified disjointness, and rejects an inflated timing-coverage claim (`test_resolved_source_with_mixed_verified_timing_recomputes_coverage`).
6. **Positive independently verified structural evidence and origin before/after release** — verified release record/chain/binding fields, origin before selected/release cutoff returns `ARTIFACT_RELEASE_NOT_KNOWN_AT_ORIGIN` and no artifact, origin after returns released artifact with evidence chain version; `select_calibration` applies candidate map with `releaseValid`/`releaseEvidenceChainVerified`, inactive/shrinkage variant stays on pooled baseline with `CANDIDATE_INACTIVE`; service read (with `fit_lead_artifact`/`tune_lead_calibration` patched to fail) loads without fitting/tuning; `model.forecast` applies released map and differs from baseline (`test_positive_release_origin_before_after_and_pooled_fallback`).
7. **Rejected release preserves existing serving selection** — after a successful release A, rejected B attempts (resolver failure and mutated resolved final) raise, record count/pointer remain A, selection/service output still A; identical repeat is idempotent with `liveSelectionUpdated=False` (`test_rejected_request_preserves_existing_serving_selection`).
8. **Archived release without verified chain readable but diagnostic** — simulated C14-era record without `evidenceChain`/binding chain fields remains in `diagnosticReleases` (`diagnosticOnly`, `readable`, release and artifact present) with reason `ARTIFACT_RELEASE_EVIDENCE_UNVERIFIED`, never deployed by `select_calibration` (pooled fallback) or service output; tampered chain row count yields `ARTIFACT_RELEASE_EVIDENCE_INVALID` (`test_archived_release_without_verified_chain_readable_but_diagnostic`).
9. **Existing lead release/selection and C13 evidence contracts** — `test_lead_release_selection` (9 tests) and `test_lead_calibration` (20 tests) pass using the recomputed synthetic holdout fixture/resolver, covering missing artifact fields, ledger digest/model/scoring/cases/counts/cutoff/marker failures, gate digest/provenance/metrics/fixture failures, source unverified/fixture/manifest/verifiedAt failures, reviewer validation, C12 selection binding, previous-release preservation, historical release isolation, wrong model/scoring forecast artifacts, service refresh fixture default, and API/CLI lead fields; `test_lead_fit_evidence_c13` (17 tests) passes (all 37 combined tests pass except the sandbox loopback-socket permission case noted in §4).

## 6. Limitations, handoff and merge instructions

- **Dependency — D10a (`lead_fit_evidence.py`, `lead_calibration.fit_lead_artifact`/`validate_artifact`).** D10b was implemented against the frozen baseline and the documented D10a contract; D10a's code is not in this track. At integration, produce artifacts through D10a's verified-ledger branch so they carry `validatedLedgerIdentity` (`identityVersion="d10a-validated-ledger-identity-1"`, nested `verification.verified=True`, sealed `identityHash`, `holdoutAuthority=False`) and `fitManifest.validatedLedgerIdentityHash`, and pass an independent `evidence_resolver` whose resolved `fit` carries that identity (or explicit binding fields `verified`, `artifactSha256`, `ledgerHash`, `ledgerDocumentSha256`, `verifiedBy`, `verifiedAt`, `modelVersion`, `scoringVersion`, `sourceId`, `sourceManifestSha256`, `holdoutAuthority=False`). D10b's `test_d10a_exported_validated_ledger_identity_binding` verifies the D10a exported shape and rejection of holdout-authority claims/tampered hashes.
- **Shared-file collisions / recommended integration order.** Merge D10a before D10b (or reconcile `fantasy_projections/lead_calibration.py` at function level; never copy whole track directories).
  - `fantasy_projections/lead_calibration.py`: shared file. D10a modifies imports/aliases near the top (`line ~54`), `fit_lead_artifact` (`line ~487`), `validate_artifact` (`line ~1877+`) and adds ledger verification plumbing; D10b modifies the import line (~34), fallback constants (~117), `validate_release_selection` (~1661+), `_extend_release_metadata` (~2093+), `_select_calibration_production` (~2305+), `load_release_selection` (~2849+) and `release_artifact` (~3001+). Hunks are mostly disjoint functions, but both touch the top import/constant area and share the artifact/release contract; reapply D10b's focused hunks after D10a and rerun both test sets. D10a's artifact identity is consumed by D10b; no D10b code changes `fit_lead_artifact` or `validate_artifact`.
  - `fantasy_projections/test_lead_calibration.py`: highest collision. D10a adds a large verified-ledger helper block around baseline lines 327–579 and modifies many existing tests; D10b replaces the release-evidence helper block (`build_release_holdout_cases`, `_release_holdout_eval_entries`, `release_holdout_claims`, recomputed `release_evidence_for`) in the same region. Merge function-level: keep D10a's verified-ledger helpers/tests and D10b's recomputed holdout fixture/resolver (D10b requires recomputation; old static favorable metrics can no longer release). D10a tests that call `release_artifact`/`make_release_record` must use the D10b fixture (`release_evidence_for` now includes `evidence_resolver`) so their verified-ledger artifacts satisfy D10b's release contract.
  - `fantasy_projections/test_lead_release_selection.py`: shared file with low line overlap. D10a changes late test calls around baseline line 1040 (verified ledger fixture), D10b changes fixtures/mutations around lines 227/460/523; reconcile both and rerun.
  - `fantasy_projections/lead_release_evidence.py` and `fantasy_projections/test_d10b_lead_release_evidence.py` are new D10b-only files.
- **Coordinator checks to rerun after merge:** full test suite; `test_d10b_lead_release_evidence`, `test_lead_calibration`, `test_lead_release_selection`, `test_lead_fit_evidence_c13`, plus D10a's new `test_d10a_supplied_ledger.py` (or current name) on the combined tree; run the §1 probe against the integrated tree and confirm unresolved request refusal/non-application; verify a real D10a-produced artifact resolves via the D10b resolver path (both embedded `validatedLedgerIdentity` and resolved fit identity) and that a mutated D10a identity hash/holdoutAuthority claim is rejected; verify archived legacy release records in any restored DB remain readable diagnostic and do not deploy; confirm no schema migration and no main candidate activation. Do not promote a main candidate as part of D10b verification.
- **Portable reproduction command** (from integrated source root, pinned Python/PYTHONPATH):
  ```bash
  OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 NUMEXPR_NUM_THREADS=2 \
  PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=. <pinned-python> -m unittest \
  fantasy_projections.test_d10b_lead_release_evidence -v
  ```
  Expected: 9 tests OK. For the inline probe, expect `release: REFUSED ... independent release evidence resolver required ...`, `release-records: 0`, `live-selection: unavailable available= False`.
- **Limitations:** all databases, holdout cases/distributions/finals, metrics and resolver outputs are synthetic contract fixtures under `/tmp/opencode`; no network access or real-data verification was performed and no real holdout evidence/final release is claimed. Load-time verification is cryptographic/binding verification of the immutable evidence chain, artifact and recomputed gate; it does not re-query external retained sources on read (source resolution happens at release time). D10a's actual integrated implementation was not present in this track, so the D10a+D10b combined runtime path beyond the explicit shape test must be exercised by the coordinator. The `test_lead_calibration` API/CLI HTTP test requires loopback socket permission outside the sandbox (it passed with that permission). Archived pre-D10b release records are intentionally non-deployable diagnostics until re-released with a verified evidence chain.

Only this report and the focused patch were written in main `implementation/`; no main source, plan, DB, backup, frozen baseline or other-track edits were made. Temporary scratch paths `/tmp/opencode/d10b-*` were removed after verification.
