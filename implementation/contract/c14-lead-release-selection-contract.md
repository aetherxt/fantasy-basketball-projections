# C14 lead calibration artifact storage / reviewer release selection contract

**Assignment:** C14 — Keep inactive lead-calibration artifacts from changing default forecasts.
**Contract version:** `lead-release-selection-1` (release record schema version `1`).
**Canonical module:** `fantasy_projections/lead_calibration.py`.
**Status:** engineering implementation with deterministic synthetic fixtures only. No real lead artifact, fit ledger, holdout gate or release exists in main; no candidate was stored, released or activated in main. All shared fixtures are synthetic contract-fixture data.

## 1. Separate research storage from deployment selection

Persistence uses the existing SQLite `inputs(name, body)` store (no schema migration):

| Input name | Meaning | Mutability |
| --- | --- | --- |
| `lead_calibration:<scoringVersion>:<modelVersion>:<calibrationVersion>` | immutable research artifact body (`SCHEMA_VERSION=1`, `KIND=lead_time_rank_calibration`); written only by `store_artifact` | append-only; identical repeat is idempotent, conflicting same-version body raises `ValueError` |
| `lead_calibration_release:<scoringVersion>:<modelVersion>:<releaseVersion>` | immutable reviewer release selection record (`RELEASE_KIND=lead_time_calibration_release`, `RELEASE_SCHEMA_VERSION=1`) | append-only; identical repeat is idempotent, conflicting same-version raises |
| `lead_calibration_selection:<scoringVersion>:<modelVersion>` | compact live-selection pointer updated only by `release_artifact` for the latest `(selectedAt, releaseVersion)` | updated only by authorized release operation |
| `lead_calibration:<scoringVersion>:<modelVersion>` (legacy unversioned pointer) | old pre-C14 artifact pointer | never written/overwritten by new `store_artifact`; retained as history and always diagnostic/unavailable without release proof |

`store_artifact(db, artifact)`:

* validates artifact schema/digest/cutoffs with `validate_artifact` (rejects invalid);
* strips internal loader keys (`_release`, `_legacyPointer`, `_releaseStatus`);
* stores only the immutable versioned input name, returns `liveSelectionUpdated=False`;
* never updates the legacy unversioned pointer or selection pointer.

`load_artifact(db, scoring_version, model_version, *, calibration_version=None, origin=None)`:

* with `calibration_version`: exact research version diagnostic lookup (raw body, no release proof);
* without it: only a reviewer-released artifact valid as of `origin` (with `_release` proof attached); otherwise `None`;
* legacy pointers remain diagnostic/unavailable.

`load_latest_artifact` returns the latest research artifact (or legacy pointer annotated `_legacyPointer=True`) for metadata/diagnostics only; it is never automatically deployable.

## 2. Reviewer release operation and evidence bindings

`release_artifact(db, calibration_version, *, scoring_version, model_version, fit_ledger, holdout_gate, source_evidence, reviewer, selected_at, release_cutoff, source_verifier=None, validation_mode="production")`

This is the only operation that updates the live selection. `validation_mode` must be `"production"`; no CLI/API/refresh bypass or fixture authority switch is added. It ignores the artifact's research `active` Boolean for authorization (release may select an inactive-by-default artifact, while `active=True` alone never activates).

Required release inputs and checks:

1. **Artifact:** exact stored version, valid schema, matching `modelVersion`/`scoringVersion`, valid at `selected_at`, `availableAt`/`knownFrom <= release_cutoff`, fit cutoff boundary `< release_cutoff`, no explicit fixture/diagnostic markers in artifact (including metadata such as `diagnosticOnly=True`).
2. **Fit ledger (`fit_ledger`)** — C13 handoff: mapping with
   * version: `fitLedgerVersion`/`ledgerVersion`/`evidenceVersion`/`version`;
   * exact artifact binding: `artifactVersion` (or `calibrationVersion`/`deploymentArtifactVersion`/`releasedArtifactVersion`) **and** `artifactSha256` (or `artifactDigest`/`artifactHash`), matching `artifact_digest(artifact)`;
   * exact `modelVersion` and `scoringVersion`;
   * `fitCutoff` matching artifact fit cutoff date;
   * `maxInputAvailability`/`maxInputAvailabilityAt`/`informationCutoff`/`inputCutoff` valid cutoff boundary `<= release_cutoff` and fit cutoff boundary `< release_cutoff`;
   * non-empty eligible case list under `eligibleCases`/`cases`/`fitCases`/`rows`/`members`. Every case must map with `timingStatus`/`issueTimingStatus` in `TIMING_STATUSES`, exact `modelVersion`/`scoringVersion`, identity (`outcomeKey`/`outcomeId`, or `playerId`/`player` + `gameId`/`game`), bucket via `bucket`/`leadBucket`/`leadHours` (consistent), and block via `week` or `date`/`outcomeDate`. Explicit `usable=False` rows are skipped.
   * Recomputed membership must back the artifact: `support.usableRows`, `support.uniqueOutcomes`, `support.bucketRows`, `sampleSizes.fitRows`, `sampleSizes.uniqueFitOutcomes`, and per-bucket `fitOutcomes`/`fitBlocks`/`verifiedTimingCases` must equal ledger-derived counts. Supported buckets must meet frozen minimums (`MIN_BUCKET_EVIDENCE=40` outcomes, `MIN_BUCKET_BLOCKS=4` blocks, `MIN_BUCKET_VERIFIED_CASES=30` verified timing cases; `fitSupported` 40/4). Self-asserted artifact counts that disagree with the ledger are rejected.
3. **Frozen holdout gate (`holdout_gate`)** — C13 handoff: mapping with
   * version/identity `holdoutGateVersion`/`gateVersion`/`gateId`/`version`/`kind`;
   * exact artifact version + `artifactSha256`, exact model/scoring, matching fit cutoff;
   * `holdoutStart`/`holdoutOrigin`/`origin`/`forecastOrigin` required, fit cutoff boundary `< holdoutStart`, artifact `availableAt`/`knownFrom <= holdoutStart`, and `validate_artifact(..., origin=holdoutStart)` valid;
   * `holdoutCutoff`/`evaluatedThrough`/`holdoutEnd`/`cutoff` valid boundary `<= release_cutoff`;
   * `supportedBuckets` must equal the artifact's `supported=True` buckets; `sparseBuckets` must equal the complement; no overlap; every supported bucket must be backed by fit-ledger minimums;
   * `pooledMetrics`/`pooled`, `candidateMetrics`/`candidate`, `uncertainty`/`pairedDifference`, `provenance`, `timingCoverage`/`timing_coverage` mappings; `candidateAppliedToSparse` must be false;
   * C14 recomputes the frozen `release_gate(...)` (authoritative untouched prospective saved-revision holdout, corrected Task 5 harness, no tuning on holdout, fit cutoff before holdout, no sparse application, ≥150 holdout cases, ≥40 per supported bucket, ≥4 week blocks or 6 date blocks, ≥80% verified timing coverage overall and per supported bucket, all predeclared CRPS/Brier/coverage/width/paired-CI rules). A supplied `passed=True` Boolean is ignored; failed recomputation or `passed=False`/blockers rejects.
4. **Source evidence (`source_evidence`)** — C02/C13/C10a handoff: mapping with `verified=True`, non-empty `sourceId`/`holdoutId`/`evidenceId`/`sourceManifestId`, non-empty `sourceKind`/`kind`/`evidenceType`/`sourceType`, 64-hex `sourceManifestSha256`/`manifestSha256`/`sourceSha256`/`manifestDigest`/`digest`, non-empty `verifiedBy`/`independentVerifier`/`verifier`/`verificationSource`, valid `verifiedAt`/`observedAt`/`maxAvailability`/`availableAt` <= `release_cutoff`, optional artifact version/digest match, non-fixture `evidenceKind`, and no fixture/diagnostic markers.
5. **Reviewer decision (`reviewer`)** — explicit reviewing Codex release control: mapping with `approved=True`, `decision` in `{"release","release_approved","approved"}`, and non-empty identity (`id`/`reviewer`/`reviewerId`/`name`/`role`). Optional `reference`/`decisionReference`/`source` are persisted.
6. **Timing:** aware `selected_at` and `release_cutoff` timestamps with `release_cutoff <= selected_at`; a forecast origin before `selectedAt` cannot see the release. Artifact must be valid at `selectedAt`.
7. **Optional `source_verifier`:** if supplied, callable `(binding, context=None) -> {"verified": bool, ...}`; non-verified result rejects. Fixture markers always reject in production even if a verifier claims verified.
8. **Hashing/digest:** `artifact_digest(artifact) = sha256(canonical JSON of artifact excluding internal keys)`; release record `releaseVersion = "lead-release-v1:" + sha256(canonical record excluding releaseVersion)[:16]`.

Release record fields (`schemaVersion=1`, `kind=lead_time_calibration_release`):

`releaseVersion`, `modelVersion`, `scoringVersion`, `calibrationVersion`, `artifactSha256`, `fitCutoff`, `selectedAt`, `releaseCutoff`, `reviewer`, `decision` (`approved`, `decision`, `reference`, `source`), `source`, `status="released"`, `validationMode="production"`, `structuralValidationOnly=False`, `activationAllowed=True`, `gate` (`passed=True`, `blockers=[]`, `rule`), `evidenceBinding` (`artifactSha256`, `calibrationVersion`, `modelVersion`, `scoringVersion`, `fitCutoff`, `fitLedgerVersion`, `fitLedgerSha256`, `maxInputAvailability`, `fitEligibleRows`, `fitUniqueOutcomes`, `holdoutGateVersion`, `holdoutGateSha256`, `holdoutCutoff`, `holdoutStart`, `supportedBuckets`, `sparseBuckets`, `sourceEvidenceId`, `sourceEvidenceSha256`, `sourceManifestSha256`, `gatePassed=True`), and `evidenceSummary` compact fit/gate/source summaries.

`validate_release_selection(release, *, artifact=None, model_version=None, scoring_version=None, origin=None, target_date=None)` revalidates digest, status/activation flags, gate passed/no blockers, reviewer, cutoff ordering, model/scoring/artifact digest/fit cutoff/availability, and origin/future isolation. Production selection rejects tampered release records (`ARTIFACT_RELEASE_MISMATCH`/`ARTIFACT_RELEASE_INVALID`/etc.).

## 3. Historical as-of release lookup

`load_release_selection(db, scoring_version, model_version, *, origin=None)` scans immutable release records for the model/scoring:

* filters to `selectedAt <= origin` and revalidates the bound artifact at `origin`; chooses latest eligible `(selectedAt, releaseVersion)`;
* a future release (or future artifact selection) never leaks backwards; earlier valid release remains selected for earlier origins; later releases never erase earlier records;
* returns `available`, `status`, `reason`, `artifact` (with `_release` proof attached when available), `release`, `releaseVersion`, `calibrationVersion`, `artifactSha256`, `selectedAt`, `releaseCutoff`, `releaseSource`, `origin`, `candidates`, `futureRelease`, `legacyPointerPresent`;
* if none eligible, reason distinguishes `ARTIFACT_RELEASE_NOT_KNOWN_AT_ORIGIN` (with `futureRelease`), artifact validation/release errors, `LEGACY_ARTIFACT_POINTER_UNVERIFIED` and `POOLED_BASELINE_ACTIVE_CANDIDATE`/no artifact;
* legacy unversioned pointers remain diagnostic/unavailable.

## 4. Production selection and diagnostic separation

`select_calibration(artifact, *, issued_at=None, tipoff=None, lead_hours_value=None, pooled_cdf=None, model_version=None, scoring_version=None, timing=None, target_date=None, active=None, allow_unverified_timing=False, release=None, diagnostic_only=False, pooled_version=None, allow_research_fallback=False)`

Production path (default):

* Applies a lead-specific map only when the artifact is structurally/causally valid, has no fixture/diagnostic markers, has a valid release record bound to exact digest/version/model/scoring at the forecast origin, and the bucket is supported with verified timing.
* The release may be passed explicitly via `release=...` or attached by `load_artifact`/`load_release_selection` as `artifact["_release"]`; an artifact Boolean `active=True`, research tuning `active=True` kwarg, self-asserted support counts or legacy pointer alone cannot activate.
* Every fallback (missing/inactive/active-without-release/invalid/future/wrong model/scoring/unsupported/unverified/legacy/diagnostic artifact) returns **only** the externally supplied released pooled CDF `pooled_cdf` or `None`; it never uses `artifact["pooledCdf"]` just because the external map is absent.
* Metadata always reports applied map identity/version/reason: existing fields plus `appliedMapSource` (`released_lead_specific`/`released_pooled`/`none`), `appliedMapVersion`, `pooledCalibrationVersion`, `candidateRejectionReason`, `releaseValid`, `releaseVersion`, `releaseSelectedAt`, `releaseCutoff`, `releaseSource`, `releaseRejectionReason`, `activationAllowed=False`.
* `model.forecast` accepts optional `lead_release=None` (or discovers `_release` on `lead_calibration`), passes the externally supplied calibration pooled CDF/version, computes `effectiveCalibrationVersion` and records applied map fields. Official Doubtful/Out zero, scoring, seeds/draw distributions, fallback semantics and forecast IDs are unchanged.

Diagnostic path (never used by ordinary refresh/service/model.forecast default):

`select_diagnostic_calibration(...)` (also `select_calibration(..., diagnostic_only=True | allow_unverified_timing=True | allow_research_fallback=True)` for backward-compatible research callers) explicitly marks `diagnosticOnly=True`, `activationAllowed=False`, `candidateActive=False`, and may inspect research bucket/candidate CDFs with diagnostic scope (including artifact pooled fallback for research evaluation only). `lead_calibration_replay`, `tune_lead_calibration` and `_cdf_for_case` use this diagnostic path.

New fallback/rejection reasons:
`ARTIFACT_DIAGNOSTIC_ONLY`, `LEGACY_ARTIFACT_POINTER_UNVERIFIED`, `ARTIFACT_RELEASE_PROOF_REQUIRED`, `ARTIFACT_RELEASE_INVALID`, `ARTIFACT_RELEASE_MISMATCH`, `ARTIFACT_RELEASE_NOT_KNOWN_AT_ORIGIN`, `ARTIFACT_RELEASE_CUTOFF_INVALID`, `ARTIFACT_RELEASE_EVIDENCE_INVALID`, `ARTIFACT_RELEASE_ARTIFACT_MISSING`.

## 5. Service/model/snapshot metadata

`service._lead_calibration_output(db, scoring_version, issued, validation)` never fits/tunes:

* loads `load_release_selection(..., origin=issued)` and `load_latest_artifact`; returns the released artifact (with `_release` proof) when available;
* if no valid release as-of issued, returns the latest research/legacy/future candidate artifact for diagnostic metadata while production selection rejects it; `candidateVersionsLoaded` lists stored candidate versions;
* snapshot summary (`public_artifact_summary`/`baseline_calibration_summary`) separates `calibrationVersion`/`appliedMapVersion` (actually applied released map) from `candidateVersion`/`latestCandidateVersion`/`releasedArtifactVersion` and reports `releaseValid`, `releaseVersion`, `releaseSelectedAt`, `releaseCutoff`, `releaseSource`, `artifactStatus`, explicit fallback reason. Default pooled-baseline summary remains `active=false`, `fallbackStatus=pooled_baseline`.

## 6. Handoff notes

* **C13 (lead fit ledger):** publish a ledger matching §2.2 (or provide an explicit adapter) with exact artifact version/digest, model/scoring identity, fit cutoff, max input availability and eligible case membership/counts. C14 release fails closed without it; no shared C13 contract was present in the shared directory when C14 was implemented (2026-12-24 UTC), so C13/integration must reconcile field names or add a mapping. C13 must also bind frozen holdout gate/source evidence fields in §2.3–§2.4; fixture-marked evidence is rejected in production. Keep fit_lead_artifact default inactive and never self-select release.
* **C12 (released calibration selection):** C14 never changes released pooled calibration selection. `model.forecast`/`select_calibration` consume only the external released pooled CDF/version supplied through `calibration`; C12's independent released calibration selection remains authoritative for that map. If no external map exists, lead fallback is `None`, never a research artifact map. When a lead release's holdout-gate or source-evidence document embeds C12 `releaseCheck`/`fitManifest`/`selectionGate`/`deploymentRefit` fields, C14 additionally requires `releaseCheck.gatePassed=true`, `retainedDefault=false`, `evidenceClass=predeclared_release_check`, `realEvidence=true`, `independentPerformanceEstimate=true`, `frozenPredictionsPreserved!=false`, no release-check outcome leakage into selection/frozen predictions, exact `fitManifest.manifestSha256` identity (and matching predeclaration sha), matching model/scoring identity, and rejects deployment-refit metrics claims (`releaseCheckMetricsDescribeDeploymentRefit=true`) or non-`none_requires_future_outcomes` performance claims. Synthetic/historical/diagnostic C12 evidence never releases a lead pointer. This check is optional when fields are absent so C14 remains independently usable before C12 merge; the coordinator should reconcile C13/C14 evidence docs to carry them where relevant.
* **C02 (evidence kind):** release evidence validators call `ml_evidence_kind.inspect_evidence` when available and always reject explicit fixture/diagnostic/conflict markers locally; no runtime flag clears markers or creates authority. `source_evidence` must carry independently verified source identity fields; real release remains blocked in main until genuine evidence exists.
* **Integration coordinator:** own slice edits are limited to `fantasy_projections/lead_calibration.py`, `model.py`, `service.py`, `lead_calibration_replay.py`, `test_lead_calibration.py`, new `test_lead_release_selection.py`, and optional additive OpenAPI metadata. Reconcile `model.py`/`service.py` hunks with C09/C10/C12/C13 by function; preserve C02 `ml_evidence_kind.py` delegation after merge. No main/plan/shared-existing files edited; no activation or main DB writes.
