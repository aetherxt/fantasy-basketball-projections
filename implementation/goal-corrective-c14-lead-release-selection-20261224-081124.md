# C14 — Keep inactive lead-calibration artifacts from changing default forecasts

**Assignment:** C14 ([brief](../plan/corrective-second-followup/c14-lead-release-selection.md)); audit finding [C14](../implementation/audit-remaining-forecast-paths-20261223-171755.md#c14--an-inactive-lead-time-artifact-changes-ordinary-default-fantasy-projections-high); active plan [next-model-improvements](../plan/next-model-improvements.md).
**Report timestamp (UTC):** 2026-12-24T08:11:24Z
**Track:** `fantasy_projections/subagent_work/fantasy-projections-track-goal-corrective-c14-20261223-180348`
**Baseline (read-only):** `fantasy_projections/subagent_work/fantasy-projections-baseline-goal-corrective-c-20261223-180348`
**Shared (unique C14 paths only):** `fantasy_projections/subagent_work/fantasy-projections-goal-corrective-c-shared-20261223-180348/contract/c14-*`, `fixtures/c14/*`, `manifest/c14-*`
**Focused patch:** `implementation/goal-corrective-c14-patch-20261224-080600.diff` (SHA-256 `550d054a83f4323aac96c11e0b1030833a0e70dd74cd2e340bf392593ebcac7b`, 4,587 lines)
**Status:** Implementation and synthetic structural/fixture tests complete. Main/plan/baseline/other tracks/shared-existing files were not edited; the released default (`quarter-role-closing-6`) and all candidates remain unchanged/inactive. No real lead artifact, fit ledger, holdout gate, release selection or activation was created in main. Real lead evidence remains unavailable and is recorded separately below.

## 1. Scope and outcome

Implemented C14's separate immutable research artifact store, explicit reviewer release-selection reference and default fallback behavior:

* `store_artifact` now appends immutable versioned research artifacts only; it does not update a live pointer or old unversioned pointer.
* A new authorized `release_artifact` operation validates the exact stored artifact version/digest/model/scoring/cutoffs, binds a C13-compatible fit ledger (actual eligible membership/counts matching artifact support), a frozen holdout gate (recomputing frozen `release_gate`), independently verified source evidence, and an explicit reviewing Codex decision/reference/cutoff, then appends an immutable release record and updates only the compact live-selection pointer. Artifact `active=True`, self-asserted support counts, research tuning overrides, fixture-marked evidence and legacy pointers cannot activate.
* `load_artifact` resolves only a reviewer-released artifact valid as-of `origin`; historical as-of lookup preserves earlier releases, hides future releases and never erases older records. Legacy unversioned pointers remain diagnostic/unavailable with original bytes preserved.
* Production `select_calibration`/`model.forecast`/`service._lead_calibration_output` use only the externally supplied released pooled CDF (or `None`) on every fallback path and never the research artifact's `pooledCdf`. Explicit diagnostic evaluation uses a separate internal selector marked non-production.
* Metadata reports applied map identity/version/reason (`appliedMapSource`, `appliedMapVersion`, `effectiveCalibrationVersion`, `releaseVersion`, `releaseValid`, release/candidate rejection reasons, snapshot `releasedArtifactVersion`/`latestCandidateVersion`/`artifactStatus`). Ordinary no-artifact forecast metadata keeps its legacy shape so existing default forecast/research canonical digests are unchanged.
* Optional embedded C12 release-check/manifest/evidence fields are gated when present; C12's independent released pooled calibration path is otherwise untouched.

Preserved: released scoring/weights, seed/draw distributions, strict Lock-In `>`, official Doubtful/Out zero, Sleeper bonuses, refresh-on-request, pruning off by default, raw play-by-play temporary-only, no auto-fit in refresh/lookup, prior forecast/snapshot IDs, inactive experimental candidates, no activation, no main/plan edit.

## 2. Baseline, DB and artifact hashes

* `BASELINE.json` SHA-256: `879c156bfafc122edc8ee0c9784ab0034d8c2c4bebced3009f99bb2388193522`
* Baseline `MANIFEST.sha256` SHA-256: `0d295938a104956e41ee19c0c7dc0aa06992875be6cfeb6d9cd0e7118bc28f05` (306 files)
* Plan `next-model-improvements.md` SHA-256: `4be4d68565b7d3b95990f45347c1b4dd916f9d2cb600454d2fe325997d0c9ac8` (unchanged)
* Consistent backup/baseline DB SHA-256: `0b3f8b7a8205bc03312904da81fcfafc675606450a8d447ca5ff39330f621987` (106,127,360 bytes; `PRAGMA integrity_check=ok`, read-only immutable probe)
* Main DB raw SHA-256 (unchanged after work): `a5f342656247c9b13bef61624edf07a6d06453a551af69b5c4ab7b5f8128418e` (106,127,360 bytes; `integrity_check=ok`)
* Baseline `lead_calibration.py`: `ef79e35f9b712bdafd496b6d591ae6e61146001dead601c74268077df4eb2769`; baseline `model.py`: `c036293766c5e18b41206f6ec31061be2bd827d2f059f237a92a1e287986e596`; baseline `service.py`: `7c21f3bd515367e54bd6e30912efb2848e66983e05a923b1f33a278f4ec1e770`; baseline `openapi.json`: `7fcff71eda154e383029dcab36f47e7e0a74245d0642b58f9e3f55dd51baf5ba`.
* Track changed-file SHA-256:
  - `lead_calibration.py`: `4f5b3ec072ccc048d38cf1455b13b3d2b63221b73a87e9b5c277a607f07bf0af`
  - `model.py`: `f0529494ccf065ab4ae113b722f3175973a1644e090f36e4b742d521fac3e7ee`
  - `service.py`: `a8ae7581c85728e138be3257b2a6c0923817f4112741ae0e8766dfd1f15910ff`
  - `lead_calibration_replay.py`: `418066e9a6a2048172d6239670506bfc923f74c6fafcf0c961a53e8e7a8dc404`
  - `openapi.json`: `7f3e339daaa3ca75ce6df59084cf5e0732d1f5fbbd9b85d01b44a994274f5c8d`
  - `test_lead_calibration.py`: `cf7969c4becd36f3aa716b78fac20044a9ca5b3c7fbdfd608e45fac1ad20b71a`
  - `test_lead_release_selection.py` (new): `a6bc301d41447d77531cae7fa63dc55efe2a45a72fb3968f99ab86a0ef9e8406`

## 3. Defect reproduction before/after

Fixture: 20 coherent `test_replay_origin.make_row` games dated `2026-11-01` through `2026-11-20` for player `p1`/DEN; `model.forecast` default `n=320`, `seed=7`, weights `{"pts": 1.0}`, issue `2026-12-02T12:00:00Z`, tipoff `2026-12-02T15:00:00Z`, `model.VERSION=quarter-role-closing-6`, `calibration=None`; matching inactive (`active=False`) fixture artifact fitted for that model/scoring (fit cutoff `2026-11-30`, available `2026-12-01T00:00:00Z`). Shared fixture: `fixtures/c14/c14-audit-repro-fixture.json`.

Pinned baseline/track probe (temporary script in `/tmp/opencode`, deleted after use; equivalent acceptance test `test_lead_release_selection.InactiveArtifactDefaultForecastTest.test_audit_repro_inactive_artifact_and_no_artifact_identical` now runs in the track):

```sh
cd fantasy_projections/subagent_work/<baseline-or-track>
OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 PYTHONDONTWRITEBYTECODE=1 \
  fantasy_projections/.venv/bin/python /tmp/opencode/c14-repro.py "$PWD"
```

**Baseline (before fix):**

```text
baseline projectedFpts:  {"p10": 10.0, "p25": 14.0, "p50": 18.0, "p75": 23.0, "p90": 29.0}
inactive projectedFpts:  {"p10": 10.0, "p25": 13.0, "p50": 16.0, "p75": 20.25, "p90": 26.1}
candidateApplied=False, drawsEqual=False
```

**Track (after fix):**

```text
baseline projectedFpts:  {"p10": 10.0, "p25": 14.0, "p50": 18.0, "p75": 23.0, "p90": 29.0}
inactive projectedFpts:  {"p10": 10.0, "p25": 14.0, "p50": 18.0, "p75": 23.0, "p90": 29.0}
candidateApplied=False, appliedToProjection=False, drawsEqual=True
fallbackReason=NO_POOLED_MAP, candidateRejectionReason=POOLED_BASELINE_ACTIVE_CANDIDATE,
appliedMapSource=none, calibrationVersion=None
```

Shared fixture records baseline quantiles, inactive expected-before/after values, draw SHA-256 `c1d7b21b25e296f2d7050b75c6d3323eb26666b66f4aebd93cc3ef0029e9f4ea`, rows and fit cases.

## 4. Implemented correction: files, functions, schema, API

No database schema/migration change; new immutable records reuse the existing `inputs(name, body)` table with new versioned key prefixes. No CLI/API route or external workflow was added; release creation is an internal operation requiring an explicit reviewer decision.

### 4.1 `fantasy_projections/lead_calibration.py`

* **Constants:** `RELEASE_SCHEMA_VERSION=1`, `RELEASE_KIND="lead_time_calibration_release"`, `RELEASE_PREFIX="lead-release-v1"`, `RELEASE_INPUT_PREFIX="lead_calibration_release"`, `SELECTION_INPUT_PREFIX="lead_calibration_selection"`, `SELECTION_POINTER_KIND="lead_calibration_selection_pointer"`, `RELEASE_DECISIONS`, `INTERNAL_ARTIFACT_KEYS`; new explicit reasons `ARTIFACT_DIAGNOSTIC_ONLY`, `LEGACY_ARTIFACT_POINTER_UNVERIFIED`, `ARTIFACT_RELEASE_PROOF_REQUIRED`, `ARTIFACT_RELEASE_INVALID`, `ARTIFACT_RELEASE_MISMATCH`, `ARTIFACT_RELEASE_NOT_KNOWN_AT_ORIGIN`, `ARTIFACT_RELEASE_CUTOFF_INVALID`, `ARTIFACT_RELEASE_EVIDENCE_INVALID`, `ARTIFACT_RELEASE_ARTIFACT_MISSING`.
* **Storage separation:**
  * `store_artifact(db, artifact)` validates schema/digest, strips internal loader keys, appends only `lead_calibration:<scoring>:<model>:<calibrationVersion>`, idempotent only for identical immutable body, raises on conflicting body, returns `liveSelectionUpdated=False`; never writes the legacy unversioned pointer or selection pointer.
  * `load_artifact(db, scoring, model, *, calibration_version=None, origin=None)` returns exact research version for diagnostic `calibration_version` lookup, otherwise only a released artifact valid as-of `origin` (with `_release` proof attached) or `None`.
  * `load_latest_artifact`, `load_legacy_pointer`, `list_artifact_versions`, `list_release_records`, `load_selection_pointer`, `load_release_selection` implement as-of release resolution, candidate-metadata loading, future-release reporting and legacy-pointer diagnostics. Legacy unversioned pointers are annotated `_legacyPointer=True` and remain diagnostic/unavailable; original pointer rows are preserved.
* **Release operation:**
  * `release_artifact(db, calibration_version, *, scoring_version, model_version, fit_ledger, holdout_gate, source_evidence, reviewer, selected_at, release_cutoff, source_verifier=None, validation_mode="production")` is the sole live-selection updater. It appends an immutable `lead_calibration_release:<scoring>:<model>:<releaseVersion>` record, updates compact `lead_calibration_selection:<scoring>:<model>` only for latest `(selectedAt, releaseVersion)`, and returns the record/binding summary. No non-production/fixture validation mode is accepted (`validation_mode` must be `"production"`).
  * New validation helpers: `_artifact_view`, `artifact_digest`, `_release_digest`, `_fixture_markers`, `_inspect_evidence_markers` (local conservative marker scan plus delegation to C02 `ml_evidence_kind.inspect_evidence` when present), `_parse_cutoff_boundary`, `_validate_artifact_binding`, `_validate_fit_ledger`, `_validate_holdout_gate`, `_validate_source_evidence`, `_validate_c12_selection_binding`, `_validate_reviewer`, `validate_release_selection`.
  * Fit ledger binding requires exact artifact version + SHA-256, model/scoring, matching fit cutoff, max input availability `<= release_cutoff`, non-empty eligible case membership with consistent identity/bucket/timing/blocks, and recomputed counts matching `support`/`sampleSizes` (including frozen 40 outcomes/4 blocks/30 verified-timing minimums); self-asserted artifact counts not backed by cases fail closed.
  * Holdout gate binding requires exact artifact version/SHA-256/model/scoring/cutoffs, valid artifact at holdout start, supported buckets equal to artifact support and complement sparse buckets, metrics/provenance/timing mappings, and recomputation of frozen `release_gate` with `passed=true`, no blockers, authoritative untouched prospective saved-revision holdout, corrected Task 5 harness, no tuning on holdout and all sample/timing/metric/CI gates. A supplied `passed=True` Boolean is not trusted. If C12 `releaseCheck`/`fitManifest`/`selectionGate`/`deploymentRefit` fields are embedded, it additionally requires predeclared real non-retained release-check evidence, frozen predictions preserved, no outcome leakage, exact manifest/predeclaration sha/model/scoring identity and rejects deployment-refit metrics claims.
  * Source evidence requires verified source identity fields plus non-fixture evidence kind; reviewer requires explicit `approved=true`, approved decision and identity; cutoff ordering is enforced. Explicit fixture/diagnostic markers are rejected in production (and override any verifier).
  * Release record schema includes `releaseVersion` digest, model/scoring/calibration version, artifact SHA-256, fit cutoff, selection/release cutoffs, reviewer/decision/source metadata, status/activation flags, gate summary, compact `evidenceBinding` (artifact/ledger/gate/source hashes, max input availability, supported/sparse buckets, optional C12 binding) and `evidenceSummary`. Selector revalidates record digest, binding, cutoff/future isolation and artifact digest on every use; tampered records reject.
* **Selection:**
  * `select_calibration(...)` is production by default: only a structurally/causally valid, non-diagnostic artifact with a valid release record bound to exact digest/version/model/scoring at the forecast origin can apply a supported verified bucket; `active=True`, tuning overrides and legacy pointers cannot activate. All fallback paths use only the externally supplied `pooled_cdf` (or `None`), never `artifact["pooledCdf"]`.
  * Added `select_diagnostic_calibration(...)` as the separate explicit internal research path (`diagnosticOnly=True`, `activationAllowed=False`, `candidateActive=False`); explicit legacy diagnostic flags delegate to it. `tune_lead_calibration` and `_cdf_for_case` use the diagnostic path; `lead_calibration_replay` holdout comparison calls it explicitly.
  * New metadata keys are added only when a lead artifact/release is involved (`_extend_release_metadata`), preserving ordinary no-artifact forecast metadata shape and existing canonical forecast digests.
* **Summaries:** `public_artifact_summary` accepts release/pooled/candidate context and separates applied `calibrationVersion`/`appliedMapVersion`/`releasedArtifactVersion` from `candidateVersion`/`latestCandidateVersion`/`artifactStatus`, with `releaseValid`, release fields, rejection reasons and `fallbackStatus`; unreleased active artifacts report `pooled_fallback`/`ARTIFACT_RELEASE_PROOF_REQUIRED`, inactive candidates report `pooled_baseline`/`POOLED_BASELINE_ACTIVE_CANDIDATE`, legacy pointers report `LEGACY_ARTIFACT_POINTER_UNVERIFIED`. `baseline_calibration_summary` stays pooled-baseline with additive nullable fields.

### 4.2 `fantasy_projections/model.py`

* `forecast(...)` adds optional keyword `lead_release=None` (also discovers `_release` on `lead_calibration`), passes the externally supplied pooled CDF/version and release proof to production selection, computes `effectiveCalibrationVersion`, and records applied map/release fields only when a lead artifact was involved. No changes to sampling, scoring, zero/unavailable branches, seeds, or forecast IDs; default no-artifact canonical output/digests preserved.
* Research export lead context includes the new applied/release fields only when lead artifact metadata is present.

### 4.3 `fantasy_projections/service.py`

* `_lead_calibration_output(db, scoring_version, issued, validation)` (normal refresh call site) now loads as-of `load_release_selection` plus latest candidate versions via `load_latest_artifact`/`list_artifact_versions`, never fits/tunes. It returns a released artifact (with proof) only when valid as-of `issued`; otherwise returns latest research/future/legacy candidate for diagnostic metadata while production selection rejects it, and reports `candidateVersionsLoaded`, `selectionStatus`, release/candidate fields. Snapshot IDs/bytes/other refresh logic unchanged.

### 4.4 `fantasy_projections/lead_calibration_replay.py`, `openapi.json`, tests

* `lead_calibration_replay` uses explicit `select_diagnostic_calibration` for holdout/tuning diagnostic comparison; no behavior claim/activation.
* `openapi.json` additive docs for `LeadCalibrationSummary` new fields/statuses/reasons (`latestCandidateVersion`, `releasedArtifactVersion`, `artifactStatus`, `release*`, `appliedMapVersion/Source`, `candidateVersion/Active/Applied`, `structuralValidationOnly`, etc.) and new fallback reasons.
* `test_lead_calibration.py` updated for release/diagnostic separation and new helper fixtures; new `test_lead_release_selection.py` (9 tests) covers audit repro, external pooled parity, invalid/future/unsupported/legacy/active/research-override fallback, release evidence/reviewer/self-asserted support/gate/source/C12-binding rejection matrix, source verifier and immutable artifact tamper, historical as-of/future release isolation with earlier release preservation, wrong model/scoring rejection, and a normal offline service refresh fixture with stored candidate versions confirming baseline forecast scores/draws/forecast IDs unchanged and `candidateApplied=false`.

## 5. Shared contract, fixtures and manifest (new unique paths only)

| Artifact | Shared relative path | SHA-256 |
| --- | --- | --- |
| Contract markdown | `contract/c14-lead-release-selection-contract.md` | `d2089010d3fcea731ea01c8b2e98f5119d475788872a0bf6f54ee0c16fbf1177` |
| Contract JSON | `contract/c14-lead-release-selection-contract.json` | `fd4c13de760523d724240689af49cdfb1ab886163c48f60f6eccba4eab40103f` |
| Audit repro fixture | `fixtures/c14/c14-audit-repro-fixture.json` | `770b8cb1ec68f0c6f8c75784ead275c467f072c236f7c2aae69b62d89b835456` |
| Fixtures README | `fixtures/c14/README.md` | `1b0e02f686d32c3b08851926bbe5281c7d447755b84a551ab0fec939b7d55428` |
| Shared manifest | `manifest/c14-lead-release-selection-manifest-20261224-074742.json` | `3003ca799f17eca9aaa107294a5232e8a1769fa5f2e678b2ac244f074d285ad7` |
| Manifest sidecar | `manifest/c14-lead-release-selection-manifest-20261224-074742.json.sha256` | verifies OK (`sha256sum -c` in `manifest/`) |

All shared fixture data is synthetic contract-only (`syntheticOnly=true`, `notRealEvidence=true`, `authoritativeEligible=false`, `realEvidenceBound=false`, `activationAllowed=false`); no existing shared files were modified. No temporary generator/probe was retained in shared.

## 6. Verification commands and results

Environment: pinned `/home/aether/Documents/fantasy/fantasy-projections/fantasy_projections/.venv/bin/python` (Python 3.14.10), threads env=2, `PYTHONDONTWRITEBYTECODE=1`, `PYTHONPATH=.`, `env -u FANTASY_PROJECTIONS_BASELINE_DB`, temp dirs under `/tmp/opencode`.

1. **py_compile (final track files):**

```sh
cd fantasy_projections/subagent_work/fantasy-projections-track-goal-corrective-c14-20261223-180348
OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 PYTHONDONTWRITEBYTECODE=1 \
  fantasy_projections/.venv/bin/python -m py_compile \
  fantasy_projections/lead_calibration.py fantasy_projections/model.py \
  fantasy_projections/service.py fantasy_projections/lead_calibration_replay.py \
  fantasy_projections/test_lead_calibration.py fantasy_projections/test_lead_release_selection.py
# PINNED_PY_COMPILE_OK (pycache removed)
```

2. **Targeted tests (final):**

```sh
env -u FANTASY_PROJECTIONS_BASELINE_DB PYTHONPATH=. PYTHONDONTWRITEBYTECODE=1 \
  OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2 NUMEXPR_NUM_THREADS=2 \
  TMPDIR=/tmp/opencode/c14-targeted \
  fantasy_projections/.venv/bin/python -m unittest \
  fantasy_projections.test_lead_calibration fantasy_projections.test_lead_release_selection
# Ran 29 tests in 3.248s — OK
```

3. **Default forecast canonical digest regression tests:** `test_ml_scoring_adapters.A16bScoringAdaptersTest.test_default_forecast_unchanged_and_canonical_scoring_parity` and `test_released_score_export_a03a.FixturePublicationTest.test_fixture_manifest_checksums_parity_and_rescore_expectations` — `Ran 2 tests in 0.015s — OK` (after conditional metadata-shape preservation); included in full suite pass below.

4. **Full suite (final, explicit all 61 modules):**

```sh
cd fantasy_projections/subagent_work/fantasy-projections-track-goal-corrective-c14-20261223-180348
modules=$(ls fantasy_projections/test_*.py | sed 's#/#.#g; s#\.py$##' | tr '\n' ' ')
env -u FANTASY_PROJECTIONS_BASELINE_DB PYTHONPATH=. PYTHONDONTWRITEBYTECODE=1 \
  OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2 NUMEXPR_NUM_THREADS=2 \
  TMPDIR=/tmp/opencode/c14-tmp \
  fantasy_projections/.venv/bin/python -m unittest $modules
# Ran 1168 tests in 403.753s — OK (skipped=7), EXIT:0
```

Note: an earlier full-suite run reproduced six pre-existing `test_ml_replay_runner` fixture-permission failures because the read-only baseline's `implementation/fixtures/a06a_portable_replay_bundle` copies with 444/555 modes; making only the track's temporary copy of that fixture bundle user-writable (matching main's 644/755 modes; no source/shared/main edit) let those tests run normally. Two initial default-forecast canonical-digest failures from additive metadata on the no-artifact path were corrected by conditional metadata extension and verified above.

5. **C02 compatibility check:** temporarily copied C02 track's `ml_evidence_kind.py` into the track, ran the 29 targeted tests (all OK, `C02_COMPAT_EXIT:0`), then removed the temporary file. C14 delegates marker/fixture classification to C02 when present and rejects explicit fixture/diagnostic/conflict evidence; unmarked structural fixtures (no explicit markers) remain usable for unit tests without claiming real evidence.

6. **Patch dry-run:** `patch --dry-run -p1` against baseline copies of the six modified files plus new test file — `PATCH_DRY_RUN_EXIT:0`.

7. **Baseline/main DB integrity and hashes:** read-only immutable SQLite probes report `integrity ok` for baseline copy, main DB and backup; main DB raw SHA-256 and backup/baseline DB SHA-256 unchanged from `BASELINE.json`. No writes to main DB/data, baseline, plan, other tracks or shared existing files.

8. **Cleanup:** temporary probe scripts, `/tmp/opencode/c14-*` probe DB/temp dirs/logs and track `__pycache__` removed (`/tmp/opencode/c14-tmp` final-suite temp directory and final verification log cleaned after capturing results); shared manifest sidecar verified; track retained as isolated source handoff for coordinator review.

## 7. Real evidence limitations / blockers

* **C13 contract/evidence absent at implementation time:** the shared C13 lead-fit ledger contract was not present in `shared/contract` while C14 was implemented (`state` showed C13 running). C14 defines and publishes the exact required fit-ledger/holdout-gate/source-evidence fields in `contract/c14-lead-release-selection-contract.*` and fails closed without them; C13/integration must reconcile field names or add an explicit adapter before any real release. No C13 code was copied into this track.
* **No real lead evidence in main:** there is no authoritative prospective saved-revision lead holdout with ≥150 cases, ≥40 per supported bucket, ≥4 week blocks and ≥80% verified timing; no real fit ledger/frozen holdout gate/source evidence; no stored lead artifact or release selection in main. All release-positive tests use temporary fixture DBs with synthetic structural evidence and never touch main or activate a model.
* **C12 baseline coordination:** C12 completed during this work and published `c12-selection-gate-1`; C14 implements optional embedded C12 release-check/manifest/deployment-refit validation and leaves C12's released calibration selection unchanged. No C12 files were modified.
* **C02 integration:** C02's canonical `ml_evidence_kind.py` is not in the frozen C14 baseline; C14 delegates to it when present (verified) and has a conservative local marker scanner otherwise. Coordinator should merge C02's module and rerun C14 targeted tests (documented pass with temporary module).
* **No activation claim:** default remains released model/scoring; lead-specific artifact remains inactive and unavailable in production until genuine C13/C12/reviewer evidence exists and a real reviewer release selection is explicitly recorded. No real predictive/coverage claim is made.

## 8. Integration / consumer handoff

* **C13:** implement/publish fit ledger membership/counts and frozen holdout gate/source evidence matching contract §2.2–§2.4 (`artifactVersion` + `artifactSha256`, model/scoring, fit cutoff, max input availability, eligible case list with outcome/bucket/timing/model/scoring/block fields, holdoutStart/Cutoff, supported/sparse buckets, metrics/uncertainty/provenance/timing, source manifest/verifier/verifiedAt). `fit_lead_artifact` must remain inactive by default and never self-release; C14 release operation remains the only live-selection update.
* **C12:** continue owning released pooled calibration selection; pass only the actual released pooled CDF/version through `calibration`; C14 fallback uses no map when absent. If embedding C12 evidence in lead release docs, include exact `releaseCheck`/`fitManifest`/`deploymentRefit` fields validated by `_validate_c12_selection_binding` (predeclared real non-retained gate, frozen predictions preserved, no outcome leakage, exact manifest/predeclaration identity).
* **C02:** merge canonical evidence-kind module; C14 delegates and rejects explicit fixture/diagnostic/conflict markers; no fixture authority switch.
* **Coordinator/reviewer:** apply focused patch `implementation/goal-corrective-c14-patch-20261224-080600.diff` to the merge worktree, reconcile `model.py`/`service.py` hunks by function with C09/C10/C12/C13, preserve C02 delegation, run targeted C14 tests plus full suite and default digest tests, and keep all lead artifacts inactive/unreleased until genuine evidence and explicit reviewing Codex release decision exist. No main/plan/shared existing files were edited by this track.
