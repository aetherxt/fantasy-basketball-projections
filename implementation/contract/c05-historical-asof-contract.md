# C05 historical as-of decision/evidence handoff contract (C04/C06/C09)

**Status:** implementation complete and synthetic fixture-verified on temporary DBs. Real independently verified decision evidence remains unavailable (`INDEPENDENT_SOURCE_UNAVAILABLE`); no fixture counts toward real gates or activation. Main/plan were not edited by C05.

Machine-readable contract: `contract/c05-historical-asof-contract.json`  
Synthetic timeline fixtures: `fixtures/c05/c05-historical-asof-fixtures.json`  
Manifest: `manifest/c05-historical-asof-manifest-20261224-073352.json` (+ `.sha256`)  
Depends on C03 patch: `implementation/goal-corrective-c03-patch-20261223-204327.diff` (schema v4 / verification contract v3); C05 patch is a delta over the C03-integrated slice.

## Versions and resolver

- C05 contract: `c05-decision-evidence-asof-1`
- C03 dependency: decision evidence `lock-in-decision-evidence-3`, evidence record `lock-in-evidence-record-3`, verification `lock-in-evidence-verification-3`, schema `4`
- Public resolver: `lock_in.resolve_decision_state(db, decision_id, *, as_of=None) -> dict`
- Shared internals: `_fetch_decision_evidence(..., as_of=)`, `_fetch_decision_evidence_history(..., as_of=)`, `_decision_with_evidence(..., as_of=)`, `_fetch_decision(..., as_of=)`, `list_decisions(as_of=)`, `grade_as_of(now=)`, `finalize(now=)`, `prospective_sample.*(..., as_of=)`, `form_replay.grade_decision/prospective_report(..., now=)`.
- No-cutoff reads keep the existing latest view with additive fields; all previous keys are preserved.

## Time semantics (independent clocks)

- `decisionAt`: claimed or independently verified provider action/source-event time. It classifies pre-tip/timing; it is never substituted for local availability.
- `recordedAt`: actual local decision recording time. Historical decision existence requires `recordedAt <= asOf` (inclusive canonical UTC comparison).
- Evidence revision availability is its persisted `recorded_at` / `persistedAt` and any payload `evidenceAttachedAt` (`<= asOf`). Linked source records in `lock_in_evidence_records` must have `importedAt <= asOf`, `verifiedAt <= asOf` when claiming independent verification, and `retentionExpiresAt > asOf` (future-imported / future-verified / expired records are ineligible, explicitly flagged and never authoritative).
- `asOf` at exact UTC boundaries is inclusive observed-state selection; `Z`, `+00:00` and offset spellings are compared canonically in UTC. Prediction opportunities still apply their own stricter pre-tip/deadline rules.
- No later decision existence or evidence revision leaks backward. At/before local record time:
  - general `list_decisions(as_of)` hides the decision;
  - direct `decision_id` lookup returns empty `decisions` plus `historicalUnavailable` with reason `DECISION_NOT_RECORDED_AT_CUTOFF` (no later timestamps/details leaked);
  - `resolve_decision_state` returns `decisionAvailable=false`, `reason=DECISION_NOT_RECORDED_AT_CUTOFF`;
  - `grade_as_of` / `finalize(now=...)` raise `HistoricalDecisionUnavailable` (`DECISION_NOT_RECORDED_AT_CUTOFF`; `DECISION_RECORDED_AT_UNKNOWN` for unknown local timing).
- Existing `FINALIZATION_BEFORE_DECISION` (cutoff before claimed decisionAt) and `ForecastRevisionExpired` errors are preserved.
- Retrospective validation reports actual later import/verification/attachment times separately and never backdates them. `retrospectiveValidation` carries `sourceEventTime`, `decisionAt`, `recordedAt`, `evidencePersistedAt`, `evidenceAttachedAt`, `importedAt`, `verifiedAt`, `providerPublishedAt`, `actualObservedAt`, `verifiedLaterThanSourceEvent`, `verifiedLaterThanDecisionRecord`, `verifiedLaterThanEvidencePersisted`, `verificationAvailableAtAsOf` and per-record summaries.

## Selection and availability

Within the visible cutoff revisions, select the highest append-only `evidence_revision` (stable ordering; canonical timestamp filtering handles equivalent UTC offsets). Exclude revisions whose payload attach time or linked source import is later than `asOf`. Unknown persisted-time rows are flagged `timingUncertain` and never authoritative; known selectable rows take precedence, otherwise an unknown-timing row is returned labelled `unknown_timing_legacy`. Missing old revision rows never fall back to a later revision: `evidenceAvailability` is `no_evidence_revision_at_cutoff` with an explicit legacy/unavailable state.

`evidenceAvailability` values: `current_latest`, `persisted_at_cutoff`, `no_evidence_revision_at_cutoff`, `legacy_record_without_persisted_evidence`, `unknown_timing_legacy`, `linked_source_expired_at_cutoff`.

Decision views additively expose: `evidenceAsOfContractVersion`, `evidenceAvailability`, `evidenceTimingUncertain`, `decisionTimingUncertain`, `evidenceAsOf`, `evidenceRecordedAvailability`, `historicalClassification`, `currentSafety`, `retrospectiveValidation`. `evidenceHistory` contains only revisions visible at the cutoff; future revisions are not listed.

## Historical metadata vs current safety

- `historicalClassification` preserves the selected revision's recorded class/timing/verification status and recorded authoritative/prospective flags, revision, persistedAt, decisionAt, recordedAt. For a pre-C03-migration preserved revision the original `independently_verified_contemporaneous` class remains visible as historical metadata.
- `currentSafety` applies C03 current v3 verification safety and cutoff eligibility: linked records must be current-contract non-fixture independently verified with structural/capture/provider proof, 64-hex digest, sourceRecordId, empty blockers, imported/verified by cutoff and not expired. Otherwise `effectiveAuthoritativeVerified`, `effectiveIndependentSourceVerified`, `effectiveProspectiveEligible`, `effectiveAuthoritativeProspectiveEligible` are false with explicit blockers (`CURRENT_SAFETY_DOWNGRADED`, `NO_INDEPENDENT_CAPTURE_PROOF`, `INDEPENDENT_SOURCE_UNAVAILABLE`, `LEGACY_*`, `EVIDENCE_RECORD_MISSING`, `EVIDENCE_RETENTION_EXPIRED_AT_CUTOFF`, `EVIDENCE_VERIFIED_AFTER_CUTOFF`, `HISTORICAL_EVIDENCE_TIMING_UNKNOWN`, etc.).
- Top-level `authoritativeVerified` / `independentSourceVerified` / `authoritativeProspectiveEligible` reflect this effective safety; top-level `prospectiveBlockers` and `evidenceVerificationBlockers` include safety blockers. Archived unsupported authority never counts toward prospective samples or gates.
- `prospective_sample` threads `as_of`: `list_decisions(as_of)` annotates via `analyze_decisions(..., as_of=asOf)`; decisions recorded after cutoff are excluded; linked record cutoff/expiry/verification blockers are added; `form_replay.prospective_report(db, now=...)` uses the same cutoff so a latest-read annotation cannot undo prior selection.

## Results, dedup identity and reconstructed grades

- `_compute_finalization` resolves the decision/evidence state at the requested cutoff before building payload/result identity. `resultIdentity`/`_canonical_result` therefore use historical selected evidence and visible history count; repeating a historical grade after a later attachment deduplicates with no new result row.
- New evidence can change current metadata/eligibility and current result identity, but previously stored score/odds rows remain immutable.
- `list_decisions(as_of)` continues filtering stored results by `finalizationCutoff <= asOf` and keeps actual execution times. It adds `resultRecordedAt`, `resultRecordedAtCanonical`, `actualExecutionTime`, `storedAfterRequestedAsOf`, `reconstructedStoredLater`; `grade_as_of` separates `storedResultRecordedAt` from `storedResultFinalizationCutoff`. Stored result payloads are not rewritten; as-of views set exposed `decisionEvidence` to cutoff-selected evidence rather than overlaying latest evidence via fallback/setdefault.
- `grade_as_of`/read-only historical `finalize` (without `persist_replay`) remain read-only and do not write results/audit/evidence rows; persisted historical replay rows keep true execution `recordedAt`/`executedAt`.

## C03 migration handoff

C03 migrations preserve original decision-evidence revision payloads/classifications/timestamps and append a conservative downgrade revision at actual migration time, retaining exact legacy payload/classification in `lock_in_evidence_migration_audit`. C05 as-of before migration selects the preserved original revision with original class as metadata but `currentSafety.downgradedFromRecordedAuthority=true` and effective authority/prospective false; as-of at/after migration selects the appended local/self-reported downgrade revision with original revision still in history/audit.

## Consumer handoff

- **C04:** resolve actual decision/evidence/grade records at the weekly event cutoff with `resolve_decision_state`/`list_decisions(as_of)`/`grade_as_of`. Only currentSafety effective authoritative/prospective eligible + C03 current non-fixture independent linked proof may count; keep historical metadata separate; fixture diagnostic markers never count; use `finalizationCutoff` vs actual `recordedAt` separately for stored vs reconstructed grades.
- **C06:** C06 owns response ordering fields (`resultOrder`, `supersededByLaterResult`, `authoritativeCurrent`) on newly persisted historical replay results; C05 leaves them unchanged. C06 must rebase its ordering fix on C03+C05-integrated `lock_in.finalize`/`grade_as_of` and preserve historical evidence selection, no-later-revision leak and dedup identity stability across later attachments.
- **C09:** C05 consumes `fixtures/c09/c09_c05_asof_handshake.json`: `asOf` is local/state cutoff; `recordedAt`/`executedAt`/`storedResultRecordedAt` remain actual execution times; B02/C09 `completion_check_at` eligibility remains authoritative at the requested cutoff; historical grade/finalize are read-only unless `persist_replay`; reconstructed results stored later are labelled.

## Fixtures, limitations and real evidence

`fixtures/c05/c05-historical-asof-fixtures.json` is explicitly `syntheticOnly=true`, `notRealEvidence=true`, `notRealGates=true`. Its trusted `c05_fixture_verifier_adapter` is a synthetic test-only verifier callable with diagnostic marker `C05_TEST_ONLY_FIXTURE_VERIFIER`; it exercises the C03 application-verifier contract path only and is never real authority. The fixture covers the audit timeline (record Dec 20 12:00, read 12:03, import 12:05, attach 12:10; historical list/grade stay revision 1 retrospective_local while later/current query resolves revision 2 when applicable), C03 fabricated inline export no-authority, missing old revision no-later-synthesis, expired source record and same-timestamp/UTC-offset ordering.

**Real blocker:** no real Sleeper Lock-In decision-record endpoint, provider signature or independently captured real decision artifact exists in this environment; default C03 disposition remains `INDEPENDENT_SOURCE_UNAVAILABLE`. All C05 fixtures are synthetic contract tests and never count toward real prospective samples, weekly gates or activation. No model, scoring default, strict `FPTS > scoreToBeat`, bonus, Doubtful/Out zero, refresh-on-request, pruning-off, raw-PBP-temp-only, no-auto-fit or inactive-candidate behavior changed.
