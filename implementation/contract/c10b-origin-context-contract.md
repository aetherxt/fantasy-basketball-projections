# C10b released calibration origin opportunity/context contract

**Contract version:** `c10b-origin-context-1`
**Opportunity contract version:** `c10b-pregame-opportunity-1`
**Classification:** synthetic contract-only fixture; never real evidence or release authority.

## Opportunity record

`calibration_origin.build_pregame_opportunities(index_or_db, target_dates=..., origins=...)`
returns deterministic opportunities with fields:

`caseId`, `gameId`, `playerId`, `targetDate`, `predictionOrigin`, `team`,
`opponent`, `home`, `away`, `tipoff`, `opportunitySource`,
`opportunityEvidence` (`revisionId`, `availableAt`, `scheduleRevisionId`,
`scheduleKnownFrom`, `rosterSnapshotIssuedAt`, `universeRevisionId`,
`teamSource`, `teamBasis`, `membershipStatus`, `scheduleBoundaryRevisionId`,
role-event/injury/scoring revision digests), `fixedPregame`, `authoritative`,
`diagnosticOnly`, `approximationLabels`, `week`, `homeAway`, additive
`contextRow` (pregame identity only, never outcome stats), and
`weekAssignmentSource`.

- Source: `pregame_origin_schedule_roster_revision`.
- Default per-case origin: target date `12:00:00+00:00` (explicit per-date
  origins supported). `predictionOrigin` must be strictly before the supplied
  origin-known schedule `tipoff`; otherwise the candidate is excluded and
  counted under `opportunityErrors` (`PREDICTION_ORIGIN_NOT_BEFORE_TIPOFF`).
- Authoritative opportunities require verified origin roster snapshot/team
  spell/trade membership, an authoritative origin-known schedule revision with
  resolved home/away and tipoff, and no approximation labels. Missing schedule
  or missing/ambiguous identity yields zero authoritative opportunities, never a
  fabricated identity from later outcomes.
- Same-day finals and target-day outcome rows are excluded from pregame priors
  and forecasts; one-game weeks use the shared verified boundary calendar.
- Legacy outcome-row identity fallback remains labelled
  `opportunitySource="legacy_outcome_row_retrospective"`,
  `fixedPregame=false`, `authoritative=false`, `diagnosticOnly=true`,
  approximation `OPPORTUNITY_FROM_LEGACY_OUTCOME_ROW_RETROSPECTIVE` and can
  never enter an authoritative fit (`fitMetadata.authoritativeFitEligible=false`).

## Per-origin historical inputs

`OriginContextProducer.build_case_context(opportunity)` /
`forecast_opportunity(...)` resolve each origin through the shared
revision-aware `EvidenceIndex`:

- appearance and team rows are selected at the case prediction origin;
  superseded earlier revisions are reconstructed rather than only filtering
  current rows; later corrections stay excluded until their actual availability;
- team pace and team history for matchup/closing/role context come only from
  origin-selected rows; block-prefix role HMM/priors/closing models are fitted
  at the block origin from origin-known rows and cached by a deterministic
  digest of the consumed histories, team rows, pace map, role revision digest,
  scoring and model versions (key prefix `c10b-block:`);
- role events use `role_events.resolve_model(db, origin)` when C17 is present
  (half-open `known_from`/`known_until`, selected version IDs/digest) and an
  equivalent legacy fallback otherwise;
- injuries use the C08 durable strict adapter
  `injury_report_history.replay_injuries_at(db, origin, availability="strict")`;
  verified Out/Doubtful applies official zero, clear/unknown assumes playing;
- scoring uses `EvidenceIndex` scoped origin snapshot resolution (C24); explicit
  caller scoring overrides are labelled non-strict alternate configuration;
- profiles use `model.make_profile` on origin-known rows (C18 validated donor
  path once merged), carrying `profileIdentity`/`sourceDigest` and
  `donorCoverage` additively.

## Outcomes and coverage

Outcome rows are attached after prediction context through the C10a seam
(`replay_cases_origin_report(..., label_hook=...)` accepts an external C10a
label resolver; the built-in fallback classifies the shared
`grading_evidence` status and enforces label availability by
`fitInformationCutoff`). Prediction inputs, candidate membership, seed
(`sha256(playerId:gameId)` truncated 16 hex) and draw arrays are independent of
outcome team/opponent/box changes. An outcome whose actual team/opponent
disagrees with the fixed pregame opportunity is marked
`outcomeAttachment.status="out_of_universe"` with label status
`legacy_diagnostic` (approximation `OUTCOME_IDENTITY_OUTSIDE_ORIGIN_OPPORTUNITY`)
while its forecast remains identical.

Reports expose `counts` (candidate/selected/input-eligible, prior insufficient,
profile unavailable, opportunity errors, authoritative/legacy/provisional/
pending/excluded/unavailable, cases returned), `labelStatusCounts`,
`labelEligibilityCounts`, `sourceCounts` (`opportunitySourceCounts`,
`opportunityApproximationLabels`, `outcomeAttachmentCounts`,
`missingOlderRevisionsCases`, `revisionRowsSelected`,
`legacyBlankKnownFromRows`), `fitMetadata` (`originEvidenceAuthoritative`,
`originApproximationLabels`, `diagnosticActualTargetMatching`,
`legacyDiagnosticFallback`, `missingOlderRevisions`) and per-case provenance
`coverage`/`originIdentity`/`roleEventProvenance`/`injuryProvenance`/
`blockModels`.

## Call-site integration (this slice)

- `calibration.replay_cases` / `calibration.fit_release` accept
  `evidence_index=...` (plus `opportunities=...`, explicit cutoff/source/label
  fields and `diagnostics`) and dispatch to `calibration_origin`.
- `service._refresh_build` passes `evidence_index=index`,
  `fit_information_cutoff=issued`, `fit_cutoff_source="refresh_issued"`,
  `label_source=db`, `league/season/roster`, captures diagnostics and records
  `fitAttempt`/`fitStatus`/`refitPending` on the snapshot validation when no
  authoritative fit is available; no calibration artifact is fabricated.
- `EvidenceIndex.evidence(calibration_mode="prefix")` calls the same shared fit
  with `fit_information_cutoff=origin_iso`,
  `fit_cutoff_source="replay_origin"`, `label_source=self.db` and attaches
  `fitAttempt` to the unavailable selection/entry; prefix cache key includes
  origin + `c10b-origin-context-1` as an interim guard
  until C11 replaces it with full consumed-state identity.

## Consumer handoff

- **C10a:** use `opportunities=...` and/or integrate
  `OriginContextProducer.build_case_context` into `replay_cases_report`; supply
  the C10a label resolver through `label_hook` so label availability/completion
  remains C10a-owned while prediction identity/inputs stay fixed pregame.
- **C11:** include `originContextVersion`, selected opportunity set digest,
  block model `consumedEvidenceDigest` inputs (histories/team rows/pace/role
  digest/scoring/model), and profile source digest in prefix/profile cache keys.
- **C12:** consume `authoritativeCases`/`fitMetadata` and freeze opportunity
  membership before untouched release-check; never use legacy diagnostic
  fallback as gate evidence.
- **C16a/b/c:** consume fixed pregame opportunity identity, per-origin role/
  injury/scoring provenance and coverage diagnostics; actual-matched legacy
  rows stay explicit diagnostic.
- **C07:** manifest hash is in
  `manifest/c10b-origin-context-manifest-<UTC>.json`.

## Real evidence blocker

The frozen main database has zero authoritative `schedule_revisions` /
`matchup_week_boundaries` rows and no historical origin roster snapshots; no
real authoritative opportunity/universe or verified historical outcome evidence
exists for release calibration. Synthetic fixtures establish contract behavior
only. Default released model `quarter-role-closing-6` remains unchanged; no
candidate is activated and all preserved constraints (strict Lock-In `>`,
Doubtful/Out zero, Sleeper bonuses, refresh-on-request, pruning off, raw PBP
temp-only, no auto-fit) remain in force.
