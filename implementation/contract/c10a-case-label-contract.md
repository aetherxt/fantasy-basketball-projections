# C10a shared case/label contract (with C10b and calibration consumers)

**Contract version:** `c10a-case-label-1`
**Target label version:** `c10a-target-label-1`
**Fit metadata version:** `c10a-fit-metadata-1`
**Classification:** synthetic contract-only fixture; never real evidence or release authority.

This contract separates three times that were previously conflated by
`calibration.replay_cases`:

1. **`predictionOrigin`** — the exact UTC pregame instant at which forecast
   inputs are selected. Prior appearance/team revisions, role events and
   context must be known at or before this origin (`known_from <= origin`, and
   `known_until` is exclusive). Target outcome availability is **not** checked
   against this instant.
2. **`labelAvailableAt`** — the observed availability of the actual outcome
   revision selected as-of `fitInformationCutoff` (plus verified final
   completion from C09). A label may be observed after `predictionOrigin`.
   Blank legacy availability stays `null` and is never backdated; date-only
   availability is conservatively the last representable instant of that UTC
   day.
3. **`fitInformationCutoff`** — the exact UTC instant (or conservative
   end-of-day inclusive date boundary for legacy date-only direct calls) that
   bounds labels eligible for fit/selection. Availability at exact equality is
   included; any later instant is ineligible.

## Producer/consumer functions (`calibration.py`)

- `replay_cases_report(histories, team_history, scoring, through, *, ..., fit_information_cutoff=None, label_source=None, completion_check=None, opportunities=None, min_prior_games=14, ...)`
  returns the full structured report:
  - `cases`: released-compatible ordered list (authoritative + included legacy
    diagnostics by default).
  - `authoritativeCases`, `legacyDiagnosticCases`, `provisionalCases`.
  - `provisionalLabels`, `pendingLabels`, `excludedLabels`,
    `unavailableLabels` (separately reported diagnostic sets).
  - `counts` / `labelCounts`, `labelStatusCounts`, `labelEligibilityCounts`,
    `sourceCounts` / `originEvidenceCounts`, `fitInformationCutoff`,
    `provenance`.
- `replay_cases(..., fit_information_cutoff=None, ...)` returns a `CaseList`
  (list subclass) of released-compatible cases with the report and diagnostic
  lists attached as attributes. `->` default excludes provisional, pending,
  excluded and unavailable targets.
- `fit_release(..., fit_information_cutoff=None, label_source=None,
  completion_check=None, opportunities=None, diagnostics=None)`:
  - exact UTC cutoff + authoritative verified labels → authoritative fit
    (`fitMetadata.fitStatus="fit_authoritative_labels"`,
    `authoritativeFitEligible=true`);
  - exact UTC cutoff with insufficient authoritative labels → returns `None`
    and populates diagnostics with
    `fitStatus="UNAVAILABLE_..."`, source counts and
    `releasedFallbackRetained=true` (caller must retain existing default /
    fallback rather than train on provisional or legacy labels);
  - historical date-only/implicit legacy call → conservative boundary and a
    clearly labelled diagnostic fit
    (`fitMetadata.fitStatus="diagnostic_date_only_cutoff"`,
    `authoritativeFitEligible=false`, `diagnosticOnly=true`), using only
    released-compatible labels (provisional still excluded).
- `fit` / `choose_count_stats` accept `allow_diagnostic=False` and filter
  target labels by status; provisional labels are never allowed even in
  diagnostic fits.
- C10a passes explicit cutoffs at normal call sites:
  - `service._refresh` / `_refresh_build`: `fit_information_cutoff=issued`,
    `fit_cutoff_source="refresh_issued"`, `label_source=db`.
  - `replay_origin.EvidenceIndex.evidence(calibration_mode="prefix")`:
    `fit_information_cutoff=origin_iso`,
    `fit_cutoff_source="replay_origin"`, `label_source=self.db`. Cache key
    includes origin and `c10a-case-label-1` (C11 owns full consumed-state
    content identity).
  - `form_replay.fit_origin_artifacts`: `fit_information_cutoff=issueTime`,
    `fit_cutoff_source="replay_origin"`; local rolling origin rows preserve
    `_known_from`/`_known_until` metadata.

## C10b pregame opportunity interface

`opportunities` is an iterable of dicts. Required identity fields:

```json
{
  "caseId": "immutable id",
  "gameId": "g",
  "playerId": "p",
  "targetDate": "YYYY-MM-DD",
  "predictionOrigin": "2026-10-29T12:00:00+00:00",
  "team": "DEN", "opponent": "LAL", "home": "DEN", "away": "LAL",
  "tipoff": "2026-10-29T23:00:00+00:00",
  "opportunitySource": "pregame_origin_schedule_roster_revision",
  "opportunityEvidence": {"revisionId": "...", "availableAt": "..."},
  "fixedPregame": true, "authoritative": true, "diagnosticOnly": false,
  "approximationLabels": []
}
```

- `predictionOrigin` must be strictly before a supplied `tipoff` (otherwise
  the candidate is counted under `opportunityErrors` and excluded).
- Target team/opponent/home/away/date/game fields are taken from the
  opportunity (or its optional `row`/`contextRow`), never from a later outcome
  revision, so changing actual outcome identity cannot change the forecast.
- Without `opportunities`, C10a uses a clearly labelled compatibility fallback
  `opportunitySource="legacy_outcome_row_retrospective"` with
  `fixedPregame=false`, `diagnosticOnly=true`,
  `OPPORTUNITY_FROM_LEGACY_OUTCOME_ROW_RETROSPECTIVE`, and records
  `originEvidenceAuthoritative=false` in fit metadata.
- `min_prior_games=14` remains an explicit case minimum; C10b owns the full
  origin universe/profiles and can supply its own eligible opportunities.

## Label record fields

Every case provenance carries `targetLabel` (full label) and flattened
`predictionOrigin`, `fitInformationCutoff*`, `labelAvailableAt`,
`labelRevisionId`, `labelRevisionHash`, `labelStatus`, `labelEligibility`,
`labelAuthority`, `scoringVersion`, `modelVersion`, `caseId`, `gameId`,
`playerId`, `targetDate`, `opportunitySource`, and
`approximationLabels`.

Label fields include:

- `caseId` (`origin|targetDate|playerId|gameId` via
  `replay_origin.case_id`), `gameId`, `playerId`, `targetDate`,
  `predictionOrigin`, `scoringVersion`, `modelVersion`;
- `fitInformationCutoff`, `fitInformationCutoffBoundary`,
  `fitInformationCutoffSemantics`, `fitInformationCutoffDateOnly`,
  `fitInformationCutoffSource`, `fitInformationCutoffAuthoritative`;
- `labelAvailableAt`, `labelKnownUntil`, `labelRevisionId`,
  `labelRevisionHash`, `labelRevisionSource`;
- `labelStatus`: `authoritative` | `provisional` | `legacy_diagnostic` |
  `pending` | `excluded_nonappearance` | `unavailable`;
- `labelEligibility`: `authoritative`, `provisional_diagnostic`,
  `legacy_diagnostic`, `pending_unknown_incomplete`,
  `pending_missing_final`, `pending_final_completion`,
  `excluded_nonappearance`, `future_after_fit_cutoff`,
  `unavailable_expired_revision`, `unavailable_legacy_blank`,
  `unavailable_corrupt`, `unavailable_scoring_evidence`, etc.;
- `authoritative`, `diagnosticOnly`, `provisional`, `pending`,
  `excludedNonappearance`, `labelValue`, `authoritativeFpts`,
  `provisionalFpts`, `computedFpts`;
- classification evidence: `resultState`, `gradeAvailability`,
  `gradeStatus`, `scoringEvidenceStatus`, `scoringReason`, `reasons`,
  `evidenceFingerprint`, `evidenceKey`, `evidence` (shared
  `grading_evidence.evidence_summary` view), `boxCountEvidence` (player box
  counts kept separately for input modeling), `minutes`, `minutesEvidence`,
  `verifiedPlayed`, `verifiedDnp`, `disciplineRequired`,
  `disciplineVerified`, `requiredInputs`, `missingInputs`, `invalidInputs`,
  `postedTotalEvidence`;
- `completionCheck` (normalized C09/final-resolution result, including
  `blocksScoring`, `reason`, `legacy`, `checked`, `verifiedFinal`, `asOf`);
- `revisionResolution`: `status`, `selectedRevisionId`,
  `selectedRevisionHash`, `selectionBasis`, `labelAvailableAt`,
  `labelKnownUntil`, `labelAvailabilityQuality`,
  `labelAvailabilityAuthoritative`, `candidateCount`,
  `eligibleRevisionIds`, `excludedFutureRevisionIds`,
  `excludedSupersededRevisionIds`, `excludedLegacyBlankRevisionIds`,
  `diagnosticCandidateRevisionIds`, `laterCorrectionExcluded`,
  `preservesEarlierRevision`, `expiredRevisionUnavailable`,
  `futureBeyondFitCutoff`, `missingFinal`, `legacyBlankNotEligible`;
- `opportunitySource`, `opportunityFixedPregame`,
  `opportunityDiagnosticOnly`, `opportunityAuthoritative`,
  `opportunityApproximationLabels`, `approximationLabels`.

## Scorer evidence rules

Classification uses `grading_evidence.classify` /
`result_evidence.classify_result` with the exact supplied Sleeper weights:

- `verified_played` + `verified_complete` + `authoritative` grade + explicit
  recorded revision availability → `labelStatus="authoritative"`,
  `labelValue=authoritativeFpts` (including verified matching posted total
  evidence, or computed box-line score).
- Same verified scoring but blank/date-only availability → `legacy_diagnostic`
  (diagnostic-only, `authoritative=false`).
- Verified played with nonzero `tf`/`ff` weights and `disciplineVerified` not
  true → `provisional` diagnostic set; never enters authoritative or legacy
  CDF, thresholds, CRPS/Brier, count gates or selection. Zero `tf`/`ff`
  weights do not require discipline and remain authoritative.
- Documented DNP/nonappearance → `excluded_nonappearance`, never scored as
  zero.
- Unknown/partial/missing minutes/counts or blocked C09 final completion →
  `pending`; corrupt/contradictory → `unavailable`.
- A correction first observed after `fitInformationCutoff` is excluded while a
  retained earlier revision is selected (`laterCorrectionExcluded=true`,
  `preservesEarlierRevision=true`). If no earlier eligible revision is
  retained/available (expired/superseded gap) or the arrival is a later
  correction with no earlier record, the label is explicitly
  `future_after_fit_cutoff` or `unavailable_expired_revision`.

## Counts and report fields

`replay_cases_report` reports both label and origin evidence counts:

- `counts` / `labelCounts`: `authoritative`, `provisional`,
  `legacyDiagnostic`, `legacy_diagnostic`, `pending`,
  `excludedNonappearance`, `excluded_nonappearance`, `unavailable`,
  `futureAfterFitCutoff`, `expiredRevisionUnavailable`,
  `legacyBlankNotEligible`, `corruptUnavailable`, `missingFinal`,
  `candidateOpportunities`, `possibleDates`, `selectedCandidates`,
  `inputEligibleCandidates`, `priorInsufficient`, `profileUnavailable`,
  `authoritativeCases`, `legacyDiagnosticCases`, `provisionalCases`,
  `casesReturned`, `opportunityErrors`;
- `labelStatusCounts`, `labelEligibilityCounts`;
- `sourceCounts` / `originEvidenceCounts`: raw history rows, played/non-played,
  explicit/date-only/blank/invalid availability, rows known before/after fit
  cutoff, players, unique game/player/date keys, `priorSlices`
  (`receivedRows`, `futureKnownRowsExcluded`, `futureDatedRowsExcluded`,
  `legacyBlankRowsSelected`, `revisionRowsSelected`,
  `playedPriorRowsUsed`), `opportunitySourceCounts`,
  `opportunityFixedPregameCount`, `opportunityDiagnosticOnlyCount`,
  `opportunityAuthoritativeCount`, `opportunityApproximationLabels`,
  `labelRevisionSourceCounts`,
  `labelRevisionResolutionStatusCounts`, `scoringVersions`,
  `labelSourceKind`.

`fitMetadata` records version/contract/cutoff/scoring/model identity, label
counts, source counts, `originEvidenceCounts`,
`originEvidenceAuthoritative`, `originApproximationLabels`,
`approximationLabels`, candidate/used label counts and `diagnosticOnly` /
`authoritativeFitEligible`. `service._refresh` stores `fitAttempt` /
`fitStatus` / `refitPending` when no authoritative fit is available, and
propagates fit approximation labels/strict-prospective status into stored
calibration artifact metadata. `EvidenceIndex` prefix fallback attaches
`fitAttempt` to `calibrationSelection` and the unavailable entry.

## Downstream handoff

- **C10b:** supply fixed pregame opportunities per this contract; use
  `predictionOrigin` for input revisions and consume C10a label resolution
  separately. `fitMetadata.originEvidenceAuthoritative` becomes true when all
  used opportunities are authoritative pregame records.
- **C08:** replay origin injury evidence must remain keyed to
  `predictionOrigin`; label resolution does not consume injuries.
- **C09:** supply/verify final completion through
  `final_resolution.final_completion_at` (already wired for DB label sources)
  or the `completion_check(game, player, as_of)` hook.
- **C11:** key prefix calibration cache by full consumed history/team/role/
  opportunity/scoring/model/cutoff state, not only date/origin; this track
  includes origin + `c10a-case-label-1` in the key as an interim guard.
- **C12:** consume `replay_cases_report(...)[\"authoritativeCases\"]` (or
  filter label status) and freeze selection/release-check before opening
  final-block outcomes.
- **C13/C14:** use the same label record/`completionCheck`/cutoff fields for
  lead-fit ledger entries; lead artifacts remain inactive on missing real
  evidence.
- **C16a/b/c, C21a/b, C23a/b:** use the label adapter's verified played,
  provisional, DNP, pending, revision ID/hash and fit-cutoff fields rather
  than rescoring raw rows.
- **C25:** bind real training label snapshots to actual revision IDs/hashes/
  availability; this contract provides the shared label fields and rejects
  legacy/blank/provisional authority; fallback snapshot source binding remains
  C25's fix.
- **C07:** fixture manifest hash is in
  `manifest/c10a-case-label-contract-manifest-<UTC>.json` (synthetic only).

## Real evidence blocker (recorded separately; no fabricated labels)

The frozen main DB contains real appearance history with both recorded
`known_from` and legacy blank rows, but no verified historical revision/result
snapshots with independently verified discipline evidence for all scorable
players. The synthetic fixtures in `fixtures/c10a/` verify contract behavior
only. They must never count toward real coverage, release gates, OOF folds or
final model selection; default released model `quarter-role-closing-6`
remains unchanged and no candidate is activated.
