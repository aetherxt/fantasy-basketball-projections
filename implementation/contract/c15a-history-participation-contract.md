# C15a — Shared history participation, score-evidence and metric-denominator contract

Assignment: **C15a** (second post-merge corrective goal), run stamp
`20261223-180348`. Contract version: `c15a-history-participation-1`.
Machine-readable companion:
`contract/c15a-history-participation-contract.json`.
Brief: `plan/corrective-second-followup/c15a-appearance-membership.md`.

## Scope and baseline

- Baseline DB SHA-256:
  `0b3f8b7a8205bc03312904da81fcfafc675606450a8d447ca5ff39330f621987`;
  main raw DB SHA-256:
  `a5f342656247c9b13bef61624edf07a6d06453a551af69b5c4ab7b5f8128418e`;
  plan SHA-256:
  `4be4d68565b7d3b95990f45347c1b4dd916f9d2cb600454d2fe325997d0c9ac8`.
- All C15a fixtures are **synthetic temp-SQLite contract checks only** and
  never count as real evidence. No schema migration, scoring/default change,
  data refresh, model activation or main/baseline/plan edit.
- Strict Lock-In `FPTS > scoreToBeat`, Sleeper bonuses, official Doubtful/Out
  zero, refresh-on-request, pruning off by default and raw PBP temp-only remain
  unchanged.
- New schema: **none** (additive JSON response/entry fields only).

## Core distinction

Verified actual participation, minutes/box observations and fantasy-score
evidence are separate observations:

1. **Participation** (`participationStatus`):
   - `verified_played`: documented played status + valid positive finite
     minutes + noncontradictory status/provenance + applicable C09 final
     completion eligibility. A missing/invalid required score input does not
     make a verified played row absent.
   - `verified_dnp`: documented nonappearance with no positive minutes and
     applicable C09 final coverage.
   - `pending_missing_unknown`: missing/blank/unrecognized status, missing/
     invalid/zero minutes with played status, contradictory status/minutes/
     provenance, missing final row (no stored appearance), or blocked/pending/
     mismatched C09 final completion. Never certified as present or DNP.
2. **Score evidence** (`scoreStatus`, independent of participation):
   - `authoritative`: verified played complete required scoring inputs and
     verified required discipline (or zero discipline weights); finite
     `authoritativeFpts`/`fpts`.
   - `provisional`: verified played complete box line but unverified required
     discipline under exact league weights; finite `provisionalFpts`/`fpts`
     labelled `provisionalScore=true`, `gradeAvailability=provisional_summary_only`.
   - `unavailable`: verified played but required scoring fields missing/
     invalid, canonical scoring line invalid, unsupported/invalid config or
     scorer failure; `fpts=null`, `fptsSource=null`, no zero fill; usable
     verified box fields and known minutes/starter retained.
   - `not_applicable`: verified DNP; `fpts=null`.
   - `pending_missing_unknown`: participation/final itself unknown; nulls.
3. **Box fields**: `boxScore` retains only individually valid normalized
   counting fields (all COUNTING_FIELDS keys present, unavailable fields
   `null`); `boxScoreStatus` is `complete`, `partial`, `invalid`, `unavailable`,
   `not_applicable` or `pending_unknown`; `verifiedBoxFields`,
   `boxMissingFields`, `boxInvalidFields`, `missingScoringInputs`,
   `invalidScoringInputs`, `requiredScoringInputs` are explicit.

## Entry schema

`history_window.classify_history_row(row, weights)` returns JSON-compatible
entries. Existing fields retained for compatibility (`outcome`, `status`,
`resultState`, `scoringStatus`, `gradeAvailability`, `hasPlayerRow`, `played`,
`minutes`, `fpts`, `fptsSource`, `provisionalScore`, `boxScore`, `starter`,
`reason`, `reasons`, `observationRevision`, `knownFrom`,
`legacyStatusInferred`, `canonicalLineError`). Additive fields:

- `participationStatus`, `scoreStatus`, `scoreAvailable`,
  `authoritativeFpts`, `provisionalFpts`, `scoringEvidenceStatus`,
  `scoringEvidenceReason`, `scoringVersion`, `boxScoreStatus`,
  `verifiedBoxFields`, `boxMissingFields`, `boxInvalidFields`,
  `missingScoringInputs`, `missingScoringInputsRequired`,
  `invalidScoringInputs`, `requiredScoringInputs`, `statusSourceCanonical`,
  `teamMembershipStatus`, `participationEvidence`, `scoreEvidence`.
- Completion fields when final coverage/C09 evidence applies:
  `completionState`, `completionBlockKind`, `completionEligible`,
  `completionReason`, `completionMismatch`, `finalCoverage`,
  `playerFinalCoverage`, `coverageGaps`.
- Public entries add `appearanceSource` (`as_of_player_appearances`) and the
  resolution/threshold summaries add `sampleCounts`/`evidenceCounts`.

### Compatibility outcome mapping

| Evidence | `outcome` | `participationStatus` | `scoreStatus` | minutes/fpts |
| --- | --- | --- | --- | --- |
| verified played + authoritative score | `played` | `verified_played` | `authoritative` | verified minutes / finite authoritative FPTS |
| verified played + provisional discipline | `played` | `verified_played` | `provisional` | verified minutes / finite provisional FPTS |
| verified played + missing/invalid required score (e.g. missing `tf`/`fgm`) | `played` | `verified_played` | `unavailable` | verified minutes / null FPTS; usable box retained |
| documented nonappearance | `verified_dnp` | `verified_dnp` | `not_applicable` | null / null |
| unknown status, missing/invalid minutes, contradictions, blocked/mismatched final completion | `missing_outcome` | `pending_missing_unknown` | `pending_missing_unknown` | null / null (never DNP/zero) |
| no stored player row | `missing_final` | `pending_missing_unknown` | `pending_missing_unknown` | null / null |
| team game membership unknown/disputed | `unknown_team_membership` | `pending_missing_unknown` | `pending_missing_unknown` | null / null |

A valid played zero score (positive minutes, all applicable stats zero,
authoritative scoring inputs valid) stays `scoreStatus=authoritative`,
`fpts=0.0` and counts in score/minute samples and threshold hits (for
thresholds `<= 0`). DNP and missing/unavailable FPTS are never `0.0`.

## Selection and chronology

- `window=appearances`: last `N` rows selected by
  `participationStatus == verified_played` and chronological `(date, gameId)`
  order. Authoritative score evidence is not a membership filter: an
  unscoreable latest appearance occupies its slot and is never replaced by an
  older scorable game.
- `window=teamGames`: exact last `N` verified team-game set; DNP, missing
  final/outcome and unknown membership rows stay in the set and are never
  replaced by older played games.
- `history_window.resolve_history_window` emits the same
  `selectedGameIds`, `selectedGameIdsChronological`, `selectedOutcomes`,
  `appearanceWindow._entries`, `teamGameWindow._entries`, and root
  `sampleCounts` consumed by `model.history` and `thresholds.history_statistics`
  and all normal service/HTTP/CLI callers.
- Historical cutoff (`asOf` / snapshot `issuedAt`) binds appearance revisions
  (service annotates selected rows with their revision `knownFrom`), team-game
  rows, schedule context and final completion. A coverage state whose first
  availability is after the requested cutoff is not observable at that cutoff
  and is treated as explicit legacy absence so later rows/corrections never
  leak into earlier snapshots.

## Final completion (C09 handshake)

`history_window._completion_state_for_history` prefers
`final_resolution.completion_check_at(db, game, player, asOf)` when the C09
contract is merged; otherwise it normalizes the baseline B02
`final_coverage.FinalCoverageResolver.resolve` result using the same C09
taxonomy (`absent_legacy`, `complete`, `complete_legacy`,
`pending_completion`, `pending_player_coverage`, `pending_other`, `stale`,
`incomplete`, `failed`, `not_final`, `unverified`, `legacy_unverified`,
`complete_failed_refetch_fallback`). Consumers gate on
`completionEligible`/`completionBlockKind`; blocked/pending/unavailable finals
and coverage/appearance mismatches (`coverage_appearance_revision_mismatch`,
`coverage_appearance_status_mismatch`, `coverage_appearance_missing`) downgrade
to `missing_outcome`/`pending_missing_unknown` with null minutes/FPTS and
exact `completionState`/`completionReason`/`completionMismatch`/`finalCoverage`
provenance. The exact future-only-coverage rule above preserves snapshot
immutability for legacy current rows inserted after an older snapshot.

## Sample counts and metric denominators

Public helpers in `history_window`:
`entry_participation_status(entry)`, `entry_score_status(entry)`,
`entry_sample_counts(entries)` and `fpts_per36(fpts_total, minutes_total)`.
`entry_sample_counts` returns counts for a selected entry set:
`selectedGames`, `playedAppearances`/`attendanceAppearances`,
`minutesSampleSize`, `totalMinutes`, `authoritativeSampleSize`/
`authoritativeScoredAppearances`, `provisionalSampleSize`/
`provisionalScoredAppearances`, `scoredAppearances`/`scoredSampleSize`,
`unscorablePlayedAppearances`/`unscorableSampleSize`,
`authoritativeMinutes`, `provisionalMinutes`, `scoredMinutes`,
`unscorableMinutes`, matching `*MinutesSampleSize`, played-zero counts by
cohort, `verifiedDnp`, `missingFinal`, `missingOutcome`,
`unknownTeamMembership`.

Explicit denominators:

| Metric | Denominator | Sample rows |
| --- | --- | --- |
| Attendance / played appearances | `played_appearances` | verified played appearances |
| Team-game outcomes | `verified_team_games_with_known_outcome` | verified played + verified DNP in exact team window |
| Authoritative FPTS (primary `fpts`) | `authoritative_scored_appearances` | verified played with authoritative score only |
| Provisional FPTS (`provisionalFpts`, diagnostic) | `provisional_scored_appearances` | verified played with provisional score only |
| Combined FPTS (`combinedFpts`, non-authoritative) | `scored_appearances_combined` | authoritative + provisional scored rows |
| Verified minutes (`minutes`) | `verified_minutes_appearances` | all verified played with known minutes, including score-unavailable/provisional |

Rules:

- Inclusive FPTS threshold hit rates use only valid scored rows of that cohort;
  excluded raw unscorable, provisional (from authoritative rates) and DNP
  counts are reported per threshold entry.
- Verified DNPs and missing scores are excluded from FPTS and minutes metric
  denominators (never zero misses); DNP/missing outcome counts remain in
  `outcomes`, `sampleCounts`, `evidenceCounts` and per-entry counts
  (`verifiedDnpSampleSize`, `excludedVerifiedDnp`, `excludedUnscorable`,
  `excludedProvisional`, `attendanceSampleSize`, `teamGameSampleSize`).
- Minutes thresholds use all verified played minutes even where score is
  unavailable; `minutesByScoreCohort` and `scoreCohorts` expose matching
  authoritative/provisional/unscorable exposure.
- FPTS per 36 uses only that score cohort's minutes: primary
  `fpts`/`fptsPer36` = authoritative FPTS / authoritative scored minutes * 36;
  `provisionalFptsPer36` = provisional FPTS / provisional scored minutes * 36;
  `combinedFptsPer36` = combined scored FPTS / combined scored minutes * 36.
  Attendance `totalMinutes` includes unscorable minutes and is never used as
  the score denominator.
- No observations -> explicit `null` quantiles/`fptsPer36`/`rate`,
  `sampleSize=0`, `available=false` and explicit coverage reason. Valid
  zero-score played rows remain `0.0` observations.

## `thresholdStats` shape (additive)

Each window (`appearanceWindow`, `teamGameWindow`) keeps existing keys
(`sampleSize`, `played`, `coverage`, `outcomes`, `restrictions`, `games`,
`selectedGameIds`, `p10/p50/p90`, `quantiles`, `thresholds`, etc.) and adds:

- `authoritativeSampleSize`, `provisionalSampleSize`,
  `unscorablePlayedAppearances`, `scoredAppearances`, `minutesSampleSize`,
  `totalMinutes`, `authoritativeMinutes`, `provisionalMinutes`,
  `unscorableMinutes`, `scoredMinutes`, `sampleCounts`,
  `scoreCoverage`/`scoreCoverageReason` (authoritative completeness) and
  `scoreEvidenceCoverage`/`scoreEvidenceCoverageReason` (any valid score),
  `scoringVersion`, and cohort summaries:
  - `fpts` = authoritative cohort (`authoritative: true`,
    `denominator: authoritative_scored_appearances`, thresholds/quantiles;
    includes `attendanceSampleSize`, `provisionalSampleSize`,
    `unscorableSampleSize`, `excludedProvisional`, `excludedUnscorable`);
  - `provisionalFpts` = diagnostic provisional cohort
    (`authoritative: false`, `diagnosticOnly: true`,
    `denominator: provisional_scored_appearances`);
  - `combinedFpts` = explicitly non-authoritative combined scored cohort
    (`denominator: scored_appearances_combined`);
  - `minutes` = all verified played minutes
    (`denominator: verified_minutes_appearances`, matching cohort minutes);
  - `minutesByScoreCohort` = authoritative/provisional/unscorable minutes.
- Top-level `scoreCohorts` (attendance/authoritative/provisional/unscorable
  with `sampleSize`, `minutesSampleSize`, `minutes`, `fptsTotal`,
  `fptsPer36`, `quantiles` for both windows), `sampleCounts`,
  `evidenceCounts` (existing counters plus `unscorablePlayedAppearances`,
  `scoredAppearances`, `minutesSampleSize`,
  `verifiedDnpExcludedFromScoreRates`,
  `provisionalExcludedFromAuthoritativeRates`,
  `unscorableExcludedFromScoreRates`), `authoritativeWindow` (cohort games)
  and the existing `provisionalWindow` (diagnostic provisional games only).
- Existing `outcomes` keys and team-game count semantics are preserved;
  scored metric rates use the metric denominators above. Team threshold
  entries retain `teamGameRate`/`rate`/`appearanceRate` as scored-cohort rates
  plus `attendanceSampleSize`/`teamGameSampleSize` and excluded counts.

## `model.history` output (C15a scope)

- `games`: each row adds participation/score/box/completion fields while
  keeping existing keys; an unscoreable verified played row has `played=true`,
  `outcome=played`, `minutes` retained, `starter` retained, usable `boxScore`,
  `fpts=null`, `scoreStatus=unavailable`.
- `summary`: `appearances`/`totalMinutes` are verified attendance;
  `fpts`/`fptsPer36`/`authoritativeFptsPer36` use the authoritative scored
  cohort and matching minutes; `provisionalFpts`/`provisionalFptsPer36` and
  `combinedFpts`/`combinedFptsPer36` are separate cohorts; `sampleCounts`,
  `scoreDenominators`, `scoreCohorts`, `scoreCoverage`/`scoreEvidenceCoverage`
  and flat `authoritativeScoreSampleSize`/`provisionalScoreSampleSize`/
  `unscorableAppearanceCount`/`minutesSampleSize`/matching minutes are
  additive. Existing `denominators` keys remain unchanged.
- Wider weekly/role raw scoring is owned by C15b. As a C15a safety guard,
  `model.history` classifies rows before raw wider scoring and excludes
  unscoreable/non-participation rows with explicit
  `weeklyHighs.scoreEvidenceGaps` / `roleComparison.scoreEvidenceGaps` and
  `widerHistoryFeatures.scoreEvidenceGaps` annotations, so a partial box (for
  example missing `fgm`) never raises `KeyError` and is never zero-filled.
- `scoringVersion`, `appearanceSource` and `provisionalSummary` (provisional
  played games only) are explicit.

## Consumer handoff

- **C15b (wider weekly/role summaries):**
  - Use `history_window.classify_history_row` on all eligible cutoff rows
    (wider pool, not just last N) and
    `entry_participation_status`/`entry_score_status`/`entry_sample_counts`
    for attendance, minutes, per-stat samples and separate authoritative/
    provisional/combined score cohorts.
  - Use `_entries` from `resolve_history_window` for last-N/shared selected
    IDs; keep `teams`/schedule coverage semantics and verified schedule counts
    from the resolved team window. Do not use raw `fpts` without checking
    `scoreStatus`; an unscoreable played row retains verified minutes, starter
    and individually usable verified box fields for wider role/opportunity
    analysis, and must not crash or become zero.
  - Replace the temporary C15a `scoreEvidenceGaps` raw-path guard with
    evidence-aware wider aggregation; preserve C15a's fields and
    `weeklyHighs`/`roleComparison` compatibility keys and add
    `weeklyHighComplete`/reason, provisional high diagnostics, restriction
    handling (C17) and true rate denominators. A missing required FGM must
    not raise. Preserve authoritative median null when no complete week and
    keep single-game tentative separate.
- **C09:** `history_window._completion_state_for_history` consumes
  `final_resolution.completion_check_at` when present and falls back to B02
  `final_coverage.FinalCoverageResolver.resolve` with the same state taxonomy.
  Blocked/pending/unavailable/mismatched rows stay `missing_outcome`/
  `pending_missing_unknown` with null minutes/FPTS and exact completion
  provenance; never DNP or zero. The future-only-coverage rule preserves
  historical snapshot immutability.
- **C17 (role/event revisions):** supply as-of verified role/restriction
  revisions to `service.player_history`/`history_window` (restrictions and
  role events remain timestamp-bounded); a later role/restriction correction
  must not alter earlier historical participation/minutes/stat samples.
  C15b consumes the same C17 as-of events for weekly/role restrictions.
- **C18 (forecast input validation):** history partial/scorable cohorts are
  evidence-classified via C15a fields; do not treat unscoreable, provisional,
  DNP, pending or missing history rows as complete forecast donor inputs or
  fill missing fields with zero. Validate reconciled donors/quarters/period
  counts separately; C18's forecast input validation does not need C15a
  history fixtures as real evidence.

## Real evidence / limitations

- Main DB has no genuine final-coverage evidence for this fix; all C15a tests
  and shared fixtures are synthetic temp-SQLite contract checks and never
  count as real evidence or release-gate observations.
- Existing main data has legacy unverified discipline/partial box coverage;
  C15a preserves provisional/unavailable labels rather than silently
  substituting zero-discipline or fabricated scores.
- C15b wider weekly/role semantics and C18 forecast donor validation remain
  their own assignments; C15a intentionally only guards raw path crashes and
  publishes the shared participation/score/sample contract.
