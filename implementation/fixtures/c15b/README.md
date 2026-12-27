# C15b shared history-aggregate fixtures

Synthetic contract-only fixtures for assignment C15b
(`c15b-history-aggregates-1`). No real evidence, no raw play-by-play and no
baseline/main database write is performed; the baseline database remains
unchanged. These fixtures never count toward real coverage, gates or
activation.

## Files

- `history_aggregates_fixture.json` — reproducible expected outputs generated
  by the C15b track implementation on the frozen baseline
  (`20261223-180348`) using synthetic rows only:
  - `auditProvisionalWeek` — Nov 30 / Dec 2 / Dec 4: 24 authoritative, 40
    provisional (required discipline unverified), 24 authoritative under
    `{"pts": 1, "tf": -0.5, "ff": -1}`. Prior raw weekly median was 40 with no
    label; after C15b `weeklyHighs.median` is null,
    `authoritativeAvailable=false`, `authoritativeUnavailableReason=
    NO_VERIFIED_COMPLETE_WEEK`, the week record has `weeklyHighComplete=false`,
    `high=null`, `weeklyHighReason=PROVISIONAL_SCORE_EVIDENCE`,
    `diagnosticHigh=40.0`, `provisionalHigh=40.0`,
    `authoritativeObservedLowerBound=24.0`, `missingOrProvisionalCount=1`
    (`g2`), and top-level `diagnosticMedian=40.0` is separately labelled.
    Role recent uses matched cohort minutes: authoritative 2 games/65 minutes/
    48 FPTS/26.58 per 36, provisional 1 game/32.5 minutes/40 FPTS/44.31 per 36.
  - `allVerifiedAndRequestedLastN` — all-authoritative median/buckets plus
    proof that requested `lastN=2` does not narrow the wider weekly/role scope.
  - `trueOneGameVsInjuryShortWeek` — `scheduledGames=1`/`teamScheduledOneGame=
    true` versus an injury-short week with `scheduledGames=2`,
    `verifiedDnpGames=1`, `verifiedDnpGameIds=["w92"]`, one qualifying
    appearance and `tentative=true`; both `weeklyHighComplete=true`.
  - `missingFinalAndIncompleteWeek` — `finalHighMayChange` excluded week,
    non-current incomplete week with `high=null` and reasons, and C09
    `completionPending` final evidence blocking a potentially qualifying game
    (`pendingScoreGames=1`, `pendingScoreGameIds=["g2"]`, median null).
  - `missingFgmNegativeStatAndZeroFpts` — missing required `fgm` and negative
    stat field never crash; verified participation/known minutes remain,
    score is unavailable, per-stat/conversion samples omit invalid fields;
    verified played zero FPTS remains `0.0` (not missing/zero-filled).
  - `minutesRestrictionAsOfRevision` — C17-style additive availability
    metadata (`availableFrom`/`availableUntil`/`provenanceStatus`) for an
    earlier restriction and later end-date correction: earlier as-of selects
    the earlier version (`median=30`, one excluded game), later as-of selects
    the correction (`median=20`, two excluded games), and a legacy
    `legacy_unknown_time` restriction is not authoritative.
  - `roleMixedRecentPrior` — 35 verified appearances with recent 8 mixed
    authoritative/provisional/unavailable score evidence and prior 20
    authoritative; `scoreCohorts`/`authoritative*`/`provisional*`/
    `unavailableScore*` have matched minutes denominators and `perStat`/
    `conversion` report valid observed sample sizes and missing counts; pooled
    prior mechanics remain available.
  - `formLatestGameScoringEvidence` — current snapshot-generated
    `latestGame.fpts` uses shared result evidence: authoritative `actual`
    numeric; provisional `actual=null`, `provisionalActual`, `diagnosticOnly=
    true`, diagnostic tails; missing `fgm` returns null FPTS with
    `missingInputs=["fgm"]` and no crash; legacy saved form payload lacks
    scoring metadata and is annotated `scoringEvidenceStatus=
    unavailable_legacy_saved_summary`, `legacySavedSummary=true`,
    `evidenceUnavailable=true`, `authoritativeAvailable=false`,
    `provisionalAvailable=false` without mutating the saved snapshot.
- `c15b_fixture_probe.py` — regeneration/verification script; run with the
  pinned venv and the C15b track root on `PYTHONPATH`.

## Public contract additions (compatible keys preserved)

- `weeklyHighs`:
  - authoritative distribution fields `median`, `medianTwoPlus`, `weeks`,
    `tentativeWeeks`, `twoPlusWeeks`, `byQualifyingGames` and each
    `floorSensitivity` variant `median`/`medianTwoPlus`/`byQualifyingGames`
    include only completed weeks with `weeklyHighComplete=true` and no
    potentially qualifying provisional/pending/unavailable score evidence;
  - additive `authoritativeAvailable`, `authoritativeUnavailableReason`,
    `diagnosticMedian`, `diagnosticMedianTwoPlus`, `diagnosticWeeks`,
    `diagnosticTentativeWeeks`, `diagnosticTwoPlusWeeks`,
    `diagnosticByQualifyingGames`, `provisionalOrIncompleteWeeks`,
    `incompleteEvidenceWeeks`, `scoreEvidence`, `version="weekly-highs-3"`,
    `evidenceContractVersion="c15b-history-aggregates-1"`;
  - per-week `high` is null unless authoritative complete; additive
    `weeklyHighComplete`, `weeklyHighReason`, `weeklyHighReasons`,
    `diagnosticHigh`, `provisionalHigh`, `authoritativeObservedLowerBound`,
    `authoritativeQualifyingGames`, `provisionalQualifyingGames`,
    `unavailableScoreQualifyingGames`, `provisionalGames`,
    `provisionalGameIds`, `unavailableScoreGames`, `unavailableScoreGameIds`,
    `pendingScoreGames`, `pendingScoreGameIds`, `missingOrProvisionalCount`,
    `missingOrProvisionalGameIds`, `scoreCohorts`, `scoreEvidenceStatus`,
    `authoritativeScoreSources`, `verifiedPlayedGames`, `verifiedDnpGames`/
    `verifiedDnpGameIds`, `playedGameIds`, `qualifyingGameIds`,
    `restrictedGameIds`. Single-game `tentative` remains independent of score
    provisionality and missing schedule counts.
- `roleComparison` (`version="role-comparison-2"`):
  - verified played attendance/known minutes select recent 8 and preceding
    20; `fptsTotal`/`fptsPerGame`/`fptsPer36`/`minutesWeightedFptsPer36` are
    authoritative-cohort values with `authoritativeMinutes` denominators;
    additive `authoritative*`, `provisional*`, `unavailableScore*`,
    `scoreCohorts` report separate provisional/unavailable cohorts with
    matched minutes and game IDs; `perStat`, `conversion`, `attemptSampleSize`
    use valid per-stat samples; `scoreEvidence` and `evidenceContractVersion`
    summarize attendance/evidence counts. Missing/unavailable score never
    crashes, becomes zero, or distorts per36; pooled exposure/attempt weighting
    still reflects real usage changes.
- `form.latestGame.fpts`: explicit `scoringEvidenceStatus`, `fptsSource`,
  `authoritativeAvailable`, `provisionalAvailable`, `diagnosticOnly`,
  `provisionalActual`, diagnostic provisional tails, `missingInputs`/
  `invalidInputs`, `scoreEvidence`; legacy saved summaries annotated on read
  as `unavailable_legacy_saved_summary`/`legacySavedSummary=true`.

## Coordination handoff

- **C15a**: consumes/shared `history_window.classify_history_row` and
  `result_evidence.classify_result`; C15b's wider classifier additionally
  preserves verified participation/known minutes when score fields are
  missing/invalid, and selects recent/prior/wider windows by verified played
  chronology. Keep C15a's last-N appearance selection and `history_window`
  public output aligned with `participation`/`scoreStatus`/`minutes`; C15b
  owns wider weekly/role aggregates and will consume the shared C15a selected
  identities without narrowing to last N.
- **C09**: `history_aggregates.lookup_final_coverage` consumes the existing
  as-of final-coverage resolver seam (`history_window._final_coverage_lookup`/
  B02/C09 evidence); blocked/pending/mismatched rows stay pending with null
  minutes/FPTS and cannot establish a verified full-week maximum. C09's
  shared completion checks remain authoritative; no second completion
  classifier was added.
- **C17**: `history_aggregates.select_restrictions_at` honours selected
  version availability (`availableFrom`/`availableUntil`/`provenanceStatus`/
  `revisionId`), excludes `legacy_unknown_time`, and supersedes earlier
  versions of the same documented key at a later cutoff. It composes with
  C17's `normalize_restrictions` additive metadata; C17 retains ownership of
  role-event storage/revisions and `service.player_history` event loading.
- **C18**: forecast donor rejection is not history absence. A valid played
  row with unreconciled/missing quarter features remains verified attendance
  and a valid empirical donor; C18 owns profile donor validation, C15b does
  not validate or exclude history rows by quarter features. Contradictory
  positive-minute DNP/unknown status is treated as unknown participation by
  history.
- **C22**: no retention/schema change here; wider reads sort/compare only
  selected cutoff rows by date/game and as-of timestamps, preserve raw
  historical evidence, and keep pruning off by default. C22 owns retention
  UTC ordering and expiry.

## Limitations

All cases are synthetic contract fixtures; baseline/main has no real
documented restriction history (`role_events=0`) and zero final-coverage rows,
so real-data effect and predictive validation remain reviewer-owned and
blocked. No activation, model/default/scoring change, refresh behavior change,
pruning enablement or raw-PBP persistence was performed.
