# Prospective H24 pre-tip grade

- protocol: `prospective-workload-2027` v2 status **frozen** frozenAtUtc `2027-01-01T16:19:58Z`
- protocol rules sha256: `e569279a0febf82582bc65cfe59958c8419d1bc565e7b098897305fbaacdfa4b`
- protocol file sha256: `5fd85b119a4096ef984f0afe238e732d67c4558029949e0caf20ae079e52bb93`
- evidence kind: `prospective_h24`; releaseEligible=False; releaseConclusion=`pending_no_verified_played_outcomes`; activationAllowed=false
- generatedAtUtc: `2027-01-01T22:28:24Z`

## Cohort

- full eligible: 45 distinct outcomes, 1 ISO weeks, outcome states {'verified_played': 0, 'verified_dnp': 0, 'pending': 45, 'missing': 0, 'unverified': 0}
- primary eligible: 45 distinct outcomes, 1 ISO weeks, outcome states {'verified_played': 0, 'verified_dnp': 0, 'pending': 45, 'missing': 0, 'unverified': 0}
- excluded from primary: 0 {}
- outside cohort: 0 {}

## Coverage (full eligible cohort)

| arm | issued | fallback | official_zero | diagnostic | abstained | error | missing | excluded | usable rate | covered rate |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| released_baseline | 0 | 44 | 0 | 0 | 1 | 0 | 0 | 0 | 97.8% | 97.8% |
| recent_workload | 45 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 100.0% | 100.0% |
- released_baseline absence reasons: `{'abstained_no_personal_history': 1}`

## Coverage accountancy — missed slots (separate from capture-conditional denominators)

- basis: `capture_conditional`; study window `2027-01-01T18:00:00Z` .. `2027-04-11`
- captured slots: 1 (45 eligible cases); missed slots in window: 0 (cases known lower bound 0); missed slots/cases never enter the coverage denominators above
- declared missed slots: 0; label-derived missed slots: 0 (lower bound 0 cases); manifest slots without universe evidence: 0
- predecessor gap (before v2 study start; not v2 denominators): 10 slots, 1 captured (v1 first pair), 9 uncaptured, 350 known uncaptured cases

## Baseline component fallbacks

- arm: `released_baseline`; fallback count: 44 (`{'DISCIPLINE_PARTIALLY_VERIFIED': 44}`); abstained: 1 (`{'abstained_no_personal_history': 1}`); component evidence records: 45/45
  - closing: applied 39, unavailable 6 (`{'applied': 39, 'unavailable': 6}`)
  - role: applied 44, unavailable 1 (`{'applied': 44, 'unavailable_no_valid_minutes': 1}`)
  - matchup: applied 45, unavailable 0 (`{'applied': 45}`)
  - injury: applied 0, unavailable 45 (`{'unknown_not_listed': 45}`)
- live v2 counts status: `pending_data_restore` (historical first-pair/scratch evidence is declared in the protocol and `scorecard.baselineComponentFallbacks`; it is not a v2 live count)

## Matched performance (common eligible pairs)

- matched pairs: 0 ({'cases': 0, 'distinctOutcomes': 0, 'isoWeeks': 0, 'weightSum': 0.0}); release-eligible pairs: 0

### all usable pairs

| arm | FPTS CRPS | FPTS medMAE | 50% cov | 80% cov | 50% w | 80% w | Brier | min medMAE | min 50% cov | min 80% cov |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| released_baseline | - | - | - | - | - | - | - | - | - | - |
| recent_workload | - | - | - | - | - | - | - | - | - | - |

## Gates

- releaseEligible=False; releaseConclusion=`pending_no_verified_played_outcomes`; activationAllowed=False (reviewer owns release decision)

| check | status | observed |
| --- | --- | --- |
| headlineSampleMinimum | pending | {"distinctVerifiedPlayedOutcomes":0,"isoWeeks":0,"matchedPairs":0} |
| fptsCrpsImprovement | pending | {"baselineCrps":null,"candidateCrps":null,"lower95":null,"pointDifference":null,"relativeImprovement":null,"upper95":null} |
| meanBrierTolerance | pending | {"baseline":null,"candidate":null,"difference":null} |
| minutesMedianMaeTolerance | pending | {"baseline":null,"candidate":null,"pointDifference":null,"relativeDeterioration":null} |
| intervalCoverageTolerance | pending | {"fptsCoverage50":{"baseline":null,"candidate":null,"nominal":0.5,"status":"pending"},"fptsCoverage80":{"baseline":null,"candidate":null,"nominal":0.8,"status":"pending"},"minutesCoverage50":{"baseline":null,"candidat... |
| usableCoverageOverall | pass | {"baselineCategories":{"abstained":1,"diagnostic":0,"error":0,"excluded":0,"fallback":44,"issued":0,"missing":0,"official_zero":0},"baselineCoveredRate":0.0,"candidateCategories":{"abstained":0,"diagnostic":0,"error":... |
| usableCoverageFocalCohorts | inconclusive | {"debut":{"baselineUsableRate":null,"candidateUsableRate":null,"observed":{"isoWeeks":0,"verifiedPlayedOutcomes":0},"reason":"below_predeclared_focal_minimum","sampleMinimumMet":false,"status":"inconclusive"},"firstAp... |
| episodeEndpoint | descriptive | {"alertCount":9,"episodeCount":32,"status":"ok"} |
| releaseProvenanceConsistent | pass | {"packageEligible":true,"packageReasons":[],"releaseEligiblePairs":0,"slots":{}} |
| leakageClean | pass | {"checked":true,"findingCount":0,"tokensChecked":2897} |
| coverageAccountancy | pass | {"basis":"capture_conditional","capturedEligibleCases":45,"capturedSlots":1,"missedCasesKnownLowerBound":0,"missedSlots":0,"missedSlotsEnterCoverageDenominators":false,"missedSlotsEnterGates":false,"predecessorGapUnca... |
| validComparatorAndProvenance | pending | {"candidateReasons":["no_candidate_usable_forecasts_on_verified_played_cases"],"comparatorValid":null,"reasons":["no_verified_played_outcomes_yet"],"verifiedPlayedCases":0} |

## Strata

| stratum | eligible | played | weeks | pairs | status | CRPS cand | CRPS base | delta | rel impr | sample min |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| debut | 0 | 0 | 0 | 0 | not_applicable | - | - | - | -% | below |
| firstAppearances | 0 | 0 | 0 | 0 | not_applicable | - | - | - | -% | below |
| injuryReturn | 4 | 0 | 0 | 0 | inconclusive | - | - | - | -% | below |
| roleExpansion | 11 | 0 | 0 | 0 | inconclusive | - | - | - | -% | below |
| roleContraction | 2 | 0 | 0 | 0 | inconclusive | - | - | - | -% | below |
| sustainedExpansion | 0 | 0 | 0 | 0 | not_applicable | - | - | - | -% | below |
| sustainedContraction | 0 | 0 | 0 | 0 | not_applicable | - | - | - | -% | below |
| stableRole | 32 | 0 | 0 | 0 | inconclusive | - | - | - | -% | below |
| debutOrNoPriorPlayed | 1 | 0 | 0 | 0 | inconclusive | - | - | - | -% | below |
| oneGameSpike | 8 | 0 | 0 | 0 | inconclusive | - | - | - | -% | below |
| overtimeTrigger | 37 | 0 | 0 | 0 | inconclusive | - | - | - | -% | below |
| hotShootingTrigger | 4 | 0 | 0 | 0 | inconclusive | - | - | - | -% | below |
| teammateAbsenceOpening | 0 | 0 | 0 | 0 | not_applicable | - | - | - | -% | below |

## Episode endpoint (secondary / descriptive)

- status: `ok`; episodes 32, targets 32, alerts 9
- hotShootingTrigger / recent_workload: alerts={'alerts': 0, 'alertsWithEvaluableFollowup': 0, 'alertsOnCensoredFollowup': 0, 'alertsOnMissingBaseline': 0, 'alertRateAmongEpisodesWithUsableForecast': 0.0, 'alertRateAmongEvaluableEpisodesWithUsableForecast': None}, falseAlertRate=-, missedRate=-
- hotShootingTrigger / released_baseline: alerts={'alerts': 1, 'alertsWithEvaluableFollowup': 0, 'alertsOnCensoredFollowup': 1, 'alertsOnMissingBaseline': 0, 'alertRateAmongEpisodesWithUsableForecast': 0.3333333333333333, 'alertRateAmongEvaluableEpisodesWithUsableForecast': None}, falseAlertRate=-, missedRate=-
- oneGameSpike / recent_workload: alerts={'alerts': 0, 'alertsWithEvaluableFollowup': 0, 'alertsOnCensoredFollowup': 0, 'alertsOnMissingBaseline': 0, 'alertRateAmongEpisodesWithUsableForecast': 0.0, 'alertRateAmongEvaluableEpisodesWithUsableForecast': None}, falseAlertRate=-, missedRate=-
- oneGameSpike / released_baseline: alerts={'alerts': 1, 'alertsWithEvaluableFollowup': 0, 'alertsOnCensoredFollowup': 1, 'alertsOnMissingBaseline': 0, 'alertRateAmongEpisodesWithUsableForecast': 0.2, 'alertRateAmongEvaluableEpisodesWithUsableForecast': None}, falseAlertRate=-, missedRate=-
- overtimeTrigger / recent_workload: alerts={'alerts': 1, 'alertsWithEvaluableFollowup': 0, 'alertsOnCensoredFollowup': 1, 'alertsOnMissingBaseline': 0, 'alertRateAmongEpisodesWithUsableForecast': 0.05, 'alertRateAmongEvaluableEpisodesWithUsableForecast': None}, falseAlertRate=-, missedRate=-
- overtimeTrigger / released_baseline: alerts={'alerts': 4, 'alertsWithEvaluableFollowup': 0, 'alertsOnCensoredFollowup': 4, 'alertsOnMissingBaseline': 0, 'alertRateAmongEpisodesWithUsableForecast': 0.2, 'alertRateAmongEvaluableEpisodesWithUsableForecast': None}, falseAlertRate=-, missedRate=-
- roleExpansion / recent_workload: alerts={'alerts': 1, 'alertsWithEvaluableFollowup': 0, 'alertsOnCensoredFollowup': 1, 'alertsOnMissingBaseline': 0, 'alertRateAmongEpisodesWithUsableForecast': 0.25, 'alertRateAmongEvaluableEpisodesWithUsableForecast': None}, falseAlertRate=-, missedRate=-
- roleExpansion / released_baseline: alerts={'alerts': 1, 'alertsWithEvaluableFollowup': 0, 'alertsOnCensoredFollowup': 1, 'alertsOnMissingBaseline': 0, 'alertRateAmongEpisodesWithUsableForecast': 0.25, 'alertRateAmongEvaluableEpisodesWithUsableForecast': None}, falseAlertRate=-, missedRate=-

