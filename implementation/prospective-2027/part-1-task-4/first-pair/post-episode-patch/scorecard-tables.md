# Prospective H24 pre-tip grade

- protocol: `prospective-workload-2027` v1 status **frozen** frozenAtUtc `2026-12-30T22:06:57Z`
- protocol rules sha256: `11f4fd7f5f4f8c8374b45d609a762bd4bec89c078add5da8a4db2ad7772265c5`
- protocol file sha256: `41e92e5db1c17bbb05c3927880f9fcfb03ddf5005304593e969b6802645110cf`
- evidence kind: `prospective_h24`; releaseEligible=False; releaseConclusion=`pending_no_verified_played_outcomes`; activationAllowed=false
- generatedAtUtc: `2026-12-30T23:16:35Z`

## Cohort

- full eligible: 48 distinct outcomes, 1 ISO weeks, outcome states {'verified_played': 0, 'verified_dnp': 0, 'pending': 48, 'missing': 0, 'unverified': 0}
- primary eligible: 48 distinct outcomes, 1 ISO weeks, outcome states {'verified_played': 0, 'verified_dnp': 0, 'pending': 48, 'missing': 0, 'unverified': 0}
- excluded from primary: 0 {}
- outside cohort: 0 {}

## Coverage (full eligible cohort)

| arm | issued | fallback | official_zero | diagnostic | abstained | error | missing | excluded | usable rate | covered rate |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| released_baseline | 0 | 47 | 0 | 0 | 1 | 0 | 0 | 0 | 97.9% | 97.9% |
| recent_workload | 48 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 100.0% | 100.0% |
- released_baseline absence reasons: `{'abstained_no_personal_history': 1}`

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
| usableCoverageOverall | pass | {"baselineCategories":{"abstained":1,"diagnostic":0,"error":0,"excluded":0,"fallback":47,"issued":0,"missing":0,"official_zero":0},"baselineCoveredRate":0.9791666666666666,"candidateCategories":{"abstained":0,"diagnos... |
| usableCoverageFocalCohorts | inconclusive | {"debut":{"baselineUsableRate":null,"candidateUsableRate":null,"observed":{"isoWeeks":0,"verifiedPlayedOutcomes":0},"reason":"below_predeclared_focal_minimum","sampleMinimumMet":false,"status":"inconclusive"},"firstAp... |
| episodeEndpoint | descriptive | {"alertCount":13,"episodeCount":31,"status":"ok"} |
| validComparatorAndProvenance | pending | {"candidateReasons":["no_candidate_usable_forecasts_on_verified_played_cases"],"comparatorValid":null,"reasons":["no_verified_played_outcomes_yet"],"verifiedPlayedCases":0} |

## Strata

| stratum | eligible | played | weeks | pairs | status | CRPS cand | CRPS base | delta | rel impr | sample min |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| debut | 0 | 0 | 0 | 0 | not_applicable | - | - | - | -% | below |
| firstAppearances | 0 | 0 | 0 | 0 | not_applicable | - | - | - | -% | below |
| injuryReturn | 0 | 0 | 0 | 0 | not_applicable | - | - | - | -% | below |
| roleExpansion | 19 | 0 | 0 | 0 | inconclusive | - | - | - | -% | below |
| roleContraction | 5 | 0 | 0 | 0 | inconclusive | - | - | - | -% | below |
| sustainedExpansion | 0 | 0 | 0 | 0 | not_applicable | - | - | - | -% | below |
| sustainedContraction | 0 | 0 | 0 | 0 | not_applicable | - | - | - | -% | below |
| stableRole | 24 | 0 | 0 | 0 | inconclusive | - | - | - | -% | below |
| debutOrNoPriorPlayed | 1 | 0 | 0 | 0 | inconclusive | - | - | - | -% | below |
| oneGameSpike | 4 | 0 | 0 | 0 | inconclusive | - | - | - | -% | below |
| overtimeTrigger | 38 | 0 | 0 | 0 | inconclusive | - | - | - | -% | below |
| hotShootingTrigger | 0 | 0 | 0 | 0 | not_applicable | - | - | - | -% | below |
| teammateAbsenceOpening | 0 | 0 | 0 | 0 | not_applicable | - | - | - | -% | below |

## Episode endpoint (secondary / descriptive)

- status: `ok`; episodes 31, targets 31, alerts 13
- oneGameSpike / recent_workload: alerts={'alerts': 0, 'alertsWithEvaluableFollowup': 0, 'alertsOnCensoredFollowup': 0, 'alertsOnMissingBaseline': 0, 'alertRateAmongEpisodesWithUsableForecast': 0.0, 'alertRateAmongEvaluableEpisodesWithUsableForecast': None}, falseAlertRate=-, missedRate=-
- oneGameSpike / released_baseline: alerts={'alerts': 0, 'alertsWithEvaluableFollowup': 0, 'alertsOnCensoredFollowup': 0, 'alertsOnMissingBaseline': 0, 'alertRateAmongEpisodesWithUsableForecast': 0.0, 'alertRateAmongEvaluableEpisodesWithUsableForecast': None}, falseAlertRate=-, missedRate=-
- overtimeTrigger / recent_workload: alerts={'alerts': 5, 'alertsWithEvaluableFollowup': 0, 'alertsOnCensoredFollowup': 5, 'alertsOnMissingBaseline': 0, 'alertRateAmongEpisodesWithUsableForecast': 0.19230769230769232, 'alertRateAmongEvaluableEpisodesWithUsableForecast': None}, falseAlertRate=-, missedRate=-
- overtimeTrigger / released_baseline: alerts={'alerts': 7, 'alertsWithEvaluableFollowup': 0, 'alertsOnCensoredFollowup': 7, 'alertsOnMissingBaseline': 0, 'alertRateAmongEpisodesWithUsableForecast': 0.2692307692307692, 'alertRateAmongEvaluableEpisodesWithUsableForecast': None}, falseAlertRate=-, missedRate=-
- roleContraction / recent_workload: alerts={'alerts': 0, 'alertsWithEvaluableFollowup': 0, 'alertsOnCensoredFollowup': 0, 'alertsOnMissingBaseline': 0, 'alertRateAmongEpisodesWithUsableForecast': 0.0, 'alertRateAmongEvaluableEpisodesWithUsableForecast': None}, falseAlertRate=-, missedRate=-
- roleContraction / released_baseline: alerts={'alerts': 0, 'alertsWithEvaluableFollowup': 0, 'alertsOnCensoredFollowup': 0, 'alertsOnMissingBaseline': 0, 'alertRateAmongEpisodesWithUsableForecast': 0.0, 'alertRateAmongEvaluableEpisodesWithUsableForecast': None}, falseAlertRate=-, missedRate=-
- roleExpansion / recent_workload: alerts={'alerts': 0, 'alertsWithEvaluableFollowup': 0, 'alertsOnCensoredFollowup': 0, 'alertsOnMissingBaseline': 0, 'alertRateAmongEpisodesWithUsableForecast': 0.0, 'alertRateAmongEvaluableEpisodesWithUsableForecast': None}, falseAlertRate=-, missedRate=-
- roleExpansion / released_baseline: alerts={'alerts': 1, 'alertsWithEvaluableFollowup': 0, 'alertsOnCensoredFollowup': 1, 'alertsOnMissingBaseline': 0, 'alertRateAmongEpisodesWithUsableForecast': 0.3333333333333333, 'alertRateAmongEvaluableEpisodesWithUsableForecast': None}, falseAlertRate=-, missedRate=-

