# Prospective H24 pre-tip grade

- protocol: `prospective-workload-2027` v1 status **draft**
- protocol rules sha256: `11f4fd7f5f4f8c8374b45d609a762bd4bec89c078add5da8a4db2ad7772265c5`
- protocol file sha256: `4628d7ef777138d37c25a19b66c35453f9a5854baed52ce0af8fb4e00617efb0`
- evidence kind: `dry_run_draft_protocol`; releaseEligible=False; releaseConclusion=`invalid_comparator`; activationAllowed=false
- generatedAtUtc: `2026-12-30T22:06:19Z`

## Cohort

- full eligible: 8 distinct outcomes, 1 ISO weeks, outcome states {'verified_played': 5, 'verified_dnp': 1, 'pending': 1, 'missing': 1, 'unverified': 0}
- primary eligible: 7 distinct outcomes, 1 ISO weeks, outcome states {'verified_played': 4, 'verified_dnp': 1, 'pending': 1, 'missing': 1, 'unverified': 0}
- excluded from primary: 1 {'excluded_revised_game_identity': 1}
- outside cohort: 0 {}

## Coverage (full eligible cohort)

| arm | issued | fallback | official_zero | diagnostic | abstained | error | missing | excluded | usable rate | covered rate |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| released_baseline | 4 | 1 | 1 | 0 | 1 | 0 | 0 | 1 | 62.5% | 75.0% |
| recent_workload | 5 | 0 | 1 | 0 | 0 | 0 | 1 | 1 | 62.5% | 75.0% |
- released_baseline absence reasons: `{'abstained_no_personal_history': 1, 'excluded_late_issuance': 1}`
- recent_workload absence reasons: `{'excluded_late_issuance': 1, 'missing_forecast': 1}`

## Matched performance (common eligible pairs)

- matched pairs: 1 ({'cases': 1, 'distinctOutcomes': 1, 'isoWeeks': 1, 'weekKeys': ['2026-W53'], 'weightSum': 1.0}); release-eligible pairs: 0

### all usable pairs

| arm | FPTS CRPS | FPTS medMAE | 50% cov | 80% cov | 50% w | 80% w | Brier | min medMAE | min 50% cov | min 80% cov |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| released_baseline | 3.2490 | 5.309 | 100.0% | 100.0% | 11.04 | 19.56 | 0.1658 | 8.005 | 0.0% | 100.0% |
| recent_workload | 4.8635 | 8.348 | 0.0% | 100.0% | 11.23 | 20.03 | 0.2306 | 4.463 | 0.0% | 100.0% |

- player-cluster sensitivity (basis matched_dry_run): fptsCrps [1.6145, 1.6145]; fptsMedianMae [3.0383, 3.0383]; meanBrier [0.0648, 0.0648]; minutesMedianMae [-3.5416, -3.5416]

## Gates

- releaseEligible=False; releaseConclusion=`invalid_comparator`; activationAllowed=False (reviewer owns release decision)

| check | status | observed |
| --- | --- | --- |
| headlineSampleMinimum | pending | {"distinctVerifiedPlayedOutcomes":0,"isoWeeks":0,"matchedPairs":0} |
| fptsCrpsImprovement | pending | {"baselineCrps":null,"candidateCrps":null,"lower95":null,"pointDifference":null,"relativeImprovement":null,"upper95":null} |
| meanBrierTolerance | pending | {"baseline":null,"candidate":null,"difference":null} |
| minutesMedianMaeTolerance | pending | {"baseline":null,"candidate":null,"pointDifference":null,"relativeDeterioration":null} |
| intervalCoverageTolerance | pending | {"fptsCoverage50":{"baseline":null,"candidate":null,"nominal":0.5,"status":"pending"},"fptsCoverage80":{"baseline":null,"candidate":null,"nominal":0.8,"status":"pending"},"minutesCoverage50":{"baseline":null,"candidat... |
| usableCoverageOverall | fail | {"baselineCategories":{"abstained":1,"diagnostic":0,"error":0,"excluded":1,"fallback":1,"issued":3,"missing":0,"official_zero":1},"baselineCoveredRate":0.0,"candidateCategories":{"abstained":0,"diagnostic":0,"error":0... |
| usableCoverageFocalCohorts | inconclusive | {"debut":{"baselineUsableRate":0.0,"candidateUsableRate":1.0,"observed":{"isoWeeks":1,"verifiedPlayedOutcomes":1},"reason":"below_predeclared_focal_minimum","sampleMinimumMet":false,"status":"inconclusive"},"firstAppe... |
| episodeEndpoint | descriptive | {"alertCount":2,"episodeCount":1,"status":"ok"} |
| validComparatorAndProvenance | fail | {"candidateReasons":["candidate_release_invalid:provenance_not_serving:fixture (n=2)"],"comparatorValid":false,"reasons":["baseline_invalid_calibration:provenance_not_serving:fixture,missing_calibration_classification... |

## Strata

| stratum | eligible | played | weeks | pairs | status | CRPS cand | CRPS base | delta | rel impr | sample min |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| debut | 1 | 1 | 1 | 0 | descriptive | - | - | - | -% | below |
| firstAppearances | 0 | 0 | 0 | 0 | not_applicable | - | - | - | -% | below |
| injuryReturn | 0 | 0 | 0 | 0 | not_applicable | - | - | - | -% | below |
| roleExpansion | 1 | 1 | 1 | 1 | inconclusive | 4.8635 | 3.2490 | - | -% | below |
| roleContraction | 0 | 0 | 0 | 0 | not_applicable | - | - | - | -% | below |
| sustainedExpansion | 1 | 1 | 1 | 1 | inconclusive | 4.8635 | 3.2490 | - | -% | below |
| sustainedContraction | 0 | 0 | 0 | 0 | not_applicable | - | - | - | -% | below |
| stableRole | 6 | 3 | 1 | 0 | inconclusive | - | - | - | -% | below |
| debutOrNoPriorPlayed | 1 | 1 | 1 | 0 | inconclusive | - | - | - | -% | below |
| oneGameSpike | 0 | 0 | 0 | 0 | not_applicable | - | - | - | -% | below |
| overtimeTrigger | 0 | 0 | 0 | 0 | not_applicable | - | - | - | -% | below |
| hotShootingTrigger | 0 | 0 | 0 | 0 | not_applicable | - | - | - | -% | below |
| teammateAbsenceOpening | 0 | 0 | 0 | 0 | not_applicable | - | - | - | -% | below |

## Episode endpoint (secondary / descriptive)

- status: `ok`; episodes 1, targets 7, alerts 2
- roleExpansion / recent_workload: alerts={'alerts': 0, 'alertsWithEvaluableFollowup': 0, 'alertsOnCensoredFollowup': 0, 'alertsOnMissingBaseline': 0, 'alertRateAmongEpisodesWithUsableForecast': None, 'alertRateAmongEvaluableEpisodesWithUsableForecast': None}, falseAlertRate=-, missedRate=-
- roleExpansion / released_baseline: alerts={'alerts': 0, 'alertsWithEvaluableFollowup': 0, 'alertsOnCensoredFollowup': 0, 'alertsOnMissingBaseline': 0, 'alertRateAmongEpisodesWithUsableForecast': None, 'alertRateAmongEvaluableEpisodesWithUsableForecast': None}, falseAlertRate=-, missedRate=-

