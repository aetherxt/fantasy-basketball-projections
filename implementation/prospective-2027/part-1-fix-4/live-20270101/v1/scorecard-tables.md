# Prospective H24 pre-tip grade

- protocol: `prospective-workload-2027` v1 status **frozen** frozenAtUtc `2026-12-30T22:06:57Z`
- protocol rules sha256: `11f4fd7f5f4f8c8374b45d609a762bd4bec89c078add5da8a4db2ad7772265c5`
- protocol file sha256: `41e92e5db1c17bbb05c3927880f9fcfb03ddf5005304593e969b6802645110cf`
- evidence kind: `prospective_h24`; releaseEligible=False; releaseConclusion=`pending_headline_minimum`; activationAllowed=false
- generatedAtUtc: `2027-01-01T22:34:18Z`

## Cohort

- full eligible: 48 distinct outcomes, 1 ISO weeks, outcome states {'verified_played': 27, 'verified_dnp': 0, 'pending': 0, 'missing': 21, 'unverified': 0}
- primary eligible: 48 distinct outcomes, 1 ISO weeks, outcome states {'verified_played': 27, 'verified_dnp': 0, 'pending': 0, 'missing': 21, 'unverified': 0}
- excluded from primary: 0 {}
- outside cohort: 0 {}

## Coverage (full eligible cohort)

| arm | issued | fallback | official_zero | diagnostic | abstained | error | missing | excluded | usable rate | covered rate |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| released_baseline | 0 | 47 | 0 | 0 | 1 | 0 | 0 | 0 | 97.9% | 97.9% |
| recent_workload | 48 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 100.0% | 100.0% |
- released_baseline absence reasons: `{'abstained_no_personal_history': 1}`

## Matched performance (common eligible pairs)

- matched pairs: 27 ({'cases': 27, 'distinctOutcomes': 27, 'isoWeeks': 1, 'weekKeys': ['2026-W53'], 'weightSum': 27.0}); release-eligible pairs: 27

### all usable pairs

| arm | FPTS CRPS | FPTS medMAE | 50% cov | 80% cov | 50% w | 80% w | Brier | min medMAE | min 50% cov | min 80% cov |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| released_baseline | 2.1076 | 3.017 | 63.0% | 96.3% | 6.77 | 13.17 | 0.0704 | 5.185 | 33.3% | 55.6% |
| recent_workload | 2.4433 | 3.288 | 55.6% | 85.2% | 6.83 | 13.08 | 0.0751 | 5.352 | 48.1% | 81.5% |

- contrast (candidate - baseline): CRPS 0.3357 [0.3357, 0.3357] (upper95<0: False); relative improvement -15.93%; Brier 0.00466; minutes medMAE 0.167

### release-eligible pairs

| arm | FPTS CRPS | FPTS medMAE | 50% cov | 80% cov | 50% w | 80% w | Brier | min medMAE | min 50% cov | min 80% cov |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| released_baseline | 2.1076 | 3.017 | 63.0% | 96.3% | 6.77 | 13.17 | 0.0704 | 5.185 | 33.3% | 55.6% |
| recent_workload | 2.4433 | 3.288 | 55.6% | 85.2% | 6.83 | 13.08 | 0.0751 | 5.352 | 48.1% | 81.5% |

- contrast (candidate - baseline): CRPS 0.3357 [0.3357, 0.3357] (upper95<0: False); relative improvement -15.93%; Brier 0.00466; minutes medMAE 0.167

- player-cluster sensitivity (basis release): fptsCrps [0.0194, 0.7285]; fptsMedianMae [-0.2890, 0.8872]; meanBrier [-0.0076, 0.0177]; minutesMedianMae [-0.9030, 1.5093]

## Gates

- releaseEligible=False; releaseConclusion=`pending_headline_minimum`; activationAllowed=False (reviewer owns release decision)

| check | status | observed |
| --- | --- | --- |
| headlineSampleMinimum | fail | {"distinctVerifiedPlayedOutcomes":27,"isoWeeks":1,"matchedPairs":27} |
| fptsCrpsImprovement | fail | {"baselineCrps":2.1075578703703703,"candidateCrps":2.4432900209780093,"lower95":0.33573215060763884,"pointDifference":0.3357321506076389,"relativeImprovement":-0.15929913732268677,"upper95":0.33573215060763884} |
| meanBrierTolerance | fail | {"baseline":0.07043167679398149,"candidate":0.07509412977430555,"difference":0.004662452980324076} |
| minutesMedianMaeTolerance | fail | {"baseline":5.184814814814814,"candidate":5.351975308641975,"pointDifference":0.16716049382716036,"relativeDeterioration":0.032240398123675504} |
| intervalCoverageTolerance | pass | {"fptsCoverage50":{"baseline":0.6296296296296297,"baselineError":0.12962962962962965,"candidate":0.5555555555555556,"candidateError":0.05555555555555558,"nominal":0.5,"status":"pass","tolerance":0.02},"fptsCoverage80"... |
| usableCoverageOverall | pass | {"baselineCategories":{"abstained":1,"diagnostic":0,"error":0,"excluded":0,"fallback":47,"issued":0,"missing":0,"official_zero":0},"baselineCoveredRate":0.9791666666666666,"candidateCategories":{"abstained":0,"diagnos... |
| usableCoverageFocalCohorts | inconclusive | {"debut":{"baselineUsableRate":null,"candidateUsableRate":null,"observed":{"isoWeeks":0,"verifiedPlayedOutcomes":0},"reason":"below_predeclared_focal_minimum","sampleMinimumMet":false,"status":"inconclusive"},"firstAp... |
| episodeEndpoint | descriptive | {"alertCount":0,"episodeCount":6,"status":"ok"} |
| releaseProvenanceConsistent | pass | {"packageEligible":true,"packageReasons":[],"releaseEligiblePairs":27,"slots":{}} |
| leakageClean | pass | {"checked":true,"findingCount":0,"tokensChecked":2645} |
| validComparatorAndProvenance | pass | {"candidateReasons":[],"candidateReleaseEligible":true,"comparator":{"baselineClassifications":{"historically_reconstructable_reference":27},"candidateClassifications":{"None":27}},"comparatorValid":true,"releaseEligi... |

## Strata

| stratum | eligible | played | weeks | pairs | status | CRPS cand | CRPS base | delta | rel impr | sample min |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| debut | 0 | 0 | 0 | 0 | not_applicable | - | - | - | -% | below |
| firstAppearances | 0 | 0 | 0 | 0 | not_applicable | - | - | - | -% | below |
| injuryReturn | 0 | 0 | 0 | 0 | not_applicable | - | - | - | -% | below |
| roleExpansion | 0 | 0 | 0 | 0 | not_applicable | - | - | - | -% | below |
| roleContraction | 0 | 0 | 0 | 0 | not_applicable | - | - | - | -% | below |
| sustainedExpansion | 0 | 0 | 0 | 0 | not_applicable | - | - | - | -% | below |
| sustainedContraction | 0 | 0 | 0 | 0 | not_applicable | - | - | - | -% | below |
| stableRole | 48 | 27 | 1 | 27 | inconclusive | 2.4433 | 2.1076 | 0.3357 | -15.93% | below |
| debutOrNoPriorPlayed | 48 | 27 | 1 | 27 | inconclusive | 2.4433 | 2.1076 | 0.3357 | -15.93% | below |
| oneGameSpike | 0 | 0 | 0 | 0 | not_applicable | - | - | - | -% | below |
| overtimeTrigger | 39 | 27 | 1 | 27 | inconclusive | 2.4433 | 2.1076 | 0.3357 | -15.93% | below |
| hotShootingTrigger | 3 | 3 | 1 | 3 | inconclusive | 3.2572 | 2.5508 | 0.7064 | -27.69% | below |
| teammateAbsenceOpening | 0 | 0 | 0 | 0 | not_applicable | - | - | - | -% | below |

## Episode endpoint (secondary / descriptive)

- status: `ok`; episodes 6, targets 0, alerts 0
- overtimeTrigger / recent_workload: alerts={'alerts': 0, 'alertsWithEvaluableFollowup': 0, 'alertsOnCensoredFollowup': 0, 'alertsOnMissingBaseline': 0, 'alertRateAmongEpisodesWithUsableForecast': None, 'alertRateAmongEvaluableEpisodesWithUsableForecast': None}, falseAlertRate=-, missedRate=-
- overtimeTrigger / released_baseline: alerts={'alerts': 0, 'alertsWithEvaluableFollowup': 0, 'alertsOnCensoredFollowup': 0, 'alertsOnMissingBaseline': 0, 'alertRateAmongEpisodesWithUsableForecast': None, 'alertRateAmongEvaluableEpisodesWithUsableForecast': None}, falseAlertRate=-, missedRate=-
- roleContraction / recent_workload: alerts={'alerts': 0, 'alertsWithEvaluableFollowup': 0, 'alertsOnCensoredFollowup': 0, 'alertsOnMissingBaseline': 0, 'alertRateAmongEpisodesWithUsableForecast': None, 'alertRateAmongEvaluableEpisodesWithUsableForecast': None}, falseAlertRate=-, missedRate=-
- roleContraction / released_baseline: alerts={'alerts': 0, 'alertsWithEvaluableFollowup': 0, 'alertsOnCensoredFollowup': 0, 'alertsOnMissingBaseline': 0, 'alertRateAmongEpisodesWithUsableForecast': None, 'alertRateAmongEvaluableEpisodesWithUsableForecast': None}, falseAlertRate=-, missedRate=-
- roleExpansion / recent_workload: alerts={'alerts': 0, 'alertsWithEvaluableFollowup': 0, 'alertsOnCensoredFollowup': 0, 'alertsOnMissingBaseline': 0, 'alertRateAmongEpisodesWithUsableForecast': None, 'alertRateAmongEvaluableEpisodesWithUsableForecast': None}, falseAlertRate=-, missedRate=-
- roleExpansion / released_baseline: alerts={'alerts': 0, 'alertsWithEvaluableFollowup': 0, 'alertsOnCensoredFollowup': 0, 'alertsOnMissingBaseline': 0, 'alertRateAmongEpisodesWithUsableForecast': None, 'alertRateAmongEvaluableEpisodesWithUsableForecast': None}, falseAlertRate=-, missedRate=-

