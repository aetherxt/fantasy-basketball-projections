# Prospective H24 pre-tip grade

- protocol: `prospective-workload-2027` v2 status **draft**
- protocol rules sha256: `e569279a0febf82582bc65cfe59958c8419d1bc565e7b098897305fbaacdfa4b`
- protocol file sha256: `cc3d366eb994882844bcfe837b3c9e193fa0b708e38519f1b5641ce371b281d6`
- evidence kind: `dry_run_draft_protocol`; releaseEligible=False; releaseConclusion=`pending_no_release_eligible_pairs`; activationAllowed=false
- generatedAtUtc: `2027-01-01T16:12:58Z`

## Cohort

- full eligible: 12 distinct outcomes, 1 ISO weeks, outcome states {'verified_played': 9, 'verified_dnp': 1, 'pending': 2, 'missing': 0, 'unverified': 0}
- primary eligible: 12 distinct outcomes, 1 ISO weeks, outcome states {'verified_played': 9, 'verified_dnp': 1, 'pending': 2, 'missing': 0, 'unverified': 0}
- excluded from primary: 0 {}
- outside cohort: 0 {}

## Coverage (full eligible cohort)

| arm | issued | fallback | official_zero | diagnostic | abstained | error | missing | excluded | usable rate | covered rate |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| released_baseline | 7 | 4 | 0 | 0 | 1 | 0 | 0 | 0 | 91.7% | 91.7% |
| recent_workload | 12 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 100.0% | 100.0% |
- released_baseline absence reasons: `{'abstained_no_personal_history': 1}`

## Coverage accountancy — missed slots (separate from capture-conditional denominators)

- basis: `capture_conditional`; study window `2027-01-01T18:00:00Z` .. `2027-04-11`
- captured slots: 2 (12 eligible cases); missed slots in window: 1 (cases known lower bound 2); missed slots/cases never enter the coverage denominators above
- declared missed slots: 0; label-derived missed slots: 1 (lower bound 2 cases); manifest slots without universe evidence: 0
- predecessor gap (before v2 study start; not v2 denominators): 10 slots, 1 captured (v1 first pair), 9 uncaptured, 350 known uncaptured cases
  - missed `H24@2027-01-01T22:00:00Z`: sources=['final_label_evidence'], reasons=['no_capture_or_universe_evidence'], games=['0022600494'], casesLowerBound=2

## Baseline component fallbacks

- arm: `released_baseline`; fallback count: 4 (`{'DISCIPLINE_PARTIALLY_VERIFIED': 3, 'GAME_TOTALS_FALLBACK': 1}`); abstained: 1 (`{'abstained_no_personal_history': 1}`); component evidence records: 12/12
  - closing: applied 9, unavailable 3 (`{'applied': 9, 'unavailable_no_closing_windows': 3}`)
  - role: applied 10, unavailable 2 (`{'applied': 10, 'unavailable_no_valid_minutes': 2}`)
  - matchup: applied 12, unavailable 0 (`{'applied': 12}`)
  - injury: applied 0, unavailable 0 (`{'not_applicable': 12}`)
- live v2 counts status: `pending_data_restore` (historical first-pair/scratch evidence is declared in the protocol and `scorecard.baselineComponentFallbacks`; it is not a v2 live count)

## Matched performance (common eligible pairs)

- matched pairs: 8 ({'cases': 8, 'distinctOutcomes': 8, 'isoWeeks': 1, 'weekKeys': ['2026-W53'], 'weightSum': 8.0}); release-eligible pairs: 0

### all usable pairs

| arm | FPTS CRPS | FPTS medMAE | 50% cov | 80% cov | 50% w | 80% w | Brier | min medMAE | min 50% cov | min 80% cov |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| released_baseline | 7.4875 | 7.488 | 0.0% | 0.0% | 0.00 | 0.00 | 0.3750 | 1.000 | 0.0% | 0.0% |
| recent_workload | 8.8625 | 8.863 | 0.0% | 0.0% | 0.00 | 0.00 | 0.4688 | 1.000 | 50.0% | 50.0% |

- contrast (candidate - baseline): CRPS 1.3750 [1.3750, 1.3750] (upper95<0: False); relative improvement -18.36%; Brier 0.09375; minutes medMAE 0.000

- player-cluster sensitivity (basis matched_dry_run): fptsCrps [1.0000, 1.7500]; fptsMedianMae [1.0000, 1.7500]; meanBrier [0.0000, 0.1875]; minutesMedianMae [-0.7500, 0.7500]

## Gates

- releaseEligible=False; releaseConclusion=`pending_no_release_eligible_pairs`; activationAllowed=False (reviewer owns release decision)

| check | status | observed |
| --- | --- | --- |
| headlineSampleMinimum | pending | {"distinctVerifiedPlayedOutcomes":0,"isoWeeks":0,"matchedPairs":0} |
| fptsCrpsImprovement | pending | {"baselineCrps":null,"candidateCrps":null,"lower95":null,"pointDifference":null,"relativeImprovement":null,"upper95":null} |
| meanBrierTolerance | pending | {"baseline":null,"candidate":null,"difference":null} |
| minutesMedianMaeTolerance | pending | {"baseline":null,"candidate":null,"pointDifference":null,"relativeDeterioration":null} |
| intervalCoverageTolerance | pending | {"fptsCoverage50":{"baseline":null,"candidate":null,"nominal":0.5,"status":"pending"},"fptsCoverage80":{"baseline":null,"candidate":null,"nominal":0.8,"status":"pending"},"minutesCoverage50":{"baseline":null,"candidat... |
| usableCoverageOverall | fail | {"baselineCategories":{"abstained":1,"diagnostic":0,"error":0,"excluded":0,"fallback":4,"issued":7,"missing":0,"official_zero":0},"baselineCoveredRate":0.0,"candidateCategories":{"abstained":0,"diagnostic":0,"error":0... |
| usableCoverageFocalCohorts | inconclusive | {"debut":{"baselineUsableRate":0.0,"candidateUsableRate":1.0,"observed":{"isoWeeks":1,"verifiedPlayedOutcomes":1},"reason":"below_predeclared_focal_minimum","sampleMinimumMet":false,"status":"inconclusive"},"firstAppe... |
| episodeEndpoint | descriptive | {"alertCount":null,"episodeCount":0,"status":"no_episodes"} |
| releaseProvenanceConsistent | fail | {"packageEligible":false,"packageReasons":["protocol_not_frozen"],"releaseEligiblePairs":0,"slots":{}} |
| leakageClean | pass | {"checked":true,"findingCount":0,"tokensChecked":17} |
| coverageAccountancy | pass | {"basis":"capture_conditional","capturedEligibleCases":12,"capturedSlots":2,"missedCasesKnownLowerBound":2,"missedSlots":1,"missedSlotsEnterCoverageDenominators":false,"missedSlotsEnterGates":false,"predecessorGapUnca... |
| validComparatorAndProvenance | pending | {"candidateReasons":[],"candidateReleaseEligible":true,"comparator":{"baselineClassifications":{"historically_reconstructable_reference":8},"candidateClassifications":{"None":9}},"comparatorValid":true,"releaseEligibl... |

## Strata

| stratum | eligible | played | weeks | pairs | status | CRPS cand | CRPS base | delta | rel impr | sample min |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| debut | 1 | 1 | 1 | 0 | descriptive | - | - | - | -% | below |
| firstAppearances | 0 | 0 | 0 | 0 | not_applicable | - | - | - | -% | below |
| injuryReturn | 0 | 0 | 0 | 0 | not_applicable | - | - | - | -% | below |
| roleExpansion | 1 | 1 | 1 | 1 | inconclusive | 8.1000 | 6.1000 | - | -% | below |
| roleContraction | 0 | 0 | 0 | 0 | not_applicable | - | - | - | -% | below |
| sustainedExpansion | 0 | 0 | 0 | 0 | not_applicable | - | - | - | -% | below |
| sustainedContraction | 0 | 0 | 0 | 0 | not_applicable | - | - | - | -% | below |
| stableRole | 11 | 8 | 1 | 7 | inconclusive | 8.9714 | 7.6857 | 1.2857 | -16.73% | below |
| debutOrNoPriorPlayed | 1 | 1 | 1 | 0 | inconclusive | - | - | - | -% | below |
| oneGameSpike | 0 | 0 | 0 | 0 | not_applicable | - | - | - | -% | below |
| overtimeTrigger | 0 | 0 | 0 | 0 | not_applicable | - | - | - | -% | below |
| hotShootingTrigger | 0 | 0 | 0 | 0 | not_applicable | - | - | - | -% | below |
| teammateAbsenceOpening | 0 | 0 | 0 | 0 | not_applicable | - | - | - | -% | below |

## Episode endpoint (secondary / descriptive)

- status: `no_episodes`; episodes 0, targets None, alerts None
- reason: no origin-known role-trigger episodes available for the eligible cohort

