# Shooting head earlier-fold OOF diagnostic (v2 dataset)

**Status:** retrospective diagnostic only. This run is **not** authoritative point-in-time evidence, does **not** permit activation, and is **not** a released-model comparison.

- **Dataset:** `/home/aether/Documents/fantasy/fantasy-projections/data/eval/20261227/v2-diagnostic-full` (`pit-ml-features-2`, `part2-task1-feature-dataset-2`, `part2-task1-split-manifest-2`)
- **Scoring/evidence label:** primary weights, scoringVersion `37f110a6426b573b`, evidenceKind `retrospective_diagnostic_only_non_authoritative_not_activation`
- **Output root:** `data/eval/20261227/shooting-oof`; **manifest raw SHA-256:** `c4cf890572f3625f55690988fb7bc6d7f2bf309103d45015db049a8f028b4d13`
- **Execution timestamp (all artifacts):** `2026-12-27T11:00:00+00:00`

## Why the legacy path was used

`v2-diagnostic-full` cases have no `inputProvenance` field. `ml_replay._classify_case_input` classifies them as `missing_input_provenance`. Its manifest also declares the legacy `part2-task1-split-manifest-2` rather than the corrected `pit-ml-split-manifest-3`. The corrected A09b fold runner (`shooting-fold-oof` / `fit_shooting_folds`) requires authoritative per-case provenance, the corrected split manifest and authoritative as-of-cutoff training labels, so it fails closed on this dataset. Per the assignment fallback, this script uses the legacy lower-level shooting primitives and labels everything retrospective diagnostic only.

## Exact commands

Fit stage commands (in order):

1.

```bash
PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4 NUMEXPR_NUM_THREADS=4 /home/aether/Documents/fantasy/fantasy-projections/fantasy_projections/.venv/bin/python implementation/scripts/eval_shooting_oof_v2.py --stage all --folds 1 2 3 4 --exposure-root data/eval/20261227/minutes-oof --output-root data/eval/20261227/shooting-oof --report implementation/evaluation-run-20261227/shooting-oof-report.md
```

2.

```bash
PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4 NUMEXPR_NUM_THREADS=4 /home/aether/Documents/fantasy/fantasy-projections/fantasy_projections/.venv/bin/python implementation/scripts/eval_shooting_oof_v2.py --stage extend --folds 5 6 --exposure-root data/eval/20261227/minutes-oof --output-root data/eval/20261227/shooting-oof --report implementation/evaluation-run-20261227/shooting-oof-report.md
```

Draw stage commands (in order):

1.

```bash
PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4 NUMEXPR_NUM_THREADS=4 /home/aether/Documents/fantasy/fantasy-projections/fantasy_projections/.venv/bin/python implementation/scripts/eval_shooting_oof_v2.py --stage draw --folds 1 2 3 4 --exposure-root data/eval/20261227/minutes-oof --output-root data/eval/20261227/shooting-oof --report implementation/evaluation-run-20261227/shooting-oof-report.md
```

2.

```bash
PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4 NUMEXPR_NUM_THREADS=4 /home/aether/Documents/fantasy/fantasy-projections/fantasy_projections/.venv/bin/python implementation/scripts/eval_shooting_oof_v2.py --stage extend --folds 5 6 --exposure-root data/eval/20261227/minutes-oof --output-root data/eval/20261227/shooting-oof --report implementation/evaluation-run-20261227/shooting-oof-report.md
```

Separate reserved_diagnostic block fit stage:

```bash
PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4 NUMEXPR_NUM_THREADS=4 /home/aether/Documents/fantasy/fantasy-projections/fantasy_projections/.venv/bin/python implementation/scripts/eval_shooting_oof_v2.py --stage diagnostic --folds 1 2 3 4 --exposure-root data/eval/20261227/minutes-oof --output-root data/eval/20261227/shooting-oof --report implementation/evaluation-run-20261227/shooting-oof-report.md
```

Separate reserved_diagnostic block draw stage:

```bash
PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4 NUMEXPR_NUM_THREADS=4 /home/aether/Documents/fantasy/fantasy-projections/fantasy_projections/.venv/bin/python implementation/scripts/eval_shooting_oof_v2.py --stage diagnostic-draw --folds 1 2 3 4 --exposure-root data/eval/20261227/minutes-oof --output-root data/eval/20261227/shooting-oof --report implementation/evaluation-run-20261227/shooting-oof-report.md
```

The pinned interpreter was `/home/aether/Documents/fantasy/fantasy-projections/fantasy_projections/.venv/bin/python`; environment: `{"MKL_NUM_THREADS": "4", "NUMEXPR_NUM_THREADS": "4", "OMP_NUM_THREADS": "4", "OPENBLAS_NUM_THREADS": "4", "PYTHONDONTWRITEBYTECODE": "1"}`.

## Protocol

- **dispersion:** fold f uses only folds < f OOF predictions whose labels are conservatively dated <= static cutoff latestIncludedDate - 1 day; fold 1 uses explicit Poisson/Binomial defaults
- **eligibility:** training and grading require outcome playedVerified, positive minutes and valid box; status override excluded; zero-attempt rows retained
- **model:** legacy boosted shooting attempt/conversion heads with frozen DEFAULT_HGB_PARAMS; no outcome-based hyperparameter search
- **predictionCoverage:** all raw validation-window cases (all origins) receive rates/probabilities and, when shared exposure exists, 320 draws; eligibleForGrading + eligibilityReason flags mark the verified played positive-minute valid-box subset used for metrics and dispersion calibration
- **predictionInputs:** pregame feature matrix only; target minutes/attempts/makes never enter prediction
- **source:** legacy lower-level APIs because corrected A09b runner fails closed on missing inputProvenance
- **staticFitCutoff:** earliest validation origin - 1 microsecond, capped by fold trainEnd end-of-day - 1 microsecond
- **targetsForGradingOnly:** realized minutes/attempts/makes used only by count/conversion metrics
- **trainingLabelCap:** training targetDate <= static cutoff latestIncludedDate - 1 day (conservative retrospective proxy; no authoritative revision known_from evidence exists in v2-diagnostic-full)
- **trainingMembership:** all earlier cases (any split) with origin strictly before the static cutoff and targetDate <= conservative cap; per-fold fitInputSplitCounts record training/development composition (folds 1-4 have only training-split cases before their cutoffs)
- **trainingOriginRule:** training case origin strictly before static fit cutoff
- **weighting:** per-outcome eligible origins sum to 1 via ms._per_outcome_weights

- Static cutoffs are strictly before each fold's earliest validation *origin*, not merely its trainEnd. Fold 1's earliest validation origin is `2025-12-25T12:00:00+00:00`, so its cutoff is `2025-12-25T11:59:59.999999+00:00`.
- Training rows are additionally capped one day earlier than the cutoff date to avoid treating same-day final labels as known at a noon UTC cutoff; excluded counts are recorded below.
- Target minutes/attempts/makes are never passed to prediction; they are used only for conditional head grading and earlier-fold dispersion selection.

## Per-fold results

| Fold | static cutoff | trainEnd | earliest val origin | train cases | train obs | train outcomes | raw val cases | eligible val obs | eligible val outcomes | fit s | calib s | draw cases |
|---:|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 2025-12-25T11:59:59.999999+00:00 | 2025-12-31 | 2025-12-25T12:00:00+00:00 | 34596 | 28998 | 9666 | 16398 | 13494 | 4498 | 13.457 | 0.0 | 16398 |
| 2 | 2026-01-22T11:59:59.999999+00:00 | 2026-01-28 | 2026-01-22T12:00:00+00:00 | 51195 | 42750 | 14250 | 13167 | 10926 | 3642 | 18.48 | 0.15 | 13167 |
| 3 | 2026-02-19T11:59:59.999999+00:00 | 2026-02-25 | 2026-02-19T12:00:00+00:00 | 63978 | 53310 | 17770 | 17025 | 13989 | 4663 | 22.873 | 0.246 | 17025 |
| 4 | 2026-03-19T11:59:59.999999+00:00 | 2026-03-25 | 2026-03-19T12:00:00+00:00 | 81084 | 67437 | 22479 | 11112 | 9018 | 3006 | 26.869 | 0.475 | 11112 |
| 5 | 2026-09-30T23:59:59.999999+00:00 | 2026-09-30 | 2026-10-13T12:00:00+00:00 | 96501 | 79947 | 26649 | 6660 | 4593 | 1531 | 25.337 | 0.502 | 6660 |
| 6 | 2026-10-22T11:59:59.999999+00:00 | 2026-10-28 | 2026-10-22T12:00:00+00:00 | 97956 | 80913 | 26971 | 18387 | 15591 | 5197 | 26.685 | 0.643 | 18387 |

### Exclusions and eligibility detail

**Fold 1**

- training: raw date-window cases 38799, non-training-split window cases 0, conservative target cap excluded 4203, origin-not-before-cutoff excluded 0, fit input cases 34596, eligible observations 28998, outcomes 9666.
- training outcome exclusions: `{"allOutcomeWeightSumsOne": true, "eligibleObservations": 28998, "inputCases": 34596, "invalidBoxScore": 0, "invalidBoxScoreExamples": [], "invalidMinutes": 0, "missingOutcome": 0, "outcomeNotPlayedVerified": 5598, "playedPositiveExposureValidBox": 28998, "statusOverrideExcluded": 0, "weightRule": "per-outcome included origins sum to 1 after eligible filter", "weightedAttemptsByShot": {"fg2": 46393.99999999999, "fg3": 32753.0, "ft": 21880.999999999996}, "weightedExposureMinutes": 214239.81666666665, "weightedMakesByShot": {"fg2": 25396.000000000007, "fg3": 11763.999999999998, "ft": 17199.0}, "weightedObservations": 9665.999999999998, "weightedOutcomeCount": 9666, "weightedZeroAttemptsByShot": {"fg2": 1277.9999999999998, "fg3": 1948.0, "ft": 4179.0}, "zeroAttemptsByShot": {"fg2": 3834, "fg3": 5844, "ft": 12537}, "zeroCaseWeight": 0, "zeroExposure": 0}`
- validation: raw cases 16398, raw outcomes 5466, eligible observations 13494, eligible outcomes 4498; manifest-declared validation cases/outcomes 16398/5466.
- validation exclusions: `{"allOutcomeWeightSumsOne": true, "eligibleObservations": 13494, "inputCases": 16398, "invalidBoxScore": 0, "invalidBoxScoreExamples": [], "invalidMinutes": 0, "missingOutcome": 0, "outcomeNotPlayedVerified": 2904, "playedPositiveExposureValidBox": 13494, "statusOverrideExcluded": 0, "weightRule": "per-outcome included origins sum to 1 after eligible filter", "weightedAttemptsByShot": {"fg2": 21818.0, "fg3": 15545.0, "ft": 9241.999999999998}, "weightedExposureMinutes": 101199.99999999999, "weightedMakesByShot": {"fg2": 11887.999999999998, "fg3": 5518.000000000001, "ft": 7198.0}, "weightedObservations": 4498.0, "weightedOutcomeCount": 4498, "weightedZeroAttemptsByShot": {"fg2": 569.0, "fg3": 855.0, "ft": 2035.0}, "zeroAttemptsByShot": {"fg2": 1707, "fg3": 2565, "ft": 6105}, "zeroCaseWeight": 0, "zeroExposure": 0}`
- discipline flags among eligible: training `{"eligibleObservationCountByDisciplineVerified": {"False": 9816, "True": 19182}, "eligibleOutcomeCountByDisciplineVerified": {"False": 3272, "True": 6394}, "weightedObservationCountByDisciplineVerified": {"False": 3272.0, "True": 6394.0}}`, validation `{"eligibleObservationCountByDisciplineVerified": {"False": 5055, "True": 8439}, "eligibleOutcomeCountByDisciplineVerified": {"False": 1685, "True": 2813}, "weightedObservationCountByDisciplineVerified": {"False": 1685.0, "True": 2813.0}}`.

**Fold 2**

- training: raw date-window cases 55197, non-training-split window cases 0, conservative target cap excluded 4002, origin-not-before-cutoff excluded 0, fit input cases 51195, eligible observations 42750, outcomes 14250.
- training outcome exclusions: `{"allOutcomeWeightSumsOne": true, "eligibleObservations": 42750, "inputCases": 51195, "invalidBoxScore": 0, "invalidBoxScoreExamples": [], "invalidMinutes": 0, "missingOutcome": 0, "outcomeNotPlayedVerified": 8445, "playedPositiveExposureValidBox": 42750, "statusOverrideExcluded": 0, "weightRule": "per-outcome included origins sum to 1 after eligible filter", "weightedAttemptsByShot": {"fg2": 68529.99999999999, "fg3": 48512.999999999985, "ft": 31376.999999999985}, "weightedExposureMinutes": 316399.8166666666, "weightedMakesByShot": {"fg2": 37516.0, "fg3": 17422.999999999993, "ft": 24654.0}, "weightedObservations": 14250.0, "weightedOutcomeCount": 14250, "weightedZeroAttemptsByShot": {"fg2": 1867.0, "fg3": 2820.9999999999995, "ft": 6256.0}, "zeroAttemptsByShot": {"fg2": 5601, "fg3": 8463, "ft": 18768}, "zeroCaseWeight": 0, "zeroExposure": 0}`
- validation: raw cases 13167, raw outcomes 4389, eligible observations 10926, eligible outcomes 3642; manifest-declared validation cases/outcomes 13167/4389.
- validation exclusions: `{"allOutcomeWeightSumsOne": true, "eligibleObservations": 10926, "inputCases": 13167, "invalidBoxScore": 0, "invalidBoxScoreExamples": [], "invalidMinutes": 0, "missingOutcome": 0, "outcomeNotPlayedVerified": 2241, "playedPositiveExposureValidBox": 10926, "statusOverrideExcluded": 0, "weightRule": "per-outcome included origins sum to 1 after eligible filter", "weightedAttemptsByShot": {"fg2": 17527.0, "fg3": 12564.999999999998, "ft": 7616.999999999998}, "weightedExposureMinutes": 81419.71666666666, "weightedMakesByShot": {"fg2": 9578.0, "fg3": 4506.999999999998, "ft": 5916.0}, "weightedObservations": 3642.0, "weightedOutcomeCount": 3642, "weightedZeroAttemptsByShot": {"fg2": 378.0, "fg3": 684.9999999999998, "ft": 1618.0}, "zeroAttemptsByShot": {"fg2": 1134, "fg3": 2055, "ft": 4854}, "zeroCaseWeight": 0, "zeroExposure": 0}`
- discipline flags among eligible: training `{"eligibleObservationCountByDisciplineVerified": {"False": 14985, "True": 27765}, "eligibleOutcomeCountByDisciplineVerified": {"False": 4995, "True": 9255}, "weightedObservationCountByDisciplineVerified": {"False": 4995.0, "True": 9255.0}}`, validation `{"eligibleObservationCountByDisciplineVerified": {"False": 4341, "True": 6585}, "eligibleOutcomeCountByDisciplineVerified": {"False": 1447, "True": 2195}, "weightedObservationCountByDisciplineVerified": {"False": 1447.0, "True": 2195.0}}`.

**Fold 3**

- training: raw date-window cases 68364, non-training-split window cases 0, conservative target cap excluded 4386, origin-not-before-cutoff excluded 0, fit input cases 63978, eligible observations 53310, outcomes 17770.
- training outcome exclusions: `{"allOutcomeWeightSumsOne": true, "eligibleObservations": 53310, "inputCases": 63978, "invalidBoxScore": 0, "invalidBoxScoreExamples": [], "invalidMinutes": 0, "missingOutcome": 0, "outcomeNotPlayedVerified": 10668, "playedPositiveExposureValidBox": 53310, "statusOverrideExcluded": 0, "weightRule": "per-outcome included origins sum to 1 after eligible filter", "weightedAttemptsByShot": {"fg2": 85515.0, "fg3": 60624.999999999985, "ft": 38804.99999999999}, "weightedExposureMinutes": 395469.5333333334, "weightedMakesByShot": {"fg2": 46775.999999999985, "fg3": 21761.0, "ft": 30436.999999999996}, "weightedObservations": 17770.0, "weightedOutcomeCount": 17770, "weightedZeroAttemptsByShot": {"fg2": 2260.0, "fg3": 3497.0, "ft": 7825.0}, "zeroAttemptsByShot": {"fg2": 6780, "fg3": 10491, "ft": 23475}, "zeroCaseWeight": 0, "zeroExposure": 0}`
- validation: raw cases 17025, raw outcomes 5675, eligible observations 13989, eligible outcomes 4663; manifest-declared validation cases/outcomes 17025/5675.
- validation exclusions: `{"allOutcomeWeightSumsOne": true, "eligibleObservations": 13989, "inputCases": 17025, "invalidBoxScore": 0, "invalidBoxScoreExamples": [], "invalidMinutes": 0, "missingOutcome": 0, "outcomeNotPlayedVerified": 3036, "playedPositiveExposureValidBox": 13989, "statusOverrideExcluded": 0, "weightRule": "per-outcome included origins sum to 1 after eligible filter", "weightedAttemptsByShot": {"fg2": 22171.0, "fg3": 15966.999999999996, "ft": 10209.0}, "weightedExposureMinutes": 104180.0, "weightedMakesByShot": {"fg2": 12367.0, "fg3": 5751.999999999999, "ft": 7989.999999999999}, "weightedObservations": 4663.0, "weightedOutcomeCount": 4663, "weightedZeroAttemptsByShot": {"fg2": 554.0, "fg3": 891.0, "ft": 2040.0}, "zeroAttemptsByShot": {"fg2": 1662, "fg3": 2673, "ft": 6120}, "zeroCaseWeight": 0, "zeroExposure": 0}`
- discipline flags among eligible: training `{"eligibleObservationCountByDisciplineVerified": {"False": 19146, "True": 34164}, "eligibleOutcomeCountByDisciplineVerified": {"False": 6382, "True": 11388}, "weightedObservationCountByDisciplineVerified": {"False": 6382.0, "True": 11388.0}}`, validation `{"eligibleObservationCountByDisciplineVerified": {"False": 6018, "True": 7971}, "eligibleOutcomeCountByDisciplineVerified": {"False": 2006, "True": 2657}, "weightedObservationCountByDisciplineVerified": {"False": 2006.0, "True": 2657.0}}`.

**Fold 4**

- training: raw date-window cases 85389, non-training-split window cases 0, conservative target cap excluded 4305, origin-not-before-cutoff excluded 0, fit input cases 81084, eligible observations 67437, outcomes 22479.
- training outcome exclusions: `{"allOutcomeWeightSumsOne": true, "eligibleObservations": 67437, "inputCases": 81084, "invalidBoxScore": 0, "invalidBoxScoreExamples": [], "invalidMinutes": 0, "missingOutcome": 0, "outcomeNotPlayedVerified": 13647, "playedPositiveExposureValidBox": 67437, "statusOverrideExcluded": 0, "weightRule": "per-outcome included origins sum to 1 after eligible filter", "weightedAttemptsByShot": {"fg2": 107990.00000000003, "fg3": 76650.00000000001, "ft": 48897.000000000015}, "weightedExposureMinutes": 500029.53333333327, "weightedMakesByShot": {"fg2": 59157.99999999997, "fg3": 27462.00000000002, "ft": 38310.99999999999}, "weightedObservations": 22478.999999999996, "weightedOutcomeCount": 22479, "weightedZeroAttemptsByShot": {"fg2": 2821.9999999999995, "fg3": 4400.0, "ft": 9897.999999999998}, "zeroAttemptsByShot": {"fg2": 8466, "fg3": 13200, "ft": 29694}, "zeroCaseWeight": 0, "zeroExposure": 0}`
- validation: raw cases 11112, raw outcomes 3704, eligible observations 9018, eligible outcomes 3006; manifest-declared validation cases/outcomes 11112/3704.
- validation exclusions: `{"allOutcomeWeightSumsOne": true, "eligibleObservations": 9018, "inputCases": 11112, "invalidBoxScore": 0, "invalidBoxScoreExamples": [], "invalidMinutes": 0, "missingOutcome": 0, "outcomeNotPlayedVerified": 2094, "playedPositiveExposureValidBox": 9018, "statusOverrideExcluded": 0, "weightRule": "per-outcome included origins sum to 1 after eligible filter", "weightedAttemptsByShot": {"fg2": 14607.999999999996, "fg3": 10204.0, "ft": 6298.999999999998}, "weightedExposureMinutes": 66870.0, "weightedMakesByShot": {"fg2": 8178.000000000004, "fg3": 3726.9999999999977, "ft": 4902.999999999999}, "weightedObservations": 3006.0, "weightedOutcomeCount": 3006, "weightedZeroAttemptsByShot": {"fg2": 351.99999999999994, "fg3": 626.9999999999999, "ft": 1311.9999999999998}, "zeroAttemptsByShot": {"fg2": 1056, "fg3": 1881, "ft": 3936}, "zeroCaseWeight": 0, "zeroExposure": 0}`
- discipline flags among eligible: training `{"eligibleObservationCountByDisciplineVerified": {"False": 25215, "True": 42222}, "eligibleOutcomeCountByDisciplineVerified": {"False": 8405, "True": 14074}, "weightedObservationCountByDisciplineVerified": {"False": 8405.0, "True": 14074.00000001}}`, validation `{"eligibleObservationCountByDisciplineVerified": {"False": 3564, "True": 5454}, "eligibleOutcomeCountByDisciplineVerified": {"False": 1188, "True": 1818}, "weightedObservationCountByDisciplineVerified": {"False": 1188.0, "True": 1818.0}}`.

**Fold 5**

- training: raw date-window cases 96501, non-training-split window cases 0, conservative target cap excluded 0, origin-not-before-cutoff excluded 0, fit input cases 96501, eligible observations 79947, outcomes 26649.
- training outcome exclusions: `{"allOutcomeWeightSumsOne": true, "eligibleObservations": 79947, "inputCases": 96501, "invalidBoxScore": 0, "invalidBoxScoreExamples": [], "invalidMinutes": 0, "missingOutcome": 0, "outcomeNotPlayedVerified": 16554, "playedPositiveExposureValidBox": 79947, "statusOverrideExcluded": 0, "weightRule": "per-outcome included origins sum to 1 after eligible filter", "weightedAttemptsByShot": {"fg2": 128190.00000000006, "fg3": 90970.00000000003, "ft": 57768.000000000044}, "weightedExposureMinutes": 593499.5333333332, "weightedMakesByShot": {"fg2": 70509.99999999997, "fg3": 32717.000000000022, "ft": 45224.0}, "weightedObservations": 26649.0, "weightedOutcomeCount": 26649, "weightedZeroAttemptsByShot": {"fg2": 3286.0, "fg3": 5238.999999999999, "ft": 11715.0}, "zeroAttemptsByShot": {"fg2": 9858, "fg3": 15717, "ft": 35145}, "zeroCaseWeight": 0, "zeroExposure": 0}`
- training input split counts: `{"training": 96501}`
- validation: raw cases 6660, raw outcomes 2220, eligible observations 4593, eligible outcomes 1531; manifest-declared validation cases/outcomes 6660/2220.
- validation exclusions: `{"allOutcomeWeightSumsOne": true, "eligibleObservations": 4593, "inputCases": 6660, "invalidBoxScore": 0, "invalidBoxScoreExamples": [], "invalidMinutes": 0, "missingOutcome": 0, "outcomeNotPlayedVerified": 2067, "playedPositiveExposureValidBox": 4593, "statusOverrideExcluded": 0, "weightRule": "per-outcome included origins sum to 1 after eligible filter", "weightedAttemptsByShot": {"fg2": 7007.000000000001, "fg3": 5097.0, "ft": 3483.0000000000005}, "weightedExposureMinutes": 32839.99999999999, "weightedMakesByShot": {"fg2": 3801.9999999999986, "fg3": 1748.0000000000005, "ft": 2692.9999999999995}, "weightedObservations": 1531.0, "weightedOutcomeCount": 1531, "weightedZeroAttemptsByShot": {"fg2": 214.0, "fg3": 312.99999999999994, "ft": 665.9999999999999}, "zeroAttemptsByShot": {"fg2": 642, "fg3": 939, "ft": 1998}, "zeroCaseWeight": 0, "zeroExposure": 0}`
- discipline flags among eligible: training `{"eligibleObservationCountByDisciplineVerified": {"False": 30258, "True": 49689}, "eligibleOutcomeCountByDisciplineVerified": {"False": 10086, "True": 16563}, "weightedObservationCountByDisciplineVerified": {"False": 10086.0, "True": 16563.00000001}}`, validation `{"eligibleObservationCountByDisciplineVerified": {"False": 1857, "True": 2736}, "eligibleOutcomeCountByDisciplineVerified": {"False": 619, "True": 912}, "weightedObservationCountByDisciplineVerified": {"False": 619.0, "True": 912.0}}`.

**Fold 6**

- training: raw date-window cases 103161, non-training-split window cases 6660, conservative target cap excluded 5205, origin-not-before-cutoff excluded 0, fit input cases 97956, eligible observations 80913, outcomes 26971.
- training outcome exclusions: `{"allOutcomeWeightSumsOne": true, "eligibleObservations": 80913, "inputCases": 97956, "invalidBoxScore": 0, "invalidBoxScoreExamples": [], "invalidMinutes": 0, "missingOutcome": 0, "outcomeNotPlayedVerified": 17043, "playedPositiveExposureValidBox": 80913, "statusOverrideExcluded": 0, "weightRule": "per-outcome included origins sum to 1 after eligible filter", "weightedAttemptsByShot": {"fg2": 129652.00000000006, "fg3": 91973.00000000003, "ft": 58579.000000000044}, "weightedExposureMinutes": 600219.5333333333, "weightedMakesByShot": {"fg2": 71301.99999999997, "fg3": 33049.00000000002, "ft": 45844.99999999999}, "weightedObservations": 26971.0, "weightedOutcomeCount": 26971, "weightedZeroAttemptsByShot": {"fg2": 3330.0, "fg3": 5309.999999999999, "ft": 11848.0}, "zeroAttemptsByShot": {"fg2": 9990, "fg3": 15930, "ft": 35544}, "zeroCaseWeight": 0, "zeroExposure": 0}`
- training input split counts: `{"development": 1455, "training": 96501}`
- validation: raw cases 18387, raw outcomes 6129, eligible observations 15591, eligible outcomes 5197; manifest-declared validation cases/outcomes 18387/6129.
- validation exclusions: `{"allOutcomeWeightSumsOne": true, "eligibleObservations": 15591, "inputCases": 18387, "invalidBoxScore": 0, "invalidBoxScoreExamples": [], "invalidMinutes": 0, "missingOutcome": 0, "outcomeNotPlayedVerified": 2796, "playedPositiveExposureValidBox": 15591, "statusOverrideExcluded": 0, "weightRule": "per-outcome included origins sum to 1 after eligible filter", "weightedAttemptsByShot": {"fg2": 23230.0, "fg3": 17848.999999999996, "ft": 11067.0}, "weightedExposureMinutes": 113350.0, "weightedMakesByShot": {"fg2": 12567.999999999998, "fg3": 6351.0, "ft": 8622.0}, "weightedObservations": 5196.999999999999, "weightedOutcomeCount": 5197, "weightedZeroAttemptsByShot": {"fg2": 696.9999999999999, "fg3": 1053.0, "ft": 2292.0}, "zeroAttemptsByShot": {"fg2": 2091, "fg3": 3159, "ft": 6876}, "zeroCaseWeight": 0, "zeroExposure": 0}`
- discipline flags among eligible: training `{"eligibleObservationCountByDisciplineVerified": {"False": 30774, "True": 50139}, "eligibleOutcomeCountByDisciplineVerified": {"False": 10258, "True": 16713}, "weightedObservationCountByDisciplineVerified": {"False": 10258.0, "True": 16713.00000001}}`, validation `{"eligibleObservationCountByDisciplineVerified": {"False": 6048, "True": 9543}, "eligibleOutcomeCountByDisciplineVerified": {"False": 2016, "True": 3181}, "weightedObservationCountByDisciplineVerified": {"False": 2016.0, "True": 3181.0}}`.

## Dispersion calibration

- **Fold 1:** source folds `[]`, observations 0, outcomes 0, defaultsApplied=`True`, reason `fold_1_has_no_earlier_oof_predictions`; gammaShapes=`{"fg2": "inf", "fg3": "inf", "ft": "inf"}`; betaConcentrations=`{"fg2": "inf", "fg3": "inf", "ft": "inf"}`.
- **Fold 2:** source folds `[1]`, observations 10230, outcomes 3410, defaultsApplied=`False`, reason `earlier_fold_oof_heldout_log_score`; gammaShapes=`{"fg2": "inf", "fg3": "inf", "ft": 2.0}`; betaConcentrations=`{"fg2": 100.0, "fg3": "inf", "ft": 20.0}`.
- **Fold 3:** source folds `[1, 2]`, observations 20790, outcomes 6930, defaultsApplied=`False`, reason `earlier_fold_oof_heldout_log_score`; gammaShapes=`{"fg2": 100.0, "fg3": "inf", "ft": 2.0}`; betaConcentrations=`{"fg2": 100.0, "fg3": "inf", "ft": 50.0}`.
- **Fold 4:** source folds `[1, 2, 3]`, observations 34917, outcomes 11639, defaultsApplied=`False`, reason `earlier_fold_oof_heldout_log_score`; gammaShapes=`{"fg2": 100.0, "fg3": "inf", "ft": 2.0}`; betaConcentrations=`{"fg2": 100.0, "fg3": "inf", "ft": 50.0}`.
- **Fold 5:** source folds `[1, 2, 3, 4]`, observations 47427, outcomes 15809, defaultsApplied=`False`, reason `earlier_fold_oof_heldout_log_score`; gammaShapes=`{"fg2": 100.0, "fg3": "inf", "ft": 2.0}`; betaConcentrations=`{"fg2": "inf", "fg3": "inf", "ft": 50.0}`.
- **Fold 6:** source folds `[1, 2, 3, 4, 5]`, observations 48393, outcomes 16131, defaultsApplied=`False`, reason `earlier_fold_oof_heldout_log_score`; gammaShapes=`{"fg2": 100.0, "fg3": "inf", "ft": 2.0}`; betaConcentrations=`{"fg2": "inf", "fg3": "inf", "ft": 50.0}`.

Fold 1 has no earlier OOF predictions and records explicit Poisson/Binomial defaults. Later folds use only earlier folds whose labels are conservatively dated at or before the current cutoff minus one day. Final outcome revisions are retrospective and not verified known by the cutoff; that limitation is documented rather than hidden.

## Conditional head metrics (grading only)

These are weighted held-out head diagnostics conditioned on realized outcome minutes/attempts. They are not whole-line forecast scores and do not consume target minutes/attempts at prediction time.

| Fold | count Poisson logscore | count Gamma-Poisson logscore | conversion Binomial logscore | conversion Beta-Binomial logscore |
|---:|---:|---:|---:|---:|
| 1 | -1.8562836362274915 | -1.8562836362274915 | -1.2828562346910344 | -1.2828562346910344 |
| 2 | -1.8832900121977765 | -1.8356325255850268 | -1.2667987148599744 | -1.2675623665236 |
| 3 | -1.9023704698066608 | -1.8472168028300164 | -1.2601642185237216 | -1.2601688202912789 |
| 4 | -1.8918196459582441 | -1.8381243403524195 | -1.2583109071592367 | -1.2588083957611627 |
| 5 | -1.929703027515864 | -1.8698155462094828 | -1.2615944489078939 | -1.2616375946219047 |
| 6 | -1.855795724983247 | -1.8081580699715025 | -1.2590798145190207 | -1.2585099511790974 |

## Draws

Draw stage consumed `data/eval/20261227/minutes-oof`. Total matched cases 82749, missing exposure cases 0, blocker counts `{}`.

| Fold | status | validation cases | eligible grading | matched | missing | draws | draw file SHA-256 |
|---:|---|---:|---:|---:|---:|---:|---|
| 1 | complete | 16398 | 13494 | 16398 | 0 | 320 | d8f15dec86011c2dac45412f700cbf1b344f8c8fd875c4104c62011f3c0df7f3 |
| 2 | complete | 13167 | 10926 | 13167 | 0 | 320 | 473d82455d15fcb86aee204b90e130e378bb322226ece5502a313661bdfc50c7 |
| 3 | complete | 17025 | 13989 | 17025 | 0 | 320 | d77a54881f8037ce5571b3b61c4a95e27f792aa5125ff76244b115e6a4948978 |
| 4 | complete | 11112 | 9018 | 11112 | 0 | 320 | 7fcfc308670a78a6daae72a4ef50870ba86701c556d8fef4cfa1adf79350f306 |
| 5 | complete | 6660 | 4593 | 6660 | 0 | 320 | bd1398ad1c6ac614b4f61bdd80fc9301cceb3d23d191df057d9c758385b7535f |
| 6 | complete | 18387 | 15591 | 18387 | 0 | 320 | 46ec87fc06053522f9f6bdeaa666129aa1ab65f7db682d1c01495999628838a0 |

Each draw is a coherent shooting box line with the exact identities `pts = 2*fg2m + 3*fg3m + ftm`, `fgm = fg2m + fg3m`, and `fga = fg2a + fg3a`; `gameMinutes` is copied exactly from the shared exposure artifact. Draws cover all raw validation-window cases (all origins) for which shared exposure exists; the `eligibleForGrading` flag marks verified played positive-minute valid-box observations used by the metrics and dispersion calibration. Non-shooting fields are intentionally absent/zero-placeholder territory for the composer.

## Separate reserved_diagnostic block (already-inspected development diagnostic)

**This block is separate from folds 1-6.** It covers `2026-12-01` through `2026-12-15`, was already inspected in Part I, and is **not** an untouched holdout, confirmation or activation/comparator evidence. It is exported so downstream work can consume an aligned diagnostic package without contaminating folds 1-6.

Because the shared fold-artifact contract only permits rolling folds 1-6, this block uses a legacy non-fold shooting artifact (`part2-task5-shooting-artifact-2`) with additive payload and sidecar diagnostic labels. The shared non-fold loader defaults its `evidence_kind` attribute to `unspecified_not_claimed_real`; consumers must read `blockType`, `sourceVersions`, the payload and `run_diagnostic.json` for the retrospective-diagnostic label.

- **Block label:** `reserved_diagnostic_already_inspected_development_diagnostic`
- **Static fit cutoff:** `2026-11-24T11:59:59.999999+00:00` (earliest validation origin `2026-11-24T12:00:00+00:00` minus 1 microsecond)
- **Conservative training cap:** targetDate <= `2026-11-23`
- **Training:** fit input cases 118071, eligible observations 97263, outcomes 32421; split counts `{"development": 21570, "training": 96501}`; same-day-cutoff excluded cases 234, origin-not-before-cutoff excluded cases 0, later-than-cutoff cases 9333.
- **Training exclusions:** `{"allOutcomeWeightSumsOne": true, "eligibleObservations": 97263, "inputCases": 118071, "invalidBoxScore": 0, "invalidBoxScoreExamples": [], "invalidMinutes": 0, "missingOutcome": 0, "outcomeNotPlayedVerified": 20808, "playedPositiveExposureValidBox": 97263, "statusOverrideExcluded": 0, "weightRule": "per-outcome included origins sum to 1 after eligible filter", "weightedAttemptsByShot": {"fg2": 153974.0, "fg3": 110571.00000000003, "ft": 70339.00000000006}, "weightedExposureMinutes": 718089.5333333332, "weightedMakesByShot": {"fg2": 84472.0, "fg3": 39661.0, "ft": 55019.99999999999}, "weightedObservations": 32421.0, "weightedOutcomeCount": 32421, "weightedZeroAttemptsByShot": {"fg2": 4082.0, "fg3": 6429.0, "ft": 14239.0}, "zeroAttemptsByShot": {"fg2": 12246, "fg3": 19287, "ft": 42717}, "zeroCaseWeight": 0, "zeroExposure": 0}`
- **Validation:** raw date-window cases 6090, reserved_diagnostic split cases 6090, other-split window cases 0, eligible observations 5121, eligible outcomes 1707, prediction cases 6090, eligible-for-grading 5121.
- **Validation exclusions:** `{"allOutcomeWeightSumsOne": true, "eligibleObservations": 5121, "inputCases": 6090, "invalidBoxScore": 0, "invalidBoxScoreExamples": [], "invalidMinutes": 0, "missingOutcome": 0, "outcomeNotPlayedVerified": 969, "playedPositiveExposureValidBox": 5121, "statusOverrideExcluded": 0, "weightRule": "per-outcome included origins sum to 1 after eligible filter", "weightedAttemptsByShot": {"fg2": 7920.0, "fg3": 5776.0, "ft": 3800.000000000001}, "weightedExposureMinutes": 38020.00000000001, "weightedMakesByShot": {"fg2": 4265.999999999999, "fg3": 2085.0000000000005, "ft": 2983.0}, "weightedObservations": 1707.0, "weightedOutcomeCount": 1707, "weightedZeroAttemptsByShot": {"fg2": 219.0, "fg3": 370.0, "ft": 729.0}, "zeroAttemptsByShot": {"fg2": 657, "fg3": 1110, "ft": 2187}, "zeroCaseWeight": 0, "zeroExposure": 0}`
- **Dispersion:** source folds `[1, 2, 3, 4]`, observations 47427, outcomes 15809, defaultsApplied=`False`; gammaShapes=`{"fg2": 100.0, "fg3": "inf", "ft": 2.0}`; betaConcentrations=`{"fg2": "inf", "fg3": "inf", "ft": 50.0}`.
- **Conditional metrics (grading only):** count Poisson `None`, count Gamma-Poisson `None`, conversion Binomial `None`, conversion Beta-Binomial `None`.
- **Artifact:** `diagnostic` (`legacy_part2_task5_shooting_artifact`), manifest SHA-256 `52e64302af7c45bceb5462f8fc9d303af0ed0e25db504c79aca736ae78bb6d71`, payload SHA-256 `6e31d45ff64d5ae9f9251f510cbe9f9686ec0b9b0121a9f2c59ec617322d9b62`, models SHA-256 `2024248669cc711e9298c3e0accf8659db024e424dedab5ce7698eca8b09870b`.
- **Predictions:** `diagnostic/predictions.npz` SHA-256 `e401a44d5ab163322d47767d210243fcbfc93a471d20855b337fb5dea01b85b6`; compact `diagnostic/predictions_compact.jsonl.gz` SHA-256 `3061f426696a1431378f05309cafff6081f3ba314e1fdf130401f6103c0f44fd`.
- **Draws:** status `complete`, drawCount `320`, validation cases 6090, eligible-for-grading 5121, matched 6090, missing 0, exposure `data/eval/20261227/minutes-oof/diagnostic/minutes_predictions.npz` SHA-256 `4b3890b0e6f3885313be6fcd7623de4ce4792a10ea57b5bdbc93479d6d59361a`, draws NPZ SHA-256 `d2554c4a783ca0f794c40e46c4db437051c4f58add1bf413b260d60cfd791c55`.
- **Diagnostic checks passed:** `True`; by check: `{"artifactOriginValidationPassed": true, "artifactRoundTripExact": true, "calibrationOutcomesDisjointFromCurrentValidation": true, "calibrationSourceFoldsEarlierOnly": true, "calibrationTargetDatesAtOrBeforeCurrentCap": true, "caseIdsUniqueWithinBlock": true, "eligibleSubsetAlignment": true, "keptOutOfFolds1To6": true, "outcomeOriginPairsUniqueWithinBlock": true, "predictionCaseCountMatchesDiagnosticWindow": true, "probabilitiesFinite": true, "probabilitiesShapeMatchesFullDiagnosticWindow": true, "ratesFinite": true, "ratesShapeMatchesFullDiagnosticWindow": true, "staticCutoffEqualsRequired": true, "staticCutoffStrictlyBeforeEarliestValidationOrigin": true, "trainingOriginsStrictlyBeforeStaticCutoff": true, "trainingTargetDatesAtOrBeforeConservativeCap": true, "trainingValidationCaseIdsDisjoint": true, "trainingValidationOutcomeIdsDisjoint": true, "validationCasesAreReservedDiagnosticSplit": true, "validationTargetDatesInsideDiagnosticWindow": true}`.

## Validation checks

- `artifactOriginValidationPassed`: **True**
- `artifactRoundTripExact`: **True**
- `calibrationEarlierFoldsOnly`: **True**
- `calibrationOutcomesDisjointFromCurrentValidation`: **True**
- `calibrationOutcomesFromEarlierFoldsOnly`: **True**
- `calibrationTargetDatesAtOrBeforeCurrentCap`: **True**
- `calibrationTargetDatesBeforeCurrentValidationStart`: **True**
- `caseIdsUniqueWithinFold`: **True**
- `eligibleRatesShapeMatchesValidationObs`: **True**
- `eligibleSubsetAlignment`: **True**
- `outcomeOriginPairsUniqueWithinFold`: **True**
- `predictionCaseCountMatchesRawWindow`: **True**
- `probabilitiesFinite`: **True**
- `probabilitiesShapeMatchesFullValidationWindow`: **True**
- `ratesFinite`: **True**
- `ratesShapeMatchesFullValidationWindow`: **True**
- `staticCutoffAtOrBeforeFoldTrainEnd`: **True**
- `staticCutoffStrictlyBeforeEarliestValidationOrigin`: **True**
- `trainingOriginsStrictlyBeforeStaticCutoff`: **True**
- `trainingTargetDatesAtOrBeforeConservativeCap`: **True**
- `trainingValidationCaseIdsDisjoint`: **True**
- `trainingValidationOutcomeIdsDisjoint`: **True**
- `validationTargetDatesInsideFoldWindow`: **True**

Uniqueness checks cover within-fold case IDs, outcome/origin pairs, and disjoint training/validation outcome/case IDs. Shape, finiteness, and cutoff constraints are checked per fold in the manifest.

## Artifact hashes

| Fold | artifact manifest SHA-256 | payload SHA-256 | models SHA-256 | predictions NPZ SHA-256 |
|---:|---|---|---|---|
| 1 | `28f88619c39fc4000184161cd9fc8aad6a343b7a7fb122d752dc430a1c0b485a` | `1fc0ac94ec77224c1bd48d3427a31683031078aadc44120d032e5a7bf2c2d651` | `ce4fab8dc7bd25e1ba645760c04c360c14703e22c4393c1537b98bb7d5e92fed` | `6adea81c85ff1776073e6d3ba312abb2d8976898e838aef347f9822139487e8b` |
| 2 | `93bd7eace6ef63e58f2a9a6e92f992599c700f89be5b271fc4586bf38f35cca4` | `8f2a42a1d2e3e53bb4f16e60650cf242eac6113cb3330eedd1968be4b04fba9a` | `cd013d6750ddfff5b0eba89ed9f8e33eaad352dcc873a052a3624e89c4a73386` | `de0fd5e671137e65deb8dbe53d0eb6f02d48b62a660b8b5494221f40e4a0fa27` |
| 3 | `6928c77191ced8420cf7e4776bece090d80781db38d4cd49072c342466d060c0` | `3445de76f43ffc16a46c2fb2efd075dcb9e2fb4d6fa393b9eb61fc3e5fc357ab` | `244ee8233b75394d4a7ea678b6c79d1cb5d5efe53fc5201c7405390c79331f0a` | `67ad403c144e53bf96f3c00aa7ac07c2679552fa1177301fdca74621546ef0b8` |
| 4 | `35238d08438dd74e729ece6b96d86ff7a09dc1fca6a3e81bff05234dff9ba3d6` | `7f8b2a04935d104dcbec0ad65581dbdb850581480e32c307f4643a3f1cdaaf53` | `8d185f9f17427223663f60560ce0f143e47a45fbe10eea394b7fdd90592bd903` | `5c78bd7af0110ecb797a2a004e1518bbac2232a7dfc7dc1e0842a411f9c03c10` |
| 5 | `1acc4bae562fa4fb4a7b4d84d975c527f157cf0b33245052500dabc515b58a19` | `6c4cb0393edac3e502f1dbde11ee5540de8609a06c59918f72849d7dc8552883` | `2ead22065d8c0ac71e79b312864adb98b45e679d4ddd3b0501f67fbd2a7b250e` | `0cc1b456e096358db8197ad7744a0f4521ce2b772376a850569cb26efcf6bc0f` |
| 6 | `1803181af61b96464a2de719c67a1881dcb0d24ef18f26e3d658a8871107d8fb` | `4b37c33ee7b4901207d4483c4ad0872c50bb03afa518881b97c0c140d186c4c2` | `8bbfe7e172271682fc01ea4f9e7140ea168906e09d1150e9c8266a10c796a4d6` | `0d2fd6e04cf6925542484bf9389854411140eef453e659d2592883d0368f8c02` |

The output root has a raw-file `SHA256SUMS` covering every file except itself. The final manifest is `data/eval/20261227/shooting-oof/oof_manifest.json` (raw SHA-256 `c4cf890572f3625f55690988fb7bc6d7f2bf309103d45015db049a8f028b4d13`).

## Limitations and non-claims

- Retrospective diagnostic only; no activation and no authoritative claim.
- v2-diagnostic-full has no inputProvenance; the corrected A09b fold runner fails closed.
- Outcome revisions known_from availability is not present; training/calibration use conservative targetDate caps on final outcomes.
- 13,456 of 35,084 played outcomes have disciplineVerified=false; legacy shooting APIs include them and the flag is preserved per case.
- HGB hyperparameters are frozen defaults; no outcome-based tuning was performed.
- Role strata in this dataset are limited; role-shrunk dispersion falls back to pooled values where groups are absent or sparse.
- Prediction head metrics condition on realized minutes/attempts for grading only; they are not whole-line forecast scores.
- If draws are present they consume a sibling retrospective minutes OOF exposure artifact, which is itself non-authoritative diagnostic evidence.
- The separate reserved_diagnostic block covers 2026-12-01..2026-12-15 and is an already-inspected development diagnostic, not a clean holdout; it is kept out of folds 1-6.
- The diagnostic block artifact is a legacy non-fold shooting artifact (part2-task5-shooting-artifact-2) with additive diagnostic payload/sidecar labels because the shared fold-artifact contract only permits rolling folds 1-6; the shared non-fold loader defaults its evidence_kind attribute to unspecified_not_claimed_real, so consumers must read blockType/sourceVersions/payload/run_diagnostic.json for the retrospective-diagnostic label.
- No released whole-line comparator or confirmation/holdout evidence is present.

## Source-manifest facts

- dataset files: `{"cases.jsonl.gz": {"bytes": 26201374, "path": "/home/aether/Documents/fantasy/fantasy-projections/data/eval/20261227/v2-diagnostic-full/cases.jsonl.gz", "sha256": "36677d821dadb8eee59cb28f640b41f1d78ba2e5c116cbd7008aa0ee0d63a7f6"}, "features.npz": {"bytes": 58125643, "path": "/home/aether/Documents/fantasy/fantasy-projections/data/eval/20261227/v2-diagnostic-full/features.npz", "sha256": "3343a1d029e687d52f91e76e0db873b7ffa2d250d0052b9e046b1767925ef16d"}, "manifest.json": {"bytes": 49541, "path": "/home/aether/Documents/fantasy/fantasy-projections/data/eval/20261227/v2-diagnostic-full/manifest.json", "sha256": "3c5cc071c5e38d51290036be7872b47c962f1bae3257e01891012f1108b6d580"}, "outcomes.jsonl.gz": {"bytes": 4178945, "path": "/home/aether/Documents/fantasy/fantasy-projections/data/eval/20261227/v2-diagnostic-full/outcomes.jsonl.gz", "sha256": "18520e26af67d4391adc5da643d8b87ecc9beff2bf118e6f2843547779c54324"}}`
- database: `{"access": "sqlite URI mode=ro plus PRAGMA query_only=ON; no writes", "counts": {"appearance_revisions": 70010, "appearances": 42546, "closing_evidence": 0, "lock_in_decisions": 0, "opportunity_features": 0, "player_advanced_features": 0, "role_events": 0, "schedule_revisions": 0, "scorecard_records": 0, "snapshots": 10, "team_advanced_features": 0, "team_game_availability": 0, "team_game_revisions": 0, "team_games": 3224}, "exists": true, "path": "/home/aether/Documents/fantasy/fantasy-projections/data/player-projections.sqlite3", "readOnlyQueryOk": true, "sha256After": "3b8ae1819d50515bc90b14da9da36d4eda9c64871c50eab850010fc5bb916693", "sha256Before": "3b8ae1819d50515bc90b14da9da36d4eda9c64871c50eab850010fc5bb916693", "sqliteVersion": "3.55.0", "unchanged": true}`

