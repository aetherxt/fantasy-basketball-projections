# Cohort 1,268 arms vs released comparator — retrospective diagnostic

**Status: DIAGNOSTIC / NON-AUTHORITATIVE.** The released comparator is `non_authoritative_uncalibrated_diagnostic` for all 1,268 cases; it is not a verified production reference. This comparison makes no activation, release-gate, or production-model claim. The 1,268-case task7 cohort has 7 ISO weeks, below the frozen development gate minimum of 8 weeks.

## Exact command

```bash
cd /home/aether/Documents/fantasy/fantasy-projections
PYTHONDONTWRITEBYTECODE=1 fantasy_projections/.venv/bin/python \
  implementation/scripts/eval_cohort_1268_arms_v2.py
```

Run completed `2026-12-27T18:10:32.129123+00:00`; wall time **139.925s**.

## Cohort and scope

- Task7/comparator exact caseId intersection: **1,268** cases, **1,268** outcomes, **7** ISO weeks, **435** players.
- Authoritative primary-score cases: **786**; provisional-unverified-discipline cases: **482**.
- Direct artifact contains **786** of the 1,268 cohort cases (canonical eligible only). Forest, recent, and composed contain all 1,268 rows; only the authoritative subset is primary-score eligible for those arms as well.
- All 1,268 selected cases carry uniform `caseWeight = 1/3`; the cohort has one selected origin per outcome, so the selected-origin per-outcome weight sum is 1/3. Weights are used consistently in all weighted means and bootstrap ratios; because they are uniform, weighted means equal unweighted means.
- Frozen weights used (from scorecard folds 1-4 fits): base score mixture `{"direct": 0.7146371842869518, "forest": 0.21888674290046467, "recent": 0.06647607281258344}`; extended score mixture `{"composed": 0.3892523256848343, "direct": 0.43096811210011515, "forest": 0.14314790925872772, "recent": 0.03663165295632291}`; box line mixture `{"composed": 0.6316704273300936, "forest": 0.36832957266990635}`.
- `full_1268` uses the comparator primary export actuals for all 1,268 cases (including the 482 provisional-unverified-discipline cases) and is therefore a comparator-primary diagnostic scope. `common_authoritative_786` uses only the 786 cases that pass the shared authoritative primary classifier and is the apples-to-apples all-arm scope.

## Scope: full_1268

Cases: **1,268**; outcomes: **1,268**; ISO weeks: **7**; weight sum: **422.666667**.

| Arm | Cases | Outcomes | Weeks | CRPS | Median MAE | Pinball mean | Cov50/80 | Width50/80 | Strict Brier mean |
|---|---:|---:|---:|---:|---:|---:|---|---|---:|
| released_comparator | 1,268 | 1,268 | 7 | 3.266629 | 4.511002 | 2.889723 | 0.3833/0.6601 | 5.9734/11.3322 | 0.108262 |
| forest | 1,268 | 1,268 | 7 | 3.301685 | 4.661987 | 3.343227 | 0.4913/0.7989 | 8.0882/15.2814 | 0.110929 |
| recent | 1,268 | 1,268 | 7 | 3.834208 | 5.362106 | 3.420262 | 0.4069/0.6822 | 7.5499/14.1299 | 0.128259 |
| composed | 1,268 | 1,268 | 7 | 3.272706 | 4.609286 | 3.124120 | 0.4456/0.7200 | 7.2567/13.5286 | 0.108535 |
| box_line_mixture_forest_composed | 1,268 | 1,268 | 7 | 3.245936 | 4.569696 | 3.204823 | 0.4685/0.7595 | 7.5790/14.2664 | 0.107988 |

### Paired CRPS differences vs released comparator

Week-block bootstrap: **2,000** replicates, seed **20261220**, ISO-week blocks, 95% percentile interval.

| Arm | CRPS diff (arm - comparator) | 95% CI | CI upper | Relative improvement | Primary gate | Secondary gate |
|---|---:|---|---:|---:|---|---|
| box_line_mixture_forest_composed | -0.020693 | [-0.059691, 0.014360] | 0.014360 | 0.006335 | FAIL | FAIL |
| composed | 0.006077 | [-0.039307, 0.048191] | 0.048191 | -0.001860 | FAIL | FAIL |
| forest | 0.035056 | [-0.007154, 0.075766] | 0.075766 | -0.010731 | FAIL | FAIL |
| recent | 0.567578 | [0.391332, 0.722816] | 0.722816 | -0.173750 | FAIL | FAIL |

- Closest arm by CRPS point difference: **box_line_mixture_forest_composed**.
- Arms with CRPS point difference below zero: `['box_line_mixture_forest_composed']`.
- Arms whose 95% CRPS interval upper endpoint is below zero: `[]`.
- Unavailable on this scope: `direct` (arm absent for 482 of 1,268 cases); `base_3arm_score_mixture` (required component(s) unavailable on this scope: direct); `extended_4arm_score_mixture` (required component(s) unavailable on this scope: direct).

## Scope: common_authoritative_786

Cases: **786**; outcomes: **786**; ISO weeks: **7**; weight sum: **262.000000**.

| Arm | Cases | Outcomes | Weeks | CRPS | Median MAE | Pinball mean | Cov50/80 | Width50/80 | Strict Brier mean |
|---|---:|---:|---:|---:|---:|---:|---|---|---:|
| released_comparator | 786 | 786 | 7 | 3.344511 | 4.585719 | 2.928572 | 0.3830/0.6603 | 5.9674/11.3388 | 0.114205 |
| direct | 786 | 786 | 7 | 3.376087 | 4.702385 | 3.476305 | 0.5318/0.8232 | 9.0621/16.4252 | 0.117607 |
| forest | 786 | 786 | 7 | 3.350040 | 4.700859 | 3.368204 | 0.4987/0.8028 | 8.0850/15.2755 | 0.116137 |
| recent | 786 | 786 | 7 | 3.950472 | 5.474650 | 3.468104 | 0.4097/0.6883 | 7.4792/14.0855 | 0.134692 |
| composed | 786 | 786 | 7 | 3.342381 | 4.679167 | 3.157167 | 0.4453/0.7214 | 7.2436/13.5039 | 0.114386 |
| base_3arm_score_mixture | 786 | 786 | 7 | 3.344957 | 4.678544 | 3.452098 | 0.5344/0.8257 | 8.8696/16.3557 | 0.116057 |
| extended_4arm_score_mixture | 786 | 786 | 7 | 3.319669 | 4.651202 | 3.336305 | 0.5000/0.7875 | 8.1780/15.3092 | 0.114486 |
| box_line_mixture_forest_composed | 786 | 786 | 7 | 3.308397 | 4.631495 | 3.234898 | 0.4733/0.7634 | 7.5663/14.2438 | 0.113647 |

### Paired CRPS differences vs released comparator

Week-block bootstrap: **2,000** replicates, seed **20261220**, ISO-week blocks, 95% percentile interval.

| Arm | CRPS diff (arm - comparator) | 95% CI | CI upper | Relative improvement | Primary gate | Secondary gate |
|---|---:|---|---:|---:|---|---|
| box_line_mixture_forest_composed | -0.036114 | [-0.133192, 0.049844] | 0.049844 | 0.010798 | FAIL | FAIL |
| extended_4arm_score_mixture | -0.024843 | [-0.131164, 0.063490] | 0.063490 | 0.007428 | FAIL | FAIL |
| composed | -0.002130 | [-0.119496, 0.107597] | 0.107597 | 0.000637 | FAIL | FAIL |
| base_3arm_score_mixture | 0.000446 | [-0.099990, 0.084655] | 0.084655 | -0.000133 | FAIL | FAIL |
| forest | 0.005528 | [-0.068667, 0.059225] | 0.059225 | -0.001653 | FAIL | FAIL |
| direct | 0.031575 | [-0.077746, 0.125140] | 0.125140 | -0.009441 | FAIL | FAIL |
| recent | 0.605961 | [0.395211, 0.767748] | 0.767748 | -0.181181 | FAIL | FAIL |

- Closest arm by CRPS point difference: **box_line_mixture_forest_composed**.
- Arms with CRPS point difference below zero: `['box_line_mixture_forest_composed', 'extended_4arm_score_mixture', 'composed']`.
- Arms whose 95% CRPS interval upper endpoint is below zero: `[]`.

## Crude frozen development-gate audit

Policy `part2-task8-release-gate-policy-b05-1`; criteria SHA-256 `8a99172c7c95415f05f0dcbc16fd75b6305394b1ec0ece992adc63664c451e7e`. The comparator is non-authoritative and the cohort has only 7 ISO weeks, so no arm can pass the frozen development gate regardless of its CRPS comparison. The audit below is a crude developmental diagnostic, not a release decision.

| Scope | Arm | Primary | Secondary | Failed primary checks | Failed secondary checks |
|---|---|---|---|---|---|
| full_1268 | forest | FAIL | FAIL | `minWeeks, crpsImprovementAtLeast1pct, strictBrierDeteriorationAtMost0.001, bootstrapWeekBlockCrpsUpper95BelowZero` | `medianMaeDeteriorationAtMostTolerance, pinballRelativeDeteriorationAtMostTolerance, perThresholdStrictBrierDeterioration, lockInOddsBrierDeterioration, lockInOddsMeanCalibrationErrorDeterioration` |
| full_1268 | recent | FAIL | FAIL | `minWeeks, crpsImprovementAtLeast1pct, strictBrierDeteriorationAtMost0.001, bootstrapWeekBlockCrpsUpper95BelowZero` | `medianMaeDeteriorationAtMostTolerance, pinballRelativeDeteriorationAtMostTolerance, perThresholdStrictBrierDeterioration, lockInOddsBrierDeterioration, lockInOddsMeanCalibrationErrorDeterioration` |
| full_1268 | composed | FAIL | FAIL | `minWeeks, crpsImprovementAtLeast1pct, bootstrapWeekBlockCrpsUpper95BelowZero` | `pinballRelativeDeteriorationAtMostTolerance, perThresholdStrictBrierDeterioration, lockInOddsMeanCalibrationErrorDeterioration` |
| full_1268 | box_line_mixture_forest_composed | FAIL | FAIL | `minWeeks, crpsImprovementAtLeast1pct, bootstrapWeekBlockCrpsUpper95BelowZero` | `pinballRelativeDeteriorationAtMostTolerance, perThresholdStrictBrierDeterioration, lockInOddsMeanCalibrationErrorDeterioration` |
| common_authoritative_786 | direct | FAIL | FAIL | `minWeeks, crpsImprovementAtLeast1pct, strictBrierDeteriorationAtMost0.001, bootstrapWeekBlockCrpsUpper95BelowZero` | `medianMaeDeteriorationAtMostTolerance, pinballRelativeDeteriorationAtMostTolerance, perThresholdStrictBrierDeterioration, lockInOddsBrierDeterioration, lockInOddsMeanCalibrationErrorDeterioration` |
| common_authoritative_786 | forest | FAIL | FAIL | `minWeeks, crpsImprovementAtLeast1pct, strictBrierDeteriorationAtMost0.001, bootstrapWeekBlockCrpsUpper95BelowZero` | `medianMaeDeteriorationAtMostTolerance, pinballRelativeDeteriorationAtMostTolerance, perThresholdStrictBrierDeterioration, lockInOddsBrierDeterioration, lockInOddsMeanCalibrationErrorDeterioration` |
| common_authoritative_786 | recent | FAIL | FAIL | `minWeeks, crpsImprovementAtLeast1pct, strictBrierDeteriorationAtMost0.001, bootstrapWeekBlockCrpsUpper95BelowZero` | `medianMaeDeteriorationAtMostTolerance, pinballRelativeDeteriorationAtMostTolerance, perThresholdStrictBrierDeterioration, lockInOddsBrierDeterioration, lockInOddsMeanCalibrationErrorDeterioration` |
| common_authoritative_786 | composed | FAIL | FAIL | `minWeeks, crpsImprovementAtLeast1pct, bootstrapWeekBlockCrpsUpper95BelowZero` | `pinballRelativeDeteriorationAtMostTolerance, perThresholdStrictBrierDeterioration, lockInOddsMeanCalibrationErrorDeterioration` |
| common_authoritative_786 | base_3arm_score_mixture | FAIL | FAIL | `minWeeks, crpsImprovementAtLeast1pct, strictBrierDeteriorationAtMost0.001, bootstrapWeekBlockCrpsUpper95BelowZero` | `pinballRelativeDeteriorationAtMostTolerance, perThresholdStrictBrierDeterioration, lockInOddsBrierDeterioration, lockInOddsMeanCalibrationErrorDeterioration` |
| common_authoritative_786 | extended_4arm_score_mixture | FAIL | FAIL | `minWeeks, crpsImprovementAtLeast1pct, bootstrapWeekBlockCrpsUpper95BelowZero` | `pinballRelativeDeteriorationAtMostTolerance, perThresholdStrictBrierDeterioration, lockInOddsMeanCalibrationErrorDeterioration` |
| common_authoritative_786 | box_line_mixture_forest_composed | FAIL | FAIL | `minWeeks, bootstrapWeekBlockCrpsUpper95BelowZero` | `pinballRelativeDeteriorationAtMostTolerance, perThresholdStrictBrierDeterioration, lockInOddsMeanCalibrationErrorDeterioration` |

Common external blockers:

- `comparator:non_authoritative_uncalibrated_diagnostic`
- `primary:minWeeks (cohort has 7 ISO weeks; frozen development minimum is 8)`
- `evidence:development_only_7_iso_weeks`
- `evidence:confirmation_and_untouched_holdout_pending`
- `evidence:verified_prospective_saved_weekly_lock_in_absent`
- `policy:no_release_gate_pass_or_activation_claim`

## Validation

```json
{
  "allArmDrawCounts320AndFinite": true,
  "allComparatorDrawCounts320": true,
  "allComparatorDrawsFinite": true,
  "authoritativeComparatorActualsMatchSharedScoring": true,
  "bootstrapDeterministic": true,
  "comparatorAndTask7RowOrderAgree": true,
  "comparatorLabelNonAuthoritative": true,
  "comparatorMetricsMatchStoredSummary": true,
  "componentIdentityAndWeightChecksNoFailures": true,
  "exactCaseIdIntersection1268": true,
  "mixtureWeightSumsOne": true,
  "noCohortOutcomeUsedToFitMixtureWeights": true,
  "provisionalComparatorActualsMatchDiagnosticScoring": true,
  "strictThresholdRule": "FPTS > threshold; ties do not beat",
  "weightsUniformOneThird": true
}
```

## Input hashes

| File | Bytes | SHA-256 |
|---|---:|---|
| comparator/cases.jsonl.gz | 379,915 | `13b42b38c9a28f3f5d877cac75f417839214115d2d8c78009a47bdede1748f0f` |
| comparator/comparator_arrays.npz | 4,492,238 | `0ca093cc13556569589be23fdd9a2090fa9cc2ae470a51a0cae830509ba8a304` |
| comparator/comparator_manifest.json | 418,039 | `cad0d440b091511ac15cb64adfe21bb39c5674d23b49f0d34377cd2ed1d28bf5` |
| comparator/summary_metrics.json | 6,710 | `8d91be61682da918b25a585a705e8918d996b7f0c8ab2efdadfc8e6ab9c9048c` |
| component/composed/predictions.npz | 604,108,886 | `c53418e40747423c475cabe7195c8ec2ecba637e4cd436aade4ce0985cb16c83` |
| component/direct/predictions.npz | 48,042,388 | `97041426e8148dc9dbe57169a42732442305fecaee32bcad3777bc861021129c` |
| component/forest/predictions.npz | 155,092,972 | `c1b07633eb2ffc14dd368c519889fdf6af373b8966e20bcef836280254ccc88c` |
| component/recent/predictions.npz | 34,529,450 | `f1fb250484bf27333fd8c19af4a39c95cabc06b7c75fb1f230bb12690bc540f3` |
| dataset/cases.jsonl.gz | 26,201,374 | `36677d821dadb8eee59cb28f640b41f1d78ba2e5c116cbd7008aa0ee0d63a7f6` |
| dataset/manifest.json | 49,541 | `3c5cc071c5e38d51290036be7872b47c962f1bae3257e01891012f1108b6d580` |
| dataset/outcomes.jsonl.gz | 4,178,945 | `18520e26af67d4391adc5da643d8b87ecc9beff2bf118e6f2843547779c54324` |
| scorecard/box-arms.json | 173,602 | `89e966ea803ed9ea7863d5456113271ea327b6fc5f25ec14038c88e5efb66a7d` |
| scorecard/weights.json | 5,706 | `48ac6c619db4f4f5d2ef4e31da2be049fecd9e83be3bd7fcb3068351f7bac75a` |
| script/eval_cohort_1268_arms_v2.py | 55,112 | `6cdf54f57a459222f6c6e08c9b6dd5528cae539e67a76bfec30f51f5d67bdc46` |
| task7/cases.jsonl.gz | 96,389 | `9389b27323568365dadd6c806c964bab6a68a004a00eebd61f35c3447208170e` |
| task7/predictions.npz | 5,922,755 | `cfeef074f2189a09ad0172028dbff3b2137ce0b571fe9dd0985b5fcb70ea86ac` |

## Limitations

- Retrospective diagnostic only; no activation, deployment, release-gate, or production-model claim.
- The released-comparator export is non-authoritative/uncalibrated diagnostic material, mostly historical fallback (1,265/1,268), not a verified production reference.
- The full 1,268 scope includes 482 provisional-unverified-discipline outcomes and uses comparator primary-export actuals; it is not an authoritative primary-score comparison.
- Direct and the base/extended score mixtures are unavailable for the 482 provisional rows because the direct artifact only contains its 786 canonical-eligible rows. The common authoritative 786 scope is the apples-to-apples all-arm comparison.
- Mixture weights are frozen from the scorecard folds 1-4 fits; no cohort outcomes were used to fit any arm or mixture weight.
- The cohort covers 1,268 outcomes over only 7 ISO weeks; the frozen development gate requires 8 weeks. Confirmation, untouched holdout, and prospectively verified Lock-In evidence are absent.

