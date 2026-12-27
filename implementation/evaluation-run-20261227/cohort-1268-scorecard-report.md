# Cohort 1,268 scorecard: task7 real-head candidate vs released comparator

**Classification:** retrospective paired diagnostic scorecard only. The comparator is `non_authoritative_uncalibrated_diagnostic` for all 1,268 cases; the candidate is an inactive development export. No release-gate pass, activation or default-model change is claimed.

## Executive summary

- Intersection: **1,268 / 1,268** canonical caseIds; both exports have 1,268 unique outcomes, 1,268 verified played cases and 7 ISO weeks (2026-W43, 2026-W44, 2026-W45, 2026-W46, 2026-W47, 2026-W48, 2026-W49).
- CRPS: candidate **3.268032049** vs comparator **3.266629486**; paired candidate-minus-comparator difference **0.001402563**.
- Week-block bootstrap (7 blocks, 2,000 replicates, seed 20261220): observed **0.001402563**, 95% interval **[-0.052785628, 0.053907373]**, upper endpoint **0.053907373**.
- Crude development-gate verdict: **FAIL** (primary fail; secondary fail). Failed primary checks: minWeeks, crpsImprovementAtLeast1pct, bootstrapWeekBlockCrpsUpper95BelowZero; failed secondary checks: pinballRelativeDeteriorationAtMostTolerance, perThresholdStrictBrierDeterioration, lockInOddsMeanCalibrationErrorDeterioration.
- External blockers: only 7 of 8 required development weeks; comparator is not a verified production reference; confirmation and untouched holdout are pending; verified prospective weekly Lock-In evidence is absent.

## Exact command

```bash
cd /home/aether/Documents/fantasy/fantasy-projections && PYTHONDONTWRITEBYTECODE=1 fantasy_projections/.venv/bin/python implementation/scripts/eval_cohort_1268_vs_comparator.py
```

All hash/manifest verification, metric computation, bootstrap, rescoring and gate checks are performed inside this command. The script does not open the main database and writes only the scorecard directory and this report.

Script SHA256: `4318b8ba3d14bfa549196723f91b97acf04bda060bdc12a7e309a4d7027ec94c`. Python `3.14.10`; numpy `2.5.5`; PYTHONDONTWRITEBYTECODE=`1`.

## Inputs and hash verification

| Role | Path | SHA256 | Pinned match |
|---|---|---|---|
| task7_candidate_score_draws_and_box_lines | implementation/artifacts/part2/task7-real-heads/predictions.npz | cfeef074f2189a09ad0172028dbff3b2137ce0b571fe9dd0985b5fcb70ea86ac | PASS |
| task7_candidate_cases | implementation/artifacts/part2/task7-real-heads/cases.jsonl.gz | 9389b27323568365dadd6c806c964bab6a68a004a00eebd61f35c3447208170e | PASS |
| task7_candidate_predictions_manifest | implementation/artifacts/part2/task7-real-heads/predictions_manifest.json | b84715c6eba2962c25a224e5eae98ed893a60619fab5b8bc3626f095f4b45e09 | PASS |
| task7_candidate_sha256sums | implementation/artifacts/part2/task7-real-heads/SHA256SUMS | 91f5b6cd28626b25d9e0f87780d1461d15f46125c5e260ea5953330a9814eea3 | PASS |
| task7_stored_evaluation_summary | implementation/artifacts/part2/task7-real-heads/evaluation/evaluation_summary.json | 2f31fae92ada638563025d7752f19b62a02f62d3e3e7d43bdbae05ca94b3bd69 | PASS |
| task7_stored_evaluation_sha256sums | implementation/artifacts/part2/task7-real-heads/evaluation/SHA256SUMS | 7cb806c06ad75a6a609a2af0b5676e63581f5a5fdd1c6e0458f9f37935739722 | PASS |
| comparator_cases | data/eval/20261227/released-comparator/cases.jsonl.gz | 13b42b38c9a28f3f5d877cac75f417839214115d2d8c78009a47bdede1748f0f | PASS |
| comparator_score_draws_lines_and_actuals | data/eval/20261227/released-comparator/comparator_arrays.npz | 0ca093cc13556569589be23fdd9a2090fa9cc2ae470a51a0cae830509ba8a304 | PASS |
| comparator_manifest | data/eval/20261227/released-comparator/comparator_manifest.json | cad0d440b091511ac15cb64adfe21bb39c5674d23b49f0d34377cd2ed1d28bf5 | PASS |
| comparator_stored_summary_metrics | data/eval/20261227/released-comparator/summary_metrics.json | 8d91be61682da918b25a585a705e8918d996b7f0c8ab2efdadfc8e6ab9c9048c | PASS |
| comparator_sha256sums | data/eval/20261227/released-comparator/SHA256SUMS | 24eaf2d2d05df46eade77b78965af3469a2384dc914431c24c9541cf1df2c10d | PASS |
| comparator_provider_describe | data/eval/20261227/released-comparator/provider_describe.json | cf2cd60e69655f1b092d2f34b9c26c8c5d2a4ff9420e82a7e22cc900a19da29d | PASS |
| comparator_source_fit_manifest | data/eval/20261227/released-comparator/provider_source_fit_manifest.json | ea4289b6de3654d6683eb07f586e5e749913f3a95f175f3a2909124680846629 | PASS |
| comparator_progress | data/eval/20261227/released-comparator/progress.json | 5653b1b16aa603c7502e5eca36246026579e64070d09d415c224f1625bd267b3 | PASS |

Every entry in the three delivered `SHA256SUMS` files also matched; both manifests' internal file-hash maps matched; the comparator `manifestChecksum` recomputed to `9684fb74b34fd94aec0c003db55eb3399cafb43f6167b79dffb192dcece49150` and matched the declared value; caseSet, seedManifest, scoringWeights and thresholds SHA256 values recomputed and matched. Canonical primary scoring weights and scoring version `37f110a6426b573b` match both exports and the frozen threshold grid [10.6, 16.5, 19.95, 22.35].

## Cohort and coverage

| Fact | Value |
|---|---|
| Task7 cases | 1,268 |
| Comparator cases | 1,268 |
| Exact canonical caseId intersection | 1,268 |
| Task7-only / comparator-only | 0 / 0 |
| Distinct outcomes (both) | 1,268 |
| Distinct players | 435 |
| Target dates | 14 |
| ISO weeks | 7 |
| Week blocks and counts | 2026-W43: 163, 2026-W44: 253, 2026-W45: 152, 2026-W46: 200, 2026-W47: 200, 2026-W48: 200, 2026-W49: 100 |
| Verified played cases | 1,268 |
| Task7 status | usable 1,268 |
| Comparator status | usable 3; fallback 1,265; excluded 0; unavailable 0 |
| Comparator classification | non_authoritative_uncalibrated_diagnostic 1,268 |
| Scoring exclusions | 0 (all 1,268 have finite draws and actuals) |

Task7 upstream cohort-selection exclusions (not scoring exclusions): `{"coverage_unusable_for_played_modeling": 20, "non_lead_offset_origin": 5478, "not_played_or_missing_outcome": 594}`. Comparator fallback reasons: `{"DISCIPLINE_PARTIALLY_VERIFIED": 1251, "GAME_TOTALS_FALLBACK": 14}`.

**Case weights.** Both exports carry uniform `caseWeight = 1/3` (weightSum `422.666667`). In the selected cohort each outcome appears once (the lead-offset-1 origin), so the selected-origin weight sum per outcome is 1/3, not 1; this is consistent with the task7 three-origin allocation and the selection. Because all selected weights are equal, all reported weighted means and block-bootstrap ratios equal their unweighted counterparts. Weights matched between candidate and comparator and were used consistently.

## Paired score metrics

| Metric | Candidate | Comparator | Paired diff (cand - comp) |
|---|---|---|---|
| CRPS | 3.268032049 | 3.266629486 | 0.001402563 |
| Median MAE | 4.587717 | 4.511002 | 0.076715 |
| Pinball 0.10 | 3.730555 | 3.097606 | 0.632949 |
| Pinball 0.50 | 3.193222 | 2.889723 | 0.303499 |
| Pinball 0.90 | 2.655889 | 2.681840 | -0.025951 |
| Coverage 50 | 0.459779 | 0.383281 | 0.076498 |
| Coverage 80 | 0.745268 | 0.660095 | 0.085174 |
| Width 50 | 7.561297 | 5.973354 | 1.587944 |
| Width 80 | 14.150572 | 11.332173 | 2.818399 |
| Strict-threshold Brier | 0.109131 | 0.108262 | 0.000869 |
| Strict Brier @ 10.6 | 0.172332 | 0.174913 | -0.002581 |
| Strict Brier @ 16.5 | 0.115512 | 0.110773 | 0.004739 |
| Strict Brier @ 19.95 | 0.085891 | 0.084077 | 0.001814 |
| Strict Brier @ 22.35 | 0.062790 | 0.063285 | -0.000495 |

### Reliability / Lock-In threshold calibration

Beat probability is P(FPTS > threshold) using the strict rule (ties do not beat). Calibration error is |mean predicted beat probability - observed strict beat rate|.

| Threshold | Cand P(beat) | Comp P(beat) | Observed beat rate | Cand calib err | Comp calib err | Cand Brier | Comp Brier |
|---|---|---|---|---|---|---|---|
| 10.6 | 0.540554 | 0.487074 | 0.463722 | 0.076831 | 0.023351 | 0.172332 | 0.174913 |
| 16.5 | 0.267993 | 0.232938 | 0.238170 | 0.029823 | 0.005232 | 0.115512 | 0.110773 |
| 19.95 | 0.163202 | 0.140127 | 0.141167 | 0.022035 | 0.001040 | 0.085891 | 0.084077 |
| 22.35 | 0.111726 | 0.095007 | 0.097003 | 0.014723 | 0.001996 | 0.062790 | 0.063285 |

Lock-In mean Brier: candidate `0.109131281`, comparator `0.108262061`, deterioration `0.000869220`. Mean calibration error: candidate `0.035853090`, comparator `0.007904919`, deterioration `0.027948171`.

Score draws support Lock-In threshold probabilities/calibration for all four thresholds. The frozen weekly Lock-In requirement separately requires independently verified contemporaneous prospective saved decisions; those were not provided and cannot be built from this development cohort.

## Paired differences and bootstrap

- CRPS difference (candidate minus comparator): **0.001402563**; relative CRPS improvement (comparator-based): **-0.000429361** (**-0.043%**), i.e. a **0.043%** deterioration. Gate requires improvement >= 1.000%.
- Week-block bootstrap CRPS difference: observed **0.001402563**, bootstrap mean `0.000182205`, 95% interval **[-0.052785628, 0.053907373]**, upper endpoint **0.053907373** (required < 0). Blocks=7, replicates=2,000, seed=20261220; two runs were identical.
- Strict-threshold Brier deterioration: **0.000869220** (limit <= 0.001). Per-threshold maximum deterioration: **0.004738916** at threshold 16.5 (secondary limit <= 0.002).
- Coverage error (absolute error vs nominal): 50 -> deterioration **-0.076498423**; 80 -> **-0.085173502** (limit <= 0.02 each; negative means improvement relative to comparator).
- Median MAE: candidate `4.587717`, comparator `4.511002`, deterioration **0.076715** (secondary limit <= 0.10).
- Pinball: lower10 diff `0.632949`, median diff `0.303499`, upper90 diff `-0.025951`; mean pinball candidate `3.193222` vs comparator `2.889723`, relative deterioration **0.105027** (secondary limit <= 0.005).
- Widths: width50 diff `1.587944`; width80 diff `2.818399`.

## Frozen development-gate audit (candidate vs comparator)

Policy `part2-task8-release-gate-policy-b05-1`, criteria SHA256 `8a99172c7c95415f05f0dcbc16fd75b6305394b1ec0ece992adc63664c451e7e`. Block: development; comparison: candidate minus released comparator. The primary gate is **FAIL** and the secondary gate is **FAIL**; the combined development launch gate is **FAIL**. This is a crude development-block audit only; the frozen activation rule also requires confirmation, untouched holdout and verified prospective weekly Lock-In evidence, none of which is satisfied.

### Primary checks

| Check | Result | Observed | Required |
|---|---|---|---|
| minDistinctOutcomes | PASS | 1268.000000000 | 500 |
| minWeeks | FAIL | 7.000000000 | 8 |
| crpsImprovementAtLeast1pct | FAIL | -0.000429361 | 0.01 |
| strictBrierDeteriorationAtMost0.001 | PASS | 0.000869220 | 0.001 |
| coverage50ErrorDeteriorationAtMost0.02 | PASS | -0.076498423 | 0.02 |
| coverage80ErrorDeteriorationAtMost0.02 | PASS | -0.085173502 | 0.02 |
| bootstrapWeekBlockCrpsUpper95BelowZero | FAIL | 0.053907373 | < 0 |

### Secondary checks

| Check | Result | Observed | Maximum |
|---|---|---|---|
| medianMaeDeteriorationAtMostTolerance | PASS | 0.076715300 | 0.1 |
| pinballRelativeDeteriorationAtMostTolerance | FAIL | 0.105027149 | 0.005 |
| perThresholdStrictBrierDeterioration | FAIL | 0.004738916 | 0.002 |
| lockInOddsBrierDeterioration | PASS | 0.000869220 | 0.001 |
| lockInOddsMeanCalibrationErrorDeterioration | FAIL | 0.027948171 | 0.01 |

### Subgroup reporting and claim minima

Claim minimums: 50 distinct outcomes and 4 weeks per subgroup. Subgroups below the minimum are descriptive only; the frozen primary gate requires subgroup reporting, not a subgroup CRPS pass threshold.

| Field | Group | Cases | Outcomes | Weeks | Claim eligible | CRPS diff (cand - comp) | Relative CRPS improvement |
|---|---|---|---|---|---|---|---|
| roleBucket | starter | 1268 | 1268 | 7 | PASS | 0.001402563 | -0.000429361 |
| historyBucket | developing_5_19 | 125 | 125 | 7 | PASS | -0.053684941 | 0.015934418 |
| historyBucket | established_20_plus | 1098 | 1098 | 7 | PASS | 0.025793760 | -0.007894240 |
| historyBucket | sparse_1_4 | 45 | 45 | 6 | FAIL | -0.440721788 | 0.148753591 |
| leadBucket | lead_0_48h | 1268 | 1268 | 7 | PASS | 0.001402563 | -0.000429361 |

Worst claim-eligible subgroup: `historyBucket=established_20_plus` (CRPS difference `0.025793760`; 1098 outcomes, 7 weeks).
Claim-ineligible subgroup(s): `historyBucket=sparse_1_4` (45 outcomes, 6 weeks).

### Blockers

- `primary:minWeeks`
- `primary:crpsImprovementAtLeast1pct`
- `primary:bootstrapWeekBlockCrpsUpper95BelowZero`
- `secondary:pinballRelativeDeteriorationAtMostTolerance`
- `secondary:perThresholdStrictBrierDeterioration`
- `secondary:lockInOddsMeanCalibrationErrorDeterioration`
- `comparator:non_authoritative_uncalibrated_diagnostic`
- `evidence:development_only_7_iso_weeks`
- `evidence:confirmation_and_untouched_holdout_pending`
- `evidence:verified_prospective_saved_weekly_lock_in_absent`
- `subgroup:claim_minimum_unmet_for_historyBucket=sparse_1_4`
- `policy:no_release_gate_pass_or_activation_claim`

## Validation performed

- **Hash/manifest validation:** all pinned input hashes matched; all three `SHA256SUMS` files verified; manifest file maps and comparator `manifestChecksum`/derived hashes recomputed and matched.
- **Identity/shape alignment:** 1,268 exact canonical caseId matches; every task7 row mapped to one comparator row (and `rowTask7RowIndex` agreed); both score arrays are `(1268, 320)`, all finite; all 1,268 actuals finite and identical between comparator arrays and cases; case weights, seeds and ISO weeks matched.
- **Score-draw/box coherence:** task7 `scoreDraws` exactly equal rescored coherent box lines (405760/405760 draws, max abs diff `0.0`); comparator `scoreDraws` exactly equal rescored complete lines (405760/405760 draws, max abs diff `0.0`).
- **Strict ties:** actual ties at thresholds `{"10.6": 3, "16.5": 1, "19.95": 1, "22.35": 1}`; synthetic probe shows strict P(beat)=0.333333 vs non-strict 1.000000, confirming the `FPTS > threshold` rule.
- **Metric reproduction:** candidate recomputation matches stored task7 candidate metrics (max abs diff `8.881784197001252e-15`); comparator recomputation matches stored comparator summary metrics (max abs diff `8.881784197001252e-15`).
- **Bootstrap determinism:** two independent runs with seed 20261220 produced identical results; observed CRPS difference `0.001402563` equals the paired weighted difference `0.001402563`.
- **Evidence labelling:** candidate is `real` but `inactive_experimental` with `defaultForecastChanged=false`; comparator is all `non_authoritative_uncalibrated_diagnostic` with `notReleaseGateEvidence=true`, `noActivationClaim=true` and no verified production reference. No output claims a release-gate pass or activation.

## Stored task7 reference context (different baseline)

The existing task7 evaluation summary's gate was measured against the recent-empirical baseline, not the released comparator. It is context only. In that stored gate: primary `False` (failed checks: minWeeks); secondary `False` (failed checks: lockInOddsMeanCalibrationErrorDeterioration, pinballRelativeDeteriorationAtMostTolerance); activation `experimental_inactive_development_only_pending_untouched_blocks`, activationAllowed=`False`. This comparator audit is the requested result and is not interchangeable with that reference.

## Limitations and non-claims

- Retrospective diagnostic only; not release-gate, activation or model-winner evidence.
- The comparator is classified non_authoritative_uncalibrated_diagnostic (all 1,268 cases); its provider class advertises production capabilities but no verified production reference is available.
- Development cohort covers only 7 ISO weeks, below the frozen 8-week development minimum; confirmation (2026-12-16..2027-01-31) and untouched holdout (2027-02-01..2027-03-31) remain pending.
- The selected cohort contains one origin per outcome with uniform 1/3 case weight (selected-origin weight sum 1/3 per outcome); all weighted metrics are equal to their unweighted counterparts.
- Score-draw Lock-In threshold calibration is computable, but the frozen weekly Lock-In requirement calls for independently verified contemporaneous prospective saved decisions, which were not provided.
- Comparator coverage is mostly fallback (1,265/1,268); its calibration and context are uncalibrated historical fallbacks.
- Subgroup historyBucket=sparse_1_4 has 45 distinct outcomes, below the 50-outcome subgroup claim minimum; it is descriptive only.
- Stored task7 reference-gate results used the recent-empirical baseline and are not a substitute for this comparator audit.

## Outputs and hashes

- Scorecard: `data/eval/20261227/cohort-1268-scorecard/scorecard.json`
- Report: `implementation/evaluation-run-20261227/cohort-1268-scorecard-report.md`
- Output checksum file: `data/eval/20261227/cohort-1268-scorecard/SHA256SUMS`

- `scorecard.json` SHA256: `3d94fe8c55b6f7f59cbf64f28a59113d754b1460ce2ff7df181d473d58f43d5a` (51942 bytes)

