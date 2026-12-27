# Common-universe earlier-fold OOF scorecard (v2) — retrospective diagnostic

**Status: DIAGNOSTIC / NON-AUTHORITATIVE.** This scorecard is a retrospective comparison on the `pit-ml-features-2` diagnostic dataset. It is not an issued historical forecast, not activation evidence, and not release-gate evidence. The recent-empirical arm is a diagnostic score reference, NOT the released production model. The mixture is a score-only mixture of score draws and is NOT a coherent-box ensemble. The December block is an already-inspected development diagnostic, not an untouched holdout.

## Exact commands

```bash
cd /home/aether/Documents/fantasy/fantasy-projections
PYTHONDONTWRITEBYTECODE=1 fantasy_projections/.venv/bin/python \
  implementation/scripts/eval_common_scorecard_v2.py
```

Run completed `2026-12-27T17:54:00.081105+00:00`; wall time **82.892s**.

## Inputs and universe

Canonical primary scoring weights come from the dataset manifest and `ml_replay.PRIMARY_WEIGHTS`; outcomes are scored and eligible only through the shared `ml_features.outcome_evidence` / `ml_features.score_outcome` / `grading_evidence.is_authoritative_played` path. Case weights are the dataset `caseWeight` (1/originsPerOutcome).

- Base folds 1-6 common cases: **40,239**; distinct outcomes: **13,493**; ISO weeks: **22**.
- Base diagnostic (2026-12-01..2026-12-15) common cases: **2,890**; distinct outcomes: **966**; ISO weeks: **3**.
- Extended folds 1-4 common cases (direct/forest/recent/composed): **28,189**; distinct outcomes: **9,436**; ISO weeks: **15**.
- Extended folds 5-6 common cases (direct/forest/recent/composed): **12,050**; distinct outcomes: **4,057**; ISO weeks: **7**.
- Extended diagnostic common cases: **2,890**; distinct outcomes: **966**; ISO weeks: **3**.

### Component eligibility counts

Counts are for the base folds 1-6 block (and diagnostic where noted). `requested` is the dataset validation case set; `componentRows` are rows in the component file; `eligibleRows` pass canonical identity, verified-played authoritative scoring, finite 320-draw arrays, and case-weight checks.

| Component | Requested | Component rows | Eligible rows | Canonical eligible | Row statuses |
|---|---:|---:|---:|---:|---|
| direct | 82,749 | 40,239 | 40,239 | 40,728 | `{"eligible": 40239}` |
| forest | 82,749 | 82,749 | 40,728 | 40,728 | `{"eligible": 40728, "provisional_unverified_discipline": 26883, "verified_dnp": 15138}` |
| recent | 82,749 | 82,749 | 40,728 | 40,728 | `{"eligible": 40728, "provisional_unverified_discipline": 26883, "verified_dnp": 15138}` |
| composed (folds 1-4) | 57,702 | 57,702 | 28,449 | 28,449 | `{"eligible": 28449, "provisional_unverified_discipline": 18978, "verified_dnp": 10275}` |

### Requested-case exclusion reasons (base folds 1-6)

| Component | Requested missing from component | Breakdown |
|---|---:|---|
| direct | 42,510 | `{"canonical_eligible_coverage_unusable": 489, "outcome_provisional_unverified_discipline": 26883, "outcome_verified_dnp": 15138}` |
| forest | 0 | `{}` |
| recent | 0 | `{}` |

The direct arm emits only eligible rows (its file has no rows for the 489 canonical-eligible cases whose case coverage is unusable for played modeling), which is why the common intersection is 40,239 rather than 40,728. Forest and recent contain all 82,749 validation rows; their non-scorable rows are provisional/unverified-discipline or verified DNP and are never zero-filled.
For the extended folds 1-4 universe the direct arm likewise omits 260 canonical-eligible coverage-unusable cases, so the four-arm common intersection is 28,189 while composed's canonical eligible count is 28,449.

## Pooled and development folds scoreboard (base universe)

Shown for the base common intersection of direct/forest/recent. `mixture` is the constrained nonnegative score-only mixture fitted on folds 1-4 only; `equal` is an equal-weight reference. Folds 1-4 are in-sample for the mixture; folds 5-6 and the December diagnostic are evaluated with frozen weights. Full per-fold/per-arm metrics and reliability tables are in `metrics.json`.

### base_folds1_6

| Group | Arm | Cases | Outcomes | Weeks | CRPS | Median MAE | Pinball .10/.50/.90 | Cov50/80 | Width50/80 | Brier mean |
|---|---|---:|---:|---:|---:|---:|---|---|---|---:|
| folds1_6 | direct | 40,239 | 13,493 | 22 | 3.208798 | 4.511895 | 3.2728/3.1981/3.1234 | 0.5003/0.7961 | 7.8111/14.6634 | 0.116055 |
| folds1_6 | forest | 40,239 | 13,493 | 22 | 3.238106 | 4.565689 | 3.2399/3.2251/3.2102 | 0.5055/0.8013 | 7.7666/14.6158 | 0.116959 |
| folds1_6 | recent | 40,239 | 13,493 | 22 | 3.614294 | 4.977511 | 3.1815/3.1879/3.1943 | 0.4230/0.6978 | 6.9577/13.0723 | 0.127647 |
| folds1_6 | mixture | 40,239 | 13,493 | 22 | 3.193328 | 4.497361 | 3.2596/3.2033/3.1471 | 0.5068/0.8050 | 7.8197/14.7463 | 0.115361 |
| folds1_6 | equal_weights | 40,239 | 13,493 | 22 | 3.228067 | 4.562590 | 3.2314/3.2037/3.1760 | 0.4988/0.7966 | 7.7105/14.5237 | 0.116166 |
| folds5_6 | direct | 12,050 | 4,057 | 7 | 3.289394 | 4.602171 | 3.9616/3.4344/2.9071 | 0.5440/0.8315 | 9.0391/16.4344 | 0.115597 |
| folds5_6 | forest | 12,050 | 4,057 | 7 | 3.268076 | 4.618967 | 3.6926/3.3231/2.9537 | 0.5033/0.8052 | 8.0409/15.2417 | 0.113501 |
| folds5_6 | recent | 12,050 | 4,057 | 7 | 3.775836 | 5.209780 | 3.9154/3.3765/2.8376 | 0.4083/0.6939 | 7.4266/14.0106 | 0.130496 |
| folds5_6 | mixture | 12,050 | 4,057 | 7 | 3.256126 | 4.569425 | 3.8996/3.4062/2.9127 | 0.5398/0.8330 | 8.8416/16.3293 | 0.113874 |
| folds5_6 | equal_weights | 12,050 | 4,057 | 7 | 3.289141 | 4.657819 | 3.8565/3.3780/2.8995 | 0.5101/0.8110 | 8.4427/15.8087 | 0.114393 |
| folds1_4 | direct | 28,189 | 9,436 | 15 | 3.174346 | 4.473304 | 2.9784/3.0971/3.2158 | 0.4816/0.7809 | 7.2862/13.9064 | 0.116250 |
| folds1_4 | forest | 28,189 | 9,436 | 15 | 3.225294 | 4.542914 | 3.0465/3.1832/3.3198 | 0.5064/0.7996 | 7.6493/14.3483 | 0.118437 |
| folds1_4 | recent | 28,189 | 9,436 | 15 | 3.545240 | 4.878223 | 2.8677/3.1072/3.3468 | 0.4294/0.6995 | 6.7573/12.6712 | 0.126429 |
| folds1_4 | mixture | 28,189 | 9,436 | 15 | 3.166484 | 4.466555 | 2.9859/3.1166/3.2473 | 0.4927/0.7930 | 7.3829/14.0696 | 0.115996 |
| folds1_4 | equal_weights | 28,189 | 9,436 | 15 | 3.201960 | 4.521883 | 2.9642/3.1292/3.2941 | 0.4940/0.7905 | 7.3975/13.9743 | 0.116924 |

#### Per-fold metrics (base_folds1_6)

| Fold | Arm | Cases | Outcomes | Weeks | CRPS | Median MAE | Cov50/80 | Brier mean |
|---|---|---:|---:|---:|---:|---:|---|---:|
| fold1 | direct | 8,411 | 2,807 | 5 | 3.045871 | 4.313423 | 0.4536/0.7319 | 0.111369 |
| fold1 | forest | 8,411 | 2,807 | 5 | 3.084189 | 4.357336 | 0.5161/0.8160 | 0.112820 |
| fold1 | recent | 8,411 | 2,807 | 5 | 3.409294 | 4.682291 | 0.4310/0.6931 | 0.121778 |
| fold1 | mixture | 8,411 | 2,807 | 5 | 3.028244 | 4.297995 | 0.4775/0.7633 | 0.110798 |
| fold1 | equal_weights | 8,411 | 2,807 | 5 | 3.056567 | 4.330980 | 0.4954/0.7820 | 0.111635 |
| fold2 | direct | 6,511 | 2,180 | 5 | 3.145442 | 4.452403 | 0.4947/0.8269 | 0.113895 |
| fold2 | forest | 6,511 | 2,180 | 5 | 3.222468 | 4.555145 | 0.4987/0.7948 | 0.116849 |
| fold2 | recent | 6,511 | 2,180 | 5 | 3.471472 | 4.799996 | 0.4469/0.7183 | 0.121703 |
| fold2 | mixture | 6,511 | 2,180 | 5 | 3.145653 | 4.458857 | 0.5016/0.8255 | 0.113832 |
| fold2 | equal_weights | 6,511 | 2,180 | 5 | 3.182402 | 4.525368 | 0.4981/0.8072 | 0.114502 |
| fold3 | direct | 7,867 | 2,640 | 5 | 3.084954 | 4.336339 | 0.5303/0.8139 | 0.112174 |
| fold3 | forest | 7,867 | 2,640 | 5 | 3.123285 | 4.396291 | 0.5289/0.8180 | 0.114215 |
| fold3 | recent | 7,867 | 2,640 | 5 | 3.499777 | 4.816223 | 0.4332/0.7094 | 0.123636 |
| fold3 | mixture | 7,867 | 2,640 | 5 | 3.076222 | 4.320750 | 0.5327/0.8209 | 0.111889 |
| fold3 | equal_weights | 7,867 | 2,640 | 5 | 3.113889 | 4.386264 | 0.5198/0.8116 | 0.112843 |
| fold4 | direct | 5,400 | 1,809 | 3 | 3.539539 | 4.947071 | 0.4383/0.7537 | 0.132632 |
| fold4 | forest | 5,400 | 1,809 | 3 | 3.597098 | 5.030829 | 0.4680/0.7530 | 0.135254 |
| fold4 | recent | 5,400 | 1,809 | 3 | 3.912168 | 5.368051 | 0.4000/0.6722 | 0.143442 |
| fold4 | mixture | 5,400 | 1,809 | 3 | 3.538421 | 4.950801 | 0.4474/0.7594 | 0.132684 |
| fold4 | equal_weights | 5,400 | 1,809 | 3 | 3.580308 | 5.012606 | 0.4491/0.7530 | 0.134028 |
| fold5 | direct | 2,546 | 882 | 2 | 3.453522 | 4.839022 | 0.5192/0.8209 | 0.121930 |
| fold5 | forest | 2,546 | 882 | 2 | 3.426365 | 4.880263 | 0.4811/0.7875 | 0.120286 |
| fold5 | recent | 2,546 | 882 | 2 | 3.609881 | 5.116280 | 0.4269/0.7203 | 0.128582 |
| fold5 | mixture | 2,546 | 882 | 2 | 3.400754 | 4.793624 | 0.5161/0.8225 | 0.119778 |
| fold5 | equal_weights | 2,546 | 882 | 2 | 3.371407 | 4.795115 | 0.5051/0.7954 | 0.118903 |
| fold6 | direct | 9,504 | 3,175 | 6 | 3.245426 | 4.538722 | 0.5506/0.8344 | 0.113901 |
| fold6 | forest | 9,504 | 3,175 | 6 | 3.225673 | 4.548969 | 0.5093/0.8100 | 0.111683 |
| fold6 | recent | 9,504 | 3,175 | 6 | 3.820293 | 5.234827 | 0.4033/0.6869 | 0.131009 |
| fold6 | mixture | 9,504 | 3,175 | 6 | 3.217381 | 4.509365 | 0.5461/0.8359 | 0.112293 |
| fold6 | equal_weights | 9,504 | 3,175 | 6 | 3.267103 | 4.621039 | 0.5115/0.8151 | 0.113185 |

### base_diagnostic

| Group | Arm | Cases | Outcomes | Weeks | CRPS | Median MAE | Pinball .10/.50/.90 | Cov50/80 | Width50/80 | Brier mean |
|---|---|---:|---:|---:|---:|---:|---|---|---|---:|
| diagnostic | direct | 2,890 | 966 | 3 | 2.897207 | 4.040054 | 3.1487/3.0439/2.9391 | 0.5502/0.8260 | 7.6727/14.8094 | 0.102078 |
| diagnostic | forest | 2,890 | 966 | 3 | 2.973687 | 4.172145 | 3.2454/3.1783/3.1113 | 0.5637/0.8450 | 8.0808/15.2653 | 0.105374 |
| diagnostic | recent | 2,890 | 966 | 3 | 3.197670 | 4.478581 | 3.3713/3.0839/2.7965 | 0.4772/0.7702 | 7.5060/13.9633 | 0.112998 |
| diagnostic | mixture | 2,890 | 966 | 3 | 2.898091 | 4.036270 | 3.1847/3.0760/2.9673 | 0.5522/0.8339 | 7.7727/14.9457 | 0.102307 |
| diagnostic | equal_weights | 2,890 | 966 | 3 | 2.930527 | 4.094501 | 3.2552/3.1021/2.9490 | 0.5547/0.8349 | 7.8791/14.9153 | 0.103704 |

### extended_folds1_4

| Group | Arm | Cases | Outcomes | Weeks | CRPS | Median MAE | Pinball .10/.50/.90 | Cov50/80 | Width50/80 | Brier mean |
|---|---|---:|---:|---:|---:|---:|---|---|---|---:|
| folds1_4 | direct | 28,189 | 9,436 | 15 | 3.174346 | 4.473304 | 2.9784/3.0971/3.2158 | 0.4816/0.7809 | 7.2862/13.9064 | 0.116250 |
| folds1_4 | forest | 28,189 | 9,436 | 15 | 3.225294 | 4.542914 | 3.0465/3.1832/3.3198 | 0.5064/0.7996 | 7.6493/14.3483 | 0.118437 |
| folds1_4 | recent | 28,189 | 9,436 | 15 | 3.545240 | 4.878223 | 2.8677/3.1072/3.3468 | 0.4294/0.6995 | 6.7573/12.6712 | 0.126429 |
| folds1_4 | composed | 28,189 | 9,436 | 15 | 3.185872 | 4.462600 | 2.6710/2.8980/3.1249 | 0.4281/0.7130 | 6.2848/11.8446 | 0.117236 |
| folds1_4 | mixture | 28,189 | 9,436 | 15 | 3.153280 | 4.446314 | 2.8645/3.0323/3.2001 | 0.4693/0.7687 | 6.9601/13.2530 | 0.115643 |
| folds1_4 | equal_weights | 28,189 | 9,436 | 15 | 3.175206 | 4.480000 | 2.8909/3.0714/3.2518 | 0.4787/0.7787 | 7.1262/13.5104 | 0.116211 |

#### Per-fold metrics (extended_folds1_4)

| Fold | Arm | Cases | Outcomes | Weeks | CRPS | Median MAE | Cov50/80 | Brier mean |
|---|---|---:|---:|---:|---:|---:|---|---:|
| fold1 | direct | 8,411 | 2,807 | 5 | 3.045871 | 4.313423 | 0.4536/0.7319 | 0.111369 |
| fold1 | forest | 8,411 | 2,807 | 5 | 3.084189 | 4.357336 | 0.5161/0.8160 | 0.112820 |
| fold1 | recent | 8,411 | 2,807 | 5 | 3.409294 | 4.682291 | 0.4310/0.6931 | 0.121778 |
| fold1 | composed | 8,411 | 2,807 | 5 | 3.082432 | 4.335795 | 0.4155/0.7010 | 0.113890 |
| fold1 | mixture | 8,411 | 2,807 | 5 | 3.021382 | 4.283867 | 0.4581/0.7475 | 0.110712 |
| fold1 | equal_weights | 8,411 | 2,807 | 5 | 3.034799 | 4.299468 | 0.4764/0.7693 | 0.111047 |
| fold2 | direct | 6,511 | 2,180 | 5 | 3.145442 | 4.452403 | 0.4947/0.8269 | 0.113895 |
| fold2 | forest | 6,511 | 2,180 | 5 | 3.222468 | 4.555145 | 0.4987/0.7948 | 0.116849 |
| fold2 | recent | 6,511 | 2,180 | 5 | 3.471472 | 4.799996 | 0.4469/0.7183 | 0.121703 |
| fold2 | composed | 6,511 | 2,180 | 5 | 3.150670 | 4.437974 | 0.4219/0.7209 | 0.114031 |
| fold2 | mixture | 6,511 | 2,180 | 5 | 3.128175 | 4.434562 | 0.4709/0.7924 | 0.113208 |
| fold2 | equal_weights | 6,511 | 2,180 | 5 | 3.154084 | 4.481332 | 0.4800/0.7940 | 0.113753 |
| fold3 | direct | 7,867 | 2,640 | 5 | 3.084954 | 4.336339 | 0.5303/0.8139 | 0.112174 |
| fold3 | forest | 7,867 | 2,640 | 5 | 3.123285 | 4.396291 | 0.5289/0.8180 | 0.114215 |
| fold3 | recent | 7,867 | 2,640 | 5 | 3.499777 | 4.816223 | 0.4332/0.7094 | 0.123636 |
| fold3 | composed | 7,867 | 2,640 | 5 | 3.071332 | 4.297658 | 0.4552/0.7381 | 0.111432 |
| fold3 | mixture | 7,867 | 2,640 | 5 | 3.055673 | 4.296905 | 0.5032/0.7941 | 0.111035 |
| fold3 | equal_weights | 7,867 | 2,640 | 5 | 3.081215 | 4.331490 | 0.5053/0.8021 | 0.111807 |
| fold4 | direct | 5,400 | 1,809 | 3 | 3.539539 | 4.947071 | 0.4383/0.7537 | 0.132632 |
| fold4 | forest | 5,400 | 1,809 | 3 | 3.597098 | 5.030829 | 0.4680/0.7530 | 0.135254 |
| fold4 | recent | 5,400 | 1,809 | 3 | 3.912168 | 5.368051 | 0.4000/0.6722 | 0.143442 |
| fold4 | composed | 5,400 | 1,809 | 3 | 3.556302 | 4.930097 | 0.4159/0.6856 | 0.134767 |
| fold4 | mixture | 5,400 | 1,809 | 3 | 3.531193 | 4.931176 | 0.4356/0.7361 | 0.132973 |
| fold4 | equal_weights | 5,400 | 1,809 | 3 | 3.556302 | 4.975947 | 0.4422/0.7406 | 0.133636 |

### extended_folds5_6

| Group | Arm | Cases | Outcomes | Weeks | CRPS | Median MAE | Pinball .10/.50/.90 | Cov50/80 | Width50/80 | Brier mean |
|---|---|---:|---:|---:|---:|---:|---|---|---|---:|
| folds5_6 | direct | 12,050 | 4,057 | 7 | 3.289394 | 4.602171 | 3.9616/3.4344/2.9071 | 0.5440/0.8315 | 9.0391/16.4344 | 0.115597 |
| folds5_6 | forest | 12,050 | 4,057 | 7 | 3.268076 | 4.618967 | 3.6926/3.3231/2.9537 | 0.5033/0.8052 | 8.0409/15.2417 | 0.113501 |
| folds5_6 | recent | 12,050 | 4,057 | 7 | 3.775836 | 5.209780 | 3.9154/3.3765/2.8376 | 0.4083/0.6939 | 7.4266/14.0106 | 0.130496 |
| folds5_6 | composed | 12,050 | 4,057 | 7 | 3.254636 | 4.580761 | 3.5451/3.1156/2.6862 | 0.4510/0.7372 | 7.2661/13.5504 | 0.112394 |
| folds5_6 | mixture | 12,050 | 4,057 | 7 | 3.231504 | 4.553633 | 3.7593/3.2923/2.8253 | 0.5047/0.8013 | 8.1760/15.2962 | 0.112345 |
| folds5_6 | equal_weights | 12,050 | 4,057 | 7 | 3.251039 | 4.590895 | 3.7787/3.3124/2.8462 | 0.5025/0.7996 | 8.1870/15.3400 | 0.112827 |

#### Per-fold metrics (extended_folds5_6)

| Fold | Arm | Cases | Outcomes | Weeks | CRPS | Median MAE | Cov50/80 | Brier mean |
|---|---|---:|---:|---:|---:|---:|---|---:|
| fold5 | direct | 2,546 | 882 | 2 | 3.453522 | 4.839022 | 0.5192/0.8209 | 0.121930 |
| fold5 | forest | 2,546 | 882 | 2 | 3.426365 | 4.880263 | 0.4811/0.7875 | 0.120286 |
| fold5 | recent | 2,546 | 882 | 2 | 3.609881 | 5.116280 | 0.4269/0.7203 | 0.128582 |
| fold5 | composed | 2,546 | 882 | 2 | 3.487511 | 4.953555 | 0.4297/0.7364 | 0.121472 |
| fold5 | mixture | 2,546 | 882 | 2 | 3.405696 | 4.836559 | 0.4819/0.7997 | 0.119253 |
| fold5 | equal_weights | 2,546 | 882 | 2 | 3.367585 | 4.786729 | 0.4859/0.7930 | 0.118243 |
| fold6 | direct | 9,504 | 3,175 | 6 | 3.245426 | 4.538722 | 0.5506/0.8344 | 0.113901 |
| fold6 | forest | 9,504 | 3,175 | 6 | 3.225673 | 4.548969 | 0.5093/0.8100 | 0.111683 |
| fold6 | recent | 9,504 | 3,175 | 6 | 3.820293 | 5.234827 | 0.4033/0.6869 | 0.131009 |
| fold6 | composed | 9,504 | 3,175 | 6 | 3.192252 | 4.480895 | 0.4568/0.7374 | 0.109962 |
| fold6 | mixture | 9,504 | 3,175 | 6 | 3.184840 | 4.477841 | 0.5108/0.8018 | 0.110495 |
| fold6 | equal_weights | 9,504 | 3,175 | 6 | 3.219818 | 4.538434 | 0.5069/0.8013 | 0.111376 |

### extended_diagnostic

| Group | Arm | Cases | Outcomes | Weeks | CRPS | Median MAE | Pinball .10/.50/.90 | Cov50/80 | Width50/80 | Brier mean |
|---|---|---:|---:|---:|---:|---:|---|---|---|---:|
| diagnostic | direct | 2,890 | 966 | 3 | 2.897207 | 4.040054 | 3.1487/3.0439/2.9391 | 0.5502/0.8260 | 7.6727/14.8094 | 0.102078 |
| diagnostic | forest | 2,890 | 966 | 3 | 2.973687 | 4.172145 | 3.2454/3.1783/3.1113 | 0.5637/0.8450 | 8.0808/15.2653 | 0.105374 |
| diagnostic | recent | 2,890 | 966 | 3 | 3.197670 | 4.478581 | 3.3713/3.0839/2.7965 | 0.4772/0.7702 | 7.5060/13.9633 | 0.112998 |
| diagnostic | composed | 2,890 | 966 | 3 | 2.899128 | 4.055268 | 3.0327/2.8225/2.6124 | 0.4785/0.7616 | 6.6282/12.4599 | 0.101057 |
| diagnostic | mixture | 2,890 | 966 | 3 | 2.878850 | 4.027854 | 3.1255/2.9785/2.8314 | 0.5273/0.8111 | 7.3255/13.9514 | 0.101194 |
| diagnostic | equal_weights | 2,890 | 966 | 3 | 2.901819 | 4.064535 | 3.1995/3.0322/2.8648 | 0.5381/0.8221 | 7.5519/14.3034 | 0.102367 |

## Paired week-block bootstrap differences

Fixed week-block bootstrap: ISO-week blocks of `targetDate`, **2,000** replicates, seed **20261220**, weeks resampled with replacement; 95% intervals are 2.5/97.5 percentiles. Subgroup claims require >=50 outcomes and >=4 ISO weeks; the December diagnostic has fewer than 4 ISO weeks and is descriptive only.

| Universe | Group | Comparison | Cases | Outcomes | Weeks | CRPS diff | 95% CI | CRPS CI upper |
|---|---|---|---:|---:|---:|---:|---|---:|
| base_folds1_6 | folds1_6 | direct_minus_recent | 40,239 | 13,493 | 22 | -0.405496 | [-0.466182, -0.349460] | -0.349460 |
| base_folds1_6 | folds1_6 | forest_minus_recent | 40,239 | 13,493 | 22 | -0.376189 | [-0.448713, -0.313258] | -0.313258 |
| base_folds1_6 | folds1_6 | direct_minus_forest | 40,239 | 13,493 | 22 | -0.029307 | [-0.047096, -0.010608] | -0.010608 |
| base_folds1_6 | folds1_6 | mixture_minus_recent | 40,239 | 13,493 | 22 | -0.420967 | [-0.481683, -0.365252] | -0.365252 |
| base_folds1_6 | folds1_6 | equal_weights_minus_recent | 40,239 | 13,493 | 22 | -0.386227 | [-0.440245, -0.338697] | -0.338697 |
| base_folds1_6 | folds1_6 | mixture_minus_direct | 40,239 | 13,493 | 22 | -0.015470 | [-0.022098, -0.008740] | -0.008740 |
| base_folds1_6 | folds1_6 | mixture_minus_forest | 40,239 | 13,493 | 22 | -0.044778 | [-0.057489, -0.030674] | -0.030674 |
| base_folds1_6 | folds5_6 | direct_minus_recent | 12,050 | 4,057 | 7 | -0.486442 | [-0.606123, -0.320138] | -0.320138 |
| base_folds1_6 | folds5_6 | forest_minus_recent | 12,050 | 4,057 | 7 | -0.507759 | [-0.639372, -0.336149] | -0.336149 |
| base_folds1_6 | folds5_6 | direct_minus_forest | 12,050 | 4,057 | 7 | 0.021317 | [-0.008331, 0.048322] | 0.048322 |
| base_folds1_6 | folds5_6 | mixture_minus_recent | 12,050 | 4,057 | 7 | -0.519710 | [-0.637250, -0.358976] | -0.358976 |
| base_folds1_6 | folds5_6 | equal_weights_minus_recent | 12,050 | 4,057 | 7 | -0.486694 | [-0.584115, -0.356724] | -0.356724 |
| base_folds1_6 | folds5_6 | mixture_minus_direct | 12,050 | 4,057 | 7 | -0.033268 | [-0.041684, -0.024007] | -0.024007 |
| base_folds1_6 | folds5_6 | mixture_minus_forest | 12,050 | 4,057 | 7 | -0.011951 | [-0.034532, 0.011724] | 0.011724 |
| base_folds1_6 | folds1_4 | direct_minus_recent | 28,189 | 9,436 | 15 | -0.370894 | [-0.413241, -0.334095] | -0.334095 |
| base_folds1_6 | folds1_4 | forest_minus_recent | 28,189 | 9,436 | 15 | -0.319946 | [-0.361941, -0.280162] | -0.280162 |
| base_folds1_6 | folds1_4 | direct_minus_forest | 28,189 | 9,436 | 15 | -0.050948 | [-0.062708, -0.040856] | -0.040856 |
| base_folds1_6 | folds1_4 | mixture_minus_recent | 28,189 | 9,436 | 15 | -0.378757 | [-0.417815, -0.343190] | -0.343190 |
| base_folds1_6 | folds1_4 | equal_weights_minus_recent | 28,189 | 9,436 | 15 | -0.343281 | [-0.373216, -0.313400] | -0.313400 |
| base_folds1_6 | folds1_4 | mixture_minus_direct | 28,189 | 9,436 | 15 | -0.007862 | [-0.012600, -0.002804] | -0.002804 |
| base_folds1_6 | folds1_4 | mixture_minus_forest | 28,189 | 9,436 | 15 | -0.058810 | [-0.067464, -0.051648] | -0.051648 |
| base_diagnostic | diagnostic | direct_minus_recent | 2,890 | 966 | 3 | -0.300463 | [-0.347475, -0.209292] | -0.209292 |
| base_diagnostic | diagnostic | forest_minus_recent | 2,890 | 966 | 3 | -0.223983 | [-0.248716, -0.122031] | -0.122031 |
| base_diagnostic | diagnostic | direct_minus_forest | 2,890 | 966 | 3 | -0.076480 | [-0.098759, -0.045360] | -0.045360 |
| base_diagnostic | diagnostic | mixture_minus_recent | 2,890 | 966 | 3 | -0.299579 | [-0.339656, -0.217385] | -0.217385 |
| base_diagnostic | diagnostic | equal_weights_minus_recent | 2,890 | 966 | 3 | -0.267143 | [-0.295490, -0.213722] | -0.213722 |
| base_diagnostic | diagnostic | mixture_minus_direct | 2,890 | 966 | 3 | 0.000884 | [-0.008093, 0.007819] | 0.007819 |
| base_diagnostic | diagnostic | mixture_minus_forest | 2,890 | 966 | 3 | -0.075596 | [-0.095354, -0.050646] | -0.050646 |
| extended_folds1_4 | folds1_4 | direct_minus_recent | 28,189 | 9,436 | 15 | -0.370894 | [-0.413241, -0.334095] | -0.334095 |
| extended_folds1_4 | folds1_4 | forest_minus_recent | 28,189 | 9,436 | 15 | -0.319946 | [-0.361941, -0.280162] | -0.280162 |
| extended_folds1_4 | folds1_4 | composed_minus_recent | 28,189 | 9,436 | 15 | -0.359368 | [-0.399010, -0.319210] | -0.319210 |
| extended_folds1_4 | folds1_4 | direct_minus_forest | 28,189 | 9,436 | 15 | -0.050948 | [-0.062708, -0.040856] | -0.040856 |
| extended_folds1_4 | folds1_4 | direct_minus_composed | 28,189 | 9,436 | 15 | -0.011526 | [-0.027514, 0.002485] | 0.002485 |
| extended_folds1_4 | folds1_4 | forest_minus_composed | 28,189 | 9,436 | 15 | 0.039422 | [0.020813, 0.057520] | 0.057520 |
| extended_folds1_4 | folds1_4 | mixture_minus_recent | 28,189 | 9,436 | 15 | -0.391960 | [-0.429269, -0.355758] | -0.355758 |
| extended_folds1_4 | folds1_4 | equal_weights_minus_recent | 28,189 | 9,436 | 15 | -0.370034 | [-0.401445, -0.338086] | -0.338086 |
| extended_folds1_4 | folds1_4 | mixture_minus_direct | 28,189 | 9,436 | 15 | -0.021066 | [-0.027588, -0.013618] | -0.013618 |
| extended_folds1_4 | folds1_4 | mixture_minus_forest | 28,189 | 9,436 | 15 | -0.072014 | [-0.082587, -0.062531] | -0.062531 |
| extended_folds1_4 | folds1_4 | mixture_minus_composed | 28,189 | 9,436 | 15 | -0.032592 | [-0.044018, -0.022236] | -0.022236 |
| extended_folds5_6 | folds5_6 | direct_minus_recent | 12,050 | 4,057 | 7 | -0.486442 | [-0.606123, -0.320138] | -0.320138 |
| extended_folds5_6 | folds5_6 | forest_minus_recent | 12,050 | 4,057 | 7 | -0.507759 | [-0.639372, -0.336149] | -0.336149 |
| extended_folds5_6 | folds5_6 | composed_minus_recent | 12,050 | 4,057 | 7 | -0.521200 | [-0.658910, -0.326421] | -0.326421 |
| extended_folds5_6 | folds5_6 | direct_minus_forest | 12,050 | 4,057 | 7 | 0.021317 | [-0.008331, 0.048322] | 0.048322 |
| extended_folds5_6 | folds5_6 | direct_minus_composed | 12,050 | 4,057 | 7 | 0.034758 | [0.004548, 0.052622] | 0.052622 |
| extended_folds5_6 | folds5_6 | forest_minus_composed | 12,050 | 4,057 | 7 | 0.013440 | [-0.016724, 0.042896] | 0.042896 |
| extended_folds5_6 | folds5_6 | mixture_minus_recent | 12,050 | 4,057 | 7 | -0.544331 | [-0.668647, -0.374444] | -0.374444 |
| extended_folds5_6 | folds5_6 | equal_weights_minus_recent | 12,050 | 4,057 | 7 | -0.524796 | [-0.631422, -0.380136] | -0.380136 |
| extended_folds5_6 | folds5_6 | mixture_minus_direct | 12,050 | 4,057 | 7 | -0.057889 | [-0.065361, -0.049458] | -0.049458 |
| extended_folds5_6 | folds5_6 | mixture_minus_forest | 12,050 | 4,057 | 7 | -0.036572 | [-0.060311, -0.015611] | -0.015611 |
| extended_folds5_6 | folds5_6 | mixture_minus_composed | 12,050 | 4,057 | 7 | -0.023132 | [-0.047679, -0.009402] | -0.009402 |
| extended_diagnostic | diagnostic | direct_minus_recent | 2,890 | 966 | 3 | -0.300463 | [-0.347475, -0.209292] | -0.209292 |
| extended_diagnostic | diagnostic | forest_minus_recent | 2,890 | 966 | 3 | -0.223983 | [-0.248716, -0.122031] | -0.122031 |
| extended_diagnostic | diagnostic | composed_minus_recent | 2,890 | 966 | 3 | -0.298542 | [-0.327827, -0.138373] | -0.138373 |
| extended_diagnostic | diagnostic | direct_minus_forest | 2,890 | 966 | 3 | -0.076480 | [-0.098759, -0.045360] | -0.045360 |
| extended_diagnostic | diagnostic | direct_minus_composed | 2,890 | 966 | 3 | -0.001921 | [-0.070919, 0.040073] | 0.040073 |
| extended_diagnostic | diagnostic | forest_minus_composed | 2,890 | 966 | 3 | 0.074558 | [0.016342, 0.085432] | 0.085432 |
| extended_diagnostic | diagnostic | mixture_minus_recent | 2,890 | 966 | 3 | -0.318820 | [-0.354382, -0.207846] | -0.207846 |
| extended_diagnostic | diagnostic | equal_weights_minus_recent | 2,890 | 966 | 3 | -0.295851 | [-0.324446, -0.219834] | -0.219834 |
| extended_diagnostic | diagnostic | mixture_minus_direct | 2,890 | 966 | 3 | -0.018357 | [-0.038419, 0.001446] | 0.001446 |
| extended_diagnostic | diagnostic | mixture_minus_forest | 2,890 | 966 | 3 | -0.094837 | [-0.105666, -0.083779] | -0.083779 |
| extended_diagnostic | diagnostic | mixture_minus_composed | 2,890 | 966 | 3 | -0.020279 | [-0.069474, 0.001653] | 0.001653 |

#### Per-fold paired CRPS differences (base_folds1_6)

| Fold | Cases | Outcomes | Weeks | direct_minus_recent | forest_minus_recent | direct_minus_forest | mixture_minus_recent |
|---:|---:|---:|---:|---:|---:|---:|---:|
| fold1 | 8,411 | 2,807 | 5 | -0.363424 [-0.437876, -0.312415] | -0.325105 [-0.400470, -0.268216] | -0.038318 [-0.051245, -0.027448] | -0.381051 [-0.449528, -0.331839] |
| fold2 | 6,511 | 2,180 | 5 | -0.326030 [-0.471725, -0.183840] | -0.249004 [-0.400207, -0.111261] | -0.077026 [-0.104619, -0.053627] | -0.325819 [-0.464595, -0.190409] |
| fold3 | 7,867 | 2,640 | 5 | -0.414822 [-0.492439, -0.364404] | -0.376492 [-0.442325, -0.329050] | -0.038330 [-0.052677, -0.024449] | -0.423555 [-0.495658, -0.373828] |
| fold4 | 5,400 | 1,809 | 3 | -0.372629 [-0.536281, -0.199409] | -0.315070 [-0.475223, -0.129665] | -0.057559 [-0.069745, -0.048628] | -0.373747 [-0.527781, -0.205959] |
| fold5 | 2,546 | 882 | 2 | -0.156359 [-0.266399, -0.065134] | -0.183517 [-0.310172, -0.078516] | 0.027158 [0.013382, 0.043774] | -0.209127 [-0.318671, -0.118313] |
| fold6 | 9,504 | 3,175 | 6 | -0.574867 [-0.641137, -0.484867] | -0.594620 [-0.670244, -0.493659] | 0.019753 [-0.025295, 0.051456] | -0.602911 [-0.665693, -0.514529] |

#### Per-fold paired CRPS differences (extended_folds1_4)

| Fold | Cases | Outcomes | Weeks | direct_minus_recent | forest_minus_recent | composed_minus_recent | direct_minus_forest | mixture_minus_recent |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| fold1 | 8,411 | 2,807 | 5 | -0.363424 [-0.437876, -0.312415] | -0.325105 [-0.400470, -0.268216] | -0.326863 [-0.405136, -0.248161] | -0.038318 [-0.051245, -0.027448] | -0.387913 [-0.459318, -0.326139] |
| fold2 | 6,511 | 2,180 | 5 | -0.326030 [-0.471725, -0.183840] | -0.249004 [-0.400207, -0.111261] | -0.320802 [-0.460687, -0.197032] | -0.077026 [-0.104619, -0.053627] | -0.343297 [-0.483172, -0.211677] |
| fold3 | 7,867 | 2,640 | 5 | -0.414822 [-0.492439, -0.364404] | -0.376492 [-0.442325, -0.329050] | -0.428444 [-0.500947, -0.380919] | -0.038330 [-0.052677, -0.024449] | -0.444104 [-0.516466, -0.397911] |
| fold4 | 5,400 | 1,809 | 3 | -0.372629 [-0.536281, -0.199409] | -0.315070 [-0.475223, -0.129665] | -0.355866 [-0.494030, -0.207130] | -0.057559 [-0.069745, -0.048628] | -0.380975 [-0.529293, -0.219897] |

#### Per-fold paired CRPS differences (extended_folds5_6)

| Fold | Cases | Outcomes | Weeks | direct_minus_recent | forest_minus_recent | composed_minus_recent | direct_minus_forest | mixture_minus_recent |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| fold5 | 2,546 | 882 | 2 | -0.156359 [-0.266399, -0.065134] | -0.183517 [-0.310172, -0.078516] | -0.122371 [-0.253301, -0.013826] | 0.027158 [0.013382, 0.043774] | -0.204185 [-0.321011, -0.107334] |
| fold6 | 9,504 | 3,175 | 6 | -0.574867 [-0.641137, -0.484867] | -0.594620 [-0.670244, -0.493659] | -0.628041 [-0.689689, -0.540944] | 0.019753 [-0.025295, 0.051456] | -0.635452 [-0.697441, -0.549815] |

## Mixture weights

- **base**: components `['direct', 'forest', 'recent']`; fit cases **28,189**; fit outcomes **9,436**; fit weeks **15**; fit folds `[1, 2, 3, 4]`.
  - weights: `{"direct": 0.7146371842869518, "forest": 0.21888674290046467, "recent": 0.06647607281258344}`
  - equal reference: `{"direct": 0.3333333333333333, "forest": 0.3333333333333333, "recent": 0.3333333333333333}`
  - optimizer: `scipy.optimize.minimize SLSQP`; objective fitted 3.166483688946929 vs equal 3.2019595151176903; fallback used: False.
- **extended**: components `['direct', 'forest', 'recent', 'composed']`; fit cases **28,189**; fit outcomes **9,436**; fit weeks **15**; fit folds `[1, 2, 3, 4]`.
  - weights: `{"composed": 0.3892523256848343, "direct": 0.43096811210011515, "forest": 0.14314790925872772, "recent": 0.03663165295632291}`
  - equal reference: `{"composed": 0.25, "direct": 0.25, "forest": 0.25, "recent": 0.25}`
  - optimizer: `scipy.optimize.minimize SLSQP`; objective fitted 3.153279899422277 vs equal 3.1752061563624654; fallback used: False.

## Composed arm and coherent-box distinction

- Composed-oof status: `{"available": true, "detail": "composed-oof folds 1-4 combined predictions and diagnostic block loaded", "diagnosticPath": "/home/aether/Documents/fantasy/fantasy-projections/data/eval/20261227/composed-oof/diagnostic/predictions.npz", "evidenceKind": "retrospective_diagnostic_composed_oof_non_authoritative", "mainPath": "/home/aether/Documents/fantasy/fantasy-projections/data/eval/20261227/composed-oof/predictions.npz", "status": "available"}`.
- Forest coherent-line check: `{"diagnostic": {"available": true, "coherent": true, "drawSource": "lineScoresPrimary[boxLineIndex]", "maxAbsDiff": 0.0, "rowsChecked": 6090}, "main": {"available": true, "coherent": true, "drawSource": "lineScoresPrimary[boxLineIndex]", "maxAbsDiff": 0.0, "rowsChecked": 82749}}`.
- Composed coherent-line check: `{"diagnostic": {"available": true, "coherent": true, "drawSource": "lineScoresPrimary[drawLineIndex]", "maxAbsDiff": 0.0, "rowsChecked": 6090}, "main": {"available": true, "coherent": true, "drawSource": "lineScoresPrimary[drawLineIndex]", "maxAbsDiff": 0.0, "rowsChecked": 82749}}`.
- Forest score draws were verified to be exactly the coherent box lines (`scoreDraws == lineScoresPrimary[boxLineIndex]`); the forest arm is therefore a coherent-line box arm, but the score-only mixture above is not a coherent-box ensemble.
- Coherent-line box mixture forest+composed: weights `{"composed": 0.6316704273300936, "forest": 0.36832957266990635}`; fit folds `[1, 2, 3, 4]`; fit cases **28,189**; CRPS on folds 1-4 3.165563, on folds 5-6 3.222759, on diagnostic 2.890683.
- The box mixture selects coherent lines from forest or composed per draw; it is labeled separately from the score-only mixture and is not an activation or release claim.
- Direct and recent arms are score-only. Any mixture of their score draws must not be interpreted as rescorable coherent box lines.

## Validation

```json
{
  "allComponentDrawCounts320": true,
  "allRowsFiniteForUsedComponents": true,
  "bootstrapDeterministic": true,
  "boxMixtureWeightsSumToOne": true,
  "commonIdentityCaseOutcomeOrigin": true,
  "componentOutcomeEligibilityUsesSharedClassifier": true,
  "composedScoreDrawsAreCoherentLines": true,
  "extendedFitUsesFolds1To4Only": true,
  "extendedMixtureWeightsNonnegative": true,
  "extendedMixtureWeightsSumToOne": true,
  "fitUsesFolds1To4Only": true,
  "forestScoreDrawsAreCoherentLines": true,
  "fullDatasetPerOutcomeWeightSumOne": true,
  "metricCodeMatchesSharedCaseScoreMetrics": true,
  "mixtureWeightsNonnegative": true,
  "mixtureWeightsSumToOne": true,
  "strictThresholdRule": "FPTS > threshold; ties do not beat",
  "strictThresholdTiesCountedAsBeat": 0
}
```

## Input hashes

| File | Bytes | SHA-256 |
|---|---:|---|
| 20261227/composed-oof/diagnostic/manifest.json | 18,864 | `fa6dc57a3c6ce8038b9bb6463ce723e1ef3ee282ea30a9fce936ff72c12e8b5d` |
| 20261227/composed-oof/diagnostic/metrics.json | 3,392 | `ce15940b89f887d190ca86dbcd6ae0796de8769e773b5d136f5e6f4b25cb7dae` |
| 20261227/composed-oof/manifest.json | 9,362 | `1cbaca099912cf7f7dee3f2c9c577f9519f8f8b9109767dc44eee97e844f62c4` |
| 20261227/composed-oof/metrics.json | 2,953 | `7b113065d441d55e77606477e871c2e674b313f4853f8ae3f209379f005d7878` |
| 20261227/direct-oof/diagnostic/block_manifest.json | 10,665 | `71dba436613a992f69bfd7cc9079d93c528abe2860567dda00ce1bae4a73f06e` |
| 20261227/direct-oof/diagnostic/predictions.npz | 3,428,441 | `7b276dea8ad06029f63cf14e95e8456d0511b43c1f4aa8b087db84d8815e7fbc` |
| 20261227/forest-oof/metrics_diagnostic.json | 2,995 | `265386f3207fe1a26239c4fc1e6cec200beffe0e0a5aeae14b33cbac2e32348b` |
| composed/diagnostic/manifest.json | 18,864 | `fa6dc57a3c6ce8038b9bb6463ce723e1ef3ee282ea30a9fce936ff72c12e8b5d` |
| composed/diagnostic/predictions.npz | 45,265,120 | `4f74fd06977dd27342484a5f4cc85aa53b4fc748167d8c7b071a4b7b8e4f94f5` |
| composed/main/predictions.npz | 604,108,886 | `c53418e40747423c475cabe7195c8ec2ecba637e4cd436aade4ce0985cb16c83` |
| composed/manifest.json | 9,362 | `1cbaca099912cf7f7dee3f2c9c577f9519f8f8b9109767dc44eee97e844f62c4` |
| composed/metrics.json | 2,953 | `7b113065d441d55e77606477e871c2e674b313f4853f8ae3f209379f005d7878` |
| dataset/cases.jsonl.gz | 26,201,374 | `36677d821dadb8eee59cb28f640b41f1d78ba2e5c116cbd7008aa0ee0d63a7f6` |
| dataset/features.npz | 58,125,643 | `3343a1d029e687d52f91e76e0db873b7ffa2d250d0052b9e046b1767925ef16d` |
| dataset/manifest.json | 49,541 | `3c5cc071c5e38d51290036be7872b47c962f1bae3257e01891012f1108b6d580` |
| dataset/outcomes.jsonl.gz | 4,178,945 | `18520e26af67d4391adc5da643d8b87ecc9beff2bf118e6f2843547779c54324` |
| direct/diagnostic/block_manifest.json | 10,665 | `71dba436613a992f69bfd7cc9079d93c528abe2860567dda00ce1bae4a73f06e` |
| direct/diagnostic/predictions.npz | 3,428,441 | `7b276dea8ad06029f63cf14e95e8456d0511b43c1f4aa8b087db84d8815e7fbc` |
| direct/main/predictions.npz | 48,042,388 | `97041426e8148dc9dbe57169a42732442305fecaee32bcad3777bc861021129c` |
| direct/manifest.json | 67,671 | `3353f22321addfa62dad673838f50b64798c6a3085f784e43f4d73edfa329dee` |
| forest/diagnostic/predictions.npz | 12,614,594 | `c4ff9e47111247b8e446243b97ec57823e16c497f22413151c80c271dfb94b6d` |
| forest/main/predictions.npz | 155,092,972 | `c1b07633eb2ffc14dd368c519889fdf6af373b8966e20bcef836280254ccc88c` |
| forest/manifest.json | 120,571 | `551c8c405eaf71b5e00d6a69720ec00e302410fc3b6de329abc159062ee385ac` |
| forest/metrics.json | 14,951 | `ff7b25ea647fba91e6ebee9d4fde15b36993905a7c66e87b0912f3d4fcef66e2` |
| recent/diagnostic/predictions.npz | 2,572,888 | `f42d815f3e90ebb3be35adee7da0f87078287832687e4c8987420bf6156282cd` |
| recent/main/predictions.npz | 34,529,450 | `f1fb250484bf27333fd8c19af4a39c95cabc06b7c75fb1f230bb12690bc540f3` |
| recent/manifest.json | 822,379 | `aa38529179747aaf290877cd19d494d8b35569aec76d700354f4de4c59a04631` |
| script/eval_common_scorecard_v2.py | 119,343 | `ed9bbfe38a5b822fd52244fc398cbe5e65fcf9c28e36e9b63d6988dd06c775bf` |

## Limitations

- Retrospective diagnostic only; no activation, deployment, release-gate, or authoritative point-in-time claim.
- Dataset has no corrected per-case inputProvenance; component outputs were produced by earlier agents and are used only as diagnostic evidence.
- The recent-empirical baseline is a diagnostic score reference, not the released production model.
- Mixture weights are score-only and fitted on folds 1-4; folds 5-6 and the December diagnostic are not used in fitting. The December block was already inspected in Part I and is not an untouched holdout.
- Coverage/width for the mixture use a deterministic stratified mixture sample of 3200 draws per case; CRPS, pinball, and Brier are computed from the exact weighted mixture distribution. Subgroup claims below 50 outcomes or 4 ISO weeks are not made.
- Composed-oof now covers folds 1-6 and the December diagnostic block. The extended four-component and box-line mixtures are fit only on folds 1-4 and evaluated frozen on folds 5-6 and the diagnostic block.

