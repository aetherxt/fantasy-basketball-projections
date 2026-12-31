# Part I.2 role-episode grading — retained Task 2 diagnostic tables

Generated 2026-12-30T20:16:16Z from retained Task 2 evidence.
Retrospective, non-authoritative, diagnostic only; no activation claim.

## Parity with frozen Task 2 scorecard

| Endpoint | Checks | Mismatches | Exact match |
| --- | ---: | ---: | --- |
| Case-level false breakout (all blocks/cohorts/arms) | 312 | 0 | True |
| Early response role expansion/contraction | 48 | 0 | True |

## Cohort denominators

| Event / cohort | confirmation | final_validation | other/excluded |
| --- | ---: | ---: | ---: |
| roleExpansion | 922 | 476 | 563 |
| roleContraction | 626 | 453 | 456 |
| oneGameSpike | 877 | 421 | 475 |
| overtimeTrigger | 324 | 293 | 361 |
| hotShootingTrigger | 1288 | 764 | 830 |
| teammateAbsenceOpening | 1519 | 1060 | 635 |
| stableRole | 3664 | 2486 | 2641 |

## Episode/follow-up label denominators (primary first-targets policy)

| Event type | episodes | observed 0/1/2 | 3–4 partial | 5 complete | evaluable | censored <3 | sustained (primary) | sustained either |
| --- | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| hotShootingTrigger | 2052 | 28 | 25 | 1999 | 2024 | 28 | 215 | 625 |
| oneGameSpike | 1298 | 41 | 31 | 1226 | 1257 | 41 | 392 | 700 |
| overtimeTrigger | 617 | 5 | 12 | 600 | 612 | 5 | 67 | 174 |
| roleContraction | 1079 | 14 | 16 | 1049 | 1065 | 14 | 334 | 635 |
| roleExpansion | 1398 | 30 | 25 | 1343 | 1368 | 30 | 317 | 695 |
| stableRole | 6150 | 233 | 234 | 5683 | 5917 | 233 | 929 | 2097 |
| teammateAbsenceOpening | 2579 | 97 | 83 | 2399 | 2482 | 97 | 374 | 835 |

Follow-up state counts across all evaluated episodes: authoritative observed 37773, provisional observed 35807, DNP skipped 15600, pending skipped 0, missing skipped 0.

## Role-expansion episode metrics by block and arm

### confirmation (roleExpansion: 922 episodes, 898 evaluable)

| Arm | usable fcst eps | alerts | evaluable alerts | false alerts | false rate (evaluable) | false rate (all alerts) | sustained eps | sustained w/ usable | missed | missed rate | median elapsed d | median target ordinal |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| hmm_current | 922 | 399 | 387 | 251 | 64.9% | 62.9% | 214 | 214 | 78 | 36.4% | 2.0 | 1.0 |
| hmm_role_off | 922 | 380 | 368 | 224 | 60.9% | 58.9% | 214 | 214 | 70 | 32.7% | 3.0 | 1.0 |
| hmm_dispersion | 922 | 407 | 395 | 257 | 65.1% | 63.1% | 214 | 214 | 76 | 35.5% | 2.0 | 1.0 |
| recent_workload | 922 | 397 | 385 | 224 | 58.2% | 56.4% | 214 | 214 | 53 | 24.8% | 2.0 | 1.0 |
| pooled_fixed | 922 | 259 | 254 | 165 | 65.0% | 63.7% | 214 | 214 | 125 | 58.4% | 2.0 | 1.0 |
| online_update | 922 | 320 | 310 | 206 | 66.5% | 64.4% | 214 | 214 | 110 | 51.4% | 2.0 | 1.0 |

### final_validation (roleExpansion: 476 episodes, 470 evaluable)

| Arm | usable fcst eps | alerts | evaluable alerts | false alerts | false rate (evaluable) | false rate (all alerts) | sustained eps | sustained w/ usable | missed | missed rate | median elapsed d | median target ordinal |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| hmm_current | 476 | 252 | 251 | 171 | 68.1% | 67.9% | 103 | 103 | 23 | 22.3% | 2.0 | 1.0 |
| hmm_role_off | 476 | 218 | 216 | 140 | 64.8% | 64.2% | 103 | 103 | 27 | 26.2% | 3.0 | 1.0 |
| hmm_dispersion | 476 | 252 | 251 | 169 | 67.3% | 67.1% | 103 | 103 | 21 | 20.4% | 2.0 | 1.0 |
| recent_workload | 476 | 243 | 240 | 156 | 65.0% | 64.2% | 103 | 103 | 19 | 18.4% | 2.0 | 1.0 |
| pooled_fixed | 476 | 160 | 157 | 105 | 66.9% | 65.6% | 103 | 103 | 51 | 49.5% | 2.0 | 1.0 |
| online_update | 476 | 201 | 198 | 128 | 64.6% | 63.7% | 103 | 103 | 33 | 32.0% | 2.0 | 1.0 |

### allBlocks (roleExpansion: 1398 episodes, 1368 evaluable)

| Arm | usable fcst eps | alerts | evaluable alerts | false alerts | false rate (evaluable) | false rate (all alerts) | sustained eps | sustained w/ usable | missed | missed rate | median elapsed d | median target ordinal |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| hmm_current | 1398 | 651 | 638 | 422 | 66.1% | 64.8% | 317 | 317 | 101 | 31.9% | 2.0 | 1.0 |
| hmm_role_off | 1398 | 598 | 584 | 364 | 62.3% | 60.9% | 317 | 317 | 97 | 30.6% | 3.0 | 1.0 |
| hmm_dispersion | 1398 | 659 | 646 | 426 | 65.9% | 64.6% | 317 | 317 | 97 | 30.6% | 2.0 | 1.0 |
| recent_workload | 1398 | 640 | 625 | 380 | 60.8% | 59.4% | 317 | 317 | 72 | 22.7% | 2.0 | 1.0 |
| pooled_fixed | 1398 | 419 | 411 | 270 | 65.7% | 64.4% | 317 | 317 | 176 | 55.5% | 2.0 | 1.0 |
| online_update | 1398 | 521 | 508 | 334 | 65.7% | 64.1% | 317 | 317 | 143 | 45.1% | 2.0 | 1.0 |

## Controls and stable-role comparison (all blocks)

| Event type | Arm | alerts | evaluable alerts | false alerts | false rate (evaluable) | false rate (either sensitivity) | sustained eps | missed | missed rate |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| oneGameSpike | hmm_current | 776 | 758 | 455 | 60.0% | 32.7% | 392 | 89 | 22.7% |
| oneGameSpike | hmm_role_off | 718 | 701 | 391 | 55.8% | 28.8% | 392 | 82 | 20.9% |
| oneGameSpike | hmm_dispersion | 790 | 772 | 464 | 60.1% | 32.8% | 392 | 84 | 21.4% |
| oneGameSpike | recent_workload | 854 | 830 | 479 | 57.7% | 31.1% | 392 | 41 | 10.5% |
| oneGameSpike | pooled_fixed | 606 | 592 | 355 | 60.0% | 34.0% | 392 | 155 | 39.5% |
| oneGameSpike | online_update | 683 | 662 | 386 | 58.3% | 31.0% | 392 | 116 | 29.6% |
| overtimeTrigger | hmm_current | 210 | 208 | 170 | 81.7% | 51.4% | 67 | 29 | 43.3% |
| overtimeTrigger | hmm_role_off | 173 | 173 | 144 | 83.2% | 52.0% | 67 | 38 | 56.7% |
| overtimeTrigger | hmm_dispersion | 213 | 211 | 172 | 81.5% | 52.1% | 67 | 28 | 41.8% |
| overtimeTrigger | recent_workload | 181 | 178 | 131 | 73.6% | 44.9% | 67 | 20 | 29.9% |
| overtimeTrigger | pooled_fixed | 244 | 241 | 199 | 82.6% | 59.3% | 67 | 25 | 37.3% |
| overtimeTrigger | online_update | 185 | 182 | 140 | 76.9% | 50.5% | 67 | 25 | 37.3% |
| hotShootingTrigger | hmm_current | 744 | 739 | 583 | 78.9% | 48.3% | 215 | 59 | 27.4% |
| hotShootingTrigger | hmm_role_off | 685 | 680 | 527 | 77.5% | 44.6% | 215 | 62 | 28.8% |
| hotShootingTrigger | hmm_dispersion | 752 | 747 | 589 | 78.8% | 48.5% | 215 | 57 | 26.5% |
| hotShootingTrigger | recent_workload | 641 | 633 | 458 | 72.4% | 39.2% | 215 | 40 | 18.6% |
| hotShootingTrigger | pooled_fixed | 631 | 627 | 515 | 82.1% | 53.9% | 215 | 103 | 47.9% |
| hotShootingTrigger | online_update | 546 | 540 | 409 | 75.7% | 43.7% | 215 | 84 | 39.1% |
| teammateAbsenceOpening | hmm_current | 884 | 866 | 610 | 70.4% | 41.2% | 374 | 118 | 31.6% |
| teammateAbsenceOpening | hmm_role_off | 727 | 718 | 473 | 65.9% | 37.0% | 374 | 129 | 34.5% |
| teammateAbsenceOpening | hmm_dispersion | 899 | 881 | 614 | 69.7% | 40.9% | 374 | 107 | 28.6% |
| teammateAbsenceOpening | recent_workload | 849 | 812 | 521 | 64.2% | 36.3% | 374 | 83 | 22.2% |
| teammateAbsenceOpening | pooled_fixed | 973 | 935 | 695 | 74.3% | 49.1% | 374 | 134 | 35.8% |
| teammateAbsenceOpening | online_update | 865 | 828 | 572 | 69.1% | 40.7% | 374 | 118 | 31.6% |
| stableRole | hmm_current | 2033 | 1968 | 1390 | 70.6% | 43.9% | 929 | 351 | 37.8% |
| stableRole | hmm_role_off | 1382 | 1359 | 884 | 65.0% | 38.2% | 929 | 454 | 48.9% |
| stableRole | hmm_dispersion | 2063 | 1994 | 1407 | 70.6% | 44.0% | 929 | 342 | 36.8% |
| stableRole | recent_workload | 2032 | 1932 | 1224 | 63.4% | 36.1% | 929 | 221 | 23.8% |
| stableRole | pooled_fixed | 3259 | 3110 | 2416 | 77.7% | 54.8% | 929 | 235 | 25.3% |
| stableRole | online_update | 2327 | 2208 | 1545 | 70.0% | 44.9% | 929 | 266 | 28.6% |
| roleContraction | hmm_current | 521 | 516 | 251 | 48.6% | 19.8% | 334 | 69 | 20.7% |
| roleContraction | hmm_role_off | 543 | 539 | 266 | 49.4% | 19.5% | 334 | 61 | 18.3% |
| roleContraction | hmm_dispersion | 508 | 503 | 238 | 47.3% | 19.5% | 334 | 69 | 20.7% |
| roleContraction | recent_workload | 576 | 569 | 283 | 49.7% | 21.8% | 334 | 48 | 14.4% |
| roleContraction | pooled_fixed | 482 | 477 | 241 | 50.5% | 25.6% | 334 | 98 | 29.3% |
| roleContraction | online_update | 574 | 568 | 302 | 53.2% | 25.7% | 334 | 68 | 20.4% |

## Case-level original next-game metric (primary H24-equivalent lead)

Role-expansion case-level upward revision / false breakout (weighted rates identical to scorecard; unweighted counts shown):

| Block | Arm | eligible | usable | upward | false | false/upward |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| confirmation | hmm_current | 1532 | 1532 | 474 | 295 | 62.2% |
| confirmation | online_update | 1532 | 1532 | 362 | 216 | 59.7% |
| final_validation | hmm_current | 1081 | 1081 | 394 | 270 | 68.5% |
| final_validation | online_update | 1081 | 1081 | 317 | 209 | 65.9% |
| diagnostic_repeat | hmm_current | 248 | 248 | 64 | 41 | 64.1% |
| diagnostic_repeat | online_update | 248 | 248 | 62 | 40 | 64.5% |

Controls (all primary-lead cases, `all` subset) false/upward per arm:

| Cohort | Block | Arm | eligible | upward | false | false/upward |
| --- | --- | --- | ---: | ---: | ---: | ---: |
| oneGameSpike | confirmation | hmm_current | 443 | 177 | 93 | 52.5% |
| oneGameSpike | confirmation | online_update | 443 | 147 | 75 | 51.0% |
| oneGameSpike | final_validation | hmm_current | 303 | 130 | 86 | 66.2% |
| oneGameSpike | final_validation | online_update | 303 | 117 | 74 | 63.2% |
| overtimeTrigger | confirmation | hmm_current | 143 | 41 | 33 | 80.5% |
| overtimeTrigger | confirmation | online_update | 143 | 38 | 31 | 81.6% |
| overtimeTrigger | final_validation | hmm_current | 203 | 43 | 34 | 79.1% |
| overtimeTrigger | final_validation | online_update | 203 | 47 | 35 | 74.5% |
| hotShootingTrigger | confirmation | hmm_current | 740 | 197 | 131 | 66.5% |
| hotShootingTrigger | confirmation | online_update | 740 | 148 | 97 | 65.5% |
| hotShootingTrigger | final_validation | hmm_current | 508 | 136 | 102 | 75.0% |
| hotShootingTrigger | final_validation | online_update | 508 | 94 | 62 | 66.0% |
| teammateAbsenceOpening | confirmation | hmm_current | 806 | 198 | 115 | 58.1% |
| teammateAbsenceOpening | confirmation | online_update | 806 | 191 | 117 | 61.3% |
| teammateAbsenceOpening | final_validation | hmm_current | 637 | 174 | 125 | 71.8% |
| teammateAbsenceOpening | final_validation | online_update | 637 | 167 | 117 | 70.1% |
| stableRole | confirmation | hmm_current | 2409 | 588 | 428 | 72.8% |
| stableRole | confirmation | online_update | 2409 | 633 | 465 | 73.5% |
| stableRole | final_validation | hmm_current | 2033 | 393 | 303 | 77.1% |
| stableRole | final_validation | online_update | 2033 | 485 | 368 | 75.9% |
| allEligible | confirmation | hmm_current | 6025 | 1492 | 1033 | 69.2% |
| allEligible | confirmation | online_update | 6025 | 1423 | 983 | 69.1% |
| allEligible | final_validation | hmm_current | 4686 | 1047 | 770 | 73.5% |
| allEligible | final_validation | online_update | 4686 | 1100 | 798 | 72.5% |

## Sensitivity analyses (role expansion)

| Variant | Arm | alerts | evaluable alerts | false alerts | false rate (evaluable) | sustained ep | sustained w/ usable | missed | missed rate |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| first five role-index horizons (original eligible set) | hmm_current | 651 | 638 | 421 | 66.0% | 317 | 317 | 100 | 31.5% |
| first five role-index horizons (original eligible set) | hmm_role_off | 600 | 586 | 365 | 62.3% | 317 | 317 | 96 | 30.3% |
| first five role-index horizons (original eligible set) | hmm_dispersion | 660 | 647 | 426 | 65.8% | 317 | 317 | 96 | 30.3% |
| first five role-index horizons (original eligible set) | recent_workload | 646 | 631 | 385 | 61.0% | 317 | 317 | 71 | 22.4% |
| first five role-index horizons (original eligible set) | pooled_fixed | 413 | 405 | 264 | 65.2% | 317 | 317 | 176 | 55.5% |
| first five role-index horizons (original eligible set) | online_update | 524 | 511 | 336 | 65.8% | 317 | 317 | 142 | 44.8% |
| authoritative-only follow-up (original Task 2 rule) | hmm_current | 651 | 621 | 423 | 68.1% | 283 | 283 | 85 | 30.0% |
| authoritative-only follow-up (original Task 2 rule) | hmm_role_off | 598 | 570 | 378 | 66.3% | 283 | 283 | 91 | 32.2% |
| authoritative-only follow-up (original Task 2 rule) | hmm_dispersion | 659 | 628 | 427 | 68.0% | 283 | 283 | 82 | 29.0% |
| authoritative-only follow-up (original Task 2 rule) | recent_workload | 640 | 599 | 387 | 64.6% | 283 | 283 | 71 | 25.1% |
| authoritative-only follow-up (original Task 2 rule) | pooled_fixed | 419 | 398 | 267 | 67.1% | 283 | 283 | 152 | 53.7% |
| authoritative-only follow-up (original Task 2 rule) | online_update | 521 | 490 | 333 | 68.0% | 283 | 283 | 126 | 44.5% |

## Reproduction

```sh
PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 model/.venv/bin/python model/fixtures/part1_task2/build_fixtures.py
```
```sh
PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 model/.venv/bin/python -m unittest model.test_episode_grade
```
```sh
PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 model/.venv/bin/python implementation/prospective-2027/part-1-task-2/run_episode_diagnostic.py
```

## Input hashes

| Input | SHA-256 |
| --- | --- |
| caseLabels | `58d4ceb446b89344e0d20a1333591efb986e12850033b05571d45b871844e301` |
| outcomes | `0aadce05137f3a51799340d0d578507d85fbe1b83987aeffa6e6615d296de5e4` |
| episodesManifest | `2b0e86888fcac7bbeb85ebe42ddebe3d3185a87dffcb670ebfbfe4839c766cc0` |
| predictions | `1ae132e0d7d08e96faae08830fb00e8255c73acffaea856c2789700749d395f0` |
| scorecard | `b322d190670277064095b28617285b2e33f472d91ea1c163497ca65f7bc64b83` |
| graderModule | `fe2bab9b8fe31aaa0ce9003bd78530aee46b74f0cb835248c139950c10b7cd89` |
| diagnosticScript | `1d836f66cd0ac0724cb1935734f8a0fe835bce1b59bdcc9ca0ba705fabaaeef1` |
| episodeFixture | `8a3f888bcb4742a84145c439696299e777e7f9cd40f38eefa6a7ad0b95f78453` |
| caseLevelFixture | `a48dbe6dc69773fa477141c16db14c351156a80d7b0e261b86c8f0715b2af8b5` |

