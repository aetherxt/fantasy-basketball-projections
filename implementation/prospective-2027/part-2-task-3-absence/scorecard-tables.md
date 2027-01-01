# Part II Task 3 — absence redistribution evidence tables

Evidence role: `retrospective_diagnostic`; `activationAllowed=false`. Retained `hmm_current` / `released_simulator_core` draws only; raw data workspace absent.

## Fit (fit slice only, 2026-03-20..29)

| Outcome | selected k | pooled effect | control pooled | raw cell range | shrunk cell range |
| --- | ---: | ---: | ---: | --- | --- |
| y_min | 160 | +0.0880 | -0.1511 | [-0.121, +0.241] | [+0.027, +0.137] |
| y_fga | 40 | +0.0307 | -0.0776 | [-0.111, +0.276] | [-0.067, +0.204] |
| y_ast | 160 | -0.0176 | -0.0851 | [-0.168, +0.166] | [-0.069, +0.039] |
| y_fta | 320 | -0.1025 | -0.1444 | [-0.292, +0.113] | [-0.146, -0.062] |

Fit summary: {"adjustedCases": 2109, "adjustedDistinctOutcomes": 725, "adjustedWeight": 703.0, "cases": 2256, "controlCases": 147, "controlDistinctOutcomes": 60, "controlWeight": 49.0, "foldACases": 763, "foldBCases": 1493}

## confirmation_late — adjusted absence cohort (789 cases, 278 outcomes, 2 ISO weeks)

| Arm | FPTS CRPS | Min CRPS | Min medMAE | Min mean signed | FGA rate signed | AST rate signed | Brier | FPTS c80 | Min c80 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| raw | 3.5638 | 5.0753 | 6.5723 | +1.0907 | -0.0276 | -0.1025 | 0.13529 | 0.6312 | 0.4360 |
| minutes | 3.5604 | 5.0421 | 6.6211 | -0.9560 | +0.0054 | -0.0388 | 0.13529 | 0.6603 | 0.4994 |
| attempts | 3.5591 | 5.0753 | 6.5723 | +1.0907 | -0.0531 | -0.1025 | 0.13544 | 0.6337 | 0.4360 |
| assists | 3.5634 | 5.0753 | 6.5723 | +1.0907 | -0.0276 | -0.1025 | 0.13528 | 0.6312 | 0.4360 |
| combined | 3.5685 | 5.0421 | 6.6211 | -0.9560 | -0.0291 | -0.0365 | 0.13682 | 0.6578 | 0.4994 |
| combined_with_fta_secondary | 3.5652 | 5.0421 | 6.6211 | -0.9560 | -0.0291 | -0.0365 | 0.13670 | 0.6578 | 0.4994 |

Paired contrasts (arm − raw; ISO-week block bootstrap 95% CI, 2,000 reps, seed 20261220):

| Arm | Metric | delta | week 95% CI | outcome 95% CI | R1-only delta |
| --- | --- | ---: | --- | --- | ---: |
| minutes | fptsCrps | -0.0033 | [-0.1218, +0.0145] | [-0.0679, +0.0598] | +0.0081 |
| minutes | minutesCrps | -0.0332 | [-0.4078, +0.0230] | [-0.2198, +0.1530] | -0.0554 |
| minutes | minutesMedianMae | +0.0489 | [-0.2737, +0.0973] | [-0.1929, +0.2848] | +0.0487 |
| minutes | minutesMeanSignedError | -2.0468 | [-2.0666, -1.9147] | [-2.1564, -1.9378] | -2.0514 |
| minutes | attemptsRateSignedError | +0.0330 | [+0.0321, +0.0389] | [+0.0300, +0.0360] | +0.0333 |
| minutes | assistsRateSignedError | +0.0637 | [+0.0623, +0.0730] | [+0.0597, +0.0676] | +0.0642 |
| minutes | meanBrier | +0.0000 | [-0.0061, +0.0009] | [-0.0032, +0.0032] | +0.0007 |
| minutes | fptsCoverage80 | +0.0292 | [+0.0204, +0.0874] | [+0.0090, +0.0503] | +0.0360 |
| minutes | minutesCoverage80 | +0.0634 | [+0.0583, +0.0971] | [+0.0215, +0.1039] | +0.0683 |
| attempts | fptsCrps | -0.0047 | [-0.0075, +0.0142] | [-0.0410, +0.0287] | +0.0064 |
| attempts | minutesCrps | +0.0000 | [+0.0000, +0.0000] | [+0.0000, +0.0000] | +0.0000 |
| attempts | minutesMedianMae | +0.0000 | [+0.0000, +0.0000] | [+0.0000, +0.0000] | +0.0000 |
| attempts | minutesMeanSignedError | +0.0000 | [+0.0000, +0.0000] | [+0.0000, +0.0000] | +0.0000 |
| attempts | attemptsRateSignedError | -0.0255 | [-0.0390, -0.0235] | [-0.0321, -0.0190] | -0.0265 |
| attempts | assistsRateSignedError | +0.0000 | [+0.0000, +0.0000] | [+0.0000, +0.0000] | +0.0000 |
| attempts | meanBrier | +0.0002 | [+0.0001, +0.0004] | [-0.0016, +0.0018] | +0.0008 |
| attempts | fptsCoverage80 | +0.0025 | [-0.0058, +0.0583] | [-0.0102, +0.0177] | +0.0072 |
| attempts | minutesCoverage80 | +0.0000 | [+0.0000, +0.0000] | [+0.0000, +0.0000] | +0.0000 |
| assists | fptsCrps | -0.0003 | [-0.0034, +0.0002] | [-0.0019, +0.0013] | -0.0012 |
| assists | minutesCrps | +0.0000 | [+0.0000, +0.0000] | [+0.0000, +0.0000] | +0.0000 |
| assists | minutesMedianMae | +0.0000 | [+0.0000, +0.0000] | [+0.0000, +0.0000] | +0.0000 |
| assists | minutesMeanSignedError | +0.0000 | [+0.0000, +0.0000] | [+0.0000, +0.0000] | +0.0000 |
| assists | attemptsRateSignedError | +0.0000 | [+0.0000, +0.0000] | [+0.0000, +0.0000] | +0.0000 |
| assists | assistsRateSignedError | +0.0001 | [-0.0002, +0.0001] | [-0.0001, +0.0002] | +0.0001 |
| assists | meanBrier | -0.0000 | [-0.0001, +0.0000] | [-0.0000, +0.0000] | -0.0000 |
| assists | fptsCoverage80 | +0.0000 | [+0.0000, +0.0000] | [+0.0000, +0.0000] | +0.0000 |
| assists | minutesCoverage80 | +0.0000 | [+0.0000, +0.0000] | [+0.0000, +0.0000] | +0.0000 |
| combined | fptsCrps | +0.0048 | [-0.1200, +0.0235] | [-0.0853, +0.0912] | +0.0345 |
| combined | minutesCrps | -0.0332 | [-0.4078, +0.0230] | [-0.2198, +0.1530] | -0.0554 |
| combined | minutesMedianMae | +0.0489 | [-0.2737, +0.0973] | [-0.1929, +0.2848] | +0.0487 |
| combined | minutesMeanSignedError | -2.0468 | [-2.0666, -1.9147] | [-2.1564, -1.9378] | -2.0514 |
| combined | attemptsRateSignedError | -0.0015 | [-0.0090, -0.0003] | [-0.0115, +0.0083] | -0.0042 |
| combined | assistsRateSignedError | +0.0661 | [+0.0653, +0.0714] | [+0.0616, +0.0703] | +0.0664 |
| combined | meanBrier | +0.0015 | [-0.0054, +0.0026] | [-0.0032, +0.0061] | +0.0028 |
| combined | fptsCoverage80 | +0.0266 | [+0.0117, +0.1262] | [+0.0051, +0.0502] | +0.0180 |
| combined | minutesCoverage80 | +0.0634 | [+0.0583, +0.0971] | [+0.0215, +0.1039] | +0.0683 |
| combined_with_fta_secondary | fptsCrps | +0.0014 | [-0.1126, +0.0185] | [-0.0854, +0.0831] | +0.0298 |
| combined_with_fta_secondary | minutesCrps | -0.0332 | [-0.4078, +0.0230] | [-0.2198, +0.1530] | -0.0554 |
| combined_with_fta_secondary | minutesMedianMae | +0.0489 | [-0.2737, +0.0973] | [-0.1929, +0.2848] | +0.0487 |
| combined_with_fta_secondary | minutesMeanSignedError | -2.0468 | [-2.0666, -1.9147] | [-2.1564, -1.9378] | -2.0514 |
| combined_with_fta_secondary | attemptsRateSignedError | -0.0015 | [-0.0090, -0.0003] | [-0.0115, +0.0083] | -0.0042 |
| combined_with_fta_secondary | assistsRateSignedError | +0.0661 | [+0.0653, +0.0714] | [+0.0616, +0.0703] | +0.0664 |
| combined_with_fta_secondary | meanBrier | +0.0014 | [-0.0051, +0.0024] | [-0.0032, +0.0057] | +0.0025 |
| combined_with_fta_secondary | fptsCoverage80 | +0.0266 | [+0.0117, +0.1262] | [+0.0051, +0.0502] | +0.0180 |
| combined_with_fta_secondary | minutesCoverage80 | +0.0634 | [+0.0583, +0.0971] | [+0.0215, +0.1039] | +0.0683 |

Subgroup point deltas (arm − raw) for FPTS CRPS / minutes CRPS / minutes mean signed error / FGA rate signed / AST rate signed:

| Axis | Value | Arm | FPTS CRPS | Min CRPS | Min signed | FGA rate | AST rate |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: |
| recipientRole | low | minutes | -0.0531 | -0.2921 | -1.2846 | +0.0567 | +0.0838 |
| recipientRole | low | attempts | +0.0002 | +0.0000 | +0.0000 | +0.0003 | +0.0000 |
| recipientRole | low | assists | +0.0000 | +0.0000 | +0.0000 | +0.0000 | +0.0001 |
| recipientRole | low | combined | -0.0324 | -0.2921 | -1.2846 | +0.0698 | +0.0906 |
| recipientRole | low | combined_with_fta_secondary | -0.0309 | -0.2921 | -1.2846 | +0.0698 | +0.0906 |
| recipientRole | mid | minutes | -0.0177 | +0.0715 | -1.9885 | +0.0284 | +0.0561 |
| recipientRole | mid | attempts | -0.0103 | +0.0000 | +0.0000 | -0.0913 | +0.0000 |
| recipientRole | mid | assists | +0.0000 | +0.0000 | +0.0000 | +0.0000 | +0.0000 |
| recipientRole | mid | combined | +0.0234 | +0.0715 | -1.9885 | -0.1075 | +0.0517 |
| recipientRole | mid | combined_with_fta_secondary | +0.0187 | +0.0715 | -1.9885 | -0.1075 | +0.0517 |
| recipientRole | high | minutes | +0.0743 | +0.1742 | -3.0602 | +0.0085 | +0.0470 |
| recipientRole | high | attempts | -0.0046 | +0.0000 | +0.0000 | +0.0145 | +0.0000 |
| recipientRole | high | assists | -0.0011 | +0.0000 | +0.0000 | +0.0000 | +0.0001 |
| recipientRole | high | combined | +0.0305 | +0.1742 | -3.0602 | +0.0261 | +0.0512 |
| recipientRole | high | combined_with_fta_secondary | +0.0227 | +0.1742 | -3.0602 | +0.0261 | +0.0512 |
| dominantAbsentRole | low | minutes | +0.0964 | +0.0783 | -1.6937 | +0.0291 | +0.0456 |
| dominantAbsentRole | low | attempts | -0.0111 | +0.0000 | +0.0000 | +0.0127 | +0.0000 |
| dominantAbsentRole | low | assists | +0.0015 | +0.0000 | +0.0000 | +0.0000 | +0.0006 |
| dominantAbsentRole | low | combined | +0.0240 | +0.0783 | -1.6937 | +0.0453 | +0.0624 |
| dominantAbsentRole | low | combined_with_fta_secondary | +0.0250 | +0.0783 | -1.6937 | +0.0453 | +0.0624 |
| dominantAbsentRole | mid | minutes | -0.0895 | -0.1098 | -2.3360 | +0.0329 | +0.0739 |
| dominantAbsentRole | mid | attempts | -0.0087 | +0.0000 | +0.0000 | -0.0520 | +0.0000 |
| dominantAbsentRole | mid | assists | -0.0014 | +0.0000 | +0.0000 | +0.0000 | -0.0002 |
| dominantAbsentRole | mid | combined | -0.0408 | -0.1098 | -2.3360 | -0.0197 | +0.0661 |
| dominantAbsentRole | mid | combined_with_fta_secondary | -0.0425 | -0.1098 | -2.3360 | -0.0197 | +0.0661 |
| dominantAbsentRole | high | minutes | +0.0516 | -0.0028 | -1.8769 | +0.0363 | +0.0622 |
| dominantAbsentRole | high | attempts | +0.0067 | +0.0000 | +0.0000 | -0.0148 | +0.0000 |
| dominantAbsentRole | high | assists | -0.0000 | +0.0000 | +0.0000 | +0.0000 | +0.0000 |
| dominantAbsentRole | high | combined | +0.0608 | -0.0028 | -1.8769 | -0.0104 | +0.0689 |
| dominantAbsentRole | high | combined_with_fta_secondary | +0.0514 | -0.0028 | -1.8769 | -0.0104 | +0.0689 |
| absenceCount | single | minutes | +0.1262 | +0.4958 | -2.1405 | +0.0255 | +0.0533 |
| absenceCount | single | attempts | +0.0327 | +0.0000 | +0.0000 | -0.0075 | +0.0000 |
| absenceCount | single | assists | +0.0000 | +0.0000 | +0.0000 | +0.0000 | +0.0002 |
| absenceCount | single | combined | +0.1265 | +0.4958 | -2.1405 | +0.0176 | +0.0561 |
| absenceCount | single | combined_with_fta_secondary | +0.1241 | +0.4958 | -2.1405 | +0.0176 | +0.0561 |
| absenceCount | multiple | minutes | -0.0560 | -0.2482 | -2.0087 | +0.0360 | +0.0679 |
| absenceCount | multiple | attempts | -0.0199 | +0.0000 | +0.0000 | -0.0328 | +0.0000 |
| absenceCount | multiple | assists | -0.0005 | +0.0000 | +0.0000 | +0.0000 | -0.0000 |
| absenceCount | multiple | combined | -0.0447 | -0.2482 | -2.0087 | -0.0092 | +0.0701 |
| absenceCount | multiple | combined_with_fta_secondary | -0.0484 | -0.2482 | -2.0087 | -0.0092 | +0.0701 |
| leadBin | R1 | minutes | +0.0081 | -0.0554 | -2.0514 | +0.0333 | +0.0642 |
| leadBin | R1 | attempts | +0.0064 | +0.0000 | +0.0000 | -0.0265 | +0.0000 |
| leadBin | R1 | assists | -0.0012 | +0.0000 | +0.0000 | +0.0000 | +0.0001 |
| leadBin | R1 | combined | +0.0345 | -0.0554 | -2.0514 | -0.0042 | +0.0664 |
| leadBin | R1 | combined_with_fta_secondary | +0.0298 | -0.0554 | -2.0514 | -0.0042 | +0.0664 |
| leadBin | R3 | minutes | -0.0136 | -0.0389 | -2.0391 | +0.0331 | +0.0636 |
| leadBin | R3 | attempts | -0.0212 | +0.0000 | +0.0000 | -0.0232 | +0.0000 |
| leadBin | R3 | assists | +0.0009 | +0.0000 | +0.0000 | +0.0000 | +0.0001 |
| leadBin | R3 | combined | -0.0264 | -0.0389 | -2.0391 | +0.0020 | +0.0656 |
| leadBin | R3 | combined_with_fta_secondary | -0.0290 | -0.0389 | -2.0391 | +0.0020 | +0.0656 |
| leadBin | R7 | minutes | -0.0054 | -0.0029 | -2.0496 | +0.0325 | +0.0634 |
| leadBin | R7 | attempts | -0.0000 | +0.0000 | +0.0000 | -0.0269 | +0.0000 |
| leadBin | R7 | assists | -0.0005 | +0.0000 | +0.0000 | +0.0000 | -0.0000 |
| leadBin | R7 | combined | +0.0040 | -0.0029 | -2.0496 | -0.0020 | +0.0662 |
| leadBin | R7 | combined_with_fta_secondary | +0.0014 | -0.0029 | -2.0496 | -0.0020 | +0.0662 |

Audits: identity checks 978 / mismatches 0; physical identity ok=True; share audit ok=True; bounds ok=True; rescoring ok=True. Base draws below 0.5 (adjusted cases, inherited by non-minutes arms): 47.

## diagnostic_repeat — adjusted absence cohort (854 cases, 295 outcomes, 3 ISO weeks)

| Arm | FPTS CRPS | Min CRPS | Min medMAE | Min mean signed | FGA rate signed | AST rate signed | Brier | FPTS c80 | Min c80 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| raw | 2.9888 | 3.7072 | 4.8793 | +0.8156 | -0.0708 | -0.1884 | 0.10712 | 0.7307 | 0.5796 |
| minutes | 2.9986 | 3.8255 | 5.1354 | -1.2853 | -0.0393 | -0.1260 | 0.10714 | 0.7717 | 0.5843 |
| attempts | 2.9669 | 3.7072 | 4.8793 | +0.8156 | -0.0893 | -0.1884 | 0.10626 | 0.7389 | 0.5796 |
| assists | 2.9887 | 3.7072 | 4.8793 | +0.8156 | -0.0708 | -0.1881 | 0.10712 | 0.7307 | 0.5796 |
| combined | 2.9910 | 3.8255 | 5.1354 | -1.2853 | -0.0603 | -0.1187 | 0.10680 | 0.7646 | 0.5843 |
| combined_with_fta_secondary | 2.9859 | 3.8255 | 5.1354 | -1.2853 | -0.0603 | -0.1187 | 0.10657 | 0.7623 | 0.5843 |

Paired contrasts (arm − raw; ISO-week block bootstrap 95% CI, 2,000 reps, seed 20261220):

| Arm | Metric | delta | week 95% CI | outcome 95% CI | R1-only delta |
| --- | --- | ---: | --- | --- | ---: |
| minutes | fptsCrps | +0.0098 | [-0.0061, +0.0685] | [-0.0519, +0.0717] | +0.0103 |
| minutes | minutesCrps | +0.1183 | [-0.0304, +0.3148] | [-0.0410, +0.2864] | +0.1150 |
| minutes | minutesMedianMae | +0.2561 | [+0.0901, +0.4853] | [+0.0330, +0.4835] | +0.2585 |
| minutes | minutesMeanSignedError | -2.1009 | [-2.1512, -1.9040] | [-2.2005, -2.0009] | -2.0865 |
| minutes | attemptsRateSignedError | +0.0315 | [+0.0296, +0.0430] | [+0.0284, +0.0347] | +0.0332 |
| minutes | assistsRateSignedError | +0.0624 | [+0.0612, +0.0637] | [+0.0588, +0.0660] | +0.0621 |
| minutes | meanBrier | +0.0000 | [-0.0012, +0.0018] | [-0.0034, +0.0033] | +0.0001 |
| minutes | fptsCoverage80 | +0.0410 | [+0.0256, +0.0600] | [+0.0236, +0.0589] | +0.0272 |
| minutes | minutesCoverage80 | +0.0047 | [-0.0114, +0.0769] | [-0.0412, +0.0547] | +0.0102 |
| attempts | fptsCrps | -0.0219 | [-0.0304, +0.0154] | [-0.0495, +0.0038] | -0.0206 |
| attempts | minutesCrps | +0.0000 | [+0.0000, +0.0000] | [+0.0000, +0.0000] | +0.0000 |
| attempts | minutesMedianMae | +0.0000 | [+0.0000, +0.0000] | [+0.0000, +0.0000] | +0.0000 |
| attempts | minutesMeanSignedError | +0.0000 | [+0.0000, +0.0000] | [+0.0000, +0.0000] | +0.0000 |
| attempts | attemptsRateSignedError | -0.0185 | [-0.0192, -0.0119] | [-0.0240, -0.0126] | -0.0182 |
| attempts | assistsRateSignedError | +0.0000 | [+0.0000, +0.0000] | [+0.0000, +0.0000] | +0.0000 |
| attempts | meanBrier | -0.0009 | [-0.0011, +0.0009] | [-0.0021, +0.0003] | -0.0008 |
| attempts | fptsCoverage80 | +0.0082 | [+0.0000, +0.0114] | [+0.0012, +0.0175] | +0.0034 |
| attempts | minutesCoverage80 | +0.0000 | [+0.0000, +0.0000] | [+0.0000, +0.0000] | +0.0000 |
| assists | fptsCrps | -0.0001 | [-0.0004, +0.0001] | [-0.0003, +0.0002] | -0.0001 |
| assists | minutesCrps | +0.0000 | [+0.0000, +0.0000] | [+0.0000, +0.0000] | +0.0000 |
| assists | minutesMedianMae | +0.0000 | [+0.0000, +0.0000] | [+0.0000, +0.0000] | +0.0000 |
| assists | minutesMeanSignedError | +0.0000 | [+0.0000, +0.0000] | [+0.0000, +0.0000] | +0.0000 |
| assists | attemptsRateSignedError | +0.0000 | [+0.0000, +0.0000] | [+0.0000, +0.0000] | +0.0000 |
| assists | assistsRateSignedError | +0.0004 | [+0.0003, +0.0004] | [+0.0002, +0.0006] | +0.0004 |
| assists | meanBrier | -0.0000 | [-0.0000, +0.0000] | [-0.0000, +0.0000] | -0.0000 |
| assists | fptsCoverage80 | +0.0000 | [+0.0000, +0.0000] | [+0.0000, +0.0000] | +0.0000 |
| assists | minutesCoverage80 | +0.0000 | [+0.0000, +0.0000] | [+0.0000, +0.0000] | +0.0000 |
| combined | fptsCrps | +0.0022 | [-0.0307, +0.1106] | [-0.0715, +0.0785] | +0.0021 |
| combined | minutesCrps | +0.1183 | [-0.0304, +0.3148] | [-0.0410, +0.2864] | +0.1150 |
| combined | minutesMedianMae | +0.2561 | [+0.0901, +0.4853] | [+0.0330, +0.4835] | +0.2585 |
| combined | minutesMeanSignedError | -2.1009 | [-2.1512, -1.9040] | [-2.2005, -2.0009] | -2.0865 |
| combined | attemptsRateSignedError | +0.0106 | [+0.0089, +0.0276] | [+0.0020, +0.0195] | +0.0107 |
| combined | assistsRateSignedError | +0.0698 | [+0.0654, +0.0701] | [+0.0660, +0.0738] | +0.0692 |
| combined | meanBrier | -0.0003 | [-0.0020, +0.0017] | [-0.0043, +0.0036] | -0.0005 |
| combined | fptsCoverage80 | +0.0340 | [+0.0256, +0.0371] | [+0.0164, +0.0527] | +0.0272 |
| combined | minutesCoverage80 | +0.0047 | [-0.0114, +0.0769] | [-0.0412, +0.0547] | +0.0102 |
| combined_with_fta_secondary | fptsCrps | -0.0028 | [-0.0385, +0.1041] | [-0.0733, +0.0694] | -0.0023 |
| combined_with_fta_secondary | minutesCrps | +0.1183 | [-0.0304, +0.3148] | [-0.0410, +0.2864] | +0.1150 |
| combined_with_fta_secondary | minutesMedianMae | +0.2561 | [+0.0901, +0.4853] | [+0.0330, +0.4835] | +0.2585 |
| combined_with_fta_secondary | minutesMeanSignedError | -2.1009 | [-2.1512, -1.9040] | [-2.2005, -2.0009] | -2.0865 |
| combined_with_fta_secondary | attemptsRateSignedError | +0.0106 | [+0.0089, +0.0276] | [+0.0020, +0.0195] | +0.0107 |
| combined_with_fta_secondary | assistsRateSignedError | +0.0698 | [+0.0654, +0.0701] | [+0.0660, +0.0738] | +0.0692 |
| combined_with_fta_secondary | meanBrier | -0.0006 | [-0.0023, +0.0023] | [-0.0043, +0.0032] | -0.0008 |
| combined_with_fta_secondary | fptsCoverage80 | +0.0316 | [+0.0256, +0.0323] | [+0.0152, +0.0490] | +0.0238 |
| combined_with_fta_secondary | minutesCoverage80 | +0.0047 | [-0.0114, +0.0769] | [-0.0412, +0.0547] | +0.0102 |

Subgroup point deltas (arm − raw) for FPTS CRPS / minutes CRPS / minutes mean signed error / FGA rate signed / AST rate signed:

| Axis | Value | Arm | FPTS CRPS | Min CRPS | Min signed | FGA rate | AST rate |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: |
| recipientRole | low | minutes | -0.0101 | -0.0633 | -1.4792 | +0.0540 | +0.0812 |
| recipientRole | low | attempts | -0.0003 | +0.0000 | +0.0000 | +0.0010 | +0.0000 |
| recipientRole | low | assists | -0.0003 | +0.0000 | +0.0000 | +0.0000 | +0.0007 |
| recipientRole | low | combined | -0.0067 | -0.0633 | -1.4792 | +0.0684 | +0.0927 |
| recipientRole | low | combined_with_fta_secondary | -0.0054 | -0.0633 | -1.4792 | +0.0684 | +0.0927 |
| recipientRole | mid | minutes | -0.0961 | +0.0327 | -1.8792 | +0.0283 | +0.0597 |
| recipientRole | mid | attempts | -0.0712 | +0.0000 | +0.0000 | -0.0882 | +0.0000 |
| recipientRole | mid | assists | +0.0000 | +0.0000 | +0.0000 | +0.0000 | +0.0000 |
| recipientRole | mid | combined | -0.0648 | +0.0327 | -1.8792 | -0.0971 | +0.0553 |
| recipientRole | mid | combined_with_fta_secondary | -0.0641 | +0.0327 | -1.8792 | -0.0971 | +0.0553 |
| recipientRole | high | minutes | +0.1252 | +0.4426 | -3.1522 | +0.0027 | +0.0385 |
| recipientRole | high | attempts | -0.0113 | +0.0000 | +0.0000 | +0.0119 | +0.0000 |
| recipientRole | high | assists | +0.0001 | +0.0000 | +0.0000 | +0.0000 | +0.0002 |
| recipientRole | high | combined | +0.0700 | +0.4426 | -3.1522 | +0.0189 | +0.0497 |
| recipientRole | high | combined_with_fta_secondary | +0.0513 | +0.4426 | -3.1522 | +0.0189 | +0.0497 |
| dominantAbsentRole | low | minutes | +0.1255 | +0.5052 | -1.9254 | +0.0283 | +0.0457 |
| dominantAbsentRole | low | attempts | -0.0266 | +0.0000 | +0.0000 | +0.0126 | +0.0000 |
| dominantAbsentRole | low | assists | -0.0005 | +0.0000 | +0.0000 | +0.0000 | +0.0011 |
| dominantAbsentRole | low | combined | +0.0307 | +0.5052 | -1.9254 | +0.0472 | +0.0652 |
| dominantAbsentRole | low | combined_with_fta_secondary | +0.0124 | +0.5052 | -1.9254 | +0.0472 | +0.0652 |
| dominantAbsentRole | mid | minutes | -0.0730 | +0.0213 | -2.2784 | +0.0304 | +0.0743 |
| dominantAbsentRole | mid | attempts | -0.0517 | +0.0000 | +0.0000 | -0.0380 | +0.0000 |
| dominantAbsentRole | mid | assists | +0.0002 | +0.0000 | +0.0000 | +0.0000 | +0.0001 |
| dominantAbsentRole | mid | combined | -0.0589 | +0.0213 | -2.2784 | +0.0033 | +0.0746 |
| dominantAbsentRole | mid | combined_with_fta_secondary | -0.0517 | +0.0213 | -2.2784 | +0.0033 | +0.0746 |
| dominantAbsentRole | high | minutes | +0.0190 | +0.0153 | -2.0485 | +0.0338 | +0.0612 |
| dominantAbsentRole | high | attempts | +0.0023 | +0.0000 | +0.0000 | -0.0181 | +0.0000 |
| dominantAbsentRole | high | assists | -0.0001 | +0.0000 | +0.0000 | +0.0000 | +0.0002 |
| dominantAbsentRole | high | combined | +0.0347 | +0.0153 | -2.0485 | -0.0006 | +0.0683 |
| dominantAbsentRole | high | combined_with_fta_secondary | +0.0265 | +0.0153 | -2.0485 | -0.0006 | +0.0683 |
| absenceCount | single | minutes | -0.0322 | +0.1763 | -2.0617 | +0.0291 | +0.0602 |
| absenceCount | single | attempts | -0.0471 | +0.0000 | +0.0000 | -0.0176 | +0.0000 |
| absenceCount | single | assists | +0.0009 | +0.0000 | +0.0000 | +0.0000 | +0.0002 |
| absenceCount | single | combined | -0.1287 | +0.1763 | -2.0617 | +0.0063 | +0.0587 |
| absenceCount | single | combined_with_fta_secondary | -0.1259 | +0.1763 | -2.0617 | +0.0063 | +0.0587 |
| absenceCount | multiple | minutes | +0.0123 | +0.1148 | -2.1033 | +0.0317 | +0.0626 |
| absenceCount | multiple | attempts | -0.0204 | +0.0000 | +0.0000 | -0.0185 | +0.0000 |
| absenceCount | multiple | assists | -0.0001 | +0.0000 | +0.0000 | +0.0000 | +0.0004 |
| absenceCount | multiple | combined | +0.0100 | +0.1148 | -2.1033 | +0.0108 | +0.0704 |
| absenceCount | multiple | combined_with_fta_secondary | +0.0045 | +0.1148 | -2.1033 | +0.0108 | +0.0704 |
| leadBin | R1 | minutes | +0.0103 | +0.1150 | -2.0865 | +0.0332 | +0.0621 |
| leadBin | R1 | attempts | -0.0206 | +0.0000 | +0.0000 | -0.0182 | +0.0000 |
| leadBin | R1 | assists | -0.0001 | +0.0000 | +0.0000 | +0.0000 | +0.0004 |
| leadBin | R1 | combined | +0.0021 | +0.1150 | -2.0865 | +0.0107 | +0.0692 |
| leadBin | R1 | combined_with_fta_secondary | -0.0023 | +0.1150 | -2.0865 | +0.0107 | +0.0692 |
| leadBin | R3 | minutes | +0.0148 | +0.1018 | -2.0880 | +0.0317 | +0.0615 |
| leadBin | R3 | attempts | -0.0258 | +0.0000 | +0.0000 | -0.0178 | +0.0000 |
| leadBin | R3 | assists | -0.0002 | +0.0000 | +0.0000 | +0.0000 | +0.0004 |
| leadBin | R3 | combined | +0.0013 | +0.1018 | -2.0880 | +0.0124 | +0.0702 |
| leadBin | R3 | combined_with_fta_secondary | -0.0052 | +0.1018 | -2.0880 | +0.0124 | +0.0702 |
| leadBin | R7 | minutes | +0.0041 | +0.1391 | -2.1299 | +0.0295 | +0.0638 |
| leadBin | R7 | attempts | -0.0192 | +0.0000 | +0.0000 | -0.0195 | +0.0000 |
| leadBin | R7 | assists | +0.0001 | +0.0000 | +0.0000 | +0.0000 | +0.0003 |
| leadBin | R7 | combined | +0.0033 | +0.1391 | -2.1299 | +0.0085 | +0.0699 |
| leadBin | R7 | combined_with_fta_secondary | -0.0010 | +0.1391 | -2.1299 | +0.0085 | +0.0699 |

Audits: identity checks 636 / mismatches 0; physical identity ok=True; share audit ok=True; bounds ok=True; rescoring ok=True. Base draws below 0.5 (adjusted cases, inherited by non-minutes arms): 33.

## Cohort counts

| Slice | Usable | Adjusted | Controls | Fallbacks | Adjusted outcomes | Weeks |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| fit | 2308 | 2109 | 147 | 52 | 725 | 2026-W12, 2026-W13 |
| confirmation_late | 952 | 789 | 136 | 27 | 278 | 2026-W14, 2026-W15 |
| diagnostic_repeat | 960 | 854 | 101 | 5 | 295 | 2026-W51, 2026-W52, 2026-W53 |

## Task 5 E1 timing audit

- Official zeros: 66 (inReport 66; raw statuses {'out': 65, 'doubtful': 1}).
- Episode source cross-check: {'runKnownAtE1': 64, 'playedReturnGameHorizonOnly': 1, 'missingEpisodeCoverage': 1}.
- E1: known 84 / late excluded 0 of 84 run-game pairs (start on target date known: 17).
- R1: known 67 / late excluded 17 of 84 run-game pairs (start on target date known: 0).
- R3: known 63 / late excluded 21 of 84 run-game pairs (start on target date known: 0).
- R7: known 53 / late excluded 31 of 84 run-game pairs (start on target date known: 0).
- Rule check: {"excludedAtR1": true, "excludedAtR3": true, "excludedAtR7": true, "knownAtE1": 17, "lateStartsAtR1": ["2025-12-02", "2025-12-03", "2025-12-09"], "ok": true, "runPairsStartingOnTargetDate": 17}

