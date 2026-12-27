# Composed box-score earlier-fold OOF diagnostic (v2 dataset)

**Status:** retrospective diagnostic only. This artifact is **not** authoritative point-in-time evidence, does **not** permit activation, and is **not** a released-model comparison.

- **Generated:** 2026-12-27T17:40:43Z
- **Dataset:** `/home/aether/Documents/fantasy/fantasy-projections/data/eval/20261227/v2-diagnostic-full`
- **Output root:** `/home/aether/Documents/fantasy/fantasy-projections/data/eval/20261227/composed-oof`
- **Evidence label:** `retrospective_diagnostic_composed_oof_non_authoritative`

## Exact commands

```bash
/home/aether/Documents/fantasy/fantasy-projections/fantasy_projections/.venv/bin/python implementation/scripts/eval_composed_oof_v2.py --folds 1 2 3 4 --include-diagnostic
/home/aether/Documents/fantasy/fantasy-projections/fantasy_projections/.venv/bin/python implementation/scripts/eval_composed_oof_v2.py --folds 5 6 --extend-existing --combined-folds 1 2 3 4 5 6
/home/aether/Documents/fantasy/fantasy-projections/fantasy_projections/.venv/bin/python implementation/scripts/eval_composed_oof_v2.py --folds --extend-existing --combined-folds 1 2 3 4 5 6 --history-command '/home/aether/Documents/fantasy/fantasy-projections/fantasy_projections/.venv/bin/python implementation/scripts/eval_composed_oof_v2.py --folds 1 2 3 4 --include-diagnostic' --history-command '/home/aether/Documents/fantasy/fantasy-projections/fantasy_projections/.venv/bin/python implementation/scripts/eval_composed_oof_v2.py --folds 5 6 --extend-existing --combined-folds 1 2 3 4 5 6'
```

Commands are listed in chronological order. The pinned interpreter was `/home/aether/Documents/fantasy/fantasy-projections/fantasy_projections/.venv/bin/python` with `PYTHONDONTWRITEBYTECODE=1` and thread limits `OMP/OPENBLAS/MKL/NUMEXPR_NUM_THREADS=2`.

## Composition method

- Exact `caseId` join across the completed minutes, shooting and non-shooting-count OOF artifacts; cases are kept in the minutes shared-exposure order.
- `pts,fgm,fga,fg3m,fg3a,ftm,fta` come only from shooting; `oreb,dreb,ast,stl,blk,tov` come only from counts; minutes come from the shared exposure artifact.
- `fg2m=fgm-fg3m`, `fg2a=fga-fg3a` and all physical identities (`fgm=fg2m+fg3m`, `fga=fg2a+fg3a`, `pts=2*fg2m+3*fg3m+ftm`, makes <= attempts, nonnegative integer counts) are validated for every draw. Complete 16-field lines are stored in canonical `model.COUNTS` order as a unique `lineTable` plus per-draw `drawLineIndex`.
- Primary and alternate score draws are exact canonical `scoring_line.score_box_arrays` rescoring. Minute-weighted score draws use the same exact Decimal half-up rule with per-draw aligned float64 minutes.

## Discipline donor method

`pf,tf,ff` are supplied by strictly earlier complete-discipline donor outcomes in each block's training slice (playedVerified outcomes with targetDate <= the block's conservative training cap), using the existing `ml_components._sample_donors` and `_donor_discipline` semantics: role/minutes-weighted donor sampling, the deterministic per-case SHA-256 stream `donor|combined` and `donor|combined|discipline`, substitution from complete-discipline donors where needed, and no zero-filling of missing discipline. Every donor targetDate is strictly before the earliest validation origin day. Target-outcome `disciplineVerified` is preserved separately in `outcomeDisciplineVerified`; primary metrics exclude rows where it is not true and report those rows separately as provisional. Dataset outcomes have no exact revision `known_from` timestamps, so donor availability is dated-based diagnostic fallback rather than authoritative evidence.

| Block | Donors | Complete discipline | Verified complete | Substituted draws | Unverified donor draws |
|---|---:|---:|---:|---:|---:|
| fold_1 | 9666 | 9666 | 6394 | 0 | 1769103 |
| fold_2 | 14250 | 14250 | 9255 | 0 | 1469459 |
| fold_3 | 17770 | 17770 | 11388 | 0 | 1951584 |
| fold_4 | 22479 | 22479 | 14074 | 0 | 1324540 |
| fold_5 | 26649 | 26649 | 16563 | 0 | 805518 |
| fold_6 | 26971 | 26971 | 16713 | 0 | 2233515 |
| diagnostic | 32421 | 32421 | 20084 | 0 | 740555 |

Every composed row is reported as prediction-discipline partially verified (`rowDisciplineStatus=1`) because at least one of its 320 discipline draws comes from a complete-discipline donor whose own `disciplineVerified` is false; no row is labelled prediction-discipline verified. The word "verified" in the metrics table refers only to the target outcome's `disciplineVerified` flag.

## Production counts

| Block | Validation cases | Unique outcomes | Unique lines | Draws | Eligible grading | Primary metric rows | Provisional rows |
|---|---:|---:|---:|---:|---:|---:|---:|
| fold_1 | 16398 | 5466 | 3974088 | 5247360 | 13494 | 8439 | 5055 |
| fold_2 | 13167 | 4389 | 3368327 | 4213440 | 10926 | 6585 | 4341 |
| fold_3 | 17025 | 5675 | 4368014 | 5448000 | 13989 | 7971 | 6018 |
| fold_4 | 11112 | 3704 | 2800393 | 3555840 | 9018 | 5454 | 3564 |
| fold_5 | 6660 | 2220 | 1870051 | 2131200 | 4593 | 2736 | 1857 |
| fold_6 | 18387 | 6129 | 4793741 | 5883840 | 15591 | 9543 | 6048 |
| diagnostic | 6090 | 2030 | 1617300 | 1948800 | 5121 | 2916 | 2205 |

## Primary-score metrics (verified discipline)

Metrics use case-weighted per-origin means over eligible verified-played rows whose outcome `disciplineVerified` is true. The common thresholds `[10.6, 16.5, 19.95, 22.35]` are the lead-requested common thresholds, not each fold's own frozen thresholds. They are not comparable to the production comparator here; the scorecard will compare.

| Block | Cases | Distinct outcomes | CRPS | Coverage50 | Coverage80 | Brier 10.6 | Brier 16.5 | Brier 19.95 | Brier 22.35 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| fold_1 | 8439 | 2813 | 3.083467 | 0.415689 | 0.700912 | 0.16582827404757694 | 0.1305596805938201 | 0.09046052113883593 | 0.06773287758102402 |
| fold_2 | 6585 | 2195 | 3.167404 | 0.420805 | 0.719210 | 0.17724924959662128 | 0.13034149582384247 | 0.08621815382972739 | 0.06244438561835602 |
| fold_3 | 7971 | 2657 | 3.076838 | 0.456404 | 0.737674 | 0.16806033933555983 | 0.12387723245789435 | 0.08948468839190611 | 0.06348574985690393 |
| fold_4 | 5454 | 1818 | 3.552374 | 0.418042 | 0.686285 | 0.1982378615465717 | 0.15944043541724007 | 0.10491588025990152 | 0.07416139351565336 |
| fold_5 | 2736 | 912 | 3.521406 | 0.426535 | 0.734284 | 0.1927825213872895 | 0.13407523885804976 | 0.08888841060169957 | 0.06512427257515546 |
| fold_6 | 9543 | 3181 | 3.193222 | 0.455622 | 0.736980 | 0.16782258490352878 | 0.12042207700506943 | 0.08706161318342034 | 0.06369464917839092 |
| diagnostic | 2916 | 972 | 2.894357 | 0.476680 | 0.760974 | 0.1494676026395325 | 0.11553866665059151 | 0.07836162551440311 | 0.05760113249099792 |
| **folds1-6 pooled** | 40728 | 13576 | 3.213670 | 0.434885 | 0.719800 | 0.17472975057086038 | 0.1309448827242623 | 0.09061736910686526 | 0.06578602515276714 |
| **diagnostic Dec1-15** | 2916 | 972 | 2.894357 | 0.476680 | 0.760974 | 0.1494676026395325 | 0.11553866665059151 | 0.07836162551440311 | 0.05760113249099792 |

### Provisional discipline-unverified subset

Rows below are eligible verified-played observations whose target outcome has `disciplineVerified != true`. Under primary weights these are **provisional** and excluded from the verified table above. Their actual value is the shared classifier's diagnostic/provisional FPTS under primary weights, never an authoritative grade.

| Block | Cases | Distinct outcomes | CRPS | Coverage50 | Coverage80 |
|---|---:|---:|---:|---:|---:|
| fold_1 | 5055 | 1685 | 2.980654 | 0.407913 | 0.714540 |
| fold_2 | 4341 | 1447 | 3.189516 | 0.426860 | 0.714121 |
| fold_3 | 6018 | 2006 | 3.053125 | 0.451147 | 0.739116 |
| fold_4 | 3564 | 1188 | 3.128153 | 0.434905 | 0.736251 |
| fold_5 | 1857 | 619 | 3.626768 | 0.403339 | 0.701131 |
| fold_6 | 6048 | 2016 | 3.081967 | 0.465939 | 0.744213 |
| diagnostic | 2205 | 735 | 2.996445 | 0.437642 | 0.737868 |

## Validation and limitations

- Component case sets, seeds, shared exposure draws and case metadata are checked by exact caseId; counts exposure means align to minutes within float32 storage tolerance.
- The counts artifact stores only per-case `exposureMean` and the seeded case alignment, not a per-draw exposure matrix; shooting stores exact shared gameMinutes draws. Counts per-draw exposure consumption is therefore validated through the exact case/seed alignment, its recorded minutes-oof source hash and its exposure means.
- Every block checks component static cutoffs are strictly before the earliest validation origin, training caps match, and training-slice donor target dates are strictly earlier than validation origins and at or before the conservative training cap.
- All lines validate complete nonnegative integer 16-field identities; primary and alternate scores are exact `score_box_arrays` results; minute-weighted scores are independently sampled against canonical rescoring.
- Rolling OOF folds 1-6 are pooled only with each other. The diagnostic block, when present, is stored separately and never mixed into the fold combined file.
- v2-diagnostic-full is built from current final database rows, has no corrected `inputProvenance`, and has no exact outcome revision `known_from`; this is retrospective diagnostic material only.
- Component artifacts and this composed output are not activation evidence; no default forecast was changed.
- Prediction discipline draws are partially verified for every row under the existing unconstrained donor pool; only target-outcome discipline flags are used for the primary metric subset, and that distinction is preserved in per-row metadata.

## Timings

| Block | Block composition seconds |
|---|---:|
| fold_1 | 67.465 |
| fold_2 | 54.904 |
| fold_3 | 66.866 |
| fold_4 | 56.255 |
| fold_5 | 37.943 |
| fold_6 | 78.505 |
| diagnostic | 47.274 |
| folds1-6 combined | 65.202 |

## Input hashes

Each block's component input SHA-256 values are recorded in its manifest under `inputFiles`; recorded component hashes were compared with actual files and counts/shooting exposure source hashes against the minutes artifact. The dataset inputs used were:

- `cases.jsonl.gz`: 26201374 bytes, `36677d821dadb8eee59cb28f640b41f1d78ba2e5c116cbd7008aa0ee0d63a7f6`
- `features.npz`: 58125643 bytes, `3343a1d029e687d52f91e76e0db873b7ffa2d250d0052b9e046b1767925ef16d`
- `manifest.json`: 49541 bytes, `3c5cc071c5e38d51290036be7872b47c962f1bae3257e01891012f1108b6d580`
- `outcomes.jsonl.gz`: 4178945 bytes, `18520e26af67d4391adc5da643d8b87ecc9beff2bf118e6f2843547779c54324`

## Output hashes

| File | Bytes | SHA-256 |
|---|---:|---|
| `fold_1/predictions.npz` | 116682315 | `b5c1e84a752c5683e7fd89a9a0a771d748bfea8e8fcd916138a727dededee8b1` |
| `fold_1/metrics.json` | 3411 | `68ed77bca4fb255589c2f86f99b6bdf1bf6d4bd94ec9e06cee5a542c785701a7` |
| `fold_1/manifest.json` | 18944 | `e490e9b8a4b95f0cb036872a6b95787df9492255e4742b1c0137143f387fb489` |
| `fold_2/predictions.npz` | 95940838 | `14cabf20d94642c38462694e367b2b720387615f170e50901620f7f1cd1e5751` |
| `fold_2/metrics.json` | 3416 | `cff91f9036998f535153ded73126075279393b80e415299ee59281d9cf559138` |
| `fold_2/manifest.json` | 18951 | `4b4e15b230bad94da13b8ae9c6f5ebb59eacde45914bf16483468353a1d142e0` |
| `fold_3/predictions.npz` | 124304502 | `425250148820de2a7e3b49bc112e01fe3983dd11f93a7a2f25bc525d1e71b7b3` |
| `fold_3/metrics.json` | 3412 | `8ec23a690137c79884b8d2f1104f3c33746c05eae3ac76b883dbe22f13cf952e` |
| `fold_3/manifest.json` | 18949 | `9d00b522d1fd1f22c68caddc2f311afdf29be64e1d056ea7be86b766ef1d41d0` |
| `fold_4/predictions.npz` | 80600947 | `60035b3f9d5046b310ff9608903ec76eb4f6d5d1dfd3c771e1491bd69e11ad51` |
| `fold_4/metrics.json` | 3403 | `b4df2861686ac35c01ff1f60a11a655794283e7a667937b36dd4dd1638996bc5` |
| `fold_4/manifest.json` | 18936 | `fc4dff37bae7872f73ddc7c987d5dac36970c55d3dfaacface780c29e9642637` |
| `fold_5/predictions.npz` | 50652141 | `2f004f12be54b361a1addc4e2f77f20b03e32126a84bfae26a00dd41f9981e3b` |
| `fold_5/metrics.json` | 3393 | `c91c1b093d34bef8b1ed6243cacdd1f3f39ee4daeb44f790aa7842fb60d0abb1` |
| `fold_5/manifest.json` | 18913 | `cce2620f7ed07da2fdbdbdf65c12ae14dda90c4e74bf6213921a15c24d2276c8` |
| `fold_6/predictions.npz` | 135401586 | `97fcb871b20e71b473e90512536c02e5f8fd0214008ca461541d425d7d1a2ad3` |
| `fold_6/metrics.json` | 3411 | `9cb3d11e56886ce04bcf889d64a8ad582019df3163c787442c8a250f33bb9c49` |
| `fold_6/manifest.json` | 18971 | `d8f90344e119343884522a106a027e1ef8d3ee3ead27143ab91368981ba617da` |
| `diagnostic/predictions.npz` | 45265120 | `4f74fd06977dd27342484a5f4cc85aa53b4fc748167d8c7b071a4b7b8e4f94f5` |
| `diagnostic/metrics.json` | 3392 | `ce15940b89f887d190ca86dbcd6ae0796de8769e773b5d136f5e6f4b25cb7dae` |
| `diagnostic/manifest.json` | 18864 | `fa6dc57a3c6ce8038b9bb6463ce723e1ef3ee282ea30a9fce936ff72c12e8b5d` |
| `predictions.npz` | 604108886 | `c53418e40747423c475cabe7195c8ec2ecba637e4cd436aade4ce0985cb16c83` |
| `manifest.json` | 9362 | `1cbaca099912cf7f7dee3f2c9c577f9519f8f8b9109767dc44eee97e844f62c4` |
| `metrics.json` | 2953 | `7b113065d441d55e77606477e871c2e674b313f4853f8ae3f209379f005d7878` |

