# December 16-29, 2026 evaluation scorecard (diagnostic)

**Status: retrospective diagnostic only. No activation; no release-gate claim.**

## Inputs

- Freeze manifest: `implementation/evaluation-run-20261229/dec16-29/freeze.json` (SHA-256 `3efada0725218d81be1d2d930ecc61575e556cc6a37a85d1d32ab445379c7281`)
- Training cutoff: `2026-12-16T11:59:59.999999+00:00`
- Test target dates: `2026-12-16` through `2026-12-29`
- Test dataset: `data/eval/20261229/dec16-29/test-dataset`
- Private DB: `data/eval/20261229/dec16-29/working/coverage.sqlite3` (SHA-256 `af3dfb9077372fdd2f6a40fff18cbf3cdc76a9b9d8d346f741a1f0af7b35493d`)

## Case coverage and outcomes

- Eligible cases: 5139
- Authoritative played cases: 2192
- Headline common-all-arm cases: 2189
- Outcome states: `{'provisional_played': 2206, 'verified_dnp': 741, 'authoritative_played': 2192}`
- Target-date counts: `{'2026-12-17': 76, '2026-12-18': 300, '2026-12-19': 198, '2026-12-20': 508, '2026-12-21': 496, '2026-12-22': 150, '2026-12-23': 1170, '2026-12-25': 402, '2026-12-26': 609, '2026-12-27': 918, '2026-12-28': 312}`

### Per-arm coverage

| Arm | Present | Verified played | Evaluated | Headline |
|---|---:|---:|---:|---:|
| released | 5108 | 2192 | 2189 | 2189 |
| direct | 5108 | 2192 | 2189 | 2189 |
| forest | 5139 | 2192 | 2192 | 2189 |
| composed | 5139 | 2192 | 2192 | 2189 |
| recent | 5139 | 2192 | 2192 | 2189 |

## Common headline scorecard

Common cases: **2189**; distinct outcomes: **937**; ISO weeks: **3**.

| Arm | CRPS | Median MAE | Cov50 | Cov80 | Width50 | Width80 | Mean Brier |
|---|---:|---:|---:|---:|---:|---:|---:|
| released | 3.029467 | 4.253403 | 0.4801 | 0.7661 | 7.0719 | 13.6395 | 0.106241 |
| direct | 2.999246 | 4.287908 | 0.5103 | 0.8269 | 7.3069 | 14.0301 | 0.106243 |
| forest | 3.045548 | 4.333029 | 0.5053 | 0.8068 | 7.3080 | 13.7728 | 0.107965 |
| composed | 2.963634 | 4.216640 | 0.4545 | 0.7529 | 6.3964 | 11.9967 | 0.106196 |
| recent | 3.209561 | 4.505231 | 0.4655 | 0.7597 | 7.2401 | 13.6031 | 0.115684 |
| frozen_blend | 2.963490 | 4.241797 | 0.5002 | 0.8013 | 6.9653 | 13.2286 | 0.105691 |

Paired CRPS differences (arm minus released, ISO-week-block bootstrap, 2,000 replicates, seed 20261220):

| Arm | Point | 95% CI |
|---|---:|---|
| direct | -0.030221906317810632 | [-0.11521788141309662, -0.011152892599151594] |
| forest | 0.016080385949634558 | [-0.06075935410961696, 0.03969761986253412] |
| composed | -0.06583363929912346 | [-0.14504255220079, -0.022215755965358484] |
| recent | 0.18009363958464153 | [0.04684007404760007, 0.2139040886545885] |
| frozen_blend | -0.06597775590207101 | [-0.14735019576253386, -0.048018902701046265] |

## Gate status

The existing release gate requires at least 500 distinct played outcomes over at least 8 ISO weeks in development, an authoritative released comparator, confirmation/holdout evidence, and verified Lock-In evidence. This short window does not satisfy those minima; all arms are therefore non-activation evidence.

`gateStatus` is recorded in full in the JSON scorecard. Activation allowed: **false**.

## Role-HMM ablation (released model)

- Paired cases: 2189; distinct outcomes: 937; ISO weeks: 3
- Role-on FPTS CRPS: 3.029467; role-off: 3.033779; paired CRPS difference: -0.004312025102429754 (95% CI -0.00547965631074318..0.0024276208212208827)
- Role-on minutes median MAE: 5.075394; role-off: 5.194939; paired difference: -0.11954583523678991 (95% CI -0.21668170103092899..-0.09689593301435515)
- Role-applied cases: 2189; HMM-available: 2189; role status counts: `{'applied': 2189}`
- One-game spikes: 59; upward revisions: 12; false breakouts: 0; rate among upward revisions: 0.0
- Role-change lag (days from documented change to origin): `{'cases': 1049, 'min': 1, 'median': 14.0, 'max': 322}`
- Per-origin HMM application is in `scorecard.json` under `roleHmmAblation.perOriginHmmApplication`.

## Reproduction

```bash
cd /home/aether/Documents/fantasy/fantasy-projections
PYTHONDONTWRITEBYTECODE=1 fantasy_projections/.venv/bin/python implementation/scripts/stage2_live_capture_20261228.py --mode prepare --working-db data/eval/20261229/dec16-29/working/coverage.sqlite3 --run-root data/eval/20261229/dec16-29/refresh-runs
PYTHONDONTWRITEBYTECODE=1 fantasy_projections/.venv/bin/python -m fantasy_projections ml build-features --db data/eval/20261229/dec16-29/working/coverage.sqlite3 --start 2026-12-16 --end 2026-12-29 --scoring primary --origins 3 --output data/eval/20261229/dec16-29/test-dataset
PYTHONDONTWRITEBYTECODE=1 fantasy_projections/.venv/bin/python implementation/scripts/eval_dec16_29_predict_challengers.py
PYTHONDONTWRITEBYTECODE=1 fantasy_projections/.venv/bin/python implementation/scripts/eval_dec16_29_predict_released.py
PYTHONDONTWRITEBYTECODE=1 fantasy_projections/.venv/bin/python implementation/scripts/eval_dec16_29_grade.py
```

Detailed metrics, gate checks, paired bootstraps, cohort tables and hashes are in `scorecard.json`.
