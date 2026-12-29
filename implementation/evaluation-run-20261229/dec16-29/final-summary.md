# December 16-29, 2026 evaluation summary

**Status:** retrospective diagnostic only. No activation or release-gate claim.
The run is fixed to `2026-12-16..2026-12-29`. As of the refresh cutoff,
`2026-12-29` had nine scheduled games and zero verified finals, so those games
are pending and are not in the scored sample. All scored finals are dated
`2026-12-17..2026-12-28`.

## Frozen run

- **Training cutoff:** `2026-12-16T11:59:59.999999+00:00`; training labels are
  all dated `<= 2026-12-15`.
- **Evaluation window:** `2026-12-16..2026-12-29`, with lead offsets
  `[1, 3, 7]` days: the primary lead is one day, with secondary three- and
  seven-day leads. Every origin is `targetDate - lead` at `12:00 UTC`, strictly
  after the training cutoff and before the target date/tipoff.
- **Training inputs:** `data/eval/20261227/v2-diagnostic-full`; manifest
  `3c5cc071c5e38d51290036be7872b47c962f1bae3257e01891012f1108b6d580`, features
  `3343a1d029e687d52f91e76e0db873b7ffa2d250d0052b9e046b1767925ef16d`.
- **Scoring:** Sleeper primary weights, scoring version
  `37f110a6426b573b`, league `1411448359499075584`.
- **Released comparator:** `quarter-role-closing-6`, reproduced through the
  production-equivalent released path with `role-hmm-4` inside the model. The
  role ablation's two arms differ only in `include_role` (enabled vs disabled).
- **Challengers:** direct `part2-task2-direct-quantile-2`, forest
  `part2-task3-forest-weighted-box-lines-2`, composed
  `part2-task7-real-heads-dec16-29-1`.
- **Frozen blend:** extended four-arm score mixture with weights
  `direct=0.43096811210011515`, `forest=0.14314790925872772`,
  `recent=0.03663165295632291`, `composed=0.3892523256848343`; the recent
  component is fitted only through the training cutoff.
- **Final freeze manifest:** `freeze.json`, SHA-256
  `3efada0725218d81be1d2d930ecc61575e556cc6a37a85d1d32ab445379c7281`.
  The manifest records all fitted artifact hashes and the frozen settings.
- **Code note:** the first refresh attempt failed with `KeyError: 'origin'`
  because a grading-summary local shadowed the outer origin evidence used for
  the next player's forecast. Commit `a2a8c85` renames that local and adds a
  regression test; the refresh was rerun successfully. The composed-predictor
  change in commit `6da2f3f` only parallelized deterministic prediction. No
  fitted model or scoring setting changed after the freeze.

## Source and result verification

- Successful private refresh run `20261229T070133610379Z`: started
  `2026-12-29T07:01:34Z`, refresh elapsed `2978.219s`, finished
  `2026-12-29T07:51:13Z`.
- Working database:
  `data/eval/20261229/dec16-29/working/coverage.sqlite3`, SHA-256
  `af3dfb9077372fdd2f6a40fff18cbf3cdc76a9b9d8d346f741a1f0af7b35493d`, SQLite
  `quick_check=ok`.
- Main database was unchanged: SHA-256
  `3b8ae1819d50515bc90b14da9da36d4eda9c64871c50eab850010fc5bb916693`.
- Source fetch log: 19 entries, 0 failures, retained at
  `refresh-source-fetch-log.json` (SHA-256
  `ec621f11483a9ad7d41c0ca054bb7ff811c32fa2a5e550cd0f3ae3ac921b649f`). It
  contains retrieval timestamps and hashes for the Sleeper/scoring reads, NBA
  schedule, injury report, and both archive seasons.
- Refresh source summary: 2026 and 2027 archives imported with status `ok`;
  primary injury feed was `unavailable_observed_after_cutoff` while historical
  injury evidence was verified/accepted; schedule boundaries were not verified
  (`boundaryRevisionId=null`); recent finals catch-up was not needed.
- **Game coverage:** 108 scheduled games dated December 16-29. All 99 games
  dated December 16-28 are `verified_final` with 0 stale rows. Nine December 29
  games are scheduled but have 0 verified finals, so they are pending.
- **Coverage revision audit:** 108 final-game coverage revision rows, one per
  game in the window; no game has more than one revision, and
  `final_coverage_conflicts` is empty. Thus there are no disputed or corrected
  finals in this window; December 29 is pending.
- **Per-game audit:** `official-game-audit.json` lists all 108 scheduled games
  with official game ids, tipoffs, matchups, final-coverage states, player
  box-score row counts/hashes, and team points computed from the verified
  box-score rows. It records 0 games with missing players, 0 with unresolved
  reasons, 0 stale finals, 0 conflicts and 0 games with multiple coverage
  revisions; the nine December 29 game ids and tipoffs are listed as pending.
  Forty-nine of the 99 verified-final games have optional discipline status
  `unverified`; this is the result-evidence gap that leaves their played
  outcomes provisional under the shared classifier.
- Player coverage for games dated December 16-28: 2,163 `verified_played` and
  365 `verified_dnp`.
- **Strict authoritative scoring sample:** the shared classifier leaves 1,058
  authoritative played outcomes, 1,105 provisional played outcomes, and 365
  verified DNP outcomes across all 2,528 test outcomes. For the 5,139 eligible
  cases (2,189 distinct outcomes), the states are 2,192 authoritative cases
  (938 outcomes), 2,206 provisional cases (923 outcomes), and 741 verified-DNP
  cases (328 outcomes). The common headline set is 2,189 cases / 937 distinct
  authoritative outcomes after matching all arms.
- **Availability flags:** all 7,584 test cases are retrospective `fallback`
  coverage and have origin schedule unavailable; opponents are missing at every
  origin. Team identity came from origin history (5,199 cases), origin trade
  event (2,306), or is missing (79). Origin identity was certified for 7,505
  cases; 63 are ambiguous and 16 unknown identity. The feature builder marks
  191 cases as grading-record exclusions (63 origin-roster ambiguous, 112 team
  changed/roster unavailable, 79 team unavailable); 49 of those (19 outcomes)
  are in the common headline set. These are flagged, retained under the frozen
  retrospective canonical-outcome eligibility rule, and are not authoritative
  production evidence.
- **Saved forecasts:** the pre-December-29 snapshots use older model versions
  (`quarter-ensemble-1`, `quarter-conditional-1..4`, `quarter-role-closing-5`).
  The only `quarter-role-closing-6` saved snapshot was issued
  `2026-12-29T07:01:34Z` and targets December 29-January 10; December 29 finals
  are pending. No saved current-version forecast has verified outcomes, so none
  was combined with the reconstructed challenger cases.

## Matched cases and exclusions

- 7,584 built test cases; 5,139 eligible (target dates December 17-28, after the
  origin cutoff and before tipoff). 2,445 cases were excluded solely because
  their origin was not strictly after the training cutoff.
- December 16 has no eligible horizons. December 17-18 keep only the one-day
  horizon; December 19-22 keep the one- and three-day horizons; December 23-28
  keep all three. Counts by target date are in `source-verification.json`.
- December 29 was not scored because no final was verified.
- Arm presence: direct 5,108 (31 coverage-unusable), released 5,108 (31
  unavailable), forest 5,139, composed 5,139, recent 5,139.
- Headline common set: **2,189 cases, 937 distinct authoritative outcomes, three
  ISO weeks (`2026-W51`, `2026-W52`, `2026-W53`)**.

## Main scorecard

Common headline cases: **2,189**; distinct outcomes: **937**; ISO weeks: **3**.

| Arm | CRPS | Median MAE | Cov50 | Cov80 | Width50 | Width80 | Mean Brier |
|---|---:|---:|---:|---:|---:|---:|---:|
| released | 3.029467 | 4.253403 | 0.4801 | 0.7661 | 7.0719 | 13.6395 | 0.106241 |
| direct | 2.999246 | 4.287908 | 0.5103 | 0.8269 | 7.3069 | 14.0301 | 0.106243 |
| forest | 3.045548 | 4.333029 | 0.5053 | 0.8068 | 7.3080 | 13.7728 | 0.107965 |
| composed | 2.963634 | 4.216640 | 0.4545 | 0.7529 | 6.3964 | 11.9967 | 0.106196 |
| recent | 3.209561 | 4.505231 | 0.4655 | 0.7597 | 7.2401 | 13.6031 | 0.115684 |
| frozen_blend | 2.963490 | 4.241797 | 0.5002 | 0.8013 | 6.9653 | 13.2286 | 0.105691 |

Strict-threshold Brier scores for the same common set (FPTS thresholds
10.6, 16.5, 19.95 and 22.35):

| Arm | Brier@10.6 | Brier@16.5 | Brier@19.95 | Brier@22.35 | Mean Brier |
|---|---:|---:|---:|---:|---:|
| released | 0.157161 | 0.120051 | 0.088855 | 0.058899 | 0.106241 |
| direct | 0.156878 | 0.122254 | 0.087575 | 0.058265 | 0.106243 |
| forest | 0.160353 | 0.122781 | 0.089715 | 0.059011 | 0.107965 |
| composed | 0.152660 | 0.124099 | 0.089266 | 0.058757 | 0.106196 |
| recent | 0.171777 | 0.132456 | 0.096930 | 0.061573 | 0.115684 |
| frozen_blend | 0.154536 | 0.122083 | 0.088042 | 0.058104 | 0.105691 |

Paired CRPS differences versus released (arm minus released; negative is better;
ISO-week-block bootstrap, 2,000 replicates, seed `20261220`):

| Arm | Point | 95% CI |
|---|---:|---|
| direct | -0.030222 | [-0.115218, -0.011153] |
| forest | +0.016080 | [-0.060759, +0.039698] |
| composed | -0.065834 | [-0.145043, -0.022216] |
| recent | +0.180094 | [0.046840, 0.213904] |
| frozen_blend | -0.065978 | [-0.147350, -0.048019] |

These are short-window diagnostic comparisons. Direct, composed and the frozen
blend have point CRPS improvements over released whose week-block intervals
exclude zero in this sample, but the sample is only 937 outcomes over three ISO
weeks and the comparator is a reconstructed historical reference. Forest's
interval includes zero, and `recent` is clearly worse. No arm is activation
evidence.

### Gate status

All arms: `gatePass=false`, `activationAllowed=false`. The existing release
gate fails for every arm because the comparator is classified
`historically_reconstructable_reference` (not verified production), only three
ISO weeks are covered against the eight-week minimum, and there is no
confirmation/holdout or verified contemporaneous Lock-In evidence. The 937
distinct outcomes do satisfy the 500-outcome minimum. Additional arm-specific
fails:

- **direct:** misses the 1% CRPS-improvement threshold (observed +0.9976%).
- **forest:** fails the CRPS-bootstrap, CRPS-improvement and strict-Brier checks.
- **composed:** fails the 50% coverage-error deterioration tolerance.
- **recent:** fails the bootstrap, CRPS-improvement and strict-Brier checks.
- **frozen_blend:** passes the primary CRPS/coverage/Brier checks but still
  fails the comparator, week, holdout and Lock-In requirements.

## Role-HMM ablation

Paired on the same **2,189 cases / 937 outcomes / three ISO weeks** already in
the headline common set. Role-on and role-off used the same case identities,
origins, input revisions, seeds, scoring and calibration. All 2,189 paired
cases had the role HMM available and the role signal applied.

| Metric | Role on | Role off | On minus off (95% CI) |
|---|---:|---:|---:|
| FPTS CRPS | 3.029467 | 3.033779 | -0.004312 [-0.005480, 0.002428] |
| FPTS median MAE | 4.253403 | 4.252832 | +0.000571 [-0.025581, 0.003469] |
| FPTS 50% coverage | 0.480128 | 0.516674 | -0.036546 [-0.054264, -0.031699] |
| FPTS 80% coverage | 0.766103 | 0.800365 | -0.034262 [-0.038876, 0.0] |
| FPTS 50% width | 7.071859 | 7.378929 | -0.307069 [-0.361469, -0.178585] |
| FPTS 80% width | 13.639520 | 14.155503 | -0.515982 [-0.682191, -0.279341] |
| Minutes median MAE | 5.075394 | 5.194939 | -0.119546 [-0.216682, -0.096896] |
| Minutes 50% coverage | 0.315669 | 0.385564 | -0.069894 [-0.100775, -0.064593] |
| Minutes 80% coverage | 0.576062 | 0.667885 | -0.091823 [-0.108527, -0.085052] |
| Minutes 50% width | 4.905054 | 6.237726 | -1.332672 [-1.573887, -1.280147] |
| Minutes 80% width | 9.589112 | 12.432695 | -2.843583 [-3.053122, -2.334005] |

The role-on arm narrows both fantasy-point and minutes intervals and lowers
minutes median MAE, but the interval coverage falls materially. Fantasy-point
CRPS and median MAE are essentially unchanged, with both paired intervals
including zero. On this window the role signal improves minute point accuracy
without producing a clear fantasy-point improvement, and its narrower intervals
undercover.

### Role cohorts and false breakouts

All cohorts are matched to the authoritative paired sample; counts in the table
are cases / distinct outcomes / ISO weeks.

| Cohort | Cases / outcomes / weeks | FPTS CRPS on / off | Minutes MAE on / off | Minutes Cov80 on / off |
|---|---:|---:|---:|---:|
| Established recent role change | 432 / 185 / 3 | 2.875 / 2.866 | 6.089 / 6.331 | 0.502 / 0.606 |
| One-game spike | 59 / 28 / 3 | 3.774 / 3.561 | 6.706 / 6.548 | 0.475 / 0.661 |
| Role change forecast day 1 | 103 / 47 / 3 | 3.702 / 3.561 | 6.449 / 6.929 | 0.485 / 0.612 |
| Role change forecast day 2 | 71 / 32 / 3 | 2.712 / 2.569 | 6.795 / 6.378 | 0.451 / 0.549 |
| Role change forecast day 3 | 39 / 16 / 3 | 2.819 / 3.181 | 7.540 / 8.077 | 0.359 / 0.564 |
| Role change forecast day 4 | 142 / 59 / 3 | 2.564 / 2.586 | 4.965 / 5.184 | 0.585 / 0.613 |
| Role change forecast day 5 | 77 / 31 / 3 | 2.522 / 2.565 | 6.296 / 6.719 | 0.494 / 0.662 |
| Rookie | 0 / 0 / - | - | - | - |
| Thin history (1-7 prior games) | 30 / 13 / 2 | 2.067 / 1.943 | 3.099 / 3.954 | 0.600 / 0.767 |

The cohorts are sparse and descriptive. Across all eligible cases, the scorecard
reports 158 thin-history cases (1-7 prior games) and 31 rookies; the
authoritative paired thin-history cohort is 30 cases / 13 outcomes and the
rookie cohort is empty. The all-eligible HMM-application audit reports 5,108
role-applied cases and 31 `unavailable_no_valid_minutes` cases; HMM state was
available for all 5,139 eligible cases. The paired headline cases were all
role-applied.

**False breakouts (one-game spike followed by failure to sustain):**

| Arm | Spike cases | Upward revisions | False breakouts | Rate among upward |
|---|---:|---:|---:|---:|
| role on | 59 | 12 | 0 | 0.0 |
| role off | 59 | 12 | 0 | 0.0 |

The role signal did not change the number of upward revisions or create false
breakouts in this sample.

**Role-change lag (days from documented change to origin):** 1,049 eligible
cases with a detected change; min 1, median 14.0, max 322. The long tail is a
reason to examine role-state persistence in a larger predeclared test, not to
change serving on this sample.

### Per-origin HMM application

Counts are over all 5,139 eligible cases, not just the 2,189 paired headline
cases. `HMM available` is the role-state availability flag; `role applied` is
the actual application; the last column is `unavailable_no_valid_minutes`.

| Origin (UTC) | Cases | HMM available | Role applied | Unavailable |
|---|---:|---:|---:|---:|
| 2026-12-16T12:00:00Z | 565 | 565 | 563 | 2 |
| 2026-12-17T12:00:00Z | 554 | 554 | 553 | 1 |
| 2026-12-18T12:00:00Z | 481 | 481 | 481 | 0 |
| 2026-12-19T12:00:00Z | 532 | 532 | 526 | 6 |
| 2026-12-20T12:00:00Z | 944 | 944 | 939 | 5 |
| 2026-12-21T12:00:00Z | 179 | 179 | 178 | 1 |
| 2026-12-22T12:00:00Z | 524 | 524 | 522 | 2 |
| 2026-12-23T12:00:00Z | 203 | 203 | 199 | 4 |
| 2026-12-24T12:00:00Z | 440 | 440 | 437 | 3 |
| 2026-12-25T12:00:00Z | 307 | 307 | 303 | 4 |
| 2026-12-26T12:00:00Z | 306 | 306 | 303 | 3 |
| 2026-12-27T12:00:00Z | 104 | 104 | 104 | 0 |

## Decision and next work

No serving-model change is recommended from this fixed three-week diagnostic,
and no arm is activation eligible. The evidence supports the following
predeclared follow-up work, not immediate serving edits:

1. **Thin histories:** test pooled per-minute opportunity estimates for
   thin-history players. Role-on improves minutes point accuracy (including
   thin histories) while fantasy-point error does not improve and the thin
   history FPTS CRPS is worse than role-off. That combination is the specific
   case in the task for pooling per-minute opportunity estimates.
2. **Interval calibration:** role-on intervals are narrower but materially
   undercovered for both fantasy points and minutes, especially for one-game
   spikes and thin histories. Recalibrate role-on dispersion/width before
   treating the narrower intervals as an improvement.
3. **Role transitions:** do not loosen one-game-spike response rules: both arms
   produced 12 upward revisions with 0 false breakouts. If transition or
   observation weighting is tested, target long persistence of old role
   changes (median 14 days, max 322 days) and validate on a larger matched
   cohort. Keep the change predeclared and separate from serving activation.

## Evidence files

- [Evaluation plan](evaluation-plan.md) — SHA-256 `935aba58e1a92a4fc933bbefbb38fef965f47c8995dda3c3d460c86455ce656b`.
- [Freeze manifest](freeze.json) — SHA-256 `3efada0725218d81be1d2d930ecc61575e556cc6a37a85d1d32ab445379c7281`.
- [Scorecard report](scorecard-report.md) — SHA-256 `52d0c4ecfe2d3acd564e984f66339d104906b17ea0b7781cb8e702538b63ff01`.
- [Scorecard JSON](scorecard.json) — SHA-256 `54e4a3f6f036193f5386a1d476cc1024d7ee5478d2af5c1c0c515fc1c8ab6082`.
- [Source verification](source-verification.json) — SHA-256 `64627d37b8fd0207d18193323bfd74308795fcabd80394a3180b4cba1bac7e0a`.
- [Role-HMM detail](role-hmm-detail.json) — SHA-256 `81166f59007dcf1439afe42c9114b41f219c29eebe6f12087c30e364e7c68447`.
- [Primary scorecard case labels](case-labels.jsonl.gz) — SHA-256 `52167629ec7ba260b6c6662ed33211294c44edb250fd26e015f9f3a9ad1330bd`.
- [Refresh source fetch log](refresh-source-fetch-log.json) — SHA-256 `ec621f11483a9ad7d41c0ca054bb7ff811c32fa2a5e550cd0f3ae3ac921b649f`.
- [Official per-game game audit](official-game-audit.json) — SHA-256 `f91ac6ea5e4aad29035b145bee9e368073b2ffb3ec2aa97c6a47b208d2d8617f`.
- [Refresh prepare summary](refresh-prepare-summary.json); [failed first refresh summary](failed-refresh-prepare-summary.json); [test dataset manifest](test-dataset-manifest.json); [challenger prediction summary](challenger-predictions-summary.json); [released prediction summary](released-predictions-summary.json).

The full reproduction commands are in
[the scorecard report](scorecard-report.md#reproduction). The final evidence
files record the model, source, database and prediction hashes in addition to
this summary. The supplemental per-game audit can be regenerated with
`PYTHONDONTWRITEBYTECODE=1 fantasy_projections/.venv/bin/python implementation/scripts/eval_dec16_29_game_audit.py`.
