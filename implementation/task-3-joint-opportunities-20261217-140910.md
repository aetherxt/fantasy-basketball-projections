# Task 3: Joint rank-reordering simulator and opportunity-based steals/blocks

**Date:** 2026-12-17 (UTC timestamp `20261217-140910`)
**Scope:** Task 3 of `plan/next-model-improvements.md` only. Task 4 was not started; `plan/next-model-improvements.md`, legacy plan files, and earlier implementation documents were not edited.

## Summary

- Added an optional joint simulator candidate (`joint-rank-reorder-1`) that preserves the verified Gamma–Poisson single-stat count marginals while restoring dependence between points, rebounds, assists, steals, and blocks through role/minutes-weighted historical donor games. Every line is validated and every draw is scored with league weights including double-double, triple-double, 40/50-point, 15-assist, and 20-rebound bonuses.
- Added a point-in-time chronological replay for the joint candidate. On the 156-case Dec 2–15, 2026 block, `joint` and a 50/50 `blend` both **worsened** CRPS and strict beat Brier score relative to the current published configuration; `countOnly` improved CRPS but worsened strict beat Brier. The predeclared gate failed, so the default model was kept unchanged and the candidate is exposed as opt-in/metadata only.
- Added archive opportunity features (`opportunity-events-1`) from regular-season `game_events` and `team_game_logs` for live-ball turnovers (steals) and near-rim field goals <= 4 feet (blocks), stored compactly in a versioned `opportunity_features` table with source, observation date, `available_from`, and `computed_at` metadata.
- Added role-pooled per-minute Gamma–Poisson baseline vs opportunity-exposure evaluation (`opportunity-rates-1`), grading P(1+) and P(2+) separately with Brier and log scores plus reliability bins and calibration-in-the-large. On 300 paired player-games per stat from Dec 1–15, 2026, opportunity exposure improved all steal metrics modestly and worsened all block metrics. The default count model was retained; rebound chances and potential assists remain blocked because the credited play-by-play feed does not contain player-level rebound-chance tracking or pass events to missed shots.

## What changed

### Part A — joint simulator

- `fantasy_projections/joint.py` (new)
  - `JOINT_VERSION = "joint-rank-reorder-1"`.
  - `rank_reorder_lines()` keeps the exact marginal multiset of each channel while using donor rank orders for `pts`, `reb`, `ast`, `stl`, `blk` (and minutes). Shooting blocks are permuted together and points recomputed from makes; `(oreb, dreb)` pairs are permuted together and `reb` recomputed.
  - `validate_line()` enforces non-negative integer counts, `fgm <= fga`, `fg3m <= fg3a`, `fg3m <= fgm`, `ftm <= fta`, `pts = 2*(fgm-fg3m) + 3*fg3m + ftm`, and `reb = oreb + dreb`.
  - `blend_lines()` selects whole coherent draws from current or joint components.
  - `metadata()` reports version, availability, default-off status, application status, mode, blend weight, channels, `countStats`, donor weighting, dependence scope, reason, and application scope.
- `fantasy_projections/model.py` (modified)
  - `forecast()` accepts `joint_config` (or `calibration["jointSimulator"]`) with `enabled` and `mode` (`joint`/`blend`) plus optional `blendWeight`; default behavior is unchanged and `DEFAULT_ENABLED = False`.
  - Joint draws use the same marginal-draw RNG stream as the count-only/current arms for paired comparison, then are rank-reordered; blends reproduce the current structured stream with the same seed and draw mixture.
  - Every draw is scored through `model.score`, so all stacking bonuses and double/triple-double terms are applied. When active, joint draws feed fantasy-score and stat quantiles/rare-event odds.
  - Forecast output always includes a `jointSimulator` object (including `modelVersion`) and adds `JOINT_RANK_REORDER_APPLIED` / `JOINT_CURRENT_BLEND_APPLIED` reason codes when active.
- `fantasy_projections/joint_validation.py` (new)
  - Read-only chronological replay on a supplied database path, with predeclared gate constants, frozen league-scaled threshold grid from played games strictly before the evaluation start plus reference threshold, and arms `current`, `countOnly`, `joint`, `blend`.
  - Reports CRPS, median MAE, 50%/80% coverage and width, mean strict `FPTS > scoreToBeat` Brier over the frozen grid + reference, per-threshold beat Brier, paired differences vs `current`, and gate results.
- `fantasy_projections/openapi.json` (modified)
  - Added the `jointSimulator` forecast property and joint reason-code documentation.

### Part B — opportunity features for steals and blocks

- `fantasy_projections/opportunities.py` (new)
  - Versions: `FEATURE_VERSION = "opportunity-events-1"`, `MODEL_VERSION = "opportunity-rates-1"`, source `billmill-nba-archive:game_events+team_game_logs+player_game_logs`.
  - Definitions:
    - Live-ball turnover for steals: `Turnover` event with `sub_type` `Bad Pass` or `Lost Ball`. Out-of-bounds variants, offensive fouls, travels, shot clock, and other dead-ball violations are excluded. Explicit archive `STEAL (N STL)` credits are counted separately for reconciliation.
    - Near-rim shot for blocks: field-goal event (`is_field_goal = true`) with `shot_distance <= 4` feet; made and missed attempts both count.
    - Availability: observation date + 1 day at `12:00:00+00:00` (conservative post-game UTC timestamp). Replay filters `available_from <= origin`.
  - Raw Parquet (`game_events`, `team_game_logs`, and related tables via `sources.TABLES`/`sources.archive_files`) is streamed from the auto-deleted temporary archive directory; only compact feature rows and metadata are stored in SQLite.
  - `derive_event_features()` produces per-team-game counts, per-100 rates, opponent exposure fields, source/observedDate/availableFrom/computedAt/version/season, and evidence totals.
  - Storage: `opportunity_features` table (`game`, `team`, `date`, `feature_version`, `available_from`, `source`, `computed_at`, gzip JSON `body`) with team/available and date indexes, plus `inputs` metadata key `opportunity_features:<feature_version>:<season>` containing definitions, source, computedAt, cutoff, and extraction evidence.
  - Role pooling and modeling: `role_bucket()` from prior played rows; `posterior_rate()` empirical-Bayes Gamma–Poisson with role-pooled cohort prior for `basis="minutes"` (per-minute baseline, exposure `minutes/48`) and `basis="opportunity"` (opponent opportunity exposure). `rolling_opportunity()` uses only opponent team features available at the target origin, within 15 games / 60 days and >= 5 games; `forecast_rare_event()` produces paired per-minute baseline and opportunity draws using training observations strictly before the target date and available by the origin.
  - Metrics: `rare_event_metrics()` returns P(1+), P(2+), Brier, and binary log score separately; `calibration_table()` gives 5-bin reliability and calibration-in-the-large; `count_crps()` also reports count CRPS.
  - Blocker documentation: `REBOUND_ASSIST_BLOCKER` records that rebound chances (credited `Rebound` action rows only, no player-level chance/tracking data) and potential assists (no `Pass` action rows; assists only in `Made Shot` descriptions) are not derivable; per-minute Gamma–Poisson baselines are retained for rebounds and assists.
  - CLI entry point: `python3 -m fantasy_projections.opportunities --db ... --seasons 2027 [--cutoff YYYY-MM-DD] [--archive-dir DIR]`.
- `fantasy_projections/opportunity_validation.py` (new)
  - Point-in-time replay with `OPPORTUNITY_VALIDATION` predeclaration: target date T uses origin `T00:00:00+00:00`; training observations are strictly before T and available by origin; target opponent exposure uses rolling pregame opponent rates (never target-game features); same paired player-games for baseline and opportunity arms.
  - Reports feature metadata, definitions, context/availability, sample sizes, per-stat metrics, paired differences, calibration tables, lower-Brier case counts, support inspection, and stored feature metadata.
- `fantasy_projections/service.py` (modified)
  - Added `opportunity_features`, its two indexes, and `inputs` schema creation to `connect()` for local persistence.
- `fantasy_projections/test_projections.py` (modified)
  - Added `JointAndOpportunityTest` with 10 unit tests covering rank-order marginal preservation, positive/negative dependence restoration, full-line validation rejection cases, bonus/stacking scoring, blend coherence, default forecast unchanged + joint metadata/reason codes, event classification/derivation/evidence/cutoff, versioned DB storage and `as_of` filtering, future-feature/future-observation isolation, rare-event metrics/calibration/role pooling, paired validation, and strict beat metric helpers.
- `README.md` (modified)
  - Documented user-facing commands, additive metadata fields, versions, validation workflow on temporary database copies, raw-Parquet handling, and blocker/default-unchanged decisions.

## Reproduce

Unit tests:

```sh
python3 -m unittest fantasy_projections.test_form fantasy_projections.test_projections -q
```

Point-in-time validation on a temporary copy (never writes the production database; raw archive Parquet is temporarily downloaded and discarded by `sources.archive_files`):

```sh
tmpdir=$(mktemp -d /tmp/opencode/task3-XXXXXX)
cp data/player-projections.sqlite3 "$tmpdir/db.sqlite3"
python3 -m fantasy_projections.joint_validation --db "$tmpdir/db.sqlite3"
python3 -m fantasy_projections.opportunities --db "$tmpdir/db.sqlite3" --seasons 2027
python3 -m fantasy_projections.opportunity_validation --db "$tmpdir/db.sqlite3"
rm -rf "$tmpdir"
```

The live replay below used `extract_archive_features(db, [2027])` with no cutoff (equivalent compact features: 790 rows through 2026-12-16). A CLI smoke test with `--cutoff 2026-12-15` produced 764 rows / 382 games through 2026-12-15 and stored metadata correctly. Production DB SHA-256 remained `9227229d832aac1db2bb340a8b8c070356d2064efcc167996cfef641444fd5bf` (75,935,744 bytes, mtime 2026-12-17 20:48:12 +0800).

## Real validation results

### Part A — joint simulator replay

- Model version under test: `quarter-role-closing-6`; joint version `joint-rank-reorder-1`.
- Calibration config loaded from `validation:37f110a6426b573b:quarter-role-closing-5`; published `countStats: []`, `boxScoreCountStats: ["oreb","dreb","ast","stl","blk"]`, `matchupEnabled: true`, `historicalWeight: 0`, frozen shared empirical rank CDF present. Role state and closing probability inputs were held at the replay baseline (not applied) so all arms share identical cases, profiles, matchup context, scoring weights, and frozen CDF.
- Evaluation block: **2026-12-02 through 2026-12-15** (same block as the saved holdout).
- Sample: **156 paired player-games**, **128 players**, **12 dates**, **96 draws/forecast**, all 156 matchup-applied; `jointAppliedCases = 156`, `blendAppliedCases = 156`.
- Frozen thresholds: grid `[10.45, 16.4, 19.8, 22.25]` (actual FPTS quantiles .50/.75/.85/.90 from 33,536 played games strictly before 2026-12-02) plus reference `22.0`. Strict beat rule: `FPTS > scoreToBeat` (ties are not beats).
- Gate rule: promote a candidate only if it strictly lowers mean CRPS and mean strict beat Brier (averaged over the four grid thresholds plus the reference) vs `current` on identical cases; mixed/tie results keep the default.

| Arm | CRPS | Median MAE | 50% coverage | 50% width | 80% coverage | 80% width | Mean strict beat Brier | Reference (22) beat Brier |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `current` | 3.08869 | 4.46987 | 0.47436 | 7.52580 | 0.80769 | 14.13862 | 0.10083 | 0.06969 |
| `countOnly` | 3.07073 | 4.38446 | 0.49359 | 8.17220 | 0.85897 | 15.45465 | 0.10281 | 0.07434 |
| `joint` | 3.11792 | 4.40833 | 0.44231 | 7.75000 | 0.81410 | 14.93942 | 0.10304 | 0.07351 |
| `blend` (50/50) | 3.10188 | 4.43910 | 0.46795 | 7.60056 | 0.80769 | 14.42212 | 0.10270 | 0.07344 |

Paired changes vs `current`:

| Arm | CRPS delta | Mean beat Brier delta | Reference Brier delta | 50% coverage delta | 80% coverage delta | Gate |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| `countOnly` | -0.01796 | +0.00198 | +0.00465 | +0.01923 | +0.05128 | Failed (beat Brier worse) |
| `joint` | +0.02923 | +0.00221 | +0.00382 | -0.03205 | +0.00641 | Failed (both primary metrics worse) |
| `blend` | +0.01319 | +0.00186 | +0.00375 | -0.00641 | 0.00000 | Failed (both primary metrics worse) |

**Gate decision:** no candidate passed both primary metrics. `promotedCandidate = null`; `DEFAULT_KEPT_NO_CANDIDATE_PASSED_BOTH_PRIMARY_METRICS`. The joint simulator remains optional (`DEFAULT_ENABLED = False`); default published behavior is unchanged. The joint unit test shows marginals preserved and signed dependence restored on synthetic donor data; the empirical gate shows that restored dependence plus bonus scoring did not improve this date block's fantasy-score distribution or strict beat odds.

### Part B — opportunity features and rare-event replay

Archive extraction evidence for regular-season 2027 (`game_id` prefix `002`, no cutoff):

- 790 compact team-game feature rows from **395 games** across **2026-10-20 to 2026-12-16**.
- 202,902 raw event rows; 69,136 field-goal events with **0 missing shot distances**.
- 11,964 turnovers classified as 6,555 live-ball and 5,409 dead-ball; explicit credits: 6,454 steals and 3,841 blocks.
- 24,010 near-rim field-goal attempts (`shot_distance <= 4`).
- Stored metadata key: `opportunity_features:opportunity-events-1:2027`; each feature row carries `featureVersion`, `source`, `observedDate`, `availableFrom`, `computedAt`, counts, and per-100 rates.

Replay setup and sample:

- Evaluation block: **2026-12-01 through 2026-12-15**, origin `T00:00:00+00:00` for target date T.
- 8,229 training observations built per stat; 1,673 eligible candidate player-games, all 1,673 with opponent rolling history (rolling availability 1,673 available / 0 unavailable for both stats; 0 unavailable during evaluation).
- Selected **300 paired cases per stat** (spread across 13 dates, 218 players), 200 draws/forecast, minimum 8 prior player games, opponent rolling window 15 games within 60 days and at least 5 prior games.
- Baseline: role-pooled per-minute Gamma–Poisson (`minutes/48` exposure). Candidate: role-pooled empirical-Bayes Gamma–Poisson using pregame opponent rolling live-ball-turnover rate per 100 (steals) or near-rim FGA rate per 100 (blocks) times `minutes/48`.

Steals (`stl`): 300 cases; actual >=1: 143 (0.47667), actual >=2: 51 (0.17000).

| Arm | P(1+) | P(2+) | Brier(1+) | Brier(2+) | Log score(1+) | Log score(2+) | Count CRPS | Calibration-in-large(1+) | Calibration-in-large(2+) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Per-minute baseline | 0.48607 | 0.19350 | 0.23478 | 0.13307 | 0.66267 | 0.43397 | 0.46946 | +0.00940 | +0.02350 |
| Opportunity candidate | 0.48207 | 0.19065 | 0.22767 | 0.13039 | 0.64655 | 0.42180 | 0.46076 | +0.00540 | +0.02065 |
| Opportunity − baseline | -0.00400 | -0.00285 | **-0.00712** | **-0.00268** | **-0.01612** | **-0.01217** | **-0.00870** | -0.00400 | -0.00285 |

Opportunity candidate had lower Brier on 161/300 cases for P(1+) and 160/300 for P(2+); it improved all reported metrics for steals.

Blocks (`blk`): 300 cases; actual >=1: 84 (0.28000), actual >=2: 23 (0.07667).

| Arm | P(1+) | P(2+) | Brier(1+) | Brier(2+) | Log score(1+) | Log score(2+) | Count CRPS | Calibration-in-large(1+) | Calibration-in-large(2+) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Per-minute baseline | 0.33612 | 0.10050 | 0.18411 | 0.06219 | 0.55272 | 0.22857 | 0.28508 | +0.05612 | +0.02383 |
| Opportunity candidate | 0.33598 | 0.10202 | 0.18566 | 0.06304 | 0.56306 | 0.23348 | 0.28980 | +0.05598 | +0.02535 |
| Opportunity − baseline | -0.00013 | +0.00152 | **+0.00154** | **+0.00086** | **+0.01034** | **+0.00491** | **+0.00472** | -0.00013 | +0.00152 |

Opportunity candidate had lower Brier on 138/300 cases for P(1+) and 146/300 for P(2+); it worsened all reported metrics for blocks.

Support inspection and blockers:

- Regular-season 2027 archive inspection: 41,816 `Rebound` action rows (34,262 with credited `REBOUND (Off:.. Def:..)` descriptions), **0 `Pass` action rows**, 20,713 descriptions with an assist suffix, 31,864 made field-goal rows, and 37,272 missed field-goal rows. Rebound rows are credited rebound events only, with shot `x`/`y` coordinates but no player-level rebound-chance/tracking data. Assists appear only on made shots and there are no pass events to missed shots.
- **Rebound chances:** unavailable/not derived; current per-minute Gamma–Poisson baseline retained for offensive/defensive rebounds.
- **Potential assists:** unavailable/not derived; current per-minute Gamma–Poisson baseline retained for assists.
- **Default decision:** both opportunity feature groups are evaluation-only; default count/fantasy-score models were not changed. The steal candidate showed a modest improvement but was not promoted into the default model in this task; the block candidate failed to improve every reported metric.

## Limitations and notes

- Both validations are retrospective single-date-block results with capped sample sizes (156 joint cases; 300 cases per stat out of 1,673 eligible) and fixed Monte Carlo draw counts (96 and 200). They do not establish long-run out-of-sample performance.
- The joint replay used the published frozen CDF and held role-state/closing-probability inputs at baseline to isolate the count-model/joint effect; it did not re-tune calibration or run the optional shared-factor comparator.
- Historical rank reordering uses the player's role/minutes/recency/team-weighted donor profile; discrete rank ties are broken randomly. All reordered lines pass validation, and all scored draws include all bonuses.
- Opportunity training outcomes come from the existing local `appearances` (archive player game logs), while feature extraction uses archive `team_game_logs` and `game_events`; no second external provider was added. The conservative `date + 1 day 12:00 UTC` availability means a target game at midnight UTC cannot use the immediately preceding day's feature; rolling opponent rates therefore cover earlier available games only, which is leak-safe.
- Raw archive Parquet was processed only in temporary storage and all validation/import operations used temporary database copies; the production database was not modified. Temporary replay directories and files were removed before completion.

## Tests

Command: `python3 -m unittest fantasy_projections.test_form fantasy_projections.test_projections -q`

Result: **67 tests passed** (33 in `test_form.py`, 34 in `test_projections.py`, including 10 new `JointAndOpportunityTest` tests covering both parts, validation helpers, and metadata/persistence). The production database hash was rechecked after testing and remained unchanged.
