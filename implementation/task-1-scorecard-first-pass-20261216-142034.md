# First pass: strict Lock-In scoring and the prospective scorecard

This implements step 1 of [Next model improvements](../plan/next-model-improvements.md): align replay grading with the live Lock-In comparison rule and keep a persistent prospective scorecard from finalized forecasts. The prospective audit fixes (earlier items 5–8 plus follow-up items 1–3 in [To fix](../plan/next-model-improvements-legacy.md#completed-corrective-items)) are incorporated below: persisted revision inputs with lead-time selection, preserved status-exclusion revisions, resolved-roster filtering, cutoff-frozen threshold grids using the box-score version known at the cutoff, and retained-revision lead-time-matched model comparisons.

## What changed

### 1. Strict beat scoring everywhere

A Lock-In comparison counts only a **strictly higher** score: `FPTS > scoreToBeat`. A tie is not a beat.

- `fantasy_projections/calibration.py`
  - `quality()` now grades beat Brier with strict `>` for both the predicted probability and the outcome. Previously it used `>=`.
  - The existing `thresholdBrier` field remains at the reference score (default 22) for compatibility, now under the strict rule.
  - `quality()` also reports beat Brier for an optional grid of scores.
  - `score_thresholds()` builds a small league-scaled grid from earlier played-game scores at the 50th, 75th, 85th and 90th percentiles.
  - Retrospective `fit()` picks that grid only from training dates, then reports it in validation and holdout outputs (`scoreThresholds`, `scoreThresholdSource`, and `beatOdds`). The untouched holdout dates are not used to pick thresholds.
- `fantasy_projections/backtest.py`
  - The small chronological ablation also now uses strict `>` for its threshold Brier score, so it matches the Lock-In rule.
- `fantasy_projections/evaluation.py`
  - Direct evaluation already used strict `>` for live comparisons; it now shares the scorecard extraction and metric code, so ties, scoring version and forecast selection follow one rule.
  - `evaluate()` reports the league-scaled grid plus a requested reference threshold. The CLI takes `--threshold`, and the HTTP evaluation endpoint takes `threshold`. This also lets an actual available score be replayed manually when one is identified.

### 2. Persistent prospective scorecard

New tables in `fantasy_projections/service.py`:

- `scorecard_records`: one compact graded row per league, roster, player, game, scoring version, model version and pre-tip forecast revision (`issued_at` is part of the primary key).
- `scorecard_inputs`: compact pre-tip evaluation inputs copied from snapshots before they expire: scoring weights, quantiles, forecast basis, issue/tip timestamps, lead hours and compressed simulation draws. Excluded status revisions (notably `official_status_zero`) are persisted too, with their forecast basis and issue time and empty draws when none exist, so they still suppress older played-game forecasts after snapshot expiry.
- `scorecard_thresholds`: the league/scoring-specific score grid, frozen on first use, with the forecast-origin `cutoff` timestamp stored alongside it.

`fantasy_projections/scorecard.py`:

- Scans retained snapshots plus persisted `scorecard_inputs` revisions. Roster grading requires a truthy resolved NBA player ID on the saved roster: an all-unresolved roster selects no forecasts, and a partial roster grades only its resolved members (never off-roster forecast entries).
- On each update, first persists every pre-tip forecast revision with a status basis into `scorecard_inputs` (upsert keyed by league, roster, player, game, scoring version, model version and `issued_at`): `assumes_playing` revisions keep their draws, and excluded statuses such as `official_status_zero` keep their status and issue time (with empty draws/quantiles when unavailable). Pending played inputs remain stored until a verified final appears, even if all source snapshots later expire.
- Grades every retained pre-tip `assumes_playing` revision with draws for which a verified played appearance exists. Official Doubtful/Out zero forecasts and non-appearances are excluded, matching conditional-on-playing Lock-In odds. In both scorecard and direct evaluation, selection first keeps revisions meeting any requested lead cutoff, then chooses the latest issued revision per player/game/model/scoring, and finally applies its status exclusion; a newer excluded status revision therefore suppresses an older played-game forecast before and after snapshot expiry.
- Stores a compact record with game date/week, forecast and issue timestamps, lead hours, actual FPTS, five quantiles (`p10`–`p90`), beat probabilities at the frozen score grid, CRPS, median absolute error and scoring/model versions. The full draws stay only in `scorecard_inputs`, not in scorecard summary output.
- Upserts by player/game/model/scoring/revision (`issued_at`), so a corrected box score can update a revision while retaining other pre-tip revisions. Summary loading applies any requested `minimumLeadHours` cutoff first, then selects the **latest issued revision** per player/game/model/scoring and excludes it if that revision is a non-playing status. A 36-hour query can therefore return a 120-hour played revision even when a 2-hour `official_status_zero` revision exists, before or after both source snapshots have expired.
- Freezes the score grid at the evaluation-period start for each scoring version: the cutoff is the earliest pre-tip forecast `issued_at`, and only played appearances **strictly before** that cutoff date whose box-score version was available at the cutoff may choose the grid. Current `appearances` are used when their `known_from` is by the cutoff; otherwise the row is resolved through `appearance_revisions` to the version whose `known_from`/`known_until` interval covers the cutoff. Corrections known by the cutoff supply their revised score, corrections published later leave a newly reconstructed grid unchanged, and an appearance first published after the cutoff is excluded. The grid and cutoff are stored once; later results such as December 5 outcomes cannot move the grid for a December 1 forecast.
- `update_scorecard` is called by `service._refresh()` after new finals are imported and the new snapshot is written, but **before** old snapshots are pruned. It persists inputs and grades available revisions, so pending games can still receive a grade when their final arrives after their snapshots have expired.

### 3. Scorecard metrics

Each scorecard model/scoring group reports:

- **Beat odds:** Brier score, expected calibration error (ECE), sample size and reliability bins for every grid score. Outcomes use `actual > scoreToBeat`; ties fail. Reliability uses five fixed probability bins (`0–0.2` through `0.8–1.0`) with count, mean predicted probability and observed beat rate.
- **Full distribution:** CRPS and median absolute error.
- **Intervals:** observed coverage and mean width for the nominal 50% (`p25`–`p75`) and 80% (`p10`–`p90`) intervals, with sample size.
- **Lead-time buckets:** `nearTip` (0 to under 48 hours), `twoToFourDays` (48 to under 120 hours) and `fivePlusDays` (120+ hours), each with sample size and the same metric block.
- **Uncertainty:** deterministic block bootstrap by Sleeper week (falls back to game date). Reports 95% bounds for CRPS, 50%/80% coverage and beat Brier when at least two blocks exist; otherwise it marks `adequateBlocks: false`.
- **Same player-games at comparable lead times:** when multiple model versions have graded the same player/game under one scoring version, `matchedComparisons` includes a player-game only when the selected forecasts share the same `issued_at` origin or their lead hours differ by at most 24 hours (`MATCH_LEAD_WINDOW_HOURS`, reported as `matchedComparisonLeadWindowHours` and `leadTimeWindowHours`, with the rule in `matchedComparisonRule`). Matching searches all retained played revisions that meet the requested lead cutoff for each model/player-game, so a comparable one-hour-apart pair is found even if one model also has a newer near-tip revision; it prefers a set sharing a common forecast origin when available, otherwise the comparable set with the smallest lead spread. A player-game with only a near-tip forecast in one model and a five-day-out forecast in another remains unmatched. Individual model summaries still use each model's latest eligible revision. Each comparison reports `playerGames`/`matchedPlayerGames`, `matchedRecords` (matched player-game comparisons), `matchedModelRecords` (per-model graded rows), `maxMatchedLeadDifferenceHours` (the reported lead-time spread), `excludedForLeadMismatch`, and per-model metrics with `matchedRecords`. Direct `evaluate` uses the same matching helper and fields.

The scorecard supports date filters (`from`, `to`) so a later period can be evaluated untouched. Thresholds are frozen prospectively, and no model/threshold tuning is done on scorecard rows.

## Access

HTTP, alongside the existing evaluation route:

```sh
curl -fsS -G 'http://127.0.0.1:8791/api/v1/leagues/1411448359499075584/scorecard' \
  --data-urlencode 'rosterId=7'
```

Optional query parameters: `from`, `to`, `modelVersion`, `scoringVersion`, `minimumLeadHours`. `minimumLeadHours` filters persisted revisions before selecting the latest eligible one per player-game/model/scoring; the response repeats the requested value and threshold metadata includes each grid's `cutoff`.

CLI:

```sh
python3 -m fantasy_projections scorecard --league 1411448359499075584 --roster 7
python3 -m fantasy_projections scorecard --league 1411448359499075584 --from 2026-12-01 --to 2026-12-31
python3 -m fantasy_projections evaluate --league 1411448359499075584 --roster 7 --threshold 24.5
```

The OpenAPI contract is updated for both `scorecard` and the evaluation `threshold` parameter.

## What this is and is not

- `scoreToBeat` remains a decision threshold, not the player's projection. The scorecard grades the probability that a future game exceeds a threshold, conditional on the player appearing and being eligible.
- A score grid is a league-scaled reference set chosen from earlier outcomes, not a claim that those exact scores were available in real Lock-In decisions. Structured actual "available score" records do not exist in the store yet. `evaluate --threshold` can replay an explicit score now; automatic ingestion of verified available scores is still future work.
- The current saved production snapshots (checked on a temporary database copy on 2026-12-17) contain only upcoming games, so the prospective scorecard starts with `recordCount: 0` and empty scorecard input/threshold tables. It fills as refreshes persist upcoming inputs and verified finals arrive; pending inputs survive snapshot expiry. Retrospective `evaluate` output remains available from retained snapshots and persisted inputs, but has no graded rows for the same reason.
- No dashboard panel was added. No rank adjustment or conformal interval change was attempted; those depend on observing undercoverage in the prospective scorecard first.

## Verification

`python3 -m unittest fantasy_projections.test_form fantasy_projections.test_projections -q`: **67 tests pass** (33 form tests, 24 `ProjectionTest` tests including the three follow-up scorecard/evaluation regressions, and 10 joint/opportunity tests present in the workspace), including coverage for:

- strict Brier behavior at a tie (`22` against draws `[22, 23]` gives Brier `0.25`, not `0`);
- threshold-grid derivation from earlier scores;
- lead-time buckets, 50%/80% coverage and width in direct evaluation;
- scorecard upsert from the latest pre-tip revision, frozen threshold grid, metrics and persistence after all snapshots are deleted;
- point-in-time latest-game surprise: changing target-game pace or adding later games leaves pregame predictive distributions unchanged, while changed realized attempts can change conditional conversion;
- per-shot efficiency gate: only shot types passing their own gate use updated conversion in `currentRoleUpdatedEfficiency`;
- lookup date filters restricting `form.scenarios` to selected game IDs without mutating saved snapshots;
- persisted pending revisions and a late final receiving grades after snapshot expiry, including a 36-hour query selecting the 120-hour revision;
- all-unresolved rosters grading zero records and partial rosters grading only resolved NBA players;
- threshold cutoff using only history known by the cutoff and remaining unchanged after December 5 results are added;
- matched model comparisons rejecting a near-tip versus five-day-out mismatch and reporting the 24-hour window and matched counts when leads are comparable;
- a 120-hour played forecast plus a 2-hour `official_status_zero` revision persisting both basis/issue times, excluding the player-game by default in both scorecard and evaluation before and after snapshot expiry, while a 36-hour minimum still selects the earlier played forecast;
- threshold-grid replay using box-score versions known at the cutoff: a post-cutoff correction leaves a newly reconstructed grid unchanged, a pre-cutoff correction supplies the revised score, and an appearance first published after the cutoff is excluded;
- retained-revision matching finding a one-hour-apart pair in both endpoints even when one model has a newer near-tip revision, while keeping latest-revision individual model summaries and reporting the lead spread.
