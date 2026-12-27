# Role/form and prospective scorecard audit fixes

- Documentation timestamp: `2026-12-17 21:38:19 HKT` (`20261217-213819`)
- Source plan: [To fix](../plan/next-model-improvements-legacy.md#completed-corrective-items), items 1–8
- Validation artifact: `/tmp/opencode/to-fix-validation/final-validation.json` (identical to `/tmp/opencode/to-fix-validation/validation.json`, produced from a temporary copy of `data/player-projections.sqlite3` through `2026-12-15`)
- Production database: not opened for writes; the production file remained at SHA-256 `9227229d832aac1db2bb340a8b8c070356d2064efcc167996cfef641444fd5bf` (the preceding external task-2 rewrite)

## Summary

All eight numbered fixes are implemented, covered by regression tests, and verified. The combined test command passes **54 tests**:

```sh
python3 -m unittest fantasy_projections.test_form fantasy_projections.test_projections -q
# Ran 54 tests in 0.371s — OK
```

| Fix | Implementation | Regression coverage |
| ---: | --- | --- |
| 1 | `form.py`, `service.py` point-in-time surprise parameters and expected pace | `test_latest_game_surprise_is_pregame_and_conversion_uses_realized_attempts` |
| 2 | `form_validation.py` matched cold-start scoring; validation rerun; `feature-role-form-20261217-102439.md` corrected | Validation harness outputs plus corrected report tables |
| 3 | `form.py` per-shot efficiency gate | `test_updated_efficiency_gate_changes_only_passing_shot_type` |
| 4 | `service.py` date-filtered form scenarios | `test_player_view_form_scenarios_follow_date_filter_without_mutating_snapshot` |
| 5 | `service.py` persisted `scorecard_inputs`, revision-keyed records; `scorecard.py` persistence and lead selection | `test_scorecard_persists_pending_revisions_and_late_finals_after_expiry` |
| 6 | `service.py`/`scorecard.py` resolved NBA roster IDs only | `test_unresolved_and_partial_rosters_filter_scorecard_grading` |
| 7 | `scorecard.py` cutoff-frozen grid with stored cutoff and known-by filtering | `test_scorecard_freezes_grid_at_cutoff_before_later_results` |
| 8 | `scorecard.py`, `evaluation.py` shared 24-hour/common-origin lead-time matching and counts | `test_matched_comparisons_require_comparable_lead_times` |

## Fix details

### 1. Point-in-time latest-game surprise

- `service.refresh` builds and caches pooled HMM and role-prior fits strictly before each player's latest played-game date (`surprise_params_for(day)`, prefix rows `date < day`) and derives expected pregame pace from `team_history.context(team, opponent, latest_day)` (strictly earlier than the target day).
- `build_form` accepts `surprise_hmm_params`, `surprise_role_priors`, and `surprise_pace_factor`. `_pregame_surprise_params` rejects supplied parameters whose `through` date is after the target date and falls back to a strictly-prior local player fit or neutral HMM.
- The target game's realized pace no longer enters predictive minutes/attempts/FPTS; it still affects explicit conditional exposure. Realized attempts still affect the conditional Beta–Binomial conversion tail.
- Removed the refresh-window baseline override for the latest-game center so the latest-game surprise uses the same pregame baseline path consistently.
- Verified: changing target realized pace leaves predictive minutes/attempts/FPTS unchanged (exposure changes); adding later games and refresh-time pooled fits leaves the target-game surprise unchanged; changing realized attempts changes conditional conversion while leaving predictive attempts/FPTS fixed.

### 2. Rate validation matched cases, direction, persistence wording

- `form_validation.evaluate_rate_models` now scores every candidate (form, last-5, prior-20, recency-45) on the same matched player-games. Cold starts receive an explicit shared prior-only fallback (zero observed count/exposure) for all candidates.
- Outputs include `targets`, `matchedCases`, and `coldStartFallbacks`; all candidates have `matchedCases == targets`.
- Matched counts: confirmation rate targets **6,728** (`fg2` 5,817, `fg3` 5,362, `ft` 3,770; cold starts 67, and 43/38/27); holdout rate targets **1,707** (`fg2` 1,488, `fg3` 1,337, `ft` 978; cold starts 6, and 2/2/1).
- Corrected `implementation/feature-role-form-20261217-102439.md`: mean log probability is **higher is better**; tables regenerated from the final validation run. On matched cases form beats last-5 on all 15 stats in both blocks, beats prior-20 on 14/15 confirmation (only `ast` favors prior-20) and 13/15 holdout (`fga2`, `fga3` favor prior-20), and beats recency-45 on 14/15 in each block.
- Persistence wording corrected: the highest confirmation bin is **overconfident** (mean predicted 0.8614 vs realized 0.6134); holdout top two bins realize 0.9286/0.9259 against predicted 0.6867/0.9168.

### 3. Per-shot efficiency gate

- The evidence gate is evaluated per shot type. `currentRoleUpdatedEfficiency` substitutes updated conversion only for shot types passing their own gate and keeps baseline conversion for the rest; it is included only if at least one shot type passes.
- Gate output reports `shotTypes` per-shot decisions plus `updatedShotTypes` and `changedShotTypes`.
- Verified with a case where `fg3` clears its gate while `fg2` and `ft` are thin: only the `fg3` shot posts differ in the updated scenario.

### 4. Date-filtered form scenarios

- `service.player_view` shallow-copies the saved form and filters `form.scenarios` to the selected forecast game IDs. Historical form summaries (`periods`, `efficiency`, etc.) remain available; unfiltered responses return all scenarios; saved snapshot data is not mutated.
- Verified single-date, out-of-range empty, unfiltered full list, and snapshot immutability.

### 5. Persisted pre-tip inputs and revision selection

- New `scorecard_inputs` table stores compact pre-tip `assumes_playing` revision inputs (including packed draws) keyed by league, roster, player, game, scoring version, model version, and `issued_at`. Persisted before snapshot pruning in `service._refresh`; pending inputs survive snapshot expiry and repeated refreshes until a final arrives.
- `scorecard_records` primary key includes `issued_at`; every available revision with a verified played appearance is graded. Scorecard/direct-evaluation loading applies `minimumLeadHours` first, then selects the latest eligible issued revision per player/game/model/scoring.
- `update_scorecard` returns `pendingInputs` = persisted inputs whose game/player has no appearance row yet.
- Verified 120-hour and 2-hour revisions with a 36-hour minimum after both snapshots are deleted: the 120-hour revision is selected (median MAE 3 vs default latest 6), and a final imported after snapshot expiry grades both revisions.

### 6. Resolved roster filtering

- Roster selection requires a truthy resolved NBA `playerId`; an all-unresolved roster selects no forecasts and grades zero records; a partial roster grades only resolved members and never off-roster forecast map entries.
- Verified both cases through `update_scorecard`, `scorecard`, and `evaluate`.

### 7. Cutoff-frozen threshold grid

- The grid cutoff is the earliest pre-tip forecast `issued_at` for each scoring version. Only played appearances strictly before the cutoff date and already known by the cutoff timestamp (`_known_by_cutoff`, comparing full timestamps when available, legacy blank allowed) may define thresholds. The grid and `cutoff` are persisted in `scorecard_thresholds` and reused thereafter.
- Verified November 30 cutoff / December 1 forecast excludes November 28 results with late `known_from`, ignores later-added December 5 results for an existing grid, and a fresh league computes the same grid with the same stored cutoff.

### 8. Lead-time-matched model comparisons

- Shared `_match_rows_by_model` requires the same `issued_at` origin or lead-hour spread within `MATCH_LEAD_WINDOW_HOURS = 24.0`. Both scorecard `summarise` and direct `evaluation.evaluate` use it and report `matchedComparisonLeadWindowHours`, `matchedComparisonRule`, `leadTimeWindowHours`, `playerGames`/`matchedPlayerGames`, `matchedRecords` (matched player-game comparisons), `matchedModelRecords` (per-model graded rows), `maxMatchedLeadDifferenceHours`, `excludedForLeadMismatch`, and per-model `matchedRecords`.
- Scorecard summary now also echoes `minimumLeadHours` and includes it in scope.
- Verified 2-hour versus 120-hour forecasts produce no matched comparison in either scorecard or evaluation (while both models remain individually reported), and 12-hour-apart leads produce one matched comparison with the window and counts reported.

## Validation results summary

Full validation rerun on a temporary DB copy through `2026-12-15`; the final run matched the earlier validation JSON exactly.

- Rate log scores: all candidates matched on the same cases; tables and conclusions updated in `implementation/feature-role-form-20261217-102439.md`.
- Latest-game surprise calibration table refreshed from the final validation JSON (for example FPTS 80% coverage 0.69/0.74, FPTS PIT mean 0.4569/0.5175). The "Evidence needed before using form signals in Lock-In" caveat is retained in both `plan/next-model-improvements-legacy.md#completed-corrective-items` and `implementation/feature-role-form-20261217-102439.md`.
- Persistence calibration: confirmation top bin overconfident (predicted 0.8614, realized 0.6134); holdout top two bins realized 0.9286/0.9259.
- Fantasy impact (with per-shot updated efficiency): confirmation next game updated-efficiency CRPS 4.62737 vs current-role 4.47653 and current-model 4.22407, 80% coverage 0.684; holdout next game 1 gated case updated-efficiency CRPS 2.67804 (too small to interpret); confirmation rest-of-week updated-efficiency CRPS 21.01712 vs current-role 19.89182 and current-model 18.03166; no gated holdout weeks. The updated-efficiency scenario remains worse than current-role/current-model in these checks and is not used in Lock-In.

## Files changed

- `fantasy_projections/form.py` — Fixes 1, 3
- `fantasy_projections/service.py` — Fixes 1, 4, 5, 6 (schema, refresh surprise params, player-view filtering, persisted inputs call, roster resolution)
- `fantasy_projections/form_validation.py` — Fix 2
- `fantasy_projections/scorecard.py` — Fixes 5–8
- `fantasy_projections/evaluation.py` — Fix 8 (and shared grid/evaluation behavior)
- `fantasy_projections/test_form.py` — Fixes 1, 3, 4 regression tests
- `fantasy_projections/test_projections.py` — Fixes 5–8 regression tests (and existing scorecard/evaluation coverage)
- `implementation/feature-role-form-20261217-102439.md` — corrected direction, regenerated rate and surprise tables, matched counts/cold starts, persistence wording, point-in-time surprise, per-shot gate, lookup filtering, version strings, Lock-In evidence caveat, and scorecard cross-reference
- `implementation/task-1-scorecard-first-pass-20261216-142034.md` — Fixes 5–8 behavior, fields, cutoff/lead rules, test count/coverage
- `README.md`, `usage.md` — user-facing descriptions of the updated scorecard and form behavior
- `implementation/fix-role-form-scorecard-20261217-133819.md` — this report
