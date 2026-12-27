# Second pass: faster role learning and closing scenarios

This implements step 2 of [Next model improvements](../plan/next-model-improvements.md): a faster, point-in-time role/minutes state and a closing-stint scenario experiment for full-game forecasts. The published model version is `quarter-role-closing-5` (form `role-form-1.2.0`, HMM `role-hmm-4`, closing `closing-scenario-1`).

## What changed

### 1. Fast, dated role state

`fantasy_projections/form.py` now provides the role state used by the full-game forecast as well as the player lookup form.

- **Role HMM (`role-hmm-4`)** estimates three hidden workloads (`reduced`, `typical`, `expanded`) on log regulation minutes. Each player's centre is shrunk toward the league median. State filtering and forecasting propagate transitions by elapsed calendar days: the fitted per-appearance matrix is converted once to a daily matrix by scaling off-diagonal flow over a 2.5-day typical gap, then raised to the actual day gap.
- **Short-game tempering** scales each game's log-emission evidence by `clip(regulationMinutes / baselineMinutes, 0.35, 1.0)`. A four-minute or blowout appearance still counts, but cannot move the posterior like a full game; repeated short games accumulate.
- **Dated role events** use fixed prior anchors (`starter`, `bench`, `minutes_cap`, `minutes_restriction`, `trade`, `coach_change`, `teammate_absence`, `teammate_return`) blended with the propagated prior at weight `0.5`. An event requires both `effectiveDate` and `knownFrom`; events missing either field are ignored. `knownFrom` must include an explicit timezone and is compared at full timestamp precision against the forecast issue time, so a note published later on the same day stays hidden. `endDate` makes a note apply only through that appearance window.
- **Start status** is estimated separately with an 18-day half-life, a small `0.5` prior and event blending. Starts and minutes otherwise remain separate inputs.
- **Donor weighting** multiplies historical game weights by the likelihood of each game's regulation minutes under the current state mixture (floored at `0.05`) and by the start/sit probability. This changes which verified quarter rotation shapes are drawn; per-minute shooting and count rates remain on their slower decay clocks.
- **Documented events** are stored in the new `role_events` table. The CLI validates event type, ISO dates/timestamps, timezone and `endDate >= effectiveDate`; `knownFrom` cannot be later than a non-trade `effectiveDate`. Events published in the future relative to a refresh are ignored. Derived trades come from observed team changes and become usable only after the first game with the new team has been played, using a conservative post-game `knownFrom` of **noon UTC on the following day** (after late West Coast finishes and before the next day's games). Date-level replay origins therefore see a derived trade from the day after the first new-team appearance; this favors point-in-time safety over speed in retrospection.
- The form output reports the state as before; full-game forecasts add `roleModel`, with state probabilities, expected/predictive minutes, start probability and applied events. `FAST_ROLE_STATE_APPLIED` or `FAST_ROLE_STATE_NOT_SUPPLIED` is included in `reasonCodes`.

### 2. Reconciled closing features and pregame scenarios

`fantasy_projections/closing.py` defines the closing window before fitting:

- The window is the **final 5:00 of Q4** (`2580–2880` absolute game seconds). A game is **close** when the absolute score margin at the start of that window is at most 8 points; otherwise it is **lopsided**. Overtime (`period > 4`) is recorded separately and never folded into the closing label.
- Features are extracted from archive play-by-play and rotation Parquet tables. A game is usable only when every event has `matches_box_score == true`, rotation stints reconcile to player minutes (within 2 seconds), and closing-window shot/free-throw counts do not exceed the verified Q4 totals. Missing or unreconciled data produces no closing feature and preserves the existing fallback; closing effects are never claimed without reconciled history.
- `ClosingAccumulator` produces closing-window minutes, FGA/FG3A/FTA, points and branch/overtime labels. `sources.py` attaches the feature only to complete, reconciled appearance rows.
- **Pregame close probability** comes from a ridge-regularized logistic model (`closing-scenario-1`) using team ratings and pace strictly before the game date: absolute offensive/defensive rating edge per 10 points and average pace minus 100. It requires at least 40 labeled games with both branches present, uses a ridge penalty of 2, and clips predictions to `0.03–0.97`. A team with fewer than 5 prior games yields no probability. No home-court, injury, lineup or coach input is used.
- **Player branch weights** require at least 5 reconciled complete rows with at least 2 close and 2 lopsided games. Close and lopsided conditional donor weights are shrunk toward the base quarter weights with a 4-game pseudo-count, so thin histories stay near the baseline.
- **Overtime** has a separate branch-conditional probability estimated from the weighted historical rows, and overtime exposure minutes are drawn independently from the player's historical overtime games (5 minutes if no overtime history exists). Sampled minutes now follow the resulting regulation plus overtime exposure rather than the donor's original box score.

At forecast time, `service.py` fits/caches the global closing model with a data signature and supplies a pregame close probability per game. `forecast()` mixes close and lopsided branches inside the structured quarter simulator using that probability; it does not choose branches using the forecast outcome. Closing scenarios only reshape the structured quarter component. An empirical historical draw component in a calibrated blend keeps its original rows, so:

- `closingScenarios.structuredDrawShare` reports the structured share of projection draws;
- an all-empirical blend (`historicalBlendWeight = 1`) returns `appliedToProjection: false` with `CLOSING_EMPIRICAL_BLEND_ONLY`;
- `CLOSING_HISTORY_UNAVAILABLE` means no reconciled closing history/profile; `CLOSING_PROBABILITY_UNAVAILABLE` means the profile has closing history but no pregame probability was supplied; `CLOSING_SCENARIOS_APPLIED` is emitted only when closing draws affect the projection.

The player form output includes `form.closing`, a descriptive decomposition of the player's recent reconciled closing games into close/lopsided minutes per game, FGA/FTA per game, points per game, per-minute volume and points per attempt. This is a decomposition, not a causal claim; samples are small and noisy.

### 3. Predeclared late-usage cohort and replay

`fantasy_projections/role_validation.py` runs a chronological paired full-game replay. The late-usage cohort is fixed from data strictly before the evaluation block:

> At least 5 reconciled close games and 20 close-window minutes before the block; top quartile by close-window `(FGA + 0.44 * FTA) / minute`, with ties broken by player ID.

The replay compares four candidates on the same player-games: `currentModel` (no supplied role state or closing probability), `fastRole`, `closingScenarios`, and `fastRoleAndClosing`. It reports minutes MAE, full-game CRPS, 90% upper-tail pinball loss, strict beat Brier (`FPTS > threshold`), 50%/80% coverage and width, paired changes versus current, all/cohort/focus-player blocks, and closing decompositions. It uses date-level forecast origins (`T00:00:00+00:00`), fits the role and closing models before the block, and filters manual events by `knownFrom <=` each origin.

## Access

Documented role event (CLI only):

```sh
python3 -m fantasy_projections role-event \
  --player 1627750 --type minutes_cap \
  --effective-date 2026-12-18 \
  --known-from 2026-12-17T12:00:00+00:00 \
  --end-date 2026-12-20 \
  --note 'documented rotation note'
```

The next requested refresh consumes the event; reads never refresh. Role and closing diagnostics are returned in existing forecast responses as `roleModel`, `closingScenarios`, `historicalBlendWeight` and `reasonCodes`, and in player lookup `form` as `form.closing`.

Replay CLI:

```sh
python3 -m fantasy_projections.role_validation \
  --db data/player-projections.sqlite3 \
  --start 2026-12-05 --end 2026-12-08 \
  --max-cases 120 --draws 120 --focus-player 1627750
```

## Validation status

`python3 -m unittest fantasy_projections.test_form fantasy_projections.test_projections -v`: **42 tests pass**. New coverage includes reconciled closing feature rejection, strict pregame cutoffs, closing-model/cohort logic, same-day and timezone-aware `knownFrom` visibility, required event fields, sampled overtime minutes, empirical-blend scope, conservative derived trade timing, and a realistic synthetic replay where the closing model fits and both `fastRole` and `closingScenarios` paired metrics diverge from the current model.

An offline refresh integration check on a temporary database copy with injected reconciled closing features confirmed:

- `closing_model:closing-scenario-1` was cached with a data signature and refreshed when the data changed;
- 2,596 of 2,655 upcoming player-game forecasts had closing scenarios available and applied, with `probabilityClose` from the pregame logistic model;
- a dated `role-event` for a future game appeared only in the forecast for its effective window and changed expected minutes/start probability;
- player forms included `closing` summaries and snapshots used model version `quarter-role-closing-5`.

Those results are integration checks on synthetic injected features, not evidence of live improvement.

### Live data limitation

The local production database (`data/player-projections.sqlite3`) contains 42,546 appearances through 2026-12-15 but **0 appearance rows with closing features** and **0 stored role events**, because it was imported before closing extraction existed. Running the replay there gives:

- sample: 4 cases, 30 draws; `closingFeatureAppearancesInHistory: 0`, `closingFitAvailable: false`, `cohortPlayers: []`;
- `currentModel` and `closingScenarios`: identical CRPS `2.24251`, 80% width `12.505`;
- `fastRole`: CRPS `2.51200`, 80% width `14.2175` (paired change `+0.26949` CRPS, n=4 — a small illustrative block, not a release result);
- focus-player closing decomposition: `availableGames: 0`.

Therefore **live closing validation is not complete and no closing effect is claimed**. The production refresh should not be described as using closing scenarios until the archive is reimported with `fantasy-game_events-YYYY.parquet` and `fantasy-game_rotations-YYYY.parquet` carrying the reconciled columns (`matches_box_score`, period/time, scores, action number, rotation spans). Role events remain explicitly manual; derived trades require an observed new-team appearance.

## Limitations

- Closing features need full play-by-play and rotation coverage for a game; any unreconciled event, stint or shot total rejects that game. No partial-game fallback is estimated.
- The close probability model is intentionally simple and has no home-court, availability, lineup, coaching or late-game clock/foul context. The branch split is binary at an 8-point margin and discards margin magnitude.
- Closing rewrites only the structured quarter simulator. Empirical rows in a calibrated blend are unchanged, which is disclosed by `structuredDrawShare` and `applicationScope`. When `historicalBlendWeight = 1`, `appliedToProjection` is `false` and `CLOSING_EMPIRICAL_BLEND_ONLY` is emitted.
- Overtime probabilities and the overtime exposure pool are estimated from the player's reconciled history at the game cutoff. The per-minute production rates are shared between regulation and overtime rather than separately estimated for overtime.
- Role events are user-supplied notes with fixed anchor priors; there is no automatic coaching/teammate/absence ingestion, no event-specific learned magnitude, and no HTTP endpoint for writing events. Derived trade timing is conservative and date-based (noon UTC the next day).
- Replay uses full-game forecasts and paired cases, but its forecast origins are date-level and its default focus player is configurable; it is a validation harness, not a release gate for the calibration scorecard.
- No dashboard panel or new HTTP route was added for replay or role-event storage.
