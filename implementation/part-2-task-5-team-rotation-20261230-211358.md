# Part II.5 — Shared team rotation and feasible minutes

- **Task:** Part II.5 (shared team rotation and feasible minutes), task board `task-10`.
- **Owner:** `ii5-rotation`; shared filesystem, no git commit/push by this agent.
- **Baseline:** `30e2a02` (working tree with concurrent teammate edits); source manifest hashes recorded in `implementation/prospective-2027/part-2-task-5/diagnostic-summary.json` → `sources`.
- **Report timestamp (UTC):** 2026-12-30T21:13:58Z.
- **Status:** implementation + focused tests + fixture + bounded retrospective diagnostic complete. **Descriptive/diagnostic only: no release, no activation, no prospective-protocol registration.**
- **Evidence directory:** `implementation/prospective-2027/part-2-task-5/`; **fixture:** `model/fixtures/prospective-2027/rotation/`; **handoff:** `implementation/prospective-2027/part-2-task-5/handoff.md`.

## 1. What was built

`model/challenger_rotation.py` (evaluation-only; never changes serving defaults or the official status policy):

1. **Game/team scenario sampler drawn once per team draw from origin-known evidence.**
   - **Shared overtime:** the number of OT periods is a game-level draw; `simulate_game_rotation` draws it once from origin-known OT probabilities (team prior-10-game OT histories + league prior over 2025-10-21..2025-11-30) and passes the same `otPeriods` array to both teams. Budget per team draw = `240 + 25 * otPeriods`.
   - **Availability:** each player's active/inactive status is drawn once per team draw from a frozen empirical availability model fitted on an earlier chronological fold (2025-11-01..2025-11-30): empirical play probability by origin-known report status and prior-appearance bucket (`0-2, 3-5, 6-7, 8-9, 10` out of the team's last 10 completed games), Beta(1,1)-smoothed and shrunk to the status-level rate. Official **Out/Doubtful** players are **not** available: the unchanged policy forces zero minutes/zero FPTS in both main arms and they are excluded from the projection.
   - **Competition for open minutes (optional explicit origin-known rotation evidence):** a `competitionGroups` entry names the competing players, their origin-known selection weights and the open minutes; one winner is drawn per team draw (among currently active members) and receives `+openMinutes` in its target before projection.
   - **Residual rotation bucket:** unmodelled bench/unknown minutes are a separate bucket with configurable bounds and a target drawn from origin-known evidence (mean/sd or explicit target array). In the replay diagnostic the target mean/sd come from minutes taken by players outside the modelled roster in the team's last 10 completed games before the origin.
   - **Evidence boundary:** the sampler consumes only the supplied spec; the diagnostic builder builds that spec exclusively from read-only replay data known before each origin (prior appearances, prior team games, prior OT history, report statuses published at or before the origin). No realized lineup, target-game box score or later injury information enters the main arms.
2. **Feasible projection.** `project_exposures` solves weighted least squares `min Σ w_i (x_i - t_i)²` s.t. `Σ x_i = budget`, `lower_i ≤ x_i ≤ upper_i` by water-filling (`x_i(λ)=clip(t_i+λ/(2w_i), lo_i, hi_i)`, monotone bisection + exact residual distribution). Buckets = active eligible players + residual bucket. Per-player effective cap per draw = `min(player upper, 48 + 5*otPeriods, 72)`; residual cap = `min(residual upper, budget)`. Team total equals the budget to machine precision.
3. **Exposure-conditional coherent line regeneration.** `regenerate_lines` re-simulates attempts/makes from the player profile's per-period rates/conversion (or whole-game fallback) and Gamma–Poisson period counts (or donor per-minute rates) at the feasible exposure, with a shared pace shock per draw; points are derived from made shots; `fpts = model.score(line, PRIMARY_WEIGHTS)` exactly. Every line is validated as a complete canonical 16-count box score with physical identities.
4. **Structured failure/abstention.** `RotationError` / `RotationInfeasibleError` carry `code`, `detail`, optional `drawIndex`, `teamGameId`; `on_infeasible="abstain"` returns `{"status":"abstained","reason":code,"reasonDetail":{...}}`. Reason codes include `CAPS_BELOW_BUDGET`, `FLOORS_ABOVE_BUDGET`, `FLOOR_ABOVE_CAP`, `NEGATIVE_BOUNDS`, `BOUNDS_INVERTED`, `NEGATIVE_TARGET`, `INVALID_TARGET`, `MISSING_TEAM`, `MISSING_PLAYER`, `DUPLICATE_PLAYER`, `ROSTER_EMPTY`, `INVALID_OT_PERIODS`, `INVALID_RESIDUAL`, `INVALID_COMPETITION`, `MISSING_PROFILE`. Static checks fail draw-independently; availability that retires enough cap to make a draw infeasible fails at the draw with `drawIndex` + availability detail.
5. **Realized-lineup upper-bound diagnostic helper (separate).** `realized_lineup_spec` consumes actual participants, actual minutes and actual OT periods as the oracle exposure (bounds `[0, 48+5*ot]`, residual 0); it is only called by the separate upper-bound scorecard and never enters the main arms.
6. **Fixture writer/loader and helpers.** `write_rotation_fixture`, `load_rotation_fixture` (verifies file + manifest hashes), `player_game_draws(fixture, playerGameKey)`, `team_game_flow`, `estimate_ot_probabilities`, `estimate_play_probability`, `fit_availability_rates`, `availability_play_probability`, `validate_rotation_line`, `stable_seed`.

## 2. Diagnostic design (predeclared before running)

- **Window / evidence role:** development block, `evidenceRole="development"`, target dates **2025-12-02, 2025-12-03, 2025-12-09** (two ISO weeks: 2025-W49, 2025-W50), 10 complete verified games → **20 team-games**. Games: `0022500318, 0022500319, 0022500320, 0022500321, 0022500322, 0022500324, 0022500325, 0022500326, 0022501201, 0022501202`. Already-inspected diagnostic games; never confirmation or release evidence.
- **Origin:** evening-before origin `E1 = targetDate-1T23:45:00Z` (after the 23:30Z official report edition, ~1–4.5 h before tipoff). Strict date rule: games dated on/before `targetDate-2` are known. Slot name `E1` (not H24/R1); canonical cases and contract helpers were validated on `model.prospective_contract`.
- **Origin-known roster:** union of (a) archived injury-report entries for the game/team published at or before the origin and (b) players who appeared for the team in its last 10 completed games before the origin whose most recent appearance is for this team. Modelled players = roster players with at least one played donor row before the origin (profile via `model.make_profile`). Roster players without a playable profile (4 entries) and non-roster participants are unmodelled → residual bucket. Official Out/Doubtful roster players are modelled as official zeros so the unchanged policy is exercised.
- **Availability evidence basis:** official injury statuses for the target game are published 23:30Z the day before (before the E1 origin) but were ingested into the replay archive in Dec 2026, so they are **not** strict durable origin-known evidence. They are used here as **publication-only diagnostic availability evidence** (`INJURY_EVIDENCE_BASIS = "publication_only_archive_ingested_later"`) to exercise the unchanged Doubtful/Out policy; this is labelled diagnostic-only. The fitted availability rates and all player histories/OT priors come from earlier games only. A strict no-status sensitivity run was **not** run in this bounded pass (open follow-up).
- **Availability model fit:** 2025-11-01..2025-11-30 (219 games, earlier fold), observations over roster candidates. Fitted rates: unknown (unreported) `0-2: 0.748, 3-5: 0.829, 6-7: 0.883, 8-9: 0.940, 10: 0.977`; questionable `≈0.48–0.57`; probable `0.67–0.94`; available `0.57` for `0-2`, `0.88–0.95` above. Parameters recorded in `diagnostic-summary.json` → `availabilityModel`.
- **OT prior:** league OT distribution over 299 verified games 2025-10-21..2025-11-30, team prior-10-game OT history, prior strength 8 games, support `{0,1,2}`.
- **Arms (320 aligned draws, same case seeds, same simulator mechanics):**
  - `independent_exposure` (control): existing `online_role_eval.simulate_profile` per player, common config, primary weights, no team budget/scenario.
  - `feasible_rotation` (candidate): team scenario + projection + exposure-conditional coherent lines.
- **Realized-lineup upper bound (separate):** `realized_lineup_oracle` = actual participants, actual minutes, actual OT periods; official-zero players who actually participated are given their realized exposure (1 case: `2025|0022500321|1641725`, origin status `out`, realized 11.72 min) so the upper bound reflects realized participation. Never mixed into main arms.
- **Evaluation:** shared runner `model.prospective_eval.evaluate_forecasts` + `write_scorecard`; paired contrasts with 2,000-replicate week-block and player-cluster bootstrap, seed 20261220. Main comparison: control `independent_exposure` vs `feasible_rotation`. Separate scorecards: realized upper bound (control `feasible_rotation` vs `realized_lineup_oracle`), and a supplementary nonappearance-inclusive calibration view (verified DNP scored as zero actual minutes/FPTS; unverified excluded; clearly not the primary shared-runner view).
- **Cohort:** 338 modelled player-games (150–400 target), 10 games / 20 team-games (10–25 target), 6,400 aligned team draws. Outcomes: 217 `verified_played` (authoritative), 42 `verified_dnp`, 79 `unverified` (mostly Out roster players absent from the box score). Official zeros: 66 player-games (65 out + 1 doubtful); 88 player-games had a report entry; injury status counts: out 65, doubtful 1, questionable 13, probable 8, available 3. 272 player-games have `playProbability < 1`.
- **Box-line audit:** 21,760 rotated fixture-game lines and 87,040 independent-arm lines checked: 0 score mismatches, 0 points-identity mismatches, 0 canonical-line errors. Every other regenerated line was validated and exact-rescored inside `regenerate_lines` (all 338 player-games × 320 draws).

## 3. Constraint hit rates and minutes transfers

Constraint hit rates over 6,400 aligned team draws (`diagnostic-summary.json` → `constraints`):

| Check | Result |
| --- | --- |
| Team total == budget (`240 + 25*OT`) within 1e-6 | **1.0000**; max abs error `1.42e-13` |
| Player bounds respected (active players, per-draw physical cap) | **1.0000** |
| Residual bucket bounds respected | **1.0000** |
| Nonnegative exposures | **1.0000** |
| Official-zero players exactly zero | **true** |

Minutes transfers (`transfers`), per modelled player-game across 320 draws:

| Quantity | Value (mean) |
| --- | --- |
| Independent modelled team minutes vs budget | 265.53 vs 242.44 (independent over-counts the team total by ≈23 min/team because 16–21 modelled players each carry an independent workload) |
| Feasible modelled team minutes | 240.95 |
| Residual bucket minutes | 1.49 (0.6% of budget; real roster covers almost all prior team minutes) |
| Mean signed transfer (feasible − independent) | −1.69 min |
| Mean absolute transfer | 3.90 min |
| Mean absolute transfer on active draws only | 2.29 min |
| Availability-zero rate (all modelled active draws) | 272/338 player-games have `playProbability < 1` |

So the projection moves ≈3.9 min per player-game on average (≈2.3 min when only active draws are counted); the bulk is removing the independent arm's ≈23-minute team over-count and the availability zeros, not inventing large individual swings. In the fixture's competing-players case the two players each carry 12 independent minutes and split one 30-minute open slot: winner 47, loser 17, mean feasible 35.0 vs 29.0 (transfer +23 / +17; correlation −1.0).

## 4. Individual calibration and paired comparisons

### 4.1 Main shared-runner comparison (`scorecard/`), 217 authoritative verified-played cases

| Arm | FPTS CRPS | FPTS med MAE | FPTS cov50/80 | Brier | Min med MAE | Min cov50/80 | Min width50/80 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| `independent_exposure` | **2.726** | **3.74** | 0.488 / 0.797 | **0.0925** | **4.33** | 0.406 / 0.645 | 5.59 / 10.61 |
| `feasible_rotation` | 2.978 | 4.20 | **0.562 / 0.820** | 0.0959 | 5.01 | **0.475 / 0.779** | 8.42 / 15.60 |

Paired contrast `feasible_rotation − independent_exposure` (negative = candidate better):

| Metric | Point | Week-block 95% | Player-cluster 95% |
| --- | --- | --- | --- |
| FPTS CRPS | **+0.252** | [+0.225, +0.258] | [+0.121, +0.386] |
| FPTS median MAE | +0.461 | [+0.448, +0.512] | [+0.157, +0.785] |
| Mean Brier | +0.0034 | [+0.0015, +0.0039] | [−0.0021, +0.0095] |
| Minutes median MAE | **+0.683** | [+0.657, +0.791] | [+0.181, +1.218] |

**Reading:** feasible rotation improves interval coverage (minutes 80% coverage 0.645→0.779; FPTS 50% 0.488→0.562) and satisfies every team constraint, but is **worse on point accuracy and CRPS** on the shared runner's verified-played view (CRPS +0.25, minutes median MAE +0.68). The contrast is stable across week-block and player-cluster bootstrap and does not meet an improvement gate.

Why (subgroup diagnostics, `scorecard-summary.json` → `subgroups`; all include verified DNP unless noted):
- **Unreported players** (`n=231`, 196 played): the two arms are essentially tied on accuracy (min MAE 4.80→4.77, FPTS CRPS 2.53→2.52) while coverage improves (min cov80 0.56→0.78, FPTS cov80 0.76→0.83) — the projection's team-total correction is roughly neutral-to-positive here.
- **Reported non-Out players** (`questionable/probable/available`, `n=21`, 20 played, actual mean 25.9 min): feasible rotation hedges availability (e.g. questionable ≈0.5) and is heavily penalized when the player actually plays: min MAE 5.30→9.85, FPTS CRPS 3.82→5.44. Because the shared runner scores only verified-played outcomes, availability hedging that is calibrated unconditionally looks like error on this view.
- **Low-appearance players** (`p ≤ 0.8`, `n=38`, 28 played): min MAE 5.13→6.93, CRPS 2.62→3.32; the availability draw zeroes them in draws where they actually played.
- **Official-zero players** (`n=7` with documented outcomes): identical in both arms (policy unchanged); 6 verified DNP and 1 verified played (the Out-report player who played 11.7 min). Those zeros are forced by the unchanged policy in both arms and account for the official-zero error in both.

### 4.2 Supplementary nonappearance-inclusive calibration view (`scorecard-nonappearance-inclusive/`, 259 cases = 217 played + 42 verified DNP scored as zero)

| Arm | FPTS CRPS | FPTS cov50/80 | Min med MAE | Min cov50/80 |
| --- | --- | --- | --- | --- |
| `independent_exposure` | **2.600** | 0.456 / 0.764 | **4.75** | 0.363 / 0.564 |
| `feasible_rotation` | 2.722 | **0.587 / 0.834** | 5.10 | **0.479 / 0.784** |

`feasible_rotation − independent_exposure`: FPTS CRPS +0.122 (week-block 95% [+0.072, +0.134]), minutes median MAE +0.346 ([+0.339, +0.348]), coverage improvements of +0.13/+0.07. On verified-DNP-only cases (`n=42`): independent min cov80 0.14, CRPS 1.95; feasible min cov80 0.81, CRPS 1.40 — the availability draw does what it is for, but the shared runner's authoritative mask excludes DNP outcomes, so this benefit only appears in the supplementary view.

### 4.3 Separate realized-lineup upper-bound diagnostic (`scorecard-realized-upper-bound/`)

| Arm | FPTS CRPS | FPTS med MAE | FPTS cov50/80 | Brier | Min med MAE | Min cov50/80 |
| --- | --- | --- | --- | --- | --- | --- |
| `feasible_rotation` | 2.978 | 4.20 | 0.562 / 0.820 | 0.0959 | 5.01 | 0.475 / 0.779 |
| `realized_lineup_oracle` | **2.215** | **3.01** | **0.590 / 0.857** | **0.0802** | **0.00** | 0.359 / 0.359 |

Contrast `realized_lineup_oracle − feasible_rotation`: FPTS CRPS **−0.763** (week-block 95% [−0.919, −0.724]), minutes median MAE −5.01, FPTS median MAE −1.19, Brier −0.016. Realized exposures are reproduced within `3.3e-7` minutes and actual team totals match the budget exactly (`maxBudgetResidual=0`); 3 participants from 2 team-games needed a pooled-teammates fallback profile (no prior donor rows). The near-zero minutes MAE is by construction (oracle exposure); the remaining FPTS CRPS measures count/shot randomness and profile-rate error. **This says lineup/exposure uncertainty accounts for most of the gap between feasible rotation and an oracle-exposure ceiling on this slice; the separate diagnostic is never an eligible arm.**

## 5. Audit cases (tests + fixture)

`tests/test_challenger_rotation.py` (symlink `model/test_challenger_rotation.py`; **43 tests, OK** in ~5 s) covers:

- **Two players competing for the same open minutes:** winner-take-open-slot scenario (weights 0.6/0.4, 30 open minutes) → winner 47, loser 17, sums 64, correlation < −0.99, transfer +23/+17; plus competition with availability (inactive member cannot win; other member gets the slot).
- **Confirmed teammate absence:** official `Out` teammate and a declared-absence teammate are official zeros (`eligible=false`, zeros in both arms, zero lines) while the remaining players + residual absorb the 88 freed/shared minutes to exactly 240 (each +11); `Doubtful` is official zero, `Questionable` is not and is drawn active/inactive.
- **Bench player missing from the feed:** residual bucket carries 40 unmodelled minutes with bounds `[0,60]`; residual cap binds (target 30 capped at 20, players absorb +4); residual floor binds; residual absorbs availability zeros (inactive 40-minute player's minutes shared by teammates + residual: 48 each).
- **Infeasible caps / invalid inputs:** caps sum 70 < 240 → `CAPS_BELOW_BUDGET` (raise and abstain with detail `{capSum:70, budget:240, shortfall:170}`); floors 280 > 240 → `FLOORS_ABOVE_BUDGET`; floor above physical cap → `FLOOR_ABOVE_CAP`; negative bounds, inverted bounds, negative target, wrong target length, missing team, empty roster, invalid OT, missing profile → structured codes; availability-retired cap (two 48-cap players + 150 residual cap → a draw with one inactive has cap 198 < 240) → `CAPS_BELOW_BUDGET` with `drawIndex` and availability detail.
- **No OT / shared OT:** `[1,0,0]` and explicit zeros → budget 240 every draw; `simulate_game_rotation` with `[0.6,0.3,0.1]` gives both teams the same `otPeriods` and `gameDrawIds` at every draw index (0/1/2 all occur), team totals equal `240+25*OT`, one team's 290 budget handled with 48-minute caps + residual; explicit shared OT arrays; shared `teamDrawIds`/`gameDrawIds` format; `team_game_flow`.
- **Realized-lineup separation:** realized helper reproduces realized exposures exactly when the realized team total equals the budget; with a deliberate budget mismatch it projects to the budget and is not identity; coherent lines and exact rescoring; main-arm code paths never consume realized inputs.
- **Fixture round trip** (below): hashes, IDs, 320-draw alignment, per-draw budget/bounds, box-line coherence and exact scoring (2,500+ lines checked in test; full 21,760 in diagnostic), `player_game_draws`, audit-case semantics, audit probes.

**Fixture for Part II.6** at `model/fixtures/prospective-2027/rotation/` (13.1 MB; 11 team-games, 114 player-games, 320 aligned team draws each):
- `manifest.json` — `fixtureId: prospective-2027-rotation-fixture-1`, `fixtureVersion: rotation-fixture-1`, `drawCount: 320`, ID policy, budget policy, file hashes, audit case map, audit probes; **SHA-256 `7373bc82dfa86a20d25bbdc4bc7ea28ef883b87be41a8b36f1d191d3173f1d62`**.
- `team-games.json` — per team-game: `teamDrawIds[320]`, `gameDrawIds[320]`, `otPeriods[320]`, `budgetByDraw[320]`, `residualBucket{target[320], minutes[320], bounds, mean, sd}`, `players[]` with `playerGameKey`, `season/gameId/team/opponent/targetDate/originSlot`, `status/eligible/officialZero/absence`, `bounds`, `independentMinutes[320]`, `minutes[320]`, `fpts[320]`, `asIssuedMedianMinutes`, `asIssuedMedianFpts`, `independentMedianMinutes`, `teamDrawIds`, `gameDrawIds`; constraints/transfers. SHA-256 `93ecc38aab3c73e817a085890fe3dfef75cd2ef5e78325b41c873608a899ddde`.
- `draws.jsonl` — one row per (team-game, draw): `teamDrawId`, `gameDrawId`, `drawIndex`, `otPeriods`, `budgetTotal`, `residualMinutes`, `residualTarget`, `players:[{playerId, minutes, fpts, boxLine}]`; `fpts = model.score(boxLine, PRIMARY_WEIGHTS)` exact. SHA-256 `6faba58e68c095b5a233f48aae37d5d9c5be83f880099e99196a74e29dc5d213`.
- `expected.json` — manifest/file hashes, `fixtureDataSha256: bb45a57dac4b4d568c33d47cc1db62f3ce8644adbdabdbd808a2fbddfecb5b7b`, per-team-game constraint/transfer summary, audit case semantics, `auditProbes` (infeasible caps/floors/negative bounds/missing team specs + expected/observed structured reasons), `realTeamGameIds`.
- **Content:** 4 **real** replay team-games (season 2025, games `0022500318` PHI@WAS and `0022500320` BOS@NYK, 2025-12-02, E1 origin, both teams each) so II.6 can map real team-weeks; plus 7 synthetic audit team-games (season 2027, `0022700001`–`0022700006`) for competing open minutes, official-Out absence, declared absence, residual bench, no OT and shared OT.
- **ID contract:** `teamGameId = "season|gameId|team"`; `playerGameKey = "season|gameId|playerId"`; `teamDrawId = "{teamGameId}|d{drawIndex:03d}"` shared by all players on the team; `gameDrawId = "{season}|{gameId}|d{drawIndex:03d}"` shared by the two teams of a game at the same draw index; `drawIndex` 0..319 is the aligned array position. In `shared_ot` both teams share a game-level OT draw; in the 4 real fixture team-games each team's OT draw is independent (drawn from that team's prior OT distribution), so II.6 should pair opponents on `gameDrawId`/draw index as planned.
- Loader: `model.challenger_rotation.load_rotation_fixture()` (hash verification) and `player_game_draws(fixture, playerGameKey)`; `ii6-weekly` was messaged with filenames, hashes and the join contract when the fixture froze.

### 5.1 II.6 integration note (reported by `ii6-weekly`)

`ii6-weekly` integrated the real fixture and pinned `manifest.json` SHA-256 `7373bc82dfa86a20d25bbdc4bc7ea28ef883b87be41a8b36f1d191d3173f1d62` in its own handoff/report (`implementation/prospective-2027/part-2-task-6/`, `implementation/part-2-task-6-joint-weekly-20261230-213004.md`): 68/68 real 2025-12-02 player-games parsed with complete coherent box lines and exact rescoring (`max |exact − declared fpts| <= 2e-6`); 0/539 overlap with its Task 2 2026-12 real team-weeks, so the feasible-team combined arm runs separately on the 2 real games (PHI/WAS, BOS/NYK; 4 diagnostic rosters: 44 verified-played, 17 pending/unsupported, 7 verified-DNP; 68/68 marginals preserved; same-game Spearman 0.40–0.43; one-game-week weekly-high CRPS identical to independent as expected). The 17 unsupported player-games match this diagnostic's accounting exactly: 68 = 44 `verified_played` + 7 `verified_dnp` + 17 `unverified` (8 official-zero roster players absent from the box score + 9 non-zero roster players absent from the box score); they are reported as unverified/unsupported, never as zero, in both packages. Hash history: an intermediate 04:26 UTC regeneration had manifest hash `6e668cc9…`; the directory was re-frozen ~05:05 UTC as a deterministic fixture, current pinned hash `7373bc82…` (stable across rebuild and `--check`). No changes were requested; task-10/fixture unchanged.

## 6. Verification commands and reproducibility

```sh
cd /home/aether/Documents/fantasy/fantasy-projections
PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 model/.venv/bin/python -m unittest model.test_challenger_rotation
# Ran 43 tests in ~5 s — OK

PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 model/.venv/bin/python \
  implementation/prospective-2027/part-2-task-5/build_diagnostic.py
# rebuilds diagnostic artifacts + fixture (deterministic; ~53 s)

PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 model/.venv/bin/python \
  implementation/prospective-2027/part-2-task-5/build_diagnostic.py --check
# reproducible: true; mismatchedSections: []; fixture manifest hash unchanged
```

Reproducibility check result: `{"reproducible": true, "mismatchedSections": [], "savedFixtureManifestSha256": "7373bc...", "currentFixtureManifestSha256": "7373bc...", "freshFixtureManifestSha256": "7373bc...", "countsMatch": true}`. The fixture is deterministic (no wall-clock field); the diagnostic summary records `generatedAtUtc` and source hashes.

Evidence artifacts: `diagnostic-summary.json` / `run-metadata.json` (same payload), `cases.jsonl` (338 canonical cases), `outcomes.jsonl`, `predictions.npz` (aligned 320-draw fpts/minutes/status for the three arms), `case-meta.json`, `team-draw-ids.json` (per team-game `teamDrawIds`/`gameDrawIds`), `scorecard/` (main), `scorecard-realized-upper-bound/`, `scorecard-nonappearance-inclusive/`, `scorecard-summary.json`, `build_diagnostic.py`. `runbook-addendum.md` collects the commands.

## 7. Gate recommendation and open items

**Recommendation (descriptive only; no release):** do **not** advance the feasible-rotation arm to a prospective protocol or serving candidate on this evidence. On the shared runner's verified-played view the feasible arm improved interval coverage and satisfied all team constraints (100% of 6,400 draws) but was worse on FPTS CRPS (+0.25, week-block 95% [+0.23, +0.26]), FPTS median MAE (+0.46) and minutes median MAE (+0.68). The realized-lineup upper bound (CRPS 2.22 vs 2.98) shows most of the gap is lineup/exposure uncertainty, and the supplementary nonappearance-inclusive view shows the availability draw helps only on DNP outcomes (which the shared runner excludes from accuracy). Keep the arm as a diagnostic component for Part II.6's combined feasible-team-week arm and for further rotation research; re-evaluate on a fresh protocol only after material changes (below).

Open items / dependencies:
1. **Availability hedging vs played-only grading:** decide whether the main comparison should include DNP outcomes (nonappearance-inclusive) or keep the shared runner's verified-played mask; on the current mask, availability uncertainty is penalised. A predeclared follow-up could carry both views, or treat DNP as a separate hurdle with its own coverage metric.
2. **Open-minutes allocation:** the real diagnostic had no origin-known two-player depth-chart evidence, so `competitionGroups` were used only in the audit fixture; the diagnostic's open minutes were spread by water-filling with equal weights. A better origin-known allocation (role-based projection weights, declared competitions) is a candidate change.
3. **Strict no-status sensitivity:** the main diagnostic used publication-only archived injury statuses (ingestion later than origin) as diagnostic availability evidence; a strict no-status sensitivity run (appearance-rate availability only) was not run in this bounded pass.
4. **Realized-lineup upper bound:** 3 unmodelled participants lacked prior donor rows and used a pooled-teammates fallback profile; the upper bound is therefore an approximation for those 3 player-games.
5. **II.6 handoff:** fixture frozen; II.6 was notified with hashes and join contract. Its combined feasible-team weekly arm is pending II.6 integration.
6. No `model/prospective_contract.py` / `model/prospective_eval.py` / `model/model.py` / `model/joint.py` edits; no shared docs or other agents' files touched; no git commit/push.
