# Part II.6 — Joint weekly and matchup draws (implementation report)

UTC timestamp: `20261230-213004` · Owner: `ii6-weekly` · Task board: `task-11`
Baseline commit: `30e2a02d2ea26479b86b50e9a1836b2143285b49`
Evidence: `implementation/prospective-2027/part-2-task-6/` · Handoff:
`implementation/prospective-2027/part-2-task-6/handoff.md`
Review: `implementation/prospective-2027/coordinator/review-ii5-ii8.md` §3
(verdict **PASS WITH FINDINGS**, minor only) and §7 item 3.

**Reviewer corrections applied 2026-12-31** — see §8. Metrics, cohort
counts, unsupported/lineup outcomes and the gate recommendation are
unchanged. The only evidence regeneration was the latent scenario-B
eligibility fix: the full `ii5-feasible-real-games.json` differs only in its
per-side `infeasiblePlayers` lists (the 8 official-zero roster players are no
longer listed there because they are now excluded from the roster pool) and
`diagnostic-summary.json` differs only in its UTC timestamp/elapsed time and
updated file hashes; `ii5-feasible-real-games-summary.json` is byte-identical,
as are all scenario-A and fixture artifacts.

## 1. Status and scope

**Implementation complete; retrospective/diagnostic evidence only; no release.**
`activationAllowed=false`, `releaseEligible=false`; every record is labelled
`retrospective_diagnostic`/`fixture`; real locked-choice grading remains
deferred (no verified settled/locked scores were retained for the inspected
weeks). No serving, default forecast, Lock-In odds, weekly path, schema,
migration or dashboard behaviour changed. No shared module, shared doc,
`model/weekly.py`, `model/joint.py` or other agent's file was edited.

Deliverables:

| Item | Path |
| --- | --- |
| Joint draw / rank-coupling adapter + weekly/matchup evaluator | `model/challenger_joint_weekly.py` |
| Focused tests (31) + symlink | `tests/test_challenger_joint_weekly.py`, `model/test_challenger_joint_weekly.py -> ../tests/...` |
| Weekly complete-line fixture (4 teams, 2 matchups, 44 players, 78 player-games) | `model/fixtures/prospective-2027/weekly/` |
| Fixture builder, diagnostics, artifacts | `implementation/prospective-2027/part-2-task-6/` |
| Report / handoff | this file, `implementation/prospective-2027/part-2-task-6/handoff.md` |

The II.5 real feasible-rotation fixture landed during the run and is used:
`model/fixtures/prospective-2027/rotation/`, pinned by
`manifest.json` SHA-256 `7373bc82dfa86a20d25bbdc4bc7ea28ef883b87be41a8b36f1d191d3173f1d62`
(`fixtureId=prospective-2027-rotation-fixture-1`, 11 team-games / 114
player-games: 2 real 2025-12-02 games + 6 synthetic 2027 audit games). The
identity/independent stub remains the fixture-only fallback and is never
reported as real evidence.

## 2. Method

Five arms share the same per-player-game marginal draws and 320 aligned draw
IDs (`0..319`):

| Arm | Marginal source | Coupling factors (`FACTOR_CORRELATION = 0.45` each) |
| --- | --- | --- |
| `independent` | as-issued draws in as-issued order | none; exact `model.weekly` paths for weekly-high CRPS/beat probabilities |
| `joint_same_game` | as-issued | one latent per NBA game (teammates **and** shared opponents) |
| `joint_role_persistence` | as-issued | one latent per player across that player's games |
| `joint_combined` | as-issued | both factors |
| `feasible_team_combined` | II.5 feasible team draws joined by `playerGameKey` (identity stub on the synthetic fixture) | both factors |

For each player-game, as-issued whole draws (FPTS, minutes and complete box
line moved together) are sorted with a random tie-break. A latent score per
draw ID

```
z = sqrt(v) * Z_game + sqrt(v) * Z_player + sqrt(1 - sum(v)) * eps,   v = 0.45
```

ranks the sorted whole draws; the rank at draw ID `d` selects the value for
`d`. This is a rank-based coupling of whole player-game draws, not a
rewriting of stat components: every marginal multiset is preserved exactly
(FPTS bit-identical, minutes identical, complete-line multiset identical), so
each dependence-only ablation isolates dependence alone. No parameter was
fitted or tuned on the inspected diagnostic slice.

**Weekly high and strict beats.** For each supported player-week the weekly
high is the max over the player's verified-played counted games. The
independent arm uses the exact `model.weekly` multi-game product empirical CDF
and `crps_max_distribution` (single-game weeks inherit the linear type-7
marginals); every arm also reports a common 320-draw empirical distribution
(`crps320`, tie-aware Brier) for a like-for-like comparison. Strict beat
probabilities follow the shared rule `FPTS > scoreToBeat`; draws or actual
scores equal to the score to beat never beat.

**Lineups and games.** Legal lineups are selected from as-issued medians only,
before any coupling or outcome join: each supported player's projection is
the median of their as-issued weekly-high distribution (single game: type-7
median; multi-game: exact independent CDF median). A roster-wide maximum-weight
bipartite assignment (`scipy.optimize.linear_sum_assignment`) fills
restrictive slots (PG/SG/SF/PF/C), flex slots (G/F) and UTIL slots; each
player at most once; eligible bench players are in the open-slot pool;
settled slots are fixed at their verified final exact score and removed from
the pool. Counted membership uses the verified schedule
(`weekAssignmentVerified` and verified `week`): verified corrections moved
in/out are applied, unverified assignments are excluded. Verified DNPs are
excluded nonappearance (never zero); pending/missing finals make the
player-week unsupported. Team total per draw ID = fixed settled score + the
selected open-slot players' weekly highs at that draw ID; a strict win goes
to the larger total and ties are reported separately.

**Exact custom scoring.** Complete lines are validated by
`scoring_line.validate_scoring_line` plus `joint.validate_line`, and rescored
with `scoring_line.score_scoring_line`/`score_box_arrays` (exact
`model.score` semantics: bonuses, `dd`/`td`, negative weights, minute-weighted
rules and Decimal half-up custom weights). Declared final FPTS must equal the
exact rescore within `1e-9`; a mismatch raises.

## 3. Weekly fixture and audit results

Fixture: `model/fixtures/prospective-2027/weekly/`
(`weekly-fixture.json` SHA-256 `540db8df…`; `schedule.json` validates through
`weekly.schedule_fixture()`; `decision-log.json` through
`weekly.decisions_fixture()`; `rotation-stub.json` SHA-256 `73bdc1a7…`).
Synthetic contract fixture, **not real evidence**: teamA vs teamB (audit
matchup) and teamC vs teamD (deterministic tie), week 9, 44 supported
player-weeks (17 one-game, 27 multi-game), 6 settled slots, 6 decisions.

| Audit requirement | Evidence (test + fixture artifact) |
| --- | --- |
| Shared opponents + teammates same-game dependence | Reproducible pair-level values from the committed fixture with the default seed (`couple_player_games`; asserted in tests): shared opponents pA_SF (nba1) vs pB_SG (nba2) in g1 — same-game **0.3625**, combined **0.3250**, role-only **0.0500**, independent **0.0625**, identity-stub feasible arm 0.2750; teammates pA_SF/pA_UTIL in g1 — same-game **0.2250**, combined **0.4250**, role-only **−0.0750**, independent **−0.0125**. Aggregate 191 same-game pairs (`fixture-evaluation.json`): same-game arm 0.280 (teammates 0.273, opponents 0.289), role arm 0.001, combined 0.284, independent 0.007, feasible stub 0.280. |
| Cross-game role persistence independent of same-game | 30 same-player cross-game pairs: role 0.281, combined 0.302, same-game 0.002, independent 0.003. Reproducible pair-level values: pA_SF g1/g2 — role **0.2750**, combined **0.3500**, same-game **0.0875**, independent **0.0000**; pB_G g3/g4 — role **0.2000**, combined **0.2833**, same-game **−0.0500**, independent **−0.0167**; three-game pB_G g3/g4/gIn checked directly. |
| Marginals preserved by dependence-only ablation | All 5 arms: 78/78 player-games, 0 FPTS mismatches, 0 minutes mismatches, 0 line-multiset mismatches, max abs diff `0.0`; empirical CDFs equal. |
| Shared opponents — schedule correction | `gCorr` verified week 10 (provisional 9) excluded from pB_PF's week-9 set with `schedule_correction_out`; `gUnv` unverified excluded with `schedule_unverified`; `gIn` verified week 9 (provisional 8) counted as `moved_in`; `verified_schedule_counts` nba1=2, nba3=1 (gUnv unverified), nba2=2 (gCorr week 10), nba4=4 (g3,g4,g7,gIn). |
| One-game week | 17 one-game player-weeks (pA_PG, pA_PF, pA_B2, pA_C, pB_C, teamC/D constants). pA_PG: counted `{g2}`, actual 22.95, strict beat 0.5 at 17.3 for every arm, CRPS identical across all arms (0.424632 one-game subset; multi-game 0.528323 independent → 0.535708 same-game → 0.733137 role → 0.742012 combined → 0.723287 feasible stub). |
| Restrictive slot + flex | `select_lineup`: C/PF/UTIL case → `{C:A(35), PF:B(34), UTIL:E(33)}` total 102, whereas most-flexible-first greedy yields 89; C/F/UTIL case → C=c_only, F=pf_only, UTIL=sf_only (67), c_pf/guard benched. Fixture: `PG=pA_G, G=pA_PG`; PF/C bench player pA_B2 at PF; bench pA_B1 at UTIL; each player once, eligibility checked; `infeasible` reported explicitly for no C-eligible player and empty pool. |
| Fixed settled slot | pA_C (C, g2) fixed at verified final 22.95; pB_C (C, g4) 22.95; teamC PG/C 36.15; teamD PG/C 36.15. Settled players removed from open pool; team totals = fixed + open weekly highs (test recomputes every arm from coupled draws). Wrong settled score → `settled_score_mismatch`; pending final → `settled_score_pending`; both make the team unsupported. |
| Tie case | Deterministic tie matchup: every draw home = away = 143.65 → W/L/T = (0, 0, 1), tie count 320 for all arms; realized outcome `tie`. Hand-audited mixed W/L/T: home `{L10:160,L12:160}` vs away constant L10 → (0.5, 0, 0.5); symmetric reverse (0, 0.5, 0.5); reliability homeWinBrier 0.125, awayWinBrier 0.125, tieBrier 0.25; audit matchup realized home 193.75 vs 191.55. |
| Exact custom scoring | Hand-checked primary scores: L10 = 9.4, L18 = 17.3, L32 = 31.9; `score_lines_exact` == `model.score` per line; custom `{pts:0.5, ast:0.755, min:0.01, tov:-0.3, …}` rescored through evaluation (actual = 11.00 low line, projection 13.265, 160/160 tie at scoreToBeat → 0.5 strict beat, realized tie not beat); Decimal half-up `3*0.005=0.015→0.02`; minute rule `0.5*18+0.05*33=10.65`; invalid lines (pts/reb mismatch, non-integer, negative/NaN/>60 minutes, missing/extra fields) rejected; declared fpts mismatch raises. |
| Strict beat probabilities (`FPTS > scoreToBeat`, ties do not beat) | dA-SF-low: exact 0.75, 320-draw 0.75, realized beat; dA-SF-tie at 31.9: 0.0 for every arm, realized tie not beat; dA-PG-onegame at 17.3: exactly 0.5 for every arm; dB-PF-schedule: selected `{g1,g3}`, `gCorr` excluded, exact 0.75 (3 games would be 0.875); dC-SG-tie at 22.95: 0.0, tie; dC-PF-low at 13.44: 1.0, beat. Hand array `[20,20,30]` at 20 → 1/3. |
| Verified game sets | pending final → `pending_final` unsupported, never zero; verified DNP → `all_verified_dnp`/`verified_dnp_nonappearance`, never zero; unverified schedule → `no_verified_counted_game`; removing the home pool → `home:lineup_infeasible`. |

Fixture decision details (independent exact / 320-draw, realized):

| Decision | scoreToBeat | selected | exact | empirical | actual | realized |
| --- | --- | --- | --- | --- | --- | --- |
| dA-SF-low | 17.30 | g1,g2 | 0.7500 | 0.7500 | 31.90 | beat |
| dA-SF-tie | 31.90 | g1,g2 | 0.0000 | 0.0000 | 31.90 | tie → not beat |
| dA-PG-onegame | 17.30 | g2 | 0.5000 | 0.5000 | 22.95 | beat |
| dB-PF-schedule | 17.30 | g1,g3 (gCorr excluded) | 0.7500 | 0.7375 | 22.95 | beat |
| dC-SG-tie | 22.95 | g5,g6 | 0.0000 | 0.0000 | 22.95 | tie → not beat |
| dC-PF-low | 13.44 | g7 | 1.0000 | 1.0000 | 14.85 | beat |

## 4. Real diagnostic A — Task 2 retained predictions, real team-weeks

Bounded retrospective diagnostic labelled `retrospective_diagnostic`; all
Task 2 blocks were already inspected. Inputs (read-only): Task 2
`cases/outcomes` and retained `predictions-merged.npz` `hmm_current` R7
(pre-week) draws; real Sleeper league `1411448359499075584` rosters 1–4 and
slot structure (`PG,SG,G,SF,PF,F,C,UTIL×3`, 5 bench) from the 2026-12-29
replay refresh capture; positions from the Sleeper NBA directory mapped
through the main-DB snapshot `people` mapping (hashes in
`diagnostic-summary.json.sources`). Real completed Monday–Sunday weeks 8, 9,
10 (`2026-12-07..13`, `12-14..20`, `12-21..27`); matchups roster1–2 and
roster3–4 each week → **6 matchups, 12 team-weeks, 4 rosters**; 68 roster
players (65 with at least one forecasted game in the window; 3 with none; no
roster exclusions), 539 forecasted player-games, 195 player-weeks.

Cohort/fallback counts: 182 supported player-weeks (16 one-game, 166
multi-game); 13 unsupported: 9 `no_verified_counted_game`, 4
`all_verified_dnp`; 50 distinct players selected in supported lineups; all 6
matchups supported; 0 settled slots (no verified locked/settled scores were
retained for these weeks → real locked-choice grading deferred).

Caveats: roster membership comes from the 2026-12-29 capture applied to the
earlier weeks (diagnostic roster construction; not origin-known for those
weeks) and only R7 origins are used in this bounded run; the real NBA
team-identity of each player comes from the verified Task 2 outcome. No
look-ahead enters the forecasts, lineup selection (as-issued medians only), or
outcome joins; the diagnostic is not release-eligible.

| Metric (n=182 player-weeks; 6 matchups) | independent | joint_same_game | joint_role_persistence | joint_combined |
| --- | --- | --- | --- | --- |
| Weekly-high CRPS, arm-native | **3.3545** (exact) | 3.3507 | 3.4862 | 3.4911 |
| Weekly-high CRPS, 320-draw empirical | 3.3540 | **3.3507** | 3.4862 | 3.4911 |

For the four joint/baseline-coupled arms the exact and 320-draw empirical
values coincide (the empirical max distribution is the same object); only the
independent arm has a distinct exact product-CDF value, so rows that quote
both label them explicitly (multi-game independent exact 3.1979 vs empirical
3.1973; selected-lineup independent exact 3.2184 vs empirical 3.2226). The
one-game rows are identical because a single game's exact max distribution is
its empirical draw distribution.
| Multi-game CRPS (n=166): independent exact / 320-draw empirical | 3.1979 / 3.1973 | **3.1937** | 3.3423 | 3.3477 |
| One-game CRPS (n=16) | 4.9793 | 4.9793 | 4.9793 | 4.9793 |
| Selected-lineup CRPS (n=143): independent exact / 320-draw empirical | 3.2184 / 3.2226 | **3.2137** | 3.2984 | 3.2906 |
| Weekly-high mean Brier (grid 10.6/16.5/19.95/22.35) | **0.1422** | 0.1426 | 0.1521 | 0.1526 |
| Mean P(weekly high > actual), strict tie probe | 0.4859 | 0.4854 | 0.4227 | 0.4241 |
| Same-game Spearman (908 pairs) | 0.0006 | **0.4291** | 0.0029 | 0.4295 |
| — teammates / shared opponents | −0.0008 / 0.0017 | 0.4302 / 0.4282 | 0.0014 / 0.0042 | 0.4290 / 0.4299 |
| Cross-game same-player Spearman (2126 pairs) | −0.0016 | −0.0006 | **0.4314** | 0.4299 |
| Marginals preserved | 539/539 exact | 539/539 exact | 539/539 exact | 539/539 exact |
| Matchup home-win Brier (n=6) | 0.2284 | 0.2328 | **0.2207** | 0.2364 |
| Matchup away-win Brier / tie Brier | 0.2284 / 0.0 | 0.2284 / 0.0 | 0.2207 / 0.0 | 0.2358 / 0.000002 |
| Mean predicted home win (realized 0.5) | 0.5026 | 0.5063 | 0.5229 | 0.5271 |
| Mean predicted tie (realized 0.0) | 0.0 | 0.0 | 0.0 | 0.0005 |

Matchup reliability (n=6 only; descriptive, no gate): realized outcomes were
3 home wins and 3 away wins (w8 r1v2 home 258.95–240.85; w8 r3v4 home
235.45–232.50; w9 r1v2 home 275.75–263.60; w9 r3v4 away 228.00–248.50; w10
r1v2 away 257.95–290.10; w10 r3v4 away 225.55–271.10). Independent predicted
home win ranged 0.238–0.953 (mean 0.5026) and got the two close games right
but overconfident on one; same-game, role and combined predicted probabilities
shifted only modestly (0.244–0.956, 0.266–0.947, 0.284–0.953) and Brier
differences are within one or two matchups — **not evidence of a ranking**.
No tie occurred in these 6 realized matchups; tie probabilities are near 0.
The combined arm had **1 draw of 320** tied in `w8-roster1-vs-roster2`
(mean predicted tie 0.000521 = (1/320)/6); every other arm and matchup had 0
tied draws.

Dependence effect on weekly-high CRPS is dominated by multi-game weeks:
same-game coupling is within ±0.004 CRPS of independent (slightly better
here), while cross-game role persistence increases weekly-high CRPS by ~0.13
because it removes within-week diversification (the weekly max behaves more
like one game) and its predicted beat-at-actual probability is lower
(0.42 vs 0.49). That is the expected qualitative signal of a positive
cross-game role factor; whether it is desirable for Lock-In/upside decisions
is a reviewer/objective question, not a release claim. Matchup totals move
more under same-game coupling because each side sums several players, some of
whom share NBA games (teammates and shared opponents across the two rosters).

**Auditability note (scenario A).** Scenario A persists aggregate dependence
and marginal checks only: no per-draw or pair-level records are saved for the
539 real player-games, so the 0.4291 mean same-game Spearman and the 539/539
marginal-preservation result are aggregate-only in committed evidence. The
aggregates match independent recomputation by the reviewer; the fixture and
scenario B are fully reproducible from committed draws
(`fixture-evaluation.json`, `ii5-feasible-real-games.json`). Retaining
scenario-A draws and pair records in a future run is an auditability follow-up.

**II.5 feasible-team arm in scenario A: unsupported / pending coverage.** The
real rotation fixture covers its own real 2025-12-02 games and synthetic 2027
audit games, 0 of the 539 Task 2 2026-12 player-games; `feasible_team_combined`
is therefore reported unavailable for all 6 matchups (`rotation_fixture_coverage`),
with 0 weekly-high rows, 0 dependence pairs and 0 marginal checks. The identity
stub was not substituted on real cases.

## 5. Real diagnostic B — II.5 feasible-team combined arm on real games

Because the rotation fixture does not overlap the Task 2 2026-12 team-weeks,
the feasible-team combined arm was evaluated on the rotation fixture's **real**
games: `0022500318` (PHI @ WAS, 2025-12-02) and `0022500320` (BOS @ NYK,
2025-12-02). Four NBA teams are used as diagnostic rosters (the 2025 season
has no origin-known fantasy roster capture in this workspace), with the real
league slot structure and positions from the Sleeper directory; matchups are
the two real games (home/away as in the fixture schedule). 68 player-games /
68 players (all one-game weeks), 68/68 complete coherent box lines exactly
rescored under primary weights (rotation fixture's rounded FPTS verified
within 2e-6 before rescoring); 44 supported player-weeks (`verified_played`),
40 selected in lineups; 24 unsupported: 17 `pending_final`, 7
`all_verified_dnp`.

The 8 official-zero rotation players (all status `out`, `officialZero=true`,
none Doubtful) are now excluded from the diagnostic roster pool by the
eligibility filter (reviewer correction F3; `_parse_rotation_dir` previously
dropped `eligible`/`status`/`officialZero`, so the filter was latent and those
players stayed in the roster pool). Their forecasted player-games remain in
`playerGames` and are reported `pending_final` (no verified outcome), so the
17 `pending_final` rows are unchanged and there is **no metric or lineup
impact**: unsupported players never entered the open-slot pool, the selected
40, or any weekly-high/matchup/beat metric. After the fix the full
`ii5-feasible-real-games.json` differs only in `infeasiblePlayers` roster
lists; the summary artifact is byte-identical. `pending_final` = 8 official
`out` players + 9 other players without a verified outcome.

Positions (Sleeper directory mapped through the snapshot `people` mapping)
covered 62/68 player-games; the 6 without a position entry are: 1642282 and
201569 (PHI) — supported `verified_played` players that are ineligible for
every slot and unselected (2 of the 4 supported-unselected rows); 1642917,
1641787, 1641998 — unsupported `pending_final`; and 1628449 — unsupported
`all_verified_dnp`. The other 2 supported-unselected players (1630264 WAS,
1642873 BOS) are eligible bench players. Position membership is not persisted
per player in the evidence artifacts; selection/unsupported status is
verifiable from `ii5-feasible-real-games.json`. No settled slots; no Lock-In
decisions.

Task 2 retained predictions exclude the development block entirely
(0/68 player-games for these 2025-12-02 games), so this scenario compares
dependence arms on II.5's feasible draws rather than Task 2 vs II.5 marginals;
`feasible_team_combined` is the combined coupling on the II.5 feasible
marginals with its own seed (marginal source `real_rotation_fixture`, 68/68
covered, 0 stub fallback).

| Metric (n=44 player-weeks, all one-game; 2 matchups) | independent | joint_same_game | joint_role_persistence | joint_combined | feasible_team_combined |
| --- | --- | --- | --- | --- | --- |
| Weekly-high CRPS (exact = 320-draw) | 3.1047 | 3.1047 | 3.1047 | 3.1047 | 3.1047 |
| Selected-lineup CRPS (n=40) | 3.3209 | 3.3209 | 3.3209 | 3.3209 | 3.3209 |
| Weekly-high mean Brier | 0.0850 | 0.0850 | 0.0850 | 0.0850 | 0.0850 |
| Mean P(weekly high > actual) | 0.3977 | 0.3977 | 0.3977 | 0.3977 | 0.3977 |
| Same-game Spearman (874 pairs) | −0.0053 | **0.4012** | 0.0013 | 0.4181 | 0.4260 |
| — teammates / shared opponents | −0.0174 / 0.0062 | 0.4012 / 0.4013 | 0.0023 / 0.0002 | 0.4173 / 0.4189 | 0.4247 / 0.4271 |
| Cross-game pairs | 0 (all one-game weeks) | 0 | 0 | 0 | 0 |
| Marginals preserved | 68/68 exact | 68/68 exact | 68/68 exact | 68/68 exact | 68/68 exact |
| Matchup home-win Brier (n=2) | 0.0378 | 0.0358 | 0.0536 | 0.0419 | 0.0368 |
| Mean predicted home win (realized 0.5) | 0.5906 | 0.5719 | 0.5844 | 0.5609 | 0.5625 |

Realized: PHI 140.25 vs WAS 117.50 (home win; home predicted 0.919
independent, 0.897 same-game, 0.869 role, 0.866 combined, 0.881 feasible);
BOS 116.85 vs NYK 117.45 (away win by 0.60; home predicted 0.263, 0.247,
0.300, 0.256, 0.244). As expected for one-game weeks, **weekly-high CRPS and
strict-beat metrics are identical across arms** (the marginal max distribution
is unchanged by coupling); only team totals and matchup probabilities move,
through same-game dependence of the summands. n=2 matchups: descriptive only.

## 6. Verification and reproduction

Tests (31, fixture/synthetic only; `~10 s`):

```
PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 model/.venv/bin/python -m unittest model.test_challenger_joint_weekly
# Ran 31 tests in 9.547s — OK
```

Diagnostic + fixture rebuild (read-only DB; ~25 s, bounded memory):

```
PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 model/.venv/bin/python implementation/prospective-2027/part-2-task-6/build_fixture.py
PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 model/.venv/bin/python implementation/prospective-2027/part-2-task-6/run_diagnostic.py
```

Fixture regeneration reproduces the same hashes. Source/artifact hashes are in
`implementation/prospective-2027/part-2-task-6/SHA256SUMS` and in
`diagnostic-summary.json` (`sources`, `fixtureArtifacts`); the rotation
manifest hash and per-file hashes are pinned there and in the handoff.

## 7. Gate recommendation and open dependencies

**Recommendation: descriptive/diagnostic only; no arm is recommended for
release or promotion from this batch; no release gate is claimed.** The
fixture exercises the contract behaviour; the retrospective diagnostic is
bounded (3 weeks × 4 real rosters, 6 matchups; 2 real feasible games), all
Task 2 blocks were already inspected, roster membership is a post-week
diagnostic construction, only R7 origins were run, and no verified locked
choices exist. If the reviewer advances a joint arm, the concrete next step
is a predeclared fresh-origin comparison (H24-style or week-ahead origin) with
frozen marginal source, factor strength and decision objective, on matched
eligible weeks. `joint_same_game` is the only joint arm whose **weekly-high
CRPS and strict-beat probabilities** do not worsen on either real scenario:
in A the 320-draw CRPS improves slightly (3.3540 → 3.3507; exact 3.3545 →
3.3507) and mean P(beat at actual) is essentially unchanged (0.4859 →
0.4854), while **mean Brier is +0.0004 worse** (0.1422 → 0.1426, within
noise); in B (one-game weeks) weekly-high/beat metrics are identical. On the
fixture its mean Brier is also +0.0006 worse (0.0357 → 0.0363) while CRPS is
+0.0045 worse. So the arm barely moves weekly-high accuracy and should be
assessed primarily on matchup/win-probability behaviour; the reviewer should
first decide whether same-game dependence matters for that product before
spending fresh origins on role persistence.
`joint_role_persistence`/`joint_combined` reduced predicted beat-at-actual
probability and increased weekly-high CRPS on multi-game weeks in the
inspected diagnostic; treat that as a hypothesis to test on fresh origins,
not a result.

Open dependencies / limitations:

- **II.5 fixture (resolved for integration)**: real rotation fixture available
  and pinned (manifest `7373bc82…`); it does **not** cover the Task 2
  2026-12 real team-weeks, so the feasible-team combined arm is evaluated on
  the II.5 real 2025-12-02 games and on the synthetic weekly fixture (identity
  stub), not on scenario A. A future real feasible-rotation draw package on
  the Task 2 2026-12 weeks would let the feasible-team arm run directly in
  scenario A.
- **No verified real locked/settled scores** for the inspected weeks → real
  locked-choice grading and fixed-settled-slot behaviour on real data remain
  deferred; settled-slot behaviour is audited on the fixture only.
- **Origin coverage**: only R7 retained origins were evaluated; R1/R3
  sensitivity, multi-origin grouping and week-ahead origins are not in this
  bounded run.
- **Real roster/position provenance**: fantasy rosters from the 2026-12-29
  capture (applied to earlier completed weeks) and NBA positions from the
  Sleeper directory; both are diagnostic inputs, not origin-known for the
  target weeks. No real player-position table exists in the Task 2 dataset.
- **2025-12-02 baseline**: Task 2 retained predictions exclude the
  development block, so scenario B cannot compare Task 2 vs II.5 marginals.
- **`feasible_team_combined` on the fixture** is the identity/independent stub
  (real rotation fixture covers none of the synthetic fixture player-games);
  the stub is labelled and never reported as real evidence. Real feasible
  draws with complete lines are exercised in scenario B and in tests.
- **Scenario-A auditability**: dependence and marginal-preservation evidence
  for the 539 Task 2 player-games is aggregate-only (no retained draws or
  pair records); retaining them for independent recomputation is a follow-up.
- **Rotation eligibility parsing** (fixed in the review pass): the II.5
  parser now preserves `eligible`/`status`/`officialZero`/`absence`, and
  scenario B excludes the 8 official-zero players from the roster pool; no
  metric, count or lineup changed (those players were already unsupported
  `pending_final`).

## 8. Reviewer corrections applied (2026-12-31)

Independent review: `implementation/prospective-2027/coordinator/review-ii5-ii8.md`
§3 (verdict **PASS WITH FINDINGS**, minor only) and §7 item 3. No metric,
cohort count, unsupported/lineup outcome or gate conclusion changed; the
descriptive/no-release recommendation is unchanged.

| Finding | Correction applied |
| --- | --- |
| F1 multi-game/selected-lineup labels | §4 table now labels independent exact vs 320-draw empirical explicitly: multi-game 3.1979 exact / 3.1973 empirical (joint arms exact = empirical 3.1937/3.3423/3.3477); selected-lineup 3.2184 exact / 3.2226 empirical (joint arms 3.2137/3.2984/3.2906); explanatory sentence added. Handoff §4 updated with the same labels. |
| F2 "only arm that does not worsen…" | §7 and handoff §5 now state `joint_same_game` does not worsen weekly-high CRPS or strict-beat probabilities (A: CRPS 3.3540 → 3.3507; beat-at-actual 0.4859 → 0.4854; B identical), while mean Brier is +0.0004 worse in A (0.1422 → 0.1426, within noise) and +0.0006 worse on the fixture (0.0357 → 0.0363). Gate text now asks the reviewer to assess it on matchup/win-probability behaviour before fresh origins. |
| F3 "8 Out/Doubtful removed from rosters" | `_parse_rotation_dir`/`_load_stub_package` now preserve `eligible`/`status`/`officialZero`/`absence`; scenario B's eligibility filter now actually excludes the 8 official `out` players from the roster pool. Their forecasted player-games remain in `playerGames` and are still reported `pending_final` (17 unchanged); no metric or lineup change. Report §5 and handoff §4/§6 document the latent bug, the fix and the no-impact result. `ii5-feasible-real-games.json` regenerated (only `infeasiblePlayers` rosters changed); summary byte-identical. |
| F4 stale pair-specific Spearman values | Report §3 rows and tests now use reproducible default-seed pair-level values: shared opponents pA_SF/pB_SG g1 same-game 0.3625, combined 0.3250, role 0.0500, independent 0.0625, feasible stub 0.2750; teammates same-game 0.2250, combined 0.4250, role −0.0750, independent −0.0125; cross-game pA_SF g1/g2 role 0.2750, combined 0.3500, same-game 0.0875, independent 0.0; pB_G g3/g4 role 0.2000, combined 0.2833, same-game −0.0500, independent −0.0167. Asserted in tests; aggregate 191-pair/30-pair values unchanged. |
| F5 scenario-A aggregate-only auditability | §4 auditability note and §7 limitation added; fixture and B remain fully reproducible from committed draws; retaining A draws/pair records is recorded as a follow-up. |
| F6 "2 draws of 320" | §4 corrected to 1 draw of 320 in `w8-roster1-vs-roster2` (combined arm; 0 in every other arm/matchup; mean predicted tie 0.000521 = (1/320)/6). |
| F7 "6 players had no position…" | §5 corrected from persisted facts: 62/68 had positions; the 6 without a position entry are 2 supported `verified_played` players (1642282, 201569) ineligible for every slot and unselected, 3 `pending_final` (1642917, 1641787, 1641998) and 1 `all_verified_dnp` (1628449); the remaining 2 supported-unselected players (1630264, 1642873) are eligible bench. Position membership itself is not persisted per player in evidence; selection/unsupported status is verifiable from `ii5-feasible-real-games.json`. |
| F8 "45 players" | Report §1 table and `model/fixtures/prospective-2027/weekly/README.md` corrected to 44 (fixture has 44 players / 78 player-games). |
| F9 `skippedConstant` cosmetic | Not changed (cosmetic aggregate field; counts constant pairs only). |

Files updated in this pass: report (this file), `handoff.md`, `runbook-addendum.md`,
`run_diagnostic.py` (eligibility-filter fields/comment), `model/challenger_joint_weekly.py`
(parser metadata), `tests/test_challenger_joint_weekly.py` (pair-level
assertions), `model/fixtures/prospective-2027/weekly/README.md`, and the
evidence `SHA256SUMS`. Fixture data bytes, the pinned II.5 rotation fixture
(`7373bc82…`), scenario-A artifacts, the fixture artifacts and
`ii5-feasible-real-games-summary.json` are unchanged; `diagnostic-summary.json`
was regenerated (timestamp/hashes only) and `ii5-feasible-real-games.json`
only in `infeasiblePlayers` lists. No shared files edited; no commit/push.
