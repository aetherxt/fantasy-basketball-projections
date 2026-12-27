# A12a — Origin roster/team/opponent resolver (durable handoff report)

- **Assignment:** A12a — Origin roster/team/opponent resolver (`plan/corrective-audit/origin-only-team-identity.md#subagent-assignments`)
- **Status:** Complete for the A12a implementation slice — origin-only resolver, grading/forecast separation, caller cleanup, fixture/tests and patch delivered. Real feature-dataset rebuild, feature-version bump and real-data leak counts remain A12b scope (§6).
- **Completed at (UTC):** 2026-12-21T14:44:29Z (`20261221-144429`)
- **Track root:** `/home/aether/Documents/fantasy/fantasy-projections/fantasy_projections/subagent_work/fantasy-projections-track-goal-corrective-a12a-20261221-022627`
- **Unified source patch:** `implementation/goal-corrective-a12a-patch-20261221-144429.diff`
- **Fixture package:** `fantasy_projections/fixtures/goal_corrective_a12a/origin_identity_fixture.json` (track-local; shared publication root is read-only for A12a)

All fixture data in this work is **synthetic contract data only**. No model was fitted, chosen or activated; no production default, scoring weight, constraint, model artifact or database was changed or written. No real-evidence sample was counted.

---

## 1. Scope delivered

1. **Origin-only identity resolver** in `replay_origin.py` (`ORIGIN_IDENTITY_VERSION = "origin-identity-1"`):
   - `resolve_origin_identity(evidence, *, player_id, game_id, target_date)` accepts only origin evidence and the player/game/target-date identity tuple. It does not accept an outcome row; passing `outcome=` raises `TypeError`.
   - `resolve_origin_membership`, `resolve_origin_schedule` and `resolve_origin_matchup` separate roster/transaction membership from schedule authority and matchup side resolution.
   - Origin team/opponent/home-away/scheduled-tipoff are built from origin-known roster/team spell, dated transaction, saved roster snapshot, last known appearance proxy and origin-known schedule revision. Unknown membership or absent/unconfirmed scheduled matchup yields unavailable/provisional fields plus reason codes, and is retained in coverage accounting.
   - A schedule whose version/fetch time is after the origin, unknown, unparseable or non-strict-prospective is explicitly non-authoritative and never contributes opponent, home/away or tipoff.
2. **Grading separation** in `replay_origin.py`:
   - `resolve_target_team` (and explicit alias `resolve_grading_target`) is grading-only: it canonicalizes the actual target outcome team/opponent, calls the origin resolver, and returns `actualTeam`/`actualOpponent`, `forecastTeam`/`forecastOpponent`/`forecastHomeAway`/`forecastScheduledTipoff`, `forecastScheduleSource`/`forecastScheduleAuthoritative`, `teamChanged`/`teamMismatch`/`opponentMismatch`, `originIdentity`, `identityReasons`, `exclusionReasons` and `usable`. Its exclusion reasons never enter pregame features or coverage.
3. **Pregame case origin-only semantics** in `ml_features.py`:
   - `_resolve_team_context` consumes only the resolver identity; it ignores recorded target `team`/`opponent`. Outcome identity fallback is removed.
   - `build_pregame_case` removed outcome team/opponent confirmation/reasons/disposition; `team_origin_confirmed` now means origin membership agrees with authoritative origin schedule; `team_identity_outcome_fallback` is a constant `0.0` schema placeholder until A12b versions/rebuilds columns.
   - `teamResolution`, `sourceVersions.originIdentityVersion` and schedule provenance are emitted from origin identity. The 283 feature columns, schema and `FEATURE_VERSION="pit-ml-features-1"` are unchanged (A12b owns column/version changes).
4. **Shared forecast construction helpers** in `replay_origin.py`:
   - `forecast_game_from_identity(identity, *, game_id=None, target_date=None, week=None)` populates home/away/tipoff only for a confirmed origin matchup and otherwise leaves them `None`; `forecast_player_from_identity(identity, player_id)` emits team/nbaTeamId only when origin team is known.
   - `production_forecast` uses origin evidence only for unresolved opponents and normalizes an unknown-opponent game to avoid surfacing the player's own team as opponent.
5. **Forecast-caller cleanup** in `backtest.py`, `form_validation.py`, `joint_validation.py`, `weekly_validation.py`, `role_validation.py`, `short_game.py`, `thin_history.py`:
   - Forecast identity is resolved with `resolve_origin_identity` before any target outcome team/opponent is consulted.
   - Grading eligibility (`resolve_grading_target`) is checked only after the forecast/draws have been computed; target outcome mutations can change later grading exclusion/labels but not the forecast.
   - `weekly_validation` now includes origin schedule evidence where it was previously disabled; provenance records identity/team/opponent/schedule fields.
   - Legacy diagnostic/fixture paths without evidence remain direct-fixture only and are documented (`advanced_validation.py` docstring, `form_replay.py` A18/A19 scope note).
6. **Fixture, tests and patch:** 15-scenario versioned fixture, `test_origin_identity.py` (7 tests), updated stale assertions in `test_ml_features.py`, origin-schedule fixture in `test_form.py`, canonical-tipoff comparison in `test_ml_replay.py`, and a unified patch against baseline.

---

## 2. Baseline and read-only verification

| Item | Value |
| --- | --- |
| Baseline root | `/home/aether/Documents/fantasy/fantasy-projections/fantasy_projections/subagent_work/fantasy-projections-baseline-goal-corrective-20261221-022627` |
| `BASELINE.json` SHA-256 | `e07b5ce853b1218a3401e028777a3eeeb2229dedcb03ffd9f2ab563bef60ae1a` |
| `MANIFEST.sha256` SHA-256 | `05a1100e64d639bfb805c05d0f00ef6da3c65a05b1153af01002c823c3d9092f` |
| Baseline DB | `.../baseline.../data/player-projections.sqlite3` |
| Baseline DB size / SHA-256 | `77,225,984` bytes / `28b9d07a1a2c5fe6a1c858c5ba2374b116fd650cbea5a48286b108bc3926a1c7` |
| Track `data` symlink | points to baseline `data/` (unchanged, read-only use) |
| Baseline DB recheck after all work | `28b9d07a1a2c5fe6a1c858c5ba2374b116fd650cbea5a48286b108bc3926a1c7` (unchanged) |

Key baseline source hashes:

- `replay_origin.py` `2c6ba2c453e1682eda23000410775035840be4ccd57af0c8c9eff3d1e87798cc`
- `ml_features.py` `55189f7457d74649fd1386714dbe478124bdce50db3086129aaa0246ba1ec15c`
- `test_ml_features.py` `c4d04c660966e8f0de8cfdecc6dddd6aababf380216053d333041933f64e84c0`
- `test_replay_origin.py` `ae0413ab370f87cf346c576763a876a3973fa941da55901b2673ce5c0a40cc0c`

No writes were made to main, plan, baseline, shared contract/fixture directory, other tracks or database files. Temporary probe/apply-check files existed only under `/tmp/opencode/a12a-*` and were removed after verification (§5.7). The fixture and patch are delivered in this track's `fantasy_projections/` and `implementation/`; the shared publication directory was treated as read-only.

---

## 3. Files, functions and semantics

### 3.1 Changed source/test/fixture files (15 files in patch)

| File | Baseline SHA-256 | Track SHA-256 | Diffstat | Key changes |
| --- | --- | --- | --- | --- |
| `fantasy_projections/replay_origin.py` | `2c6ba2c4…` | `0c1997c3c48a0ad448043637ccf1d31ab5d3056c1736e824a4653775f5c74d22` | +789/-24 | Resolver, shared identity constants/helpers, schedule authority, grading wrapper, forecast helpers, unresolved-opponent normalization. |
| `fantasy_projections/ml_features.py` | `55189f74…` | `5c792cbd1a98c8316a7622dc0a786df40c6873dd5073c85f376f3c7a55cca89e` | +76/-115 | Origin-only `_resolve_team_context`/`build_pregame_case`; no outcome fallback/confirmation. |
| `fantasy_projections/backtest.py` | `c1bfa310…` | `ffe1fda01776f721632e88acbd9126604cbe5a88c24813ed7173be47da52aa40` | +23/-26 | Origin identity forecast; grading check after forecast. |
| `fantasy_projections/form_validation.py` | `4ad9daa2…` | `28c2cfb3d0e8facec8a0cfa8972443731aaa7561952f40d6db34e4b966257c94` | +117/-84 | Origin identity in single/week replay; grading after forecast; `_case_game_for_forecast` identity-only. |
| `fantasy_projections/joint_validation.py` | `cee18773…` | `d357a2ced9d6c4b7ac01ba1e15a440f54356492da783cc79f024b3ba8340fded` | +18/-47 | Origin identity forecast; grading after arms. |
| `fantasy_projections/weekly_validation.py` | `9e0b874e…` | `dd4133d1849621a73024d9c57902a1ec483d2e9f2a56e2be4e6f2624e59e8675` | +59/-40 | Origin identity/schedule forecast; grading after all week forecasts; identity provenance. |
| `fantasy_projections/role_validation.py` | `390742cb…` | `176b0a71fa33e81dc0750dbb32ebbffbbf4cc57bccae8f1a5c8cf6cbdb034a45` | +8/-19 | Identity from resolver helpers; no outcome fallback team/opponent. |
| `fantasy_projections/short_game.py` | `b808d030…` | `521724412880b432c831187d16f86bf22e5e0e9792243a5e3552f5ede7aac7a4` | +15/-16 | Origin identity for evidence-backed cases; legacy direct fixture path retained only without evidence. |
| `fantasy_projections/thin_history.py` | `15e76118…` | `ddf72e50510af46b13318e6d88d20c442b02004fdbb7acb57e5f229c6e3d968f` | +19/-22 | Same origin identity cleanup; target_profile built only from date/game/origin team. |
| `fantasy_projections/advanced_validation.py` | `2a45fe4c…` | `75820125cc5fe179f57f1011a9425847fb2304e4a426c54a235269a9df1d3d38` | +9/-0 | Docstring marks legacy direct-fixture diagnostic non-authoritative/out-of-scope. |
| `fantasy_projections/test_origin_identity.py` | — (new) | `d712c4ecb77884d17a55fdd90a7717c29c38fcf031c0155af340b3480249816c` | +543/-0 | 7 origin-identity, schedule, grading-separation and mutation-invariance tests. |
| `fantasy_projections/test_ml_features.py` | `c4d04c66…` | `117b7738d4b1ae6bd7e0eec717043b106c330099c7403166fe651e9d36393926` | +32/-10 | Stale outcome-fallback expectations updated to origin-only semantics. |
| `fantasy_projections/test_form.py` | `cc5e8436…` | `aa0e941bd7bd29b82c1ea92bbe364a06f82b4760e8253a6c88a877e1058d131b` | +18/-1 | Role-replay fixture seeds origin-known schedule revision so closing validation no longer needs leaked target opponent. |
| `fantasy_projections/test_ml_replay.py` | `26d15000…` | `8eabc0953f31e5088815999c43fc8dc71d02157770152cc04e05828818b72372` | +4/-1 | Compares forecast tipoff to canonical origin identity metadata as parsed UTC instants. |
| `fantasy_projections/fixtures/goal_corrective_a12a/origin_identity_fixture.json` | — (new) | `96d3d2cc3b65ee4772bc97ab67ae28d751d0a3d30872ddedab28d722b20eb74b` | +4232/-0 | 15-scenario synthetic contract fixture (`goal-corrective-a12a-origin-identity-fixture-1`). |

Baseline `player_schedule.py`, `schedule.py` and `test_replay_origin.py` were not modified. `form_replay.py` was not modified (A18/A19-owned legacy consumer; see §6).

### 3.2 Resolver interface

- `ORIGIN_IDENTITY_VERSION = "origin-identity-1"` (`replay_origin.py:57`).
- `resolve_origin_identity(evidence, *, player_id, game_id, target_date)` (`:2429`) returns a JSON-compatible mapping:
  - **Version/identity:** `version`, `playerId`, `gameId`, `targetDate`, `origin`.
  - **Membership:** `team`, `teamAbbr`, `teamSource`, `teamBasis`, `membershipStatus` (`verified`, `provisional`, `ambiguous`, `unavailable`), `membershipVerified`, `teamAvailability`, `rosterTeamAtOrigin`, `rosterSnapshotIssuedAt`, `teamProvenance`.
  - **Matchup:** `opponent`, `opponentAbbr`, `opponentSource`, `homeAway` (`1.0` home / `0.0` away / `None`), `homeAwaySource`, `scheduledTipoff`.
  - **Schedule authority/provenance:** `scheduleSource`, `scheduleKnownFrom`, `scheduleRevisionId`, `scheduleStrictProspective`, `scheduleAuthoritative`, `scheduleReason`, `scheduleEvidenceReason`, `scheduleApproximations`, `scheduleGameFound`, `scheduleGame`.
  - **Confirmation/reasons:** `confirmed`, `teamConfirmedBySchedule`, `matchupStatus` (`confirmed` only when membership/team is present in an authoritative origin schedule matchup, else `unavailable`), `reasons`, `provisional`, `provenance` (membership + schedule evidence).
- `resolve_origin_schedule(evidence)` (`:2000`) requires schedule evidence included, no approximation labels, `strictProspective=True`, parseable `knownFrom`, and `knownFrom <= origin`. A legacy saved schedule with parseable `knownFrom <= origin` is marked strict-prospective by `_schedule_at_uncached`; a legacy schedule with unknown or after-origin fetch time remains labelled an approximation and cannot be authoritative.
- `resolve_origin_membership(evidence, *, player_id, target_date)` (`:2134`) uses `player_schedule.derive_team_spells(..., as_of=origin)` over rows before target, plus role events known at the origin and the origin roster snapshot:
  - verified covering spells: exactly one team spell, or multiple resolving to the same team after canonical alias mapping; conflicting verified spells → ambiguous (`ORIGIN_ROSTER_AMBIGUOUS`); documented trade events matching the covering spell's `toTeam` and `effectiveDate <= targetDay` take precedence (`origin_trade_event`), otherwise `origin_history`;
  - stale snapshot vs observed spell/trade reconciles only when snapshot issue date is strictly before the spell start/trade effective date; same-day conflict remains ambiguous;
  - no verified covering spell: roster snapshot or last-appearance proxy is retained as `membershipStatus="provisional"`, `membershipVerified=False`, `teamAvailability="provisional"`, `ORIGIN_ROSTER_PROVISIONAL`; no proxy → `TEAM_UNAVAILABLE`, `team=None`.
- `resolve_origin_matchup(evidence, *, team, game_id, target_date=None, schedule=None, aliases=None)` (`:2340`) looks up the single origin-known game by game ID and canonicalizes home/away sides (numeric ID or abbreviation aliases). Opponent/home-away/tipoff are populated **only** when schedule is authoritative, game is found, both sides resolve to distinct teams, team is present on a side, and team/opponent are known. Otherwise fields stay `None` while `scheduleGameFound`/`scheduleGame` may remain as provenance.
- `resolve_target_team(evidence, outcome_row, *, player_id=None)` / `resolve_grading_target(...)` (`:2926`, `:3014`) are grading-only; see §1.2.
- `forecast_game_from_identity` / `forecast_player_from_identity` (`:2518`, `:2568`) are the shared caller-to-forecast builders. `forecast_game_from_identity` sets week from an authoritative origin schedule or the passed week and records `weekAssignmentSource` as `origin_schedule_authoritative` vs `origin_schedule_unavailable`.

Schedule/membership reason codes: `TEAM_UNAVAILABLE`, `ORIGIN_ROSTER_AMBIGUOUS`, `ORIGIN_ROSTER_PROVISIONAL`, `SCHEDULE_UNAVAILABLE_AT_ORIGIN`, `SCHEDULE_EVIDENCE_NOT_INCLUDED`, `SCHEDULE_AFTER_ORIGIN_PROVISIONAL`, `SCHEDULE_KNOWNFROM_UNKNOWN`, `SCHEDULE_KNOWNFROM_UNPARSEABLE`, `SCHEDULE_PROVISIONAL_NOT_AUTHORITATIVE`, `ORIGIN_TIMESTAMP_UNAVAILABLE`, `NO_SCHEDULED_GAME_AT_ORIGIN`, `SCHEDULED_MATCHUP_UNRESOLVED`, `ORIGIN_TEAM_ABSENT_FROM_SCHEDULED_MATCHUP`.

### 3.3 Pregame case and feature semantics

- `_resolve_team_context` (`ml_features.py:599`) ignores outcome team/opponent and exposes origin team source/basis/membership, `teamConfirmed` (origin membership/team + authoritative origin schedule agreement), opponent/source, home-away/source, scheduled tipoff, schedule source/authority/reason and identity reasons.
- `build_pregame_case` (`ml_features.py:994`):
  - `target` supplies only player/game/date identity; recorded target team/opponent/minutes/status/starter/box fields are not read.
  - `team`, `teamAbbr`, `opponent`, `homeAway`, `targetScheduledTipoff`, `forecastLeadHours`, `teamResolution`, schedule metadata and coverage reasons derive from the resolver identity only.
  - `team_origin_confirmed` = origin membership/team agrees with authoritative origin schedule (`team_ctx["teamConfirmed"]`); no future outcome comparison remains. `team_identity_outcome_fallback` is constant `0.0`.
  - Coverage retains all cases; missing identity/opponent/tipoff add explicit identity/schedule reasons plus `opponent_missing`/`scheduled_tipoff_unknown`, and feature missingness reflects unavailable values. `sourceVersions.originIdentityVersion = "origin-identity-1"`.
  - `FEATURE_VERSION = "pit-ml-features-1"`, `CONTRACT_VERSION`, `DATASET_VERSION`, `OUTCOME_VERSION`, `FIXTURE_VERSION`, 283 columns, feature groups and schema hashes are unchanged for A12b to own version/column migration.

---

## 4. Before/after reproduction of the baseline leakage bug

Baseline reproduction scripts under `/tmp/opencode/a12a-probe/` (deleted after verification) built evidence with no prior team rows/schedule/roster identity, then built the same pregame case for a target whose recorded outcome team/opponent was mutated from BOS/LAL (`1610612738`/`1610612747`) to GSW/HOU (`1610612744`/`1610612745`).

**Before (baseline) — no prior team row:**

```
caseA_team = 1610612738, caseA_opponent = 1610612747
caseB_team = 1610612744, caseB_opponent = 1610612745
teamSource = outcome_identity_fallback, opponentSource = outcome_identity_fallback
team_origin_confirmed = 1.0 (both A and B)
team_identity_outcome_fallback = 1.0 (both A and B)
target_team_known = target_opponent_known = 1.0 (both A and B)
A_reasons = B_reasons = ["zero_history", "team_identity_outcome_fallback", "scheduled_tipoff_unknown"]
changedFeatureCount = 0 (metadata/team/opponent changed; features happened to be null)
```

**Before (baseline) — prior team rows present (mutation changes context features):**

```
teamA/oppA = 1610612738 / 1610612747
teamB/oppB = 1610612744 / 1610612745
changedFeatureCount = 10
  context_estimated_pace, context_opponent_defensive_rating,
  context_attempts_factor, context_assists_factor, context_rebounds_factor,
  context_free_throws_factor, context_steals_factor, context_turnovers_factor,
  team_def_rating, team_pace
```

**After (track):**

- No-team-row mutation: both A and B resolve `team=None`, `opponent=None`, `homeAway=None`, `target_team_known=0.0`, `target_opponent_known=0.0`, `team_origin_confirmed=0.0`, `team_identity_outcome_fallback=0.0`, `teamSource=None`, `teamSource`/reasons identical and include `TEAM_UNAVAILABLE` + `SCHEDULE_UNAVAILABLE_AT_ORIGIN` + `opponent_missing`; `changedFeatureCount=0`, `changedMissingnessCount=0`, seed and caseId identical.
- Team-rows-present mutation (no origin roster or schedule identity): both A and B resolve `team=None`, `opponent=None`, `changedFeatureCount=0`, identical reasons/coverage. There is no outcome-derived fallback team/opponent/context.

Exact probe commands and representative outputs:

```bash
BASE=/home/aether/Documents/fantasy/fantasy-projections/fantasy_projections/subagent_work/fantasy-projections-baseline-goal-corrective-20261221-022627
TRACK=/home/aether/Documents/fantasy/fantasy-projections/fantasy_projections/subagent_work/fantasy-projections-track-goal-corrective-a12a-20261221-022627
PY=/home/aether/Documents/fantasy/fantasy-projections/fantasy_projections/.venv/bin/python
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2 NUMEXPR_NUM_THREADS=2
"$PY" /tmp/opencode/a12a-probe/repro_baseline.py "$BASE"   # changedFeatureCount=0, outcome_identity_fallback metadata
"$PY" /tmp/opencode/a12a-probe/repro_baseline_features.py "$BASE"  # changedFeatureCount=10
"$PY" /tmp/opencode/a12a-probe/repro_baseline.py "$TRACK"  # TEAM_UNAVAILABLE; changedFeatureCount=0
"$PY" /tmp/opencode/a12a-probe/repro_baseline_features.py "$TRACK" # changedFeatureCount=0
"$PY" /tmp/opencode/a12a-probe/probe_fixture.py "$TRACK"   # all fixture scenarios OK (ALL_OK)
```

Durable reproduction is in `test_origin_identity.py` (§5.1).

---

## 5. Fixture, tests, commands and results

### 5.1 Versioned fixture and acceptance coverage

`fantasy_projections/fixtures/goal_corrective_a12a/origin_identity_fixture.json`:

- `fixtureVersion`: `goal-corrective-a12a-origin-identity-fixture-1`
- `contractVersion`: `goal-corrective-a12a-origin-identity-contract-1`
- Raw file size/hash: `83,027` bytes / `96d3d2cc3b65ee4772bc97ab67ae28d751d0a3d30872ddedab28d722b20eb74b`
- Canonical JSON hash (`sort_keys=True, separators=(',',':')`): `17275a1791142b5059ffbf14185cff7d325f0c7d6aa22ebb3e1ad384172232e9`
- Contents: 15 scenarios, 4 snapshots, 21 appearances, 24 team-game rows, 3 role events, 2 schedule revisions (`sched-2027-8c264f3ce5a268ee` known `2027-01-15T00:00:00+00:00`; `sched-2027-626af1ab36a9fd85` known `2027-02-08T12:00:00+00:00`).
- Scenario IDs: `trade_known_before_origin_early`, `trade_known_before_origin_after_effective`, `trade_reported_after_origin`, `trade_reported_after_origin_late`, `ambiguous_roster_snapshot_conflict`, `zero_history_rookie_snapshot_identity`, `unknown_identity_unavailable`, `genuine_origin_known_matchup`, `schedule_corrected_after_origin`, `rescheduled_opponent`, `schedule_after_origin_approximation`, `no_prior_scheduled_game`, `stale_snapshot_reconciled_by_trade`, `same_day_snapshot_trade_conflict_ambiguous`, `same_day_spell_snapshot_conflict_ambiguous`.
- Coverage: trade known before origin (early and after effective date), trade reported after origin (early/late origin), ambiguous roster snapshot conflict and same-day conflicts, zero-history rookie provisional identity, unknown identity unavailable, genuine origin-known matchup (team/opponent/home/tipoff + context), schedule corrected after origin (early vs later origin), rescheduled opponent (same game ID, changed opponent/tipoff), schedule-after-origin approximation non-authoritative, no prior scheduled game, stale snapshot reconciled by trade.

`test_origin_identity.py` (7 tests, all pass):

1. `test_all_fixture_scenarios_resolve_expected_origin_identity` — all scenarios + later origins, expected team/source/opponent/home-away/tipoff/schedule authority/reasons and pregame case fields; asserts `team_identity_outcome_fallback == 0.0`.
2. `test_schedule_revisions_and_team_absence_never_leak_tipoff` — revision IDs, origin-known old revision vs later corrected revision; team absent from scheduled matchup clears opponent/home-away/tipoff while retaining schedule game provenance; rescheduled opponent uses each origin's known revision.
3. `test_grading_exclusions_are_separate_from_origin_forecast_identity` — post-origin trade outcome mismatch is flagged in grading wrapper while origin forecast identity stays pre-trade; no exclusion in pregame case; later origin proper trade resolves.
4. `test_target_outcome_mutations_leave_pregame_case_unchanged` — for all 15 scenarios (and later origins), mutates target team/opponent, starter, minutes, status, entire box-score row and outcome-status keys; asserts entire pregame case equality (features, missingness, metadata, seed, caseId, coverage, approximations, unavailable).
5. `test_late_final_box_row_correction_cannot_change_origin_case` — adds a final target box row published after origin that contradicts origin identity/status; evidence and pregame case are identical and resolve origin team/opponent.
6. `test_forecast_emission_and_fallback_are_invariant_to_target_outcome` — for genuine matchup, post-origin trade, schedule-after-origin approximation, zero-history rookie, unknown identity and no-scheduled-game scenarios, mutates outcome team/opponent/box/status and asserts identical forecast game/player, seed, forecast basis, reason codes, projected quantiles, draws, result opponent and trace opponent/context/matchup/seed; also verifies genuine matchup provides confirmed context and approximation/unknown cases do not fabricate opponent/home-away/tipoff.
7. `test_identity_api_accepts_only_origin_identity_inputs` — signature rejects `outcome=` keyword and only accepts origin evidence + player/game/target-date.

Updated existing tests: `test_ml_features.py` asserts origin-only unknown/fallback fields; `test_form.py` role replay seeds an origin-known schedule revision for closing validation; `test_ml_replay.py` compares tipoff instant semantics because origin identity metadata is canonical UTC while the caller game object spelling may be `Z`.

### 5.2 Exact verification commands and results

All Python commands used the pinned venv and thread caps:

```bash
PY=/home/aether/Documents/fantasy/fantasy-projections/fantasy_projections/.venv/bin/python
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2 NUMEXPR_NUM_THREADS=2
cd /home/aether/Documents/fantasy/fantasy-projections/fantasy_projections/subagent_work/fantasy-projections-track-goal-corrective-a12a-20261221-022627
```

```bash
"$PY" -m unittest \
  fantasy_projections.test_origin_identity \
  fantasy_projections.test_ml_features \
  fantasy_projections.test_replay_origin \
  fantasy_projections.test_form \
  fantasy_projections.test_ml_replay
# Ran 126 tests in 2.298s — OK
```

```bash
"$PY" -m py_compile \
  fantasy_projections/replay_origin.py fantasy_projections/ml_features.py \
  fantasy_projections/backtest.py fantasy_projections/form_validation.py \
  fantasy_projections/joint_validation.py fantasy_projections/weekly_validation.py \
  fantasy_projections/role_validation.py fantasy_projections/short_game.py \
  fantasy_projections/thin_history.py fantasy_projections/advanced_validation.py \
  fantasy_projections/test_origin_identity.py fantasy_projections/test_ml_features.py \
  fantasy_projections/test_form.py fantasy_projections/test_ml_replay.py
# PY_COMPILE_OK
```

```bash
"$PY" -m unittest $(ls fantasy_projections/test_*.py | sed 's#/#.#g; s#\.py$##')
# Ran 474 tests in 42.285s
# FAILED (failures=1, errors=1)
```

The two residuals are baseline/environment issues, not regressions from A12a:

1. `FAIL test_form_replay.ReplayRunnerTest.test_run_replay_short_circuits_unavailable_holdout_without_fitting` — `predeclaration.sha256Matches` is `False` because the predeclaration document is absent from isolated track copies; confirmed identical on baseline. `form_replay.py`/`test_form_replay.py` were not modified.
2. `ERROR setUpClass test_ml_components_real.RealComponentsIntegrationTests` — missing copied Part II fitted head artifacts under track `implementation/artifacts/part2/...`; no artifacts were created/modified and `test_ml_components_real.py` was not modified.

All other 472 tests pass. (The suite is run via the explicit module list because the `fantasy_projections` directory is a namespace package without `__init__.py`, so `unittest discover` cannot import it as a start directory.)

### 5.3 Fixture hash check

```bash
sha256sum fantasy_projections/fixtures/goal_corrective_a12a/origin_identity_fixture.json
# 96d3d2cc3b65ee4772bc97ab67ae28d751d0a3d30872ddedab28d722b20eb74b
```

### 5.4 Patch apply check and A01a merge-seam check

```bash
# Apply patch to clean writable copy of baseline fantasy_projections/
patch -p1 -d "$TMP/fantasy_projections-check" < implementation/goal-corrective-a12a-patch-20261221-144429.diff
# 15 files patched
diff -rq --exclude='__pycache__' "$TMP/fantasy_projections-check/fantasy_projections" fantasy_projections
# PATCH_APPLY_MATCHES_TRACK
```

```bash
# Temporary coexistence check: baseline + A01a patch, then A12a dry-run/apply
patch -p1 -d "$TMP/merge-root" < .../A01a/implementation/goal-corrective-a01a-patch-20261221-092638.diff
patch --dry-run -p1 -d "$TMP/merge-root" < implementation/goal-corrective-a12a-patch-20261221-144429.diff
# DRY_RUN_EXIT:0
# next Hunk #2 succeeded at 54 with fuzz 1 (constants region)
# Hunk #3 succeeded at 3108 (offset 1236 lines)
# next test_ml_replay Hunk #1 succeeded at 1387 (offset 349 lines)
```

After applying both in the temp copy, the focused A12a/A01a-compatible command passed:

```bash
"$PY" -m unittest \
  fantasy_projections.test_origin_identity fantasy_projections.test_ml_features \
  fantasy_projections.test_replay_origin fantasy_projections.test_form
# Ran 111 tests in 1.482s — OK
```

Merge-seam details for A01b/A12b/integration:

- Both patches modify only `replay_origin.py` in common. A01a inserts the cutoff/identity constants immediately after `KNOWN_FIT_KINDS` near the top (~baseline line 55) and a large ~1017-line shared cutoff block at baseline line ~123. A12a inserts the `player_schedule` import at baseline line 46 and `ORIGIN_IDENTITY_VERSION` after `ORIGIN_VERSION` (~baseline line 53), then inserts the resolver block at baseline ~1870 (before `production_forecast`), modifies `production_forecast` near baseline ~2193/2211, and replaces `resolve_target_team` near baseline ~2211–2260.
- Applying A01a first then A12a succeeds with **1 fuzz on the top constants hunk** (A01a places cutoff constants between `KNOWN_FIT_KINDS` and `NOON_UTC_RULE`; A12a's context expects `NOON_UTC_RULE` directly after `KNOWN_FIT_KINDS`). Reconcile that top hunk manually so `ORIGIN_IDENTITY_VERSION` remains alongside `ORIGIN_VERSION` and A01a cutoff constants stay before `NOON_UTC_RULE`.
- The resolver block shifts by ~1236 lines after A01a; patch applies with that offset. `test_ml_replay.py` insertion shifts by ~349 lines after A01a's test additions.
- No other A12a file overlaps A01a's patch (`ml_replay.py`, `ml_ensemble.py`, `ml_components*.py`, cutoff tests/fixtures are A01a-only).
- **A11a compatibility (calendar timing/sources):** A11a's patch edits `schedule.py`, `player_schedule.py`, `service.py`, `__main__.py`, `openapi.json`, `test_projections.py` and `fixtures/task11a/`; none of A12a's 15 files overlap. A12a resolves scheduled games only by exact `gameId` equality inside the origin-authoritative schedule revision (never by team/date/week inference), consistent with A11a's `identityVerified` exact-gameId handoff; week/timing source semantics remain A11a-owned and are preserved separately in `forecast_game_from_identity` (`weekAssignmentSource`). A combined temporary baseline + A01a + A12a + A11a apply succeeded, and the focused modules (`test_origin_identity`, `test_ml_features`, `test_replay_origin`, `test_form`, `test_ml_replay`) passed 132 tests.
- A01b/A12b should consume the A12a resolver interface and fixture; re-run both `test_pit_cutoff_fixture` and `test_origin_identity` after merge.

### 5.5 Baseline DB and integrity recheck

```bash
sha256sum .../baseline.../data/player-projections.sqlite3
# 28b9d07a1a2c5fe6a1c858c5ba2374b116fd650cbea5a48286b108bc3926a1c7 (unchanged)
stat -c '%s' .../baseline.../data/player-projections.sqlite3
# 77225984
```

### 5.6 Patch artifact

- Path: `implementation/goal-corrective-a12a-patch-20261221-144429.diff`
- SHA-256: `d913f938718f297ba59f12b377c6f55becda47979b87af8b395f53b9238d8e14`
- Size: `224,146` bytes / `6,859` lines
- Contains only the 15 `fantasy_projections/` source/test/fixture files listed in §3.1; excludes `implementation/`, `data/`, `__pycache__/`, artifacts, baseline metadata and plan files.

### 5.7 Temporary cleanup

`/tmp/opencode/a12a-probe/`, `/tmp/opencode/a12a-apply/`, `/tmp/opencode/a12a-mergecheck/`, `/tmp/opencode/a12a-finalcheck/`, `/tmp/opencode/a12a-patch*.diff`, `/tmp/opencode/a12a-patch-apply.log` and `/tmp/opencode/a12a-full-suite.log` were removed after verification.

---

## 6. Coverage, limitations, blockers and downstream handoff

### Limitations / blockers

- **Real feature dataset rebuild and leak audit are A12b scope.** This track delivers the resolver, fixture/tests, origin-only pregame semantics and caller cleanup; it did not rebuild the 127,638-case real dataset, fit models, or recompute real source/missingness/trade/rookie/rest/lead coverage counts. The brief's baseline counts remain the comparison baseline for A12b: 6,315 `teamSource=outcome_identity_fallback`, 80,736 `opponentSource=outcome_identity_fallback`, 125,586 `confirmed=true`, 2,052 `confirmed=false`.
- **Feature version/columns intentionally unchanged.** `FEATURE_VERSION="pit-ml-features-1"` and the 283-column schema are preserved. A12b owns renaming/removing `team_origin_confirmed` and the constant `team_identity_outcome_fallback` placeholder, version bump/manifest change, stale-model rejection and consumer test coordination (A01b/A01c). Until then, `team_origin_confirmed` is origin-only agreement semantics (never future-outcome agreement) and `team_identity_outcome_fallback` is always `0.0`.
- **Real coverage/fallback counts for the A12a fixture** are synthetic contract checks only, not real-evidence counts or performance claims.
- **`form_replay.py` remains a legacy consumer** that builds some forecast/upcoming objects from target outcome team/opponent and caller schedule; it does not call `resolve_target_team`, belongs to A18/A19 scope, and must not be cited as authoritative origin identity. `advanced_validation.py` keeps its legacy direct-fixture diagnostic path with an explicit non-authoritative docstring note. Legacy no-evidence fixture paths in `short_game.py`, `thin_history.py` and `form_validation.py` remain for fixture tests only.
- **Schedule gate in `weekly_validation._evaluate_case`** still requires the target game to appear in the origin-loaded weekly schedule and the origin-resolved team to be a scheduled side (`GAME_NOT_IN_SCHEDULE`/`SCHEDULE_TEAM_MISMATCH` pregame exclusions); this is origin-loaded and outcome-identity independent, but final case-universe selection is A12b-owned.
- **Full-suite residuals** are the two baseline/environment items in §5.2 (missing predeclaration document and missing copied fitted head artifacts); they do not block A12a delivery.
- **Shared publication not written** (shared contract dir is read-only for this track); fixture/report/patch are in this track for coordinator publication or consumption.

### Handoff to A12b / coordinator

1. Use `replay_origin.resolve_origin_identity` and the shared `forecast_game_from_identity`/`forecast_player_from_identity` helpers for pregame forecast opportunity/identity; never read target outcome team/opponent/starter/minutes/status/box for pregame features, missingness, coverage or fallback disposition.
2. Keep `resolve_target_team`/`resolve_grading_target` strictly for later grading eligibility, actual team/opponent labels and mismatch reasons; retain ambiguous/unavailable/team-changed exclusions separately from pregame coverage.
3. Own the corrected feature-column contract: remove/rename `team_origin_confirmed` and `team_identity_outcome_fallback`, bump feature/dataset/manifest versions, reject stale models trained with leaked fields, and freeze the corrected real dataset/manifest at A01b checkpoint.
4. Rebuild the real origin feature matrix and report counts by `teamSource`/`opponentSource`, missing flags, trade/rookie/rest/lead strata and eligible coverage; compare against the baseline counts above. Treat schedule-after-origin, unknown membership and team-absent-schedule cases as provisional/unavailable/diagnostic cohorts, not authoritative team/matchup evidence.
5. Integrate the resolver against the A01a cutoff/origin primitives using the seam guidance in §5.4; preserve scoring defaults/constraints and never activate a model from fixtures.

---

## 7. Apply instructions

From a writable project root containing `fantasy_projections/` (never apply directly to the frozen baseline):

```bash
cd /path/to/writable/project-root
patch --dry-run -p1 < /home/aether/Documents/fantasy/fantasy-projections/fantasy_projections/subagent_work/fantasy-projections-track-goal-corrective-a12a-20261221-022627/implementation/goal-corrective-a12a-patch-20261221-144429.diff
patch -p1 < /home/aether/Documents/fantasy/fantasy-projections/fantasy_projections/subagent_work/fantasy-projections-track-goal-corrective-a12a-20261221-022627/implementation/goal-corrective-a12a-patch-20261221-144429.diff
```

The patch applies with `-p1` to `a/fantasy_projections/...` / `b/fantasy_projections/...` and contains only the 15 source/test/fixture files listed in §3.1. It does not touch `data/`, databases, production defaults, models, plan files, shared publication or implementation artifacts.

After applying, verify:

```bash
PY=/home/aether/Documents/fantasy/fantasy-projections/fantasy_projections/.venv/bin/python
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2 NUMEXPR_NUM_THREADS=2
"$PY" -m py_compile fantasy_projections/replay_origin.py fantasy_projections/ml_features.py
"$PY" -m unittest \
  fantasy_projections.test_origin_identity fantasy_projections.test_ml_features \
  fantasy_projections.test_replay_origin fantasy_projections.test_form \
  fantasy_projections.test_ml_replay
sha256sum fantasy_projections/fixtures/goal_corrective_a12a/origin_identity_fixture.json
# 96d3d2cc3b65ee4772bc97ab67ae28d751d0a3d30872ddedab28d722b20eb74b
```

When merging with A01a, apply A01a first, reconcile the top-of-file constants hunk context (`ORIGIN_IDENTITY_VERSION` + `pit-cutoff-1` constants before `NOON_UTC_RULE`), then run both A01a and A12a fixture tests plus the full suite command in §5.2.
