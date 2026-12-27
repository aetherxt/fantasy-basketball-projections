# Goal Corrective A19b — Exact independent weekly probability

- **Assignment:** A19b — Exact independent weekly probability (corrective audit A19).
- **Track:** `/home/aether/Documents/fantasy/fantasy-projections/fantasy_projections/subagent_work/fantasy-projections-track-goal-corrective-a19b-20261221-022627`
- **Report UTC:** `2026-12-22T03:05:08Z` (`20261222T030508Z`)
- **Status:** A19b scope implemented, tested and handed off. No production/main/shared/plan files were edited; no model or candidate was activated; no schema migration was added. A19a owns game-set coverage and is consumed read-only.

## 1. Scope and deliverables

Owned and implemented:

1. Exact independent weekly strict beat probability under the existing independent played-game assumption: for eligible games with empirical draws, `F_i(s)=count(draw <= s)/N` and `P(max draw > s)=1-product_i F_i(s)`, accumulated as a stable log product with explicit zero/one endpoint handling (`O(n log n)` sweep, no Monte Carlo sampling in the default independent path).
2. Exact weekly maximum distribution on the sorted union of available score support (`support`, product empirical `cdf`, `pmf`, log-product `logCdf`), maximum quantiles and exact CRPS.
3. Documented quantile conventions: single-game weeks inherit the marginal exact beat probability and historical linear type-7 (`np.quantile`) quantiles (`linear_type7_marginal`); multi-game weeks use the lower generalized inverse of the product empirical CDF on sorted union support (`max_empirical_cdf_left_inverse`, smallest support value with `F_max(x) >= p`, rounded to 2 decimals in `weeklyBestIfPlays`).
4. Path-version increment to `weekly-lockin-independent-2` with additive `probabilityMethod` (`exact_empirical_cdf`) and `weeklyBestQuantileConvention` fields on comparison/saved-odds responses; legacy `weekly-lockin-independent-1` saved decision odds/distributions remain immutable and are graded against their saved probability (new finalization evidence reports the saved path version/method/source separately from current comparisons).
5. Shared implementation applied to `weekly.simulate_weekly_paths`, `model.comparisons` (player/roster APIs), `lock_in._odds_for_games` (saved decision odds) and the weekly evaluators (`weekly_validation._evaluate_case` exact independent arm; `form_replay` weekly event arms exact multi-game distributions). Shared-role dependence challenger (`weekly-lockin-shared-role-1`) retains its seeded Gaussian-copula simulation and separate gate unchanged.
6. Strict `FPTS > scoreToBeat`, official Doubtful/Out status-zero exclusion, Sleeper bonuses, default forecasts, date/week eligibility, requested thresholds and A19a coverage/requested/usable/omitted/status-zero semantics are preserved. No activation, no default change, no DB/schema migration.
7. Regression tests (`fantasy_projections/test_exact_weekly_probability.py`, 14 tests including integrated A19a parity when `game_sets` is present), updated existing weekly tests, additive OpenAPI/docs, and a synthetic-only A19b fixture package under `fantasy_projections/fixtures/a19b/`.

### Baseline, changed files and patches

- Baseline source (read-only): `/home/aether/Documents/fantasy/fantasy-projections/fantasy_projections/subagent_work/fantasy-projections-baseline-goal-corrective-20261221-022627`
- Baseline DB SHA-256: `28b9d07a1a2c5fe6a1c858c5ba2374b116fd650cbea5a48286b108bc3926a1c7` (verified unchanged after all tests/probes).
- Main DB raw SHA-256: `9db32d971b175486f56f3b6ee711ff2df8b60e0a9b5e7d18ce0d271f95474a03` (verified unchanged).
- Baseline `MANIFEST.sha256` SHA-256: `05a1100e64d639bfb805c05d0f00ef6da3c65a05b1153af01002c823c3d9092f`; `BASELINE.json` SHA-256 `e07b5ce853b1218a3401e028777a3eeeb2229dedcb03ffd9f2ab563bef60ae1a`.
- Official handoff patch against frozen baseline (owned slice only; excludes `implementation/`, `data/`, `__pycache__/`, artifacts and baseline harness metadata):
  - `implementation/goal-corrective-a19b-patch-20261222T030508Z.diff` — 2,203 lines, 130,003 bytes, SHA-256 `df4f45a5db4f615cc73d83b0ce6a42317a1f2c2f82b0d70ed3a4021c73db7bc0`; `patch -p1 --dry-run` clean against baseline.
- Supplemental integration patch rebased onto baseline + A19a (for coordinator convenience; includes A19a test assertion reconciliation):
  - `implementation/goal-corrective-a19b-rebased-on-a19a-20261222T030508Z.diff` — 2,237 lines, 141,897 bytes, SHA-256 `67f116aab1d732609065629cce9e6eb4708dc423d7d73b54e32635e5061e6317`; applies cleanly with `patch -p1` after A19a.
- Changed/added files (14):
  - `fantasy_projections/weekly.py` — exact product empirical CDF, maximum distribution/support/CDF/pmf/logCdf, strict probability, quantiles, CRPS, validation, path version/constants; shared-role seeding retained.
  - `fantasy_projections/model.py` — comparison responses carry `pathModelVersion: "weekly-lockin-independent-2"`, `probabilityMethod`, `weeklyBestQuantileConvention`.
  - `fantasy_projections/lock_in.py` — saved odds carry the additive metadata; finalization/weekly provenance exposes saved path version/method/source (`savedProbabilitySource: "saved_decision_odds"`) without recomputing saved probability.
  - `fantasy_projections/weekly_validation.py` — independent arm uses exact distribution probability/quantiles/CRPS/coverage; shared-role arm unchanged; path-model metadata and decision summary expose path version/method/convention.
  - `fantasy_projections/form_replay.py` — weekly event replay arms use exact multi-game distributions (no weekly path Monte Carlo; `WEEKLY_PATH_DRAWS = 0`), metrics/paired comparisons support exact distributions and legacy arrays, single-game arms retain inherited marginal draws; provenance/config record version/method/conventions; finalization views report saved path version/method.
  - `fantasy_projections/openapi.json` — additive enum/properties/descriptions (`weekly-lockin-independent-2`, `probabilityMethod`, `weeklyBestQuantileConvention`, exact formula/quantile convention), existing required fields/paths unchanged.
  - `fantasy_projections/test_exact_weekly_probability.py` (new, 14 tests).
  - `fantasy_projections/test_form_replay.py`, `fantasy_projections/test_projections.py` — updated existing weekly tests for exact convention/path version.
  - `fantasy_projections/fixtures/a19b/exact_weekly_probability_fixture.json`, `README.md`, `SHA256SUMS` (new synthetic-only fixture package).
  - `README.md`, `usage.md` — exact probability formula, quantile conventions, path versions, legacy saved-decision distinction and OpenAPI reconciliation.

## 2. Algorithm, quantile convention and path version

### Exact independent probability

For `m` eligible played games with finite non-empty draws, each game's empirical CDF is `F_i(s)=count(draw_i <= s)/N_i` (duplicate draws counted in `N_i`, zero-valued draws valid). The strict weekly beat probability is

`P(max draw > s) = 1 - product_i F_i(s)`.

Implementation (`weekly._strict_beat_from_prepared` / `weekly.strict_beat_probability`):

- Each game's draws are validated (finite numeric, non-empty, no booleans, unique gameId) and sorted (`O(N log N)` total); counts `<= s` use `searchsorted(..., side="right")` so ties never beat.
- Terms `log(count/N)` are accumulated with `math.fsum`; `-expm1(sum)` gives stable accuracy when the probability is small. If any game has `count == 0`, the probability is exactly `1.0`; if every game has `count == N`, it is exactly `0.0`.
- Negative scores, fractional scores, duplicates and zero-valued draws use the same strict rule. No `numpy.random`/Monte Carlo call occurs on the independent path; the legacy `n_paths` parameter is still validated (> 0) for API compatibility but does not change exact multi-game outputs (`pathDraws: 0`, `samples` empty).
- `max_distribution(games)` returns the exact maximum distribution on the sorted union support by merging per-game sorted unique draw events in one sweep (each game's CDF fraction update adjusts the log-product sum and zero-count): `support`, right-continuous product `cdf`, `pmf`, `logCdf`, `drawCounts` and `singleGame`. `maximum_cdf_at(games, s)` and `strict_beat_probability_from_distribution` expose exact CDF/tail evaluations; `crps_max_distribution` computes exact discrete CRPS for the weekly evaluator.
- No eligible games return `None` probability/quantiles and an empty distribution; all-invalid/missing/empty direct draws raise `ValueError` explicitly. At the API/decision layer, A19a game-set semantics classify missing/unavailable/absent/invalid/status-zero/wrong-week/unknown IDs before the weekly calculation; status-zero is never passed as a played draw or eligible opportunity.

### Maximum distribution and quantile conventions

- Single-game week: inherits the marginal exact beat probability (`mean(draw > s)` / `1-F(s)`) and preserves the prior `weekly.quantiles(draws)` linear type-7 (`np.quantile`) quantiles, rounded to 2 decimals; `pathDraws = len(draws)`, `samples` contains the inherited marginal draws (not resampled).
- Multi-game week: `weeklyBestIfPlays` quantiles are `Q(p) = min { x in sorted union support : F_max(x) >= p }` (lower generalized inverse / `max_empirical_cdf_left_inverse`), rounded to 2 decimals; invariant to game input order, `n_paths` and seeds. Raw quantile values are kept internally as `weeklyBestQuantileValues` for exact evaluator coverage/width calculations.
- Documented in `weekly.py` docstrings/constants, `README.md`, `usage.md`, and OpenAPI `WeeklyPathComparison` descriptions/properties (`weeklyBestQuantileConvention`).
- Path version constants: `INDEPENDENT_PATH_VERSION = "weekly-lockin-independent-2"`, `SHARED_ROLE_PATH_VERSION = "weekly-lockin-shared-role-1"` (unchanged), `INDEPENDENT_PROBABILITY_METHOD = "exact_empirical_cdf"`, `INDEPENDENT_SINGLE_GAME_QUANTILE_CONVENTION = "linear_type7_marginal"`, `INDEPENDENT_MULTI_GAME_QUANTILE_CONVENTION = "max_empirical_cdf_left_inverse"`.
- Shared-role challenger: `simulate_weekly_paths(path_model="shared_role")` output (seeded Gaussian-copula marginal-preserving paths, pathDraws, weeklyBest, pBeats, roleCorrelation) was compared baseline-vs-A19b on a seeded probe and is byte-identical; the predeclared shared-role gate/criteria are unchanged.

### Saved decision immutability and grading distinction

- New decisions use the exact path (`weekly-lockin-independent-2`) and carry additive `probabilityMethod`/`weeklyBestQuantileConvention` on saved odds. Because path version and metadata are part of the canonical decision identity, new decisions have new IDs (for the A19a golden single-game snapshot/request the new ID is `li_7a303ff2cf866453622ee65f`; the untouched baseline Monte Carlo ID was `li_b45b69d79a1e9cea309688d5`).
- Existing saved decision rows are never rewritten. Finalization/replay grades the saved `pBeatsScoreIfPlaysSelectedGames` and saved distributions. Finalization evidence reports `weekly.pathModelVersion`, `weekly.probabilityMethod`, and provenance `savedProbabilitySource: "saved_decision_odds"`, `savedProbabilityPathVersion`, `savedProbabilityMethod` so a legacy `weekly-lockin-independent-1` Monte Carlo decision is visibly distinguished from a new exact comparison. Legacy rows without coverage reconstruct coverage via A19a; repeated finalize remains idempotent.

## 3. Reproduction before/after

Probe input: `games=[{gameId:"g1", draws:[10,20,20,30]}, {gameId:"g2", draws:[20,40]}]`, `score_to_beat=20`, `week=8`.

- **Before (baseline, Monte Carlo independent path):** default 5,000 paths returned `pBeats=0.6184` (`weeklyBestIfPlays {p10:20,p25:20,p50:30,p75:40,p90:40}`, `pathModelVersion="weekly-lockin-independent-1"`, `pathDraws=5000`); an alternate seed returned `pBeats=0.6304` and a different median quantile `p50=40` — sampling noise in both probability and quantiles.
- **After (A19b exact independent path):** `pBeats=0.625` exactly (`1-(.75*.5)`), `weeklyBestIfPlays {p10:20,p25:20,p50:30,p75:40,p90:40}`, support `[10,20,30,40]`, CDF `[0,.375,.5,1]`, PMF `[0,.375,.125,.5]`, `pathModelVersion="weekly-lockin-independent-2"`, `probabilityMethod="exact_empirical_cdf"`, `quantileConvention="max_empirical_cdf_left_inverse"`, `pathDraws=0`, empty samples.
- Single-game tie example `draws=[10,20,20,30]`, score `20`: exact `0.25`, inherited linear quantiles `{p10:13,p25:17.5,p50:20,p75:22.5,p90:27}`, `pathDraws=4`, version `weekly-lockin-independent-2`.
- Ties `[20,20,40]` + `[20,20,40]` at `20`: `1-(2/3)^2=5/9≈0.5555555556`; negative single-game `[-10,-5,0]` at `-5`: `1/3`; zero/duplicate single-game `[0,0,10]` at `0`: `1/3`; no games: `null`; 50 games each `[0]*999+[1]` at `0`: `-expm1(50*log(.999))=0.048794371802968695` via stable log product.
- Through public paths: `model.comparisons`, `service.player_view`, `service.roster_view`, `lock_in.record` saved odds, `weekly_validation._evaluate_case` independent arm and `form_replay._build_weekly_arm_paths` all report `0.625` / `weekly-lockin-independent-2` for the same game set; A19a coverage fields (`requestedGameIds`, `usableGameIds`, `omitted`, `coverageStatus`, `probabilityStatus`, status-zero separation) are preserved in integrated tests.

## 4. Exact commands and results

All commands used pinned venv `/home/aether/Documents/fantasy/fantasy-projections/fantasy_projections/.venv/bin/python` with `OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2 NUMEXPR_NUM_THREADS=2` and `PYTHONPATH=.` from the stated tree. Read-only main artifacts were temporarily symlinked into the isolated track/integrated test copy only for `test_ml_components_real` and removed immediately after each run.

- **New A19b module (isolated track):** `python -m unittest fantasy_projections.test_exact_weekly_probability -v` → `Ran 14 tests in 0.086s`, `OK (skipped=1)` (only `IntegratedA19aParityTest` skips until A19a `game_sets` is integrated).
- **Targeted regression suite (isolated track):** `python -m unittest fantasy_projections.test_exact_weekly_probability fantasy_projections.test_projections.WeeklyPlayerOutputsTest fantasy_projections.test_projections.LockInDecisionTest fantasy_projections.test_form_replay.WeeklyEventTest fantasy_projections.test_form_replay.DecisionAuditTest fantasy_projections.test_thresholds.ThresholdServiceApiCliTest fantasy_projections.test_thresholds.ThresholdOpenApiDocumentationTest` → `Ran 52 tests in 5.460s`, `OK (skipped=1)`.
- **Full suite (isolated track, 487 tests):** all baseline test modules plus `test_exact_weekly_probability` (18 modules) → `Ran 487 tests in 43.188s`, `FAILED (failures=1, skipped=1)`. Sole failure is the baseline-confirmed pre-existing `test_form_replay.ReplayRunnerTest.test_run_replay_short_circuits_unavailable_holdout_without_fitting` (`predeclaration.sha256Matches` false); skip is integrated-only A19a test.
- **Integrated A19a + A19b temp copy (504 tests):** baseline + A19a patch + A19b rebased changes, with A19a `test_game_set_coverage` path-version/golden-ID assertions reconciled → `Ran 504 tests in 43.549s`, `FAILED (failures=1)`; sole failure is the same pre-existing predeclaration-hash test. `test_game_set_coverage` 17/17 pass and `test_exact_weekly_probability` 14/14 pass in the integrated tree (`Ran 31 tests in 0.179s`, `OK`).
- **Syntax check:** `python -m py_compile fantasy_projections/weekly.py fantasy_projections/model.py fantasy_projections/lock_in.py fantasy_projections/weekly_validation.py fantasy_projections/form_replay.py fantasy_projections/test_exact_weekly_probability.py fantasy_projections/test_form_replay.py fantasy_projections/test_projections.py` → exit `0`.
- **OpenAPI validation:** JSON parses; isolated track `openapi 3.1.0`, `paths 11`, `schemas 27`, `localRefs 51`, all resolved; integrated A19a+A19b `paths 11`, `schemas 29`, `localRefs 54`, all resolved, `GameSetCoverage` 41 properties; `pathModelVersion` enum includes legacy `weekly-lockin-independent-1`, current `weekly-lockin-independent-2`, and `weekly-lockin-shared-role-1`; additive `probabilityMethod`/`weeklyBestQuantileConvention` properties documented.
- **Fixture integrity:** `cd fantasy_projections/fixtures/a19b && sha256sum -c SHA256SUMS` → `README.md: OK`, `exact_weekly_probability_fixture.json: OK`; A19a shared fixture `fixtures/a19a && sha256sum -c SHA256SUMS` → both `OK`; shared root manifest still verifies.
- **Patch dry-runs:** official baseline patch `patch -p1 --dry-run` clean on baseline copy; rebased patch `patch -p1 --dry-run` clean on baseline + A19a copy. Plain `patch -p1` of baseline patch onto A19a-only tree conflicts in shared files (`model.py` 2 hunks, `lock_in.py` 1, `weekly_validation.py` 1, `openapi.json` 3, `usage.md` 1); use the rebased patch or function-level coordinator merge.
- **Shared-role parity probe:** seeded `simulate_weekly_paths(path_model="shared_role", n_paths=8000)` multi/single/empty outputs baseline vs A19b JSON were identical (`SHARED-IDENTICAL`).
- **Real restored-DB probe (read-only temp copy `/tmp/opencode/a19b-real-db.sqlite3`, hash `28b9...`, verified unchanged after run):**
  - `cp baseline/data/player-projections.sqlite3 /tmp/opencode/a19b-real-db.sqlite3`
  - `python -m fantasy_projections.weekly_validation --db /tmp/opencode/a19b-real-db.sqlite3 --league 1411448359499075584 --checked-weeks 8` (integrated A19a+A19b tree, 20.5s, exit 0): week 8 selected 240 cases, 236 usable (usable fraction `0.98333`), 4 excluded `TEAM_CHANGED_OR_ROSTER_UNAVAILABLE`; usable coverage `complete: 236`, excluded `unavailable: 4`; requested/usable game counts 468/468, omitted 0; `pathModels.independentVersion=weekly-lockin-independent-2`, `sharedRoleVersion=weekly-lockin-shared-role-1`, `independentMethod=exact_empirical_cdf`; independent holdout (week 8 only) Brier `0.109959`, CRPS `5.232915`, coverage50 `0.40678`/width50 `9.716631`, coverage80 `0.669492`/width80 `18.502076`; shared-role Brier `0.107759`, CRPS `5.127288`; paired Brier gain independent-minus-shared `0.0022`, CRPS change `-0.105627`; gate failed only due to bounded single-week coverage, decision `KEEP_INDEPENDENT_DEFAULT_SHARED_ROLE_EXPERIMENTAL_GATE_NOT_PASSED`; decision log available with 0 decisions. This is a bounded engineering coverage probe, not a full predeclared gate rerun.
  - Latest saved snapshot player probe (`service.player_view` read-only on the same temp DB, latest snapshot issued `2026-12-17T10:27:02+00:00`, player `2544`, week `10`, 4 requested/usable games `0022600410,0022600430,0022600012,0022600456`, threshold `22`): saved draws F_i(22) `0.66875, 0.659375, 0.675, 0.684375`; exact expected `0.7963` = service result `pBeatsScoreIfPlaysSelectedGames=0.7963`, `weeklyBestIfPlays {p10:19.65,p25:22.9,p50:26.9,p75:30.0,p90:33.65}`, `pathModelVersion=weekly-lockin-independent-2`, `probabilityMethod=exact_empirical_cdf`, `weeklyBestQuantileConvention=max_empirical_cdf_left_inverse`, coverage `complete`, probability `available`.
- **Database integrity:** baseline DB and main DB SHA-256 values recorded above match after all tests/probes; no writes to baseline/main/shared/plan.
- **Temp cleanup:** all `/tmp/opencode/a19b*` scratch copies, logs, probe outputs and symlinks were removed before handoff. Track `implementation/artifacts` temporary symlink was removed.

## 5. Fixtures and hashes

Published under this track (shared root is read-only for A19b; not copied there):

- `fantasy_projections/fixtures/a19b/exact_weekly_probability_fixture.json` — `a19b-exact-weekly-probability-fixture-1`; synthetic markers `syntheticOnly: true`, `notRealEvidence: true`, `syntheticRecordsOnly: true`; contract versions/formula/conventions, 7 synthetic probability/CDF/quantile cases (audit .625, ties, negative, zero/duplicates, single-game marginal/quantiles, no games, many-game log stability), legacy saved-decision distinction. SHA-256 `74007d236a0d5d135b8df06f567611dead50ccde7e9f70f36b0eef2edad6e21c`.
- `fantasy_projections/fixtures/a19b/README.md` — synthetic-only notice and contract summary. SHA-256 `e98821d4db6f685f91ec0f908dde5e70c1f37687cfb7460d50dacc37d7c8bf63`.
- `fantasy_projections/fixtures/a19b/SHA256SUMS` — hashes of the two files above; SHA-256 `2eb56be04e725edbe9b9789e4f2bfb35a28e7f0e56b2c10422b748c2b3d19c34`.
- A19a shared fixture (`.../fixtures/a19a/`) remains untouched; its probability values are A19a baseline coverage-compatibility outputs per its README, not A19b exact final values.

## 6. Limitations and blockers

- The A19a test module hardcodes pre-A19b path version and baseline decision ID in two assertions because it was authored before the path-version increment. In the integrated tree these require reconciliation (supplied in the supplemental rebased patch): `test_game_set_coverage.py` `GameSetComparisonCoverageTest.test_audit_mixed_known_and_unknown_request_is_explicit_partial` expects `weekly-lockin-independent-2`; `LockInDecisionCoverageTest.test_baseline_decision_id_odds_and_distributions_remain_identical` expects new ID `li_7a303ff2cf866453622ee65f` and `weekly-lockin-independent-2` (saved legacy distributions/quantiles remain identical: `pBeats=0.5`, `weeklyBestIfPlays {p10:12,p25:15,p50:20,p75:25,p90:28}`). A19a's shared fixture/manifest was not edited per A19b read-only constraints; A10 should consume A19b fixture/current exact values for probabilities.
- A19a-added README/usage sentences stating the path version remained `weekly-lockin-independent-1` were reconciled in the rebased patch; applying only the baseline patch without coordinator merge requires updating those sentences and the A19a test assertions.
- Full predeclared 1–9 week shared-role gate was not rerun; only the bounded week-8 restored-DB replay (236 usable real cases) and latest-snapshot player probe were run. Historical gate metrics quoted in README/usage remain historical baseline outputs and become stale for fresh exact independent comparisons (shared-role arm is unchanged); reviewer/A10 should rerun the full predeclared gate on the integrated tree.
- The sole full-suite failure (`test_form_replay.ReplayRunnerTest.test_run_replay_short_circuits_unavailable_holdout_without_fitting`, `predeclaration.sha256Matches=false`) is pre-existing and reproduced on untouched baseline; `test_ml_components_real` requires read-only main artifacts available only via temporary symlink in isolated trees.
- No blockers for A19b scope. No experimental candidate activated, no default odds other than the requested exact independent fix changed, no saved decision evidence mutated.

## 7. Apply/integration instructions

1. Integrate dependencies first: A19a (`lockin-game-set-coverage-1`, `lockin-game-set-semantics-1`, `game_sets.py`) and A01a (if not already present); A19b does not modify `game_sets.py` or A19a fixture contracts.
2. Preferred integration path: apply the supplemental `goal-corrective-a19b-rebased-on-a19a-20261222T030508Z.diff` onto the tree that has A19a applied (`patch -p1` clean dry-run verified). If using the official baseline patch `goal-corrective-a19b-patch-20261222T030508Z.diff`, merge function/schema-level conflicts in `model.py`, `lock_in.py`, `weekly_validation.py`, `openapi.json` and `usage.md` and update the A19a test assertions above; the rebased patch shows the exact resolved text.
3. **A10 / weekly checks:** consume `weekly.py` constants/helpers and the A19b fixture; compare player/roster/record/replay on the same A19a requested/usable/omitted sets and reasons, asserting `pathModelVersion`, `probabilityMethod`, `weeklyBestQuantileConvention`, exact probability/quantiles, status-zero exclusion and unchanged forecast ranges/week counts. Treat fixtures as synthetic-only; never count them in real evidence/gates. For grading saved decisions, preserve the saved path version/probability distinction (legacy `weekly-lockin-independent-1` saved odds graded as issued; new `weekly-lockin-independent-2` exact comparisons/decisions).
4. **A18 (as-of finalization/replay):** keep decision odds/result payloads append-only and immutable; legacy rows remain readable and gradeable without rewriting odds or distributions. New finalization payloads expose additive `weekly.pathModelVersion`/`probabilityMethod` and provenance `savedProbabilitySource`/`savedProbabilityPathVersion`/`savedProbabilityMethod`; preserve A19a `gameSetCoverage`/grading overlay and A17/A18 DNP/missing/unknown semantics. No schema migration or backfill is needed.
