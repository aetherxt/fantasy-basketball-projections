# A04a — Prediction fallback contract — implementation report

- **Assignment:** A04a — Prediction fallback contract (`plan/corrective-audit/candidate-fallbacks.md`).
- **Track:** `fantasy_projections/subagent_work/fantasy-projections-track-goal-corrective-a04a-20261221-022627`.
- **Frozen baseline:** `fantasy_projections/subagent_work/fantasy-projections-baseline-goal-corrective-20261221-022627` (`BASELINE.json`: frozen `2026-12-21T02:26:27Z`; 124 manifest files; `baselineDbSha256=28b9d07a1a2c5fe6a1c858c5ba2374b116fd650cbea5a48286b108bc3926a1c7`; main DB raw SHA-256 `9db32d971b175486f56f3b6ee711ff2df8b60e0a9b5e7d18ce0d271f95474a03`; plan SHA-256 `86fe91861cd497ee8506f9a6596d7b1ae4d01ccf3920c11ff7f44eab3f678688`).
- **Status:** Complete for the A04a slice. Shared contract, direct model, shared replay and ensemble validation/accounting are implemented and tested, including the published A03b `released-comparator-provider-1` interface/fixture and A17a scoring/result-state alignment. Track changes are uncommitted (isolated copy; no git repository). No model was activated or selected; normal forecast defaults were not changed.
- **Patch:** `implementation/goal-corrective-a04a-patch-20261222-022645.diff` (unified diff against the frozen baseline; 14 files; excludes `implementation/`, `data/`, `__pycache__`, `BASELINE_PATH.txt`, baseline metadata).
- **Patch SHA-256:** `0f1b67a4ddf5c0f4c6aaba804d846a93c8867dda0db3f25efec8c75070ae4fe7` (`15,807` lines, `687,572` bytes; dry-run apply check passed with `patch -p1`).
- **Shared fixtures copied into the track (by hash):** `fantasy_projections/fixtures/a03b/` and `fantasy_projections/fixtures/a17a/`, exactly matching the shared publication and `SHA256SUMS`.

## 1. Scope and changed files

A04a owns the shared prediction outcome contract and shared replay baseline fallback/coverage policy, direct-model fallback paths, replay/ensemble contract integration and acceptance fixtures. A03b owns the released comparator provider implementation and production export/gate. A04b owns remaining forest/composer/raw-box adapter seams; A04a did not edit `ml_forest.py`, `ml_components.py`, `model.py` or `replay_origin.py`.

| File (track-relative) | Lines | Change vs baseline | SHA-256 |
| --- | ---: | --- | --- |
| `fantasy_projections/ml_prediction_contract.py` (new) | 2031 | new shared contract/policy/provider/coverage module (standard library only) | `4cc62aa601a11ff935bfaf4cbac23d163380f45ddc4f374da61bc4b276d7edad` |
| `fantasy_projections/ml_direct.py` | 2948 | +204/−48 | `61ab98eb5188025310e86df3f0f75f0ca2bd8ffa19e42a61289331081a797b92` |
| `fantasy_projections/ml_replay.py` | 3018 | +1046/−84 | `5a56c34f8579cc3892464ae1253f7ae6fdb4386d573c19e2bb8652e37622419b` |
| `fantasy_projections/ml_ensemble.py` | 5488 | +641/−72 | `5528cfadfc53149fa3177153a635c7d4f2a6669ce0978a039792b71995f2ffcc` |
| `fantasy_projections/test_ml_prediction_contract.py` (new) | 3885 | 21 acceptance tests | `bbe7ad22efc9f5d4d5dc547059ff65963fd319a926e64d6a8f60647af7eb929d` |
| `fantasy_projections/test_ml_direct.py` | 1199 | +109/−34 | `d91ee60be8f76c19461d4ef047b965324cf75d0f3c823ced4a8a7dd76eb288ff` |
| `fantasy_projections/test_ml_replay.py` | 1144 | +10/−2 | `327abecb7792861d03a4d13fa730cb41f25bb31a0b878f923986c14e972abfed` |
| `fantasy_projections/test_ml_forest.py` | 863 | +9/−4 (structured excluded/unavailable accepted with zero draws) | `964631b3d4bcf9d03961df9619db520182579d175dc7cfbdc0ac8c983d250e53` |
| `fantasy_projections/fixtures/a03b/provider_signature.json` (new) | 245 | shared A03b fixture | `2cdc37a0101098cd9542fb04204aded3b37d24e8271a3214a622a1de15227a66` |
| `fantasy_projections/fixtures/a03b/provider_fixture.json` (new) | 2477 | shared A03b fixture | `ada4f0aa7be521baaaa257d47ca963e3c24f6b1e21accb808015b76a32c56b80` |
| `fantasy_projections/fixtures/a03b/SHA256SUMS` (new) | 2 | shared A03b checksums | `c51b0272c6dc57b5ee82e504b7d7ee6f8fde37768394da87f76d3dc10a34dbd2` |
| `fantasy_projections/fixtures/a17a/result_evidence_fixture.json` (new) | 3650 | shared A17a fixture | `801bbc3a436fbf4cf5cc6e98925dd401c305d6ac1a5125261d4ba9d0d710ae03` |
| `fantasy_projections/fixtures/a17a/README.md` (new) | 201 | shared A17a fixture README | `d7af82c78492f4cda12d4273db8d8239faa7a695630997206feb99cdd520a7ce` |
| `fantasy_projections/fixtures/a17a/SHA256SUMS` (new) | 2 | shared A17a checksums | `d4403283f9880fd19749d27f38ea070827ed42078d450fd405139a8758888dff` |

No DB migration/schema change. No production JSON/API/storage behavior change. `data` remains the read-only baseline symlink.

## 2. Published contract, fields, reasons and policy

### 2.1 Canonical statuses and outcome fields

Module `fantasy_projections/ml_prediction_contract.py` (`CONTRACT_VERSION="shared-prediction-outcome-1"`) defines the canonical statuses:

- `usable` — native valid distribution.
- `fallback` — genuine distribution from an explicitly declared fallback source; never a fabricated zero.
- `excluded` — no distribution exists. Raw input status `unavailable` (and `not_available`) is accepted and normalized to `excluded` for accounting, while original raw outputs preserve `rawStatus="unavailable"` where they explicitly construct it.
- `official_status_zero` — pre-existing official Doubtful/Out zero override, distinct from failures and valid when explicit zero draws are emitted.

Every structured `predictionOutcome` records: `contractVersion`, `status`, `rawStatus`, `reason`, `reasons`, `forecastBasis`, `usableDrawCount`, `scoringIdentity` (`scoringVersion`, `scoringWeightsSha256`, `scoringIdentitySha256`), `scoringVersion`, `source` (source/version/candidate identity), `provenance`, `fallbackMetadata` (null for non-fallback), `officialStatusZero`, `delegatedToReleased`.

Mandatory fallback metadata records: `source`, `version`, `reason`, `usableDrawCount` (>0), `scoringVersion`, `scoringWeightsSha256`, `scoringIdentity`, `delegatedToReleased`, `independentEvidence`, optional `provenance`. Validation enforces: excluded outcomes have zero usable draws, no draws/boxes/minutes and a structured reason; fallback has positive draws, valid metadata and no all-zero fabricated distribution; usable has positive draws and no fallback metadata; official zero has explicit all-zero draws and coherent provenance (legacy box workflows may carry complete all-zero box lines/all-zero minutes for the official override, never non-zero/partial lines).

### 2.2 Direct model policy

`ml_direct.py` uses the shared policy (`PREDICTION_FALLBACK_POLICIES["direct"]`). Missing fit/feature/identity/cutoff failures return `forecastBasis="direct_gbdt_quantile_unavailable"`, coverage status `unavailable`, no `scoreDraws`/`boxScoreDraws`/`minutesDraws`, and a structured outcome (`status=excluded`, `rawStatus=unavailable`, `usableDrawCount=0`, reason preserved). Reasons include `not_fitted`, `no_eligible_training_rows`, `coverage_unusable_for_played_modeling`, `missing_feature_columns`, `feature_vector_length_mismatch`, `feature_version_mismatch`, `feature_schema_mismatch`, `no_valid_features`, `target_date_not_after_training_cutoff`, `missing_features`/`invalid_features`.

Official override is checked before fit/feature scoring and returns explicit zero `scoreDraws` with contract status `official_status_zero` (no box/minutes invented), even for an unfitted candidate. Wrong scoring artifacts are rejected with `ValueError` (`direct score-only candidate cannot be rescored under different weights`) even on the override path; incompatible scoring/fit versions are never silently rescored. Finite all-zero feature rows and zero outcomes remain valid `usable` evidence (`direct_gbdt_quantile_inverse_cdf`). The development-score export uses int32 sentinel `-2147483648`, NaN quantiles, status code `3` and 1-based reason labels for unavailable rows; valid official zero rows use real zero draws, zero quantiles, status code `4` and reason code `0` (`PREDICTION_STATUS_CODES = usable:1, fallback:2, excluded:3, unavailable:3, official_status_zero:4`).

### 2.3 Released comparator provider contract (A03b integration)

`ml_prediction_contract.py` now implements the published A03b provider contract `released-comparator-provider-1` (with backwards compatibility for the earlier `released-provider-1` stub shape):

- Recognizes providers exposing `providerId`, `providerVersion`, `providerKind` (`production`/`fixture_stub`), `authoritative`, `productionEquivalent`, `capabilities`, and methods `describe()`, `source_fit_manifest()`, `predict(case, draw_count=320, seed=None, scoring_weights=None, metadata=None)`; legacy `predict_case`/provider-attested `originValid` providers remain accepted.
- Validates response `contractVersion=released-comparator-provider-1`, required identity (`caseId`, `playerId`, `gameId`, `origin`, optional `outcomeId`), integer `seed` and `drawCount`, provider identity agreement, origin attestation/identity validity, score-only vs coherent-box scoring compatibility, aligned minutes, and explicit official-zero shape. Available/fallback results return normalized draws/boxes/minutes, source/version, provider descriptor and authority flags; fixture stubs are always downgraded to `authoritative=False`, `productionEquivalent=False`, `isFixtureStub=True`.
- Replay reports honest provider labels: `baselineReference.role="released_comparator_provider"`, `providerKind`, `authoritative`, `productionEquivalent`, `isFixtureStub`, `isProductionEquivalentComparator`, and `releasedFallback.isProductionComparator`; fixture stubs and the diagnostic empirical baseline can never be presented as production-equivalent comparators. `RecentEmpiricalBaseline` is explicitly labelled `recent_empirical_baseline_diagnostic` (`isReleasedComparator=False`), and `EmpiricalBaselineCandidate` returns structured unavailable/no draws (`not_fitted` or `no_strictly_earlier_scores`) rather than zeros.

`StubReleasedProvider` in `ml_prediction_contract.py` was updated to implement the published interface for generic tests (`describe`, `source_fit_manifest`, `predict`, published response fields, configuration classification, fixture-stub authority labels) while keeping `predict_case` compatibility. The A03b fixture-backed provider behavior is exercised in tests through `_A03bFixtureProvider` reading the copied `fixtures/a03b/` files (including complete lines, partial-discipline fallback coverage, official zero, unavailable `NO_PLAYED_HISTORY`, and alternate-weight rescore of the same complete lines). Actual production provider classes remain owned by A03b.

### 2.4 Shared replay fallback, validation and coverage policy

`ml_replay.py`:

- `validate_candidate_output` is contract-aware: accepts structured excluded/unavailable with no draws and reason; rejects draws on excluded, score-only box/minute invention, mismatched scoring for score-only outputs, fallback all-zero draws, malformed official zero; allows coherent whole box lines to be rescored only when `allow_rescore=True` (default `False`, fallback boxes must already match active scoring); rescoring includes `min` when the active weights are minutes-dependent and requires aligned minutes; authoritative played-zero outcomes remain usable.
- Candidate unavailable/excluded outputs and `ComponentUnavailableError` go through central fallback: invoke configured origin-valid released provider (`released_provider`/`released_comparator` alias); on success emit exact reference distribution as `status=fallback` with metadata (`boxLinePolicy="coherent_whole_released_box_lines"` for `outputKind=="rescoreable_box"` and coherent provider boxes, otherwise `boxLinePolicy="score_only_no_boxes_or_minutes_invented"` with no boxes/minutes), exact-match tracking, source/version/provider authority metadata; on provider absence/failure explicitly exclude with combined reason `candidate_reason|no_origin_valid_released_comparator:<code>`; malformed candidate outputs remain `invalid_output` exclusions (never silently replaced). Provider official-zero references are not accepted as zero fallback distributions (fail closed with `released_provider_official_zero_not_fallback`); official override flows through the replay override path.
- Failure codes observed in reports: `not_configured`, `released_provider_missing`, `released_provider_case_unavailable`, `released_provider_origin_invalid`, `released_provider_scoring_version_mismatch`, `released_provider_invalid_box_lines`, `released_provider_draw_count_mismatch`, `released_provider_seed_mismatch`, provider fixture reason `NO_PLAYED_HISTORY` (propagated as code).
- Coverage accounting (`COVERAGE_DENOMINATORS`, `summarize_coverage_records`): explicit `evaluationCases`, `eligiblePlayedCases`, `allEligible` (scored usable/fallback/official eligible played), `commonUsable` (native usable with available paired reference), `usableStrict` (native usable regardless of reference), `fallback`, `excluded`, `officialStatusZero`, with `statusCounts`/`eligibleStatusCounts` and strata by `roleBucket`/`historyBucket`/`leadBucket`. Each stratum reports evaluation/eligible/all-eligible-common counts, status counts and `ensembleAccounting`. Missing outcomes and DNP/non-played outcomes are reported separately and never scored as zero; legacy `usablePredictionCases` lists official override/DNP while canonical `caseIdsByContractStatus` uses `official_status_zero`/excluded. `baselineComparison` reports its paired `commonScoredCases` denominator, `baselineUnavailableScoredCases`, reference role/authority flags and `pairedBootstrap`.
- `run_replay` now accepts metadata passthrough to providers, reports `releasedFallback` counts/source-version counts/reason/failure counts/provider authority flags and `baselineReference` descriptor; `casePredictionStatuses` records per-case contract status, rawStatus, usableDrawCount, forecastBasis, overrideApplied, reasons, fallbackMetadata, releasedFallback, scoringExcludedReason.

### 2.5 Ensemble component and frozen-weight policy

`ml_ensemble.py`:

- `validate_component_prediction` enforces component contract: score-only components cannot carry `boxScoreDraws`/`minutesDraws`, cannot be rescored from mismatched scoring versions; rescoreable-box components require complete 16-field coherent lines (optional aligned minutes) and rescore only with explicit target scoring; fallback must be non-zero with valid metadata; excluded/unavailable must have no draws and a reason; official zero is accepted as explicit zero score-only or coherent all-zero override; component independence metadata marks delegated released fallbacks as non-independent.
- `sample_ensemble_case` applies official override before component validation/sampling; rejects score-only components in rescoreable-box ensembles; supports component rescoring in score-only ensembles without exposing boxes/minutes (`componentRescoring`); reports configured/effective weights, `frozen=True`, `frozenRenormalization`, renormalization/baseline-fallback policy, missing/fallback components, component draw counts/sampled counts/choice method, independent vs delegated effective weights, component independence/fallback metadata, fallback metadata on fallback outputs, and score-only/box line policies. Delegated released fallback components are never counted as independent evidence.
- `case_decision`/`evaluate_block` report `fallbackAccounting` with policy, frozen weights, configured/effective weight cases, fallback/excluded counts, reasons, component contract status counts, independence and delegation counts, and per-stratum `byStrata` accounting (`roleBucket`/`historyBucket`/`leadBucket`) including candidate/fallback/excluded counts, missing components, effective-weight cases, contract status and delegation counts. `fallbackCases` counts cases with an actual fallback distribution; excluded/unavailable policy reasons are reported separately in `excludedCases` and `excludedFallbackReasons` (no double-counting as fallback). Existing `cohort`, `ensemble`, `baseline`, `equalWeights`, comparisons and gate structures are preserved.

### 2.6 A17a fixture alignment

The A17a shared fixture was copied by hash and checked in tests: `selected_real_sleeper` weights equal `ml_replay.PRIMARY_WEIGHTS` and score `scoringVersion=37f110a6426b573b`; `selected_zero_discipline` and `alternate_minute_weighted` compute distinct scoring versions (the latter includes `min`); the fixture's verified-played sample score matches `model.score`; documented DNP (`excluded_verified_nonappearance`, `authoritativeEligible=false`) is non-played and never scored as zero under `score_outcome`. No dependency on the A17a track's result-evidence module was added; A04a's official-zero vs played-zero distinction is consistent with the fixture.

## 3. Before/after reproduction

Probe script `/tmp/opencode/a04a-probe.py` (read-only fixture dataset; cleaned after handoff) was run with `PYTHONDONTWRITEBYTECODE=1`, `PYTHONPATH` pointing at baseline vs track, pinned `.venv`, thread caps at 2. It tests the direct candidate on the Part II fixture dataset (`cutoff=2027-01-15`, `draw_count=4`).

| Probe scenario | Baseline (frozen) | Track (A04a) |
| --- | --- | --- |
| `unfitted` | `forecastBasis=direct_gbdt_quantile_fallback`, coverage `fallback`, `fallback=true`, `scoreDraws` length 4 all `0.0` | `forecastBasis=direct_gbdt_quantile_unavailable`, coverage `unavailable`, `fallback=false`, no `scoreDraws`/boxes/minutes; outcome `excluded`, `rawStatus=unavailable`, `reason=not_fitted`, `usableDrawCount=0` |
| `missing_feature_columns` | fallback zeros length 4 | unavailable/no draws, outcome `excluded`, reason `missing_feature_columns`, `usableDrawCount=0` |
| `all_missing_features` | fallback zeros length 4, reason `no_valid_features` | unavailable/no draws, outcome `excluded`, reason `no_valid_features`, `usableDrawCount=0` |
| `at_fit_cutoff` | fallback zeros length 4, reason `target_date_not_after_training_cutoff` | unavailable/no draws, outcome `excluded`, reason `target_date_not_after_training_cutoff`, `usableDrawCount=0` |
| `empty_fit` | fallback zeros length 4, reason `no_eligible_training_rows` | unavailable/no draws, outcome `excluded`, reason `no_eligible_training_rows`, `usableDrawCount=0` |
| `wrong_scoring_weights` | `ValueError: direct score-only candidate cannot be rescored under different weights` | same rejection; no silent rescore |
| `official_status_override_unfitted` | `forecastBasis=official_status_zero`, coverage `fallback`, `fallback=true`, zeros length 4, reason `not_fitted` | `forecastBasis=official_status_zero`, coverage `usable`, `fallback=false`, zeros length 4, outcome `official_status_zero`, `rawStatus=official_status_zero`, `usableDrawCount=4`, reason `official_status_override_outside_candidate` |
| `real_played_zero_finite_features` | coverage `usable`, `forecastBasis=direct_gbdt_quantile_inverse_cdf`, zeros length 4 | unchanged valid `usable` zeros length 4, outcome `usable`, `usableDrawCount=4` |

## 4. Acceptance tests and verification commands

New acceptance module `fantasy_projections/test_ml_prediction_contract.py` has 21 tests:

- `SharedPredictionContractTest` (5): declared policies/status aliases; scoring identity/classification; fallback metadata/outcome validation (excluded, fallback all-zero rejection, official zero, usable); component independence/effective weights/coverage summaries; published/legacy provider stub interface validation.
- `DirectFallbackContractTest` (3): unfitted/missing/invalid features, wrong scoring, stale cutoff, empty fit, official override before fit; real played-zero finite features/zero outcomes; dev export unavailable sentinel/status 3/NaN + official zero status 4.
- `ReplayFallbackContractTest` (7): released fallback exact distribution + provider unavailable/origin-invalid/scoring-mismatch/no-provider failure paths and baseline labels; all-eligible vs common-usable denominators, baseline paired denominator, DNP/missing/override handling and role/history/lead strata; raw-box coherent lines/minutes vs score-only no-box/minutes + incomplete box line rejection; components fixture missing-head excluded vs provider fallback vs empirical-donor fallback; forest thin-support fallback/unavailable replay; empirical baseline role/candidate unavailable/no earlier scores + A17a alignment; published A03b fixture provider contract/checksum/replay/exact draws/partial-discipline fallback/official zero/unavailable/alternate rescore.
- `EnsembleFallbackContractTest` (6): component validation cases; score-only box mixture rejection + delegated fallback independence + frozen renormalization + pure missing renormalization; baseline-fallback policy/missing baseline unavailable/official override before validation; rescoreable-box coherent draws/minutes and score-only rescore view; case decision/evaluate block fallback accounting including per-stratum counts and baseline-fallback policy; replay ensemble candidate strata ensemble accounting.

Commands and results (run from the track root with the pinned `.venv` and `OMP_NUM_THREADS=OPENBLAS_NUM_THREADS=MKL_NUM_THREADS=NUMEXPR_NUM_THREADS=2`, `PYTHONPATH="$PWD"`):

| Command | Result |
| --- | --- |
| `python -m unittest fantasy_projections.test_ml_prediction_contract fantasy_projections.test_ml_direct fantasy_projections.test_ml_replay fantasy_projections.test_ml_forest fantasy_projections.test_ml_components fantasy_projections.test_ml_ensemble` | **Ran 121 tests in 12.718s — OK** |
| `python -m unittest fantasy_projections.test_ml_prediction_contract` | **Ran 21 tests — OK** |
| Full explicit suite: `python -m unittest $(ls fantasy_projections/test_*.py \| sed 's#/#.#g; s#\.py$##')` (18 test modules; discovery requires explicit modules because baseline has no `__init__.py`) | **Ran 488 tests in 44.119s — 1 failure + 1 error**, both pre-existing baseline issues documented by A03b: `test_ml_components_real.RealComponentsIntegrationTests` missing copied `implementation/artifacts/part2/...`; `test_form_replay.ReplayRunnerTest.test_run_replay_short_circuits_unavailable_holdout_without_fitting` `predeclaration.sha256Matches=false`. Baseline suite count was 467 tests with the same 1 failure + 1 error; this track adds 21 tests. |
| `python -m py_compile fantasy_projections/ml_prediction_contract.py fantasy_projections/ml_replay.py fantasy_projections/ml_direct.py fantasy_projections/ml_ensemble.py fantasy_projections/test_ml_prediction_contract.py fantasy_projections/test_ml_direct.py fantasy_projections/test_ml_replay.py fantasy_projections/test_ml_forest.py` | OK |
| `(cd fantasy_projections/fixtures/a03b && sha256sum -c SHA256SUMS)` and `(cd fantasy_projections/fixtures/a17a && sha256sum -c SHA256SUMS)` | all OK |
| `patch -p1 --dry-run` against baseline copies of changed existing files | all checks passed |
| `sha256sum data/player-projections.sqlite3` (track symlink → baseline) | `28b9d07a1a2c5fe6a1c858c5ba2374b116fd650cbea5a48286b108bc3926a1c7` (matches `BASELINE.json` `baselineDbSha256`, unchanged; baseline DB mode `-r--r--r--`) |
| `sha256sum /home/aether/Documents/fantasy/fantasy-projections/data/player-projections.sqlite3` | `9db32d971b175486f56f3b6ee711ff2df8b60e0a9b5e7d18ce0d271f95474a03` (matches `BASELINE.json` `mainDbRawSha256`, unchanged) |
| Probe before/after (baseline vs track) | reproduced table in §3; baseline fallback zero draws replaced by structured unavailable/no draws while official override and real played zero remain valid |

## 5. Blockers and limitations

- **A03b production provider classes are not in the frozen baseline/track.** The published `fixtures/a03b/` signature/fixture and the A03b track's `replay_origin` provider classes are the integration target. A04a implements duck-typed consumption of `released-comparator-provider-1` and validates it against a fixture-backed provider shim and the generic published-interface stub; it does not copy or modify A03b's `replay_origin.py`. Merge A03b's patch to expose `FixtureReleasedComparatorProvider`/`ReleasedProductionComparatorProvider`; no A04a adapter change should be needed, but run the A04a + A03b integration test (replay with `released_provider=provider` from `replay_origin`) after merge.
- **A04b remaining seams:** `ml_forest.py` and `ml_components.py` were intentionally left unchanged by A04a (their structured excluded/unavailable outputs are already accepted by the shared replay contract; existing tests in `test_ml_forest.py` were updated for the new contract). A04b owns patching remaining forest/composer/ensemble raw-box fallback seams and should consume the shared module. Ensemble fallback scoring/renormalization contract is implemented here.
- **Real comparator package / full dataset evaluation:** as specified for A04a, no real-data model comparison or activation was run. The full suite's two failures are pre-existing baseline environment/fixture issues (missing copied Part II head artifacts and stale form-replay predeclaration hash), not regressions from this track.
- **A03b fixture is explicitly non-production:** every replay reference/fallback record includes `providerKind="fixture_stub"`, `productionEquivalent=false`, `authoritative=false`, `isProductionEquivalentComparator=false`/`isProductionComparator=false`; downstream release gates must fail closed until a production provider with `providerKind="production"` and eligible configuration class is supplied.

## 6. Integration instructions

### A04b — Candidate fallback adapters

- Import `ml_prediction_contract` (stdlib-only) and emit its structures for every unavailable/official/failure branch: `unavailable_output_fields(reason, ...)` (no draws, explicit outcome) or `official_zero_outcome_fields(...)` plus explicit zero `scoreDraws` (and no invented boxes/minutes for score-only; legacy box workflows may only emit complete all-zero lines). Never emit deterministic zero fallback draws.
- For genuine fallbacks, build `build_fallback_metadata(source, version, reason, usable_draw_count, scoring_version, scoring_weights, delegated_to_released=...)`; raw-box fallbacks must carry complete coherent 16-count whole lines (aligned minutes optional/whole) and never partial stats; score-only fallbacks must omit boxes/minutes. Delegating to the released model requires `delegatedToReleased=True` and `independentEvidence=False`.
- Reuse shared validators (`validate_candidate_output`, `classify_output`) and `expected_effective_weights`; keep tests from `test_ml_prediction_contract.py` (`_BoxReleasedProvider`, `_SegmentedCandidate`, `_ScoreComponentCandidate`, `_EnsembleCandidate`, `_A03bFixtureProvider`) as acceptance fixtures. Coordinate shared-file changes (`ml_replay.py`, `ml_ensemble.py`) before merging OOF fitting changes.

### A03b — Released comparator provider

- Merge `replay_origin` provider classes (`ReleasedProductionComparatorProvider`, `FixtureReleasedComparatorProvider`) with the published `released-comparator-provider-1` methods/attributes. `ml_replay.run_replay` accepts them via `released_provider=` or `released_comparator=`; `ml_prediction_contract.invoke_released_provider` validates published identity, seed/drawCount, scoring/box coherence, minutes, unavailable reasons and official zero.
- Continue to key exports by canonical case ID, scoring version, source-fit manifest hash, seed manifest and draw count; emit view-consistent complete lines/score-only data. Keep fixture stub authority labels non-production; downstream gates should use `releasedFallback.isProductionComparator` / `baselineReference.isProductionEquivalentComparator` (false for stub and empirical diagnostic).
- Preserve provider output `coverage.reason` (e.g. `NO_PLAYED_HISTORY`, `DISCIPLINE_PARTIALLY_VERIFIED`) and configuration classification; A04a propagates them into fallback metadata/provenance (`referenceCoverage`, `configurationClassification`, provider descriptor/authority flags).

### A07–A10 — Comparison/export/release consumers

- Use `coverageContract` declared denominators (`allEligible`, `commonUsable`, `usableStrict`, `fallback`, `excluded`, `officialStatusZero`) and its per-role/history/lead `strata` (including `ensembleAccounting` for ensemble outputs/`evaluate_block.fallbackAccounting.byStrata`) instead of mixing common-usable and all-eligible denominators. `baselineComparison.commonScoredCases` is the paired scored-only denominator; baseline-unavailable scored cases are counted separately.
- Never grade fallback/excluded cases as native common usable evidence; report fallback source/version/reason/usable draw count/scoring identity (`fallbackSources`, `fallbackVersions`, `fallbackReasons`, per-case `fallbackMetadata`) and excluded reasons (`excludedReasons`, `releasedFallback.failureReasons`). Fail closed when no production-equivalent comparator is available; do not treat fixture stubs or `RecentEmpiricalBaseline` diagnostic as the released comparator.
- Consume the same export/cache/views for candidates and comparator with identical case sets, scoring weights/version, thresholds, draw count and seeds; use rescoreable complete-line views where alternate scoring is needed and score-only views otherwise. Official Out/Doubtful remains the explicit external zero (`official_status_zero`), distinct from real played zero and from excluded/DNP/missing outcomes.
- For ensemble selection, preserve frozen configured/effective weights, renormalization/baseline-fallback reporting, and the rule that components delegating to the released model are fallback, not independent evidence for fitting other component weights.

### A17a consumers

- Use the shared `fixtures/a17a/` result-evidence classification contract when integrating final-result statuses: only `verified_played` + `verified_complete` is authoritative; documented DNP is excluded, never zero; provisional unverified discipline cannot feed authoritative grades. A04a's official-zero/played-zero distinction and scoring identity match the fixture's `selected_real_sleeper` configuration (`37f110a6426b573b`).

## 7. Cleanup

All temporary `/tmp/opencode/a04a-*` probe/patch-check/full-suite files were removed before handoff; the durable artifacts are this report and `implementation/goal-corrective-a04a-patch-20261222-022645.diff` in the track.
