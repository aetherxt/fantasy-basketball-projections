# Part I Task 8: Versioned scoring identity and bounded retained-revision matching

- **Track copy:** `/home/aether/Documents/fantasy/fantasy-projections-track-p1-t8-20261219-173500`
- **Report timestamp:** 2026-12-19 21:17:37 UTC
- **Task:** `plan/next-model-improvements.md` Part I task 8. The plan file was not edited or marked complete.
- **Working constraints:** Changes were confined to the track copy and `/tmp/opencode/p1-t8-*` temporary files. Main, the frozen baseline and shared parent data were not modified; pruning remains off by default.

## 1. Scope and files changed

Changed files relative to main/baseline:

| File | Change |
| --- | --- |
| `fantasy_projections/scorecard.py` | Versioned scoring/model/roster identity, revision dedup identity, bounded sorted lead-window matcher, shared coverage/expiry/comparison diagnostics helpers, versioned scorecard output. |
| `fantasy_projections/evaluation.py` | Versioned custom-threshold Brier, expiry and coverage arrays; ambiguity-safe convenience fields; matched comparison coverage/cases; model identity/sample status. |
| `fantasy_projections/test_projections.py` | Added `VersionedIdentityAndMatchingTest` (8 tests) covering versioned scoring identity, expiry, zero/one-model diagnostics, all requested matcher audit cases, status/min-lead selection, roster separation, direct/persistent parity, randomized oracle comparison and benchmark/brute reference. |
| `README.md` | Documented versioned outputs, ambiguity status markers, sample/draw statuses, bounded matcher diagnostics and matched coverage. |
| `usage.md` | Documented versioned fields, ambiguity-safe convenience fields, empty/partial statuses and matched-comparison diagnostics. |
| `fantasy_projections/openapi.json` | Updated `/evaluation` and `/scorecard` response descriptions for versioned identity, ambiguity handling, expiry statuses and bounded matcher diagnostics. JSON validated with `python3 -m json.tool`. |

No persistence schema migration was required: the versioned diagnostics are derived from existing `scorecard_records`, `scorecard_inputs` and retained snapshots.

## 2. Reproduction and fix

The original failure in the plan finding was `customThreshold.brierByModel` keyed only by model version, colliding across scoring versions (s1 Brier 1.0 and s2 Brier 0.0 for `m1` collapsed to `{"m1": 0.0}`), while expired-draw counts were also aggregated only by model.

After the fix, a temporary two-scoring-version reproduction (`s1` weights `{"pts": 1}`, `s2` weights `{"pts": 2}`, same model `m1`) reports:

```text
models: [('s1', 'm1', 1.0), ('s2', 'm1', 0.0)]
custom brier: None
custom brierByModel: None
custom brierByScoringModel: [('s1', 'm1', 1.0, 'complete'), ('s2', 'm1', 0.0, 'complete')]
expired by model: None
after expiry s1: expiredDraws 1 byModel None
  byScoringModel [('s1', 'm1', 1, 'draws_expired')]
  custom None
  brierByScoringModel [('s1', 'm1', None, 'draws_expired'), ('s2', 'm1', 0.0, 'complete')]
```

The after-expiry probe expires only `s1` inputs and removes snapshots so the persisted inputs are the retained evidence. Distinct scores and distinct expiry counts are preserved per scoring configuration; multi-scoring convenience fields are `null` with `unavailable_ambiguous_scoring_versions` status markers instead of overwriting or pooling.

## 3. Output schema and handoff

### Versioned identity and coverage/expiry entries

- Model summaries in both APIs now carry `leagueId`, `rosterId`, `identity` (`leagueId`, `rosterId`, `scoringVersion`, `modelVersion`), `scoringVersion`, `modelVersion` and relevant sample/draw fields. Evaluation models additionally carry `scoringWeights`, `sampleSize`, `sampleStatus`, `sampleComplete`, `drawsComplete` and `expiredDrawRevisions`.
- Shared coverage/expiry entries contain `leagueId`, `rosterId`, `scoringVersion`, `modelVersion`, `identity`, `sampleSize`, `gradedSamples`, `playedGames`, `expiredDrawRevisions`, `count`, `drawsComplete`, `sampleComplete`, `sampleStatus` (`complete`, `partial_draws_expired`, `draws_expired`, `no_samples`), `drawsStatus` and `metricsStatus`.
- Evaluation top level adds `scoringVersions`, `expiredDrawByScoringModel`, `coverageByScoringModel`, `matchedComparisonCoverage`, and `*Status` markers for `expiredDrawByModel`/`expiredDrawModels`. Those old convenience fields remain populated for a single scoring version and become `null` when multiple scoring versions are present.
- `customThreshold` now includes `summaryStatus`, `brierByModelStatus`, `brierByScoringModel` (with `brier`/`thresholdBrier`, `thresholdBrierStatus`, `scoreToBeat`, `scoringWeights`, identity and sample/draw statuses), `expiredDrawByScoringModel`, `coverageByScoringModel`, `scoringVersions` and a matching `message`. Existing `brier`/`brierByModel` convenience fields remain for unambiguous single-scoring-version results; `brier` additionally requires exactly one evaluated model. Multi-version results set them to `null` rather than colliding.
- Scorecard output adds `rosterId`, `expiredDrawByScoringModel`, `coverageByScoringModel` and `matchedComparisonCoverage`; model rows gain only the additive identity fields, preserving existing metric structures. Scorecard matching comparisons include selected revisions in `cases`.
- Scorecard coverage reports retained graded samples (`sampleStatus: "complete"` when grades exist) with `drawsStatus`/`drawsComplete` reflecting expired inputs; direct evaluation coverage reports considered eligible samples (`played + expired`) so partial and fully expired samples are explicitly marked.

### Bounded matcher diagnostics

Matched comparisons and `matchedComparisonCoverage` report, per scoring configuration:

- `matchedPlayerGames` / `matchedCases`, `matchedRecords` / `matchedModelRecords`, `candidatePlayerGames`, `missingModelPlayerGames`, `excludedForLeadMismatch`;
- `excludedByReason` (`noComparableLeadWithinWindow`, `missingModelRevision`; zero/insufficient-model coverage entries use `insufficientModels`, and expired-only configurations report `drawsExpired`), with `sufficientModels` on coverage entries;
- `selectedOriginTimes` and `selectedOriginsByModel` in normalized UTC ISO form;
- `minMatchedLeadHours`, `maxMatchedLeadHours`, `minMatchedLeadDifferenceHours`, `maxMatchedLeadDifferenceHours` and the 24-hour window;
- `cases` on matched comparisons: league, scoring version, roster, player, game, `matchType` (`common_origin` or `lead_window`), selected normalized origins, min/max lead, lead spread and per-model selected revision (`modelVersion`, `issuedAt`, `originTime`, `leadHours`, `forecastId`, `tipoff`).

## 4. Algorithm

- Retained revisions are deduplicated by `_revision_identity`, which now includes league, roster, player, game, scoring version, model version, normalized origin instant, forecast ID and tipoff. Matching additionally deduplicates per model/key using normalized origin, forecast ID, tipoff, rounded lead, scoring and model identity.
- Matching keys are `(league, scoringVersion, roster, player, game)`, so the same game on two rosters is kept separate.
- Per-model lists are canonical-sorted by `(-issued_key(issued_at), revision_identity)`. Origins are compared as UTC instants via `_issued_key`, so equivalent instants expressed with different textual offsets (`Z`, `+00:00`, `+05:30`, etc.) match as a common origin and normalize to one UTC ISO output.
- If all models share a common origin for a key, the latest common origin is selected first (deterministic string fallback for unparseable origins).
- Otherwise `_bounded_lead_window_selection` performs a bounded sorted lead-window search with no Cartesian product:
  1. Phase 1 sweeps all revision lead values sorted and finds the exact minimum spread covering every model list, rejecting spreads above `24h + 1e-9`.
  2. Phase 2 scans each unique lead lower bound once with per-model heaps covering only the bounded rounded-spread window (bounded by `24h + 1e-9`). Each heap picks the latest-issued revision inside that model's window; this realizes the rank `(rounded_spread, -min_issued, -max_issued, canonical_indices)` including the deterministic later-origin and canonical-order tie-break.
- `itertools.product` is not used in production code. `_match_rows_by_model` remains as a backward-compatible 4-tuple legacy-key wrapper around the detailed matcher.
- Status exclusions and `minimumLeadHours` selection are applied before matching; individual model summaries still use the latest eligible revision. Existing near-tip and earlier matched-origin behavior is retained.

## 5. Tests, oracle and benchmark evidence

### Commands and test results

```text
python3 -m py_compile fantasy_projections/evaluation.py fantasy_projections/scorecard.py fantasy_projections/test_projections.py
  -> OK

python3 -m unittest fantasy_projections.test_projections.VersionedIdentityAndMatchingTest -q
  -> Ran 8 tests in 0.044s, OK

python3 -m unittest fantasy_projections.test_form fantasy_projections.test_projections -q
  -> Ran 126 tests in 1.918s, OK
```

The 126-test full suite includes all 118 pre-existing tests plus the 8 new tests. `python3 -m json.tool fantasy_projections/openapi.json` returned valid JSON.

### New test coverage (`VersionedIdentityAndMatchingTest`)

1. `test_scoring_versions_preserve_distinct_brier_and_expiry_diagnostics` — s1 Brier 1.0 and s2 Brier 0.0 for `m1`, ambiguous convenience fields, expiry only in s1, versioned counts/Brier/statuses, scorecard/evaluation coverage, `scoringWeights` retention for expired-only scoring versions.
2. `test_zero_cases_and_one_usable_model_diagnostics` — zero-case outputs and single-model insufficient-model diagnostics in both APIs.
3. `test_matcher_audit_cases_origin_roster_window_and_models` — equivalent UTC origins with different textual offsets, common-origin priority over narrower lead window, older common pair over newer near-tip revision, equally good windows broken to later origin, exact rank-tie determinism, exactly 24h match vs just beyond exclusion, three/four models with missing/unmatched exclusions, two roster records for the same game.
4. `test_status_exclusions_and_minimum_lead_apply_before_matching` — status exclusion suppresses older matching revisions; minimum lead is applied before matching and individual summaries use latest eligible revisions.
5. `test_direct_and_persistent_apis_agree_on_identity_revisions_and_coverage` — direct evaluation and persistent scorecard agree on scoring identity, selected revisions, coverage and matched coverage both while snapshots are retained and after snapshots are deleted with compact inputs retained.
6. `test_roster_is_preserved_in_dedup_matching_and_coverage` — two roster records for one game are not deduplicated together and both appear in cases/coverage.
7. `test_randomized_matcher_matches_exhaustive_oracle` — 60 seeded small fixtures (2–4 models, varied origins/offsets/rosters/leads/common origins) compared against the exhaustive `itertools.product` oracle with selected rows, keys, counts, min/max leads and exclusions all matching.
8. `test_lead_window_matcher_benchmark_and_brute_force_reference` — 6 models × 34 revisions in-suite bound (`<2s`, `<16MB`) plus manageable 3-model × 5-revision brute-force comparison.

A standalone 300-seed varied small-fixture oracle probe also completed with `done mismatches 0`.

### Benchmark results (temporary copies only)

Pure matcher benchmark: 6 models × 36 revisions per player-game × 2 player-games = 432 rows, leads varied over 1.5–168 hours, no common origins:

- Matched 2 player-games / 12 model records; min lead difference 1.3736 h, max 2.9599 h.
- Average runtime over 10 repeats: **7.363 ms**.
- `tracemalloc` peak: **230,266 bytes** (~225 KiB).
- Brute-force Cartesian size for this fixture: `36^6 = 2,176,782,336` combinations per player-game; exhaustive brute force was not attempted at this size.

Manageable brute-force comparison (same selection verified for every size):

| Models | Revisions/model | Combinations/key | New avg ms | Brute avg ms | New peak bytes | Brute peak bytes |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 3 | 5 | 125 | 0.292 | 0.266 | 14,898 | 4,320 |
| 4 | 5 | 625 | 0.404 | 0.729 | 19,432 | 5,192 |
| 5 | 4 | 1,024 | 0.219 | 1.418 | 10,864 | 4,608 |
| 3 | 7 | 343 | 0.385 | 0.439 | 14,921 | 4,424 |

Copied-database end-to-end probe (77,139,968-byte DB copied to `/tmp/opencode/p1-t8-bench-copy.sqlite3`, then deleted):

- Inserted 216 snapshots = 6 models × 36 revisions × 2 player forecasts; `scorecard_inputs` 432 rows, `scorecard_records` 432 grades, `updateScorecardWritten` 432.
- `evaluate`: **0.0851 s**, `tracemalloc` peak 1,782,676 bytes.
- `scorecard`: **0.0236 s**, `tracemalloc` peak 840,391 bytes.
- Matcher over 432 retained rows (10 repeats): **6.726 ms** average, peak 107,442 bytes; matched 2 player-games / 12 model records; max spread 0.9406 h.
- Direct vs persistent parity: `scoringIdentity=true`, `coverage=true`, `matchedCoverage=true`, `selectedRevisions=true`.

## 6. Handoff notes and remaining items

- Shared seams: `scorecard.py` now owns `_bounded_lead_window_selection`, `_match_rows_by_model_detailed`, `_version_identity`, `_versioned_coverage_entry`, `_comparison_diagnostics` and `_coverage_comparison_entry`; `evaluation.py` imports those helpers so direct evaluation and persistent scorecard share identity/diagnostic semantics. `_match_rows_by_model` remains compatible for existing callers.
- Consumers should prefer `brierByScoringModel`, `expiredDrawByScoringModel`, `coverageByScoringModel` and `matchedComparisonCoverage` and check `summaryStatus`/`*Status` rather than assuming multi-scoring convenience maps are present. Status values are `complete`, `partial_draws_expired`, `draws_expired`, `no_samples`, `available`, `FORECAST_REVISION_EXPIRED` and `unavailable_ambiguous_scoring_versions`.
- For expired draws, evaluation cannot grade affected samples and marks them partial/expired; the persistent scorecard continues to serve retained fixed-threshold grades and reports draw expiry through `drawsComplete`/`drawsStatus` and versioned `expiredDrawByScoringModel`/`coverageByScoringModel`.
- `/tmp/opencode/p1-t8-*` probe, benchmark, result and temporary DB files were removed after evidence collection.
- Pruning remains off by default and no candidate was activated; no plan edits were made.
