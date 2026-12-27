# A03b — Production-equivalent replay adapter — implementation report

- **Assignment:** A03b — Production-equivalent replay adapter (`plan/corrective-audit/released-model-comparator.md`).
- **Track:** `fantasy_projections/subagent_work/fantasy-projections-track-goal-corrective-a03b-20261221-022627`.
- **Frozen baseline:** `fantasy_projections/subagent_work/fantasy-projections-baseline-goal-corrective-20261221-022627` (`BASELINE.json`: frozen `2026-12-21T02:26:27Z`; `baselineDbSha256=28b9d07a1a2c5fe6a1c858c5ba2374b116fd650cbea5a48286b108bc3926a1c7`).
- **Status:** Implementation, tests, provider interface/signature and checkpoint-0 stub fixture are complete and published. Normal forecast/JSON/CLI/storage defaults are unchanged; no model winner was selected and no model was activated. The actual real-data comparator package remains pending the final A01b dataset freeze and A02a–b evidence (checkpoint 3).
- **Patch:** `implementation/goal-corrective-a03b-patch-20261221-103624.diff` (unified diff against the frozen baseline; excludes `implementation/`, `data/`, `__pycache__`, `BASELINE_PATH.txt`).
- **Shared fixture package:** `fantasy_projections/subagent_work/fantasy-projections-goal-corrective-shared-20261221-022627/fixtures/a03b/` (`provider_signature.json`, `provider_fixture.json`, `SHA256SUMS`); shared root `README.md`/`SHA256SUMS` updated with the A03b package entry.

## 1. Deliverables and hashes

| Artifact | SHA-256 | Notes |
| --- | --- | --- |
| `implementation/goal-corrective-a03b-patch-20261221-103624.diff` | `276e2f7d57b70b82da52af5141e28ad7e7673e14e66b0523c4611031b499a573` | 349,462 bytes; applies cleanly with `patch -p1` to baseline and to baseline+A01a. |
| `fantasy_projections/fixtures/a03b/provider_signature.json` (track and shared) | `2cdc37a0101098cd9542fb04204aded3b37d24e8271a3214a622a1de15227a66` | 7,860 bytes; provider API/signature at checkpoint 0. |
| `fantasy_projections/fixtures/a03b/provider_fixture.json` (track and shared) | `ada4f0aa7be521baaaa257d47ca963e3c24f6b1e21accb808015b76a32c56b80` | 61,871 bytes; synthetic stub provider fixture, explicitly non-production. Signature `fixtureFileSha256` matches this raw file hash; canonical `fixtureSha256=b17920c68f623920c47ca54857b2fc0a1cad8af544c8549d6c344c5dcd8d0ddc`. |
| `fantasy_projections/fixtures/a03b/SHA256SUMS` (track and shared) | `c51b0272c6dc57b5ee82e504b7d7ee6f8fde37768394da87f76d3dc10a34dbd2` | Hashes of the two package data files; verified from inside the package directory. |
| This report | — | `implementation/goal-corrective-a03b-production-replay-adapter-20261221-103624.md` |

Provider manifest fingerprints recorded by tests: fixture provider `sourceFitManifestSha256=c52417b22fa32beb9af00650b1d0e950e39bba5f65bd84c7995748fda1ca746d`, `sourceFingerprint=0615c9ab61385244ff6203cade0813d5d2250f35429fd3b497bdc822b15fa4e1`; fixture export `cacheKey=b1970d6e03af9db55955d5c18676471cf3d0642d949deb0d3690ef93aab12377`, `sourceFitManifestSha256=cef5b41adc06f8eb3c58bc7b5aa6bdf61c41fe88e58273091d2f4697394cf471`, `seedManifestSha256=7fe5e4310445a13aee83bbf1a370fe2932ff2410bea665b168337005bdd682c3`.

### Changed/new files (patch against baseline)

| File | Lines | SHA-256 |
| --- | --- | --- |
| `fantasy_projections/__main__.py` | +1/−1 | `46da25850911a571bce21ccea37d2c227d3cab55ae50ee1b0859589fd11e39d8` |
| `fantasy_projections/ml_replay.py` | +387/−35 | `0bb4bc0e016930aafe62cb18f9ad4d488b6e8df7b0c4c541696cf8fe20d8c9cd` |
| `fantasy_projections/model.py` | +169/−16 | `4bbb61da28716d9ed89e239dabed16832919f35cfc0e8cedfeaa789566fd72ec` |
| `fantasy_projections/replay_origin.py` | +3039/−2 | `bee05dd4696c6018d81f219418fa1673a8586236737872c8e2312b600f3ed16e` |
| `fantasy_projections/test_replay_origin_a03b.py` (new) | +1468 | `8c1a96e21a53384e107afaa781c90a21e169b836861dc547f98226fee413a470` |
| `fantasy_projections/fixtures/a03b/provider_fixture.json` (new) | +2477 | `ada4f0aa7be521baaaa257d47ca963e3c24f6b1e21accb808015b76a32c56b80` |
| `fantasy_projections/fixtures/a03b/provider_signature.json` (new) | +245 | `2cdc37a0101098cd9542fb04204aded3b37d24e8271a3214a622a1de15227a66` |
| `fantasy_projections/fixtures/a03b/SHA256SUMS` (new) | +2 | `c51b0272c6dc57b5ee82e504b7d7ee6f8fde37768394da87f76d3dc10a34dbd2` |

No database migration/schema change. No production JSON/storage/API behavior change.

## 2. What was implemented

### 2.1 `model.py` — opt-in exact whole-line research export

- `forecast(..., research_export=False)` remains opt-out by default. When `research_export` is false/falsy, the returned forecast is byte-for-byte unchanged (no `_research` key, no extra RNG calls). `research_export` may be `True` or a mapping carrying `caseId`.
- When enabled, the payload `_research` is built from the final calibrated `draws` **after** `calibration.weighted_draws` indices and the `seed + 1` permutation, in the same draw order as `_draws`/`_minutesDraws`:
  - `lines`: one complete line per draw with all 16 `model.COUNTS` integers plus aligned `min`; `minutes`: aligned fractional minutes; `scoreDraws` exactly equals `_draws` and each line rescored with `model.score` (including `min`, bonuses, negative/fractional weights).
  - `scenarioIds` (`<caseId|player|game|date|seed>::draw::{i:04d}`), `seed`, `modelVersion`, `scoringVersion`, `drawCount`, `forecastBasis`.
  - `calibration`: `status`, `version`, `applied`, `indices`. `calibrationVersion` is **null** when calibration did not apply; normal forecast metadata is unchanged.
  - `flags`: `calibrationApplied`, `roleApplied`, `matchupApplied`, `closingApplied`, `jointApplied`, `historicalWeight`, and `statsArm` (`shared_scored_draws` vs `standalone_quarter_arm`) plus `statsArmDiffersFromScoreArm`. The standalone per-stat `box_lines` arm is never substituted for the scored distribution.
  - `discipline`: `requiredByScoring`, `verifiedCount`, `unverifiedCount`, `missingCount`, `allVerified`, `anyMissing`, and per-draw `perDraw` from the scored source lines (`True`/`False`/`None` when missing) — never fabricated.
  - Status-zero/unavailable branches: empty `lines`/`scoreDraws`/`scenarioIds`, `drawCount=0`, explicit `unavailableReason`/status override metadata. Official status-zero (`out`/`doubtful`) still returns normal zero draws externally; no played-game line is invented.
- Existing normal forecast output, metadata and `box_lines` behavior are unchanged; tests compare normal vs research-enabled output excluding `_research` and compare `_draws`/`_minutesDraws`.

### 2.2 `replay_origin.py` — production adapter, provenance, shared export/cache, gate

- `production_forecast(..., research_export=False)` passes the option through to `model.forecast`; all A03b additions/imports/constants are appended at module end (kept out of A01a's edited top region for clean patch merging).
- Provider interface/signature API: `PROVIDER_CONTRACT_VERSION="released-comparator-provider-1"`, `COMPARATOR_EXPORT_VERSION="released-comparator-export-1"`, `RELEASED_SCORE_LINES_VERSION="released-score-lines-1"`, `provider_interface_signature()`, `validate_provider_interface()`, `validate_provider_output()`, complete-line/minutes validators (`_normalize_pe_complete_fields`, `_normalize_minutes`, `rescore_complete_lines`, `rescore_provider_output`).
- `ReleasedProductionComparatorProvider`:
  - evidence source: callable builder, `EvidenceIndex`, sqlite connection/path (read-only URI for path); builds normal origin-aware evidence via `EvidenceIndex.evidence` with strict policy, origin snapshot scoring (`scoring_mode="origin_snapshot"`, fallback labelled `NO_ORIGIN_SNAPSHOT_FALLBACK_LEAGUE_WEIGHTS`) or explicit scoring (`scoring_mode="explicit"`); attaches production models and selects eligible artifacts through existing/A01a `evaluate_artifact_eligibility`.
  - calls `production_forecast(..., research_export={"caseId": ...})`, consuming only `_research`; normal forecast response is not modified.
  - historical calibration reference selection (`select_historical_calibration_reference`) is separate from current released selection and only uses A01a-eligible artifacts (fit cutoff/availability/scoring/version constraints), adding explicit labels such as `HISTORICAL_RELEASED_ARTIFACT_REFERENCE`, `HISTORICAL_ARTIFACT_MODEL_VERSION_MISMATCH:<version>`, legacy/retrospective labels; never silently relabels legacy data as verified current production.
  - `classify_released_configuration` reports `verified_production_reference`, `historically_reconstructable_reference`, or `non_authoritative_uncalibrated_diagnostic`, with `applied` (calibration/role/matchup/closing/joint, calibration version/status, historical weight) and `available` context (scoring source, calibration artifact, role HMM/priors, closing, sources/approximations/unavailable).
  - official Out/Doubtful external zero override only when `coverage.statusOverride` is true **and** `knownStatus.category` is `out`/`doubtful`; non-official/missing categories are never coerced to a zero override.
  - `source_fit_manifest()` fingerprints provider config, source counts/input names/artifact records; works with callable evidence provider too.
- `FixtureReleasedComparatorProvider`:
  - published checkpoint-0 stub reading `provider_fixture.json`; forces per-case classification `fixture_stub_non_production` while preserving `declaredClassification`; rejects production authority claims; supports default/alternate scoring weights by rescoring complete lines; rejects score-only weight mismatches; validates/rescores output. It can never pass the production gate.
- `provider_output_from_fixture_record`, `default_case_seed`, `_normalize_seed_manifest`, `comparator_cache_key`, `_coverage_summary`, `export_cache_key`.
- Shared export/cache API:
  - `build_comparator_export(cases, provider, scoring_weights=..., draw_count=..., alternate_scoring_weights=..., seed_manifest=..., thresholds=..., metadata=..., on_error=...)`: one export keyed by canonical `caseId` plus scoring version, source/fit manifest hash, shared seed manifest and draw count; identical case/origin/scoring/draw-count/threshold/coverage/weights metadata across entries. Records complete lines (`boxScoreDraws` 16 counts + `minutesDraws`), aligned `scoreDraws`, `scenarioIds`, `disciplineRequiredByScoring`/`disciplinePartiallyVerified`, coverage status (`usable`/`fallback`/`unavailable`/`excluded`), external zero override, provider validation and `rescoreVerification` (exact/maxAbsDiff). Provider errors become explicit unavailable entries under `on_error="record"` (or raise under `"raise"`).
  - Coverage policy: missing required count/discipline evidence is explicit `fallback`/`unavailable` (never fabricated); official Out/Doubtful remains external zero with `lineDrawCount=0` and no invented lines; unavailable cases have `scoreDraws=None`, empty lines/scenarioIds.
  - `alternateScoring` rollup and `rescore_comparator_export(export, alternate_weights)` rescore the same complete lines+minutes under a second scoring configuration with identical case set/coverage; score-only entries are rejected for alternate weights unless rescored/rescoreable.
  - `build_comparator_views(export)` produces `score_only` (no complete lines/minutes; `rescoringAvailable=False`, preserves scores and metadata) and `rescoreable` (complete lines/minutes; `rescoringAvailable=True`) views of the same complete lines; both retain identical case set/origin/scoring/seed/draw-count/threshold/coverage/weights metadata and `alternateScoring`.
  - Persistence/cache: `save_comparator_export`/`load_comparator_export`, `save_comparator_view`/`load_comparator_view`, `ComparatorExportCache(root)` storing `export-<key>.json` + `.sha256`, `views/export-<key>-score-only.json` / `-rescoreable.json` + `.sha256`, and `manifest.json`; `build_or_load_comparator_export(cache, ...)` loads an existing key without re-calling the provider; checksum/tamper checks reject modified payloads/sidecars.
  - `comparator_gate_status(export, require_production_reference=True, allow_historical_reference=True, require_rescoreable=False, require_complete_discipline=False, min_eligible_cases=1, max_unavailable_cases=None)` and `assert_comparator_gate`/`ComparatorGateError`. Fixture stubs, recent-score diagnostics, uncalibrated/ablated diagnostics never pass. Uncalibrated diagnostic exports fail with `INSUFFICIENT_PRODUCTION_EQUIVALENT_CASES`, `NO_VERIFIED_PRODUCTION_COMPARATOR`, and `PRODUCTION_PROVIDER_WITHOUT_ELIGIBLE_REFERENCE`; fixture stubs fail with `FIXTURE_STUB_NOT_PRODUCTION_COMPARATOR`; historical references pass only when explicitly allowed and labelled, and fail with `allow_historical_reference=False`.

### 2.3 `ml_replay.py` and `__main__.py` — replay baseline integration and honest labeling

- `_baseline_predict` accepts provider outputs: verifies contract/identity/seed/draw count; complete lines+minutes are rescored to the requested scoring weights (including `min`); score-only outputs require matching scoring version; unavailable outputs yield `scoreDraws=None` and are excluded with explicit coverage; provider identity fields propagated. `validate_candidate_output` rescoring includes minutes.
- `RecentEmpiricalBaseline`/`EmpiricalBaselineCandidate` are labelled `EMPIRICAL_BASELINE_KIND="empirical_recent_scores_baseline_diagnostic"` with `diagnosticOnly=True`, `productionEquivalent=False`, `authoritative=False`; unchanged behavior as a diagnostic, never mislabeled as released baseline.
- `run_replay(..., require_production_comparator=False, minimum_production_comparator_cases=1)` adds result keys `baselineIdentity`, `baselineCoverage`, `baselineGate` and `baselineComparison.baselineKind/baselineIdentity/productionComparator`. `require_production_comparator=True` raises `replay.ComparatorGateError` carrying `baselineCoverage`/reasons when the gate fails. Default empirical baseline gate fails with `EMPIRICAL_RECENT_SCORES_BASELINE_IS_DIAGNOSTIC_ONLY` and insufficient production-equivalent cases; fixture stub gate fails with `FIXTURE_STUB_PROVIDER_IS_NOT_PRODUCTION_COMPARATOR` and insufficient cases.
- Existing default replay results, raw storage and lazy-import constraint (`from fantasy_projections import model, form, replay_origin` must not import `ml_replay`/`ml_features`) are preserved.
- `__main__.py`: one-line CLI help label update to call the empirical baseline a diagnostic/reference; no behavior change.

### 2.4 Checkpoint-0 fixture package (`fantasy_projections/fixtures/a03b/`)

- `provider_signature.json`: contract/export versions, provider/capability/class descriptions, request/response required fields, configuration classes, complete-line/rescore contract, coverage statuses, export key fields, gate rules and checksums.
- `provider_fixture.json`: 6 canonical cases keyed by canonical case ID (`2027-01-XX...|...|player|game` pattern) with `caseTemplates` inputs:
  - 4 complete-line cases (8 draws, fallback-capable; includes a partial-discipline fallback case),
  - 1 official Out external zero override case,
  - 1 unavailable case (`NO_PLAYED_HISTORY`),
  - default scoring weights (`37f110a6426b573b` league weights) and alternate scoring weights for rescore regression, stub metadata (`fixture_stub_non_production`, `authoritative=false`, `productionEquivalent=false`).
- Not real evidence; never to be imported into a production DB or counted toward real coverage/release gates.

## 3. Published provider API at checkpoint 0

Provider signature: `predict(case, draw_count=320, seed=None, scoring_weights=None, metadata=None)`.

- `requiredAttributes`: `providerId` (nonempty), `providerVersion` (nonempty), `providerKind` (`production` or `fixture_stub`), `authoritative`, `productionEquivalent`, `capabilities` including complete lines, aligned minutes, discipline evidence, official status zero, coverage policy, score-only view, rescoreable view, alternate scoring weights, deterministic seed, origin awareness; required methods `describe()`, `source_fit_manifest()`, `predict(...)`.
- Case request fields include `caseId`, `outcomeId`, `origin`, `targetDate`, `gameId`, `playerId`, `team`, `opponent`, `homeAway`, `league`, `featureVersion`, `scoringVersion`, `seed` (canonical case identity from A01a/A01b: origin/targetDate/player/game).
- Response requires `contractVersion`, provider/case identity, `origin`, `targetDate`, `scoringVersion`, `scoringWeights`, `modelVersion`, `seed`, `drawCount`, `forecastBasis`, `configuration` (classification/reasons/applied/available), `provenance`, `coverage`, `lineEvidence`, `scenarioIds`, `scoreDraws`, `boxScoreDraws`, `minutesDraws`, `externalZeroOverride`, `overrideApplied`, `flags`.
- Configuration classes: `verified_production_reference`, `historically_reconstructable_reference`, `non_authoritative_uncalibrated_diagnostic` (fixture outputs always `fixture_stub_non_production`; provider errors `provider_error_unavailable`).
- Coverage statuses: `usable`, `fallback`, `unavailable`, `excluded`.

Typical consumer flow (fixture validation; replace the provider with `ReleasedProductionComparatorProvider` once the real dataset/evidence freeze is integrated):

```python
from fantasy_projections import replay_origin as ro

provider = ro.FixtureReleasedComparatorProvider(
    "fantasy_projections/fixtures/a03b/provider_fixture.json")
cache = ro.ComparatorExportCache("private/cache/a03b")
export = ro.build_or_load_comparator_export(
    cache, cases, provider,
    scoring_weights=weights, draw_count=320,
    alternate_scoring_weights=alternate_weights)
gate = ro.comparator_gate_status(export)        # fixture stub fails explicitly
score_view = cache.load_view(export["cacheKey"], "score_only")
line_view = cache.load_view(export["cacheKey"], "rescoreable")
# Production: ro.ReleasedProductionComparatorProvider(index_or_evidence_callable)
# then ro.assert_comparator_gate(export, ...) before using it as a baseline.
```

Views/cache layout: `export-<cacheKey>.json` (+ `.sha256`), `views/export-<cacheKey>-score-only.json`, `views/export-<cacheKey>-rescoreable.json` (+ `.sha256`), `manifest.json`; checksum/key manifest filed by canonical case set, scoring version, source/fit manifest and seed manifest.

## 4. Verification results

### 4.1 Test suites (pinned venv, thread env pinned)

Commands run from the track root with `OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2 NUMEXPR_NUM_THREADS=2` and `/home/aether/Documents/fantasy/fantasy-projections/fantasy_projections/.venv/bin/python`:

| Suite | Result |
| --- | --- |
| `-m unittest fantasy_projections.test_replay_origin_a03b -v` | **26 tests OK** (covers model research export parity/no extra RNG/calibration indices+rescore/minutes/scenarioIds/stats arm/discipline/status-zero/unavailable; rescore with negative/fractional weights, minutes, bonuses, ties; provider signature/checksums/interface validation; fixture stub authority refusal/score-only rejection/alternate rescore; export keys/coverage/complete lines/views/alternate rollup/cache roundtrip/tamper; production provider synthetic DB uncalibrated diagnostic/gate fail, legacy historical reference/gate rules, strict verified reference/pass, explicit scoring/read-only path, Out/Doubtful-only override; `ml_replay` fixture-provider gate/default diagnostic labeling/minutes rescore). |
| `-m unittest fantasy_projections.test_replay_origin fantasy_projections.test_ml_replay fantasy_projections.test_ml_features fantasy_projections.test_ml_ensemble fantasy_projections.test_ml_components fantasy_projections.test_replay_origin_a03b` | **133 tests OK**. |
| Full suite (18 test modules, explicit module list) | **493 tests run: 491 OK; 1 failure + 1 error, both reproduced identically on the untouched baseline (467 tests: 1 failure + 1 error)**. `test_ml_components_real.RealComponentsIntegrationTests` fails because baseline/track `implementation/artifacts/part2/...` was not copied; `test_form_replay...test_run_replay_short_circuits_unavailable_holdout_without_fitting` predeclaration `sha256Matches` is false on baseline too. No new regression attributable to A03b. |
| `py_compile` on `replay_origin.py`, `model.py`, `ml_replay.py`, `__main__.py`, `test_replay_origin_a03b.py` | OK. |
| Shared fixture checksum check (`sha256sum -c SHA256SUMS` in shared root and `fixtures/a03b`) | All files OK. |
| Baseline DB check | `data/player-projections.sqlite3` SHA-256 still `28b9d07a1a2c5fe6a1c858c5ba2374b116fd650cbea5a48286b108bc3926a1c7`, matching `BASELINE.json`; track `data` symlink untouched; baseline data directory remains read-only. |

### 4.2 Fixture export/coverage/gate evidence

Fixture provider export (6 cases, 8 draws, default + alternate weights):

- `coverage.byStatus = {"usable": 4, "fallback": 1, "unavailable": 1}`; `byConfigurationClass = {"fixture_stub_non_production": 6}`; `productionEquivalentCases=0`, `productionComparatorAvailable=false`; fallback reason `DISCIPLINE_PARTIALLY_VERIFIED`; unavailable reason `NO_PLAYED_HISTORY`; external zero override 1 (official Out, `scoreDraws=[0.0]*8`, no complete lines).
- Complete-line cases rescore exactly (`maxAbsDiff=0.0`) under primary weights and alternate weights; alternate rollup has identical case set/status counts; score-only view omits `boxScoreDraws`/`minutesDraws` while rescoreable view retains them.
- Gate: `pass=false`, reason `FIXTURE_STUB_NOT_PRODUCTION_COMPARATOR`; `assert_comparator_gate` raises `ComparatorGateError` with coverage; cache reload does not re-call the provider; tampered export/sidecar is rejected.

Production provider synthetic DB tests:

- Uncalibrated DB -> `non_authoritative_uncalibrated_diagnostic` (`calibrationApplied=false`, `calibrationVersion=None`), gate fails with `INSUFFICIENT_PRODUCTION_EQUIVALENT_CASES`, `NO_VERIFIED_PRODUCTION_COMPARATOR`, `PRODUCTION_PROVIDER_WITHOUT_ELIGIBLE_REFERENCE`; `assert_comparator_gate` raises.
- Legacy unversioned calibration -> `historically_reconstructable_reference` with `HISTORICAL_RELEASED_ARTIFACT_REFERENCE`, `HISTORICAL_ARTIFACT_MODEL_VERSION_MISMATCH:quarter-role-closing-5`, legacy/retrospective labels, applied calibration true; gate passes only with historical reference allowed/labelled (fails with `allow_historical_reference=False` or `min_eligible_cases=2`).
- Strict callable evidence with eligible artifact labels -> `verified_production_reference`, productionEquivalent true, gate passes.
- Alternate weights rescore exact against production provider; score-only weight mismatch rejected; official Out/Doubtful zero override only; non-official `questionable` category with override flag does not become `official_status_zero`.

### 4.3 Bounded real baseline DB probe (read-only, no export persisted)

Because the frozen baseline data directory is read-only WAL SQLite, the probe used `sqlite3.connect("file:data/player-projections.sqlite3?mode=ro&immutable=1", uri=True)` (no writes) with `EvidenceIndex(con)` and `ReleasedProductionComparatorProvider(idx, policy="strict", include_schedule=True)`; baseline DB hash stayed unchanged.

- Case: `caseId=2026-12-17T18:00:00+00:00|2026-12-17|2544|0022600382`, player `2544`, game `0022600382`, origin `2026-12-17T18:00:00+00:00`, target `2026-12-17`, league `1411448359499075584`, season `2027`, scoring weights from latest origin snapshot (`37f110a6426b573b`), seed `20261217`, 16 draws.
- Result: `forecastBasis=assumes_playing`; configuration class `historically_reconstructable_reference`, productionEquivalent true (applied calibration selected from legacy `validation:37f110a6426b573b:quarter-role-closing-5`; role/matchup applied; closing unavailable; injury unavailable; approximations include `HISTORICAL_RELEASED_ARTIFACT_REFERENCE`, `HISTORICAL_ARTIFACT_MODEL_VERSION_MISMATCH:quarter-role-closing-5`, legacy blank `knownFrom`/availability labels, retrospective prefix fit labels); coverage status `fallback` with reason `DISCIPLINE_PARTIALLY_VERIFIED` and `rescoringAvailable=true`; all 16 lines rescored exactly to paired `scoreDraws`; `flags.statsArm=standalone_quarter_arm`, `statsArmDiffersFromScoreArm=true` (exported lines remain the scored arm); scenario IDs keyed by the canonical case ID.
- Gate default (historical reference allowed/labelled) passes for the single probe case; `allow_historical_reference=False` would fail (no strict verified current reference in this DB). No real comparator export file was published/written because the final A01b dataset freeze and A02a–b evidence are not yet available; this probe is bounded evidence of adapter behavior only, not a performance/comparator package.

## 5. Patch seam, upstream handoffs and blockers

### 5.1 Patch order and seam check

- Apply order: A01a patch first (shared cutoff/artifact primitives), then A03b patch; both against the frozen baseline. Verified in a temporary copy: A01a patch + A03b patch applied with `patch -p1 --forward` (exit 0, no `.rej`; 22 A03b hunks applied with line offsets), and **155 tests passed** across `test_replay_origin_a03b`, `test_replay_origin`, `test_ml_replay`, `test_ml_ensemble`, `test_ml_features`, `test_ml_components`, `test_pit_cutoff_fixture`.
- A01a compatibility: A03b does not redefine A01a functions; provider artifact selection calls `evaluate_artifact_eligibility`, inheriting A01a's stricter UTC boundary/fit-manifest checks. Provider constants/imports were placed at the appended block (not in A01a's edited top region) specifically to avoid patch conflicts. A01a's published contract/fixtures were verified present; A01a's `test_contract` and A03b tests pass together.
- `model.py` seam with A03a: A03a's export was not published in the shared directory at implementation time, so A03b implemented the guarded opt-in `research_export` seam in `model.py` (default off, normal forecast unchanged). **A03a/A01c/integration must reconcile ownership**: adopt this seam and preserve the `_research` field contract (`lines`, `minutes`, `scoreDraws`, `scenarioIds`, `seed`, `modelVersion`, `scoringVersion`, `calibration{status,version,applied,indices}`, `flags`, `discipline`, `forecastBasis`, `statusOverride`/`externalZeroOverride`/`unavailableReason`/`reasonCodes`), or replace it and keep `production_forecast(..., research_export=...)` and `ReleasedProductionComparatorProvider` compatible. No duplicate projection run should be introduced.
- A01b: final case/dataset contract not yet published; provider expects canonical `caseId` (origin/targetDate/player/game identity) and fields listed in provider signature. Export `caseSet` is considered immutable/complete: all candidates must use the same export/`caseSetSha256`, scoring version, draw count, thresholds, seed/source-fit manifests; unavailable/fallback coverage is retained rather than dropped silently. Actual real comparator package is deferred to checkpoint 3 after A01b freeze.
- A12a: origin roster/schedule resolver interface not yet published; provider uses `EvidenceIndex` origin-aware identity/schedule by default (`include_schedule=False`, optional True for schedule rows) and accepts a callable evidence builder for future resolver integration. Origin/evidence must pass A01a cutoff rules.
- A17a: provider/research export preserves discipline evidence metadata and per-draw verification; missing/unverified required discipline is explicit fallback/unavailable; official Out/Doubtful is the only external zero; nonappearance is never scored as zero. A17a's result-evidence classifier/fixture remains owned by A17a.
- A04a: checkpoint-0 provider signature/fixture is published in shared `fixtures/a03b/` for fallback-contract fixture work. `FixtureReleasedComparatorProvider` cannot claim production authority; gate/coverage failure reasons are explicit; `ComparatorGateError` carries coverage.
- A07–A10/A16b: consume the shared export/cache/views and provider API; use canonical case-keyed exports, score-only/rescoreable views of the same complete lines, alternate scoring rescore regression, `baselineIdentity`/`baselineCoverage`/`baselineGate`, and fail-closed gate with coverage when no eligible production-equivalent comparator exists. Do not select a winner or activate a model from fixture output.
- `__main__.py`/OpenAPI/docs: only the CLI help label changed; coordinator owns any further CLI/README/OpenAPI integration.

### 5.2 Open limitations / blockers

- Actual real-data comparator package/handoff is pending final A01b dataset freeze and available A02a–b evidence; the baseline DB probe is a bounded behavior check only.
- A03a (released score-line export), A12a (origin roster/schedule resolution) and final A01b case/dataset publications were not available in the shared contract directory at the time of writing; interfaces were implemented against the draft contracts and A01a publication.
- Real baseline DB real probe shows legacy calibration only (current `VERSION=quarter-role-closing-6` vs DB `quarter-role-closing-5`), closing model unavailable and partially verified discipline rows; therefore it is classified as historically reconstructable reference with fallback coverage, not strict verified production reference. Reviewing Codex should decide whether to allow historical references in the real comparison gate (default allows labelled historical references; pass `allow_historical_reference=False` to require strict verified references).
- Read-only WAL DB caveat: `ReleasedProductionComparatorProvider(path)` opens `mode=ro`; when the SQLite file lives in a read-only directory/WAL without `-shm`, SQLite may reject opens. Pass an existing `EvidenceIndex`/sqlite connection (probe used `mode=ro&immutable=1`) or run against a restored writable DB copy in integration.
- Pre-existing baseline test failures (not introduced by A03b): `test_ml_components_real` missing copied `implementation/artifacts/part2/...`; `test_form_replay` predeclaration hash mismatch.

## 6. Reproduction commands

```bash
TRACK=/home/aether/Documents/fantasy/fantasy-projections/fantasy_projections/subagent_work/fantasy-projections-track-goal-corrective-a03b-20261221-022627
PY=/home/aether/Documents/fantasy/fantasy-projections/fantasy_projections/.venv/bin/python
cd "$TRACK"
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2 NUMEXPR_NUM_THREADS=2

# Focused A03b tests
"$PY" -m unittest fantasy_projections.test_replay_origin_a03b -v

# Targeted regression suites
"$PY" -m unittest fantasy_projections.test_replay_origin fantasy_projections.test_ml_replay \
  fantasy_projections.test_ml_features fantasy_projections.test_ml_ensemble \
  fantasy_projections.test_ml_components fantasy_projections.test_replay_origin_a03b

# Fixture/package checksums
(cd fantasy_projections/fixtures/a03b && sha256sum -c SHA256SUMS)
(cd ../fantasy-projections-goal-corrective-shared-20261221-022627 && sha256sum -c SHA256SUMS)

# Apply patch to fresh baseline copy
# patch -p1 --forward < "$TRACK/implementation/goal-corrective-a03b-patch-20261221-103624.diff"
```

Temporary files under `/tmp/opencode/a03b*` were removed after verification; no temporary state was left in the track or shared directories.
