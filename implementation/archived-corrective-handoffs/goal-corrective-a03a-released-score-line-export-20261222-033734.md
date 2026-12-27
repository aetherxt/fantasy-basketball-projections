# A03a — Released score-line export — implementation report

- **Assignment:** A03a — Released score-line export (`plan/corrective-audit/released-model-comparator.md`).
- **Track:** `fantasy_projections/subagent_work/fantasy-projections-track-goal-corrective-a03a-20261221-022627` (writes only in this track and `/tmp/opencode/a03a-*`).
- **Frozen baseline (read-only):** `fantasy_projections/subagent_work/fantasy-projections-baseline-goal-corrective-20261221-022627` (`runStamp=20261221-022627`, `frozenAtUtc=2026-12-21T02:26:27.950870+00:00`).
- **Baseline DB:** SHA-256 `28b9d07a1a2c5fe6a1c858c5ba2374b116fd650cbea5a48286b108bc3926a1c7`, size `77225984`, mtime `2026-12-21 10:26:27.700438271 +0800` — verified unchanged before/after all work.
- **Baseline `model.py` SHA-256:** `ef1b976c736509ac9b35c01447e59f2429df45bec36db2f585e7b3c753c5583b`; tracked `model.py` SHA-256 `04a06d1c09508563a2c5dd2e42c26c85674ee6e2cb115c77e2c2c3a3d47a665c`.
- **Generated (UTC):** `2026-12-22T03:37:34Z` (`20261222-033734`).
- **Status:** Implementation, fixture/manifest publication, tests and bounded restored-DB validation complete. No model winner selected or activated; no default/scoring/constraints changed; normal forecast/JSON/snapshot defaults unchanged.

## 1. Deliverables and hashes

| Artifact | SHA-256 | Size / notes |
| --- | --- | --- |
| `implementation/goal-corrective-a03a-patch-20261222-033734.diff` | `cb66dff3ce5fbfc43d31382855990d17433f58d079d997ce3f19fd0680fdda83` | 182,877 bytes; unified diff against frozen baseline; only A03a-owned slice (`model.py`, new test module, new A03a fixture package). |
| `fantasy_projections/model.py` | `04a06d1c09508563a2c5dd2e42c26c85674ee6e2cb115c77e2c2c3a3d47a665c` | 1,551 lines; +636/−15 against baseline. |
| `fantasy_projections/test_released_score_export_a03a.py` (new) | `4edc742c698421ccdbdaa38e82955bded49499e6f078d16b52319e371e8d4ccc` | 1,265 lines; 14 tests. |
| `fantasy_projections/fixtures/a03a/released_score_export_fixture.json` (new) | `d18a9410d2b444b1b1a8ed8d9d7c7743489bdf9717dbc4f51363d5c79fe911b1` | 67,943 bytes; synthetic fixture version `a03a-released-score-export-fixture-1`. |
| `fantasy_projections/fixtures/a03a/export_manifest.json` (new) | `ead1980308bcf81ec8baf39708f63bbad65c6b877ebdbaba72f01c8ba074c75e` | 8,641 bytes; `a03a-comparator-export-manifest-1` handoff manifest for A07–A10/A16b. |
| `fantasy_projections/fixtures/a03a/README.md` / `SHA256SUMS` (new) | `bc694944cdc24bd76fc7ac09f7d1f5b462bc9a3699cc9d590b9c820945f9326e` / `499f8f6715759bf57b34adecbfb904530f804585ee01ca9bf230b0ebdc958cf3` | Package README and checksums (verified `sha256sum -c SHA256SUMS`). |
| `implementation/fixtures/a03a/bounded_tempdb_probe.json` | `694eb3021987748a356c367b06849937b9eb4ba4a0b34764b7dfa97946c20bb8` | 14,889 bytes; bounded restored-baseline-DB probe summary, explicitly not a real comparator package. |
| `implementation/goal-corrective-a03a-fixture-generator-20261222-033734.py` | `d95fce79cf683d877d6a0b60a8b39cb1d6e3d8a98bebffb574908ee085d6b736` | Track-only fixture/manifest generator (excluded from patch). |
| `implementation/goal-corrective-a03a-restored-db-probe-20261222-033734.py` | `9fff8e4db1db80bc8f26cc651af3072c19f474e9eee1616a8431487a4253e42d` | Track-only bounded probe script (excluded from patch). |

Track copies of the four fixture-package files also exist under `implementation/fixtures/a03a/` with identical bytes/hashes.

### Changed/new files in the patch (baseline-relative)

| File | Change |
| --- | --- |
| `fantasy_projections/model.py` | Opt-in `forecast(..., research_export=...)` export; canonical validation; context/discipline metadata; supersedes A03b's provisional `model.py` seam (same wire contract, additive A03a schema). |
| `fantasy_projections/test_released_score_export_a03a.py` | New 14-test acceptance/integration suite. |
| `fantasy_projections/fixtures/a03a/released_score_export_fixture.json` | New synthetic fixture. |
| `fantasy_projections/fixtures/a03a/export_manifest.json` | New versioned handoff manifest for A07–A10/A16b. |
| `fantasy_projections/fixtures/a03a/README.md` | New package notes. |
| `fantasy_projections/fixtures/a03a/SHA256SUMS` | New package checksums. |

No database migration/schema change. No changes to `replay_origin.py`, `ml_replay.py`, `service.py`, `__main__.py`, normal APIs or snapshots.

## 2. What was implemented

### 2.1 `model.py` — private opt-in calibrated line export

- `forecast(..., research_export=False)` remains strictly opt-out. When false/falsy, `_research` is absent and no extra RNG calls or calculations affect normal output; the fixture's normal forecast canonical hash matches the untouched baseline (`9e6fa04a...` below).
- `research_export=True` or a mapping containing `caseId`/`scenarioPrefix` attaches `_research` (keys preserved from A03b's seam plus A03a additive fields):
  - `contractVersion` remains `released-score-lines-1` for A03b provider compatibility; `exportSchemaVersion` is **`a03a-released-score-export-2`** (`exportSchemaRevision: 2`), with `scoreLineContractVersion: released-score-lines-1` and `canonicalScoringLineContractVersion: canonical-scoring-line-1`.
  - `lines`: final calibrated `draws` projected to all 16 `model.COUNTS` integers plus `min` (wire compatibility with A03b's line shape); taken from the exact `draws` list used for `_draws` **after** `calibration.weighted_draws` indices and the `seed + 1` permutation, preserving order. Standalone per-stat `box_lines` is never substituted.
  - `minutes` aligned by draw index and equal to `model.forecast(...)['_minutesDraws']`; `scoreDraws` equal to `_draws`; `scenarioIds` (`<caseId|player|game|date|seed>::draw::{i:04d}`), `seed`, `modelVersion`, `scoringVersion`, `scoringWeights` and `scoringWeightsSha256`.
  - `discipline`: `requiredByScoring`, verified/unverified/missing counts, `allVerified`, `anyMissing`, `status`, `perDraw` (`True`/`False`/`None`, never fabricated), plus `evidencePerDraw` preserving existing source metadata (`disciplineVerified`, `disciplineMissingFields`, `disciplineComplete`, `boxSource`, `source`, `statusSource`, `statusRaw`, `statusDocumented`, `statusCanonical`, `knownFrom`/`_known_from`, `knownUntil`/`_known_until`, `status`, `reason` only when present) and `missingFieldsPerDraw` for `tf`/`ff`.
  - `calibration`: `{status, version, applied, indices}` (unchanged shape; `version` null when not applied).
  - `flags`: `calibrationApplied`, `roleApplied`, `matchupApplied`, `closingApplied`, `jointApplied`, `historicalWeight`, `statsArm`, `statsArmDiffersFromScoreArm`, plus A03a `canonicalValidationApplied`, `canonicalValidationValid`, `canonicalValidatorVersion`, `lineEvidenceComplete`, `lineEvidenceStatus`, `disciplineRequiredByScoring`, `disciplineEvidenceStatus`, `exportSchemaVersion`.
  - `context`: applied/available report for calibration (status/version/configured/available/source/artifact key/cutoff/availableAt/legacy/strictProspective/lead metadata), role (applied/available/version/hmmVersion/startModel/expected/predictive minutes), matchup (applied/available/pace/defense/sample/through), closing (applied/available/version/reason/probability), joint (applied/enabled/mode/reason/countStats/channels), `historicalWeight`, `statsArm`, `forecastBasis`.
  - `missingCountsPerDraw`, `lineEvidenceComplete`, `lineEvidenceStatus` and `lineValidation`.
- **A16a canonical validation:** `_canonical_research_line_validation` lazily imports `fantasy_projections.scoring_line` only when research export is requested (normal path never imports it; verified in subprocess). It validates each exported line's 16 counts with `validate_scoring_line(require_complete=True)`, validates the aligned minutes array/value with `validate_minutes_array`/`validate_minutes_value`, rescores each line with `score_scoring_line` (including minute-dependent rules) against `scoreDraws`, and validates the whole exported box with `resolve_box_arrays` + `score_box_arrays`. Results record `validator`, `validatorContractVersion: canonical-scoring-line-1`, `available`, `valid`, `status`, `requiresMinutes`, `errors`, `perDrawErrors`, `validDrawCount`, `invalidDrawCount`, `missingCountFields`, `wholeLineRescoreMaxAbsDiff`, `wholeLineRescoreExact`. Missing/invalid counts or minutes are explicit per-draw errors; exported raw lines/scores are never altered or fabricated. If A16a's module is absent the export marks `validator_unavailable` rather than silently claiming validation.
- **Status-zero/unavailable:** Official Out/Doubtful returns normal external zero forecast with empty `lines`/`minutes`/`scoreDraws`/`scenarioIds`, `drawCount=0`, `externalZeroOverride=True`, `statusOverride`, deterministic reported seed, versions and `not_applicable` validation/evidence status; no played-game line is invented. Zero-history/unavailable returns empty research lines, `externalZeroOverride=False`, `unavailableReason=NO_PLAYED_HISTORY`, seed/versions/context. Both preserve normal forecast response when `research_export` is off.
- **No duplicate projection run:** export only reads the existing `draws`/`raw_fpts`/`minutes_draws`; no additional simulation/RNG invocation. `statsArm`/`statsArmDiffersFromScoreArm` records when the separate `box_lines` arm differs and exported lines remain the scored arm.

### 2.2 Ownership / reconciliation with A03b and A16a

- **A03b-owned and untouched in our patch:** `replay_origin.py` production adapter/provider/export/views/cache (`ReleasedProductionComparatorProvider`, `production_forecast(..., research_export=...)` pass-through, `build_comparator_export`, `build_comparator_views`, `ComparatorExportCache`, gate/provenance classification), `ml_replay.py` baseline integration, `__main__.py`, `fixtures/a03b/*`. Our tests and restored-DB probe exercise the A03b provider consuming the A03a export; its provider tests (26) still pass unchanged with our `model.py` (verified 40 tests combined with our 14).
- **A03a owns the `model.py` export seam:** A03b implemented `research_export` provisionally in `model.py` as a guarded dependency; this patch adopts the same seam/parameter/wire keys and supersedes those hunks with the canonical-validation/context/discipline improvements. A03b's provider compatibility is preserved (`contractVersion: released-score-lines-1`, `lines` shape with 16 counts + `min`, `minutes`, `scoreDraws`, `calibration` exact 4 keys, `flags`, `discipline` existing keys). The additive `exportSchemaVersion: a03a-released-score-export-2` must be required by new consumers; any pre-A03a cached exports lack canonical validation metadata and should not be treated as A03a-valid (baseline has no persisted comparator exports).
- **A16a dependency:** `fantasy_projections/scoring_line.py` (A16a) must be present at runtime when `research_export` is enabled; it is imported lazily only then. A03a does not modify `scoring_line.py`.
- **A03b provider residual gap (documented, not modified):** `replay_origin._normalize_pe_complete_fields`/`rescore_complete_lines` do not enforce the A16a two-point inequality `FGM-3PM <= FGA-3PA` or the 60-minute cap, and the provider does not consult `research.lineValidation.valid`. A03a's model export records these invalidities in `lineValidation`, `lineEvidenceStatus` and copied/provider `flags.canonicalValidationValid=False`; missing counts and missing discipline are handled by the provider as unavailable/fallback. Owner A03b (or integration) should optionally delegate provider validation to `scoring_line.resolve_box_arrays`/`score_box_arrays` so canonical-invalid non-missing lines also fail provider coverage. This is explicitly A03b-owned and not duplicated here.

## 3. Before/after reproduction

On the fixed synthetic pregame fixture (`forecastFixture` in the A03a fixture), using pinned Python/thread env:

| Path | Result |
| --- | --- |
| Baseline `model.py` normal `forecast(...)` (no research option), canonical JSON SHA-256 | `9e6fa04adc69891cf48b08515694e8a008c791e1f436668857f9fc53a90a62a4` |
| A03a `model.py` normal `forecast(...)` (off), canonical JSON SHA-256 | **`9e6fa04adc69891cf48b08515694e8a008c791e1f436668857f9fc53a90a62a4`** (byte-identical) |
| A03a `forecast(..., research_export=True)` without `_research`, canonical JSON SHA-256 | **`9e6fa04adc69891cf48b08515694e8a008c791e1f436668857f9fc53a90a62a4`** |
| A03a `_research` payload canonical JSON SHA-256 | `70a97dbbccdc71e5e5a13f2981ee9daf1afa0722a7cfe2135625080fccba3cc7` |
| Normal forecast output | published score/minute summaries, draws (`_draws`/`_minutesDraws`), probabilities (`thresholdStats`), version fields, `reasonCodes`, availability, sample/closing/joint/matchup/role metadata unchanged; `_research` absent when off, and `scoreDraws == _draws`, `minutes == _minutesDraws` when on. |
| A03a fixture rescore | Every exported line under primary/alternate/minute configs reproduced paired expected scores exactly (`maxAbsDiff=0.0`; primary == `scoreDraws`). |

Before/after command used for the baseline hash (results recorded above):

```bash
cd <baseline>   # read-only; PYTHONDONTWRITEBYTECODE=1
OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2 NUMEXPR_NUM_THREADS=2 \
  /home/aether/Documents/fantasy/fantasy-projections/fantasy_projections/.venv/bin/python - <<'PY'
import json, hashlib
from datetime import date
from fantasy_projections import model
f=json.load(open('<track>/fantasy_projections/fixtures/a03a/released_score_export_fixture.json'))
fx=f['forecastFixture']; w=f['scoringConfigs']['primary']['weights']
profile=model.make_profile(fx['rows'],'DEN',date(2026,12,10))
normal=model.forecast(fx['player'],fx['game'],fx['rows'],w,fx['injury'],n=16,
                      profile=profile,calibration=fx['calibration'],seed=4242)
print(hashlib.sha256(json.dumps(normal,sort_keys=True,separators=(',',':'),
                                 allow_nan=False).encode()).hexdigest())
PY
# -> 9e6fa04adc69891cf48b08515694e8a008c791e1f436668857f9fc53a90a62a4
```

## 4. Versioned comparator export/manifest for A07–A10

- **Fixture package (in patch):** `fantasy_projections/fixtures/a03a/released_score_export_fixture.json`
  (`fixtureVersion=a03a-released-score-export-fixture-1`, explicitly `syntheticOnly/notRealEvidence/syntheticRecordsOnly`). Contains contract/required fields/flags/context sections, canonical primary/alternate/minute scoring configs (copied from A16a shared fixture), fixed synthetic pregame inputs and full `researchExport` payload, normal/researched parity hashes, scenario IDs, validation summary and exact primary/alternate/minute rescore expectations (all `maxAbsDiff=0.0`; primary equals `scoreDraws`).
- **Handoff manifest (in patch):** `fantasy_projections/fixtures/a03a/export_manifest.json` (`a03a-comparator-export-manifest-1`) pins:
  - A03a/A03b contract versions, required consumer schema (`a03a-released-score-export-2`), canonical validator version, required validation fields, score-only/rescoreable view requirements, alternate-rescore requirement, coverage/configuration policies and prohibited behaviors.
  - Fixture SHA-256 and pinned shared dependency hashes: A16a canonical fixture `4a8d93806a9e5cdf6e14ec7012858e946f8363afaa0ac308dbcf7361a73c2ad8`, A03b provider signature `2cdc37a0101098cd9542fb04204aded3b37d24e8271a3214a622a1de15227a66`, A03b provider fixture `ada4f0aa7be521baaaa257d47ca963e3c24f6b1e21accb808015b76a32c56b80`.
  - `boundedValidation.realComparatorPackageStatus = "blocked"` with exact blockers (section 6).
- **Consumer flow:** A07–A10 continue using A03b `ReleasedProductionComparatorProvider` → `build_comparator_export` → `build_comparator_views`/`ComparatorExportCache`. Each exporting provider output/entry carries our flags/metadata via A03b's pass-through (`entry.flags.exportSchemaVersion`, `entry.flags.canonicalValidationApplied`, `entry.flags.canonicalValidationValid`, `entry.flags.lineEvidenceStatus`, `entry.lineEvidence`); score-only and rescoreable views retain identical case sets/scores/draw counts/coverage/seed manifests and alternate rescoring. Consumers should require `exportSchemaVersion == "a03a-released-score-export-2"`, `canonicalValidationApplied=True` and `canonicalValidationValid=True` for usable/fallback complete lines. The manifest lives in the track/package because shared is read-only for this track; coordinator may copy the package to shared `fixtures/a03a/` and update shared checksums.

## 5. Tests, verification and bounded real-DB checks

All commands use pinned venv `/home/aether/Documents/fantasy/fantasy-projections/fantasy_projections/.venv/bin/python` and `OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2 NUMEXPR_NUM_THREADS=2`.

### 5.1 Test suites

| Suite | Result |
| --- | --- |
| `-m unittest fantasy_projections.test_released_score_export_a03a -v` (integrated env) | **14 tests OK** — fixture contract/checksums/parity/rescore; opt-in parity/no RNG/no schema leak; subprocess lazy-import isolation; calibration resampling/duplicates/ties order + minutes; exact canonical rescore primary/alternate/minute with negative/fractional/bonuses/ties; structured/empirical mixtures; standalone stats arm differing from score arm; count-stat scored arm vs box arm; joint arm; discipline evidence preserved/missing/false mixed; missing counts explicit; canonical-invalid two-point line explicit; role/matchup/closing/calibration applied+available context; Out/Doubtful, unavailable/zero history, sparse, traded; production provider export/views/alternate rescore/A03b replay adapter; discipline fallback; missing-count provider unavailable; date corrections; normal JSON entry points no research arrays; fixture publication. |
| `-m unittest fantasy_projections.test_replay_origin_a03b` (A03b tests with A03a model) | **26 tests OK** (unchanged A03b provider/export/gate/replay expectations). |
| Combined targeted (`test_released_score_export_a03a` + `test_replay_origin_a03b`) on fresh patch-applied check copy | **40 tests OK**. |
| Full suite (20 modules present in integrated check copy) | **529 tests run: 527 OK; 1 failure + 1 error**, both reproduced identically on untouched baseline: `test_ml_components_real.RealComponentsIntegrationTests` (missing copied baseline `implementation/artifacts/part2/...`) and `test_form_replay.ReplayRunnerTest.test_run_replay_short_circuits_unavailable_holdout_without_fitting` (predeclaration sidecar hash mismatch because baseline omits the predeclaration file). No A03a/default-forecast regression. |
| `py_compile` on `model.py`, test module, fixture generator, probe script | **PY_COMPILE_OK**. |
| Fixture/package checksum check (`sha256sum -c SHA256SUMS` in `fantasy_projections/fixtures/a03a`) | All three files OK. |
| Fresh apply check in `/tmp/opencode/a03a-apply-check` | Applied A01a patch → A03a patch → copy A16a `scoring_line.py` → A03b patch minus `fantasy_projections/model.py` (`patch -p1 --forward`); no rejects; checksums verified; 40 targeted tests OK; full suite 529 tests as above. |
| Baseline DB check after all probes | `data/player-projections.sqlite3` SHA-256 still `28b9d07a1a2c5fe6a1c858c5ba2374b116fd650cbea5a48286b108bc3926a1c7`, size `77225984`, mtime unchanged; baseline/track data symlinks untouched; no writes outside track + `/tmp/opencode/a03a-*`; temp directories removed after verification. |

### 5.2 Bounded restored-baseline-DB probe (read-only copy, tmp cleaned)

Command:

```bash
cd /tmp/opencode/a03a-integration   # integrated baseline+A01a+A03b+A16a scoring_line+A03a model
PYTHONPATH=/tmp/opencode/a03a-integration OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 \
MKL_NUM_THREADS=2 NUMEXPR_NUM_THREADS=2 \
  /home/aether/Documents/fantasy/fantasy-projections/fantasy_projections/.venv/bin/python \
  <track>/implementation/goal-corrective-a03a-restored-db-probe-20261222-033734.py
```

The script copies the frozen baseline DB to a temporary file under `/tmp/opencode/a03a-probe-*`, opens the copy read-only (`mode=ro&immutable=1`), and writes the summary to `implementation/fixtures/a03a/bounded_tempdb_probe.json` (SHA-256 `694eb302...`). Results:

- Case: `caseId=2026-12-17T18:00:00+00:00|2026-12-17|2544|0022600382`, player `2544`, game `0022600382`, origin `2026-12-17T18:00:00+00:00`, target `2026-12-17`, league `1411448359499075584`, season `2027`, origin snapshot scoring `37f110a6426b573b`, seed `20261217`, 16 draws.
- Provider validation valid; `forecastBasis=assumes_playing`; classification **`historically_reconstructable_reference`** (`productionEquivalent=true`, `verifiedProduction=false`, `historicalReference=true`) with approximation labels including `HISTORICAL_RELEASED_ARTIFACT_REFERENCE`, `HISTORICAL_ARTIFACT_MODEL_VERSION_MISMATCH:quarter-role-closing-5`, `LEGACY_UNVERSIONED_ARTIFACT`, `ARTIFACT_AVAILABILITY_UNKNOWN`, `RETROSPECTIVE_ARTIFACT_NOT_STRICT_PROSPECTIVE`, `UNCALIBRATED_FALLBACK_MISSING_ARTIFACT`, legacy blank-knownFrom/availability labels and `RETROSPECTIVE_PREFIX_FIT`.
- Applied context: calibration true (legacy artifact `validation:37f110a6426b573b:quarter-role-closing-5`), role true, matchup true, closing false (closing artifact/model unavailable), joint false, historicalBlendWeight 0. Available: scoring true (origin snapshot), calibration/historical artifact true, roleHMM true, rolePriors true, closingModel false, teamHistory true; appearance rows 42,546 with origin cutoff filtering; injury archive unavailable.
- Coverage: **`fallback`**, reason `DISCIPLINE_PARTIALLY_VERIFIED` (discipline verified 11 / unverified 5 / missing 0 of 16), `rescoringAvailable=true`; flags `canonicalValidationApplied=true`, `canonicalValidationValid=true`, `lineEvidenceComplete=true`, `lineEvidenceStatus=complete`, `exportSchemaVersion=a03a-released-score-export-2`; rescore verification exact `maxAbsDiff=0.0`. Alternate/minute rescore of same 16 lines via A16a `scoring_line` succeeded (hashes recorded in probe summary; primary matches `scoreDraws`).
- In-memory comparator export (1 complete/fallback case + official Out override + missing-player unavailable) valid: checksum `b222de4ac0266d189976977e9471542bfb9397385e37c8219607f90dcef09ade`, cacheKey `3b4875371c5921d6df953988ad1ea298b8ec755f9256a44645eb52c849ca2e8c`, coverage `{fallback:1, usable:1, unavailable:1}`, views `scoreOnly`/`rescoreable` identical case sets; **not published to disk** (no real package fabricated).
- Official Out override: `official_status_zero`, all 16 `scoreDraws=0.0`, `externalZeroOverride=true`, `lineDrawCount=0`, no lines; missing player: `unavailable`, `scoreDraws=null`, reason `NO_PLAYED_HISTORY`.
- Actual replay adapter: `ml_replay._baseline_predict(provider, case, 16, 20261217, weights)` rescored from complete lines with minutes and matched `rescore_provider_output`; `providerKind=production`.
- Normal public JSON entry points on existing restored snapshot (`issued 2026-12-17T10:27:02+00:00`, 485 forecast players, compressed snapshot 3,493,780 bytes / SHA-256 `4fbc98...`): `service.player_view` (31,930 bytes) and `service.roster_view` (584,605 bytes) contain no `_research`, `boxScoreDraws` or `scoreDraws` keys, no private keys on public games; snapshot bytes/size unchanged.
- Saved pre-tip distribution check: baseline snapshots contain saved `_draws` only under model versions `quarter-ensemble-1`, `quarter-conditional-1..4` and `quarter-role-closing-5`; **0 rows match current model VERSION `quarter-role-closing-6` + current scoring**, so no exact saved pre-tip distribution comparison exists. Probe is a historical reconstruction only (`NO_MATCHING_SAVED_PRETIP_DISTRIBUTIONS`).
- Baseline DB SHA-256 before/after probe identical `28b9d07a...`; baseline mtime unchanged.

## 6. Blockers and limitations

- **Real comparator package blocked (not fabricated):**
  1. A01b final dataset/case freeze is not published; the real canonical case set/`caseSetSha256` and split manifest are unavailable.
  2. A02a–A02b evidence/fit outputs are not published; real released-comparator provenance cannot be frozen.
  3. The frozen baseline DB only yields a `historically_reconstructable_reference` with legacy model-version-mismatched calibration (`quarter-role-closing-5` vs current `quarter-role-closing-6`), no usable closing evidence/model, no dated injury archive and partially verified discipline rows; it is not a verified production reference and requires explicit historical-reference allowance with fallback/approximation labels.
  4. No saved pre-tip distributions match current model VERSION/scoring (see probe), so saved-distribution comparison is unavailable.
  5. Offline `service.refresh` on the restored DB cannot run because the frozen baseline workspace lacks saved Sleeper league/roster files (`sources.saved_inputs` raises `No saved settings for this Sleeper league`); normal JSON entry points were exercised via the existing restored snapshot (`service.player_view`/`roster_view`) and normal `production_forecast` path instead.
- **A03b provider residual canonical-validation gap:** provider `_normalize_pe_complete_fields`/`rescore_complete_lines` misses A16a two-point inequality/minutes cap and does not honor `research.lineValidation.valid`; A03a export flags canonical-invalid lines via `lineValidation`/`flags.canonicalValidationValid=false`, while missing counts and missing discipline still become provider unavailable/fallback. A03b/integration may delegate provider validation to A16a `scoring_line`.
- **Cross-patch integration observation:** applying the full A16a patch after A01a with GNU `patch -p1` produced rejects in `ml_replay.py` (2 hunks) and later `ml_components.py`/`ml_components_real.py` (1 hunk each) because A16a was generated against baseline and overlaps A01a's edits; this is outside A03a scope. A03a integration testing therefore applied A01a + A03a + A03b-without-model + A16a's `scoring_line.py` copy, and the coordinator must reconcile A01a/A16a overlaps as planned. A16a's canonical validator fixture/tests remain A16a-owned.
- **Scope limitations:** fixture tests are synthetic contract tests only (never evidence/performance); no model winner selection, activation, scoring/constraint change, merge, or real release-gate pass.

## 7. Apply / integration instructions

Patch files: `fantasy_projections/model.py`, `fantasy_projections/test_released_score_export_a03a.py`, `fantasy_projections/fixtures/a03a/{released_score_export_fixture.json,export_manifest.json,README.md,SHA256SUMS}`.

Recommended baseline-based apply order:

1. Apply A01a patch (shared cutoff/artifact primitives).
2. Apply A16a patch (including `fantasy_projections/scoring_line.py`; coordinator resolves A16a/A01a overlaps in `ml_replay.py`/`ml_components*.py`). At minimum `scoring_line.py` must be present for research export.
3. Apply A03a patch: `patch -p1 --forward < implementation/goal-corrective-a03a-patch-20261222-033734.diff` (or `git apply`). This applies cleanly to baseline (verified in fresh copy after A01a).
4. Apply A03b patch **excluding its `fantasy_projections/model.py` hunk** because A03a's `model.py` adopts and supersedes A03b's provisional seam; all A03b `replay_origin.py`/`ml_replay.py`/`__main__.py`/fixture tests remain required. In the verified check we filtered the `diff --git a/fantasy_projections/model.py` section out of the A03b diff and applied the rest with `patch -p1 --forward`; equivalent to applying A03b first and then replacing `fantasy_projections/model.py` with A03a's version (A03b tests pass unchanged on A03a's model.py). If applying A03b first, use a clean model.py copy from this track rather than a textual patch merge.
5. Verify checksums and tests:
   ```bash
   (cd fantasy_projections/fixtures/a03a && sha256sum -c SHA256SUMS)
   export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2 NUMEXPR_NUM_THREADS=2
   PY=/home/aether/Documents/fantasy/fantasy-projections/fantasy_projections/.venv/bin/python
   "$PY" -m unittest fantasy_projections.test_released_score_export_a03a fantasy_projections.test_replay_origin_a03b
   # full suite: same module list as report section 5.1
   ```

A03a does not modify `replay_origin.py`; `production_forecast(..., research_export=...)` pass-through, provider API, case-keyed export, score-only/rescoreable views, cache and gate remain A03b-owned. Consumers A07–A10/A16b should require `exportSchemaVersion == "a03a-released-score-export-2"` and canonical validation flags, use the A03b views/cache, and treat the packaged fixture/manifest as synthetic-only; the real comparator package remains blocked until A01b/A02 evidence is available.

All temporary work under `/tmp/opencode/a03a-*` (integration/apply-check/patch-work/probe/pycache/logs) was removed after verification; baseline/main/other tracks/shared/plan were not modified.
