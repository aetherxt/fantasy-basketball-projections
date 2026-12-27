# Released-model comparator diagnostic on the canonical 1,268-case task7 cohort

**Date (UTC):** 2026-12-27  
**Status:** complete; diagnostic only. **Not release-gate, activation or model-selection evidence.** Default forecast/model selection unchanged; main SQLite DB unchanged.  
**Evidence kind:** `real_released_provider_diagnostic`.

## 1. Result in one paragraph

The A03b `ReleasedProductionComparatorProvider` (`a03b-released-comparator-1`, production
provider path) was run over the canonical 1,268-case task7 development cohort (7 ISO week
blocks, 14 origin/target pairs, 320 draws per case, case seeds, canonical primary weights
`37f110a6426b573b`) using the read-only main DB. All 1,268 cases produced full complete-line
outputs and passed canonical validation. **Every case is classified
`non_authoritative_uncalibrated_diagnostic`**: all stored calibration artifacts have
`fitCutoff=2026-12-15`, after every cohort origin, so neither current nor historical
calibration is eligible at any origin. No origin snapshots or schedule revisions exist for
the cohort origins. The provider class advertises `authoritative=true` /
`productionEquivalent=true` by contract, but the frozen historical configuration does
**not** qualify as a verified production reference and the gate fails closed
(`productionComparatorAvailable=false`). No recent-empirical baseline was substituted under
the released-model name. A separately labelled team-context sensitivity export is also
provided; it is not merged into the primary export.

## 2. Deliverables and hashes

Primary package: `data/eval/20261227/released-comparator/`

| File | Bytes | SHA-256 |
| --- | ---: | --- |
| `comparator_manifest.json` | 418,039 | `cad0d440b091511ac15cb64adfe21bb39c5674d23b49f0d34377cd2ed1d28bf5` |
| `comparator_arrays.npz` | 4,492,238 | `0ca093cc13556569589be23fdd9a2090fa9cc2ae470a51a0cae830509ba8a304` |
| `cases.jsonl.gz` | 379,915 | `13b42b38c9a28f3f5d877cac75f417839214115d2d8c78009a47bdede1748f0f` |
| `summary_metrics.json` | 6,710 | `8d91be61682da918b25a585a705e8918d996b7f0c8ab2efdadfc8e6ab9c9048c` |
| `provider_describe.json` | 981 | `cf2cd60e69655f1b092d2f34b9c26c8c5d2a4ff9420e82a7e22cc900a19da29d` |
| `provider_source_fit_manifest.json` | 4,001 | `ea4289b6de3654d6683eb07f586e5e749913f3a95f175f3a2909124680846629` |
| `progress.json` | 22,374 | `5653b1b16aa603c7502e5eca36246026579e64070d09d415c224f1625bd267b3` |
| `SHA256SUMS` | 616 | covers all checksummed files including the manifest |

- Manifest canonical checksum (excluding `manifestChecksum`):
  `9684fb74b34fd94aec0c003db55eb3399cafb43f6167b79dffb192dcece49150`.
- `sourceFitManifestSha256` (A03b export identity over provider descriptor + source-fit
  manifest): `f0750850fa4940898fa26cdf07b9df8e14afaae975c5d2f97955f1f09de194aa`.
- Provider source-fit manifest canonical SHA-256:
  `d2b94e471911162adbdaebf74e803cb09d08246a22280c1fbbbac7892fc81d4e`.
- A03b-style export cache key:
  `ef30318cdf54e3779c7bdc2a73fed0b3564c0837bc8ed6185594a657a59d7527`.
- `caseSetSha256`: `ec09d3013eef713a9bb9b760449d9152a13c2b95238cfc8127574c65146ee64a`.
- `caseOriginSha256`: `ecdfe44c312fcdc03adefcb0349e11000f0a3080295ecee82e5f7fb37a8a2b73`.
- `seedManifestSha256`: `71007c4ce44a0588d934fd6ae8d4a7ffca496fc620d7f6013a081134a3184a0e`.
- Task7 cases source SHA-256:
  `9389b27323568365dadd6c806c964bab6a68a004a00eebd61f35c3447208170e`.
- Read-only main DB SHA-256 before and after:
  `3b8ae1819d50515bc90b14da9da36d4eda9c64871c50eab850010fc5bb916693`
  (unchanged). DB opened with `mode=ro&immutable=1` and `PRAGMA query_only=ON`.
- `run.log`, `sensitivity-team-context.log` and `staging/` are auxiliary recovery/audit
  files and are not part of the checksummed final export. `staging/` contains the 14
  per-origin intermediate group files from the final run.

Script: `implementation/scripts/eval_released_comparator_1268.py`  
Report: `implementation/evaluation-run-20261227/released-comparator-report.md`

## 3. Exact commands and timings

Run from `/home/aether/Documents/fantasy/fantasy-projections` with the pinned interpreter
`fantasy_projections/.venv/bin/python`:

```bash
export PYTHONDONTWRITEBYTECODE=1
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2 NUMEXPR_NUM_THREADS=2

# Primary comparator diagnostic (1,268 cases x 320 draws)
fantasy_projections/.venv/bin/python \
  implementation/scripts/eval_released_comparator_1268.py \
  > data/eval/20261227/released-comparator/run.log 2>&1

# Separately labelled team-context sensitivity (NOT merged)
fantasy_projections/.venv/bin/python \
  implementation/scripts/eval_released_comparator_1268.py \
  --team-source data/eval/20261227/v2-diagnostic-full/cases.jsonl.gz \
  --case-identity-policy task7_plus_team_source_post_origin_sensitivity \
  --output-dir data/eval/20261227/released-comparator/sensitivity-team-context \
  > data/eval/20261227/released-comparator/sensitivity-team-context.log 2>&1
```

- Final primary run: started `2026-12-27T11:39:23Z`, finished `2026-12-27T11:41:58Z`,
  **155.011 s** wall clock with 4 workers, 8.18 cases/s overall. Per-origin group
  wall times were 28.3-36.3 s (fresh read-only `EvidenceIndex` + per-origin prefix evidence
  per worker; predictions are deterministic with the case seed).
- Sensitivity run: **218.824 s**, 4 workers. The longer time reflects loading the
  127,638-case team source and the different provider context.
- An exploratory 70-case smoke run was used to verify the script and was removed from the
  final package. It is superseded by the full run.
- No failures, no unavailable cases, no retries.

## 4. Cohort and case-identity verification

- 1,268 cases, **1,268 unique canonical case IDs**, 1,268 distinct outcomes, 435 players.
- **7 ISO week blocks:** 2026-W43=163, W44=253, W45=152, W46=200, W47=200, W48=200,
  W49=100.
- **14 origin/target pairs**, targets 2026-10-20 through 2026-11-30; folds 5=263 and
  6=1,005; every case `status=usable`, `playedVerified=true`, `overrideApplied=false`.
- Canonical caseId equals `origin|targetDate|playerId|gameId` for every row; all 1,268
  case seeds are unique and present; primary arrays `rowSeed` match the task7 case seeds
  exactly; 320 draws for every row.
- Case order in `comparator_manifest.json.caseSet`, `comparator_arrays.npz` and
  `cases.jsonl.gz` is lexicographic canonical `caseId`, matching the A03b export context.
  Each per-case metadata record carries `task7RowIndex` for mapping back to the original
  task7 order.

## 5. Provider configuration and frozen provenance

`ReleasedProductionComparatorProvider` over an `EvidenceIndex` on the read-only main DB:

- `policy=strict`, `scoring_mode=origin_snapshot`,
  `calibration_mode=artifact_then_uncalibrated`, `historical_reference=true`,
  `fit_models=true`, `artifacts_only=false`, `allow_legacy=true`,
  `fit_mode=retrospective_prefix_fit`.
- `include_schedule=false` (schedule revisions absent), `include_calibration=true`,
  `include_role/closing/context/team/role_events/injuries=true`.
- Resolved model version: **`quarter-role-closing-6`**; scoring version
  **`37f110a6426b573b`**; alternate scoring version **`4effbd2a355f2e82`**.
- Source counts: 112,556 appearance records, 3,224 team-game records, 10 snapshots,
  6 artifact records. Source fingerprint
  `0d2ad5d501d7d1527538ad08f0746ad7d82c847fdc403401b01cfbe5d9fa0c3d`.
- Provider flags: `providerId=released_production_comparator`,
  `providerVersion=a03b-released-comparator-1`, `providerKind=production`,
  `authoritative=true`, `productionEquivalent=true` at the provider-class level.
  **Per-case configuration classification is non-authoritative for all 1,268 cases**;
  `verifiedProductionReference=false`; `qualifiedAsVerifiedProductionReference=false`;
  `productionComparatorAvailable=false`.

### Classification and historical calibration selection

Historical calibration selection is recorded per origin/target in the manifest. All four
stored calibration artifacts fail eligibility at every cohort origin:

| Artifact | Version | fitCutoff | eligibility reason |
| --- | --- | --- | --- |
| `validation:37f110a6426b573b:quarter-conditional-2` | quarter-conditional-2 | 2026-12-15 | `ARTIFACT_FIT_CUTOFF_NOT_BEFORE_ORIGIN` |
| `validation:37f110a6426b573b:quarter-conditional-3` | quarter-conditional-3 | 2026-12-15 | `ARTIFACT_FIT_CUTOFF_NOT_BEFORE_ORIGIN` |
| `validation:37f110a6426b573b:quarter-conditional-4` | quarter-conditional-4 | 2026-12-15 | `ARTIFACT_FIT_CUTOFF_NOT_BEFORE_ORIGIN` |
| `validation:37f110a6426b573b:quarter-role-closing-5` | quarter-role-closing-5 | 2026-12-15 | `ARTIFACT_FIT_CUTOFF_NOT_BEFORE_ORIGIN` |

All artifacts are legacy (`availableAt=null`, `strictProspectiveFlag=false`) and do not
match the current released model version `quarter-role-closing-6`. Historical selection
returned `NO_ELIGIBLE_HISTORICAL_CALIBRATION_ARTIFACT` at every origin, so classification
did not change to `historically_reconstructable_reference`.

## 6. Coverage and applied configuration

| Coverage | Cases |
| --- | ---: |
| usable | 3 |
| fallback | 1,265 |
| unavailable | 0 |
| excluded | 0 |
| external zero override | 0 |

Fallback reasons: `DISCIPLINE_PARTIALLY_VERIFIED=1,251`,
`GAME_TOTALS_FALLBACK=14`. All 1,268 rows have 320 complete line draws and
`rescoringAvailable=true`.

Applied configuration counts across the cohort:

| Context | Applied |
| --- | ---: |
| role model | 1,268 |
| calibration | 0 |
| matchup | 0 |
| closing | 0 |
| joint | 0 |
| historical blend weight | 0.0 |

- **Calibration:** 0/1,268 applied; reasons `UNCALIBRATED_FALLBACK`,
  `NO_ELIGIBLE_RELEASED_CALIBRATION`; flags include `UNCALIBRATED_FALLBACK_MISSING_ARTIFACT`.
- **Scoring:** no origin snapshots exist for the Oct-Nov 2026 origins (saved snapshots
  start 2026-12-16). The provider used the requested canonical weights with
  `NO_ORIGIN_SNAPSHOT_FALLBACK_LEAGUE_WEIGHTS`, not an origin snapshot.
- **Identity/matchup:** origin roster snapshot is unavailable (`ROSTER_AT_ORIGIN_UNAVAILABLE`);
  the canonical task7 case record has no team/opponent/homeAway. No values were
  synthesized in the primary run. Matchup context therefore remained unavailable
  (0/1,268).
- **Schedule:** schedule revisions are absent (0 rows in the main DB); the provider ran
  with `include_schedule=false`. Any legacy saved-schedule use is labelled as a
  post-origin approximation.
- **Discipline:** scoring requires `tf`/`ff`; 1,251 cases have partially verified
  discipline, 17 fully verified. This is the source of the fallback coverage.
- **Stats arm:** `shared_scored_draws` for all 1,268 cases; standalone stats arm differs
  from score arm for 0. Exported lines are the scored arm.
- **Canonical validation:** `canonicalValidationValid=true` and export schema
  `a03a-released-score-export-2` for all 1,268 cases.

## 7. Validation (performed on the persisted export)

- **Case IDs/seeds/draw count:** 1,268 cases in manifest `caseSet`; arrays and
  `cases.jsonl.gz` have the same order; 1,268 unique seeds matching task7; 320 draws per
  row; all 1,268 have complete lines.
- **Complete-line physical identities:** all 1,268 complete-line rows validated with
  A16a `scoring_line.resolve_box_arrays(... require_complete=True)`; counts, points
  identities, shooting identities (including `FGM-3PM <= FGA-3PA`), derived identities
  and aligned validated minutes all pass.
- **Primary rescoring:** same complete lines + aligned minutes rescored under
  `PRIMARY_WEIGHTS` reproduce the exported primary `scoreDraws` for **1,268/1,268** rows
  with max absolute difference **0.0**.
- **Alternate rescoring:** the same complete lines + aligned minutes rescored under
  `ALT_WEIGHTS` (`4effbd2a355f2e82`) match `alternateScoreDraws` for
  **1,268/1,268** rows with max absolute difference **0.0**. Score-only and rescoreable
  views share the same underlying lines; alternate scores are stored in the same
  `comparator_arrays.npz`.
- **Provider output validation:** `validate_provider_output` passed for all 1,268
  outputs; every provider stored primary score draw matched the independently rescored
  primary scores.
- **No fabricated boxes:** 0 external-zero/Out-Doubtful override rows and 0 unavailable
  rows in this cohort. The canonical task7 cases carry no official Out/Doubtful status
  override; no boxes were invented. Official zero handling remains enforced by the
  provider for cases that do carry that contract (not exercised here).
- **Actuals and metric code:** final primary actuals were reconstructed from main-DB
  `appearances` rows and the metric code reproduced the stored task7 candidate
  evaluation means exactly (all scalar and per-threshold differences `0.0`, within
  `1e-12`): task7 candidate `CRPS=3.2680320490407353`, `coverage50=0.4597791798107354`,
  `coverage80=0.7452681388012723`, `strictBeatBrier=0.10913128103743759`.
- **DB integrity:** main DB SHA-256 unchanged before/after; no DB writes.

## 8. Summary metrics — primary released comparator (diagnostic)

Weighted over all 1,268 scored cases (case weights sum 422.66666666666663; all task7
case weights are 1/3). Metrics are diagnostic only.

| Metric | Value |
| --- | ---: |
| CRPS | 3.266629485795231 |
| coverage50 | 0.3832807570977983 |
| coverage80 | 0.6600946372239888 |
| threshold Brier @ 10.6 | 0.17491311828420744 |
| threshold Brier @ 16.5 | 0.11077286296086357 |
| threshold Brier @ 19.95 | 0.08407705601833595 |
| threshold Brier @ 22.35 | 0.06328520862085962 |
| strictBeatBrier (mean threshold Brier) | 0.10826206147106815 |
| medianMae | 4.51100157728714 |
| width50 | 5.973353706624701 |
| width80 | 11.332172712933932 |

By coverage: fallback (1,265) CRPS 3.2621241851686578, coverage50 0.3841897233201646,
coverage80 0.6600790513834133; usable (3) CRPS 5.166364583333333, coverage50 0.0,
coverage80 0.6666666666666666.

Context only (stored task7 evaluation, not recomputed into this comparator and not a
paired comparison): task7 candidate `independent_heads__combined` means
CRPS=3.2680320490407353, coverage50=0.4597791798107354, coverage80=0.7452681388012723,
strictBeatBrier=0.10913128103743759; recent-empirical diagnostic reference means
CRPS=3.381063616731622, coverage50=0.4408517350157819, coverage80=0.7318611987381815,
strictBeatBrier=0.11234941067379914. The released comparator has lower point CRPS than
those reference means but much lower interval coverage; it is a non-authoritative
uncalibrated diagnostic with missing context, so no ranking or selection conclusion is
drawn.

## 9. Separately labelled sensitivity export

Path: `data/eval/20261227/released-comparator/sensitivity-team-context/`  
Case identity policy: `task7_plus_team_source_post_origin_sensitivity`. **Not merged
into, and not a substitute for, the primary export.**

- Team source: `data/eval/20261227/v2-diagnostic-full/cases.jsonl.gz` SHA-256
  `36677d821dadb8eee59cb28f640b41f1d78ba2e5c116cbd7008aa0ee0d63a7f6`.
- Matched all 1,268 canonical case IDs. **Field availability in that source:**
  `team=1,268`, `teamAbbr=1,268`, `opponent=0`, `homeAway=0` (opponent/homeAway are null
  for every matched case; `coverage` labels `opponent_missing` and
  `SCHEDULE_AFTER_ORIGIN_PROVISIONAL`). The sensitivity therefore supplies team and
  team abbreviation only; opponent/homeAway were **not** synthesized.
- Classification remains `non_authoritative_uncalibrated_diagnostic` for all 1,268;
  usable=4, fallback=1,264 (discipline partially verified=1,250, game totals
  fallback=14); unavailable=0; external zero=0.
- Validation: 1,268 complete-line rows, primary rescore maxAbsDiff 0.0, alternate
  rescore maxAbsDiff 0.0, all provider outputs valid.
- 936/1,268 rows have exactly the same score/count/minute arrays as the primary; 332
  differ because team context changed the forecast.
- Metrics (diagnostic only, not primary): CRPS 3.244194262002219; coverage50
  0.3817034700315522; coverage80 0.6624605678233578; threshold Brier at
  [10.6,16.5,19.95,22.35] = [0.17398548402996847, 0.1103061692872634,
  0.08412073177494085, 0.0632119048205836].
- Manifest checksum: `3d77b56cb166b3edca785037a68a7602954b02b1176d7197e5d229e973f5705d`;
  manifest file SHA-256 `2a3f581964bb30e8fe7edb52f7dfcbcc058b9339cdccfa4758a7b2ed840afff0`;
  arrays SHA-256 `c672b59c6d836e580dd0267afed561bd27fbde572e303b32e66db32c60bcb113`;
  elapsed 218.824 s.

## 10. Reconstruction and compact export format

Full A03b JSON was intentionally not materialized: 1,268 x 320 x 16 counts plus aligned
minutes/scores would be enormous as JSON. The compact export preserves the same
provider/score-line identity and validation semantics. The manifest documents exact
reconstruction; the essential contract is:

- `comparator_arrays.npz` row order = `manifest.caseSet` (lexicographic canonical
  caseId) = `cases.jsonl.gz` record order.
- `counts`: `int16 [1268,320,16]` in `manifest.reconstruction.columns` order
  (`pts, fgm, fga, fg3m, fg3a, ftm, fta, oreb, dreb, ast, stl, blk, tov, pf, tf, ff`);
  valid for draw indices `0..lineDrawCount[r]-1`. All rows here have
  `lineDrawCount=320`.
- `minutesDraws`: `float64 [1268,320]`, aligned fractional minutes.
- `scoreDraws`: `float64 [1268,320]`, primary-weight scores; zeros for official zero
  override (none here); NaN for unavailable (none here).
- `alternateScoreDraws`: `float64 [1268,320]`, same complete lines rescored under
  alternate weights; NaN where no lines; zeros for official zero.
- `rowSeed`, `rowCaseWeight`, `rowActual`, `rowTask7RowIndex`, `rowStatusCode`,
  `rowClassificationCode`, `rowForecastBasisCode`, `rowExternalZeroOverride`,
  `rowRescoringAvailable`, `rowRescoreExact`, `rowRescoreMaxAbsDiff`,
  `rowAlternateRescoreExact`, `rowAlternateRescoreMaxAbsDiff` are also stored.
- Scenario IDs are reconstructed as `<caseId>::draw::{i:04d}` for complete-line rows
  (official zero uses `<caseId>::official-zero::{i:04d}`; unavailable has none). Per-case
  `scenarioIdsSha256` is stored in `cases.jsonl.gz`.
- Rescore recipe: for row `r`, build `{column: counts[r, :lineDrawCount[r], j]}` in
  column order, validate with `scoring_line.resolve_box_arrays(...)`, then
  `scoring_line.score_box_arrays(fields, weights, minutes=minutesDraws[r, :lineDrawCount[r]])`.
  Primary weights must reproduce `scoreDraws[r]` within `1e-9`; alternate weights must
  reproduce `alternateScoreDraws[r]` within `1e-9`.

Per-case metadata (`cases.jsonl.gz`) includes canonical identity, week block, fold,
case weight, seed, actual, case-enrichment policy, provider/model/scoring versions,
coverage, classification, compact configuration applied/available, flags, line evidence,
rescore verification, scenario-ID hash and per-case metrics.

## 11. Limitations and blockers

1. **No verified production reference.** The current released `VERSION` is
   `quarter-role-closing-6`; the only stored calibration artifacts are legacy
   `quarter-role-closing-5`/`quarter-conditional-2/3/4` fit through 2026-12-15, after all
   cohort origins. Every case is an uncalibrated non-authoritative diagnostic.
2. **No origin snapshots at cohort origins.** Saved snapshots begin 2026-12-16; scoring
   uses the requested-weights fallback, and origin roster identity is unavailable.
3. **No schedule revisions** (0 rows); `include_schedule=false`. The canonical task7
   cases also omit team/opponent/homeAway. The primary run does not synthesize them.
   Matchup context is unavailable. The sensitivity export supplies only the team fields
   that exist in the v2 diagnostic source; opponent/homeAway are null there.
4. **Calibration missing/future-dated** relative to every origin; no historical
   calibration selection is eligible.
5. **Coverage fallback** for 1,265 cases due to partially verified required discipline
   (plus 14 game-totals fallback occurrences); legacy appearance/team rows have blank
   known_from/availability labels.
6. **Out/Doubtful override not exercised.** Canonical task7 cases carry no official
   Out/Doubtful status. The provider rule still forbids inventing boxes for such cases;
   no unavailable rows occurred in this cohort.
7. **Actuals are final-DB outcome truth**, reconstructed for metric evaluation after the
   fact; they are not pre-tip evidence for the forecast.
8. **Not release-gate/activation evidence.** No model winner selection, no default
   forecast/model change, no main-DB/plan/shared-source modifications, no commits.
9. **Full A03b JSON not materialized**; compact npz + JSON manifest is the export.
   Provider output identity and validation semantics were preserved and independently
   verified; the compact arrays are the canonical score/rescore source for consumers.

## 12. What a future verified production comparator would need

- Origin-available calibration artifact(s) with fit cutoff/availability strictly before
  each case origin and matching current model/scoring versions.
- Origin roster/snapshot identity, schedule revisions and target team/opponent/home-away
  (and closing/injury evidence) so the released configuration is not degraded to
  fallback context.
- A verified discipline evidence path for the required `tf`/`ff` fields (or an explicit
  accepted fallback policy).
- Then rerun this script/provider with the same canonical case set and seed manifest;
  the compact manifest/checksums make the comparison identity auditable.

No release-gate or activation claim is made by this report or by the exported package.
