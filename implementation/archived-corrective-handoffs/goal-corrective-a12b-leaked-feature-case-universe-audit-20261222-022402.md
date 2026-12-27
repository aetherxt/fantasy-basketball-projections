# A12b — Leaked feature and case-universe audit (durable handoff report)

- **Assignment:** A12b — Leaked feature and case-universe audit (`plan/corrective-audit/origin-only-team-identity.md#subagent-assignments`)
- **Status:** Complete for the A12b implementation slice — origin-only feature columns/version, case-universe and grading separation, stale-model rejection, real origin feature-matrix rebuild and leak/coverage audit, synthetic contract fixture, tests and patch delivered.
- **Report generated (UTC):** 2026-12-22T02:24:02Z (`20261222-022402`)
- **Track root (only writable workspace):** `/home/aether/Documents/fantasy/fantasy-projections/fantasy_projections/subagent_work/fantasy-projections-track-goal-corrective-a12b-20261221-022627`
- **Frozen baseline (read-only):** `/home/aether/Documents/fantasy/fantasy-projections/fantasy_projections/subagent_work/fantasy-projections-baseline-goal-corrective-20261221-022627`
- **Pinned Python:** `/home/aether/Documents/fantasy/fantasy-projections/fantasy_projections/.venv/bin/python`
- **Unified handoff patch:** `implementation/goal-corrective-a12b-patch-20261221-191848.diff` — SHA-256 `c98a60ddacd623a3edbbe9019184193ed731e1fbd2852314fb4f666b838a53fc` (259,441 bytes / 11,629 lines; text-only unified diff, 0 binary hunks)
- **Staged fixture/audit package (for shared publication):** `fantasy_projections/fixtures/goal_corrective_a12b/` (`leak_audit_fixture.json`, `real_audit_summary.json`, `README.md`, `SHA256SUMS`)
- **Real-audit reproduction helper:** `implementation/a12b_real_audit_repro.py` — SHA-256 `cfc4aa3f3d5e3ad76e8415059dbc7dd2099c00a87a11c1bea0769413c46ed2b5`

No model was fitted, selected, cited as performance evidence or activated. No production default, scoring weight, constraint, refresh policy or database was changed. All fixture data in `leak_audit_fixture.json` is **synthetic contract data only**; `real_audit_summary.json` is a real historical engineering coverage/missingness/leak audit, not predictive evidence. No real count was fabricated.

---

## 1. Scope delivered

1. **Origin-only feature schema/version bump** in `ml_features.py`:
   - `FEATURE_VERSION = "pit-ml-features-2"`, `FEATURE_CONTRACT_VERSION = "origin-only-feature-contract-1"`, `DATASET_VERSION = "part2-task1-feature-dataset-2"`, `GRADING_RECORD_VERSION = "origin-grading-1"`, `CASE_UNIVERSE_VERSION = "origin-only-case-universe-1"`.
   - Retired leaked columns `team_origin_confirmed` and `team_identity_outcome_fallback`; replaced in-place at the same ordered positions (283 columns preserved) with origin-only columns:
     - `origin_schedule_matchup_confirmed` — origin membership/team agrees with an **authoritative origin-known** scheduled matchup;
     - `origin_team_membership_verified` — origin roster/history/trade membership is verified (not provisional/ambiguous/unavailable).
   - Added `LEGACY_LEAKED_FEATURE_VERSIONS = ("pit-ml-features-1",)`, `LEAKED_FEATURE_COLUMNS`, `ORIGIN_ONLY_CONFIDENCE_COLUMNS`, `feature_contract_descriptor()`, `feature_columns_sha256()`, `assert_no_leaked_feature_references()`, `validate_feature_columns()`, `validate_feature_artifact_contract()`, `validate_feature_case()`.
   - `SPLIT_MANIFEST_VERSION = "part2-task1-split-manifest-2"` in `ml_replay.py`; manifest now records `featureContractVersion`, `retiredLeakedColumns`, `originOnlyConfidenceColumns`, `caseUniverseVersion`.
2. **Origin-only identity/missingness/coverage semantics** in `ml_features.build_pregame_case()`:
   - `_resolve_team_context()` consumes only A12a's origin identity; outcome team/opponent/confirmation never enters predictors, missingness, coverage, seed or fallback disposition.
   - Coverage now exposes `cohort`, `diagnosticRetrospective`, `originIdentityCertified`, `originMatchupCertified`, `originScheduleAuthoritative`, `originKnownPlayerUniverse`, `originKnownGameUniverse`, `forecastDisposition`, and `teamResolution.originScheduleConfirmed` (retains `confirmed` as origin-schedule-only alias; never outcome agreement).
   - `missingnessFlags` adds membership/schedule/matchup/cohort flags (`team_membership_provisional`, `team_membership_ambiguous`, `team_membership_verified`, `schedule_authoritative`, `schedule_non_authoritative`, `matchup_confirmed`, `origin_identity_certified`, `origin_matchup_certified`, `diagnostic_retrospective`, `origin_known_authoritative_matchup`).
   - `strata` adds `rookieBucket`, `restBucket`, `tradeBucket`, `identityBucket` alongside the existing `roleBucket`/`historyBucket`/`leadBucket`; report includes counts for all.
3. **Case-universe and grading separation**:
   - `caseUniverse` on every case records `targetIdentificationSource`, `retrospectiveMatchedCohort`, `forecastOpportunity`, `cohort`, `diagnosticRetrospective`, `originIdentityCertified`, `originMatchupCertified`, authoritative team/matchup/activation claim eligibility.
   - Historical final outcomes identify a **retrospective matched cohort only**: they never set `forecastOpportunity=true` or certify origin-known eligibility. `build_dataset()` emits pregame cases plus a separate `gradingByCase` record inside each `outcome` record; pregame cases contain no actual team/opponent/box/grading keys.
   - `build_grading_record()` wraps A12a `resolve_grading_target` (and has a precomputed-case fast path validated against the same semantics) and records `actualTeam`/`actualOpponent`, forecast team/opponent, mismatch flags, `exclusionReasons`, `usable` in the grading-only record. Later trade/mismatch exclusions never enter pregame coverage/reasons/features.
   - `origin_known_player_game_targets()` / `FeatureDatasetBuilder.build_origin_universe_cases()` build candidate opportunities only from an origin roster snapshot plus an authoritative origin schedule; they return no targets when unavailable. Only that explicit source with certified identity+matchup can set `forecastOpportunity=true`.
   - `ml_keys`/sanitizers strip `grading`, `actualTeam`, `actualOpponent`, `boxScore`, etc. from prediction cases (`ml_replay._sanitize_predict_case`, `ml_components._sanitize_case`/`build_feature_context`).
4. **Model/artifact/dataset stale rejection**:
   - `ml_replay.load_artifact()` rejects any artifact/manifest/payload/fitManifest/sourceVersions referencing `pit-ml-features-1` or the retired leaked column names.
   - Shared `validate_feature_artifact_contract()` enforces current `FEATURE_VERSION` in forest, minutes, counts and shooting model loaders (direct already did); `validate_feature_case()` validates current case schema/columns/hash/length; `ml_replay.run_replay`/`fit_candidate_shared`/`validate_candidate_output` reject stale/leaked cases.
   - `ml_features.read_feature_dataset()` rejects stale manifest/case feature versions and non-current/leaked columns; `ml_forest.load_compact_dataset()` validates current dataset columns/manifest.
   - `ml_components.build_feature_context()` requires current feature schema; all prediction sanitizers remove grading-only labels.
5. **Audit helper and real feature-matrix readback**:
   - `audit_feature_dataset()` produces versioned column/source/missingness/cohort/strata/grading leak audit JSON.
   - `summarize_feature_dataset()` now embeds compact `originFeatureAudit` and schema-match/leaked-column status.
   - `write_fixture_dataset_dir()` regenerates current-schema fixture datasets on demand; tests and downstream consumers no longer trust checked-in legacy dataset binaries after schema version bumps.
6. **Eligibility gate audit**:
   - `weekly_validation._evaluate_case` now enforces `GAME_NOT_IN_SCHEDULE` / `SCHEDULE_TEAM_MISMATCH` only when the loaded schedule is strict point-in-time; schedule-after-origin approximations cannot act as an authoritative pregame eligibility gate (grouping source and `scheduleGateAuthoritative` are recorded). `weekly_validation` schedule grouping remains provisional/diagnostic until dated origin schedule revisions exist.
   - Callers of `resolve_target_team`/`resolve_grading_target` audited: after A12a, forecast callers use `resolve_origin_identity`; grading callers (`backtest`, `form_validation`, `joint_validation`, `weekly_validation`, `role_validation`, `short_game`, `thin_history`) check grading exclusions only after forecast emission. Remaining legacy no-evidence fixture paths in `short_game.py`/`thin_history.py` are fixture-only and non-authoritative (A12a scope); not used by the shared origin evidence path.

---

## 2. Baseline and read-only verification

| Item | Value |
| --- | --- |
| Baseline root | `/home/aether/Documents/fantasy/fantasy-projections/fantasy_projections/subagent_work/fantasy-projections-baseline-goal-corrective-20261221-022627` |
| `BASELINE.json` SHA-256 | `e07b5ce853b1218a3401e028777a3eeeb2229dedcb03ffd9f2ab563bef60ae1a` |
| `MANIFEST.sha256` SHA-256 | `05a1100e64d639bfb805c05d0f00ef6da3c65a05b1153af01002c823c3d9092f` |
| Baseline DB SHA-256 / size | `28b9d07a1a2c5fe6a1c858c5ba2374b116fd650cbea5a48286b108bc3926a1c7` / 77,225,984 bytes |
| Baseline DB recheck after all work | `28b9d07a1a2c5fe6a1c858c5ba2374b116fd650cbea5a48286b108bc3926a1c7` (unchanged) |
| Track `data` symlink | points to baseline `data/` (read-only use; same DB hash) |
| Temp restored DB copy | `/tmp/opencode/a12b-run/player-projections.sqlite3`, SHA-256 `28b9d07a1a2c5fe6a1c858c5ba2374b116fd650cbea5a48286b108bc3926a1c7`; all writes/builds/queries on the copy only |

No writes were made to main, baseline, plan, shared contract/fixture directory, other tracks or database files. The shared contract directory was read-only for this track; the fixture/audit package is staged in this track for coordinator publication to shared `fixtures/a12b/`. Temporary audit files were confined to `/tmp/opencode/a12b-*` and removed after verification (§8).

**Dependency context:** This track was implemented and tested on top of the frozen baseline with the **A01a** and **A12a** patches integrated (A12a supplies the origin resolver/identity and origin-only pregame case wrapper; A01a supplies cutoff/artifact primitives). The handoff patch at the path above contains **only A12b-owned changes** relative to that integrated prerequisite base (no A01a/A12a-owned hunks). Apply order: **A01a patch → A12a patch → A12b patch** (documented seam notes in §9).

---

## 3. Feature/schema changes and versions

| Item | Before (baseline / `pit-ml-features-1`) | After (`pit-ml-features-2`) |
| --- | --- | --- |
| Feature version | `pit-ml-features-1` | `pit-ml-features-2` |
| Feature contract version | — | `origin-only-feature-contract-1` |
| Dataset version | `part2-task1-feature-dataset-1` | `part2-task1-feature-dataset-2` |
| Split manifest version | `part2-task1-split-manifest-1` | `part2-task1-split-manifest-2` |
| Column count/groups | 283 (180/35/16/31/21) | 283 (180/35/16/31/21), same positions |
| Game-state identity columns | `team_origin_confirmed`, `team_identity_outcome_fallback` | `origin_schedule_matchup_confirmed`, `origin_team_membership_verified` |
| Columns SHA-256 | `f611dd0990e71aca77ea0bc86e6b3c210278b19075e5d95e17d3ab60972113ef` | `f4c64fb0c4049f254058c0ae9035266ad4698026638968f4c6d232be87c7246d` |
| `team_origin_confirmed` feature | outcome-agreement flag (leaked) | removed; renamed origin-only `origin_schedule_matchup_confirmed` |
| `team_identity_outcome_fallback` feature | outcome fallback flag (leaked; later constant 0) | removed; renamed origin-only `origin_team_membership_verified` |
| Origin confidence semantics | final target team agreement / outcome team fallback | only origin-known roster/history/trade membership + authoritative origin schedule matchup |
| Grading labels | outcome record only; coverage reasons mixed trade exclusion | separate `gradingByCase` inside outcome/grading record; pregame case/features/coverage contain no actual/outcome labels |
| Case universe flags | absent | `caseUniverse` retrospective/diagnostic/certified/opportunity flags |

### Changed files/functions (25 files in handoff patch)

Source: `ml_features.py` (schema/version, validation helpers, `build_grading_record`, `origin_known_player_game_targets`, `build_pregame_case` cohort/missingness/strata, `FeatureDatasetBuilder.build_dataset` grading/cohorts, `build_origin_universe_cases`, `audit_feature_dataset`, `read_feature_dataset`/`write_feature_dataset`, `write_fixture_dataset_dir`); `ml_replay.py` (manifest version/fields, load-artifact leak rejection, candidate/fit/replay stale guards, sanitizer, summary audit); `ml_forest.py`, `ml_minutes.py`, `ml_counts.py`, `ml_shooting.py`, `ml_components.py` (strict artifact/context validation + sanitizers); `weekly_validation.py` (strict schedule gate). Tests: new `test_origin_feature_audit.py` (13 tests), updated `test_ml_features.py`, `test_origin_identity.py` (consumer update for retired column), `test_ml_direct.py`, `test_ml_forest.py`, `test_ml_shooting.py`, `test_ml_counts.py` (generate current fixture dataset dynamically via `write_fixture_dataset_dir`). Fixtures: staged `fixtures/goal_corrective_a12b/*`; updated `fixtures/part2_task1/feature_schema.json`, `exposure_fixture.json`, `component_output_example.json`, `README.md`, `SHA256SUMS`; `fixtures/part2_task5/README.md` (new representative seed). Checked-in legacy `fixtures/part2_task1/datasets/*` binaries are left unchanged (still `pit-ml-features-1`); `read_feature_dataset` rejects them and tests/consumers regenerate current-schema datasets on demand.

Source hashes (track, A01a+A12a+B integrated): `ml_features.py` `6b50935eb39ed17cbe835649df68a921ea5146bcb13e425fe1b46feb59d94d0c`, `ml_replay.py` `3b5110845e94fd557e0bd709ed6b3340da3287a444313ed6e210b888dadc7686`, `test_origin_feature_audit.py` `82099c80ad9e362d9a92bdda5c3c1ed47353e253fc2bf0951545edd64e5ef505`.

---

## 4. Before/after leakage reproduction and audit tests

- **Baseline leak (brief):** changing only target final team/opponent from A/B to C/D changed origin features/team/opponent to C/D and marked both confirmed; target outcome fields could alter origin team/opponent/confirmation/coverage reasons and fallback.
- **A12a reproduction:** origin resolver no longer reads outcome; mutation leaves pregame identity/features unchanged. **A12b extends this:** both leaked feature columns are gone; all target outcome mutations (team/opponent, starter, minutes, status, entire final box row, `boxScore`, outcome status keys) leave the entire pregame case dict identical (features, missingness, coverage, `caseUniverse`, seed, caseId, approximations, strata, source metadata). Only the separate grading record's actual labels/`teamMismatch`/`exclusionReasons` change.
- **Audit scenario coverage (synthetic contract fixture, `test_origin_feature_audit.py`, 13 tests, OK):**
  - schema/version/retired columns/shape; leak fixture contract; fixture-dataset column/source/missingness/strata/grading audit; fixture dataset contains no outcome/grading keys;
  - genuine origin-known matchup: team/opponent/home-away/tipoff present, `origin_schedule_matchup_confirmed=1`, `origin_team_membership_verified=1`, `context_available=1`, team/opponent context sample games=6, `team_pace`/`opponent_pace`/`context_estimated_pace` non-null; historical matched cohort still `forecastOpportunity=false`, authoritative claim flags false for retrospective target (conservative);
  - schedule-after-origin approximation: non-authoritative, opponent/home-away/tipoff all `None`, context unavailable, `SCHEDULE_AFTER_ORIGIN_APPROXIMATION` present, candidate source origin-universe returns no targets and cannot set opportunity/authoritative matchup;
  - rescheduled opponent and schedule corrected after origin: each origin uses its own revision/tipoff; team absent from corrected schedule clears opponent/tipoff, reason `ORIGIN_TEAM_ABSENT_FROM_SCHEDULED_MATCHUP`, diagnostic matchup-unavailable cohort;
  - trade known before origin (history vs trade event), trade reported after origin (origin forecast team stays pre-trade; only grading excludes `TEAM_CHANGED_OR_ROSTER_UNAVAILABLE`; pregame coverage does not contain the grading reason);
  - ambiguous roster, zero-history rookie snapshot (provisional identity; diagnostic), no prior scheduled game;
  - origin-universe candidate with authoritative roster+schedule sets opportunity true; after-origin schedule does not; historical final-outcome targets never create opportunity;
  - outcome-mutation invariants on six A12a scenarios and fixture-dataset mutation (entire cases equal; only outcome actual labels/grading change); grading record precomputed path equals resolver path; prediction sanitizers strip grading/actual labels;
  - stale leaked artifact/case/dataset/fitManifest rejection; forest loader rejects incompatible version.

---

## 5. Real origin feature-matrix rebuild and leak/coverage audit

**Method:** frozen baseline DB copied to `/tmp/opencode/a12b-run/player-projections.sqlite3` (hash above). The full target range `2025-10-21..2026-12-15` was built with the pinned CLI on the temp copy in 10 disjoint target-date chunks (parallel-safe; each chunk identical to a full build because outcomes/HMM-prefix/evidence are per target/origin date), merged in deterministic order, written with `ml_features.write_feature_dataset` + `ml_replay.build_split_manifest`, and audited with `ml_features.audit_feature_dataset` plus extra cross-tabs. No model fitting. Full rebuilt dataset stayed in temp and is summarized in `fixtures/goal_corrective_a12b/real_audit_summary.json`; compact counts/hashes are below.

**Rebuilt dataset:** 127,638 cases, 42,546 outcomes (35,084 played / 7,462 non-played), 283 columns, `featureVersion=pit-ml-features-2`, `datasetVersion=part2-task1-feature-dataset-2`, `splitManifestVersion=part2-task1-split-manifest-2`, `featureColumnsSha256=f4c64fb0c4049f254058c0ae9035266ad4698026638968f4c6d232be87c7246d`. Splits unchanged: training 96,501 (32,167 outcomes), development 25,047 (8,349), reserved_diagnostic 6,090 (2,030); case weights 1/3 across three lead origins per outcome; seasons 2025=96,501, 2026=31,137.

Temp dataset file hashes: `cases.jsonl.gz` 24,683,298 B / `162ee75058ba13e41bb92eef9bb373f2ba22bec65ad59e940dc77efe695af918`; `features.npz` 49,731,074 B / `670f4241a58264c6eb18c90c499001a4ab2c529504a7835c94aaca1f285e29cc`; `manifest.json` 47,770 B / `7c1823e335c4e8f65c9269eb37b25c93675c9e12816c2876a27cde6a8bc40de1`; `outcomes.jsonl.gz` 3,630,071 B / `94b7781d753dd35f277597f4207c2ee37b74bd7a9439386ee7b0e9ce8a640381`.

### 5.1 Source/confirmation/coverage comparison (prior frozen dataset independently re-read vs rebuilt)

Prior counts were independently reproduced by streaming the read-only frozen `full_prepared/cases.jsonl.gz` (127,638 cases): matches the brief's counts exactly.

| Metric | Prior `pit-ml-features-1` (127,638 cases) | Rebuilt `pit-ml-features-2` (127,638 cases) | Interpretation |
| --- | ---: | ---: | --- |
| `teamSource=outcome_identity_fallback` | 6,315 | **0** | Leaked fallback removed. |
| `opponentSource=outcome_identity_fallback` | 80,736 | **0** | Leaked fallback removed. |
| `opponentSource=missing` | 17,139 | **127,638** | No authoritative origin schedule in frozen DB; all opponents unavailable. |
| `opponentSource=origin_schedule` | 29,763 | **0** | Prior 29,763 came from saved schedule fetched after origins (not authoritative). |
| `coverage.teamResolution.confirmed=true` | 125,586 | **0** (`originScheduleConfirmed`) | Prior was outcome agreement; new is authoritative origin-schedule confirmation (none available). |
| `coverage.teamResolution.confirmed=false` | 2,052 | **127,638** | Semantics changed to origin schedule confirmation. |
| `teamSource=origin_history` | 120,438 | 110,174 | Origin-only verified history membership. |
| `teamSource=origin_trade_event` | 885 | 12,723 | Origin-known derived/documented trade spell basis. |
| `teamSource=None` (team unknown) | 0 | 4,741 | Zero-history players with no origin team evidence; previously filled by outcome fallback. |
| `team` known | 127,638 | 122,897 | 4,741 unknown; 1,574 zero-history cases still resolve origin team via pre-target non-played/DNP team rows. |
| `opponent` known | 110,499 | **0** | No authoritative origin schedule. |
| `originScheduleConfirmed=true` | n/a | **0** | Frozen DB has `schedule_revisions=0`; saved schedule knownFrom `2026-12-16T07:21:59Z` is after every origin. |
| `usableForPlayedModeling` | 121,323 | 121,323 | Same history eligibility denominator. |
| `statusOverrideCases` | 0 | 0 | No dated injury archive in DB. |
| `coverage.status=usable` / `fallback` | 28,237 / 99,401 | 0 / 127,638 | All cases have origin identity/schedule reasons; new residual flags explicit. |
| `originIdentityCertified` / `originMatchupCertified` | n/a | 122,897 / **0** | Team identity certified from origin history; zero authoritative matchups. |
| `diagnosticRetrospective=true` | n/a | **127,638** | All retrospective cases are diagnostic (no origin roster snapshot or authoritative schedule). |
| `forecastOpportunity=true` | n/a | **0** | Historical final outcomes cannot create forecast opportunities. |
| Grading records / excluded | n/a | 127,638 / 6,279 | 4,741 `TEAM_UNAVAILABLE` + 1,538 `TEAM_CHANGED_OR_ROSTER_UNAVAILABLE`; grading-only, not pregame reasons. |

**Important real evidence finding:** the frozen baseline DB has 10 snapshots issued `2026-12-16T11:14:37Z..2026-12-17T10:27:02Z` (after every origin) and `schedule_revisions=0`; its saved NBA schedule input has fetch time `2026-12-16T07:21:59.2159Z` (after every origin, which are at noon UTC D-1/D-3/D-7 through target `2026-12-15`). Therefore **no origin-authoritative schedule or roster snapshot exists at any origin**; the 2025-26 season is also absent from the saved schedule. Under A12a/A12b rules the saved schedule is an approximation and contributes no opponent/home-away/tipoff/context/lead bucket. Prior schedule/tipoff/lead fields (29,763 scheduled opponents, 31,137 development lead buckets, 11,407 development home-away known, etc.) depended on that after-origin approximation or outcome fallback and cannot be carried forward. Genuine origin-known matchup context is verified by synthetic fixture tests; restoring real opponent/context coverage requires dated origin schedule revisions (and origin roster snapshots for rookies), not backdating.

### 5.2 Rebuilt counts by source × history/trade strata

| teamSource | historyBucket counts | tradeBucket |
| --- | --- | --- |
| `origin_history` (110,174) | established_20_plus 69,076; developing_5_19 29,564; sparse_1_4 9,960; zero 1,574 | no_known_recent_trade 110,174 |
| `origin_trade_event` (12,723) | established_20_plus 11,421; developing_5_19 1,079; sparse_1_4 223 | known_trade_recent 12,723 |
| `None` (4,741) | zero 4,741 | no_known_recent_trade 4,741 |

Strata totals: historyBucket `{established_20_plus: 80,497, developing_5_19: 30,643, sparse_1_4: 10,183, zero: 6,315}` (identical to prior); roleBucket `{starter: 116,540, unknown_zero_history: 6,315, role_unknown: 4,783}` (identical); rookieBucket `{experienced_5_plus_games: 111,140, rookie_1_4_games: 10,183, zero_history_rookie: 6,315}`; restBucket `{normal_rest_4_plus: 91,565, short_rest_2_3: 29,758, unknown_rest: 6,315}`; tradeBucket `{no_known_recent_trade: 114,915, known_trade_recent: 12,723}`; leadBucket `{unknown_lead: 127,638}` (all authoritative tipoffs unavailable; prior development lead buckets were schedule-after-origin approximations); identityBucket `{diagnostic_retrospective_schedule_unavailable: 122,897, diagnostic_retrospective_unknown_identity: 4,741}`.

### 5.3 Missingness flags true counts (rebuilt, n=127,638)

`advanced_missing=127,638`, `advanced_opportunity_any_missing=127,638`, `closing_missing=127,638`, `context_missing=127,638`, `core_history_any_missing=127,638` (zero-history cases 6,315 plus cases with missing shooting fields), `diagnostic_retrospective=127,638`, `game_state_any_missing=127,638`, `home_away_missing=127,638`, `matchup_quarter_any_missing=127,638`, `opponent_unknown=127,638`, `opportunity_missing=127,638`, `role_context_any_missing=127,638`, `schedule_non_authoritative=127,638`, `scheduled_tipoff_missing=127,638`, `status_unknown=127,638`, `team_membership_verified=122,897`, `origin_identity_certified=122,897`, `sparse_history_lt20=47,141`, `sparse_history_lt8=23,735`, `sparse_history_lt3=11,578`, `hmm_missing=11,098`, `zero_history=6,315`, `rest_gap_missing=6,315`, `quarter_missing=6,315`, `team_unknown=4,741`. Cohort split: unknown-identity cohort 4,741 (all flags incl. team_unknown/zero_history); schedule-unavailable cohort 122,897 (team_membership_verified/origin_identity_certified set; all schedule/opponent/context/tipoff/status/optional flags set; zero_history 1,574; hmm_missing 6,357).

Key feature missing rates: `target_team_known=0.0` (observed 0/1, 4,741 zeros), `target_opponent_known=0.0` (all observed 0), `origin_schedule_matchup_confirmed=0.0` (all observed 0), `origin_team_membership_verified=0.0` (observed 1 for 122,897, 0 for 4,741), `home_away_known=0.0`, `context_available=0.0` (observed 0), `context_estimated_pace=1.0`, `opponent_pace=1.0`, `forecast_lead_hours=1.0`, `target_scheduled_tipoff_known=0.0`, `team_pace=0.072165`, `status_reported=0.0`, `rest_days_gap=0.049476`, `back_to_back=0.049476` (observed zero/missing semantics preserved; no fabricated values).

### 5.4 Column/source leak audit (rebuilt + prior comparison)

- `leakedFeatureColumnsPresent=[]`; retired names absent from ordered schema; `originOnlyConfidenceColumns=["origin_schedule_matchup_confirmed","origin_team_membership_verified"]`.
- Rebuilt `teamSourceOutcomeIdentityFallbackCases=0` and `opponentSourceOutcomeIdentityFallbackCases=0` (prior 6,315 and 80,736).
- `coverageTeamResolutionOutcomeKeysCases=0`, `coverageTeamResolutionActualIdentityKeysCases=0`, `casesWithForbiddenOutcomeKeys={}` (no actual/outcome/grading labels in pregame cases).
- `manifestLeakedReferences=[]`; all 127,638 cases `featureVersion=pit-ml-features-2`; 283 columns match current schema/hash.
- Grading-only records (127,638) live under `outcomes[*].gradingByCase`; exclusions: 4,741 `TEAM_UNAVAILABLE`, 1,538 `TEAM_CHANGED_OR_ROSTER_UNAVAILABLE`.
- Optional opponent features `opp_live_ball_turnovers_committed_per100`/`opp_near_rim_fga_per100`: `opportunity_available=0` observed for all cases (DB opportunity table empty; origin opponent unavailable); `_advanced_block` still reads only `available_from <= origin` and requires origin opponent id before exposing opponent opportunity context; empty advanced/opportunity/closing tables confirmed at origin.

---

## 6. Exact commands and results

All Python commands use the pinned venv and thread caps (`OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2 NUMEXPR_NUM_THREADS=2`).

### 6.1 Targeted tests and py_compile

```bash
cd /home/aether/Documents/fantasy/fantasy-projections/fantasy_projections/subagent_work/fantasy-projections-track-goal-corrective-a12b-20261221-022627
PY=/home/aether/Documents/fantasy/fantasy-projections/fantasy_projections/.venv/bin/python
"$PY" -m py_compile fantasy_projections/*.py
# PY_COMPILE_OK
"$PY" -m unittest \
  fantasy_projections.test_origin_feature_audit fantasy_projections.test_ml_features \
  fantasy_projections.test_origin_identity fantasy_projections.test_replay_origin \
  fantasy_projections.test_pit_cutoff_fixture fantasy_projections.test_ml_replay \
  fantasy_projections.test_ml_direct fantasy_projections.test_ml_forest \
  fantasy_projections.test_ml_shooting fantasy_projections.test_ml_counts \
  fantasy_projections.test_ml_minutes fantasy_projections.test_ml_components \
  fantasy_projections.test_ml_ensemble
# Ran 247 tests in 31.235s — OK
```

### 6.2 Full suite

```bash
"$PY" -m unittest $(ls fantasy_projections/test_*.py | sed 's#/#.#g; s#\.py$##')
# Ran 509 tests in 46.469s — FAILED (failures=1, errors=1)
```

The same two baseline/environment residuals reproduced in A12a/A11a and baseline, unrelated to A12b (track lacks `implementation/artifacts/part2/...` fitted-head copies and the predeclaration document):
1. `FAIL test_form_replay.ReplayRunnerTest.test_run_replay_short_circuits_unavailable_holdout_without_fitting` — `predeclaration.sha256Matches` false (missing predeclaration in isolated track).
2. `ERROR setUpClass test_ml_components_real.RealComponentsIntegrationTests` — missing copied Part II fitted head artifacts under `implementation/artifacts/part2/...`.
All other 507 tests pass.

### 6.3 Real feature-matrix rebuild

```bash
cp .../baseline.../data/player-projections.sqlite3 /tmp/opencode/a12b-run/player-projections.sqlite3
chmod u+w /tmp/opencode/a12b-run/player-projections.sqlite3
# 10 target-date chunks (2025-10-21..10-31, 2025-11, 2025-12, 2026-01,
# 2026-02, 2026-03, 2026-04, 2026-10, 2026-11, 2026-12-01..12-15), e.g.:
"$PY" -m fantasy_projections --db /tmp/opencode/a12b-run/player-projections.sqlite3 \
  ml build-features --start 2025-11-01 --end 2025-11-30 \
  --output /tmp/opencode/a12b-run/chunks/c02
# merged + audited with implementation/a12b_real_audit_repro.py (same logic
# as the temp script; deterministic sort/write/manifest/audit)
# merged cases=127,638 outcomes=42,546; featuresShape [127,638, 283]
```

Observed per-chunk CLI counts: `c01 6,441`, `c02 17,088`, `c03 15,270`, `c04 18,201`, `c05 12,921`, `c06 18,867`, `c07 7,713`, `c08 8,256`, `c09 16,791`, `c10 6,090` = **127,638 cases**; outcomes sum 42,546. Full audit JSON: `fixtures/goal_corrective_a12b/real_audit_summary.json` (SHA-256 `dc53aeb30d3b477c98f7a7da7d54ccd768152f271d315df99aa1fcb0137ea517`).

### 6.4 Fixture and patch verification

```bash
cd fantasy_projections/fixtures/goal_corrective_a12b && sha256sum -c SHA256SUMS
# leak_audit_fixture.json / real_audit_summary.json / README.md OK
cd ../part2_task1 && sha256sum -c SHA256SUMS
# all 13 files OK
sha256sum .../implementation/goal-corrective-a12b-patch-20261221-191848.diff
# c98a60ddacd623a3edbbe9019184193ed731e1fbd2852314fb4f666b838a53fc

# Applied to a clean copy of frozen baseline + A01a + A12a:
cd /tmp/opencode/a12b-apply-final
patch -p1 < .../goal-corrective-a12b-patch-20261221-191848.diff
# PATCH_APPLY_RC:0; 25 files patched; diff -rq --exclude=__pycache__ matches track
# (PATCH_APPLY_MATCHES_TRACK)
```

Fixture hashes: `leak_audit_fixture.json` `9f7b45fde0d2faaf4b7cbc5a6da0c9188e41dc71913ac847867cf6ee58d6ce37`; `real_audit_summary.json` `dc53aeb30d3b477c98f7a7da7d54ccd768152f271d315df99aa1fcb0137ea517`; `README.md` `b75cb0634eee76c0b7986b44d011af973febdc393bd2ef56d2f69a86632cffe6`; `SHA256SUMS` `bc115acb51b816de020f06bb6167386ed014cd5229cdf31eb324e6f30fda6cb2`; `feature_schema.json` `f3e1ab98ee944bd71bb55de4ef4d6aa0caf2ce973d9ec7be32ec3094c8bd93d6`; `exposure_fixture.json` `2d3318cc71f84d1faab1cd535a614a381b617254283a44d20dca3789d364b7b2`.

---

## 7. Scope, limitations and blockers

1. **Authoritative origin schedule/roster availability (external data blocker):** baseline DB has no origin roster snapshot and no dated origin schedule revision; all 127,638 real cases are diagnostic retrospective (`originMatchupCertified=0`, `opponent_unknown`, `scheduled_tipoff_unknown`, `context_missing`, `leadBucket=unknown_lead`). This is reported honestly, not filled from future schedule/outcome. A11a's provisional BKA week spans do not create authoritative snapshot matchup identity; dated `schedule_revisions` known before each origin (and origin roster snapshots) are required before real team-context/opponent/lead coverage can be claimed. Rebuild after importing such evidence; never backdate.
2. **Optional opponent/advanced/closing/opportunity features:** frozen DB tables are empty; `advanced_available=0`, `opportunity_available=0`, `closing_available=0`; real counts report that. `_advanced_block` requires origin-known opponent id before exposing opponent opportunity fields, and opportunity reader is time-filtered (`available_from <= origin`); A13b still owns append-only feature revision semantics for corrected opportunity/advanced rows.
3. **Rookies/zero-history:** 4,741 cases have no origin team evidence (team unavailable); 1,574 zero-history cases with pre-target DNP/team rows retain verified origin team history. They remain diagnostic until origin roster snapshots exist.
4. **Static fixture dataset binaries:** checked-in `fixtures/part2_task1/datasets/*` are legacy v1 binaries left byte-for-byte in baseline to keep the handoff patch text-only; current tests and helper `write_fixture_dataset_dir` regenerate `pit-ml-features-2` datasets from `feature_fixture.json`. `read_feature_dataset` rejects the stale binaries. Downstream tracks must regenerate fixtures, not read the legacy directories.
5. **Legacy no-evidence paths:** `short_game.py`/`thin_history.py` fixture-only paths without evidence still use target team directly; `form_replay.py`/`advanced_validation.py` legacy diagnostic paths remain non-authoritative and out of A12b scope (A12a/A18/A19 scope). `weekly_validation` grouping still uses provisional saved-schedule week metadata; its authoritative gate now ignores non-strict schedule, and final case-universe ownership passes to A01b.
6. **No fitting/activation:** no model was fitted or activated; `real_audit_summary.json` is not a release-gate or predictive claim. Performance comparisons/refits remain reviewer-owned after corrected dataset freeze.
7. **Shared directory read-only:** staged package in track `fantasy_projections/fixtures/goal_corrective_a12b/` with `SHA256SUMS`; coordinator should publish it to shared `fixtures/a12b/` (no shared file was written by this track).

---

## 8. Handoff / integration instructions

**Apply order:** frozen baseline → A01a patch → A12a patch → A12b patch (`patch -p1`). A12b patch is generated against the frozen baseline with A01a+A12a integrated context and contains only A12b-owned changes; `test_origin_identity.py` has a two-line consumer assertion update for the retired column, `test_ml_features.py` updates schema/assertion expectations, and `ml_*`/fixture tests are updated for the new version.

- **A01b (dataset/split builder):** integrate A12b before freezing the corrected dataset/manifest. Use `FEATURE_VERSION=pit-ml-features-2`, `FEATURE_CONTRACT_VERSION=origin-only-feature-contract-1`, `DATASET_VERSION=part2-task1-feature-dataset-2`, `SPLIT_MANIFEST_VERSION=part2-task1-split-manifest-2`. Preserve 283-column order and the retired-name rejection; do not reintroduce outcome/team fields into pregame cases; keep actual/grading exclusions in `outcomes[*].gradingByCase`; case weights/lead origin logic unchanged. For real data, include `caseUniverse`/diagnostic flags in the dataset manifest/report; only origin-authoritative schedule revisions can populate opponent/context/lead. Rerun `test_origin_feature_audit`, `test_ml_features`, `test_ml_replay` after merge; rebase `build_split_manifest` changes over A01b's draft.
- **A01c (consumer time validation):** enforce current feature contract at every fit/predict/ensemble consumer via `mf.validate_feature_artifact_contract` / `assert_no_leaked_feature_references` and current case/version checks. Stale `pit-ml-features-1` artifacts/datasets/cases are rejected centrally. Note seed semantics: `case_seed` includes `FEATURE_VERSION`, so corrected seeds differ from v1 (e.g., fixture representative seed `1695573015631866058`); regenerate exposure/component fixtures from current cases, never reuse v1 seeds/draws.
- **A07/A08/A09a–d/A10a–b:** refit/re-export only against the corrected `pit-ml-features-2` dataset/manifest; all loaders reject v1 artifacts. Use `mf.write_fixture_dataset_dir(path, mf.load_fixture_package(feature_fixture.json))` (or current A01b builder) for tests instead of legacy static dataset directories. Selected feature columns must be a subset of current `FEATURE_COLUMNS`; no leaked names. Recompute any previously exported OOF/direct/forest/minutes/shooting/counts/ensemble artifacts or mark them stale. Coordinate feature-column count/hash and case universe with the frozen shared manifest; do not fit on `diagnosticRetrospective` cases as if authoritative matchup/activation evidence—report cohort coverage explicitly.
- **Shared publication:** copy `fantasy_projections/fixtures/goal_corrective_a12b/{leak_audit_fixture.json,real_audit_summary.json,README.md,SHA256SUMS}` to shared `fixtures/a12b/` and add to shared root checksums; do not import fixture records into real evidence DBs.

---

## 9. Temporary cleanup and final state

- Temp audit directories/files under `/tmp/opencode/a12b-*` (chunk outputs, restored DB copy, merged dataset, probes/apply logs) were removed after verification.
- Baseline DB verified unchanged: SHA-256 `28b9d07a1a2c5fe6a1c858c5ba2374b116fd650cbea5a48286b108bc3926a1c7` (77,225,984 bytes); track `data` symlink still points to read-only baseline data.
- Only track writes: owned source/tests/fixtures, `implementation/goal-corrective-a12b-leaked-feature-case-universe-audit-20261222-022402.md`, `implementation/goal-corrective-a12b-patch-20261221-191848.diff`, `implementation/a12b_real_audit_repro.py`.
