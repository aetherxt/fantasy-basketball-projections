# Part I Task 5 — Point-in-time replay and shared origin/evidence builder

- **Date (UTC):** 2026-12-20
- **Track copy:** `/home/aether/Documents/fantasy/fantasy-projections-track-p1-t5-20261219-173500`
- **Task:** Part I Task 5, "Make model replays genuinely point in time" (`plan/next-model-improvements.md` was not edited and the task was not marked complete here).
- **Frozen audit manifest:** `implementation/part-1-task-5-replay-audit-predeclaration-20261220-043607.json`
  - SHA-256 of canonical parsed manifest: `0e5abc8660a362f48015f9dab61001ce462901769c11fb4a29c5946ad5f424c3`
  - Sidecar: `implementation/part-1-task-5-replay-audit-predeclaration-20261220-043607.json.sha256`
  - Loaded and validated by `replay_origin.load_predeclaration(...)`.

## 1. Scope and preserved constraints

Implemented a shared, point-in-time origin/evidence builder, versioned artifact selection,
production-equivalent replay path, origin-aware refresh integration, audit/regression tests,
and corrected replay runs. All work is confined to this track copy and `/tmp/opencode/p1-t5-*`
(now removed). No files in the main workspace, frozen baseline, other tracks, shared parent
data, or `plan/` were modified. Original `implementation/*.md` reports are unchanged and
byte-identical to the track baseline copy.

Preserved behaviour:

- Doubtful/Out players still project zero through the production forecast path.
- Lock-In strict beat rule remains `FPTS > scoreToBeat` (ties are not beats); no Lock-In
  decisions were promoted or altered (the saved log has 0 decision rows).
- Sleeper scoring including bonuses remains supported by the existing scorer; production
  refresh still reads the full league scoring settings from the saved Sleeper league input.
- Refresh remains explicitly request-driven; no fitting or replay is triggered by ordinary
  serving or roster lookup.
- Raw play-by-play remains temporary-only input; pruning is still off by default.
- No default forecast model, weekly path, joint simulator, role/closing feature, or odds
  changed. No candidate was promoted.

## 2. Replay entry-point inventory (all covered)

| Entry point | Corrected point-in-time behaviour | Provenance / fallback |
|---|---|---|
| `calibration.replay_cases` | Defaults to `production=True`; each target game is replayed at its chronological target-date origin (12:00 UTC) unless a single bounded-fixture `origin` is supplied. Prior rows are filtered by appearance `known_from`/`known_until` against origin. Supply production profile/role/closing/context/calibration config. `production=False` is an explicit documented ablation. | Per-case `origin`, `productionEquivalent`, `blockModels`, role/context/closing status; missing artifact marked `uncalibrated_during_fit`. |
| `backtest` | Snapshot weights are used only if the snapshot itself was issued at or before the case origin; otherwise origin-known weights or labelled predeclared default fallback. Appearance/team revisions, role/HMM, priors, closing, context, scoring and calibration resolved per lead origin. Outcomes loaded separately from grading store. | `originsUsed`, `calibrationsUsed`, `approximationsUsed`, lead-days/case IDs and shared seeds. |
| `joint_validation` | Per-date chronological origins; calibration selected only from artifacts with fit cutoff strictly before origin known-date bound and availability time <= origin. Production role/closing/context/scoring applied; production models fitted on origin-known prefix before the date. | `originProvenance.byDate` with eligibility reasons, scoring version/source, calibration selection, model fit cutoffs, approximations and unavailable evidence. |
| `weekly_validation` | `_load_config` no longer loads the latest stored calibration for historical weeks. Week-start origins resolve origin-known schedule/boundary revisions and eligible calibration per week; block prefix fits for role/HMM; matched case IDs/seeds across arms. | `cohort`, `limitations`, weekly origins/cutoffs/known-date bounds, calibration status, schedule resolution; legacy schedule labelled. |
| `role_validation` | Block-start origin for shared role/closing prefix fits; per-date evidence, team context, scoring and calibration. Raw histories used only for diagnostic closing decomposition, never fed into forecast arms. | `provenance` with `builderVersion`, block origin/cutoff, per-date origins, approximations/unavailable evidence. |
| `form_validation` | Per-target origin evidence for features, team/opponent identity, week map and scoring; block-start prefix fits for HMM/priors before confirmation/holdout; production-equivalent baseline via `replay_origin.production_forecast`; raw quarter model is diagnostic only. | `provenance.perDate` (149 dates), split/block provenance, model fit cutoffs, approximations, unavailable evidence, per-arm production status counts. |
| `opportunity_validation` | Origin-aware history loader via `EvidenceIndex`; rows carry `known_from`; feature/rolling windows require availability <= origin. With no stored `opportunity_features`, CLI returns explicit unavailable status rather than inventing features. | Origin rule and unavailable reason emitted in JSON. |
| Legacy Task 8 (`thin_history`, `absence_pilot`, `short_game`) | Preserve existing APIs and report keys. Origin-aware loaders use `EvidenceIndex` / `replay_origin`; selection uses origin-known rows and target team resolution. Origin-less loaders now return the current appearances grading store with explicit labels and never trust a later snapshot's scoring. | `builderVersion`, origin/case IDs, `knownFromFiltered`, `outcomesStore`, approximation/unavailable labels. |

Supporting model change: `model.forecast(..., seed=None)` accepts an optional seed while
preserving the existing deterministic deployment seed rule when omitted.

## 3. Shared origin/evidence builder and artifact/cutoff policy

New module: `fantasy_projections/replay_origin.py` (`ORIGIN_VERSION = "origin-evidence-1"`).

### Origin and information-cutoff rules

- `origin_for_day(day)` = target date at 12:00 UTC.
- Strict known-date bound: for origins at or after 12:00 UTC, games dated strictly before
  the UTC date are known; for earlier origins only games dated strictly before UTC date
  minus one day. Target-date cap always excludes the target date and later.
- `policy="refresh"` uses the next UTC date as exclusive bound with the existing same-day
  final-game allowance; this is the policy used by normal refresh.
- Same-day games completed after issue, including ET/UTC midnight crossings, are excluded
  (covered by regression tests).
- Outcomes are loaded separately with `load_outcomes` and target team resolution
  (`resolve_target_team`) so eventual results cannot train through a prior lead origin.

### Evidence resolution

`EvidenceIndex` / `build_origin_evidence` resolve or label:

- Player appearances and `appearance_revisions` active at origin (blank legacy `known_from`
  labelled `APPEARANCE_ROWS_WITH_BLANK_KNOWN_FROM_LEGACY`; future `known_from` and expired
  `known_until` excluded).
- Team-game context rows, `team_game_availability` and `team_game_revisions`
  (blank legacy availability labelled `TEAM_ROWS_WITH_BLANK_AVAILABILITY_LEGACY`).
- Role events, injury reports, opportunity features, schedule and matchup-week boundary
  revisions, team identity mapping (post-origin schedule mapping explicitly labelled
  `TEAM_ID_MAP_FROM_AFTER_ORIGIN_SCHEDULE`).
- League scoring weights from snapshots issued <= origin; if no origin snapshot exists,
  the caller's declared fallback weights are used and labelled
  `NO_ORIGIN_SNAPSHOT_FALLBACK_LEAGUE_WEIGHTS`.
- Schedule from dated revisions when present; otherwise explicitly labelled
  `legacy_saved_schedule` with `SAVED_SCHEDULE_FETCHED_AFTER_ORIGIN_NO_DATED_VINTAGE`.
- Missing evidence (`unavailable`) is reported separately from deliberate ablations.

### Versioned fitted artifacts

- Envelope key: `artifact:{kind}:{version}:{scoring|na}:{fitCutoff YYYYMMDD}:{availableAt compact}`.
- Eligibility at an origin requires matching kind/version/scoring, fit cutoff strictly
  before the origin known-date bound (inclusive fit cutoff stored and parsed), and
  `availableAt <= origin`. A current empirical rank map is never applied to cases that
  contributed to it or to origins before its fit cutoff.
- Legacy unversioned rows are labelled `LEGACY_UNVERSIONED_ARTIFACT` /
  `ARTIFACT_AVAILABILITY_UNKNOWN` and are ineligible as strict point-in-time artifacts where
  version/cutoff cannot satisfy the selector. The legacy Dec 15 calibration rows were
  therefore rejected for Dec 7–15 origins.
- When no archived vintage exists, replay either fits an explicitly labelled retrospective
  prefix model on earlier origin-known rows (`RETROSPECTIVE_PREFIX_FIT` /
  `RETROSPECTIVE_BLOCK_START_PREFIX_FIT`) or uses an explicitly labelled uncalibrated
  fallback (`source="uncalibrated_fallback"`, `calibrated=False`, reason
  `NO_ELIGIBLE_CALIBRATION_ARTIFACT`). No strict prospective claim is made for prefix fits.
- `predeclaration` helpers validate required frozen fields, disjoint chronological splits,
  timestamp format, sampling/lead origins/metrics/gate, and canonical SHA-256 sidecar.

### Refresh integration and production-equivalent replay

`service._refresh` now:

- Fits release calibration at the refresh origin and stores versioned artifacts with fit
  cutoff/availability time via `replay_origin.store_artifact`, while retaining legacy keys
  for compatibility.
- Stores role-HMM/priors/closing artifacts with model/scoring identity when available.
- Produces the served forecast through the shared evidence/production forecast path using
  the same origin rule, team revisions, role/closing state, context, scoring, source status
  and forecast configuration as replay.
- Persists team-game revisions with availability intervals so earlier origins can resolve
  the row that was active then.
- Snapshot serialization strips only the non-serializable/provenance-hostile `cdf` field
  and preserves origin/provenance metadata.
- Synthetic refresh regression tests verify versioned artifact release, snapshot provenance
  retention, legacy conversion and labelled uncalibrated fallback.

## 4. Frozen predeclaration and replay protocol

Because the track database already contains outcomes through 2026-12-15 and the original
Task 2/3/6/Form reports inspected those holdouts, the corrected rolling replication was
frozen now as a **retrospective audit/diagnostic** with `promotionEligible=false`. It is not
a new untouched holdout and cannot promote candidates or change defaults.

- **Main splits:** train `2025-10-21..2026-09-30`; development `2026-10-01..2026-11-30`;
  holdout `2026-12-01..2026-12-15`.
- **Module windows:** form frozen splits maintained (burn-in `2025-10-21..2025-12-31`,
  tune `2026-01-01..2026-04-30`, confirmation `2026-10-01..2026-11-30`, holdout
  `2026-12-01..2026-12-15`); joint and role evaluation subwindow `2026-12-07..2026-12-15`;
  weekly development weeks 1–7 `2026-10-20..2026-12-06`, holdout weeks 8–9
  `2026-12-07..2026-12-15`.
- **Lead origins:** per-target chronological origins with the noon-UTC rules; role/form
  block-start prefix fit origins at block start with fit cutoff strictly earlier; weekly
  week-start origin; lead days `[0, 1]` in the manifest.
- **Seed:** `20261220`; deterministic case IDs and paired seeds per module as recorded in
  `moduleSeedRules` (deployment seeds, SHA-256 selection, weekly bootstrap seed `20261219`).
- **Sampling:** deterministic per-date/week SHA-256 caps; matched IDs and exclusion reasons
  retained across arms; minimum history requirements retained.
- **Metrics and gates:** unchanged existing thresholds/gates (joint CRPS + strict beat
  Brier; weekly frozen Task 6 gate; form/role experimental comparative metrics).
- **Prior gate status:** previous failed/inconclusive gates remain inactive; any future
  promotion still requires the unchanged established gate on a correctly predeclared,
  untouched prospective holdout.

## 5. Corrected evaluation runs

Dataset facts (track DB unchanged; SHA-256
`c4e07da2315916bfa9169c382cbb3a67411bc08c8cdb41103fc13c65f0c4571e`):
42,546 appearances `2025-10-21..2026-12-15`, 70,010 appearance revisions, 3,224 team games,
10 snapshots (latest `2026-12-17T10:27:02+00:00`), 0 role events, 0 schedule revisions, 0
matchup-week boundaries, 0 opportunity features. All snapshot rows start 2026-12-16, after
the evaluated origins, so no origin snapshot was eligible and declared default weights were
used with labels. The static track DB has no `team_game_availability`/`team_game_revisions`
tables; those are created on refresh/migration, so legacy team rows are labelled as blank
availability approximations.

The replay commands used a fresh temporary SQLite backup of the track DB at
`/tmp/opencode/p1-t5-replay/db.sqlite3` (copy of the track DB, since removed after runs).

### 5.1 Joint replay (corrected)

Command (exit 0, 1m0.602s):

```bash
python3 -m fantasy_projections.joint_validation --db /tmp/opencode/p1-t5-replay/db.sqlite3 --start 2026-12-07 --end 2026-12-15 --draws 96 --max-cases 720 > /tmp/opencode/p1-t5-replay/joint.json
```

- Sample: 554 paired cases, 7 dates, 320 players, 96 draws/forecast; 585 selected before
  minimum history; excluded `INSUFFICIENT_ORIGIN_HISTORY: 26`,
  `TEAM_CHANGED_OR_ROSTER_UNAVAILABLE: 5`.
- Provenance: 7 per-date origins `2026-12-07T12:00:00+00:00`..(per date), known-date bound
  equal to target date, scoring source `predeclared_default_fallback`, scoring version
  `670b70abb9f639fd` (9-key default weights: pts/reb/ast/stl/blk/to/fg3m/oreb/dreb),
  calibration source `uncalibrated_fallback` with `NO_ELIGIBLE_ARTIFACT` (all four legacy
  `validation:...` records have fit cutoff `2026-12-15` and are ineligible/rejected as
  legacy/version-mismatch for Dec 7–15). Model fits are labelled retrospective prefix fits
  with fit cutoff one day before each origin. Approximations include blank legacy
  known_from/availability, roster unavailable, team-ID map from after-origin schedule,
  default league weights fallback, saved schedule fetched after origin without dated
  vintage, and retrospective prefix fits. Closing model unavailable.
- All four arms (`current`, `countOnly`, `joint`, `blend`) produced identical metrics:
  CRPS `5.45969`, median MAE `7.62897`, coverage50 `0.42960`, width50 `10.70253`,
  coverage80 `0.70217`, width80 `20.25505`, mean strict beat Brier `0.11706`, reference
  strict beat Brier `0.16026`. Matched `matchupCases=0`, `jointAppliedCases=0`,
  `blendAppliedCases=0`.
- Paired deltas vs current are all `0.0`. Reason: with no eligible calibration artifact the
  corrected harness selected the uncalibrated fallback for every arm (published
  `countStats: []`, shared frozen rank CDF absent, matchup disabled), so candidates did not
  receive a distinct fitted calibration/joint configuration. This is a harness/provenance
  result, not evidence of candidate equivalence.
- Gates: all three candidate gates `passed=false` with
  `DOES_NOT_STRICTLY_IMPROVE_BOTH_PRIMARY_METRICS`; default model kept
  (`defaultModelChangedByReplay=false`, `promotedCandidate=null`).

### 5.2 Weekly replay (corrected)

Command (exit 0, 1m49.104s):

```bash
python3 -m fantasy_projections.weekly_validation --db /tmp/opencode/p1-t5-replay/db.sqlite3 > /tmp/opencode/p1-t5-replay/weekly.json
```

- Sample: 2,160 selected player-weeks (1,680 development, 480 holdout); 2,083 usable
  (1,608 development, 475 holdout; usable fractions 0.95714/0.98958/0.96435); 77 excluded
  `TEAM_CHANGED_OR_ROSTER_UNAVAILABLE`. Holdout weeks 8 and 9 have 236 and 239 usable cases.
- Provenance: per-week chronological week-start origins from `2026-10-20T12:00:00+00:00`
  through week 9, known-date bound at week start; scoring version
  `670b70abb9f639fd` (9-key defaults); calibration status
  `uncalibrated_fallback:NO_ELIGIBLE_ARTIFACT`; schedule source
  `provisional_saved_schedule_week` (no stored schedule/boundary revisions). Lock-In
  decision log has 0 decisions. Limitations record saved baseline cutoff 2026-12-15
  (week 9 incomplete), no saved snapshot odds for historical dates, and retrospective
  block-start prefix fits.
- Holdout results (475 paired cases):
  - Independent default: Brier `0.111109`, reference Brier `0.138036`, CRPS `5.305720`,
    coverage50 `0.421053`, width50 `10.026000`, coverage80 `0.680000`, width80 `19.052653`.
  - Shared role: Brier `0.110109`, reference Brier `0.137910`, CRPS `5.253672`, coverage50
    `0.429474`, width50 `10.357105`, coverage80 `0.694737`, width80 `19.639600`.
  - Paired: Brier gain independent-minus-shared `0.001000` (required margin `0.002`), CRPS
    change shared-minus-independent `-0.052048` (tolerance `0.005`), shared better on 97
    cases, equal 294, worse 84.
  - Paired week-block bootstrap (2,000 resamples, seed `20261219`, weeks 8–9): point
    estimate `0.001006`, 95% interval `[0.0, 0.002012]`.
- Gates: coverage checks passed; CRPS tolerance passed; Brier improvement failed (0.001 <
  0.002); paired interval failed (lower bound not > 0). Gate passed false; decision
  `KEEP_INDEPENDENT_DEFAULT_SHARED_ROLE_EXPERIMENTAL_GATE_NOT_PASSED`; default path remains
  `independent`; challenger remains `experimental`; no odds/default changes.

### 5.3 Role replay (corrected)

Command (exit 0, 19.854s):

```bash
python3 -m fantasy_projections.role_validation --db /tmp/opencode/p1-t5-replay/db.sqlite3 --start 2026-12-07 --end 2026-12-15 --max-cases 120 --draws 120 --focus-player 1627750 > /tmp/opencode/p1-t5-replay/role.json
```

- Sample: 120 cases, 7 dates, 120 draws/forecast, 198 `roleEventsForReplay` (the stored
  `role_events` table is empty; these are origin-known trade events derived from team
  changes with `source="derived_from_team_change"`), 0 reconciled closing feature
  appearances, `closingFitAvailable=false`; exclusions `{}`.
- Provenance: block origin `2026-12-07T12:00:00+00:00`, block known-date bound
  `2026-12-07`, block fit cutoff `2026-12-06`; per-date origins for Dec 7, 8, 10, 12, 13,
  14, 15 all at 12:00 UTC; scoring version `8f694158bec8468a` (existing frozen 7-key
  role default weights); calibration `uncalibrated_fallback`; approximations include
  blank legacy known_from/availability, roster unavailable, team-ID map from after-origin
  schedule, no-origin-snapshot default league weights, saved schedule fetched after origin
  without dated vintage, and retrospective prefix fit. Unavailable: calibration artifact,
  closing model (insufficient/degenerate fit; no eligible artifact).
- All-case results:
  - `currentModel`: CRPS `4.63260`, mean minutes abs error `4.63836`, beat Brier `0.15156`,
    upper-tail loss90 `1.54113`, coverage80 `0.73333`, width80 `19.26208`.
  - `fastRole`: CRPS `4.73478` (delta `+0.10218`), minutes abs error `4.83589` (delta
    `+0.19753`), beat Brier `0.15089` (delta `-0.00068`), upper-tail loss90 `1.498` (delta
    `-0.04313`), coverage80 `0.675`.
  - `closingScenarios`: identical to `currentModel` (deltas all 0) because closing is
    unavailable and labelled.
  - `fastRoleAndClosing`: identical to `fastRole` (adds unavailable closing).
  - Focus player `1627750`: 3 cases; fastRole CRPS `5.78578` vs current `5.67236`; closing
    identical to current. Cohort (below threshold) has n=0.
- No promotion gate passed; role/closing features remain experimental and defaults unchanged.

### 5.4 Form validation replay (corrected)

Command (exit 0, 1m48.790s; output 344K):

```bash
python3 -m fantasy_projections.form_validation --db /tmp/opencode/p1-t5-replay/db.sqlite3 --output /tmp/opencode/p1-t5-replay/form.json --quiet
```

- Splits/provenance: frozen `SPLITS` confirmed (`burnInStart 2025-10-21`, `burnInEnd
  2025-12-31`, `tuneStart 2026-01-01`, `tuneEnd 2026-04-30`, `confirmationStart 2026-10-01`,
  `confirmationEnd 2026-11-30`, `holdoutStart 2026-12-01`, `holdoutEnd 2026-12-15`).
  `provenance.perDate` has 149 dates (`2026-01-01..2026-12-15`); confirmation block origin
  `2026-10-01T12:00:00+00:00` with block fit cutoffs `2026-09-30`, holdout block origin
  `2026-12-01T12:00:00+00:00` with block fit cutoffs `2026-11-30`. Models labelled
  retrospective block-start prefix fits; scoring 7-key default weights; calibration
  `uncalibrated_fallback`; common approximation/unavailable labels emitted.
- Production-equivalent baseline counts:
  - Confirmation next game: 78 cases / 78 forecast instances; 78 role applied, 0 closing
    applied, 0 matchup applied, all 78 `uncalibrated_fallback`; 2 excluded
    `TEAM_CHANGED_OR_ROSTER_UNAVAILABLE`.
  - Confirmation rest of week: 37 cases / 117 forecast instances; 117 role applied, 0
    closing, 0 matchup, all uncalibrated; exclusions 1 `INSUFFICIENT_ORIGIN_HISTORY`, 2
    team changed/roster unavailable.
  - Holdout next game: 80 cases / 80 instances; 80 role applied, 0 closing, 0 matchup, all
    uncalibrated; no exclusions.
  - Holdout rest of week: 40 cases / 98 instances; 98 role applied, 0 closing, 0 matchup,
    all uncalibrated.
  - Seed/case rules: deployment default player seed, case ID `origin|targetDate|playerId|gameId`;
    `currentModel` labelled production-equivalent replay; form arms labelled experimental.
- Holdout next-game metrics (n=80): current CRPS `4.62014`, median MAE `6.48438`, interval80
  coverage `0.67500`, beat Brier `0.13138`; formPriorRole CRPS `4.96278`, median MAE
  `7.13750`, coverage80 `0.76250`, beat Brier `0.14355`; formCurrentRole CRPS `4.60363`,
  median MAE `6.55625`, coverage80 `0.81250`, beat Brier `0.13826`; raw quarter diagnostic
  CRPS `4.61821`; formUpdatedEfficiency n=0 (unavailable).
- Holdout rest-of-week metrics (n=40): current CRPS `8.80410`, median MAE `12.46875`,
  coverage80 `0.625`, beat Brier `0.11540`; formPriorRole CRPS `10.58720`, formCurrentRole
  CRPS `9.53728`, both worse CRPS/MAE than current; formUpdatedEfficiency n=0.
- Confirmation next-game metrics (n=78) for context: current CRPS `5.65899`, coverage80
  `0.66667`, beat Brier `0.17859`; formCurrentRole CRPS `5.32439`, coverage80 `0.74359`,
  beat Brier `0.16655`; formPriorRole CRPS `5.43432`; raw diagnostic CRPS `5.70184`.
- Role holdout targets 1,659, change targets 662, persistence targets 266, persistence Brier
  `0.14423`; confirmation targets 5,790, change targets 2,794, persistence targets 5,401,
  persistence Brier `0.17154`. Holdout rate log scores (mean log score; higher/less negative
  better): fga2 form `-1.98810` vs last5 `-2.03139` and prior20 `-1.97847`; fg2 form
  `-1.39755` vs last5 `-1.40492`; fg3 form `-1.25757` vs last5 `-1.26015`; ft form
  `-1.02867` vs last5 `-1.06604` (1,488/1,337/978 targets respectively; cold-start fallbacks
  2/2/1). Efficiency alerts: 17 confirmation, 0 holdout. Updated-efficiency candidate was
  available on only 1 confirmation case and 0 holdout cases, so it is not evaluated as a
  holdout candidate. No form candidate promotion; all form/role arms remain experimental.
- Form limitations emitted: no verified on-court possessions, no shot quality/location,
  no verified assist/rebound chances, opponent defense not adjusted, no dated coach/lineup
  events, no historical status-zero conditioning, no archived injury status in replay,
  retrospective block-start prefix fits, tuning development block frozen at tune-end
  approximation, origin-known no archived calibration fallback labelled.

### 5.5 Opportunity validation

Command (exit 0, 0.932s):

```bash
python3 -m fantasy_projections.opportunity_validation --db /tmp/opencode/p1-t5-replay/db.sqlite3 --start 2026-12-01 --end 2026-12-15 --max-cases 300 --draws 200 > /tmp/opencode/p1-t5-replay/opportunity.json
```

Result: `status="unavailable"`, reason `"No opportunity_features rows found. Extract archive
features into a temporary database first."` No opportunity features were invented; the
origin-aware loader/cutoff logic is covered by bounded tests. The source CLI still reports
the pre-existing unavailable status when features are absent.

### 5.6 Bounded calibration replay smoke

An ad-hoc bounded Python invocation built origin evidence at `2026-12-09T12:00:00+00:00`
with predeclared 9-key fallback weights and called
`calibration.replay_cases(..., '2026-12-08', max_cases=120, production=True,
point_in_time=True, block_days=30, role_events=evidence['roleEvents'],
pace_by_game=evidence['paceByGame'])` (25.156s, exit 0):
96 cases, 82 players, 48 target dates `2026-10-20..2026-12-08`; per-case provenance shows
chronological target-date origins (first case origin `2026-10-20T12:00:00+00:00`, known-date
bound `2026-10-20`), production-equivalent role/context applied, closing unavailable, block
origin `2026-10-04T12:00:00+00:00`, block fit cutoff `2026-10-03`, retrospective prefix fit
labels, calibration status `uncalibrated_fallback`. This was a bounded provenance/smoke
check, not a full calibration candidate experiment.

## 6. Tests and audit coverage

New bounded regression/audit file: `fantasy_projections/test_replay_origin.py` (22 tests,
bounded fixtures/temp databases, no full refresh). Test classes cover:

- `OriginTimeAndArtifactTest`: noon-UTC rule, target-date cap, same-day and ET/UTC midnight
  exclusion; artifact cutoff/availability/version/fallback; missing artifact and unavailable
  labels; predeclaration validation and SHA sidecar; future final/corrected box score,
  later roster/schedule/boundary/injury/role/artifact changes leave earlier forecast
  identical; appearance/team revision persistence and selection; legacy blank team-game
  availability labels; production forecast matching deployed refresh on a frozen fixture;
  Doubtful/Out zero, strict Lock-In `>` tie, Sleeper bonuses, weekly config leakage fix,
  joint origin cutoff and origin-less no-leakage, weekly schedule revisions, calibration
  late-row filtering/provenance, role/joint origin cutoff fixtures, backtest origin-known
  leads/case IDs, weekly fixture contract unchanged, form tuning late-first-appearance
  league-prior regression, refresh artifact/snapshot provenance and uncalibrated fallback,
  legacy Task 8 origin-aware/invariant loaders, opportunity/role origin loaders excluding
  later corrections.
- `RevisionInvarianceTest`, `DeploymentEquivalentReplayTest`,
  `ReplayEntryPointOriginTest`, `FormTuningOriginTest`, `RefreshArtifactProvenanceTest`,
  `LegacyTask8OriginTest` cover the above grouping.

Exact final command (also run after report creation/cleanup):

```bash
cd /home/aether/Documents/fantasy/fantasy-projections-track-p1-t5-20261219-173500 && python3 -m py_compile fantasy_projections/*.py && python3 -m unittest fantasy_projections.test_form fantasy_projections.test_projections fantasy_projections.test_replay_origin -q
```

Result of the final post-cleanup run: **Ran 140 tests in 2.237s — OK** (earlier identical
pre-cleanup run: 140 tests in 2.228s — OK). That is 139 pre-existing tests plus 1 new
tuning-fallback regression test in addition to the 21 initial Task 5 tests, total 22 Task 5
tests. Earlier
smoke checks also passed for legacy Task 8 loaders, weekly week 9, joint Dec 7, role focus,
calibration replay Dec 8, synthetic refresh, backtest and opportunity valuation.

Fixes discovered while validating:

- `form_validation.tune_half_lives`: fills missing post-cutoff-first-appearance players in
  the tuning cohort with explicit league priors (resolved `KeyError '1630649'`); regression
  test added.
- `role_validation`: diagnostic closing decomposition reloads raw histories with `_load(db)`
  only for diagnostics; raw histories never enter forecast arms.

## 7. Gates, decisions, and status

| Evaluation | Corrected result | Gate / status |
|---|---|---|
| Joint | All arms identical baseline due ineligible legacy calibration / uncalibrated fallback; deltas 0; CRPS 5.45969, strict beat Brier 0.11706 | All gates false; default kept; no promotion |
| Weekly | Holdout Brier gain 0.001 vs 0.002 required; paired lower bound 0.0; CRPS improvement and coverage pass | Gate false; independent default remains; shared_role experimental |
| Role | fastRole worse CRPS/minutes; closing unavailable identical to current | No promotion; role/closing experimental |
| Form | Production-equivalent baseline; form arms mixed/worse on holdout especially rest-of-week; updated-efficiency not available on holdout | No promotion; form arms experimental |
| Opportunity | Unavailable (0 stored features) | No result; not reconstructed |

Prior failed/inconclusive gates remain inactive. No default forecast, weekly path, joint
simulator, role/closing feature, odds, or candidate status changed.

## 8. Limitations, approximations, and missing vintages

- The track DB has **no archived pre-2026-12-16 snapshots**; all origins in the evaluated
  Oct–Dec windows use explicit fallback scoring weights with provenance labels. Existing
  module default weight dictionaries differ (joint/weekly use 9-key defaults with
  oreb/dreb; role/form retain frozen 7-key defaults), so scoring versions are recorded per
  module (`670b70abb9f639fd` vs `8f694158bec8468a`). No single league snapshot was available
  to override them at those origins.
- Legacy appearance rows mostly lack `known_from` and team-game rows lack availability;
  these are labelled legacy approximations and cannot guarantee full strictness before
  revision tracking coverage.
- No archived dated schedule vintage: saved schedule fetched 2026-12-16 after evaluated
  origins, labelled `SAVED_SCHEDULE_FETCHED_AFTER_ORIGIN_NO_DATED_VINTAGE` / provisional
  saved-schedule week grouping; schedule/boundary revision tables are empty in the track DB.
- No archived role-HMM/priors/closing artifacts or reconciled closing feature rows; prefix
  fits are retrospective block/origin fits labelled as such, and closing is unavailable in
  role/form/joint/weekly replays. No historical exact roster or injury status archive is
  present (`ROSTER_AT_ORIGIN_UNAVAILABLE`, `NO_ARCHIVED_INJURY_STATUS_IN_REPLAY`).
- No `opportunity_features` rows and an empty stored `role_events` table mean opportunity
  and manual role-event analyses are limited; opportunity validation returns unavailable,
  and the role replay's 198 `roleEventsForReplay` are derived-from-team-change trade events
  with explicit provenance rather than manual role annotations.
- Joint arms all collapsed to the same uncalibrated fallback config; this run cannot
  discriminate joint/count/blend candidates and must not be interpreted as evidence they
  are equivalent.
- Retrospective predeclaration is not untouched prospective evidence; all results are
  diagnostic, `promotionEligible=false`. Future promotion requires a future untouched
  predeclared holdout passing the unchanged gate.
- Original Task 8 experiments retain legacy APIs/report keys and their origin-less loaders
  return the current appearances grading store with explicit labels; they do not claim
  strict point-in-time reconstruction without an origin.

## 9. Handoff API

Shared helpers exported by `fantasy_projections.replay_origin`:

- Time/origin: `origin_for_day`, `origin_midnight`, `parse_timestamp`, `iso_timestamp`,
  `known_date_bound(origin, target_date=None, policy="strict"|"refresh")`,
  `information_cutoff`.
- Paired identity: `case_id(origin, target_date, player_id, game_id)`,
  `deployment_seed(player_id)`, `paired_seed(*parts)`.
- Evidence: `class EvidenceIndex`, `build_origin_evidence(...)`, `events_for_origin`,
  `resolve_team_id`, `resolve_target_team`, `load_outcomes`, `attach_production_models`,
  `production_forecast`.
- Artifacts: `make_artifact`, `artifact_key`, `store_artifact`, `parse_artifact_record`,
  `list_artifact_records`, `evaluate_artifact_eligibility`, `select_artifact`,
  `select_artifact_from_records`, `uncalibrated_config`, `weights_and_meta_from_snapshot`.
- Predeclaration: `validate_predeclaration`, `load_predeclaration`, `canonical_sha256`.

Specific consumers:

- **Task 1 (form signals vs production-equivalent Lock-In forecasts):** use
  `build_origin_evidence` and `production_forecast` for the `currentModel` baseline with
  matched per-date origins, case IDs and deployment seeds; keep form/role arms as explicit
  ablations; any future promotion needs a new untouched predeclared holdout passing the
  frozen gate. Current corrected form results are in section 5.4.
- **Task 6 (absence candidate postgame evidence):** use
  `absence_pilot.load_store(origin=...)` plus `EvidenceIndex`/`resolve_target_team` so
  pre-target rows are origin-known only, load actual outcomes separately for grading, and
  retain labels for blank legacy availability/known_from; origin-less calls are grading
  store only.
- **Task 7 (joint simulator configurable channels):** consume the corrected
  `joint_validation` artifact selection path (`select_artifact`/`build_origin_evidence`)
  so candidate reruns cannot use post-origin calibration; rerun the joint replay through
  the shared harness with matched case IDs/seeds. Do not infer promotion from the current
  zero-delta run; legacy calibration is ineligible until a versioned vintage is stored.
- **Task 11 (advanced basketball stats):** expose availability/known-from fields and pass
  them through `EvidenceIndex`; report missing stats as `unavailable` with approximation
  labels and restrict features to origin-known rows (`known_from <= origin`, target-date
  bound). Use shared `case_id`/`deployment_seed` and outcome separation.
- **Task 12 (reconciled closing-stint data):** persist closing features with known-from /
  availability intervals and closing model artifacts via
  `store_artifact(kind="closing_model", fit_cutoff=..., available_at=..., model_version=...,
  scoring_version=...)`; `production_forecast` and `role_validation` already accept
  `closingProbabilityApplied` when available and label unavailable otherwise. Backfill
  reconciled rows before claiming closing coverage.
- **Task 14 (calibration by time until tipoff):** use the origin time/issue timestamp and
  `select_artifact(kind="calibration", ...)` requiring fit cutoff strictly before the
  known-date bound and availability <= issue; fit lead-bucket versions on earlier disjoint
  dates, store versioned artifacts with pooled fallback, grade outcomes separately, and
  apply accepted calibration through full score distributions in `production_forecast`
  while preserving scoring/model/version identity. Reuse predeclaration helpers/sidecar.
- **Part II Task 1 (shared point-in-time feature data/model-testing contract):** reuse
  `origin_for_day`, `known_date_bound`, `EvidenceIndex`/`build_origin_evidence`,
  `load_outcomes`, `case_id`, `deployment_seed`/`paired_seed`, canonical JSON/hash and
  predeclaration validation; keep case records (origin/player/game/scoringVersion) separate
  from outcomes; use the bounded fixtures in `test_replay_origin.py` as audit patterns
  (same-day final corrections, trade/team changes, sparse history, alternate scoring,
  lead-horizon non-leakage).

## 10. Files changed in the track copy

- Added: `fantasy_projections/replay_origin.py`,
  `fantasy_projections/test_replay_origin.py`,
  `implementation/part-1-task-5-replay-audit-predeclaration-20261220-043607.json` and
  `.sha256`, this report.
- Modified: `fantasy_projections/model.py`, `service.py`, `calibration.py`, `backtest.py`,
  `joint_validation.py`, `weekly_validation.py`, `role_validation.py`,
  `form_validation.py`, `opportunity_validation.py`, `thin_history.py`, `short_game.py`,
  `absence_pilot.py`.
- Unchanged: `plan/`, all pre-existing `implementation/*.md` reports, `data/` SQLite
  database (SHA-256 `c4e07da2315916bfa9169c382cbb3a67411bc08c8cdb41103fc13c65f0c4571e`),
  and `fantasy_projections/fixtures/task6/predeclared_criteria.json` / existing weekly
  constants (`WEEKLY_GATE`, `WEEKLY_VALIDATION_VERSION="weekly-validation-1"`,
  `criteriaVersion task6-weekly-path-gate-1`, `frozenAt 2026-12-19T11:14:58Z`).
- The track copy is not a git repository; no commits or pushes were made.

## 11. Cleanup and final verification

- Removed `/tmp/opencode/p1-t5-replay` and `/tmp/opencode/p1-t5-smoke` after capturing
  results in this report; all `/tmp/opencode/p1-t5-*` temporary artifacts were cleaned.
- Track SQLite DB hash verified unchanged `c4e07da2315916bfa9169c382cbb3a67411bc08c8cdb41103fc13c65f0c4571e`
  and main workspace files untouched.
- Predeclaration sidecar validated with `replay_origin.load_predeclaration`.
- Final `py_compile` + full test command passed (`140 tests OK`). No blockers remain.
