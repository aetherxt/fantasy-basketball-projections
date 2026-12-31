# Part I.2 — Test role-episode grading: implementation and retained diagnostic

**Task:** [plan/tasks.md Part I.2](../plan/tasks.md) · **Owner:** `i2-episode` (task-3)
**Report created (UTC):** 2026-12-30T20:27:51Z
**Status:** implementation complete, tests pass, retained-evidence diagnostic
complete. **Activation:** none — new endpoint is descriptive only; carry forward
the original Task 2 decision as issued (no candidate earned a prospective test,
`activationAllowed=false`, serving `quarter-role-closing-6` unchanged).

## 1. Deliverables

| Deliverable | Path |
| --- | --- |
| Grader module (standalone, stdlib + NumPy, import-safe) | [`model/episode_grade.py`](../model/episode_grade.py) (`fe2bab9b8fe31aaa0ce9003bd78530aee46b74f0cb835248c139950c10b7cd89`) |
| Tests (24 tests, all pass) | [`tests/test_episode_grade.py`](../tests/test_episode_grade.py) + symlink [`model/test_episode_grade.py`](../model/test_episode_grade.py) |
| Synthetic fixtures + generator + README | [`model/fixtures/part1_task2/`](../model/fixtures/part1_task2/) (`episode_fixture.json` `8a3f888b…`, `case_level_fixture.json` `a48dbe6d…`, `build_fixtures.py`, `README.md`) |
| Retained diagnostic (compact JSON, tables, alert/label audit rows, runner) | [`implementation/prospective-2027/part-1-task-2/`](prospective-2027/part-1-task-2/) — `episode-metrics.json` (`cb3d95ed…`), `episode-tables.md` (`d827f64c…`), `episode-alerts.jsonl.gz` (`5693e698…`), `episode-labels.jsonl.gz` (`52bf2bc7…`), `run_episode_diagnostic.py` (`1d836f66…`) |
| I.4 handoff | [`implementation/prospective-2027/part-1-task-2/handoff.md`](prospective-2027/part-1-task-2/handoff.md) |

No frozen Task 2 evidence, `implementation/scripts/eval_online_20261230_grade.py`,
`model/online_cohorts.py`, `plan/tasks.md`, `plan/plan.md` or other agents' files
were modified. No commit/push was made. Retained raw draws
(`predictions-merged.npz`, 1.75 GB) were read once per arm into summaries; scratch
caches under `/tmp` were removed (see §8).

## 2. Public API and field definitions

`model/episode_grade.py` exposes (all stable; additive fixes only):

- **Policy:** `EpisodePolicy`, `DEFAULT_POLICY`, `policy_dict`.
- **Keys/labels:** `role_episode_key`, `role_direction`, `role_trigger_types`,
  `role_channels_for_types`, `episode_event_type`, `classify_forecast_row`,
  `forecast_summary`, `resolve_label_revisions`, `freeze_trailing_baseline`,
  `build_followup_label`, `label_followups`, `is_primary_lead_target`,
  `origin_knows_trigger`.
- **Targets/alerts:** `build_episode_targets(episodes, targets, *, policy)`,
  `build_alerts(episodes, targets, forecasts, *, policy, arms)`,
  `build_alerts_from_forecasts(episodes, forecast_rows, *, policy, arms)`.
- **Grading:** `grade_episode_alerts(alerts, outcomes, *, episodes, policy, arms,
  event_types)` (alert table + held-out labels), `grade_episode_endpoint(...)`
  (convenience orchestration), `grade_next_game_metric(labels, forecasts, *,
  policy, blocks, arms, cohorts, include_all_leads, include_early_response)` and
  `grade_early_response(...)` (original Task 2 metric).
- **Errors:** `EpisodeGradeError`, `LabelRevisionConflict`.

Field definitions, accepted aliases and the two input contracts are documented
in the module docstring and in the handoff. Key definitions:

- **Case/target row:** `caseId`, `playerId`, `targetDate`, `origin`/`originDate`,
  `leadOffsetDays` (or `isH24`/`primaryLead`), `roleDirection`,
  `roleTriggerDate`, `roleTriggerGameId`, `roleTriggerTypes`, `roleForecastIndex`,
  `roleChange`, `roleTrailingMinutesMean`, `roleTrailingOpportunityMean`,
  `trailingMinutesMean`, `trailingOpportunityMean`, `controlTrailing*Mean`,
  control flags, `stableRole`, `outcomeState`, `actualMinutes`, `actualFga/Fta/Ast`,
  `actualFpts`, `actualOpportunities`, `caseWeight`, optional
  `labelRevisionId`/`labelKnownFrom`.
- **Forecast row:** `caseId`, `arm`, `usable` (or `present`/`status`/
  `forecastBasis`/draws), `minutesMedian` (or minutes draws),
  `meanOpportunity` (or `fgaMean`/`ftaMean`/`astMean` or opportunity draws).
  Usability mirrors the frozen Task 2 rule: present ∧ finite draws ∧ no
  `fallback` token ∧ no unavailable token in status/basis.
- **Episode row:** `episodeKey` (or `episodeId`/`roleEpisodeKey`, else
  player+triggerDate+direction), `eventType`/`cohort`, `playerId`, `triggerDate`,
  `triggerGameId`, `direction`, `triggerTypes`, `triggerKnownAt`,
  `trailingMinutesMean` (frozen prior-5), `trailingOpportunityMean` (frozen
  prior-8), optional `trailingFptsMean`, `block`, `season`.
- **Outcome label row:** `outcomeId`, `playerId`, `gameId`, `targetDate`,
  `season`, `state`/`outcomeState` (`authoritative_played`,
  `provisional_played`, `verified_dnp`, `pending`, `missing`), `minutes`,
  `fga`/`fta`/`ast` or `opportunities`, `fpts`, optional revision fields.

### H24 mapping for retained Task 2 evidence

Retained Task 2 origins are 12:00 UTC at target-1, target-3 and target-7 days.
The **primary 1-day lead (`leadOffsetDays == 1`) is the H24-equivalent proxy**
for all retained diagnostics; lead 3/7 cases are excluded from primary-lead
metrics (the module can also emit all-lead parity tables via
`include_all_leads=True`, not used here). Part I.4 real H24 capture
(origin = tipoff − 24 h, ±30 min publication) should pass `isH24=True` or
`primaryLead=True` on target rows and use `trigger_known_rule="timestamp"` with
`triggerKnownAt` = verified trigger final `knownFrom` and `origin` = the
evidence cutoff (`scheduledOriginUtc` or actual publication, as the protocol
declares). The retained date rule (`triggerDate < originDate`, the Task 2
leakage check) is **not** safe for real H24: a target-1 trigger game that
finishes after a tipoff-24h origin would be wrongly accepted; the fixture test
`test_trigger_known_timestamp_rule_for_real_h24` demonstrates the difference.

### Baseline freezing

`freeze_trailing_baseline(prior_rows, trigger_date=..., trigger_game_id=...)`
computes from **origin-known pre-trigger rows only** (strictly before the trigger
date/game): prior-5 mean minutes (requires 5 rows), prior-8 mean opportunities
`fga + 0.44*fta + ast` (requires 8 rows, each with a usable opportunity count
and positive minutes), prior-8 mean FPTS (requires 8 rows with finite FPTS).
Post-trigger rows are excluded; the trigger row itself is excluded. The diagnostic
recomputes every episode baseline from the outcomes manifest and cross-checks it
against the Task 2 label baselines: **0 mismatches** (role minutes 2,477/2,477;
role opportunities 2,466/2,466 compared + 11 null-agree; control/stable all
compared values match, with null agreement where the baseline is unavailable).
The retained Task 2 labels carry no trailing FPTS; the diagnostic computes a
descriptive prior-8 reported-box-score FPTS baseline (authoritative rows exactly
equal `score_outcome` — 0/18,624 mismatches; provisional rows are pending
discipline evidence) and keeps FPTS out of the binary sustained criterion
(`fpts_sustain_min_delta=None`).

### Sustained-expansion episode endpoint (separate from the original metric)

- **Episodes:** role trigger episodes (keyed by the labels' canonical
  `roleEpisodeKey = player|triggerDate|direction`, matching the original
  scorecard episode grouping), control events grouped by
  `(player, controlTriggerDate, controlTriggerGameId, control type)`, and
  clean stable-role pseudo-events grouped by `(player, controlTriggerDate,
  controlTriggerGameId)` among `stableRole` cases with none of the four control
  flags. Episodes are assigned to the block of the **trigger date**; only
  triggers in the evaluated prediction blocks are included. Target rows may fall
  in a later block (e.g. April triggers → October targets), which is reported as
  `alertTargetBlock` and `crossBlockAlerts`.
- **Eligible H24 target:** primary H24-equivalent case for the same player,
  `targetDate > triggerDate`, origin knows trigger (retained: `triggerDate <
  originDate`), and (primary policy) the first five distinct target dates. One
  representative case per target date: explicit `selected`/`primaryTarget` flags
  win, then the latest origin timestamp ("latest common eligible origin in the
  slot"), then smallest case id. With `horizon_mode="forecast_index"` targets are
  restricted to the original Dec role-change rule (`roleForecastIndex` 1..5) as a
  sensitivity.
- **Alert:** earliest qualifying revision among the first five eligible targets
  with a usable forecast: median minutes `>= frozen trailing minutes + 3.0`, or
  mean forecast opportunities `>= frozen trailing opportunities + 2.0` on
  opportunity trigger channels; contraction is symmetric. Role alerts use the
  trigger channels (`starter_change` → minutes; empty types → either channel);
  controls/stable use either channel. One alert row per episode and arm (including
  no-alert, no-usable-forecast and no-eligible-target rows). `alertElapsedDays`
  = alert origin date − trigger date (the original early-response definition);
  `alertTargetElapsedDays` = alert target date − trigger date; `alertForecastIndex`
  = original `roleForecastIndex` when present; `alertTargetOrdinal` = 1..5.
- **Follow-up labels:** next five **verified played** appearances strictly after
  the trigger. By default authoritative + provisional played rows count as
  observed (both have verified participation, minutes and box score; provisional
  rows only lack discipline scoring evidence); DNP rows are skipped and counted;
  pending and missing rows are skipped and counted; `<3` observed → censored
  (sustained label `None`, never a failure); 3–4 → `partial`; 5 → `complete`.
  `followup_requires_authoritative=True` reproduces the original Task 2
  authoritative-only follow-up as a sensitivity.
- **Persistence:** per channel against the frozen baseline — minutes mean
  `>= trailing + 4.0`; opportunities mean `>= trailing × 1.15` (frozen Task 2
  episode definition) and separately `>= trailing + 2.0`; FPTS descriptive (no
  binary threshold frozen). Primary `sustained` = conjunction of available
  channel criteria (matching the Task 2 episode overreaction definition);
  `sustainedEither` = OR sensitivity. Expansion uses `>=`, contraction uses
  symmetric `<=` (opportunity relative threshold `trailing / 1.15`).
- **Metrics:** `falseAlertRateAmongEvaluableAlerts` = false alerts / alerts with
  evaluable follow-up (alerts on censored follow-up are reported separately and
  never counted false); `falseAlertRateAmongAllAlerts` also reported;
  `missedRateAmongSustained` = sustained evaluable episodes with a usable
  forecast but no alert / sustained evaluable episodes with a usable forecast;
  sustained episodes with no usable forecast are coverage gaps, not misses;
  3–4 and 5-game follow-ups are reported separately; response delay and
  channel mix are reported.
- **Revision handling:** `resolve_label_revisions` groups by key, reads
  `labelRevisionId`/`revisionId`/`outcomeRevisionId`/`outcomeVersion`, filters by
  `label_as_of` against `labelKnownFrom`/`revisionKnownFrom`/`knownFrom`, selects
  the latest `(knownFrom, input order)`, collapses identical duplicates, and
  raises `LabelRevisionConflict` for conflicting payloads sharing an explicit
  revision id. Forecasts/alerts are never derived from outcomes; late or corrected
  finals only change the labels used at grading time, and repeated grading of the
  same revision is idempotent.

## 3. Original next-game metric — reproduction and parity

`grade_next_game_metric` reproduces the frozen Task 2 case-level metric:
upward revision = median forecast minutes `>= role trailing minutes + 3.0`, or
for opportunity-trigger role-expansion cases mean forecast opportunities
`>= role trailing opportunities + 2.0` (controls/stable/all: either channel;
contraction not a case-level cohort in the original false-breakout output);
false breakout = upward-revised authoritative played target with realized minutes
`< trailing + 4.0` OR realized opportunities `< trailing + 2.0`; weighted by
`caseWeight` (1/3) with unweighted counts/rates; primary 1-day lead only.
`grade_early_response` reproduces the original role expansion/contraction
early-response table: primary lead, `roleForecastIndex` 1..5, movement `+2.0`
minutes or `+2.0` opportunities, first horizon 1..5 meeting the criterion,
`censoredByH5` vs `censoredInsufficientForecasts`, median updates and elapsed
days (origin date − trigger date).

**Parity result against the frozen scorecard** (`scorecard/scorecard.json`,
SHA-256 `b322d190…`), recomputed from `predictions-merged.npz` + `case-labels.jsonl.gz`:

| Endpoint | Checks | Mismatches | Exact |
| --- | ---: | ---: | --- |
| Case-level false breakout: 4 blocks × 7 cohorts × (all, noRoleChange) × 6 arms; 8 integer fields, 4 weight sums, 7 rates each | 312 | 0 | **yes** (max abs rate difference `0.0`) |
| Early response: 4 blocks × 2 directions × 6 arms; counts, `updatesDistribution`, medians, rates | 48 | 0 | **yes** |

The development block has no retained prediction rows (87,153 of 116,325 cases in
`predictions-merged.npz`); the scorecard shows `usableCases=0`, `upward=0`,
`false=0` there and all eligible counts/early-response episode counts match
exactly. For the primary blocks the recomputation is bit-for-bit on counts and
`< 1e-12` on all rates. Example role-expansion confirmation:
`hmm_current` eligible 1,532, upward 474, false 295 (62.2%); `online_update`
eligible 1,532, upward 362, false 216 (59.7%); final validation `hmm_current`
1,081 / 394 / 270 (68.5%), `online_update` 1,081 / 317 / 209 (65.9%).
The full parity diff, per-arm/per-cohort tables and the original early-response
numbers are in `episode-metrics.json` (`caseLevelParity`, `earlyResponseParity`,
`originalNextGame`).

**Original decision carried forward as issued:** on the original case-level
role-expansion gate (`falseBreakoutRateAmongUpward <= 25%`), every arm failed on
both gate blocks. On the primary 1-day lead used by this episode report, all
arms fall in 56.7–62.2% (confirmation) and 65.4–71.6% (final validation); on all
three lead origins (the original case-level gate basis) all arms fall in
58.0–62.6% and 67.0–70.8%; the original summary quoted 60.9% / 67.0% for
`online_update` on all leads. `online_update` also
failed CRPS, minutes MAE and paired-CRS gates; `hmm_dispersion` failed on final
validation; no arm earned a prospective test; `activationAllowed=false`; serving
`quarter-role-closing-6` unchanged. This report does not revise that decision.

## 4. Retained-evidence diagnostic design

Runner: `implementation/prospective-2027/part-1-task-2/run_episode_diagnostic.py`
(one command, 76–78 s, bounded; reads the retained files directly, no persistent
cache). Inputs and hashes are recorded in `episode-metrics.json`:

| Input | SHA-256 |
| --- | --- |
| `scorecard/case-labels.jsonl.gz` (116,325 rows) | `58d4ceb446b89344e0d20a1333591efb986e12850033b05571d45b871844e301` |
| `case-manifest/outcomes.jsonl.gz` (45,075 rows) | `0aadce05137f3a51799340d0d578507d85fbe1b83987aeffa6e6615d296de5e4` |
| `case-manifest/episodes.jsonl.gz` (6,610 rows: 3,634 role + 2,976 absence) | `2b0e86888fcac7bbeb85ebe42ddebe3d3185a87dffcb670ebfbfe4839c766cc0` |
| `data/eval/20261230/online-role-updates/predictions/predictions-merged.npz` (87,153 rows, 320 draws/arm) | `1ae132e0d7d08e96faae08830fb00e8255c73acffaea856c2789700749d395f0` |
| `scorecard/scorecard.json` | `b322d190670277064095b28617285b2e33f472d91ea1c163497ca65f7bc64b83` |

- **Outcome labels:** 18,624 authoritative played, 18,623 provisional played,
  7,828 verified DNP; authoritative rows' box-score FPTS equals `score_outcome`
  exactly (0 mismatches). No pending/missing rows exist in the final outcomes
  manifest (covered by fixtures/tests only).
- **Forecast summaries:** per arm, minutes median from the 320 draws, mean
  opportunity from `fgaMean + 0.44*ftaMean + astMean`, usability recomputed from
  present/status/basis/draw finiteness; recomputed usable counts match the
  case-label `*Usable` fields exactly (0 mismatches; `hmm_current` /
  `hmm_role_off` / `hmm_dispersion` 85,537 usable each; the other arms 87,153).
- **Cohort denominators:** 2,477 role episodes are evaluated (922 expansion / 626
  contraction triggered in confirmation; 476 / 453 in final validation). Of the
  3,634 role episodes in the manifest, 1,019 were triggered in
  development/warm-up and have no retained forecasts; 138 appear only at
  non-primary leads (lead 3/7) and are outside the H24-equivalent cohort. No
  trigger dates fall in the diagnostic block: the replay DB has no origin-known
  final rows dated 2026-12-16+ (they are not origin-known before the 12-29
  observation), so late-December triggers cannot be discovered in the retained
  evidence; diagnostic-block targets belong to earlier triggers. Control events
  evaluated: one-game spike 1,298, overtime 617, hot shooting 2,052, teammate
  absence 2,579; clean stable-role pseudo-events 6,150. Excluded trigger blocks
  are counted in `cohortDenominators.excluded`.
- **Label denominators:** 15,173 episodes / 91,038 alert rows; follow-up observed
  distribution over all events: 0: 65, 1: 181, 2: 202, 3: 204, 4: 222, 5: 14,299
  (448 censored <3, 426 partial 3–4, 14,299 complete); authoritative observed
  37,773, provisional observed 35,807, DNP skipped 15,600, pending/missing skipped
  0. For role expansion (1,398 episodes): 30 censored (<3), 25 partial (3–4),
  1,343 complete; 317 primary sustained (310 both channels + 7 single-channel
  where the opportunity baseline is missing; 99 minutes-only and 286
  opportunity-only channel flags in total), 695 either-channel, 1,051 not
  sustained.
- **Cross-checks:** follow-up observed count matches the case-manifest role
  episode `followUpPlayedCount` for **2,477/2,477** evaluated role episodes. One
  manifest/key anomaly: trigger game `0022601222` (player 1627936, 2026-12-10)
  yields both a contraction (`opportunity_jump_down`) episode and an expansion
  episode once `starter_change` evidence is available in the diagnostic block;
  the manifest episode id (`role|player|date|gameId`) omits direction and holds
  only the contraction record, while the label key (`player|date|direction`, the
  original scorecard grouping) keeps both; both are evaluated and both match the
  same manifest follow-up count. This is the 3,635 vs 3,634 key difference noted
  during discovery.

### Role-expansion sustained-expansion metrics (primary: first targets)

All blocks, 1,398 episodes; 1,368 evaluable; 30 censored; 25 partial; 1,343
complete; 317 primary sustained / 695 either-channel sustained. Censored
follow-up never counts as false alert or missed change.

| Arm | alerts | evaluable alerts | false | false rate (eval) | false rate (all) | false rate (either) | false rate (alert channel) | sustained w/ usable | missed | missed rate | median elapsed d |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `hmm_current` | 651 | 638 | 422 | 66.1% | 64.8% | 33.5% | 39.8% | 317 | 101 | 31.9% | 2.0 |
| `hmm_role_off` | 598 | 584 | 364 | 62.3% | 60.9% | 30.1% | 36.5% | 317 | 97 | 30.6% | 3.0 |
| `hmm_dispersion` | 659 | 646 | 426 | 65.9% | 64.6% | 34.1% | 40.4% | 317 | 97 | 30.6% | 2.0 |
| `recent_workload` | 640 | 625 | 380 | 60.8% | 59.4% | 29.9% | 36.3% | 317 | 72 | 22.7% | 2.0 |
| `pooled_fixed` | 419 | 411 | 270 | 65.7% | 64.4% | 33.8% | 40.4% | 317 | 176 | 55.5% | 2.0 |
| `online_update` | 521 | 508 | 334 | 65.7% | 64.1% | 33.1% | 40.0% | 317 | 143 | 45.1% | 2.0 |

By block: confirmation — 922 episodes, 898 evaluable, 214 sustained; alerts
`hmm_current` 399 (387 evaluable; 251 false = 64.9%), missed 78/214 = 36.4%;
`online_update` 320 (310 evaluable; 206 false = 66.5%), missed 110/214 = 51.4%;
final validation — 476 episodes, 470 evaluable, 103 sustained; `hmm_current` 252
(251 evaluable; 171 false = 68.1%), missed 23/103 = 22.3%; `online_update` 201
(198 evaluable; 128 false = 64.6%), missed 33/103 = 32.0%. Full six-arm per-block
tables are in `episode-tables.md` / `episode-metrics.json`.

Completeness: complete 5-game episodes (1,343) — `hmm_current` 630 alerts, 416
false (66.0%), 97/311 missed (31.2%); partial 3–4 episodes (25) — 8 alerts, 6
false (75.0%), 4/6 missed (66.7%). Response delay on alerts: target ordinal 1 in
440 (68%), 2 in 85, 3 in 55, 4 in 39, 5 in 32 for `hmm_current`; median elapsed
2 days; 39 cross-block alerts and 30 alerts >30 days (April-season-end triggers
whose next eligible targets fall in the following season). Channels for
`hmm_current`: 401 minutes-only, 245 opportunity-only, 5 both.

### Controls and stable-role comparison

All blocks; episodes / evaluable / primary sustained (either-channel) and
per-arm alert, false-alert and missed rates. Full six-arm values are in
`episode-tables.md`; range summaries over the six arms are below.

| Control | episodes | eval | sustained (either) | alert count range | false rate (eval) range | best missed rate | `hmm_current` | `online_update` |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- | --- |
| one-game spike | 1,298 | 1,257 | 392 (700) | 606–854 | 55.8–60.1% | 10.5% (`recent_workload`) | 776 alerts, 455 false (60.0%), missed 89/392 (22.7%) | 683, 386 (58.3%), 116/392 (29.6%) |
| overtime trigger | 617 | 612 | 67 (174) | 173–244 | 73.6–83.2% | 29.9% (`recent_workload`) | 210, 170 (81.7%), 29/67 (43.3%) | 185, 140 (76.9%), 25/67 (37.3%) |
| hot shooting | 2,052 | 2,024 | 215 (625) | 546–752 | 72.4–82.1% | 18.6% (`recent_workload`) | 744, 583 (78.9%), 59/215 (27.4%) | 546, 409 (75.7%), 84/215 (39.1%) |
| teammate absence | 2,579 | 2,482 | 374 (835) | 727–973 | 64.2–74.3% | 22.2% (`recent_workload`) | 884, 610 (70.4%), 118/374 (31.6%) | 865, 572 (69.1%), 118/374 (31.6%) |
| clean stable role | 6,150 | 5,917 | 929 (2,097) | 1,382–3,259 | 63.4–77.7% | 23.8% (`recent_workload`) | 2,033, 1,390 (70.6%), 351/929 (37.8%) | 2,327, 1,545 (70.0%), 266/929 (28.6%) |
| role contraction | 1,079 | 1,065 | 334 (635) | 482–576 | 47.3–53.2% | 14.4% (`recent_workload`) | 521, 251 (48.6%), 69/334 (20.7%) | 574, 302 (53.2%), 68/334 (20.4%) |

Controls and stable-role episodes show at least as much overreaction as role
expansions (one-game-spike 56–60% false, stable-role 63–78%, overtime/hot
74–83%); the high false-alert rate is a property of the revision rule and the
arms, not of role episodes alone. The "either channel" sensitivity reduces false
rates to 29.9–34.1% for role expansion and 28.8–34.0% for one-game spikes but
still leaves every arm above 25%; stable-role either-channel rates are 36.1–54.8%.

### Sensitivities (role expansion)

| Variant | `hmm_current` | `online_update` | note |
| --- | --- | --- | --- |
| Primary: first five eligible targets, verified-played follow-up | 651 alerts; 422/638 = 66.1% false; 101/317 = 31.9% missed | 521 alerts; 334/508 = 65.7% false; 143/317 = 45.1% missed | 30 censored; 1,368 evaluable; 317 sustained |
| Original eligible set (`forecast_index` 1..5) | 651 alerts; 421/638 = 66.0% false; 100/317 = 31.5% missed | 524 alerts; 336/511 = 65.8% false; 142/317 = 44.8% missed | nearly identical: first five target dates align with indices 1..5 except for DNP/gap edge cases |
| Authoritative-only follow-up (original Task 2 rule) | 651 alerts; 423/621 = 68.1% false; 85/283 = 30.0% missed | 521 alerts; 333/490 = 68.0% false; 126/283 = 44.5% missed | 87/1,398 censored; 1,311 evaluable; 283 sustained |

## 5. Tests

Command (from project root):

```sh
PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 model/.venv/bin/python -m unittest model.test_episode_grade
```

Result: `Ran 24 tests ... OK`. The suite covers: durable change, isolated spike,
repeated origins (latest origin wins; one alert per episode), late/corrected
finals in both follow-up labels and case labels (`as_of` snapshot, authoritative
sensitivity, idempotent re-grade, alerts unchanged by label revisions), DNP vs
pending vs missing handling with censoring (<3) and 3–4 vs 5-game follow-up,
opportunity-channel separation and channel-consistent sensitivity, contraction,
missed sustained changes, sustained episodes with no usable forecast, all five
control cohorts, H24 timestamp vs date trigger knowledge, forecast classification
/ summaries / draws, baseline freezing excluding trigger and later rows, label
revision duplicates/conflicts/as-of, case-level boundary values (+3.0/+4.0/+2.0),
weights and early-response censoring. Unrelated baseline failures were not
investigated or fixed.

## 6. Decisions, assumptions and open issues

- **H24 proxy:** retained lead-1 = H24-equivalent; real H24 must pass
  `isH24=True` + `triggerKnownAt` + timestamp rule. See handoff §1.
- **Eligible targets:** primary "first five distinct eligible target dates after
  trigger known" over all primary cases for the player (not restricted to the
  Dec role-cohort index window; target #5 can have role index 6 when a newer
  appearance is known). The `forecast_index` sensitivity shows this changes only
  a handful of role-expansion alerts.
- **Controls/stable events:** controls grouped by trigger game and type; clean
  stable-role pseudo-events grouped by the most recent completed played game.
  Alert qualification for non-role events uses either channel, matching the
  original case-level rule for controls/stable/all.
- **Follow-up:** verified played includes provisional rows by default (verified
  participation/minutes/box; only discipline scoring pending). This matches the
  case-manifest follow-up counts exactly (2,477/2,477); the original Task 2
  episode overreaction code used authoritative-only follow-up, reported as a
  sensitivity (87 vs 30 censored role-expansion episodes; false rates +2
  percentage points for `hmm_current`).
- **Cross-season episodes:** April 2026 triggers with targets/follow-up in the
  Oct–Dec 2026 season are included and labelled by the literal next-five-verified
  rule; this is why some response delays exceed 30 days and why the final
  validation block includes trigger-season and next-season episodes. Episode
  block attribution is by trigger date; target-block mix is reported.
- **FPTS:** no frozen trailing FPTS baseline or persistence threshold exists in
  the Task 2 labels or spec; the diagnostic freezes a descriptive reported-box
  FPTS baseline (authoritative rows exact) and keeps FPTS out of the binary
  sustained criterion. If I.4 wants FPTS as a binary channel it must predeclare a
  threshold (the only frozen FPTS movement threshold in the plan is +1.5 for
  injury-return early response, which is not a persistence threshold).
- **Diagnostic block:** no origin-known final rows after 2026-12-15 in the replay
  DB, so no trigger dates fall in the diagnostic block; diagnostic-block targets
  belong to earlier triggers. Prospective capture does not have this limitation.
- **Pending/missing outcomes:** none in the retained final outcomes manifest;
  behaviour is covered by synthetic fixtures/tests (skipped and counted; never
  zero-filled; censoring applies when observed <3).
- **No activation approval:** the sustained-expansion endpoint is descriptive on
  the retained retrospective evidence. Even the most lenient sensitivity leaves
  all arms above the original 25% false-alert tolerance; no candidate earns a
  prospective test on this evidence, and the original Task 2 decision is carried
  forward as issued. Recommended shape for any predeclared I.4 rule (if the
  reviewer requires one): false-alert rate among evaluable alerts `<=25%`,
  missed rate among sustained not worse than `hmm_current`, predeclared per-arm
  minimum denominators (e.g. ≥50 evaluable alerts and ≥50 sustained evaluable
  episodes), both gate blocks; small cohorts descriptive. See handoff §2.

## 7. Commands

```sh
# regenerate fixtures
PYTHONDONTWRITEBYTECODE=1 model/.venv/bin/python model/fixtures/part1_task2/build_fixtures.py

# tests
PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 model/.venv/bin/python -m unittest model.test_episode_grade

# retained diagnostic (~76 s, writes episode-metrics.json, episode-tables.md,
# episode-alerts.jsonl.gz, episode-labels.jsonl.gz)
PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 model/.venv/bin/python \
  implementation/prospective-2027/part-1-task-2/run_episode_diagnostic.py

# optional targeted checks only
PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 model/.venv/bin/python \
  implementation/prospective-2027/part-1-task-2/run_episode_diagnostic.py --no-sensitivity
```

The diagnostic ran in 76.1 s (predictions summaries 4.6 s, original metric 33 s,
episodes/targets/alerts/metrics/sensitivities 51.8 s), peak RSS well under 1 GB
for the script; the raw 1.75 GB npz was read one arm at a time.

## 8. Cleanup and retained files

Scratch caches written during discovery (`/tmp/i2_cache.npz`, `/tmp/i2_outcomes.pkl`,
`/tmp/i2_diag.log`, `/tmp/gen_i2_fixture.py` if present) are not referenced by
the maintained commands and were removed after the final run. No temporary
worktrees, copies of the predictions npz or modified frozen evidence remain.
Durable outputs are the files listed in §1; the compact audit rows
(`episode-alerts.jsonl.gz` 2.3 MB, `episode-labels.jsonl.gz` 1.6 MB) are retained
for I.4/auditor inspection and can be regenerated from the runner in ~76 s.
