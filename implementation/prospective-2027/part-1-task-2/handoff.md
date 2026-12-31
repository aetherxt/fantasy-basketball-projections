# Part I.2 handoff — role-episode grader for Part I.4

**Owner:** `i2-episode` (task-3). **Status:** implementation complete; tests pass;
retained-evidence diagnostic complete. **Activation:** none — descriptive only,
carry forward the original Task 2 decision as issued.

**Deliverables**

- Grader module: [`model/episode_grade.py`](../../../model/episode_grade.py)
  (standalone, stdlib + NumPy, import-safe; hash `fe2bab9b8fe31aaa0ce9003bd78530aee46b74f0cb835248c139950c10b7cd89`).
- Tests: [`tests/test_episode_grade.py`](../../../tests/test_episode_grade.py) with
  symlink [`model/test_episode_grade.py`](../../../model/test_episode_grade.py).
  `24` tests, all pass.
- Fixtures: [`model/fixtures/part1_task2/`](../../../model/fixtures/part1_task2/)
  (`episode_fixture.json`, `case_level_fixture.json`, `build_fixtures.py`, `README.md`).
- Retained diagnostic: [`episode-metrics.json`](episode-metrics.json),
  [`episode-tables.md`](episode-tables.md), `episode-alerts.jsonl.gz`,
  `episode-labels.jsonl.gz`, [`run_episode_diagnostic.py`](run_episode_diagnostic.py).
- Full report:
  [`implementation/part-1-task-2-role-episode-grading-20261230-202751.md`](../../part-1-task-2-role-episode-grading-20261230-202751.md).

## 1. What I.4 should call

The public API is stable (no pending renames; additive fixes only). The intended
integration path is:

```python
from model.episode_grade import (
    EpisodePolicy, build_episode_targets, build_alerts, grade_episode_alerts,
)

POLICY = EpisodePolicy(
    # --- frozen Task 2 thresholds / definitions -------------------------
    primary_lead_offset_days=1,        # retained proxy; I.4 uses isH24=True
    max_targets=5,
    horizon_mode="first_targets",      # first five eligible H24 targets after trigger
    minutes_forecast_trigger=3.0,      # upward revision trigger
    opportunity_forecast_trigger=2.0,
    minutes_realized_cutoff=4.0,       # original next-game realized cutoff
    opportunity_realized_cutoff=2.0,
    minutes_early_movement=2.0,        # original early-response criterion
    opportunity_early_movement=2.0,
    sustained_minutes_delta=4.0,       # follow-up persistence (minutes)
    sustained_opportunity_multiplier=1.15,  # follow-up persistence (opp, Task 2)
    sustained_opportunity_delta=2.0,   # reported separately (opp +2.0)
    followup_window=5,
    min_followup_observed=3,
    followup_requires_authoritative=False,  # verified played incl. provisional
    followup_season_scope="any",
    fpts_sustain_min_delta=None,       # FPTS descriptive only (no frozen threshold)
    trigger_known_rule="timestamp",    # real H24: origin >= triggerKnownAt
    label_as_of=None,                  # latest effective label revision
)

targets = build_episode_targets(episodes, case_rows, policy=POLICY)
alerts = build_alerts(episodes, targets, forecasts, policy=POLICY, arms=arms)
metrics = grade_episode_alerts(alerts, outcomes, episodes=episodes, policy=POLICY)
# optional one-shot convenience: grade_episode_endpoint(episodes, targets, forecasts, outcomes, policy=...)
```

`grade_episode_alerts` also resolves `label_as_of` itself; pass raw outcome rows
with `labelRevisionId` / `labelKnownFrom` (or `outcomeVersion` /
`revisionKnownFrom`) and the latest effective revision is used. Repeated grading
of the same revision is idempotent. `build_alerts` never receives or reads
outcomes: post-trigger outcomes are grading labels only.

### Input shapes for real H24 (Part I.4)

**`episodes`** — one row per trigger event:

| field | required | notes |
| --- | --- | --- |
| `episodeKey` | yes (explicit recommended) | unique; e.g. `role\|<playerId>\|<triggerDate>\|<triggerGameId>\|<direction>` or your canonical id. If absent: `roleEpisodeKey`/`roleEpisodeId`/`episodeId`, else built from player+triggerDate+direction. |
| `eventType` | yes | `roleExpansion`, `roleContraction`, `oneGameSpike`, `overtimeTrigger`, `hotShootingTrigger`, `teammateAbsenceOpening`, `stableRole`. |
| `playerId`, `triggerDate` (`YYYY-MM-DD`), `triggerGameId` | yes | Trigger game must be a verified finished played game. |
| `direction` | role only | `expansion` / `contraction`; controls/stable use `expansion` (or `""`). |
| `triggerTypes` | role only | e.g. `["minutes_jump_up"]`, `["opportunity_jump_up"]`, `["starter_change"]`; decides alert channels (empty -> either channel). |
| `triggerVerified`, `triggerKnownAt` | recommended | `triggerVerified=True`; `triggerKnownAt` = UTC timestamp when the trigger game's verified final was known (your label `knownFrom`). |
| `trailingMinutesMean` | yes | Frozen prior-5 mean minutes at the trigger (origin-known rows strictly before trigger). |
| `trailingOpportunityMean` | yes | Frozen prior-8 mean `fga + 0.44*fta + ast` at trigger. |
| `trailingFptsMean` | optional | Frozen prior-8 mean FPTS (descriptive; not used in binary sustained criterion). |
| `block`, `season` | recommended | `block` groups outputs (`byBlock`); `season` only used by `followup_season_scope="target_season"`. |

Freeze baselines from origin-known pre-trigger history only, e.g.
`freeze_trailing_baseline(prior_rows, trigger_date=..., trigger_game_id=...)`
(prior-5 minutes, prior-8 opportunities, prior-8 FPTS; trigger row and later rows
excluded). Never recompute from post-trigger rows.

**`targets` / `case_rows`** — candidate H24 cases for all players; pass
canonical cases (aliases accepted) with:

| field | notes |
| --- | --- |
| `caseId` (or `caseKey`) | join key to forecast records. |
| `playerId` | matching is by player; playerless rows must carry a matching explicit `episodeKey`. |
| `targetDate`, `origin` (UTC), `originDate` (optional) | `origin` is the timestamp tested against `triggerKnownAt`. |
| `isH24: True` or `primaryLead: True` | preferred real-H24 flag (else `leadOffsetDays == 1`). |
| `roleForecastIndex` | optional; only used by the `forecast_index` sensitivity (original eligible set). |
| `block`, `season` | `block` is copied to `alertTargetBlock`; `season` for target-season follow-up sensitivity. |

Eligibility: primary H24 target, `targetDate > triggerDate`, and the origin knows
the trigger: with `trigger_known_rule="timestamp"` or `"auto"` + `triggerKnownAt`
+ origin timestamp, `origin >= triggerKnownAt`; otherwise the Task 2 verified
date rule `triggerDate < originDate`. **Use `trigger_known_rule="timestamp"` for
real H24** — a target-1 trigger game that finishes after a tipoff-24h origin must
not be eligible, and the date rule would wrongly accept it. `origin` should be
the evidence cutoff you are testing trigger knowledge against (the common input
origin / `scheduledOriginUtc`, or actual publication if the protocol tests that;
document which). Ensure `origin < tipoff` in capture; the module checks
`targetDate > triggerDate` only.

Per episode, targets are deduplicated by target date: explicit
`selected`/`primaryTarget` flags win, then the **latest origin** (your "latest
common eligible origin in the slot" rule), then smallest `caseId`; target dates
are ordered ascending and capped at `max_targets=5`. With
`horizon_mode="first_targets"` do **not** restrict to `roleForecastIndex <= 5`:
target #5 may have a higher index when a newer appearance is known. Use
`horizon_mode="forecast_index"` only as a sensitivity.

**`forecasts`** — mapping `arm -> {caseId: {"usable": bool, "minutesMedian": float,
"meanOpportunity": float}}` (`meanOpportunity = fgaMean + 0.44*ftaMean + astMean`).
`usable=True` only for verified serving outputs (present, finite draws, not
fallback/unavailable). `build_alerts_from_forecasts(episodes, forecast_rows, ...)`
is available when forecast rows carry the target metadata; explicit summaries are
recommended. Missing rows for an arm are treated as unavailable for that target.

**`outcomes`** — final labels, grading only:

| field | notes |
| --- | --- |
| `outcomeId` (unique), `playerId`, `gameId`, `targetDate`, `season` | canonical outcome identity. |
| `state` / `outcomeState` | canonical: `authoritative_played`, `provisional_played`, `verified_dnp`, `pending`, `missing`. `verified_played` alone is treated as provisional unless `authoritative: True`. |
| `minutes`, `fga`/`fta`/`ast` (or `opportunities`), `fpts` | opportunities = `fga + 0.44*fta + ast`; `fpts` optional (box FPTS; authoritative exact, descriptive proxy for provisional). |
| `labelRevisionId` + `labelKnownFrom` (or `revisionId`/`revisionKnownFrom`) | optional; latest `(knownFrom, input order)` wins; `label_as_of` pins a snapshot. Conflicting payloads sharing an explicit revision id raise `LabelRevisionConflict`. |

Follow-up window = next five **verified played** appearances strictly after the
trigger (authoritative + provisional by default; provisional rows have verified
participation/minutes/box but pending discipline scoring). DNP rows are skipped
and counted, never treated as zero; pending/missing rows are skipped and counted;
< 3 observed -> censored and excluded from false-alert/missed-change rates; 3-4
observed -> `partial` (reported separately); 5 -> `complete`. Use
`followup_requires_authoritative=True` only for the original Task 2
authoritative-only sensitivity (much heavier censoring: 87/1398 role-expansion
episodes censored vs 30/1398 in the retained diagnostic).

### Outputs I.4 can wire into the protocol

`metrics["allBlocks"][eventType]["arms"][arm]` and
`metrics["byBlock"][block][eventType]["arms"][arm]` contain:

- `forecastCoverage`: episodes with eligible targets / usable forecast / evaluable
  with usable forecast; target rows.
- `alerts`: alerts count, `alertsWithEvaluableFollowup`,
  `alertsOnCensoredFollowup`, `alertsOnMissingBaseline`, alert rates.
- `falseAlerts`: `falseAlerts`, `trueSustainedAlerts`, `evaluableAlerts`,
  `falseAlertRateAmongEvaluableAlerts` (primary; censored follow-up excluded and
  never counted false), `falseAlertRateAmongAllAlerts`, plus
  `sensitivityEitherChannel` and `sensitivityAlertChannel`.
- `sustainedDetection`: `sustainedEpisodes`,
  `sustainedEpisodesWithUsableForecast`, `missedSustained`,
  `missedRateAmongSustained` (denominator = sustained & usable forecast; episodes
  with no usable forecast are coverage gaps, not misses), `sustainedEpisodesNoUsableForecast`,
  plus either-channel equivalents.
- `byFollowupCompleteness`: `complete5` and `partial3to4` blocks with the same
  alert/false/sustained/missed counts.
- `responseDelay`: target ordinal, forecast index, elapsed days (origin date minus
  trigger date, the original early-response definition), target elapsed days,
  distributions, medians among true/false alerts, cross-block alert count,
  channel mix.
- `episodes` (per event type, arm-independent): episode counts, follow-up
  observed distribution, complete/partial/censored, baseline availability,
  sustained breakdown (`sustained`, `notSustained`, `sustainedEither`,
  `sustainedMinutes`, `sustainedOpportunity`, `sustainedOpportunityDelta`,
  `sustainedBoth`, `sustainedMinutesOnly`, `sustainedOpportunityOnly`), and
  `followupStateCounts` (authoritative/provisional observed, DNP/pending/missing/
  other skipped, episodes with DNP skips).

Primary sustained label = minutes `>= trailing + 4.0` AND (when the opportunity
baseline is finite) mean follow-up opportunities `>= trailing * 1.15`, matching
the frozen Task 2 episode-overreaction definition; `sustainedEither` (OR) and the
`+2.0` opportunity-delta channel are reported separately. Contraction is
symmetric. Per-channel flags and the FPTS delta are on each label row.

## 2. Suggested decision rule (descriptive; no new activation)

- **Carry forward the original result and decision as issued.** Original Task 2
  case-level role-expansion false-breakout gate (`<=25%`) failed for every arm on
  both gate blocks (reproduced exactly here: confirmation `hmm_current`
  295/474 = 62.2%, `online_update` 216/362 = 59.7%, range 56.7–62.2%; final
  validation `hmm_current` 270/394 = 68.5%, `online_update` 209/317 = 65.9%,
  range 65.4–71.6%). No candidate earned a prospective test;
  `activationAllowed=false`; `quarter-role-closing-6` serving unchanged.
- **The new sustained-expansion endpoint is descriptive on retained evidence.**
  All arms' false-alert rates among evaluable alerts are far above the original
  25% tolerance: role-expansion `hmm_current` 422/638 = 66.1%, `online_update`
  334/508 = 65.7%, best arm `recent_workload` 380/625 = 60.8%, `hmm_role_off`
  62.3%. Even the most lenient sensitivity (`sustainedEither`, OR across
  minutes/opportunity) leaves every arm at 29.9–34.1%; alert-channel-consistent
  persistence leaves 36.3–40.4%. Contraction: 47.3–53.2%. Controls: one-game spike
  55.8–60.1%, overtime 73.6–83.2%, hot shooting 72.4–82.1%, teammate absence
  64.2–74.3%, clean stable role 63.4–77.7%. Response delay does not separate arms
  (median 2 days, median target ordinal 1). Missed-sustained rates differ
  (`recent_workload` 22.7%, `hmm_current`/`hmm_dispersion`/`hmm_role_off` 30.6–31.9%,
  `online_update` 45.1%, `pooled_fixed` 55.5%) but no absolute recall threshold is
  justified by a retrospective diagnostic with 317 sustained episodes.
- **If the protocol must predeclare a gate for this endpoint**, the only
  defensible shape consistent with earlier evidence is: (i)
  `falseAlertRateAmongEvaluableAlerts <= 0.25` per arm (same tolerance as the
  original gate, not looser); (ii) `missedRateAmongSustained` not worse than
  `hmm_current` on the matched episode set; (iii) predeclared per-arm minimum
  denominators (e.g. `>=50` evaluable alerts and `>=50` sustained episodes with a
  usable forecast); small cohorts descriptive; censored follow-up excluded and
  reported; (iv) both confirmation and final-validation blocks pass. Under
  retained evidence every arm fails (i), so the honest recommendation for I.4 is
  to keep the new endpoint **secondary/descriptive** and **not** to invent an
  activation approval or a new candidate pass. A prospective pass would first
  require a trigger rule that lowers the overreaction rate (a
  persistence-confirmed trigger or change detector), as the original Task 2
  summary also concluded.

## 3. Retained-evidence numbers for I.4 context

Retained Task 2 predictions cover confirmation, final validation and diagnostic
blocks only; development has no forecast rows. Evaluated role episodes are those
whose trigger date is in confirmation (922 expansion / 626 contraction) or final
validation (476 / 453); 1,019 development/warm-up-triggered role episodes are
excluded (no retained forecasts), and 138 manifest role episodes appear only at
non-primary leads. No trigger dates fall in the diagnostic block because replay
rows dated 2026-12-16+ are not origin-known.

Role expansion (all blocks, 1,398 episodes; 1,368 evaluable; 317 sustained; 30
censored; 25 partial 3–4; 1,343 complete):

| Arm | alerts | eval alerts | false | false rate (eval) | false rate (either) | sustained w/ usable | missed | missed rate |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `hmm_current` | 651 | 638 | 422 | 66.1% | 33.5% | 317 | 101 | 31.9% |
| `hmm_role_off` | 598 | 584 | 364 | 62.3% | 30.1% | 317 | 97 | 30.6% |
| `hmm_dispersion` | 659 | 646 | 426 | 65.9% | 34.1% | 317 | 97 | 30.6% |
| `recent_workload` | 640 | 625 | 380 | 60.8% | 29.9% | 317 | 72 | 22.7% |
| `pooled_fixed` | 419 | 411 | 270 | 65.7% | 33.8% | 317 | 176 | 55.5% |
| `online_update` | 521 | 508 | 334 | 65.7% | 33.1% | 317 | 143 | 45.1% |

Sensitivity: original eligible set (`horizon_mode="forecast_index"`) is nearly
identical (e.g. `hmm_current` 651 alerts, 421/638 = 66.0% false, 100/317 missed);
authoritative-only follow-up censors 87/1,398 episodes and gives `hmm_current`
423/621 = 68.1% false, 85/283 = 30.0% missed.

Parity: case-level original metric matches the frozen scorecard exactly on all
312 block×cohort×subset×arm checks (0 integer/weight/rate mismatches; max rate
difference 0.0), including the development block's eligible counts and zero
usable/upward/false counts; early-response matches exactly on all 48
block×direction×arm checks. Frozen baselines recomputed from outcomes match the
Task 2 label baselines for 100% of compared episodes (role minutes 2,477/2,477,
opportunities 2,466/2,466 plus 11 null agreements); follow-up counts match the
case-manifest role episodes for 2,477/2,477 evaluated episodes.

## 4. Open issues for I.4

- The trigger-known eligibility for real H24 must use `triggerKnownAt` +
  timestamp (`trigger_known_rule="timestamp"`), not the retained date proxy;
  make sure the timestamp is the verified trigger final's `knownFrom` and `origin`
  is the evidence cutoff the protocol declares.
- Decide and freeze `followup_season_scope` (`"any"` default vs `"target_season"`),
  `followup_requires_authoritative` (primary False), and whether the endpoint is
  descriptive-only (recommended) or carries a predeclared gate.
- Retained evidence has no pending/missing outcome rows (the outcomes manifest is
  final); DNP skipping is exercised on real data (15,600 DNP rows skipped), while
  pending/missing handling is exercised by the synthetic fixture/tests.
- The retained replay database has no origin-known final rows for 2026-12-16+, so
  late-December triggers could not be evaluated; prospective capture does not
  have this limitation.
- No frozen trailing FPTS baseline exists in the Task 2 labels; a descriptive
  prior-8 box-score FPTS baseline is computed (authoritative exact, provisional
  pending discipline evidence) and kept out of the binary sustained criterion
  (`fpts_sustain_min_delta=None`).
- Cross-season episodes (April 2026 triggers whose next targets/follow-up are in
  the 2026-27 season) are labelled by the literal next-five-verified-played rule;
  the final validation block includes both trigger-season and next-season
  episodes. Report block attribution by trigger date (as done here) in the
  protocol.
