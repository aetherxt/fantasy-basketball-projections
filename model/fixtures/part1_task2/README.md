# Part I.2 synthetic fixtures (`model/fixtures/part1_task2/`)

Regenerate with:

```sh
PYTHONDONTWRITEBYTECODE=1 model/.venv/bin/python model/fixtures/part1_task2/build_fixtures.py
```

The fixtures are entirely synthetic (confirmation block, trigger `2026-01-10`,
H24-equivalent lead-1 targets on `2026-01-12/14/16/18/20`, origins 12:00 UTC at
target-1).  They are consumed by `tests/test_episode_grade.py` through
`model/test_episode_grade.py`; nothing in production reads them.

## `episode_fixture.json`

15 episodes x 2 arms (`hmm_current`, `online_update`), 80 candidate target rows
(5 selected per episode plus ineligible rows), 77 outcome rows.

| Player | Episode | Scenario |
| --- | --- | --- |
| 900001 | roleExpansion, minutes trigger | durable expansion; `hmm_current` alerts at target 1 and sustains; `online_update` never alerts -> missed sustained change. Also carries a pre-trigger-unknown target row (origin date == trigger date), a lead-3 row and a sixth target date (all ineligible), plus DNP/pending rows skipped inside follow-up. |
| 900002 | roleExpansion, minutes trigger | isolated spike: `hmm_current` alerts at target 1; 5 follow-up appearances average 17 min / 5.5 opp -> false alert. |
| 900003 | roleExpansion, minutes trigger | repeated origins: three candidate rows for target `2026-01-12` (origins 12:00Z, 12:00Z, 18:00Z). The latest origin's forecast (21/8.5) does not qualify, so the single alert is target ordinal 2 (`2026-01-14`, elapsed 3 days, target elapsed 4 days). |
| 900004 | roleExpansion, minutes trigger | late/corrected final: third follow-up appearance is provisional `r1` (known 01-16) and corrected authoritative `r2` (known 01-20); also a `pending` and a `missing` row. Default latest -> mean 27.0/11.0 sustained (partial 3-4); `label_as_of=2026-01-18` -> provisional r1 counted -> mean 23.67 not sustained; authoritative-only at that snapshot -> 2 observed -> censored. |
| 900005 | roleExpansion, minutes trigger | DNP handling: 3 observed appearances + 3 verified DNPs -> partial 3-4; DNP rows counted and skipped, never zero-filled. |
| 900006 | roleExpansion, minutes trigger | censored follow-up: 2 observed (<3) with an alert -> `alertsOnCensoredFollowup=1`, never counted as a false alert. |
| 900007 | roleExpansion, minutes trigger | missed sustained change: `hmm_current` usable forecast 20/8 -> no alert; `online_update` 26/9 -> alert; follow-up sustains. |
| 900008 | roleExpansion, minutes trigger | sustained change; `online_update` has no usable forecast -> coverage gap (`sustainedEpisodesNoUsableForecast`), not a missed change. |
| 900009 | roleExpansion, opportunity trigger | alert on the opportunity channel only; follow-up minutes 15.6 (not sustained) and opportunities 7.4 >= 5*1.15 (sustained): primary AND false, `sustainedEither` true, alert-channel sensitivity true. |
| 900010 | roleContraction, minutes trigger | contraction alert and symmetric persistence; contrasts with `online_update` which never alerts. |
| 900011 | oneGameSpike | control event; `hmm_current` alerts and is false; `online_update` does not alert. |
| 900012 | stableRole | no-change pseudo-event; `hmm_current` usable/no alert but follow-up sustains -> missed; `online_update` alerts and sustains. |
| 900013 | hotShootingTrigger | `hmm_current` alerts (minutes only) -> false. |
| 900014 | overtimeTrigger | both arms alert and are false. |
| 900015 | teammateAbsenceOpening | `hmm_current` alerts and is false; `online_update` does not alert. |

## `case_level_fixture.json`

31 label rows (some cases carry two label revisions) and 2 arms. Covers the
original Task 2 case-level metric and early-response table:

* E1 (player 910001): expansion episode with 5 horizons; `hmm_current` meets
  the +2.0 early movement criterion at horizon 1 and has 5 upward revisions
  with 1 false breakout; `online_update` meets at horizon 2 and has its
  horizon-5 forecast absent (unusable).
* E2 (player 910015): contraction episode; `hmm_current` meets at horizon 1,
  `online_update` at horizon 2.
* E3 (player 910019): never meets the movement criterion -> `censoredByH5`.
* R2 (player 910002): opportunity-trigger role case; upward via opportunity
  only; realized minutes/opportunities clear the cutoffs -> not false.
* R4 (player 910003): exact boundary case: forecast 23.0 == trailing 20 + 3,
  realized 24.0 == 20 + 4, opportunities 10.0 == 8 + 2 -> upward, not false.
* R5 (player 910004): corrected final for the same case label: `r1` (18 min,
  known 01-13) is a false breakout; `r2` (26 min, known 01-15) is not.
  Latest wins; `label_as_of=2026-01-14` pins `r1`.
* D1 (player 910011): DNP target -> excluded from case-level eligible,
  included in early response.
* P1 (player 910012): provisional-played target -> excluded from case-level
  eligible, included in early response.
* T1 (player 910013): missing trailing baseline -> excluded from eligible
  counts; increments `episodesMissingBaseline` in early response.
* W1 (player 910014): role case with empty trigger types -> channels fall
  back to either channel.
* R3 (player 910010): lead-3 role case -> excluded from the primary lead.
* C1 / O1 / H1 / TM1 / S1: one-game-spike, overtime, hot-shooting,
  teammate-absence and stable-role cases.
* A1 (player 910017): all-eligible-only early rookie.
* X1 (player 910018): one-game-spike AND role-expansion -> in `oneGameSpike`
  `all` and `roleExpansion`, excluded from `oneGameSpike` `noRoleChange`.
