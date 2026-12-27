# Model evaluation status (2026-12-27)

This note records what was re-checked for the active model-evaluation goal. No
code, model default, scoring rule, candidate artifact or database row was
changed.

## Current data and evidence

- Main database: `data/player-projections.sqlite3`, SHA-256
  `3b8ae1819d50515bc90b14da9da36d4eda9c64871c50eab850010fc5bb916693`.
  It contains 42,546 `appearances` rows dated 2025-10-21 through 2026-12-15,
  70,010 `appearance_revisions` rows and 3,224 `team_games` rows. The dated
  evaluation inputs remain absent: `schedule_revisions=0`,
  `team_game_revisions=0`, `opportunity_features=0`,
  `player_advanced_features=0`, `team_advanced_features=0`,
  `team_game_availability=0`, `closing_evidence=0`, `role_events=0`,
  `scorecard_records=0` and `lock_in_decisions=0`.
- There are ten saved `snapshots`, all published from 2026-12-16T11:14:37Z
  through 2026-12-17T10:27:02Z. Their target dates reach 2026-12-18, and their
  result sections still end 2026-12-15. These are saved pre-tip forecasts in the
  confirmation window but have no verified confirmation outcomes to grade.
  The final holdout window (2027-02-01 through 2027-03-31) is entirely in the
  future as of the current date.
- The current read-only probe output is
  [`evaluation-run-20261227/a09d-real-blockers-20261227.json`](evaluation-run-20261227/a09d-real-blockers-20261227.json).
  It again reports `authoritativeClaim=false`, `activationAllowed=false` and
  the missing-evidence blockers: no authoritative historical origin
  roster/schedule revisions, closing/advanced/opportunity/injury archives,
  final status evidence, verified required discipline for all rows, current
  contract real fold heads, genuine earlier OOF packages, earlier outcome
  revisions at the fold cutoffs, or a released whole-line comparator.

## Archived full feature dataset

The completed-work archive contains the full 2026-12-20 prepared dataset, not
only its audit summary. Its ZIP members were streamed and re-hashed against the
recorded dataset audit:

| File | Bytes | SHA-256 |
| --- | ---: | --- |
| `manifest.json` | 47,223 | `a8614d05e43d4a95332182bb51cdac117fd35ba358cc35909cef03026843eb5b` |
| `cases.jsonl.gz` | 17,634,427 | `023640db00c164db5e9598c7fb250b08c7fd4b91c3da58dc4d5164ace87c71c3` |
| `features.npz` | 58,606,468 | `7d9c8c312892abc36b158699d9b67cc0b047302c8a2f5407cfdad01962455ab5` |
| `outcomes.jsonl.gz` | 1,212,093 | `c0d0c308f0adfdcfa2684b8b606026e22c13092e0818377ab2db67d3ae3bdecc` |

That dataset is `part2-task1-feature-dataset-1` / `pit-ml-features-1`: 127,638
cases and 42,546 outcomes with the old training, development and reserved
diagnostic split. Feature version `pit-ml-features-1` is explicitly retired as
leaked. The dataset cannot supply the current contract
(`part2-task1-feature-dataset-2` / `pit-ml-features-2`, origin-only inputs and
validated per-case provenance) or authoritative earlier outcome revisions.
Recovering it does not make genuine earlier-fold component OOF evidence
available.

## Consequence for the evaluation

The frozen protocol requires genuine earlier out-of-fold distributions for
folds 1-4, a true released whole-line comparator on the same canonical cases,
and separate confirmation and untouched holdout outcomes. None can be produced
from the available authoritative inputs. In particular:

1. The archived real dataset has retired leaked features and no current-contract
   provenance, so it is diagnostic retrospective material only.
2. Current history rows have no authoritative origin-known roster/schedule
   revisions, and all historical appearance and team-game revisions carry
   blank or post-origin availability. Fit labels therefore cannot be resolved at
   the earlier fold cutoffs as authoritative evidence.
3. Confirmation outcomes are absent through 2026-12-15; the holdout block has
   not occurred.
4. The existing 1,268-case matched benchmark is a seven-week development
   diagnostic against the recent-score reference, not against the released
   model. The existing task 8 result remains inactive with
   `activationAllowed=false`.

The existing implementation therefore continues to fail closed for
authoritative real fits. Completing the requested model comparison requires new
authoritative historical source revisions and later protected outcomes. The
released default remains unchanged and no candidate may be activated from the
available diagnostic evidence.

## Reproduction checks

```bash
cd /home/aether/Documents/fantasy/fantasy-projections
sha256sum data/player-projections.sqlite3
PYTHONDONTWRITEBYTECODE=1 fantasy_projections/.venv/bin/python -m fantasy_projections \
  ml a09d-real-blockers --db data/player-projections.sqlite3 \
  --output implementation/evaluation-run-20261227/a09d-real-blockers-20261227.json
```

The archive member digests were verified by streaming the four dataset members
from `implementation/artifacts/historical-work-archive/completed-work.zip`
through SHA-256 and comparing them with the recorded dataset audit. A direct
`ml corrected-audit` attempt did not produce authoritative evaluation evidence;
the full run stopped on the non-authoritative training-label snapshot
validation, and a bounded diagnostic attempt timed out without writing an
output. No result from those attempts is used as evaluation evidence.
