# Stage 2 live-capture rehearsal smoke report (2026-12-28)

**Status: REHEARSAL / NON-OFFICIAL.** This is the final rehearsal-only smoke
through the live source refresh and frozen three-arm serving path with the
actual source adapter. It used an explicit future origin and a simulated
publication timestamp, wrote only to
`data/eval/20261228/stage2-live-capture-smoke-2/`, and did not publish to
`data/eval/prospective-2027/confirmation/` or `holdout/`. No outcome was graded
or inspected; the prepared outcomes file is empty and no protected outcome was
opened.

## Command

```bash
cd /home/aether/Documents/fantasy/fantasy-projections
PYTHONDONTWRITEBYTECODE=1 fantasy_projections/.venv/bin/python \
  implementation/scripts/stage2_live_capture_20261228.py \
  --mode capture --rehearsal \
  --origin 2026-12-29T00:00:00Z \
  --target-date 2026-12-29 \
  --rehearsal-published-at 2026-12-29T00:00:00Z \
  --verify-all \
  --working-db data/eval/prospective-2027/working/coverage.sqlite3 \
  --store-root data/eval/20261228/stage2-live-capture-smoke-2/store \
  --run-root data/eval/20261228/stage2-live-capture-smoke-2/runs
```

## Run and timing

- Run directory: `data/eval/20261228/stage2-live-capture-smoke-2/runs/20261228T124929001495Z`
- Run started: `2026-12-28T12:49:29.001492Z`
- Source refresh: issued `2026-12-28T12:49:29.932622Z`, finished
  `2026-12-28T13:23:03.340892Z`, elapsed **2,013.408 s (33.6 min)**.
- Actual serving: `13:23:49.000414Z` to `13:25:06.901010Z` (about 78 s).
- Run finished: `2026-12-28T13:25:08.377873Z`.
- Rehearsal origin: `2026-12-29T00:00:00Z`; simulated publication:
  `2026-12-29T00:00:00Z` (`publishedAtSource=rehearsal_simulated`); actual
  store event recorded `2026-12-28T13:25:08.325180Z`.
- Source retrieval latest: `2026-12-28T13:23:03.340892Z`; source age at the
  simulated origin: 38,216.659 s. This large age is expected for a rehearsal
  whose origin is a future date. The live batch timing is the pre-midnight
  preparation decision in the runbook; the live source age at origin will be
  the refresh duration rather than a day.

## Code, artifacts and candidate freeze

- Critical code commit: `3133ac830fc471fc7fc682fa878d8a378d62793c`; critical
  code object SHA-256: `7b709f11ecd6ba7de4718457dccc05b371c4fffa06404d6c8b7c397540458530`;
  no dirty critical files.
- Core refresh/final-coverage fix commit: `a745c60` (prior runner commit:
  `75f7451`).
- Candidate freeze manifest: `implementation/stage2-pre-capture-20261228/candidate-freeze-manifest.json`
  SHA-256 `ec1b28cc08356391b8b644f9eb75cef122a3d3ff073517efb4d8ca0716b253e5`.
- Direct artifact `artifact_manifest.json` SHA-256
  `1ede25b9515dfff5cb87d3057152d718a27721331f345ead86d7222cac75f5c4`;
  direct calibration SHA-256
  `4ccdb164addc689ff596c3df17380b117ff2afc0d184313efbcdfd79324b312c`.
- Forest artifact `artifact_manifest.json` SHA-256
  `02f7a2655a57428b5ed9e681e4b5e3818f45cab22c3dc273e8227ef278ef9cc0`.
- Model versions served and checked:
  `quarter-role-closing-6`, `part2-task2-direct-quantile-2`,
  `part2-task3-forest-weighted-box-lines-2`.
- Primary source refresh: main DB SHA-256 unchanged
  `3b8ae1819d50515bc90b14da9da36d4eda9c64871c50eab850010fc5bb916693`;
  archive 2026 saved/skipped, archive 2027 `ok`; schedule revision
  `sched-2026-0e33a8afb90ed274-51eecab4`; Sleeper and scoring `ok`; NBA
  secondary injury report 11 rows; Sleeper primary injury observation was
  unavailable after cutoff. Source fetch log: 13 entries, 0 failures, SHA-256
  `194109ab641b26701db0c198393804270db2d5b1a05792acb2ffa7b86d73928e`.
- Working DB promoted to
  `data/eval/prospective-2027/working/coverage.sqlite3` SHA-256
  `9cbb3e3239270f58c96d3c2c006c20af9fbf873ab60c6a46db22fbfc66815971`;
  refreshed isolated DB `1036667d571c028bbbad8668522e211651faa2cfc288c8cd5f9f9c663978a49a`
  (not retained); `PRAGMA quick_check` ok. History after the refresh:
  44,971 appearances through 2026-12-27, 2,460 final-coverage games,
  13 snapshots, 3 schedule revisions.

## Source snapshots

All raw metadata projections and hashes are in the capture manifest's
`sourceBundle`. Raw outcome-bearing schedule/roster bodies are not retained.

| Category | Projection | Raw retained | Raw SHA-256 | Stored file SHA-256 (gzip) |
|---|---|---:|---|---|
| `nba_schedule_raw_outcome_bearing` | scheduleMetadataProjection | no | `975d590ac098e7fbad3e348d926675bb403f39147a00a9f35e96ff3b6c7208a4` | `219b4a5513ad7ee52e764f0a07c74e2458e38632cf5d6284786a184b2c2389eb` |
| `sleeper_user` | sleeperUserIdentityProjection | no | `b6c5efe0ba6aba0e5800523e1ef29dffc61601f71f73c4f2ce067a3a9b172703` | `b0768d4a0cae9ea260cc7708bd34526b2bb300e1e28cd45aef48bde100c54d36` |
| `sleeper_league` | sleeperLeagueMetadataProjection | no | `9c6d180614de4268da97bd97f360c7d254eac01563130d6ee5dafecebe07f83c` | `d0c1b659bf815d133ef9031d14020e5f6c93444bb6b74eb87574f40277fdb7fa` |
| `sleeper_rosters` | sleeperRosterMembershipProjection | no | `5814d829458f854c902fcb8de8e0b81a05cb3a8740eabcdb4b63fbfe993eedb2` | `f0d617053033a7db599d0e90ea8aa6f68e8655166bb3c76bba1e3b71ede1d5fa` |
| `sleeper_player_directory` | rawSourcePayload | yes | `415a68a9f6e60cc3b3de2617d150099f77eb9a44500032b7dc83387fe0b3e37d` | `eeead46cf1e453e6e27fe36724f793d9e8e4f31b6c60cbf4a9d28d599a1df4c7` |
| `nba_injury_report_index` | rawSourcePayload | yes | `5dc11d23bbdead3e0ba3d0d82fede76f2cfdd15e782c0b2637295d5420683509` | `fc4811876deebccbfe1bcfbf5f4eb19109d9edacb1762165d5ba6aad9dc2c6ef` |
| `nba_injury_report_pdf` | rawSourcePayload | yes | `e6034c346e618331be5bbf9df8efd62626ad8ba47c7484c43c739a118604d27c` | `9664e9e289efabaac7b828743285883a1f6e3ca01ca8703ed0b4d8c41c7d16af` |
| `generated_injury_evidence` | injuryEvidenceMetadata | n/a | n/a | `a2c521c5a97cda1d0c4949f5020eee8404f52640a5d142a324b88c46db997af6` |
| `generated_origin_identity_snapshot` | originIdentitySnapshot | n/a | n/a | `d1342705867ac45a73167c1027f7821405a540e0e5d996eda4cbba0271d738f2` |
| `generated_scoring_snapshot` | scoringSnapshot | n/a | n/a | `2a61237339d750c250cc5f13c1f89f5df2dfc17324bc8005030d7d91e86d6974` |
| `generated_source_fetch_log` | sourceFetchLog | n/a | n/a | `752ecb3d50b2d3cf579870b97b362c4aca47df61021f2a8416e57eeed7b47f08` |

The stored user projection has only `user_id`, `display_name`, `username`,
`is_bot` and sanitization metadata; account/email/session fields are absent.
`sourceBundle.outcomeBodiesRetained` and
`outcomeBearingRawScheduleOrRosterBodiesRetained` are both `false`.

## Origin selection and case population

- Certified origin-known cases for target date `2026-12-29`: **406**.
- H24 batch preselection: **137 cases**, **3 games** (`0022600462`,
  `0022600463`, `0022600464`), each with origin-known scheduled tipoff
  `2026-12-30T00:00:00Z`.
- Six other target-date games (`0022600465` through `0022600470`, tipoffs
  `2026-12-30T01:00:00Z` through `03:30:00Z`) were excluded because their
  tipoffs were outside the next-day `00:00-00:30 UTC` window; the rehearsal
  origin and simulated publication were also too early for their H24 targets.
  None were backfilled.
- Final capture: **137 cases**, 137 players, 3 games, one origin
  `2026-12-29T00:00:00Z`, target date `2026-12-29`.
- Feature version: `pit-ml-features-2`, 283 feature columns; the prepared
  outcomes file is empty (20 gzip bytes).
- H24 timing checks: origin and simulated publication are both exactly
  `2026-12-29T00:00:00Z`, 24 hours before each selected tipoff, and before
  tipoff.

## Three-arm serving

| Arm | Present cases | Missing cases | Recorded coverage |
|---|---:|---:|---|
| `released_comparator` | 132 | 5 | 130 fallback, 2 usable |
| `direct` | 132 | 5 | 132 usable |
| `forest` | 137 | 0 | 137 usable |

- Excluded arms (`composed`, `recent`, the score-only mixtures and the coherent
  box mixture) are explicit missing-arm records for all 137 cases.
- The 5 missing released-comparator cases have
  `NO_SCORE_DRAWS:NO_PLAYED_HISTORY`; the 5 missing direct cases have
  `NO_SCORE_DRAWS:coverage_unusable_for_played_modeling`. The forest arm
  produced draws for all 137.
- Missing arms remain in the capture; they were not silently dropped.
- Released direct production-path verification: **132/132 present released
  cases** verified against direct `production_forecast` with `--verify-all`.
  Maximum score-draw and box-line absolute differences were **0.0**; all
  verification checks passed and the captured draws matched the verification
  draws exactly.

## Publication and audit

- Capture ID: `3e7dcf153669ea929c79db5f87998c66ce443c50a055f62dd71b1ba4d6bea16e`
- Manifest: `data/eval/20261228/stage2-live-capture-smoke-2/store/captures/3e7dcf153669ea929c79db5f87998c66ce443c50a055f62dd71b1ba4d6bea16e.json`
  SHA-256 `99f85500d99c44c09e7ea16acb021de4463763fb3fb0b0cde80ff86c31b21e1a`
- Source bundle SHA-256: `2c9a1ac414a623d2fccac31d45e662dd8fb3a766fdeaea63b4da784f78472687`
- Prepared bundle tree SHA-256: `56d3bb3480214048a8673d183142f53efaafb01a05afff3165b5e5747e3767e8`
- Store event: `published`; caseCount 137; recordedAt
  `2026-12-28T13:25:08.325180Z`.
- Store audit: `allHashesMatch=true`, captures verified 1, blobs verified 3,
  rows verified 401, source files verified 11, prepared artifacts verified 4,
  `outcomeFieldsInCapture=false`, `verificationAllOk=true`.
- Store audit JSON: `data/eval/20261228/stage2-live-capture-smoke-2/store-audit.json`
  SHA-256 `aea88d361bb9c1fa239ad45e5714baffff5f5f953fe33057795da7aadbd53f2e`.
- Run summary: `data/eval/20261228/stage2-live-capture-smoke-2/runs/20261228T124929001495Z/run-summary.json`
  SHA-256 `cb714d5586edee2898b6e824bdf7b9953049402d3c17e0f6bc5560766fb999bc`.
- Serving summary: same run directory, SHA-256
  `651740b9c279f8a826ffd10743975b81e6ec53ce2b16df1385fe379147cbf5cd`.
- Store root: `data/eval/20261228/stage2-live-capture-smoke-2/store`.
- No published capture was written to either official store.

## Development iteration note

An earlier rehearsal refresh at `2026-12-28T11:29:30Z` completed its live source
refresh but the then-current runner aborted serving when the released/direct
arms returned no draws for the five `NO_PLAYED_HISTORY` cases. The runner was
changed to store explicit per-case missing arms (commit `3133ac8`) and the
final smoke above succeeded. The earlier failed run remains under
`data/eval/20261228/stage2-live-capture-smoke/` as development evidence; it
published no capture.

## Remaining live prerequisites

The final pre-first-origin readiness and the remaining operator/scheduler
trigger are recorded in
`implementation/stage2-live-readiness-20261228.md` and the runbook. The first
official origin remains `2027-01-04T00:00:00Z`; no official capture has
occurred and no scheduled task has been created.
