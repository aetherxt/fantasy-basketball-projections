# Stage 2 live-input rehearsal report (2026-12-28)

**Status: REHEARSAL / FIXTURE-ONLY. Metadata-only live fetch. Not live capture, not scored evidence, not activation, and no official capture-store publication.** The main database was copied read-only to a temporary path and never written. No NBA box score, final, result, play-by-play, injury PDF or protected confirmation/holdout outcome was fetched. No scheduled task was created.

## What was implemented

Sibling script:

- `implementation/scripts/stage2_live_input_rehearsal_20261228.py` (SHA-256 `47962e250efffc2865a4b93c72c99c2418f4d044a57d7ac0e8953cb8db35bf6b`)

It:

1. Fetches **current** official NBA schedule metadata and Sleeper league/roster/player metadata over HTTPS, recording each URL, retrieval time, byte count and raw SHA-256. Raw metadata payloads are retained gzip-compressed under `sources/`.
2. Copies the main database read-only to a temporary DB and truncates **history by game date to 2026-12-15**. In this DB the maximum appearance date was already `2026-12-15`; no appearance/team-game rows were deleted by the date cutoff. Ten post-cutoff snapshots and 579 post-cutoff form states were removed before inserting the rehearsal snapshot/schedule.
3. Builds the origin snapshot people set from the live Sleeper player directory plus historical team mapping through 2026-12-15. The resulting snapshot has **579 people**, matching the previously reported production refresh forecast-universe size. It inserts the live schedule as a dated schedule revision and the snapshot as an origin snapshot in the isolated DB only.
4. Uses `FeatureDatasetBuilder.evidence_for_origin`, `enumerate_origin_universe` and `build_origin_universe_cases` to build canonical cases and 283-column feature vectors for the future target window. Cases are retained only when `targetIdentificationSource = origin_known_player_game_universe` and `forecastOpportunity = true`; no outcome is read for selection.
5. Serves a tiny bounded subset through the existing Stage 2 released-comparator, direct fold-6 and forest fold-6 adapters. It writes serving metadata and draws, but **does not publish to any capture store**.

## Exact command

```bash
cd /home/aether/Documents/fantasy/fantasy-projections && \
PYTHONDONTWRITEBYTECODE=1 fantasy_projections/.venv/bin/python \
  implementation/scripts/stage2_live_input_rehearsal_20261228.py \
  --output-root data/eval/20261228/stage2-live-input-rehearsal
```

## Live metadata fetched (metadata only)

| Source | URL | Retrieved at (UTC) | Bytes | Raw SHA-256 |
| --- | --- | --- | ---: | --- |
| NBA schedule | `https://cdn.nba.com/static/json/staticData/scheduleLeagueV2_1.json` | `2026-12-28T04:06:22.013104+00:00` | 7,790,139 | `beeb9cf9576bd06ef54f5d07525e664304f9d7978a4144a12aac3e856468fd7f` |
| Sleeper user | `https://api.sleeper.app/v1/user/aetherxt` | `2026-12-28T04:06:22.210649+00:00` | 414 | `b6c5efe0ba6aba0e5800523e1ef29dffc61601f71f73c4f2ce067a3a9b172703` |
| Sleeper league | `https://api.sleeper.app/v1/league/1411448359499075584` | `2026-12-28T04:06:22.303255+00:00` | 1,967 | `778423991d666cc554499a78ec88b9dd70c483419d2ba7ebbfcd74e37b06c48d` |
| Sleeper rosters | `https://api.sleeper.app/v1/league/1411448359499075584/rosters` | `2026-12-28T04:06:22.464174+00:00` | 5,090 | `0cd88c8f8ccdb2ef3fcec2108d6ef77b6f0e8920396ee67ab8139b3fcc45116c` |
| Sleeper players | `https://api.sleeper.app/v1/players/nba` | `2026-12-28T04:06:35.258873+00:00` | 2,547,454 | `5c3f782b347df5a3dc44e1bfb9427331c5966dc8285f4688ce5d7852c2fe8c8a` |

No other endpoint was fetched. The NBA schedule payload contains schedule metadata (including game status) but no box-score or score fields; no box-score/final/result endpoint was opened.

## Origin / target and history policy

- **Target window:** `2027-01-04..2027-01-05`.
- **Origins:** H24 from earliest scheduled tipoff per target date:
  - target `2027-01-04` → origin `2027-01-04T00:00:00+00:00` (first tipoffs `2027-01-05T00:00:00+00:00`);
  - target `2027-01-05` → origin `2027-01-05T00:00:00+00:00` (first tipoffs `2027-01-06T00:00:00+00:00`).
- All target tipoffs follow their origins. Metadata was fetched `2026-12-28`, before both origins. This rehearsal treats that static fetch as evidence available before the future origins; **a real live capture must refetch and verify publication times at the actual origin**.
- **History retained only through game date `2026-12-15`.** Retained rows had `known_from` no later than `2026-12-16`, still before the rehearsal origins. No history/result after 2026-12-15 was fetched or used.

## Bundle and enumeration result

- Bundle: `data/eval/20261228/stage2-live-input-rehearsal/bundle`
- **676 origin-known certified cases:** 273 for `2027-01-04`, 403 for `2027-01-05`; 602 distinct players; 15 games; 2 origins; **0 excluded non-forecast-opportunity cases**.
- **Features:** `(676, 283)`, all cases 283 columns; **outcome rows: 0**.
- **Coverage:** 641 cases `usable`, 35 `fallback`.
- Enumeration status was `authoritative_with_unknown_identity_candidates` with reason `ORIGIN_ROSTER_AMBIGUOUS`; every emitted case still had `forecastOpportunity=true` and was included as a certified origin-known case. No non-certified case was included.
- Snapshot people count: 579. Live Sleeper directory reported 556 active players with a team.
- The source had no post-cutoff history rows to remove because the main DB appearance/team-game data ends `2026-12-15`; only post-cutoff snapshots/form states were removed before inserting live metadata.

## Bounded Stage 2 serving rehearsal

- Selected 6 certified cases (3 per target) deterministically from origin-known feature coverage: per target, first 3 `usable` cases sorted by `caseId`; no outcomes used.
- All three arms invoked with 320 draws; **no serving errors**.
- Direct fold-6 and forest fold-6 returned `usable` for all 6 selected cases.
- Released comparator returned `fallback` with reason `DISCIPLINE_PARTIALLY_VERIFIED` for all 6 and still produced draws; the direct production-path check matched in all 6 (`scoreDrawsMaxAbsDiff=0.0`, `boxLinesMaxAbsDiff=0.0`, all checks true).
- **No official/capture-store publication was performed.** Predictions are retained only under `serving/`.
- This is not a scored comparison and no performance claim is made.

## Outputs and hashes

- Output root: `data/eval/20261228/stage2-live-input-rehearsal`
- Run summary: `run-summary.json` SHA-256 `619e08ece991658a06bd119ffa1474bd431b9350e94acfe3fd33d6865cd0a68d`
- Output SHA256SUMS: SHA-256 `b8b46c31114191409c3d1ee5c02ed17465854ac9e4fb14e2c951af08359979a7`
- Bundle manifest: `bundle/manifest.json` SHA-256 `81e6675321e9c88c26341eecde190537c3c856bce92198f0787aa45212c3d650`
- Bundle record: `bundle/source-adapter-bundle.json` SHA-256 `be4df0e4cd0dfd9533dbcaeb9309e9bf13923e8f71f9afe28266161d83270861`
- Bundle tree SHA-256: `105c1871649c4291e42041935a19a0276462abd3b1b5f00943930ad5a58b2b71`
- Serving summary: `serving/serving-summary.json` SHA-256 `368512416f82b357bc0384116b493c5b0fb639c440ac2080185428c840bab316`
- Serving draws: `serving/score-draws.npz` SHA-256 `4e91af8d753578a47074195ba5cf79121535668e6efcca2c596fb0d0ee2ce35d`
- Isolated temporary DB SHA-256: `3d0570efbef1fc5cc1f7d47c3f88c5d2bdd45beebe36c4b38f82cc629ce3e3b2` (not retained)
- Main DB source SHA-256: `3b8ae1819d50515bc90b14da9da36d4eda9c64871c50eab850010fc5bb916693` (unchanged; matches prior reports)
- Source adapter family: `implementation/scripts/stage2_origin_source_adapter_20261228.py` SHA-256 `9601faa0aa9dab8eaa15e260e8d89d47eee63cb3ed7f46aa67f3c057f888c382`
- Live-input script: `implementation/scripts/stage2_live_input_rehearsal_20261228.py` SHA-256 `47962e250efffc2865a4b93c72c99c2418f4d044a57d7ac0e8953cb8db35bf6b`

Raw source payloads are retained under `sources/`: `nbaSchedule.json.gz`, `sleeperUser.json.gz`, `sleeperLeague.json.gz`, `sleeperRosters.json.gz`, `sleeperPlayers.json.gz`; their saved-file hashes are in `run-summary.json` and the output `SHA256SUMS`.

## Remaining blockers / limits

- **Static metadata vs true origin capture:** the rehearsal fetch is before the future origins, but does not prove the source state at the origin. Real capture must refetch and record actual retrieval/publication times, enforce H24 ±30 minutes and pre-tipoff publication, and reject late/changed metadata.
- **No injury-report evidence:** current Sleeper player-directory injury fields and official NBA injury editions were not ingested as origin injury evidence. Live case gating/status evidence needs the existing injury report ingestion path at the origin.
- **No verified matchup-week boundaries:** the live schedule revision has provisional boundary metadata; the NBA schedule week field was used but week boundaries were not verified. This matters for weekly reporting, not for the demonstrated case enumeration.
- **Comparator still fallback:** released comparator coverage was `DISCIPLINE_PARTIALLY_VERIFIED`/fallback in this rehearsal, so it demonstrates the production-equivalent path but is not authoritative or calibrated evidence.
- **No capture-store publication / no scheduler:** intentionally not started for future dates. Official storage, capacity/retention, freeze/commit, and reviewer approval remain required before live capture.
- **No box scores/finals/results fetched:** no scored outcome exists for these future targets, and none was opened. Performance evaluation remains pending on actual post-tip results under the approved grading policy.
- **Source drift:** the schedule and rosters can change between this rehearsal fetch and Jan 4/5. The rehearsal is not a predeclaration, approval, or frozen capture snapshot.

No main-DB write, production-default change, plan change, shared package source change, live capture, capture-store publication, scheduled task, or protected outcome access occurred.
