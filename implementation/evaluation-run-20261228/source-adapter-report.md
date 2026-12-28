# Stage 2 origin-known source adapter — fixture/rehearsal report (2026-12-28)

**Status: FIXTURE/REHEARSAL ONLY. Not live capture, not scored evidence, not activation, and not authorization to collect.** The main database was not opened or written by the adapter. No protected confirmation or holdout outcome was read. All target dates, players, teams, games and scores below are **synthetic fixture data**.

## What was implemented

New runnable module:

- `implementation/scripts/stage2_origin_source_adapter_20261228.py` (SHA-256 `9601faa0aa9dab8eaa15e260e8d89d47eee63cb3ed7f46aa67f3c057f888c382`)

It provides two commands:

1. `build-bundle` — accepts an origin timestamp and target-date window (`--origin`, `--target-start`, `--target-end`), enumerates the origin-known player/game universe, and writes a Stage 2-compatible prepared case bundle:
   - `cases.jsonl.gz` — canonical case IDs and player/team/opponent/game identity;
   - `features.npz` — aligned 283-column feature matrix;
   - `manifest.json` — source hashes, origin/schedule/roster/injury/scoring provenance, per-origin enumeration results, retrieval times and labels;
   - `source-adapter-bundle.json` — bundle file hashes;
   - `outcomes.jsonl.gz` — **empty** by design.
   Case enumeration uses `FeatureDatasetBuilder.build_origin_universe_cases` and `enumerate_origin_universe`, which consult only origin-known schedule revisions, the origin roster/people snapshot, origin-known team membership and origin scoring. Eventual outcome rows are never read for case selection. Each case is checked to have `targetIdentificationSource = origin_known_player_game_universe` and `forecastOpportunity = true`.
2. `run-fixture-chain` — builds the bundle if absent, loads it with the existing Stage 2 serving adapters, invokes the three-arm lineup, and publishes through the existing append-only `CaptureStore`. It also checks idempotent recapture, late-publication rejection, conflicting-duplicate rejection and explicit missing records for excluded arms. Results are written to `run-summary.json` and `SHA256SUMS`.

Fixture mode uses the shared synthetic origin-universe fixture `fantasy_projections/fixtures/goal_corrective_b03b/origin_universe_fixture.json`, shifted by **-69 days** into the development period so the rehearsal does not reuse the already-inspected Dec 1/Dec 2 origin. A bounded temporary SQLite DB is built from the fixture's snapshot, dated schedule revisions, injury publication and prior appearance rows. The temp DB is discarded; its hash is recorded. No main DB copy was used.

## Exact commands run

Standalone bundle build (tested):

```bash
cd /home/aether/Documents/fantasy/fantasy-projections && \
PYTHONDONTWRITEBYTECODE=1 fantasy_projections/.venv/bin/python \
  implementation/scripts/stage2_origin_source_adapter_20261228.py build-bundle \
  --origin 2026-12-03T00:30:00+00:00 \
  --target-start 2026-12-04 --target-end 2026-12-04 \
  --output-dir /tmp/source-adapter-bundle-test
```

Fresh-origin fixture chain (the run retained as evidence):

```bash
cd /home/aether/Documents/fantasy/fantasy-projections && \
PYTHONDONTWRITEBYTECODE=1 fantasy_projections/.venv/bin/python \
  implementation/scripts/stage2_origin_source_adapter_20261228.py run-fixture-chain \
  --origin 2026-12-03T00:30:00+00:00 \
  --target-start 2026-12-04 --target-end 2026-12-04 \
  --output-root data/eval/20261228/stage2-source-fixture
```

## Fixture run result

- **Origin:** `2026-12-03T00:30:00+00:00` (fresh development origin, not Dec 1/Dec 2); fixture H24 origin is the shifted scheduled tipoff minus 24 hours.
- **Target window:** `2026-12-04..2026-12-04`; 7 origin-known cases for game `0022700201`:
  - players `900001`, `900002`, `900006`, `900007`, `900008`, `900010`, `900011`;
  - one case (`900006`) carries the fixture Out report and exercises the official status-zero policy.
- **Origin-known evidence used:** snapshot issued `2026-11-12T00:00:00+00:00` (9 people, 7 team-spell candidates); schedule revisions known `2026-11-02T00:00:00+00:00` and `2026-12-01T06:00:00+00:00`; selected effective schedule revision known `2026-12-01T06:00:00+00:00`; injury publication `2026-12-02T00:00:00+00:00`; scoring version `37f110a6426b573b`. The enumeration was authoritative with 7 opportunities and zero non-authoritative origins.
- **Case bundle:** 7 cases, 7 feature vectors of length 283, 0 outcome rows, unique canonical IDs, `origin_known_player_game_universe` selection source, `forecastOpportunity=true` for all cases.
- **Serving:** released comparator, direct fold-6 and forest fold-6 all invoked for all 7 cases with 320 draws each. Direct and forest coverage was `usable` for all 7. Released coverage was 1 `usable` and 6 `fallback` (`GAME_TOTALS_FALLBACK`); these are the released model's own fixture coverage classifications, not an outcome-based exclusion.
- **Released production-path check:** all 7 direct production-path comparisons verified. Six ordinary cases matched; the Out case was verified under the explicit official-status-zero policy because the provider emits zero draws while the direct research export carries an empty draw array. Model, scoring version, classification and forecast basis matched in every case.
- **Append-only store:** first publish `published`; identical recapture `idempotent`; post-tip publication rejected `LATE_PUBLICATION`; changed-draw duplicate rejected `CONFLICTING_DUPLICATE_PUBLICATION`; prior capture files unchanged on conflict; excluded arms (composed, mixtures, recent) present as explicit missing records.
- **Checks:** all 10 `allPassed` checks true.

### Fixture run outputs and hashes

- Output root: `data/eval/20261228/stage2-source-fixture`
- Capture ID/content SHA-256: `2aa03eec2b0cca6b143749e67cbffb70980431d45ff298e6ef73dc100fade862`
- Capture manifest: `data/eval/20261228/stage2-source-fixture/store/captures/2aa03eec2b0cca6b143749e67cbffb70980431d45ff298e6ef73dc100fade862.json` SHA-256 `71895c5b6942b3ab16c4d667edad58bf4637a0e8533a0792f5f3a48165cfac6d`
- Store index: `data/eval/20261228/stage2-source-fixture/store/index.jsonl` SHA-256 `dfbd25e7186e3af10c5e4cb858818197c90f16653d41ee45ba3d0f29f6e3da91`
- Run summary: `data/eval/20261228/stage2-source-fixture/run-summary.json` SHA-256 `b9efd55fdeb9820aa2ec960872143e670659b3d2275900336931a69775906518`
- Output SHA256SUMS: SHA-256 `73bd3ee8b5becf679475e131ee08e59502ee7edba3f6692b37f67109c04ce3df`
- Bundle manifest: SHA-256 `1767756a8d81f86aa8fed03a6e4c32261e445ab180e80af1575a70bb6cb94e05`
- Bundle record: SHA-256 `c0b11dc3c96d4720479173b1c6a3bc84188f564d72836580b02de17aef12390c`
- Source bundle canonical SHA-256: `a62fb0824f48641cab7a52ce2bf7b47e193c11c8ea7a749504b941673e42c991`
- Fixture raw JSON: SHA-256 `4a14967504f1c15d19c41850da185ccd1fb83f18e003cad9e8ff42f38377bb29`
- Shifted effective fixture canonical SHA-256: `a55e70bee86d4d70fab9a99363ae4211a478fd47cdd3868296d60eb7486957c8`
- Temporary synthetic fixture DB (not retained): SHA-256 `7d6cccae8e536e963070cccf79631b1baa1b2224f41f3881042abf72940ca583`
- Adapter source hashes: code-set SHA-256 `b2b3cc0ffe9c0c41664dbd0139656b65123093c1a7f53a07c31125e5ac8c2786`; Stage 2 serving adapters `62b1dd067457a0b6199dcc8b794335091ca4dfa4d220acb2663da9ebafeaa0c7`; direct fold-6 manifest `1ede25b9515dfff5cb87d3057152d718a27721331f345ead86d7222cac75f5c4`; forest fold-6 manifest `02f7a2655a57428b5ed9e681e4b5e3818f45cab22c3dc273e8227ef278ef9cc0`.
- Main DB integrity: `data/player-projections.sqlite3` SHA-256 `3b8ae1819d50515bc90b14da9da36d4eda9c64871c50eab850010fc5bb916693` (matches the hash recorded in the Stage 2 pre-capture report; size/mtime unchanged). No main DB write occurred.

## What is real vs fixture

| Element | Status |
| --- | --- |
| Source adapter code / enumeration logic / feature builder / Stage 2 adapters / capture store | Real repository code, exercised end to end. |
| Players, teams, schedule, roster snapshot, injury report, scoring and target game | **Synthetic fixture data** from the shared origin-universe fixture, date-shifted. Not NBA or Sleeper data. |
| Origin timestamp, target date, tipoff | Shifted fixture timestamps; not real. |
| Capture publication time | Fixture-simulated as the H24 origin; actual invocation wall-clock is recorded separately. |
| Outcomes | None read for selection; bundle contains zero outcome rows. No protected outcome opened. |
| Production 579-player refresh snapshot | Not opened by this adapter run. It is a candidate origin-known universe for live operation, but live use requires capturing its origin snapshot/revisions and hashes at the live origin. |

## Live-origin source adapter design (not yet live-enabled)

At a live origin the same `FeatureDatasetBuilder.build_origin_universe_cases` path should be fed by an origin snapshot assembled from:

1. **Official NBA schedule** — dated schedule snapshot (`scheduleRevisions` / NBA schedule payload) with `knownFrom` <= origin, captured raw plus retrieval/observation timestamp and hash. The effective revision must be authoritative for the target date. A future live adapter must reject schedule content not known by origin.
2. **Sleeper roster/league and player directory** — origin-observed league settings (scoring weights), users/rosters, player directory/team membership, stored as an immutable origin snapshot with observation time and hash. The production refresh currently builds the `people`/`forecasts` universe from these inputs.
3. **Official injury report** — Sleeper primary injury status and NBA official report edition (PDF/payload) with publication time <= origin, persisted with edition identity. Fixture mode demonstrates the status-zero path through a synthetic Out report.
4. **Scoring snapshot** — league scoring weights and scoring version at origin; stored with the origin snapshot.
5. **Prior history** — appearances, team games, role events and revisions known by origin. For live capture the main DB read copy at the origin can supply history; features must use an evidence index with the origin cutoff.
6. **Origin-known universe** — enumerate eligible players/games from the origin roster/team identities and origin schedule only. The current production refresh snapshot (the reported 579-player forecast universe) can be the source of the player/game universe **if** its snapshot issuance, schedule and roster evidence are captured and proves availability by origin; it must never use target outcomes to choose cases.
7. **Publication rule** — capture must complete within the H24 ±30 minute target and strictly before tipoff; record actual retrieval, snapshot issuance and publication times. The current script only simulates publication at the origin.

## Remaining blockers before live capture

- **No live fetch/scheduler implementation:** external NBA/Sleeper retrieval, H24 trigger and source-snapshot durability are not implemented. The fixture DB is synthetic and temporary.
- **Origin snapshot/revision capture:** live operation needs atomic capture of schedule revision, roster/player directory, scoring and injury editions with verifiable `knownFrom`/publication times and hashes. The fixture supplies declared times; real sources need actual timestamps.
- **Injury ingestion path:** fixture mode uses a synthetic edition; the live Sleeper/NBA report ingestion, conflict policy and persistence path need validation at a live origin.
- **Protected history/outcome policy:** no protected outcome was opened here. Historical authoritative revision coverage remains the previously documented blocker; live capture requires a sealed outcome policy and freeze/approval before first scored origin.
- **Storage/retention:** capacity check, restore/retention record and final commit/freeze for `data/eval/prospective-2027/` stores are still required before the first live capture.
- **Live comparator provenance:** at a live origin the released comparator will still be classified non-authoritative/uncalibrated diagnostic material unless the origin-known inputs support authoritative reconstruction. No activation follows from this provisional path.
- **Scope of fixture chain:** the chain command is bounded to one target date per origin; the bundle builder supports a target-date window. Live capture must handle multi-game/multi-tipoff slates and per-game H24 origins.

No live capture, scored-case collection, activation, main-DB write, production-default change, plan change or shared package source modification was performed.

## Live-input rehearsal extension (2026-12-28)

A sibling script, `implementation/scripts/stage2_live_input_rehearsal_20261228.py`, now exercises the same origin-known path with **live metadata only**:

- fetched current official NBA schedule metadata and Sleeper league/roster/player metadata;
- copied the main DB read-only to a temporary DB and retained history only through game date `2026-12-15`;
- inserted the live schedule revision and origin snapshot (579 people) into the isolated DB;
- enumerated 676 certified origin-known cases for target `2027-01-04..2027-01-05` with H24 origins `2027-01-04T00:00:00+00:00` and `2027-01-05T00:00:00+00:00`, producing 283-column features and zero outcome rows;
- served a 6-case bounded subset through all three Stage 2 adapters (direct/forest usable; released fallback but production-path verified) with no capture-store publication.

No NBA box scores, finals, results, play-by-play or protected outcomes were fetched. The main DB hash remained unchanged. See `implementation/evaluation-run-20261228/live-input-rehearsal-report.md` and output root `data/eval/20261228/stage2-live-input-rehearsal` for URLs, retrieval times, hashes, serving results and remaining blockers.

## Production-equivalent live-refresh rehearsal extension (2026-12-28)

Sibling script `implementation/scripts/stage2_live_refresh_rehearsal_20261228.py` (SHA-256 `80b70c32b74898cac17dd3b9ef862f54316828c8bdd8c4600b84b88080d61d64`) runs `service.refresh` on an isolated temp DB copy:

- live NBA schedule and Sleeper user/league/rosters/players metadata fetched;
- the production refresh automatically ingested 12 NBA box-score payloads as model history and one NBA injury report (11 status rows); **no outcome values were printed, saved by the script, selected from, or used for grading**;
- refreshed origin `2026-12-28T05:55:37.183488+00:00`; schedule revision `sched-2026-0e33a8afb90ed274`; origin snapshot with 579 people; scoring version `37f110a6426b573b`;
- history after refresh: 42,968 appearances through `2026-12-27`, 3,224 team games, 11 snapshots, 1 schedule revision;
- enumerated 680 certified origin-known cases for `2026-12-29..2026-12-30` at H24 origins `2026-12-29T00:00:00+00:00` and `2026-12-30T00:00:00+00:00`, 283 features each, zero outcome rows;
- served 4 cases with 320 draws through all three Stage 2 adapters (direct/forest usable; released fallback `DISCIPLINE_PARTIALLY_VERIFIED` but production-path verified); no capture-store publication.

The normal full production refresh with archive import still failed on an isolated copy with `FinalCoverageError: Conflicting verified coverage state for game 0022600001 ...`. The successful rehearsal used the explicit rehearsal-only `--skip-archive-import` workaround; this is not a production fix. See `implementation/evaluation-run-20261228/live-refresh-rehearsal-report.md` and output root `data/eval/20261228/stage2-live-refresh-rehearsal` for full URLs, retrieval times, hashes, failed-attempt details and remaining blockers.
