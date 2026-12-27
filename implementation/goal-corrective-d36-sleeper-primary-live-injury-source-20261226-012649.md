# D36 — Make Sleeper the primary live injury source and keep the official PDF as secondary

**Assignment:** D36 (brief: [goal-corrective-d-dispatch-brief-20261225-181422.md](goal-corrective-d-dispatch-brief-20261225-181422.md); roadmap: `plan/next-model-improvements.md` lines 269–279).
**Status:** implementation complete in isolated track; no main source/plan edits; no candidate activation.
**Baseline:** run stamp `20261225-181422`; baseline path `fantasy_projections/subagent_work/fantasy-projections-baseline-goal-corrective-d-20261225-181422`; source tree SHA-256 `06697e766a6374be93e3655c5ffb99e4ddad8584ca7fd5cb6f9cc7c8a43f36dd`; plan SHA-256 `6cc08c85175fe881e3dec80a80f9b50f1386d06a0ad0868242137db95885d178`; manifest main DB SHA-256 `f548e75e8bcf843764383670bcb01f878059915d5e4576bc40f0d13901cf01b3` (never written by this track); backup SHA-256 `0b3f8b7a8205bc03312904da81fcfafc675606450a8d447ca5ff39330f621987`.
**Track:** `fantasy_projections/subagent_work/fantasy-projections-track-goal-corrective-d36-20261225-181422`.
**Focused patch:** `implementation/goal-corrective-d36-patch-20261226-012649.diff` (SHA-256 `8fce820bcf52e5efdb987bf72362cf9c4b7574fb16a9e3c8c8b8f74b2a4d979b`; 5 changed files).

## 1. Scope and defect fixed

Before D36, `sources.league_inputs` fetched `https://api.sleeper.app/v1/players/nba` into the `directory` argument of `service._refresh_build`, but `sources.build_identity` read only `team`, `active` and name fields. Sleeper `injury_status`/injury metadata were ignored and only the live NBA injury-report PDF (`sources.latest_injuries`/`parse_report`) gated live availability. A PDF fetch/parse failure therefore left only cached/archived official rows, and a fresh Sleeper `Out` could not gate the forecast.

Reproduction probe (synthetic contract-only fixture: seeded 16-game history, mocked `sources.league_inputs` returning a fresh directory containing `sleeper1`/`12345` with `injury_status: "Out"`, mocked schedule HTTP seam, PDF fetch failing with `OSError`; public `service.refresh(offline=False)` at `2026-12-10T18:00:00+00:00`, then read `service.snapshot(db, "L", "7")`):

Command (run from the baseline, then from the track, with pinned Python and thread env):
```bash
cd fantasy_projections/subagent_work/fantasy-projections-<baseline|track-goal-corrective-d36-20261225-181422>
OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 NUMEXPR_NUM_THREADS=2 \
PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=. \
/home/aether/Documents/fantasy/fantasy-projections/fantasy_projections/.venv/bin/python \
/tmp/opencode/d36-probe.py
```

Before (frozen baseline):
```
BUILD_IDENTITY_PLAYER {"id": "12345", "name": "Test Player", "sleeperId": "sleeper1", "team": "DEN", "teamSource": "sleeper_player_directory"}
HAS_SLEEPER_INJURIES_ADAPTER False
FORECAST_BASIS assumes_playing
AVAILABILITY {"status": "unknown"}
```
Observed: a fresh verified Sleeper `Out` entry was discarded by `build_identity`; with the PDF unavailable the forecast stayed `assumes_playing`/`unknown`.

Expected and after (track):
```
BUILD_IDENTITY_PLAYER {"id": "12345", "name": "Test Player", "sleeperId": "sleeper1", "team": "DEN", "teamSource": "sleeper_player_directory"}
HAS_SLEEPER_INJURIES_ADAPTER True
FORECAST_BASIS official_status_zero
AVAILABILITY {"conflict": false, "gating": true, "gatingBucket": "gating", "liveOnly": false, "newsUpdated": "2026-12-10T16:26:40+00:00", "observedAt": "2026-12-10T18:00:00+00:00", "officialEditionAuthority": false, "pdfComparison": "secondary_unavailable", "source": "SLEEPER", "sourceAuthority": "SLEEPER_LIVE_PLAYER_DIRECTORY", "status": "out", "statusRaw": "Out", "statusSource": "SLEEPER", ...}
```
Implemented:
- `sources.sleeper_injuries` source-tagged adapter over the fresh players mapping plus verified `build_identity` Sleeper-ID/NBA-ID identity; explicit status normalization, per-player metadata, `news_updated` epoch-ms → aware UTC conversion, freshness/cutoff and ineligibility reasons.
- `service._refresh_build` now assembles live availability before producing forecast `injury` mappings: fresh verified Sleeper primary for each player's next unplayed game in the forecast window; official PDF remains fetched, parsed, parsed as edition, durably ingested and used as secondary verification/fallback. Agreement/conflict diagnostics compare Sleeper's gating bucket with the PDF-selected status; PDF never overrides a fresh usable Sleeper entry and Sleeper never enters `_latest_reports`, `injury_report_history`, or `status_as_of`.
- Additive source/authority/raw-status/observedAt/conflict fields on live availability, additive provenance in `replay_origin.production_forecast` and `model.forecast`, source-tagged `future_injuries` rows, and append-only/idempotent `sleeper_injury_snapshots` persistence with live-only fallback when snapshot persistence fails.
- Offline refresh and strict historical replay keep official durable PDF-only selection and report primary Sleeper unavailable.

## 2. Changed files

| Path | Change |
| --- | --- |
| `fantasy_projections/sources.py` | Added Sleeper injury adapter constants, `normalize_sleeper_injury_status`, `_sleeper_news_updated`, `sleeper_injuries`; hardened `build_identity` against non-mapping/malformed Sleeper entries without name guessing. |
| `fantasy_projections/service.py` | Added `sleeper_injury_snapshots` idempotent migration/table, `_sleeper_snapshot_identity`, `_persist_sleeper_injury_snapshot`, read-only `sleeper_injury_snapshots`, `_sleeper_primary_unavailable`, `_game_team_side`, `_sleeper_primary_selection`, `_injury_gating_bucket`, `_sleeper_pdf_comparison`, `_sleeper_selected_row_with_comparison`; wired Sleeper primary selection, PDF comparison/fallback, diagnostics and source-tagged cached rows into `_refresh_build`; guarded non-mapping directory in roster rows; called Snapshot migration from `connect`. |
| `fantasy_projections/model.py` | Preserved/additive availability provenance defaults (`statusSource`, `source`, `statusRaw`, `observedAt`, `conflict`) for explicit injury mappings and unknown/no-injury availability; Out/Doubtful zero override behavior unchanged. |
| `fantasy_projections/replay_origin.py` | `production_forecast` carries additive `injurySource`, `injuryAuthority`, `injuryRawStatus`, `injuryObservedAt`, `injuryConflict`, `injuryPdfComparison` into provenance/trace; forecast behavior unchanged. |
| `fantasy_projections/test_d36_sleeper_injuries.py` | New 17-test focused regression module (adapter matrix, refresh precedence/conflict/horizon/team/cutoff/persistence/lookup/offline/strict controls). |

No other files changed. No schema migration beyond the new idempotent `sleeper_injury_snapshots` table; existing tables/columns unchanged.

## 3. Implementation contract

**Adapter (`sources.sleeper_injuries(players, people, by_sleeper, *, observed_at, refresh_cutoff=None, fresh=True)`).**
- Returns `schemaVersion: "sleeper-injuries-1"`, `source: "SLEEPER"`, `observedAt` (aware UTC ISO), `refreshCutoff`, `payloadSha256`, `playersSha256`, `playerCount`, `matchedPlayerCount`, `status`, `usable`/`available`, `reason`, `players` (dict keyed by resolved NBA ID) and `entries` (all matched/unmapped diagnostics), plus counts (`diagnostics`).
- Per-player fields: `sleeperId`, `playerId`, `team`/`teamAbbreviation`, raw `injury_status`/`injuryStatusRaw`, raw Sleeper roster `status`, `normalizedStatus`/`injuryStatusNormalized`, `gating`, `primaryUsable`, `reason`, `diagnostics`, `injury_body_part`, `injury_notes`, `injury_start_date`, `practice_participation`, `practice_description`, `news_updated`/`newsUpdated` (epoch milliseconds converted to aware UTC when valid; raw retained in `newsUpdatedRaw`; `newsUpdatedStatus`: `valid`/`missing`/`malformed`), `depth_chart_order`/`depth_chart_position` (+ camel aliases), `observedAt`.
- Normalization (strip/casefold/collapse whitespace): `out`, `doubtful` → gating statuses `out`/`doubtful` (zero forecast); `gtd`/`game-time decision` → `gtd`, `dtd`/`day-to-day` → `dtd`, `questionable`, `probable`, `available` → recognized non-gating; present `None`/blank `injury_status` → `no_designation` (primary-usable non-gating; never `not_listed`); missing `injury_status` key per player → `missing_field`/not primary-usable; non-string or unrecognized nonempty values (e.g. `Suspended`, `IR`, `7`) → `unknown`/not primary-usable and fall through. Injury notes are never parsed for gating. `GTD`/`DTD` never map to `doubtful`/`out`.
- Freshness/eligibility: `fresh=False` → `unavailable_not_fresh`; missing/invalid `observed_at` → `unavailable_invalid_observation_time`; `observed_at > refresh_cutoff` → `unavailable_observed_after_cutoff`; observed at cutoff is valid; non-mapping players → `unavailable_invalid_payload`; nonempty mapping with no `injury_status` key anywhere → `unavailable_missing_injury_status_field`; empty mapping is usable/available (not an error). Missing/malformed `news_updated` is diagnosed metadata only and does not discard a valid status; a valid `news_updated > refresh_cutoff` makes that player's primary entry ineligible (`news_updated_after_cutoff`). Unmapped players (`unmapped_player`), team mapping conflicts, no team, `active=False`, duplicate NBA mappings, unknown/missing fields have explicit reasons and are never primary-usable.

**Selection/precedence (`service._refresh_build`).**
- A fresh eligible Sleeper entry is associated only with the player's first unplayed game (`status==1`, tipoff after refresh observation) in the forecast window for the verified current team side (`_game_team_side` supports verified abbrev or team ID; ambiguous/unknown side is rejected). Later games receive no primary entry and fall through to PDF/unknown. Wrong-team/unmapped/unverified-team/inactive/ambiguous entries do not gate and record reasons.
- Precedence per `(game, player)`: (1) fresh eligible Sleeper entry decides live gate and carries `statusSource`/`source: "SLEEPER"`, `sourceAuthority: "SLEEPER_LIVE_PLAYER_DIRECTORY"`, `officialEditionAuthority: False`, `statusRaw`, `observedAt`, `snapshotId`, `liveOnly`, comparison fields; (2) otherwise eligible PDF status (existing `_latest_reports`/durable edition path, additive `statusRaw`/`source`/`observedAt`/`conflict` defaults) marked with its existing `NBA_INJURY_REPORT`/archive provenance; (3) otherwise unknown/assumes-playing with `statusSource: "UNKNOWN"`.
- PDF comparison bucket: `gating` for Out/Doubtful (non-ambiguous), `non_gating` for recognized non-gating/no-listing, `ambiguous` for unresolved/ambiguous PDF rows. Records `agrees` / `conflict` / `secondary_unavailable` plus both raw statuses and bucket/source in `availability` (`pdfComparison`, `conflict`, `pdfStatusRaw`, `pdfStatusSource`, `pdfGatingBucket`, `sleeperGatingBucket`) and in `sources.injuries.comparisons` + `comparisonCounts`. A conflict never lets PDF override fresh Sleeper; PDF is still parsed/ingested even when it loses the gate.
- `sources.injuries` preserves all existing fields (`status`, `historyDisposition`, `history`, `coverage`, `historicalEvidenceVerified`, …) and adds `primary` (adapter/selection/counts/excluded/persistence), `primarySource`, `primaryAvailable`, `primaryStatus`, `primaryObservedAt`, `secondary` (PDF availability/rows/history), `comparisons`, `comparisonCounts`, `sleeper`. `forecastBasis` keeps `official_status_zero` for downstream compatibility while provenance identifies Sleeper.
- `future_injuries` cache: source-tagged Sleeper rows are never fed to PDF `_latest_reports`; legacy untagged/PDF rows remain PDF cache rows; online refresh writes both PDF rows and selected Sleeper rows (Sleeper rows carry their source; selected rows are re-selected by policy, not blindly merged); offline refresh ignores cached Sleeper rows.

**Persistence.** New idempotent table `sleeper_injury_snapshots(league, roster, observed_at, source, payload_sha256, snapshot_id, body, recorded_at)` with primary key `(league, roster, observed_at, payload_sha256)` and index `(league, roster, observed_at)`; `migrate_sleeper_injury_snapshots` is called from `service.connect`. Successful fresh online refreshes append one compact source-tagged snapshot (`schemaVersion: "sleeper-injury-snapshot-1"`, observation/fetch time, payload/players hashes, snapshot ID, matched player injury fields used for gating). Identical observation identity is a no-op/idempotent; later observations or changed payloads append without rewriting earlier rows. Snapshot-write failure rolls back only its savepoint, publishes the fresh Sleeper-gated forecast labeled `liveOnly: true` / `snapshotPersistence: "live_only"` with error diagnostics, and never creates strict historical evidence. `sleeper_injury_snapshots(...)` is a read-only reader (supports `league`, `roster`, `as_of`, `snapshot_id`), never migrates/fetches/writes, and returns `[]` when the table is absent.
- Offline refresh (`offline=True`) and strict replay make no fresh Sleeper observation: primary is `unavailable_offline`/`unavailable_not_fresh`, and only cutoff-eligible durable official PDF editions are selected. Strict `EvidenceIndex`/`injury_report_history` never reads `sleeper_injury_snapshots` or Sleeper rows. No model/scoring version change; no other migrations.

## 4. Verification commands and results

All with pinned Python `/home/aether/Documents/fantasy/fantasy-projections/fantasy_projections/.venv/bin/python`, thread env `OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 NUMEXPR_NUM_THREADS=2`, `PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=.`, cwd track root unless stated.

- Reproduction probe baseline vs track: command/output above (`assumes_playing`/`unknown` → `official_status_zero`/Sleeper provenance).
- New focused regression: `python -m unittest fantasy_projections.test_d36_sleeper_injuries -v` → **17 tests, 17 pass** (`OK`). (Also combined with injury modules: 66 tests, OK, skipped=4 existing optional real-fixture skips.)
- Closest existing injury/replay controls: `python -m unittest fantasy_projections.test_injury_report_history fantasy_projections.test_c08_injury_origin_history fantasy_projections.test_replay_origin fantasy_projections.test_form_replay -q` → 102 tests, 1 failure: `test_form_replay.ReplayRunnerTest.test_run_replay_short_circuits_unavailable_holdout_without_fitting` (`report["predeclaration"]["sha256Matches"]` False). Confirmed identical failure on the unmodified frozen baseline with the same single test (pre-existing environment/fixture-readability issue, not a D36 regression). `test_injury_report_history`, `test_c08_injury_origin_history`, `test_replay_origin` all pass; `test_form_replay` other tests pass.
- Refresh/context/source controls: `python -m unittest fantasy_projections.test_lead_calibration fantasy_projections.test_c10b_origin_context fantasy_projections.test_source_coverage -q` → **46 tests, OK**.
- Service/API/revision controls: `python -m unittest fantasy_projections.test_projections fantasy_projections.test_revision_store -q` → **147 tests, OK**.
- Static: `python -m py_compile fantasy_projections/sources.py fantasy_projections/service.py fantasy_projections/model.py fantasy_projections/replay_origin.py fantasy_projections/test_d36_sleeper_injuries.py` → `PY_COMPILE_OK`.
- Patch verification: `git apply --check` on a fresh baseline copy `/tmp/opencode/d36-applycheck` → nothing printed, exit 0 (`APPLY_CHECK_OK`); `git apply <patch>` then `diff -r <track>/fantasy_projections <applycheck>/fantasy_projections` → `DIFF_MATCH_OK`. Patch SHA-256 recorded above.
- Track cleanup: removed track `__pycache__`; temporary apply-check copy and probe removed before final handoff.

## 5. Regression coverage

`test_d36_sleeper_injuries.py` covers (synthetic contract-only fixtures; no real API/PDF data):
- **(a) Precedence/conflict:** fresh Sleeper `Out` vs PDF agreeing Out, PDF Available, PDF no-injuries/no listing, PDF missing Denver, and PDF fetch failure — all produce zero with `SLEEPER` provenance and `agrees`/`conflict`/`secondary_unavailable` diagnostics; Sleeper `no_designation`/`GTD`/`DTD`/`Available` vs PDF Out/Doubtful — all produce assume-playing with conflict recorded while the PDF edition is still stored and `status_as_of`/strict replay see only official PDF status.
- **(b) Normalization/fallback:** Out/Doubtful case-and-whitespace variants gate; GTD/game-time decision/DTD/day-to-day/Questionable/Probable/Available/null/blank are non-gating; unrecognized `Suspended`/non-string/IR fall through to PDF; missing `injury_status` field per player and entire payload missing field fall through; non-mapping players payload falls through without crashing; stale cached Sleeper directory and fetch failure fall through to PDF; empty payload is non-fatal.
- **(c) Secondary/unknown:** Sleeper unavailable with normal PDF produces the existing PDF zero; both sources unavailable produces `assumes_playing`/unknown with explicit `statusSource: "UNKNOWN"` provenance and no crash.
- **(d) Horizon/identity:** team with two upcoming games gets Sleeper status only on the first; second stays unknown/assumes-playing when no PDF row covers it; trade uses updated verified Sleeper team; unmapped player, wrong-team/mapping conflict, unverified team identity and inactive/off-roster/no-team entries are not primary-gated and record reasons/fall through.
- **(e) Cutoff/freshness:** observation at cutoff gates; observation/news after cutoff or future `news_updated` blocks primary; stale cached directory does not gate; malformed/missing `news_updated` is diagnosed metadata only; reader `as_of` excludes later snapshots; malformed observation time rejected; `fresh=False` rejected.
- **(f) Persistence/read-only:** snapshot table stores compact source-tagged rows; identical retry (live-only path) is idempotent and preserves snapshots; repeated refresh under existing PDF duplicate-diagnostic revision allocation appends by observation identity without rewriting earlier rows; later observation appends; snapshot-write failure still publishes labeled live-only Sleeper zero/error diagnostics; strict replay never uses Sleeper/live-only rows; roster/player/search lookups see the same selected status/source and perform no fetch/write; scorecard input sees selected zero basis; read-only reader does not migrate when table absent; migration is idempotent.
- **(g) PDF/offline/history controls:** PDF parser/edition/ledger behavior preserved in refresh tests; offline refresh reports primary unavailable and uses durable official PDF where present; offline with only cached Sleeper row stays unknown; existing injury parser/edition/C08 tests pass unchanged.

## 6. Limitations, handoff and merge instructions

- **Dependencies/contracts:** D36 is written against documented D12/D15/D34b contracts, which are not present in the frozen baseline. `_game_team_side` is the local verified game-side/team-identity seam; when D15's verified game-side/team-eligibility helper and D12's observation cutoff land, the coordinator should route selection through them (preserve `_sleeper_primary_selection` signature/semantics). `_sleeper_pdf_comparison` handles baseline PDF rows and `ambiguous` rows as `ambiguous` bucket; when D34b canonicalizes PDF conflict handling, verify its selected PDF status/ambiguity fields still map cleanly and rerun D34b/D15 conflict fixtures together with D36.
- **Shared-file collision points / merge order:** roadmap specifies merge D12 → D15/D34b together → D36. Shared hunks:
  - `sources.py`: new adapter inserted after `build_identity` and `build_identity` map/malformed-entry hardening; other D assignments (D15/D34/D34b/D35) also edit report/archive sections below; reconcile function-level additions, keep `parse_report`/`parse_report_edition`/`latest_injuries` intact.
  - `service.py`: `connect` migration hook; helpers inserted immediately after `_latest_reports`; `_refresh_build` early window/future computation + `future_injuries` partition, injury selection/comparison/diagnostics block, and roster-row directory guard. D12/D15/D34b also edit the PDF injury branch; apply D36's selection block around their merged PDF resolver, preserve their history diagnostics, and rerun online/offline refresh + publication conflict tests.
  - `model.py`: `forecast` injury normalization block adds default provenance keys only; preserve scoring/scoring-version behavior.
  - `replay_origin.py`: `production_forecast` injury provenance additions near injury resolution; coordinate with C08/D12/D15 provenance consumers, keep existing `injury`/`injuryAmbiguous`/`injuryCleared` fields.
- **Interpretation note:** detailed source contract says missing/malformed `news_updated` is diagnosed metadata that does not by itself discard a valid status, while verification item (e) mentions “malformed/future news_updated cannot gate as fresh primary”. Implemented per the detailed contract paragraph: malformed/missing is diagnosed but a valid fresh status still gates; a valid future timestamp is ineligible. Coordinator/reviewer should confirm this resolution.
- **No real-network/real-data verification:** all D36 tests/fixture payloads are synthetic contract-only. Fresh Sleeper directory payload, controlled refresh times and PDF layouts are injected at seams; no live Sleeper/NBA request, no real historical Sleeper data, no performance/activation claim. Real verification remains separate.
- **PDF status field semantics:** `sources.injuries.status` retains its existing PDF/history meaning for compatibility; primary availability/selected gate is exposed additively in `primary`/`sleeper`/`comparisons` and forecast `availability`. D15/D34b requirements remain active for the PDF secondary/fallback/historical path (no plan edits made in this track per dispatch constraints).
- **Pre-existing unrelated test failure:** `test_form_replay.ReplayRunnerTest.test_run_replay_short_circuits_unavailable_holdout_without_fitting` fails identically on the frozen baseline (predeclaration sha mismatch due read-only/fixture environment), not caused by D36.
- **Portable reproduction from integrated source:** `cd fantasy_projections/subagent_work/fantasy-projections-track-goal-corrective-d36-20261225-181422 && OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 NUMEXPR_NUM_THREADS=2 PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=. /home/aether/Documents/fantasy/fantasy-projections/fantasy_projections/.venv/bin/python -m unittest fantasy_projections.test_d36_sleeper_injuries -v` (after merge: package-qualified module name from integrated project root with the pinned `.venv`). Coordinator must rerun D36 + D15/D34b/C08/pdf-edition/refresh-publication tests on the merged track and on a temp restored DB copy; migrations are idempotent (`migrate_sleeper_injury_snapshots`).
- **Deliverables note:** only this report and the focused patch were written in main `implementation/`; no main source, plan, main DB, backup, frozen baseline or other-track files were edited. No candidate/model activation occurred.

## 7. Cleanup checklist

- Removed track `__pycache__`, `/tmp/opencode/d36-applycheck`, and temporary probe script after verification; no probe DB left in the track. Baseline, main DB/backup and other tracks untouched.
