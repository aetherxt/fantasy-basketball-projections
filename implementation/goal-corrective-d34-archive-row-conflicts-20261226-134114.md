# D34 — Resolve conflicting archive player and team rows before import

**Assignment:** D34 ([roadmap](../plan/next-model-improvements.md#d34--resolve-conflicting-archive-player-and-team-rows-before-import) lines 234–244; [dispatch brief](goal-corrective-d-dispatch-brief-20261225-181422.md); [pre-fix audit](audit-pre-fix-final-coverage-20261225-102136.md#d34--archive-row-ordering-changes-the-accepted-box-score)).
**Status:** implementation complete in isolated track; no main source/plan edits; no candidate activation.
**Baseline:** run stamp `20261225-181422`; `fantasy_projections/subagent_work/fantasy-projections-baseline-goal-corrective-d-20261225-181422`; source tree SHA-256 `06697e766a6374be93e3655c5ffb99e4ddad8584ca7fd5cb6f9cc7c8a43f36dd`; plan SHA-256 `6cc08c85175fe881e3dec80a80f9b50f1386d06a0ad0868242137db95885d178`.
**Track:** `fantasy_projections/subagent_work/fantasy-projections-track-goal-corrective-d34-20261225-181422`.
**Focused patch:** `implementation/goal-corrective-d34-patch-20261226-134114.diff` (94,218 bytes; SHA-256 `ac2b2cfb11966ff0457aef9c74fc2374a7b316600c7a5405166733441e053c14`; 4 changed files: `sources.py`, `final_coverage.py`, `service.py`, new `test_d34_archive_row_conflicts.py`).

## 1. Scope and defect fixed

Before D34, `sources.load_archive` wrote player and team rows into dicts with last-row-wins semantics and used the last player row's date as the whole game's date. A temporary synthetic Parquet fixture with the same `(game_id, player_id)` row twice (assists `0` and `7`) returned `ast=7` when the `0` row came first and `ast=0` when the `7` row came first. A reciprocal team pair with conflicting Team 1 rows (`pace=100, tov=10` vs `pace=90, tov=20` at 100 possessions) returned Team 1 pace `90` and Team 2 opponent turnovers/100 `20` in one order and pace `100` / opponent turnovers `10` in the reverse order. Two unique player keys in one game with dates Dec 1 / Dec 2 both passed through and switched the game's closing-evidence date and archive source revision when the rows were reversed. Baseline `final_coverage.archive_source_revision` hashed raw top-level lists in input order, so merely permuting equivalent rows changed the stored revision (`665c802df4cbe0ba` vs `fd606ecd29b01a41`).

Expected/after:

- Player `player_game_logs` rows are grouped by canonical `(game_id, player_id)` before persistence. Equivalent valid copies collapse to one deterministic row; conflicting valid copies (persisted box counts, participation/minutes, identity or team/opponent evidence) reject that key with deterministic structured diagnostics in both Parquet orders. No verified revision order exists in the archive schema, so Parquet row/file order is never used as revision evidence. A malformed duplicate is never silently discarded behind a valid copy: it is recorded as a malformed-row diagnostic and the key is withheld (the D33 raw-validation seam receives every raw row before collapse).
- `team_game_logs` rows use the same grouping/equivalence/conflict rules keyed by `(game_id, team_id)` before opponent-derived rows are constructed. A conflicting team key removes that team's compact row and leaves the reciprocal opposing team's dependent metrics unavailable for the import; exact duplicates collapse; unrelated valid pairs continue under the existing partial-import policy. Reciprocal `team_id`/`opp_team_id` pairing and a shared game date are validated before pairing, with structured diagnostics.
- Game-level date consistency is checked from all player/team rows of a game before per-row cutoff filtering, so a conflict straddling the cutoff is diagnosed and the disputed game's new appearances, inferred DNP rows, compact team rows and closing evidence are withheld. Unaffected games continue to import.
- `final_coverage.archive_source_revision` canonicalizes the accepted logical payload: top-level player rows sort by `(game, player)`, team rows by `(game, team)`, closing evidence by `game`, exact duplicate entries collapse, nested ordered evidence is preserved verbatim, and loader observation timestamps (`observedAt`/`availableFrom`) are excluded because they are re-observation metadata (the closing writer persists them separately). Permutations and deduplicated equivalents share one logical revision/hash; one changed accepted value yields a distinct revision. Provider file bytes are recorded separately as a per-partition SHA-256/byte fingerprint.

**Reproduction probe** (synthetic contract-only; run from the baseline root, then the track root). The probe writes temporary Parquet fixtures with one player row duplicated with `ast=0`/`ast=7`, one reciprocal team pair whose Team 1 duplicate rows vary pace/turnovers, and one two-player game with dates Dec 1 / Dec 2; it calls `sources.load_archive` (plus `final_coverage.archive_source_revision` for the date fixture) in both row orders:

```bash
cd <baseline-or-track-root>
OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 NUMEXPR_NUM_THREADS=2 \
PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=. \
/home/aether/Documents/fantasy/fantasy-projections/fantasy_projections/.venv/bin/python \
/tmp/opencode/d34-probe.py
```

Before (baseline), abridged to the order-dependent values:

```json
{"player_ast_zero_first":{"p1":7,"p2":0},"player_ast_seven_first":{"p1":0,"p2":0},
 "teams_pace100_first":{"1":[90.0,10.0,25.0,10.0],"2":[100.0,20.0,25.0,10.0]},
 "teams_pace90_first":{"1":[100.0,10.0,25.0,10.0],"2":[100.0,10.0,25.0,10.0]},
 "dates_dec1_first":{"dates":{"p1":"2026-12-01","p2":"2026-12-02"},"evidenceDates":["2026-12-02"],"revision":"archive:2027:665c802df4cbe0ba"},
 "dates_dec2_first":{"dates":{"p1":"2026-12-01","p2":"2026-12-02"},"evidenceDates":["2026-12-01"],"revision":"archive:2027:fd606ecd29b01a41"}}
```

After (track):

```json
{"player_ast_zero_first":{"p2":0},"player_ast_seven_first":{"p2":0},
 "teams_pace100_first":{},"teams_pace90_first":{},
 "dates_dec1_first":{"dates":{},"evidenceDates":[],"revision":"archive:2027:aa29d1f2911f49e6"},
 "dates_dec2_first":{"dates":{},"evidenceDates":[],"revision":"archive:2027:aa29d1f2911f49e6"}}
```

The same probe with `return_diagnostics=True` (covered by the new tests) yields identical rejected entries in both orders: `conflicting_archive_player_rows` for `p1` fields `["ast"]` values `{"ast":["0","7"]}` and `conflicting_archive_team_rows` for team `1` fields `["pace","tov"]` values `{"pace":["100.0","90.0"],"tov":["10.0","20.0"]}`.

**Implemented:**

- `sources.load_archive`: two-phase raw collection by canonical identity (`_canonical_archive_id`), per-game date aggregation across player/team rows before cutoff filtering, deterministic per-row normalization seams (`_normalize_archive_player_row`, `_normalize_archive_team_row`) run for every raw row, equivalence/conflict classification with normalized evidence, deterministic row selection, reciprocal/date pair validation, withholding of disputed/game-conflict evidence, `return_diagnostics=True` result carrying `contractVersion`, deterministic `rejected` entries, `blockedGames` and separate `providerFiles` fingerprints. Existing 3-/4-value return arity and unique-row baseline skip/raise behavior are preserved.
- `final_coverage.archive_source_revision`: canonical top-level sequence ordering/dedup, exclusion of closing observation timestamps, preserved nested ordering. `final_coverage.record_archive_success`: optional `diagnostics` keyword; blocked games' coverage/backlog are left untouched (previously accepted evidence preserved), observation status becomes `partial` with rejected/blocked details, and return/observation details expose the disputed identity and partition.
- `service._import_archive` / `_archive_record_success`: requests diagnostics when supported (with TypeError fallback to older loader signature), persists non-empty diagnostics in `archive:{season}` state, unit metadata/provenance, `import_integrity.audit`, and the coverage observation; marks the archive unit `partial`/retry-pending when keys are rejected while valid unrelated rows still follow the existing partial-import policy.

## 2. Changed files

| Path | Change |
| --- | --- |
| `fantasy_projections/sources.py` | Adds canonical archive identity/normalization/diagnostic helpers, separate `archive_provider_fingerprint`, and rewrites `load_archive` collection/team pairing so player/team duplicates and game-date conflicts are grouped, diagnosed, collapsed or withheld before import; carries `return_diagnostics=True` diagnostics and preserves existing default return arity. |
| `fantasy_projections/final_coverage.py` | Canonicalizes `archive_source_revision` top-level rows/team rows/closing evidence (stable keys, exact-duplicate collapse, nested order preserved, closing observation timestamps excluded); adds optional `diagnostics=` to `record_archive_success` to keep disputed games' coverage/backlog untouched and record partial observation diagnostics. |
| `fantasy_projections/service.py` | `_import_archive` requests loader diagnostics with older-signature fallback, persists rejected/blocked diagnostics and provider fingerprints in archive state/import-unit metadata/provenance/coverage observation, marks rejected imports partial, and forwards diagnostics to `record_archive_success` through `_archive_record_success`. |
| `fantasy_projections/test_d34_archive_row_conflicts.py` | New focused regression suite (18 tests) covering player/team duplicate conflicts in both orders, equivalent repeats, malformed duplicates, participation/team/opponent disagreements, reciprocal/date pairing, game-date conflicts before and straddling cutoff, service-level prior-evidence preservation and partial-import policy, canonical revision permutations/dedup/change/nested order, next-day observation stability and separate provider fingerprints. |

## 3. Implementation contract

**No schema migration or table/column change was added.** Existing `appearances`, `team_games`, `closing_evidence`, `final_coverage`, `import_unit_*`, `final_source_observations` and `archive:{season}` state shapes are reused; new fields are additive and only emitted when non-empty/requested.

**Loader API (`sources.load_archive`).**
- Default arity unchanged: `(rows, injuries, compact_teams)`; `return_evidence=True` → `(rows, injuries, compact_teams, evidence)`; `return_diagnostics=True` appends one diagnostics dict (`5` values with evidence, `4` without).
- Diagnostics contract version: `contractVersion = "archive-import-diagnostics-d34-1"`.
- `rejected` entries are deterministically sorted by `(partition, game, player|team, code, canonical JSON)` and always include `code`, `partition` (`player_game_logs` or `team_game_logs`), `game` and the disputed identity (`player` or `team`); conflict entries include `fields`, `values` (sorted display strings per differing field) and `copies`. Codes: `conflicting_archive_player_rows`, `malformed_archive_player_row`, `conflicting_archive_team_rows`, `malformed_archive_team_row`, `conflicting_archive_game_date` (also `partitions`, `dates`, `playerDates`, `teamDates`), `opponent_not_reciprocal`, `team_pair_date_mismatch`.
- Malformed duplicate diagnostics include `duplicate: true`, sorted `fields` and `reasons`; a single (non-duplicate) malformed row retains the baseline unique-row behavior (skip blank minutes/incomplete box columns, raise conversion/date errors — the documented D33 raw-validation seam `_normalize_archive_player_row`/`_normalize_archive_team_row` must validate every raw row before these branches).
- `blockedGames` lists every game with rejected evidence. Player-key/team-key rejection withholds only the disputed key (player) or pair (team); a game-level date conflict withholds all player rows, inferred DNP rows, compact team rows and closing evidence for that game. Closing evidence/features are withheld for blocked games.
- Canonical identity: scalar IDs are compared as stripped text (`_canonical_archive_id`); normalized evidence compares numeric values numerically (int/float equivalence), booleans distinctly, dates as ISO text; equivalent copies collapse to a deterministic canonical copy (`min(canonical JSON)`), never row/file order. No verified revision-order column exists in the archive schema, so conflicts are rejected in every row order.
- `providerFiles` is a separate audit fingerprint map (`partition -> {sha256, bytes}`) computed from exact provider files; it is never part of the logical revision identity.

**Revision contract (`final_coverage.archive_source_revision`).**
- Payload shape and return unchanged: `(payload_hash_hex, "archive:<season>:<first16hex>")`.
- Top-level `rows` sort by `(game, player)`, `teamRows` by `(game, team)`, `closing` by `game`; exact duplicate canonical entries collapse; dict keys are sorted by JSON serialization; nested lists (e.g. closing `timeline`/ordered evidence) keep their order. Closing `observedAt`/`availableFrom` are excluded from the logical hash (re-observation metadata persisted separately by the closing writer), so next-day re-extraction of the same logical archive keeps a stable revision/hash/known-from.
- Changing one accepted row/team/closing value or reordering nested ordered evidence yields a distinct digest. Previously stored revision strings remain valid stored references (same string format), but an archive observation created before this change may differ once because the old digest included observation timestamps and input order; after that first canonical revision no artificial per-import churn occurs.

**Import/coverage contract.**
- `record_archive_success(..., diagnostics=None)` keeps the existing signature additively. For any `blockedGames` entry it skips that game's coverage/backlog update entirely, preserving previously accepted appearance/team/coverage/closing evidence untouched and preventing the attempted import from certifying complete coverage; observation status is `partial` (and unit outcome/retry-pending partial in service) with `details.rejected`, `details.blockedGames`, `details.blockedGamesSkipped`, and returned `rejected`/`blockedGames`. Unrelated valid rows/team pairs/games are still written under the existing partial-import policy.
- `service._import_archive` persists non-empty diagnostics in `archive:{season}` (`diagnostics`), import-unit metadata/provenance (`diagnostics`), `import_integrity.audit`, and the source observation details; normal conflict-free imports produce byte-identical metadata/state except for the additive `providerFiles` audit map (omitted when temp paths are unavailable, e.g. mocked `archive_files`).

## 4. Verification commands and results

Run from the track root with the pinned Python and environment from the dispatch brief unless noted:

- Static compile:
  `PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=. <pinned-python> -m py_compile fantasy_projections/sources.py fantasy_projections/final_coverage.py fantasy_projections/service.py fantasy_projections/test_d34_archive_row_conflicts.py` → `PY_COMPILE_OK` (exit 0).
- New focused suite + closest existing archive/coverage/period/import modules:
  `OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 NUMEXPR_NUM_THREADS=2 PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=. <pinned-python> -m unittest fantasy_projections.test_d34_archive_row_conflicts fantasy_projections.test_final_coverage fantasy_projections.test_import_integrity fantasy_projections.test_closing_evidence fantasy_projections.test_periods`
  → `Ran 76 tests in 3.312s` — `OK (skipped=1)` (one existing optional-stack skip; new module alone: `Ran 18 tests ... OK`).
- Closest archive-consumer/form/injury modules:
  - `... -m unittest fantasy_projections.test_form` → `Ran 57 tests in 2.172s` — `OK`.
  - `... -m unittest fantasy_projections.test_injury_report_history` → `Ran 29 tests in 0.864s` — `OK (skipped=3)` (existing optional skips).
  - `... -m unittest fantasy_projections.test_c09_final_completion` → `Ran 8 tests in 1.285s` — 7 pass, 1 error `test_cli_api_as_of_and_ordinary_consumers` at `ThreadingHTTPServer(("127.0.0.1", 0), ...)` with `PermissionError: [Errno 1] Operation not permitted` before any HTTP request; this is the known loopback-socket sandbox restriction recorded in the pre-fix audit, not a D34 regression. Combined form/injury/c09 run: `Ran 94 tests in 4.205s`, `FAILED (errors=1)` (same loopback error), 3 skips.
- Patch generation:
  `python3 .../subagent_work/d-goal-tools/make_patch.py <baseline> <track> implementation/goal-corrective-d34-patch-20261226-134114.diff` → `wrote ... (94218 bytes); 4 changed files`; `sha256sum` → `ac2b2cfb11966ff0457aef9c74fc2374a7b316600c7a5405166733441e053c14`.
- Patch verification on fresh baseline copy `/tmp/opencode/d34-applycheck`:
  `cp -a <baseline> /tmp/opencode/d34-applycheck && cd /tmp/opencode/d34-applycheck && git apply --check <patch>` → exit 0 silent; `git apply <patch>` → exit 0; `diff -r --exclude=__pycache__ /tmp/opencode/d34-applycheck <track>` → no output (`DIFF_MATCH_OK`).
- Main-tree preservation check: `sha256sum data/player-projections.sqlite3 plan/next-model-improvements.md` → `f548e75e8bcf843764383670bcb01f878059915d5e4576bc40f0d13901cf01b3` (DB) and `6cc08c85175fe881e3dec80a80f9b50f1386d06a0ad0868242137db95885d178` (plan), both unchanged; `diff -rq <baseline> <track>` shows only the three modified source files plus the new test module; frozen baseline untouched.

## 5. Regression coverage

| Assignment case | Covered by |
| --- | --- |
| Same player-game row twice with assists 0 vs 7; reverse row order; both orders same diagnosed conflict | `ArchivePlayerConflictTest.test_player_duplicate_conflict_same_diagnosis_both_orders` (also probe §1) |
| Equivalent player repeats collapse without diagnostics; deterministic row and equal revision | `ArchivePlayerConflictTest.test_player_equivalent_repeats_collapse_without_diagnostics` |
| Malformed duplicate reaches diagnostics even when another copy is valid (null field, zero minutes) | `ArchivePlayerConflictTest.test_player_malformed_duplicate_reaches_diagnostics` |
| Valid copies disagree on participation/minutes, team or opponent identity → rejected key with fields | `ArchivePlayerConflictTest.test_player_duplicate_disagreements_on_participation_team_and_opponent` |
| Conflict where DB already has accepted evidence: previous appearance/known-from/revisions/coverage/closing preserved; attempted import does not certify or supply disputed row | `ArchiveImportServiceIntegrationTest.test_player_conflict_partial_import_preserves_prior_evidence` |
| Fresh conflict: disputed key withheld, sibling valid key and unrelated game follow partial-import policy; observation partial, unit partial/retry, diagnostics in state/metadata/audit/observation | `ArchiveImportServiceIntegrationTest.test_conflict_fresh_import_withholds_disputed_game_but_imports_unrelated` |
| Team duplicate pace 100/90 and turnovers 10/20 at 100 possessions plus unchanged opposing row; either order leaves disputed team own metrics and opposing dependent metrics unavailable | `ArchiveTeamConflictTest.test_team_duplicate_conflict_both_orders_withholds_pair` |
| Identical team duplicates collapse; unrelated valid pairs stay under import-unit policy | `ArchiveTeamConflictTest.test_team_exact_duplicates_collapse_without_diagnostics`; service tests assert game K pair/coverage continues |
| Team malformed duplicate diagnosed with partition/identity/fields | `ArchiveTeamConflictTest.test_team_malformed_duplicate_is_diagnosed` |
| Reciprocal opponent IDs and shared game date validated before pairing | `ArchiveTeamConflictTest.test_team_pair_reciprocal_opponents_and_shared_date_validation` (`opponent_not_reciprocal`, `conflicting_archive_game_date`) |
| Team conflict preserves earlier verified values on rejected import and reports identity/partition through shared diagnostics | `ArchiveImportServiceIntegrationTest.test_team_conflict_service_preserves_prior_and_partial_policy`, `test_team_conflict_fresh_import_withholds_pair_and_certification` |
| Two-player game with different valid dates, reversed order: same game-level conflict; withhold appearance, inferred DNP, team and closing evidence; preserve unaffected game | `ArchiveGameDateConflictTest.test_game_date_conflict_withholds_game_evidence_both_orders` |
| Both dates before cutoff and conflict straddling cutoff; per-row filtering cannot hide contradiction; unaffected game cutoff/date attribution consistent | `ArchiveGameDateConflictTest.test_game_date_conflict_straddling_cutoff_is_not_hidden`; `ArchiveImportServiceIntegrationTest.test_game_date_conflict_service_withholds_all_game_evidence` (appearance/DNP/team/closing absent for G; H appearance/coverage/closing dates Dec 1) |
| Canonical archive payload: permutations/dedup equal revision/hash; changed accepted value distinct; nested order preserved | `ArchiveRevisionCanonicalizationTest.test_archive_source_revision_permutations_dedup_and_nested_order`, `test_archive_source_revision_from_load_duplicates_and_changed_value` |
| Next-day permutation against existing observation: stable stored source revision, last-success revision, known-from; separate provider file fingerprint differs; dedup repeat no churn | `ArchiveRevisionCanonicalizationTest.test_observation_stable_across_next_day_permutation` |

All regression evidence is synthetic/contract-only; no real-data/network verification was performed. No candidate activation or model comparison was performed.

## 6. Limitations, handoff and merge instructions

**Dependencies and merge order.**
- **D33 (raw box/participation/team metric validation):** roadmap order is D33 → D34. D33's validation must run for every raw row *before* D34 equivalence/withhold decisions; the explicit seams are `sources._normalize_archive_player_row` and `sources._normalize_archive_team_row` (called for every raw row in a duplicate group, and for unique rows where baseline behavior is skip/raise). If D33 validation raises its structured error for a malformed row (including a malformed duplicate with a valid twin), let that exception propagate before the D34 failure/diagnostic branch; the archive unit rolls back under the existing transaction policy and preserves prior accepted rows/coverage. D34's own `malformed_archive_*_row` diagnostics are the isolated-track fallback until D33 is composed. Coordinate normalized comparisons (int/float equivalence, canonical IDs) with D33's normalized row shape; if D33 changes field names/participation flags, update `_player_row_evidence`/`_team_row_evidence` accordingly.
- **D31 (completeness outcome):** D34 withholds coverage/backlog updates for games in `diagnostics["blockedGames"]` (leaving prior coverage untouched) and marks the archive observation `partial` with `details.rejected`/`details.blockedGames`. D31 owns team participation/completeness/partition-settlement diagnostics; it should consume these blocked/rejected diagnostics for its precise incomplete/invalid reasons and avoid certifying complete coverage from a partial/blocked import. Collision points in `final_coverage.py`: `record_archive_success` parameter list/loop/status/details and `archive_source_revision`; D31 edits validation/evaluation/team-inference functions.
- **D32 / D32b (source-observation chronology/provenance):** D32 changes `_upsert_observation` (called by `record_archive_success`); D32b owns archive observation chronology, last-success fields and partition transitions in `record_archive_success`/`record_archive_failure`. Our `record_archive_success` hunk is additive (`diagnostics=None`, blocked-game skip, status/details/return fields) and our `record_archive_success` call still passes the same positional/keyword arguments plus `diagnostics` only when non-empty. Reconcile function-level, preserve `source_revision`/`payload_hash` canonical behavior and ensure D32b does not reintroduce loader `observedAt`/`availableFrom` into the archive revision. Retained stored revision strings remain valid in format (`archive:<season>:<16hex>`); because pre-D34 digests included observation timestamps and input order, an existing archive observation may produce one new canonical revision on the first post-merge import (known-from refreshes once), then remains stable. No migration/rewrite of retained references is required.
- **Shared `sources.py` collisions:** D35 rewrites archive event/discipline logic inside `load_archive` (event loop and validation regions); D34 does not change the event loop, only the player/team collection region (baseline lines ~290–313 and ~548–580, now rewritten/repositioned), closing-feature attach skip, status-loop skip and the return/evidence tail. D35's archive event hunks must be composed with D34's collection/pairing code rather than overwriting it; D34b/D36 touch report/injury/Sleeper functions and should not overlap our collection/pairing helpers or diagnostic fields. D34's `load_archive` signature adds `return_diagnostics=False` and `service._import_archive` calls it with a `"return_diagnostics" in str(error)` TypeError fallback so existing mocks/older callers returning 3/4-tuples still work.
- **Recommended integration order:** D33 → D34 → D35 → D35b/D31, with D32/D32b reconciled into the same `final_coverage.py` archive/observation block; rerun producer/consumer archive tests and D34 tests after each merge. Do not copy whole track directories; apply focused diffs and inspect function-level collisions.

**Coordinator checks to rerun.**
- Full suite in an environment that permits loopback HTTP (the sandbox blocks `ThreadingHTTPServer(("127.0.0.1", 0))`, which affects C09/HTTP parity tests unrelated to D34), plus the D34 module, `test_final_coverage`, `test_import_integrity`, `test_closing_evidence`, `test_periods`, `test_form`, `test_injury_report_history`, `test_c09_final_completion`, and history/grading consumers (`test_c15a_history_participation`, `test_history_window`, `test_grading_consumers`).
- Verify archive revision stability on an existing DB copy (day-1 import then next-day permuted/dedup payload: stable `source_revision`, `last_success_revision`, `known_from`), and inspect one-time revision transition for pre-existing observations.
- Confirm a rejected/blocked conflict import on a prior DB leaves prior appearance/team/coverage/closing evidence untouched and `archive_source_settled`/unit settled false.

**Portable reproduction command** (synthetic temp DB/Parquet only; no real data/DB path writes):

```bash
cd <integrated-source-root>
OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 NUMEXPR_NUM_THREADS=2 \
PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=. <pinned-python> -m unittest \
  fantasy_projections.test_d34_archive_row_conflicts -v
```

Expected output: `Ran 18 tests ... OK`. For the §1 probe on any source root (synthetic Parquet under a temporary directory, no saved DB), expect before-baseline order-dependent player/team/date values vs after-track withheld rows/teams/evidence and equal revision/date diagnostics for both row orders.

**Unresolved limitations / missing verification.**
- Synthetic fixture/contract-only tests; no real archive Parquet or main DB refresh was run (main DB was only inspected read-only; no network). Real-data volume/performance and historical DB compatibility remain for integrated verification.
- The archive Parquet schema has no verified revision-order field, so D34 rejects all conflicting valid copies regardless of row/file order; if a future verified revision source is added, it must be explicit and validated, never order-derived.
- `opportunities.derive_features_from_paths` reads raw `team_game_logs` directly for opportunity features and was outside this assignment's `sources.py`/`final_coverage.py` ownership; it was not changed. Coordinate with the opportunity-feature owner if the same team-conflict withholds are needed there.
- Provider file fingerprints (`providerFiles`) are recorded in archive state/import-unit metadata/provenance and returned diagnostics, not in the coverage observation details; they are omitted when paths are unavailable (mocked/fake paths).
- Direct callers of `final_coverage.record_archive_success` that bypass `sources.load_archive` do not get loader-level dedup; existing mocked duplicate payloads still hit `revision_store` conflict/rollback (preserved baseline behavior).
- Baseline unique-row malformed handling (skip blank minutes/incomplete box; raise conversion/date errors) is preserved until D33's structured raw validation is merged; malformed duplicates already receive structured D34 diagnostics/withhold in this track.

Only this final report and the focused patch were written in main `implementation/`; no main source, plan, DB, backup, frozen baseline, d-goal-tools or other-track edits were made. Temporary scratch paths `/tmp/opencode/d34-*` were removed after verification.
