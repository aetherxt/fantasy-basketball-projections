# D11 — Resolve the NBA season consistently for default Sleeper discovery

**Assignment:** D11 (corrective goal D; [dispatch brief](goal-corrective-d-dispatch-brief-20261225-181422.md); [roadmap](../plan/next-model-improvements.md#d11--resolve-the-nba-season-consistently-for-default-sleeper-discovery), finding also recorded in [audit-pre-fix-release-replay-20261225-044641.md](audit-pre-fix-release-replay-20261225-044641.md) §Findings D11).
**Status:** implementation complete in isolated track; no main source/plan edits; no candidate activation.
**Baseline:** run stamp `20261225-181422`; `fantasy_projections/subagent_work/fantasy-projections-baseline-goal-corrective-d-20261225-181422`; source tree SHA-256 `06697e766a6374be93e3655c5ffb99e4ddad8584ca7fd5cb6f9cc7c8a43f36dd`; plan SHA-256 `6cc08c85175fe881e3dec80a80f9b50f1386d06a0ad0868242137db95885d178`.
**Track:** `fantasy_projections/subagent_work/fantasy-projections-track-goal-corrective-d11-20261225-181422`.
**Focused patch:** `implementation/goal-corrective-d11-patch-20261225-220943.diff` (SHA-256 `9fc899280fcee5a3a3bd19c8f9351455035f163e4dced2a85f9475924fe751d7`; 3 changed files: 2 modified, 1 new test module).

## 1. Scope and defect fixed

Before D11, both legacy discovery entry points defaulted the Sleeper season to the current **calendar year**: CLI `leagues` parsed `--season` with `default=str(service.utc().year)` and the HTTP `GET /api/v1/leagues` route used `option(p, "season") or str(service.utc().year)`. The local guide ([usage.md](../usage.md)) documents the Sleeper/NBA season convention as the season's **starting year** (`2026` means 2026–27). In January 2027 the current NBA season is still `2026`, so an omitted-season lookup queried Sleeper's `2027` endpoint and returned no leagues; passing an explicit `2026` returned the league.

Implemented:

- Shared season resolution in `sources.py` (`nba-season-resolution-1`): explicit four-digit overrides are preserved without consulting Sleeper state; default lookups consult Sleeper `GET /v1/state/nba` and trust a valid four-digit `season` label within ±1 year of the documented UTC calendar fallback; any missing/malformed/out-of-bounds state or fetch error falls back to the documented nearby-season calendar rule (UTC month ≥ 7 → calendar year, else year − 1; July–September offseason maps to the upcoming starting year) and records a reason.
- `sources.discover(username, season=None)` now owns the default resolution so the CLI and HTTP API share one behavior. Response keeps the existing `username`, `userId`, `leagues` shape and per-league `{id, name, season}` entries; each league preserves its own reported season (numeric labels normalized to strings; missing/blank falls back to the resolved season; non-NBA leagues excluded), and adds top-level `season`, `seasonSource` and `seasonResolution` metadata.
- CLI `--season` default changed from `service.utc().year` to `None`, resolved at call time; HTTP `/api/v1/leagues` treats omitted/empty `season` as default and validates explicit four-digit values before any Sleeper request.
- Verified the discovery → league selection → refresh path still validates the same league season and scoring: `sources.league_inputs` still enforces `sport == "nba"`, refresh still rejects an NBA schedule/league season mismatch and unsupported nonzero scoring rules, and a successful refresh saves the league's season and exact scoring version/weights.

### Reproduction before/after

Synthetic offline probe (`/tmp/opencode/d11-probe.py`, temporary and deleted after the run) stubbed `service.utc`/`sources.utc` to `2027-01-12T15:00:00Z` and `sources.http_json` to local Sleeper fixtures: user `tester` (`u1`), `/state/nba` `{"season":"2026","season_type":"regular",...}`, `.../leagues/nba/2026` returning league `L2026` with `"season":"2026"`, and `.../leagues/nba/2027` returning `[]`. It invoked the public CLI `leagues --username tester` (omitted and explicit `--season 2026`) and the HTTP route `GET /api/v1/leagues?username=tester`.

Command (run from each tree root; baseline output shown before the fix):

```sh
PYTHONPATH=. OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 \
NUMEXPR_NUM_THREADS=2 PYTHONDONTWRITEBYTECODE=1 \
/home/aether/Documents/fantasy/fantasy-projections/fantasy_projections/.venv/bin/python \
/tmp/opencode/d11-probe.py
```

Before (baseline):
```
CLI_DEFAULT {"leagues": [], "userId": "u1", "username": "tester"}
CLI_DEFAULT_CALLS ["https://api.sleeper.app/v1/user/tester", "https://api.sleeper.app/v1/user/u1/leagues/nba/2027"]
CLI_EXPLICIT_2026 {"leagues": [{"id": "L2026", "name": "Dynasty 2026", "season": "2026"}], "userId": "u1", "username": "tester"}
CLI_EXPLICIT_CALLS ["https://api.sleeper.app/v1/user/tester", "https://api.sleeper.app/v1/user/u1/leagues/nba/2026"]
API_DEFAULT 200 {"leagues": [], "userId": "u1", "username": "tester"}
API_DEFAULT_CALLS ["https://api.sleeper.app/v1/user/tester", "https://api.sleeper.app/v1/user/u1/leagues/nba/2027"]
```

After (track):
```
CLI_DEFAULT {"leagues": [{"id": "L2026", "name": "Dynasty 2026", "season": "2026"}], "season": "2026", "seasonResolution": {"calendarFallbackSeason": "2026", "contractVersion": "nba-season-resolution-1", "fallbackReason": null, "offseasonBehavior": "trust_validated_sleeper_state_season_else_upcoming_calendar_year_from_july_1", "requestedSeason": null, "resolvedSeason": "2026", "rolloverMonth": 7, "rolloverRule": "utc_month_gte_7_uses_calendar_year_else_year_minus_1", "sleeperStateSeason": "2026", "sleeperStateSeasonType": "regular", "source": "sleeper_state"}, "seasonSource": "sleeper_state", "userId": "u1", "username": "tester"}
CLI_DEFAULT_CALLS ["https://api.sleeper.app/v1/user/tester", "https://api.sleeper.app/v1/state/nba", "https://api.sleeper.app/v1/user/u1/leagues/nba/2026"]
CLI_EXPLICIT_2026 {"leagues": [{"id": "L2026", "name": "Dynasty 2026", "season": "2026"}], "season": "2026", "seasonResolution": {"calendarFallbackSeason": "2026", "contractVersion": "nba-season-resolution-1", "fallbackReason": null, "offseasonBehavior": "trust_validated_sleeper_state_season_else_upcoming_calendar_year_from_july_1", "requestedSeason": "2026", "resolvedSeason": "2026", "rolloverMonth": 7, "rolloverRule": "utc_month_gte_7_uses_calendar_year_else_year_minus_1", "sleeperStateSeason": null, "sleeperStateSeasonType": null, "source": "explicit"}, "seasonSource": "explicit", "userId": "u1", "username": "tester"}
CLI_EXPLICIT_CALLS ["https://api.sleeper.app/v1/user/tester", "https://api.sleeper.app/v1/user/u1/leagues/nba/2026"]
API_DEFAULT 200 {"leagues": [{"id": "L2026", "name": "Dynasty 2026", "season": "2026"}], "season": "2026", "seasonResolution": {"calendarFallbackSeason": "2026", "contractVersion": "nba-season-resolution-1", "fallbackReason": null, "offseasonBehavior": "trust_validated_sleeper_state_season_else_upcoming_calendar_year_from_july_1", "requestedSeason": null, "resolvedSeason": "2026", "rolloverMonth": 7, "rolloverRule": "utc_month_gte_7_uses_calendar_year_else_year_minus_1", "sleeperStateSeason": "2026", "sleeperStateSeasonType": "regular", "source": "sleeper_state"}, "seasonSource": "sleeper_state", "userId": "u1", "username": "tester"}
API_DEFAULT_CALLS ["https://api.sleeper.app/v1/user/tester", "https://api.sleeper.app/v1/state/nba", "https://api.sleeper.app/v1/user/u1/leagues/nba/2026"]
```

## 2. Changed files

| Path | Change |
| --- | --- |
| `fantasy_projections/sources.py` | Added `nba-season-resolution-1` constants, patchable `utc()`, `_utc_moment`, `calendar_nba_season`, `resolve_nba_season`, `_season_text`, `_league_season`; extended `discover(username, season=None)` to resolve the default season, preserve explicit overrides, return `season`/`seasonSource`/`seasonResolution`, and preserve per-league season identity. No changes to `league_inputs`, `saved_inputs`, `build_identity` or other source behavior. |
| `fantasy_projections/__main__.py` | CLI `leagues --season` default is now `None` (runtime resolution); HTTP `GET /api/v1/leagues` passes omitted/empty season as `None` to `sources.discover` and keeps explicit four-digit validation. |
| `fantasy_projections/test_d11_sleeper_season.py` | New focused regression module (14 tests): calendar/state resolution, January/October fixtures, rollover sides and offseason behavior, explicit past/future overrides and errors, per-league season identity, CLI/HTTP parity, and discovery→refresh season/scoring validation. |

No schema migration, table or column change was added. No fixture files under `fantasy_projections/fixtures/` were changed.

## 3. Implementation contract

- **Contract version:** `sources.NBA_SEASON_RESOLUTION_CONTRACT_VERSION = "nba-season-resolution-1"`.
- **Constants:** `NBA_SEASON_ROLLOVER_MONTH = 7`; `NBA_SEASON_ROLLOVER_RULE = "utc_month_gte_7_uses_calendar_year_else_year_minus_1"`; `NBA_OFFSEASON_BEHAVIOR = "trust_validated_sleeper_state_season_else_upcoming_calendar_year_from_july_1"`.
- **Public helpers:** `sources.utc()` (UTC clock seam), `sources.calendar_nba_season(now=None)`, `sources.resolve_nba_season(season=None, *, now=None, state=None)`, `sources.discover(username, season=None)`.
- **Resolution semantics:**
  - Explicit season: any nonempty value must match `^[0-9]{4}$` (int labels accepted and normalized to string) and is returned unchanged (`source: "explicit"`); Sleeper `/state/nba` is not called. Invalid values raise `ValueError("season must be a four-digit Sleeper season")` (HTTP 400; CLI reports the error as before). Empty/omitted season means default.
  - Default: calendar fallback is computed first from UTC `now` (`utc()` when omitted; naive datetimes are UTC; offsets normalized to UTC): month ≥ 7 → calendar year, month < 7 → year − 1. The documented July–September offseason therefore maps to the upcoming starting year under fallback.
  - Trusted signal: `sources.http_json(f"{SLEEPER}/state/nba")`; if `state["season"]` is a valid four-digit value (booleans rejected, integers normalized) and within ±1 year of the calendar fallback, it is used (`source: "sleeper_state"`), including offseason `season_type` values such as `"off"`/`"pre"`. `season_type` is recorded in `sleeperStateSeasonType` but does not veto a bounded valid `season`.
  - Fallback: state fetch `OSError`/`ValueError`/`TypeError`/`KeyError`, missing/invalid payload or season, or an out-of-bounds season never fails discovery; the calendar fallback is used (`source: "calendar_fallback"`) with `fallbackReason` values `sleeper_state_unavailable: <Type>: <detail>`, `sleeper_state_missing_or_invalid_season`, `sleeper_state_invalid_payload`, or `sleeper_state_season_out_of_bounds: <stateSeason> vs <fallback>`.
- **Discovery response:** existing keys `username`, `userId`, `leagues` are preserved. New additive top-level keys: `season` (resolved/requested four-digit string), `seasonSource`, `seasonResolution` (`contractVersion`, `requestedSeason`, `resolvedSeason`, `source`, `calendarFallbackSeason`, `sleeperStateSeason`, `sleeperStateSeasonType`, `fallbackReason`, `rolloverMonth`, `rolloverRule`, `offseasonBehavior`). Each league entry remains `{id, name, season}` with `id` stringified; its own reported `season` is preserved (four-digit numeric/string normalized to string), blank/missing falls back to the resolved season, and leagues from other sports are still excluded. League rows are not overwritten with the requested/resolved season when they declare another season.
- **Refresh/league validation unchanged:** `sources.league_inputs` still raises `"Sleeper NBA league not found"` for non-NBA leagues; refresh still compares the NBA schedule `seasonYear` start year with `settings["season"]` (`"NBA schedule and Sleeper league are from different seasons"`), rejects unsupported nonzero scoring rules, and records the league season and `scoring_version(weights)` in the snapshot.

## 4. Verification commands and results

All commands used the pinned Python `/home/aether/Documents/fantasy/fantasy-projections/fantasy_projections/.venv/bin/python` from the track root with `PYTHONPATH=. OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 NUMEXPR_NUM_THREADS=2 PYTHONDONTWRITEBYTECODE=1`.

- Static: `python -m py_compile fantasy_projections/sources.py fantasy_projections/__main__.py fantasy_projections/test_d11_sleeper_season.py` → `PY_COMPILE_D11_OK` (track `__pycache__` removed after).
- New focused tests: `python -m unittest fantasy_projections.test_d11_sleeper_season -q` → `Ran 14 tests in 4.336s` / `OK`; verbose run also `Ran 14 tests`, `OK`.
- Closest existing modules:
  - `python -m unittest fantasy_projections.test_c24_league_season_scope -q` → `Ran 16 tests in 2.106s` / `OK` (scoped league/season scoring, calendar and live refresh consumers).
  - `python -m unittest fantasy_projections.test_projections -q` → `Ran 131 tests in 40.087s` / `OK` (CLI/API integration and refresh behavior).
- Reproduction probe: baseline output above shows default CLI/API calls to `.../leagues/nba/2027` with `leagues: []`; track output shows default resolution to `2026`, Sleeper state consultation, league `L2026` returned, and explicit `2026` still preserved without a state request.
- Patch verification: `make_patch.py <baseline> <track> implementation/goal-corrective-d11-patch-20261225-220943.diff` wrote 40,703 bytes, 3 changed files (`M __main__.py`, `M sources.py`, `A test_d11_sleeper_season.py`). On a fresh baseline copy under `/tmp/opencode/d11-applycheck`: `git apply --check <patch>` printed nothing and exited 0; `git apply <patch>` succeeded and `diff -r --exclude=__pycache__` against the track `fantasy_projections/` tree matched (`APPLIED_TREE_MATCHES_TRACK`). Patch SHA-256 `9fc899280fcee5a3a3bd19c8f9351455035f163e4dced2a85f9475924fe751d7`.
- Read-only/integrity: main DB SHA-256 remained `f548e75e8bcf843764383670bcb01f878059915d5e4576bc40f0d13901cf01b3` (matches baseline manifest); baseline source/plan untouched. No refresh was run against main; all refresh tests used temporary SQLite databases under `TemporaryDirectory`.
- Cleanup: removed temporary probe script/error logs, `/tmp/opencode/d11-applycheck`, and track bytecode; no probe DB left in the track.

## 5. Regression coverage

`test_d11_sleeper_season.py` covers:

1. **Reproduction (January 2027 default):** CLI `leagues --username tester` and HTTP `GET /api/v1/leagues?username=tester` with local Sleeper fixtures resolve `2026`, call `.../leagues/nba/2026` (never `2027`), return league `L2026` and `seasonResolution`; explicit API `season=2026` remains `explicit` with no state call.
2. **October and January of the same NBA season:** `2026-10-15` and `2027-01-12` both resolve `2026` with a valid state signal and with state unavailable fallback (with `fallbackReason`).
3. **Both sides of the rollover and offseason:** UTC `2027-06-30T23:59:59Z` → `2026`, `2027-07-01T00:00:00Z` → `2027`; UTC-offset boundary cases; July 15 2027 offseason state `"off"`/`"2026"` trusted, state `"pre"`/`"2027"` trusted, unavailable state falls back to upcoming `2027`.
4. **Explicit past/future overrides:** CLI and API `2025`/`2028` query the exact season endpoint, preserve each league's own season, skip `/state/nba`, set `source: "explicit"`; invalid explicit values (`26`, `abcd`, whitespace, booleans, non-numeric) raise/return HTTP 400 before any Sleeper fetch; empty `?season=` keeps default behavior.
5. **Trusted-signal bounds and malformed state:** numeric season labels accepted; ±1 nearby window; out-of-bounds (`2099`, `2019`, `0000`) and missing/invalid/non-mapping payloads fall back with explicit reasons; state fetch `OSError`/`ValueError`/`TimeoutError` never breaks discovery.
6. **Per-league season identity:** numeric IDs/season normalized to strings; a returned league declaring `2025` remains `2025` while resolved season is `2026`; missing/blank league season falls back to the resolved/requested season; non-NBA league excluded.
7. **League selection and refresh validation:** discovery output league season `2026` is consumed by refresh; snapshot stores `season: "2026"`, exact `scoringWeights` and `scoringVersion`; league settings season `2025` vs schedule `2026-27` is rejected; unsupported nonzero scoring rule is rejected; non-NBA league settings are rejected by `league_inputs`.

## 6. Limitations, handoff and merge instructions

- **Dependencies:** none on other D assignments for behavior. `sources.discover` default resolution and additive response fields are self-contained.
- **Shared-file collision points (coordinator merge order):**
  - `fantasy_projections/sources.py` is shared with D36 (fresh Sleeper player directory primary online source). D11 changes only the top-level imports (adds `date`), new constants/helpers after `http_json`, and `discover` (around lines 12–175 in the track copy). D36's `league_inputs`/player-directory changes should be preserved; reconcile adjacent top-of-file hunks if any.
  - `fantasy_projections/__main__.py` is shared with D09 (read-only DB connection selection), D41 (API handler/error envelope) and D14 (schema consumers). D11 changes only the `/api/v1/leagues` GET branch (lines ~212–220) and the `leagues` subparser `--season` default (lines ~331–334). Preserve D09/D41 handler and connection changes around those lines; no DB connection is opened by the discovery route.
  - `fantasy_projections/openapi.json` was intentionally not edited (owned by D14). `/api/v1/leagues` `season` remains an optional string parameter and its 200 response uses the permissive `Object` schema; D14/coordinator may add a description/default note and additive response field documentation without a schema break.
- **Coordinator checks:** rerun `test_d11_sleeper_season` plus affected CLI/API modules (`test_projections`, `test_c24_league_season_scope`) after merging shared `__main__.py`/`sources.py` edits; verify CLI/API default discovery on a restored DB/environment with real Sleeper reachability separately. No candidate or default model activation is involved.
- **Unresolved limitation / missing real-data verification:** no network access was available, so probe and regression fixtures are synthetic local Sleeper response contracts only. The real Sleeper `/state/nba` payload (especially its `season`, `season_type`, `league_season` and `league_create_season` values during the July–September offseason) was not fetched live; the implementation trusts a bounded valid `season` and falls back to the documented July 1 UTC rule otherwise. If genuine Sleeper evidence shows a different offseason label should be preferred (for example `league_create_season`), that is a follow-up contract adjustment, not verified here.
- **Portable reproduction command:**
  ```sh
  cd /home/aether/Documents/fantasy/fantasy-projections/fantasy_projections/subagent_work/fantasy-projections-track-goal-corrective-d11-20261225-181422
  OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 \
  NUMEXPR_NUM_THREADS=2 PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=. \
  /home/aether/Documents/fantasy/fantasy-projections/fantasy_projections/.venv/bin/python \
  -m unittest fantasy_projections.test_d11_sleeper_season.SleeperDiscoveryIntegrationTest.test_january_default_cli_and_api_resolve_2026_from_local_fixture -v
  ```
  Expected: one test `OK`; default CLI and API responses contain league `L2026` with season `2026` and `seasonSource: "sleeper_state"`.

Only this report and the focused patch were written in main `implementation/`; no main source, `plan/`, main DB, frozen baseline or other-track files were edited.
