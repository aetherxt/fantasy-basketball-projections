# D14 — Saved forecast JSON conforms to the documented OpenAPI 3.1 API

- **Assignment:** D14 (corrective goal D; [dispatch brief](goal-corrective-d-dispatch-brief-20261225-181422.md); [roadmap](../plan/next-model-improvements.md#d14--make-saved-forecast-json-conform-to-the-documented-api)).
- **Status:** implementation complete in isolated track; no main source/plan edits; no candidate activation; no database migration.
- **Baseline:** run stamp `20261225-181422`, baseline `fantasy_projections/subagent_work/fantasy-projections-baseline-goal-corrective-d-20261225-181422`; source tree SHA-256 `06697e766a6374be93e3655c5ffb99e4ddad8584ca7fd5cb6f9cc7c8a43f36dd`; plan SHA-256 `6cc08c85175fe881e3dec80a80f9b50f1386d06a0ad0868242137db95885d178`; main DB SHA-256 `f548e75e8bcf843764383670bcb01f878059915d5e4576bc40f0d13901cf01b3` and backup `0b3f8b7a8205bc03312904da81fcfafc675606450a8d447ca5ff39330f621987` unchanged.
- **Track:** `fantasy_projections/subagent_work/fantasy-projections-track-goal-corrective-d14-20261225-181422`.
- **Focused patch:** `implementation/goal-corrective-d14-patch-20261226-013026.diff` (SHA-256 `42bea29a7bd2ebf8ea892f8e6b213818f1248f3e66d477017ec6d86c4d28d55f`; 2 changed files: modified `openapi.json`, added `test_d14_openapi_contract.py`).

## 1. Scope and defect fixed

The published OpenAPI 3.1 schemas were inconsistent with actual saved forecast JSON:

- Legacy snapshots returned `null` for Roster `forecastWeeks`, `weekOrder` and `scheduleCalendar`, while the published `Roster` schema required non-null array/object values.
- Player and History `weekCounts` rows exposed legacy date-string week labels and `null` schedule-coverage fields (`scheduled`, `provisionalScheduled`, `provisionalScheduledGames`, `scheduleVerified`, `teamScheduledOneGame`), while the schemas rejected strings/nulls and Player's `week` combined `type: integer` with `oneOf`, making string weeks impossible.
- The Player search, evaluation and scorecard endpoints published only the broad `{"type":"object"}` `Object` schema, suppressing type errors for their structured responses.
- `ThresholdForecastStats.basis` omitted `assumes_playing` (legacy snapshot without saved draws reports that basis with unavailable coverage), and `ThresholdFamily`/`ThresholdProbability` `coverage` omitted the explicit `empty` history coverage state.
- The HTTP handler accepted `rosterId` selection on player search/projections/history and `asOf` on closing, but the OpenAPI parameter documentation omitted them.
- `advancedContext` (explanatory-only player context) and roster player rows were undocumented by typed schemas.

Reproduction probe (`/tmp/opencode/d14-probe/repro.py`, temporary; run against a fresh copied retained main DB with `PYTHONPATH=<baseline-or-track>` `/usr/bin/python3 repro.py <root> <copied-db>`, validating served HTTP responses with `jsonschema.Draft202012Validator` + `FormatChecker` against the `/api/v1/openapi.json` spec served over HTTP):

Before (frozen baseline):
```text
PARAMS .../players/search: ['leagueId', 'asOf', 'q']
PARAMS .../players/{nbaPlayerId}/projections: ['leagueId', 'nbaPlayerId', 'asOf', 'from', 'to', 'week', 'scoreToBeat', 'gameIds', 'fptsThresholds', 'minutesThresholds']
PARAMS .../players/{nbaPlayerId}/history: ['leagueId', 'nbaPlayerId', 'asOf', 'lastN', 'window', 'fptsThresholds', 'minutesThresholds']
PARAMS .../closing: ['leagueId', 'featureVersion']
RESPONSE_SCHEMA .../players/search: {'$ref': '#/components/schemas/Object'}
RESPONSE_SCHEMA .../evaluation: {'$ref': '#/components/schemas/Object'}
RESPONSE_SCHEMA .../scorecard: {'$ref': '#/components/schemas/Object'}
ROSTER legacy: schema=Roster errors=3 top={'forecastWeeks': 1, 'scheduleCalendar': 1, 'weekOrder': 1}
    forecastWeeks: None is not of type 'array'
    scheduleCalendar: None is not of type 'object'
    weekOrder: None is not of type 'array'
PLAYER legacy: schema=Player errors=137 top={'weekCounts': 137}
    weekCounts/0/provisionalScheduled: None is not of type 'integer'
    weekCounts/0/provisionalScheduledGames: None is not of type 'integer'
    weekCounts/0/scheduleVerified: None is not of type 'boolean'
    weekCounts/0/scheduled: None is not of type 'integer'
    weekCounts/0/teamScheduledOneGame: None is not of type 'boolean'
    weekCounts/7/week: '2025-10-20' is not of type 'integer'
HISTORY appearances: schema=History errors=48 top={'weekCounts': 48}
    weekCounts/0/provisionalScheduled: None is not of type 'integer'
    weekCounts/0/provisionalScheduledGames: None is not of type 'integer'
HISTORY teamGames: schema=History errors=48 top={'weekCounts': 48}
    weekCounts/0/provisionalScheduled: None is not of type 'integer'
    weekCounts/0/provisionalScheduledGames: None is not of type 'integer'
SEARCH: schema=Object errors=0 top={}
EVALUATION: schema=Object errors=0 top={}
SCORECARD: schema=Object errors=0 top={}
```

After (track):
```text
PARAMS .../players/search: ['leagueId', 'rosterId', 'asOf', 'q']
PARAMS .../players/{nbaPlayerId}/projections: ['leagueId', 'nbaPlayerId', 'rosterId', 'asOf', 'from', 'to', 'week', 'scoreToBeat', 'gameIds', 'fptsThresholds', 'minutesThresholds']
PARAMS .../players/{nbaPlayerId}/history: ['leagueId', 'nbaPlayerId', 'rosterId', 'asOf', 'lastN', 'window', 'fptsThresholds', 'minutesThresholds']
PARAMS .../closing: ['leagueId', 'featureVersion', 'asOf']
RESPONSE_SCHEMA .../players/search: {'$ref': '#/components/schemas/PlayerSearch'}
RESPONSE_SCHEMA .../evaluation: {'$ref': '#/components/schemas/EvaluationResponse'}
RESPONSE_SCHEMA .../scorecard: {'$ref': '#/components/schemas/ScorecardResponse'}
ROSTER legacy: schema=Roster errors=0 top={}
PLAYER legacy: schema=Player errors=0 top={}
HISTORY appearances: schema=History errors=0 top={}
HISTORY teamGames: schema=History errors=0 top={}
SEARCH: schema=PlayerSearch errors=0 top={}
EVALUATION: schema=EvaluationResponse errors=0 top={}
SCORECARD: schema=ScorecardResponse errors=0 top={}
```

Implemented:

- Fixed Roster legacy nullability (`forecastWeeks`, `weekOrder` nullable arrays; `scheduleCalendar` `anyOf` ScheduleCalendar/null) and added `SnapshotMeta` for shared saved-snapshot metadata fields (all missing-field values explicitly nullable).
- Unified Player and History `weekCounts` item schema: `week` accepts integer or string; `scheduled`, `provisionalScheduled`, `provisionalScheduledGames`, `scheduleVerified`, `teamScheduledOneGame` accept documented `null` unknown/unavailable coverage while retaining integer/boolean/non-negative types otherwise.
- Added typed `RosterPlayer`, `PlayerIdentity`, `PlayerSearch`, `AdvancedContext`, `AdvancedRecentGame`, `EvaluationResponse`, `ScorecardResponse`, `VersionedCoverageEntry`, `ExclusionDetail`, `MatchedComparison`, `ProvisionalSummary`, `VersionIdentity` and `ModelMetrics` schemas; Player/History/Roster/Search share `SnapshotMeta` via `allOf`; `Player.player` uses `PlayerIdentity`; `Player.advancedContext` is documented; search/evaluation/scorecard responses reference their typed schemas instead of `Object`.
- Corrected threshold schema enums (`assumes_playing` in `ThresholdForecastStats.basis`; `empty` in `ThresholdFamily.coverage` and `ThresholdProbability.coverage`).
- Documented `rosterId` query parameter on player search/projections/history and `asOf` query parameter on closing.
- Added focused regression module covering served-spec HTTP validation for legacy synthetic snapshots, refreshed synthetic snapshots (including official-status-zero forecast), copied retained snapshot, edge/missing-coverage cases, query parameter behavior, cross-checking documentation against tested responses, and negative wrong-type rejection.

## 2. Changed files

| Path | Change |
| --- | --- |
| `fantasy_projections/openapi.json` | Corrected nullable legacy fields, week-count types, threshold enums; added typed search/evaluation/scorecard/advanced-context/roster-player/shared metadata schemas; documented `rosterId` and closing `asOf` query parameters. |
| `fantasy_projections/test_d14_openapi_contract.py` | New 5-test regression module validating legacy/refreshed/copied-retained HTTP payloads and OpenAPI parameter/schema contract with a standards-compliant validator, plus edge and negative type checks. |

No source `.py` runtime modules were modified; no schema migration/tables/columns were added.

## 3. Implementation contract

- OpenAPI version remains `3.1.0`; response schemas use JSON Schema 2020-12 (`$schema` supplied by validator; `components.schemas` referenced with local `$ref`).
- New component schemas: `SnapshotMeta`, `PlayerIdentity`, `AdvancedRecentGame`, `AdvancedContext`, `PlayerSearch`, `RosterPlayer`, `VersionIdentity`, `VersionedCoverageEntry`, `ExclusionDetail`, `MatchedComparison`, `ProvisionalSummary`, `ModelMetrics`, `EvaluationResponse`, `ScorecardResponse`.
- Response contracts:
  - `GET .../rosters/{rosterId}/projections` and `POST .../refresh` → `Roster`; legacy `forecastWeeks`/`weekOrder`/`scheduleCalendar` may be `null`; `players[]` are typed `RosterPlayer`.
  - `GET .../players/search` → `PlayerSearch` (`matches` array of `PlayerIdentity` + `SnapshotMeta`).
  - `GET .../players/{nbaPlayerId}/projections` → `Player` (`weekCounts` nullable unknown fields/string or integer week; optional `advancedContext`).
  - `GET .../players/{nbaPlayerId}/history` → `History` (same week-count contract for both `window=appearances` and `window=teamGames`).
  - `GET .../evaluation` → `EvaluationResponse`; `GET .../scorecard` → `ScorecardResponse`; additive fields remain allowed via `additionalProperties: true` while known fields are type-checked.
- Query contract: `rosterId` (non-required string query) documented on player search/projections/history and accepted by snapshot selection; `asOf` (non-required date-time query) documented on closing and passed to `service.closing_audit(..., as_of=...)`.
- Missing/null semantics: intentional nulls are represented explicitly in `type: [..., "null"]` or `anyOf` with null; unknown schedule verification, unavailable provisional/scheduled/teamScheduledOneGame counts, legacy null forecast week order/calendar, absent advanced context (omitted), historical advanced rows with `legacyEvidence`/`retrospectiveApproximation`, and `no_upcoming_forecast` empty Player responses all validate.
- No database schema or migration added; older saved snapshots remain readable without rewriting.

## 4. Verification commands and results

All commands run from the track root with the pinned Python `/home/aether/Documents/fantasy/fantasy-projections/fantasy_projections/.venv/bin/python` and `OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 NUMEXPR_NUM_THREADS=2 PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=.` unless noted.

- Static: `python -m py_compile fantasy_projections/*.py` → `PY_COMPILE_ALL_OK` (track `__pycache__` removed afterward).
- New focused regression (with a copied retained DB path supplied through `D14_RETAINED_DB=/tmp/opencode/d14-probe/retained-copy.sqlite3`; the test copies it again with the SQLite backup API):
  `D14_RETAINED_DB=/tmp/opencode/d14-probe/retained-copy.sqlite3 python -m unittest fantasy_projections.test_d14_openapi_contract -v` → `Ran 5 tests ... OK` (all 5 pass, including copied retained snapshot HTTP validation).
- Served schema cross-check probe: baseline vs track `repro.py` on fresh copied retained DB → before output shown in §1 (Roster 3 / Player 137 / History 48 each / broad `Object` schemas); after output all endpoints 0 errors with typed schemas.
- Closest existing modules:
  - `python -m unittest fantasy_projections.test_thresholds.ThresholdOpenApiDocumentationTest fantasy_projections.test_thresholds.ThresholdServiceApiCliTest fantasy_projections.test_game_set_coverage -v` → 21 tests run, 20 OK, 1 environment-only error in `test_openapi_and_docs_document_game_set_coverage_additively` because the isolated track copy lacks root `README.md`.
  - With main root `README.md`/`usage.md` temporarily copied into the track root solely for docs-dependent existing tests (removed afterward): `test_game_set_coverage.GameSetComparisonCoverageTest.test_openapi_and_docs_document_game_set_coverage_additively`, `test_exact_weekly_probability.ExactWeeklyProbabilityTest.test_openapi_and_docs_record_path_version_and_convention`, `test_lead_calibration.LeadIntegrationTest.test_api_and_cli_expose_additive_lead_calibration_fields`, `test_thresholds.ThresholdOpenApiDocumentationTest` → `Ran 4 tests ... OK`.
- OpenAPI referential integrity check (all `$ref` targets resolve; 45 component schemas; OpenAPI 3.1.0) → no missing refs; all path response refs resolve.
- Patch verification: `git apply --check` on fresh baseline copy → exit 0 (no output); `git apply` then `diff -r` against track source subtree → identical (`APPLY_CHECK_OK`, `TREE_MATCH_OK`).
- Main DB and backup SHA-256 rechecked unchanged (`f548e75e…01b3`, `0b3f8b7a…1987`).

## 5. Regression coverage

- Legacy snapshot HTTP payloads: null `forecastWeeks`/`weekOrder`/`scheduleCalendar`; string legacy week labels; unknown `scheduleVerified`; unavailable/null `scheduled`, `provisionalScheduled`, `provisionalScheduledGames`, `teamScheduledOneGame`; `no_upcoming_forecast` with empty games; absent `advancedContext`; both history windows; search; evaluation; scorecard.
- Refreshed synthetic snapshot: refresh response `Roster` schema validation, official-status-zero `Forecast.availability` with `statusSource`/`statusPublishedAt`/team/detail; resolved provisional schedule counts with null verified/one-game verification; all served GET endpoints validate over HTTP.
- One-game week detail payload (`scheduled: 1`, `teamScheduledOneGame: true`, `singleQualifyingAppearance`, `oneEligibleGameRemaining`, verified schedule/source/version) validates in Player and History.
- Present/historical advanced context (`legacyEvidence: true`, `retrospectiveApproximation: true`, `availableFrom`, rolling window) validates; absent context remains valid.
- Query parameter semantics: `rosterId=7` vs `rosterId=8` selects the requested saved roster snapshot on search/player projections/history; omitted selects latest; closing `asOf` accepted and returned canonically; served OpenAPI documents all four parameters.
- Negative schema checks: wrong types for Roster arrays/calendar, Player week/week verification/provisional counts/advanced context, History provisional counts, Search matches, Evaluation models/threshold, Scorecard recordCount/leadTimeBuckets all rejected; schemas are not broad untyped objects for search/evaluation/scorecard.
- Copied retained snapshot test: copies retained DB via backup API, serves HTTP endpoints (roster, player, search, evaluation, scorecard, both history windows) and validates all responses against the served OpenAPI spec.

## 6. Limitations, handoff and merge instructions

- **D12 dependency (publication fields):** D12 owns separate model/data cutoff, request start, computed/observed time and durable publication/availability fields. D14 schemas use `additionalProperties: true` on response objects so additive D12 fields will not break validation, but the coordinator should add explicit typed properties (and `SnapshotMeta`/forecast/roster/player/history fields where applicable) after D12 merges, then rerun D14 validation. D12 must not remove intentional nullable/missing-coverage fields covered by D14.
- **D26 / D09 / D11 / D12 integration:** D26 scoring-source metadata and D09/D11/D12 response fields/semantics should be reconciled with `SnapshotMeta`/`Roster`/`Player`/`History` schemas during integration (roadmap merge step 3 explicitly requires merging D14 against integrated D09/D11/D12/D26 responses and validating both restored saved and freshly published fixtures). Keep `additionalProperties: true` for additive fields while adding typed top-level fields rather than reverting to `Object`.
- **Shared-file collision:** `openapi.json` is D14-owned; only this patch modifies it. If another track also edits `openapi.json`, reconcile at schema/property level; do not copy whole track trees. `test_d14_openapi_contract.py` is a new file, no collision.
- **Validator dependency:** the pinned shared venv does not include `jsonschema`; the regression module uses in-process `jsonschema` when available, otherwise invokes `/usr/bin/python3` (jsonschema 4.26.0 in this environment) or `D14_JSONSCHEMA_PYTHON`. If no standards-compliant validator is available the schema tests raise an explicit skip; coordinator should run with a Draft 2020-12 validator available (system Python works).
- **Refresh test scope:** refresh response validation uses the existing offline synthetic `service._refresh` fixture wiring (no network), while all GET payloads after refresh are validated through the normal HTTP handler. An end-to-end HTTP `POST /refresh` test would require mocking the live fetch pipeline; no network was used.
- **Retained snapshot test discovery:** `D14RetainedSnapshotContractTest` skips cleanly if no retained DB is found; it checks `D14_RETAINED_DB`, `FANTASY_PROJECTIONS_BASELINE_DB`, then repo-root `data/player-projections.sqlite3`, and always copies via SQLite backup API before opening. In the isolated track (no root data symlink) it was run with `D14_RETAINED_DB` pointing at a temporary copied DB.
- **No activation/migration:** no candidate/model activation, no main DB write, no plan edits; only this report and patch were written under main `implementation/`. Temporary probe/scratch files under `/tmp/opencode/d14-*` removed during cleanup.
- Portable reproduction command after merge (from project root with data present):
  `OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 NUMEXPR_NUM_THREADS=2 PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=. fantasy_projections/.venv/bin/python -m unittest fantasy_projections.test_d14_openapi_contract -v`

Only the report (`implementation/goal-corrective-d14-openapi-schema-conformance-20261226-013026.md`) and patch (`implementation/goal-corrective-d14-patch-20261226-013026.diff`) were written in main `implementation/`; no main source, `plan/`, main DB or other-track edits were made.
