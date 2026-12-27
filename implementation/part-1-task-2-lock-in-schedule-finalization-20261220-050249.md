# Part I task 2 — Fix Lock-In finalization after a schedule change

- **Report creation (UTC):** `2026-12-20T05:02:49Z` (`20261220-050249`)
- **Plan entry:** `plan/next-model-improvements.md` — Part I task 2, "Fix Lock-In finalization after a schedule change" (read-only; not edited, task not marked complete)
- **Track copy:** `/home/aether/Documents/fantasy/fantasy-projections-track-p1-t2-20261219-173500`
- **Frozen baseline:** `/tmp/fantasy-projections-merge-20261219-173500/baseline` (read-only reference)
- **Main project:** `/home/aether/Documents/fantasy/fantasy-projections` (not modified)
- **Data policy:** all tests and probes used temporary databases under `/tmp/opencode/p1-t2-*`; the track `data/player-projections.sqlite3` was not used for destructive testing and no data was imported or refreshed.

## 1. Scope and result

Implemented canonical schedule-aware Lock-In finalization, separated weekly and single-game grading outcomes, added append-only evidence history for re-resolution, and aligned direct evaluation and persisted scorecard exclusion/timing handling on the same schedule resolver.

Only five track-copy files changed:

| File | Diff size (baseline → track) | Role |
| --- | --- | --- |
| `fantasy_projections/schedule.py` | +529 / −70 (1,030 → 1,489 lines) | Canonical actual-resolution fields, provenance, identity/cancellation/eligibility evidence |
| `fantasy_projections/lock_in.py` | +734 / −90 (1,244 → 1,888 lines) | Per-game resolution state, independent timing validation, separate weekly/single grades, rich result history |
| `fantasy_projections/scorecard.py` | +475 / −73 (1,312 → 1,714 lines) | Shared clock/timing resolution, precise exclusions, saved-input persistence, read-side re-resolution after snapshot expiry |
| `fantasy_projections/evaluation.py` | +4 / −0 (197 → 201 lines) | Surface pending-final and precise exclusion counts/details from shared scan |
| `fantasy_projections/test_projections.py` | +2,439 / −15 (4,695 → 7,119 lines) | 13 new regression tests, shared helpers, 3 intentionally updated scorecard expectations |

No changes were made to `__main__.py`, `service.py`, `model.py`, `openapi.json`, retention code, plan files, main project files, or the frozen baseline. No schema migration was needed: new information is carried in existing JSON payload columns and existing `schedule`/`scorecard_inputs`/`scorecard_records` columns.

## 2. Findings and reproduction

### 2.1 Initial reproduction (baseline behavior)

A temporary probe (`/tmp/opencode/p1-t2-repro/repro.json`, removed during cleanup) reproduced the plan finding on three isolated temp databases:

| Scenario | Baseline result | Expected after task 2 |
| --- | --- | --- |
| Verified same-week move: saved `2026-12-11` week 8 → actual `2026-12-12` week 8, `verifiedTipoff` present, `timingVerified: true` | `gradeStatus: "pending"`, `reason: "reschedule_pending_verification"` despite verified actual timing | Gradeable once final/eligibility are confirmed |
| Same-date verified week move: saved date `2026-12-12` week 8 → actual date `2026-12-12` week 9, verified timing | `gradeStatus: "graded"`, `beat: true` | Exclude original weekly probability as `moved_outside_decision_week` unless authoritative eligibility evidence exists |
| Decision after actual tipoff: forecast pre-tip, verified tipoff earlier than `decisionAt` | `gradeStatus: "graded"`, `beat: true` (only 25h lead from forecast checked) | Exclude `decision_after_tipoff` |

### 2.2 Root causes and additional defects found

- Both `lock_in.finalize` and `_finalize_payload` treated any saved-vs-appearance date difference as pending, without distinguishing a verified same-week move from an unresolved move.
- A verified week change with an unchanged date was never checked for weekly eligibility.
- `decisionAt` was never compared independently against actual tipoff; equality to tipoff was not rejected.
- Single-game grading was tied to the weekly `grade_status`, so a DNP or pending sibling could discard otherwise valid played single-game results.
- Lock-In default resolver fell back to saved snapshot tipoff if the canonical resolver returned no resolved time, which could mask missing actual timing; schedule resolution did not expose saved/resolved values separately with provenance.
- Schedule changed-game-ID lookup could silently fall back to an older exact-ID revision when a newer revision omitted the old ID; no explicit identity evidence model existed.
- Schedule cancellation status and authoritative weekly-eligibility evidence were not parsed/preserved consistently; bare booleans and user-entered sources could be treated as authoritative.
- Scorecard/evaluation could silently skip ineligible revisions, reused saved tipoff when resolved timing was missing, and `_persist_snapshot_inputs` attempted to insert a null `lead_hours` (`NOT NULL` schema failure) when both saved and resolved tipoff were missing.
- Two probe-discovered fixes were required during implementation: preserving raw saved snapshot tipoff strings (`Z` not rewritten to `+00:00`) in `scorecard_inputs`, and mapping `resolutionStatus == "missing_tipoff"` to the `missing_tipoff` scorecard/evaluation exclusion instead of collapsing to a generic reason.

### 2.3 Existing tests encoding superseded behavior

Three existing scorecard tests intentionally updated to the task-2 contract because they asserted the old fallback/mismatch behavior:

1. `test_grading_recalculates_lead_and_excludes_at_or_after_actual_tipoff` — now requires official verified actual start for a moved game and asserts precise exclusion `scheduled_time_fallback_move` before verification and `forecast_at_tipoff` for the at-tip row.
2. `test_unresolved_reschedule_is_unverified_and_changed_tipoff_falls_back` — now requires `postponed_unresolved` and `scheduled_time_fallback_move` exclusions while unresolved (written 0), then grades the verified earlier tipoff after official `verifiedTipoff`.
3. `test_grading_recalculates_lead_from_official_start_and_clears_stale_grade` — now requires a verified actual start before grading a disputed moved game; provisional scheduled fallback stays ungraded and surfaced as an exclusion.

## 3. Implementation and contracts

### 3.1 `schedule.py` — canonical actual game resolution

- `resolve_game(db, league, game_id, *, cutoff=None, saved=None, season=None, actual=False, as_of=None)` remains backward compatible (`date`, `week`, `tipoff`, `revisionId`, `weekAssignmentSource`, `postponed`, `rescheduled`, etc.) and adds:
  - Separate saved and resolved fields: `savedDate`, `savedWeek`, `savedTipoff`, `resolvedDate`, `resolvedWeek`, `resolvedTipoff` (plus existing `date`/`week`/`tipoff` populated from resolved values).
  - Timing/assignment state: `tipoffSource`, `timingVerified`, `scheduledTimeFallback`, `weekAssignmentSource`, `weekAssignmentVerified`, `boundarySource`, `boundaryKnownFrom`, `weekAssignmentChanged`, `changedBoundaryAssignment`, `disputedMove`.
  - Identity/cancellation: `resolvedGameId`, `changedGameId`, `identityVerified`, `identitySource`, `identityEvidence`, `identityStatus`, `cancelled`/`canceled`, `postponed`.
  - Weekly evidence: `weeklyEligibilityVerified`, `weeklyEligibilitySource`, `weeklyEligibilityEvidence`.
  - `resolutionStatus`: `verified`, `scheduled_time_fallback`, `saved_snapshot_fallback`, `postponed_unresolved`, `missing_tipoff`, `cancelled`, `identity_unverified`.
  - Nested `provenance` with `saved`, `resolved`, `revision` (`id/source/knownFrom/season`), `boundary` (`revisionId/source/knownFrom/week/verified`), `weekAssignment`, `timing`, `identity`, `cancellation`, `postponed`.
- **No saved-tipoff substitution when a schedule revision exists.** `resolvedTipoff` is verified tipoff or scheduled-time fallback; if a revision has no scheduled or verified tipoff it remains `None` with `tipoffSource: "missing"` / `resolutionStatus: "missing_tipoff"` (or `postponed_unresolved`). Only the no-revision `saved_snapshot_fallback` path returns the saved tipoff.
- **Disputed moves are explicit.** Any date/week/tipoff change against saved values sets `disputedMove` and `rescheduled`; UTC offsets are normalized so the same instant (`2026-12-12T17:00:00-05:00` vs `2026-12-12T22:00:00+00:00`) is not a move.
- **Changed game IDs require verified evidence.** `_lookup_schedule_game` returns a changed-ID candidate when a newer revision drops the requested ID and shows a same-teams/date game, but marks it `identity_unverified` with evidence `matchBasis: "team_and_date_only"` rather than inferring identity. Explicit aliases (`gameIdAliases`, `identityAliases`, `gameIdReplacements` in payload/fixtures), a game's `replacesGameId`, or explicit identity source/verification fields can verify identity when the source is in `VERIFIED_IDENTITY_SOURCES` (`nba_official_record`, `nba_official_schedule`, `nba_official_final`, `sleeper_verified`, `sleeper_matchup_calendar`) and the alias target exists in that revision. User/synthetic/unverified aliases remain `identity_unverified`.
- **Cancellation/postponement parsing** accepts `P`/`POSTPONED` and `C`/`CANC`/`CANCELLED`/`CANCELED` markers plus status text/booleans in NBA parsing and normalized schedule inputs; `parse_nba_schedule` and `normalize_schedule_games` preserve optional weekly eligibility fields (including dict/bool/None).
- **Authoritative weekly eligibility** `_weekly_eligibility_evidence` only accepts verified sources (or a verified schedule payload source for an unsourced flag); bare saved-snapshot booleans and `user_entered`/synthetic sources are rejected.
- Schedule `gradingEligible` remains the schedule-layer eligibility check (`not unresolved and not cancelled and identity verified`). Consumers that grade disputed moves must additionally require `timingVerified` for disputed moves (Lock-In and scorecard do this explicitly).

### 3.2 `lock_in.py` — finalization, independent timing, weekly/single separation

- **Decision immutability preserved.** `record` still captures original week, game IDs, score, odds/probabilities, forecast revision reference, and snapshot. It now also copies optional explicit weekly-eligibility evidence keys from the snapshot game into `gameInputs`; existing decisions/snapshots are never rewritten.
- **Default resolver** `resolve_game_final` calls the canonical `schedule.resolve_game` with saved decision input and reads `resolvedTipoff` directly. A missing resolved tipoff stays `None` (pending) for the default resolver; only a custom resolver seam retains legacy saved-tipoff fallback when `resolver=` is explicitly supplied.
- **Independent strict timing validation.** Both forecast issue time and `decisionAt` are compared against resolved tipoff in UTC:
  - `forecastAfterTipoff = resolvedTipoff <= forecastIssuedAt`
  - `decisionAfterTipoff = resolvedTipoff <= decisionAt`
  - Equality is ineligible; `provenance.timing.equalityIneligible` records equality for either timestamp. UTC offsets representing the same instant normalize to the same instant.
- **Per-game result state.** Every game entry carries saved and resolved date/week/tipoff, `resolutionStatus`, `resolutionReason`, `timingVerified`, `identityVerified`, `disputedMove`, `changedBoundaryAssignment`, cancellation/postponement flags, `weeklyEligibility*`, and provenance (`outcome`, `schedule`, `timing`, `identity`, `cancellation`, `resolutionStatus`, `eligibility`). Single-game results carry their own `gradeStatus`/`reason`/`reasonCodes` and provenance.
- **Weekly grade precedence** in `_finalize_payload`:
  1. `identity_unverified` (pending)
  2. selected cancelled game → `game_cancelled` (excluded)
  3. missing final → `pending_final` (pending)
  4. unresolved reschedule/postponement/scheduled-time fallback on a disputed move → `reschedule_pending_verification` (pending)
  5. changed/unverified boundary assignment → `changed_boundary_assignment` (pending)
  6. forecast issue at/after tipoff → `forecast_after_tipoff` (excluded)
  7. decision at/after tipoff → `decision_after_tipoff` (excluded)
  8. verified cross-week move without authoritative eligibility evidence → `moved_outside_decision_week` (excluded)
  9. no selected games → `no_selected_games` (excluded)
  10. selected DNP → `non_appearance` (excluded)
  11. unverified decision eligibility source → `unverifiable_eligibility` (excluded)
  12. otherwise `graded`.
- **Single-game grade precedence** is per game and independent of weekly aggregation: identity → cancelled (`game_cancelled`, excluded) → missing final (pending) → reschedule pending (pending) → changed boundary (pending) → forecast/decision timing (excluded) → DNP (`non_appearance`, excluded) → unverified eligibility (excluded) → graded. A played selected game remains a valid single-game result when a sibling is DNP, pending, cancelled, or incomplete.
- **Cross-week eligibility:** a verified same-week moved game grades once final/eligibility confirmed. A verified cross-week move excludes the weekly event unless authoritative evidence exists in the decision input or schedule resolution with source in `AUTHORITATIVE_ELIGIBILITY_SOURCES` (`nba_official_record`, `nba_official_schedule`, `nba_official_final`, `sleeper_verified`, `sleeper_matchup_calendar`). Bare booleans, `user_entered`, and synthetic sources are rejected. Single-game grading for the moved game still proceeds independently when matching/timing are verified.
- **Output separation and backward compatibility:** top-level `gradeStatus`/`reason` remain the weekly status/reason for existing consumers. `weekly` includes `gradeStatus`, `reason`, `reasonCodes`, `beat`, `realizedBestFpts`, selected probability, and `provenance`. `singleGame[]` includes each game's independent status/reason/provenance. `games[]` exposes per-game resolution state and saved/resolved fields. `provenance` / `scheduleVerification` expose cross-week excluded IDs, authoritative IDs, game resolutions, cancelled/missing/identity/boundary/timing ID lists, and candidate flags (`decisionAfterTipoff`, `gameCancelled`, `movedOutsideDecisionWeek`, `identityUnverified`, `changedBoundaryAssignment`, etc.).
- **Append-only idempotence:** a result is appended only when the canonical payload excluding `recordedAt` differs. Repeated finalization with unchanged evidence returns `appended: false` and preserves prior rows. Superseded pending/excluded/graded results remain readable in `list_decisions` history; decision rows, odds, game inputs, and snapshot bytes are never modified.
- **Summary listing** retains existing keys and adds `weeklyGradeStatusCounts`, `weeklyExcludedReasons`, `weeklyPendingReasons`, `singleGameGradeStatusCounts`, `singleGameExcludedReasons`, `singleGamePendingReasons`, `resolutionStatusCounts`, `resolutionReasonCounts`, and `flagCounts`. Single-game observations now accumulate even when weekly status is not graded.
- Scoring rule remains strict `FPTS > scoreToBeat`; ties do not beat. Eligible sources, Doubtful/Out zero handling, Sleeper scoring/bonuses, and manual-refresh-only behavior are unchanged.

### 3.3 `scorecard.py` — shared resolution, precise exclusions, snapshot-expiry durability

- **Shared canonical clock/resolution.** `_resolve_grading_revision` calls `schedule.resolve_game` with saved `date/week/tipoff/weekAssignmentSource/weekAssignmentVerified`, preserving both raw saved fields and normalized saved fields, and overlays resolved date/week/tipoff. Missing resolved tipoff is not replaced with saved tipoff (prevents grading a revision whose actual start is unknown); `resolutionStatus`, `disputedMove`, cancelled/postponed, identity, weekly eligibility, and `scheduleProvenance` are carried on the revision.
- **Precise exclusion accounting** in `_revision_schedule_exclusion` / `_add_exclusion` / `_scan_revisions`:
  - `identity_unverified`, `game_cancelled`, `changed_boundary_assignment`, `postponed_unresolved`, `missing_tipoff`, `reschedule_unresolved`, `scheduled_time_fallback_move`, `forecast_at_tipoff`, `forecast_after_tipoff`, `unverified_timing`
  - plus grading exclusions: `pending_final`, `non_appearance`, `official_status_zero`, `expired_draws`.
  - Legacy counters (`unmatchedFinals`, `statusZeroExcluded`, `nonAppearancesExcluded`, `unverifiedTimingExcluded`, `expiredDraws`) remain populated. `unverifiedTimingExcluded` aggregates all timing/verification reasons. Details include player/roster/game/model/scoring/issuedAt, saved/resolved dates and tipoffs, resolution status, identity/cancellation/boundary flags, and schedule provenance.
  - Timing-ineligible revisions are retained in the resolution pool for exclusion reporting rather than silently dropped; latest eligible revision selection still chooses pre-tip forecasts.
- **Durable atomic input storage.** `_persist_snapshot_inputs` persists raw saved snapshot `date`, `week`, `tipoff` (including original `Z` text), and computes non-null saved `lead_hours` before INSERT/ON CONFLICT, fixing the `NOT NULL` failure when resolved timing is missing. Expired compact draws/quantiles remain protected on conflict. `scorecard_inputs` survives snapshot deletion and supports later correction/regrading.
- **Write and read-side consistency.** `update_scorecard` deletes stale grades for ineligible revisions, handles verified changed game IDs, and skips schedule-excluded inputs. `_load_record_bundle` re-resolves persisted records from `scorecard_inputs` saved metadata (so a later schedule correction can invalidate a stale grade even before refresh), recovers `saved_snapshot_fallback` records using persisted resolved date/week/tipoff (preserving custom `game_resolver` behavior), and records precise exclusion counts/details for suppressed records. `scorecard()` merges and deduplicates scan and record exclusions and returns `exclusionReasons`, `exclusionDetails`, `unverifiedTimingExcluded`, `pendingFinalsExcluded`, `statusZeroExcluded`, `nonAppearancesExcluded`, `expiredDrawsExcluded` alongside all existing summary keys.

### 3.4 `evaluation.py`

`evaluate()` consumes the same `_scan_revisions` canonical resolver path as scorecard and now exposes `pendingFinalsExcluded`, `exclusionReasons`, and `exclusionDetails` in addition to existing timing/status counters. No model metrics or selection rules changed.

### 3.5 CLI, HTTP, and untouched behavior

Existing CLI and HTTP routes already dispatch directly to these functions, so additive fields flow through automatically:

- `lock-in record/list/finalize` expose saved/resolved fields, weekly/single statuses, provenance, flags, history, and summary breakdowns.
- `evaluate --league` and `scorecard --league` expose `exclusionReasons`/`exclusionDetails` before and after snapshot deletion.
- `schedule show --league --game-id` exposes `resolution` and `actualResolution` with saved/resolved values, resolution status, and provenance.
- HTTP `GET /api/v1/leagues/1/evaluation`, `/scorecard`, and `/schedule?gameId=...` return the same values (tested on loopback with HTTP 200).
- Manual refresh remains required; no refresh call or pruning configuration change was introduced. Pruning/retention remains opt-in/off by default.

## 4. Regression tests and audit coverage

### 4.1 New test count and structure

- **13 new tests** added in `fantasy_projections/test_projections.py`:
  - 6 in `ScheduleAndGradingTest` (existing schedule/scorecard suite): resolver canonical fields/provenance/statuses; changed game ID identity; boundary week change/eligibility evidence; missing timing/cancellation statuses; precise scorecard/evaluation exclusions; missing-tipoff input durability across snapshot expiry.
  - 7 in `LockInDecisionTest`: verified same-week pending→graded idempotence; cross-week exclusion/verification and evidence history; timing equality/UTC validation; missing tipoff/cancellation/user-vs-verified eligibility; mixed DNP/incomplete independent singles; changed boundary/identity transition; full CLI/API integration with snapshot expiry immutability.
- Shared module-level test helpers added after `lock_appearance`: `schedule_test_game`, `store_schedule_test_revision`, `store_test_boundaries`.
- Test totals: **118 baseline tests (42 `test_form` + 76 `test_projections`) → 131 tests (42 `test_form` + 89 `test_projections`)**, all passing.

New test names:

1. `test_schedule_resolver_canonical_fields_provenance_and_statuses`
2. `test_schedule_changed_game_id_requires_verified_identity`
3. `test_schedule_boundary_week_change_and_weekly_eligibility_evidence`
4. `test_schedule_resolver_missing_timing_and_cancellation_statuses`
5. `test_scorecard_and_evaluation_surface_precise_schedule_exclusions`
6. `test_scorecard_missing_tipoff_inputs_survive_snapshot_expiry`
7. `test_lock_in_same_week_verified_reschedule_pending_then_graded_idempotent`
8. `test_lock_in_cross_week_move_excluded_weekly_single_graded_and_evidence_history`
9. `test_lock_in_timing_validation_equality_and_utc_offsets`
10. `test_lock_in_missing_tipoff_cancellation_and_user_vs_verified_eligibility`
11. `test_lock_in_mixed_dnp_and_incomplete_keep_independent_single_grades`
12. `test_lock_in_changed_boundary_pending_and_changed_game_id_identity`
13. `test_task2_cli_api_shared_resolver_and_snapshot_expiry_immutability`

### 4.2 Plan audit case coverage

| Audit case | Coverage |
| --- | --- |
| Same-week verified date change; real final pending → graded | `test_lock_in_same_week_verified_reschedule_pending_then_graded_idempotent`: scheduled-fallback move stays pending (`reschedule_pending_verification`), then official `verifiedTipoff` grades weekly + single; scorecard updated tests cover same transition |
| Same date, changed verified week | `test_lock_in_cross_week_move_excluded_weekly_single_graded_and_evidence_history`, `test_schedule_boundary_week_change_and_weekly_eligibility_evidence`: weekly `moved_outside_decision_week`, single gained; authoritative evidence accepts and grades; none/user/bare rejected |
| Changed earlier tipoff between forecast and decision | `test_lock_in_timing_validation_equality_and_utc_offsets`: decision-after-tipoff excluded even with pre-tip forecast, `leadHours` 27; forecast-equal both flags; `utc_equal_diff_zone` excluded |
| Exact equality to tipoff | `test_lock_in_timing_validation_equality_and_utc_offsets` (`decision_equal`, `forecast_equal`) and updated scorecard `forecast_at_tipoff` assertions; `equalityIneligible` provenance true |
| UTC offsets for same instant | `test_schedule_resolver_canonical_fields_provenance_and_statuses` (`same_instant` not a move) and `test_lock_in_timing_validation_equality_and_utc_offsets` (`utc_same_instant` graded with 6h lead; diff-zone equality excluded) |
| Missing actual start | `test_lock_in_missing_tipoff_cancellation_and_user_vs_verified_eligibility` (missing final then final still pending, `resolvedTipoff` null, source missing); `test_scorecard_missing_tipoff_inputs_survive_snapshot_expiry` (exclusions and persisted inputs) |
| Cancellation | Mixed four-game status test (`game_cancelled`, cancelled ID, singles preserved); schedule cancellation status test |
| User-entered vs verified eligibility | Same status test: unchanged scheduled fallback graded with `sleeper_verified` decision, excluded `unverifiable_eligibility` with `user_entered`; cross-week variants verify trusted source enforcement |
| One good result + one DNP or incomplete | `test_lock_in_mixed_dnp_and_incomplete_keep_independent_single_grades` (weekly excluded `non_appearance` or pending `pending_final`; played single still graded); mixed four-game test also grades played single among pending/cancelled/missing |
| Played → DNP → played correction | Existing `test_lock_in_pending_dnp_strict_ties_and_append_only_supersession` remains passing: append-only history grows from graded → DNP excluded → restored graded with all superseded rows readable; scorecard regression tests also pass |
| Repeated finalization idempotence | Same-week test, mixed incomplete test, cross-week excluded→graded transition, integration p1 repeat (`appended: false`, unchanged row counts), existing pending test |
| Changed game ID / team-date-only identity | `test_schedule_changed_game_id_requires_verified_identity` and `test_lock_in_changed_boundary_pending_and_changed_game_id_identity`: unverified candidate pending `identity_unverified`; verified `replacesGameId` revision grades and scorecard stores original game ID with actual FPTS |
| Changed boundary assignment pending | `test_lock_in_changed_boundary_pending_and_changed_game_id_identity`: weekly pending `changed_boundary_assignment`; scorecard/evaluation `changed_boundary_assignment: 1` and recordCount 0; schedule test covers provisional boundaries |
| CLI record/list/finalize; scorecard/evaluation routes; raw originals/history before/after snapshot expiry; shared timing resolver; precise exclusions | `test_task2_cli_api_shared_resolver_and_snapshot_expiry_immutability`: CLI record/list/finalize, CLI evaluate/scorecard/schedule show, loopback HTTP evaluation/scorecard/schedule, snapshot/decision/result/input/record row bytes unchanged before and after deleting snapshots; finalize after expiry fails `FORECAST_REVISION_EXPIRED` with original `issuedAt` |
| Scorecard/evaluation precise exclusions | Schedule/scorecard test and integration test assert named exclusion maps/details (`postponed_unresolved: 1`, `scheduled_time_fallback_move: 1`) and per-game details, not silent drops |

## 5. Validation commands and results

All commands run from `/home/aether/Documents/fantasy/fantasy-projections-track-p1-t2-20261219-173500` with `-B` to avoid bytecode writes in the read-only source directories.

### 5.1 Static parse check

```sh
python3 -B - <<'PY'
import ast
for name in ('fantasy_projections/test_projections.py','fantasy_projections/schedule.py',
             'fantasy_projections/lock_in.py','fantasy_projections/scorecard.py',
             'fantasy_projections/evaluation.py'):
    ast.parse(open(name).read())
print('syntax ok')
PY
```

Result: `syntax ok`.

### 5.2 Full suite

```sh
python3 -B -m unittest fantasy_projections.test_form fantasy_projections.test_projections -q
```

Result: **Ran 131 tests in 6.267s — OK** (final rerun after all edits; prior intermediate full run also 131 OK in 6.353s). Baseline count verified by AST count: 118 tests (`test_form.py` 42, `test_projections.py` 76); track count: 131 (`test_form.py` 42, `test_projections.py` 89).

### 5.3 Targeted classes

```sh
python3 -B -m unittest fantasy_projections.test_projections.ScheduleAndGradingTest -q
```

Result: **Ran 16 tests in 0.074s — OK** (10 existing + 6 new).

```sh
python3 -B -m unittest fantasy_projections.test_projections.LockInDecisionTest -q
```

Result: **Ran 18 tests in 5.054s — OK** (11 existing + 7 new; includes loopback HTTP and CLI smoke).

### 5.4 Observed integration assertions (from CLI/API regression test)

The integration test uses committed `fixtures/task5` raw/rev2 schedule data plus an official `nba_official_record` revision with verified `0022600805` tipoff `2026-12-15T22:00:00Z` and verified week 8/9 boundaries.

- Before snapshot expiry:
  - `scorecard`: `recordCount: 1`; `exclusionReasons: {"postponed_unresolved": 1, "scheduled_time_fallback_move": 1}`; `unverifiedTimingExcluded: 2`.
  - `evaluate`: model `m1` `playedGames: 1`, `meanLeadHours: 132.0`; same exclusion reasons; `exclusionDetails` identifies `0022600806` (`scheduled_time_fallback_move`, player `p2`, resolved tipoff `2026-12-12T00:30:00+00:00`) and `0022600902` (`postponed_unresolved`, player `p3`, resolved tipoff absent).
  - `scorecard_records`: 1 row for `p1`, game `0022600805`, date `2026-12-15`, week `9`, tipoff `2026-12-15T22:00:00+00:00`, lead 132h, actual 25.0.
  - `scorecard_inputs`: 3 rows preserving raw saved dates/weeks/tipoffs (`2026-12-12T22:00:00Z`, `2026-12-11T23:00:00Z`, `2026-12-16T23:00:00Z`) with non-null saved lead hours.
  - CLI Lock-In finalize:
    - `p1` (decision week 8, game moved to verified week 9): weekly `excluded` / `moved_outside_decision_week`, single game `graded` / beat true, resolved week 9, timing verified, provenance saved/resolved/revision/boundary/eligibility present.
    - `p2` (changed tipoff without verified actual start): weekly `pending` / `reschedule_pending_verification`, `resolutionStatus: scheduled_time_fallback`, `resolutionReason: scheduled_time_fallback_move`, timing not verified.
    - `p3` (postponed with missing tipoff): `resolutionStatus: postponed_unresolved`, resolvedTipoff null, source `missing`, single reason `reschedule_pending_verification`.
  - CLI list summary: weekly counts `{"graded":0,"pending":2,"excluded":1,"notFinalized":0}`, single counts `{"graded":1,"pending":2,"excluded":0}`, resolution status/reason counts and flags as asserted; decision weeks/game IDs/odds/inputs unchanged.
  - `schedule show --game-id 0022600805` and HTTP `/api/v1/leagues/1/schedule?gameId=0022600805`: `actualResolution` saved fields null, resolved date `2026-12-15`, week 9, tipoff `2026-12-15T22:00:00+00:00`, `resolutionStatus: verified`, `timingVerified: true`, `weekAssignmentVerified: true`, provenance revision `nba_official_record` and verified boundary week 9.
  - HTTP evaluation, scorecard, and schedule endpoints returned 200 with the same values.
- After deleting all rows from `snapshots`:
  - CLI list, evaluate, scorecard, schedule show, and HTTP evaluation/scorecard still return identical summary/exclusion/model/detail values from persisted inputs/records; all three Lock-In finalizations fail with `FORECAST_REVISION_EXPIRED` including original `issuedAt`.
  - `lock_in_decisions`, `lock_in_decision_results`, `scorecard_inputs`, and `scorecard_records` rows are byte-for-byte identical to the pre-expiry snapshots (and original snapshot rows were verified unchanged before deletion).
- Immutability/idempotence also asserted in Lock-In tests: repeated finalize `appended: false` / `changed: false`, history length stays 2 after pending→graded, snapshot bytes and decision rows unchanged, superseded results readable.

### 5.5 Temporary probe cleanup

Temporary reproduction/probe files under `/tmp/opencode/p1-t2-probe/` and `/tmp/opencode/p1-t2-repro/` were used to validate edge cases before being converted to permanent tests, then removed (`rm -rf /tmp/opencode/p1-t2-*`). No temporary databases or probe scripts remain.

## 6. Handoff notes and integration requirements

Task 2 is complete in the isolated track copy only; it has **not** been merged into main or the frozen baseline.

Shared-file integration notes:

1. **`schedule.py`** — additive resolver contract; keep existing keys and status precedence when merging with future schedule work. New trusted-source constants and `_lookup_schedule_game` changed-ID behavior are centrally defined here. Consumers should use `resolvedDate`/`resolvedWeek`/`resolvedTipoff` and `resolutionStatus`, and must treat a disputed move with scheduled-time fallback as provisional (`disputedMove && !timingVerified`), because schedule-layer `gradingEligible` intentionally does not encode that Lock-In/scorecard policy.
2. **`lock_in.py`** — result payload is additive but semantics changed for `gradeStatus`/`reason` (now weekly precedence with precise reasons), `singleGame` (independent per-game grades), and summary keys. Integrators should preserve `weekly` and `singleGame` blocks and use `_canonical_result` append-only history semantics. `record` now captures optional weekly-eligibility evidence in `gameInputs`; old decisions remain readable. Custom resolver callers retain legacy saved-tipoff fallback only through the explicit `resolver=` seam.
3. **`scorecard.py`** — scorecard records store resolved date/week/tipoff, while `scorecard_inputs` stores raw saved date/week/tipoff and saved lead. This split is required for snapshot-expiry re-resolution and should be preserved in any schema/retention merge. New exclusion maps/details and legacy counters are both exposed; keep `_dedupe_exclusions` to avoid double counting across snapshot scan and persisted-record reads. Three existing scorecard tests were updated to task-2 timing/fallback expectations.
4. **`evaluation.py`** — carries only the shared scan's new exclusion fields; do not fork resolution/timing logic away from `_scan_revisions`.
5. **No changes required in `__main__.py`, `service.py`, `model.py`, or `openapi.json`** for runtime behavior. If OpenAPI response schemas become strict/additionalProperties-enforced in a later task, document the new additive fields there.

Operational notes:

- Retention expiry was exercised by deleting snapshots while retaining compact `scorecard_inputs` and Lock-In results/decisions; the full suite's existing retention tests also pass. No retention apply or maintenance mutation was run against the track/project data DB.
- Manual refresh only, pruning off by default, Doubtful/Out zero, strict `FPTS > scoreToBeat`, Sleeper scoring and bonuses remain unchanged.
- All plan files remain unedited; task 2 is not marked complete in the plan.

## 7. Remaining work

- Merge/integrate the five shared-file changes into main in a separate integration step, resolving any conflicts with concurrent Part I tracks and rerunning the full suite.
- Update plan status/report links only when the integration owner elects to mark task 2 complete (out of scope for this task).
- Optional documentation follow-up: document additive Lock-In/scorecard/schedule response fields and exclusion reason names in OpenAPI/usage docs if consumers require schema descriptions.
- No other known blockers within task 2.
