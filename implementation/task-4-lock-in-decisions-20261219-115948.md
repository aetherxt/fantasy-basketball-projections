# Task 4 — Collect evidence from real Lock-In decisions

- **Report time:** 2026-12-19T11:59:48Z
- **Track copy:** `/home/aether/Documents/fantasy/fantasy-projections-track-4-20261217-142814`
- **Frozen baseline:** `/tmp/fantasy-projections-merge-20261217-142814/baseline`
- **Baseline database SHA-256:** `b4a7e6562c7c5332df630e6317abe8f667b0405390c71180073ea0615a5f64ba`
- **Status:** Implemented and validated in the isolated track copy. `plan/next-model-improvements.md`, shared research docs, README/usage, OpenAPI, the parent worktree and all production databases were left untouched. Integration must apply the shared-file patches below and reconcile them with sibling tracks.

## Summary

Added a local, CLI-only Lock-In decision log with:

- Idempotent schema migration creating `lock_in_decisions` keyed by `decision_id` and append-only `lock_in_decision_results` keyed by `(decision_id, recorded_at)`.
- `lock-in record`, `lock-in list`, and `lock-in finalize` CLI commands.
- Exact saved-snapshot selection (explicit issue time or latest retained snapshot at or before `decisionAt`), never substituting a later forecast, with `FORECAST_REVISION_EXPIRED` and `issuedAt` when the exact revision has expired.
- Immutable decision inputs, snapshot issue time, schedule/model/scoring versions, scoring weights, and saved-draw odds payload (`games[]`, `selectedGameIds`, `pBeatsScoreIfPlaysSelectedGames`, scope/dependence/rule), matching `model.comparisons` exactly without recomputing draws.
- Finalization against official final appearance records by NBA game ID and player ID using the saved scoring weights, with per-game played/DNP/unknown status, realized FPTS, strict beat (`FPTS > scoreToBeat`), pending/excluded/graded status, append-only correction history and a task-5 resolver seam.
- Local `list` summaries separating graded/pending/excluded/not-finalized counts, exclusion and pending reasons, sample sizes for single-game and weekly probabilities, unverifiable eligibility, non-appearances, incomplete results, reschedule verification and forecast-after-tipoff exclusions; the league-scaled scorecard threshold grid is untouched and kept separate.

## Files changed

| File | Status | Purpose |
|---|---|---|
| `fantasy_projections/lock_in_migrations.py` | **New** (53 lines) | Idempotent `CREATE TABLE/INDEX IF NOT EXISTS` migration for task-4 tables; `SCHEMA_VERSION = 1`. |
| `fantasy_projections/lock_in.py` | **New** (1206 lines) | Validation, snapshot selection, odds, record, finalize, resolver seam, list/history/summary, `ForecastRevisionExpired`. |
| `fantasy_projections/service.py` | Modified (shared) | Calls `lock_in_migrations.migrate(db)` inside `connect()` before the final commit. |
| `fantasy_projections/__main__.py` | Modified (shared) | Adds `lock-in record|list|finalize` subcommands and optional `code`/`issuedAt` fields in the top-level CLI error JSON. |
| `fantasy_projections/test_projections.py` | Modified | Adds imports, Lock-In test helpers and `LockInDecisionTest` with 10 tests. |

Explicitly unchanged (verified against frozen baseline): `fantasy_projections/openapi.json`, `README.md`, `usage.md`, `plan/*`, `research/*`, `data/player-projections.sqlite3` (still matches baseline SHA-256). No new HTTP endpoint was added.

## Schema and migration

`fantasy_projections/lock_in_migrations.py` owns both tables:

```sql
CREATE TABLE IF NOT EXISTS lock_in_decisions (
  decision_id TEXT PRIMARY KEY,
  league_id TEXT NOT NULL,
  roster_id TEXT NOT NULL,
  player_id TEXT NOT NULL,
  week INTEGER NOT NULL,
  decision_at TEXT NOT NULL,
  deadline TEXT,
  score_to_beat REAL NOT NULL,
  game_ids TEXT NOT NULL,
  action TEXT NOT NULL,
  score_source TEXT NOT NULL,
  eligibility_source TEXT NOT NULL,
  forecast_issued_at TEXT NOT NULL,
  schedule_version TEXT,
  model_version TEXT,
  scoring_version TEXT NOT NULL,
  scoring_weights TEXT NOT NULL,
  comparison_scope TEXT NOT NULL,
  odds TEXT NOT NULL,
  game_inputs TEXT NOT NULL,
  recorded_at TEXT NOT NULL
) WITHOUT ROWID;
CREATE INDEX IF NOT EXISTS lock_in_decisions_league_roster
  ON lock_in_decisions(league_id, roster_id, week, decision_at);
CREATE TABLE IF NOT EXISTS lock_in_decision_results (
  decision_id TEXT NOT NULL,
  recorded_at TEXT NOT NULL,
  grade_status TEXT NOT NULL,
  reason TEXT NOT NULL,
  payload TEXT NOT NULL,
  PRIMARY KEY(decision_id, recorded_at)
) WITHOUT ROWID;
```

Key properties:

- `decision_id` = `li_` + first 24 hex characters of SHA-256 over canonical JSON of all immutable decision inputs, snapshot metadata, scoring weights, game inputs and odds. Re-recording the exact same decision returns the existing row with `idempotentReplay: true`; it does not overwrite anything.
- `game_ids`, `scoring_weights`, `odds`, and `game_inputs` are JSON text. `game_inputs[]` stores `gameId`, `forecastId`, `forecastBasis`, `week`, `date`, and normalized `tipoff`.
- All stored timestamps are timezone-qualified ISO 8601 normalized to UTC `+00:00`; optional `deadline` and `schedule_version` are `NULL` when absent; `action` is `unknown` when omitted.
- `odds` contains `scoreToBeat`, `week`, `scope` (`assumed_eligible_if_plays`), `dependence` (`independent_played_game_draws`), `rule` (`FPTS > scoreToBeat`), `games[]` (`gameId`, `forecastId`, `forecastBasis`, `pBeatsScoreIfPlays`), `selectedGameIds`, `missingGameIds` (unavailable), and `pBeatsScoreIfPlaysSelectedGames`.
- `lock_in_decision_results` is append-only: code only inserts; no update/delete statements touch decision or result rows. Result entries are appended only when the canonical payload excluding `recordedAt` differs from the latest stored result. `recorded_at` uses UTC microsecond precision and bumps by one microsecond on collision within one decision.
- Migration is safe to call repeatedly and is wired into `service.connect()` in this copy. No existing snapshot data or other tables are rewritten by `lock_in_migrations.migrate`.

## CLI interface and exact examples

All commands run from the track/integration copy. `--db` is the existing top-level CLI option.

```sh
# List (also triggers idempotent migration through service.connect)
python3 -m fantasy_projections --db "$db" lock-in list --league "$league_id" --roster "$roster_id"

# Optional filters
python3 -m fantasy_projections --db "$db" lock-in list --league "$league_id" --roster "$roster_id" --week 9
python3 -m fantasy_projections --db "$db" lock-in list --league "$league_id" --roster "$roster_id" --decision-id "$decision_id"

# Record a decision (exact example used in live smoke)
python3 -m fantasy_projections --db "$db" lock-in record \
  --league "$league_id" --roster "$roster_id" --player "$nba_player_id" \
  --week 9 --decision-at 2026-12-17T12:00:00+00:00 \
  --deadline 2026-12-18T23:00:00+00:00 \
  --score-to-beat 20 --game-ids 0022600387,0022600403 \
  --forecast-issued-at 2026-12-17T10:27:02Z \
  --action lock --score-source user_entered --eligibility-source sleeper_verified

# Finalize one decision
python3 -m fantasy_projections --db "$db" lock-in finalize --decision-id "$decision_id"
```

- `record` required: `--league`, `--roster`, `--player`, `--week`, `--decision-at`, `--score-to-beat`, `--game-ids` (comma-separated, strings preserving leading zeros). Optional: `--deadline`, `--forecast-issued-at`, `--action {lock,pass}` (omitted => `unknown`), `--score-source {user_entered,sleeper_verified}` (default `user_entered`), `--eligibility-source {user_entered,sleeper_verified}` (default `user_entered`).
- `list` required `--league`; optional `--roster`, `--week`, `--decision-id`. Returns `decisions[]` with `latestResult` and full `results` history, plus `summary`.
- `finalize` required `--decision-id`.
- Lock-In commands accept string league IDs (the existing numeric `LEAGUE` regex is only enforced on the legacy branch).
- CLI errors are JSON on stderr. For an expired exact revision:

```json
{
  "error": "FORECAST_REVISION_EXPIRED: forecast revision issued at 2026-12-17T10:27:02+00:00 is no longer retained for league 1411448359499075584 roster 7; the original decision and previously appended results remain readable",
  "code": "FORECAST_REVISION_EXPIRED",
  "issuedAt": "2026-12-17T10:27:02+00:00"
}
```

### Summary shape

`list` returns a summary with `decisions`, `gradeStatusCounts` (`graded`, `pending`, `excluded`, `notFinalized`), `excludedReasons`, `pendingReasons`, `sampleSizes` (`decisions`, `graded`, `pending`, `excluded`, `notFinalized`, `singleGameGraded`, `weeklyGraded`, `unverifiableEligibility`, `nonAppearances`, `incompleteResults`, `reschedulePendingVerification`, `forecastAfterTipoff`, `noSelectedGames`), `eligibilitySourceCounts`, `scoreSourceCounts`, `singleGame` and `weekly` metric blocks (`n`, `brier`, `ece`, `meanPredictedProbability`, `observedBeatRate`, 5-bin `reliability`), and `thresholdScope`. Only the latest stored result per decision contributes to counts/metrics; flags are counted independently even when another primary reason takes precedence. Metrics use only graded decisions and usable non-null probabilities/outcomes. `scorecard_thresholds` and the league-scaled threshold grid are never read or modified by this module.

## Snapshot selection, validation and odds rules

- Timestamps must be timezone-qualified ISO 8601 (`Z` accepted, normalized to `+00:00`); missing timezones are rejected. `decisionAt` after a supplied `deadline` is rejected; equality is allowed. `week` must be a positive integer; score must be finite; game IDs must be non-empty strings, unique, with leading zeros preserved; player/league/roster are non-empty strings; `action` is `lock`, `pass`, or omitted => `unknown`.
- Explicit `--forecast-issued-at` requires an exact saved snapshot for that league+roster, matching either the snapshot row `issued` or payload `issuedAt` at the same UTC instant, and rejects the revision if it is after `decisionAt`.
- Without `--forecast-issued-at`, selects the latest retained snapshot at or before `decisionAt`. If none exists at/before `decisionAt`, returns an error and never substitutes a later forecast.
- If an explicitly requested revision is absent and there is evidence it existed (matching `scorecard_inputs`, `snapshots`, or an already-recorded decision's `forecast_issued_at`) or any newer snapshot is retained, raises `ForecastRevisionExpired` with the requested issue time. If it is simply a never-saved time and nothing newer exists, returns a normal missing-revision lookup error.
- Verifies every listed game ID exists in the selected snapshot's forecast for that player, has the same positive week as the decision, and has a saved tipoff strictly after `decisionAt`. Missing revision/game errors are explicit.
- Status-zero (`official_status_zero`) is saved as evidence with `pBeatsScoreIfPlays = 0` and excluded from `selectedGameIds`. Unavailable (`unavailable`) is saved as evidence with `pBeatsScoreIfPlays = null`, listed in `missingGameIds`, and excluded from selection.
- Usable saved draws only: per-game probability = `round(count(x > scoreToBeat) / len(draws), 5)`. Weekly probability uses each game's deterministic permutation seeded by `int(sha256(gameId)[:16], 16)`, strict `>` and `np.logical_or.reduce(...).mean()` rounded to 5; empty selected set yields `null`. Saved draws are never recomputed.
- On finalize the exact snapshot is required again; scoring/model versions, scoring weights, and each listed game's `forecastId`, `forecastBasis`, week and tipoff are verified against the stored decision. A missing snapshot raises `ForecastRevisionExpired` with `issuedAt`, leaving decisions/results readable and intact.

## Finalization and grading

Default resolver `resolve_game_final(db, decision, game_input, now_iso)` reads the official final appearance row from `appearances` by `(gameId, playerId)`:

- Played: `min > 0` (or explicit played row with positive minutes) => `status: played`, realized FPTS computed with `model.score(appearance, saved scoringWeights)` rounded to 4 decimals, raw FPTS used for strict beat `raw > scoreToBeat`.
- DNP: explicit `dnp`, `dnd`, `inactive`, `nwt` (or zero-minute explicit non-played status) => `status: dnp`, `played: false`, realized FPTS `null`, beat `null`.
- Missing/unrecognized/unverified appearance => `status: unknown`, `played: null`, realized FPTS `null`; finalization remains `pending` (`pending_final`, flag `incompleteResults`).
- Corrected finals: `appearances` latest official row is read on each finalize. Any change in the canonical result payload appends a new `lock_in_decision_results` row; unchanged finalize appends nothing (`appended: false`, `changed: false`).

Grading precedence and reason codes:

1. Any listed game missing/unknown => `pending`, reason `pending_final`.
2. Appearance date differs from saved forecast date, or resolver flags a reschedule => `pending`, reason `reschedule_pending_verification`; `flags.reschedulePendingVerification` and `scheduleVerification.pendingVerification` are true and `rescheduleGameIds` lists affected games.
3. Resolver flags forecast issued at/after verified actual tipoff (`forecastAfterTipoff`) => `excluded`, reason `forecast_after_tipoff`.
4. No selected eligible games (only status-zero/unavailable) => `excluded`, reason `no_selected_games`.
5. Any selected eligible game DNP => `excluded`, reason `non_appearance`.
6. Eligibility source is not `sleeper_verified` => `excluded`, reason `unverifiable_eligibility`.
7. Otherwise `graded`, reason `graded`; weekly `beat` is true iff at least one selected game was played and strictly exceeded the score; strict ties are false beats. Decision-level `beat` is `null` when not graded.

Reason codes include every active flag, even when another reason takes precedence. Result payload includes per-game rows for all listed games with saved/actual metadata, `singleGame[]` for selected games, weekly block, `missingGameIds`, `playedGameIds`, `dnpGameIds`, `nonAppearanceGameIds`, `flags`, `scheduleVerification`, saved versions/sources/rule, and `recordedAt`. Original decisions/probabilities are never modified by finalization.

## Task 5 and Task 7 handoff

### Task 5 schedule resolver seam

`fantasy_projections/lock_in.py` defines `resolve_game_final(db, decision, game_input, now_iso)` at line ~665. Integration can either:

1. Replace `lock_in.resolve_game_final` at import/runtime, or
2. Call `lock_in.finalize(db, decision_id, resolver=my_resolver)` directly (tested by `test_lock_in_task5_resolver_seam_keeps_original_week_and_games` and `test_lock_in_resolver_forecast_after_tipoff_excludes`).

Resolver signature and return mapping:

```python
def my_resolver(db, decision, game_input, now_iso):
    return {
        "status": "played" | "dnp" | "unknown",
        "played": True | False | None,
        "realizedFpts": 25.0,          # reasoned/rounded value; 4-decimal rounded in output
        "realizedRawFpts": 25.0,       # optional raw value for strict beat; defaults to realizedFpts
        "beat": True,                  # optional; if omitted and played, derived from realizedFpts > scoreToBeat
        "appearanceStatus": "played",  # official status label
        "appearanceDate": "2026-12-18",# compared with decision.gameInputs[].date for reschedule pending
        "source": "task5_schedule_resolver",
        # Task 5 additions stored per game when supplied:
        "verifiedTipoff": "2026-12-19T00:30:00+00:00",
        "actualWeek": 9,
        "timingVerified": True,
        "leadHours": 14.5,
        "forecastAfterTipoff": False,
        "scheduleSource": "task5_schedule_revisions",
        "reschedulePendingVerification": False,
    }
```

Integration rules:

- Resolve actual game date/week and verified tipoff from task-5 schedule tables; keep the original decision's `week`, `gameIds`, `gameInputs` and probabilities exactly as issued (output has `savedWeek`, `savedDate`, `savedTipoff` alongside `actualWeek`, `verifiedTipoff`).
- If actual start is unresolved, a reschedule is unresolved, or final verification is incomplete: return `status: "unknown"` for unverified finals and/or set `reschedulePendingVerification: True`; leave `verifiedTipoff: null` when unverified. The result stays `pending` with the explicit reason/flag.
- If the saved forecast `issuedAt` is at/after verified actual tipoff, return `forecastAfterTipoff: True`; the result becomes `excluded` with reason `forecast_after_tipoff` and remains in the log.
- `scheduleVerification` records the resolver function name and `task5ResolverIntegrated: true` when a non-default resolver is supplied; `verifiedTipoff`/`actualWeek`/timing fields are preserved per game.
- Replacement should occur before CLI `finalize` runs (e.g. an integration wrapper or a task-5 module imported by `__main__.py`/service). No change to the stored decision schema is needed.

### Task 7 retention rule

Task 4 does not implement pruning. Retention must preserve the exact snapshot revision needed by pending decisions. Exact check for any snapshot row `s` and decision `d`:

- `d.league_id = s.league` and `d.roster_id = s.roster`
- `d.forecast_issued_at` equals normalized `s.issued` or normalized snapshot payload `issuedAt`
- and either `d` has no row in `lock_in_decision_results`, or its latest result (`ORDER BY recorded_at DESC LIMIT 1`) has `grade_status = 'pending'`.

Because `finalize` also requires the exact snapshot for any later re-finalization (and errors with `FORECAST_REVISION_EXPIRED` if it is missing), the safest policy is to retain every snapshot referenced by any `lock_in_decisions` row; the plan's minimum mandatory protection is the pending/not-finalized query above. Also retain results/decisions themselves (append-only evidence). After a failed expired finalize, the decision log and previously appended results must remain readable; this is covered by tests and smoke validation.

## Integration handoff patches

### 1) New modules

Copy these files into the integration copy unchanged:

- `fantasy_projections/lock_in_migrations.py`
- `fantasy_projections/lock_in.py`

### 2) `fantasy_projections/service.py`

Apply this patch (call in `connect()` after existing schema/legacy migrations and before the final `db.commit()`):

```diff
--- a/fantasy_projections/service.py
+++ b/fantasy_projections/service.py
@@ -157,6 +157,8 @@
           DROP TABLE scorecard_records_legacy;
           CREATE INDEX IF NOT EXISTS scorecard_league_date ON scorecard_records(league, date);
         """)
+    from .lock_in_migrations import migrate as migrate_lock_in
+    migrate_lock_in(db)
     db.commit()
     return db
```

**Migration registry note:** if integration centralizes migration modules, register/import `lock_in_migrations.migrate` there at the same point (after the base schema and `scorecard_records` migration, before `db.commit()`). It is idempotent and returns `{"schemaVersion": 1, "tables": ["lock_in_decisions", "lock_in_decision_results"]}`.

### 3) `fantasy_projections/__main__.py`

Apply this diff. It adds the CLI parser/subparser wiring, the `lock-in` dispatch before the numeric `LEAGUE` check, and optional `code`/`issuedAt` fields in the top-level JSON error output:

```diff
--- a/fantasy_projections/__main__.py
+++ b/fantasy_projections/__main__.py
@@ -237,6 +237,33 @@
     event.add_argument("--end-date")
     event.add_argument("--team")
     event.add_argument("--note")
+    lock = sub.add_parser("lock-in", help="Record, list and finalize local Lock-In decisions")
+    lock_sub = lock.add_subparsers(dest="lock_action", required=True)
+    lock_record = lock_sub.add_parser("record", help="Save one immutable Lock-In decision")
+    lock_record.add_argument("--league", required=True)
+    lock_record.add_argument("--roster", required=True)
+    lock_record.add_argument("--player", required=True, help="NBA player ID")
+    lock_record.add_argument("--week", required=True, help="Positive integer Sleeper week")
+    lock_record.add_argument("--decision-at", required=True, help="Timezone-qualified ISO timestamp")
+    lock_record.add_argument("--score-to-beat", required=True, help="Finite available score")
+    lock_record.add_argument("--game-ids", required=True,
+                             help="Comma-separated NBA game IDs preserving leading zeros")
+    lock_record.add_argument("--deadline", help="Optional timezone-qualified ISO timestamp")
+    lock_record.add_argument("--forecast-issued-at",
+                             help="Exact saved snapshot issue time; timezone-qualified ISO")
+    lock_record.add_argument("--action", dest="decision_action", choices=("lock", "pass"),
+                             help="User action; omission is recorded as unknown")
+    lock_record.add_argument("--score-source", choices=("user_entered", "sleeper_verified"),
+                             default="user_entered")
+    lock_record.add_argument("--eligibility-source", choices=("user_entered", "sleeper_verified"),
+                             default="user_entered")
+    lock_list = lock_sub.add_parser("list", help="List decisions, latest results and counts")
+    lock_list.add_argument("--league", required=True)
+    lock_list.add_argument("--roster")
+    lock_list.add_argument("--week", help="Optional positive integer week filter")
+    lock_list.add_argument("--decision-id")
+    lock_finalize = lock_sub.add_parser("finalize", help="Grade one decision against official finals")
+    lock_finalize.add_argument("--decision-id", required=True)
     options = parser.parse_args()
     if options.action == "serve":
         httpd = ThreadingHTTPServer(("127.0.0.1", options.port), handler(options.db))
@@ -254,6 +281,24 @@
                 db, player=options.player, event_type=options.type,
                 effective_date=options.effective_date, known_from=options.known_from,
                 end_date=options.end_date, team=options.team, note=options.note)
+    elif options.action == "lock-in":
+        from . import lock_in
+        with closing(service.connect(options.db)) as db:
+            if options.lock_action == "record":
+                result = lock_in.record(
+                    db, league=options.league, roster=options.roster,
+                    player=options.player, week=options.week,
+                    decision_at=options.decision_at, score_to_beat=options.score_to_beat,
+                    game_ids=options.game_ids, deadline=options.deadline,
+                    forecast_issued_at=options.forecast_issued_at,
+                    action=options.decision_action, score_source=options.score_source,
+                    eligibility_source=options.eligibility_source)
+            elif options.lock_action == "list":
+                result = lock_in.list_decisions(
+                    db, league=options.league, roster=options.roster,
+                    week=options.week, decision_id=options.decision_id)
+            else:
+                result = lock_in.finalize(db, options.decision_id)
     else:
         if not re.fullmatch(LEAGUE, options.league):
             raise ValueError("Invalid league ID")
@@ -311,5 +356,11 @@
     try:
         cli()
     except (LookupError, TypeError, ValueError, OSError) as exc:
-        print(json.dumps({"error": str(exc)}), file=sys.stderr)
+        payload = {"error": str(exc)}
+        if getattr(exc, "code", None):
+            payload["code"] = exc.code
+        issued = getattr(exc, "issuedAt", None) or getattr(exc, "issued_at", None)
+        if issued:
+            payload["issuedAt"] = issued
+        print(json.dumps(payload), file=sys.stderr)
         sys.exit(1)
```

Merge note: if sibling tracks add subparsers in the same region, keep all parser blocks; place the `lock-in` dispatch before the legacy numeric league check and preserve `dest="decision_action"` so it does not overwrite top-level `options.action`.

### 4) Tests

Apply the `test_projections.py` diff from the track (imports `json`, `subprocess`, `sys`, `lock_in`, `lock_in_migrations`, `ForecastRevisionExpired`; helpers `lock_game`, `lock_snapshot`, `lock_save_snapshot`, `lock_appearance`; `LockInDecisionTest`). The 10 test methods are listed under Validation below. No changes to `test_form.py`.

### 5) OpenAPI

No change. `fantasy_projections/openapi.json` is byte-identical to the frozen baseline. The interface is local CLI-only; no HTTP endpoint is required for task 4. If integration later exposes HTTP routes, add them in a separate integration change while preserving existing response keys.

### 6) README / usage

`README.md` and `usage.md` are unchanged in this track. Suggested integration snippet for `usage.md` (and a short mention/link in README if desired):

```markdown
### Lock-In decision log (local CLI)

```sh
db="$PWD/data/player-projections.sqlite3"
python3 -m fantasy_projections --db "$db" lock-in record \
  --league "$league_id" --roster "$roster_id" --player "$nba_player_id" \
  --week 9 --decision-at 2026-12-17T12:00:00+00:00 \
  --score-to-beat 20 --game-ids 0022600387,0022600403 \
  --forecast-issued-at 2026-12-17T10:27:02Z \
  --action lock --eligibility-source sleeper_verified
python3 -m fantasy_projections --db "$db" lock-in list --league "$league_id" --roster "$roster_id"
python3 -m fantasy_projections --db "$db" lock-in finalize --decision-id "$decision_id"
```

Decisions link to an exact saved forecast snapshot revision. Finalization appends a new
result when official finals change; if the referenced snapshot has expired, the command
fails with `FORECAST_REVISION_EXPIRED` and the stored decision/history remain readable.
```

## Validation results

### Unit and CLI tests

Command run from the track copy:

```sh
python3 -m unittest fantasy_projections.test_form fantasy_projections.test_projections -q
```

Result: **77 tests passed** (`Ran 77 tests in 1.180s — OK` on the final rerun after cleanup), consisting of 67 modified-baseline tests plus 10 new Lock-In tests:

1. `test_lock_in_migrations_are_idempotent_and_preserve_snapshots`
2. `test_lock_in_exact_revision_selection_and_no_later_forecast`
3. `test_lock_in_record_validation_game_week_tipoff_and_ids`
4. `test_lock_in_status_zero_unavailable_evidence_and_comparisons_match`
5. `test_lock_in_pending_dnp_strict_ties_and_append_only_supersession`
6. `test_lock_in_grading_counts_eligibility_reschedule_filters_and_grid_separate`
7. `test_lock_in_revision_expired_errors_preserve_decision_and_results`
8. `test_lock_in_cli_record_list_finalize_and_expired_error`
9. `test_lock_in_task5_resolver_seam_keeps_original_week_and_games`
10. `test_lock_in_resolver_forecast_after_tipoff_excludes`

Coverage includes exact snapshot selection, default-before-decision selection, refusal to substitute later forecasts, timezone/deadline/tipoff/week/duplicate-game validation, status-zero and unavailable evidence, selected vs missing game IDs, saved odds matching `model.comparisons`, strict ties, DNP/non-appearance, pending/incomplete finals, corrected final append-only supersession, unverifiable eligibility and reschedule flags, summary counts/fixture sample sizes, threshold-grid isolation, revision-expired exceptions and CLI JSON, task-5 resolver seam, and forecast-after-tipoff exclusion.

### Bounded live smoke (temp copy of baseline database only)

All validation used copies under `/tmp/opencode/task-4-*`; the production/track database was not modified. Temp directory was removed after validation.

**Setup and migration idempotency**

```sh
mkdir -p /tmp/opencode/task-4-smoke
cp data/player-projections.sqlite3 /tmp/opencode/task-4-smoke/smoke.sqlite3
sha256sum data/player-projections.sqlite3
# b4a7e6562c7c5332df630e6317abe8f667b0405390c71180073ea0615a5f64ba

DB=/tmp/opencode/task-4-smoke/smoke.sqlite3
LEAGUE=1411448359499075584
ROSTER=7
PLAYER=1642846
python3 -m fantasy_projections --db "$DB" lock-in list --league "$LEAGUE" --roster "$ROSTER"
python3 -m fantasy_projections --db "$DB" lock-in list --league "$LEAGUE" --roster "$ROSTER"
```

Results:

- Baseline and temp row counts preserved: `snapshots` 10, `appearances` 42,546, `appearance_revisions` 70,010, `scorecard_records` 0, `scorecard_thresholds` 0; `PRAGMA integrity_check` => `ok`.
- Temp tables present: `lock_in_decisions`, `lock_in_decision_results` created by task 4; `service.connect()` also created the baseline's existing `appearance_coverage`, `opportunity_features`, and `scorecard_grid_evidence` tables as part of unchanged service migration behavior.
- Retained snapshots: 10, all Dec 16–17, 2026 revisions; latest `2026-12-17T10:27:02+00:00`, model `quarter-role-closing-5`, scoring version `37f110a6426b573b`, week 9, 485 forecast players.

**Real saved-snapshot record + pending finalize**

```sh
python3 -m fantasy_projections --db "$DB" lock-in record \
  --league "$LEAGUE" --roster "$ROSTER" --player "$PLAYER" --week 9 \
  --decision-at 2026-12-17T12:00:00+00:00 \
  --deadline 2026-12-18T23:00:00+00:00 \
  --score-to-beat 20 --game-ids 0022600387,0022600403 \
  --forecast-issued-at 2026-12-17T10:27:02Z \
  --action lock --score-source user_entered --eligibility-source sleeper_verified

python3 -m fantasy_projections --db "$DB" lock-in finalize --decision-id "$DECISION_ID"
python3 -m fantasy_projections --db "$DB" lock-in list --league "$LEAGUE" --roster "$ROSTER" --decision-id "$DECISION_ID"
```

Results:

- Recorded `decision_id = li_0165a0ef7e99b905c89eb34a`, snapshot `issuedAt = 2026-12-17T10:27:02+00:00`, model `quarter-role-closing-5`, scoring `37f110a6426b573b`.
- Odds: `0022600387` p=`0.25312`, `0022600403` p=`0.275`, `selectedGameIds` both, weekly p=`0.44062`, `missingGameIds=[]`. Verified byte-for-field against `model.comparisons(saved_games_for_player, 20, 9)` from the saved snapshot: selected list, per-game probabilities, and weekly probability all matched.
- Finalize result: `gradeStatus="pending"`, `reason="pending_final"`, `missingGameIds=["0022600387","0022600403"]`, `beat=null`, `appended=true`; list summary counts `pending=1`, `incompleteResults=1`.
- **Live blocker/limitation:** baseline `appearances` data ends `2026-12-15` (42,546 rows, 1,612 distinct game IDs); retained forecast snapshots were issued Dec 16–17 for week 9 games on Dec 16–27, 2026 (95 distinct forecast game IDs), with **zero overlap** between saved forecast game IDs and available appearance game IDs. Therefore no genuinely finalized game existed for any retained snapshot in the baseline copy; the real `finalize` correctly stayed pending. Graded/DNP paths were additionally validated with a clearly labeled fixture final below.

**Expired revision error smoke**

On a second temp copy (`smoke_expired.sqlite3`) the exact snapshot row `2026-12-17T10:27:02+00:00` was deleted from `snapshots`, leaving the recorded pending decision and its result intact:

```sh
python3 -m fantasy_projections --db /tmp/opencode/task-4-smoke/smoke_expired.sqlite3 \
  lock-in finalize --decision-id li_0165a0ef7e99b905c89eb34a
python3 -m fantasy_projections --db /tmp/opencode/task-4-smoke/smoke_expired.sqlite3 \
  lock-in record --league 1411448359499075584 --roster 7 --player 1642846 --week 9 \
  --decision-at 2026-12-17T12:30:00+00:00 --score-to-beat 20 \
  --game-ids 0022600387,0022600403 --forecast-issued-at 2026-12-17T10:27:02+00:00
```

Results: both commands exited 1 with stderr JSON `code="FORECAST_REVISION_EXPIRED"` and `issuedAt="2026-12-17T10:27:02+00:00"`; finalize error reported the original decision/history remain readable; record error reported the requested revision missing from retained snapshots. Lock-in tables remained at 1 decision row and 1 result row; stored weekly probability `0.44062` stayed intact; `lock-in list` remained readable with `pending`/`pending_final` history length 1.

**Fixture-assisted graded/correction smoke**

On a fresh baseline copy (`smoke_fixture.sqlite3`), a fixture official appearance for game `0022600387` / player `1642846` / date `2026-12-18` was created by reusing a real played appearance template for player `1642846` (game `0022600364`, 2026-12-14) and adjusting `game`, `date`, `pts` (saved weights gave `15.0` FPTS at pts=17 and `25.0` at pts=37). This is explicitly fixture-assisted, not a claim of an available baseline final.

```sh
# after inserting fixture appearance pts=17 (realized 15.0 FPTS):
python3 -m fantasy_projections --db /tmp/opencode/task-4-smoke/smoke_fixture.sqlite3 lock-in record \
  --league 1411448359499075584 --roster 7 --player 1642846 --week 9 \
  --decision-at 2026-12-17T12:00:00+00:00 --deadline 2026-12-18T23:00:00+00:00 \
  --score-to-beat 15 --game-ids 0022600387 --forecast-issued-at 2026-12-17T10:27:02Z \
  --action lock --eligibility-source sleeper_verified
# finalize, repeat finalize, correct final pts=37, finalize, correct final to DNP, finalize, list
```

Results:

- Decision `li_5fa91247585211baad35bdc5`: single-game and weekly p=`0.54375` from the real latest saved snapshot; strict tie at 15.0 FPTS => `graded`, `beat=false`, `singleGame[0].beat=false`, `appended=true`.
- Repeat finalize: `appended=false`, `changed=false`, `graded`, `beat=false` (no duplicate row).
- Corrected final pts=37 => realized `25.0`, strict beat `true`, `appended=true`.
- Corrected final DNP => `excluded`/`non_appearance`, `status="dnp"`, `played=false`, `beat=null`, `appended=true`.
- History length 3: `[("graded","graded",False), ("graded","graded",True), ("excluded","non_appearance",None)]`; original decision odds byte-identical before/after; list summary `gradeStatusCounts={"graded":0,"pending":0,"excluded":1,"notFinalized":0}`, `excludedReasons={"non_appearance":1}`, `sampleSizes.nonAppearances=1`, `weeklyGraded=0`.

## Limitations and follow-ups

- Baseline retained snapshots have no final appearances in the available data cutoff; real graded/DNP/correction smoke required a labeled fixture final. True live Lock-In outcome samples await task 5/refresh data where forecasted games have official finals.
- `lock-in` is CLI-only by design; no HTTP route or OpenAPI change was added.
- Task 5 must replace/wrap `resolve_game_final` to supply verified actual dates/weeks/tipoffs and set `reschedulePendingVerification`/`forecastAfterTipoff` appropriately; task 4's default resolver uses official final appearance records by game+player and saved forecast dates for reschedule detection.
- Task 7 retention is not implemented here; see the exact retention rule above. `finalize` re-requires the exact snapshot for any re-finalization and reports `FORECAST_REVISION_EXPIRED` when it is missing.
- The summary's probability calibration metrics are descriptive local counts (5-bin reliability/ECE, Brier) over recorded decisions; they do not replace the league-scaled scorecard threshold grid, which remains separate and untouched.
