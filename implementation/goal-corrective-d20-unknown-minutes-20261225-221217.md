# D20 — Classify unknown minutes as incomplete weekly evidence

**Assignment:** D20 (corrective goal after the C merge; [dispatch brief](goal-corrective-d-dispatch-brief-20261225-181422.md), [roadmap](../plan/next-model-improvements.md#d20--classify-unknown-minutes-as-incomplete-weekly-evidence), [pre-fix audit](audit-pre-fix-candidate-boundaries-20261225-050241.md)).
**Status:** implementation complete in isolated track; no main source/plan edits; no candidate activation.
**Baseline:** run stamp `20261225-181422`; baseline path `fantasy_projections/subagent_work/fantasy-projections-baseline-goal-corrective-d-20261225-181422`; source tree SHA-256 `06697e766a6374be93e3655c5ffb99e4ddad8584ca7fd5cb6f9cc7c8a43f36dd`; plan SHA-256 `6cc08c85175fe881e3dec80a80f9b50f1386d06a0ad0868242137db95885d178`; main DB raw SHA-256 `f548e75e8bcf843764383670bcb01f878059915d5e4576bc40f0d13901cf01b3` (unchanged); main backup SHA-256 `0b3f8b7a8205bc03312904da81fcfafc675606450a8d447ca5ff39330f621987` (unchanged).
**Track:** `fantasy_projections/subagent_work/fantasy-projections-track-goal-corrective-d20-20261225-181422`.
**Focused patch:** `implementation/goal-corrective-d20-patch-20261225-221217.diff` (SHA-256 `082964cf58e5ee2ee7af62c877897ec8b0a9d96734b1786383424661bcb73fbe`; 2 changed files: `player_outputs.py`, new `test_d20_unknown_minutes.py`).

## 1. Scope and defect fixed

**Before:** `player_outputs.build_weekly_highs` collected unresolved rows (`pending_final`/`unknown` participation) into `potential_pending`, but dropped any row whose `rawMinutes` was `None` or below the floor. A box row with missing minutes is classified as `unknown` participation with `rawMinutes=None`, so it was silently treated as excluded from weekly qualification: a completed week with one verified score and a second same-week box row with missing minutes reported `weeklyHighComplete=true`, a finite `high`/`median`, and no unresolved game ID. The audit reproduced this through `service.player_history(..., "p1", 10, "appearances")` with the C15b saved-snapshot fixture.

**Expected/after:** missing or corrupt minutes cannot prove exclusion. An unresolved listed game remains in the possible qualifying set unless a verified fact excludes it: documented DNP (already classified separately as `verified_dnp`), an applicable documented restriction selected at the cutoff, or a reliable finite positive workload below the floor. The week reports `weeklyHighComplete=false`, `high=null`, `median=null`, the unresolved game ID in `missingOrProvisionalGameIds`/`pendingScoreGameIds` and `incompleteEvidenceWeeks`, while retaining `authoritativeObservedLowerBound`, `diagnosticHigh`/`provisionalHigh` and separate verified-attendance/score fields. A single qualifying game remains `tentative` where other games are accounted for (verified DNP, below floor, or a true one-game week).

**Reproduction probe (synthetic temp SQLite DB):** `/tmp/opencode/d20-repro.py` seeded the C15b saved-snapshot fixture (`service.player_history(db, snapshot, "p1", 10, "appearances")`) with a Dec 2 played row `g1` (24 pts) and a Dec 4 box row `g2` with `min` removed, both on DEN.

Command (run in baseline and track roots):

```bash
OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 NUMEXPR_NUM_THREADS=2 \
PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=. \
/home/aether/Documents/fantasy/fantasy-projections/fantasy_projections/.venv/bin/python \
/tmp/opencode/d20-repro.py
```

Before (frozen baseline; probe rows used default `tf=1, ff=1` weights, hence 22.5 FPTS):

```json
{
  "authoritativeObservedLowerBound": 22.5,
  "diagnosticHigh": 22.5,
  "high": 22.5,
  "median": 22.5,
  "missingOrProvisionalGameIds": [],
  "pendingScoreGameIds": [],
  "qualifyingGameIds": ["g1"],
  "qualifyingGames": 1,
  "tentative": true,
  "week": "10",
  "weeklyHighComplete": true,
  "weeklyHighReasons": []
}
```

After (track):

```json
{
  "authoritativeObservedLowerBound": 22.5,
  "diagnosticHigh": 22.5,
  "high": null,
  "median": null,
  "missingOrProvisionalGameIds": ["g2"],
  "pendingScoreGameIds": ["g2"],
  "qualifyingGameIds": ["g1"],
  "qualifyingGames": 1,
  "tentative": true,
  "week": "10",
  "weeklyHighComplete": false,
  "weeklyHighReasons": ["UNKNOWN_PARTICIPATION_EVIDENCE", "MISSING_MINUTES_FOR_PLAYED_STATUS"]
}
```

**Implemented:**

- `player_outputs.build_weekly_highs`: an unresolved `pending_final`/`unknown` entry is excluded from `potential_pending` only when a documented restriction matches its date or it has a finite, positive `rawMinutes < floor`. `rawMinutes` missing/`None` (missing minutes, corrupt/non-finite minutes, negative/zero minutes) now remains potentially qualifying and adds `UNKNOWN_PARTICIPATION_EVIDENCE` or `PENDING_FINAL_EVIDENCE` plus the entry `scoreReason` (e.g. `MISSING_MINUTES_FOR_PLAYED_STATUS`, `INVALID_MINUTES`, `PLAYED_STATUS_ZERO_MINUTES`) to `weeklyHighReasons`, withholding `high`/authoritative `median`.
- Verified DNP handling, restriction selection at `as_of`, verified attendance/score separation, `authoritativeObservedLowerBound`/diagnostic estimates, single-qualifying `tentative` semantics, schedule-known incompleteness (`MISSING_COMPLETED_PLAYER_OUTCOMES`) and existing record/top-level fields are preserved.
- No change was required in the `model.history` evidence adapter: it already passes all cutoff rows, final coverage, schedule week info and restrictions into `build_weekly_highs`; the defect was solely the `potential_pending` exclusion predicate. Both history windows were verified through `model.history` and `service.player_history`.

## 2. Changed files

| Path | Change |
| --- | --- |
| `fantasy_projections/player_outputs.py` | Updated `build_weekly_highs` resolution of unresolved listed games in `potential_pending` and its docstring; missing/corrupt/nonpositive minutes no longer prove below-floor exclusion. |
| `fantasy_projections/test_d20_unknown_minutes.py` | New 6-test focused regression module (with subtests) covering saved-snapshot service history, both history windows, CLI JSON, later revision, missing/corrupt minutes, verified DNP/restriction/below-floor exclusions, true one-game week, provisional FPTS and schedule-known missing completion. |

No schema migrations, tables, columns or OpenAPI edits were added. No main source, plan, DB, baseline or other-track files were edited.

## 3. Implementation contract

- **Versions/identifiers:** `player_outputs.WEEKLY_HIGH_VERSION` remains `"weekly-highs-3"`; `history_aggregates.HISTORY_AGGREGATES_VERSION` remains `"c15b-history-aggregates-1"`. No existing field renamed or new required field introduced.
- **Possible qualifying set:** `pending_or_unknown` rows (`participation` in `{pending_final, unknown}`) are potential qualifiers unless (a) `restriction_for_day` matches their date using restrictions selected/normalized at `as_of`, or (b) `rawMinutes` is a finite positive number strictly below the week/variant floor. `rawMinutes is None`, non-finite, negative, zero, or non-numeric remains potential; it never increments verified `qualifyingGames`/`playedGames`.
- **Weekly record semantics:** unresolved potential games set `weeklyHighComplete=false`, `high=null`, append `UNKNOWN_PARTICIPATION_EVIDENCE`/`PENDING_FINAL_EVIDENCE` and the classifier `scoreReason` to `weeklyHighReasons`, and appear in `missingOrProvisionalGameIds`, `missingOrProvisionalCount`, `pendingScoreGameIds`, `pendingScoreGames` and `scoreCohorts.unavailable`. `authoritativeObservedLowerBound`, `diagnosticHigh`, `provisionalHigh`, `tentative`, verified attendance fields (`playedGames`, `verifiedPlayedGames`, `qualifyingGames`, `verifiedDnpGames`) and score cohorts remain separate. Authoritative `median`/buckets include only `weeklyHighComplete=true` weeks; `diagnosticMedian` remains available separately.
- **Exclusions:** documented/verified DNP is classified `verified_dnp` and excluded before `potential_pending`; schedule/role restriction events are honored only at their cutoff (`as_of`/version selection unchanged); reliable finite positive below-floor appearances remain played-attendance samples but not qualifiers. Schedule-known missing completed outcomes continue to add `MISSING_COMPLETED_PLAYER_OUTCOMES` and `missingCompletedOutcomeGameIds`; with a represented box row with unknown minutes the game ID is also present in `missingOrProvisionalGameIds`.
- **Older snapshots/compatibility:** older snapshots without schedule coverage retain `scheduleCoverage.available=false` and still classify unresolved minutes as incomplete; fewer than two weeks behave unchanged for verified complete weeks.

## 4. Verification commands and results

All commands used the pinned Python `/home/aether/Documents/fantasy/fantasy-projections/fantasy_projections/.venv/bin/python` from the track root with `OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 NUMEXPR_NUM_THREADS=2 PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=.`.

- Static: `python -m py_compile fantasy_projections/player_outputs.py fantasy_projections/test_d20_unknown_minutes.py` → `PY_COMPILE_OK`.
- New focused regression: `python -m unittest fantasy_projections.test_d20_unknown_minutes -v` → **6 tests, 6 pass (`OK`)**.
- Closest existing history/evidence modules: `python -m unittest fantasy_projections.test_history_aggregates_c15b fantasy_projections.test_c15a_history_participation fantasy_projections.test_history_window -v` → **29 tests, 28 pass, 1 skip (`OK (skipped=1)`)**; the skip is `RealHistoryWindowTest.setUpClass` because the frozen baseline/track has no restored main DB, not a failure.
- Weekly/schedule/role history module: `python -m unittest fantasy_projections.test_projections -v` → **131 tests, 131 pass (`OK`)** (includes `WeeklyPlayerOutputsTest`, `PlayerScheduleCountsTest`, `ScheduleAndGradingTest`, CLI/API history and schedule fixtures).
- Role cutoff/evidence controls: `python -m unittest fantasy_projections.test_role_event_revisions fantasy_projections.test_result_evidence fantasy_projections.test_form -v` → **93 tests, 92 pass, 1 skip (`OK (skipped=1)`)** (includes `Task6ServiceHistoryTest`, role event revision/cutoff and classification tests).
- Patch verification: `git apply --check` on fresh baseline copy `/tmp/opencode/d20-applycheck` → exit 0, no output; `git apply` then `diff -r` against track package (excluding generated `__pycache__`) → `DIFF_MATCH_OK`; patch regenerated and byte-compared → `PATCH_STABLE`.
- Main DB/plan/backup hashes rechecked unchanged: main DB `f548e75e…`, backup `0b3f8b7a…`, plan `6cc08c85…`.
- Cleanup: removed `/tmp/opencode/d20-repro.py`, `/tmp/opencode/d20-applycheck`, patch scratch and track `__pycache__`; no temp DBs left under `/tmp/opencode/d20-*`.

## 5. Regression coverage

| Assignment checklist item | Covered by `test_d20_unknown_minutes.py` |
| --- | --- |
| Saved-snapshot history: observed score 24 + same-week box row missing minutes; authoritative median withheld; unresolved game ID present | `test_missing_minutes_box_row_withholds_authoritative_median`, `test_saved_snapshot_history_windows_cli_and_later_revision` |
| Missing and corrupt minutes cannot prove exclusion | `test_corrupt_or_nonpositive_minutes_cannot_prove_exclusion` (missing, NaN, negative, string, played zero, unknown zero) |
| Verified DNP, eligible restriction, reliable below-floor workload exclusions | `test_verified_facts_can_exclude_unresolved_listed_games` (also restriction known after cutoff cannot exclude) |
| Real one-game week / single qualifying game tentative | `test_real_one_game_week_and_provisional_fpts`, `test_verified_facts_can_exclude_unresolved_listed_games` |
| Provisional FPTS week and separate diagnostic/lower-bound fields | `test_real_one_game_week_and_provisional_fpts` |
| Schedule known but completion missing | `test_schedule_known_but_completion_missing` (with represented unknown-minutes row and without box row) |
| Later revision resolves minutes | `test_saved_snapshot_history_windows_cli_and_later_revision` (earlier snapshot still incomplete; later snapshot complete, qualifyingGames 2, not tentative) |
| Independently verified attendance/score separation, both history windows, CLI entry point | Service test asserts `playedGames=1`/`qualifyingGames=1`, appearance window excludes unresolved row from played attendance, `appearances` and `teamGames` weekly highs agree, CLI `player-history --json` output matches |

## 6. Limitations, handoff and merge instructions

- **Dependencies / coordinator reruns:**
  - **D14:** `jsonschema` is not installed in the pinned environment and D14 owns `openapi.json`; this track did not edit or validate against D14's updated schemas. After D14 integrates, rerun OpenAPI schema validation for both player history windows with this D20 fixture (the new output uses only existing `WeeklyHighWeek` fields and `additionalProperties=true`).
  - **D03/D15/D16 and schedule/role cutoff checks:** rerun D20's service/model fixtures plus D03 boundary/observation-time, D15 injury/role cutoff and D16 snapshot-identity checks after those contracts are merged; confirm schedule-known missing completion and restriction cutoff behavior through the resolved weekly game set.
  - **D37:** shares `player_outputs.py` (D37 owns `role_comparison`/`_window` and `history_aggregates.per_stat_samples`; D20 owns only `build_weekly_highs` docstring and `potential_pending` hunk). No `history_aggregates.py` change was made by D20. Merge both function-level hunks; no line overlap expected. Rerun `test_d20_unknown_minutes`, D37's per-stat denominator tests and `test_history_aggregates_c15b`/`test_history_window`/`test_projections` after merge.
  - **D01b/D12/D07** may also touch `service.py`; D20 changed no `service.py` code and adds only its own test module.
- **Merge application:** apply `implementation/goal-corrective-d20-patch-20261225-221217.diff` to the frozen baseline (or reconcile the two hunks above onto the integration copy). No migration or stored-data change; no fit/candidate activation.
- **Portable reproduction from integrated source:** run `OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 NUMEXPR_NUM_THREADS=2 PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=. /home/aether/Documents/fantasy/fantasy-projections/fantasy_projections/.venv/bin/python -m unittest fantasy_projections.test_d20_unknown_minutes.ServiceHistoryUnknownMinutesTest.test_saved_snapshot_history_windows_cli_and_later_revision -v` from the integrated project root; expected `OK` with the missing-minutes week reporting `weeklyHighComplete=false`, `high=null`, `median=null` and `missingOrProvisionalGameIds=["g2"]`.
- **Limitations:** all verification is synthetic/temporary-SQLite contract testing; real restored-DB snapshot replay remains for the integration coordinator after D03/D14/D15/D16 integration (the baseline/track `test_history_window` real-DB class skips because no data directory is present in the frozen copy). No real-data verification or model activation was performed.

Only the report `implementation/goal-corrective-d20-unknown-minutes-20261225-221217.md` and patch `implementation/goal-corrective-d20-patch-20261225-221217.diff` were written in main `implementation/`; no main source, plan, DB, frozen baseline or other-track edits were made.
