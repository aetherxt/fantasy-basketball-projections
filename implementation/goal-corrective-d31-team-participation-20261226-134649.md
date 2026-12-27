# D31 — Verify team participation before certifying official finals

**Assignment:** D31 (corrective goal D; [dispatch brief](goal-corrective-d-dispatch-brief-20261225-181422.md), roadmap [`plan/next-model-improvements.md`](../plan/next-model-improvements.md) lines 197–205).
**Status:** implementation complete in isolated track; no main source/plan edits; no candidate activation.
**Baseline:** run stamp `20261225-181422`; `fantasy_projections/subagent_work/fantasy-projections-baseline-goal-corrective-d-20261225-181422`; source tree SHA-256 `06697e766a6374be93e3655c5ffb99e4ddad8584ca7fd5cb6f9cc7c8a43f36dd`; plan SHA-256 `6cc08c85175fe881e3dec80a80f9b50f1386d06a0ad0868242137db95885d178`.
**Track:** `fantasy_projections/subagent_work/fantasy-projections-track-goal-corrective-d31-20261225-181422`.
**Focused patch:** `implementation/goal-corrective-d31-patch-20261226-134649.diff` (SHA-256 `6d0d8163cefa5b500e51efb477827d50071ada34a65a027e32c37dc4e8071a89`; 10 changed files: 3 source files, 1 new focused test module, 6 updated miniature-fixture test modules; 195,312 bytes).

## 1. Scope and defect fixed

**Observed before (baseline).** `final_coverage` certified an official NBA final complete (`verified_final=1`, `box_complete=1`, `dnp_status_complete=1`, `coverage_status="complete"`) whenever both team rosters were nonempty, at least one player across the game had played, and each player's own box arithmetic reconciled. It never checked physical team participation (team minutes vs game duration, minimum five players per side), never checked each player's minutes against game duration, accepted six 40-minute players all marked starter on both teams, and retained a stale starter flag when an official correction changed a played starter to a documented DNP. The archive recorder (`record_archive_success`) accepted one 48-minute and one 43-minute player as a complete two-team game, certified a three-team box as complete, gave `games missing entirely from player rows` no coverage entry at all, reported observation status `ok` and `archive_source_settled=True` for an incomplete required game, and `archive_source_settled` returned `True` when no observation existed. Official starter normalization collapsed `"0"`/missing/malformed into the same absent field.

**Reproduction probe (synthetic, contract-only).** A standalone probe (`/tmp/opencode/d31-probe` style script; removed after use) ran from the baseline root, then from the track root with the pinned Python:

```bash
cd <baseline-or-track-root>
OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 NUMEXPR_NUM_THREADS=2 \
PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=. <pinned-python> /tmp/opencode/d31-probe.py
```

Probe contents: (A) `apply_official_final` at Dec 2 12:00 UTC with period 4, home minutes `[99, 36, 35, 35, 35]`, away `[48, 48, 48, 48, 48]`; (B) `catch_up_finals` normal import with one home complete team and an away roster entirely DNP; (C) `apply_official_final` with six 40-minute players per side all marked starter; (D) `record_archive_success` with one played player per team (48 and 43 minutes); (E) `record_archive_success` with both partitions, one complete game, and a second game present only in the team partition; plus `archive_source_settled` on a DB with no observation.

Before (baseline):

```text
A_99_MINUTE_BOX {"accepted": true, "coverage": {"box_complete": 1, "coverage_status": "complete", "dnp_status_complete": 1, "player_coverage_complete": 1, "verified_final": 1}}
B_DNP_TEAM {"backlogState": "resolved", "catchUpStatus": "ok", "coverage": {"coverage_status": "complete", "verified_final": 1}}
C_SIX_STARTERS {"accepted": true, "coverage": {"coverage_status": "complete", "verified_final": 1}, "rowStarterKeys": {"a1": [true, true, null, null], "h1": [true, true, null, null]}}
D_ARCHIVE_TWO_PLAYERS {"completeGames": 1, "incompleteGames": 0, "observationStatus": "ok", "settled": true, "coverage": {"coverage_status": "complete", "verified_final": 1}}
E_PARTITION_VS_COVERAGE {"completeGames": 1, "game2Status": null, "incompleteGames": 0, "observationStatus": "ok", "settled": true}
SETTLED_NO_OBSERVATION True
```

After (track):

```text
A_99_MINUTE_BOX {"accepted": false, "code": "invalid_player_duration", "message": "Official final participation is invalid: player h1 minutes 99.0 exceed verified 48.0-minute game duration tolerance 48.5"}
B_DNP_TEAM {"catchUpStatus": "partial", "backlogState": "pending", "backlogReason": "Official final participation is invalid: team teamB has no played participation", "coverage": {"coverage_status": "failed", "verified_final": 0}}
C_SIX_STARTERS {"accepted": true, "coverage": {"coverage_status": "complete", "verified_final": 1, "starter": "conflict", "optional_gaps": [..., "starter:conflict"]}, "rowStarterKeys": {"a1": [false, null, true, "conflict"], "h1": [false, null, true, "conflict"]}}
D_ARCHIVE_TWO_PLAYERS {"completeGames": 0, "incompleteGames": 1, "observationStatus": "partial", "settled": false, "coverage": {"coverage_status": "incomplete", "box_complete": 0, "player_coverage_complete": 1, "unresolved_reasons": ["insufficient_team_players:1", "insufficient_team_players:2", "team_minutes_mismatch:1", "team_minutes_mismatch:2"]}}
E_PARTITION_VS_COVERAGE {"completeGames": 1, "incompleteGames": 1, "missingCoverageGames": ["0022600002"], "observationStatus": "partial", "settled": false, "game2Status": "incomplete", "game2Reasons": ["missing_player_coverage"], "game2Backlog": "pending"}
SETTLED_NO_OBSERVATION False
```

**Expected/after and implementation.** `final_coverage.py` now owns a `d31-team-participation-1` policy: verified game duration (period 4 → 48 minutes, +5 minutes per overtime period) with per-player tolerance 0.5 minute and team tolerance 2.0 minutes; each team must have at least 5 played players summing to `5 × duration` minutes; each played player's minutes must be positive and at most `duration + 0.5`; official payloads reject contradictions through `validate_official_final_payload` (`invalid_player_duration`, `invalid_team_participation`, `invalid_game_duration`) before any state is written. Rows that reach `evaluate_game` (archive, schedule sync, explicit official rows) get the same participation checks plus row-level duration rejection. Periods are taken only from verified period/quarter/closing evidence; overtime is never inferred from a large player total; a missing period keeps the documented assumed-regulation default with an explicit optional gap. Starter flags distinguish verified affirmative/negative booleans, absence, malformed populated values (`starterMalformed`, `starterRaw`), retained predecessor fallback (`starterFallback`, `starterSource`, `starterInheritedFromKnownFrom`) and team-count conflicts (`starterConflict`, `starterWithheld`, `starterEvidenceStatus="conflict"`): six complete starter flags on a team withhold that team's starter labels while preserving box/participation; five verified starters plus bench pass; partial flag coverage cannot establish a count and is reported `partial`. Documented DNP rows drop stale starter evidence on the current body while the prior played revision keeps the starter flag for historical cutoffs. The archive recorder applies the same participation checks, separates partition settlement from required-game coverage (`partitionSettled`/`coverageComplete`/`missingCoverageGames` details), requires coverage completeness in `archive_source_settled`, protects a previously certified complete final from a weaker archive observation, rejects disputed third-team participation (with diagnostic, never silent truncation to two teams), and builds the expected eligible final game set from the verified schedule plus validated team-partition evidence while excluding scheduled nonfinals and games after the cutoff.

## 2. Changed files

| Path | Change |
| --- | --- |
| `fantasy_projections/final_coverage.py` | D31 participation/duration/starter policy: `PARTICIPATION_POLICY_VERSION="d31-team-participation-1"` constants; `_duration_summary`, `_parse_game_period`, `_duration_from_official_game`, `_duration_from_rows`; `_row_is_played`, `_starter_flag_for_row`, `_team_starter_entry`, `_aggregate_starter_status`, `_starter_summary_from_items`, `apply_starter_evidence_policy`; `_official_participation_issues`; `evaluate_game` participation/duration/starter evidence and optional gaps; `reconcile_row` starter absence/malformed/DNP-drop/fallback provenance; `validate_official_final_payload` duration + team/player participation rejection; `apply_official_final` stores `gamePeriod`/`gameDurationMinutes` and starter summary; `reconcile_row` preserves ordinary verified rows byte-compatibly; `record_archive_success` expected-game set from schedule+team rows, verified two-team identity, missing-player-coverage diagnostic/backlog, complete-final protection, `prepare_archive_rows`; `archive_source_settled` requires observed, partition-settled, coverage-complete evidence. |
| `fantasy_projections/service.py` | One line in `_import_archive`: `rows = final_coverage.prepare_archive_rows(rows, team_rows)` after `validate_archive_rows` so archive conflict/malformed starter withholding is persisted before `_save_appearances`. |
| `fantasy_projections/sources.py` | `_official_starter_evidence` normalizes official `starter` into verified boolean / missing / malformed with `starterEvidenceStatus`, `starterRaw`, `starterSource`, `starterMalformed`; DNP rows marked `not_applicable`; archive `player_game_status` loop left at baseline assignment (no body annotation for ordinary flags). |
| `fantasy_projections/test_d31_team_participation.py` | New focused regression suite (18 tests): official participation/duration/tolerance/overtime/starter provenance/corrections/consumer reads; archive recorder Parquet validation, overtime, third-team order/identity/trade, partition settlement vs coverage, expected schedule set, team-partition-only repair, legacy reuse. |
| `fantasy_projections/test_final_coverage.py` | Miniature official/archive contract fixtures padded to physically complete regulation teams (`_complete_team_players`, archive fillers) and a few count expectations updated; no production assertions weakened (period/closing statuses accept `partial` where the padded filler rows carry less period evidence). |
| `fantasy_projections/test_import_integrity.py` | Miniature archive writer padded to complete regulation teams; official `_payload` padded with zero-stat bench rows/5 starters; two appearance-count assertions updated 2 → 11. |
| `fantasy_projections/test_form.py` | Closing-backfill archive fixture padded with complete team rows/rotations; closing evidence counts updated (closingRows/closingPlayers 2 → 11, zeroMinute 1 → 2); the two direct `sources.load_archive` closing-mechanic diagnostics pass `complete_team=False` to keep their two-player counts. |
| `fantasy_projections/test_closing_evidence.py` | `_game_spec(..., complete_team=False)` padding helper; the archive-import test uses `complete_team=True` and updates closingRows/expected closing rows 2 → 11. |
| `fantasy_projections/test_injury_report_history.py` | Archive fixture padded to a complete regulation box and matching rotations. |
| `fantasy_projections/test_periods.py` | `ArchiveBuilder.add_game(..., complete_team=False)` padding (box rows + rotation stints, overtime-aware duration) and `add_full_count_game(..., complete_team=False)`; the four `_import_archive` tests pass `complete_team=True` and update played/quarter/period-count expectations (30 → 110, 4 → 22, 2 → 11, revisions 2 → 11). |

## 3. Implementation contract

- **Policy version / identifiers:** `PARTICIPATION_POLICY_VERSION = "d31-team-participation-1"`; `GAME_REGULATION_PERIODS=4`, `GAME_REGULATION_MINUTES=48.0`, `GAME_OVERTIME_MINUTES=5.0`, `TEAM_PLAYERS_ON_COURT=5`, `NBA_STARTERS_PER_TEAM=5`, `PLAYER_MINUTES_TOLERANCE=0.5`, `TEAM_MINUTES_TOLERANCE=2.0`. Starter evidence statuses: `verified`, `partial`, `missing`, `malformed`, `conflict`, `fallback` (row marker), `not_applicable` (DNP rows).
- **Duration:** `duration = 48 + 5 × (periods − 4)` for verified periods ≥ 4; `maxPlayerMinutes = duration + 0.5`; `expectedTeamMinutes = 5 × duration`. Period sources: official payload `period`/`gamePeriod`/`currentPeriod` (int ≥ 4, integral float, or digit string; booleans/fractional/nonpositive/malformed rejected as `invalid_game_duration`); stored row `gamePeriod`/`gamePeriods`; reconciled `closing.periods`/`overtimePeriods`; `quarter[4:]` positive seconds (overtime exposure). Missing period evidence ⇒ `status="assumed_regulation"` (48/240) with optional gap `participation:duration_assumed_regulation`; overtime is never inferred from player minutes.
- **Official validation (before any write):** `validate_official_final_payload` raises `FinalCoverageError` with code `invalid_game_duration`, `invalid_player_duration`, or `invalid_team_participation`; `details` carry `duration` and an `issues` list with codes `invalid_team_identity`, `invalid_player_minutes`, `implausible_player_minutes`, `missing_team_participation`, `insufficient_team_players`, `team_minutes_mismatch`. Missing/undocumented status still raises `incomplete_status_roster` (never coerced to DNP). Through `catch_up_finals` a rejected attempt records failure provenance (`record_game_failure`), `coverage_status="failed"`, `verified_final=0`, backlog `pending` with the precise `last_error`, and the grading consumer `resolve_completion_for_grading` returns `eligibleForGrading=False`, `reason="verified_final_failed"`. A later failed refetch after an earlier valid final keeps the earlier verified final available through the documented `complete_failed_refetch_fallback` (`failedRefetchFallback.applied=True`).
- **Evaluation (`evaluate_game`):** new keyword arguments `game_duration=None`, `verified_team_identity=None`; returned `duration`, `team_participation`, `starter_evidence` plus mirror keys in `evidence_summary` and `optional_gaps` (`starter:<status>`, `participation:rejected_extra_team`, `participation:duration_assumed_regulation`). Per-player minutes above `maxPlayerMinutes` marks the player `result_state="invalid_participation"` with `unresolved_reason="implausible_player_minutes:<player>"`; a team with no played rows gets `missing_team_participation:<team>`, fewer than five gets `insufficient_team_players:<team>`, wrong aggregate gets `team_minutes_mismatch:<team>`; these block `box_complete`/`dnp_status_complete`/`player_coverage_complete` rather than inventing DNP labels.
- **Starter evidence:** official normalization (`sources.final_box_records`) emits a verified boolean `starter` for supported affirmative/negative values (`"1"/"0"`, `1/0`, `true/false`, bool), `starterEvidenceStatus="missing"` with no `starter` key when absent, and `starterEvidenceStatus="malformed"`, `starterMalformed=True`, `starterRaw=<raw>` when populated but unsupported. In `reconcile_row`, an ordinary verified boolean keeps the incoming row unchanged; a non-appearance (documented DNP) drops all starter keys from the current body and reports invalidated `starter`/`starter_evidence_dropped_for_nonappearance`; missing evidence with a prior verified/fallback value retains the label only with `starterFallback=True`, `starterSource`, `starterInheritedFromKnownFrom`, reported as `starter_evidence_missing_inherited_predecessor` and never counted as current-source complete; malformed evidence withholds the label, reports `starter_evidence_malformed` and stores `starterPriorEvidenceWithheld={starter, source, knownFrom}`. `apply_starter_evidence_policy` validates team starter counts when all played rows of a team carry verified current-source flags: count must equal 5 or the team is in `starter_conflict`, all team starter labels are withheld (`starterConflict`, `starterWithheld`, `starterRaw`, `starterEvidenceStatus="conflict"`), while box and participation stay certified and `starter:conflict` becomes an optional gap.
- **Archive recorder:** `record_archive_success` returns `expectedGames`, `completeGames`, `incompleteGames`, `coverageComplete`, `missingCoverageGames`, `protectedCompleteGames`; observation `details` add `partitionSettled`, `coverageComplete`, `expectedGames`, `missingCoverageGames`, `protectedCompleteGames`. Expected eligible final games = union of player-row games, team-partition games, and stored schedule games with `state="final"`, NBA `002` id, date ≤ ET cutoff date (same-day requires tipoff ≤ now). A team-partition-only game yields a coverage row with `unresolved_reasons=["missing_player_coverage"]`, `participation.status="missing_player_coverage"`, pending backlog, and zero fabricated appearance rows. Three inferred teams without verified identity ⇒ `ambiguous_team_identity` (no silent truncation); with verified two-team identity (existing non-inferred coverage, consistent team rows for two teams, or schedule home/away) the extra team's rows are rejected before use (`participation.status="complete_with_rejected_participation"`, `rejectedPlayers`, gap `participation:rejected_extra_team`). A previously certified complete final is protected from a weaker later archive observation (kept complete, original `final_known_from`, listed in `protectedCompleteGames`). `archive_source_settled` returns `True` only when an observation exists, status is `ok`, no missing partitions, required partitions available, `details.coverageComplete` is true, `incompleteGames == 0` and `missingCoverageGames` empty; legacy observations lacking `coverageComplete` are false (provisional only, forcing re-import rather than skip).
- **Schema/migration:** none added; all new evidence lives in existing JSON `evidence_summary`/`optional_gaps`/`details` and row body keys. Older snapshots/rows lacking the new keys remain readable (`starter` boolean semantics unchanged for ordinary rows).

## 4. Verification commands and results

All runs used the pinned Python `/home/aether/Documents/fantasy/fantasy-projections/fantasy_projections/.venv/bin/python` from the track root with `OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 NUMEXPR_NUM_THREADS=2 PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=.` (synthetic fixtures only; no network, no main DB writes). Full suite was not run.

```bash
<env> <pinned-python> -m unittest fantasy_projections.test_d31_team_participation -v
# Ran 18 tests ... OK
<env> <pinned-python> -m unittest fantasy_projections.test_final_coverage
# Ran 26 tests ... OK
<env> <pinned-python> -m unittest fantasy_projections.test_import_integrity
# Ran 14 tests ... OK (skipped=1)
<env> <pinned-python> -m unittest fantasy_projections.test_finalization_asof
# Ran 12 tests ... OK
<env> <pinned-python> -m unittest fantasy_projections.test_result_evidence
# Ran 23 tests ... OK
<env> <pinned-python> -m unittest fantasy_projections.test_b07_finalization_idempotence
# Ran 10 tests ... OK
<env> <pinned-python> -m unittest fantasy_projections.test_periods
# Ran 10 tests ... OK
<env> <pinned-python> -m unittest fantasy_projections.test_closing_evidence
# Ran 8 tests ... OK
<env> <pinned-python> -m unittest fantasy_projections.test_form
# Ran 57 tests ... OK
<env> <pinned-python> -m unittest fantasy_projections.test_injury_report_history
# Ran 29 tests ... OK (skipped=3)
<env> <pinned-python> -m unittest fantasy_projections.test_revision_store
# Ran 16 tests ... OK
<env> <pinned-python> -m unittest fantasy_projections.test_role_event_revisions
# Ran 13 tests ... OK (skipped=1)
<env> <pinned-python> -m unittest fantasy_projections.test_history_window
# Ran 9 tests ... OK (skipped=1)
<env> <pinned-python> -m unittest fantasy_projections.test_history_aggregates_c15b
# Ran 9 tests ... OK
<env> <pinned-python> -m unittest fantasy_projections.test_grading_consumers
# Ran 13 tests ... OK
<env> <pinned-python> -m unittest fantasy_projections.test_source_coverage
# Ran 14 tests ... OK
<env> <pinned-python> -m unittest fantasy_projections.test_c03_source_verification
# Ran 9 tests ... OK
<env> <pinned-python> -m unittest fantasy_projections.test_lock_in_evidence
# Ran 26 tests ... OK
<env> <pinned-python> -m unittest fantasy_projections.test_readiness
# Ran 16 tests ... OK (skipped=1)
<env> <pinned-python> -m unittest fantasy_projections.test_pit_revision_fixture
# Ran 7 tests ... OK
<env> <pinned-python> -m unittest fantasy_projections.test_feature_revisions
# Ran 13 tests ... OK
<env> <pinned-python> -m unittest fantasy_projections.test_c16a_form_weekly_replay
# Ran 16 tests ... OK
<env> <pinned-python> -m unittest fantasy_projections.test_lead_fit_evidence_c13
# Ran 17 tests ... OK
<env> <pinned-python> -m py_compile fantasy_projections/{final_coverage,service,sources,test_final_coverage,test_import_integrity,test_form,test_closing_evidence,test_injury_report_history,test_periods,test_d31_team_participation}.py
# exit 0
```

Environment-only checks noted on the track (not D31 regressions): `test_c09_final_completion` (1 error) and `test_c15a_history_participation` (1 error) fail when the sandbox denies creation of a loopback `ThreadingHTTPServer` socket (`PermissionError: [Errno 1] Operation not permitted`), before any D31 assertion; `test_game_set_coverage` (1 error) reads a repository-root `README.md` that is not present inside the baseline/track copies (`FileNotFoundError`). None of these involve changed code paths.

Patch generation and apply verification:

```bash
python3 fantasy_projections/subagent_work/d-goal-tools/make_patch.py \
  fantasy_projections/subagent_work/fantasy-projections-baseline-goal-corrective-d-20261225-181422 \
  fantasy_projections/subagent_work/fantasy-projections-track-goal-corrective-d31-20261225-181422 \
  implementation/goal-corrective-d31-patch-20261226-134649.diff
# wrote ... (195312 bytes); 10 changed files
sha256sum implementation/goal-corrective-d31-patch-20261226-134649.diff
# 6d0d8163cefa5b500e51efb477827d50071ada34a65a027e32c37dc4e8071a89
cp -a <baseline> /tmp/opencode/d31-applycheck && cd /tmp/opencode/d31-applycheck
git apply --check <patch>   # exit 0, no output
git apply <patch>           # exit 0
diff -r --exclude=__pycache__ /tmp/opencode/d31-applycheck/fantasy_projections <track>/fantasy_projections
# no output (DIFF_R_MATCH)
```

## 5. Regression coverage

New focused module `test_d31_team_participation.py` (18 tests) covers, mapped to the assignment checklist:

1. **Official contradictory minutes / duration grade block** — period 4, home `[99, 36, 35, 35, 35]` vs away `[48]*5` (both sum 240): `apply_official_final` rejected `invalid_player_duration`, no coverage row written; via `catch_up_finals` summary `partial`, `coverage_status="failed"`, `verified_final=0`, backlog pending, `resolve_completion_for_grading` ineligible `verified_final_failed`.
2. **Tolerance, tiny stint, overtime, malformed/missing period** — `[0.1, 48, 48, 48, 48, 47.9]` accepted; 48.4/team 242.0 accepted; 48.6 per player rejected; team 237.5 rejected (`team_minutes_mismatch`); period 5 with 53-minute lines accepted (duration 53, max 53.5, verified); period 4 with 53-minute lines rejected with `implausible_player_minutes` and duration still reported period 4 (no inferred overtime); periods 3/`"4.9"`/`True`/0 rejected `invalid_game_duration`; missing period assumes regulation with `participation:duration_assumed_regulation` gap.
3. **Normal import DNP-only team** — one complete home team, away roster all documented DNP: rejected `invalid_team_participation` with `missing_team_participation`, backlog pending with precise error, `coverage_status="failed"`, `verified_final=0`, grading consumer blocks; four-player short team also reports `insufficient_team_players` + `team_minutes_mismatch`.
4. **Missing documented status and truncated first fetch** — `played=None` with no reason rejected `incomplete_status_roster`, never treated as DNP (no player coverage rows); missing away team payload fails then a complete retry repairs to `complete`/`verified_final=1` and resolves backlog.
5. **Failed refetch after earlier valid final** — `catch_up_finals` fetch `OSError` yields coverage `failed`; `resolve_completion_for_grading` returns `complete_failed_refetch_fallback` with earlier `effectiveFinalKnownFrom`, eligible only with the documented fallback (false without it); coverage history records `official_final:first` then `attempt_failed:fetch_error`.
6. **Six starters conflict** — six 40-minute players per side all starter: box/participation stay complete + verified, `starter_evidence.status="conflict"` for both teams, gap `starter:conflict`, rows lose `starter`, carry `starterConflict/starterWithheld/starterRaw="1"/starterEvidenceStatus="conflict"`; `player_outputs.role_comparison` sees starts 0 / startStatusKnown 0 / missingStarterLabels 1.
7. **Five starters plus bench and partial starter coverage** — 5 starters + 1 bench 40 minutes: `starter_evidence.status="verified"`, flags preserved (`True×5, False`), role consumer sees starts 1/known 1; partial flags (4 flagged, 2 absent) give status `partial`, no conflict, flagged booleans kept, absent key preserved, gap `starter:partial`.
8. **Official normalization** — `"1"` → `True` verified (raw `"1"`), `"0"` → `False` verified, absent → `starterEvidenceStatus="missing"` without key, `"garbled"` and `2` → `starterMalformed`/`starterRaw`/`malformed`, DNP → `not_applicable`.
9. **Missing and malformed starter with prior archive value** — prior `player_game_logs` starter `True`: missing official flag retains `starter=True` with `starterFallback`, `starterSource="player_game_logs"`, `starterInheritedFromKnownFrom`, reconciliation `starter_fallback` + `starter_evidence_missing_inherited_predecessor`, starter summary `partial`/`currentSourceComplete=False`, fallback not counted as verified current-source coverage; later malformed `"garbled"` withholds `starter`, stores `starterPriorEvidenceWithheld` (starter/source/knownFrom), reconciliation `starter_evidence_malformed` + invalidated `starter`, coverage stays complete with `starter:malformed`.
10. **Played starter → documented DNP correction** — current DNP body `min=0`, no `starter`, `starterEvidenceStatus="not_applicable"`, reconciliation invalidated `starter`/`starter_evidence_dropped_for_nonappearance`; historical cutoff read returns prior played starter revision (`appearance_rows_at`, `resolve_player_coverage_at` status played, 2 player coverage revisions); role consumer before correction sees starts 1/known 1 and after sees playedGames 0/starts 0/known 0.
11. **Correction of existing incomplete final** — archive two-player incomplete coverage corrected by a valid official final: source/revision/known_from update, coverage complete, history has two game revisions, as-of reads show incomplete then complete, backlog resolved.
12. **Scorecard and Lock-In cutoff-visible reads** — complete official final grades scorecard (`recordCount=1`, actual 10.0) while rejected DNP-team final leaves 0 records; Lock-In pending before `final_known_from`, graded after (`realizedFpts=4.0`, beat False), and pending for the rejected final.
13. **Archive Parquet two-player fixture** — real Parquet archive with p1 48 / p2 43 passes `sources.load_archive` + `import_integrity.validate_archive_rows`; `service._import_archive` status `partial`, coverage incomplete with both `insufficient_team_players` + `team_minutes_mismatch` for both teams, box/dnp completeness 0, player coverage complete 1 with both rows available/box_complete (independently usable), backlog pending, `archive_source_settled` false, game resolution coverageStatus incomplete.
14. **Archive regulation, overtime, tolerance** — complete regulation and overtime (quarter 5×[720,720,720,720,300]) boxes complete; overtime duration verified 5 periods/53 minutes; 5×48.4 team 242.0 accepted; 43-minute fifth player team minutes mismatch; 48.6 player `implausible_player_minutes`.
15. **Archive missing side, repair, protection** — team-1-only archive incomplete (`missing_team_coverage:2`, `missing_team_participation:2`, backlog pending) then complete evidence repairs to complete/resolved/settled; previously complete final receiving weaker archive observation (h5 changed to DNP) is protected: stays complete, original `final_known_from`, `protectedCompleteGames=["0022600001"]`, completeGames 1.
16. **Third team order, identity, trade control** — third-team positive-minute row added to complete box in forward and reversed order: rejected before use (`rejectedPlayers=[{x1, team 3, extra_team_participation}]`, `complete_with_rejected_participation`, gap `participation:rejected_extra_team`); without verified identity three inferred teams yield `ambiguous_team_identity`, box_complete 0, reasons include `extra_team_participation:1,2,3` and expected teams `["1","2","3"]` (no truncation); control player switching teams across two games complete with empty rejectedPlayers.
17. **Partition settlement vs coverage, legacy reuse** — no observation not settled; both partitions with one complete + one short game: observation `partial`, completeGames 1, incompleteGames 1, missingCoverageGames `[]` (the short game has rows), unsettled; short game rows usable (p1/p2 available); complete archive settles; failed later refetch clears settlement; legacy observation without `coverageComplete` is not settled and `_archive_coverage_settled` false.
18. **Schedule expected set and team-partition-only game** — stored schedule with final-before-cutoff, final-after-cutoff and scheduled nonfinal: only the eligible final is expected (`expectedGames=1`), after-cutoff and nonfinal have no coverage rows; team-partition-only second game yields `missing_player_coverage` coverage row, pending backlog, zero appearance rows (no fabricated DNPs), and repairs through public `service.repair_final_coverage` to complete/verified/resolved.

## 6. Limitations, handoff and merge instructions

- **Dependencies / integration order.** D31 was implemented from the frozen D baseline and requires no other assignment's code to apply. Relevant neighbours for the coordinator to reconcile in dependency order: **D32** (official-final failure recording and source-observation projection in `final_coverage.py`) — D31 leaves `record_game_failure` untouched but changes `record_archive_success` observation `status`/`details` (`coverageComplete`, `partitionSettled`, `missingCoverageGames`, `protectedCompleteGames`) and `archive_source_settled`; D32's canonical observation ordering must preserve these fields. **D28** (compound archive import transaction) — the single `prepare_archive_rows` call sits inside the archive import unit transaction before `_save_appearances`. **D33/D33b/D34/D35** (`sources.py`) — D31 touches only `final_box_records` starter normalization via the new `_official_starter_evidence` helper and leaves the archive `player_game_status` loop at baseline. **D03/D25a/D25b** (schedule/revision timestamp eligibility) — `_schedule_game_before_archive_cutoff` uses the verified schedule `state="final"`, `002` id, ET-date cutoff and tipoff ≤ now. **D15** not coupled (Lock-In/scorecard only exercised as consumers).
- **Shared-file collision points.**
  - `fantasy_projections/final_coverage.py`: new constants block after `VERIFIED_FINAL_SOURCES`; new helper block before `_box_counts_complete`; `evaluate_game` body (`_player_evaluation` loop and return/evidence_summary); `reconcile_row` starter block; `validate_official_final_payload` / `apply_official_final` (duration/starter records and `evaluate_game` call); `record_archive_success` (grouping, expected ids, recording loop, observation upsert, observation status, return dict) and `archive_source_settled`; new `prepare_archive_rows`. Apply other `final_coverage.py` patches at function/hunk level rather than copying trees.
  - `fantasy_projections/sources.py`: `final_box_records` starter block and the new `_official_starter_evidence` helper only.
  - `fantasy_projections/service.py`: one line in `_import_archive` after `import_integrity.validate_archive_rows(rows)`.
  - Test fixtures: `test_final_coverage.py`, `test_import_integrity.py`, `test_form.py`, `test_closing_evidence.py`, `test_injury_report_history.py`, `test_periods.py` were padded to physically complete team boxes because D31 makes archive imports with non-physical miniature boxes report `partial` and incomplete coverage (as required). If other tracks edit those same test files, reconcile fixture padding separately from semantic assertions; any other assignment's miniature archive fixture that asserts status `ok`/`archive_source_settled` will likewise need complete team rows (5+ played players and 240/265 team minutes per side) or an explicit diagnostic call.
- **Coordinator checks to rerun.** Full suite; `test_d31_team_participation`, `test_final_coverage`, `test_import_integrity`, `test_finalization_asof`, `test_revision_store`, `test_periods`, `test_closing_evidence`, `test_form`, `test_injury_report_history`, `test_lock_in_evidence`, `test_grading_consumers`, `test_source_coverage`, `test_c03_source_verification`, `test_readiness`; refresh/readiness paths that call `archive_source_settled`/`_archive_coverage_settled` (reuse skip now requires coverage-complete observation; legacy observations are re-imported, not skipped). Verify producer/consumer contracts for `evaluate_game` new optional kwargs and `evidence_summary.duration`/`team_participation`/`starter`, `record_archive_success` return fields, and `sources.final_box_records` starter keys.
- **Portable reproduction command** (from integrated source root, pinned Python/PYTHONPATH; synthetic only):
  ```bash
  OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 NUMEXPR_NUM_THREADS=2 \
  PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=. <pinned-python> -m unittest \
  fantasy_projections.test_d31_team_participation -v
  ```
  Expected: 18 tests OK (including rejection of `[99,36,35,35,35]` vs `[48]*5` as `invalid_player_duration`, six-starter conflict withholding, archive two-player incomplete coverage, and schedule/partition expected-game diagnostics).
- **Limitations / unresolved items.**
  - All verification is synthetic/contract-only; no real-data or network verification was performed (none available in this environment). The main DB was not opened or written; the audit records zero stored final-coverage rows, so no data backfill is needed.
  - `record_archive_success` keeps the established baseline convention `verified_final=1` with `coverage_status="incomplete"` for a source-verified archive game whose participation/coverage is incomplete (existing `test_final_coverage` pins this); game certification is withheld at `coverage_status`/`box_complete`/`completeGames`/`archive_source_settled` level. D31 does not edit `final_resolution.py`, whose pre-existing C09 selection treats a `verified_final=1` incomplete-coverage row with an individually available player as gradable; the official contradictory path is blocked end-to-end (no verified state written, coverage `failed`, `resolve_completion_for_grading` ineligible). If the coordinator wants single-player grading blocked for incomplete archive games too, that is a follow-up in C09/final_resolution ownership.
  - Older stored official rows written before D31 lack `gamePeriod`/`gameDurationMinutes`; `evaluate_game` re-evaluation falls back to assumed regulation (48 minutes) when no quarter/closing duration evidence exists, so a legacy overtime official row with a player above 48.5 minutes would be reported `invalid_participation` until an official re-fetch supplies its verified period. New official rows always persist period/duration.
  - `_schedule_game_before_archive_cutoff` restricts schedule-derived expected games to NBA `002…` ids, consistent with the existing archive loader's `002` team-log filter; playoff (`004…`) archives are not in the current archive source scope and remain untouched.
  - Starter conflict policy withholds all team starter labels when all played rows carry current-source flags and the count differs from five; sources that legitimately omit bench players' flags never trigger a count check (partial status) rather than guessing. Documented exceptional outcome handling covers documented DNP statuses (excluded from participation, no fabricated DNP on missing status).
- **Cleanup.** Temporary probe/apply-check directories under `/tmp/opencode/d31-*` were removed; no temporary files remain.

Only this report and the focused patch were written in main `implementation/`; no main source, plan, DB, backup, frozen baseline, `d-goal-tools`, or other-track edits were made.
