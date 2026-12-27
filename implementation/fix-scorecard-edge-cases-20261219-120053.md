# Open corrective items 4–6: rescheduled revisions, DNP grade invalidation, and unfrozen grid evidence

- Documentation timestamp: `2026-12-19 12:00:53 UTC` (`20261219-120053`)
- Track copy: `/home/aether/Documents/fantasy/fantasy-projections-track-fix-20261217-142814`
- Frozen baseline reference: `/tmp/fantasy-projections-merge-20261217-142814/baseline`
- Source plan: [To fix](../plan/next-model-improvements-legacy.md#completed-corrective-items), open items 4–6 (items 1–3 were already present in the baseline; no other items or improvement tasks were implemented or marked complete)
- Production database was not opened or modified. Main `data/player-projections.sqlite3` SHA-256 remained `9227229d832aac1db2bb340a8b8c070356d2064efcc167996cfef641444fd5bf`; the track database remained identical to the baseline copy (`b4a7e6562c7c5332df630e6317abe8f667b0405390c71180073ea0615a5f64ba`).

## Summary

Items 4–6 are implemented in this track copy with four new regression tests. The required test command passes **71 tests** (67 baseline tests plus 4 regressions):

```sh
python3 -m unittest fantasy_projections.test_form fantasy_projections.test_projections -q
# Ran 71 tests in 0.478s — OK
```

| Item | Implementation | Regression coverage |
| ---: | --- | --- |
| 4 | Scorecard record/status loading no longer filters by date in SQL; latest eligible revision is resolved across all dates for the game ID first, then scorecard date filters apply to the resolved record. Optional `game_resolver` seam exposes canonical game date/week for task 5 post-selection use. | `test_scorecard_date_filters_apply_after_cross_date_revision_resolution` |
| 5 | `update_scorecard` deletes saved `scorecard_records` for a league/player/game when the verified final becomes a non-appearance (`min <= 0`), while keeping `scorecard_inputs`. Read-time scorecard loading also defensively excludes a current DNP final; evaluation already excludes DNP from current appearances. | `test_scorecard_dnp_correction_clears_grade_and_played_correction_restores_it` |
| 6 | Unfrozen grid cutoffs collect every retained forecast origin; pruning materializes cutoff-specific grid evidence before deleting needed box-score revisions and protects only cutoffs still lacking evidence. Expired evidence is reported explicitly via `incomplete_history` / `missingEvidence`, and threshold responses now include those fields. Frozen grids remain intact. | `test_unfrozen_grid_evidence_is_preserved_before_pruning`, `test_expired_grid_evidence_reports_incomplete_history_explicitly` |

All four new tests fail on a temporary copy of the frozen baseline and pass in this track copy.

## Fix details

### 4. Apply scorecard date filters after resolving rescheduled revisions

- `_excluded_input_revisions` loads persisted non-playing status markers across all dates for the league (and optional roster/model/scoring). Its legacy `start`/`end` arguments remain accepted for compatibility but intentionally do not filter SQL; the comment/docstring documents this.
- `_load_record_bundle` no longer applies `date >= ?` / `date <= ?` to `scorecard_records`. It combines all dates for the game ID, runs `_select_latest_revision_map` (including status exclusions and the requested `min_lead_hours`), and then applies the requested `start`/`end` range to the resolved selected record's date.
- Matching rows (`revision_records`) derive eligible keys from the date-filtered resolved records, so an excluded/out-of-range game cannot leak back into matched model comparisons.
- A played forecast dated December 5 and a later `official_status_zero` revision dated December 8 for the same game ID now return zero records for whole-period and December 5 queries before and after snapshot deletion. With `min_lead_hours=36` the earlier 48-hour played forecast is selected and follows the documented resolved-record date rule (December 5 filter includes it; December 8 filter excludes it until canonical resolution).
- API compatibility: existing positional/keyword arguments are unchanged; `game_resolver=None` is appended only to `scorecard`, `evaluate`, `_load_record_bundle`, `_load_records`, `_scan_revisions`, `_scan_snapshots`, `_candidate_from_revision`, and keyword-only `update_scorecard`.

### 5. Clear a saved grade when the final changes to DNP

- `update_scorecard` already skipped writing a grade when the current final had `min <= 0`; it now first deletes existing `scorecard_records` for `(league, player, game)` while leaving all `scorecard_inputs` rows untouched. Re-running the update after snapshot expiry keeps the deletion without needing snapshots.
- `_load_record_bundle` also checks the current final's `min` at read time and skips stale stored grades, so `scorecard()` excludes a DNP correction even before the next refresh. `evaluate()` selects candidates from current finals via `_candidate_from_revision` and reports `nonAppearancesExcluded`.
- Correcting the final back to a played line re-grades the preserved input and restores exactly one `scorecard_records` row.

### 6. Preserve evidence needed for unfrozen threshold grids

- Added `_unfrozen_grid_contexts(db, frozen)`, which enumerates `(league, scoring_version, cutoff) -> weights` for every retained `assumes_playing` forecast origin in `scorecard_inputs` and snapshots, skipping scoring versions with a frozen `scorecard_thresholds` row. Every origin is a possible grid cutoff under a lead-time cutoff.
- Added public hook `preserve_grid_evidence(db, *, now=None)`. It invokes `_grid_for(..., persist=False)` for every unfrozen context, storing cutoff-specific evidence in `scorecard_grid_evidence` before historical box-score versions are removed.
- `prune_appearance_revisions(db)` now:
  1. computes the existing refresh bound from `MIN(snapshots.issued)` and candidate revisions with `known_until <= bound`;
  2. calls `preserve_grid_evidence(db)` before deleting any candidates;
  3. protects only revisions needed by unfrozen cutoffs whose evidence is still absent (for example already-incomplete history), allowing clean unfrozen cutoffs and frozen grids to drop historical revisions once evidence/frozen thresholds exist.
- `_grid_for` already resolves pre-cutoff box-score versions, records cutoff evidence for clean reconstructions, and reports missing historical evidence through `appearance_coverage`. `_threshold_metadata` now also selects and returns `incompleteHistory`, `missingEvidence`, and `missingEvidenceCount` alongside `scores`, `basis`, `basedThrough`, and `cutoff`, so cached/frozen incomplete grids are explicit in scorecard API responses. `evaluate()` already spreads the full grid metadata into `scoreThresholds`.
- Regression scenario verifies a grid that used `[12]` stays `[12]` after late correction and snapshot expiry when its cutoff evidence is retained, and a previously frozen grid remains identical. When a needed historical version is already gone, the grid reports `basis: "incomplete_history"`, `incompleteHistory: true`, fallback scores `[10.0, 20.0, 30.0]`, and the missing game/player/date in `missingEvidence`.

## Files changed

- `fantasy_projections/scorecard.py`
- `fantasy_projections/evaluation.py`
- `fantasy_projections/test_projections.py`
- `implementation/fix-scorecard-edge-cases-20261219-120053.md` — this report

No changes were made to `service.py` (existing schema already contains `appearance_coverage` and `scorecard_grid_evidence`), `plan/*.md`, shared research/implementation documents, other tracks, or the baseline. No schema migration was required.

## Handoff notes

### Task 5 schedule resolver seam

- Imported integration can pass `game_resolver=resolver` to `scorecard(...)`, `evaluate(...)`, or `update_scorecard(...)`.
- Resolver contract is documented in `_resolved_game_context`: `resolver(db, game_id, {"date": saved_date, "week": saved_week})` returns a mapping with optional `date`/`week` keys or a `(date, week)` pair; missing values fall back to stored values.
- Revision selection still uses stored revision issue times/lead hours and game IDs across all dates first. The resolver is applied afterwards: in `update_scorecard` it persists the canonical date/week on `scorecard_records`; in `scorecard` it is applied to the selected resolved record before date filters and to matching rows; in `evaluate` it sets candidate date/week in returned metrics blocks.
- Verified tipoff resolution and lead-time recalculation from saved `issuedAt` remain task 5 integration responsibilities; this seam only supplies canonical date/week so item 4 filtering works without changing existing snapshot/input behavior.

### Task 7 retention hook

- Pruning policy remains unchanged and off in this fix track (no retention flags or automatic policy added; `prune_appearance_revisions` still performs only the existing refresh-driven revision cleanup, now after preserving grid evidence).
- An opt-in task 7 maintenance path that removes box-score `appearance_revisions` should call `preserve_grid_evidence(db)` first (or call `prune_appearance_revisions` when applying the refresh rule) and must retain `scorecard_thresholds`, `scorecard_grid_evidence`, and `appearance_coverage`. Those three tables are sufficient to return frozen grids, clean cutoff evidence, or explicit incomplete-history reports after revisions expire.
- If task 7 later removes `scorecard_inputs` rows or snapshots, it should preserve frozen thresholds/evidence first; unknown unfrozen cutoffs can no longer be enumerated once both `scorecard_inputs` and snapshots no longer reference them.

## Verification

- `python3 -m unittest fantasy_projections.test_form fantasy_projections.test_projections -q` -> **Ran 71 tests in 0.478s — OK**.
- `python3 -m py_compile fantasy_projections/scorecard.py fantasy_projections/evaluation.py fantasy_projections/test_projections.py` -> compiled without error.
- Temporary baseline check: copied the frozen baseline package to a temp directory, replaced only `test_projections.py` with the new tests, and ran the four new test methods; all failed against the baseline (old-date status exclusion leak, stale DNP grade, missing cutoff evidence, missing `incompleteHistory` metadata). Temporary copies and databases under `/tmp/opencode/fix-*` were removed before returning.
- Bounded temporary-database probes confirmed the item 4/5/6 scenarios directly, including before/after snapshot deletion, `min_lead_hours=36` selection, resolver canonical date/week persistence, played -> DNP -> expiry -> played restoration, cutoff evidence storage before pruning, and explicit missing-evidence metadata.
