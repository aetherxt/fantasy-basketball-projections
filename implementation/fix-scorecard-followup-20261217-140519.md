# Follow-up prospective scorecard audit fixes

- Documentation timestamp: `2026-12-17 22:05:19 HKT` (`20261217-220519`)
- Source plan: [To fix](../plan/next-model-improvements-legacy.md#completed-corrective-items), follow-up numbered fixes 1–3 (the "Evidence needed before using form signals in Lock-In" section remains advisory, not a numbered fix)
- Earlier report (left intact): [Role/form and prospective scorecard audit fixes](fix-role-form-scorecard-20261217-133819.md)
- Production database: not opened for writes; `data/player-projections.sqlite3` remained at SHA-256 `9227229d832aac1db2bb340a8b8c070356d2064efcc167996cfef641444fd5bf`

## Summary

All three follow-up fixes are implemented, covered by regression tests, and documented. The combined test command passes **67 tests**:

```sh
python3 -m unittest fantasy_projections.test_form fantasy_projections.test_projections -q
# Ran 67 tests in 0.445s — OK
```

At the time of the run this includes 33 form tests, 24 `ProjectionTest` tests (three new follow-up regressions), and 10 joint/opportunity tests present in the workspace.

| Fix | Implementation | Regression coverage |
| ---: | --- | --- |
| 1 | `scorecard.py` persists excluded status revisions and applies latest-revision status exclusion in scorecard paths; `evaluation.py` uses the shared retained-revision scan | `test_official_status_revision_excludes_older_forecast_before_and_after_expiry` |
| 2 | `scorecard.py` resolves each appearance to its cutoff-time version through `appearances` and `appearance_revisions` | `test_threshold_grid_uses_box_score_version_known_at_cutoff` |
| 3 | `scorecard.py` matching searches retained eligible revisions, prefers common origins, reports spread; `evaluation.py` supplies retained candidates while individual summaries stay latest-only | `test_matched_comparisons_search_retained_revisions_for_comparable_leads` plus existing `test_matched_comparisons_require_comparable_lead_times` |

## Fix details

### 1. Preserve official status exclusions after snapshot expiry

- `_persist_snapshot_inputs` now persists every pre-tip revision that has a `forecastBasis`, not only `assumes_playing`. Excluded statuses (notably `official_status_zero`) are stored in `scorecard_inputs` with their status, `issued_at`/lead time and empty draws/quantiles when no draws exist. `pendingInputs` counts only `assumes_playing` inputs.
- Direct evaluation's shared `_scan_revisions` reads persisted non-playing revisions through `_input_revisions`; scorecard loading combines `scorecard_records` with persisted non-playing revision markers.
- In both paths, the latest revision per player/game/model/scoring that meets the requested lead cutoff is selected first, and its status exclusion is applied afterwards. A newer `official_status_zero` therefore suppresses an older played forecast both while snapshots are present and after they expire; a 36-hour minimum filters out the 2-hour status revision and selects the 120-hour played forecast when its verified final exists.
- Matching uses only played revisions whose latest eligible revision was not excluded by status.

### 2. Use the box-score version known at the threshold cutoff

- `_appearance_at_cutoff` uses the current `appearances` row when `known_from` is available by the grid cutoff. Otherwise it searches `appearance_revisions` for the retained version whose interval covers the cutoff (`known_from <= cutoff < known_until`). An appearance first published after the cutoff has no matching version and is excluded.
- Recomputed grids therefore use corrections already published by the cutoff, ignore corrections published later, and leave a newly reconstructed grid unchanged after late corrections. Stored grids remain frozen once published.

### 3. Search retained revisions for comparable model forecasts

- `_load_record_bundle` (scorecard) and `_scan_revisions` (direct evaluation) return both the latest eligible revision per model/player-game for individual model summaries and all retained played revisions meeting the requested lead cutoff for comparison matching.
- `_match_rows_by_model` searches all retained revisions per model/player-game. It prefers a set sharing a common `issued_at` forecast origin when one exists; otherwise it selects the comparable combination inside the 24-hour window with the smallest lead spread (tie-breaking toward later issued revisions). It returns the selected row per model and key and reports the maximum lead spread in `maxMatchedLeadDifferenceHours` alongside `leadTimeWindowHours`, matched counts and `excludedForLeadMismatch`.
- Individual model summaries still use the latest eligible revision per model. The existing near-tip versus five-day-out-only player-game remains unmatched.

## Files changed

- `fantasy_projections/scorecard.py`
- `fantasy_projections/evaluation.py`
- `fantasy_projections/test_projections.py`
- `implementation/task-1-scorecard-first-pass-20261216-142034.md`
- `README.md`
- `usage.md`
- `implementation/fix-scorecard-followup-20261217-140519.md` — this report

## Verification

- `python3 -m unittest fantasy_projections.test_projections.ProjectionTest -q`: 24 tests pass.
- `python3 -m unittest fantasy_projections.test_form fantasy_projections.test_projections -q`: 67 tests pass.
- Temporary read-only copy validation against `data/player-projections.sqlite3` completed without error: league `1411448359499075584` reports scorecard `recordCount: 0` and evaluation metrics with `unmatchedFinals: 598`, `statusZeroExcluded: 15`, `nonAppearancesExcluded: 0`; production database hash unchanged before and after.
- Follow-up regression checks match the plan criteria:
  - default scorecard and evaluation exclude the 2-hour `official_status_zero` revision before and after snapshot deletion; `min_lead_hours=36` selects the 120-hour played forecast;
  - post-cutoff box-score correction leaves a newly reconstructed grid unchanged, pre-cutoff correction supplies the revised score, and a post-cutoff first-published appearance is excluded;
  - both endpoints find the one-hour-apart retained pair despite a newer near-tip revision, keep latest-only individual summaries, and report a 1.0-hour spread; near-tip versus five-day-out-only remains unmatched.
