# D37 — Divide per-stat per-game rates by games with a valid observation

**Assignment:** D37 (corrective goal D; [dispatch brief](goal-corrective-d-dispatch-brief-20261225-181422.md), roadmap [`plan/next-model-improvements.md`](../plan/next-model-improvements.md) lines 280–286).
**Status:** implementation complete in isolated track; no main source/plan edits; no candidate activation.
**Baseline:** run stamp `20261225-181422`; `fantasy_projections/subagent_work/fantasy-projections-baseline-goal-corrective-d-20261225-181422`; source tree SHA-256 `06697e766a6374be93e3655c5ffb99e4ddad8584ca7fd5cb6f9cc7c8a43f36dd`; plan SHA-256 `6cc08c85175fe881e3dec80a80f9b50f1386d06a0ad0868242137db95885d178`.
**Track:** `fantasy_projections/subagent_work/fantasy-projections-track-goal-corrective-d37-20261225-181422`.
**Focused patch:** `implementation/goal-corrective-d37-patch-20261225-220310.diff` (SHA-256 `ef50af9adfe013c824e71a718e441e8474a4a33a60f45acfae50d603b58a15fb`; 2 changed files: 1 source hunk + 1 new test module).

## 1. Scope and defect fixed

**Observed before (baseline).** `history_aggregates.per_stat_samples` accumulated `total` only from entries whose field was present and finite, and set `sampleSize` / `missingGames` / `sampleMinutes` to the valid subset, but computed `perGame` as `round(total / len(valid_entries), 2)` using all positive-minute played entries. A partial field total was therefore divided by appearances that did not report the field, treating missing observations as zeros and understating the per-game average. For the roadmap reproduction (two verified played 30-minute rows, first `ast=6`, second with `ast` omitted), `role_comparison` reported `recent.perStat.ast = {sampleSize: 1, missingGames: 1, total: 6.0, perGame: 3.0, per36: 7.2}` instead of `perGame: 6.0`; a field missing from every row reported `perGame: 0.0` instead of `None`.

**Expected/after.** `perGame` uses the same valid-observation denominator as `sampleSize`, `sampleMinutes` and `per36`: `round(total / sample_size, 2)` when `sample_size > 0`, otherwise `None`. `sampleSize`, `missingGames`, `sampleMinutes`, `total` and `per36` semantics and the separate score-cohort denominators (`authoritativeGames`, `provisionalGames`, `unavailableScoreGames`, FPTS totals and per-36 values) are unchanged.

**Reproduction probe** (run from the baseline root, then from the track root after the fix):

```python
# /tmp/opencode/d37-probe.py (synthetic contract-only probe)
import json
from fantasy_projections import player_outputs
from fantasy_projections.test_grading_consumers import SELECTED_WEIGHTS, row_for

first = row_for("2026-12-01", "g1", minutes=30.0)
first["ast"] = 6
second = row_for("2026-12-02", "g2", minutes=30.0)
del second["ast"]
role = player_outputs.role_comparison(
    [first, second], SELECTED_WEIGHTS,
    as_of="2026-12-03T12:00:00+00:00", cutoff_date="2026-12-03")
recent = role["recent"]
print("playedGames", recent["playedGames"])
print("ast", json.dumps(recent["perStat"]["ast"], sort_keys=True))
print("pts", json.dumps(recent["perStat"]["pts"], sort_keys=True))
```

Command:

```bash
cd <baseline-or-track-root>
OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 NUMEXPR_NUM_THREADS=2 \
PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=. \
/home/aether/Documents/fantasy/fantasy-projections/fantasy_projections/.venv/bin/python \
/tmp/opencode/d37-probe.py
```

Before (baseline):

```text
playedGames 2
ast {"missingGames": 1, "per36": 7.2, "perGame": 3.0, "sampleMinutes": 30.0, "sampleSize": 1, "total": 6.0}
pts {"missingGames": 0, "per36": 28.8, "perGame": 24.0, "sampleMinutes": 60.0, "sampleSize": 2, "total": 48.0}
```

After (track):

```text
playedGames 2
ast {"missingGames": 1, "per36": 7.2, "perGame": 6.0, "sampleMinutes": 30.0, "sampleSize": 1, "total": 6.0}
pts {"missingGames": 0, "per36": 28.8, "perGame": 24.0, "sampleMinutes": 60.0, "sampleSize": 2, "total": 48.0}
```

**Implemented.** Changed the `perGame` denominator in `history_aggregates.per_stat_samples` from `len(valid_entries)` to `sample_size` (with `None` when `sample_size == 0`). Audited its role-comparison consumers in `player_outputs._window` and `_evidence`: `_window` embeds `stats["perStat"]` verbatim for `recent` and `prior`, `_evidence` uses only `observedAttempts`/`attemptSampleSize` (which already derive from valid `fga`/`fta` samples) for `pooledPrior`/`allObserved`/`observedVersusPooled`, and no consumer recomputes `perGame`; therefore no `player_outputs.py` edit was required.

## 2. Changed files

| Path | Change |
| --- | --- |
| `fantasy_projections/history_aggregates.py` | `per_stat_samples`: compute `perGame` as `round(total / sample_size, 2)` when `sample_size > 0`, else `None` (was `total / len(valid_entries)`). |
| `fantasy_projections/test_d37_per_stat_denominator.py` | New focused regression suite (10 tests) covering helper, all stat fields/windows, invalid/negative counts, mixed score cohorts, minutes denominator, and `service.player_history` + HTTP API history response integration. |

No fixture files, schema files, migrations, `player_outputs.py`, `plan/` or main files were changed.

## 3. Implementation contract

- Identifier unchanged: `history_aggregates.per_stat_samples(entries)`; output keys unchanged (`perStat`, `conversion`, `observedAttempts`, `attemptSampleSize`); per-field keys unchanged (`sampleSize`, `missingGames`, `sampleMinutes`, `total`, `perGame`, `per36`). No version bump: `HISTORY_AGGREGATES_VERSION` remains `c15b-history-aggregates-1` and `ROLE_COMPARISON_VERSION` unchanged.
- `perStat[field].perGame` = `round(total / sample_size, 2)` when `sample_size > 0`, otherwise `None` (never `0.0` for an unobserved field). `sampleSize` counts positive-minute played entries whose field is present and finite (existing valid-stat rules; invalid/nonfinite/negative counts are excluded by existing `classify_aggregate_row`/`_valid_stats` rules and remain in `invalidStats`). `missingGames = len(valid_entries) - sampleSize`; `sampleMinutes` sums minutes only over valid field observations; `total` is rounded to 2 decimals; `per36 = round(36 * total / sampleMinutes, 2)` when `sampleMinutes > 0`, else `None`.
- All 13 counting fields (`pts`, `fgm`, `fga`, `fg3m`, `fg3a`, `ftm`, `fta`, `oreb`, `dreb`, `ast`, `stl`, `blk`, `tov`) follow the same rule across `recent`, `prior`, and underlying `allObserved`/`pooledPrior` evidence calculations. A missing field in one row does not exclude that appearance from other valid fields or from the played sample.
- Edge behaviour: empty entries yield `sampleSize=0`, `missingGames=0`, `sampleMinutes=0.0`, `total=0.0`, `perGame=None`, `per36=None`; zero/negative-minute entries are excluded from `valid_entries` as before; a field absent from every valid appearance yields `perGame=None`, `per36=None` with `missingGames` equal to valid played appearances.
- No database schema change or migration was added.

## 4. Verification commands and results

All commands run from the track root unless noted, with pinned Python `/home/aether/Documents/fantasy/fantasy-projections/fantasy_projections/.venv/bin/python` and `OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 NUMEXPR_NUM_THREADS=2 PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=.`.

- New regression module: `python -m unittest fantasy_projections.test_d37_per_stat_denominator -v` → **Ran 10 tests, OK**.
- Same test module copied into a fresh baseline copy (`/tmp/opencode/d37-baseline-check`) → **Ran 10 tests, FAILED (failures=7)** (expected: baseline returns `perGame: 3.0` vs expected `6.0`, proving the regression catches the defect).
- Focused related modules: `python -m unittest fantasy_projections.test_d37_per_stat_denominator fantasy_projections.test_history_aggregates_c15b fantasy_projections.test_history_window fantasy_projections.test_c15a_history_participation fantasy_projections.test_role_event_revisions` → **Ran 52 tests, OK (skipped=2)** (existing optional skips).
- `python -m unittest fantasy_projections.test_form` → **Ran 57 tests, OK** (covers `service.player_history`, role comparison, restrictions and history API/service consumers).
- `python -m unittest fantasy_projections.test_projections` → **Ran 131 tests, OK** (covers role comparison windows, player history lookup and HTTP API history route).
- Static: `python -m py_compile fantasy_projections/*.py` → `PY_COMPILE_ALL_OK`.
- Patch generation: `make_patch.py <baseline> <track> implementation/goal-corrective-d37-patch-20261225-220310.diff` → 2 changed files.
- Patch apply verification on fresh baseline copy `/tmp/opencode/d37-applycheck`: `git apply --check <patch>` → `APPLY_CHECK_OK`; `git apply <patch>` + `diff -r --exclude='__pycache__' fantasy_projections <track>/fantasy_projections` → `DIFF_TRACK_MATCH`.
- Patch SHA-256: `ef50af9adfe013c824e71a718e441e8474a4a33a60f45acfae50d603b58a15fb`.
- Main DB SHA-256 `f548e75e8bcf843764383670bcb01f878059915d5e4576bc40f0d13901cf01b3` and main backup SHA-256 `0b3f8b7a8205bc03312904da81fcfafc675606450a8d447ca5ff39330f621987` unchanged (read-only check only; no writes/migrations/refresh).

## 5. Regression coverage

Synthetic contract-only fixtures (`test_d37_per_stat_denominator.py`):

1. **Roadmap reproduction / one row missing one field** — two verified played 30-minute rows with `ast=6` and `ast` omitted: `recent.perStat.ast` exact dict `{sampleSize: 1, missingGames: 1, sampleMinutes: 30.0, total: 6.0, perGame: 6.0, per36: 7.2}`; neighbor `pts` remains `sampleSize: 2`, `perGame: 20.0`; helper and `role_comparison` agree.
2. **Control — all fields in every appearance** — all 13 fields report `sampleSize=3`, `missingGames=0`, exact totals/per-game/per-36; score-cohort games/FPTS totals/per-36 unchanged.
3. **Field missing from every row** — `perGame=None` (not `0.0`), `per36=None`, `total=0.0`, `missingGames=playedGames`; empty entries and direct helper also return `None`.
4. **Multiple missing fields in different games** — independent per-field sample sizes (`ast`, `stl`, `blk`) with valid neighbor counts retained; every field asserts `missingGames = playedGames - sampleSize` and `perGame * sampleSize == total` when observed.
5. **Invalid/nonfinite/negative counts** — `ast=-2`, `NaN`, and nonnumeric `"bad"` handled by existing invalid-field rules: row remains verified played, `ast` moves to `invalidStats`, valid neighbor row supplies `sampleSize=1`, `missingGames=3`, `perGame=6.0`; score cohorts authoritative=1/unavailable=3; JSON finite.
6. **Mixed authoritative/provisional/unavailable score cohorts** — valid `ast` observations from all three rows counted once (`sampleSize=3`, `total=18.0`, `perGame=6.0`, `sampleMinutes=90.0`); cohort game counts, minutes, FPTS totals and per-36 values unchanged.
7. **20/30/10-minute valid subset with a 40-minute row missing the field** — `ast` uses `sampleMinutes=60.0`, `perGame=2.0`, `per36=3.6` (not `36*6/100`); full-window `totalMinutes=100.0`; neighbor field still uses 100 minutes.
8. **All 13 fields and all role windows** — 35-row fixture with missing fields distributed across early (all-observed), prior-20 and recent-8 windows: every field in `recent`/`prior` matches exact expected valid denominator, `perGame * sampleSize == total`, `missingGames = playedGames - sampleSize`; direct all-35 helper matches; `pooledPrior.windows.*` / `pooledPrior.allObserved` / `observedVersusPooled.*` audited and `validStatSamples` (fga/fta) equals valid sample sizes.
9. **Empty rows and nonpositive minutes** — empty role result returns `None` per-game/per-36; zero/negative-minute entries excluded from valid denominators.
10. **Public service/API integration** — temporary SQLite DB with saved appearances and snapshot; `service.player_history` returns `roleComparison.recent.perStat.ast` with `perGame=6.0`; local HTTP handler `GET /api/v1/leagues/1/players/1627750/history` returns HTTP 200 and the same `perStat` values.

## 6. Limitations, handoff and merge instructions

- **Dependency — D20/history-window owner.** D37 was implemented from the frozen D baseline against the documented contract; D20's unknown-minutes code is not in this track and was not implemented here. Shared file overlap is `fantasy_projections/history_aggregates.py` (single hunk in `per_stat_samples`) and consumer behaviour in `player_outputs.role_comparison`/`_window` (not edited by D37). Recommended integration order: merge D20's unknown-minutes/history-window changes first (or reconcile at function level), apply D37's 3-line hunk to `per_stat_samples`, then rerun D37 tests plus D20 tests and role-comparison/history API responses (`test_history_aggregates_c15b`, `test_history_window`, `test_form`, `test_projections`) on fixtures that combine missing-field denominators with D20 unknown-minutes cases. No other assignment's code is required for D37's helper fix; the patch applies cleanly to the frozen baseline.
- **Schema/migration:** none added; existing `snapshots`/`appearances` schema reused. No version bump required for this pure reporting denominator correction.
- **Coordinator checks:** run the full suite, verify `history_aggregates.py` merge collision with D20, inspect role-comparison/history API JSON responses, and confirm no forecast distributions/scoring outputs changed (only per-stat `perGame` reporting fields).
- **Portable reproduction command** (from integrated source root, pinned Python/PYTHONPATH):
  ```bash
  OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 NUMEXPR_NUM_THREADS=2 \
  PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=. <pinned-python> -m unittest \
  fantasy_projections.test_d37_per_stat_denominator -v
  ```
  Or with the inline probe from §1: expect `recent.perStat.ast.perGame == 6.0` and `recent.perStat.ast.sampleSize == 1`.
- **Limitations:** synthetic/contract-only fixtures only; no real-data or network verification was required or performed. Role-comparison `allObserved`/`pooledPrior` windows do not emit per-game per-stat fields (they expose `scoreEvidence.validStatSamples` for `fga`/`fta`), so D37 audited their existing valid-sample values and did not add API fields. `perGame` retains its existing 2-decimal rounding.

Only this report and the focused patch were written in main `implementation/`; no main source, plan, DB, backup, frozen baseline or other-track edits were made. Temporary scratch paths `/tmp/opencode/d37-*` were removed after verification.
