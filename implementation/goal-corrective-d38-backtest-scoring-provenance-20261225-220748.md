# D38 — Report backtest scoring provenance from origins that actually used the snapshot

**Assignment:** D38 (corrective goal D; [assignment](../plan/next-model-improvements.md#d38--report-backtest-scoring-provenance-from-origins-that-actually-used-the-snapshot), [dispatch brief](goal-corrective-d-dispatch-brief-20261225-181422.md)).
**Status:** implementation complete in isolated track; no main source/plan edits; no candidate activation; synthetic/temporary-database contract verification only.
**Baseline:** run stamp `20261225-181422`, baseline `fantasy_projections/subagent_work/fantasy-projections-baseline-goal-corrective-d-20261225-181422`, source tree SHA-256 `06697e766a6374be93e3655c5ffb99e4ddad8584ca7fd5cb6f9cc7c8a43f36dd`, plan SHA-256 `6cc08c85175fe881e3dec80a80f9b50f1386d06a0ad0868242137db95885d178`.
**Track:** `fantasy_projections/subagent_work/fantasy-projections-track-goal-corrective-d38-20261225-181422`.
**Focused patch:** `implementation/goal-corrective-d38-patch-20261225-220748.diff` (SHA-256 `d8a9eacb77f0ec076c6b032fbe3a55b571c59786901234e5bc27eb6db235ba7b`; 3 changed files).

## 1. Scope and defect fixed

Before D38, `backtest.run` derived both snapshot provenance flags from the snapshot payload and the mere emptiness of `origins_used`, not from what happened at each evaluated origin:

```python
"snapshotUsedAtOrigin": bool(snapshot_issued is not None and snapshot.get("scoringWeights")),
"snapshotScoringExcludedWhenLaterThanOrigin": bool(
    snapshot_issued is not None and snapshot.get("scoringWeights") and not origins_used),
```

With one player's 30 played games (Jan 1 every 2 days through Feb 28, `limit=3`, `lead_days=1`) and a snapshot issued `2026-03-10T12:00:00+00:00` with `scoringWeights`, every evaluated origin is in February and each origin used `predeclared_default_fallback`, yet the report claimed the snapshot was used and not excluded.

Reproduction probe (`/tmp/opencode/d38-repro.py`, synthetic temp SQLite DB seeded with `test_replay_origin.make_row`/`team_fixture_rows` for 30 games, command run from the baseline and track roots):

```bash
OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 NUMEXPR_NUM_THREADS=2 \
PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=. \
/home/aether/Documents/fantasy/fantasy-projections/fantasy_projections/.venv/bin/python /tmp/opencode/d38-repro.py
```

Before (baseline):

```text
cases: 3
caseIds: ['2026-02-23T12:00:00+00:00|2026-02-24|p0|g27', '2026-02-25T12:00:00+00:00|2026-02-26|p0|g28', '2026-02-27T12:00:00+00:00|2026-02-28|p0|g29']
scoringSources: ['predeclared_default_fallback', 'predeclared_default_fallback', 'predeclared_default_fallback']
origins: ['2026-02-23T12:00:00+00:00', '2026-02-25T12:00:00+00:00', '2026-02-27T12:00:00+00:00']
snapshotUsedAtOrigin: True
snapshotScoringExcludedWhenLaterThanOrigin: False
models: ['empirical', 'ensemble', 'game_totals', 'quarter']
```

After (track):

```text
cases: 3
caseIds: ['2026-02-23T12:00:00+00:00|2026-02-24|p0|g27', '2026-02-25T12:00:00+00:00|2026-02-26|p0|g28', '2026-02-27T12:00:00+00:00|2026-02-28|p0|g29']
scoringSources: ['predeclared_default_fallback', 'predeclared_default_fallback', 'predeclared_default_fallback']
origins: ['2026-02-23T12:00:00+00:00', '2026-02-25T12:00:00+00:00', '2026-02-27T12:00:00+00:00']
snapshotUsedAtOrigin: False
snapshotScoringExcludedWhenLaterThanOrigin: True
models: ['empirical', 'ensemble', 'game_totals', 'quarter']
```

Implemented in `backtest.run`: per-origin recording of whether snapshot weights were requested, timing-eligible (`snapshot_issued <= origin`) and actually applied; derived top-level flags from the per-origin outcomes; and added an explicit summary with counts, origin lists and a reason token. The actual weighting decision, evidence construction, outcome cut, modes, seeds, cases and metrics are unchanged.

## 2. Changed files

| Path | Change |
| --- | --- |
| `fantasy_projections/backtest.py` | Computes per-origin snapshot-scoring request/eligibility/application state and status; derives corrected `snapshotUsedAtOrigin`/`snapshotScoringExcludedWhenLaterThanOrigin`; adds `snapshotScoringRequested` and `snapshotScoringSummary` (counts, origin lists, reason). |
| `fantasy_projections/test_d38_backtest_provenance.py` (new) | 8 focused synthetic tests through `backtest.run` (a–e, empty origins, missing/invalid `issuedAt`, unchanged fixture metrics/case IDs, CLI integration). |
| `fantasy_projections/test_replay_origin.py` | Added D38 provenance assertions to existing `test_backtest_origin_known_lead_and_case_ids` (the 30-game February-origin fixture). |

No schema migration or database table/column change was added. No fixture files were changed.

## 3. Implementation contract

Per-origin record in `report["provenance"]["origins"][]` (additive fields; existing fields unchanged):

- `snapshotScoringRequested`: boolean, `bool(snapshot.get("scoringWeights"))` at report scope.
- `snapshotScoringEligible`: boolean, `snapshot_issued is not None and snapshot_issued <= origin` (parsed UTC issuance, origin at 12:00 UTC for the origin day). It describes snapshot timing eligibility, independent of whether weights were requested.
- `scoringWeightsApplied`: boolean, true only when the origin actually received the passed snapshot weights (requested and eligible), in which case `scoringSource` is `backtest_snapshot_known_at_origin`.
- `snapshotScoringStatus`: one of `"applied"`, `"excluded_later_than_origin"` (weights requested and `snapshot_issued > origin`), `"excluded_snapshot_issued_at_unavailable"` (weights requested but `issuedAt` missing/unparseable), `"not_requested"` (no truthy `scoringWeights`).

Top-level additions and corrected fields in `report["provenance"]`:

- `snapshotUsedAtOrigin`: `true` iff at least one evaluated origin has `scoringWeightsApplied == true`.
- `snapshotScoringExcludedWhenLaterThanOrigin`: `true` iff snapshot weights were requested and at least one evaluated origin has `snapshotScoringStatus == "excluded_later_than_origin"`.
- `snapshotScoringRequested`: boolean request flag.
- `snapshotScoringSummary`: `{requested, snapshotIssuedAt, snapshotIssuedAtRaw, evaluatedOriginCount, appliedOriginCount, excludedLaterThanOriginCount, otherFallbackOriginCount, appliedOrigins, excludedLaterThanOriginOrigins, otherFallbackOrigins, reason}`. Origin lists contain the origin ISO timestamps from `origins[]` in evaluation order; the three origin categories partition evaluated origins (`applied` + `laterThanOrigin` + `otherFallback == evaluated`). `otherFallbackOrigins` holds origins with `not_requested` or `excluded_snapshot_issued_at_unavailable`.
- `snapshotScoringSummary.reason` tokens: `NO_EVALUATED_ORIGINS`, `APPLIED_AT_ALL_ORIGINS`, `EXCLUDED_LATER_THAN_ORIGIN_AT_ALL_ORIGINS`, `MIXED_APPLIED_AND_EXCLUDED_LATER_THAN_ORIGIN`, `EXCLUDED_OTHER_FALLBACK_AT_ALL_ORIGINS`, `SNAPSHOT_SCORING_WEIGHTS_NOT_PROVIDED`.

Edge behavior:

- No evaluated origins (empty players or no rows passing the existing outcome cut): both flags `false`, all counts `0`, all lists `[]`, `reason: "NO_EVALUATED_ORIGINS"`.
- Snapshot without `scoringWeights`: both flags `false`; origins report `snapshotScoringStatus: "not_requested"` and their actual fallback/origin-known `scoringSource`; reason `SNAPSHOT_SCORING_WEIGHTS_NOT_PROVIDED`.
- Snapshot with `scoringWeights` but missing/invalid `issuedAt`: both flags `false`; origins report `excluded_snapshot_issued_at_unavailable`; `snapshotScoringSummary.otherFallbackOrigins` lists them; reason `EXCLUDED_OTHER_FALLBACK_AT_ALL_ORIGINS`.
- Origin-known league scoring (`scoringSource: "origin_snapshot"` from a saved origin-eligible snapshot) remains reported separately; snapshot flags reflect only whether the passed snapshot's weights were applied/excluded.
- Existing weighting decision and cut (`rows date < snapshot issuedAt UTC date`) are intentionally unchanged. Consequently, with CLI-valid non-negative `lead_days`, an evaluated target row always predates the passed snapshot's issuance date, so `backtest_snapshot_known_at_origin` application is only reachable when `lead_days` is negative; the regression tests for applied/mixed usage use `backtest.run(..., lead_days=-7/-5)` to exercise the existing branch without changing production behavior or cases.

## 4. Verification commands and results

All commands used the pinned Python `/home/aether/Documents/fantasy/fantasy-projections/fantasy_projections/.venv/bin/python` with `OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 NUMEXPR_NUM_THREADS=2 PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=.` from the track root.

- Static compile: `python -m py_compile fantasy_projections/backtest.py fantasy_projections/test_replay_origin.py fantasy_projections/test_d38_backtest_provenance.py` → exit 0 (`PY_COMPILE_OK`).
- New focused regression module: `python -m unittest fantasy_projections.test_d38_backtest_provenance -v` → 8 tests, 8 pass (`OK`).
- Closest existing modules (combined): `python -m unittest fantasy_projections.test_replay_origin fantasy_projections.test_thresholds fantasy_projections.test_c24_league_season_scope` → 62 tests, 62 pass (`OK`), individually `test_replay_origin` 26/26, `test_thresholds` 20/20, `test_c24_league_season_scope` 16/16.
- Patch apply check on a fresh baseline copy: `git apply --check implementation/goal-corrective-d38-patch-20261225-220748.diff` → exit 0 with no output; `git apply` then `diff -r -x __pycache__` against the track → `TREE_MATCH_OK`.
- Baseline source immutability: manifest hash check over all `sourceFiles` → 0 mismatches; main DB SHA-256 `f548e75e8bcf843764383670bcb01f878059915d5e4576bc40f0d13901cf01b3`, backup `0b3f8b7a8205bc03312904da81fcfafc675606450a8d447ca5ff39330f621987`, plan `6cc08c85175fe881e3dec80a80f9b50f1386d06a0ad0868242137db95885d178` unchanged.
- Existing fixture preservation: new test asserts the baseline fixture's exact `caseIds`, `cases=3`, `quarterEligibleCases=3`, `skippedChangedTeam=0`, per-mode metric fields, full `models` JSON SHA-256 (`d6c6b366c25362f96745de2d5d6b828aff62700000d6de5ef804bb22bfa0debc`), exclusions and approximations are unchanged.

## 5. Regression coverage

| Assignment requirement | Coverage in `test_d38_backtest_provenance.py` / `test_replay_origin.py` |
| --- | --- |
| (a) Snapshot issued after every origin | `test_snapshot_issued_after_every_origin_reports_excluded` and existing `test_backtest_origin_known_lead_and_case_ids`: all 3 origins `excluded_later_than_origin`, fallback `scoringSource`, `snapshotUsedAtOrigin=false`, excluded flag `true`, summary counts/lists exact. |
| (b) Snapshot issued before every origin | `test_snapshot_issued_before_every_origin_applies_all_origins`: all 3 origins `applied`, `scoringSource=backtest_snapshot_known_at_origin`, `scoringWeightsApplied=true`, `snapshotUsedAtOrigin=true`, excluded flag `false`. |
| (c) Snapshot issued between origins | `test_snapshot_issued_between_origins_reports_mixed_usage`: one later-than-origin origin and two applied origins; report lists and statuses match; both top flags `true`; reason `MIXED_APPLIED_AND_EXCLUDED_LATER_THAN_ORIGIN`. |
| (d) Snapshot without `scoringWeights` | `test_snapshot_without_weights_and_missing_issued_at_are_fallback`: both flags `false`, all origins `not_requested`/fallback `scoringSource`, summary reason; also missing/invalid `issuedAt` with weights requested remains other-fallback (not later-than-origin). |
| (e) Origin-known league scoring available | `test_origin_known_league_scoring_keeps_snapshot_flags_separate`: saved origin snapshot produces `scoringSource=origin_snapshot` while passed-snapshot flags reflect later exclusion or no request. |
| Empty evaluated origins | `test_empty_evaluated_origins_report_reason_and_false_flags`: empty players and cut-excluded snapshot both yield zero origins, false flags and `NO_EVALUATED_ORIGINS`. |
| Unchanged case IDs, cases, metrics, ablation | `test_existing_fixture_cases_metrics_and_ablation_unchanged`: baselines captured from unmodified baseline fixture. |
| Public entry point | `test_cli_backtest_reports_later_than_origin_provenance`: `python -m fantasy_projections backtest --league ... --player p0 --games 3 --lead-days 1` on a temporary saved-snapshot DB returns JSON with corrected flags and per-origin statuses. |

## 6. Limitations, handoff and merge instructions

- **D07/D12 dependency and naming contract:** D38 is implemented against the baseline snapshot timestamp field `issuedAt` and the existing `snapshot_issued <= origin` decision. Coordinate with D07 (canonical UTC ordering) and D12 (forecast cutoff vs publication availability): if D12 introduces distinct publication/cutoff fields on snapshots or changes which timestamp represents origin-available scoring, the coordinator must update the single eligibility predicate in `backtest.run` consistently and keep the additive provenance field names documented in §3. No D07/D12 code is implemented here.
- **Merge order/collisions:** pure `backtest.py` reporting change; merge independently. Shared-file collision points: `backtest.py` `run` (lines around snapshot variables, `context_for`, and returned `provenance`) and `test_replay_origin.py::OriginTimeAndArtifactTest.test_backtest_origin_known_lead_and_case_ids`. Preserve additive fields if other D tracks touch `backtest.py`; rerun `test_replay_origin`, `test_thresholds`, `test_c24_league_season_scope` and the new D38 module after integration.
- **Existing cut behavior preserved:** `backtest.run` still filters outcome rows to `date < snapshot issuedAt UTC date`, so with non-negative `lead_days` the snapshot-applied branch is unreachable through `backtest.run`; negative `lead_days` is accepted by `backtest.run` (though rejected by the CLI's `0..14` validation) and is used only in tests to exercise the existing applied/mixed branch. Changing the cut was explicitly out of scope because it would change cases/metrics. If a later assignment changes the cut contract, revisit these tests' lead-day fixtures and record the timing convention with D07/D12.
- **Synthetic coverage only:** all tests use temporary synthetic SQLite databases; no real DB/main data was used or modified. No candidate fit/activation, model version or scoring version changed; `activationAllowed` status is untouched.
- **Portable reproduction command:**

```bash
cd fantasy_projections/subagent_work/fantasy-projections-track-goal-corrective-d38-20261225-181422
OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 NUMEXPR_NUM_THREADS=2 \
PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=. \
/home/aether/Documents/fantasy/fantasy-projections/fantasy_projections/.venv/bin/python \
  -m unittest fantasy_projections.test_d38_backtest_provenance -v
```

- **Cleanup:** `/tmp/opencode/d38-repro.py`, `/tmp/opencode/d38-capture.py`, `/tmp/opencode/d38-baseline-capture.json`, `/tmp/opencode/d38-applycheck` and track `__pycache__` removed; main DB, backup, plan, baseline source hashes and other tracks untouched.

Only the report (`implementation/goal-corrective-d38-backtest-scoring-provenance-20261225-220748.md`) and patch (`implementation/goal-corrective-d38-patch-20261225-220748.diff`) were written in main `implementation/`; no main source, plan, DB, baseline, tool, or other-track edits were made.
