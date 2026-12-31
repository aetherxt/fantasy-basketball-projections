# Runbook addendum — Part II.2 robust workload diagnostic

Lead owns `plan/runbook.md`; this note records the commands for the Part II.2
evidence. Nothing here changes serving defaults or activates a candidate
(`activationAllowed=false`; `retrospective_diagnostic` only).

## Reproduce the diagnostic

```sh
cd /home/aether/Documents/fantasy/fantasy-projections

# 1. Focused tests (18 tests; synthetic injections + real episode-grade fixture)
PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 model/.venv/bin/python -m unittest \
  model.test_challenger_robust_workload

# 2. Frozen fit + bounded diagnostic + store + scorecard + episode grade
#    Deterministic; removes nothing outside its own output dir. Delete store/ and
#    scorecard/ first for a clean append (the store rejects conflicting re-appends).
rm -rf implementation/prospective-2027/part-2-task-2/store \
       implementation/prospective-2027/part-2-task-2/scorecard
PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 model/.venv/bin/python \
  implementation/prospective-2027/part-2-task-2/run_diagnostic.py
```

Runtime ≈ 150 s single process (fit 8 s, simulation 90 s, loader verification
25 s, episode grade <2 s), peak memory <1 GB, evidence dir ≈ 31 MB. Re-run
with `--skip-fit` to reuse `robust-params.json` (same slices, same seeds);
`--skip-loader-verification` or `--skip-episode-grade` for faster subsets.

## Read the evidence

- `run-summary.json` — inputs/slices/fit/simulation/contrasts/episode/accuracy/timings + artifact hashes.
- `scorecard/scorecard.json` + `scorecard-tables.md` — paired scorecard from `prospective_eval.evaluate_store` (control `recent_workload`, candidates `recent_workload_rebuilt`, `robust_workload`).
- `episode-summary.json` / `episode-grade.json` / `episode-alerts.jsonl` — real Part I.2 episode grade on the one-step forecast export.
- `per-game-accuracy.json` — minutes/opportunity accuracy over 1,062 verified played outcomes.
- `trigger-summary.json`, `history-loader-verification.json`, `robust-params.json` (incl. 108-row fit grid).
- Report: `implementation/part-2-task-2-robust-workload-20261230-203027.md`; handoff: `implementation/prospective-2027/part-2-task-2/handoff.md`.

## Reuse the adapter (II.3 / II.5 / controls)

```python
from model import challenger_robust_workload as rw
params = rw.load_params()  # frozen robust-params.json
profile = rw.build_robust_profile(rows_origin_known, target_day, team, prior_pool, params)
fc = rw.forecast_profile(profile, player_id=pid, team=team,
                         game={"gameId": gid, "targetDate": target_day}, seed=case_seed)
```

`params` sha256 `ad6a88483e68…`; module sha256 at freeze `aa7ba816…`. Do not fit
or edit `robust-params.json` for a comparison against the reported numbers; a
new fit is a new protocol version. The store is diagnostic-only and must not be
registered as serving/release evidence.

## Corrections log

- **2026-12-31 — independent review corrections applied** ([review-ii1-ii4.md](../coordinator/review-ii1-ii4.md) §3.2; verdict pass-with-findings, do-not-advance/keep-control unchanged). Report `implementation/part-2-task-2-robust-workload-20261230-203027.md` and `handoff.md` corrected: (1) §5 FPTS median MAE Δ for `robust − recent` set to `+0.02965`, week-block `[−0.05559,+0.07670]`, player-cluster `[−0.02035,+0.08124]` (both include zero; the old `+0.07220` cell was the minutes-medMAE intervals, which belong to the minutes row `+0.07029`); (2) fit prose: minutes MAE improves on both folds, opportunity MAE worsens on both folds, fit objective gain is minutes-only and validation combined objective is worse; (3) episode usable-forecast wording is `243/253` in every arm. No metric artifact, frozen parameter (`ad6a8848…`), store record, episode grade or gate changed — artifact hashes re-verified after editing; corrected values re-derived from `scorecard.json`, store records + Task 2 case labels, `robust-params.json` and `episode-summary.json`. No commit made.
