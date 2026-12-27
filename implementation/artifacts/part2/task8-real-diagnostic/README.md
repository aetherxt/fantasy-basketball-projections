# Part II task 8 real component diagnostic (`2026-12-20T18:51:13Z`)

This directory contains **experimental, inactive, development-only** diagnostic
evidence produced by `implementation/scripts/eval_task8_real_components.py`.
It is not an activation decision and leaves the default forecast model, API,
migrations and production behavior unchanged.

- Matched cohort: 1268 played cases / 1268 distinct outcomes /
  7 ISO week blocks (2026-W43, 2026-W44, 2026-W45, 2026-W46, 2026-W47, 2026-W48, 2026-W49), folds 5/6.
- Components: task2 direct (score-only), task3 forest box (rescoreable),
  task7 real-head box (rescoreable), task1 shared recent-empirical baseline
  (score-only comparator).
- Frozen pipeline status: **blocked** (missing earlier folds 1-4 component OOF
  distributions; development dates overlap fit folds); see
  `frozen_pipeline_blocker.json`.
- Ad-hoc non-gate fit: pseudo chronological folds inside development; learned
  weights {"released_baseline": 0.09317510550196423, "task2_direct_score": 0.9068248944980357, "task3_forest_box": 1.4907779871675686e-19, "task7_boosted_coherent": 4.472333961502706e-19}.
- Development gate: `experimental_failed_development_gate`;
  activationAllowed=False; default unchanged.
- Rescoreable-box separation: score-only components are rejected by
  `rescoreable_box`; task 3 + task 7 coherent box lines provide a
  representation-limited diagnostic (released baseline box unavailable).
- Metadata artifact validated locally and through
  `python -m fantasy_projections ml ensemble-validate-metadata --artifact metadata`.

No raw predictive draw arrays are persisted here; source artifact hashes are in
`source_hashes.json` and compact summaries are in `evaluation_summary.json`.
