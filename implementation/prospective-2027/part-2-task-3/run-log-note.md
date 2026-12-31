# Note on `run.log` (historical forecast-run log)

`run.log` is the **preserved stdout/stderr of the 04:07–04:16Z forecast run**.
It ends with an uncaught `KeyError: 'caseKey'` raised by the *then-current*
inline evaluation block (`store_arm_map[record["arm"]][record["caseKey"]] = record`,
old `run_diagnostic.py` line 452). That block assumed records were keyed by a
top-level `caseKey`; contract records carry the key under `record["case"]`.
The failure happened **after** the forecast loop had written the complete
store and transition audit; it did not affect any forecast, record, or audit
row.

The historical log content is retained unchanged. What happened next, in
order:

| UTC (2026-12-31) | Event |
| --- | --- |
| 04:07–04:16 | `run_diagnostic.py` (old revision) extracted origin-known histories, ran the 4 arms on 1,400 cases × 320 draws, appended 5,600 records to `store/` in chunks, and wrote `transition-audit.jsonl`. The inline evaluation block then raised `KeyError: 'caseKey'`. |
| 04:25–04:38 | Evaluation was moved out of `run_diagnostic.py` into `evaluate_slices.py` (fixed record key = `record["case"]["caseKey"]`), run from the frozen store/audit, and wrote `scorecards/`, `evaluation-summary.json`, `duration-effect-isolation.json`. |
| 04:44–04:47 | `run_diagnostic.py` was refactored to delegate evaluation to `evaluate_slices.py` and manifests to `finalize_artifacts.py` (current sha256 `24692d2b0a077ee0b885b0250630e6f26893a60ccc20d6dc7aa08db291c63364`); `run.log` was copied to the evidence directory unchanged; `finalize_artifacts.py` wrote `case-manifest.json` and `run-summary.json`. |
| 2026-12-31 (review follow-up) | `finalize_artifacts.py` was re-run to record the run-time II.2 module hash as not recorded and the composed-arm reproducibility status in `case-manifest.json`/`run-summary.json`; metrics, store and audit are byte-identical. |

Verification that the artifacts are sound despite the old traceback:

- `prospective_contract.validate_store("implementation/prospective-2027/part-2-task-3/store")`
  returns 5,600 records (1,400 per arm), 5,600 distinct row keys, 0 conflicts,
  `statusCounts = {issued: 5600}`; all records are
  `provenance.kind = retrospective_diagnostic` with `diagnostic = true`.
- Records sha256: `f2fe05d0c129e8ea79570d305f5e664b5e77e2758ed7cc8ebce26bd750ee552f`;
  canonical manifest hash: `748847c3955d42e040870851b79979b640eff3520ca8812cbf28e50ecdaf4909`.
- Every number in the report re-derives from the frozen store +
  `transition-audit.jsonl` + shared envelope (`evaluate_slices.py` reruns in
  ~19 s; the independent reviewer recomputed the same metrics and contrasts).
- The current `run_diagnostic.py` would no longer crash: after the forecast
  loop it calls `evaluate_slices.py` and `finalize_artifacts.py` via
  subprocess. It was not re-run end-to-end during the review correction
  (forecast loop 392 s); the store/audit from the 04:07–04:16Z run are
  retained and validated.
