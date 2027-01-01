# Fix 5 — archived Task 2 online-role-updates v1 evidence and the corrected prior rule

**Status: archived evidence preserved untouched; versioned correction record.
No archived metric, prediction, manifest or report byte was modified.**
`data/` is absent from this checkout, so the archived full run (87,153 cases)
was **not** rerun; reruns are data-blocked and are not claimed here.

## What was wrong

`model/online_role_eval.py::build_pooled_profile` seeds the empty-history
branch with `totals[key] = e0_rate * prior_rate`, then the shared shrinkage
block adds `e0_rate * prior_rate` again:

```
rate      = (totals + e0*prior) / (rate_exposure + e0)
          = (e0*prior + e0*prior) / (0 + e0) = 2 * prior        # v1 bug
count     = shape/beta = (2*e0*prior) / e0 = 2 * prior         # v1 bug
conversion = (0 + a0*prior_conv) / (0 + a0) = prior_conv       # correct
minutes    = m_hat = prior mean, sigma and quarter rows unchanged
```

Affected archived arms in this run: `pooled_fixed` and `online_update`
(and every zero-history case among them). Unaffected: `hmm_current`,
`hmm_role_off`, `hmm_dispersion`, `recent_workload` (recent-workload has no
empty-history double count).

## Versioning decision

| Concern | v1 (archived) | v2 (corrected) |
| --- | --- | --- |
| Eval version | `online-role-eval-1` | `online-role-eval-2` |
| Prior update rule | `v1_double_empty` | `v2_single_empty` (default) |
| Prior artifact schema | `opening-role-prior-1` | `opening-role-prior-1` (unchanged: fit/schema/resolution did not change) |
| Metadata | `version=online-role-eval-1` | `version=online-role-eval-2`, `priorUpdateRule=v2_single_empty` |

`build_pooled_profile(..., prior_update_rule=...)` and
`build_challenger_profile(..., prior_update_rule=...)` default to the corrected
rule; `LEGACY_PRIOR_UPDATE_RULE` (`v1_double_empty`) is an explicit
compatibility switch. Under legacy mode the pooled profile reports
`version=online-role-eval-1`; `build_recent_profile(..., prior_update_rule=...)`
accepts the flag only to select the same version label (its numbers are
identical under both rules).

### Archived reproducibility path

* `implementation/scripts/eval_online_20261230_predict.py` — new
  `--prior-update-rule` flag, **default `v1_double_empty`** (this script is the
  frozen Task 2 run script). It forwards the rule to both pooled arms and the
  recent arm label; the rule reaches worker processes through `_WORKER` so the
  timing-tested `_run_origin`/`_process_case` signatures are unchanged. The
  summary records `priorUpdateRule`/`evalVersion`.
* `implementation/scripts/eval_online_20261230_verify.py` — new
  `--prior-update-rule` flag, default `v1_double_empty`, passed to the
  predictor subprocess and every profile build; the report records
  `priorUpdateRule`/`evalVersion`.
* `erratum-timing/timing-batch/predictor-at-d84d5e8.py` — **unchanged**
  (sha256 `80c2559f8a8b66d03f1e66a080b33dfd3e594db3a7d1bea5c6560ed792d2ee49`,
  matching `erratum-tables.json` `originalPredictorSha256`). A new frozen copy
  `predictor-at-d84d5e8-legacy-prior.py` (sha256
  `24ee7ba885745d9aa8b7a1e6ebd402aa1eecdf235e164cba7d519d05536ab78c`) differs
  only by the two `prior_update_rule=oe.LEGACY_PRIOR_UPDATE_RULE` arguments,
  the recent-arm version label and a header note. `commands.sh` now copies
  that pinned snapshot for the pre-patch predictor; the patched/live predictor
  defaults to legacy as well, so the batch stays reproducible.
* Corrected runs pass `--prior-update-rule v2_single_empty` and should write to
  a new versioned output path; do not overwrite the archived v1 bytes.

### Source hashes

`source-hashes.json` (file sha256 `b8b9cfc6…`), `freeze.json`,
`replay-verification.json`, `erratum-tables.json`, the erratum report and
`erratum-timing/frozen-evidence-sha256.txt` are **historical v1 records and
were not edited**. They record v1 source hashes (e.g.
`model/online_role_eval.py` `4d46c0a8…`, original predictor `80c2559f…`).
Live v2 hashes are listed in
[`correction-record.json`](correction-record.json) (`liveSourceHashesV2`).
`sha256sum -c erratum-timing/frozen-evidence-sha256.txt` still passes.

## Data-blocked reruns (honest status)

Not executed here because `data/` (replay DB, prepared cases, prior pools,
predictions) is absent:

* full Task 2 predictor rerun / archive regeneration;
* `eval_online_20261230_verify.py` replay/state verification;
* `erratum-timing/timing-batch/commands.sh` timing batch;
* counting zero-history cases in the full 87,153-case run.

What *was* verified without data:

* `model.test_online_predict_timing` passes with the CLI/worker changes;
* `model.test_online_role_eval::test_legacy_rule_reproduces_archived_double_count`
  — legacy empty-history draw digest equals the pre-fix baseline digest
  (`a5398673…`); corrected draw is `7c6a274f…`; minutes draws are identical;
* `model.test_online_role_eval::test_populated_history_parity_with_pre_fix_baseline`
  — populated-history golden profiles/draws from baseline commit `c6a4104` are
  reproduced by both corrected v2 and legacy v1 (three histories incl. return);
* `part-1-fix-5/prior-baseline-vs-fixed.json` — baseline module loaded from
  `git show c6a4104:model/online_role_eval.py` compared against corrected and
  legacy; all populated-history checks pass and empty-history legacy matches
  baseline numerics/draw digests.

## Related

* Main report: [`implementation/part-1-fix-5-prior-empty-history-20270101-151653.md`](../../../part-1-fix-5-prior-empty-history-20270101-151653.md)
* Part II.1 diagnostic record:
  [`implementation/prospective-2027/part-2-task-1/fix5-prior/correction-record.json`](../../../prospective-2027/part-2-task-1/fix5-prior/correction-record.json)
* Parity evidence: [`implementation/prospective-2027/part-1-fix-5/prior-baseline-vs-fixed.json`](../../../prospective-2027/part-1-fix-5/prior-baseline-vs-fixed.json)
