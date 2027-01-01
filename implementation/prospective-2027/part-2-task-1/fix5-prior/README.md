# Fix 5 — Part II.1 opening-role prior diagnostic: v1 evidence vs corrected v2

**Status: archived v1 evidence preserved untouched; versioned correction record.
`data/` is absent from this checkout, so no real-data fit, tune or diagnostic
stage was rerun; all real-data impact statements are analytic derivations from
archived v1 evidence and are labelled as such.**

## The defect and the fix

`oe.build_pooled_profile` added the prior pseudo-counts twice for zero personal
rows (`online-role-eval-1`, rule `v1_double_empty`): the empty-history branch
seeded `totals = e0*prior_rate`, and the shared shrinkage block added
`e0*prior_rate` again. A zero-history profile therefore had `rate = 2*prior`
and expected count mean `= 2*prior` (count shape `2*e0*prior`, beta `e0`);
conversion entered once and minutes/`mHat`/`sigma` were unchanged.

Fix (`online-role-eval-2`, rule `v2_single_empty`): the empty-history branch
seeds observed totals with zero; the common shrinkage block contributes the
prior once:

```
rate       = (0 + e0*prior_rate) / (0 + e0) = prior_rate
count      = shape/beta = (e0*prior_rate) / e0 = prior_rate   # floor max(0.2, shape)
conversion = (0 + a0*prior_conv) / (0 + a0) = prior_conv
mHat       = prior minutes mean; sigma, quarter rows unchanged
```

Populated-history profiles are mathematically unchanged (prior still enters
once through the common block). The adapter `build_challenger_profile` inherits
the fix and forwards `prior_update_rule`; no separate 2x seeding exists in
`model/challenger_prior.py`.

## Versioning

* `model/online_role_eval.py`: `EVAL_VERSION = "online-role-eval-2"`,
  `LEGACY_EVAL_VERSION = "online-role-eval-1"`, `PRIOR_UPDATE_RULE =
  "v2_single_empty"`, `LEGACY_PRIOR_UPDATE_RULE = "v1_double_empty"`.
  `onlineRoleMetadata.version` is `online-role-eval-1` when legacy mode is
  explicitly requested for the pooled arm and `online-role-eval-2` otherwise;
  `onlineRoleMetadata.priorUpdateRule` records the rule.
* `PRIOR_VERSION` stays `opening-role-prior-1`: prior artifact schema, fit and
  resolution are unchanged. The four fitted artifacts and published
  `prior-artifact.json` are byte-identical and remain valid; they cannot be
  refit here (no replay DB).
* Fixtures under `model/fixtures/prospective-2027/prior/` are synthetic and
  data-free; `expected.json` and `README.md` were regenerated with
  `implementation/prospective-2027/part-2-task-1/build_fixtures.py`
  (`expected.json` `4bf04b32…` → `6e0be9c0…`; `example-prior-artifact.json`,
  `cases.json`, schema byte-identical). Regeneration only changed
  `debut_zero_history` forecast/rates/counts and added per-case `archivedV1`
  blocks; every populated case's resolution and forecast is unchanged.
* `run_diagnostic.py` now defaults to `--prior-update-rule v1_double_empty` so
  `--stage diagnostic` on the existing evidence directory reproduces the
  archived v1 store/scorecards (legacy version strings kept identical for the
  manifest); a corrected run passes `--prior-update-rule v2_single_empty` with
  a fresh `--evidence-dir` (e.g. `fix5-prior/v2-evidence`) so the archived v1
  evidence is never mutated. `--stage diagnostic --evidence-dir <new>` requires
  archived priors/tuning to be present in that directory; `--stage all
  --refit-artifacts` refits them and re-tunes shrinkage.
* `hashes.json` (`60f53e85…`) remains the archived v1 manifest and was not
  rewritten; live v2 hashes are in `correction-record.json`
  (`liveSourceHashesV2`).

## Analytic impact on the archived 1,500-case diagnostic slice

Derived from `slice-manifest.json`, `scorecard-with-controls/scorecard.json` and
`audit-cases.json` only (`prior-baseline-vs-fixed.json`
`realDiagnosticAnalyticImpact`):

* **190/1,500 cases** have zero personal rows — **all are debuts**
  (`earlyBucket=0`; 179 `final_validation`, 11 `diagnostic_repeat`; 126
  verified DNP, 37 unverified, **27 verified played**). No non-debut zero-row
  cases exist in the slice.
* **523/550 matched cases** have populated histories and are bit-identical
  under v1/v2 (profiles and aligned draws). Only the **27 matched zero-history
  debuts (4.909%)** change FPTS draws.
* **Minutes metrics are invariant** for all cases: the empty-history branch
  changes only rates/count parameters; `mHat`, `sigma` and quarter rows (and
  the 16 zero-history `injuryReturn` cases' return-dispersion term) are
  unchanged, so minutes draws, minutes median MAE, coverage, widths and
  minutes calibration are identical in a corrected rerun.
* **Cohort rows with affected FPTS metrics**: `all_matched`, `debut`,
  `first_through_fifth`, `final_validation`, `diagnostic_repeat`,
  `injury_return` (6 matched zero-history debuts flagged as injury returns),
  `injury_return_h0` (5), `injury_return_h1_5` (1). Unaffected:
  `appearance_2..6`, `true_rookie_6plus`, `established`, `missing_bio`.
  Real metric deltas **cannot** be computed without the draws/outcomes/store
  regeneration (data absent) and are not estimated here.
* **Retained controls**: `scorecard-with-controls` retains v1 `online_update`
  and `pooled_fixed` predictions (2x on zero-history cases). A corrected
  `broad_pool` (v2) matches retained `online_update` exactly on the 523
  populated matched cases but **no longer on the 27 zero-history matched
  cases**; regenerate the retained controls under v2 or pin the whole
  comparison to v1 for the archived reproduction.
* **Tuning**: Task 2 `eval_online_20261230_tune.py` already used the once-only
  empty-history rate formula in its NLL grid, so `tuning.json` is consistent
  with v2. Part II.1 `tuning-shrinkage.json` was selected through
  `build_pooled_profile` under v1 (2x in both arms on zero-history tuning
  cases); a corrected run should re-tune (`--stage all`) or annotate reuse of
  the frozen v1 shrinkage as a stale-selection caveat.
* **Audit debut case** 1642865 (archived v1 `profileRatesRow0`
  `[0.37751, 0.28245, 0.17065]`): v2 would halve to
  `[0.18876, 0.14122, 0.08532]` (the resolved prior rates).

## Data-blocked reruns (honest status)

Not run here: fit, tune, diagnostic, store append, scorecards, cohort tables,
calibration, audit cases under either rule; the five required inputs (replay
DB, bios, prepared cases, case labels, tuning) are absent. No real-data metric
is claimed for v2.

## Reproduction commands

From the project root with `PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1`:

```sh
# fixtures (data-free; already run)
model/.venv/bin/python implementation/prospective-2027/part-2-task-1/build_fixtures.py

# parity/impact evidence (data-free; already run)
model/.venv/bin/python implementation/prospective-2027/part-1-fix-5/prior-baseline-vs-fixed.py

# archived v1 store/scorecard reproduction (needs data; default legacy rule, in-place)
model/.venv/bin/python implementation/prospective-2027/part-2-task-1/run_diagnostic.py --stage diagnostic

# corrected v2 run (needs data; fresh versioned evidence dir, never the v1 dir)
model/.venv/bin/python implementation/prospective-2027/part-2-task-1/run_diagnostic.py \
  --stage all --refit-artifacts --prior-update-rule v2_single_empty \
  --evidence-dir implementation/prospective-2027/part-2-task-1/fix5-prior/v2-evidence
```

Full details: [`correction-record.json`](correction-record.json). Main report:
[`implementation/part-1-fix-5-prior-empty-history-20270101-151653.md`](../../../part-1-fix-5-prior-empty-history-20270101-151653.md).
