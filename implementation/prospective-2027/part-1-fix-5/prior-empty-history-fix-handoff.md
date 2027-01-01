# Part I Fix 5b handoff — zero-history prior exposure once (prior update rule)

**Task:** shared `task-3`, owner `fix5-prior`. **Baseline:** `c6a4104`
(clean tree at start; no commit/push performed). **Status:** fix + tests +
fixture regeneration + versioned compatibility path complete; data-blocked
reruns reported honestly.

- Main report:
  [`implementation/part-1-fix-5-prior-empty-history-20270101-151653.md`](../../part-1-fix-5-prior-empty-history-20270101-151653.md)
- Parity/impact evidence (data-free, baseline commit vs corrected/legacy):
  [`prior-baseline-vs-fixed.json`](prior-baseline-vs-fixed.json) (`6e42f10c…`),
  generator [`prior-baseline-vs-fixed.py`](prior-baseline-vs-fixed.py) (`3342f0b8…`)
- Versioned provenance:
  - [`implementation/evaluation-run-20261230/online-role-updates/fix5-prior/correction-record.json`](../../evaluation-run-20261230/online-role-updates/fix5-prior/correction-record.json)
  - [`implementation/prospective-2027/part-2-task-1/fix5-prior/correction-record.json`](../../prospective-2027/part-2-task-1/fix5-prior/correction-record.json)
- Changed/new file hashes: [`prior-changed-files.json`](prior-changed-files.json).

## 1. Fix

`model/online_role_eval.py` (`build_pooled_profile`, empty-history branch,
line ~667): the v1 branch seeded `totals[key] = e0_rate * prior_rate` and the
shared shrinkage block added `e0_rate * prior_rate` again → `rate = 2*prior`,
count shape `2*e0*prior` over beta `e0` (2x expected count mean); conversion
entered once and minutes/`mHat`/`sigma` were unchanged. The corrected branch
seeds observed totals with zero so the common block adds the prior once:
`rate = (0 + e0*prior)/(0 + e0) = prior`, count shape `e0*prior` / beta `e0`,
conversion unchanged. Populated-history code path is untouched (prior enters
once through the same block).

New API/constants (`model/online_role_eval.py`):
`EVAL_VERSION="online-role-eval-2"`, `LEGACY_EVAL_VERSION="online-role-eval-1"`,
`PRIOR_UPDATE_RULE="v2_single_empty"` (default),
`LEGACY_PRIOR_UPDATE_RULE="v1_double_empty"`, `PRIOR_UPDATE_RULES`,
`resolve_prior_update_rule()`; keyword `prior_update_rule=None` on
`build_pooled_profile` and `build_recent_profile`.
`model/challenger_prior.py`: `build_challenger_profile(..., prior_update_rule=None)`
forwards the rule to `oe.build_pooled_profile`; it has **no separate 2x
seeding** (grep `e0_rate`/`ratePriorMinutes`/`totals`: only `oe` computes
them). `PRIOR_VERSION` stays `opening-role-prior-1` (artifact schema/fit/
resolution unchanged; the four real prior artifacts are byte-identical and
were not refit — replay DB absent).

## 2. Versioning / archived reproducibility

- Library default corrected (`online-role-eval-2`, `v2_single_empty`); legacy
  mode reproduces the archived v1 rule and reports `version=online-role-eval-1`
  for the pooled arm; `onlineRoleMetadata.priorUpdateRule` records the rule.
- `implementation/scripts/eval_online_20261230_predict.py` and
  `eval_online_20261230_verify.py`: new `--prior-update-rule` flag, **default
  `v1_double_empty`** (these are the archived Task 2 run scripts); the rule
  reaches predictor workers via `_WORKER` so `_run_origin`/`_process_case`
  signatures and `model.test_online_predict_timing` are unchanged; summaries/
  reports add `priorUpdateRule`/`evalVersion`.
- `erratum-timing/timing-batch/predictor-at-d84d5e8.py` is **unchanged**
  (`80c2559f…` = `erratum-tables.json` `originalPredictorSha256`). New frozen
  copy `predictor-at-d84d5e8-legacy-prior.py` (`24ee7ba8…`) differs only by the
  two legacy-rule pins, recent-arm version label and a header note;
  `commands.sh` uses it for the pre-patch predictor. Archived erratum metrics
  and `predictor-at-d84d5e8.py` bytes untouched.
- `run_diagnostic.py`: `--prior-update-rule` default `v1_double_empty` (in-place
  `--stage diagnostic` reproduces archived store/scorecards; legacy version
  strings kept identical for the manifest hash); new `--evidence-dir` for a
  corrected run (`--stage all --refit-artifacts --prior-update-rule
  v2_single_empty --evidence-dir .../part-2-task-1/fix5-prior/v2-evidence`) so
  archived v1 evidence is never mutated.
- `source-hashes.json`, `freeze.json`, `replay-verification.json`,
  `erratum-tables.json`, `final-summary.md`, `scorecard/*`, `hashes.json`,
  `prior-artifact.json`, `priors/*`, store, scorecards, cohort/calibration/
  audit tables under both affected directories: **unchanged** (verified:
  `sha256sum -c erratum-timing/frozen-evidence-sha256.txt` passes; archived v1
  hashes still match). `hashes.json` stays the v1 manifest; v2 hashes are in
  the correction records.
- Synthetic prior fixtures regenerated data-free:
  `model/fixtures/prospective-2027/prior/expected.json` `4bf04b32…` →
  `6e0be9c0…`, `README.md` `5ecfe0e4…` → `73fd91d4…`; artifact `e317be6b…`,
  cases `b9c9c7e5…`, schema `c4510e59…` byte-identical. Only
  `debut_zero_history` forecast/rates/counts changed (fptsMedian 49.7→22.25,
  P10 20.25→8.68, P90 88.91→40.05; minutesMedian 29.0 unchanged); every
  populated case resolution/forecast unchanged; per-case `archivedV1` blocks
  reproduce the pre-fix medians. No SHA256SUMS exists in that synthetic
  directory and `model.fixture_integrity verify` passes (21 manifests, 106
  entries, 6 sidecars; `ok=true`, `problems=[]`).

## 3. Fill 5b evidence (data-free)

`prior-baseline-vs-fixed.py` loads the baseline `online_role_eval.py` from
`git show c6a4104:...` and compares it with corrected/legacy:

- populated history (12 rows, 2 rows, 10 return rows): baseline == corrected
  == legacy on every numeric field (mHat, sigma, rates, conversion, count
  parameters) and 320-draw digests (`cc76dff7…`, `33d3551c…`, `2551ff99…`).
- empty history: baseline == legacy (draw digest `a5398673…`, rates
  `[0.32, 0.12, 0.12]` = 2× prior `[0.16, 0.06, 0.06]`, count means 2× prior);
  corrected rates `[0.16, 0.06, 0.06]` = 1× prior, count means = prior rates,
  fptsMedian 16.9→7.95, minutes draws/median identical (`7c6a274f…` for
  corrected).
- fixture: legacy runs reproduce the archived v1 expected medians for all 4
  cases; corrected reproduces the regenerated expected; populated cases
  unchanged; debut profile rates 1× resolved and archivedV1 2× resolved.
- archived 1,500-case Part II.1 slice (analytic only, from
  `slice-manifest.json`): 190/1,500 zero-personal-row cases, all debuts
  (179 final_validation + 11 diagnostic_repeat; 27 verified played matched =
  4.909% of 550); 523/550 matched populated cases unchanged; minutes metrics
  invariant for all cases; affected cohort FPTs rows: `all_matched`, `debut`,
  `first_through_fifth`, `final_validation`, `diagnostic_repeat`,
  `injury_return` (6 matched), `injury_return_h0` (5), `injury_return_h1_5`
  (1); retained Task 2 `online_update` equality breaks on the 27 zero-history
  matched cases unless controls are regenerated under v2 or the comparison is
  pinned to v1; Part II.1 `tuning-shrinkage.json` was selected under v1 (v2
  rerun should re-tune); Task 2 `tuning.json` already used the once-only
  empty-rate formula.

## 4. Tests run

Pinned interpreter `model/.venv/bin/python`, `PYTHONDONTWRITEBYTECODE=1
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1`, from project root:

| Command / module | Result |
| --- | --- |
| `model.test_online_role_eval` | 10 tests OK (5 new: zero-history once, legacy 2x/digest, populated parity golden, rule validation/recent label) |
| `model.test_challenger_prior` | 23 tests OK (debut prior-once + legacy 2x; new populated-history both-rules parity; fixture `archivedV1` parity) |
| `model.test_online_predict_timing` | 4 tests OK |
| `model.test_challenger_rotation` | 61 tests OK (after `fix5-rotation` teammate finished regeneration; transient failures earlier were their in-flight edits) |
| `model.test_challenger_joint_weekly` | 31 tests OK |
| `model.test_pretip_grade` | 33 tests OK |
| `model.test_pretip_capture` | **15 tests: 2 failures + 1 skipped at handoff time — `PretipServingUnitTest` only, caused by concurrent Fix 1 edits in `model/pretip_capture.py`** (clock-override guard: `explicit publication clock override ... available only in fixture clock mode`); untouched by this task, re-run after Fix 1 lands |
| `model.test_challenger_duration` / `robust_workload` / `dispersion` | 15 / 18 / 26 tests OK |
| `model.test_challenger_sequence` | 3 errors: absent fixture `model/fixtures/prospective-2027/sequence/mini_coverage.sqlite3` (pre-existing, data-blocked; only `fixture.json` checked in) |
| `model.fixture_integrity verify` (CLI + `verify_project`) | at the earlier checkpoint (before a concurrent teammate added a new fixture package): `ok=true`, `problems=[]`, 21 manifests / 106 entries / 6 sidecars. At the final check: 22 manifests / 117 entries / 9 sidecars; **all 21 other manifests, all 9 sidecars and both JSON manifests pass**, the sole failure is the newly added `model/fixtures/prospective-2027/successor/SHA256SUMS` (`build_fixture.py` listed `880436d8…` vs computed `f4aa242a…`; concurrent Part II.2/successor teammate mid-regeneration, outside Fix 5b scope). `model/fixtures/prospective-2027/prior/` has no SHA256SUMS and its 5 files match the hashes in `prior-changed-files.json` |
| `sha256sum -c erratum-timing/frozen-evidence-sha256.txt` | all 11 archived v1 files OK |
| predictor legacy-rule routing (data-free, no DB: `_worker_init` + `_process_case` with synthetic prior pool) | `_WORKER["prior_update_rule"]` carries `v1_double_empty`/`v2_single_empty`; empty-history `online_update`/`pooled_fixed` draws change between rules (`online_update` FPTS median 16.9 v1 vs 7.95 v2, matching goldens); populated `online_update` draws bit-identical; predictor/verify CLI defaults pinned to `LEGACY_PRIOR_UPDATE_RULE` |

## 5. Data-blocked reruns (not performed; nothing fabricated)

`data/` is absent in this checkout: replay DB, prepared cases, bios, prior
pools, tuning, predictions are missing. Therefore **not rerun**: Task 2
predictor/verify, erratum timing batch, Part II.1 fit/tune/diagnostic, store
append, corrected v2 metrics. Real-data impact is analytic only. Commands for
when data is restored are in the correction records/README and main report.

## 6. Open items for lead/coordinator

1. When data is restored: rerun `run_diagnostic.py --stage diagnostic` (default
   legacy) to confirm archived store reproduction (`appended=0 replayed=3000`);
   then corrected run in a fresh `--evidence-dir` with `--stage all
   --refit-artifacts --prior-update-rule v2_single_empty`; regenerate retained
   Task 2 `online_update`/`pooled_fixed` controls under v2 or keep the archived
   comparison pinned to v1.
2. `model.test_pretip_capture` `PretipServingUnitTest` needs re-run after Fix 1
   (`model/pretip_capture.py`) stabilises; failures are unrelated to this task.
   `model.fixture_integrity verify` likewise needs a fresh run after the
   concurrent `model/fixtures/prospective-2027/successor/` owner re-pins its
   `SHA256SUMS` (`build_fixture.py` hash mismatch observed at the final check);
   Fix 5b's synthetic `prior/` fixtures have no manifest and all other
   manifests/sidecars pass.
3. `eval_online_20261230_tune.py` was audited read-only: its pooled NLL grid
   already uses the once-only empty-history formula; no edit made.
4. Do not edit `plan/*.md`, `implementation/README.md`, archived metrics/
   reports, or other agents' files; no commit made.
