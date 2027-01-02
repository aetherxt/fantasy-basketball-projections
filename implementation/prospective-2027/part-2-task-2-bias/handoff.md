# Part II Task 2 handoff — signed median bias and conditional center adjustment

- **Assignment:** Part II Task 2 (owner `ii2-bias`), shared task board `task-1`
  (claimed and completed with this handoff). Coordinator brief:
  [../coordinator/part-2-tasks-2-3-brief.md](../coordinator/part-2-tasks-2-3-brief.md)
  §1–§4, §6, §7.
- **Status:** bounded retrospective diagnostic only; `provenance.kind =
  "retrospective_diagnostic"`, `diagnostic = true`, `activationAllowed =
  false`. No serving default, dashboard artifact, frozen protocol, main
  database or candidate status changed. **No arm advances.**
- **Baseline:** Git HEAD `c6a4104f6aae1accc4d4d7bdbb517d0a66dafe6f`; the working
  tree also carries unrelated concurrent Part I Fix 1/4/5 edits that this task
  did not touch, stage or commit. No git commit/push was performed.
- **Report:** [implementation/part-2-task-2-signed-median-bias-20270101-172300Z.md](../../part-2-task-2-signed-median-bias-20270101-172300Z.md)
  (SHA-256 `5f878fe6bc3dadc534850cfac2902dc06131e5b72b4d1eae755e8c3d58e6fb60`).
- **Predeclaration:** [predeclaration.json](predeclaration.json) (SHA-256
  `bee37872a770c913fc29b101334b0bed47228d28eb4f32c1ec369f43221990d8`, created
  2027-01-01T15:23:02Z) + [predeclaration.md](predeclaration.md); frozen before
  `diagnostic_repeat` was opened.
- **Evidence directory:** `implementation/prospective-2027/part-2-task-2-bias/`
  (new). Per the lead's scope correction, the prior Part II.2
  `implementation/prospective-2027/part-2-task-2/` directory and its retained
  evidence were **not** modified.
- **Full hash manifest:** [hashes.json](hashes.json) (report hash filled last).

## Data blocker and evidence role (explicit)

The local raw-data workspace is absent: `model/subagent_work/data ->
/home/aether/Documents/fantasy/data` is a broken symlink, and there is no
`data/player-projections.sqlite3`, `data/eval/…` replay DB, prior-pool pickle
or Task 2 `predictions-merged.npz`. No raw data was fabricated or downloaded.
Base draws are the retained Part II.4 `hmm_current` simulator-core draws
(`base.npz`: aligned 320-draw `counts`/`lineMinutes`/`baseMinutes`/`baseScores`/
`usable`); the full calibrated serving path `quarter-role-closing-6` is not
reconstructible and was **not** evaluated. All three retained slices were
already inspected by Part II.4; no fresh prospective outcomes exist. Every
report claim is a bounded retrospective diagnostic on the released simulator
core, labelled as such.

## Changed / added files (all inside this assignment's write scope)

| Path | Role | SHA-256 |
|---|---|---|
| `model/challenger_bias.py` | Evaluation-only module (metrics, STD arm, recent_workload matching, context slices, weights, ISO-week bootstrap, scorecard, recurrence/fit, coherent center-adjust transform, audits) | `2c12699206e10a9551ab53b1b646ac119c4de9cc305eaf7097a5e32d9c63ddf3` |
| `tests/test_challenger_bias.py` | 44 focused tests | `04900bed683e56e6d870962655f9c0f7971c42ea748bb888a0dd2f186915d45a` |
| `model/test_challenger_bias.py` | symlink → `../tests/test_challenger_bias.py` | same |
| `model/fixtures/prospective-2027/bias/build_fixtures.py` | deterministic synthetic fixture builder | `760efc855108bff2d38390a82772b62d0fea2fe8843f49af95cfc6731082c0ce` |
| `model/fixtures/prospective-2027/bias/scorecard-example.json` | synthetic scorecard records/slices/availability goldens | `6a375c5d8896e3497c21b9c9e5fe56f4572a80108542c7649d0f01a0a1546144` |
| `model/fixtures/prospective-2027/bias/adjustment-example.json` | synthetic 4-draw coherent base case + golden transform (normal/identity/upper/lower clip) | `4d013f5310cef45ddfc91acb833df47ba5a39b1f97881396df4e559fa80d96a6` |
| `model/fixtures/prospective-2027/bias/recurrence-fit-example.json` | synthetic pass/fail recurrence sets + hand-computable shrinkage | `76abc66026408348b0b25926643a6d7e97db153c6ad25b50715dccdb187231a3` |
| `model/fixtures/prospective-2027/bias/history-example.json` | synthetic STD history (DNP/on-origin/future/prior-season, fallback, unavailable) | `5a53f8b8cfa0c14e788dd7a374fe4519b6a292e21aa563f64253b330005914c6` |
| `model/fixtures/prospective-2027/bias/workload-example.json` | synthetic recent_workload store records + match/parity goldens | `f5c5e87ea845fab635983757d3ac1fb529c75dcd7367323be1a9e5056fd786f2` |
| `implementation/prospective-2027/part-2-task-2-bias/run_diagnostic.py` | reproducible `probe` / `fit` / `evaluate` / `all` runner | `24d0704240fc139c034e1c98a150452ecd464539c10459c0b82b62f68c18f64d` |
| `.../part-2-task-2-bias/predeclaration.json` | frozen split/arms/fallback/recurrence/fit/gates | `bee37872a770c913fc29b101334b0bed47228d28eb4f32c1ec369f43221990d8` |
| `.../part-2-task-2-bias/predeclaration.md` | readable predeclaration | `636ca379307f1830db0730a21b8a3e15cbc0820b52855e0cfc3c141a7a2a2c5d` |
| `.../part-2-task-2-bias/probe.json` | metadata/availability probe, input/helper hashes, base parity, joins (no bias metrics) | `f807eff552fd260d1669bc9705f063d43cb64672a40627a1a6995b1a8c33c120` |
| `.../part-2-task-2-bias/recurrence.json` | earlier-block recurrence table; attempt gate false | `a97fa2babad41e037b1c9e3dd32c212a383b0e4992e7d3728ef01360932a9b4f` |
| `.../part-2-task-2-bias/fit-summary.json` | fit-stage summary (no parameters frozen) | `dd30eacb5aa668ed026f69c016abc58a141dc79bd620bd70164392a7cae25e0d` |
| `.../part-2-task-2-bias/scorecard.json` | full scorecard, slices, contrasts, audits, Murray example (2.0 MB) | `23269890f467cc1b26b93acea4512b2b9b2860460f005125b8666717aec02375` |
| `.../part-2-task-2-bias/scorecard.md` | readable scorecard tables | `5a1efcc7c4234ad24cc59fe8eb3d56fa021f02f0caf99f3d426225bb439a95f4` |
| `.../part-2-task-2-bias/adjustment.json` | attempt-gate decision, passed/failed channels, evidence-insufficient finding | `d0b9b5fbd95250d5d9d775227d06d9d9ec94aa3eee7876fe5e7352e984d7a947` |
| `.../part-2-task-2-bias/run.log` | stage stdout (5 lines) | in `hashes.json` |
| `.../part-2-task-2-bias/handoff.md` | this note | in `hashes.json` |
| `implementation/part-2-task-2-signed-median-bias-20270101-172300Z.md` | report (reviewer findings 1/3/5 applied: UTC date label, usable-case/placeholder base-draw counts, root-relative `sha256sum -c` command) | `1a54ffb2c82d1dc25aa202e4c02d069dfdb66bdca2f36def8773e498051769c1` |

No changes to shared modules (`online_role_eval.py` etc.), root docs, the
coordinator brief/manifest, `data/`, the prior `part-2-task-2/` directory or
other agents' files. No schema/migration changes (evidence-only JSON/MD).
Scratch: none retained in the project tree; `/tmp/bias_run1` (outside the
project) was used only for the byte-identical reproducibility comparison and
was removed.

## Exact commands, tests and runtime

```bash
cd /home/aether/Documents/fantasy-basketball-projections
# tests: 44 tests, OK, ~0.6 s
PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 model/.venv/bin/python \
  -m unittest model.test_challenger_bias

# full diagnostic: probe -> fit -> evaluate, ~81 s
PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 model/.venv/bin/python \
  implementation/prospective-2027/part-2-task-2-bias/run_diagnostic.py all

# stages separately (probe ~25 s, fit ~15 s, evaluate ~27 s; fit never loads diagnostic_repeat)
... run_diagnostic.py probe
... run_diagnostic.py fit
... run_diagnostic.py evaluate

# fixtures (deterministic; only if regenerating)
... model/fixtures/prospective-2027/bias/build_fixtures.py

# fixture/manifest integrity (read-only): exit 0, ok=true, 123 entries verified, 0 problems
PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 model/.venv/bin/python \
  -m model.fixture_integrity verify
```

**Tests (44/44 OK)** cover: contract constants and fast-scorer parity with
`scoring_line.score_scoring_line` / `model.score`; CRPS parity against
`challenger_dispersion._crps_row` and `prospective_eval.fpts_flat_metrics` /
`minutes_flat_metrics` (including the review-flagged `[0,10]`/0 → 2.5 case);
Brier/coverage/width parity; hand-computed bias metrics and weighted median;
outcome-balanced weights; `returnHorizon` `'0'`/`'3'`/`'h0'` normalization;
context slices and fixture slice counts; STD arm current-season history,
DNP/on-origin/future exclusions, no post-origin leakage, prior-season fallback,
unavailable/no zero-fill; recent_workload load/match/parity/validation errors;
week bootstrap known values/determinism; paired bias-improvement bootstrap;
scorecard fixture goldens, availability/fallback counts, paired contrasts and
R1-only weights; recurrence pass/fail fixtures (exact failing rules); golden
shrinkage fit, caps, pooled-only direction fallback, `effects_for_context`;
`adjust_draws` identity/bounds/median drift/conversion/opportunity target/
zero-opportunity fallback/coherent identities/exact rescoring/deterministic
replay; audit corruption detection and aggregate checks; runner
`base_parity_audit`, `repeated_origin_audit`, `build_case_records`,
`evaluate_adjustment_for_slice` (synthetic adjusted vs raw contrast),
`assess_adjustment_gates` pass/fail, `jamal_murray_example`, markdown
renderer; fixture determinism round-trip.

**Reproducibility:** a second full `all` run produced byte-identical
`probe.json`, `recurrence.json`, `fit-summary.json`, `scorecard.json`,
`scorecard.md` and `adjustment.json`. All coordinator-manifest input hashes
were verified before/after every stage (all matched; `online_role_eval.py`
concurrent Fix 5b hash recorded, not used by this diagnostic).

## Cohort, availability and fallback counts

| | fit | confirmation_late | diagnostic_repeat |
|---|---:|---:|---:|
| Cases / distinct outcomes / usable base | 2,328 / 776 / 2,308 | 960 / 320 / 952 | 960 / 320 / 960 |
| ISO weeks | W12–W13 | W14–W15 | W51–W53 |
| Repeated-origin leads per usable outcome | 3:765, 2:6, 1:1 | 3:315, 2:2, 1:3 | 3:320 |
| Weight sum (= distinct outcomes) | 772 | 320 | 320 |
| R1-only cases / outcomes | 772 / 772 | 320 / 320 | 320 / 320 |
| Raw arm available (of all records) | 2,308 / 2,328 | 952 / 960 | 960 / 960 |
| STD available / fallback / unavailable | 2,308 / 0 / 20 | 952 / 0 / 8 | 960 / 3 / 0 |
| recent_workload matched (all records) | 63 | 40 | 124 |
| recent_workload matched usable base | 60 | 38 | 124 (32 primary + 92 secondary-only; 7 both, identical) |
| Three-arm usable subset | 60 | 38 | 124 |
| Role-shift cohort (recurrence) cases / outcomes | 923 / 404 | 405 / 168 | (not used for fit; 355 cases / 134 outcomes in scorecard) |
| Controls: hot shooting / overtime | 282 / 106 | 128 / 22 | 122 / 33 |

Full-cohort STD availability is identical to the usable counts above because
all 20 fit and 8 confirmation_late base-unavailable cases are debut/thin-history
cases with no STD history either; 3 diagnostic_repeat cases use the flagged
prior-season fallback. Zero-history/debut among usable cases: 0 all slices.
`recent_workload` union matches (fit 63 / conf 40 / diag 124) match the brief's
manifest counts; 60 / 38 / 124 are usable-base. Task 8 primary and Part II.2
secondary store overlap is draw-identical (max |Δ| 0.0; 13 cases globally, 7 in
the diagnostic_repeat cohort).

Full Task 2 manifest audit (`scorecard/case-labels.jsonl.gz`, 116,325 rows):
`authoritative_played` 47,538 / `verified_dnp` 20,397 / `provisional_played`
48,390; 0 DNP and 0 provisional rows carry actuals (no zero-fill);
`outcomes.jsonl.gz` 45,075 rows = 37,247 verified played (used for histories) +
7,828 verified DNP (excluded). Retained slices are 100% authoritative played.
Base parity: `baseScores` == `fast_score_lines` exactly on 2,308/2,308,
952/952, 960/960 (max |Δ| 0.0); base draws below 0.5 minutes: 6,541 / 2,633 /
33; base draws above 48 minutes: 26 / 17 / 0.

## Key results (final evidence in `scorecard.json` / `recurrence.json` / `adjustment.json`)

- **Raw core signed median bias (actual − P50):** FPTS +0.5671 / +0.7019 /
  +0.9297; minutes −0.0380 / +1.1726 / +0.7075 (fit / confirmation_late /
  diagnostic_repeat). FPTS MAE 4.2262 / 4.9603 / 4.2400; minutes MAE 5.4020 /
  6.4367 / 4.8526. Fraction above P50: FPTS 0.5104 / 0.5083 / 0.5323.
- **STD median arm:** FPTS signed +1.2480 / +1.2449 / +1.2613; minutes +0.8890
  / +2.0526 / +1.7035; worse MAE than raw in every slice. STD − raw FPTS
  signed contrast: +0.6809 [+0.6468, +0.6919], +0.5430 [+0.5222, +0.6812],
  +0.3316 [+0.2825, +0.4569].
- **recent_workload (matched subset):** FPTS signed +1.5461 / +1.7067 / +1.1687;
  RW − raw FPTS signed +0.5786 / +0.4434 / +0.0558 [−0.0176, +0.6500]; FPTS MAE
  Δ −0.0379 / −0.0421 / −0.0170 (slightly lower in fit/confirmation, ~flat in
  diagnostic_repeat). Sparse and uncertain; descriptive only.
- **Recurrence (earlier blocks only; role-shift cohort):**
  minutes fit +0.3752 / conf +0.6228 / combined +0.4479, weeks +1.0371 /
  +0.1935 / +2.5029 / +0.3395 → passes all rules; opportunity rate +0.0076 /
  +0.0109 / +0.0086, weeks +0.0216 / +0.0038 / +0.0610 / +0.0034 → fails R3
  magnitude (0.0086 < 0.05); FPTS +0.5716 / +0.0797 / +0.4271, weeks +1.3999 /
  +0.3442 / +1.3106 / **−0.1057** → fails R2 (W15 sign). **Attempt gate =
  false** (all three channels required). An earlier first-pass with raw 1/3
  full-cohort weights had given W15 −0.178 and opportunity rate +0.0114; the
  outcome-balanced reweighting within the evaluated cohort changed the values
  slightly, not the conclusion.
- **Conditional center adjustment:** no arm fitted or evaluated on
  `diagnostic_repeat`; `fit-params.json` not written; evidence insufficient /
  not justified. `adjustment.json` records `channelsPassed=["minutes"]`,
  `channelsFailed={"fpts":["R2_allFourEarlierIsoWeeksSameSign"],
  "opportunity_rate":["R3_nonTrivialPooledMagnitude"]}`, `diagnosticAdvance=
  false`, `activationAllowed=false`, `failedCriteria` listing only the actual
  failing channels. D1 failed; D2–D7 are not applicable (no adjusted arm).
- **Decision:** `activationAllowed=false` for every arm; no activation/release
  recommendation; fresh prospective evidence for the full serving path remains
  open (raw data absent; all slices inspected; diagnostic_repeat 320 outcomes /
  3 weeks below project minima).

## Review follow-ups applied during the task

1. **CRPS factor bug:** `crps_ensemble_batch` had an extra `2.0*` in the
   second term; fixed to `dot(2i−n+1, x)/n²`; parity tests against
   `challenger_dispersion._crps_row` and `prospective_eval` added (n = 2…320,
   multiple actuals; `[0,10]`/0 → 2.5).
2. **`returnHorizon` normalization:** Task 2 stores string integers `'0'..'5'`;
   `'0'`/`0`/`'h0'` now map to `injury_return_h0`, others to
   `injury_return_later`; tests cover `'0'` and `'3'`.
3. **Weights:** per-case weight is outcome-balanced (`1/n_leads`) within the
   evaluated selection so each distinct outcome carries total weight 1
   (full-cohort fit/confirmation weights recomputed for base-unavailable leads;
   arm-matched/slice subsets renormalized; R1-only weight 1). Weight sums equal
   distinct outcomes in every table/contrast.
4. **`failedCriteria` cleanup:** only channels with actual failing rules are
   listed (plus `channelsPassed` / `passedCriteria`); no bare `"minutes: "`
   entry. Dead code in `build_bias_scorecard` removed.
5. **Conversion-preservation review:** fixed `conversion_diagnostics` to use
   `fgm−fg3m` / `fga−fg3a` for two-point conversion (it previously summed);
   replaced independent per-draw half-up makes rounding with deterministic
   largest-remainder apportionment (:func:`apportion_makes`). Before the fix,
   real fit cases showed up to ~1.2 pp 2P / ~3.3 pp 3P cohort drift under
   tested deltas; after the fix a 200-case real fit sample (seed 20261220) has
   mean absolute per-case drift 0.00007–0.00208 (2P), 0.00004–0.00132 (3P),
   0.00040–0.00336 (FT), but low-attempt cases can still exceed the
   predeclared 0.005 per-case audit tolerance (composition of attempt mix, not
   conversion update). The tolerance was **not** loosened; the audit flags them
   (`conversionPreserved=false`). The real diagnostic never invoked the
   adjustment, so no result here depends on this; documented for future use.
6. **Scoring-feedback follow-up:** conversion/position `ast` absorbs the
   opportunity-target residual after attempt rounding so the per-minute
   opportunity rate target is met as closely as integer counts allow; shooting
   conversion remains fixed per draw.

## Open limitations

1. Missing raw-data workspace and unreconstructible full serving path; all
   evidence is a bounded retrospective diagnostic on retained `hmm_current`
   core draws (not `quarter-role-closing-6`).
2. All three slices previously inspected by Part II.4; diagnostic_repeat has
   320 outcomes / 3 ISO weeks; week-block CIs descriptive and coarse.
3. Played-only evaluation slices (no DNP/provisional/unverified); DNP and
   provisional audited from the full manifest, not scored.
4. recent_workload sparse (63/40/124 cases; mostly R1-only secondary store for
   diagnostic_repeat) and three-arm subset small (60/38/124).
5. Conditional adjustment not evaluated on real data; per-case conversion
   audit caveat above applies to future use; no `fit-params.json`.
6. Task 2 origin-known labels used for context/history/audit only; outcomes
   after origin never enter a forecast or arm; realized sustained workload
   labels not used.
7. Concurrent Part I Fix 5b edits to `online_role_eval.py` and the Task 2
   case-manifest directory were not touched; input hashes verified before and
   after each stage (matched the coordinator manifest snapshot).
8. No git commit/push by this agent; lead integrates and updates root docs.
