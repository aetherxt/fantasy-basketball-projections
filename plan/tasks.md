# Tasks

## Start here

| To reproduce | Read or run from the project root |
| --- | --- |
| See what the prospective-2027 batch delivered | [Merge report](../implementation/merge-20261231-043000.md) · [Completed work](next-model-improvements-legacy.md#prospective-2027-workload-study-and-challengers-parts-i-and-ii) · [Implementation index](../implementation/README.md#prospective-2027-workload-study-and-challengers) |
| Collect the next H24 pair or regrade the first one | [Runbook: prospective H24 capture and grading](runbook.md#prospective-h24-capture-grading-and-first-pair-regrade) · [Frozen protocol](../implementation/prospective-2027/protocol/protocol.json) |
| Find the pipeline and its inputs | [Directory map](directory.md#main-pipeline) · [Project plan](plan.md) |
| Serve the local API or read a saved forecast | [Runbook](runbook.md#run) · [CLI and API usage](../usage.md) · [OpenAPI contract](../model/openapi.json) |
| Trace refresh, prediction, or a historical read | [CLI and HTTP entry point](../model/__main__.py) · [Refresh and saved reads](../model/service.py) · [Origin-scoped evidence and replay](../model/replay_origin.py) · [Forecast model](../model/model.py) |
| Set up safe scratch, write a task, or verify a merge | [Project workflow](workflow.md) · [File organization](workflow.md#file-organization) · [Temporary directories and database copies](workflow.md#baseline-workspace-and-storage) · [Regression test commands](../tests/README.md) |
| Review the model evaluation method | [Archived evaluation protocol](next-model-improvements-legacy.md#evaluation-protocol) · [Algorithm research](../research-notes/algorithm-research.md) · [Source and data methodology](../research-notes/data-acquisition.md) |
| Trace why a contract or test exists | [Implementation records index](../implementation/README.md) · [Completed task index](next-model-improvements-legacy.md) |

## Current state

The prospective-2027 batch (Parts I and II, completed 2026-12-30/31 from
baseline `d84d5e8` and migration baseline `f8a780c`) is integrated and
verified. The shared contract/envelope and versioned fixtures are published;
the Task 2 erratum and monotonic timing patch are applied; the role-episode
grader is importable and wired into the prospective grader; the pre-tip
producer and H24 grader are runnable; the H24 protocol is frozen at SHA-256
`41e92e5d…` (`frozenAtUtc` `2026-12-30T22:06:57Z`) **before** the first
eligible publication; the first real H24 pair was captured at
`2026-12-30T23:01:03Z` (game `0022600482`, 48 cases / 96 immutable records)
and graded pre-final (`pending_no_verified_played_outcomes`); and each of the
eight Part II challengers has a tested adapter, bounded retrospective
diagnostic and descriptive report.

**No candidate is released or promoted; the serving model remains
`quarter-role-closing-6`; `activationAllowed=false` for every part of the
batch; no candidate enters the dashboard.** The first pair is collecting on
the NBA schedule; outcomes are pending until the target games are final and
verified.

## Open items and continuation

### P.1 Collect the frozen H24 pair and regrade the first pair

- **Frozen protocol:** `implementation/prospective-2027/protocol/protocol.json`
  SHA-256 `41e92e5d…`, frozen at `2026-12-30T22:06:57Z`, rules
  `11f4fd7f…`; primary H24 slot = origin-known tipoff − 24 h with input origin
  and actual publication within ±30 min, publication before final tipoff,
  latest common eligible origin, revised game identities/unverified tipoffs
  excluded from the primary score with reasons; secondary lead windows stay
  outside H24 primary aggregates; headline minimum 500 distinct verified
  played outcomes over 8 ISO weeks with focal minima predeclared; 1% FPTS CRPS
  improvement with paired 95% week-block upper bound below zero; minutes
  ≤0.5% worse, Brier ≤+0.001, 50/80 coverage within 2 pp, usable coverage
  ≥90%; I.2 episode rule descriptive until justified.
- **First pair:** slot `H24@2026-12-30T23:00:00Z`, game `0022600482`; store
  `data/eval/prospective-2027/capture/store/` (96 records: baseline 47
  fallback + 1 abstained; candidate 48 issued); pre-final grade
  `grade-d0dd6f6d3bf03bd3` with 48/48 outcomes pending.
- **Coverage is capture-conditional (review D1):** the first-pair scorecard
  cohort is the 48 cases in the captured `23:00Z` slot. The `20:00Z` (134
  cases) and `21:00Z` (45 cases) H24 slots were held pending the protocol
  freeze and not retro-published; the `01:00Z` (84 cases, games 483/484) and
  `02:00Z` (43 cases, game 485) windows passed uncaptured. Of the 354
  study-eligible cases through 02:00Z on 12/31-01/01, 306 are absent from
  the first-pair scorecard and must not be silently counted as available or
  unavailable; do not retro-publish missed slots as H24 (`lateIssuance` would
  be excluded).
- **Open protocol v2 before the next capture (review D1/D2/D5/D6):** do not
  reuse frozen v1 for new origins/snapshots. v2 should (a) set
  `firstEligibleSlotUtc` to the first captured/resumed slot and declare missed
  slots explicitly; (b) pin a baseline prefix-fit floor (e.g.
  `2026-12-30T00:00:00Z`) or freeze a declared rolling-fit rule — v1's
  rolling baseline cutoff for a `2026-12-31T22:00Z` origin would be
  `2026-12-31T00:00:00Z`, postdating the first origin/publication and
  conflicting with v1's "effective fit cutoff strictly before first origin"
  wording; (c) add a grader hard check for fit cutoffs and leakage findings
  (currently reported, not gated); (d) refresh the freeze-time dry-run pin
  and record component-level baseline fallbacks (D3/D5). A fresher snapshot
  (new data-vintage identity) and new store version are required for targets
  after 2026-12-31; the frozen 14:16Z snapshot has no 12/30-12/31 finals and
  no current injury reports/official zeros.
- **Regrade when verified finals exist:** run `ingest-labels` then `grade`
  with a read-only DB snapshot containing the verified 12/31 finals (or newer
  games); the pending grade and old label package are retained and a new
  `gradeKey` is produced. Exact commands are in
  [the runbook](runbook.md#prospective-h24-capture-grading-and-first-pair-regrade)
  and `implementation/prospective-2027/part-1-task-4/runbook-addendum.md`.
  The 2026-12-30T14:16Z snapshot has no verified 12/31 finals, so a fresher
  snapshot (or an updated main database) is required.
- **Next slots:** the 01:00Z (483/484) and 02:00Z (485) windows on 2026-12-31
  were not captured by this batch. The next eligible H24 windows are
  `2026-12-31T22:00:00Z` (game 486) and `2027-01-01T00:30:00Z` (487/488),
  `01:00:00Z` (489), `01:30:00Z` (490), `2027-01-02T02:30:00Z` (491), then
  `2027-01-01T18:00:00Z` and later for the 2027-01-02 games; use the same
  `preflight`/`capture`/`resume` commands with each slot origin. Target dates
  after 2026-12-31, or a fresher origin snapshot, require a new protocol/store
  version and manifest before publication; previously issued forecasts remain
  immutable.
- **Stop/collection status:** collection continues until the frozen protocol's
  headline minimum and stop date are met; no matched performance, gate verdict
  or release claim exists yet.

### P.2 Reviewer selection of Part II challengers

The independent reviewer handoff is in
`implementation/prospective-2027/coordinator/review-*.md` and summarized in
the [merge report](../implementation/merge-20261231-043000.md). On the
bounded retrospective evidence **no arm advanced**; recommendations for future
fresh-origin protocols (not activation):

| Arm | Evidence summary | Reviewer/coordinator disposition |
| --- | --- | --- |
| `recent_workload` (control reference) | Strongest simple arm in Task 2 and most Part II diagnostics | Keep as the additional control for any future protocol |
| II.4 pooled dispersion (`d≈1.55`) | Improved FPTS/minutes CRPS and coverage over raw in both diagnostic slices; partially pooled role/lead scaling did not beat pooled; reviewer independently reproduced all arms and pre-guard zero-dispersion audit; largely a refit/confirmation of Task 2's fixed-1.5 transform | **Only arm the reviewer recommends for a future prospective protocol** as candidate/control vs raw, with conditions: >48-min upper-tail guard, origin-known scheduled tipoff, more ISO weeks, persisted zero-dispersion audit; partial/rest-gap arms not advanced |
| II.1 stratified prior | Small overall CRPS gain (CI crosses 0), descriptive h0-return / 6+ rookie gains; `recent_workload` stronger; two tuning parameters paired-significantly worse on dev but selected within the predeclared 0.5% practical-equivalence band | Do not advance standalone; retest only combined with a workload update and with origin-known position/static bio coverage |
| II.2 robust workload | CRPS/MAE slightly worse than `recent_workload`; trigger too permissive; episode alerts/false/missed similar | Do not advance; auditable adapter/control retained; refit threshold on shift-labelled objective |
| II.3 duration transitions | Duration−constant effect small/late-horizon; both trail fixed workload | Do not advance; II.2 composition is diagnostic-optional |
| II.5 feasible rotation | Constraints exact and coverage improved, but CRPS/point accuracy worse; realized-lineup ceiling gap | Do not advance; diagnostic component for II.6 and future rotation work |
| II.6 joint weekly | Same-game coupling does not worsen weekly-high CRPS or strict-beat probabilities (mean Brier +0.0004 worse in A); role persistence worse; feasible-team arm limited to 2 real games (0/539 overlap with Task 2 weeks) | Descriptive; no release; reviewer ranks `joint_same_game` first for a predeclared fresh-origin matchup/win-probability comparison once verified locked/settled scores exist; locked-choice grading remains deferred |
| II.7 adaptive ensemble | Adaptive−frozen small, CI spans 0; calibration regression vs best single; dev tuning neutral; fit cutoff valid | Do not advance; needs genuinely earlier real OOF exports and box-line components |
| II.8 sequence minutes | Cold-start/thin-history gains for non-held-out players; held-out 0-debut/1–5 gains did not reproduce (0-debut held-out n=88 Δ+0.2225 vs non-held-out Δ−1.4956; 1–5 held-out +0.0926 vs −0.4412); established worse; under-covered; debut-enriched FPTS subset secondary | Do not advance; next evidence is dispersion recalibration, current-season refit and a cold-start-scoped fresh-origin protocol with held-out-by-depth disclosure |

Fresh prospective protocols for these arms are **not** in this batch's scope;
the frozen Part I pair continues independently.

### P.3 Follow-up evidence and known limitations

- II.7: earlier compatible real OOF exports and rescoreable box-line component
  exports; current diagnostic uses the already-inspected Task 2 paired
  predictions (confirmation fit → final-validation evaluation).
- II.6: real locked/settled scores for locked-choice grading; a feasible
  rotation draw package on the Task 2 2026-12 team-weeks (current II.5
  fixture covers its own 2025-12-02 games and synthetic 2027 audit games only,
  0/539 overlap).
- II.8: dispersion recalibration on earlier folds and a cold-start-scoped
  protocol; the current arm under-covers.
- II.1: origin-known position/static bio snapshot; longer/cross-class donor
  window for opening-week priors. Flagged shared quirk: `oe.build_pooled_profile`
  empty-rows branch seeds totals with `e0·prior` and adds `e0·prior` again;
  both arms and retained `online_update` inherit it identically (contrast
  unaffected). Review before a new prior artifact version.
- II.2/II.3: persistence/threshold fit on a shift-labelled objective; pin the
  II.2 module SHA if the composed arm is rerun (II.3 ran with the pre-edit
  module; signature/params unchanged).
- II.4: upper-tail/OT guard for base >48 minutes; unmatched OT labels; lead
  interaction instability in sparse cells; origin-known scheduled tipoff for
  lead stratification (current `leadHours` is replay tipoff); persist the
  zero-dispersion audit row (now in `zero-dispersion-audit.json`).
- II.5: DNP-aware primary-view objective, strict no-status sensitivity,
  origin-known open-minute allocation, real feasible package on Task 2
  2026-12 weeks for II.6 scenario A; serialized fixture budget tolerance is
  ~5e-6 (6-dp JSON, tolerance 1e-5) vs in-memory 1e-6; realized-oracle
  coverage 0.359 is a rounding artifact. Newly disclosed OT-period inference
  defect in `build_diagnostic.py` (`_game_ot_periods` divides team-seconds by
  25 instead of 50, so diagnostic OT games are recorded as `{0,2}`; mean
  budget 242.44 vs 242.50; realized-oracle uses actual totals and is
  unaffected): required fix before any next fixture/protocol revision, then
  re-pin and notify II.6; not fixed before freeze to keep the pinned fixture
  hash and II.6 integration stable.
- II.6: real locked/settled scores; retain A draws/pair records (currently
  aggregate-only); schedule-correction/eligibility parser fixed (8 official
  Out players stay `pending_final`, no metric impact).
- II.7: genuinely fresh earlier OOF component exports and box-line
  components; fixture now has SHA256SUMS; full-block probe persisted;
  ensemble tests 32.
- II.8: cold-start/thin-history claim limited by held-out-by-depth (see P.2);
  coherent-range aggregation fixed + regression test (full ranges minutes
  [0.5, 58.0], FPTS [−2.7, 109.15]; 1,200/1,200 rescore-exact); deterministic
  rerun (190 s) kept candidate SHA `f890744a…` and fit/store bytes; PIT
  deciles and missingness/cold-start disclosures corrected; II.1 independent
  control verified by review.
- I.1: exact true monotonic `caseLoopSeconds` for the full Task 2 run cannot
  be reconstructed (only epoch-corrupted sums were retained); future runs use
  the patched predictor. The frozen `final-summary.md` keeps its original
  wording; the erratum supersedes it.
- I.2: episode endpoint is descriptive; no threshold is justified by retained
  evidence; a real H24 prospective episode gate should use timestamp-based
  trigger knowledge and predeclared per-arm minima.
- I.4: three grader-only post-freeze patches are logged in
  `implementation/prospective-2027/part-1-task-4/post-freeze-patch.md`;
  frozen protocol bytes/rules, capture store and label content are unchanged.
  The frozen `artifacts.sourceHashes` pins for `model/pretip_grade.py` and
  `tests/test_pretip_grade.py` are freeze-time pins (current hashes recorded in
  `source-and-artifact-hashes.txt` and the merge report). Review items D1–D8
  are in the merge report: missed-slot/conditional coverage and rolling
  baseline fit cutoff require protocol v2; baseline component statuses
  (closing 42/48, role 47/48, matchup 48/48) disclosed; freeze-time dry-run
  pin is pre-P1 while the current fixture dry-run gives `grade-bffd7cb1…` with
  identical non-episode sections; leakage findings are reported but not yet a
  hard gate; i3 slot table/contract hashes fixed.
- I.1: erratum revision 2 (`80829daa…`) applies independent-review corrections
  to new erratum text only (frozen summary/scorecard untouched); revision 1
  (`d9dbe4a7…`) preserved at commit `6d0ecab`.
- II.1–II.4 and II.5–II.7 reviewer corrections are applied in reports/
  handoffs/evidence with "Reviewer corrections applied (2026-12-31)" notes;
  no metric, store, fit artifact or gate changed. II.8 corrections (code fix
  + deterministic rerun + report/evidence/hashes) are tracked in its handoff.

### P.4 Dashboard

Begin the standalone data dashboard next using the existing serving API and
saved forecasts while the prospective study collects outcomes. No Part II
candidate, experimental adapter or diagnostic reconstruction enters the
dashboard or serving defaults. The pre-existing `web/` dashboard app and
serving API changes on the baseline branch were preserved at migration
baseline `f8a780c`; verify them against the current API before presenting
ranges or matchup odds as calibrated. [Dashboard roadmap](plan.md#dashboard-roadmap)

## Pending dependencies and retained state

- The maintained capture/grading commands use the private consistent snapshot
  `data/eval/prospective-2027/working/pretip-20261230T1400Z.sqlite3`
  (`a5ec3230…`, gitignored) and read the main DB read-only (`ce5e85d2…`
  unchanged); the live capture store and grading artifacts live under
  `data/eval/prospective-2027/` (gitignored, retained locally).
- Full package-qualified suite at integration: see the merge report for exact
  counts and the pre-existing non-rename failures (all reproduced at
  `d84d5e8`; none were masked or deleted). New-batch suites all pass.
- Historical Task 2 evidence at `d84d5e8` is untouched; the Task 2 source
  commit remains `d84d5e8` for historical verification of the frozen scripts
  and `source-hashes.json` (the erratum and merge report list the live
  migration's changed hashes).
