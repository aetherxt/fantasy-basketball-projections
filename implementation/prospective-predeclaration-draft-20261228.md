# Revised draft prospective evaluation predeclaration — 2026-27 late-season comparison

> **Historical draft (superseded).** The final provisional predeclaration for
> the Stage 2 package is
> [prospective-predeclaration-stage2-20261228.md](prospective-predeclaration-stage2-20261228.md).
> This revision is retained for the review history.

**Status: DRAFT REVISION 2 for reviewer approval. Not approved.** No prospective
scored cases have been collected, no protected outcome values have been opened
for grading, and no candidate has been frozen for release. The reviewer must
approve or amend the protocol, candidate lineup, windows and capture schedule
before collection.

**Draft date:** 2026-12-28 local (HKT); 2026-12-27 UTC
**League / season:** Sleeper league `1411448359499075584`, NBA 2026-27
**Baseline:** `quarter-role-closing-6` through its ordinary production-equivalent
path, canonical primary Sleeper scoring version `37f110a6426b573b`.
**Independent advisory review:** [predeclaration-review.md](evaluation-run-20261228/predeclaration-review.md)
**Source audit:** [source coverage](evaluation-run-20261228/source-coverage-20261228.md) and
[coverage table](evaluation-run-20261228/coverage-table-20261228.md).
**Fixture-only capture/grading dry run:** [capture-dryrun-report.md](evaluation-run-20261228/capture-dryrun-report.md).

## 1. Development-gate consequence and proposed path

The authoritative historical intersection is **0 cases** for the released model
and every challenger because origin-known roster/schedule/final/discipline/label
revisions are missing. The retrospective diagnostics in `data/eval/20261227/`
cannot satisfy the frozen development gate of **500 distinct outcomes over 8
weeks**. This draft therefore defines two distinct paths:

- **Proposed provisional path (this season):** run a documented blind
  evaluation using retrospective diagnostics only for **candidate selection** and
  collect fresh prospective confirmation/holdout data. This can answer whether
  the proposed distributions improve on the released model. **Activation remains
  blocked** because the authoritative development gate is unmet.
- **Activation-eligible path:** require a new prospective authoritative
  development block (at least 500 outcomes / 8 weeks) before confirmation, then
  new confirmation and holdout blocks. Realistically this defers the complete
  sequence to the 2027-28 season.

The reviewer must choose which objective applies. If the activation-eligible
path is chosen, this draft's 2027-01-04..2027-03-31 dates must not be used for
confirmation/holdout; a new predeclaration with the prospective development block
must be issued first. The remainder of this draft describes the provisional path
and explicitly labels the activation blocker.

No candidate is active. The default remains `quarter-role-closing-6`, with
Doubtful/Out zero, strict Lock-In `FPTS > scoreToBeat`, Sleeper bonuses,
refresh-on-request, pruning off by default and temporary-only raw play-by-play.

## 2. Why a new confirmation window is proposed

The original confirmation block began 2026-12-16. No frozen side-by-side
challenger captures exist for 2026-12-16 through 2026-12-27; only production
snapshots for 2026-12-16/17 were saved. The original confirmation therefore
cannot be used as a challenger comparison. This is an explicit **protocol
amendment** requiring reviewer approval before any outcome opening.

Schedule facts from the audited official 2026-27 schedule:

| Window | Games | Dates | ISO weeks | NBA schedule weeks |
|---|---:|---:|---:|---:|
| 2026-12-16..2027-01-31 (original confirmation) | 359 | 46 | — | 7 |
| 2026-12-16..2026-12-26 elapsed | 83 | 10 | — | 2 |
| 2026-12-28..2027-01-03 (excluded) | 52 | 7 | — | — |
| Proposed new confirmation 2027-01-04..2027-01-31 | 212 | 28 | 4 | 4 (weeks 12-15) |
| Original holdout 2027-02-01..2027-03-31 | 401 | 53 | 9 | 9 (weeks 16-24) |

The audited `83/83 HTTP 200` box-score result for the elapsed games proves
endpoint availability only. Response bodies were not read and finality was not
inferred. No 2026-12-16..2027-01-03 outcome values may be used for candidate
tuning or threshold freezing without explicit reviewer approval.

**Proposed blocks:**

| Block | Proposed window | Minimum | Notes |
|---|---|---:|---|
| New confirmation | 2027-01-04T00:00Z..2027-01-31T23:59:59Z | >=200 distinct matched played outcomes over >=4 ISO weeks | Exactly 4 ISO weeks; no week margin. Extends from the original block but excludes the elapsed portion. |
| Final holdout | 2027-02-01..2027-03-31 (preserved) | >=200 outcomes over >=4 ISO weeks | Untouched; open only after confirmation passes. |

The first H24 capture for a 2027-01-04 game is at `2027-01-04T00:00:00Z` (the
earliest scheduled tipoff is `2027-01-05T00:00:00Z`). Reviewer approval and a
working capture must therefore be in place before that UTC instant. If approval
is not received, or the capture is not ready, this provisional plan is withdrawn
and deferred to a new 2027-28 predeclaration; no current-season confirmation or
holdout outcomes may be used for candidate selection.

If the reviewer wants a confirmation margin while preserving the current
season, an alternative is `2027-01-04..2027-02-07` (5 ISO weeks) for
confirmation and `2027-02-08..2027-04-11` (9 ISO weeks) as a new holdout. That
alternative supersedes the original holdout dates and requires explicit
approval; it is not the default.

## 3. Opening sequence and stop rules

1. **Stage 1 reviewer approval:** approve the provisional path, protocol
   amendment, windows, candidate lineup, source bundle, storage location and
   capture schedule.
2. **Mandatory Stage 2 pre-capture freeze verification:** before the first
   origin, the execution agent must produce a clean, committed code baseline;
   package the composed candidate; implement and validate the live source/
   serving adapter for every approved arm; record the full consumed-evidence
   ledger, source DB/dataset hashes and exact freeze hashes; and repeat the
   capture/grading dry run. These are conditions of capture, not deferred items.
3. Capture forecasts for confirmation and, when the holdout begins, for the
   holdout as well, all before each tipoff. Keep holdout outcomes sealed until
   confirmation passes. Do not open any outcomes for tuning.
4. At confirmation close, verify capture completeness and requested/eligible
   counts. Reviewer approves opening confirmation outcomes for grading. If fewer
   than 200 distinct matched played outcomes or fewer than 4 usable ISO weeks
   exist after grading, or any primary/secondary gate fails, **stop**: do not
   open holdout, do not retune on holdout, and document the failure.
5. Only after confirmation passes may the reviewer approve opening the untouched
   holdout. If holdout fails, no activation. Holdout is not a rescue sample.
6. Activation remains a separate decision after all gates and evidence pass;
   under the provisional path the development gate remains unmet and activation
   is impossible.

Confirmatory outcomes are not opened to select among arms or tune any weight,
calibration or threshold. Failure at confirmation ends the provisional attempt.

## 4. Candidate lineup and review-tier distinction

### 4.1 Proposed lineup

| Arm | Suggested identifier/version | Representation | Frozen configuration / role |
|---|---|---|---|
| Released model | `quarter-role-closing-6` | Production ordinary forecast | Production-equivalent path; all rolling/calibrated components as ordinarily selected at each origin |
| Direct head | `direct_gbdt_score_quantile` / `part2-task2-direct-quantile-2` | Score-only, 23-quantile grid | Fold-6 artifact; 15 leaves, 80 min leaf, 200 iterations, lr 0.05, l2 1.0, seed 20261220; earlier-fold calibration |
| Forest head | `forest_historical_box_score_simulator` / `part2-task3-forest-weighted-box-lines-2` | Coherent 16-field box lines | Fold-6 artifact; 200 trees, depth 10, leaf 40, max features 0.75, seed 20261220 |
| Composed head | proposed `part2-task7-composed-prospective-1` | Coherent 16-field box lines with aligned minutes | Minutes/shooting/counts fold-6 component artifacts; deterministic earlier complete-discipline donor stream |
| Recent reference | `recent-empirical-baseline` / `recent-empirical-baseline-oof-v2-2-diagnostic-block` | Score-only empirical reference | Part II recent-score reference only; not the released model; component of research mixtures only |
| Base score mixture | proposed `score-mixture-direct-forest-recent-v1` | Score-only mixture of direct/forest/recent draws | Fold 1-4 weights: direct `0.7146371842869518`, forest `0.21888674290046467`, recent `0.06647607281258344` |
| Extended score mixture | proposed `score-mixture-four-arm-v1` | Score-only mixture direct/forest/recent/composed | Fold 1-4 weights: direct `0.43096811210011515`, forest `0.14314790925872772`, recent `0.03663165295632291`, composed `0.3892523256848343` |
| Coherent-box mixture | proposed `box-mixture-forest-composed-v1` | Mixture of forest/composed complete lines | Fold 1-4 weights: forest `0.36832957266990635`, composed `0.6316704273300936` |

**Review-tier distinction:**

- **Release-candidate individual arms** are the released model comparator,
  direct, forest and composed. The proposed lead individual challenger is the
  **composed** head (best individual diagnostic CRPS on the completed folds 5-6
  and 786-case authoritative cohort), conditional on freezing a compatible
  serving bundle. If that cannot be completed by Stage 2, the reviewer must
  choose forest or direct as the lead individual candidate.
- **Research ensemble arms** are the base score mixture, extended score mixture
  and coherent-box mixture. They are captured for evaluation but are **not**
  proposed for activation. They are not gate-compatible as currently constructed:
  the diagnostic weights used a direct SLSQP CRPS fit without the frozen
  lambda/expanding-fold selection, the score mixtures include the recent
  reference and omit the released baseline, and the frozen ensemble gate expects
  the released baseline as a component. A whole-line released baseline does not
  exist, so a baseline-containing coherent-box ensemble is also blocked by
  representation. The lead **research** ensemble is the coherent-box mixture.
  To become a release candidate, a mixture must be refit/expressed under the
  frozen gate or the reviewer must approve a documented amendment.
- The minimum lineup for this provisional capture is therefore the released
  model, direct, forest, composed and the coherent-box mixture. The score
  mixtures are additional research arms. The reviewer may remove arms; adding a
  new arm after approval requires a protocol amendment. Composed and the
  coherent-box mixture still require Stage 2 serving packaging/mixture-sampler
  work; a fallback lineup without them needs reviewer approval.

### 4.2 Evidence supporting the lineup

All are retrospective diagnostics, not authoritative evidence:

- Completed development folds 5-6 common universe (12,050 cases, 4,057 outcomes,
  7 ISO weeks): CRPS direct `3.289394`, forest `3.268076`, composed `3.254636`,
  recent `3.775836`, frozen four-arm score mixture `3.231504`, frozen
  forest+composed coherent-box mixture `3.222759`.
- 1,268-case cohort, common authoritative 786 cases (7 ISO weeks): CRPS against
  the released diagnostic comparator: comparator `3.344511`, direct `3.376087`,
  forest `3.350040`, composed `3.342381`, base score mixture `3.344957`,
  extended four-arm score mixture `3.319669`, coherent-box mixture `3.308397`.
  No arm's paired 95% CRPS interval upper endpoint was below zero; every arm
  failed the frozen development gate because the cohort has 7 ISO weeks.
- The lead ensembles' diagnostic advantage is therefore a point-estimate
  observation, not a demonstrated gate pass.

## 5. Candidate freeze manifest (provisional)

The following artifacts and hashes identify the proposed frozen challengers.
Artifacts are the current v2 diagnostic outputs; exact freezing requires the
reviewer decision and a final approval record. The production repository commit
at freeze is the commit containing this draft's related evaluation scripts
(`4c0c928d0d0b8a6da8fc24af453467d48e5a0326` for the code/serving dry-run
baseline; later approval-package commits contain only documentation/evidence
updates); production model files were not changed by the evaluation work.

| Arm | Fit/calibration cutoff | Artifact(s) and SHA-256 |
|---|---|---|
| Released baseline | per-origin production selection | `fantasy_projections/model.py` `7aa6a6a5...404a6a0`; `service.py` `c18b1171...4d6678eb5`; `replay_origin.py` `8b293abd...a5a360`; version `quarter-role-closing-6`. Per-origin selected role/closing/calibration artifact hashes must be recorded at capture. |
| Direct | model cutoff `2026-10-22T11:59:59.999999Z` (training targetDate <= 2026-10-21); calibration through 2026-10-21 | `data/eval/20261227/direct-oof/folds/fold6/payload.json` `08272dca...a3a49`; `artifact_manifest.json` `1ede25b9...5f5c4`; `arrays.npz` `464fe0fc...61bcb3`; calibration `calibration/fold6.json` `4ccdb164...24b312c`; script `eval_direct_oof_v2.py` `3f4643c7...5c9ab` |
| Forest | cutoff `2026-10-22T11:59:59.999999Z` (training targetDate <= 2026-10-21) | `data/eval/20261227/forest-oof/artifacts/fold6/payload.json` `fc476caf...29b46a2`; `artifact_manifest.json` `02f7a265...8ef9cc0`; `arrays.npz` `08977642...ddc0fd`; script `eval_forest_oof_v2.py` `09c27208...6a7a2` |
| Composed | component cutoffs `2026-10-22T11:59:59.999999Z` (training targetDate <= 2026-10-21); discipline donors from the same earlier slice | Minutes fold6 payload `7ede0fcd...4bf60a3`, manifest `71ab29ba...95773a43`, arrays `08385ad9...d7d26423`; shooting fold6 `models.pkl` `8bbfe7e1...c796a4d6`, payload `4b37c33e...86c4c2`, manifest `76b2da4a...dc9f`; counts fold6 payload `afc14ce4...45166d`, manifest `f0c96046...dbacc4`, arrays `fffdac83...62573`; composition script `eval_composed_oof_v2.py` `0952020f...4ebf35f`. No single packaged composed artifact exists yet; the component artifacts plus script define the candidate. |
| Recent reference | per-origin recent history only; no fitted artifact | `implementation/scripts/eval_recent_baseline_oof_v2.py` `44817197...0eb02`; class `ml_replay.RecentEmpiricalBaseline`; last-20 player / last-200 league selection strictly before origin; 320 draws. Diagnostic-only component of research mixtures. |
| Mixtures | weights fit folds 1-4 only | `data/eval/20261227/scorecard-oof/weights.json` `48ac6c61...3b75a`; scorecard script `eval_common_scorecard_v2.py` `ed9bbfe3...c775bf`. Research only; gate compatibility still open. |

Exact full hashes must be copied into the approval record rather than relying on
abbreviated prefixes. The live serving command/artifact loader for the frozen
direct/forest/composed candidates and the production baseline must be included
in the final approval record before the first capture. The fixture dry run used
the retained development exports; it did not implement a live model-serving
adapter.

The complete full-length hash list is in
`implementation/candidate-freeze-manifest-draft-20261228.json`; this JSON is a
draft and follows the approval and artifact-hash updates listed above. It also
records the source database/v2 dataset file hashes and the per-arm fit-manifest
hashes; a full consumed case/outcome/calibration/donor ledger remains a
mandatory Stage 2 pre-capture freeze item.

Per-arm fallback policies for the live capture must be frozen with the approval:
the released model uses its ordinary production fallback; direct, forest and
composed have no cross-arm baseline fallback unless the reviewer declares one;
missing challenger forecasts are recorded and excluded from paired quality
metrics, never silently substituted. Official Doubtful/Out zero applies
consistently to all arms; unknown status is not a zero.

## 6. Population, game set, and forecast origins

- **Case identity:** `caseId = origin|targetDate|playerId|gameId` using the
  existing `replay_origin.case_id` rule, with `outcomeId =
  targetDate|gameId|playerId`, scoring version included in the capture manifest,
  and unique `(outcomeId, origin)` membership. No outcome-conditioned case
  selection is allowed in prospective capture.
- **Population:** all players in the canonical Sleeper/NBA player mapping with
  an origin-known team assignment and a scheduled NBA regular-season game at the
  origin. Include players on two-way NBA roster spots when the origin-known
  roster includes them; exclude G-League-only players and players without
  origin-known team membership with explicit reasons. Suspended, inactive,
  doubtful and out players remain in the requested universe and are classified
  by status (Out/Doubtful zero; unknown not zero). The user's Sleeper roster is
  reported separately as a required coverage table.
- **Games:** regular-season games only; exclude preseason, All-Star and playoff
  games. Use the official schedule revision known at the origin. A game
  postponed before the origin is not an opportunity. If a game is postponed or
  rescheduled after capture, preserve the original capture; grade only if the
  final canonical game is played with the same game/player identity and final
  tipoff is after publication (otherwise exclude with reason). If tipoff is
  moved earlier than publication, exclude. Use the actual final tipoff for the
  timing check and retain the origin-known scheduled tipoff.
- **Horizons:** capture at `H24` (target 24 hours before scheduled tipoff;
  primary-origin eligibility only for publication/origin within ±30 minutes of
  the target) and `H2` (target 2 hours before tipoff; eligibility only within
  ±15 minutes). The shared M1 origin is the frozen source-snapshot timestamp; all
  arms are computed from that snapshot. Individual arm compute timestamps are
  recorded, and the publication time must be before the target tipoff. Captures
  outside tolerance are recorded as `horizon_out_of_tolerance` and excluded from
  primary metrics; they may be reported descriptively.
- **Repeated origins:** each eligible horizon gets a share of the outcome weight;
  the per-outcome weights sum to one over included origins. If one horizon is
  missing for all arms, the other horizon carries the full weight; if an arm is
  missing a horizon, it is absent for that origin in paired comparisons and the
  missing count is reported. After the common paired-arm eligibility filter,
  per-outcome weights are recomputed over the included paired origins so they
  sum to one again; the weight-sum and excluded-origin counts are reported.

## 7. As-of source rules and publication deadlines

The source snapshot for an origin must be saved with retrieval time, URL/source,
any independently supported publication/Last-Modified time, SHA-256 and fields
used. Sources with no publication time use retrieval time as first verifiable
availability; a later observation may never be backdated or used for an earlier
origin. Date-only values are treated conservatively at end of UTC day and
labelled non-authoritative if used.

| Source | Live origin rule |
|---|---|
| NBA schedule / calendar | Official NBA schedule snapshot fetched at origin; save raw file/hash/time; use its game IDs, tipoffs and week numbers. |
| NBA finals / box scores | Official NBA box scores for games already final and available strictly before origin; save metadata/hash; never use target-game outcomes. |
| Roster / team membership | Sleeper league/player metadata and official team roster snapshots at origin; record retrieval time/hash; no later roster changes backdated. |
| Injury / availability | Official NBA injury-report page or PDF edition fetched at origin; record publication time if present, otherwise retrieval time; Out/Doubtful zero only with documented official status. |
| Scoring / league settings | Sleeper league settings at origin; canonical scoring weight map and scoring version; record hash. |
| Role / closing / calibration artifacts | Only artifacts whose fit and availability timestamps precede origin; record artifact hash and selection; otherwise record unavailable/fallback. |
| Play-by-play / advanced | Temporary-only; if used, official/archived source known before origin; do not persist raw play-by-play. |

Publication deadline: all arm outputs must be written and hashed before the
target tipoff and inside the declared horizon tolerance; the capture manifest
records the actual issuance clock, source snapshot hash, code and model hashes,
and per-arm coverage. Late, duplicate/conflicting, or post-tip publications are
ineligible. No protected outcome payload may be used for tuning; live scoreboard
or box-score endpoints that can contain protected outcomes are accessed only for
metadata where the protocol permits availability checks.

The released model's production-equivalent path must be used (not the recent
reference, and not a fallback labelled as released). The historical comparator's
`non_authoritative_uncalibrated_diagnostic` classification means the historical
diagnostics cannot substitute for a verified production reference; the live
capture must record the actual per-origin classification and if no verified
production reference exists, activation remains blocked.

### Outcome finality, corrections and pending finals

Grading uses the shared authoritative result classifier and final coverage
evidence, not the mere presence of a file or HTTP 200. A verified final requires
the final game/player identity, complete required scoring line, verified
discipline where the active weights require it, and authoritative final
completion state. If a verified final is corrected during the retained grading
window, the grader selects the latest valid final revision available at the
declared grading cutoff, preserves the prior grade and correction audit, and
recomputes affected cases from saved draws. If the required final is missing,
conflicting, incomplete or not yet authoritative, it is counted as
missing/pending and excluded from authoritative metrics; it is never
zero-filled or silently converted to a DNP. Documented nonappearances/DNPs are
counted separately from pending or unavailable results. Official Out/Doubtful
zero remains the separate external-status override. The grading procedure must
reproduce the same rule in the fixture dry run and in live grading.

## 8. Scoring, thresholds, metrics and gates

- **Scoring:** canonical primary Sleeper weights with exact bonuses and
  discipline fields; scoring version `37f110a6426b573b`. The canonical weight
  map from the frozen manifest is: `pts 0.5`, `reb 0.0`, `ast 0.75`, `stl 1.5`,
  `blk 1.5`, `to -0.5`, `tpm 0.4`, `fga 0.15`, `fgmi -0.2`, `oreb 0.7`,
  `dreb 0.5`, `dd 1.25`, `td 2.5`, `tf -0.5`, `ff -1.0`, `bonus_ast_15p 3.0`,
  `bonus_pt_40p 2.5`, `bonus_pt_50p 5.0`, `bonus_reb_20p 3.0`. There is no
  separate `ftm` or `pf` weight in this map. The exact manifest weight map
  (including any aliases and zero-weight fields) governs; record its hash at
  capture.
- **Metrics:** paired CRPS primary; median MAE; quantile pinball at 0.10, 0.50,
  0.90; empirical coverage and width for 50% and 80% intervals; strict-threshold
  Brier and reliability at the frozen grid `[10.6, 16.5, 19.95, 22.35]` with
  strict `FPTS > threshold` (ties do not beat); paired differences with
  week-block bootstrap, 2,000 replicates, seed `20261220`. Report lead-time,
  role, history, minutes/schedule subgroups; claims require >=50 distinct
  outcomes and >=4 weeks, otherwise descriptive.
- **Subgroup buckets (frozen canonical strata):** `roleBucket` is
  `unknown_zero_history` when there is no history, `starter` when the
  origin-known HMM start signal (or recent start rate) is at least 0.5, `bench`
  otherwise, and `role_unknown` if no start signal; `historyBucket` is `zero`,
  `sparse_1_4`, `developing_5_19`, or `established_20_plus` from prior played
  games; `leadBucket` uses the existing 0-48h / 48-120h / 120h+ rule and the
  horizon id (`H24`, `H2`) is reported separately; `restBucket` is
  `back_to_back`, `short_rest_2_3`, `normal_rest_4_plus`, `unknown_rest`;
  schedule home/away is reported separately. The same canonical strata fields
  must be present in the live case manifest.
- **Secondary limits:** median MAE deterioration <=0.10; pinball relative
  deterioration <=0.005; per-threshold strict Brier deterioration <=0.002; Lock-In
  odds Brier deterioration <=0.001; mean Lock-In calibration error deterioration
  <=0.01; worst subgroup results; primary limits are >=1% CRPS improvement,
  strict Brier deterioration <=0.001, 50%/80% coverage error deterioration <=0.02
  each, and bootstrap CRPS upper endpoint <0. All are reported, not selectively
  dropped.
- **Sample minima:** confirmation and holdout each >=200 distinct matched played
  outcomes over >=4 week blocks; development would require >=500 over >=8 weeks.
  The retrospective development evidence does not satisfy the authoritative
  development gate (0 authoritative cases). Under the provisional path this
  remains an activation blocker.
- **Week definition:** the existing frozen gate implementation uses ISO week
  blocks. This draft proposes ISO week blocks as binding for primary metrics and
  reports NBA schedule weeks separately; both definitions are 4/9 weeks for the
  proposed windows. The reviewer must rule on any future ambiguity.
- **Threshold provenance:** the task text and frozen policy name the fixed grid
  above, while the policy's future-block rule calls for refreezing thresholds
  from verified played outcomes strictly before each block opens. This draft
  requires a reviewer ruling. Until then, use the fixed grid as the provisional
  primary grid and do not use 2026-12-16..2027-01-03 outcomes for threshold
  freezing. Any alternative requires explicit approval and recorded provenance.

## 9. Mixture construction (research arms only)

The diagnostic mixtures were fit on folds 1-4 by direct constrained CRPS
optimization. They are not represented as gate-compliant packages. For the
fixture dry run and the proposed research-arm grading, CRPS, pinball and Brier
are computed from the exact weighted mixture of the frozen component draws, and
50%/80% coverage and widths use the deterministic stratified mixture-quantile
construction in the scorecard (`MIXTURE_SAMPLE_DRAWS=3200`: allocate
`floor(3200*w)` draws per component plus largest-remainder allocations, use
component empirical quantiles at `(i+0.5)/n`, then compute mixture quantiles;
the construction uses no random seed). Component draw seeds are the captured
case seeds and all components share the same case/origin. If the gate requires
an empirical 320-draw mixture representation, it must be produced by the
frozen gate-compliant ensemble sampler after the required refit; no ad hoc
resampling seed may be added. Any release-candidate mixture must be refit with
the frozen optimizer/lambda/expanding-fold policy and include the required
released-baseline component or have an approved amendment. The recent reference
is an explicit component of the research score mixtures, not a hidden or
released baseline.

## 10. Lock-In, Part I, and activation constraints

- **Lock-In:** only independently evidenced contemporaneous decisions with
  decision time, deadline, eligible game set, action, score-source evidence and
  score to beat count. The live capture must record these at decision time
  through the existing Lock-In interface; one-game weeks and strict ties must be
  included explicitly. The collection procedure is: at each weekly decision
  time, record through the existing Lock-In CLI/API before the user's deadline
  the decision id, league, roster, player, week, `decision_at`, `deadline`,
  `score_to_beat`, eligible `game_ids`, action, `score_source` and
  `eligibility_source`, plus any independently verifiable evidence reference;
  retain the actual publication/time evidence and do not backfill or synthesize
  decisions. The eligible game set must match the verified weekday game set
  used for grading; one-game weeks and strict ties are retained exactly. A
  week with missing decision or score-to-beat evidence is reported separately,
  not imputed. If no verified decisions are collected, Lock-In
  Brier/calibration gates remain pending and activation is impossible. Lead
  calibration separately requires at least 150 held-out cases, 40 per supported
  bucket, four distinct week blocks and 80% verified timing; no current data
  meet this. The reviewer must set any additional minimum verified weekly
  decision count before activation-path collection.
- **Part I dependencies:** the composed arm uses minutes, shooting and count
  heads, so the applicable Part I gates (role/form, minutes attainment, closing,
  teammate absence, scorecard retention) remain pending. This predeclaration does
  not activate or satisfy any Part I candidate gate. Any future activation must
  pass the production API/CLI regressions and preserve official Doubtful/Out
  zero, strict Lock-In, Sleeper bonuses, refresh-on-request, pruning-off and
  temporary-only raw play-by-play.
- **No activation:** no candidate is active; none of these arms can be activated
  under the provisional path while the development gate and verified released
  comparator are missing. Failed/inconclusive comparisons remain documented.

## 11. Reviewer decisions required before collection

1. Choose the objective: **provisional blind evaluation with activation
   blocked**, or **activation-eligible path** requiring a new prospective
   development block and likely 2027-28 deferral.
2. Approve the protocol amendment excluding 2026-12-16..2027-01-03 from the
   challenger comparison and approving 2027-01-04..2027-01-31 as confirmation
   plus the original 2027-02-01..2027-03-31 holdout. Confirm the alternative
   margin window if preserving the original holdout is not required.
3. Approve or remove arms from the proposed lineup and resolve the lead
   challenger: proposed lead individual arm `composed`; proposed lead research
   ensemble `box-mixture-forest-composed-v1`. Confirm the ensemble arms are
   research-only unless refit under the frozen gate.
4. Approve the draft freeze manifest and choose the sequencing: either approve
   the protocol now with a mandatory Stage 2 pre-capture freeze verification, or
   require Stage 2 (clean commit, packaged composed artifact, live serving
   adapter, full source/consumed-evidence ledger, exact hashes and another
   dry run) before protocol approval.
5. Decide the opening sequence: holdout forecasts may be captured on schedule
   while holdout outcomes remain sealed; holdout outcomes open only after
   confirmation passes; confirmation failure stops the season's provisional
   attempt.
6. Rule on the week definition (proposed ISO binding with NBA weeks reported) and
   threshold provenance (fixed grid versus future-block refreeze), including
   whether any 2026-12-16..2027-01-03 outcomes may be used for threshold
   freezing or released-model diagnostics.
7. Approve the H24/H2 capture schedule and tolerance, source bundle, freeze
   code/commit, live capture adapter, storage/retention location, and the use of
   an isolated restored DB copy for write paths.
8. Decide whether the fixture-only capture/grading dry run is sufficient for
   Stage 1 or require the live serving adapter, packaged composed candidate and
   another dry run as conditions of Stage 2.
9. Approve the Lock-In collection procedure and minima, or explicitly record
   that Lock-In gates remain pending and activation is impossible this season.
10. Confirm the source-audit correction: live scoreboard bodies were fetched for
    game counts only; no score fields were extracted, stored or used; box-score
    HTTP 200 is endpoint availability, not verified finality.

## 12. Fixture-only capture/grading dry run

Command:

```bash
cd /home/aether/Documents/fantasy/fantasy-projections
PYTHONDONTWRITEBYTECODE=1 fantasy_projections/.venv/bin/python \
  implementation/scripts/eval_capture_dryrun_20261228.py
```

The dry run used the already-inspected 786-case authoritative subset of the
1,268-case development cohort, 13 origin batches, 8 arms, 320 draws, 13 capture
manifests, 65 content-addressed blobs and 786 case-origin records. It validated
idempotent recapture, late/equal-to-tipoff rejection, duplicate/conflict
rejection, explicit missing-arm accounting, corrected-final revision selection,
missing/pending-final handling, and exact reproduction of the retained arm and
paired CRPS results (max diff 0.0). All outputs are fixture-only; see the
[dry-run report](evaluation-run-20261228/capture-dryrun-report.md) and
`data/eval/20261228/capture-dryrun/`.

The updated dry run also performs a bounded **actual serving check** on six
development cases from one origin (origin `2026-10-31T12:00:00Z`, target
`2026-11-01`), invoking:

- the released production-equivalent comparator provider on an isolated
  read-only DB copy; its score draws matched the retained comparator draws
  exactly (max diff 0.0), all six retained the
  `non_authoritative_uncalibrated_diagnostic` classification;
- the direct fold-6 artifact raw and with its retained calibration; maximum
  difference vs retained float32 arrays was `1.83e-6` (tolerance `1e-5`);
- the forest fold-6 artifact; score and minutes draws matched exactly (0.0).

The recent reference and three mixtures were replayed from retained component
draws in the main fixture store and recorded as missing arms in the serving
store; they were not re-invoked. The composed arm was **not invoked**: reusable
composition code exists, but there is no frozen compatible fold-6 serving
bundle, and the copied legacy task-4-6 head artifacts are feature version 1
with older cutoffs. Retained composed arrays came from offline composition of
fold-6 component arrays. The serving store recorded one capture manifest, three
content-addressed blobs, six case records and one idempotent recapture; source,
code, model hashes and publication metadata were recorded. Publication time was
fixture-simulated as the source origin, with actual invocation time retained in
the serving check metadata.

Remaining before live capture: a packaged compatible composed serving bundle
(or a reviewer decision to remove composed from the live lineup), a live source
adapter for origin-known schedule/roster/injury revisions and real issuance
times, actual H24/H2 scheduling, production-equivalent invocation of every
approved arm with complete coherent-line storage/rescoring, verified final
revisions with finalization times, a verified released production comparator,
prospective Lock-In evidence, and approved storage/retention. The dry run does
not authorize or register live capture.

## 13. Reference commands and artifact locations

- Source audit: `implementation/scripts/audit_source_coverage_20261228.py` (read-only; HTTP metadata and game-count metadata only); outputs under `implementation/evaluation-run-20261228/`.
- Capture/grading dry run: `implementation/scripts/eval_capture_dryrun_20261228.py`; outputs under `data/eval/20261228/capture-dryrun/`.
- Candidate freeze artifacts: `data/eval/20261227/direct-oof/`, `forest-oof/`, `minutes-oof/`, `shooting-oof/`, `counts-oof/`, `composed-oof/`, `recent-baseline/`, `scorecard-oof/`, `released-comparator/`.
- No live capture or prospective outcome collection has started. The reviewer's
  approved and hashed predeclaration, freeze manifest and approval record must
  be recorded before the first origin.
