# Advisory review of the draft prospective predeclaration

**Status: ADVISORY REVIEW ONLY.** This memo is not reviewer approval, does not
approve a protocol change, does not freeze a candidate, and does not authorize
collection, activation, or opening any protected outcome. No protected
outcome values were opened for this review and no scored cases were collected.

**Reviewed:** `implementation/prospective-predeclaration-draft-20261228.md`,
`implementation/evaluation-run-20261228/source-coverage-20261228.md`,
`implementation/evaluation-run-20261228/coverage-table-20261228.md`,
`implementation/evaluation-run-20261227/scorecard-oof-report.md`,
`implementation/evaluation-run-20261227/cohort-1268-arms-report.md`, and the
updated handoff in `plan/tasks.md`. Supporting manifests, frozen gate code and
`implementation/scripts/audit_source_coverage_20261228.py` were inspected read
only.

## Verdict

**Needs revision.** The proposed prospective direction is defensible and the
source audit supports moving to prospective setup. The draft is not yet
operationally complete or fully consistent with the task text and frozen
release gates. In particular, the retrospective development basis cannot
satisfy the development gate, the candidate mixtures/weights are not yet shown
to be expressible under the frozen ensemble gate, and the freeze manifest,
commands, dry-run and Lock-In procedure are missing. The window proposal can
become ready for a reviewer decision after the must-fix items below.

## Requirement-by-requirement findings

### 1. Proposed windows and fallback

- **Validity of the shortened confirmation.** The original confirmation
  (2026-12-16..2027-01-31) cannot be used for a challenger comparison over its
  full length because no frozen paired challenger captures exist for the
  elapsed portion. A new 2027-01-04..2027-01-31 confirmation is a **shortened
  subset of the already-predeclared confirmation block**, not a wholly new
  block. That can be valid only if the reviewer records an explicit protocol
  amendment before any capture/outcome opening and the dates remain untouched
  until then. The draft asks for this, but should say plainly that this is a
  protocol amendment to the predeclared confirmation window.
- **Date/count arithmetic error.** The draft says 2026-12-28..2027-01-03 has
  "55 games." The audited schedule gives **52 games / 7 dates**, and
  264 - 212 = 52. The source-audit window summary is internally consistent at
  264 games for 2026-12-28..2027-01-31; the draft's 55 is wrong.
- **Sample margin is exactly the minimum.** 2027-01-04..2027-01-31 has
  212 scheduled games / 28 dates / 4 ISO weeks and 4 NBA schedule weeks. This
  meets the 200-outcome/4-week minimum on paper but leaves no week margin. A
  loss of one usable week from postponements or capture failure would fail the
  minimum. Add an explicit stop/defer rule for fewer than 200 distinct matched
  played outcomes or fewer than 4 usable weeks.
- **Holdout is not the fallback's only dependency.** The original holdout
  (2027-02-01..2027-03-31) is still unstarted and can remain protected. But the
  frozen predeclaration's untouched-holdout block is to be opened **only after
  confirmation passes**. The draft is silent on this sequencing and reads as if
  confirmation and holdout are both evaluated regardless. State the opening
  sequence explicitly.
- **Fallback to 2027-28 is conceptually adequate but incomplete.** It should
  state that deferral requires all of: a new authoritative development block,
  confirmation and holdout predeclared before collection; and no use of
  2026-27 confirmation/holdout outcomes for candidate selection. It should also
  give a concrete deadline (the first necessary H24 capture for 2027-01-04,
  expressed in UTC, not merely "before 2027-01-04").
- **No-capture period is cleanly separated.** Excluding 2026-12-16..2027-01-03
  from the challenger comparison is consistent with the fact that no frozen
  side-by-side challenger captures exist. The draft should state whether any of
  those dates' outcomes may later be opened for released-model diagnostics or
  threshold freezing; today that is ambiguous and could contaminate the new
  confirmation if used to select thresholds/candidates.

### 2. Candidate lineup, versions, cutoffs, activation and weights

- **Not frozen yet.** Identifiers are "suggested"/"proposed," artifact hashes
  are deferred to a later "review freeze manifest," and no code commit, source
  DB hash, calibration artifact hash, or exact serving path is recorded. That
  is not a frozen candidate under the protocol. The freeze manifest must be
  part of the predeclaration reviewed before the first origin.
- **Per-artifact fit cutoffs are incomplete.** "All challenger fits are frozen
  at the fold-6 static cutoff 2026-10-22T11:59:59.999999Z" is not accurate for
  all consumed evidence: the mixture weights were fitted on folds 1-4, and
  direct-head calibration uses earlier folds through 2026-10-21. Record a
  per-artifact table (model fit cutoff, calibration fit cutoff, mixture-weight
  fit cutoff, consumed evidence range, code/artifact hashes, seed, draw count,
  output kind, serving path). The task requires a producing fit-cutoff and
  consumed-evidence ledger.
- **Potential gate incompatibility for the mixtures.** The diagnostic scorecard
  fitted mixture weights with a direct SLSQP CRPS objective on folds 1-4, with
  no lambda regularization and no expanding-fold lambda selection. The frozen
  ensemble gate predeclaration and `fit_ensemble_weights` require lambda
  selection and, in `ml_ensemble.py`, treat `baseline_component_id` as a
  required member of `component_ids`. The draft's base/extended/box mixtures
  omit the released model and do not state how they are converted into a
  frozen gate package. Before freezing, either (a) refit the gate-compliant
  weights (including the released-baseline component or a documented equivalent)
  or (b) explicitly amend the frozen optimizer/gate. Do not silently use the
  diagnostic weights for a release candidate.
- **Missing "recent" arm definition.** The base and extended score mixtures
  include recent-empirical draws, but the lineup table has no recent arm row,
  version, artifact, serving path, history window or seed. A diagnostic
  reference should not be a hidden mixture component. Either freeze it as a
  real candidate component with its own manifest or remove it from every
  candidate mixture.
- **Internal lineup contradiction.** The draft calls the coherent-box mixture
  the lead proposed challenger, then says the smaller minimum lineup may omit
  the box mixture while retaining the base score mixture. The lead challenger
  cannot be optional if it is proposed as the lead. Resolve whether the box
  mixture or the base score mixture is the primary candidate.
- **Mix-and-draw construction is not operational.** The scorecard used a
  deterministic stratified 3,200-draw mixture sample for coverage/width while
  the draft says every challenger outputs 320 draws. Define exactly how
  mixture membership is sampled per draw, the seed policy, whether CRPS/pinball/
  Brier use the exact weighted mixture or the 320 empirical draws, and how
  coverage/width are computed. The gate requires at least 320 draws per
  component; the final comparison may be expected to use the shared scorer.
- **Baseline version and fallback are not frozen.** `quarter-role-closing-6`
  is named, but its exact artifact/code identity, per-origin configuration and
  serving fallback policy are not. "All rolling/calibrated components as
  ordinarily selected" is under-specified for an auditable freeze. Record the
  baseline version/hash, exact production-equivalent command, and fallback
  policy.
- **Activation/preservation constraints are not restated.** Add a short
  statement that no candidate is active, the default remains the released
  model, and any later activation still requires all gates plus API/CLI
  regressions and the existing Doubtful/Out, strict Lock-In, Sleeper-bonus,
  refresh, pruning and temporary-play-by-play constraints.

### 3. Retrospective diagnostic development basis for candidate freeze

- **The key issue is not just "not authoritative"; it is that the development
  gate remains unmet.** Using retrospective v2 OOF diagnostics for provisional
  candidate selection may be acceptable as documented development-only
  selection if the reviewer explicitly accepts that risk. It cannot satisfy
  the frozen development gate (500 distinct outcomes / 8 weeks) because the
  coverage audit finds **0 authoritative cases** and the v2 artifacts lack
  validated origin provenance and fit-label availability. The task says to
  apply the existing gates; a plan that uses only retrospective development
  cannot reach activation even if Jan-Mar 2027 confirmation and holdout pass.
  The draft currently presents this as a freeze decision but not as an
  activation-blocking gate consequence. Add that consequence explicitly.
- **Additional prospective development block.** If the objective is activation
  under the existing gates, the reviewer should require a **new prospective
  authoritative development block** before confirmation (and normally before
  holdout). The proposed 2026-27 Jan-Mar dates cannot supply it; the realistic
  path is to defer the full development/confirmation/holdout sequence to
  2027-28. If the reviewer instead wants to proceed with a provisional Jan-Mar
  2027 blind test, record a documented variance and state that activation
  remains blocked by the development gate.
- **Candidate selection evidence itself is weak.** The proposed lead's best
  diagnostic row is only 7 ISO weeks, its 786-case comparison is
  non-authoritative, and no arm's paired CRPS 95% upper endpoint is below zero.
  That is accurately disclosed, but it should appear next to the proposed
  freeze as a reason the reviewer may reject the development basis or ask for
  a prospective development block.

### 4. Population, game set, horizons, deadlines, as-of rules, fallbacks, scoring, metrics, minima and Lock-In

- **Population/game set.** "All NBA players ... with an origin-known team
  assignment" needs an operational definition: source for team/roster
  membership at origin, treatment of two-way/G-League/inactive players,
  players absent from the injury report, suspended players, and players whose
  game is later postponed. The league-wide population and user's roster report
  are correctly separated, but coverage of the user's roster is not specified
  as a required output table.
- **Horizon eligibility is not fully specified.** The draft defines H24 ±30
  minutes and H2 ±15 minutes but says only that a capture is eligible if
  published before tipoff. Captures outside the tolerance could currently be
  treated as eligible. State that only captures inside the declared H24/H2
  tolerance are primary-origin eligible; all others are recorded with a reason
  and excluded or reported separately. Also define the shared capture origin
  vs per-arm compute timestamps so the released comparator and challengers
  share the same canonical origin.
- **As-of source rules need a source-by-source table.** "Known at origin" is
  stated as a principle, but for sources without an independent publication
  time (injury report page, roster state, schedule) define the evidence
  (retrieval time plus hash, Last-Modified, etc.), conservative treatment of
  date-only sources, and whether a later observation may ever be used. The
  draft correctly says never backdate.
- **Publication deadline and game scheduling.** Define whether the tipoff used
  for the deadline is the schedule known at origin or the actual final tipoff
  after a reschedule; define treatment of games postponed after capture and
  games moved earlier after capture. The current "retained with an exclusion
  reason if they do not occur" does not say whether a later realized game is
  graded or excluded.
- **Fallbacks/exclusions are incomplete.** The anchored end-to-end view is
  mentioned, but no arm's approved fallback is specified. The released model's
  production fallback and each challenger's fallback (or absence of one) must
  be frozen. Define how missing at one horizon affects case weights and
  renormalization in the paired intersection.
- **Scoring description has a minor omission.** The canonical scoring version
  `37f110a6426b573b` was verified, but the prose parenthetical omits
  `bonus_ast_15p`, `bonus_reb_20p`, and the `reb: 0.0` handling. Include the
  exact canonical weight map/hash as an appendix so a reader does not rely on
  a narrative summary.
- **Metrics and gates need exact definitions.** The primary/secondary gate
  tolerances are referenced but not enumerated in the predeclaration (median
  MAE 0.10, pinball relative deterioration 0.005, per-threshold Brier 0.002,
  Lock-In odds Brier 0.001, mean calibration error 0.01). Add the full table.
- **Week definition conflict.** The task text says "NBA game weeks"; the draft
  says ISO weeks "matching the existing gate code," and the gate code's
  `_week_block` uses ISO weeks. For the proposed Jan 4-31 and holdout both
  definitions happen to yield 4 and 9 weeks, but this is a latent protocol
  conflict. Get a reviewer decision: ISO week blocks as binding with NBA weeks
  reported separately, or NBA weeks as binding. Do not leave the wording
  ambiguous.
- **Threshold-rule conflict.** The task text and frozen criteria list the grid
  `[10.6, 16.5, 19.95, 22.35]`; the frozen policy also says future-block
  thresholds are to be frozen from verified played outcomes strictly before
  each block opens. The draft uses only the fixed grid and says nothing about
  that future-block rule. The main DB ends 2026-12-15, so satisfying a
  pre-block refreeze for Jan 4 would require opening earlier protected outcomes
  (or using another approved source). Resolve which rule governs the primary
  gate, state threshold provenance per block, and get explicit approval before
  using any 2026-12-16..2027-01-03 outcomes for threshold freezing.
- **Sample minima.** The confirmation and holdout minima are correctly copied
  at 200/4, but add the consequence of failure: confirmation failure must not
  be rescued by opening/retuning on holdout, and holdout outcomes should not be
  opened before the confirmation decision under the frozen predeclaration.
- **Lock-In is under-specified.** The draft says only independently evidenced
  contemporaneous decisions count and that gates remain pending if none exist.
  It does not define the collection procedure, eligible game set, score-to-beat
  source, decision-time evidence, one-game weeks, ties, or minimum verified
  events. The task also cites lead-calibration evidence minima (150 held-out
  cases, 40 per supported bucket, four week blocks, 80% verified timing) as
  pending evidence. State whether those are in scope for these arms. If Lock-In
  will not be collected, say plainly that activation is impossible this season
  even if CRPS passes.
- **Part I gates are not fully traced into the composed arm.** The composed
  head uses minutes/shooting/counts and "role/minutes-matched" donors. The task
  requires retaining Part I gates for role/form, minutes attainment, etc. The
  draft says Part I challengers remain pending, but should state whether the
  composed arm depends on those components and therefore whether those gates
  apply to it.

### 5. Missing reviewer decisions, contradictions and analysis gaps

- **Reviewer decision list is incomplete.** It omits decisions on: the
  development-gate consequence/variance; opening holdout only after confirmation
  passes; the exact threshold/week rules; exact fallback policies; full
  metrics/secondary tolerances; the final freeze manifest/hashes; the shared
  origin convention; and whether 2026-12-16..2027-01-03 outcomes may be used
  for threshold freezing or diagnostics.
- **Contradiction:** "Apply the existing release gates unchanged" versus
  proposing candidate selection from non-authoritative diagnostics that cannot
  satisfy the development gate. This must be resolved on the face of the draft.
- **Contradiction:** lead box mixture vs minimum lineup that omits it.
- **Contradiction/ambiguity:** fixed Brier grid vs future-block threshold
  refreeze; ISO vs NBA weeks; status claims about protected outcomes.
- **Unsupported assumptions:** "final boxes are publicly retrievable" from
  HTTP 200 is not established; the audited Last-Modified maximum is 2026-12-23
  even for games scheduled through 2026-12-26, so the endpoints may not contain
  final boxes. "No local or public source..." is broader than the probes
  performed.
- **No dry-run / commands / artifact locations in the handoff.** The task
  handoff requires the predeclaration plus runnable commands, artifact
  locations and dry-run results before collection. The draft promises these
  *after* approval. Given the Jan 4 start, prepare and include them before
  requesting the reviewer decision.

### 6. Source coverage audit and protected-window handling

- **Protected-outcome claim is overbroad.** The script fetches and parses the
  live NBA scoreboard JSON (`todaysScoreboard_00.json`) and the ESPN scoreboard
  for `dates=20261227`, both current-day data including games in the original
  confirmation window. It does not extract score fields, but it does read the
  response bodies. The report's statements "Protected-window outcome values
  were not inspected" and `protectedOutcomeValuesInspected: false` are
  therefore inaccurate as written. Correct them to say that live scoreboard
  payloads were fetched/parsed for game counts only and that no score fields
  were extracted, stored or used. Future capture/audit work should use HTTP
  metadata/HEAD only for any endpoint that can contain protected outcomes.
- **Box-score HTTP 200 is availability, not finality.** The audit's 83/83
  HTTP 200 result supports endpoint availability only; it does not prove the
  final box exists. The Last-Modified range (2026-12-18..2026-12-23) is
  inconsistent with games played through 2026-12-26 and should be explained or
  the finality claim dropped. This does not change the conclusion that no
  challenger captures existed, but the claim should be precise.
- **Public-source conclusion is scoped too broadly.** The audit checked local
  DB/backups, historical cache, Sleeper exports, the NBA CDN, Sleeper API,
  ESPN, basketball-data.billmill.org and a few related pages. It did not
  exhaustively rule out public web archives or other historical sources. Narrow
  the verdict to "no source checked supplied..." or document the search scope
  and why broader archives cannot supply the required origin-known revisions.
- **Raw schedule/provenance retention.** The audit records the schedule
  SHA-256 and aggregate counts but does not retain the raw schedule or a
  game-level manifest with hashes; the report omits game IDs. For later audit
  of the 212/401 counts and capture universe, retain a compact game-level
  schedule export (or raw file) with its hash. Per-game availability metadata
  (without outcome values) would also make the 83/83 result auditable.
- **The audit correctly avoids outcome values elsewhere.** The main-DB
  read-only summary, box-score metadata-only checks and local file inventory are
  consistent with the no-outcomes boundary. The issue is the live scoreboard
  parse and the wording/finality claims, not the historical inventory.

## Must-fix issues (priority order)

1. **Resolve the development-gate path.** Decide whether this is (a) a
   provisional blind evaluation with a documented variance and no activation
   because the development gate remains pending, or (b) a path to activation,
   which requires a prospective authoritative development block (500 outcomes /
   8 weeks) and therefore a 2027-28 deferral. State the consequence in the
   predeclaration.
2. **Freeze the candidate and make it gate-compatible.** Include artifact/code/
   DB/calibration hashes, per-artifact fit cutoffs, seeds, exact commands,
   output kind and serving path. Reconcile the mixture weights with the frozen
   ensemble optimizer (lambda/CV and baseline-component requirements);
   otherwise the proposed weights cannot be used for a release candidate.
3. **Fix the lineup.** Add the recent component as a real frozen arm or remove
   it from mixtures; resolve whether the box mixture or base score mixture is
   the lead; make the minimum lineup consistent with the lead.
4. **Define holdout opening and stop rules.** Holdout outcomes are opened only
   after confirmation passes; define confirmation failure, <200 outcomes, <4
   weeks, and missed-start handling.
5. **Specify threshold/provenance and week rules.** Resolve fixed grid vs
   future-block refreeze and ISO vs NBA weeks; record threshold provenance;
   do not use protected 2026-12-16..2027-01-03 outcomes without approval.
6. **Complete operational rules.** Horizon tolerance eligibility, shared
   origin, as-of source table, game postponement/reschedule handling, per-arm
   fallback policies, case-weight renormalization, exact draw/mixture
   construction, status/availability policy, and full secondary gate table.
7. **Specify Lock-In and Part I dependencies.** Provide a Lock-In capture/
   grading procedure with minima and one-game/ties rules, or state explicitly
   that Lock-In is out of scope and activation is impossible. Trace Part I
   gates into the composed arm.
8. **Correct the source audit and counts.** Disclose the live scoreboard body
   parses, drop unsupported "final box" language, narrow the public-source
   verdict, retain game-level schedule/availability metadata, and correct the
   55..52 game count in the draft (and any 55-game date count propagated
   elsewhere).
9. **Add the freeze manifest, runnable commands, artifact locations and
   dry-run results before requesting reviewer approval.** The first H24
   capture for 2027-01-04 is the real deadline; approval must precede it.

## Recommended wording or additional sections

- Add a **"Candidate freeze manifest"** table with columns: arm, frozen
  identifier/version, artifact paths and SHA-256, fit cutoff, calibration
  artifact and cutoff, hyperparameters, seed(s), draw count, representation,
  serving command/path, approved fallback, and whether it is a component of
  each ensemble. Include the baseline row with the same detail.
- Add an **"Opening sequence and stop rules"** section: signed/hashed reviewer
  approval -> capture -> confirmation outcome opening only after volume/quality
  checks -> confirmation gate decision -> holdout opening only if confirmation
  passes -> holdout decision. Include the exact fallback trigger and UTC
  deadline.
- Add a **"Thresholds and week definition"** section that states the binding
  grid and quantile provenance per block and whether ISO or NBA weeks are
  binding, with both reported.
- Add a **"Reviewer decisions"** list covering every item in section 5 above,
  with a single signed approval record.
- Add a **"Protected-outcome handling"** section for audit/capture: no
  protected outcome payloads; HTTP metadata/HEAD only where an endpoint can
  contain them; access logs; no score fields extracted; no backdating.
- Add an **"Activation remains blocked"** statement listing the preservation
  constraints and the fact that no candidate is active.

## Questions for the reviewer

1. Is the objective an **activation-eligible** comparison this season? If yes,
   the development gate forces a prospective development block and a 2027-28
   deferral. If no, will the reviewer accept a documented variance for a
   provisional 2026-27 blind evaluation that cannot activate?
2. Does the reviewer accept the retrospective v2 folds 1-6 plus Dec 1-15 as a
   provisional candidate-selection basis, while keeping the development gate
   unmet? Should any 2026-12-16..2027-01-03 outcomes be available for
   diagnostics or threshold freezing?
3. Should the untouched holdout be opened **only after confirmation passes**,
   as the frozen predeclaration states, or is the reviewer intentionally
   changing that rule? If confirmation fails, should the holdout be left
   unopened and the season deferred?
4. Which threshold rule is binding: the fixed grid in the task text, the
   frozen policy's future-block refreeze from pre-window outcomes, or both
   with a defined relationship? Which week definition is binding?
5. Does the reviewer approve the candidate mixtures only after they are
   refit/expressed under the frozen ensemble gate (including the baseline
   component requirement), or does the reviewer want to amend the frozen
   optimizer/gate?
6. Is the lead proposed candidate the **coherent-box mixture** or the **base
   score mixture**? Which arms, if any, are removed from the minimum lineup?
7. Is Lock-In evidence in scope for these arms this season? If not, does the
   reviewer confirm that activation is impossible even if all distribution
   gates pass?
8. Does the reviewer approve the source-audit correction (live scoreboard
   bodies were fetched but not used for score extraction) and the narrowed
   public-source conclusion? Should any further public-source search be
   required before accepting the "historical evidence insufficient" decision?
