# Advisory re-review of draft prospective predeclaration, revision 2

**Status: ADVISORY REVIEW ONLY.** This memo does not approve the protocol,
candidate freeze, windows, capture or activation, and does not open or grade
protected outcomes. No protected outcome values were opened for this re-review.

**Reviewed snapshot (SHA-256):**

- Draft predeclaration: `prospective-predeclaration-draft-20261228.md`
  `a6a786fa7ca1575ce50bbaf7a4af757b14a65197b38024a5397ac8c4367b102c`
- Candidate freeze manifest: `candidate-freeze-manifest-draft-20261228.json`
  `c08d86518f48af157d9fbdde989072b2338c611bbce631f2da4eadd46cd3d62d`
- Corrected source audit: `source-coverage-20261228.md` / `.json`
  `d26dacd8...f53b9c` / `381c0f23...99dcc`
- Coverage table: `coverage-table-20261228.md` `a46d72dc...cbfe8`
- Dry-run report/script: `capture-dryrun-report.md` `e1248729...22af3`;
  `eval_capture_dryrun_20261228.py` `023aed28...0b9f`

The reviewed tree was not clean: the draft and freeze manifest had uncommitted
changes at the time of review, and the evaluation `SHA256SUMS` still contained
the previous draft/manifest hashes. A final approval snapshot must be committed
or content-hashed again.

## Verdict

**Needs revision (narrowly).** The revision resolves most of the first review's
protocol defects: the provisional path is now internally coherent and clearly
non-activating; the lineup/lead contradiction, 52-game count, approval deadline,
recent-component role, source-audit wording, and fixture dry-run handoff are
materially corrected. It is not yet ready for final approval as an executable
predeclaration because the exact candidate freeze/live-capture path is still
incomplete, the coverage table has stale audit metadata, and several outcome,
subgroup, weighting and Lock-In details remain unspecified.

If the reviewer's objective is a **non-activating provisional evaluation**, this
protocol can become approvable after the must-fixes below. If the objective is
**activation-eligible evidence this season**, the draft is not that plan: the
development gate is unmet and the dates/lineup would need the new prospective
development block described in section 1.

## What is resolved and verified

1. **52-game correction and window counts are now correct.** The retained
   game-level schedule metadata gives 52 games / 7 dates for 2026-12-28..2027-01-03,
   212 games / 28 dates for the proposed confirmation, and 401 games / 53 dates
   for the holdout. The 2027-01-04..2027-01-31 confirmation is 4 ISO weeks and
   4 NBA schedule weeks. Approved.
2. **Approval deadline is correct.** The earliest 2027-01-04 game tips off
   2027-01-05T00:00Z; its H24 target is 2027-01-04T00:00Z. The draft's deadline
   is right, and the alternative margin window's counts are consistent with the
   retained schedule. The fallback to a new 2027-28 predeclaration is adequate
   for the provisional path.
3. **Lead-candidate / lineup contradiction is resolved.** The draft now
   separates the lead individual release-candidate arm (`composed`) from the
   lead research ensemble (the forest+composed box mixture), and makes the
   minimum lineup explicit. The research ensembles are correctly labeled
   research-only and not gate-compatible as constructed. The previous
   "minimum lineup omits the lead" contradiction is gone.
4. **Recent component is no longer hidden.** It is listed as a research
   reference with its own role, class, history rule, draw count and script hash.
   Its non-release role is consistent with the retained manifest. Remaining
   issue: the exact version string is wrong (see M6).
5. **Development-gate path is now explicit.** The draft states that the
   retrospective development evidence cannot satisfy the 500-outcome/8-week
   development gate, that the provisional path cannot activate, and that an
   activation-eligible path needs a new prospective development block. This is
   the correct and transparent treatment of the gate.
6. **Opening/stop sequence is now mostly explicit.** The draft says holdout
   opens only after confirmation passes, stops on confirmation failure, and
   does not use holdout as a rescue sample. This aligns with the frozen
   predeclaration. Remaining issue: whether holdout *forecasts* may be captured
   before the confirmation decision (see M3).
7. **Full hashes are now present and verified.** All 25 artifact/script/hash
   entries in the freeze manifest matched the corresponding files at review
   time, including direct, forest, composed component artifacts, the recent
   script and mixture weights. The corrected manifest timestamp is no longer in
   the future.
8. **Threshold and week conflicts are now surfaced rather than hidden.** The
   draft explicitly identifies the fixed-grid versus future-block refreeze
   conflict and the ISO-week versus NBA-week question, proposes provisional
   defaults, and makes them reviewer decisions. They are not resolved, but they
   are no longer undisclosed inconsistencies.
9. **Lock-In and Part I treatment is accurate for the provisional path.** The
   draft says activation is impossible without verified contemporaneous Lock-In
   evidence, records the 150/40/4/80% lead-calibration minima, and states that
   the composed arm's minutes/shooting/count dependencies keep applicable Part I
   gates pending. A concrete Lock-In collection procedure is still absent, but
   that does not block a provisional non-activating evaluation.
10. **Source-audit corrections are substantially made.** The audit now discloses
    that live NBA/ESPN scoreboard JSON was fetched and parsed for game-count
    metadata only, drops the unsupported finality claim, reports per-game
    box-score availability with `bodyRead: false`, scopes the "no public source"
    claim to sources actually checked, and retains a game-level schedule export.
11. **Fixture dry run is real and reproducible at fixture scope.** The command,
    script hash, output store, 13 capture manifests, 65 blobs, 786 case-origin
    records and source-metric reproduction (max diff 0.0) are present. Late,
    duplicate/conflicting, missing-arm, corrected-final and missing/pending-final
    fixture tests pass. This resolves the "no dry run at all" finding, but not
    the live-adapter requirement.

## Remaining must-fix issues

### M1. Final candidate freeze and approval sequencing are still incomplete

The draft asks the reviewer to approve "the exact candidate freeze manifest" and
then, in the next step, says the execution agent will freeze code/artifact
hashes, complete the live capture adapter, and repeat a dry run. That is
circular for the approval record. Specifically:

- The composed candidate has **no single packaged artifact**; it is defined by
  component artifacts plus `eval_composed_oof_v2.py`. The manifest itself says
  "No single packaged composed artifact exists yet."
- There is **no live serving adapter**. The dry run used retained development
  exports, simulated publication times and fixture-derived tipoffs. It did not
  call the released model or challengers for a new origin.
- The manifest pins repository commit `b7aaaaa`, which predates the dry-run
  script and the revised predeclaration/freeze manifest (current HEAD at review
  was `a15e02e`, with further uncommitted edits).
- The freeze manifest does not record the **source DB hash** or the v2 dataset
  manifest/file hashes, and does not include a producing consumed-evidence
  ledger for the component/calibration/weight fits. The task requires source/DB
  hashes and the fit-cutoff/consumed-evidence ledger.

Required fix: either (a) complete and hash the packaged composed artifact, live
loader, final code commit, source DB/dataset hashes and consumed-evidence ledger
before approving the frozen package, or (b) split approval into (i) protocol and
lineup approval now and (ii) a mandatory pre-capture freeze verification after
the live adapter and final artifact are completed and dry-run tested. The
approval record must pin a final commit and the exact file hashes; do not tell
the reviewer the manifest is "exact" while it still says draft and lacks the
candidate's serving artifact.

### M2. Outcome finality, correction and pending-final policy is missing from the predeclaration

The dry-run report says live grading must use verified final revisions and
enforce corrected/missing/pending policy, but the main predeclaration does not
state it. The task requires that pending and unverified finals stay out of
authoritative metrics and that corrected or missing finals follow the declared
outcome policy. Add a section stating: verified final revisions are used; later
corrections supersede earlier revisions with provenance; pending/unverified
finals are excluded, not zero-filled; missing finals are excluded with reason;
the finalization time and revision identity are recorded per outcome. Do not
rely on the dry-run report for a core grading rule.

### M3. Holdout forecast capture versus holdout outcome opening is ambiguous

Section 3 says "Capture confirmation only; do not open holdout." If this means
no holdout forecasts may be captured until confirmation has been graded and
passed, the first holdout origins (e.g. H24 for 2027-02-01 games) may be missed
while confirmation outcomes are still being verified. The frozen policy says
the holdout *outcomes* open only after confirmation passes; capturing holdout
forecasts before that decision does not open outcomes. Clarify that holdout
forecasts may be captured on schedule under the same frozen candidate while
holdout outcomes remain sealed, and state what happens to already-captured
holdout forecasts if confirmation fails (keep sealed/discard; never grade).

### M4. Coverage table still contains stale and overbroad audit statements

The corrected source audit has schedule SHA-256
`010a6dc1...d0d6` (Last-Modified 2026-12-27T19:06:12Z), but
`coverage-table-20261228.md` still records the older `f7e6f220...d752`
and `2026-12-27T16:40:51Z`. It also retains the broad statement "No protected
outcome values were inspected," while the corrected audit discloses that live
scoreboard JSON was parsed for game counts. Update the coverage table to match
the corrected audit exactly, and record the live-scoreboard access event as a
limited compliance deviation or attestation. Future audit/capture work should
use HTTP metadata/HEAD only for endpoints that can contain protected outcomes.

### M5. Mixed research-arm construction, weights and subgroup definitions still need to be frozen

- The minimum lineup includes the coherent-box mixture, but the live mixture
  membership sampling seed, the use of 320 versus 3,200 draws for coverage and
  width, and the exact analytic-versus-empirical metric construction are still
  left to "the live capture must define." Freeze these before approval if the
  box mixture is part of the comparison.
- The repeated-origin rule is clear for missing-all-arm horizons but not fully
  explicit for an arm missing one horizon: state whether per-outcome weights are
  renormalized in that arm's paired subset or remain the original shares.
- Prespecify the subgroup bucket definitions (role, thin history, minutes,
  schedule, lead time) and counts. "Report ... subgroups" is not enough to
  prevent post hoc bucket choice, and the task explicitly requires thin-history,
  minutes/role and schedule checks.
- State the canonical case-ID/origin construction (the dry-run uses one; the
  predeclaration should reference the exact shared function/contract).

### M6. Exact recent-reference version and freeze provenance

The actual retained artifact version is
`recent-empirical-baseline-oof-v2-2-diagnostic-block`; the draft and freeze
manifest use the shorter `recent-empirical-baseline-oof-v2-2`. Use the exact
version string and include the recent-baseline manifest hash (and, if relevant,
the dataset manifest hash) so research-mixture reproduction is auditable. The
recent arm may remain research-only; if any mixture is to become a release
candidate, the frozen optimizer/lambda/baseline-component issue still requires
a refit or a documented gate amendment.

### M7. Lock-In procedure is still not operationally specified

For a provisional, non-activating evaluation, the current treatment is honest
and does not block. But the draft's reviewer decision still asks to "approve
the Lock-In collection procedure," while no concrete procedure (interface,
decision-time evidence, eligible-game-set resolver, score-to-beat source,
weekly boundary handling, one-game weeks, ties/serialization) is written.
Either provide that procedure or explicitly record Lock-In as out of scope and
make clear that no activation can be claimed. If the activation-eligible path
is chosen, this is a blocking omission.

### M8. Final approval snapshot must be clean

Before approval, update the evaluation `SHA256SUMS` (it still lists the prior
draft/manifest hashes), commit the final predeclaration/freeze manifest and note
the final code commit. The reviewed working tree had uncommitted edits, so the
content-hash snapshot in this memo will not remain authoritative if the files
change further.

## Questions for the reviewer

1. Does the reviewer choose the **provisional, non-activating** path, or the
   **activation-eligible** path requiring a prospective development block and a
   2027-28 deferral? Under the provisional path, does the reviewer accept that
   the 2026-27 confirmation/holdout exercise cannot activate any arm even if all
   prospective distribution gates pass?
2. If provisional, does the reviewer approve the protocol/lineup now with the
   final packaged composed artifact, live adapter and second dry run as mandatory
   pre-capture gates, or require those before any approval? (This resolves M1.)
3. Which week definition is binding: ISO weeks as proposed, NBA schedule weeks,
   or both with ISO primary? Which threshold rule is binding for future blocks:
   fixed grid `[10.6, 16.5, 19.95, 22.35]` or refreezing from verified outcomes
   strictly before each block?
4. May holdout forecasts be captured before the confirmation outcome decision,
   with holdout outcomes sealed until confirmation passes?
5. Does the reviewer accept the corrected audit's limited live-scoreboard access
   as a disclosed deviation, and require metadata-only access going forward?
6. May any 2026-12-16..2027-01-03 outcome values be used for diagnostics or
   threshold freezing? The draft's default is no without explicit approval.
7. Is the research-only status of all mixture arms acceptable for this season, or
   must at least one ensemble be refit under the frozen gate and added as a
   release candidate before capture?

## Bottom line

The revision substantially fixes the protocol defects identified in the first
memo. The remaining blockers are no longer about the basic window logic or the
existence of a freeze manifest and dry run; they are about **finalizing the
frozen candidate and live capture path, making the grading/outcome policy and
subgroups explicit, and closing the audit/coverage metadata consistency**.
This memo does not approve the revision and does not authorize collection,
grading, or activation.
