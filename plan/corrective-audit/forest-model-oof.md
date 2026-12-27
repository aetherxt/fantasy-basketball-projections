# Corrective goal — A08. Regenerate genuine forest-weighted complete-line out-of-fold distributions

[Active goal, assignment schedule and merge instructions](../next-model-improvements.md)

## Subagent assignments

| Assignment | Owned scope | Dependencies and handoff |
| --- | --- | --- |
| **A08 — Forest OOF fitting/export** | Own honest fold-specific tree/donor fitting, complete-box exports, donor revision provenance and alternate-score regression. | A01b–c, A03b, A04b, A06a, A16a–b, A17a. |

Each implementation subagent receives its own row, this brief, relevant source files and the shared contract/fixture manifest. Work on the assigned slice; coordinate shared-file changes as handoff patches. Where another assignment is a dependency, implement against the published fixture contract until the real handoff is available. Deliver source/tests, a focused report, versioned manifests and reproducible commands; do not merge independently into a competing main baseline.

The reviewing Codex agent owns the substantive matched real-data model comparisons, final calibration/ensemble selection and release-gate judgement, including execution of the corrected comparison pipeline. Implementation agents implement the necessary algorithms, prescribed earlier-fold fits/exports and comparison runners, and verify regression/fixture tests, normal entry points and artifact reproducibility. References below to paired metrics, full replays, candidate selection, prospective comparisons and predictive acceptance specify the reviewer-run evaluation and required handoff, not separate agent-authorized promotion. No experimental candidate may be activated by an implementation track. Record missing data/coverage and engineering results separately from predictive performance.

## Detailed specification and independent audit criteria

**Implementation and scope.** Part II task 3's whole-line exporter covers later folds and lives in the old track layout; the honest forest must regenerate earlier folds under the corrected evidence assumptions. [Forest model report](../../implementation/part-2-task-3-forest-weighted-box-scores-20261220-154023.md)

- Own forest fitting/export and its artifacts independently of assignment A07. Use the corrected common fit/validation manifests from assignment A01, actual comparator from assignment A03, fallback contract from assignment A04 and portable run manifest. For each fold, choose tree-growth and honest donor subsets of earlier eligible training outcomes with the original chronological 80/20 rule; fit imputation/scaling only on tree-growth data. The donor outcome revision and its feature inputs must be available by the artifact cutoff; all tree/donor information must precede each forecast origin. Preserve donor weighting, ESS and thin-support fallback. Re-evaluate the existing tuning grid on eligible earlier folds only; freeze settings per validation fold.
- Export complete coherent box-score distribution draws for every earlier fold and corrected development/diagnostic case under the shared identity and scenario contract. Store compact unique donor line tables and per-case sampled indexes (with weights/count if needed) and preserve exact scorer results, full minute/count lines, fallback provenance and alternate scoring support. Missing discipline/required fields must follow the shared evidence policy. Avoid duplicating a line table per case.
- Grade against the released simulator on the same cases, with marginal count/rare-stat diagnostics in addition to FPTS CRPS, Brier and calibration. Supply the real per-fold package and manifest to assignment A10, preserving candidate representation and all fit hashes/cutoffs.

**Audit and acceptance.** Check honest tree/donor membership, earlier date/availability, duplicated origins, donor weights and ESS, sparse/zero donor fallback, scoring identities including bonuses, line/index bounds, exact reproducibility, and alternate league rules. Report full and common cohort coverage and verify stored samples on each fold. No fold 1–4 record may be generated using a later-fold forest or donor pool.
