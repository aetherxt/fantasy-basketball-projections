# Corrective goal — A07. Regenerate genuine direct-score out-of-fold distributions

[Active goal, assignment schedule and merge instructions](../next-model-improvements.md)

## Subagent assignments

| Assignment | Owned scope | Dependencies and handoff |
| --- | --- | --- |
| **A07 — Direct score OOF fitting/export** | Own corrected fold-specific direct estimator, earlier-only tuning/PIT fit, compact score-only OOF and development package; report coverage and provenance. | A01b–c, A03b, A04b, A06a, A16a–b, A17a. |

Each implementation subagent receives its own row, this brief, relevant source files and the shared contract/fixture manifest. Work on the assigned slice; coordinate shared-file changes as handoff patches. Where another assignment is a dependency, implement against the published fixture contract until the real handoff is available. Deliver source/tests, a focused report, versioned manifests and reproducible commands; do not merge independently into a competing main baseline.

The reviewing Codex agent owns the substantive matched real-data model comparisons, final calibration/ensemble selection and release-gate judgement, including execution of the corrected comparison pipeline. Implementation agents implement the necessary algorithms, prescribed earlier-fold fits/exports and comparison runners, and verify regression/fixture tests, normal entry points and artifact reproducibility. References below to paired metrics, full replays, candidate selection, prospective comparisons and predictive acceptance specify the reviewer-run evaluation and required handoff, not separate agent-authorized promotion. No experimental candidate may be activated by an implementation track. Record missing data/coverage and engineering results separately from predictive performance.

## Detailed specification and independent audit criteria

**Finding and scope.** Part II task 2 tuned and calibrated on folds 1–4 but saved full distributions only for folds 5/6. Its report explicitly says earlier-fold distributions would require a new export. The Part II task 8 ensemble therefore has no earlier direct component distributions. [Direct model report](../../implementation/part-2-task-2-direct-gradient-boosted-quantile-20261220-161731.md)

**Implementation.**

- Own the direct-score fitting/export runner and task-specific artifacts. Use assignment A01's corrected feature, label, origin and fit manifests, assignment A03's actual released comparator, assignment A04's fallback semantics and assignment A06's portable artifact contract. Refit HGB quantile heads for each corrected fold 1–4 and subsequent development fold using only earlier eligible data. Retain the previously specified shared quantile grid, monotone reconstruction, precision, tails and scoring version. Fit hyperparameters and PIT calibration from strictly earlier information relative to the exported prediction; do not apply a PIT map learned on folds 1–4 to predictions on those same folds for ensemble training. Use an uncalibrated initial fold or a map trained on earlier disjoint eligible cases. Record exact fit/tuning/calibration membership per case.
- Export full score distributions for the canonical common cohort, both earlier-fold and corrected development/diagnostic blocks, including case/origin/outcome IDs, training and calibration cutoffs, scoring, data/model/artifact hashes, weights and source/fallback status. Use deterministic draws (minimum 320), compact score-cents arrays or exact histograms plus count/seed metadata. Preserve direct score-only representation. Use the shared scorer and actual released baseline on identical cases and compare recent-score reference separately.
- Grade CRPS, strict beat Brier, intervals/widths, quantile loss and subgroup/fallback coverage against the corrected comparator. Retain enough reproducible information for assignment A10 to compute mixture loss and validate all case distributions without loading the old track. Do not fit any artifact or select settings using prospective confirmation/holdout.

**Audit and acceptance.** Validate all fold cutoffs against actual origins, no target or duplicate-outcome leakage, calibration applied only when available, exact tie/negative scores, invalid feature fallback and changed scoring rules. Check exported score draws against independently generated predictions on a sample from each fold. Report per-fold counts (including missing/excluded), hashes and paired results. A fold containing no valid cases is an explicit blocker for the ensemble, not a silently substituted development fold.
