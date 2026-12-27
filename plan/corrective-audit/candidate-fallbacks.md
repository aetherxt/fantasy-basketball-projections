# Corrective goal — A04. Replace invalid zero fallbacks and standardize candidate coverage

[Active goal, assignment schedule and merge instructions](../next-model-improvements.md)

## Subagent assignments

| Assignment | Owned scope | Dependencies and handoff |
| --- | --- | --- |
| **A04a — Prediction fallback contract** | Own explicit common output status/reason and shared replay baseline fallback/coverage policy; fixtures for unfit and unavailable cases. | A01a, A03b released-provider signature/fixture; real provider connected after comparator adapter is merged. No need for full dataset before implementing policy. |
| **A04b — Candidate fallback adapters** | Patch direct, forest, composer and ensemble fallback seams to consume 04a; return unavailable or genuine fallback; no fabricated zero. | A04a, A16a; submit shared module changes before OOF fitting. |

Each implementation subagent receives its own row, this brief, relevant source files and the shared contract/fixture manifest. Work on the assigned slice; coordinate shared-file changes as handoff patches. Where another assignment is a dependency, implement against the published fixture contract until the real handoff is available. Deliver source/tests, a focused report, versioned manifests and reproducible commands; do not merge independently into a competing main baseline.

The reviewing Codex agent owns the substantive matched real-data model comparisons, final calibration/ensemble selection and release-gate judgement, including execution of the corrected comparison pipeline. Implementation agents implement the necessary algorithms, prescribed earlier-fold fits/exports and comparison runners, and verify regression/fixture tests, normal entry points and artifact reproducibility. References below to paired metrics, full replays, candidate selection, prospective comparisons and predictive acceptance specify the reviewer-run evaluation and required handoff, not separate agent-authorized promotion. No experimental candidate may be activated by an implementation track. Record missing data/coverage and engineering results separately from predictive performance.

## Detailed specification and independent audit criteria

**Finding.** `DirectQuantileCandidate().predict(..., draw_count=4)` when unfitted produces `forecastBasis=direct_gbdt_quantile_fallback`, `reason=not_fitted` and `scoreDraws=[0,0,0,0]`. Missing/invalid feature and incompatible fit cutoff branches also emit zero arrays. Shared replay accepts fallback draws and grades them in its overall score metrics. The official status override is distinct from this experimental failure. [Direct model](../../fantasy_projections/ml_direct.py) · [Shared replay](../../fantasy_projections/ml_replay.py)

**Implementation.**

- Own direct-model fallback paths and candidate/replay coverage regression fixtures. Publish an explicit prediction outcome contract with `usable`, `fallback`, `unavailable/excluded`, and `official_status_zero` basis/provenance. Candidate fit/feature/identity failures should return an unavailable result with structured reason or request the shared fallback. The central replay adapter applies assignment A03's origin-valid released comparator when available; if no valid comparator exists, explicitly exclude with reason. Never generate deterministic zero for missing data, stale artifacts or failed fits. Real played-game scores of zero and the official Doubtful/Out override remain valid.
- Integrate the same policy across direct, forest, component and ensemble output validation. A candidate delegating to the released model must record actual fallback source/version, reason, usable draw count and scoring identity. In raw-box workflows only accept coherent whole lines for a box fallback. Score-only fallback cannot provide invented boxes or minutes. Reject incompatible scoring artifacts; handle stale fit versions without silently rescoring a direct model.
- Grade common usable cases separately from all eligible cases with the predeclared fallback policy. Include candidate, fallback and excluded counts by lead/history/role, both individually and in ensembles. A component that already delegated to the released model is a fallback, not independent evidence for fitting a separate component's weights. Use the frozen renormalization/baseline-fallback policy and report effective weights. Keep normal lookup behavior and no-refresh-on-read rule.

**Audit and acceptance.** Test unfitted direct model, zero/invalid features, wrong scoring version, later fit cutoff, thin forest support, missing head and missing baseline; assert no fabricated zero scores. Test real played-zero outcome and official Out/Doubtful zero. Verify fallback score distribution exactly matches the released reference when present, all-eligible versus common-case metrics use their declared denominators, and score-only distributions cannot enter a box mixture. Run the corrected shared replay and all affected candidate/ensemble tests.
