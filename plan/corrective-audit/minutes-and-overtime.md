# Corrective goal — A05. Repair regulation, overtime and coherent exposure in the minutes head

[Active goal, assignment schedule and merge instructions](../next-model-improvements.md)

## Subagent assignments

| Assignment | Owned scope | Dependencies and handoff |
| --- | --- | --- |
| **A05 — Regulation/overtime and exposure** | Own minutes head and historical exposure provider bounds, cap/quarter invariants, 27 omitted-case reproductions, paired deterministic exposures. | A01a and checkpoint-0 A16a scoring/exposure fixture; deliver valid exposure before A09a and A09d. |

Each implementation subagent receives its own row, this brief, relevant source files and the shared contract/fixture manifest. Work on the assigned slice; coordinate shared-file changes as handoff patches. Where another assignment is a dependency, implement against the published fixture contract until the real handoff is available. Deliver source/tests, a focused report, versioned manifests and reproducible commands; do not merge independently into a competing main baseline.

The reviewing Codex agent owns the substantive matched real-data model comparisons, final calibration/ensemble selection and release-gate judgement, including execution of the corrected comparison pipeline. Implementation agents implement the necessary algorithms, prescribed earlier-fold fits/exports and comparison runners, and verify regression/fixture tests, normal entry points and artifact reproducibility. References below to paired metrics, full replays, candidate selection, prospective comparisons and predictive acceptance specify the reviewer-run evaluation and required handoff, not separate agent-authorized promotion. No experimental candidate may be activated by an implementation track. Record missing data/coverage and engineering results separately from predictive performance.

## Detailed specification and independent audit criteria

**Finding.** Part II task 7 shooting-only and non-shooting-only ablations excluded 27 cases because quarter profile rescaling raised `ValueError: unable to rescale regulation quarter profile within bounds`. In `ml_minutes.predict_exposure`, the whole-game fallback permits up to 60 minutes and subtracts independently sampled overtime, which can leave regulation above 48. Directly calling the quarter profile helper with 49 regulation minutes and zero overtime reproduces the error. [Minutes model](../../fantasy_projections/ml_minutes.py) · [Part II integration results](../../implementation/merge-20261220-190641.md#62-arm-metrics-and-paired-week-block-bootstrap)

**Implementation.**

- Own `ml_minutes.py`, its baseline donor provider and aligned exposure validation in `ml_components_real.py` (submit any shared contract changes for integration). For each play-conditioned draw, regulation must satisfy 0 < regulation ≤ 48, overtime ≥ 0, and total = regulation + overtime exactly up to numerical tolerance. For a whole-game fallback draw, sample a compatible overtime exposure conditional on whole minutes and pregame donor context. For total > 48 require overtime ≥ total−48 with valid observed/credible overtime support. If suitable OT support is absent, use a labeled physically valid fallback (e.g. a verified regulation-limited draw ≤ 48) and record truncation; never invent a known overtime period or allow impossible quarter profiles. Keep observed double/multiple-OT exposure, respect positive minutes and valid documented cap across total exposure, and enforce per-period bounds.
- Reuse the capped bounded-quarter allocation for valid regulation totals. Validate the exposure before sending to downstream heads. If an optional shape is unavailable, use a normalized valid fallback/omit optional period profile with explicit provenance; total-minute invariants always hold. Preserve deterministic paired streams and scenario IDs. Both the learned minutes head and the current historical minutes provider must use the same valid exposure contract; a failed baseline exposure must not silently drop only an ablation case.
- Rerun the affected real-head ablations and compare common-case and all-eligible metrics, reporting exactly how the prior 27 failures resolve. Refit/revalidate as needed using assignment A01's corrected cutoff rules; assignment A09 consumes the fixed head. Keep statistical behavior of unrelated models and ordinary released forecasts intact.

**Audit and acceptance.** Exercise a 49-minute whole-game draw with zero sampled OT, 48 exactly, 55 in compatible multiple OT, a very short appearance, zero/partial quarter shape, strict minutes cap, near-48 precision, no earlier donors, and multiple zero weights in the quarter shape. Over thousands of draws assert quarter minutes sum to regulation, each quarter is within [0,12], OT and total identities hold and downstream outputs align. Verify the 27 prior real cases on the restored dataset or document changed/absent identity. No impossible exposure may reach shooting/count models.
