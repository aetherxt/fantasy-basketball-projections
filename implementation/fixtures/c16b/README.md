# C16b synthetic replay-label contract fixture

This directory contains **synthetic contract-only** evidence for assignment
C16b (`c16b-replay-label-scenarios.json`). It is not real evidence, cannot
activate a model, and never counts toward release gates, OOF folds or model
selection.

The fixture pins the shared replay target-label adapter contract version
`c16-replay-label-1` (`fantasy_projections/replay_labels.py`) used by
`role_validation.py`, `thin_history.py` and `short_game.py`, and intended for
reuse by C16a/C16c:

- authoritative played score: verified played line, complete required counts,
  verified discipline where nonzero tf/ff weights require it, recorded
  revision availability at/before the declared grading cutoff;
- provisional diagnostic cohort: unverified required discipline (nonzero tf/ff)
  with `diagnosticFpts` preserved separately, never authoritative;
- zero discipline weights: same row becomes authoritative;
- missing counts with verified minutes: pending score unavailable, minutes
  preserved with independent metric denominator;
- documented DNP: explicit `excluded_nonappearance`, never zero;
- legacy blank availability: `legacy_diagnostic`, never authoritative;
- future-after-cutoff outcome: explicit unavailable with no backdating;
- after-cutoff correction: earlier revision retained at earlier cutoff, later
  correction excluded, forecast draw hashes and case membership pinned;
- expired/pruned revision: explicit `unavailable_expired_revision`;
- missing origin identity: case excluded with explicit identity exclusion and
  no forecast/metric claim;
- module integration summaries for role/thin-history/short-game mixed
  authoritative + provisional cohorts, paired metric denominators and
  diagnostic separation.

All fixture files are synthetic (`syntheticOnly=true`,
`contractFixtureOnly=true`, `notRealEvidence=true`, `realEvidence=false`,
`activationAllowed=false`). Existing scoring weights, defaults, gates,
constraints, inactive candidates and the released model are unchanged.
