# Shared revision-aware dataset, split and replay contract fixture

Assignment: **A01b — Revision-aware dataset and split builder**  
Contract version: `pit-ml-revision-contract-1`  
Fixture version: `pit-ml-revision-fixture-1`  
Dataset contract: `pit-ml-feature-dataset-2`  
Feature contract: `pit-ml-features-2`  
Split manifest contract: `pit-ml-split-manifest-2`  
Predeclaration contract: `pit-ml-predeclaration-2`  
Corrected replay contract: `pit-ml-replay-2`  
Depends on A01a cutoff contract: `pit-cutoff-1` / fit manifest `pit-fit-manifest-1`

All values in this package are synthetic contract fixtures. They are not real
evidence, fitted models, historical timestamps or performance claims. Do not
activate a model or change production defaults from these fixtures. This is a
draft integration contract: freeze the shared dataset/manifest only after the
corrected historical sources (A12a–b, A13a–b, A16a, A17a and available source
history) are integrated.

## Files

| File | Purpose |
| --- | --- |
| `contract.json` | Versioned constants, schemas, semantics and rule IDs shared by producer and consumer tracks. |
| `fixtures.json` | Declarative revision/as-of, fit-cutoff/origin, split predeclaration and repeated-lead weight cases. |
| `test_contract.py` | Self-contained producer/consumer tests exercising `ml_features`, `ml_replay` and `replay_origin`. |
| `README.md` | This package and handoff documentation. |
| `SHA256SUMS` | SHA-256 hashes of every other file in this package. |

## Shared rules

- **Three separated revision views.**
  - (a) Training-label revisions: `appearance_revisions` + `appearances`
    resolved as known at the fit cutoff (`OutcomeRevisionStore.resolve_as_of`,
    `build_training_label_snapshot`).
  - (b) Pregame feature/input revisions: `EvidenceIndex.evidence` as-of each
    case origin, with per-source `case.inputProvenance` (source revision id,
    availability/known-from timestamp, evidence quality, authoritative and
    diagnostic flags, aggregate max availability).
  - (c) Latest verified grading final: current `appearances` rows only
    (`OutcomeRevisionStore.resolve_grading_final`), never an origin feature or
    a training label at an earlier cutoff.
- **Known-from evidence.** Known-from is populated only from recorded
  observation or independently verified publication/source evidence. Blank or
  date-only availability is conservatively resolved to the last microsecond of
  that UTC day, tagged `date_level_approximation` /
  `diagnostic_date_level_approximation`, non-authoritative, and kept in a
  separately tagged diagnostic cohort. Unknown evidence never qualifies for an
  authoritative point-in-time gate.
- **Corrections and DNP transitions.** Revision chains preserve corrections and
  DNP/non-played transitions; DNP rows never carry zero playing statistics.
  Default training snapshots include only verified played regular-season
  authoritative outcomes with a complete box line.
- **Strict earlier cutoffs via A01a.** Every case input availability,
  `maxInputAvailability`, fit cutoff boundary, calibration cutoff and every
  `artifactCutoffs` role must be strictly before each case origin. Equality is
  ineligible; UTC offsets are normalized; a date-only cutoff is inclusive
  through the end of that UTC day (so it cannot qualify for a same-day noon
  origin). Corrected replay rejects legacy artifact contract v1, placeholder
  manifests, missing fit manifests and missing training-label snapshots.
- **Preserved rolling folds + static cutoffs.** The six existing rolling fold
  target-date windows are preserved as historical reference fields. Each static
  fold artifact chooses `staticFitCutoff = earliest fold forecast origin -
  1 microsecond`, strictly before the earliest origin, excludes later labels
  and records coverage loss, counts before/after cutoff and unverified/date-only
  revisions. Predeclared refit periods are supported as an alternative with one
  artifact per chronological group fitted only on earlier available evidence.
- **Splits, weights and thresholds.** Splits are by outcome/game target date;
  the same outcome (`targetDate|gameId|playerId`) cannot appear in training and
  evaluation or in multiple folds/splits. Repeated lead origins share
  `outcomeId` with distinct `caseId`s; after the common eligible-cohort filter,
  each outcome's included origins are weighted to sum to one. All thresholds
  are frozen only from earlier eligible training-label revisions known at the
  fit cutoff, never final target outcomes.
- **Predeclaration.** Corrected retrospective development extension is
  `2026-10-01..2026-12-15` (Dec 1–15 reclassified from reserved diagnostic to
  development/diagnostic, never untouched), with the eight-represented-week
  gate recorded explicitly (pass or failing gate record). Confirmation is
  `2026-12-16..2027-01-31` (never used for tuning); untouched holdout is
  `2027-02-01..2027-03-31`.
- **Immutability and extraction.** Corrected extraction builds a content
  addressed manifest with a reproducible command:
  `python -m fantasy_projections ml build-corrected-features --db <restored_read_only_db_copy> --start <YYYY-MM-DD> --end <YYYY-MM-DD> --fit-cutoff <ISO-OR-DATE> --output <immutable_dataset_dir>`.
  The draft contract does not claim real historical timestamps where sources
  are unavailable; the real-DB audit reports missing authoritative history.

## Running the fixture tests

From the repository/track root with the pinned virtual environment and thread
caps:

```bash
OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2 \
NUMEXPR_NUM_THREADS=2 \
/home/aether/Documents/fantasy/fantasy-projections/fantasy_projections/.venv/bin/python \
  -m unittest fantasy_projections.fixtures.pit_revision.test_contract -v
```

The tests use only synthetic in-memory rows and temporary files; they never
touch a database or real evidence source.

## Consumer notes

- Outcomes/revisions: `ml_features.OutcomeRevisionStore`,
  `resolve_as_of`, `resolve_grading_final`, `build_training_label_snapshot`,
  `is_regular_season_game`.
- Case input provenance: `ml_features.build_case_input_provenance`,
  `make_case_input_provenance`, `validate_case_input_provenance`.
- Corrected manifest and fit manifests:
  `ml_replay.build_corrected_fit_manifest`,
  `ml_replay.build_corrected_split_manifest`,
  `ml_replay.corrected_split_definitions`,
  `ml_replay.split_for_corrected_date`.
- Corrected replay dispatch and origin/artifact guards:
  `ml_replay.run_replay(..., corrected=True,
  fit_manifest=..., training_label_snapshot=...)`,
  `ml_replay.run_corrected_replay`,
  `ml_replay.validate_corrected_case_artifacts`.
- CLI: `ml corrected-label-snapshot`, `ml corrected-manifest`,
  `ml build-corrected-features`, `ml corrected-audit`, `ml corrected-replay`.
- Defaults/scoring/forecast behavior are unchanged; legacy
  `pit-ml-features-1`, `part2-task1-feature-dataset-1`,
  `part2-task1-split-manifest-1`, legacy `build_split_manifest` and
  `run_replay(corrected=False)` remain intact for existing comparisons.
