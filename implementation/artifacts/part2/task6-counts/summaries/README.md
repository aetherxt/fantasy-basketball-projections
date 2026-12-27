# Part II task 6 count-head artifacts (experimental, inactive)

Generated 2026-12-20 from the frozen shared `full_prepared` dataset
(`subagent_work/fantasy-projections-p2-shared-20261220-073300/dataset/full_prepared`)
with the pinned interpreter and BLAS/OpenMP thread caps at 2. These files are
experimental handoff material for tasks 7/8; no production default, API,
service, migration or database was changed.

| File | SHA-256 | Purpose |
| --- | --- | --- |
| `tuning.json` | `cc156a0acf5b360ac98e093e29f89b5fef06d4e97bb64b83c4d2726a2f3a0679` | Folds 1-4 HGB Poisson settings selection and folds 5-6 per-stat Gamma-Poisson dispersion / fallback selection. Reserved diagnostic unused. |
| `fit_summary.json` | `20f5a24562aea7ccaccbba96dbe48f6cdc6cce5e27e92a4ad0ac5f3fe649e3b0` | Final training-split-only fit metadata, per-stat training rows, dispersions and modes. |
| `model/artifact_manifest.json` | `1e1636109689b7bfb3db7c5117446471d8b5567467f20b954d5b24f2cbdcc2a6` | Shared artifact manifest (`part2-task1-artifact-1`); `manifestSha256` is the hash of the manifest body excluding this field. |
| `model/payload.json` | `f0f07bd735ea4089a0a9babc749cee125b04d4f6b133c325207bf05c1810a7ce` | JSON artifact payload: feature columns, HGB params, dispersion config/group shapes, role priors, opportunity metadata, training metadata. |
| `model/arrays.npz` | `8915010d501c94f1312ef4cf37f14427d32df665cb8b546f366b38838f189a22` | Compact model arrays (HGB tree internals and role-prior tables); no raw training rows or draw arrays. |
| `evaluation_development.json` | `5c6d1f9886557ac6b69c4ea3a00d0a894b2bd83a38c57929c7c2e259832f7ac8` | Non-confirmatory development evaluation (20,184 played rows / 6,728 distinct outcomes, 320 draws, 1,000 paired week-block bootstrap replicates) against training-only role-pooled Gamma-Poisson and historical count baselines. |
| `evaluation_reserved_diagnostic.json` | `773a0e5e63110dd994e6cb08ae2a58577d56cb69d6700ee14726aec97516478a` | Diagnostic-only reserved-split evaluation (5,121 played rows / 1,707 distinct outcomes). Not an untouched holdout; no promotion claim. |
| `fixture_predictions.json` | `0b5a7a2de2de3e5ea39e747ab409219bb89a172d705a6f2fdc2ff255142dc9ff` | Deterministic full component predictions (`boxScoreDraws`, 15 `fixture_primary` cases, 320 draws) for tasks 7/8; compact single-line JSON. |
| `fixture_summary.json` | `54954a9c7c330955a3089f5e660d5af6c5e04cabbcdc224fe05edf4f2627aef4` | Fixture prediction summary, component validation, exposure resolution and payload hash. |

## Fixture prediction notes for tasks 7/8

- Load the model with `CountHeadModel.load_artifact(".../model", read_only=True)`.
- `fixture_predictions.json` has `cases` with full `componentOutput` (owned
  fields: `oreb`, `dreb`, `ast`, `stl`, `blk`, `tov`, plus `reb = oreb + dreb`;
  non-count box fields are zero placeholders for standalone contract
  validation and must be replaced by task 7 donor/shooting logic) and
  `summary`.
- The shared exposure fixture
  `fantasy_projections/fixtures/part2_task1/exposure_fixture.json` is used
  only for its identity-matching case:
  `2027-01-13T12:00:00+00:00|2027-01-14|900003|0022700103`.
  All other fixture cases use the deterministic task 6 pregame-feature
  exposure stand-in, flagged `generated_pregame_exposure_fallback_not_task4`;
  task 4's real exposure output should replace it through the adapter
  (`exposureByCaseId` mapping or per-case fixture validated by
  `validate_exposure_for_case`).
- Case `2027-01-14T12:00:00+00:00|2027-01-15|900005|0022700104` has
  `statusOverride=true` and is flagged
  `statusOverrideHandledBySharedReplayAdapter`; the official Doubtful/Out
  zero override remains outside the count component in the shared replay
  adapter.
