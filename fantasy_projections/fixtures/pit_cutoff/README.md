# Shared point-in-time cutoff and fit-artifact contract fixture

Assignment: **A01a — Cutoff and artifact primitives**  
Contract version: `pit-cutoff-1`  
Fixture version: `pit-cutoff-fixture-1`  
Fit manifest version: `pit-fit-manifest-1`  
Artifact manifest contract: `part2-task1-artifact-2`  
Legacy rejected artifact contract: `part2-task1-artifact-1`

All values in this package are synthetic contract fixtures. They are not real
evidence, fitted models, historical timestamps or performance claims. Do not
activate a model or change production defaults from these fixtures.

## Files

| File | Purpose |
| --- | --- |
| `contract.json` | Versioned constants, schema field lists, semantics and rule IDs shared by producer and consumer tracks. |
| `fixtures.json` | Declarative resolve/information/ensemble/input/fit-manifest/placeholder/artifact/identity fixture cases. |
| `test_contract.py` | Self-contained producer/consumer tests exercising `replay_origin`, `ml_replay` and `ml_ensemble` against both JSON files. |
| `README.md` | This package and handoff documentation. |
| `SHA256SUMS` | SHA-256 hashes of every other file in this package. |

## Shared rules

- `origin` is the UTC pregame information cutoff and is canonicalized to an
  ISO-8601 UTC instant. `informationCutoff` equals `origin`.
- A date-only `YYYY-MM-DD` cutoff is inclusive through the end of that UTC day.
  Its exclusive boundary is the next UTC midnight, so it cannot qualify for a
  same-day origin (including a noon origin). `latestAllowedInputAvailability`
  is the last microsecond of the inclusive day.
- A full timestamp cutoff is normalized to UTC and its boundary is that exact
  instant. Eligibility is strict: `boundary < origin`. A cutoff equal to the
  origin is ineligible; UTC offsets are normalized before comparison.
- `targetDate`, `evaluation_start` and rolling-fold membership checks remain
  additional constraints after the origin check.
- Both estimator/training and calibration cutoffs must pass the shared
  `replay_origin.validate_information_cutoff` validator. `ml_ensemble.validate_cutoff`
  requires `origin`; the old target-date-only bypass is removed.
- Every fitted component, calibration transform, threshold grid, feature
  imputer, dispersion/donor/reference artifact, ensemble weight vector and
  preprocessing artifact carries a role cutoff in `artifactCutoffs` that must
  strictly precede the case origin.
- Input provenance records source, revision identity, availability/known-from
  timestamp and evidence quality. Authoritative evidence is limited to
  `recorded_observation`, `verified_publication` and
  `verified_source_artifact` with an explicit timestamp. Date-only availability
  (input `availableAt`/`knownFrom`, artifact `availableAt`, or fit manifest
  `maxInputAvailability`) resolves conservatively to the last representable
  instant of that UTC day, is non-authoritative (inputs are tagged
  `date_level_approximation` with diagnostic labels; the fit manifest quality
  becomes `date_level_approximation`), and never qualifies for an authoritative
  gate. Unknown evidence is labelled non-authoritative.
- Fit manifests record `fitInformationCutoff` (plus boundary, semantics,
  date-only flag and latest included date), `maxInputAvailability` and its
  source/quality, `trainingOutcomeIds` and `trainingOutcomeDateRange`,
  model/calibration/preprocessing versions, `fitType`
  (`retrospective_reconstruction` vs `contemporaneous_saved_artifact`),
  `retrospective`, and a separate `executionTimestamp`. A retrospective fit
  executed today may simulate an earlier cutoff only when every input is
  independently established as available before that cutoff; the actual
  execution timestamp does not move the simulated cutoff.
- A fit manifest must not contain an evaluated outcome ID in its training
  outcome IDs. Repeated lead origins share `outcomeId` but have distinct
  `caseId`s and are validated independently per origin.
- `ml_replay.save_artifact` embeds the fit manifest in artifact contract v2 and
  hash-verifies it on load. Legacy v1 manifests are rejected on load and by
  `validate_artifact_origin`, with a refit-and-re-export instruction.
- Placeholder sentinels (`unspecified`, `unfitted`,
  `fixture_mock_no_training_split`) produce
  `fitManifestStatus=placeholder_non_point_in_time` manifests. They remain
  hash-verifiable for read-only fixture loads without an origin, but any
  origin/target/fold/outcome/authoritative validation rejects them. They must
  not claim resolved bounds, input availability, input evidence quality,
  outcome IDs/dates, inputs, fit type, calibration/artifact cutoffs or
  authoritative status.

## Running the fixture tests

From the repository/track root with the pinned virtual environment:

```bash
OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2 \
NUMEXPR_NUM_THREADS=2 \
/home/aether/Documents/fantasy/fantasy-projections/fantasy_projections/.venv/bin/python \
  -m unittest fantasy_projections.fixtures.pit_cutoff.test_contract -v
```

The tests never touch a database or real evidence source; artifact round-trip
cases use a temporary directory.

## Consumer notes

- Import shared constants/functions from `fantasy_projections.replay_origin`
  (`resolve_cutoff`, `canonical_origin`, `validate_information_cutoff`,
  `validate_artifact_cutoffs`, `normalize_input_provenance`,
  `make_fit_manifest`, `make_placeholder_fit_manifest`,
  `validate_fit_manifest`, `canonical_identity`).
- Artifact persistence/loading lives in `fantasy_projections.ml_replay`
  (`save_artifact`, `load_artifact`, `validate_artifact_origin`).
- Ensemble bundle validation lives in `fantasy_projections.ml_ensemble`
  (`validate_cutoff` with required `origin`, plus embedded fit manifest,
  calibration cutoff and `artifactCutoffs` checks in
  `normalize_component_bundle`).
