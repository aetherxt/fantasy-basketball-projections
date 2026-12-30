# Part II task 1 shared fixture package

Versioned experimental fixtures owned by Part II task 1. They are shared by
Part II tasks 2–8 so every candidate trains and replays against the same case
IDs, feature columns, scoring versions and contract validation.

## Files

- `feature_fixture.json` — raw versioned fixture package
  (`fixtureVersion=part2-task1-fixture-2`,
  `contractVersion=part2-task1-shared-contract-2`). Contains three fixture
  leagues with distinct scoring weights (primary Sleeper, alternate
  rebound/assist weighted, and a minute-weighted configuration with
  `scoringVersion=cda6783d3aec2c7e`), five disjoint target dates
  (`2027-01-10`, `2027-01-11`, `2027-01-12`, `2027-01-14`, `2027-01-15`), five
  scenarios (`sparse_player`, `dnp`, `trade`, `future_correction`,
  `status_override`), eight prior game dates, 26 appearance rows (including
  the DNP row without playing statistics and two revisions for the corrected
  future game) and dated schedule/injury inputs.
- `exposure_fixture.json` — shared 320-draw exposure fixture for task 4–7
  contract validation (`shared-exposure-1`). Positive total and regulation
  minutes, nonnegative overtime minutes with exact `gameMinutes =
  regulationMinutes + overtimeMinutes`, positive regulation minutes <= 48,
  game minutes <= 60, unique scenario IDs, per-draw fallback and source flags,
  deterministic RNG metadata.
- `component_output_example.json` — matching 320-draw component output
  (`shared-component-1`) keyed by the existing scorer's box-score fields with
  aligned scenario IDs, provenance and primary scoring version.
- `feature_schema.json` — ordered 283 origin-only (`pit-ml-features-2`)
  feature columns, groups, level aliases, lead buckets, split definitions,
  rolling folds and three canonical scoring configs (primary, alternate and
  minute-weighted).
- `datasets/fixture_primary/`, `datasets/fixture_alternate/` and
  `datasets/fixture_minute/` — compact prepared current-schema fixture
datasets (`features.npz`, `cases.jsonl.gz`, `outcomes.jsonl.gz`,
  `manifest.json`) for the three fixture leagues, generated from the
  `pit-ml-features-2` origin-only contract. Each has 15 pregame cases (5
  outcomes × 3 lead origins, weights 1/3 each) and 5 outcomes. `read_feature_dataset`
  rejects stale `pit-ml-features-1` datasets; regenerate on demand with
  `ml_features.write_fixture_dataset_dir(path, package, league_key)`.
- `SHA256SUMS` — SHA-256 of every file in this directory except itself.

## Fixture scenarios

| Scenario | Date | Player | Expected behavior |
| --- | --- | --- | --- |
| `sparse_player` | 2027-01-10 | 900001 (BOS) | 1–2 prior played games; sparse flags and missing rates explicit |
| `dnp` | 2027-01-11 | 900004 (LAL) | DNP outcome has `playedVerified=false`, no zero playing stats |
| `trade` | 2027-01-12 | 900002 (LAL→GSW) | Dated trade event known 2027-01-06; prior-team history separated |
| `future_correction` | 2027-01-14 | 900003 (GSW) | Final outcome corrected after origin; pregame row unchanged |
| `status_override` | 2027-01-15 | 900005 (HOU) | Out report published 2027-01-14T08:00Z applies to 01-14 noon origin |

Fixture scores are synthetic and only exercise contract behavior; they are not
performance evidence.

## Validation and regeneration

```bash
/home/aether/Documents/fantasy/fantasy-projections/fantasy_projections/.venv/bin/python \
  -m fantasy_projections ml validate-fixture \
  --file fantasy_projections/fixtures/part2_task1/feature_fixture.json

/home/aether/Documents/fantasy/fantasy-projections/fantasy_projections/.venv/bin/python \
  -m fantasy_projections ml validate-exposure \
  --file fantasy_projections/fixtures/part2_task1/exposure_fixture.json --draw-count 320

/home/aether/Documents/fantasy/fantasy-projections/fantasy_projections/.venv/bin/python \
  -m fantasy_projections ml validate-component \
  --file fantasy_projections/fixtures/part2_task1/component_output_example.json \
  --exposure fantasy_projections/fixtures/part2_task1/exposure_fixture.json
```

The predeclaration/contract under `implementation/` records the canonical
fixture hash (`replay_origin.canonical_sha256(package)`) and file-level
checksums. Regenerate the prepared datasets with
`ml_features.write_fixture_dataset_dir(path, package, league_key)` for
`fixture_primary`, `fixture_alternate` and `fixture_minute`. Regenerate exposure/component files
with `ml_replay.build_deterministic_exposure_fixture` and
`ml_replay.component_output_contract_example` for the representative case
`playerId=900003`, `targetDate=2027-01-14`, `origin=2027-01-13T12:00:00+00:00`
in the primary fixture dataset.

## Static import for candidate tracks

```python
from fantasy_projections import ml_features as mf, ml_replay as mr
dataset = mf.read_feature_dataset("fantasy_projections/fixtures/part2_task1/datasets/fixture_primary")
package = mf.load_fixture_package("fantasy_projections/fixtures/part2_task1/feature_fixture.json")
alternate = mf.build_fixture_dataset(package, "fixture_alternate")
minute = mf.build_fixture_dataset(package, "fixture_minute")
```
