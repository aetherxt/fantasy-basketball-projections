# Part II task 5 shooting fixture package

Experimental, inactive boosted shooting-head fixture output owned by Part II
task 5. It uses the shared exposure fixture contract (`shared-exposure-1`) and
the representative fixture case `playerId=900003`, `targetDate=2027-01-14`,
`origin=2027-01-13T12:00:00+00:00` in the shared primary fixture dataset.

## Files

- `shooting_fixture_output.json` — deterministic 320-draw candidate output
  (`candidateId=boosted_shooting_heads`, `candidateVersion=part2-task5-shooting-1`,
  `scoringVersion=37f110a6426b573b`, seed `4522045908389352833`) with all 16
  `model.COUNTS` box fields, aligned `scenarioIds`, `scoreDraws`,
  `minutesDraws` equal to the shared exposure `gameMinutes` (including
  regulation/overtime draws), `coverage`, `sourceVersions`, and provenance.
  Shooting fields (`pts`, `fgm`, `fga`, `fg3m`, `fg3a`, `ftm`, `fta`) are
  coherent and exactly recomputed from two/three/free-throw makes. Non-shooting
  fields (`oreb`, `dreb`, `ast`, `stl`, `blk`, `tov`, `pf`, `tf`, `ff`) are
  explicit zero placeholders for the shared component contract and are owned
  by the coherent box composer in task 7. No shooting points are simulated
  independently.
- `shooting_fixture_summary.json` — CLI summary with canonical output hash,
  scenario-id hash, validation status and field lists.
- `SHA256SUMS` — SHA-256 of the files in this directory except itself.

The fixture output is deterministic: regenerating it with the same artifact,
input dataset and exposure yields byte-identical output
(`9a6381c03b85a774b66373f7a123bcf11911918506724c50697f2ca62dd811a5`).
`outputCanonicalSha256` in the summary is `d70a0c14c92e9f86ca442279a53ce83c5b671692eb59f225e4e4ce8a4c3932fd`
(canonical JSON form without the pretty-print formatting).

## Validation

```bash
/home/aether/Documents/fantasy/fantasy-projections/fantasy_projections/.venv/bin/python \
  -m fantasy_projections ml validate-exposure \
  --file fantasy_projections/fixtures/part2_task1/exposure_fixture.json \
  --draw-count 320
```

The candidate output is validated with the shared candidate contract validator
`ml_replay.validate_candidate_output` (requires the matching case record from
`fixtures/part2_task1/datasets/fixture_primary`). The shared component
validator `ml_replay.validate_component_output` is applied to the component
projection (`contractVersion=shared-component-1`, case/outcome identity from
the case record, `scenarioIds`, `boxScoreDraws`, `provenance`, `seed`); the
same projection validates through `ml validate-component --file <projection>
--exposure fantasy_projections/fixtures/part2_task1/exposure_fixture.json`.
Both validators passed during generation and in the task 5 test suite.

## Regeneration

From the track copy root:

```bash
PYTHONPATH=. /home/aether/Documents/fantasy/fantasy-projections/fantasy_projections/.venv/bin/python \
  -m fantasy_projections ml shooting-fixture \
  --input fantasy_projections/fixtures/part2_task1/datasets/fixture_primary \
  --artifact artifacts/part2_task5_shooting/training_split \
  --case-id '2027-01-13T12:00:00+00:00|2027-01-14|900003|0022700103' \
  --exposure fantasy_projections/fixtures/part2_task1/exposure_fixture.json \
  --scoring primary \
  --output fantasy_projections/fixtures/part2_task5/shooting_fixture_output.json \
  --summary-output fantasy_projections/fixtures/part2_task5/shooting_fixture_summary.json
```
