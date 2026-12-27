# C12 controlled selection/release-check fixtures

**Classification: synthetic contract-only fixtures — not real evidence and
never eligible for real coverage, OOF folds, release gates or promotion.**

Both fixtures contain 31 distinct target dates (`2026-10-01..2026-10-31`),
10 players per date (310 authoritative-labelled synthetic cases), and meet
the existing unchanged sample minima: training 170 cases >= 150, development
70 cases >= 65, release-check 70 cases >= 65.  Splits follow
`calibration.date_boundaries`: development starts `2026-10-18`, release-check
starts `2026-10-25`.  Predicted score distributions are controlled 8-draw
arrays with deterministic identities and outcome revisions; they are not
simulated from real player data.

## `conflicting-count-arm-cases.json`

Development count trials deliberately select `dreb`, `ast` and rare `stl`
(CRPS improvement and non-worsening rare Brier), while rejecting `oreb`
(improvement below the existing 0.2% threshold), `tov` (worse CRPS) and rare
`blk` (worse Brier).  A controlled combined count-arm prediction offset
(`+0.5`) makes the combined arm beat the default on development and on the
unmutated release-check pass scenario.  The conflict mutation changes only
release-check actual outcomes and count errors: candidate/actual reversal
makes both the count-channel and combined-arm release gates fail, retaining
the default prior configuration.

## `cdf-calibration-selection-cases.json`

Training outcomes around the lower score tail make the fixed earlier-split
CDF map (fitted on training only) improve development CRPS and move IQR
coverage closer to 0.5; the map is frozen on training+development for the
release-check gate.  The conflict mutation changes only release-check actual
outcomes to `26.0`, flipping the CDF gate while the frozen CDF decision/map,
thresholds, selection manifest and predictions remain unchanged.

## Reproduce

```sh
cd fantasy_projections/subagent_work/fantasy-projections-track-goal-corrective-c12-20261223-180348
PYTHONPATH=. OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 \
  PYTHONDONTWRITEBYTECODE=1 \
  /home/aether/Documents/fantasy/fantasy-projections/fantasy_projections/.venv/bin/python \
  -m unittest fantasy_projections.test_calibration_selection_gate -v
```

The tests call the real `calibration.fit_release` / `calibration.fit` paths
with controlled generated predictions, plus one unmocked `replay_cases`
integration fixture.  Reports always label these inputs as synthetic
contract-only and never claim independent real performance.
