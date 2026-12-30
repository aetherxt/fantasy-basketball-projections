# A19b exact independent weekly probability fixture

Owner: corrective assignment **A19b — Exact independent weekly probability**.

> **SYNTHETIC ONLY — NOT REAL EVIDENCE.** Every game ID, draw list and score
> in `exact_weekly_probability_fixture.json` is synthetic test data. It
> exercises the exact product-empirical-CDF probability, maximum distribution
> support/CDF, quantile conventions, path version and legacy saved-decision
> distinction. It must never be imported into a production/real evidence
> database or counted toward a release gate.

## Contract

- Current default independent path: `weekly-lockin-independent-2`
  (`probabilityMethod: "exact_empirical_cdf"`), no Monte Carlo sampling.
- Strict weekly beat probability: for eligible games with empirical draws
  `F_i(s) = count(draw <= s)/N`, `P(max draw > s) = 1 - product_i F_i(s)` with
  stable log-product handling and exact 0/1 endpoints (`O(n log n)`).
- Single-game week inherits the marginal exact probability and historical
  linear type-7 quantiles (`linear_type7_marginal`).
- Multi-game week weeklyBestIfPlays quantiles use the lower generalized inverse
  of the exact product empirical CDF on the sorted union support
  (`max_empirical_cdf_left_inverse`: smallest `x` with `F_max(x) >= p`, rounded
  to 2 decimals).
- Audit example: draws `[10,20,20,30]` and `[20,40]` at score `20` give
  `1 - (.75 * .5) = 0.625`.
- Legacy `weekly-lockin-independent-1` saved decisions keep immutable saved
  odds/distributions and are graded with their saved probability; new
  comparisons/decisions use `weekly-lockin-independent-2`.
- Experimental shared-role challenger `weekly-lockin-shared-role-1` keeps its
  seeded simulation and separate gate unchanged.

The cases are verified by
`fantasy_projections.test_exact_weekly_probability` together with the weekly,
Lock-In, replay and OpenAPI regression suites.
