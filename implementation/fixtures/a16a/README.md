# A16a canonical scoring-line and fractional-minutes fixture

Owner: corrective assignment **A16a — Canonical scoring line and box
validation**. Published for **A05** (exposure bounds/profiles), **A03a**
(line export), **A16a** (central validation/scoring) and **A16b** (experimental
scoring adapters).

> **SYNTHETIC TEST RECORDS ONLY — NOT REAL PLAYER/GAME EVIDENCE.** Every
> player, game, team, date, row and outcome in
> `canonical_scoring_line_fixture.json` is synthetic. It exercises contract
> behavior only and must never be imported into a production/real evidence
> database or count toward real coverage, authoritative grades, prospective
> samples or release gates. The fixture carries `syntheticOnly: true`,
> `notRealEvidence: true` and `syntheticRecordsOnly: true`. Scoring
> configuration metadata is copied verbatim from frozen canonical league
> rules (`primary`/`alternate` from `ml_replay.CANONICAL_LEAGUES`,
> `minute_weighted` from shared A17a `alternate_minute_weighted`).

## Files

- `canonical_scoring_line_fixture.json` — versioned
  (`a16a-canonical-scoring-line-fixture-1`) contract fixture: 3 canonical scoring configs
  (`primary`, `alternate`, `minute_weighted`) plus synthetic probe configs,
  defect reproduction (32.5-minute 10-point row under `{"min":1,"pts":1}`
  must score exactly `42.5`, not `10.0`), 7 canonical complete lines paired
  with fractional minutes, accepted/rejected alias and derived-field cases,
  rejection cases (including the impossible two-point line
  `FGM=5 FGA=5 3PM=0 3PA=4 PTS=10`), exposure bound/profile examples,
  whole-draw rescore arrays, conditional-exposure example, decimal half-up
  cases and strict-tie expectation.
- `README.md` — this file.
- `SHA256SUMS` — SHA-256 of every other file in this directory (verify from
  inside the directory: `sha256sum -c SHA256SUMS`).

## Contract summary

Module: `fantasy_projections.scoring_line` (imports only `model`; the default
released forecast path never imports experimental ML modules).

- Counts are nonnegative integers; fractional minutes are validated separately
  and never placed in integer counts (`min` in a count line rejects with
  `minutes_in_count_line`).
- Minute values are finite/nonnegative without rounding; minute-weighted
  configurations require aligned minutes per outcome/draw, and missing
  minutes are explicit unavailable (`missing_minutes`).
- Coherent whole-line identities: `FGM<=FGA`, `3PM<=3PA`, `3PM<=FGM`,
  `3PA<=FGA`, **`FGM-3PM<=FGA-3PA`**, `FTM<=FTA`,
  `PTS = 2*FGM + 3PM + FTM`, `reb = oreb+dreb`,
  `fgmi = fga-fgm`, `ftmi = fta-ftm`, `dd`/`td` and bonus flags consistent
  when supplied. Aliases resolve once; conflicting aliases reject
  (`conflicting_alias_values`).
- Missing discipline/other fields stay explicit `None` (never zero-filled);
  partial/incomplete lines are not scored.
- Exposure bounds align with A05: positive regulation minutes `<= 48`,
  nonnegative overtime, total `= regulation + overtime <= 60`, five-period
  profiles in `[0, 12]` per quarter and reconciled to regulation/overtime/
  total. Overtime exposure is preserved.
- Whole-box scoring pairs each draw row with its own aligned floating-point
  minutes before invoking released `model.score` with exact Decimal
  `ROUND_HALF_UP` semantics; primary/alternate non-minute cent rules preserve
  the exact vectorized fast path.

## Verification

```bash
cd implementation/fixtures/a16a   # or shared fixtures/a16a
sha256sum -c SHA256SUMS
```

Consumer test coverage lives in
`fantasy_projections/test_ml_scoring_line.py`; package fixture copy:
`fantasy_projections/fixtures/a16a/canonical_scoring_line_fixture.json`
(identical bytes).
