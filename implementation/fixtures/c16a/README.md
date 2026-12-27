# C16a shared replay target-label / frozen game-set fixture

`c16a_form_weekly_replay_fixture.json` is a **synthetic contract-only
fixture** for `c16-replay-target-label-1`.  It is explicitly marked
`syntheticOnly=true`, `contractFixtureOnly=true`, `diagnosticOnly=true`,
`notRealEvidence=true`, `evidenceKind="contract_fixture"` and never counts as
real evidence, coverage, OOF folds, release gates or activation.

Scenarios included:

- `verifiedPlayed` and `provisionalPlayed` rows under Sleeper-like
  `{"pts":1.0,"tf":-0.5,"ff":-1.0}` weights (`22.5` computed FPTS).  The
  provisional row (unverified discipline) is `provisional` diagnostic only;
  the fixture-marked verified row is `legacy_diagnostic` with eligibility
  `fixture_diagnostic_only`; both retain `diagnosticValue=22.5` and never
  become authoritative.
- `dnp` (excluded nonappearance, never zero-scored) and
  `incompletePlayed` (pending, no computed value).
- Pregame schedule `g1`/`g2` for player `p1`/team `10` (DEN vs LAL) week 8
  with eight prior appearances, canonical player-game IDs and the fixed
  weekly case ID (`replay_origin.case_id` over the first scheduled game).
- Cutoffs: exact `2026-12-09T00:00:00+00:00`, later
  `2026-12-10T00:00:00+00:00`, and date-only `2026-12-09` (conservative
  non-authoritative).

Consumers C16a/C16b/C16c should use `fantasy_projections.replay_targets`
directly rather than reimplementing label semantics; see
`contract/c16a-replay-target-label-contract.md` / `.json`.  Manifest hashes
are in `manifest/c16a-replay-target-label-manifest-<UTC>.json`.
