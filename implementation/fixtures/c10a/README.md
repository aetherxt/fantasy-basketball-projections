# C10a target-label timing fixture

`20-game-coherent-fixture.json` is a **synthetic contract-only fixture**
generated from `fantasy_projections.test_replay_origin.make_row` and
`team_fixture_rows` (20 played games every two days from 2026-10-01 for player
`p0`, DEN vs LAL). It is not real evidence and cannot count toward real
coverage, OOF folds or release gates.

Datasets included:

- `dated20`: every row has `_known_from` = next-day `05:00:00+00:00`.
- `legacyBlank20`: same rows with blank/absent availability (old historical
  diagnostic behavior).
- `provisionalDiscipline20`: blank availability and
  `disciplineVerified=false` under `tf=-0.5, ff=-1` (separate provisional
  diagnostic set; default replay returns no authoritative cases).
- `targetCorrectionAfterCutoff`: target `g19` has an earlier played revision
  known 2026-11-09T05:00 with `known_until` 2026-11-10T10:00 and a later
  correction known 2026-11-10T10:00.
- `targetDnpRevision`: later target revision is documented DNP; excluded when
  known by fit cutoff and earlier played revision retained when DNP is known
  only after cutoff.
- `targetUnknownRevision`: later target status unknown; remains pending.
- `bonusScoring20`: dated rows with `disciplineVerified=true` and bonus-level
  points/counts for multiple-scoring-version comparison.
- `targetOpportunitiesExample`: six fixed pregame opportunities for targets
  14–19 using the C10b seam (team/opponent/home/away/prediction origin/tipoff
  fixed before the outcome).

Expected counts are in `scenarios`:

- dated fixture with fit cutoff `2026-11-09T12:00:00+00:00` → **six**
  authoritative targets (Oct 29, Oct 31, Nov 2, Nov 4, Nov 6, Nov 8) with
  label values 34.2; label availability is postgame next-day 05:00 (after
  prediction origin, before fit cutoff).
- legacy blank fixture → **six** `legacy_diagnostic` targets, zero
  authoritative; old historical behavior retained only as labelled
  diagnostic.
- provisional discipline fixture → **six** `provisional` labels, zero
  default/authoritative cases.
- zero `tf`/`ff` weights → six authoritative targets
  (`disciplineRequired=false`).
- target correction after fit cutoff → earlier revision retained (34.2);
  cutoff after correction → corrected actual 114.2.
- DNP before cutoff → 5 authoritative + 1 `excluded_nonappearance`; DNP after
  cutoff → earlier played revision retained (6 authoritative); unknown before
  cutoff → 5 authoritative + 1 `pending`.

Contract documentation and field lists are in
`contract/c10a-case-label-contract.md` and `.json`. Manifest hashes are in
`manifest/c10a-case-label-contract-manifest-<UTC>.json`. Real evidence remains
missing/unavailable (see contract and implementation report); no model
candidate is activated.
