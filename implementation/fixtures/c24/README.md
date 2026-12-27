# C24 scoped league/season fixture

`c24-scoped-league-season-fixture.json` is a synthetic contract-only fixture
(`syntheticOnly=true`, `authoritative=false`, `fixtureClassification=contract_fixture`).
It is intended for consumers C01/C10b/ML corrected-dataset/comparator and
historical replay tests to verify:

- evidence scoring for league L1 returns L1 weights even though league L2 has a
  newer snapshot (Dec 1 11Z pts=3 vs L1 Dec 1 10Z pts=1);
- same-league correction after Dec 3 changes scoring at later origins while
  earlier origins retain the older revision/provenance;
- no requested league + multiple eligible leagues is ambiguous and uses an
  explicitly labelled non-strict predeclared fallback;
- same-league other-roster scoring is allowed deterministically and labelled;
- explicit scoring override cannot claim strict provenance;
- legacy snapshots without declared season use inferred content season or an
  explicit provisional same-league fallback, and far/declared conflicts reject;
- boundaries for league L1 season 2025 and 2026 are scoped by league AND season
  via `schedule.boundary_revision_for_cutoff`/`boundaries_for_cutoff`, preserving
  older-season revisions at later cutoffs, postponement verified-tipoff week
  assignment and one-game-week calendars, with explicit missing-calendar fields;
- identity people/team maps are scoped and never cross leagues.

Boundary revisions in the fixture are synthetic contract rows; importing them
requires `source='sleeper_matchup_calendar'` and `verified=true` only for
contract tests. This is not authoritative real calendar evidence; main still has
zero real schedule/boundary revisions and missing real authoritative calendar
source evidence remains an explicit blocker.
