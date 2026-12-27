# B03b origin-universe synthetic fixture and shared contract

Files:

- `origin_universe_fixture.json` — versioned synthetic fixture (`goal-corrective-b03b-origin-universe-fixture-1`), SHA-256 `341acb5fb1f1d66366e4f3d73c49dd7a18d3e114132f2e1a11370c0dce97aced`.
- `build_origin_universe_fixture_db.py` — builds a temporary SQLite DB from the JSON fixture (`--omit-sources` removes schedule revisions, snapshots, and injury inputs for the strict-missing-source diagnostic path).
- `../contract/b03b-origin-universe-contract.md` — shared schema/CLI/hash contract.
- `../manifest/b03b-origin-universe-fixture-*.json` — actual generated split manifest, canonical case manifest, outcome attachment manifest, and CLI summary for this fixture (generated with canonical primary scoring weights, league `1411448359499075584`, season `2027`, query window `2027-01-18..2027-02-12`, `generatedAtUtc` recorded in each manifest).

Fixture scenarios (all synthetic, no fitting/activation):

| Scenario | Players / target |
| --- | --- |
| Two scheduled players, one later played, one later DNP | `900001` played; `900002` DNP on `2027-02-11` game `0022700201` |
| Later called-up player absent from origin roster | `900003` — out of universe, no forecast case |
| Later traded player not on origin scheduled team | `900004` — out of universe, no forecast case |
| Later rescheduled game | game `0022700202`: revision known `2027-02-08T06:00:00+00:00` moves it from `2027-02-11` to `2027-02-12`; origin `2027-02-04` case is `postponed`, later origins see the moved game |
| Missing origin roster | target date `2027-01-19`; roster snapshot issued `2027-01-20T00:00:00+00:00` (after all origins); zero cases and `unknown_origin_roster_unavailable`; observed outcome `900011` is `unknown`, not out-of-universe |
| Late-origin injury status-zero | `900006` Out report published `2027-02-09`; DNP at earlier origins, `injury_status_zero` at `2027-02-10T12:00:00+00:00` |
| Missing outcome | `900007` scheduled, no observed outcome → `missing` |
| Unverified discipline exclusion | `900008` played but discipline unverified → `excluded` (`provisional_unverified_discipline`) |
| Corrected played outcome | `900010` has an earlier revision and current correction → `corrected`, still paired-played eligible |

Reproduce:

```bash
# from an integrated source root (track or main) with pinned venv
PYTHONPATH=. /home/aether/Documents/fantasy/fantasy-projections/fantasy_projections/.venv/bin/python \
  <shared>/fixtures/b03b/build_origin_universe_fixture_db.py \
  <shared>/fixtures/b03b/origin_universe_fixture.json /tmp/opencode/b03b-fixture.sqlite3
PYTHONPATH=. /home/aether/Documents/fantasy/fantasy-projections/fantasy_projections/.venv/bin/python \
  -m fantasy_projections ml build-corrected-features \
  --db /tmp/opencode/b03b-fixture.sqlite3 --start 2027-01-18 --end 2027-02-12 \
  --league 1411448359499075584 --season 2027 --output /tmp/opencode/b03b-out
```

Expected fixture results (`origin_universe` default mode):

- `authoritativeCaseCount = 24`, `diagnosticCaseCount = 0`, `forecastOpportunityCaseCount = 24`.
- 78 origin enumerations: 75 authoritative (5 with scheduled games + 70 authoritative no-scheduled-game date/origins), 3 `unknown_origin_roster_unavailable` (`2027-01-19` origins).
- Outcome attachments: `played=5`, `corrected=3`, `dnp=5`, `injury_status_zero=1`, `missing=6`, `postponed=1`, `excluded=3`.
- Eligibility: `pairedPlayedCaseCount=8`, `pairedPlayedOutcomeCount=3`, `scoringEligiblePlayedCaseCount=8`, `gradingUsableCaseCount=17`, `nonPlayedCaseCount=12`, `statusOverrideCaseCount=1`, `excludedCaseCount=3`.
- Unmatched observed outcomes: 9 observed, 6 matched to cases, 3 unmatched → `classifiedOutOfUniverseCount=2` (`900003`, `900004`), `classifiedUnknownCount=1` (`2027-01-19` `900011` because origin roster is unavailable).
- Stable hashes: `caseIdsSha256=2ead5cd8c1d17f5c5b1f7e99fbdd5dd1cb304678035548da779bd2f26dbd058d`, `pregameOpportunityMembership.membershipSha256=01a614d3fc9f2098e0e1e5fc6d809059d90b6fe7db48037c3eed7f8d95b0362b`, `pregameInputProvenanceSha256=e3d87c98a045c151999b3f1e92c4d954788a4b76545cb2926b5fac7a5d70eca7`, `outcomeAttachmentManifestSha256=de65f166ac8bb7ae91b32e03e711e505c3f75db787f29a4d047213680cfd315b`.
- Reordering/removing/correcting target outcome rows leaves the pregame opportunity membership hashes, pregame entries, canonical case IDs, and pregame case content unchanged; only outcome/attachment fields and outcome-dependent split weights change.
- `--mode retrospective_diagnostic` (or `--retrospective-diagnostic`) explicitly builds the old outcome-selected 27-case retrospective cohort with `authoritativeCaseCount=0`.
- `--omit-sources` DB: default strict path emits zero cases and zero authoritative cases with `unknown_schedule_unavailable` across all 78 origin enumerations and 9 unmatched observed outcomes all `unknown`; retrospective diagnostic path builds 27 diagnostic cases with `authoritativeCaseCount=0`. Existing `ml corrected-audit` remains available explicitly.
