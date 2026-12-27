# Pre-fix audit of official final completeness

## D31 — A structurally impossible NBA final can be certified complete

On a fresh temporary SQLite database, call `final_coverage.apply_official_final` with the scheduled final and default payload from `test_final_coverage._schedule_game()` and `_payload()`, using an observation time of Dec 2 at noon UTC. The home roster contains one played row with 30 minutes. The away roster contains one documented DNP and zero played players. The importer returns `status="ok"` and persists `verified_final=1`, `player_coverage_complete=1`, `box_complete=1`, and `coverage_status="complete"`. Its evidence counts confirm just one played player across both teams.

The validator requires a nonempty status list on each team and at least one played row across the entire game. Individual box arithmetic is checked, but the impossible participation on the two sides never prevents complete coverage. A previously known roster can detect some omissions. This does not protect first observations or incomplete source rosters. The regression fixture demonstrates the engineering problem and supplies no real outcome evidence. [Official final roster validation](../fantasy_projections/final_coverage.py#L3648)

### Positive minutes qualify regardless of magnitude at the shared classifier boundary

A complete played box with 99 minutes and two points received authoritative fantasy points in the direct classifier probe. Missing minutes kept it incomplete, and zero minutes conflicted with the played status. A very short positive appearance was valid. The direct classifier has no game-duration input. A separate temporary database probe applied an official period-4 final with home minutes [99, 36, 35, 35, 35] and away minutes [48, 48, 48, 48, 48]. Both sum to 240, but the writer nevertheless recorded complete coverage and verified final for the 99-minute box. [Box completeness logic](../fantasy_projections/final_coverage.py#L824)

### Official finals can certify impossible starter counts

A temporary official period-4 final had six players per side logging 40 minutes apiece, all with affirmative starter flags. Each side had a plausible 240 total minutes. The official writer recorded complete coverage and verified final while accepting the contradictory starting-lineup evidence. A direct official parser probe also confirmed that `"0"` becomes false, while missing and malformed starter values both disappear. The later official reconciliation code can fill absent starter values from predecessor evidence. A temporary official-writer probe then applied a played-to-DNP correction. The current box correctly changed minutes to zero and removed points, but retained `starter=True` from the prior played revision. The probe verifies the persisted contradiction, not a changed forecast. [Official final validator](../fantasy_projections/final_coverage.py#L3733)

### Archive settlement also accepts implausibly short team participation

A temporary archive fixture with one played row per team, 48 and 43 minutes, passed archive row validation. In a temporary database, the archive coverage recorder then returned complete coverage with both box and DNP completeness set. A variant with the second team represented by only a DNP was incomplete, so the confirmed gap is that a single played row on each side can satisfy this archive completeness check. [Archive coverage recorder](../fantasy_projections/final_coverage.py#L4241)

### A third-team player does not block archive certification

A temporary archive box contained played rows assigned to teams 1, 2 and 3 for one game, with team-log rows for 1 and 2. The archive row validator accepted it. The coverage recorder inferred teams 1 and 2 and reported complete with no unresolved reasons despite the extra positive-minute row. When more than two teams are inferred it takes the first two sorted IDs. [Archive team inference](../fantasy_projections/final_coverage.py#L4286)

### Archive partition settlement can coexist with a required game gap

In a temporary database, the archive recorder received both required partition names and nonempty team rows, but only one player's box row for one game. It reported one incomplete game with observation status `ok`, and `archive_source_settled` returned true. The helper also returned true before any archive observation existed. This verifies that partition settlement alone cannot support a game-completeness claim. The normal backlog repair behavior remains to be verified. [Archive settlement](../fantasy_projections/final_coverage.py#L4481)

### Games missing entirely from the player partition escape the archive coverage counts

The archive recorder received team rows for two games but player rows for only the first. It reported one complete game, zero incomplete games, and a settled archive. The second game had no coverage entry at all. This fixture exercises the recorder and does not establish whether a later schedule-driven catch-up independently discovers the omitted game. [Archive grouping](../fantasy_projections/final_coverage.py#L4250)

## D32 — A rejected historical fetch failure rewinds the current source observation

In a temporary database, apply the official-final fixture at Dec 4 noon UTC. Then call `record_game_failure` for the same game with a timeout observed Dec 2 noon UTC. The coverage revision rejects the out-of-order state change and the current game coverage remains complete. The source observation nevertheless changes from successful on Dec 4 to failed on Dec 2, moves both partitions to missing, and retains a Dec 4 last-success time. This produces inconsistent current coverage and source diagnostics. A successful outcome revision should remain current while a historical failure is retained in its own audit evidence. [Failure writer](../fantasy_projections/final_coverage.py#L4057) · [Observation upsert](../fantasy_projections/final_coverage.py#L2630)

A control with two different official payloads showed that a backdated appearance rewrite raised `BackdatedRevisionError` and preserved the newer current box row and eligible coverage revision.

### A genuine archive correction inherits the earlier package timestamp

A temporary database received an archive package on Dec 5 and the same package with one team pace changed on Dec 6. The source revision and observed-at timestamp advanced. Both known-from and available-at remained Dec 5 because per-game completeness had not changed. This verifies the misdated source observation without asserting that a cutoff-scoped model currently uses the new content. [Archive observation update](../fantasy_projections/final_coverage.py#L4424)

### A disjoint historical import rewinds the current season observation

A temporary database recorded Game A's archive package on Dec 6. Submitting an older changed package for the same game raised the expected per-game backdated revision error. Submitting a Dec 5 package for Game B instead succeeded and replaced the current season source revision and observed-at timestamp with the older values. The probe calls the archive recorder directly, so public command reachability remains unverified. [Archive observation update](../fantasy_projections/final_coverage.py#L4424)

### An older archive failure rewinds observation status

Using the archive observation helpers in a temporary database, a Dec 5 timeout after a Dec 6 settled import changed status from ok to failed, rewound the observed-at time, and changed `archive_source_settled` from true to false. The previously accepted revision and partition list still appeared as last-success evidence. A separate later-failure fixture supplied a different attempted revision. The stored current observation paired that rejected revision with the previous accepted payload hash and availability timestamp, while keeping the previous revision as last success. The recorder accepts an attempted revision directly. The current refresh failure adapter does not supply it. [Archive failure recorder](../fantasy_projections/final_coverage.py#L4464)

### Newly available archive partitions inherit the old partial timestamp

At the archive recorder boundary, a Dec 5 observation lacked the required event partition. On Dec 6 it gained that partition while normalized rows were unchanged. The stored current status became ok and listed all three partitions under the original Dec 5 known-from time and the same content revision. The package hash alone cannot distinguish the two partition-readiness states. [Archive observation update](../fantasy_projections/final_coverage.py#L4424)

## D33 — Box-score ingestion can erase invalid source evidence

Call `sources.final_box_records` with the official-final fixture. For the played row, change `assists` to 4.9 and `steals` to the JSON Boolean true. Add ordinary positive-minute box statistics to the other team's documented DNP row. The parser emits four assists and one steal, and rewrites the contradictory DNP as a zero-minute row without counts. The forwarded rows no longer contain the evidence that would let the shared classifier identify the bad counts or conflicting participation. The archive box path also casts counts with `int()` before validation. [Official box parser](../fantasy_projections/sources.py#L141) · [Archive count conversion](../fantasy_projections/sources.py#L290)

### A fractional official status is accepted as final

A direct fixture set the NBA box game status to numeric 3.9. Both the source box parser and the official-final coverage validator returned played records, as they did for the exact final code. Integer conversion erased the malformed status. The fixture also showed that both normalize `PT0M90S` to 1.5 minutes, without establishing whether that duration spelling violates the source contract. [Official final state gate](../fantasy_projections/sources.py#L130)

### Normalized archive validator accepts fractional and impossible box counts

A copy of a stored played row was changed in memory to record 4.9 assists and two made shots on one attempt. `final_coverage.validate_archive_rows` accepted the row. On the saved database itself, all 35,084 positive-minute rows out of 42,546 appearance rows passed a read-only check for finite nonnegative integral core counts and the three made-versus-attempted bounds. This does not measure whether a provider value was already coerced before storage. [Normalized box completeness check](../fantasy_projections/final_coverage.py#L824)

### The normalized box permits points that disagree with shooting totals

A copied played row was adjusted to contain 20 points, one made two-point shot, and no free throws or three-point shots. The archive validator accepted it and the shared classifier returned `verified_played`. A direct scoring fixture confirmed that changing only points from 2 to 20 under a one-point-per-point rule changed authoritative fantasy points from 2.0 to 20.0 while retaining grade eligibility. The read-only scan of saved played rows found zero mismatches where points, field goals made, three-pointers made and free throws made were all present. [Normalized box completeness check](../fantasy_projections/final_coverage.py#L824)

### Zero-minute DNP with positive counts is accepted as verified nonappearance

A normalized archive status row had documented DNP, zero minutes, two points, and a made field goal. The archive validator accepted it. The shared result classifier returned `verified_dnp` and excluded it from grading as documented nonappearance. This confirms the contradiction can survive past raw parsing when callers supply normalized evidence. [Normalized DNP validation](../fantasy_projections/final_coverage.py#L4223)

### Archive DNP validation treats invalid minutes as missing

The archive validator accepted documented DNP rows with minutes set to malformed text, Boolean false or NaN because its numeric conversion returned the same sentinel as missing data. The shared result classifier marked all three corrupt. Missing and numeric zero were verified DNP controls. Negative minutes were rejected by the validator and classifier. [Archive DNP guard](../fantasy_projections/final_coverage.py#L4223)

### Archive identity and date validation

Using the same two-row temporary Parquet fixture, replacing one row's game ID with null raises `AttributeError` at `startswith()`. Replacing its game date with null raises at `isoformat()`. Replacing its player ID with null returns a row whose normalized player ID is still null. In the first two cases the valid neighboring row is never returned. Historical closing extraction catches `OSError`, `ValueError` and `ImportError`, so these malformed input cases can escape the per-season result. [Archive normalization](../fantasy_projections/sources.py#L289) · [Historical extraction](../fantasy_projections/service.py#L3187)

### Official player keys accept invalid populated identifiers

The official final validator rejected a null player ID. In otherwise identical fixtures it accepted Boolean false, a whitespace-only ID, and numeric zero, returning player keys `"False"`, `" "` and `"0"`. The direct fixture establishes accepted normalized keys, without claiming such records exist in the saved database. [Official final validator](../fantasy_projections/final_coverage.py#L3733)

### Conflicting participation across archive tables

The temporary fixture paired a valid 48-minute player box line with an explicit in-box DNP under the same game and player. The loader returned the row as played, attached the DNP status row's starter flag, and discarded the participation conflict. A later validator sees the synthesized played row alone. A separate fixture paired a Team 1 box row with a Team 2 status row marked played and starter. The loader kept Team 1 and copied the Team 2 starter flag. Two status rows with correct team and participation but opposing starter flags also reproduced a conflict: reversing the rows changed the exported flag from false to true. A status-only row with string `"false"` in the in-box field passed the loader truthiness check and created a zero-minute row. The downstream status mapper kept it unknown and undocumented, so the fixture demonstrates bogus row creation, not a verified DNP. [Archive status join](../fantasy_projections/sources.py#L526)

### Invalid team metrics survive archive normalization

A temporary team Parquet gave Team 1 NaN pace, negative 100 possessions, and 40 made field goals on 30 attempts. The loader returned Team 1 with NaN pace and derived Team 2 opponent turnovers and free throws per 100 possessions of negative 10 and negative 20. The input guard checks truthiness and missing fields before arithmetic. A follow-up on a temporary SQLite database confirmed that the team writer rejects NaN at JSON serialization but accepts and persists finite negative opponent rates. This verifies the writer distinction independently of the archive transaction. Served forecast impact remains unverified. [Team archive normalization](../fantasy_projections/sources.py#L548)

### Matchup adjustment divides by a valid zero reference rate

Five prior games per team satisfied the matchup sample minimum. All had zero opponent free-throw attempts and otherwise positive, finite matchup inputs. Calling the live matchup context calculator raised `ZeroDivisionError` when it divided the opponent rate by an all-zero league reference. Archive validation must continue to permit verified zero counts, so the forecast consumer also needs a guarded reference-rate calculation. [Matchup calculator](../fantasy_projections/context.py#L48)

## D34 — Archive row ordering changes the accepted box score

A temporary Parquet fixture contained two rows for the same player and game and one unchanged opponent row. The duplicate rows disagreed only on assists. The loaded result used seven assists when that row came last and zero assists when the rows were reversed. The importer overwrites the first row before downstream checks can observe the conflict. [Archive loader](../fantasy_projections/sources.py#L305)

### Team archive duplicate contaminates both teams' matchup inputs

The team loader applies the same last-row-wins rule. A temporary team-only Parquet fixture with reciprocal opponent rows and conflicting duplicates for Team 1 returned Team 1 pace of 90 and Team 2 opponent turnovers per 100 possessions of 20 in one order. Reversing the duplicates returned pace of 100 and opponent turnovers of 10. The cutoff filter itself uses the same Eastern-date condition in both player and team loops. [Team archive loader](../fantasy_projections/sources.py#L548)

### Archive injury editions tied on publication time

A temporary injury-report Parquet contained Out and Available for the same player and game, both published at 19:00 UTC before a 20:00 UTC cutoff. Loading Out first returned Out, and loading Available first returned Available. The loader compares the publication string using a strict less-than test and discards the competing row. The fixture reproduces the loader result, without asserting which historical consumers currently apply it. [Archive injury loader](../fantasy_projections/sources.py#L541)

### Unique player rows disagree on a game date

One temporary Parquet game contained two distinct player IDs with dates December 1 and December 2, both before cutoff. Both input orders passed `validate_archive_rows` and returned both dates. Reversing the rows switched the compact closing evidence's date from December 2 to December 1. The archive loader uses the same last-row game date for any appended DNP. [Archive game date assignment](../fantasy_projections/sources.py#L306)

### Equal-time injury conflicts also occur when merging sources

Calling the refresh injury merge helper with archive Out at 19:00 UTC and live official Available at 14:00 Eastern on the same date produced whichever record was passed second. The helper compares normalized instants correctly but uses argument order for equal times. Refresh calls it when combining saved and archive evidence and when combining those results with live official data. The direct test verifies merge behavior, while served forecast impact has yet to be exercised. [Refresh merge helper](../fantasy_projections/service.py#L377)

### Logical archive revision changes when equivalent rows are permuted

Calling the archive revision helper with two unique player rows produced revision suffix `8c03015d86b465c8`. Reversing the identical rows produced `0a185769feddcd9b`. Dictionary keys are sorted for hashing, but the top-level row lists retain input order. Recording the two orders on successive days in a temporary database also changed both the stored source revision and last-success revision. The observation’s known-from time and the game’s complete status stayed the same. This verifies persisted source identity drift, while downstream promotion or grading impact remains unverified. [Archive revision identity](../fantasy_projections/final_coverage.py#L4229)

### A contradictory listing in one injury PDF is reduced to a single matched row

The simple PDF parser returned either Denver Available or Los Angeles Out for the same player and game depending on the order of two contradictory lines. The edition parser preserved two raw reports but returned one matched report without an anomaly in both layouts. A follow-up passed both layouts through the real fixture refresh on separate temporary databases. Each edition was accepted durably. One returned Denver Available and `assumes_playing`; reversing the lines returned Los Angeles Out and `official_status_zero`. The durable status-as-of query returned the same order-dependent winner as each forecast. Repeating the full refresh with both conflicting lines tagged Denver gave the same order-dependent change, and both durable selections reported ambiguity false. Team attribution validation alone therefore does not repair the same-team conflict. The durable edition normalizer independently repeats last-row-wins behavior for contradictory records in directly supplied `matchedReports`: reversing a Denver Out and Available returned available and out respectively, before content hashing. [Durable status normalization](../fantasy_projections/injury_report_history.py#L599) [PDF report parsers](../fantasy_projections/sources.py#L576)

### Live-only parsing clears injury status from a disputed team submission

A later fixture PDF marked Denver both No injuries and Not yet submitted. The edition parser reported a team submission conflict and excluded that pair from submitted coverage, but the simple parser included it as submitted in either line order. With a durable prior Out, normal refresh retained the Out and zero forecast. Forcing edition persistence failure on the otherwise identical refresh instead published an assumes-playing forecast with a `not_listed` clearance based on the disputed submission. [Simple PDF report parser](../fantasy_projections/sources.py#L576)

### Direct durable normalization drops conflicting team submission rows

The durable normalizer chose the last slot when a game contained two Denver slots marked submitted and not yet submitted. It chose the last game record when those slots came in separate records with the same game ID. Reversing input order switched the normalized team status in both shapes. A follow-up used the actual durable ingester with a prior valid Out and a later edition supplying duplicate Denver slots. Both editions were accepted in either slot order. A final not-yet-submitted slot left the durable result Out, whereas a final submitted slot changed it to `not_listed` with clearance true. [Durable game normalization](../fantasy_projections/injury_report_history.py#L558)

### An unmatched injury listing can be interpreted as a clearance

A durable two-edition fixture first identified Test Player as Out. The next Denver report listed an Out player as `Player, Tst` with the same injury detail. The parser reported one unmatched row and treated Denver as submitted. Durable resolution then cleared the original player to `not_listed`. Without reliable identity resolution, this fixture cannot establish whether the prior player was omitted or remains listed under a spelling variation. A second fixture used the identical raw name in both editions, but added a second equally named directory player at the later edition. The parser flagged the Out listing ambiguous, accepted the edition, and durable resolution again cleared the original player. A separate refresh fixture forced edition persistence to fail after the typo listing was fetched. It also published an assumes-playing forecast with `not_listed`, reproducing the unsupported clearance on the live-only path. [Durable clearance derivation](../fantasy_projections/injury_report_history.py#L905)

### A no-injury declaration and an Out listing do not raise a submission conflict

A PDF fixture included both Denver No injuries and an explicit Denver Out listing. Reversing the lines did not change the result: the parser recorded the listing and emitted no submission conflict or anomaly. In a two-edition durable fixture, this internally inconsistent submission cleared a different previously Out player by omission while keeping the newly listed player Out. [Injury edition parsing](../fantasy_projections/sources.py#L665)

## D35 — An incomplete event feed certifies discipline zeros

The temporary archive fixture had one played player on each side and an event table containing a single first-quarter timeout. Both loaded rows reported `disciplineVerified=True`, `tf=0` and `ff=0`. The archive loader marks games with any event as verified for discipline unless a recognized technical-foul subtype sets the uncertainty flag. It makes this decision before structural or period reconciliation. [Archive loader](../fantasy_projections/sources.py#L373)

### Repeated flagrant event produces a verified double count

A temporary Parquet play-by-play fixture delivered an identical flagrant event twice under the same action ID and action number. The imported box was marked `disciplineVerified=True` with two flagrants for the player. A separate synthetic event explicitly labeled Team 2 but naming a Team 1 player also counted as a verified flagrant for that player. The archive event column projection ignores the event-side team field. The fixture confirms the output of normalization. It does not establish whether this duplicate occurs in the live source. [Archive foul counter](../fantasy_projections/sources.py#L346)

### Archive event period handled differently by quarter and closing paths

A temporary box and play-by-play fixture used a timeout whose Parquet period was the string `"1"`. The closing accumulator read the period, after which the archive quarter path compared the unconverted string to an integer and raised `TypeError`. The import returned no normalized fixture result. Independently, passing period `4.9` to the closing accumulator added period 4 to `periodsSeen` without an `invalid_period` reason. Thus its structural check can count a fractional period as regulation evidence. [Archive event loop](../fantasy_projections/sources.py#L335)

### A changed verified discipline count loses verification during final reconciliation

Directly reconciling a verified zero-technical row with a later played row carrying one technical and `disciplineVerified=True` returned `disciplineVerified=False`. An unverified changed count was also unverified, while a box-only copy with unchanged counts retained prior verification. The reconciliation compares the counts before considering the incoming authority. A follow-up called the actual archive appearance writer twice on a temporary SQLite database. It stored zero technicals with verification true on the first observation, and one technical with verification false after the correction. This confirms the persisted behavior through the writer used by refresh. A full refresh or affected model output was not exercised. [Discipline reconciliation](../fantasy_projections/final_coverage.py#L3628)

### Equal foul counts copy verification across a team or participation correction

The direct reconciler carried verified discipline from a 30-minute Team 1 row into an unverified Team 2 row with the same zero counts, and likewise into a normalized DNP containing explicit zero counts. The ordinary archive appearance writer persisted the Team 2 correction with verification inherited from Team 1. An unchanged compatible row is a separate valid preservation case. [Discipline reconciliation](../fantasy_projections/final_coverage.py#L3628)

### Team corrections also inherit previously verified quarter and closing evidence

A direct reconciliation fixture used a verified 30-minute quarter breakdown and a reconciled closing row. The incoming box retained player, game and matching totals but swapped the team and opponent, and supplied no starter, quarter or closing evidence. The result still contained all three inherited fields and reported the quarter and closing features as preserved. The compatible same-team control retained those features as expected. [Final reconciliation](../fantasy_projections/final_coverage.py#L3570)

## D09 follow-up — Form validation CLI leaves SQLite open

Invoking the standalone form validation main with a real temporary database connection and a stubbed successful validator returned normally, after which the command-owned connection still accepted `SELECT 1`. SQLite's connection context manages transactions but does not close the handle. The full suite also emitted an unclosed-database warning, but its allocation site is unverified and is not attributed to this command. [Form validation CLI](../fantasy_projections/form_validation.py#L2815)

## Implementation handoff

D31 owns final and game completeness, D32 owns official source observation ordering, and D32b owns archive-season availability and failure provenance. D33 owns raw and normalized validity, D33b owns matchup-rate fallback, and D34 owns box/team duplicate and canonical archive identities. D34b owns injury-report conflicts across archive, PDF, refresh and durable selection. D35 covers play-by-play discipline validation, while D35b covers correction-time feature preservation. Run the integrated final resolver and grading checks only after the corrected observation and feature contracts are composed. See [merge instructions](../plan/next-model-improvements.md#merge-instructions).

## D15 follow-up — Invalid cached injury timestamps can interrupt merging

A direct refresh helper probe merged a valid Available report against a stored Out row. The cached row raised `ValueError` when its publication text was malformed and `AttributeError` when it was null. The merge runs before future-game and publication filtering. Those final filters do prevent a well-formed post-tipoff report from gating a normal upcoming game, since the selected game must tip after now and the report must be published by now. A follow-up ran the real offline refresh build and publication wrapper with fixture inputs on a temporary database. A lone cached Out row for an upcoming game with publication text `garbled` reached the final eligibility comprehension and aborted the refresh with `ValueError`, even without a competing report. [Refresh injury merge](../fantasy_projections/service.py#L1922)

A repeat first published a valid snapshot at 18:00 UTC, then inserted the malformed cached row and requested refresh at 19:00. The refresh failed but the prior snapshot remained identical and the snapshot count remained one. A separate merge-and-filter probe selected a cached 20:00 Available over an eligible 18:00 Out, then filtered the future winner at a 19:00 cutoff. The eligible older report had already been lost. This confirms why eligibility must be applied before report selection. In the normal refresh fixture, durable ingestion of the eligible Out report recovered the zero forecast. Injecting a report persistence failure caused that same refresh to publish `assumes_playing` with unknown availability and an empty cached injury list. This establishes actual forecast impact on the supported live-only path. A clearing fixture reproduced the inverse error. At 20:00, a live-only 19:00 team submission declaring no injuries correctly cleared a durable 18:00 Out in the control. Caching an ineligible 21:00 Out before the same refresh instead produced `official_status_zero` with the old durable Out.

A temporary offline fixture cached an Out published at 18:00 UTC with an explicit observation time of 20:00. The 19:00 forecast returned `official_status_zero` and exposed the 20:00 observation in its availability metadata. An 18:30 observation was a valid zero-forecast control. The cached refresh filter checks publication but not the supplied observation timestamp. [Cached report eligibility](../fantasy_projections/service.py#L2133)

The offline refresh fixture also produced `official_status_zero` for the Denver player in LAL@DEN with a cached Out row tagged DEN, LAL, or unrelated BOS. Only the cached team tag varied, and each output retained that tag in availability. This confirms the cache fallback does not reconcile report team attribution before zero forecasting. [Cached report eligibility](../fantasy_projections/service.py#L2133)

## Verification

The focused weekly-odds and history suite ran 23 tests with no failures. The earlier full-run command is no longer live and its temporary log is absent after the session transition. Its result remains unverified. The prior merge's archived test result is a separate run.

A new full run was started using package-qualified unittest module names to preserve relative imports. Four errors also reproduced in isolated runs: C09's CLI/HTTP parity test, C15a's history HTTP/CLI parity test the real-history HTTP/CLI week-count test, and lead-calibration HTTP/CLI field test fail when the runner denies creation of a loopback HTTP socket, before any HTTP request or response assertion. These cases require loopback-capable verification. The package-qualified full run was still active at this checkpoint, so its final totals and any additional failures remain pending.

The saved main database was inspected with an immutable read-only connection after verifying its WAL was empty. Its SHA-256 was `f548e75e8bcf843764383670bcb01f878059915d5e4576bc40f0d13901cf01b3`. All 3,224 stored team-game rows had finite positive values for the six matchup inputs examined. The current game coverage and source observation tables both had zero rows. The archive findings above establish behavior on fixtures and do not establish affected rows in this saved database.

The [active roadmap](../plan/next-model-improvements.md#d31--verify-team-participation-before-certifying-official-finals) records acceptance criteria. No production source or main database rows were changed.
