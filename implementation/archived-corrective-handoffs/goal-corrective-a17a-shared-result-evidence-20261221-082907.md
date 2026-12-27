# A17a — Shared final-result and scoring-evidence classifier

- **Generated (UTC):** `2026-12-21T08:29:07Z` (`20261221-082907`)
- **Assignment:** corrective goal **A17a** in [`plan/corrective-audit/verified-final-and-scoring-evidence.md`](../../../../plan/corrective-audit/verified-final-and-scoring-evidence.md)
- **Track (only writable area):** `/home/aether/Documents/fantasy/fantasy-projections/fantasy_projections/subagent_work/fantasy-projections-track-goal-corrective-a17a-20261221-022627`
- **Baseline (read-only):** `/home/aether/Documents/fantasy/fantasy-projections/fantasy_projections/subagent_work/fantasy-projections-baseline-goal-corrective-20261221-022627` (`runStamp=20261221-022627`, frozen `2026-12-21T02:26:27.950870+00:00`)
- **Pinned Python:** `/home/aether/Documents/fantasy/fantasy-projections/fantasy_projections/.venv/bin/python` with `OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2 NUMEXPR_NUM_THREADS=2`
- **Unified patch against baseline:** `implementation/goal-corrective-a17a-patch-20261221-082907.diff` (6,218 lines, 233,403 bytes, SHA-256 `78055c09438dd3d9690f6390fcf3f48a91ca1efe58e229f4d8e9addd1c0c2fb4`)
- **Fixture generator:** `implementation/goal-corrective-a17a-fixture-generator-20261221-082907.py` (track-only; excluded from the unified patch)
- **Shared fixture publication:** `../fantasy-projections-goal-corrective-shared-20261221-022627/fixtures/a17a/` (`README.md`, `result_evidence_fixture.json`, `SHA256SUMS`)
- **Model activation:** none; no experimental model, scoring preference or production DB was changed or activated.

## 1. Outcome and deliverables

A17a publishes the shared result/status/scoring-evidence classifier contract in
`fantasy_projections/result_evidence.py`, wires the reusable source-status
mapping seam into `fantasy_projections/sources.py`, adds targeted/fixture tests
(`fantasy_projections/test_result_evidence.py`) and publishes the versioned
fixture. Consumer integration (`lock_in.py`, `scorecard.py`, `ml_features.py`,
`ml_replay.py`, evaluation/history/ML cohort builders, database regrade writes)
is intentionally left for **A17b** so this slice has a clean mergeable contract
and does not produce partial consumer behavior.

Changed/added files against baseline (4 files in the patch):

| File | Change |
| --- | --- |
| `fantasy_projections/result_evidence.py` | New 1,530-line shared classifier/config-dependency/status-mapping/observation/transition/summary/grade/threshold module |
| `fantasy_projections/sources.py` | Minimal additive use of `map_source_status` in `final_box_records`, `load_archive` (`player_game_logs`/`player_game_status` rows); preserves existing row status/stat values and adds provenance fields; rejects unrecognized official final-box `played` flags |
| `fantasy_projections/test_result_evidence.py` | New 23-test suite covering fixture validation, status/minute/count matrix, config dependencies, discipline, bonuses, posted totals, thresholds, transitions/retained-expired corrections, wrappers and ingestion seam |
| `fantasy_projections/fixtures/a17a/result_evidence_fixture.json` | New versioned fixture (`a17a-result-evidence-fixture-1`, classifier `result-evidence-1`): 4 scoring configs, 18 status mappings, 41 cases, 7 transitions, schema/dependency metadata |

Track-only `implementation/` content (excluded from the patch): this report,
the unified patch and the fixture generator.

## 2. Baseline reproduction (before) and A17a contract result (after)

Reproduction scripts ran against read-only baseline code and a temporary
sqlite DB, then the equivalent inputs through `result_evidence`:

| Input / call | Baseline behavior (reproduced) | A17a classifier result |
| --- | --- | --- |
| `lock_in._classify_appearance({"min":0,"status":"unrecognized"})` | returned `"dnp"` | `resultState=unknown_incomplete`, `gradeAvailability=pending_unknown_incomplete`, reason `UNRECOGNIZED_OR_UNKNOWN_STATUS`, legacy `unknown` |
| `_classify_appearance({"min":0,"status":""})` / missing status / `status="played"` without minutes | returned `"unknown"` (not enough to permit safe nonappearance grading) | `unknown_incomplete` / `pending_unknown_incomplete` (`MISSING_STATUS` or `MISSING_MINUTES_FOR_PLAYED_STATUS`) |
| `_classify_appearance({"status":"played","min":"bad"})` | returned `"unknown"` | `corrupt_contradictory` / `unavailable_corrupt_contradictory` (`INVALID_MINUTES`) |
| `scorecard._resolve_revision_outcome` for `p_unknown`, `p_blank`, `p_missing_min`, `p_bad_min` | all returned `status=excluded_nonappearance`, `reason=VERIFIED_NONAPPEARANCE` (invalid/missing minutes coerced to `0.0`) | unknown/invalid evidence is pending or corrupt, never excluded nonappearance; only documented DNP/inactive yields `verified_dnp` |
| `scorecard._resolve_revision_outcome` for `p_unverified_discipline` (`tf=1, ff=1, disciplineVerified=false`) | returned `status=ready`, `realized=25.1` (authoritative acceptance) | `resultState=verified_played`, `scoringStatus=provisional_unverified_discipline`, `gradeAvailability=provisional_summary_only`, `provisionalFpts=25.1`, `authoritativeFpts=null` |
| `ml_features.score_outcome`/`build_outcome_record` for unverified discipline | returned `score_outcome=25.1`, `playedVerified=true` | provisional only under nonzero `tf`/`ff`; authoritative under zero-discipline weights or verified discipline |
| `ml_features` for `p_dnp` / `p_unknown` | null score, status `dnp` / `unrecognized` | documented DNP excluded; unrecognized/blank stays unknown/pending |
| Scorecard invalid wrapper (`actual:null, invalid:true, knownFrom:...`) | `status=unavailable`, `reason=CORRECTION_FINAL_RESULT_CORRUPT` | `corrupt_contradictory` / `unavailable_corrupt_contradictory`, preserving `knownFrom`, wrapper `hash` and `date` |
| Valid verified discipline `tf=1, ff=1, disciplineVerified=true` | `ready` with `25.1` | `verified_played` / `verified_complete` / `authoritative` with `authoritativeFpts=25.1` |
| Unverified discipline with zero `tf`/`ff` weights | baseline did not distinguish required discipline; scored `25.1` under selected weights | under zero-discipline weights `verified_complete` / `authoritative`, `authoritativeFpts=26.6` (selected weighted value is `25.1` and remains provisional) |

The baseline JSON outputs (`repro_baseline.json`), new-contract outputs
(`repro_new.json`) and the probe DB were temporary validation artifacts under
`/tmp/opencode/a17a-*` and were removed after verification; all facts are
reproduced by the commands in section 10.

## 3. Classifier contract and schema

Module: `fantasy_projections.result_evidence` (`CLASSIFIER_VERSION =
"result-evidence-1"`).

### 3.1 Explicit states

**Result states (`RESULT_STATES`) and labels:** `verified_played` ("verified
played"), `verified_dnp` ("documented verified DNP/inactive"),
`unknown_incomplete` ("unknown/incomplete"), `corrupt_contradictory`
("corrupt/contradictory"), `missing_final` ("missing final").

- `verified_played` requires a recognized played status/flag, positive finite
  minutes, and valid integer count evidence for every required input. Missing
  counts are `unknown_incomplete`; invalid (negative/fractional/boolean/NaN/
  infinite/non-numeric) counts or minutes are `corrupt_contradictory`; played
  status with zero minutes is `corrupt_contradictory`
  (`PLAYED_STATUS_ZERO_MINUTES`).
- `verified_dnp` requires documented nonappearance status only; positive
  minutes contradicting DNP is `corrupt_contradictory`
  (`NONAPPEARANCE_STATUS_POSITIVE_MINUTES`). Missing minutes do not invalidate
  a documented DNP. DNP is excluded from scoring/grading, never scored zero.
- `unknown_incomplete` covers missing/blank/unrecognized statuses, missing
  minutes with played status, missing required counts, positive minutes with
  unrecognized status, and positive minutes with missing status; it is pending.
- `corrupt_contradictory` covers undecodeable/malformed stored bodies
  (`decodeError`, `rawBodyInvalid`, scorecard `invalid:true` wrappers),
  invalid/non-finite minutes or counts, contradictory played/DNP flags, and
  stored provenance conflicts.
- `missing_final` is a `None`/absent final record (pending), distinct from DNP.

**Scoring-evidence states (`SCORING_EVIDENCE_STATES`):** `verified_complete`,
`provisional_unverified_discipline`, `unavailable_incomplete`,
`unavailable_corrupt`, `not_applicable`, `not_evaluated`.

**Grade availability (`GRADE_AVAILABILITY_STATES`):** `authoritative`,
`provisional_summary_only`, `excluded_verified_nonappearance`,
`pending_unknown_incomplete`, `pending_missing_final`,
`unavailable_corrupt_contradictory`, `unavailable_scoring_evidence`.
**Grade statuses (`GRADE_STATUSES`):** `graded`, `provisional`, `excluded`,
`pending`, `unavailable`.

Only `verified_played` + `verified_complete` (with a finite authoritative
score) is authoritative. `verified_dnp` is
`excluded_verified_nonappearance`. Unknown/missing/corrupt states are
pending/unavailable and never excluded or scored.

### 3.2 Classification record shape

`classify_result(record=None, *, scoring_weights=None, source=None,
known_from=None, known_until=None, decode_error=None, raw_body_invalid=False,
missing_context=None, posted_total=None, posted_scoring_version=None,
posted_total_verified=None)` returns:

- `classifierVersion`, `resultState`, `appearance` (`status`,
  `verifiedPlayed`, `verifiedDnp`, `documentedNonappearance`, `minutes`,
  `minutesRaw`, `minutesEvidence`, `positiveMinutes`), `status` (full status
  mapping record), `source`, `sourceCanonical`, `originalStatus`;
- `observation` (`knownFrom`, `revisionKnownFrom`, `knownUntil`, `hash`,
  `recordHash`, `date`, `game`, `player`, `source`, `sourceCanonical`,
  `originalStatus`, `rawStatus`, `recordStatus`) and `observationRevision`;
- `countEvidence` (`presentFields`, `normalizedCounts`, `rawCounts`,
  `missingFields`, `invalidFields`, `requiredFields`);
- `scoring` (`status`, `reason`, `config`, `requiredInputs`, `missingInputs`,
  `invalidInputs`, `disciplineRequired`, `disciplineVerified`,
  `disciplineUnverified`, `provisionalFpts`, `computedFpts`,
  `authoritativeFpts`, `authoritativeFptsSource`, `postedTotalEvidence`,
  `formulaVersion`, `provisionalNote`);
- `grade` (`availability`, `status`, `authoritativeEligible`,
  `provisionalSummaryEligible`, `pending`, `excludedNonappearance`, `reason`,
  `reasons`);
- `reasons`, `evidenceKey` (substantive evidence fingerprint) and
  `evidenceFingerprint` (evidence key plus observation provenance:
  `knownFrom`/`knownUntil`/hash/recordHash). The wrapper hash wins as the
  observation hash while `recordHash` retains the inner body hash.

Accepted input shapes: raw appearance/box bodies, ML outcome records
(`gameId/playerId/targetDate/playedVerified/minutes/disciplineVerified/
revisionKnownFrom/boxScore/source`), scorecard result wrappers
(`{"actual", "invalid", "knownFrom", "hash", "date"}`), optional
`missing_context` for pending rows, and optional posted-total fields/keywords.
The classifier never mutates its input and never invents/replaces scores.

### 3.3 Scoring configuration dependency closure

Weights are deep-copied verbatim and never modified. `scoring_config_evidence(weights)`
returns `valid`, `errors`, `unsupportedNonzeroRules`, `weights`,
`normalizedWeights`, `scoringVersion = model.scoring_version(weights)`,
`weightedRules`, `weightedInputs`, `scorerInputs`, `requiredInputs`,
`disciplineRequired`, `disciplineWeights`, `disciplineRules`, `derivations`,
`bonuses`, `inputDependencies`.

- **Core scorer inputs** (`CORE_SCORER_INPUTS`):
  `pts, fgm, fga, ftm, fta, oreb, dreb, ast, stl, blk` — the released
  `model.events()`/`model.score()` indexes these unconditionally for every
  configuration, so any valid config requires them (no zero-fill).
- **Rule dependency closure:** `tpm->fg3m`, `to->tov`, `fgmi->fgm,fga`,
  `ftmi->ftm,fta`, `reb`/`trb`/`bonus_reb_20p->oreb,dreb`,
  `dd`/`td->pts,oreb,dreb,ast,stl,blk`, `bonus_pt_40p`/`bonus_pt_50p->pts`,
  `bonus_ast_15p->ast`, `min` when weighted; derived formula metadata is
  included (`reb=oreb+dreb`, `fgmi=fga-fgm`, `ftmi=fta-ftm`, DD/TD thresholds
  2/3 of `{pts,reb,ast,stl,blk} >= 10`, bonus thresholds 40/50 points,
  15 assists, 20 rebounds).
- **Selected real Sleeper configuration (verbatim from baseline DB input
  `sleeper:1411448359499075584:aetherxt` element [0]):**
  `ast=0.75, blk=1.5, bonus_ast_15p=3.0, bonus_pt_40p=2.5, bonus_pt_50p=5.0,
  bonus_reb_20p=3.0, dd=1.25, dreb=0.5, ff=-1.0, fga=0.15, fgmi=-0.2,
  oreb=0.7, pts=0.5, reb=0.0, stl=1.5, td=2.5, tf=-0.5, to=-0.5, tpm=0.4`.
  `scoringVersion=37f110a6426b573b`; `requiredInputs` =
  `['pts','fgm','fga','fg3m','ftm','fta','oreb','dreb','ast','stl','blk','tov','tf','ff']`;
  `weightedInputs` excludes `fgm/ftm/fta` but the core scorer still requires
  them; `disciplineRequired=true`, `disciplineWeights={tf:-0.5, ff:-1.0}`.
- **Zero-discipline comparison config** (`tf=0.0, ff=0.0`, all other weights
  unchanged; `scoringVersion=f1907f28a062d5b8`): `requiredInputs` removes
  `tf`/`ff`, so verified complete counts are authoritative without stored
  discipline fields or `disciplineVerified`. This config is a synthetic test
  variant only; the user's actual weights were never altered.
- **Discipline gating:** if `tf` or `ff` has a non-zero weight and
  `disciplineVerified is not True`, the box-line score is
  `provisional_unverified_discipline` (`DISCIPLINE_UNVERIFIED_REQUIRED`),
  `provisionalFpts=computed`, `authoritativeFpts=null`; zero-filled or nonzero
  unverified values are not assumed absent and cannot enter authoritative
  accuracy/beat/threshold grades. Missing `tf`/`ff` fields under weighted rules
  are `unknown_incomplete` (`missingInputs`), never zero-filled.
- **Invalid/unsupported config:** nonnumeric/NaN/infinite/bool weights make
  `valid=false` (`INVALID_SCORING_CONFIG`); nonzero rules unsupported by the
  released scorer yield `UNSUPPORTED_SCORING_RULES`; both produce
  `scoringStatus=unavailable_corrupt` and
  `gradeAvailability=unavailable_scoring_evidence` without changing weights.
  Missing weights produce `SCORING_CONFIG_MISSING` and the same grade
  unavailability.
- **Optional posted-total evidence:** `postedTotal`/`posted_total`,
  `postedScoringVersion`/`posted_scoring_version`,
  `postedTotalVerified`/`posted_total_verified` (or keyword args). A posted
  total becomes `authoritativeFpts` (`authoritativeFptsSource="posted_total"`)
  only when finite, verified, and its scoring version exactly matches the
  supplied config's `scoringVersion`; `computedFpts` always preserves the
  box-line `model.score` value and `postedTotalEvidence` retains
  `agreesWithComputed`, mismatch/invalid/unverified reasons and
  `authoritativeUsable`. Otherwise authoritative score falls back to
  `computed_box_line`. Missing/mismatching/unverified posted evidence is never
  invented or treated as authoritative. A matching verified posted total does
  not override unverified required discipline (remains provisional).

### 3.4 Provisional summaries vs authoritative grades

`provisional_summary(classification)` returns a separate
`recordType="provisional_historical_summary"`, `authoritative=false`,
`diagnosticOnly=true` record with `provisionalSummaryEligible`, `fpts`,
`computedFpts`, `authoritativeFpts` (null unless available), reason and full
provenance (`originalStatus`, `source`, `observation`, weights,
`scoringVersion`, `disciplineRequired`, `disciplineVerified`,
`requiredInputs`, posted evidence). `authoritative_grade(classification)`
returns `recordType="authoritative_grade_evidence"`, `available`/`authoritative`
true only for verified-played + verified-complete finite authoritative score,
along with status/availability, reason, observation revision/knownUntil,
original status, source and evidence fingerprint; it returns `fpts=null` for
provisional/pending/excluded/unavailable rows.

`evaluate_beat_threshold(classification, score_to_beat)` enforces strict
`FPTS > scoreToBeat` separately for provisional and authoritative values:
provisional beats are reported with `provisionalAvailable=true` but
`authoritativeAvailable=false` when evidence is provisional/incomplete; only
authoritative values set `authoritativeBeat`; ties are not beats (`>`, not
`>=`); non-finite/boolean thresholds raise `ValueError`.

### 3.5 Observation revision, correction transitions and append-only history

`classify_transition(previous, current)` compares two classifications without
mutating either and returns `transitionKind`, from/to result states and
scoring statuses, `from/toAuthoritativeEligible`,
`authoritativeEligibilityChanged`, `from/toAuthoritativeFpts`,
`evidenceChanged` (substantive `evidenceKey`), `observationRevisionChanged`
(`knownFrom`/`knownUntil`/hash), `requiresRegrade`, `invalidateAuthoritative`,
`appendOnlyHistoryRequired`, `direction`
(`upgrade`/`downgrade`/`change`/`provenance_only`/`unchanged`), and full
before/after observation/evidence fingerprints.

Covered transition kinds in fixture/tests: `unknown_to_played`
(unknown → played), `played_to_verified_dnp`, `verified_dnp_to_played`
(reverse), `played_to_unknown` (reverse), `unverified_discipline_to_verified`,
`verified_discipline_to_unverified` (reverse), and `played_evidence_corrected`
(late box-score/observation revision changes). Observation-only revision
changes that preserve substantive evidence produce
`direction="provenance_only"` while still requiring provenance refresh;
corrected evidence that changes an authoritative result requires regrade and
invalidation. Retained and expired scorecard-style wrapper paths agree on the
same final wrapper; if expired revisions also lose scoring settings the final
wrapper remains a required regrade but becomes
`unavailable_scoring_evidence` (`SCORING_CONFIG_MISSING`), preserving prior
append-only history. A17b owns persisting regrades/history and consumer
invalidation.

### 3.6 Source-status mapping seam (`map_source_status`)

`map_source_status(raw_status=None, *, source=None, played=None,
in_box_score=None, reason=None)` returns `rawStatus`, `originalStatus`,
`rawSource`, `source`, `canonicalStatus` (`played`/`dnp`/`unknown`),
`documented`, `documentedNonappearance`, `mappingRule`, `reason`,
`playedFlag`, `playedFlagNormalized`, `inBoxScore`,
`inBoxScoreNormalized`.

- Played requires a recognized played status/flag (`played`, final-box
  `played=1`/raw `"1"`, status-table `played=true` with box inclusion not
  false, `player_game_logs` `"played"`).
- Verified DNP requires a recognized documented nonappearance token:
  `dnp, dnd, inactive, nwt, out, did_not_play, did_not_dress, didnotplay,
  not_with_team, not_playing, notplaying` (case/whitespace/punctuation
  normalized, including prefix forms such as `DNP - Coach's Decision`), and
  final-box `played=0`/raw `"0"`. For `player_game_status` table rows,
  `played=false` requires `in_box_score=True` for documented DNP; a status
  table DNP without box inclusion is not documented and maps to `unknown`.
- Blank/missing/unrecognized statuses always map to `unknown` with
  `documented=false`, even if `played=false`; no row absence or incomplete
  payload is treated as nonappearance. Original raw status/source/reason and
  flags are preserved in every mapping result.

`sources.py` now routes final-box status normalization, archive game-log
"played" provenance and status-table DNP rows through this seam. Existing
recognized row values/status tokens are preserved and gain provenance keys
(`statusSource`, `statusRaw`, `statusDocumented`, `statusCanonical`, plus
`statusPlayedFlag`/`statusInBoxScore` for status-table rows). Official final
box payloads with an unrecognized `played` flag now raise `ValueError` rather
than silently coercing a status.

## 4. Coverage on the restored baseline DB

Probe executed on a byte-identical restored copy of the baseline DB
(`sha256=28b9d07a1a2c5fe6a1c858c5ba2374b116fd650cbea5a48286b108bc3926a1c7`,
77,225,984 bytes) using the A17a track classifier; the temporary copy was then
removed. This is coverage/eligibility accounting only; no row was modified and
no previous unverified row was declared erroneous.

### 4.1 Database facts

| Fact | Count |
| --- | ---: |
| `appearances` | 42,546 |
| `appearance_revisions` | 70,010 |
| `appearance_coverage` (joined to current rows) | 42,546 / 42,546 |
| `team_games` | 3,224 |
| Distinct games in appearances / team_games | 1,612 / 1,612 |
| Team-game games without appearance rows | 0 |
| `schedule_revisions` | 0 |
| `scorecard_records`, `scorecard_distribution_evidence`, `scorecard_grade_audit`, `scorecard_inputs`, `scorecard_grid_evidence`, `scorecard_thresholds` | 0 each |
| `lock_in_decisions`, `lock_in_decision_results` | 0 each |

Current status distribution: `played=35,084`, `dnp=5,933`, `dnd=1,080`,
`inactive=365`, `nwt=84` (documented nonappearance total 7,462); missing or
unknown status rows = 0. Positive minutes = 35,084; zero minutes = 7,462;
invalid minutes = 0.

### 4.2 Current appearances (selected real Sleeper weights `37f110a6426b573b`)

| Classification | Rows | Share |
| --- | ---: | ---: |
| Processed appearances | 42,546 | 100% |
| `verified_played` | 35,084 | 82.46% of all; 100% of played |
| `verified_dnp` (excluded nonappearance) | 7,462 | 17.54% of all |
| `authoritative` grade eligibility | 21,628 | 50.83% of all; 61.65% of played |
| `provisional_summary_only` (`DISCIPLINE_UNVERIFIED_REQUIRED`) | 13,456 | 31.63% of all; 38.35% of played |
| `unknown_incomplete` / `corrupt_contradictory` / `missing_final` | 0 / 0 / 0 | 0% |
| `disciplineVerified=true` among played | 21,628 | 61.65% of played |
| `disciplineVerified=false` among played | 13,456 | 38.35% of played |
| unverified played with nonzero `tf` or `ff` | 819 | — |
| unverified played with zero `tf`/`ff` | 12,637 | — |
| unverified played missing verification flag | 0 | — |

Distribution of unverified nonzero discipline rows (`(tf,ff)`):
`(0,1)=115`, `(1,0)=661`, `(1,1)=23`, `(2,0)=19`, `(2,1)=1` (819 total).
The 819 rows with nonzero counts are a grading-confidence concern; they were
not established as errors against posted Sleeper totals and must not be
asserted as such. Unverified zero-filled rows (12,637) are also provisional
under the selected nonzero discipline weights.

### 4.3 Zero-discipline configuration (`tf=0, ff=0`, same other weights; `f1907f28a062d5b8`)

| Classification | Rows | Share |
| --- | ---: | ---: |
| `authoritative` grade eligibility | 35,084 | 82.46% of all; 100% of verified played |
| `provisional_summary_only` | 0 | 0% |
| `verified_dnp` / excluded | 7,462 | 17.54% |
| unknown/corrupt/missing | 0 | 0% |

The 13,456 current rows whose `disciplineVerified` is false become complete
and authoritative only under a configuration where `tf`/`ff` weights are zero;
the selected real league configuration requires them to remain provisional.

### 4.4 History revisions and scorecard/Lock-In/ML coverage

- `appearance_revisions`: 70,010 rows across 35,084 played appearances
  (34,926 appearances have 2 revisions, 158 have 1; all 34,926 consecutive
  revision pairs are body changes with status `played->played`; current DNP
  rows have no revision rows). With selected weights: 43,121 authoritative
  (61.59%), 26,889 provisional (38.41%; 1,636 have nonzero unverified
  `tf`/`ff`, distribution `(0,0)=25,253`, `(0,1)=230`, `(1,0)=1,320`,
  `(1,1)=46`, `(2,0)=38`, `(2,1)=2`). With zero discipline weights: all 70,010
  revisions are authoritative.
- **Scorecard:** zero stored records/distribution evidence/audit/inputs/
  thresholds in the baseline DB, so there are no persisted scorecard
  forecasts/grades to regrade. For any forecast graded against the current
  appearance rows under the shared classifier, expected coverage is 21,628
  authoritative, 13,456 provisional-only, 7,462 excluded under selected
  weights; 35,084 authoritative / 7,462 excluded under zero discipline.
- **Lock-In:** zero decisions/results in the baseline DB; no stored decision
  outcome is currently gradeable. Future/imported decisions follow the same
  per-appearance eligibility and strict `>` rule.
- **ML:** no persistent ML outcome table exists in the DB. Rebuilding outcome
  records from current appearances produces 35,084 played labels (21,628
  authoritative / 13,456 provisional under selected weights; 35,084
  authoritative under zero discipline) and 7,462 excluded DNP rows (no score
  invented). Current rows lack `revisionKnownFrom`; existing baseline ML
  outcome builder behavior remains untouched until A17b/A01b integration.
- **Provenance completeness:** 34,926 played rows include both `quarter` and
  `periodCounts`; 158 played rows lack both. Baseline archive inputs retain
  only compact metadata: `archive:2026` has 32,167 rows through 2026-04-12
  (26,648 quarter rows, 2,460 team rows); `archive:2027` has 10,379 rows
  through 2026-12-15 (8,278 quarter rows, 764 team rows). `team_games` has no
  stored status field (all 3,224 null). No raw archive tables,
  `player_game_status` table, posted-total fields in appearances or discipline
  source table are retained locally; only `disciplineVerified` appears in
  played appearance bodies. Missing source evidence stays explicitly unknown
  pending A14a ingestion/source reconciliation; no posted totals were assumed
  or invented.

## 5. Tests and verification

### Targeted tests (passed)

Command:

```sh
cd <A17a track>
OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2 NUMEXPR_NUM_THREADS=2 \
  /home/aether/Documents/fantasy/fantasy-projections/fantasy_projections/.venv/bin/python \
  -m unittest fantasy_projections.test_result_evidence -v
```

Result: **Ran 23 tests in 0.021s — OK**. Test coverage includes:
fixture metadata/validation and all expected cases/mappings/transitions;
source mapping unknown/blank/unrecognized never DNP; unrecognized zero-minute
baseline bug; full unknown status/minutes matrix; documented DNP without
minutes; missing/corrupt/contradictory evidence; complete valid count
requirements (missing vs invalid vs None); config deep-copy/dependency closure;
invalid/unsupported configs; unverified discipline provisional/never
authoritative; zero-discipline weights complete; bonus/DD/TD/minute-weighted
`model.score` parity; posted total verified/matching/mismatch/unverified/
unverified-discipline behavior; provisional summary vs authoritative grade;
late corrections/observation revisions; retained and expired scorecard-style
paths; scorecard/ML wrapper shapes; final-box ingestion seam and rejection of
unrecognized played flag; legacy appearance-status compatibility.

### Full suite

Command (18 modules listed explicitly because `fantasy_projections` has no
`__init__.py`):

```sh
cd <A17a track>
OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2 NUMEXPR_NUM_THREADS=2 \
  /home/aether/Documents/fantasy/fantasy-projections/fantasy_projections/.venv/bin/python \
  -m unittest fantasy_projections.test_advanced_stats \
  fantasy_projections.test_form fantasy_projections.test_form_replay \
  fantasy_projections.test_lead_calibration fantasy_projections.test_ml_components \
  fantasy_projections.test_ml_components_real fantasy_projections.test_ml_counts \
  fantasy_projections.test_ml_direct fantasy_projections.test_ml_ensemble \
  fantasy_projections.test_ml_features fantasy_projections.test_ml_forest \
  fantasy_projections.test_ml_minutes fantasy_projections.test_ml_replay \
  fantasy_projections.test_ml_shooting fantasy_projections.test_projections \
  fantasy_projections.test_replay_origin fantasy_projections.test_result_evidence \
  fantasy_projections.test_thresholds
```

Track result: **Ran 490 tests in 39.515s — 487 passed, 1 failure + 1 error**
(both pre-existing and unrelated to A17a):

1. `test_form_replay.ReplayRunnerTest.test_run_replay_short_circuits_unavailable_holdout_without_fitting`
   — `report["predeclaration"]["sha256Matches"]` is false because
   `implementation/part-1-task-1-predeclaration-20261219-180746.md` is absent
   in track/baseline.
2. `test_ml_components_real.RealComponentsIntegrationTests.setUpClass` —
   `FileNotFoundError` for copied Part II fitted head artifacts under
   `implementation/artifacts/part2/...` absent in track/baseline.

Baseline full suite (same command without `test_result_evidence`, `-B`):
**Ran 467 tests in 48.823s — identical 1 failure + 1 error**, with the same
tracebacks/assertions. Targeted baseline rerun of those two tests produced the
same failures (`/tmp/opencode/a17a-build/baseline-2tests.log` before cleanup).

### Compile, patch apply, integrity

- `py_compile` on `result_evidence.py`, `sources.py`, `test_result_evidence.py`
  passed in both track and applied copy (`PY_COMPILE_OK`,
  `APPLIED_PY_COMPILE_OK`).
- Patch check: copied baseline `fantasy_projections` to writable
  `/tmp/opencode/a17a-apply-check`, `patch -p1 --dry-run` and `patch -p1` both
  returned 0; all 4 files applied cleanly; applied tree was byte-identical to
  track (`diff -rq` excluding `__pycache__` returned 0); 23 targeted tests
  passed in the applied copy.
- Baseline DB unchanged: SHA-256
  `28b9d07a1a2c5fe6a1c858c5ba2374b116fd650cbea5a48286b108bc3926a1c7`,
  77,225,984 bytes, matching `BASELINE.json.baselineDbSha256`.
- Main DB unchanged: SHA-256
  `9db32d971b175486f56f3b6ee711ff2df8b60e0a9b5e7d18ce0d271f95474a03`,
  77,225,984 bytes, matching `BASELINE.json.mainDbRawSha256`.
- No files outside the track and shared `fixtures/a17a/` publication were
  written; baseline/plan/main remained read-only.

## 6. Shared fixture publication

Published to
`/home/aether/Documents/fantasy/fantasy-projections/fantasy_projections/subagent_work/fantasy-projections-goal-corrective-shared-20261221-022627/fixtures/a17a/`:

| File | SHA-256 | Notes |
| --- | --- | --- |
| `result_evidence_fixture.json` | `801bbc3a436fbf4cf5cc6e98925dd401c305d6ac1a5125261d4ba9d0d710ae03` | 105,987 bytes; 4 configs, 18 source mappings, 41 cases, 7 transitions; `syntheticOnly=true`, `notRealEvidence=true`, `syntheticRecordsOnly=true` |
| `README.md` | `d7af82c78492f4cda12d4273db8d8239faa7a695630997206feb99cdd520a7ce` | Contract summary, synthetic warning, A14a/A17b/A01b handoffs, validation instructions |
| `SHA256SUMS` | — | Lists SHA-256 of `README.md` and `result_evidence_fixture.json`; `sha256sum -c SHA256SUMS` returns both `OK` |

Track fixture has the same SHA-256
`801bbc3a436fbf4cf5cc6e98925dd401c305d6ac1a5125261d4ba9d0d710ae03`; the
durable generator regenerates it deterministically (41 cases, 7 transitions,
18 mappings, 4 configs) and `validate_fixture` passes. All fixture records are
synthetic test records; only the selected league scoring weights are copied
verbatim from baseline Sleeper configuration metadata. The fixture must never
be imported into a production/real evidence DB or counted as real evidence.

## 7. Constraints and invariants preserved

- No user scoring preference changed; selected weights remain exactly as
  obtained from Sleeper; no penalties assumed absent or zero-filled; no
  invented posted totals/scores.
- Normal defaults untouched: official Doubtful/Out zero forecasts, strict
  Lock-In `FPTS >`, Sleeper bonuses/DD/TD, refresh-on-request (no automatic
  refresh), pruning off, raw PBP temp-only. Existing 487 passing tests
  continue to pass.
- No model activated, no experimental candidate promoted, no main/baseline
  merge, no production DB write, no main/shared/plan edits outside the
  published shared fixture directory.
- Source/status and observation revision preserved, append-only correction
  semantics described through `classify_transition` for A17b; raw PBP/archive
  provenance left intact; additive status/box fields do not replace period
  features.

## 8. Handoffs

### A17b — scorecard, evaluation and grade consumers (primary next owner)

- Import `result_evidence` in `scorecard.py`, `lock_in.py`, `ml_features.py`,
  `ml_replay.py` and evaluation/history consumers; stop using
  `lock_in._classify_appearance`/scorecard `min <= 0` coercion as the source
  of truth. Map each consumer to the shared classification:
  - replace `_classify_appearance` DNP inference with
    `map_source_status` + `classify_result`; unknown/invalid status/minutes
    must be pending/unavailable, never DNP;
  - replace scorecard `final.get("min", 0) <= 0 -> excluded_nonappearance`
    with `classify_result(final_wrapper, scoring_weights=revision.
    get("scoringWeights")).resultState`; use `verified_dnp` only for
    documented nonappearance; use `authoritative_grade` only for authoritative
    realized/accuracy/threshold grading; keep `provisional_summary`/
    `provisionalFpts` clearly labeled and excluded from authoritative metrics;
  - apply shared status/score availability in `ml_features.score_outcome`,
    `build_outcome_record`, all fit/replay cohort builders and comparison
    package validation; default training/replay labels exclude DNP/unknown/
    corrupt/missing and unverified-required-discipline rows; report
    authoritative/provisional/excluded counts for selected and zero-discipline
    configurations separately;
  - preserve strict `FPTS > threshold` (use `evaluate_beat_threshold`; ties do
    not beat);
  - on corrected evidence/observation revisions, honor `requiresRegrade`,
    `invalidateAuthoritative`, `appendOnlyHistoryRequired` and `direction`;
    persist append-only history, regrade current metrics only when corrected
    evidence is valid and needed per-draw/per-outcome evidence is retained
    (or explicitly mark correction unavailable while preserving prior
    auditable grade for expired inputs), and never rewrite prior results.
  - surface the same outcome evidence state in normal scorecard, evaluation,
    Lock-In finalization and history display; add consumer/coverage
    regression tests and compare coverage changes without asserting prior
    unverified rows were all erroneous.
- Coordinate A15 (history denominator/window), A18b (as-of finalization),
  A01b (label/split revisions), A16b (line integrity/retention) and A13c.

### A14a — final coverage/catch-up ingestion

- Route every provider/archive status through
  `result_evidence.map_source_status`; persist original raw status/source and
  canonical/documentation fields (`statusRaw`, `statusSource`,
  `statusCanonical`, `statusDocumented`, plus box-inclusion/played flags where
  applicable). Do not infer DNP from an absent player row or incomplete
  payload; `player_game_status` DNP requires documented token plus
  `in_box_score=True`.
- Preserve existing richer period/closing/archive features when reconciling
  with a box-only source; only invalidate/rebuild features contradicted by
  authoritative totals.
- Store verified provider observation revisions (`knownFrom`/`knownUntil`),
  official final identity/status, complete player coverage and, only when
  actually available, posted totals with their exact `scoringVersion` and
  verification provenance; otherwise keep fields explicitly unknown. Use
  `classify_result` to decide pending/corrupt/nonappearance before writing.
- Publish/consume fixture contract; no fake finals or source fields.

### A01b — revision-aware dataset and split builder

- Use classifier `observationRevision`/`observation.knownFrom`/
  `observation.knownUntil`, `source`, `originalStatus` and
  `evidenceFingerprint` for training-label vs pregame feature vs grading
  revisions; do not collapse missing `revisionKnownFrom` to latest rows.
- Default verified-played training/replay cohorts include only
  `verified_played` outcomes; exclude DNP/unknown/corrupt/missing and
  unverified-required-discipline rows from authoritative labels/holdout
  measures. Retain provisional rows only in explicitly tagged diagnostic
  cohorts using `provisional_summary`/coverage counts.
- Preserve latest verified grading final separately from training-label
  revision, outcome/lead weights, fold membership and source-time provenance;
  coordinate A17b/A12/A13/A16/A01a/A01c for the shared case/outcome key.

### Other peer notes

- **A13a/A16a/A16b:** validate scoring inputs/line evidence through
  `scoring_config_evidence`/`classify_result`; the shared published fixture is
  the interim contract. A13a/A16a fixtures/manifests were not present in the
  shared directory at publication time (only `a18a/` was present); implement
  against this fixture until those handoffs land.
- **A15:** use the same result state and authoritative/provisional/excluded
  split in history denominators/summaries; pending/corrupt cannot be treated
  as nonappearance.
- **A18b:** as-of finalization must preserve original status/source and
  observation revision and map corrections through `classify_transition`
  without rewriting prior decisions/results.

## 9. Limitations, blockers and explicit unknown states

- No blocking dependency failure: A13a/A16a shared fixture manifests are
  absent, so A17a implemented and published against the baseline spec and
  fixture contract; consumers should consume this fixture until those arrive.
- Baseline DB retains no raw source tables/status table/posted totals or
  discipline source evidence; 13,456 selected-weight played rows with
  `disciplineVerified=false` (819 with nonzero `tf`/`ff`) remain provisional,
  not declared wrong; source reconciliation and any real posted totals are
  pending A14a ingestion.
- Scorecard/Lock-In tables are empty in the baseline DB; no real stored
  historical grades/decisions were regraded by this slice. No persistent ML
  outcome table exists; ML coverage counts are prospective accounting over
  current appearance rows.
- 158 of 35,084 played rows lack `quarter`/`periodCounts` provenance
  (34,926 have both); archive inputs are compact metadata only.
- Consumer behavior remains baseline until A17b integrates; full-suite
  failures are pre-existing missing harness artifacts/declaration file,
  reproduced identically in baseline.
- No model activation or release-gate judgment was made; reviewer-run
  real-data comparisons remain outside this slice.

## 10. Reproducible commands and apply instructions

```sh
# Track root
cd /home/aether/Documents/fantasy/fantasy-projections/fantasy_projections/subagent_work/fantasy-projections-track-goal-corrective-a17a-20261221-022627
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2 NUMEXPR_NUM_THREADS=2
PY=/home/aether/Documents/fantasy/fantasy-projections/fantasy_projections/.venv/bin/python

# Regenerate fixture deterministically (writes track fixture only)
$PY implementation/goal-corrective-a17a-fixture-generator-20261221-082907.py

# Targeted tests
$PY -m unittest fantasy_projections.test_result_evidence -v

# Compile check
$PY -m py_compile fantasy_projections/result_evidence.py \
  fantasy_projections/sources.py fantasy_projections/test_result_evidence.py

# Full suite (same module list as section 5; expect 490 run, 487 pass,
# 2 pre-existing failures identical to baseline)
$PY -m unittest fantasy_projections.test_advanced_stats \
  fantasy_projections.test_form fantasy_projections.test_form_replay \
  fantasy_projections.test_lead_calibration fantasy_projections.test_ml_components \
  fantasy_projections.test_ml_components_real fantasy_projections.test_ml_counts \
  fantasy_projections.test_ml_direct fantasy_projections.test_ml_ensemble \
  fantasy_projections.test_ml_features fantasy_projections.test_ml_forest \
  fantasy_projections.test_ml_minutes fantasy_projections.test_ml_replay \
  fantasy_projections.test_ml_shooting fantasy_projections.test_projections \
  fantasy_projections.test_replay_origin fantasy_projections.test_result_evidence \
  fantasy_projections.test_thresholds

# Fixture integrity from shared publication
cd /home/aether/Documents/fantasy/fantasy-projections/fantasy_projections/subagent_work/fantasy-projections-goal-corrective-shared-20261221-022627/fixtures/a17a
sha256sum -c SHA256SUMS
```

Apply the unified patch to a baseline copy (or merge path):

```sh
cd <baseline-or-integration-root>
patch -p1 < <A17a-track>/implementation/goal-corrective-a17a-patch-20261221-082907.diff
```

The patch contains only the 4 changed/added `fantasy_projections/` files
listed in section 1; it excludes `implementation/`, `data/`, `__pycache__/`,
artifacts and baseline harness metadata (`BASELINE.json`,
`MANIFEST.sha256`, `BASELINE_PATH.txt`). The shared fixture files and track
implementation report/generator are published separately and are not part of
the source patch.
