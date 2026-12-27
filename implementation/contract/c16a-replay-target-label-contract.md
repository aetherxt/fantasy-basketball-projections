# C16a — Shared verified replay target-label adapter and frozen pregame sets

Assignment: **C16a** (second post-merge corrective goal), run stamp
`20261223-180348`. Contract version: `c16-replay-target-label-1`.
Machine-readable companion: `contract/c16a-replay-target-label-contract.json`.
Local fixture: `fixtures/c16a/c16a_form_weekly_replay_fixture.json`.

## Scope and classification

Canonical module: `fantasy_projections/replay_targets.py`.  It is the shared
actual replay outcome/label adapter consumed by C16a (`form_replay.py`,
`weekly_validation.py`, `game_sets._weekly_grade_one`), C16b
(`role_validation.py`, `thin_history.py`, `short_game.py`) and C16c
(`absence_pilot.py`, `advanced_validation.py`, related scoring consumers).
It delegates evidence semantics to A17a/A17b (`result_evidence` /
`grading_evidence`), final completion to C09
(`final_resolution.completion_check_at` / `resolve_grading_evidence_at`) with
a B02 fallback, and target revisions to A13a
(`final_resolution.resolve_appearance_at`).

All fixtures are **synthetic contract-only** and explicitly marked
`syntheticOnly=true`, `contractFixtureOnly=true`, `diagnosticOnly=true`,
`notRealEvidence=true`, `evidenceKind="contract_fixture"`.  They never count
as real coverage, OOF folds, release gates or activation.  No scoring,
default, candidate activation, Lock-In rule (`FPTS > scoreToBeat`), Sleeper
bonus, official Out/Doubtful zero, refresh/pruning or raw-PBP behavior is
changed.  Baseline DB SHA-256 used for verification:
`0b3f8b7a8205bc03312904da81fcfafc675606450a8d447ca5ff39330f621987`.

## Public API

### Cutoff and completion helpers

- `normalize_grade_cutoff(value, *, default=None)` — exact UTC timestamps are
  authoritative cutoffs (`authoritativeCutoff=true`, inclusive equality);
  date-only values are conservative end-of-day inclusive boundaries with
  `dateOnly=true`, `authoritativeCutoff=false` and
  `LEGACY_DATE_ONLY_GRADE_CUTOFF`; unspecified cutoff is non-authoritative.
- `resolve_target_label(*, db=None, source_row=None, game_id=None,
  player_id=None, target_date=None, prediction_origin=None,
  grade_cutoff=None, scoring_weights=None, scoring_version=None,
  model_version=None, case_id=None, requested_game_id=None,
  resolved_game_id=None, row_known_from=None, row_known_until=None,
  availability=None, completion=None, completion_check=None,
  completion_lookup=None, appearance_resolver=None, source=None,
  fixture_markers=None, evidence_kind=None, opportunity=None,
  schedule_resolution=None)` -> label record.
  - DB path resolves the final appearance revision visible at the exact
    cutoff (never current/future bytes), calls C09
    `resolve_grading_evidence_at` when present (otherwise composes
    `resolve_appearance_at` + normalized completion + shared classifier),
    and classifies with `grading_evidence.classify(..., scoring_weights=...)`.
  - In-memory row path requires observed availability metadata
    (`_known_from`/`known_from`/`knownFrom` or explicit `row_known_from` /
    `availability`) for an authoritative label; blank availability is
    `legacy_diagnostic`; a known time after the cutoff is
    `unavailable`/`future_after_grade_cutoff`; expired/future/corrupt flags
    are honoured.
  - Provisional (unverified required `tf`/`ff` discipline under nonzero
    discipline weights) returns `provisional` with `provisionalFpts` and
    `diagnosticValue`; `labelValue` is null.  Zero discipline weights do not
    require discipline evidence.  Verified matching posted totals remain
    supported by the shared classifier.
  - Verified DNP returns `excluded_nonappearance` (never zero-scored).
    Missing/unknown/incomplete or C09 completion-blocked labels return
    `pending`; corrupt/future/expired/unavailable-scoring return
    `unavailable`.
- `TargetLabelResolver(db, *, scoring_weights, grade_cutoff=None,
  scoring_version=None, model_version=None, appearance_resolver=None,
  source="appearance", fixture_markers=None)` — reusable resolver with one
  A13a revision load, completion fast path for empty coverage tables, and
  `.label(...)` / callable lookup.  `label_lookup_from_rows(rows, ...)`
  provides the same interface for in-memory fixtures.
- `default_grade_cutoff(db, schedule=None, *, explicit=None)` — deterministic
  declared cutoff source: explicit > newest snapshot issued > newest observed
  appearance/revision availability > schedule known-from > execution clock.
  Replay reports record `gradeCutoff`, `gradeCutoffSemantics`,
  `gradeCutoffAuthoritative` and `gradeCutoffSource`.
- `score_row_authoritative(row, weights)` — returns authoritative FPTS or
  null; rejects provisional, DNP, pending/incomplete, corrupt and
  non-authoritative rows.  `score_row_diagnostic` / `resolve_target_label`
  retain labelled diagnostic values.

### Label record fields

Core: `labelContractVersion`, `schemaVersion`, `caseId`, `gameId`,
`requestedGameId`, `playerId`, `targetDate`, `predictionOrigin`,
`scoringVersion`, `scoringWeights`, `scoringWeightsSha256`, `modelVersion`,
`gradeCutoff*` (aliases `fitInformationCutoff*`), `labelAvailableAt`,
`outcomeKnownAt`, `labelKnownUntil`, `labelRevisionId`,
`labelRevisionHash`, `labelRevisionSource`, `labelStatus`,
`labelEligibility`, `labelAuthority`, `authoritative`, `diagnosticOnly`,
`provisional`, `pending`, `excludedNonappearance`, `authoritativeFpts`,
`provisionalFpts`, `computedFpts`, `labelValue`, `diagnosticValue`,
`resultState`, `gradeAvailability`, `gradeStatus`,
`scoringEvidenceStatus`, `scoringReason`, `reason`, `reasons`,
`evidenceKey`, `evidenceFingerprint`, `evidence`, `boxCountEvidence`,
`perStat`, `minutes`, `minutesEvidence`, `verifiedPlayed`, `verifiedDnp`,
`disciplineRequired`, `disciplineVerified`, `requiredInputs`,
`missingInputs`, `invalidInputs`, `postedTotalEvidence`, `completionCheck`,
`verifiedCompletion`, `revisionResolution`, `appearance`, `mismatch`,
`approximationLabels`, `outcomeId`, `outcomeKey`, `outcomeIdentity`,
`evidenceKind`, `fixtureMarker`, `opportunitySource`,
`opportunityFixedPregame`, `opportunityAuthoritative`,
`opportunityDiagnosticOnly`, `opportunityApproximationLabels`, and (internal
caller convenience) `record` (selected body; stripped by `compact_label`).

`labelStatus` values:

| status | meaning / authority |
| --- | --- |
| `authoritative` | verified played + complete scoring + recorded availability at an exact cutoff + eligible completion + non-fixture; only status allowed in authoritative FPTS gates/metrics. |
| `provisional` | verified played but required discipline unverified; diagnostic only, `provisionalFpts`/`diagnosticValue` retained, no label value. |
| `legacy_diagnostic` | complete scoring but blank/date-only availability, non-exact cutoff, or fixture-marked input (`labelEligibility=fixture_diagnostic_only`); value retained as diagnostic only. |
| `pending` | missing final, pending completion, unknown/incomplete evidence; never zero. |
| `excluded_nonappearance` | documented DNP/inactive; never scored as zero. |
| `unavailable` | future-after-cutoff, expired revision, corrupt/contradictory, completion unavailable or scoring evidence unavailable. |

`perStat` exposes validated count/minute targets with `countsValid`,
`invalidFields`, `missingRequiredFields` and per-stat values so C16c may use
independently verified stat targets without promoting full fantasy scoring.

`outcomeIdentity` keys: `caseId`, `gameId`, `playerId`, `targetDate`,
`scoringVersion`, `revisionId`, `revisionHash`, `evidenceKey`, `resultState`;
`outcomeId = "out:" + sha256(canonical JSON)[:24]`.

### Partitioning / diagnostics / opportunities

- `partition_labels(labels)` -> buckets/counts for all statuses plus
  `authoritative`, `diagnostic` (provisional+legacy), `provisional`,
  `legacyDiagnostic`, `pending`, `excludedNonappearance`, `unavailable`.
- `summarize_labels(labels)` -> JSON-safe counts/eligibility/reason counts,
  authoritative case IDs, diagnostic counts and labelled value summaries
  (`diagnosticValues`, `provisionalValues`, `legacyDiagnosticValues` with
  count/min/max/mean/sampleValues).
- `compact_label(label)` -> report-safe subset (no raw body/evidence blobs).
- `make_opportunity(...)` -> versioned fixed pregame opportunity:
  `opportunityContractVersion`, `opportunityId`, `caseId`, `scope`
  (`player_game`/`weekly_event`), league/season, player/team/opponent/home/
  away, `gameId`/`gameIds`, `requestedGameIds`, `eligibleGameIds`, week,
  `targetDate`, `predictionOrigin`/`issueTime`, `tipoff`,
  `opportunitySource`, `opportunityEvidence`, `fixedPregame`,
  `authoritative`, `diagnosticOnly`, `approximationLabels`,
  `scheduleVerified`, `scheduleKnownAfterOrigin`, `teamSource`,
  `teamKnownFrom`, `fixtureMarker`.  Fixture markers force
  `authoritative=false`, `diagnosticOnly=true` and explicit fixture fields.

Case IDs are canonical and outcome-independent: player-game
`pg:<player>:<game>:<date>:<issue>:<scoringVersion>`, weekly
`replay_origin.case_id(origin, weekStart, player, firstScheduledGameId)`.
Forecast arms are computed for every eligible scheduled opportunity
conditional on playing *before* outcome attachment; removing/changing a final
keeps opportunity membership, requested/eligible game sets, case IDs and
forecast draws/hashes fixed while outcome attachment/disposition changes.
Missing/pending/DNP/provisional/unavailable outcomes are separate diagnostic
records.  Schedule membership/grouping must be origin-known and verified
(`resolution.strictPointInTime=true` or parseable `knownFrom <= issue` in
synthetic schedules); otherwise opportunities/cases are diagnostic-only.

## Consumer handoff

- **C16a form/weekly:** `form_replay.py` and `weekly_validation.py` use the
  adapter for frozen thresholds, game/weekly target labels, CRPS/Brier/
  coverage/bootstrap, sample/minimum counts, holdout readiness, manifest and
  diagnostic summaries.  Form `build_game_cases`/`build_weekly_cases` and
  weekly `_candidate_cases`/`_evaluate_case`/`replay` build week/day
  opportunities first and attach labels at the declared exact cutoff.
  Authoritative gate metrics only include authoritative labels in
  origin-known verified-membership non-fixture opportunities; remaining
  cohorts are reported under labelled diagnostic/conditional retrospective
  actual-played summaries that cannot count toward genuine prospective
  Lock-In gates or future decision coverage.  Use C04 paired saved events for
  actual prospective validation.
- **C16b / C16c:** import `replay_targets` and consume
  `resolve_target_label`/`TargetLabelResolver` (or `label_lookup_from_rows`),
  `partition_labels`/`summarize_labels`, `compact_label`,
  `score_row_authoritative`, and `make_opportunity`.  Do not re-score raw
  rows or duplicate label authority; use `perStat`/`boxCountEvidence` for
  independently verified stat/minutes targets and keep provisional/legacy/
  pending/DNP/unavailable cohorts separate.  Pass the exact grading/fit
  cutoff, league scoring weights, revision/completion hooks and fixture
  markers.
- **C09:** DB path prefers `resolve_grading_evidence_at` /
  `completion_check_at` when merged; fallback uses
  `final_completion_at` with conservative legacy-absent handling.  Preserve
  exact final/state/coverage revisions and mismatch/blocking reasons.
- **C10a/C10b:** adapter label statuses/eligibility/revision/cutoff fields
  mirror the C10a target-label contract; C10b fixed pregame opportunities
  plug into `opportunity`/`make_opportunity`.  C11/C12/C13/C14/C25 consume
  the same label/revision/availability authority.
- **C02:** fixture-marked schedules/origins/rows/labels are forced
  non-authoritative diagnostic (`fixtureMarker`, `evidenceKind`,
  `FIXTURE_DIAGNOSTIC_ONLY`); C07 should include the unique `c16a-*` shared
  paths in final checksums/manifests.

## Real evidence blocker

No genuine new real evidence is created or claimed.  Main/baseline has zero
final-coverage rows, no verified historical schedule/boundary revisions
(`schedule_revisions=0`, `matchup_week_boundaries=0`), 7,462 documented
nonappearances (blank availability), 21,628 authoritative scorable played
rows and 13,456 provisional-only rows under the latest snapshot weights, and
no untouched holdout outcomes in `2026-12-16..2026-12-31` or saved real
Lock-In decisions.  Real form/weekly CLI replays remain pending/failed with
no promotion; real predictive validation, discipline/posting evidence,
origin-known schedule/roster/injury revisions, closing/report-edition
vintages and untouched holdout outcomes remain external blockers.  Default
model and all inactive candidates are unchanged.
