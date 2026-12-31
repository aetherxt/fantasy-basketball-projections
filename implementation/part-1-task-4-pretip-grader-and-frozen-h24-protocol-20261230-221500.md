# Part I.4 — Prospective pre-tip grader and frozen H24 protocol

Task: [plan/tasks.md](../plan/tasks.md) Part I.4 ("Build the grader and freeze
the protocol"), shared task board `task-5`. Owner: `i4-grader`. Baseline commit
`30e2a02` ("Add prospective-2027 shared contract, fixtures and evaluation
runner (Checkpoint 0)"). No git commit/push was made (lead owns commits). No
main database, shared contract module, Part I.3 file, shared plan document or
another agent's file was edited.

Evidence directory:
[implementation/prospective-2027/part-1-task-4/](prospective-2027/part-1-task-4/)
(`handoff.md`, `runbook-addendum.md`, `commands.md`,
`source-and-artifact-hashes.txt`, `tests-output.txt`, `dry-run/`,
`rehearsal/`, `first-pair/`, `protocol/`, `post-freeze-patch.md`).

Status: implementation complete; protocol frozen; first real pair captured
(23:00Z slot, game `0022600482`, 96 records) and graded (final
`grade-d0dd6f6d3bf03bd3`, pre-final
`pending_no_verified_played_outcomes`); three grader-only post-freeze patches
are logged in
[post-freeze-patch.md](prospective-2027/part-1-task-4/post-freeze-patch.md)
(frozen protocol bytes and capture store untouched).

## 1. What was delivered

| Deliverable | Path |
| --- | --- |
| Protocol representation, validator, freeze lifecycle | `model/prospective_protocol.py` |
| Grader + DB final-label ingestion + CLI | `model/pretip_grade.py` |
| Regression tests (26) | `tests/test_pretip_grade.py`, symlink `model/test_pretip_grade.py` |
| Versioned grading fixture | `model/fixtures/prospective-2027/grading/` (builder, store, universe, capture manifest, separate final-label package, cohorts, episode, expected denominators) |
| Frozen protocol artifacts | `implementation/prospective-2027/protocol/` |
| Grade evidence | `data/eval/prospective-2027/grading/` |

The capture writer (Part I.3, `model.pretip_capture`) and the label reader
(Part I.4, `model.pretip_grade`) are separate: the grader reads the immutable
forecast store through `prospective_contract.load_forecast_package`, reads
verified DB finals through the A17a `result_evidence` classifier and the
final-coverage / appearance revision tables, and writes only the separate
final-label package and revision-keyed grade directories. Forecasts are never
edited, and the database is opened `mode=ro` / `query_only=ON`.

## 2. Frozen protocol

- `implementation/prospective-2027/protocol/protocol.json`,
  **SHA-256 `41e92e5db1c17bbb05c3927880f9fcfb03ddf5005304593e969b6802645110cf`**,
  `status="frozen"`, `frozenAtUtc="2026-12-30T22:06:57Z"`,
  `rulesSha256="11f4fd7f5f4f8c8374b45d609a762bd4bec89c078add5da8a4db2ad7772265c5"`,
  id `prospective-workload-2027`, version 1, part I.4.
- `protocol.sha256` and `manifest.json` / `manifest.sha256` pin the file hash,
  rule hash, source/contract/fixture hashes and the dry-run verification.
- Freeze ordering: both freezes happened with the capture root absent and no
  H24 publication in existence (`freeze.captureStoreAtFreeze.present=false`,
  `freeze.firstEligiblePublicationUtc=null`). The first eligible publication
  is the 23:00Z capture of game `0022600482` (see §7); the report verifies
  `frozenAtUtc < earliest H24 actualIssueUtc`.
- A v1 freeze (`f045959a…`, 21:56:52Z) was superseded **before any
  publication** by the v2 freeze above; the only change was a grader fix
  (`invalid_comparator` → `pending_no_verified_played_outcomes` for an
  all-pending pre-final store) discovered in the frozen-path rehearsal. The
  rule content (`rulesSha256`) is identical; v1 is retained at
  `protocol.v1-superseded-20261230T215652Z.json`; capture embeds only v2.
- Frozen rules: H24 = origin-known tipoff − 24 h; common input origin and
  actual publication within 30 min of the slot; publication before final
  tipoff; latest common eligible origin in the slot; revised game identities
  and unverified tipoffs excluded from the primary score with reasons;
  secondary lead windows H3/H48 outside H24 primary aggregates; regular-season
  2027 games through `stopDate 2027-04-11`; strict Brier thresholds
  `(10.6, 16.5, 19.95, 22.35)` with strict `FPTS > threshold`; CRPS 1.0%
  improvement + paired 95% week-block upper bound < 0; minutes median MAE
  ≤ +0.5%; mean Brier ≤ +0.001; 50/80 coverage ≤ 2 pp worse than baseline;
  covered coverage ≥ 90% and focal-cohort usable-coverage rule; headline
  minimum 500 distinct verified played outcomes over 8 ISO weeks; focal minima
  20/2 (debut, first appearances — descriptive only in one season) and 50/4
  (returns, sustained expansion/contraction); `activationAllowed=false` and a
  diagnostic comparator can never qualify release; separately frozen I.2
  episode rule run through the real `model.episode_grade` module (no stub in
  the executable path); `--fixture` dry-runs are labelled draft/fixture
  evidence.

The full rules live in `protocol.json`; the design rationale and edge-case
semantics are in
[handoff.md](prospective-2027/part-1-task-4/handoff.md) § "Filtering and
scoring decisions".

## 3. Grader implementation

- **Label ingestion** (`ingest-labels`; `ingest_final_labels`): as-of revision
  selection from `final_game_coverage_revisions`,
  `final_player_coverage_revisions`, `appearance_revisions` (falling back to
  current rows only when no revision history exists), `schedule_revisions`
  payload for tipoff and schedule identity, and
  `result_evidence.classify_result` with exact canonical `boxScore`
  validation and exact league rescoring. Labels carry `outcomeState`, exact
  `minutes`/`boxScore`/`fpts`, `revisionId` (`dbfinal-<hash>` over evidence and
  content), `verifiedTipoffUtc`, `scheduleRevision`, `scheduleIdentity`,
  `finalEvidenceIds`, `knownFrom`, and provenance
  (`tipoffStatus`, game/player/state revisions, classifier detail). Pending
  and missing rows are explicit labels with distinct reasons. Follow-up
  player-games for the case players are included so episode persistence and
  trigger `knownFrom` can be evaluated. Packages are content-keyed
  (`lbl-<hash>`), validated by `validate_final_package`, and replay
  idempotently.
- **H24 selection** (`select_h24`): per-record structural checks
  (publication window, before origin-known/final tipoff, `lateIssuance`,
  H24 slot geometry, scoring revision); latest eligible revision per arm;
  latest common eligible origin in the slot; cohort-level exclusions
  (`excluded_revised_game_identity`, `excluded_unverified_tipoff`) from label
  identity / final tipoff / target date; record-level exclusions stay in the
  primary cohort as `excluded` coverage; H3/H48/non-regular/after-stop/
  before-study-start cases are outside the cohort with reasons.
- **Coverage**: full eligible cohort and primary eligible cohort, per-arm
  `issued/fallback/official_zero/diagnostic/abstained/error/missing/excluded`,
  absence reasons, fallback reasons, release-eligible counts, outcome states,
  categories by outcome state, per-game counts; `originCounts` records
  origins seen/selected/superseded, per-arm record counts, and ineligible
  record reasons.
- **Matched performance**: shared Task 2 formulas through
  `prospective_eval.fpts_flat_metrics` / `minutes_flat_metrics` /
  `paired_bootstrap` (week-block 2,000 reps, seed 20261220) plus a true
  player-id cluster bootstrap; `arms`/`contrasts`/`byWeek` from
  `evaluate_forecasts`; matched pairs = both arms usable (`issued`/`fallback`,
  non-diagnostic) on verified played outcomes in the primary cohort; release
  pairs = both serving/release-eligible; standalone per arm includes
  candidate-only debuts and baseline-only cases; official zeros reported in
  `counterfactualOfficialZeroPolicy` and excluded from conditional accuracy.
- **Strata**: origin-known cohort derivation from the DB (verified played
  history known before the origin, Task 2 archived bios for true rookies,
  verified previous-team-game DNP for returns, `online_cohorts` role triggers,
  I.2 follow-up labels for sustained expansion/contraction); per-stratum
  matched metrics/contrast/coverage and predeclared sample-minimum status.
- **Episode endpoint**: real `model.episode_grade.grade_episode_endpoint` with
  the frozen `EpisodePolicy`; origin-known episodes and targets; a trigger is
  eligible only when the player's next team game is a captured H24 target;
  outputs compact metrics + alert counts; descriptive only.
- **Gates**: all predeclared checks, comparator validity
  (`true`/`false`/`null` when no verified played outcomes yet), candidate
  provenance, and a precise `releaseConclusion`; `activationAllowed=false`
  always.
- **Revision-keyed idempotent grades**: `gradeKey` from protocol rules +
  status/file hash + store/universe/capture-manifest + label content + cohorts
  + episodes; grade manifests keyed and content-hashed; replay returns the
  stored bytes; corrected final → new label revision → new grade directory,
  old directory and forecasts preserved.
- **Leakage check**: final evidence ids / label revision ids / outcome fields
  in forecast records are reported as findings; the fixture store is clean.
- **CLI**: `ingest-labels`, `grade` (`--fixture` for dry-run), `freeze`,
  `show`, `show-labels`; `python -m model.prospective_protocol
  build/validate/show`.

## 4. Verification evidence

| Check | Result |
| --- | --- |
| `model.test_pretip_grade` | **26 tests OK** in 0.31 s (`tests-output.txt`) |
| Fixture dry-run grade (draft protocol) | content SHA-256 `64f222cc…`; full eligible 8, primary eligible 7, matched pairs 1, release pairs 0, `invalid_comparator` (fixture provenance — correct: fixture comparator cannot qualify release), episode endpoint ok (1 role episode, 2 alerts), `sustainedExpansion` populated; scoring/coverage/denominators asserted against `expected.json` |
| Frozen-path rehearsal (synthetic store + real DB labels/cohorts/episodes, frozen protocol) | grade rc 0 in 0.6 s; `protocolCheck` consistent; 10 pending FEC (baseline 9 fallback + 1 abstained, candidate 10 issued); `comparator.valid=null`; `releaseConclusion="pending_no_verified_played_outcomes"`; episodes ok (6 episodes / 12 alerts); strata debut 0, injuryReturn 2, roleExpansion 3, stableRole 5 (`frozen-path-rehearsal.txt`, `rehearsal/`) |
| **First pair** (23:00Z store, real capture) | final `gradeKey=grade-d0dd6f6d3bf03bd3`, content `9c02dd89…`; 48/48 eligible outcomes, all pending; baseline 47 fallback + 1 abstained (47/48), candidate 48 issued (48/48); 0 matched pairs; `pending_no_verified_played_outcomes`; `releaseEligible=false`; episode endpoint 31 episodes → 31 targets, 13 fired alerts, 31 censored follow-ups; replay `replayed=true`, identical bytes; store/DB unchanged (§7, `first-pair/`) |
| Real-DB probe (main DB read-only, 5 real players, game 482) | ingest 0.4 s / 167 labels (5 pending targets; 58 verified played, 41 verified DNP, 63 unverified provisional discipline, 0 missing); cohorts 0.1 s; episodes 0.0 s; grade 0.0 s |
| Frozen artifact hash check | zero mismatches against `protocol.artifacts` at 22:15Z |
| Corrected-final / as-of regrade | synthetic snapshot: as-of T1 → old box (0.0 FPTS), as-of T2 → corrected box (10.6 FPTS), distinct revision ids and package/grade keys; replay idempotent; original forecasts unchanged (`IngestLabelsTests`, `SyntheticGradeTests`) |
| Rescheduling / schedule change | DB `rescheduled` flag → label `scheduleIdentity=revised`; grader excludes with `excluded_revised_game_identity`; revised-tipoff fixture case excluded; pending case stays in primary cohort |
| Strict ties | actual FPTS exactly `10.6` / `16.5`: draws equal to the actual give strict Brier 0; `11.0` vs actual `10.6` gives Brier 1 at 10.6 (candidate mean 0.125, baseline 0) — a `>=` rule would give 0 |
| DNP vs pending vs missing | distinct outcome states, DNP never zero-filled, no accuracy contribution; official zero on DNP vs policy miss on played reported separately |
| Invalid comparator / diagnostic arm | non-authoritative calibration or diagnostic baseline → `valid=false`, `invalid_comparator`, 0 release pairs; diagnostic extra arm excluded from primary and `qualifiesForRelease=false` |
| Pre-final pending state | `comparator.valid=null`, `pending_no_verified_played_outcomes`, releaseEligible=false |
| Leakage | final evidence id in a forecast record → leakage findings; grade never reports release eligibility |
| Duplicate replay | `append_forecast_records` replay 0 appended / N replayed, bytes unchanged; repeated fixture grade replayed true, identical bytes |

## 5. Gates / decision status

- **No release claim is made or possible from this task.**
  `activationAllowed=false`; `releaseEligible=false` for the fixture dry-run
  and for the pre-final first pair; the serving model remains
  `quarter-role-closing-6`.
- Fixture dry-run: `invalid_comparator` because fixture provenance can never
  qualify release (by design).
- Pre-final first pair: `pending_no_verified_played_outcomes` — no verified
  played outcomes exist yet, so no accuracy, contrast or gate can be
  evaluated.
- Post-final: gates run only on release-eligible serving pairs (both arms
  `serving`, non-diagnostic, production-equivalent calibration for baseline,
  500 outcomes / 8 ISO weeks); anything below the headline minimum or any
  invalid comparator/provenance stays pending/inconclusive; the reviewer owns
  the release decision.
- Episode endpoint: secondary/descriptive only; carries forward I.2's
  decision (original 25% case-level false-breakout gate failed for all arms;
  no candidate earned a prospective test; serving unchanged).

## 6. Open items / limitations

- **Post-final regrade** needs a DB snapshot containing verified 12/31 finals;
  i3-capture did not refresh the network sources for the 23:00Z pair (the
  14:16Z snapshot is the consumed source), so the first-pair grade is
  pre-final/pending. The regrade is the same two commands (see
  `runbook-addendum.md`); the corrected-final/as-of behavior is tested on a
  synthetic snapshot.
- **Official zeros in the first pair**: the 14:16Z durable injury archive has
  no reports for the 12/31 games, so the first-pair coverage has 0 official
  zeros; the official-zero path is covered by fixtures and tests and reported
  honestly.
- **First-pair episode follow-ups**: target outcomes pending → censored;
  descriptive only.
- **Post-freeze grader patches (P1-P3)**: the first-pair grade exposed an
  episode-adapter bug (I.2 `build_episode_targets` was not called, so the
  first grade reported 0 eligible targets / 0 fired alerts / 62 roster rows);
  label packages were non-deterministic across re-ingestion; and the scorecard
  embedded `as_of` in source strings. All three were fixed after the first
  publication (rules and frozen protocol bytes unchanged; grader source hash
  recorded in each grade key so earlier grade directories are preserved).
  Full log: `post-freeze-patch.md`. Final grade's headline sections (cohort,
  coverage, matched, strata, leakage, study, gate statuses/conclusion) are
  identical to the pre-patch grade; only the episode section and
  provenance/grade-key fields changed. Because of P1-P3 the pinned
  freeze-time `sourceHashes` for `model/pretip_grade.py` and
  `tests/test_pretip_grade.py` no longer match the working tree; contract,
  fixture and `model/prospective_protocol.py` hashes still match.
- **Shared module hashes**: the frozen protocol pins actual working-tree
  hashes of the shared modules it depends on. `coordinator/contract.md`
  records `c43af0bd…` for `model/prospective_contract.py` while the working
  tree (and `30e2a02`) hash `9e6c1046…`; `final_resolution.py`,
  `grading_evidence.py`, `scoring_line.py` carry other agents' uncommitted
  edits. If any pinned module changes after the freeze, record a post-freeze
  deviation (rules unchanged) rather than editing frozen bytes.
- **Teammate-absence control** is not derivable from the current DB snapshot
  and is reported as absent in the descriptive controls.
- **Reviewer**: independent recomputation of paired headline metrics and the
  release decision remain with the reviewer/coordinator.

## 7. First pair — 23:00Z slot (game `0022600482`, origin 2026-12-30T23:00:00Z)

**Captured.** i3-capture published the immutable real store at
`actualIssueUtc=2026-12-30T23:01:03Z` (both arms; within [23:00, 23:30] and
before the `2026-12-31T23:00:00Z` tipoff, origin slot
`H24@2026-12-30T23:00:00Z`): 48 eligible player-games (one game), 96 records =
48 baseline + 48 candidate; all `provenance.kind="serving"`, non-diagnostic,
0 late, 0 official zero, 0 missing, 0 error. Baseline 47 fallback
(`DISCIPLINE_PARTIALLY_VERIFIED`) + 1 abstained (`abstained_no_personal_history`,
`1627732`); candidate 48 issued. Schedule revision
`sched-2026-310cc487147829e0`; consumed cutoffs `2026-12-30T14:16:42Z`;
baseline fit cutoff `2026-12-30T00:00:00Z`, candidate `2026-12-09T12:00:00Z`;
baseline calibration `historically_reconstructable_reference` (production-
equivalent, `diagnosticOnly=false`, approximation labels reported),
candidate declared uncalibrated pinned artifact. Store manifest protocol and
capture manifest protocol carry frozen v2 `41e92e5d…` / `frozenAtUtc
2026-12-30T22:06:57Z`; the store's first H24 publication (23:01:03Z) is after
the freeze (`freeze-ordering.json`). Store and DB hashes are unchanged by
grading: manifest file `3eff6ebd…` (canonical `26d7caff…`), records
`5ec4d121…`, universe `0fb1cb67…`, capture manifest `ede0cc5a…`, DB
`ce5e85d2…`. i3-capture's post-capture preflight and `resume` replay were
green (96/96 rows, 96 replayed / 0 appended; their evidence in
`implementation/prospective-2027/part-1-task-3/first-pair/`).

**Final grade.** `first-pair/` (`scorecard.json`, `scorecard-tables.md`,
`grade-manifest.json`, `episode-summary.json`, `first-pair-summary.json`,
`freeze-ordering.json`, `replay/`, `pre-patch/`, `post-episode-patch/`):

- `gradeKey=grade-d0dd6f6d3bf03bd3`, content SHA-256
  `9c02dd89e11f9b76d2073e4e0b53cdb877a2114abf707431ed362104141e9945`,
  grader source `5a38873b…`, label package `lbl-53f1c103da8754a4`
  (`labelsSha256 3d77bdce…`; 867 labels: 48 pending targets + 819 follow-up
  player-games from the same 48-player cohort; 471 verified played, 117
  verified DNP, 231 unverified provisional discipline in prior games).
- Cohort: full = primary = 48 distinct outcomes (1 ISO week `2026-W53`);
  `outcomeStates = {pending: 48, verified_played: 0, verified_dnp: 0,
  missing: 0, unverified: 0}`; excluded 0, outside cohort 0, secondary
  windows 0; selected origin `H24@2026-12-30T23:00:00Z` for all 48, no
  superseded origins, 96 records, 0 ineligible records.
- Coverage (full = primary): baseline `fallback 47`, `abstained 1` →
  usable/covered rate **47/48 = 97.92%**; candidate `issued 48` →
  **48/48 = 100%**; baseline absence `abstained_no_personal_history: 1`,
  fallback `DISCIPLINE_PARTIALLY_VERIFIED: 47`. Release-eligible rates equal
  the usable/covered rates (all selected records are serving with valid
  production-equivalent/uncalibrated-pinned calibration).
- Matched performance: 0 matched pairs, 0 release pairs, standalone 0
  (no verified played outcome). Official-zero policy table empty.
- Gates: `comparator.valid=null` (`no_verified_played_outcomes_yet`;
  `candidateReasons=["no_candidate_usable_forecasts_on_verified_played_cases"]`);
  `releaseConclusion="pending_no_verified_played_outcomes"`;
  `releaseEligible=false`; `activationAllowed=false`;
  `usableCoverageOverall: pass`; valid-comparator, headline minimum, CRPS,
  Brier, minutes MAE and coverage checks pending; focal cohorts
  inconclusive (below minima).
- Episode endpoint (P1-fixed, descriptive): 31 origin-known episodes
  (`overtimeTrigger 26`, `roleExpansion 3`, `roleContraction 1`,
  `oneGameSpike 1`) → 31 I.2 episode targets (one per episode: the 12/31
  case), 62 alert roster rows, **13 fired alerts** (baseline 8 = 7 overtime
  + 1 role-expansion; candidate 5 = all overtime; `no_alert 49`), all 31
  follow-ups censored (pending rows skipped) → false-alert/missed-change
  rates not evaluable; endpoint carries forward I.2's descriptive-only
  decision.
- Strata (all outcomes pending → 0 played, 0 pairs, descriptive/
  inconclusive): `roleExpansion 19`, `roleContraction 5`,
  `overtimeTrigger 38`, `oneGameSpike 4`, `stableRole 24`,
  `debutOrNoPriorPlayed 1` (`1627732`; bio first season 2017 → not a verified
  true-rookie debut), `debut 0`, `firstAppearances 0`, `injuryReturn 0`,
  `hotShootingTrigger 0`, `teammateAbsenceOpening 0`.
- Replay: immediate re-run → `ingest-labels replayed=true`; `grade
  replayed=true`; same `gradeKey`, same `contentSha256`, scorecard bytes
  identical; store re-hashed unchanged.
- Grade history: `grade-82b3612e7d3f091a` (pre-patch; content `c51199c6…`;
  package `lbl-214a…`; episode endpoint before P1 reported 31 episodes / 62
  roster rows / 0 fixed-target alerts), `grade-517f937814bc138b` (P1;
  `lbl-62fb…`), `grade-576af78dd184c8d8` (P2), `grade-d0dd6f6d3bf03bd3`
  (final). Cohort, coverage, matched, strata, diagnostic comparators,
  leakage and study sections are byte-identical between pre-patch and final;
  gates statuses/conclusion identical (only `episodeEndpoint.observed`
  changed); see `post-freeze-patch.md`.
- **Post-final regrade**: pending a DB snapshot with verified 12/31 finals
  (the 14:16Z snapshot has none; i3 did not refresh network sources). Run
  the same two commands from `runbook-addendum.md`; a snapshot with the
  verified games yields new label content/revision ids → new `lbl-…` →
  new `gradeKey`, retaining the pending grade. The as-of/corrected-final
  path is verified on a synthetic snapshot in `IngestLabelsTests`, and the
  corrected-final regrade with original forecasts retained in
  `SyntheticGradeTests`.
- **Next windows** (same frozen protocol, same commands, new `--origin`):
  2026-12-31T01:00:00Z (games `0022600483`/`484`), 02:00:00Z (`485`), then
  2027-01-01 origins; 20:00Z/21:00Z were not retro-published. A capture after
  the 12/31 target date from a fresher DB snapshot needs a new
  protocol/store version (snapshot pinning), per i3's handoff.

**Rehearsal vs real first pair.** The 22:00Z frozen-path rehearsal used a
synthetic store and real DB labels/cohorts/episodes (10 players, all pending,
conclusion `pending_no_verified_played_outcomes`, 0.6 s) and is labelled
rehearsal, not evidence. The real first pair above is the evidence.
