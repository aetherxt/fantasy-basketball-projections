# Goal Corrective A18c — Prospective sample and deduplication

- **Assignment:** A18c — Prospective sample and deduplication (corrective audit A18, [brief](../../../../plan/corrective-audit/decision-provenance-and-finalization.md)).
- **Track (only writable area):** `/home/aether/Documents/fantasy/fantasy-projections/fantasy_projections/subagent_work/fantasy-projections-track-goal-corrective-a18c-20261221-022627`
- **Baseline (read-only):** `/home/aether/Documents/fantasy/fantasy-projections/fantasy_projections/subagent_work/fantasy-projections-baseline-goal-corrective-20261221-022627` (`runStamp=20261221-022627`, frozen `2026-12-21T02:26:27.950870+00:00`)
- **Report timestamp:** `2026-12-22T11:31:12Z` (`20261222T113112Z`)
- **Status:** A18c scope implemented, tested and published against a dependency-composed temporary integration copy (A13a + A17a + A18a + A19a + A18b + A11c readiness; A14a completion seam remains optional per A18b). No production/main/baseline/shared/plan file or database was written; no model/scoring default was changed or activated; no synthetic fixture was imported into a real evidence gate.
- **Unified patch (baseline-relative, owned A18c slice only):** `implementation/goal-corrective-a18c-patch-20261222T113112Z.diff` (3,662 lines, 177,944 bytes, SHA-256 `5d08d9f0c738fa39ac36c975a99536b8e732790985dd83e2385154a5c0a1ec76`).
- **Readiness companion patch (against A11c `readiness.py`, apply after A11c):** `implementation/goal-corrective-a18c-readiness-companion-20261222T113112Z.diff` (206 lines, 11,179 bytes, SHA-256 `6b91b329af7b1f3fdafa7ff8c6d3f3ad3e6b1012f400628643630ed9d5621a0b`).

## 1. Scope and deliverables

Owned and implemented:

1. **Versioned prospective sample contract** (`fantasy_projections/prospective_sample.py`, `PROSPECTIVE_SAMPLE_VERSION = "a18c-prospective-sample-1"`, `PROSPECTIVE_CONTRACT_VERSION = "lock-in-prospective-sample-1"`). It consumes A18a immutable decision evidence (`evidenceClass`, `timingClass`, `verificationStatus`, `authoritativeVerified`, `prospectiveBlockers`, canonical identity/group/event/game keys), A18b as-of outcome/scoring payloads (`decisionEvidence`, `outcomeEvidenceSummary`, `resultState`, `scoringStatus`, `gradeAvailability`, `outcomeAuthoritative`) and A19a game-set coverage, without rewriting decisions, odds or results.
2. **Pre-outcome prospective eligibility** verified before outcomes:
   - retained saved snapshot revision verified via `lock_in._snapshot_for_decision` when a real decision/evidence payload and snapshots table are present;
   - declared action, finite score, non-empty eligible games and complete pre-tip forecast IDs per eligible game;
   - strict pre-cutoff timing recomputed from immutable evidence (claimed decision time, actual local record time, forecast issue time, relevant cutoff = min(deadline, earliest tipoff)); equality with tipoff/deadline is ineligible; independently dated authoritative evidence observed strictly before cutoff and imported/attached later remains contemporaneous;
   - grading coverage (`coverageStatus`/`probabilityStatus`/usable/selected games, missing forecast IDs);
   - structural/timing blockers kept separate from verification blockers so contemporaneous local self-reported rows are reportable/gradeable but never authoritative.
3. **Provenance separation** (reported/prospective decisions vs synthetic/retrospective/assertion-only logs):
   - `prospectiveCategory`: `independently_verified_contemporaneous`, `contemporaneous_local`, `assertion_only` (declared `sleeper_verified` labels with no imported authoritative evidence, including post-tip records claiming a past decision time), `independently_verified_retrospective`, `retrospective_local`, `excluded_fixture`, `excluded_scheduled_plan`, `legacy_unverified`.
   - `sampleGroup`: `authoritative_independently_verified`, `contemporaneous_local_self_reported`, `retrospective`, `assertion_only_unverified`, `excluded_fixture_or_plan`, `legacy_unverified`.
   - `assertionOnly`/`sourceLabelOnly`/synthetic flags and per-row `verificationBlockers`/`authoritativeBlockers`.
   - Synthetic markers (`syntheticOnly`, `notRealEvidence`, `syntheticRecordsOnly`, `detail.fixture`, imported evidence record `detail.fixture`) and labelled fixture/scheduled-plan rows are excluded even when A18a/A18b would otherwise classify them verified/graded.
4. **Outcome-state separation**: `graded_authoritative`, `graded_non_authoritative_scoring`, `pending_provisional`, `pending_unavailable_scoring`, `pending_missing_final`, `pending_unknown_or_incomplete`, `pending_reschedule_verification`, excluded outcome reasons and `blocked` (`FINALIZATION_BEFORE_DECISION`, `FINALIZATION_BEFORE_EVIDENCE_OBSERVATION`). Future claimed decisions/evidence are rejected by A18a/A18b and, in the prospective report, surfaced as blocked rows rather than leaking outcomes or crashing; `gradeable.pending/provisional/unknown` and distinct gradeable decisions/cases/blocks are explicit.
5. **Canonical identity, frozen selection and deduplication**:
   - canonical league/roster/season/matchup/player/week identity, player-week group key, contract event-week key (excludes roster), player-game and event-game keys (event keys exclude roster), scoring configuration key;
   - frozen A18a selection rule (`earliest_non_excluded_claimed_decision_at_then_actual_recorded_at_then_decision_id`); repeated/revised decisions remain visible as duplicates with reasons (`duplicate_player_week_decision`, `duplicate_player_week_different_scoring_configuration`);
   - underlying weekly outcomes deduplicated by event-week key across roster records (`duplicate_roster_player_week_outcome`/`duplicate_event_week_outcome`), and single-game outcomes deduplicated by event-game key across repeated/revised/roster rows (`duplicate_player_game_outcome`), from canonical group representatives only;
   - reports total claims/decisions, distinct canonical groups, duplicate counts/reasons, gradeable distinct decisions/cases/blocks, true verified coverage (`verifiedCoverage.trueVerifiedCoverage`), per-group counts and explicit insufficient-sample blockers.
6. **Updated consumers**:
   - `form_replay.prospective_report`: still grades every saved row (with per-row classification/dedup/outcome annotations), adds `prospectiveSample`, `authoritativeSample`, `reportedSample`, `verifiedCoverage`, `assertionOnly`, `prospectiveCategory`/`sampleGroup` counts, `gradeable`, `preOutcomeEligibility`, `outcomeErrorCounts`, `authoritativeGradedWeeklyCount`/`authoritativeSingleGameGradedCount`/`authoritativeBrierReference`, `sample.authoritative` and `grading.everySavedRowGraded`. Existing keys (`decisionCount`, `independentDecisionCount`, `duplicatePlayerWeekCount`, `gradedWeeklyCount`, `gradedWeeklyDistinctPlayers`, `gradedWeeklyWeeks`, `singleGameGradedCount`, `brierReference`, `gradeStatusCounts`, `reasonCounts`, `weeklyReasonCounts`, `results`) remain, with reported canonical counts kept separate from authoritative gate counts.
   - `form_replay.evaluate_gate`: `sample.sufficient`/`prospectiveSampleSufficient` continue to drive release gates but now derive only from the authoritative distinct sample; gate outputs add an explicit `prospectiveSample` block (`authoritativeOnly: true`, `sampleSufficient`, blocker(s), authoritative distinct weekly/single counts, contract version, source).
   - `lock_in.list_decisions`/`_summary`: each listed decision carries additive `prospectiveSample`; the summary and `list_decisions.prospectiveSample` expose the full contract; `evidenceProvenance` is extended additively when A18a is present; old keys/results/IDs/odds remain unchanged.
   - `weekly_validation._load_decisions`: adds evidence/prospective fields per row and `prospectiveSample`/`authoritativeProspectiveSampleSufficient`/`authoritativeProspectiveEligibleCount` summary fields while preserving existing decision log shape.
   - `readiness.py` (companion patch; A11c-owned file): `_prospective_decision_readiness`, `_form_readiness` and `_task_prospective_decisions` consume the A18c authoritative analysis, so retrospective/assertion-only/self-reported/synthetic rows cannot satisfy the prospective task-1 gate; reported vs authoritative graded counts are both exposed.
   - Additive OpenAPI component schemas `ProspectiveSampleSummary` and `ProspectiveDecisionClassification`; README/usage document the contract and exclusions.
7. **Acceptance tests** (`fantasy_projections/test_prospective_sample.py`, 13 tests) through normal `record`/`list`/`finalize`, CLI `list`, `form_replay.prospective_report`/`evaluate_gate`/`grade_decision`, `weekly_validation._load_decisions`, `lock_in` summaries, readiness probes and a read-only restored baseline DB probe.

Explicitly preserved / untouched:

- Saved decision IDs, odds, distributions, per-game odds shape and append-only result rows (no rewrite/migration; A18c does not touch `record` identity hashing or result persistence).
- Old/legacy rows remain readable; rows without evidence are classified `legacy_unverified`, blockers include `LEGACY_UNVERIFIED_EVIDENCE`, and are excluded from authoritative gates.
- Strict Lock-In `FPTS > scoreToBeat` (ties lose), Sleeper bonuses, official Doubtful/Out zero, refresh-on-request, pruning off by default, temporary-only raw PBP, and all default/inactive model and candidate settings are unchanged.
- No change to `model.py`, scoring, service API routes, defaults or schedule/boundary semantics; A18c consumes A13a/A17a/A18a/A18b/A19a contracts.

### Changed files (main patch, 8 files)

| File | Change | SHA-256 (track) |
| --- | --- | --- |
| `fantasy_projections/prospective_sample.py` (new) | Prospective eligibility, provenance/outcome classification, canonical identity, frozen dedup, sample/gate summaries, summary helper | `c7fcf262644b507eb8185a1a4362d47d0cb2d74021f5c06f39747ec4bb071f8e` |
| `fantasy_projections/test_prospective_sample.py` (new) | 13 A18c acceptance/regression tests | `430bb66e3e5ad3dad908b457e74afd5de456b12182784ddcbcbd30338a901d60` |
| `fantasy_projections/form_replay.py` | Rewritten `prospective_report`, additive `evaluate_gate` prospective gate block, limitation note | `8ab9f65cd81167084cf5a46ac8759bfbb05ef608be028e1dbcbc60861000fa7b` |
| `fantasy_projections/lock_in.py` | `_summary` prospective contract + helper attachment; `list_decisions` annotation and `prospectiveSample` output | `f2f37501763b21d605a32cc06f11d94ade4511e01dcedf5ccb89167a453c7e3c` |
| `fantasy_projections/weekly_validation.py` | Decision-log evidence/prospective fields and authoritative sample summary | `452099ae6b9eb1665ff51a1ee6cd55989b31e6d75c60b6d7f23fb55366070250` |
| `fantasy_projections/openapi.json` | Additive `ProspectiveSampleSummary` and `ProspectiveDecisionClassification` schemas (29 total on baseline) | `2fd1293ec6f45c252d6227c72edcef57ca4c08da9dd2174e7eeb66f43d5d1c22` |
| `README.md` | A18c prospective sample/dedup contract section | `0df7a900a97b20fc6a0c459878102bd368c6fb04005eef8bb4375381057a4d4d` |
| `usage.md` | A18c reporting bullet | `ffdfb603c75ea5c95f1d62d37decc965b1243aa908b255d463419c769d2c11df` |

## 2. Baseline reproduction (before) and A18c result (after)

Synthetic temp DB: snapshot issued `2026-12-10T10:00:00+00:00`, game `0022600001` tipoff `2026-12-12T23:00:00+00:00`, final played 25 pts known `2026-12-12T06:00:00+00:00`. The decision was recorded with claimed pre-tip `decisionAt=2026-12-10T12:00:00+00:00`, actual local record time `2026-12-20T12:00:00+00:00`, and self-selected `scoreSource=eligibilitySource=sleeper_verified` labels; `prospective_report(now=2026-12-22T00:00:00+00:00)` was called.

### Before (frozen baseline code)

```json
{
  "decisionId": "li_9743a54be9e8e0ddb81ac5cb",
  "decisionClass": null,
  "independentDecisionCount": 1,
  "gradedWeeklyCount": 1,
  "authoritativeGradedWeeklyCount": null,
  "singleGameGradedCount": 1,
  "rowProspectiveCategory": null,
  "rowAssertionOnly": null,
  "rowOutcomeState": null,
  "rowAuthoritativeGrade": null,
  "sampleSufficient": false,
  "sampleBlockers": null,
  "verifiedCoverage": null,
  "provenanceCounts": null
}
```

The baseline had no evidence class/time distinction, graded the post-tip self-asserted row into the prospective report counts, deduplicated only by `(league, player, week)`, ignored snapshot/timing/source evidence and exposed no authoritative sample/coverage or category separation. With enough graded rows (including synthetic/retrospective/self-asserted rows), `sample.sufficient` could pass because only `gradeStatus == "graded"` and player/week counts were used.

### After (dependency-composed integration + A18c)

Same decision ID preserved; same reported grade/count visible; authoritative sample rejects it:

```json
{
  "decisionId": "li_9743a54be9e8e0ddb81ac5cb",
  "decisionClass": "retrospective_local",
  "independentDecisionCount": 1,
  "gradedWeeklyCount": 1,
  "authoritativeGradedWeeklyCount": 0,
  "singleGameGradedCount": 1,
  "rowProspectiveCategory": "assertion_only",
  "rowAssertionOnly": true,
  "rowOutcomeState": "graded_authoritative",
  "rowAuthoritativeGrade": false,
  "sampleSufficient": false,
  "sampleBlockers": [
    "NO_AUTHORITATIVE_VERIFIED_CONTEMPORANEOUS_DECISIONS",
    "INSUFFICIENT_PROSPECTIVE_EVIDENCE",
    "INSUFFICIENT_PROSPECTIVE_WEEKLY_EVENTS",
    "INSUFFICIENT_PROSPECTIVE_DISTINCT_PLAYERS",
    "INSUFFICIENT_PROSPECTIVE_INDEPENDENT_WEEKS",
    "INSUFFICIENT_PROSPECTIVE_SINGLE_GAME"
  ],
  "verifiedCoverage": 0,
  "provenanceCounts": {
    "independently_verified_contemporaneous": 0,
    "contemporaneous_local": 0,
    "assertion_only": 1,
    "independently_verified_retrospective": 0,
    "retrospective_local": 0,
    "excluded_fixture": 0,
    "excluded_scheduled_plan": 0,
    "legacy_unverified": 0
  }
}
```

After importing/attaching a genuinely observed pre-cutoff synthetic evidence record (`observedAt=2026-12-10T12:02:00+00:00`, imported `2026-12-20T12:05:00+00:00`, attached `12:10`) the same decision becomes `independently_verified_contemporaneous`, `authoritativePreOutcomeEligible=true`, `authoritativeGrade=true`, `authoritativeSample.distinctWeeklyEvents=1`, `distinctSingleGameCases=1`; with a second cross-roster row for the same player-week-event the authoritative counts remain 1 while totals/groups/duplicates are reported separately. Synthetic evidence marked `detail.fixture=true` remains excluded (`excluded_fixture`, `SYNTHETIC_FIXTURE_RECORD`) even when attached with `sleeper_verified`.

## 3. Prospective contract and API additions

### `fantasy_projections/prospective_sample.py`

Public API: `canonical_identity`, `decision_sort_key`, `evaluate_decision_pre_outcome`, `evaluate_outcome`, `analyze_decisions(decisions, *, db=None, extra_results=None, requirements=None)`, `public_decision_sample`, `annotate_decisions`, `summarize_decisions`, `add_to_lock_in_summary`, constants (`PROSPECTIVE_SAMPLE_VERSION`, `PROSPECTIVE_CONTRACT_VERSION`, `SELECTION_RULE`, `DEFAULT_REQUIREMENTS`, `PROSPECTIVE_CATEGORIES`, `SAMPLE_GROUPS`, etc.).

Summary contract keys (shared by `prospective_report.prospectiveSample` and `lock_in` summaries):

- Identity/totals: `version`, `contractVersion`, `eligibilityVersion`, `selectionRule`, `requirements`, `totalClaims`, `totalDecisions`, `distinctCanonicalGroups`, `distinctDecisions`, `duplicateDecisionCount`, `duplicatePlayerWeekCount`, `duplicateEventWeekOutcomeCount`, `duplicatePlayerGameOutcomeCount`, `duplicateReasons`, `duplicates`, `eventWeekDuplicates`, `playerGameDuplicates`.
- Provenance: `provenanceCounts`, `representativeProvenanceCounts`, `sampleGroupCounts`, `representativeSampleGroupCounts`, `sampleGroups` (per-group totals/pre-outcome/graded/pending/provisional/unknown/blocked/excluded/assertion-only), `assertionOnly` (`totalDecisions`, `distinctDecisions`, `authoritativeDecisions: 0`, `byCategory`), `preOutcomeEligibility` (pre-outcome/authoritative counts, snapshot verified/unverified, grading coverage complete, declared action, blocker counts, verification blocker counts), `outcomeCounts`, `allRowOutcomeCounts`, `outcomeErrorCounts`.
- Samples/gates: `gradeable` (`distinctDecisions`, `distinctCases`, `distinctWeeklyCases`, `distinctSingleGameCases`, `distinctBlocks`, `blocks`, `pending`, `provisional`, `unknown`, `gradedAuthoritative`, `blocked`, sample rows), `reportedSample` (canonical dedup across all provenance groups: distinct weekly events/players/weeks/single-game cases, Brier, grade status counts), `authoritativeSample` (distinct decisions/weekly events/players/weeks/blocks/single-game cases, graded weekly/single case lists, Brier, `sufficient`, `required`, `blocker`, `blockers`, `syntheticIncluded: false`), `sample` (backward-compatible `sufficient`/`required`/`blocker`/`blockers` + `authoritative` metrics + note), `verifiedCoverage` (claims/groups/verified contemporaneous/pre-outcome authoritative/gradeable/authoritative graded weekly & single counts, rates, assertion-only/synthetic counts, `trueVerifiedCoverage`), `blockers`, `notes`.

Outcome/eligibility rules:

- `preOutcomeEligible` requires non-excluded, non-synthetic evidence, category `independently_verified_contemporaneous` or `contemporaneous_local`, timing contemporaneous, declared action/score/eligible games, complete forecast IDs, verified coverage, no structural/timing blockers; snapshot must not be failed.
- `authoritativePreOutcomeEligible` additionally requires `independently_verified_contemporaneous`, `authoritativeVerified=true`, `verificationStatus="independently_verified"`, retained snapshot, gradeable selected games, and no verification blockers. Self-asserted labels/assertion-only rows never qualify.
- `authoritativeGrade=true` requires authoritative pre-outcome eligibility and authoritative graded outcome (`gradeStatus="graded"`, all selected played games `verified_played` + `verified_complete` + authoritative availability, no decision/forecast after tipoff, no synthetic markers).
- Authoritative weekly sample requires event-primary representative + authoritative pre-outcome eligibility + `outcomeState="graded_authoritative"`; single-game sample requires primary per event-game key + authoritative row/outcome. Sample sufficiency requires `>=100` distinct authoritative weekly events, `>=30` distinct players, `>=2` independent weeks, `>=25` distinct authoritative single-game cases. A zero/insufficient sample reports `INSUFFICIENT_PROSPECTIVE_EVIDENCE` plus `NO_REAL_RECORDED_DECISIONS`/`NO_AUTHORITATIVE_VERIFIED_CONTEMPORANEOUS_DECISIONS` and shortfall details.

### `form_replay.prospective_report`

Grades every saved row (including blocked future rows) and returns existing keys plus `version`, `contractVersion`, `duplicateReasons`, authoritative-only metrics (`authoritativeGradedWeeklyCount`, `authoritativeGradedWeeklyDistinctPlayers`, `authoritativeGradedWeeklyWeeks`, `authoritativeGradedWeeklyWeekCount`, `authoritativeGradedWeeklyBlocks`, `authoritativeGradedWeeklyBlockCount`, `authoritativeSingleGameGradedCount`, `authoritativeBrierReference`), `reportedSample`, `authoritativeGradeStatusCounts`, `provenanceCounts`, `representativeProvenanceCounts`, `sampleGroupCounts`, `representativeSampleGroupCounts`, `assertionOnly`, `preOutcomeEligibility`, `outcomeCounts`, `gradeable`, `verifiedCoverage`, duplicate outcome counts, `authoritativeSample`, `sample` (authoritative gate), `prospectiveSample` (full contract), `grading` (`everySavedRowGraded`, counts, `blockedFutureOrErrorRows`), `representativeDecisionIds`, and per-row provenance/canonical/grading-coverage/outcome/dedup fields. `sample.sufficient` and gate decisions use authoritative counts only; reported counts stay visible for diagnostics.

### `lock_in` / `weekly_validation` / `readiness`

- `lock_in.list_decisions`: each decision includes additive `prospectiveSample` (compact classification/dedup/outcome); response includes `prospectiveSample` full summary; `summary.prospectiveSample` is the full contract; when A18a evidence fields are integrated `summary.evidenceProvenance` is extended with prospective counts/coverage/blockers; `summary.decisionSelection` (A18a) remains.
- `weekly_validation._load_decisions`: each row adds `evidenceClass`, `timingClass`, `verificationStatus`, `authoritativeVerified`, `prospectiveEligible`, `authoritativeProspectiveEligible`, `excludedFromEvidence`, `prospectiveSample`; return adds `evidenceClassCounts`, `prospectiveSample`, `authoritativeProspectiveSampleSufficient`, `authoritativeProspectiveEligibleCount`, retaining all existing keys.
- Readiness companion: `_prospective_decision_readiness` now uses `prospective_sample.analyze_decisions` for authoritative counts/sample/gate and includes `prospectiveSample`, `prospectiveCategoryCounts`, `sampleGroups`, `verifiedCoverage`, `authoritativeSample`, `reportedGradedWeeklyCount`, `assertionOnlyCount`; `gradedWeeklyCount`/`singleGameGradedCount` are authoritative distinct counts. `_form_readiness` blocks task 1 on insufficient authoritative sample / missing independently verified decisions and reports `authoritativeGradedWeeklyCount`, `reportedGradedWeeklyCount`, `authoritativeProspectiveEligibleCount`, `prospectiveSampleVersion`, categories, assertion-only count and `authoritativeSample`. `_task_prospective_decisions` includes the same fields. Provider minimal-decision unit tests remain supported (top-level evidence fields without an evidence payload are trusted for fixture providers while real rows always have evidence).

### OpenAPI and docs

- OpenAPI `components.schemas.ProspectiveSampleSummary` and `ProspectiveDecisionClassification` added additively; local `$ref` resolution checked; no HTTP paths changed.
- `README.md` adds “Prospective Lock-In sample and deduplication (A18c)”; `usage.md` adds reporting guidance.

## 4. Tests and exact commands/results

Pinned interpreter `/home/aether/Documents/fantasy/fantasy-projections/fantasy_projections/.venv/bin/python`; env `OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2 NUMEXPR_NUM_THREADS=2 TMPDIR=/tmp/opencode`; all write/probe tests ran on temporary DBs under `/tmp/opencode/a18c-*`. Dependency-composed temp copy `/tmp/opencode/a18c-integ` = frozen baseline + A13a + A17a + A18a + A19a + A18b + A11c (with minimal integration conflict resolution: A18a/A19a lock-in ID coexistence per A18b note, A11c `part-i-readiness` CLI additions, A19a usage bullet; A14a service/`__main__` omitted because A02a `periods` is outside this dependency set — A18b optional completion seam unchanged; `test_final_coverage.py` excluded from full-suite module list for the same reason; read-only main `implementation/` symlinked only in the temp copy for the predeclaration/Part II artifact tests).

### New A18c acceptance module (13 tests)

```sh
cd /tmp/opencode/a18c-integ
OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2 NUMEXPR_NUM_THREADS=2 TMPDIR=/tmp/opencode \
  /home/aether/Documents/fantasy/fantasy-projections/fantasy_projections/.venv/bin/python \
  -m unittest fantasy_projections.test_prospective_sample -v
```

Result: **Ran 13 tests in 0.218s — OK**. Coverage:

1. `test_post_tip_claimed_pretip_self_asserted_excluded_from_sample` — audit reproduction: post-tip actual record with claimed pre-tip time and self-selected `sleeper_verified` labels → `assertion_only`/`assertion_only_unverified`, retrospective timing, blockers `NOT_CONTEMPORANEOUS`/`RECORDED_AT_OR_AFTER_RELEVANT_CUTOFF`, reported graded count visible (1), authoritative counts 0, no real gate contamination, lock-in list/summary/evidenceProvenance annotations, saved IDs/times unchanged.
2. `test_honest_retrospective_real_pretip_local_and_exact_cutoffs` — honest retrospective (`retrospective_local`, assertionOnly false), real pre-tip local entry (`contemporaneous_local`, `preOutcomeEligible=true`, assertion-only label flagged, not authoritative), exact tipoff rejected at record (`ValueError`), exact deadline equality accepted but retrospective with `CLAIMED_AT_OR_AFTER_RELEVANT_CUTOFF`/`RECORDED_AT_OR_AFTER_RELEVANT_CUTOFF`, pre-outcome eligibility counts 1/0 authoritative.
3. `test_genuine_independently_dated_evidence_imported_later_and_future` — genuine evidence observed pre-cutoff imported/attached later → independently verified contemporaneous, authoritative pre-outcome + authoritative grade, authoritative sample 1; synthesized independent retrospective observation after cutoff → `independently_verified_retrospective`/retrospective group excluded; future claim rejected `CLAIMED_DECISION_AFTER_RECORD`; labelled future `scheduled_plan` accepted/excluded; report read before decision marks all rows blocked `FINALIZATION_BEFORE_DECISION` with authoritative 0 and blocker in sample; every saved row still graded/present.
4. `test_synthetic_fixture_evidence_never_enters_authoritative_gate` — imported record with `detail.fixture=true` attached → `excluded_fixture`/`SYNTHETIC_FIXTURE_RECORD`; labelled fixture → `excluded_fixture`; zero authoritative counts even under lowered mocked thresholds; lock-in summary confirms.
5. `test_canonical_dedup_revisions_rosters_and_identity_isolation` — 6 rows across revisions/cross-roster/same-group different scoring config/different league/different season; total 6 vs 4 canonical groups vs duplicate reasons (player-week, different scoring configuration, roster player-week, player-game); authoritative weekly/single distinct 1 despite roster duplicate; different league/season group keys isolated; scoring config keys differ; lock-in summary before/after finalize reflects stored results and distinct canonical groups/authoritative events.
6. `test_legacy_row_readable_and_excluded_from_authoritative_sample` — old row without evidence table entry readable/gradeable as `legacy_unverified`, excluded from authoritative sample, duplicate group selection works.
7. `test_pending_unknown_and_provisional_outcomes_classified` — unverified discipline weights → `pending_provisional` gradeable non-authoritative; missing final → pending/missing or unknown; blank status → `pending_unknown_or_incomplete`; gradeable distinct decisions/cases counts and sample blockers exposed.
8. `test_zero_and_insufficient_real_sample_exposed` — empty log → available, 0 decisions, explicit `NO_REAL_RECORDED_DECISIONS` + `INSUFFICIENT_PROSPECTIVE_EVIDENCE`, sufficient false in report and lock-in summary.
9. `test_gate_requires_authoritative_sample_not_self_reported_rows` — with lowered requirements, two graded self-reported/local rows do not satisfy gate (`authoritativeGradedWeeklyCount=0`, `NO_AUTHORITATIVE_VERIFIED_CONTEMPORANEOUS_DECISIONS`); attaching genuine evidence to one yields authoritative distinct 1 and `sample.sufficient=true`; `evaluate_gate` consumes authoritative sample only (self-reported report fails gate).
10. `test_normal_record_list_finalize_cli_and_weekly_validation_summary` — normal record/finalize/list + idempotent re-finalize + CLI `lock-in list` JSON + `weekly_validation._load_decisions` prospective fields.
11. `test_direct_analyze_requirements_and_shape` — direct `analyze_decisions` contract shape/requirements path excludes self-reported.
12. `test_readiness_gate_excludes_retrospective_and_counts_authoritative` — A11c readiness probe excludes retrospective graded row (authoritative 0, reported 1, blockers), `_form_readiness` not real-evidence-ready; genuine evidence adds authoritative 1 while sample remains insufficient at real thresholds.
13. `test_restored_baseline_db_zero_real_sample` — read-only baseline DB copy: 0 decisions, authoritative 0, insufficient sample with `NO_REAL_RECORDED_DECISIONS`.

### Targeted dependency + A18c regression (86 tests)

```sh
cd /tmp/opencode/a18c-integ
OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2 NUMEXPR_NUM_THREADS=2 TMPDIR=/tmp/opencode \
  /home/aether/Documents/fantasy/fantasy-projections/fantasy_projections/.venv/bin/python \
  -m unittest fantasy_projections.test_prospective_sample \
  fantasy_projections.test_lock_in_evidence fantasy_projections.test_finalization_asof \
  fantasy_projections.test_game_set_coverage \
  fantasy_projections.test_projections.LockInDecisionTest \
  fantasy_projections.test_form_replay.DecisionAuditTest \
  fantasy_projections.test_form_replay.WeeklyEventTest \
  fantasy_projections.test_readiness.ReadinessReportTest.test_prospective_decision_provider_exclusions_and_projection -v
```

Result: **Ran 86 tests in 5.603s — OK** (all dependency suites plus new module and readiness provider test).

### Full suite (dependency-composed temp copy, main implementation symlinked read-only)

```sh
cd /tmp/opencode/a18c-integ
mods=$(ls fantasy_projections/test_*.py | sed 's#/#.#g; s#\.py$##' | tr '\n' ' ')
OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2 NUMEXPR_NUM_THREADS=2 TMPDIR=/tmp/opencode \
  /home/aether/Documents/fantasy/fantasy-projections/fantasy_projections/.venv/bin/python \
  -m unittest $mods -v
```

Result: **Ran 582 tests in 58.490s — 581 passed, 1 failure**:

- `test_readiness.ReadinessContractConsumerTest.test_revision_interval_resolution_and_origin_counts` — pre-existing dependency-composition incompatibility between A11c's test and A13a: the test asserts `readiness.consume_revisions(con, ...)["integrated"] is False` when no providers are passed, but in the integrated tree A13a's `revision_store` is present so readiness auto-detects/integrates it (`integrated=True`). This assertion is independent of A18c (our companion patch does not touch `consume_revisions` or provider auto-detection); the baseline-confirmed stripped-environment gaps from A18b/A19a (predeclaration hash and missing Part II artifacts) were eliminated in this run by the temp read-only main `implementation/` symlink. A14a's `test_final_coverage.py` was excluded from the module list because A02a `periods` is outside this dependency composition.

### Compile, OpenAPI, patch apply and baseline integrity

```sh
cd <track>
/home/aether/Documents/fantasy/fantasy-projections/fantasy_projections/.venv/bin/python -m py_compile \
  fantasy_projections/prospective_sample.py fantasy_projections/test_prospective_sample.py \
  fantasy_projections/form_replay.py fantasy_projections/lock_in.py fantasy_projections/weekly_validation.py
# exit 0

# OpenAPI parse + local ref validation on track file:
# openapi 3.1.0 schemas 29 local_refs 51 ok (ProspectiveSampleSummary + ProspectiveDecisionClassification present)

# Patch apply check against fresh baseline copy:
patch -p1 --dry-run < implementation/goal-corrective-a18c-patch-20261222T113112Z.diff  # all 8 files clean
patch -p1 < implementation/goal-corrective-a18c-patch-20261222T113112Z.diff
cmp <track-file> <applied-baseline-copy-file>  # all 8 byte-identical
py_compile applied copy  # OK
```

Baseline/main database integrity after all work (unchanged, match `BASELINE.json`):

- Main DB `/home/aether/Documents/fantasy/fantasy-projections/data/player-projections.sqlite3`: SHA-256 `9db32d971b175486f56f3b6ee711ff2df8b60e0a9b5e7d18ce0d271f95474a03`, 77,225,984 bytes.
- Baseline DB `.../fantasy-projections-baseline-goal-corrective-20261221-022627/data/player-projections.sqlite3`: SHA-256 `28b9d07a1a2c5fe6a1c858c5ba2374b116fd650cbea5a48286b108bc3926a1c7`, 77,225,984 bytes.
- Baseline `MANIFEST.sha256` verified (`sha256sum -c` passed).

### Shared dependency fixture integrity

Verified unchanged with `sha256sum -c SHA256SUMS` in shared root and `fixtures/{a18a,a17a,a19a,a11c}` (all `OK`). Key dependency hashes: A18a `decision_evidence_shape.json` `b5d6a41b…`, `evidence_records_fixture.json` `85953b58…`, `reproduction_fixture.json` `2b1e7ea1…`; A17a `result_evidence_fixture.json` `801bbc3a…`; A19a `game_set_coverage_fixture.json` `1d002c0a…`; A11c `readiness_contract.json`/`readiness_summary.json` verified by root manifest.

## 5. Real coverage, limitations and blockers

- **Genuine real decision sample:** restored read-only baseline DB has `lock_in_decisions=0`, `lock_in_decision_results=0`, `lock_in_decision_evidence=0`, `lock_in_evidence_records=0`; `form_replay.prospective_report` returns available, 0 decisions, authoritative weekly/single 0, `sample.sufficient=false`, blockers `NO_REAL_RECORDED_DECISIONS` + `INSUFFICIENT_PROSPECTIVE_EVIDENCE`. No synthetic/fixture/probe row was imported into any real evidence DB; all tests/probes used temp DBs only.
- **No blockers for A18c scope.** The only full-suite failure is the pre-existing A11c/A13a dependency-composition test assertion described above; not caused by A18c logic (our companion patch leaves `consume_revisions` untouched) and reproduced by the integrated dependency tree.
- **Snapshot/scoring/coverage dependencies:** A18c's authoritative gate requires A18a evidence + A18b authoritative outcome/scoring classification + A19a coverage; when dependency modules are absent (baseline+A18c alone), new tests are designed to run only in the composed integration copy (same convention as A18b/A19a); minimal provider-fixture dicts without evidence payloads are supported for A11c unit tests while real rows always carry evidence.
- **A14a final completion:** optional verified-completion tables are consumed by A18b's resolver; A18c's authoritative grade requires A18b's authoritative classification so late-observed completions remain pending/not authoritative until available.
- **No live authoritative evidence ingestion** exists in this track (A11/A11c ownership); real sample stays insufficient until genuine stable-ID observations observed before the relevant cutoff are imported/attached.

## 6. Apply and integration instructions

### Apply order

1. Apply frozen baseline dependency patches in dependency order: **A13a** (revision store), **A17a** (result evidence), **A18a** (decision evidence/recording/schema v2), **A19a** (game-set coverage), optional **A14a** (final coverage; A02a periods/service merge per its report), **A18b** (as-of finalization), **A11c** (readiness + fixtures + CLI). Resolve shared-file conflicts per the dependency reports (notably A18a/A19a baseline decision-ID coexistence: use baseline identity hash for default derived-season/matchup decisions and extended identity for explicit season/matchup/case/revision; A19a/A18b/A11c `__main__.py`/README/usage merges).
2. Apply the A18c main patch (baseline-relative, owned A18c slice only):

```sh
cd /path/to/writable-integration-root
patch -p1 < <A18c-track>/implementation/goal-corrective-a18c-patch-20261222T113112Z.diff
```

3. Apply the A11c-readiness companion patch (against A11c's `readiness.py`):

```sh
cd /path/to/writable-integration-root
patch -p1 < <A18c-track>/implementation/goal-corrective-a18c-readiness-companion-20261222T113112Z.diff
```

### Shared-file merge notes (coordinator)

- **`form_replay.py`:** merge import line to keep `final_resolution` (A18b), `game_sets` (A19a) and add `prospective_sample`; replace `prospective_report` wholesale with A18c version; add `_prospective_gate_summary` and `prospectiveSample` keys in `evaluate_gate`; append limitation string in `run_replay`. Dependencies do not otherwise change the A18c-touched contexts.
- **`lock_in.py`:** add `prospective_sample` to existing import line; merge `_summary` signature/`prospective_summary` argument and wrap its return dict with `prospective_sample.add_to_lock_in_summary(summary, prospective_summary)` while preserving A18a evidence counts, A18b scoring/outcome counts and A19a coverage counts; in `list_decisions` keep A18a `_decision_with_evidence` + `decisionSelection`, A19a `_decision_coverage_view`/`_result_coverage_view`, A18b result evidence/scoring overlay and add `annotated, prospective_summary = prospective_sample.annotate_decisions(decisions, db=db)`, return `decisions: annotated`, `summary: _summary(annotated, prospective_summary=prospective_summary)`, `prospectiveSample: prospective_summary` alongside `decisionSelection`. Do not alter `record` identity/odds hashing or result persistence.
- **`weekly_validation.py`:** add the A18c fields to `_load_decisions` while retaining A19a coverage fields (`**coverage_fields`, `coverageStatus`, `gameSetCoverage`, etc.); add `prospectiveSample`/`authoritativeProspectiveSampleSufficient`/`authoritativeProspectiveEligibleCount` to the return.
- **`openapi.json`:** add `ProspectiveDecisionClassification` and `ProspectiveSampleSummary` component schemas after the A18a/A19a/A18b schemas; no refs/paths changed.
- **`README.md`/`usage.md`:** keep A18a/A19a/A18b/A11c sections and add the A18c section/bullet.
- **Readiness companion:** modifies only `fantasy_projections/readiness.py` (A11c file); if coordination prefers readiness changes in the A11c file at merge time, apply companion as shown above. The A18c main test module imports readiness lazily and skips that test if readiness is absent so it remains usable before A11c merge.

### Verification after merge

Run the targeted 86-test command and full suite from §4 on the writable integration/restored temp DB. Confirm `form_replay.prospective_report` still returns explicit insufficient sample on the restored baseline DB (`NO_REAL_RECORDED_DECISIONS` + `INSUFFICIENT_PROSPECTIVE_EVIDENCE`), no synthetic/fixture IDs were imported, saved decision IDs/odds/results are unchanged, and strict Lock-In/Doubtful-Out zero/bonuses/refresh/pruning/raw-PBP/default-inactive invariants remain untouched.

## 7. Final hashes and cleanup

- Main patch `implementation/goal-corrective-a18c-patch-20261222T113112Z.diff`: SHA-256 `5d08d9f0c738fa39ac36c975a99536b8e732790985dd83e2385154a5c0a1ec76` (3,662 lines, 177,944 bytes).
- Readiness companion `implementation/goal-corrective-a18c-readiness-companion-20261222T113112Z.diff`: SHA-256 `6b91b329af7b1f3fdafa7ff8c6d3f3ad3e6b1012f400628643630ed9d5621a0b` (206 lines, 11,179 bytes).
- Track file hashes at handoff (see `sha256sum` in §1 and final track state): `prospective_sample.py c7fcf262…`, `test_prospective_sample.py 430bb66e…`, `form_replay.py 8ab9f65c…`, `lock_in.py f2f37501…`, `weekly_validation.py 452099ae…`, `openapi.json 2fd1293e…`, `README.md 0df7a900…`, `usage.md ffdfb603…`.
- All `/tmp/opencode/a18c-*` scratch copies, probe scripts, logs and patched copies were removed after verification; no `/tmp/opencode/a18c-*` remains. Track `data` symlink was not written; main/baseline/shared/plan files were not written.
