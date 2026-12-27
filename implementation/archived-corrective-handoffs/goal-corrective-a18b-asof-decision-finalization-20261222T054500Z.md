# Goal Corrective A18b — As-of decision finalization

- **Assignment:** A18b — As-of decision finalization (corrective audit A18), [brief](../../../../plan/corrective-audit/decision-provenance-and-finalization.md).
- **Track (only writable area):** `/home/aether/Documents/fantasy/fantasy-projections/fantasy_projections/subagent_work/fantasy-projections-track-goal-corrective-a18b-20261221-022627`
- **Baseline (read-only):** `/home/aether/Documents/fantasy/fantasy-projections/fantasy_projections/subagent_work/fantasy-projections-baseline-goal-corrective-20261221-022627` (`runStamp=20261221-022627`, frozen `2026-12-21T02:26:27.950870+00:00`)
- **Report timestamp:** `2026-12-22T05:45:00Z` (`20261222T054500Z`)
- **Status:** A18b scope implemented and tested against the dependency-composed temporary integration copy (A13a + A17a + A18a + A19a, with A14a completion seam fixture-tested). No production/main/baseline DB was written; no model/scoring default changed or activated; no synthetic fixture was imported into a real evidence gate. A17b, A18c and A11c consumption is handoff, not merged here.
- **Unified patch:** `implementation/goal-corrective-a18b-patch-20261222-054500Z.diff` (180,658 bytes, 3,273 diff lines, SHA-256 `c4e497775cf0af16931ea8d7e0b46f48c435cd00c3ecbf229f180a1c70e91a95`), baseline-relative, owned A18b slice only (excludes dependencies, `implementation/`, `data/`, `__pycache__/`, artifacts and baseline harness metadata).

## 1. Scope and deliverables

Owned and implemented:

1. **One shared live/replay final resolver** (`fantasy_projections/final_resolution.py`, `resolverVersion = "a18b-final-resolution-1"`): `resolve_final_game(db, decision, game_input, now_iso, *, schedule_resolver=None, appearance_loader=None)` is used by `lock_in.resolve_game_final`/`lock_in.finalize` and by `form_replay.replay_resolve_game_final`/`form_replay.grade_decision`.
2. **Meaningful finalization cutoff (`now_iso`)**:
   - appearance bytes resolved through the A13a `revision_store.RevisionResolver` at `now_iso` (`resolve_appearance_at`), never today's current row when simulating an earlier grade;
   - actual schedule/boundary resolution through `schedule.resolve_game(..., actual=True, as_of=now_iso)`;
   - A14a `final_game_coverage`/`final_player_coverage` verified-completion timestamp (`final_known_from`) honored when present (optional schema check; absent schemas fall back to the appearance observation timestamp);
   - results before verified completion/observation are `pending`; a superseded revision is used while a later correction is not yet observable; a corrected result is appended only when the correction's later availability is reached;
   - revision provenance in the payload is restricted to what was observable at the cutoff (`knownUntil` after the cutoff and later superseded-revision counts never leak into an earlier payload), so re-reading an earlier cutoff stays idempotent.
3. **Future decisions/evidence rejection**:
   - live `lock_in.finalize` and replay `form_replay.grade_decision` raise `FinalizationCutoffError` (`ValueError` subclass) with `code="FINALIZATION_BEFORE_DECISION"` when `now_iso < decisionAt`, and `code="FINALIZATION_BEFORE_EVIDENCE_OBSERVATION"` when linked A18a evidence `observedAt > now_iso`; `resolve_final_game` performs the same validation;
   - A18a recording/import future-claim and future-observation rejections are consumed unchanged (`CLAIMED_DECISION_AFTER_RECORD`, `EVIDENCE_OBSERVED_IN_FUTURE`, `EVIDENCE_OBSERVED_AFTER_LOCAL_RECORD`).
4. **Corrected outcome/eligibility and scoring status via A17a**:
   - `result_evidence.classify_result` classifies every resolved appearance (`verified_played`/`verified_dnp`/`unknown_incomplete`/`corrupt_contradictory`/`missing_final`);
   - only `verified_played` + `verified_complete` + finite `authoritativeFpts` grades authoritatively (`gradeStatus: "graded"`, strict `FPTS > scoreToBeat` beat);
   - unverified required discipline is `pending` with `reason: "scoring_provisional"` and `provisionalFpts`/`computedFpts` diagnostic only, `authoritativeFpts: null`, `outcomeAuthoritative: false`; invalid/unsupported scoring is `pending`/`scoring_unavailable`;
   - unknown/blank/corrupt/missing rows stay pending/unavailable (replay's old `ambiguous_eligibility` exclusion is corrected to `pending_final`/`outcome_evidence_unavailable`; existing `DecisionAuditTest` expectation updated);
   - verified DNP (`dnp/dnd/inactive/nwt/out`, including `OUT`) is excluded `non_appearance` and never scored zero; official Doubtful/Out `official_status_zero` stays a forecast status rule and never makes a status-zero-only decision wait on a missing final or become an eligible opportunity against a negative score;
   - same-week pending/verified and verified cross-week reschedule semantics remain consistent with A19a coverage and saved decision eligibility evidence.
5. **A18a provenance integration and explicit status**: results expose `decisionEvidence` (claimed decision time, actual record time, evidence class/timing/verification, retrospective/contemporaneous/self-reported/legacy flags, prospective eligibility, evidence revision/record IDs) plus A18a top-level evidence fields remain additive. Old decisions without evidence or pre-A18b stored results stay readable and gradeable as `legacy_unverified`/`retrospective_local` with explicit status; original decision rows, evidence revisions, odds and prior results are never rewritten.
6. **Append-only idempotency preserved**: `_results_equivalent` compares pre-A18b stored payloads with the A18b additive keys stripped, so re-finalizing an unchanged baseline/legacy result does not append a duplicate row and leaves stored bytes untouched; results written by A18b compare in full, and corrected evidence appends a new result as of later availability.
7. **Result API/docs**: additive top-level `resolverVersion`, `responseSemantics`, `decisionEvidence`, `outcomeEvidenceSummary`, `scoringEvidenceSummary`; additive per-game `resultState`, `outcomeEvidence`, `scoringEvidence`, `scoringStatus`, `scoringReason`, `gradeAvailability`, `gradeStatus`, `outcomeAuthoritative`, `authoritative`, `authoritativeFpts`, `provisionalFpts`, `computedFpts`, `appearancePresent`, `appearanceResolutionStatus`/`Reason`, `appearanceKnownFrom`/`KnownUntil`, `appearanceRevisionId`, `appearanceBodySha256`, `appearanceSource`, `appearanceVerified`, `observationPending`, `verifiedCompletion`, `completionPending`, `finalRevision`, `dateChanged`/`weekChanged`/`tipoffChanged`, `sameWeekVerifiedMove`, `crossWeekVerifiedMove`, `moveVerified`, `ambiguousEligibility`; `lock_in.list_decisions` summary adds `scoringStatusCounts`/`outcomeStateCounts` and overlays `decisionEvidence`/evidence summaries on listed result views without mutating stored rows; README/usage document the behavior.

Explicitly preserved / untouched:

- Strict Lock-In rule `FPTS > (scoreToBeat)`, ties not beats; Sleeper bonuses/double-double/triple-double scoring via A17a `model.score` config; official Doubtful/Out zero; refresh-on-request; pruning off by default; raw play-by-play temporary-only; default forecasts and all experimental candidates inactive.
- `lock_in_decisions`, `lock_in_decision_results` and A18a evidence table shapes/migrations are unchanged (no new schema/migration in A18b).
- `form_replay.prospective_report` gates/deduplication were **not** modified (A18c owns them); A18b only changes the shared grader payload it calls.
- `scorecard.py` was **not** modified here (A17b owns consumer integration); A18b publishes the shared `resolve_appearance_at`/`final_completion_at`/`outcome_evidence_summary` seam for A17b to reuse.

### Baseline and changed files (patch scope, 8 files)

| File | Change | SHA-256 (track) |
| --- | --- | --- |
| `fantasy_projections/final_resolution.py` (new) | Shared as-of resolver, cutoff validation, A13a appearance resolution, A14a completion check, A17a outcome/scoring summary, canonical additive-key view | `77f70ef9df28fd13ef40f2626ffa373e3392397ac2d57e0c5cef6bc148b48d81` |
| `fantasy_projections/lock_in.py` | `resolve_game_final` delegates to shared resolver; cutoff validation; entry/result evidence+scoring fields; provisional/unavailable pending gating; legacy idempotent comparison; summary/list additive views | `a16bc553102e71ecdf012008611db1ddf7c0ab47cf99f373fd8411d4c5e6c977` |
| `fantasy_projections/form_replay.py` | `replay_resolve_game_final` delegates to shared resolver; `grade_decision` cutoff validation and evidence/scoring fields; corrected pending/provisional payload semantics; additive payload evidence | `e5f7de74474219e5db32e767a7312f33873b7a91f7b236e743ce223ad4e7f4a3` |
| `fantasy_projections/test_finalization_asof.py` (new) | 11-test A18b acceptance suite | `9822e982172d4aa627585ff4306b4a8e678528a1c951eb473c93473cca4ee05e` |
| `fantasy_projections/test_projections.py` | 3 existing schedule/clock fixture rows now carry explicit `status="played"` (A17a requires status evidence; previously omitted status was implicitly treated as played) | `26e5f98d051dc77a96fca0c5c6d5b5c03cba77068e98618149a4b74aa8b141a1` |
| `fantasy_projections/test_form_replay.py` | Existing unknown/blank appearance expectation corrected from excluded `ambiguous_eligibility` to pending `pending_final` (A17a outcome semantics) | `68f9c5292ed972254c1b9ef107ccedcef832f73a5c5c41b489bddf5ad07567f5` |
| `README.md` | Additive “As-of Lock-In finalization (A18b)” section | `4b151f4f503d92b770a8fabbfd675b225b1ed7835d22fc02fd7786d5a1850895` |
| `usage.md` | Additive Lock-In finalization reporting bullet | `d6e8f99d9ba28774dd11d5418ea81876ab4087b55a701c540f1f1fbc92dca72e` |

Unified patch SHA-256: `c4e497775cf0af16931ea8d7e0b46f48c435cd00c3ecbf229f180a1c70e91a95`. `patch -p1 --dry-run` and `patch -p1` against a fresh copy of the frozen baseline applied all 8 files cleanly; applied files were byte-identical to the track (`cmp` all 8) and `py_compile` passed on the applied copy.

No schema change or new shared fixture was published by A18b (A18b consumes A18a/A17a/A19a contracts). Shared fixtures verified unchanged with `sha256sum -c SHA256SUMS` in `fixtures/a18a`, `fixtures/a17a`, `fixtures/a19a`; key hashes: a18a `decision_evidence_shape.json b5d6a41b…`, `evidence_records_fixture.json 85953b58…`, `reproduction_fixture.json 2b1e7ea1…`; a17a `result_evidence_fixture.json 801bbc3a…`; a19a `game_set_coverage_fixture.json 1d002c0a…` (all `OK`).

## 2. Baseline reproduction (before) and A18b result (after)

### Before (read-only baseline code)

Temporary synthetic DB: saved snapshot `2026-12-10T10:00:00+00:00`, game `0022600901` tipoff `2026-12-10T23:00:00+00:00`, appearance final 25 points first known `2026-12-12T06:00:00+00:00`. Baseline outputs (exact script output recorded under `/tmp/opencode/a18b-repro`, cleaned after verification):

```json
{
  "asOf": "2026-12-10T13:00:00+00:00",
  "tipoff": "2026-12-10T23:00:00+00:00",
  "appearanceKnownFrom": "2026-12-12T06:00:00+00:00",
  "baselineStatus": "played",
  "baselinePlayed": true,
  "baselineRealizedFpts": 25.0,
  "baselineBeat": true,
  "baselineSource": "official_final_appearance"
}
```

Parallel replay resolver at the same `2026-12-10T13:00:00+00:00` cutoff also returned `status="played"`, `realizedFpts=25.0`, `beat=true`, `appearancePresent=true`; `lock_in.finalize(now="2026-12-10T13:00:00+00:00")` returned `gradeStatus="graded"`, `reason="graded"`, `beat=true`, `realizedBestFpts=25.0`, `recordedAt="2026-12-10T13:00:00.000000+00:00"`. This reproduces the audit finding: the final observed Dec 12 leaked into a Dec 10 13:00 pre-tip grade.

Second baseline reproduction: schedule revision 1 known Dec 9 (week 8, Dec 10), revision 2 known Dec 13 (verified week 9, Dec 12). `schedule.resolve_game(..., actual=True, as_of="2026-12-10T13:00:00+00:00")` correctly returned week 8 / `sleeper_matchup_calendar`, but baseline `lock_in.resolve_game_final` ignored the supplied finalization cutoff and returned `resolvedWeek: 9` / revision source `nba_official_record` (latest schedule revision).

### After (A18b track slice integrated on A13a + A17a + A18a + A19a temp copy)

Same inputs at the same cutoff:

```json
{
  "asOf": "2026-12-10T13:00:00+00:00",
  "tipoff": "2026-12-10T23:00:00+00:00",
  "appearanceKnownFrom": "2026-12-12T06:00:00+00:00",
  "baselineStatus": "unknown",
  "baselinePlayed": null,
  "baselineRealizedFpts": null,
  "baselineBeat": null,
  "baselineSource": null
}
```

`replay_resolve_game_final` returned `status="unknown"`, `realizedFpts=null`, `beat=null`, `appearancePresent=false`; `lock_in.finalize(now="2026-12-10T13:00:00+00:00")` returned `gradeStatus="pending"`, `reason="pending_final"`, `beat=null`, `realizedBestFpts=null`, `recordedAt="2026-12-10T13:00:00.000000+00:00"`; at/after `2026-12-12T06:00:00+00:00` it grades `graded`, 25.0 FPTS, winning. The schedule reproduction after A18b returned `lockInResolverResolvedWeek: 8`, `lockInResolverRevisionSource: "sleeper_matchup_calendar"` at `2026-12-10T13:00:00+00:00` (and revision 2/week 9 is only used at `2026-12-14T12:00:00+00:00`).

Restored baseline DB probe (byte copy under `/tmp/opencode/a18b-restored`, then removed): `appearances=42,546`, `appearance_revisions=70,010`, `lock_in_decisions=0`, `lock_in_decision_results=0`, `lock_in_decision_evidence=0`, `lock_in_evidence_records=0`; `form_replay.prospective_report` returned `available=true`, `decisionCount=0`, `independentDecisionCount=0`, `gradedWeeklyCount=0`, `sample.sufficient=false`, `sample.blocker="INSUFFICIENT_PROSPECTIVE_EVIDENCE"`. Genuine decision sample status is **insufficient / 0 verified real decisions**; no real evidence claim is made.

## 3. Resolver/API contract

### Shared module (`fantasy_projections/final_resolution.py`)

- Constants: `RESOLVER_VERSION = "a18b-final-resolution-1"`, `AS_OF_SEMANTICS` (`appearanceRevisionResolver: "a13a-revision-store-1"`, `outcomeClassifier: "result-evidence-1"`, `scheduleResolution: "actual_as_of_cutoff"`, `staleResultPolicy: "append_only_revision_at_later_availability"`), `ADDITIVE_RESULT_KEYS`, `ADDITIVE_GAME_KEYS`.
- `parse_finalization_cutoff(value)`: timezone-qualified ISO → aware UTC datetime (rejects naive/invalid).
- `validate_finalization_cutoff(db, decision, now_iso)`: rejects future `decisionAt` (`FINALIZATION_BEFORE_DECISION`) and linked evidence with `observedAt > cutoff` (`FINALIZATION_BEFORE_EVIDENCE_OBSERVATION`), reading A18a evidence summaries and `lock_in_evidence_records`; retrospective recorded-at-later rows remain gradeable as retrospective evidence.
- `decision_evidence_summary(decision)`: compact A18a claimed/actual/evidence-class/timing/verification/retrospective/legacy/prospective status (safe for raw dicts: missing evidence → `legacy_unverified`/`unknown_legacy`, `legacy: true`).
- `outcome_evidence_summary(classification)` / `scoring_evidence_summary(game_results)`: JSON-safe A17a result/scoring/availability summary (authoritative/provisional/unavailable/pending IDs, counts).
- `resolve_appearance_at(db, game_ids, player_ids, as_of, *, resolver=None)`: A13a `RevisionResolver` as-of revision lookup over candidate IDs (verified renamed ID then requested ID), returns `status` (`available`/`future_unknown`/`missing`/`expired`/`corrupt`), body, `knownFrom`/`knownUntil`, `revisionId`, `bodySha256`, source/verified/legacy/backdated/current and first-known/expired history; raw corrupt-current fallback marks `corrupt` with `decodeError`; never falls back to a future revision.
- `final_completion_at(db, game_id, player_id, as_of)`: when A14a `final_game_coverage` tables exist, requires `verified_final=1` (not stale), `final_known_from <= as_of` and available player status; otherwise returns non-blocking “not checked”; missing tables/rows do not break older schemas/tests.
- `resolve_final_game(...)`: combines schedule `as_of=now_iso`, appearance revision resolution, optional A14a completion, A17a classification, timing/identity/reschedule computations, provisional/authoritative scoring split, and returns the superset of live `resolve_game_final` and replay `replay_resolve_game_final` fields (including `finalRevision` restricted to revisions observable at the cutoff). `now_iso` is not stored in the payload, preserving idempotency.
- `canonical_result_view(payload, *, strip_a18b=False)`: canonical JSON view for idempotency comparison; strip mode removes additive A18b top-level/per-game/flag/provenance keys for pre-A18b stored results.

### API behavior

- `lock_in.resolve_game_final(db, decision, game_input, now_iso)` delegates to `final_resolution.resolve_final_game`; custom `resolver=` passed to `finalize` still overrides and is treated as authoritative unless it supplies explicit `outcomeAuthoritative`/scoring status.
- `lock_in.finalize(db, decision_id, *, now=None, resolver=None)`: validates cutoff before grading; result payload includes shared resolver+evidence/scoring fields; `gradeStatus` gating for provisional/unavailable scoring and status-zero-only decisions; `_results_equivalent` idempotency; output preserves all A18a evidence fields and A19a coverage fields when integrated; `decision` remains immutable (same ID/week/gameIds/odds/gameInputs/recordedAt).
- `form_replay.replay_resolve_game_final(db, decision, game_input, now_iso, *, schedule_resolver=None, appearance_loader=None)`: delegates to the shared resolver (custom schedule resolver/appearance loader still supported for test injection); no longer reads current appearance bytes without `now_iso`.
- `form_replay.grade_decision(...)`: validates cutoff, merges shared resolver evidence/scoring fields into replay entries, and `decision_finalize_payload` treats unknown/blank as pending (`pending_final`; corrupt as `outcome_evidence_unavailable`), provisional discipline as `pending`/`scoring_provisional`, unavailable scoring as `pending`/`scoring_unavailable`, exposes additive evidence/scoring summaries; `_excluded_decision_payload` adds `resolverVersion`/`responseSemantics`/`decisionEvidence`.
- `lock_in.list_decisions`: unchanged decision/results ordering; listed result views additively overlay `decisionEvidence`, `outcomeEvidenceSummary`, `scoringEvidenceSummary`, `resolverVersion` when absent from legacy stored payloads; summary adds `scoringStatusCounts`/`outcomeStateCounts` without changing existing keys/values.

### Schema/CLI

- No schema/migration/OpenAPI change required in A18b (A18a evidence tables/schema v2 and A13a revision sidecars are consumed; A18b adds no tables/columns).
- No new CLI flags; existing `lock-in record/list/finalize` work unchanged, and CLI `finalize` uses real local UTC `now` while API `finalize(now=...)`/`resolve_game_final(..., now_iso)`/`grade_decision(now=...)` expose the cutoff.

## 4. Tests and verification

Pinned interpreter `/home/aether/Documents/fantasy/fantasy-projections/fantasy_projections/.venv/bin/python`; all Python commands with `OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2 NUMEXPR_NUM_THREADS=2 TMPDIR=/tmp/opencode`.

### Tests run in the dependency-composed temporary copy (`/tmp/opencode/a18b-integ`, removed after verification)

Composition: frozen baseline + A13a patch + A17a patch + A18a patch + A19a patch (with only the manual A18a/A19a lock_in coverage/docs integration conflict resolution; A14a final-coverage tables are optional and tested with an exact-schema fixture; temp copy was used for all tests/probes).

- **Targeted A18b + dependency regression suite (108 tests):**
  ```sh
  python -m unittest fantasy_projections.test_finalization_asof \
    fantasy_projections.test_projections.LockInDecisionTest \
    fantasy_projections.test_form_replay.DecisionAuditTest \
    fantasy_projections.test_form_replay.WeeklyEventTest \
    fantasy_projections.test_lock_in_evidence fantasy_projections.test_game_set_coverage \
    fantasy_projections.test_result_evidence fantasy_projections.test_revision_store
  ```
  Result: **Ran 108 tests in 5.931s — OK**.
- **New A18b module alone (11 tests):** `python -m unittest fantasy_projections.test_finalization_asof -v` → **Ran 11 tests in 0.090s — OK**. Coverage:
  1. `test_resolve_and_finalize_as_of_before_tipoff_and_final_known_from` — direct resolve, replay resolver, live finalize and replay grade as of before tipoff / before final `known_from` → pending; at known-from → played/25/winning; `resultState`/scoring authority fields exposed.
  2. `test_correction_earlier_revision_then_later_append_only_grade` — pending before final → earlier revision grade (20 tie, no beat) → later corrected final appended (25, beat); earlier read after correction still selects earlier revision; repeat finalize idempotent; immutable decision/odds/revisions preserved.
  3. `test_same_week_reschedule_pending_until_verified_revision_known` — scheduled-only reschedule pending in live+replay; official verified revision known later grades.
  4. `test_schedule_as_of_cross_week_reschedule_and_verified_completion` — revision 1 vs revision 2 schedule/week boundary as-of; early grade week 8/date Dec 10; later verified cross-week move excluded (`moved_outside_decision_week` live / `cross_week_move_excluded` replay), single game graded, original week/game IDs unchanged.
  5. `test_verified_completion_from_a14a_coverage_marks_pending` — exact A14a coverage schema fixture: final bytes visible at 06:00 but `final_known_from=12:00` → pending until 12:00, then graded.
  6. `test_future_decisions_and_evidence_are_rejected` — recording future claim, future evidence import, finalize/replay before decision, future-observed attached evidence rejection, and later retrospective independent evidence accepted/marked.
  7. `test_official_zero_and_verified_dnp_never_scored_as_played` — status-zero-only negative-score decision excluded `no_selected_games` without needing a final; verified `OUT` DNP excluded `non_appearance` with `verified_dnp`/`excluded_verified_nonappearance`, never zero; played with 0 minutes corrupt/pending not DNP.
  8. `test_unverified_discipline_is_provisional_not_authoritative` — real discipline weights: unverified discipline pending `scoring_provisional` with `provisionalFpts`, `authoritativeFpts=null`, not graded/beat in live and replay; verified discipline graded/appended; zero-discipline weights authoritative; unsupported weights pending `scoring_unavailable`/`unavailable_corrupt`.
  9. `test_cross_league_roster_season_scoring_identity_isolated` — same player/game in two leagues, two rosters, two seasons and different scoring weights; canonical group keys differ, finalize each with its own snapshot/scoring (25, 50, 12.5 FPTS), list filters isolated.
  10. `test_legacy_and_retrospective_decisions_readable_with_status_and_idempotent` — retrospective local decision explicit self-reported/unverified status; pre-A18b stored result lacking additive keys re-finalizes idempotently with stored bytes unchanged; legacy row without evidence readable/gradeable as `legacy_unverified`/`unknown_legacy`.
  11. `test_normal_record_list_finalize_replay_and_no_real_gate_contamination` — normal record/list/finalize + `form_replay.prospective_report` on temp DB; sample insufficient; zero evidence records imported; no synthetic records in real gates.
- **CLI normal entry probe (temp DB):** `lock-in record` → `lock-in finalize` → `lock-in list` with a played 25-point final returned `gradeStatus="graded"`, `beat=true`, `resolverVersion="a18b-final-resolution-1"`, `decisionEvidence.evidenceClass="retrospective_local"`, `games[0].resultState="verified_played"`, `scoringStatus="verified_complete"`, `gradeAvailability="authoritative"`, `outcomeAuthoritative=true`, summary graded=1.
- **Full suite (22 modules in the dependency-composed temp copy, including all dependency and A18b tests):**
  ```sh
  mods=$(ls fantasy_projections/test_*.py | sed 's#/#.#g; s#\.py$##' | tr '\n' ' ')
  python -m unittest $mods
  ```
  Result: **Ran 547 tests in 42.206s — FAILED (failures=1, errors=1)**; both are the known pre-existing stripped-baseline environment gaps (not A18b regressions):
  1. `test_form_replay.ReplayRunnerTest.test_run_replay_short_circuits_unavailable_holdout_without_fitting` — `predeclaration.sha256Matches` false because `implementation/part-1-task-1-predeclaration-20261219-180746.md` is absent from stripped baseline/track copies (reproduced on baseline by A17a/A19a/A18a reports).
  2. `test_ml_components_real.RealComponentsIntegrationTests.setUpClass` — missing copied Part II fitted head artifacts under `implementation/artifacts/part2/...` absent from stripped baseline (pre-existing baseline environment error).
- **Syntax:** `py_compile` passed for `final_resolution.py`, `lock_in.py`, `form_replay.py`, `test_finalization_asof.py`, `test_projections.py`, `test_form_replay.py` in both track and applied-baseline copy.
- **Patch apply check:** fresh baseline copy `/tmp/opencode/a18b-apply`, `patch -p1 --dry-run` and `patch -p1` applied all 8 files cleanly, all byte-identical to track, `py_compile` exit 0.
- **Baseline/main DB integrity:** baseline DB SHA-256 `28b9d07a1a2c5fe6a1c858c5ba2374b116fd650cbea5a48286b108bc3926a1c7` (77,225,984 bytes, matches `BASELINE.json.baselineDbSha256`); main DB raw SHA-256 `9db32d971b175486f56f3b6ee711ff2df8b60e0a9b5e7d18ce0d271f95474a03` (matches `mainDbRawSha256`); both verified unchanged after implementation/tests. Track `data` symlink was not written; all DB probes ran on `/tmp/opencode/a18b-*` copies and were removed after verification.

## 5. Real coverage, limitations and blockers

- **Genuine decision sample:** restored baseline DB has `lock_in_decisions=0`, `lock_in_decision_results=0`, `lock_in_decision_evidence=0`, `lock_in_evidence_records=0`; `form_replay.prospective_report` reports `available=true`, `decisionCount=0`, `independentDecisionCount=0`, `sample.sufficient=false`, blocker `INSUFFICIENT_PROSPECTIVE_EVIDENCE`. No synthetic fixture or probe record was written to a real evidence gate. All A18b tests/probes used temporary synthetic DBs.
- **No blockers for A18b scope.** Dependencies were consumed as published contracts. In the temp integration copy, A14a's `service.py`/`__main__.py` patch conflicted with earlier dependency patches, so the A14a final-coverage completion seam was verified against a minimal table with the exact A14a column names; A14a ingestion itself remains owned by A14a and was not reimplemented.
- **A18a/A19a integration observation (not part of the A18b patch):** the temp integration required resolving two dependency conflicts: (a) A18a extended decision ID fields vs A19a's baseline-stable decision ID golden fixture (default derived-season/matchup `decision` records must keep the baseline identity hash; explicit season/matchup/case/revision keeps extended identity, with legacy fallback checking stripped and full odds), and (b) A18a/A19a lock_in coverage/evidence merge and README/usage merge. The temporary merge used these resolutions only for testing; the A18b patch itself contains no A18a/A19a code.
- **A18b deliberate behavior corrections:** unknown/blank appearance rows are pending, not excluded `ambiguous_eligibility` in replay; three existing schedule tests now supply explicit `status="played"` on fixture appearance rows that previously omitted status (A17a requires documented status evidence); existing replay DecisionAudit expectation was updated accordingly.
- **No live authoritative evidence ingestion** exists in this track; A11c must import genuine dated evidence records and keep synthetic fixtures out of real gates. Old/legacy rows without trustworthy contemporaneous evidence remain gradeable with explicit retrospective/legacy status in result payloads.
- **scorecard.py** remains for A17b; A18b provides the shared as-of appearance/completion/classification helpers and does not mutate scorecard grades or scores.

## 6. Apply and integration instructions

### Apply order

1. Apply dependency patches first in the integration tree: **A13a** (`revision_store.py`, as-of resolver), **A17a** (`result_evidence.py`), **A18a** (`lock_in.py` evidence/recording/schema v2), **A19a** (`game_sets.py` coverage in lock_in/form_replay), and **A14a** (`final_coverage.py` verified completion tables; its service/`__main__` hunks merge per its own report).
2. Apply the A18b patch (baseline-relative, owned slice only):
   ```sh
   cd /path/to/writable-integration-root
   patch -p1 < <A18b-track>/implementation/goal-corrective-a18b-patch-20261222-054500Z.diff
   ```
3. Resolve shared-file conflict hunks as follows (A18b code assumes the dependency APIs above):
   - **`lock_in.py`**:
     - Keep A18a `record`/evidence helpers and A19a `_odds_for_games`/coverage helpers; add/keep `from . import final_resolution` alongside `game_sets, weekly`.
     - In `finalize`, keep A18a `evidence_fields`/`decision_view` and A19a coverage view overlay; merge our `final_resolution.validate_finalization_cutoff` call, entry scoring/evidence fields, top-level payload keys, and `_results_equivalent` comparison. `_canonical_result` must first strip A19a coverage additive keys (as A19a does) and then, when `strip_a18b=True`, call `final_resolution.canonical_result_view(..., strip_a18b=True)`; `_results_equivalent` compares pre-A18b stored results with `strip_a18b=True` and A18b-marked results in full.
     - In `_finalize_payload`, retain A19a `saved_coverage`/coverage_grading and A18b scoring gating/flags/reason codes/top-level evidence fields; keep `missing_ids` excluding `forecastBasis == "official_status_zero"`.
     - In `list_decisions`, retain A18a `_decision_with_evidence`/A19a `_result_coverage_view` and apply A18b `decisionEvidence`/scoring summary overlay on the result view (use `_decision_with_evidence` decision so A18a evidence status is preserved; baseline-only patch uses raw `_decision_dict`, which still yields `legacy_unverified` for raw rows).
   - **`form_replay.py`**:
     - Keep A19a coverage fields/`game_sets.grading_coverage` calls; replace only `replay_resolve_game_final` body with shared delegation, add `final_resolution` import, and merge A18b scoring/pending/evidence fields into `grade_decision`/`decision_finalize_payload`/`_excluded_decision_payload`.
     - For A19a `grading_coverage` after A17a pending semantics: `selected_pending_ids` should include all selected `status == "unknown"` games; `selected_missing_ids` should include only selected unknown games with `not appearancePresent`; `selected_excluded_ids` should not include unknown-incomplete appearance rows (they are pending, not excluded `ambiguous_eligibility`).
   - **`test_projections.py` / `test_form_replay.py`**: apply the small fixture/expectation updates; preserve A13a's existing test_projections change.
   - **`README.md` / `usage.md`**: keep A18a/A19a sections and add A18b section/bullet.
4. No DB migration is required by A18b; open through `service.connect()` as usual.

### Handoffs

- **A17b (scorecard/evaluation consumers):** consume `final_resolution.resolve_appearance_at` / `final_completion_at` / `outcome_evidence_summary` with `result_evidence.classify_result` in `scorecard._resolve_revision_outcome`/`_current_result_revision` so scorecard uses the same as-of appearance revision and authoritative/provisional split; do not read current appearance bytes without an as-of cutoff. Use `final_resolution` for `resolve_appearance_at` in place of scorecard's direct `appearances` query for finalization/as-of reads, and keep append-only history on corrections. `lock_in`/`form_replay` already share the resolver; `scorecard.py` was intentionally left to A17b to avoid duplicate conflicting integration.
- **A18c (prospective sample/deduplication):** `form_replay.prospective_report` remains yours (unchanged here). `grade_decision` now raises `FinalizationCutoffError` for future claimed decisions/evidence (reject them from prospective counts), and each graded payload exposes `decisionEvidence` (A18a evidence class/timing/verification/legacy/prospective blockers) and `outcomeEvidenceSummary`/`resultState`/`scoringStatus`/`gradeAvailability`; use these for authoritative gate eligibility, exclude retrospective/legacy/self-reported/fixture/partial records from authoritative counts, and report insufficient genuine samples (restored baseline real DB currently has 0 decisions). Note replay unknown/blank outcomes now grade `pending_final`, corrupt outcomes `pending`/`outcome_evidence_unavailable`, and unverified discipline `pending`/`scoring_provisional` — never count them as authoritative graded outcomes.
- **A11c (decision evidence integration):** import only genuine stable-ID authoritatively sourced evidence (`lock_in.import_evidence_batch`), attach late evidence append-only (`attach_evidence`), never import shared fixture records or fabricate clocks. Finalization rejects future-observed linked evidence at earlier cutoffs (`FINALIZATION_BEFORE_EVIDENCE_OBSERVATION`); evidence observed before the relevant decision cutoff remains `independently_verified_contemporaneous` even when imported later, and finalization as-of exposes that status in `decisionEvidence` without rewriting original decision/evidence revisions. Real sample is currently insufficient (0 verified real decisions).
