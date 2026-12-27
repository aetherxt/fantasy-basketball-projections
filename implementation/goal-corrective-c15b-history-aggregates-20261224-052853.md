# Goal Corrective C15b — Evidence-aware wider weekly highs and role/form summaries

- **Assignment:** C15b — Make wider weekly highs and role/form summaries respect
  scoring, minutes and completeness evidence. Brief:
  `plan/corrective-second-followup/c15b-history-aggregates.md`; audit:
  `implementation/audit-remaining-forecast-paths-20261223-171755.md#c15ac15b--history-membership-and-aggregates-are-inconsistent-with-scoring-evidence-high`.
- **Track (writable source/tests/docs/report):**
  `/home/aether/Documents/fantasy/fantasy-projections/fantasy_projections/subagent_work/fantasy-projections-track-goal-corrective-c15b-20261223-180348`
- **Baseline (read-only source):**
  `/home/aether/Documents/fantasy/fantasy-projections/fantasy_projections/subagent_work/fantasy-projections-baseline-goal-corrective-c-20261223-180348`
  (`runStamp=20261223-180348`, baseline DB SHA-256
  `0b3f8b7a8205bc03312904da81fcfafc675606450a8d447ca5ff39330f621987`).
- **Main raw DB SHA-256 (untouched):**
  `a5f342656247c9b13bef61624edf07a6d06453a551af69b5c4ab7b5f8128418e`
  (matches `BASELINE.json`; backup
  `data/backups/player-projections-main-backup-20261223-180348.sqlite3`
  SHA-256 `0b3f8b7a8205bc03312904da81fcfafc675606450a8d447ca5ff39330f621987`,
  unchanged before/after all commands).
- **Shared handoff root:**
  `/home/aether/Documents/fantasy/fantasy-projections/fantasy_projections/subagent_work/fantasy-projections-goal-corrective-c-shared-20261223-180348`
  (unique paths only: `fixtures/c15b/*`,
  `manifest/c15b-history-aggregates-manifest-20261224-051438.json*`).
- **Status:** Implemented and verified in the isolated track against synthetic
  temp-SQLite/in-memory fixtures. No main/plan/shared-existing edit, no
  production refresh, no schema migration, no scoring/default/activation
  change. Strict Lock-In `FPTS > scoreToBeat`, Sleeper bonuses, official
  Doubtful/Out zero, refresh-on-request, pruning off by default and
  raw-PBP temporary-only are unchanged. All fixtures are synthetic
  contract-only and never count as real evidence.
- **Focused patch:**
  `implementation/goal-corrective-c15b-patch-20261224-052853.diff`
  (9 files, `162671` bytes, SHA-256
  `45f379a6a40822bd5a24e75548d66d3e512a263e530ea0e8d62e7162b36fe860`);
  baseline-relative and `patch --dry-run -p1` applied all 9 files cleanly.

## 1. Scope and implementation

C15b owns `player_outputs.py`, `model.history` wider weekly/role aggregation,
the normal player-lookup form latest-game FPTS summary path, and the shared
evidence helper used by those aggregates. Last-N appearance membership and
thresholds remain C15a-owned; C15b consumes the shared result/scoring contract
and retains the wider cutoff pool.

### New shared helper (`fantasy_projections/history_aggregates.py`)

Contract version **`c15b-history-aggregates-1`**:

- `classify_aggregate_row(row, weights, *, final_coverage, player_id, source)`
  separates verified participation from score availability using the shared
  `result_evidence.classify_result` + `history_window.classify_history_row`
  contract:
  - `participation`: `verified_played`, `verified_dnp`, `pending_final`, or
    `unknown`. A verified played row retains known positive minutes, valid
    individual box counts and its chronological position even when required
    scoring fields are missing/invalid (e.g. missing `fgm`, negative stat
    field, unsupported scoring config) or discipline is unverified; a
    contradictory status/minutes/provenance row or C09-blocked/mismatched
    final remains unknown/pending and never becomes DNP or zero.
  - `scoreStatus`: `authoritative` (shared scorer, including verified posted
    total source when the shared classifier supports it), `provisional`
    (required discipline unverified), `unavailable` (explicit
    `scoreReason`/missing/invalid inputs) or `not_applicable` (DNP).
    Missing/invalid fields are never zero-filled or scored as zero.
  - `_final_coverage_block` consumes the existing B02/C09 as-of coverage
    shape (`completionPending`, `stale`, incomplete/failed/not_final/
    unverified, player coverage unavailable/status conflict, partial required
    player coverage, appearance-revision-later-than-final mismatch) and leaves
    cancelled/postponed/blocked rows pending with null minutes/FPTS.
- `select_restrictions_at(events, as_of)` honours C17-style selected-version
  availability metadata (`availableFrom`/`availableUntil`/`knownUntil`/
  `claimedKnownFrom`/`provenanceStatus`/`revisionId`), excludes
  `legacy_unknown_time`, resolves multiple versions of the same documented
  key to the latest version available at the cutoff, and passes metadata-free
  events through the existing timestamped `knownFrom` rule. This composes
  with C17's `player_outputs.normalize_restrictions` without duplicating event
  storage/writers.
- `lookup_final_coverage(db, as_of, game_ids)` reuses
  `history_window._final_coverage_lookup` read-only for the wider row set;
  explicit `final_coverage` mappings remain supported for contract probes and
  callers without a database.
- `resolve_aggregate_entries`, `score_cohorts`, `cohort_summary` and
  `per_stat_samples` provide shared chronological row classification,
  authoritative/provisional/unavailable score cohorts with matched minutes
  denominators, and valid per-stat/conversion/DNP/unknown-participation
  counters.

### Weekly highs (`player_outputs.build_weekly_highs`, `model.history`)

- Wider weekly/role aggregation now consumes every cutoff row (played,
  verified DNP, pending or unknown) grouped by complete chronological week
  membership, not only the requested last-N played rows.
- Weekly qualification still uses the shared floor and
  `weekly_appearance_eligibility` policy: verified played, known positive
  minutes at/above the variant floor, and no applicable documented restriction
  at the cutoff. Verified injury absences (DNP) and restricted appearances are
  excluded from qualification and from the prior-minutes floor reference while
  `playedGames`/`verifiedPlayedGames`/`verifiedDnpGames` preserve the counts.
- Every week record keeps existing keys and adds:
  - `weeklyHighComplete`, `weeklyHighReason`, `weeklyHighReasons`,
    `scoreEvidenceStatus`, `authoritativeScoreSources`;
  - `diagnosticHigh`, `provisionalHigh`,
    `authoritativeObservedLowerBound`, `scoreCohorts`;
  - `authoritativeQualifyingGames`/`GameIds`,
    `provisionalQualifyingGames`/`GameIds`, `provisionalGames`/`GameIds`,
    `unavailableScoreQualifyingGames`/`GameIds`, `unavailableScoreGames`/
    `GameIds`, `pendingScoreGames`/`GameIds`, `missingOrProvisionalCount`/
    `GameIds`, `qualifyingGameIds`, `playedGameIds`, `verifiedDnpGames`/
    `GameIds`, `restrictedGameIds`.
- `high` is the authoritative maximum only for a completed week with no
  potentially qualifying provisional/pending/unavailable-score appearance and
  no blocking incompleteness (`weeklyHighComplete=true`). Otherwise `high` is
  null; diagnostic estimates/lower bound and missing/provisional IDs are
  reported separately. A verified played row with an unavailable score or a
  C09 pending-final row with raw positive minutes at/above the floor is
  treated as potentially qualifying and prevents a verified full-week maximum.
- Top-level `median`, `medianTwoPlus`, `weeks`, `tentativeWeeks`,
  `twoPlusWeeks`, `byQualifyingGames` and each `floorSensitivity` variant
  `median`/`medianTwoPlus`/`byQualifyingGames` use only authoritative complete
  weeks. Additive `authoritativeAvailable`,
  `authoritativeUnavailableReason`, `diagnosticMedian`,
  `diagnosticMedianTwoPlus`, `diagnosticWeeks`, `diagnosticTentativeWeeks`,
  `diagnosticTwoPlusWeeks`, `diagnosticByQualifyingGames`,
  `provisionalOrIncompleteWeeks`, `incompleteEvidenceWeeks`, `scoreEvidence`,
  `version="weekly-highs-3"`, `evidenceContractVersion` and per-variant
  diagnostic medians/buckets report the separate diagnostic cohort. If no
  authoritative complete week exists, `median` is null with explicit
  unavailable reason while diagnostic median remains separately labelled.
- Single-game `tentative` remains independent of provisional score evidence
  and missing/provisional schedule counts; `scheduledGames`,
  `scheduleVerified`, `scheduleSource`, `provisionalScheduledGames`,
  `teamScheduledOneGame`, schedule/completed/future/missing IDs and
  `coverageGaps` are preserved, distinguishing true one-game team weeks from
  injury-short weeks with verified DNP rows.
- `model.history` adds optional `db`/`final_coverage` arguments, resolves
  restrictions via `select_restrictions_at` before normalization, computes
  as-of final coverage for the wider cutoff rows when a DB is available, and
  passes wider rows/final coverage to weekly and role builders.
  `service.player_history` passes `db=db`.

### Role comparison (`player_outputs.role_comparison`, `_window`, `_evidence`)

- `recent` (last 8) and `prior` (preceding 20) select verified played
  appearances with known minutes by chronology from all eligible cutoff
  history. DNP/pending/unknown-participation rows are excluded from played
  samples with explicit `scoreEvidence` counts; real observed exposure and
  valid individual counts remain available even when full score evidence is
  unavailable.
- Legacy `fptsTotal`, `fptsPerGame`, `fptsPer36`,
  `minutesWeightedFptsPer36` are the authoritative-score cohort values using
  matched `authoritativeMinutes` denominators (existing behavior preserved for
  all-authoritative rows). Additive `authoritative*`, `provisional*`,
  `provisionalMinutesWeightedFptsPer36`, `unavailableScoreGames`/`Minutes`/
  `GameIds`, `scoreCohorts` (matched minutes per cohort, game IDs, zero-FPTS
  counts, bases) and `authoritativeFptsSources` keep authoritative and
  provisional scores separate. Unavailable score never crashes, becomes zero
  or enters per36 exposure denominators.
- `perStat` reports valid per-stat `sampleSize`, `missingGames`,
  `sampleMinutes`, totals and per-game/per-36 rates; `conversion` reports
  `fg2`/`fg3`/`ft` makes/attempts/rate with valid paired samples and
  `missingGames`; `attemptSampleSize` and `observedAttempts` reflect only valid
  attempt fields. Pooled prior cohort/league mechanics, `observedVersusPooled`
  exposure/attempt shares, team spells/changes, starts and restriction summary
  (`restrictedGames`, `restrictionTypes`, `dates`, `restrictedGameIds`) are
  preserved. `version="role-comparison-2"` and additive
  `evidenceContractVersion`/`scoreEvidence` are included.

### Form latest-game FPTS summary (`form._latest_game_surprise`, read-side legacy label)

- `latestGame.fpts` no longer calls raw `model.score` on the historical row.
  It classifies the latest row through `grading_evidence.classify` /
  `result_evidence`:
  - authoritative verified-played: numeric `actual`, `fptsSource=
    authoritative`, `authoritativeAvailable=true`, authoritative tails;
  - provisional discipline-only score: `actual=null`,
    `provisionalActual`, `provisionalUpperTailProbability`/
    `provisionalPercentile`, `diagnosticOnly=true`, `fptsSource=provisional`;
  - unavailable/invalid score: `actual=null`, `provisionalActual=null`,
    explicit `reason`, `missingInputs`/`invalidInputs`, no crash;
  - all branches include compact `scoreEvidence`; expected predictive
    median/interval remains from the pregame posterior; individual observed
    minutes/attempts/conversion/counts remain genuine observed metrics.
- `form.annotate_saved_form_scoring` labels legacy saved form summaries lacking
  scoring metadata on read as `scoringEvidenceStatus=
  "unavailable_legacy_saved_summary"`, `legacySavedSummary=true`,
  `evidenceUnavailable=true`, `authoritativeAvailable=false`,
  `provisionalAvailable=false`, `certified=false`,
  `reason=LEGACY_SAVED_FORM_LACKS_SCORING_EVIDENCE` without mutating the saved
  snapshot or deleting legacy `actual`. `service.player_view` applies this
  read-side annotation.
- API/CLI docs updated: `openapi.json` descriptions/properties for
  `WeeklyHighs`, `WeeklyHighWeek`, `RoleComparison`, `RoleWindow`,
  `Player.form`; `README.md` and `usage.md` document authoritative vs
  diagnostic weekly semantics, role cohorts/matched denominators, and form
  scoring-evidence/legacy labels.

### Changed files (baseline-relative, 9 files)

| File | Track SHA-256 | Change |
| --- | --- | --- |
| `fantasy_projections/history_aggregates.py` | `2cc06437f862444e214734c83173d9cfa3930914130e3be0b7784a9793475cf2` | New shared C15b participation/score/coverage/restriction/cohort helper module |
| `fantasy_projections/player_outputs.py` | `ca7546b1735f6f2bd3308b33a29597c57f9dfabe7b619975ecf5e730cfa1ae8f` | Evidence-aware wider weekly builder, role comparison/windows/evidence, per-stat/conversion/conversion samples, version bumps |
| `fantasy_projections/model.py` | `cf0bafa6507438d11e2255ec6aa3d0d82d736bf215932d46fb1faf6cdf5a1f74` | `history` wider all-row week membership, restriction selection, optional `db`/`final_coverage`, weekly/role wiring and additive metadata |
| `fantasy_projections/form.py` | `31c79a397a907a1e771b87a605cdf645bcb09b5d29ec18a225c24d14e34a9295` | Shared-evidence `latestGame.fpts`, diagnostic provisional/unavailable branches, legacy form annotation helper |
| `fantasy_projections/service.py` | `3c34031ebe3c8fb8b8894ba11b005f843c1d38a993e73c4c4ce800f0fff2a065` | Pass `db` into `model.history`; annotate saved form scoring evidence in `player_view` |
| `fantasy_projections/openapi.json` | `a4835f1e5d45dfca8f541c67bb3ddd271d040e62a238471c5dbc1444a97c950a` | Additive schema/docs for weekly, role and form evidence labels |
| `fantasy_projections/test_history_aggregates_c15b.py` | `178c5316652038bbf4f5656d89b0356f9decd447d18cc882604c07c8eb0106a7` | 9 acceptance tests (weekly evidence/buckets/weeks, restriction as-of, role mixed cohorts, form, service/CLI integration) |
| `README.md` | `088c0ab253531a2a88811dcdbc3033ce7d4e6279c98e3657046c51a537ec7164` | Document authoritative/diagnostic weekly and role/form semantics |
| `usage.md` | `bacbd5382c86f6244f43ab1fbf6474d6dfc9ac249b588a949e79a666a694a81a` | API/CLI usage documentation for evidence fields and legacy labels |

No schema/migration change, no new model or UI, no scoring/default/activation
change.

## 2. Defect reproduction before/after

Reproduced from the audit using synthetic rows only (no DB writes) with
`/tmp/opencode/c15b_audit_repro.py`:
`row_for("2026-11-30","g1",24)`, `row_for("2026-12-02","g2",40,
discipline=False)`, `row_for("2026-12-04","g3",24)`, `tf=ff=0`, weights
`{"pts":1,"tf":-0.5,"ff":-1}`, cutoff `2026-12-09`, plus a missing-`fgm`
verified-played row.

**Baseline (before):**

```json
{
  "weeklyHighs": {
    "median": 40.0, "weeks": 1, "diagnosticMedian": null,
    "authoritativeAvailable": null,
    "record": {"high": 40.0, "qualifyingGames": 3,
               "weeklyHighComplete": null, "weeklyHighReason": null,
               "diagnosticHigh": null,
               "authoritativeObservedLowerBound": null,
               "provisionalGameIds": null}
  },
  "roleRecent": {
    "playedGames": 3, "fptsTotal": 88.0, "fptsPer36": 32.49,
    "authoritativeGames": null, "provisionalGames": null,
    "provisionalFptsTotal": null, "provisionalFptsPer36": null
  },
  "missingFgm": {"raised": true, "error": "KeyError(KeyError('fgm'))"}
}
```

Baseline silently treated the provisional 40-point week as authoritative
median 40 with no evidence label, mixed provisional FPTS into role totals/per36
(88 / 32.49 over all minutes), and raised `KeyError('fgm')` for a partial box
line.

**Track (after):**

```json
{
  "weeklyHighs": {
    "median": null, "weeks": 0, "diagnosticMedian": 40.0,
    "authoritativeAvailable": false,
    "record": {"high": null, "qualifyingGames": 3,
               "weeklyHighComplete": false,
               "weeklyHighReason": "PROVISIONAL_SCORE_EVIDENCE",
               "diagnosticHigh": 40.0,
               "authoritativeObservedLowerBound": 24.0,
               "provisionalGameIds": ["g2"]}
  },
  "roleRecent": {
    "playedGames": 3, "fptsTotal": 48.0, "fptsPer36": 26.58,
    "authoritativeGames": 2, "provisionalGames": 1,
    "provisionalFptsTotal": 40.0, "provisionalFptsPer36": 44.31
  },
  "missingFgm": {"raised": false, "weeklyHighComplete": false,
                 "rolePlayedGames": 1}
}
```

Commands used for both outputs:

```bash
BASE=.../fantasy-projections-baseline-goal-corrective-c-20261223-180348
TRACK=.../fantasy-projections-track-goal-corrective-c15b-20261223-180348
PY=.../fantasy_projections/.venv/bin/python
(cd "$BASE" && OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 PYTHONDONTWRITEBYTECODE=1 \
  PYTHONPATH=. "$PY" /tmp/opencode/c15b_audit_repro.py)
(cd "$TRACK" && OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 PYTHONDONTWRITEBYTECODE=1 \
  PYTHONPATH=. "$PY" /tmp/opencode/c15b_audit_repro.py)
```

## 3. Fixtures, manifest and hashes

Shared unique paths created (no existing shared files modified):

- `fixtures/c15b/history_aggregates_fixture.json` —
  `77200dd4d0a4780d285c237e5e38b026bf6201b2bf0e5e9b8fabc75bb716101e`
  (`72689` bytes; deterministic regeneration; 8 synthetic cases:
  `auditProvisionalWeek`, `allVerifiedAndRequestedLastN`,
  `trueOneGameVsInjuryShortWeek`, `missingFinalAndIncompleteWeek`,
  `missingFgmNegativeStatAndZeroFpts`, `minutesRestrictionAsOfRevision`,
  `roleMixedRecentPrior`, `formLatestGameScoringEvidence`).
- `fixtures/c15b/README.md` —
  `6ad526e2826d0db30e5d8911b8edd0803617f77e43ae297d26ba68f219fdb703`.
- `fixtures/c15b/c15b_fixture_probe.py` —
  `8cc861688f1a35ca546a0bfb461e5ccdd0977ca78872a9f95bdba08631029659`.
- `fixtures/c15b/SHA256SUMS` —
  `b8af133c8fa49fc7b227fd52ad0dc253a1b2a0ad3eb1dc547f629e8afb3cc337`.
- `manifest/c15b-history-aggregates-manifest-20261224-051438.json` —
  `3d0cf0cd21d581927dde8e9b0aed99735eeada5cf66ba65a80e47fe868d3fa2c`
  (with matching `.sha256`; manifest verifies all changed-file and fixture
  hashes and records coordination/seams/limitations/no-activation).
- `fixtures/c15b/README.md` documents the synthetic fixture classification,
  public contract additions and C15a/C09/C17/C18/C22 handoff.

Fixture regeneration:
`PYTHONPATH="$TRACK" "$PY" "$SHARED/fixtures/c15b/c15b_fixture_probe.py"`
produced identical bytes on repeat (deterministic hash check passed).

## 4. Verification commands and results

Pinned venv:
`/home/aether/Documents/fantasy/fantasy-projections/fantasy_projections/.venv/bin/python`;
`OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 PYTHONDONTWRITEBYTECODE=1`.

1. **Py_compile (changed modules + new test):**
   ```bash
   cd "$TRACK"
   PYTHONPYCACHEPREFIX=/tmp/opencode/c15b-pycache PYTHONDONTWRITEBYTECODE=1 \
     "$PY" -m py_compile fantasy_projections/history_aggregates.py \
     fantasy_projections/player_outputs.py fantasy_projections/model.py \
     fantasy_projections/form.py fantasy_projections/service.py \
     fantasy_projections/test_history_aggregates_c15b.py
   ```
   Result: `PY_COMPILE_OK` (exit 0).

2. **New focused C15b tests:**
   ```bash
   OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 PYTHONDONTWRITEBYTECODE=1 \
     "$PY" -m unittest fantasy_projections.test_history_aggregates_c15b -v
   ```
   Result: **Ran 9 tests in 0.208s — OK**, exit 0. Cases cover the
   audit fixture (24 authoritative / 40 provisional / 24 authoritative),
   all-verified and `lastN` widening, true one-game vs injury-short week,
   missing final/incomplete/C09 pending final, missing `fgm`, negative stat,
   invalid minutes, verified zero FPTS, C17 restriction correction before/after
   as-of, mixed role recent/prior cohorts with exact matched per36 and
   per-stat/conversion denominators, form verified/provisional/missing/legacy
   evidence, and normal service/CLI JSON finite output.

3. **Affected existing modules (targeted regression):**
   ```bash
   OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 PYTHONDONTWRITEBYTECODE=1 \
     A15_BASELINE_DB="$BACKUP_DB" "$PY" -m unittest \
     fantasy_projections.test_history_aggregates_c15b \
     fantasy_projections.test_history_window \
     fantasy_projections.test_grading_consumers \
     fantasy_projections.test_thresholds -v
   ```
   Result: **Ran 53 tests in 69.412s — OK**, exit 0 (includes real restored-DB
   HTTP/CLI history tests and shared evidence consumers).

4. **Full suite (all 61 `fantasy_projections/test_*.py` modules including the
   new C15b test + both fixture contract modules):**
   ```bash
   MODS=$(ls fantasy_projections/test_*.py | sed 's#/#.#g; s#\.py$##' | tr '\n' ' ')
   env -u FANTASY_PROJECTIONS_BASELINE_DB PYTHONPATH=. PYTHONDONTWRITEBYTECODE=1 \
     OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2 \
     NUMEXPR_NUM_THREADS=2 TMPDIR=/tmp/opencode/c15b-tmp \
     "$PY" -m unittest $MODS \
     fantasy_projections.fixtures.pit_revision.test_contract \
     fantasy_projections.fixtures.pit_cutoff.test_contract
   ```
   Result: **Ran 1189 tests in 372.824s — OK (skipped=7)**, exit 0. Log:
   `/tmp/opencode/c15b-full-suite.log`, SHA-256
   `07bcdc0834c23a6511f6be86d05385a00a9d8a4bfc284dcade87c03eb02a896e`.
   Zero failures/errors; seven environment/optional-data skips. Track was
   copied from baseline with no other source/test edits; the isolated track
   `implementation` tree permissions were made writable within the track so
   existing temporary fixture tests could run (no external paths changed).

5. **Reproduction before/after:** commands and exact output in §2 (baseline
   probe exited normally printing the pre-fix values; track probe printed
   post-fix values and no missing-`fgm` exception).

6. **Baseline/main DB integrity:** baseline restored DB SHA-256
   `0b3f8b7a8205bc03312904da81fcfafc675606450a8d447ca5ff39330f621987`
   and main raw DB SHA-256
   `a5f342656247c9b13bef61624edf07a6d06453a551af69b5c4ab7b5f8128418e`
   verified unchanged after all commands; no main/baseline/plan/shared-existing
   writes; `/tmp/opencode/c15b-*` temporary probes/tmp dir cleaned after
   verification.

## 5. Limitations and blockers

- All fixtures and tests are synthetic/temp-DB contract checks; they do not
  establish real predictive accuracy or real evidence coverage.
- Main/baseline has `role_events=0` and zero `final_coverage` rows. C17-style
  restriction correction behavior is proven with synthetic version metadata
  and C09 pending/incomplete final behavior with explicit coverage mappings;
  genuine documented restriction history and genuine completion history remain
  required for reviewer real-data runs.
- C15a is not yet completed in the shared integration workspace; C15b's wider
  helper preserves verified participation/known minutes independently of score
  availability and consumes `result_evidence`/`history_window` shared
  classification, but final integration must ensure C15a's last-N membership
  and `history_window` public fields use the same participation/score
  semantics (see handoff).
- Real full-week/posted-total and multi-league scoring-version coverage are
  not fabricated; the shared scorer/evidence classifier remains the sole
  scoring authority and missing real evidence stays explicit.
- No activation, no model/default/scoring change, no refresh behavior change,
  no pruning enablement and no raw play-by-play persistence.

## 6. Integration and consumer handoff

- **Merge order / files:** integrate after C15a (or jointly reconcile by
  function) because both touch `model.history`/`player_outputs.py` consumers;
  C17 owns `normalize_restrictions` and `service.player_history` event
  loading, C09 owns `final_resolution`/completion helpers, C18 owns
  `model.make_profile`/`profile_donors`, C22 owns `service.py` retention/UTC
  helpers. C15b changes are function-scoped: new
  `history_aggregates.py`; `player_outputs` weekly/role functions;
  `model.history`; `form._latest_game_surprise`/annotate helper;
  `service.player_history` adds `db=db` and `service.player_view` calls the
  form annotation; additive `openapi.json`/`README.md`/`usage.md` sections.
- **C15a:** keep shared selected-identity/participation/score semantics aligned:
  `history_window.classify_history_row` and `result_evidence.classify_result`
  are reused; C15a should expose/retain the same verified participation and
  known minutes for score-unavailable rows so last-N appearance selection and
  wider aggregates agree. C15b does not alter thresholds or last-N selection.
- **C09:** `lookup_final_coverage` reuses the existing as-of final-coverage
  resolver seam. When C09's public completion helpers are merged, route
  `history_window._final_coverage_lookup`/C15b coverage input through the same
  `completion_check_at`/`resolve_grading_evidence_at` state (including
  stale/incomplete/failed/unverified/coverage-appearance mismatch); blocked
  rows remain pending with null minutes/FPTS and exclude verified weekly
  maxima.
- **C17:** `select_restrictions_at` directly understands C17 additive
  availability/revision metadata and supersedes earlier versions at a later
  cutoff; it excludes `legacy_unknown_time`. C17 retains role-event version
  store/writer and `service.player_history` event resolution; ensure C17's
  normalized selected event metadata continues to be passed into
  `model.history`/`player_outputs`.
- **C18:** forecast donor rejection is not history absence; valid played rows
  with unreconciled/missing quarter/period/closing features remain history
  attendance. C18 owns profile donor validation; C15b does not filter history
  by quarter features. Contradictory positive-minute DNP/unknown status is
  unknown participation.
- **C22:** no schema/retention change here; reads use selected cutoff
  chronology and as-of filters, preserve raw historical evidence, and keep
  pruning off. C22 owns retention UTC ordering/expiry and should keep
  appearance/role-event revisions required by wider weekly/role reads
  protected for retained snapshots.
- **Consumers:** `service.player_history`/CLI/API return the same additive
  nested fields; callers should read legacy weekly `median`/`high` as
  authoritative-only, use `diagnosticMedian`/`diagnosticHigh` only as labelled
  diagnostic estimates, read role `fpts*` as authoritative-only with separate
  `provisional*`/`unavailableScore*`/`scoreCohorts`, and check form
  `latestGame.fpts.scoringEvidenceStatus`/`legacySavedSummary` rather than
  certifying saved raw values. Fixture/manifest paths:
  `fixtures/c15b/*` and
  `manifest/c15b-history-aggregates-manifest-20261224-051438.json` under the
  shared root.
