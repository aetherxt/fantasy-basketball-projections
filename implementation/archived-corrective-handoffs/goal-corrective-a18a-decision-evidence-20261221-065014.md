# Goal Corrective A18a — Decision evidence and recording

- **Assignment:** A18a — Decision evidence and recording (corrective audit A18).
- **Track:** `/home/aether/Documents/fantasy/fantasy-projections/fantasy_projections/subagent_work/fantasy-projections-track-goal-corrective-a18a-20261221-022627`
- **Report UTC:** `2026-12-21T06:50:14Z` (`20261221-065014`)
- **Status:** A18a scope implemented, tested and published. No production/main database was written; nothing was activated. A18b (as-of finalization), A18c (`prospective_report` gates/deduplication) and A11c consumption are handoffs, not merged here.

## 1. Scope and deliverables

Owned and implemented:

1. Immutable decision-evidence persistence that keeps the **claimed decision time**, **actual local record/attach time**, **pre-tip forecast revision ID(s)**, **comparison score**, **action and eligible/selected/missing games**, and **declared vs verified source evidence** independently.
2. Retrospective vs contemporaneous classification, including honest past-decision logging and rejection of a claimed decision time after the actual local record time unless an explicitly labelled `fixture` or `scheduled_plan` case is recorded and excluded.
3. Import of genuinely dated authoritative evidence with a stable `sourceEvidenceId` and source `observedAt`, idempotent replay, conflict rejection, future-evidence rejection, and append-only evidence revisions (`attach_evidence`) without rewriting decision rows or prior evidence.
4. A source label supplied at record time (`scoreSource`/`eligibilitySource: "sleeper_verified"`) is only a declaration (`declared_label_only`, `sourceLabelOnly: true`); it cannot establish authoritative Sleeper verification. Only imported authoritative evidence (or a persisted legacy synthesis clearly marked `legacy_unverified`) can supply verification fields.
5. Canonical identity (`leagueId`, `rosterId`, `season`, `matchupId`, `matchupWeek`, `playerId`, game IDs and canonical player-game/event-game keys, plus scoring/model configuration key) and a frozen deterministic selection rule for repeated/revised decisions.
6. Additive CLI input contract (`record` flags plus `import-evidence`, `list-evidence`, `attach-evidence`), additive `record`/`list`/`finalize` JSON fields and summary counts, additive docs, and additive OpenAPI component schemas.
7. Regression tests through normal `record`/`list`/`finalize` and CLI paths, migration twice on a restored legacy database, and idempotent replay of a baseline-style decision ID.
8. Shared synthetic fixture contract for **A11c, A18b and A18c**.

Explicitly preserved / untouched:

- Original `lock_in_decisions` and `lock_in_decision_results` table shapes, existing rows, append-only results behavior and existing `LockInDecisionTest` expectations.
- Strict Lock-In rule `FPTS > scoreToBeat` and tie rule; default `scoreSource`/`eligibilitySource` = `user_entered`; omitted action = `unknown`; refresh-on-request; pruning off by default; raw play-by-play temporary-only; all experimental candidates inactive.
- `form_replay.prospective_report` was **not modified** (A18c owns consuming the published evidence shape and authoritative prospective gates); finalization as-of resolution was **not reworked** (A18b owns it). A18a only adds evidence fields to existing `finalize` outputs and publishes helpers/fixture.

### Baseline and changed files

- Baseline (read-only): `/home/aether/Documents/fantasy/fantasy-projections/fantasy_projections/subagent_work/fantasy-projections-baseline-goal-corrective-20261221-022627`
- Baseline hash (from `BASELINE.json`, verified): DB SHA-256 `28b9d07a1a2c5fe6a1c858c5ba2374b116fd650cbea5a48286b108bc3926a1c7` (`baselineDbSha256`); main DB raw SHA-256 `9db32d971b175486f56f3b6ee711ff2df8b60e0a9b5e7d18ce0d271f95474a03` (`mainDbRawSha256`). Both were verified unchanged after implementation/tests.
- Changed/added patch files (7):
  - `fantasy_projections/lock_in.py`
  - `fantasy_projections/lock_in_migrations.py`
  - `fantasy_projections/__main__.py`
  - `fantasy_projections/openapi.json`
  - `fantasy_projections/test_lock_in_evidence.py` (new)
  - `README.md`
  - `usage.md`
- Unified patch: `implementation/goal-corrective-a18a-patch-20261221-065014.diff` (3,529 lines, SHA-256 `cf4749c14e374decaa6559fdeac61bdbfa0d07bc6ce2047c8dcff68a9aecfd35`). It excludes `implementation/`, `data/`, `__pycache__/`, artifacts and baseline-only harness metadata (`BASELINE.json`, `MANIFEST.sha256`, `BASELINE_PATH.txt`).

## 2. Baseline reproduction (before) and A18a result (after)

### Before (read-only baseline code)

A temporary DB (synthetic pre-tip snapshot issued `2026-12-10T10:00:00+00:00`, game `0022600001` tipoff `2026-12-12T23:00:00+00:00`) was built under `/tmp/opencode/a18a-repro/baseline-before.db`. Baseline `lock_in.record` was called with:

```python
lock_in.record(
    db, league='1', roster='7', player='p1', week=8,
    decision_at='2026-12-10T12:00:00+00:00', score_to_beat=20,
    game_ids='0022600001', action='lock',
    score_source='sleeper_verified', eligibility_source='sleeper_verified',
    now='2026-12-20T12:00:00+00:00')
```

Observed baseline output:

```json
{
  "baselineRetrospectiveAccepted": {
    "decisionId": "li_a43991591478e13484abe9f0",
    "decisionAt": "2026-12-10T12:00:00+00:00",
    "recordedAt": "2026-12-20T12:00:00+00:00",
    "forecastIssuedAt": "2026-12-10T10:00:00+00:00",
    "scoreToBeat": 20.0,
    "gameIds": ["0022600001"],
    "action": "lock",
    "scoreSource": "sleeper_verified",
    "eligibilitySource": "sleeper_verified",
    "hasEvidencePayload": false,
    "hasEvidenceClass": false
  }
}
```

A second call with a claimed **future** decision (`decisionAt=2026-12-22T12:00:00+00:00`, `now=2026-12-20T12:00:00+00:00`, game tipoff `2026-12-30T23:00:00+00:00`) was also accepted by baseline:

```json
{
  "baselineFutureClaimAccepted": {
    "decisionId": "li_0af7b38f692159bb02b8314b",
    "decisionAt": "2026-12-22T12:00:00+00:00",
    "recordedAt": "2026-12-20T12:00:00+00:00",
    "tipoff": "2026-12-30T23:00:00+00:00"
  },
  "storedDecisionCount": 2
}
```

This reproduces the audit finding: no separate evidence record, no retrospective flag, no distinction between declared and verified sources, and no future-claim rejection.

### After (A18a track code)

Same synthetic DB/call under `/tmp/opencode/a18a-repro/track-after.db` with the pinned venv. Output:

```json
{
  "trackRetrospectiveAcceptedWithIndependentEvidence": {
    "decisionId": "li_a26149a32baeba89bddf8876",
    "decisionAt": "2026-12-10T12:00:00+00:00",
    "recordedAt": "2026-12-20T12:00:00+00:00",
    "forecastIssuedAt": "2026-12-10T10:00:00+00:00",
    "relevantCutoffAt": "2026-12-12T23:00:00+00:00",
    "evidenceClass": "retrospective_local",
    "timingClass": "retrospective",
    "retrospective": true,
    "contemporaneous": false,
    "verificationStatus": "self_reported_unverified",
    "authoritativeVerified": false,
    "authoritativeProspectiveEligible": false,
    "prospectiveBlockers": [
      "NOT_CONTEMPORANEOUS",
      "RECORDED_AT_OR_AFTER_RELEVANT_CUTOFF"
    ],
    "scoreSource": "sleeper_verified",
    "scoreSourceVerificationStatus": "declared_label_only",
    "scoreSourceLabelOnly": true,
    "eligibilitySourceVerificationStatus": "declared_label_only",
    "evidenceRevision": 1,
    "evidencePersisted": true
  },
  "trackFutureClaimRejected": {
    "code": "CLAIMED_DECISION_AFTER_RECORD",
    "errorClass": "DecisionEvidenceError",
    "message": "decisionAt 2026-12-22T12:00:00+00:00 is after actual local record time 2026-12-20T12:00:00+00:00; retrospective timestamps cannot be later than the actual local record time (use an explicit labelled fixture or scheduled_plan case for planning fixtures)"
  }
}
```

Then a synthetic authoritative record observed `2026-12-10T12:02:00+00:00` (before cutoff) was imported at local `2026-12-20T12:05:00+00:00` and attached at `2026-12-20T12:10:00+00:00`. This appended revision 2 while preserving revision 1 and the original decision row/time:

```json
{
  "trackAfterImportingObservedPreCutoffEvidence": {
    "evidenceId": "sleeper_verified:repro-evidence-0001",
    "observedAt": "2026-12-10T12:02:00+00:00",
    "importedAt": "2026-12-20T12:05:00+00:00",
    "attachedAt": "2026-12-20T12:10:00+00:00",
    "evidenceRevision": 2,
    "evidenceRevisionCount": 2,
    "evidenceClass": "independently_verified_contemporaneous",
    "timingClass": "contemporaneous",
    "verificationStatus": "independently_verified",
    "authoritativeVerified": true,
    "prospectiveEligible": true,
    "authoritativeProspectiveEligible": true,
    "historyEvidenceClasses": [
      "retrospective_local",
      "independently_verified_contemporaneous"
    ],
    "originalDecisionAt": "2026-12-10T12:00:00+00:00",
    "originalRecordedAt": "2026-12-20T12:00:00+00:00",
    "scoreSourceVerificationStatus": "verified_authoritative",
    "scoreVerifiedSource": "sleeper_verified"
  },
  "storedDecisionCount": 1,
  "storedEvidenceRevisionCount": 2
}
```

The reproduction is permanently asserted in `test_lock_in_evidence.py` (`test_post_tip_entry_with_claimed_decision_and_self_asserted_sources`, `test_honest_retrospective_and_real_pretip_contemporaneous_entry`, `test_future_claimed_decision_rejected_unless_labelled_and_excluded`, `test_independently_dated_evidence_imported_later_is_contemporaneous`, `test_attach_evidence_appends_revision_and_preserves_original_rows`).

## 3. Schema and migration contract

`fantasy_projections/lock_in_migrations.py`:

- `SCHEMA_VERSION = 2`.
- Original tables (`DECISION_TABLES`) remain **unchanged**:
  - `lock_in_decisions` (existing columns/PK, `WITHOUT ROWID`)
  - `lock_in_decision_results` (existing columns/PK `(decision_id, recorded_at)`, `WITHOUT ROWID`)
  - existing indexes retained.
- New append-only evidence tables (`EVIDENCE_TABLES`), all created with `IF NOT EXISTS`:
  - `lock_in_decision_evidence` (`WITHOUT ROWID`): primary key `(decision_id, evidence_revision)`; columns `decision_id`, `evidence_revision`, `evidence_version`, `evidence_class`, `verification_status`, `authoritative_verified`, `excluded_from_evidence`, `group_key`, `selection_rule_version`, `canonical_identity`, `payload`, `recorded_at` (persistence time of that revision). Indexes `lock_in_decision_evidence_group(group_key, evidence_class)` and `lock_in_decision_evidence_class(evidence_class)`.
  - `lock_in_evidence_records` (`WITHOUT ROWID`): primary key `evidence_id`; unique `(source, source_evidence_id)`; columns `evidence_id`, `source`, `source_evidence_id`, `observed_at`, `imported_at`, `evidence_type`, `payload_hash`, `verified`, `payload`. Index `lock_in_evidence_records_observed(observed_at)`.
- `migrate(db)` executes the idempotent schema and returns `{schemaVersion: 2, tables, decisionTables, evidenceTables}`. `service.connect()` calls it (line ~188 of `service.py`), so existing DBs create the new tables on normal open without altering any old row.
- No legacy decision is migrated or fabricated into an evidence row. Reads synthesize read-only `legacy_unverified` evidence (`recordedBy: "legacy_read_only"`, `legacy: true`, `persisted: false`, `evidenceRevision: null`); attaching imported evidence to a legacy row appends revision 1 while leaving the legacy decision row untouched.

### Decision evidence payload and classification

Persisted payload version `lock-in-decision-evidence-1` contains:

- `canonicalIdentity` (version `lock-in-canonical-identity-1`): league/roster/season/matchup/week/player, game IDs, per-game canonical player-game and event-game keys, player-week/event-week keys, scoring/model configuration key and season/matchup source.
- `selectionRule`/`selection` (version `lock-in-decision-selection-1`, `frozen: true`, sort keys `[decisionAt, recordedAt, decisionId]`, excluded classes last) and optional `revisionOf`.
- `claimed`: `decisionAt`, `deadline`, `scoreToBeat`, `action`, eligible/requested/canonical/selected/missing game IDs, comparison scope/rule/tie rule, declared score/eligibility sources, forecast issued time/IDs, schedule/model/scoring versions and weights hash.
- `forecast`: snapshot issued time and selection mode (`explicit_forecast_issued_at` or `latest_retained_at_or_before_decision`, `neverSelectsLaterRevision: true`), forecast IDs and basis per game, all-games-have-forecast-ID flag, schedule/model/scoring versions and weights hash.
- `actualRecord`: actual local `recordedAt`, `evidenceAttachedAt`, clock `local_system_utc`, `caseKind`, `caseLabel`, excluded flag/reason.
- `timing`: relevant cutoff (minimum of deadline and earliest listed game tipoff, with basis and all tipoffs), forecast issued, claimed and actual times, `claimTimeStatus` (`consistent` / `claimed_after_record`), `claimTimeExempt` (only explicit future-labelled excluded fixtures/plans), strict-before-cutoff booleans for record/claim/forecast/evidence observation, forecast-before-decision.
- `sources` per field (`score`, `eligibility`, `action`, `decisionTime`, `deadline`, `games`): declared label, verification status (`verified_authoritative` vs `declared_label_only` / `self_reported` / `undeclared`), authoritative flag, `sourceLabelOnly`, verified source, evidence ID/source ID/observedAt, observed-before-cutoff.
- `evidenceRecord`/`evidenceRecords`/`evidenceRecordIds`: summaries of imported authoritative records attached in this revision.
- `verification`: overall status/class, authoritative flag, per-field verification flags, verified fields, observed-before-cutoff, verification basis.
- `classification`: `evidenceClass`, `timingClass`, `verificationClass`, excluded flag/reason.
- `prospectiveEligibility` (version `lock-in-prospective-eligibility-1`): `eligible`, `authoritativeEligible`, blockers, advisories, requirement flags and grading-coverage counts. Note explicitly says A18c owns authoritative prospective sample gates.
- `gameEvidence`: per-game canonical keys, forecast ID/basis/week/date/tipoff, selected-for-odds, `pBeatsScoreIfPlays`.

Classification priority (mutually exclusive `EVIDENCE_CLASSES`):

1. `excluded_fixture` / `excluded_scheduled_plan`: explicit `caseKind` with required non-empty `caseLabel`; stored and visible but excluded from evidence/prospective counts; future claimed time permitted only here and labelled exempt.
2. `independently_verified_contemporaneous`: imported evidence verifies **both** `score` and `eligibility` and all attached records were observed strictly before the relevant cutoff (even if imported/attached later). Requires decision canonical fields to match imported record fields.
3. `contemporaneous_local`: claim time ≤ actual local record time and actual local record time strictly before relevant cutoff; timestamps remain local/self-reported (`TIMESTAMPS_LOCAL_SELF_REPORTED`) and not authoritative.
4. `independently_verified_retrospective`: imported evidence verifies score+eligibility and its observation is at/after the cutoff.
5. `retrospective_local`: honest past decision or any non-excluded local record not before cutoff (e.g., audit reproduction).
6. `legacy_unverified`: old saved row with no persisted evidence revision (read-only synthesis).

Supporting enums: `EVIDENCE_TIMING_CLASSES = ("contemporaneous", "retrospective", "excluded", "unknown_legacy")`; `EVIDENCE_VERIFICATION_STATUSES = ("self_reported_unverified", "independently_verified", "partially_verified_authoritative", "excluded", "legacy_unverified")`. Cutoff semantics are strict `<`: equality with deadline or tipoff is not contemporaneous (tested). Advisory/blocker codes are listed in the shared shape fixture.

### Authoritative evidence import contract

`import_evidence_batch(db, records, *, now=None)` / `import_evidence(db, record, *, now=None)`:

- Input object fields: `evidenceVersion` (default/required `lock-in-evidence-record-1`), `evidenceType` (default `lock_in_decision`), `source`, `sourceEvidenceId` (both required non-empty), `observedAt`, `decisionAt` (timezone-qualified ISO 8601; `observedAt >= decisionAt`), `leagueId`, `rosterId`, `season` (optional, normalized), `matchupId` (optional), `week`, `playerId`, `gameIds`, `scoreToBeat`, `action`, `deadline` (optional; `decisionAt <= deadline`), optional `scoreSource`/`eligibilitySource` labels, `verifiedFields` (non-empty subset of `score`, `eligibility`, `action`, `decisionTime`, `deadline`, `games`; default `["score", "eligibility"]`), optional `detail` object.
- Authoritative source allow-list (`AUTHORITATIVE_EVIDENCE_SOURCES`): `sleeper_verified`, `sleeper_matchup_calendar`, `sleeper_official_export`, `sleeper_api_archive`, `nba_official_record`, `nba_official_schedule`, `nba_official_final`. Importing `user_entered` or other source raises `EVIDENCE_SOURCE_NOT_AUTHORITATIVE`.
- Stable ID is `evidenceId = f"{source}:{sourceEvidenceId}"`; payload hash is canonical SHA-256 of normalized record fields; `verified: true` records acceptance; local `importedAt` is stored separately from source `observedAt`.
- Future evidence (`observedAt > local import time`) raises `EVIDENCE_OBSERVED_IN_FUTURE` before any insert. Linked evidence in `record` must satisfy `observedAt <= actual local record time` (`EVIDENCE_OBSERVED_AFTER_LOCAL_RECORD`); in `attach_evidence` it must satisfy `observedAt <= attachment time` (same code).
- Re-import with identical canonical payload and observation time is idempotent (`idempotentReplay: true`, original `importedAt`/`payloadHash` preserved); same ID with different content or observation time raises `EvidenceRecordConflict` (`EVIDENCE_RECORD_CONFLICT`). Batch duplicates are conflict-checked atomically before inserts.
- Linking evidence to a decision validates exact match of league, roster, player, week, game IDs, claimed `decisionAt`, deadline (when evidence supplies one), score, action, season (when both known) and matchup (when evidence supplies one); mismatches raise `EVIDENCE_RECORD_MISMATCH`; unknown ID raises `EvidenceRecordNotFound` (`EVIDENCE_RECORD_NOT_FOUND`).
- `attach_evidence(db, decision_id, evidence_ids=None, *, evidence_id=None, now=None)` combines existing linked IDs with requested IDs, revalidates, and appends a new revision. Replaying the identical attach is idempotent; original decision rows and prior revisions are byte-for-byte unchanged.
- `list_evidence(db, *, evidence_id=None, source=None)` returns `{count, evidenceRecords}` ordered by `observed_at, evidence_id`, tolerating older schemas without the table.

### Canonical identity and frozen selection rule

- Group key (`playerWeekKey`/`groupKey`) hashes `{leagueId, rosterId, season, matchupId, matchupWeek, playerId}` under `lock-in-canonical-identity-1`.
- Event week/game keys exclude roster for cross-roster event deduplication; `playerGameKeys` and `eventGameKeys` are exposed per game in `canonicalIdentity` and `gameEvidence`.
- `decision_selection_sort_key(decision)`: `(excluded?1:0, claimed decisionAt, actual recordedAt, decisionId)`; deterministic and input-order independent. Excluded rows sort last and are not picked when a non-excluded row exists in the group.
- `decision_groups(decisions)`, `select_representative_decisions(decisions)`, `decision_selection_report(decisions)` are public helpers for A18c; `list_decisions` exposes `decisionSelection` (rule, total, distinct groups, duplicate count/reasons, groups with representative and duplicate IDs).
- `list_decisions.summary` keeps every pre-existing key/value and adds `evidenceClassCounts`, `evidenceTimingCounts`, `evidenceVerificationStatusCounts`, and `evidenceProvenance` (total decisions, distinct canonical groups, duplicate decisions, verified coverage, contemporaneous/retrospective/excluded/legacy counts, prospective-eligible counts, self-reported/source-label-only counts, selection rule version, note).

## 4. API and CLI contract

### Python API (`fantasy_projections/lock_in.py`)

- `record(..., season=None, matchup_id=None, case_kind=None, case_label=None, evidence_id=None, evidence_ids=None, revision_of=None)` — existing parameters/defaults unchanged. New validation order: case kind/label → local clock → future claimed decision rejection (`CLAIMED_DECISION_AFTER_RECORD` for `case_kind="decision"`, only explicit labelled fixture/scheduled-plan exempt) → deadline/game/snapshot/evidence checks → canonical identity → immutable insert of decision + evidence revision 1. `record` also replays baseline-style decision IDs (hash of original identity fields) when the new ID is absent, returning the existing immutable row with `idempotentReplay: true`; if the replay adds new evidence IDs, it appends an evidence revision via `attach_evidence`.
- New public errors: `DecisionEvidenceError` (default code `DECISION_EVIDENCE_INVALID`; specific codes as listed), `EvidenceRecordConflict` (`EVIDENCE_RECORD_CONFLICT`), `EvidenceRecordNotFound` (`EVIDENCE_RECORD_NOT_FOUND`). Existing `ForecastRevisionExpired` behavior unchanged.
- `import_evidence_batch`, `import_evidence`, `list_evidence`, `attach_evidence`, `decision_selection_sort_key`, `decision_group_key`, `decision_groups`, `select_representative_decisions`, `decision_selection_report`.
- `record`/`list` decision objects additively expose: `evidence`, `evidenceVersion`, `evidenceClass`, `timingClass`, `retrospective`, `contemporaneous`, `selfReported`, `verificationStatus`, `verificationClass`, `authoritativeVerified`, `excludedFromEvidence`, `exclusionReason`, `prospectiveEligible`, `authoritativeProspectiveEligible`, `prospectiveBlockers`, `groupKey`, `selectionRuleVersion`, `evidenceRecordIds`, `evidencePersisted`, `evidenceRevision`, `evidenceRevisionCount`, `evidenceHistory`.
- `finalize` adds the same evidence summary fields (`evidence`, `evidenceClass`, `timingClass`, `verificationStatus`, `authoritativeVerified`, `prospectiveEligible`, `groupKey`) additively to both appended and idempotent outputs while preserving existing grading/resolver behavior and `"decision"`.

### CLI (`fantasy_projections/__main__.py`)

Preserved existing `lock-in record` flags/defaults, `list`, `finalize`. Additive:

- `lock-in record` options: `--season`, `--matchup-id`, `--case-kind {decision,fixture,scheduled_plan}` (default `decision`), `--case-label`, repeatable `--evidence-id`, `--revision-of`. `now` is API-only; CLI uses the real local UTC clock.
- `lock-in import-evidence --file FILE`: accepts a JSON object, list, `{"evidenceRecords":[...]}` or `{"records":[...]}`; outputs `{count, evidenceRecords}`.
- `lock-in list-evidence [--evidence-id ID] [--source SOURCE]`: outputs `{count, evidenceRecords}`.
- `lock-in attach-evidence --decision-id ID --evidence-id ID [--evidence-id ...]`: appends a new immutable evidence revision.
- Error JSON keeps `code` and adds `issuedAt` when applicable. Existing CLI expired-revision behavior remains intact.

### OpenAPI (`fantasy_projections/openapi.json`)

Additive component schemas (no HTTP route added; valid JSON verified, 29 schemas total):

- `LockInEvidenceRecord`: imported evidence record contract fields/enums including source allow-list, stable IDs, timestamps, canonical fields, verified fields, payload hash, verification flag, declared source labels.
- `LockInDecisionEvidence`: immutable decision evidence payload contract with constant `version: lock-in-decision-evidence-1`, canonical identity/group/selection, claimed/forecast/actual-record/timing/sources/verification/classification/prospective-eligibility/game-evidence objects, evidence record references, and classification enums.

### Docs

- `README.md` adds “Lock-In decision evidence and provenance” section (schema v2, CLI commands/examples, evidence classes, source-label rule, canonical identity/frozen selection, summary fields, handoff ownership notes) and updates the command list with import/list evidence.
- `usage.md` adds reporting guidance distinguishing evidence classes/timing/verification from declared source labels, plus the additive Lock-In evidence CLI summary.

## 5. Tests and verification

Pinned interpreter: `/home/aether/Documents/fantasy/fantasy-projections/fantasy_projections/.venv/bin/python`; env prefix for Python runs: `OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2 NUMEXPR_NUM_THREADS=2`.

### Targeted tests (passed)

```sh
cd /home/aether/Documents/fantasy/fantasy-projections/fantasy_projections/subagent_work/fantasy-projections-track-goal-corrective-a18a-20261221-022627
OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2 NUMEXPR_NUM_THREADS=2 \
  /home/aether/Documents/fantasy/fantasy-projections/fantasy_projections/.venv/bin/python \
  -m unittest fantasy_projections.test_lock_in_evidence fantasy_projections.test_projections.LockInDecisionTest -v
```

Result: **Ran 35 tests in 4.938s — OK** (16 new `LockInDecisionEvidenceTest` tests + 19 existing `LockInDecisionTest` tests). New tests cover:

- Audit reproduction: claimed pre-tip time + actual post-game record + self-selected `sleeper_verified` labels → `retrospective_local`, `self_reported_unverified`, `declared_label_only`, blockers, persisted independent rows.
- Honest retrospective entry vs genuine pre-tip contemporaneous local entry (strict cutoff and advisories).
- Future claimed decision rejection; labelled `fixture`/`scheduled_plan` exclusion and required label; exact tipoff/deadline equality not contemporaneous.
- Stable-ID authoritative import, idempotent replay, conflict detection; rejection of non-authoritative source, missing ID, observed-before-decision, future observation, invalid verified field.
- Independently dated evidence observed before cutoff imported later → `independently_verified_contemporaneous`; observed after cutoff → `independently_verified_retrospective`; partial field verification not counted as authoritative.
- Evidence mismatch/not-found rejection; append-only attachment revision preserving original decision row and prior evidence rows; idempotent attach/record replay; finalize carrying evidence additively.
- Restored legacy schema migration twice preserving legacy rows/results and synthesized `legacy_unverified` reads; existing evidence preserved across repeated migrations; attach to legacy row creates revision 1.
- Baseline-style legacy decision-ID idempotent replay without duplicate rows or fabricated evidence.
- Canonical identity differences across league/roster/season/matchup/scoring configurations; frozen duplicate selection independent of input order; additive summary counts preserving old keys.
- CLI `import-evidence`, `list-evidence`, `record` (with evidence, season, matchup), `list`, `finalize`, future-claim error JSON, excluded `scheduled_plan`, `attach-evidence` revision 2.

### Full suite

```sh
cd /home/aether/Documents/fantasy/fantasy-projections/fantasy_projections/subagent_work/fantasy-projections-track-goal-corrective-a18a-20261221-022627
mods=$(ls fantasy_projections/test_*.py | sed 's#/#.#g; s#\.py$##' | tr '\n' ' ')
OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2 NUMEXPR_NUM_THREADS=2 \
  /home/aether/Documents/fantasy/fantasy-projections/fantasy_projections/.venv/bin/python \
  -m unittest $mods -v
```

Result: **Ran 483 tests in 40.614s — 481 passed, 1 failure, 1 error**. Both non-passing cases are pre-existing baseline-copy environment gaps, reproduced identically against the read-only baseline (not caused by A18a):

1. `test_form_replay.ReplayRunnerTest.test_run_replay_short_circuits_unavailable_holdout_without_fitting` — `report["predeclaration"]["sha256Matches"]` false because the frozen `implementation/part-1-task-1-predeclaration-20261219-180746.md` is absent from the baseline/track copy (`implementation/` contract/artifacts are excluded from track copies). Reproduced on baseline: `Ran 1 test ... FAILED (failures=1)`.
2. `test_ml_components_real.RealComponentsIntegrationTests.setUpClass` — missing `implementation/artifacts/part2/task4-minutes/head_artifact`, `task5-shooting/training_split`, `task6-counts/model` fitted head artifacts in the copy. Reproduced on baseline: `Ran 0 tests ... FAILED (errors=1)`.

(Also note `python -m unittest discover -s fantasy_projections -t .` cannot import the directory because the package has no `__init__.py`; explicit module list above is the full-suite invocation.)

### Compile, OpenAPI, patch apply, baseline integrity

- `py_compile` passed for `fantasy_projections/lock_in.py`, `fantasy_projections/lock_in_migrations.py`, `fantasy_projections/__main__.py`, `fantasy_projections/test_lock_in_evidence.py`.
- OpenAPI JSON parses; new schemas present; existing tests reading OpenAPI passed in full suite.
- Patch apply check: copied baseline source files to `/tmp/opencode/a18a-apply-check`, ran `patch -p1 --dry-run` and `patch -p1` with `implementation/goal-corrective-a18a-patch-20261221-065014.diff` — all 7 files patched cleanly, patched files byte-identical to track, `py_compile` passed, and `fantasy_projections.test_lock_in_evidence` in the applied copy passed 16 tests (`Ran 16 tests ... OK`).
- Baseline/production DB integrity: main DB `/home/aether/Documents/fantasy/fantasy-projections/data/player-projections.sqlite3` SHA-256 `9db32d971b175486f56f3b6ee711ff2df8b60e0a9b5e7d18ce0d271f95474a03`; baseline copy `.../fantasy-projections-baseline-goal-corrective-20261221-022627/data/player-projections.sqlite3` SHA-256 `28b9d07a1a2c5fe6a1c858c5ba2374b116fd650cbea5a48286b108bc3926a1c7`. Both unchanged and match `BASELINE.json` recorded hashes. All write tests used temporary DBs; `/tmp/opencode/a18a-*` repro/apply/fixture temp directories were removed after verification.

## 6. Shared fixture and hashes

Published at `/home/aether/Documents/fantasy/fantasy-projections/fantasy_projections/subagent_work/fantasy-projections-goal-corrective-shared-20261221-022627/fixtures/a18a/` (synthetic only; not real evidence):

| File | SHA-256 |
| --- | --- |
| `README.md` | `d32c3d5729e80cde1bd51cd01d2ed8f03f4416b2f21b24adefd6d76ca4ca8c12` |
| `decision_evidence_shape.json` | `b5d6a41b4c9714567b4cbdb110b9c75a553f3c62d21ce731638cb2b0e97aaae7` |
| `evidence_records_fixture.json` | `85953b582e2313b7b1fd6aeb72616911358f172b388ded34cf1e988128bd8f62` |
| `reproduction_fixture.json` | `2b1e7ea1036e401de4fd87172b08ec1e57fe232e5fa4b46c5264f85ea78cc668` |
| `SHA256SUMS` | `9beb12581adcdf13d187d803fec73c4b975bfbace806578a393d386c5a753d99` |

- `sha256sum -c SHA256SUMS` passed all 4 files.
- `decision_evidence_shape.json` (fixture version `lock-in-decision-evidence-fixture-1`) carries constants/enums/CLI contract/field lists/error codes and generated expected examples: `importedEvidenceRecords` (3 synthetic records), `reproductionDecisionInitial` (`retrospective_local`), `reproductionDecisionAfterEvidenceRevision` (revision 2 `independently_verified_contemporaneous` with history preserved), `partialAuthorityContemporaneousDecision` (score-only authoritative evidence remains `contemporaneous_local` with `PARTIAL_AUTHORITATIVE_VERIFICATION` plus `TIMESTAMPS_LOCAL_SELF_REPORTED`), `listSummaryEvidenceExcerpt`, and `decisionSelection`.
- `evidence_records_fixture.json` is in CLI batch format `{"evidenceRecords":[...]}` with synthetic IDs `sleeper_verified:fixture-contemporaneous-p1`, `sleeper_verified:fixture-retrospective-p1`, `sleeper_verified:fixture-partial-p2`; each `detail` is marked `fixture: true` and synthetic.
- `reproduction_fixture.json` records the audit-reproduction arguments/outcomes and future-claim rejection contract.
- Durable generator: `implementation/goal-corrective-a18a-fixture-generator-20261221.py` (SHA-256 `29f8f67aec7be4104cc225acb62bfe49a42ed4349d89f20ef419a9bffbb33e84`), rerun deterministically; generated JSON hashes matched before/after rerun. Shared README has explicit handoff guidance for A11c/A18b/A18c and a synthetic-only warning (never use fixture IDs as real evidence or in real gates).

## 7. Coverage, limitations and blockers

Covered by implementation/tests:

- Immutable independent evidence fields and append-only revisions; legacy rows preserved/readable/idempotently replayable; migration twice.
- Retrospective/contemporaneous/independently-verified/excluded/legacy distinctions; exact cutoff equality behavior; future claims/evidence/record/attach rejections; stable-ID authoritative import/conflict/replay; partial verification.
- Canonical identity and deterministic frozen duplicate selection; additive list/summary/finalize/CLI outputs; OpenAPI additive schemas; docs.

Limitations / handoffs (not A18a blockers):

- No live Sleeper/NBA evidence fetch/ingestion client or genuine real evidence was created. A11/A11c must supply genuinely dated authoritative records; the allow-list and record contract are ready, and fixture records are synthetic-only and must not enter real gates.
- `form_replay.prospective_report` still grades all rows until **A18c** consumes this evidence contract/fixture and updates prospective report/release-gate inputs (exclude synthetic/retrospective/self-reported/label-only/excluded rows from authoritative prospective samples; deduplicate with the published helpers). `prospectiveEligibility.eligible` is a recording classification; A18c must enforce `authoritativeProspectiveEligible` plus real-data/snapshot/schedule/grading-coverage gates and report insufficient genuine samples when applicable.
- As-of finalization resolver behavior at `now_iso` (appearance/schedule revision cutoffs, append-only corrected results) remains **A18b**'s scope; A18a only preserves evidence fields/immutability and publishes cutoff/classification semantics.
- Legacy rows without evidence are marked `legacy_unverified` with synthesized read-only evidence; no historical times or verification are fabricated. Attaching evidence to a legacy row appends a new revision rather than mutating the original.
- Full-suite non-passing cases are pre-existing baseline-copy environment gaps (missing `implementation/` predeclaration/artifacts), not regressions; see section 5.
- No genuine decision evidence exists in the current data baseline, so no real authoritative prospective coverage claim is made.

## 8. Apply and integration instructions

### Apply the patch

From a writable baseline/integration copy:

```sh
cd /path/to/writable-baseline-copy
patch -p1 < /home/aether/Documents/fantasy/fantasy-projections/fantasy_projections/subagent_work/fantasy-projections-track-goal-corrective-a18a-20261221-022627/implementation/goal-corrective-a18a-patch-20261221-065014.diff
```

No manual DB migration is needed: `service.connect()` invokes `lock_in_migrations.migrate(db)` idempotently (schema v2 creates the two new tables/indexes on existing DBs); it can also be called directly twice without changing existing decision/result rows. Then run the targeted tests and full suite with the pinned venv/env prefix as in section 5.

### Handoff specifics

- **A18c:** consume `lock_in.py` evidence fields and `decision_groups`/`select_representative_decisions`/`decision_selection_report`; update `form_replay.prospective_report` and release-gate inputs to separate authoritative independently verified contemporaneous decisions (`authoritativeProspectiveEligible`, non-synthetic real evidence) from contemporaneous local self-reported, retrospective, excluded fixture/plan, label-only and legacy-unverified rows; report total/distinct/gradeable decisions, duplicates and true verified coverage; use `playerGameKeys`/`eventGameKeys` for player-game/event-week duplicate prevention across revisions/rosters. Use the shared fixture's `decisionSelection` and summary excerpt as contract expectations.
- **A18b:** implement as-of finalization with the actual cutoff and append-only results; preserve the immutable decision row and all `lock_in_decision_evidence` revisions (including original `recordedAt`/claimed `decisionAt` and cutoff semantics); keep existing finalize evidence fields additive and report pending until verified completion/observation as of `now_iso`. Use shared fixture for legacy/excluded/retrospective labels; do not rewrite evidence rows.
- **A11c:** adopt `LockInEvidenceRecord`/`LockInDecisionEvidence` shapes and import genuinely dated authoritative evidence via `import_evidence_batch` or `lock-in import-evidence --file`; attach late-arriving evidence with `attach_evidence` (new revision). Never import shared fixture records or fabricate observation/import clocks into real evidence gates; if no genuine decisions exist, expose the insufficient real sample.
