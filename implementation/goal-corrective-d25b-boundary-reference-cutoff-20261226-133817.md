# D25B — Enforce cutoff eligibility on explicit historical boundary references

**Assignment:** D25B (corrective goal D; [dispatch brief](goal-corrective-d-dispatch-brief-20261225-181422.md), roadmap [`plan/next-model-improvements.md`](../plan/next-model-improvements.md) lines 167–171).
**Status:** implementation complete in isolated track; no main source/plan edits; no candidate activation.
**Baseline:** run stamp `20261225-181422`; `fantasy_projections/subagent_work/fantasy-projections-baseline-goal-corrective-d-20261225-181422`; source tree SHA-256 `06697e766a6374be93e3655c5ffb99e4ddad8584ca7fd5cb6f9cc7c8a43f36dd` (282 files); plan SHA-256 `6cc08c85175fe881e3dec80a80f9b50f1386d06a0ad0868242137db95885d178`.
**Track:** `fantasy_projections/subagent_work/fantasy-projections-track-goal-corrective-d25b-20261225-181422`.
**Focused patch:** `implementation/goal-corrective-d25b-patch-20261226-133817.diff` (SHA-256 `b2a2476298c87837c328bc8169a352301cf9056445f80cef679bc662cc353fbb`; 6 changed files: 5 source files + 1 new 17-test module).

## 1. Scope and defect fixed

**Observed before (baseline).** `schedule.schedule_fixture_for_snapshot` accepted an explicit `boundary_revision_id` whenever the stored revision existed and matched league/season; it never checked that the revision was available at the snapshot's own historical `timestamp`. Its implicit cutoff lookup (`boundary_revision_for_cutoff`) and the player-history context lookup only compared `known_from`, ignoring a boundary revision's actual source observation time (`observed_at`). Consequently:

- A snapshot taken 2026-12-02 12:00 UTC referencing a same-scope Dec 6 boundary revision (with a Dec 1 edition available) returned the Dec 6 revision as `boundaryRevisionId`/`scheduleCalendar.revisionId`, marked its games week-verified from the late windows (`g_dec7` week 10), and reported the snapshot as non-provisional.
- A boundary revision claimed as `known_from` Dec 1 but actually observed Dec 6 12:00 UTC was selected implicitly for a Dec 2/Dec 5 cutoff as a verified calendar. Through `service.player_history` at a Dec 5 snapshot with a backdated edition, baseline reported week 9 as one verified scheduled game and awarded a final weekly high of 20.0 (`weeklyHighs.highs` `[('9', 20.0, True, 1)]`); the same backdated edition in Lock-In (`lock_in.record`/`finalize`, week 10, `sleeper_verified`) gave `prospectiveEligible: True`, empty `prospectiveBlockers`, and `finalize` `gradeStatus: "graded"`, `eligibilityVerified: True` with no boundary-invalid flag.

**Expected/after.** Snapshot boundary selection validates scope and exact historical cutoff with the canonical conservative observed-availability rule: evidence first observed after its claimed availability is not usable before the observation time unless an earlier publication is independently verified. An invalid future/foreign/observed-late explicit reference is rejected with an explicit reason, and either falls back to the newest earlier eligible same-scope edition with explicit fallback provenance, or (when none exists) returns an explicit invalid/missing evidence reason with no boundary-derived verified week membership. Invalid-boundary mismatches can never confer verified week membership, a final weekly high, or a prospective Lock-In grade.

**Reproduction probe** (synthetic contract-only; run from the baseline root, then from the track root after the fix):

```python
# /tmp/opencode/d25b-probe/probe.py (condensed; full script used temp DB under /tmp/opencode)
from pathlib import Path
from fantasy_projections import schedule, service
db = service.connect(Path("/tmp/opencode/d25b-probe/probe.sqlite3"))
raw = {"season": "2026", "teams": {"DEN": "DEN", "LAL": "LAL"}, "games": [
  {"gameId": "g_dec2", "week": 9, "date": "2026-12-02", "tipoff": "2026-12-02T18:00:00+00:00",
   "verifiedTipoff": "2026-12-02T18:00:00+00:00", "status": 1, "homeTeamId": "DEN", "awayTeamId": "LAL"},
  {"gameId": "g_dec7", "week": 9, "date": "2026-12-07", "tipoff": "2026-12-07T18:00:00+00:00",
   "status": 1, "homeTeamId": "DEN", "awayTeamId": "LAL"}]}
stored = schedule.store_schedule_revision(db, raw, source="nba_official_schedule",
    known_from="2026-12-01T00:00:00+00:00", season="2026")
EARLY = [{"week": 9, "startAt": "2026-12-01T05:00:00+00:00", "endAt": "2026-12-08T05:00:00+00:00"},
         {"week": 10, "startAt": "2026-12-08T05:00:00+00:00", "endAt": "2026-12-15T05:00:00+00:00"}]
LATE  = [{"week": 9, "startAt": "2026-12-01T05:00:00+00:00", "endAt": "2026-12-07T05:00:00+00:00"},
         {"week": 10, "startAt": "2026-12-07T05:00:00+00:00", "endAt": "2026-12-14T05:00:00+00:00"}]
early = schedule.import_boundaries(db, league="L", season="2026", known_from="2026-12-01T00:00:00+00:00",
    source="sleeper_matchup_calendar", verified=True, boundaries=EARLY)
late = schedule.import_boundaries(db, league="L", season="2026", known_from="2026-12-06T00:00:00+00:00",
    source="sleeper_matchup_calendar", verified=True, boundaries=LATE)
f = schedule.schedule_fixture_for_snapshot(db, league="L", schedule_version=stored["revisionId"],
    boundary_revision_id=late["revisionId"], timestamp="2026-12-02T12:00:00+00:00", season="2026")
print("explicit.calendar.revisionId", (f.get("scheduleCalendar") or {}).get("revisionId"))
print("explicit.boundaryRevisionId", f["boundaryRevisionId"])
print("explicit.boundaryFallbackUsed", f.get("boundaryFallbackUsed"))
print("explicit.boundaryRequestedRejected", f.get("boundaryRequestedRejected"))
print("explicit.boundaryEvidenceReason", f.get("boundaryEvidenceReason"))
print("explicit.games", [(g["gameId"], g["week"], g["weekAssignmentSource"], g["weekAssignmentVerified"]) for g in f["games"]])
print("explicit.provisional", f["provisional"])
back = schedule.import_boundaries(db, league="L2", season="2026", known_from="2026-12-01T00:00:00+00:00",
    observed_at="2026-12-06T12:00:00+00:00", source="sleeper_matchup_calendar", verified=True, boundaries=LATE)
stored2 = schedule.store_schedule_revision(db, raw, source="nba_official_schedule",
    known_from="2026-12-01T00:00:00+00:00", season="2026", revision_id="sch-l2")
i = schedule.schedule_fixture_for_snapshot(db, league="L2", schedule_version="sch-l2",
    timestamp="2026-12-02T12:00:00+00:00", season="2026")
print("implicit.calendar.revisionId", (i.get("scheduleCalendar") or {}).get("revisionId"))
print("implicit.boundaryRevisionId", i["boundaryRevisionId"])
print("implicit.games", [(g["gameId"], g["week"], g["weekAssignmentSource"], g["weekAssignmentVerified"]) for g in i["games"]])
print("implicit.provisional", i["provisional"])
```

Command (from `<baseline-or-track-root>`):

```bash
OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 NUMEXPR_NUM_THREADS=2 \
PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=. \
/home/aether/Documents/fantasy/fantasy-projections/fantasy_projections/.venv/bin/python \
/tmp/opencode/d25b-probe/probe.py
```

Before (baseline):

```text
early_id bnd-2026-ac3218bcc5913e6e
late_id bnd-2026-1c316bb81faa531c
explicit.calendar.revisionId bnd-2026-1c316bb81faa531c
explicit.boundaryRevisionId bnd-2026-1c316bb81faa531c
explicit.boundaryFallbackUsed None
explicit.boundaryRequestedRejected None
explicit.boundaryEvidenceReason None
explicit.games [('g_dec2', 9, 'sleeper_matchup_boundaries', True), ('g_dec7', 10, 'sleeper_matchup_boundaries', True)]
explicit.provisional False
backdated_id bnd-2026-7d90d5320d1cacd4
implicit.calendar.revisionId bnd-2026-7d90d5320d1cacd4
implicit.boundaryRevisionId bnd-2026-7d90d5320d1cacd4
implicit.games [('g_dec2', 9, 'sleeper_matchup_boundaries', True), ('g_dec7', 10, 'sleeper_matchup_boundaries', True)]
implicit.provisional False
```

After (track):

```text
early_id bnd-2026-ac3218bcc5913e6e
late_id bnd-2026-1c316bb81faa531c
explicit.calendar.revisionId bnd-2026-ac3218bcc5913e6e
explicit.boundaryRevisionId bnd-2026-ac3218bcc5913e6e
explicit.boundaryFallbackUsed True
explicit.boundaryRequestedRejected True
explicit.boundaryEvidenceReason BOUNDARY_REVISION_NOT_AVAILABLE_AT_CUTOFF
explicit.games [('g_dec2', 9, 'sleeper_matchup_boundaries', True), ('g_dec7', 9, 'sleeper_matchup_boundaries', True)]
explicit.provisional False
backdated_id bnd-2026-7d90d5320d1cacd4
implicit.calendar.revisionId None
implicit.boundaryRevisionId None
implicit.games [('g_dec2', 9, 'schedule_input', False), ('g_dec7', 9, 'schedule_input', False)]
implicit.provisional True
```

A second synthetic consumer probe (also run on both roots) on the same backdated edition at a Dec 5 snapshot confirmed: baseline `service.player_history` reported week 9 `scheduled=1`, `scheduleVerified=True`, `boundaryRevisionId=bnd-…` and `weeklyHighs.highs=[('9', 20.0, True, 1)]`; the track reports week 9 `scheduled=None`, `scheduleVerified=False`, `boundaryRevisionId=None`, coverage gaps `BOUNDARY_REVISION_OBSERVED_AFTER_CUTOFF` + `WEEK_ASSIGNMENT_PROVISIONAL`, `incompleteReasons` containing `BOUNDARY_REFERENCE_INVALID`, `weeklyHighs.highs=[]` with week 9 in `excludedIncompleteWeeks` — and awards high 20.0 once the snapshot is at/after Dec 6 12:00 UTC. Lock-In on that snapshot (`sleeper_verified`, week 10): baseline `prospectiveEligible=True`, `blockers=[]`, finalize `gradeStatus="graded"`/`eligibilityVerified=True`; track `prospectiveEligible=False` with blockers `['BOUNDARY_REVISION_OBSERVED_AFTER_CUTOFF','BOUNDARY_REFERENCE_INVALID']`, finalize `gradeStatus="excluded"`, `eligibilityVerified=False`, `reasonCodes` `['unverifiable_eligibility','boundary_reference_invalid']`, `flags.boundaryReferenceInvalid=True`, `scheduleVerification.boundaryReferenceInvalidGameIds=['g_dec7']`.

**Implemented.** Added canonical observation-time availability helpers and cutoff/scope-validating boundary selection in `schedule.py`; routed `schedule_fixture_for_snapshot` (and the implicit `resolved_schedule_games` / `schedule_state` boundary lookups) through it; propagated validated provenance through `player_schedule` context builders into player-history week counts and weekly-high blocking reasons; validated snapshot boundary identity in `lock_in._calendar_metadata` and blocked prospective eligibility/grading on invalid references (`lock_in` record/finalize). Older snapshots without boundary identity keep their prior metadata path.

## 2. Changed files

| Path | Change |
| --- | --- |
| `fantasy_projections/schedule.py` | +571/-28 lines: canonical boundary availability helpers (`boundary_revision_availability`, `boundary_revision_eligible_at`, `_boundary_earlier_publication_verified`), scope check and eligible-edition scan (`_boundary_scope_check`, `_eligible_boundary_revision_for_cutoff`), `boundary_revision_selection` + `boundary_selection_provenance` (`BOUNDARY_SELECTION_VERSION = "d25b-snapshot-boundary-selection-1"`), and `schedule_fixture_for_snapshot` rewritten to validate scope/cutoff with fallback provenance and additive `season` keyword; `resolved_schedule_games` and `schedule_state` use the eligible-edition selection. |
| `fantasy_projections/player_schedule.py` | +68/-8 lines: `context_from_fixture` accepts additive `source_kind`/`fixture_mode` for stored snapshot revisions and copies boundary provenance into coverage/result with a boundary evidence `reason` when a rejected reference leaves no boundary; `_build_context` propagates provenance keys and reason; `resolve_context` resolves snapshots carrying `scheduleVersion`/`boundaryRevisionId` through `schedule_fixture_for_snapshot`; `weekly_high_resolution`/`resolve_player_schedule` mark `BOUNDARY_REFERENCE_INVALID` in reasons/gaps and coverage (`boundaryReferenceInvalid`, `boundaryEvidenceReason`); `FINAL_HIGH_BLOCKING_REASONS` gains `BOUNDARY_REFERENCE_INVALID`. |
| `fantasy_projections/service.py` | +120/-15 lines in `player_history`: loads snapshot schedule via `schedule_fixture_for_snapshot(..., season=snapshot_season)` whenever `scheduleVersion` or `boundaryRevisionId` is present; derives `calendar` and context from the validated selection/fallback (or an explicit invalid-calendar dict); validates embedded snapshot calendars that carry revision identity/boundaries while preserving placeholder/legacy calendars; adds top-level `boundarySelection` and additive calendar provenance fields. |
| `fantasy_projections/lock_in.py` | +186/-7 lines: `_calendar_metadata(snapshot, *, db, league, season, cutoff)` validates explicit boundary identity (`snapshot.boundaryRevisionId` / calendar `revisionId` / `sources.schedule.boundaryRevisionId`) at the snapshot's `issuedAt` cutoff via `boundary_revision_selection`, returning selected/fallback metadata plus additive provenance keys and `boundaryRevisionInvalid`; `record()` copies provenance into `game_inputs`/`odds`; `_build_decision_evidence` adds blockers (`BOUNDARY_REFERENCE_INVALID` + reason) for invalid references or `BOUNDARY_REVISION_FALLBACK_USED` advisory for fallback; `_finalize_payload` forces `eligibilityVerified=False`, adds `flags.boundaryReferenceInvalid`, reason code `boundary_reference_invalid` and `scheduleVerification.boundaryReferenceInvalidGameIds`. |
| `fantasy_projections/history_aggregates.py` | +1 line: adds `BOUNDARY_REFERENCE_INVALID` to `WEEK_BLOCKING_REASONS` (mirrors `player_schedule.FINAL_HIGH_BLOCKING_REASONS`). |
| `fantasy_projections/test_d25b_boundary_cutoff.py` | New focused synthetic regression module (1110 lines, 17 tests; `BoundaryRevisionAvailabilityTest`, `SnapshotBoundaryFixtureTest`, `PlayerHistoryBoundaryConsumerTest`, `LockInBoundaryConsumerTest`). |

No fixture files, OpenAPI documents, or schemas were changed.

## 3. Implementation contract

- **Schema/migration:** none added or changed. Existing `schedule_revisions` / `matchup_week_boundaries` / `snapshots` / Lock-In tables are reused; the migration helper is unchanged.
- **Availability rule (`boundary_revision_availability(revision)`).** Returns `{effectiveAvailableAt, claimedKnownFrom, observedAt, observedAtExplicit, recordedAt, availabilityBasis, verifiedEarlierPublication}`. If a revision supplies a D03-style explicit effective field (`effectiveAvailableAt`/`effectiveAvailableFrom`/`effectiveKnownFrom`) it is used as-is (basis `d03_canonical_effective_availability` unless `availabilityBasis` given). Otherwise: `observedAt` later than `knownFrom` is conservatively treated as available at `observedAt` (`conservative_observed_at`; reason `BOUNDARY_REVISION_OBSERVED_AFTER_CUTOFF`) unless an additive independent-publication flag is present (`verifiedEarlierPublication`/`earlierPublicationVerified`/`publicationVerified`/`earlierPublicationIndependentlyVerified`/`availabilityVerified` true, or `sourceObservation.verifiedEarlierPublication`/`verifiedPublication` true → basis `verified_earlier_publication`, effective `knownFrom`). Observed-at-or-before `knownFrom` uses `knownFrom` (`known_from`); only `observedAt` → `observed_at`; neither → `None` (`missing`, reason `BOUNDARY_AVAILABILITY_UNKNOWN`). `recordedAt` (ingestion time) is reported separately and never substitutes for source availability.
- **Cutoff inclusivity.** `boundary_revision_eligible_at(revision, cutoff)` treats `effectiveAvailableAt == cutoff` as eligible (strict `>` rejects); timestamps require explicit timezones and are normalized to UTC (`+08:00` offsets compare correctly). `cutoff is None` means cutoff-unchecked (scope-only) eligibility, preserving oldest callers.
- **Selection contract (`boundary_revision_selection(db, *, league, season, boundary_revision_id, timestamp, embedded_revision)`).** Returns a JSON-serialisable record with `selectionVersion`, `requestedRevisionId`, `embeddedRevisionId`, `selectedRevisionId`, `selectedRevisionSource` (`stored_boundary_revision`/`embedded_calendar`), `status`, `fallbackUsed`, `requestedRejected`, `rejectionReason`, `reason`, `evidenceReason`, `cutoff`, `cutoffChecked`, `cutoffInvalid`, `scope{leagueId,season,scopeValidated}`, `selectedVerified`, `selectedProvisional`, `requested` (compact summary), `selected` (compact summary), `effectiveAvailableAt`, `availabilityBasis`, `candidateRejections` (deduplicated by revision+reason), and `selectedRevision` (full record; stripped by `boundary_selection_provenance`). Statuses: `explicit_eligible`, `explicit_embedded_eligible`, `explicit_cutoff_unchecked`, `embedded_eligible`, `embedded_cutoff_unchecked`, `fallback_eligible`, `invalid_reference_no_eligible_edition`, `cutoff_eligible`, `no_boundary_revision_available`. Reasons: `BOUNDARY_REVISION_NOT_FOUND`, `BOUNDARY_CUTOFF_INVALID`, `BOUNDARY_SCOPE_LEAGUE_MISMATCH`, `BOUNDARY_SCOPE_SEASON_MISMATCH`, `BOUNDARY_REVISION_OBSERVED_AFTER_CUTOFF`, `BOUNDARY_REVISION_NOT_AVAILABLE_AT_CUTOFF`, `BOUNDARY_AVAILABILITY_UNKNOWN`, `NO_MATCHUP_BOUNDARY_REVISION`.
- **Fallback semantics.** A rejected explicit reference (missing, wrong scope, invalid cutoff, unavailable at cutoff) selects the newest earlier eligible same-scope edition (canonical `boundary_revision_for_cutoff` first, then same-scope revisions ordered `known_from DESC, recorded_at DESC, revision_id DESC`, skipping ineligible ones) with `fallbackUsed=True`, `requestedRejected=True`, `rejectionReason`/`reason` equal to the rejection reason; no eligible edition (or no db/league/season for fallback) yields no boundary with the explicit rejection reason. Implicit lookups select the newest eligible edition (`cutoff_eligible`) or return `NO_MATCHUP_BOUNDARY_REVISION`/the first candidate rejection reason (e.g. observed-after-cutoff) with `candidateRejections` retained.
- **`schedule_fixture_for_snapshot(db, *, league=None, schedule_version=None, boundary_revision_id=None, timestamp=None, season=None)`.** `season` is an additive keyword (default `None`, baseline-compatible). Returns `None` for a missing/foreign/season-mismatched/future-known schedule revision. Rejects a schedule whose payload season conflicts with the requested season. Returned dict keeps baseline fields and adds `teams`, `nbaWeeks`, `boundaryRevisionRequestedId`, `boundarySelection`, `boundaryEvidenceReason`, `boundaryFallbackUsed`, `boundaryRequestedRejected`, `boundaryRejectionReason`; `boundaryRevisionId`/`scheduleCalendar` are the selected (or fallback) edition or `None`. When a rejected reference leaves no eligible boundary, game weeks are left unverified: `weekAssignmentVerified=False` and any boundary-derived source label is replaced by `boundary_reference_invalid_provisional` (raw NBA week labels stay unverified). `resolved_schedule_games`/`schedule_state` use the same eligible selection so implicit snapshot context resolution honors observation availability.
- **Player-history consumer.** `service.player_history` passes the snapshot season and validates `scheduleVersion`/`boundaryRevisionId` through `schedule_fixture_for_snapshot`; the returned `scheduleCalendar` is the selected/fallback edition with additive provenance keys (`boundarySelection`, `boundaryEvidenceReason`, `boundaryRequestedRejected`, `boundaryFallbackUsed`, `boundaryRevisionRequestedId`, `boundaryRejectionReason`, `boundaryEvidenceReason`); top-level `boundarySelection` is added. `player_schedule.context_from_fixture(..., source_kind="stored_schedule_revision", fixture_mode=False)` builds the play context from the same fixture (so week counts and weekly highs agree with the calendar), with `coverage`/result carrying provenance and `boundaryReferenceInvalid`/`boundaryEvidenceReason` when rejected. Rejected-without-fallback produces `coverageGaps` including the evidence reason and `WEEK_ASSIGNMENT_PROVISIONAL`, week `incompleteReasons` containing `BOUNDARY_REFERENCE_INVALID`, `finalHighMayChange=True`, and week exclusion from `weeklyHighs`. Embedded snapshot calendars are validated only when they carry revision identity/boundaries; unavailable-calendar placeholders and legacy snapshots without `scheduleVersion`/`boundaryRevisionId`/calendar keep baseline behaviour (`boundarySelection: None`, calendar unavailable marker preserved).
- **Lock-In consumer.** `_calendar_metadata` validates only when an explicit boundary identity exists (`snapshot.boundaryRevisionId`, calendar `revisionId`, or `sources.schedule.boundaryRevisionId`); snapshots without identity keep the baseline metadata path and emit no new keys (decision identity unchanged for them). Validated snapshots add `boundaryRevisionRequestedId`, `boundaryRevisionRequestedRejected`, `boundaryRevisionRejectionReason`, `boundaryRevisionFallbackUsed`, `boundaryRevisionInvalid`, `boundaryRevisionSelectionStatus`, `boundaryRevisionEffectiveAvailableAt`, `boundaryRevisionEvidenceReason`, `boundarySelection` to odds and `gameInputs`. An invalid reference (rejected and no eligible fallback) adds blockers `[rejectionReason/evidenceReason, "BOUNDARY_REFERENCE_INVALID"]` to `prospectiveEligibility` (so `prospectiveEligible`/`authoritativeProspectiveEligible` are `False`) and the stored decision records `boundaryRevisionInvalid=True`; finalize forces `eligibilityVerified=False`, adds `flags.boundaryReferenceInvalid=True`, reason code `boundary_reference_invalid` and `scheduleVerification.boundaryReferenceInvalidGameIds`. A fallback adds advisory `BOUNDARY_REVISION_FALLBACK_USED` (plus the rejection reason) without a boundary-invalid blocker, and the fallback edition's ordered week calendar replaces a rejected late edition's saved `weekOrder`.

## 4. Verification commands and results

All commands ran from the track root with the pinned interpreter and the brief's environment:

```bash
OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 NUMEXPR_NUM_THREADS=2 \
PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=. \
/home/aether/Documents/fantasy/fantasy-projections/fantasy_projections/.venv/bin/python ...
```

- **Static compile:** `python -m py_compile fantasy_projections/schedule.py fantasy_projections/player_schedule.py fantasy_projections/lock_in.py fantasy_projections/service.py fantasy_projections/history_aggregates.py fantasy_projections/test_d25b_boundary_cutoff.py` → `PY_COMPILE_OK`.
- **New focused tests:** `python -m unittest fantasy_projections.test_d25b_boundary_cutoff -v` → **17 tests, OK** (0.285 s).
- **Closest existing modules, batch 1** (`test_history_window`, `test_lock_in_evidence`, `test_c24_league_season_scope`, `test_c10b_origin_context`, `test_c04_weekly_gate_binding`, `test_c05_decision_evidence_asof`, `test_c15a_history_participation`, `test_revision_store`): **118 tests ran, 1 error (environmental), 1 skipped**. The only error is `test_c15a_history_participation…test_http_cli_service_last_n_team_games_share_identity_and_thresholds` failing with `PermissionError: [Errno 1] Operation not permitted` when binding a local socket; the identical error occurs on the frozen baseline in this sandbox and is unrelated to D25B.
- **Closest existing modules, batch 2** (`test_projections`, `test_form`, `test_b07_finalization_idempotence`, `test_finalization_asof`, `test_prospective_sample`, `test_c06_replay_response_order`, `test_exact_weekly_probability`, `test_grading_consumers`, `test_thresholds`, `test_role_event_revisions`, `test_c16a_form_weekly_replay`, `test_game_set_coverage`): **324 tests ran, 8 errors (all environmental), 2 skipped**. All 8 are the same failures reproduced identically on the frozen baseline: socket `PermissionError` in `test_projections` (4 tests), `test_thresholds` (2 tests) and the HTTP CLI test, plus `FileNotFoundError: …/README.md` in `test_exact_weekly_probability` and `test_game_set_coverage` because the isolated track copy contains only the package/plan/implementation subtrees. No functional or assertion failures were introduced.
- **Full suite was intentionally not run** (per brief; the integration coordinator runs it).
- **Patch generation and verification:** generated with `subagent_work/d-goal-tools/make_patch.py` (6 files, 2056 insertions, 58 deletions; patch SHA-256 above). On a fresh copy at `/tmp/opencode/d25b-applycheck`:
  - `git apply --check <patch>` → exit 0, no output (`APPLY_CHECK_OK`)
  - `git apply <patch>` → `APPLY_OK`
  - `diff -r --exclude='__pycache__' fantasy_projections <track>/fantasy_projections` → `DIFF_TRACK_MATCH`
- **Main tree untouched:** `sha256sum data/player-projections.sqlite3 data/backups/player-projections-main-backup-20261224-183136.sqlite3` → `f548e75e8bcf843764383670bcb01f878059915d5e4576bc40f0d13901cf01b3` and `0b3f8b7a8205bc03312904da81fcfafc675606450a8d447ca5ff39330f621987`, matching the baseline manifest. Only read-only SQLite queries (`mode=ro`) were made against the main DB; no refresh, migration or write occurred there.

## 5. Regression coverage

Synthetic contract-only fixtures in `fantasy_projections/test_d25b_boundary_cutoff.py`:

1. **Availability rules and verified earlier publication** (`test_availability_rules_and_verified_earlier_publication`): legacy `knownFrom`-only, explicit later observation (conservative), observation earlier than `knownFrom`, independently verified earlier publication (three metadata spellings), D03 canonical explicit effective field, missing evidence (`BOUNDARY_AVAILABILITY_UNKNOWN`), cutoff-`None`, same-instant inclusive and UTC-offset boundaries.
2. **Selection validation and provenance** (`test_selection_validation_errors_and_provenance`): eligible explicit selection and provenance JSON/field stripping, season spelling normalization (`2026-27`), invalid cutoff timestamp (`BOUNDARY_CUTOFF_INVALID`), wrong league/season rejection plus fallback with deduplicated candidate rejections, late reference with no fallback in its own scope (`BOUNDARY_REVISION_NOT_AVAILABLE_AT_CUTOFF`).
3. **Dec 2 snapshot vs Dec 6 boundary with Dec 1 edition** (`test_dec2_snapshot_cannot_use_dec6_boundary_and_uses_dec1_fallback` — roadmap headline): late edition never used, fallback to Dec 1 with `boundaryRevisionRequestedId`/`boundaryRequestedRejected`/`boundaryFallbackUsed`/`boundaryEvidenceReason`, Dec 7 game week 9 from the early edition (not week 10), verified/non-provisional fallback calendar.
4. **Same-ID replay and implicit agreement** (`test_explicit_eligible_same_id_replay_matches_implicit_selection`): explicit eligible request, identical replay provenance, agreement with implicit cutoff selection on boundaries/games, correction visible at Dec 7 (late edition eligible, game moves to week 10), earlier edition still eligible when referenced later.
5. **Future observation with earlier declared publication** (`test_future_observation_with_earlier_declared_publication`): backdated edition rejected implicitly (reason/candidate rejection/effective time) and explicitly, at DEC2 and before; unverified game membership; edition usable at its actual observation instant (Dec 6 12:00 UTC); verified earlier-publication edition accepted at Dec 2 as `verified_earlier_publication`.
6. **Same-instant behavior** (`test_same_instant_boundary_and_schedule_availability`): boundary `knownFrom` in `+08:00` equal to snapshot UTC instant eligible; one second before rejected; schedule `knownFrom` inclusive and one second earlier returns `None`.
7. **Wrong league/season** (`test_wrong_league_and_season_references`): foreign league and foreign season references rejected with specific reasons, fallback to eligible same-scope edition when present, invalid without fallback (unverified games), requested season mismatch on schedule returns `None`.
8. **Missing revision and missing older editions** (`test_missing_revision_and_missing_older_editions`): unknown explicit ID with fallback (`BOUNDARY_REVISION_NOT_FOUND`), late reference with no older edition (invalid, boundaries empty, unverified games), unknown ID with no fallback, missing schedule version and future schedule `None`.
9. **Player history week counts/highs with correction visibility** (`test_player_history_dec2_snapshot_uses_early_edition_and_provenance`): Dec 2 snapshot referencing late boundary returns early calendar + provenance, `historySource.schedule` agrees, week 9 scheduled 2 / week 10 0 (early edition), week 9 incomplete (future game) and excluded from weekly highs; Dec 7 snapshot uses late edition, week 9 scheduled 1, week 10 scheduled 1 and awards high 20.0.
10. **Backdated observation cannot confer week counts or weekly high** (`test_backdated_observation_never_confers_week_counts_or_high`): Dec 5 snapshot with known-Dec-1/observed-Dec-6 edition yields unavailable calendar (`BOUNDARY_REVISION_OBSERVED_AFTER_CUTOFF`), week 9 scheduled `None`/unverified/`boundaryRevisionId None`, gaps/reasons with `BOUNDARY_REFERENCE_INVALID`, no weekly high and exclusion record; after Dec 6 the edition is eligible and awards high 20.0.
11. **Embedded snapshot calendar validation and legacy placeholders** (`test_embedded_snapshot_calendar_validated_and_placeholders_preserved`): rejected embedded backdated calendar (no fallback), embedded calendar fallback to earlier edition with provenance, legitimate embedded calendar accepted as `explicit_eligible`, unavailable placeholder calendar preserved without conjuring an identity.
12. **Legacy snapshot compatibility (player history)** (`test_legacy_snapshot_without_boundary_metadata_preserves_history`): snapshot without schedule/boundary metadata still returns history with `boundarySelection: None` and the baseline unavailable-calendar marker.
13. **Context/weekly-resolution consumer contract** (`test_resolve_context_and_weekly_resolution_follow_eligible_edition`): `player_schedule.resolve_context` fallback edition (Dec 2), correction-visible edition (Dec 7), backdated implicit context rejected with unverified games, `weekly_high_resolution` marks `scheduleVerified=False`, `BOUNDARY_REFERENCE_INVALID`, gap reason, `finalHighMayChange=True` and coverage `boundaryReferenceInvalid`/`boundaryEvidenceReason`.
14. **Lock-In invalid reference blocks prospective eligibility and grade** (`test_invalid_boundary_reference_blocks_prospective_eligibility_and_grade`): recording a decision on a backdated snapshot yields `prospectiveEligible=False`, blockers with both reason and `BOUNDARY_REFERENCE_INVALID`, additive `gameInputs`/`odds` provenance, and finalize `gradeStatus="excluded"`, `eligibilityVerified=False`, `flags.boundaryReferenceInvalid=True`, reason codes and invalid game IDs.
15. **Lock-In fallback advisory and replay** (`test_fallback_boundary_advisory_and_idempotent_replay`): fallback edition metadata, advisory codes (no invalid blocker), `prospectiveEligible=True`, odds selected game set, and idempotent replay with the same `decisionId`.
16. **Lock-In game set after calendar correction** (`test_lock_in_game_set_follows_calendar_correction_visibility`): Dec 2 snapshot (fallback week 9) records week 9 with the Dec 7 game; Dec 7 snapshot (correction visible, game week 10) rejects week 9 and accepts week 10 with explicit-eligible provenance.
17. **Legacy Lock-In metadata** (`test_legacy_snapshot_without_calendar_preserves_lock_in_metadata`): snapshot without calendar/boundary identity keeps `boundaryRevisionId=None`, unverified boundary metadata, and no boundary-invalid blocker.

## 6. Limitations, handoff and merge instructions

- **Dependency — D03 (`schedule.py` boundary ingestion and canonical observed-availability rule).** D03 was not present in the frozen baseline; this track implements a local conservative rule in `schedule.py` (`boundary_revision_availability`, `boundary_revision_eligible_at`, `_boundary_earlier_publication_verified`) and calls the existing canonical `boundary_revision_for_cutoff` first, then verifies/skips ineligible editions itself (`_eligible_boundary_revision_for_cutoff`). **Recommended order: integrate D03 first, then reconcile at function level** so `boundary_revision_availability` delegates to D03's canonical helper/resolver (or D03's `boundary_revision_for_cutoff` already returns only observation-eligible editions). Additive fields honored when present: `effectiveAvailableAt`/`effectiveAvailableFrom`/`effectiveKnownFrom`, `availabilityBasis`, `verifiedEarlierPublication` (also inside `sourceObservation`). Collision points in `schedule.py`: helpers inserted after `boundaries_for_cutoff` (baseline ~line 850), `schedule_fixture_for_snapshot` (baseline 1647–1712), `resolved_schedule_games` (baseline 1581–1640) and `schedule_state` (baseline 2116). Note `resolve_game` (D03/D27) still calls `boundary_revision_for_cutoff` directly and was not edited here; after D03 is merged its canonical resolver supplies the same observation-time rule to `resolve_game` and `final_resolution`.
- **Dependency — D25a (NBA schedule revision storage/selection) and D27 (`resolve_game` scope/identity).** D25b relies on `store_schedule_revision`/`_latest_schedule_row` and `schedule_fixture_for_snapshot`'s schedule lookup (we pass `season=season_norm` to `_latest_schedule_row`). Shared file `schedule.py`: no direct hunk overlap with `resolve_game`, but `resolved_schedule_games`/`schedule_state` now call `_eligible_boundary_revision_for_cutoff`. Merge in parallel and rerun `test_d25b_boundary_cutoff`, `test_history_window`, `test_projections` schedule tests after reconciling D25a's A→B→A/late-backfill semantics with availability filtering.
- **Shared consumers — D12 (cutoff vs publication), D16 (snapshot identities), D07 (UTC order).** D25b edits `service.player_history` (baseline 3646–3800), `lock_in._calendar_metadata`/`record`/`_build_decision_evidence`/`_finalize_payload` (baseline ~5178, 5652–5797, 3731, 6501–7024), `player_schedule` context builders (`context_from_db`/`context_from_fixture`/`resolve_context`/`weekly_high_resolution`) and a one-line `history_aggregates.WEEK_BLOCKING_REASONS` addition (also touched by D20/D37 work). D16 owns canonical snapshot identity/availability and Lock-In snapshot lookup: preserve D16's identity/conflict rules when applying our boundary-identity validation, and ensure the snapshot `issuedAt`/publication cutoff used for boundary validation matches D12/D16's selected snapshot cutoff. Our availability rule concerns boundary-evidence observation time, separate from forecast publication availability.
- **Lock-In decision identity note.** For snapshots with no boundary identity (all 10 main-DB snapshots and 0 saved Lock-In decisions, checked read-only), `_calendar_metadata` returns the baseline keys, so decision IDs are unchanged. For snapshots carrying boundary identity, the validated provenance keys are now part of `odds`/`gameInputs` and therefore of the identity hash (a fallback-based decision no longer collides with an explicit-reference decision). If the coordinator requires baseline-stable IDs even for valid boundary snapshots, add the new `boundaryRevision*`/`boundarySelection` keys to `game_sets.COVERAGE_ADDITIVE_KEYS` (shared file owned by game-set work) or strip them in `odds_identity_view`; do not silently drop them for invalid references.
- **Coordinator checks to rerun:** apply patch to a fresh baseline, run `test_d25b_boundary_cutoff` plus `test_history_window`, `test_lock_in_evidence`, `test_c24_league_season_scope`, `test_c10b_origin_context`, `test_c04_weekly_gate_binding`, `test_c05_decision_evidence_asof`, `test_c15a_history_participation`, `test_projections`, `test_form`, `test_revision_store`, `test_game_set_coverage`, `test_exact_weekly_probability`, then the full suite in the integrated copy (not the isolated track). Note the sandbox environmental failures observed identically on baseline: local-socket `PermissionError` in HTTP CLI tests and missing top-level `README.md` docs in the stripped track (not present in main). Recheck API/CLI JSON for `player_history`/Lock-In additively and confirm no forecast distributions or scoring weights changed.
- **Portable reproduction command** (from integrated source root with the pinned Python/PYTHONPATH; synthetic fixtures, no network/DB writes):
  ```bash
  OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 NUMEXPR_NUM_THREADS=2 \
  PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=. <pinned-python> -m unittest \
  fantasy_projections.test_d25b_boundary_cutoff -v
  ```
  Headline case: `… -m unittest fantasy_projections.test_d25b_boundary_cutoff.SnapshotBoundaryFixtureTest.test_dec2_snapshot_cannot_use_dec6_boundary_and_uses_dec1_fallback -v` (expects OK; on the frozen baseline the late Dec 6 edition is selected and `g_dec7` becomes week 10).
- **Limitations / missing real-data verification.** No network or real data was used; all tests are synthetic contract fixtures. Real historical boundary revisions (e.g. genuine backdated publications with independently verified earlier evidence) were not available; the `verifiedEarlierPublication` metadata shape is an additive contract proposal for D03 reconciliation. `schedule.resolve_game`/final resolution grading-time boundary choice was not modified (D03/D27). Older snapshots without boundary metadata were tested through synthetic legacy shapes matching the main DB's snapshot bodies (which predate `scheduleVersion`/`scheduleCalendar`). Temporary probe/test scratch under `/tmp/opencode/d25b-*` was removed/cleaned.

Only this report and the focused patch were written in main `implementation/`; no main source, plan, database, backup, frozen-baseline, d-goal-tools or other-track files were modified.
