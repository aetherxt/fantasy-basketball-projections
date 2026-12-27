# D27 — Enforce explicit NBA schedule scope, identity and verification mode

**Assignment:** D27 (corrective goal D; [dispatch brief](goal-corrective-d-dispatch-brief-20261225-181422.md), roadmap [`plan/next-model-improvements.md`](../plan/next-model-improvements.md) lines 177–181; linked audit [`audit-pre-fix-schedule-provenance-20261225-050941.md`](audit-pre-fix-schedule-provenance-20261225-050941.md) D27 row and reproduction details).
**Status:** implementation complete in isolated track; no main source/plan edits; no candidate activation.
**Baseline:** run stamp `20261225-181422`; `fantasy_projections/subagent_work/fantasy-projections-baseline-goal-corrective-d-20261225-181422`; source tree SHA-256 `06697e766a6374be93e3655c5ffb99e4ddad8584ca7fd5cb6f9cc7c8a43f36dd` (282 files); plan SHA-256 `6cc08c85175fe881e3dec80a80f9b50f1386d06a0ad0868242137db95885d178`.
**Track:** `fantasy_projections/subagent_work/fantasy-projections-track-goal-corrective-d27-20261225-181422`.
**Focused patch:** `implementation/goal-corrective-d27-patch-20261226-113132.diff` (SHA-256 `f1a99785043d7c22589b8bc0d6d055b2dc4ef8f5ce8845b1ae5739f71a1d545b`; 2 changed files: 1 modified source file + 1 new test module).

## 1. Scope and defect fixed

**Observed before (baseline).** `schedule.resolve_game` inferred a season from the saved date/cutoff and, when that lookup missed, retried with no season filter; an explicit `season="2026"` request therefore returned a verified season-2025 revision, verified 2025 actual tipoff and `resolutionStatus="verified"`. `_lookup_schedule_game` returned the first matching alias/replacement in payload order, so two contradictory official aliases for the same old game ID both resolved as verified and reversing their order changed the selected `resolvedGameId`. `store_schedule_revision(..., allow_verified=False)` only applied the verification switch in the raw NBA `leagueSchedule` parser; a normalized `games[]` payload kept `verifiedTipoff`, and resolution reported `timingVerified=true`, `tipoffSource="verified_actual_start"`, `resolutionStatus="verified"`. In addition, duplicate game IDs in one payload were never checked, and ambiguous inferred season scope silently selected by revision/SQL order.

**Expected/after.** Explicit season scope is never satisfied by another season's revision. Ambiguous inferred scope and conflicting alias/duplicate identity are reported deterministically as unverified refusals instead of selecting by array/SQL order. Several distinct replacements claimed for one old game mark identity unverified. A normalized import with `allow_verified=False` suppresses verified starts and keeps the suggested scheduled time separate and unverified. Scorecard, historical lookup (`schedule_state`) and the weekly gate (`lock_in.finalize` / `final_resolution`) refuse the unverified identity or timing without fabricating a DNP.

**Reproduction probe** (synthetic temporary SQLite under `/tmp/opencode/d27-*`; no main DB or network; run once from the baseline root and once from the track root):

```python
import json, tempfile
from pathlib import Path
from fantasy_projections import schedule
from fantasy_projections.service import connect

def game(gid, *, date="2026-12-11", tipoff="2026-12-11T22:00:00Z", verified=None,
         week=8, home="MIA", away="CHI",
         home_id="1610612748", away_id="1610612741"):
    return {"gameId": gid, "date": date, "week": week, "tipoff": tipoff,
            "scheduledTipoff": tipoff, "verifiedTipoff": verified,
            "home": home, "away": away,
            "homeTeamId": home_id, "awayTeamId": away_id}

with tempfile.TemporaryDirectory(prefix="d27-probe-", dir="/tmp/opencode") as tmp:
    db = connect(Path(tmp) / "season.db")
    schedule.store_schedule_revision(
        db, {"season": "2025", "games": [game("0022500801", date="2025-12-11",
            tipoff="2025-12-11T22:00:00Z", verified="2025-12-11T22:10:00Z")]},
        source="nba_official_record", known_from="2025-12-01T00:00:00Z",
        season="2025")
    r = schedule.resolve_game(db, "1", "0022500801", season="2026", actual=True,
        saved={"date": "2026-12-11", "week": 8, "tipoff": "2026-12-11T22:00:00Z"})
    print("explicit_season:", json.dumps({k: r.get(k) for k in (
        "season", "revisionId", "identityVerified", "identityStatus",
        "resolutionStatus", "timingVerified", "resolvedTipoff")}, sort_keys=True))
    db.close()

    for label, order in (("A,B", ["0022600898", "0022600899"]),
                         ("B,A", ["0022600899", "0022600898"])):
        db = connect(Path(tmp) / f"alias-{label.replace(',', '')}.db")
        schedule.store_schedule_revision(db, {"season": "2026", "games": [
            game(order[0], verified="2026-12-11T22:00:00Z"),
            game(order[1], verified="2026-12-11T22:00:00Z")],
            "gameIdAliases": [
                {"fromGameId": "0022600805", "toGameId": order[0],
                 "identitySource": "nba_official_schedule"},
                {"fromGameId": "0022600805", "toGameId": order[1],
                 "identitySource": "nba_official_schedule"}]},
            source="nba_official_schedule", known_from="2026-12-12T00:00:00Z",
            season="2026")
        r = schedule.resolve_game(db, "1", "0022600805", actual=True,
            saved={"date": "2026-12-11", "week": 8, "tipoff": "2026-12-11T22:00:00Z"})
        print(f"aliases[{label}]:", json.dumps({k: r.get(k) for k in (
            "resolvedGameId", "identityVerified", "identityStatus",
            "resolutionStatus")}, sort_keys=True))
        db.close()

    db = connect(Path(tmp) / "normalized.db")
    stored = schedule.store_schedule_revision(db, {"season": "2026", "games": [
        game("0022600877", verified="2026-12-11T22:05:00Z")]},
        source="nba_official_record", known_from="2026-12-12T00:00:00Z",
        season="2026", allow_verified=False)
    r = schedule.resolve_game(db, "1", "0022600877", actual=True)
    print("normalized_allow_verified_false:", json.dumps({
        "storedVerifiedTipoff": stored["payload"]["games"][0].get("verifiedTipoff"),
        "verifiedTipoff": r.get("verifiedTipoff"),
        "scheduledTipoff": r.get("scheduledTipoff"),
        "timingVerified": r.get("timingVerified"),
        "tipoffSource": r.get("tipoffSource"),
        "resolutionStatus": r.get("resolutionStatus")}, sort_keys=True))
    db.close()
```

Command:

```bash
cd <baseline-or-track-root>
OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 NUMEXPR_NUM_THREADS=2 \
PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=. \
/home/aether/Documents/fantasy/fantasy-projections/fantasy_projections/.venv/bin/python \
/tmp/opencode/d27-work/probe_report.py
```

Before (baseline):

```text
explicit_season: {"identityStatus": "unchanged", "identityVerified": true, "resolutionStatus": "verified", "resolvedTipoff": "2025-12-11T22:10:00+00:00", "revisionId": "sched-2025-09e0a493b9fc9d27", "season": "2025", "timingVerified": true}
aliases[A,B]: {"identityStatus": "verified_alias", "identityVerified": true, "resolutionStatus": "verified", "resolvedGameId": "0022600898"}
aliases[B,A]: {"identityStatus": "verified_alias", "identityVerified": true, "resolutionStatus": "verified", "resolvedGameId": "0022600899"}
normalized_allow_verified_false: {"resolutionStatus": "verified", "scheduledTipoff": "2026-12-11T22:00:00+00:00", "storedVerifiedTipoff": "2026-12-11T22:05:00+00:00", "timingVerified": true, "tipoffSource": "verified_actual_start", "verifiedTipoff": "2026-12-11T22:05:00+00:00"}
```

After (track):

```text
explicit_season: {"identityStatus": "season_scope_mismatch", "identityVerified": false, "resolutionStatus": "identity_unverified", "resolvedTipoff": "2026-12-11T22:00:00+00:00", "revisionId": null, "season": "2026", "timingVerified": false}
aliases[A,B]: {"identityStatus": "conflicting_alias", "identityVerified": false, "resolutionStatus": "identity_unverified", "resolvedGameId": null}
aliases[B,A]: {"identityStatus": "conflicting_alias", "identityVerified": false, "resolutionStatus": "identity_unverified", "resolvedGameId": null}
normalized_allow_verified_false: {"resolutionStatus": "scheduled_time_fallback", "scheduledTipoff": "2026-12-11T22:00:00+00:00", "storedVerifiedTipoff": null, "timingVerified": false, "tipoffSource": "scheduled_time_fallback", "verifiedTipoff": null}
```

**Implemented.** In `schedule.py`: (1) explicit-season resolution only queries the explicit season and reports `season_scope_mismatch` with `availableGameSeasons` when the game only exists in other cutoff-visible seasons; (2) inferred season selection scans cutoff-visible schedule revisions that mention the game ID, accepts a unique resolving season (including a labelled `inferredSeasonFallback`), and reports `season_scope_ambiguous` rather than choosing by row order when several seasons match; (3) alias/replacement claims are parsed canonically for both maps and lists, collected across cut-off-visible revisions, merged deterministically for repeated equivalent claims, and reported as `conflicting_alias` when several distinct replacements are claimed for one old game ID; (4) duplicate game IDs in one payload are validated on raw parse and normalized import — different-team duplicates are rejected, same-matchup differing rows remain the established reschedule representation but resolve as `conflicting_duplicate_game_id` unverified instead of taking array order, and exact duplicate rows remain accepted and resolve unchanged; (5) `parse_nba_schedule` and `normalize_schedule_games` honor `allow_verified`, and `store_schedule_revision` passes it through the normalized branch, suppressing verified starts and recording `verifiedTipoffSuppressed` while leaving `scheduledTipoff`/`tipoff` untouched; (6) all refusal paths set `identityVerified=false`/`resolutionStatus="identity_unverified"`/`gradingEligible=false`, so existing scorecard, Lock-In, evaluation and final-resolution consumers refuse grading rather than fabricating a DNP. No schema or migration was added.

## 2. Changed files

| Path | Change |
| --- | --- |
| `fantasy_projections/schedule.py` | Modified: canonical alias parsing/validation (`_iter_schedule_alias_claims`, `_validate_schedule_identity`, `_validate_duplicate_game_identities`, `_team_identity_conflict`), deterministic identity conflict helpers (`_conflicting_identity`, `_conflicting_duplicate_identity`, `_season_scope_identity`, `_merge_identity_records`, `_matching_schedule_seasons`), season-scope/verification-mode handling in `_lookup_schedule_game`, `resolve_game`, `parse_nba_schedule`, `normalize_schedule_games`, `store_schedule_revision`. |
| `fantasy_projections/test_d27_schedule_scope_identity.py` | New focused regression suite (8 tests) covering explicit/implicit scope, aliases/conflicts/duplicates, verification mode, rollover, and scorecard/Lock-In/history integration. |

## 3. Implementation contract

- **No schema, table, migration or model/scoring version change.** All new fields are additive on resolver results/provenance; existing fields and fallbacks remain.
- **`resolve_game` additive fields:** `seasonScope` (`"explicit"` or `"inferred"`), `seasonScopeDetail` (`{scope, requestedSeason, resolvedSeason, inferredCandidateSeasons, inferredFallback, matched, mismatch, ambiguous, availableGameSeasons}`), and top-level `seasonRequested`, `seasonMatched`, `seasonAmbiguous`, `seasonMismatch`, `availableGameSeasons`, `inferredSeasonFallback`, `identityConflict`, `candidateGameIds`. `provenance["season"]` mirrors `seasonScopeDetail`. Season values are normalized start years (`2026`, `2026-27` → `2026`).
- **Identity statuses:** existing `unchanged`, `not_in_schedule`, `unverified_alias`, `verified_alias` retained; new `conflicting_alias`, `conflicting_duplicate_game_id`, `season_scope_mismatch`, `season_scope_ambiguous`. For the new refusal statuses: `identityVerified=false`, `changedGameId=false`, `resolvedGameId=null`, `identityConflict=true` only for the two conflict statuses, `resolutionStatus="identity_unverified"`, `gradingEligible=false`, `identitySource` is the conflicting revision's source (`schedule_season_scope` for scope refusals), and `candidateGameIds` is the sorted set of distinct claimed replacement IDs or `[requestedGameId]` for duplicate conflict.
- **Conflict evidence:** `identityEvidence` for `conflicting_alias` is `{conflictReason: "multiple_distinct_replacements", requestedGameId, candidateGameIds (sorted), candidates: [{resolvedGameId, identityVerified, identitySource, identityStatus, identityEvidence}]}` sorted by target/source/canonical evidence so alias and revision order do not affect the result. For `conflicting_duplicate_game_id` it is `{conflictReason: "conflicting_duplicate_game_id", requestedGameId, candidateGameIds: [requestedGameId]}`. Repeated equivalent aliases to one target merge deterministically, preferring a verified claim and then a stable sort key; a single verified alias still resolves as before (`verified_alias`, `verified`).
- **Import validation:** alias entries accept the existing map/list forms (`gameIdAliases`, `identityAliases`, `gameIdReplacements`; target keys `toGameId`/`newGameId`/`replacementGameId`/`gameId`/`to`/`new`; old keys `fromGameId`/`oldGameId`/`from`/`originalGameId`/`replacesGameId`). Strict import validation raises `ValueError` for malformed alias shapes, alias targets absent from the payload (`references no game in the payload`), empty or self-referencing `replacesGameId`, and conflicting duplicate team matchups (`conflicting duplicate gameId ... in one ... payload`). Team IDs are authoritative when both rows provide them; otherwise tricodes are compared. Same-matchup duplicate rows (existing reschedule representation) remain accepted at import; exact duplicate rows remain accepted and retained (the existing task3 duplicate-reporting contract relies on this). At resolution, any exact duplicate game ID whose rows differ canonically is reported as `conflicting_duplicate_game_id` unverified instead of choosing by array order.
- **Verification mode:** `parse_nba_schedule`, `normalize_schedule_games` and `store_schedule_revision` accept `allow_verified` (default `True`). With `allow_verified=False`, a supplied `verifiedTipoff` is dropped (`verifiedTipoff=null`, `verifiedTipoffSuppressed=true`), `scheduledTipoff`/`tipoff` retain the suggested scheduled time, and resolution reports `timingVerified=false`, `tipoffSource="scheduled_time_fallback"`, `resolutionStatus="scheduled_time_fallback"` (or an identity refusal if identity also fails). The suppression flag is sticky on normalized payloads: a later import with `allow_verified=True` does not resurrect a dropped start. With `allow_verified=True` and an official source, the verified actual start remains separate from the suggested scheduled time. Older payloads without the flag and older snapshots are unaffected.
- **Season scope semantics:** with an explicit season, only that season's cutoff-visible revisions are searched; if the game is only mentioned in other seasons, the result is an unverified `season_scope_mismatch` (saved snapshot timing remains visible as fallback but never verified from the foreign season). With no explicit season, candidate seasons come from `saved.date`, `saved.tipoff` and `lookup_cutoff`; a unique cutoff-visible season mentioning the game resolves (flagging `inferredSeasonFallback=true` when inference candidates existed but none matched), and two or more matching seasons with no single candidate match produce `season_scope_ambiguous` unverified. A game absent from all cutoff-visible revisions keeps the existing `saved_snapshot_fallback` (`identityStatus="not_in_schedule"`, saved timing/eligibility) behaviour.

## 4. Verification commands and results

All commands were run from the track root with the pinned interpreter and environment prefix `OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 NUMEXPR_NUM_THREADS=2 PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=.` and `/home/aether/Documents/fantasy/fantasy-projections/fantasy_projections/.venv/bin/python`.

- Static compile: `-m py_compile fantasy_projections/schedule.py fantasy_projections/test_d27_schedule_scope_identity.py` → `COMPILE_OK` (exit 0).
- New focused suite: `-m unittest fantasy_projections.test_d27_schedule_scope_identity -v` → **8 tests, OK** (also rerun from the fresh `git apply` baseline copy: 8 tests, OK).
- Closest existing modules (`ScheduleAndGradingTest`, `Task11aCalendarAndTimingTest`, `test_finalization_asof`, `test_lock_in_evidence`, `ScopedCalendarResolutionTest`, `ScopedIdentityAndCallerWiringTest`): **69 tests, OK** (10.2s).
- `fantasy_projections.test_projections.PlayerScheduleCountsTest`: **7 tests, 6 OK, 1 error** — `test_integration_fixture_cli_api_and_three_one_game_distinctions` fails with `PermissionError: [Errno 1] Operation not permitted` binding `ThreadingHTTPServer(("127.0.0.1", 0), ...)`, an identical sandbox restriction reproduced on the unmodified baseline copy (not a D27 regression).
- Note: an attempted `test_game_set_coverage` run reported 17 tests, 16 OK and 1 `FileNotFoundError` for `README.md` (the frozen baseline/track copy excludes the project README); unrelated to D27.
- Patch generation: `python3 fantasy_projections/subagent_work/d-goal-tools/make_patch.py <baseline> <track> implementation/goal-corrective-d27-patch-20261226-113132.diff` → `wrote ... (82035 bytes); 2 changed files`; `sha256sum` = `f1a99785043d7c22589b8bc0d6d055b2dc4ef8f5ce8845b1ae5739f71a1d545b`.
- Patch apply check on a fresh baseline copy (`cp -a <baseline> /tmp/opencode/d27-applycheck`): `git apply --check <patch>` → exit 0 with no output; `git apply <patch>` → exit 0; `diff -r --exclude=__pycache__ /tmp/opencode/d27-applycheck <track>` → identical; D27 tests from the applied copy → 8 tests, OK.
- Defect probe: before/after outputs in §1.

## 5. Regression coverage

1. **Explicit season vs foreign season** — 2025-only verified game queried with `season="2026"` yields `season_scope_mismatch`, no foreign revision, `verifiedTipoff=null`, unverified 2026 saved fallback, `SEASON_SCOPE_MISMATCH`/`GAME_FOUND_IN_OTHER_SEASON` coverage gaps, and `provenance.season.mismatch=true`; the same 2025 query resolves verified; `season="2026-27"` normalizes and mismatches; `schedule_state` exposes the same refusal for forecast-time and actual resolution.
2. **Conflicting official aliases** — two official aliases for one old ID resolve identically for reversed list orders as `conflicting_alias`/`identity_unverified` with sorted `candidateGameIds` and conflict evidence; `replacesGameId` claims on separate games in one payload and distinct claims across independent revisions also conflict; identity order-independent assertions.
3. **Single and repeated equivalent aliases** — one verified alias (alias map plus `replacesGameId`) resolves `verified_alias`/`verified`/grading eligible; repeated identical/equivalent list+map aliases merge deterministically with no `IDENTITY_CONFLICT`.
4. **`allow_verified=False`** — normalized `games[]` payload drops `verifiedTipoff`, keeps `scheduledTipoff` and derives date from scheduled time; resolution reports `scheduled_time_fallback`/`timingVerified=false`/`scheduledTimeFallback=true`; raw NBA parse behaves likewise and marks only suppressed games; control with `allow_verified=True` keeps verified actual start separate from scheduled time.
5. **Duplicate game IDs in one payload** — different-team duplicate rejected on normalized `store_schedule_revision` (no revision row written) and raw `parse_nba_schedule`; same-matchup differing duplicate rows accepted as reschedule representation but resolve unverified `conflicting_duplicate_game_id` without array-order selection; exact duplicate rows accepted and retained, resolving unchanged; malformed aliases/missing targets rejected.
6. **Inferred rollover and ambiguity** — legitimate rollover from season 2026 to unique 2027 schedule resolves inferred/verified; unique unmatched fallback labelled `inferredSeasonFallback=true`; conflicting saved date vs cutoff with both seasons matching the game ID yields `season_scope_ambiguous` unverified (also with no inference signal) rather than choosing the newest row.
7. **Integration — conflicting identity refuses grading without DNP** — `schedule_state` reports conflict for both resolutions; `scorecard.update_scorecard` writes 0 rows and `scorecard`/`evaluate` exclude under `identity_unverified` with 0 `nonAppearancesExcluded`; `lock_in.finalize` stays pending (`identityUnverifiedGameIds`, `flags.identityUnverified`, no DNP/played IDs, single-game pending) despite DNP rows seeded for both replacement IDs; `final_resolution.resolve_final_game` is not DNP and remains `reschedulePendingVerification`.
8. **Integration — suppressed timing move refuses grading without DNP** — a move to a later week with a suppressed verified start resolves `rescheduled=true`, `timingVerified=false`, `verifiedTipoff=null`; scorecard/evaluate exclude as `scheduled_time_fallback_move` with no non-appearance; `lock_in.finalize` stays pending with no DNP IDs and single-game/grade reasons from the schedule exclusion, while `games[0]` keeps scheduled tipoff separate.

## 6. Limitations, handoff and merge instructions

- **Dependencies and merge order.** D27 was implemented against the frozen D baseline. Roadmap merge sequence requires D25a/D27 (schedule storage and identity) before D28 (atomic compound import) and D25b (historical boundary references). Shared file is `fantasy_projections/schedule.py`:
  - **D25a** (`store_schedule_revision` / `latest_schedule_revision` / `_latest_schedule_row` revision-observation identity) collides with D27's `store_schedule_revision` changes (`allow_verified` pass-through and `_validate_schedule_identity` call), `parse_nba_schedule` suppression flag, and `_lookup_schedule_game`/`resolve_game` selection. Merge D25a first or reconcile those function hunks together; D27 does not alter revision ID/known_from content-identity semantics.
  - **D28** owns compound import and transactions; its `import_contract_schedule` / `store_schedule_revision` calls must keep D27's validation before committing and roll back boundary + schedule together on any D27 validation error. D27 does not edit transaction helpers or the boundary store.
  - **D25b** consumes `schedule_fixture_for_snapshot` and historical lookup; D27's new season-scope/identity refusals may flow through `resolve_game`/`schedule_state` into its tests; rerun D25b cutoff tests with D27 statuses present.
  - Consumer files (`lock_in.py`, `scorecard.py`, `evaluation.py`, `final_resolution.py`, `game_sets.py`) were not modified: they already refuse `identityVerified is False`, `resolutionStatus == "identity_unverified"`, and unverified schedule moves, and D27's tests prove the end-to-end refusal. The coordinator should confirm no other consumer assumes non-null `resolvedGameId` for conflicting identities (D27 returns `null` with `candidateGameIds`).
- **Schema/migrations:** none added; existing `schedule_revisions`/`matchup_week_boundaries` schema reused; no new version bump. Additive resolver fields must be handled by any strict payload-shape consumer.
- **Coordinator checks:** run the full suite (after D25a/D28/D25b reconciliation), apply the patch with the recorded SHA-256, rerun `test_d27_schedule_scope_identity` plus D25a/D25b/D28 and schedule/scorecard/Lock-In/finalization modules, and inspect `schedule_state`/`resolve_game` JSON for conflicting and scope-refused cases. Confirm no main DB writes.
- **Portable reproduction command** (from integrated source root, pinned Python/PYTHONPATH):
  ```bash
  OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 NUMEXPR_NUM_THREADS=2 \
  PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=. <pinned-python> -m unittest \
  fantasy_projections.test_d27_schedule_scope_identity -v
  ```
  Or use the inline probe in §1: expect `explicit_season` `identityStatus=season_scope_mismatch` with `season="2026"` and no foreign revision; both `aliases[...]` lines `identityStatus=conflicting_alias` with `resolvedGameId=null`; `normalized_allow_verified_false` `verifiedTipoff=null`, `timingVerified=false`, `resolutionStatus=scheduled_time_fallback`.
- **Limitations:** synthetic/temporary SQLite fixtures only; no network, real-data or production-DB verification was performed or required. Alias parsing covers the documented map/list keys used by existing payloads rather than arbitrary NBA payload extensions. Duplicate detection treats team IDs as authoritative when both rows provide them and does not reject rows whose identifiers are entirely unknown at import (resolution still refuses differing canonical duplicates as `conflicting_duplicate_game_id`). The existing localhost HTTP integration test cannot bind a socket in this sandbox (same failure on baseline).

Only this report and the focused patch were written in main `implementation/`; no main source, plan, DB, backup, frozen baseline or other-track edits were made. Temporary scratch paths `/tmp/opencode/d27-*` were removed after verification.
