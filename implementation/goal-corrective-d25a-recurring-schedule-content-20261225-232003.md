# D25a — Keep later observations of recurring NBA schedule content

**Assignment:** D25a (corrective goal after the C merge; [roadmap](../plan/next-model-improvements.md#d25a--keep-later-observations-of-recurring-nba-schedule-content); [dispatch brief](goal-corrective-d-dispatch-brief-20261225-181422.md)).
**Status:** implementation complete in isolated track; no main source/plan/DB edits; no candidate activation.
**Baseline:** `fantasy_projections/subagent_work/fantasy-projections-baseline-goal-corrective-d-20261225-181422`, run stamp `20261225-181422`, source tree SHA-256 `06697e766a6374be93e3655c5ffb99e4ddad8584ca7fd5cb6f9cc7c8a43f36dd`, plan SHA-256 `6cc08c85175fe881e3dec80a80f9b50f1386d06a0ad0868242137db95885d178`; main DB raw SHA-256 `f548e75e8bcf843764383670bcb01f878059915d5e4576bc40f0d13901cf01b3` and backup SHA-256 `0b3f8b7a8205bc03312904da81fcfafc675606450a8d447ca5ff39330f621987` unchanged.
**Track:** `fantasy_projections/subagent_work/fantasy-projections-track-goal-corrective-d25a-20261225-181422`.
**Focused patch:** `implementation/goal-corrective-d25a-patch-20261225-232003.diff` (SHA-256 `5f13d004b6496f4c57c12db6de474665661e3e4a0be06dae6ad106972c4fe419`; 5 changed files).

## 1. Scope and defect fixed

**Observed before (baseline):** `store_schedule_revision` derived the revision ID only from the content digest (`sched-<season>-<payloadHash[:16]>`). Re-importing the original payload after a different payload returned the old revision/known time and did not create a new observation, so A → B → A collapsed into A → B. The later latest-schedule reader and exact-game resolution still returned B at a cutoff after the third import. The selection SQL also compared/filtered legacy timestamp strings lexically, so stored UTC-offset spellings could mis-order or mis-filter by exact UTC instant.

**Expected/after (track):** Content identity is kept separate from observation identity/effective availability. A → B → A stores three immutable observations: A keeps its legacy base revision ID at t1, B has its own base ID at t2, and the recurring A at t3 gets a deterministic alternate ID (`<contentId>-<sha256(canonical knownFrom UTC)[:8]>`) with the same `payloadHash`/`contentId` and new `knownFrom`. True duplicates/retries deduplicate. Every schedule reader selects by canonical UTC instants at exact inclusive cutoffs; old revision IDs and saved snapshot schedule references remain resolvable.

Exact reproduction probe (synthetic, `:memory:` DB), run from the baseline root with pinned Python:

```bash
cd /home/aether/Documents/fantasy/fantasy-projections/fantasy_projections/subagent_work/fantasy-projections-baseline-goal-corrective-d-20261225-181422
OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 NUMEXPR_NUM_THREADS=2 \
  PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=. \
  /home/aether/Documents/fantasy/fantasy-projections/fantasy_projections/.venv/bin/python \
  /tmp/opencode/d25a-probe.py :memory:
```

Baseline output:

```text
A1 {"revisionId": "sched-2026-c9b2901304967d92", "knownFrom": "2026-12-01T00:00:00+00:00", "payloadHash": "c9b2901304967d9241095e0a09727a069c22628aa0e6a82ace713a4db02cb34a"}
B1 {"revisionId": "sched-2026-4b5efaa5e18990a5", "knownFrom": "2026-12-02T00:00:00+00:00", "payloadHash": "4b5efaa5e18990a56f0afe6f5823f32a9631e5365e3c45417a53095fa3419fcf"}
A2 {"revisionId": "sched-2026-c9b2901304967d92", "knownFrom": "2026-12-01T00:00:00+00:00", "payloadHash": "c9b2901304967d9241095e0a09727a069c22628aa0e6a82ace713a4db02cb34a"}
ROWS 2
t1 LATEST {"revisionId": "sched-2026-c9b2901304967d92", "knownFrom": "2026-12-01T00:00:00+00:00", "tipoff": "2026-12-01T23:00:00+00:00"}
t1 RESOLVE {"revisionId": "sched-2026-c9b2901304967d92", "revisionKnownFrom": "2026-12-01T00:00:00+00:00", "tipoff": "2026-12-01T23:00:00+00:00", "date": "2026-12-01"}
t2 LATEST {"revisionId": "sched-2026-4b5efaa5e18990a5", "knownFrom": "2026-12-02T00:00:00+00:00", "tipoff": "2026-12-02T01:00:00+00:00"}
t2 RESOLVE {"revisionId": "sched-2026-4b5efaa5e18990a5", "revisionKnownFrom": "2026-12-02T00:00:00+00:00", "tipoff": "2026-12-02T01:00:00+00:00", "date": "2026-12-02"}
t3 LATEST {"revisionId": "sched-2026-4b5efaa5e18990a5", "knownFrom": "2026-12-02T00:00:00+00:00", "tipoff": "2026-12-02T01:00:00+00:00"}
t3 RESOLVE {"revisionId": "sched-2026-4b5efaa5e18990a5", "revisionKnownFrom": "2026-12-02T00:00:00+00:00", "tipoff": "2026-12-02T01:00:00+00:00", "date": "2026-12-02"}
```

After (track) output:

```text
A1 {"revisionId": "sched-2026-c9b2901304967d92", "knownFrom": "2026-12-01T00:00:00+00:00", "payloadHash": "c9b2901304967d9241095e0a09727a069c22628aa0e6a82ace713a4db02cb34a"}
B1 {"revisionId": "sched-2026-4b5efaa5e18990a5", "knownFrom": "2026-12-02T00:00:00+00:00", "payloadHash": "4b5efaa5e18990a56f0afe6f5823f32a9631e5365e3c45417a53095fa3419fcf"}
A2 {"revisionId": "sched-2026-c9b2901304967d92-e46227c2", "knownFrom": "2026-12-03T00:00:00+00:00", "payloadHash": "c9b2901304967d9241095e0a09727a069c22628aa0e6a82ace713a4db02cb34a"}
ROWS 3
t1 LATEST {"revisionId": "sched-2026-c9b2901304967d92", "knownFrom": "2026-12-01T00:00:00+00:00", "tipoff": "2026-12-01T23:00:00+00:00"}
t1 RESOLVE {"revisionId": "sched-2026-c9b2901304967d92", "revisionKnownFrom": "2026-12-01T00:00:00+00:00", "tipoff": "2026-12-01T23:00:00+00:00", "date": "2026-12-01"}
t2 LATEST {"revisionId": "sched-2026-4b5efaa5e18990a5", "knownFrom": "2026-12-02T00:00:00+00:00", "tipoff": "2026-12-02T01:00:00+00:00"}
t2 RESOLVE {"revisionId": "sched-2026-4b5efaa5e18990a5", "revisionKnownFrom": "2026-12-02T00:00:00+00:00", "tipoff": "2026-12-02T01:00:00+00:00", "date": "2026-12-02"}
t3 LATEST {"revisionId": "sched-2026-c9b2901304967d92-e46227c2", "knownFrom": "2026-12-03T00:00:00+00:00", "tipoff": "2026-12-01T23:00:00+00:00"}
t3 RESOLVE {"revisionId": "sched-2026-c9b2901304967d92-e46227c2", "revisionKnownFrom": "2026-12-03T00:00:00+00:00", "tipoff": "2026-12-01T23:00:00+00:00", "date": "2026-12-01"}
```

Implemented: canonical content/observation storage and selection in `schedule.py`; canonical selector delegation in the two later readers that duplicated NBA schedule SQL (`replay_origin._schedule_at_uncached`, `weekly_validation._read_task5_revision`); canonical UTC future-availability comparison in `player_schedule.context_from_db`; focused regression module with unit, CLI, exact-cutoff reader, late-backfill/conflict and normal-refresh integration checks.

## 2. Changed files

| Path | Change |
| --- | --- |
| `fantasy_projections/schedule.py` | Added D25a contract constant/helpers; reworked `store_schedule_revision` for content identity vs observation availability, duplicate/retry dedupe, A → B → A alternate revision IDs, explicit-ID payload/knownFrom conflicts, late-backfill reporting; made `_latest_schedule_row`, `_lookup_schedule_game` and `schedule_state` select/order by canonical UTC instants with deterministic simultaneous-conflict metadata; updated module docstring. |
| `fantasy_projections/replay_origin.py` | `_schedule_at_uncached` now delegates stored NBA schedule selection to `schedule_model.latest_schedule_revision` instead of a duplicate lexical SQL query (one focused hunk). |
| `fantasy_projections/weekly_validation.py` | `_read_task5_revision` delegates to `schedule_model.latest_schedule_revision` so weekly validation sees the same active edition/canonical instants (one focused hunk). |
| `fantasy_projections/player_schedule.py` | `context_from_db` future-revision availability check compares parsed UTC instants rather than lexical strings. |
| `fantasy_projections/test_d25a_recurring_schedule_content.py` | New 7-test focused regression module (A → B → A cutoffs/IDs, explicit-ID conflicts/retries, legacy offset timestamps and reader agreement, simultaneous conflicts/late backfill, postponed recurrence/offset tipoff, CLI import/show, normal refresh/snapshot preservation). |

No fixture files, OpenAPI/schema files, plans or data were changed. No database schema/migration/column/index was added or changed.

## 3. Implementation contract

- **Contract version:** `d25a-schedule-content-observation-1` (`schedule.SCHEDULE_REVISION_CONTRACT_VERSION`). No migration; existing `schedule_revisions` columns (`revision_id`, `kind`, `source`, `known_from`, `season`, `payload_hash`, `payload`, `recorded_at`) are reused and older rows remain readable.
- **Content identity:** `payloadHash` is the SHA-256 of the canonical normalized payload (including normalized game tipoffs/postponed fields and source/season); `contentId = sched-<season>-<payloadHash[:16]>`. Both recurring A rows share `payloadHash`/`contentId`; distinct payloads have distinct hashes.
- **Observation identity/availability:** `knownFrom` is the observation's effective availability, normalized to canonical UTC ISO (`+00:00`); `recordedAt` is immutable ingestion time (canonical UTC ISO). The first auto-derived observation of content uses the legacy base revision ID (`contentId`), preserving old IDs and saved snapshot references. Subsequent observations of the same content at a different UTC instant use `f"{contentId}-{sha256(canonical_knownFrom_utc_text).hexdigest()[:8]}"` (same deterministic pattern as boundary revisions). Explicit `revision_id` values are caller-owned immutable references.
- **Deduplication/retries:** Auto-derived imports with the same `kind`, `season`, `payloadHash` and same parsed UTC `knownFrom` instant (including `Z`/offset spellings and legacy stored offset rows) return the existing row (`created=False`, `duplicate=True`, `lateBackfill=False`) without inserting or mutating a row. An existing explicit ID is idempotent only when both payload hash and availability instant match; a different payload raises `ValueError("schedule revision <id> already exists with a different payload")` and a different instant raises `ValueError("... different knownFrom")`. A new explicit ID creates a distinct immutable reference row (caller-managed alias), matching baseline explicit-ID behavior and never rewriting existing rows.
- **Return metadata (additive):** `store_schedule_revision` still returns `revisionId`, `kind`, `source`, `knownFrom`, `season`, `payloadHash`, `payload`, and now also `contentId`, `recordedAt`, `created`, `duplicate`, `lateBackfill`. `latest_schedule_revision`/`_latest_schedule_row` include `recordedAt`, `contentId`, `simultaneousConflict` and `competingRevisionIds` alongside existing fields. `schedule_state.revisions` includes `contentId` and canonical `knownFrom`/`recordedAt`.
- **Selection/cutoffs:** Selection filters by parsed canonical instant `knownFrom <= cutoff` (inclusive at the exact UTC instant), including offset cutoff spellings. Ordering/winner is `(knownFrom UTC, recordedAt UTC, revisionId)` descending. Missing/malformed stored `knownFrom` rows are not eligible for cutoff reads (fail closed) and sort below valid rows when no cutoff is supplied; invalid cutoff syntax still raises `ValueError` as before. `latest_schedule_revision`, `resolved_schedule_games`, `resolve_game`/exact-game resolution, `schedule_fixture_for_snapshot` (explicit old revision IDs and timestamp fallback), `schedule_state`, `player_schedule.context_from_db`, `replay_origin.schedule_at` and `weekly_validation._read_task5_revision` agree on the active edition at exact UTC instants.
- **Simultaneous conflicting payloads:** Different payload hashes at the same effective availability instant are both stored immutably (import does not fail). Selection uses the deterministic tie-break above; the selected metadata exposes `simultaneousConflict=True` and sorted `competingRevisionIds`. Retrying an older conflicting payload dedupes and leaves the winner unchanged.
- **Genuinely late backfills:** Recorded with the declared effective `knownFrom` and actual ingestion `recordedAt`; existing rows are untouched. `lateBackfill=True` when another same-`kind`/same-`season` row with a later effective `knownFrom` already exists. At cutoffs at/after the backfill's `knownFrom` it is visible; a later-known row still wins at/after its own `knownFrom`. Callers can distinguish effective time from ingestion order via `knownFrom`/`recordedAt`.
- **Postponed games and offsets:** Normalized postponed markers/tipoffs remain part of content identity; recurring A (scheduled) → B (postponed) → A (scheduled) resolves each state at its cutoff. Game tipoff and stored availability timestamp offsets normalize to exact UTC instants.

## 4. Verification commands and results

All commands used the pinned Python `/home/aether/Documents/fantasy/fantasy-projections/fantasy_projections/.venv/bin/python` from the track root with `OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 NUMEXPR_NUM_THREADS=2 PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=.`.

- **New focused regression:** `python -m unittest fantasy_projections.test_d25a_recurring_schedule_content` → `Ran 7 tests ... OK`.
- **Static:** `python -m py_compile fantasy_projections/schedule.py fantasy_projections/replay_origin.py fantasy_projections/weekly_validation.py fantasy_projections/player_schedule.py fantasy_projections/test_d25a_recurring_schedule_content.py` → `PY_COMPILE_OK`.
- **Closest existing modules (all pass unless noted):**
  - `test_projections` (full module, including `ScheduleAndGradingTest`, `PlayerScheduleCountsTest`, Lock-In and refresh/schedule API paths) → 131 tests OK (2.4s subset classes also OK).
  - `test_replay_origin` → 26 tests OK.
  - `test_c24_league_season_scope`, `test_origin_identity`, `test_history_window`, `test_c10b_origin_context`, `test_input_retention` plus new D25a module batch → 59 tests OK (2 existing skips).
  - `test_lead_release_selection`, `test_import_integrity`, `test_final_coverage` → 49 tests OK (1 existing skip).
  - `test_c16a_form_weekly_replay`, `test_exact_weekly_probability`, `test_game_set_coverage`, `test_prospective_sample`, `test_lead_fit_evidence_c13`, `test_origin_feature_audit`, `test_replay_labels_c16b`, `test_ml_origin_universe` → 115 tests run, 113 OK, 1 skip, 2 errors caused only by the isolated track lacking the root `README.md` required by `test_game_set_coverage`'s doc/OpenAPI text assertions (baseline layout lacks `README.md` too; unrelated environment/track limitation).
  - `test_closing_evidence`, `test_origin_identity`, `test_lead_calibration` → 35 tests OK.
- **Patch apply check:** `make_patch.py` wrote the patch (5 changed files); on a fresh baseline copy `git apply --check` exited 0, `git apply` succeeded, and `diff -r` against the track was clean after excluding the baseline's pre-existing `__pycache__`.
- **Baseline/main integrity:** main DB and backup SHA-256 values match the baseline manifest unchanged; plan SHA-256 unchanged.

## 5. Regression coverage

Mapped to the D25a checklist:

- **A → B → A tipoff correction with three known times:** three immutable rows; legacy base ID for first A, distinct base ID for B, deterministic alternate ID for recurring A; same `payloadHash`/`contentId` for A observations; exact `latest_schedule_revision`, `resolved_schedule_games` and `resolve_game` results at all intermediate/exact/inclusive cutoffs including before first import.
- **Stable reference/ID behavior for retries:** duplicate default imports at same instant (including offset spelling) return same ID/`duplicate=True`; retrying older A returns older ID; retry does not add rows or mutate metadata.
- **Explicit revision-ID conflict:** same explicit ID same payload/instant idempotent; same ID different payload raises payload conflict; same ID same payload different `knownFrom` raises knownFrom conflict; existing explicit reference remains immutable/resolvable afterwards; new explicit alias creates a distinct reference.
- **Duplicates:** dedupe by content identity + effective availability instant; recurring same content without intervening B at later instant also creates a new observation; duplicate rows not collapsed across distinct times.
- **Old date offsets:** legacy stored `known_from`/`recorded_at` offset strings selected/ordered by canonical UTC instants (including lexical-order trap); exact offset cutoff spellings; canonical returned metadata; retry against legacy offset row dedupes; old-revision explicit snapshot schedule lookup.
- **Postponed games:** scheduled → postponed → scheduled recurrence keeps content hashes/IDs, resolves postponed/unresolved/not grading-eligible at middle cutoff and restored scheduled fallback at later cutoff; offset tipoff normalized to UTC.
- **Simultaneous conflicts / late backfills:** both conflicting payloads stored; deterministic `recordedAt` then `revisionId` tie-break; `simultaneousConflict`/`competingRevisionIds` metadata; late backfill recorded with declared effective time and actual recorded time, `lateBackfill=True`, visible at earlier cutoffs without displacing later-known edition.
- **Normal refresh and later evaluation/snapshot preservation:** real `service.refresh` (offline local fixture data, temp DB) A → B → A publishes three snapshots; earlier snapshot rows/bytes immutable; each snapshot's `scheduleVersion`/`scheduleKnownFrom` matches canonical latest schedule, `resolve_game`, snapshot schedule fixture, `replay_origin.schedule_at` and `player_schedule.context_from_db` at its issued cutoff; later `schedule_state`/actual resolution agree with latest snapshot's active observed edition.
- **Public CLI integration:** `python -m fantasy_projections --db ... schedule import-nba` first/duplicate/B/A recurrence and `schedule show --cutoff --game-id` exact-game resolution.

## 6. Limitations, handoff and merge instructions

- **Synthetic coverage limitation:** D25a tests use synthetic contract schedules and the existing local workspace refresh fixture in a temporary SQLite DB; no real NBA schedule feed was fetched or imported, and no real historical schedule evidence was validated. The implementation preserves existing stored rows and is ready for real authorized schedule imports; evidence/revalidation remains separate.
- **No schema migration:** existing rows/IDs are preserved; old DB rows with canonical timestamps are unchanged. Explicit new revision IDs with identical content/time are retained as distinct caller references (documented above), while auto-derived imports dedupe true duplicates.
- **Dependencies and shared-file collision points (coordinator):**
  - Recommended order from the roadmap: integrate D03 first (boundary observation/availability), then D25a/D27 schedule storage and identity, then D28 atomic compound import, then D25b historical boundary/snapshot selection.
  - `schedule.py` is shared by D03, D25a, D25b, D27, D28. Our hunks are: module docstring; new helpers + `store_schedule_revision` + `_latest_schedule_row`; `_lookup_schedule_game` canonical row query/order/metadata; `schedule_state` revision ordering/content metadata. We did **not** change boundary storage/selection (`_store_boundary_revision`, `import_boundaries`, `boundary_revision_for_cutoff`, etc.), `schedule_fixture_for_snapshot`, `import_contract_schedule`, `resolve_game` body or identity alias logic. D27 will collide inside `_lookup_schedule_game`/`resolve_game` (preserve D25a canonical instant ordering/filtering and D27 explicit season/verification/alias rules together). D28 will touch `store_schedule_revision`/`import_contract_schedule`/transaction helpers: keep D25a content/observation dedupe, alternate IDs and explicit conflicts while wrapping the compound import atomically. D25b touches `schedule_fixture_for_snapshot` (left untouched; its timestamp fallback automatically uses canonical `_latest_schedule_row`); merge D25b's explicit-boundary eligibility with D25a canonical selection.
  - `replay_origin.py` (shared with D01b/D02/D03/D25b/C24): only `_schedule_at_uncached`'s schedule-revision lookup was replaced by `schedule_model.latest_schedule_revision`; preserve this delegation when merging other hunks.
  - `weekly_validation.py`: only `_read_task5_revision` delegates to the canonical selector.
  - `player_schedule.py`: `context_from_db` future-availability comparison parses UTC instants; D25b may also edit the same function for explicit snapshot boundaries—merge both conditions and keep canonical parsing.
  - New test module is collision-free.
- **Checks coordinator must rerun after merging dependencies:** `test_d25a_recurring_schedule_content`, `test_projections`, `test_replay_origin`, `test_c24_league_season_scope`, `test_origin_identity`, `test_history_window`, `test_c10b_origin_context`, `test_lead_release_selection`, `test_import_integrity`, `test_final_coverage`, `test_input_retention`, plus the integrated D03/D27/D28/D25b schedule/boundary tests on a restored DB copy (exact A → B → A intermediate cutoffs through refresh, snapshot schedule fixture, exact-game resolution and Lock-In/history consumers).
- **Portable reproduction command:** save the following as `/tmp/opencode/d25a-probe.py` (it was removed after generating this report; recreate from this snippet if needed) and run it from baseline or track root with the pinned env/Python:

```bash
cat > /tmp/opencode/d25a-probe.py <<'PY'
import json, sqlite3
from fantasy_projections import schedule
db = sqlite3.connect(":memory:")
def payload(t):
    return {"season": "2026", "source": "synthetic_local_fixture",
            "games": [{"gameId": "0022600805", "week": 8, "date": t[:10],
                       "tipoff": t, "scheduledTipoff": t,
                       "home": "DEN", "away": "LAL",
                       "homeTeamId": "DEN", "awayTeamId": "LAL"}]}
A = payload("2026-12-01T23:00:00+00:00")
B = payload("2026-12-02T01:00:00+00:00")
ids = [schedule.store_schedule_revision(
    db, raw, source="synthetic_local_fixture", known_from=known, season="2026")
    for raw, known in ((A, "2026-12-01T00:00:00Z"),
                       (B, "2026-12-02T00:00:00Z"),
                       (A, "2026-12-03T00:00:00Z"))]
print("IDS", [r["revisionId"] for r in ids], "ROWS",
      db.execute("SELECT COUNT(*) FROM schedule_revisions").fetchone()[0])
for cutoff in ("2026-12-01T12:00:00Z", "2026-12-02T12:00:00Z",
               "2026-12-03T12:00:00Z"):
    latest = schedule.latest_schedule_revision(db, season="2026", cutoff=cutoff)
    resolved = schedule.resolve_game(db, "1", "0022600805", season="2026", cutoff=cutoff)
    print(cutoff, latest["revisionId"], latest["payload"]["games"][0]["tipoff"],
          resolved["revisionId"], resolved["tipoff"])
PY
cd /home/aether/Documents/fantasy/fantasy-projections/fantasy_projections/subagent_work/fantasy-projections-track-goal-corrective-d25a-20261225-181422
OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 NUMEXPR_NUM_THREADS=2 \
  PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=. \
  /home/aether/Documents/fantasy/fantasy-projections/fantasy_projections/.venv/bin/python \
  /tmp/opencode/d25a-probe.py
```

Expected on track: `IDS` has three distinct IDs (first and third sharing the base content prefix), `ROWS 3`, and the three cutoffs show A 23:00, B 01:00, A 23:00; baseline shows `ROWS 2` and the third cutoff still B 01:00.

Only this report and the focused patch were written in main `implementation/`; no main source, plan, main DB/backups, frozen baseline, shared files or other tracks were modified outside the isolated track. Temporary probe/apply-check files under `/tmp/opencode/d25a-*` and track `__pycache__` were removed.
