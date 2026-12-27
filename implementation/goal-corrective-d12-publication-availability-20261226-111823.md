# D12 — Distinguish forecast cutoff from publication availability

**Assignment:** D12 (corrective goal D; [dispatch brief](goal-corrective-d-dispatch-brief-20261225-181422.md), roadmap [`plan/next-model-improvements.md`](../plan/next-model-improvements.md) lines 92–97).
**Status:** implementation complete in isolated track; no main source/plan edits; no candidate activation.
**Baseline:** run stamp `20261225-181422`; `fantasy_projections/subagent_work/fantasy-projections-baseline-goal-corrective-d-20261225-181422`; source tree SHA-256 `06697e766a6374be93e3655c5ffb99e4ddad8584ca7fd5cb6f9cc7c8a43f36dd` (282 files); plan SHA-256 `6cc08c85175fe881e3dec80a80f9b50f1386d06a0ad0868242137db95885d178`.
**Track:** `fantasy_projections/subagent_work/fantasy-projections-track-goal-corrective-d12-20261225-181422`.
**Focused patch:** `implementation/goal-corrective-d12-patch-20261226-111823.diff` (SHA-256 `750cb1473d51a02c21124ca45b02d87a8687d4faaf7691ff8cf64775ac0f9b92`; 10 changed files: 9 modified source modules + 1 new test module).

## 1. Scope and defect fixed

**Observed before (baseline).** A saved snapshot carried only one time: the model/data cutoff `issuedAt`. Nothing recorded when the refresh actually started, when the forecast was computed or observed, or when it first became durably published. Consequently selection and grading treated a forecast as available from its cutoff: a refresh with cutoff 18:00 that completed and committed at 00:36 (after game `0022600902` tipped at 00:30) was returned by latest/historical `service.snapshot(as_of=18:30)`, selected implicitly and accepted explicitly by `lock_in.record` at 18:30, persisted/graded as a pretip scorecard input, and collected as a pretip lead-calibration/OOF case. Legacy/migrated rows had no provenance distinguishing verified publication from an issued-time fallback.

**Expected/after.** Model/data cutoff, request start, source observation, computed time and first durable publication are separate. `service.snapshot` (CLI/API latest and as-of), Lock-In explicit/as-of and implicit selection, replay-origin snapshot selection, scorecard inputs/grades and lead calibration/OOF eligibility use actual durable availability (with an explicitly labelled legacy issued-time fallback for pre-D12 rows, never auto-promoted). A verified revision published at/after tipoff is excluded from new pretip decisions/grades/OOF even when its model cutoff preceded tipoff; its older legitimately available revision remains the fallback. The late row is retained in storage and labelled unavailable in the future display (`displayEligible: False`, `status: "available_after_tipoff"`, `unavailableReason: "PUBLISHED_AT_OR_AFTER_TIPOFF"`) rather than deleted.

**Reproduction probe** (synthetic/contract-only; temp SQLite DB; no network/main DB/backup writes). Saved as `/tmp/opencode/d12-work/d12-probe.py` and deleted after verification; reproduced verbatim below:

```python
"""D12 defect probe (synthetic/contract-only; temp DB; no network/main DB)."""
import contextlib, json, tempfile
from pathlib import Path
from unittest import mock

from fantasy_projections import (calibration, lead_calibration_replay, lock_in,
                                 revision_store, scorecard, service, sources)
from fantasy_projections.test_replay_origin import build_refresh_fixture

LEAGUE = "1411448359499075584"; ROSTER = "7"; PLAYER_ID = "12345"
GAME_ID = "0022600902"
ISSUE_FIRST = "2026-12-10T17:00:00+00:00"
ISSUE_SECOND = "2026-12-10T18:00:00+00:00"
FITTED = {"through": "2026-12-01", "modelVersion": service.VERSION,
          "matchupEnabled": False, "historicalWeight": 0.0, "cdf": None,
          "countStats": [], "boxScoreCountStats": []}

def _clock(times):
    iterator = iter(service.ts(value) for value in times)
    return lambda: next(iterator)

def _refresh(db, fixture, issue, times):
    fitted = dict(FITTED, through=fixture["coverage"])
    clock = (service.simulated_clock(_clock(times))
             if hasattr(service, "simulated_clock") else contextlib.nullcontext())
    with mock.patch.object(sources, "league_inputs",
            return_value=(fixture["settings"], fixture["rosters"],
                          fixture["directory"], "owner1")), \
            mock.patch.object(sources, "player_directory",
                              return_value={PLAYER_ID: "Test Player"}), \
            mock.patch.object(sources, "build_identity",
                              return_value=(fixture["people"], fixture["bySleeper"])), \
            mock.patch.object(calibration, "fit_release",
                              mock.Mock(return_value=fitted)), clock:
        return service.refresh(db, LEAGUE, "tester", offline=True,
                               roster=ROSTER, now=service.ts(issue))

def _add_final(db):
    row = {"game": GAME_ID, "player": PLAYER_ID, "date": "2026-12-11",
           "team": "1610612743", "opponent": "1610612747", "min": 30.0,
           "starter": True, "status": "played", "fga": 16, "fgm": 7,
           "fg3a": 5, "fg3m": 2, "fta": 4, "ftm": 3, "oreb": 1, "dreb": 5,
           "ast": 4, "stl": 1, "blk": 0, "tov": 2, "pf": 2, "tf": 0, "ff": 0,
           "pts": 19}
    service._save_appearances(db, [row], "2026-12-11T03:00:00+00:00")
    db.commit()

with tempfile.TemporaryDirectory(dir="/tmp/opencode", prefix="d12-probe-") as tmp:
    db = service.connect(Path(tmp) / "probe.sqlite3")
    try:
        fixture = build_refresh_fixture(db)
        _add_final(db)
        _refresh(db, fixture, ISSUE_FIRST,
                 ["2026-12-10T17:00:00+00:00", "2026-12-10T17:00:05+00:00",
                  "2026-12-10T17:00:10+00:00"])
        # Model cutoff 18:00; on the track computed 00:35 and published 00:36
        # (after the 00:30 tipoff).  Baseline records no publication time.
        _refresh(db, fixture, ISSUE_SECOND,
                 ["2026-12-10T18:00:00+00:00", "2026-12-11T00:35:00+00:00",
                  "2026-12-11T00:36:00+00:00"])
        between = service.snapshot(db, LEAGUE, ROSTER,
                                   as_of="2026-12-10T18:30:00+00:00")
        after = service.snapshot(db, LEAGUE, ROSTER,
                                 as_of="2026-12-11T00:36:00+00:00")
        print("snapshot_at_18:30", between["issuedAt"])
        print("snapshot_at_00:36", after["issuedAt"])
        print("snapshot_publication_metadata", json.dumps(
            {k: after.get("publication", {}).get(k) for k in
             ("modelCutoffAt", "computedAt", "publishedAt", "availabilityVerified")},
            sort_keys=True))
        implicit = lock_in.record(db, league=LEAGUE, roster=ROSTER,
            player=PLAYER_ID, week=8, decision_at="2026-12-10T18:30:00+00:00",
            score_to_beat=20, game_ids=GAME_ID, now="2026-12-10T18:30:00+00:00")
        print("lock_in_implicit_at_18:30", implicit["forecastIssuedAt"])
        try:
            explicit = lock_in.record(db, league=LEAGUE, roster=ROSTER,
                player=PLAYER_ID, week=8, decision_at="2026-12-10T18:30:00+00:00",
                score_to_beat=22, game_ids=GAME_ID, forecast_issued_at=ISSUE_SECOND,
                now="2026-12-10T18:30:00+00:00")
            explicit_result = explicit["forecastIssuedAt"]
        except Exception as error:
            explicit_result = "%s:%s" % (type(error).__name__, getattr(error, "code", ""))
        print("lock_in_explicit_18:00_at_18:30", explicit_result)
        print("scorecard_inputs_issued", sorted(row[0] for row in db.execute(
            "SELECT issued_at FROM scorecard_inputs")))
        collected = lead_calibration_replay.collect_saved_revisions(
            db, LEAGUE, outcome_known_by="2026-12-12T00:00:00+00:00")
        print("lead_counts", json.dumps({
            "latePublicationExcluded": collected["counts"].get("latePublicationExcluded", 0),
            "selectedIssued": sorted({case["issuedAt"] for case in
                                      collected.get("selectedCases") or []})}, sort_keys=True))
        _candidates, counts = scorecard._scan_snapshots(
            db, LEAGUE, ROSTER, as_of="2026-12-12T12:00:00+00:00")
        print("scan_availability_excluded", counts.get("availabilityExcluded", 0),
              counts.get("exclusionReasons", {}).get("published_at_or_after_tipoff", 0))
    finally:
        db.close()
```

Command (run from the baseline root, then from the track root):

```bash
cd <baseline-or-track-root>
OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 NUMEXPR_NUM_THREADS=2 \
PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=. \
/home/aether/Documents/fantasy/fantasy-projections/fantasy_projections/.venv/bin/python \
/tmp/opencode/d12-work/d12-probe.py
```

Before (frozen baseline):

```text
snapshot_at_18:30 2026-12-10T18:00:00+00:00
snapshot_at_00:36 2026-12-10T18:00:00+00:00
snapshot_publication_metadata {"availabilityVerified": null, "computedAt": null, "modelCutoffAt": null, "publishedAt": null}
lock_in_implicit_at_18:30 2026-12-10T18:00:00+00:00
lock_in_explicit_18:00_at_18:30 2026-12-10T18:00:00+00:00
scorecard_inputs_issued ['2026-12-10T17:00:00+00:00', '2026-12-10T18:00:00+00:00']
lead_counts {"latePublicationExcluded": 0, "selectedIssued": ["2026-12-10T18:00:00+00:00"]}
scan_availability_excluded 0 0
```

After (track):

```text
snapshot_at_18:30 2026-12-10T17:00:00+00:00
snapshot_at_00:36 2026-12-10T18:00:00+00:00
snapshot_publication_metadata {"availabilityVerified": true, "computedAt": "2026-12-11T00:35:00+00:00", "modelCutoffAt": "2026-12-10T18:00:00+00:00", "publishedAt": "2026-12-11T00:36:00+00:00"}
lock_in_implicit_at_18:30 2026-12-10T17:00:00+00:00
lock_in_explicit_18:00_at_18:30 ForecastNotPublishedAtDecision:FORECAST_NOT_PUBLISHED_AT_DECISION
scorecard_inputs_issued ['2026-12-10T17:00:00+00:00']
lead_counts {"latePublicationExcluded": 1, "selectedIssued": ["2026-12-10T17:00:00+00:00"]}
scan_availability_excluded 1 1
```

**Implemented (continuation of the partial track).** Reviewed and kept the coherent partial implementation (9 source files + test module), fixed two small consistency/compat details (`service.snapshot` parses `as_of` before the empty-store check to preserve baseline `ValueError` ordering; `scorecard._empty_scan_counts` includes `availabilityExcluded: 0`), extended the test module from 9 to 12 tests (availability-boundary scan/lock-in/scorecard-cutoff test, weekly-gate baseline blocker test, lead-fit pre-ledger exclusion test), and verified the probe/patch/report.

## 2. Changed files

| Path | Change |
| --- | --- |
| `fantasy_projections/revision_store.py` | D12 publication-availability contract (`PUBLICATION_AVAILABILITY_VERSION = "d12-publication-availability-1"`, basis constants); additive `publication_identity` columns (`model_cutoff_at`, `request_started_at`, `computed_at`, `observed_at`, `published_at`, `availability_basis`, `availability_verified`, `legacy`, `source_observations`) created in schema and added idempotently in `ensure_schema`; `publication_digest` excludes additive `publication`/`scheduleKnownFrom` and volatile source observation times; `normalize_publication_metadata`, `legacy_availability_metadata`, `_availability_from_identity_row`, `SnapshotAvailabilityIndex`, `snapshot_availability_index`, `snapshot_available_at`, `publication_identity_for`; `publication_identity_rows` and `record_publication_identity` return/persist the new fields without promoting legacy rows. |
| `fantasy_projections/service.py` | Controlled clock seam (`clock_now`, `simulated_clock`, `_clock_is_simulated`); `snapshot()` latest/as-of selection uses durable availability with legacy issued-time fallback; `refresh`/`_refresh`/`_refresh_build` separate model cutoff (`issuedAt`), request start, source observations (`_observe` per live source), computed and first durable publication time, wrap publication in an explicit transaction with rollback on failure, preserve original publication metadata on idempotent retry, embed `payload["publication"]`, record durable identity and update scorecard using the publication cutoff; injury ingest/identity takes `observed_at` separate from the refresh cutoff; `_refresh_focus_players(..., as_of=visibility_at)`; `_snapshot_publication_metadata`, `public_meta` additive `publication`, `player_view` additive per-game `publicationAvailability` labelling late rows unavailable instead of removing them. |
| `fantasy_projections/lock_in.py` | `ForecastNotPublishedAtDecision` (`code = "FORECAST_NOT_PUBLISHED_AT_DECISION"`); `_snapshots` annotates availability; explicit/as-of and implicit selection in `_select_snapshot` require availability at `decisionAt` (explicit late reference fails closed; older available revision is fallback); `snapshotSelection` audit fields; `_snapshot_for_decision` finalize guard. |
| `fantasy_projections/replay_origin.py` | `_snapshot_publication_availability`; scope records/provenance carry publication fields plus `SNAPSHOT_AVAILABILITY_LEGACY_ISSUED_FALLBACK` label and `strictProspectiveAvailabilityEligible`; `select_snapshot_at` rejects snapshots published after the origin with reason `NO_SNAPSHOT_PUBLISHED_AT_ORIGIN` / rejection `SNAPSHOT_NOT_YET_PUBLISHED_AT_ORIGIN`; artifact load and revision token include publication availability. |
| `fantasy_projections/scorecard.py` | `_attach_publication_availability`, `_publication_availability_exclusion`, `_publication_detail`; verified-durable exclusions `not_published_at_evaluation_cutoff` and `published_at_or_after_tipoff` with `availabilityExcluded` counts; `_snapshot_revisions`/`_input_revisions` attach availability (inputs prefer verified stored metadata); `_evaluate_revision` excludes; `_scan_snapshots` removes late revisions from selection and retained fallbacks and reports exclusions; `_persist_snapshot_inputs(..., publication_cutoff)` skips late/not-yet-published revisions and stores `publicationAvailability` in input metadata; `update_scorecard(..., availability_cutoff)` reports `availabilityExcluded`, `availabilityExcludedByReason`, `availabilityExcludedRevisions`. |
| `fantasy_projections/lead_calibration_replay.py` | Excludes late-published revisions from pretip saved-revision cases (`latePublicationExcluded` + timing-reason counts) and adds publication fields to selected cases. |
| `fantasy_projections/lead_fit_evidence.py` | `build_lead_fit_ledger_from_db` excludes late publications before distribution/outcome processing (`preLedgerCounts.latePublicationExcluded`) and carries publication fields on ledger rows. |
| `fantasy_projections/readiness.py` | `_lead_assessment` reports `publicationAvailabilityVerifiedCases`; strict verified timing requires `publicationAvailabilityVerified` not explicitly `False` (older artifacts without the field stay readable). |
| `fantasy_projections/weekly_gate.py` | `_resolve_baseline_forecast` adds blocker `baseline_snapshot_not_published_at_decision` when the saved baseline snapshot was not available at the decision instant. |
| `fantasy_projections/test_d12_publication_availability.py` | New focused regression suite (12 tests) covering refresh timing/idempotent retry, crossing-tipoff publishing, same-time control, replay-origin rejection, legacy/migrated/restored DB compatibility, backdated live observation times, commit failure/retry, availability boundaries, weekly-gate blocker and lead-fit pre-ledger exclusion. |

## 3. Implementation contract

- **Publication metadata version/embedding.** `PUBLICATION_AVAILABILITY_VERSION = "d12-publication-availability-1"` is stored additively as top-level `payload["publication"]` on newly refreshed snapshots and mirrored in the `publication_identity` sidecar row. Fields: `contractVersion`, `modelCutoffAt` (equals the immutable `issuedAt`), `requestStartedAt`, `computedAt`, `observedAt`, `publishedAt`, `firstPublishedAt`, `availableAt`, `availabilityBasis`, `availabilityVerified`, `legacy`, `strictProspectiveEligible`, `source`, `status`, `recordedAt`, `sourceObservations`, `declaredPublishedAt` (normalized form additionally carries these). Existing snapshot payloads and immutable identifiers (`issuedAt`, `forecastId`, snapshot primary key) are unchanged; no field is rewritten on retry.
- **Availability basis values.** `durable_publication`, `legacy_migration_unverified`, `legacy_issued_fallback`, `legacy_direct_unverified`, `durable_publication_invalid_timestamp`, `legacy_stored_record_issued_fallback`. Only a parseable `publishedAt` with explicit verification (or durable basis, not declared legacy) yields `availabilityVerified: True, legacy: False, availableAt: publishedAt, publishedAt: <iso>, strictProspectiveEligible: True`. Anything else degrades to `availabilityVerified: False, legacy: True, publishedAt: None, availableAt: modelCutoffAt/issuedAt, strictProspectiveEligible: False`. A direct `record_publication_identity` call without `published_at` stays legacy; legacy/migrated rows are never auto-promoted to proven saved evidence.
- **`snapshot_available_at(availability, at)`.** Returns `(False, "SNAPSHOT_AFTER_ORIGIN")` when `modelCutoffAt > at` (or an unverified fallback's `availableAt > at`), `(False, "SNAPSHOT_NOT_YET_PUBLISHED_AT_ORIGIN")` when verified and `availableAt > at`, `(False, "SNAPSHOT_AVAILABILITY_UNKNOWN")` when the instant/availability is missing, else `(True, None)`.
- **Snapshot selection (CLI/API).** `service.snapshot(db, league, roster, as_of=None)` selects the latest row whose immutable cutoff and resolved availability are both `<= target` (`target = as_of` or `clock_now()`); a row between cutoff and publication is not returned; no later revision is substituted when none is eligible. `public_meta` adds `publication` (normalized); older payloads without it resolve to the legacy issued-time fallback. CLI `projections --as-of` and HTTP `/api/v1/leagues/{league}/rosters/{roster}/projections` optional `asOf` share this function.
- **Lock-In.** `lock_in.record` explicit `forecast_issued_at` still rejects cutoffs after `decisionAt` with `ValueError`; an existing revision with cutoff `<= decisionAt` that was not durably available by `decisionAt` raises `ForecastNotPublishedAtDecision` (`FORECAST_NOT_PUBLISHED_AT_DECISION`, fields `issuedAt`, `availableAt`, `decisionAt`, `league_id`, `roster_id`, `operation`, detail with availability basis/reason). Implicit selection filters candidates to those available at `decisionAt` and keeps the latest available older revision as fallback; if none, `LookupError`. `snapshotSelection` records `mode: "latest_available_at_or_before_decision"` (implicit) or `explicit_forecast_issued_at`, plus `publishedAt`, `availableAt`, `availabilityBasis`, `availabilityVerified`, `legacyAvailability`, `publicationAvailability`. `_snapshot_for_decision` (finalization) raises the same error with `operation="finalize"` if the stored decision's referenced snapshot was not published by `decisionAt`.
- **Replay origin.** Scope records and provenance expose `snapshotModelCutoffAt`, `snapshotRequestStartedAt`, `snapshotComputedAt`, `snapshotObservedAt`, `snapshotPublishedAt`, `snapshotAvailableAt`, `snapshotAvailabilityBasis`, `snapshotAvailabilityVerified`, `snapshotAvailabilityLegacy`, `strictProspectiveAvailabilityEligible`, `publicationAvailability`; unverified rows get approximation label `SNAPSHOT_AVAILABILITY_LEGACY_ISSUED_FALLBACK`. `select_snapshot_at(origin)` rejects a snapshot whose resolved `availableAt > origin` (reason `SNAPSHOT_NOT_YET_PUBLISHED_AT_ORIGIN` for verified durable rows; legacy unverified rows keep `SNAPSHOT_AFTER_ORIGIN`), and reports `reason: "NO_SNAPSHOT_PUBLISHED_AT_ORIGIN"` when all rejections are cutoff/publication only; artifact serialization/load and `_compute_revision_token` include publication availability.
- **Scorecard pretip eligibility.** `_publication_availability_exclusion(revision, evaluation_cutoff=None)` only applies to verified durable rows (legacy/unverified rows keep historical arithmetic and carry `availabilityVerified: False` provenance): excludes with `not_published_at_evaluation_cutoff` when `publishedAt > evaluation_cutoff`, and `published_at_or_after_tipoff` when `publishedAt >= tipoff` (resolved tipoff preferred). `_scan_snapshots(as_of=...)` removes these revisions from latest selection and from retained played revisions while still reporting them in `exclusionDetails`/`exclusionReasons`/`availabilityExcluded`; `_evaluate_revision` also refuses to grade them; `_persist_snapshot_inputs(..., publication_cutoff)` never writes them (existing immutable inputs are not rewritten, and stats report `snapshotInputsAvailabilityExcluded*`); `update_scorecard(..., availability_cutoff)` defaults to the evaluation cutoff, excludes matching already-persisted inputs and reports `availabilityExcluded`, `availabilityExcludedByReason`, `availabilityExcludedRevisions`. Compact inputs record `publicationAvailability` inside `calibration_metadata`.
- **Lead calibration / OOF / readiness / weekly gate.** `lead_calibration_replay.collect_saved_revisions` skips late-publication revisions (`counts.latePublicationExcluded`, `excluded_by_timing[reason]`) while keeping older legitimately available revisions; selected cases include `publishedAt`, `availableAt`, `availabilityBasis`, `publicationAvailabilityVerified`, `strictProspectiveAvailabilityEligible`, `publicationAvailability`. `lead_fit_evidence.build_lead_fit_ledger_from_db` skips them before distribution/outcome checks (`preLedgerCounts.latePublicationExcluded`) and adds the same fields to rows. `readiness._lead_assessment` requires `publicationAvailabilityVerified is not False` for strict `verifiedTimingCases` (older records lacking the field remain compatible) and adds `publicationAvailabilityVerifiedCases`. `weekly_gate._resolve_baseline_forecast` rejects a baseline snapshot not available at `decisionAt` with `baseline_snapshot_not_published_at_decision`.
- **Future-display contract (decided: label unavailable, keep the row).** `service.player_view` adds `game.publicationAvailability` with `contractVersion`, `modelCutoffAt`, `requestStartedAt`, `computedAt`, `observedAt`, `publishedAt`, `firstPublishedAt`, `availableAt`, `availabilityBasis`, `availabilityVerified`, `legacy`, `tipoff`, `availabilityLeadHours`, `pretipAvailable`, `strictPretipEligible`, `displayEligible`, `status` (`available_pretip`, `available_after_tipoff`, `model_cutoff_at_or_after_tipoff`, `publication_availability_tipoff_unknown`, `legacy_availability_unverified`), `unavailableReason` (`PUBLISHED_AT_OR_AFTER_TIPOFF`, `MODEL_CUTOFF_AT_OR_AFTER_TIPOFF`, `TIPOFF_UNKNOWN`, `LEGACY_PUBLICATION_AVAILABILITY_UNVERIFIED`). Rows are never deleted; a late-published game stays stored with `displayEligible: False`, while the older pre-tip snapshot remains readable/selectable as fallback. Legacy rows stay display-eligible with `strictPretipEligible: False`.
- **Idempotent retry / conflicts.** `publication_digest(payload)` is semantic canonical JSON of the payload excluding additive `publication`/`scheduleKnownFrom` keys and volatile source observation timing keys (`fetchedAt`, `observedAt`, `sourceObservedAt`, `observed_at`, `availableFrom`) inside `sources`, so a same-cutoff retry with identical forecast content returns the existing immutable snapshot and its original first-publication metadata (later retry request/observation times never rewrite payload, `publishedAt`, or identity). A differing payload at the same `issued` still allocates a fresh microsecond issue timestamp and records `publication_conflict` as before.
- **Refresh transaction / observation times.** `_refresh` opens `BEGIN IMMEDIATE` when not already in a transaction; a failed commit rolls back snapshots, form states, publication identity, scorecard inputs and maintenance atomically (no partial publication). Live refreshes use `clock_now()` for request start and each source observation (`sleeper`, `schedule`, `injuries`), so a backdated `now=` model cutoff never backdates observation/fetch/ingest timestamps; offline refresh with an explicit cutoff keeps historical issue-time execution semantics (`publishedAt == issuedAt == now`).
- **Schema / migration.** No new migration version or ledger entry was added. `revision_store.ensure_schema` idempotently adds nine additive columns to the existing `publication_identity` sidecar table (`_ensure_publication_availability_columns`, `ALTER TABLE ... ADD COLUMN` if absent; `CREATE TABLE` updated for new stores); existing rows keep default/legacy values and are resolved as legacy fallback (`published_at` NULL ⇒ `availabilityVerified: False`, `legacy: True`). If an old DB is opened without schema ensure, `publication_identity_rows` catches `sqlite3.Error` and the read path falls back to legacy provenance.

## 4. Verification commands and results

All runs used the pinned Python `/home/aether/Documents/fantasy/fantasy-projections/fantasy_projections/.venv/bin/python` from the track root with:
`OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 NUMEXPR_NUM_THREADS=2 PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=.`

- **Static compile** (all 9 source modules + test module):
  ```bash
  PYTHONDONTWRITEBYTECODE=1 PYTHONPYCACHEPREFIX=/tmp/opencode/d12-pycache \
  <pinned-python> -m py_compile \
    fantasy_projections/lead_calibration_replay.py fantasy_projections/lead_fit_evidence.py \
    fantasy_projections/lock_in.py fantasy_projections/readiness.py \
    fantasy_projections/replay_origin.py fantasy_projections/revision_store.py \
    fantasy_projections/scorecard.py fantasy_projections/service.py \
    fantasy_projections/weekly_gate.py fantasy_projections/test_d12_publication_availability.py
  ```
  Result: `PY_COMPILE_OK` (exit 0).

- **New focused regression module**:
  ```bash
  <pinned-python> -m unittest fantasy_projections.test_d12_publication_availability -v
  ```
  Result: `Ran 12 tests ... OK` (all 12 including the restored-backup compatibility test, which runs from the track because the retained backup exists at the project path).

- **New tests + closest existing modules (group 1)** — revision store, injury origin history, readiness, prospective sample:
  ```bash
  <pinned-python> -m unittest fantasy_projections.test_d12_publication_availability \
    fantasy_projections.test_revision_store fantasy_projections.test_c08_injury_origin_history \
    fantasy_projections.test_readiness fantasy_projections.test_prospective_sample
  ```
  Result: `Ran 78 tests in 19.327s` — `OK (skipped=3)` (66 existing tests + 12 new; 3 pre-existing skips).

- **Closest existing modules (group 2)** — lock-in evidence/decision evidence, replay origin, weekly gate binding, calibration selection gate:
  ```bash
  <pinned-python> -m unittest fantasy_projections.test_lock_in_evidence \
    fantasy_projections.test_c05_decision_evidence_asof fantasy_projections.test_replay_origin \
    fantasy_projections.test_c04_weekly_gate_binding fantasy_projections.test_calibration_selection_gate
  ```
  Result: `Ran 97 tests in 20.463s` — `OK`.

- **Closest existing modules (group 3)** — lead-fit evidence ledger, retention UTC, origin context, origin identity:
  ```bash
  <pinned-python> -m unittest fantasy_projections.test_lead_fit_evidence_c13 \
    fantasy_projections.test_retention_utc fantasy_projections.test_c10b_origin_context \
    fantasy_projections.test_origin_identity
  ```
  Result: `Ran 54 tests in 11.333s` — `OK`.

- **Public CLI/API snapshot-selection modules (group 4)** — `test_projections` (131 tests) and `test_lead_calibration` (20 tests) each bind a local loopback `ThreadingHTTPServer`, which the sandbox denies (`PermissionError` on socket bind). Re-run outside the sandbox (local loopback only; no external network):
  ```bash
  <pinned-python> -m unittest fantasy_projections.test_projections fantasy_projections.test_lead_calibration
  ```
  Result: `Ran 151 tests in 33.346s` — `OK` (the same sandbox-denied modules also pass all non-socket tests inside the sandbox; the failure was only `PermissionError` on loopback bind).

- **Defect probe**: command and before (baseline) / after (track) outputs recorded in §1.

- **Patch generation and verification**:
  ```bash
  python3 .../subagent_work/d-goal-tools/make_patch.py \
    .../fantasy-projections-baseline-goal-corrective-d-20261225-181422 \
    .../fantasy-projections-track-goal-corrective-d12-20261225-181422 \
    /home/aether/Documents/fantasy/fantasy-projections/implementation/goal-corrective-d12-patch-20261226-111823.diff
  ```
  Result: `wrote .../goal-corrective-d12-patch-20261226-111823.diff (151535 bytes); 10 changed files` (9 M + 1 A).
  ```bash
  rm -rf /tmp/opencode/d12-applycheck && cp -a <baseline> /tmp/opencode/d12-applycheck
  cd /tmp/opencode/d12-applycheck
  git apply --check <patch>          # exit 0, no output
  git apply <patch>                  # exit 0
  diff -r --exclude=__pycache__ fantasy_projections <track>/fantasy_projections  # exit 0, no output
  ```
  `sha256sum` of the patch: `750cb1473d51a02c21124ca45b02d87a8687d4faaf7691ff8cf64775ac0f9b92`.
  The applied `/tmp` copy also ran `test_d12_publication_availability`: `Ran 12 tests in 1.072s — OK (skipped=1)` (the restored-backup test self-skips under `/tmp` because its project-relative `data/backups` path is absent; it runs from the track/project layout).

## 5. Regression coverage

1. **Ordinary refresh timing separation + idempotent retry** (`test_public_refresh_separates_timestamps_and_retries_idempotently`): distinct `modelCutoffAt == issuedAt`, `requestStartedAt`, `computedAt`, `publishedAt == firstPublishedAt == availableAt`, `availabilityBasis == durable_publication`, `availabilityVerified True`, `legacy False`; stored payload/row `issuedAt` unchanged; sidecar identity row matches; historical `service.snapshot(as_of)` excludes before publication and includes at publication; latest selection follows a simulated clock; same-cutoff retry keeps original payload/publication/identity with zero conflicts.
2. **Crossing tipoff** (`test_crossing_tipoff_refresh_excludes_late_rows_and_preserves_fallback`): refresh with cutoff 18:00, computed 00:35, published 00:36 after the 00:30 tipoff; queries before first cutoff (LookupError), after first cutoff/between cutoff and publication (older 17:00 fallback), at publication and after (18:00); CLI `projections --as-of` returns the older fallback between cutoff and publication; future display labels the late game `available_after_tipoff`, `displayEligible False`, `strictPretipEligible False`, `unavailableReason PUBLISHED_AT_OR_AFTER_TIPOFF` while the older game is `available_pretip` / display-eligible; implicit and explicit Lock-In at 18:30 fall back to the older revision and explicit reference to the late revision raises `ForecastNotPublishedAtDecision` (`FORECAST_NOT_PUBLISHED_AT_DECISION`); explicit older revision succeeds with matching `snapshotSelection`; replay-origin selects the older available snapshot at 18:30 and switches at 00:36; scorecard `_scan_snapshots` excludes the late revision (`published_at_or_after_tipoff`) and `scorecard_inputs` contains only the older revision; `update_scorecard` records no late record; lead calibration reports `latePublicationExcluded: 1` and only the older revision in `selectedCases` with `publicationAvailabilityVerified True` and original `publishedAt`.
3. **Same-time control** (`test_publication_before_tipoff_same_time_control`): all timing fields equal 18:00 (< tipoff); queries before 18:00 fail; at 18:00 selection returns the revision with `available_pretip`/strict eligibility; implicit and explicit Lock-In at 18:30 select it; replay-origin selects it with verified availability; scorecard inputs and lead calibration have no late exclusion (`latePublicationExcluded: 0`).
4. **Replay origin rejection** (`test_replay_origin_rejects_snapshot_not_yet_published`): query at 18:30 between cutoff and publication returns unavailable with reason `NO_SNAPSHOT_PUBLISHED_AT_ORIGIN` and rejection `SNAPSHOT_NOT_YET_PUBLISHED_AT_ORIGIN: 1`; at publication the snapshot is selected with verified provenance.
5. **Legacy row provenance** (`test_legacy_rows_retained_with_unverified_availability_provenance`): raw snapshot row without publication metadata remains readable; `public_meta.publication` shows `availabilityVerified False`, `legacy True`, `publishedAt None`, `availableAt == issuedAt`; game status `legacy_availability_unverified`, `strictPretipEligible False`; replay-origin provenance has legacy approximation label and `strictProspectiveAvailabilityEligible False`; scorecard revision uses `legacy_issued_fallback`; readiness assessment with `publicationAvailabilityVerified False` reports `verifiedTimingCases 0` and the coverage blocker.
6. **Migrated publication identity not promoted** (`test_migrated_publication_identity_is_not_promoted_to_proven_evidence`): old-schema `publication_identity` row with only `recordedAt` migrates in place; rows expose `publishedAt None`, `availabilityVerified False`; availability resolves legacy fallback at issued cutoff (old `recordedAt` is not treated as physical availability); snapshot read stays compatible.
7. **Restored legacy database read compatibility** (`test_restored_legacy_database_reads_stay_compatible_and_unpromoted`): copies the retained `data/backups/player-projections-main-backup-20261221-022627.sqlite3` to a temp file; all publication identity rows are legacy/unverified; latest snapshot read returns the legacy payload shape unchanged (no `"publication"` key injected into stored payload) and selects the latest issued revision.
8. **Backdated live refresh observation times** (`test_live_backdated_refresh_uses_actual_source_observation_times`): online refresh with `now=18:00` (backdated) and a simulated wall clock at 12:00: request start, source observation (`sleeper`, `schedule`, injuries `observed_at`), computed and publication times all use the actual observation clock, `sourceObservations` recorded, source `fetchedAt`/`observedAt` not backdated, model cutoff/row `issuedAt` remains 18:00; a later same-cutoff retry with later observation times is still idempotent (original payload/publication retained, zero conflicts).
9. **Commit failure / retry** (`test_commit_failure_leaves_no_partial_publication_and_retry_succeeds`): injected `sqlite3.OperationalError` on commit leaves zero snapshots, zero publication identity rows and zero conflicts; retry publishes cleanly with a fresh publication time.
10. **Availability boundary for scan/Lock-In/scorecard cutoff** (`test_availability_boundaries_for_scan_and_lock_in_selection`): publication 18:36 before tipoff; `_scan_snapshots` at 18:35:59 excludes by `not_published_at_evaluation_cutoff` (`availabilityExcluded 1`) and at 18:36 has no availability exclusion; implicit Lock-In at 18:35:59 picks the older revision and at 18:36 picks the new revision; `update_scorecard` with availability cutoff 18:35:59 reports `availabilityExcludedByReason {"not_published_at_evaluation_cutoff": 1}` with no late `scorecard_records`, and after publication reports no availability exclusion.
11. **Weekly gate baseline availability** (`test_weekly_gate_rejects_baseline_snapshot_not_published_at_decision`): C04 synthetic weekly-gate fixture with durable publication at 13:00 (after 12:00 decision) is rejected with `baseline_snapshot_not_published_at_decision` (and cascading finalize guard `grade_resolution_error:FORECAST_NOT_PUBLISHED_AT_DECISION`), usable events 0; control publication at 11:55 (before decision) resolves usable events 1 with no rejections.
12. **Lead-fit pre-ledger exclusion** (`test_lead_fit_ledger_excludes_late_publication_from_pretip_rows`): two genuine-shape revisions — early published 17:00:10 vs late published at/after tipoff 00:36; ledger pre-counts `revisionCount 2`, `latePublicationExcluded 1`, `missingOutcome 1`; only the early revision becomes an input row/entry (`issuedAt`/`forecastId` asserted), late revision never reaches the ledger.

## 6. Limitations, handoff and merge instructions

- **Dependencies / ordering.** D12 was implemented from the frozen D baseline against the documented contract; no other assignment's code is present in this track. Roadmap dependencies/consumers:
  - **D07** (canonical UTC order for replay defaults/snapshot selection): shares `service.snapshot`, `lock_in._snapshots`, `scorecard._snapshot_revisions`/`_input_revisions`, `replay_origin` snapshot selection. Merge D07 first and reconcile canonical-timestamp comparison at function level; D12's `service.snapshot` compares canonical parsed timestamps (`optional_timestamp`) and keeps the baseline tie-break `(parsed, issued_text)`.
  - **D09** (reads separate from migrations/backfills): `service.connect` currently calls `revision_store.migrate(db)` → `ensure_schema(db)` where the new additive `publication_identity` columns are added. If D09 removes migrations from ordinary read paths, run the migration/ensure_schema on explicit migration/refresh paths; un-migrated reads degrade safely to legacy provenance (`publication_identity_rows` catches `sqlite3.Error`). Do not re-add a migration from read paths in the merge.
  - **D01b** (unapproved calibration out of refresh/serving): shares `service._refresh`/`refresh`, scorecard input persistence and calibration artifact consumption. D12 changed the `_refresh` publication transaction and passes `availability_cutoff=publication["publishedAt"]` to `update_scorecard`; reconcile this call with D01b's disposition checks and rerun refresh/serving tests. D01a's disposition fields are not implemented here.
  - **D13** (cache keys bound to origin/context): shares `replay_origin` (`_snapshot_scope_record`, `_scope_provenance_from_record`, artifact load/serialization, `_compute_revision_token`, `select_snapshot_at`). D12 added publication availability to the snapshot revision token and artifact items; merge D13's cache-key changes around these functions and rerun `test_replay_origin` + D13 tests.
  - **D36** (Sleeper primary injury source): roadmap says D36 completes integration after D12's observation cutoff and D15/D34b. D12 passes `observed_at=injury_observed` and `observed_at_source` (`"refresh_cutoff"` when the observation equals the offline cutoff else `"refresh_observation"`) to `sources.latest_injuries` and uses the same `observed_at` for `_injury_ingest_outcome`/`_injury_outcome_identity`. Preserve this separation when D36 replaces the adapter.
  - **Shared-file collision points** (coordinator owns final edits): `service.py` (`snapshot`, `refresh`, `_refresh`, `_refresh_build`, `_refresh_focus_players`, `_injury_ingest_outcome`, `_injury_outcome_identity`, `_snapshot_publication_metadata`, `public_meta`, `player_view`, new clock helpers); `revision_store.py` (`ensure_schema`, `_ensure_publication_availability_columns`, `publication_digest`, `publication_identity_rows`, `record_publication_identity`, `_migrate_snapshots` row insert, new availability helpers); `scorecard.py` (`_empty_exclusion_counts`, `_empty_scan_counts`, `_add_exclusion`, `_snapshot_revisions`, `_input_revisions`, `_evaluate_revision`, `_scan_snapshots`, `_persist_snapshot_inputs`, `update_scorecard`, `_revision_from_record`, new publication helpers); `lock_in.py` (`ForecastNotPublishedAtDecision`, `_snapshots`, `_select_snapshot`, `_snapshot_for_decision`, `snapshot_selection`); `replay_origin.py` (scope record/provenance, artifact load, revision token, `select_snapshot_at`); `lead_calibration_replay.py` (`collect_saved_revisions`); `lead_fit_evidence.py` (`build_lead_fit_ledger_from_db`); `readiness.py` (`_lead_assessment`); `weekly_gate.py` (`_resolve_baseline_forecast`). D16/D25b/D38/D24/D37 may also touch scorecard/lock-in selection; apply only D12 hunks at function level as brief §4 requires.
- **Recommended integration order:** D07 → D09 → D12 → D01b → D13 → D36 (with D01a's disposition contract consumed by D01b if present), reconciling shared hunks at function level and rerunning producer/consumer tests.
- **Coordinator checks after merge:** run the full suite plus `test_d12_publication_availability`, `test_revision_store`, `test_replay_origin`, `test_lock_in_evidence`, `test_c05_decision_evidence_asof`, `test_c04_weekly_gate_binding`, `test_lead_calibration`, `test_lead_fit_evidence_c13`, `test_readiness`, `test_prospective_sample`, `test_projections`, `test_c10b_origin_context`, `test_origin_identity`, `test_retention_utc`, `test_c08_injury_origin_history`, `test_calibration_selection_gate`; verify on a temp copy of the restored main DB that `service.snapshot` reads legacy rows without promotion and a refresh writes the new columns/identity idempotently; confirm no main DB/backup writes and that old snapshot payloads remain readable with additive `publication`/`publicationAvailability` fields.
- **Portable reproduction command** (from integrated source root, pinned Python/PYTHONPATH):
  ```bash
  OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 NUMEXPR_NUM_THREADS=2 \
  PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=. <pinned-python> -m unittest \
    fantasy_projections.test_d12_publication_availability -v
  ```
  Expect the 12 tests to pass (from the project layout the restored-backup test runs; from a `/tmp` copy it self-skips). Alternatively use the §1 inline probe: baseline selects `2026-12-10T18:00:00+00:00` at 18:30 and includes both scorecard inputs; track selects `2026-12-10T17:00:00+00:00`, raises `ForecastNotPublishedAtDecision` for the explicit late reference, persists only the older input, reports `latePublicationExcluded: 1`, and excludes the late row from the scan.
- **Limitations:** synthetic/contract-only fixtures (no real-data or network verification was required or performed; no candidate activation). Pure reporting/model arithmetic outside publication availability is unchanged. The restored-backup path assumes the project's retained `data/backups/player-projections-main-backup-20261221-022627.sqlite3` for the compatibility test (self-skips if absent). Legacy rows with uncertain physical availability are intentionally never auto-promoted; strict prospective claims exclude them from verified-timing coverage. `weekly_gate` and lead-fit ledger coverage use synthetic fixtures (`test_c04_weekly_gate_binding` fixture and a minimal saved-revision DB). Socket-binding existing tests (`test_projections`, `test_lead_calibration`) were verified outside the sandbox because loopback bind is denied inside it.

Only this report and the focused patch were written in main `implementation/`; no main source, plan, DB, backup, frozen baseline or other-track edits were made. Temporary scratch paths `/tmp/opencode/d12-*` and `/tmp/opencode-d12-partial.diff` were removed after verification.
