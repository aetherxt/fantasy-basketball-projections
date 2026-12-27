# D35b — Reconcile inherited role, period and discipline evidence after corrections

**Assignment:** D35b (corrective goal D; [dispatch brief](goal-corrective-d-dispatch-brief-20261225-181422.md), roadmap [`plan/next-model-improvements.md`](../plan/next-model-improvements.md) lines 262–268).
**Status:** implementation complete in isolated track; no main source/plan edits; no candidate activation.
**Baseline:** run stamp `20261225-181422`; `fantasy_projections/subagent_work/fantasy-projections-baseline-goal-corrective-d-20261225-181422`; source tree SHA-256 `06697e766a6374be93e3655c5ffb99e4ddad8584ca7fd5cb6f9cc7c8a43f36dd`; plan SHA-256 `6cc08c85175fe881e3dec80a80f9b50f1386d06a0ad0868242137db95885d178`.
**Track:** `fantasy_projections/subagent_work/fantasy-projections-track-goal-corrective-d35b-20261225-181422`.
**Focused patch:** `implementation/goal-corrective-d35b-patch-20261226-134545.diff` (SHA-256 `8ffcf184ee9d0f283c925fc064439a3080b565ed1a481360a15bca2b66b94edf`; 2 changed files: 1 source hunk in `final_coverage.py` + 1 new test module).

## 1. Scope and defect fixed

**Observed before (baseline).** `final_coverage.reconcile_row` inherited prior evidence using box-total/count equality alone:

- A later independently verified archive correction from zero technicals to one (`tf 0 → 1`, both rows `disciplineVerified=True`) was downgraded to `disciplineVerified=False` with `invalidated=["discipline"]` and `reasons=["discipline_totals_contradicted"]`, because the old `disciplineVerified is True` branch compared counts and unconditionally invalidated on any difference before considering incoming verification.
- A box-only correction that changed `team`/`opponent` while keeping identical box totals preserved the old `quarter`, `periodCounts`, `periodEvidence`, `closing`, `starter` and verified zero-count `discipline` evidence. `_closing_compatible` only checked box/quarter totals and never checked team identity; `merge_archive_row` preserved compatible period features; starter inheritance was unconditional.
- A normalized played→DNP correction carrying explicit zero `tf`/`ff` retained the old played row's `disciplineVerified=True` (and `starter=True`) solely because counts matched; participation was never part of the compatibility decision.

**Expected/after.** Inherited role (starter), play-by-play/period (`quarter`, `periodCounts`, `periodEvidence`), rotation/closing (`closing`) and discipline evidence require compatible team/opponent identity and participation. Discipline verification is reconciled by evidence authority and predecessor revision availability, not count equality: verified incoming corrections stay verified; unverified/ambiguous changed counts never inherit verification; a compatible box-only identical repeat may retain prior verified discipline only with explicit predecessor provenance metadata; team or participation changes withhold old discipline verification. A valid verified correction scores with the revised deduction and remains authoritative, while an earlier cutoff/snapshot resolves the old verified count.

**Reproduction probe** (synthetic contract-only probe; run on unmodified baseline then on the track):

```python
# /tmp/opencode/d35b-probe.py
import copy, json
from fantasy_projections import closing as closing_model, final_coverage as fc, periods

quarter = [
    {"seconds": 450.0, "attempts": [0, 0, 0], "makes": [0, 0, 0]},
    {"seconds": 450.0, "attempts": [0, 0, 0], "makes": [0, 0, 0]},
    {"seconds": 450.0, "attempts": [0, 0, 0], "makes": [0, 0, 0]},
    {"seconds": 450.0, "attempts": [5, 3, 2], "makes": [3, 1, 1]},
    {"seconds": 0.0, "attempts": [0, 0, 0], "makes": [0, 0, 0]},
]
counts = {stat: [0, 0, 0, 0, 0] for stat in periods.PERIOD_COUNTS}
for stat, value in {"ast": 2, "stl": 1, "tov": 1, "oreb": 1, "dreb": 2}.items():
    counts[stat][3] = value
old = {
    "game": "g1", "player": "p1", "date": "2026-12-01",
    "team": "teamA", "opponent": "teamB", "min": 30.0, "starter": True,
    "status": "played", "pts": 10, "fgm": 4, "fga": 8, "fg3m": 1, "fg3a": 3,
    "ftm": 1, "fta": 2, "oreb": 1, "dreb": 2, "ast": 2, "stl": 1, "blk": 0,
    "tov": 1, "pf": 2, "tf": 0, "ff": 0, "disciplineVerified": True,
    "quarter": quarter, "periodCounts": counts,
    "periodEvidence": {
        "featureVersion": periods.PERIOD_FEATURE_VERSION,
        "source": periods.PERIOD_SOURCE,
        "quarter": {"status": "verified"},
        "periodCounts": {"status": "verified", "stats": list(periods.PERIOD_COUNTS)},
    },
    "closing": {
        "featureVersion": closing_model.CLOSING_FEATURE_VERSION,
        "reconciled": True, "minutes": 5.0, "fg2m": 1, "fg2a": 2,
        "fg3m": 1, "fg3a": 1, "ftm": 0, "fta": 0, "fga": 3, "pts": 5,
    },
}
prov = {
    "status": "available", "current": True, "source": "archive_fixture",
    "verified": True, "legacyBlank": False, "backdated": False,
    "knownFrom": "2026-12-02T10:00:00+00:00", "knownUntil": None,
    "revisionId": "rev-original", "bodySha256": "digest-original",
}
at = "2026-12-03T10:00:00+00:00"
corrected = copy.deepcopy(old); corrected.update(tf=1, disciplineVerified=True)
m1, r1 = fc.reconcile_row(old, corrected, old_provenance=prov, observed_at=at)
swapped = copy.deepcopy(old); swapped.update(team="teamC", opponent="teamD", disciplineVerified=False)
for k in ("quarter", "periodCounts", "periodEvidence", "closing", "starter"):
    swapped.pop(k, None)
m2, r2 = fc.reconcile_row(old, swapped, old_provenance=prov, observed_at=at)
dnp = {"game": "g1", "player": "p1", "date": "2026-12-01", "team": "teamA",
       "opponent": "teamB", "min": 0, "status": "dnp", "statusSource": "nba_final_box",
       "statusRaw": "0", "disciplineVerified": False, "tf": 0, "ff": 0}
m3, r3 = fc.reconcile_row(old, dnp, old_provenance=prov, observed_at=at)
unverified = copy.deepcopy(old); unverified.update(tf=1, disciplineVerified=False)
m4, r4 = fc.reconcile_row(old, unverified, old_provenance=prov, observed_at=at)
print(json.dumps({
    "verified_correction": {"tf": m1.get("tf"), "disciplineVerified": m1.get("disciplineVerified"), "preserved": r1["preserved"], "invalidated": r1["invalidated"], "reasons": r1["reasons"]},
    "team_swap_box_only": {k: m2.get(k) for k in ("team", "opponent", "quarter", "periodCounts", "closing", "starter", "disciplineVerified")},
    "dnp_zero_counts": {k: m3.get(k) for k in ("status", "min", "starter", "disciplineVerified", "quarter", "closing")},
    "unverified_changed": {"tf": m4.get("tf"), "disciplineVerified": m4.get("disciplineVerified"), "reasons": r4["reasons"]},
}, sort_keys=True, default=str))
```

Command:

```bash
cd <baseline-or-track-root>
OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 NUMEXPR_NUM_THREADS=2 \
PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=. \
/home/aether/Documents/fantasy/fantasy-projections/fantasy_projections/.venv/bin/python \
/tmp/opencode/d35b-probe.py
```

Before (baseline):

```json
{"dnp_zero_counts": {"closing": null, "disciplineVerified": true, "min": 0, "quarter": null, "starter": true, "status": "dnp"}, "team_swap_box_only": {"closing": {"featureVersion": "closing-features-3", "fg2a": 2, "fg2m": 1, "fg3a": 1, "fg3m": 1, "fga": 3, "fta": 0, "ftm": 0, "minutes": 5.0, "pts": 5, "reconciled": true}, "disciplineVerified": true, "opponent": "teamD", "periodCounts": {"ast": [0, 0, 0, 2, 0], "blk": [0, 0, 0, 0, 0], "dreb": [0, 0, 0, 2, 0], "oreb": [0, 0, 0, 1, 0], "stl": [0, 0, 0, 1, 0], "tov": [0, 0, 0, 1, 0]}, "quarter": [{"attempts": [0, 0, 0], "makes": [0, 0, 0], "seconds": 450.0}, {"attempts": [0, 0, 0], "makes": [0, 0, 0], "seconds": 450.0}, {"attempts": [0, 0, 0], "makes": [0, 0, 0], "seconds": 450.0}, {"attempts": [5, 3, 2], "makes": [3, 1, 1], "seconds": 450.0}, {"attempts": [0, 0, 0], "makes": [0, 0, 0], "seconds": 0.0}], "starter": true, "team": "teamC"}, "unverified_changed": {"disciplineVerified": false, "reasons": ["discipline_totals_contradicted"], "tf": 1}, "verified_correction": {"disciplineVerified": false, "invalidated": ["discipline"], "preserved": ["quarter", "periodCounts", "closing"], "reasons": ["discipline_totals_contradicted"], "tf": 1}}
```

After (track):

```json
{"dnp_zero_counts": {"closing": null, "disciplineVerified": false, "min": 0, "quarter": null, "starter": null, "status": "dnp"}, "team_swap_box_only": {"closing": null, "disciplineVerified": false, "opponent": "teamD", "periodCounts": null, "quarter": null, "starter": null, "team": "teamC"}, "unverified_changed": {"disciplineVerified": false, "reasons": ["discipline_totals_contradicted"], "tf": 1}, "verified_correction": {"disciplineVerified": true, "invalidated": [], "preserved": ["quarter", "periodCounts"], "reasons": [], "tf": 1}}
```

**Implemented.** Reworked `final_coverage.reconcile_row` and added compatibility/authority helpers above it: normalized team/opponent identity compatibility, normalized participation compatibility (documented canonical played/DNP plus positive/zero minutes), discipline evidence authority/conflict classification (`disciplineVerified`, D35 `disciplineReason`/`disciplineEvidence`), preserved-verification provenance metadata, and identity/participation gating of inherited period, closing, starter and discipline evidence. Extended the additive reconciliation report (new `reverified`, `compatibility`, `discipline` fields) and `apply_official_final`'s persisted coverage reconciliation summary accordingly. No edit to `sources.py`, `periods.py`, `closing.py`, `revision_store.py` or `service.py` was required: `service._save_appearances` already passes resolver predecessor provenance and persists the merged row; `apply_official_final` and archive paths already route through `reconcile_row`.

## 2. Changed files

| Path | Change |
| --- | --- |
| `fantasy_projections/final_coverage.py` | Added identity/participation compatibility and discipline authority/provenance helpers above `reconcile_row`; rewrote `reconcile_row` inheritance and additive report; extended `apply_official_final` reconciliation summary with `reverified`, `compatibility`, `discipline`. |
| `fantasy_projections/test_d35b_reconcile_role_period_discipline.py` | New focused regression module (10 tests) covering verified correction, unverified/ambiguous/conflicting discipline, box-only repeat provenance/idempotency, team/participation corrections, DNP zero counts, provenance availability/legacy gates, `service._save_appearances` historical revisions + direct historical scoring, refresh publication with nonzero technical-foul weight, and `apply_official_final` integration. |

No fixture files, schema files, migrations, plan files, main source files or main DB were changed.

## 3. Implementation contract

- **Entry points/signature:** `final_coverage.reconcile_row(old_row, incoming_row, *, old_provenance=None, observed_at=None)` signature is unchanged. `report` keeps existing keys (`preserved`, `invalidated`, `oldPresent`, `reasons`, `applied`, `oldProvenance`, `provenanceStatus`) and adds `reverified` (groups explicitly supplied/reverified by incoming), `compatibility: {identityCompatible, participationCompatible}`, and `discipline: {status, authority, reason, oldStatus, incomingStatus, oldCounts, incomingCounts, mergedCounts, preservedFrom}`. Additive report keys are also included in `apply_official_final`'s `reconciliation` summary.
- **Identity compatibility:** normalized `team` and `opponent` values (stripped strings; missing/blank → `None`) must match between predecessor and incoming row. Missing on both sides compares equal for legacy rows; one-sided missing or a changed team/opponent is incompatible (`reason: source_identity_changed`). This blocks inheritance of source-attributed play-by-play/period (`quarter`, `periodCounts`, `periodEvidence`), rotation/closing (`closing`), lineup/starter (`starter`) and discipline evidence. Incoming rows that explicitly carry their own valid new features on the corrected identity are accepted/reverified (`reverified` includes those groups); old incompatible groups are withheld and reported in `invalidated`.
- **Participation compatibility:** documented canonical status (`played` vs `dnp` via `result_evidence.map_source_status`/`_classify_row`) must match, and positive vs zero `min` presence must match when both minutes are numeric. A played↔DNP transition (`reason: participation_changed`) blocks inherited period/closing/starter/discipline evidence even when counts are equal.
- **Starter/role:** inherited only when incoming omits starter (`absent`/`None`) and identity/participation are compatible (`preserved: starter`). Explicit incoming starter wins; on incompatible identity/participation an inherited old starter is withheld (`invalidated: starter`), and an explicit incoming starter is reported as `reverified: starter`.
- **Period/closing:** when identity/participation are incompatible, old period/periodEvidence fields are stripped before `period_model.merge_archive_row` so box-total compatibility alone cannot carry them; old closing preservation still requires usable closing + no incoming event-stream contradiction + `_closing_compatible`, and now additionally compatible identity/participation. Incoming usable closing is accepted (`reverified: closing`); unusable incoming closing is rejected (`closing_evidence_rejected`). Same-team compatible box-only updates preserve quarter/periodCounts/closing unchanged (periodEvidence gains normal `preserved` metadata).
- **Discipline authority:**
  - A row is authoritative verified only when top-level `disciplineVerified is True` and any nested `disciplineEvidence` does not contradict it (D35 `status=="verified"`, `verified is True`, empty `reasons`, no `missingColumns`). Conflicting top-level/nested verification fails closed to `False` (`discipline_evidence_conflicting`).
  - Incoming verified correction always wins and remains `disciplineVerified=True`, regardless of changed counts or corrected team identity (`reverified: discipline`, or `preserved: discipline` when old authoritative verification had identical counts/identity/participation). Old count is never allowed to downgrade a later verified correction.
  - When incoming is unverified/missing and predecessor is authoritative verified with valid nonnegative integer `tf`/`ff`: verification is retained only for a **box-only identical repeat** — compatible identity/participation, equal old/merged counts, and no incoming event-stream/unverified discipline evidence (`reasons: discipline_correction_unverified` blocks an event-bearing unverified feed). A D35 unverified block whose `reasons`/`feedReasons` are `missing_events` and `eventCount` is `0`/absent represents an absent event partition, not a contradictory discipline observation, and remains eligible for box-only retention. Preserved rows receive `disciplineEvidence` with `status: verified`, `verified: True`, `reasons: []`, `preserved: True`, and `preservedFrom: {knownFrom, knownUntil?, revisionId, bodySha256, source, verified}` (existing D35 evidence keys/version are retained; `preservedFrom` is not overwritten on repeated refetch, keeping the original observation identity and making repeat reconciliation idempotent). Baseline rows without prior evidence receive version `d35b-discipline-preservation-1`.
  - Otherwise old verification is invalidated (`disciplineVerified=False`, `invalidated: discipline`) with reasons: `discipline_totals_contradicted` when counts differ or merged/old discipline counts are missing/invalid; `discipline_correction_unverified` for event-bearing unverified/ambiguous feeds with matching counts; `source_identity_changed` / `participation_changed` when identity/participation changed; `discipline_counts_missing` when authoritative old verification lacks valid counts; `discipline_evidence_conflicting` for conflicting incoming/old evidence.
  - Predecessor revision availability gates remain unchanged (`predecessor_unavailable`, `predecessor_known_after_observation`, `predecessor_interval_expired_before_observation`, `predecessor_provenance_uncertain` return incoming untouched). Legacy/uncertain current provenance may still forward-merge compatible period/closing/starter groups for compatibility, but never certifies discipline verification (`predecessor_discipline_provenance_unverified`); direct callers omitting `old_provenance` keep legacy forward-merge behaviour.
- **Stored provenance/backward compatibility:** old revision bodies and sidecar metadata remain intact in `appearance_revisions`/`source_revision_meta`; historical readers at earlier cutoffs still resolve the old verified count. Additive `disciplineEvidence`/`preservedFrom` fields are ignored by older consumers; no schema migration or version bump was added.

## 4. Verification commands and results

All commands run from the track root with pinned Python `/home/aether/Documents/fantasy/fantasy-projections/fantasy_projections/.venv/bin/python` and environment `OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 NUMEXPR_NUM_THREADS=2 PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=.` unless noted.

- New regression module: `python -m unittest fantasy_projections.test_d35b_reconcile_role_period_discipline -v` → **Ran 10 tests, OK**.
- `python -m unittest fantasy_projections.test_final_coverage fantasy_projections.test_revision_store fantasy_projections.test_grading_consumers -q` → **Ran 55 tests, OK**.
- `python -m unittest fantasy_projections.test_periods fantasy_projections.test_closing_evidence fantasy_projections.test_import_integrity -q` → **Ran 32 tests, OK (skipped=1)**.
- `python -m unittest fantasy_projections.test_c16c_replay_scoring_evidence fantasy_projections.test_c16a_form_weekly_replay -q` → **Ran 28 tests, OK**.
- `python -m unittest fantasy_projections.test_history_aggregates_c15b -q` → **Ran 9 tests, OK**.
- `python -m unittest fantasy_projections.test_replay_origin_a03b -q` → **Ran 26 tests, OK**.
- `python -m unittest fantasy_projections.test_form -q` → **Ran 57 tests, OK**.
- Filtered `test_c09_final_completion` + `test_c15a_history_participation` + `test_history_window` excluding the two HTTP-server tests (sandbox cannot bind `127.0.0.1`): **Ran 26 tests, OK (skipped=1)**. Unfiltered run: 28 tests, 1 skip, 2 `PermissionError: [Errno 1] Operation not permitted` at `ThreadingHTTPServer` construction only (no assertion failures).
- `python -m unittest fantasy_projections.test_projections -q` → **Ran 131 tests; 127 OK, 4 errors**, all four `PermissionError` in `ThreadingHTTPServer` bind for CLI/API tests (`test_task2_cli_api...`, `test_integration_fixture_cli_api...`, `test_closing_audit_cli_and_api...`, `test_refresh_api_validates...`); no non-socket failures.
- Static: `python3 -m py_compile fantasy_projections/final_coverage.py fantasy_projections/test_d35b_reconcile_role_period_discipline.py` → `PY_COMPILE_OK`.
- Patch generation: `python3 .../d-goal-tools/make_patch.py <baseline> <track> implementation/goal-corrective-d35b-patch-20261226-134545.diff` → 2 changed files (`M final_coverage.py`, `A test_d35b_reconcile_role_period_discipline.py`).
- Fresh baseline copy `/tmp/opencode/d35b-applycheck`: `git apply --check <patch>` → `APPLY_CHECK_OK`; `git apply <patch>` + `diff -r --exclude='__pycache__' fantasy_projections <track>/fantasy_projections` → `DIFF_TRACK_MATCH`.
- Patch SHA-256: `8ffcf184ee9d0f283c925fc064439a3080b565ed1a481360a15bca2b66b94edf`.
- Read-only hash checks: main DB `data/player-projections.sqlite3` = `f548e75e8bcf843764383670bcb01f878059915d5e4576bc40f0d13901cf01b3` and backup `data/backups/player-projections-main-backup-20261224-183136.sqlite3` = `0b3f8b7a8205bc03312904da81fcfafc675606450a8d447ca5ff39330f621987` unchanged (no writes/migrations/refresh executed).

## 5. Regression coverage

Synthetic contract-only fixtures (`test_d35b_reconcile_role_period_discipline.py`, 10 tests):

1. **Eligible verified correction (0 → 1 technical)** — old verified row merged with a later verified archive row keeps `disciplineVerified=True`, `tf=1`, `ff=0`, no discipline invalidation, `reverified=["discipline"]`; works with and without D35 `disciplineEvidence`; verified correction plus corrected team identity remains authoritative.
2. **Unverified changed value / ambiguous feed / conflicting evidence** — unverified changed `tf=1` sets `disciplineVerified=False` with `invalidated=["discipline"]` and `discipline_totals_contradicted`; explicit unverified/ambiguous D35 feed with matching counts sets `False` with `discipline_correction_unverified`; top-level `True` + nested unverified and top-level `False` + nested verified both fail closed with `discipline_evidence_conflicting`.
3. **Box-only identical repeat with provenance** — preserves quarter/periodCounts/closing/starter/discipline; `disciplineEvidence` has `status="verified"`, `preserved=True`, and `preservedFrom` with original `knownFrom`, `revisionId`, `source`; second reconciliation is byte-identical and keeps original `preservedFrom`; existing D35 evidence keys/version retained; box-only row missing top-level flag retains verification; D35 `missing_events` box-only partition retains prior verification; D35 event-bearing ambiguous feed blocks it.
4. **Team correction with equal zero counts** — swapped `team`/`opponent` with identical box and `tf=ff=0`: merged target identity only; `quarter`, `periodCounts`, `periodEvidence`, `closing`, `starter`, `disciplineEvidence` absent; `disciplineVerified=False`; `invalidated` includes quarter, periodCounts, closing, starter, discipline; `reasons` includes `source_identity_changed`; compatibility reports identity false.
5. **Explicitly reverified features on corrected identity** — swapped incoming carrying new valid quarter/periodCounts/closing/starter and verified `tf=1` is accepted and reported in `reverified` (not old-preserved); same-team explicit starter update wins while period/closing/discipline stay valid.
6. **Normalized DNP with explicit zero counts** — played verified TF=0 row → DNP with `tf=ff=0`, `disciplineVerified=False`: `disciplineVerified=False`, no inherited starter/quarter/periodCounts/periodEvidence/closing/disciplineEvidence, `invalidated` has all five groups, `reasons` includes `participation_changed`; reverse DNP→played verified row is accepted and participates changed.
7. **Provenance availability and legacy gates** — unavailable, expired, and future-known predecessors return incoming untouched with existing reason codes; legacy/uncertain current provenance does not certify discipline (`predecessor_discipline_provenance_unverified`) while preserving prior period/closing/starter forward compatibility; direct caller without provenance retains legacy forward behavior.
8. **`service._save_appearances` historical revisions and direct scoring** — T1 old verified `tf=0`; T1B box-only repeat preserves verification with `preservedFrom` pointing at T1 `archive_fixture`; T2 verified correction `tf=1`; three revision-history versions with original T1 body/source/verified metadata retained; cutoff reads at T1/T1B return `tf=0`, after T2 returns `tf=1`; direct `result_evidence.classify_result` and `service.player_history` old/new snapshots both grade `verified_complete`/`authoritative` with scores differing by exactly 0.5 under `tf=-0.5` (new TF deduction applied).
9. **Refresh publication with nonzero technical-foul weight** — frozen `build_refresh_fixture` synthetic DB with `scoring_weights` including `tf=-0.5, ff=-1.0`; first refresh at 18:00 publishes authoritative result `fpts=34.2`; verified correction `tf=0→1` at 19:00; second refresh at 20:00 publishes authoritative `fpts=33.7` (revised deduction 0.5); earlier snapshot body remains immutable with 34.2.
10. **`apply_official_final` integration** — official final with swapped team/opponent withholds old quarter/closing/starter/discipline with `source_identity_changed` and persisted summary compatibility/discipline fields; compatible same-team official final preserves all groups and records `preservedFrom` provenance.

## 6. Limitations, handoff and merge instructions

- **Dependencies/order:** D35 owns new archive event validation and additive row keys `disciplineReason`/`disciplineEvidence` in `sources.py`; D35b consumes those keys when present and remains compatible with baseline boolean-only rows. D31 owns official game-duration and team-completeness checks; D33 owns raw source validation; D34 owns archive dedup/canonical payload revision identity. Per roadmap merge order, integrate **D33 → D34 → D35**, then **D35b after D35 and D31** define the corrected evidence shape, and validate with D31/D32 writers. D34's canonical archive payload hashing should account for the additive `disciplineEvidence.preserved`/`preservedFrom` fields written on preserved rows (they are absent on fresh imports and added deterministically on reconciliation).
- **Shared-file collisions:** only `fantasy_projections/final_coverage.py` is edited. Collision points for the coordinator: the new helper block immediately above `reconcile_row`, the replaced `reconcile_row` body, and the additive fields in `apply_official_final`'s `reconciliation[player]` summary. `service.py`, `sources.py`, `periods.py`, `closing.py`, `revision_store.py`, tests of existing modules and fixtures are untouched by D35b. Merge function-level any concurrent `final_coverage.py` changes from D31/D32 (and any D35 follow-up), preserving D35b's compatibility/discipline branches; never copy the whole track directory over another.
- **Coordinator checks to rerun:** D35/`test_d35_discipline_evidence`, D33/D34/D34b/D35 fixtures and `test_final_coverage` including `test_archive_box_only_partition_preserves_richer_period_and_closing` (D35 now emits `missing_events` evidence on box-only partitions; D35b treats that as absent event evidence when deciding box-only retention), `test_revision_store`, `test_periods`, `test_closing_evidence`, `test_grading_consumers`, `test_form`, `test_import_integrity`, refresh/publication regressions and historical scorecard/player-history reads with nonzero `tf`/`ff` weights. Run the full suite in a loopback-capable runner (the four `ThreadingHTTPServer` bind failures in this sandbox are environmental).
- **Portable reproduction command** (from integrated source root with pinned Python/PYTHONPATH):
  ```bash
  OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 NUMEXPR_NUM_THREADS=2 \
  PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=. <pinned-python> -m unittest \
  fantasy_projections.test_d35b_reconcile_role_period_discipline -v
  ```
  Inline probe expectation: `verified_correction.disciplineVerified == true` with `tf == 1`; `team_swap_box_only` has `quarter/periodCounts/closing/starter == null` and `disciplineVerified == false`; `dnp_zero_counts` has `starter == null` and `disciplineVerified == false`.
- **Limitations:** synthetic/contract-only fixtures only; no real-data or network verification was performed. D35's `sources.py` validation is not present in this isolated track (simulated via normalized D35-shaped fixtures/tests); D35's box-only `missing_events` semantics were explicitly covered. Team/opponent identity comparison uses exact normalized `team`/`opponent` strings (no crosswalk alias normalization in `final_coverage.py`), so callers must keep canonical team identity representations between archive and official-final rows. No schema migration was added; additive row/report fields are backward-compatible for older snapshots.

Only this report and the focused patch were written in main `implementation/`; no main source, plan, DB, backup, frozen baseline, `d-goal-tools` or other-track edits were made. Temporary scratch paths `/tmp/opencode/d35b-*` were removed after verification.
