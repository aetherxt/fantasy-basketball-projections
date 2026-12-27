# D03 — Resolve league calendars using observation time

- **Assignment:** D03 — [dispatch brief](goal-corrective-d-dispatch-brief-20261225-181422.md), roadmap `plan/next-model-improvements.md` lines 30–34.
- **Status:** implementation complete in isolated track; no main source/plan edits; no candidate activation.
- **Baseline:** run stamp `20261225-181422`; baseline `fantasy_projections/subagent_work/fantasy-projections-baseline-goal-corrective-d-20261225-181422`; source tree SHA-256 `06697e766a6374be93e3655c5ffb99e4ddad8584ca7fd5cb6f9cc7c8a43f36dd`; plan SHA-256 `6cc08c85175fe881e3dec80a80f9b50f1386d06a0ad0868242137db95885d178`.
- **Track:** `fantasy_projections/subagent_work/fantasy-projections-track-goal-corrective-d03-20261225-181422`.
- **Focused patch:** `implementation/goal-corrective-d03-patch-20261226-024356.diff` (SHA-256 `504b2accc1cbc7ee2a8b69cb2a8ba06f61a2cd262177533fcc3a8aabeaa943ce`; 6 files, own slice only).

## 1. Scope and defect fixed

**Observed before (baseline).** `schedule.boundary_revision_for_cutoff` filtered and ordered league boundary revisions only by stored `known_from` and `_boundary_revision_details` reported `observedAt` without using it for eligibility. A correction imported with claimed `known_from=2026-11-10` but first explicitly observed at `observed_at=2026-12-10` was selected as the verified week-8 boundary at a `2026-12-05` origin, before it had been observed. The same raw query in `replay_origin.EvidenceIndex._boundary_at_origin` scope-inference and the origin adapter returned the unseen correction. `recorded_at` (ingestion time) was stored separately but not surfaced as an availability dimension, and there was no independently verified earlier-publication path distinct from a supplied backdate.

Exact reproduction command used from the baseline copy (the same script was run from the track after the fix):

```bash
cd /home/aether/Documents/fantasy/fantasy-projections/fantasy_projections/subagent_work/fantasy-projections-baseline-goal-corrective-d-20261225-181422
OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 NUMEXPR_NUM_THREADS=2 \
  PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=. \
  /home/aether/Documents/fantasy/fantasy-projections/fantasy_projections/.venv/bin/python \
  /tmp/opencode/d03-probe/repro.py
```

Probe (`/tmp/opencode/d03-probe/repro.py`, temporary synthetic SQLite DB): import two same-league/season/week-8 verified revisions. Original: `known_from=observed_at=2026-11-01T00:00:00Z`, endAt `2026-12-08T00:00:00Z`. Correction: `known_from=2026-11-10T00:00:00Z`, explicit `observed_at=2026-12-10T00:00:00Z`, endAt `2026-12-09T00:00:00Z`. Resolve with `schedule.boundary_revision_for_cutoff` and `replay_origin.EvidenceIndex._boundary_at_origin` at Dec 5 and Dec 11.

Before (baseline):

```json
{
  "correction": "bnd-correction",
  "original": "bnd-original",
  "results": {
    "dec05": {
      "originEndAt": "2026-12-09T00:00:00+00:00",
      "originRevisionId": "bnd-correction",
      "originVerified": true,
      "scheduleEndAt": "2026-12-09T00:00:00+00:00",
      "scheduleKnownFrom": "2026-11-10T00:00:00+00:00",
      "scheduleObservedAt": "2026-12-10T00:00:00+00:00",
      "scheduleRevisionId": "bnd-correction",
      "scheduleVerified": true
    },
    "dec11": {
      "originEndAt": "2026-12-09T00:00:00+00:00",
      "originRevisionId": "bnd-correction",
      "originVerified": true,
      "scheduleEndAt": "2026-12-09T00:00:00+00:00",
      "scheduleKnownFrom": "2026-11-10T00:00:00+00:00",
      "scheduleObservedAt": "2026-12-10T00:00:00+00:00",
      "scheduleRevisionId": "bnd-correction",
      "scheduleVerified": true
    }
  }
}
```

Expected/after (track):

```json
{
  "correction": "bnd-correction",
  "original": "bnd-original",
  "results": {
    "dec05": {
      "originEndAt": "2026-12-08T00:00:00+00:00",
      "originRevisionId": "bnd-original",
      "originVerified": true,
      "scheduleEndAt": "2026-12-08T00:00:00+00:00",
      "scheduleKnownFrom": "2026-11-01T00:00:00+00:00",
      "scheduleObservedAt": "2026-11-01T00:00:00+00:00",
      "scheduleRevisionId": "bnd-original",
      "scheduleVerified": true
    },
    "dec11": {
      "originEndAt": "2026-12-09T00:00:00+00:00",
      "originRevisionId": "bnd-correction",
      "originVerified": true,
      "scheduleEndAt": "2026-12-09T00:00:00+00:00",
      "scheduleKnownFrom": "2026-11-10T00:00:00+00:00",
      "scheduleObservedAt": "2026-12-10T00:00:00+00:00",
      "scheduleRevisionId": "bnd-correction",
      "scheduleVerified": true
    }
  }
}
```

**Implemented.**

- Canonical boundary-revision availability computation in `schedule.py` (`_boundary_availability`, `_public_availability`, `boundary_revision_eligibility_at`): `effectiveAvailableAt` is the inclusive UTC selection instant. When explicit `observedAt` is later than claimed `knownFrom`, observation time governs unless a trusted, persisted publication proof independently verifies earlier publication of the exact content. Otherwise `effectiveAvailableAt = observedAt`. Documented availability remains `knownFrom`; ingestion time remains `recordedAt`; none are conflated.
- Existing retained revision payloads (`observedAt`, `observedAtExplicit`, optional proof) are reclassified on read; no rewriting of stored rows is required. Legacy payloads with no `observedAt` keep documented `knownFrom` behavior but explicitly report `observationMissing=true` and `OBSERVATION_MISSING_USES_DOCUMENTED_AVAILABILITY`; an explicit observation earlier than documented availability is not a backdate.
- Canonical resolver `boundary_revision_for_cutoff` evaluates eligibility by `effectiveAvailableAt <= cutoff` (parsed UTC, inclusive, offset-safe), orders by effective availability desc / ingestion desc / revision id desc, skips ineligible newer editions and returns the older eligible edition with explicit `selection.skippedIneligibleRevisions`. `boundaries_for_cutoff`, `resolved_schedule_games`, `resolve_game`, `schedule_state` and weekly/Lock-In consumers inherit the selection.
- Scope inference helpers: `boundary_seasons_for_cutoff` and `boundary_revision_availability_inventory`; `replay_origin._boundary_at_origin` uses eligible seasons only, so an ineligible latest season edition neither leaks nor makes an otherwise single eligible season ambiguous.
- Independent earlier-publication seam: optional `publication_verifier` callable/object with `.verify(record)` on `import_boundaries` / `import_boundary_payload`; content digest `boundary_content_digest` binds proof to league/season/source/sourceVersion/normalized boundaries. Malformed, contradictory, fixture-only, blocked, digest-mismatched, future-published, or failing verifier results reject the import with `ValueError` before any write. A verifier refusal is stored as `refused` and conservatively uses observation time. Self-asserted proof fields in caller JSON are ignored and do not grant earlier availability. Optional `recorded_at` exposes ingestion time separately on library imports.
- Provenance and cache identity: new additive fields are exposed by boundary details, `schedule_state`, `resolve_game`, `resolved_schedule_games`, `replay_origin` schedule metadata/evidence, `ml_features` schedule input provenance, `service` refresh schedule/status provenance, and `calibration_origin` case provenance. `replay_origin._calendar_revision_token` hashes the availability contract version plus revision inventory (effective availability/basis/reason/observed/known/ingested), and the `schedule_at` cache key includes the contract version and token; frozen results retain selected revision provenance.
- Existing unrelated behaviour and schema preserved: no migration/table/column changes; explicit `schedule_fixture_for_snapshot` boundary-ID handling was intentionally left to D25b (which reuses the exported `boundary_revision_eligibility_at` helper); normal refresh read-only/lookup semantics unchanged.

## 2. Changed files

| Path | Change |
| --- | --- |
| `fantasy_projections/schedule.py` | Added observed-availability contract constants, content digest, publication-verifier validation/normalization, `_boundary_availability`, eligibility/season/inventory helpers; `_store_boundary_revision` accepts `publication_verifier` and stores optional proof; `import_boundaries`/`import_boundary_payload` accept `publication_verifier` and `recorded_at`; `boundary_revision_for_cutoff` selects by effective availability and reports skipped ineligible revisions; details/`schedule_state`/`resolve_game`/`resolved_schedule_games` expose additive availability provenance. |
| `fantasy_projections/replay_origin.py` | `_boundary_at_origin` uses `boundary_seasons_for_cutoff` for scope inference and carries effective-availability/selection fields; `_calendar_revision_token` hashes availability contract + inventory; `schedule_at` cache key includes boundary availability contract; `_apply_boundary_metadata` and schedule evidence source propagate additive fields. |
| `fantasy_projections/ml_features.py` | Additive boundary availability fields in schedule origin metadata, `_schedule_input_entry` revision payload/extra, and canonical input provenance passthrough (only emitted when a boundary revision exists, preserving B03b fixture hashes for boundary-free schedule inputs). |
| `fantasy_projections/service.py` | Additive effective-availability/ingestion/observed provenance fields on refresh `source_status["schedule"]` and `refresh_schedule`; no refresh logic change. |
| `fantasy_projections/calibration_origin.py` | Additive boundary availability fields preserved in calibration case schedule provenance. |
| `fantasy_projections/test_d03_observed_boundary_availability.py` | New 9-test focused synthetic regression module (reproduction, retained/legacy revisions, missing observation, exact UTC offsets, post-cutoff correction, verifier accept/refuse/reject, self-asserted proof, mixed scope inference, cache/feature provenance, weekly history one-game week/postponement, Lock-In default resolver). |

## 3. Implementation contract

- **Contract versions:** `BOUNDARY_AVAILABILITY_CONTRACT_VERSION = "d03-boundary-availability-1"`; `BOUNDARY_PUBLICATION_VERIFICATION_CONTRACT_VERSION = "d03-boundary-publication-verification-1"`; content digest contract `"d03-boundary-content-1"` via `boundary_content_digest(...)`.
- **Boundary revision fields (additive):** `knownFrom` = documented/claimed availability (unchanged stored meaning); `observedAt` / `observedAtExplicit` = source observation time and whether explicitly supplied; `observationMissing` = true for legacy/missing observation fallback; `recordedAt` = ingestion time; `effectiveAvailableAt` = canonical inclusive UTC availability used for all point-in-time selection; `availabilityBasis` ∈ `documented_availability`, `observed_availability`, `verified_earlier_publication`, `ingestion_time_fallback`; `availabilityReason` codes include `SUPPLIED_BACKDATE_USES_OBSERVATION_TIME`, `EARLIER_PUBLICATION_NOT_INDEPENDENTLY_VERIFIED_USES_OBSERVATION_TIME`, invalid-proof reason + `_USES_OBSERVATION_TIME`, `OBSERVATION_MISSING_USES_DOCUMENTED_AVAILABILITY`, `INVALID_OBSERVED_AT_USES_RECORDED_AT`; `availabilityBackdatedClaim` (unverified supplied backdate), `earlierPublicationVerified`, `publicationVerificationStatus` (`missing`/`refused`/`invalid`/`independently_verified`), `publicationVerification` (optional normalized proof), `availabilityContractVersion`.
- **Selection:** eligible iff `effectiveAvailableAt <= cutoff` after timezone-qualified UTC parsing (inclusive; offsets normalized). Tie order: effective availability desc, `recordedAt` desc, revision id desc. Ineligible newer editions are listed in `selection.skippedIneligibleRevisions`; no eligible revision returns `None`/empty boundaries so callers keep existing explicit missing/provisional reasons. A boundary row also carries `observedAt`/`effectiveAvailableAt`/`availabilityBasis`/`availabilityReason`.
- **Import contract:** `import_boundaries(..., observed_at=None, recorded_at=None, publication_verifier=None)` and `import_boundary_payload(..., publication_verifier=None, recorded_at=None)`. `publication_verifier` may be a callable or expose `.verify`; it receives `{kind, leagueId, season, source, sourceVersion, knownFrom, observedAt, observedAtExplicit, contentDigest, boundaries}`. Required disposition keys: `structurallyValid`, `independentVerified`, `sourceRecordId`, `artifactDigest`, `publishedAt`, `observedAt`, `verifiedAt`, `method`, `blockers`, `fixtureOnly` (`captureId`/`verifierVersion` optional). A disposition grants earlier publication only if `independentVerified=true`, `structurallyValid=true`, no blockers, `fixtureOnly=false`, nonempty `sourceRecordId`/`method`, parseable timestamps, `publishedAt <= knownFrom`, `publishedAt <= observedAt`, and `artifactDigest == contentDigest`; otherwise contradictory claims raise `ValueError` and write nothing. Verifier refusal (`independentVerified=false`) is accepted only as non-authoritative `refused` proof using observation-time availability. Verifier exceptions/non-callables/missing keys reject the import. Caller-payload `publicationVerification` is never trusted.
- **Feature/cache provenance fields (additive):** `boundaryObservedAtExplicit`, `boundaryObservationMissing`, `boundaryRecordedAt`, `boundaryEffectiveAvailableAt`, `boundaryAvailabilityBasis`, `boundaryAvailabilityReason`, `boundaryAvailabilityBackdatedClaim`, `boundaryEarlierPublicationVerified`, `boundaryPublicationVerificationStatus`, `boundaryAvailabilityContractVersion`, plus `boundarySelection` where boundary selection metadata exists; `resolve_game` uses `boundaryRevision*` prefixed equivalents.
- **No schema/migration changes:** existing `schedule_revisions` and `matchup_week_boundaries` tables reused; only optional payload JSON proof field is added when a trusted verifier is supplied. Old snapshots/revisions remain readable; absence of new fields maps to explicit legacy/missing labels.

## 4. Verification commands and results

All commands run from the track root with pinned Python `fantasy_projections/.venv/bin/python` and `OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 NUMEXPR_NUM_THREADS=2 PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=.`.

- Static: `python -m py_compile fantasy_projections/*.py` → `PY_COMPILE_ALL_OK`.
- New focused regression: `python -m unittest fantasy_projections.test_d03_observed_boundary_availability -v` → **9 tests, 9 pass** (`OK`).
- New regression plus ML features: `python -m unittest fantasy_projections.test_d03_observed_boundary_availability fantasy_projections.test_ml_features` → **31 tests, 31 pass** (`OK`).
- Scope/calendar/history/origin batch: `python -m unittest fantasy_projections.test_c24_league_season_scope fantasy_projections.test_history_window fantasy_projections.test_c10b_origin_context fantasy_projections.test_origin_feature_audit fantasy_projections.test_ml_origin_universe` → **60 tests, 59 pass, 1 existing skip** (`OK (skipped=1)`; skip is `RealHistoryWindowTest` because restored baseline DB is not in the isolated track). Includes B03b fixture hash/schema checks — no fixture hash updates were needed.
- Schedule/resolver/ML/replay batch: `python -m unittest fantasy_projections.test_replay_origin fantasy_projections.test_form fantasy_projections.test_projections fantasy_projections.test_c16a_form_weekly_replay` → **230 tests, 230 pass** (`OK`).
- Weekly/game-set/replay batch: `python -m unittest fantasy_projections.test_replay_origin_a03b fantasy_projections.test_game_set_coverage fantasy_projections.test_exact_weekly_probability fantasy_projections.test_c04_weekly_gate_binding` → **71 tests, 69 pass, 2 errors**; both errors are environment/track-layout only: `test_openapi_and_docs_document_game_set_coverage_additively` and `test_openapi_and_docs_record_path_version_and_convention` try to read `README.md` at the track root, which the frozen baseline copy does not contain (`FileNotFoundError`). No product assertion failed.
- Patch verification: generated with shared `make_patch.py` (6 changed files), `git apply --check` on a fresh baseline copy under `/tmp/opencode/d03-applycheck` printed nothing and exited 0, `git apply` then `diff -r` against the track matched exactly (`DIFF_MATCH_OK`).
- Patch SHA-256: `504b2accc1cbc7ee2a8b69cb2a8ba06f61a2cd262177533fcc3a8aabeaa943ce` (`implementation/goal-corrective-d03-patch-20261226-024356.diff`).
- Main DB, backup and baseline copy were read-only/untouched; temporary probe/applycheck files were under `/tmp/opencode/d03-*` and removed.

## 5. Regression coverage

Mapped to the D03 checklist:

- **Reported defect / supplied backdate:** synthetic reproduction with original eligible Nov 1 and correction claimed Nov 10 / first observed Dec 10; Dec 5 returns original and lists skipped ineligible correction, Dec 11 returns correction with `observed_availability`/`SUPPLIED_BACKDATE_USES_OBSERVATION_TIME`. Both `schedule.boundary_revision_for_cutoff`/`boundaries_for_cutoff` and `replay_origin._boundary_at_origin`/`schedule_at` agree before/after.
- **Existing retained revisions and scope inference:** direct SQL pre-fix payloads are reclassified on read (latest backdated skipped before observation, older eligible selected); missing/legacy observation retains documented availability with explicit reason/flags; observation earlier than documented availability is not labelled a backdate; mixed leagues/seasons never cross scope; ineligible latest season is skipped in season inference while multiple eligible seasons stay explicitly ambiguous; a league with only an ineligible revision yields no inferred season/boundary and keeps the explicit missing-boundary reason.
- **Post-cutoff correction and exact UTC cutoff:** positive/negative offset aliases of the exact inclusive observation instant select the correction; one microsecond/second before selects the previous edition; a later post-cutoff correction only appears at its own effective instant.
- **Genuine earlier publication vs supplied backdate:** trusted `publication_verifier` positive control persists content-bound proof and makes the revision eligible at claimed `knownFrom`; verified proof is re-read from storage; verifier refusal is non-authoritative observation-time availability; contradictory/malformed/fixture-only/blocked/digest-mismatched/after-availability/after-observation/failing verifier results reject with no revision/boundary writes; self-asserted JSON proof is ignored.
- **Ingestion time separation:** `recordedAt` ingestion timestamp remains distinct from `observedAt`, `knownFrom` and `effectiveAvailableAt`; evidence displays ingestion time separately from documented availability.
- **Cache/feature provenance identity:** boundary revision inventory including effective availability/basis/reason and contract version is included in `_calendar_revision_token` and `schedule_at` cache key; frozen `schedule_at`/evidence provenance carries selected revision and effective availability; `_schedule_input_entry` and `_canonicalize_input_entry` preserve the additive fields.
- **Weekly history and Lock-In entry points:** corrected boundary moves games across week membership (including a postponed/rescheduled game's verified actual tipoff and a verified one-game week), changing `service.player_history`/`player_view` week counts and weekly highs; `lock_in.finalize` default resolver changes the game's `actualWeek`, boundary revision and `weekAssignmentChanged` only after the correction is observed, both for a normal game and a postponed/rescheduled game.
- **Missing/provisional reasons:** absent eligible boundary returns no fabricated boundaries and keeps the existing explicit `NO_MATCHUP_BOUNDARY_REVISION_FOR_REQUESTED_SCOPE`/provisional metadata.

## 6. Limitations, handoff and merge instructions

- **Dependencies and shared-file collisions (coordinator merge order per roadmap):**
  - **D03 → D25b:** D25b owns `schedule_fixture_for_snapshot` explicit `boundary_revision_id` cutoff enforcement and its history/Lock-In callers. D03 deliberately left that explicit branch unchanged; D25b must call `schedule.boundary_revision_eligibility_at(revision, timestamp)` (or compare `effectiveAvailableAt <= cutoff`) and return explicit invalid/fallback provenance. D03's `boundary_revision_for_cutoff`/`boundaries_for_cutoff`/details/selection fields are the canonical contract.
  - **D03 ↔ D25a/D27/D28 (shared `schedule.py`):** D03 adds helper block after `latest_schedule_revision`, changes `_store_boundary_revision`/boundary imports/resolver/details/`schedule_state`, and adds additive fields in `resolve_game`/`resolved_schedule_games`. D25a owns NBA `store_schedule_revision`/NBA selection (untouched); D27 owns `resolve_game` alias/season/verification semantics (only additive boundary fields/provenance added); D28 owns compound import transaction atomicity (D03 keeps individual imports backward compatible; ensure D28's transaction wrapper passes optional `publication_verifier`/`recorded_at` through if supported). Merge function-level hunks: preserve D03's availability helpers and boundary selection, then reapply D25/D27/D28 edits around them.
  - **D03 ↔ D02 (`ml_features.py`), D01b/D34b/D36 (`service.py`), D01a (`calibration_origin.py`), D01b/D02/D07/D12 (`replay_origin.py`):** D03's edits are additive provenance fields and the boundary resolver/cache token; merge D03 before/alongside D02 and D01a per roadmap, preserve D02 canonical passthrough and D01b refresh/serving orchestration. Note the conditional `boundary_available` emission in `_schedule_input_entry` is required to keep B03b fixture hashes unchanged when no boundary revision exists.
- **Checks the coordinator must rerun after merging:** D03's `test_d03_observed_boundary_availability`; `test_c24_league_season_scope`, `test_history_window`, `test_c10b_origin_context`, `test_ml_origin_universe`, `test_projections`, `test_replay_origin`, `test_form`; D25b's future-explicit-boundary tests; D28 atomic import tests; D04a–c/one-game-rescheduled weekly checks on the merged tree; full suite (package-qualified module names). Recheck any other assignment that queries `matchup_week_boundaries` directly instead of `schedule.boundary_revision_for_cutoff`: it must use `effectiveAvailableAt` or the exported helpers, not raw `known_from`.
- **Real evidence limitation:** all coverage is synthetic contract-only using temporary SQLite databases; no real authoritative 2025/2026/Sleeper calendar boundary revisions were acquired, imported or validated against a real provider artifact. Main DB was not refreshed or modified. Existing legacy revisions with no explicit observation continue to use documented `knownFrom` for backward compatibility (now explicitly labelled `observationMissing`); a production correction importer must supply explicit `observed_at` (and a trusted `publication_verifier` if earlier publication should count). CLI `import-boundaries --observed-at` remains conservative and has no pluggable verifier flag; programmatic import exposes the verified-publication seam for integration.
- **Track environment limitation:** two unrelated documentation-assertion tests in `test_game_set_coverage`/`test_exact_weekly_probability` fail only because the isolated frozen baseline copy lacks a root `README.md`; baseline exhibits the same missing-file condition.
- **Portable reproduction command (from an integrated tree with pinned Python):**
  ```bash
  OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 NUMEXPR_NUM_THREADS=2 \
  PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=. \
  fantasy_projections/.venv/bin/python - <<'PY'
  import tempfile, sqlite3
  from pathlib import Path
  from fantasy_projections import schedule, replay_origin
  tmp = Path(tempfile.mkdtemp(prefix="d03-repro-"))
  db = sqlite3.connect(tmp / "probe.sqlite3")
  schedule.migrate(db)
  schedule.import_boundaries(db, league="1", season="2026",
      boundaries=[{"week": 8, "startAt": "2026-12-07T00:00:00Z",
                   "endAt": "2026-12-08T00:00:00Z"}],
      known_from="2026-11-01T00:00:00Z", observed_at="2026-11-01T00:00:00Z",
      source="sleeper_matchup_calendar", verified=True,
      revision_id="bnd-original")
  schedule.import_boundaries(db, league="1", season="2026",
      boundaries=[{"week": 8, "startAt": "2026-12-07T00:00:00Z",
                   "endAt": "2026-12-09T00:00:00Z"}],
      known_from="2026-11-10T00:00:00Z", observed_at="2026-12-10T00:00:00Z",
      source="sleeper_matchup_calendar", verified=True,
      revision_id="bnd-correction")
  for cutoff in ("2026-12-05T00:00:00Z", "2026-12-11T00:00:00Z"):
      rev = schedule.boundary_revision_for_cutoff(
          db, league="1", season="2026", cutoff=cutoff)
      origin = replay_origin.EvidenceIndex(db)._boundary_at_origin(
          cutoff, "1", "2026")
      print(cutoff, rev["revisionId"], origin["revisionId"],
            rev["boundaries"][0]["endAt"])
  db.close()
  PY
  ```
  Expected: `2026-12-05... bnd-original bnd-original 2026-12-08T00:00:00+00:00` and `2026-12-11... bnd-correction bnd-correction 2026-12-09T00:00:00+00:00`. On the unmodified baseline the Dec 5 line returned `bnd-correction` for both.

Only this report and the patch were written in main `implementation/`; no main source, plan, DB, backup, frozen baseline or other-track edits were made.
