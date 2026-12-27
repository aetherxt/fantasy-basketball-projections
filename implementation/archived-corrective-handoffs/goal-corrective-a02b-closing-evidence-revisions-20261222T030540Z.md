# A02b — Closing evidence revisions, extractor validation and replay arms

- **Assignment:** Corrective goal A02b — closing evidence revision/backfill, closing extractor validation, official reconciliation examples and replay arms for independent review.
- **Brief:** `plan/corrective-audit/quarter-and-closing-evidence.md` (row A02b).
- **Track:** `/home/aether/Documents/fantasy/fantasy-projections/fantasy_projections/subagent_work/fantasy-projections-track-goal-corrective-a02b-20261221-022627`
- **Frozen baseline:** `/home/aether/Documents/fantasy/fantasy-projections/fantasy_projections/subagent_work/fantasy-projections-baseline-goal-corrective-20261221-022627`
- **Baseline DB SHA-256 / size:** `28b9d07a1a2c5fe6a1c858c5ba2374b116fd650cbea5a48286b108bc3926a1c7` / `77,225,984` bytes (verified unchanged after all work and cleanup).
- **Report UTC:** `2026-12-22T03:05:40Z`
- **Unified patch:** `implementation/goal-corrective-a02b-patch-20261222T030540Z.diff`
  - SHA-256 `2c26387d5bbaa43465c9b14c9376e62973db90a49b5e44559625f7ef286e5d97`, 8,859 lines, 10 files changed (+8,471 / -51).
  - Contains only the A02b owned slice against the frozen baseline (no `implementation/` reports, data, caches, DB copies or raw archive/PDF files).
- **Dependencies:** A13a revision-store/UTC/as-of contract and A02a period/archive writer seam. A13b feature-revisions handoff was not present in the track/shared handoff at implementation time; an additive closing persistence seam (`closing_revisions.PERSISTENCE_HOOK`) is documented below for A13b/A01/A02a.

All DB writes/tests/migrations/imports ran on temporary copies under `/tmp/opencode/a02b-*`; baseline, main, plan, shared files and other tracks were not written. Temporary DBs, archive/gamebook downloads, logs and probe scripts were cleaned after extracting the recorded evidence below. No raw play-by-play was retained. Defaults, scoring, constraints, activation status, refresh-on-request and pruning-off-by-default were not changed; no candidate was activated.

---

## 1. Outcome and scope delivered

1. **Append-only closing-evidence revisions** (`closing_revisions.py`, new):
   - Compatibility current table `closing_evidence` retains its existing 11-column schema and current-row semantics for old readers/tests.
   - Additive sidecar tables: `closing_evidence_meta`, `closing_evidence_revisions`, `closing_evidence_coverage`, `closing_evidence_conflicts`, `closing_evidence_rejections`, `closing_evidence_migrations`.
   - Canonical aware-UTC `known_from`/`known_until` intervals and `available_from`/`observed_at`, semantic body digest, deterministic `revision_id` (`rev-…`) and `source_revision` (`src-…`), source, observation-vs-retrospective-proxy classification (`observed`, `observed_archive_import`, `retrospective_proxy`), availability assumption, denominator, quality/reconciliation provenance, verified/backdated/legacy flags.
   - Writer rules: batch validation/dedupe before any mutation; exact duplicates are idempotent no-ops preserving original observation timestamps; forward corrections close prior current bytes into `closing_evidence_revisions` without rewriting prior bytes; differing bodies at the same canonical timestamp reject explicitly (`ClosingEvidenceConflictError`) with persisted conflict audit; unverified backdated imports reject (`ClosingEvidenceBackdatedError`) or can be explicitly labelled/skipped (`label_unverified_backdated=True`) with rejection audit; verified backdated vintages split predecessor intervals and insert historical versions without replacing a newer current row; `dry_run` writes nothing.
   - As-of resolver/readers: `ClosingEvidenceResolver`, `resolve_closing_evidence`, `closing_evidence_at`, `closing_evidence_history`, `closing_evidence_coverage`, `closing_evidence_report`. Half-open interval `[known_from, known_until)`; legacy blank `known_from` preserved as earliest vintage; statuses `available`, `future_unknown`, `missing`.
2. **Closing extractor validation** (`closing.py`):
   - Compact per-period shot totals and last-score-by-period are tracked in `ClosingAccumulator` solely for reconciliation summaries (no raw PBP retained).
   - `reconcile_box` now reconciles each player's event shot groups to final box totals and per-period box cells; a mismatch rejects only that player group (`quarter_shot_totals_mismatch`), preserving verified teammates, final box totals and prior revisions. Existing game-level event/box/period/overtime validation remains.
   - Evidence adds `evidenceVersion=closing-evidence-1`, `denominator`, `quality`, `coverage`, `reconciliation` (periods seen, overtime periods, compact period scoring, final/box scores, box players, shot players, stint-reconciled players) and explicit `observationType`/`availabilityAssumption`. `coverage_summary` adds `observedZeroMinuteRows` and `missingCoverageGames` so observed zero production is distinct from missing coverage/incomplete games.
3. **Revisioned archive/current writes and targeted backfill** (`service.py`, `__main__.py`):
   - `connect()` runs idempotent migration `a02b_closing_evidence_v1` (ledger version 1) after base schema creation; legacy rows are seeded into metadata/coverage with canonical known-from and preserved bytes.
   - `_save_closing_evidence` delegates to the revision writer; archive imports now store revisioned closing evidence with provenance and preserve unchanged timestamps on repeat imports.
   - `service.closing_evidence_at` read-only cutoff helper; `closing_audit` adds additive `evidenceRevisions`, `evidenceVersion`, `asOf` and optional `as_of` cutoff; existing output keys preserved.
   - `service.backfill_closing_evidence` + CLI `closing-backfill`: targeted closing-only repair on existing appearance rows (preserves period/quarter/trade/team/starter/box fields, appends revision through shared appearance writer, updates closing evidence revisions, leaves archive metadata untouched, supports `--dry-run`, `--replace-closing`, `--verified-backdated`, `--label-unverified-backdated`, source/observation/availability flags).
   - CLI `closing-evidence-at`; HTTP `GET /api/v1/leagues/{leagueId}/closing?asOf=…`; existing `closing-audit` CLI retained.
4. **Official reconciliation examples and validator** (`closing_validation.py`, `fixtures/a02b/`):
   - Compact fixture for 4 real games (representative closing `0022600208`, 2-OT close `0022500001`, 1-OT lopsided `0022501147`, close+OT `0022600283`) with official gamebook PDF URLs/SHA-256, final/Q4 box aggregates, period scoring, window-start/end scores and extractor summary. No raw PBP retained.
   - `reconcile_official_example` checks final box, Q4 box minutes/attempts/makes, closing features against Q4, official window-start score/margin, overtime periods, official closing-window team points (PBP score delta) and per-team 25-minute closing stint sums; `reconcile_fixture_examples` checks fixture internal consistency.
5. **Replay arms for independent review** (`role_validation.py`):
   - Existing four arms retained: `currentModel`, `fastRole` (role-only), `closingScenarios` (closing-only), `fastRoleAndClosing` (combined).
   - Adds `armApplicationCoverage` per arm (`cases`, `roleApplied`, `closingApplied`, `changedProjectionCases`), explicit `retrospectiveReconstruction` / `strictPointInTime` / `observationOrigin` / `availabilityAssumption` fields and optional `observation_origin` / CLI `--observation-origin`.
   - A retrospective observation-origin replay still caps history strictly before each target date, but is clearly labelled not strict point-in-time and its release gate is forced `passed=False`, `promotionEligible=False`, `promotedCandidate=None`, `decision=KEEP_DEFAULT_MODEL` even when descriptive metrics improve. Strict replay behavior and prior gate are unchanged.

---

## 2. Schema, migration, API and changed files

### 2.1 Database schema addition (no ALTER of existing tables)

```sql
closing_evidence_meta(
  game, feature_version, known_from, known_until, date, season, status, reason,
  branch, available_from, observed_at, body_sha256, revision_id, source,
  source_revision, observation_type, availability_assumption, verified,
  backdated, legacy_blank, denominator, quality, recorded_at,
  PRIMARY KEY(game, feature_version, known_from)) WITHOUT ROWID;

closing_evidence_revisions(
  game, feature_version, date, season, status, reason, branch,
  available_from, observed_at, source, body, known_from, known_until,
  source_revision, observation_type, availability_assumption, revision_id,
  body_sha256, verified, backdated, legacy_blank, denominator, quality,
  PRIMARY KEY(game, feature_version, known_from)) WITHOUT ROWID;
+ date/status indexes

closing_evidence_coverage(game, feature_version, first_known_from,
  PRIMARY KEY(game, feature_version)) WITHOUT ROWID;

closing_evidence_conflicts(id PK, game, feature_version, known_from,
  existing_sha256, incoming_sha256, existing_body, incoming_body,
  existing_source, incoming_source, resolution, detail, recorded_at);

closing_evidence_rejections(id PK, game, feature_version, known_from,
  current_known_from, incoming_sha256, incoming_body, source,
  observation_type, reason, detail, recorded_at);

closing_evidence_migrations(version PK, name, applied_at, details);
```

`closing_evidence` retains its original 11-column schema/primary key `(game, feature_version)` as a latest-current compatibility table; all versions are either the current row or immutable `closing_evidence_revisions` rows with metadata intervals. Migration is idempotent (second open is a no-op; ledger has one row; existing rows/bytes preserved).

### 2.2 Changed files (track and patch)

| File | SHA-256 | Size | Change |
| --- | --- | ---: | --- |
| `fantasy_projections/closing.py` | `4dadde97a5b5d97a7e0056964e47e65371319885d832027574a5f03ff37783df` | 55,749 | Per-period/group reconciliation, compact evidence provenance/denominator/quality/coverage/reconciliation, zero-vs-missing summary. |
| `fantasy_projections/closing_revisions.py` (new) | `728c3d99e255cd29f35d6bb64ae9d0a16826746f697f0dc05344819327e0ec31` | 93,728 | Append-only closing revision store, canonical UTC keys/provenance, conflict/rejection audit, verified backdating, as-of resolver/readers, idempotent migration, `PERSISTENCE_HOOK`. |
| `fantasy_projections/closing_validation.py` (new) | `3cc9dc49c4f8ce1410e5eaaf5609fc76720256b9db3ad907c4ac8d62247c74bf` | 14,000 | Official-gamebook reconciliation helpers and fixture validation. |
| `fantasy_projections/service.py` | `c97284330bff8d6248ec3db7ba4d585a1d72b552b572e8e110dca550b642d60f` | 106,167 | `connect()` migration, revisioned `_save_closing_evidence`, `closing_evidence_at`, `backfill_closing_evidence`, additive `closing_audit` as-of/revisions. |
| `fantasy_projections/__main__.py` | `0e650ac716d593ebb7f6b8770902c4bb1c172723f1f5061163269139f17c5bf3` | 61,759 | CLI `closing-backfill`, `closing-evidence-at`, HTTP `?asOf=`. |
| `fantasy_projections/role_validation.py` | `a8cacb9e91438663af87c9b45fca97e28bf98f38f97697d3f602564069cd0c88` | 27,373 | Arm application coverage, observation-origin retrospective reconstruction flag/gate guard, CLI `--observation-origin`. |
| `fantasy_projections/test_closing_evidence.py` (new) | `a2e063fd09df0ed4e6f53d00612293686d7b3c04dfc1f7d9dfd74fae34e6ed65` | 53,511 | 8 acceptance tests (see §5). |
| `fantasy_projections/fixtures/a02b/README.md` | `62fd4bbd8602de8f35a373a716b934f7ff132037e946d3f1c8b7631d677fd189` | 1,561 | Fixture documentation. |
| `fantasy_projections/fixtures/a02b/SHA256SUMS` | `8fbdf875f1d42f0690487acc6a6a0ec567fed49810f12d805c13e2299f04206d` | 104 | Fixture checksum. |
| `fantasy_projections/fixtures/a02b/official_reconciliation_examples.json` | `d49e8171a742eb93c113b568276ac3185eab5744067665dfdca5ecf8c66dec9f` | 100,037 | 4 compact official gamebook reconciliation examples (no raw PBP). |

Public API/seam: `closing_revisions.save_closing_evidence`, `ClosingEvidenceResolver`, `resolve_closing_evidence`, `closing_evidence_at`, `closing_evidence_history`, `closing_evidence_coverage`, `closing_evidence_report`, `migrate`, `record_exception_audit`, errors `ClosingEvidenceConflictError`/`ClosingEvidenceBackdatedError`; service helpers `closing_evidence_at`, `backfill_closing_evidence`, `closing_audit(..., as_of=...)`; `PERSISTENCE_HOOK` exposes the A13b/A01 handoff seam with `contractVersion=closing-evidence-revisions-1`, `evidenceVersion=closing-evidence-1`, `storeVersion=1`.

---

## 3. Reproduction: before/after, archive/backfill and normal refresh path

### 3.1 Baseline reproduction (read-only baseline DB, immutable URI)

| Measure | Baseline result |
| --- | ---: |
| `closing_evidence` rows | 0 |
| Current `appearances` rows with usable `closing` | 0 of 42,546 |
| `appearance_revisions` rows with usable `closing` | 0 of 70,010 |
| Inputs `archive:2026` / `archive:2027` | no `closingRows`/`closingVersion`/closingCoverage; through `2026-04-12` / `2026-12-15` |
| Snapshots | 10; latest `2026-12-17T10:27:02+00:00`, model `quarter-role-closing-5` |
| Latest snapshot closing output / applied | 0 / 0 of 2,655; `CLOSING_HISTORY_UNAVAILABLE: 2,655` |
| Closing store shape | single mutable row per `(game, feature_version)`; no revision/as-of axis |

### 3.2 Restored-copy targeted closing backfill (`backfill_closing_evidence`)

Archive snapshot downloaded `2026-12-22T02:46Z` (hashes in §8), restored baseline DB copy `/tmp/opencode/a02b-real/backfill.sqlite3`, observed timestamp `2026-12-22T03:00:00+00:00`:

```bash
$PY - <<'PY'
from datetime import datetime, timezone
from pathlib import Path
from fantasy_projections import service
db = service.connect('/tmp/opencode/a02b-real/backfill.sqlite3')
report = service.backfill_closing_evidence(
    db, seasons=(2026, 2027), archive_dir=Path('/tmp/opencode/a02b-archive'),
    now=datetime(2026, 12, 22, 3, 0, tzinfo=timezone.utc))
audit = service.closing_audit(db)
PY
```

Result (15.1s):

- Totals: `archiveRows 43,615`, `playedRows 35,980`, `matchedRows 35,084`, `wouldPatchRows 34,922`, `patchedRows 34,922`, `unchangedRows 0`, `skippedMissingExisting 896` (new dates not in restored DB), `skippedBoxLineMismatch 4`, `skippedNoClosing 158`, `closingEvidenceRows 1,654`, `closingEvidenceInserted 1,654`, `closingEvidenceRejected/Conflicts 0`.
- Per season: 2026 matched 26,649, patched 26,648, skippedNoClosing 1, evidence rows 1,230; 2027 matched 8,435, patched 8,274, skippedMissingExisting 896, skippedBoxLineMismatch 4, skippedNoClosing 157, evidence rows 424.
- Closing evidence: 1,654 current rows (`reconciled 1,648`, `rejected 6`); close 682, lopsided 966, overtime games 70, zero-minute players 11,788; date range `2025-10-21..2026-12-20`; rejection reasons `quarter_shot_totals_mismatch 14`, `rotation_not_box_reconciled 134`, `stint_duration_mismatch 12`; game reasons `event_not_box_reconciled 6`, `event_box_score_mismatch 1`.
- Appearance closing coverage: `closingRows 34,922`, `closingGames 1,606`, `stale 0`, `unreconciled 0`, overtime rows 1,392, zero-minute closing rows 11,491.
- Tables after backfill: `appearances 42,546`, `appearance_revisions 104,932`, `closing_evidence 1,654`, `closing_evidence_meta 1,654`, `closing_evidence_revisions 0` (no superseded version yet on first observation).
- Exact as-of boundary: `closing_evidence_at(as_of=2026-12-22T02:59:59Z) -> 0`; at `2026-12-22T03:00:00Z -> 1,654 available`. `replay_origin.EvidenceIndex` at `02:59:59Z` selects 42,546 rows with 0 closing features (old bodies); at `03:00:00Z` selects 42,546 rows with 34,922 usable closing features, preserving the earlier as-of view.

### 3.3 Normal requested refresh path (restored baseline copy, existing service path)

`service.refresh(..., offline=True, archive_dir=/tmp/opencode/a02b-archive, now=2026-12-21T18:30:00+00:00)` on a fresh restored baseline copy completed in 526.6s (archive snapshot then available: 2026/2027 player logs hashes `df9cd2…`/`5a1e1f…`, 2027 events `963102…`; current updated archive snapshot hashes are in §8):

- Snapshot issued `2026-12-21T18:30:00+00:00`, `dataThrough 2026-12-20`, model `quarter-role-closing-6`, state `partial`; snapshots 10 → 11; forecast rows 3,401; closing output rows 3,189 with `available=true` and `appliedToProjection=true`; 182 rows `CLOSING_HISTORY_UNAVAILABLE`; reason codes `CLOSING_SCENARIOS_APPLIED: 3,189`, `CLOSING_HISTORY_UNAVAILABLE: 182`.
- Archive metadata: 2026 `rows 32,167, closingRows 26,648`, 2027 `rows 11,448, closingRows 9,174` (snapshot-specific), `closingArchiveComplete=true`, full `closingCoverage` + `availableFrom`.
- Current rows 43,615, played 35,980, closingRows 35,822, closingGames 1,648; `closing_evidence 1,654`, `closingEvidence_revisions 0`; appearance revisions 105,047.
- Repeating the identical requested refresh at the same `now` was idempotent for closing evidence (1,654 rows, 0 closing evidence revisions) and did not add a snapshot (11 → 11). Note: baseline `_refresh` still uses its legacy snapshot `INSERT OR REPLACE`; A13a supplies immutable publication identity/atomic refresh in integration.

### 3.4 A02a+A13a integration check (real archive, restored copy)

Applied A02a patch, then A13a with conflict resolution in a temporary integration tree, then this A02b patch with `git apply --3way`; ran `service._import_archive(db, (2026,2027), now=2026-12-22T03:00:00+00:00, archive_dir=..., offline=False, same_day_finals=set())` on a restored baseline copy (connect 10.3s incl. A13a migration; import 219.3s):

- States: 2026 `ok`, rows 32,167, quarterRows 26,648, periodCountRows 26,649, closingRows 26,648, `closing-features-3` + `quarter-period-1`; 2027 `ok`, rows 11,448, quarterRows 9,283, periodCountRows 9,296, closingRows 9,172.
- Closing audit: current appearances 43,615 total / 35,980 played / closingRows 35,820 / closingGames 1,648 / stale 0 / unreconciled 0; evidence 1,654 (`reconciled 1,648`, `rejected 6`), zeroMinutePlayers 11,788, overtime games 70; `closing_evidence_meta 1,654`, `closing_evidence_revisions 0` (no superseded version on first import), as-of boundary `0` before / `1,654` at `03:00:00Z`.
- Period audit (A02a): current rows 43,615, played 35,980, quarterRows 35,931, periodCountRows 35,945, evidenceRows 35,980, OT rows 912 / 71 games; revisions 105,094 rows, 0 periodEvidence, rowsWithQuarter 104,778, rowsWithPeriodCounts 34,926; archive metadata complete.
- Sample current 2026-12-20 row has both `closing` and `periodEvidence` (plus quarter/periodCounts); old 2026-12-15 revision preserves pre-import body without closing/periodEvidence. This verifies the merged writer keeps prior bytes while new origins reach actual period/closing inputs.

**Revision-table coverage note:** baseline historical appearance rows/revisions had zero closing fields, so the 105,094 appearance revisions created from legacy bodies legitimately contain 0 closing features; closing evidence has 1,654 current/meta versions and 0 superseded revisions until a real correction occurs. Synthetic tests prove forward corrections create immutable superseded rows and old as-of views. No historical closing revision was fabricated or backdated to a game date.

---

## 4. Closing extractor validation and official reconciliation examples

Official gamebook PDFs were fetched from `statsdmz.nba.com/pdfs/...` (NBA CDN `cdn.nba.com` liveData/boxscore returned HTTP 403 in this environment). PDFs were parsed only in temporary directories and removed; no raw PBP/PDF is retained. Compact fixture: `fantasy_projections/fixtures/a02b/official_reconciliation_examples.json` (SHA-256 `d49e8171…`, check via `SHA256SUMS`).

| Game | PDF SHA-256 | Official context | Official result (current archive extractor) |
| --- | --- | --- | --- |
| `0022600208` | `2f3a155c209294aca9970c978dd41107558a5345fc5302160393279c287cf2e3` | Close, no OT (2026-11-09 DEN@HOU) | Final box 0 mismatches; Q4 box 0 mismatches; window start 96–90, margin 6, close; closing minutes 25.0/25.0 per team; closing pts 10/14 == official PBP window delta 14/10; OT `[]`. |
| `0022500001` | `ef559ec00f8b429e20cba5f1df4ad77f40a0ce25280ad4abc1c0d961dde14421` | Close, 2-OT (2025-10-21 HOU@OKC) | Final box 0; Q4 box 0; window start 87–93, margin 6; closing minutes 24.9999/25.0; closing pts 11/17 == official window delta 17/11; OT `[5,6]` separate. |
| `0022501147` | `848c5ff805fd2f3140ec9eddd279e0a346e86378224e815bafae80449981912c` | Lopsided, 1-OT (2026-04-06 POR@DEN) | Final box 0; Q4 box 0; window start 107–118, margin 11; closing minutes 25.0001/25.0; closing pts 7/18 == official window delta 18/7; OT `[5]`. |
| `0022600283` | `90bd2089a3b95100c723a6561435c816045f38897fd56f5fc1170aec5d4f56ae` | Close, 1-OT (2026-11-22 DEN@CHI) | Final box 0; Q4 box 0; window start 115–114, margin 1; closing minutes 25.0/25.0; closing pts 17/16 == official window delta 16/17; OT `[5]`. |

Current run command shape (archive downloaded 2026-12-22T02:46Z, observed cutoff `2026-12-22T03:00:00Z`):

```python
rows, _, _, evidence = sources.load_archive(paths, cutoff, set(), return_evidence=True)
example = closing_validation.load_official_examples()["examples"][i]
closing_validation.reconcile_official_example(example, game_rows, game_evidence)
# all four: {'ok': True, 'mismatches': [], ...}
```

Fixture self-check: `closing_validation.reconcile_fixture_examples()` → `{'examples': 4, 'allOk': True, ...}`.

Extractor validation branch coverage (all in `test_closing_evidence.py`): per-period box totals, strict stint minutes, closing recount <= Q4, overtime separately (OT shots kept in `quarter[4]` and excluded from Q4 closing), observed zero closing minutes vs missing events (incomplete `missing_events`, no fabricated arrays), partial overlapping stint rejects only that player while teammate zero-minute feature remains, and game-level event/box mismatch rejects closing while preserving verified quarter totals and prior evidence revisions.

---

## 5. Real replay arms evidence, reconciliation coverage and blockers

Restored baseline copy with real closing backfill at observation `2026-12-22T03:00:00Z` (`backfill.sqlite3`); replay block `2026-12-06..2026-12-15`, `max_cases=60`, `draws=32`, focus `1627750` (Jamal Murray), late-usage cohort n=85 (Murray in cohort; focus cases n=4). Commands:

```bash
# strict chronological origins (no closing feature visible before observation)
$PY - <<'PY'
from fantasy_projections import service, role_validation
db = service.connect('/tmp/opencode/a02b-real/backfill.sqlite3')
strict = role_validation.replay(db, start='2026-12-06', end='2026-12-15',
                               max_cases=60, draws=32, focus='1627750')
retro = role_validation.replay(db, start='2026-12-06', end='2026-12-15',
                               max_cases=60, draws=32, focus='1627750',
                               observation_origin='2026-12-22T03:00:00Z')
PY
# CLI equivalent: python -m fantasy_projections.role_validation --db ... \
#   --start 2026-12-06 --end 2026-12-15 --max-cases 60 --draws 32 \
#   --focus-player 1627750 [--observation-origin 2026-12-22T03:00:00Z]
```

### 5.1 Strict PIT result (actual blocker)

- 60 cases selected; `closingFeatureAppearancesInHistory=0`; `closingFitAvailable=False`; `closingAppliedCases={}`; arm coverage: `fastRole` roleApplied 60/changed 60, `closingScenarios` closingApplied 0/changed 0, `fastRoleAndClosing` roleApplied 60/closingApplied 0.
- **Blocker:** the archive is a mutable latest snapshot without dated historical vintages. All real closing evidence has actual observation `known_from=2026-12-22T03:00:00Z`; strict origins for target dates ≤2026-12-15 correctly exclude it as future-known. Identical closing/non-closing arms at those origins are *not* comparative performance evidence.

### 5.2 Labelled retrospective reconstruction arm (actual nonzero applied cases, not promotion-eligible)

- `retrospectiveReconstruction=true`, `strictPointInTime=false`, `observationOrigin=2026-12-22T03:00:00+00:00`; histories still capped strictly before each target date.
- 60 cases; closing features in history 33,782; closing fit available with 1,475 games.
- Applied/changed coverage: `currentModel` 0/60 changed by definition; `fastRole` roleApplied 60, changed 60; `closingScenarios` closingApplied 60, changed 60; `fastRoleAndClosing` roleApplied 60, closingApplied 60, changed 60.

| Arm | All n=60 CRPS | All beatBrier | Cohort n=21 CRPS | Cohort beatBrier | ΔCRPS vs current (all / cohort) | ΔbeatBrier (all / cohort) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `currentModel` | 2.83603 | 0.07734 | 2.78558 | 0.16467 | — | — |
| `fastRole` (role-only) | 2.78830 | 0.08088 | 2.77267 | 0.16699 | -0.04773 / -0.01291 | +0.00353 / +0.00233 |
| `closingScenarios` (closing-only) | 2.78042 | 0.07458 | 2.86888 | 0.15881 | -0.05561 / +0.08330 | -0.00277 / -0.00586 |
| `fastRoleAndClosing` (combined) | 2.80921 | 0.06938 | 2.75872 | 0.14328 | -0.02682 / -0.02686 | -0.00796 / -0.02139 |

- Prior strict-improvement gate fails (all improves both primary metrics for closing-only/combined, but closing-only cohort CRPS worsens +0.0833; role-only beatBrier worsens); additionally the retrospective gate wrapper sets `passed=False`, `metricGatePassed=False`, `promotionEligible=False`, `promotedCandidate=None`, `decision=KEEP_DEFAULT_MODEL`, `reason=RETROSPECTIVE_RECONSTRUCTION_NOT_ELIGIBLE_FOR_PROMOTION`, `defaultModelChangedByReplay=False`.
- Jamal Murray focus n=4: current CRPS 3.09305, closing-only 3.77776, combined 3.45336 (descriptive only, tiny sample).
- Interpretation: this bounded arm demonstrates the candidate inputs actually apply on real reconciled data with nonzero counts, but it is **not** a strict point-in-time comparative result and **cannot** support promotion; the reviewer owns substantive matched comparisons. Default model remains released and unchanged.

---

## 6. Tests, exact commands and results

Environment for all commands: pinned Python `/home/aether/Documents/fantasy/fantasy-projections/fantasy_projections/.venv/bin/python`; `OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2 NUMEXPR_NUM_THREADS=2`.

1. Syntax check (track and integration trees): `py_compile` on all changed modules plus dependency modules → `PY_COMPILE_OK`.

2. New targeted suite (track):

```bash
cd <track>
$PY -m unittest fantasy_projections.test_closing_evidence -v
# Ran 8 tests ... OK
```

   Cases: `test_official_reconciliation_fixture_examples`, `test_extractor_representative_closing_overtime_missing_zero_and_partial`, `test_revision_store_idempotency_conflict_backdating_and_asof`, `test_migration_twice_and_legacy_row_normalization`, `test_archive_import_old_snapshot_correction_asof_and_refresh_path`, `test_closing_backfill_preserves_unrelated_fields_dry_run_and_idempotence`, `test_role_validation_arms_and_retrospective_reconstruction`, `test_cli_closing_evidence_at_and_audit_asof`.

3. Combined targeted suite (track):

```bash
$PY -m unittest fantasy_projections.test_closing_evidence \
  fantasy_projections.test_form.ClosingBackfillTest \
  fantasy_projections.test_form.FormModelTest.test_closing_release_gate_requires_strict_all_and_cohort_improvement \
  fantasy_projections.test_form.FormModelTest.test_role_validation_replay_exercises_fast_role_and_closing \
  fantasy_projections.test_replay_origin fantasy_projections.test_projections.RetentionTest -v
# Ran 66 tests in 2.569s — OK
```

4. Full suite (track; explicit module list because the track path contains hyphens):

```bash
MODULES=$(ls fantasy_projections/test_*.py | sed 's#/#.#g; s#\.py$##' | tr '\n' ' ')
$PY -m unittest $MODULES
# Ran 475 tests in 43.927s — FAILED (failures=1, errors=1)
```

   Only the same two pre-existing stripped-baseline/environment failures (reproduced on baseline/A13a): `test_ml_components_real.RealComponentsIntegrationTests` missing copied Part II fitted artifacts under `implementation/artifacts/...`, and `test_form_replay...test_run_replay_short_circuits_unavailable_holdout_without_fitting` missing baseline predeclaration sidecar. All other tests pass.

5. Integration verification (temporary copy with A02a + resolved A13a + this patch via `git apply --3way`):

```bash
$PY -m unittest fantasy_projections.test_closing_evidence \
  fantasy_projections.test_periods fantasy_projections.test_revision_store
# Ran 30 tests in 0.793s — OK
# Full suite: Ran 497 tests in 44.884s — FAILED (failures=1, errors=1) (same two known environment failures only)
```

   Integration check exposed two required shared-writer merge seams (documented in §7.2): A02a savepoint + period merge must wrap A13a `revision_store.save_appearances` and preserve A13a conflict/rejection audit after rollback; closing backfill passes `merge_periods=False` to avoid re-merging period metadata.

6. Migration twice / restored DB: `test_migration_twice_and_legacy_row_normalization` seeds a raw legacy single-row `closing_evidence` table with a noncanonical `Z` timestamp; first `connect()` applies `a02b_closing_evidence_v1` seeding metadata/coverage with canonical `+00:00` while preserving body bytes; second `connect()` is a no-op (one ledger row, identical table counts/hashes). Synthetic correction/correction tests prove interval splitting and prior-byte immutability.

7. Baseline DB unchanged before/after: SHA-256 `28b9d07a1a2c5fe6a1c858c5ba2374b116fd650cbea5a48286b108bc3926a1c7`, size 77,225,984 (verified after cleanup). Fixture checksum: `cd fantasy_projections/fixtures/a02b && sha256sum -c SHA256SUMS` → OK.

---

## 7. Handoff, apply/integration instructions and limitations

### 7.1 Apply order

1. Verify patch: `sha256sum implementation/goal-corrective-a02b-patch-20261222T030540Z.diff` → `2c26387d…e5d97`.
2. On frozen baseline: `patch -p1 < ...` / `git apply --check` passes (`BASELINE_APPLY_OK`).
3. On the integrated corrective stack apply dependency order: A01a shared contract, A02a, A13a (resolving A02a↔A13a service.py merge per §7.2), then A02b with `git apply --3way <A02b patch>` (direct `git apply --check` fails only on the `closing_audit` return context changed by A02a's `"periods"` key; `--3way` merges cleanly and preserves both `periods` and A02b `evidenceRevisions`/`asOf`).
4. Re-run §6 targeted + full tests and the restored-DB commands in §3.

### 7.2 Required shared-file merge seams (coordination with A02a/A13a/A13b)

- **`service._save_appearances`** (A02a savepoint/period merge + A13a writer): keep A02a's `_savepoint` and period merge, delegate to `revision_store.save_appearances`, and preserve A13a conflict/rejection audit after rollback. Tested merged shape:

  ```python
  @contextmanager
  def _savepoint(db, name): ...  # A02a helper

  def _save_appearances(db, rows, issued, *, merge_periods=True,
                        verified_backdated=False, source=None):
      prepared = merge_period_rows_if_needed(db, rows, merge_periods)  # A02a merge
      try:
          with _savepoint(db, "save_appearances"):
              return revision_store.save_appearances(
                  db, prepared, issued, verified_backdated=verified_backdated,
                  source=source)
      except (revision_store.RevisionConflictError,
              revision_store.BackdatedRevisionError) as error:
          revision_store.record_exception_audit(db, error)
          raise
  ```

  `backfill_period_evidence` calls `_save_appearances(..., merge_periods=False)`; A02b `backfill_closing_evidence` introspects the writer signature and passes `merge_periods=False` plus A13a `verified_backdated`/`source` when supported, so closing repairs never re-merge period fields.
- **`service._import_archive`**: keep A02a per-season savepoint + period metadata fields (`periodFeatureVersion`, `periodSource`, `periodCoverage`) and A13a writer delegation; in the `except` block, after the season savepoint rolls back, call both `revision_store.record_exception_audit(db, error)` and `closing_revisions.record_exception_audit(db, error)` for their respective conflict/backdated errors and commit (or let the outer refresh savepoint carry the audit). A02b's writer itself records conflict/rejection rows; the archive savepoint requires re-recording after rollback just like A13a.
- **A13b feature-revisions seam**: no A13b handoff existed at report time. Use `closing_revisions.PERSISTENCE_HOOK`: reuse `save_closing_evidence`/`ClosingEvidenceResolver` for closing kind rather than adding a second closing store; each version carries `source`, `sourceRevision`, `revisionId`, `bodySha256`, `observationType` (`observed*` vs `retrospective_proxy`), `availabilityAssumption`, `denominator`, `quality`, `verified`, `backdated`, `legacyBlank`. A13a-compatible semantics (canonical UTC, half-open intervals, duplicate no-op, same-timestamp conflict rejection, verified backdating interval split, unverified backdating rejection/label) are implemented in `closing_revisions.py`.
- **A01/A02a consumers**: resolve appearance rows at origin through A13a/`replay_origin.EvidenceIndex` (closing feature lives on appearance row revisions); use `closing_evidence_at`/`resolve_closing_evidence` for compact per-game evidence/as-of diagnostics; treat absent fields/incomplete status as missing coverage and reconciled zero-minute rows as observed zero production; never infer availability from `date`.

### 7.3 Operational commands (restored copy only; no automatic refresh/activation)

```bash
# targeted closing-only repair after backing up/restoring DB
$PY -m fantasy_projections --db /tmp/restored.sqlite3 closing-backfill \
  --season 2026 --season 2027 --archive-dir /tmp/archive-2026-2027 \
  --now 2026-12-22T03:00:00Z --offline [--dry-run] \
  [--replace-closing] [--verified-backdated] [--label-unverified-backdated]
$PY -m fantasy_projections --db /tmp/restored.sqlite3 closing-audit
$PY -m fantasy_projections --db /tmp/restored.sqlite3 closing-evidence-at \
  --as-of 2026-12-22T03:00:00Z [--game GAME] [--status reconciled]
```

Normal user-requested refresh (`service.refresh` / CLI refresh with `--archive-dir`) also writes revisioned closing evidence through `_save_closing_evidence`; no refresh is auto-triggered by lookup/audit.

### 7.4 Limitations and blockers

- **No dated historical archive vintages / strict PIT blocker:** the billmill archive is a mutable latest snapshot; real closing features are stored at the actual observation timestamp (`2026-12-22T03:00:00Z`), never at game dates and never copied into old known-from. Strict PIT replay over historical target dates therefore sees 0 closing features at origins before that observation (reported above); the labelled retrospective reconstruction arm yields nonzero applied cases but is explicitly not promotion-eligible. To obtain strict-PIT closing performance evidence, the reviewer must use saved observation-time snapshots going forward or verified dated archive vintages if supplied.
- **Closure of legacy history:** baseline DB had 0 closing rows and 70,010 legacy appearance revisions without closing/period evidence; these cannot be reconstructed as-of earlier known-from without fabricating availability. Newer verified coverage is recorded with explicit observation time; prior bodies remain readable and unchanged.
- **Official source access:** `cdn.nba.com` liveData/boxscore and some NBA endpoints returned HTTP 403/timeouts; official PDFs were obtained from `statsdmz.nba.com`. All four fixture examples and their source hashes are recorded; no raw PBP/PDF retained.
- **A13b/A13c:** A13b feature revision handoff not published at report time; seam documented. Normal refresh retention remains governed by A13a/A13c (A13a removes unconditional appearance revision pruning); A02b preserves existing retention/default flags and adds no activation or automatic refresh.
- **Full suite environment failures:** the same two pre-existing stripped-baseline failures remain; they are unrelated to this slice and reproduce on baseline.

---

## 8. Fixtures, archive and checksums

- Official reconciliation fixture: `d49e8171a742eb93c113b568276ac3185eab5744067665dfdca5ecf8c66dec9f` (`official_reconciliation_examples.json`, 100,037 bytes); `SHA256SUMS` verified.
- Patch: `2c26387d5bbaa43465c9b14c9376e62973db90a49b5e44559625f7ef286e5d97`.

Current real archive snapshot downloaded `2026-12-22T02:46Z` (used in §3.2, §3.4, §4, §5):

| File | SHA-256 |
| --- | --- |
| `fantasy-game_events-2026.parquet` | `a13278165201500e99bfcdc4bbb54ee7dbf9e0cfc8e1b166e7e15d60ef770490` |
| `fantasy-game_events-2027.parquet` | `9cec22a1b5a2de706ebbcab3a72357597e7a96683f5240820a0d07f5f5533305` |
| `fantasy-game_rotations-2026.parquet` | `8c9038a633280c072d7dfbc004f5005210811c6a0883e32e00d6a16dd4796b44` |
| `fantasy-game_rotations-2027.parquet` | `43f0a8a5fb31cb7cb5bb2dabfdd681d04ef04fe90287b1a16f533d99a6f8e0ef` |
| `fantasy-injury_report-2026.parquet` | `51be2de52c60a6a5fcc7754c31679825c8bc0a330e6d70ee02add7fa36329949` |
| `fantasy-injury_report-2027.parquet` | `360425e0ad6187d260b4a58952b61a3b59024d70d19978c80d317bff672e9613` |
| `fantasy-player_game_logs-2026.parquet` | `df9cd24ad752c306a08ef2dbd7bd9160335db507b96efa9ce1650d951392f801` |
| `fantasy-player_game_logs-2027.parquet` | `06a52d4adb5c213524a96f1f4d0baeb72de06eaba87f5cb01fc3f48a45344917` |
| `fantasy-player_game_status-2026.parquet` | `7d4da8ad7858d39c8f1e0f270f09e7b78558666d432521f6a827dcf154b1867f` |
| `fantasy-player_game_status-2027.parquet` | `f727bf597f0f523c867acb24dc481e9620b1bd324577b1c52c9023e7ad8da0b1` |
| `fantasy-team_game_logs-2026.parquet` | `78cb539ad03d9facac58837f0d1938e734fcd62b35d6e5f86206a570c645b2e3` |
| `fantasy-team_game_logs-2027.parquet` | `0f2724cdd2e851592002c352c8b398820ba043b1afbfac8a09c12a7b7ea56d86` |

The archive files are mutable upstream; hashes identify the exact bounded validation snapshot. Raw parquet/PDF/DB copies and probe scripts were deleted after verification; only compact fixture/report/patch/test code remain.
