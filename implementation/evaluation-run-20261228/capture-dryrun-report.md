# Prospective capture and grading dry-run — fixtures only

**Status: DRY-RUN / FIXTURE-ONLY. This is not scored evidence, not a verified prospective capture, and not a release-gate, activation or production-model claim.**

All data used here are the already-inspected December 27 development diagnostic artifacts and synthetic fixture mutations. No confirmation or holdout outcome was opened, no live capture was registered, and the main SQLite database was not used or modified.

Run started `2026-12-27T18:59:52.861556+00:00`; wall time **68.21s**.

## Exact command

```bash
cd /home/aether/Documents/fantasy/fantasy-projections && PYTHONDONTWRITEBYTECODE=1 fantasy_projections/.venv/bin/python implementation/scripts/eval_capture_dryrun_20261228.py
```

## Scope and source

- Bounded development subset: **786** common authoritative cases from the retained 1,268-case diagnostic cohort (`caseIdsSha256` `2ac1cfe0d3820823c54c8de37dd6f56f9439b68d68be9bf965c31c0c48e816a0`).
- Target dates 2026-10-20 through 2026-11-30, **13** forecast-origin batches, **7** ISO weeks; all strictly before the 2026-12-16 confirmation window.
- Arms: released diagnostic comparator (`quarter-role-closing-6`), direct, forest, recent diagnostic reference, composed, base 3-arm score mixture, extended 4-arm score mixture, and forest+composed score/box mixture. Mixtures are captured as frozen component-and-weight specifications and graded analytically from the captured component draws; they are not claimed to be coherent-box ensembles.
- The comparator is `non_authoritative_uncalibrated_diagnostic` development material, not a verified production reference. The recent arm is a diagnostic reference, not the released model.
- The 786-case dry-run subset is the retained, already-graded authoritative development intersection selected with the shared classifier. Live capture must construct its case universe from origin-known eligible players/games, not from outcomes, verified-played status or later classification.

## Capture store

- Append-only `index.jsonl`, immutable per-origin manifests under `captures/`, and content-addressed float64 draw blobs under `blobs/` (`.npy`).
- Every case carries caseId/outcomeId/origin/targetDate/gameId/playerId, case weight, scoring version, per-arm seed and 320 draw count, model/source artifact hashes, source-bundle/code hashes, coverage/fallback metadata and explicit missing-arm records.
- `publishedAt` in this dry-run is a **fixture-simulated** timestamp equal to the retained source origin, not a real live issuance clock. `scheduledTipoff` is a fixture derived as the target date's UTC day end because the retained cohort does not contain official tipoff timestamps. Pre-tip enforcement therefore demonstrates the store rule with fixtures only.

- Main store events: published **13**, idempotent recapture **13**, rejected **0**.
- Store contents: **13** capture manifests, **65** blobs, **786** case-origin records.
- Store index SHA-256 `20e95cff42c4b0b78890a9cea4b478acc5cbe4e6ba4b439ca81d1a9f9fff638e`; `SHA256SUMS` SHA-256 `62273905c30257e72241d0945802f0912c5dcb81a4a830ca5621e11658abe0c1`.

## Grading and source reproduction

Outcome values live in a separate `fixtures/grade-outcomes-primary.json` file and are never present in capture manifests. Grading recomputes paired CRPS, median MAE, pinball, interval coverage/width and strict-threshold Brier/reliability for every captured arm, plus week-block paired differences with the frozen seed.

- Source agreement: **PASS** across 8 arms; maximum absolute metric difference **0.000e+00** (tolerance 1e-09); maximum paired-difference difference **0.000e+00**.
- Grade counts: captured cases 786, eligible outcomes 786, missing finals 0, pending finals 0, corrections 0.

| Arm | Captured present | Missing arm | Evaluated | CRPS |
|---|---:|---:|---:|---:|
| released_comparator | 786 | 0 | 786 | 3.344511 |
| direct | 786 | 0 | 786 | 3.376087 |
| forest | 786 | 0 | 786 | 3.350040 |
| recent | 786 | 0 | 786 | 3.950472 |
| composed | 786 | 0 | 786 | 3.342381 |
| base_3arm_score_mixture | 786 | 0 | 786 | 3.344957 |
| extended_4arm_score_mixture | 786 | 0 | 786 | 3.319669 |
| box_line_mixture_forest_composed | 786 | 0 | 786 | 3.308397 |

These CRPS values reproduce the retained source diagnostics for the 786-case development subset; they are not new scored evidence.

## Validation (fixture-only)

| Check | Result | Evidence |
|---|---|---|
| Identical recapture idempotent | PASS | same capture published twice; one published event, one idempotent event |
| Late publication rejected | PASS | post-tip and equal-to-tipoff publications rejected; zero published |
| Conflicting duplicate rejected | PASS | changed draws and changed clock rejected; prior capture/blob files unchanged |
| Missing arm explicit | PASS | composed missing for one case; no substitution; dependent mixtures also missing |
| Corrected final policy | PASS | isolated store copy; revision 2 selected; capture store unchanged |
| Missing/pending final policy | PASS | isolated store copy; 784 eligible, 1 missing, 1 pending; no zero-fill |
| No future/protected data | PASS | target dates 2026-10-20..2026-11-30 |
| Grade reproduction | PASS | all retained source arm and paired metrics agree within tolerance |
| Main DB / production files unchanged | PASS | before/after hashes of main DB, production package, plan and shared eval scripts |

- Main database `data/player-projections.sqlite3` SHA-256 `3b8ae1819d50515bc90b14da9da36d4eda9c64871c50eab850010fc5bb916693` is unchanged before/after the dry-run.

### Fixture mutations

- Corrected final: target `2026-10-20|0022600001|1628369`, selected revision `2`, comparator CRPS 3.344511 -> 3.341485.
- Missing final: excluded outcome `2026-10-20|0022600001|1628381`; pending final: `2026-10-20|0022600001|1628401`; evaluated cases per arm 784; no zero-fill.
- Missing arm: `composed` absent for case `2026-10-19T12:00:00+00:00|2026-10-20|1626157|0022600002`; composed evaluated 40/41; base mixture unaffected.

## Fixtures and hashes

- Primary outcome fixture: `/home/aether/Documents/fantasy/fantasy-projections/data/eval/20261228/capture-dryrun/fixtures/grade-outcomes-primary.json` SHA-256 `cea3db105b6a8037b4e8611000534dd939e6a407d66ebf9845da4efb49b4263a`.
- Corrected-final fixture: `/home/aether/Documents/fantasy/fantasy-projections/data/eval/20261228/capture-dryrun/fixtures/grade-outcomes-corrected.json` SHA-256 `c6effc0153a9d3891fbbfeaa560a7497b728a5044a9655c08dcbbe00aa5c2bec`.
- Missing/pending-final fixture: `/home/aether/Documents/fantasy/fantasy-projections/data/eval/20261228/capture-dryrun/fixtures/grade-outcomes-missing-final.json` SHA-256 `4d0c88ff324b3989b0767e813e375f83126583eefcda66297ee08a67acfce1e3`.
- Script: `implementation/scripts/eval_capture_dryrun_20261228.py` SHA-256 `023aed285ec191b2850d8b724b8a2db36095031dc95d31122fcf3c5376c60b9f`.
- Source metrics: `data/eval/20261227/cohort-1268-arms/metrics.json` SHA-256 `a54af39ea548b43d1f7f6a6d35f9eb2b3d71efa6852ad1f7a77930bd0f99a62b`.
- [Output hash manifest](../../data/eval/20261228/capture-dryrun/SHA256SUMS) SHA-256 `62273905c30257e72241d0945802f0912c5dcb81a4a830ca5621e11658abe0c1`.

## Limitations and what remains before live capture

1. **Reviewer approval is still required** for the protocol/window change, candidate lineup, capture schedule and use of the preserved holdout block. No scored cases have been collected.
2. **Dry-run case selection used already-graded development cases.** The 786-case subset is the retained shared-classifier authoritative development intersection, not an origin-known prospective universe. Live capture must enumerate all origin-known eligible players/games before outcomes and must not select on played/verified status.
3. **The source arms are retrospective diagnostics, not frozen prospective candidates.** The dry-run uses the retained fold-1-6/development exports and frozen development-fold mixture weights; the prospective composed artifact and candidate versions/hashes still need to be frozen and approved.
4. **Live capture needs the real source adapter.** The dry-run simulates publication time from the source origin and derives fixture tipoffs. Live capture must record the actual issuance clock, read official schedule tipoff/status, origin-known roster/injury/schedule revisions and their hashes, and call the released model through its ordinary production-equivalent path plus each approved challenger before tipoff.
5. **Grading outcomes need real final revisions.** The fixture uses already-inspected development actuals without source finalization timestamps. Live grading must bind to verified final/box-score revisions and finalization times through the shared authoritative classifier; corrected/missing/pending policy above must remain enforced.
6. **The released comparator is non-authoritative/uncalibrated** (mostly fallback) in the retained diagnostics. A verified released production reference is needed for release-gate evidence.
7. **Prospective weekly Lock-In evidence is absent** (no independently verified contemporaneous decisions). Lock-In gates remain pending; do not fabricate decisions from retrospective simulations.
8. A storage/retention location for live captures and the scheduling of the two predeclared origins (H24/H2) still need approval; live grading should run against a restored isolated copy when a database is involved.

