# Stage 2 pre-capture package — fixture-only fresh-origin dry run

**Status: STAGE 2 PRE-CAPTURE / FIXTURE-ONLY. Not live capture, not scored evidence, not activation, and not authorization to collect.**

This package is submitted for explicit live-capture approval. It uses the already-inspected v2 development diagnostic block and synthetic fixture-only publication/tipoff metadata. No protected confirmation or holdout outcome was opened; no live capture was scheduled or started; the main database was read only through an isolated temporary copy.

Run started `2026-12-28T02:14:36.556296+00:00`; wall time **40.73s**.

## Exact commands

```bash
cd /home/aether/Documents/fantasy/fantasy-projections && PYTHONDONTWRITEBYTECODE=1 fantasy_projections/.venv/bin/python implementation/scripts/eval_stage2_pre_capture_20261228.py
```

Operator serving-adapter CLI (tested on a one-case smoke subset):

```bash
cd /home/aether/Documents/fantasy/fantasy-projections && OUT=$(mktemp -d /tmp/stage2-adapter-smoke.XXXXXX) && PYTHONDONTWRITEBYTECODE=1 fantasy_projections/.venv/bin/python implementation/scripts/stage2_serving_adapters_20261228.py predict --arm all --case-bundle data/eval/20261227/v2-diagnostic-full --origin 2026-12-01T12:00:00+00:00 --target-date 2026-12-02 --limit 1 --output-dir "$OUT"
```

## Frozen Stage 2 lineup

- **Included:** released comparator `quarter-role-closing-6` through the production-equivalent provider; direct head `part2-task2-direct-quantile-2` (fold-6 artifact plus fold-6 earlier-block PIT calibration); forest head `part2-task3-forest-weighted-box-lines-2` (fold-6 artifact).
- **Lead:** `forest`.
- **Excluded from live capture:** composed, coherent-box mixture, score-only mixtures and recent reference. They remain retrospective diagnostic results only and are explicit missing records in the fresh Stage 2 capture store.
- **Protocol:** provisional blind comparison; H24 only with ±30 minute publication window; confirmation `2027-01-04..2027-01-31`; holdout `2027-02-01..2027-03-31`; ISO-week primary counts/bootstrap; strict Brier grid `[10.6, 16.5, 19.95, 22.35]`; Lock-In gates pending.

## Fresh-origin dry run

- Origin `2026-12-01T12:00:00+00:00`, target `2026-12-02` (already-inspected v2 development diagnostic block), 6 authoritative cases selected from 83 authoritative cases at that origin/target.
- Released comparator invoked through `ReleasedProductionComparatorProvider` against an isolated read-only database copy. Each invocation was independently compared with a direct `production_forecast` call using the same evidence/case: **6/6 verified**, score-draw max abs diff `0.0`, box-line max abs diff `0.0`.
- Direct and forest fold-6 artifacts were invoked as frozen models (fit-cutoff and feature validation) without asserting OOF fold membership; fresh 2026-12-02 and live 2027 origins lie outside the fold-6 OOF window. Prepared OOF fold metadata is ignored only by the serving adapter and is recorded.
- Fresh-origin distributions were written through the existing append-only `CaptureStore`: published once and idempotently recaptured once; no rejections in the Stage 2 store. Fixture-simulated publication time is the H24 origin; fixture tipoff is origin + 24h. Actual invocation wall-clock times are recorded in the manifest/report.
- Missing records are explicit for composed, the mixtures and recent. The three joined arms are the only present arms in the Stage 2 store.

### Fixture grading

- Primary grading: 6 captured cases, 6 eligible outcomes; arms present: released_comparator, direct, forest.
- Corrected-final policy: passed (True).
- Missing/pending-final policy: passed (True).
- No retained-array equality claim is made for the fresh origin: retained direct/forest diagnostic arrays at 2026-12-01/2026-12-02 were produced by the later diagnostic-fold artifacts, not by the fold-6 artifacts served here.

## Validation checks

| Check | Result |
|---|---|
| releasedComparatorInvoked | PASS |
| releasedComparatorDirectProductionPathVerified | PASS |
| directFold6Invoked | PASS |
| forestFold6Invoked | PASS |
| allInvokedHaveScoreDraws | PASS |
| stage2StorePublished | PASS |
| identicalRecaptureIdempotent | PASS |
| latePublicationRejected | PASS |
| conflictingDuplicateRejected | PASS |
| priorCaptureFilesUnchangedOnConflict | PASS |
| missingArmRecordsExplicit | PASS |
| primaryGradeCompleted | PASS |
| correctedFinalPolicy | PASS |
| missingFinalPolicy | PASS |
| priorDryRunPreserved | PASS |
| noProtectedOrMainDbChanges | PASS |
| fixtureOnlyLabels | PASS |
| **allPassed** | **PASS** |

## Candidate artifact references and freeze hashes

- Released comparator: model `quarter-role-closing-6`, provider `a03b-released-comparator-1`, main DB SHA-256 `3b8ae1819d50515bc90b14da9da36d4eda9c64871c50eab850010fc5bb916693`, provider source-fit manifest SHA-256 `d2b94e471911162adbdaebf74e803cb09d08246a22280c1fbbbac7892fc81d4e`.
- Direct: `part2-task2-direct-quantile-2`, artifact manifest SHA-256 `1ede25b9515dfff5cb87d3057152d718a27721331f345ead86d7222cac75f5c4`, calibration SHA-256 `4ccdb164addc689ff596c3df17380b117ff2afc0d184313efbcdfd79324b312c`, training cutoff `2026-10-22T11:59:59.999999+00:00`, calibration cutoff `2026-10-21`.
- Forest: `part2-task3-forest-weighted-box-lines-2`, artifact manifest SHA-256 `02f7a2655a57428b5ed9e681e4b5e3818f45cab22c3dc273e8227ef278ef9cc0`, training cutoff `2026-10-22T11:59:59.999999+00:00`.
- Consumed-evidence ledgers are in `implementation/stage2-pre-capture-20261228/ledgers/` and summarized in `consumed-evidence-ledger.json`.
- Source-v2 dataset hashes and code hashes are in `stage2-pre-capture-manifest.json`.
- Completed candidate bundles from the ledger agent: `implementation/stage2-candidate-bundles-20261228` (tree SHA-256 `ad89a4e630391b6016864d0881e336d31bdffaba3a404cb707d019ec90e4860f`); consumed-evidence ledger `implementation/stage2-consumed-evidence-ledger-20261228.json` SHA-256 `87303f58d70ac87152f98950521be818fdd962519bc59528826328467cb8c944`.

## Remaining live-capture prerequisites

1. **Explicit live-capture approval** from the reviewer before the first H24 capture for the 2027-01-04 00:00 UTC game. This package is preparation and does not authorize collection.
2. **Origin-known source adapter/scheduler:** enumerate the player/game universe from origin-known evidence before outcomes, capture source snapshots/revisions and hashes, complete publication inside ±30 minutes of H24 and before tipoff, and record actual issuance timestamps. The fresh-origin dry run uses inspected retrospective schedule data and fixture-simulated publication/tipoff metadata.
3. **Storage/retention:** capacity check and restore/retention record for `data/eval/prospective-2027/` confirmation and holdout append-only stores.
4. **Freeze/commit:** the final code version and artifact hashes must be committed/frozen before live capture. This working tree was left uncommitted for the lead to commit after review.
5. **Comparator status:** the released production-equivalent provider at the fresh origin remains classified as non-authoritative/uncalibrated diagnostic material because historical origin-known inputs are unavailable. No activation is possible under the provisional path.
6. **Holdout seal/review:** holdout forecasts are to be captured on schedule under the same freeze with holdout outcomes sealed until the confirmation review passes.
7. **Lock-In:** gates remain pending; no synthetic/backfilled decisions.

## Hashes and files

- Stage 2 report/package directory: `implementation/stage2-pre-capture-20261228`
- Fresh-origin output root: `data/eval/20261228/stage2-pre-capture`
- Output hash manifest: `data/eval/20261228/stage2-pre-capture/SHA256SUMS` SHA-256 `777c14ee998dca06a0cc192c3305add89b3ee801e06e93176400eef2395bb30e`
- Stage 2 package manifest: `implementation/stage2-pre-capture-20261228/stage2-pre-capture-manifest.json` SHA-256 `f56e2f99c94559bdc8b72d3f68777722f243f73a1ace4aff25929cb4b9703b2e`
- Adapter script: `implementation/scripts/stage2_serving_adapters_20261228.py` SHA-256 `62b1dd067457a0b6199dcc8b794335091ca4dfa4d220acb2663da9ebafeaa0c7`
- Stage 2 runner script: `implementation/scripts/eval_stage2_pre_capture_20261228.py` SHA-256 `baa213510fa71abb7d959b4022f2a311d700d195be165bd9dfb4b39ddd9ae29d`

