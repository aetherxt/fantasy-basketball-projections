# Stage 2 live-capture approval decision (documented delegated decision)

**Decision date:** 2026-12-28 (HKT; 2026-12-28 UTC context at preparation)
**Decision authority:** reviewer direction in `plan/tasks.md` (2026-12-28) plus the
user's instruction to make and document decisions for the remainder of the goal.
This is a documented execution-agent decision, not a claim that the human
reviewer personally signed a separate approval record.

## Decision

**Approve the Stage 2 pre-capture package for the provisional blind comparison,
conditional on completion and verification of the remaining live prerequisites
listed below.** This authorizes preparation and final verification for the
three-arm live capture. It does **not** authorize any scored-case collection
until the pre-first-origin conditions are verified, and it does not authorize
activation or serving changes.

## Approved provisional protocol

- **Path:** provisional blind fantasy-score comparison. Activation remains
  blocked by the unmet authoritative development gate and pending Lock-In
  evidence.
- **Windows:** confirmation `2027-01-04T00:00Z..2027-01-31T23:59:59Z`; holdout
  `2027-02-01..2027-03-31`. First H24 capture for the earliest January 4 game is
  `2027-01-04T00:00:00Z`. If the window cannot be met after the conditions below
  are verified, propose and freeze new future windows with sufficient margin.
- **Lineup:** released comparator `quarter-role-closing-6`, direct fold-6
  artifact plus fold-6 earlier-block PIT calibration, and forest fold-6
  artifact. **Lead challenger: forest.** Composed, coherent-box mixture,
  score-only mixtures and the recent reference are excluded from live capture
  and remain retrospective diagnostics. No arm may be added without a documented
  amendment and package verification.
- **Horizon:** H24 only, shared origin snapshot and completed publication within
  ±30 minutes of H24 and before tipoff. H2 is excluded.
- **Measurement:** ISO week blocks binding for sample counts/bootstrap, NBA
  schedule weeks reported; fixed strict Brier grid `[10.6, 16.5, 19.95, 22.35]`;
  frozen scoring version `37f110a6426b573b`; existing primary/secondary gate
  thresholds; confirmation and holdout minima 200 distinct played outcomes over
  4 ISO weeks each.
- **Outcome policy:** verified final revisions only; corrections regrade from
  saved draws; pending/missing/unverified finals excluded and never zero-filled;
  official Out/Doubtful zero separate; holdout outcomes remain sealed until the
  confirmation review passes. Lock-In gates remain pending.
- **Storage:** append-only stores at `data/eval/prospective-2027/confirmation/`
  and `data/eval/prospective-2027/holdout/` with immutable manifests and
  content-addressed blobs. A capacity check and restore/retention record are
  required before the first capture.

## Required conditions before the first scored capture

1. Implement and verify the origin-known source adapter/scheduler that
   enumerates the player/game universe before outcomes, captures schedule,
   roster/team, injury and scoring source snapshots with retrieval/publication
   timestamps and hashes, and enforces H24 ±30 minutes and pre-tip publication.
2. Verify and record capacity/retention for the confirmation and holdout stores;
   retain a restore/rollback record for any isolated DB copies.
3. Run a final live serving smoke check through the normal production-equivalent
   released path and the direct/forest artifacts at a fresh, non-protected origin
   using the actual source adapter; record hashes and outputs.
4. Commit the final code/artifacts and re-verify the Stage 2 package hashes; no
   uncommitted serving or model changes at capture time.
5. Record the final live-capture start confirmation (including the exact first
   origin and storage state) in the audit trail before publishing the first
   capture. No scored outcome may be opened for candidate tuning.

## Verification basis

- `implementation/stage2-pre-capture-20261228/stage2-pre-capture-report.md`
- `implementation/stage2-pre-capture-20261228/candidate-freeze-manifest.json`
- `implementation/stage2-pre-capture-20261228/consumed-evidence-ledger.json`
- `implementation/stage2-consumed-evidence-ledger-20261228.json`
- code baseline commit `edc16cff5eeeec8107aa42cfc078ed216e134335`
- fresh-origin dry run (2026-12-01/2026-12-02, six development cases): released
  provider 6/6 matched direct `production_forecast` (max diff 0.0); direct and
  forest fold-6 invoked; 320 draws; store idempotency/late/conflict/missing-arm/
  final-policy checks passed; all 18 Stage 2 checks passed.

The comparator remains `non_authoritative_uncalibrated_diagnostic` at the
historical verification origin. No activation is possible under the provisional
path. No live capture or scored-case collection is authorized until all
pre-first-origin conditions above are satisfied and recorded.
