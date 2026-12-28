# Stage 2 candidate bundles (draft)

These are **draft Stage 2 candidate artifacts pending explicit live-capture
approval**. The candidate fit evidence is retrospective diagnostic, not
authoritative. Nothing here approves live capture, activation, release-gate
credit, or opening protected outcomes.

Included arms only:

- `direct/` — `direct_gbdt_score_quantile` / `part2-task2-direct-quantile-2`
- `forest/` — `forest_historical_box_score_simulator` / `part2-task3-forest-weighted-box-lines-2`

Excluded arms are not bundled: composed, coherent-box mixture, score-only
mixtures, and the recent reference.

Each arm directory contains byte-identical copies of the immutable source
artifact files plus a `bundle_manifest.json` that lists every bundled file with
its relative path, size, SHA-256 hash, role, source path, and declared artifact
hash where applicable. The direct bundle additionally contains the fold-6
earlier-fold PIT calibration block at `direct/calibration/fold6.json`.

Fit cutoff for both arms: `2026-10-22T11:59:59.999999+00:00`.
Training target-date maximum for both arms: `2026-10-21`.
Primary scoring version: `37f110a6426b573b`.

See `verification-20261228.json` for the fresh hash and 320-draw serving
verification results, and `../../implementation/stage2-consumed-evidence-ledger-20261228.json`
for the consumed-evidence ledger.
