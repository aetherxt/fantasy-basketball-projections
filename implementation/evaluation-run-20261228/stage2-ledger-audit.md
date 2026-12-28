# Stage 2 candidate bundle / consumed-evidence ledger audit (2026-12-28)

**Status: draft Stage 2 package pending explicit live-capture approval.**
These are retrospective diagnostic artifacts, not authoritative evidence.
No live or protected outcomes were collected or opened, the main DB was
read-only, and no commit was created.

## Exact commands

```bash
cd /home/aether/Documents/fantasy/fantasy-projections
PYTHONDONTWRITEBYTECODE=1 fantasy_projections/.venv/bin/python \
  implementation/stage2-candidate-bundles-20261228/build_stage2_candidate_package_20261228.py
```

The script is read-only against `data/eval/20261227/` and
`data/player-projections.sqlite3`; it writes only the Stage 2 bundle
directory, ledger JSON/Markdown, this audit, and
`implementation/stage2-candidate-bundles-20261228/verification-20261228.json`.

Additional hash read-back:

```bash
cd /home/aether/Documents/fantasy/fantasy-projections
sha256sum data/player-projections.sqlite3 \
  data/eval/20261227/v2-diagnostic-full/{manifest.json,cases.jsonl.gz,features.npz,outcomes.jsonl.gz} \
  implementation/stage2-consumed-evidence-ledger-20261228.json \
  implementation/stage2-consumed-evidence-ledger-20261228.md \
  implementation/evaluation-run-20261228/stage2-ledger-audit.md
```

Pinned interpreter: `fantasy_projections/.venv/bin/python` (Python
`3.14.10`, numpy `2.5.5`).

## Bundle locations

- Direct: `implementation/stage2-candidate-bundles-20261228/direct/`
  - manifest SHA-256 `374f00de0545252d06cc83d6ece35b16ee1b588f1752836085d803a77e24016e`
- Forest: `implementation/stage2-candidate-bundles-20261228/forest/`
  - manifest SHA-256 `7bc106734fd809923014bd6787efef468648f0aa322c948d31badb0a0941ec10`
- Ledger: `implementation/stage2-consumed-evidence-ledger-20261228.json`
  and `implementation/stage2-consumed-evidence-ledger-20261228.md`
- Verification record:
  `implementation/stage2-candidate-bundles-20261228/verification-20261228.json`

## Artifact inventory and hash audit

| Arm | Source directory | Required files found | Declared payload/arrays hashes match | Manifest self-hash | Calibration |
| --- | --- | --- | --- | --- | --- |
| direct | `data/eval/20261227/direct-oof/folds/fold6/` | payload.json, arrays.npz, artifact_manifest.json; no extras | yes | yes | fold6.json separately present (SHA-256 `4ccdb164addc689ff596c3df17380b117ff2afc0d184313efbcdfd79324b312c`), fold-6 earlier-fold calibration using folds 1-5 |
| forest | `data/eval/20261227/forest-oof/artifacts/fold6/` | payload.json, arrays.npz, artifact_manifest.json; no extras | yes | yes | no separate calibration (calibrationVersion none) |

Direct calibration directory also retains fold2-5 calibration blocks; they
are not required by the fold-6 artifact and were not copied into the
bundle. The bundle manifest lists every bundled file with full relative
path, size and SHA-256, plus source path and artifact declaration.

## Configuration verification

- Both artifacts declare fit cutoff `2026-10-22T11:59:59.999999+00:00`, training
  target date max `2026-10-21`, and feature version `pit-ml-features-2`.
- Direct scoring version `37f110a6426b573b` matches its weights and
  manifest. Forest is intentionally scoring-agnostic (manifest
  `scoringVersion` null) and serves coherent 16-field box lines.
- Both fit manifests declare `authoritative=false`,
  `retrospective=true`, `fitType=retrospective_reconstruction`,
  `inputs=[]`. The direct calibration is `diagnosticOnly=true`,
  `authoritativeFitEligible=false`, with zero producing-fit evidence
  entries.

## 320-draw serving verification

Case: `2026-10-28T12:00:00+00:00|2026-10-29|1626209|0022600144` (origin
`2026-10-28T12:00:00+00:00`, target
`2026-10-29`, seed 1715033078834685628).

- Direct artifact-only: 320 finite score draws; shape (320,); outputKind `score_only`; no box/minute fields.
- Direct + fold-6 calibration: 320 finite score draws; shape (320,); calibration mode `earlier_block_pit`.
- Forest: 320 finite score draws; shape (320,); boxScoreDraws has 16 fields each shape (320,); minutesDraws shape (320,); outputKind `rescoreable_box`.

## Verification results

Total checks: **81**; failed: **0**.

All hash, configuration and serving checks passed.

## Missing / extra files and mismatches

- Artifact directories contain exactly the declared files plus the
  artifact manifest; no missing or extra files found in the fold-6
  artifact directories.
- No declared hash mismatches were found: payload/arrays hashes,
  manifest self-hash, payload fitManifest hash, calibration self-hash,
  calibration outcome-ID hash, knots hash, probability-grid hash,
  label/prediction evidence hashes, forest partition hashes, main DB
  hash, v2 dataset file hashes, release-comparator provider manifest
  hash, and draft-freeze-declared hashes all verified.
- The direct payload's `calibration.mode` is `none`; the separate
  fold-6 calibration file is applied by the calibrated serving path.
  This is an intentional configuration, not a mismatch.
- Direct/forest `fitCutoff` `2026-10-22T11:59:59.999999+00:00` is the
  predeclared static cutoff derived from the earliest fold-6 validation
  origin, not the v2 manifest's legacy fold-6 `trainEnd`
  (`2026-10-28`). This is documented in the evaluation script headers and
  is not a mismatch.

## Blockers and limitations

1. **Explicit live-capture approval is still required.** This package is
   draft evidence for that approval.
2. **Clean committed code version is not yet satisfied.** HEAD is
   `431d11b721f673171454e05746e475df57c1b205`; the working tree has modified
   `plan/tasks.md` and untracked Stage 2 files (including this package).
   Tracked serving/evaluation code is clean relative to HEAD, and no
   commit was created per task instruction.
3. **Candidate fit evidence is retrospective diagnostic, not
   authoritative.** No release-gate or activation credit.
4. **Released comparator retained export is diagnostic/uncalibrated**
   (`non_authoritative_uncalibrated_diagnostic`); the production-equivalent
   path was exercised in the capture dry-run, but per-origin released
   artifact selection must be recorded at live capture.
5. **Composed and other excluded arms are not bundled.** Adding one
   requires a documented freeze amendment.

## Evidence index

- Bundle README: `implementation/stage2-candidate-bundles-20261228/README.md`
- Direct bundle manifest: `implementation/stage2-candidate-bundles-20261228/direct/bundle_manifest.json`
- Forest bundle manifest: `implementation/stage2-candidate-bundles-20261228/forest/bundle_manifest.json`
- Verification: `implementation/stage2-candidate-bundles-20261228/verification-20261228.json`
- Ledger: `implementation/stage2-consumed-evidence-ledger-20261228.json` and `.md`
- Protocol decisions: `implementation/stage2-provisional-protocol-decisions-20261228.md`
- Reviewer decisions: `plan/tasks.md`
