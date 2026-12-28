# Stage 2 consumed-evidence ledger (2026-12-28)

**Status: draft Stage 2 package pending explicit live-capture approval.**
Candidate fit evidence is retrospective diagnostic, not authoritative. This
ledger does not approve live capture, protected-outcome opening, activation, or
release-gate credit.

- Ledger JSON: [`implementation/stage2-consumed-evidence-ledger-20261228.json`](implementation/stage2-consumed-evidence-ledger-20261228.json)
- Bundle root: [`implementation/stage2-candidate-bundles-20261228/`](stage2-candidate-bundles-20261228/)
- Audit: [`implementation/evaluation-run-20261228/stage2-ledger-audit.md`](evaluation-run-20261228/stage2-ledger-audit.md)
- Verification record: [`implementation/stage2-candidate-bundles-20261228/verification-20261228.json`](stage2-candidate-bundles-20261228/verification-20261228.json)

## Lineup and scope

Included Stage 2 arms only: released comparator `quarter-role-closing-6`
(production-equivalent path), direct `part2-task2-direct-quantile-2`,
and forest `part2-task3-forest-weighted-box-lines-2` (lead). Excluded and not
bundled: composed, coherent-box mixture, score-only mixtures, recent reference.
Horizon H24; confirmation `2027-01-04T00:00Z..2027-01-31T23:59:59Z`; holdout
`2027-02-01..2027-03-31`; first capture origin `2027-01-04T00:00:00Z`.

## Sources

| Item | Path | SHA-256 | Notes |
| --- | --- | --- | --- |
| Main DB | `data/player-projections.sqlite3` | `3b8ae1819d50515bc90b14da9da36d4eda9c64871c50eab850010fc5bb916693` | size 106184704 bytes; read-only; data through `2026-12-15` (appearances max date; v2 manifest requestedEnd `2026-12-15`) |
| v2 manifest | `data/eval/20261227/v2-diagnostic-full/manifest.json` | `3c5cc071c5e38d51290036be7872b47c962f1bae3257e01891012f1108b6d580` | dataset `part2-task1-feature-dataset-2`, features `pit-ml-features-2` |
| v2 cases | `data/eval/20261227/v2-diagnostic-full/cases.jsonl.gz` | `36677d821dadb8eee59cb28f640b41f1d78ba2e5c116cbd7008aa0ee0d63a7f6` | |
| v2 features | `data/eval/20261227/v2-diagnostic-full/features.npz` | `3343a1d029e687d52f91e76e0db873b7ffa2d250d0052b9e046b1767925ef16d` | |
| v2 outcomes | `data/eval/20261227/v2-diagnostic-full/outcomes.jsonl.gz` | `18520e26af67d4391adc5da643d8b87ecc9beff2bf118e6f2843547779c54324` | |

Primary scoring version: `37f110a6426b573b`. Case weights: each outcome
allocates total weight 1 across its origins (v2 manifest caseWeights rule).

## Candidate arm evidence

| Arm | Candidate/version | Fit cutoff | Feature version | Scoring version | Representation | Fit evidence |
| --- | --- | --- | --- | --- | --- | --- |
| direct | `direct_gbdt_score_quantile` / `part2-task2-direct-quantile-2` | `2026-10-22T11:59:59.999999+00:00` | `pit-ml-features-2` | `37f110a6426b573b` | `score_only` (23 quantiles, 320 draws) | retrospective_reconstruction, authoritative=false |
| forest | `forest_historical_box_score_simulator` / `part2-task3-forest-weighted-box-lines-2` | `2026-10-22T11:59:59.999999+00:00` | `pit-ml-features-2` | `null` (scoring-agnostic box lines) | `coherent_16_field_box_lines` (320 draws) | retrospective_reconstruction, authoritative=false |

### Fit-manifest hashes

- Direct: declared `98463557d6d8b821dc6fac9169752fcdf5b02ec947086ffe82f9a1094efb0378`; computed `98463557d6d8b821dc6fac9169752fcdf5b02ec947086ffe82f9a1094efb0378`.
- Forest: declared `cb64ac7932d5f86bb527a3962230534d70bcfc57bedbfb6d58099cf53b63829f`; computed `cb64ac7932d5f86bb527a3962230534d70bcfc57bedbfb6d58099cf53b63829f`.
- Released comparator provider source fit manifest canonical SHA-256: `d2b94e471911162adbdaebf74e803cb09d08246a22280c1fbbbac7892fc81d4e`.

### Training outcome IDs

| Arm | Count | Date range | Canonical JSON SHA-256 | Availability |
| --- | ---: | --- | --- | --- |
| direct | 16303 | `2025-10-23`..`2026-10-21` | `06f90ad1ed3580367f6518990ad0890a1c875e732c36fe287a5e812ad5962d89` | `data/eval/20261227/direct-oof/folds/fold6/payload.json#/fitManifest/trainingOutcomeIds` and artifact manifest `#/trainingOutcomeIds` |
| forest | 26321 | `2025-10-23`..`2026-10-21` | `f3e0bb0dcbd5c4c8988643a8bf6bf6b0b58182bbe19f9e4f4ee0aa419acc259e` | `data/eval/20261227/forest-oof/artifacts/fold6/payload.json#/fitManifest/trainingOutcomeIds` and artifact manifest `#/trainingOutcomeIds` |

Hash recipe: `sha256(json.dumps(list, sort_keys=True, separators=(',',':')).encode('utf-8'))`.
Newline-joined hashes are also recorded in the JSON ledger. Full ID lists are
not duplicated in the ledger but remain available at the listed paths.

### Training case/weight summary

- Direct: eligible cases **47545**, eligible
  distinct outcomes **16303**,
  weight sum **15848.333333333334**, input cases
  97956, input outcomes
  32652, eligible dates
  `2025-10-23`..`2026-10-21`.
- Forest: training cases **77018**,
  training outcomes **26321**,
  eligible row weight sum **26321.0**,
  growth rows 60249, growth outcomes
  20701, donor outcomes
  5620, donor origin rows
  16769.

### Direct calibration evidence

- File: `data/eval/20261227/direct-oof/calibration/fold6.json` SHA-256 `4ccdb164addc689ff596c3df17380b117ff2afc0d184313efbcdfd79324b312c`.
- Version `direct-pit-calibration-2`, mode `earlier_block_pit`;
  it is the fold-6 earlier-block PIT calibration using source folds
  `[1, 2, 3, 4, 5]` (all strictly earlier than fold 6).
- Cutoff: `2026-10-21` legacy date-only
  alias, boundary `2026-10-22T00:00:00+00:00`;
  source target-date range
  `['2026-01-01', '2026-10-21']`.
- Outcome IDs: 9571 distinct outcomes,
  canonical SHA-256 `b0c01679e14c4efce7daf6f43d1907cbfd60382413d43e206d385dd8ef8786b6`,
  matching declared `b0c01679e14c4efce7daf6f43d1907cbfd60382413d43e206d385dd8ef8786b6`.
- Knots SHA-256 `9a6c90a3a08fc67578dfab07acc9a638d3ffe1f640509e1d6d1cea2564801446`; probability grid SHA-256
  `f507c0b923b88d8bb2bcd38b7810c83c65051845157aea452971570c5069d134`.
- `diagnosticOnly=True`,
  `authoritativeFitEligible=False`,
  `evaluationOutcomesUsed=False`.
- The artifact payload itself declares `calibration.mode` = `none`; this separate
  block is applied on the calibrated serving path.

### Forest donor evidence

- Donors: 5620; donor outcomes
  5620; donor origin rows
  16769; donor dates
  33 over
  `2026-03-12`..`2026-10-21`;
  donor outcome IDs SHA-256 `3c99704bbba3ca82e25cf375f6a2deda99e6a7506148758a70ce3737ff3ea0f8`.
- Growth: 131 dates,
  20701 outcomes, SHA-256
  `a5cf5f2f3a6068faea784f908f6fa22d082b1ec852526d775554e08e322711c4`.
- Raw simulator pool: 26971
  outcomes; version `part2-task3-recency-role-raw-simulator-2`.
- Feature version `pit-ml-features-2`; forest version
  `part2-task3-forest-artifact-2`; fit cutoff
  `2026-10-22T11:59:59.999999+00:00`.

## Candidate bundles

| Arm | Bundle directory | Bundle manifest SHA-256 | Files |
| --- | --- | --- | --- |
| direct | `implementation/stage2-candidate-bundles-20261228/direct/` | `374f00de0545252d06cc83d6ece35b16ee1b588f1752836085d803a77e24016e` | payload.json, arrays.npz, artifact_manifest.json, calibration/fold6.json |
| forest | `implementation/stage2-candidate-bundles-20261228/forest/` | `7bc106734fd809923014bd6787efef468648f0aa322c948d31badb0a0941ec10` | payload.json, arrays.npz, artifact_manifest.json |

Each bundle file is a byte-identical copy of its source artifact file; sizes and
SHA-256 values are recorded in the bundle's `bundle_manifest.json` and in the
JSON ledger.

## Serving and verification

320-draw serving was actually invoked on one fold-6 validation case
(`2026-10-28T12:00:00+00:00|2026-10-29|1626209|0022600144`) with the pinned interpreter:
direct artifact-only and direct with the fold-6 calibration both returned
320 finite score draws; forest returned 320 finite score draws, 16 finite
field box draws of shape (320,), and 320 finite minutes draws.

Verification checks: **81** total, **0** failed.
See the audit for exact commands and results. All checks passed:
**True**.

## Ranking of blockers / limitations

1. **Live-capture approval required.** This package is a draft; explicit reviewer
   approval is still required before any live capture or protected-outcome
   opening.
2. **Clean committed code version required.** HEAD is
   `431d11b721f673171454e05746e475df57c1b205`, but the working tree is dirty and the Stage 2
   package/ledger/audit files are uncommitted (no commit was created per task
   instruction). Tracked serving/evaluation code at HEAD is clean
   (`trackedCodeClean=True`).
3. **Candidate fit evidence is retrospective diagnostic, not authoritative.**
   Direct calibration is `diagnosticOnly` and not authoritative-fit eligible;
   forest is `experimentalInactive`. No release-gate credit.
4. **Released comparator retained export is diagnostic/uncalibrated.** It is
   useful as the released comparator arm but per-origin released-model artifact
   selection must be recorded at live capture.
5. **Composed and other excluded arms are not bundled.** Adding one later
   requires a documented freeze amendment.
