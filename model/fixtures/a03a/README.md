# A03a released calibrated score-line export fixture

Owner: corrective assignment **A03a — Released score-line export**.

> **SYNTHETIC CONTRACT FIXTURES ONLY — NOT REAL EVIDENCE OR PERFORMANCE
> DATA.** Every player, game, row and score in this package is synthetic and
> must never be imported into a production/real evidence database or counted
> toward real coverage, authoritative grades or release gates.

## Files

- `released_score_export_fixture.json` — versioned fixture
  (`a03a-released-score-export-fixture-1`) pinning the fixed pregame synthetic
  forecast, complete `researchExport` payload (calibrated draw order, 16
  `model.COUNTS` + aligned minutes, score draws, scenario IDs, seed/version,
  discipline evidence, canonical validation, applied/available context),
  normal-vs-research parity hashes and exact rescore expectations for the
  canonical primary, alternate and minute-weighted scoring configurations.
- `export_manifest.json` — `a03a-comparator-export-manifest-1` handoff contract
  for A07–A10/A16b binding the A03a export schema to the A03b provider/export/
  views contract, dependency hashes, consumer requirements and exact blockers
  for a real comparator package (pending A01b freeze and A02a–b evidence).
- `SHA256SUMS` — hashes of the other files in this directory.

## Export contract

- Wire contract: `released-score-lines-1` (A03b provider compatible).
- A03a schema: `a03a-released-score-export-2` (`exportSchemaRevision: 2`) with
  `canonicalScoringLineContractVersion: canonical-scoring-line-1`.
- `lines` are the final calibrated `draws` in exact model draw order; each
  line has all 16 integer counts plus `min` for wire compatibility; `minutes`
  is the aligned fractional array. A16a `scoring_line` validation is applied
  to the 16 counts and aligned minutes (separately from integer counts), and
  `lineValidation` records validity/exact whole-line rescore.
- `scoreDraws` equals `model.forecast(...)['_draws']`; normal forecast output
  is unchanged when `research_export` is false.
- Missing required counts are explicit `missingCountsPerDraw`/validation
  errors; missing or unverified discipline evidence is preserved per draw and
  never fabricated; official Out/Doubtful is the only external zero override.

Verify from `fantasy_projections/fixtures/a03a` with `sha256sum -c SHA256SUMS`.
