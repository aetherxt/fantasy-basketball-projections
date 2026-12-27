# A06a portable replay fixture bundle

**A06A FIXTURE PLACEHOLDER - NOT REAL.**

This directory is a deterministic, all-text placeholder fixture used by the
A06a portable replay preflight tests. It contains no real dataset, model,
predictive array, report, or evidence. Files named `.npz`, `.gz` and `.pkl`
contain UTF-8 placeholder text, not binary arrays or archives.

- Manifest: `run-manifest.json` (`part2-replay-run-manifest-1`)
- Manifest id: `a06a-fixture-portable-replay-1`
- Kind/evidence: `fixture-placeholder` / `fixture`
- Supported runners: `task7-real-heads`, `task8-real-components`
- Checksum labeling: `checksumSemantics` lists `raw-file-sha256` and
  `canonical-json-sha256` fields; the sidecar hash mode is explicit in
  `expected.predeclaration.sidecarHashMode` (`raw` in this fixture).
- Layout: `pathBase: "projectRoot"`, `projectRoot: "."` (manifest root); copy
  or move the whole bundle tree under another absolute root and preflight
  identities stay identical.
- Fixture manifests are accepted for `--check-inputs` / `--dry-run` only.
  Actual runner execution rejects fixture evidence and requires real artifacts.

Regenerate from the committed stdlib builder:

```bash
$PYTHON implementation/fixtures/a06a_portable_replay/build_fixture_bundle.py
```

(the builder writes to `implementation/fixtures/a06a_portable_replay_bundle`
unless `--output` is passed), then verify `SHA256SUMS`:

```bash
(cd implementation/fixtures/a06a_portable_replay_bundle && sha256sum -c SHA256SUMS)
```

## Preflight examples

```bash
$PYTHON -m fantasy_projections ml replay-check-inputs \
  --runner task7-real-heads \
  --manifest implementation/fixtures/a06a_portable_replay_bundle/run-manifest.json \
  --check-inputs --allow-existing-output

$PYTHON implementation/scripts/eval_task7_real_heads.py \
  --manifest implementation/fixtures/a06a_portable_replay_bundle/run-manifest.json \
  --check-inputs --allow-existing-output

$PYTHON implementation/scripts/eval_task8_real_components.py \
  --manifest implementation/fixtures/a06a_portable_replay_bundle/run-manifest.json \
  --check-inputs --allow-existing-output
```
