# C07 — Fixture and manifest integrity contract

> Synthetic/contract fixtures only; no real OOF or predictive evidence is
> created or claimed here. No production default, scoring, constraint,
> activation state, retention or data was changed.

## Live checksum policy

- Raw-file SHA-256 (`sha256sum` semantics) applies to every `SHA256SUMS`
  entry, fixture file and ordinary `.sha256` sidecar. The only canonical-JSON
  sidecar is `implementation/part-1-task-5-replay-audit-predeclaration-20261220-043607.json.sha256`
  (via `replay_origin.load_predeclaration`).
- `fantasy_projections/fixtures/a09c/SHA256SUMS` is verified from
  `fantasy_projections/fixtures/a09c/` and must list every other file in that
  directory (README + synthetic fold contract). The fixture MUST equal the
  deterministic `ml_counts_oof.build_synthetic_fold_fixture(players_per_date=2,
  draw_count=8, include_opportunity=False, seed=9090)` builder output, with
  `syntheticOnly=true`, `notRealEvidence=true`, `notRealOof=true` and
  `evidenceKind="synthetic_fixture_only_not_real_oof"`.
- Other active fixture/support manifests are verified from their documented
  root: `fantasy_projections/fixtures/**/SHA256SUMS`,
  `implementation/fixtures/**/SHA256SUMS`, retained
  `implementation/artifacts/**/SHA256SUMS`, and shared
  `implementation/goal-corrective-*-shared-*/**/SHA256SUMS`.
- Root-relative shared manifests are verified from their shared root. The B03a
  manifest `implementation/goal-corrective-b-shared-20261223-041941/fixtures/b03a/SHA256SUMS`
  lists `fixtures/b03a/...` and `manifest/...` relative to
  `implementation/goal-corrective-b-shared-20261223-041941/`; its root is
  recorded in `active_manifest_roots.json` here and in
  `ROOT_RELATIVE_MANIFESTS` in `fantasy_projections/fixture_integrity.py`.
- Historical frozen source manifests (`implementation/integration-source-manifest-*.json`
  for the pre-C and pre-D snapshots) and the A03a `sharedDependencies`
  references are immutable records of prior frozen bytes. They are verified
  through their own sidecars and excluded from live-source comparison with
  documented archive context (`implementation/artifacts/historical-work-archive/inventory.json`,
  B09 report; for the pre-D C-goal manifest, the preserved pre-D source bytes
  in `implementation/artifacts/main-promotion-d-20261226-163115/`). Never
  rewrite them; publish a new manifest for updated live source/fixture
  versions.
- Published historical reports/patches/archives remain immutable, including
  the A09c report that records the old digest `03e31473...`. The live fixture
  `SHA256SUMS` was repaired to `5a195946...` only after validating that the
  current fixture bytes exactly equal the deterministic builder and explicit
  synthetic markers.

## Repeatable commands

Run with the pinned environment from the project root (threads capped at 2):

```bash
PY=/home/aether/Documents/fantasy/fantasy-projections/fantasy_projections/.venv/bin/python
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2 NUMEXPR_NUM_THREADS=2
export PYTHONDONTWRITEBYTECODE=1 PYTHONPYCACHEPREFIX=/tmp/opencode/c07-pycache

# 1. Direct fixture checksum check (documented fixture root)
(cd fantasy_projections/fixtures/a09c && sha256sum -c SHA256SUMS)

# 2. A09c semantic/builder/checksum verification
"$PY" -m fantasy_projections.fixture_integrity verify-a09c

# 3. Full active fixture/support-manifest, sidecar and JSON-manifest check
"$PY" -m fantasy_projections.fixture_integrity verify

# 4. Final regeneration timing: run AFTER the last producer/fixture merge
#    (including C01/C02/C08/C10 edits that may change builder content), and
#    AGAIN after cleanup in the final tree.
"$PY" -m fantasy_projections.fixture_integrity regenerate-a09c --check
# Only if --check reports stale builder content or checksum (exit 1):
"$PY" -m fantasy_projections.fixture_integrity regenerate-a09c --write
"$PY" -m fantasy_projections.fixture_integrity verify

# 5. Verify a newly published integrated source/support manifest against main
"$PY" -m fantasy_projections.fixture_integrity verify-source-manifest \
  implementation/integration-source-manifest-<new>.json --root <main-project-root>

# 6. Publish a NEW manifest for the current live fixture state (never rewrite history)
"$PY" -m fantasy_projections.fixture_integrity manifest \
  --root <project-root> --output implementation/<new-c07-manifest>.json \
  --changed-file fantasy_projections/fixtures/a09c/SHA256SUMS
```

`regenerate-a09c --write` rebuilds the contract bytes from the deterministic
builder (frozen parameters above), refuses to touch the manifest if any other
listed entry is missing/stale, writes the fixture only if it differs from the
builder output, and replaces only the `synthetic_fold_contract.json` SHA256SUMS
entry. It never edits a checksum to bless semantically stale fixture content.
Any active stale checksum fails `verify`, `verify-a09c`, and the full test
suite explicitly.

## Files

- `active_manifest_roots.json` — machine-readable snapshot of active roots,
  root-relative overrides, historical exclusions and regeneration protocol.
- `README.md` — this contract/handoff.
- `SHA256SUMS` — checksums for the two local C07 handoff files above.
