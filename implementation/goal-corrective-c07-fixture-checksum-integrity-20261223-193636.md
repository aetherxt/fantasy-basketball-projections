# Goal-corrective C07 — Repair A09c fixture checksum and verify live manifests

- **Assignment:** C07 — Repair the known A09c fixture checksum and verify all
  active manifests ([brief](../plan/corrective-second-followup/c07-fixture-integrity.md),
  [audit](audit-followup-corrective-goal-20261223-165153.md#c07--stale-fixture-checksum-discovered-by-implementation-merge-low)).
- **Generated (UTC):** `2026-12-23T19:36:36Z` (`20261223-193636`).
- **Track (only writable workspace):**
  `/home/aether/Documents/fantasy/fantasy-projections/fantasy_projections/subagent_work/fantasy-projections-track-goal-corrective-c07-20261223-180348`
- **Frozen baseline (read-only, unchanged):**
  `/home/aether/Documents/fantasy/fantasy-projections/fantasy_projections/subagent_work/fantasy-projections-baseline-goal-corrective-c-20261223-180348`
  — `BASELINE.json` run stamp `20261223-180348`;
  `MANIFEST.sha256` SHA-256
  `0d295938a104956e41ee19c0c7dc0aa06992875be6cfeb6d9cd0e7118bc28f05`
  (306 entries verified OK); baseline DB
  `data/player-projections.sqlite3` SHA-256
  `0b3f8b7a8205bc03312904da81fcfafc675606450a8d447ca5ff39330f621987`
  (`106,127,360` bytes, matches `BASELINE.json.baselineDbSha256`) unchanged
  before/after; main raw DB SHA-256
  `a5f342656247c9b13bef61624edf07a6d06453a551af69b5c4ab7b5f8128418e`
  unchanged. No DB probe copy was needed or created.
- **Pinned Python:** `/home/aether/Documents/fantasy/fantasy-projections/fantasy_projections/.venv/bin/python`
  (Python 3.14.10), threads capped at 2
  (`OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2 NUMEXPR_NUM_THREADS=2`).
- **Focused patch:**
  `implementation/goal-corrective-c07-patch-20261223-193504.diff`
  (`106,893` bytes, SHA-256
  `cfddab674cca0a71950e04b618ac1ea6ff0b74338fd14f3144c4aa7d72e52ef1`;
  4 files: 2 new, 2 modified; excludes reports/artifacts/data/caches).
- **Shared handoff:**
  `/home/aether/Documents/fantasy/fantasy-projections/fantasy_projections/subagent_work/fantasy-projections-goal-corrective-c-shared-20261223-180348`:
  - `fixtures/c07/README.md` SHA-256 `ed850b5cd64863f0a3d774cf6cd2b9fcf47266d0b9df2a5e836b310efcefae43`
  - `fixtures/c07/active_manifest_roots.json` SHA-256 `c42aa94ea37e0abd2cead4f97f8240e2c1b3b1cf591607d0c2421c3f5d1fce6b`
  - `fixtures/c07/SHA256SUMS` SHA-256 `085cbcb6164799a289e496126ef7b00d97bc02c9edb22c50300794f40dc2b1dd` (2/2 OK)
  - `manifest/c07-fixture-integrity-manifest-20261223-193636.json` SHA-256
    `486b4f62472693036dc42305adb52e1dcd6078b820396ab5b4aba002f61dd652`
    (`87,634` bytes; sidecar `.sha256` SHA-256
    `8fd63cfc3279c23621854803d8b897a3337bb8666daf5481834f9d99c76b05b2`,
    raw-file sidecar verified OK)
- **Activation/defaults:** No production module, default forecast, scoring
  weight, constraint, activation state, schema/migration, retention or refresh
  behavior changed. All challengers remain inactive; released default remains
  active. No main/plan/shared-existing edits.

## 1. Scope and checksum policy implemented

Added `fantasy_projections/fixture_integrity.py` (standalone CLI/API module;
does not import optional ML modules until A09c builder validation is needed)
and `fantasy_projections/test_fixture_integrity.py`:

- **Raw-file vs canonical semantics:** SHA256SUMS entries and ordinary
  `.sha256` sidecars use raw-file SHA-256; the documented Part I task 5
  predeclaration sidecar is explicitly canonical-JSON SHA-256
  (`CANONICAL_SIDECARS`). Wrong-semantics matches are diagnosed, never
  accepted.
- **Active manifest verification:** verifies every active/discoverable
  `SHA256SUMS` from its documented root: `fantasy_projections/fixtures/**`,
  `implementation/fixtures/**`, retained `implementation/artifacts/**`,
  shared `implementation/goal-corrective-*-shared-*/**`, and historical
  checkpoint/verification directories. Missing files, digest mismatches,
  malformed lines, duplicate entries, path traversal and (for A09c) unlisted
  files all fail explicitly with structured problem codes and exit code 1.
- **Root-relative manifests:** `resolve_manifest_root` uses explicit
  documented policy for
  `implementation/goal-corrective-b-shared-20261223-041941/fixtures/b03a/SHA256SUMS`
  (root `implementation/goal-corrective-b-shared-20261223-041941`, verified
  5/5) plus a documented shared-root inference for `fixtures/<id>/SHA256SUMS`
  entries prefixed `fixtures/`, `manifest/` or `contract/`.
- **A09c deterministic identity validation:** compares the persisted fixture
  bytes exactly with
  `build_synthetic_fold_fixture(players_per_date=2, draw_count=8,
  include_opportunity=False, zero_stat=None, seed=9090)` ->
  `build_synthetic_fold_contract`, recomputes canonical builder/exposure
  hashes, checks counts, warning text and explicit
  `syntheticOnly/notRealEvidence/notRealOof/evidenceKind` markers,
  `schemaVersion`, `fixtureVersion`, `featureVersion`,
  `featureContractVersion` (`pit-ml-features-2`), and current primary
  `scoringVersion` (`37f110a6426b573b`). It also enforces the complete A09c
  file set (README + contract) in `SHA256SUMS`.
- **Safe regeneration rule:** `regenerate-a09c --write` refuses non-synthetic
  builder output, validates every other listed file before touching the
  manifest, replaces fixture bytes only when they differ from the canonical
  deterministic builder serialization, and replaces only the
  `synthetic_fold_contract.json` digest in `SHA256SUMS`. It cannot edit a
  checksum to bless stale/tampered fixture content.
- **Live-source manifests and historical exclusions:** newly published
  `implementation/integration-source-manifest*.json` files (not in the
  historical exclusion registry) are verified against actual source/support
  files, counts and canonical tree hashes via `verify-source-manifest` / full
  verify. The three pre-C frozen source manifests and A03a's three
  `sharedDependencies` references are excluded from live-source comparison
  only with documented immutable archive context
  (`implementation/artifacts/historical-work-archive/inventory.json`, B09
  report; main verification found all 3 dependency digests in the archive
  inventory). Their own sidecars remain verified and unchanged.
- **New manifest publication:** `manifest` CLI writes a new versioned C07
  fixture-integrity manifest plus raw `.sha256` sidecar; historical manifests
  are never rewritten.

## 2. Reproduction before/after

### Before (main and frozen baseline)

Command run in `fantasy_projections/fixtures/a09c/`:

```text
README.md: OK
synthetic_fold_contract.json: FAILED
```

- Listed stale digest: `03e31473ccacac484eaa2fae6e3a8c5d49c4ab98120d79ec2da5a12c7bf145c6`
- Actual fixture raw digest: `5a19594692b32697a782f34a2f37c9dc7fa7892712e7ab6b23d48ab1e9358f99`
- Embedded `builderContentSha256`: `72f9f5621d9af17d2d1a629438ea560925e1d16701e41a458c0ec6ac4ce7b59c`
  (differs from original A09c report's `aa0a1813...` because B03a updated
  synthetic provenance/origin-universe fields and the published fixture bytes,
  but did not update the sibling `SHA256SUMS`).
- Rebuilding the contract with the current deterministic builder produced
  byte-for-byte identical 7,660-byte JSON (`parsed equal True`,
  `bytes equal True`; raw digest `5a195946...`), confirming the fixture bytes
  are current, not semantically stale. `SHA256SUMS` itself was stale.

Read-only main verification using the new module (before merging the patch)
exited 1 with only the known stale entry:

```text
ok False
problems: a09c_fixture_integrity_failed ['stale_fixture_checksum'];
          sha256sums_manifest_failed fantasy_projections/fixtures/a09c/SHA256SUMS ['manifest_entry_mismatch']
counts: 27 SHA256SUMS manifests, 266/267 entries verified;
        21/21 sidecars verified; 2/2 JSON manifests valid;
        1 root-relative manifest verified (B03a 5/5 from documented shared root);
        0 live new source manifests; 6 documented historical exclusions
```

### After (track with patch)

`(cd fantasy_projections/fixtures/a09c && sha256sum -c SHA256SUMS)`:

```text
README.md: OK
synthetic_fold_contract.json: OK
```

`python -m fantasy_projections.fixture_integrity verify-a09c` exit 0:
`ok=True`, `problemCodes=[]`, `checksumMatch=True`, listed/actual digest
`5a19594692b32697a782f34a2f37c9dc7fa7892712e7ab6b23d48ab1e9358f99`,
`expectedContractSha256` equal, `builderContentSha256=72f9f562...`,
`exposureFixturesContentSha256=6f0e4e2be02dbac9e6efb306e44dc7aca4f8c21adadc27086e69b694e70a1c62`,
all synthetic/non-real flags true, counts `caseCount=186`, `outcomeCount=62`,
`revisionRowCount=62`, `exposureFixtureCount=186`.

Regeneration dry run / write on the track:

```text
--check exit 1:
needsRegeneration=True, contractBytesChanged=False, checksumChanged=True,
oldListedSha256=03e31473..., newListedSha256=5a195946...,
oldContractSha256=newContractSha256=5a195946...,
old/new builderContentSha256=72f9f562...
--write exit 0:
contractBytesChanged=False, checksumChanged=True,
changedFiles=['SHA256SUMS'], after.ok=True
```

The fixture JSON and README bytes were untouched; only the contract line in
`SHA256SUMS` changed (`SHA256SUMS` SHA-256 changed
`ce7acea21712978c298f8bd8c4bc418153502c61df2465d697c83e216fcf7e6f` ->
`8d6be181e31af3757f7904e80415a4275fec61f8a6961cc19464984679bfb6b0`).

`python -m fantasy_projections.fixture_integrity verify` in the track exited
0: 18 SHA256SUMS manifests / 87/87 entries verified, 15/15 sidecars verified
(including canonical Part I task 5 sidecar), 2/2 JSON fixture manifests valid,
0 live new source manifests, 6 documented historical exclusions. The track is
a partial baseline copy without `implementation/artifacts/` and
`implementation/goal-corrective-b-shared-*`; main verification above covered
the 27 manifests including root-relative B03a and archive inventory context.

## 3. Changed / regenerated files

| File | Change | Bytes / SHA-256 |
| --- | --- | --- |
| `fantasy_projections/fixture_integrity.py` | New verification/regeneration/CLI module and policy registry. | 71,524 / `32995d71cad54839d481954861dcb30ea0c66e2167b62cb732f553a31f2b09a7` |
| `fantasy_projections/test_fixture_integrity.py` | New 14-test regression suite (live fixture, stale checksum, stale builder content replacement, unlisted/missing files, root-relative roots, sidecar semantics, live source manifest, manifest+sidecar CLI). | 31,467 / `a4e7c4a16ae5c55e846049a52b143c12fb4ca485adef11e1fb0a763e6f1d5bfd` |
| `fantasy_projections/test_ml_counts_oof.py` | Added `hashlib` import and call to full `fixture_integrity.verify_a09c_fixture` in `test_fixture_contract_file_matches_builder_if_published`, so the count-head suite itself fails on stale active fixture checksum. | 105,140 / `236fd9aae36f91f4a7f19ca0228f519969a8d7fc9755a2e9919ceab2f7507f71` |
| `fantasy_projections/fixtures/a09c/SHA256SUMS` | **Regenerated:** replaced only stale `synthetic_fold_contract.json` digest with validated actual digest; README entry unchanged. | 171 / `8d6be181e31af3757f7904e80415a4275fec61f8a6961cc19464984679bfb6b0` |
| `fantasy_projections/fixtures/a09c/synthetic_fold_contract.json` | **Unchanged** (already exactly deterministic builder output). | 7,660 / `5a19594692b32697a782f34a2f37c9dc7fa7892712e7ab6b23d48ab1e9358f99` |
| `fantasy_projections/fixtures/a09c/README.md` | **Unchanged.** | 4,970 / `af2f8cbd418cf295fbceafdb6862092a5560fd6e0c5ed50a3608315d6a5025ca` |

Historical report `implementation/goal-corrective-a09c-nonshooting-count-oof-20261222T175429Z.md`,
existing integration source manifests, archived shared files and all other
historical checksums/sidecars remain byte-for-byte unchanged. New shared
handoff files were created only under `shared/fixtures/c07/` and
`shared/manifest/c07-*`.

## 4. Verification commands and results

All commands used the pinned venv and thread caps above from the track unless
noted.

| Check | Command | Result |
| --- | --- | --- |
| Compile | `python -B -m py_compile fantasy_projections/fixture_integrity.py fantasy_projections/test_fixture_integrity.py fantasy_projections/test_ml_counts_oof.py` | **PY_COMPILE_OK** |
| Direct fixture checksum | `(cd fantasy_projections/fixtures/a09c && sha256sum -c SHA256SUMS)` | **README.md OK; synthetic_fold_contract.json OK** |
| A09c semantic/builder check | `python -B -m fantasy_projections.fixture_integrity verify-a09c` | exit 0, `ok=True`, listed = computed = builder-generated `5a195946...`, flags/versions/counts verified |
| Full live manifest check (track) | `python -B -m fantasy_projections.fixture_integrity verify` | exit 0; 18 manifests 87/87 OK; 15/15 sidecars OK; 2/2 JSON manifests OK; 6 historical exclusions documented |
| Read-only main pre-merge check | `python -B -m fantasy_projections.fixture_integrity verify --root /home/aether/Documents/fantasy/fantasy-projections` | exit 1 as expected before merge; only stale A09c checksum; 27 manifests 266/267; B03a root-relative 5/5; 21/21 sidecars; 2/2 JSON manifests; archive inventory context present for all 3 A03a refs |
| Regeneration check/write | `python -B -m fantasy_projections.fixture_integrity regenerate-a09c --check` then `--write` | check exit 1 (`needsRegeneration=True`, contract bytes unchanged, checksum stale); write exit 0, `changedFiles=['SHA256SUMS']`, after verification OK |
| New tests | `python -B -m unittest -v fantasy_projections.test_fixture_integrity` | **Ran 14 tests — OK** |
| Targeted contract suite | `python -B -m unittest -v fantasy_projections.test_fixture_integrity fantasy_projections.test_checksums fantasy_projections.test_ml_counts_oof fantasy_projections.fixtures.pit_revision.test_contract fantasy_projections.fixtures.pit_cutoff.test_contract` | **Ran 70 tests in 79.008s — OK** |
| Full suite | `FANTASY_PROJECTIONS_BASELINE_DB=/home/aether/Documents/fantasy/fantasy-projections/data/backups/player-projections-main-backup-20261221-022627.sqlite3 python -B -m unittest $(ls fantasy_projections/test_*.py \| sed 's#/#.#g; s#\.py$##')` | **Ran 1173 tests in 1068.625s — OK (skipped=2)**, exit 0 |
| Known skips | `python -B -m unittest -v fantasy_projections.test_ml_components_real fantasy_projections.test_ml_scoring_line` | Ran 22 tests — OK (skipped=2): only stale legacy `pit-ml-features-1` real-head artifact checks (`RealComponentsIntegrationTests.setUpClass` and `test_real_components_export_independent_minute_rescore`) requiring a `pit-ml-features-2` rebuild |
| Patch apply check | `patch -p1 --dry-run` then `patch -p1` on a temp baseline copy; `cmp` 4 files | **APPLY_OK**; all 4 files matched track byte-for-byte; temp copy removed |
| Shared manifest | `python -B -m fantasy_projections.fixture_integrity manifest --root . --output <shared>/manifest/c07-fixture-integrity-manifest-20261223-193636.json --generated-at 2026-12-23T19:36:36Z --changed-file ...` | exit 0; `ok=True`; manifest SHA-256 `486b4f62...`; raw sidecar verified OK |
| Shared fixture checks | `(cd <shared>/fixtures/c07 && sha256sum -c SHA256SUMS)` and `(cd <shared>/manifest && sha256sum -c c07-fixture-integrity-manifest-20261223-193636.json.sha256)` | both OK |
| Baseline preservation | `sha256sum -c MANIFEST.sha256` in baseline; DB hashes before/after; main DB hash before/after | baseline 306/306 OK; baseline DB `0b3f8b7a...` unchanged; main DB `a5f34265...` unchanged |
| Cleanup | remove `/tmp/opencode/c07-*` and track `__pycache__`/`.pyc`; verify none remain | clean; no DB probe copies existed |

## 5. Manifest / checksum verification evidence

- **Active fixture packages:** Every existing SHA256SUMS under
  `fantasy_projections/fixtures/` verifies from its own directory; A09c now
  2/2 with complete file-set enforcement. `pit_revision` and `pit_cutoff`
  fixture contract tests (including their own SHA256SUMS completeness tests)
  passed.
- **Support manifests (main read-only check):** 27/27 `SHA256SUMS` manifests
  discovered; 266/267 entries verified before merge with the sole failure
  being A09c's stale digest; all 21 `.sha256` sidecars verified under explicit
  semantics; both JSON fixture manifests (`task11a/manifest.json` 6/6 entries,
  `a03a/export_manifest.json` model fixture) verified. Root-relative B03a
  `fixtures/b03a/SHA256SUMS` verified 5/5 from
  `implementation/goal-corrective-b-shared-20261223-041941/`.
- **Historical exclusion context:** Three immutable
  `implementation/integration-source-manifest-*.json` snapshots are excluded
  from live-source comparison with documented archive context and verified
  through their raw self-sidecars; A03a's three `sharedDependencies` digests
  are excluded with documented archive context and all three were found in
  `implementation/artifacts/historical-work-archive/inventory.json` on main.
- **New live source/support manifest check:** `verify-source-manifest` and
  full `verify` auto-discover any new (non-historical)
  `implementation/integration-source-manifest*.json` and check every
  source/support file digest, byte count and canonical tree hash against the
  actual tree; tamper/missing/tree-hash regressions are covered in
  `test_fixture_integrity.py`.
- **Full-suite enforcement:** `test_fixture_integrity.LiveProjectFixtureIntegrityTests`
  runs the full live verification as part of the ordinary suite, and
  `test_ml_counts_oof` additionally checks the A09c package; a stale active
  fixture checksum can no longer be silently accepted by full integration.

## 6. Limitations / blockers (recorded separately from the fix)

1. **Final checksum regeneration timing (integration dependency, not a
   blocker to this slice):** C01/C02/C08/C10 producer/fixture changes are not
   merged in the baseline used here. They can change
   `ml_features.make_case_input_provenance` and therefore the deterministic
   A09c builder content/contract bytes. The current fixture is verified
   against the current baseline builder; after the last producer/fixture merge
   the coordinator must run
   `python -m fantasy_projections.fixture_integrity regenerate-a09c --check`
   (and `--write` only if stale), then `verify`, and publish a new manifest.
2. **Main still contains the pre-C07 stale A09c SHA256SUMS until this patch
   is applied.** Per instructions main was left read-only; the read-only main
   check documents exactly that single active mismatch. Full integration must
   not leave it as a merge note.
3. **Track copy is partial:** the frozen baseline copy omits
   `implementation/artifacts/` (including the historical archive inventory)
   and `implementation/goal-corrective-b-shared-*`. Root-relative B03a and
   archive inventory verification were therefore exercised read-only against
   main (5/5 and 3/3 respectively); the shared manifest generated from the
   track records `foundInHistoricalArchiveInventory=None` for the documented
   archive context because the inventory is absent from that copy.
4. **No real OOF evidence changed:** A09c remains synthetic contract-only
   (`syntheticOnly/notRealEvidence/notRealOof=true`) and is never real
   evidence. Missing genuine earlier-fold OOF/source inputs remain the active
   real-evidence blockers recorded elsewhere; C07 neither creates real
   evidence nor activates any candidate.

## 7. Integration handoff

1. Apply `implementation/goal-corrective-c07-patch-20261223-193504.diff`
   from the main project root (`patch -p1 < ...`); reconcile the tiny
   `test_ml_counts_oof.py` import/assertion hunk if another assignment changed
   the same test file.
2. Run after the **last** merge of producer/fixture changes (C01/C02/C08/C10
   etc.) and again after cleanup in the final main tree:

```bash
PY=/home/aether/Documents/fantasy/fantasy-projections/fantasy_projections/.venv/bin/python
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2 NUMEXPR_NUM_THREADS=2
(cd fantasy_projections/fixtures/a09c && sha256sum -c SHA256SUMS)
"$PY" -m fantasy_projections.fixture_integrity regenerate-a09c --check
# only if check reports stale builder content or checksum:
"$PY" -m fantasy_projections.fixture_integrity regenerate-a09c --write
"$PY" -m fantasy_projections.fixture_integrity verify
# verify the newly generated integrated source/support manifest against main:
"$PY" -m fantasy_projections.fixture_integrity verify-source-manifest \
  implementation/integration-source-manifest-<final>.json \
  --root /home/aether/Documents/fantasy/fantasy-projections
```

3. Publish a **new** manifest (do not rewrite historical
   `integration-source-manifest-*` snapshots). Coordinator/verifier may use
   the shared C07 manifest as the reference verification result and the
   shared `fixtures/c07/README.md` / `active_manifest_roots.json` as the
   machine-readable policy/handoff.
4. Preserve historical report/patch/archive checksums: the old A09c report
   keeps `03e31473...`; the repaired live `SHA256SUMS` records `5a195946...`
   only after deterministic builder/semantic validation. No candidate
   activation or default/scoring changes were made.
