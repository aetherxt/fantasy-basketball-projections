# A09c synthetic fixture fold-artifact bundle (NOT real OOF)

Path: `implementation/fixtures/a09c_fixture_artifacts/`

> **SYNTHETIC CONTRACT FIXTURE ARTIFACTS ONLY — NOT REAL OOF EVIDENCE.**
> Generated from `ml_counts_oof.build_synthetic_fold_fixture(...)` (synthetic
> cases/outcomes/revision rows/A09a-compatible exposure fixtures). The bundle
> manifest marks `syntheticOnly=true`, `notRealOof=true`, `notRealEvidence=true`,
> `evidenceKind="synthetic_fixture_only_not_real_oof"`. Every artifact is
> rejected by `load_fold_artifact(..., require_authoritative=True)` and
> `verify_fold_bundle(..., require_authoritative=True)`. Do not import into a
> production DB or count toward real coverage/release gates.

## Files and checksums

- `bundle_manifest.json` — 407,780 bytes; raw SHA-256
  `718969c8380af6a6c00b760a184ee578a8920650084af04593df7be8fd2dd3e1`;
  self-hashed canonical `manifestSha256`
  `9f25653ec27489bcf5410b70835a9a3dfb3f75dd98c024b7192ea48df2f0fcb2`;
  `status=fitted`, `artifactCount=6`, `foldCount=6`.
- `SHA256SUMS` — 1,683 bytes; raw SHA-256
  `2f4a39e907f3783b4f9a3c2fdd2a3e9816caf0e8093fbec9efffa5e1c0a347cc`;
  19 listed files verified OK (`sha256sum -c SHA256SUMS`).
- Per-fold artifact raw manifest-file SHA-256 / canonical manifestSha256 /
  fitManifestSha256:
  - fold 1: `37bde8e3c987a07361ba7a00462af334b47d4e68a7a309796e2f6fb7500491f2` /
    `b96a0d47d11ce9f675e4f0b28384d92ca425bdea8be59a530a66037862b94de9` /
    `7bb028780ac8282737800aa8c7c80818bf39e54efced023e40ee5978efbae1c5`
  - fold 2: `e3c5e869848254bc523520376f717efa435952d0d6a13e8498a308f37fa3de39` /
    `3b3d9cf3a18a40b445591399450055c30a3d53bb21dc9a421d3cb8cf7d331dd1` /
    `59883ea1fa572ef5316cce914ac252b1094c569dd34484d2bb25de9d5b118c38`
  - fold 3: `847bf4174b1db15ca2564c12cdcf40435914911a94bacc14b89e8f116d134dd1` /
    `f8d9cf43b9d79c2454f466af8e0d4816db44ee3504320e026de5bbb4621143ca` /
    `b85611ce9a67daab479b743c0ca67e75cac1426101720f29452b27bdbf05ff7b`
  - fold 4: `2cddcef32df56ebd59a708230a12659960cbe43d8beb76c9dcb066bc4bb4f440` /
    `610be3f2c1b67af8c99d26bcd97b9a361c6af5e78517dcf5e846df526a9a7d4a` /
    `0bf7b6ab72c6ca1756a6060e081a1884203cc48cae6cd4d8d7521a522472be89`
  - fold 5: `9b1d3c3780f5991571e6b5b474ae02833238a5124b5738958b4f57d71a02eefe` /
    `f1ccee23073739073e877eafb4db158ab0bb852ac5c4ea351e2c821b16b47d32` /
    `23df68678f8de093c4b7b59d92f5992f03d88efc4e120d5da6c2790f10991343`
  - fold 6: `4e1ad963378a71a23d116d9e61975951efcd47bdb84a2798914abe1e41e9b807` /
    `2aa05df136b30c0474b7698e2910c59f9aa076f0455c748dce9293ae194eb55f` /
    `a227d09a1e7dab8171d424516ddc0ae0bf86301a472259d4ed7ed0229a9263e5`

## Generation and verification

Generated with synthetic fixture (`players_per_date=2`, `draw_count=8`,
`include_opportunity=False`) and tiny contract-fit settings (`max_iter=2`,
`min_samples_leaf=2`, grid `max_leaf_nodes=3/min_samples_leaf=2`, shape grid
`2,10,inf`, `earlier_oof_folds=2`, fixed execution/generated timestamps
`2026-12-22T00:00:00+00:00`, `synthetic_only=True`). Reproduce from track root
with the pinned venv/thread caps:

```bash
OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2 NUMEXPR_NUM_THREADS=2 \
  /home/aether/Documents/fantasy/fantasy-projections/fantasy_projections/.venv/bin/python - <<'PY'
import math
from pathlib import Path
from fantasy_projections import ml_counts_oof as mo, ml_replay as mr
fx = mo.build_synthetic_fold_fixture(players_per_date=2, draw_count=8)
mo.fit_fold_count_oof_bundle(
    fx["cases"], fx["outcomes"],
    output_dir=Path("implementation/fixtures/a09c_fixture_artifacts"),
    revision_store=fx["revisionStore"],
    exposure_fixtures=fx["exposureFixtures"],
    scoring_weights=mr.PRIMARY_WEIGHTS, seed=20261220,
    hgb_params={"max_iter": 2, "min_samples_leaf": 2},
    hgb_grid=({"max_leaf_nodes": 3, "min_samples_leaf": 2},),
    shape_grid=(2.0, 10.0, math.inf), earlier_oof_folds=2,
    exposure_samples=8, synthetic_only=True,
    execution_timestamp="2026-12-22T00:00:00+00:00",
    generated_at_utc="2026-12-22T00:00:00+00:00", overwrite=True)
PY
cd implementation/fixtures/a09c_fixture_artifacts && sha256sum -c SHA256SUMS
```

Verify/load from Python:

```python
from fantasy_projections import ml_counts_oof as mo
verified = mo.verify_fold_bundle("implementation/fixtures/a09c_fixture_artifacts")
assert verified["syntheticOnly"] and verified["notRealOof"]
# require_authoritative=True rejects the synthetic bundle explicitly.
```

## Synthetic per-fold coverage summary

All six folds fit strictly earlier evidence only (`status=fitted`):
training outcomes/cases 14/42 (fold 1), 18/54 (fold 2), 24/72 (fold 3),
30/90 (fold 4), 50/150 (fold 5), 54/162 (fold 6); each fold scored 18/18
synthetic validation cases with component validation passing, empty
opportunity table => explicit per-minute fallback, and validation A16a
scoring/integer bounds checks passing. These numbers are synthetic contract
coverage only, **not** real-data or predictive evidence.
