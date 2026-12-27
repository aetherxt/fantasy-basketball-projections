# C25 — Authoritative training-label source snapshot and fallback binding

**Goal:** second post-merge corrective goal, run stamp `20261223-180348`
**Assignment:** C25 (`plan/corrective-second-followup/c25-training-label-source-binding.md`)
**Completed UTC:** `2026-12-24T08:26:51Z`
**Track:** `fantasy_projections/subagent_work/fantasy-projections-track-goal-corrective-c25-20261223-180348`
**Shared artifacts:** `fantasy_projections/subagent_work/fantasy-projections-goal-corrective-c-shared-20261223-180348`
**Patch:** `implementation/goal-corrective-c25-patch-20261224-082651.diff` (SHA-256 `f7f32ce624abd8c69529dd99e1eee83be2c3705e5da7878f7be5c4010848ad6d`)

## Scope

C25 makes real/authoritative training labels traceable to actual retained
outcome revision records (or a checked frozen source manifest) through
`ml_features`/`ml_replay`, and prevents the no-revision-store fallback from
manufacturing authority from unbound outcome dicts. It validates caller-supplied
training-label snapshots before fit use and binds snapshot/revision/body/
observation/availability/quality/scoring/scope/case membership into fit
artifact manifests. It preserves scoring/defaults/constraints/inactive state;
no activation, real training, real OOF validation or default model change was
performed and no main/plan files were edited.

## Baseline hashes

| Artifact | SHA-256 |
| --- | --- |
| Baseline DB (`baseline/.../data/player-projections.sqlite3`, symlinked by track) | `0b3f8b7a8205bc03312904da81fcfafc675606450a8d447ca5ff39330f621987` |
| Track DB after work (unchanged) | `0b3f8b7a8205bc03312904da81fcfafc675606450a8d447ca5ff39330f621987` |
| Baseline `ml_replay.py` | `e856c13ff7b2be2be3d483ddfcb5db6fa7e6ff64de924dd93dfc50259898b7e6` |
| Baseline `ml_features.py` | `4dccdf4b72841fe574c09e96e946eeccdc50ed5be3300fdfd2126385f38d01d5` |
| `plan/next-model-improvements.md` (unchanged) | `4be4d68565b7d3b95990f45347c1b4dd916f9d2cb600454d2fe325997d0c9ac8` |

## Reproduction before/after

**Before (baseline/audit defect):** first coherent synthetic outcome from
`ml_counts_oof.build_synthetic_fold_fixture(players_per_date=1)` with
`revisionId`, `revisionProvenance`, `authoritative`, `diagnosticOnly`, revision/
source contract fields and source flags stripped except claimed
`revisionKnownFrom`; calling
`_fallback_training_label_snapshot(... require_authoritative=True)` returned
`authoritative=True`, one selected outcome, and an aggregated
`appearance_revisions` input with `evidenceQuality='recorded_observation'`
available `2025-10-28T12:00:00+00:00` — invented authority from an unbound dict.

**After (track):**

```
fallback auth snapshot: False [] {'candidateOutcomeCount': 1,
'legacyOutcomeFallbackCandidateCount': 1, 'unboundOutcomeRejectedCount': 1,
'missingAuthoritativeTrainingLabelSourceCount': 1,
'missingSourceRevisionIdCount': 1,
'missingSourceRevisionProvenanceCount': 1, 'includedOutcomeCount': 0,
'authoritativeIncludedOutcomeCount': 0, 'diagnosticFallbackOnly': 1}
diagnosticCohort outcomeCount 1; sourceKind diagnostic_unbound_outcomes;
inputs []; no recorded_observation in serialized snapshot;
validate(...require_authoritative=False) valid=True authoritative=False
diagnosticOnly=True unboundOutcomeFallback=True.
```

`require_authoritative=True` now yields zero primary/authoritative labels with
precise reasons (`missing_source_revision_id`,
`missing_source_revision_provenance`,
`unbound_outcome_dict_no_retained_source_binding`); non-authoritative legacy
fallback remains diagnostic-only (`realTrainingAuthority=False`,
`realOofValidation=False`, unknown/date-level quality, diagnostic time limit,
score evidence labels). A valid retained-store snapshot (recorded timestamps,
3 rows in test) validates `valid=True authoritative=True sourceBindingVerified=
True`, and an edited outcome with a rehashed snapshot summary is rejected
(`training_label_outcome_payload_hash_mismatch`,
`training_label_outcome_source_row_mismatch`).

## Changed files / functions / schema / API

### Core source files

`fantasy_projections/ml_features.py` (SHA-256
`0bd91d450b1169ef6c82038feab2c6fa0879dc3e22d1692901c39ac5b66839c5`)

- New contract constants: `TRAINING_LABEL_SOURCE_CONTRACT_VERSION =
  "c25-training-label-source-1"`,
  `TRAINING_LABEL_SOURCE_MANIFEST_VERSION =
  "c25-training-label-source-manifest-1"`,
  `TRAINING_LABEL_OUTCOME_DIGEST_VERSION = "c25-outcome-payload-digest-1"`,
  authoritative source table set. Snapshot wire version stays
  `pit-ml-training-label-snapshot-1` with mandatory C25 source contract for
  authority; old snapshots lacking it are rejected with explicit reasons.
- `OutcomeRevisionStore`/`collect_outcome_revisions`: validates row/body
  identity, recorded/date-only/blank/invalid known-from/known-until intervals,
  source table, duplicate revision identity conflicts; adds
  `sourceObservationId`, `revisionBodySha256`/`sourceIssues`/
  `rowFixtureMarkers`, `sourceFixtureMarkers`/`sourceEvidenceKind`/
  `source_kind`/`source_validation_issue_counts`, optional `connection`, and
  extended summary; C02 fixture markers force diagnostic source.
- New helpers: `c25_collect_fixture_markers`, `c25_outcome_payload`/
  `c25_outcome_payload_sha256`, `c25_scoring_identity`, `c25_label_value`
  (A17/C10a-compatible status/value), `c25_validate_revision_fields`,
  `c25_source_manifest_digest`, `build_training_label_source_manifest`,
  `validate_training_label_source_manifest`,
  `filter_training_label_snapshot_subset`, `c25_snapshot_sha256`, optional
  C09 completion helpers `_c25_final_completion_status`/`_c25_completion_blocks`.
- `build_training_label_snapshot(..., evidence_kind=None, source_verifier=None,
  retained_source=None)`: produces source-bound snapshots with per-outcome
  binding entries (`revisionId`, `revisionBodySha256`, `sourceObservationId`,
  `rowBody`, identity, known interval, quality/authority, fixture flags,
  outcome payload digest, scoring version/weights hash, labelStatus/labelValue,
  league/season), snapshot core hash, inputs/max availability recomputation,
  scoring/scope identity, fixture diagnostic disposition, optional C09
  completion exclusion (`completionBlockedExcluded`). Supports frozen source
  manifests. Preserves provisional/date-only/DNP cohorts and existing snapshot
  fields for compatibility.
- `validate_training_label_snapshot(snapshot, *, fit_cutoff=None,
  training_cases=(), scoring_weights=None, source=None, verifier=None,
  require_authoritative=False, allow_diagnostic=True, expected_league=None,
  expected_season=None, context=...)`: independently recomputes cutoff/member
  set/hash/source row+revision+observation/outcome payload/source
  reconstruction/quality/availability/scoring config+value/scope/inputs+max
  availability/authority/training-case membership, validates optional external
  store/manifest/verifier, rejects legacy/missing binding, fixture relabeling,
  duplicates and stale rehashed payloads; returns provenance result and raises
  with `.training_label_validation` when authoritative validation fails.

`fantasy_projections/ml_replay.py` (SHA-256
`0f8b4f176d423bd627ef2ae4b01c84d5fa5255af9c2fae8ba840323e36c99f75`)

- `_fallback_training_label_snapshot` rewritten diagnostic-only: never
  authoritative/`recorded_observation`, never invents revision ID from outcome
  ID, precise rejection reasons/counts, empty primary when
  `require_authoritative=True`, explicit diagnostic snapshot with time limit
  and score evidence labels otherwise; fixture markers preserved.
- `_make_corrected_fit_manifest` validates snapshot + training cases and writes
  C25 fit manifest binding fields (`trainingLabelSnapshotVersion`,
  `trainingLabelSnapshotSha256`, `trainingLabelSourceContractVersion`,
  `trainingLabelSourceKind`, `trainingLabelSourceEvidenceKind`,
  `trainingLabelBinding`, `trainingLabelRevisionMembershipSha256`,
  `trainingLabelScoringVersion`, `trainingLabelScoringWeightsSha256`,
  `trainingLabelCaseIdsSha256`, `trainingLabelComputedValuesSha256`,
  `trainingLabelValidation`). Binding includes exact
  outcome/revision/body/case/computed-value hashes, scoring identity,
  league/season, source manifest hash, subset view marker, authority/diagnostic
  flags/reasons.
- `build_corrected_fit_manifest` new kwargs `label_source`, `source_verifier`,
  `evidence_kind`, `expected_league`, `expected_season`; validates caller
  snapshot (and `revision_store`/label source/verifier) before producing a
  manifest; raises for invalid/non-authoritative real use.
- New public `validate_training_label_snapshot` alias and
  `validate_fit_manifest_label_binding(manifest, *, snapshot=None,
  fit_cutoff=None, scoring_weights=None, training_cases=(), source=None,
  verifier=None, require_authoritative=False, context=...)`; rejects missing/
  stale/incompatible binding and returns `.label_binding_validation` on error.
- `run_corrected_replay` validates snapshot and fit label binding before fit/
  scoring (including retained source when supplied); `_fit_manifest_for_block`/
  `_group_block` thread scoring weights + label source; old incompatible real
  artifacts rejected with reasons.

### Consumer fixture-compatibility shims (non-promoting only)

- `ml_shooting.py` (SHA-256
  `15270607fe178f6a45488c7a31a886fecd5e36a023d9772e002df988955c1909`):
  explicit synthetic-only no-store diagnostic fixture fallback keeps existing
  synthetic CLI/bundle tests functional while never claiming authoritative
  labels; real/no-store unbound outcomes remain blocked
  (`non_authoritative_training_labels`).
- `ml_minutes_oof.py` (SHA-256
  `28445e5f85763edaddf11fed49a280430bc4bddbb2a7e84793582a53bed651ab`):
  `extract_fold_training_membership` validates caller snapshots and refuses
  authoritative unbound outcome fallback unless explicit synthetic diagnostic
  fallback is requested by synthetic evidence kind; tuning propagates the flag.
- `ml_counts_oof.py` (SHA-256
  `247eb24b1b12229040bb4114e81128cf30ed01e6bb1ecde84c894ee72d9b0ea0`):
  synthetic-only no-store fixture fallback uses diagnostic snapshot and builds
  non-authoritative fit manifest; real `require_authoritative` keeps refusing
  zero rows/unbound labels.

### Tests / fixtures

- New `fantasy_projections/test_c25_training_label_source_binding.py`
  (SHA-256 `c6fb1f12f45e839a812c32b8a1f544b3a14a6301c27dc2aa7fe2c61b777284e3`):
  14 tests covering audit reproduction, missing source ID/claimed authority,
  edited outcome + rehashed summary, missing/stale/mismatched revision/body/
  identity/observation, unknown/date-only/future/same-cutoff prior revision,
  two scoring versions, duplicates, unverified discipline, fixture diagnostic/
  relabel rejection, valid source-backed snapshot + fit manifest binding +
  training case mismatch/legacy manifest rejection, frozen source manifest +
  verifier seam, C09 completion gate, split/features authority refusal, and
  direct/forest/counts/minutes/shooting refusal.
- `test_ml_ensemble_fit_ledger.py` (SHA-256
  `d8936b51b22f7f19cf4693ce9d4dd0e6d1a71a6583be5de383d07fb792506ec1`) and
  `test_ml_ensemble_evidence.py` (SHA-256
  `b0ed76bbf1fbcdb1136b94e44aa09a7c294dd05b771213a066bf4de2754582ac`): B04/
  ensemble contract fixture helpers now construct a retained synthetic source
  store for split-manifest label binding instead of relying on removed unbound
  fallback authority; test assertions/semantics unchanged.
- `fixtures/goal_corrective_b03b/origin_universe_fixture.json` (SHA-256
  `c8684b2861fb45a24678fb3167e63c7b22053f9ca613d1fa1c55f08e08e2f9a4`):
  expected `outcomeAttachmentManifestSha256` updated to
  `846711d0a7445cf2a0a09830056e5ef269220dd8a2ed2c043dd393ae10ca3a2b` because
  corrected split fit manifests now include C25 label binding fields.

## Commands and results

Environment for all Python commands: pinned
`/home/aether/Documents/fantasy/fantasy-projections/fantasy_projections/.venv/bin/python`,
`OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2
NUMEXPR_NUM_THREADS=2 PYTHONDONTWRITEBYTECODE=1`, cwd track root.

1. **Syntax compile**

```
python -m py_compile fantasy_projections/ml_features.py fantasy_projections/ml_replay.py \
  fantasy_projections/ml_shooting.py fantasy_projections/ml_minutes_oof.py \
  fantasy_projections/ml_counts_oof.py fantasy_projections/test_c25_training_label_source_binding.py
```

Result: exit 0.

2. **Focused C25 tests**

```
python -m unittest fantasy_projections.test_c25_training_label_source_binding -v
```

Result: **Ran 14 tests — OK** (all 14 pass).

3. **Targeted related suite**

```
python -m unittest fantasy_projections.test_c25_training_label_source_binding \
  fantasy_projections.test_ml_corrected_dataset fantasy_projections.test_ml_shooting_oof \
  fantasy_projections.test_ml_minutes_oof fantasy_projections.test_ml_counts_oof \
  fantasy_projections.test_ml_ensemble_evidence fantasy_projections.test_ml_ensemble_fit_ledger
```

Result: **Ran 136 tests — OK**. Also separately verified:
`test_ml_direct_oof` (11 OK), `test_ml_forest_oof` (10 OK),
`test_ml_components_a09d` (12 OK), `test_ml_ensemble`/`_evidence`/`_a10b`/
`fit_ledger` (71 OK), `test_flags...`/`test_grading_consumers`/`components`/
`revision_store`/`pit_revision_fixture` (90 OK, 2 skipped),
`test_ml_origin_universe` (9 OK), fixtures `pit_revision.test_contract` (OK).

4. **Full suite**

```
mods=$(ls fantasy_projections/test_*.py fantasy_projections/fixtures/pit_revision/test_*.py | \
  sed 's#/#.#g; s#\.py$##')
python -m unittest $mods
```

Result: **Ran 1180 tests in 503.082s — FAILED (failures=1, errors=5,
skipped=7)**. All 6 failures/errors are the known read-only fixture-permission
failures in `test_ml_replay_runner` (`PermissionError` / read-only
`implementation/artifacts` path under temporary bundle layouts) already
recorded as reproduced on baseline in merge-state/C02 notes (see
`fantasy_projections-merge-goal-corrective-c-20261223-180348-state.json` C02
tests: "full 1192 run, 6 read-only fixture-permission failures reproduced on
baseline", and C22 same note). No C25 or other new failure occurred.

5. **Patch dry-run**

```
patch --dry-run -p1 -d <baseline> < implementation/goal-corrective-c25-patch-20261224-082651.diff
```

Result: exit 0 (all 9 files check clean; read-only warnings only from baseline
permissions).

6. **Baseline DB immutability**

Before and after: `sha256sum` baseline/track DB =
`0b3f8b7a8205bc03312904da81fcfafc675606450a8d447ca5ff39330f621987` (unchanged).
Temporary probe DB `/tmp/opencode/c25-probe.sqlite3` and logs removed after use;
no DB writes occurred on the baseline/track symlink.

## Shared fixtures / contract / manifest hashes

- Contract MD: `shared/contract/c25-training-label-source-binding-contract.md`
  SHA-256 `d768fefa49821ce4b780fe92f4e81eafaef40e864b03e060df95c23cf1337487`
- Contract JSON: `shared/contract/c25-training-label-source-binding-contract.json`
  SHA-256 `9078783ba7f96ea05d7a6170fdbb827fd9754c3555d1c31c342627437a825780`
- Fixtures (`shared/fixtures/c25/`):
  - `README.md` `70a1f0b8cd84155877356a697cf2ffcd06d166c2aa43861b2d882eb08141f524`
  - `c25-source-backed-contract-fixture.json`
    `0c6921b3e8e481053aaedfeef75492b343d640eabd10fd8bdf0a5b2d495b45cc`
    (contract-fixture diagnostic snapshot/source manifest/fit manifest, all
    `authoritative=False`, `syntheticOnly=True`, `notRealEvidence=True`)
  - `c25-reproduction-unbound-outcome.json`
    `109f13313a26b878157074ca347cf5614c92403655bcf56983dbd6257f066f91`
  - `c25-rejection-matrix.json`
    `0a85416ed5142c84d09ed5bb4e50a78e00da6c2e3ba2e2e68c781360c183c189`
- Manifest:
  `shared/manifest/c25-training-label-source-binding-manifest-20261224-082651.json`
  SHA-256 `296aa55eab19767788f39362d3582efc2950e7b52b3e7354b10e53b3d031d88a`;
  sidecar `.sha256` SHA-256
  `10e668d0e6a87d99f2121fdb0f771022d5fb50ed21828a9e4a0d719cbd56a59f`.

## Integration / consumer handoff

Published contract APIs and schemas are in the shared contract above. Key
consumer instructions:

- **C19a/C19b**: consume only source-bound snapshots; validate caller snapshots
  with `validate_training_label_snapshot` and fit manifests with
  `validate_fit_manifest_label_binding`; unbound/no-store real labels must give
  zero eligible rows/blocks with explicit reasons; synthetic/contract-fixture
  paths remain non-promoting.
- **C20**: owns independent verified opportunity denominator/unit proof; C25
  label binding does not replace it.
- **C21a/C21b**: earlier-label tuning/calibration must resolve actual retained
  revision labels at exact block cutoff and bind revision IDs/body hashes/
  computed label values (`trainingLabelBinding.revisionOutcomeIds`,
  `computedLabelValues`, `revisionMembershipSha256`); no current-outcome-map/late
  correction reuse.
- **C23a/C23b**: donor/residual evidence/ledgers must consume these
  source-bound earlier labels/fit manifests; reject missing/date-only/unbound
  labels; preserve diagnostic-only fixture mode.
- **B04 ensemble fit ledger**: bind `trainingLabelBinding`/snapshot/revision/
  scoring/case hashes into consumed-input ledgers; reject legacy manifests
  without C25 binding for real/authoritative use.
- **C01/C02/C09/C10a/C24**: C01 feature/source completeness stays independent;
  C02 fixture markers/disposition propagate and override verifier authority;
  optional C09 `completion_check_at` gate implemented for retained DB coverage
  rows; C10a-compatible label fields and C24 league/season scoring identity in
  source entries/snapshot; pass `expected_league`/`expected_season` where
  callers have scoped cases.
- **Head consumers**: direct/forest/counts/minutes/shooting/composer real paths
  now reject unbound labels through shared fallback/snapshot/manifest validation;
  explicit synthetic-only fixture compatibility paths were kept functional and
  non-authoritative to preserve existing CLI/bundle tests.

## Limitations / blockers / review notes

- **Explicit real-evidence blocker:** current retained real DB has zero
  `final_game_coverage`/`final_player_coverage` rows, many current
  `appearances` rows have blank `known_from`, and no independently verified
  frozen real label-source export manifest exists. Real corrected candidate
  fit/export, real OOF comparison, release gates and activation remain blocked.
  All C25 fixtures are synthetic structural contract fixtures only; reviewer
  must assess real evidence availability independently. No fabricated
  authoritative labels/OOF were produced.
- Snapshot validation is self-contained for structural tamper detection against
  its source-binding entries/manifest; an adversary who consistently forges the
  entire source manifest + snapshot hashes would require an external
  retained-source/verifier check. `validate_training_label_snapshot(...,
  source=...)` / `source_verifier` and frozen-manifest validation provide that
  independent seam. Production real use should supply the retained source or
  verifier.
- C25 track was based on the common baseline without merged C01/C02/C09/C10a/
  C24 changes; C25 provides duck-typed/optional hooks (C09
  `completion_check_at`, C02 marker vocabulary shadow; C10a-compatible label
  fields, C24 scope fields) for coordinator reconciliation. Full contract
  handoff is published for those tracks; no main/plan/shared existing files
  were edited beyond the unique C25 shared contract/fixtures/manifest.
- The known 6 `test_ml_replay_runner` permission failures are baseline read-only
  fixture-path issues, not introduced by C25; unchanged tests were not weakened.
