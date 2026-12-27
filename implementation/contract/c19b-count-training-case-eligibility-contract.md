# C19b canonical count-head training and prediction eligibility contract

**Version:** `c19b-count-training-case-eligibility-1`; binding `goal-corrective-c19b-count-head-case-binding-1`; selection `goal-corrective-c19b-count-case-eligibility-1`.

**Status:** synthetic structural contract only (`syntheticOnly=true`, `notRealEvidence=true`, `activationAllowed=false`). No candidate activation, default model change or real-evidence claim.

## Scope and consumers

C19b makes `ml_counts_oof` consume the shared C01 canonical case classifier/validator, C24 source scope fields and C02 evidence-kind disposition on real count fit/predict/exposure/OOF export paths. C20 continues to own opportunity denominator/unit authenticity and its consumed-input ledger; C19b hashes C20 ledger fields when present alongside its own C01 case binding. C25 owns training label snapshot source binding; C19b requires snapshot cutoff equality and an authoritative snapshot for strict selection and fails closed on non-authoritative snapshots.

## Real fit rules

- Strict selection calls `ml_replay._classify_case_input` (C01 input provenance + feature/source/identity checks and independent origin-universe classification) plus explicit feature row hash, outcome identity, C24 scoring/league/season scope, snapshot cutoff and label cutoff checks.
- Missing/contradictory/retrospective universe yields `case_universe_invalid`; valid canonical IDs with wrong universe are rejected.
- C02 production real mode rejects fixture/diagnostic markers (`synthetic_real_evidence_conflict`) and requires an independently verified frozen source identity (`source_verifier`); absent verifier fails closed with `independently_verified_source_identity_required`. No real row without origin opportunity authority is selected even when score label/source timestamps pass.
- Duplicate origin/case IDs are excluded; weights are recomputed equal `1/eligible_origins` per outcome summing to 1.
- Explicit diagnostic/synthetic fixture mode (`synthetic_only=True` / `--synthetic-fixture`, or internal `validation_mode="contract_fixture"`) may run structural fits only; rows are `authoritative=false`/`diagnosticOnly=true`, fit manifest is forced non-authoritative with an explicit non-authoritative evidence input, and artifact/bundle flags carry the C02 disposition, markers and blockers.

## Binding and downstream consumers

`fit_fold_manifest` embeds `countHeadTrainingBinding` plus its canonical SHA-256. It binds exact selected case IDs/outcome IDs, per-case feature row digest (`pit-ml-case-feature-row-1` under C01), input provenance digest, universe/coverage/outcome label digests, recomputed per-outcome weights, source revision entries hash, label snapshot hashes, feature/scoring hashes, exclusion/fallback reasons, C20 opportunity extension hash when present, and C02 disposition summary.

`_populate_model_from_payload`, `load_fold_artifact`, `verify_fold_bundle`, `predict_counts`/`_validate_prediction_evidence` validate the binding/data/source hashes and C02 authority consistency. Artifacts missing/tampered binding, claiming authority for fixture/diagnostic data, or supplying raw prediction cases with narrower evidence are rejected/excluded. Diagnostic fixture artifacts load only non-authoritatively and are rejected by `require_authoritative=True`.

## C02 diagnostic fixture mode

The CLI `--synthetic-fixture` flag (or input metadata `syntheticOnly=true`) selects explicit diagnostic fixture semantics, never authority: output bundle/report/artifact requires `syntheticOnly=true`, `authoritative=false`, `diagnosticOnly=true`, and `verify --require-authoritative` fails. Internal `validation_mode="contract_fixture"` is not exposed through the CLI.
