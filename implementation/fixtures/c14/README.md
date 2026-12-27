# C14 shared fixtures (synthetic contract-only, not real evidence)

- `c14-audit-repro-fixture.json` — deterministic 20-game `make_row` fixture for the audit reproduction:
  - 20 coherent rows dated `2026-11-01` through `2026-11-20` for player `p1`/DEN;
  - `model.forecast` with `n=320`, `seed=7`, weights `{"pts": 1.0}`, issue `2026-12-02T12:00:00Z`, tipoff `2026-12-02T15:00:00Z`, `calibration=None`;
  - expected before-fix failure (`p50=16.0`, differing draws from inactive artifact pooled fallback) versus after-fix parity (`p50=18.0`, identical quantiles/draws and `candidateApplied=false`);
  - inactive fixture artifact metadata and fit-ledger cases for release-evidence structural validation;
  - release evidence template and negative evidence fixture list.
- Contract: `../../contract/c14-lead-release-selection-contract.md` and `.json`.

All fixtures are synthetic/contract-fixture only (`syntheticOnly=true`, `notRealEvidence=true`, `authoritativeEligible=false`, `realEvidenceBound=false`, `activationAllowed=false`). They never count as real evidence, fit-ledger authority, holdout metrics or model activation. No real artifact/release exists in main.
