# C02 shared fixtures (contract fixture only, not real evidence)

- `c02-fixture-marker-examples.json` — canonical marker placement examples and expected dispositions.
- `c02-weekly-fabricated-fixture.json` — C04 audit fictional three-event weekly fixture marked as contract-fixture data; real mode must reject.
- `c02-structural-validation-probe.json` — audit probe before/after summary for `build_real_contract_package()`.
- Contract: `../../contract/c02-evidence-kind-contract.md` and `.json`.

All fixtures are synthetic/contract-fixture only (`syntheticOnly=true`, `notRealEvidence=true`, `authoritativeEligible=false`, `realEvidenceBound=false`, `activationAllowed=false`) and never count as real evidence or model activation.
