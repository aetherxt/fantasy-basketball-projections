# C04 shared fixtures (contract fixture only, never real evidence)

- `c04-weekly-gate-contract-fixture.json` — synthetic structural contract example for the canonical `weekly-lockin-evaluation-manifest-1` reference manifest, exact baseline/candidate forecast distributions, verified period boundary expectation and negative-case reason codes. It is explicitly `syntheticOnly=true`, `notRealEvidence=true`, `notRealGates=true`.
- Contract: `../../contract/c04-weekly-gate-source-binding-contract.md`.

All values are synthetic contract-only and never count as real predictive evidence, real weekly Lock-In decisions, release gates or model activation. Temporary SQLite source stores/exports constructed from this fixture are always resolved non-authoritatively; real mode rejects the fixture markers and requires current C03/C05/C09 contracts plus genuine frozen real data.
