# C20 synthetic opportunity denominator fixtures

`c20-opportunity-denominator-fixture.json` is a **synthetic contract-only**
fixture for C20 (`c20-opportunity-denominator-1`, record
`c20-opportunity-evidence-1`, ledger `c20-opportunity-consumed-ledger-1`).
Every record carries explicit synthetic/diagnostic markers and
`authoritativeEligible=false` / `activationAllowed=false`. It is never real
opportunity evidence, model approval or activation authority.

`c20_repro_probe.py` reproduces the audit defect (bare `ast/oreb/dreb/stl/blk:4`
rows return no exposure) and checks all 36 fixture cases. Run from a track or
integrated repo root:

```bash
OMP_NUM_THREADS=2 PYTHONPATH=. /home/aether/Documents/fantasy/fantasy-projections/fantasy_projections/.venv/bin/python \
  fantasy_projections/subagent_work/fantasy-projections-goal-corrective-c-shared-20261223-180348/fixtures/c20/c20_repro_probe.py
```

The fixture is structural contract data only. Strict real opportunity heads
remain unavailable in current main because no authoritative opportunity source
exists; per-minute fallback is retained explicitly.
