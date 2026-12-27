# C13 synthetic contract fixtures

Assignment: C13 (`c13-lead-fit-evidence-1`). **All files here are synthetic
contract-fixture evidence only and never real evidence, OOF data, release-gate
evidence or activation authority.** Main DB was not modified. Temp SQLite
copies used by probes were removed.

Regenerate (from the C13 track root with the pinned venv; writes only these
shared fixture paths):

```bash
PYTHONPATH=. OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 PYTHONDONTWRITEBYTECODE=1 \
  fantasy_projections/.venv/bin/python \
  fantasy_projections/subagent_work/fantasy-projections-goal-corrective-c-shared-20261223-180348/fixtures/c13/c13_repro_and_fixtures_probe.py \
  --track-root . \
  --baseline-root fantasy_projections/subagent_work/fantasy-projections-baseline-goal-corrective-c-20261223-180348 \
  --out-dir fantasy_projections/subagent_work/fantasy-projections-goal-corrective-c-shared-20261223-180348/fixtures/c13
```

Files:

- `c13-audit-reproduction.json` — exact 48-row audit reproduction
  (`fit_cases_for(48,buckets=('nearTip',))`; `issuedAt=tipoff`, `leadHours=3`,
  unrelated case model/scoring, no `outcomeKnownAt`): baseline before
  (`usableRows=48`, `nearTipSupported=true`, `candidateApplied=true`) vs
  corrected after (`usableRows=0`, `nearTipSupported=false`,
  `candidateApplied=false`, pending/non-authoritative artifact, reason counters).
- `c13-isolated-defect-fixtures.json` — genuine-structure synthetic baseline
  (`structuralEligible=true`, non-authoritative/diagnostic) plus isolated
  defect fixtures: wrong model, wrong scoring, scoring-policy version mismatch,
  inconsistent positive lead, bucket mismatch, equal/after tipoff, missing
  outcome availability, outcome available after exact fit cutoff but before
  publication, same-date after exact timestamp cutoff, forecast/timing revision
  known after cutoff, invalid/out-of-range/non-numeric/boolean PIT, unbound PIT
  mismatch, invalid jitter, mutated distribution/forecast hashes/draws,
  duplicate outcome aliases (canonical dedup -> 24 unique < 40 sparse),
  provisional/authoritative-claim unverified discipline, partial final pending,
  DNP nonappearance, expired/empty distribution, and fixture-marker conflict
  with a mock verifier override.
- `c13-genuine-structure-fixture.json` — 48 saved snapshot forecast revisions
  across 6 date blocks built in a temporary synthetic SQLite DB with verified
  actual schedule tipoffs, exact compact/raw draws hashes, explicit C09
  completion, C10a-style authoritative labels available before the exact fit
  cutoff, canonical dedup, deterministic PIT, threshold classification and
  strict Brier; includes production pending fit, diagnostic-mode artifact
  fit/tuning/validation, production selection rejection and diagnostic-mode
  selection results. Every row remains diagnostic/contract-fixture only
  (`authoritativeEligibleRows=0`).
- `c13-diagnostic-artifact-fixture.json` — the diagnostic-only fit artifact
  from the genuine-structure synthetic DB (with compact ledger and fit
  manifest membership/hashes) for C14 deployment-selector/default-behavior
  tests. It is intentionally `diagnosticOnly=true`,
  `authoritativeEligible=false`, `productionEligible=false`,
  `activationAllowed=false`, `releaseRequired=true`; ordinary production
  selection rejects it (`ARTIFACT_REJECTED_DIAGNOSTIC_ONLY`).
- `c13_repro_and_fixtures_probe.py` — deterministic generator/probe script.
- `SHA256SUMS` — SHA-256 hashes of all fixture files including the script.

Contract and handoff details: `contract/c13-lead-fit-evidence-contract.{md,json}`
and `manifest/c13-lead-fit-evidence-manifest-<UTC>.json`.
