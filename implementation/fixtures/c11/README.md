# C11 prefix fit cache identity fixtures

Synthetic contract-only fixtures for assignment C11
(`c11-prefix-fit-cache-1`). No raw play-by-play is stored, no real coverage/OOF/
comparison/release-gate evidence is claimed and no candidate is activated.
`c11_prefix_fit_cache_identity_fixture.json` contains:

- the audit reproduction (appearance 19 known 01:00 vs coherent correction 17
  `fgm=6` known 14:00 at target `2026-12-12`, origins 16:00/13:00) and required
  fixed behavior: 17/17 then 19/19 with separate cache identities, one fit per
  repeated origin, order-independent per-origin output;
- pure content-digest vectors and a sample build identity for the C11 helpers;
  all identities are digests/counts/config only (no raw training rows);
- change cases for team/pace, role events, injuries, scoring values/version,
  ablation/policy, scope/contract versions, identical-content reuse, in-place
  or copied-container mutation, object-id reuse, failed/negative fits then
  changed valid data;
- consumer diagnostics/interface expectations and C08/C10a/C10b/C17/C18/C24
  coordination samples.

This fixture was generated on the frozen baseline
`fantasy-projections-baseline-goal-corrective-c-20261223-180348` with the pinned environment. The audit reproduction uses a fresh
temporary SQLite database only; the baseline/main database was not modified.
Real evidence remains missing and blocked as recorded in the contract and manifest.
