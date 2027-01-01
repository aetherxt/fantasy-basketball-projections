# Part I.4 v1 record — successor v2 addendum (Fix 4)

The v1 protocol artifacts, first-pair evidence and handoff in this directory
remain the historical record for the v1 study (`protocol` frozen
`2026-12-30T22:06:57Z`, sha `41e92e5d…`, first eligible slot
`2026-12-30T20:00:00Z`, first pair at `23:00Z`). They were not edited by
Part I Fix 4.

The **successor protocol v2** is now the default `protocol.json` and starts a
new store version (`prospective-2027-h24-v2`) with a fresh origin-known
snapshot:

- Frozen v2 protocol: `implementation/prospective-2027/protocol/protocol.json`
  — sha256 `5fd85b119a4096ef984f0afe238e732d67c4558029949e0caf20ae079e52bb93`,
  `rulesSha256 e569279a…`, `frozenAtUtc=2027-01-01T16:19:58Z`,
  `firstEligibleSlotUtc=2027-01-01T18:00:00Z`, rolling `fitCutoffPolicy` with
  per-arm floors, capture-conditional missed-slot accountancy, declared
  baseline component fallbacks, v2 store declaration.
- Archived v1 protocol (byte-identical, immutable):
  `implementation/prospective-2027/protocol/protocol.v1-frozen-20261230T220657Z.json`
  — sha256 `41e92e5d…` (+ `manifest.v1-frozen-20261230T220657Z.json`, both with
  sidecars). The old `protocol.sha256` digest is preserved in the archive
  sidecar with its target renamed to the archived file.
- Fix 4 handoff, runbook and changed-file hashes:
  `implementation/prospective-2027/part-1-fix-4/{handoff.md,runbook-v2-commands.md,source-and-artifact-hashes.txt}`.
- Report: `implementation/part-1-fix-4-successor-protocol-20270101-161958Z.md`.

Operational rules for the v1 record: regrade the original pair only under the
**archived v1 protocol** with the v1 store paths under
`data/eval/prospective-2027/capture/`; never grade it with v2 and never append
v2 records to the v1 store. The original pending grade and first-pair
forecasts stay intact. The v1 runbook addendum's commands remain valid with
the archived v1 protocol path; v2 commands are in
`part-1-fix-4/runbook-v2-commands.md`.

In this checkout the `data/` tree (v1 store, first-pair grade/label package,
DB snapshots and verified finals) is absent, so the v1 regrade and the v2 live
preflight/capture/grade are data-blocked and were not run; no live evidence is
claimed.
