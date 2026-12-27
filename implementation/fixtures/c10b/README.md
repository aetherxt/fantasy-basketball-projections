# C10b origin opportunity/context fixtures

`c10b-origin-context-fixture.json` is a **synthetic contract-only fixture**
(`fixtureOnly=true`, `notRealEvidence=true`, classification
`synthetic_contract_only_not_real_evidence`). It contains actual origin-known schedule
revisions, roster/scoring snapshots, revision-store appearance and team rows
(including a later verified appearance/period correction and team pace
revision), role-event revisions, durable injury editions, and expected
C10b producer results. It is not real evidence and never counts toward real
coverage, OOF folds, comparator pairing or release gates.

Scenarios: `targetIdentityScenario` (20-game DEN/LAL target team mutation with
pregame opportunity/seed/profile/draw invariance and explicit out-of-universe
diagnostic), `revisionScenario` (earlier superseded revision retained at early
origin; later correction used at late origin), `roleEventScenario`,
`injuryScenario` (Out official zero then clear assumes play),
`sameDayAndOneGameWeekScenario`, `missingScheduleScenario`.

Contract documentation: `contract/c10b-origin-context-contract.md` / `.json`.
Manifest hashes: `manifest/c10b-origin-context-manifest-<UTC>.json`.
