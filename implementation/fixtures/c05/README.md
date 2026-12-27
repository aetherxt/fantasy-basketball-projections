# C05 shared fixtures

`c05-historical-asof-fixtures.json` contains synthetic temp-SQLite contract
outputs for assignment C05 (`c05-decision-evidence-asof-1`). It is explicitly
`syntheticOnly=true`, `notRealEvidence=true`, `notRealGates=true`. The trusted
`c05_fixture_verifier_adapter` (`C05_TEST_ONLY_FIXTURE_VERIFIER`) is a
test-only diagnostic verification callable exercising the C03 application-
verifier contract path; it is never real independently captured evidence and
never counts toward real prospective samples, weekly gates or activation.

Cases cover the audit timeline (record Dec 20 12:00 UTC, read 12:03, import
12:05, attach 12:10; historical list/grade stay revision 1 `retrospective_local`
while exact-attach/current reads resolve revision 2 when applicable), C03
fabricated inline export with no authority, missing old revision with no later
synthesis, expired source record, and same-timestamp/UTC-offset ordering.

Contract: `contract/c05-historical-asof-contract.json` /
`contract/c05-historical-asof-contract.md`.
