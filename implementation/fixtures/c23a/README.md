# C23a composed-head donor evidence fixture

`c23a-composer-donor-evidence-fixture.json` is synthetic contract-only
(`syntheticOnly=true`, `notRealEvidence=true`, `authoritative=false`). It is
not real OOF, not a real fitted donor pool and never counts toward coverage,
pairing or release gates.

It records deterministic contract cases for C23a/C23b consumers:

- audit unknown-time/unverified-discipline donor: strict `require_authoritative`
  yields zero donors and explicit blockers; diagnostic mode remains
  non-authoritative;
- genuine-structure clean outcome with exact observation timestamp, revision
  id/hash, completion and active scoring discipline: accepted strict;
- missing discipline active vs zero discipline weights: rejected under active
  league weights, accepted under explicit zero discipline weights with missing
  field metadata preserved (never zero-filled);
- date-only observation timestamp: diagnostic `date_only` with
  `strictEarlierEligible=false`, never strict authority;
- later-corrected current outcome map + frozen revision store: resolves the
  actual earlier revision known at the donor cutoff, not the later corrected
  body;
- independent donor manifest with its own verified fit ledger/cutoff and
  disjoint membership: only supported union path; invalid/wrong model/scoring/
  fixture-marked/overlapping/date-only manifestations reject;
- composed-head export donor ledger/fallback binding and alternate-scoring
  rescore under synthetic diagnostics; old incomplete manifests validate as
  diagnostic and reject authoritative claims.

Regenerate with `PYTHONPATH` pointing at the C23a track and pinned venv:
`python fixtures/c23a/c23a_fixture_probe.py --write` (synthetic temp only;
writes this unique shared fixture directory). The JSON is the durable compact
record; no raw dataset duplication.
