# C15a shared fixtures

Synthetic temp-SQLite contract fixtures for assignment C15a
(`c15a-history-participation-1`). **None are real evidence.** No main/baseline
data, scoring/default policy or candidate activation was changed.

- `c15a_contract_fixture.json` — copy of the canonical machine-readable
  participation/score/metric-denominator contract
  (`contract/c15a-history-participation-contract.json`).
- `c15a_audit_repro_fixture.json` — exact generated outputs from the C15a
  synthetic reproduction and edge cases:
  - probe 1: two 32.5-minute verified played rows (second missing required
    `tf` under `{'pts':1,'tf':-.5}`) — lastN=2 returns both played identities,
    attendance 2, minutes sample 2, authoritative score sample 1, FPTS per36
    based on 32.5 authoritative minutes, explicit null FPTS for the incomplete
    score row, and matching `thresholds`/`model.history` sample counts;
  - probe 2: provisional discipline cohort separation (per-game
    `provisional_summary_only`, separate authoritative/provisional threshold
    and summary denominators; C15b owns wider weekly/role aggregation);
  - probe 3: missing `fgm` partial box never crashes and keeps usable verified
    box fields with null FPTS/unavailable score;
  - edges: invalid negative/NaN minutes unknown, documented DNP-only not zero,
    zero-score valid played game, later correction withheld from earlier
    snapshot, no-schedule coverage explicit, single-game latest identity, trade
    window, and C09 completion stale/revision-mismatch handshake.
  - `baselineReproductionBefore` records the baseline defect reproduction
    (only `g1` selected/attendance 1 and `KeyError('fgm')`) for comparison.
- `c15a_fixture_probe.py` — regeneration script. Run with the pinned venv and
  the project/track source on `PYTHONPATH`:
  `PYTHONPATH=<root> python fixtures/c15a/c15a_fixture_probe.py --output fixtures/c15a/c15a_audit_repro_fixture.json`.
  It creates only temporary SQLite DBs under `/tmp/opencode` and removes them;
  the checked-in JSON is the durable reproducible record.
