# C16c replay label-evidence contract fixtures (synthetic only)

Assignment C16c (second post-merge corrective goal), run stamp
`20261223-180348`. All files here are **synthetic contract fixtures** and
never count as real evidence, OOF folds, release gates or activation authority.

- `c16c_replay_label_fixture.json` — synthetic fixture inputs and exact
  observed outputs for the baseline defect and corrected contract:
  - provisional-unverified-discipline target row under actual Sleeper-like
    weights (`tf=-0.5`, `ff=-1.0`) returning raw 16.6 while the shared
    classifier returns `provisional_summary_only`;
  - absence and advanced threshold grids polluted by provisional, blank
    legacy-availability, future-known and expired rows on baseline vs only
    authoritative FPTS values on the corrected path;
  - verified minutes/usage/assist and stat counts remaining separately valid
    when the full fantasy score is unavailable (missing required field or
    unverified discipline), without promoting full-score authority;
  - after-cutoff appearance revision selection and expired-revision
    exclusion through the shared revision resolver;
  - opportunity validation target availability against the label cutoff
    (instead of the prediction origin), plus missing opportunity feature
    source labeling; and
  - unchanged closing reconciliation behavior rejecting missing quarter data.
- `c16c_replay_repro_probe.py` — reproducible probe that runs against the
  frozen baseline or the C16c track via `PYTHONPATH` (only synthetic temp
  SQLite/dicts under `/tmp/opencode`).
- `c16c_repro_baseline.json` / `c16c_repro_track.json` — captured probe
  outputs before and after the correction.

`c16c_replay_label_fixture.json` is generated from those two captures with
the shared fixture schema `c16c-replay-labels-fixture-1`. Re-run with:

```bash
PYTHONPATH=<baseline-or-track> OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 \
  PYTHONDONTWRITEBYTECODE=1 fantasy_projections/.venv/bin/python \
  <shared>/fixtures/c16c/c16c_replay_repro_probe.py --output <out.json>
```
