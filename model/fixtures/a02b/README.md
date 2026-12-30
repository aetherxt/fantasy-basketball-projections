# A02b closing evidence extraction-validation fixture

`official_reconciliation_examples.json` is a compact synthetic-free derived
fixture of official NBA Official Scorer's Report gamebook values for four
representative games:

| Game | Season | Context |
| --- | ---: | --- |
| `0022600208` | 2027 | Close at the start of the final 5:00, no overtime |
| `0022500001` | 2026 | Close, double overtime (`OT1`, `OT2`) |
| `0022501147` | 2026 | Lopsided, single overtime (`OT1`) |
| `0022600283` | 2027 | Close, single overtime (`OT1`) |

Each record stores only compact official final/Q4 player-box aggregates,
period scoring, official window-start/end scores and the matching archive
extractor summary; **no raw play-by-play rows are retained**. Official gamebook
PDF URLs and SHA-256 hashes are recorded per example so the source can be
re-fetched and checked independently. The archive extractor comparison was
observed at the actual archive download timestamp (`2026-12-21`), not assigned
to the historical game dates.

Verify with the pinned venv:

```bash
cd <track>
PY=/home/aether/Documents/fantasy/fantasy-projections/fantasy_projections/.venv/bin/python
$PY - <<'PY'
from fantasy_projections import closing_validation
print(closing_validation.reconcile_fixture_examples())
PY
sha256sum -c fantasy_projections/fixtures/a02b/SHA256SUMS
```

The fixture is synthetic contract/evidence data only for closing extraction
validation; never import fixtures into a production/real-evidence database or
count them toward a real prospective sample or release gate.
