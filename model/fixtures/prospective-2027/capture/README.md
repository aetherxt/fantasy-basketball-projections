# Synthetic capture fixture (Part I.3 -> Part I.4)

Synthetic, contract-shaped capture package for developing and testing the
Part I.4 prospective grader **before** the first real H24 publication.  Every
forecast row carries `provenance.kind = "fixture"`; nothing here is real
evidence and nothing is release-eligible.  Real H24 records are captured under
`data/eval/prospective-2027/capture/` with `provenance.kind = "serving"`.

## Contents

| Path | Purpose |
| --- | --- |
| `store/manifest.json` | contract manifest (`model.prospective_contract`) |
| `store/forecast-records.jsonl` | immutable forecast records (one row per arm/case/revision) |
| `store/append-log.jsonl` | append/replay log |
| `universe.jsonl` | full eligible player-game universe for the slot (8 cases) |
| `capture-manifest.json` | per-slot universe/game/publication index (same schema as live capture) |
| `fixture-manifest.json` | scenario hints, label hints, expected arm statuses, hashes |
| `protocol.fixture.json` | draft fixture protocol block (not the frozen H24 protocol) |

Regenerate with:

```sh
PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 model/.venv/bin/python \
  -m model.pretip_capture fixture \
  --output model/fixtures/prospective-2027/capture --overwrite
```

## Scenarios (one H24 slot: `H24@2026-12-30T20:00:00Z`, game `0022600478`)

| playerId | scenario | baseline | candidate | label hint |
| --- | --- | --- | --- | --- |
| 900001 | normal pair | issued | issued | verified_played |
| 900002 | official Out/Doubtful zero | official_status_zero | official_status_zero | verified_dnp |
| 900003 | debut, baseline abstains | abstained (`abstained_no_personal_history`) | issued | verified_played |
| 900004 | fallback + pending label | fallback (declared metadata) | issued | pending |
| 900005 | missing label | issued | issued | missing |
| 900006 | post-tip issuance | issued, `lateIssuance=true` | issued, `lateIssuance=true` | verified_played (excluded from primary) |
| 900007 | revised tipoff hint | issued (origin-known tipoff 20:00Z) | issued | verified_played, verified tipoff 21:30Z, `scheduleIdentity=revised` (excluded from primary) |
| 900008 | missing candidate row | issued | no row -> missing | verified_played |

15 forecast rows: baseline issued 5 / fallback 1 / official_status_zero 1 /
abstained 1; candidate issued 6 / official_status_zero 1 / missing 1.

Final labels are **not** part of this fixture: the grader owns the separate
final-label package and can construct labels from `fixture-manifest.json`
`cases[].labelHint`.  The fixture universe mirrors the live capture universe
schema so the same loader (`model.prospective_eval.load_forecast_package` /
`model.pretip_capture` helpers) works for both.
