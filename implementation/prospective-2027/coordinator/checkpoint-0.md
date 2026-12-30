# Checkpoint 0 — baseline and shared fixture

Date (UTC): 2026-12-30. Source commit at batch start: `d84d5e8` (Task 2
evidence finalized). Working tree also carried pre-existing uncommitted
dashboard/serving API changes (`model/__main__.py`, `model/service.py`,
`model/openapi.json`, `model/sources.py`, `model/source_coverage.py`,
`tests/test_api_contract.py`, `tests/test_injury_report_history.py`,
`usage.md`, `plan/directory.md`, `plan/plan.md`,
`plan/next-model-improvements-legacy.md`, `plan/tasks.md`, untracked `web/`
and `model/nba-player-names.json`); those are preserved and committed at the
baseline checkpoint separately from the prospective changes.

## Published contract (this checkpoint)

| Artifact | Path | SHA-256 |
| --- | --- | --- |
| Contract module | `model/prospective_contract.py` | `9e6c1046d33c12516c87c7a209125c91245df939abee0083b9b2fe5e4dbd2ab0` |
| Envelope/evaluation runner | `model/prospective_eval.py` | see `git show` at commit (updated during batch) |
| Contract tests | `tests/test_prospective_contract.py` (+ `model/test_prospective_contract.py` link) | |
| Evaluation tests | `tests/test_prospective_eval.py` (+ `model/test_prospective_eval.py` link) | |
| Versioned example manifest | `model/fixtures/prospective-2027/contract/manifest.json` | `d6543bb9ac344f63ff608b4a1899f16c6f73e130dd28fdf221458c628c9f9d9f` |
| Versioned example cases | `model/fixtures/prospective-2027/contract/cases.jsonl` | `f1dacc710cbf088186aba6d32987d3b13984d3717d0af96386e2b828595d499b` |
| Versioned example forecast records | `model/fixtures/prospective-2027/contract/forecast-records.jsonl` | `e42e00d2986378751a3548b1971fd73bb6ad9d97d22886659434c5788420e823` |
| Versioned example final-label manifest | `model/fixtures/prospective-2027/contract/final-manifest.json` | `fd49c74669b8b5c5c2e89bf8929c351d14843e03b4ea15171840763e9dd2132c` |
| Versioned example final labels | `model/fixtures/prospective-2027/contract/final-labels.jsonl` | `b5de917850c55947675bbccaf629a5d12ae54a34daa97b9dcf0d180c93fe62fb` |
| Synthetic envelope cases | `model/fixtures/prospective-2027/envelope/cases.jsonl` | `dd2d5ea6dacfb29faef797a4887e4712d5c7aee5c9029448e5d6545efe5484d5` |
| Synthetic envelope outcomes | `model/fixtures/prospective-2027/envelope/outcomes.jsonl` | `42f929db2479969831ee7cb8e5979b29a810b37f02b9a63e21597fb750d0a4c2` |
| Synthetic envelope features | `model/fixtures/prospective-2027/envelope/features.json` | `a63cb07b94bbda39df204394867cd7e71070590fc71ca14caa26ee51d5629319` |

Shared brief for all agents: `implementation/prospective-2027/coordinator/contract.md`.

## Versioned example content

`model/fixtures/prospective-2027/contract/` contains the versioned example
required by the batch: a **normal pair** (both arms issued on the same
canonical case, 320 aligned draws), an **official zero** (both arms
`official_status_zero`, all-zero draws, `official_doubtful_or_out`), and an
**abstention** (baseline abstains for no personal history on a debut while the
`recent_workload` challenger issues a candidate-only forecast). The separate
final-label package carries two verified played outcomes (with coherent box
lines and exact rescoring) and one verified DNP. Total: 3 cases, 6 records,
3 final labels.

## Synthetic input envelope

`model/fixtures/prospective-2027/envelope/` holds 7 cases / 6 outcomes /
2 ISO weeks: 5 authoritative played cases (4 distinct outcomes, one outcome
with two origins weighted 0.5 each), 1 verified DNP, 1 unverified outcome;
features include prior minutes/opportunities, position, age, draft band,
teammate availability, role uncertainty, history depth and rest days. It is
used by contract/runner/adapter tests and is labelled diagnostic-only.

## Verification at this checkpoint

```
PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 model/.venv/bin/python -m unittest \
  model.test_prospective_contract model.test_prospective_eval
# -> Ran 36 tests in ~14 s; OK
```

Baseline suite repair is tracked separately in
`implementation/prospective-2027/coordinator/baseline-rename-handoff.md`
(rename-only migration from `fantasy_projections` to `model`; smoke set green;
full suite result recorded in the merge log).

## Contract decisions recorded for downstream tasks

- Canonical case = `season|gameId|playerId|scoringRevision|originSlot`;
  prospective slots use `H24@<originUtc>`; retrospective Task 2 lead origins
  use `R1`/`R3`/`R7@<originUtc>` so inspected blocks cannot be mistaken for
  prospective H24 windows.
- Status, category and outcome-state vocabularies are frozen in the contract
  module (see `contract.md`); `official_status_zero`, `abstained`, `error`,
  `fallback`, `diagnostic`, `issued` are distinct, as are verified DNP vs
  pending/missing/unverified outcomes.
- Provenance `kind='serving'` is required for release-eligible records;
  `retrospective_diagnostic` requires `diagnostic=true`; fixtures may set the
  flag explicitly. No diagnostic record can qualify an arm for release.
- Fit cutoffs must not postdate the scheduled origin slot; consumed-source
  cutoffs must not postdate the origin slot or actual issue; post-tip issuance
  must set `lateIssuance=true` and is excluded by the grader with a reason.
- Store appends are atomic and idempotent: identical replay is counted, a
  conflicting duplicate or malformed row aborts the whole batch without
  changing the store.
- Metrics are formula-parity with the Task 2 grader: weighted means by case
  weight, 2,000-replicate ISO-week block bootstrap with seed 20261220,
  player-cluster sensitivity, strict-beat Brier over
  `(10.6, 16.5, 19.95, 22.35)`.
