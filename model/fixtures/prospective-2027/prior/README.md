# Part II.1 opening-role prior fixtures

Synthetic, database-independent fixtures for `model/challenger_prior.py`
(comparable-player opening-role prior). They contain **no real player records**:
the demo artifact is fitted on the deterministic synthetic bundle defined in
`tests/test_challenger_prior.py` (26 synthetic 2025 rookies, 12 synthetic
veterans, static synthetic bios).

| File | Contents |
| --- | --- |
| `prior-artifact.schema.json` | JSON Schema (draft 2020-12) for the prior artifact |
| `example-prior-artifact.json` | Compact fitted prior artifact (`opening-role-prior-1`) |
| `cases.json` | Four audit-style cases: verified debut with zero history, thin-history appearance 3, injury return with meaningful history, missing bio/draft |
| `expected.json` | Expected resolved prior, corrected (`v2_single_empty`, `online-role-eval-2`) profile metadata/rates/count parameters and deterministic 320-draw medians for each case; plus an `archivedV1` block per case reproducing the pre-Fix-5 `v1_double_empty` (`online-role-eval-1`) rule (2x prior rates/count shapes only for `debut_zero_history`; populated-history fields identical) |

Regenerate with:

```sh
PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 model/.venv/bin/python \
  implementation/prospective-2027/part-2-task-1/build_fixtures.py
```

Real-data prior artifacts for the diagnostic cutoffs (2025-11-15, 2025-12-07,
2026-10-14, 2026-12-09) live under
`implementation/prospective-2027/part-2-task-1/priors/` and are fitted from the
read-only Task 2 replay database and archived static bio fields; they are not
part of the checked-in fixtures.

Fix 5 note: passing `prior_update_rule=oe.LEGACY_PRIOR_UPDATE_RULE` to
`build_challenger_profile` reproduces the archived v1 rule and the
`archivedV1` expected block; the default `v2_single_empty` contributes the
prior exposure exactly once for zero-history profiles.
