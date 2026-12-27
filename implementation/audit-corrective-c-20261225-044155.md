# Independent audit of the C corrective merge

The 32 assignments are present in the main merge, but six follow-up defects remain. The checks below used the main source, isolated fixtures, and a temporary restoration of the retained pre-C backup. No live forecast refresh, database write, or model activation was performed. The recorded merge and its previous suite results are in [the C merge report](merge-20261224-192318.md).

| Priority | Assignment | Finding and observed result |
| --- | --- | --- |
| High | D01a | The origin-aware calibration path discards the caller's predeclaration and evidence settings. Holding the calibration inputs and proposed channels fixed while changing only the count arm's returned release-check metrics from 0.8 to 1.2 (baseline 1.0) switched the selected channels from `["ast"]` to `[]`. Both fits received only cases and a through date. |
| High | D01b | A returned fit can have top-level diagnostic and retained-fallback flags while its nested origin metadata reports `diagnosticOnly=false`. The standard refresh stores any nonempty result in both the calibration artifact and serving cache, and assigns it to the same refresh's forecast input. The code branches on authority only to label the artifact. The fit dispatcher was exercised with controlled arms, and the serving consequence follows from tracing the write and consumption path. No live request was made. |
| High | D02 | One coherent played row created entirely in memory was accepted as an authoritative training outcome. Its exported manifest validated without a retained source or verifier with `externalVerified=null`, and comparing the manifest to itself returned `externalVerified=true`. Both the raw in-memory store and the manifest produced an authoritative snapshot containing the outcome. These were synthetic checks of authority enforcement. |
| High | D03 | The calendar importer allowed a verified correction with `knownFrom=2026-11-10` and a first explicit observation on `2026-12-10`. A Dec 5 origin selected the correction as verified over the eligible original. It can expose revised week membership before the correction was observed. |
| Medium | D04 | Normal weekly fixture evaluation passed with a Brier score and calibration error of exactly 0. Reusing the fixture's canonical events at the post-resolution validator seam rejected the first zero metric as missing or nonfinite with `WEEKLY_GATE_FORGED_OR_UNBOUND_SUMMARY`. The resolver was substituted to isolate the verifier. This is not a real prospective weekly gate run. |
| Low | D05 | The C17 restored migration test points to a deleted temporary tree and skips after cleanup, despite a durable pre-C backup. Redirecting that path in the test process to the retained backup ran the migration twice successfully on a temporary copy. |

## Code paths and reproductions

- **D01a/b.** Call `calibration.fit_release` with an evidence index, full UTC cutoff, a sentinel predeclaration, and `real_evidence=True`. Supply distinct base/count case lists through `replay_cases_origin_report`, and keep the earlier count selector fixed to `ast`. Vary only the mocked final holdout CRPS and Brier of the count arm around the base arm. `fit_release` discards release parameters at dispatch, then the origin function uses final metrics to select the arm. Trace refresh's truthy-result branch through versioned storage, the legacy serving key and the forecast input. See [dispatch](../fantasy_projections/calibration.py#L3990), [origin selection](../fantasy_projections/calibration_origin.py#L3269) and [refresh](../fantasy_projections/service.py#L2233).
- **D02.** Using the C25 test helper, construct `_outcome("1", "2025-11-01", game="0022500001", known_from="2025-11-02T01:00:00Z")` and wrap it in `_store([row])`. Build a source manifest and validate it with both `source=None` and `source=manifest`. Then pass each of the original store and manifest to `build_training_label_snapshot` with `fit_cutoff="2025-12-20T12:00:00Z"`, `require_authoritative=True`, and `scoring_weights={"pts": 1}`. Both snapshots contain `2025-11-01|0022500001|1` as authoritative. See [manifest verification](../fantasy_projections/ml_features.py#L5454) and [snapshot producer](../fantasy_projections/ml_features.py#L7420).
- **D03.** Import two same-league/season/week-8 rows. Use Nov 1 for the first edition's known and observed times, then Nov 10 for the correction's claimed known time and Dec 10 for its explicit observation. Move the boundary end from Dec 8 to Dec 9. The normal scoped resolver returned the correction at both Dec 5 and Dec 11 with `verified=true`. See [calendar selection](../fantasy_projections/schedule.py#L828) and [origin adapter](../fantasy_projections/replay_origin.py#L3728).
- **D04.** Use the C04 `make_fixture` and `_evaluate` helpers unchanged for metrics and canonical event bytes. At the validator boundary only, inject a resolver result and binding identified as authoritative, then call `validate_weekly_gate_summary`. The zero Brier is rejected before metric-hash comparison. See [weekly verifier](../fantasy_projections/weekly_gate.py#L4194).
- **D05.** Run `fantasy_projections.test_role_event_revisions.RoleEventMigrationTest` with a process-local path substitution for the deleted workspace copy. The retained input was `data/backups/player-projections-main-backup-20261224-183136.sqlite3`, and the test itself copied it to scratch. See [test path](../fantasy_projections/test_role_event_revisions.py#L863).

## Independent regression and integrity checks

- Ran the 22 C-numbered test modules with the pinned Python environment. Of 275 tests, 273 passed on the initial run and two could not open a localhost listener in the sandbox. Reran those two named cases with localhost access and both passed, covering scorecard/evaluation and player-history HTTP routes. The targeted suite does not cover the failing branches described above.
- Commands, from the project root:

  ```bash
  mapfile -t modules < <(
      rg --files fantasy_projections -g 'test*.py' |
      rg 'test_.*c[0-9][0-9]' |
      sed -e 's|/|.|g' -e 's|\.py$||' |
      sort
  )
  env PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 \
      fantasy_projections/.venv/bin/python -m unittest "${modules[@]}"
  env PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 \
      fantasy_projections/.venv/bin/python -m unittest -v \
      fantasy_projections.test_c09_final_completion.C09FinalCompletionTest.test_cli_api_as_of_and_ordinary_consumers \
      fantasy_projections.test_c15a_history_participation.AppearanceMembershipAndScoreSeparationTest.test_http_cli_service_last_n_team_games_share_identity_and_thresholds
  ```


- An additional run of `test_calibration_selection_gate`, `test_exact_weekly_probability` and `test_role_event_revisions` passed 43 tests. The remaining C17 test skipped by default and passed with the durable backup path substitution described above.
- The live source matched all 780 archived manifest entries, with zero missing or mismatched files. The manifest covers 287 source and 493 support entries. The work area contained the README and the three expected layout symlinks.
- The main DB SHA-256 matched the recorded post-merge hash `f548e75e8bcf843764383670bcb01f878059915d5e4576bc40f0d13901cf01b3`. A read-only check returned `quick_check=ok` and zero foreign-key findings, with 42,546 appearance rows and 10 snapshots. The C17 retained-backup rerun passed.
- No genuine earlier-fold OOF packages, authoritative weekly event sample or forecast-performance evidence was generated by this audit. The released `quarter-role-closing-6` model and candidate activation state were left as found.

The six open assignments and their integration checks are in the [active improvement roadmap](../plan/next-model-improvements.md#corrective-goal-after-the-c-merge).
