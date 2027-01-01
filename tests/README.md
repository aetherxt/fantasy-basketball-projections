# Regression tests

The editable test modules live here. Run them from the project root using the package-qualified names for the current subject suites. The `model/test_*.py` entries are compatibility links, so current commands and relative imports between suites resolve through the forecast package.

```bash
PYTHONDONTWRITEBYTECODE=1 model/.venv/bin/python -m unittest \
  model.test_saved_forecast_reads

mapfile -t suites < <(printf '%s\n' model/test_*.py | sed 's/\.py$//;s@/@.@g')
PYTHONDONTWRITEBYTECODE=1 model/.venv/bin/python -m unittest "${suites[@]}"
```

HTTP tests require local loopback. Tests use the system temporary directory. Set `TMPDIR` to an existing writable directory to choose another filesystem. The fixture and OpenAPI links support existing tests that resolve paths from their test file. Keep those shared inputs canonical under `model/`. Add behavioral coverage to an existing suite where practical and retire a test only after its contract is gone or equivalent coverage exists. [Project directory](../plan/directory.md)

## Subject suites

| Behavior | Main grouped suites |
| --- | --- |
| Schedule changes and fantasy week eligibility | `test_schedule_import`, `test_week_boundaries` |
| Public API and saved forecast reads | `test_api_contract`, `test_saved_forecast_reads` |
| Source publication and validation | `test_archive_imports`, `test_publication_and_source_timing`, `test_injury_sources`, `test_final_coverage` |
| Player history, lineup and role | `test_discipline_and_starters`, `test_role_evidence`, `test_forecast_role_inputs`, `test_historical_opportunities` |
| Scoring and measured opportunities | `test_scoring_inputs`, `test_opportunity_and_matchup_rates` |
| Origin-scoped inputs and model evidence | `test_replay_context`, `test_training_source_provenance`, `test_composer_evidence`, `test_evaluation_provenance` |
| Artifact verification and release | `test_fixture_integrity`, `test_weekly_release`, `test_weekly_grade_revision`, `test_model_readiness`, `test_prospective_capture` |
| Prospective-2027 contract, envelope and evaluation runner | `test_prospective_contract`, `test_prospective_eval` |
| Task 2 erratum timing and role-episode grading | `test_online_predict_timing`, `test_episode_grade` |
| Prospective H24 producer, capture and grader | `test_pretip_capture` (incl. `LivePublicationClockTests`), `test_pretip_grade`, `test_prospective_protocol_successor` |
| Online role-update profile/prior update rule | `test_online_role_eval`, `test_challenger_prior`, `test_online_predict_timing`, `test_online_cohorts`, `test_online_grade` |
| Part II challenger adapters (bounded retrospective diagnostics) | `test_challenger_prior`, `test_challenger_robust_workload`, `test_challenger_duration`, `test_challenger_dispersion`, `test_challenger_rotation`, `test_challenger_joint_weekly`, `test_challenger_ensemble`, `test_challenger_sequence` |
| Part II follow-up retained-evidence diagnostics (signed median bias, teammate-absence redistribution) | `test_challenger_bias`, `test_challenger_absence` |

Search by the test method name when a historical report names an old assignment module. New regression cases belong beside the existing contract or entry point they exercise. Keep separate suites for large subsystems when combining them would obscure the setup or shared fixtures.

## Fixture and test cleanup

`tests/fixtures` is a symlink to the checked-in `model/fixtures/` directory. Preserve the canonical fixtures used by the tests, replay commands and checksum verifier. To retire a fixture, check for file reads, manifest entries, and hashes in the verifier as well as references by basename. The separate `implementation/fixtures/` directory is part of implementation evidence.

Before dropping a regression, check which contract and failure modes it covers and whether discovery already runs the same test elsewhere. Import fixture helpers through the owning module when they live on a `unittest.TestCase` class. Importing the class itself makes discovery run its cases again. Check the executable API contract in OpenAPI tests and review prose in the documentation instead of pinning its wording in regression tests.
