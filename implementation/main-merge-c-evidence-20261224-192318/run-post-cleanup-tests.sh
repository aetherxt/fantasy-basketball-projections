#!/usr/bin/env bash
set -u
cd /home/aether/Documents/fantasy/fantasy-projections
S=/tmp/opencode/main-c-20261224-183111
PY=/home/aether/Documents/fantasy/fantasy-projections/fantasy_projections/.venv/bin/python
start=$(date -u +%s)
env -u FANTASY_PROJECTIONS_BASELINE_DB OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 NUMEXPR_NUM_THREADS=2 PYTHONDONTWRITEBYTECODE=1 PYTHONPYCACHEPREFIX=$S/pycache TMPDIR=$S/tmp "$PY" -m unittest \
 fantasy_projections.fixtures.pit_cutoff.test_contract \
 fantasy_projections.fixtures.pit_revision.test_contract \
 fantasy_projections.test_c03_source_verification \
 fantasy_projections.test_c04_weekly_gate_binding \
 fantasy_projections.test_c05_decision_evidence_asof \
 fantasy_projections.test_c06_replay_response_order \
 fantasy_projections.test_c08_injury_origin_history \
 fantasy_projections.test_c09_final_completion \
 fantasy_projections.test_c10b_origin_context \
 fantasy_projections.test_c11_prefix_fit_cache \
 fantasy_projections.test_c15a_history_participation \
 fantasy_projections.test_c16a_form_weekly_replay \
 fantasy_projections.test_c16c_replay_scoring_evidence \
 fantasy_projections.test_c24_league_season_scope \
 fantasy_projections.test_c25_training_label_source_binding \
 fantasy_projections.test_calibration_selection_gate \
 fantasy_projections.test_calibration_target_labels \
 fantasy_projections.test_checksums \
 fantasy_projections.test_closing_evidence \
 fantasy_projections.test_b07_finalization_idempotence \
 fantasy_projections.test_lock_in_evidence \
 fantasy_projections.test_lead_calibration \
 fantasy_projections.test_lead_fit_evidence_c13 \
 fantasy_projections.test_lead_release_selection \
 fantasy_projections.test_history_aggregates_c15b \
 fantasy_projections.test_replay_labels_c16b \
 fantasy_projections.test_ml_c23a_composer_donor_evidence \
 fantasy_projections.test_ml_core_source_completeness \
 fantasy_projections.test_ml_counts_case_eligibility \
 fantasy_projections.test_ml_direct_label_cutoffs \
 fantasy_projections.test_ml_evidence_kind_c02 \
 fantasy_projections.test_ml_forest_case_eligibility_c19a \
 fantasy_projections.test_ml_forest_tuning_cutoffs \
 fantasy_projections.test_ml_residual_evidence_c23b \
 fantasy_projections.test_ml_origin_universe \
 fantasy_projections.test_opportunity_denominator_c20 \
 fantasy_projections.test_profile_donors_c18 \
 fantasy_projections.test_injury_report_history \
 fantasy_projections.test_ml_scoring_line \
 fantasy_projections.test_ml_replay_runner \
 fantasy_projections.test_fixture_integrity \
 fantasy_projections.test_source_coverage \
 fantasy_projections.test_readiness \
 fantasy_projections.test_import_integrity \
 fantasy_projections.test_input_retention \
 fantasy_projections.test_finalization_asof \
 fantasy_projections.test_retention_utc \
 fantasy_projections.test_role_event_revisions \
 fantasy_projections.test_projections.ProjectionTest.test_league_scoring_and_stacked_bonus \
 fantasy_projections.test_projections.ProjectionTest.test_doubtful_excluded_even_against_negative_score \
 fantasy_projections.test_projections.RetentionTest.test_retention_is_off_by_default_and_resolves_explicit_windows \
 fantasy_projections.test_projections.RetentionTest.test_refresh_api_validates_retention_days_before_refresh \
 fantasy_projections.test_projections.JointAndOpportunityTest.test_validate_line_rejects_invalid_and_scores_bonuses \
 fantasy_projections.test_projections.LockInDecisionTest.test_lock_in_pending_dnp_strict_ties_and_append_only_supersession \
 > $S/post-cleanup-tests.log 2>&1
rc=$?
end=$(date -u +%s)
elapsed=$((end-start))
printf 'exitCode=%s\nseconds=%s\nstarted=%s\nfinished=%s\n' "$rc" "$elapsed" "$(date -u -d @$start +%Y-%m-%dT%H:%M:%SZ)" "$(date -u -d @$end +%Y-%m-%dT%H:%M:%SZ)" > $S/post-cleanup-tests-result.txt
exit $rc
