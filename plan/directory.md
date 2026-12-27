# Fantasy projections directory

Start with [usage.md](../usage.md) for CLI and HTTP examples, [runbook.md](runbook.md) for operation and architecture, and [tasks.md](tasks.md) for pending work. The package lives in `fantasy_projections/`. The active model is `quarter-role-closing-6`. Model experiments and historical run artifacts sit alongside the serving code so they can be evaluated with the same scoring and evidence contracts.

## Top-level layout

| Directory | Purpose |
| --- | --- |
| [fantasy_projections/](../fantasy_projections/) | Runtime pipeline, experimental modules, API contract and shared fixtures. The test-name entries here are compatibility links. |
| [tests/](../tests/README.md) | Editable regression suites and instructions for running them. |
| [plan/](README.md) | Main plan, task queue, directory map and completed task indexes. |
| [research-notes/](../research-notes/README.md) | Forecast methodology, data sources, interface design and player lookup research. Earlier plan paths still resolve. |
| [implementation/](../implementation/README.md) | Implementation reports, audits, merge history and evidence. |
| [data/](../data/) | Active SQLite database and retained backups. |

## Main pipeline

### Request, source and storage

| File in `fantasy_projections/` | Role |
| --- | --- |
| `__main__.py` | CLI parser and local HTTP handlers. Dispatches roster and player requests, explicit refresh, history, evaluation and research commands. |
| `openapi.json` | Served JSON contract for the local HTTP API. |
| `service.py` | Orchestrates refresh, saved forecast reads and public response assembly. Coordinates data import, evidence selection, calibration and prediction, then publishes a revision transactionally. |
| `sources.py` | Sleeper and NBA input adapters, archive normalization, identity mapping and source validation. |
| `schedule.py` | NBA schedule revisions, Sleeper week boundaries, publication timing and point-in-time calendar selection. |
| `player_schedule.py` | Builds the player game set and forecast-window context. |
| `injury_report_history.py` | Retains dated injury report editions and supports historical report selection. Live status gating is wired by refresh. |
| `source_coverage.py` | Tracks availability and missing source coverage. |
| `import_integrity.py` | Tracks import state and checks source/import integrity. |
| `final_coverage.py` | Validates official and archive finals, participation and starter evidence, and tracks incomplete games and corrections. |
| `final_resolution.py` | Resolves which final evidence is usable by grading consumers. |
| `revision_store.py` | Stores and resolves point-in-time source revisions, publication identity and observation metadata. |
| `utc_order.py` | Normalizes timezone-aware timestamps and orders equivalent UTC instants. |
| `snapshot_identity.py` | Verifies saved forecast identities, publication cutoffs, conflicts and fallbacks. Ordinary repeat reads reuse verified summaries. |
| `feature_revisions.py` | Stores and resolves versioned feature observations at a cutoff. |
| `retention.py` | Snapshot and scorecard retention and opt-in pruning. |
| `input_retention.py` | Source and feature revision retention, including protections for inputs pinned by artifacts. |
| `checksums.py` | Shared file and canonical JSON checksum helpers. |
| `fixture_integrity.py` | Verifies required fixtures, source manifests, archived checksums and their portability. |

### Forecast and response

| File | Role |
| --- | --- |
| `replay_origin.py` | Builds the evidence available at a forecast origin and invokes the production-equivalent forecast. Shared by refresh and replay. |
| `model.py` | Generates game-level minutes, box-score and fantasy-score distributions, combining historical donors and structured simulation. |
| `profile_donors.py` | Validates usable historical box, quarter, count and closing inputs for forecast profiles. |
| `context.py` | Matchup and team context, including teammate participation splits. |
| `periods.py` | Period exposure and stat-evidence handling used inside game-level forecasts. |
| `closing.py` | Closing-game features and conditional scoring context. |
| `closing_revisions.py` | Point-in-time closing feature revisions. |
| `scoring_line.py` | Canonical stat-line validation and league scoring calculations. |
| `calibration.py` | Calibration fitting, application and release selection. |
| `calibration_origin.py` | Origin-aware calibration fitting and case selection. |
| `lead_calibration.py` | Lead-time calibration fit, storage and selection. |
| `lead_fit_evidence.py` | Validates the retained evidence behind lead calibration fits. |
| `lead_release_evidence.py` | Verifies the fit, held-out data and review evidence for lead calibration release. |
| `player_outputs.py` | Shapes player-level forecast summaries for callers. |
| `thresholds.py` | Computes threshold attainment and exceedance from forecasts or history. |
| `history_window.py` | Selects recent appearance and team-game history windows. |
| `history_aggregates.py` | Computes historical averages and coverage-aware aggregates. |
| `weekly.py` | Weekly game summaries and distributions, including short fantasy weeks. |
| `form.py` | Summarizes role and form changes, distinguishing opportunity from conversion where evidence exists. |
| `advanced_stats.py` | Adds supported advanced-stat context and reports coverage gaps. |
| `opportunities.py` | Handles observed opportunities such as potential assists and rebound chances. |
| `opportunity_denominator.py` | Selects and validates rate denominators for opportunity features. |
| `role_events.py` | Stores and resolves dated role evidence and corrections. |
| `game_sets.py` | Validates which requested games contribute to a forecast, decision or grade. |
| `lock_in.py` | Computes Lock-In odds and records, resolves and finalizes decisions against saved revisions. |
| `lock_in_migrations.py` | Maintains the Lock-In schema and compatibility migrations. |
| `scorecard.py` | Grades saved forecasts and reports historical accuracy and threshold performance. |
| `scorecard_migrations.py` | Maintains the scorecard schema and backfills. |
| `grading_evidence.py` | Handles retained provenance needed to substantiate grades. |
| `result_evidence.py` | Classifies outcomes and whether their box and discipline evidence supports scoring. |
| `weekly_gate.py` | Reconstructs and verifies weekly Lock-In evidence for model validation and release gates. |

The normal read path is `__main__.py → service.py → snapshot_identity.py → response builders`. An explicit refresh adds source ingestion, `replay_origin.py`, and `model.py` before publishing. Historical evaluation should use evidence available at the forecast cutoff and grade outcomes separately.

## Evaluation and experimental code

These files share the package but have a different purpose from everyday roster reads. Their presence establishes engineering support for evaluation, while eligibility depends on the evidence tracked in [tasks.md](tasks.md).

| Files | Role |
| --- | --- |
| `backtest.py`, `evaluation.py` | Backtest orchestration and saved-forecast evaluation summaries. |
| `replay_targets.py`, `replay_labels.py`, `prospective_sample.py`, `readiness.py` | Canonical replay targets, cutoff-aware labels, prospective sampling and evidence-readiness checks. |
| `form_replay.py`, `form_validation.py`, `advanced_validation.py`, `closing_validation.py`, `opportunity_validation.py`, `role_validation.py`, `lead_calibration_replay.py`, `weekly_validation.py` | Evaluation harnesses for the corresponding feature or forecast. |
| `absence_pilot.py`, `short_game.py`, `thin_history.py`, `joint.py`, `joint_validation.py` | Teammate absence, short-game risk, sparse-history and joint simulation challengers and checks. |
| `ml_features.py`, `ml_replay.py`, `ml_replay_runner.py`, `ml_evidence_kind.py` | Point-in-time datasets, artifact contracts, replay orchestration and evidence classification. |
| `ml_direct.py`, `ml_direct_oof.py` | Direct fantasy-score model and its out-of-fold export. |
| `ml_forest.py`, `ml_forest_oof.py` | Forest-weighted historical box-score model and its out-of-fold export. |
| `ml_minutes.py`, `ml_minutes_oof.py`, `ml_counts.py`, `ml_counts_oof.py`, `ml_shooting.py` | Minutes, count and shooting heads, with chronological exports for component evaluation. |
| `ml_components.py`, `ml_components_real.py`, `ml_components_a09d.py`, `ml_composer_evidence.py` | Compose coherent box-score draws, export real or contract-fixture components, and verify consumed donor evidence. |
| `ml_prediction_contract.py`, `ml_scoring_adapters.py` | Prediction formats and common scoring adapters for matched comparisons. |
| `ml_candidate_identity.py`, `ml_ensemble.py`, `ml_ensemble_a10b.py`, `ml_ensemble_evidence.py`, `ml_ensemble_fit_ledger.py` | Candidate binding, distribution ensembles, comparison runners and fit/evidence validation. |
| `test_*.py`, `fixtures/` | Regression tests and checked-in fixtures. Letter-number tests trace corrective assignments. Some use durable backup databases or a local HTTP server. |

## Documentation map

| Document | What it covers |
| --- | --- |
| [plan.md](plan.md) | Project scope, implementation direction and research map. |
| [research-and-model.md](../research-notes/research-and-model.md) | Model design and research rationale. |
| [algorithm-research.md](../research-notes/algorithm-research.md) | Detailed forecasting, ensemble and statistical methodology. |
| [data-acquisition.md](../research-notes/data-acquisition.md) | Source choices, Python access, evidence quality and storage tradeoffs. |
| [local-json-interface.md](../research-notes/local-json-interface.md) | Design for roster/player HTTP and JSON interfaces. Use `openapi.json` and [usage.md](../usage.md) for the live contract. |
| [player-lookup-form.md](../research-notes/player-lookup-form.md) | Player lookup and interpretation of role changes versus anomalous games. |
| [tasks.md](tasks.md) | Active backlog and evaluation gates. [Project workflow](workflow.md) covers audit, merge and cleanup instructions. The old `next-model-improvements.md` name is a compatibility symlink. |
| [next-model-improvements-legacy.md](next-model-improvements-legacy.md), [corrective-d-legacy.md](corrective-d-legacy.md) | Completed assignments, archived acceptance criteria and links to merge evidence. |
| `corrective-audit/`, `corrective-followup/`, `corrective-second-followup/` | A, B and C assignment briefs kept for traceability. Use the legacy roadmap to navigate by goal. |
| `implementation/part-*-task-*.md`, `implementation/feature-*.md` | Feature and model implementation reports, experiments and predeclarations. |
| `implementation/goal-corrective-*.md`, `audit-*.md`, `merge*.md` | Per-assignment reports, independent findings and integration checkpoints. Use the summaries below before opening individual artifacts. |

## Historical run summaries

| Run | Result and where to look |
| --- | --- |
| Parts I–II and early merges, Dec 19–20 | Added scoring and lookup improvements, role/form and schedule features, and model challengers. Keep the predeclarations and experimental exports for matched evaluation. The [legacy roadmap](next-model-improvements-legacy.md) indexes the task reports. |
| A corrective merge, Dec 22 | Integrated the first broad evidence, artifact and point-in-time repair wave. Retired assignment worktrees into a content-addressed archive. [Merge](../implementation/merge-20261222-210553.md) · [Archive index](../implementation/artifacts/historical-work-archive/README.md) |
| B corrective follow-up, Dec 23 | Integrated follow-up evidence and replay fixes. [Merge](../implementation/merge-20261223-101609.md) |
| C corrective follow-up, Dec 24 | Integrated source authority, provenance, grading and replay fixes. [Merge](../implementation/merge-20261224-192318.md) |
| D staging and promotion, Dec 26 | Merged 50 assignment patches, promoted staging onto main, and restored compatibility with legacy snapshot hashes. The broad staging failures are historical evidence for the subsequent debugging batch. [Checkpoint](../implementation/merge-checkpoint-d-20261226T144500Z.md) · [Promotion](../implementation/merge-20261226-163115.md) |
| D verification and repair, Dec 27 | Reproduced and grouped 59 failure/error entries and D31b archive findings, then repaired product and fixture issues. The final run also checked non-D suites and retired the D worktrees. [Audit](../implementation/audit-main-verification-20261227-022400.md) · [Repair merge](../implementation/merge-20261227-051122.md) |
| D51, Dec 27 | Optimized repeat saved-snapshot reads with checked identity summaries and preserved cutoff, conflict and fallback behavior. [Merge](../implementation/merge-20261227-083143.md) |

## Storage, archives and cleanup

- **Runtime state:** `data/player-projections.sqlite3` is the active database. SQLite WAL/SHM sidecars and `player-projections.refresh.lock` are managed by SQLite or refresh. Preserve them during cleanup. `requirements.txt` describes runtime dependencies and `fantasy_projections/.venv/` is the pinned local interpreter and dependency environment.
- **Restore and regression inputs:** `data/backups/` held about 874 MiB at inventory time. Keep the pre-D promotion rollback and the Dec 21 backup used by retained-data regression tests. Older snapshots may contain unique historical observations. Before retiring an individual backup, resolve references in test code, replay commands, source manifests and the historical archive inventory, then confirm a verified replacement exists.
- **Historical archive:** `implementation/artifacts/historical-work-archive/` held about 446 MiB. Its ZIP already deduplicates identical file bytes and references durable backups where possible. Use the archive index to recover individual files into a temporary directory.
- **Evaluation inputs:** `implementation/artifacts/part2/` held about 42 MiB. Other named artifact folders contain fitted samples, replay evidence or synthetic validation fixtures. The `implementation/contract/`, `fixtures/`, `manifest/` and `scripts/` folders are support material for reproductions and integrity checks. Preserve them while model evaluation is pending.
- **Run evidence:** The remaining folders under `implementation/` contain checkpoint and merge evidence, archived handoffs, assignment patches, checksums and logs. The D staging and debugging logs are small relative to the databases and compressed history. The summaries above provide the short route through those records. Signed or checksummed manifests, rollback patches and referenced artifacts remain available at their original paths.
- **Working copies:** `fantasy_projections/subagent_work/` contains its README and three symlinks into the shared workspace. The completed D copies are already retired. Never follow these symlinks when cleaning. Root `BASELINE_PATH.txt` and `BASELINE_RUN_STAMP.txt` identify the retired D baseline for historical tooling and checksums. The baseline path is no longer an active checkout.
