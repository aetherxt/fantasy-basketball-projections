# Fantasy projections directory

Start with [usage.md](../usage.md) for CLI and HTTP examples, [runbook.md](runbook.md) for operation and architecture, and [tasks.md](tasks.md) for pending work. The package lives in `model/`. The active model is `quarter-role-closing-6`. Model experiments and historical run artifacts sit alongside the serving code so they can be evaluated with the same scoring and evidence contracts.

## Top-level layout

| Directory | Purpose |
| --- | --- |
| [model/](../model/) | Runtime pipeline, experimental modules, API contract and shared fixtures. The test-name entries here are compatibility links. |
| [tests/](../tests/README.md) | Editable regression suites and instructions for running them. |
| [plan/](README.md) | Main plan, task queue, directory map and completed task indexes. |
| [research-notes/](../research-notes/README.md) | Forecast methodology, data sources, interface design and player lookup research. Use the canonical files in this directory. |
| [implementation/](../implementation/README.md) | Current evaluation evidence and files required by tests and replay. |
| [data/](../data/) | Active SQLite database and retained backups. |

## Main pipeline

### Request, source and storage

| File in `model/` | Role |
| --- | --- |
| `__main__.py` | CLI parser and local HTTP handlers. Dispatches roster and player requests, explicit refresh, history, evaluation and research commands. |
| `openapi.json` | Served JSON contract for the local HTTP API. |
| `service.py` | Orchestrates refresh, saved forecast reads and public response assembly. Coordinates data import, evidence selection, calibration and prediction, then publishes a revision transactionally. |
| `sources.py` | Sleeper and NBA input adapters, archive normalization, identity mapping and source validation. |
| `nba-player-names.json` | NBA ID and name index for joining Sleeper players to NBA history. Includes the source snapshot and official final box IDs used to build it. Refreshes also use names from newly imported official finals. |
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
| `prospective_contract.py`, `prospective_eval.py` | Prospective-2027 producer/consumer contract (canonical case, manifest, immutable forecast store, separate final-label package) and the shared retrospective input envelope, scoring/metrics and evaluation runner. |
| `episode_grade.py`, `prospective_protocol.py` | Separately importable role-episode grader (original next-game metric parity plus sustained-expansion endpoint) and the frozen prospective H24 protocol representation/validator. |
| `pretip_serving.py`, `pretip_capture.py`, `pretip_grade.py` | Prospective H24 producer arms and origin-known universe enumeration/capture/preflight/resume commands; separate verified-final label ingestion, idempotent grading and scorecard commands. |
| `challenger_prior.py`, `challenger_robust_workload.py`, `challenger_duration.py`, `challenger_dispersion.py`, `challenger_rotation.py`, `challenger_joint_weekly.py`, `challenger_ensemble.py`, `challenger_sequence.py` | Part II challenger adapters for the bounded retrospective diagnostics (opening-role prior, robust workload, duration hazard, dispersion, feasible team rotation, joint weekly/matchup draws, adaptive ensemble, sequence minutes). Diagnostic-only; none is wired into serving or the dashboard. |
| `fixtures/` | Shared checked-in fixtures used by regression tests and replay tools, including `fixtures/prospective-2027/` (contract/envelope plus per-challenger fixtures), `fixtures/part1_task2/` (episode grader) and the rotation/weekly fixtures used by II.6. |

## Documentation map

| Document | What it covers |
| --- | --- |
| [Project plan](plan.md) | Product scope and future dashboard, retraining and Lock-In decisions. |
| [Active tasks](tasks.md) | Current assignments, dependencies and acceptance checks. |
| [Workflow](workflow.md) | Task specification, audit, merge, file placement and cleanup. |
| [Runbook](runbook.md) · [API usage](../usage.md) | Local operation, maintenance commands and consumer examples. The [OpenAPI file](../model/openapi.json) defines the HTTP contract. |
| [DB and data consolidation](db-consolidation.md) | Inventory, authority tiers, canonical-machine rules, bundle/verify/rollback commands for moving the local `data/` tree between machines. |
| [Research notes](../research-notes/README.md) | Model, data-source, interface and player lookup design notes. |
| [Completed work](next-model-improvements-legacy.md) | Completed work summaries, historical release gates and commands for retrieving retired docs from Git. |
| [Implementation index](../implementation/README.md) | Retained evaluations, verification artifacts and support layout. |

The [completed work index](next-model-improvements-legacy.md#recover-older-reports) gives Git recovery commands for historical debugging reports and handoffs.

## Storage and archives

- Keep all local runtime data under this checkout's gitignored `data/` tree, never in the parent Documents folder: active SQLite store (`data/player-projections.sqlite3` plus sidecars), public archive inputs (`data/archive/`), saved Sleeper inputs (`data/sleeper/<league>/`), synthesized schedule (`data/schedule.json`), fetch report (`data/fetch-report.json`), consistent snapshots (`data/eval/prospective-2027/working/`), capture store and grading roots (`data/eval/prospective-2027/`). `sources.DATA_ROOT` points at `<project>/data`; `data/backups/` holds local restore points and test inputs. Check executable references and verify a replacement before retiring an individual backup.
- To move or reconcile the local `data/` tree between machines, follow the [DB and data consolidation plan](db-consolidation.md); it records the current hashes/slots and the export, pointer-rebase, verification and rollback steps.
- `model/.venv/` is the shared local environment. [requirements.txt](../requirements.txt) lists core dependencies.
- Evaluation inputs and durable reports live under `implementation/`. Existing manifests, fixtures and frozen reports may require their recorded relative paths. Use the implementation index to distinguish those from historical drafts and progress reports available through Git.
- `implementation/prospective-2027/` holds the prospective-2027 batch evidence: `coordinator/` (contract brief, checkpoint, merge log, reviewer handoffs), `protocol/` (current frozen H24 v2 protocol, the byte-identical archived v1 protocol, drafts and manifests), `part-1-task-*` / `part-2-task-*` per-task handoffs, manifests, scorecards and bounded diagnostic stores, and the Part I.5 audit-fix evidence under `part-1-fix-1/`, `part-1-fix-4/` (including the 2027-01-01/02 live-run copies under `live-20270101/`), and `part-1-fix-5/` (with Fix 5's archived rotation-v1 code, archived v1 fixture under `rotation-fixture-v1/`, synthetic rehearsal and prior parity evidence); the regenerated rotation v2 evidence is under `part-2-task-5/diagnostic-2/`, a partial II.6 v2 recheck is under `part-2-task-6/rotation-v2-recheck/` (script `rotation_v2_recheck.py`), and the active fixture (`fb442881…`) replaces the archived v1 fixture. Top-level `implementation/part-*` reports and `implementation/merge-20261231-043000.md` / `merge-20270101-180500.md` link them; `plan/implementation-agent.md` records how the gitignored local data is rebuilt/updated and `implementation/scripts/fetch_local_data.py` performs the public-source fetch.
- `data/eval/prospective-2027/` (gitignored, retained locally) holds the v1 live H24 capture store and universe/capture manifests (`capture/`), the successor v2 capture root (`capture-v2/`), verified final-label packages and revision-keyed grades (`grading/`), the private consistent snapshot used for read-only live capture (`working/pretip-20261230T1400Z.sqlite3` for v1; a fresh v2 snapshot for successor capture) and the derived envelope cache. The main `data/player-projections.sqlite3` is read-only to all prospective commands. Live data was rebuilt inside the workspace on 2027-01-01/02 (archive through 2026-12-31; snapshots and four captured v2 slots under `data/eval/prospective-2027/`), then refreshed by a clean rebuild on 2027-01-02T06:51Z for the canonical working DB/inputs (archive through 2027-01-01; old vintage backed up under `data/backups/pre-rebuild-20270102T064900Z/`; pinned snapshots and capture/grade evidence unchanged; see the [clean rebuild report](../implementation/clean-db-rebuild-20270102.md)); Fix 5's synthetic rotation rehearsal uses its own bounded DB/archive under `implementation/prospective-2027/part-1-fix-5/rotation-synthetic/`.
- `model/subagent_work/` is temporary checkout space. Its README and layout links are the standing contents; `data` points to `../../data` (this checkout's local data tree), while `fantasy-web` and `research` are retained historical parent-workspace links. Root `BASELINE_PATH.txt` and `BASELINE_RUN_STAMP.txt` are retained references for historical reproduction tools. New runs use their own scratch and metadata.
- The work archive contains unique pre-Git artifacts and references to retained backups. Use the [archive inventory](../implementation/artifacts/historical-work-archive/README.md) to extract only what a reproduction needs.
