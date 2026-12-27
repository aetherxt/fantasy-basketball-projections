# Goal Corrective C16c — Correct absence, advanced and related statistical replay scoring evidence

**Assignment:** C16c (second post-merge corrective goal), brief
`plan/corrective-second-followup/c16c-absence-advanced-replays.md`
**Track (writable source/tests/docs):**
`/home/aether/Documents/fantasy/fantasy-projections/fantasy_projections/subagent_work/fantasy-projections-track-goal-corrective-c16c-20261223-180348`
**Baseline (read-only):**
`/home/aether/Documents/fantasy/fantasy-projections/fantasy_projections/subagent_work/fantasy-projections-baseline-goal-corrective-c-20261223-180348`
**Shared handoff root:**
`/home/aether/Documents/fantasy/fantasy-projections/fantasy_projections/subagent_work/fantasy-projections-goal-corrective-c-shared-20261223-180348`
**Status:** Implemented and verified in the isolated track against synthetic
fixtures and temporary SQLite copies. No main/baseline/plan/shared-existing
source or data edit, no schema migration, no scoring/default/activation change.
Real predictive evidence remains unavailable; candidates stay inactive.

## Baseline hashes

- Baseline DB: `0b3f8b7a8205bc03312904da81fcfafc675606450a8d447ca5ff39330f621987`
- Main raw DB (unchanged): `a5f342656247c9b13bef61624edf07a6d06453a551af69b5c4ab7b5f8128418e`
- Plan `plan/next-model-improvements.md`:
  `4be4d68565b7d3b95990f45347c1b4dd916f9d2cb600454d2fe325997d0c9ac8`
- Baseline changed-file SHA-256:
  - `absence_pilot.py`: `c8d8b47a13422957704e2e5e4272718a81d20ec1367654b1d6295d807ace53d8`
  - `advanced_validation.py`: `75820125cc5fe179f57f1011a9425847fb2304e4a426c54a235269a9df1d3d38`
  - `opportunity_validation.py`: `a5c5ac4f9342088448ec5624086f449dc37bd8e2a2c4cea8915b27eddeac2b1a`
  - `closing_validation.py`: `3cc9dc49c4f8ce1410e5eaaf5609fc76720256b9db3ad907c4ac8d62247c74bf` (unchanged; existing behavior demonstrated)
  - `test_form.py`: `aa0e941bd7bd29b82c1ea92bbe364a06f82b4760e8253a6c88a877e1058d131b`
  - `test_projections.py`: `e1d891dda7f9ce0b824039bb8c1ef1cbf313cea06e8d921078ead716344e7868`
- Track changed-file SHA-256:
  - `replay_labels.py` (new): `4bfad3f94f5ddb60e77d340b690ab01f54761df80b751d32925465098b2f236d`
  - `absence_pilot.py`: `d4ed4952f298d669f8883417b1f6c49868b7e99f28bd7cb1f4fc3e5cfd1df20d`
  - `advanced_validation.py`: `2fa866a6bd51662e417a25db9385d88d87b336d315e8ac9678447a40caad4bb1`
  - `opportunity_validation.py`: `7f0190aee01f5fea67784e4319bafa2e12cd7503845e67bb3e227bfff7f943c2`
  - `closing_validation.py`: `3cc9dc49c4f8ce1410e5eaaf5609fc76720256b9db3ad907c4ac8d62247c74bf`
  - `test_c16c_replay_scoring_evidence.py` (new): `5530251b4f3eebc7bc8c0f39722afb39a53af548cff4ac6926627e9dbd3277d2`
  - `test_form.py`: `17cd168be950643ceb3f04e277faee176b18673c930ed3c15f5ac38f3605fd8e`
  - `test_projections.py`: `3d1dff5413b5ae7102f814bd388089d2064bd226287acbb509faeb065240b687`

## Scope

- Added a caller-side canonical replay label adapter (`replay_labels.py`,
  version `c16-replay-label-adapter-1`, label contract
  `c16-replay-label-1`) built only on shared canonical evidence components:
  `grading_evidence.classify`/`result_evidence.classify_result`,
  `final_resolution.resolve_appearance_at` plus C09
  `completion_check_at` (with a conservative `final_completion_at`
  normalisation fallback while C09's patch is unmerged), and
  `scoring_line.validate_scoring_line`.
- Rewired absence, advanced and opportunity replay paths to resolve as-of
  target revisions at explicit grade/fit cutoffs, exclude non-authoritative
  FPTS labels from authoritative FPTS metrics/CRPS/Brier/threshold grids/gate
  cohorts, keep explicit diagnostic samples/reasons, and compute separately
  valid stat targets (minutes/usage/assist/component counts) without
  promoting full fantasy-score authority.
- Validated C08 durable report-edition timing for teammate absence
  (`publishedAt`/`observedAt <= origin`, strict durable replay via
  `injury_report_history.replay_injuries_at` when durable editions exist);
  legacy archive/provider report_time-only rows retain the previously
  intended explanatory behavior but are labelled non-authoritative
  diagnostics with a coverage blocker. Postgame verification remains a
  separate stage with explicit known-pregame-absence vs postgame-only-DNP
  accounting.
- Validated advanced feature source identity/version/availability provenance,
  schedule/role/injury/closing/opportunity source labels, and opportunity
  feature source identity/units; missing-source paths are explicitly
  unavailable with blockers, no zero-fill.
- Checked `closing_validation.py` quantitative functions
  (`fixture_integrity_checks`, `_q4_closing_checks`,
  `reconcile_official_example`, `reconcile_fixture_examples`): no raw FPTS
  scoring/threshold consumer exists; existing missing-quarter and
  reconciled/current-version closing checks were verified and left unchanged.

## Reproduction before/after

Shared synthetic probe (`fixtures/c16c/c16c_replay_repro_probe.py`) run
against baseline and track with identical inputs; captured outputs are
`c16c_repro_baseline.json` / `c16c_repro_track.json` and
`c16c_replay_label_fixture.json`.

| Repro case | Baseline | C16c track |
| --- | --- | --- |
| Provisional row (`tf=-0.5,ff=-1`, discipline unverified) | shared classifier `provisional_summary_only`, but raw score 16.6 enters absence/advanced threshold grids (`trainingGames=8`, grid includes 16.6) | provisional kept diagnostic (`provisionalFpts=16.6`), excluded from authoritative thresholds (`trainingGames=4`; exclusion reasons `DISCIPLINE_UNVERIFIED_REQUIRED`=1, `LEGACY_BLANK_AVAILABILITY_DIAGNOSTIC`=1, `LABEL_KNOWN_AFTER_FIT_CUTOFF`=1, `REVISION_EXPIRED_BEFORE_CUTOFF`=1) |
| Absence provisional target metrics | `_line_metrics` returns `fptsCrps=0.0`, `meanStrictBeatBrier=0.0`, `fptsMedianMae=0.0` using raw 16.6 | `fptsCrps=null`, `meanStrictBeatBrier=null`, `fptsMedianMae=null`, `targetLabelStatus=provisional`, `fptsUnavailableReason=DISCIPLINE_UNVERIFIED_REQUIRED`; `minutesMedianMae`/`usageRateMae`/`assistRateMae` remain 0.0 from separately valid stat targets |
| Absence provisional grading | row graded with raw outcome, no label/authority fields | row retained diagnostic: `authoritativeFptsRows=0`, `diagnosticNonAuthoritativeRows=1`, `targetLabelStatus=provisional`, `authoritativeFpts=null`, `provisionalFpts=16.6` |
| Verified counts with missing full score (`tov` missing) | raw component actual returns 4.0 and raw star score could be computed with zero-filled/ignored field | label `pending` (`MISSING_REQUIRED_SCORING_EVIDENCE`), `authoritativeFpts=null`; `stat_target('ast')` valid `authoritative_stat_target` value 4.0 with `promotesFullFantasyScore=false`; stat-specific metrics stay available |
| After-cutoff correction (initial 16.6 saved Dec 9; corrected 25.1 saved Dec 11) | no cut-off revision adapter (`beforeCutoff` fields null; raw current outcome used) | Dec 10 cutoff resolves earlier `rev-fe937...` authoritative 16.6; Dec 12 cutoff resolves corrected `rev-f235...` authoritative 25.1 (tested in adapter, absence, advanced, opportunity paths) |
| Expired revision | no adapter check (`UNCHECKED_BASELINE_NO_ADAPTER`) | `labelStatus=unavailable`, `labelEligibility=unavailable_expired_revision`; stat target invalid; absence `grade_absence_outcomes` skips `targetRevisionExpired=1` |
| Opportunity target availability (postgame `known_from` after target origin) | target rows dropped against prediction origin: `candidatePlayerGames=0`, `casesByStat={stl:0,blk:0}` | target availability checked at label cutoff (Dec 2 23:59): `eligibleCandidatePlayerGames=4`, `casesByStat={stl:4,blk:4}`, authoritative stat targets with source revision identity |
| Missing opportunity feature source | baseline ignores source identity; no blocker | malformed-source rows excluded from observations/rolling (`featureRowsValidSource=10`, `featureRowsInvalidSource=2`), explicit blocker: 2 invalid rows, unavailable paths labelled, no zero-fill invented |
| Missing quarter in closing reconciliation | `_q4_closing_checks` returns `["missing_quarter"]`; fixture allOk true; no FPTS/threshold consumer | unchanged: same `["missing_quarter"]`, fixture allOk true, no raw scoring attach |

Additional targeted tests reproduce: historical report observed after origin
excluded (`reportRowsObservedAfterOrigin=1`) while durable published+observed
C08 edition selected and legacy report_time-only fallback labelled
non-authoritative; DB durable C08 `injury_report_editions` path via
`absent_pilot.collect_pregame_absence_cases(store, db=db)`; known pregame
reported-Out DNP vs postgame-only DNP (`postgameOnlyDnpPlayersNotReportedOutBeforeOrigin=1`,
recipient DNP skipped not scored zero); nonplayed targets accounted in
opportunity/advanced reports; expired revisions; same-cohort paired metrics;
insufficient authoritative cohorts keep gates failed.

## Changed files, functions, schema and API

No database schema/migration, no HTTP/OpenAPI route change, no plan edit, no
main source edit, no default/scoring/activation change.

- `fantasy_projections/replay_labels.py` (new; proposed shared C16 adapter for
  reconciliation with C16a/b/coordinator):
  - constants `ADAPTER_VERSION=c16-replay-label-adapter-1`,
    `LABEL_CONTRACT_VERSION=c16-replay-label-1`, label statuses, stat
    authority labels;
  - timestamps/cutoffs: `day_start`, `day_end`, `availability_info`,
    `parse_cutoff`;
  - completion: `normalize_completion` (prefers C09
    `final_resolution.completion_check_at`; falls back to
    `final_completion_at`; explicit `absent_legacy` when no coverage evidence);
  - appearance/evidence: `verify_appearance`, `classify_label`,
    `resolve_db_revision`, `resolve_record_at`, `resolve_target_label` (DB /
    in-memory revision intervals / direct row, exact vs date-only vs blank
    availability, future/expired/corrupt/DNP/provisional/pending);
  - stat targets: `stat_target` (canonical scoring-line validation for
    counts/minutes/rates, `promotesFullFantasyScore=false`, legacy diagnostic
    vs authoritative stat authority);
  - thresholds: `frozen_threshold_labels` (authoritative FPTS only, label
    counts, exclusion reasons, diagnostic sample, reusable revision resolver,
    explicit unavailable authority/blocker).
- `fantasy_projections/absence_pilot.py`:
  - `load_store` preserves row bodies (no injected public metadata) and keeps
    revision/availability maps;
  - `collect_pregame_absence_cases(..., db=None)`: C08 durable edition replay
    via `injury_report_history.replay_injuries_at(..., strict)` when durable
    editions exist; per-row report provenance classification
    (`durable_origin_edition`, `observed_after_origin`,
    `legacy_report_time_only`, etc.); observed-after-origin exclusion;
    `reportProvenance`/`reportCoverageBlocker`;
  - `verify_absence_cases`: `verificationTiming` postgame-only label,
    pregame-report vs postgame-only DNP counts/samples (cohort/features never
    changed by postgame verification);
  - `frozen_thresholds`: delegates to canonical
    `replay_labels.frozen_threshold_labels` at frozen cutoff;
  - `_line_metrics`/`_baseline_prediction_record`: authoritative FPTS
    gating with separate stat targets, per-metric availability/None handling,
    explicit diagnostic fields;
  - `grade_absence_outcomes(..., label_cutoff=None, db=None, source=None,
    completion_check=None, completion_hook=None)`: as-of target resolution,
    future/expired/corrupt/missing target exclusion, `excludedRows` diagnostic
    sample, DNP skip accounting, label-status summary; keeps `authoritativeFptsEligible`
    per surviving row; stat target values;
  - `_aggregate_metrics`/`_arm_aggregate`/`_paired_deltas`/`_bootstrap_paired`/
    `_subset_report`/`_decide_gate`: metric-specific valid counts, paired
    same-cohort handling, authoritative vs diagnostic subset counts, gate
    authoritative evidence fields; `_chronological_loo_records` and
    `_evaluate_overall_holdout` resolve fit/label cutoffs and exclude
    non-authoritative targets from authoritative overall metrics with
    diagnostics;
  - `replay(..., label_cutoff=None, fit_cutoff=None, db=None)`: explicit
    cutoffs, fit-label resolution for model training, authoritative gate
    records, `labelEvidence`/provenance/coverage blockers/evidence
    classification, additive CLI `--label-cutoff`, `--fit-cutoff`.
- `fantasy_projections/advanced_validation.py`:
  - origin-known appearance version store/prior row resolver
    (`_load_origin_version_store`, `_origin_known_rows`), feature source
    provenance validator (`_source_provenance_check`), target label/stat
    helper (`_target_label_for_case`);
  - `replay(..., label_cutoff=None, fit_cutoff=None, source=None,
    evidence_classification=None)`: uses origin-known league scoring snapshot
    via `joint_validation._load(origin=threshold_cutoff,
    target_date=start)`, canonical threshold labels, fit cutoff for training
    target residuals, label cutoff for evaluation targets;
  - `_collect_cases`: origin-known prior rows, canonical label/stat targets,
    separately valid stat metrics with `actualStats=None` for invalid stat
    targets, feature source verification flag;
  - replay arms/metrics/gates: authoritative FPTS cohort only for FPTS fit,
    CRPS/Brier/coverage/gate counts; component/rare-event metrics use
    stat-valid same cohorts; non-authoritative diagnostics and nonplayed rows
    reported; `labelEvidence` (cutoffs, label/source/stat counts, exclusion
    reasons, origin provenance for schedule/role/injury/closing/opportunity,
    coverage blockers, `candidateActivationAllowed=false`);
  - additive CLI `--label-cutoff`, `--fit-cutoff`.
- `fantasy_projections/opportunity_validation.py`:
  - feature source validator (`_feature_source_valid`, requiring feature
    version/source/identity/availableFrom);
  - `evaluate_rare_events(..., db=None, label_cutoff=None, source=None)`:
    target placement no longer checks postgame `known_from` against prediction
    origin; target label/revision resolved at label cutoff (DB or in-memory);
    separately valid `stl`/`blk` stat targets via canonical validator (no
    zero-fill for missing counts); nonplayed target accounting; explicit
    labelEvidence/excluded diagnostic samples/coverage blockers/provenance;
    missing/invalid feature source unavailable path;
  - CLI `--label-cutoff`; no-feature unavailable report carries provenance
    blocker; feature metadata retained.
- `fantasy_projections/closing_validation.py`: unchanged; checked functions
  (`fixture_integrity_checks`, `_q4_closing_checks`,
  `reconcile_official_example`, `reconcile_fixture_examples`) demonstrated
  existing correct missing-quarter/mismatch/reconciled-closing-version
  behavior; no scoring/threshold consumer to rewire.
- Tests:
  - `test_c16c_replay_scoring_evidence.py` (new, 12 tests): adapter,
    thresholds/grading, revisions/expiry, C08 report provenance/DB durable
    path, DNP vs postgame-only DNP, CLI entry points for absence/advanced/
    opportunity, missing source/quarter, provisional/missing full score.
  - `test_form.py`: absence test fixture rows now carry explicit
    `disciplineVerified`/`known_from` for intended authoritative contract
    fixtures (behavior expectations preserved).
  - `test_projections.py`: opportunity validation fixture rows now carry
    explicit `status`/`known_from` postgame availability (preserves intended
    case count without relying on blank legacy availability).

## Verification commands and results

All commands use the pinned venv
`fantasy_projections/.venv/bin/python` with
`OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 PYTHONDONTWRITEBYTECODE=1`.

1. `python -m py_compile` on changed/new modules + tests → `PY_COMPILE_OK`.
2. Targeted regression (new C16c tests + `test_form`, `test_advanced_stats`,
   `test_closing_evidence`, `test_replay_origin`,
   `test_injury_report_history`, `test_projections.JointAndOpportunityTest`):
   `Ran 156 tests in 7.227s`, `OK (skipped=3)` (three skips are pre-existing
   real-baseline/report fixtures unavailable in isolated track), exit 0.
3. Full suite in isolated track:
   `python -m unittest <all fantasy_projections/test_*.py>` →
   `Ran 1171 tests in 404.774s`, `FAILED (failures=1, errors=5, skipped=7)`.
   All six failures are `test_ml_replay_runner` tests failing only because the
   track's baseline `implementation/` copy is mode 555 (copied read-only; same
   baseline-identical environment issue recorded by C10a), not C16c logic.
4. Full suite rerun in a writable temporary copy of the same track source
   (`/tmp/opencode/c16c-writable-track`, cleaned after):
   `Ran 1171 tests in 448.834s`, `OK (skipped=7)`, `EXIT=0`.
5. CLI/readiness probes on a private copy of main DB
   (`/tmp/opencode/c16c-main-copy.sqlite3`, cleaned after; main raw hash
   `a5f342...` unchanged):
   - `python -m fantasy_projections.opportunity_validation --db <copy>
     --max-cases 1 --draws 2`: exit 0 in 1.7s; `status=unavailable`,
     `reason="No opportunity_features rows found..."`,
     `provenance.labelAdapterVersion=c16-replay-label-adapter-1`,
     `evidenceClassification=unavailable_no_opportunity_source_rows`,
     `realEvidenceBound=false`, `candidateActivationAllowed=false`, coverage
     blocker listed.
   - `python -m fantasy_projections.advanced_validation --db <copy>
     --max-cases 1 --max-train-cases 1 --draws 2`: exit 0 in 39.7s;
     `storedFeatureRows=0`, collected cases 0,
     `thresholds.trainingGames=0`,
     `excludedTrainingRows=40516` (legacy blank availability at cutoff
     `2026-12-01T00:00:00+00:00`), authority
     `UNAVAILABLE_NO_AUTHORITATIVE_LABELS`,
     `gateDecision.decision=EXPLANATORY_ONLY_DEFAULT_KEPT`,
     `evidenceClassification=historical_retrospective_ablation_not_real_evidence`,
     `candidateActivationAllowed=false`, coverage blockers include no advanced
     feature rows / no authoritative threshold labels / insufficient cohort /
     legacy matchup context.
   - `python -m fantasy_projections.absence_pilot --db <copy> --archive-dir
     <missing>`: exit 1 `ValueError: Injury report archive table is
     unavailable`; read-only readiness probe
     `readiness._absence_scan(db, None)` returned
     `scanPerformed=false`, `reason=NO_LOCAL_ARCHIVE_DIR_OR_REPORT_PROVIDER`;
     main store has 0 `injury_report_editions`, 0 `final_game_coverage`, 0
     advanced/opportunity/closing rows.
   - Temporary fixture CLI entry points for absence, advanced and opportunity
     executed successfully inside `test_c16c_replay_scoring_evidence.py`
     (temporary DBs/Parquet archive; no shared DB writes).
6. Baseline/main DB preservation and cleanup: baseline DB
   `0b3f8b7...` and main DB `a5f342...` unchanged; temporary
   `/tmp/opencode/c16c-*` probes/copies/logs and track `__pycache__` removed.

## Shared fixtures, manifest and hashes

Only new unique `fixtures/c16c/` and `manifest/c16c-*` paths were written in
the shared directory; existing shared files untouched. All fixtures are
`synthetic_contract_fixtures_only_not_real_evidence`.

- `fixtures/c16c/c16c_replay_label_fixture.json` —
  `0894c479711b02599586c572d59bfb3dc49715eec190be14af58af97484d01d9`
  (11,732 bytes)
- `fixtures/c16c/c16c_replay_repro_probe.py` —
  `98cb516a8133ddac8137126795c0ef9b4f52583f46c873d39577c5874963b5dc`
- `fixtures/c16c/c16c_repro_baseline.json` —
  `1a38464ea40d73a313ae63f4100b35ed182899b6323e1110cd813b65d99f7847`
- `fixtures/c16c/c16c_repro_track.json` —
  `8bfdce070c7c6f2f4430ff1181723ebfe9c6728ff542b08e46ad0a55e741ed42`
- `fixtures/c16c/README.md` —
  `c7979a61e88b68906b93ba3750963109275ee12c436f97c408a4ccabcc227e96`
- `manifest/c16c-replay-labels-manifest-20261224-085848.json` —
  `462131fedcc36563746107d2fe8dcbbdf186bb9936ad4e541143b64ac290c3ee`
  (sidecar `.sha256` `f022cfee1174bc40647a72b91f01f6c95b339eacb29eb188583e5530ef06ac96`)
- `manifest/c16c-shared-adapter-handoff-20261224-085848.json` —
  `343367f22fd3353daaf596dc52f5597cb9393b87abdd2b1a4afb1494b61df6d6`
- Focused patch `implementation/goal-corrective-c16c-patch-20261224-090509.diff`
  — `d4bad2066094ca9a7bd5b72524cc53937689f27fb74c419ffc83f93aeb7d1b67`,
  5,497 lines; `patch --dry-run -p1` applied all changed files cleanly to the
  frozen baseline.

## Limitations, blockers and missing real evidence

- **No genuine real evidence produced.** All new fixtures/tests are synthetic
  contract behavior only and are explicitly excluded from real coverage, OOF
  folds, release gates and activation. No candidate was activated; default
  released model and all scoring/default constraints are unchanged.
- **Main real data blockers:** main has 0 advanced feature rows
  (`player_advanced_features`/`team_advanced_features`), 0
  `opportunity_features`, 0 `closing_evidence`, 0 `final_game_coverage`,
  0 `injury_report_editions`, and no local archive directory in the probe
  environment (absence CLI requires `--archive-dir`). Main historical
  appearance revision sidecar intervals at the advanced threshold cutoff
  `2026-12-01T00:00:00+00:00` resolve to legacy blank-availability revisions
  (`appearance_revisions` 35,084 blank known_from / 70,010), so the advanced
  threshold grid has 0 authoritative FPTS labels (40,516 legacy diagnostic
  rows excluded) and gates stay explanatory/insufficient. Genuine source
  coverage and verified final/injury/advanced/opportunity/closing/period data
  must be imported through authorized workflows before any real replay claim.
- **Main historical appearance rows** under latest snapshot weights still
  contain 13,456 provisional-unverified-discipline played rows (21,628
  authoritative under active Sleeper weights), and the active league scoring
  requires verified discipline evidence; provisional rows remain diagnostic
  only.
- **C16a/b shared API coordination:** `replay_labels.py` is implemented as a
  caller-side adapter against completed shared C02/C08/C09/C10a contracts and
  published for C16a/b/coordinator reconciliation; C16a/b tracks were not yet
  published in shared at implementation time. C09/C10a full code patches are
  not merged into the frozen baseline; the adapter uses C09
  `completion_check_at` when present and conservatively normalises
  `final_completion_at` otherwise, and records provenance compatible with
  C10a label fields.
- **No retrospective/synthetic gate claim:** retrospective historical replay
  reports (`historical_retrospective_*_not_real_evidence`) and contract
  fixtures (`contract_fixture_in_memory_not_real_evidence`) carry
  `realEvidenceBound=false`, `candidateActivationAllowed=false`, explicit
  diagnostic samples/reasons and gate cohort definitions; they are never
  genuine prospective C04/holdout evidence.
- **Closing validation** remains an official-gamebook reconciliation helper,
  not a forecast gate; its current behavior was verified rather than forced
  through a scoring adapter.

## Integration and consumer handoff

- Integrate `replay_labels.py` (or reconcile its API with C16a/b shared helper
  API) first; then merge caller changes in `absence_pilot.py`,
  `advanced_validation.py` and `opportunity_validation.py` plus test fixture
  updates.
- C16a/b can reuse `resolve_target_label`, `stat_target`,
  `frozen_threshold_labels`, `resolve_record_at`, `normalize_completion` and
  `verify_appearance` for form/weekly/role/thin-history/short-game callers;
  see `manifest/c16c-shared-adapter-handoff-20261224-085848.json`.
- C09/C10a integration can be verified by checking `normalize_completion`
  switches to `final_resolution.completion_check_at` and by reconciling label
  status/eligibility naming; C08 durable report provider already uses
  `injury_report_history.replay_injuries_at`.
- C20/opportunity source integration should preserve feature source/version/
  availability validation and labelled unavailable fallbacks.
- Reconcile any C16a/b/C09/C10a overlap in shared files at coordinator merge;
  run C16c focused tests and full suite again after merge, then clean up the
  temporary track per roadmap cleanup rules. No activation or winner selection
  is requested from this track.
