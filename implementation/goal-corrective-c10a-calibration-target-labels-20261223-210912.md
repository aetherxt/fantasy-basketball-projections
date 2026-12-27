# C10a — Separate pregame forecast origin from target-label availability and enforce scoring evidence

**Assignment:** C10a (second post-merge corrective goal)
**Date (UTC):** 2026-12-23T21:09:12Z
**Track:** `fantasy_projections/subagent_work/fantasy-projections-track-goal-corrective-c10a-20261223-180348`
**Baseline:** `fantasy_projections/subagent_work/fantasy-projections-baseline-goal-corrective-c-20261223-180348`
**Shared contract/fixture root:** `fantasy_projections/subagent_work/fantasy-projections-goal-corrective-c-shared-20261223-180348`
**Focused patch:** `implementation/goal-corrective-c10a-patch-20261223-210912.diff` (SHA-256 `d107c4c012f78f922d82fb6ebcc89aed88b13ed9b4f5c02a17eb4cee0b7b3be6`, 3,850 lines)
**Status:** Implementation and synthetic contract tests complete; real predictive evidence remains unavailable and no candidate is activated. Main source/plan were not edited.

## Scope

Corrected the released calibration path (`calibration.replay_cases` / `calibration.fit_release` and normal call sites in `service._refresh`, `form_replay.fit_origin_artifacts`, and `replay_origin.EvidenceIndex` prefix fit) so that:

1. `predictionOrigin` filters only pregame input revisions/context; target outcome availability is no longer filtered against the prediction origin (the old bug dropped genuinely observed postgame targets while retaining blank legacy targets).
2. Target labels are attached separately as of `fitInformationCutoff`, from the actual outcome revision known by that cutoff plus the shared C09 completion check, with explicit handling of:
   - labels observed after prediction origin but before/at fit cutoff;
   - later corrections unknown at fit cutoff with a retained earlier revision (`laterCorrectionExcluded=true`, `preservesEarlierRevision=true`);
   - target corrections to DNP (excluded) or unknown (pending);
   - labels known after fit cutoff (excluded);
   - explicit unavailable expired/superseded revisions;
   - exact UTC cutoffs vs conservative date-only legacy cutoffs.
3. Every target label goes through shared `grading_evidence.classify` / `result_evidence.classify_result` under the actual Sleeper scoring weights:
   - verified played + valid canonical counts + verified minutes + `verified_complete` scoring + authoritative grade → `authoritative` (or `legacy_diagnostic` when availability is blank/date-only);
   - verified played but unverified required `tf`/`ff` discipline under nonzero discipline weights → separately reported `provisional` diagnostic set, excluded from authoritative calibration CDF, thresholds, CRPS/Brier, count gates and selection; zero discipline weights remain authoritative;
   - documented DNP → `excluded_nonappearance` (never zero-scored);
   - unknown/partial/missing minutes/counts or blocked C09 completion → `pending`;
   - missing revision after cutoff or expired revision → `unavailable` with explicit reasons;
   - verified matching posted totals are used as `authoritativeFpts`; historical box-count evidence remains available for prior/profile input modeling independently of fantasy label authority.
4. Cases retain immutable identity (`caseId = origin|targetDate|playerId|gameId`), game/player/target date, `scoringVersion`, `modelVersion`, label revision ID/hash/source, `labelAvailableAt`, `fitInformationCutoff*`, status/eligibility, completion and revision-resolution provenance.
5. C10b pregame opportunities can be supplied via `opportunities=...` with fixed pregame team/opponent/home/away/origin/tipoff; the legacy outcome-row fallback is explicitly labelled diagnostic. No C10b integration was assumed or fabricated.
6. `fit_release` only builds an authoritative fit from authoritative labels under an explicit exact UTC cutoff; insufficient authoritative labels return `None` with diagnostics and callers retain the existing default/fallback and report `fitAttempt`/`refitPending`. A historical date-only/implicit legacy call returns a clearly labelled diagnostic fit (`diagnostic_date_only_cutoff`, `authoritativeFitEligible=false`); provisional labels remain excluded even there.
7. Fit metadata is versioned (`c10a-fit-metadata-1`), includes label/source/origin counts and approximation labels, and the prefix-fit cache key includes origin and `c10a-case-label-1` as an interim guard pending C11 full content-state cache identity.

Preserved constraints: strict Lock-In `FPTS > scoreToBeat`, official Doubtful/Out zero, Sleeper bonuses, refresh-on-request, pruning off by default, raw PBP temp-only, no auto-fit, inactive candidates, default model `quarter-role-closing-6`; no activation flags changed; no candidate selected.

## Baseline hashes

- `BASELINE.json` SHA-256: `879c156bfafc122edc8ee0c9784ab0034d8c2c4bebced3009f99bb2388193522`
- Main DB raw SHA-256 (unchanged): `a5f342656247c9b13bef61624edf07a6d06453a551af69b5c4ab7b5f8128418e`
- Consistent backup/baseline DB SHA-256: `0b3f8b7a8205bc03312904da81fcfafc675606450a8d447ca5ff39330f621987`
- Baseline changed-file SHA-256:
  - `calibration.py`: `6a8fd9f3b4636e7414e40b8afa020de5f20ddda9673ddb80ecbaaca12b664b83`
  - `service.py`: `7c21f3bd515367e54bd6e30912efb2848e66983e05a923b1f33a278f4ec1e770`
  - `replay_origin.py`: `3f95a5ceb6685658e5cd5a304b937b313ed322c3919d1236755666cc60120d50`
  - `form_replay.py`: `12448330ce58351593373fd202a92041fd4e43b2999fc943fde5ef4ac9f4d267`
  - `test_form_replay.py`: `3ce69a0dc3c61758911756e54cb4048e19c462880416a80f48fcd06f31d2fedb`
- Track changed-file SHA-256:
  - `calibration.py`: `eec48d17adf5abf3e80755aa18b2a1fc99875c26f6787c8cc70e58745ed898fb`
  - `service.py`: `049ed12d07650a6ab0c97fb209316cb268c85799e5904595389de4feef0420c3`
  - `replay_origin.py`: `5aeb79c347192ea8e02c6ead9a7726c6e4ea1f12c4f840c78dba1211191c9f29`
  - `form_replay.py`: `1d739e745d8d50811d3eea41e4ee9bbac080800c27d52d0ff3c30817cff70275`
  - `test_form_replay.py`: `e07554678ce7c99e38c1b0424aa585a316f27718141c7d05c63d1ad9b3168b40`
  - `test_calibration_target_labels.py` (new): `fd4fa5e2a533f5136ffb072f321e8fb8fd4d3d4111fa97423f22958a0816f1b6`

## Reproduction before/after

### Baseline defect probe (before)

Command (pinned venv, `PYTHONPATH=.`, threads=2):

```bash
PYTHONPATH=. OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 PYTHONDONTWRITEBYTECODE=1 \
  fantasy_projections/.venv/bin/python /tmp/opencode/c10a_probe.py
```

Using 20 `test_replay_origin.make_row` games every two days from 2026-10-01 with `team_fixture_rows`, `max_cases=20`, `production=False`:

```text
legacy cases: 6 ['2026-10-29', '2026-10-31', '2026-11-02', '2026-11-04', '2026-11-06', '2026-11-08']
dated cases: 0 []
summary: verified_played provisional_summary_only provisional_unverified_discipline DISCIPLINE_UNVERIFIED_REQUIRED
provisional cases: 6 ['2026-10-29', '2026-10-31', '2026-11-02', '2026-11-04', '2026-11-06', '2026-11-08']
```

This reproduces both reported defects: six blank-availability cases with zero dated postgame targets, and six unverified-discipline cases emitted as ordinary target cases.

### Corrected implementation probe (after)

Command:

```bash
PYTHONPATH=. OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 PYTHONDONTWRITEBYTECODE=1 \
  fantasy_projections/.venv/bin/python /tmp/opencode/c10a_probe2.py
```

```text
legacy cases: 6 ['2026-10-29', ..., '2026-11-08'] ['legacy_diagnostic']
dated report counts: {'authoritative': 6, 'candidateOpportunities': 6, 'possibleDates': 6,
  'selectedCandidates': 6, 'inputEligibleCandidates': 6, 'authoritativeCases': 6, 'casesReturned': 6}
dated cases: 6 ['2026-10-29', '2026-10-31', '2026-11-02', '2026-11-04', '2026-11-06', '2026-11-08']
label: {'labelStatus': 'authoritative', 'labelAvailableAt': '2026-10-30T05:00:00+00:00',
  'labelRevisionId': 'appearances:...', 'labelRevisionHash': 'd7dec98b...', 'authoritativeFpts': 34.2,
  'labelValue': 34.2, 'predictionOrigin': '2026-10-29T12:00:00+00:00',
  'fitInformationCutoff': '2026-11-09T12:00:00+00:00'}
provisional report counts: {'provisional': 6, ...}
provisional labels: 6 provisional
default cases: 0
```

Additional corrected probes (and regression tests in `test_calibration_target_labels.py`):

- Fit cutoff before last postgame result (`2026-11-07T12:00:00+00:00`): 5 authoritative + 1 `future_after_fit_cutoff` (`LABEL_KNOWN_AFTER_FIT_CUTOFF`).
- Label cutoff equality: 6 authoritative; +1 microsecond after cutoff: 5 authoritative + 1 future excluded.
- Feature cutoff equality: prior row known exactly at target `predictionOrigin` admitted; +1 microsecond after origin makes 14-game minimum insufficient (`priorInsufficient=1`).
- Target correction after fit cutoff: earlier revision retained (actual 34.2; `laterCorrectionExcluded=true`, `preservesEarlierRevision=true`); after correction cutoff: corrected actual 114.2. With DB revision store resolution same behavior (`rev-...` earlier ID retained).
- DNP known before cutoff: 5 authoritative + 1 `excluded_nonappearance`; DNP known only after cutoff: 6 authoritative (earlier played retained); unknown before cutoff: 5 authoritative + 1 `pending`.
- Missing discipline with `tf=-0.5, ff=-1`: 6 provisional diagnostic labels, 0 default/authoritative cases, `fit_release` returns `None` with `fitStatus=UNAVAILABLE_NO_AUTHORITATIVE_VERIFIED_LABELS` and `releasedFallbackRetained=true`; `disciplineVerified=true` or missing `tf`/`ff` fields (6 pending) behave as expected.
- Zero `tf`/`ff` weights: 6 authoritative, `disciplineRequired=false`.
- Multiple scoring versions (standard, zero-discipline, bonus+discipline, posted total): distinct `scoringVersion`, `actual` equals `model.score`/verified posted total; prior rows with provisional discipline still supply valid box-count forecast inputs unchanged.
- Legacy blank rows: 310 `legacy_diagnostic` cases in large fixture, 0 authoritative; explicit exact-cutoff fit returns `None` with legacy counts; date-only legacy fit returns diagnostic metadata `diagnostic_date_only_cutoff`, `authoritativeFitEligible=false`, `legacyDiagnosticLabelsUsed=310`, `approximationLabels=["LEGACY_DATE_ONLY_FIT_CUTOFF"]`.
- Authoritative dated fit fixture: `fitMetadata.fitStatus="fit_authoritative_labels"`, `authoritativeFitEligible=true`, 310 authoritative labels used, source rows 450; legacy opportunity fallback is labelled (`originEvidenceAuthoritative=false`, `OPPORTUNITY_FROM_LEGACY_OUTCOME_ROW_RETROSPECTIVE`) and C10b-style fixed opportunities flip `originEvidenceAuthoritative=true` with `approximationLabels=[]` and identical prediction distribution under target team mutation.
- Normal refresh with controlled 16-row fixture: real `fit_release` unavailable due insufficient date blocks; snapshot validation remains `uncalibrated_fallback` with `fitAttempt` `fitInformationCutoffValue=2026-12-10T18:00:00+00:00`, `fitInformationCutoffSource=refresh_issued`, `counts.authoritative=1`, `sourceCounts.rows=16`, `releasedFallbackRetained=true`; no calibration artifact stored.
- Prefix replay (`EvidenceIndex.evidence(calibration_mode="prefix")`, 20-game DB fixture, origin `2026-11-10T12:00:00+00:00`): fallback `uncalibrated_fallback` with `calibrationSelection.fitAttempt.counts.authoritative=6`, `labelStatusCounts.authoritative=6`, cutoff source `replay_origin`, and same counts on the unavailable entry.

## Changed files, functions, schema and API

No database schema/migration change, no API/OpenAPI route change, no plan edit, no main source edit, no activation control change.

- `fantasy_projections/calibration.py`
  - added contract constants (`CASE_LABEL_CONTRACT_VERSION`, `TARGET_LABEL_CONTRACT_VERSION`, `FIT_METADATA_VERSION`, label statuses);
  - `Case` gains optional `label` field; added `CaseList`;
  - added `_row_availability`, `_strip_label_meta`, `_parse_label_timestamp`, `_derive_revision_identity`, `_descriptor_from_row`, `_label_revision_sort_key`, `_resolve_revision_descriptors`, `_normalize_fit_cutoff`, `_normalize_completion_result`, `_compact_label_record`, `_TargetLabelResolver` (histories/EvidenceIndex/row/DB/OutcomeRevisionStore sources; C09 completion hook and DB `final_resolution.final_completion_at`), `_build_label_record`, `_active_revision_rows`, `_active_team_rows`, `_normalize_opportunity`, `_legacy_row_opportunity`, `_history_source_counts`, `_empty_report`, `_bump_label_counts`, `_fit_diagnostics_from_report`;
  - new `replay_cases_report(...)` returning separate authoritative/legacy/provisional/pending/excluded/unavailable cases/labels and counts/source counts/provenance; updated `replay_cases(...)` (`fit_information_cutoff`, `fit_cutoff`, `fit_cutoff_source`, `label_source`, `completion_check`, `opportunities`, `min_prior_games`, `model_version`, diagnostic flags, `diagnostics`) to return `CaseList`;
  - `fit_release(...)` explicit cutoff/source/label source/opportunities/diagnostics, authoritative-only fit gate, diagnostic date-only legacy fit, `fitMetadata` and provenance;
  - `choose_count_stats` / `fit` label-status filtering (`allow_diagnostic`, provisional never allowed);
  - `_team_rows_at` / `_calibration_prefix_models` select active revisions at origin/block origin; timetable prefix provenance versioned.
- `fantasy_projections/service.py`
  - `_refresh_build` passes `fit_information_cutoff=issued`, `fit_cutoff_source="refresh_issued"`, `label_source=db`, collects diagnostics; on unavailable fit records `fitAttempt`/`fitStatus`/`refitPending` on snapshot validation; propagates fit approximation labels and strict-prospective status into stored calibration artifact metadata.
- `fantasy_projections/replay_origin.py`
  - `EvidenceIndex.evidence` prefix mode passes explicit origin cutoff/source, DB label source, diagnostics; cache key includes origin + `c10a-case-label-1`; fit attempt attached to `calibrationSelection`/unavailable entry; prefix artifact approximation labels include fit metadata labels.
- `fantasy_projections/form_replay.py`
  - `LocalRollingOriginBuilder` preserves `_known_from`/`_known_until` on selected row copies;
  - `fit_origin_artifacts` passes explicit `issueTime` fit cutoff/source, label source/completion hooks, diagnostics; records `calibrationFitAttempt` and fit cutoff/status/authority provenance.
- `fantasy_projections/test_form_replay.py`
  - updated calibration mock signature/assertions for explicit `fit_information_cutoff=2026-12-08T00:00:00+00:00`; asserted preserved `_known_from`/`_known_until` metadata.
- `fantasy_projections/test_calibration_target_labels.py` (new)
  - nine tests covering timing/equality/future exclusion, revision corrections/DNP/unknown/expiry, provisional/zero-discipline/multiple-scoring/posted totals/box-count inputs, legacy diagnostics and fit metadata, DB completion/prefix counts, normal refresh fit attempt counts, authoritative fit metadata and C10b opportunity seam/team-mutation invariance.

## Shared contract, fixture and manifest

Written only under the shared directory’s unique C10a paths (`contract/`, `fixtures/c10a/`, `manifest/c10a-*`); existing shared files untouched.

- Contract: `contract/c10a-case-label-contract.md` (SHA-256 `8ba750642756c025ecf0468ac4525375a16d1a0287cccc9b26f612aa107d3873`) and `contract/c10a-case-label-contract.json` (SHA-256 `f8d1250c9aa6f1b3f9706f14e0258fcbbc89fc526bec71800147f519212b86bc`)
- Fixture: `fixtures/c10a/20-game-coherent-fixture.json` (SHA-256 `0034e88ea64ab5be9ec519edfbb24deadabd1dba13485ff1c972433650742f5a`), `fixtures/c10a/README.md` (SHA-256 `fe7c27b5ac2736aa5fa6bbf187ec425f6e652fdcf4c5d19dbb07ee158f50dc54`)
- Manifest: `manifest/c10a-case-label-contract-manifest-20261223-204052.json` (SHA-256 `0af87911c28179ee16b7d54615d7af369cab46f3639ae243c4650a1e9565232c`; sidecar `.sha256` stored with manifest). Classification `synthetic_contract_only_not_real_evidence`.

## Verification commands and results

All commands use pinned `fantasy_projections/.venv/bin/python`, `OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 PYTHONDONTWRITEBYTECODE=1`.

1. `python -m py_compile fantasy_projections/calibration.py fantasy_projections/service.py fantasy_projections/replay_origin.py fantasy_projections/form_replay.py fantasy_projections/test_calibration_target_labels.py fantasy_projections/test_form_replay.py` → success.
2. New focused tests: `python -m unittest fantasy_projections.test_calibration_target_labels -v` → `Ran 9 tests in ~9.7s, OK`.
3. Targeted regression (new + replay origin + form replay + projections + grading consumers + result evidence + final coverage): `python -m unittest fantasy_projections.test_calibration_target_labels fantasy_projections.test_replay_origin fantasy_projections.test_form_replay fantasy_projections.test_projections fantasy_projections.test_grading_consumers fantasy_projections.test_result_evidence fantasy_projections.test_final_coverage` → `Ran 255 tests in 54.247s, OK`.
4. Full suite in track:
   ```bash
   mods=$(ls fantasy_projections/test_*.py | sed 's#/#.#g; s#\.py$##' | tr '\n' ' ')
   python -m unittest $mods
   ```
   → `Ran 1168 tests in 776.271s`, `FAILED (failures=1, errors=5, skipped=7)`. All 6 failing/erroring tests are `fantasy_projections.test_ml_replay_runner` and fail with `PermissionError` writing into `/tmp/a06a-*` copies because the isolated track’s `implementation/` tree is a read-only (mode 555) baseline copy and `shutil.copytree` preserves that mode; none are calibration/label failures. Rerunning that module alone in a writable temporary copy of the track source:
   `python -m unittest fantasy_projections.test_ml_replay_runner` → `Ran 11 tests in 21.172s, OK`.
   Full suite rerun in the same writable temporary copy: `Ran 1168 tests in 894.918s`, `FAILED (errors=2, skipped=4)`; both errors were `FileNotFoundError` for root `README.md` in the ad-hoc temporary copy (`test_exact_weekly_probability`, `test_game_set_coverage`), not code failures. After copying the root docs into that temporary copy, rerunning those two modules passed: `Ran 31 tests in 0.665s, OK`. No calibration/label/forecast test failed in either full-suite run.
5. Baseline DB integrity/preservation probe (copied backup to `/tmp/opencode/c10a-main-db.sqlite3`, cleaned after):
   - SQL: `appearances=42546`, `known_from blank=7462`, `known_from populated=35084`, `appearance_revisions=70010`, `snapshots=10`, `final_game_coverage=0`.
   - Classifier probe under latest snapshot scoring weights (`2026-12-17T10:27:02+00:00`, snapshot `modelVersion=quarter-role-closing-5`, `scoringVersion=37f110a6426b573b`): `verified_played=35084`, `verified_dnp=7462`; authoritative `21628` / provisional-unverified-discipline `13456`; `scoring_states`: `verified_complete=21628`, `provisional_unverified_discipline=13456`, `not_applicable=7462`.
   - Main DB raw SHA-256 remains `a5f342656247c9b13bef61624edf07a6d06453a551af69b5c4ab7b5f8128418e`; baseline DB and backup remain `0b3f8b7a8205bc03312904da81fcfafc675606450a8d447ca5ff39330f621987`.
6. Cleanup: temporary probes/copies under `/tmp/opencode/c10a-*` removed; baseline/main/plan/other tracks/shared existing files never edited; no activation performed.

## Limitations, blockers and missing real evidence

- **No genuine new real evidence was created.** The synthetic fixture and tests establish contract behavior only; they are explicitly classified non-real and excluded from real coverage, OOF folds, gates and candidate selection. Real main data has no verified final completion coverage (`final_game_coverage=0`), 7,462 documented DNP rows, 21,628 authoritative scorable played rows and 13,456 provisional-unverified-discipline rows under the latest snapshot weights; genuine verified discipline/posting evidence, historical origin schedule/roster revisions and untouched future confirmation/holdout remain outstanding external evidence blockers.
- **C10b pregame universe/prediction context not integrated here.** Direct callers without `opportunities` use the labelled legacy outcome-row fallback (`originEvidenceAuthoritative=false`); C10b must supply fixed pregame opportunities/profiles and its own origin schedule/roster/team context to make origin evidence authoritative. The seam, fixture example and target-team mutation invariance test are published.
- **C09 final completion integration:** DB label sources delegate to `final_resolution.final_completion_at` at the fit cutoff; in-memory fixtures use the `completion_check` hook and record `completionCheck` explicitly. The C09 track’s full resolver changes must be integrated/reconciled at merge; legacy absence of coverage rows is recorded as legacy-unchecked and does not fabricate completion authority.
- **C11 cache identity:** prefix cache key now includes origin and `c10a-case-label-1` (preventing the audit’s cross-origin reuse in the meantime), but full consumed-history/team/role/injury/opportunity content-state hashing remains C11’s implementation. Fit metadata/provenance expose cutoff, contract version, label/source counts and approximation labels for C11/C12 consumption.
- **C12 selection/gate split remains C12’s work.** C10a preserves the existing `choose_count_stats`/`fit` selection mechanics while filtering target labels to authoritative-only for authoritative fits and never allowing provisional labels.
- **Legacy date-only/implicit cutoffs are diagnostic only** (`LEGACY_DATE_ONLY_FIT_CUTOFF` or `LEGACY_IMPLICIT_DIAGNOSTIC_CUTOFF`), conservative end-of-day boundary, no claimed authoritative fit; existing default model and fallback behavior retained, no new candidate activated.
- **Full-suite read-only mode issue:** the only first-run full-suite failures were 6 tests in `test_ml_replay_runner` caused by the isolated track’s read-only `implementation/` baseline copy (mode 555) when copied into `/tmp/a06a-*`; see verification section for the writable-copy rerun and result.

## Integration and consumer handoff

- **C10b:** consume `opportunities` contract in `contract/c10a-case-label-contract.*`; supply pregame team/opponent/home/away/origin/tipoff/profile universe; use `replay_cases_report` label resolution as-is-of-fit-cutoff attachment. `originEvidenceAuthoritative` becomes true with fixed pregame opportunities.
- **C08:** origin injury replay remains keyed to `predictionOrigin`; no label-side injury consumption changes.
- **C09:** keep `final_resolution.final_completion_at(db, game, player, as_of)` semantics at inclusive fit cutoff; return `blocksScoring=true` for pending/missing player completion; C10a maps blocked completion to `pending_final_completion`.
- **C11:** replace interim prefix cache key with consumed-state content digest including canonical cutoff, consumed history/team/role/injury/opportunity revisions and scoring/model/config; reuse `fitMetadata` version/fields and preserve negative fits in the same identity.
- **C12:** use `authoritativeCases`/label-status filtering and `fitMetadata`/diagnostics counts; keep chronological selection separate from untouched release-check; provisional/legacy cohorts never enter gates.
- **C13/C14:** reuse `labelAvailableAt`, `labelRevisionId/Hash`, `completionCheck`, `fitInformationCutoff*`, `scoringVersion` and diagnostic-only flags for lead-fit ledger; lead artifacts remain inactive absent real evidence.
- **C16a/b/c, C21a/b, C23a/b:** consume shared label status/eligibility/revision fields rather than directly scoring raw rows; distinguish provisional/pending/DNP and cutoff-specific labels; preserve box-count input evidence separately.
- **C25:** bind real training label snapshots to actual retained revision ID/hash/availability; C10a supplies the label contract and rejects blank legacy/provisional authority, while C25 owns fallback source binding and artifact rejection.
- **C07:** shared C10a fixture manifest hash above is synthetic-only; final active checksums/manifests should include these unique shared paths in the final integration pass.
