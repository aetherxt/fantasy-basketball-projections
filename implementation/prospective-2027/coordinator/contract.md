# Prospective-2027 batch: shared contract, envelope and evaluation runner

Owner: coordinator (lead). Read this together with `plan/tasks.md` (Parts I and
II), `plan/workflow.md`, `plan/model-experiments.md` and your own task brief.
This file is the shared handoff for Checkpoint 0 (baseline and fixture).

## Workspace rules

- Root: `/home/aether/Documents/fantasy/fantasy-projections`.
- Interpreter: `model/.venv/bin/python` (Python 3.14.10, NumPy 2.5.5, SciPy
  1.18.1, scikit-learn 1.10.0, PyArrow 26.0.1). Run Python with
  `PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1`.
- Shared filesystem: other agents work concurrently. Stay inside your task's
  write scope; never edit another task's files or `plan/tasks.md`,
  `plan/plan.md`, `plan/next-model-improvements-legacy.md`,
  `implementation/README.md`, `plan/runbook.md`, `usage.md` (the lead owns
  those; put runbook additions in `<your evidence dir>/runbook-addendum.md`).
- Do NOT edit the shared contract modules `model/prospective_contract.py` or
  `model/prospective_eval.py` (lead owns them). If you need a change or find a
  defect, message `lead` with a minimal reproduction and work around it
  meanwhile.
- Do NOT edit `data/player-projections.sqlite3` or other main data. Use
  read-only SQLite (`file:...?mode=ro`, `PRAGMA query_only=ON`); writable
  copies only under `data/eval/prospective-2027/working/` (and only Part I
  producers need them).
- Do NOT git commit or push; the lead commits at milestones.
- Scratch under `${TMPDIR:-/tmp}`; clean up your own scratch. Disk headroom
  ~20 GB; RAM 30 GB. Keep each Python process under ~2.5 GB and at most 2
  worker processes; prefer bounded slices.
- Tests: add `tests/<name>.py` and a symlink `model/test_<name>.py ->
  ../tests/test_<name>.py`; run
  `PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 model/.venv/bin/python -m unittest model.test_<name>`.
  Import `model.*` (the package rename `fantasy_projections` -> `model` is
  being repaired concurrently by `baseline-fix`; do not edit shared tests).
- Evidence: compact JSON/markdown under `implementation/prospective-2027/<task>/`;
  report at `implementation/part-<part>-task-<n>-<short-desc>-<UTC>.md`
  (lowercase hyphens, UTC `YYYYMMDD-HHMMSS`); handoff note
  `implementation/prospective-2027/<task>/handoff.md` with baseline commit,
  changed files, exact commands, tests, source/artifact hashes, cohort
  counts, fallback rates and open dependencies.

## Contract modules and fixtures (Checkpoint 0)

Source: `model/prospective_contract.py` (SHA-256
`9e6c1046d33c12516c87c7a209125c91245df939abee0083b9b2fe5e4dbd2ab0`),
`model/prospective_eval.py` (SHA-256
`dd835ed3f4ad7dd59bd1e4d9ff56f13d7cbf8e6a2fe6b6e04bc53146bf84cf97`).

Versioned examples (regenerate with
`PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 model/.venv/bin/python -m model.prospective_eval --write-example model/fixtures/prospective-2027/contract --write-envelope model/fixtures/prospective-2027/envelope`):

- `model/fixtures/prospective-2027/contract/` — manifest, 3 canonical cases
  (normal pair, official zero, candidate-only debut with baseline abstention),
  6 forecast records, separate final-label package (`final-manifest.json`,
  `final-labels.jsonl`), `expected.json`. `manifest.json` SHA-256
  `d6543bb9ac344f63ff608b4a1899f16c6f73e130dd28fdf221458c628c9f9d9f`;
  `forecast-records.jsonl` `e42e00d2986378751a3548b1971fd73bb6ad9d97d22886659434c5788420e823`;
  `final-labels.jsonl` `b5de917850c55947675bbccaf629a5d12ae54a34daa97b9dcf0d180c93fe62fb`.
- `model/fixtures/prospective-2027/envelope/` — synthetic 7-case / 6-outcome
  envelope (verified played, verified DNP, unverified, repeated origins for
  one outcome, two ISO weeks) plus features and expected hashes
  (`cases.jsonl` `dd2d5ea6...`, `outcomes.jsonl` `42f929db...`).

### Canonical case

```
{
  "season": "2027", "gameId": "0022600478", "playerId": "101108",
  "league": "1411448359499075584", "scoringRevision": "37f110a6426b573b",
  "slotName": "H24", "scheduledOriginUtc": "2026-12-30T20:00:00Z",
  "originSlot": "H24@2026-12-30T20:00:00Z",
  "scheduledTipoffUtc": "2026-12-31T20:00:00Z",  // optional
  "targetDate": "2026-12-31",                    // optional
  "caseKey": "2027|0022600478|101108|37f110a6426b573b|H24@2026-12-30T20:00:00Z"
}
```

`caseKey = season|gameId|playerId|scoringRevision|originSlot`. For the
retrospective Task 2 envelope, the retained noon-UTC lead origins are encoded
as slot names `R1`, `R3`, `R7` (e.g. `R1@2026-01-09T12:00:00Z`), NOT H24
slots; `caseId` remains the Task 2 identifier (`legacyCaseId` on the envelope
case). `targetDate` is the NBA game date; UTC tipoff may fall on the next UTC
day. `playerGameKey = season|gameId|playerId`; `outcomeId =
targetDate|gameId|playerId`.

### Manifest (`build_manifest` / `validate_manifest`)

Required: `manifestVersion`, `contractVersion`, `protocol` (`{id, version,
status: draft|frozen}`), `representation` (`{version, drawCount, drawIds,
fields}`), `scoring` (`{league, scoringRevision, weights}`; revision must equal
the weights hash), `candidateArtifacts` (arm -> `{version, sha256?}`),
`sourceHashes`, `fitHashes`, `drawCount` (320 for the main comparison),
`seed` (`{bootstrapSeed: 20261220, bootstrapReplicates: 2000,
caseSeedPolicy}`), `originPolicy` (`{primarySlot, slotOffsetHours,
publicationToleranceMinutes, requirePublicationBeforeTipoff, secondarySlots?}`),
`cutoffPolicy` (`{fitCutoff, consumedSourceCutoff, ...}`). Optional:
`eligibility`, `gates`, `stopDate`, `secondaryLeadWindows`, `labels`, extras.

Prospective protocol (I.4) freezes: H24 primary = origin-known tipoff minus
24 h; both common input origin and actual publication within 30 min of that
slot; latest common eligible origin in the slot; actual publication before
final tipoff; exclude revised game identities / unverified tipoff from the
primary score with a reason; secondary lead windows kept outside H24 primary
aggregates.

### Forecast record (`build_forecast_record` / `validate_forecast_record`)

One canonical row per `(arm, caseKey, forecastRevision)` in an immutable store
(`append_forecast_records`, `load_forecast_package`, `validate_store`,
`read_forecast_records`). Required fields:

- `case` (canonical case), `arm`, `forecastRevision` (int >= 1),
  `actualIssueUtc`, `verifiedTipoffUtc`, `scheduleRevision` (origin-known at
  capture), `fitCutoffUtc` (or null), `consumedSourceCutoffUtc`,
  `evidenceIds` (list), `provenance` (object), `status`, `reason`,
  `diagnostic`, `manifestSha256`, `contractVersion`, `recordVersion`.
- `provenance`: `{kind: "serving"|"retrospective_diagnostic"|"fixture",
  source, modelVersion, calibration: {applied, ...},
  consumedEvidence: {...}, ...}`. `diagnostic` defaults True only for
  `retrospective_diagnostic`. `retrospective_diagnostic` requires
  `diagnostic=true`; `serving` requires `diagnostic=false`. Fixtures may set
  either explicitly.
- Statuses: `issued` (native usable), `fallback` (declared fallback; requires
  `fallback: {source, reason, version?}`), `official_status_zero` (requires
  non-empty reason; all-zero FPTS/minutes draws), `diagnostic` (result-bearing
  diagnostic reconstruction), `abstained` (no result; distinct non-empty
  reason), `error` (no result; distinct non-empty reason).
- `result` (for result-bearing statuses): `drawIds` must be exactly
  `[0..drawCount-1]` (aligned across arms); `minutes` list of `drawCount`
  finite values in `[0, 72]`; `fpts` list of `drawCount` finite values and/or
  `boxLines` list of coherent canonical box lines (stat identities checked by
  `model.scoring_line`; exact league rescoring under the manifest weights must
  match `fpts` within 1e-9); optional `jointGroupIds` aligned list.
- Cutoff rules: `fitCutoffUtc`/`consumedSourceCutoffUtc` must not postdate
  `actualIssueUtc`; consumed inputs must not postdate the scheduled origin
  slot; origin must not postdate verified tipoff. Post-tip issuance must set
  `lateIssuance: true` (grader excludes it from H24 eligibility with a reason).
- Store semantics: identical replay is idempotent (`replayed` count, no new
  row); same row key with different content raises
  `ConflictingDuplicateError` and leaves the store untouched; appends are
  atomic (temp file + `os.replace`) so interruption before publication leaves
  the previous store intact; append log in `append-log.jsonl`.
- In coverage accounting the grader reports distinct categories: `issued`,
  `fallback`, `official_zero`, `diagnostic`, `abstained`, `error`, `missing`
  (no row), plus outcome states `verified_played`, `verified_dnp`, `pending`,
  `missing`, `unverified`. `serving` provenance is required to be
  release-eligible; retrospective diagnostics can never qualify an arm.
- Evidence IDs and provenance are separate from the case identity. Final
  evidence and its revision ID live in the separate final-label package.

### Final label package (grader input; separate from the forecast store)

`model/fixtures/prospective-2027/contract/final-manifest.json` +
`final-labels.jsonl`; validators `validate_final_label`,
`validate_final_package`; builder `build_final_label`. Fields:
`playerGameKey`, `season`, `gameId`, `playerId`, `league`, `scoringRevision`,
`targetDate`, `outcomeState` (`verified_played`, `verified_dnp`, `pending`,
`missing`, `unverified`), `reason` (distinct non-empty for missing states),
`revisionId` (label revision; corrected final = new revision; repeated grades
for the same revision are idempotent), `verifiedTipoffUtc`,
`scheduleRevision`, `scheduleIdentity` (`original`/`revised`),
`finalEvidenceIds`, `minutes`, `boxScore` (complete canonical counts for
verified played; scorer recomputes FPTS exactly), `fpts` (optional; must match
rescoring), `verified`, `knownFrom`, `provenance`. Verified DNP requires
null minutes/boxScore/fpts. Pending/missing/unverified require null stats and
a distinct reason. Final labels are keyed by canonical player-game identity
(not by case/origin slot) so all origins join to the same verified outcome.

## Shared input envelope and evaluation runner

`model.prospective_eval`:

- `load_envelope(root=None)` — synthetic envelope dir (default)
  `model/fixtures/prospective-2027/envelope/`; `root=None` loads the
  retrospective Task 2 envelope.
- `load_retrospective_envelope(blocks=..., evidence_role=..., lead_offsets=...,
  target_start=..., target_end=..., limit=..., sample_seed=...,
  include_features=True, verify_sources=True)` — recommended bounded slice
  loader. All Task 2 blocks are already inspected: `evidenceRole` is
  `development` for `development`, `diagnostic` for `confirmation`,
  `final_validation`, `diagnostic_repeat`. `block` keeps the Task 2 label.
  Reads are read-only and hashes are verified against Task 2
  `source-hashes.json`. Cached compact dataset rows and full envelope pickle
  live under `data/eval/prospective-2027/envelope-cache/`; a bounded slice
  load is ~5 s and ~0.4 GB; a full cached load is ~1 s / ~1 GB. **Use bounded
  slices for diagnostics:**
  `env = load_retrospective_envelope(blocks=["development"], lead_offsets=[1], limit=1200, sample_seed="my-task")`.
- Each case exposes: `caseKey`, `canonicalCase`, `legacyCaseId`,
  `playerGameKey`, `outcomeId`, `targetDate`, `season`, `gameId`, `playerId`,
  `team`, `opponent`, `origin`, `scheduledOriginUtc`, `scheduledTipoffUtc`,
  `leadOffsetDays` (1/3/7), `leadHours` (from real replay tipoff), `caseWeight`
  (1/3 per retained origin), `seed`, `block`, `evidenceRole`, `featureRow`,
  `strata`, `coverageSummary`, `knownStatusSummary`, plus Task 2 case-label
  fields (cohorts `debut`, `trueRookie`, `earlyBucket`, `injuryReturn`,
  `returnHorizon`, `roleChange`, `roleDirection`, `roleForecastIndex`,
  `stableRole`, `oneGameSpike`, `hotShootingTrigger`, `overtimeTrigger`,
  `teammateAbsenceOpening`, `sustainedOpeningStart`, `absence*`, ...
  actuals `actualFpts`, `actualMinutes`, `outcomeState`, per-arm statuses).
- `env.select(...)` filters by `blocks`, `evidence_role`, `lead_offsets`,
  `target_start/end`, `cohorts` (list of truthy fields or `{field: value}`),
  `exclude_cohorts`, `where`, `limit`, `sample_seed`; deterministic output.
- `env.outcome_for(case)` / `env.actual_for(case)`; `env.features_for(case)`
  returns the 283 origin-known feature columns (None where missing) or a
  bounded synthetic mapping for the fixture; `env.feature_vector(case)`.
- `env.retained_predictions(arms, verify=False)` gives lazy access to the
  retained paired Task 2 arms (`hmm_current`, `hmm_role_off`,
  `hmm_dispersion`, `recent_workload`, `pooled_fixed`, `online_update`; 320
  aligned draws, same case seed); `.status(arm, caseKey)` -> dict with
  `present`, `fpts`, `minutes`, `drawIds`, `forecastBasis` (development rows
  have no prediction row); `.as_forecast_results(arm, caseKeys)`.
- Feature groups (283 columns): `core_history` 180 (`hist_*` l3/l8/l20/l45,
  `ew_*`, `prior_team_*`, etc.), `role_context` 35 (`hmm_state_*`,
  `hmm_predictive_*`, `current_team_*`, `recent_starts_rate_*`,
  `role_events_known_count`, ...), `game_state` 16 (`forecast_lead_hours`,
  `rest_days_gap`, `back_to_back`, `home_away`, `known_status_*`, ...),
  `matchup_quarter` 31, `advanced_opportunity` 21. Missingness is exposed as
  None values; do not fill missing with outcome-derived data.

### Runner and scorecard

- `evaluate_forecasts(cases, forecasts, outcomes, control_arm=...,
  candidate_arms=..., arms=...)` where `forecasts = {arm: {caseKey: record or
  normalized mapping}}`; a normalized mapping is `{status, reason?,
  diagnostic?, provenanceKind?, fpts: array(320), minutes: array(320)}`.
  Returns coverage, per-arm `common`/`standalone` metrics, paired contrasts
  (left minus right; negative is better; week-block + player-cluster
  bootstrap, 2,000 reps, seed 20261220), and `byBlock` breakdown.
- `evaluate_store(store_dir, cases, outcomes, control_arm=..., candidate_arms=...)`
  loads and validates a contract-shaped forecast store and evaluates it.
- `build_retrospective_record(manifest, case, arm, fpts, minutes,
  model_version=..., source=..., ...)` builds a diagnostic record for a Task 2
  envelope case (provenance kind `retrospective_diagnostic`, actual issue =
  origin slot, tipoff = replay tipoff, fit cutoff = block prior fit or origin).
  `retrospective_manifest(arms, artifact_versions=..., source_hashes=...,
  fit_hashes=...)` builds the matching validated manifest.
- `write_scorecard(scorecard, directory=...)` writes `scorecard.json` +
  `scorecard-tables.md`; `render_scorecard_tables(scorecard)`.
- Metrics (parity with the Task 2 formulas): `fptsCrps`,
  `fptsMedianMae`, `fptsCoverage50/80`, `fptsWidth50/80`, `meanBrier` over
  thresholds `(10.6, 16.5, 19.95, 22.35)` with strict `FPTS > threshold`,
  `minutesMedianMae`, `minutesCoverage50/80`, `minutesWidth50/80`. Weighted
  means by `caseWeight`; multiple origins of one outcome are weighted and
  grouped, never treated as independent outcomes.

### Minimal diagnostic pattern

```python
from model import prospective_eval as pe, prospective_contract as pc

env = pe.load_retrospective_envelope(
    blocks=["development"], lead_offsets=[1], limit=1200,
    sample_seed="part-2-task-1")
cases = env.select(blocks=["development"], lead_offsets=[1])
outcomes = {c["playerGameKey"]: env.outcome_for(c) for c in cases}
manifest = pe.retrospective_manifest(
    ["control", "candidate"],
    artifact_versions={"control": "...", "candidate": "..."},
    source_hashes=env.manifest["sourceHashes"] or None)
records = []
for case in cases:
    ...
    records.append(pe.build_retrospective_record(
        manifest, case, arm, fpts320, minutes320,
        model_version="...", source="..."))
store = Path("implementation/prospective-2027/part-2-task-1/store")
pc.append_forecast_records(store, records, manifest=manifest)
scorecard = pe.evaluate_store(
    store, cases, outcomes,
    control_arm="control", candidate_arms=["candidate"])
pe.write_scorecard(scorecard, directory=Path("implementation/prospective-2027/part-2-task-1/scorecard"))
```

The store keeps one canonical row per arm/case/revision; re-running the same
command is idempotent. Larger diagnostics should keep the store bounded
(<= ~1 GB; prefer <= 1,500 cases/arm) and may write a compact display copy
(e.g. first 64 draws) for inspection while retaining aggregate metrics from
the full 320-draw run. If you do not need contract records for a pure unit
test, pass normalized mappings directly to `evaluate_forecasts`.

## Batch-wide rules

- **Evidence status:** this batch is retrospective/diagnostic only.
  `activationAllowed=false`; no candidate enters the dashboard or serving
  defaults. Part I prospective capture may collect fresh origin-known pairs
  under its frozen protocol; Part II diagnostics never qualify an arm for
  release. Use the strongest simpler eligible arm as an additional control
  where indicated.
- **320 aligned draws** per eligible case for the main comparison; paired
  seeds across arms; same scoring revision `37f110a6426b573b` and same
  simulator where comparable. Do not tune on the diagnostic slice you report
  unless explicitly labelled; fit on earlier chronological folds.
- **No look-ahead:** forecasts use origin-known inputs only; post-trigger
  outcomes are labels only. No later bio or first NBA box in a debut forecast.
- **Bounded work:** one bounded retrospective diagnostic or documented
  feasibility blocker per Part II task; run in tens of minutes, not hours.
  Report actual case/outcome/week counts, fallback/abstention rates, and
  label already-inspected blocks development/diagnostic.
- **Handoff:** report + evidence directory + `handoff.md` + final message to
  lead: files, API/schema, exact commands, test results, artifact hashes,
  cohort counts, gate/decision recommendation (or descriptive-only), open
  dependencies. Mark missing real dependencies as pending; a stub supports
  parallel coding but is never reported as real evidence.
