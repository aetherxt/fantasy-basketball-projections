# C18 — Validate reconciled quarter and period-count donors in released forecasts

**Assignment:** C18 (second post-merge corrective goal)  
**Implementation completion (UTC):** 2026-12-23T20:57:05Z  
**Status:** implementation and synthetic/contract tests complete; no activation; real comparative validation and release-gate evidence remain reviewer-owned/pending.

## 1. Scope and frozen baseline

Validated the released forecast donor profile built by `model.make_profile`
before any empirical, quarter, count or closing value reaches
`structured_lines`/`samples`, and published a shared validated donor/period
contract and synthetic fixtures for C10b/C11/C12 and C15a/b coordination. No
main, plan or existing shared files were edited. No production defaults,
scoring weights, Lock-In semantics (`FPTS > scoreToBeat`), official
Doubtful/Out zero, Sleeper bonuses, refresh-on-request, pruning-off,
raw-play-by-play temporary policy, no-auto-fit behaviour or inactive candidate
states were changed.

Frozen baseline (`20261223-180348`):

- Baseline path: `fantasy_projections/subagent_work/fantasy-projections-baseline-goal-corrective-c-20261223-180348`
- Baseline DB backup SHA-256: `0b3f8b7a8205bc03312904da81fcfafc675606450a8d447ca5ff39330f621987`
- Main DB raw SHA-256 (unchanged before/after): `a5f342656247c9b13bef61624edf07a6d06453a551af69b5c4ab7b5f8128418e`
- Baseline source hashes:
  - `model.py`: `c036293766c5e18b41206f6ec31061be2bd827d2f059f237a92a1e287986e596`
  - `periods.py`: `b2dd06a579fe28e6a15b2ba88b7c266633954762870ab4d9f5d3e13a296696fd`
  - `replay_origin.py`: `3f95a5ceb6685658e5cd5a304b937b313ed322c3919d1236755666cc60120d50`
  - `calibration.py`: `6a8fd9f3b4636e7414e40b8afa020de5f20ddda9673ddb80ecbaaca12b664b83`
  - `scoring_line.py`: `ed24225026336f0261ef02332da33aa001216559cd6b93b03ed19a7b75350c31`

All probes on main data used read-only mode/copies under `/tmp/opencode/c18-*`;
temporary files were cleaned after verification.

## 2. Reproduction before and after

Probe: twelve coherent `test_replay_origin.make_row` rows starting
`2026-11-01`; add `+10` to each row's fourth-quarter two-point attempts without
changing box totals. Command:

```bash
PY=/home/aether/Documents/fantasy/fantasy-projections/fantasy_projections/.venv/bin/python
# probe script creates the 12 rows, mutates Q4 attempts[0] += 10, runs
# periods.validate_quarter, model.make_profile and model.forecast(seed=7)
cd fantasy-projections-baseline-goal-corrective-c-20261223-180348
OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 PYTHONDONTWRITEBYTECODE=1 "$PY" /tmp/opencode/c18_repro_probe.py
cd ../fantasy-projections-track-goal-corrective-c18-20261223-180348
OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 PYTHONDONTWRITEBYTECODE=1 "$PY" /tmp/opencode/c18_repro_probe.py
```

Baseline result:

```
validate_quarter= (False, 'quarter_shot_totals_mismatch')
quarterGames= 12 quarterMinutes= 90.0 rates= True
forecastBasis= assumes_playing quarterGames= 12 reasonCodes= ['QUARTER_FEATURES', 'MATCHUP_CONTEXT_NOT_APPLIED', 'FAST_ROLE_STATE_NOT_SUPPLIED', 'CLOSING_HISTORY_UNAVAILABLE']
donorCoveragePresent= False
```

C18 result:

```
validate_quarter= (False, 'quarter_shot_totals_mismatch')
quarterGames= 0 quarterMinutes= 0 rates= False
forecastBasis= assumes_playing quarterGames= 0 reasonCodes= ['GAME_TOTALS_FALLBACK', 'MATCHUP_CONTEXT_NOT_APPLIED', 'FAST_ROLE_STATE_NOT_SUPPLIED', 'CLOSING_HISTORY_UNAVAILABLE']
donorCoveragePresent= True
```

Consequences verified by `test_profile_donors_c18.py`:

- All twelve boxes remain valid empirical/full-game donors; zero quarter
  donors, no quarter `rates` or `countParameters`, full-game fallback is
  available, and `donorCoverage` records 12 `quarter:quarter_shot_totals_mismatch`
  rejections.
- Deterministic draws equal the same rows with the unreconciled `quarter`
  removed entirely (no artificial quarter output) for the same seed.
- Ordinary `forecast` and opt-in research export agree: research lines pass
  canonical `validate_scoring_line(require_complete=True)` and minutes bounds,
  `lineValidation.valid=True`, `wholeLineRescoreExact=True`, and
  `scoreDraws` equals ordinary `_draws`.

## 3. Changed implementation, files, schema/API

### New module

- `fantasy_projections/profile_donors.py`
  - Contract version `validated-profile-donors-1`; reuses existing
    `periods.validate_quarter`, `quarter_exposure`,
    `validate_period_stat`/`period_counts_status`,
    `scoring_line.validate_scoring_line`, `validate_minutes_value`,
    `validate_exposure_arrays`, `closing.is_usable_closing` and
    `result_evidence.map_source_status`.
  - `classify_donor_row`, `select_profile_donors`, `summarize_donor_coverage`,
    `is_profile_box_donor`, `participation_status`, `validate_box_line`,
    `validate_played_minutes`, `validate_quarter_exposure`, `classify_quarter`,
    `classify_period_counts`, `classify_closing`, `row_provenance`,
    `source_rows_digest`, `canonical_json_sha256`, `profile_identity`.
  - Whole-line box validation excludes malformed/missing canonical count lines
    and contradictory positive-minute DNP/unknown participation; valid boxes
    with missing/unreconciled quarter remain empirical/full-game donors.
  - Quarter donor requires `periods.validate_quarter` plus physical exposure
    bounds: regulation quarters <=12 minutes, overtime aggregate compatible
    with total box exposure, total <=60 minutes, with multi-OT, overtime-only
    and sub-2-second box/quarter rounding tolerance supported. The last two
    match real main rows (12 overtime-only rows; 34 rows with 1-second
    rounding differences).
  - Period-count stats are validated independently per stat; one invalid stat
    vector is excluded only for that stat and other valid stats remain usable.
    Count donors require valid structural/physical exposure; no missing quarter
    exposure contributes count stats.
  - Closing features require usable current-version reconciled feature,
    boolean branch, nonnegative finite minutes/shots/points and minutes <= Q4
    exposure + 0.05; malformed closing features never enter closing usage or
    branch weights while quarter donors remain.
  - Coverage always available on `profile.donorCoverage`: raw/eligible/excluded
    counts and reasons, `missingScoreFields`, quarter fields including
    `reconciledQuarterGames`, `reconciledQuarterMinutes`, regulation/overtime/
    fourth-quarter minutes and overtime games, per-stat `statSupport` and
    rejection reasons, closing `available`/usable/rejected counters, and
    availability provenance (`knownFrom`/`knownUntil`, legacy blank counts).
  - `profile.profileIdentity` binds contract version, team/date/model version,
    evaluated row body digests, availability fields and validation decisions.
    `source_rows_digest(rows, day)` provides the corresponding cache-key digest.

### Modified files/functions

- `fantasy_projections/model.py`
  - `make_profile`: uses `profile_donors.select_profile_donors`; preserves the
    released weight/rates/conversion/count formulas and exact order for fully
    valid rows. Adds `donorCoverage` and `profileIdentity`; keeps compatible
    `quarterGames`, `quarterMinutes`, `quarterRows`, `quarterWeights`,
    `countParameters`, `countGames`, `closingModel`.
  - `forecast`: preserves result JSON/seed/digests for valid input; adds
    `donorCoverage` only when `hasInvalidDonors` is true; unavailable
    all-missing-score-field case preserves `MISSING_REQUIRED_COUNT_EVIDENCE`,
    other all-invalid vs empty-history cases use explicit
    `INVALID_DONOR_HISTORY`/`NO_PLAYED_HISTORY` and carry coverage.
- `fantasy_projections/replay_origin.py`
  - `production_forecast`: includes validated
    `source_rows_digest(rows, target_day).digest` in the `profile_cache` key so
    later source revisions/availability cannot alias earlier profiles.
  - `ReleasedProductionComparatorProvider.predict` unavailable branch carries
    `missingCounts` from `donorCoverage.missingScoreFields` and additive
    `donorCoverage` when present.
- `fantasy_projections/calibration.py`
  - `replay_cases`: target played box rows use the same
    `profile_donors.is_profile_box_donor` whole-line filter as the released
    profile builder; prior/case profiles still go through `model.make_profile`.
    No selection/gate/tolerance changes.
- `fantasy_projections/scoring_line.py`
  - `validate_exposure_arrays`: additive optional
    `allow_zero_regulation=False` keyword (default unchanged) so C18 can reuse
    the canonical exposure validator for real overtime-only appearances while
    enforcing regulation-quarter/overtime/total bounds.
- Existing tests updated only where fixtures were canonically incoherent and
  rejected by the new required validation:
  - `test_form.py`: `make_row` fills quarter shot totals matching its box row
    (real C18 valid-quarter fixtures).
  - `test_projections.py`: sparse-block quarter fixture uses reconciled Q4
    shot totals.
  - `test_closing_evidence.py`: closing replay fixture points changed 20 -> 21
    to match its shooting counts.
  - `test_thresholds.py`: `appearance_row` constructs shots/free throws matching
    requested `pts` identity.
  - `test_injury_report_history.py`: fixture points 17 -> 19 to match box
    shooting.
  - `test_released_score_export_a03a.py`: missing-count research-export test
    builds a base profile before removing `pf`; lazy-import test now expects
    canonical `scoring_line` donor validation on the ordinary path while still
    blocking `ml_replay`/`ml_features`/`ml_forest`.
- New tests: `fantasy_projections/test_profile_donors_c18.py` (11 tests) covering
  the audit reproduction, valid-row stability, per-stat independence, exposure/
  shape/box/missing-field/rare-zero/low-minute/zero-count/OT/multi-OT/
  overtime-only/rounding/DNP/closing cases, origin revision recovery with
  shared profile cache, released calibration replay filtering, and a normal
  `service._refresh` snapshot fixture with mutated quarters.

### Additive schema/API surface

- `profile` object: `donorCoverage`, `profileIdentity` (always); existing
  public forecast response unchanged for fully valid input (verified digest
  `9e6fa04adc69891cf48b08515694e8a008c791e1f436668857f9fc53a90a62a4`).
- Forecast `donorCoverage` appears conditionally only when invalid donors exist;
  unavailable path can include it with preserved/expanded reason codes.
- Shared contract documents reason-code prefixes and all coverage/identity
  fields; no new CLI command, migration, activation flag or candidate change.

## 4. Shared contract, fixtures and manifests

Published under
`fantasy_projections/subagent_work/fantasy-projections-goal-corrective-c-shared-20261223-180348`:

| File | Bytes | SHA-256 |
| --- | ---: | --- |
| `contract/c18-validated-profile-donors-contract.json` | 14891 | `15cea82554c215a2755979dbee621d60b2abcdabaf692edb4b896327f4546d5b` |
| `contract/c18-validated-profile-donors-contract.md` | 5996 | `87628465d7d5972b3c8a0fb6bfa649f87ee48679e9b5aa9e138a4c1bbdd51078` |
| `fixtures/c18/validated_profile_donors_fixture.json` | 246506 | `9b1d854b9c92e807f986c19c92e0ec3e22434fe2ef28e6cf82ac494e9d7dceb8` |
| `fixtures/c18/README.md` | 1116 | `965d0107e8d9d77a4e7a61af43f1ac82aefe733a012725a184c632002f72cc1f` |
| `fixtures/c18/SHA256SUMS` | 180 | `aed4b12c7bf6b01fed6373739cf44262cf95b7163589e4b888c00fde0fca49ea` |
| `manifest/c18-profile-donors-manifest-20261223-205434.json` | 6195 | `9c9ade0f1f4d6c22e180ee995a75600f395b313f687ac7e501da7e947b991e61` |
| `manifest/c18-profile-donors-manifest-20261223-205434.json.sha256` | 115 | (raw-file sidecar for manifest) |

The fixture is explicitly synthetic/contract-only (`fixtureOnly=true`,
`notRealEvidence=true`, `evidenceKind="synthetic_fixture_contract_only"`); it
contains compact box/quarter/period-count rows only, no raw play-by-play. It
contains the 12-row audit reproduction, valid/mixed rows, independent stat
mismatch, 16 edge rows (exposure sum, regulation cap, malformed shapes/vectors,
positive count without exposure, malformed box/missing field, rare zero, low
minute, zero counts, multi-OT, overtime-only, rounding tolerance, positive
minute DNP, closing availability/rejection) and two historical revision
vintages. A verification script recomputed all expected case/edge/vintage
fields against the track implementation: passed.

Consumer handoff (also in contract):

- **C10b/C12:** use origin-known rows and `model.make_profile`; target case
  box filtering shares `profile_donors.is_profile_box_donor`
  (`calibration.replay_cases` updated). Keep profile identity/coverage additive
  in diagnostics; no origin opportunity, selection or gate changes made here.
- **C11:** include `profileIdentity.sourceDigest` /
  `source_rows_digest(rows, day).digest` in profile/prefix-fit cache keys;
  `production_forecast` profile cache already includes the source-row digest.
  Later corrected recovered features appear only at origins whose evidence
  resolves that revision.
- **C15a/C15b:** forecast donor filtering does not remove valid played history
  attendance for missing/unreconciled quarter/period/closing features; use
  `profile_donors.participation_status`/`result_evidence` for contradictory
  positive-minute DNP. Valid low-minute and zero-count rows remain eligible.

## 5. Verification commands and results

Pinned venv: `/home/aether/Documents/fantasy/fantasy-projections/fantasy_projections/.venv/bin/python`; threads env 2; `PYTHONDONTWRITEBYTECODE=1`.

1. **Py_compile (selected changed modules):**
   ```bash
   cd fantasy-projections-track-goal-corrective-c18-20261223-180348
   PYTHONPYCACHEPREFIX=/tmp/opencode/c18-pycache PYTHONDONTWRITEBYTECODE=1 \
     "$PY" -m py_compile fantasy_projections/profile_donors.py fantasy_projections/model.py \
     fantasy_projections/replay_origin.py fantasy_projections/calibration.py \
     fantasy_projections/scoring_line.py fantasy_projections/test_profile_donors_c18.py
   ```
   Result: `PY_COMPILE_OK` (exit 0).

2. **New focused regression tests:**
   ```bash
   OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 PYTHONDONTWRITEBYTECODE=1 \
     "$PY" -m unittest -v fantasy_projections.test_profile_donors_c18
   ```
   Result: **Ran 11 tests in 0.737s — OK**, exit 0.

3. **Full suite (all 61 `fantasy_projections.test_*.py` modules including new
   C18 test + both fixture contract modules):**
   ```bash
   MODS=$(ls fantasy_projections/test_*.py | sed 's#/#.#g; s#\.py$##' | tr '\n' ' ')
   env -u FANTASY_PROJECTIONS_BASELINE_DB PYTHONPATH=. PYTHONDONTWRITEBYTECODE=1 \
     OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2 NUMEXPR_NUM_THREADS=2 \
     TMPDIR=/tmp/opencode/c18-tmp "$PY" -m unittest $MODS \
     fantasy_projections.fixtures.pit_revision.test_contract \
     fantasy_projections.fixtures.pit_cutoff.test_contract
   ```
   Result: **Ran 1191 tests in 789.052s — OK (skipped=7)**, exit 0.
   Log SHA-256: `ca232def9727d7bad78b155a8de5dd4f5b305a572e0356e098ce0c58f27c3b92`.
   (Seven environment/optional-data skips; zero failures/errors. Note: the
   isolated track copy's read-only `implementation` tree permissions were
   adjusted to writable within the track so temporary fixture tests could run;
   no code/test file outside the listed C18 slice changed.)

4. **Read-only main validation scan (fresh copy `/tmp/opencode/c18-main-scan.sqlite3`,
   DB SHA-256 verified equal to main `a5f342...8418e`):**
   - Appearance rows: **42,546**; non-played (min <= 0): **7,462**; positive
     minutes: **35,084**.
   - Complete canonical count lines passing
     `scoring_line.validate_scoring_line(require_complete=True)`: **35,084 /
     35,084**; `wholeLineEligible`: **35,084**; zero whole-line exclusions.
   - Quarter-present rows: **34,926**; `periods.validate_quarter` pass:
     **34,926**; C18 physical exposure bounds pass: **34,926**; zero exposure
     rejections. Overtime rows **888** (max overtime cell **600.0 s**; 12
     overtime-only rows handled with `allow_zero_regulation`).
   - Period-count rows **34,926**; statuses verified **34,055**, partial
     **871**; C18 stat support: oreb **34,740**, dreb **34,737**, ast
     **34,312**, stl **34,914**, blk **34,890**, tov **34,907**.
   - Closing rows **0**; closing usable **0**. Main data therefore has no
     current corruption finding under the existing validators and no real
     closing profile evidence; the C18 defect is a defensive consumer-side
     vulnerability demonstrated with synthetic/contract fixtures.

5. **Valid-input stability checks:**
   - Baseline vs C18 `make_profile` old-key outputs exactly equal on A03a
     fixture rows and 12-row replay fixture (hash comparison);
   - pinned A03a forecast JSON digest remains
     `9e6fa04adc69891cf48b08515694e8a008c791e1f436668857f9fc53a90a62a4`
     (same as baseline);
   - default seed and candidate statistical formulas unchanged; full valid-input
     forecast schema unchanged.

6. **Main/baseline integrity:** main DB SHA-256 `a5f342...8418e` and baseline
   backup `0b3f...41987` unchanged after all commands.

## 6. Focused patch

- Track patch: `implementation/goal-corrective-c18-patch-20261223-205434.diff`
  (103,363 bytes; SHA-256
  `e71b2793575cffe7f9f84d5f78aad8a586fdc2eda6add96e9a476d9ea5058b83`).
- Contains only the C18 code/test slice: `profile_donors.py`,
  `model.py`, `replay_origin.py`, `calibration.py`, `scoring_line.py`,
  `test_profile_donors_c18.py`, and the seven fixture-coherence test updates.
  Dry-run patch against the frozen baseline: all 12 files check cleanly.

## 7. Limitations, missing real evidence and blockers

- The audit defect is a defensive consumer vulnerability for malformed,
  legacy or partially revised rows; the current read-only main scan found
  35,084 valid complete count lines and 34,926 reconciled quarter rows passing
  validation, so no present main quarter/count corruption is claimed.
- Main has **0 closing_evidence/closing rows**, **0 role_events**, **0 injury
  report editions**, and legacy-unversioned appearance period evidence; real
  closing-profile and origin-revision recovery comparisons require genuine
  archived closing/period revisions and remain reviewer-owned.
- Contract/fixtures are synthetic/contract-only and never count as real
  coverage, OOF folds, comparator pairing, calibration selection evidence or
  release-gate evidence. No real candidate activation or model selection was
  performed; `activationAllowed=false`, `selectedArm=null`, default remains
  `quarter-role-closing-6`.
- No raw play-by-play is stored or added to temp artifacts.
- Full C10b/C11/C12/C15a/b integration remains with those owners; this track
  supplies the shared interfaces, fixtures, cache-key hook and consumer
  handoff above.

## 8. Integration/merge handoff

Merge C18 at G1 after/with the agreed shared-file reconciliation order:
`scoring_line.py` (additive keyword), `model.py` (`make_profile`/`forecast`
donor validation + conditional coverage), `replay_origin.py`
(`production_forecast` cache key + provider unavailable missing counts),
`calibration.py` (`replay_cases` target donor filter), and tests. Re-run C18
focused tests, affected form/closing/thresholds/injury/ML scoring/replay
tests, and the full suite from main after reconciling overlapping C-track
hunks. C07 should regenerate live fixture/source manifests after all
producer/fixture merges; our shared fixture has its own
`fixtures/c18/SHA256SUMS` and `manifest/c18-profile-donors-manifest-20261223-205434.json`
and never replaces historical manifests.
