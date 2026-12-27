# C18 — Validated profile donor contract handoff

Machine-readable contract: `contract/c18-validated-profile-donors-contract.json`
(`validated-profile-donors-1`). Synthetic fixtures:
`fixtures/c18/validated_profile_donors_fixture.json` (fixture-only; not real
evidence; no raw play-by-play).

## Producer and validation groups

- `model.make_profile(rows, team, day, role_context=None)` now validates every
  donor through `fantasy_projections.profile_donors` before any value reaches
  `structured_lines`/`samples`.
- Reused validators: `periods.validate_quarter`, `quarter_exposure`,
  `validate_period_stat`/`period_counts_status`; `scoring_line.validate_scoring_line`,
  `validate_minutes_value`, `validate_exposure_arrays` (with explicit
  `allow_zero_regulation` for overtime-only appearances); `closing.is_usable_closing`;
  `result_evidence.map_source_status`.
- **Whole-line box:** all 16 canonical counts must pass
  `scoring_line.validate_scoring_line(require_complete=True)` with positive
  finite minutes <= 60 and non-contradictory participation. Invalid whole-line
  rows are excluded from `profile.rows` with explicit
  `donorCoverage.excludedReasons`/`missingScoreFields`.
- **Quarter:** valid `periods.validate_quarter` plus physical bounds (each
  regulation quarter <= 12 minutes, overtime aggregate compatible with total
  exposure, total <= 60 minutes, multi-OT and overtime-only supported). A valid
  played box row with missing/unreconciled quarter remains a valid
  empirical/full-game donor but not a quarter/closing donor.
- **Period counts:** per-stat independent reconciliation against box stat and
  valid quarter exposure (`period_count_without_exposure` rejects only the
  affected stat; other stats remain usable). Only verified stat rows contribute
  to `statSupport` and `countParameters`/`countGames`; no `periodCounts` or
  invalid exposure contributes no count stats.
- **Closing:** usable current-version reconciled closing feature with coherent
  boolean branch, nonnegative finite minutes/shots/points and
  `minutes <= Q4 exposure + 0.05`; malformed closing features are rejected
  from closing usage/branch weights without removing quarter donors.

## Coverage and identity

- `profile.donorCoverage` always records raw/eligible/excluded counts by reason,
  `quarter.reconciledQuarterGames`/`reconciledQuarterMinutes` (plus regulation,
  overtime and fourth-quarter compatibility minutes), `periodCounts.statSupport`
  and per-stat rejection reasons, `closing.available`/usable/rejected counters,
  and availability provenance (`knownFrom`/`knownUntil`, legacy blank counts).
- Compatible public fields are preserved: `sample.games`,
  `sample.quarterGames`, `sample.fourthQuarterMinutes`,
  `verifiedQuarterCountGames`, `quarterModeledStats`,
  `fantasyScoreQuarterModeledStats` and `reasonCodes`
  (`QUARTER_FEATURES`/`GAME_TOTALS_FALLBACK`/`CLOSING_HISTORY_UNAVAILABLE`).
  Forecast results are unchanged (including seed/digest) for fully valid input.
  `donorCoverage` is added to a forecast result only when `hasInvalidDonors` is
  true; unavailable forecasts preserve `MISSING_REQUIRED_COUNT_EVIDENCE` for
  missing score fields and `INVALID_DONOR_HISTORY` for other invalid whole-line
  rows when no played history remains.
- `profile.profileIdentity.sourceDigest` binds contract version, team/target
  date/model version, evaluated row bodies, `knownFrom`/`knownUntil`
  availability, and validation decisions. `profile_donors.source_rows_digest`
  exposes the corresponding source-row digest for cache keys.

## Consumer handoff

- **C10b/C12 (released calibration):** build prior/case profiles from
  origin-known rows through the same `make_profile` path; use
  `profile_donors.is_profile_box_donor` for target played box filtering
  (`calibration.replay_cases` now does both). Carry
  `profileIdentity.sourceDigest`/`donorCoverage` as additive diagnostic
  provenance if useful; do not rebuild donor eligibility from current rows or
  target outcome identity. No tolerance/gate/default changes.
- **C11 (cache identity):** include validated source revision bodies and
  availability (`profileIdentity.sourceDigest` or
  `source_rows_digest(rows, day).digest`) in profile/prefix-fit cache keys.
  `replay_origin.production_forecast` now includes
  `source_rows_digest(rows, target_day).digest` in its `profile_cache` key.
  A later correction/recovered quarter feature enters only at origins whose
  `EvidenceIndex` resolves that revision; earlier origins retain the older
  missing/fallback profile.
- **C15a/C15b (history/participation):** forecast donor rejection is not history
  absence. A valid played row with missing/unreconciled quarter/period/closing
  features remains valid attendance and a valid empirical/full-game donor; only
  malformed/missing canonical box fields exclude it from forecast whole-line
  donors. Positive-minute contradictory DNP/unknown participation is excluded
  from forecast donors and should be treated as contradictory participation by
  history. Valid low-minute and zero-count rows remain eligible.

## Fixtures and verification

- Fixture cases: twelve valid rows, twelve mutated Q4 2PA +10 rows (zero
  quarter donors, full-game fallback, no artificial quarter draws), mixed
  valid/mutated rows, independent period-stat mismatch, 16 edge rows
  (exposure sum, regulation cap, malformed shapes/vectors, positive count
  without exposure, malformed box/missing field, rare zero, low minute, zero
  counts, multi-OT, overtime-only, rounding tolerance, DNP positive minutes,
  closing availability/rejection) and two historical revision vintages for
  C10b/C11/C12 origin/cache identity.
- All fixtures are synthetic contract-only; real model comparisons,
  calibration refits and activation remain reviewer-owned and blocked. Main
  read-only scan passed 35,084 complete canonical played count lines and
  34,926 reconciled quarter records (including 888 overtime rows and 12
  overtime-only rows).
