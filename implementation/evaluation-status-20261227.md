# Model evaluation status (2026-12-27)

**Status:** the full retrospective/development evaluation that can be built from the
available data is now complete. The frozen protocol as a whole is still
**incomplete**, because authoritative historical provenance and the protected
future outcomes are unavailable. All new numbers below are retrospective
diagnostic evidence, not authoritative release-gate evidence, and no model was
activated.

## Data and evidence boundary

- Main DB `data/player-projections.sqlite3`, SHA-256
  `3b8ae1819d50515bc90b14da9da36d4eda9c64871c50eab850010fc5bb916693`, ends
  **2026-12-15** (42,546 appearances; 70,010 appearance revisions; 3,224 team
  games). Dated evaluation inputs remain absent: `schedule_revisions=0`,
  `team_game_revisions=0`, `opportunity_features=0`, `player_advanced_features=0`,
  `team_advanced_features=0`, `team_game_availability=0`, `closing_evidence=0`,
  `role_events=0`, `scorecard_records=0`, `lock_in_decisions=0`.
- Ten saved snapshots exist (published 2026-12-16T11:14:37Z through
  2026-12-17T10:27:02Z), with target dates through 2026-12-18 but no result
  rows after 2026-12-15. The final holdout (2027-02-01 through 2027-03-31) has
  not occurred.
- The current-feature diagnostic dataset was built read-only from the main DB:
  `data/eval/20261227/v2-diagnostic-full` (`part2-task1-feature-dataset-2`,
  `pit-ml-features-2`, 127,638 cases, 42,546 outcomes, 283 columns, folds 1-6).
  It lacks corrected per-case `inputProvenance`; it is retrospective diagnostic
  material, not an authoritative point-in-time dataset.
- The archived 2026-12-20 dataset was re-hashed and is complete, but it is the
  retired leaked `pit-ml-features-1` dataset and cannot be used for the current
  contract.

## Completed diagnostic evaluations

All scripts are in `implementation/scripts/` and full reports are in
`implementation/evaluation-run-20261227/`:

| Component | Scope | Report |
|---|---|---|
| Direct score quantiles | OOF folds 1-6 + already-inspected Dec 1-15 diagnostic | [direct-oof-report.md](evaluation-run-20261227/direct-oof-report.md) |
| Forest box model | OOF folds 1-6 + Dec 1-15 diagnostic; complete coherent lines | [forest-oof-report.md](evaluation-run-20261227/forest-oof-report.md) |
| Minutes head | OOF folds 1-4 + diagnostic, 320 shared exposures | [minutes-oof-report.md](evaluation-run-20261227/minutes-oof-report.md) |
| Shooting head | OOF folds 1-4 + diagnostic, 320 draws | [shooting-oof-report.md](evaluation-run-20261227/shooting-oof-report.md) |
| Non-shooting counts head | OOF folds 1-4 + diagnostic, six count heads | [counts-oof-report.md](evaluation-run-20261227/counts-oof-report.md) |
| Composed box model | OOF folds 1-4 + diagnostic, 16-field coherent lines | [composed-oof-report.md](evaluation-run-20261227/composed-oof-report.md) |
| Recent-empirical reference | OOF folds 1-6 + diagnostic, score-only reference | [recent-baseline-report.md](evaluation-run-20261227/recent-baseline-report.md) |
| Released-model comparator | 1,268-case task 7 cohort, 320 complete-line draws | [released-comparator-report.md](evaluation-run-20261227/released-comparator-report.md) |
| Common scorecard and ensembles | direct/forest/recent/composed score mixtures + coherent-box mixture | [scorecard-oof-report.md](evaluation-run-20261227/scorecard-oof-report.md) |
| 1,268 cohort gate audit | task 7 candidate vs released diagnostic comparator | [cohort-1268-scorecard-report.md](evaluation-run-20261227/cohort-1268-scorecard-report.md) |

Every fold script applied a static fit cutoff strictly before the earliest
validation origin (for example fold 1: earliest origin 2025-12-25T12:00Z,
cutoff 2025-12-25T11:59:59.999999Z), rather than the legacy `trainEnd`, and
excluded lead-offset training rows. The Dec 1-15 block is explicitly
already-inspected development diagnostic, never untouched holdout.

## Main diagnostic results

- Folds 1-6 common universe: 40,239 cases, 13,493 outcomes, 22 ISO weeks.
  Pooled CRPS: direct `3.208798`, forest `3.238106`, recent reference
  `3.614294`, fitted score-only mixture `3.193328`. Paired direct-minus-recent
  CRPS `-0.405496` (95% CI `[-0.466182, -0.349460]`); forest-minus-recent
  `-0.376189` (`[-0.448713, -0.313258]`).
- Development folds 5-6 (12,050 cases, 4,057 outcomes, 7 weeks): direct
  `3.289394`, forest `3.268076`, recent `3.775836`, frozen mixture `3.256126`.
  The base score mixture was fit only on folds 1-4 (weights: direct `0.714637`,
  forest `0.218887`, recent `0.066476`).
- Dec 1-15 diagnostic (2,890 cases, 966 outcomes, 3 weeks): direct `2.897207`,
  forest `2.973687`, recent `3.197670`, frozen mixture `2.898091`. This block
  is descriptive only and below the 4-week subgroup rule.
- Extended composed universe folds 1-4: 28,189 cases, 9,436 outcomes, 15 weeks.
  Direct `3.174346`, forest `3.225294`, recent `3.545240`, composed `3.185872`,
  4-arm mixture `3.153280`. Extended mixture weights: direct `0.430968`, forest
  `0.143148`, recent `0.036632`, composed `0.389252`.
- Coherent-box mixture (fold 1-4 fit): forest `0.368330` / composed `0.631670`;
  CRPS folds 1-4 `3.165563`, diagnostic `2.890683`. The score-only mixture is
  not a coherent-box ensemble.
- 1,268-case task 7 cohort: candidate CRPS `3.268032` vs released diagnostic
  comparator `3.266629`, paired difference `+0.001403`, week-block bootstrap
  95% CI `[-0.052786, +0.053907]`. The crude development gate **fails**:
  7 of 8 required weeks, CRPS improvement `-0.043%`, bootstrap upper endpoint
  above zero, plus secondary pinball/per-threshold Brier/Lock-In calibration
  failures. The released comparator is `non_authoritative_uncalibrated_diagnostic`
  (no eligible calibration artifact at historical origins; missing schedule/
  roster context), not a verified production reference.

## What remains and what we are waiting for

The remaining work is evidence acquisition, not more implementation or more
parallel retrospective fits:

1. **Confirmation and final holdout outcomes.** The confirmation window
   (2026-12-16 through 2027-01-31) has no verified outcomes in the DB; the final
   holdout (2027-02-01 through 2027-03-31) is in the future. Both need the
   predeclared minimum matched outcomes/weeks and must only be opened after a
   frozen candidate and valid comparator exist.
2. **Authoritative historical source history.** Dated origin-known roster/
   schedule/calendar revisions, verified finals and discipline evidence,
   closing/advanced/opportunity histories, and genuine as-of-rule label
   revisions for the fit cutoffs. Current history rows are blank or
   post-origin.
3. **A genuine released-model comparator.** A verified production reference
   whose per-case configuration is authoritative on the evaluation origins, not
   the uncalibrated historical diagnostic used here. The existing 1,268 cohort
   lacks team/opponent/homeAway at origin and has no eligible calibration
   artifact before its origins.

Until those arrive, no candidate satisfies the activation rules. The released
default (`quarter-role-closing-6`), strict Lock-In `FPTS > scoreToBeat`,
Doubtful/Out zero, Sleeper bonuses, refresh-on-request, pruning off by default
and inactive experimental status remain unchanged.

## Reproduction

Run each evaluation script from the project root with
`fantasy_projections/.venv/bin/python` and `PYTHONDONTWRITEBYTECODE=1`; the
exact commands, input hashes, fold cutoffs, counts and limitations are in the
linked reports and in `data/eval/20261227/*/manifest.json`. No main DB rows,
model defaults, scoring rules or plan files were changed. The read-only current
blocker probe is
[`evaluation-run-20261227/a09d-real-blockers-20261227.json`](evaluation-run-20261227/a09d-real-blockers-20261227.json).

## Prospective continuation (2026-12-28)

The updated handoff was started. The local/public
[source coverage audit](evaluation-run-20261228/source-coverage-20261228.md) and
[coverage table](evaluation-run-20261228/coverage-table-20261228.md) confirm
that no source checked in this audit supplies authoritative origin-known history
for folds 1-4 or the full development period. Official NBA schedule and
box-score endpoints are reachable with browser-style headers; HTTP 200
availability metadata exists for all 83 elapsed confirmation-window game
endpoints checked, but response bodies were not read, finality was not
inferred, no outcome values were used for grading, and the main DB still ends
2026-12-15.

The composed arm was extended through folds 5-6. On the common development
universe (12,050 cases, 4,057 outcomes, 7 ISO weeks), CRPS is direct 3.289394,
forest 3.268076, composed 3.254636, recent reference 3.775836, frozen four-arm
score mixture 3.231504, and frozen forest+composed coherent-box mixture
3.222759. The 1,268-case all-arm diagnostic is recorded in
[cohort-1268-arms-report.md](evaluation-run-20261227/cohort-1268-arms-report.md).

A [revised draft prospective predeclaration](prospective-predeclaration-draft-20261228.md)
is submitted for reviewer approval after an independent advisory review
([memo](evaluation-run-20261228/predeclaration-review.md)) found the first draft
needed revision. The revision separates the provisional blind evaluation path
(activation blocked by the unmet development gate) from an activation-eligible
path that would require a new prospective development block. It proposes
excluding the elapsed 2026-12-16..2027-01-03 confirmation period that lacks
frozen side-by-side challenger captures, using 2027-01-04..2027-01-31 as new
confirmation and preserving 2027-02-01..2027-03-31 as the untouched holdout,
with an explicit stop rule and approval deadline.

A fixture-only capture/grading dry run is recorded in
[capture-dryrun-report.md](evaluation-run-20261228/capture-dryrun-report.md);
it validated idempotent recapture, late/equal-to-tipoff rejection, conflicting
duplicate rejection, missing-arm accounting, corrected/missing final handling
and exact reproduction of source CRPS metrics on a development fixture. Its
bounded serving check invoked the released comparator, direct and forest
artifacts and matched retained draws exactly or within the recorded float32
tolerance; the recent/mixture arms were replayed and the composed serving
bundle remains unresolved. It does not authorize live capture; the live source
adapter, compatible composed serving bundle, full approved serving calls and
reviewer approval remain outstanding. No prospective scored cases have been
collected.

## Stage 2 pre-capture package (2026-12-28)

The updated reviewer decisions in `plan/tasks.md` authorize the provisional
blind comparison and Stage 2 preparation. The execution-agent decisions and
the final provisional predeclaration are recorded in
[stage2-provisional-protocol-decisions-20261228.md](stage2-provisional-protocol-decisions-20261228.md)
and
[prospective-predeclaration-stage2-20261228.md](prospective-predeclaration-stage2-20261228.md).
The frozen live lineup is released comparator + direct fold-6 + forest fold-6;
forest is the lead. Composed, the coherent-box mixture, the score mixtures and
the recent reference are excluded from live capture and remain retrospective
diagnostics. The capture horizon is H24 only (±30 minutes); windows are
2027-01-04..2027-01-31 confirmation and 2027-02-01..2027-03-31 holdout.

The Stage 2 package is in
[stage2-pre-capture-report.md](stage2-pre-capture-20261228/stage2-pre-capture-report.md)
and `implementation/stage2-pre-capture-20261228/`. It includes runnable
serving adapters, complete direct/forest candidate bundles, consumed-evidence
ledgers, source/dataset/artifact hashes, and a fresh-origin fixture-only dry
run (2026-12-01/2026-12-02, six development cases). All 18 Stage 2 checks
passed; the released provider matched direct `production_forecast` 6/6 with
max difference 0.0, direct and forest fold-6 were invoked, and the store,
idempotency, late/conflict, missing-arm and corrected/missing-final checks
passed. Code baseline `edc16cf` is committed.

The Stage 2 conditional approval decision is documented in
`implementation/stage2-pre-capture-20261228/stage2-approval-decision-20261228.md`.
Before the first scored capture, the origin-known source adapter/scheduler,
storage/retention check, final live-serving smoke check, and final commit/hash
verification must still be completed. No live capture or activation is
authorized yet.

The origin-known source adapter is implemented in fixture/rehearsal mode at
`implementation/scripts/stage2_origin_source_adapter_20261228.py`, with the
[source-adapter report](evaluation-run-20261228/source-adapter-report.md).
Using the shared synthetic origin-universe fixture shifted to a fresh
development origin (2026-12-03T00:30Z / target 2026-12-04), it enumerated seven
origin-known cases, wrote a 283-feature case bundle with zero outcome rows,
invoked all three live-lineup arms at 320 draws, and passed production-path,
append-only, idempotency, late-publication, conflicting-duplicate, missing-arm
and store checks. The main DB remained unchanged. Live NBA/Sleeper fetching,
source-snapshot durability, injury ingestion and the H24 scheduler are still
required before live capture.

A bounded live-input rehearsal is recorded in
[live-input-rehearsal-report.md](evaluation-run-20261228/live-input-rehearsal-report.md).
It fetched only official NBA schedule metadata and Sleeper user/league/roster/
player metadata, copied the main DB read-only and retained history through
2026-12-15, inserted a live schedule revision and 579-person origin snapshot in
a temporary DB, and enumerated 676 certified origin-known cases for targets
2027-01-04..2027-01-05 (273 + 403; 15 games; 602 players; 283 features; zero
outcome rows). A six-case subset was served through all three Stage 2 arms
with 320 draws; direct production-path verification passed 6/6. No NBA box
score/final/play-by-play endpoint or injury PDF was fetched, no official
capture-store publication occurred, and the main DB hash remained unchanged.
Origin-time refetch/publication validation, injury ingestion, the H24
scheduler, storage/retention verification and final live-capture start
confirmation remain required.

## Backtest-only completion (2026-12-29)

On 2026-12-29 the user directed that the scheduled prospective capture be
skipped and that the goal continue with the retrospective backtest. Both
scheduled capture tasks were deleted; no official capture was published and no
future confirmation or holdout evidence is claimed.

The rolling-origin OOF methodology was re-verified from the retained direct and
forest manifests: each fold's fit cutoff precedes its earliest validation
origin, training target dates end before the cutoff, and training/validation
case and outcome sets do not overlap. On 2026-12-29 the common scorecard and
the 1,268-case comparator gate audit were independently recomputed:

- the common-scorecard `metrics.json` was byte-identical to the retained file
  (SHA-256 `79fcfb0d553bafdf48c1a65efff8312a60bada0ef78564efee8db9a0d56f05d7`);
- the comparator gate reproduced primary gate false, secondary gate false,
  development launch gate false and activation disallowed;
- development folds 5-6 (12,050 cases, 4,057 outcomes, 7 ISO weeks) give CRPS:
  direct `3.289394`, forest `3.268076`, composed `3.254636`, base 3-arm
  mixture `3.256126`, extended 4-arm mixture `3.231504`, coherent-box mixture
  `3.222759`;
- the 1,268-case released-comparator diagnostic remains a failed gate:
  candidate `3.268032` versus comparator `3.266629`, paired difference
  `+0.001403` (95% CI `[-0.052786, +0.053907]`), only 7 weeks, comparator
  non-authoritative.

The evaluation is complete for the backtest-only scope. No candidate is
activated; the released model remains the default. The full completion record,
methodology, reproducibility commands and limitations is
[backtest-completion-report.md](evaluation-run-20261229/backtest-completion-report.md).
