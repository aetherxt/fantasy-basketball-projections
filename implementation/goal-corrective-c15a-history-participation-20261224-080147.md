# Goal Corrective C15a — Separate actual appearance membership, scorable outcomes and metric denominators

- **Assignment:** C15a — Separate verified participation from score availability
  in appearance windows and denominators. Brief:
  `plan/corrective-second-followup/c15a-appearance-membership.md`; audit
  `implementation/audit-remaining-forecast-paths-20261223-171755.md#c15ac15b--history-membership-and-aggregates-are-inconsistent-with-scoring-evidence-high`.
- **Track (writable source/tests/docs):**
  `/home/aether/Documents/fantasy/fantasy-projections/fantasy_projections/subagent_work/fantasy-projections-track-goal-corrective-c15a-20261223-180348`
- **Baseline (read-only):**
  `/home/aether/Documents/fantasy/fantasy-projections/fantasy_projections/subagent_work/fantasy-projections-baseline-goal-corrective-c-20261223-180348`
  (`runStamp=20261223-180348`, `baselineDbSha256=0b3f8b7a8205bc03312904da81fcfafc675606450a8d447ca5ff39330f621987`).
- **Main raw DB hash (untouched, verified before and after):**
  `a5f342656247c9b13bef61624edf07a6d06453a551af69b5c4ab7b5f8128418e`
  (matches `BASELINE.json`; plan SHA-256
  `4be4d68565b7d3b95990f45347c1b4dd916f9d2cb600454d2fe325997d0c9ac8`).
- **Shared handoff root:**
  `/home/aether/Documents/fantasy/fantasy-projections/fantasy_projections/subagent_work/fantasy-projections-goal-corrective-c-shared-20261223-180348`
  (unique C15a paths only: `contract/c15a-*`, `fixtures/c15a/*`,
  `manifest/c15a-*`). Existing shared C09/C17/C18/C24 files untouched.
- **Status:** Implemented and verified in the isolated track against synthetic
  temp-SQLite fixtures and the frozen baseline DB read-only copy/probes. No
  main/baseline/plan edit, no schema migration, no real refresh, no
  scoring/default/activation change. All C15a fixtures are **synthetic
  contract-only** and never count as real evidence. No candidate was activated;
  default released model, strict Lock-In `FPTS > scoreToBeat`, Sleeper bonuses,
  official Doubtful/Out zero, refresh-on-request, pruning off by default,
  temporary-only raw PBP and inactive experimental candidates are unchanged.
- **Focused patch:**
  `implementation/goal-corrective-c15a-patch-20261224-075007.diff` (10 files,
  `264570` bytes, SHA-256
  `034beabc25b1fdf0c7438d82c4d25db2864206d1a4ce0bad847f175532094384`);
  baseline-relative, `patch --dry-run -p1` from the frozen baseline root
  reported all 10 files cleanly (`rc=0`), no baseline write.

## 1. Scope and implementation

### Shared participation / score / box classification (`history_window.py`)

- Added the additive C15a taxonomy:
  - `participationStatus`: `verified_played`, `verified_dnp`,
    `pending_missing_unknown`;
  - `scoreStatus`: `authoritative`, `provisional`, `unavailable`,
    `not_applicable`, `pending_missing_unknown`;
  - `outcome` compatibility: verified played rows stay `outcome="played"`
    even when score is unavailable/provisional; documented DNP stays
    `verified_dnp`; ambiguous status/minutes/final-completion evidence stays
    `missing_outcome` (or `missing_final` with no row), never DNP or zero;
    unknown team membership stays `unknown_team_membership`.
- Replaced `classify_history_row`'s collapse of verified played incomplete
  scoring into `missing_outcome` with independent classification:
  - uses the shared `result_evidence` status/appearance/provenance/minutes and
    count evidence; a documented played row with valid positive finite minutes
    and missing/invalid required score fields (`MISSING_REQUIRED_SCORING_EVIDENCE`
    or `INVALID_COUNT_EVIDENCE`) remains `verified_played` with
    `scoreStatus="unavailable"`, `fpts=null`, known minutes/starter retained and
    individually usable verified box fields retained;
  - status/minute contradictions (`INVALID_MINUTES`, missing/zero played
    minutes, nonappearance+positive minutes, contradictory provenance) remain
    `missing_outcome`/`pending_missing_unknown` with null minutes/FPTS;
  - canonical A16a scoring-line errors and invalid counts mark score
    unavailable/box invalid/partial without removing verified participation;
  - `boxScoreStatus` (`complete`/`partial`/`invalid`/`unavailable`/
    `not_applicable`/`pending_unknown`), `verifiedBoxFields`,
    `boxMissingFields`, `boxInvalidFields`, `missingScoringInputs`,
    `invalidScoringInputs`, `requiredScoringInputs`, `scoringVersion`,
    `statusSourceCanonical`, `participationEvidence`, `scoreEvidence` are
    explicit additive fields.
- Verified DNP is `not_applicable` score with null minutes/FPTS; never zero.
  Valid played zero-score rows remain `scoreStatus=authoritative`, `fpts=0.0`.
- Added public helpers `entry_participation_status(entry)`,
  `entry_score_status(entry)`, `entry_sample_counts(entries)`,
  `fpts_per36(fpts_total, minutes_total)` shared by thresholds/model/tests.
- `resolve_history_window`:
  - selects last `N` appearances only by `participationStatus==verified_played`
    and chronological `(date, gameId)`, never by authoritative score;
  - keeps `teamGames` as the exact last `N` verified team-game set with DNP,
    missing final/outcome and unknown membership rows never replaced;
  - adds appearance/team source, `completionState`/`completionBlockKind`/
    `completionEligible`/`completionReason`/`completionMismatch`/
    `finalCoverage`, `sampleCounts`, `evidenceCounts`, attendance/score-cohort
    counts/minutes, `scoreCoverage` (authoritative) and
    `scoreEvidenceCoverage` (any valid score), and `scoringVersion`.
- C09 completion/historical-cutoff integration:
  - added `_completion_state_for_history`, which prefers
    `final_resolution.completion_check_at` when C09 is present (post-merge)
    and otherwise normalizes baseline B02
    `final_coverage.FinalCoverageResolver.resolve` with the same C09 state
    taxonomy;
  - blocks pending/not-yet-observed/missing-player-coverage/stale/incomplete/
    failed/unverified finals and detects coverage/appearance revision, status
    and missing-appearance mismatches (`coverage_appearance_revision_mismatch`,
    `coverage_appearance_status_mismatch`, `coverage_appearance_missing`) via
    exact completion/mismatch provenance; blocked/mismatched rows downgrade to
    `missing_outcome`/`pending_missing_unknown` with null minutes/FPTS (never
    DNP/zero);
  - future-only coverage states (first available after the snapshot cutoff)
    are treated as explicit legacy absence so later final rows/corrections
    never leak into earlier historical snapshots;
  - `service.player_history` annotates selected appearance rows with their
    revision `knownFrom` (from the existing A13a resolver) for exact mismatch
    detection, without mutating stored bodies.

### Shared metric denominators (`thresholds.py`)

- Rewrote `history_statistics` to consume the shared resolved entries/sample
  counts rather than raw positive-minute rows:
  - `appearanceWindow` attendance (`played_appearances`) is verified played
    attendance (`sampleSize`/`playedAppearances`); primary `fpts`
    thresholds/quantiles use only valid authoritative scored appearances
    (`authoritative_scored_appearances`); `provisionalFpts` is a separately
    labelled diagnostic provisional cohort (`provisional_scored_appearances`);
    `combinedFpts` is explicitly non-authoritative (`scored_appearances_combined`);
    `minutes` uses all verified played minutes (`verified_minutes_appearances`)
    including score-unavailable/provisional rows, with
    `minutesByScoreCohort`.
  - `teamGameWindow` preserves `verified_team_games_with_known_outcome` as the
    team-game outcome set (`sampleSize`/`teamGameSampleSize`), with
    attendance/played counts separate; FPTS/minutes threshold rates use only
    valid rows for that metric, and excluded verified DNP / unscorable /
    provisional / missing counts are reported per threshold
    (`verifiedDnpSampleSize`, `excludedVerifiedDnp`, `excludedUnscorable`,
    `excludedProvisional`, `attendanceSampleSize`, `teamGameSampleSize`).
    A verified DNP or missing score is never counted as a zero miss; a DNP-only
    team window reports team-game outcome `sampleSize=1` while FPTS entries
    are `sampleSize=0`, `available=false`, `rate=null`.
- Added `sampleCounts`, `scoreCohorts` (attendance/authoritative/provisional/
  unscorable with matching minutes, FPTS totals, per-36 and quantiles),
  `authoritativeWindow`, enriched `provisionalWindow`, `evidenceCounts`
  (existing counters plus unscorable/scored/minutes/excluded counters), and
  `scoreCoverage`/`scoreEvidenceCoverage`; preserved existing `outcomes` keys,
  restriction/coverage fields and source/scoring-version history. Zero-score
  played games remain valid observations; no observations yield explicit
  nulls/`available=false`/`sampleSize=0`.

### Last-N `model.history` output and partial-box safety (`model.py`)

- Game rows add participation/score/box/evidence/completion fields while
  preserving existing keys; unscoreable verified played rows have
  `played=true`, `outcome="played"`, retained minutes/starter/usable
  `boxScore`, `fpts=null`, explicit `scoreStatus="unavailable"`.
- Summary adds `provisionalFpts`, `combinedFpts`, matching
  `provisionalFptsPer36`/`combinedFptsPer36` and authoritative
  `fpts`/`fptsPer36` using only authoritative scored-cohort minutes;
  `totalMinutes` remains attendance exposure; `sampleCounts`/
  `scoreDenominators`/`scoreCohorts`/flat cohort counts expose attendance,
  minutes sample, authoritative/provisional/unscorable samples and matching
  minutes. Existing `summary.denominators` keys are preserved.
- `boxScoreSampleCounts`, `scoringVersion`, `appearanceSource`, evidence
  counters and provisional summary are explicit.
- Wider weekly/role raw scoring is owned by C15b; as a C15a safety guard,
  `model.history` classifies rows before raw wider scoring, never calls raw
  scoring on partial/unscoreable boxes (missing `fgm` no longer raises
  `KeyError`), and excludes them with explicit
  `weeklyHighs.scoreEvidenceGaps`/`roleComparison.scoreEvidenceGaps`/
  `widerHistoryFeatures.scoreEvidenceGaps` annotations. No zero fill.
- Documents updated (`README.md`, `usage.md`, `openapi.json` history response
  description) with missing participation/score/denominator definitions.
- **Schema:** no new database tables/columns/migrations; API changes are
  additive JSON fields. **No scoring/default/constraint changes.**

### Changed files (baseline-relative patch scope, 10 files)

| File | SHA-256 (track) | Change |
| --- | --- | --- |
| `fantasy_projections/history_window.py` | `25ff28dd70d3dc4304addf1d02a8f79e40924e90435db334a4398aa3d389402f` | Independent participation/score/box classification, C09 completion adapter/as-of gating, selection/sample counts/evidence counters |
| `fantasy_projections/thresholds.py` | `68ac805e150a41e94b23bef116c69d435bb3700657ceaa135ac8f3acc68bb0a9` | Shared selected identity/sample counts; authoritative/provisional/combined FPTS and verified minutes thresholds; DNP/missing excluded not zero; no-observation nulls |
| `fantasy_projections/model.py` | `fe964f1be9e7df00bace2073440447a68c1e7771f998dd08b84e7baf5c4e72a0` | Last-N game rows/summary cohorts and matching per36 minutes; partial-box wider raw-score guard with explicit gaps |
| `fantasy_projections/service.py` | `14bb8a0c2434cad58200576dd5776ea1afa12155aa1ba5a5864419fd2fe30e6c` | Annotate selected appearance rows with as-of revision `knownFrom` for C09 mismatch evidence |
| `fantasy_projections/openapi.json` | `bdf72a2e3f83b4be090910657c12c1bcac2b7842400533f2795a2a56a52e8b2a` | Additive history response description for participation/score/denominator semantics |
| `fantasy_projections/test_history_window.py` | `6a1f753c469a488989c2a6234b32062810acca3cabca6b878b79dfa93be5f2b5` | Updated real/synthetic denominator assertions for authoritative/provisional/DNP-excluded semantics |
| `fantasy_projections/test_thresholds.py` | `3be1de167bdb8d59fb42bbce879fda4d8b0ce1314a0a5d6c77e76516114c44d6` | Updated denominator/DNP-excluded assertions |
| `fantasy_projections/test_c15a_history_participation.py` | `ae9a43874b36ca57dc6664a31925faab4d65e7d3aafa84843ced2fc8e8a763e4` | New 11-test C15a acceptance suite (probes, edges, as-of, pending/C09 handshake, trade/single-game/no-schedule, HTTP/CLI) |
| `README.md` | `d939cf8a55de65b4f1f69d4186e8e45693bba1c1b6f5305af27a86abdf7e86c3` | History participation/score/denominator documentation |
| `usage.md` | `a6e4b69d33dfb6b44e356be88e240323a64e8f40f39c454d15f98ae626bfd5f5` | API usage definitions for missing participation/score/cohorts/denominators |

## 2. Defect reproduction (before) and fixed behavior (after)

Commands used a pinned venv and synthetic temp DBs under `/tmp/opencode`; no
main/baseline DB writes. Baseline/fixed probe scripts are in `/tmp/opencode`
(cleaned after verification).

### Before — baseline track

`/home/aether/.../fantasy_projections/.venv/bin/python /tmp/opencode/c15a-repro-baseline.py`:

- **Probe 1** (`{'pts':1,'tf':-.5}`, `g1` valid, `g2` 32.5 min verified played
  missing required `tf`; request lastN=2 appearances): selected only `["g1"]`;
  `g2` classified `outcome="missing_outcome"`, `played=false`, `minutes=null`,
  `fpts=null`; appearance `sampleSize=1`, `totalMinutes=32.5`,
  `fptsPer36=26.03`; threshold appearance FPTS and minutes sample sizes both
  `1` (the second actual appearance was lost completely).
- **Probe 3** (verified status played, positive 32.5 minutes, missing `fgm`):
  both `service.player_history` and `model.history` raised
  `KeyError('fgm')` in the early raw weekly scoring path before canonical
  history classification.
- **Probe 2** (two authoritative 24-point rows + coherent 40-point
  `disciplineVerified=false` row under `{'pts':1,'tf':-.5,'ff':-1}`):
  per-game row `g2` was labelled `provisional_summary_only`/`fptsSource=provisional`,
  while raw `weeklyHighs` reported unlabelled high/median `38.5` with 3
  qualifying games (C15b owns wider week-high semantics).

### After — C15a track

`/home/aether/.../.venv/bin/python /tmp/opencode/c15a-repro.py` (fixed):

- **Probe 1:** `service.player_history` selected `["g2","g1"]`
  (chronological `["g1","g2"]`), both `outcome="played"`; `g2`
  `participationStatus="verified_played"`, `scoreStatus="unavailable"`,
  `minutes=32.5`, `fpts=null`, box `pts=24`, `ast=7` retained;
  `g1 authoritative fpts=23.5`. Summary: `appearances=2`,
  `totalMinutes=65.0`, `minutesSampleSize=2`,
  `authoritativeScoreSampleSize=1`, `unscorableAppearanceCount=1`,
  `scoredSampleSize=1`, `fptsPer36=26.03` (23.5 * 36 / 32.5 eligible minutes),
  `scoredMinutes=32.5`, `unscorableMinutes=32.5`;
  `scoreDenominators` attendance 2 / authoritative 1 / unscorable 1.
  Threshold `appearanceWindow.sampleSize=2`, FPTS threshold `sampleSize=1`
  (attendance/unscorable reported per entry), minutes threshold
  `sampleSize=2` (`32.5 >= 30` hits 2); `teamGameWindow` window/known outcomes
  2, attendance 2, authoritative 1, unscorable 1, FPTS sample 1, minutes
  sample 2. Direct `history_window.resolve_history_window`,
  `thresholds.history_statistics` and `model.history` returned the same
  selected IDs and sample counts.
- **Probe 3:** no exception; row retained as verified played with
  `minutes=32.5`, `scoreStatus="unavailable"`, `fpts=null`, `boxScore["pts"]=24`,
  `boxScore["fgm"]=null`, `boxScoreStatus="partial"`,
  `missingScoringInputs=["fgm"]`; summary attendance 1/authoritative score 0/
  unscorable 1/fptsPer36 null; threshold FPTS `sampleSize=0`/`available=false`/
  `rate=null`, minutes `sampleSize=1`/hit 1; wider weekly/role gaps record
  `unscorablePlayedExcluded=1`, `unscorableGameIds=["g1"]`; JSON finite
  (`allow_nan=False`).
- **Probe 2:** per-game `g2` remains labelled `provisional` with
  `authoritativeFpts=null`, `provisionalFpts=38.5`; thresholds separate
  authoritative `fpts` (2 observations, sampleSize 2), diagnostic
  `provisionalFpts` (sampleSize 1, g2 only), and `minutes` (sampleSize 3);
  summary reports authoritative `fpts` (22.5 median), provisional `provisionalFpts`
  (38.5), and matching per36/exposures separately. Wider `weeklyHighs` remains
  under C15b ownership (temporary C15a raw-path guard only), explicitly noted
  in shared contract/consumer handoff.
- Synthetic edges in `test_c15a_history_participation` verify invalid
  negative/NaN minutes stay unknown/missing_outcome (no zero, no DNP),
  documented DNP is excluded from FPTS/minutes denominators and reported
  separately, zero-score played game is valid `0.0` authoritative, later
  correction is withheld from earlier `asOf` snapshot while visible in later
  snapshot, no-schedule fallback/coverage gaps are explicit, trade/single-game
  exact identities, pending partial coverage/C09 stale/revision-mismatch gating,
  and service/HTTP/CLI last-N/teamGames/threshold agreement.

## 3. Verification (exact commands and results)

Environment: pinned
`/home/aether/Documents/fantasy/fantasy-projections/fantasy_projections/.venv/bin/python`,
threads env=2 (`OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2
MKL_NUM_THREADS=2 NUMEXPR_NUM_THREADS=2`), `PYTHONDONTWRITEBYTECODE=1`;
scratch under `/tmp/opencode/c15a-*` (cleaned after verification).

- **Static checks:** `python -m py_compile fantasy_projections/history_window.py
  fantasy_projections/thresholds.py fantasy_projections/model.py
  fantasy_projections/service.py fantasy_projections/test_c15a_history_participation.py
  fantasy_projections/test_history_window.py fantasy_projections/test_thresholds.py`
  → `PY_COMPILE_OK`; `python -m json.tool fantasy_projections/openapi.json`
  → `OPENAPI_JSON_OK`.
- **New C15a acceptance suite:**
  `python -m unittest fantasy_projections.test_c15a_history_participation`
  → **Ran 11 tests in 0.760s — OK** (`EXIT:0`).
- **Targeted regression run (post-fix):**
  ```sh
  FANTASY_PROJECTIONS_BASELINE_DB=<baseline DB> \
    OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2 NUMEXPR_NUM_THREADS=2 \
    PYTHONDONTWRITEBYTECODE=1 TMPDIR=/tmp/opencode/c15a-tmp PYTHONPATH=$PWD \
    .../.venv/bin/python -m unittest \
    fantasy_projections.test_history_window \
    fantasy_projections.test_thresholds \
    fantasy_projections.test_c15a_history_participation \
    fantasy_projections.test_final_coverage \
    fantasy_projections.test_finalization_asof \
    fantasy_projections.test_grading_consumers
  ```
  → **Ran 93 tests in 112.077s — OK** (`EXIT:0`, 0 failures/errors).
- **Additional consumer/regression checks:** `test_final_coverage
  test_finalization_asof test_result_evidence test_ml_scoring_line` → **Ran 83
  tests in 2.489s — OK (skipped=1)**; `test_projections.WeeklyPlayerOutputsTest
  test_projections.ProjectionTest test_form.Task6ServiceHistoryTest` → **Ran 35
  tests in 0.399s — OK**; `test_ml_replay_runner` → **Ran 11 tests in 9.193s —
  OK** (after making the isolated track's read-only `implementation/` copy
  writable for its copytree fixtures; baseline untouched).
- **Full suite (final code, pinned venv):**
  ```sh
  FANTASY_PROJECTIONS_BASELINE_DB=<baseline DB> \
    OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2 NUMEXPR_NUM_THREADS=2 \
    PYTHONDONTWRITEBYTECODE=1 TMPDIR=/tmp/opencode/c15a-tmp PYTHONPATH=$PWD \
    .../.venv/bin/python -m unittest \
    $(ls fantasy_projections/test_*.py | sed 's#/#.#g; s#\.py$##')
  ```
  → **Ran 1170 tests in 653.967s — OK (skipped=5)** (`EXIT:0`, 0 failures/errors).
  The 5 skips are pre-existing optional/retained-fixture skips. Includes
  `test_c15a_history_participation` and all existing history/threshold/
  grading-consumer/ML/HTTP/CLI modules. (An earlier full run had only
  `test_ml_replay_runner` read-only fixturedir permission errors because the
  frozen track `implementation/` copy lacked owner write; reran after making
  the track copy writable, no source change, 11/11 OK and full suite clean.)
- **Baseline DB unchanged:** `sha256sum` before/after
  `fantasy_projections-baseline-goal-corrective-c-20261223-180348/data/player-projections.sqlite3`
  `= 0b3f8b7a8205bc03312904da81fcfafc675606450a8d447ca5ff39330f621987`;
  main raw DB `= a5f342656247c9b13bef61624edf07a6d06453a551af69b5c4ab7b5f8128418e`;
  plan `= 4be4d68565b7d3b95990f45347c1b4dd916f9d2cb600454d2fe325997d0c9ac8`.
  Probe DBs were private `/tmp/opencode/c15a-*` copies/synthetic temp DBs and
  were deleted; no main/baseline/shared-existing/plan writes.
- **Patch dry-run:**
  `cd <baseline> && patch --dry-run -p1 <
  <track>/implementation/goal-corrective-c15a-patch-20261224-075007.diff`
  → all 10 files checked cleanly, `rc=0`; baseline mtime unchanged.

## 4. Shared fixtures, manifest and hashes

Shared paths written (unique C15a only):

| Path (relative to shared root) | SHA-256 | Bytes |
| --- | --- | --- |
| `contract/c15a-history-participation-contract.json` | `9d94f3b5765124409a58d755b165ce744653336ccf3a4b8a003556dd85fe0475` | 15758 |
| `contract/c15a-history-participation-contract.md` | `9a3a48c0e546112a8fddd34496205e6483c1fe0dfbc81edf10157b8fa9a9817f` | 18253 |
| `fixtures/c15a/README.md` | `96495ff43408bc0a5c1865c0d0630a926755e8792ab6839ab6eea66b192d612a` | 2081 |
| `fixtures/c15a/c15a_contract_fixture.json` | `9d94f3b5765124409a58d755b165ce744653336ccf3a4b8a003556dd85fe0475` | 15758 |
| `fixtures/c15a/c15a_audit_repro_fixture.json` | `e54204e07c410b42439c10edbe9395c188758af6eadb1edeb1f1308f492727aa` | 396826 |
| `fixtures/c15a/c15a_fixture_probe.py` | `0231f1add6266673b5d5640c70a042c624bb1c137a6de28303d82f9513a8a2c0` | 29213 |

- **Manifest:**
  `manifest/c15a-history-participation-manifest-20261224-074559.json`
  (SHA-256 `18616ebdfba6e6bc1a1c713718442788e5f7173041da605e953c8f4d07a71d9a`,
  sidecar `.sha256` verified `OK`).
- **Fixture regeneration:**
  `PYTHONPATH=<track> .../.venv/bin/python fixtures/c15a/c15a_fixture_probe.py
  --output fixtures/c15a/c15a_audit_repro_fixture.json` → wrote `396826` bytes;
  fixture contains `baselineReproductionBefore` plus fixed synthetic probe 1/2/3
  and edge outputs (invalid minutes, DNP-only, zero score, as-of correction,
  no schedule, single-game, trade, C09 completion stale/mismatch handshake,
  no-team fallback). All synthetic/contract-only; `realEvidence=false`.

## 5. Limitations, blockers and consumer handoff

### Limitations / missing real evidence

- **No genuine final-coverage evidence for this fix.** Main DB still has no
  real final coverage rows refreshed for C15a; completion/pending/mismatch
  behavior is proven only with synthetic B02/C09 contract fixtures and an
  injected `completion_check_at` handshake. Real final coverage/refresh remains
  required before any real predictive/release claim.
- **Legacy main rows** have unverified required discipline/legacy blank
  completion metadata; C15a preserves explicit `provisional`/`unavailable`/
  `legacy` labels and does not substitute zero-discipline scores or fabricate
  completion. Genuine real-data histories still need an authorized normal
  refresh/backfill for real docs.
- **C15a wider guard is not C15b.** `model.history`'s raw weekly/role paths
  exclude unscoreable/non-participation rows with `scoreEvidenceGaps` so a
  partial box cannot crash/zero-fill, but C15b still owns evidence-aware wider
  weekly/role aggregation, provisional high/complete-week semantics, restriction
  and role window logic. In particular probe 2's raw `weeklyHighs` provisional
  issue remains for C15b (C15a's per-game/cohort/threshold separation is
  complete).
- **C09/C17/C18 integration:** C09's actual `completion_check_at` is absent
  from the frozen baseline; the track consumes it conditionally when merged and
  falls back to B02 resolver in the meantime. C17 role/restriction as-of
  revisions and C18 forecast donor validation are separate assignments; no
  C17/C18 files were edited.
- No real-data refresh, no model fitting, no candidate activation, no UI
  changes.

### Handoff to consumers / integration

- **C15b:** shared contract
  `contract/c15a-history-participation-contract.md` §Consumer handoff and
  fixture `fixtures/c15a/c15a_audit_repro_fixture.json` (`probe2ProvisionalDiscipline`
  plus cohort/threshold outputs). Use
  `history_window.classify_history_row` over the wider cutoff pool (not just
  last N), `entry_participation_status`/`entry_score_status`/
  `entry_sample_counts` for attendance/minutes/per-stat samples and separate
  authoritative/provisional/combined score cohorts, resolved `_entries` for
  shared selected IDs and verified schedule coverage, replace the temporary
  `scoreEvidenceGaps` guard with evidence-aware weekly/role summaries,
  complete-week/provisional-high labels, C17 restrictions and true denominators.
  Reconcile `model.py` `history()` hunk by function with C15b's wider weekly/
  role rewrite; preserve C15a fields/semantics.
- **C09:** `history_window._completion_state_for_history` prefers
  `final_resolution.completion_check_at`; blocked/pending/unavailable/mismatched
  rows stay `missing_outcome`/`pending_missing_unknown` with null minutes/FPTS
  and exact completion/mismatch provenance; future-only coverage rows are
  ignored for earlier snapshots. Reconcile `history_window.py` helper/C09
  `final_resolution.py` (no overlapping file edits from C09, only consumer
  call). `service.py` annotation hunk coordinates with C09/C17 `player_history`
  edits.
- **C17:** `service.player_history`/`history_window` accept as-of verified
  role/restriction events; later corrections must not alter earlier
  participation/minutes/stat samples. C15b consumes same C17 event revisions for
  weekly/role restrictions.
- **C18:** use C15a evidence fields so unscoreable/provisional/DNP/pending/
  missing history rows are never complete forecast donor inputs or zero-filled;
  C18 forecast donor validation remains independent.
- **Integration note:** baseline-relative patch includes additive openapi/
  README/usage edits; C09 also touches openapi/README/usage in different
  sections; coordinator should reconcile by section/function, not whole-file
  replacement. No shared schema/migration conflict. All C15a durable artifacts
  are in shared paths above and track `implementation/` report/patch; temporary
  probes/logs under `/tmp/opencode/c15a-*` are cleaned after verification.
