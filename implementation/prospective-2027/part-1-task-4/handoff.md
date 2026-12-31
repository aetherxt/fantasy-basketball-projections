# Part I.4 handoff — prospective H24 grader, scorecard and frozen protocol

Task: `plan/tasks.md` Part I.4 "Build the grader and freeze the protocol"
(shared task board `task-5`). Owner: `i4-grader`. Baseline commit: `30e2a02`
("Add prospective-2027 shared contract, fixtures and evaluation runner
(Checkpoint 0)"). Work is uncommitted by instruction (lead commits at
milestones).

Status: **implementation complete; protocol frozen; first real pair captured
and graded** (23:00Z slot, game `0022600482`, 48 cases / 96 rows, publication
`2026-12-30T23:01:03Z`; final grade `grade-d0dd6f6d3bf03bd3`; pre-final
`pending_no_verified_played_outcomes`). No main database, shared contract
module, i3 file or shared plan document was edited. Three grader-only
post-freeze patches are logged in [post-freeze-patch.md](post-freeze-patch.md);
the frozen protocol bytes and capture store were not modified.

## Deliverables

| Deliverable | Path |
| --- | --- |
| Frozen protocol representation + validator + freeze lifecycle | `model/prospective_protocol.py` |
| Grader, DB label ingestion, CLI (`ingest-labels` / `grade` / `freeze` / `show` / `show-labels`) | `model/pretip_grade.py` |
| Regression tests (26 tests) | `tests/test_pretip_grade.py`; symlink `model/test_pretip_grade.py` |
| Versioned grading fixture (store + universe + capture manifest + separate final labels + cohorts + episode + expected denominators + builder) | `model/fixtures/prospective-2027/grading/` |
| Frozen protocol artifacts | `implementation/prospective-2027/protocol/` |
| Grade evidence (dry-run, labels, revision-keyed grades) | `data/eval/prospective-2027/grading/` |
| Handoff / runbook / commands / hashes / first-pair evidence | `implementation/prospective-2027/part-1-task-4/` |
| Report | `implementation/part-1-task-4-pretip-grader-and-frozen-h24-protocol-<UTC>.md` |

## Frozen protocol (authoritative artifact)

- File: `implementation/prospective-2027/protocol/protocol.json`
  (27,642 bytes; `protocol.sha256`, `manifest.json`, `manifest.sha256`).
- **SHA-256: `41e92e5db1c17bbb05c3927880f9fcfb03ddf5005304593e969b6802645110cf`**
- `protocol.id="prospective-workload-2027"`, `version=1`, `part="I.4"`,
  `status="frozen"`, **`frozenAtUtc="2026-12-30T22:06:57Z"`**.
- `rulesSha256="11f4fd7f5f4f8c8374b45d609a762bd4bec89c078add5da8a4db2ad7772265c5"`
  (stable across v1/v2; rules never changed after the first freeze).
- `freeze.firstEligiblePublicationUtc=null`, `captureStoreAtFreeze.present=false`
  (capture root absent at freeze). The first eligible publication (the 23:00Z
  slot for game `0022600482`) follows `frozenAtUtc`; the grader cross-checks
  the frozen protocol SHA in the store/capture manifests and the report
  verifies `frozenAtUtc < earliest H24 actualIssueUtc`.
- Lifecycle: `protocol.draft.json` (rules only, status draft, sha
  `4628d7ef777138d37c25a19b66c35453f9a5854baed52ce0af8fb4e00617efb0`) was
  dry-run graded; `protocol.v1-superseded-20261230T215652Z.json`
  (`f045959a…`, frozen 21:56:52Z) was superseded **before any publication**
  by a grader fix (pre-final comparator state, see below) and re-frozen at
  22:06:57Z; only the v2 file is embedded by capture. Both are retained.
- Dry-run verification pinned in `freeze.dryRun`: fixture dry-run grade
  `gradeKey=grade-a3c8aefbf67eb588`, content SHA-256
  `64f222cc1b7c61524741f9a0bcc70141ea7f8ae6b0af37227ae9f3b1728b473b`,
  tests `model.test_pretip_grade` 26 tests OK (0.314 s), fixture hashes.
- `artifacts` pin hashes of `model/pretip_grade.py`,
  `model/prospective_protocol.py`, `tests/test_pretip_grade.py` (source),
  the shared contract/evaluation/resolver modules
  (`prospective_contract`, `prospective_eval`, `episode_grade`,
  `scoring_line`, `result_evidence`, `grading_evidence`), and every grading
  fixture file. `source-and-artifact-hashes.txt` records the full list.
  **Do not edit those files after the freeze without recording a deviation**;
  any future rule change requires a new protocol version and manifest.

## Filtering and scoring decisions (all frozen in `protocol.json`)

- **H24 primary rule**: for an origin-known tipoff `T` the H24 slot is
  `T - 24 h`. A case is H24-eligible when `slotName=="H24"`,
  `|scheduledOriginUtc - (T-24h)| <= 30 min` (common input origin) and every
  primary arm's actual publication (`actualIssueUtc`) is within 30 min of the
  slot, before the origin-known tipoff and before the final tipoff
  (`lateIssuance=true` or publication >= final tipoff ⇒
  `excluded_late_issuance`).
- **Latest common eligible origin**: within one `playerGameKey`, candidate
  origins are H24 origin slots where every primary arm has a structurally
  eligible record (result-bearing or explicit abstention/error); the latest
  `scheduledOriginUtc` is selected; within it each arm uses its latest eligible
  revision (`actualIssueUtc`, then `forecastRevision`, then content hash).
  Earlier origins are reported as superseded. With no common origin, the latest
  origin with any eligible record is selected and absent arms are `missing`.
- **Primary eligible cohort** = full eligible H24 cohort (one row per distinct
  `playerGameKey` in the origin-known universe, regular season 2027, first
  eligible slot `2026-12-30T20:00:00Z` .. `stopDate 2027-04-11`) minus
  cohort-level exclusions: `excluded_revised_game_identity` (schedule identity
  revised, final tipoff differs from origin-known tipoff by > 30 min, or final
  target date differs) and `excluded_unverified_tipoff` (resolved/whole label
  whose tipoff is unverified). Record-level exclusions (late issuance,
  publication outside ±30 min, non-H24 slot, scoring mismatch) leave the case
  in the primary cohort and appear as `excluded` coverage for that arm.
  H3/H48 secondary windows and non-regular-season games are outside the cohort
  and reported separately.
- **Coverage** (full eligible cohort and primary eligible cohort separately):
  per arm `issued / fallback / official_zero / diagnostic / abstained / error /
  missing / excluded`, absence reasons, fallback reasons, release-eligible
  counts, outcome states (`verified_played / verified_dnp / pending / missing /
  unverified`), and categories by outcome state. Verified DNP is never
  zero-filled; pending/missing/unverified never enter accuracy.
- **Matched performance**: common eligible pairs = primary cohort,
  `verified_played` outcome, both arms structurally eligible and usable
  (`issued` or `fallback`, non-diagnostic). Official zeros are policy results:
  reported in coverage and in `counterfactualOfficialZeroPolicy` (policy miss
  on verified played + mean actual FPTS), excluded from conditional accuracy.
  Diagnostic arms / diagnostic records never enter primary matched performance.
  Metrics use the Task 2 formulas: FPTS CRPS, median MAE, 50/80 coverage and
  widths, strict Brier at `(10.6, 16.5, 19.95, 22.35)` with strict
  `FPTS > threshold`; minutes median MAE and coverage/widths; case weights 1.0
  per distinct verified played outcome.
- **Uncertainty**: paired week-block bootstrap over ISO weeks of target date,
  2,000 replicates, seed `20261220` (via `prospective_eval.paired_bootstrap`);
  plus a **true player-id cluster bootstrap** (same seed/replicates) as a
  sensitivity check (`matched.playerClusterSensitivity`). The shared
  `evaluate_forecasts` contrast's own `playerCluster` groups by
  `playerGameKey` (outcome grain); the scorecard's `playerClusterSensitivity`
  groups by distinct player id and is the reported sensitivity.
- **Gates** (predeclared; never activation, `activationAllowed=false`,
  reviewer owns release): headline minimum 500 distinct verified played
  outcomes over 8 ISO weeks in release-eligible matched pairs; FPTS CRPS
  relative improvement ≥ 1.0% **and** paired 95% week-block upper bound < 0;
  mean strict Brier deterioration ≤ +0.001; minutes median MAE relative
  deterioration ≤ 0.5%; 50/80 coverage error vs nominal no more than 2 pp worse
  than baseline for FPTS and minutes; usable/covered coverage ≥ 90% overall
  (covered = issued+fallback+official_zero; usable = issued+fallback reported
  separately) and candidate usable coverage ≥ baseline's in each focal cohort
  meeting its predeclared minimum; episode endpoint descriptive-only;
  comparator/provenance valid. `releaseConclusion` values:
  `invalid_comparator`, `pending_no_verified_played_outcomes`,
  `pending_no_release_eligible_pairs`, `pending_headline_minimum`,
  `candidate_fails_gates`, `inconclusive`,
  `candidate_passes_gates_reviewer_decision` (still only a reviewer input;
  `activationAllowed=false` always).
- **Release-eligible provenance**: `provenance.kind=="serving"`,
  `diagnostic=false`, and calibration provenance. Baseline comparator needs a
  production-equivalent classification (`verified_production_reference` or
  `historically_reconstructable_reference`, `diagnosticOnly` false; per
  `replay_origin.classify_released_configuration`). Candidate may be a declared
  uncalibrated pinned artifact (`applied=false` + reason) or production-
  equivalent. Fixture / `retrospective_diagnostic` / uncalibrated-diagnostic
  comparators are invalid for release; `diagnosticComparators` reports all
  non-protocol arms and never qualifies release.
- **Focal cohorts / strata** (origin-known evidence only; bio first-season
  evidence from Task 2 archived bios): `debut` (zero prior verified played
  appearances and bio `trueRookie`), `firstAppearances` (true rookie, 1–4 prior
  played appearances), `injuryReturn` (>= 3 prior played appearances, previous
  team game verified DNP known at origin, first game back), `roleExpansion` /
  `roleContraction` (Task 2 `online_cohorts` role triggers, `roleChange`,
  forecast index 1–5), `sustainedExpansion` / `sustainedContraction` (H24
  targets of episodes whose I.2 follow-up label is `sustained`),
  `stableRole`, `debutOrNoPriorPlayed`, and descriptive controls
  (`oneGameSpike`, `hotShootingTrigger`, `overtimeTrigger`; teammate absence
  control not derivable from the current snapshot → reported as absent).
  Focal minima: `injuryReturn`, `sustainedExpansion`, `sustainedContraction`
  50 outcomes / 4 ISO weeks (inferential); `debut`, `firstAppearances` 20
  outcomes / 2 ISO weeks (descriptive only in a single-season study; the
  original 2-rookie-season requirement cannot be met). Everything below its
  minimum is descriptive; small cohorts never gate.
- **Episode rule**: separately frozen from Part I.2 and executed through the
  real `model.episode_grade.grade_episode_endpoint` (no stub remains in the
  executable path): `EpisodePolicy(horizon_mode="first_targets", max_targets=5,
  trigger_known_rule="timestamp", +3.0/+2.0 forecast trigger, +4.0/+2.0
  realized cutoff, +2.0/+2.0 early movement, +4.0/×1.15/+2.0 sustained,
  followup_window=5, min_followup_observed=3, authoritative-only False,
  fpts_sustain_min_delta=None)`. Targets are the primary H24 cases
  (`isH24=true`, origin = `scheduledOriginUtc`, timestamp rule with
  `triggerKnownAt` = verified trigger final `knownFrom`); forecasts use
  `{usable, minutesMedian, meanOpportunity}` derived from eligible
  issued/fallback draws. Episodes are origin-known role-trigger events plus
  controls; a trigger is eligible only when the player's next team game after
  the trigger is a captured H24 target (so the first five eligible H24 targets
  are the captured targets, not uncaptured earlier games). Role episodes with
  triggers earlier than the study start are therefore excluded rather than
  mis-mapped onto later targets. Endpoint is secondary/descriptive; decision
  rule carries forward I.2's recommendation (original 25% case-level
  false-breakout gate failed for all arms; no candidate earned a prospective
  test; serving unchanged).
- **Label ingestion**: as-of snapshot of verified DB evidence into a separate
  canonical final-label package: `final_player_coverage(_revisions)`,
  `final_game_coverage(_revisions)`, `appearances` /
  `appearance_revisions`, `schedule_revisions` payload; classified through
  `model.result_evidence.classify_result` (A17a) with exact canonical
  `boxScore` validation and exact league rescoring
  (`scoring_line.validate_scoring_line` + `model.score`). One label per
  `playerGameKey`; corrected final = new evidence/revision content → new
  `revisionId` → new package (`labelRevisionKey`) → new revision-keyed grade
  directory; original forecasts and earlier grade manifests are preserved.
  `scheduleIdentity` is derived from schedule flags
  (`rescheduled/postponed/cancelled/replacesGameId`) and tipoff differences;
  `tipoffStatus` distinguishes final-verified / scheduled-origin-known /
  unverified. Label packages include case players' other 2027 regular-season
  player-games so episode follow-up labels and trigger `knownFrom` are
  available. Label ingestion is read-only on the DB (`mode=ro`,
  `query_only=ON`).
- **Idempotency**: `gradeKey = hash(protocol rules + protocol status/sha +
  store manifest/records + universe + capture manifest + labels content +
  cohorts + episodes)`; content hash excludes `generatedAtUtc`; a repeated
  grade for the same inputs/revised label package returns `replayed=true` and
  leaves the stored scorecard/manifest bytes unchanged. Corrected labels give
  a new `gradeKey` and a new grade directory; the old one stays.
- **Leakage**: `check_no_label_leakage` rejects/flags forecast records that
  embed label revision ids or final evidence ids (schedule evidence is
  allowed) or carry final/label fields (`finalEvidenceIds`, `outcomeState`,
  `actualFpts`, `actualMinutes`, `finalRevision`, `labelRevisionId`,
  `boxScore`). `--fixtures`/`--fixture` dry-runs are labelled
  `evidenceKind="dry_run_draft_protocol"`; never release evidence.
- **Pre-final state**: when no verified played outcome has been resolved yet
  (first-pair pre-finals), comparator validity is `null`
  (`no_verified_played_outcomes_yet`) and `releaseConclusion` is
  `pending_no_verified_played_outcomes` — never `invalid_comparator`. This was
  found in the frozen-path rehearsal and fixed before the v2 freeze.

## Verification commands and results

```sh
# protocol build / validate (draft = rules only; frozen artifact validates too)
PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 model/.venv/bin/python -m model.prospective_protocol validate \
  --protocol implementation/prospective-2027/protocol/protocol.json
# -> status frozen, sha256 41e92e5d…, rulesSha256 11f4fd7f…, valid true

# regression tests (26 tests, 0.31s)
PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 model/.venv/bin/python -m unittest model.test_pretip_grade
# -> Ran 26 tests in 0.314s - OK  (tests-output.txt)

# dry-run grade on the versioned grading fixture with the draft rules
PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 model/.venv/bin/python -m model.pretip_grade grade \
  --fixture model/fixtures/prospective-2027/grading \
  --protocol implementation/prospective-2027/protocol/protocol.draft.json \
  --out-root data/eval/prospective-2027/grading/dry-run
# -> fullEligible 8, primaryEligible 7, matchedPairs 1, releaseEligiblePairs 0,
#    releaseConclusion invalid_comparator (fixture provenance), episodeStatus ok

# frozen-path rehearsal: synthetic store + real DB labels/cohorts/episodes
# (see frozen-path-rehearsal.txt; labelled rehearsal, not evidence)
# -> 10/10 pending FEC, baseline 9 fallback + 1 abstained, candidate 10 issued,
#    conclusion pending_no_verified_played_outcomes, protocolCheck consistent,
#    episodes ok (6 episodes / 12 alerts), grade wall 0.6 s

# freeze (already executed; reproducible when protocol draft + dry-run manifest exist)
PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 model/.venv/bin/python -m model.pretip_grade freeze \
  --protocol implementation/prospective-2027/protocol/protocol.draft.json \
  --dry-run-manifest data/eval/prospective-2027/grading/dry-run/grades/grade-a3c8aefbf67eb588/grade-manifest.json \
  --capture-store data/eval/prospective-2027/capture/store \
  --fixture model/fixtures/prospective-2027/grading \
  --out implementation/prospective-2027/protocol \
  --test-result "model.test_pretip_grade: Ran 26 tests in 0.314s - OK" \
  --tests-command "PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 model/.venv/bin/python -m unittest model.test_pretip_grade"
```

Real first-pair and post-final regrade commands are in
`runbook-addendum.md` / `commands.md`.

## Fixture denominators (independently counted, from i3's capture fixture)

8 full-eligible cases / 8 distinct outcomes; 7 primary eligible (revised
identity `900007` excluded); 1 cohort-level exclusion; 1 official zero on a
verified DNP (both arms); 1 fallback pair (baseline fallback + candidate
issued, outcome pending); 1 pending label; 1 missing final; 1 late-issuance
pair (`900006`, both arms `excluded`); 1 baseline abstention on a debut with
candidate-only forecast (`900003`); 1 candidate missing forecast (`900008`);
1 baseline issued (candidate missing) verified played. Coverage full/primary,
matched pairs = 1 (`900001` only), candidate-only debut in candidate
standalone (2 cases) but not baseline's (2 cases: `900001`, `900008`),
official-zero policy table (1 DNP, 0 played), episode endpoint ok (1 role
episode, 2 alerts), `sustainedExpansion` populated from follow-up labels.
`expected.json` records the counts; `FixtureGradeTests` asserts them.

## First pair result (23:00Z slot, game `0022600482`, origin 2026-12-30T23:00:00Z)

Captured by i3-capture at `actualIssueUtc=2026-12-30T23:01:03Z` (both arms;
within [23:00, 23:30], before tipoff `2026-12-31T23:00:00Z`; 96 records = 48
baseline + 48 candidate; `serving`, non-diagnostic, 0 late, 0 official zero,
0 missing, 0 error; baseline 47 fallback `DISCIPLINE_PARTIALLY_VERIFIED` +
1 abstained `abstained_no_personal_history` (`1627732`), candidate 48 issued;
schedule revision `sched-2026-310cc487147829e0`; consumed cutoff
`2026-12-30T14:16:42Z`; baseline fit cutoff `2026-12-30T00:00:00Z`, candidate
`2026-12-09T12:00:00Z`). Frozen protocol embedded and matched: sha
`41e92e5d…`, `frozenAtUtc=2026-12-30T22:06:57Z` < earliest publication
(`freeze-ordering.json`). Store/DB unchanged by grading: manifest file
`3eff6ebd…` (canonical `26d7caff…`), records `5ec4d121…`, universe
`0fb1cb67…`, capture manifest `ede0cc5a…`, DB `ce5e85d2…`.

**Final grade** (`first-pair/`, `first-pair-summary.json`):
`gradeKey=grade-d0dd6f6d3bf03bd3`, content SHA-256
`9c02dd89e11f9b76d2073e4e0b53cdb877a2114abf707431ed362104141e9945`,
label package `lbl-53f1c103da8754a4` (`labelsSha256 3d77bdce…`, 867 labels:
48 pending targets + 819 follow-up player-games), grader source
`5a38873b…`.

- Cohort: full eligible = primary eligible = **48 distinct outcomes** (1 ISO
  week, `2026-W53`, 1 game); outcome states `pending 48`, others 0; excluded
  from primary 0, outside cohort 0, secondary windows 0. All 48 selected at
  `H24@2026-12-30T23:00:00Z`, no superseded origins, 96 records, 0 ineligible
  records.
- Coverage (full = primary): baseline `fallback 47`, `abstained 1`, others 0
  → usable/covered rate **47/48 = 97.92%**; candidate `issued 48` →
  **48/48 = 100%**; absence reason baseline
  `abstained_no_personal_history: 1`; fallback reason
  `DISCIPLINE_PARTIALLY_VERIFIED: 47`. All selected records release-eligible
  (serving provenance, baseline calibration `historically_reconstructable_reference`
  production-equivalent, candidate declared uncalibrated pinned artifact).
- Matched performance: **0 pairs / 0 release pairs** (no verified played
  outcome yet; official-zero policy table empty since 0 official zeros).
  Standalone 0 per arm.
- Gates: `comparator.valid=null` (`no_verified_played_outcomes_yet`; candidate
  reasons `no_candidate_usable_forecasts_on_verified_played_cases`), conclusion
  **`pending_no_verified_played_outcomes`**, `releaseEligible=false`,
  `activationAllowed=false`; `usableCoverageOverall: pass` (candidate covered
  rate 1.0 ≥ 0.90); focal cohorts inconclusive (below minima); CRPS/Brier/
  minutes/coverage/sample-minimum/valid-comparator checks pending.
- Episode endpoint (P1-fixed; descriptive): 31 origin-known episodes
  (`overtimeTrigger 26`, `roleExpansion 3`, `roleContraction 1`,
  `oneGameSpike 1`), 48 case targets → 31 I.2 episode targets (one per
  episode: the 12/31 case), alert roster 62 rows, **13 fired alerts**
  (baseline 8: 7 overtime + 1 role-expansion; candidate 5: all overtime;
  `no_alert 49`), all 31 follow-ups censored (pending skipped), so
  false-alert/missed-change rates are not evaluable.
- Strata (PSC, all outcomes pending → 0 played): `roleExpansion 19`,
  `roleContraction 5`, `overtimeTrigger 38`, `oneGameSpike 4`, `stableRole 24`,
  `debutOrNoPriorPlayed 1` (`1627732`; bio first season 2017 → not a verified
  true-rookie debut), `debut 0`, `firstAppearances 0`, `injuryReturn 0`,
  `hotShootingTrigger 0`, `teammateAbsenceOpening 0`; all descriptive/
  inconclusive.
- Replay: immediate re-run → `ingest-labels replayed=true`, `grade
  replayed=true`, same `gradeKey`/`contentSha256`, scorecard bytes identical
  (`first-pair/replay/`).
- Grade history: `grade-82b3612e7d3f091a` (pre-patch, content
  `c51199c6…`, package `lbl-214a…`, 31 episodes / 62 roster rows / 0
  fixed-target alerts), `grade-517f937814bc138b` (P1, `lbl-62fb…`),
  `grade-576af78dd184c8d8` (P2, non-deterministic source string),
  `grade-d0dd6f6d3bf03bd3` (final). Cohort/coverage/matched/strata/
  diagnostic-comparator/leakage/study sections are identical between
  pre-patch and final; only the episode section and provenance/grade-key
  fields changed.
- Post-final regrade: same two commands once a DB snapshot with verified
  12/31 finals exists; new label revision → new `lbl-…` package → new
  `gradeKey`; the pending grade is retained. As-of/corrected-final behavior
  is tested on a synthetic DB snapshot (`IngestLabelsTests`) and in
  `SyntheticGradeTests`.

## Post-freeze grader patches

See [post-freeze-patch.md](post-freeze-patch.md) for the full log:
P1 episode adapter (`build_episode_targets` wiring; fired-vs-roster alert
counts; grader revision in grade key), P2 label determinism + unified
`labelRevisionKey`, P3 deterministic scorecard (`as_of` in manifest
`derivation` only). Frozen protocol bytes (`41e92e5d…`) and `rulesSha256`
unchanged; contract/fixture hashes still match pinned; only the pinned
`model/pretip_grade.py` and `tests/test_pretip_grade.py` hashes differ from
the freeze-time versions (current hashes in `post-freeze-patch.md` and
`source-and-artifact-hashes.txt`).

## Observations / deviations / open items

- **Protocol re-freeze before any publication**: v1 (21:56:52Z,
  `f045959a…`) was replaced by v2 (22:06:57Z, `41e92e5d…`) after the
  frozen-path rehearsal exposed the pre-final `invalid_comparator` labelling.
  Rules (`rulesSha256`) are identical; v1 is retained. No H24 publication
  existed at either freeze (capture root absent; verified by
  `captureStoreAtFreeze.present=false`).
- **Shared module state**: `model/prospective_contract.py` currently hashes
  `9e6c1046…`, not the `c43af0bd…` recorded in `coordinator/contract.md`
  (git shows the file unmodified vs `30e2a02`; the doc hash was already
  stale). The frozen protocol pins the actual working-tree hashes of the
  shared modules it depends on (verified: zero artifact mismatches at freeze
  time). `final_resolution.py`, `grading_evidence.py`, `scoring_line.py`
  carry other agents' uncommitted edits; `online_cohorts.py` and
  `final_resolution.py` are recorded in `source-and-artifact-hashes.txt`.
  If another agent edits any pinned model module after the freeze, the
  `artifacts` block no longer matches working-tree bytes — record it as a
  post-freeze deviation (rules unchanged) rather than re-freezing silently.
- **SciPy/NumPy**: no SciPy use; NumPy only for metric/bootstrap formulas.
- **Real-DB probe** (main DB read-only, 22:00Z): 167 labels for 5 real players
  in 0.4 s (5 pending targets, 58 verified played, 41 verified DNP, 63
  unverified, 0 missing); cohorts 0.1 s; episodes 0.0 s; full grade 0.0 s.
  Older archive games with nonzero `tf`/`ff` and unverified discipline
  classify as `unverified` (`provisional_scoring_evidence`) and are excluded
  from authoritative accuracy (reported separately), matching Task 2's
  authoritative/provisional split.
- **Episode follow-up before finals**: first-pair target outcomes are pending,
  so role episodes are censored (0 observed follow-ups) and the endpoint is
  descriptive; follow-up labels for case players' prior games are available
  (verified/unverified/DNP).
- **No network refresh**: first pair is graded against the 14:16Z DB snapshot
  (same as capture's consumed-source cutoff); a post-final regrade needs a DB
  snapshot containing verified 12/31 finals (i3 did not refresh; refresh
  rehearsal was ~26 min and a live attempt failed).
- **Post-freeze patches**: P1-P3 (above) changed only grader code/tests; the
  pinned freeze-time source hashes for `model/pretip_grade.py` and
  `tests/test_pretip_grade.py` no longer match the patched working tree
  (contract/fixture hashes do match). If the lead prefers a fully matching
  artifact block, the only clean options are a new protocol version/manifest
  (which cannot apply to the already-published first pair) or documenting the
  deviation as done here; the protocol bytes embedded by capture are
  unchanged.
- **Remaining work**: (1) post-final regrade when a DB snapshot with verified
  12/31 finals exists (the 14:16Z snapshot has none; i3 did not refresh);
  (2) further H24 slots (01:00Z 483/484, 02:00Z 485, later days) can be
  captured with the same frozen protocol and graded with the same commands;
  (3) reviewer independently recomputes paired headline metrics and owns the
  release decision; (4) lead commits the artifacts and decides whether the
  `prospective_contract.py` hash discrepancy in `contract.md` should be
  corrected.
