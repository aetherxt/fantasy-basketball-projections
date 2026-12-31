# Post-freeze grader patches (Part I.4) — deviation log

The frozen protocol bytes (`implementation/prospective-2027/protocol/protocol.json`,
SHA-256 `41e92e5db1c17bbb05c3927880f9fcfb03ddf5005304593e969b6802645110cf`,
`frozenAtUtc=2026-12-30T22:06:57Z`, `rulesSha256=11f4fd7f…`) and the capture
store were **not modified** after the first eligible publication
(`2026-12-30T23:01:03Z`). Three grader-only patches were applied after the
first pair was captured and graded; they change no rule in `protocol.json` and
touch no forecast record, label package content or capture manifest. The
frozen `artifacts.sourceHashes` pins the freeze-time versions of
`model/pretip_grade.py` and `tests/test_pretip_grade.py`; the current files
differ only by the patches below. Contract and fixture hashes pinned in
`protocol.artifacts` still match the working tree.

Because `gradeKey` now includes `grader.sourceSha256`, each patch produced a
new grade directory; earlier grade directories are retained. The first pair's
headline evidence (cohort, coverage, matched, strata, diagnostic comparators,
leakage, study, gate statuses/conclusion) is byte-identical between the
pre-patch grade and the final grade; only the episode-endpoint section (bug
fix) and provenance/grade-key fields changed.

| Stage | UTC | Grader source SHA-256 | Grade key | Label package | What changed |
| --- | --- | --- | --- | --- | --- |
| Freeze-time code (no first-pair grade) | 22:06:57Z | `554959f0…` | — | — | frozen protocol pins this |
| Pre-patch first-pair grade | 23:06:01Z | `554959f0…` | `grade-82b3612e7d3f091a` | `lbl-214a606ed543ab77` | first real pair; episode adapter passed raw case targets to I.2 |
| P1: episode adapter + grader revision | 23:16:35Z | `5e24441b…` | `grade-517f937814bc138b` | `lbl-62fba2b18c1a77c9` | I.2 `build_episode_targets` wired; fired-vs-roster alert counts; follow-up summary from `labelDenominators`; `grader.sourceSha256` in scorecard/gradeKey/manifest; episode test assertions fixed |
| P2: label determinism + key unification | 23:20:24Z | `7dde9216…` | `grade-576af78dd184c8d8` | `lbl-53f1c103da8754a4` | label `knownFrom` no longer depends on wall-clock `as_of`; `dbSnapshotAsOfUtc` removed from label provenance (kept in manifest); `load_final_package` derives the same `lbl-…` key as ingestion; ingest replay returns the stored `dbAsOfUtc` |
| P3: deterministic scorecard | 23:22:08Z | `5a38873b…` | **`grade-d0dd6f6d3bf03bd3`** (final) | `lbl-53f1c103da8754a4` | cohorts/episodes source strings no longer embed `as_of`; `as_of` recorded only in manifest `derivation`; replay of the same grade is byte-identical |

Current post-patch file hashes:

- `model/pretip_grade.py`: `5a38873b19a6f84fe90af529b024fdfd19a0e9e99bc9e35072d2ec142948edb8`
  (freeze-time pinned: `554959f0f0687f5fe9e1bbbceedc4b2d255d147dda9271096c2f7d5c80f4054e`)
- `tests/test_pretip_grade.py`: `4fc7d45e0d21e2e91e570dec42eebd8541051aebf645c5feefcc790a54e664e9`
  (freeze-time pinned: `413ac4d145770ff87cd8e22bc29571ff5959f2c9a0bced8d2b2c0dc3ef2efa80`)
- `model/prospective_protocol.py`: unchanged (`74b101ef…`, matches pinned)
- all contract and fixture hashes in `protocol.artifacts`: match pinned
  (`artifact mismatches: none` excluding the two patched source files).

## P1 — episode adapter bug (found in the first-pair grade)

**Symptom.** The first-pair scorecard showed 31 origin-known role/control
episodes but `episodes.metrics.byBlock[*].arms[*].forecastCoverage.eligibleTargetRows == 0`,
`alerts == 0` and `alertCount == 62` (which was only the episode × arm roster
row count). Root cause: `grade_episode_endpoint` in `model.episode_grade`
expects target rows that already carry `episodeKey` (its companion
`build_episode_targets` produces them; `build_alerts` groups targets by
`episodeKey`). `run_episode_endpoint` passed the 48 raw case targets straight
through, so every episode had zero eligible targets and every arm row reported
`alertStatus="no_eligible_targets"`; `alertCount` was computed as
`len(alerts)` (roster rows), not fired alerts.

**Fix.** `run_episode_endpoint` now calls
`eg.build_episode_targets(episodes, case_targets, policy=policy)` and passes
the resulting episode-target rows to `eg.grade_episode_endpoint`. Summary
fields: `targetCount` = episode-target rows built (31), `alertRosterRows` =
episode × arm rows (62), `alertCount` = rows with `alert=True` (13),
`alertStatusCounts` (`{"alert": 13, "no_alert": 49}`), follow-up counts from
`metrics["labelDenominators"]`; the `alerts_out_path` rows now carry
`alertStatus`, `alertTargetOrdinal`, `alertTargetDate`, `eligibleTargets`,
`usableTargets`. The `sustainedExpansion`/`sustainedContraction` strata use
the independent `_sustained_case_cohorts` path and were unchanged.

**First-pair effect.** 31 episodes → 31 eligible episode targets (one per
episode: the 12/31 case); baseline 8 fired alerts (7 overtime control, 1
role-expansion), candidate 5 (all overtime control; candidate did not revise
the role-expansion case upward by ≥ +3.0 median minutes / +2.0 mean
opportunities relative to the frozen trailing baselines); 49 no-alert rows;
all 31 follow-ups censored (target outcomes pending; pending rows skipped);
`falseAlerts`/`missedChanges` remain non-evaluable. Episode endpoint stays
secondary/descriptive.

**Tests.** `FixtureGradeTests.test_episode_endpoint_and_sustained_stratum`
now asserts `targetCount == 1`, `alertRosterRows == 2`,
`alertStatusCounts == {"alert": 2}`, `alertCount == 2` (both arms' fixture
medians 24.0 / 27.54 exceed trailing 20.0 + 3.0), follow-up observed 4 of 5
for 900001, and per-arm `eligibleTargetRows`/`usableTargetRows == 1`,
`alerts.alerts == 1`. 26 tests OK.

## P2 — label-package determinism and revision-key unification

**Symptoms.** (a) Re-running `ingest-labels` at a later wall-clock time with an
unchanged DB produced a new `lbl-…` package and new `dbfinal-…` revision ids:
`knownFrom` was computed as `max(evidence timestamps, as_of)` and
`provenance.dbSnapshotAsOfUtc` embedded `as_of` in label content. (b)
`ingest_final_labels` and `load_final_package` derived `lbl-…` keys with
different bases (ingestion included `labelRevisionIds`; loading hashed only the
label content rows), so a grade manifest's `labelRevisionKey` did not equal
the package directory name.

**Fix.** `knownFrom` uses evidence timestamps only (game `final_known_from` /
`updated_at` / `last_attempt_at`, player coverage `appearance_revision` /
`box_known_from`, appearance `known_from`, schedule revision `knownFrom`; the
`as_of` fallback remains only for a player-game with no evidence timestamp at
all). `dbSnapshotAsOfUtc` is removed from label provenance (the manifest keeps
`dbAsOfUtc`). `load_final_package` derives `lbl-` + `sha256({labelRevisionIds,
labels: [[playerGameKey, revisionId, contentSha256]…]})[:16]`, identical to
ingestion; ingest replay output returns the stored `dbAsOfUtc`.
`_known_from` now also considers the schedule revision `knownFrom` for
missing/unverified labels.

**Verification.** Re-running `ingest-labels` on the unchanged DB at 23:20Z and
23:22Z produced the same `lbl-53f1c103da8754a4` package (`replayed=true`,
identical `labelsSha256 3d77bdce…`). Content comparison against the
pre-patch package `lbl-214a606ed543ab77` shows identical outcome states and
statistics for all 867 labels; only `knownFrom` (23:06:00Z → evidence time),
provenance, `revisionId` and `contentSha256` changed. Transient packages
created before the fix that no grade referenced (`lbl-a0fc…`, `lbl-25ea…`)
were removed; `lbl-214a…` (pre-patch grade), `lbl-62fb…` (P1 grade) and
`lbl-53f1…` (final) are retained.

**Tests.** `IngestLabelsTests` (as-of corrected final, replay idempotency,
grade integration) still pass unchanged.

## P3 — deterministic scorecard for idempotent replay

**Symptom.** With the same store, labels and protocol, a repeated `grade`
recomputed the same `gradeKey` but a different content hash: the scorecard
embedded `@<as_of>` in `inputs.cohorts.source` / `inputs.episodes.source`.

**Fix.** Derivation source strings are `derived:<db_path>` (no wall-clock);
the `as_of` cutoff, DB path and derivation flags are recorded in the grade
manifest `derivation` block only. `inputs.cohorts.asOfCutoffUtc` is not part
of scorecard content. The scorecard content hash remains
`sha256(canonical(scorecard) minus generatedAtUtc/contentSha256)`; `derivation`
is not content-hashed.

**Verification.** Final grade `grade-d0dd6f6d3bf03bd3`, content SHA-256
`9c02dd89e11f9b76d2073e4e0b53cdb877a2114abf707431ed362104141e9945`; replay
immediately afterwards: `ingest-labels` `replayed=true`; `grade`
`replayed=true`; same `gradeKey`, same `contentSha256`, scorecard bytes
identical; store/DB hashes unchanged (`store manifest file 3eff6ebd…`,
records `5ec4d121…`, universe `0fb1cb67…`, capture manifest `ede0cc5a…`,
DB `ce5e85d2…`). Evidence: `first-pair/replay/`.

## Why this is not a protocol re-freeze

`protocol.json` is immutable from the v2 freeze (its SHA is embedded in the
store manifest and capture manifest; the first eligible publication at
23:01:03Z is after `frozenAtUtc` 22:06:57Z). The patches fix grader code and
test assertions only; `rulesSha256` is unchanged and no eligibility, scoring,
margin, cohort or gate rule changed. The pre-patch, P1, P2 and P3 grade
directories and the three label packages are retained so every reported number
can be traced; the final report cites the final grade and this log cites the
pre-patch numbers that i3-capture's handoff also recorded (coverage 47/48
baseline, 48/48 candidate, conclusion `pending_no_verified_played_outcomes`,
31 episodes / 62 roster rows).
