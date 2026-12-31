### Formal first-pair grade (Part I.4 — FINAL, recorded by i4-grader 23:33Z)

Run against the immutable live store + frozen protocol v2 by i4-grader
(`ingest-labels` + `grade`); artifacts under
`data/eval/prospective-2027/grading/grades/grade-d0dd6f6d3bf03bd3/` and
`implementation/prospective-2027/part-1-task-4/first-pair/` (i4 owns).
**Final grade:** `grade-d0dd6f6d3bf03bd3`, scorecard content
`9c02dd89e11f9b76d2073e4e0b53cdb877a2114abf707431ed362104141e9945`, label
package `lbl-53f1c103da8754a4`, grader source
`5a38873b19a6f84fe90af529b024fdfd19a0e9e99bc9e35072d2ec142948edb8`;
replay of `ingest-labels` + `grade` is deterministic (`replayed=true`,
scorecard bytes identical).

* Evidence kind `prospective_h24`; `releaseEligible=false`,
  `releaseConclusion="pending_no_verified_played_outcomes"`,
  `activationAllowed=false` (all 48 outcomes unplayed/pending at grade time;
  no release decision can be made from an all-pending first pair).
* Freeze ordering verified: `frozenAtUtc=2026-12-30T22:06:57Z` <
  `earliestH24IssueUtc=2026-12-30T23:01:03Z` (`frozenBeforeFirstPublication`
  true); `captureProtocolShaMatchesFrozenFile=true`,
  `storeProtocolShaMatchesFrozenFile=true`,
  `captureStoreManifestShaMatches=true`; 96 H24 records, 1 slot, 48 cases;
  consumed cutoff `2026-12-30T14:16:42Z`; baseline fit cutoff
  `2026-12-30T00:00:00Z`, candidate `2026-12-09T12:00:00Z`; `lateIssuance`
  rows 0; `diagnosticCount=0`; label-leakage check: 2,591 tokens, 0 findings.
* Coverage (full eligible cohort, 48 cases / 48 distinct outcomes):
  * `released_baseline`: covered 47/48 = 97.92% (47 fallback
    `DISCIPLINE_PARTIALLY_VERIFIED` + 1 abstained
    `abstained_no_personal_history`; 0 issued, 0 official zero, 0 error,
    0 missing); release-eligible usable 47.
  * `recent_workload`: covered 48/48 = 100% (48 issued; 0 fallback, 0
    abstained, 0 official zero, 0 error, 0 missing); release-eligible usable
    48.
* Matched performance: 0 matched pairs yet (all outcomes pending); gates:
  `usableCoverageOverall` pass (candidate ≥ baseline);
  `validComparatorAndProvenance` pending (`comparator.valid=null`;
  `no_verified_played_outcomes_yet` — not `invalid_comparator`; the v2
  re-freeze fixed the all-pending comparator handling); headline sample
  minimum pending (0/500 verified played outcomes); focal cohorts
  inconclusive.
* **Episode endpoint (secondary/descriptive; corrected post-freeze grader
  patch P1):** **31 episodes → 31 eligible I.2 episode targets** (one per
  episode; the 2026-12-31 case), 62 episode×arm roster rows, **13 fired
  alerts** (`alertStatusCounts={"alert":13,"no_alert":49}`): baseline 8
  (7 `overtimeTrigger` + 1 `roleExpansion`), candidate 5 (all
  `overtimeTrigger`). All 31 follow-ups are censored (pending outcomes
  skipped), so false-alert and missed-change rates are not evaluable. The
  pre-patch grade `grade-82b3612e7d3f091a` had shown 31 episodes / 62 roster
  rows / 0 fixed-target alerts (episode adapter bug; no I.2
  `build_episode_targets` call) and is preserved at
  `implementation/prospective-2027/part-1-task-4/first-pair/pre-patch/`.
* Post-freeze grader-only patch log: `implementation/prospective-2027/
  part-1-task-4/post-freeze-patch.md` (P1 episode adapter; P2 label
  determinism/`lbl-` key unification; P3 deterministic scorecard + grader
  source SHA in `gradeKey`). Frozen protocol bytes (`protocol.json` sha
  `41e92e5d…`, rules `11f4fd7f…`), capture store, capture manifest, label
  content and all headline grade sections are unchanged; earlier grade
  directories retained. No producer/capture file or store artifact changed
  after first publication.
* Store hashes at final grade matched the published hashes exactly
  (`store-sha256-at-grade.txt`): manifest file `3eff6ebd…`, records
  `5ec4d121…`, universe `0fb1cb67…`, capture-manifest `ede0cc5a…`, protocol
  `41e92e5d…`, DB `ce5e85d2…`; live store re-checked unchanged at 23:35Z
  after the final grade.

First-pair outcome in one line: **valid first capture under the frozen
protocol, both arms covered (baseline 47/48 usable, candidate 48/48 issued),
0 official zeros/late/error/missing, 48 pending outcomes → formal grade is
coverage-only and `pending_no_verified_played_outcomes`; matched performance
awaits the 2026-12-31 games' verified finals; episode endpoint descriptive
(31 episodes, 31 targets, 13 fired alerts, follow-ups censored).**
