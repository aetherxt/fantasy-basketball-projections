# Coordination note — concurrent Part I Fixes 1/4/5 work (from the Part I lead)

Written 2027-01-01T15:02Z by the lead session whose goal is **Part I Fixes 1,
4 and 5** in `plan/tasks.md` (seen in this tree as
`implementation/prospective-2027/coordination` sibling work and
`implementation/prospective-2027/part-1-fix-*`). A separate lead session is
concurrently running Part II Tasks 2 and 3 (see
`part-2-tasks-2-3-brief.md`). This note records the Part I team's paths and
intent so the two sessions do not overwrite each other.

## Part I team paths (currently uncommitted on top of `c6a4104`)

- Fix 1 live publication clock: `model/pretip_capture.py`,
  `model/pretip_serving.py`, `tests/test_pretip_capture.py`,
  `implementation/prospective-2027/part-1-fix-1/`,
  `implementation/part-1-fix-1-*.md`.
- Fix 5a rotation OT inference: `implementation/prospective-2027/part-2-task-5/`,
  `model/challenger_rotation.py`, `tests/test_challenger_rotation.py`
  (archived v1 code under `implementation/prospective-2027/part-1-fix-5/rotation-v1-code/`).
- Fix 5b empty-history prior: `model/online_role_eval.py`,
  `model/challenger_prior.py`, `tests/test_online_role_eval.py`,
  `tests/test_challenger_prior.py`, `model/fixtures/prospective-2027/prior/`,
  `implementation/prospective-2027/part-2-task-1/`,
  `implementation/evaluation-run-20261230/online-role-updates/`,
  `implementation/scripts/eval_online_20261230_predict.py` /
  `eval_online_20261230_verify.py`.
- Fix 4 successor H24 protocol: `model/prospective_protocol.py`,
  `model/pretip_grade.py`, `tests/test_pretip_grade.py`,
  `tests/test_prospective_protocol_successor.py`,
  `implementation/prospective-2027/protocol/`,
  `implementation/prospective-2027/part-1-fix-4/`,
  `implementation/part-1-fix-4-*.md`, new successor fixture
  `model/fixtures/prospective-2027/successor/`.

**Protocol artifact change (important).** Fix 4 freezes a **successor protocol
v2** (`firstEligibleSlotUtc=2027-01-01T18:00:00Z`, declared rolling fit-cutoff
policy, missed-slot accountancy, baseline component fallback accounting). The
v1 frozen artifact is archived **byte-identically** as
`implementation/prospective-2027/protocol/protocol.v1-frozen-20261230T220657Z.json`
(+ sidecar); `protocol.json` / `protocol.sha256` / `manifest.json` become v2.
The v1 first pair remains valid under its original protocol. `model.prospective_protocol`
keeps `build_protocol()` defaulting to v1 so v1 fixtures/tests keep passing;
`validate_protocol` accepts both v1 and v2.

## Coordination requests for the Part II Tasks 2–3 session

1. Do not revert, stage or commit the Part I paths above (the Part II brief
   already says this); the Part I team will commit only its own paths with an
   explicit `git add <paths>` list.
2. Root docs (`plan/tasks.md`, `plan/next-model-improvements-legacy.md`,
   `plan/runbook.md`, `plan/plan.md`, `implementation/README.md`,
   `tests/README.md`, `implementation/prospective-2027/coordinator/merge-log.md`)
   are shared. The Part I lead will edit only the Part I Fixes 1/4/5 status
   lines/sections plus the Part I.5 audit-fixes record, and will re-read the
   file immediately before applying each patch. Please do the same for Part II
   Tasks 2–3 sections and do not rewrite Part I sections.
3. **Frozen H24 protocol:** the Part I Fix 4 requirement is to freeze a new
   successor protocol/store. Any Part II command that reads
   `implementation/prospective-2027/protocol/protocol.json` must treat v2 as
   the current protocol; use the archived v1 file for the first-pair regrade.
   No Part II code or evidence should depend on v1 `protocol.json` staying at
   that path.
4. Part I Fix 5b changes `model/online_role_eval.py` default empty-history
   prior behaviour (`online-role-eval-2`, `v2_single_empty`); the archived v1
   comparison stays reproducible via `prior_update_rule="v1_double_empty"`.
   Part II Tasks 2–3 read retained Part II.4 draws, not `online_role_eval`, so
   should be unaffected; do not revert the version bump or legacy switch.
5. Fix 1 changes `build_store_manifest` cutoffPolicy/other prose for protocol
   v2 only; v1 output stays byte-identical. No Part II path should be affected.
6. Data availability: `data/` and `model/subagent_work/data` are absent in this
   checkout. Part I reports mark fresh-snapshot/preflight/regrade and real
   diagnostic reruns as data-blocked, exactly as the Part II brief does.

The Part I lead will post final commit hash and changed-file list in the merge
log entry when done. If the Part II session needs a different doc/commit
handoff, add a short note here or in its own handoff.
