# Corrective goal D — dispatch brief for implementation subagents

- **Run stamp:** `20261225-181422`
- **Roadmap:** [`plan/next-model-improvements.md`](../plan/next-model-improvements.md) — "Corrective goal after the C merge", assignments **D01a–D41** (50 assignments).
- **Frozen baseline:** `fantasy_projections/subagent_work/fantasy-projections-baseline-goal-corrective-d-20261225-181422`
  (copy of the `fantasy_projections/` package source + `plan/` + `implementation/{fixtures,scripts,contract}`; no `.venv`, no `data`, no `subagent_work` inside it).
- **Baseline manifest (hashes):** [`goal-corrective-d-baseline-manifest-20261225-181422.json`](goal-corrective-d-baseline-manifest-20261225-181422.json)
  (source tree SHA-256, plan SHA-256, main DB SHA-256/bytes, backup SHA-256, per-file hashes).
- **Patch helper:** `fantasy_projections/subagent_work/d-goal-tools/make_patch.py`
- This brief supplements the assignment text in the roadmap; the roadmap is authoritative for scope.

## 1. Required reading (in this order)

1. Your assignment section in `plan/next-model-improvements.md` at the line range given in your task prompt.
2. Same file: "Required evidence for future work" (lines 353–358), "Required specification style for new tasks" (lines 366–377), "Implementation documentation naming" (lines 379–395), and "Merge instructions" (lines 397–431), especially "Integration coordinator, handoff and shared-file rules" (lines 423–431).
3. Any linked audit report under `implementation/` named in your assignment text.
4. Style reference only: a recent completed assignment report such as `implementation/goal-corrective-c24-league-season-origin-20261223-211753.md`.

## 2. Workspace, isolation and environment

- Create your own isolated track once (copy the frozen baseline; do not symlink into the baseline):

  ```bash
  cd /home/aether/Documents/fantasy/fantasy-projections/fantasy_projections/subagent_work
  cp -a fantasy-projections-baseline-goal-corrective-d-20261225-181422 \
        fantasy-projections-track-goal-corrective-<id>-20261225-181422
  ```

- **Work only inside that track.** Do **not** modify the main source tree (`fantasy-projections/fantasy_projections/*.py`, fixtures, `openapi.json`), the main `plan/`, the main database (`data/player-projections.sqlite3`) or its backups, the frozen baseline copy, `subagent_work/d-goal-tools/`, or other tracks.
- The only files you may write **outside** your track are your own two documentation deliverables in `fantasy-projections/implementation/` (§5, §6).
- Pinned Python (shared, read-only): `/home/aether/Documents/fantasy/fantasy-projections/fantasy_projections/.venv/bin/python`
  Run from your track root with:
  `OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 NUMEXPR_NUM_THREADS=2 PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=. <python> -m unittest ...`
  (`/tmp/opencode` exists and several tests expect it; put scratch dirs under `/tmp/opencode/<id>-...`.)
- **Never write the main DB.** Read-only queries against it are permitted; anything that writes, migrates or runs refresh must use a temporary copy under `/tmp/opencode/<id>-...` (use the `sqlite3` backup API or `cp` of a consistent copy). Keep temp files small and delete them before finishing.
- No network access is available. Use synthetic fixtures / monkeypatched fetch or HTTP seams, and label them synthetic/contract-only (never real coverage).
- **Parallel work:** the other D assignments are implemented in parallel from the same frozen baseline. Do not assume their code exists in your track. Where your assignment depends on another assignment's contract (named in the assignment text or "Implementation order"), implement against the contract described in the roadmap and record the dependency, ordering and collision points in your report's handoff section. Do not implement other assignments.
- **Shared files:** if your `**Own**` files also appear in another assignment's ownership (e.g. `sources.py`, `service.py`, `replay_origin.py`, `ml_features.py`, `weekly_gate.py`, `final_coverage.py`, `model.py`, `context.py`, `__main__.py`), make only the minimal focused change your assignment needs, keep other behaviour intact, and explicitly describe the merge-order and function/hunk collision points for the integration coordinator.
- Do not add schema migrations unless your assignment explicitly requires them; if it does, make them idempotent and exercise them on a temp restored DB copy.

## 3. Method

1. **Reproduce first.** On the unmodified baseline (or a baseline copy) write a minimal synthetic probe showing the reported defect. Capture the exact command and the before output for the report. State clearly what was observed vs expected.
2. **Implement the fix** in your track, preserving unrelated behaviour and older-artifact/snapshot compatibility.
3. **Add focused regression tests** as a new module `fantasy_projections/test_d<id>_<short>.py` (unittest style matching existing test modules). Cover the ordinary path, the edge/negative cases named in the assignment, and an integration check through the public CLI/API/service entry point where practical.
4. **Run** your new tests plus the closest existing test modules (list what you ran and why). Do not run the full test suite (it takes ~30+ minutes; the integration coordinator runs it).
5. **Generate the patch** and verify it applies cleanly to a fresh copy of the baseline.
6. **Write your report**, then return a concise final message.

## 4. Patch deliverable

- Path: `fantasy-projections/implementation/goal-corrective-<id>-patch-<UTC timestamp>.diff` (lowercase id; e.g. `goal-corrective-d37-patch-20261225-190000.diff`; UTC `YYYYMMDD-HHMMSS`).
- Generate with the shared helper (compares `fantasy_projections/` subtree only; emits `a/`/`b/` unified diff including new/deleted files):

  ```bash
  python3 /home/aether/Documents/fantasy/fantasy-projections/fantasy_projections/subagent_work/d-goal-tools/make_patch.py \
      /home/aether/Documents/fantasy/fantasy-projections/fantasy_projections/subagent_work/fantasy-projections-baseline-goal-corrective-d-20261225-181422 \
      /home/aether/Documents/fantasy/fantasy-projections/fantasy_projections/subagent_work/fantasy-projections-track-goal-corrective-<id>-20261225-181422 \
      /home/aether/Documents/fantasy/fantasy-projections/implementation/goal-corrective-<id>-patch-<UTC>.diff
  ```

- Verify with a fresh baseline copy, e.g. `cp -a <baseline> /tmp/opencode/<id>-applycheck && cd /tmp/opencode/<id>-applycheck && git apply --check <patch>` (must print nothing and exit 0; also `git apply <patch>` then confirm it matches your track with `diff -r`).
- Record `sha256sum <patch>` in the report.

## 5. Report deliverable (each subagent writes its own documentation)

- Path: `fantasy-projections/implementation/goal-corrective-<id>-<short-description>-<UTC timestamp>.md`
  (lowercase id; same UTC timestamp as the patch; e.g. `goal-corrective-d37-valid-observation-denominator-20261225-190000.md`).
- Follow the style of the completed C reports. Required content:
  - Title `# <ID> — <short title>`.
  - Metadata bullets: **Assignment** (id + brief link), **Status** ("implementation complete in isolated track; no main source/plan edits; no candidate activation"), **Baseline** (run stamp, baseline path, source tree SHA-256 and plan SHA-256 from the baseline manifest), **Track**, **Focused patch** path + SHA-256.
  - `## 1. Scope and defect fixed` — observed before vs expected/after, the exact reproduction probe command and its output, what was implemented.
  - `## 2. Changed files` — table of changed/new paths with a one-line description of each change (include tests and any fixture changes).
  - `## 3. Implementation contract` — identifiers, field names, versions, semantics, missing-value/edge behaviour; state explicitly if no schema/migration was added.
  - `## 4. Verification commands and results` — exact commands and observed outputs/test counts (new tests + affected existing modules + static `py_compile`).
  - `## 5. Regression coverage` — list of covered scenarios/edge cases (map to the assignment's checklist).
  - `## 6. Limitations, handoff and merge instructions` — dependencies on other assignment IDs, shared-file collisions and recommended integration order, checks the coordinator must rerun, a portable reproduction command, and any unresolved limitation or missing real-data verification.
  - A closing note that only the report and patch were written in main `implementation/`; no main source, plan, DB or other-track edits.

## 6. Final response format (concise)

Return: assignment ID; changed files; test commands/results (counts); patch path + SHA-256; report path + SHA-256; key contract decisions; merge dependencies/handoff instructions for the coordinator; any unresolved limitation. Do not paste whole files or long logs.
