# D39 — Score the supported `trb` rebound alias from the computed rebound total

**Assignment:** D39 (corrective goal D; [dispatch brief](goal-corrective-d-dispatch-brief-20261225-181422.md), roadmap [`plan/next-model-improvements.md`](../plan/next-model-improvements.md) lines 294–300).
**Status:** implementation complete in isolated track; no main source/plan edits; no candidate activation.
**Baseline:** run stamp `20261225-181422`; `fantasy_projections/subagent_work/fantasy-projections-baseline-goal-corrective-d-20261225-181422`; source tree SHA-256 `06697e766a6374be93e3655c5ffb99e4ddad8584ca7fd5cb6f9cc7c8a43f36dd` (282 files); plan SHA-256 `6cc08c85175fe881e3dec80a80f9b50f1386d06a0ad0868242137db95885d178`.
**Track:** `fantasy_projections/subagent_work/fantasy-projections-track-goal-corrective-d39-20261225-181422`.
**Focused patch:** `implementation/goal-corrective-d39-patch-20261226-113106.diff` (SHA-256 `3b40a283d6a0a575617e5a72bfdf237d51cb4695f5161b034c627b727681e74f`; 20,638 bytes; 2 changed files: 1 source hunk + 1 new test module).

## 1. Scope and defect fixed

**Observed before (baseline).** `model.events` computed `result["reb"] = line["oreb"] + line["dreb"]` but expanded `ALIASES = {"tpm": "fg3m", "tpa": "fg3a", "to": "tov", "trb": "reb"}` against the original `line` mapping. Compact box lines provide `oreb`/`dreb` and not `reb`, so `events(line)` never populated `trb` even though `trb` is in `SUPPORTED` and accepted as a scoring weight. Any scoring configuration using `trb` silently scored zero rebounds (`tpm`/`tpa`/`to` worked because their canonical target fields exist in the compact line). Calling `events` on a compact row supplying only a combined `reb`/`trb` total produced an incidental `KeyError` on `line["oreb"]` rather than an explicit rejection.

**Expected/after.** `events(line)` recomputes `reb`, `fgmi`, `ftmi`, `dd`, `td` and bonus indicators from canonical counts, then populates every alias from the computed `result` mapping, so `trb == reb == oreb + dreb` and `events(events(line)) == events(line)`. `model.score(line, {"trb": 1.0})` returns the same numeric score as `{"reb": 1.0}` and `{"oreb": 1.0, "dreb": 1.0}`; both `reb` and `trb` weights remain additive without mutating the caller's weights. Existing canonical-weight results, non-cent half-up rounding, `scoring_version` digests and scoring-line validation are unchanged. Compact rows supplying only `reb`/`trb` without `oreb`/`dreb` are explicitly rejected (documented as unsupported; no public normalization path in the baseline accepted them for scoring).

**Reproduction probe** (synthetic contract-only; run from the baseline root, then from the track root after the fix):

```python
# /tmp/opencode/d39-rebound-alias-probe.py
import json
from fantasy_projections import model

line = {
    "pts": 20, "fgm": 8, "fga": 16, "fg3m": 2, "fg3a": 5,
    "ftm": 2, "fta": 2, "oreb": 2, "dreb": 8, "ast": 3,
    "stl": 1, "blk": 0, "tov": 1, "pf": 2, "tf": 0, "ff": 0,
}
print("events_trb", model.events(line).get("trb"))
print("events_trb_concat", model.events(line).get("trb") if "trb" in model.events(line) else "MISSING")
for weights in ({"trb": 1.0}, {"reb": 1.0}, {"oreb": 1.0, "dreb": 1.0}, {"reb": 1.0, "trb": 1.0}):
    print(json.dumps(weights, sort_keys=True), "->", model.score(line, weights))
```

Command:

```bash
cd <baseline-or-track-root>
OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 NUMEXPR_NUM_THREADS=2 \
PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=. \
/home/aether/Documents/fantasy/fantasy-projections/fantasy_projections/.venv/bin/python \
/tmp/opencode/d39-rebound-alias-probe.py
```

Before (baseline):

```text
events_trb None
events_trb_concat MISSING
{"trb": 1.0} -> 0.0
{"reb": 1.0} -> 10.0
{"dreb": 1.0, "oreb": 1.0} -> 10.0
{"reb": 1.0, "trb": 1.0} -> 10.0
```

After (track):

```text
events_trb 10
events_trb_concat 10
{"trb": 1.0} -> 10.0
{"reb": 1.0} -> 10.0
{"dreb": 1.0, "oreb": 1.0} -> 10.0
{"reb": 1.0, "trb": 1.0} -> 20.0
```

**Implemented.** Changed only `model.events` in `fantasy_projections/model.py`: validate that compact input supplies `oreb`/`dreb` before deriving rebounds (explicit `ValueError`, documenting that `reb`/`trb`-only rows are unsupported), compute derived/milestone indicators first, then expand all `ALIASES` from the computed `result` mapping. Audited all scoring consumers that use aliases or call `model.score`/`form._score_box_arrays`: `form._simulate_box_scores` and `form._score_box_arrays` already build/populate alias keys in their array dictionary (verified by regression tests for both the fast path and the per-line non-cent fallback); `scoring_line` already resolves aliases and delegates scoring to `model.score` (fast-path derived dictionary already included `trb`); `result_evidence`/`grading_evidence` (scorecard grading), `ml_features.score_outcome`, `replay_origin.rescore_complete_lines`, `backtest`, `service`, `player_outputs`, `short_game`, calibration and other direct `model.score` callers inherit the corrected computed value without source edits. No consumer schema or interface changed.

## 2. Changed files

| Path | Change |
| --- | --- |
| `fantasy_projections/model.py` | `events`: reject compact rows missing `oreb`/`dreb` before scoring; expand `ALIASES` from the computed `result` mapping after derived/milestone fields are populated; document idempotence and the unsupported `reb`/`trb`-only shape. |
| `fantasy_projections/test_d39_rebound_alias.py` | New focused regression suite (11 tests) covering events/score alias and idempotence semantics, all four aliases, zero rebounds, bonuses/thresholds, additive `reb`+`trb`, non-cent rounding, `scoring_version` digests, `scoring_line`/`score_box_arrays`, `form._simulate_box_scores`/`_score_box_arrays`, reb-only rejection, saved-line grading/replay/ML consumers and public `model.forecast`. |

## 3. Implementation contract

- **Identifiers/fields:** `model.ALIASES = {"tpm": "fg3m", "tpa": "fg3a", "to": "tov", "trb": "reb"}` unchanged; `model.SUPPORTED` unchanged; `model.events(line)` returns a new mapping (does not mutate `line`) containing canonical counts, recomputed derived fields (`reb`, `fgmi`, `ftmi`, `dd`, `td`), bonus indicators (`bonus_pt_40p`, `bonus_pt_50p`, `bonus_ast_15p`, `bonus_reb_20p`) and alias keys (`tpm`, `tpa`, `to`, `trb`). On a complete compact line (including `min` when supplied), every member of `SUPPORTED` is present with one authoritative value (`trb == reb == oreb + dreb`).
- **Idempotency and stale fields:** all derived fields, bonuses and aliases are recomputed from canonical counts; passing an already-expanded `events(line)` result back into `events` returns an equal mapping. Stale derived/alias values supplied by a caller are overwritten with recomputed canonical values.
- **Input shape / negative edge:** compact rows must provide `oreb` and `dreb`. A row supplying only `reb` or `trb` (without `oreb`/`dreb`) is explicitly unsupported and raises `ValueError` from `events`/`score` before any scoring; `scoring_line.validate_scoring_line` continues to reject such input with `missing_required_scoring_fields` (complete-validation mode) or `derived_field_dependency_missing` (`require_complete=False`). Zero rebounds are valid and score `0.0` for `trb`/`reb` weights. A zero/absent weight contributes nothing; both `reb` and `trb` keys contribute additively (matching `score` term-sum semantics and `form._score_box_arrays`), with caller weight mappings never mutated.
- **Scoring semantics:** canonical weights (`reb`, `tov`, `fg3m`, `fg3a`, totals, milestones, bonuses) and non-cent Decimal half-up rounding are unchanged; only previously lost `trb` rebound contributions are corrected. `scoring_version(weights)` remains the pure canonical JSON SHA-256 short digest (unchanged for a given weight mapping; `reb` vs `trb` weight mappings retain distinct digests as before). `scoring_line` validation/conflict codes and `resolve_box_arrays`/`score_box_arrays` contract are unchanged.
- **Schema/migration/artifact versions:** no schema change, migration, fixture contract bump or candidate activation. No snapshot/artifact format change; older saved lines/outcomes score identically for canonical weights and correctly for `trb` weights through existing consumers.

## 4. Verification commands and results

All Python commands ran from the track root with the pinned interpreter and environment prefix:

```bash
OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 NUMEXPR_NUM_THREADS=2 \
PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=. \
/home/aether/Documents/fantasy/fantasy-projections/fantasy_projections/.venv/bin/python -m unittest <module>
```

- New focused regressions: `fantasy_projections.test_d39_rebound_alias` — **Ran 11 tests in 0.061s — OK**.
- Closest existing modules (all run individually; combined 133 tests):
  - `fantasy_projections.test_ml_scoring_line` — **Ran 22 tests in 2.794s — OK (skipped=1)**.
  - `fantasy_projections.test_result_evidence` — **Ran 23 tests in 0.034s — OK**.
  - `fantasy_projections.test_ml_scoring_adapters` — **Ran 11 tests in 0.746s — OK**.
  - `fantasy_projections.test_form` — **Ran 57 tests in 3.419s — OK**.
  - `fantasy_projections.test_thresholds` — **Ran 20 tests in 1.467s — OK**. (Under the default restricted sandbox, the two loopback `ThreadingHTTPServer` tests in this module raise `PermissionError: [Errno 1] Operation not permitted` on socket binding; rerun with sandbox escalation for loopback-only sockets passed all 20 tests. No product failure.)
- Targeted model/scoring/replay consumer tests:
  `python -m unittest fantasy_projections.test_projections.ProjectionTest.test_league_scoring_and_stacked_bonus fantasy_projections.test_projections.JointAndOpportunityTest.test_validate_line_rejects_invalid_and_scores_bonuses fantasy_projections.test_replay_origin_a03b.ModelResearchExportTest.test_calibrated_lines_rescore_exactly_in_order_with_minutes fantasy_projections.test_replay_origin_a03b.ProviderInterfaceAndFixtureTest.test_fixture_predict_rescoring_and_score_only_refusal fantasy_projections.test_ml_replay.MetricsAndBootstrapTest.test_metrics_hand_computed fantasy_projections.test_ml_replay.CandidateOutputAndArtifactTest.test_rescoreable_box_output_and_alternate_weights` — **Ran 6 tests in 0.088s — OK**.
- Static compile check (no bytecode written): `compile()` over `fantasy_projections/model.py` (120,224 chars) and `fantasy_projections/test_d39_rebound_alias.py` (18,427 chars) — both compiled cleanly.
- Patch verification on a fresh baseline copy under `/tmp/opencode/d39-applycheck`:
  - `git apply --check goal-corrective-d39-patch-20261226-113106.diff` → exit 0, no output.
  - `git apply goal-corrective-d39-patch-20261226-113106.diff` → exit 0.
  - `diff -r /tmp/opencode/d39-applycheck <track>` → no output (`IDENTICAL`).
- Probe before/after output recorded in §1.

## 5. Regression coverage

1. **Events completeness/idempotence/stale fields** — complete compact line with `min` populates every `SUPPORTED` key (`trb=10`, `reb=10`, `tpm=2`, `tpa=5`, `to=1`, misses/bonuses/dd/td), leaves input unchanged, `events(events(line)) == events(line)`, and recomputes stale derived/alias inputs.
2. **All four aliases individually and mixed with canonical weights** — `trb`/`tpm`/`tpa`/`to` each equal their canonical rules (`trb=10.0`, `tpm=2.0`, `tpa=5.0`, `to=1.0`); mixed weights including both `trb` and canonical `reb` equal the canonical equivalent `28.0`.
3. **Zero rebounds/zero weights** — `oreb=0,dreb=0` gives `events["trb"]=0` and `0.0` for `trb`, `reb`, combined and zero-weight/empty-weight scoring.
4. **Bonuses and milestones alongside `trb`** — 52-point/21-rebound/16-assist synthetic line scores `31.75` with `trb` + all four bonuses + `dd`/`td`, identical to the `reb` version; `reb`+`trb` additive gives `52.75`; 20-rebound threshold gives bonus `1`, 19 gives `0` (`30.0` vs `19.0`).
5. **Additive `reb`+`trb` and weight immutability** — both supported keys sum their configured weights (`{"reb":1.25,"trb":0.75}` → `20.0`), including fractional weights (`10.05`), and caller weight dicts remain unchanged after `model.score` and `scoring_line.score_scoring_line`.
6. **Form simulation fast path and non-cent fallback** — `form._simulate_box_scores` with same seed/parameters returns identical score arrays for `reb` vs `trb`, additive `reb`+`trb` equals `2×`, all four aliases mixed equal canonical names, non-cent `{"trb":1.005}` equals `{"reb":1.005}`, minutes arrays align, and `form._score_box_arrays` preserves fast-path alias semantics (`10.0`, `20.0`, `10.05`).
7. **Unsupported compact `reb`/`trb`-only input and validation controls** — reb-only/trb-only rows raise explicit `ValueError` from `events`/`score`; `scoring_line.validate_scoring_line` returns existing codes `missing_required_scoring_fields` / `derived_field_dependency_missing`; derived `reb`/`trb` mismatch still raises `rebound_identity_failed`; conflicting `reb` vs `trb` values still raise `conflicting_alias_values`; canonical and consistent derived lines validate unchanged.
8. **Scoring-line/scoring-version/rounding preservation** — `score_scoring_line` and `score_box_arrays` score canonical lines unchanged for `reb`/`trb`/additive/non-cent weights; non-cent literals `6.67`, `-0.34`, `10.05` preserved; baseline `scoring_version` digests assert exact literals for `reb` (`dd54ee65f03359a3`), `trb` (`02f4084c45ce70cc`), mixed (`8722bcc85f2c23a7` / `97bcdf81b4230280`) and combined (`5cf55ce720b6f4cc`).
9. **Saved line under `reb`-weight-1 vs `trb`-weight-1 versions and consumers** — synthetic played record through `grading_evidence.classify` (scorecard/grading consumer) yields `authoritativeFpts=10.0`/`computedFpts=10.0` for both versions with distinct but unchanged weight digests; JSON-round-tripped `ml_features.build_outcome_record`/`score_outcome` gives `10.0` for both and equal non-cent results; `replay_origin.rescore_complete_lines` gives `[10.0]` and `[10.05]` for both; `ml_replay.component_probability_metrics` still canonicalizes alias outcome field `tpm` to `fg3m`.
10. **Public model forecast entry point** — synthetic 12-row history through `model.make_profile` and `model.forecast` gives identical `projectedFpts` quantiles for `reb` vs `trb` weights, exact additive doubling for combined `reb`+`trb`, and mixed alias/canonical parity.

## 6. Limitations, handoff and merge instructions

- **Dependencies and shared-file collisions.** D39's only source hunk is in `fantasy_projections/model.py` (`events`, lines ~53–76); the new test module is unique to D39. The roadmap names shared scoring-core coordination with D26 (scoring provenance) and D33/D33b (line validity). Those assignments may edit adjacent scoring/provenance/ingestion files (`service.py`, `sources.py`, `context.py`, `result_evidence.py`/`grading_evidence.py` consumers), and D38 edits `backtest.py`; coordinate merge order so D39's `model.events` alias normalization is applied first or reconciled at function level, and never copy the whole D39 track over an integration copy. No shared schema/migration collision exists. Apply the focused patch with `git apply` from the project root (it contains only `a/fantasy_projections/model.py` and the new `b/fantasy_projections/test_d39_rebound_alias.py`).
- **Recommended integration order and coordinator checks.** Merge D39's `model.py` hunk independently (or alongside the shared scoring-normalization owner), then rerun: `fantasy_projections.test_d39_rebound_alias`, `fantasy_projections.test_ml_scoring_line`, `fantasy_projections.test_form`, `fantasy_projections.test_result_evidence`, `fantasy_projections.test_ml_scoring_adapters`, `fantasy_projections.test_thresholds`, the scoring/grading classes in `test_projections.py`, backtest-origin tests in `test_replay_origin.py`, and scorecard/export/rescore tests for `trb` versus `reb` on identical lines. Confirm `scoring_version` digests, saved-line distributions and canonical-weight outputs are unchanged; the only expected numeric change is for configurations using the `trb` alias (and additive `reb`+`trb` weights). Run the full suite at integration handoff per the roadmap.
- **Portable reproduction command** (from any integrated source root, pinned Python/PYTHONPATH):
  ```bash
  OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 NUMEXPR_NUM_THREADS=2 \
  PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=. <pinned-python> -m unittest \
  fantasy_projections.test_d39_rebound_alias -v
  ```
  Or run the inline probe from §1 and expect `events_trb 10`, `{"trb": 1.0} -> 10.0`, and combined `reb`+`trb` -> `20.0`.
- **Limitations.** Synthetic/contract-only fixtures only; no real-data, network, DB refresh or candidate activation was performed or required. No schema/migration was added. The decision on compact rebound shapes is explicit rejection of `reb`/`trb`-only rows (cannot decompose into `oreb`/`dreb`); all baseline public normalization paths already required `oreb`/`dreb`, so no supported caller loses compatibility. Two `test_thresholds` loopback HTTP tests require a runner that permits binding `127.0.0.1` (sandbox escalation used for verification; they passed). Prediction performance/real finals evidence was not evaluated (implementation-only assignment).

Only this report and the focused patch were written in main `implementation/`; no main source, plan, database, backup, frozen baseline, `d-goal-tools` or other-track edits were made. Temporary scratch paths `/tmp/opencode/d39-*` were removed after verification.
