# D35 — Require complete discipline evidence before certifying archive scores

**Assignment:** D35 ([roadmap](../plan/next-model-improvements.md#d35--require-complete-discipline-evidence-before-certifying-archive-scores); [dispatch brief](goal-corrective-d-dispatch-brief-20261225-181422.md); [pre-fix audit](audit-pre-fix-final-coverage-20261225-102136.md#d35--an-incomplete-event-feed-certifies-discipline-zeros)).
**Status:** implementation complete in isolated track; no main source/plan edits; no candidate activation.
**Baseline:** run stamp `20261225-181422`; `fantasy_projections/subagent_work/fantasy-projections-baseline-goal-corrective-d-20261225-181422`; source tree SHA-256 `06697e766a6374be93e3655c5ffb99e4ddad8584ca7fd5cb6f9cc7c8a43f36dd`; plan SHA-256 `6cc08c85175fe881e3dec80a80f9b50f1386d06a0ad0868242137db95885d178`.
**Track:** `fantasy_projections/subagent_work/fantasy-projections-track-goal-corrective-d35-20261225-181422`.
**Focused patch:** `implementation/goal-corrective-d35-patch-20261226-024806.diff` (SHA-256 `6612704ee08a2331f6178b10f6882eab7bb84416fb1287e6b4f14ce5a53bd99f`; 4 changed files).

## 1. Scope and defect fixed

Before D35, `sources.load_archive` marked every played row whose game had any `game_events` row as `disciplineVerified=True` unless a recognized technical subtype appeared. A two-player played box with a single first-quarter timeout therefore certified both players as verified zero technical/flagrant fouls. The same path double-counted an exact repeated flagrant action, ignored `team_id` event-side attribution, and accepted literal duplicate/conflicting action delivery. Separately, the archive event loop used the raw Parquet `period` value for quarter/period-count extraction and closing accumulation; all-string period `"1"` raised `TypeError: '<' not supported between instances of 'str' and 'int'` in the quarter path, while direct `ClosingAccumulator.add` accepted `4.9` as period 4 after `int(4.9)` truncation.

Reproduction probe (synthetic fixtures only; run from baseline and track roots with pinned Python and `PYTHONPATH=.`):

```bash
OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 NUMEXPR_NUM_THREADS=2 \
PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=. \
/home/aether/Documents/fantasy/fantasy-projections/fantasy_projections/.venv/bin/python \
  /tmp/opencode/d35-probe.py
```

Before (baseline):

```json
{
  "timeout": {"p1": {"disciplineVerified": true, "tf": 0, "ff": 0, "reason": null},
              "p2": {"disciplineVerified": true, "tf": 0, "ff": 0, "reason": null}},
  "duplicate_flagrant": {"p1": {"disciplineVerified": true, "ff": 2, "disciplineReason": null}},
  "team_mismatch": {"p1": {"disciplineVerified": true, "ff": 1, "disciplineReason": null}},
  "string_period": {"status": "error", "error": "TypeError: '<' not supported between instances of 'str' and 'int'"},
  "period_4_9": {"periodsSeen": [1, 2, 3, 4], "gameReasons": []},
  "resolver": {"rowDisciplineVerified": true,
               "disciplineWeighted": {"scoringStatus": "verified_complete", "authoritativeFpts": 0.0, "provisionalFpts": 0.0},
               "nonDisciplineWeighted": {"scoringStatus": "verified_complete", "authoritativeFpts": 0.0}}
}
```

After (track):

```json
{
  "timeout": {"p1": {"disciplineVerified": false, "tf": 0, "ff": 0, "reason": "missing_period_4", "reasons": ["missing_period_4", "missing_period_coverage"]},
              "p2": {"disciplineVerified": false, "tf": 0, "ff": 0, "reason": "missing_period_4", "reasons": ["missing_period_4", "missing_period_coverage"]}},
  "duplicate_flagrant": {"p1": {"disciplineVerified": true, "ff": 1, "disciplineReason": null}},
  "team_mismatch": {"p1": {"disciplineVerified": false, "ff": 0, "disciplineReason": "team_attribution_mismatch"}},
  "string_period": {"status": "ok", "players": 2, "closingStatus": "reconciled", "disciplineVerified": true, "quarterVerified": "verified"},
  "period_4_9": {"periodsSeen": [1, 2, 3], "gameReasons": ["invalid_period", "missing_period_4"]},
  "resolver": {"rowDisciplineVerified": false,
               "disciplineWeighted": {"scoringStatus": "provisional_unverified_discipline", "authoritativeFpts": null, "provisionalFpts": 0.0},
               "nonDisciplineWeighted": {"scoringStatus": "verified_complete", "authoritativeFpts": 0.0}}
}
```

Implemented:

- Replaced event-presence discipline certification in `sources.load_archive` with an explicit positive-completeness and attribution decision. Discipline is verified only when the event schema is complete, all event periods and structure are valid, all events are source-reconciled (`matches_box_score is True`), all four regulation periods and the Q4 window-start score are present, event/box final score and per-player quarter shooting reconcile, event-credited period count totals match every played box row, and all technical/flagrant events have unambiguous source action identity, actor attribution and team attribution. Otherwise `disciplineVerified=False`, counts from disputed events are withheld, and explicit reason codes are attached to every played row.
- Added deterministic source-action-identity deduplication/conflict handling: exact repeated delivery is counted once; conflicting content under one identity is order-independent and withholds discipline authority; distinct action IDs count as distinct legitimate fouls.
- Added event-side (`team_id`/`event_team_id`) and actor-team (`actor_team_id`/`player_team_id`/`person_team_id`) validation against each other and the box-score player team; a Team 2 event naming a Team 1 box-score player is rejected.
- Added single-point period normalization/validation for archive play-by-play and direct `ClosingAccumulator.add`: approved representations are positive integers 1..20, integral finite floats and canonical bare-integer strings (`"1"`); Boolean, fractional, nonpositive, nonfinite, non-integer and nonpositive/unparseable values are rejected with diagnostic evidence, and `>20` is `unsupported_period`. Invalid-period events are not shared with quarter/closing/count extraction, cannot satisfy the period-4 check, and cannot certify discipline; valid box rows remain under the established import policy.

## 2. Changed files

| Path | Change |
| --- | --- |
| `fantasy_projections/closing.py` | Added `MAX_SUPPORTED_PERIOD`, `normalize_period`, `unsupported_period` integrity reason, early rejection of malformed periods in `ClosingAccumulator.add`, and `ClosingAccumulator.completeness_reasons` for independent event-feed completeness. |
| `fantasy_projections/sources.py` | Added discipline evidence constants/helpers, event-schema/period/dedup/attribution/completeness evaluation in `load_archive`, additive per-row `disciplineVerified`/`disciplineReason`/`disciplineEvidence`, and normalized period sharing. |
| `fantasy_projections/test_d35_discipline_evidence.py` | New 12-test focused regression module covering the full D35 discipline/attribution/period checklist and refresh/historical/resolver integration paths. |
| `fantasy_projections/test_periods.py` | Two-line fixture repair in `add_full_count_game` so its synthetic period 3/4 markers carry the prior `home_score=2`; previously the fixture's decreasing score stream certified discipline under the old presence-only rule, and the repaired coherent feed preserves the test's backdated-observation intent. |

No schema migration/table/column change was added. No main source, plan, DB or other-track files were edited.

## 3. Implementation contract

- **Discipline evidence version:** `sources.DISCIPLINE_EVIDENCE_VERSION = "discipline-evidence-1"`.
- **Additive row fields** (only on played archive rows produced by `load_archive`):
  - `disciplineVerified: bool` — unchanged field name/meaning, now strictly evidence-gated.
  - `disciplineReason: str | null` — first sorted reason code when unverified; `null` when verified.
  - `disciplineEvidence: dict` — `version`, `status` (`verified|unverified`), `verified`, `reasons`, `feedReasons`, `attributionReasons`, `eventCount`, `duplicateEventsIgnored`, `conflictingActionIdentities`, `schemaComplete`, `missingColumns`, `boxEvidenceRetained: true`.
- **Positive completeness criteria:** `game_events` schema contains `game_id, person_id, period, action_type, sub_type, shot_value, is_field_goal, shot_result, pts, description, time, home_score, away_score, matches_box_score, home_team_id, away_team_id` plus at least one of `action_id|action_number`; every game has events; `home_team_id`/`away_team_id` valid and distinct; normalized periods structurally valid with all 4 regulation periods; no closing structural/score/shot/box reasons (`missing_events`, `event_not_box_reconciled`, `invalid_period`, `unsupported_period`, `duplicate_events`, `out_of_order_events`, score/shot/box mismatch, etc.); final box score, shot mismatch set empty, box team ids and box play/OT period consistency; event-credited `oreb/dreb/ast/stl/blk/tov` totals equal each played box row. Missing/failed criteria yield `missing_event_schema`, `missing_events`, `missing_event_teams`, `invalid_period`, `unsupported_period`, `incomplete_period_evidence` (legacy reason only when needed; period failures are now explicit), `missing_box_score`, `period_count_total_mismatch`, `invalid_rebound_credit`, etc.
- **Discipline event classification/attribution:** `action_type` lowercased/trimmed `"foul"`; `sub_type` starting `"flagrant"` is a flagrant count; `sub_type == "technical"` with `"t.foul"` in description is a technical count; `double technical`, `hanging technical`, `non-unsportsmanlike technical`, or `technical` without player `T.FOUL` evidence sets `ambiguous_technical_foul` and withholds verification. Counts require nonempty actor present in the played box, a valid box team among the event home/away teams, and agreement of optional event-side and actor-team fields with the box team (missing event-side/actor fields are acceptable only when the independent box-team cross-check resolves attribution). Reasons include `missing_action_identity`, `conflicting_action_identity`, `missing_actor_attribution`, `unknown_actor_attribution`, `missing_team_attribution`, `team_attribution_mismatch`, `ambiguous_technical_foul`. Disputed/conflicted fouls grant no count credit.
- **Action identity:** canonical `(action_id|action_number, canonical value)` preferring `action_id`; exact duplicate content fingerprint is idempotently ignored before period/closing/discipline ingestion; same identity with differing content marks conflict in `conflictingActionIdentities` and is order-independent.
- **Period contract:** `closing.normalize_period(value) -> (period_int, None) | (None, reason)`. Approved: non-Boolean integer 1..20; finite integral float 1.0..20.0; canonical bare decimal positive integer string (`"1"`, `" 1 "`, `"01"` normalized). Rejected: Boolean, `None`, fractional, nonpositive, nonfinite, other strings/types -> `invalid_period`; integer value `>20` -> `unsupported_period`. `load_archive` normalizes each event period once and shares the normalized int with closing/quarter/period-count extraction; `ClosingAccumulator.add` validates direct callers identically, early-returns invalid-period events from closing/quarter effects, and keeps them out of `periodsSeen`. Malformed period evidence adds `invalid_period`/`unsupported_period` to closing evidence and withholds discipline and affected quarter/period-count features while boxing remains.
- No database migration; additive dictionary fields serialize through the existing appearance revision body. Existing legacy rows without `disciplineEvidence` remain readable and unchanged.

## 4. Verification commands and results

All commands used pinned Python `/home/aether/Documents/fantasy/fantasy-projections/fantasy_projections/.venv/bin/python` with `OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 NUMEXPR_NUM_THREADS=2 PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=.` from the track root.

- `python -m py_compile fantasy_projections/sources.py fantasy_projections/closing.py fantasy_projections/test_d35_discipline_evidence.py fantasy_projections/test_periods.py` → `PY_COMPILE_OK`.
- `python -m unittest fantasy_projections.test_d35_discipline_evidence -v` → **12 tests, 12 pass (`OK`)**.
- Related existing modules:
  - `python -m unittest fantasy_projections.test_periods fantasy_projections.test_closing_evidence fantasy_projections.test_final_coverage` → **44 tests, 44 pass (`OK`)**.
  - `python -m unittest fantasy_projections.test_form` → **57 tests, 57 pass (`OK`)**.
  - `python -m unittest fantasy_projections.test_import_integrity` → **14 tests, 13 pass, 1 existing skip (`OK (skipped=1)`)**.
  - `python -m unittest fantasy_projections.test_grading_consumers fantasy_projections.test_replay_origin` → **39 tests, 39 pass (`OK`)**.
- Total focused/affected tests run: 166 (`12 + 44 + 57 + 14 + 39`; 1 existing skip). Full suite was intentionally not run per dispatch brief.
- Patch verification on a fresh baseline copy: `git apply --check implementation/goal-corrective-d35-patch-20261226-024806.diff` → exit 0 (silent), then `git apply` + `diff -r --exclude=__pycache__` against track → `DIFF_MATCH_OK`.
- Main DB SHA-256 remained `f548e75e8bcf843764383670bcb01f878059915d5e4576bc40f0d13901cf01b3`; main backup SHA-256 remained `0b3f8b7a8205bc03312904da81fcfafc675606450a8d447ca5ff39330f621987`.

## 5. Regression coverage

| Assignment case | Covered by |
| --- | --- |
| Two-player played box + one first-quarter timeout cannot certify zeros | `test_incomplete_timeout_feed_cannot_certify_discipline_zeros`; probe before/after |
| Missing event schema keeps box/independent period/closing evidence, discipline unverified with reason | `test_missing_event_schema_keeps_box_and_independent_features` |
| Ambiguous double/team technicals unverified | `test_ambiguous_double_and_team_technicals_are_unverified` |
| Exact repeated flagrant same action identity counts once, requires completeness | `test_duplicate_action_delivery_counts_once_and_conflicts_withhold` |
| Conflicting content under one identity in both row orders withholds authority | `test_duplicate_action_delivery_counts_once_and_conflicts_withhold` |
| Distinct legitimate fouls with different action IDs count distinctly | `test_distinct_action_ids_count_distinct_legitimate_fouls` |
| Matching attribution, explicit Team 2/Team 1 contradiction, event-side vs actor-team distinction, missing attribution without cross-check | `test_event_side_and_actor_team_attribution_semantics` |
| Supported complete feed with and without player foul (flagrant/technical) verifies counts/zeros | `test_complete_feed_verifies_zero_and_player_foul_counts` |
| Normal archive-to-resolver path keeps discipline-weighted provisional and keeps non-discipline scoring authoritative | `test_archive_to_resolver_keeps_discipline_weighted_provisional`; probe resolver output |
| String period policy (`"1"`), normal quarter 1, valid overtime, fractional/Boolean/nonpositive/nonfinite/unsupported direct accumulator rejection; 4.9 cannot satisfy period 4 | `test_period_validation_direct_accumulator_strings_overtime_and_rejects` |
| Archive loader string period does not throw; quarter/closing/period counts remain valid | `test_loader_string_period_does_not_throw_and_verifies_complete_feed` |
| Malformed periods in intact game preserve box, reject affected quarter/period/closing features and discipline | `test_loader_malformed_periods_reject_features_and_preserve_box` |
| Refresh and historical closing extraction callers both handle string/malformed periods | `test_refresh_and_historical_closing_callers_both_handle_periods` |

## 6. Limitations, handoff and merge instructions

- **Dependencies/order:** D35 owns shared `sources.py` archive event/discipline logic and `closing.py` period validation. Per roadmap, integrate **D33 → D34 → D35 → D35b/D31**, then rerun archive completeness and scoring-authority checks. `sources.py` is shared with D34/D34b/D36; merge hunks at function level, preserving D33/D34 validation/dedup contracts and D34b/D36 parser/injury paths (this patch does not touch report parsing, injury paths or Sleeper code).
- **Shared-file collision points:**
  - `sources.py`: new helpers/constants immediately above `load_archive`; the `game_events` stream projection and event loop inside `load_archive`; post-`reconcile_box` discipline assignment block; additive row keys `disciplineReason`/`disciplineEvidence`. D34's canonical archive payload should include these additive fields (or explicitly define compatibility) when canonicalizing revision identity; D35b's `final_coverage.reconcile_row` should use `disciplineReason`/`disciplineEvidence` provenance when reconciling changed corrections. D35 sets `disciplineVerified=True` only for complete feeds; legacy rows with existing discipline fields are untouched until rewritten.
  - `closing.py`: `PERIOD_INTEGRITY_REASONS`, new `normalize_period`/`MAX_SUPPORTED_PERIOD`, early invalid-period return in `ClosingAccumulator.add`, new `completeness_reasons` method.
  - `test_periods.py`: two-line synthetic score-coherence fixture repair in `add_full_count_game` (period 3/4 markers `home_score=2`). Other tracks editing `test_periods.py` should preserve those two values; no assertion change was needed.
- **Coordinator checks to rerun:** D33/D34/D34b/D35b/D31 fixtures together, archive completeness/period/closing audit and scoring-authority checks, `test_periods`, `test_closing_evidence`, `test_final_coverage`, `test_form`, `test_import_integrity`, `test_grading_consumers`, `test_replay_origin`, `test_d35_discipline_evidence`, then full suite in a loopback-capable runner.
- **Portable reproduction command** (track or integrated source, synthetic only; timeout fixture must be unverified):
  ```bash
  cd <track-or-integrated-root>
  OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 NUMEXPR_NUM_THREADS=2 \
  PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=. \
  /home/aether/Documents/fantasy/fantasy-projections/fantasy_projections/.venv/bin/python \
    -m unittest fantasy_projections.test_d35_discipline_evidence -v
  ```
- **Limitations:** no real local `game_events` Parquet archive is present in this workspace (`data` has no raw PBP/event files), so verification is synthetic contract-only; real archive completeness/attribution behavior remains unverified on real data. This patch does not change scoring defaults, candidate activation, refresh behavior or the main DB; strict full-suite verification remains for the integration coordinator. Baseline/track copies may contain pre-existing `__pycache__`; only track source changes are in the patch.

Only this report (`implementation/goal-corrective-d35-complete-discipline-evidence-20261226-024806.md`) and patch (`implementation/goal-corrective-d35-patch-20261226-024806.diff`) were written outside the isolated track; no main source, plan, DB, frozen baseline or other-track edits were made.
