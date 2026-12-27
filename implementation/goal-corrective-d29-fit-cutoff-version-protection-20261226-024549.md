# D29 — Protect the exact versions consumed at artifact fit cutoffs

**Assignment:** D29 (corrective goal after the C merge; [roadmap](../plan/next-model-improvements.md), [dispatch brief](goal-corrective-d-dispatch-brief-20261225-181422.md)).
**Status:** implementation complete in isolated track; no main source/plan edits; no schema migration; no candidate activation.
**Baseline:** `fantasy_projections/subagent_work/fantasy-projections-baseline-goal-corrective-d-20261225-181422`, run stamp `20261225-181422`, source tree SHA-256 `06697e766a6374be93e3655c5ffb99e4ddad8584ca7fd5cb6f9cc7c8a43f36dd`, plan SHA-256 `6cc08c85175fe881e3dec80a80f9b50f1386d06a0ad0868242137db95885d178`.
**Track:** `fantasy_projections/subagent_work/fantasy-projections-track-goal-corrective-d29-20261225-181422`.
**Focused patch:** `implementation/goal-corrective-d29-patch-20261226-024549.diff` (SHA-256 `3cc97d66dbba932c08671819149e1fcb15cd6b32fa33e701c68ac2b0c2b059f5`; 2 changed files).

## 1. Scope and defect fixed

Before D29, `collect_protection_pins` converted an artifact's fit cutoff to a date-only value and added an as-of pin at `YYYY-MM-DDT23:59:59+00:00` (artifact availability was also a separate unlabelled-date pin). For an artifact fit at `2026-12-04T12:00:00Z`, that rounded pin protected the later same-day correction rather than the version consumed at noon: the pin at 23:59:59 was outside the `[09:00, 16:00)` validity interval of the 09:00 revision, so dry-run showed it as eligible and applied compact-input expiry deleted it. An exact fit replay at noon then returned `expired`. External predeclarations using date-only cutoffs had the same inclusive-day gap for subsecond timestamps after 23:59:59, and artifacts without source/member identity gave no protection-limit report.

Expected/after: protect the exact fit-information cutoff (or exact UTC end of an inclusive date-only UTC day, `T23:59:59.999999+00:00`) and any precise retained member version references; keep artifact availability, fit and component cutoffs independently attributable; protect the fitted 09:00 member while ordinary unreferenced history can still be reclaimed; report explicit protection limits when old artifacts lack member/source identity.

Exact reproduction probe command (temporary `/tmp/opencode/d29-probe.py`, removed after verification; run from `fantasy_projections/subagent_work` with pinned Python and `PYTHONPATH` set to the baseline or track copy; temp SQLite DB with `g1/p1` appearance revisions at Dec 2 00:00 (10), Dec 4 09:00 (20), Dec 4 16:00 (30), a `calibration` artifact with `fit_cutoff="2026-12-04T12:00:00+00:00"` and `available_at="2026-12-06T00:00:00+00:00"`, then `resolve_at` at noon, `collect_protection_pins`, dry-run and applied `expire_compact_inputs(retention_days=1, now="2026-12-25T00:00:00+00:00")`, and `resolve_at` at noon again):

```bash
OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 NUMEXPR_NUM_THREADS=2 \
PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=fantasy-projections-baseline-goal-corrective-d-20261225-181422 \
/home/aether/Documents/fantasy/fantasy-projections/fantasy_projections/.venv/bin/python /tmp/opencode/d29-probe.py
```

Before (baseline):
```text
BEFORE_STATUS available 2026-12-04T09:00:00+00:00 20 d714510164c41c987d3407fc959143baeec7f1eac8faf4569ab8bd572055abc2
FIT_PINS [('2026-12-04T23:59:59+00:00', 'artifact_fit_cutoff', '2026-12-05'), ('2026-12-06T00:00:00+00:00', 'artifact_available_at', '2026-12-07')]
SUMMARY_REASONS {"artifact_available_at": 1, "artifact_fit_cutoff": 1}
DRY_PROTECTED [] ELIGIBLE ['2026-12-02T00:00:00+00:00', '2026-12-04T09:00:00+00:00']
APPLIED_EXPIRED 2
REMAINING []
AFTER_STATUS expired None None None
```

After (track):
```text
BEFORE_STATUS available 2026-12-04T09:00:00+00:00 20 d714510164c41c987d3407fc959143baeec7f1eac8faf4569ab8bd572055abc2
FIT_PINS [('2026-12-04T12:00:00+00:00', 'artifact_fit_cutoff', '2026-12-05'), ('2026-12-04T12:00:00+00:00', 'artifact_max_input_availability', '2026-12-05'), ('2026-12-06T00:00:00+00:00', 'artifact_available_at', '2026-12-07')]
SUMMARY_REASONS {"artifact_available_at": 1, "artifact_fit_cutoff": 1, "artifact_max_input_availability": 1}
DRY_PROTECTED ['2026-12-04T09:00:00+00:00'] ELIGIBLE ['2026-12-02T00:00:00+00:00']
APPLIED_EXPIRED 1
REMAINING [('2026-12-04T09:00:00+00:00',)]
AFTER_STATUS available 2026-12-04T09:00:00+00:00 20 d714510164c41c987d3407fc959143baeec7f1eac8faf4569ab8bd572055abc2
```

Observed vs expected: baseline observed the 09:00 consumed revision as eligible and deleted it, returning `expired` at the fit cutoff; expected and observed after the fix is that dry-run marks the 09:00 revision protected by `artifact_fit_cutoff`, applied expiry removes only the unreferenced Dec 2 revision, and replay at the exact fit cutoff (and its offset-equivalent instant) returns the same available row and `bodySha256`. The simple no-inputs artifact also reports `artifact_without_member_source_identity` as a protection limit.

Implemented in `input_retention.py`:

- Exact cutoff handling: full timestamps pin the exact canonical UTC instant (offset spellings collapse to one instant); date-only inputs preserve the documented inclusive whole-UTC-day policy using the last representable microsecond (`T23:59:59.999999+00:00`), closing the subsecond gap for artifact cutoffs, fit metadata, manifest cutoffs and origin/date fields.
- Artifact fit-information cutoff selection prefers an exact cutoff over a date-only proxy: fit-manifest `fitInformationCutoff`/`trainingCutoff`, then payload `fitMetadata`/`replayProvenance`/`selectionGate`/metadata blocks, then envelope/record `fitCutoff`. Artifact availability, fit, max input availability, calibration cutoff, per-role `artifactCutoffs`, fit split `fitCutoffs` and selection/refit component cutoffs each get separate reason labels and dedup keys; pin records carry `dateOnly`, `rawAt` and `componentRole`.
- `maxInputAvailability` is bounded by the fit-information cutoff: a stale coarse envelope-derived bound that exceeds an exact fit cutoff is rejected as a post-fit protection pin with explicit `artifact_component_cutoff_after_fit_cutoff` limit instead of protecting a later correction.
- Retained member version references: fit-manifest `inputs`/`fitInputs`/`consumedInputs`/components and explicit artifact/manifest reference containers (`inputRetentionPins`, `protectionPins`, `retainedVersionReferences`, `retainedVersions`, `versionReferences`, `sourceVersionReferences`, `consumedVersionReferences`, `compactInputPins`, `memberVersionPins`, `versionPins`, etc.) are mapped to compact-input descriptors (`appearance`, `team_game`, `role_events`, built-in/discovered feature revision tables, schedule) and emitted as exact pins (`artifact_member_version_pin` / `manifest:memberVersionPin` / `input_manifest:memberVersionPin`). Fit-manifest input pins after the fit cutoff or date-only member approximations are not used as precise pins and are counted as unresolved limits.
- Structured protection limits (`pins["limits"]`, `pins["summary"]["protectionLimits"]`/`protectionLimitDetails`, `expire_compact_inputs` output `protectionLimits`/`protectionLimitCount`, `compact_input_coverage` `protectionLimits`) report old/legacy artifacts without member source identity, incomplete/unresolvable member references and manifests without retained member version references. Legacy artifacts still protect versions active at their dated cutoff.
- Opt-in behaviour, dry-run read-only guarantee, transaction/savepoint, expiry audit (`compact_input_expirations`, `source_revision_expirations`, `input_retention_runs`) and ordinary reclamation of unreferenced histories are unchanged.

## 2. Changed files

| Path | Change |
| --- | --- |
| `fantasy_projections/input_retention.py` | Exact fit-information/date-only-inclusive/component cutoff pins, separate cutoff reasons/dedup, precise retained member version pin extraction from artifacts and external predeclarations, structured protection limits and summary/output fields; existing protection/expiry/audit behaviour preserved. |
| `fantasy_projections/test_d29_fit_cutoff_protection.py` | New 6-test focused regression module (unittest) covering exact noon reproduction, offset instant, date-only subsecond edge, later calibration/component cutoffs, precise member pins, old artifacts/legacy limits, external predeclaration exact/date-only/refs/limits and CLI dry-run integration. |

No fixtures, schema, migrations or other source files were changed. No main source, plan, DB, backup, baseline or other-track files were edited.

## 3. Implementation contract

- **Cutoff pin semantics:** `_add_cutoff_pin`/`_record_timestamp_pin` add an as-of pin at the exact parsed UTC instant for full timestamps (`rawAt` retained, `dateOnly=false`, `dateBound=next UTC date`) or at `YYYY-MM-DDT23:59:59.999999+00:00` for date-only text (`dateOnly=true`, `dateBound=next UTC date`). Equivalent offsets (`2026-12-04T07:00:00-05:00` = `2026-12-04T12:00:00+00:00`) canonicalize to one UTC instant.
- **Separate cutoff reasons:** existing `artifact_fit_cutoff` and `artifact_available_at` reasons are preserved. New reasons are `artifact_max_input_availability`, `artifact_calibration_cutoff`, `artifact_component_cutoff:<role>` (from manifest `artifactCutoffs`), `artifact_component_cutoff:fitCutoffs.<key>` (from calibration/fit manifests), `artifact_component_cutoff:<selectionCutoff|releaseCheckStart|deploymentRefitCutoff|deploymentRefitThrough>`, `artifact_member_version_pin`, `manifest:memberVersionPin` and `input_manifest:memberVersionPin`. As-of dedup includes the reason so distinct cutoffs at one instant remain separately attributable; pin dicts add `dateOnly`, `rawAt`, `componentRole`.
- **Fit-information cutoff precedence:** exact timestamp candidates are preferred over date-only candidates; order is fit-manifest `fitInformationCutoff`/`fitInformationCutoffValue`/`trainingCutoff`, payload metadata blocks (`fitMetadata`, `replayProvenance`, `selectionGate`, `selectionGate.fitManifest`, `fitResult`, diagnostics), envelope fit-information fields, then record/envelope `fitCutoff` (including legacy `validation:`/`form_hmm:`/`closing_model:` parsing). A date-only fit cutoff is only used when no exact fit-information cutoff exists.
- **Member version reference contract:** entries may be canonical provenance entries (`source`/`revisionId`/`availableAt`/`knownFrom`, e.g. `source="appearances"` with `gameId`/`playerId`), source aliases (`appearances`, `teamGames`, `roleEvents`, `advancedStats`, `opportunityFeatures`, `closingEvidence`, `schedule`, etc.), or explicit pin entries with `kind`/`compactInputKind`/`revisionKind`/`sourceKind`, `entityKey` (or entity columns), and `versionKey`/`knownFrom`/`availableFrom`/`validFrom`/`version`/`availableAt`. Entity tuples must match the descriptor's `entityColumns`; version timestamps must parse exactly, `dateOnly=true` member references are not promoted to exact pins, and fit-manifest input versions after the resolved fit cutoff are rejected (`member_version_after_fit_cutoff`). Unresolved reasons recorded in limits include `unknown_compact_input_kind`, `missing_member_entity_identity`, `missing_member_version_identity`, `date_only_member_version_not_exact`, `invalid_member_version_timestamp`, `member_version_after_fit_cutoff` and `missing_compact_input_kind`.
- **Protection limit codes:** `artifact_without_member_source_identity` (legacy flag indicates legacy rows), `artifact_fit_cutoff_unavailable`, `artifact_member_version_pins_unavailable`, `artifact_member_version_pins_partial`, `artifact_component_cutoff_after_fit_cutoff`, `manifest_without_member_version_references`, `manifest_member_version_pins_unavailable`, `manifest_member_version_pins_partial`. Limits are included in `pins["limits"]`, `pins["warnings"]`, `pins["summary"]["protectionLimits"]`/`protectionLimitDetails`, `expire_compact_inputs` output (`protectionLimits`, `protectionLimitCount`, `memberVersionPins`) and coverage output when `include_pins=True`.
- **Reuse by D30:** `collect_protection_pins(db, ...)`, `_row_protection(desc, row, candidate, pins)` and `expire_compact_inputs(...)` signatures and existing return keys are preserved; D30 advanced-feature pruning should call the same collector/row matcher to inherit exact fit/member protection and limit reporting.
- **No schema/migration:** no new tables, columns, indexes or migration version; existing `compact_input_pins`/audit/run tables reused unchanged (migration remains version `1`).

## 4. Verification commands and results

All commands used pinned Python `/home/aether/Documents/fantasy/fantasy-projections/fantasy_projections/.venv/bin/python` from the track root with `OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 NUMEXPR_NUM_THREADS=2 PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=.` unless noted.

- Static: `python -m py_compile fantasy_projections/input_retention.py fantasy_projections/test_d29_fit_cutoff_protection.py` → `PY_COMPILE_OK`.
- New focused regression: `python -m unittest fantasy_projections.test_d29_fit_cutoff_protection -v` → 6 tests, all pass (`OK`).
- Existing retention/UTC regression: `python -m unittest fantasy_projections.test_d29_fit_cutoff_protection fantasy_projections.test_input_retention fantasy_projections.test_retention_utc -v` → 32 tests, 31 pass, 1 existing skip (`test_restored_baseline_db_exceeding_snapshot_window`: frozen baseline DB not available in isolated track), 0 failures/errors.
- Closest related revision/artifact modules: `python -m unittest fantasy_projections.test_revision_store fantasy_projections.test_replay_origin` → 42 tests, all pass (`OK`).
- Read-only integration check on main DB (`sqlite3` `mode=ro`, aread-only `collect_protection_pins`): no errors; legacy main artifacts reported 6 `artifact_without_member_source_identity` limits with date-only fit pins at `2026-12-15T23:59:59.999999+00:00` and `2026-12-17T23:59:59.999999+00:00`; no writes performed.
- Patch verification: fresh baseline copy `/tmp/opencode/d29-applycheck`, `git apply --check /home/aether/Documents/fantasy/fantasy-projections/implementation/goal-corrective-d29-patch-20261226-024549.diff`, `git apply ...`, `diff -r /tmp/opencode/d29-applycheck <track>` → `APPLY_CHECK_OK`.
- Main DB SHA-256 unchanged `f548e75e8bcf843764383670bcb01f878059915d5e4576bc40f0d13901cf01b3`; main backup SHA-256 unchanged `0b3f8b7a8205bc03312904da81fcfafc675606450a8d447ca5ff39330f621987`. Baseline tree untouched.
- Cleanup: track `__pycache__` removed, temp probe/explore scripts and `/tmp/opencode/d29-applycheck` removed after verification.

## 5. Regression coverage

- `test_exact_fit_cutoff_protects_consumed_revision_and_reclaims_history`: Dec 2/Dec 4 09:00/16:00 revisions with noon Dec 4 fit cutoff; exact fit pin (not 23:59:59), dry-run protected version/reason, read-only dry-run, public CLI `maintenance --input-retention-days 1 --dry-run` integration, opt-in `ValueError` without retention days, applied expiry preserving 09:00 row/digest, unreferenced Nov history reclaimed, expiry audit rows, exact and offset `resolve_at` replay, coverage strictness and lost-evidence check.
- `test_offset_fit_cutoff_and_date_only_subsecond_inclusive_policy`: `2026-12-04T07:00:00-05:00` canonicalized to noon UTC; date-only `2026-12-04` pin at `T23:59:59.999999+00:00` protects a `23:59:59.500000` revision that old `T23:59:59` missed; expiry/replay verification.
- `test_later_calibration_and_component_cutoffs_stay_separate`: fit noon, later calibration 17:00 and `threshold_grid` component cutoff Dec 3 12:00 protect their respective revisions with distinct reasons (`artifact_fit_cutoff`, `artifact_calibration_cutoff`, `artifact_component_cutoff:threshold_grid`), zero deletions of protected history.
- `test_precise_member_version_pins_protect_fitted_member`: fit cutoff 18:00 plus direct `appearances` member reference at 09:00 (offset spelling) produces exact `(appearance, (g1,p1), 09:00)` pin, protects both the retained fitted member and fit-active correction while reclaiming unreferenced Dec 2 row, no limits.
- `test_old_artifacts_without_member_identity_report_limits`: legacy `validation:` payload through date-only and versioned artifact with empty inputs both report `artifact_without_member_source_identity` (legacy true/false, fitCutoff recorded), still protect active versions at their cutoffs, expose limits/warnings in dry-run output.
- `test_external_predeclaration_exact_dateonly_refs_and_limits`: external manifest exact `fitInformationCutoff`, date-only `calibrationInformationCutoff` subsecond edge, `artifactCutoffs` role cutoff and `retainedVersionReferences` for appearance plus discovered `opportunity_feature_revisions`; no limits when refs resolve; dry-run/applied preservation and expiry; old manifest without refs reports `manifest_without_member_version_references`.

## 6. Limitations, handoff and merge instructions

- **Dependency/order:** Merge D29 before D30 (roadmap merge order), then D30 must reuse `collect_protection_pins`/`_row_protection` for standalone advanced-feature prune/extract/legacy expiry so exact fit pins and protection limits apply uniformly. Only `fantasy_projections/input_retention.py` is modified; if D30 or another track edits `input_retention.py`, reconcile function-level hunks at `_add_as_of`/`_add_cutoff_pin`, `_scan_json_timestamp_fields`, `collect_protection_pins`, `_pin_summary` and `expire_compact_inputs` (all behavior additive; existing keys/signatures preserved).
- **Other D assignment contracts:** D01a/D12/D21/D23 producers may add exact fit-information cutoffs or retained version references to artifacts/manifests. D29 already reads `fitManifest.fitInformationCutoff`, payload `fitMetadata`/`replayProvenance` `fitInformationCutoff`/`fitInformationCutoffValue`, `fitManifest.inputs` and generic reference containers listed in §3. Coordinator should confirm producer field names/shapes; any new container name or entity-column mapping can be added minimally in `_VERSION_REFERENCE_CONTAINER_KEYS`/`_ENTITY_COLUMN_ALIASES`/`_SOURCE_KIND_ALIASES` without changing protection semantics.
- **Unresolved limitation / no real-data verification:** tests are synthetic temporary-database contract tests, not real evidence. Main DB artifacts are legacy/unversioned without retained member source identity; D29 reports 6 protection limits and can only protect versions active at their dated cutoffs. Precise member pins require artifacts/manifests that actually carry retained version references; no real authoritative fit artifact exists to verify. No candidate/activation change.
- **Coordinator checks to rerun:** `test_d29_fit_cutoff_protection`, `test_input_retention`, `test_retention_utc`, `test_revision_store`, `test_replay_origin`, plus full suite and the restored-DB maintenance dry-run/applied check after D29/D30 integration.
- **Portable reproduction command (integrated source):**
  ```bash
  cd <fantasy-projections-project>
  OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 NUMEXPR_NUM_THREADS=2 \
  PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=. \
  fantasy_projections/.venv/bin/python -m unittest \
      fantasy_projections.test_d29_fit_cutoff_protection.D29FitCutoffProtectionTest.test_exact_fit_cutoff_protects_consumed_revision_and_reclaims_history -v
  ```
  Expected: `Ran 1 test ... OK`, including dry-run protected version `2026-12-04T09:00:00+00:00` and after-expiry replay status `available` with unchanged `bodySha256`.

Only this report and `implementation/goal-corrective-d29-patch-20261226-024549.diff` were written in main `implementation/`; no main source, plan, DB, baseline or other-track edits were made.
