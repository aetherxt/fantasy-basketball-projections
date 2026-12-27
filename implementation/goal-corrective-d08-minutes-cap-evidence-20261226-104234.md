# D08 — Require origin-verified evidence for minutes-cap adjustments

- **Assignment:** D08 (corrective goal D; [dispatch brief](goal-corrective-d-dispatch-brief-20261225-181422.md), roadmap [`plan/next-model-improvements.md`](../plan/next-model-improvements.md) lines 65–69).
- **Status:** implementation complete in isolated track; no main source/plan edits; no candidate activation.
- **Baseline:** run stamp `20261225-181422`; `fantasy_projections/subagent_work/fantasy-projections-baseline-goal-corrective-d-20261225-181422`; source tree SHA-256 `06697e766a6374be93e3655c5ffb99e4ddad8584ca7fd5cb6f9cc7c8a43f36dd` (282 source files, all 282 hashes rechecked against the baseline manifest after verification: 0 mismatches); plan SHA-256 `6cc08c85175fe881e3dec80a80f9b50f1386d06a0ad0868242137db95885d178`.
- **Track:** `fantasy_projections/subagent_work/fantasy-projections-track-goal-corrective-d08-20261225-181422`.
- **Focused patch:** `implementation/goal-corrective-d08-patch-20261226-104234.diff` (SHA-256 `afe35be715f98dccf4eea0f4a34ef687508630e106f1961c4386143db634feb1`; 110,989 bytes; 5 changed files: 4 source/test edits + 1 new test module).

## 1. Scope and defect fixed

**Observed before (baseline).** `ml_minutes.load_role_event_cap_events` loaded every `role_events` row as a cap candidate, including legacy unmirrored rows with a claimed `knownFrom` and no observation/version identity (`verified=0`, `provenanceStatus=legacy_unverified_claim`, empty `observedAtRaw`). `find_applicable_cap` checked only game/player, `knownFromRaw <= origin` and effective/end dates; it had no authority distinction. It therefore applied a legacy 18-minute cap authoritatively, emitted `originKnownFromVerifiedContext=True`, truncated exposure draws to 18 minutes, and appended `|documented_cap_applied` source flags. A bare caller-supplied event or `known_caps` mapping was likewise treated as a verified/authoritative context, and `resolve_cap_for_case` had no way to reject caller caps for an authoritative run.

**Expected/after.** A claimed timestamp alone never confers verified context. Retained cap events are resolved through the C17 `role_events` revision contract (half-open `[availableFrom, availableUntil)` at the exact case origin, effective/end date range, revision validity and provenance classification). Only a retained revision with `verified=true`, `verified_publication` provenance/evidence quality, a revision ID, body SHA-256, an actual observed timestamp and a non-date-only availability start may apply an authoritative cap; its consumed cap identity is logged in exposure provenance, replay case records and the replay `capEvidence` summary. Unverified legacy claims (blank, date-only, documented claim, recorded observation, derived bound) are ignored with explicit reasons and identities, emit no verified-context flag, and leave the real consumer's draws unchanged. Explicit caller-supplied caps (`known_caps` or raw cap events) remain available only as clearly marked diagnostic adjustments (`authorityStatus=diagnostic_caller_supplied`, `diagnosticOnly=true`, `originKnownFromVerifiedContext=false`) and are rejected by `cap_authority_mode="authoritative"`, used by the public `minutes-replay` CLI.

**Reproduction probe.** Synthetic contract-only probe run from the baseline root and then from the track root. It creates a temporary SQLite DB with a legacy `role_events` row for game `g1` / player `p1`, cap 18.0, effective/end `2026-01-15`, claimed `knownFrom=2026-01-14T08:00:00+00:00`, no observation, and a case with origin `2026-01-14T12:00:00+00:00`. It uses an unfitted `MinutesBoostedCandidate(minimum_rows=1)` with `allow_unfitted_fixture=True` only to exercise the real draw consumer deterministically.

```python
# /tmp/opencode/d08-probe/mini.py (synthetic contract-only probe)
import json, sqlite3, tempfile
from pathlib import Path
from fantasy_projections import ml_minutes as mm, role_events

case = {"origin": "2026-01-14T12:00:00+00:00", "knownDateBound": "2026-01-14T12:00:00+00:00",
        "targetDate": "2026-01-15", "gameId": "g1", "playerId": "p1",
        "caseId": "probe|2026-01-14T12:00:00+00:00|2026-01-15|p1|g1"}
candidate = mm.MinutesBoostedCandidate(minimum_rows=1)
with tempfile.TemporaryDirectory(dir="/tmp/opencode/d08-probe") as tmp:
    db = Path(tmp) / "legacy.sqlite3"
    conn = sqlite3.connect(db)
    conn.execute("CREATE TABLE role_events (player TEXT, effective_date TEXT, event_type TEXT, known_from TEXT, body BLOB)")
    body = {"player": "p1", "type": "minutes_cap", "effectiveDate": "2026-01-15", "endDate": "2026-01-15",
            "gameId": "g1", "capMinutes": 18.0, "knownFrom": "2026-01-14T08:00:00+00:00"}
    conn.execute("INSERT INTO role_events VALUES (?,?,?,?,?)", ("p1", "2026-01-15", "minutes_cap", "2026-01-14T08:00:00+00:00", role_events.pack(body)))
    conn.commit(); conn.close()
    events = mm.load_role_event_cap_events(db)
    resolved = mm.resolve_cap_for_case(case, cap_events=events)
    kw = dict(draw_count=64, seed=777, include_period_profiles=False, allow_unfitted_fixture=True)
    uncapped = candidate.predict_exposure(case, **kw)
    capped = candidate.predict_exposure(case, cap_events=events, **kw)
    prov = capped["provenance"]["documentedCap"]
    print(json.dumps({"event": {k: events[0].get(k) for k in ("verified", "observedAtRaw", "provenanceStatus")},
                      "resolved": {k: resolved.get(k) for k in ("applied", "capMinutes", "originKnownFromVerifiedContext", "authorityStatus")},
                      "uncappedMaxGame": max(uncapped["gameMinutes"]), "cappedMaxGame": max(capped["gameMinutes"]),
                      "capFlagDraws": sum(1 for f in capped["sourceFlags"] if f.endswith("|documented_cap_applied")),
                      "documentedCap": {k: prov.get(k) for k in ("applied", "capMinutes", "authoritative", "originKnownFromVerifiedContext", "authorityStatus")}}, sort_keys=True))
```

Command (from the chosen root; pinned Python, `PYTHONPATH=.`):

```bash
OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 NUMEXPR_NUM_THREADS=2 \
PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=. \
/home/aether/Documents/fantasy/fantasy-projections/fantasy_projections/.venv/bin/python \
/tmp/opencode/d08-probe/mini.py
```

Before (baseline):

```json
{"capFlagDraws": 28, "cappedMaxGame": 18.0, "documentedCap": {"applied": true, "authoritative": null, "authorityStatus": null, "capMinutes": 18.0, "originKnownFromVerifiedContext": true}, "event": {"observedAtRaw": "", "provenanceStatus": "legacy_unverified_claim", "verified": false}, "resolved": {"applied": true, "authorityStatus": null, "capMinutes": 18.0, "originKnownFromVerifiedContext": true}, "uncappedMaxGame": 36.0}
```

After (track):

```json
{"capFlagDraws": 0, "cappedMaxGame": 36.0, "documentedCap": {"applied": false, "authoritative": false, "authorityStatus": "not_applied", "capMinutes": null, "originKnownFromVerifiedContext": false}, "event": {"observedAtRaw": "", "provenanceStatus": "legacy_unverified_claim", "verified": false}, "resolved": {"applied": false, "authorityStatus": "not_applied", "capMinutes": null, "originKnownFromVerifiedContext": false}, "uncappedMaxGame": 36.0}
```

**Implemented.** Reworked the `ml_minutes.py` cap loader/resolver/sampler evidence path: C17 sidecar/legacy loading with provenance/identity fields; shared half-open origin selection through `role_events.resolve_records`; strict authority eligibility; consumed identity hashing; explicit ignored-event evidence; diagnostic caller-cap separation; `cap_authority_mode` on `predict_exposure`, `predict`, `run_minutes_replay`, `resolve_cap_for_case`; provenance/status fields on exposure fixtures, replay case records, replay summaries, fit artifact payload, export-fixture metadata and CLI results; authoritative mode in `minutes-replay`. Propagated the exposure cap provenance through `ml_components.py` head/exposure summaries and `ml_components_a09d.py` arm exposure summary. Updated one existing raw-event assertion in `test_ml_minutes.py` to the new diagnostic semantics and added the focused regression module.

## 2. Changed files

| Path | Change |
| --- | --- |
| `fantasy_projections/ml_minutes.py` | +851/−92: cap evidence contract constants/helpers, C17-backed read-only loader, summary/policy helpers, origin-verified resolver and diagnostic caller-cap handling, consumed cap identity in sampler/provenance, replay summary/case records, fit serialization metadata, fixture/CLI outputs, self-check scenarios. |
| `fantasy_projections/test_d08_minutes_cap_evidence.py` | New focused regression suite (823 lines, 10 tests) covering the legacy reproduction, verified/unverified retained caps, origin boundaries, corrections, expiry/wrong identity, blank/date-only legacy rows, bare caller caps, replay/fit provenance, public CLI replay and composed draw output. |
| `fantasy_projections/test_ml_minutes.py` | +6/−1: `CapsAndTargetsTest.test_find_applicable_cap_origin_rules` now asserts a raw caller-supplied cap event is diagnostic (`originKnownFromVerifiedContext=false`, `authoritative=false`, `authorityStatus=diagnostic_caller_supplied`). |
| `fantasy_projections/ml_components.py` | +29/−1: copy `documentedCap`, `capEvidence`, `capAuthorityStatus`, `capEvidenceContractVersion` into `_head_contract_info`, current-simulator minutes exposure info and `_predict_components.obtain_exposure` info. |
| `fantasy_projections/ml_components_a09d.py` | +6/−0: copy `documentedCap` and `capAuthorityStatus` into the `_predict_case_arm` exposure summary. |

## 3. Implementation contract

- **Contract version:** `CAP_EVIDENCE_CONTRACT_VERSION = "d08-minutes-cap-evidence-1"` (exported in fit artifact payload, exposure provenance, replay/export/audit CLI results and `capEvidencePolicy`).
- **Authority modes/statuses:** `cap_authority_mode` ∈ `("auto", "authoritative", "diagnostic")`, default `"auto"`; invalid values raise `ValueError`. Authority statuses are `CAP_AUTHORITY_AUTHORITATIVE = "authoritative_verified_origin"`, `CAP_AUTHORITY_DIAGNOSTIC = "diagnostic_caller_supplied"`, `CAP_AUTHORITY_NOT_APPLIED = "not_applied"`. The public `minutes-replay` CLI passes `"authoritative"`.
- **Loader (`load_role_event_cap_events`):** read-only (`?mode=ro`) load of retained caps using C17 `role_events.load_version_rows` (sidecar versions plus unmirrored legacy rows) with a conservative legacy fallback; no DB writes. Each event carries `gameId`, `playerId`, `eventType`, `capMinutes`, `knownFromRaw`, `claimedKnownFromRaw`, `availableFromRaw`, `availableUntilRaw`, `observedAtRaw`, `recordedAtRaw`, `revisionId`, `bodySha256`, `provenanceStatus`, `evidenceQuality` (via `role_events.EVIDENCE_QUALITY_BY_PROVENANCE` with fallback), `availabilityBasis`, `source`, `legacy`, `legacyBlank`, `verified`, `retainedRevision=true`, `evidenceOrigin="retained_role_event_revision"`, `retainedStore="retained_role_event_store"`, `effectiveDate`, `endDate`, `note`, `authorityEligible`. Legacy rows are never authority-eligible.
- **Resolver (`find_applicable_cap` / `resolve_cap_for_case`):** retained events (`retainedRevision is True` or `evidenceOrigin == "retained_role_event_revision"`) are selected at the exact case `origin` (or `knownDateBound`) through `role_events.resolve_records` using the C17 half-open availability interval `[availableFrom, availableUntil)`: exact `availableFrom` applies; one second before is ignored as `known_after_origin`; exact `availableUntil` is superseded by the later revision. Effective-date semantics: `effectiveDate <= targetDate` and `(endDate absent or endDate >= targetDate)`; violations are ignored as `effective_after_target` / `cap_expired_before_target`. Wrong game/player, invalid/non-positive caps, missing/unparseable context, date-only evidence, date-only origin, unverified provenance and resolver non-selection are ignored with explicit reasons in `ignoredEvents` and bounded `ignoredEvidence` (revision ID, body hash, provenance/quality, verification flags, game/player/type, availability/observation timestamps).
- **Authority eligibility (`_retained_cap_evidence_eligible`):** requires `retainedRevision=true`, `verified=true`, `provenanceStatus`/`evidenceQuality == "verified_publication"`, non-empty `revisionId` and `bodySha256`, non-empty `observedAtRaw`/`observedAt`, and a non-empty, non-date-only availability start. An authoritative record additionally requires a non-date-only origin. Unverified retained evidence is never promoted; `unverifiedProvenanceCounts` counts ignored provenance classes.
- **Diagnostic caller caps:** `known_caps` mapping values and raw caller-supplied cap events (without retained revision metadata) remain available in `auto`/`diagnostic` mode as diagnostic adjustments with `source="caller_supplied_cap_event"` or `"caller_supplied_documented_cap"`, `authoritative=false`, `authoritativeApplied=false`, `diagnosticOnly=true`, `originKnownFromVerifiedContext=false`, `authorityStatus="diagnostic_caller_supplied"`, and assumption `caller_supplied_documented_cap_diagnostic_assumption`. In `"authoritative"` mode they are rejected (`diagnostic_caller_supplied_rejected` / `caller_cap_rejected_in_authoritative_mode`) with no draw change. If nothing applies: `applied=false`, `capMinutes=null`, `originKnownFromVerifiedContext=false`, `authoritative=false`, `authorityStatus="not_applied"`, `capIdentitySha256=null`, `consumedCapIdentity=null`, `diagnosticOnly=false`.
- **Consumed cap identity:** `capIdentitySha256` is `ml_replay.canonical_sha256(_json_safe(identity))` over `contractVersion`, `playerId`, `gameId`, `capMinutes`, `effectiveDate`, `endDate`, `targetDate`, `revisionId`, `bodySha256`, `availableFrom`, `availableUntil`, `observedAt`, `provenanceStatus`, `evidenceQuality`, `evidenceOrigin`, `retainedRevision`, `authoritative`, `diagnosticOnly`, `authorityStatus` (empty values omitted). Attached as `capIdentitySha256` and `consumedCapIdentity` on applied caps, exposure provenance, replay case records and replay `capEvidence.consumedCapIdentities`.
- **Sampler/provenance:** caps apply post-head to regulation/overtime draws as before (`regulation <= cap`, floor `min(MIN_POSITIVE_MINUTES, cap)`, overtime capped to remaining cap room); `sourceFlags` append `|documented_cap_applied` only on actually truncated draws; `capAppliedToDraws`/`capDrawCount` are recorded. Exposure provenance retains `documentedCap` plus additive fields `capEvidenceContractVersion`, `capAdjustmentStatus`, `capAuthorityStatus`, `authoritativeCapApplied`, `diagnosticOnlyCapAdjustment`, `consumedCapIdentity`, `authoritative`, `diagnosticOnly`, `originKnownFromVerifiedContext`, `capAssumption`.
- **Replay/CLI/fit/export:** `run_minutes_replay(..., cap_authority_mode="auto")` propagates the mode to main and paired candidates and returns `capEvidence` (`contractVersion`, `capAuthorityMode`, `statusCounts`, `authoritativeAppliedCases`, `diagnosticAppliedCases`, `consumedCapIdentities`, `consumedCapIdentityCount`, `ignoredCapEvidence`, `ignoredEventReasons`). Optional case records include compact `documentedCap`. `minutes-replay` CLI records `capEvidenceContractVersion`, `capEvidencePolicy`, `roleEventCapEvents` and `roleEventCapEvidence`; `minutes-audit-cases` records policy and evidence summary; `minutes-export-fixtures` records policy and updated gap note; `serialize_minutes_head` adds `capEvidenceContractVersion` and `capEvidencePolicy` (older artifacts remain readable; additive fields only). `summarize_role_event_cap_events` returns counts/provenance/revision IDs and per-event eligibility summary. `ml_components`/`ml_components_a09d` carry exposure `documentedCap`/`capAuthorityStatus` into head/exposure/arm summaries.
- **Schema/migrations:** none added. Existing `role_events`, `role_event_versions` and legacy schemas are read-only; DBs lacking optional tables yield no events/legacy fallback without mutation.

## 4. Verification commands and results

All commands run from the track root with the pinned Python and thread/bytecode environment from the brief. Focused module and closest related modules (not the full suite):

1. Static compile:
   ```bash
   OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 NUMEXPR_NUM_THREADS=2 \
   PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=. \
   /home/aether/Documents/fantasy/fantasy-projections/fantasy_projections/.venv/bin/python \
   -m py_compile fantasy_projections/ml_minutes.py fantasy_projections/ml_components.py \
   fantasy_projections/ml_components_a09d.py fantasy_projections/test_ml_minutes.py \
   fantasy_projections/test_d08_minutes_cap_evidence.py
   ```
   Result: exit 0, `COMPILE_OK`.
2. New focused module:
   ```bash
   ... -m unittest fantasy_projections.test_d08_minutes_cap_evidence -v
   ```
   Result: `Ran 10 tests in 2.672s` — `OK`.
3. Minutes + C17 role-event contract modules:
   ```bash
   ... -m unittest fantasy_projections.test_ml_minutes fantasy_projections.test_role_event_revisions
   ```
   Result: `Ran 40 tests in 34.162s` — `OK (skipped=1)`.
   Re-run after the final `_cap_evidence_quality` reuse edit together with D08:
   ```bash
   ... -m unittest fantasy_projections.test_d08_minutes_cap_evidence fantasy_projections.test_ml_minutes fantasy_projections.test_role_event_revisions
   ```
   Result: `Ran 50 tests in 25.674s` — `OK (skipped=1)`.
4. Replay module (closest consumer of `run_minutes_replay`/provenance):
   ```bash
   ... -m unittest fantasy_projections.test_ml_replay
   ```
   Result: `Ran 24 tests in 8.688s` — `OK`.
5. Minutes OOF module (cap scenario consumer):
   ```bash
   ... -m unittest fantasy_projections.test_ml_minutes_oof
   ```
   Result: `Ran 11 tests in 266.378s` — `OK`.
6. Component composition (closest consumers of `ml_components.py`):
   ```bash
   ... -m unittest fantasy_projections.test_ml_components
   ```
   Result: `Ran 32 tests in 6.211s` — `OK`.
7. A09d arm output (closest consumer of `ml_components_a09d.py`):
   ```bash
   ... -m unittest fantasy_projections.test_ml_components_a09d
   ```
   Result: `Ran 12 tests in 446.685s` — `OK`.
8. Patch verification on a fresh baseline copy:
   ```bash
   cp -a <baseline> /tmp/opencode/d08-applycheck
   cd /tmp/opencode/d08-applycheck
   git apply --check /home/aether/Documents/fantasy/fantasy-projections/implementation/goal-corrective-d08-patch-20261226-104234.diff
   git apply /home/aether/Documents/fantasy/fantasy-projections/implementation/goal-corrective-d08-patch-20261226-104234.diff
   diff -r -x __pycache__ /tmp/opencode/d08-applycheck/fantasy_projections \
     /home/aether/Documents/fantasy/fantasy-projections/fantasy_projections/subagent_work/fantasy-projections-track-goal-corrective-d08-20261225-181422/fantasy_projections
   ```
   Result: `git apply --check` printed nothing and exited 0; `git apply` exited 0; `diff -r -x __pycache__` exited 0 (identical to track). (The only unexcluded difference was the baseline copy's pre-existing/generated `__pycache__`, which is ignored by `make_patch.py`; the generated baseline `__pycache__` and `/tmp/opencode/d08-*` scratch directories were removed after verification.) Baseline source hashes: 282/282 manifest entries match.

## 5. Regression coverage

Mapped to the D08 checklist:

1. **Legacy 18-minute cap with no observation (roadmap reproduction)** — `LegacyCapReproductionTest.test_legacy_18_minute_cap_is_not_authoritative_and_draws_unchanged`: legacy row loads with `verified=false`, empty `observedAtRaw`, `legacy_unverified_claim`, `retainedRevision=true`, `authorityEligible=false`; resolved cap not applied (`capMinutes=null`, `originKnownFromVerifiedContext=false`, `authorityStatus=not_applied`, ignored `unverified_evidence=1` with revision ID in `ignoredEvidence`); real consumer draws identical to uncapped (`_exposure_digest`), no `documented_cap_applied` flags, `predict()` minutes draws/validation agree, DB byte hash unchanged.
2. **Verified observed retained cap** — `RetainedVerifiedCapTest.test_verified_observed_cap_applies_with_consumed_identity`: exactly at `availableFrom` applies authoritatively with `consumedCapIdentity` revision/body/hash, `capMinutes=18`, capped draws ≤18 vs uncapped >18, source flag count equals `capAppliedToDraws`, exposure/predict provenance and `validate_minutes_output` valid.
3. **Exact origin boundary under shared role contract** — same test: origin one second before `availableFrom` is ignored as `known_after_origin`, not applied, no verified flag; exact boundary included.
4. **Unverified recorded observation** — `test_unverified_observation_is_diagnostic_only_not_authoritative`: `recorded_observation` provenance is ignored (`unverified_evidence=1`, `unverifiedProvenanceCounts.recorded_observation=1`), draws unchanged, never authoritative.
5. **Future publication, expired cap, wrong game/player, effective-after-target** — `test_future_publication_ignored_and_expired_wrong_identity`: all five variants ignored with exact reason counters (`wrong_game=1`, `wrong_player=1`, `cap_expired_before_target=1`, `effective_after_target=1`, `known_after_origin=1`), draws unchanged.
6. **Later correction and revision intervals** — `test_later_correction_is_origin_selected_with_revision_identity`: earlier version selected before correction, one second before correction still selects old revision/body, exact correction boundary selects new revision (22.0) with its consumed identity; distinct revision IDs.
7. **Blank and date-only legacy evidence** — `test_blank_and_date_only_legacy_caps_are_ignored`: `legacy_unknown_time` and `legacy_unverified_date_only_claim` provenance, empty observation, `authorityEligible=false`, no application, ignored counters (`missing_or_unparseable_context=1`, `unverified_evidence=1`, `date_only_evidence_not_authoritative=1`), draws unchanged, DB hash unchanged.
8. **Bare caller-supplied cap (mapping and raw event)** — `CallerCapAndProvenanceTest.test_bare_caller_cap_is_diagnostic_and_authoritative_mode_rejects`: diagnostic applied in auto mode with `authorityStatus=diagnostic_caller_supplied`, `diagnosticOnly=true`, `originKnownFromVerifiedContext=false`, capped draws and consumed identity; `cap_authority_mode="authoritative"` rejects both mapping and raw events with ignored counters and returns uncapped draws.
9. **Minutes head / replay / fit / public CLI propagation** — `test_replay_and_serialized_fit_provenance`: `run_minutes_replay` over legacy events reports zero authoritative/diagnostic applied, ignored legacy evidence; over verified events with authoritative mode reports 1 authoritative case, consumed identity in summary and case record; `serialize_minutes_head` payload carries contract version and policy. `test_public_cli_replay_uses_authoritative_policy_and_logs_provenance`: public `ml_minutes.cli_command` `minutes-replay` against a legacy DB runs authoritative policy, reports `roleEventCapEvents=1`, `roleEventCapEvidence` counts, `capEvidence` zero applied and ignored provenance, writes output JSON with `capEvidencePolicy` and `caseRecords[0].documentedCap.applied=false`.
10. **Composed draw output propagation** — `test_composed_draw_output_propagates_cap_provenance`: `ComponentsCandidate.predict` through a capped fixture minutes head exposes `provenance.exposure.documentedCap` (`applied=true`, `authoritative=true`, `authorityStatus=authoritative_verified_origin`, consumed revision ID), `capAuthorityStatus=authoritative_verified_origin`, and capped `minutesDraws` ≤18.

## 6. Limitations, handoff and merge instructions

- **Dependencies and coordination.** Uses the C17 `role_events` contract already present in the frozen baseline (`load_version_rows`, `resolve_records`, `EVIDENCE_QUALITY_BY_PROVENANCE`, half-open availability, verified publication provenance). D08 does not require D02 or D06 code to apply; it coordinates authority field naming/reporting with **D02** (ml_features/source authority reporting) and **D06** (ensemble metadata authority/A10b producer handoff) through additive fields `documentedCap`, `capAuthorityStatus`, `capEvidenceContractVersion`, `capEvidencePolicy` and `consumedCapIdentity`. If D02/D06 alter authority reporting or ensemble metadata validation, keep these fields and rerun the composed tests below.
- **Shared-file collision points and recommended order.**
  - `ml_minutes.py` is D08's Own file. **D17** owns shared strict `ml_replay.load_artifact`/origin validation including minutes callers and may touch `ml_minutes.load_minutes_artifact`; D08 did not edit `load_minutes_artifact` (only additive fit payload metadata), so reconcile at function level if both patches touch the file, then rerun D08 tests and artifact-loading tests. No other roadmap assignment names `ml_minutes.py`.
  - `ml_components.py` shared edits: `_head_contract_info` (provenance copy ~line 210), `ComponentsCandidate._predict_current` (minutes exposure info ~line 2654) and `_predict_components.obtain_exposure` (~line 2789). These are additive dict-field insertions; reconcile with D06/A10b or D02 changes in the same functions.
  - `ml_components_a09d.py` shared edit: `_predict_case_arm` exposure summary (~line 7905), additive `documentedCap`/`capAuthorityStatus`.
  - `test_ml_minutes.py`: one changed assertion in `CapsAndTargetsTest.test_find_applicable_cap_origin_rules`; preserve the diagnostic semantics if another assignment edits this test.
  - New test module has no collision.
  - Recommended integration order: apply D08 onto the frozen baseline (or after C17-consistent baseline), then merge shared-consumer changes from D02/D06/D17 at function level; run targeted regressions after each merge.
- **Coordinator checks.** Run the full test suite; re-run D08 focused module plus the closest modules listed in §4 after any shared-file reconciliation; verify `ml_minutes.py` hunk placement and D17 `load_minutes_artifact` compatibility; verify public CLI `minutes-replay` still records authoritative policy and ignores legacy rows; confirm no main data/plan/DB changes and older artifacts remain loadable. Patch apply from the project root: `git apply implementation/goal-corrective-d08-patch-20261226-104234.diff` (preceded by `git apply --check`).
- **Portable reproduction command** (from an integrated source root, pinned Python/PYTHONPATH):
  ```bash
  OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 NUMEXPR_NUM_THREADS=2 \
  PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=. \
  /home/aether/Documents/fantasy/fantasy-projections/fantasy_projections/.venv/bin/python \
  -m unittest fantasy_projections.test_d08_minutes_cap_evidence -v
  ```
  Expected: 10 tests `OK`; legacy reproduction must report `resolved.applied=false`, `originKnownFromVerifiedContext=false`, `capFlagDraws=0`, and capped draws equal to uncapped draws.
- **Limitations.** All verification is synthetic/contract-only (fixtures and temporary SQLite databases under `/tmp/opencode/d08-*`); no network or real-data evidence was used. The frozen baseline DB has an empty real `role_events` table and no real verified cap publications, so real-data authority/activation evidence remains absent and no candidate activation is claimed. Older artifacts/DBs without sidecar tables remain readable via additive fields/legacy fallback; programmatic callers that want strict production gating must pass `cap_authority_mode="authoritative"` (as `minutes-replay` CLI does), because programmatic defaults remain `"auto"` to preserve explicit diagnostic cap scenarios.

Only this report and the focused patch were written in main `implementation/`; no main source, plan, database, backup, frozen baseline or other-track edits were made. Temporary scratch files under `/tmp/opencode/d08-*` and generated `__pycache__` directories were removed after verification.
