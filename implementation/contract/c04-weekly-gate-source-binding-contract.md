# C04 weekly Lock-In gate source-binding contract (C02/C03/C05/C06/C09/C24 handoff)

**Status:** implementation complete and synthetic contract-fixture verified on temporary read-only source stores; genuine independently verified prospective Lock-In decisions and matched candidate saved pre-tip forecast exports remain unavailable (`INDEPENDENT_SOURCE_UNAVAILABLE` / `weekly_reference_manifest_required`). No fixture counts toward real gates or activation.

**Versions:** contract `weekly-lockin-gate-source-binding-1`, reference manifest `weekly-lockin-evaluation-manifest-1`, candidate forecast export `weekly-lockin-candidate-forecasts-1`, canonical evaluation `weekly-lockin-canonical-evaluation-1`, summary binding `weekly-lockin-summary-binding-1`, resolver `weekly-lockin-source-resolver-1`.

Canonical module: `fantasy_projections/weekly_gate.py`. Public pipeline entry point: `ml_ensemble_a10b.evaluate_weekly_lock_in_events` (legacy bare event lists remain diagnostic-only arithmetic and can never set a real full pass/activation). CLI: `ml weekly-lockin-evaluate --input <reference-manifest.json> [--evidence-kind ...]` and `ml ensemble-fit --weekly-lockin-references <reference-manifest.json>`.

## 1. Versioned reference manifest (package events supply references only)

```json
{
  "manifestVersion": "weekly-lockin-evaluation-manifest-1",
  "contractVersion": "weekly-lockin-gate-source-binding-1",
  "evidenceKind": "real",
  "evaluationCutoff": "2026-12-15T00:00:00+00:00",
  "gradeCutoff": "2026-12-14T12:00:00+00:00",
  "sourceStore": {
    "kind": "sqlite_read_only",
    "path": "/path/to/frozen-source.sqlite3",
    "sha256": "<64-hex file SHA-256>",
    "rowHashes": {
      "decision:<decisionId>": "<64-hex>",
      "evidence:<decisionId>:<revision>": "<64-hex>",
      "snapshot:<league>:<roster>:<issuedAt>": "<64-hex>",
      "gradePayload:<decisionId>": "<64-hex>",
      "candidateForecast:<decisionId>:<gameId>": "<64-hex>"
    }
  },
  "candidate": {
    "candidateId": "candidate-id",
    "candidateVersion": "candidate-version",
    "artifactSha256": "<64-hex candidate artifact identity>",
    "fitInformationCutoff": "2026-12-01T00:00:00+00:00",
    "scoringVersion": "league-scoring-version",
    "pathModelVersion": "weekly-lockin-independent-2",
    "protocol": "paired_pretip_as_issued",
    "forecastExport": "/path/to/candidate-forecasts.json",
    "forecastExportSha256": "<64-hex file SHA-256 or canonical inline export SHA-256>"
  },
  "events": [
    {
      "referenceId": "optional-reference-id",
      "decisionId": "li_...",
      "evidenceRevision": 1,
      "evidenceRevisionId": "optional canonical decisionId:revision:rowSha256",
      "gradeRevisionId": "optional b07 resultIdentity",
      "evaluationCutoff": "optional event cutoff <= manifest cutoff",
      "gradeCutoff": "optional event grade cutoff <= event evaluation cutoff",
      "baselineForecastRef": {
        "snapshotIssuedAt": "optional exact decision forecastIssuedAt",
        "snapshotSha256": "optional exact canonical snapshot hash",
        "forecastIds": {"gameId": "saved snapshot forecastId"},
        "drawsSha256": {"gameId": "sha256 canonical float draw list"}
      },
      "candidateForecastRef": {
        "forecastIds": {"gameId": "candidate forecastId"},
        "rowHashes": {"gameId": "candidate row canonical hash"},
        "forecastSha256": "optional single/multi game candidate row hash"
      },
      "expected": {
        "scoreToBeat": 20.0,
        "baselinePBeatsScoreIfPlaysSelectedGames": 0.625,
        "candidatePBeatsScoreIfPlaysSelectedGames": 1.0,
        "actualWeeklyBest": 25.0,
        "beat": true,
        "savedEligibleGameIds": ["g1", "g2"],
        "gradedGameIds": ["g1", "g2"]
      }
    }
  ]
}
```

Manifest events are references only; raw evidence/outcome/probability fields (`pBeatsScoreIfPlaysSelectedGames`, `baselinePBeatsScoreIfPlaysSelectedGames`, `actualWeeklyBest`, `verifiedFinal`, `gradeStatus`, `sourceEvidenceId`, `contentSha256`, `payloadHash`, `verificationStatus`, `evidenceClass`, `authoritativeVerified`, `weekly`, `odds`, `gradingEvidence`, `result`/`results`) are rejected with `WEEKLY_GATE_RAW_EVENT_FIELDS_NOT_ALLOWED`. Old package fields `weeklyLockInEvents` / `savedLockInDecisions` / `weekly_lock_in_events` as bare event lists remain diagnostic-only: in real mode they return `pending_unverifiable_saved_weekly_lock_in_events` with `realEvidenceBlocker="weekly_reference_manifest_required"`.

Candidate forecast export (`weekly-lockin-candidate-forecasts-1`) contains `rows` keyed by `decisionId` (+ `forecastId` when selected) and `gameId`, each carrying exact non-empty finite `draws` (or `scoreDraws`), `issuedAt`, `fitInformationCutoff`, `candidateId`, `candidateVersion`, `artifactSha256`, `scoringVersion`, `scoringWeights`, `tipoff`, optional `drawsSha256`, optional claimed probability for verification only. Both baseline and candidate probabilities are always derived from exact draws with `weekly.strict_beat_probability` (independent default; declared compatible dependence gate for shared-role) at the exact decision threshold; a supplied probability/actual is compared to derivation and a mismatch rejects (`..._probability_derivation_mismatch`, `supplied_value_mismatch:*`), never substituted.

## 2. Canonical resolution rules

1. Open `sourceStore.path` read-only (`mode=ro`, `PRAGMA query_only=ON`), verify file SHA-256 (required in real mode) and any declared exact row hashes. A changed frozen store/hash rejects the whole manifest.
2. Resolve each event at its cutoff: decision must be recorded by cutoff; select the highest append-only evidence revision whose `recorded_at`/`evidenceAttachedAt <= cutoff`; cross-check C05 `resolve_decision_state` when integrated (`decisionAvailable`, selected revision, `currentSafety.effective*` flags and blockers). Later attachments never rewrite an earlier cutoff.
3. Validate canonical identity, action/choice, threshold, eligible/selected game set, saved forecast snapshot revision (missing/expired snapshot rejects `forecast_snapshot_revision_expired_or_missing` / `absent_retention_evidence`), forecast IDs, game weeks/tipoffs and scoring weights/version. Period requires a verified Sleeper matchup-week boundary revision in the snapshot calendar or scoped C24/schedule boundary resolver; games must fall in the declared week boundary.
4. Baseline forecast resolves the exact immutable snapshot revision (`forecastIssuedAt`), player games, draws and scoring identity; stored baseline decision odds must equal the exact derived probability within 1e-5 (otherwise `baseline_saved_probability_derivation_mismatch`). C24 scoped origin scoring is consumed/verified when available.
5. Candidate forecast resolves the immutable export and exact rows for the same player/period/tipoff/eligible game set/scoring/threshold. Missing rows leave the gate pending (`missing_comparable_candidate_forecast`); late issuance (`issuedAt > decisionAt` or `>= reliable cutoff`), fit cutoff at/after decision origin, wrong forecast ID/time/scoring/artifact identity or game-set mismatch reject explicitly. No post-origin or post-fit prediction counts as a saved pre-tip forecast.
6. Grade resolves as of `gradeCutoff` via `lock_in._compute_finalization` / `grade_as_of` with C09 `completion_check_at` / `resolve_grading_evidence_at` consumption and C05 historical selection. Pending/blocked completion/outcome coverage stays pending (`pending_or_blocked_grade`, completion/C09 reason codes); verified DNPs are explicitly known nonappearances, never zero scores, reported separately (`verified_dnp_non_appearance`, `knownDnpGameIds`) and excluded from authoritative regular beat observation per existing weekly semantics; missing outcomes are never imputed as DNP. Realized best is derived from authoritative per-game FPTS at the cutoff and must match any declared expected actual/beat; changed finals/grade revisions reject (`grade_revision_mismatch`, `grade_realized_best_derivation_mismatch`, `supplied_value_mismatch:*`). Historical replay result views labelled `supersededByLaterResult=true` with `authoritativeCurrent=true` are rejected (`inconsistent_historical_replay_response_labels`).
7. Real mode requires the current C03 contracts: decision evidence `lock-in-decision-evidence-3`, evidence record `lock-in-evidence-record-3`, verification `lock-in-evidence-verification-3`, linked records independently verified with 64-hex artifact digest, sourceRecordId, captureId/providerProof, non-fixture, imported/verified by cutoff, not expired, and evidence observed before the relevant decision/tipoff cutoff. Baseline v2 inline/retained records, fixture-only captures, migration downgrades and archived unsupported authority stay non-authoritative.
8. Complete player-week decision groups, exact decision references and source record identities count once (stable dedup; duplicates reported in `deduplicated`; any duplicate keeps real gate partial). C02 explicit fixture/diagnostic markers in real mode raise `synthetic_real_evidence_conflict` before grading. C01 case/fit eligibility remains enforced by the ML package/case validator on the real candidate package.
9. Non-real (`synthetic_fixture`/`contract_fixture` diagnostic) resolutions exercise structural arithmetic and may report `passed=true`/`evaluated=true` for metric behavior, but always force `fullEvidencePass=false`, `verifiedProspectiveEvidence=false`, `realEvidenceBound=false`, `authoritativeEligible=false`, `activationAllowed=false` and `diagnosticOnly=true`.

## 3. Summary binding and consumer validation

Canonical results include `binding` / `canonicalSummaryBinding`: `bindingVersion`, `contractVersion`, `resolverVersion`, `evaluationVersion`, pipeline/gate policy/criteria hashes, `manifestSha256`/`manifestCanonicalSha256`/`baseDir`/embedded `referenceManifest`, `sourceStoreSha256`/`sourceStorePath`, `sourceRowHashes`, candidate identity/artifact hash/fit cutoff, `canonicalEventSetSha256`, event/usable/rejected/dedup counts, `decisionIds`, `evidenceRevisionIds`, `evidenceIds`, `sourceRecordIds`, `gradeResultIdentities`, `metricsSha256`, `summaryPayloadSha256`, `realEvidenceBound`, `authoritativeEligible`, `diagnosticOnly`, `resolvedBy="weekly_gate.resolve_reference_manifest"`.

`weekly_gate.validate_weekly_gate_summary(summary, evidence_kind=...)` rejects any forged/unbound real full pass (`WEEKLY_GATE_FORGED_OR_UNBOUND_SUMMARY`); for a claimed real full pass it re-resolves the embedded/referenced manifest against the frozen read-only source store + candidate export and checks exact event set, evidence revision IDs, source hashes, recomputed metrics/checks and binding digest. This validation is called at `evaluate_candidate_a10b`, `evaluate_activation_candidate`, `run_package_pipeline` (through gate + metadata), `save_ensemble_metadata`, `load_ensemble_metadata` (including persisted `weeklyLockIn`, `gateReport.weeklyLockIn`, nested weekly summaries). Caller-supplied `weekly_lock_in_result` cannot grant real activation without a valid canonical real binding; diagnostic/non-real summaries never satisfy or fail the real weekly gate (reported partial/pending).

## 4. Handoff and real blockers

- **C02:** `weekly_gate.inspect_evidence` delegates to `ml_evidence_kind.inspect_evidence` when integrated; no separate allowlist in production. C02's shared `c02-weekly-fabricated-fixture.json` raises conflict in real mode and evaluates diagnostic arithmetic with `fullEvidencePass=false`.
- **C03:** real authority consumes current v3 decision/evidence record disposition, migration downgrade state and linked-record proof; fake hashes/inline exports never authenticate.
- **C05:** as-of selection matches C05 `recordedAt`/`evidenceAttachedAt` and linked import/verified/expiry semantics; `resolve_decision_state` currentSafety is cross-checked; historical metadata stays separate.
- **C06:** canonical grade uses as-of `resultIdentity`; inconsistent/superseded historical replay response labels are rejected; C06 ordering fields remain canonical.
- **C09:** `_completion_check_at` prefers `final_resolution.completion_check_at`, grading consumes `resolve_grading_evidence_at` when present, blocked/stale/mismatch completion stays pending/unavailable and DNP vs missing is distinct.
- **C24:** origin scoring scope and verified period boundaries consume `EvidenceIndex.scoring_at` / scoped `schedule.boundary_revision_for_cutoff` when available.
- **Real blockers:** no genuine independently verified Sleeper Lock-In decision/capture records and no matched candidate saved pre-tip forecast export exist in current main; main DB has zero Lock-In decisions (`pending_no_saved_weekly_lock_in_decisions`, read-only probe unchanged). Reviewer must supply genuine frozen source store + candidate export + C03/C05/C09 integrated contracts before any real pass claim.
