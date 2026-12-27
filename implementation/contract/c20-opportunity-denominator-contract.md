# C20 canonical opportunity denominator, unit and consumed-source ledger contract

**Contract versions:** `c20-opportunity-denominator-1`, record `c20-opportunity-evidence-1`,
ledger `c20-opportunity-consumed-ledger-1`, definitions `c20-source-native-denominators-1`.
**Canonical module:** `fantasy_projections/opportunity_denominator.py`.
**Status:** engineering contract; every fixture and example is synthetic-only,
non-authoritative and unable to activate a model. Current main has **no
authoritative opportunity source** (`authoritativeOpportunitySourceAvailableInRepository=false`).

## 1. Purpose and decisive fix

`ml_counts_oof._opportunity_value_from_outcome` previously searched
`[stat, denominator key, aliases]` in containers and at the outcome root.
A row with only `{'ast': 4, 'opportunityVerified': True,
'opportunityAvailableAt': '2026-10-01T12:00:00Z'}` returned exposure `4.0`
for every ast/oreb/dreb/stl/blk head: the realized event count was treated as
its own opportunity denominator. Legacy aliases and `Per100` rate fields were
also accepted as game-count exposure. C20 makes opportunity denominators
source-native, identity/digest/availability/unit bound and ledgers exactly
what was consumed; strict real opportunity heads fail closed until a genuine
independently verified source exists.

## 2. Source-native denominator contracts

| Head | Canonical key | Scope | Unit | Source definition / subset rule |
| --- | --- | --- | --- | --- |
| ast | `potentialAssists` | `player_game` | `game_count` | Player-game passes creating a teammate FGA (made/missed); realized assists ≤ potential assists. |
| oreb | `reboundChances` | `player_game` | `game_count` | Provider total player-game rebound chances (shared total); realized offensive rebounds ≤ rebound chances. |
| dreb | `reboundChances` | `player_game` | `game_count` | Same shared total definition; realized defensive rebounds ≤ rebound chances. Both heads are separate; no separate offensive/defensive chance field is asserted; conversion context is events per shared total separately per head. |
| stl | `opponentLiveBallTurnovers` | `opponent_team_game` | `game_count` | Opponent team-game live-ball turnovers (bad pass / lost ball); realized steals ≤ opponent live-ball turnovers. |
| blk | `opponentNearRimFga` | `opponent_team_game` | `game_count` | Opponent team-game near-rim FGA (≤4 ft, made+missed); realized blocks ≤ opponent near-rim FGA. |
| tov | none | per-minute only | — | No verified denominator under current spec; remains per-minute. |

Only canonical keys are allowed at the outcome root. Per-stat shorthand
(`ast/oreb/dreb/stl/blk`) inside a clearly typed record is accepted only with
`keySemantics="per_stat_canonical_denominator"`, explicit matching
`statDefinitions` and explicit game-count units plus source proof. Realized
target-stat fields, underscore aliases and `Per100` keys are never
denominators.

`opponentLiveBallTurnoversPer100` and `opponentNearRimFgaPer100` (and the
committed per-100 feature columns) are retained as origin-known predictors or
per-minute fallback only. They are never interchanged with game-count
exposure. Conversion would require independently verified possession exposure
and a documented formula matching training and inference; no conversion is
implemented. The old direct `feature_per100 * minutes / 48` denominator
fallback was removed.

## 3. Structured opportunity record

A valid record lives in `outcome["opportunityEvidence"]`, or in a typed
`outcome["opportunityExposure"]` / `outcome["opportunityProvenance"]` with
canonical root key values. Fields:

- `contractVersion="c20-opportunity-evidence-1"`, optional definition version.
- `sourceId`, `sourceRevisionId`, `sourceRecordSha256` (64-hex).
- `observedAt` full non-date-only ISO timestamp. Legacy outer availability
  fields, if present, are validated conservatively: date-only rejected,
  earlier than `observedAt` rejected as conflict, later value is the effective
  availability and must be `<= cutoff`.
- Canonical identity: `gameId`, `playerId`, `targetDate`, `teamId`; plus
  `opponentTeamId` for opponent-team-game scope. All required fields must match
  the canonical outcome.
- `units="game_count"` (or `"count"`) or per-stat `statUnits` mapping. Rate/
  per-100 units are rejected (`opportunity_denominator_per100_rate_not_game_count`
  or `..._verified_possessions_conversion_unsupported` when possession context
  is claimed).
- `values` canonical denominator keys (or typed shorthand as above).
- `contentSha256` computed by `od.compute_content_sha256` over
  contract/definition/source/revision/record hash/observed timestamp/identity/
  units/canonical values. Any mutation is rejected as digest mismatch.
- Explicit fixture markers (`syntheticOnly`, `notRealEvidence`, `fixtureOnly`,
  `diagnosticOnly`, `contractFixtureOnly`, fixture `evidenceKind`/source tokens)
  classify the record as fixture/diagnostic; they can never confer real
  authority and a fixture marker plus real claim is rejected as conflict.

Helper: `od.build_opportunity_record(...)` computes `sourceRecordSha256`
(when not supplied) and `contentSha256`.

### Value and likelihood rules

- Reject nonfinite, negative, boolean/string, noninteger count, denominator
  smaller than verified realized events when the subset rule applies, and zero
  opportunities with positive events.
- Genuine zero opportunities **and** verified zero events is accepted as an
  informative zero `(0.0, None)`: it is retained in the ledger with
  `informativeZero=true`, receives zero Poisson exposure weight in event-rate
  fitting (never divides by zero, never invents positive exposure), and the
  per-minute head is retained if no positive-exposure row exists.
- Zero opportunities with unknown realized event count is rejected (cannot be
  called an informative zero).

## 4. Source verification and conflict resolution

- `od.inspect_opportunity_evidence` validates one claim structurally;
  `od.extract_opportunity_exposure` is the `(exposure, reason)` wrapper;
  `od.resolve_opportunity_stat_evidence` resolves canonical outcome plus
  snapshot/attached/supplied/passed claims per stat.
- Fit/evaluation paths always pass `require_independent_source=True`. A
  real/unmarked claim requires an external `source_verifier(binding)` returning
  `{"verified": True, ...}` with matching `sourceId`/`sourceRevisionId`/
  `sourceRecordSha256`/`contentSha256`. Default no verifier fails closed with
  `opportunity_source_unverified`. `opportunityVerified`/record booleans are
  never accepted as verification.
- Fixture markers override a verifier result and force non-authority;
  authoritative fit rejects fixture markers
  (`opportunity_fixture_marker_in_authoritative_fit`). Only explicitly
  `synthetic_only=True` diagnostic artifacts may exercise fixture records for
  tests.
- Available claims must agree. Disagreeing available revisions fail
  `opportunity_source_revision_conflict`; invalid claims mixed with valid
  claims fail `opportunity_evidence_conflict_unverifiable`; a later-observed
  correction is ignored only when an earlier matching revision is available at
  cutoff (`lateClaimsIgnored`), otherwise rejected
  `verified_opportunity_after_fit_cutoff`.

## 5. Consumed-source ledger and metadata

`od.build_opportunity_consumed_ledger` builds entries sorted by stat/outcome/
revision with:

`stat, denominator, sourceNativeField, consumedField, value, unit, scope,
informativeZero, outcomeId, identity, labelRevisionKnownFrom,
labelRevisionSha256, fitCutoff, observedAt, effectiveAvailability, sourceId,
sourceRevisionId, sourceRecordSha256, contentSha256, recordContractVersion,
denominatorContractVersion, evidenceKind, fixtureMarked, sourceVerified,
opportunityAuthority, verification, lateClaimsIgnored, entrySha256`

and ledger-level `entriesSha256`, `byStat` (consumed rows, informative zero,
positive rows, consumed fields, source IDs/revisions/record/content hashes,
evidence kinds, authority/fixture counts, label-revision and observed-availability
values, per-stat entries hash), `rejectionReasonsByStat`, and `ledgerSha256`.

- **Fitted head manifest:** `fit_manifest.opportunityConsumedLedger` (full
  ledger), `opportunityConsumedLedgerSha256`, `opportunityEvidenceKind`,
  `opportunityAuthority`.
- **Model metadata / artifact payload:** full ledger + binding + evidence kind +
  authority; loaded artifacts validate ledger digests and reject legacy/fixture
  opportunity heads without a valid C20 ledger.
- **Prediction metadata:** `metadata.opportunityLedger` includes binding and
  exact entries; `metadata.opportunityEvidenceKind`, `opportunityAuthority`,
  `opportunityLedgerSha256`, `opportunityActivationAllowed=False`,
  `defaultModelUnchanged=True`, `predictedOpportunitiesGeneratedBeforeTargetOutcomes=True`,
  `targetGameOpportunitiesUsedAsPredictors=False`,
  `opportunityForecastInputs` (origin-known features + sampled shared exposure
  minutes only; no actual target stats/later opportunities). Each `perStat`
  carries denominator contract/unit/scope, ledger hash, consumed fields,
  source/revision/record/content hashes, label-revision and observed-at
  bindings, and origin-known-only flags.

## 6. Inference and fallback

- Player-game scope denominator forecast: fitted origin-known-feature HGB
  predicts exposure/minute; multiplied by sampled shared exposure minutes;
  Gamma(25) distribution in `game_count` units
  (`gamma_25_player_minute_exposure_model_times_sampled_minutes`).
- Opponent-team-game scope denominator forecast: fitted origin-known-feature
  HGB predicts the opponent team-game count directly (no player-minute
  scaling); Gamma(25) distribution in `game_count` units
  (`gamma_25_opponent_team_game_exposure_model`).
- No actual target stats, realized target opportunity fields or later
  opportunities are read at inference.
- Per-minute head remains explicit fallback whenever source is unavailable,
  rejected, sparse, zero-rows-only, or denominator forecast unavailable; the
  reason is recorded per stat. Per-100 feature values may be reported as
  predictor-only values with `usedAsDenominator=False` and
  `conversionPerformed=False`.

## 7. Handoff

- **C19b:** C20 owns only denominator authenticity/units/ledger. C19b owns
  case/universe provenance classification in `_select_training_rows` and
  consumer evidence; merge its classification alongside the C20 opportunity
  block, thread `opportunity_source_verifier` and preserve
  `opportunityConsumedLedger`/`opportunityLedgerBinding` and per-stat
  rejection reasons. C19b was not yet published in shared when C20 completed;
  its track had in-progress changes overlapping `ml_counts_oof.py`
  (`_select_training_rows` signature/body, `worker` fit manifest
  `countHeadTrainingBinding`, `_validate_prediction_evidence`, artifact/load and
  `test_ml_counts_oof.py`). Integration should merge C19b's canonical case
  classification first, then place the C20 per-stat
  `od.resolve_opportunity_stat_evidence` block inside C19b's
  `_select_training_rows`, preserving C19b's diagnostic-fixture/authority
  fields and `countHeadTrainingBinding`; extend that binding (or add sibling
  `opportunityLedgerSha256` binding) so it covers the C20 consumed opportunity
  ledger and its per-stat rejected reasons. Also keep C19b's updated
  `_select_training_rows(cases, snapshot["outcomes"], snapshot, ...)` test
  calls alongside C20's fixture records (synthetic fixture records remain
  diagnostic-only, never authoritative).
- **C16c:** consume `extract_verified_opportunity_exposure` /
  `resolve_opportunity_stat_evidence` and this fixture for opportunity label
  consumers; never treat bare target stat fields or per-100 rates as
  game-count opportunity denominators; retain labelled per-minute/explanatory
  fallback when real source is unavailable.
- **C01/C02/C24:** bind source verification to C02 independent source identity
  verifier seam and C01 source/fixture classification; league/season/team
  identity scope follows C24. Fixture markers override verifier results and
  never confer authority.
- **C07:** register `fixtures/c20` and `contract/c20` in final live manifest
  checksums after merge.

## 8. Fixtures

- `fixtures/c20/c20-opportunity-denominator-fixture.json`: 36 synthetic
  contract cases (audit regression for all heads, valid counts, typed
  shorthand, ambiguous aliases, conflicts, per100 with/without verified
  possessions, identity mismatches, fake flags/timestamps, missing source,
  digest mismatch, late corrections, zero/zero informative zero, zero/positive
  events, negative/nonfinite/noninteger/impossible counts, unverified real
  claim, fixture marker in authoritative fit) plus snapshot/external resolution
  examples and ledger schema.
- `fixtures/c20/c20_repro_probe.py`: standalone probe; run from track root with
  the pinned venv. All cases pass; synthetic-only, no activation claim.
