# C24 — Scoped league/season/roster origin source, identity and calendar contract

**Contract version:** `c24-league-season-scope-1`
**Producer:** C24 (`fantasy_projections/replay_origin.py`, scoped snapshot/calendar resolver and caller wiring)
**Consumers:** C01 (core source completeness), C10b (released calibration origin inputs), C19–C23/C25 ML consumers, historical replay/comparator callers, C04/C15/C16 calendar consumers.
**Synthetic fixture:** `fixtures/c24/c24-scoped-league-season-fixture.json` (contract-only, never authoritative real evidence).
**Manifest:** `manifest/c24-scoped-league-season-manifest-*.json` + `.sha256`.

## 1. Canonical scoped snapshot selection API

Use the shared resolver rather than selecting `snapshots` rows directly:

```python
index = replay_origin.EvidenceIndex(db_or_connection)
selection = index.select_snapshot_at(
    origin,                      # UTC timestamp, or None only for explicit display-only reads
    league="<sleeper_league_id>",
    season="2026",               # normalized season start year (e.g. 2026 or 2026-27)
    roster="7",                  # optional requested roster identity
    purpose="scoring",           # scoring | identity | weeks | origin_universe | snapshot_config ...
    require_scoring=True,        # optional scoringWeights validation
)
```

Convenience APIs:

- `index.scoring_at(origin, *, fallback_weights=None, provenance=None, target_date=None, league=None, season=None, roster=None)` → `(weights, provenance)` or `(None, provenance)`.
- `index.resolve_weeks_at(origin, *, league=None, season=None, roster=None)` → `{"available", "weekByDate", "provenance", "reason"}`.
- `weights_and_meta_from_snapshot(db, origin, *, fallback_weights, fallback_provenance=..., league=None, season=None, roster=None)`.
- `EvidenceIndex.evidence(..., league=None, season=None, roster=None)` — passes scope to scoring, identity and schedule resolution; `build_origin_evidence` accepts the same scope.

## 2. Snapshot scope rules

1. Only snapshots with parsed `issued <= origin` are origin-eligible (except explicit `allow_future=True` display-only reads, which are always labelled non-strict).
2. Effective league is the snapshot row `league` / body `leagueId`. A row/body league conflict is rejected (`SNAPSHOT_LEAGUE_ID_CONFLICT`). A requested league never selects another league's snapshot, even if that other league snapshot is newer (`SNAPSHOT_LEAGUE_MISMATCH` / `NO_SNAPSHOT_FOR_REQUESTED_LEAGUE`).
3. With no requested league, multiple eligible leagues are ambiguous (`AMBIGUOUS_LEAGUE_SNAPSHOTS_NO_REQUESTED_LEAGUE`). The resolver does not pick the newest cross-league snapshot as strict; it returns unavailable, or an explicitly labelled non-strict predeclared fallback when `fallback_weights` is supplied. A single unambiguous league remains compatible for existing single-league snapshots.
4. Season matching uses the snapshot body's declared `season` (normalized via `schedule.normalize_season`) first:
   - declared season ≠ requested season → rejected (`SNAPSHOT_SEASON_MISMATCH`);
   - legacy snapshot missing declared season may infer a season from validated stored content dates (`scheduleWeeksByDate`, `forecasts`, `results`, `dataThrough`) using the NBA start-year rule (`seasonBasis: inferred_content_dates`);
   - if content season matches an adjacent requested-season label inside the issue-date window, or no stored season/content metadata exists and issue date is inside the requested-season window, the resolver admits it only as explicitly provisional same-league fallback (`seasonProvisional: true`, `seasonBasis: provisional_*`, `snapshotSeason: null`, approximation label `LEGACY_SNAPSHOT_SEASON_PROVISIONAL_SAME_LEAGUE`), never as a certified conflicting season;
   - declared or content-season conflicts outside the allowed provisional window are rejected (`NO_SNAPSHOT_FOR_REQUESTED_SEASON`).
5. Deterministic selection among eligible same-scope candidates: latest `issued`; ties prefer the requested roster when present, then deterministic normalized roster/league/digest ordering. If multiple candidates share the latest issuance and carry conflicting scoring weight hashes (and the requested roster does not disambiguate), scoring selection fails as `SNAPSHOT_SCORING_CONFLICT_AT_ORIGIN` rather than choosing arbitrarily.
6. League-level scoring may come from another roster in the same league when version/source valid; provenance records `rosterId`, `requestedRoster`, `rosterMatch`, and label `LEAGUE_SNAPSHOT_FROM_ANOTHER_ROSTER_SAME_LEAGUE` when it differs.
7. Scoring settings must contain finite numeric weights; the resolver computes and records the exact canonical `scoringWeightsSha256` and computed `scoringVersion`. A declared `scoringVersion` that disagrees with the computed version is flagged (`snapshotScoringVersionMatchesWeights: false`, label `SNAPSHOT_SCORING_VERSION_MISMATCH_USING_COMPUTED_VERSION`); consumers must use the computed version/hash recorded in provenance.

## 3. Scoring provenance fields (origin snapshot mode)

`evidence["scoringProvenance"]` (and `sources["scoring"]` / `sources["calendarScoring"]`) carries:

- `source: "origin_snapshot"`, `strictPointInTime: true`, `scoringMode: "origin_snapshot"`, `configurationClass: "historical_origin_snapshot"`;
- `leagueId`, `season`, `snapshotSeason`, `seasonBasis`, `seasonMatchedBy`, `seasonInferred`, `seasonProvisional`;
- `rosterId`, `requestedLeague`, `requestedSeason`, `requestedRoster`, `rosterMatch`;
- `snapshotIssuedAt`, `snapshotModelVersion`, `snapshotScoringVersion`, `scoringVersion`, `scoringWeightsSha256`;
- `snapshotDigest`, `snapshotRevision`, `observationDigest`;
- `selectionBasis`, `candidateCount`, `candidateRejections`, `consideredLeagues`.

### Fallback and explicit override modes

- `fallback_weights` (predeclared fallback when no eligible scoped snapshot exists): `source` = caller's predeclared provenance or `predeclared_default_fallback_no_origin_snapshot`, `strictPointInTime: false`, `scoringMode: "predeclared_fallback"`, `configurationClass: "predeclared_fallback_weights"`, `approximation: "NO_ORIGIN_SNAPSHOT_FALLBACK_LEAGUE_WEIGHTS"`, plus `selectionReason` / `candidateRejections`.
- Explicit `scoring_weights` input (including alternate-scoring experiments and callers passing a non-snapshot provenance string): `strictPointInTime: false` always. Caller strings cannot certify strictness. `configurationClass: "explicit_alternate_scoring"` (or `"live_league_api_fixed_scoring_at_refresh"` for the structured live-refresh observation mode), `scoringMode: "explicit_override"`, `strictClaimRejected: true` when the supplied provenance claimed `origin_snapshot`/`strict`/`verified`, with approximation `EXPLICIT_SCORING_STRICT_CLAIM_UNVERIFIED`; benign alternate provenance is labelled `EXPLICIT_ALTERNATE_SCORING_CONFIGURATION`. `scoringWeightsSha256` and computed `scoringVersion` are still recorded.
- Live refresh (`service.refresh`/`_refresh`) keeps supplying the actual Sleeper league API scoring settings observed at refresh time via structured `scoring_provenance` (`mode: "live_league_api_scoring_observed_at_refresh"`, observed league/season/roster/time); it never requires a pre-existing snapshot before writing the new one, and the resulting snapshot stores `leagueId`, `season`, `rosterId`, `scoringWeights`, `scoringVersion`, `issuedAt`.

### Consumer requirement (C01/C10b/ML)

For authoritative origin-source scoring use, require:

- `source == "origin_snapshot"` and `strictPointInTime == true`;
- non-empty `leagueId` matching the requested league, `season` compatible with the requested season (provisional legacy season flagged explicitly), exact `scoringWeightsSha256` matching the consumed weights;
- `snapshotIssuedAt` not after the case origin, plus present `snapshotDigest`/`observationDigest`;
- explicit override/fallback modes must not be classified as actual historical league scoring; label them as explicit/alternate or predeclared fallback and do not use them for cross-league asserted provenance.

## 4. Identity scope

`EvidenceIndex.evidence` scopes identity through `_identity_maps(..., league, season, roster)` using the same scoped snapshot selection:

- `peopleAtOrigin` and `sources["identity"]` come only from the requested league/season snapshot (deterministic latest same-league issuance, requesting roster preferred on ties); no foreign league `people`, `fantasyRosterId` ownership, or roster snapshot may enter another league's evidence;
- `sources["identity"]` carries the same `leagueId`, `season`, `seasonBasis`, `seasonProvisional`, `snapshotRosterId`, `requested*`, `rosterMatch`, `snapshotDigest`, `snapshotRevision`, `observationDigest`, `strictPointInTime` fields;
- absent scoped snapshot records `status: "unavailable_no_origin_snapshot"`, `approximation: "ROSTER_AT_ORIGIN_UNAVAILABLE"`, `selectionReason`, `candidateRejections`;
- stable team-ID/abbreviation fallback may use a later snapshot **in the same requested/effective league only**, labelled `TEAM_ID_MAP_FROM_LATER_SNAPSHOT` with `teamIdMapSnapshotLeagueId/IssuedAt/Digest`; schedule NHL/NBA-wide team maps may still fill team abbreviations as shared NBA metadata, labelled when after origin.

Case input provenance entries (`identityRoster`, `scoring`, `schedule`) preserve these scope fields and labels through canonical recomputation (`_canonicalize_input_entry` passthrough); `inputProvenance` remains the authoritative source for C01 validation.

## 5. Calendar resolution and provenance

- `EvidenceIndex._boundary_at_origin(origin_iso, league, season)` delegates to `schedule.boundary_revision_for_cutoff(db, league=..., season=..., cutoff=...)` (and therefore `boundaries_for_cutoff`), which filters `league` AND `season` before the latest known revision ordering. If season is omitted, it resolves only when exactly one season revision exists for that league at the cutoff; otherwise it returns `None`.
- `EvidenceIndex.schedule_at(origin, league=..., season=...)` carries boundary provenance: `boundaryRevisionId`, `boundarySource`, `boundarySourceVersion`, `boundarySourceHash`, `boundaryObservedAt`/`boundaryObservedAtExplicit`, `boundaryKnownFrom`, `boundaryPayloadHash`, `boundaryTimezone`, `boundaryGaps`, `boundaryAllowGaps`, `boundaryVerified`, `boundaryProvisional`, `boundaryStrictProspective`, `boundaryReason`, and `calendarScope`.
- `evidence["sources"]["schedule"]` exposes the same boundary/almanac fields; `schedule_at` cache keys include the contract version, requested league/season, origin and calendar revision token (schedule revisions + scoped boundary rows). `select_snapshot_at` cache keys include the scope, origin and index revision token.
- `boundary_reason` values (example): `NO_MATCHUP_BOUNDARY_REVISION_FOR_REQUESTED_SCOPE`, `SEASON_REQUIRED_FOR_BOUNDARY_SELECTION`, `LEAGUE_REQUIRED_FOR_BOUNDARY_SELECTION`. Missing real calendar rows remain explicit unavailable/absent; no calendar is fabricated or inferred from another league/season.
- Week assignment still uses `schedule.assign_game_week` with `[startAt, endAt)` and `verifiedTipoff` (official source only) for postponements/reschedules; one-game/shortened weeks come from the ordered boundary calendar unchanged.

## 6. Caller and CLI wiring (this slice)

`scoring_at`, `weights_and_meta_from_snapshot`, `EvidenceIndex.evidence`, `_identity_maps`, `_boundary_at_origin`, `schedule_at`, `resolve_weeks_at` plus callers:

- `service._refresh` (live observations; snapshot lookup by league/roster unchanged),
- `ml_features.FeatureDatasetBuilder` (scope/revision in evidence cache key; origin-universe snapshot selection via canonical resolver), `ml_replay.build_dataset_from_db` / `build_corrected_dataset_from_db` / `audit_restored_database` and `ml build-features`/`build-corrected-features`/`corrected-audit` (`--league/--season/--roster`),
- `ReleasedProductionComparatorProvider` (case league/season/roster + revision token in evidence cache key; evidence scope in output provenance),
- `calibration.replay_cases`/`fit_release` (scope/revision in provenance and block model cache; live refresh passes actual league weights),
- `form_replay.LocalRollingOriginBuilder`/`load_snapshot_config`/`run_replay`/CLI, `form_validation.load_data`/`run_validation`/CLI, `weekly_validation._load_schedule`/`_read_task5_boundaries`/`_load_config`/`replay`/CLI, `role_validation`, `short_game`, `thin_history`, `absence_pilot`, `joint_validation`, `advanced_validation`, `backtest`, `lead_calibration_replay`, `opportunity_validation`, `readiness` (all accept `league`/`season`/`roster` where applicable and thread scope through `EvidenceIndex`; single-league/username fetch compatibility preserved).

## 7. Known blockers / limitations

- Main restored DB still has zero authoritative `schedule_revisions` / `matchup_week_boundaries` rows; C24 did not acquire or fabricate a real Sleeper matchup calendar. Real historical calendar/calendar-source evidence remains an explicit external blocker (same as plan/audit).
- Existing baseline snapshots often lack a declared `season` field; they resolve via content-date inference (e.g. 2026 for 2026-27 dates) or explicit provisional same-league labels; consumers must not present provisional-season fallbacks as confirmed declared-season evidence.
- Synthetic fixtures under `fixtures/` / shared `fixtures/c24/` are contract-only and never count as real evidence, OOF folds, comparator pairings or release gates.
