# D34b — Resolve conflicting injury reports across archive, PDF and refresh

**Assignment:** D34b (corrective goal D; [dispatch brief](goal-corrective-d-dispatch-brief-20261225-181422.md), roadmap [`plan/next-model-improvements.md`](../plan/next-model-improvements.md) lines 245–254; linked audit report [`audit-pre-fix-final-coverage-20261225-102136.md`](audit-pre-fix-final-coverage-20261225-102136.md) sections "D34 — Archive row ordering changes the accepted box score" and "D15 follow-up — Invalid cached injury timestamps can interrupt merging").
**Status:** implementation complete in isolated track; no main source/plan edits; no candidate activation. Resumed from the stopped midway session and finished the existing track edits (reviewed, extended with two parity/historical-propagation checks, one parity fix, tests, patch verification and this report).
**Baseline:** run stamp `20261225-181422`; `fantasy_projections/subagent_work/fantasy-projections-baseline-goal-corrective-d-20261225-181422`; source tree SHA-256 `06697e766a6374be93e3655c5ffb99e4ddad8584ca7fd5cb6f9cc7c8a43f36dd` (282 source files; manifest `goal-corrective-d-baseline-manifest-20261225-181422.json`); plan SHA-256 `6cc08c85175fe881e3dec80a80f9b50f1386d06a0ad0868242137db95885d178` (verified with `sha256sum plan/next-model-improvements.md`).
**Track:** `fantasy_projections/subagent_work/fantasy-projections-track-goal-corrective-d34b-20261225-181422`.
**Focused patch:** `implementation/goal-corrective-d34b-patch-20261226-105208.diff` (SHA-256 `d21b69843671108f8439c3e584836581778c22d0c8b89eaef411f3dcd4b48681`; 173,550 bytes; 4 changed files: 3 modified source modules + 1 new test module).

## 1. Scope and defect fixed

**Observed before (baseline).** Synthetic contract-only probes of the public helpers/entry points reproduced every order-dependent defect named in the audit report:

- `sources.load_archive` kept the last same-time `injury_report` row: Out then Available returned `status=Out`, reversing the Parquet rows returned `status=Available` (strict `<` comparison against `statusPublishedAt` with later assignment).
- `service._latest_reports` chose whichever record was passed second at an equal normalized instant: archive Out at `19:00Z` plus live official Available at `14:00-05:00` returned Available in one call order and Out in the other, with the status source following the order-dependent winner.
- `sources.parse_report` reduced a single PDF layout listing the same uniquely matched player under Los Angeles (Out) and Denver (Available) to whichever line came last (`Available/DEN` or `Out/LAL`); `sources.parse_report_edition` emitted only one matched row and no anomaly in both row orders.
- Durable `injury_report_history._normalize_statuses` repeated last-row-wins for two directly supplied contradictory `matchedReports` rows (Out/Available -> `available` in one order, `out` in the reversed order) before content hashing/storage.
- `sources.parse_report` coverage marked Denver as submitted when the same team was declared both "No injuries" and "Not yet submitted" (the edition parser already flagged the slot conflict but the simple parser did not).
- `sources.parse_report_edition` reported the Denver slot as `submitted` with no anomaly for a "No injuries" declaration plus an explicit Out listing for a different Denver player, in both line orders.
- Derived clears in `injury_report_history._derive_and_store_clears`/`_resolve_statuses`/`report_rows_as_of` and the live-only clear derivation in `service._refresh` treated a confirmed-looking submission as clearing evidence even when the edition was internally contradictory or listed a plausible continuing unresolved name (`Player, Tst` / an ambiguous same-name directory match).

**Expected/after.** Equivalent duplicates at the latest cutoff-visible instant collapse; contradictory statuses or team attributions at the latest instant produce explicit, order-independent ambiguity rather than falling back to an older status, choosing Zero, or discarding one status. PDF parsing and durable normalization resolve cross-team contradictions only with a supplied verified player-team identity, otherwise keep both raw rows plus diagnostics. Ambiguous records propagate distinctly to live availability, durable `status_as_of`, replay and `report_rows_as_of`, never yield `official_status_zero`, and never issue an omission-based `not_listed` clear without verified submission evidence. Equal-instant `service._latest_reports` merges are commutative, idempotent, and prefer explicit official provenance.

**Reproduction probe** (`/tmp/opencode/d34b-probe.py`, synthetic contract-only; run from the baseline root, then from the track root):

```python
# Synthetic contract-only D34b defect probe. Run from baseline root and track root.
import datetime as dt
import shutil
import sqlite3
import tempfile
from pathlib import Path
import pyarrow as pa
import pyarrow.parquet as pq

from fantasy_projections import injury_report_history as history, service, sources

UTC = dt.timezone.utc
GAMES = [{"id": "g1", "date": "2026-12-11", "home": "DEN", "away": "LAL",
          "homeName": "Denver Nuggets", "awayName": "Los Angeles Lakers",
          "tipoff": "2026-12-11T00:30:00Z", "week": 8, "status": 1}]
NAMES = {"12345": "Test Player"}

def show(label, value):
    print(f"{label}: {value}")

tmp = Path(tempfile.mkdtemp(prefix="d34b-probe-"))
t19 = dt.datetime(2026, 12, 10, 19, 0, tzinfo=UTC)
cutoff = dt.datetime(2026, 12, 10, 20, 0, tzinfo=UTC)
base = {"game_id": "g1", "player_id": "12345", "team_id": "DEN", "report_time": t19, "detail": "Ankle"}
for name, statuses in (("out_first", ["Out", "Available"]), ("available_first", ["Available", "Out"])):
    rows = [{**base, "status": s} for s in statuses]
    path = tmp / f"archive-{name}.parquet"
    pq.write_table(pa.Table.from_pylist(rows), path)
    _, injuries, _ = sources.load_archive({"injury_report": path}, cutoff)
    rec = injuries[("g1", "12345")]
    show(f"archive[{name}]", f"status={rec.get('status')} ambiguous={rec.get('ambiguous', False)}")

for name, (left, right) in (
    ("archive_then_live", (
        {"status": "Out", "team": "DEN", "statusSource": "NBA_INJURY_REPORT_ARCHIVE", "statusPublishedAt": "2026-12-10T19:00:00+00:00"},
        {"status": "Available", "team": "DEN", "statusSource": "NBA_INJURY_REPORT", "statusPublishedAt": "2026-12-10T14:00:00-05:00"})),
    ("live_then_archive", (
        {"status": "Available", "team": "DEN", "statusSource": "NBA_INJURY_REPORT", "statusPublishedAt": "2026-12-10T14:00:00-05:00"},
        {"status": "Out", "team": "DEN", "statusSource": "NBA_INJURY_REPORT_ARCHIVE", "statusPublishedAt": "2026-12-10T19:00:00+00:00"}))):
    merged = service._latest_reports({("g1", "12345"): left}, {("g1", "12345"): right})[("g1", "12345")]
    show(f"merge[{name}]", f"status={merged.get('status')} ambiguous={merged.get('ambiguous', False)} source={merged.get('statusSource')}")

def layout(*lines):
    return ("                                         Injury Report: 12/10/26 02:00 PM\n"
            "Game Date    Game Time    Matchup   Team                        Player Name         Current Status   Reason\n"
            + "\n".join(lines) + "\n")

def row(team_name, player, status, detail="Ankle", date="12/11/2026", matchup="LAL@DEN"):
    return f"{date}   07:00 (ET)   {matchup}   {team_name:<26} {player:<18} {status:<16} {detail}"

lal_out = row("Los Angeles Lakers", "Player, Test", "Out")
den_avail = row("Denver Nuggets", "Player, Test", "Available")
for name, lines in (("lal_first", [lal_out, den_avail]), ("den_first", [den_avail, lal_out])):
    text = layout(*lines)
    _, reports = sources.parse_report(text, NAMES, GAMES)
    rec = reports[("g1", "12345")]
    show(f"parse_report[{name}]", f"status={rec.get('status')} team={rec.get('team')} ambiguous={rec.get('ambiguous', False)}")
    edition = sources.parse_report_edition(text, NAMES, GAMES, observed_at="2026-12-10T19:30:00+00:00", observed_at_source="probe")
    show(f"parse_report_edition[{name}]", f"matchedReports={[(r.get('status'), r.get('team')) for r in edition.get('matchedReports', [])]} anomalies={[a.get('type') for a in edition.get('anomalies', [])]}")

for name, statuses in (("out_first", ["Out", "Available"]), ("available_first", ["Available", "Out"])):
    payload = {"schemaVersion": "report-edition-a14b-1", "issued": "2026-12-10T19:00:00+00:00",
               "games": [{"gameId": "g1", "date": "2026-12-11", "matchup": "LAL@DEN", "home": "DEN", "away": "LAL",
                          "slots": [{"team": "DEN", "opponent": "LAL", "status": "submitted"},
                                    {"team": "LAL", "opponent": "DEN", "status": "submitted"}]}],
               "matchedReports": [{"gameId": "g1", "playerId": "12345", "team": "DEN", "status": s, "detail": "Ankle"} for s in statuses],
               "unmatchedStatusRows": [], "observedAt": "2026-12-10T19:05:00+00:00", "observedAtSource": "probe"}
    db = sqlite3.connect(tmp / f"probe-{name}.sqlite3")
    history.migrate(db, now="2026-12-10T00:00:00+00:00")
    history.ingest_edition(db, payload, observed_at="2026-12-10T19:05:00+00:00")
    resolved = history.status_as_of(db, "2026-12-10T20:00:00+00:00")["statusIndex"]["g1|12345"]
    show(f"durable_normalize[{name}]", f"status={resolved.get('status')} ambiguous={resolved.get('ambiguous', False)}")
    db.close()

no_inj = "12/11/2026   07:00 (ET)   LAL@DEN   Denver Nuggets         No injuries to report."
not_yet = "12/11/2026   07:00 (ET)   LAL@DEN   Denver Nuggets         Not Yet Submitted"
for name, lines in (("noinj_first", [no_inj, not_yet]), ("notyet_first", [not_yet, no_inj])):
    text = layout(*lines)
    _, reports, submitted = sources.parse_report(text, NAMES, GAMES, include_coverage=True)
    show(f"parse_report_coverage[{name}]", f"submitted_DEN={('g1', 'DEN') in submitted}")
    edition = sources.parse_report_edition(text, NAMES, GAMES, observed_at="2026-12-10T19:30:00+00:00", observed_at_source="probe")
    slot = {s["team"]: s for s in edition["games"][0]["slots"]}["DEN"]
    show(f"parse_report_edition_slot[{name}]", f"status={slot.get('status')} anomalies={[a.get('type') for a in edition.get('anomalies', [])]}")

other_out = row("Denver Nuggets", "Player, Other", "Out", "Knee")
for name, lines in (("noinj_first", [no_inj, other_out]), ("listing_first", [other_out, no_inj])):
    text = layout(*lines)
    edition = sources.parse_report_edition(text, {"12345": "Test Player", "22222": "Other Player"}, GAMES, observed_at="2026-12-10T19:30:00+00:00", observed_at_source="probe")
    slot = {s["team"]: s for s in edition["games"][0]["slots"]}["DEN"]
    show(f"parse_report_edition_noinj_listing[{name}]", f"status={slot.get('status')} anomalies={[a.get('type') for a in edition.get('anomalies', [])]}")

shutil.rmtree(tmp, ignore_errors=True)
```

Command:

```bash
cd <baseline-or-track-root>
OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 NUMEXPR_NUM_THREADS=2 \
PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=. \
/home/aether/Documents/fantasy/fantasy-projections/fantasy_projections/.venv/bin/python \
/tmp/opencode/d34b-probe.py
```

Before (baseline):

```text
archive[out_first]: status=Out ambiguous=False
archive[available_first]: status=Available ambiguous=False
merge[archive_then_live]: status=Available ambiguous=False source=NBA_INJURY_REPORT
merge[live_then_archive]: status=Out ambiguous=False source=NBA_INJURY_REPORT_ARCHIVE
parse_report[lal_first]: status=Available team=DEN ambiguous=False
parse_report_edition[lal_first]: matchedReports=[('Available', 'DEN')] anomalies=[]
parse_report[den_first]: status=Out team=LAL ambiguous=False
parse_report_edition[den_first]: matchedReports=[('Out', 'LAL')] anomalies=[]
durable_normalize[out_first]: status=available ambiguous=False
durable_normalize[available_first]: status=out ambiguous=False
parse_report_coverage[noinj_first]: submitted_DEN=True
parse_report_edition_slot[noinj_first]: status=conflict anomalies=['team_both_submitted_and_not_yet']
parse_report_coverage[notyet_first]: submitted_DEN=True
parse_report_edition_slot[notyet_first]: status=conflict anomalies=['team_both_submitted_and_not_yet']
parse_report_edition_noinj_listing[noinj_first]: status=submitted anomalies=[]
parse_report_edition_noinj_listing[listing_first]: status=submitted anomalies=[]
```

After (track):

```text
archive[out_first]: status=None ambiguous=True
archive[available_first]: status=None ambiguous=True
merge[archive_then_live]: status=None ambiguous=True source=AMBIGUOUS_SAME_TIME_CONFLICTING_EDITIONS
merge[live_then_archive]: status=None ambiguous=True source=AMBIGUOUS_SAME_TIME_CONFLICTING_EDITIONS
parse_report[lal_first]: status=None team=None ambiguous=True
parse_report_edition[lal_first]: matchedReports=[('Available', 'DEN'), ('Out', 'LAL')] anomalies=['conflicting_player_status_rows']
parse_report[den_first]: status=None team=None ambiguous=True
parse_report_edition[den_first]: matchedReports=[('Available', 'DEN'), ('Out', 'LAL')] anomalies=['conflicting_player_status_rows']
durable_normalize[out_first]: status=None ambiguous=True
durable_normalize[available_first]: status=None ambiguous=True
parse_report_coverage[noinj_first]: submitted_DEN=False
parse_report_edition_slot[noinj_first]: status=conflict anomalies=['team_both_submitted_and_not_yet']
parse_report_coverage[notyet_first]: submitted_DEN=False
parse_report_edition_slot[notyet_first]: status=conflict anomalies=['team_both_submitted_and_not_yet']
parse_report_edition_noinj_listing[noinj_first]: status=conflict anomalies=['team_no_injuries_and_explicit_listing']
parse_report_edition_noinj_listing[listing_first]: status=conflict anomalies=['team_no_injuries_and_explicit_listing']
```

**Implemented.** Completed and validated the partial track implementation across the three shared modules:

- `sources.load_archive` and `sources.load_archive_report_editions` group injury rows per game/player, normalize report times (skipping invalid timestamps with an `invalid_report_time` anomaly instead of aborting), select the latest cutoff-visible instant, collapse equivalent copies, and emit order-independent ambiguous records/edition rows plus diagnostics for conflicting same-time statuses or teams. `load_archive_report_editions` also emits `conflicting_same_time_archive_injury_reports` anomalies and order-independent sorted `matchedReports`.
- `sources.parse_report` and `sources.parse_report_edition` use a shared order-independent candidate resolver: equivalent rows collapse, contradictory rows resolve only when a supplied `player_teams` identity selects one non-conflicting subset, otherwise the edition keeps every raw candidate row in `matchedReports`/`playerReports` and reports `listingConflicts`/`anomalies`; `parse_report` returns an explicit ambiguous record with all candidates. Both parsers treat "No injuries" + "Not yet submitted" and "No injuries" + explicit listing as disputed team submissions (`ambiguousSlotStatuses`) and exclude them from `submitted` coverage.
- `injury_report_history` normalizes duplicate game objects/slots and duplicate status rows order-independently before hashing/storage, preserves a common team on same-team ambiguous rows, adds order-independent `ambiguousStatuses` and conflict anomalies to stored content, resolves conflicting slots/statuses to explicit ambiguity, blocks derived clears for disputed submissions or plausible continuing unresolved listings (`clearance_blocked`), and propagates ambiguity through `status_as_of` (`ambiguousStatuses`, `sameTimeConflict`, `intraEditionConflict`, `provenance.ambiguousStatusRows`), `replay_injuries_at` (`ambiguousRowsKnown`), `report_rows_as_of` (all candidate rows with `ambiguous=True`) and `coverage_report`.
- `service._latest_reports`/`_merge_injury_reports` implement symmetric latest-instant selection, equivalent-record collapse with deterministic provenance preference (official live report > archive official > non-official legacy), explicit official-precedence or same-time ambiguity for equal authority, and idempotent merging of already-resolved ambiguous records. `service._refresh` threads the verified `player_teams` directory into parsing, edition identity and ingest, and applies the same `clearance_blocked` eligibility to durable and live-only clearance derivation.

## 2. Changed files

| Path | Change |
| --- | --- |
| `fantasy_projections/sources.py` | Order-independent archive/PDF injury normalization and diagnostics: new candidate resolver/ambiguous-record helpers; `load_archive` injury grouping/latest-instant conflict handling (+502/−58 lines); `parse_report`/`parse_report_edition` order-independent matching, `listingConflicts`, slot-conflict anomalies and `player_teams` support; `latest_injuries(..., player_teams=...)`; `load_archive_report_editions` conflict anomalies, sorted canonical rows and invalid-timestamp anomaly. |
| `fantasy_projections/injury_report_history.py` | Durable intra-edition conflict normalization and history propagation: order-independent `_normalize_games`/`_normalize_statuses` (+ common-team preservation on ambiguous rows), canonical semantic basis/hash for conflict content, `ambiguousStatuses`/`intraEditionConflict` on `live_report_view`, disputed/ambiguous clearance blocking via `clearance_blocked`, conflict evidence in `_resolve_statuses`/`_resolve_team_submissions`/`status_as_of`/`replay_injuries_at`/`report_rows_as_of`/`coverage_report`, optional `player_teams` on `ingest_edition`/`edition_identity` (+674/−66 lines). |
| `fantasy_projections/service.py` | Order-independent `_latest_reports` with equal-instant conflict detection, provenance precedence and idempotence; `_refresh` passes verified `player_teams`, preserves ambiguous live records, applies clearance blocking to durable and live-only derivation and handles ambiguous archive conflicts (+307/−24 lines). |
| `fantasy_projections/test_d34b_injury_conflicts.py` | New focused regression suite (17 tests, synthetic contract-only fixtures) covering archive, PDF, durable normalization/resolution, merge helper and refresh integration. |

No other files in the track differ from the frozen baseline (track `__pycache__` removed before patch generation).

## 3. Implementation contract

- **Conflict tokens and fields.** New string constants `AMBIGUOUS_SAME_TIME_CONFLICTING_EDITIONS` and `AMBIGUOUS_INTRA_EDITION_CONFLICTING_REPORTS` (defined in both `sources.py` and `injury_report_history.py` with identical values) are the `statusSource`/`source` tokens for ambiguous records. Ambiguous records have `status=None`, `rawStatus=None`, `ambiguous=True`, `sameTimeConflict=True`, `statusPublishedAt`/`publishedAt` set to the normalized published instant, `team` set to the single common non-empty team if all candidates agree (else `None`), `detail=None`, and a sorted, deduplicated `ambiguousStatuses` list of candidates (`status` normalized lower-case, `rawStatus`, `team`, `detail`, `rawPlayer`, `statusSource`, `statusPublishedAt`). Intra-edition conflicts also carry `intraEditionConflict=True` and `provenance` `ambiguous_intra_edition_report_listing_conflict` (durable/PDF) or `ambiguous_same_time_archive_report_conflict` (archive loader); merge-level conflicts carry `provenance="ambiguous_same_time_report_conflict"`.
- **Archive loader.** For each `(game_id, player_id)`, `sources.load_archive` considers only rows with a parseable `report_time` at or before the normalized cutoff, picks the maximum instant, and resolves only rows at that instant: equivalent copies collapse; conflicting statuses/teams yield the ambiguous record above; an invalid timestamp row is skipped without hiding a valid neighbor. `load_archive_report_editions` groups by normalized publication instant, resolves matched rows per `(game, player)` with the same collapse/conflict rules (no verified team identity is supplied in archive load, so conflicting same-instant archive rows are emitted as all candidate rows plus a `conflicting_same_time_archive_injury_reports` anomaly), and records `invalid_report_time` anomalies. `sources.load_archive_report_editions(..., cutoff=..., observed_at=...)` keeps its existing payload contract; `matchedReports` may contain multiple rows per pair for ambiguous/resolved conflicts.
- **PDF parsers.** `sources.parse_report(layout, names, games, *, include_coverage=False, player_teams=None)` returns either a single listing dict, or an ambiguous record for contradictory statuses/teams. `sources.parse_report_edition(layout, names, games, *, observed_at=None, observed_at_source=None, source="NBA_INJURY_REPORT", source_files=None, player_teams=None)` keeps its A14b payload contract and adds `listingConflicts` diagnostics; conflicting rows keep all candidate entries in `matchedReports` with `line=None` (the original line numbers remain in `playerReports`/diagnostic candidates) so canonical content/hash is row-order independent. `player_teams` may be a dict keyed by player id or a callable; resolution happens only when the confirmed team selects a subset with a single normalized status and at most one team. Without a confirmed identity, opposite-team and same-team contradictions are both ambiguous. `submitted`/`submittedPairs` exclude any `(game, team)` marked both submitted and not-yet-submitted or both "No injuries" and an explicit listing; slot rows carry `ambiguousSlotStatuses` (`["not_yet_submitted","submitted"]` or `["explicit_listing","no_injuries_declaration"]`) and `status="conflict"`; anomalies include `team_both_submitted_and_not_yet`, `team_no_injuries_and_explicit_listing`, `conflicting_player_status_rows` (resolution `ambiguous` or `resolved_by_team_identity` with the selected status/team) and `invalid_report_time`.
- **Durable normalization and content identity.** `injury_report_history._normalize_games` merges duplicate game objects and duplicate `(team)` slots, sorts canonical metadata values, preserves `ambiguousSlotStatuses`, and sets slot `status="conflict"` when distinct slot statuses/candidates conflict. `_normalize_statuses` groups `matchedReports` by `(game, player)` and resolves order-independently (equivalent duplicates collapse deterministically; conflicting statuses/teams yield one `matchStatus="conflict"` ambiguous row with sorted `ambiguousStatuses` and common team preserved when all candidates share it; `player_teams` resolves only when justified). `_normalize_edition` computes `semanticSha256`/`editionId` from the canonicalized games, statuses (including ambiguous candidates sorted) and unmatched rows, so reversed rows/slots/games produce the same identity and exact repeats collapse to the existing content identity. Direct ingest of conflicting statuses or slots therefore produces explicit conflict evidence and does not bypass PDF-level ambiguity checks.
- **Durable resolution and historical queries.** `_resolve_statuses` emits ambiguous status rows with `status=None`, `ambiguous=True`, `sameTimeConflict`, `intraEditionConflict`, `ambiguousStatuses` (each with edition/diagnostic fields), `source`/`statusSource` token and provenance; same-instant conflicting editions and intra-edition ambiguous listings both resolve to ambiguity at that instant (a later independently identified edition remains the latest event). `status_as_of` adds `provenance.ambiguousStatusRows` and keeps missing evidence distinct (`statuses=[]`, `provenance.status="unavailable_no_report_editions"` with `ambiguousStatusRows=0`) from conflicting evidence (`ambiguous=True` rows with `ambiguousStatuses`, `ambiguousStatusRows>=1`); `replay_injuries_at` propagates `ambiguousRowsKnown`; `report_rows_as_of` emits every ambiguous candidate as a row with `ambiguous=True` and `intraEditionConflict` flags and never emits a derived clear from a disputed/ambiguous submission. `_resolve_team_submissions` returns `status="conflict"`, `slotStatus="conflict"`, `ambiguous=True`, `ambiguousSlotStatuses`, `clearingEligible=False`, `source` token and `intraEditionConflict` for conflicting slots; non-conflicting exact duplicate slots/games remain idempotent (`status="submitted"`, `clearingEligible=True`).
- **Clearance eligibility.** `injury_report_history.clearance_blocked(content, game_id, team, player_id, *, prior_raw_player=None, prior_detail=None, prior_names=())` returns `(blocked, evidence)`. Blocking occurs when the edition records a conflicting team submission anomaly for that game/team (`team_both_submitted_and_not_yet`, `team_no_injuries_and_explicit_listing`, `team_slot_conflict_in_edition`) or when `unmatchedStatuses` for that game/team plausibly continue the prior listing: candidate `matchedPlayerIds` include `player_id`, or the unresolved raw name is plausibly the same player by normalized token comparison (`_names_plausibly_same`: exact token multiset, sorted-concatenation equality, difflib ratio >= 0.8, or equal token count with at least one exact token and minimum per-token similarity >= 0.6), or (only when prior names are absent) matching injury detail. Clearly unrelated unmatched rows do not block. `_derive_and_store_clears`, `_resolve_statuses` derived clears, `report_rows_as_of` and `service._refresh` (durable canonical view or raw live-only edition) all call it; blocked statuses expose `clearanceBlocked=True`, `clearanceBlockedReason="unresolved_continuing_listing"`, `clearanceBlockedEditions` and `unresolvedContinuingListings`. Verified no-injury submissions still clear prior listings when no conflict/plausible continuation exists.
- **Refresh merge (`service._latest_reports`).** `_latest_reports(first, second)` is symmetric over the key union. `_merge_injury_reports` compares normalized instants (UTC or offset-aware, naive treated as UTC); the strictly later report wins; unparseable/missing times never raise and cannot beat a valid record. At equal instants: equivalent records (same normalized status and non-conflicting team) collapse via a deterministic preference key (official authority, source rank `NBA_INJURY_REPORT` > `NBA_INJURY_REPORT_ARCHIVE` > others, team presence, detail presence, canonical JSON); otherwise official sources (`NBA_INJURY_REPORT*` and the ambiguous tokens) outrank non-official legacy records, and equally authoritative contradictory records produce the merge ambiguous record above. Merging an already-resolved ambiguous record with itself or any of its constituent records is idempotent and order-independent. `player_teams` is built in `service._refresh` from verified `people` and passed to `sources.latest_injuries`, `history.ingest_edition` and `history.edition_identity` (new optional keyword arguments; existing callers remain valid).
- **Schema/migrations.** None added. Existing tables/columns (`injury_report_editions`, `injury_report_player_statuses`, `injury_report_team_submissions`, `injury_report_clears`, `inputs.future_injuries`, snapshots) are reused; no schema/contract version bumped (`report-edition-a14b-1` and the history contract version are unchanged). New fields on resolved/live records are additive and optional for older snapshots/rows; older editions lacking conflict fields resolve with the existing single-row path.

## 4. Verification commands and results

All commands run from the track root (or the applied baseline copy noted) with the pinned interpreter `/home/aether/Documents/fantasy/fantasy-projections/fantasy_projections/.venv/bin/python`:

- **Static compile check** (`py_compile.compile` of `injury_report_history.py`, `service.py`, `sources.py`, `test_d34b_injury_conflicts.py` to `/tmp` caches with `doraise=True`): all four compiled; 0 `__pycache__`/`.pyc` files left in the track.
- **New focused tests:**
  ```bash
  OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 NUMEXPR_NUM_THREADS=2 \
  PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=. <pinned-python> -m unittest \
  fantasy_projections.test_d34b_injury_conflicts -v
  ```
  Result: `Ran 17 tests in 1.231s — OK` (all 17 passed; list in §5).
- **Closest existing modules (combined):**
  ```bash
  OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 NUMEXPR_NUM_THREADS=2 \
  PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=. <pinned-python> -m unittest \
  fantasy_projections.test_injury_report_history \
  fantasy_projections.test_c08_injury_origin_history \
  fantasy_projections.test_source_coverage \
  fantasy_projections.test_import_integrity \
  fantasy_projections.test_replay_origin \
  fantasy_projections.test_final_coverage \
  fantasy_projections.test_c10b_origin_context \
  fantasy_projections.test_c16c_replay_scoring_evidence \
  fantasy_projections.test_ml_origin_universe
  ```
  Result: `Ran 162 tests in 17.533s — OK (skipped=5)`. Per module: `test_injury_report_history` 29 (skipped=3), `test_c08_injury_origin_history` 20 (skipped=1), `test_source_coverage` 14, `test_import_integrity` 14 (skipped=1), `test_replay_origin` 26, `test_final_coverage` 26, `test_c10b_origin_context` 12, `test_c16c_replay_scoring_evidence` 12, `test_ml_origin_universe` 9 — all OK.
- **Refresh/API module `test_projections`:**
  ```bash
  OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 NUMEXPR_NUM_THREADS=2 \
  PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=. <pinned-python> -m unittest \
  fantasy_projections.test_projections
  ```
  Result: `Ran 131 tests in 13.248s — FAILED (errors=4)`. All four errors are `PermissionError: [Errno 1] Operation not permitted` when the sandbox denies `ThreadingHTTPServer(("127.0.0.1", 0), ...)` loopback sockets: `LockInDecisionTest.test_task2_cli_api_shared_resolver_and_snapshot_expiry_immutability`, `PlayerScheduleCountsTest.test_integration_fixture_cli_api_and_three_one_game_distinctions`, `RetentionTest.test_closing_audit_cli_and_api_return_versioned_diagnostics`, `RetentionTest.test_refresh_api_validates_retention_days_before_refresh`. Running those same four tests on the untouched frozen baseline produced the identical four `PermissionError` errors (`Ran 4 tests — FAILED (errors=4)`), confirming an environment limitation, not a regression; the other 127 tests pass.
- **Patch verification:** generated with `subagent_work/d-goal-tools/make_patch.py` (4 changed files, 173,550 bytes). On a fresh copy `cp -a <baseline> /tmp/opencode/d34b-applycheck`: `git apply --check <patch>` printed nothing and exited 0; `git apply <patch>` exited 0; `diff -r /tmp/opencode/d34b-applycheck/fantasy_projections <track>/fantasy_projections` exited 0 with no differences. From the applied copy, `unittest fantasy_projections.test_d34b_injury_conflicts fantasy_projections.test_injury_report_history` ran 46 tests — OK (skipped=3).

## 5. Regression coverage

`fantasy_projections/test_d34b_injury_conflicts.py` (17 tests, synthetic/contract-only):

1. **Archive same-time conflict, both row orders, archive + durable history** (`ArchiveInjuryConflictTest.test_same_time_conflict_ambiguous_both_orders_archive_and_history`): Out/Available at the same instant yields `status=None`, `ambiguous=True`, both normalized candidates, identical edition identity in both orders; durable `status_as_of` ambiguity; `replay_injuries_at` ambiguity provenance; `model.forecast` does not emit `official_status_zero` and reports unknown/ambiguous availability.
2. **Archive latest-visible selection, equivalence, cutoff, later corrections, invalid timestamps** (`test_latest_visible_equivalence_correction_cutoff_and_invalid_times`): equivalent duplicates collapse to one Out edition; a later report beyond cutoff is invisible; an independently identified later correction wins in both orders and historical `published_only` read before it still sees Out; a garbled `report_time` row is skipped with an `invalid_report_time` anomaly while the valid neighbor remains.
3. **Valid Out/Doubtful zero forecast vs missing vs conflicting** (`test_archive_valid_out_doubtful_zero_and_missing_distinct_from_conflict`): empty history has `statuses=[]`, `provenance.status="unavailable_no_report_editions"`, `ambiguousStatusRows=0`; latest Doubtful and Out each yield `forecastBasis="official_status_zero"` with the corresponding reason code.
4. **Cross-team PDF conflict requires team identity** (`PdfReportConflictTest.test_cross_team_conflict_resolution_requires_team_identity`): `parse_report` and `parse_report_edition` in both row orders keep both raw rows (`Available/DEN`, `Out/LAL`) and report ambiguous conflict without `player_teams`; with confirmed Denver identity both resolve to Available/DEN and `listingConflicts.resolution="resolved_by_team_identity"`; durable status is available/DEN and never authoritative LAL Out.
5. **Same-team PDF conflict is unresolvable ambiguity** (`test_same_team_conflict_is_ambiguous_in_both_orders`): both statuses tagged Denver stay ambiguous in `parse_report`, edition `matchedReports` and `listingConflicts`, durable `status_as_of` (`provenance.ambiguousStatusRows=1`), `report_rows_as_of` emits both ambiguous rows, and `model.forecast` is unknown/ambiguous rather than zero.
6. **Exact duplicate row / genuine clearance controls** (`test_exact_duplicate_and_valid_clear_controls`): repeated identical PDF line collapses to the single-row `matchedReports`, same edition identity/idempotent re-ingest, resolved Out; a later verified two-team "No injuries" edition clears to `not_listed` with one clear row.
7. **Contradictory team submissions and No-injuries + explicit listing** (`test_submission_conflicts_no_injuries_not_yet_and_listing_preserved`): "No injuries" + "Not yet submitted" excludes DEN from `submitted` coverage and yields slot `status="conflict"`, `ambiguousSlotStatuses=["not_yet_submitted","submitted"]`, and `team_both_submitted_and_not_yet`; "No injuries" + explicit Out listing for another player preserves the explicit Out row for inspection, yields slot conflict `["explicit_listing","no_injuries_declaration"]` and `team_no_injuries_and_explicit_listing` in both line orders.
8. **Direct ingest contradictory `matchedReports` and canonical hash** (`test_direct_ingest_duplicate_matched_reports_canonical_hash`): Out/Available direct rows produce ambiguous resolution in both orders with identical `editionId`/identity before storage; exact repeated row matches the single-row identity; cross-team direct conflict resolves to Available/DEN only with `player_teams` and stays ambiguous without it.
9. **Direct ingest conflicting slots, single and duplicate game objects** (`test_direct_ingest_conflicting_slots_single_and_duplicate_games`): all four order/shape permutations share one edition identity; prior Out remains `out` and not cleared with zero clear rows; team submission is `conflict`, `ambiguous=True`, `clearingEligible=False`; exact duplicate slots/games are idempotent and match a single clean submitted edition.
10. **Uncertain player matching blocks clearance; duplicate raw name ambiguity** (`test_direct_ingest_clearance_blocked_by_typo_and_ambiguous_candidates`): prior Denver Out is not cleared by `Player, Tst` with the same injury detail (`clearanceBlocked=True`, `unresolvedContinuingListings`, no clear row, `report_rows_as_of` has no cleared row); an identical raw name matching two directory players keeps both candidate IDs in the unresolved listing and clears neither.
11. **Unrelated unmatched row does not erase a valid listing** (`test_unrelated_unmatched_does_not_block_valid_clear`): the explicitly listed player stays Out; the unlisted prior player is validly cleared to `not_listed`.
12. **Equal-instant merge helper order, idempotence, precedence, bad timestamps** (`ServiceMergeAndRefreshTest.test_latest_reports_equal_instant_orders_idempotence_and_precedence`): archive Out vs live Available at equal UTC/offset instants yields identical ambiguous merge in both orders and after re-merging either side/itself; equivalent archive/live Out prefer `NBA_INJURY_REPORT` provenance; non-official legacy vs live official yields Available; malformed timestamp never raises and loses to valid evidence; a strictly later report wins in either order.
13. **Refresh PDF cross-team / same-team ordering parity** (`test_refresh_pdf_cross_team_and_same_team_ordering_parity`): separate clean databases refreshed with each PDF row order produce identical availability, `future_injuries`, forecast basis and `status_as_of`; cross-team resolves Available/DEN (`assumes_playing`), same-team yields unknown/ambiguous (`assumes_playing`, not zero), valid Out control yields `official_status_zero`.
14. **Live-only vs durable refresh parity** (`test_refresh_live_only_pdf_conflict_parity_matches_durable`): both persisting and forced persistence-failure refreshes in both row orders produce equal forecast basis, availability status/team/ambiguity and merged `future_injuries` for cross-team and same-team conflicts; live-only stores zero editions and no durable status; durable has one edition. (This test exposed and drove the common-team parity fix in `_normalize_statuses`.)
15. **Contradictory submission refresh, durable and live-only** (`test_refresh_contradictory_submission_no_clear_durable_and_live_only`): with prior durable Out, "No injuries" + "Not yet submitted" in both line orders and both persistence modes never issues `not_listed`; Out remains and zero forecast persists.
16. **No injuries + explicit listing refresh, durable and live-only** (`test_refresh_no_injuries_plus_listing_preserves_explicit_row`): both line orders and both persistence modes keep the prior Out uncleared, preserve the explicit Out listing in durable content, and leave zero clear rows.
17. **Unresolved typo and ambiguous-directory refresh, durable and live-only** (`test_refresh_unresolved_typo_and_ambiguous_directory_no_clear`): prior Out remains uncleared/out with zero clear rows and `official_status_zero` forecast in both persistence modes; ambiguous same-name directory keeps both candidate IDs in `unresolvedContinuingListings` and neither player is cleared.

## 6. Limitations, handoff and merge instructions

- **Dependencies and recommended integration order.** Follow the roadmap merge sequence: establish D12's observation cutoff first; integrate **D34b together with D15** (D15's observation cutoff/team eligibility and this PDF/durable conflict resolver are interdependent), after reconciling shared archive parser edits with **D33/D34** (D34 owns independent box/team archive paths in `sources.py`; this patch's archive edits are confined to the `injury_report` stream and injury report-edition loader); then integrate **D36** (Sleeper primary live source) against the merged D12/D15/D34b injury path, keeping the PDF parser, edition ledger and archive functions active as secondary verification, fallback and official history. D36's primary/secondary selection and conflict diagnostics must exercise agreement and conflict with PDF in both directions per the roadmap.
- **Shared-file collision points (function/schema level).**
  - `fantasy_projections/sources.py`: D34b adds module-level injury-resolution helpers immediately after `norm` (baseline line ~38), modifies the `load_archive` injury loop (baseline ~536–550), `parse_report` (baseline 576), `parse_report_edition` (baseline 665), `latest_injuries` signature/body (baseline 918, 965–977), and `load_archive_report_editions` (baseline 981–1115). D34/D33 touch the box/team loaders and validation helpers in the same module; D36 will touch live source selection and likely `latest_injuries`/new Sleeper adapter; D15 may touch parser eligibility. Reconcile by function/hunk, keep `player_teams` optional on all four public functions (`parse_report`, `parse_report_edition`, `latest_injuries`, plus history `ingest_edition`/`edition_identity`).
  - `fantasy_projections/service.py`: D34b replaces `_latest_reports` (baseline line 377) and adds merge helpers at line 374+, extends `_injury_ingest_outcome` (baseline 1370), `_injury_outcome_identity` (1389), `_injury_canonical_live_view` (1411), `_injury_live_view_matches` (1421+), and modifies the `service._refresh`/`_refresh_build` injury sections (baseline 1917–2100, 2133–2160). D15 edits the same refresh injury assembly/cached-row eligibility and the follow-up invalid-timestamp fixes; D36 edits source selection in the same refresh region; D12 may touch timing/cutoff. Merge D15 and D34b together before D36; rerun refresh publication tests.
  - `fantasy_projections/injury_report_history.py`: D34b adds helpers at baseline 558+ and modifies `_normalize_games` (558), `_normalize_statuses` (599), `_normalize_edition` semantic basis (666–780), `_derive_and_store_clears` (905), `ingest_edition` (1007), `edition_identity` (1543), `live_report_view` (1563), `_resolve_statuses` (1992), `_resolve_team_submissions` (2222), `status_as_of` (2471), `replay_injuries_at`, `report_rows_as_of` (3117), `coverage_report` (3322). D15 likely touches the resolver/assembly functions in this module; reconcile `_resolve_statuses`/`status_as_of`/`live_report_view` at function level and keep D15's observation and team-eligibility rules intact.
- **Coordinator checks.** After integrating, rerun the 17 D34b tests plus `test_injury_report_history`, `test_c08_injury_origin_history`, `test_source_coverage`, `test_import_integrity`, `test_replay_origin`, `test_final_coverage`, `test_c10b_origin_context`, `test_c16c_replay_scoring_evidence`, `test_ml_origin_universe`, and `test_projections` in a loopback-capable runner (the 4 HTTP tests fail only because this sandbox forbids loopback sockets). Rerun D15's malformed-cached-row and equal-time injury cases alongside D34b's archive/PDF/durable/refresh conflict fixtures, and D36's online refresh agreement/conflict tests against the merged resolver. Confirm no main snapshot/forecast contract changes: no schema migration or version bump is included.
- **Portable reproduction command** (from the integrated source root with pinned Python):
  ```bash
  OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 NUMEXPR_NUM_THREADS=2 \
  PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=. <pinned-python> -m unittest \
  fantasy_projections.test_d34b_injury_conflicts -v
  ```
  Expected: 17 tests OK. The inline probe in §1 expects `archive[out_first]`/`archive[available_first]` both `status=None ambiguous=True`, both `merge[...]` ambiguous with `AMBIGUOUS_SAME_TIME_CONFLICTING_EDITIONS`, both `parse_report[...]` ambiguous, edition `matchedReports=[('Available','DEN'),('Out','LAL')]` with `conflicting_player_status_rows`, both `durable_normalize[...]` ambiguous, both `parse_report_coverage[...]` `submitted_DEN=False`, and both `parse_report_edition_noinj_listing[...]` `status=conflict` with `team_no_injuries_and_explicit_listing`.
- **Limitations.** All fixtures are synthetic/contract-only; no network access and no real-data or real-edition verification was performed (real archive/PDF editions, actual provider rows and the main database were not read or modified). Cross-team resolution depends on a caller-supplied verified `player_teams` mapping; when no verified identity is available the record stays explicitly ambiguous rather than guessing. Name-based clearance blocking is deliberately conservative heuristic matching (`_names_plausibly_same`), so an unrelated unmatched listing whose raw name is extremely similar to a prior name could block an omission-based clear until a later verified report disambiguates; clearly unrelated names do not block. No verified intra-edition correction ordering exists in the PDF/archive inputs, so contradictory rows at one instant remain unresolved (explicit ambiguity) rather than selecting a winner. Older stored editions without conflict fields continue through the existing single-listing resolution path; no migration was required. Temporary scratch paths `/tmp/opencode/d34b-*` were removed after verification.

Only this report and the focused patch were written in main `implementation/`; no main source, plan, DB, backup, frozen baseline or other-track edits were made.
