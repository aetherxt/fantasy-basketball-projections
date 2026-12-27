# D40 — Select the advanced-context forecast game by local game date, not the UTC issue date

**Assignment:** D40 (corrective goal D; [dispatch brief](goal-corrective-d-dispatch-brief-20261225-181422.md), roadmap [`plan/next-model-improvements.md`](../plan/next-model-improvements.md) lines 301–307).
**Status:** implementation complete in isolated track; no main source/plan edits; no candidate activation.
**Baseline:** run stamp `20261225-181422`; `fantasy_projections/subagent_work/fantasy-projections-baseline-goal-corrective-d-20261225-181422`; source tree SHA-256 `06697e766a6374be93e3655c5ffb99e4ddad8584ca7fd5cb6f9cc7c8a43f36dd`; plan SHA-256 `6cc08c85175fe881e3dec80a80f9b50f1386d06a0ad0868242137db95885d178`.
**Track:** `fantasy_projections/subagent_work/fantasy-projections-track-goal-corrective-d40-20261225-181422`.
**Focused patch:** `implementation/goal-corrective-d40-patch-20261226-115202.diff` (SHA-256 `1dda34218e01dbf699a19bed2a0e02739a38dd14a1e7547443977e91933067b0`; 2 changed files: 1 source file + 1 new test module).

## 1. Scope and defect fixed

**Observed before (baseline).** `service.attach_advanced_context` computed `issued_day = utc_order.utc_date_text(issued)` (the UTC calendar date of the snapshot issue instant) and filtered forecast games with `str(game.get("date", "")) >= issued_day`, then chose `upcoming[0]` or fell back to `games[-1]`. Forecast game `date` values follow the shared NBA/Eastern game-local date convention, so for an evening ET refresh after 19:00 ET (already the next UTC day) an unplayed game on the same ET date sorts before the UTC `issued_day` and is skipped. The lookup therefore targeted a later game, and the attached explanatory payload named that wrong `forecastGameId`/`forecastDate` (and consequently `rolling.targetDate`) even though the lookup remained read-only and explanatory-only. The `as_of` argument did correctly remain the snapshot issue instant.

For the roadmap reproduction, a snapshot issued `2026-12-11T01:00:00+00:00` (2026-12-10 20:00 ET) had forecast games `g1` dated `2026-12-10` (tipoff `2026-12-11T03:00:00+00:00`, 22:00 ET, still unplayed) opponent `LAL`, and `g2` dated `2026-12-12` (tipoff `2026-12-12T00:30:00+00:00`) opponent `BOS`. With `advanced_stats.lookup_player` stubbed, the baseline called it with `target_date="2026-12-12"`, `game="g2"`, `opponent="BOS"` and returned `forecastGameId="g2"`, `forecastDate="2026-12-12"`, `rolling.targetDate="2026-12-12"` instead of the next game `g1` dated `2026-12-10` with opponent `LAL`.

**Expected/after.** Target selection uses game-local ET dates and available tipoffs against the snapshot's own ET issue date while preserving stored forecast ordering and the exact snapshot issue instant as `as_of`: the same probe calls lookup with `target_date="2026-12-10"`, `game="g1"`, `opponent="LAL"`, `as_of="2026-12-11T01:00:00+00:00"` and returns `forecastGameId="g1"`, `forecastDate="2026-12-10"`, `rolling.targetDate="2026-12-10"` (and normalized top-level `targetDate="2026-12-10"`).

**Reproduction probe** (synthetic contract-only probe at `/tmp/opencode/d40-probe.py`, run from `<baseline-or-track-root>`):

```python
# /tmp/opencode/d40-probe.py (synthetic contract-only probe)
import json
from unittest import mock
from fantasy_projections import service

pid = "1627750"
games = [
    {"gameId": "g1", "date": "2026-12-10", "opponent": "LAL",
     "tipoff": "2026-12-11T03:00:00+00:00"},
    {"gameId": "g2", "date": "2026-12-12", "opponent": "BOS",
     "tipoff": "2026-12-12T00:30:00+00:00"},
]
value = {
    "issuedAt": "2026-12-11T01:00:00+00:00",
    "leagueId": 1, "leagueName": "Synthetic", "rosterId": 1,
    "people": {pid: {"id": pid, "name": "Synthetic Player", "team": "DEN",
                     "nbaTeamId": "1610612743"}},
    "forecasts": {pid: games},
}
calls = []
def fake_lookup(db, player, **kwargs):
    calls.append(kwargs)
    return {
        "available": True, "explanatoryOnly": True, "affectsDefaultForecast": False,
        "rolling": {"targetDate": kwargs.get("target_date")}, "recentGames": [],
    }
response = {"player": value["people"][pid], "games": games}
with mock.patch("fantasy_projections.advanced_stats.lookup_player", side_effect=fake_lookup):
    out = service.attach_advanced_context(None, value, pid, response)
print("lookup_args", json.dumps({k: calls[0].get(k) for k in
      ("as_of", "target_date", "game", "opponent")}, sort_keys=True))
ctx = out.get("advancedContext") or {}
print("advancedContext", json.dumps({
    "forecastGameId": ctx.get("forecastGameId"),
    "forecastDate": ctx.get("forecastDate"),
    "rollingTargetDate": (ctx.get("rolling") or {}).get("targetDate"),
}, sort_keys=True))
```

Command:

```bash
cd <baseline-or-track-root>
OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 NUMEXPR_NUM_THREADS=2 \
PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=. \
/home/aether/Documents/fantasy/fantasy-projections/fantasy_projections/.venv/bin/python \
/tmp/opencode/d40-probe.py
```

Before (baseline):

```text
lookup_args {"as_of": "2026-12-11T01:00:00+00:00", "game": "g2", "opponent": "BOS", "target_date": "2026-12-12"}
advancedContext {"forecastDate": "2026-12-12", "forecastGameId": "g2", "rollingTargetDate": "2026-12-12"}
```

After (track):

```text
lookup_args {"as_of": "2026-12-11T01:00:00+00:00", "game": "g1", "opponent": "LAL", "target_date": "2026-12-10"}
advancedContext {"forecastDate": "2026-12-10", "forecastGameId": "g1", "rollingTargetDate": "2026-12-10"}
```

**Implemented.** Added private selection helpers in `fantasy_projections/service.py` and rewrote the target-selection/payload-attachment part of `service.attach_advanced_context`:

- `_advanced_forecast_tipoff(game)` reads the first parseable timezone-qualified tipoff from `verifiedTipoff`, `effectiveTipoff`, `tipoff`, `scheduledTipoff` using the shared `schedule.parse_timestamp` contract (so date-only/timezone-less values are ignored rather than guessed as UTC midnight); official `verifiedTipoff` wins over scheduled values.
- `_advanced_forecast_game_day(game)` resolves the ET game-local date: date-only forecast `date` values are read directly, timestamp spellings convert to their ET calendar date, and missing/invalid dates fall back to the ET date of a parseable tipoff (or `None`).
- `_advanced_context_issue_day(issued)` resolves the ET calendar date of the snapshot issue value; full timestamps convert to ET, while a legacy date-only `issuedAt` is read as the declared calendar date rather than shifted back a day as UTC midnight.
- `_select_advanced_forecast_game(games, issued)` walks the snapshot forecast rows in stored upcoming-game order, skips non-dict rows and rows whose game-local date is before the ET issue date, skips rows whose available tipoff is at or before the issue instant, requires a parseable tipoff to prove an undated row is upcoming, and takes the first eligible stored row (preserving equal-date stored order). When no row is provably upcoming (stale/legacy snapshots), it preserves the baseline fallback to the last stored game.
- `attach_advanced_context` keeps `as_of=issued` exactly unchanged, passes normalized `target_date` (or `None`), `team`, `opponent`, `game` and `recent=5`, and only attaches `advancedContext` when the lookup returns a dict with truthy `available` and a dict `rolling`; it sets `forecastGameId`, `forecastDate`, top-level `targetDate` and `rolling.targetDate` consistently to the selected game before attaching. Empty/missing games or blank `issuedAt` return unchanged without calling lookup; unavailable/malformed/failed lookups return the response unchanged. Forecasts and other response fields are never mutated.

## 2. Changed files

| Path | Change |
| --- | --- |
| `fantasy_projections/service.py` | Added `_advanced_forecast_tipoff`, `_advanced_forecast_game_day`, `_advanced_context_issue_day`, `_select_advanced_forecast_game`; rewrote `attach_advanced_context` target selection to use ET game-local dates/tipoffs and stored forecast order, keeping `as_of` as snapshot issue instant, normalizing target fields, and returning unchanged on empty/malformed/unavailable/failed lookup. |
| `fantasy_projections/test_d40_local_game_date.py` | New focused synthetic regression suite (19 tests: 17 unit tests through `attach_advanced_context` + 2 public CLI/HTTP route integration tests with a temporary SQLite DB and stubbed lookup). |

## 3. Implementation contract

- **Issue date:** `_advanced_context_issue_day(issued)` returns the `America/New_York` (`sources.ET`) calendar date of a full timestamp (`Z`/offset spellings included); a legacy date-only snapshot `issuedAt` (`YYYY-MM-DD`) is treated as that declared local date; unparseable values deterministically fall back to a valid date prefix or `None` (no crash).
- **Game date:** `_advanced_forecast_game_day(game)` treats forecast `date` as the shared NBA/Eastern game-local date. Date-only values are used as-is; full timestamps convert to the ET calendar date; missing/invalid dates fall back to the ET date of a parseable tipoff when present, else `None`.
- **Tipoff:** `_advanced_forecast_tipoff(game)` checks `verifiedTipoff`, `effectiveTipoff`, `tipoff`, `scheduledTipoff` in that precedence using `schedule.parse_timestamp` (explicit timezone required). Date-only/naive strings are skipped rather than treated as midnight UTC.
- **Selection order and rules:** rows are examined in the snapshot's stored forecast order (`response["games"]` when that key is present and not `None`, else `value["forecasts"][pid]`); non-dict rows are ignored. The first row whose ET game date is `>=` the ET issue date and, when a parseable tipoff exists, strictly after the snapshot issue instant wins. Undated rows qualify only when a parseable tipoff proves them upcoming; dated rows with tipoff at/before issue (completed/in-progress) are skipped. If no row qualifies (e.g., all stored games are already completed in a stale/legacy snapshot), the last stored dict row is returned to match the baseline fallback. Empty/non-list `games` yields no target and the response is returned unchanged without calling lookup.
- **Advanced lookup arguments:** `advanced_stats.lookup_player(db, pid, as_of=issued, target_date=<ISO date or None>, team=<person.nbaTeamId or person.team>, opponent=<target.opponent>, game=<target.gameId>, recent=5)`. `as_of` is always the exact unmodified snapshot `issuedAt` string; `target_date` is the normalized ISO game-local date (`None` only when the selected fallback row has neither date nor tipoff).
- **Attached payload:** attaches only when lookup returns a `dict` with truthy `available` and a `dict` `rolling`. Sets `forecastGameId=target.gameId`, `forecastDate=target_date`, `targetDate=target_date` and `rolling.targetDate=target_date` so `forecastGameId`, `forecastDate`, `rolling.targetDate`, top-level `targetDate` and the lookup arguments all name the same next game. Lookup `explanatoryOnly`/`affectsDefaultForecast` flags are preserved; no forecast distribution, scoring, schedule, snapshot or DB write behavior changes.
- **Unchanged/failure behavior:** blank/missing `issuedAt`, non-dict response, empty/non-list games, lookup `available: false`, non-dict/malformed payload, missing/non-dict `rolling`, or raised lookup exception all return the original response object unchanged (no `advancedContext` key added/mutated).
- **Schema/migration/version:** none added; pure read-only selection change in `service.py`; older snapshot/legacy row handling is additive and backward-compatible.

## 4. Verification commands and results

All commands run from the track root with the pinned Python and environment prefix:

```bash
OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 NUMEXPR_NUM_THREADS=2 \
PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=. <pinned-python> ...
```

Static compile:

```bash
<pinned-python> -m py_compile fantasy_projections/service.py fantasy_projections/test_d40_local_game_date.py
```

Result: exit 0 (compiled cleanly).

New focused suite:

```bash
OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 NUMEXPR_NUM_THREADS=2 \
PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=. <pinned-python> -m unittest \
fantasy_projections.test_d40_local_game_date -v
```

Result: `Ran 19 tests in 0.115s — OK`.

Closest existing modules (chosen for advanced-context attachment, CLI/HTTP player-lookup/history routes and API parity):

```bash
OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 NUMEXPR_NUM_THREADS=2 \
PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=. <pinned-python> -m unittest \
fantasy_projections.test_advanced_stats -v
```

Result: `Ran 14 tests in 1.453s — OK`.

```bash
... -m unittest fantasy_projections.test_history_window -v
```

Result: `Ran 9 tests in 0.375s — OK (skipped=1)` (`RealHistoryWindowTest` skipped because the baseline restored DB is absent from the isolated track; all 8 synthetic tests passed).

```bash
... -m unittest fantasy_projections.test_thresholds -v
```

Result: `Ran 20 tests in 1.356s — OK` when loopback binding is available. Note: inside the sandbox two `ThresholdServiceApiCliTest` HTTP tests fail only with `PermissionError: [Errno 1] Operation not permitted` when binding `127.0.0.1`; rerunning those with loopback escalation (`ThresholdServiceApiCliTest`, 3 tests) and then the whole module passed 20/20.

Patch generation and verification:

```bash
python3 .../subagent_work/d-goal-tools/make_patch.py \
  .../fantasy-projections-baseline-goal-corrective-d-20261225-181422 \
  .../fantasy-projections-track-goal-corrective-d40-20261225-181422 \
  .../implementation/goal-corrective-d40-patch-20261226-115202.diff
# wrote .../goal-corrective-d40-patch-20261226-115202.diff (30836 bytes); 2 changed files
#   M fantasy_projections/service.py
#   A fantasy_projections/test_d40_local_game_date.py

sha256sum implementation/goal-corrective-d40-patch-20261226-115202.diff
# 1dda34218e01dbf699a19bed2a0e02739a38dd14a1e7547443977e91933067b0

cp -a <baseline> /tmp/opencode/d40-applycheck
cd /tmp/opencode/d40-applycheck
git apply --check <patch>   # exit 0, no output
git apply <patch>           # exit 0
diff -r /tmp/opencode/d40-applycheck/fantasy_projections <track>/fantasy_projections
# exit 0 (tree matches track exactly)
```

The defect probe outputs before/after are recorded in §1. Temporary scratch paths `/tmp/opencode/d40-*` were removed after verification. The full test suite was not run, per the dispatch brief.

## 5. Regression coverage

All fixtures are synthetic/contract-only. `fantasy_projections/test_d40_local_game_date.py` covers:

1. **Main 20:00 ET defect** — issued `2026-12-11T01:00:00+00:00` (20:00 ET), unplayed same-ET-date `g1` (`2026-12-10`, tipoff 22:00 ET, `LAL`) plus later `g2` (`2026-12-12`, `BOS`): selects `g1`, verifies lookup `as_of`/`target_date`/`game`/`opponent`/`team`/`recent`, `forecastGameId`, `forecastDate`, `rolling.targetDate`, and response/value immutability; also covers response without `games` falling back to snapshot forecasts.
2. **Daytime issue before any game date** — 10:00 ET issue with forecast dates `2026-12-12` and `2026-12-14` selects earliest `2026-12-12`.
3. **Same ET date early game already tipped** — at 20:00 ET, 19:00 ET same-date game is skipped and later 23:00 ET same-date game is selected (does not jump to next date).
4. **Issue after tipoff** — 23:00 ET issue skips 22:00 ET game and selects next game; tipoff equal to issue instant is treated as not upcoming.
5. **Verified tipoff precedence** — `verifiedTipoff` overrides scheduled `tipoff` both when actual start already passed and when delayed actual start remains upcoming.
6. **DST** — July EDT issue converts to correct ET calendar date (`2026-07-10`) and selects same-ET-date game.
7. **Late completed game / absent from forecasts** — a previous-ET-day late game dated `2026-12-09` (tipoff `2026-12-10T03:00:00+00:00`, UTC date equal to issue date) is excluded in favor of `2026-12-10`; same selection when completed game is absent from forecast list.
8. **Date-only legacy snapshot rows** — date-only `issuedAt` (`2026-12-10` picks `2026-12-10`; `2026-12-11` excludes it) and date-only forecast rows without tipoffs; full 20:00 ET issue with date-only rows; timestamp game `date` spelling normalizes to ET date `2026-12-10`.
9. **Missing/invalid dates** — missing date derives ET date from tipoff; missing date and tipoff skipped when a dated game exists; only unprovable row falls back to last stored row with `target_date`/`forecastDate`/`rolling.targetDate`/`targetDate` all `None`.
10. **All games past** — no qualifying row preserves last-stored-game fallback.
11. **Stored order preservation** — equal-date legacy rows select first stored row.
12. **Team fallback** — person without `nbaTeamId` passes `team` string to lookup.
13. **Payload target normalization** — stale stub `targetDate`/`rolling.targetDate` values are overwritten with selected `2026-12-10`/`g1`; `explanatoryOnly` and `affectsDefaultForecast` preserved.
14. **Empty/non-list forecasts and blank issue** — response returned unchanged, no `advancedContext`, lookup not called (including non-dict/missing `games`, empty forecast list, non-list `games`, blank `issuedAt`).
15. **Lookup unavailable/malformed/failed** — `available: false`, `None`, string, list, missing `available`, missing/`None`/non-dict `rolling`, and raised exception all return the original response unchanged with no `advancedContext`.
16. **Public CLI integration** — temporary SQLite DB with legacy snapshot; `player-lookup` CLI path calls stubbed lookup for `g1`/`2026-12-10`/`LAL` with exact `as_of`, preserves game order `["g1", "g2"]`, and emits consistent `advancedContext` fields.
17. **Public HTTP route integration** — handler `run_api()` route dispatch for `GET /api/v1/leagues/1/players/1627750/projections?rosterId=7` against the temporary DB/stubbed lookup returns status 200 with the same selected game, lookup arguments, game order and consistent `advancedContext` fields (loopback-socket-free seam for sandbox portability).

## 6. Limitations, handoff and merge instructions

- **Dependencies and shared-file collisions — D16/D37 lookup owners.** D40 edits only `fantasy_projections/service.py` (new private helpers immediately above `attach_advanced_context` plus the rewritten `attach_advanced_context` function). `service.py` is shared with D16/D37 lookup/history owners: their edits to `player_history`/history aggregates or other lookup code should merge at file/function level without overlapping this hunk; keep `attach_advanced_context`'s signature and `advanced_stats.lookup_player` call contract intact, and re-verify no other assignment implemented alternative target selection in the same function. Recommended integration order: apply D16/D37 service changes first (or together) and reconcile `attach_advanced_context` as D40's single function-level hunk, then rerun `test_d40_local_game_date`, `test_advanced_stats`, `test_history_window`, `test_thresholds`, and any D16/D37 service/API tests.
- **No schema/migration:** no schema, table, migration or contract version change; no forecast distribution, scoring or replay behavior change. `as_of` remains the snapshot `issuedAt` instant; attached fields are explanatory-only.
- **Coordinator checks:** run the full suite, verify `service.py` merge collisions with D16/D37, run player-lookup CLI/HTTP and history API tests plus advanced-stats tests (`test_d40_local_game_date`, `test_advanced_stats`, `test_history_window`, `test_thresholds`), confirm forecast distribution/scoring outputs are byte-identical before/after on a restored snapshot, and optionally sanity-check `advancedContext` fields on a real restored DB snapshot if available. In sandboxed runs, loopback HTTP tests (`test_thresholds` API tests) need local `127.0.0.1` binding permission; the D40 HTTP route regression itself uses a socket-free handler seam.
- **Portable reproduction command** (from integrated source root with pinned Python/PYTHONPATH):
  ```bash
  OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 NUMEXPR_NUM_THREADS=2 \
  PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=. <pinned-python> -m unittest \
  fantasy_projections.test_d40_local_game_date -v
  ```
  Expected: `Ran 19 tests ... OK`. The §1 probe on a 20:00 ET snapshot expects `game="g1"`, `target_date="2026-12-10"`, `opponent="LAL"`, `as_of="2026-12-11T01:00:00+00:00"`, and matching `forecastGameId`/`forecastDate`/`rolling.targetDate`.
- **Limitations:** synthetic/contract-only fixtures only; no network access or real-data verification was available/performed. Legacy date-only/missing-date behaviors and stored-order fallback are implemented deterministically against the documented schedule contract rather than real historical snapshots. No unresolved implementation blocking issues remain.

Only this report and the focused patch were written in main `implementation/`; no main source, plan, DB, backup, frozen baseline or other-track edits were made. Temporary scratch paths `/tmp/opencode/d40-*` were removed after verification.
