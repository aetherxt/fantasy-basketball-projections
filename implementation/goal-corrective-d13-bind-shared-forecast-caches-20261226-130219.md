# D13 — Bind shared forecast caches to the origin and consumed context

**Assignment:** D13 (corrective goal D; [dispatch brief](goal-corrective-d-dispatch-brief-20261225-181422.md), roadmap [`plan/next-model-improvements.md`](../plan/next-model-improvements.md) lines 98–102).
**Status:** implementation complete in isolated track; no main source/plan edits; no candidate activation.
**Baseline:** run stamp `20261225-181422`; `fantasy_projections/subagent_work/fantasy-projections-baseline-goal-corrective-d-20261225-181422`; source tree SHA-256 `06697e766a6374be93e3655c5ffb99e4ddad8584ca7fd5cb6f9cc7c8a43f36dd` (282 files); plan SHA-256 `6cc08c85175fe881e3dec80a80f9b50f1386d06a0ad0868242137db95885d178`.
**Track:** `fantasy_projections/subagent_work/fantasy-projections-track-goal-corrective-d13-20261225-181422`.
**Focused patch:** `implementation/goal-corrective-d13-patch-20261226-130219.diff` (SHA-256 `168b621fcbcc7c51f50a60a112a9a718bfd5b88d409042b1cec1ad2bb19c8da6`; 2 changed files: `replay_origin.py` modified (+393/−27 lines) + new test module).

## 1. Scope and defect fixed

**Observed before (baseline).** `replay_origin.production_forecast` cached three reusable objects in the caller-supplied `profile_cache` dict using keys that ignored the origin and most consumed evidence:

- profile key `(player, target_day, profile_team, display_team, player_team, include_role, role_ablated, role_cutoff_date, source_rows_digest)` — omitted origin, HMM params/version, pace map, role-event content/provenance, evidence scope, scoring weights/version, policy and evidence ablations;
- context key `(profile_team, opp_team, cutoff_day, "context")` — omitted origin, team rows/defense/pace content and scope;
- closing key `(home_id, away_id, target_day, "closing")` — omitted origin, closing model payload/coefficients and team rows and scope.

Consequences reproduced below: the same target appearance rows at two origins with differing role/team/closing evidence returned another origin's cached profile, matchup and closing probability when a comparative caller shared one `profile_cache`. Losing the HMM also still retrieved a role-context-adjusted profile through the cache; changing a signal to ablated/not_requested did not reliably isolate cache entries. `form_validation.fantasy_comparison` shares one `profile_cache` across game-day forecasts (`evidence_for(target_day)`) and weekly-origin forecasts (`evidence_for(first_day)`); on baseline its per-forecast results differed from fresh-cache computation for the second game of a synthetic week.

**Expected/after.** Every production forecast cache entry is scoped by canonical origin/cutoff, mode/ablations, scoring/scope/model version and the immutable consumed evidence actually used: source rows; role events + C17 provenance, HMM params and pace map for the role-active profile; team rows digest for matchup context and closing; closing model payload digest for closing probability. Shared-cache results equal fresh-cache results in both directions for the same evidence, while repeated within-origin calls still hit the cache and reuse objects.

**Reproduction probe** (synthetic contract-only fixture: 28 coherent box rows with reconciled closing features, 28 synthetic team-game rows per side, fitted HMM, synthetic closing model; origin A `2026-12-01T12:00:00+00:00` with role digest A / def 108 / pace 100 / closing coefficients `(0.15,0.25,0.10)` vs origin B `2026-12-01T18:00:00+00:00` with corrected role event/digest B / def 101 / pace 108 / closing coefficients `(0.03,-0.40,-0.15)`; identical target appearance rows). Script `/tmp/opencode/d13/probe.py` (temporary, removed after verification) contained the fixture builder and called `replay_origin.production_forecast(..., include_calibration=False, n=32, seed=7)` with `profile_cache=shared` (A then B) compared with fresh `{}` caches for each origin, plus the reverse order.

Command (run from baseline root, then track root):

```bash
cd <baseline-or-track-root>
OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 NUMEXPR_NUM_THREADS=2 \
PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=. \
/home/aether/Documents/fantasy/fantasy-projections/fantasy_projections/.venv/bin/python \
/tmp/opencode/d13/probe.py
```

Before (frozen baseline):

```text
shared A == fresh A: True
shared B == fresh B: False
B fresh role/context/closing: applied applied applied
B shared role/context/closing: applied applied applied
B matchup equal: False
B closing equal: False
B draws equal: False
B profileRoleContext fresh/shared: True True
A and B fresh differ: True True True
reverse shared A == fresh A: False
reverse shared B == fresh B: True
```

After (track):

```text
shared A == fresh A: True
shared B == fresh B: True
B fresh role/context/closing: applied applied applied
B shared role/context/closing: applied applied applied
B matchup equal: True
B closing equal: True
B draws equal: True
B profileRoleContext fresh/shared: True True
A and B fresh differ: True True True
reverse shared A == fresh A: True
reverse shared B == fresh B: True
```

**Implemented in `replay_origin.py`.**

- Added versioned cache identity helpers immediately before `production_forecast`:
  - `production_forecast_scope_identity(evidence)` builds the canonical origin/cutoff, known-date bound, policy, model version, scoring version/weights digest, full `evidenceScope` digest + selected scope fields and sorted evidence ablations, returning `identityDigest`;
  - `forecast_profile_cache_identity(...)` binds player/target/profile/display/player team, include-role/ablation/role-mode, normalized role cutoff, source-rows digest and, only when role is active, C11 `consumed_role_events_identity`, `hmm` digest and `consumed_pace_identity` digest;
  - `forecast_context_cache_identity(...)` binds profile/opponent team, cutoff day, `consumed_team_rows_identity` digest/count and scope;
  - `forecast_closing_cache_identity(...)` binds home/away team ids, target day, canonical JSON digest of the consumed closing payload, `consumed_team_rows_identity` digest/count and scope;
  - `_forecast_cache_key(kind, identity)` returns `("d13-production-forecast-cache-1", kind, cacheKey)`; cache entries are dicts carrying `cacheVersion`, `cacheKind`, payload and an identity summary.
- `production_forecast` now uses those keys for profile/role-context, matchup-context and closing-probability caches; cache entries are type/version-checked, missing/removed/disabled signals skip or isolate lookups (role mode is re-derived per call; non-active modes clear `role_context` and never reuse an active role profile), `role_forecast_context` receives canonical origin as `as_of`, and a changed origin/scope/consumed input produces a miss. Cache-identity construction is defensively swallowed so unexpected evidence still falls back to uncached computation rather than raising.
- Added `_TEAM_ROWS_IDENTITY_CACHE`: bounded (16) memo keyed by immutable `TeamHistory` object identity with strong references, so the C11 team-row digest is computed once per origin snapshot and reused across forecasts without object-id reuse aliasing.
- No changes were needed in comparative callers (`form_validation.fantasy_comparison`, `weekly_validation`, `joint_validation`, `role_validation`, `backtest`, `service`): every caller passes its `profile_cache` into `production_forecast`, and the centralized keys now prevent cross-origin aliasing while preserving within-origin reuse. The actual `fantasy_comparison` game-day/weekly-origin path is exercised by regression test 11.

### Reproduction probe source (`/tmp/opencode/d13/probe.py` at verification time)

```python
"""D13 synthetic contract probe: shared profile_cache across two origins."""
import copy
import json
from datetime import date, timedelta

from fantasy_projections import closing, form, replay_origin
from fantasy_projections.context import TeamHistory


def make_row(i, day, *, team="DEN", opponent="LAL", minutes=30.0, starter=True,
             fga=16, fgm=7, fg3a=5, fg3m=2, fta=4, ftm=3, oreb=1, dreb=5,
             ast=4, stl=1, blk=0, tov=2, pf=2, close=True):
    row = {
        "game": f"g{i}", "date": day, "player": "p1", "team": team,
        "opponent": opponent, "min": minutes, "starter": starter,
        "status": "played", "fga": fga, "fgm": fgm, "fg3a": fg3a, "fg3m": fg3m,
        "fta": fta, "ftm": ftm, "oreb": oreb, "dreb": dreb, "ast": ast,
        "stl": stl, "blk": blk, "tov": tov, "pf": pf, "tf": 0, "ff": 0,
        "pts": 2 * (fgm - fg3m) + 3 * fg3m + ftm,
    }
    cells = [{"seconds": minutes * 60 / 4, "attempts": [0, 0, 0],
              "makes": [0, 0, 0]} for _ in range(4)]
    cells.append({"seconds": 0.0, "attempts": [0, 0, 0], "makes": [0, 0, 0]})
    cells[3]["attempts"] = [fga - fg3a, fg3a, fta]
    cells[3]["makes"] = [fgm - fg3m, fg3m, ftm]
    row["quarter"] = cells
    row["closing"] = {
        "version": closing.CLOSING_VERSION,
        "featureVersion": closing.CLOSING_FEATURE_VERSION,
        "reconciled": True,
        "close": bool(close),
        "overtime": False,
        "minutes": 4.0 if close else 1.0,
        "fga": 3 if close else 0,
        "fta": 1 if close else 0,
        "pts": 5 if close else 0,
        "branch": "close" if close else "lopsided",
    }
    return row


def build_evidence(origin, *, role_digest, role_note, def_rating, pace_value,
                   closing_coeff, hmm_scale=1.0, include_roles=True):
    rows = []
    team_rows = []
    for i in range(28):
        day = (date(2026, 10, 1) + timedelta(days=2 * i)).isoformat()
        rows.append(make_row(i, day, minutes=24.0 + 8.0 * (i % 2),
                             starter=(i % 2 == 0), close=(i % 2 == 0)))
        for team, opp, defv in (("DEN", "LAL", def_rating),
                                ("LAL", "DEN", def_rating + 1.0)):
            team_rows.append({
                "game": f"g{i}", "date": day, "team": team, "opponent": opp,
                "pace": pace_value, "off_rating": 114.0, "def_rating": defv,
                "opp_tov_per100": 14.0, "opp_misses_per100": 45.0,
                "opp_fta_per100": 20.0,
            })
    team_history = TeamHistory(team_rows)
    pace_by_game = {(f"g{i}", "DEN"):
                    pace_value + (i % 3) * 0.5 for i in range(28)}
    pace_by_game.update({(f"g{i}", "LAL"): pace_value for i in range(28)})
    hmm = form.fit_hmm({"p1": rows}, date(2026, 11, 26), pace_by_game)
    if hmm is None:
        hmm = {"version": form.HMM_VERSION, "states": ["reduced", "typical", "expanded"],
               "initial": [.15, .60, .25], "stay": [.9, .97, .9],
               "mu": [2.7, 3.4, 3.9], "sigma": [.2, .2, .2]}
    else:
        hmm = copy.deepcopy(hmm)
        hmm = json.loads(json.dumps(hmm, default=lambda o: o.item()
                                    if hasattr(o, "item") else float(o)))
        hmm["mu"] = [float(m) * hmm_scale for m in hmm["mu"]]
    closing_payload = {
        "version": closing.CLOSING_VERSION,
        "featureNames": ["intercept", "absRatingEdgePer10", "paceMinus100"],
        "coefficients": list(closing_coeff),
        "trainingGames": 28,
        "trainingCloseRate": 0.5,
        "ridge": 2.0,
        "through": "2026-11-26",
    }
    role_events = ({"p1": [{
        "player": "p1", "type": "starter", "effectiveDate": "2026-11-27",
        "knownFrom": "2026-11-27T00:00:00+00:00", "note": role_note,
    }]} if include_roles else {})
    return {
        "origin": origin,
        "informationCutoff": origin,
        "knownDateBound": origin[:10],
        "policy": "strict",
        "modelVersion": replay_origin.VERSION,
        "scoringVersion": "d13-probe-scoring-v1",
        "scoring": {"pts": 1.0, "reb": 1.0, "ast": 1.0, "stl": 2.0,
                    "blk": 2.0, "to": -1.0, "fg3m": 0.5},
        "evidenceScope": {
            "contractVersion": "c24-league-season-scope-1",
            "requestedLeague": "L1", "requestedSeason": "2026",
            "requestedRoster": "R1", "leagueId": "L1", "season": "2026",
            "rosterId": "R1",
        },
        "histories": {"p1": rows},
        "teamHistory": team_history,
        "paceByGame": pace_by_game,
        "roleEvents": role_events,
        "sources": {"roleEvents": {
            "contractVersion": "c17-role-events-1",
            "selectedEventVersionDigest": role_digest,
            "strictPointInTime": True,
        }},
        "hmm": hmm if include_roles else None,
        "closing": closing_payload,
        "ablations": [],
    }


def run(evidence, cache):
    internal = {}
    trace = {}
    game = {"id": "target", "gameId": "target", "week": 10,
            "date": "2026-12-01", "home": "DEN", "away": "LAL",
            "tipoff": "2026-12-01T23:00:00+00:00"}
    result = replay_origin.production_forecast(
        evidence, player_id="p1", game=game, team="DEN", opponent="LAL",
        player={"id": "p1", "team": "DEN", "nbaTeamId": "DEN"},
        target_date="2026-12-01", n=32, seed=7,
        include_calibration=False, profile_cache=cache,
        internal=internal, trace=trace)
    return result, internal, trace


def summary(result, internal, trace):
    return {
        "forecastBasis": result.get("forecastBasis"),
        "role": trace.get("role"),
        "context": trace.get("context"),
        "closing": trace.get("closing"),
        "roleModelApplied": bool(result.get("roleModel")),
        "matchup": result.get("matchup"),
        "closingScenarios": result.get("closingScenarios"),
        "projectedFpts": result.get("projectedFpts"),
        "draws": list(result.get("_draws") or []),
        "profileRoleContext": bool((internal.get("profile") or {}).get("roleContext")),
    }


A = build_evidence("2026-12-01T12:00:00+00:00", role_digest="role-digest-a",
                   role_note="starter", def_rating=108.0, pace_value=100.0,
                   closing_coeff=[0.15, 0.25, 0.1])
B = build_evidence("2026-12-01T18:00:00+00:00", role_digest="role-digest-b",
                   role_note="corrected-starter", def_rating=101.0,
                   pace_value=108.0, closing_coeff=[0.03, -0.4, -0.15],
                   hmm_scale=1.08)

shared = {}
a_shared = summary(*run(A, shared))
b_shared = summary(*run(B, shared))
b_fresh = summary(*run(B, {}))
a_fresh = summary(*run(A, {}))

print("shared A == fresh A:", a_shared == a_fresh)
print("shared B == fresh B:", b_shared == b_fresh)
print("B fresh role/context/closing:", b_fresh["role"], b_fresh["context"], b_fresh["closing"])
print("B shared role/context/closing:", b_shared["role"], b_shared["context"], b_shared["closing"])
print("B matchup equal:", b_shared["matchup"] == b_fresh["matchup"])
print("B closing equal:", b_shared["closingScenarios"] == b_fresh["closingScenarios"])
print("B draws equal:", b_shared["draws"] == b_fresh["draws"])
print("B profileRoleContext fresh/shared:",
      b_fresh["profileRoleContext"], b_shared["profileRoleContext"])
print("A and B fresh differ:", a_fresh["draws"] != b_fresh["draws"],
      a_fresh["matchup"] != b_fresh["matchup"],
      a_fresh["closingScenarios"] != b_fresh["closingScenarios"])

rev = {}
b_rev = summary(*run(B, rev))
a_rev = summary(*run(A, rev))
a_rev_fresh = summary(*run(A, {}))
print("reverse shared A == fresh A:", a_rev == a_rev_fresh)
print("reverse shared B == fresh B:", b_rev == b_fresh)
```

## 2. Changed files

| Path | Change |
| --- | --- |
| `fantasy_projections/replay_origin.py` | Add D13 cache identity contract/helpers and replace the three `production_forecast` cache keys/lookups/stores with origin/scope/consumed-evidence-bound versioned entries (+393/−27 lines). |
| `fantasy_projections/test_d13_forecast_cache_origin.py` | New focused regression suite (11 tests, synthetic contract-only fixtures) covering cross-origin shared vs fresh parity both directions, closing revisions, team/pace/HMM changes, role correction/tombstone/lost HMM, signal disabling/lost context, scoring/scope/canonical origin, role cutoff/matchup day, legacy cache entries, within-origin reuse, optional-field safety, C11/D01a coordination, and form-comparison game-day/weekly-origin integration. |

No other track files differ from the frozen baseline; no schema, migration, plan, fixture or main source file was changed.

## 3. Implementation contract

- **Versions/identifiers.** `PRODUCTION_FORECAST_CACHE_VERSION = PRODUCTION_FORECAST_CACHE_CONTRACT_VERSION = "d13-production-forecast-cache-1"`. Keys are 3-tuples `(version, kind, sha256)` where `kind ∈ {"profile", "context", "closing"}`. Entries are dicts with `cacheVersion`, `cacheKind`, `identity` (key/origin/scope summary), plus `profile`/`roleContext`/`roleStatus`/`roleMode` (profile), `matchup` (context) or `closingProbability` (closing).
- **Scope identity.** `origin` canonicalised via existing `canonical_origin` (UTC ISO, e.g. `Z` and `+00:00` spellings map to one identity); absent `informationCutoff` defaults to canonical origin; absent `modelVersion` defaults to `VERSION`; `scoringWeightsDigest` uses normalized float weights; `scopeDigest` hashes the entire `evidenceScope` map (fields surfaced for diagnostics); sorted `ablations` included; canonical `identityDigest` over the scope material.
- **Profile/role cache.** Key material: scope fields above; player id, target date, profile/display/player team; `includeRole`, `roleAblated`, `roleMode` (`active`/`unavailable`/`not_requested`/`ablated`), normalized role cutoff (`target_day` default when active, `None` when non-active); `profile_donors.source_rows_digest` (contract/digest/count); when `role_mode == "active"` and HMM present: `consumed_role_events_identity` (event digest, provenance digest, selected-event-version digest - C11 machinery), `canonical_json_sha256(hmm)` and `consumed_pace_identity(paceByGame)`. When role is not active/unavailable those digests are null and the cached profile is built without role context; cached active role profiles cannot be retrieved.
- **Context cache.** Key material: scope fields; profile team, opponent team, cutoff day (`matchup_day` or target day); `consumed_team_rows_identity` (includes team defense/pace/offense fields) contract/digest/count. `matchup_day` changes miss; `teamHistory=None` skips lookup; truthy-but-insufficient team rows return `None` and store/cache that outcome.
- **Closing cache.** Key material: scope fields; home/away numeric team ids, target day; `canonical_json_sha256(closing_payload)`; team-rows identity. Gate remains `evidence["closing"] is not None` and `profile["closingModel"]["available"]`; missing/disabled closing never reads a prior value.
- **Missing/edge semantics.** Missing `evidenceScope`, scoring/scoringVersion/modelVersion/knownDateBound/policy/roleEvents/HMM/teamHistory/closing/scoring weights are handled safely (no crash; profile-only entry). Pre-D13 tuple/plain-value cache entries are ignored and left untouched; new entries coexist in the same dict. New profile entries preserve existing identity reuse (`internal["profile"]` object is reused on a hit), fixed explicit/deployment seeds are repeatable, and distinct explicit seeds reuse the profile while changing draws. No database schema or migration was added.
- **Coordination.** C11 prefix-fit identities (`prefix_calibration_cache_identity` etc.) already include origin/fit cutoff and consumed content digests and are untouched; the added test verifies origin changes alter the prefix-fit cache key. D01a/D01b calibration configuration/selection is read from the current call's `evidence["calibration"]`/`calibration_config`/`arm_config` after profile/context/closing lookup each call; those cache channels are calibration-independent, so a changed origin or changed selection/config can never reuse a stale calibrated result through `profile_cache` (tested by swapping `historicalWeight` and an explicit `arm_config` override on a warm shared cache).

## 4. Verification commands and results

All commands run from the track root with the pinned Python:

```bash
cd /home/aether/Documents/fantasy/fantasy-projections/fantasy_projections/subagent_work/fantasy-projections-track-goal-corrective-d13-20261225-181422
OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 NUMEXPR_NUM_THREADS=2 \
PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=. \
/home/aether/Documents/fantasy/fantasy-projections/fantasy_projections/.venv/bin/python -m py_compile \
fantasy_projections/replay_origin.py fantasy_projections/test_d13_forecast_cache_origin.py
```

Observed: `PY_COMPILE_OK` (exit 0).

New tests + closest existing modules (not full suite):

```bash
... python -m unittest \
  fantasy_projections.test_d13_forecast_cache_origin \
  fantasy_projections.test_profile_donors_c18 \
  fantasy_projections.test_c11_prefix_fit_cache \
  fantasy_projections.test_origin_identity \
  fantasy_projections.test_c10b_origin_context -q
```

Observed: `Ran 50 tests in 3.304s` — `OK` (11 new D13 tests + 39 existing cache/origin/profile tests).

```bash
... python -m unittest \
  fantasy_projections.test_replay_origin \
  fantasy_projections.test_form \
  fantasy_projections.test_c24_league_season_scope \
  fantasy_projections.test_c16a_form_weekly_replay -q
```

Observed: `Ran 115 tests in 5.054s` — `OK`.

```bash
... python -m unittest \
  fantasy_projections.test_form_replay \
  fantasy_projections.test_c08_injury_origin_history \
  fantasy_projections.test_ml_scoring_adapters -v
```

Observed: `Ran 58 tests in 7.623s` — 57 passed, 1 skipped, 1 failure: `test_form_replay.ReplayRunnerTest.test_run_replay_short_circuits_unavailable_holdout_without_fitting` (`predeclaration.sha256Matches` False). Re-ran the same single test on an unmodified fresh copy of the frozen baseline copy under `/tmp/opencode/d13/d13-baseline-check`: identical failure, so it is a pre-existing baseline/environment failure unrelated to D13. `test_c08_injury_origin_history` and `test_ml_scoring_adapters` passed in the same run.

Patch generation and apply check:

```bash
python3 .../subagent_work/d-goal-tools/make_patch.py \
  .../fantasy-projections-baseline-goal-corrective-d-20261225-181422 \
  .../fantasy-projections-track-goal-corrective-d13-20261225-181422 \
  /home/aether/Documents/fantasy/fantasy-projections/implementation/goal-corrective-d13-patch-20261226-130219.diff
```

Observed: 2 changed files (`M fantasy_projections/replay_origin.py`, `A fantasy_projections/test_d13_forecast_cache_origin.py`), patch SHA-256 `168b621fcbcc7c51f50a60a112a9a718bfd5b88d409042b1cec1ad2bb19c8da6`.

```bash
rm -rf /tmp/opencode/d13/d13-applycheck && cp -a <baseline> /tmp/opencode/d13/d13-applycheck
cd /tmp/opencode/d13/d13-applycheck
git apply --check <patch>   # CHECK_OK (exit 0, no output)
git apply <patch>           # APPLY_OK
diff -r --exclude=__pycache__ fantasy_projections <track>/fantasy_projections  # DIFF_R_CLEAN
```

Also ran the 11 D13 tests from the applied temp copy: `Ran 11 tests in 0.734s` — `OK`.

## 5. Regression coverage

1. **Shared-cache parity both directions across origins** — same target rows/player/game/day at origin A and origin B with different role events, HMM/team defense/team pace/pace map and closing coefficients: `A(shared)==A(fresh)`, `B(shared)==B(fresh)`, reverse order `B` then `A` also matches fresh; all three cache kinds have 2 entries; pure origin change also misses and matches fresh.
2. **Later closing revision + same-origin payload revision** — changed closing coefficients at later origin and changed closing payload at same origin: new closing key, shared result matches fresh, closing probability differs from prior.
3. **Team-defense, team-pace, pace-map and HMM input revisions** — isolated changes at fixed donor rows produce different profile/context cache identities where consumed; shared result equals fresh; HMM change changes role state probability/expected minutes.
4. **Role-event correction, tombstone and lost HMM** — corrected event type/digest and emptied events/tombstone produce distinct cache entries and fresh parity; removing HMM after a warm active-role cache gives `role="unavailable"`, no role model/context applied and fresh-equal result.
5. **Signal disabling and lost qualifying context** — warm cache followed by `include_role=False`, `ablations=("role",)`, `include_context=False`, `ablations=("context",)`, `include_closing=False`, `ablations=("closing",)`, missing `teamHistory`, insufficient team rows, and missing closing evidence each match fresh and never retrieve prior cached values/statuses.
6. **Scoring weights, league scope, evidence ablations, canonical origin** — scope/weights/ablation digests change with differing inputs even with same `scoringVersion`; `Z` vs `+00:00` canonical origin produce one scope identity and shared result matches fresh; equal content across distinct evidence objects reuses one profile key and the identical profile object.
7. **Role cutoff / matchup day normalization** — implicit/explicit/default role cutoff normalize to one key; changed role cutoff or `matchup_day` misses and matches fresh; context identities differ by cutoff day; non-active role cutoff keys collapse to `None`.
8. **Legacy cache compatibility, seed repeatability and within-origin efficiency** — pre-seeded baseline-format keys ignored and untouched; repeated calls reuse cached profile object; distinct seeds change draws; two players on same team/game/origin share one context and one closing entry while keeping two profile entries.
9. **Optional evidence fields** — minimal evidence without scope/scoringVersion/teamHistory/HMM/closing/roleEvents succeeds with safe identities and fresh parity; no context/closing entries.
10. **C11 prefix fit and D01a/D01b configuration coordination** — `prefix_calibration_cache_identity` differs by origin; swapping calibration `historicalWeight` or explicit `arm_config` override on a warm shared profile cache matches fresh result (and differs from prior config).
11. **Form comparison integration (game-day and weekly-origin)** — actual `form_validation.fantasy_comparison` with `evidence_for` callback, two games in one synthetic week, differing per-origin team rows/closing/role provenance and a shared `profile_cache`: per-forecast result digests for all 4 production calls (game-day week-g1/week-g2 and weekly-origin week-g1/week-g2) equal fresh-cache wrapper run; report digest equal; `nextGame.targets>=2`, `restOfWeek.targets>=1`. Confirmed this test fails on frozen baseline (weekly-origin week-g2 digest differs) and passes on track.

## 6. Limitations, handoff and merge instructions

- **Dependencies / coordination.** C11 prefix-fit/content digest machinery (`consumed_*_identity`, `build_fit_cache_identity`, `prefix_calibration_cache_identity`) is used directly and unchanged; C11 already binds origin/fitCutoff + consumed content, verified by test 10. D01a (`calibration.py`, `calibration_origin.py`) owns selection artifact identities; D01b owns calibration artifact consumption/deployability in `service.py` and `replay_origin.py`. D13 deliberately does not hash calibration selection into the profile/context/closing keys because those cached channels are computed before and independently of calibration; production_forecast reads the current call's calibration/arm/evidence configuration every time. If a later assignment makes profile/context/closing consume calibration, extend `production_forecast_scope_identity`/profile identity with the selection/artifact digest.
- **Shared-file collision points (`replay_origin.py`).** D13 changes two localized regions: (1) new helper block inserted immediately before `def production_forecast` (after `forecast_player_from_identity`, around baseline line 6260); (2) inside `production_forecast` between `cache = profile_cache` and `provenance["closing"] = closing_status` (baseline lines ~6474–6555). Other assignments touching `replay_origin.py` include D01b (calibration artifact consumption), D12 (refresh/publication cutoff + availability selection around evidence/replay), D09/retention-adjacent read-only evidence paths, and any D-assignment validating production forecast provenance. Merge guidance: integrate D13 after C11/D01a selection-consumption changes or reconcile at function level; apply D13's helper block as a unit and re-apply its cache block inside the current `production_forecast` preserving any D01b/D12 edits to calibration/provenance/injury handling; never copy the whole track over another integration copy.
- **Coordinator checks.** Run the full test suite; rerun `test_d13_forecast_cache_origin`, `test_profile_donors_c18`, `test_c11_prefix_fit_cache`, `test_origin_identity`, `test_c10b_origin_context`, `test_replay_origin`, `test_form`, `test_c24_league_season_scope`, `test_c16a_form_weekly_replay`; verify no duplicate helper names/constants appear from another D-assignment in `replay_origin.py`; check production forecast replay parity and `profile_cache` behavior after D01b calibration changes.
- **Portable reproduction** (from integrated source root, pinned Python/PYTHONPATH):
  ```bash
  OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 NUMEXPR_NUM_THREADS=2 \
  PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=. <pinned-python> -m unittest \
  fantasy_projections.test_d13_forecast_cache_origin -v
  ```
  Expected: 11 tests OK; shared-cache forecast results equal fresh-cache results for both origin orders and the form-comparison per-forecast digests match.
- **Limitations.** All fixtures are synthetic contract-only (no network, no real DB/snapshot/closing/role evidence or real-data verification claim); no main DB copy was opened or written; the form-comparison integration uses a synthetic `evidence_for` callback rather than a restored database `run_validation` run (which would require real/reconstructed schedule + roster/team revisions). The team-row digest memo assumes `TeamHistory` objects are immutable per origin snapshot (already the object's own `_contexts` caching assumption); if future code mutates a `TeamHistory` in place, the memo should be invalidated or removed. Pre-existing baseline test failure `test_form_replay...short_circuits_unavailable_holdout_without_fitting` was reproduced unchanged on the frozen baseline and is not related to D13.

Only this report and the focused patch (`implementation/goal-corrective-d13-patch-20261226-130219.diff`) were written in main `implementation/`; no main source, plan, DB, backups, frozen baseline, other-track or `d-goal-tools` edits were made. Temporary scratch files under `/tmp/opencode/d13-*`/`/tmp/opencode/d13/` were removed after verification.
