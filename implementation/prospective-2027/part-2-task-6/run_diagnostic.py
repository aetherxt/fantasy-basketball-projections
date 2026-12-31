"""Part II.6 bounded retrospective diagnostic + weekly fixture evaluation.

Runs three bounded evaluations with 320 aligned draws per case:

* ``fixture`` -- the synthetic complete-line weekly fixture (contract/audit,
  never real evidence);
* ``task2-real-team-weeks`` -- 3 real completed weeks (2026-12-07..13,
  2026-12-14..20, 2026-12-21..27) x 4 real Sleeper rosters (roster ids 1-4),
  2 matchups per week, using retained Task 2 ``hmm_current`` R7 (pre-week)
  draw forecasts and verified Task 2 final box scores; the II.5 rotation
  fixture does not cover these player-games, so ``feasible_team_combined`` is
  reported unsupported here;
* ``ii5-feasible-real-games`` -- the II.5 feasible-rotation fixture's two real
  2025-12-02 NBA games (4 NBA teams as diagnostic rosters, 2 matchups),
  complete feasible box lines + exact rescoring, verified finals from Task 2
  outcomes.  Task 2 retained predictions exclude the development block, so
  this scenario compares dependence arms on the II.5 feasible draws (including
  the separate ``feasible_team_combined`` arm).

All outputs are retrospective/diagnostic (`activationAllowed=false`, no
release, real locked-choice grading deferred).  Reads are read-only; scratch
is not retained.  Writes compact JSON artifacts under this directory.
"""
from __future__ import annotations

import gzip
import json
import sqlite3
import sys
import time
from collections import Counter, defaultdict
from datetime import date
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from model import challenger_joint_weekly as cj  # noqa: E402
from model import prospective_contract as pc  # noqa: E402
from model import weekly  # noqa: E402

HERE = Path(__file__).resolve().parent
TASK2_ROOT = ROOT / "data/eval/20261230/online-role-updates"
TASK2_CASES = TASK2_ROOT / "cases/cases.jsonl.gz"
TASK2_OUTCOMES = TASK2_ROOT / "cases/outcomes.jsonl.gz"
TASK2_PREDICTIONS = TASK2_ROOT / "predictions/predictions-merged.npz"
MAIN_DB = ROOT / "data/player-projections.sqlite3"
SLEEPER_RUN = ROOT / "data/eval/20261229/dec16-29/refresh-runs/20261229T070133610379Z/sources"
WEEKS = {
    8: ("2026-12-07", "2026-12-13"),
    9: ("2026-12-14", "2026-12-20"),
    10: ("2026-12-21", "2026-12-27"),
}
ROSTERS = (1, 2, 3, 4)
MATCHUPS_BY_WEEK = {8: ((1, 2), (3, 4)), 9: ((1, 2), (3, 4)), 10: ((1, 2), (3, 4))}
EVIDENCE_ROLE = "diagnostic"
EVIDENCE_SCOPE = "retrospective_diagnostic"
CASE_SET_LABEL = "inspected Task 2 blocks; diagnostic roster construction from Dec 29 replay capture"


def _load_gz_json(path):
    raw = Path(path).read_bytes()
    try:
        raw = gzip.decompress(raw)
    except OSError:
        pass
    return json.loads(raw)


def _week_of(day):
    parsed = date.fromisoformat(day)
    monday = date.fromordinal(parsed.toordinal() - parsed.weekday()).isoformat()
    for week, (start, _end) in WEEKS.items():
        if monday == start:
            return week
    return None


def _compact(result):
    """Strip 320-draw total arrays; keep counts, quantiles and metrics."""
    output = json.loads(json.dumps(result, default=str))
    for matchup in output.get("matchups", []):
        for arm, payload in list((matchup.get("arms") or {}).items()):
            if isinstance(payload, dict):
                payload.pop("home", None)
                payload.pop("away", None)
    return output


def _source_manifest():
    def entry(path):
        path = Path(path)
        return {"path": str(path.relative_to(ROOT)), "sha256": cj.sha256_file(path),
                "bytes": path.stat().st_size}
    return {
        "task2Cases": entry(TASK2_CASES),
        "task2Outcomes": entry(TASK2_OUTCOMES),
        "task2Predictions": entry(TASK2_PREDICTIONS),
        "mainDb": entry(MAIN_DB),
        "sleeperRosters": entry(next(SLEEPER_RUN.glob("*_rosters-*"))),
        "sleeperLeague": entry(next(p for p in SLEEPER_RUN.glob("v1_league_*") if "rosters" not in p.name)),
        "sleeperPlayers": entry(next(SLEEPER_RUN.glob("v1_players_nba*"))),
    }


def _task2_inputs():
    z = np.load(TASK2_PREDICTIONS, allow_pickle=False)
    case_ids = [str(value) for value in z["caseIds"]]
    index = {case_id: i for i, case_id in enumerate(case_ids)}
    present = z["hmm_current_present"]
    basis = z["hmm_current_forecastBasis"]
    scores = z["hmm_current_scoreDraws"]
    minutes_draws = z["hmm_current_minutesDraws"]
    outcomes = {}
    for line in gzip.open(TASK2_OUTCOMES, "rt", encoding="utf-8"):
        row = json.loads(line)
        outcomes[(row["gameId"], row["playerId"])] = row
    r7 = {}
    for line in gzip.open(TASK2_CASES, "rt", encoding="utf-8"):
        row = json.loads(line)
        if int(row["leadOffsetDays"]) == 7:
            r7[(row["gameId"], row["playerId"])] = row["caseId"]
    return (z, scores, minutes_draws, index, present, basis, outcomes, r7)


def _sleeper_sources():
    rosters = _load_gz_json(next(SLEEPER_RUN.glob("*_rosters-*")))
    league = _load_gz_json(next(p for p in SLEEPER_RUN.glob("v1_league_*")
                                if "rosters" not in p.name))
    players = _load_gz_json(next(SLEEPER_RUN.glob("v1_players_nba*")))
    con = sqlite3.connect(f"file:{MAIN_DB}?mode=ro", uri=True)
    con.execute("PRAGMA query_only=ON")
    body = con.execute(
        "select body from snapshots where issued like '2026-12-30%'").fetchone()[0]
    con.close()
    snapshot = json.loads(gzip.decompress(body))
    people = snapshot["people"]
    sleeper_to_nba = {str(v.get("sleeperId")): str(v.get("id"))
                      for v in people.values() if v.get("sleeperId")}
    nba_to_sleeper = {v: k for k, v in sleeper_to_nba.items()}
    return rosters, league, players, people, sleeper_to_nba, nba_to_sleeper


def _positions(player_data):
    positions = list(player_data.get("fantasy_positions") or [])
    if player_data.get("position") and player_data["position"] not in positions:
        positions.insert(0, player_data["position"])
    return positions


def _league_lineup_rules(league):
    slots = []
    counts = Counter()
    bench = 0
    for position in league["roster_positions"]:
        if position == "BN":
            bench += 1
            continue
        counts[position] += 1
    eligibility = {
        "PG": ["PG"], "SG": ["SG"], "SF": ["SF"], "PF": ["PF"], "C": ["C"],
        "G": ["PG", "SG"], "F": ["SF", "PF"],
        "UTIL": ["PG", "SG", "SF", "PF", "C"],
    }
    for name, count in counts.items():
        slots.append({"slotName": name, "eligiblePositions": eligibility[name],
                      "count": count})
    return {"slots": slots, "benchSlots": bench}


def _build_weekly_cases(rosters, league, players, people, sleeper_to_nba,
                        nba_to_sleeper, z, scores, minutes_draws, index,
                        present, basis, outcomes, r7,
                        *, case_set_id, evidence_role, roster_ids, weeks,
                        matchups_by_week, use_rotation_for=None):
    """Build a normalized case set from Task 2 R7 predictions and outcomes.

    ``rosters``: {rosterId: [playerId,...]} built by the caller.
    ``use_rotation_for``: optional rotation package used as the marginal
    forecast source (scenario B) instead of Task 2 R7 retained draws.
    """
    # Schedule: verified week membership from the verified outcome date.
    team_by_game = defaultdict(set)
    game_week = {}
    outcomes_by_player = defaultdict(list)
    for (game_id, player), outcome in outcomes.items():
        outcomes_by_player[player].append((game_id, outcome))
        if outcome.get("team"):
            team_by_game[game_id].add(str(outcome["team"]))
        if outcome.get("opponent"):
            team_by_game[game_id].add(str(outcome["opponent"]))
        week = _week_of(outcome.get("targetDate") or "")
        if week is not None:
            game_week[game_id] = week
    schedule_games = []
    for game_id, week in sorted(game_week.items()):
        teams = sorted(team_by_game.get(game_id, ()))
        home = teams[0] if teams else None
        away = teams[1] if len(teams) > 1 else None
        tipoff = None
        schedule_games.append({
            "gameId": game_id, "week": int(week), "tipoff": tipoff,
            "verifiedTipoff": tipoff,
            "weekAssignmentSource": "task2_verified_outcome_date",
            "weekAssignmentVerified": True,
            "homeTeamId": home, "awayTeamId": away,
            "date": outcomes.get((game_id, ""), {}).get("targetDate"),
        })
    schedule = {
        "scheduleVersion": f"diagnostic-schedule-{case_set_id}",
        "knownFrom": min(WEEKS[w][0] for w in weeks) + "T00:00:00Z",
        "boundaries": [
            {"leagueId": pc.PRIMARY_LEAGUE, "season": "2026", "week": int(week),
             "startAt": start + "T00:00:00Z",
             "endAt": (date.fromisoformat(start).replace(
                 day=date.fromisoformat(start).day + 7).isoformat()) + "T00:00:00Z",
             "source": "monday_sunday_us_calendar_week", "verified": True}
            for week, (start, _end) in sorted(weeks.items())],
        "games": schedule_games,
    }
    weekly.validate_schedule_fixture(schedule)
    lineup_rules = _league_lineup_rules(league)
    normalized_rosters = {}
    player_games = []
    finals = []
    incomplete = []
    for roster_id in roster_ids:
        entries = []
        for sleeper_id in rosters[roster_id]:
            player_id = sleeper_to_nba.get(str(sleeper_id))
            player_data = players.get(str(sleeper_id), {})
            positions = _positions(player_data)
            if player_id is None:
                incomplete.append({"rosterId": roster_id, "sleeperId": sleeper_id,
                                   "reason": "no_nba_identity_mapping"})
                continue
            entries.append({"playerId": player_id, "positions": positions,
                            "bench": False,
                            "name": player_data.get("full_name")})
        normalized_rosters[str(roster_id)] = {"rosterId": str(roster_id),
                                              "players": entries}
    seen_pg = set()
    for roster_id in roster_ids:
        for entry in normalized_rosters[str(roster_id)]["players"]:
            player_id = entry["playerId"]
            for week, (_start, end) in weeks.items():
                for game_id, outcome in outcomes_by_player.get(player_id, []):
                    week_of_game = _week_of(outcome.get("targetDate") or "")
                    if week_of_game != week:
                        continue
                    key = f"2026|{game_id}|{player_id}"
                    if key in seen_pg:
                        continue
                    seen_pg.add(key)
                    state = outcome.get("resultState")
                    exists_r7 = (game_id, player_id) in r7 and r7[(game_id, player_id)] in index \
                        and bool(present[index[r7[(game_id, player_id)]]])
                    if use_rotation_for is not None:
                        rotation_entry = use_rotation_for["playerGames"].get(key)
                        if rotation_entry is None:
                            if state == "verified_played":
                                incomplete.append({"playerId": player_id,
                                                   "gameId": game_id,
                                                   "reason": "missing_rotation_draws"})
                            continue
                        fpts = np.asarray(rotation_entry["fpts"], dtype=float)
                        minutes = np.asarray(rotation_entry["minutes"], dtype=float)
                        lines = rotation_entry.get("lines")
                        complete_lines = bool(rotation_entry.get("completeLines"))
                        has_draws = True
                    else:
                        if not exists_r7:
                            if state == "verified_played":
                                incomplete.append({"playerId": player_id,
                                                   "gameId": game_id,
                                                   "reason": "missing_r7_hmm_current_forecast"})
                            continue
                        case_index = index[r7[(game_id, player_id)]]
                        fpts = np.asarray(scores[case_index], dtype=np.float64)
                        minutes = np.asarray(minutes_draws[case_index], dtype=np.float64)
                        lines = None
                        complete_lines = False
                        has_draws = True
                    if not has_draws:
                        continue
                    week_number = int(week)
                    player_games.append(cj.player_game_package(
                        player_game_key=key, player_id=player_id, game_id=game_id,
                        team_id=str(outcome.get("team")) if outcome.get("team") else None,
                        season="2026", week=week_number,
                        forecast_basis=("assumes_playing" if use_rotation_for is None
                                        else "ii5_feasible_rotation"),
                        fpts=fpts, minutes=minutes, lines=lines,
                        complete_lines=complete_lines,
                        source=("ii5_rotation_fixture" if use_rotation_for is not None
                                else "task2_retained_hmm_current_r7")))
                    if state == "verified_played":
                        final_line = {
                            "boxScore": {field: int(outcome["boxScore"][field])
                                         for field in cj.COUNT_FIELDS},
                            "minutes": float(outcome["minutes"]),
                        }
                        finals.append({"playerGameKey": key,
                                       "outcomeState": "verified_played",
                                       "finalRevision": f"task2-outcome-{outcome.get('revisionKnownFrom')}",
                                       "verified": True,
                                       **final_line})
                    elif state == "verified_dnp":
                        finals.append({"playerGameKey": key,
                                       "outcomeState": "verified_dnp",
                                       "finalRevision": "task2-outcome",
                                       "verified": True})
                    # pending/missing/unverified outcomes are left without a
                    # final entry so the player-week is unsupported.
    matchups = []
    for week in sorted(weeks):
        for home, away in matchups_by_week[week]:
            matchups.append({
                "matchupId": f"w{week}-roster{home}-vs-roster{away}",
                "leagueId": pc.PRIMARY_LEAGUE, "season": "2026",
                "week": int(week),
                "homeRosterId": str(home), "awayRosterId": str(away),
                "settledSlots": {"home": [], "away": []},
            })
    cases = {
        "caseSetId": case_set_id,
        "caseSetVersion": "part2-task6-real-diagnostic-1",
        "evidenceRole": evidence_role,
        "diagnostic": True,
        "evidenceLabel": CASE_SET_LABEL,
        "scoring": {"league": pc.PRIMARY_LEAGUE,
                    "scoringRevision": pc.SCORING_REVISION,
                    "weights": dict(pc.PRIMARY_WEIGHTS)},
        "lineupRules": lineup_rules,
        "schedule": schedule,
        "rosters": normalized_rosters,
        "matchups": matchups,
        "playerGames": player_games,
        "finals": finals,
        "decisions": [],
        "thresholds": tuple(pc.THRESHOLDS),
        "rosterExclusions": incomplete,
    }
    return cases


def _build_rotation_real_cases(rotation, rosters_by_team, league, players,
                               nba_to_sleeper, outcomes):
    """Scenario B: II.5 feasible-team real games on 2025-12-02."""
    buy = {}
    for (game_id, player_id), outcome in outcomes.items():
        buy[(game_id, player_id)] = outcome
    real_keys = [key for key, entry in rotation["playerGames"].items()
                 if entry.get("season") == "2025"]
    games = {}
    for key in real_keys:
        entry = rotation["playerGames"][key]
        games[entry["gameId"]] = {
            "gameId": entry["gameId"], "targetDate": entry["targetDate"],
            "week": 10,
            "teams": set(),
        }
    for key in real_keys:
        entry = rotation["playerGames"][key]
        games[entry["gameId"]]["teams"].add(entry["teamId"])
    ordered_games = sorted(games.values(), key=lambda item: item["gameId"])
    home_away = {}
    schedule_games = []
    for game in ordered_games:
        teams = sorted(game["teams"])
        home_away[game["gameId"]] = (teams[0], teams[1])
        schedule_games.append({
            "gameId": game["gameId"], "week": 10, "tipoff": None,
            "verifiedTipoff": None,
            "weekAssignmentSource": "ii5_rotation_fixture_verified_real_game",
            "weekAssignmentVerified": True,
            "homeTeamId": teams[0], "awayTeamId": teams[1],
            "date": game["targetDate"],
        })
    schedule = {
        "scheduleVersion": "diagnostic-rotation-real-games-1",
        "knownFrom": "2025-12-01T00:00:00Z",
        "boundaries": [{"leagueId": pc.PRIMARY_LEAGUE, "season": "2025",
                        "week": 10, "startAt": "2025-12-01T00:00:00Z",
                        "endAt": "2025-12-08T00:00:00Z",
                        "source": "monday_sunday_us_calendar_week", "verified": True}],
        "games": schedule_games,
    }
    weekly.validate_schedule_fixture(schedule)
    normalized_rosters = {}
    ineligible_roster = []
    for team_id, player_ids in rosters_by_team.items():
        entries = []
        for player_id in player_ids:
            rotation_entry = next(
                (entry for key, entry in rotation["playerGames"].items()
                 if key.startswith("2025|") and entry["teamId"] == team_id
                 and entry["playerId"] == player_id), None)
            if rotation_entry is not None and not bool(rotation_entry.get("eligible", True)):
                # Official Out/Doubtful rotation players are excluded from the
                # diagnostic roster pool.  Their forecasted player-games stay
                # in ``playerGames`` so they are still reported (as
                # ``pending_final`` here, never as zero) rather than silently
                # dropped, but they can never be selected.
                ineligible_roster.append({
                    "teamId": team_id, "playerId": player_id,
                    "reason": "rotation_fixture_ineligible_official_zero",
                    "status": rotation_entry.get("status"),
                    "officialZero": bool(rotation_entry.get("officialZero", False))})
                continue
            sleeper_id = nba_to_sleeper.get(player_id)
            player_data = players.get(str(sleeper_id), {}) if sleeper_id else {}
            entries.append({"playerId": player_id,
                            "positions": _positions(player_data),
                            "bench": False,
                            "name": player_data.get("full_name")})
        normalized_rosters[str(team_id)] = {"rosterId": str(team_id),
                                            "players": entries}
    player_games = []
    finals = []
    for key in real_keys:
        entry = rotation["playerGames"][key]
        game_id, player_id = entry["gameId"], entry["playerId"]
        fpts = np.asarray(entry["fpts"], dtype=float)
        minutes = np.asarray(entry["minutes"], dtype=float)
        lines = entry.get("lines")
        complete_lines = bool(entry.get("completeLines"))
        if complete_lines:
            # Exact rescoring of the coherent box lines under primary weights;
            # reported separately from the fixture's rounded fpts arrays.
            fpts_exact = cj.score_lines_exact(lines, pc.PRIMARY_WEIGHTS)
            if np.max(np.abs(fpts_exact - fpts)) > 2e-6:
                raise ValueError(f"rotation line rescoring differs for {key}")
            fpts = fpts_exact
            minutes = np.asarray([float(line["min"]) for line in lines])
        player_games.append(cj.player_game_package(
            player_game_key=key, player_id=player_id, game_id=game_id,
            team_id=entry["teamId"], season="2025", week=10,
            forecast_basis="ii5_feasible_rotation", fpts=fpts,
            minutes=minutes, lines=lines, complete_lines=complete_lines,
            as_issued_median_fpts=entry.get("asIssuedMedianFpts"),
            as_issued_median_minutes=entry.get("asIssuedMedianMinutes"),
            source="ii5_rotation_fixture"))
        outcome = buy.get((game_id, player_id))
        state = outcome.get("resultState") if outcome else None
        if state == "verified_played":
            finals.append({
                "playerGameKey": key, "outcomeState": "verified_played",
                "finalRevision": "task2-outcome", "verified": True,
                "boxScore": {field: int(outcome["boxScore"][field])
                             for field in cj.COUNT_FIELDS},
                "minutes": float(outcome["minutes"]),
            })
        elif state == "verified_dnp":
            finals.append({"playerGameKey": key, "outcomeState": "verified_dnp",
                           "finalRevision": "task2-outcome", "verified": True})
    matchups = []
    for game in ordered_games:
        home, away = home_away[game["gameId"]]
        matchups.append({
            "matchupId": f"realgame-{game['gameId']}-{home}-vs-{away}",
            "leagueId": pc.PRIMARY_LEAGUE, "season": "2025", "week": 10,
            "homeRosterId": home, "awayRosterId": away,
            "settledSlots": {"home": [], "away": []},
        })
    cases = {
        "caseSetId": "ii5-feasible-real-games-2025-12-02",
        "caseSetVersion": "part2-task6-real-diagnostic-1",
        "evidenceRole": EVIDENCE_ROLE,
        "diagnostic": True,
        "evidenceLabel": ("real 2025-12-02 games from II.5 feasible rotation "
                          "fixture; NBA teams used as diagnostic rosters; no "
                          "origin-known fantasy roster capture for 2025"),
        "scoring": {"league": pc.PRIMARY_LEAGUE,
                    "scoringRevision": pc.SCORING_REVISION,
                    "weights": dict(pc.PRIMARY_WEIGHTS)},
        "lineupRules": _league_lineup_rules(league),
        "schedule": schedule,
        "rosters": normalized_rosters,
        "matchups": matchups,
        "playerGames": player_games,
        "finals": finals,
        "decisions": [],
        "thresholds": tuple(pc.THRESHOLDS),
        "rotationPassed": True,
        "rosterExclusions": ineligible_roster,
    }
    return cases


def _summary(scenario, result, notes):
    matchups = result["matchups"]
    arm_rows = {}
    for arm in result["arms"]:
        metrics = result["matchupMetrics"].get(arm, {})
        weekly = result["weeklyHighMetrics"].get(arm, {})
        dependence = result["dependence"].get(arm, {})
        marginals = result["marginals"].get(arm, {})
        arm_rows[arm] = {
            "matchup": {key: metrics.get(key) for key in
                        ("n", "homeWinBrier", "awayWinBrier", "tieBrier",
                         "meanPredictedHomeWin", "realizedHomeWinRate",
                         "meanPredictedTie", "realizedTieRate",
                         "winReliability", "tieReliability")
                        if key in metrics},
            "weeklyHigh": weekly,
            "dependence": {key: {sub: value[sub] for sub in
                                 ("pairs", "meanSpearman", "positivePairs",
                                  "skippedConstant")}
                           for key, value in dependence.items()
                           if isinstance(value, dict)},
            "marginals": {key: marginals.get(key) for key in
                          ("playerGamesChecked", "marginalsPreserved",
                           "fptsMismatches", "lineMultisetMismatches",
                           "maxAbsFptsDiff", "baselineSource")
                          if key in marginals},
        }
    return {
        "scenario": scenario,
        "caseSetId": result["caseSetId"],
        "evidenceRole": result["evidenceRole"],
        "diagnostic": True,
        "releaseEligible": False,
        "labels": result["labels"],
        "drawCount": result["drawCount"],
        "seed": result["seed"],
        "factorCorrelation": result["factorCorrelation"],
        "scoring": result["scoring"],
        "arms": result["arms"],
        "counts": result["counts"],
        "rotation": result["rotation"],
        "armRows": arm_rows,
        "matchupRows": [{
            "matchupId": matchup["matchupId"], "week": matchup["week"],
            "supported": matchup["supported"],
            "unsupportedReasons": matchup["unsupportedReasons"],
            "realizedTotals": matchup["realizedTotals"],
            "realizedOutcome": matchup["realizedOutcome"],
            "settledScores": {side: matchup["sides"][side]["settledScore"]
                              for side in ("home", "away")},
            "lineups": {side: {
                "assignment": matchup["sides"][side]["lineup"].get("assignment"),
                "totalProjected": matchup["sides"][side]["lineup"].get("totalProjected"),
                "benchPlayers": matchup["sides"][side]["lineup"].get("benchPlayers"),
                "settledSlots": matchup["sides"][side]["settledSlots"],
            } for side in ("home", "away")},
            "arms": {arm: {key: value for key, value in payload.items()
                           if key not in ("home", "away")}
                     for arm, payload in matchup["arms"].items()},
            "armAvailability": matchup["armAvailability"],
        } for matchup in matchups],
        "unsupported": result["unsupported"],
        "notes": notes,
    }


def main():
    started = time.time()
    HERE.mkdir(parents=True, exist_ok=True)
    sources = _source_manifest()
    rotation = cj.load_rotation_package()
    rotation_manifest = json.loads(
        (cj.ROTATION_FIXTURE_DIR / "manifest.json").read_text())
    print(json.dumps({"rotationSource": rotation["source"],
                      "rotationFixtureId": rotation["fixtureId"],
                      "rotationManifestSha256": rotation["manifestSha256"],
                      "rotationPlayerGames": len(rotation["playerGames"])}))

    # -- 1. fixture evaluation -------------------------------------------
    fixture_cases = cj.load_weekly_fixture()
    fixture_result = cj.evaluate_cases(fixture_cases, rotation=rotation)
    fixture_summary = _summary(
        "weekly-fixture", fixture_result,
        "Synthetic complete-line weekly fixture; not real evidence.")
    (HERE / "fixture-evaluation.json").write_text(
        json.dumps(_compact(fixture_result), indent=1) + "\n", encoding="utf-8")
    (HERE / "fixture-summary.json").write_text(
        json.dumps(fixture_summary, indent=1) + "\n", encoding="utf-8")
    print("fixture evaluation done", round(time.time() - started, 1), "s")

    # -- 2. Task 2 real team-weeks (scenario A) ---------------------------
    z, scores, minutes_draws, index, present, basis, outcomes, r7 = _task2_inputs()
    rosters_raw, league, players, people, sleeper_to_nba, nba_to_sleeper = _sleeper_sources()
    rosters = {int(r["roster_id"]): [str(x) for x in r["players"]]
               for r in rosters_raw}
    roster_ids = list(ROSTERS)
    task2_cases = _build_weekly_cases(
        rosters, league, players, people, sleeper_to_nba, nba_to_sleeper,
        z, scores, minutes_draws, index, present, basis, outcomes, r7,
        case_set_id="task2-real-team-weeks-rosters1-4-weeks8-10",
        evidence_role=EVIDENCE_ROLE, roster_ids=roster_ids,
        weeks={8: WEEKS[8], 9: WEEKS[9], 10: WEEKS[10]},
        matchups_by_week=MATCHUPS_BY_WEEK)
    (HERE / "task2-cases-input.json").write_text(json.dumps({
        "caseSetId": task2_cases["caseSetId"],
        "evidenceLabel": task2_cases["evidenceLabel"],
        "rosterIds": roster_ids,
        "weeks": {str(week): list(span) for week, span in WEEKS.items()},
        "matchups": [m["matchupId"] for m in task2_cases["matchups"]],
        "playerGames": len(task2_cases["playerGames"]),
        "finals": len(task2_cases["finals"]),
        "rosterExclusions": task2_cases["rosterExclusions"],
        "scoring": task2_cases["scoring"],
        "lineupRules": task2_cases["lineupRules"],
        "playerGameKeysSha256": cj.hashlib.sha256(
            "\n".join(sorted(pg["playerGameKey"] for pg in task2_cases["playerGames"])).encode()
        ).hexdigest(),
    }, indent=1) + "\n", encoding="utf-8")
    print("task2 cases built", round(time.time() - started, 1), "s")
    task2_result = cj.evaluate_cases(task2_cases, rotation=rotation)
    task2_summary = _summary(
        "task2-real-team-weeks", task2_result,
        "Inspected Task 2 blocks; diagnostic roster construction from the "
        "2026-12-29 replay refresh capture; R7 pre-week retained hmm_current "
        "draws; validated Task 2 final box scores; no settled/locked scores "
        "retained -> locked-choice grading deferred.")
    (HERE / "task2-real-team-weeks.json").write_text(
        json.dumps(_compact(task2_result), indent=1) + "\n", encoding="utf-8")
    (HERE / "task2-real-team-weeks-summary.json").write_text(
        json.dumps(task2_summary, indent=1) + "\n", encoding="utf-8")
    print("task2 real team-weeks done", round(time.time() - started, 1), "s",
          json.dumps(task2_result["counts"]))

    # -- 3. II.5 feasible real games (scenario B) -------------------------
    real_keys = [key for key, entry in rotation["playerGames"].items()
                 if entry.get("season") == "2025"]
    rosters_by_team = defaultdict(list)
    for key in real_keys:
        entry = rotation["playerGames"][key]
        rosters_by_team[entry["teamId"]].append(entry["playerId"])
    rotation_cases = _build_rotation_real_cases(
        rotation, rosters_by_team, league, players, nba_to_sleeper, outcomes)
    print("ii5 cases built", round(time.time() - started, 1), "s")
    rotation_result = cj.evaluate_cases(rotation_cases, rotation=rotation)
    rotation_summary = _summary(
        "ii5-feasible-real-games", rotation_result,
        "Real 2025-12-02 games from the II.5 feasible rotation fixture; "
        "complete feasible box lines exactly rescored; NBA teams used as "
        "diagnostic rosters; Task 2 retained predictions exclude the "
        "development block (0/68 player-games), so arms compare dependence "
        "on the II.5 feasible draws. One game per player-week.")
    (HERE / "ii5-feasible-real-games.json").write_text(
        json.dumps(_compact(rotation_result), indent=1) + "\n", encoding="utf-8")
    (HERE / "ii5-feasible-real-games-summary.json").write_text(
        json.dumps(rotation_summary, indent=1) + "\n", encoding="utf-8")
    print("ii5 feasible real games done", round(time.time() - started, 1), "s",
          json.dumps(rotation_result["counts"]))

    # -- 4. aggregate diagnostic summary ----------------------------------
    diagnostic = {
        "moduleVersion": cj.MODULE_VERSION,
        "protocol": "part-2-task-6-joint-weekly-diagnostic-1",
        "generatedAtUtc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "evidenceScope": EVIDENCE_SCOPE,
        "diagnostic": True,
        "activationAllowed": False,
        "releaseEligible": False,
        "realLockedChoiceGrading": "deferred (no verified settled/locked scores retained)",
        "drawCount": cj.DRAW_COUNT,
        "seed": cj.DEFAULT_SEED,
        "factorCorrelation": cj.FACTOR_CORRELATION,
        "arms": list(cj.ARMS),
        "scenarios": {
            "fixture": {"summary": "fixture-summary.json",
                        "full": "fixture-evaluation.json"},
            "task2RealTeamWeeks": {"summary": "task2-real-team-weeks-summary.json",
                                   "full": "task2-real-team-weeks.json"},
            "ii5FeasibleRealGames": {"summary": "ii5-feasible-real-games-summary.json",
                                     "full": "ii5-feasible-real-games.json"},
        },
        "fixture": {
            "caseSetId": fixture_result["caseSetId"],
            "counts": fixture_result["counts"],
            "rotation": fixture_result["rotation"],
            "weeklyHigh": {arm: fixture_result["weeklyHighMetrics"][arm]["all"]
                           for arm in fixture_result["arms"]},
            "matchupMetrics": {arm: {key: snapshot for key, snapshot in
                                     fixture_result["matchupMetrics"][arm].items()
                                     if key in ("n", "homeWinBrier", "tieBrier",
                                                "meanPredictedHomeWin",
                                                "realizedHomeWinRate", "meanPredictedTie",
                                                "realizedTieRate")}
                               for arm in fixture_result["arms"]},
            "dependence": {arm: fixture_result["dependence"][arm]
                           for arm in fixture_result["arms"]},
            "marginals": fixture_result["marginals"],
            "decisions": fixture_result["decisions"],
            "armRows": fixture_summary["armRows"],
        },
        "task2RealTeamWeeks": {
            "caseSetId": task2_result["caseSetId"],
            "evidenceLabel": task2_cases["evidenceLabel"],
            "counts": task2_result["counts"],
            "rotation": task2_result["rotation"],
            "weeklyHigh": {arm: task2_result["weeklyHighMetrics"][arm]
                           for arm in task2_result["arms"]},
            "matchupMetrics": {arm: task2_result["matchupMetrics"][arm]
                               for arm in task2_result["arms"]},
            "dependence": {arm: task2_result["dependence"][arm]
                           for arm in task2_result["arms"]},
            "marginals": task2_result["marginals"],
            "unsupported": task2_result["unsupported"],
            "armRows": task2_summary["armRows"],
        },
        "ii5FeasibleRealGames": {
            "caseSetId": rotation_result["caseSetId"],
            "evidenceLabel": rotation_cases["evidenceLabel"],
            "counts": rotation_result["counts"],
            "rotation": rotation_result["rotation"],
            "weeklyHigh": {arm: rotation_result["weeklyHighMetrics"][arm]
                           for arm in rotation_result["arms"]},
            "matchupMetrics": {arm: rotation_result["matchupMetrics"][arm]
                               for arm in rotation_result["arms"]},
            "dependence": {arm: rotation_result["dependence"][arm]
                           for arm in rotation_result["arms"]},
            "marginals": rotation_result["marginals"],
            "unsupported": rotation_result["unsupported"],
            "armRows": rotation_summary["armRows"],
        },
        "rotationFixture": {
            "fixtureId": rotation["fixtureId"],
            "fixtureVersion": rotation["fixtureVersion"],
            "manifestSha256": rotation["manifestSha256"],
            "teamGameIds": rotation_manifest.get("teamGameIds"),
            "playerGameCount": len(rotation["playerGames"]),
            "realGameCount": len({key.split("|")[1] for key in real_keys}),
            "realPlayerGameCount": len(real_keys),
            "coverageOnTask2RealTeamWeeks": {
                "realCoveredPlayerGames": task2_result["rotation"]["realCoveredPlayerGames"],
                "stubFallbackPlayerGames": task2_result["rotation"]["stubFallbackPlayerGames"],
                "note": ("The II.5 rotation fixture covers its own real "
                         "2025-12-02 games and synthetic 2027 audit games; it "
                         "does not cover the Task 2 2026-12 team-weeks."),
            },
            "realGameScenario": {
                "games": [s["gameId"] for s in schedule_games_for(rotation_cases)],
                "playerGames": len(rotation_cases["playerGames"]),
                "finals": len(rotation_cases["finals"]),
            },
        },
        "sources": sources,
        "fixtureArtifacts": {
            "weeklyFixture": {"path": "model/fixtures/prospective-2027/weekly/weekly-fixture.json",
                              "sha256": fixture_cases["fixtureSha256"]},
            "decisionLog": {"path": "model/fixtures/prospective-2027/weekly/decision-log.json",
                            "sha256": fixture_cases["decisionLogSha256"]},
            "rotationStub": {"path": "model/fixtures/prospective-2027/weekly/rotation-stub.json",
                             "sha256": fixture_cases["rotationStubSha256"]},
            "rotationFixtureManifest": {
                "path": "model/fixtures/prospective-2027/rotation/manifest.json",
                "sha256": rotation["manifestSha256"]},
        },
        "elapsedSeconds": round(time.time() - started, 2),
    }
    (HERE / "diagnostic-summary.json").write_text(
        json.dumps(diagnostic, indent=1) + "\n", encoding="utf-8")
    print(json.dumps({
        "elapsedSeconds": diagnostic["elapsedSeconds"],
        "artifacts": sorted(path.name for path in HERE.glob("*.json")),
    }, indent=1))


def schedule_games_for(cases):
    return cases["schedule"]["games"]


if __name__ == "__main__":
    main()
