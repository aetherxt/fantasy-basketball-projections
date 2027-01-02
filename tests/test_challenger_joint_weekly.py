"""Part II.6 joint weekly and matchup draw challenger tests.

Fixture and synthetic-only.  Covers:
* exact complete-line validation/rescoring (model.score / scoring_line, bonus
  and Decimal half-up custom weights; declared fpts mismatch rejected);
* rank coupling marginal preservation (exact FPTS/minutes/line multisets),
  same-game dependence (teammates and shared opponents) and cross-game role
  persistence ablations independently before the combined arm;
* legal lineup selection from as-issued medians (restrictive slot + flex
  maximum-weight assignment, bench-in-the-pool, each player at most once,
  settled slots fixed and removed from the pool);
* verified schedule/game sets: schedule corrections moved in and out, an
  unverified assignment, a one-game week, a fixed settled slot and a tie;
* win/loss/tie distributions, weekly-high CRPS, strict beat probabilities
  (FPTS > scoreToBeat; ties never beat), matchup reliability on a hand-audited
  mixed win/loss/tie pair, and the II.5 feasible-team combined arm join
  (identity stub by default, real rotation layout parser, coverage fallback).
"""
from __future__ import annotations

import json
import math
import tempfile
import unittest
from pathlib import Path

import numpy as np

from . import challenger_joint_weekly as cj
from . import model
from . import prospective_contract as pc
from . import scoring_line, weekly

ROOT = Path(__file__).resolve().parents[1]
FIXTURE_DIR = ROOT / "model/fixtures/prospective-2027/weekly"
WEIGHTS = dict(pc.PRIMARY_WEIGHTS)

# Prototype lines mirrored from the fixture generator (hand-audited scores).
L9 = dict(pts=9, fgm=3, fga=8, fg3m=2, fg3a=5, ftm=1, fta=2, oreb=1, dreb=2,
          ast=1, stl=0, blk=0, tov=1, pf=1, tf=0, ff=0, min=24.0)
L10 = dict(pts=10, fgm=4, fga=8, fg3m=2, fg3a=4, ftm=0, fta=0, oreb=1, dreb=3,
           ast=2, stl=0, blk=0, tov=1, pf=1, tf=0, ff=0, min=28.0)
L12 = dict(pts=12, fgm=5, fga=10, fg3m=1, fg3a=3, ftm=1, fta=2, oreb=1, dreb=3,
           ast=2, stl=0, blk=0, tov=1, pf=1, tf=0, ff=0, min=26.0)
L14 = dict(pts=14, fgm=5, fga=11, fg3m=2, fg3a=5, ftm=2, fta=2, oreb=1, dreb=4,
           ast=2, stl=1, blk=0, tov=1, pf=1, tf=0, ff=0, min=29.0)
L18 = dict(pts=18, fgm=6, fga=13, fg3m=2, fg3a=5, ftm=4, fta=5, oreb=1, dreb=4,
           ast=3, stl=1, blk=1, tov=2, pf=1, tf=0, ff=0, min=33.0)
L24 = dict(pts=24, fgm=8, fga=16, fg3m=3, fg3a=7, ftm=5, fta=6, oreb=1, dreb=5,
           ast=5, stl=1, blk=1, tov=2, pf=1, tf=0, ff=0, min=35.0)
L30 = dict(pts=30, fgm=10, fga=19, fg3m=3, fg3a=8, ftm=7, fta=8, oreb=2, dreb=6,
           ast=6, stl=2, blk=1, tov=2, pf=1, tf=0, ff=0, min=36.0)
L32 = dict(pts=32, fgm=11, fga=21, fg3m=4, fg3a=9, ftm=6, fta=7, oreb=2, dreb=7,
           ast=7, stl=2, blk=1, tov=3, pf=1, tf=0, ff=0, min=37.0)


def _counts(line):
    return {field: int(line[field]) for field in cj.COUNT_FIELDS}


def _support(*pairs):
    """pairs of (line, count); fixture support dicts."""
    return [{"line": dict(line), "draws": count} for line, count in pairs]


def _final(key, line, weights=None, *, state="verified_played", fpts=None):
    weights = dict(WEIGHTS if weights is None else weights)
    if state != "verified_played":
        return {"playerGameKey": key, "outcomeState": state,
                "finalRevision": "rev-test"}
    exact = cj.score_counts_exact(_counts(line), float(line["min"]), weights)
    entry = {"playerGameKey": key, "outcomeState": "verified_played",
             "finalRevision": "rev-test", "verified": True,
             "boxScore": _counts(line), "minutes": float(line["min"]),
             "fpts": exact if fpts is None else fpts}
    return entry


def _game(game_id, home, away, week=9, verified=True):
    return {
        "gameId": game_id, "week": week,
        "tipoff": "2026-12-16T00:00:00Z",
        "verifiedTipoff": "2026-12-16T00:00:00Z" if verified else None,
        "weekAssignmentSource": ("verified_nba_week_calendar" if verified
                                 else "provisional_nba_week"),
        "weekAssignmentVerified": bool(verified),
        "homeTeamId": home, "awayTeamId": away,
    }


def build_mini_cases(team_players, games, matchups, *, weights=None,
                     slots=None, bench_slots=0, evidence_role="fixture",
                     season="2026", week=9, settled=None, decisions=None,
                     case_set_id="mini"):
    """Build a small normalized case set for hand-auditable tests.

    ``team_players`` maps rosterId -> list of player dicts:
      ``{playerId, teamId, positions, bench?, games: {gameId: support},
         finals: {gameId: line | ("dnp",)}}``.
    ``games``: list of schedule game dicts.  ``settled``: optional
    ``{matchupId: {"home": [...], "away": [...]}}`` (raw settled entries).
    """
    weights = dict(WEIGHTS if weights is None else weights)
    revision = pc.scoring_revision(weights)
    schedule = {
        "scheduleVersion": "mini-schedule-1",
        "knownFrom": "2026-12-14T00:00:00Z",
        "boundaries": [
            {"leagueId": pc.PRIMARY_LEAGUE, "season": season, "week": week,
             "startAt": "2026-12-14T00:00:00Z", "endAt": "2026-12-21T00:00:00Z",
             "source": "fixture", "verified": True}],
        "games": games,
    }
    weekly.validate_schedule_fixture(schedule)
    slots = slots or cj.expand_slots([
        {"slotName": "UTIL", "eligiblePositions": ["PG", "SG", "SF", "PF", "C"]}])
    players = []
    rosters = {}
    player_games = []
    finals = []
    for roster_id, entries in team_players.items():
        rosters[roster_id] = {"rosterId": roster_id, "players": []}
        for player in entries:
            players.append({"playerId": player["playerId"],
                            "name": player["playerId"],
                            "rosterId": roster_id,
                            "nbaTeamId": player.get("teamId"),
                            "positions": list(player["positions"]),
                            "bench": bool(player.get("bench", False))})
            rosters[roster_id]["players"].append({
                "playerId": player["playerId"],
                "positions": list(player["positions"]),
                "bench": bool(player.get("bench", False)),
                "nbaTeamId": player.get("teamId"),
            })
            for game_id, support in player["games"].items():
                key = f"{season}|{game_id}|{player['playerId']}"
                draws = cj.expand_support_draws(
                    player_game_key=key, support=support, weights=weights,
                    draw_count=cj.DRAW_COUNT, draw_seed=None,
                    context=f"mini[{key}]")
                player_games.append(cj.player_game_package(
                    player_game_key=key, player_id=player["playerId"],
                    game_id=game_id, team_id=player.get("teamId"),
                    season=season, week=player.get("weeks", {}).get(game_id, week),
                    forecast_basis="assumes_playing", fpts=draws["fpts"],
                    minutes=draws["minutes"], lines=draws["lines"],
                    complete_lines=True, source="mini_fixture"))
                final_spec = player.get("finals", {}).get(game_id)
                if final_spec is not None:
                    if isinstance(final_spec, tuple) and final_spec[0] == "dnp":
                        finals.append({"playerGameKey": key,
                                       "outcomeState": "verified_dnp",
                                       "finalRevision": "rev-test"})
                    else:
                        finals.append(_final(key, final_spec, weights))
    matchup_defs = []
    for matchup in matchups:
        mid = matchup["matchupId"]
        settled_raw = (settled or {}).get(mid, {"home": [], "away": []})
        settled_formatted = {"home": [], "away": []}
        for side in ("home", "away"):
            for raw in settled_raw.get(side, []):
                if "settledScore" in raw:
                    entry = dict(raw)
                else:
                    final = next(item for item in finals
                                 if item["playerGameKey"].endswith(
                                     f"|{raw['gameId']}|{raw['playerId']}")
                                 and item["outcomeState"] == "verified_played")
                    entry = {"slotName": raw["slotName"],
                             "playerId": raw["playerId"],
                             "gameId": raw["gameId"],
                             "settledScore": final["fpts"],
                             "settledSource": "verified_final",
                             "finalRevision": "rev-test"}
                settled_formatted[side].append(entry)
        matchup_defs.append({
            "matchupId": mid, "leagueId": pc.PRIMARY_LEAGUE, "season": season,
            "week": int(matchup.get("week", week)),
            "homeRosterId": matchup["homeRosterId"],
            "awayRosterId": matchup["awayRosterId"],
            "settledSlots": settled_formatted,
        })
    cases = {
        "caseSetId": case_set_id,
        "caseSetVersion": "mini-cases-1",
        "evidenceRole": evidence_role,
        "diagnostic": True,
        "scoring": {"league": pc.PRIMARY_LEAGUE, "scoringRevision": revision,
                    "weights": weights},
        "lineupRules": {"slots": slots, "benchSlots": bench_slots},
        "schedule": schedule,
        "rosters": rosters,
        "matchups": matchup_defs,
        "playerGames": player_games,
        "finals": finals,
        "decisions": list(decisions or []),
        "thresholds": tuple(pc.THRESHOLDS),
    }
    return cases


# ---------------------------------------------------------------------------
# Cached fixture load + evaluation
# ---------------------------------------------------------------------------
_CACHE = {}


def _fixture():
    if "fixture" not in _CACHE:
        _CACHE["fixture"] = cj.load_weekly_fixture()
    return _CACHE["fixture"]


def _result():
    if "result" not in _CACHE:
        _CACHE["result"] = cj.evaluate_cases(_fixture())
    return _CACHE["result"]


def _expected():
    return json.loads((FIXTURE_DIR / "expected.json").read_text())


def _coupled(arm):
    if ("coupled", arm) not in _CACHE:
        _CACHE[("coupled", arm)] = cj.couple_player_games(
            _fixture()["playerGames"], arm=arm)[0]
    return _CACHE[("coupled", arm)]


def _spearman(left, right):
    from scipy.stats import spearmanr
    return float(spearmanr(left, right).statistic)


# ---------------------------------------------------------------------------
# 1. Exact custom scoring and complete-line validation
# ---------------------------------------------------------------------------
class ExactScoringTest(unittest.TestCase):
    def test_complete_line_validation_and_hand_checked_scores(self):
        # L10 = 10*0.5 + 2*0.75 + 8*0.15 - 4*0.2 + 0.7 + 3*0.5 + 2*0.4 - 0.5
        self.assertAlmostEqual(cj.score_counts_exact(_counts(L10), 28.0, WEIGHTS),
                               9.4, places=12)
        # L18 = 18*0.5 + 3*0.75 + 1.5 + 13*0.15 - 7*0.2 + 0.7 + 4*0.5 + 1.5
        #       + 2*0.4 - 2*0.5
        self.assertAlmostEqual(cj.score_counts_exact(_counts(L18), 33.0, WEIGHTS),
                               17.3, places=12)
        # L32: pts 32, ast 7, blk 1, stl 2, fga 21, fgmi 10, oreb 2, dreb 7,
        # tpm 4, tov 3.
        self.assertAlmostEqual(cj.score_counts_exact(_counts(L32), 37.0, WEIGHTS),
                               31.9, places=12)
        # score_lines_exact vectorized path agrees with per-line exact scoring.
        array = cj.score_lines_exact([L10, L18, L32], WEIGHTS)
        np.testing.assert_allclose(array, [9.4, 17.3, 31.9], atol=1e-12)
        # Primary-league fast path equals model.score for each line.
        for line in (L10, L18, L32):
            self.assertEqual(cj.score_counts_exact(_counts(line), line["min"], WEIGHTS),
                             float(model.score({**_counts(line), "min": line["min"]},
                                               WEIGHTS)))

    def test_declared_fpts_must_equal_exact_rescore(self):
        cases = build_mini_cases(
            {"teamA": [{"playerId": "p1", "teamId": "nba1", "positions": ["SG"],
                        "games": {"g1": _support((L18, 320))},
                        "finals": {"g1": L18}}],
             "teamB": [{"playerId": "p2", "teamId": "nba2", "positions": ["SG"],
                        "games": {"g1": _support((L10, 320))},
                        "finals": {"g1": L10}}]},
            [_game("g1", "nba1", "nba2")],
            [{"matchupId": "m", "homeRosterId": "teamA", "awayRosterId": "teamB"}])
        for final in cases["finals"]:
            if final["playerGameKey"].endswith("|g1|p1"):
                final["fpts"] = float(final["fpts"]) + 0.01
        with self.assertRaises(ValueError) as ctx:
            cj.evaluate_cases(cases)
        self.assertIn("declared fpts", str(ctx.exception))

    def test_invalid_complete_lines_rejected(self):
        with self.assertRaises(ValueError):
            cj.validate_complete_line({**L18, "pts": 19})
        with self.assertRaises(ValueError):
            cj.validate_complete_line({**L18, "reb": 99})
        with self.assertRaises(ValueError):
            cj.validate_complete_line({**L18, "fgm": 3.5})
        with self.assertRaises(ValueError):
            cj.validate_complete_line({**L18, "min": -1.0})
        with self.assertRaises(ValueError):
            cj.validate_complete_line({**L18, "min": 61.0})
        with self.assertRaises(ValueError):
            cj.validate_complete_line({**L18, "min": float("nan")})
        missing = dict(L18)
        missing.pop("ast")
        with self.assertRaises(ValueError):
            cj.validate_complete_line(missing)

    def test_exact_custom_scoring_with_minutes_and_half_up_rounding(self):
        # Fractional non-cent weights with a minute term force the Decimal
        # half-up path in model.score; 3 assists * 0.005 = 0.015 -> 0.02.
        self.assertEqual(
            cj.score_counts_exact(_counts(L18), 33.0, {"ast": 0.005}), 0.02)
        self.assertEqual(model.score(_counts(L18), {"ast": 0.005}), 0.02)
        # Minute-weighted custom rule: 0.5*18 + 0.05*33.0 = 10.65.
        self.assertEqual(
            cj.score_counts_exact(_counts(L18), 33.0, {"min": 0.05, "pts": 0.5}),
            10.65)
        self.assertEqual(
            float(scoring_line.score_scoring_line(_counts(L18), {"min": 0.05, "pts": 0.5},
                                                  minutes=33.0)), 10.65)

    def test_custom_scoring_flows_through_evaluation(self):
        weights = {"pts": 0.5, "ast": 0.755, "min": 0.01, "tov": -0.3,
                   "dd": 1.25, "td": 2.5, "bonus_ast_15p": 3.0,
                   "bonus_pt_40p": 2.5, "bonus_pt_50p": 5.0,
                   "bonus_reb_20p": 3.0, "ff": -1.0}
        revision = pc.scoring_revision(weights)
        high = dict(L24)
        low = dict(L18)
        cases = build_mini_cases(
            {"teamA": [{"playerId": "p1", "teamId": "nba1", "positions": ["SG"],
                        "games": {"g1": _support((low, 160), (high, 160))},
                        "finals": {"g1": low}}],
             "teamB": [{"playerId": "p2", "teamId": "nba2", "positions": ["SG"],
                        "games": {"g1": _support((L10, 320))},
                        "finals": {"g1": L10}}]},
            [_game("g1", "nba1", "nba2")],
            [{"matchupId": "m", "homeRosterId": "teamA", "awayRosterId": "teamB"}],
            weights=weights)
        result = cj.evaluate_cases(cases, arms=("independent", "joint_combined"))
        self.assertEqual(result["scoring"]["scoringRevision"], revision)
        self.assertEqual(result["scoring"]["weights"], weights)
        low_custom = cj.score_counts_exact(_counts(low), low["min"], weights)
        high_custom = cj.score_counts_exact(_counts(high), high["min"], weights)
        p1 = result["playerWeeks"]["p1|9"]
        # The final is the low line, so the actual weekly high ties the low
        # support score; under strict beat the 160 low draws do not beat.
        self.assertAlmostEqual(p1["actualWeeklyHigh"], low_custom, places=9)
        # As-issued projection is the type-7 median of the custom-scored draws.
        self.assertAlmostEqual(p1["asIssuedProjection"],
                               (low_custom + high_custom) / 2.0, places=9)
        # Independent exact beat at the low score is exactly 0.5 under custom
        # scoring as well, and the coupled arm preserves the marginal values.
        decision = {
            "decisionId": "d-tie", "leagueId": pc.PRIMARY_LEAGUE,
            "rosterId": "teamA", "playerId": "p1", "week": 9,
            "decisionAt": "2026-12-14T12:00:00+00:00",
            "deadline": "2026-12-20T23:00:00+00:00",
            "scoreToBeat": low_custom, "gameIds": ["g1"],
            "odds": {"selectedGameIds": ["g1"],
                     "pBeatsScoreIfPlaysSelectedGames": 0.5,
                     "games": [{"gameId": "g1", "forecastId": "f",
                                "forecastBasis": "assumes_playing",
                                "pBeatsScoreIfPlays": 0.5}]},
            "issuedAt": "2026-12-14T12:00:00+00:00",
            "forecastIssuedAt": "2026-12-14T12:00:00+00:00",
            "modelVersion": "test", "scoringVersion": revision,
            "gradeStatus": "graded", "result": {"outcome": "tie_not_beat"},
        }
        # Rebuild with the same low-line final so the actual weekly high ties
        # the decision's scoreToBeat.
        cases = build_mini_cases(
            {"teamA": [{"playerId": "p1", "teamId": "nba1", "positions": ["SG"],
                        "games": {"g1": _support((low, 160), (high, 160))},
                        "finals": {"g1": low}}],
             "teamB": [{"playerId": "p2", "teamId": "nba2", "positions": ["SG"],
                        "games": {"g1": _support((L10, 320))},
                        "finals": {"g1": L10}}]},
            [_game("g1", "nba1", "nba2")],
            [{"matchupId": "m", "homeRosterId": "teamA", "awayRosterId": "teamB"}],
            weights=weights)
        cases["decisions"] = [decision]
        result = cj.evaluate_cases(cases, arms=("independent", "joint_combined"))
        entry = result["decisions"][0]
        self.assertEqual(entry["arms"]["independent"]["pBeatsExact"], 0.5)
        self.assertTrue(entry["tieAtScoreToBeat"])
        self.assertFalse(entry["realizedBeat"])
        # Complete-line scoring for the coupled home player matches model.score
        # on every draw (whole lines moved, none recombined or re-scored from
        # rounded FPTS: each draw's line is rescored exactly under the custom
        # weights and equals the coupled FPTS value).
        coupled = cj.couple_player_games(cases["playerGames"], arm="joint_combined")[0]
        for line, value in zip(coupled["2026|g1|p1"]["lines"],
                               coupled["2026|g1|p1"]["fpts"]):
            expected_value = float(model.score({**line, "min": line["min"]}, weights))
            self.assertEqual(value, expected_value)


# ---------------------------------------------------------------------------
# 2. Fixture structure, schedule validation, exact fixture expectations
# ---------------------------------------------------------------------------
class WeeklyFixtureTest(unittest.TestCase):
    def test_fixture_hashes_versions_and_existing_validators(self):
        expected = _expected()
        self.assertEqual(cj.sha256_file(FIXTURE_DIR / "weekly-fixture.json"),
                         expected["fixtureSha256"])
        self.assertEqual(cj.sha256_file(FIXTURE_DIR / "decision-log.json"),
                         expected["decisionLogSha256"])
        self.assertEqual(cj.sha256_file(FIXTURE_DIR / "rotation-stub.json"),
                         expected["rotationStubSha256"])
        payload = json.loads((FIXTURE_DIR / "weekly-fixture.json").read_text())
        self.assertEqual(payload["fixtureVersion"], cj.FIXTURE_VERSION)
        self.assertTrue(payload["diagnostic"])
        self.assertFalse(payload["labels"]["activationAllowed"])
        self.assertEqual(payload["scoring"]["scoringRevision"], pc.SCORING_REVISION)
        self.assertEqual(payload["scoring"]["weights"], WEIGHTS)
        # The existing task 6 schedule and decision fixtures validate the
        # checked-in files.
        schedule = weekly.schedule_fixture(FIXTURE_DIR / "schedule.json")
        self.assertEqual(schedule, payload["schedule"])
        decisions = weekly.decisions_fixture(FIXTURE_DIR / "decision-log.json")
        self.assertEqual(len(decisions), 6)
        self.assertEqual(len(payload["playerGames"]), 78)
        self.assertEqual(len(payload["players"]), 44)
        # SHA256SUMS covers every data file.
        sums = {}
        for line in (FIXTURE_DIR / "SHA256SUMS").read_text().splitlines():
            digest, name = line.split()
            sums[name] = digest
        for name in ("weekly-fixture.json", "schedule.json", "decision-log.json",
                     "rotation-stub.json", "expected.json"):
            self.assertEqual(sums[name], cj.sha256_file(FIXTURE_DIR / name))

    def test_verified_schedule_counts_and_corrections(self):
        schedule = _fixture()["schedule"]
        counts = weekly.verified_schedule_counts(schedule, "nba1")
        self.assertEqual(counts["9"]["scheduledGames"], 2)  # g1, g2
        self.assertEqual(weekly.verified_schedule_counts(schedule, "nba3")["9"]["scheduledGames"], 1)  # g2; gUnv unverified
        self.assertEqual(weekly.verified_schedule_counts(schedule, "nba2")["9"]["scheduledGames"], 2)  # g1, g3; gCorr week 10
        self.assertEqual(weekly.verified_schedule_counts(schedule, "nba4")["9"]["scheduledGames"], 4)  # g3, g4, g7, gIn
        self.assertEqual(weekly.verified_schedule_counts(schedule, "nba2")["10"]["scheduledGames"], 1)  # gCorr
        self.assertEqual(weekly.verified_schedule_counts(schedule, "nba4").get(
            "10", {}).get("scheduledGames", 0), 0)
        result = _result()
        p_b_pf = result["playerWeeks"]["pB_PF|9"]
        self.assertEqual(p_b_pf["gameIds"], ["g1", "g3"])
        self.assertEqual(p_b_pf["excludedGames"],
                         [{"playerGameKey": "2026|gCorr|pB_PF", "gameId": "gCorr",
                           "reason": "schedule_correction_out", "verifiedWeek": 10}])
        # The correction moved gIn into week 9 even though the player-game
        # provisional week was 8.
        p_b_g = result["playerWeeks"]["pB_G|9"]
        self.assertEqual(sorted(p_b_g["gameIds"]), ["g3", "g4", "gIn"])
        moved_in = [item for item in p_b_g["scheduleCorrections"]
                    if item["correction"] == "moved_in"]
        self.assertEqual([item["gameId"] for item in moved_in], ["gIn"])
        self.assertEqual(moved_in[0]["provisionalWeek"], 8)
        self.assertEqual(moved_in[0]["verifiedWeek"], 9)
        # Unverified assignment is excluded and never counted.
        p_a_pf = result["playerWeeks"]["pA_PF|9"]
        self.assertEqual(p_a_pf["gameIds"], ["g2"])
        self.assertEqual(p_a_pf["excludedGames"],
                         [{"playerGameKey": "2026|gUnv|pA_PF", "gameId": "gUnv",
                           "reason": "schedule_unverified"}])
        self.assertTrue(p_a_pf["oneGameWeek"])
        # The same repair resolves the other way for week 10.
        cases = _fixture()
        p_b_pf_packages = [pg for pg in cases["playerGames"]
                           if pg["playerId"] == "pB_PF"]
        week_10 = cj.resolve_game_set(p_b_pf_packages, schedule, 10)
        self.assertEqual(week_10["counted"], ["2026|gCorr|pB_PF"])
        self.assertEqual(sorted(item["gameId"] for item in week_10["excluded"]),
                         ["g1", "g3"])
        self.assertEqual(week_10["corrections"][0]["correction"], "moved_in")

    def test_expected_lineups_exclusions_and_one_game_weeks(self):
        expected = _expected()
        result = _result()
        for matchup in result["matchups"]:
            mid = matchup["matchupId"]
            self.assertTrue(matchup["supported"])
            for side in ("home", "away"):
                assignment = matchup["sides"][side]["lineup"]["assignment"]
                self.assertEqual(assignment, expected["lineupAssignments"][mid][side])
                # one counted player per slot, each player at most once
                selected = list(assignment.values())
                self.assertEqual(len(selected), len(set(selected)))
                settled_players = {entry["playerId"]
                                   for entry in matchup["sides"][side]["settledSlots"]}
                self.assertFalse(settled_players & set(selected))
                # restricted slots are removed from the open pool
                self.assertNotIn("C", matchup["sides"][side]["openSlots"])
            self.assertAlmostEqual(matchup["sides"]["home"]["settledScore"],
                                   expected["settledScores"][mid]["home"], places=9)
            self.assertAlmostEqual(matchup["sides"]["away"]["settledScore"],
                                   expected["settledScores"][mid]["away"], places=9)
        # Bench players are in the open-slot pool and can win slots.
        m1 = result["matchups"][0]
        home = m1["sides"]["home"]
        self.assertIn("pA_B1", home["lineup"]["assignment"].values())
        self.assertIn("pA_B2", home["lineup"]["assignment"].values())
        self.assertIn("pB_B1", m1["sides"]["away"]["lineup"]["assignment"].values())
        bench_selected = [pid for pid in home["lineup"]["assignment"].values()
                          if pid.startswith(("pA_B", "pB_B"))]
        self.assertTrue(bench_selected)
        # Settled slots are fixed at verified final exact scores.
        self.assertAlmostEqual(home["settledScore"],
                               cj.score_counts_exact(_counts(L24), 35.0, WEIGHTS),
                               places=9)
        # One-game weeks are identified and counted.
        one_game = {entry["playerId"] for entry in result["playerWeeks"].values()
                    if entry["supported"] and entry["oneGameWeek"]}
        self.assertEqual(one_game, set(expected["oneGameWeeks"]["players"]))
        self.assertEqual(result["counts"]["oneGameWeeks"], 17)
        # pA_PG is a one-game week (g2) nba3 player.
        self.assertEqual(result["playerWeeks"]["pA_PG|9"]["gameIds"], ["g2"])

    def test_as_issued_medians_do_not_use_outcomes(self):
        # Lineup selection uses as-issued weekly-high medians only: changing
        # every final (outcome join) must not move any selected player.
        altered = cj.load_weekly_fixture()
        altered["finals"] = [
            _final(item["playerGameKey"], L9) for item in altered["finals"]
            if item["outcomeState"] == "verified_played"]
        altered_result = cj.evaluate_cases(altered)
        original_result = _result()
        for original, changed in zip(original_result["matchups"],
                                     altered_result["matchups"]):
            for side in ("home", "away"):
                self.assertEqual(original["sides"][side]["lineup"]["assignment"],
                                 changed["sides"][side]["lineup"]["assignment"])
                self.assertEqual(original["sides"][side]["lineup"]["totalProjected"],
                                 changed["sides"][side]["lineup"]["totalProjected"])
        # Actuals and realized matchup outcomes do change with the finals.
        self.assertNotEqual(
            [m["realizedTotals"] for m in original_result["matchups"]],
            [m["realizedTotals"] for m in altered_result["matchups"]])
        fixture = _fixture()
        result = original_result
        # Explicit values: pA_SF two-game L18/L32 has P(max=17.3)=0.25 so the
        # left-inverse median is 31.9; pA_PG single game uses the type-7
        # median (17.3 + 22.95) / 2 = 20.125; pB_SF two-game L18/L24: 22.95.
        self.assertAlmostEqual(result["playerWeeks"]["pA_SF|9"]["asIssuedProjection"],
                               31.9, places=9)
        self.assertAlmostEqual(result["playerWeeks"]["pA_PG|9"]["asIssuedProjection"],
                               (17.3 + 22.95) / 2.0, places=9)
        self.assertAlmostEqual(result["playerWeeks"]["pB_SF|9"]["asIssuedProjection"],
                               22.95, places=9)
        self.assertAlmostEqual(result["playerWeeks"]["pA_PG|9"]["asIssuedProjection"],
                               cj.as_issued_lineup_projection(
                                   [pg for pg in fixture["playerGames"]
                                    if pg["playerGameKey"] == "2026|g2|pA_PG"]),
                               places=12)


# ---------------------------------------------------------------------------
# 3. Rank coupling: marginals, same-game dependence, role persistence
# ---------------------------------------------------------------------------
class CouplingTest(unittest.TestCase):
    def test_exact_marginal_preservation_in_fixture(self):
        result = _result()
        expected_arms = set(cj.ARMS)
        self.assertEqual(set(result["marginals"]), expected_arms)
        for arm, report in result["marginals"].items():
            self.assertTrue(report["marginalsPreserved"], arm)
            self.assertEqual(report["playerGamesChecked"], 78, arm)
            self.assertEqual(report["fptsMismatches"], 0, arm)
            self.assertEqual(report["lineMultisetMismatches"], 0, arm)
            self.assertEqual(report["maxAbsFptsDiff"], 0.0, arm)
            self.assertEqual(report["maxAbsMinutesDiff"], 0.0, arm)
        # The real II.5 rotation fixture (when present) covers its own real
        # games, not these synthetic fixture player-games: the fixture arm is
        # the identity stub and is labelled as such, never as real evidence.
        rotation = result["rotation"]
        self.assertEqual(rotation["source"], "stub_identity_independent")
        self.assertEqual(rotation["realCoveredPlayerGames"], 0)
        self.assertEqual(rotation["stubFallbackPlayerGames"], 78)
        self.assertIn(rotation["rotationSource"],
                      ("stub_identity_independent", "real_rotation_fixture"))
        if (cj.ROTATION_FIXTURE_DIR / "manifest.json").exists():
            self.assertEqual(rotation["rotationSource"], "real_rotation_fixture")
            self.assertEqual(rotation["fixtureId"], "prospective-2027-rotation-fixture-2")
            self.assertEqual(rotation["manifestSha256"],
                             cj.sha256_file(cj.ROTATION_FIXTURE_DIR / "manifest.json"))
        self.assertEqual(result["marginals"]["feasible_team_combined"]["baselineSource"],
                         "stub_identity_independent")
        self.assertEqual(result["marginals"]["joint_combined"]["baselineSource"],
                         "as_issued_marginals")

    def test_same_game_dependence_shared_opponents_and_teammates(self):
        fixture = _fixture()
        baseline = {pg["playerGameKey"]: pg["fpts"] for pg in fixture["playerGames"]}
        # Shared opponents: pA_SF (nba1) vs pB_SG (nba2) in g1; both supports
        # have 160 low and 160 high draws.
        left = "2026|g1|pA_SF"
        right = "2026|g1|pB_SG"
        same_game = _coupled("joint_same_game")
        role = _coupled("joint_role_persistence")
        combined = _coupled("joint_combined")
        independent = _coupled("independent")
        self.assertLess(abs(_spearman(independent[left]["fpts"], independent[right]["fpts"])), 0.15)
        self.assertGreater(_spearman(same_game[left]["fpts"], same_game[right]["fpts"]), 0.15)
        self.assertLess(abs(_spearman(role[left]["fpts"], role[right]["fpts"])), 0.15)
        self.assertGreater(_spearman(combined[left]["fpts"], combined[right]["fpts"]), 0.15)
        # Reproducible pair-level values (default fixture + seed; quoted in
        # the report and recomputable via couple_player_games on the fixture):
        # shared opponents pA_SF vs pB_SG in g1.
        self.assertAlmostEqual(_spearman(independent[left]["fpts"], independent[right]["fpts"]),
                               0.0625, places=6)
        self.assertAlmostEqual(_spearman(same_game[left]["fpts"], same_game[right]["fpts"]),
                               0.3625, places=6)
        self.assertAlmostEqual(_spearman(role[left]["fpts"], role[right]["fpts"]),
                               0.05, places=6)
        self.assertAlmostEqual(_spearman(combined[left]["fpts"], combined[right]["fpts"]),
                               0.325, places=6)
        feasible = _coupled("feasible_team_combined")
        self.assertAlmostEqual(_spearman(feasible[left]["fpts"], feasible[right]["fpts"]),
                               0.275, places=6)
        # Teammates: pA_SF and pA_UTIL on nba1 in g1.
        teammate = "2026|g1|pA_UTIL"
        self.assertGreater(_spearman(same_game[left]["fpts"], same_game[teammate]["fpts"]), 0.15)
        self.assertLess(abs(_spearman(role[left]["fpts"], role[teammate]["fpts"])), 0.15)
        self.assertGreater(_spearman(combined[left]["fpts"], combined[teammate]["fpts"]), 0.15)
        self.assertAlmostEqual(_spearman(independent[left]["fpts"], independent[teammate]["fpts"]),
                               -0.0125, places=6)
        self.assertAlmostEqual(_spearman(same_game[left]["fpts"], same_game[teammate]["fpts"]),
                               0.225, places=6)
        self.assertAlmostEqual(_spearman(role[left]["fpts"], role[teammate]["fpts"]),
                               -0.075, places=6)
        self.assertAlmostEqual(_spearman(combined[left]["fpts"], combined[teammate]["fpts"]),
                               0.425, places=6)
        # Whole-draw multisets preserved exactly for the shared-opponent pair.
        for key in (left, right):
            np.testing.assert_array_equal(np.sort(baseline[key]), np.sort(same_game[key]["fpts"]))
            np.testing.assert_array_equal(np.sort(baseline[key]), np.sort(combined[key]["fpts"]))
            self.assertEqual(sorted(map(cj._line_key, _fixture_lines(key))),
                             sorted(map(cj._line_key, same_game[key]["lines"])))
        # Aggregate dependence report agrees.
        dependence = _result()["dependence"]
        self.assertGreater(dependence["joint_same_game"]["sameGameOpponents"]["meanSpearman"], 0.2)
        self.assertGreater(dependence["joint_same_game"]["sameGameTeammates"]["meanSpearman"], 0.2)
        self.assertLess(abs(dependence["joint_role_persistence"]["sameGameAll"]["meanSpearman"]), 0.05)
        self.assertLess(abs(dependence["independent"]["sameGameAll"]["meanSpearman"]), 0.05)

    def test_cross_game_role_persistence_ablation(self):
        independent = _coupled("independent")
        same_game = _coupled("joint_same_game")
        role = _coupled("joint_role_persistence")
        combined = _coupled("joint_combined")
        # pA_SF across g1 and g2 (two games, same player, different games).
        left = "2026|g1|pA_SF"
        right = "2026|g2|pA_SF"
        self.assertLess(abs(_spearman(same_game[left]["fpts"], same_game[right]["fpts"])), 0.15)
        self.assertGreater(_spearman(role[left]["fpts"], role[right]["fpts"]), 0.15)
        self.assertGreater(_spearman(combined[left]["fpts"], combined[right]["fpts"]), 0.15)
        # Reproducible pair-level values (default fixture + seed).
        self.assertAlmostEqual(_spearman(independent[left]["fpts"], independent[right]["fpts"]),
                               0.0, places=6)
        self.assertAlmostEqual(_spearman(same_game[left]["fpts"], same_game[right]["fpts"]),
                               0.0875, places=6)
        self.assertAlmostEqual(_spearman(role[left]["fpts"], role[right]["fpts"]),
                               0.275, places=6)
        self.assertAlmostEqual(_spearman(combined[left]["fpts"], combined[right]["fpts"]),
                               0.35, places=6)
        # Three-game player pB_G: g3 vs g4 vs gIn.
        for other in ("2026|g4|pB_G", "2026|gIn|pB_G"):
            self.assertGreater(_spearman(role["2026|g3|pB_G"]["fpts"],
                                         role[other]["fpts"]), 0.15)
            self.assertLess(abs(_spearman(same_game["2026|g3|pB_G"]["fpts"],
                                          same_game[other]["fpts"])), 0.15)
        self.assertAlmostEqual(_spearman(independent["2026|g3|pB_G"]["fpts"],
                                         independent["2026|g4|pB_G"]["fpts"]),
                               -0.016667, places=5)
        self.assertAlmostEqual(_spearman(same_game["2026|g3|pB_G"]["fpts"],
                                         same_game["2026|g4|pB_G"]["fpts"]),
                               -0.05, places=6)
        self.assertAlmostEqual(_spearman(role["2026|g3|pB_G"]["fpts"],
                                         role["2026|g4|pB_G"]["fpts"]),
                               0.2, places=6)
        self.assertAlmostEqual(_spearman(combined["2026|g3|pB_G"]["fpts"],
                                         combined["2026|g4|pB_G"]["fpts"]),
                               0.283333, places=5)
        dependence = _result()["dependence"]
        self.assertGreater(dependence["joint_role_persistence"]["crossGameSamePlayer"]["meanSpearman"], 0.2)
        self.assertGreater(dependence["joint_combined"]["crossGameSamePlayer"]["meanSpearman"], 0.2)
        self.assertGreater(dependence["joint_combined"]["sameGameAll"]["meanSpearman"], 0.2)
        self.assertLess(abs(dependence["joint_same_game"]["crossGameSamePlayer"]["meanSpearman"]), 0.05)
        self.assertLess(abs(dependence["independent"]["crossGameSamePlayer"]["meanSpearman"]), 0.05)

    def test_one_game_week_marginals_and_metrics_identical_across_arms(self):
        result = _result()
        for key, entry in result["playerWeeks"].items():
            if not entry["supported"] or not entry["oneGameWeek"]:
                continue
            arms = entry["arms"]
            reference = arms["independent"]
            for arm in cj.ARMS:
                current = arms[arm]
                self.assertEqual(current["crps"], reference["crps"], (key, arm))
                self.assertEqual(current["crps320"], reference["crps320"], (key, arm))
                for threshold, value in reference["pBeatsByThreshold"].items():
                    self.assertEqual(current["pBeatsByThreshold"][threshold], value,
                                     (key, arm, threshold))
                self.assertEqual(current["pBeatsAtActual"], reference["pBeatsAtActual"])
        # Explicit pA_PG one-game numbers: 160 draws at 17.3 and 160 at 22.95;
        # actual weekly high 22.95.
        p_a_pg = result["playerWeeks"]["pA_PG|9"]
        self.assertEqual(p_a_pg["actualWeeklyHigh"], 22.95)
        for arm in cj.ARMS:
            self.assertEqual(p_a_pg["arms"][arm]["pBeatsByThreshold"]["19.95"], 0.5)
            self.assertEqual(p_a_pg["arms"][arm]["pBeatsByThreshold"]["22.35"], 0.5)
            self.assertEqual(p_a_pg["arms"][arm]["pBeatsAtActual"], 0.0)
        # Multi-game player pA_SF: same-game arm preserves the individual
        # marginals but changes the weekly-high distribution from exact 0.75
        # independent P(max > 17.3); the empirical semantic is still strict.
        p_a_sf = result["playerWeeks"]["pA_SF|9"]
        # Grid thresholds: 19.95 and 22.35 are between the 17.3 low and 31.9
        # high supports; exact independent P(max > 19.95) = 1 - 0.5^2 = 0.75.
        self.assertEqual(p_a_sf["arms"]["independent"]["pBeatsExactByThreshold"]["19.95"], 0.75)
        self.assertEqual(p_a_sf["arms"]["independent"]["pBeatsExactByThreshold"]["22.35"], 0.75)
        self.assertEqual(p_a_sf["arms"]["independent"]["pBeatsExactByThreshold"]["10.6"], 1.0)
        self.assertAlmostEqual(
            p_a_sf["arms"]["independent"]["crps"],
            weekly.crps_max_distribution(
                weekly.max_distribution([
                    {"gameId": "g1", "draws": _fixture_as_issued("2026|g1|pA_SF")},
                    {"gameId": "g2", "draws": _fixture_as_issued("2026|g2|pA_SF")}]),
                31.9), places=9)

    def test_rank_coupling_is_reproducible_and_seed_sensitive(self):
        fixture = _fixture()
        first = cj.couple_player_games(fixture["playerGames"], arm="joint_combined", seed="s1")[0]
        same_again = cj.couple_player_games(fixture["playerGames"], arm="joint_combined", seed="s1")[0]
        other = cj.couple_player_games(fixture["playerGames"], arm="joint_combined", seed="s2")[0]
        key = "2026|g1|pA_SF"
        np.testing.assert_array_equal(first[key]["fpts"], same_again[key]["fpts"])
        self.assertFalse(np.array_equal(first[key]["fpts"], other[key]["fpts"]))
        # Marginals still preserved under a different seed.
        baseline = next(pg for pg in fixture["playerGames"]
                        if pg["playerGameKey"] == key)["fpts"]
        np.testing.assert_array_equal(np.sort(baseline), np.sort(other[key]["fpts"]))


def _fixture_as_issued(key):
    return next(pg["fpts"] for pg in _fixture()["playerGames"]
                if pg["playerGameKey"] == key)


def _fixture_lines(key):
    return next(pg["lines"] for pg in _fixture()["playerGames"]
                if pg["playerGameKey"] == key)


# ---------------------------------------------------------------------------
# 4. Lineup selection: restrictive slot + flex, bench pool, infeasible
# ---------------------------------------------------------------------------
class LineupSelectionTest(unittest.TestCase):
    def test_flex_slot_does_not_steal_a_restrictive_slot_player(self):
        slots = cj.expand_slots([
            {"slotName": "C", "eligiblePositions": ["C"]},
            {"slotName": "PF", "eligiblePositions": ["PF"]},
            {"slotName": "UTIL", "eligiblePositions": ["PG", "SG", "SF", "PF", "C"]},
        ])
        players = [
            {"playerId": "A", "positions": ["C"], "projection": 35.0},
            {"playerId": "B", "positions": ["PF", "C"], "projection": 34.0},
            {"playerId": "D", "positions": ["PF"], "projection": 20.0},
            {"playerId": "E", "positions": ["PG", "SG"], "projection": 33.0},
            {"playerId": "F", "positions": ["SF"], "projection": 5.0},
        ]
        lineup = cj.select_lineup(players, slots)
        self.assertTrue(lineup["feasible"])
        # Optimal roster-wide assignment: C=A(35), PF=B(34), UTIL=E(33) = 102.
        # A greedy most-flexible-first pass puts A at UTIL and reaches only 89.
        self.assertEqual(lineup["assignment"], {"C": "A", "PF": "B", "UTIL": "E"})
        self.assertEqual(lineup["totalProjected"], 102.0)
        self.assertEqual(sorted(lineup["benchPlayers"]), ["D", "F"])

    def test_restrictive_slots_take_precedence_over_util(self):
        slots = cj.expand_slots([
            {"slotName": "C", "eligiblePositions": ["C"]},
            {"slotName": "F", "eligiblePositions": ["SF", "PF"]},
            {"slotName": "UTIL", "eligiblePositions": ["PG", "SG", "SF", "PF", "C"]},
        ])
        players = [
            {"playerId": "c_only", "positions": ["C"], "projection": 20.0},
            {"playerId": "c_pf", "positions": ["PF", "C"], "projection": 18.0},
            {"playerId": "pf_only", "positions": ["PF"], "projection": 25.0},
            {"playerId": "sf_only", "positions": ["SF"], "projection": 22.0},
            {"playerId": "guard", "positions": ["PG", "SG"], "projection": 15.0},
        ]
        lineup = cj.select_lineup(players, slots)
        self.assertTrue(lineup["feasible"])
        # Best legal roster-wide assignment: C=c_only(20), F=pf_only(25),
        # UTIL=sf_only(22) = 67.  Taking c_pf (PF/C) for F and putting pf_only
        # in the flex/UTIL slot only reaches 65; guard cannot fill F or C.
        self.assertEqual(lineup["assignment"],
                         {"C": "c_only", "F": "pf_only", "UTIL": "sf_only"})
        self.assertEqual(lineup["totalProjected"], 67.0)
        self.assertEqual(sorted(lineup["benchPlayers"]), ["c_pf", "guard"])
        for slot_id, player_id in lineup["assignment"].items():
            slot = next(s for s in slots if s["slotId"] == slot_id)
            player = next(p for p in players if p["playerId"] == player_id)
            self.assertTrue(cj._slot_eligible(player, slot))

    def test_infeasible_lineups_fail_explicitly(self):
        slots = cj.expand_slots([
            {"slotName": "C", "eligiblePositions": ["C"]},
            {"slotName": "UTIL", "eligiblePositions": ["PG", "SG", "SF", "PF", "C"]},
        ])
        players = [
            {"playerId": "a", "positions": ["PF"], "projection": 10.0},
            {"playerId": "b", "positions": ["SG"], "projection": 9.0},
            {"playerId": "c", "positions": ["PG"], "projection": 8.0},
        ]
        lineup = cj.select_lineup(players, slots)
        self.assertFalse(lineup["feasible"])
        self.assertIn("C", lineup["infeasibleSlots"])
        only_one = cj.select_lineup(players[:1], slots)
        self.assertFalse(only_one["feasible"])
        self.assertEqual(only_one["reason"], "not_enough_eligible_players")
        empty_slots = cj.expand_slots([
            {"slotName": "U", "eligiblePositions": ["PG", "SG", "SF", "PF", "C"]},
            {"slotName": "U", "eligiblePositions": ["PG", "SG", "SF", "PF", "C"]},
        ])
        self.assertEqual([slot["slotId"] for slot in empty_slots], ["U", "U#1"])


# ---------------------------------------------------------------------------
# 5. Matchups: win/loss/tie distributions, reliability, ties
# ---------------------------------------------------------------------------
class MatchupTest(unittest.TestCase):
    def test_fixture_tie_matchup_and_win_loss_tie_sums(self):
        result = _result()
        tie_matchup = next(m for m in result["matchups"]
                           if m["matchupId"] == "matchup-2")
        expected = _expected()["tieMatchup"]
        self.assertEqual(tie_matchup["realizedOutcome"], "tie")
        self.assertEqual(tie_matchup["realizedTotals"],
                         {"home": expected["homeTotalEveryDraw"],
                          "away": expected["awayTotalEveryDraw"]})
        for arm in cj.ARMS:
            totals = tie_matchup["arms"][arm]
            self.assertEqual(totals["homeWin"], 0.0)
            self.assertEqual(totals["awayWin"], 0.0)
            self.assertEqual(totals["tie"], 1.0)
            self.assertEqual(totals["tieCount"], 320)
            self.assertEqual(totals["homeWinCount"] + totals["awayWinCount"] + totals["tieCount"], 320)
            self.assertTrue(all(value == expected["homeTotalEveryDraw"]
                                for value in totals["home"]))
            self.assertTrue(all(value == expected["awayTotalEveryDraw"]
                                for value in totals["away"]))
            self.assertEqual(totals["meanHome"], expected["homeTotalEveryDraw"])
            self.assertEqual(totals["meanAway"], expected["awayTotalEveryDraw"])
        # Audit matchup: W/L/T sum to 1 for every arm and realized totals are
        # strict (home 193.75 > away 191.55).
        audit = next(m for m in result["matchups"]
                     if m["matchupId"] == "matchup-1")
        self.assertEqual(audit["realizedOutcome"], "home")
        self.assertGreater(audit["realizedTotals"]["home"],
                           audit["realizedTotals"]["away"])
        for arm in cj.ARMS:
            totals = audit["arms"][arm]
            self.assertAlmostEqual(
                totals["homeWin"] + totals["awayWin"] + totals["tie"], 1.0, places=9)
            self.assertEqual(totals["homeWinCount"] + totals["awayWinCount"]
                             + totals["tieCount"], 320)
            self.assertAlmostEqual(totals["homeWin"],
                                   totals["homeWinCount"] / 320.0, places=9)
            self.assertAlmostEqual(totals["tie"], totals["tieCount"] / 320.0, places=9)

    def test_team_totals_match_fixed_settled_plus_selected_weekly_highs(self):
        fixture = _fixture()
        expected = _expected()
        result = _result()
        weights = WEIGHTS
        # Fixed settled score is constant across draws.
        for matchup in result["matchups"]:
            mid = matchup["matchupId"]
            for side in ("home", "away"):
                fixed = expected["settledScores"][mid][side]
                if mid == "matchup-2":
                    self.assertEqual(matchup["sides"][side]["settledScore"], fixed)
        # Independently recompute team totals for every arm from the coupled
        # whole draws, the expected selected players and the verified counted
        # game sets.
        counted = {
            "pA_G": ["g1", "g2"], "pA_SG": ["g1", "g2"], "pA_SF": ["g1", "g2"],
            "pA_B2": ["g2"], "pA_PG": ["g2"], "pA_UTIL": ["g1", "g2"],
            "pA_B1": ["g1", "g2"],
            "pB_PG": ["g1", "g3"], "pB_SG": ["g1", "g3"], "pB_SF": ["g1", "g3"],
            "pB_B1": ["gIn", "g3", "g4"], "pB_UTIL": ["gIn", "g3", "g4"],
            "pB_PF": ["g1", "g3"], "pB_F": ["gIn", "g3", "g4"],
        }
        audit = next(m for m in result["matchups"]
                     if m["matchupId"] == "matchup-1")
        for arm in cj.ARMS:
            arm_draws = (_coupled(arm) if arm != "feasible_team_combined"
                         else _coupled("feasible_team_combined"))
            for side, roster in (("home", "teamA"), ("away", "teamB")):
                fixed = expected["settledScores"]["matchup-1"][side]
                selected = expected["lineupAssignments"]["matchup-1"][side].values()
                total = np.full(cj.DRAW_COUNT, fixed, dtype=float)
                for player_id in selected:
                    high = np.full(cj.DRAW_COUNT, -np.inf)
                    for game_id in counted[player_id]:
                        key = f"2026|{game_id}|{player_id}"
                        high = np.maximum(high, arm_draws[key]["fpts"])
                    total += high
                recorded = np.asarray(audit["arms"][arm][side], dtype=float)
                np.testing.assert_allclose(recorded, np.round(total, 6), atol=2e-6)
        # Tie matchup totals are fixed settled + deterministic open constants.
        tie = next(m for m in result["matchups"] if m["matchupId"] == "matchup-2")
        self.assertEqual(tie["sides"]["home"]["lineup"]["totalProjected"], 107.5)
        self.assertEqual(tie["sides"]["away"]["lineup"]["totalProjected"], 107.5)

    def test_hand_audited_mixed_win_loss_tie_and_reliability(self):
        # matchup-a: home supports {L10:160, L12:160} (9.4/10.1), away constant
        # L10 (9.4): home wins 160, ties 160, away wins 0 for every arm.
        # matchup-b: home constant L10, away {L10:160, L12:160}: away wins 160,
        # ties 160, home wins 0.
        slots = [{"slotName": "UTIL", "eligiblePositions": ["PG", "SG", "SF", "PF", "C"]}]
        cases = build_mini_cases(
            {"rHA": [{"playerId": "hA", "teamId": "nba1", "positions": ["SG"],
                      "games": {"gA": _support((L10, 160), (L12, 160))},
                      "finals": {"gA": L12}}],
             "rAA": [{"playerId": "aA", "teamId": "nba2", "positions": ["SG"],
                      "games": {"gA": _support((L10, 320))},
                      "finals": {"gA": L10}}],
             "rHB": [{"playerId": "hB", "teamId": "nba3", "positions": ["SG"],
                      "games": {"gB": _support((L10, 320))},
                      "finals": {"gB": L10}}],
             "rAB": [{"playerId": "aB", "teamId": "nba4", "positions": ["SG"],
                      "games": {"gB": _support((L10, 160), (L12, 160))},
                      "finals": {"gB": L12}}]},
            [_game("gA", "nba1", "nba2"), _game("gB", "nba3", "nba4")],
            [{"matchupId": "m-a", "homeRosterId": "rHA", "awayRosterId": "rAA"},
             {"matchupId": "m-b", "homeRosterId": "rHB", "awayRosterId": "rAB"}],
            slots=slots)
        mixed_arms = ("independent", "joint_same_game",
                      "joint_role_persistence", "joint_combined")
        result = cj.evaluate_cases(cases, arms=mixed_arms)
        m_a = next(m for m in result["matchups"] if m["matchupId"] == "m-a")
        m_b = next(m for m in result["matchups"] if m["matchupId"] == "m-b")
        self.assertEqual(m_a["realizedOutcome"], "home")
        self.assertEqual(m_b["realizedOutcome"], "away")
        self.assertEqual(m_a["realizedTotals"], {"home": 10.1, "away": 9.4})
        self.assertEqual(m_b["realizedTotals"], {"home": 9.4, "away": 10.1})
        for arm in mixed_arms:
            a = m_a["arms"][arm]
            b = m_b["arms"][arm]
            self.assertEqual((a["homeWinCount"], a["awayWinCount"], a["tieCount"]),
                             (160, 0, 160), arm)
            self.assertEqual((b["homeWinCount"], b["awayWinCount"], b["tieCount"]),
                             (0, 160, 160), arm)
            self.assertEqual((a["homeWin"], a["awayWin"], a["tie"]), (0.5, 0.0, 0.5))
            self.assertEqual((b["homeWin"], b["awayWin"], b["tie"]), (0.0, 0.5, 0.5))
            # Reliability: home win Brier = (0.5-1)^2 and (0-0)^2 -> 0.125;
            # away win Brier = (0-0)^2 and (0.5-1)^2 -> 0.125; tie Brier =
            # (0.5-0)^2 for both matchups -> 0.25.
            metrics = result["matchupMetrics"][arm]
            self.assertEqual(metrics["n"], 2)
            self.assertAlmostEqual(metrics["homeWinBrier"], 0.125, places=9)
            self.assertAlmostEqual(metrics["awayWinBrier"], 0.125, places=9)
            self.assertAlmostEqual(metrics["tieBrier"], 0.25, places=9)
            self.assertAlmostEqual(metrics["meanPredictedHomeWin"], 0.25, places=9)
            self.assertAlmostEqual(metrics["realizedHomeWinRate"], 0.5, places=9)
            self.assertAlmostEqual(metrics["meanPredictedTie"], 0.5, places=9)
            self.assertAlmostEqual(metrics["realizedTieRate"], 0.0, places=9)
            # winReliability bins: predicted 0.0 bin (m-b) realized 0.0;
            # predicted 0.5 bin (m-a) realized 1.0.
            bins = {row["bin"]: row for row in metrics["winReliability"]}
            self.assertEqual(bins["[0.0,0.2)"]["n"], 1)
            self.assertEqual(bins["[0.0,0.2)"]["realizedRate"], 0.0)
            self.assertEqual(bins["[0.4,0.6)"]["n"], 1)
            self.assertEqual(bins["[0.4,0.6)"]["realizedRate"], 1.0)
            self.assertEqual(bins["[0.4,0.6)"]["absGap"], 0.5)
            tie_bins = {row["bin"]: row for row in metrics["tieReliability"]}
            self.assertEqual(tie_bins["[0.4,0.6)"]["meanPredicted"], 0.5)
            self.assertEqual(tie_bins["[0.4,0.6)"]["realizedRate"], 0.0)


# ---------------------------------------------------------------------------
# 6. Strict beat probabilities, ties that do not beat, decisions
# ---------------------------------------------------------------------------
class StrictBeatTest(unittest.TestCase):
    def test_strict_rule_ties_never_beat_on_hand_arrays(self):
        # FPTS > scoreToBeat: draws equal to the score never beat.
        draws = np.asarray([20.0, 20.0, 30.0])
        self.assertEqual(float(np.mean(draws > 20.0)), 1.0 / 3.0)
        self.assertEqual(weekly.strict_beat_probability(
            [{"gameId": "g", "draws": draws}], 20.0), 1.0 / 3.0)
        self.assertEqual(weekly.strict_beat_probability(
            [{"gameId": "g", "draws": draws}], 30.0), 0.0)
        # Two independent games: 1 - (2/3)^2 = 5/9.
        five_ninths = 1.0 - (2.0 / 3.0) ** 2
        self.assertAlmostEqual(weekly.strict_beat_probability(
            [{"gameId": "a", "draws": draws}, {"gameId": "b", "draws": draws}], 20.0),
            five_ninths, places=12)
        # A tie does not beat: actual == scoreToBeat -> realized beat False.
        actual = 20.0
        score_to_beat = 20.0
        self.assertFalse(actual > score_to_beat)

    def test_fixture_decisions_strict_beats_ties_and_schedule_correction(self):
        result = _result()
        expected = _expected()["decisions"]
        decisions = {entry["decisionId"]: entry for entry in result["decisions"]}
        self.assertEqual(set(decisions), set(expected))
        for decision_id, exp in expected.items():
            entry = decisions[decision_id]
            self.assertTrue(entry["supported"], decision_id)
            self.assertAlmostEqual(entry["scoreToBeat"], exp["scoreToBeat"], places=9)
            self.assertEqual(entry["selectedGameIds"], exp["selectedGameIds"], decision_id)
            self.assertAlmostEqual(entry["actualWeeklyHigh"], exp["actualWeeklyHigh"],
                                   places=9)
            self.assertEqual(entry["realizedBeat"], exp["realizedBeat"], decision_id)
            self.assertEqual(entry["tieAtScoreToBeat"], exp["tieAtScoreToBeat"],
                             decision_id)
            independent = entry["arms"]["independent"]
            self.assertAlmostEqual(independent["pBeatsExact"],
                                   exp["pBeatsIndependentExact"], places=9)
            # Independent exact and empirical strict beat agree in expectation;
            # for single-game/constant cases they are identical.
            if len(entry["selectedGameIds"]) == 1:
                self.assertEqual(independent["pBeats"], independent["pBeatsExact"])
        # dA-SF-low: P(max of two L18/L32 games > 17.3) = 1 - 0.5^2 = 0.75.
        self.assertEqual(decisions["dA-SF-low"]["arms"]["independent"]["pBeatsExact"], 0.75)
        # dA-SF-tie: ties at 31.9 never beat -> 0 for every arm and the
        # realized weekly high (31.9) is a tie, not a beat.
        tie = decisions["dA-SF-tie"]
        self.assertTrue(tie["tieAtScoreToBeat"])
        self.assertFalse(tie["realizedBeat"])
        for arm in cj.ARMS:
            self.assertEqual(tie["arms"][arm]["pBeats"], 0.0, arm)
        self.assertEqual(tie["arms"]["independent"]["pBeatsExact"], 0.0)
        # dA-PG-onegame: single game {17.3:160, 22.95:160}; strict beat at
        # 17.3 is exactly 0.5 (ties at 17.3 do not beat) for every arm.
        one = decisions["dA-PG-onegame"]
        self.assertEqual(one["selectedGameIds"], ["g2"])
        for arm in cj.ARMS:
            self.assertEqual(one["arms"][arm]["pBeats"], 0.5, arm)
            self.assertEqual(one["arms"][arm]["pBeatsExact"], 0.5, arm)
        self.assertTrue(one["realizedBeat"])
        # dB-PF-schedule: requested g1,g3,gCorr; verified game set excludes
        # the schedule-corrected gCorr, so exactly 2 games -> 0.75 (3 games
        # would give 0.875 with 160/160 supports).
        corrected = decisions["dB-PF-schedule"]
        self.assertEqual(corrected["selectedGameIds"], ["g1", "g3"])
        self.assertEqual(corrected["excludedGameIds"],
                         [{"gameId": "gCorr", "reason": "schedule_correction_out"}])
        self.assertEqual(corrected["arms"]["independent"]["pBeatsExact"], 0.75)
        self.assertNotEqual(corrected["arms"]["independent"]["pBeatsExact"], 0.875)
        # dC-SG-tie: constant 22.95 draws equal scoreToBeat 22.95 -> never beat.
        constant_tie = decisions["dC-SG-tie"]
        self.assertTrue(constant_tie["tieAtScoreToBeat"])
        self.assertFalse(constant_tie["realizedBeat"])
        for arm in cj.ARMS:
            self.assertEqual(constant_tie["arms"][arm]["pBeats"], 0.0, arm)
        # dC-PF-low: constant 14.85 draws strictly above 14.84 -> beat.
        self.assertEqual(decisions["dC-PF-low"]["arms"]["independent"]["pBeatsExact"], 1.0)
        self.assertTrue(decisions["dC-PF-low"]["realizedBeat"])

    def test_weekly_high_brier_uses_strict_threshold_rule(self):
        result = _result()
        for arm in cj.ARMS:
            metrics = result["weeklyHighMetrics"][arm]["all"]
            # Every supported player-week has a strict beat probability and a
            # realized strict beat (actual > threshold) defining the Brier.
            self.assertGreater(metrics["n"], 0)
            for threshold in pc.THRESHOLDS:
                key = str(float(threshold))
                self.assertIn(key, metrics["brierByThreshold"])
        # Hand audit for the deterministic tie player pC_SG: constant 22.95,
        # actual 22.95: at 22.35 the strict beat is 1 and the Brier is 0; at
        # 10.6/16.5/19.95 it is 1/0; at 22.35 actual > threshold.
        p_c_sg = result["playerWeeks"]["pC_SG|9"]
        for arm in cj.ARMS:
            arm_entry = p_c_sg["arms"][arm]
            self.assertEqual(arm_entry["pBeatsByThreshold"]["22.35"], 1.0)
            self.assertEqual(arm_entry["brierByThreshold"]["22.35"], 0.0)
            self.assertEqual(arm_entry["pBeatsAtActual"], 0.0)
        # pA_PG actual 22.95: at 19.95 and 22.35 the draws beat with 0.5
        # (17.3 loses, 22.95 wins) while the actual beats both, so the strict
        # Brier is (0.5-1)^2 = 0.25; at 16.5 every draw beats -> Brier 0.
        p_a_pg = result["playerWeeks"]["pA_PG|9"]
        for arm in cj.ARMS:
            self.assertEqual(p_a_pg["arms"][arm]["pBeatsByThreshold"]["22.35"], 0.5)
            self.assertEqual(p_a_pg["arms"][arm]["pBeatsByThreshold"]["19.95"], 0.5)
            self.assertEqual(p_a_pg["arms"][arm]["brierByThreshold"]["19.95"], 0.25)
            self.assertEqual(p_a_pg["arms"][arm]["pBeatsByThreshold"]["16.5"], 1.0)
            self.assertEqual(p_a_pg["arms"][arm]["brierByThreshold"]["16.5"], 0.0)


# ---------------------------------------------------------------------------
# 7. Verified game sets: settled slot, pending/DNP/unverified, as-issued
# ---------------------------------------------------------------------------
class GameSetSupportTest(unittest.TestCase):
    def _base(self):
        return build_mini_cases(
            {"teamA": [
                {"playerId": "pS", "teamId": "nba1", "positions": ["PG"],
                 "games": {"g1": _support((L18, 320))}, "finals": {"g1": L18}},
                {"playerId": "h1", "teamId": "nba1", "positions": ["SG"],
                 "games": {"g1": _support((L10, 160), (L12, 160))},
                 "finals": {"g1": L12}},
                {"playerId": "h2", "teamId": "nba1", "positions": ["SF"],
                 "games": {"g1": _support((L10, 320))}, "finals": {"g1": L10}}],
             "teamB": [
                {"playerId": "aS", "teamId": "nba2", "positions": ["PG"],
                 "games": {"g1": _support((L18, 320))}, "finals": {"g1": L18}},
                {"playerId": "a1", "teamId": "nba2", "positions": ["SG"],
                 "games": {"g1": _support((L10, 320))}, "finals": {"g1": L10}},
                {"playerId": "a2", "teamId": "nba2", "positions": ["SF"],
                 "games": {"g1": _support((L10, 320))}, "finals": {"g1": L10}}]},
            [_game("g1", "nba1", "nba2")],
            [{"matchupId": "m", "homeRosterId": "teamA", "awayRosterId": "teamB"}],
            slots=[{"slotName": "PG", "eligiblePositions": ["PG"]},
                   {"slotName": "UTIL", "eligiblePositions": ["PG", "SG", "SF", "PF", "C"]}],
            settled={"m": {"home": [{"slotName": "PG", "playerId": "pS",
                                     "gameId": "g1"}],
                           "away": [{"slotName": "PG", "playerId": "aS",
                                     "gameId": "g1"}]}})

    def test_fixed_settled_slot_is_constant_and_removed_from_pool(self):
        cases = self._base()
        result = cj.evaluate_cases(cases, arms=("independent", "joint_combined"))
        matchup = result["matchups"][0]
        self.assertTrue(matchup["supported"])
        self.assertEqual(matchup["sides"]["home"]["settledScore"], 17.3)
        self.assertEqual(matchup["sides"]["away"]["settledScore"], 17.3)
        self.assertEqual(matchup["sides"]["home"]["openSlots"], ["UTIL"])
        self.assertNotIn("pS", matchup["sides"]["home"]["lineup"]["assignment"].values())
        self.assertNotIn("aS", matchup["sides"]["away"]["lineup"]["assignment"].values())
        # Each side's total = fixed 17.3 + selected SG player's single-game draws.
        for arm in ("independent", "joint_combined"):
            totals = matchup["arms"][arm]
            home = np.asarray(totals["home"])
            # Home selects h1 (L10 160 draws at 9.4 / L12 160 draws at 10.1):
            # 160 draws at 26.7 and 160 at 27.4, order irrelevant to the set.
            self.assertEqual(sorted(set(home.tolist())), [26.7, 27.4])
            self.assertEqual(int(np.sum(home == 26.7)), 160)
            self.assertEqual(int(np.sum(home == 27.4)), 160)
            away = np.asarray(totals["away"])
            self.assertTrue(all(value == 26.7 for value in away))  # 17.3 + 9.4
        # Realized home total = 17.3 + actual weekly high 10.1; away = 17.3 + 9.4.
        self.assertEqual(matchup["realizedTotals"], {"home": 27.4, "away": 26.7})
        self.assertEqual(matchup["realizedOutcome"], "home")

    def test_settled_score_mismatch_and_pending_make_team_unsupported(self):
        cases = self._base()
        cases["matchups"][0]["settledSlots"]["home"][0]["settledScore"] = 18.0
        result = cj.evaluate_cases(cases, arms=("independent",))
        matchup = result["matchups"][0]
        self.assertFalse(matchup["supported"])
        self.assertIn("home:settled_score_mismatch", matchup["unsupportedReasons"])
        self.assertEqual(result["counts"]["supportedMatchups"], 0)
        # Pending settled final -> settled_score_pending.
        cases = self._base()
        cases["finals"] = [item for item in cases["finals"]
                           if not item["playerGameKey"].endswith("|g1|pS")]
        result = cj.evaluate_cases(cases, arms=("independent",))
        self.assertIn("home:settled_score_pending",
                      result["matchups"][0]["unsupportedReasons"])

    def test_pending_final_and_verified_dnp_are_not_zero_scores(self):
        cases = self._base()
        # Remove the final for selected home player h1 -> pending, unsupported,
        # and the open UTIL slot cannot be filled from the remaining matched
        # players? h2 is eligible (SF -> UTIL), so the matchup stays supported
        # but h1 is unsupported with reason pending_final.
        cases["finals"] = [item for item in cases["finals"]
                           if not item["playerGameKey"].endswith("|g1|h1")]
        result = cj.evaluate_cases(cases, arms=("independent",))
        h1 = result["playerWeeks"]["h1|9"]
        self.assertFalse(h1["supported"])
        self.assertEqual(h1["reason"], "pending_final")
        self.assertEqual(h1["excludedGames"], [])
        self.assertTrue(result["matchups"][0]["supported"])
        self.assertIn("h1", result["unsupported"]["playerWeeks"][0]["playerId"])
        # Verified DNP: not a zero score; excluded nonappearance, and a player
        # with only a DNP game is unsupported.
        cases = self._base()
        for final in cases["finals"]:
            if final["playerGameKey"].endswith("|g1|h2"):
                final.clear()
                final.update({"playerGameKey": "2026|g1|h2",
                              "outcomeState": "verified_dnp",
                              "finalRevision": "rev-test"})
        result = cj.evaluate_cases(cases, arms=("independent",))
        h2 = result["playerWeeks"]["h2|9"]
        self.assertFalse(h2["supported"])
        self.assertEqual(h2["reason"], "all_verified_dnp")
        self.assertIn({"playerGameKey": "2026|g1|h2", "reason": "verified_dnp_nonappearance"},
                      h2["excludedGames"])
        # h1 still selected in UTIL; h2 not in the pool.
        pool_ids = [entry["playerId"]
                    for entry in result["matchups"][0]["sides"]["home"]["infeasiblePlayers"]]
        self.assertIn("h2", pool_ids)

    def test_unverified_schedule_and_empty_pool_are_explicit(self):
        cases = self._base()
        # Remove h1 and h2 finals? Instead add an unverified game to the
        # schedule and give h2 only that game; h2 becomes ineligible.
        cases["schedule"]["games"].append(_game("gUnv", "nba1", "nba2", verified=False))
        h2 = next(pg for pg in cases["playerGames"] if pg["playerId"] == "h2")
        h2["gameId"] = "gUnv"
        h2["playerGameKey"] = "2026|gUnv|h2"
        for final in cases["finals"]:
            if final["playerGameKey"] == "2026|g1|h2":
                final["playerGameKey"] = "2026|gUnv|h2"
        result = cj.evaluate_cases(cases, arms=("independent",))
        entry = result["playerWeeks"]["h2|9"]
        self.assertFalse(entry["supported"])
        self.assertEqual(entry["reason"], "no_verified_counted_game")
        self.assertEqual(entry["excludedGames"][0]["reason"], "schedule_unverified")
        # Remove every remaining eligible home player -> infeasible lineup.
        cases = self._base()
        cases["finals"] = [item for item in cases["finals"]
                           if not item["playerGameKey"].endswith(("|g1|pS", "|g1|h1", "|g1|h2"))]
        result = cj.evaluate_cases(cases, arms=("independent",))
        matchup = result["matchups"][0]
        self.assertFalse(matchup["supported"])
        self.assertIn("home:lineup_infeasible", matchup["unsupportedReasons"])
        self.assertEqual(result["matchups"][0]["sides"]["home"]["lineup"]["infeasibleSlots"],
                         ["UTIL"])


# ---------------------------------------------------------------------------
# 8. II.5 feasible-team combined arm: real layout parser, coverage, fallback
# ---------------------------------------------------------------------------
class FeasibleTeamArmTest(unittest.TestCase):
    def test_real_rotation_fixture_available_and_parsed(self):
        rotation_dir = cj.ROTATION_FIXTURE_DIR
        manifest_path = rotation_dir / "manifest.json"
        if not manifest_path.exists():
            self.skipTest("real II.5 rotation fixture not present")
        manifest = json.loads(manifest_path.read_text())
        expected = json.loads((rotation_dir / "expected.json").read_text())
        package = cj.load_rotation_package()
        self.assertEqual(package["source"], "real_rotation_fixture")
        self.assertEqual(package["fixtureId"], "prospective-2027-rotation-fixture-2")
        self.assertEqual(package["manifestSha256"], cj.sha256_file(manifest_path))
        self.assertEqual(package["manifestSha256"], expected["manifestSha256"])
        self.assertEqual(set(package["playerGames"]),
                         set(manifest["playerGameKeys"]))
        self.assertGreater(len(package["playerGames"]), 0)
        # Real-game team-games carry coherent box lines; a bounded sample is
        # exactly rescored under primary weights (fixture fpts rounded to 6dp).
        sample_key = next(key for key, entry in package["playerGames"].items()
                          if entry["completeLines"] and entry["fpts"].max() > 0)
        entry = package["playerGames"][sample_key]
        self.assertEqual(len(entry["lines"]), cj.DRAW_COUNT)
        for draw_index in (0, 17, 200, 319):
            line = entry["lines"][draw_index]
            counts = {field: int(line[field]) for field in cj.COUNT_FIELDS}
            exact = cj.score_counts_exact(counts, float(line["min"]), WEIGHTS)
            self.assertAlmostEqual(float(entry["fpts"][draw_index]), exact,
                                   places=5)
        # Real-game keys are season|gameId|playerId and include the two real
        # 2025-12-02 games the II.5 fixture is built from.
        self.assertTrue(any(key.startswith("2025|0022500318|")
                            for key in package["playerGames"]))
        self.assertTrue(any(key.startswith("2025|0022500320|")
                            for key in package["playerGames"]))

    def test_rotation_parser_reads_real_layout_with_box_lines(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            fpts = [9.4] * cj.DRAW_COUNT
            minutes = [28.0] * cj.DRAW_COUNT
            team_game = {
                "teamGameId": "2026|g1|nba1", "season": "2026",
                "gameId": "g1", "team": "nba1", "opponent": "nba2",
                "targetDate": "2026-12-16", "drawCount": cj.DRAW_COUNT,
                "players": [{
                    "playerId": "p1", "playerGameKey": "2026|g1|p1",
                    "minutes": minutes, "fpts": fpts,
                    "asIssuedMedianMinutes": 28.0, "asIssuedMedianFpts": 9.4,
                    "eligible": True, "status": "active"}],
            }
            (root / "team-games.json").write_text(json.dumps(
                {"fixtureVersion": "rotation-fixture-1", "fixtureId": "test-rot",
                 "drawCount": cj.DRAW_COUNT, "teamGames": [team_game]}))
            with open(root / "draws.jsonl", "w") as handle:
                for draw_index in range(cj.DRAW_COUNT):
                    handle.write(json.dumps({
                        "teamDrawId": f"2026|g1|nba1|d{draw_index:03d}",
                        "gameDrawId": f"2026|g1|d{draw_index:03d}",
                        "teamGameId": "2026|g1|nba1", "gameId": "g1",
                        "team": "nba1", "drawIndex": draw_index,
                        "players": [{"playerId": "p1", "minutes": 28.0,
                                     "fpts": 9.4,
                                     "boxLine": {**_counts(L10), "min": 28.0}}],
                    }) + "\n")
            (root / "manifest.json").write_text(json.dumps({
                "fixtureVersion": "rotation-fixture-1",
                "fixtureId": "test-rot", "drawCount": cj.DRAW_COUNT,
                "teamGameIds": ["2026|g1|nba1"],
                "playerGameKeys": ["2026|g1|p1"], "files": {}}))
            package = cj.load_rotation_package(root)
            self.assertEqual(package["source"], "real_rotation_fixture")
            self.assertEqual(package["fixtureId"], "test-rot")
            entry = package["playerGames"]["2026|g1|p1"]
            self.assertTrue(entry["completeLines"])
            self.assertEqual(len(entry["lines"]), cj.DRAW_COUNT)
            self.assertEqual(cj._line_key(entry["lines"][0]), cj._line_key(L10))
            self.assertEqual(float(entry["fpts"][0]), 9.4)

    def test_feasible_arm_uses_rotation_marginals_and_preserves_them(self):
        cases = build_mini_cases(
            {"teamA": [{"playerId": "p1", "teamId": "nba1", "positions": ["SG"],
                        "games": {"g1": _support((L10, 160), (L12, 160))},
                        "finals": {"g1": L12}}],
             "teamB": [{"playerId": "p2", "teamId": "nba2", "positions": ["SG"],
                        "games": {"g1": _support((L10, 320))},
                        "finals": {"g1": L10}}]},
            [_game("g1", "nba1", "nba2")],
            [{"matchupId": "m", "homeRosterId": "teamA", "awayRosterId": "teamB"}])
        # Alternative feasible-team marginal draws from a fake real rotation
        # fixture: p1 gets 240 draws at 9.4 / 80 at 10.1 (instead of 160/160);
        # p2 stays constant 9.4.  Box lines authenticate exact rescoring.
        p1_fpts = np.asarray([9.4] * 240 + [10.1] * 80)
        p1_minutes = np.full(cj.DRAW_COUNT, 28.0)
        p2_fpts = np.full(cj.DRAW_COUNT, 9.4)
        p2_minutes = np.full(cj.DRAW_COUNT, 28.0)
        rotation = {
            "source": "real_rotation_fixture",
            "fixtureId": "fake-real-rotation",
            "fixtureVersion": "rotation-fixture-1",
            "manifestSha256": "0" * 64,
            "drawCount": cj.DRAW_COUNT,
            "playerGames": {
                "2026|g1|p1": {"fpts": p1_fpts, "minutes": p1_minutes,
                               "lines": None, "completeLines": False},
                "2026|g1|p2": {"fpts": p2_fpts, "minutes": p2_minutes,
                               "lines": None, "completeLines": False},
            },
        }
        result = cj.evaluate_cases(cases, arms=("independent", "joint_combined",
                                                "feasible_team_combined"),
                                   rotation=rotation, thresholds=(9.5, 10.6))
        rotation_info = result["rotation"]
        self.assertEqual(rotation_info["source"], "real_rotation_fixture")
        self.assertEqual(rotation_info["fixtureId"], "fake-real-rotation")
        self.assertEqual(rotation_info["realCoveredPlayerGames"], 2)
        self.assertEqual(rotation_info["stubFallbackPlayerGames"], 0)
        # Feasible team total distribution uses the 240/80 marginal: fixed 0 +
        # p1 draws -> 240 at 9.4, 80 at 10.1, not the as-issued 160/160.
        matchup = result["matchups"][0]
        feasible = matchup["arms"]["feasible_team_combined"]
        self.assertEqual(feasible["homeWinCount"], 80)   # 10.1 > 9.4
        self.assertEqual(feasible["tieCount"], 240)      # 9.4 == 9.4
        self.assertEqual(feasible["awayWinCount"], 0)
        independent = matchup["arms"]["independent"]
        self.assertEqual(independent["homeWinCount"], 160)
        self.assertEqual(independent["tieCount"], 160)
        # Feasible arm marginals are preserved relative to the rotation
        # baseline, and it is labelled with the rotation source.
        report = result["marginals"]["feasible_team_combined"]
        self.assertTrue(report["marginalsPreserved"])
        self.assertEqual(report["baselineSource"], "real_rotation_fixture")
        self.assertEqual(report["playerGamesChecked"], 2)
        # Weekly-high strict beat probabilities for p1 reflect the rotation
        # marginal: at 9.5 the feasible draws beat with 80/320=0.25 while the
        # as-issued draws beat with 160/320=0.5; at 10.6 neither beats.
        p1 = result["playerWeeks"]["p1|9"]
        self.assertEqual(p1["arms"]["feasible_team_combined"]["pBeatsByThreshold"]["9.5"],
                         0.25)
        self.assertEqual(p1["arms"]["independent"]["pBeatsByThreshold"]["9.5"], 0.5)
        self.assertEqual(p1["arms"]["feasible_team_combined"]["pBeatsByThreshold"]["10.6"],
                         0.0)

    def test_feasible_arm_partial_rotation_coverage(self):
        # Fixture mode: uncovered player-games fall back to the identity stub
        # and are reported as fallback.
        cases = build_mini_cases(
            {"teamA": [{"playerId": "p1", "teamId": "nba1", "positions": ["SG"],
                        "games": {"g1": _support((L10, 160), (L12, 160))},
                        "finals": {"g1": L12}}],
             "teamB": [{"playerId": "p2", "teamId": "nba2", "positions": ["SG"],
                        "games": {"g1": _support((L10, 320))},
                        "finals": {"g1": L10}}]},
            [_game("g1", "nba1", "nba2")],
            [{"matchupId": "m", "homeRosterId": "teamA", "awayRosterId": "teamB"}])
        rotation = {
            "source": "real_rotation_fixture", "fixtureId": "partial",
            "fixtureVersion": "rotation-fixture-1", "manifestSha256": "1" * 64,
            "drawCount": cj.DRAW_COUNT,
            "playerGames": {
                "2026|g1|p1": {"fpts": np.full(cj.DRAW_COUNT, 10.1),
                               "minutes": np.full(cj.DRAW_COUNT, 28.0),
                               "lines": None, "completeLines": False},
            },
        }
        # The weekly stub only covers fixture playerGameKeys ("2026|g1|p1" is
        # not in the checked-in stub), so p2 stays missing unless patched.
        result = cj.evaluate_cases(cases, arms=("feasible_team_combined",),
                                   rotation=rotation)
        # Fixture mode: p1 real, p2 missing -> arm unavailable for the matchup.
        availability = result["matchups"][0]["armAvailability"]["feasible_team_combined"]
        self.assertFalse(availability["available"])
        self.assertEqual(availability["reason"], "rotation_fixture_coverage")
        self.assertEqual(availability["missingPlayerGames"], ["2026|g1|p2"])
        self.assertEqual(result["matchupMetrics"]["feasible_team_combined"]["n"], 0)

        # Diagnostic mode: same coverage gap -> explicitly unsupported arm,
        # never silently filled from the stub.
        cases["evidenceRole"] = "diagnostic"
        result = cj.evaluate_cases(cases, arms=("feasible_team_combined",),
                                   rotation=rotation)
        availability = result["matchups"][0]["armAvailability"]["feasible_team_combined"]
        self.assertFalse(availability["available"])
        self.assertEqual(result["matchupMetrics"]["feasible_team_combined"]["n"], 0)
        self.assertEqual(result["rotation"]["realCoveredPlayerGames"], 1)


if __name__ == "__main__":
    unittest.main()
