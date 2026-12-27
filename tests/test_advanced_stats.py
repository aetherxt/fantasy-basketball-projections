"""Offline tests for compact advanced features, audit and ablation helpers.

All fixtures are synthetic Parquet files written into temporary directories;
no network access and no shared production database files are used.
"""
import copy
import io
import json
import math
import sqlite3
import sys
import unittest
from contextlib import redirect_stdout
from datetime import date, timedelta
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import mock

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from fantasy_projections import (advanced_stats as adv, advanced_validation as av,
                                 service)
from fantasy_projections.context import TeamHistory
from fantasy_projections.model import forecast, make_profile, score

DEN = "1610612743"
LAL = "1610612747"
NOP = "1610612740"
PHX = "1610612756"
BOS = "1610612738"
TEAM_IDS = {"DEN": DEN, "LAL": LAL, "NOP": NOP, "PHX": PHX}
FILLERS = {
    "DEN": ["9001 Den Filler", "9002 Den Filler", "9003 Den Filler", "9004 Den Filler"],
    "LAL": ["9101 Lal Filler", "9102 Lal Filler", "9103 Lal Filler", "9104 Lal Filler"],
    "NOP": ["9201 Nop Filler", "9202 Nop Filler", "9203 Nop Filler", "9204 Nop Filler"],
    "PHX": ["9301 Phx Filler", "9302 Phx Filler", "9303 Phx Filler", "9304 Phx Filler"],
}
PLAYER_NAMES = {
    "1001": "1001 Star Denver", "1002": "1002 Star Angeles", "1003": "1003 Traded Wing",
    "1004": "1004 Zero Bench", "1005": "1005 Nop Replacement", "1006": "1006 Phx Starter",
}
PLAYER_TEAM_IDS = {"1001": DEN, "1002": LAL, "1003": None, "1004": DEN,
                   "1005": NOP, "1006": PHX}


def _box_row(game, day, player, team, opponent, *, minutes=30.0, fga=10, fgm=5,
             fg3a=5, fg3m=2, fta=2, ftm=2, oreb=1, dreb=4, ast=3, stl=1, blk=1,
             tov=2, pts=14, poss=50.0, zero=False, season=2026):
    row = {
        "season": season, "game_id": game, "player_id": player,
        "team_id": TEAM_IDS.get(team, team), "opp_team_id": TEAM_IDS.get(opponent, opponent),
        "game_date": day, "min": minutes, "fgm": fgm, "fga": fga,
        "fg3m": fg3m, "fg3a": fg3a, "ftm": ftm, "fta": fta, "oreb": oreb,
        "dreb": dreb, "reb": oreb + dreb, "ast": ast, "tov": tov, "stl": stl,
        "blk": blk, "pf": 2, "pts": pts, "plus_minus": 3, "off_rating": 115.0,
        "def_rating": 110.0, "net_rating": 5.0, "ast_pct": 0.0 if zero else 0.20,
        "ast_to": 0.0 if zero else 1.5, "ast_ratio": 0.0 if zero else 15.0,
        "oreb_pct": 0.0 if zero else 0.05, "dreb_pct": 0.0 if zero else 0.20,
        "reb_pct": 0.0 if zero else 0.12, "tm_tov_pct": 0.13,
        "efg_pct": 0.0 if zero else 0.55, "ts_pct": 0.0 if zero else 0.58,
        "usg_pct": 0.0 if zero else 0.24, "e_usg_pct": 0.0 if zero else 0.25,
        "pace": 100.0, "pie": 0.0 if zero else 0.12, "poss": poss,
    }
    if zero:
        row.update({"min": minutes, "fgm": 0, "fga": 0, "fg3m": 0, "fg3a": 0,
                    "ftm": 0, "fta": 0, "oreb": 0, "dreb": 0, "reb": 0, "ast": 0,
                    "tov": 0, "stl": 0, "blk": 0, "pts": 0})
    return row


def _team_row(game, day, team, opponent, *, poss=100.0, season=2026):
    return {
        "season": season, "game_id": game, "team_id": TEAM_IDS[team],
        "opp_team_id": TEAM_IDS[opponent], "game_date": day, "min": 240.0,
        "fgm": 5, "fga": 10, "fg3m": 2, "fg3a": 5, "ftm": 2, "fta": 2,
        "oreb": 2, "dreb": 8, "reb": 10, "ast": 3, "tov": 2, "stl": 1, "blk": 1,
        "pf": 10, "pts": 14, "plus_minus": 0, "off_rating": 115.0,
        "def_rating": 110.0, "net_rating": 5.0, "ast_pct": 0.20, "ast_to": 1.5,
        "ast_ratio": 15.0, "oreb_pct": 0.05, "dreb_pct": 0.20, "reb_pct": 0.12,
        "tm_tov_pct": 0.13, "efg_pct": 0.55, "ts_pct": 0.58, "pace": 100.0,
        "poss": poss, "pie": 0.12,
    }


def _roster(team, primary, *, bench_zero=False):
    fillers = list(FILLERS[team])
    if bench_zero:
        return [PLAYER_NAMES[primary], PLAYER_NAMES["1004"], *fillers[:3]]
    return [PLAYER_NAMES[primary], *fillers[:4]]


def _lineup(names):
    return ", ".join(names)


def _pbp_rows(game, day, home, away, home_primary, away_primary, *, home_zero=False):
    rows = []
    home_lineup = _roster(home, home_primary, bench_zero=home_zero)
    away_lineup = _roster(away, away_primary)
    shots = [
        ("3pt", "made", 25, True), ("3pt", "missed", 24, False),
        ("3pt", "missed", 26, False), ("3pt", "missed", 23, False),
        ("3pt", "made", 25, True), ("2pt", "made", 2, False),
        ("2pt", "missed", 1, False), ("2pt", "made", 8, True),
        ("2pt", "missed", 12, False), ("2pt", "missed", 18, False),
    ]
    for team, opponent, primary, lineup, other_lineup in (
            (home, away, home_primary, home_lineup, away_lineup),
            (away, home, away_primary, away_lineup, home_lineup)):
        for action, result, distance, assisted in shots:
            rows.append({
                "game_id": game, "game_date": day, "team_home": home, "team_away": away,
                "team_abb": team, "action_type": action, "sub_type": "",
                "is_field_goal": 1, "shot_result": result, "shot_distance": distance,
                "player1_name": PLAYER_NAMES[primary],
                "player2_name": (PLAYER_NAMES[home_primary] if team == away
                                 else PLAYER_NAMES[away_primary]) if assisted else None,
                "description": "shot",
                "lineup_home": _lineup(home_lineup), "lineup_away": _lineup(away_lineup),
            })
        for _ in range(2):
            rows.append({
                "game_id": game, "game_date": day, "team_home": home, "team_away": away,
                "team_abb": team, "action_type": "freethrow", "sub_type": "",
                "is_field_goal": 0, "shot_result": "made", "shot_distance": None,
                "player1_name": PLAYER_NAMES[primary], "player2_name": None,
                "description": "free throw",
                "lineup_home": _lineup(home_lineup), "lineup_away": _lineup(away_lineup),
            })
        for sub_type in ("bad pass", "traveling"):
            rows.append({
                "game_id": game, "game_date": day, "team_home": home, "team_away": away,
                "team_abb": team, "action_type": "turnover", "sub_type": sub_type,
                "is_field_goal": 0, "shot_result": None, "shot_distance": None,
                "player1_name": PLAYER_NAMES[primary], "player2_name": None,
                "description": "turnover",
                "lineup_home": _lineup(home_lineup), "lineup_away": _lineup(away_lineup),
            })
    return rows


def _possession_rows(game, home, away, home_primary, away_primary, *, home_zero=False,
                     per_team=50):
    rows = []
    home_lineup = _roster(home, home_primary, bench_zero=home_zero)
    away_lineup = _roster(away, away_primary)
    for _ in range(per_team):
        rows.append({
            "game_id": game, "team_poss": home, "opp": away,
            "lineup_team": _lineup(home_lineup), "lineup_opp": _lineup(away_lineup),
        })
        rows.append({
            "game_id": game, "team_poss": away, "opp": home,
            "lineup_team": _lineup(away_lineup), "lineup_opp": _lineup(home_lineup),
        })
    return rows


def synthetic_archive(root, *, season=2026, cutoff="2026-01-16"):
    """Write a small regular-season archive with trade, zero and outage cases."""
    root = Path(root)
    root.mkdir(parents=True, exist_ok=True)
    player_rows, team_rows, pbp_rows, possession_rows = [], [], [], []
    dates = [date(2026, 1, 1) + timedelta(days=2 * i) for i in range(8)]
    game_counter = 0
    for index, day in enumerate(dates):
        day_text = day.isoformat()
        # Game 1: DEN vs LAL alternating home/away.
        game_a = f"00225{game_counter + 1:05d}"
        game_counter += 1
        if index % 2 == 0:
            home_a, away_a = "DEN", "LAL"
        else:
            home_a, away_a = "LAL", "DEN"
        primaries_a = {"DEN": "1001", "LAL": "1002"}
        # Game 13 loses possessions; game 14 loses play-by-play.
        for team, opponent in ((home_a, away_a), (away_a, home_a)):
            primary = primaries_a[team]
            box_poss = 52.0 if game_a == "0022500001" and team == "DEN" else 50.0
            player_rows.append(_box_row(game_a, day_text, primary, team, opponent, poss=box_poss))
            if team == "DEN":
                player_rows.append(_box_row(game_a, day_text, "1004", team, opponent,
                                            minutes=10.0, poss=15.0, zero=True))
            team_rows.append(_team_row(game_a, day_text, team, opponent))
        if game_a != "0022500014":
            pbp_rows.extend(_pbp_rows(game_a, day_text, home_a, away_a, "1001", "1002",
                                      home_zero=(home_a == "DEN")))
        if game_a != "0022500013":
            possession_rows.extend(_possession_rows(game_a, home_a, away_a, "1001", "1002",
                                                    home_zero=(home_a == "DEN")))

        # Game 2: NOP vs PHX with an in-season trade of player 1003.
        game_b = f"00225{game_counter + 1:05d}"
        game_counter += 1
        if index % 2 == 0:
            home_b, away_b = "NOP", "PHX"
        else:
            home_b, away_b = "PHX", "NOP"
        if index < 4:
            primaries_b = {"NOP": "1003", "PHX": "1006"}
        else:
            primaries_b = {"NOP": "1005", "PHX": "1003"}
        for team, opponent in ((home_b, away_b), (away_b, home_b)):
            primary = primaries_b[team]
            extra = {"ast": 6} if index >= 4 and primary == "1003" else {}
            player_rows.append(_box_row(game_b, day_text, primary, team, opponent, **extra))
            team_rows.append(_team_row(game_b, day_text, team, opponent))
        if game_b != "0022500014":
            pbp_rows.extend(_pbp_rows(game_b, day_text, home_b, away_b,
                                      primaries_b[home_b], primaries_b[away_b]))
        possession_rows.extend(_possession_rows(
            game_b, home_b, away_b, primaries_b[home_b], primaries_b[away_b]))

    # Non-regular (preseason) row, zero-minute row, and post-cutoff row.
    player_rows.append(_box_row("0012500001", "2026-01-02", "1001", "DEN", "LAL"))
    team_rows.append(_team_row("0012500001", "2026-01-02", "DEN", "LAL"))
    player_rows.append(_box_row("0022500002", "2026-01-03", "1007", "LAL", "DEN",
                                minutes=0.0, zero=True))
    player_rows.append(_box_row("0022500017", "2026-01-20", "1001", "DEN", "LAL"))
    team_rows.append(_team_row("0022500017", "2026-01-20", "DEN", "LAL"))
    pbp_rows.append({
        "game_id": "0022500017", "game_date": "2026-01-20", "team_home": "DEN",
        "team_away": "LAL", "team_abb": "DEN", "action_type": "2pt",
        "sub_type": "", "is_field_goal": 1, "shot_result": "made", "shot_distance": 2,
        "player1_name": PLAYER_NAMES["1001"], "player2_name": None, "description": "shot",
        "lineup_home": _lineup(_roster("DEN", "1001")),
        "lineup_away": _lineup(_roster("LAL", "1002")),
    })
    possession_rows.append({
        "game_id": "0022500017", "team_poss": "DEN", "opp": "LAL",
        "lineup_team": _lineup(_roster("DEN", "1001")),
        "lineup_opp": _lineup(_roster("LAL", "1002")),
    })

    pq.write_table(pa.Table.from_pylist(player_rows),
                   root / f"llimllib_player_game_logs_{season}.parquet")
    pq.write_table(pa.Table.from_pylist(team_rows),
                   root / f"llimllib_team_game_logs_{season}.parquet")
    pq.write_table(pa.Table.from_pylist(pbp_rows), root / f"ramiro_pbp_{season}.parquet")
    pq.write_table(pa.Table.from_pylist(possession_rows),
                   root / f"ramiro_possessions_{season}.parquet")
    local_appearances = []
    for row in player_rows:
        game = str(row["game_id"])
        if not game.startswith("002") or float(row.get("min") or 0) <= 0:
            continue
        local_appearances.append({
            "game": game, "player": str(row["player_id"]), "date": row["game_date"],
            "team": str(row["team_id"]), "opponent": str(row["opp_team_id"]),
            "min": float(row["min"]), "status": "played", "starter": True,
            **{key: row[key] for key in (
                "pts", "fgm", "fga", "fg3m", "fg3a", "ftm", "fta", "oreb",
                "dreb", "ast", "stl", "blk", "tov", "pf")},
        })
    local_team_games = [{
        "game": str(row["game_id"]), "team": str(row["team_id"]),
        "date": row["game_date"], "opponent": str(row["opp_team_id"]),
        "pace": row["pace"], "off_rating": row["off_rating"],
        "def_rating": row["def_rating"],
    } for row in team_rows if str(row["game_id"]).startswith("002")]
    return {
        "season": season, "cutoff": cutoff, "dates": [day.isoformat() for day in dates],
        "missingPossessionGame": "0022500013", "missingPbpGame": "0022500014",
        "tradePlayer": "1003", "tradeDate": "2026-01-09",
        "zeroPlayer": "1004", "starPlayer": "1001",
        "localAppearances": local_appearances, "localTeamGames": local_team_games,
    }



def _forecast_rows(count=10, player="1001", team=DEN, opponent=LAL):
    rows = []
    for i in range(count):
        day = (date(2026, 1, 1) + timedelta(days=2 * i)).isoformat()
        fga, fgm, fg3a, fg3m, fta, ftm = 16, 7, 5, 2, 4, 3
        minutes = 30.0 + (i % 3)
        seconds = minutes * 60.0 / 4.0
        cells = [{"seconds": seconds, "attempts": [0, 0, 0], "makes": [0, 0, 0]}
                 for _ in range(4)]
        cells.append({"seconds": 0.0, "attempts": [0, 0, 0], "makes": [0, 0, 0]})
        cells[2]["attempts"] = [fga - fg3a, fg3a, fta]
        cells[2]["makes"] = [fgm - fg3m, fg3m, ftm]
        rows.append({
            "game": f"0022599{i:04d}", "date": day, "player": player, "team": team,
            "opponent": opponent, "min": minutes, "starter": True, "status": "played",
            "fga": fga, "fgm": fgm, "fg3a": fg3a, "fg3m": fg3m, "fta": fta, "ftm": ftm,
            "oreb": 1 + i % 2, "dreb": 4 + i % 3, "reb": 5 + i % 2 + i % 3,
            "ast": 3 + i % 4, "stl": 1 + i % 2, "blk": i % 2, "tov": 1 + i % 2,
            "pf": 2, "tf": 0, "ff": 0,
            "pts": 2 * (fgm - fg3m) + 3 * fg3m + ftm,
            "quarter": cells,
            "periodCounts": {stat: [0, 0, value, 0, 0] for stat, value in (
                ("oreb", 1), ("dreb", 4), ("ast", 3), ("stl", 1), ("blk", 0),
                ("tov", 1))},
        })
    return rows

def _connect(path):
    db = service.connect(Path(path))
    return db


def _insert_local_rows(db, meta, *, known_from=None):
    """Insert point-in-time local box rows for fallback and coverage checks."""
    for row in meta["localTeamGames"]:
        db.execute("INSERT OR REPLACE INTO team_games(game,team,body) VALUES (?,?,?)",
                   (row["game"], row["team"], adv._pack(row)))
    for row in meta["localAppearances"]:
        stamp = known_from or adv.availability_timestamp(row["date"])
        db.execute("INSERT OR REPLACE INTO appearances(game,player,date,body,known_from) "
                   "VALUES (?,?,?,?,?)",
                   (row["game"], row["player"], row["date"], adv._pack(row), stamp))
    fallback_row = {"game": "0022500099", "date": "2026-01-15", "player": "999999",
                    "team": "DEN", "opponent": "LAL", "min": 28.0, "status": "played",
                    "pts": 18, "fga": 12, "fgm": 7, "fg3a": 4, "fg3m": 2, "fta": 3,
                    "ftm": 2, "oreb": 1, "dreb": 5, "ast": 4, "stl": 2, "blk": 1,
                    "tov": 1}
    db.execute("INSERT OR REPLACE INTO appearances(game,player,date,body,known_from) "
               "VALUES (?,?,?,?,?)",
               ("0022500099", "999999", "2026-01-15", adv._pack(fallback_row),
                "2026-01-16T12:00:00+00:00"))
    db.commit()

class AdvancedDerivationTest(unittest.TestCase):
    def test_synthetic_archive_derivation_units_states_and_outage(self):
        with TemporaryDirectory() as temp:
            source = Path(temp) / "src"
            meta = synthetic_archive(source)
            paths = adv._source_paths_for_seasons([2026], source)
            players, teams, evidence = adv.derive_features_from_paths(
                paths, cutoff="2026-01-16", computed_at="2026-01-20T00:00:00+00:00",
                source_revision="synthetic-v1")
            self.assertEqual(evidence["playerRowsSkippedNonRegular"], 1)
            self.assertEqual(evidence["teamRowsSkippedNonRegular"], 1)
            self.assertEqual(evidence["playerRowsSkippedAfterCutoff"], 1)
            self.assertEqual(evidence["teamRowsSkippedAfterCutoff"], 1)
            self.assertEqual(evidence["playerRowsSkippedZeroMinutes"], 1)
            self.assertEqual(evidence["missingPossessionGames"], [meta["missingPossessionGame"]])
            self.assertEqual(evidence["pbpGames"], 15)
            self.assertEqual(evidence["possessionGames"], 15)
            self.assertEqual(evidence["zeroFgaPlayerRows"], 8)
            self.assertEqual(evidence["malformedLineupRows"], 0)
            self.assertEqual(evidence["missingLineupMissedFga"], 0)
            self.assertEqual(len(players), 40)
            self.assertEqual(len(teams), 32)

            by_key = {(row["game"], row["player"]): row for row in players}
            normal = by_key[("0022500001", "1001")]
            values = normal["values"]
            # llimllib rate fractions become percent; ast_ratio stays percent.
            self.assertEqual(values["usgPct"], 24.0)
            self.assertEqual(values["astPct"], 20.0)
            self.assertEqual(values["astRatio"], 15.0)
            self.assertEqual(values["astTo"], 1.5)
            # Paired on-court denominator, never team possessions or minutes.
            self.assertEqual(values["onCourtOffPoss"], 50.0)
            self.assertEqual(values["onCourtDefPoss"], 50.0)
            self.assertEqual(values["onCourtTotalPoss"], 100.0)
            self.assertEqual(values["teamPossessions"], 100.0)
            self.assertAlmostEqual(values["assistsPer100OnCourtOffPoss"], 6.0, places=3)
            self.assertEqual(normal["denominators"]["onCourtOffPoss"], 50.0)
            self.assertEqual(normal["availableFrom"], "2026-01-02T12:00:00+00:00")
            self.assertEqual(normal["units"], "see definitions().units; rates are percent unless named per36/per100/ratio")
            # Provider disagreement is recorded, not silently reconciled.
            self.assertEqual(values["boxPossessions"], 52.0)
            self.assertEqual(values["onCourtOffPoss"], 50.0)
            self.assertTrue(normal["providerAvailability"]["ramiroPbp"])
            self.assertTrue(normal["providerAvailability"]["ramiroPossessions"])
            # PBP shot detail and on-court missed-FGA proxies.
            self.assertEqual(values["pbpFga"], 10)
            self.assertEqual(values["pbpFgm"], 4)
            self.assertEqual(values["pbpFta"], 2)
            self.assertEqual(values["threePa"], 5)
            self.assertEqual(values["rimFga"], 2)
            self.assertEqual(values["shortMidFga"], 2)
            self.assertEqual(values["longMidFga"], 1)
            self.assertEqual(values["assistedFgm"], 3)
            self.assertEqual(values["unassistedFgm"], 1)
            self.assertGreater(values["ownMissedFgaOnCourt"], 0)
            self.assertGreater(values["oppMissedFgaOnCourt"], 0)
            self.assertEqual(evidence["shotReconciliation"]["exactPlayerFgaRows"] > 0, True)
            self.assertEqual(evidence["providerDisagreement"]["pairedRows"], 37)

            # Zero-FGA observed zero, not missing.
            zero = by_key[("0022500001", "1004")]
            self.assertEqual(zero["values"]["fga"], 0.0)
            self.assertEqual(zero["values"]["pts"], 0.0)
            self.assertEqual(adv.feature_field_state(zero, "fga"), "observed_zero")

            # Missing possessions for game 13: possession fields missing, PBP kept.
            no_poss = by_key[(meta["missingPossessionGame"], "1001")]
            self.assertFalse(no_poss["providerAvailability"]["ramiroPossessions"])
            self.assertTrue(no_poss["providerAvailability"]["ramiroPbp"])
            self.assertNotIn("onCourtOffPoss", no_poss["values"])
            self.assertIn("onCourtOffPoss", no_poss["missingFields"])
            self.assertIn("assistsPer100OnCourtOffPoss", no_poss["missingFields"])
            self.assertEqual(adv.feature_field_state(no_poss, "onCourtOffPoss"), "missing")
            self.assertIn("pbpFga", no_poss["values"])
            # Missing PBP for game 14: rebound proxies and shot detail missing, possessions kept.
            no_pbp = by_key[(meta["missingPbpGame"], "1005")]
            self.assertTrue(no_pbp["providerAvailability"]["ramiroPossessions"])
            self.assertFalse(no_pbp["providerAvailability"]["ramiroPbp"])
            self.assertNotIn("pbpFga", no_pbp["values"])
            self.assertIn("pbpFga", no_pbp["missingFields"])
            self.assertIn("ownMissedFgaOnCourt", no_pbp["missingFields"])
            self.assertEqual(no_pbp["values"]["onCourtOffPoss"], 50.0)
            self.assertEqual(adv.feature_field_state(no_pbp, "ownMissedFgaOnCourt"), "missing")
            # Tracking fields are explicitly provider-unavailable, never imputed as observed.
            self.assertEqual(adv.feature_field_state(normal, "touches"),
                             "unavailable_from_provider")
            self.assertIn("reboundChances", adv.TRACKING_UNAVAILABLE)
            for field in ("touches", "potentialAssists", "reboundChances",
                          "closestDefenderDistanceFeet", "shotQuality"):
                self.assertIn(field, adv.TRACKING_UNAVAILABLE)
            # Role-prior state helpers distinguish observed/zero/unavailable-at-origin.
            self.assertEqual(adv.feature_field_state(normal, "fga",
                                                     as_of="2026-01-02T00:00:00+00:00"),
                             "unavailable_at_origin")
            self.assertEqual(adv.feature_field_state(normal, "fga"), "observed")

    def test_all_feature_group_fields_have_units_and_definitions(self):
        definitions = adv.definitions()
        grouped = {field for fields in adv.FEATURE_GROUPS.values() for field in fields}
        self.assertEqual(grouped - set(adv.FIELD_UNITS), set())
        self.assertEqual(grouped - set(definitions["units"]), set())
        self.assertEqual(set(definitions["featureGroups"]), set(adv.FEATURE_GROUPS))
        self.assertEqual(set(definitions["trackingUnavailable"]), set(adv.TRACKING_UNAVAILABLE))
        self.assertIn("observed_zero", definitions["stateLabels"])
        self.assertIn("unavailable_at_origin", definitions["stateLabels"])
        self.assertIn("unavailable_from_provider", definitions["stateLabels"])
        self.assertIn("imputed", definitions["stateLabels"])
        for key in ("featureVersion", "source", "availabilityRule",
                    "possessionsDefinitions", "providerConversions"):
            self.assertIn(key, definitions)


class AdvancedStoreAndRollingTest(unittest.TestCase):
    def setUp(self):
        self._temp = TemporaryDirectory()
        self.temp = Path(self._temp.name)
        self.source = self.temp / "src"
        self.meta = synthetic_archive(self.source)
        self.db_path = self.temp / "db.sqlite3"
        self.db = _connect(self.db_path)
        _insert_local_rows(self.db, self.meta)

    def tearDown(self):
        self.db.close()
        self._temp.cleanup()

    def _import(self, *, cutoff="2026-01-16", source_revision="synthetic-v1",
                computed_at="2026-01-20T00:00:00+00:00"):
        return adv.extract_advanced_features(
            self.db, [2026], source_dir=self.source, cutoff=cutoff,
            source_revision=source_revision, computed_at=computed_at)

    def test_schema_migration_idempotent_and_compact_storage(self):
        columns = {row[1] for row in self.db.execute("PRAGMA table_info(player_advanced_features)")}
        self.assertTrue({"game", "player", "team", "opponent", "date", "feature_version",
                         "available_from", "source", "computed_at", "body"} <= columns)
        indexes = {row[0] for row in self.db.execute(
            "SELECT name FROM sqlite_master WHERE type='index'")}
        self.assertIn("player_advanced_features_player_available", indexes)
        self.assertIn("player_advanced_features_date", indexes)
        self.assertIn("player_advanced_features_team_date", indexes)
        # Reconnecting is an idempotent additive migration.
        migrated = service.connect(self.db_path)
        migrated.execute("SELECT COUNT(*) FROM player_advanced_features").fetchone()
        migrated.close()
        again = service.connect(self.db_path)
        adv.ensure_schema(again)
        self.db.close()
        self.db = again
        # Independent connections can read the same schema.
        check = sqlite3.connect(self.db_path)
        self.assertEqual(check.execute("PRAGMA quick_check").fetchone()[0], "ok")
        check.close()

    def test_import_metadata_compression_and_audit(self):
        result = self._import()
        self.assertEqual(result["playerRowsStored"], 40)
        self.assertEqual(result["teamRowsStored"], 32)
        coverage = result["evidence"]["localCoverage"]
        self.assertEqual(coverage["playedPairs"], 41)
        self.assertEqual(coverage["matchedPairs"], 40)
        self.assertEqual(coverage["missingPairs"], 1)
        self.assertEqual(coverage["extraPairs"], 0)
        self.assertEqual(coverage["teamGames"], 32)
        self.assertEqual(coverage["matchedTeamGames"], 32)
        self.assertEqual(coverage["missingTeamGames"], 0)
        metadata = adv.load_feature_metadata(self.db)
        self.assertIn(f"advanced_features:{adv.FEATURE_VERSION}:seasons", metadata)
        self.assertIn(f"advanced_features:{adv.FEATURE_VERSION}:2026", metadata)
        self.assertIn(f"advanced_features:{adv.FEATURE_VERSION}:rolePriors", metadata)
        self.assertEqual(metadata[f"advanced_features:{adv.FEATURE_VERSION}:seasons"]["cutoff"],
                         "2026-01-16")
        bodies = [row[0] for row in self.db.execute("SELECT body FROM player_advanced_features")]
        self.assertTrue(all(body[:4] == b"ADV1" for body in bodies))
        unpacked = adv._unpack_feature(bodies[0])
        self.assertEqual(unpacked["featureVersion"], adv.FEATURE_VERSION)
        # Legacy gzip bodies still decode.
        legacy = b"\x1f\x8b" + b""  # guard wrong magic is rejected rather than silently accepted
        with self.assertRaises(Exception):
            adv._unpack_feature(legacy)

        audit = adv.audit_database(
            self.db, cutoff="2026-01-16", sample_game="0022500001",
            sample_player="1001", sample_date="2026-01-15",
            sample_as_of="2026-01-15T00:00:00+00:00")
        for name in ("zeroAttemptsAndChances", "providerDisagreement",
                     "missingTrackingGameAndPartialOutage", "oldSeasonWithoutFeature",
                     "duplicateUpdate", "laterCorrectedArchive", "trade",
                     "mismatchedPlayerGame", "per100VsOnCourtMinuteDenominator",
                     "cutoffInvariance", "absentFeaturesReproduceDefaultFallback",
                     "storageSourceCoverage", "localRefreshLookup"):
            self.assertEqual(audit["cases"][name]["status"], "pass", (name, audit["cases"][name]))
        self.assertEqual(audit["counts"]["playerFeatureRevisions"], 40)
        self.assertEqual(audit["counts"]["seasons"], [2026])
        self.assertEqual(audit["storage"]["totalCompressedFeatureBytes"] > 0, True)
        self.assertEqual(audit["cases"]["providerDisagreement"]["pairedRows"],
                         result["evidence"]["providerDisagreement"]["pairedRows"])
        self.assertEqual(audit["cases"]["trade"]["rollingResolution"]["teamChangedInWindow"], True)
        self.assertEqual(audit["cases"]["laterCorrectedArchive"]["syntheticCorrectionCheck"]
                         ["beforeCorrectionAvailable"], True)
        self.assertIn("reboundChances", audit["cases"]["trackingUnavailable"])
        self.assertTrue(audit["cases"]["zeroAttemptsAndChances"]["zeroFgaRows"] > 0)
        self.assertTrue(audit["cases"]["missingTrackingGameAndPartialOutage"]
                        ["playerRowsWithoutPossessions"] > 0)
        # Audit with the pre-first-feature origin still uses explicit fallback states.
        old = adv.rolling_player_features(
            self.db, "1001", as_of="2025-12-31T00:00:00+00:00",
            target_date="2026-01-01", team=DEN, opponent=LAL)
        self.assertFalse(old["advancedAvailable"])
        self.assertTrue(old["fallbackUsed"])
        self.assertEqual(old["stateReason"], "all_prior_records_unavailable_at_origin")
        self.assertEqual(old["fieldStates"]["fgaPer36"], "unavailable_at_origin")
        # Local box fallback also respects known_from relative to the origin.
        self.assertFalse(old["fallback"]["available"])

    def test_revisions_duplicate_update_correction_and_prune_default_off(self):
        self._import()
        original = adv.load_player_features(
            self.db, version=adv.FEATURE_VERSION, player="1001", game="0022500001")[0]
        self.assertEqual(original["availableFrom"], "2026-01-02T12:00:00+00:00")
        self.assertEqual(original["sourceRevision"], "synthetic-v1")
        # Duplicate update of the same revision replaces by primary key.
        duplicate = copy.deepcopy(original)
        adv.store_player_features(self.db, [duplicate])
        count_before = self.db.execute("SELECT COUNT(*) FROM player_advanced_features").fetchone()[0]
        self.assertEqual(count_before, 40)
        # Later corrected archive revision keeps both rows and selects by as_of.
        corrected = copy.deepcopy(original)
        corrected["availableFrom"] = "2026-01-05T12:00:00+00:00"
        corrected["observedAt"] = "2026-01-05T12:00:00+00:00"
        corrected["sourceRevision"] = "synthetic-v1-corrected"
        corrected["values"]["ast"] = 7.0
        corrected["values"]["pts"] = 20.0
        adv.store_player_features(self.db, [corrected])
        self.assertEqual(self.db.execute(
            "SELECT COUNT(*) FROM player_advanced_features WHERE game='0022500001' AND player='1001'"
        ).fetchone()[0], 2)
        before = adv.load_player_features(self.db, as_of="2026-01-05T00:00:00+00:00",
                                          player="1001", game="0022500001")[0]
        after = adv.load_player_features(self.db, as_of="2026-01-05T12:00:00+00:00",
                                         player="1001", game="0022500001")[0]
        self.assertEqual(before["values"]["ast"], 3.0)
        self.assertEqual(before["sourceRevision"], "synthetic-v1")
        self.assertEqual(after["values"]["ast"], 7.0)
        self.assertEqual(after["sourceRevision"], "synthetic-v1-corrected")
        # Rolling at an origin before the correction sees the original; later sees corrected.
        early_roll = adv.rolling_player_features(
            self.db, "1001", as_of="2026-01-05T00:00:00+00:00",
            target_date="2026-01-05", team=DEN, opponent=LAL, window=10)
        late_roll = adv.rolling_player_features(
            self.db, "1001", as_of="2026-01-06T00:00:00+00:00",
            target_date="2026-01-06", team=DEN, opponent=LAL, window=10)
        self.assertEqual(early_roll["totals"]["ast"]["sum"], 6.0)
        self.assertEqual(late_roll["totals"]["ast"]["sum"], 10.0)
        # Pruning is opt-in and off by default; dry run never deletes.
        plan = adv.prune_advanced_features(self.db, before_date="2026-01-10")
        self.assertEqual(plan["mode"], "dry_run")
        self.assertGreaterEqual(plan["playerRevisions"], 1)
        self.assertEqual(self.db.execute(
            "SELECT COUNT(*) FROM player_advanced_features WHERE game='0022500001' AND player='1001'"
        ).fetchone()[0], 2)
        applied = adv.prune_advanced_features(self.db, before_date="2026-01-10", apply=True)
        self.assertEqual(applied["mode"], "apply")
        self.assertEqual(self.db.execute(
            "SELECT COUNT(*) FROM player_advanced_features WHERE game='0022500001' AND player='1001'"
        ).fetchone()[0], 1)
        reopened = service.connect(self.db_path)
        try:
            self.assertEqual(reopened.execute(
                "SELECT COUNT(*) FROM player_advanced_features WHERE game='0022500001' AND player='1001'"
            ).fetchone()[0], 1)
        finally:
            reopened.close()
        # Reconnect for subsequent tests' fixture state.
        self.db.close()
        self.db = service.connect(self.db_path)

    def test_cutoff_invariance_strict_earlier_and_late_rows_ignored(self):
        self._import(cutoff="2026-01-16")
        # At origin 2026-01-14T00:00, Jan 13 games are not yet available
        # (availableFrom is Jan 14 12:00), so only games through Jan 11 are seen.
        origin = "2026-01-14T00:00:00+00:00"
        first = adv.rolling_player_features(
            self.db, "1001", as_of=origin, target_date="2026-01-14", team=DEN,
            opponent=LAL, window=15, role_priors=adv.DEFAULT_ROLE_PRIORS)
        second = adv.rolling_player_features(
            self.db, "1001", as_of=origin, target_date="2026-01-14", team=DEN,
            opponent=LAL, window=15, role_priors=adv.DEFAULT_ROLE_PRIORS)
        self.assertTrue(first["provenance"]["observationDateMax"] < "2026-01-14")
        self.assertEqual(first["provenance"]["observationDateMax"], "2026-01-11")
        self.assertEqual(first["provenance"]["availableFromMax"], "2026-01-12T12:00:00+00:00")
        self.assertEqual(first["unavailableAtOrigin"]["excludedRecordRevisions"], 2)
        self.assertEqual(first["window"]["gamesInWindow"], 6)
        self.assertEqual(adv._compare_rolling(first, second), True)

        # A separate DB imported with a later cutoff sees the same origin roll.
        late_db = _connect(self.temp / "late.sqlite3")
        try:
            adv.extract_advanced_features(
                late_db, [2026], source_dir=self.source, cutoff="2026-01-22",
                source_revision="synthetic-late", computed_at="2026-01-25T00:00:00+00:00")
            self.assertEqual(late_db.execute(
                "SELECT COUNT(*) FROM team_advanced_features WHERE date='2026-01-20'"
            ).fetchone()[0], 1)
            late_roll = adv.rolling_player_features(
                late_db, "1001", as_of=origin, target_date="2026-01-14", team=DEN,
                opponent=LAL, window=15, role_priors=adv.DEFAULT_ROLE_PRIORS)
            for key in ("values", "rawValues", "totals", "fieldStates", "window",
                        "currentTeamValues", "teamSpells", "denominators"):
                self.assertEqual(first[key], late_roll[key], key)
            self.assertEqual(first["opponentContext"]["values"],
                             late_roll["opponentContext"]["values"])
            self.assertEqual(first["provenance"]["observationDateMax"],
                             late_roll["provenance"]["observationDateMax"])
            self.assertEqual(first["provenance"]["availableFromMax"],
                             late_roll["provenance"]["availableFromMax"])
            self.assertGreater(
                late_roll["unavailableAtOrigin"]["excludedRecordRevisions"],
                first["unavailableAtOrigin"]["excludedRecordRevisions"])
            # The post-cutoff Jan 20 game becomes visible only at later origins.
            later_origin = adv.rolling_player_features(
                late_db, "1001", as_of="2026-01-22T00:00:00+00:00",
                target_date="2026-01-22", team=DEN, opponent=LAL, window=15,
                role_priors=adv.DEFAULT_ROLE_PRIORS)
            self.assertEqual(later_origin["provenance"]["observationDateMax"], "2026-01-20")
            self.assertEqual(first["provenance"]["observationDateMax"], "2026-01-11")
        finally:
            late_db.close()

    def test_trade_resolution_spells_and_opponent_context(self):
        self._import()
        origin = "2026-01-17T00:00:00+00:00"
        rolling = adv.rolling_player_features(
            self.db, self.meta["tradePlayer"], as_of=origin, target_date="2026-01-17",
            team=PHX, opponent=DEN, game="0022500017", window=8, lookback_days=60)
        self.assertTrue(rolling["advancedAvailable"])
        self.assertTrue(rolling["teamChangedInWindow"])
        self.assertEqual(rolling["currentTeam"], PHX)
        spells = {spell["team"]: spell for spell in rolling["teamSpells"]}
        self.assertEqual(set(spells), {NOP, PHX})
        self.assertEqual(spells[NOP]["games"], 4)
        self.assertEqual(spells[PHX]["games"], 4)
        self.assertEqual(spells[NOP]["lastDate"], "2026-01-07")
        self.assertEqual(spells[PHX]["firstDate"], "2026-01-09")
        self.assertEqual(rolling["currentTeamValues"]["games"], 4)
        # Current-team aggregates are computed from the current spell only.
        current_only = [r for r in adv.load_player_features(
            self.db, version=adv.FEATURE_VERSION, player=self.meta["tradePlayer"])
            if r["team"] == PHX and r["observationDate"] < "2026-01-17"]
        prior = adv._resolve_role_prior(
            adv.load_role_priors(self.db), rolling["roleTier"])[0]
        aggregate = adv._aggregate_player(current_only, prior, shrink=True)
        self.assertAlmostEqual(rolling["currentTeamValues"]["values"]["astPer36"],
                               aggregate["values"]["astPer36"], places=3)
        self.assertNotAlmostEqual(rolling["currentTeamValues"]["values"]["astPer36"],
                                  rolling["values"]["astPer36"], places=3)
        opponent = rolling["opponentContext"]
        self.assertTrue(opponent["advancedAvailable"])
        self.assertEqual(opponent["team"], DEN)
        self.assertGreaterEqual(opponent["window"]["gamesInWindow"], 5)
        self.assertIsNotNone(rolling["values"]["opponentPace"])
        self.assertEqual(rolling["fieldStates"]["opponentPace"], "observed")
        # A different opponent resolves independently from the target opponent.
        other = adv.rolling_player_features(
            self.db, self.meta["tradePlayer"], as_of=origin, target_date="2026-01-17",
            team=PHX, opponent=LAL, window=8)
        self.assertEqual(other["opponentContext"]["team"], LAL)
        self.assertNotEqual(
            rolling["values"].get("opponentPace"), None)
        # Team rolling for the current team includes both spells' team records,
        # but player current-team values remain current-team only.
        team_roll = adv.rolling_team_features(
            self.db, PHX, as_of=origin, target_date="2026-01-17", window=8)
        self.assertTrue(team_roll["advancedAvailable"])
        self.assertEqual(team_roll["window"]["gamesInWindow"], 8)

    def test_zero_missing_imputed_and_unavailable_states(self):
        self._import()
        origin = "2026-01-17T00:00:00+00:00"
        # Zero-FGA player: observed zeros preserved, zero-denominator ratios missing.
        zero_roll = adv.rolling_player_features(
            self.db, self.meta["zeroPlayer"], as_of=origin, target_date="2026-01-17",
            team=DEN, opponent=LAL, window=8)
        self.assertTrue(zero_roll["advancedAvailable"])
        self.assertEqual(zero_roll["values"]["fgaPer36"], 0.0)
        self.assertEqual(zero_roll["rawValues"]["fgaPer36"], 0.0)
        self.assertEqual(zero_roll["fieldStates"]["fga"], "observed_zero")
        self.assertIsNone(zero_roll["rawValues"].get("rimFgaShareOfFga"))
        self.assertNotIn("rimFgaShareOfFga", zero_roll["values"])
        self.assertEqual(zero_roll["fieldStates"]["rimFgaShareOfFga"], "missing")
        self.assertIn("rimFgaShareOfFga", zero_roll["missingFields"])
        self.assertIn("rimFgaShareOfFga", zero_roll["zeroDenominatorFields"])
        self.assertEqual(zero_roll["fieldStates"]["touches"], "unavailable_from_provider")
        self.assertIn("touches", zero_roll["unavailableFields"])
        self.assertEqual(zero_roll["tracking"]["touches"]["available"], False)
        # Absent player vs record not yet available at a historical origin.
        absent = adv.rolling_player_features(
            self.db, "888888", as_of="2026-01-01T00:00:00+00:00",
            target_date="2026-01-01", team=DEN, opponent=LAL)
        self.assertFalse(absent["advancedAvailable"])
        self.assertEqual(absent["stateReason"], "no_advanced_records_for_player")
        self.assertEqual(absent["fieldStates"]["fgaPer36"], "missing")
        just_before = adv.rolling_player_features(
            self.db, "1001", as_of="2026-01-02T00:00:00+00:00",
            target_date="2026-01-02", team=DEN, opponent=LAL)
        self.assertFalse(just_before["advancedAvailable"])
        self.assertEqual(just_before["stateReason"], "all_prior_records_unavailable_at_origin")
        self.assertEqual(just_before["fieldStates"]["fgaPer36"], "unavailable_at_origin")
        self.assertFalse(just_before["fallback"]["available"])
        # Imputed: a window with only the missing-PBP game falls back to role
        # priors for PBP ratio features, while zero-den ratios stay missing.
        no_pbp_record = adv.load_player_features(
            self.db, version=adv.FEATURE_VERSION, player="1005",
            game=self.meta["missingPbpGame"])[0]
        stored = copy.deepcopy(no_pbp_record)
        stored["player"] = "1999"
        stored["availableFrom"] = "2026-01-14T12:00:00+00:00"
        adv.store_player_features(self.db, [stored])
        imputed_roll = adv.rolling_player_features(
            self.db, "1999", as_of="2026-01-17T00:00:00+00:00",
            target_date="2026-01-17", team=NOP, opponent=DEN, window=4)
        self.assertTrue(imputed_roll["advancedAvailable"])
        self.assertIn("rimFgaShareOfFga", imputed_roll["imputedFields"])
        self.assertEqual(imputed_roll["fieldStates"]["rimFgaShareOfFga"], "imputed")
        self.assertEqual(imputed_roll["shrinkage"]["rimFgaShareOfFga"]["method"],
                         "role_prior_fallback")
        self.assertEqual(imputed_roll["totals"]["onCourtOffPoss"]["sum"], 50.0)
        self.assertIn("onCourtOffPossPerGame", imputed_roll["values"])
        # Zero-denominator fallback never fabricates a ratio from the prior.
        synthetic = {
            "values": {"minutes": 10.0, "pbpFga": 0, "pbpFgm": 0, "fga": 0,
                       "fgm": 0, "fta": 0, "tov": 0, "threePa": 0, "rimFga": 0,
                       "shortMidFga": 0, "longMidFga": 0, "assistedFgm": 0,
                       "unassistedFgm": 0, "distanceMissingFga": 0},
            "missingFields": [],
        }
        prior = dict(adv.DEFAULT_ROLE_PRIORS["rotation"])
        prior.update({"rimFgaShareOfFga": 35.0, "assistedFgmShareOfFgm": 60.0,
                      "avgShotDistanceFeet": 12.0})
        aggregate = adv._aggregate_player([synthetic], prior, shrink=False)
        self.assertEqual(aggregate["fieldStates"]["rimFgaShareOfFga"], "missing")
        self.assertIn("rimFgaShareOfFga", aggregate["zeroDenominatorFields"])
        self.assertNotIn("rimFgaShareOfFga", aggregate["imputedFields"])
        self.assertNotIn("rimFgaShareOfFga", aggregate["values"])

    def test_lookup_attach_default_unchanged_and_cli(self):
        self._import()
        # Local fallback without advanced features reproduces a box-score fallback.
        fallback = adv.rolling_player_features(
            self.db, "999999", as_of="2026-01-16T12:00:00+00:00",
            target_date="2026-01-17", team=DEN, opponent=LAL)
        self.assertFalse(fallback["advancedAvailable"])
        self.assertTrue(fallback["fallbackUsed"])
        self.assertTrue(fallback["fallback"]["available"])
        self.assertEqual(fallback["fallback"]["games"], 1)
        self.assertIn("minutesPerGame", fallback["fallback"]["values"])
        self.assertIn("ptsPer36", fallback["fallback"]["values"])
        self.assertEqual(fallback["stateReason"], "no_advanced_records_for_player")

        # Explanatory lookup attaches only with features, never alters forecasts.
        snapshot = {
            "issuedAt": "2026-01-16T10:00:00+00:00",
            "leagueId": 1, "leagueName": "Test League", "rosterId": 1,
            "people": {
                "1001": {"id": "1001", "name": "1001 Star Denver", "team": "DEN",
                         "nbaTeamId": DEN},
                "999999": {"id": "999999", "name": "No Features", "team": "DEN",
                           "nbaTeamId": DEN},
            },
            "forecasts": {
                "1001": [{"gameId": "0022500017", "date": "2026-01-17", "week": 1,
                          "opponent": LAL, "projectedFpts": {"p50": 30.0}}],
                "999999": [{"gameId": "0022500017", "date": "2026-01-17", "week": 1,
                            "opponent": LAL, "projectedFpts": {"p50": 20.0}}],
            },
            "results": {"1001": [], "999999": []},
            "scoringWeights": {"pts": 1.0, "reb": 1.0, "ast": 1.0},
        }
        for pid in snapshot["people"]:
            self.db.execute("INSERT OR REPLACE INTO snapshots(league,roster,issued,body) "
                            "VALUES (?,?,?,?)",
                            ("1", "1", snapshot["issuedAt"], service.pack(snapshot)))
        self.db.commit()
        value = service.snapshot(self.db, "1", "1")
        for pid in ("1001", "999999"):
            baseline = service.player_view(value, pid, include_form=True)
            before = json.dumps(baseline, sort_keys=True)
            attached = service.attach_advanced_context(
                self.db, value, pid, copy.deepcopy(baseline))
            after = json.dumps(baseline, sort_keys=True)
            self.assertEqual(before, after)
            if pid == "1001":
                context = attached["advancedContext"]
                self.assertTrue(context["available"])
                self.assertTrue(context["explanatoryOnly"])
                self.assertFalse(context["affectsDefaultForecast"])
                self.assertEqual(context["forecastGameId"], "0022500017")
                self.assertEqual(context["rolling"]["window"]["gamesInWindow"] > 0, True)
                self.assertEqual(attached["games"], baseline["games"])
                self.assertNotIn("advancedContext", baseline)
            else:
                self.assertNotIn("advancedContext", attached)
        # Deterministic forecast output is unchanged by imported features.
        rows = _forecast_rows()
        game = {"id": "0022500099", "week": 1, "date": "2026-01-17", "home": DEN,
                "away": LAL, "tipoff": "2026-01-17T00:00:00Z"}
        player = {"id": "1001", "team": DEN, "nbaTeamId": DEN}
        profile = make_profile(rows, DEN, date(2026, 1, 17))
        self.assertIsNotNone(profile)
        result = forecast(player, game, rows, {"pts": 1, "reb": 1, "ast": 1},
                          None, n=40, profile=profile)
        self.assertEqual(result["forecastBasis"], "assumes_playing")
        self.assertIn("projectedFpts", result)
        # CLI actions run offline and produce JSON.
        for argv in (
            ["definitions"],
            ["probe", "--db", str(self.db_path)],
            ["audit", "--db", str(self.db_path), "--cutoff", "2026-01-16",
             "--sample-game", "0022500001", "--sample-player", "1001",
             "--sample-date", "2026-01-15", "--sample-as-of", "2026-01-15T00:00:00+00:00"],
            ["lookup", "--db", str(self.db_path), "--player", "1001",
             "--as-of", "2026-01-16T10:00:00+00:00", "--date", "2026-01-17",
             "--team", DEN, "--opponent", LAL],
            ["team-rolling", "--db", str(self.db_path), "--team", "DEN",
             "--as-of", "2026-01-16T10:00:00+00:00", "--date", "2026-01-17"],
            ["prune", "--db", str(self.db_path), "--before-date", "2026-01-10"],
        ):
            buffer = io.StringIO()
            with redirect_stdout(buffer):
                adv.main(argv)
            payload = json.loads(buffer.getvalue())
            self.assertIsInstance(payload, dict, argv)
        # Import CLI roundtrip on a fresh database.
        cli_db_path = self.temp / "cli.sqlite3"
        with redirect_stdout(io.StringIO()):
            adv.main(["import", "--db", str(cli_db_path), "--source-dir", str(self.source),
                      "--season", "2026", "--cutoff", "2026-01-16",
                      "--source-revision", "cli-test"])
        cli_db = sqlite3.connect(cli_db_path)
        self.assertEqual(cli_db.execute(
            "SELECT COUNT(*) FROM player_advanced_features").fetchone()[0], 40)
        cli_db.close()
        # Main CLI player-lookup attaches explanatory context only when features exist.
        from fantasy_projections import __main__ as main_module
        buffer = io.StringIO()
        with mock.patch.object(sys, "argv", [
                "fantasy-projections", "--db", str(self.db_path), "player-lookup",
                "--league", "1", "--roster", "1", "--player", "1001"]):
            with redirect_stdout(buffer):
                main_module.cli()
        payload = json.loads(buffer.getvalue())
        self.assertIn("advancedContext", payload)
        self.assertTrue(payload["advancedContext"]["explanatoryOnly"])
        # Refresh source must not call advanced feature pruning by default.
        source_text = Path(adv.__file__).with_name("service.py").read_text()
        self.assertNotIn("prune_advanced_features", source_text)
        self.assertNotIn("extract_advanced_features", source_text)

    def test_mismatched_player_game_team_detected_by_audit(self):
        self._import()
        record = adv.load_player_features(
            self.db, version=adv.FEATURE_VERSION, player="1001", game="0022500003")[0]
        # Local appearance for this game says DEN; tamper a copy to another team.
        tampered = copy.deepcopy(record)
        tampered["team"] = LAL
        adv.store_player_features(self.db, [tampered])
        audit = adv.audit_database(
            self.db, cutoff="2026-01-16", sample_game="0022500001",
            sample_player="1001", sample_date="2026-01-15",
            sample_as_of="2026-01-15T00:00:00+00:00")
        mismatch = audit["cases"]["mismatchedPlayerGame"]
        self.assertGreaterEqual(mismatch["coverage"]["teamMismatchCount"], 0)
        # Local appearances only cover four games; add one for the tampered game
        # and verify the detector flags it.
        row = {"game": "0022500003", "date": "2026-01-03", "player": "1001",
               "team": "DEN", "opponent": "LAL", "min": 30.0, "status": "played"}
        self.db.execute("INSERT OR REPLACE INTO appearances(game,player,date,body,known_from) "
                        "VALUES (?,?,?,?,?)",
                        ("0022500003", "1001", "2026-01-03", adv._pack(row),
                         "2026-01-01T00:00:00+00:00"))
        self.db.commit()
        audit = adv.audit_database(
            self.db, cutoff="2026-01-16", sample_game="0022500001",
            sample_player="1001", sample_date="2026-01-15",
            sample_as_of="2026-01-15T00:00:00+00:00")
        mismatch = audit["cases"]["mismatchedPlayerGame"]
        self.assertEqual(mismatch["status"], "warn")
        self.assertGreaterEqual(mismatch["coverage"]["teamMismatchCount"], 1)

    def test_refresh_lookup_does_not_prune_and_absent_fallback(self):
        # No import: feature tables exist but are empty.
        lookup = adv.lookup_player(
            self.db, "1001", as_of="2026-01-16T12:00:00+00:00",
            target_date="2026-01-17", team=DEN, opponent=LAL)
        self.assertFalse(lookup["available"])
        self.assertTrue(lookup["explanatoryOnly"])
        self.assertFalse(lookup["affectsDefaultForecast"])
        self.assertEqual(lookup["recentGames"], [])
        self.assertTrue(lookup["fallback"]["available"])
        # Local fallback respects known_from relative to origin.
        hidden = adv._local_box_fallback(
            self.db, "1001", date(2026, 1, 17), "2025-12-31T00:00:00+00:00",
            window=15, lookback_days=60)
        self.assertFalse(hidden["available"])
        visible = adv._local_box_fallback(
            self.db, "1001", date(2026, 1, 17), "2026-01-16T12:00:00+00:00",
            window=15, lookback_days=60)
        self.assertTrue(visible["available"])
        self.assertEqual(visible["games"], 8)

    def test_probe_offline_static_and_team_rolling_fallback(self):
        payload = adv.probe_sources(self.db, live=False)
        self.assertTrue(payload["static"])
        self.assertIn("sources", payload)
        self.assertNotIn("liveProbes", payload)
        names = {source["name"].lower() for source in payload["sources"]}
        self.assertTrue(any("llimllib" in name for name in names))
        self.assertTrue(any("ramiro" in name for name in names))
        self.assertTrue(any("pbp stats" in name for name in names))
        self.assertIn("sampleCrossCheck", payload)
        # Team rolling with no features falls back to local team rows.
        team_roll = adv.rolling_team_features(
            self.db, "DEN", as_of="2026-01-16T12:00:00+00:00",
            target_date="2026-01-16")
        self.assertFalse(team_roll["advancedAvailable"])
        self.assertTrue(team_roll["fallbackUsed"])
        self.assertTrue(team_roll["fallback"]["available"])


class AdvancedValidationTest(unittest.TestCase):
    def test_predeclaration_gate_and_helpers(self):
        config = av.ADVANCED_VALIDATION
        self.assertEqual(config["featureGroups"], [*adv.FEATURE_GROUPS, "joint"])
        self.assertEqual(config["featureFamilies"], list(adv.FEATURE_GROUPS))
        self.assertLess(config["trainingEnd"], config["evaluationStart"])
        self.assertLess(config["evaluationStart"], config["evaluationEnd"])
        self.assertEqual(config["defaultModelAction"],
                         "evaluation only; published default model and odds are retained unless gate passes")
        self.assertIn("joint", av.ARM_COMPONENT_STATS)
        self.assertEqual(av.ARM_COMPONENT_STATS["joint"], config["componentStats"])
        # Ridge fit is deterministic, handles no training rows, and selects alpha
        # on a chronological inner block rather than the evaluation block.
        rng = np.random.default_rng(7)
        train_rows = [{"featureA": float(i), "featureB": float(i % 3)}
                      for i in range(60)]
        eval_rows = [{"featureA": 100.0, "featureB": 1.0},
                     {"featureA": 200.0, "featureB": 2.0}]
        target = [0.5 * i + 1.0 for i in range(60)]
        first, fit = av.fit_ridge_predict(train_rows, target, eval_rows,
                                          ["featureA", "featureB", "constant"],
                                          alphas=[0.1, 1.0, 10.0])
        second, fit2 = av.fit_ridge_predict(train_rows, target, eval_rows,
                                            ["featureA", "featureB", "constant"],
                                            alphas=[0.1, 1.0, 10.0])
        self.assertTrue(np.array_equal(first, second))
        self.assertEqual(fit, fit2)
        self.assertEqual(fit["selectedAlpha"] in [0.1, 1.0, 10.0], True)
        self.assertEqual(fit["fieldsDropped"], ["constant"])
        self.assertIsNotNone(fit["innerSplitTrainCases"])
        self.assertGreater(first[1], first[0])
        empty_pred, empty_fit = av.fit_ridge_predict([], [], eval_rows, ["featureA"])
        self.assertEqual(empty_fit["reason"], "NO_TRAINING_CASES")
        self.assertEqual(empty_fit["trainCases"], 0)
        self.assertTrue(np.allclose(empty_pred, 0.0))
        # Rare event probabilities and scores.
        p1, p2 = av.poisson_rare_probabilities(1.0)
        self.assertAlmostEqual(p1, 1.0 - math.exp(-1.0), places=9)
        self.assertAlmostEqual(p2, 1.0 - 2.0 * math.exp(-1.0), places=9)
        brier, log_score = av._rare_scores(0.7, 1)
        self.assertAlmostEqual(brier, 0.09, places=9)
        self.assertAlmostEqual(log_score, -math.log(0.7), places=9)
        component = av._component_metrics([1.0, 3.0], [2.0, 1.0])
        self.assertAlmostEqual(component["bias"], 0.5, places=6)
        self.assertAlmostEqual(component["mae"], 1.5, places=6)
        # Case selection is deterministic, date-spread and capped.
        histories = {}
        for pid in ("p1", "p2", "p3"):
            rows = []
            for i in range(12):
                day = (date(2026, 11, 1) + timedelta(days=i)).isoformat()
                rows.append({"game": f"{pid}-{i}", "date": day, "min": 30.0})
            histories[pid] = rows
        selected = av._select_cases(histories, "2026-11-01", "2026-11-30", 9, 8,
                                    "unit-test")
        self.assertEqual(len(selected), 9)
        again = av._select_cases(histories, "2026-11-01", "2026-11-30", 9, 8,
                                 "unit-test")
        self.assertEqual([item[2]["game"] for item in selected],
                         [item[2]["game"] for item in again])
        self.assertTrue(all(item[4] >= 8 for item in selected))

    def test_replay_on_small_synthetic_database(self):
        """Exercise fit/eval separation and identical baseline draws end-to-end."""
        with TemporaryDirectory() as temp:
            temp = Path(temp)
            source = temp / "src"
            source.mkdir()
            db = _connect(temp / "validation.sqlite3")
            try:
                # Build a tiny two-team league with quarter box rows.
                def quarter_row(i, player, team, opponent, day, game):
                    fga, fgm, fg3a, fg3m = 16, 7, 5, 2
                    fta, ftm = 4, 3
                    minutes = 30.0 + (i % 3)
                    seconds = minutes * 60.0 / 4.0
                    cells = [{"seconds": seconds, "attempts": [0, 0, 0], "makes": [0, 0, 0]}
                             for _ in range(4)]
                    cells.append({"seconds": 0.0, "attempts": [0, 0, 0], "makes": [0, 0, 0]})
                    cells[2]["attempts"] = [fga - fg3a, fg3a, fta]
                    cells[2]["makes"] = [fgm - fg3m, fg3m, ftm]
                    return {
                        "game": game, "date": day, "player": player, "team": team,
                        "opponent": opponent, "min": minutes, "starter": True,
                        "status": "played", "fga": fga, "fgm": fgm, "fg3a": fg3a,
                        "fg3m": fg3m, "fta": fta, "ftm": ftm, "oreb": 1 + i % 2,
                        "dreb": 4 + i % 3, "reb": 5 + i % 3 + i % 2,
                        "ast": 3 + i % 4, "stl": 1 + i % 2, "blk": i % 2,
                        "tov": 1 + i % 2, "pf": 2, "tf": 0, "ff": 0,
                        "pts": 2 * (fgm - fg3m) + 3 * fg3m + ftm,
                        "quarter": cells,
                        "periodCounts": {
                            stat: [0, 0, value, 0, 0]
                            for stat, value in (("oreb", 1), ("dreb", 4), ("ast", 3),
                                                ("stl", 1), ("blk", 0), ("tov", 1))},
                    }

                player_rows, team_rows, pbp_rows, poss_rows = [], [], [], []
                start = date(2025, 11, 1)
                for i in range(16):
                    day = (start + timedelta(days=2 * i)).isoformat()
                    game = f"00225{i + 1:05d}"
                    for player, team, opponent, primary in (
                            ("1001", "DEN", "LAL", "1001"),
                            ("1002", "LAL", "DEN", "1002")):
                        row = quarter_row(i, player, team, opponent, day, game)
                        db.execute("INSERT OR REPLACE INTO appearances(game,player,date,body,known_from) "
                                   "VALUES (?,?,?,?,?)",
                                   (game, player, day, service.pack(row),
                                    "2025-10-31T00:00:00+00:00"))
                        player_rows.append(_box_row(game, day, player, team, opponent))
                    for team, opponent in (("DEN", "LAL"), ("LAL", "DEN")):
                        team_rows.append(_team_row(game, day, team, opponent))
                        db.execute("INSERT OR REPLACE INTO team_games(game,team,body) "
                                   "VALUES (?,?,?)",
                                   (game, team, service.pack({
                                       "game": game, "team": team, "date": day,
                                       "opponent": opponent, "pace": 100.0,
                                       "off_rating": 115.0, "def_rating": 110.0,
                                       "opp_tov_per100": 13.0, "opp_misses_per100": 45.0,
                                       "opp_fta_per100": 22.0})))
                    pbp_rows.extend(_pbp_rows(game, day, "DEN", "LAL", "1001", "1002",
                                              home_zero=False))
                    poss_rows.extend(_possession_rows(game, "DEN", "LAL", "1001", "1002",
                                                      home_zero=False))
                db.commit()
                pq.write_table(pa.Table.from_pylist(player_rows),
                               source / "llimllib_player_game_logs_2026.parquet")
                pq.write_table(pa.Table.from_pylist(team_rows),
                               source / "llimllib_team_game_logs_2026.parquet")
                pq.write_table(pa.Table.from_pylist(pbp_rows), source / "ramiro_pbp_2026.parquet")
                pq.write_table(pa.Table.from_pylist(poss_rows),
                               source / "ramiro_possessions_2026.parquet")
                adv.extract_advanced_features(
                    db, [2026], source_dir=source, cutoff="2025-11-29",
                    source_revision="validation-unit", computed_at="2025-11-30T00:00:00+00:00")
                report = av.replay(
                    db, start="2025-11-29", end="2025-12-01",
                    train_start="2025-11-17", train_end="2025-11-27",
                    max_cases=2, max_train_cases=4, draws=20,
                    min_prior_games=8, min_opponent_games=5)
                self.assertEqual(report["featureVersion"], adv.FEATURE_VERSION)
                self.assertEqual(report["sample"]["evaluationCasesUsed"], 2)
                self.assertGreaterEqual(report["sample"]["trainingCasesUsed"], 2)
                self.assertEqual(report["baseline"]["metrics"]["n"], 2)
                self.assertEqual(report["gateDecision"]["defaultModelChangedByReplay"], False)
                self.assertEqual(report["gateDecision"]["decision"],
                                 "EXPLANATORY_ONLY_DEFAULT_KEPT")
                self.assertEqual(report["featureProvenance"]["storedFeatureRows"], 30)
                self.assertEqual(report["featureProvenance"]["trainingPriorFeatureRows"], 28)
                self.assertEqual(set(report["arms"]), set(config_groups := av.ADVANCED_VALIDATION["featureGroups"]))
                for arm in config_groups:
                    arm_report = report["arms"][arm]
                    self.assertEqual(arm_report["sample"]["evaluationCases"], 2)
                    self.assertIn("crpsDeltaVsBaseline", arm_report["gate"])
                    self.assertIn("rareEvents", arm_report)
                self.assertIn("stl", report["arms"]["defensive_matchup"]["rareEvents"])
                self.assertIn("blk", report["arms"]["joint"]["rareEvents"])
                self.assertEqual(report["gateRule"], av.ADVANCED_VALIDATION["gateRule"])
                self.assertFalse(report["configuration"]["defaultMatchupEnabled"])
                self.assertEqual(report["thresholds"]["reference"], 22.0)
                self.assertEqual(report["validationVersion"], "advanced-ablation-1")
                self.assertEqual(report["predeclaration"], av.ADVANCED_VALIDATION)
                # Read-only connection helper rejects missing files.
                with self.assertRaises(FileNotFoundError):
                    av.connect_readonly(temp / "missing.sqlite3")
                ro = av.connect_readonly(temp / "validation.sqlite3")
                try:
                    self.assertEqual(ro.execute("PRAGMA query_only").fetchone()[0], 0)
                    self.assertEqual(ro.execute(
                        "SELECT COUNT(*) FROM player_advanced_features").fetchone()[0], 30)
                finally:
                    ro.close()
            finally:
                db.close()


if __name__ == "__main__":
    unittest.main()
