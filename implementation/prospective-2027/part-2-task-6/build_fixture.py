"""Build the Part II.6 weekly matchup/lineup fixture (synthetic contract fixture).

Writes, under ``model/fixtures/prospective-2027/weekly/``:

* ``weekly-fixture.json`` -- 4 teams, 2 matchups, 45 players, verified week-9
  schedule with one verified correction moved in (``gIn``), one verified
  correction moved out (``gCorr``) and one unverified assignment (``gUnv``),
  complete-line supports for every forecasted player-game, verified finals,
  one verified settled slot per side, and a deterministic tie matchup;
* ``decision-log.json`` -- Lock-In decision records (validated through
  ``weekly.decisions_fixture``) covering strict beats, ties that do not beat,
  a one-game week and a schedule-corrected game set;
* ``rotation-stub.json`` -- II.5-shaped identity/independent feasible-team
  stub (same player-game marginals, independent draw order; explicitly
  labelled stub and never reported as real evidence);
* ``expected.json`` -- hand-audited expectations for tests/diagnostics;
* ``SHA256SUMS`` and ``README.md``.

Run:
  PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 model/.venv/bin/python \
      implementation/prospective-2027/part-2-task-6/build_fixture.py
"""
from __future__ import annotations

import hashlib
import json
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from model import challenger_joint_weekly as cj  # noqa: E402
from model import model as model_module  # noqa: E402
from model import prospective_contract as pc  # noqa: E402
from model import weekly  # noqa: E402

OUT = ROOT / "model/fixtures/prospective-2027/weekly"
WEIGHTS = dict(pc.PRIMARY_WEIGHTS)
SEASON = "2026"
WEEK = 9
LEAGUE = pc.PRIMARY_LEAGUE


def line(pts, fgm, fga, fg3m, fg3a, ftm, fta, oreb, dreb, ast, stl, blk,
         tov, min_minutes=30.0, pf=1, tf=0, ff=0):
    return {
        "pts": pts, "fgm": fgm, "fga": fga, "fg3m": fg3m, "fg3a": fg3a,
        "ftm": ftm, "fta": fta, "oreb": oreb, "dreb": dreb, "ast": ast,
        "stl": stl, "blk": blk, "tov": tov, "pf": pf, "tf": tf, "ff": ff,
        "min": float(min_minutes),
    }


# Prototype complete box lines.  Scores under primary weights are audited in
# expected.json; L10 is the hand-checked 9.4 example (10*0.5 + 2*0.75 +
# 8*0.15 - 4*0.2 + 0.7 + 3*0.5 + 2*0.4 - 0.5).
LINES = {
    "L9": line(9, 3, 8, 2, 5, 1, 2, 1, 2, 1, 0, 0, 1, 24.0),
    "L10": line(10, 4, 8, 2, 4, 0, 0, 1, 3, 2, 0, 0, 1, 28.0),
    "L12": line(12, 5, 10, 1, 3, 1, 2, 1, 3, 2, 0, 0, 1, 26.0),
    "L14": line(14, 5, 11, 2, 5, 2, 2, 1, 4, 2, 1, 0, 1, 29.0),
    "L16": line(16, 6, 12, 2, 5, 2, 2, 1, 4, 3, 1, 0, 2, 31.0),
    "L18": line(18, 6, 13, 2, 5, 4, 5, 1, 4, 3, 1, 1, 2, 33.0),
    "L20": line(20, 7, 15, 2, 6, 4, 4, 2, 5, 4, 1, 0, 2, 34.0),
    "L22": line(22, 8, 15, 2, 6, 4, 5, 1, 5, 3, 1, 1, 2, 34.0),
    "L24": line(24, 8, 16, 3, 7, 5, 6, 1, 5, 5, 1, 1, 2, 35.0),
    "L26": line(26, 9, 17, 3, 7, 5, 6, 2, 5, 4, 1, 1, 2, 35.0),
    "L28": line(28, 10, 18, 3, 7, 5, 6, 2, 5, 5, 1, 1, 2, 36.0),
    "L30": line(30, 10, 19, 3, 8, 7, 8, 2, 6, 6, 2, 1, 2, 36.0),
    "L32": line(32, 11, 21, 4, 9, 6, 7, 2, 7, 7, 2, 1, 3, 37.0),
}


def support(*pairs):
    """``support(("L18", 160), ("L32", 160))`` -> fixture support list."""
    total = sum(count for _name, count in pairs)
    assert total == cj.DRAW_COUNT, total
    return [{"line": dict(LINES[name]), "draws": count} for name, count in pairs]


# ---------------------------------------------------------------------------
# Schedule: week 9 (2026-12-14..2026-12-20), week 10 (2026-12-21..2026-12-27)
# ---------------------------------------------------------------------------
GAMES = [
    {"gameId": "g1", "week": WEEK, "tipoff": "2026-12-15T00:30:00Z",
     "verifiedTipoff": "2026-12-15T00:30:00Z",
     "weekAssignmentSource": "verified_nba_week_calendar", "weekAssignmentVerified": True,
     "homeTeamId": "nba1", "awayTeamId": "nba2", "date": "2026-12-15"},
    {"gameId": "gIn", "week": WEEK, "tipoff": "2026-12-15T23:00:00Z",
     "verifiedTipoff": "2026-12-15T23:00:00Z",
     "weekAssignmentSource": "nba_schedule_revision_corrected", "weekAssignmentVerified": True,
     "homeTeamId": "nba4", "awayTeamId": "nba8", "date": "2026-12-15",
     "provisionalWeek": 8, "correctionNote": "verified move from week 8 into week 9"},
    {"gameId": "g2", "week": WEEK, "tipoff": "2026-12-17T00:00:00Z",
     "verifiedTipoff": "2026-12-17T00:00:00Z",
     "weekAssignmentSource": "verified_nba_week_calendar", "weekAssignmentVerified": True,
     "homeTeamId": "nba1", "awayTeamId": "nba3", "date": "2026-12-17"},
    {"gameId": "gUnv", "week": WEEK, "tipoff": "2026-12-16T23:00:00Z",
     "verifiedTipoff": None,
     "weekAssignmentSource": "provisional_nba_week", "weekAssignmentVerified": False,
     "homeTeamId": "nba3", "awayTeamId": "nba9", "date": "2026-12-16",
     "correctionNote": "unverified provisional assignment; never counted"},
    {"gameId": "g3", "week": WEEK, "tipoff": "2026-12-18T00:00:00Z",
     "verifiedTipoff": "2026-12-18T00:00:00Z",
     "weekAssignmentSource": "verified_nba_week_calendar", "weekAssignmentVerified": True,
     "homeTeamId": "nba2", "awayTeamId": "nba4", "date": "2026-12-18"},
    {"gameId": "g4", "week": WEEK, "tipoff": "2026-12-19T00:00:00Z",
     "verifiedTipoff": "2026-12-19T00:00:00Z",
     "weekAssignmentSource": "verified_nba_week_calendar", "weekAssignmentVerified": True,
     "homeTeamId": "nba4", "awayTeamId": "nba6", "date": "2026-12-19"},
    {"gameId": "g5", "week": WEEK, "tipoff": "2026-12-16T00:00:00Z",
     "verifiedTipoff": "2026-12-16T00:00:00Z",
     "weekAssignmentSource": "verified_nba_week_calendar", "weekAssignmentVerified": True,
     "homeTeamId": "nba5", "awayTeamId": "nba6", "date": "2026-12-16"},
    {"gameId": "g6", "week": WEEK, "tipoff": "2026-12-18T00:30:00Z",
     "verifiedTipoff": "2026-12-18T00:30:00Z",
     "weekAssignmentSource": "verified_nba_week_calendar", "weekAssignmentVerified": True,
     "homeTeamId": "nba5", "awayTeamId": "nba7", "date": "2026-12-18"},
    {"gameId": "g7", "week": WEEK, "tipoff": "2026-12-19T23:00:00Z",
     "verifiedTipoff": "2026-12-19T23:00:00Z",
     "weekAssignmentSource": "verified_nba_week_calendar", "weekAssignmentVerified": True,
     "homeTeamId": "nba6", "awayTeamId": "nba4", "date": "2026-12-19"},
    {"gameId": "g8", "week": WEEK, "tipoff": "2026-12-15T00:00:00Z",
     "verifiedTipoff": "2026-12-15T00:00:00Z",
     "weekAssignmentSource": "verified_nba_week_calendar", "weekAssignmentVerified": True,
     "homeTeamId": "nba10", "awayTeamId": "nba11", "date": "2026-12-15"},
    {"gameId": "g9", "week": WEEK, "tipoff": "2026-12-17T23:00:00Z",
     "verifiedTipoff": "2026-12-17T23:00:00Z",
     "weekAssignmentSource": "verified_nba_week_calendar", "weekAssignmentVerified": True,
     "homeTeamId": "nba10", "awayTeamId": "nba12", "date": "2026-12-17"},
    {"gameId": "g10", "week": WEEK, "tipoff": "2026-12-19T00:30:00Z",
     "verifiedTipoff": "2026-12-19T00:30:00Z",
     "weekAssignmentSource": "verified_nba_week_calendar", "weekAssignmentVerified": True,
     "homeTeamId": "nba11", "awayTeamId": "nba12", "date": "2026-12-19"},
    {"gameId": "gCorr", "week": 10, "tipoff": "2026-12-22T00:00:00Z",
     "verifiedTipoff": "2026-12-22T00:00:00Z",
     "weekAssignmentSource": "nba_schedule_revision_corrected", "weekAssignmentVerified": True,
     "homeTeamId": "nba2", "awayTeamId": "nba7", "date": "2026-12-22",
     "provisionalWeek": 9, "correctionNote": "verified move from week 9 out to week 10"},
]


# ---------------------------------------------------------------------------
# Rosters and player definitions
# ---------------------------------------------------------------------------
SLOTS = [
    {"slotName": "PG", "eligiblePositions": ["PG"]},
    {"slotName": "SG", "eligiblePositions": ["SG"]},
    {"slotName": "SF", "eligiblePositions": ["SF"]},
    {"slotName": "PF", "eligiblePositions": ["PF"]},
    {"slotName": "C", "eligiblePositions": ["C"]},
    {"slotName": "G", "eligiblePositions": ["PG", "SG"]},
    {"slotName": "F", "eligiblePositions": ["SF", "PF"]},
    {"slotName": "UTIL", "eligiblePositions": ["PG", "SG", "SF", "PF", "C"]},
]

# Each player: (playerId, rosterId, nbaTeamId, positions, bench, games,
#               support per game, final line per game)
PLAYERS = [
    # -- teamA (home, matchup-1) ------------------------------------------
    ("pA_PG", "teamA", "nba3", ["PG"], False, ["g2"],
     {"g2": support(("L18", 160), ("L24", 160))},
     {"g2": "L24"}),
    ("pA_SG", "teamA", "nba1", ["SG"], False, ["g1", "g2"],
     {"g1": support(("L18", 160), ("L24", 160)),
      "g2": support(("L18", 160), ("L24", 160))},
     {"g1": "L18", "g2": "L18"}),
    ("pA_SF", "teamA", "nba1", ["SF"], False, ["g1", "g2"],
     {"g1": support(("L18", 160), ("L32", 160)),
      "g2": support(("L18", 160), ("L32", 160))},
     {"g1": "L18", "g2": "L32"}),
    ("pA_PF", "teamA", "nba3", ["PF"], False, ["g2", "gUnv"],
     {"g2": support(("L9", 200), ("L14", 120)),
      "gUnv": support(("L9", 200), ("L14", 120))},
     {"g2": "L14"}),
    ("pA_C", "teamA", "nba1", ["C"], False, ["g2"],
     {"g2": support(("L18", 160), ("L24", 160))},
     {"g2": "L24"}),
    ("pA_G", "teamA", "nba1", ["PG", "SG"], False, ["g1", "g2"],
     {"g1": support(("L16", 160), ("L22", 160)),
      "g2": support(("L16", 160), ("L22", 160))},
     {"g1": "L16", "g2": "L22"}),
    ("pA_F", "teamA", "nba1", ["SF", "PF"], False, ["g1", "g2"],
     {"g1": support(("L14", 160), ("L20", 160)),
      "g2": support(("L14", 160), ("L20", 160))},
     {"g1": "L14", "g2": "L20"}),
    ("pA_UTIL", "teamA", "nba1", ["SG", "SF"], False, ["g1", "g2"],
     {"g1": support(("L18", 160), ("L28", 160)),
      "g2": support(("L18", 160), ("L28", 160))},
     {"g1": "L18", "g2": "L28"}),
    ("pA_B1", "teamA", "nba1", ["PG", "SG"], True, ["g1", "g2"],
     {"g1": support(("L18", 160), ("L30", 160)),
      "g2": support(("L18", 160), ("L30", 160))},
     {"g1": "L18", "g2": "L30"}),
    ("pA_B2", "teamA", "nba3", ["PF", "C"], True, ["g2"],
     {"g2": support(("L20", 160), ("L24", 160))},
     {"g2": "L24"}),
    ("pA_B3", "teamA", "nba1", ["C"], True, ["g1", "g2"],
     {"g1": support(("L10", 240), ("L12", 80)),
      "g2": support(("L10", 240), ("L12", 80))},
     {"g1": "L10", "g2": "L12"}),
    # -- teamB (away, matchup-1) ------------------------------------------
    ("pB_PG", "teamB", "nba2", ["PG"], False, ["g1", "g3"],
     {"g1": support(("L18", 160), ("L24", 160)),
      "g3": support(("L18", 160), ("L24", 160))},
     {"g1": "L18", "g3": "L24"}),
    ("pB_SG", "teamB", "nba2", ["SG"], False, ["g1", "g3"],
     {"g1": support(("L18", 160), ("L30", 160)),
      "g3": support(("L18", 160), ("L30", 160))},
     {"g1": "L18", "g3": "L30"}),
    ("pB_SF", "teamB", "nba2", ["SF"], False, ["g1", "g3"],
     {"g1": support(("L18", 160), ("L24", 160)),
      "g3": support(("L18", 160), ("L24", 160))},
     {"g1": "L18", "g3": "L24"}),
    ("pB_PF", "teamB", "nba2", ["PF"], False, ["g1", "g3", "gCorr"],
     {"g1": support(("L18", 160), ("L24", 160)),
      "g3": support(("L18", 160), ("L24", 160)),
      "gCorr": support(("L18", 160), ("L30", 160))},
     {"g1": "L24", "g3": "L18"}),
    ("pB_C", "teamB", "nba4", ["C"], False, ["g4"],
     {"g4": support(("L20", 160), ("L24", 160))},
     {"g4": "L24"}),
    ("pB_G", "teamB", "nba4", ["PG", "SG"], False, ["gIn", "g3", "g4"],
     {"gIn": support(("L14", 240), ("L20", 80)),
      "g3": support(("L14", 240), ("L20", 80)),
      "g4": support(("L14", 240), ("L20", 80))},
     {"gIn": "L20", "g3": "L14", "g4": "L16"}),
    ("pB_F", "teamB", "nba4", ["SF", "PF"], False, ["gIn", "g3", "g4"],
     {"gIn": support(("L16", 240), ("L22", 80)),
      "g3": support(("L16", 240), ("L22", 80)),
      "g4": support(("L16", 240), ("L22", 80))},
     {"gIn": "L22", "g3": "L16", "g4": "L18"}),
    ("pB_UTIL", "teamB", "nba4", ["SG", "SF"], False, ["gIn", "g3", "g4"],
     {"gIn": support(("L18", 240), ("L28", 80)),
      "g3": support(("L18", 240), ("L28", 80)),
      "g4": support(("L18", 240), ("L28", 80))},
     {"gIn": "L28", "g3": "L18", "g4": "L20"}),
    ("pB_B1", "teamB", "nba4", ["PF", "C"], True, ["gIn", "g3", "g4"],
     {"gIn": support(("L20", 240), ("L26", 80)),
      "g3": support(("L20", 240), ("L26", 80)),
      "g4": support(("L20", 240), ("L26", 80))},
     {"gIn": "L26", "g3": "L20", "g4": "L22"}),
    ("pB_B2", "teamB", "nba2", ["PG", "SG"], True, ["g1", "g3"],
     {"g1": support(("L16", 240), ("L22", 80)),
      "g3": support(("L16", 240), ("L22", 80))},
     {"g1": "L16", "g3": "L18"}),
    ("pB_B3", "teamB", "nba4", ["C"], True, ["gIn", "g3", "g4"],
     {"gIn": support(("L9", 240), ("L12", 80)),
      "g3": support(("L9", 240), ("L12", 80)),
      "g4": support(("L9", 240), ("L12", 80))},
     {"gIn": "L12", "g3": "L9", "g4": "L10"}),
    # -- teamC (home, matchup-2: deterministic tie) -----------------------
    ("pC_PG", "teamC", "nba5", ["PG"], False, ["g5"],
     {"g5": support(("L18", 320))}, {"g5": "L18"}),
    ("pC_SG", "teamC", "nba5", ["SG"], False, ["g5", "g6"],
     {"g5": support(("L24", 320)), "g6": support(("L24", 320))},
     {"g5": "L24", "g6": "L24"}),
    ("pC_SF", "teamC", "nba5", ["SF"], False, ["g5", "g6"],
     {"g5": support(("L20", 320)), "g6": support(("L20", 320))},
     {"g5": "L20", "g6": "L20"}),
    ("pC_PF", "teamC", "nba6", ["PF"], False, ["g7"],
     {"g7": support(("L16", 320))}, {"g7": "L16"}),
    ("pC_C", "teamC", "nba5", ["C"], False, ["g5", "g6"],
     {"g5": support(("L20", 320)), "g6": support(("L20", 320))},
     {"g5": "L20", "g6": "L20"}),
    ("pC_G", "teamC", "nba5", ["PG", "SG"], False, ["g5", "g6"],
     {"g5": support(("L22", 320)), "g6": support(("L22", 320))},
     {"g5": "L22", "g6": "L22"}),
    ("pC_F", "teamC", "nba6", ["SF", "PF"], False, ["g7"],
     {"g7": support(("L18", 320))}, {"g7": "L18"}),
    ("pC_UTIL", "teamC", "nba6", ["SG", "SF"], False, ["g7"],
     {"g7": support(("L14", 320))}, {"g7": "L14"}),
    ("pC_B1", "teamC", "nba5", ["PG", "SG"], True, ["g5", "g6"],
     {"g5": support(("L10", 320)), "g6": support(("L10", 320))},
     {"g5": "L10", "g6": "L10"}),
    ("pC_B2", "teamC", "nba6", ["PF", "C"], True, ["g7"],
     {"g7": support(("L9", 320))}, {"g7": "L9"}),
    ("pC_B3", "teamC", "nba6", ["SF"], True, ["g7"],
     {"g7": support(("L12", 320))}, {"g7": "L12"}),
    # -- teamD (away, matchup-2: deterministic tie) -----------------------
    ("pD_PG", "teamD", "nba10", ["PG"], False, ["g8"],
     {"g8": support(("L18", 320))}, {"g8": "L18"}),
    ("pD_SG", "teamD", "nba10", ["SG"], False, ["g8", "g9"],
     {"g8": support(("L24", 320)), "g9": support(("L24", 320))},
     {"g8": "L24", "g9": "L24"}),
    ("pD_SF", "teamD", "nba10", ["SF"], False, ["g8", "g9"],
     {"g8": support(("L20", 320)), "g9": support(("L20", 320))},
     {"g8": "L20", "g9": "L20"}),
    ("pD_PF", "teamD", "nba11", ["PF"], False, ["g10"],
     {"g10": support(("L16", 320))}, {"g10": "L16"}),
    ("pD_C", "teamD", "nba10", ["C"], False, ["g8", "g9"],
     {"g8": support(("L20", 320)), "g9": support(("L20", 320))},
     {"g8": "L20", "g9": "L20"}),
    ("pD_G", "teamD", "nba10", ["PG", "SG"], False, ["g8", "g9"],
     {"g8": support(("L22", 320)), "g9": support(("L22", 320))},
     {"g8": "L22", "g9": "L22"}),
    ("pD_F", "teamD", "nba11", ["SF", "PF"], False, ["g10"],
     {"g10": support(("L18", 320))}, {"g10": "L18"}),
    ("pD_UTIL", "teamD", "nba11", ["SG", "SF"], False, ["g10"],
     {"g10": support(("L14", 320))}, {"g10": "L14"}),
    ("pD_B1", "teamD", "nba10", ["PG", "SG"], True, ["g8", "g9"],
     {"g8": support(("L10", 320)), "g9": support(("L10", 320))},
     {"g8": "L10", "g9": "L10"}),
    ("pD_B2", "teamD", "nba11", ["PF", "C"], True, ["g10"],
     {"g10": support(("L9", 320))}, {"g10": "L9"}),
    ("pD_B3", "teamD", "nba11", ["SF"], True, ["g10"],
     {"g10": support(("L12", 320))}, {"g10": "L12"}),
]

ROSTER_ORDER = {
    "teamA": ["pA_PG", "pA_SG", "pA_SF", "pA_PF", "pA_C", "pA_G", "pA_F",
              "pA_UTIL", "pA_B1", "pA_B2", "pA_B3"],
    "teamB": ["pB_PG", "pB_SG", "pB_SF", "pB_PF", "pB_C", "pB_G", "pB_F",
              "pB_UTIL", "pB_B1", "pB_B2", "pB_B3"],
    "teamC": ["pC_PG", "pC_SG", "pC_SF", "pC_PF", "pC_C", "pC_G", "pC_F",
              "pC_UTIL", "pC_B1", "pC_B2", "pC_B3"],
    "teamD": ["pD_PG", "pD_SG", "pD_SF", "pD_PF", "pD_C", "pD_G", "pD_F",
              "pD_UTIL", "pD_B1", "pD_B2", "pD_B3"],
}

# Settled slots (verified finals fixed; removed from open pool).
SETTLED = {
    "matchup-1": {
        "home": [{"slotName": "C", "playerId": "pA_C", "gameId": "g2",
                  "settledSource": "verified_final", "finalRevision": "rev-1"}],
        "away": [{"slotName": "C", "playerId": "pB_C", "gameId": "g4",
                  "settledSource": "verified_final", "finalRevision": "rev-1"}],
    },
    "matchup-2": {
        "home": [{"slotName": "PG", "playerId": "pC_PG", "gameId": "g5",
                  "settledSource": "verified_final", "finalRevision": "rev-1"},
                 {"slotName": "C", "playerId": "pC_C", "gameId": "g6",
                  "settledSource": "verified_final", "finalRevision": "rev-1"}],
        "away": [{"slotName": "PG", "playerId": "pD_PG", "gameId": "g8",
                  "settledSource": "verified_final", "finalRevision": "rev-1"},
                 {"slotName": "C", "playerId": "pD_C", "gameId": "g9",
                  "settledSource": "verified_final", "finalRevision": "rev-1"}],
    },
}

# Decisions: (decisionId, playerId, rosterId, raw requested gameIds,
#             verified selected game ids, scoreToBeat key or literal, note)
# scoreToBeat spec: ("line", "L18") -> exact L18 score; ("offset", "L14", -0.01)
DECISIONS = [
    ("dA-SF-low", "pA_SF", "teamA", ["g1", "g2"], ["g1", "g2"],
     ("line", "L18"), "two-game shared-opponent player: strict beat at low support score"),
    ("dA-SF-tie", "pA_SF", "teamA", ["g1", "g2"], ["g1", "g2"],
     ("line", "L32"), "ties at the high support score do not beat; actual weekly high ties"),
    ("dA-PG-onegame", "pA_PG", "teamA", ["g2"], ["g2"],
     ("line", "L18"), "one-game week: strict beat at low support score"),
    ("dB-PF-schedule", "pB_PF", "teamB", ["g1", "g3", "gCorr"], ["g1", "g3"],
     ("line", "L18"), "schedule correction moved gCorr out; 2 counted games not 3"),
    ("dC-SG-tie", "pC_SG", "teamC", ["g5", "g6"], ["g5", "g6"],
     ("line", "L24"), "deterministic tie: constant draws equal scoreToBeat never beat"),
    ("dC-PF-low", "pC_PF", "teamC", ["g7"], ["g7"],
     ("offset", "L14", -0.01), "deterministic constant draw strictly above scoreToBeat"),
]


def _score(name):
    return float(cj.score_lines_exact([LINES[name]], WEIGHTS)[0])


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    scores = {name: _score(name) for name in LINES}
    # expected exact scores (hand-audited): L10 = 9.4, L18 = 17.3, L32 = 31.9
    assert abs(scores["L10"] - 9.4) < 1e-12, scores["L10"]
    assert abs(scores["L18"] - 17.3) < 1e-12, scores["L18"]
    assert abs(scores["L32"] - 31.9) < 1e-12, scores["L32"]

    players = []
    player_games = []
    finals = []
    by_key_draws = {}
    for (pid, roster_id, nba_team, positions, bench, games, supports,
         final_lines) in PLAYERS:
        players.append({
            "playerId": pid, "name": pid, "rosterId": roster_id,
            "nbaTeamId": nba_team, "positions": list(positions),
            "bench": bool(bench),
        })
        for game_id in games:
            key = f"{SEASON}|{game_id}|{pid}"
            spec = supports[game_id]
            draws = cj.expand_support_draws(
                player_game_key=key, support=spec, weights=WEIGHTS,
                draw_count=cj.DRAW_COUNT, draw_seed=None,
                context=f"fixture[{key}]")
            by_key_draws[key] = draws
            player_games.append({
                "playerGameKey": key,
                "season": SEASON,
                "gameId": game_id,
                "playerId": pid,
                "teamId": nba_team,
                "week": 8 if game_id == "gIn" else WEEK,
                "forecastBasis": "assumes_playing",
                "drawCount": cj.DRAW_COUNT,
                "support": spec,
                "note": ("provisional week 8; verified week 9 correction moved in"
                         if game_id == "gIn" else
                         "provisional week 9; verified week 10 correction moved out"
                         if game_id == "gCorr" else
                         "provisional week 9 assignment unverified; never counted"
                         if game_id == "gUnv" else None),
            })
            if game_id in final_lines:
                final_name = final_lines[game_id]
                final_line = LINES[final_name]
                final_fpts = float(cj.score_lines_exact([final_line], WEIGHTS)[0])
                finals.append({
                    "playerGameKey": key,
                    "outcomeState": "verified_played",
                    "finalRevision": "rev-1",
                    "verified": True,
                    "boxScore": {field: int(final_line[field])
                                 for field in cj.COUNT_FIELDS},
                    "minutes": float(final_line["min"]),
                    "fpts": final_fpts,
                    "knownFrom": "2026-12-20T08:00:00Z",
                })

    # Verify final declarations match exact rescoring.
    final_by_key = {item["playerGameKey"]: item for item in finals}
    for item in finals:
        exact = cj.score_counts_exact(item["boxScore"], item["minutes"], WEIGHTS)
        assert abs(exact - item["fpts"]) <= 1e-12

    # -- settled scores from verified finals -------------------------------
    matchup_defs = [
        {"matchupId": "matchup-1", "leagueId": LEAGUE, "season": SEASON,
         "week": WEEK, "homeRosterId": "teamA", "awayRosterId": "teamB",
         "description": "audit matchup: shared opponents, one-game weeks, bench-in-pool, settled slot, schedule corrections",
         "settledSlots": {"home": [], "away": []}},
        {"matchupId": "matchup-2", "leagueId": LEAGUE, "season": SEASON,
         "week": WEEK, "homeRosterId": "teamC", "awayRosterId": "teamD",
         "description": "deterministic tie matchup: equal fixed and open totals on every draw",
         "settledSlots": {"home": [], "away": []}},
    ]
    settled_expected = {}
    for matchup in matchup_defs:
        mid = matchup["matchupId"]
        settled_expected[mid] = {}
        for side in ("home", "away"):
            entries = []
            fixed = 0.0
            for raw in SETTLED[mid][side]:
                key = f"{SEASON}|{raw['gameId']}|{raw['playerId']}"
                final = final_by_key[key]
                entries.append({
                    "slotName": raw["slotName"],
                    "playerId": raw["playerId"],
                    "gameId": raw["gameId"],
                    "settledScore": final["fpts"],
                    "settledSource": raw["settledSource"],
                    "finalRevision": raw["finalRevision"],
                })
                fixed += final["fpts"]
            matchup["settledSlots"][side] = entries
            settled_expected[mid][side] = round(fixed, 6)

    # -- rotating expected lineup assignments ------------------------------
    # Deterministic optimal assignments produced by the roster-wide
    # maximum-weight assignment (selected player sets are unique optima;
    # a few slots admit equivalent alternative placements).
    expected_assignments = {
        "matchup-1": {
            "home": {"PG": "pA_G", "SG": "pA_SG", "SF": "pA_SF", "PF": "pA_B2",
                     "G": "pA_PG", "F": "pA_UTIL", "UTIL": "pA_B1"},
            "away": {"PG": "pB_PG", "SG": "pB_SG", "SF": "pB_SF", "PF": "pB_B1",
                     "G": "pB_UTIL", "F": "pB_PF", "UTIL": "pB_F"},
        },
        "matchup-2": {
            "home": {"SG": "pC_SG", "SF": "pC_SF", "PF": "pC_F",
                     "G": "pC_G", "F": "pC_UTIL", "UTIL": "pC_PF"},
            "away": {"SG": "pD_SG", "SF": "pD_SF", "PF": "pD_F",
                     "G": "pD_G", "F": "pD_UTIL", "UTIL": "pD_PF"},
        },
    }
    tie_total = round(
        settled_expected["matchup-2"]["home"]
        + sum(scores[name] for name in
              ("L24", "L20", "L16", "L22", "L18", "L14")), 6)
    assert abs(tie_total - settled_expected["matchup-2"]["away"] - sum(
        scores[name] for name in ("L24", "L20", "L16", "L22", "L18", "L14"))) < 1e-9

    # -- decision log ------------------------------------------------------
    decisions_payload = []
    decision_expected = {}
    key_by_game_player = {(raw["gameId"], raw["playerId"]): raw["playerGameKey"]
                          for raw in player_games}
    for (decision_id, player_id, roster_id, raw_games, selected_games,
         score_spec, note) in DECISIONS:
        if score_spec[0] == "line":
            score_to_beat = round(scores[score_spec[1]], 6)
        else:
            score_to_beat = round(scores[score_spec[1]] + float(score_spec[2]), 6)
        # selected game draws for exact independent probability
        games_for_probability = []
        per_game_odds = []
        for game_id in selected_games:
            key = key_by_game_player[(game_id, player_id)]
            draws = by_key_draws[key]
            games_for_probability.append({"gameId": game_id, "draws": draws["fpts"]})
            p_single = float(cj.weekly.strict_beat_probability(
                [{"gameId": game_id, "draws": draws["fpts"]}], score_to_beat))
            per_game_odds.append({
                "gameId": game_id,
                "forecastId": f"{decision_id}-{game_id}",
                "forecastBasis": "assumes_playing",
                "pBeatsScoreIfPlays": round(p_single, 8),
            })
        p_selected = float(cj.weekly.strict_beat_probability(
            games_for_probability, score_to_beat))
        actual_values = []
        for game_id in selected_games:
            final = final_by_key.get(key_by_game_player[(game_id, player_id)])
            if final is not None:
                actual_values.append(final["fpts"])
        actual_high = max(actual_values) if actual_values else None
        realized_beat = bool(actual_high is not None and actual_high > score_to_beat)
        tie_at = bool(actual_high is not None and abs(actual_high - score_to_beat) <= 1e-12)
        decisions_payload.append({
            "decisionId": decision_id,
            "leagueId": LEAGUE,
            "rosterId": roster_id,
            "playerId": player_id,
            "week": WEEK,
            "decisionAt": "2026-12-14T12:00:00+00:00",
            "deadline": "2026-12-20T23:00:00+00:00",
            "scoreToBeat": score_to_beat,
            "gameIds": list(raw_games),
            "odds": {
                "selectedGameIds": list(selected_games),
                "pBeatsScoreIfPlaysSelectedGames": round(p_selected, 8),
                "games": per_game_odds,
            },
            "issuedAt": "2026-12-14T12:00:00+00:00",
            "forecastIssuedAt": "2026-12-14T12:00:00+00:00",
            "modelVersion": "fixture-weekly-1",
            "scoringVersion": pc.SCORING_REVISION,
            "gradeStatus": "graded",
            "result": {
                "outcome": ("beat" if realized_beat else
                            "tie_not_beat" if tie_at else "miss"),
                "actualWeeklyHigh": actual_high,
                "realizedBeat": realized_beat,
                "tieAtScoreToBeat": tie_at,
            },
            "note": note,
        })
        decision_expected[decision_id] = {
            "scoreToBeat": score_to_beat,
            "selectedGameIds": list(selected_games),
            "rawRequestedGameIds": list(raw_games),
            "pBeatsIndependentExact": round(p_selected, 8),
            "actualWeeklyHigh": actual_high,
            "realizedBeat": realized_beat,
            "tieAtScoreToBeat": tie_at,
        }

    # -- rotation stub (II.5-shaped identity/independent) ------------------
    stub_games = defaultdict(list)
    for (pid, roster_id, nba_team, positions, bench, games, supports,
         final_lines) in PLAYERS:
        for game_id in games:
            key = f"{SEASON}|{game_id}|{pid}"
            draws = by_key_draws[key]
            stub_games[(game_id, nba_team)].append({
                "playerId": pid,
                "playerGameKey": key,
                "minutes": [round(float(value), 6) for value in draws["minutes"]],
                "fpts": [round(float(value), 6) for value in draws["fpts"]],
                "asIssuedMedianMinutes": round(float(__import__("numpy").median(draws["minutes"])), 6),
                "asIssuedMedianFpts": round(float(__import__("numpy").median(draws["fpts"])), 6),
                "eligible": True,
                "status": "active",
            })
    opponent = {}
    for game in GAMES:
        opponent.setdefault((game["gameId"], game["homeTeamId"]), game["awayTeamId"])
        opponent.setdefault((game["gameId"], game["awayTeamId"]), game["homeTeamId"])
    stub_team_games = []
    for (game_id, team_id), entries in sorted(stub_games.items()):
        stub_team_games.append({
            "teamGameId": f"{SEASON}|{game_id}|{team_id}",
            "season": SEASON,
            "gameId": game_id,
            "team": team_id,
            "opponent": opponent.get((game_id, team_id)),
            "targetDate": next(game["date"] for game in GAMES if game["gameId"] == game_id),
            "drawCount": cj.DRAW_COUNT,
            "drawIds": list(range(cj.DRAW_COUNT)),
            "identityDraws": True,
            "players": entries,
        })
    rotation_stub = {
        "fixtureVersion": cj.ROTATION_STUB_VERSION,
        "fixtureId": "prospective-2027-rotation-stub-1",
        "source": "stub_identity_independent",
        "notes": (
            "Identity/independent feasible-team stub for Part II.6: every "
            "player-game's 320 draws are identical to the weekly fixture's "
            "as-issued marginals in as-issued order (independent order, no "
            "team budget enforced). It exercises the II.5 join interface only "
            "and is never reported as real feasible-rotation evidence. The "
            "real fixture under model/fixtures/prospective-2027/rotation/ "
            "replaces it when it covers these playerGameKeys."),
        "drawCount": cj.DRAW_COUNT,
        "teamGames": stub_team_games,
    }

    # -- fixture payload ---------------------------------------------------
    fixture = {
        "fixtureVersion": cj.FIXTURE_VERSION,
        "fixtureId": "prospective-2027-weekly-fixture-1",
        "description": (
            "Synthetic Part II.6 weekly matchup/lineup complete-line fixture: "
            "shared opponents, cross-game role persistence, one-game weeks, "
            "restrictive slot + flex assignment including bench players, a "
            "verified settled slot per side, schedule corrections moved in/"
            "out and an unverified assignment, strict-beat/tie decisions and "
            "a deterministic tie matchup. Not real evidence."),
        "evidenceRole": "fixture",
        "diagnostic": True,
        "labels": {
            "activationAllowed": False,
            "authoritative": False,
            "isFixture": True,
            "syntheticOnly": True,
        },
        "scoring": {
            "league": LEAGUE,
            "scoringRevision": pc.SCORING_REVISION,
            "weights": {key: float(value) for key, value in WEIGHTS.items()},
        },
        "thresholds": list(pc.THRESHOLDS),
        "lineupRules": {
            "slots": SLOTS,
            "benchSlots": 3,
            "selectionStatistic": "as_issued_weekly_high_median",
            "description": (
                "Roster-wide maximum-weight assignment from as-issued medians; "
                "restrictive PG/SG/SF/PF/C slots, flex G/F, UTIL; bench players "
                "are eligible for open slots; each player at most once."),
        },
        "schedule": {
            "scheduleVersion": "weekly-fixture-schedule-1",
            "knownFrom": "2026-12-14T00:00:00Z",
            "boundaries": [
                {"leagueId": LEAGUE, "season": SEASON, "week": 8,
                 "startAt": "2026-12-07T00:00:00Z", "endAt": "2026-12-14T00:00:00Z",
                 "source": "fixture_nba_week_calendar", "verified": True},
                {"leagueId": LEAGUE, "season": SEASON, "week": 9,
                 "startAt": "2026-12-14T00:00:00Z", "endAt": "2026-12-21T00:00:00Z",
                 "source": "fixture_nba_week_calendar", "verified": True},
                {"leagueId": LEAGUE, "season": SEASON, "week": 10,
                 "startAt": "2026-12-21T00:00:00Z", "endAt": "2026-12-28T00:00:00Z",
                 "source": "fixture_nba_week_calendar", "verified": True},
            ],
            "games": GAMES,
        },
        "rosters": {roster_id: {"rosterId": roster_id, "teamName": roster_id,
                                "players": order}
                    for roster_id, order in ROSTER_ORDER.items()},
        "players": players,
        "matchups": matchup_defs,
        "playerGames": player_games,
        "finals": finals,
    }

    # -- expected.json -----------------------------------------------------
    expected = {
        "fixtureId": fixture["fixtureId"],
        "note": "Hand-audited expectations; generated from the declared lines and supports.",
        "lineScores": {name: round(value, 6) for name, value in sorted(scores.items())},
        "handCheckedLineScores": {"L10": 9.4, "L18": 17.3, "L32": 31.9},
        "lineupAssignments": expected_assignments,
        "settledScores": settled_expected,
        "tieMatchup": {
            "matchupId": "matchup-2",
            "homeTotalEveryDraw": tie_total,
            "awayTotalEveryDraw": tie_total,
            "expectedHomeWin": 0.0,
            "expectedAwayWin": 0.0,
            "expectedTie": 1.0,
        },
        "schedule": {
            "countedGames": {
                "pA_PG": ["g2"],
                "pA_PF": ["g2"],
                "pA_C": ["g2"],
                "pB_PF": ["g1", "g3"],
                "pB_C": ["g4"],
                "pB_G": ["g3", "g4", "gIn"],
                "pA_SF": ["g1", "g2"],
            },
            "expectedExclusions": {
                "pA_PF": [{"gameId": "gUnv", "reason": "schedule_unverified"}],
                "pB_PF": [{"gameId": "gCorr", "reason": "schedule_correction_out"}],
            },
            "expectedCorrectionsIn": {
                "pB_G": ["gIn"], "pB_F": ["gIn"], "pB_UTIL": ["gIn"],
                "pB_B1": ["gIn"], "pB_B3": ["gIn"],
            },
        },
        "oneGameWeeks": {
            "players": ["pA_PG", "pA_PF", "pA_B2", "pA_C", "pB_C",
                        "pC_PG", "pC_PF", "pC_F", "pC_UTIL", "pC_B2", "pC_B3",
                        "pD_PG", "pD_PF", "pD_F", "pD_UTIL", "pD_B2", "pD_B3"],
        },
        "decisions": decision_expected,
        "settledSlotBehavior": {
            "pA_C": {"settledScore": round(scores["L24"], 6), "openPool": False},
            "pB_C": {"settledScore": round(scores["L24"], 6), "openPool": False},
        },
        "strictBeatExamples": {
            "twoGameL18L24AtL18": 0.75,
            "twoGameL18L32AtL18": 0.75,
            "twoGameL18L32AtL32": 0.0,
            "singleGameL18L24AtL18": 0.5,
            "singleGameL18L24AtL24": 0.0,
        },
    }

    (OUT / "weekly-fixture.json").write_text(
        json.dumps(fixture, indent=1) + "\n", encoding="utf-8")
    (OUT / "schedule.json").write_text(
        json.dumps(fixture["schedule"], indent=1) + "\n", encoding="utf-8")
    (OUT / "decision-log.json").write_text(
        json.dumps({"decisions": decisions_payload}, indent=1) + "\n",
        encoding="utf-8")
    (OUT / "rotation-stub.json").write_text(
        json.dumps(rotation_stub, indent=1) + "\n", encoding="utf-8")
    expected["fixtureSha256"] = cj.sha256_file(OUT / "weekly-fixture.json")
    expected["decisionLogSha256"] = cj.sha256_file(OUT / "decision-log.json")
    expected["rotationStubSha256"] = cj.sha256_file(OUT / "rotation-stub.json")
    (OUT / "expected.json").write_text(
        json.dumps(expected, indent=1) + "\n", encoding="utf-8")
    files = ["weekly-fixture.json", "schedule.json", "decision-log.json",
             "rotation-stub.json", "expected.json"]
    sums = "".join(f"{cj.sha256_file(OUT / name)}  {name}\n" for name in files)
    (OUT / "SHA256SUMS").write_text(sums, encoding="utf-8")
    (OUT / "README.md").write_text(
        "# Weekly matchup and lineup fixture (Part II.6)\n\n"
        "Synthetic contract fixture; **not real evidence**. See\n"
        "`implementation/part-2-task-6-joint-weekly-*.md` and\n"
        "`implementation/prospective-2027/part-2-task-6/handoff.md`.\n\n"
        "Files:\n"
        "- `weekly-fixture.json`: 4 teams (teamA/teamB = audit matchup,\n"
        "  teamC/teamD = deterministic tie matchup), 45 players, week-9 verified\n"
        "  schedule with a verified correction moved in (`gIn`), moved out\n"
        "  (`gCorr`) and an unverified assignment (`gUnv`), complete-line\n"
        "  supports, verified finals and one settled slot per side.\n"
        "- `schedule.json`: the fixture's verified schedule (same object as\n"
        "  `weekly-fixture.json.schedule`); validates through\n"
        "  `model.weekly.schedule_fixture`.\n"
        "- `decision-log.json`: Lock-In decision records validated through\n"
        "  `model.weekly.decisions_fixture` (strict beats, ties that do not\n"
        "  beat, one-game week, schedule-corrected game set).\n"
        "- `rotation-stub.json`: identity/independent II.5-shaped feasible-team\n"
        "  stub; replaced by `model/fixtures/prospective-2027/rotation/` when\n"
        "  that fixture covers these player-games.\n"
        "- `expected.json`: hand-audited expectations.\n"
        "- `SHA256SUMS`: file hashes.\n\n"
        "Rebuild: `PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 "
        "model/.venv/bin/python implementation/prospective-2027/part-2-task-6/"
        "build_fixture.py`.\n",
        encoding="utf-8")
    print(json.dumps({
        "fixtureSha256": expected["fixtureSha256"],
        "decisionLogSha256": expected["decisionLogSha256"],
        "rotationStubSha256": expected["rotationStubSha256"],
        "playerGames": len(player_games),
        "players": len(players),
        "finals": len(finals),
        "decisions": len(decisions_payload),
        "lineScores": expected["lineScores"],
        "tieTotal": tie_total,
    }, indent=1))


if __name__ == "__main__":
    main()
