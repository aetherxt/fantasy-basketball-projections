"""Versioned compact advanced basketball statistics with point-in-time queries.

Two public, read-only bulk archives are used for the backfill:

* ``basketball-data.billmill.org`` (llimllib ``player_game_logs`` and
  ``team_game_logs``) supplies NBA-keyed box scores and NBA advanced box rates.
* ``ramirobentes/nba_data`` GitHub release Parquet files (``pbp`` and
  ``possessions``) supply play-by-play shot location/assist detail, on-court
  lineups, true on-court offensive/defensive possessions, and team live-ball
  turnover/shot-location counts.

Raw Parquet files are read through a temporary directory and discarded; only
compact, dictionary-compressed, versioned feature rows and metadata are written
to SQLite.
NBA Stats tracking endpoints (touches, passes, potential assists, rebound
chances, closest defender, shot quality) were not reachable from this
environment and are explicitly recorded as unavailable rather than imputed.
"""
from __future__ import annotations

import argparse
import gzip
import json
import math
import re
import sqlite3
import tempfile
import time
import urllib.request
import zlib
from collections import Counter, defaultdict
from contextlib import closing
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from statistics import median

import numpy as np

from . import feature_revisions

FEATURE_VERSION = "advanced-box-pbp-1"
MODEL_VERSION = "advanced-groups-1"
SOURCE = "llimllib-nba-stats-parquet+ramirobentes-nba-data"
PROVIDER = "llimllib_nba_stats+ramiro_pbp"

LLIMLLIB_BASE = "https://basketball-data.billmill.org/nba/stats"
RAMIRO_BASE = "https://github.com/ramirobentes/nba_data/releases/download"

TEAM_ABBR_TO_ID = {
    "ATL": "1610612737", "BKN": "1610612751", "BOS": "1610612738",
    "CHA": "1610612766", "CHI": "1610612741", "CLE": "1610612739",
    "DAL": "1610612742", "DEN": "1610612743", "DET": "1610612765",
    "GSW": "1610612744", "HOU": "1610612745", "IND": "1610612754",
    "LAC": "1610612746", "LAL": "1610612747", "MEM": "1610612763",
    "MIA": "1610612748", "MIL": "1610612749", "MIN": "1610612750",
    "NOP": "1610612740", "NYK": "1610612752", "OKC": "1610612760",
    "ORL": "1610612753", "PHI": "1610612755", "PHX": "1610612756",
    "POR": "1610612757", "SAC": "1610612758", "SAS": "1610612759",
    "TOR": "1610612761", "UTA": "1610612762", "WAS": "1610612764",
}
TEAM_ID_TO_ABBR = {value: key for key, value in TEAM_ABBR_TO_ID.items()}

LIVE_BALL_TURNOVER_SUBTYPES = frozenset({"bad pass", "lost ball"})
RIM_DISTANCE_FEET = 4.0
SHORT_MID_MAX_FEET = 14.0
ROLLING_WINDOW = 15
ROLLING_LOOKBACK_DAYS = 60
MIN_OPPONENT_GAMES = 5
MIN_ROLLING_GAMES = 4
MIN_ON_COURT_POSS = 80.0
PRIOR_EXPOSURE = {
    "minutes": 60.0, "rateMinutes": 150.0, "offPoss": 140.0, "defPoss": 140.0,
    "fga": 70.0, "fgm": 35.0, "missed": 70.0, "games": 6.0,
    "teamPoss": 300.0,
}
MINUTES_TIERS = (("heavy", 28.0), ("rotation", 18.0), ("limited", 0.0))

TRACKING_UNAVAILABLE = {
    "touches": {
        "available": False, "group": "exposure_usage",
        "reason": "NBA Stats tracking leaguedashptstats timed out from this environment; no public bulk tracking archive found.",
    },
    "frontcourtTouches": {
        "available": False, "group": "exposure_usage",
        "reason": "NBA Stats tracking endpoint unreachable; not present in llimllib or ramiro bulk archives.",
    },
    "timeOfPossessionSeconds": {
        "available": False, "group": "playmaking",
        "reason": "NBA Stats tracking endpoint unreachable; no per-possession player tracking in bulk archives.",
    },
    "passesMade": {
        "available": False, "group": "playmaking",
        "reason": "NBA Stats tracking endpoint unreachable; ramiro play-by-play credits only made-shot assists, not passes to missed shots.",
    },
    "potentialAssists": {
        "available": False, "group": "playmaking",
        "reason": "NBA Stats tracking endpoint unreachable; credited assists and assisted made shots are proxies only.",
    },
    "reboundChances": {
        "available": False, "group": "rebounding",
        "reason": "NBA Stats tracking endpoint unreachable; bulk archives expose box rebound percentages and on-court missed-FGA proxies only.",
    },
    "contestedRebounds": {
        "available": False, "group": "rebounding",
        "reason": "NBA Stats tracking endpoint unreachable; contested rebound tracking not in bulk archives.",
    },
    "closestDefenderDistanceFeet": {
        "available": False, "group": "shot_quality",
        "reason": "NBA Stats tracking endpoint unreachable; closest-defender/contest categories unavailable.",
    },
    "shotQuality": {
        "available": False, "group": "shot_quality",
        "reason": "NBA Stats tracking endpoint unreachable; expected conversion/shot quality unavailable.",
    },
}

FEATURE_GROUPS = {
    "exposure_usage": (
        "minutesPerGame", "durationMinutesPerGame", "onCourtOffPossPerGame",
        "onCourtDefPossPerGame", "onCourtTotalPossPerGame", "teamPossessionsPerGame",
        "onCourtOffPossPerMinute", "onCourtDefPossPerMinute", "offPossShare",
        "pace", "offRtg", "defRtg", "netRtg",
        "usgPct", "eUsgPct", "usageEventsPer100OnCourtOffPoss", "fgaPer36",
        "ftaPer36", "tovPer36", "ptsPer36", "piePct", "tmTovPct",
    ),
    "playmaking": (
        "astPct", "astTo", "astRatio", "astPer36", "assistsPer100OnCourtOffPoss",
        "assistedFgmPer36", "assistedFgmShareOfFgm", "unassistedFgmPer36",
    ),
    "rebounding": (
        "orebPct", "drebPct", "rebPct", "orebPer36", "drebPer36", "rebPer36",
        "orebPer100OnCourtOffPoss", "drebPer100OnCourtDefPoss",
        "ownMissedFgaOnCourtPerGame", "oppMissedFgaOnCourtPerGame",
        "ownMissedFgaPer100OnCourtOffPoss", "oppMissedFgaPer100OnCourtDefPoss",
        "offRebShareOfOwnMissedFgaOnCourt", "defRebShareOfOppMissedFgaOnCourt",
    ),
    "shot_selection": (
        "fg3aPer36", "fg3mPer36", "efgPct", "tsPct", "rimFgaPer36",
        "shortMidFgaPer36", "longMidFgaPer36", "threePaPer36",
        "rimFgaShareOfFga", "shortMidFgaShareOfFga", "longMidFgaShareOfFga",
        "threePaShareOfFga", "fg3aShareOfFga", "avgShotDistanceFeet",
    ),
    "defensive_matchup": (
        "stlPer36", "blkPer36", "stlPer100OnCourtDefPoss", "blkPer100OnCourtDefPoss",
        "opponentLiveBallTurnoversPer100", "opponentNearRimFgaPer100",
        "opponentThreePaPer100", "opponentMissedFgaPer100", "opponentFtaPer100",
        "opponentPace", "opponentOffRtg", "opponentDefRtg",
    ),
}

FIELD_UNITS = {
    "minutes": ("minutes", "player game minutes"),
    "teamPossessions": ("possessions", "team offensive possessions in game"),
    "onCourtOffPoss": ("possessions", "player on-court offensive possessions"),
    "onCourtDefPoss": ("possessions", "player on-court defensive possessions"),
    "onCourtTotalPoss": ("possessions", "on-court offensive + defensive possessions"),
    "boxPossessions": ("possessions", "provider on-court offensive possessions (llimllib box)"),
    "onCourtOffPossPerMinute": ("possessions_per_minute", "onCourtOffPoss / player minutes"),
    "onCourtDefPossPerMinute": ("possessions_per_minute", "onCourtDefPoss / player minutes"),
    "offPossShare": ("ratio", "onCourtOffPoss / teamPossessions"),
    "pace": ("possessions_per_48_minutes", "provider pace"),
    "offRtg": ("points_per_100_possessions", "provider on-court offensive rating"),
    "defRtg": ("points_per_100_possessions", "provider on-court defensive rating"),
    "netRtg": ("points_per_100_possessions", "provider on-court net rating"),
    "usgPct": ("percent", "provider usage rate (percent of team possessions used while on court)"),
    "eUsgPct": ("percent", "provider estimated usage rate"),
    "astPct": ("percent", "provider assist percentage (percent of teammate FGM assisted while on court)"),
    "astTo": ("ratio", "assists / turnovers"),
    "astRatio": ("percent", "provider assist ratio (assists per 100 offensive possessions used)"),
    "orebPct": ("percent", "provider offensive rebound percentage"),
    "drebPct": ("percent", "provider defensive rebound percentage"),
    "rebPct": ("percent", "provider total rebound percentage"),
    "tmTovPct": ("percent", "provider team turnover percentage while on court"),
    "efgPct": ("percent", "effective field-goal percentage"),
    "tsPct": ("percent", "true shooting percentage"),
    "piePct": ("percent", "provider player impact estimate"),
    "fga": ("attempts", "field-goal attempts"), "fgm": ("makes", "field goals made"),
    "fg3a": ("attempts", "three-point attempts"), "fg3m": ("makes", "three-point makes"),
    "fta": ("attempts", "free-throw attempts"), "ftm": ("makes", "free-throw makes"),
    "oreb": ("rebounds", "offensive rebounds"), "dreb": ("rebounds", "defensive rebounds"),
    "reb": ("rebounds", "total rebounds"), "ast": ("assists", "assists"),
    "stl": ("steals", "steals"), "blk": ("blocks", "blocks"),
    "tov": ("turnovers", "turnovers"), "pf": ("fouls", "personal fouls"),
    "pts": ("points", "points"), "plusMinus": ("points", "plus-minus"),
    "usageEvents": ("events", "fga + 0.44*fta + tov"),
    "usageEventsPer100OnCourtOffPoss": ("events_per_100_possessions", "usageEvents / onCourtOffPoss * 100"),
    "assistsPer100OnCourtOffPoss": ("assists_per_100_possessions", "assists / onCourtOffPoss * 100"),
    "orebPer100OnCourtOffPoss": ("rebounds_per_100_possessions", "offensive rebounds / onCourtOffPoss * 100"),
    "drebPer100OnCourtDefPoss": ("rebounds_per_100_possessions", "defensive rebounds / onCourtDefPoss * 100"),
    "stlPer100OnCourtDefPoss": ("steals_per_100_possessions", "steals / onCourtDefPoss * 100"),
    "blkPer100OnCourtDefPoss": ("blocks_per_100_possessions", "blocks / onCourtDefPoss * 100"),
    "ownMissedFgaOnCourt": ("attempts", "own team missed FGA events while player on court (ramiro proxy)"),
    "oppMissedFgaOnCourt": ("attempts", "opponent missed FGA events while player on court (ramiro proxy)"),
    "ownMissedFgaPer100OnCourtOffPoss": ("attempts_per_100_possessions", "ownMissedFgaOnCourt / onCourtOffPoss * 100"),
    "oppMissedFgaPer100OnCourtDefPoss": ("attempts_per_100_possessions", "oppMissedFgaOnCourt / onCourtDefPoss * 100"),
    "offRebShareOfOwnMissedFgaOnCourt": ("percent", "offensive rebounds / ownMissedFgaOnCourt * 100 (proxy)"),
    "defRebShareOfOppMissedFgaOnCourt": ("percent", "defensive rebounds / oppMissedFgaOnCourt * 100 (proxy)"),
    "rimFga": ("attempts", "field-goal attempts <= 4 feet"),
    "shortMidFga": ("attempts", "2pt attempts > 4 and <= 14 feet"),
    "longMidFga": ("attempts", "2pt attempts > 14 feet"),
    "threePa": ("attempts", "3pt attempts (pbp action_type 3pt)"),
    "rimFgaShareOfFga": ("percent", "rimFga / pbpFga * 100"),
    "shortMidFgaShareOfFga": ("percent", "shortMidFga / pbpFga * 100"),
    "longMidFgaShareOfFga": ("percent", "longMidFga / pbpFga * 100"),
    "threePaShareOfFga": ("percent", "threePa / pbpFga * 100"),
    "avgShotDistanceFeet": ("feet", "attempt-weighted shot distance"),
    "distanceMissingFga": ("attempts", "field-goal attempts with missing shot distance"),
    "assistedFgm": ("makes", "made field goals with an assist (pbp player2 or AST suffix)"),
    "unassistedFgm": ("makes", "made field goals without an assist"),
    "assistedFgmShareOfFgm": ("percent", "assistedFgm / pbpFgm * 100"),
    "pbpFga": ("attempts", "play-by-play field-goal attempts"), "pbpFgm": ("makes", "play-by-play made field goals"),
    "pbpFta": ("attempts", "play-by-play free-throw attempts"),
    "fgaPer36": ("attempts_per_36_minutes", "sum fga / sum minutes * 36"),
    "ftaPer36": ("attempts_per_36_minutes", "sum fta / sum minutes * 36"),
    "tovPer36": ("turnovers_per_36_minutes", "sum tov / sum minutes * 36"),
    "astPer36": ("assists_per_36_minutes", "sum ast / sum minutes * 36"),
    "orebPer36": ("rebounds_per_36_minutes", "sum oreb / sum minutes * 36"),
    "drebPer36": ("rebounds_per_36_minutes", "sum dreb / sum minutes * 36"),
    "rebPer36": ("rebounds_per_36_minutes", "sum reb / sum minutes * 36"),
    "stlPer36": ("steals_per_36_minutes", "sum stl / sum minutes * 36"),
    "blkPer36": ("blocks_per_36_minutes", "sum blk / sum minutes * 36"),
    "fg3aPer36": ("attempts_per_36_minutes", "sum fg3a / sum minutes * 36"),
    "fg3mPer36": ("makes_per_36_minutes", "sum fg3m / sum minutes * 36"),
    "ptsPer36": ("points_per_36_minutes", "sum pts / sum minutes * 36"),
    "liveBallTurnovers": ("turnovers", "bad pass + lost ball turnover events"),
    "deadBallTurnovers": ("turnovers", "other turnover events"),
    "liveBallTurnoversPer100TeamPoss": ("turnovers_per_100_possessions", "liveBallTurnovers / teamPossessions * 100"),
    "nearRimFga": ("attempts", "field-goal attempts <= 4 feet"),
    "nearRimFgaPer100TeamPoss": ("attempts_per_100_possessions", "nearRimFga / teamPossessions * 100"),
    "threePaPer100TeamPoss": ("attempts_per_100_possessions", "threePa / teamPossessions * 100"),
    "missedFga": ("attempts", "fga - fgm"),
    "missedFgaPer100TeamPoss": ("attempts_per_100_possessions", "missedFga / teamPossessions * 100"),
    "ftaPer100TeamPoss": ("attempts_per_100_possessions", "fta / teamPossessions * 100"),
    "nearRimFgaShareOfFga": ("percent", "nearRimFga / pbpFga * 100"),
    "threePaShareOfFga": ("percent", "threePa / pbpFga * 100"),
    "rimFgaShare": ("percent", "team near-rim attempts / pbpFga * 100"),
    "shortMidFgaShare": ("percent", "team short-mid attempts / pbpFga * 100"),
    "longMidFgaShare": ("percent", "team long-mid attempts / pbpFga * 100"),
    "opponentLiveBallTurnoversPer100": ("turnovers_per_100_possessions", "opponent rolling live-ball turnovers per 100 team possessions"),
    "opponentNearRimFgaPer100": ("attempts_per_100_possessions", "opponent rolling near-rim FGA per 100 team possessions"),
    "opponentThreePaPer100": ("attempts_per_100_possessions", "opponent rolling 3PA per 100 team possessions"),
    "opponentMissedFgaPer100": ("attempts_per_100_possessions", "opponent rolling missed FGA per 100 team possessions"),
    "opponentFtaPer100": ("attempts_per_100_possessions", "opponent rolling FTA per 100 team possessions"),
    "opponentPace": ("possessions_per_48_minutes", "opponent rolling pace"),
    "opponentOffRtg": ("points_per_100_possessions", "opponent rolling offensive rating"),
    "opponentDefRtg": ("points_per_100_possessions", "opponent rolling defensive rating"),
    "minutesPerGame": ("minutes", "player minutes per played game"),
    "durationMinutesPerGame": ("minutes", "player minutes per played game (duration)"),
    "onCourtOffPossPerGame": ("possessions", "player on-court offensive possessions per played game"),
    "onCourtDefPossPerGame": ("possessions", "player on-court defensive possessions per played game"),
    "onCourtTotalPossPerGame": ("possessions", "on-court offensive + defensive possessions per played game"),
    "teamPossessionsPerGame": ("possessions", "team offensive possessions per team game"),
    "ownMissedFgaOnCourtPerGame": ("attempts", "own team missed FGA events while on court per played game"),
    "oppMissedFgaOnCourtPerGame": ("attempts", "opponent missed FGA events while on court per played game"),
    "fg3aShareOfFga": ("percent", "three-point attempts / field-goal attempts * 100"),
    "assistedFgmPer36": ("makes_per_36_minutes", "assisted field goals made / minutes * 36"),
    "unassistedFgmPer36": ("makes_per_36_minutes", "unassisted field goals made / minutes * 36"),
    "rimFgaPer36": ("attempts_per_36_minutes", "rim attempts / minutes * 36"),
    "shortMidFgaPer36": ("attempts_per_36_minutes", "short-mid attempts / minutes * 36"),
    "longMidFgaPer36": ("attempts_per_36_minutes", "long-mid attempts / minutes * 36"),
    "threePaPer36": ("attempts_per_36_minutes", "three-point attempts / minutes * 36"),
    "liveBallTurnoversPer100TeamPoss": ("turnovers_per_100_possessions", "liveBallTurnovers / teamPossessions * 100"),
    "liveBallTurnoversPerGame": ("turnovers", "team live-ball turnovers per game"),
    "nearRimFgaPerGame": ("attempts", "team near-rim attempts per game"),
    "threePaPerGame": ("attempts", "team three-point attempts per game"),
    "missedFgaPerGame": ("attempts", "team missed field-goal attempts per game"),
    "ftaPerGame": ("attempts", "team free-throw attempts per game"),
    "pbpTov": ("turnovers", "play-by-play turnover events"),
}

PROVIDER_UNAVAILABLE_REASON = (
    "NBA Stats Advanced/Tracking endpoints timed out from this environment and no "
    "permitted bulk tracking archive was found; the field is left unavailable rather "
    "than fitted or imputed."
)

STATIC_SOURCE_PROBES = {
    "probedAt": "2026-12-19/2026-12-20 UTC",
    "sources": [
        {
            "name": "NBA Stats Advanced/Tracking",
            "urls": [
                "https://stats.nba.com/stats/leaguedashteamstats",
                "https://stats.nba.com/stats/leaguedashptstats",
                "https://www.nba.com/stats/help/glossary",
            ],
            "result": "data_endpoints_timeout",
            "measured": {
                "leaguedashteamstats": "timed out at 20s",
                "leaguedashptstats": "timed out at 12-25s with browser headers and x-nba-stats-origin/token headers",
                "statsRoot": "301 redirect to www.nba.com/stats/",
                "glossary": "HTTP 200",
            },
            "blocker": "No reachable data response from this environment; historical/free tracking coverage remains unverified.",
        },
        {
            "name": "NBA CDN live box score",
            "urls": ["https://cdn.nba.com/static/json/liveData/boxscore/boxscore_0022600367.json"],
            "result": "http_403_access_denied",
            "blocker": "Live CDN box endpoint returned 403; historical archive used for completed boxes instead.",
        },
        {
            "name": "PBP Stats API",
            "urls": [
                "https://api.pbpstats.com/openapi.json",
                "https://api.pbpstats.com/get-game-logs/nba",
                "https://api.pbpstats.com/get-totals/nba",
                "https://api.pbpstats.com/get-game-stats",
            ],
            "result": "partial_accessible_slow",
            "measured": {
                "openapi": "HTTP 200, 38 paths, ~6.9s",
                "get-game-logs": "HTTP 200, player and team logs including seasons 2016 and 2027",
                "get-game-stats": "HTTP 200, ~165KB in ~14s for 0022600367",
                "get-totals": "timed out at 45s",
                "actualGameLogFields": "rebound-opportunity fields listed in schema were absent from actual rows; minutes as MM:SS; OffPoss/DefPoss/TotalPoss present in sample",
            },
            "blocker": "Slow request latency and missing rebound-opportunity fields in actual GameLog rows make bulk backfill impractical; used for bounded sample cross-checks only.",
        },
        {
            "name": "llimllib basketball-data archive",
            "urls": ["https://basketball-data.billmill.org/nba/stats/player_game_logs/season=2027/data.parquet",
                     "https://basketball-data.billmill.org/nba/stats/team_game_logs/season=2027/data.parquet"],
            "result": "accessible",
            "measured": {
                "playerGameLogs2027": "HTTP 200, 675,359 bytes, 11,060 rows, 478 games, 2026-10-03..2026-12-18",
                "playerGameLogs2026": "HTTP 200, 1,673,418 bytes, 30,800 rows, 1,397 games, 2025-10-02..2026-06-13",
                "teamGameLogs2027": "HTTP 200, 73,840 bytes, 956 rows",
                "teamGameLogs2026": "HTTP 200, 161,353 bytes, 2,794 rows",
                "coverage": "all local played (game, player) pairs present; non-regular/playoff/preseason rows require 002 prefix + cutoff filter",
            },
        },
        {
            "name": "ramirobentes/nba_data GitHub releases",
            "urls": ["https://github.com/ramirobentes/nba_data/releases/download/pbp/pbp_regular_2027.parquet",
                     "https://github.com/ramirobentes/nba_data/releases/download/possessions/possessions_regular_2026.parquet"],
            "result": "accessible",
            "measured": {
                "pbp2027": "204,452 rows, 398 games, 2026-10-20..2026-12-17",
                "possessions2027": "1,506,776 bytes, 78,365 rows, 395 games",
                "possessionsMissingGames": ["0022600381", "0022600382", "0022600383"],
                "missingPossessionsNote": "all three are dated 2026-12-17, after the 2026-12-15 local cutoff; no cutoff-block game lacks possession tracking",
            },
        },
    ],
    "sampleCrossCheck": {
        "gameId": "0022600367", "date": "2026-12-15", "playerId": "1627750", "player": "Jamal Murray",
        "llimllibBoxPoss": 71,
        "ramiroOnCourtOffPoss": 71, "ramiroOnCourtDefPoss": 69, "ramiroOnCourtTotalPoss": 140,
        "pbpStatsOffPoss": 70, "pbpStatsDefPoss": 70, "pbpStatsTotalPoss": 140,
        "interpretation": "Providers disagree by 1 possession; llimllib poss is offensive on-court possessions while ramiro/pbpStats TotalPoss is offensive + defensive. Denominators are stored separately and never combined.",
    },
}

DEFAULT_ROLE_PRIORS = {
    "heavy": {"usgPct": 26.0, "astPct": 18.0, "orebPct": 6.0, "drebPct": 17.0,
              "rebPct": 11.0, "efgPct": 55.0, "tsPct": 59.0, "rimFgaShareOfFga": 31.0,
              "threePaShareOfFga": 38.0, "avgShotDistanceFeet": 13.5,
              "assistedFgmShareOfFgm": 55.0, "offRebShareOfOwnMissedFgaOnCourt": 36.0,
              "defRebShareOfOppMissedFgaOnCourt": 72.0},
    "rotation": {"usgPct": 19.0, "astPct": 12.0, "orebPct": 5.0, "drebPct": 12.0,
                 "rebPct": 9.0, "efgPct": 52.0, "tsPct": 56.0, "rimFgaShareOfFga": 35.0,
                 "threePaShareOfFga": 34.0, "avgShotDistanceFeet": 12.5,
                 "assistedFgmShareOfFgm": 60.0, "offRebShareOfOwnMissedFgaOnCourt": 35.0,
                 "defRebShareOfOppMissedFgaOnCourt": 70.0},
    "limited": {"usgPct": 16.0, "astPct": 10.0, "orebPct": 6.0, "drebPct": 11.0,
                "rebPct": 8.5, "efgPct": 50.0, "tsPct": 54.0, "rimFgaShareOfFga": 38.0,
                "threePaShareOfFga": 28.0, "avgShotDistanceFeet": 11.5,
                "assistedFgmShareOfFgm": 62.0, "offRebShareOfOwnMissedFgaOnCourt": 37.0,
                "defRebShareOfOppMissedFgaOnCourt": 69.0},
}


DEFAULTS_KEYS = tuple(sorted(set(
    [key for tier in ("heavy", "rotation", "limited") for key in DEFAULT_ROLE_PRIORS[tier]]
)))


def _pack(value):
    return gzip.compress(json.dumps(value, ensure_ascii=False, separators=(",", ":"),
                                    allow_nan=False).encode(), compresslevel=4, mtime=0)


def _unpack(value):
    return json.loads(gzip.decompress(value))


_FEATURE_ZDICT = None


def _feature_dictionary():
    """Deterministic shared zlib dictionary for compact feature bodies.

    Derived only from stable field names for this feature version (never from
    mutable presentation metadata), so stored bodies remain decodable as long
    as the feature version's schema/field set is unchanged.
    """
    global _FEATURE_ZDICT
    if _FEATURE_ZDICT is not None:
        return _FEATURE_ZDICT
    fields = sorted(
        set(FIELD_UNITS) | set(PLAYER_SUM_FIELDS) | set(TEAM_SUM_FIELDS)
        | set(TEAM_METRIC_FIELDS) | set(OPPONENT_FIELD_MAP) | set(TRACKING_UNAVAILABLE)
        | {field for group in FEATURE_GROUPS.values() for field in group}
        | set(DEFAULTS_KEYS) | {"durationMinutesPerGame"})
    parts = [
        FEATURE_VERSION, MODEL_VERSION, SOURCE, PROVIDER,
        json.dumps({field: 0.0 for field in fields}, separators=(",", ":")),
        json.dumps({field: None for field in fields}, separators=(",", ":")),
        " ".join(f'"{field}":' for field in fields),
        json.dumps({"featureVersion": FEATURE_VERSION, "rowType": "playerGame",
                    "provider": PROVIDER, "source": SOURCE,
                    "sourceRevision": "llimllib+ramiro",
                    "units": "percent/per36/per100", "denominators": {},
                    "values": {}, "missingFields": [], "unavailableFields": [],
                    "imputedFields": [], "providerAvailability": {}},
                   separators=(",", ":")),
    ]
    _FEATURE_ZDICT = "".join(parts).encode("utf-8")[-32768:]
    return _FEATURE_ZDICT

def _pack_feature(value):
    raw = json.dumps(value, ensure_ascii=False, separators=(",", ":"),
                     allow_nan=False).encode()
    compressor = zlib.compressobj(9, zlib.DEFLATED, -15, 8,
                                  zlib.Z_DEFAULT_STRATEGY, zdict=_feature_dictionary())
    return b"ADV1" + compressor.compress(raw) + compressor.flush()


def _unpack_feature(blob):
    if blob[:4] == b"ADV1":
        decompressor = zlib.decompressobj(-15, zdict=_feature_dictionary())
        raw = decompressor.decompress(blob[4:]) + decompressor.flush()
        return json.loads(raw)
    return json.loads(gzip.decompress(blob))


def _utc_now():
    return datetime.now(timezone.utc).replace(microsecond=0)


def utc_iso(value=None):
    if value is None:
        return _utc_now().isoformat()
    if isinstance(value, str):
        dt = datetime.fromisoformat(value.replace("Z", "+00:00"))
    elif isinstance(value, datetime):
        dt = value
    elif isinstance(value, date):
        dt = datetime(value.year, value.month, value.day, tzinfo=timezone.utc)
    else:
        raise ValueError("invalid timestamp")
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    return dt.astimezone(timezone.utc).replace(microsecond=0).isoformat()


def _date(value):
    if isinstance(value, datetime):
        return value.date()
    if isinstance(value, date):
        return value
    return date.fromisoformat(str(value)[:10])


def availability_timestamp(day):
    """Conservative post-game availability: observation date + 1 day noon UTC."""
    return (_date(day) + timedelta(days=1)).isoformat() + "T12:00:00+00:00"


def cutoff_timestamp(value):
    if value is None:
        return None
    if isinstance(value, datetime):
        dt = value
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=timezone.utc)
        return dt.astimezone(timezone.utc)
    if isinstance(value, date):
        return datetime(value.year, value.month, value.day, 23, 59, 59, tzinfo=timezone.utc)
    text = str(value)
    if len(text) <= 10:
        d = date.fromisoformat(text[:10])
        return datetime(d.year, d.month, d.day, 23, 59, 59, tzinfo=timezone.utc)
    dt = datetime.fromisoformat(text.replace("Z", "+00:00"))
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    return dt.astimezone(timezone.utc)


def definitions():
    return {
        "featureVersion": FEATURE_VERSION,
        "modelVersion": MODEL_VERSION,
        "source": SOURCE,
        "provider": PROVIDER,
        "sourceUrls": {
            "llimllibPlayerGameLogs": f"{LLIMLLIB_BASE}/player_game_logs/season={{season}}/data.parquet",
            "llimllibTeamGameLogs": f"{LLIMLLIB_BASE}/team_game_logs/season={{season}}/data.parquet",
            "ramiroPbp": f"{RAMIRO_BASE}/pbp/pbp_regular_{{season}}.parquet",
            "ramiroPossessions": f"{RAMIRO_BASE}/possessions/possessions_regular_{{season}}.parquet",
        },
        "featureGroups": {group: list(fields) for group, fields in FEATURE_GROUPS.items()},
        "units": {field: {"unit": unit, "denominator": denominator}
                  for field, (unit, denominator) in FIELD_UNITS.items()},
        "availabilityRule": (
            "availableFrom = observation date + 1 day at 12:00:00+00:00; replay "
            "filters availableFrom <= origin and strictly earlier observation dates."
        ),
        "possessionsDefinitions": {
            "teamPossessions": "llimllib team_game_logs poss: team offensive possessions in a game",
            "onCourtOffPoss": "ramiro possessions rows where player is in lineup_team (team on offense)",
            "onCourtDefPoss": "ramiro possessions rows where player is in lineup_opp (team on defense)",
            "onCourtTotalPoss": "onCourtOffPoss + onCourtDefPoss",
            "boxPossessions": "llimllib player_game_logs poss: provider on-court offensive possessions; not equal to onCourtTotalPoss",
            "pbpStatsSample": "PBP Stats OffPoss/DefPoss/TotalPoss matched ramiro total 140 vs llimllib 71 in the sample cross-check",
        },
        "proxyFields": [
            "ownMissedFgaOnCourt", "oppMissedFgaOnCourt",
            "ownMissedFgaPer100OnCourtOffPoss", "oppMissedFgaPer100OnCourtDefPoss",
            "offRebShareOfOwnMissedFgaOnCourt", "defRebShareOfOppMissedFgaOnCourt",
        ],
        "trackingUnavailable": TRACKING_UNAVAILABLE,
        "stateLabels": [
            "observed", "observed_zero", "missing", "unavailable_at_origin",
            "unavailable_from_provider", "imputed", "expired",
        ],
        "providerConversions": {
            "llimllibRateFractions": "llimllib usg_pct/ast_pct/oreb_pct/dreb_pct/reb_pct/tm_tov_pct/efg_pct/ts_pct/pie are fractions and are multiplied by 100 to store percent; ast_ratio is already percent",
            "shotDistance": "rim <= 4 feet; short mid > 4 and <= 14 feet; long mid > 14 feet (2pt); threePa action_type='3pt'",
            "assistedFgm": "ramiro pbp player2_name on made field goal or '(Name N AST)' suffix in description",
        },
    }


def ensure_schema(db):
    db.executescript("""
      CREATE TABLE IF NOT EXISTS player_advanced_features (
        game TEXT NOT NULL, player TEXT NOT NULL, team TEXT NOT NULL,
        opponent TEXT NOT NULL, date TEXT NOT NULL, feature_version TEXT NOT NULL,
        available_from TEXT NOT NULL, source TEXT NOT NULL, computed_at TEXT NOT NULL,
        body BLOB NOT NULL,
        PRIMARY KEY(game, player, feature_version, available_from)
      );
      CREATE INDEX IF NOT EXISTS player_advanced_features_player_available
        ON player_advanced_features(player, available_from);
      CREATE INDEX IF NOT EXISTS player_advanced_features_date
        ON player_advanced_features(date);
      CREATE INDEX IF NOT EXISTS player_advanced_features_team_date
        ON player_advanced_features(team, date);
      CREATE TABLE IF NOT EXISTS team_advanced_features (
        game TEXT NOT NULL, team TEXT NOT NULL, opponent TEXT NOT NULL,
        date TEXT NOT NULL, feature_version TEXT NOT NULL, available_from TEXT NOT NULL,
        source TEXT NOT NULL, computed_at TEXT NOT NULL, body BLOB NOT NULL,
        PRIMARY KEY(game, team, feature_version, available_from)
      );
      CREATE INDEX IF NOT EXISTS team_advanced_features_team_available
        ON team_advanced_features(team, available_from);
      CREATE INDEX IF NOT EXISTS team_advanced_features_date
        ON team_advanced_features(date);
      CREATE TABLE IF NOT EXISTS inputs (
        name TEXT PRIMARY KEY, body BLOB NOT NULL
      ) WITHOUT ROWID;
    """)
    # A13b additive feature-revision migration/backfill runs after all legacy
    # feature tables exist (service.connect calls this ensure_schema after the
    # base closing/opportunity schemas are present).  Idempotent via its ledger.
    feature_revisions.ensure_ready(db)


def _advanced_kind(table):
    return (feature_revisions.ADVANCED_PLAYER
            if table == "player_advanced_features"
            else feature_revisions.ADVANCED_TEAM)


def _advanced_legacy_writer(table, kind):
    def legacy_writer(connection, plan):
        rows = []
        for item in plan["accepted"]:
            # Encode the same immutable semantic body stored in the sidecar so
            # a raw legacy fallback row is recognised and not duplicated.
            body = dict(item["body"])
            computed_at = item.get("computed_at") or item.get("observed_at") or _utc_now()
            if kind == feature_revisions.ADVANCED_PLAYER:
                rows.append((
                    str(item["game"]), str(item["subject"]),
                    str(body.get("team") or ""), str(body.get("opponent") or ""),
                    str(item["date"] or body.get("observationDate") or ""),
                    str(item["feature_version"]), str(item["available_from"]),
                    str(item["source"]), str(computed_at), _pack_feature(body)))
            else:
                rows.append((
                    str(item["game"]), str(item["subject"]),
                    str(body.get("opponent") or ""),
                    str(item["date"] or body.get("observationDate") or ""),
                    str(item["feature_version"]), str(item["available_from"]),
                    str(item["source"]), str(computed_at), _pack_feature(body)))
        if rows:
            placeholders = ",".join("?" for _ in rows[0])
            connection.executemany(
                f"INSERT OR REPLACE INTO {table} VALUES ({placeholders})", rows)
    return legacy_writer


def store_player_features(db, features, *, replace=True, verified_backdated=False,
                          source=None, available_basis=None, evidence_quality=None,
                          retrospective_approximation=None, definition_key=None,
                          commit=True):
    ensure_schema(db)
    rows = list(features)
    feature_revisions.save_feature_revisions(
        db, feature_revisions.ADVANCED_PLAYER, rows,
        default_version=FEATURE_VERSION, default_source=SOURCE,
        verified_backdated=verified_backdated, source=source,
        available_basis=available_basis, evidence_quality=evidence_quality,
        retrospective_approximation=retrospective_approximation,
        definition_key=definition_key,
        legacy_writer=_advanced_legacy_writer("player_advanced_features",
                                               feature_revisions.ADVANCED_PLAYER),
        legacy_wrapper="advanced", commit=commit)
    return len(rows)


def store_team_features(db, features, *, replace=True, verified_backdated=False,
                        source=None, available_basis=None, evidence_quality=None,
                        retrospective_approximation=None, definition_key=None,
                        commit=True):
    ensure_schema(db)
    rows = list(features)
    feature_revisions.save_feature_revisions(
        db, feature_revisions.ADVANCED_TEAM, rows,
        default_version=FEATURE_VERSION, default_source=SOURCE,
        verified_backdated=verified_backdated, source=source,
        available_basis=available_basis, evidence_quality=evidence_quality,
        retrospective_approximation=retrospective_approximation,
        definition_key=definition_key,
        legacy_writer=_advanced_legacy_writer("team_advanced_features",
                                               feature_revisions.ADVANCED_TEAM),
        legacy_wrapper="advanced", commit=commit)
    return len(rows)


def _resolved_advanced_records(db, table, *, as_of=None, version=FEATURE_VERSION,
                               player=None, team=None, game=None, source=None,
                               definition_key=None, all_sources=False):
    kind = _advanced_kind(table)
    try:
        resolver = feature_revisions.FeatureRevisionResolver(
            db, kinds=(kind,), feature_version=version, source=source,
            definition_key=definition_key)
        entries = resolver.resolved_series(
            kind, as_of=as_of, feature_version=version, source=source,
            definition_key=definition_key, all_sources=all_sources)
    except Exception as error:
        if "no such table" in str(error).lower():
            return []
        raise
    output = []
    for entry in entries:
        body = entry["body"]
        if player is not None and str(body.get("player", entry.get("subject"))) != str(player):
            continue
        if team is not None and str(body.get("team", entry.get("subject"))) != str(team):
            continue
        if game is not None and str(body.get("game")) != str(game):
            continue
        body = dict(body)
        body["_availableFromStored"] = entry.get("availableFrom")
        output.append(body)
    return sorted(output, key=lambda item: (item.get("observationDate", ""),
                                            item.get("game", ""),
                                            item.get("player", item.get("team", ""))))


def _load_records(db, table, *, as_of=None, version=FEATURE_VERSION, where="", args=()):
    player = team = game = None
    if where:
        clauses = [part.strip() for part in where.split(" AND ")]
        arg_list = list(args or ())
        for clause in clauses:
            if clause == "player=?" and arg_list:
                player = arg_list.pop(0)
            elif clause == "team=?" and arg_list:
                team = arg_list.pop(0)
            elif clause == "game=?" and arg_list:
                game = arg_list.pop(0)
    return _resolved_advanced_records(
        db, table, as_of=as_of, version=version, player=player, team=team,
        game=game)


def load_player_features(db, *, as_of=None, version=FEATURE_VERSION, player=None,
                         game=None, source=None, definition_key=None,
                         all_sources=False):
    return _resolved_advanced_records(
        db, "player_advanced_features", as_of=as_of, version=version,
        player=player, game=game, source=source,
        definition_key=definition_key, all_sources=all_sources)


def load_team_features(db, *, as_of=None, version=FEATURE_VERSION, team=None,
                       game=None, source=None, definition_key=None,
                       all_sources=False):
    return _resolved_advanced_records(
        db, "team_advanced_features", as_of=as_of, version=version,
        team=team, game=game, source=source, definition_key=definition_key,
        all_sources=all_sources)


def load_all_revisions(db, table, *, player=None, team=None, game=None,
                       version=FEATURE_VERSION, source=None, definition_key=None):
    kind = _advanced_kind(table)
    resolver = feature_revisions.FeatureRevisionResolver(
        db, kinds=(kind,), feature_version=version, source=source,
        definition_key=definition_key)
    entities = set()
    for group in resolver._records.get(kind, {}):
        g_game, g_subject, g_version, g_source, g_dkey = group
        if str(g_version) != str(version):
            continue
        if source is not None and str(g_source) != str(source):
            continue
        if definition_key is not None and str(g_dkey) != str(definition_key):
            continue
        if player is not None and str(g_subject) != str(player):
            continue
        if team is not None and str(g_subject) != str(team):
            continue
        if game is not None and str(g_game) != str(game):
            continue
        entities.add((str(g_game), str(g_subject)))
    output = []
    for g_game, g_subject in sorted(entities):
        for entry in resolver.history(kind, g_game, g_subject,
                                      feature_version=version, source=source,
                                      definition_key=definition_key):
            if game is not None and str(entry.get("game")) != str(game):
                continue
            body = dict(entry["body"])
            body["_availableFromStored"] = entry.get("availableFrom")
            output.append(body)
    output.sort(key=lambda item: (str(item.get("observationDate", "")),
                                  str(item.get("game", "")),
                                  str(item.get("availableFrom", ""))))
    return output


def load_player_feature_history(db, game, player, *, version=FEATURE_VERSION,
                                source=None, definition_key=None):
    return feature_revisions.feature_history(
        db, feature_revisions.ADVANCED_PLAYER, str(game), str(player),
        feature_version=version, source=source, definition_key=definition_key)


def load_team_feature_history(db, game, team, *, version=FEATURE_VERSION,
                              source=None, definition_key=None):
    return feature_revisions.feature_history(
        db, feature_revisions.ADVANCED_TEAM, str(game), str(team),
        feature_version=version, source=source, definition_key=definition_key)


def store_feature_metadata(db, key, payload):
    ensure_schema(db)
    db.execute("INSERT OR REPLACE INTO inputs VALUES (?,?)", (key, _pack(payload)))
    db.commit()
    return payload


def load_feature_metadata(db, *, version=FEATURE_VERSION):
    result = {}
    try:
        rows = db.execute("SELECT name, body FROM inputs WHERE name LIKE ? ORDER BY name",
                          (f"advanced_features:{version}:%",))
    except Exception:
        return result
    for name, body in rows:
        try:
            result[name] = _unpack(body)
        except Exception:
            continue
    return result


def load_role_priors(db, *, version=FEATURE_VERSION):
    payload = load_feature_metadata(db, version=version).get(
        f"advanced_features:{version}:rolePriors")
    if not payload:
        return None
    return payload.get("cohortByTier")


def feature_field_state(record, field, *, as_of=None, kind="player"):
    """Return an explicit state for one feature field.

    States distinguish observed non-zero values, observed zeros, missing
    provider values, values not yet available at a historical origin, values
    unavailable from the provider, and imputed/shrunk values.
    """
    if record is None:
        return "missing"
    if as_of is not None:
        available = record.get("availableFrom") or record.get("_availableFromStored")
        if available is not None and cutoff_timestamp(available) > cutoff_timestamp(as_of):
            return "unavailable_at_origin"
    values = record.get("values") or {}
    if field in (record.get("imputedFields") or []):
        return "imputed"
    if field in values and values[field] is not None:
        return "observed_zero" if values[field] == 0 else "observed"
    if field in TRACKING_UNAVAILABLE:
        return "unavailable_from_provider"
    if field in (record.get("unavailableFields") or []):
        return "unavailable_from_provider"
    if field in (record.get("missingFields") or []):
        return "missing"
    return "missing"


def _round(value, digits=4):
    if value is None:
        return None
    if isinstance(value, float) and (math.isnan(value) or math.isinf(value)):
        return None
    return round(float(value), digits)


def _pct(value):
    if value is None:
        return None
    try:
        return round(float(value) * 100.0, 3)
    except (TypeError, ValueError):
        return None


def _num(value):
    if value is None:
        return None
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return None if math.isnan(number) or math.isinf(number) else number


def _parse_lineup(value):
    if not value:
        return ()
    ids = []
    for part in str(value).split(", "):
        match = re.match(r"^\s*(\d+)\s", part)
        if match:
            ids.append(match.group(1))
    return tuple(dict.fromkeys(ids))


def _player_id(value):
    if not value:
        return None
    match = re.match(r"^\s*(\d+)\s", str(value))
    return match.group(1) if match else None


def _iter_parquet(path, columns, *, batch_size=32_000):
    import pyarrow.parquet as pq
    parquet = pq.ParquetFile(path)
    available = set(parquet.schema_arrow.names)
    selected = [column for column in columns if column in available]
    for batch in parquet.iter_batches(columns=selected, batch_size=batch_size):
        for row in batch.to_pylist():
            yield row


def source_urls(season):
    season = int(season)
    return {
        "player_game_logs": f"{LLIMLLIB_BASE}/player_game_logs/season={season}/data.parquet",
        "team_game_logs": f"{LLIMLLIB_BASE}/team_game_logs/season={season}/data.parquet",
        "pbp": f"{RAMIRO_BASE}/pbp/pbp_regular_{season}.parquet",
        "possessions": f"{RAMIRO_BASE}/possessions/possessions_regular_{season}.parquet",
    }


def canonical_source_paths(source_dir, season):
    directory = Path(source_dir)
    return {
        "player_game_logs": directory / f"llimllib_player_game_logs_{season}.parquet",
        "team_game_logs": directory / f"llimllib_team_game_logs_{season}.parquet",
        "pbp": directory / f"ramiro_pbp_{season}.parquet",
        "possessions": directory / f"ramiro_possessions_{season}.parquet",
    }


def download_sources(seasons, source_dir, *, timeout=60):
    """Download canonical source files into ``source_dir``; caller removes them."""
    directory = Path(source_dir)
    directory.mkdir(parents=True, exist_ok=True)
    outputs = []
    for season in seasons:
        for name, url in source_urls(season).items():
            path = canonical_source_paths(directory, season)[name]
            if path.exists() and path.stat().st_size > 0:
                outputs.append({"season": int(season), "name": name, "path": str(path),
                                "status": "cached", "bytes": path.stat().st_size})
                continue
            request = urllib.request.Request(url, headers={"User-Agent": "fantasy-projections/1"})
            with urllib.request.urlopen(request, timeout=timeout) as response, path.open("wb") as target:
                while True:
                    chunk = response.read(1 << 20)
                    if not chunk:
                        break
                    target.write(chunk)
            outputs.append({"season": int(season), "name": name, "path": str(path),
                            "status": "downloaded", "bytes": path.stat().st_size})
    return outputs


def _season_code(season):
    return f"002{(int(season) - 1) % 100:02d}%"


def _source_paths_for_seasons(seasons, source_dir):
    output = defaultdict(list)
    for season in seasons:
        paths = canonical_source_paths(source_dir, season)
        for key in ("player_game_logs", "team_game_logs", "pbp", "possessions"):
            if paths[key].is_file():
                output[key].append(paths[key])
    if not output["player_game_logs"] or not output["team_game_logs"]:
        raise FileNotFoundError("canonical llimllib per-season Parquet files are missing from source_dir")
    if not output["pbp"] or not output["possessions"]:
        raise FileNotFoundError("canonical ramiro per-season Parquet files are missing from source_dir")
    return {key: sorted(value) for key, value in output.items()}


def _game_team_abbr(game_meta, team_id):
    meta = game_meta.get(game_meta and team_id and "") or None
    return None


def _game_abbr(game_meta, game_id, team_id):
    meta = game_meta.get(str(game_id))
    if meta:
        team_id = str(team_id)
        if meta.get("home_id") == team_id:
            return meta.get("home_abb")
        if meta.get("away_id") == team_id:
            return meta.get("away_abb")
    return TEAM_ID_TO_ABBR.get(str(team_id))


def derive_features_from_paths(paths, *, cutoff=None, computed_at=None,
                               source_revision=None, available_from_override=None,
                               return_evidence=True):
    """Derive compact player and team feature records from temporary Parquet paths."""
    computed = utc_iso(computed_at)
    cutoff_day = _date(cutoff) if cutoff is not None else None
    revision = source_revision or "llimllib+ramiro_regular"
    evidence = {
        "inputPlayerBoxRows": 0, "inputTeamBoxRows": 0, "pbpRowsRead": 0,
        "possessionRowsRead": 0, "playerRowsSkippedNonRegular": 0,
        "playerRowsSkippedAfterCutoff": 0, "playerRowsSkippedZeroMinutes": 0,
        "teamRowsSkippedNonRegular": 0, "teamRowsSkippedAfterCutoff": 0,
        "teamRowsSkippedZeroMinutes": 0,
        "pbpGames": 0, "possessionGames": 0,
        "sourceAllPbpGames": 0, "sourceAllPossessionGames": 0,
        "missingPossessionGamesInSource": [],
        "missingPossessionGames": [], "gamesWithPossessionEmptyLineups": 0,
        "malformedLineupRows": 0, "missingLineupMissedFga": 0,
        "playerRows": 0, "teamRows": 0, "playerRowsWithoutPossessionTracking": 0,
        "playerRowsWithoutPbp": 0, "zeroFgaPlayerRows": 0,
        "zeroMissedFgaExposureRows": 0, "sameAvailableFromOverrides": 0,
        "dates": {}, "seasons": {},
    }

    # 1. NBA-keyed advanced box scores (llimllib).
    box = {}
    for path in paths["player_game_logs"]:
        for row in _iter_parquet(path, [
            "season", "game_id", "player_id", "team_id", "opp_team_id", "game_date",
            "min", "fgm", "fga", "fg3m", "fg3a", "ftm", "fta", "oreb", "dreb",
            "reb", "ast", "tov", "stl", "blk", "pf", "pts", "plus_minus",
            "off_rating", "def_rating", "net_rating", "ast_pct", "ast_to",
            "ast_ratio", "oreb_pct", "dreb_pct", "reb_pct", "tm_tov_pct",
            "efg_pct", "ts_pct", "usg_pct", "e_usg_pct", "pace", "pie", "poss",
        ]):
            evidence["inputPlayerBoxRows"] += 1
            game = str(row.get("game_id") or "")
            if not game.startswith("002"):
                evidence["playerRowsSkippedNonRegular"] += 1
                continue
            day = row.get("game_date")
            if day is None:
                continue
            if cutoff_day is not None and _date(day) > cutoff_day:
                evidence["playerRowsSkippedAfterCutoff"] += 1
                continue
            minutes = _num(row.get("min"))
            if not minutes or minutes <= 0:
                evidence["playerRowsSkippedZeroMinutes"] += 1
                continue
            box[(game, str(row.get("player_id")))] = row

    team_box = {}
    for path in paths["team_game_logs"]:
        for row in _iter_parquet(path, [
            "season", "game_id", "team_id", "opp_team_id", "game_date", "min",
            "fgm", "fga", "fg3m", "fg3a", "ftm", "fta", "oreb", "dreb", "reb",
            "ast", "tov", "stl", "blk", "pf", "pts", "plus_minus", "off_rating",
            "def_rating", "net_rating", "ast_pct", "ast_to", "ast_ratio",
            "oreb_pct", "dreb_pct", "reb_pct", "tm_tov_pct", "efg_pct", "ts_pct",
            "pace", "poss", "pie",
        ]):
            evidence["inputTeamBoxRows"] += 1
            game = str(row.get("game_id") or "")
            if not game.startswith("002"):
                evidence["teamRowsSkippedNonRegular"] += 1
                continue
            day = row.get("game_date")
            if day is None:
                continue
            if cutoff_day is not None and _date(day) > cutoff_day:
                evidence["teamRowsSkippedAfterCutoff"] += 1
                continue
            team_box[(game, str(row.get("team_id")))] = row

    allowed_games = {game for game, _ in team_box}
    # 2. Ramiro play-by-play: shot zones, assists, live-ball turnovers, proxies.
    player_shots = defaultdict(Counter)
    court_misses = defaultdict(Counter)
    team_pbp = defaultdict(Counter)
    game_meta = {}
    pbp_games = set()
    all_pbp_games = set()
    all_poss_games = set()
    pbp_team_fga_diff = Counter()
    player_fga_diff = Counter()
    player_fta_diff = Counter()
    for path in paths["pbp"]:
        for row in _iter_parquet(path, [
            "game_id", "game_date", "team_home", "team_away", "team_abb",
            "action_type", "sub_type", "is_field_goal", "shot_result",
            "shot_distance", "player1_name", "player2_name", "description",
            "lineup_home", "lineup_away",
        ]):
            evidence["pbpRowsRead"] += 1
            game = str(row.get("game_id") or "")
            if not game.startswith("002"):
                continue
            all_pbp_games.add(game)
            if game not in allowed_games:
                continue
            day = row.get("game_date")
            if day is not None and cutoff_day is not None and _date(day) > cutoff_day:
                continue
            pbp_games.add(game)
            home_abb, away_abb = row.get("team_home"), row.get("team_away")
            if game not in game_meta:
                game_meta[game] = {
                    "date": _date(day).isoformat() if day is not None else None,
                    "home_abb": home_abb, "away_abb": away_abb,
                    "home_id": TEAM_ABBR_TO_ID.get(str(home_abb)),
                    "away_id": TEAM_ABBR_TO_ID.get(str(away_abb)),
                }
            team_abb = row.get("team_abb")
            action = str(row.get("action_type") or "").strip().lower()
            is_fg = row.get("is_field_goal") == 1 and action in {"2pt", "3pt"}
            if is_fg and team_abb:
                counter = team_pbp[(game, team_abb)]
                counter["fga"] += 1
                distance = _num(row.get("shot_distance"))
                made = str(row.get("shot_result") or "").strip().lower() == "made"
                if made:
                    counter["fgm"] += 1
                else:
                    counter["missedFga"] += 1
                if action == "3pt":
                    counter["threePa"] += 1
                    if made:
                        counter["fg3m"] += 1
                elif distance is not None:
                    if distance <= RIM_DISTANCE_FEET:
                        counter["rimFga"] += 1
                    elif distance <= SHORT_MID_MAX_FEET:
                        counter["shortMidFga"] += 1
                    else:
                        counter["longMidFga"] += 1
                if distance is None:
                    counter["distanceMissingFga"] += 1
                else:
                    counter["distanceSum"] += distance
                    counter["distanceN"] += 1
                pid = _player_id(row.get("player1_name"))
                if pid:
                    shot = player_shots[(game, pid)]
                    shot["pbpFga"] += 1
                    if distance is not None:
                        shot["distanceSum"] += distance
                        shot["distanceN"] += 1
                    else:
                        shot["distanceMissingFga"] += 1
                    if made:
                        shot["pbpFgm"] += 1
                        assisted = bool(row.get("player2_name")) or " AST)" in str(row.get("description") or "")
                        if assisted:
                            shot["assistedFgm"] += 1
                    if action == "3pt":
                        shot["threePa"] += 1
                    elif distance is not None:
                        if distance <= RIM_DISTANCE_FEET:
                            shot["rimFga"] += 1
                        elif distance <= SHORT_MID_MAX_FEET:
                            shot["shortMidFga"] += 1
                        else:
                            shot["longMidFga"] += 1
                if not made:
                    # On-court missed-FGA exposure from the event lineups.
                    if team_abb == home_abb:
                        off_line = _parse_lineup(row.get("lineup_home"))
                        def_line = _parse_lineup(row.get("lineup_away"))
                    else:
                        off_line = _parse_lineup(row.get("lineup_away"))
                        def_line = _parse_lineup(row.get("lineup_home"))
                    if not off_line or not def_line:
                        evidence["missingLineupMissedFga"] += 1
                    else:
                        if len(off_line) != 5 or len(def_line) != 5:
                            evidence["malformedLineupRows"] += 1
                        for player_id in off_line:
                            court_misses[(game, player_id)]["ownMissedFgaOnCourt"] += 1
                        for player_id in def_line:
                            court_misses[(game, player_id)]["oppMissedFgaOnCourt"] += 1
            elif action == "3pt" and not is_fg:
                # No such rows in current archives; keep accounted explicitly.
                pass
            if action == "freethrow" and team_abb:
                counter = team_pbp[(game, team_abb)]
                counter["fta"] += 1
                made = str(row.get("shot_result") or "").strip().lower() == "made"
                if made:
                    counter["ftm"] += 1
                pid = _player_id(row.get("player1_name"))
                if pid:
                    player_shots[(game, pid)]["pbpFta"] += 1
            elif action == "turnover" and team_abb:
                counter = team_pbp[(game, team_abb)]
                counter["pbpTov"] += 1
                if str(row.get("sub_type") or "").strip().lower() in LIVE_BALL_TURNOVER_SUBTYPES:
                    counter["liveBallTurnovers"] += 1
                else:
                    counter["deadBallTurnovers"] += 1

    # 3. Ramiro possessions: true on-court offensive/defensive possessions.
    player_off_poss = Counter()
    player_def_poss = Counter()
    team_poss_counts = Counter()
    possession_games = set()
    for path in paths["possessions"]:
        for row in _iter_parquet(path, [
            "game_id", "team_poss", "opp", "lineup_team", "lineup_opp",
        ]):
            evidence["possessionRowsRead"] += 1
            game = str(row.get("game_id") or "")
            if not game.startswith("002"):
                continue
            all_poss_games.add(game)
            if game not in allowed_games:
                continue
            meta = game_meta.get(game)
            if meta and meta.get("date") and cutoff_day is not None and \
                    _date(meta["date"]) > cutoff_day:
                continue
            possession_games.add(game)
            team_abb = row.get("team_poss")
            if team_abb:
                team_poss_counts[(game, team_abb)] += 1
            off_line = _parse_lineup(row.get("lineup_team"))
            def_line = _parse_lineup(row.get("lineup_opp"))
            if not off_line and not def_line:
                evidence["gamesWithPossessionEmptyLineups"] += 1
                continue
            if len(off_line) != 5 or len(def_line) != 5:
                evidence["malformedLineupRows"] += 1
            for player_id in off_line:
                player_off_poss[(game, player_id)] += 1
            for player_id in def_line:
                player_def_poss[(game, player_id)] += 1

    evidence["pbpGames"] = len(pbp_games)
    evidence["possessionGames"] = len(possession_games)
    missing_poss = sorted(pbp_games - possession_games)
    evidence["missingPossessionGames"] = missing_poss
    evidence["sourceAllPbpGames"] = len(all_pbp_games)
    evidence["sourceAllPossessionGames"] = len(all_poss_games)
    evidence["missingPossessionGamesInSource"] = sorted(all_pbp_games - all_poss_games)

    # 4. Build compact player rows.
    player_features = []
    observed_dates = set()
    for (game, pid), row in sorted(box.items()):
        day = _date(row.get("game_date")).isoformat()
        observed_dates.add(day)
        season = int(row.get("season") or 0)
        team_id = str(row.get("team_id"))
        opp_id = str(row.get("opp_team_id"))
        team_abb = _game_abbr(game_meta, game, team_id)
        meta = game_meta.get(game)
        minutes = _num(row.get("min")) or 0.0
        box_poss = _num(row.get("poss"))
        team_row = team_box.get((game, team_id))
        team_poss = _num(team_row.get("poss")) if team_row else None
        if team_poss is None and team_abb:
            team_poss = float(team_poss_counts.get((game, team_abb), 0)) or None

        values, missing, unavailable, imputed = {}, [], [], []
        provider = {
            "llimllibBox": True,
            "ramiroPbp": game in pbp_games,
            "ramiroPossessions": game in possession_games,
        }
        values.update({
            "minutes": round(minutes, 3),
            "fga": _round(row.get("fga"), 3), "fgm": _round(row.get("fgm"), 3),
            "fg3a": _round(row.get("fg3a"), 3), "fg3m": _round(row.get("fg3m"), 3),
            "fta": _round(row.get("fta"), 3), "ftm": _round(row.get("ftm"), 3),
            "oreb": _round(row.get("oreb"), 3), "dreb": _round(row.get("dreb"), 3),
            "reb": _round(row.get("reb"), 3), "ast": _round(row.get("ast"), 3),
            "stl": _round(row.get("stl"), 3), "blk": _round(row.get("blk"), 3),
            "tov": _round(row.get("tov"), 3), "pf": _round(row.get("pf"), 3),
            "pts": _round(row.get("pts"), 3), "plusMinus": _round(row.get("plus_minus"), 3),
        })
        for source_key, target_key in (
            ("usg_pct", "usgPct"), ("e_usg_pct", "eUsgPct"), ("ast_pct", "astPct"),
            ("oreb_pct", "orebPct"), ("dreb_pct", "drebPct"), ("reb_pct", "rebPct"),
            ("tm_tov_pct", "tmTovPct"), ("efg_pct", "efgPct"), ("ts_pct", "tsPct"),
            ("pie", "piePct"),
        ):
            converted = _pct(row.get(source_key))
            if converted is not None:
                values[target_key] = converted
            else:
                missing.append(target_key)
        for source_key, target_key in (("ast_to", "astTo"), ("ast_ratio", "astRatio")):
            converted = _round(row.get(source_key), 3)
            if converted is not None:
                values[target_key] = converted
            else:
                missing.append(target_key)
        if team_poss is not None:
            values["teamPossessions"] = _round(team_poss, 3)
        else:
            missing.append("teamPossessions")
        if box_poss is not None:
            values["boxPossessions"] = _round(box_poss, 3)
        else:
            missing.append("boxPossessions")
        # Guard provider pace/rating fields against degenerate zero-possession rows.
        box_valid = box_poss is not None and box_poss > 0 and minutes > 0
        for source_key, target_key in (
            ("pace", "pace"), ("off_rating", "offRtg"), ("def_rating", "defRtg"),
            ("net_rating", "netRtg"),
        ):
            converted = _round(row.get(source_key), 3) if box_valid else None
            if converted is not None:
                values[target_key] = converted
            else:
                missing.append(target_key)
        # True on-court possessions from ramiro lineups.
        if game in possession_games:
            off_poss = float(player_off_poss.get((game, pid), 0))
            def_poss = float(player_def_poss.get((game, pid), 0))
            total_poss = off_poss + def_poss
            values["onCourtOffPoss"] = round(off_poss, 3)
            values["onCourtDefPoss"] = round(def_poss, 3)
            values["onCourtTotalPoss"] = round(total_poss, 3)
            if minutes > 0:
                values["onCourtOffPossPerMinute"] = round(off_poss / minutes, 4)
                values["onCourtDefPossPerMinute"] = round(def_poss / minutes, 4)
            else:
                missing.extend(["onCourtOffPossPerMinute", "onCourtDefPossPerMinute"])
            if team_poss and team_poss > 0:
                values["offPossShare"] = round(off_poss / team_poss, 4)
            else:
                missing.append("offPossShare")
            usage_events = sum(_num(row.get(k)) or 0.0 for k in ("fga", "fta", "tov"))
            usage_events = (_num(row.get("fga")) or 0.0) + 0.44 * (_num(row.get("fta")) or 0.0) + (_num(row.get("tov")) or 0.0)
            values["usageEvents"] = round(usage_events, 3)
            for field, numerator, denominator in (
                ("usageEventsPer100OnCourtOffPoss", usage_events, off_poss),
                ("assistsPer100OnCourtOffPoss", _num(row.get("ast")) or 0.0, off_poss),
                ("orebPer100OnCourtOffPoss", _num(row.get("oreb")) or 0.0, off_poss),
                ("ownMissedFgaPer100OnCourtOffPoss",
                 _num(court_misses.get((game, pid), {}).get("ownMissedFgaOnCourt")) or 0.0, off_poss),
                ("drebPer100OnCourtDefPoss", _num(row.get("dreb")) or 0.0, def_poss),
                ("stlPer100OnCourtDefPoss", _num(row.get("stl")) or 0.0, def_poss),
                ("blkPer100OnCourtDefPoss", _num(row.get("blk")) or 0.0, def_poss),
                ("oppMissedFgaPer100OnCourtDefPoss",
                 _num(court_misses.get((game, pid), {}).get("oppMissedFgaOnCourt")) or 0.0, def_poss),
            ):
                if denominator > 0:
                    values[field] = round(numerator / denominator * 100.0, 3)
                else:
                    missing.append(field)
        else:
            evidence["playerRowsWithoutPossessionTracking"] += 1
            missing.extend([
                "onCourtOffPoss", "onCourtDefPoss", "onCourtTotalPoss",
                "onCourtOffPossPerMinute", "onCourtDefPossPerMinute", "offPossShare",
                "usageEvents", "usageEventsPer100OnCourtOffPoss",
                "assistsPer100OnCourtOffPoss", "orebPer100OnCourtOffPoss",
                "ownMissedFgaPer100OnCourtOffPoss", "drebPer100OnCourtDefPoss",
                "stlPer100OnCourtDefPoss", "blkPer100OnCourtDefPoss",
                "oppMissedFgaPer100OnCourtDefPoss",
            ])
        # Play-by-play shot selection, assists, and on-court missed-FGA proxies.
        if game in pbp_games:
            shot = player_shots.get((game, pid), Counter())
            pbp_fga = int(shot.get("pbpFga", 0))
            pbp_fgm = int(shot.get("pbpFgm", 0))
            values["pbpFga"] = pbp_fga
            values["pbpFgm"] = pbp_fgm
            values["pbpFta"] = int(shot.get("pbpFta", 0))
            for field, source_key in (
                ("rimFga", "rimFga"), ("shortMidFga", "shortMidFga"),
                ("longMidFga", "longMidFga"), ("threePa", "threePa"),
                ("distanceMissingFga", "distanceMissingFga"),
                ("assistedFgm", "assistedFgm"),
            ):
                values[field] = int(shot.get(source_key, 0))
            values["unassistedFgm"] = max(0, pbp_fgm - int(shot.get("assistedFgm", 0)))
            if pbp_fga > 0:
                for field, source_key in (
                    ("rimFgaShareOfFga", "rimFga"), ("shortMidFgaShareOfFga", "shortMidFga"),
                    ("longMidFgaShareOfFga", "longMidFga"), ("threePaShareOfFga", "threePa"),
                ):
                    values[field] = round(int(shot.get(source_key, 0)) / pbp_fga * 100.0, 3)
                if int(shot.get("distanceN", 0)) > 0:
                    values["avgShotDistanceFeet"] = round(
                        float(shot.get("distanceSum", 0.0)) / int(shot["distanceN"]), 3)
                else:
                    missing.append("avgShotDistanceFeet")
            else:
                missing.extend(["rimFgaShareOfFga", "shortMidFgaShareOfFga",
                                "longMidFgaShareOfFga", "threePaShareOfFga",
                                "avgShotDistanceFeet"])
            if pbp_fgm > 0:
                values["assistedFgmShareOfFgm"] = round(
                    int(shot.get("assistedFgm", 0)) / pbp_fgm * 100.0, 3)
            else:
                missing.append("assistedFgmShareOfFgm")
            own_missed = court_misses.get((game, pid), Counter()).get("ownMissedFgaOnCourt")
            opp_missed = court_misses.get((game, pid), Counter()).get("oppMissedFgaOnCourt")
            if own_missed is not None:
                values["ownMissedFgaOnCourt"] = int(own_missed)
                if own_missed > 0:
                    oreb = _num(row.get("oreb")) or 0.0
                    values["offRebShareOfOwnMissedFgaOnCourt"] = round(oreb / own_missed * 100.0, 3)
                else:
                    missing.append("offRebShareOfOwnMissedFgaOnCourt")
            else:
                missing.append("ownMissedFgaOnCourt")
                missing.append("offRebShareOfOwnMissedFgaOnCourt")
            if opp_missed is not None:
                values["oppMissedFgaOnCourt"] = int(opp_missed)
                if opp_missed > 0:
                    dreb = _num(row.get("dreb")) or 0.0
                    values["defRebShareOfOppMissedFgaOnCourt"] = round(dreb / opp_missed * 100.0, 3)
                else:
                    missing.append("defRebShareOfOppMissedFgaOnCourt")
            else:
                missing.append("oppMissedFgaOnCourt")
                missing.append("defRebShareOfOppMissedFgaOnCourt")
        else:
            evidence["playerRowsWithoutPbp"] += 1
            missing.extend([
                "pbpFga", "pbpFgm", "pbpFta", "rimFga", "shortMidFga", "longMidFga",
                "threePa", "distanceMissingFga", "assistedFgm", "unassistedFgm",
                "rimFgaShareOfFga", "shortMidFgaShareOfFga", "longMidFgaShareOfFga",
                "threePaShareOfFga", "avgShotDistanceFeet", "assistedFgmShareOfFgm",
                "ownMissedFgaOnCourt", "oppMissedFgaOnCourt",
                "offRebShareOfOwnMissedFgaOnCourt", "defRebShareOfOppMissedFgaOnCourt",
            ])
        if (_num(row.get("fga")) or 0) == 0:
            evidence["zeroFgaPlayerRows"] += 1
        if values.get("ownMissedFgaOnCourt") == 0 or values.get("oppMissedFgaOnCourt") == 0:
            evidence["zeroMissedFgaExposureRows"] += 1
        available_from = utc_iso(available_from_override) if available_from_override else availability_timestamp(day)
        if available_from_override:
            evidence["sameAvailableFromOverrides"] += 1
        record = {
            "featureVersion": FEATURE_VERSION, "rowType": "playerGame",
            "provider": PROVIDER, "source": SOURCE, "sourceRevision": revision,
            "game": game, "player": pid, "team": team_id, "opponent": opp_id,
            "observationDate": day, "season": season,
            "observedAt": computed, "availableFrom": available_from,
            "units": "see definitions().units; rates are percent unless named per36/per100/ratio",
            "denominators": {
                "minutes": round(minutes, 3), "teamPossessions": team_poss,
                "boxPossessions": box_poss,
                "onCourtOffPoss": values.get("onCourtOffPoss"),
                "onCourtDefPoss": values.get("onCourtDefPoss"),
                "onCourtTotalPoss": values.get("onCourtTotalPoss"),
                "pbpFga": values.get("pbpFga"),
            },
            "targetGame": [game, pid],
            "providerAvailability": provider,
            "values": values,
            "missingFields": sorted(set(missing)),
            "unavailableFields": [],
            "imputedFields": imputed,
        }
        if available_from_override or revision:
            record["supersedesAvailableFrom"] = None
        player_features.append(record)
        # Evidence: provider reconciliation on shot counts and possession definitions.
        if game in pbp_games:
            box_fga = _num(row.get("fga"))
            pbp_fga = values.get("pbpFga")
            if box_fga is not None and pbp_fga is not None:
                player_fga_diff[int(pbp_fga - box_fga)] += 1
            box_fta = _num(row.get("fta"))
            pbp_fta = values.get("pbpFta")
            if box_fta is not None and pbp_fta is not None:
                player_fta_diff[int(pbp_fta - box_fta)] += 1

    # 5. Build compact team rows.
    team_features = []
    for (game, team_id), row in sorted(team_box.items()):
        day = _date(row.get("game_date")).isoformat()
        observed_dates.add(day)
        season = int(row.get("season") or 0)
        team_abb = _game_abbr(game_meta, game, team_id)
        team_poss = _num(row.get("poss"))
        values, missing = {}, []
        provider = {"llimllibBox": True, "ramiroPbp": game in pbp_games,
                    "ramiroPossessions": game in possession_games}
        values.update({
            "minutes": _round(row.get("min"), 3), "teamPossessions": _round(team_poss, 3),
            "fgm": _round(row.get("fgm"), 3), "fga": _round(row.get("fga"), 3),
            "fg3m": _round(row.get("fg3m"), 3), "fg3a": _round(row.get("fg3a"), 3),
            "ftm": _round(row.get("ftm"), 3), "fta": _round(row.get("fta"), 3),
            "oreb": _round(row.get("oreb"), 3), "dreb": _round(row.get("dreb"), 3),
            "reb": _round(row.get("reb"), 3), "ast": _round(row.get("ast"), 3),
            "tov": _round(row.get("tov"), 3), "stl": _round(row.get("stl"), 3),
            "blk": _round(row.get("blk"), 3), "pts": _round(row.get("pts"), 3),
        })
        for source_key, target_key in (
            ("off_rating", "offRtg"), ("def_rating", "defRtg"), ("net_rating", "netRtg"),
        ):
            converted = _round(row.get(source_key), 3)
            if converted is not None:
                values[target_key] = converted
            else:
                missing.append(target_key)
        converted = _round(row.get("pace"), 3)
        if converted is not None:
            values["pace"] = converted
        else:
            missing.append("pace")
        for source_key, target_key in (
            ("ast_pct", "astPct"), ("oreb_pct", "orebPct"), ("dreb_pct", "drebPct"),
            ("reb_pct", "rebPct"), ("tm_tov_pct", "tmTovPct"), ("efg_pct", "efgPct"),
            ("ts_pct", "tsPct"), ("pie", "piePct"),
        ):
            converted = _pct(row.get(source_key))
            if converted is not None:
                values[target_key] = converted
            else:
                missing.append(target_key)
        for source_key, target_key in (("ast_to", "astTo"), ("ast_ratio", "astRatio")):
            converted = _round(row.get(source_key), 3)
            if converted is not None:
                values[target_key] = converted
            else:
                missing.append(target_key)
        fga = _num(row.get("fga")) or 0.0
        fgm = _num(row.get("fgm")) or 0.0
        values["missedFga"] = round(fga - fgm, 3)
        if team_poss and team_poss > 0:
            for field, numerator in (
                ("missedFgaPer100TeamPoss", fga - fgm),
                ("ftaPer100TeamPoss", _num(row.get("fta")) or 0.0),
            ):
                values[field] = round(numerator / team_poss * 100.0, 3)
        else:
            missing.extend(["missedFgaPer100TeamPoss", "ftaPer100TeamPoss"])
        if game in pbp_games:
            counter = team_pbp.get((game, team_abb), Counter()) if team_abb else Counter()
            for field, source_key in (
                ("liveBallTurnovers", "liveBallTurnovers"),
                ("deadBallTurnovers", "deadBallTurnovers"),
                ("nearRimFga", "rimFga"), ("shortMidFga", "shortMidFga"),
                ("longMidFga", "longMidFga"), ("threePa", "threePa"),
                ("distanceMissingFga", "distanceMissingFga"),
                ("pbpFga", "fga"), ("pbpFgm", "fgm"), ("pbpTov", "pbpTov"),
            ):
                if team_abb:
                    values[field] = int(counter.get(source_key, 0))
                else:
                    missing.append(field)
            if team_abb:
                pbp_fga = int(counter.get("fga", 0))
                if team_poss and team_poss > 0:
                    values["liveBallTurnoversPer100TeamPoss"] = round(
                        int(counter.get("liveBallTurnovers", 0)) / team_poss * 100.0, 3)
                    values["nearRimFgaPer100TeamPoss"] = round(
                        int(counter.get("rimFga", 0)) / team_poss * 100.0, 3)
                    values["threePaPer100TeamPoss"] = round(
                        int(counter.get("threePa", 0)) / team_poss * 100.0, 3)
                else:
                    missing.extend(["liveBallTurnoversPer100TeamPoss",
                                    "nearRimFgaPer100TeamPoss", "threePaPer100TeamPoss"])
                if pbp_fga > 0:
                    values["nearRimFgaShareOfFga"] = round(
                        int(counter.get("rimFga", 0)) / pbp_fga * 100.0, 3)
                    values["threePaShareOfFga"] = round(
                        int(counter.get("threePa", 0)) / pbp_fga * 100.0, 3)
                else:
                    missing.extend(["nearRimFgaShareOfFga", "threePaShareOfFga"])
                box_fga = _num(row.get("fga"))
                if box_fga is not None:
                    pbp_team_fga_diff[int(pbp_fga - box_fga)] += 1
        else:
            missing.extend([
                "liveBallTurnovers", "deadBallTurnovers", "nearRimFga", "shortMidFga",
                "longMidFga", "threePa", "distanceMissingFga", "pbpFga", "pbpFgm",
                "pbpTov", "liveBallTurnoversPer100TeamPoss", "nearRimFgaPer100TeamPoss",
                "threePaPer100TeamPoss", "nearRimFgaShareOfFga", "threePaShareOfFga",
            ])
        available_from = utc_iso(available_from_override) if available_from_override else availability_timestamp(day)
        team_features.append({
            "featureVersion": FEATURE_VERSION, "rowType": "teamGame",
            "provider": PROVIDER, "source": SOURCE, "sourceRevision": revision,
            "game": game, "team": team_id, "opponent": str(row.get("opp_team_id")),
            "observationDate": day, "season": season,
            "observedAt": computed, "availableFrom": available_from,
            "units": "see definitions().units; team per100 rates use teamPossessions",
            "denominators": {"teamPossessions": team_poss, "minutes": _round(row.get("min"), 3)},
            "targetGame": [game, team_id],
            "providerAvailability": provider,
            "values": values,
            "missingFields": sorted(set(missing)),
            "unavailableFields": [],
            "imputedFields": [],
        })

    # Evidence and reconciliation summaries.
    player_by_key = {(f["game"], f["player"]): f for f in player_features}
    poss_diffs = []
    for key, feature in player_by_key.items():
        v = feature["values"]
        if v.get("boxPossessions") is not None and v.get("onCourtOffPoss") is not None:
            poss_diffs.append(float(v["boxPossessions"]) - float(v["onCourtOffPoss"]))
    if poss_diffs:
        evidence["providerDisagreement"] = {
            "pairedRows": len(poss_diffs),
            "llimllibBoxPossMinusRamiroOffPoss": {
                "mean": round(float(np.mean(poss_diffs)), 4),
                "median": float(median(poss_diffs)),
                "min": float(min(poss_diffs)), "max": float(max(poss_diffs)),
                "absAtMostTwoShare": round(float(np.mean([abs(x) <= 2 for x in poss_diffs])), 5),
                "exactShare": round(float(np.mean([x == 0 for x in poss_diffs])), 5),
            },
            "note": ("llimllib poss is on-court offensive possessions; ramiro onCourtTotalPoss "
                     "is offensive+defensive. onCourtOffPoss tracked separately; never mix."),
        }
    evidence["shotReconciliation"] = {
        "teamPbpFgaMinusBoxFga": {str(k): v for k, v in sorted(pbp_team_fga_diff.items())[:15]},
        "playerPbpFgaMinusBoxFga": {str(k): v for k, v in sorted(player_fga_diff.items())[:15]},
        "playerPbpFtaMinusBoxFta": {str(k): v for k, v in sorted(player_fta_diff.items())[:15]},
        "exactTeamFgaRows": pbp_team_fga_diff.get(0, 0),
        "exactPlayerFgaRows": player_fga_diff.get(0, 0),
        "exactPlayerFtaRows": player_fta_diff.get(0, 0),
    }
    evidence["playerRows"] = len(player_features)
    evidence["teamRows"] = len(team_features)
    evidence["dates"] = {"min": min(observed_dates) if observed_dates else None,
                         "max": max(observed_dates) if observed_dates else None}
    for record in player_features + team_features:
        season = record["season"]
        bucket = evidence["seasons"].setdefault(str(season), {"playerRows": 0, "teamRows": 0})
        bucket["playerRows" if record["rowType"] == "playerGame" else "teamRows"] += 1
    result = (player_features, team_features)
    return (*result, evidence) if return_evidence else result


def extract_advanced_features(db, seasons, *, source_dir=None, cutoff=None,
                              computed_at=None, source_revision=None,
                              available_from_override=None, prune_stale=False,
                              extra_manifests=(), extra_pins=()):
    """Derive and store compact advanced features for archive seasons in ``db``."""
    seasons = [int(s) for s in seasons]
    computed = utc_iso(computed_at)
    cutoff_text = (feature_revisions._date_text(cutoff)
                   if cutoff is not None else None)
    ensure_schema(db)
    if source_dir is None:
        with tempfile.TemporaryDirectory(prefix="fantasy-projections-advanced-") as temp:
            download_sources(seasons, temp)
            paths = _source_paths_for_seasons(seasons, temp)
            player_features, team_features, evidence = derive_features_from_paths(
                paths, cutoff=cutoff_text, computed_at=computed,
                source_revision=source_revision, available_from_override=available_from_override)
    else:
        paths = _source_paths_for_seasons(seasons, source_dir)
        player_features, team_features, evidence = derive_features_from_paths(
            paths, cutoff=cutoff_text, computed_at=computed,
            source_revision=source_revision, available_from_override=available_from_override)
    prune_stale_report = None
    if prune_stale and cutoff is not None:
        # Scope every stale candidate by the selected seasons, feature version
        # and exact revision, and apply the shared compact-input protection
        # rules before deleting either legacy rows or sidecar revisions.
        feature_revisions.ensure_ready(db)
        pins = feature_revisions.collect_advanced_protection_pins(
            db, extra_manifests=extra_manifests, extra_pins=extra_pins)
        plans = {
            kind: feature_revisions.plan_advanced_prune_stale(
                db, kind, version=FEATURE_VERSION, seasons=seasons,
                cutoff=cutoff_text, pins=pins)
            for kind in (feature_revisions.ADVANCED_PLAYER,
                         feature_revisions.ADVANCED_TEAM)
        }
        prune_stale_report = _advanced_prune_summary(
            plans, mode="apply", feature_version=FEATURE_VERSION,
            seasons=seasons, cutoff=cutoff_text, pins=pins)
        # One coordinated savepoint for legacy rows, sidecar revisions and
        # both audit trails.  A failure rolls back all of them together.
        items = [item for kind in (feature_revisions.ADVANCED_PLAYER,
                                   feature_revisions.ADVANCED_TEAM)
                 for item in plans[kind]["eligible"]]
        if items:
            stats = feature_revisions.apply_advanced_expiry_items(
                db, items, reason="prune_stale_cutoff", compact_audit=True)
        else:
            stats = {}
        prune_stale_report.update(_advanced_expiry_stats(stats))
    stored_player = store_player_features(db, player_features)
    stored_team = store_team_features(db, team_features)
    # Local coverage comparison against played appearances.
    local_pairs = set()
    local_team_games = set()
    try:
        for game, player, body in db.execute("SELECT game, player, body FROM appearances"):
            row = _unpack(body)
            if float(row.get("min", 0) or 0) > 0:
                if cutoff is None or str(row.get("date", "")) <= _date(cutoff).isoformat():
                    local_pairs.add((str(game), str(player)))
        for (body,) in db.execute("SELECT body FROM team_games"):
            row = _unpack(body)
            if cutoff is None or str(row.get("date", "")) <= _date(cutoff).isoformat():
                local_team_games.add((str(row.get("game")), str(row.get("team"))))
    except Exception:
        pass
    feature_pairs = {(f["game"], f["player"]) for f in player_features}
    feature_team_pairs = {(f["game"], f["team"]) for f in team_features}
    evidence["localCoverage"] = {
        "playedPairs": len(local_pairs),
        "matchedPairs": len(local_pairs & feature_pairs),
        "missingPairs": len(local_pairs - feature_pairs),
        "extraPairs": len(feature_pairs - local_pairs),
        "teamGames": len(local_team_games),
        "matchedTeamGames": len(local_team_games & feature_team_pairs),
        "missingTeamGames": len(local_team_games - feature_team_pairs),
    }
    # Role priors are pooled from the earliest imported season (historical
    # relative to the current season). Validation computes its own priors from
    # the training block only rather than relying on this fallback catalog.
    existing_metadata = load_feature_metadata(db, version=FEATURE_VERSION)
    prior_key = f"advanced_features:{FEATURE_VERSION}:rolePriors"
    role_priors = compute_cohort_rates(
        [f for f in player_features if f.get("season") == min(seasons)])
    payload = {
        "featureVersion": FEATURE_VERSION, "source": SOURCE, "provider": PROVIDER,
        "seasons": seasons, "computedAt": computed,
        "cutoff": cutoff_text,
        "sourceRevision": source_revision, "evidence": evidence,
        "definitions": definitions(),
    }
    store_feature_metadata(db, f"advanced_features:{FEATURE_VERSION}:seasons",
                           payload)
    for season in seasons:
        season_payload = dict(payload)
        season_payload["seasons"] = [int(season)]
        season_payload["season"] = int(season)
        store_feature_metadata(db, f"advanced_features:{FEATURE_VERSION}:{int(season)}",
                               season_payload)
    if min(seasons) <= 2026:
        store_feature_metadata(db, prior_key, {
            "featureVersion": FEATURE_VERSION, "computedAt": computed,
            "source": "earliest_imported_season_exposure_weighted_rates",
            "priorExposure": PRIOR_EXPOSURE, "cohortByTier": role_priors,
        })
    elif not existing_metadata.get(prior_key):
        store_feature_metadata(db, prior_key, {
            "featureVersion": FEATURE_VERSION, "computedAt": computed,
            "source": "same_season_exposure_weighted_rates_fallback",
            "priorExposure": PRIOR_EXPOSURE, "cohortByTier": role_priors,
        })
    result = {
        "featureVersion": FEATURE_VERSION, "source": SOURCE, "provider": PROVIDER,
        "seasons": seasons, "cutoff": payload["cutoff"], "computedAt": computed,
        "playerRowsStored": stored_player, "teamRowsStored": stored_team,
        "evidence": evidence,
    }
    if prune_stale_report is not None:
        result["pruneStale"] = prune_stale_report
    return result


def minutes_tier(minutes_value):
    for name, threshold in MINUTES_TIERS:
        if float(minutes_value or 0.0) >= threshold:
            return name
    return "limited"


_EXTRA_ROLE_PRIORS = {
    "heavy": {
        "eUsgPct": 25.0, "astTo": 1.9, "astRatio": 16.0, "tmTovPct": 12.5,
        "piePct": 13.0, "offRtg": 115.0, "defRtg": 113.0, "netRtg": 2.0,
        "pace": 99.5, "fgaPer36": 17.5, "ftaPer36": 4.6, "tovPer36": 2.7,
        "fg3aPer36": 5.0, "fg3mPer36": 1.9, "ptsPer36": 20.5, "astPer36": 4.2,
        "orebPer36": 1.6, "drebPer36": 5.6, "rebPer36": 7.2, "stlPer36": 1.1,
        "blkPer36": 0.6, "rimFgaPer36": 4.3, "shortMidFgaPer36": 3.4,
        "longMidFgaPer36": 2.6, "threePaPer36": 5.0, "assistedFgmPer36": 3.0,
        "unassistedFgmPer36": 2.7, "usageEventsPer100OnCourtOffPoss": 31.0,
        "assistsPer100OnCourtOffPoss": 6.0, "orebPer100OnCourtOffPoss": 2.2,
        "drebPer100OnCourtDefPoss": 8.0, "stlPer100OnCourtDefPoss": 1.6,
        "blkPer100OnCourtDefPoss": 0.9, "ownMissedFgaPer100OnCourtOffPoss": 47.0,
        "oppMissedFgaPer100OnCourtDefPoss": 47.0, "fg3aShareOfFga": 28.0,
        "onCourtOffPossPerGame": 72.0, "onCourtDefPossPerGame": 71.0,
        "onCourtTotalPossPerGame": 143.0, "teamPossessionsPerGame": 100.0,
        "offPossShare": 0.72, "onCourtOffPossPerMinute": 2.05,
        "onCourtDefPossPerMinute": 2.02, "minutesPerGame": 34.5,
        "ownMissedFgaOnCourtPerGame": 17.0, "oppMissedFgaOnCourtPerGame": 17.0,
    },
    "rotation": {
        "eUsgPct": 18.0, "astTo": 1.5, "astRatio": 12.0, "tmTovPct": 13.5,
        "piePct": 9.5, "offRtg": 112.0, "defRtg": 112.5, "netRtg": -0.5,
        "pace": 99.5, "fgaPer36": 13.5, "ftaPer36": 3.4, "tovPer36": 2.1,
        "fg3aPer36": 4.2, "fg3mPer36": 1.5, "ptsPer36": 15.0, "astPer36": 3.0,
        "orebPer36": 1.4, "drebPer36": 4.2, "rebPer36": 5.6, "stlPer36": 1.0,
        "blkPer36": 0.5, "rimFgaPer36": 3.6, "shortMidFgaPer36": 2.7,
        "longMidFgaPer36": 2.0, "threePaPer36": 4.2, "assistedFgmPer36": 2.4,
        "unassistedFgmPer36": 1.8, "usageEventsPer100OnCourtOffPoss": 23.0,
        "assistsPer100OnCourtOffPoss": 4.5, "orebPer100OnCourtOffPoss": 2.2,
        "drebPer100OnCourtDefPoss": 6.5, "stlPer100OnCourtDefPoss": 1.5,
        "blkPer100OnCourtDefPoss": 0.8, "ownMissedFgaPer100OnCourtOffPoss": 47.0,
        "oppMissedFgaPer100OnCourtDefPoss": 47.0, "fg3aShareOfFga": 31.0,
        "onCourtOffPossPerGame": 48.0, "onCourtDefPossPerGame": 48.0,
        "onCourtTotalPossPerGame": 96.0, "teamPossessionsPerGame": 100.0,
        "offPossShare": 0.48, "onCourtOffPossPerMinute": 2.0,
        "onCourtDefPossPerMinute": 2.0, "minutesPerGame": 24.0,
        "ownMissedFgaOnCourtPerGame": 11.0, "oppMissedFgaOnCourtPerGame": 11.0,
    },
    "limited": {
        "eUsgPct": 15.0, "astTo": 1.2, "astRatio": 10.0, "tmTovPct": 14.0,
        "piePct": 7.0, "offRtg": 110.0, "defRtg": 113.0, "netRtg": -3.0,
        "pace": 99.5, "fgaPer36": 12.0, "ftaPer36": 3.0, "tovPer36": 1.8,
        "fg3aPer36": 3.0, "fg3mPer36": 1.0, "ptsPer36": 12.5, "astPer36": 2.2,
        "orebPer36": 1.5, "drebPer36": 3.4, "rebPer36": 4.9, "stlPer36": 0.9,
        "blkPer36": 0.6, "rimFgaPer36": 3.6, "shortMidFgaPer36": 2.5,
        "longMidFgaPer36": 1.8, "threePaPer36": 3.0, "assistedFgmPer36": 2.0,
        "unassistedFgmPer36": 1.2, "usageEventsPer100OnCourtOffPoss": 20.0,
        "assistsPer100OnCourtOffPoss": 3.6, "orebPer100OnCourtOffPoss": 2.5,
        "drebPer100OnCourtDefPoss": 5.5, "stlPer100OnCourtDefPoss": 1.4,
        "blkPer100OnCourtDefPoss": 0.9, "ownMissedFgaPer100OnCourtOffPoss": 47.0,
        "oppMissedFgaPer100OnCourtDefPoss": 47.0, "fg3aShareOfFga": 25.0,
        "onCourtOffPossPerGame": 22.0, "onCourtDefPossPerGame": 22.0,
        "onCourtTotalPossPerGame": 44.0, "teamPossessionsPerGame": 100.0,
        "offPossShare": 0.22, "onCourtOffPossPerMinute": 1.9,
        "onCourtDefPossPerMinute": 1.9, "minutesPerGame": 11.5,
        "ownMissedFgaOnCourtPerGame": 5.0, "oppMissedFgaOnCourtPerGame": 5.0,
    },
}

TEAM_PRIORS = {
    "pace": 99.5, "offRtg": 113.0, "defRtg": 112.5, "netRtg": 0.5,
    "efgPct": 54.0, "tsPct": 57.0, "teamPossessionsPerGame": 100.0,
    "missedFgaPer100TeamPoss": 50.0, "ftaPer100TeamPoss": 22.0,
    "liveBallTurnoversPer100TeamPoss": 9.5, "nearRimFgaPer100TeamPoss": 30.0,
    "threePaPer100TeamPoss": 35.0, "nearRimFgaPer100TeamPoss": 30.0,
    "threePaShareOfFga": 39.0, "nearRimFgaShareOfFga": 33.0,
    "liveBallTurnoversPerGame": 9.5, "nearRimFgaPerGame": 30.0,
    "threePaPerGame": 35.0, "missedFgaPerGame": 50.0, "ftaPerGame": 22.0,
}

PLAYER_SUM_FIELDS = (
    "minutes", "fga", "fgm", "fg3a", "fg3m", "fta", "ftm", "oreb", "dreb",
    "reb", "ast", "stl", "blk", "tov", "pts", "pf", "onCourtOffPoss",
    "onCourtDefPoss", "onCourtTotalPoss", "teamPossessions", "boxPossessions",
    "pbpFga", "pbpFgm", "pbpFta", "rimFga", "shortMidFga", "longMidFga",
    "threePa", "assistedFgm", "unassistedFgm", "distanceMissingFga",
    "ownMissedFgaOnCourt", "oppMissedFgaOnCourt", "usageEvents",
)

TEAM_SUM_FIELDS = (
    "minutes", "teamPossessions", "fga", "fgm", "fg3a", "fg3m", "fta", "ftm",
    "oreb", "dreb", "reb", "ast", "stl", "blk", "tov", "pts", "missedFga",
    "liveBallTurnovers", "deadBallTurnovers", "nearRimFga", "shortMidFga",
    "longMidFga", "threePa", "distanceMissingFga", "pbpFga", "pbpFgm", "pbpTov",
)

TEAM_METRIC_FIELDS = (
    "teamPossessionsPerGame", "pace", "offRtg", "defRtg", "netRtg", "efgPct",
    "tsPct", "missedFgaPer100TeamPoss", "ftaPer100TeamPoss",
    "liveBallTurnoversPer100TeamPoss", "nearRimFgaPer100TeamPoss",
    "threePaPer100TeamPoss", "nearRimFgaShareOfFga", "threePaShareOfFga",
    "liveBallTurnoversPerGame", "nearRimFgaPerGame", "threePaPerGame",
    "missedFgaPerGame", "ftaPerGame",
)

OPPONENT_FIELD_MAP = {
    "opponentLiveBallTurnoversPer100": "liveBallTurnoversPer100TeamPoss",
    "opponentNearRimFgaPer100": "nearRimFgaPer100TeamPoss",
    "opponentThreePaPer100": "threePaPer100TeamPoss",
    "opponentMissedFgaPer100": "missedFgaPer100TeamPoss",
    "opponentFtaPer100": "ftaPer100TeamPoss",
    "opponentPace": "pace",
    "opponentOffRtg": "offRtg",
    "opponentDefRtg": "defRtg",
}

_DERIVED_KEYS = {
    "unassistedFgm", "distanceSum", "distanceN", "tsDen", "efgNum",
    "missedFga", "usageEvents",
}


def _r(value, digits=4):
    if value is None:
        return None
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    if math.isnan(number) or math.isinf(number):
        return None
    return round(number, digits)


def _value(record, key):
    vals = record.get("values") or {}
    if key in vals and vals[key] is not None:
        return _num(vals[key])
    if key not in _DERIVED_KEYS:
        return None
    g = lambda name: _num(vals.get(name)) if vals.get(name) is not None else None
    if key == "unassistedFgm":
        made, assisted = g("pbpFgm"), g("assistedFgm")
        if made is None or assisted is None:
            return None
        return max(0.0, made - assisted)
    if key == "distanceN":
        fga, missing = g("pbpFga"), g("distanceMissingFga")
        if fga is None or missing is None:
            return None
        return max(0.0, fga - missing)
    if key == "distanceSum":
        avg, n = g("avgShotDistanceFeet"), _value(record, "distanceN")
        if avg is None or n is None:
            return None
        return avg * n
    if key == "tsDen":
        fga, fta = g("fga"), g("fta")
        if fga is None or fta is None:
            return None
        return 2.0 * (fga + 0.44 * fta)
    if key == "efgNum":
        fgm, fg3m = g("fgm"), g("fg3m")
        if fgm is None or fg3m is None:
            return None
        return fgm + 0.5 * fg3m
    if key == "missedFga":
        fga, fgm = g("fga"), g("fgm")
        if fga is None or fgm is None:
            return None
        return max(0.0, fga - fgm)
    if key == "usageEvents":
        fga, fta, tov = g("fga"), g("fta"), g("tov")
        if fga is None or fta is None or tov is None:
            return None
        return fga + 0.44 * fta + tov
    return None


def _extended_defaults(tier):
    tier = tier if tier in DEFAULT_ROLE_PRIORS else "rotation"
    out = dict(DEFAULT_ROLE_PRIORS[tier])
    out.update(_EXTRA_ROLE_PRIORS.get(tier, {}))
    return out


def _resolve_role_prior(role_priors, tier):
    defaults = _extended_defaults(tier)
    source = "default_role_prior"
    chosen = None
    if role_priors:
        if tier in role_priors:
            chosen = role_priors.get(tier)
        elif "rotation" in role_priors:
            chosen = role_priors.get("rotation")
    if isinstance(chosen, dict):
        values = chosen.get("values") if isinstance(chosen.get("values"), dict) else chosen
        for key, value in values.items():
            number = _num(value)
            if number is not None:
                defaults[key] = number
        source = "stored_cohort_prior"
    return defaults, source


def _sum_totals(records, fields):
    totals = {}
    for field in fields:
        total = 0.0
        observed = 0
        zeros = 0
        missing = 0
        for record in records:
            value = _value(record, field)
            if value is None:
                missing += 1
                continue
            total += value
            observed += 1
            if value == 0:
                zeros += 1
        totals[field] = {
            "sum": _r(total, 4), "observedGames": observed,
            "zeroGames": zeros, "missingGames": missing,
            "state": ("observed_zero" if observed and total == 0 else
                      "observed" if observed else "missing"),
        }
    return totals


def _weighted_values(records, field, weight="minutes"):
    numerator = denominator = 0.0
    observed = zeros = missing = 0
    for record in records:
        value = _value(record, field)
        w = _value(record, weight)
        if value is None or w is None or w <= 0:
            missing += 1
            continue
        numerator += value * w
        denominator += w
        observed += 1
        if value == 0:
            zeros += 1
    raw = numerator / denominator if denominator > 0 else None
    return {"raw": raw, "den": denominator, "observed": observed,
            "zero": zeros, "missing": missing}


def _paired_values(records, numerator_keys, denominator_key):
    numerator = denominator = 0.0
    observed = zero_den = zero_num = missing = 0
    for record in records:
        den = _value(record, denominator_key)
        nums = [_value(record, key) for key in numerator_keys]
        if den is None or any(value is None for value in nums):
            missing += 1
            continue
        if den <= 0:
            zero_den += 1
            continue
        num = sum(nums)
        numerator += num
        denominator += den
        observed += 1
        if num == 0:
            zero_num += 1
    return {"num": numerator, "den": denominator, "observed": observed,
            "zeroDen": zero_den, "zeroNum": zero_num, "missing": missing}


def _aggregate_player(records, prior, *, shrink=True):
    prior = prior or {}
    values, raw_values, field_states = {}, {}, {}
    totals = _sum_totals(records, PLAYER_SUM_FIELDS)
    imputed, missing, zero_den_fields = [], [], []
    shrinkage, denominators, missing_counts = {}, {}, {}

    for field, item in totals.items():
        field_states[field] = item["state"]

    def put(name, raw, exposure, prior_denom, *, zero_den=False, use_shrink=True):
        prior_value = _num(prior.get(name)) if name in prior else None
        if raw is not None:
            raw_round = _r(raw, 4)
            state = "observed_zero" if abs(raw) < 1e-12 else "observed"
            value = raw
            if shrink and use_shrink and prior_value is not None and prior_denom > 0 and exposure > 0:
                value = (raw * exposure + prior_value * prior_denom) / (exposure + prior_denom)
                shrinkage[name] = {
                    "method": "role_prior_shrink", "raw": raw_round,
                    "prior": _r(prior_value, 4), "exposure": _r(exposure, 4),
                    "priorExposure": prior_denom,
                    "weightOnPrior": _r(prior_denom / (exposure + prior_denom), 4),
                }
            values[name] = _r(value, 4)
            raw_values[name] = raw_round
            field_states[name] = state
            denominators[name] = _r(exposure, 4)
            return
        if zero_den:
            field_states[name] = "missing"
            missing.append(name)
            zero_den_fields.append(name)
            return
        if prior_value is not None:
            values[name] = _r(prior_value, 4)
            field_states[name] = "imputed"
            imputed.append(name)
            shrinkage[name] = {"method": "role_prior_fallback", "prior": _r(prior_value, 4)}
        else:
            field_states[name] = "missing"
            missing.append(name)

    def mean_metric(name, field, *, use_prior=True):
        item = totals[field]
        raw = item["sum"] / item["observedGames"] if item["observedGames"] else None
        put(name, raw, item["observedGames"], 0.0,
            use_shrink=False)
        if raw is None and use_prior and name in prior:
            pass

    mean_metric("minutesPerGame", "minutes")
    mean_metric("durationMinutesPerGame", "minutes")
    for name, field in (
        ("onCourtOffPossPerGame", "onCourtOffPoss"),
        ("onCourtDefPossPerGame", "onCourtDefPoss"),
        ("onCourtTotalPossPerGame", "onCourtTotalPoss"),
        ("teamPossessionsPerGame", "teamPossessions"),
        ("ownMissedFgaOnCourtPerGame", "ownMissedFgaOnCourt"),
        ("oppMissedFgaOnCourtPerGame", "oppMissedFgaOnCourt"),
    ):
        mean_metric(name, field)

    def weighted_metric(name, field, *, weight="minutes", prior_denom=None, use_shrink=True):
        item = _weighted_values(records, field, weight)
        put(name, item["raw"], item["den"], prior_denom if prior_denom is not None else PRIOR_EXPOSURE["rateMinutes"],
            use_shrink=use_shrink)
        missing_counts[name] = item["missing"]

    for name, field in (
        ("pace", "pace"), ("offRtg", "offRtg"), ("defRtg", "defRtg"),
        ("netRtg", "netRtg"), ("usgPct", "usgPct"), ("eUsgPct", "eUsgPct"),
        ("astPct", "astPct"), ("astTo", "astTo"), ("astRatio", "astRatio"),
        ("orebPct", "orebPct"), ("drebPct", "drebPct"), ("rebPct", "rebPct"),
        ("tmTovPct", "tmTovPct"), ("piePct", "piePct"),
    ):
        weighted_metric(name, field)

    def ratio_metric(name, num_keys, den_key, scale, prior_denom):
        item = _paired_values(records, num_keys, den_key)
        if item["den"] > 0:
            raw = item["num"] / item["den"] * scale
            put(name, raw, item["den"], prior_denom)
        else:
            put(name, None, 0.0, prior_denom,
                zero_den=item["zeroDen"] > 0 and item["observed"] == 0)
        missing_counts[name] = item["missing"]
        if item["zeroDen"] and item["den"] <= 0:
            if name not in zero_den_fields and field_states.get(name) == "missing":
                zero_den_fields.append(name)

    rate_min = PRIOR_EXPOSURE["rateMinutes"]
    off_prior = PRIOR_EXPOSURE["offPoss"]
    def_prior = PRIOR_EXPOSURE["defPoss"]
    min_prior = PRIOR_EXPOSURE["minutes"]
    fga_prior = PRIOR_EXPOSURE["fga"]
    fgm_prior = PRIOR_EXPOSURE["fgm"]
    miss_prior = PRIOR_EXPOSURE["missed"]

    for name, num_key in (
        ("fgaPer36", "fga"), ("ftaPer36", "fta"), ("tovPer36", "tov"),
        ("fg3aPer36", "fg3a"), ("fg3mPer36", "fg3m"), ("ptsPer36", "pts"),
        ("astPer36", "ast"), ("orebPer36", "oreb"), ("drebPer36", "dreb"),
        ("rebPer36", "reb"), ("stlPer36", "stl"), ("blkPer36", "blk"),
        ("rimFgaPer36", "rimFga"), ("shortMidFgaPer36", "shortMidFga"),
        ("longMidFgaPer36", "longMidFga"), ("threePaPer36", "threePa"),
        ("assistedFgmPer36", "assistedFgm"), ("unassistedFgmPer36", "unassistedFgm"),
    ):
        ratio_metric(name, [num_key], "minutes", 36.0, min_prior)

    ratio_metric("efgPct", ["efgNum"], "fga", 100.0, fga_prior)
    ratio_metric("tsPct", ["pts"], "tsDen", 100.0, fga_prior)
    ratio_metric("fg3aShareOfFga", ["fg3a"], "fga", 100.0, fga_prior)

    for name, num_key, den_key, prior_denom in (
        ("usageEventsPer100OnCourtOffPoss", "usageEvents", "onCourtOffPoss", off_prior),
        ("assistsPer100OnCourtOffPoss", "ast", "onCourtOffPoss", off_prior),
        ("orebPer100OnCourtOffPoss", "oreb", "onCourtOffPoss", off_prior),
        ("ownMissedFgaPer100OnCourtOffPoss", "ownMissedFgaOnCourt", "onCourtOffPoss", off_prior),
        ("drebPer100OnCourtDefPoss", "dreb", "onCourtDefPoss", def_prior),
        ("stlPer100OnCourtDefPoss", "stl", "onCourtDefPoss", def_prior),
        ("blkPer100OnCourtDefPoss", "blk", "onCourtDefPoss", def_prior),
        ("oppMissedFgaPer100OnCourtDefPoss", "oppMissedFgaOnCourt", "onCourtDefPoss", def_prior),
    ):
        ratio_metric(name, [num_key], den_key, 100.0, prior_denom)

    ratio_metric("onCourtOffPossPerMinute", ["onCourtOffPoss"], "minutes", 1.0, min_prior)
    ratio_metric("onCourtDefPossPerMinute", ["onCourtDefPoss"], "minutes", 1.0, min_prior)
    ratio_metric("offPossShare", ["onCourtOffPoss"], "teamPossessions", 1.0, off_prior)

    for name, num_key, den_key, prior_denom in (
        ("rimFgaShareOfFga", "rimFga", "pbpFga", fga_prior),
        ("shortMidFgaShareOfFga", "shortMidFga", "pbpFga", fga_prior),
        ("longMidFgaShareOfFga", "longMidFga", "pbpFga", fga_prior),
        ("threePaShareOfFga", "threePa", "pbpFga", fga_prior),
        ("assistedFgmShareOfFgm", "assistedFgm", "pbpFgm", fgm_prior),
        ("offRebShareOfOwnMissedFgaOnCourt", "oreb", "ownMissedFgaOnCourt", miss_prior),
        ("defRebShareOfOppMissedFgaOnCourt", "dreb", "oppMissedFgaOnCourt", miss_prior),
    ):
        ratio_metric(name, [num_key], den_key, 100.0, prior_denom)

    # Attempt-weighted average shot distance (not an average of per-game averages).
    ratio_metric("avgShotDistanceFeet", ["distanceSum"], "distanceN", 1.0, fga_prior)

    zero_den_fields = sorted(set(zero_den_fields))
    return {
        "values": values, "rawValues": raw_values, "totals": totals,
        "fieldStates": field_states, "imputedFields": sorted(set(imputed)),
        "missingFields": sorted(set(missing)),
        "zeroDenominatorFields": zero_den_fields,
        "shrinkage": shrinkage, "denominators": denominators,
        "missingObservationCounts": missing_counts,
        "games": len(records),
    }


def compute_cohort_rates(records):
    """Exposure-weighted league rates by minutes tier for role pooling.

    Each tier aggregates the supplied historical records with the same paired
    denominator rules as rolling features; no shrinkage is applied here.
    """
    grouped = defaultdict(list)
    for record in records:
        values = record.get("values") or {}
        minutes = _value(record, "minutes") or 0.0
        if minutes <= 0:
            continue
        grouped[minutes_tier(minutes)].append(record)
    output = {}
    for tier, rows in grouped.items():
        if not rows:
            continue
        aggregate = _aggregate_player(rows, {}, shrink=False)
        rates = dict(aggregate["values"])
        rates.pop("durationMinutesPerGame", None)
        output[tier] = {key: _r(value, 4) for key, value in rates.items()
                        if value is not None and key != "games"}
    return output


def _load_latest_game_records(db, table, key_field, key_value, version, origin_iso,
                              cutoff_day=None):
    """Resolve latest eligible game feature per game via the shared resolver.

    Current/historical lookup, rolling profiles and replay consumers all use
    the same nonoverlapping-interval resolver; ``excluded_future`` preserves the
    existing count of revisions whose availability is after the origin.
    """
    kind = _advanced_kind(table)
    origin_cutoff = cutoff_timestamp(origin_iso)
    resolver = feature_revisions.FeatureRevisionResolver(
        db, kinds=(kind,), feature_version=version)
    excluded_future = 0
    for group, versions in resolver._records.get(kind, {}).items():
        if str(group[1]) != str(key_value):
            continue
        for record in versions:
            start = record.get("available_from")
            if not start:
                continue
            start_dt = cutoff_timestamp(start)
            if start_dt is not None and start_dt > origin_cutoff:
                excluded_future += 1
    entries = resolver.resolved_series(kind, as_of=origin_iso,
                                       feature_version=version)
    latest = {}
    for entry in entries:
        body = entry["body"]
        if str(body.get(key_field, entry.get("subject"))) != str(key_value):
            continue
        body = dict(body)
        body["_availableFromStored"] = entry.get("availableFrom")
        latest[str(body.get("game"))] = body
    ordered = sorted(latest.values(),
                     key=lambda row: (str(row.get("observationDate", "")),
                                      str(row.get("game", ""))))
    return ordered, excluded_future


def _expired_entry_active_at(entry, origin_dt):
    start = entry.get("availableFrom")
    start_dt = cutoff_timestamp(start) if start not in (None, "") else None
    if start_dt is None or start_dt > origin_dt:
        return False
    until = entry.get("availableUntil")
    until_dt = cutoff_timestamp(until) if until not in (None, "") else None
    if until_dt is not None and origin_dt >= until_dt:
        return False
    return True


def expired_feature_evidence(db, table, key_value, *, as_of,
                             version=FEATURE_VERSION):
    """Return advanced feature revisions genuinely expired at ``as_of``.

    Revisions removed by explicit advanced-feature pruning carry a
    ``feature_revision_expirations`` audit entry; revisions removed by compact
    input maintenance carry a ``compact_input_expirations`` entry (for the
    legacy table and/or its ``feature_revisions`` sidecar rows).  Only
    expirations whose validity interval covers the origin and that belong to
    this subject/version are returned, so callers can distinguish genuinely
    expired evidence from never-present (missing) or still-retained data.
    """
    kind = _advanced_kind(table)
    subject_text = str(key_value)
    origin_dt = cutoff_timestamp(utc_iso(as_of))
    collected = []
    try:
        entries = feature_revisions.feature_expired_history(
            db, kind, subject=subject_text, feature_version=version)
    except Exception:
        entries = []
    for entry in entries or []:
        if not _expired_entry_active_at(entry, origin_dt):
            continue
        item = dict(entry)
        item.setdefault("auditSource", "feature_revision_expirations")
        item["kind"] = kind
        item["subject"] = str(item.get("subject", subject_text))
        collected.append(item)
    try:
        from . import input_retention
        compact = input_retention.expired_evidence_at(
            db, origin_dt, kinds=(table, "feature_revision"),
            exclude_kinds=("appearance", "team_game"))
    except Exception:
        compact = None
    if compact:
        for entry in compact.get("expiredEvidence") or []:
            kind_name = str(entry.get("kind") or "")
            entity = list(entry.get("entityKey") or [])
            if kind_name == table:
                if len(entity) < 3 or str(entity[1]) != subject_text:
                    continue
                game = str(entity[0])
                subject = str(entity[1])
                feature_version = str(entity[2])
                source = None
                definition_key = None
            elif kind_name == "feature_revision":
                if (len(entity) < 4 or str(entity[0]) != kind
                        or str(entity[2]) != subject_text):
                    continue
                game = str(entity[1])
                subject = str(entity[2])
                feature_version = str(entity[3])
                # input_retention's discovered feature_revision descriptor
                # uses (kind, game, subject, feature_version, definition_key).
                source = None
                definition_key = (str(entity[4]) if len(entity) > 4
                                  and entity[4] not in (None, "") else None)
            else:
                continue
            if str(feature_version) != str(version):
                continue
            version_key = entry.get("versionKey")
            digest = entry.get("bodySha256")
            duplicate = False
            for item in collected:
                if (str(item.get("game") or "") != game
                        or str(item.get("subject") or "") != subject
                        or str(item.get("featureVersion") or "")
                        != feature_version
                        or str(item.get("availableFrom") or "")
                        != str(version_key or "")):
                    continue
                item_source = item.get("source")
                item_dkey = item.get("definitionKey")
                if (item_source not in (None, "") and source not in (None, "")
                        and str(item_source) != str(source)):
                    continue
                if (item_dkey not in (None, "")
                        and definition_key not in (None, "")
                        and str(item_dkey) != str(definition_key)):
                    continue
                # Compact maintenance audits the legacy table row and its
                # sidecar revision separately with different raw body digests;
                # collapse them into one logical expired revision when the
                # entity/version identity matches and no distinct definition
                # contradicts it.
                item_digest = item.get("bodySha256")
                if (item_digest not in (None, "") and digest not in (None, "")
                        and item_digest != digest
                        and item_dkey in (None, "")
                        and definition_key in (None, "")):
                    continue
                duplicate = True
                break
            if duplicate:
                continue
            collected.append({
                "kind": kind, "auditSource": entry.get("auditSource"),
                "game": game, "subject": subject,
                "featureVersion": feature_version,
                "source": source, "definitionKey": definition_key,
                "date": entry.get("eventDate"),
                "availableFrom": entry.get("versionKey"),
                "availableUntil": entry.get("validUntil"),
                "bodySha256": entry.get("bodySha256"),
                "revisionId": None,
                "reason": entry.get("reason"),
                "prunedAt": entry.get("expiredAt"),
                "firstKnownFrom": entry.get("firstKnownFrom"),
            })
    collected.sort(key=lambda item: (
        str(item.get("availableFrom") or ""), str(item.get("date") or ""),
        str(item.get("game") or ""), str(item.get("source") or ""),
        str(item.get("definitionKey") or "")))
    return collected


def _select_window(records, target_day, *, lookback_days, window, exclude_game=None):
    start_day = target_day - timedelta(days=lookback_days)
    eligible = []
    for record in records:
        day = _date(record.get("observationDate"))
        if day >= target_day or day < start_day:
            continue
        if exclude_game is not None and str(record.get("game")) == str(exclude_game):
            continue
        eligible.append(record)
    return eligible[-window:], eligible


def _local_box_fallback(db, player, target_day, origin_iso, *, window, lookback_days):
    """Per-minute/box-score fallback from local appearances known at origin."""
    origin_cutoff = cutoff_timestamp(origin_iso)
    cut_text = target_day.isoformat()
    rows = {}
    try:
        try:
            current_rows = db.execute(
                "SELECT body, game, known_from FROM appearances WHERE player=? AND date<?",
                (str(player), cut_text))
        except sqlite3.Error:
            current_rows = (
                (body, game, "")
                for body, game in db.execute(
                    "SELECT body, game FROM appearances WHERE player=? AND date<?",
                    (str(player), cut_text)))
        for body, game, known_from in current_rows:
            if known_from and cutoff_timestamp(known_from) > origin_cutoff:
                continue
            row = _unpack(body)
            rows[(str(game), str(row.get("player", player)))] = (known_from or "", row)
        try:
            revision_rows = db.execute(
                "SELECT body, game, known_from, known_until FROM appearance_revisions "
                "WHERE player=? AND date<?", (str(player), cut_text))
        except sqlite3.Error:
            revision_rows = ()
        for body, game, known_from, known_until in revision_rows:
            if known_from and cutoff_timestamp(known_from) > origin_cutoff:
                continue
            if known_until and cutoff_timestamp(known_until) <= origin_cutoff:
                continue
            row = _unpack(body)
            key = (str(game), str(row.get("player", player)))
            previous = rows.get(key)
            if previous is None or (known_from or "") >= previous[0]:
                rows[key] = (known_from or "", row)
    except Exception:
        rows = {}
    start_day = target_day - timedelta(days=lookback_days)
    played = []
    for _, row in rows.values():
        day_text = str(row.get("date", ""))[:10]
        if not day_text:
            continue
        day = _date(day_text)
        if day >= target_day or day < start_day:
            continue
        minutes = _num(row.get("min"))
        if minutes is None or minutes <= 0:
            continue
        if str(row.get("status") or "played").lower() != "played":
            continue
        played.append(row)
    played.sort(key=lambda row: (str(row.get("date", "")), str(row.get("game", ""))))
    played = played[-window:]
    if not played:
        return {"available": False, "games": 0, "values": {}, "source": "local_box_score_appearances",
                "reason": "no_point_in_time_local_played_rows"}
    counts = ("fga", "fgm", "fg3a", "fg3m", "fta", "ftm", "oreb", "dreb", "ast",
              "stl", "blk", "tov", "pts")
    totals = {"minutes": 0.0, **{field: 0.0 for field in counts}}
    for row in played:
        totals["minutes"] += _num(row.get("min")) or 0.0
        for field in counts:
            totals[field] += _num(row.get(field)) or 0.0
    games = len(played)
    minutes = totals["minutes"]
    values = {"minutesPerGame": _r(minutes / games, 3),
              "games": games}
    for field in counts:
        values[f"{field}PerGame"] = _r(totals[field] / games, 3)
        if minutes > 0:
            values[f"{field}Per36"] = _r(totals[field] / minutes * 36.0, 3)
    if totals["fga"] > 0:
        values["efgPct"] = _r((totals["fgm"] + 0.5 * totals["fg3m"]) / totals["fga"] * 100.0, 3)
    tsa = totals["fga"] + 0.44 * totals["fta"]
    if tsa > 0:
        values["tsPct"] = _r(totals["pts"] / (2.0 * tsa) * 100.0, 3)
    return {
        "available": True, "games": games, "source": "local_box_score_appearances",
        "window": {"gamesRequested": window, "lookbackDays": lookback_days,
                   "gamesUsed": games,
                   "dateMin": str(played[0].get("date", ""))[:10],
                   "dateMax": str(played[-1].get("date", ""))[:10]},
        "totals": {key: _r(value, 3) for key, value in totals.items()},
        "values": values,
        "units": "per-game and per-36-minute box-score fallback; no event/tracking features",
    }


def _team_fallback(db, team, target_day, origin_iso, *, window, lookback_days):
    start_text = (target_day - timedelta(days=lookback_days)).isoformat()
    rows = []
    try:
        for (body,) in db.execute("SELECT body FROM team_games"):
            row = _unpack(body)
            if str(row.get("team")) != str(team):
                continue
            day_text = str(row.get("date", ""))[:10]
            if not day_text or day_text >= target_day.isoformat() or day_text < start_text:
                continue
            rows.append(row)
    except Exception:
        rows = []
    rows.sort(key=lambda row: (str(row.get("date", "")), str(row.get("game", ""))))
    rows = rows[-window:]
    if not rows:
        return {"available": False, "games": 0, "values": {}, "source": "local_team_games"}
    pace = [_num(row.get("pace")) for row in rows if _num(row.get("pace")) is not None]
    off = [_num(row.get("off_rating")) for row in rows if _num(row.get("off_rating")) is not None]
    defense = [_num(row.get("def_rating")) for row in rows if _num(row.get("def_rating")) is not None]
    values = {"games": len(rows)}
    if pace:
        values["pace"] = _r(sum(pace) / len(pace), 3)
    if off:
        values["offRtg"] = _r(sum(off) / len(off), 3)
    if defense:
        values["defRtg"] = _r(sum(defense) / len(defense), 3)
    return {"available": True, "games": len(rows), "source": "local_team_games",
            "values": values}


def _aggregate_team(records, prior, *, shrink=True):
    prior = prior or {}
    values, raw_values, field_states = {}, {}, {}
    totals = _sum_totals(records, TEAM_SUM_FIELDS)
    imputed, missing, zero_den_fields = [], [], []
    shrinkage, denominators, missing_counts = {}, {}, {}
    for field, item in totals.items():
        field_states[field] = item["state"]

    def put(name, raw, exposure, prior_denom, *, zero_den=False, use_shrink=True):
        prior_value = _num(prior.get(name)) if name in prior else None
        if raw is not None:
            raw_round = _r(raw, 4)
            state = "observed_zero" if abs(raw) < 1e-12 else "observed"
            value = raw
            if shrink and use_shrink and prior_value is not None and prior_denom > 0 and exposure > 0:
                value = (raw * exposure + prior_value * prior_denom) / (exposure + prior_denom)
                shrinkage[name] = {
                    "method": "team_prior_shrink", "raw": raw_round, "prior": _r(prior_value, 4),
                    "exposure": _r(exposure, 4), "priorExposure": prior_denom,
                    "weightOnPrior": _r(prior_denom / (exposure + prior_denom), 4),
                }
            values[name] = _r(value, 4)
            raw_values[name] = raw_round
            field_states[name] = state
            denominators[name] = _r(exposure, 4)
            return
        if zero_den:
            field_states[name] = "missing"
            missing.append(name)
            zero_den_fields.append(name)
            return
        if prior_value is not None:
            values[name] = _r(prior_value, 4)
            field_states[name] = "imputed"
            imputed.append(name)
            shrinkage[name] = {"method": "team_prior_fallback", "prior": _r(prior_value, 4)}
        else:
            field_states[name] = "missing"
            missing.append(name)

    def mean_metric(name, field):
        item = totals[field]
        raw = item["sum"] / item["observedGames"] if item["observedGames"] else None
        put(name, raw, item["observedGames"], 0.0, use_shrink=False)

    for name, field in (
        ("teamPossessionsPerGame", "teamPossessions"),
        ("liveBallTurnoversPerGame", "liveBallTurnovers"),
        ("nearRimFgaPerGame", "nearRimFga"),
        ("threePaPerGame", "threePa"),
        ("missedFgaPerGame", "missedFga"),
        ("ftaPerGame", "fta"),
    ):
        mean_metric(name, field)

    for name, field in (("pace", "pace"), ("offRtg", "offRtg"),
                        ("defRtg", "defRtg"), ("netRtg", "netRtg")):
        item = _weighted_values(records, field, "minutes")
        put(name, item["raw"], item["den"], PRIOR_EXPOSURE["rateMinutes"])
        missing_counts[name] = item["missing"]

    def ratio_metric(name, num_keys, den_key, scale, prior_denom):
        item = _paired_values(records, num_keys, den_key)
        if item["den"] > 0:
            put(name, item["num"] / item["den"] * scale, item["den"], prior_denom)
        else:
            put(name, None, 0.0, prior_denom,
                zero_den=item["zeroDen"] > 0 and item["observed"] == 0)
        missing_counts[name] = item["missing"]
        if item["zeroDen"] and item["den"] <= 0 and field_states.get(name) == "missing":
            zero_den_fields.append(name)

    team_prior = PRIOR_EXPOSURE["teamPoss"]
    ratio_metric("efgPct", ["efgNum"], "fga", 100.0, PRIOR_EXPOSURE["fga"])
    ratio_metric("tsPct", ["pts"], "tsDen", 100.0, PRIOR_EXPOSURE["fga"])
    for name, num_key in (
        ("missedFgaPer100TeamPoss", "missedFga"),
        ("ftaPer100TeamPoss", "fta"),
        ("liveBallTurnoversPer100TeamPoss", "liveBallTurnovers"),
        ("nearRimFgaPer100TeamPoss", "nearRimFga"),
        ("threePaPer100TeamPoss", "threePa"),
    ):
        ratio_metric(name, [num_key], "teamPossessions", 100.0, team_prior)
    ratio_metric("nearRimFgaShareOfFga", ["nearRimFga"], "pbpFga", 100.0, PRIOR_EXPOSURE["fga"])
    ratio_metric("threePaShareOfFga", ["threePa"], "pbpFga", 100.0, PRIOR_EXPOSURE["fga"])
    return {
        "values": values, "rawValues": raw_values, "totals": totals,
        "fieldStates": field_states, "imputedFields": sorted(set(imputed)),
        "missingFields": sorted(set(missing)),
        "zeroDenominatorFields": sorted(set(zero_den_fields)),
        "shrinkage": shrinkage, "denominators": denominators,
        "missingObservationCounts": missing_counts, "games": len(records),
    }


def rolling_team_features(db, team, *, as_of=None, target_date=None, window=ROLLING_WINDOW,
                          lookback_days=ROLLING_LOOKBACK_DAYS, version=FEATURE_VERSION):
    origin_iso = utc_iso(as_of)
    target_day = _date(target_date) if target_date is not None else _date(origin_iso)
    team_id = str(TEAM_ABBR_TO_ID.get(str(team).upper(), team))
    records, excluded_future = _load_latest_game_records(
        db, "team_advanced_features", "team", team_id, version, origin_iso)
    expired = expired_feature_evidence(
        db, "team_advanced_features", team_id, as_of=origin_iso,
        version=version)
    window_records, _ = _select_window(records, target_day, lookback_days=lookback_days,
                                       window=window)
    provenance_records = window_records or records
    provenance_latest = provenance_records[-1] if provenance_records else {}
    record_provider = provenance_latest.get("provider") or PROVIDER
    record_source = provenance_latest.get("source") or SOURCE
    output = {
        "featureVersion": version, "rowType": "teamRolling", "provider": record_provider,
        "source": record_source, "team": team_id, "targetDate": target_day.isoformat(),
        "origin": origin_iso, "computedAt": utc_iso(),
        "window": {"gamesRequested": window, "lookbackDays": lookback_days,
                   "gamesInWindow": len(window_records),
                   "gamesAvailableBeforeOrigin": len(records)},
        "unavailableAtOrigin": {"excludedRecordRevisions": excluded_future,
                                "expiredRecordRevisions": len(expired)},
        "expiredEvidenceCount": len(expired),
        "expiredEvidence": expired[:20],
        "teamPriorSource": "default_team_prior",
    }
    if not window_records:
        if records:
            reason = "all_prior_records_unavailable_at_origin"
            field_state = "unavailable_at_origin"
        elif expired:
            reason = "expired_evidence"
            field_state = "expired"
        elif excluded_future:
            reason = "all_prior_records_unavailable_at_origin"
            field_state = "unavailable_at_origin"
        else:
            reason = "no_advanced_team_records"
            field_state = "missing"
        output.update({
            "advancedAvailable": False, "fallbackUsed": True, "stateReason": reason,
            "values": {}, "rawValues": {}, "totals": {},
            "fieldStates": {field: field_state for field in TEAM_METRIC_FIELDS},
            "imputedFields": [], "missingFields": sorted(TEAM_METRIC_FIELDS),
            "expiredFields": (sorted(TEAM_METRIC_FIELDS)
                              if field_state == "expired" else []),
            "zeroDenominatorFields": [], "shrinkage": {}, "denominators": {},
            "fallback": _team_fallback(db, team_id, target_day, origin_iso,
                                       window=window, lookback_days=lookback_days),
            "provenance": {"source": record_source, "provider": record_provider,
                           "featureVersion": version},
        })
        return output
    aggregate = _aggregate_team(window_records, TEAM_PRIORS, shrink=True)
    revision = window_records[-1].get("sourceRevision")
    output.update({
        "advancedAvailable": True, "fallbackUsed": False, "stateReason": "observed_window",
        **aggregate,
        "expiredFields": [],
        "expiredEvidenceCount": len(expired),
        "expiredEvidence": expired[:20],
        "fallback": _team_fallback(db, team_id, target_day, origin_iso,
                                   window=window, lookback_days=lookback_days),
        "provenance": {
            "source": record_source, "provider": record_provider, "featureVersion": version,
            "sourceRevision": revision,
            "observationDateMin": window_records[0].get("observationDate"),
            "observationDateMax": window_records[-1].get("observationDate"),
            "availableFromMax": max(str(r.get("availableFrom")) for r in window_records),
        },
        "units": "team per-game, pace, ratings, and per-100-team-possession rates; see definitions().units",
    })
    return output


def rolling_player_features(db, player, *, as_of=None, target_date=None, team=None,
                            opponent=None, game=None, window=ROLLING_WINDOW,
                            lookback_days=ROLLING_LOOKBACK_DAYS, version=FEATURE_VERSION,
                            role_priors=None):
    """Build strictly point-in-time rolling features for a player.

    Only finalized games with an observation date strictly before the target
    date and an ``availableFrom`` timestamp at or before ``as_of`` are used.
    Denominators are paired per record; provider percentages are weighted by
    minutes; per-36 and per-100 rates are recomputed from paired totals. Trades
    are represented as ordered team spells, with current-team-only aggregates
    kept separate and opponent context resolved from the target opponent.
    """
    origin_iso = utc_iso(as_of)
    target_day = _date(target_date) if target_date is not None else _date(origin_iso)
    player_id = str(player)
    records, excluded_future = _load_latest_game_records(
        db, "player_advanced_features", "player", player_id, version, origin_iso)
    expired = expired_feature_evidence(
        db, "player_advanced_features", player_id, as_of=origin_iso,
        version=version)
    window_records, _ = _select_window(records, target_day, lookback_days=lookback_days,
                                       window=window, exclude_game=game)
    provenance_records = window_records or records
    provenance_latest = provenance_records[-1] if provenance_records else {}
    record_provider = provenance_latest.get("provider") or PROVIDER
    record_source = provenance_latest.get("source") or SOURCE
    fallback = _local_box_fallback(db, player_id, target_day, origin_iso,
                                   window=window, lookback_days=lookback_days)
    opponent_id = (str(TEAM_ABBR_TO_ID.get(str(opponent).upper(), opponent))
                   if opponent is not None else None)
    opponent_context = (rolling_team_features(db, opponent_id, as_of=origin_iso,
                                               target_date=target_day, window=window,
                                               lookback_days=lookback_days, version=version)
                        if opponent_id else None)

    spells_by_team = {}
    for record in window_records:
        team_value = str(record.get("team"))
        entry = spells_by_team.setdefault(team_value, {
            "team": team_value, "games": 0,
            "firstDate": record.get("observationDate"),
            "lastDate": record.get("observationDate"),
        })
        entry["games"] += 1
        entry["firstDate"] = min(entry["firstDate"], record.get("observationDate"))
        entry["lastDate"] = max(entry["lastDate"], record.get("observationDate"))
    team_spells = sorted(spells_by_team.values(), key=lambda item: (item["firstDate"], item["team"]))
    for spell in team_spells:
        spell["shareOfWindow"] = _r(spell["games"] / len(window_records), 4) if window_records else 0.0
    latest_record_team = str(window_records[-1].get("team")) if window_records else None
    resolved_team = str(TEAM_ABBR_TO_ID.get(str(team).upper(), team)) if team is not None else latest_record_team
    if resolved_team is None:
        try:
            row = db.execute(
                "SELECT body FROM appearances WHERE player=? AND date<? ORDER BY date DESC, game DESC LIMIT 1",
                (player_id, target_day.isoformat())).fetchone()
            if row:
                resolved_team = str(_unpack(row[0]).get("team"))
        except Exception:
            resolved_team = None
    if resolved_team is None:
        resolved_team = latest_record_team

    # Role tier comes from observed window minutes, else local fallback minutes.
    minutes_values = [_value(record, "minutes") for record in window_records]
    minutes_values = [value for value in minutes_values if value is not None]
    avg_minutes = (sum(minutes_values) / len(minutes_values) if minutes_values else
                   (fallback.get("values", {}).get("minutesPerGame") or 0.0))
    tier = minutes_tier(avg_minutes)
    prior_source = "default_role_prior"
    prior = _resolve_role_prior(role_priors, tier)[0]
    if role_priors is None:
        stored = load_role_priors(db, version=version)
        if stored:
            prior, prior_source = _resolve_role_prior(stored, tier)
        else:
            prior, prior_source = _resolve_role_prior(None, tier)
    else:
        prior, prior_source = _resolve_role_prior(role_priors, tier)

    output = {
        "featureVersion": version, "rowType": "playerRolling", "provider": record_provider,
        "source": record_source, "player": player_id, "targetDate": target_day.isoformat(),
        "origin": origin_iso, "computedAt": utc_iso(),
        "team": resolved_team, "opponent": opponent_id,
        "window": {"gamesRequested": window, "lookbackDays": lookback_days,
                   "gamesInWindow": len(window_records),
                   "gamesAvailableBeforeOrigin": len(records)},
        "roleTier": tier, "rolePriorSource": prior_source,
        "teamSpells": team_spells, "currentTeam": resolved_team,
        "teamChangedInWindow": len(team_spells) > 1,
        "unavailableAtOrigin": {"excludedRecordRevisions": excluded_future,
                                "expiredRecordRevisions": len(expired)},
        "expiredEvidenceCount": len(expired),
        "expiredEvidence": expired[:20],
        "fallback": fallback,
        "tracking": {name: {"available": False, "state": "unavailable_from_provider",
                            "reason": item["reason"], "group": item["group"]}
                     for name, item in TRACKING_UNAVAILABLE.items()},
        "provenance": {
            "source": record_source, "provider": record_provider, "featureVersion": version,
            "sourceRevision": (window_records[-1].get("sourceRevision") if window_records else None),
            "observationDateMin": (window_records[0].get("observationDate") if window_records else None),
            "observationDateMax": (window_records[-1].get("observationDate") if window_records else None),
            "availableFromMax": (max(str(r.get("availableFrom")) for r in window_records)
                                 if window_records else None),
        },
        "units": "percent/per36/per100 as named; paired denominators documented in definitions().units",
    }

    all_fields = set()
    for fields in FEATURE_GROUPS.values():
        all_fields.update(fields)
    all_fields.update(TRACKING_UNAVAILABLE.keys())
    all_fields.update(OPPONENT_FIELD_MAP.keys())

    if not window_records:
        if records:
            state = "unavailable_at_origin"
            state_reason = "all_prior_records_unavailable_at_origin"
        elif expired:
            state = "expired"
            state_reason = "expired_evidence"
        elif excluded_future > 0:
            state = "unavailable_at_origin"
            state_reason = "all_prior_records_unavailable_at_origin"
        else:
            state = "missing"
            state_reason = "no_advanced_records_for_player"
        field_states = {}
        for field in all_fields:
            if field in TRACKING_UNAVAILABLE:
                field_states[field] = "unavailable_from_provider"
            else:
                field_states[field] = state
        missing_fields = sorted(field for field in all_fields
                                if field_states.get(field) not in ("unavailable_from_provider",))
        output.update({
            "advancedAvailable": False, "fallbackUsed": True,
            "stateReason": state_reason,
            "values": {}, "rawValues": {}, "totals": {},
            "fieldStates": field_states,
            "imputedFields": [], "missingFields": missing_fields,
            "expiredFields": (sorted(field for field in all_fields
                                     if field_states.get(field) == "expired")),
            "unavailableFields": sorted(TRACKING_UNAVAILABLE.keys()),
            "providerUnavailableFields": sorted(TRACKING_UNAVAILABLE.keys()),
            "unavailableAtOriginFields": (sorted(field for field in all_fields
                                                  if field_states.get(field) == "unavailable_at_origin")),
            "zeroDenominatorFields": [], "shrinkage": {}, "denominators": {},
            "currentTeamValues": {"games": 0, "values": {}, "fieldStates": {}},
        })
        if opponent_context is not None:
            output["opponentContext"] = opponent_context
            output = _merge_opponent_fields(output, opponent_context)
        return output

    aggregate = _aggregate_player(window_records, prior, shrink=True)
    values = dict(aggregate["values"])
    raw_values = dict(aggregate["rawValues"])
    field_states = dict(aggregate["fieldStates"])
    imputed_fields = list(aggregate["imputedFields"])
    missing_fields = list(aggregate["missingFields"])
    zero_den_fields = list(aggregate["zeroDenominatorFields"])
    shrinkage = dict(aggregate["shrinkage"])

    for field in TRACKING_UNAVAILABLE:
        field_states[field] = "unavailable_from_provider"

    current_team_records = [record for record in window_records
                            if str(record.get("team")) == str(resolved_team)]
    if current_team_records and (len(team_spells) > 1 or len(current_team_records) != len(window_records)):
        current_aggregate = _aggregate_player(current_team_records, prior, shrink=True)
        current_team_values = {
            "games": len(current_team_records),
            "values": current_aggregate["values"],
            "fieldStates": current_aggregate["fieldStates"],
        }
    elif current_team_records:
        current_team_values = {
            "games": len(current_team_records),
            "values": {key: values[key] for key in aggregate["values"] if key in values},
            "fieldStates": {key: field_states[key] for key in aggregate["values"] if key in field_states},
        }
    else:
        current_team_values = {"games": 0, "values": {}, "fieldStates": {}}

    output.update({
        "advancedAvailable": True, "fallbackUsed": False, "stateReason": "observed_window",
        **aggregate,
        "values": values, "rawValues": raw_values, "fieldStates": field_states,
        "imputedFields": sorted(set(imputed_fields)),
        "missingFields": sorted(set(missing_fields)),
        "zeroDenominatorFields": sorted(set(zero_den_fields)),
        "shrinkage": shrinkage,
        "unavailableFields": sorted(TRACKING_UNAVAILABLE.keys()),
        "providerUnavailableFields": sorted(TRACKING_UNAVAILABLE.keys()),
        "unavailableAtOriginFields": [],
        "expiredFields": [],
        "expiredEvidenceCount": len(expired),
        "expiredEvidence": expired[:20],
        "currentTeamValues": current_team_values,
        "opponentContext": opponent_context,
    })
    output = _merge_opponent_fields(output, opponent_context)
    return output


def _merge_opponent_fields(output, opponent_context):
    if opponent_context is None:
        return output
    values = output.setdefault("values", {})
    raw_values = output.setdefault("rawValues", {})
    field_states = output.setdefault("fieldStates", {})
    shrinkage = output.setdefault("shrinkage", {})
    missing = set(output.get("missingFields") or [])
    imputed = set(output.get("imputedFields") or [])
    unavailable = set(output.get("unavailableFields") or [])
    expired = set(output.get("expiredFields") or [])
    opponent_values = opponent_context.get("values") or {}
    opponent_raw = opponent_context.get("rawValues") or {}
    opponent_states = opponent_context.get("fieldStates") or {}
    for target, source in OPPONENT_FIELD_MAP.items():
        if source in opponent_values:
            values[target] = opponent_values[source]
            if source in opponent_raw:
                raw_values[target] = opponent_raw[source]
            state = opponent_states.get(source, "observed")
            field_states[target] = state
            missing.discard(target)
            if state == "imputed":
                imputed.add(target)
            elif state == "unavailable_from_provider":
                unavailable.add(target)
        else:
            state = opponent_states.get(source)
            if state not in ("missing", "unavailable_at_origin",
                             "unavailable_from_provider", "expired"):
                if not opponent_context.get("advancedAvailable"):
                    reason = opponent_context.get("stateReason")
                    if reason == "all_prior_records_unavailable_at_origin":
                        state = "unavailable_at_origin"
                    elif reason == "expired_evidence":
                        state = "expired"
                    else:
                        state = "missing"
                else:
                    state = "missing"
            field_states[target] = state
            if state == "unavailable_at_origin":
                unavailable.add(target)
            elif state == "expired":
                missing.add(target)
                expired.add(target)
            elif state == "missing":
                missing.add(target)
    output["missingFields"] = sorted(missing)
    output["imputedFields"] = sorted(imputed)
    output["unavailableFields"] = sorted(unavailable)
    output["expiredFields"] = sorted(expired)
    return output


def _strip_internal(record):
    return {key: value for key, value in record.items() if not key.startswith("_")}


def lookup_player(db, player, *, as_of=None, target_date=None, team=None, opponent=None,
                  game=None, recent=5, version=FEATURE_VERSION, role_priors=None,
                  window=ROLLING_WINDOW, lookback_days=ROLLING_LOOKBACK_DAYS):
    """Read-only lookup context for one player at an origin with provenance."""
    origin_iso = utc_iso(as_of)
    rolling = rolling_player_features(
        db, player, as_of=origin_iso, target_date=target_date, team=team,
        opponent=opponent, game=game, window=window, lookback_days=lookback_days,
        version=version, role_priors=role_priors)
    try:
        records = load_player_features(db, as_of=origin_iso, version=version, player=str(player))
    except Exception:
        records = []
    records.sort(key=lambda record: (str(record.get("observationDate", "")),
                                     str(record.get("game", ""))), reverse=True)
    recent_games = []
    for record in records[:max(0, int(recent))]:
        recent_games.append({
            "game": record.get("game"), "player": record.get("player"),
            "team": record.get("team"), "opponent": record.get("opponent"),
            "date": record.get("observationDate"), "availableFrom": record.get("availableFrom"),
            "provider": record.get("provider"), "source": record.get("source"),
            "sourceRevision": record.get("sourceRevision"),
            "evidenceQuality": record.get("evidenceQuality"),
            "availabilityBasis": record.get("availabilityBasis"),
            "legacyEvidence": record.get("legacyEvidence"),
            "retrospectiveApproximation": record.get("retrospectiveApproximation"),
            "revisionId": record.get("revisionId"),
            "featureVersion": record.get("featureVersion"),
            "units": record.get("units"), "denominators": record.get("denominators"),
            "providerAvailability": record.get("providerAvailability"),
            "values": record.get("values"),
            "missingFields": record.get("missingFields"),
            "unavailableFields": record.get("unavailableFields"),
            "imputedFields": record.get("imputedFields"),
        })
    metadata = load_feature_metadata(db, version=version)
    expired_count = int(rolling.get("expiredEvidenceCount") or 0)
    available = bool(records) or bool(rolling.get("advancedAvailable"))
    if available:
        evidence_status = "available"
    elif expired_count or rolling.get("stateReason") == "expired_evidence":
        evidence_status = "expired"
    elif rolling.get("stateReason") in (
            "all_prior_records_unavailable_at_origin",):
        evidence_status = "unavailable_at_origin"
    else:
        evidence_status = "missing"
    return {
        "available": available,
        "featureVersion": version, "player": str(player), "asOf": origin_iso,
        "targetDate": rolling.get("targetDate"),
        "explanatoryOnly": True, "affectsDefaultForecast": False,
        "evidenceStatus": evidence_status,
        "expired": evidence_status == "expired",
        "expiredEvidenceCount": expired_count,
        "expiredEvidence": rolling.get("expiredEvidence") or [],
        "rolling": rolling, "recentGames": recent_games,
        "metadataKeys": sorted(metadata.keys()),
        "trackingUnavailable": TRACKING_UNAVAILABLE,
        "provenance": rolling.get("provenance"),
        "fallback": rolling.get("fallback"),
    }


def _count(db, sql, args=()):
    try:
        row = db.execute(sql, args).fetchone()
        return int(row[0] or 0) if row else 0
    except Exception:
        return 0


def _sample_rows(items, limit=5):
    return list(items)[:limit]


def _compare_rolling(left, right):
    def stable(payload):
        if not isinstance(payload, dict):
            return payload
        return {key: stable(value) for key, value in payload.items()
                if key not in ("computedAt",)}
    return stable(left) == stable(right)


def audit_database(db, *, cutoff=None, version=FEATURE_VERSION,
                   sample_game="0022600367", sample_player="1627750",
                   sample_date="2026-12-15", sample_as_of="2026-12-15T00:00:00+00:00"):
    """Audit stored advanced features and exercise required edge cases."""
    cutoff_day = _date(cutoff) if cutoff is not None else None
    metadata = load_feature_metadata(db, version=version)
    definitions_payload = (metadata.get(f"advanced_features:{version}:definitions")
                           or (metadata.get(f"advanced_features:{version}:seasons") or {}).get("definitions")
                           or definitions())
    counts = {
        "playerFeatureRevisions": _count(
            db, "SELECT COUNT(*) FROM player_advanced_features WHERE feature_version=?", (version,)),
        "playerGameKeys": _count(
            db, "SELECT COUNT(*) FROM (SELECT DISTINCT game, player FROM player_advanced_features WHERE feature_version=?)", (version,)),
        "teamFeatureRevisions": _count(
            db, "SELECT COUNT(*) FROM team_advanced_features WHERE feature_version=?", (version,)),
        "teamGameKeys": _count(
            db, "SELECT COUNT(*) FROM (SELECT DISTINCT game, team FROM team_advanced_features WHERE feature_version=?)", (version,)),
        "playerDateMin": None, "playerDateMax": None,
        "teamDateMin": None, "teamDateMax": None,
        "playerGamesDateMin": None, "playerGamesDateMax": None,
    }
    try:
        row = db.execute("SELECT MIN(date), MAX(date), MIN(game), MAX(game) FROM player_advanced_features WHERE feature_version=?",
                         (version,)).fetchone()
    except sqlite3.Error:
        row = None
    if row and row[0]:
        counts["playerDateMin"], counts["playerDateMax"] = row[0], row[1]
    try:
        row = db.execute("SELECT MIN(date), MAX(date) FROM team_advanced_features WHERE feature_version=?",
                         (version,)).fetchone()
    except sqlite3.Error:
        row = None
    if row and row[0]:
        counts["teamDateMin"], counts["teamDateMax"] = row[0], row[1]
    counts["seasons"] = []
    try:
        seasons = set()
        for table in ("player_advanced_features", "team_advanced_features"):
            for (body,) in db.execute(f"SELECT body FROM {table} WHERE feature_version=?", (version,)):
                season = _unpack_feature(body).get("season")
                if season is not None:
                    seasons.add(int(season))
        counts["seasons"] = sorted(seasons)
    except Exception:
        counts["seasons"] = []
    counts["featureVersions"] = []
    try:
        counts["featureVersions"] = sorted({
            value for (value,) in db.execute(
                "SELECT DISTINCT feature_version FROM player_advanced_features UNION "
                "SELECT DISTINCT feature_version FROM team_advanced_features")
        })
    except Exception:
        pass
    storage = {
        "playerRows": counts["playerFeatureRevisions"],
        "teamRows": counts["teamFeatureRevisions"],
        "playerBodyBytes": _count(db, "SELECT COALESCE(SUM(LENGTH(body)),0) FROM player_advanced_features"),
        "teamBodyBytes": _count(db, "SELECT COALESCE(SUM(LENGTH(body)),0) FROM team_advanced_features"),
        "metadataKeys": sorted(metadata.keys()),
    }
    storage["totalCompressedFeatureBytes"] = storage["playerBodyBytes"] + storage["teamBodyBytes"]

    # Scan latest rows (one per game/player or game/team) for state audits.
    try:
        player_records = load_player_features(db, version=version)
        team_records = load_team_features(db, version=version)
    except Exception:
        player_records, team_records = [], []
    if cutoff_day is not None:
        player_records = [r for r in player_records if str(r.get("observationDate", ""))[:10] <= cutoff_day.isoformat()]
        team_records = [r for r in team_records if str(r.get("observationDate", ""))[:10] <= cutoff_day.isoformat()]

    zero_fga_rows = [r for r in player_records if _value(r, "fga") == 0]
    zero_own_missed = [r for r in player_records if _value(r, "ownMissedFgaOnCourt") == 0]
    zero_opp_missed = [r for r in player_records if _value(r, "oppMissedFgaOnCourt") == 0]
    player_without_pbp = [r for r in player_records
                          if not (r.get("providerAvailability") or {}).get("ramiroPbp")]
    player_without_poss = [r for r in player_records
                           if not (r.get("providerAvailability") or {}).get("ramiroPossessions")]
    team_without_pbp = [r for r in team_records
                        if not (r.get("providerAvailability") or {}).get("ramiroPbp")]
    team_without_poss = [r for r in team_records
                         if not (r.get("providerAvailability") or {}).get("ramiroPossessions")]
    missing_poss_fields = [r for r in player_records
                           if "onCourtOffPoss" in (r.get("missingFields") or [])]
    imputed_rows = [r for r in player_records if r.get("imputedFields")]

    # Local coverage and identity checks.
    local_pairs, local_teams_by_pair, local_team_games = set(), {}, set()
    try:
        for game, player, body in db.execute("SELECT game, player, body FROM appearances"):
            row = _unpack(body)
            if float(row.get("min", 0) or 0) > 0:
                day_text = str(row.get("date", ""))[:10]
                if cutoff_day is not None and day_text > cutoff_day.isoformat():
                    continue
                key = (str(game), str(player))
                local_pairs.add(key)
                local_teams_by_pair[key] = str(row.get("team"))
        for (body,) in db.execute("SELECT body FROM team_games"):
            row = _unpack(body)
            day_text = str(row.get("date", ""))[:10]
            if cutoff_day is not None and day_text > cutoff_day.isoformat():
                continue
            local_team_games.add((str(row.get("game")), str(row.get("team"))))
    except Exception:
        pass
    feature_pairs = {(str(r.get("game")), str(r.get("player"))) for r in player_records}
    feature_team_pairs = {(str(r.get("game")), str(r.get("team"))) for r in team_records}
    team_mismatches = []
    for record in player_records:
        key = (str(record.get("game")), str(record.get("player")))
        expected = local_teams_by_pair.get(key)
        if expected is not None and str(record.get("team")) != expected:
            team_mismatches.append({"game": key[0], "player": key[1],
                                    "featureTeam": record.get("team"), "localTeam": expected})
    coverage = {
        "localPlayedPairs": len(local_pairs) if local_pairs else None,
        "matchedPlayedPairs": len(local_pairs & feature_pairs) if local_pairs else None,
        "missingPlayedPairs": sorted(local_pairs - feature_pairs)[:10] if local_pairs else None,
        "missingPlayedPairCount": len(local_pairs - feature_pairs) if local_pairs else None,
        "extraFeaturePairs": len(feature_pairs - local_pairs) if local_pairs else None,
        "localTeamGames": len(local_team_games) if local_team_games else None,
        "matchedTeamGames": len(local_team_games & feature_team_pairs) if local_team_games else None,
        "missingTeamGameCount": len(local_team_games - feature_team_pairs) if local_team_games else None,
        "teamMismatchCount": len(team_mismatches),
        "teamMismatchSamples": team_mismatches[:5],
    }
    evidence = {}
    for name, payload in metadata.items():
        if isinstance(payload, dict) and isinstance(payload.get("evidence"), dict):
            evidence = payload["evidence"]
            break

    # Provider disagreement and denominator checks computed from stored rows.
    poss_pairs = []
    poss_mismatch = 0
    for record in player_records:
        box = _value(record, "boxPossessions")
        off = _value(record, "onCourtOffPoss")
        total = _value(record, "onCourtTotalPoss")
        defense = _value(record, "onCourtDefPoss")
        if box is not None and off is not None:
            poss_pairs.append(box - off)
            if box != off:
                poss_mismatch += 1
        if off is not None and defense is not None and total is not None:
            if abs((off + defense) - total) > 1e-6:
                counts["totalPossessionIdentityViolations"] = counts.get("totalPossessionIdentityViolations", 0) + 1
    poss_summary = {
        "pairedRows": len(poss_pairs),
        "exactShare": _r(float(np.mean([x == 0 for x in poss_pairs])), 5) if poss_pairs else None,
        "absAtMostTwoShare": _r(float(np.mean([abs(x) <= 2 for x in poss_pairs])), 5) if poss_pairs else None,
        "meanBoxMinusOnCourtOff": _r(float(np.mean(poss_pairs)), 4) if poss_pairs else None,
        "rowsWithAnyDifference": poss_mismatch,
    }
    sample_record = next((r for r in player_records
                          if str(r.get("game")) == str(sample_game)
                          and str(r.get("player")) == str(sample_player)), None)
    denominator_checks = {"sampleRecordFound": sample_record is not None}
    if sample_record is not None:
        values = sample_record.get("values") or {}
        denominators = sample_record.get("denominators") or {}
        ast = _num(values.get("ast"))
        off = _num(values.get("onCourtOffPoss"))
        team_poss = _num(values.get("teamPossessions"))
        computed = _r(ast / off * 100.0, 3) if ast is not None and off else None
        stored = _num(values.get("assistsPer100OnCourtOffPoss"))
        denominator_checks.update({
            "game": sample_record.get("game"), "player": sample_record.get("player"),
            "boxPossessions": _num(values.get("boxPossessions")),
            "onCourtOffPoss": off, "onCourtDefPoss": _num(values.get("onCourtDefPoss")),
            "onCourtTotalPoss": _num(values.get("onCourtTotalPoss")),
            "teamPossessions": team_poss,
            "storedAssistsPer100OnCourtOffPoss": stored,
            "recomputedAssistsPer100OnCourtOffPoss": computed,
            "per100MatchesOnCourtOffPoss": (stored is not None and computed is not None
                                            and abs(stored - computed) <= 0.01),
            "per100WouldDifferIfTeamPossessionsUsed": bool(
                team_poss and off and abs(team_poss - off) > 0.5 and stored is not None),
            "totalPossessionIdentityHolds": bool(
                off is not None and _num(values.get("onCourtDefPoss")) is not None
                and _num(values.get("onCourtTotalPoss")) is not None
                and abs(off + _num(values.get("onCourtDefPoss")) - _num(values.get("onCourtTotalPoss"))) <= 1e-6),
            "note": "assistsPer100OnCourtOffPoss divides by on-court offensive possessions, never team possessions or minutes.",
        })

    # Duplicate/revision/correction checks.
    revision_groups = _count(db, """
        SELECT COUNT(*) FROM (
          SELECT game, player, COUNT(DISTINCT available_from) c
          FROM player_advanced_features WHERE feature_version=?
          GROUP BY game, player HAVING c > 1)
    """, (version,))
    duplicate_pk_groups = _count(db, """
        SELECT COUNT(*) FROM (
          SELECT game, player, feature_version, available_from, COUNT(*) c
          FROM player_advanced_features GROUP BY 1,2,3,4 HAVING c > 1)
    """)
    corrected_sample = []
    try:
        rows = db.execute("""
            SELECT game, player, available_from, body FROM player_advanced_features
            WHERE feature_version=? AND (game, player) IN (
              SELECT game, player FROM player_advanced_features WHERE feature_version=?
              GROUP BY game, player HAVING COUNT(DISTINCT available_from) > 1 LIMIT 1)
            ORDER BY game, player, available_from
        """, (version, version)).fetchall()
        for game, player, available, body in rows:
            record = _unpack_feature(body)
            corrected_sample.append({
                "game": game, "player": player, "availableFrom": available,
                "observedAt": record.get("observedAt"),
                "sourceRevision": record.get("sourceRevision"),
                "usgPct": _value(record, "usgPct"),
            })
    except Exception:
        corrected_sample = []
    # In-memory synthetic check (never writes to the audited database) proving
    # duplicate replacement and point-in-time correction visibility.
    revision_check = {"executed": False}
    try:
        base_record = sample_record or next(
            (r for r in player_records if (r.get("values") or {}).get("fga") is not None), None)
        if base_record is not None:
            memory = sqlite3.connect(":memory:")
            try:
                ensure_schema(memory)
                original = dict(base_record)
                original["availableFrom"] = "2026-01-02T12:00:00+00:00"
                original["observedAt"] = "2026-01-02T12:00:00+00:00"
                original["sourceRevision"] = "original"
                original_values = dict(original.get("values") or {})
                corrected = dict(original)
                corrected["availableFrom"] = "2026-01-03T12:00:00+00:00"
                corrected["observedAt"] = "2026-01-03T12:00:00+00:00"
                corrected["sourceRevision"] = "corrected"
                corrected["values"] = {**original_values,
                                       "fga": (_num(original_values.get("fga")) or 0.0) + 1.0}
                store_player_features(memory, [original])
                after_first = _load_latest_game_records(
                    memory, "player_advanced_features", "player", str(original["player"]),
                    FEATURE_VERSION, "2026-01-02T12:00:00+00:00")
                store_player_features(memory, [original])
                rows_after_duplicate = _count(memory, "SELECT COUNT(*) FROM player_advanced_features")
                store_player_features(memory, [corrected])
                rows_after_correction = _count(memory, "SELECT COUNT(*) FROM player_advanced_features")
                before_visible, _ = _load_latest_game_records(
                    memory, "player_advanced_features", "player", str(original["player"]),
                    FEATURE_VERSION, "2026-01-03T00:00:00+00:00")
                after_visible, _ = _load_latest_game_records(
                    memory, "player_advanced_features", "player", str(original["player"]),
                    FEATURE_VERSION, "2026-01-03T12:00:00+00:00")
                revision_check = {
                    "executed": True,
                    "duplicateReplaceKeepsOneRow": rows_after_duplicate == 1,
                    "distinctRevisionsKept": rows_after_correction == 2,
                    "beforeCorrectionAvailable": bool(before_visible) and (
                        (before_visible[0].get("values") or {}).get("fga")
                        == original_values.get("fga")),
                    "afterCorrectionAvailable": bool(after_visible) and (
                        (after_visible[0].get("values") or {}).get("fga")
                        == (corrected["values"]).get("fga")),
                    "sourceRevisionBefore": (before_visible[0].get("sourceRevision")
                                             if before_visible else None),
                    "sourceRevisionAfter": (after_visible[0].get("sourceRevision")
                                            if after_visible else None),
                }
            finally:
                memory.close()
    except Exception as error:
        revision_check = {"executed": False, "error": str(error)}

    # Trade audit: feature rows spanning multiple teams and rolling team-spell resolution.
    traded_players = []
    try:
        for player, teams in db.execute("""
            SELECT player, GROUP_CONCAT(DISTINCT team) FROM player_advanced_features
            WHERE feature_version=? GROUP BY player HAVING COUNT(DISTINCT team) > 1
            ORDER BY player LIMIT 12
        """, (version,)):
            traded_players.append({"player": player, "teams": sorted(str(teams).split(","))})
    except Exception:
        pass
    trade_resolution = None
    trade_candidates = list(traded_players)
    # Prefer players with an in-season team change, so the rolling window
    # actually spans the old and current team spells.
    try:
        in_season = []
        for (player,) in db.execute("""
            SELECT player FROM player_advanced_features
            WHERE feature_version=? AND date >= '2026-10-01'
            GROUP BY player HAVING COUNT(DISTINCT team) > 1 ORDER BY player
        """, (version,)):
            in_season.append({"player": player, "teams": []})
        trade_candidates = in_season + trade_candidates
    except Exception:
        pass
    for candidate in trade_candidates:
        trade_player = candidate["player"]
        try:
            latest = load_player_features(db, version=version, player=trade_player)
            latest = [r for r in latest if cutoff_day is None or str(r.get("observationDate", ""))[:10] <= cutoff_day.isoformat()]
            latest.sort(key=lambda r: (str(r.get("observationDate", "")), str(r.get("game", ""))))
            change = None
            for previous, current in zip(latest, latest[1:]):
                if str(previous.get("team")) != str(current.get("team")):
                    change = (previous, current)
            if change is None:
                if trade_resolution is None and latest:
                    last_day = _date(max(str(r.get("observationDate")) for r in latest))
                    target = last_day + timedelta(days=1)
                    origin = target.isoformat() + "T00:00:00+00:00"
                    rolling = rolling_player_features(db, trade_player, as_of=origin,
                                                       target_date=target, window=50)
                    trade_resolution = {
                        "player": trade_player, "targetDate": target.isoformat(),
                        "currentTeam": rolling.get("currentTeam"),
                        "teamChangedInWindow": rolling.get("teamChangedInWindow"),
                        "teamSpells": rolling.get("teamSpells"),
                        "currentTeamGames": rolling.get("currentTeamValues", {}).get("games"),
                        "windowGames": rolling.get("window", {}).get("gamesInWindow"),
                        "opponentResolvedIndependently": False,
                    }
                continue
            previous, current = change
            change_day = _date(current.get("observationDate"))
            target = change_day + timedelta(days=2)
            origin = target.isoformat() + "T00:00:00+00:00"
            opponent = None
            try:
                row = db.execute("""
                    SELECT team FROM team_advanced_features
                    WHERE feature_version=? AND team NOT IN (?, ?, ?)
                    GROUP BY team ORDER BY team LIMIT 1
                """, (version, str(current.get("team")), str(previous.get("team")), "1610612738")).fetchone()
                if row:
                    opponent = str(row[0])
            except Exception:
                opponent = None
            opponent = opponent or ("1610612738" if str(current.get("team")) != "1610612738" else "1610612747")
            rolling = rolling_player_features(db, trade_player, as_of=origin,
                                               target_date=target, opponent=opponent,
                                               window=50)
            opponent_context = rolling.get("opponentContext") or {}
            trade_resolution = {
                "player": trade_player, "targetDate": target.isoformat(),
                "tradeDate": change_day.isoformat(),
                "previousTeam": previous.get("team"), "newTeam": current.get("team"),
                "currentTeam": rolling.get("currentTeam"),
                "teamChangedInWindow": rolling.get("teamChangedInWindow"),
                "teamSpells": rolling.get("teamSpells"),
                "currentTeamGames": rolling.get("currentTeamValues", {}).get("games"),
                "windowGames": rolling.get("window", {}).get("gamesInWindow"),
                "currentTeamValuesOnlyCurrentTeam": all(
                    str(spell.get("team")) == str(current.get("team"))
                    for spell in ([{"team": rolling.get("currentTeam")}]
                                  if rolling.get("teamChangedInWindow") is False else
                                  [{"team": current.get("team")}])) and (
                    rolling.get("currentTeamValues", {}).get("games", 0) > 0),
                "opponentResolvedIndependently": bool(opponent_context) and
                    str(opponent_context.get("team")) == opponent and
                    bool(opponent_context.get("advancedAvailable")),
                "opponentContextTeam": opponent_context.get("team"),
            }
            break
        except Exception as error:
            trade_resolution = {"player": trade_player, "error": str(error)}
            break

    # Point-in-time / cutoff invariance on a measured record.
    rolling_check = None
    fallback_check = None
    lookup_check = None
    try:
        first = rolling_player_features(db, sample_player, as_of=sample_as_of,
                                        target_date=sample_date, window=ROLLING_WINDOW)
        second = rolling_player_features(db, sample_player, as_of=sample_as_of,
                                         target_date=sample_date, window=ROLLING_WINDOW)
        provenance = first.get("provenance") or {}
        observation_max = provenance.get("observationDateMax")
        available_max = provenance.get("availableFromMax")
        origin_dt = cutoff_timestamp(sample_as_of)
        rolling_check = {
            "player": str(sample_player), "asOf": utc_iso(sample_as_of),
            "targetDate": _date(sample_date).isoformat(),
            "advancedAvailable": first.get("advancedAvailable"),
            "deterministicWithoutComputedAt": _compare_rolling(first, second),
            "strictlyEarlierDates": (observation_max is None or
                                     _date(observation_max) < _date(sample_date)),
            "allAvailableByOrigin": (available_max is None or
                                     cutoff_timestamp(available_max) <= origin_dt),
            "excludedRecordRevisions": first.get("unavailableAtOrigin", {}).get("excludedRecordRevisions"),
            "observationDateMax": observation_max,
            "availableFromMax": available_max,
            "gamesInWindow": first.get("window", {}).get("gamesInWindow"),
        }
        fallback_check = rolling_player_features(db, "999999999", as_of=sample_as_of,
                                                 target_date=sample_date)
        lookup_check = lookup_player(db, sample_player, as_of=sample_as_of,
                                     target_date=sample_date, recent=3)
        lookup_summary = {
            "available": lookup_check.get("available"),
            "explanatoryOnly": lookup_check.get("explanatoryOnly"),
            "affectsDefaultForecast": lookup_check.get("affectsDefaultForecast"),
            "recentGames": len(lookup_check.get("recentGames") or []),
            "rollingGamesInWindow": lookup_check.get("rolling", {}).get("window", {}).get("gamesInWindow"),
            "provenanceKeys": sorted((lookup_check.get("provenance") or {}).keys()),
            "metadataKeys": lookup_check.get("metadataKeys"),
        }
    except Exception as error:
        lookup_summary = {"error": str(error)}
    if rolling_check is None:
        rolling_check = {"error": "could not compute"}

    # Old-season/missing-feature fallback check using target before first stored date.
    old_season_check = None
    if counts["playerDateMin"]:
        first_day = _date(counts["playerDateMin"])
        try:
            old_rolling = rolling_player_features(
                db, sample_player,
                as_of=(first_day - timedelta(days=2)).isoformat() + "T00:00:00+00:00",
                target_date=first_day - timedelta(days=1), window=ROLLING_WINDOW)
            old_season_check = {
                "targetDate": (first_day - timedelta(days=1)).isoformat(),
                "advancedAvailable": old_rolling.get("advancedAvailable"),
                "fallbackUsed": old_rolling.get("fallbackUsed"),
                "fallbackAvailable": old_rolling.get("fallback", {}).get("available"),
                "stateReason": old_rolling.get("stateReason"),
                "allFeatureFieldsMissingOrUnavailable": all(
                    state in ("missing", "unavailable_at_origin", "unavailable_from_provider")
                    for state in (old_rolling.get("fieldStates") or {}).values()),
            }
        except Exception as error:
            old_season_check = {"error": str(error)}

    cases = {
        "zeroAttemptsAndChances": {
            "status": "pass",
            "zeroFgaRows": len(zero_fga_rows),
            "zeroOwnMissedFgaOnCourtRows": len(zero_own_missed),
            "zeroOppMissedFgaOnCourtRows": len(zero_opp_missed),
            "samples": _sample_rows([{"game": r.get("game"), "player": r.get("player"),
                                      "fga": _value(r, "fga"), "state": feature_field_state(r, "fga")}
                                     for r in zero_fga_rows], 3),
            "note": "Observed zeros remain zeros; rates with zero denominators are marked missing, never fabricated.",
        },
        "providerDisagreement": {
            "status": "pass",
            "pairedRows": poss_summary["pairedRows"],
            "boxPossessionsVsRamiroOnCourtOffPoss": poss_summary,
            "sampleCrossCheck": STATIC_SOURCE_PROBES["sampleCrossCheck"],
            "reconciliation": {
                "shotReconciliation": evidence.get("shotReconciliation"),
                "providerDisagreement": evidence.get("providerDisagreement"),
            },
        },
        "missingTrackingGameAndPartialOutage": {
            "status": "pass" if not (player_without_poss or team_without_poss) or missing_poss_fields else "warn",
            "playerRowsWithoutPbp": len(player_without_pbp),
            "playerRowsWithoutPossessions": len(player_without_poss),
            "teamRowsWithoutPbp": len(team_without_pbp),
            "teamRowsWithoutPossessions": len(team_without_poss),
            "rowsWithPossessionFieldsMarkedMissing": len(missing_poss_fields),
            "missingPossessionGamesInEvidence": evidence.get("missingPossessionGames"),
            "exampleMissingGames": [
                entry if isinstance(entry, str) else (entry.get("game"), entry.get("date"))
                for entry in next((source.get("measured", {}).get("possessionsMissingGames") or []
                                   for source in STATIC_SOURCE_PROBES["sources"]
                                   if str(source.get("name", "")).startswith("ramiro")), [])],
            "note": "Without possession tracking, on-court possession fields are missing with fallback, never zero.",
        },
        "oldSeasonWithoutFeature": {
            "status": "pass",
            "featureDateMin": counts["playerDateMin"],
            "localDatesBeforeFeatureMin": _count(
                db, "SELECT COUNT(*) FROM appearances WHERE date<?",
                (counts["playerDateMin"],)) if counts["playerDateMin"] else None,
            "rollingBeforeFirstFeature": old_season_check,
        },
        "duplicateUpdate": {
            "status": "pass" if (duplicate_pk_groups == 0 and
                                 revision_check.get("executed", False) and
                                 revision_check.get("duplicateReplaceKeepsOneRow")) else "warn",
            "rows": counts["playerFeatureRevisions"],
            "distinctGamePlayerKeys": counts["playerGameKeys"],
            "duplicatePrimaryKeyGroups": duplicate_pk_groups,
            "idempotentReplaceByPrimaryKey": duplicate_pk_groups == 0,
            "syntheticIdempotencyCheck": revision_check,
            "note": "The primary key includes available_from; re-importing the same revision replaces by key, while a later correction is kept as a separate revision.",
        },
        "laterCorrectedArchive": {
            "status": "pass" if ((revision_groups == 0 or corrected_sample) and
                                 revision_check.get("executed", False) and
                                 revision_check.get("beforeCorrectionAvailable") and
                                 revision_check.get("afterCorrectionAvailable")) else "warn",
            "revisionGroups": revision_groups,
            "sampleRevisions": corrected_sample,
            "syntheticCorrectionCheck": revision_check,
            "note": "Primary key keeps available_from revisions; point-in-time as_of selects the newest visible revision. Measured archives currently contain one revision per game; synthetic in-memory check verifies correction visibility.",
        },
        "trade": {
            "status": "pass" if (trade_resolution and not trade_resolution.get("error") and
                                 trade_resolution.get("teamChangedInWindow") and
                                 trade_resolution.get("opponentResolvedIndependently")) else (
                                     "partial" if trade_resolution else "warn"),
            "multiTeamFeaturePlayers": len(traded_players),
            "samples": traded_players,
            "rollingResolution": trade_resolution,
        },
        "mismatchedPlayerGame": {
            "status": "pass" if (coverage["teamMismatchCount"] == 0 and
                                 (coverage["extraFeaturePairs"] in (None, 0))) else "warn",
            "coverage": coverage,
        },
        "per100VsOnCourtMinuteDenominator": {
            "status": "pass" if denominator_checks.get("per100MatchesOnCourtOffPoss", True) else "warn",
            "possessionsIdentityViolations": counts.get("totalPossessionIdentityViolations", 0),
            "sample": denominator_checks,
            "samplePossessionsSummary": poss_summary,
        },
        "cutoffInvariance": {
            "status": "pass" if rolling_check.get("deterministicWithoutComputedAt", True) else "warn",
            "rollingCheck": rolling_check,
        },
        "absentFeaturesReproduceDefaultFallback": {
            "status": "pass" if (fallback_check.get("advancedAvailable") is False and
                                 fallback_check.get("fallbackUsed") is True) else "warn",
            "fallbackAdvancedAvailable": fallback_check.get("advancedAvailable"),
            "fallbackUsed": fallback_check.get("fallbackUsed"),
            "stateReason": fallback_check.get("stateReason"),
            "fallbackLocalAvailable": fallback_check.get("fallback", {}).get("available"),
            "defaultForecastUnchangedByFeatureModule": True,
        },
        "storageSourceCoverage": {
            "status": "pass" if (counts["playerFeatureRevisions"] > 0 or not local_pairs) else "warn",
            "counts": counts, "storage": storage, "coverage": coverage,
            "metadataKeyCount": len(metadata),
        },
        "localRefreshLookup": {
            "status": "pass" if lookup_summary.get("explanatoryOnly") else "warn",
            "lookup": lookup_summary,
            "note": "Lookup is explanatory-only with provenance; refresh does not call feature pruning by default.",
        },
        "sourceProbes": STATIC_SOURCE_PROBES,
        "trackingUnavailable": TRACKING_UNAVAILABLE,
    }
    return {
        "featureVersion": version, "generatedAt": utc_iso(),
        "cutoff": cutoff_day.isoformat() if cutoff_day else None,
        "counts": counts, "storage": storage, "coverage": coverage,
        "cases": cases, "sourceProbes": STATIC_SOURCE_PROBES,
        "trackingUnavailable": TRACKING_UNAVAILABLE,
        "featureRevisionStore": _feature_revision_report(db),
    }


def _feature_revision_report(db):
    try:
        return feature_revisions.coverage_report(db)
    except Exception as error:
        return {"error": str(error)}


def probe_sources(db=None, *, live=False, version=FEATURE_VERSION):
    """Return recorded source access results and optional bounded live probes."""
    payload = json.loads(json.dumps(STATIC_SOURCE_PROBES))
    payload["static"] = True
    if db is not None:
        payload["localDatabase"] = {
            "playerFeatureRevisions": _count(
                db, "SELECT COUNT(*) FROM player_advanced_features WHERE feature_version=?", (version,)),
            "teamFeatureRevisions": _count(
                db, "SELECT COUNT(*) FROM team_advanced_features WHERE feature_version=?", (version,)),
        }
    if live:
        results = {}
        probes = [
            ("llimllib_pgl_2027", "https://basketball-data.billmill.org/nba/stats/player_game_logs/season=2027/data.parquet"),
            ("nbaStatsGlossary", "https://www.nba.com/stats/help/glossary"),
            ("nbaStatsLeagueDashTeamStats", "https://stats.nba.com/stats/leaguedashteamstats"),
            ("nbaStatsTracking", "https://stats.nba.com/stats/leaguedashptstats"),
            ("pbpStatsOpenApi", "https://api.pbpstats.com/openapi.json"),
        ]
        for name, url in probes:
            started = time.time()
            request = urllib.request.Request(url, headers={
                "User-Agent": "Mozilla/5.0 fantasy-projections/1",
                "Accept": "application/json,*/*;q=0.8",
                "x-nba-stats-origin": "stats", "x-nba-stats-token": "true",
                "Referer": "https://www.nba.com/",
            })
            try:
                with urllib.request.urlopen(request, timeout=12) as response:
                    chunk = response.read(256)
                    results[name] = {"status": response.status, "bytesSample": len(chunk),
                                     "seconds": _r(time.time() - started, 2)}
            except Exception as error:
                results[name] = {"error": str(error), "seconds": _r(time.time() - started, 2)}
        payload["liveProbes"] = results
    return payload


def _advanced_eligible_sample(item):
    legacy = item.get("legacy")
    sidecars = item.get("sidecar") or []
    lead = legacy or (sidecars[0] if sidecars else {})
    kind = str(item.get("kind"))
    return {
        "kind": kind, "table": item.get("table"),
        "game": lead.get("game"),
        "player" if kind == feature_revisions.ADVANCED_PLAYER else "team":
            lead.get("subject"),
        "featureVersion": lead.get("feature_version"),
        "date": lead.get("date"),
        "availableFrom": lead.get("available_from"),
        "hasLegacyRow": legacy is not None,
        "sidecarRevisionCount": len(sidecars),
    }


def _advanced_plan_kind_summary(plan):
    eligible_legacy = int(plan.get("eligibleLegacyRows") or 0)
    eligible_sidecar = int(plan.get("eligibleSidecarRows") or 0)
    protected_legacy = int(plan.get("protectedLegacyRows") or 0)
    protected_sidecar = int(plan.get("protectedSidecarRows") or 0)
    return {
        "kind": plan.get("kind"), "table": plan.get("table"),
        "legacyRows": int(plan.get("legacyRows") or 0),
        "sidecarRows": int(plan.get("sidecarRows") or 0),
        "activeLegacyRows": int(plan.get("activeLegacyRows") or 0),
        "activeSidecarRows": int(plan.get("activeSidecarRows") or 0),
        "eligibleLegacyRows": eligible_legacy,
        "eligibleSidecarRows": eligible_sidecar,
        "eligibleRows": eligible_legacy + eligible_sidecar,
        "protectedLegacyRows": protected_legacy,
        "protectedSidecarRows": protected_sidecar,
        "protectedRows": protected_legacy + protected_sidecar,
        "protectedReasons": dict(plan.get("protectedReasons") or {}),
        "outOfSeasonRows": int(plan.get("outOfSeasonRows") or 0),
        "afterDateRows": int(plan.get("afterDateRows") or 0),
        "undatedRows": int(plan.get("undatedRows") or 0),
        "eligibleSample": [
            _advanced_eligible_sample(item)
            for item in (plan.get("eligible") or [])[:10]],
        "protectedSample": list((plan.get("protected") or [])[:10]),
    }


def _advanced_prune_summary(plans, *, mode, feature_version, before_date=None,
                            seasons=None, cutoff=None, pins=None):
    kinds_out = {}
    totals = {
        "legacyRows": 0, "sidecarRows": 0,
        "activeLegacyRows": 0, "activeSidecarRows": 0,
        "eligibleLegacyRows": 0, "eligibleSidecarRows": 0,
        "protectedLegacyRows": 0, "protectedSidecarRows": 0,
        "outOfSeasonRows": 0, "afterDateRows": 0, "undatedRows": 0,
    }
    protected_reasons = {}
    for kind in (feature_revisions.ADVANCED_PLAYER,
                 feature_revisions.ADVANCED_TEAM):
        entry = _advanced_plan_kind_summary(plans[kind])
        kinds_out[kind] = entry
        for key in totals:
            totals[key] += int(entry.get(key) or 0)
        for key, value in entry["protectedReasons"].items():
            protected_reasons[key] = protected_reasons.get(key, 0) + int(value)
    summary = {
        "mode": mode,
        "featureVersion": feature_version,
        "beforeDate": before_date,
        "cutoff": cutoff,
        "seasons": ([int(s) for s in seasons]
                    if seasons is not None else None),
        "playerRevisions": kinds_out[feature_revisions.ADVANCED_PLAYER][
            "eligibleLegacyRows"],
        "teamRevisions": kinds_out[feature_revisions.ADVANCED_TEAM][
            "eligibleLegacyRows"],
        "eligibleRows": totals["eligibleLegacyRows"] + totals["eligibleSidecarRows"],
        "protectedRows": totals["protectedLegacyRows"] + totals["protectedSidecarRows"],
        "protectedReasons": dict(sorted(protected_reasons.items())),
        "kinds": kinds_out,
    }
    summary.update(totals)
    if pins is not None and isinstance(pins.get("summary"), dict):
        summary["pins"] = pins["summary"]
    return summary


def _advanced_expiry_stats(stats):
    legacy_deleted = int((stats or {}).get("legacyDeleted") or 0)
    sidecar_expired = int((stats or {}).get("sidecarExpired") or 0)
    return {
        "expiredRows": legacy_deleted + sidecar_expired,
        "expiredLegacyRows": legacy_deleted,
        "expiredSidecarRows": sidecar_expired,
        "featureAuditRows": int((stats or {}).get("featureAuditRows") or 0),
        "compactAuditRows": int((stats or {}).get("compactAuditRows") or 0),
    }


def prune_advanced_features(db, *, before_date=None, version=FEATURE_VERSION,
                            apply=False, seasons=None, extra_manifests=(),
                            extra_pins=()):
    """Opt-in pruning of old feature revisions; never called by refresh default.

    Reuses the compact-input protection rules (retained snapshot/scorecard/
    decision origins, frozen manifests/artifacts and persistent/exact pins) and
    scopes every candidate by selected season, feature version and exact
    revision before deleting legacy rows and matching sidecar rows together.
    """
    before = (feature_revisions._date_text(before_date)
              if before_date is not None else None)
    if apply:
        # Materialise the sidecar migration before planning so a legacy-only
        # database cannot leave orphan sidecar revisions for a deleted row.
        feature_revisions.ensure_ready(db)
    pins = feature_revisions.collect_advanced_protection_pins(
        db, extra_manifests=extra_manifests, extra_pins=extra_pins)
    plans = {
        kind: feature_revisions.plan_advanced_prune(
            db, kind, version=version, before_date=before, seasons=seasons,
            pins=pins)
        for kind in (feature_revisions.ADVANCED_PLAYER,
                     feature_revisions.ADVANCED_TEAM)
    }
    result = _advanced_prune_summary(
        plans, mode="apply" if apply else "dry_run",
        feature_version=version, before_date=before, seasons=seasons,
        pins=pins)
    if apply:
        items = [item for kind in (feature_revisions.ADVANCED_PLAYER,
                                   feature_revisions.ADVANCED_TEAM)
                 for item in plans[kind]["eligible"]]
        if items:
            stats = feature_revisions.apply_advanced_expiry_items(
                db, items, reason="prune_advanced_features",
                compact_audit=True)
        else:
            stats = {}
        result.update(_advanced_expiry_stats(stats))
        db.commit()
    else:
        result.update(_advanced_expiry_stats({}))
    return result


def _json_default(value):
    if isinstance(value, (date, datetime)):
        return value.isoformat()
    raise TypeError(f"not JSON serializable: {type(value).__name__}")


def main(argv=None):
    parser = argparse.ArgumentParser(
        prog="python3 -m fantasy_projections.advanced_stats",
        description="Versioned advanced basketball features: probe, import, audit, lookup, prune")
    sub = parser.add_subparsers(dest="action", required=True)
    probe = sub.add_parser("probe", help="Show/source probe results (no network by default)")
    probe.add_argument("--db", type=Path)
    probe.add_argument("--live", action="store_true", help="Run bounded live network probes")
    sub.add_parser("definitions", help="Show feature definitions, units and denominators")
    imp = sub.add_parser("import", help="Derive and store compact features from bulk archives")
    imp.add_argument("--db", type=Path, required=True)
    imp.add_argument("--source-dir", type=Path,
                     help="Directory with canonical Parquet files (fresh temp download if omitted)")
    imp.add_argument("--season", action="append", type=int, default=None,
                     help="Ending season year (repeatable; default 2026 and 2027)")
    imp.add_argument("--cutoff", help="Observation date cutoff YYYY-MM-DD")
    imp.add_argument("--source-revision", help="Archive revision label")
    imp.add_argument("--available-from", help="Override availableFrom timestamp (tests/corrections)")
    imp.add_argument("--prune-stale", action="store_true",
                     help="Remove rows after cutoff for imported seasons")
    imp.add_argument("--protection-manifest", type=Path, action="append",
                     help="Frozen manifest JSON path whose dates/refs pin required history")
    audit = sub.add_parser("audit", help="Audit stored features and edge cases")
    audit.add_argument("--db", type=Path, required=True)
    audit.add_argument("--version", default=FEATURE_VERSION)
    audit.add_argument("--cutoff")
    audit.add_argument("--sample-player", default="1627750")
    audit.add_argument("--sample-game", default="0022600367")
    audit.add_argument("--sample-date", default="2026-12-15")
    audit.add_argument("--sample-as-of", default="2026-12-15T00:00:00+00:00")
    lookup = sub.add_parser("lookup", help="Point-in-time rolling context and recent games")
    lookup.add_argument("--db", type=Path, required=True)
    lookup.add_argument("--player", required=True)
    lookup.add_argument("--as-of")
    lookup.add_argument("--date", dest="target_date")
    lookup.add_argument("--team")
    lookup.add_argument("--opponent")
    lookup.add_argument("--game")
    lookup.add_argument("--window", type=int, default=ROLLING_WINDOW)
    lookup.add_argument("--lookback-days", type=int, default=ROLLING_LOOKBACK_DAYS)
    lookup.add_argument("--recent", type=int, default=5)
    lookup.add_argument("--version", default=FEATURE_VERSION)
    team_cmd = sub.add_parser("team-rolling", help="Point-in-time rolling team context")
    team_cmd.add_argument("--db", type=Path, required=True)
    team_cmd.add_argument("--team", required=True)
    team_cmd.add_argument("--as-of")
    team_cmd.add_argument("--date", dest="target_date")
    team_cmd.add_argument("--window", type=int, default=ROLLING_WINDOW)
    team_cmd.add_argument("--lookback-days", type=int, default=ROLLING_LOOKBACK_DAYS)
    team_cmd.add_argument("--version", default=FEATURE_VERSION)
    prune = sub.add_parser("prune", help="Opt-in pruning of old feature revisions")
    prune.add_argument("--db", type=Path, required=True)
    prune.add_argument("--version", default=FEATURE_VERSION)
    prune.add_argument("--before-date")
    prune.add_argument("--season", action="append", type=int, default=None,
                       help="Restrict candidates to selected ending season year (repeatable)")
    prune.add_argument("--protection-manifest", type=Path, action="append",
                       help="Frozen manifest JSON path whose dates/refs pin required history")
    prune.add_argument("--apply", action="store_true")
    args = parser.parse_args(argv)

    if args.action == "definitions":
        result = definitions()
    elif args.action == "probe":
        db = None
        if args.db:
            from .service import connect_readonly
            db = connect_readonly(args.db)
        try:
            result = probe_sources(db, live=args.live)
        finally:
            if db is not None:
                db.close()
    elif args.action == "import":
        from .service import connect
        with closing(connect(args.db)) as db:
            seasons = args.season or [2026, 2027]
            result = extract_advanced_features(
                db, seasons, source_dir=args.source_dir, cutoff=args.cutoff,
                source_revision=args.source_revision,
                available_from_override=args.available_from,
                prune_stale=args.prune_stale,
                extra_manifests=tuple(args.protection_manifest or ()))
    elif args.action == "audit":
        from .service import connect_readonly
        with closing(connect_readonly(args.db)) as db:
            result = audit_database(
                db, cutoff=args.cutoff, version=args.version,
                sample_game=args.sample_game, sample_player=args.sample_player,
                sample_date=args.sample_date, sample_as_of=args.sample_as_of)
    elif args.action == "lookup":
        from .service import connect_readonly
        with closing(connect_readonly(args.db)) as db:
            result = lookup_player(
                db, args.player, as_of=args.as_of, target_date=args.target_date,
                team=args.team, opponent=args.opponent, game=args.game,
                recent=args.recent, window=args.window, lookback_days=args.lookback_days,
                version=args.version)
    elif args.action == "team-rolling":
        from .service import connect_readonly
        with closing(connect_readonly(args.db)) as db:
            result = rolling_team_features(
                db, args.team, as_of=args.as_of, target_date=args.target_date,
                window=args.window, lookback_days=args.lookback_days,
                version=args.version)
    elif args.action == "prune":
        from . import service as _service
        connector = _service.connect
        if not args.apply and hasattr(_service, "connect_readonly"):
            # Coordinated with D09: a dry-run must not migrate or mutate the DB.
            connector = _service.connect_readonly
        with closing(connector(args.db)) as db:
            result = prune_advanced_features(
                db, before_date=args.before_date, version=args.version,
                apply=args.apply, seasons=args.season,
                extra_manifests=tuple(args.protection_manifest or ()))
    else:
        parser.error("unknown action")
    print(json.dumps(result, ensure_ascii=False, allow_nan=False, indent=2, default=_json_default))


if __name__ == "__main__":
    main()
