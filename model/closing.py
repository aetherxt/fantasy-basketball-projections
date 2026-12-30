"""Reconciled closing-stint features and pregame close-game scenarios.

The closing window is operationally fixed before fitting: the final five
minutes of regulation in a game whose score margin was at most eight points at
the start of that window. Overtime is recorded separately and never folded
into the closing label. Only games whose rotations and event shots reconcile to
the official player box score produce features.
"""
from __future__ import annotations

from collections import defaultdict
from datetime import date, timedelta
from bisect import bisect_left
import math
import re

import numpy as np

CLOSING_VERSION = "closing-scenario-2"
CLOSING_FEATURE_VERSION = "closing-features-3"
CLOSING_SOURCE = "billmill-nba-archive:game_events+game_rotations+player_game_logs"
WINDOW_START_SECONDS = 2580.0   # start of the final five minutes of period 4
WINDOW_END_SECONDS = 2880.0
WINDOW_SECONDS = 300.0
CLOSE_MARGIN = 8
MIN_CLOSE_FIT_GAMES = 40

# Closing usage is learned on its own faster elapsed-day clock, separate from
# the slower per-minute production rates and shooting efficiency. It uses
# reconciled close/lopsided window evidence only and shrinks thin samples
# toward the player's overall closing rate (and then a neutral league prior).
CLOSING_USAGE_HALF_LIFE = 21.0
CLOSING_USAGE_PRIOR_MINUTES = 12.0
CLOSING_USAGE_DEFAULT_RATE = 0.45
CLOSING_USAGE_SIMILARITY_SCALE = 0.35
CLOSING_USAGE_RELIABILITY_MINUTES = 2.0

# Structural event-integrity reasons that also invalidate quarter/period
# extraction. Score progression, box-score agreement and closing-window
# coverage reasons are intentionally excluded: reconciled period data survives
# a closing-only failure (for example a wrong event score or an unreconciled
# rotation flag).
PERIOD_INTEGRITY_REASONS = frozenset({
    "invalid_period", "unsupported_period", "missing_event_time",
    "invalid_event_time", "event_time_out_of_bounds",
    "invalid_action_number", "duplicate_events", "out_of_order_events",
    "make_result_mismatch", "invalid_shot_value", "points_mismatch",
    "made_points_mismatch", "missing_player_on_shot", "missing_period_4",
    "event_team_mismatch",
})

# Approved archive play-by-play period representations.  A period is a single
# positive integer 1..MAX_SUPPORTED_PERIOD.  Plain integers, integral finite
# floats and canonical base-10 integer strings are normalized to int; Boolean,
# fractional, nonpositive, nonfinite, non-integer/unsupported values are
# rejected with explicit diagnostic reasons.
MAX_SUPPORTED_PERIOD = 20
_PERIOD_INTEGER_TEXT = re.compile(r"^[0-9]+$")


def normalize_period(value):
    """Return ``(period_int, None)`` or ``(None, reason)`` for a raw period."""
    if value is None or isinstance(value, bool):
        return None, "invalid_period"
    if isinstance(value, int):
        number = value
    elif isinstance(value, float):
        if not math.isfinite(value) or not value.is_integer():
            return None, "invalid_period"
        if value > MAX_SUPPORTED_PERIOD:
            return None, "unsupported_period"
        number = int(value)
    elif isinstance(value, str):
        text = value.strip()
        if not _PERIOD_INTEGER_TEXT.match(text):
            return None, "invalid_period"
        try:
            number = int(text)
        except (TypeError, ValueError, OverflowError):
            return None, "invalid_period"
    else:
        return None, "invalid_period"
    if number < 1:
        return None, "invalid_period"
    if number > MAX_SUPPORTED_PERIOD:
        return None, "unsupported_period"
    return number, None


def is_usable_closing(feature):
    """True only for a reconciled closing feature of the current feature version.

    Legacy rows without a ``featureVersion`` marker and rows from an older
    extraction version are ignored by the model and are eligible for archive
    reimport/backfill.
    """
    if not isinstance(feature, dict) or not feature.get("reconciled"):
        return False
    return feature.get("featureVersion") == CLOSING_FEATURE_VERSION

def _date(value):
    return value if isinstance(value, date) else date.fromisoformat(str(value)[:10])


def _overlap(start, end):
    return max(0.0, min(float(end), WINDOW_END_SECONDS)
               - max(float(start), WINDOW_START_SECONDS))


def validate_stints(intervals, expected_minutes=None, tolerance=2.0,
                    require_reconciled=True):
    """Validate rotation stints against the box-score minutes.

    Returns ``(ordered_intervals, None)`` when usable, otherwise
    ``(None, reason)``. Adjacent stints at the 5:00 or Q4-end boundary are
    valid; overlapping or missing bounds invalidate the row rather than being
    silently clipped. ``require_reconciled`` may be false only for deriving
    reconciled quarter totals after closing validation has failed; closing
    features always require the strict flag check.
    """
    if not intervals:
        return None, "missing_rotation_stints"
    normalized = []
    for item in intervals:
        if not isinstance(item, (tuple, list)) or len(item) not in {2, 3}:
            return None, "invalid_stint"
        if len(item) == 3:
            start, end, ok = item
            if require_reconciled and ok is not True:
                return None, "rotation_not_box_reconciled"
        else:
            start, end = item
        if start is None or end is None:
            return None, "missing_stint_bounds"
        try:
            start, end = float(start), float(end)
        except (TypeError, ValueError):
            return None, "invalid_stint_bounds"
        if not (math.isfinite(start) and math.isfinite(end)) or end < start:
            return None, "invalid_stint_bounds"
        normalized.append((start, end))
    normalized.sort()
    if any(left[1] > right[0] + .01 for left, right in zip(normalized, normalized[1:])):
        return None, "overlapping_stints"
    if expected_minutes is not None:
        try:
            expected = float(expected_minutes) * 60.0
        except (TypeError, ValueError):
            return None, "invalid_box_minutes"
        total = sum(end - start for start, end in normalized)
        if abs(total - expected) > tolerance:
            return None, "stint_duration_mismatch"
    return normalized, None


class ClosingAccumulator:
    """Collect compact game-state and closing-window shot evidence from events.

    Validation is intentionally strict: a closing feature is only emitted when
    events are in chronological order without duplicates, score changes match
    made shots/free throws, rotation stints reconcile to the box-score minutes,
    and the Q4 window counts do not exceed the verified Q4 totals. Rejections
    are retained as compact evidence reasons rather than silently guessing.
    """

    def __init__(self):
        self.games = {}

    def _new_game(self):
        return {
            "events": 0,
            "periodsSeen": set(),
            "overtimePeriods": set(),
            "boxReconciled": True,
            "reasons": set(),
            "prevPeriod": None,
            "prevClock": None,
            "prevActionId": None,
            "prevActionNumber": None,
            "seenActionIds": set(),
            "seenFingerprints": set(),
            "lastHomeScore": None,
            "lastAwayScore": None,
            "scoreKey": None,
            "scoreCount": 0,
            "homeScoreAtWindowStart": None,
            "awayScoreAtWindowStart": None,
            "shots": defaultdict(lambda: defaultdict(int)),
            "shotPlayers": set(),
            "periodShots": {},
            "periodScores": {},
            "boxScore": None,
            "boxPlayedPlayers": 0,
            "shotMismatchPlayers": set(),
            "homeTeamId": None,
            "awayTeamId": None,
            "playerReasons": {},
            "features": {},
        }

    def _info(self, game):
        g = str(game)
        info = self.games.get(g)
        if info is None:
            info = self._new_game()
            self.games[g] = info
        return info

    @staticmethod
    def _reason(info, reason):
        if reason:
            info["reasons"].add(str(reason))

    @staticmethod
    def _action(event):
        return str(event.get("action_type") or "").strip().lower()

    @staticmethod
    def _result(event):
        return str(event.get("shot_result") or "").strip().lower()

    @staticmethod
    def _action_id(value):
        if value is None:
            return None
        try:
            return int(value)
        except (TypeError, ValueError):
            return str(value)

    @staticmethod
    def _integer(value):
        if value is None or isinstance(value, bool):
            return None
        try:
            number = float(value)
            if not math.isfinite(number) or number != int(number):
                return None
            return int(number)
        except (TypeError, ValueError):
            return None

    def add(self, event):
        raw_game = event.get("game_id")
        if raw_game is None:
            return
        game = str(raw_game)
        if not game or game == "None":
            return
        info = self._info(game)
        info["events"] += 1
        if event.get("matches_box_score") is not True:
            info["boxReconciled"] = False
            self._reason(info, "event_not_box_reconciled")
        event_home = event.get("home_team_id")
        event_away = event.get("away_team_id")
        if info["homeTeamId"] is None and event_home is not None:
            info["homeTeamId"] = str(event_home)
        elif event_home is not None and str(event_home) != info["homeTeamId"]:
            self._reason(info, "event_team_mismatch")
        if info["awayTeamId"] is None and event_away is not None:
            info["awayTeamId"] = str(event_away)
        elif event_away is not None and str(event_away) != info["awayTeamId"]:
            self._reason(info, "event_team_mismatch")

        period, period_reason = normalize_period(event.get("period"))
        if period is None:
            self._reason(info, period_reason or "invalid_period")
            # A malformed period event is never shared with closing,
            # quarter or period-count extraction.
            return
        info["periodsSeen"].add(period)
        if period > 4:
            info["overtimePeriods"].add(period)

        clock_raw = event.get("time")
        clock = None
        if clock_raw is None:
            self._reason(info, "missing_event_time")
        else:
            try:
                clock = float(clock_raw)
                if not math.isfinite(clock):
                    raise ValueError
            except (TypeError, ValueError):
                clock = None
                self._reason(info, "invalid_event_time")
        if clock is not None and period >= 1:
            low, high = _period_bounds(period)
            if clock < low - 0.01 or clock > high + 0.01:
                self._reason(info, "event_time_out_of_bounds")
            elif clock < 0:
                self._reason(info, "event_time_out_of_bounds")

        action_id = self._action_id(event.get("action_id"))
        action = self._action(event)
        result = self._result(event)
        made = result == "made"
        number = self._integer(event.get("action_number"))
        if number is None:
            number = 0
            if event.get("action_number") is not None:
                self._reason(info, "invalid_action_number")

        if action_id is not None:
            try:
                duplicate = action_id in info["seenActionIds"]
            except TypeError:
                duplicate = False
            if duplicate:
                self._reason(info, "duplicate_events")
            else:
                try:
                    info["seenActionIds"].add(action_id)
                except TypeError:
                    pass
        else:
            fingerprint = (
                period, clock, number, action, result, event.get("shot_value"),
                str(event.get("person_id")), event.get("home_score"),
                event.get("away_score"), str(event.get("description") or ""),
            )
            if fingerprint in info["seenFingerprints"]:
                self._reason(info, "duplicate_events")
            else:
                info["seenFingerprints"].add(fingerprint)

        # The archive stream is chronological by (period, elapsed seconds,
        # action_id). action_number is not monotonic because one play can emit
        # several rows, so it is only a fallback when action_id is absent.
        if info["prevPeriod"] is not None:
            if period < info["prevPeriod"]:
                self._reason(info, "out_of_order_events")
            elif period == info["prevPeriod"]:
                if (clock is not None and info["prevClock"] is not None
                        and clock < info["prevClock"] - 1e-9):
                    self._reason(info, "out_of_order_events")
                elif (clock is not None and info["prevClock"] is not None
                      and abs(clock - info["prevClock"]) <= 1e-9):
                    if (isinstance(action_id, int) and isinstance(info["prevActionId"], int)
                            and action_id < info["prevActionId"]):
                        self._reason(info, "out_of_order_events")
                    if (action_id is None and info["prevActionId"] is None
                            and number < (info["prevActionNumber"] or 0)):
                        self._reason(info, "out_of_order_events")
        if (isinstance(action_id, int) and isinstance(info["prevActionId"], int)
                and action_id < info["prevActionId"]):
            self._reason(info, "out_of_order_events")
        if period > 0:
            info["prevPeriod"] = period
        if clock is not None:
            info["prevClock"] = clock
        if action_id is not None:
            info["prevActionId"] = action_id
        if number:
            info["prevActionNumber"] = number

        home_raw, away_raw = event.get("home_score"), event.get("away_score")
        home = away = None
        if home_raw is None or away_raw is None:
            self._reason(info, "missing_score")
        else:
            home, away = self._integer(home_raw), self._integer(away_raw)
            if home is None or away is None:
                home = away = None
                self._reason(info, "invalid_score")

        if action == "made shot" and result != "made":
            self._reason(info, "make_result_mismatch")
        elif action == "missed shot" and result != "missed":
            self._reason(info, "make_result_mismatch")
        elif action == "free throw" and result not in {"made", "missed"}:
            self._reason(info, "make_result_mismatch")

        expected_points = 0
        shot_value = None
        if action == "made shot":
            shot_value = self._integer(event.get("shot_value"))
            if shot_value not in {2, 3}:
                self._reason(info, "invalid_shot_value")
                expected_points = None
            elif made:
                expected_points = shot_value
        elif action == "free throw" and made:
            expected_points = 1

        # Validate the event's own points metadata for all shot/free-throw
        # rows, including missed attempts (expected zero).
        if action in {"made shot", "missed shot", "free throw"}:
            points_raw = event.get("pts")
            if points_raw is not None and expected_points is not None:
                if self._integer(points_raw) != expected_points:
                    self._reason(info, "made_points_mismatch" if expected_points > 0
                                 else "points_mismatch")

        if home is not None:
            if info["lastHomeScore"] is None:
                # The first scored row establishes the baseline. Complete
                # archive games start 0-0 at period 1; compact fixtures may
                # start directly at the closing window.
                info["lastHomeScore"], info["lastAwayScore"] = home, away
            else:
                delta_home = home - info["lastHomeScore"]
                delta_away = away - info["lastAwayScore"]
                if delta_home < 0 or delta_away < 0:
                    self._reason(info, "score_decreased")
                elif delta_home > 0 and delta_away > 0:
                    self._reason(info, "score_both_sides")
                elif delta_home > 0 or delta_away > 0:
                    delta = max(delta_home, delta_away)
                    if expected_points is None:
                        self._reason(info, "score_delta_mismatch")
                    elif expected_points == 0:
                        self._reason(info, "score_change_without_make")
                    elif delta != expected_points:
                        self._reason(info, "score_delta_mismatch")
                elif expected_points and expected_points > 0:
                    self._reason(info, "made_without_score_change")
                info["lastHomeScore"], info["lastAwayScore"] = home, away
            if period >= 1:
                # Last event score observed in each period; used only for a
                # compact reconciliation summary, never stored as raw PBP.
                info["periodScores"][period] = (home, away)
            info["scoreCount"] += 1

            # Score at the start of the final five minutes. Events strictly
            # before elapsed 2580 are pre-window; a period marker stamped at
            # exactly 2580 supplies the boundary score. A shot at 2580 belongs
            # to the closing window and must not also move the start margin.
            before_window = (period < 4) or (
                period == 4 and clock is not None and (
                    clock < WINDOW_START_SECONDS - 1e-9
                    or (abs(clock - WINDOW_START_SECONDS) <= 1e-9 and action == "period")
                ))
            if 1 <= period <= 4 and before_window:
                info["scoreKey"] = (period, clock, number)
                info["homeScoreAtWindowStart"] = home
                info["awayScoreAtWindowStart"] = away

        if action in {"made shot", "missed shot", "free throw"}:
            player = event.get("person_id")
            if not player:
                self._reason(info, "missing_player_on_shot")
            else:
                pid = str(player)
                info["shotPlayers"].add(pid)
                shot_value_int = self._integer(event.get("shot_value"))
                # Compact per-period shot totals reconcile each player's event
                # stream to the final box score and survive closing failures.
                if period >= 1:
                    by_period = info["periodShots"].setdefault(pid, {})
                    cell = by_period.setdefault(period, {
                        "fg2a": 0, "fg2m": 0, "fg3a": 0, "fg3m": 0,
                        "fta": 0, "ftm": 0, "pts": 0,
                    })
                    if action == "free throw":
                        cell["fta"] += 1
                        cell["ftm"] += int(made)
                        if made:
                            cell["pts"] += 1
                    else:
                        value = shot_value_int
                        if value not in {2, 3}:
                            value = 2
                        if value == 3:
                            cell["fg3a"] += 1
                            cell["fg3m"] += int(made)
                            if made:
                                cell["pts"] += 3
                        else:
                            cell["fg2a"] += 1
                            cell["fg2m"] += int(made)
                            if made:
                                cell["pts"] += 2
                if (period == 4 and clock is not None
                        and WINDOW_START_SECONDS - 1e-9 <= clock <= WINDOW_END_SECONDS + 1e-9):
                    shot = info["shots"][pid]
                    if action == "free throw":
                        shot["fta"] += 1
                        shot["ftm"] += int(made)
                        if made:
                            shot["pts"] += 1
                    else:
                        value = shot_value_int
                        if value not in {2, 3}:
                            self._reason(info, "invalid_shot_value")
                            value = 2
                        if value == 3:
                            shot["fg3a"] += 1
                            shot["fg3m"] += int(made)
                            if made:
                                shot["pts"] += 3
                        else:
                            shot["fg2a"] += 1
                            shot["fg2m"] += int(made)
                            if made:
                                shot["pts"] += 2

    def _game_reasons(self, info):
        reasons = set(info.get("reasons") or ())
        if not info.get("events"):
            reasons.add("missing_events")
        if not info.get("boxReconciled"):
            reasons.add("event_not_box_reconciled")
        if 4 not in info.get("periodsSeen", ()):
            reasons.add("missing_period_4")
        if info.get("scoreKey") is None or info.get("homeScoreAtWindowStart") is None:
            reasons.add("missing_window_start_score")
        return reasons

    def period_integrity_reasons(self, game):
        """Structural event reasons relevant to period extraction.

        Missing events are reported explicitly rather than inferred as zero
        production. Closing-only score/window/box reasons are excluded so a
        closing rejection does not discard independently reconciled period
        exposure, shooting and count data.
        """
        info = self.games.get(str(game))
        if info is None or not info.get("events"):
            return ["missing_events"]
        reasons = {str(reason) for reason in (info.get("reasons") or ())
                   if reason in PERIOD_INTEGRITY_REASONS}
        periods_seen = info.get("periodsSeen") or set()
        if 4 not in periods_seen:
            reasons.add("missing_period_4")
        return sorted(reasons)

    def completeness_reasons(self, game):
        """Independent event-feed completeness reasons for discipline authority.

        This intentionally requires more than event presence or quarter
        shooting agreement: source reconciliation (``matches_box_score``),
        chronological/structural validity, all four regulation periods,
        complete score progression, reconciled final box score and reconciled
        per-player shot/quarter totals must all pass.  Rotation/closing-window
        failures are excluded because they do not prove the event feed itself
        is incomplete.
        """
        info = self.games.get(str(game))
        if info is None or not info.get("events"):
            return ["missing_events"]
        reasons = set(self._game_reasons(info))
        if info.get("shotMismatchPlayers"):
            reasons.add("quarter_shot_totals_mismatch")
        if info.get("boxScore") is None:
            reasons.add("missing_box_score")
        if not {1, 2, 3, 4}.issubset(info.get("periodsSeen") or set()):
            reasons.add("missing_period_coverage")
        return sorted(str(reason) for reason in reasons)

    def timeline(self, game):
        info = self.games.get(str(game))
        if not info:
            return None
        reasons = self._game_reasons(info)
        if reasons:
            return None
        margin = info["homeScoreAtWindowStart"] - info["awayScoreAtWindowStart"]
        periods_seen = info["periodsSeen"]
        periods = max(4, max(periods_seen) if periods_seen else 4)
        overtime_periods = sorted(int(p) for p in info["overtimePeriods"])
        return {
            "close": abs(margin) <= CLOSE_MARGIN,
            "marginAtWindowStart": int(abs(margin)),
            "homeScoreAtWindowStart": int(info["homeScoreAtWindowStart"]),
            "awayScoreAtWindowStart": int(info["awayScoreAtWindowStart"]),
            "overtime": bool(overtime_periods),
            "overtimePeriods": overtime_periods,
            "periods": periods,
        }

    def _reject(self, info, game, player, reason):
        pid = str(player)
        if info is not None and pid not in info.get("features", {}):
            info["playerReasons"].setdefault(pid, str(reason))
        return None

    def note_rejection(self, game, player, reason):
        """Record a row-level closing rejection reason (e.g. bad stints)."""
        info = self.games.get(str(game))
        if info is not None and str(player) not in info.get("features", {}):
            info["playerReasons"].setdefault(str(player), str(reason))

    def rejection_reason(self, game, player):
        info = self.games.get(str(game))
        if not info:
            return None
        return info.get("playerReasons", {}).get(str(player))

    def feature(self, row, intervals):
        """Attach a reconciled closing feature when box-score aggregates agree."""
        game = str(row.get("game"))
        player = str(row.get("player"))
        info = self.games.get(game)
        if info is None:
            return None
        if not row.get("quarter") or len(row["quarter"]) < 4:
            return self._reject(info, game, player, "missing_quarter")
        q4 = row["quarter"][3]
        if not isinstance(q4, dict):
            return self._reject(info, game, player, "invalid_quarter")
        normalized, reason = validate_stints(intervals, row.get("min"))
        if reason:
            return self._reject(info, game, player, reason)
        reasons = self._game_reasons(info)
        if reasons:
            return self._reject(info, game, player, sorted(reasons)[0])
        minutes = sum(_overlap(a, b) for a, b in normalized) / 60.0
        try:
            q4_seconds = float(q4.get("seconds") or 0)
            attempts = [int(v) for v in (q4.get("attempts") or [])]
            makes = [int(v) for v in (q4.get("makes") or [])]
        except (TypeError, ValueError):
            return self._reject(info, game, player, "invalid_quarter")
        if len(attempts) < 3 or len(makes) < 3:
            return self._reject(info, game, player, "invalid_quarter")
        if any(v < 0 for v in attempts + makes):
            return self._reject(info, game, player, "invalid_quarter")
        if any(makes[i] > attempts[i] for i in range(3)):
            return self._reject(info, game, player, "quarter_shot_mismatch")
        if minutes > q4_seconds / 60.0 + .05:
            return self._reject(info, game, player, "closing_minutes_exceed_q4")
        shot = info["shots"].get(player, {})
        fg2a, fg3a = int(shot.get("fg2a", 0)), int(shot.get("fg3a", 0))
        fg2m, fg3m = int(shot.get("fg2m", 0)), int(shot.get("fg3m", 0))
        fta, ftm = int(shot.get("fta", 0)), int(shot.get("ftm", 0))
        fga = fg2a + fg3a
        if (fg2a > attempts[0] or fg3a > attempts[1] or fta > attempts[2]
                or fga > sum(attempts)):
            return self._reject(info, game, player, "closing_attempts_exceed_q4")
        if fg2m > makes[0] or fg3m > makes[1] or ftm > makes[2]:
            return self._reject(info, game, player, "closing_makes_exceed_q4")
        if fg2m > fg2a or fg3m > fg3a or ftm > fta:
            return self._reject(info, game, player, "inconsistent_closing_shots")
        points = 2 * fg2m + 3 * fg3m + ftm
        if int(shot.get("pts", 0)) != points:
            return self._reject(info, game, player, "inconsistent_closing_points")
        timeline = self.timeline(game)
        if timeline is None:
            reason = sorted(self._game_reasons(info))[0]
            return self._reject(info, game, player, reason)
        feature = {
            "version": CLOSING_VERSION,
            "featureVersion": CLOSING_FEATURE_VERSION,
            "window": {"startGameSeconds": WINDOW_START_SECONDS,
                       "endGameSeconds": WINDOW_END_SECONDS,
                       "seconds": WINDOW_SECONDS},
            "marginAtWindowStart": timeline["marginAtWindowStart"],
            "homeScoreAtWindowStart": timeline["homeScoreAtWindowStart"],
            "awayScoreAtWindowStart": timeline["awayScoreAtWindowStart"],
            "close": bool(timeline["close"]),
            "branch": "close" if timeline["close"] else "lopsided",
            "overtime": bool(timeline["overtime"]),
            "overtimePeriods": timeline["overtimePeriods"],
            "periods": timeline["periods"],
            "minutes": round(minutes, 4),
            "fga": fga, "fta": fta, "fg2a": fg2a, "fg3a": fg3a,
            "fg2m": fg2m, "fg3m": fg3m, "ftm": ftm,
            "pts": points,
            "reconciled": True,
        }
        info["features"][player] = feature
        return feature

    def reconcile_box(self, rows):
        """Check event final score/players/periods against the player box rows."""
        by_game = defaultdict(list)
        for row in rows:
            if float(row.get("min") or 0) <= 0:
                continue
            by_game[str(row.get("game"))].append(row)
        for game, info in self.games.items():
            game_rows = by_game.get(game, [])
            info["boxPlayedPlayers"] = len(game_rows)
            if not game_rows:
                self._reason(info, "missing_box_rows")
                continue
            box_points = defaultdict(int)
            for row in game_rows:
                if row.get("pts") is not None:
                    try:
                        box_points[str(row.get("team"))] += int(row["pts"])
                    except (TypeError, ValueError):
                        self._reason(info, "invalid_box_points")
            home_team, away_team = info.get("homeTeamId"), info.get("awayTeamId")
            if (home_team is not None and away_team is not None):
                home_points = box_points.get(home_team)
                away_points = box_points.get(away_team)
                if home_points is not None and away_points is not None:
                    info["boxScore"] = {"home": int(home_points),
                                        "away": int(away_points)}
                if (info.get("lastHomeScore") is not None
                        and info.get("lastAwayScore") is not None):
                    if home_points is None or away_points is None:
                        self._reason(info, "box_team_mismatch")
                    elif (info.get("lastHomeScore") != home_points
                          or info.get("lastAwayScore") != away_points):
                        self._reason(info, "event_box_score_mismatch")
            valid_players = {str(row.get("player")) for row in game_rows}
            if any(str(pid) not in valid_players for pid in info["shotPlayers"]):
                self._reason(info, "event_player_mismatch")
            box_overtime = any(
                "quarter" in row and len(row["quarter"]) > 4
                and float((row["quarter"][4] or {}).get("seconds") or 0) > 1.0
                for row in game_rows)
            event_overtime = bool(info["overtimePeriods"])
            if box_overtime != event_overtime:
                self._reason(info, "event_period_mismatch")
            # Reconcile each player's event shot groups to the final box and
            # per-period box rows. A mismatch rejects only that player group;
            # verified teammates, final totals and prior versions survive.
            for row in game_rows:
                pid = str(row.get("player"))
                by_period = info.get("periodShots", {}).get(pid, {})
                attempts = [sum(cell.get("fg2a", 0) for cell in by_period.values()),
                            sum(cell.get("fg3a", 0) for cell in by_period.values()),
                            sum(cell.get("fta", 0) for cell in by_period.values())]
                makes = [sum(cell.get("fg2m", 0) for cell in by_period.values()),
                         sum(cell.get("fg3m", 0) for cell in by_period.values()),
                         sum(cell.get("ftm", 0) for cell in by_period.values())]
                mismatch = False
                box_fields = ("fga", "fg3a", "fta", "fgm", "fg3m", "ftm")
                if all(row.get(field) is not None for field in box_fields):
                    try:
                        expected_att = [int(row["fga"]) - int(row["fg3a"]),
                                        int(row["fg3a"]), int(row["fta"])]
                        expected_mk = [int(row["fgm"]) - int(row["fg3m"]),
                                       int(row["fg3m"]), int(row["ftm"])]
                        mismatch = (attempts != expected_att
                                    or makes != expected_mk)
                    except (TypeError, ValueError):
                        mismatch = True
                quarter = row.get("quarter")
                if not mismatch and isinstance(quarter, list) and quarter:
                    quarter_att = [[0, 0, 0] for _ in range(max(4, len(quarter)))]
                    quarter_mk = [[0, 0, 0] for _ in range(max(4, len(quarter)))]
                    for period_value, cell in by_period.items():
                        try:
                            period_index = int(period_value)
                        except (TypeError, ValueError):
                            continue
                        index = period_index - 1 if period_index <= 4 else 4
                        if 0 <= index < len(quarter_att):
                            quarter_att[index][0] += cell.get("fg2a", 0)
                            quarter_att[index][1] += cell.get("fg3a", 0)
                            quarter_att[index][2] += cell.get("fta", 0)
                            quarter_mk[index][0] += cell.get("fg2m", 0)
                            quarter_mk[index][1] += cell.get("fg3m", 0)
                            quarter_mk[index][2] += cell.get("ftm", 0)
                    for index, cell in enumerate(quarter[:4]):
                        if not isinstance(cell, dict):
                            continue
                        if (list(cell.get("attempts") or []) != quarter_att[index]
                                or list(cell.get("makes") or []) != quarter_mk[index]):
                            mismatch = True
                            break
                    if not mismatch and len(quarter) > 4 and isinstance(quarter[4], dict):
                        if (list(quarter[4].get("attempts") or []) != quarter_att[4]
                                or list(quarter[4].get("makes") or []) != quarter_mk[4]):
                            mismatch = True
                if mismatch:
                    info["shotMismatchPlayers"].add(pid)
                    self._reject(info, game, pid, "quarter_shot_totals_mismatch")

    def evidence(self, game, *, date=None, season=None, source=CLOSING_SOURCE,
                 observed_at=None):
        """Return compact, versioned extraction evidence for one game."""
        g = str(game)
        info = self.games.get(g)
        timestamp = observed_at.isoformat() if hasattr(observed_at, "isoformat") else observed_at
        assumption = (
            "observed at archive extraction/import time; the game date is not "
            "treated as availability")
        base = {
            "version": CLOSING_VERSION,
            "featureVersion": CLOSING_FEATURE_VERSION,
            "evidenceVersion": "closing-evidence-1",
            "game": g,
            "date": date,
            "season": season if season is not None else _season_from_game(g),
            "source": source,
            "observedAt": timestamp,
            "availableFrom": timestamp,
            "observationType": "observed_archive_import",
            "availabilityAssumption": assumption,
            "units": {"clock": "elapsed_game_seconds", "minutes": "minutes",
                      "attempts": "FGA + 0.44*FTA", "shots": "counts"},
            "window": {"startGameSeconds": WINDOW_START_SECONDS,
                       "endGameSeconds": WINDOW_END_SECONDS, "seconds": WINDOW_SECONDS},
            "closeMargin": CLOSE_MARGIN,
            "definition": "final 5:00 of Q4; close if |margin at 2580s| <= 8; overtime separate",
        }
        if info is None:
            missing_coverage = {
                "events": "missing", "closingWindow": "missing",
                "zeroProductionPlayers": 0, "observedZeroMinutePlayers": 0,
                "missingCoverage": ["missing_events"],
            }
            reconciliation = {
                "boxReconciled": False,
                "gameReasons": ["missing_events"],
                "periodsSeen": [], "overtimePeriods": [], "periodScores": [],
                "finalScore": None, "boxScore": None,
                "boxPlayedPlayers": 0, "shotPlayers": 0,
                "stintReconciledPlayers": 0, "shotMismatchPlayers": [],
            }
            denominator = {
                "unit": "player_game", "windowSeconds": WINDOW_SECONDS,
                "boxPlayedPlayers": 0, "closingPlayers": 0,
                "zeroMinutePlayers": 0, "overtimePeriods": 0,
            }
            quality = {
                "status": "incomplete", "verified": False,
                "coverage": "missing",
                "reconciliation": reconciliation,
            }
            return {**base, "status": "incomplete", "reason": "missing_events",
                    "eventCount": 0, "periods": 0, "overtime": False,
                    "overtimePeriods": [], "close": None, "branch": None,
                    "marginAtWindowStart": None, "homeScoreAtWindowStart": None,
                    "awayScoreAtWindowStart": None, "closingPlayers": 0,
                    "zeroMinutePlayers": 0, "totalClosingMinutes": 0.0,
                    "totalFga": 0, "totalFta": 0, "totalPts": 0,
                    "rejectedPlayers": {}, "rejectionReasons": {},
                    "gameReasons": ["missing_events"],
                    "denominator": denominator, "quality": quality,
                    "coverage": missing_coverage,
                    "reconciliation": reconciliation}
        reasons = self._game_reasons(info)
        features = list(info["features"].values())
        player_reasons = dict(sorted(info.get("playerReasons", {}).items()))
        rejection_counts = {}
        for reason in player_reasons.values():
            rejection_counts[reason] = rejection_counts.get(reason, 0) + 1
        timeline = self.timeline(g)
        if reasons:
            # Incomplete classifications cover missing period/score coverage
            # that can arrive in a later archive build; event mismatches are
            # explicit rejections.
            incomplete_only = {"missing_events", "missing_period_4", "missing_window_start_score"}
            status = "incomplete" if reasons <= incomplete_only else "rejected"
            reason = sorted(reasons)[0]
        elif features:
            status = "reconciled"
            reason = None
        elif player_reasons:
            status = "rejected"
            reason = sorted(rejection_counts.items(), key=lambda item: (-item[1], item[0]))[0][0]
        else:
            status = "rejected"
            reason = "no_closing_rows"
        zero_minute = sum(1 for feature in features if feature["minutes"] <= 0)
        periods_seen = sorted(int(p) for p in info.get("periodsSeen") or ())
        overtime_periods = sorted(int(p) for p in info.get("overtimePeriods") or ())
        final_score = None
        if info.get("lastHomeScore") is not None and info.get("lastAwayScore") is not None:
            final_score = {"home": int(info["lastHomeScore"]),
                           "away": int(info["lastAwayScore"])}
        # Compact period scoring increments from the last score seen per period.
        period_scores = []
        previous_home = previous_away = 0
        for period_value in sorted(info.get("periodScores") or {}):
            home_value, away_value = info["periodScores"][period_value]
            period_scores.append({
                "period": int(period_value),
                "home": int(home_value) - previous_home,
                "away": int(away_value) - previous_away,
            })
            previous_home, previous_away = int(home_value), int(away_value)
        reconciliation = {
            "boxReconciled": (bool(info.get("boxReconciled"))
                              and status in {"reconciled", "rejected"}
                              and not reasons),
            "gameReasons": sorted(reasons),
            "periodsSeen": periods_seen,
            "overtimePeriods": (timeline["overtimePeriods"] if timeline
                                else overtime_periods),
            "periodScores": period_scores,
            "finalScore": final_score,
            "boxScore": info.get("boxScore"),
            "boxPlayedPlayers": int(info.get("boxPlayedPlayers") or 0),
            "shotPlayers": len(info.get("shotPlayers") or ()),
            "stintReconciledPlayers": len(features),
            "shotMismatchPlayers": sorted(info.get("shotMismatchPlayers") or ()),
        }
        denominator = {
            "unit": "player_game",
            "windowSeconds": WINDOW_SECONDS,
            "boxPlayedPlayers": int(info.get("boxPlayedPlayers") or 0),
            "closingPlayers": len(features),
            "zeroMinutePlayers": zero_minute,
            "overtimePeriods": len(timeline["overtimePeriods"] if timeline else overtime_periods),
        }
        coverage = {
            "events": "present",
            "closingWindow": "observed" if timeline else "missing",
            "zeroProductionPlayers": zero_minute if status == "reconciled" else 0,
            "observedZeroMinutePlayers": zero_minute if status == "reconciled" else 0,
            "missingCoverage": sorted(reasons) if status == "incomplete" else [],
        }
        quality = {
            "status": status,
            "verified": status == "reconciled",
            "coverage": ("missing" if status == "incomplete"
                         else "rejected" if status == "rejected" else "observed"),
            "reconciliation": reconciliation,
        }
        summary = {
            **base,
            "status": status,
            "reason": reason,
            "eventCount": int(info["events"]),
            "periods": max(4, max(info["periodsSeen"]) if info["periodsSeen"] else 4),
            "overtime": bool(timeline["overtime"]) if timeline else bool(info["overtimePeriods"]),
            "overtimePeriods": (timeline["overtimePeriods"] if timeline
                                else overtime_periods),
            "close": timeline["close"] if timeline else None,
            "branch": (("close" if timeline["close"] else "lopsided")
                       if timeline else None),
            "marginAtWindowStart": timeline["marginAtWindowStart"] if timeline else None,
            "homeScoreAtWindowStart": timeline["homeScoreAtWindowStart"] if timeline else None,
            "awayScoreAtWindowStart": timeline["awayScoreAtWindowStart"] if timeline else None,
            "closingPlayers": len(features),
            "zeroMinutePlayers": zero_minute,
            "totalClosingMinutes": round(sum(feature["minutes"] for feature in features), 4),
            "totalFga": sum(feature["fga"] for feature in features),
            "totalFta": sum(feature["fta"] for feature in features),
            "totalPts": sum(feature["pts"] for feature in features),
            "rejectedPlayers": player_reasons,
            "rejectionReasons": dict(sorted(rejection_counts.items())),
            "gameReasons": sorted(reasons),
            "denominator": denominator,
            "quality": quality,
            "coverage": coverage,
            "reconciliation": reconciliation,
        }
        return summary

def coverage_summary(evidence, *, feature_version=CLOSING_FEATURE_VERSION,
                     closing_version=CLOSING_VERSION, source=CLOSING_SOURCE):
    """Aggregate compact archive closing coverage for metadata/diagnostics."""
    items = list(evidence or ())
    statuses = defaultdict(int)
    branches = defaultdict(int)
    overtime_count = 0
    overtime_period_counts = defaultdict(int)
    rejection_reasons = defaultdict(int)
    game_reasons = defaultdict(int)
    rejected_players = 0
    zero_minute_rows = 0
    observed_zero_minute_rows = 0
    closing_rows = 0
    for item in items:
        status = item.get("status") or "unknown"
        statuses[status] += 1
        reconciled = status == "reconciled"
        if reconciled and item.get("branch"):
            branches[item["branch"]] += 1
        if reconciled and item.get("overtime"):
            overtime_count += 1
        overtime_periods = item.get("overtimePeriods") or []
        if reconciled and overtime_periods:
            overtime_period_counts[len(overtime_periods)] += 1
        for reason, count in (item.get("rejectionReasons") or {}).items():
            rejection_reasons[reason] += int(count)
        for reason in item.get("gameReasons") or []:
            game_reasons[reason] += 1
        rejected_players += len(item.get("rejectedPlayers") or {})
        zero_minute_rows += int(item.get("zeroMinutePlayers") or 0)
        if reconciled:
            observed_zero_minute_rows += int(item.get("zeroMinutePlayers") or 0)
            closing_rows += int(item.get("closingPlayers") or 0)
    timestamps = sorted({str(item.get("observedAt")) for item in items if item.get("observedAt")})
    dates = sorted({str(item.get("date")) for item in items if item.get("date")})
    return {
        "featureVersion": feature_version,
        "closingVersion": closing_version,
        "evidenceVersion": "closing-evidence-1",
        "source": source,
        "games": len(items),
        "reconciledGames": statuses.get("reconciled", 0),
        "incompleteGames": statuses.get("incomplete", 0),
        "rejectedGames": statuses.get("rejected", 0),
        "missingCoverageGames": statuses.get("incomplete", 0),
        "complete": statuses.get("incomplete", 0) == 0,
        "closingRows": closing_rows,
        "zeroMinuteRows": zero_minute_rows,
        "observedZeroMinuteRows": observed_zero_minute_rows,
        "rejectedPlayers": rejected_players,
        "closeGames": branches.get("close", 0),
        "lopsidedGames": branches.get("lopsided", 0),
        "overtimeGames": overtime_count,
        "overtimePeriods": {str(k): v for k, v in sorted(overtime_period_counts.items())},
        "rejectionReasons": dict(sorted(rejection_reasons.items())),
        "gameReasons": dict(sorted(game_reasons.items())),
        "statusCounts": dict(sorted(statuses.items())),
        "observedAt": timestamps[-1] if timestamps else None,
        "dateRange": {"from": dates[0], "to": dates[-1]} if dates else None,
        "window": {"startGameSeconds": WINDOW_START_SECONDS,
                   "endGameSeconds": WINDOW_END_SECONDS, "seconds": WINDOW_SECONDS},
        "closeMargin": CLOSE_MARGIN,
        "units": {"clock": "elapsed_game_seconds", "minutes": "minutes",
                  "attempts": "FGA + 0.44*FTA", "shots": "counts"},
    }


def _period_bounds(period):
    if period <= 4:
        start = 720.0 * (period - 1)
        return start, start + 720.0
    start = WINDOW_END_SECONDS + 300.0 * (period - 5)
    return start, start + 300.0


def _season_from_game(game):
    text = str(game)
    if len(text) >= 5 and text[:3] == "002" and text[3:5].isdigit():
        return 2000 + int(text[3:5]) + 1
    return None

def _team_rating(team_history, team, day, games=15):
    """Pre-tip team averages using strictly earlier games only."""
    items = getattr(team_history, "by_team", {}).get(team, [])
    dates = getattr(team_history, "dates", {}).get(team, [])
    end = bisect_left(dates, day)
    rows = items[max(0, end - games):end]
    if len(rows) < 5:
        return None
    fields = ("off_rating", "def_rating", "pace")
    if any(any(r.get(field) is None for field in fields) for r in rows):
        return None
    return {field: float(np.mean([r[field] for r in rows])) for field in fields}


def _sigmoid(value):
    return 1.0 / (1.0 + math.exp(-max(-40.0, min(40.0, float(value)))))


def _features(home, away):
    # Both rating arguments are pregame averages: lower ``def_rating`` means a
    # better defense, so strength is the absolute difference in net ratings.
    strength = abs((home["off_rating"] - home["def_rating"])
                   - (away["off_rating"] - away["def_rating"])) / 10.0
    pace = (home["pace"] + away["pace"]) / 2.0 - 100.0
    return [1.0, strength, pace]


def fit_close_model(histories, team_history, cutoff, *, ridge=2.0):
    """Logistic model for P(game is close at the final-five-minute mark).

    Team strength and pace are known before tip. Historical labels come only
    from games with reconciled closing features before the cutoff.
    """
    cutoff = _date(cutoff)
    # Collect the two teams and date of each game, then build training rows
    # from team ratings strictly before that game's date. Using the game's own
    # team rows would leak the outcome and make the rating edge identically
    # zero for the mirrored home/away rows.
    by_game = defaultdict(dict)
    for team, rows in getattr(team_history, "by_team", {}).items():
        for row in rows:
            day = row.get("date")
            if row.get("game") and day and day < cutoff.isoformat():
                by_game[row["game"]][team] = day
    labels = {}
    for rows in histories.values():
        for row in rows:
            if row.get("date", "9999") >= cutoff.isoformat():
                continue
            closing = row.get("closing")
            if not is_usable_closing(closing) or row["game"] in labels:
                continue
            labels[row["game"]] = bool(closing.get("close"))
    examples = []
    for game, close in labels.items():
        teams = by_game.get(game) or {}
        if len(teams) < 2:
            continue
        (team_a, day), (team_b, _) = sorted(teams.items())[:2]
        home = _team_rating(team_history, team_a, day)
        away = _team_rating(team_history, team_b, day)
        if home is None or away is None:
            continue
        examples.append((_features(home, away), 1.0 if close else 0.0))
    if len(examples) < MIN_CLOSE_FIT_GAMES or len({y for _, y in examples}) < 2:
        return None
    x = np.asarray([row[0] for row in examples], dtype=float)
    y = np.asarray([row[1] for row in examples], dtype=float)
    beta = np.zeros(3)
    penalty = np.diag([0.0, ridge, ridge])
    for _ in range(30):
        p = 1.0 / (1.0 + np.exp(-np.clip(x @ beta, -40, 40)))
        weights = np.maximum(p * (1.0 - p), 1e-6)
        gradient = x.T @ (y - p) - penalty @ beta
        hessian = x.T @ (x * weights[:, None]) + penalty + np.eye(3) * 1e-6
        step = np.linalg.solve(hessian, gradient)
        beta += step
        if np.max(np.abs(step)) < 1e-7:
            break
    return {
        "version": CLOSING_VERSION,
        "featureNames": ["intercept", "absRatingEdgePer10", "paceMinus100"],
        "coefficients": [round(float(v), 6) for v in beta],
        "trainingGames": len(examples),
        "trainingCloseRate": round(float(y.mean()), 5),
        "ridge": ridge,
        "through": cutoff.isoformat(),
        "rule": "final 5:00 of Q4, |margin at 5:00| <= 8; overtime separate",
        "homeCourtAdvantageIncluded": False,
    }


def pregame_close_probability(model, team_history, home_team, away_team, day):
    if not model or not home_team or not away_team:
        return None
    home = _team_rating(team_history, home_team, day)
    away = _team_rating(team_history, away_team, day)
    if home is None or away is None:
        return None
    x = _features(home, away)
    value = sum(float(c) * v for c, v in zip(model["coefficients"], x))
    return round(float(np.clip(_sigmoid(value), .03, .97)), 5)


def _closing_decomposition(rows):
    games = [r["closing"] for r in rows if is_usable_closing(r.get("closing"))]
    if not games:
        return None

    def summarize(group):
        n = len(group)
        if not n:
            return {"games": 0}
        minutes = sum(g["minutes"] for g in group)
        fga = sum(g["fga"] for g in group)
        fta = sum(g["fta"] for g in group)
        points = sum(g["pts"] for g in group)
        attempts = fga + .44 * fta
        return {
            "games": n,
            "minutesPerGame": round(minutes / n, 3),
            "fgaPerGame": round(fga / n, 3),
            "ftaPerGame": round(fta / n, 3),
            "pointsPerGame": round(points / n, 3),
            "fgaPerMinute": round(fga / minutes, 4) if minutes else None,
            "ftaPerMinute": round(fta / minutes, 4) if minutes else None,
            "pointsPerMinute": round(points / minutes, 4) if minutes else None,
            "pointsPerAttempt": round(points / attempts, 4) if attempts else None,
        }

    close = [g for g in games if g["close"]]
    lopsided = [g for g in games if not g["close"]]
    return {
        "definition": "final 5:00 of Q4; close means |margin at window start| <= 8; overtime separate",
        "close": summarize(close), "lopsided": summarize(lopsided),
        "overtimeGames": sum(bool(g.get("overtime")) for g in games),
        "note": "Decomposes closing scoring into minutes, shot/free-throw volume per minute and conversion; small samples are noisy.",
    }


def _recency_weight(day, row_day, half_life):
    age = max(0, (day - row_day).days)
    return 2.0 ** (-age / max(float(half_life), 1e-6))


def closing_usage_estimate(rows, day, *, half_life=CLOSING_USAGE_HALF_LIFE,
                           prior_minutes=CLOSING_USAGE_PRIOR_MINUTES,
                           prior_rate=CLOSING_USAGE_DEFAULT_RATE):
    """Recency-decayed closing-window shot/free-throw usage per minute.

    Uses only reconciled closing features strictly before ``day``. Each game
    is weighted by elapsed days at its own half-life, attempts are
    ``FGA + 0.44 * FTA`` and exposure is closing-window minutes. The overall
    rate is shrunk toward a neutral prior with ``prior_minutes`` of pseudo-
    exposure; close and lopsided branch rates are shrunk toward that overall
    rate. This is an estimate, not a causal decomposition.
    """
    day = _date(day)
    groups = {"all": [], "close": [], "lopsided": []}
    for row in rows or []:
        if row.get("min", 0) <= 0:
            continue
        row_day = _date(row["date"])
        if row_day >= day:
            continue
        feature = row.get("closing")
        if not is_usable_closing(feature):
            continue
        weight = _recency_weight(day, row_day, half_life)
        minutes = max(0.0, float(feature.get("minutes") or 0))
        attempts = (float(feature.get("fga") or 0)
                    + .44 * float(feature.get("fta") or 0))
        item = (weight, minutes, attempts)
        groups["all"].append(item)
        groups["close" if feature.get("close") else "lopsided"].append(item)

    def totals(items):
        return (sum(w for w, _, _ in items),
                sum(w * m for w, m, _ in items),
                sum(w * a for w, _, a in items))

    _, all_minutes, all_attempts = totals(groups["all"])
    overall_rate = ((all_attempts + prior_minutes * prior_rate)
                    / (all_minutes + prior_minutes))

    def summary(items, base_rate):
        weighted_games, weighted_minutes, weighted_attempts = totals(items)
        rate = ((weighted_attempts + prior_minutes * base_rate)
                / (weighted_minutes + prior_minutes))
        return {
            "games": len(items),
            "weightedGames": round(float(weighted_games), 3),
            "weightedMinutes": round(float(weighted_minutes), 3),
            "weightedAttempts": round(float(weighted_attempts), 3),
            "ratePerMinute": round(float(rate), 4),
        }

    return {
        "version": CLOSING_VERSION,
        "definition": "elapsed-day decayed reconciled closing-window (FGA + 0.44*FTA) per closing minute",
        "attemptsDefinition": "FGA + 0.44*FTA",
        "halfLifeDays": float(half_life),
        "priorMinutes": float(prior_minutes),
        "priorRatePerMinute": round(float(prior_rate), 4),
        "all": summary(groups["all"], prior_rate),
        "close": summary(groups["close"], overall_rate),
        "lopsided": summary(groups["lopsided"], overall_rate),
    }


def closing_usage_similarity(feature, target_rate, *, scale=CLOSING_USAGE_SIMILARITY_SCALE,
                             reliability_minutes=CLOSING_USAGE_RELIABILITY_MINUTES):
    """Mild similarity factor between a donor closing game and the current rate.

    Games with no closing-window minutes carry no per-minute usage evidence
    and stay neutral. Short stints are tempered by their exposure.
    """
    if not is_usable_closing(feature):
        return 1.0
    minutes = max(0.0, float(feature.get("minutes") or 0))
    if minutes <= 0:
        return 1.0
    attempts = float(feature.get("fga") or 0) + .44 * float(feature.get("fta") or 0)
    observed = attempts / minutes
    reliability = minutes / (minutes + max(float(reliability_minutes), 1e-6))
    match = math.exp(-abs(observed - float(target_rate)) / max(float(scale), 1e-6))
    return float((1.0 - reliability) + reliability * match)


def closing_summary(histories, player_id, cutoff=None, games=60):
    cutoff_day = _date(cutoff) if cutoff else None
    rows = []
    for row in histories.get(str(player_id), []):
        if row.get("min", 0) <= 0:
            continue
        if cutoff_day and _date(row["date"]) > cutoff_day:
            continue
        rows.append(row)
    rows.sort(key=lambda r: (r["date"], r["game"]))
    recent = rows[-games:]
    if cutoff_day is not None:
        estimate_day = cutoff_day + timedelta(days=1)
    elif recent:
        estimate_day = _date(recent[-1]["date"]) + timedelta(days=1)
    else:
        estimate_day = date(2000, 1, 1)
    return {
        "closingVersion": CLOSING_VERSION,
        "all": _closing_decomposition(recent),
        "availableGames": sum(1 for r in recent if is_usable_closing(r.get("closing"))),
        "usageEstimate": closing_usage_estimate(recent, estimate_day),
    }


def late_usage_cohort(histories, cutoff, *, min_close_games=5, minimum_close_minutes=20.0,
                      top_fraction=.25):
    """Predeclare a late-usage cohort from data strictly before the cutoff.

    The rule is deterministic and outcome-free: among players with enough
    reconciled close-window minutes before the cutoff, select the highest
    close-window (FGA + .44*FTA) per minute. Ties are broken by player ID.
    """
    cutoff_day = _date(cutoff)
    metrics = []
    for pid, rows in histories.items():
        close = [r["closing"] for r in rows
                 if r.get("date", "9999") < cutoff_day.isoformat()
                 and r.get("min", 0) > 0 and is_usable_closing(r.get("closing"))
                 and r["closing"].get("close")]
        minutes = sum(g["minutes"] for g in close)
        if len(close) < min_close_games or minutes < minimum_close_minutes:
            continue
        attempts = sum(g["fga"] + .44 * g["fta"] for g in close)
        metrics.append((attempts / minutes, str(pid), len(close), minutes))
    metrics.sort(key=lambda x: (-x[0], x[1]))
    if not metrics:
        return []
    count = max(1, int(math.ceil(len(metrics) * top_fraction)))
    return [row[1] for row in metrics[:count]]
