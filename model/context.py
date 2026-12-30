"""Pregame inputs derived from compact NBA team and player game rows."""
import math
from bisect import bisect_left
from collections import defaultdict
from statistics import median

import numpy as np

FIELDS = ("pace", "def_rating", "off_rating", "opp_tov_per100", "opp_misses_per100",
          "opp_fta_per100")
_POSITIVE_FIELDS = frozenset(("pace", "def_rating", "off_rating"))
_NEUTRAL_FACTOR = 1.0
_REFERENCE_REASONS = {
    "missing": "league_reference_missing",
    "invalid": "league_reference_invalid",
    "nonfinite": "league_reference_nonfinite",
    "negative": "league_reference_negative",
    "zero": "league_reference_zero",
}
_PROBLEM_PRIORITY = ("nonfinite", "negative", "zero", "invalid", "missing")


def _day_text(value):
    """Return the comparable YYYY-MM-DD day text for a team-row date."""
    if isinstance(value, str):
        text = value.strip()
        if not text:
            return None
        return text[:10] if len(text) >= 10 and text[4] == "-" and text[7] == "-" else text
    if value is not None and hasattr(value, "isoformat"):
        try:
            return str(value.isoformat())[:10]
        except (TypeError, ValueError):
            return None
    return None


def _parse_field(field, raw):
    """Validate one raw team-row field before it enters an average.

    Valid zero event counts remain usable data; negative, nonfinite, missing,
    Boolean, textual and non-numeric values are excluded instead of poisoning
    league references or becoming fractional powers of negative ratios.
    """
    if raw is None:
        return None, "missing"
    if isinstance(raw, (bool, np.bool_)) or isinstance(raw, str):
        return None, "invalid"
    try:
        number = float(raw)
    except (TypeError, ValueError):
        return None, "invalid"
    if not math.isfinite(number):
        return None, "nonfinite"
    if number < 0:
        return None, "negative"
    if field in _POSITIVE_FIELDS and number <= 0:
        return None, "zero"
    return number, None


def _pick_problem(problems):
    for problem in _PROBLEM_PRIORITY:
        if problem in problems:
            return problem
    return "missing"


def _reference_reason(problem):
    return _REFERENCE_REASONS.get(problem, "league_reference_missing")


def _input_reason(prefix, problem):
    return f"{prefix}_{problem or 'missing'}"


def _bound(value):
    return float(np.clip(value, .90, 1.10))


def _display(value):
    if value is None or isinstance(value, (bool, np.bool_)) or isinstance(value, str):
        return None
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return round(number, 1) if math.isfinite(number) else None


class TeamHistory:
    def __init__(self, rows):
        self.by_team = defaultdict(list)
        usable = []
        for row in rows or ():
            if not isinstance(row, dict):
                continue
            team = row.get("team")
            if team is None or (isinstance(team, str) and not team.strip()):
                continue
            day = _day_text(row.get("date"))
            if day is None:
                continue
            usable.append((day, str(row.get("game") or ""), team, row))
        for day, game, team, row in sorted(usable, key=lambda item: (item[0], item[1])):
            self.by_team[team].append(row)
        self._days = {
            team: [_day_text(row.get("date")) for row in items]
            for team, items in self.by_team.items()}
        self.dates = {
            team: list(days) for team, days in self._days.items()}
        self._contexts = {}

    def _prior(self, team, day):
        items = self.by_team.get(team, [])
        end = bisect_left(self.dates.get(team, []), day)
        return items[max(end - 15, 0):end]

    def context(self, team, opponent, day):
        """Team priors use only rows strictly before the explicit information cutoff."""
        if not team or not opponent:
            return None
        day = _day_text(day)
        if day is None:
            return None
        key = (team, opponent, day)
        if key not in self._contexts:
            a, b = self._prior(team, day), self._prior(opponent, day)
            if len(a) < 5 or len(b) < 5:
                return None
            references = [row for t in self.by_team for row in self._prior(t, day)]
            baseline = {}
            baseline_problems = {}
            for field in FIELDS:
                values = []
                problems = []
                for row in references:
                    value, problem = _parse_field(field, row.get(field))
                    if value is not None:
                        values.append(value)
                    elif problem is not None:
                        problems.append(problem)
                if values:
                    mean = float(np.mean(values))
                    if math.isfinite(mean):
                        baseline[field] = mean
                        baseline_problems[field] = None
                    else:
                        baseline[field] = None
                        baseline_problems[field] = "nonfinite"
                else:
                    baseline[field] = None
                    baseline_problems[field] = _pick_problem(problems)
            aa, bb = [self._shrink(rows, baseline) for rows in (a, b)]
            pace_values = [value for value in (aa.get("pace"), bb.get("pace"))
                           if value is not None and math.isfinite(value) and value > 0]
            pace = sum(pace_values) / len(pace_values) if pace_values else None

            reasons = {}

            def neutral(name, reason):
                reasons[name] = reason
                return _NEUTRAL_FACTOR

            def reference_value(field, *, positive_only):
                value = baseline.get(field)
                if value is None:
                    return None, _reference_reason(baseline_problems.get(field))
                if not math.isfinite(value):
                    return None, "league_reference_nonfinite"
                if value < 0:
                    return None, "league_reference_negative"
                if value == 0:
                    return None, "league_reference_zero"
                if positive_only and value <= 0:
                    return None, "league_reference_nonpositive"
                return float(value), None

            pace_reference, pace_reason = reference_value("pace", positive_only=True)
            if pace is None:
                possessions = None
                possessions_reason = (
                    _input_reason("pace_input", _pick_problem(
                        [p for p in (
                            _parse_field("pace", row.get("pace"))[1]
                            for row in a) if p] +
                        [p for p in (
                            _parse_field("pace", row.get("pace"))[1]
                            for row in b) if p]))
                    if pace_reason is None else pace_reason)
            elif pace_reference is None:
                possessions = None
                possessions_reason = pace_reason
            else:
                possessions = pace / pace_reference
                if not (math.isfinite(possessions) and possessions > 0):
                    possessions = None
                    possessions_reason = "invalid_possessions_ratio"
                else:
                    possessions_reason = None

            def reference_rate_factor(name, field, exponent):
                if possessions is None:
                    return neutral(name, possessions_reason or "pace_reference_unavailable")
                base_value, reason = reference_value(field, positive_only=True)
                if reason is not None:
                    return neutral(name, reason)
                value = bb.get(field)
                if value is None:
                    return neutral(name, _input_reason(
                        "opponent_rate",
                        _pick_problem([p for p in (
                            _parse_field(field, row.get(field))[1]
                            for row in b) if p])))
                if not math.isfinite(value) or value < 0:
                    return neutral(name, "opponent_rate_invalid")
                ratio = value / base_value
                if not math.isfinite(ratio):
                    return neutral(name, "nonfinite_ratio")
                if ratio < 0:
                    return neutral(name, "negative_ratio")
                try:
                    adjustment = _bound(possessions * ratio ** exponent)
                except (ValueError, OverflowError, ZeroDivisionError):
                    return neutral(name, "invalid_adjustment")
                if not math.isfinite(adjustment):
                    return neutral(name, "nonfinite_adjustment")
                return adjustment

            def defensive_factor(name, exponent):
                if possessions is None:
                    return neutral(name, possessions_reason or "pace_reference_unavailable")
                base_value, reason = reference_value("def_rating", positive_only=True)
                if reason is not None:
                    return neutral(name, reason)
                value = bb.get("def_rating")
                if value is None:
                    return neutral(name, _input_reason(
                        "opponent_rating",
                        _pick_problem([p for p in (
                            _parse_field("def_rating", row.get("def_rating"))[1]
                            for row in b) if p])))
                if not math.isfinite(value) or value <= 0:
                    return neutral(name, "opponent_rating_invalid")
                efficiency = value / base_value
                if not math.isfinite(efficiency) or efficiency <= 0:
                    return neutral(name, "invalid_efficiency_ratio")
                try:
                    adjustment = _bound(possessions * efficiency ** exponent)
                except (ValueError, OverflowError, ZeroDivisionError):
                    return neutral(name, "invalid_adjustment")
                if not math.isfinite(adjustment):
                    return neutral(name, "nonfinite_adjustment")
                return adjustment

            attempts = defensive_factor("attempts", .25)
            free_throws = reference_rate_factor("freeThrows", "opp_fta_per100", .25)
            rebounds = reference_rate_factor("rebounds", "opp_misses_per100", .35)
            assists = defensive_factor("assists", .35)
            steals = reference_rate_factor("steals", "opp_tov_per100", .35)
            if possessions is None:
                turnovers = neutral("turnovers", possessions_reason or "pace_reference_unavailable")
            else:
                turnovers = _bound(possessions)
                if not math.isfinite(turnovers):
                    turnovers = neutral("turnovers", "nonfinite_adjustment")
            result = {
                "estimatedPace": _display(pace),
                "opponentDefensiveRating": _display(bb.get("def_rating")),
                "opponentTurnoversPer100": _display(bb.get("opp_tov_per100")),
                "opponentMissedFGPer100": _display(bb.get("opp_misses_per100")),
                "sampleGames": [len(a), len(b)],
                "through": max(_day_text(a[-1].get("date")), _day_text(b[-1].get("date"))),
                "attempts": attempts,
                "freeThrows": free_throws,
                "rebounds": rebounds,
                "assists": assists,
                "steals": steals,
                "turnovers": turnovers,
            }
            if reasons:
                result["missingAdjustments"] = sorted(reasons)
                result["adjustmentReasons"] = dict(sorted(reasons.items()))
            self._contexts[key] = result
        return self._contexts[key]

    @staticmethod
    def _shrink(rows, baseline):
        weights = 2 ** (np.arange(-len(rows) + 1, 1) / 8)
        shrunk = {}
        for field in FIELDS:
            parsed = [_parse_field(field, row.get(field)) for row in rows]
            values = [value for value, _ in parsed]
            mask = np.asarray([value is not None for value in values], dtype=bool)
            base = baseline.get(field)
            if base is not None and not math.isfinite(float(base)):
                base = None
            if mask.all():
                if base is not None:
                    shrunk[field] = (
                        float(np.dot(weights, values)) + 5 * float(base)) / (
                        float(weights.sum()) + 5)
                else:
                    shrunk[field] = float(np.dot(weights, values)) / float(weights.sum())
            else:
                valid_values = [value for value in values if value is not None]
                if not valid_values:
                    shrunk[field] = None
                    continue
                valid_weights = weights[mask]
                if base is not None:
                    shrunk[field] = (
                        float(np.dot(valid_weights, valid_values)) + 5 * float(base)) / (
                        float(valid_weights.sum()) + 5)
                else:
                    shrunk[field] = (
                        float(np.dot(valid_weights, valid_values)) /
                        float(valid_weights.sum()))
        return shrunk


def _known_minutes(row):
    """Return finite minutes for a participation row, or None when unknown.

    Missing, Boolean, non-numeric and nonfinite minute evidence cannot prove
    either an appearance or an absence.  A finite nonpositive value is a known
    non-appearance (DNP) label; a finite positive value is a known appearance.
    """
    if not isinstance(row, dict) or "min" not in row:
        return None
    raw = row.get("min")
    if raw is None or isinstance(raw, (bool, np.bool_)):
        return None
    try:
        value = float(raw)
    except (TypeError, ValueError, OverflowError):
        return None
    return value if math.isfinite(value) else None


def teammate_roles(played, team, excluded, by_player):
    """Return observed on/off splits.

    Absence requires a known game roster DNP: a teammate row for this team with
    finite nonpositive minutes.  Unknown participation (missing/corrupt
    minutes), games without a teammate row and rows for another team are
    excluded from both groups rather than treated as appearances or absences.
    """
    result = []
    for pid, name in excluded:
        teammate_rows = by_player.get(pid, [])
        regular_minutes = []
        for r in teammate_rows:
            if not isinstance(r, dict) or r.get("team") != team:
                continue
            minutes = _known_minutes(r)
            if minutes is not None and minutes > 0:
                regular_minutes.append(minutes)
        regular_minutes = regular_minutes[-10:]
        if len(regular_minutes) < 4 or median(regular_minutes) < 20:
            continue
        by_game = {
            r["game"]: r for r in teammate_rows
            if isinstance(r, dict) and r.get("team") == team
            and r.get("game") is not None}
        on = []
        off = []
        for row in played[-45:]:
            if not isinstance(row, dict) or row.get("team") != team:
                continue
            appearance_minutes = _known_minutes(row)
            if appearance_minutes is None or appearance_minutes <= 0:
                continue
            known = by_game.get(row.get("game"))
            if known is None:
                continue
            teammate_minutes = _known_minutes(known)
            if teammate_minutes is None:
                continue
            (on if teammate_minutes > 0 else off).append(row)
        if not on or not off:
            continue
        rate = lambda group: sum(r["fga"] for r in group) / sum(r["min"] for r in group)
        result.append({"playerId": pid, "name": name, "gamesWithout": len(off), "gamesWith": len(on),
                       "attemptsPer36Without": round(rate(off) * 36, 2),
                       "attemptsPer36With": round(rate(on) * 36, 2),
                       "minutesWithout": round(float(median([r["min"] for r in off])), 1),
                       "minutesWith": round(float(median([r["min"] for r in on])), 1)})
    return sorted(result, key=lambda r: (-r["gamesWithout"], r["name"]))[:4]
