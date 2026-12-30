"""Canonical scoring-line, minutes and exposure validation contract (A16a).

This module is the single source of truth for converting a played-game or
whole-draw box score into a scoring line accepted by
:func:`fantasy_projections.model.score`.  It is intentionally independent of
the experimental replay/feature modules so the ordinary released forecast path
never imports experimental code.

Contracts owned here
--------------------
* Complete integer-count scoring lines: all sixteen scorer counts, physical
  shooting identities (including the two-point inequality
  ``FGM - 3PM <= FGA - 3PA``), points/rebound/miss identities, derived scoring
  field consistency (``reb``, ``fgmi``, ``ftmi``, ``dd``, ``td``, bonuses) and
  alias-conflict rejection.
* Fractional minutes are strictly separate from integer counts.  A minute
  value is validated as a finite nonnegative/positive number and attached to a
  canonical count line only immediately before invoking the released scorer.
  Missing minutes for a minute-weighted configuration are explicit
  unavailable; minutes are never rounded into an integer count or averaged
  across draws.
* Shared exposure bounds aligned with assignment A05: positive regulation
  minutes bounded by 48, nonnegative overtime, total = regulation + overtime
  bounded by 60, per-quarter profile values in [0, 12] and profile sums
  reconciled with the draw regulation/overtime/total minutes.
* Minute-aware whole-box scoring that preserves per-draw minutes alignment and
  the released scorer's exact Decimal half-up semantics.
"""
from __future__ import annotations

import math
from collections.abc import Mapping

import numpy as np

from . import model as model_module

# ---------------------------------------------------------------------------
# Minutes / exposure constants aligned with assignment A05
MIN_POSITIVE_MINUTES = 0.001
REGULATION_MAX_MINUTES = 48.0
PERIOD_MAX_MINUTES = 12.0
MAX_WHOLE_GAME_FALLBACK_MINUTES = 60.0
RECONCILIATION_TOLERANCE_MINUTES = 0.05

COUNT_FIELDS = tuple(model_module.COUNTS)
ALIASES = dict(model_module.ALIASES)
DERIVED_FIELDS = ("reb", "fgmi", "ftmi", "dd", "td") + tuple(model_module.BONUSES)
ALLOWED_SCORING_FIELDS = frozenset(
    (*COUNT_FIELDS, *ALIASES, *DERIVED_FIELDS))
PERIOD_PROFILE_KEYS = (
    "q1Minutes", "q2Minutes", "q3Minutes", "q4Minutes", "overtimeMinutes",
)


class ScoringLineError(ValueError):
    """Typed rejection of an invalid scoring line, minutes value or exposure."""

    def __init__(self, message, *, code=None):
        super().__init__(message)
        self.code = str(code or "invalid_scoring_line")


# ---------------------------------------------------------------------------
# Scalar numeric helpers
def _is_real_number(value):
    if isinstance(value, (bool, np.bool_)):
        return False
    return isinstance(value, (int, float, np.integer, np.floating))


def _coerce_count(value, field):
    """Coerce one nonnegative integral count, rejecting guesses/fractions."""
    if value is None:
        return None
    if isinstance(value, (bool, np.bool_)):
        raise ScoringLineError(
            f"scoring count {field} must be an integer, not a boolean",
            code=f"invalid_count:{field}")
    if not _is_real_number(value):
        # Accept decimal-like numeric strings? No: strict rejection avoids
        # silently rounding malformed source fields.
        raise ScoringLineError(
            f"scoring count {field} must be a finite nonnegative integer",
            code=f"invalid_count:{field}")
    number = float(value)
    if not math.isfinite(number) or number < 0 or number != math.floor(number):
        raise ScoringLineError(
            f"scoring count {field} must be a finite nonnegative integer",
            code=f"invalid_count:{field}")
    return int(number)


def validate_minutes_value(value, *, label="minutes", allow_zero=True,
                           max_value=MAX_WHOLE_GAME_FALLBACK_MINUTES,
                           positive_minimum=None):
    """Validate one fractional minutes value without rounding it.

    ``bool``, non-numeric, non-finite, negative and above-cap values are
    rejected.  Zero is only allowed when ``allow_zero`` is true.
    """
    if isinstance(value, (bool, np.bool_)) or not _is_real_number(value):
        raise ScoringLineError(
            f"{label} must be a finite numeric value", code="invalid_minutes")
    number = float(value)
    if not math.isfinite(number):
        raise ScoringLineError(
            f"{label} must be finite", code="nonfinite_minutes")
    minimum = 0.0 if allow_zero else MIN_POSITIVE_MINUTES
    if positive_minimum is not None:
        minimum = max(minimum, float(positive_minimum))
    if number < minimum or (not allow_zero and number <= 0.0 and
                            positive_minimum is None):
        raise ScoringLineError(
            f"{label} must be positive" if not allow_zero else
            f"{label} must be nonnegative",
            code="nonpositive_minutes" if not allow_zero else "negative_minutes")
    if number > float(max_value):
        raise ScoringLineError(
            f"{label} exceeds maximum supported exposure {max_value}",
            code="minutes_exceed_cap")
    return number


def validate_minutes_array(values, *, label="minutes", length=None,
                           allow_zero=True,
                           max_value=MAX_WHOLE_GAME_FALLBACK_MINUTES):
    """Validate an aligned 1D fractional minutes array without rounding."""
    if isinstance(values, (str, bytes)) or not hasattr(values, "__len__"):
        raise ScoringLineError(
            f"{label} must be a one-dimensional length-N array",
            code="invalid_minutes_array")
    raw = np.asarray(values)
    if raw.ndim != 1:
        raise ScoringLineError(
            f"{label} must be one-dimensional", code="invalid_minutes_array")
    n = len(raw)
    if length is not None and n != int(length):
        raise ScoringLineError(
            f"{label} must align with draw count N={int(length)}",
            code="minutes_length_mismatch")
    if raw.dtype.kind == "b":
        raise ScoringLineError(
            f"{label} must not contain booleans", code="invalid_minutes_array")
    if raw.dtype.kind == "O":
        numbers = []
        for item in raw.tolist():
            if isinstance(item, (bool, np.bool_)) or not _is_real_number(item):
                raise ScoringLineError(
                    f"{label} must contain finite numeric values",
                    code="invalid_minutes_array")
            number = float(item)
            if not math.isfinite(number):
                raise ScoringLineError(
                    f"{label} contains non-finite values",
                    code="nonfinite_minutes")
            numbers.append(number)
        numbers = np.asarray(numbers, dtype=np.float64)
    elif raw.dtype.kind in "iuf":
        numbers = raw.astype(np.float64)
        if not np.all(np.isfinite(numbers)):
            raise ScoringLineError(
                f"{label} contains non-finite values", code="nonfinite_minutes")
    else:
        raise ScoringLineError(
            f"{label} must contain finite numeric values",
            code="invalid_minutes_array")
    if np.any(numbers < 0) or (not allow_zero and np.any(numbers <= 0)):
        raise ScoringLineError(
            f"{label} must be nonnegative" if allow_zero else
            f"{label} must be positive",
            code="negative_minutes" if allow_zero else "nonpositive_minutes")
    if len(numbers) and float(np.max(numbers)) > float(max_value):
        raise ScoringLineError(
            f"{label} exceeds maximum supported exposure {max_value}",
            code="minutes_exceed_cap")
    return numbers


# ---------------------------------------------------------------------------
# Integer scoring-line validation
def _parse_scoring_fields(line, *, context="scoring line"):
    """Parse supplied scalar fields, resolving aliases and catching conflicts."""
    if not isinstance(line, Mapping):
        raise ScoringLineError(f"{context} must be a mapping",
                               code="invalid_scoring_line")
    counts = {}
    supplied_derived = {}
    for raw_key, raw_value in line.items():
        key = str(raw_key)
        if key == "min":
            raise ScoringLineError(
                "fractional minutes must be validated separately and never "
                "placed in the integer count validator",
                code="minutes_in_count_line")
        if key not in ALLOWED_SCORING_FIELDS:
            raise ScoringLineError(
                f"unsupported scoring field: {key}",
                code="unsupported_scoring_field")
        canonical = ALIASES.get(key, key)
        if raw_value is None:
            continue
        if canonical in COUNT_FIELDS:
            value = _coerce_count(raw_value, canonical)
            if canonical in counts and counts[canonical] != value:
                raise ScoringLineError(
                    f"conflicting values supplied for {canonical} alias",
                    code="conflicting_alias_values")
            counts[canonical] = value
        elif canonical in DERIVED_FIELDS:
            value = _coerce_count(raw_value, canonical)
            if canonical in supplied_derived and supplied_derived[canonical] != value:
                raise ScoringLineError(
                    f"conflicting values supplied for {canonical} alias",
                    code="conflicting_alias_values")
            supplied_derived[canonical] = value
        else:  # pragma: no cover - ALLOWED_SCORING_FIELDS partitions above
            raise ScoringLineError(
                f"unsupported scoring field: {key}",
                code="unsupported_scoring_field")
    return counts, supplied_derived


def _validate_scalar_identities(counts, supplied_derived, *,
                                context="scoring line"):
    """Validate all identities derivable from the supplied canonical counts."""
    derived_dependencies = {
        "reb": ("oreb", "dreb"),
        "fgmi": ("fgm", "fga"),
        "ftmi": ("ftm", "fta"),
        "dd": ("pts", "ast", "stl", "blk", "oreb", "dreb"),
        "td": ("pts", "ast", "stl", "blk", "oreb", "dreb"),
    }
    for name, (stat, _threshold) in model_module.BONUSES.items():
        derived_dependencies[name] = (
            ("oreb", "dreb") if stat == "reb" else (stat,))
    for derived in supplied_derived:
        dependencies = derived_dependencies.get(derived, ())
        if not all(field in counts for field in dependencies):
            raise ScoringLineError(
                f"{context} derived field {derived} requires its canonical "
                "base fields",
                code="derived_field_dependency_missing")

    if all(field in counts for field in ("fgm", "fga")) and \
            counts["fgm"] > counts["fga"]:
        raise ScoringLineError("FGM cannot exceed FGA",
                               code="makes_exceed_attempts")
    if all(field in counts for field in ("fg3m", "fg3a")) and \
            counts["fg3m"] > counts["fg3a"]:
        raise ScoringLineError("3PM cannot exceed 3PA",
                               code="makes_exceed_attempts")
    if all(field in counts for field in ("ftm", "fta")) and \
            counts["ftm"] > counts["fta"]:
        raise ScoringLineError("FTM cannot exceed FTA",
                               code="makes_exceed_attempts")
    if all(field in counts for field in ("fg3m", "fgm")) and \
            counts["fg3m"] > counts["fgm"]:
        raise ScoringLineError(
            "three-point makes cannot exceed total field goals made",
            code="three_point_fields_exceed_totals")
    if all(field in counts for field in ("fg3a", "fga")) and \
            counts["fg3a"] > counts["fga"]:
        raise ScoringLineError(
            "three-point attempts cannot exceed total field goal attempts",
            code="three_point_fields_exceed_totals")
    if all(field in counts for field in ("fgm", "fga", "fg3m", "fg3a")):
        if counts["fgm"] - counts["fg3m"] > counts["fga"] - counts["fg3a"]:
            raise ScoringLineError(
                "two-point makes cannot exceed two-point attempts "
                "(FGM-3PM > FGA-3PA)",
                code="two_point_makes_exceed_attempts")
    if all(field in counts for field in ("fgm", "fg3m", "ftm", "pts")):
        expected = 2 * counts["fgm"] + counts["fg3m"] + counts["ftm"]
        if counts["pts"] != expected:
            raise ScoringLineError(
                "points identity failed: pts != 2*(fgm-fg3m)+3*fg3m+ftm",
                code="points_identity_failed")
    rebound = None
    if all(field in counts for field in ("oreb", "dreb")):
        rebound = counts["oreb"] + counts["dreb"]
    if "reb" in supplied_derived:
        if all(field in counts for field in ("oreb", "dreb")):
            if supplied_derived["reb"] != counts["oreb"] + counts["dreb"]:
                raise ScoringLineError(
                    "rebound identity failed: reb != oreb + dreb",
                    code="rebound_identity_failed")
        else:
            raise ScoringLineError(
                "rebound identity requires oreb and dreb",
                code="derived_field_dependency_missing")
    if "fgmi" in supplied_derived:
        if not all(field in counts for field in ("fga", "fgm")):
            raise ScoringLineError(
                "fgmi identity requires fgm and fga",
                code="derived_field_dependency_missing")
        if supplied_derived["fgmi"] != counts["fga"] - counts["fgm"]:
            raise ScoringLineError(
                "fgmi identity failed: fgmi != fga - fgm",
                code="fgmi_identity_failed")
    if "ftmi" in supplied_derived:
        if not all(field in counts for field in ("fta", "ftm")):
            raise ScoringLineError(
                "ftmi identity requires ftm and fta",
                code="derived_field_dependency_missing")
        if supplied_derived["ftmi"] != counts["fta"] - counts["ftm"]:
            raise ScoringLineError(
                "ftmi identity failed: ftmi != fta - ftm",
                code="ftmi_identity_failed")
    doubles = None
    if all(field in counts for field in ("pts", "ast", "stl", "blk")) and \
            rebound is not None:
        doubles = sum(counts[field] >= 10
                      for field in ("pts", "ast", "stl", "blk")) + int(rebound >= 10)
        doubles = int(doubles)
    if "dd" in supplied_derived:
        if doubles is None:
            raise ScoringLineError(
                "dd identity requires pts, reb, ast, stl and blk",
                code="derived_field_dependency_missing")
        if supplied_derived["dd"] != int(doubles >= 2):
            raise ScoringLineError(
                "derived field dd is inconsistent with the box line",
                code="derived_field_mismatch")
    if "td" in supplied_derived:
        if doubles is None:
            raise ScoringLineError(
                "td identity requires pts, reb, ast, stl and blk",
                code="derived_field_dependency_missing")
        if supplied_derived["td"] != int(doubles >= 3):
            raise ScoringLineError(
                "derived field td is inconsistent with the box line",
                code="derived_field_mismatch")
    for name, (stat, threshold) in model_module.BONUSES.items():
        if name not in supplied_derived:
            continue
        value = counts.get(stat)
        if stat == "reb" and value is None:
            value = rebound
        if value is None:
            raise ScoringLineError(
                f"{name} identity requires {stat}",
                code="derived_field_dependency_missing")
        expected = int(value >= threshold)
        if supplied_derived[name] != expected:
            raise ScoringLineError(
                f"derived bonus field {name} is inconsistent with the box line",
                code="derived_field_mismatch")


def validate_scoring_line(line, *, require_complete=True, context="scoring line"):
    """Validate a scalar box-score line and return canonical integer counts.

    Fractional minutes (``min``) are rejected here by design.  Derived fields
    (``reb``, ``fgmi``, ``ftmi``, ``dd``, ``td`` and bonuses) are verified
    against the canonical counts and omitted from the returned counts-only
    dict so the released scorer recomputes them from coherent inputs.
    """
    counts, supplied_derived = _parse_scoring_fields(line, context=context)
    missing = [field for field in COUNT_FIELDS if field not in counts]
    if require_complete and missing:
        raise ScoringLineError(
            f"{context} missing required scoring fields: {missing}",
            code="missing_required_scoring_fields")
    _validate_scalar_identities(counts, supplied_derived, context=context)
    return {field: int(counts[field]) for field in COUNT_FIELDS if field in counts}


# ---------------------------------------------------------------------------
# Vectorized box-array validation
def _coerce_integer_array(values, label):
    if isinstance(values, (str, bytes)) or not hasattr(values, "__len__"):
        raise ScoringLineError(
            f"{label} must be a one-dimensional length-N array",
            code="invalid_box_array")
    if isinstance(values, np.ndarray):
        arr = values
    else:
        try:
            if any(isinstance(item, (bool, np.bool_)) for item in values):
                raise ScoringLineError(
                    f"{label} must contain integers, not booleans",
                    code="invalid_box_array")
        except TypeError:
            pass
        arr = np.asarray(values)
    if arr.ndim != 1:
        raise ScoringLineError(f"{label} must be one-dimensional",
                               code="invalid_box_array")
    if arr.dtype.kind == "b":
        raise ScoringLineError(
            f"{label} must contain integers, not booleans",
            code="invalid_box_array")
    if arr.dtype.kind in "iu":
        out = arr.astype(np.int64)
    elif arr.dtype.kind == "f":
        if not np.all(np.isfinite(arr)) or not np.all(arr == np.floor(arr)):
            raise ScoringLineError(
                f"{label} must contain finite integral values",
                code="invalid_box_array")
        out = arr.astype(np.int64)
    elif arr.dtype.kind == "O":
        converted = []
        for item in arr.tolist():
            if isinstance(item, (bool, np.bool_)) or not _is_real_number(item):
                raise ScoringLineError(
                    f"{label} must contain integers",
                    code="invalid_box_array")
            number = float(item)
            if not math.isfinite(number) or number != math.floor(number):
                raise ScoringLineError(
                    f"{label} must contain finite integral values",
                    code="invalid_box_array")
            converted.append(int(number))
        out = np.asarray(converted, dtype=np.int64)
    else:
        raise ScoringLineError(f"{label} must contain integers",
                               code="invalid_box_array")
    if np.any(out < 0):
        raise ScoringLineError(f"{label} must be nonnegative",
                               code="invalid_box_array")
    return out.astype(np.int64)


def resolve_box_arrays(box_score_draws, *, context="box score draws",
                       require_complete=True):
    """Validate aligned canonical box-score arrays and resolve aliases once.

    The returned ``fields`` includes any validated supplied derived fields (so
    legacy callers can inspect ``reb`` when it was explicitly provided) while
    all sixteen canonical counts are always present for complete lines.
    """
    if not isinstance(box_score_draws, Mapping) or not box_score_draws:
        raise ScoringLineError(f"{context} must be a nonempty mapping",
                               code="invalid_box_array")
    resolved = {}
    seen_lengths = set()
    for raw_key, values in box_score_draws.items():
        key = str(raw_key)
        if key == "min":
            raise ScoringLineError(
                "fractional minutes must not be supplied in integer box "
                "score draws",
                code="minutes_in_count_line")
        if key not in ALLOWED_SCORING_FIELDS:
            raise ScoringLineError(f"unsupported scorer field: {key}",
                                   code="unsupported_scoring_field")
        canonical = ALIASES.get(key, key)
        arr = _coerce_integer_array(values, f"{context}.{key}")
        if canonical in resolved and not np.array_equal(resolved[canonical], arr):
            raise ScoringLineError(
                f"conflicting values supplied for {canonical} alias",
                code="conflicting_alias_values")
        resolved[canonical] = arr
        seen_lengths.add(len(arr))
    if len(seen_lengths) != 1:
        raise ScoringLineError(
            "all box score fields must have equal draw length N",
            code="invalid_box_array")
    n = next(iter(seen_lengths))
    missing = [field for field in COUNT_FIELDS if field not in resolved]
    if require_complete and missing:
        raise ScoringLineError(
            f"box score output missing required scorer fields: {missing}",
            code="missing_required_scoring_fields")
    fields = resolved

    def has(*names):
        return all(name in fields for name in names)

    if has("fgm", "fga") and np.any(fields["fgm"] > fields["fga"]):
        raise ScoringLineError("makes cannot exceed attempts",
                               code="makes_exceed_attempts")
    if has("fg3m", "fg3a") and np.any(fields["fg3m"] > fields["fg3a"]):
        raise ScoringLineError("makes cannot exceed attempts",
                               code="makes_exceed_attempts")
    if has("ftm", "fta") and np.any(fields["ftm"] > fields["fta"]):
        raise ScoringLineError("makes cannot exceed attempts",
                               code="makes_exceed_attempts")
    if has("fg3m", "fgm") and np.any(fields["fg3m"] > fields["fgm"]):
        raise ScoringLineError(
            "three-point makes/attempts cannot exceed total makes/attempts",
            code="three_point_fields_exceed_totals")
    if has("fg3a", "fga") and np.any(fields["fg3a"] > fields["fga"]):
        raise ScoringLineError(
            "three-point makes/attempts cannot exceed total makes/attempts",
            code="three_point_fields_exceed_totals")
    if has("fgm", "fga", "fg3m", "fg3a") and np.any(
            fields["fgm"] - fields["fg3m"] > fields["fga"] - fields["fg3a"]):
        raise ScoringLineError(
            "two-point makes cannot exceed two-point attempts "
            "(FGM-3PM > FGA-3PA)",
            code="two_point_makes_exceed_attempts")
    if has("fgm", "fg3m", "ftm", "pts"):
        expected = 2 * fields["fgm"] + fields["fg3m"] + fields["ftm"]
        if np.any(fields["pts"] != expected):
            raise ScoringLineError(
                "points identity failed: pts != 2*(fgm-fg3m)+3*fg3m+ftm",
                code="points_identity_failed")
    rebound = None
    if has("oreb", "dreb"):
        rebound = fields["oreb"] + fields["dreb"]
    elif "reb" in fields:
        rebound = fields["reb"]
    if "reb" in fields:
        if has("oreb", "dreb"):
            if np.any(fields["reb"] != fields["oreb"] + fields["dreb"]):
                raise ScoringLineError("reb must equal oreb + dreb",
                                       code="rebound_identity_failed")
        else:
            raise ScoringLineError(
                "rebound identity requires oreb and dreb",
                code="derived_field_dependency_missing")
    if "fgmi" in fields:
        if not has("fga", "fgm"):
            raise ScoringLineError(
                "fgmi identity requires fgm and fga",
                code="derived_field_dependency_missing")
        if np.any(fields["fgmi"] != fields["fga"] - fields["fgm"]):
            raise ScoringLineError("fgmi must equal fga - fgm",
                                   code="fgmi_identity_failed")
    if "ftmi" in fields:
        if not has("fta", "ftm"):
            raise ScoringLineError(
                "ftmi identity requires ftm and fta",
                code="derived_field_dependency_missing")
        if np.any(fields["ftmi"] != fields["fta"] - fields["ftm"]):
            raise ScoringLineError("ftmi must equal fta - ftm",
                                   code="ftmi_identity_failed")
    doubles = None
    if has("pts", "ast", "stl", "blk") and rebound is not None:
        doubles = sum((fields[field] >= 10).astype(np.int64)
                      for field in ("pts", "ast", "stl", "blk"))
        doubles = doubles + (rebound >= 10).astype(np.int64)
    for derived_name in ("dd", "td"):
        if derived_name not in fields:
            continue
        if doubles is None:
            raise ScoringLineError(
                f"{derived_name} identity requires pts, reb, ast, stl and blk",
                code="derived_field_dependency_missing")
        expected = (doubles >= (2 if derived_name == "dd" else 3)).astype(np.int64)
        if np.any(fields[derived_name] != expected):
            raise ScoringLineError(
                f"derived field {derived_name} is inconsistent with box draws",
                code="derived_field_mismatch")
    for name, (stat, threshold) in model_module.BONUSES.items():
        if name not in fields:
            continue
        base = fields.get(stat)
        if stat == "reb":
            base = rebound
        if base is None:
            raise ScoringLineError(
                f"{name} identity requires {stat}",
                code="derived_field_dependency_missing")
        expected = (base >= threshold).astype(np.int64)
        if np.any(fields[name] != expected):
            raise ScoringLineError(
                f"derived bonus field {name} is inconsistent with box draws",
                code="derived_field_mismatch")
    return {
        "drawCount": int(n),
        "fields": {key: arr.astype(np.int64) for key, arr in fields.items()},
        "canonicalFields": sorted(fields),
    }


# ---------------------------------------------------------------------------
# Exposure validation aligned with assignment A05
def validate_exposure_arrays(game_minutes, regulation_minutes,
                             overtime_minutes, *, period_profiles=None,
                             tolerance=1e-6,
                             profile_tolerance=1e-6,
                             max_game_minutes=MAX_WHOLE_GAME_FALLBACK_MINUTES,
                             max_regulation_minutes=REGULATION_MAX_MINUTES,
                             max_period_minutes=PERIOD_MAX_MINUTES,
                             allow_zero_regulation=False):
    """Validate aligned exposure arrays and optional five-period profiles.

    Implements the A05 invariants: positive regulation minutes bounded by 48,
    nonnegative overtime, total equal to regulation + overtime within
    ``tolerance`` and bounded by the documented 60-minute whole-game cap,
    each regulation quarter in [0, 12], and optional period profiles whose
    quarter sum reconciles with regulation and overtime cell with overtime.
    Observed multiple-overtime exposure is preserved as one nonnegative
    overtime cell/profile value.  ``allow_zero_regulation`` explicitly permits
    an overtime-only appearance (zero regulation exposure) while keeping the
    positive total-game and quarter/overtime profile bounds (C18 donor
    validation).
    """
    game = validate_minutes_array(
        game_minutes, label="gameMinutes", allow_zero=False,
        max_value=max_game_minutes)
    regulation = validate_minutes_array(
        regulation_minutes, label="regulationMinutes",
        allow_zero=bool(allow_zero_regulation),
        max_value=max_regulation_minutes)
    if len(regulation) != len(game):
        raise ScoringLineError(
            "regulationMinutes must align with gameMinutes",
            code="exposure_length_mismatch")
    overtime = validate_minutes_array(
        overtime_minutes, label="overtimeMinutes", allow_zero=True,
        max_value=max_game_minutes)
    if len(overtime) != len(game):
        raise ScoringLineError(
            "overtimeMinutes must align with gameMinutes",
            code="exposure_length_mismatch")
    if len(game) and np.max(np.abs(game - regulation - overtime)) > tolerance:
        raise ScoringLineError(
            "gameMinutes must equal regulationMinutes + overtimeMinutes",
            code="exposure_identity_failed")
    if np.any(regulation > max_regulation_minutes):
        raise ScoringLineError(
            f"regulationMinutes cannot exceed {max_regulation_minutes}",
            code="regulation_exceeds_cap")
    normalized_profiles = None
    if period_profiles is not None:
        if not isinstance(period_profiles, (list, tuple, np.ndarray)) or \
                len(period_profiles) != len(game):
            raise ScoringLineError(
                "periodProfiles must be aligned with length N",
                code="invalid_period_profile")
        normalized_profiles = []
        for index, profile in enumerate(period_profiles):
            if isinstance(profile, Mapping):
                values = [profile.get(key) for key in PERIOD_PROFILE_KEYS]
                if any(value is None for value in values):
                    raise ScoringLineError(
                        "period profile must contain five aligned period values",
                        code="invalid_period_profile")
            elif isinstance(profile, (list, tuple, np.ndarray)):
                values = list(profile)
            else:
                raise ScoringLineError("invalid period profile",
                                       code="invalid_period_profile")
            if len(values) != 5 or any(value is None for value in values):
                raise ScoringLineError(
                    "period profile must contain five aligned period values",
                    code="invalid_period_profile")
            for value in values:
                if isinstance(value, (bool, np.bool_)) or not _is_real_number(value):
                    raise ScoringLineError(
                        "period profile values must be finite numeric",
                        code="invalid_period_profile")
            arr = np.asarray(values, dtype=float)
            if not np.all(np.isfinite(arr)) or np.any(arr < 0):
                raise ScoringLineError(
                    "period profile values must be finite and nonnegative",
                    code="invalid_period_profile")
            if np.any(arr[:4] > max_period_minutes):
                raise ScoringLineError(
                    f"period profile minutes cannot exceed {max_period_minutes}",
                    code="period_exceeds_cap")
            quarter_sum = float(arr[:4].sum())
            if abs(quarter_sum - float(regulation[index])) > profile_tolerance:
                raise ScoringLineError(
                    "period profile quarter minutes must sum to regulationMinutes",
                    code="period_profile_regulation_mismatch")
            if abs(float(arr[4]) - float(overtime[index])) > profile_tolerance:
                raise ScoringLineError(
                    "period profile overtimeMinutes must equal overtimeMinutes",
                    code="period_profile_overtime_mismatch")
            if abs(quarter_sum + float(arr[4]) -
                   float(game[index])) > profile_tolerance:
                raise ScoringLineError(
                    "period profile minutes must sum to gameMinutes",
                    code="period_profile_total_mismatch")
            normalized_profiles.append([float(value) for value in arr])
    return {
        "drawCount": int(len(game)),
        "gameMinutes": game,
        "regulationMinutes": regulation,
        "overtimeMinutes": overtime,
        "periodProfiles": normalized_profiles,
    }


# ---------------------------------------------------------------------------
# Minute-aware scoring helpers
def requires_minutes(weights):
    """Return True when the active scoring configuration weights ``min``."""
    if not weights:
        return False
    terms, _cents = model_module.scoring_terms(tuple(dict(weights).items()))
    return any(key == "min" for key, _ in terms)


def scoring_line_for_minutes(counts, minutes, *, require_positive=False,
                             missing_ok=False):
    """Attach validated fractional minutes to canonical counts for scoring."""
    canonical = validate_scoring_line(counts, require_complete=True)
    if minutes is None:
        if missing_ok:
            return None
        raise ScoringLineError(
            "missing minutes for a scoring configuration requiring minutes",
            code="missing_minutes")
    value = validate_minutes_value(minutes, allow_zero=not require_positive)
    line = dict(canonical)
    line["min"] = float(value)
    return line


def score_scoring_line(line, weights, *, minutes=None, context="scoring line"):
    """Score one validated canonical line, pairing minutes when required."""
    canonical = validate_scoring_line(line, require_complete=True, context=context)
    needs_minutes = requires_minutes(weights)
    if needs_minutes:
        if minutes is None:
            raise ScoringLineError(
                "missing minutes for a scoring configuration requiring minutes",
                code="missing_minutes")
        minutes_value = validate_minutes_value(minutes, allow_zero=True)
        canonical = scoring_line_for_minutes(canonical, minutes_value)
    elif minutes is not None:
        # Validate supplied exposure even when the active rule ignores it.
        validate_minutes_value(minutes, allow_zero=True)
    return float(model_module.score(canonical, weights))


def score_box_arrays(box_fields, weights, *, minutes=None, context="box draws"):
    """Score complete coherent box-score arrays with aligned fractional minutes.

    For non-minute integer-cent rules this preserves the vectorized exact
    fast-path (matching ``model.score`` under primary/alternate leagues).  For
    minute-weighted or non-cent rules it scores each draw with
    ``model.score`` and the draw's own float minutes, preserving Decimal
    half-up precision and per-draw alignment.  Mixed/misaligned minutes are
    rejected; means or rounded integers are never substituted.
    """
    resolved = resolve_box_arrays(box_fields, context=context)
    fields = resolved["fields"]
    n = resolved["drawCount"]
    needs_minutes = requires_minutes(weights)
    minute_array = None
    if minutes is not None:
        minute_array = validate_minutes_array(
            minutes, label="minutesDraws", length=n, allow_zero=True)
    if needs_minutes and minute_array is None:
        raise ScoringLineError(
            "missing aligned minutes for minute-weighted scoring configuration",
            code="missing_minutes")
    terms, cents = model_module.scoring_terms(tuple(dict(weights).items()))
    if not needs_minutes and cents:
        values = {field: np.asarray(fields[field], dtype=np.int64)
                  for field in COUNT_FIELDS}
        reb = values["oreb"] + values["dreb"]
        derived = {
            "reb": reb,
            "fgmi": values["fga"] - values["fgm"],
            "ftmi": values["fta"] - values["ftm"],
            "tpm": values["fg3m"],
            "tpa": values["fg3a"],
            "to": values["tov"],
            "trb": reb,
        }
        doubles = sum((values[field] >= 10).astype(np.int64)
                      for field in ("pts", "ast", "stl", "blk")) + \
            (reb >= 10).astype(np.int64)
        derived["dd"] = (doubles >= 2).astype(np.int64)
        derived["td"] = (doubles >= 3).astype(np.int64)
        for key, (stat, threshold) in model_module.BONUSES.items():
            base = derived["reb"] if stat == "reb" else values[stat]
            derived[key] = (base >= threshold).astype(np.int64)
        total = np.zeros(n, dtype=np.int64)
        for key, weight in terms:
            if key in values:
                values_array = values[key]
            else:
                values_array = derived.get(key)
            if values_array is not None:
                total += np.int64(weight) * values_array.astype(np.int64)
        return total.astype(np.float64) / 100.0
    lines = []
    for index in range(n):
        line = {field: int(fields[field][index]) for field in COUNT_FIELDS}
        if minute_array is not None:
            line["min"] = float(minute_array[index])
        lines.append(line)
    return np.asarray([float(model_module.score(line, weights)) for line in lines],
                      dtype=float)


__all__ = [
    "MIN_POSITIVE_MINUTES", "REGULATION_MAX_MINUTES", "PERIOD_MAX_MINUTES",
    "MAX_WHOLE_GAME_FALLBACK_MINUTES", "RECONCILIATION_TOLERANCE_MINUTES",
    "COUNT_FIELDS", "ALIASES", "DERIVED_FIELDS", "PERIOD_PROFILE_KEYS",
    "ScoringLineError", "validate_minutes_value", "validate_minutes_array",
    "validate_scoring_line", "resolve_box_arrays", "validate_exposure_arrays",
    "requires_minutes", "scoring_line_for_minutes", "score_scoring_line",
    "score_box_arrays",
]
