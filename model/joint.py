"""Historical rank-reordering joint simulator candidate.

The structured quarter model produces improved marginal count distributions but
draws points, rebounds, assists, steals and blocks mostly independently. This
module reorders whole marginal blocks from those draws using the rank copula of
recency/role-weighted historical donor games. Every reordered full line remains
valid: shooting blocks stay internally consistent, points are recomputed from
made shots, rebounds are derived from offensive and defensive rebounds, and no
count is negative.

Channel selection is configurable. ``channels`` selects any non-empty subset
of ``pts``, ``reb``, ``ast``, ``stl`` and ``blk``; ``min`` is an optional
seventh channel. Unselected components are left byte-for-byte unchanged in the
candidate draws. The default selects every channel, preserving the original
full-candidate behavior. Channel configuration, donor history and donor weights
are validated before any random draw is consumed.
"""
from __future__ import annotations

import math

import numpy as np

JOINT_VERSION = "joint-rank-reorder-1"
CHANNELS = ("pts", "reb", "ast", "stl", "blk")
MIN_CHANNEL = "min"
REORDER_CHANNELS = (MIN_CHANNEL, *CHANNELS)
SHOOTING_FIELDS = ("fgm", "fga", "fg3m", "fg3a", "ftm", "fta")
COUNT_FIELDS = ("oreb", "dreb", "ast", "stl", "blk")
DONOR_WEIGHTING = "profile weights: recency, team, starter and role/minutes similarity"
DEPENDENCE_SCOPE = "points, rebounds, assists, steals, blocks (plus reordered minutes)"
DEFAULT_ENABLED = False


class JointConfigError(ValueError):
    """Invalid joint channel or configuration selection."""


class JointDonorError(ValueError):
    """Unusable donor history or donor weights for a joint component."""


def _points(line):
    return 2 * (int(line["fgm"]) - int(line["fg3m"])) + 3 * int(line["fg3m"]) + int(line["ftm"])


def validate_line(line):
    """Raise ValueError unless a full box-score line satisfies all constraints."""
    for field in ("min", "fgm", "fga", "fg3m", "fg3a", "ftm", "fta", "oreb", "dreb",
                  "reb", "ast", "stl", "blk", "tov", "pts"):
        if field not in line:
            raise ValueError(f"line missing {field}")
        try:
            value = float(line[field])
        except (TypeError, ValueError, OverflowError):
            raise ValueError(f"invalid {field}") from None
        if not math.isfinite(value):
            raise ValueError(f"non-finite {field}")
        if value < 0:
            raise ValueError(f"negative {field}")
    for field in ("fgm", "fga", "fg3m", "fg3a", "ftm", "fta", "oreb", "dreb",
                  "reb", "ast", "stl", "blk", "tov", "pts"):
        try:
            integer = int(line[field])
        except (TypeError, ValueError, OverflowError):
            raise ValueError(f"invalid integer count {field}") from None
        if integer != float(line[field]):
            raise ValueError(f"non-integer count {field}")
    if int(line["fgm"]) > int(line["fga"]):
        raise ValueError("made field goals exceed attempts")
    if int(line["fg3m"]) > int(line["fg3a"]):
        raise ValueError("made threes exceed attempts")
    if int(line["fg3m"]) > int(line["fgm"]):
        raise ValueError("made threes exceed made field goals")
    if int(line["ftm"]) > int(line["fta"]):
        raise ValueError("made free throws exceed attempts")
    if int(line["pts"]) != _points(line):
        raise ValueError("points do not reconcile to shooting counts")
    if int(line["reb"]) != int(line["oreb"]) + int(line["dreb"]):
        raise ValueError("rebounds do not reconcile to offensive and defensive rebounds")
    return True


def normalize_channels(channels=REORDER_CHANNELS, *, reorder_minutes=None):
    """Validate a channel selection and return canonical channel names.

    ``channels`` must be a non-empty, duplicate-free sequence of supported
    names. ``min`` may be included directly or controlled explicitly with
    ``reorder_minutes``; the explicit flag adds or removes minutes from the
    selection. Validation happens before any rank allocation or RNG draw.
    """
    if isinstance(channels, (str, bytes)):
        raise JointConfigError(
            "joint channels must be a sequence of channel names, not a string")
    try:
        requested = list(channels)
    except TypeError:
        raise JointConfigError(
            "joint channels must be an iterable of channel names") from None
    if not requested:
        raise JointConfigError("joint channels must not be empty")
    seen = set()
    duplicates = []
    unsupported = []
    for name in requested:
        if not isinstance(name, str):
            raise JointConfigError(f"invalid joint channel: {name!r}")
        if name in seen:
            duplicates.append(name)
            continue
        seen.add(name)
        if name not in REORDER_CHANNELS:
            unsupported.append(name)
    if duplicates:
        raise JointConfigError("duplicate joint channels: "
                               + ", ".join(sorted(set(duplicates))))
    if unsupported:
        raise JointConfigError("unsupported joint channels: "
                               + ", ".join(sorted(set(unsupported))))
    if reorder_minutes is not None:
        if not isinstance(reorder_minutes, bool):
            raise JointConfigError("joint reorderMinutes must be a boolean")
        if reorder_minutes:
            seen.add(MIN_CHANNEL)
        else:
            seen.discard(MIN_CHANNEL)
    if not seen:
        raise JointConfigError("joint channels must select at least one channel")
    return tuple(name for name in REORDER_CHANNELS if name in seen)


def _donor_number(value, field, *, integer):
    if value is None or isinstance(value, (bool, np.bool_)):
        raise JointDonorError(f"donor history has invalid {field}")
    try:
        number = float(value)
    except (TypeError, ValueError, OverflowError):
        raise JointDonorError(f"donor history has invalid {field}") from None
    if not math.isfinite(number) or number < 0:
        raise JointDonorError(f"donor history has invalid {field}")
    if integer and int(number) != number:
        raise JointDonorError(f"donor history has non-integer {field}")
    return number


def _donor_value(row, field):
    if not isinstance(row, dict):
        raise JointDonorError("donor rows must be mappings")
    if field == "pts":
        if row.get("pts") is not None:
            return _donor_number(row["pts"], "pts", integer=True)
        if all(row.get(name) is not None for name in ("fgm", "fg3m", "ftm")):
            fgm = _donor_number(row["fgm"], "fgm", integer=True)
            fg3m = _donor_number(row["fg3m"], "fg3m", integer=True)
            ftm = _donor_number(row["ftm"], "ftm", integer=True)
            return 2 * (fgm - fg3m) + 3 * fg3m + ftm
        raise JointDonorError("donor history missing pts")
    if field == "reb":
        if row.get("oreb") is not None and row.get("dreb") is not None:
            return (_donor_number(row["oreb"], "oreb", integer=True)
                    + _donor_number(row["dreb"], "dreb", integer=True))
        if row.get("reb") is not None:
            return _donor_number(row["reb"], "reb", integer=True)
        raise JointDonorError("donor history missing rebounds")
    if field not in row or row[field] is None:
        raise JointDonorError(f"donor history missing {field}")
    return _donor_number(row[field], field, integer=field != MIN_CHANNEL)


def _prepare_profile(profile, channels):
    if not isinstance(profile, dict):
        raise JointDonorError("joint rank reordering needs donor rows and weights")
    rows = profile.get("rows")
    weights = profile.get("weights")
    if rows is None or weights is None:
        raise JointDonorError("joint rank reordering needs donor rows and weights")
    if isinstance(rows, (str, bytes)):
        raise JointDonorError("donor rows must be a sequence of mappings")
    try:
        rows = list(rows)
    except TypeError:
        raise JointDonorError("donor rows must be a sequence of mappings") from None
    if not rows:
        raise JointDonorError("joint rank reordering needs at least one donor row")
    try:
        weights = np.asarray(weights, dtype=float)
    except (TypeError, ValueError, OverflowError):
        raise JointDonorError("invalid donor weights") from None
    if weights.ndim != 1 or len(weights) != len(rows):
        raise JointDonorError("invalid donor weights")
    if not np.all(np.isfinite(weights)) or np.any(weights < 0):
        raise JointDonorError("invalid donor weights")
    maximum = float(weights.max())
    if maximum <= 0:
        raise JointDonorError("invalid donor weights")
    weights = weights / maximum
    total = float(weights.sum())
    if not math.isfinite(total) or total <= 0:
        raise JointDonorError("invalid donor weights")
    weights = weights / total
    for row in rows:
        for name in channels:
            _donor_value(row, name)
    return rows, weights


def validate_donor_profile(profile, channels=REORDER_CHANNELS):
    """Validate donor rows and weights for the selected channels before sampling."""
    effective = normalize_channels(channels)
    _prepare_profile(profile, effective)
    return True


def _donor_values(rows, indices, channels):
    """Extract donor channel arrays for the sampled historical games."""
    selected = [rows[int(i)] for i in indices]
    values = {}
    for name in channels:
        values[name] = np.asarray([_donor_value(row, name) for row in selected], dtype=float)
    return values


def _ranks(values, tie_break):
    # Primary key is the donor statistic; random tie-breaking prevents an
    # artificial ordering among equal discrete counts.
    order = np.lexsort((tie_break, np.asarray(values, dtype=float)))
    ranks = np.empty(len(order), dtype=int)
    ranks[order] = np.arange(len(order))
    return ranks


def rank_reorder_lines(lines, profile, rng=None, seed=None, channels=REORDER_CHANNELS,
                       reorder_minutes=None):
    """Reorder selected marginal stat blocks to match donor rank dependence.

    ``lines`` must be simulated full lines with valid marginals (for example
    from ``model.structured_lines``). Channel selection is validated before
    donor validation and before any RNG draw. Only selected channels are
    reordered; unselected components are left unchanged per draw. For each
    selected channel the marginal multiset is kept exactly: the whole shooting
    block is permuted by donor points rank, the (oreb, dreb) pair by donor
    rebound rank, and each selected scalar count or minute by its donor rank.
    ``min`` is optional and may be selected in ``channels`` or added/removed
    with ``reorder_minutes``. When selected, minutes are a separate block
    permuted by donor minutes rank alongside the selected stat blocks; when
    absent, each draw keeps its original minutes and the RNG/order sequence for
    the stats depends only on the stat channels.
    """
    effective = normalize_channels(channels, reorder_minutes=reorder_minutes)
    if not lines:
        return []
    rows, weights = _prepare_profile(profile, effective)
    output = [dict(line) for line in lines]
    for line in output:
        if "reb" not in line:
            if "oreb" not in line or "dreb" not in line:
                raise ValueError("line missing oreb or dreb")
            line["reb"] = int(line["oreb"]) + int(line["dreb"])
        validate_line(line)
    if rng is None:
        rng = np.random.default_rng(seed)
    n = len(output)
    indices = rng.choice(len(rows), size=n, p=weights)
    donor = _donor_values(rows, indices, effective)

    # Draw order in the output is itself a donor rank pattern. We assign each
    # selected channel independently to the same output draw indices using that
    # donor's rank in the channel. This restores the donor rank copula without
    # touching within-line shooting/rebound validity or unselected components.
    orders = {}
    for name in REORDER_CHANNELS:
        if name in effective:
            orders[name] = _ranks(donor[name], rng.random(n))

    # Shooting block: sort baseline draws by points, then place sorted shooting
    # blocks at donor points rank positions. Recompute points afterwards.
    if "pts" in orders:
        shooting = [tuple(int(line[f]) for f in SHOOTING_FIELDS) for line in output]
        shooting_keys = np.asarray([_points(dict(zip(SHOOTING_FIELDS, block)))
                                    for block in shooting], dtype=float)
        baseline_order = np.lexsort((rng.random(n), shooting_keys))
        sorted_shooting = [shooting[i] for i in baseline_order]
        rank_order = np.argsort(orders["pts"])
        for rank, destination in enumerate(rank_order):
            line = output[destination]
            for field, value in zip(SHOOTING_FIELDS, sorted_shooting[rank]):
                line[field] = value
            line["pts"] = int(_points(line))

    # Rebound pair: preserves oreb, dreb and their sum reb marginals. When
    # rebounds are omitted the original pair and total stay untouched.
    if "reb" in orders:
        rebounds = [(int(line["oreb"]), int(line["dreb"])) for line in output]
        rebound_keys = np.asarray([pair[0] + pair[1] for pair in rebounds], dtype=float)
        baseline_order = np.lexsort((rng.random(n), rebound_keys))
        sorted_rebounds = [rebounds[i] for i in baseline_order]
        for rank, destination in enumerate(np.argsort(orders["reb"])):
            output[destination]["oreb"], output[destination]["dreb"] = sorted_rebounds[rank]
            output[destination]["reb"] = sorted_rebounds[rank][0] + sorted_rebounds[rank][1]

    for name in ("ast", "stl", "blk"):
        if name not in orders:
            continue
        blocks = [(int(line[name]),) for line in output]
        keys = np.asarray([block[0] for block in blocks], dtype=float)
        baseline_order = np.lexsort((rng.random(n), keys))
        sorted_blocks = [blocks[i] for i in baseline_order]
        for rank, destination in enumerate(np.argsort(orders[name])):
            output[destination][name] = sorted_blocks[rank][0]

    if "min" in orders:
        blocks = [(float(line["min"]),) for line in output]
        keys = np.asarray([block[0] for block in blocks], dtype=float)
        baseline_order = np.lexsort((rng.random(n), keys))
        sorted_blocks = [blocks[i] for i in baseline_order]
        for rank, destination in enumerate(np.argsort(orders["min"])):
            output[destination]["min"] = sorted_blocks[rank][0]

    for line in output:
        validate_line(line)
    return output


def _blend_weight(weight):
    try:
        value = float(weight)
    except (TypeError, ValueError, OverflowError):
        raise ValueError("blend weight must be between 0 and 1") from None
    if not math.isfinite(value) or not 0.0 <= value <= 1.0:
        raise ValueError("blend weight must be between 0 and 1")
    return value


def blend_count(n, weight):
    """Return the whole-draw joint count selected by a deterministic mixture."""
    weight = _blend_weight(weight)
    if n <= 0 or weight <= 0:
        return 0
    if weight >= 1:
        return int(n)
    return max(0, min(int(n), int(round(n * weight))))


def blend_lines(current_lines, joint_lines, weight, seed=0):
    """Draw a coherent mixture: each draw comes wholly from one component."""
    weight = _blend_weight(weight)
    if current_lines and joint_lines and len(current_lines) != len(joint_lines):
        raise ValueError("current and joint lines must have the same length")
    if not current_lines or not joint_lines:
        return list(joint_lines if weight >= 1.0 else current_lines)
    n = len(current_lines)
    k = blend_count(n, weight)
    if k <= 0:
        return list(current_lines)
    if k >= n:
        return list(joint_lines)
    rng = np.random.default_rng(seed)
    which = np.zeros(n, dtype=bool)
    which[rng.choice(n, size=k, replace=False)] = True
    # Keep draw order deterministic and aligned to the original draw indices.
    current = list(current_lines)
    joint = list(joint_lines)
    return [joint[i] if which[i] else current[i] for i in range(n)]


def metadata(applied=False, mode=None, blend_weight=None, count_stats=(), reason=None, *,
             channels=None, minutes_reordered=None, mixture_share=None,
             requested_mode=None, configured_blend_weight=None):
    result = {
        "version": JOINT_VERSION,
        "available": True,
        "defaultEnabled": DEFAULT_ENABLED,
        "appliedToProjection": bool(applied),
        "mode": mode,
        "blendWeight": blend_weight,
        "channels": list(CHANNELS),
        "dependenceScope": DEPENDENCE_SCOPE,
        "countStats": list(count_stats),
        "donorWeighting": DONOR_WEIGHTING,
        "applicationScope": ("fantasy-score draws and derived stat quantiles"
                             if applied else "candidate only; default forecast unchanged"),
        "reason": reason,
    }
    if channels is not None:
        result["channels"] = list(channels)
    if minutes_reordered is not None:
        result["minutesReordered"] = bool(minutes_reordered)
    if mixture_share is not None:
        result["mixtureShare"] = round(float(mixture_share), 4)
    if requested_mode is not None:
        result["requestedMode"] = requested_mode
    if configured_blend_weight is not None:
        result["configuredBlendWeight"] = round(float(configured_blend_weight), 4)
    return result
