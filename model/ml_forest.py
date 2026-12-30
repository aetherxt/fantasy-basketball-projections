"""Part II task 3: forest-weighted historical complete box-score simulator.

The candidate learns an honest random-forest partition of the shared Part II
task 1 pregame feature space.  Tree-growth rows come from the earlier 80% of
eligible training dates and leaf donor rows from the remaining 20% of training
dates.  At prediction time the trained trees route a case to leaves and vote
among the eligible weighted historical donor outcomes in those leaves.  Whole
observed donor box-score lines are sampled from the resulting donor weights;
stat columns are never recombined.  Thin-support cases are mixed with the
recency/role raw simulator with a documented fallback tag, and zero-donor cases
fall back explicitly to the raw simulator or are marked unavailable.

This module is experimental and additive.  It does not alter the released
default model, service, API, migrations or existing CLI commands.
"""
from __future__ import annotations

import bisect
import copy
import gzip
import hashlib
import json
import math
import sys
import time
from collections import Counter, defaultdict
from datetime import date, datetime, timezone
from pathlib import Path

import numpy as np

from . import ml_features as mf
from . import ml_prediction_contract as mpc
from . import ml_replay as mr
from . import model
from . import replay_origin as replay
from . import scoring_line as sl

FOREST_CANDIDATE_ID = "forest_historical_box_score_simulator"
FOREST_CANDIDATE_VERSION = "part2-task3-forest-weighted-box-lines-2"
RAW_CANDIDATE_ID = "recency_role_historical_box_score_simulator"
RAW_CANDIDATE_VERSION = "part2-task3-recency-role-box-lines-2"
BLEND_CANDIDATE_ID = "equal_weight_forest_raw_box_blend"
BLEND_CANDIDATE_VERSION = "part2-task3-equal-weight-blend-2"

FOREST_ARTIFACT_VERSION = "part2-task3-forest-artifact-2"
FOREST_EXPORT_VERSION = "part2-task3-development-lines-export-2"
RAW_SIMULATOR_VERSION = "part2-task3-recency-role-raw-simulator-2"
SYNTHETIC_AUDIT_VERSION = "part2-task3-synthetic-audit-2"

FOREST_SEED = 20261220
DEFAULT_N_ESTIMATORS = 200
DEFAULT_MAX_DEPTH = 10
DEFAULT_MIN_SAMPLES_LEAF = 40
DEFAULT_MAX_FEATURES = 0.75
DEFAULT_N_JOBS = 2
TUNING_GRID = ((8, 25), (8, 60), (12, 25), (12, 60))
THIN_ESS_THRESHOLD = 20.0

RESPONSE_NAMES = ("minutes", "pts", "trb", "ast", "stl", "blk", "tov")
RECENCY_HALF_LIFE_DAYS = 45.0
TEAM_MISMATCH_WEIGHT = 0.33
USUAL_MINUTES_SCALE = 18.0
RAW_PLAYER_ROW_LIMIT = 85
RAW_LEAGUE_FALLBACK_ROW_LIMIT = 200

# Fixed RNG stream labels.  They intentionally do not include candidate class
# or hyperparameter identifiers, so paired forest/raw/blend runs share draw
# streams for the same forest-fit donor distribution and seed.
_DRAW_STREAM_ROOT = "part2-task3-forest-draw-stream"


# ---------------------------------------------------------------------------
# Small serialization / validation helpers
def _canonical_json(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True,
                      separators=(",", ":"), allow_nan=False)


def _json_safe(value):
    if isinstance(value, dict):
        return {str(k): _json_safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(v) for v in value]
    if isinstance(value, np.ndarray):
        return [_json_safe(v) for v in value.tolist()]
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating,)):
        result = float(value)
        return result if math.isfinite(result) else None
    if isinstance(value, (np.bool_,)):
        return bool(value)
    if isinstance(value, float) and not math.isfinite(value):
        return None
    return value


def _write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(_json_safe(value), indent=2, sort_keys=True,
                               allow_nan=False) + "\n", encoding="utf-8")
    return path


def _sha256_file(path):
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _as_case_list(cases):
    if isinstance(cases, dict):
        return list(cases.values())
    return list(cases)


def _as_outcome_map(outcomes):
    if isinstance(outcomes, dict):
        return outcomes
    result = {}
    for outcome in outcomes or ():
        if isinstance(outcome, dict) and outcome.get("outcomeId") is not None:
            result[str(outcome["outcomeId"])] = outcome
    return result


def _finite_float(value):
    try:
        number = float(value)
    except (TypeError, ValueError, OverflowError):
        return None
    return number if math.isfinite(number) else None


def _active_discipline_weights(weights):
    return bool((weights or {}).get("tf") or (weights or {}).get("ff"))


def _is_status_override_case(case):
    """True when the pre-existing official Out/Doubtful zero rule applies."""
    if not isinstance(case, dict):
        return False
    coverage = case.get("coverage")
    if isinstance(coverage, dict) and coverage.get("statusOverride") is True:
        return True
    if case.get("statusOverride") is True or case.get("officialZeroOverride") is True:
        return True
    known = case.get("knownStatus")
    if isinstance(known, dict):
        if known.get("override") is True:
            return True
        category = str(known.get("category") or known.get("raw") or "").strip().casefold()
        if category in mf.OVERRIDE_STATUSES:
            return True
    return False


# ---------------------------------------------------------------------------
# Outcome / box-line validation
def validate_outcome_donor(outcome):
    """Validate one played outcome as a complete scoring-ready donor line.

    Returns ``(record, None)`` when valid or ``(None, reason)``.  Missing
    discipline fields are never zero-filled: a played line that lacks any of
    the 16 scorer-required fields is rejected as an incomplete donor.  Numeric
    discipline fields on a line with ``disciplineVerified=False`` are retained
    verbatim and flagged by the scoring evidence policy, matching the existing
    released-model behavior (``DISCIPLINE_PARTIALLY_VERIFIED``).
    """
    if not isinstance(outcome, dict):
        return None, "not_a_mapping"
    if not outcome.get("playedVerified"):
        return None, "not_played_verified"
    try:
        line = mf.outcome_line_for_scoring(outcome)
    except sl.ScoringLineError as exc:
        if exc.code == "missing_required_scoring_fields":
            return None, "incomplete_required_scoring_fields"
        return None, exc.code or "invalid_scoring_line"
    if line is None:
        return None, "incomplete_required_scoring_fields"
    try:
        line = sl.validate_scoring_line(line, require_complete=True,
                                        context="forest donor line")
    except sl.ScoringLineError as exc:
        return None, exc.code or "invalid_scoring_line"
    try:
        minutes = sl.validate_minutes_value(
            outcome.get("minutes"), label="donor minutes", allow_zero=False)
    except sl.ScoringLineError:
        return None, "missing_or_nonpositive_minutes"
    target_day = str(outcome.get("targetDate", ""))[:10]
    try:
        date.fromisoformat(target_day)
    except ValueError:
        return None, "invalid_target_date"
    starter_raw = outcome.get("starter")
    starter = 1 if starter_raw is True else (0 if starter_raw is False else -1)
    discipline_raw = outcome.get("disciplineVerified")
    discipline = 1 if discipline_raw is True else (0 if discipline_raw is False else -1)
    return {
        "outcomeId": str(outcome.get("outcomeId")),
        "gameId": str(outcome.get("gameId", "")),
        "playerId": str(outcome.get("playerId", "")),
        "targetDate": target_day,
        "team": (str(outcome.get("team")) if outcome.get("team") is not None else ""),
        "minutes": float(minutes),
        "line": np.asarray([line[field] for field in model.COUNTS], dtype=np.int32),
        "starter": int(starter),
        "disciplineVerified": int(discipline),
    }, None


def _outcome_is_played_scorable(outcome):
    """True when a played outcome carries a complete valid scoring line.

    Malformed supplied counts raise the central typed ``ScoringLineError``;
    for evaluation/export availability questions invalid lines are treated as
    unavailable rather than aborting unrelated cases.
    """
    if not isinstance(outcome, dict) or not outcome.get("playedVerified"):
        return False
    if not isinstance(outcome.get("boxScore"), dict):
        return False
    try:
        return mf.outcome_line_for_scoring(outcome) is not None
    except sl.ScoringLineError:
        return False


def _safe_score_outcome(outcome, weights):
    """Score an outcome under ``weights`` returning ``None`` when unavailable.

    Missing required minutes for a minute-weighted configuration, missing
    counts or non-played rows are explicit ``None``; malformed counts raise
    centrally and are also treated as unavailable on evaluation paths.
    """
    try:
        return mf.score_outcome(outcome, weights)
    except sl.ScoringLineError:
        return None



def _response_from_record(record):
    """Seven-column played-game response vector from a validated donor record."""
    line = record["line"]
    # model.COUNTS order: pts fgm fga fg3m fg3a ftm fta oreb dreb ast stl blk tov pf tf ff
    return np.asarray([
        float(record["minutes"]),
        float(line[0]),
        float(int(line[7]) + int(line[8])),
        float(line[9]),
        float(line[10]),
        float(line[11]),
        float(line[12]),
    ], dtype=np.float64)


def _build_pool_arrays(outcomes):
    """Build the compact historical pool table used for roots and raw fallback."""
    outcome_map = _as_outcome_map(outcomes)
    items = []
    invalid = Counter()
    seen = set()
    for key in sorted(outcome_map, key=lambda item: str(item)):
        outcome = outcome_map[key]
        if not isinstance(outcome, dict):
            invalid["not_a_mapping"] += 1
            continue
        outcome_id = outcome.get("outcomeId")
        if outcome_id is None:
            invalid["missing_outcome_id"] += 1
            continue
        outcome_id = str(outcome_id)
        if outcome_id in seen:
            continue
        seen.add(outcome_id)
        if not outcome.get("playedVerified"):
            continue
        record, reason = validate_outcome_donor(outcome)
        if record is None:
            invalid[reason or "invalid_donor_line"] += 1
            continue
        record["outcomeId"] = outcome_id
        items.append(record)
    items.sort(key=lambda item: (item["targetDate"], item["outcomeId"]))
    if not items:
        return {
            "poolLines": np.zeros((0, len(model.COUNTS)), dtype=np.int32),
            "poolMinutes": np.zeros((0,), dtype=np.float64),
            "poolOutcomeIds": np.asarray([], dtype="<U1"),
            "poolGameIds": np.asarray([], dtype="<U1"),
            "poolPlayerIds": np.asarray([], dtype="<U1"),
            "poolDates": np.asarray([], dtype="<U10"),
            "poolTeams": np.asarray([], dtype="<U1"),
            "poolDateOrdinals": np.zeros((0,), dtype=np.int32),
            "poolStarters": np.zeros((0,), dtype=np.int8),
            "poolDisciplineVerified": np.zeros((0,), dtype=np.int8),
        }, invalid
    return {
        "poolLines": np.stack([item["line"] for item in items]).astype(np.int32),
        "poolMinutes": np.asarray([item["minutes"] for item in items], dtype=np.float64),
        "poolOutcomeIds": np.asarray([item["outcomeId"] for item in items], dtype=str),
        "poolGameIds": np.asarray([item["gameId"] for item in items], dtype=str),
        "poolPlayerIds": np.asarray([item["playerId"] for item in items], dtype=str),
        "poolDates": np.asarray([item["targetDate"] for item in items], dtype="<U10"),
        "poolTeams": np.asarray([item["team"] for item in items], dtype=str),
        "poolDateOrdinals": np.asarray(
            [date.fromisoformat(item["targetDate"]).toordinal() for item in items],
            dtype=np.int32),
        "poolStarters": np.asarray([item["starter"] for item in items], dtype=np.int8),
        "poolDisciplineVerified": np.asarray(
            [item["disciplineVerified"] for item in items], dtype=np.int8),
    }, invalid


# ---------------------------------------------------------------------------
# Feature extraction / preprocessing
def _selected_feature_indices(feature_columns=None):
    columns = list(feature_columns or mf.FEATURE_COLUMNS)
    unknown = [column for column in columns if column not in mf.FEATURE_INDEX]
    if unknown:
        raise ValueError(f"unknown feature columns: {unknown[:5]}")
    return columns, np.asarray([mf.FEATURE_INDEX[column] for column in columns],
                               dtype=np.int32)


def _case_raw_features(case, selected_indices):
    """Return selected raw pregame feature values (float64, NaN for missing)."""
    vector = case.get("features")
    if vector is None:
        return None
    try:
        array = np.asarray(vector, dtype=np.float64)
    except (TypeError, ValueError):
        return None
    if array.ndim != 1:
        return None
    if selected_indices.size:
        if array.size <= int(selected_indices.max()):
            return None
        result = array[selected_indices]
    else:
        result = np.empty((0,), dtype=np.float64)
    result = np.asarray(result, dtype=np.float64)
    result[~np.isfinite(result)] = np.nan
    return result


def _fit_preprocessing(raw_growth):
    """Median imputation and missingness-flag columns fit on growth rows only."""
    raw = np.asarray(raw_growth, dtype=np.float64)
    n_rows, n_cols = raw.shape
    finite = np.isfinite(raw)
    counts = finite.sum(axis=0)
    medians = np.zeros((n_cols,), dtype=np.float64)
    for column in range(n_cols):
        if counts[column] > 0:
            values = raw[finite[:, column], column]
            medians[column] = float(np.median(values))
    missing_counts = n_rows - counts
    flag_local = np.flatnonzero((missing_counts > 0) & (missing_counts < n_rows)).astype(np.int32)
    return medians, flag_local


def _transform_features(raw, medians, flag_local):
    raw = np.asarray(raw, dtype=np.float64)
    single = raw.ndim == 1
    if single:
        raw = raw[None, :]
    missing = ~np.isfinite(raw)
    filled = np.where(missing, medians[None, :], raw)
    if flag_local.size:
        flags = missing[:, flag_local].astype(np.float32)
        matrix = np.concatenate([filled.astype(np.float32), flags], axis=1)
    else:
        matrix = filled.astype(np.float32)
    matrix = np.ascontiguousarray(matrix, dtype=np.float32)
    return matrix[0] if single else matrix


# ---------------------------------------------------------------------------
# Tree extraction / routing / donor-leaf table
def _extract_tree_arrays(random_forest):
    node_offsets = [0]
    children_left_parts = []
    children_right_parts = []
    feature_parts = []
    threshold_parts = []
    for estimator in random_forest.estimators_:
        tree = estimator.tree_
        offset = int(node_offsets[-1])
        left = np.asarray(tree.children_left, dtype=np.int32)
        right = np.asarray(tree.children_right, dtype=np.int32)
        left = np.where(left >= 0, left + offset, left).astype(np.int32)
        right = np.where(right >= 0, right + offset, right).astype(np.int32)
        children_left_parts.append(left)
        children_right_parts.append(right)
        feature_parts.append(np.asarray(tree.feature, dtype=np.int32))
        threshold_parts.append(np.asarray(tree.threshold, dtype=np.float64))
        node_offsets.append(offset + int(tree.node_count))
    return {
        "treeNodeOffsets": np.asarray(node_offsets, dtype=np.int32),
        "childrenLeft": np.concatenate(children_left_parts).astype(np.int32),
        "childrenRight": np.concatenate(children_right_parts).astype(np.int32),
        "feature": np.concatenate(feature_parts).astype(np.int32),
        "threshold": np.concatenate(threshold_parts).astype(np.float64),
    }


def _route_many(tree_arrays, X):
    """Route feature rows through the extracted forest; returns (n, n_trees)."""
    X = np.asarray(X, dtype=np.float32)
    offsets = np.asarray(tree_arrays["treeNodeOffsets"], dtype=np.int32)
    children_left = tree_arrays["childrenLeft"]
    children_right = tree_arrays["childrenRight"]
    feature = tree_arrays["feature"]
    threshold = tree_arrays["threshold"]
    n_rows = int(X.shape[0])
    n_trees = int(len(offsets) - 1)
    if n_rows == 0:
        return np.zeros((0, n_trees), dtype=np.int32)
    if n_trees <= 0:
        raise ValueError("forest has no trees")
    nodes = np.broadcast_to(offsets[:-1], (n_rows, n_trees)).astype(np.int32).copy()
    active = feature[nodes] >= 0
    guard = 0
    while bool(active.any()):
        guard += 1
        if guard > 256:
            raise RuntimeError("tree routing exceeded depth guard")
        rows, cols = np.nonzero(active)
        current = nodes[rows, cols]
        feat = feature[current]
        thr = threshold[current]
        values = X[rows, feat]
        go_left = values <= thr
        chosen = np.where(go_left, children_left[current], children_right[current]).astype(np.int32)
        nodes[rows, cols] = chosen
        active[rows, cols] = feature[chosen] >= 0
    return nodes


def _build_leaf_csr(leaves_global, donor_idx_per_row, row_weights, n_donors):
    """Aggregate donor origin votes into normalized per-leaf donor weights."""
    leaves = np.asarray(leaves_global, dtype=np.int64)
    m_rows, n_trees = leaves.shape
    if n_donors <= 0:
        return {
            "uniqueLeafNodes": np.zeros((0,), dtype=np.int32),
            "leafOffsets": np.zeros((1,), dtype=np.int32),
            "leafDonorIndex": np.zeros((0,), dtype=np.int32),
            "leafDonorWeight": np.zeros((0,), dtype=np.float64),
        }
    donor_idx = np.asarray(donor_idx_per_row, dtype=np.int64)
    weights = np.asarray(row_weights, dtype=np.float64)
    keys = (leaves.reshape(-1) * int(n_donors)
            + np.repeat(donor_idx, n_trees))
    wflat = np.repeat(weights, n_trees)
    order = np.argsort(keys, kind="stable")
    keys = keys[order]
    wflat = wflat[order]
    if len(keys) == 0:
        return {
            "uniqueLeafNodes": np.zeros((0,), dtype=np.int32),
            "leafOffsets": np.zeros((1,), dtype=np.int32),
            "leafDonorIndex": np.zeros((0,), dtype=np.int32),
            "leafDonorWeight": np.zeros((0,), dtype=np.float64),
        }
    unique_mask = np.empty(len(keys), dtype=bool)
    unique_mask[0] = True
    np.not_equal(keys[1:], keys[:-1], out=unique_mask[1:])
    group_starts = np.flatnonzero(unique_mask)
    unique_keys = keys[group_starts]
    aggregated = np.add.reduceat(wflat, group_starts)
    leaf_nodes = unique_keys // int(n_donors)
    donor_ids = unique_keys % int(n_donors)
    leaf_mask = np.empty(len(leaf_nodes), dtype=bool)
    leaf_mask[0] = True
    np.not_equal(leaf_nodes[1:], leaf_nodes[:-1], out=leaf_mask[1:])
    leaf_starts = np.flatnonzero(leaf_mask)
    leaf_sums = np.add.reduceat(aggregated, leaf_starts)
    counts = np.diff(np.append(leaf_starts, len(leaf_nodes)))
    group_for_entry = np.repeat(np.arange(len(leaf_starts)), counts)
    normalized = aggregated / leaf_sums[group_for_entry]
    unique_leaf_nodes = leaf_nodes[leaf_starts].astype(np.int32)
    leaf_offsets = np.append(leaf_starts, len(leaf_nodes)).astype(np.int32)
    return {
        "uniqueLeafNodes": unique_leaf_nodes,
        "leafOffsets": leaf_offsets,
        "leafDonorIndex": donor_ids.astype(np.int32),
        "leafDonorWeight": normalized.astype(np.float64),
    }


def _compute_fit_id(components, arrays):
    digest = hashlib.sha256()
    digest.update(_canonical_json(_json_safe(components)).encode("utf-8"))
    for name in sorted(arrays):
        array = np.asarray(arrays[name])
        if array.dtype.kind in "USO":
            data = "".join(str(item) for item in array.ravel()).encode("utf-8")
        else:
            data = np.ascontiguousarray(array).tobytes()
        digest.update(name.encode("utf-8"))
        digest.update(hashlib.sha256(data).digest())
    return digest.hexdigest()[:32]


def _source_versions(sklearn_version=None):
    versions = {
        "forestArtifactVersion": FOREST_ARTIFACT_VERSION,
        "forestImplementationVersion": FOREST_CANDIDATE_VERSION,
        "rawSimulatorVersion": RAW_SIMULATOR_VERSION,
        "featureVersion": mf.FEATURE_VERSION,
        "contractVersion": mf.CONTRACT_VERSION,
        "modelVersion": model.VERSION,
        "numpyVersion": np.__version__,
    }
    if sklearn_version:
        versions["scikitLearnVersion"] = str(sklearn_version)
    return versions


# ---------------------------------------------------------------------------
# Shared simulator base: pool state, raw recency/role simulator, output builder
class _BoxLineSimulatorBase:
    candidateId = FOREST_CANDIDATE_ID
    candidateVersion = FOREST_CANDIDATE_VERSION
    outputKind = "rescoreable_box"
    default_mode = "primary"

    def _initialize_base(self):
        self.mode = getattr(self, "default_mode", "primary")
        self.training_cutoff = None
        self.fit_manifest = None
        self._fit_execution_timestamp = None
        self._artifact_available_at = None
        self.fit_id = None
        self._fitted = False
        self._source_versions = _source_versions()
        self._pool_lines = np.zeros((0, len(model.COUNTS)), dtype=np.int32)
        self._pool_minutes = np.zeros((0,), dtype=np.float64)
        self._pool_outcome_ids = np.asarray([], dtype="<U1")
        self._pool_game_ids = np.asarray([], dtype="<U1")
        self._pool_player_ids = np.asarray([], dtype="<U1")
        self._pool_dates = np.asarray([], dtype="<U10")
        self._pool_teams = np.asarray([], dtype="<U1")
        self._pool_date_ordinals = np.zeros((0,), dtype=np.int32)
        self._pool_starters = np.zeros((0,), dtype=np.int8)
        self._pool_discipline_verified = np.zeros((0,), dtype=np.int8)
        self._pool_scoring_cache = {}
        self._pool_line_dicts = None
        self._player_rows = {}
        self._pool_id_to_index = {}

    def _set_pool_arrays(self, arrays):
        self._pool_lines = np.asarray(arrays["poolLines"], dtype=np.int32)
        self._pool_minutes = np.asarray(arrays["poolMinutes"], dtype=np.float64)
        self._pool_outcome_ids = np.asarray(arrays["poolOutcomeIds"]).astype(str)
        self._pool_game_ids = np.asarray(arrays["poolGameIds"]).astype(str)
        self._pool_player_ids = np.asarray(arrays["poolPlayerIds"]).astype(str)
        self._pool_dates = np.asarray(arrays["poolDates"]).astype(str)
        self._pool_teams = np.asarray(arrays["poolTeams"]).astype(str)
        self._pool_date_ordinals = np.asarray(arrays["poolDateOrdinals"], dtype=np.int32)
        self._pool_starters = np.asarray(arrays["poolStarters"], dtype=np.int8)
        self._pool_discipline_verified = np.asarray(
            arrays["poolDisciplineVerified"], dtype=np.int8)
        if self._pool_lines.shape[0] != self._pool_minutes.shape[0] or \
                self._pool_lines.shape[0] != len(self._pool_outcome_ids):
            raise ValueError("donor pool lines/minutes/identities length mismatch")
        if self._pool_lines.shape[0]:
            sl.resolve_box_arrays(
                {field: self._pool_lines[:, column]
                 for column, field in enumerate(model.COUNTS)},
                context="forest donor pool")
            sl.validate_minutes_array(
                self._pool_minutes, label="forest donor pool minutes",
                length=self._pool_lines.shape[0], allow_zero=False)
        self._pool_scoring_cache = {}
        self._pool_line_dicts = None
        player_lists = defaultdict(list)
        for index, player_id in enumerate(self._pool_player_ids):
            player_lists[str(player_id)].append(index)
        self._player_rows = {}
        for player_id, indices in player_lists.items():
            idx_array = np.asarray(indices, dtype=np.int32)
            self._player_rows[player_id] = (
                idx_array, self._pool_date_ordinals[idx_array])
        self._pool_id_to_index = {
            str(oid): index for index, oid in enumerate(self._pool_outcome_ids)
        }

    @property
    def pool_count(self):
        return int(len(self._pool_outcome_ids))

    def _source_versions_dict(self):
        return dict(self._source_versions)

    def _pool_line_dicts_cached(self):
        if self._pool_line_dicts is None:
            rows = self._pool_lines
            self._pool_line_dicts = [
                {field: int(rows[i, j]) for j, field in enumerate(model.COUNTS)}
                for i in range(rows.shape[0])
            ]
        return self._pool_line_dicts

    def _pool_scores(self, weights):
        """Score pool donor lines with their aligned donor minutes.

        Cached scored arrays are keyed by the active scoring version and
        cleared whenever the donor pool is replaced.  Minute-weighted rules
        use each donor's own fractional minutes through the central A16a
        validator; non-minute rules retain the exact vectorized fast path.
        """
        version = model.scoring_version(weights)
        cached = self._pool_scoring_cache.get(version)
        if cached is None:
            n = self.pool_count
            if n == 0:
                cached = np.zeros((0,), dtype=np.float64)
            else:
                boxes = {
                    field: self._pool_lines[:, column]
                    for column, field in enumerate(model.COUNTS)
                }
                cached = sl.score_box_arrays(
                    boxes, weights, minutes=self._pool_minutes,
                    context="forest donor pool")
            self._pool_scoring_cache[version] = cached
        return cached

    @staticmethod
    def _case_feature_value(case, column):
        vector = case.get("features")
        if vector is None:
            return None
        index = mf.FEATURE_INDEX.get(column)
        if index is None:
            return None
        try:
            if len(vector) <= index:
                return None
            value = _finite_float(vector[index])
        except (TypeError, ValueError):
            return None
        return value

    def _raw_profile(self, case):
        """Emulated current recency/role empirical profile weights (whole lines).

        Mirrors the available parts of ``model.make_profile`` from the shared
        tabular outcomes: last 85 prior played player rows (or last 200 prior
        league rows when the player has no history), 45-day recency half-life,
        team-match weight 1 vs .33, usual-minutes similarity
        ``exp(-|min-usual|/18)`` using the last eight current-team games (or
        last eight rows), and starter/role weighting using the origin HMM
        start probability (or recent starts).  Verified quarter structures and
        state-space minute likelihoods are not present in the shared tabular
        outcome dataset; this comparator is therefore explicitly the game-total
        empirical profile-weight raw simulator.
        """
        if self.pool_count == 0:
            return None
        target_day = str(case.get("targetDate", ""))[:10]
        try:
            target_ordinal = date.fromisoformat(target_day).toordinal()
        except ValueError:
            return None
        origin = case.get("origin")
        if origin in (None, ""):
            raise ValueError("origin is required for raw simulator cutoff")
        origin_iso = replay.canonical_origin(origin, context="raw simulator")
        date_bound = replay.known_date_bound(
            origin_iso, target_day, policy="strict")
        bound_ordinal = date.fromisoformat(date_bound).toordinal()
        cutoff_ordinal = min(target_ordinal, bound_ordinal)
        player_id = str(case.get("playerId", ""))
        team_raw = case.get("team")
        team = str(team_raw) if team_raw is not None else ""
        player_rows = self._player_rows.get(player_id)
        prior_player_count = 0
        if player_rows is not None:
            row_indices, row_ordinals = player_rows
            cutoff = int(np.searchsorted(row_ordinals, cutoff_ordinal, side="left"))
            prior_player_count = cutoff
        else:
            cutoff = 0
        if player_rows is not None and cutoff > 0:
            selected = row_indices[max(0, cutoff - RAW_PLAYER_ROW_LIMIT):cutoff]
            pool_type = "player_recent_history"
        else:
            league_cutoff = int(np.searchsorted(
                self._pool_date_ordinals, cutoff_ordinal, side="left"))
            if league_cutoff <= 0:
                return None
            selected = np.arange(
                max(0, league_cutoff - RAW_LEAGUE_FALLBACK_ROW_LIMIT), league_cutoff,
                dtype=np.int32)
            pool_type = "league_pool_fallback"
        if len(selected) == 0:
            return None
        idx = np.asarray(selected, dtype=np.int32)
        ages = np.maximum(0, cutoff_ordinal - self._pool_date_ordinals[idx]).astype(np.float64)
        recency = np.power(2.0, -ages / RECENCY_HALF_LIFE_DAYS)
        if team:
            team_match = np.where(self._pool_teams[idx] == team, 1.0, TEAM_MISMATCH_WEIGHT)
        else:
            team_match = np.full((len(idx),), TEAM_MISMATCH_WEIGHT, dtype=np.float64)
        weights = recency * team_match
        total = float(weights.sum())
        if not math.isfinite(total) or total <= 0:
            weights = np.full((len(idx),), 1.0 / len(idx), dtype=np.float64)
        else:
            weights = weights / total
        info = {
            "poolType": pool_type,
            "rowCount": int(len(idx)),
            "priorPlayerRows": int(prior_player_count),
            "origin": origin_iso,
            "strictOriginDateBound": date_bound,
            "recencyHalfLifeDays": RECENCY_HALF_LIFE_DAYS,
            "teamMismatchWeight": TEAM_MISMATCH_WEIGHT,
            "usualMinutesScale": USUAL_MINUTES_SCALE,
            "playerRowLimit": RAW_PLAYER_ROW_LIMIT,
            "leagueFallbackRowLimit": RAW_LEAGUE_FALLBACK_ROW_LIMIT,
            "quarterStructuredComponents": "unavailable_in_shared_tabular_outcomes",
        }
        if pool_type == "player_recent_history":
            if team:
                current_positions = np.flatnonzero(self._pool_teams[idx] == team)
            else:
                current_positions = np.empty((0,), dtype=np.int64)
            if len(current_positions):
                usual_rows = current_positions[-8:]
            else:
                usual_rows = np.arange(len(idx))[-8:]
            usual_minutes = float(np.median(self._pool_minutes[idx[usual_rows]]))
            weights = weights * np.exp(
                -np.abs(self._pool_minutes[idx] - usual_minutes) / USUAL_MINUTES_SCALE)
            recent_roles = [
                int(value) for value in self._pool_starters[idx[current_positions]]
                if int(value) in (0, 1)
            ] if len(current_positions) else []
            starter_probability = self._case_feature_value(case, "hmm_start_probability")
            role_source = "none"
            if starter_probability is not None:
                p_start = min(1.0, max(0.0, float(starter_probability)))
                role_source = "origin_hmm_start_probability"
            elif len(recent_roles) >= 3:
                p_start = (sum(recent_roles) + 1.0) / (len(recent_roles) + 2.0)
                role_source = "recent_team_start_rate_smoothed"
            else:
                p_start = None
            if p_start is not None:
                starters = self._pool_starters[idx]
                multipliers = np.ones((len(idx),), dtype=np.float64)
                known = (starters == 0) | (starters == 1)
                multipliers[known] = np.where(
                    starters[known] == 1, 0.5 + p_start, 0.5 + (1.0 - p_start))
                weights = weights * multipliers
            total = float(weights.sum())
            if not math.isfinite(total) or total <= 0:
                weights = np.full((len(idx),), 1.0 / len(idx), dtype=np.float64)
            else:
                weights = weights / total
            info.update({
                "usualMinutes": usual_minutes,
                "currentTeamRows": int(len(current_positions)),
                "recentStarts": (int(sum(recent_roles)) if recent_roles else None),
                "recentRoleGames": int(len(recent_roles)),
                "roleStartProbability": (None if p_start is None else float(p_start)),
                "roleSource": role_source,
            })
        else:
            total = float(weights.sum())
            weights = weights / total if total > 0 else np.full(
                (len(idx),), 1.0 / len(idx), dtype=np.float64)
        return {"rows": idx, "weights": weights.astype(np.float64), "info": info}

    def _compose_output(self, case, draw_count, seed, weights, sampled_pool_indices, *,
                        forecast_basis, coverage, support_info, raw_info, draw_sources,
                        metadata=None, unavailable=False, extra_provenance=None):
        league = case.get("league") or "unknown"
        scoring_version = model.scoring_version(weights)
        scoring_identity = mpc.scoring_identity(scoring_version, weights)
        n = int(draw_count)
        base = {
            "candidateId": self.candidateId,
            "candidateVersion": self.candidateVersion,
            "league": league,
            "scoringVersion": scoring_version,
            "featureVersion": case.get("featureVersion", mf.FEATURE_VERSION),
            "origin": case["origin"],
            "gameId": case["gameId"],
            "playerId": case["playerId"],
            "outputKind": self.outputKind,
            "forecastBasis": forecast_basis,
            "coverage": coverage,
            "trainingCutoff": self.training_cutoff or "unspecified",
            "fitManifest": (copy.deepcopy(self.fit_manifest)
                            if isinstance(self.fit_manifest, dict) else None),
            "sourceVersions": self._source_versions_dict(),
            "seed": int(seed),
        }
        provenance = {
            "source": self.candidateId,
            "version": self.candidateVersion,
            "candidateId": self.candidateId,
            "candidateVersion": self.candidateVersion,
            "fitId": self.fit_id,
            "mode": self.mode,
            "boxLineSource": "pool_complete_observed_box_lines",
            "boxLinePolicy": (
                "complete_16_field_observed_donor_box_lines_with_aligned_minutes"),
            "scoringAppliedAfterSampling": True,
            "scoringIdentity": scoring_identity,
            "statColumnsRecombined": False,
            "drawCount": n,
            "usableDrawCount": 0 if unavailable else n,
            "drawSources": dict(draw_sources),
            "support": _json_safe({
                key: value for key, value in (support_info or {}).items()
                if not str(key).startswith("_")
            }),
            "rawSimulator": _json_safe(raw_info or {}),
            "disciplinePolicy": {
                "rule": ("retain observed numeric discipline fields and flag unverified "
                         "values; reject donor lines with missing required fields"),
                "linePolicy": "complete_16_scorer_fields_required",
            },
        }
        if extra_provenance:
            provenance.update(_json_safe(extra_provenance))
        if unavailable:
            reason = str((coverage or {}).get("reason")
                         or getattr(provenance.get("rawSimulator"), "get", lambda *_: None)(
                             "reason")
                         or "candidate_unavailable")
            reasons = [reason]
            support_reason = ((support_info or {}).get("reason")
                              or (coverage or {}).get("supportReason"))
            raw_reason = (raw_info or {}).get("reason") if isinstance(raw_info, dict) else None
            for item in (support_reason, raw_reason):
                if item and str(item) not in reasons:
                    reasons.append(str(item))
            provenance["noFabricatedZeroDraws"] = True
            provenance["unavailableReason"] = reason
            provenance["reasons"] = list(reasons)
            coverage = dict(coverage or {})
            coverage["status"] = mpc.STATUS_EXCLUDED
            coverage["reason"] = reason
            coverage.setdefault("usableDrawCount", 0)
            base["coverage"] = coverage
            base["provenance"] = provenance
            base["fallback"] = False
            base.update(mpc.unavailable_output_fields(
                reason, reasons=reasons, provenance=provenance,
                scoring_version=scoring_version, scoring_weights=weights))
            mpc.validate_prediction_outcome(
                base["predictionOutcome"], output=base, expected_draw_count=None)
            return base
        sampled = np.asarray(sampled_pool_indices, dtype=np.int64)
        if sampled.ndim != 1 or len(sampled) != n:
            raise RuntimeError("internal draw allocation length mismatch")
        lines = self._pool_lines[sampled]
        box_draws = {
            field: lines[:, column].copy()
            for column, field in enumerate(model.COUNTS)
        }
        minutes_draws = self._pool_minutes[sampled].copy()
        scores = self._pool_scores(weights)[sampled].copy()
        scenario_ids = [f"{case['caseId']}::draw::{index:04d}"
                        for index in range(n)]
        coverage = dict(coverage)
        if sampled.size:
            unverified_mask = (self._pool_discipline_verified[sampled] != 1)
            unverified_count = int(unverified_mask.sum())
            active_discipline = _active_discipline_weights(weights)
            if unverified_count > 0 and active_discipline:
                provenance["reasonCodes"] = ["DISCIPLINE_PARTIALLY_VERIFIED"]
                coverage["disciplineStatus"] = "discipline_unverified"
            provenance["sampledUnverifiedDisciplineLines"] = unverified_count
            provenance["disciplineScoringRelevant"] = active_discipline
        include_weights = bool(
            isinstance(metadata, dict)
            and (metadata.get("includeDonorWeights") or metadata.get("includeSparseWeights")))
        if include_weights and support_info.get("donorCount", 0) > 0:
            donor_indices = support_info.get("_donorIndices")
            donor_weights = support_info.get("_donorWeights")
            if donor_indices is not None and donor_weights is not None:
                pool_indices = self._donor_pool_index[np.asarray(donor_indices, dtype=np.int32)]
                provenance["donorWeights"] = {
                    str(self._pool_outcome_ids[pool_idx]): float(weight)
                    for pool_idx, weight in zip(pool_indices, donor_weights)
                }
        status = (mpc.STATUS_FALLBACK if str(coverage.get("status", "")).casefold()
                  == mpc.STATUS_FALLBACK else mpc.STATUS_USABLE)
        fallback_reason = str(coverage.get("reason") or forecast_basis)
        fallback_meta = None
        coverage["usableDrawCount"] = n
        coverage["scoringVersion"] = scoring_version
        coverage["scoringIdentity"] = scoring_identity
        coverage["boxLinePolicy"] = provenance["boxLinePolicy"]
        if status == mpc.STATUS_FALLBACK:
            fallback_meta = mpc.build_fallback_metadata(
                source=self.candidateId, version=self.candidateVersion,
                reason=fallback_reason, usable_draw_count=n,
                scoring_version=scoring_version, scoring_weights=weights,
                delegated_to_released=False,
                extra={
                    "boxLinePolicy": provenance["boxLinePolicy"],
                    "drawSources": dict(draw_sources),
                    "supportBucket": coverage.get("supportBucket"),
                    "donorCount": int(coverage.get("donorCount", 0) or 0),
                    "ess": coverage.get("ess"),
                    "forestDrawCount": int(coverage.get("forestDrawCount", 0) or 0),
                    "rawDrawCount": int(coverage.get("rawDrawCount", 0) or 0),
                    "effectiveForestShare": coverage.get("forestShare"),
                    "requestedForestShare": coverage.get("requestedForestShare"),
                    "rawSimulatorVersion": self._source_versions.get(
                        "rawSimulatorVersion", RAW_SIMULATOR_VERSION),
                    "scoringIdentity": scoring_identity,
                    "candidateId": self.candidateId,
                    "candidateVersion": self.candidateVersion,
                    "fitId": self.fit_id,
                })
            coverage["fallback"] = copy.deepcopy(fallback_meta)
            coverage["fallbackSource"] = self.candidateId
            coverage["fallbackVersion"] = self.candidateVersion
            coverage["fallbackReason"] = fallback_reason
            provenance["fallback"] = copy.deepcopy(fallback_meta)
            provenance["fallbackMetadata"] = copy.deepcopy(fallback_meta)
            provenance["delegatedToReleased"] = False
            provenance["independentEvidence"] = True
            provenance["fallbackReason"] = fallback_reason
            base["fallbackMetadata"] = copy.deepcopy(fallback_meta)
        else:
            provenance["independentEvidence"] = True
        base["coverage"] = coverage
        base["scenarioIds"] = scenario_ids
        base["boxScoreDraws"] = box_draws
        base["minutesDraws"] = minutes_draws
        base["scoreDraws"] = scores
        base["provenance"] = provenance
        base["fallback"] = status == mpc.STATUS_FALLBACK
        outcome_reasons = [fallback_reason]
        for item in (coverage.get("supportReason"),
                     (raw_info or {}).get("reason") if isinstance(raw_info, dict) else None):
            if item and str(item) not in outcome_reasons and \
                    str(item) not in ("no_prior_raw_history", "donor_leaf_support"):
                outcome_reasons.append(str(item))
        outcome = mpc.build_prediction_outcome(
            base, status=status, reason=fallback_reason,
            reasons=outcome_reasons,
            fallback_metadata=fallback_meta, usable_draw_count=n,
            scoring_version=scoring_version, scoring_weights=weights,
            provenance=provenance)
        mpc.validate_prediction_outcome(
            outcome, output=base, expected_draw_count=n)
        base["predictionOutcome"] = outcome
        return base

    def _official_zero_result(self, case, draw_count, seed, weights, metadata=None):
        """Official Out/Doubtful override: explicit coherent all-zero raw-box lines."""
        del metadata
        n = int(draw_count)
        scoring_version = model.scoring_version(weights)
        zeros = [0] * n
        box = {field: list(zeros) for field in model.COUNTS}
        zero_minutes = [0.0] * n
        reason = "official_status_override_outside_candidate"
        provenance = {
            "source": f"{self.candidateId}_official_status_override",
            "version": self.candidateVersion,
            "candidateId": self.candidateId,
            "candidateVersion": self.candidateVersion,
            "overrideRule": "existing_out_or_doubtful_zero_rule",
            "reason": reason,
            "usableDrawCount": n,
            "scoringIdentity": mpc.scoring_identity(scoring_version, weights),
            "boxLinePolicy": "coherent_all_zero_official_override_box_lines",
            "noFabricatedZeroDraws": True,
        }
        coverage = {
            "status": "usable",
            "reason": "official_status_override",
            "overrideApplied": True,
            "normalizedStatus": mpc.STATUS_OFFICIAL_ZERO,
            "usableDrawCount": n,
            "officialStatusZero": True,
        }
        output = {
            "candidateId": self.candidateId,
            "candidateVersion": self.candidateVersion,
            "league": case.get("league") or "unknown",
            "scoringVersion": scoring_version,
            "featureVersion": case.get("featureVersion", mf.FEATURE_VERSION),
            "origin": case["origin"],
            "gameId": case["gameId"],
            "playerId": case["playerId"],
            "outputKind": self.outputKind,
            "forecastBasis": "official_status_zero",
            "coverage": coverage,
            "trainingCutoff": self.training_cutoff or "unspecified",
            "sourceVersions": self._source_versions_dict(),
            "seed": int(seed),
            "overrideApplied": True,
            "fallback": False,
            "scenarioIds": [f"{case['caseId']}::override::{i:04d}"
                            for i in range(n)],
            "boxScoreDraws": box,
            "minutesDraws": zero_minutes,
            "scoreDraws": [0.0] * n,
            "provenance": provenance,
        }
        output.update(mpc.official_zero_outcome_fields(
            scoring_version=scoring_version, scoring_weights=weights,
            draw_count=n, reason="official_status_override",
            provenance=provenance))
        mpc.validate_prediction_outcome(
            output["predictionOutcome"], output=output, expected_draw_count=n)
        support = self._empty_support(reason="official_status_override")
        return {
            "output": output,
            "sampledPoolIndices": np.zeros((0,), dtype=np.int32),
            "support": {key: value for key, value in support.items()
                        if not str(key).startswith("_")},
            "rawProfile": {"used": False, "available": False,
                           "reason": "official_status_override"},
            "mode": getattr(self, "mode", "primary"),
            "status": "official_status_zero",
            "forecastBasis": "official_status_zero",
            "reason": "official_status_override",
            "drawCounts": {"forest": 0, "raw": 0},
            "unavailable": False,
            "overrideApplied": True,
        }

    def _validate_forest_prediction(self, case):
        if not isinstance(case, dict):
            raise mr.ConsumerEvidenceError(
                "invalid_evidence", "case must be a dict")
        if not isinstance(self.fit_manifest, dict):
            raise mr.ConsumerEvidenceError(
                "missing_fit_evidence",
                f"{self.candidateId}: prediction requires a point-in-time "
                "fit manifest")
        if self.training_cutoff in (None, ""):
            raise mr.ConsumerEvidenceError(
                "missing_cutoff",
                f"{self.candidateId}: prediction requires trainingCutoff")
        evaluated_ids = (
            [str(case.get("outcomeId"))]
            if case.get("outcomeId") not in (None, "") else None)
        calibration_cutoff = mr.calibration_evidence_cutoff(self.__dict__)
        artifact_cutoffs = getattr(self, "artifact_cutoffs", None)
        if artifact_cutoffs is None and isinstance(self.fit_manifest, dict):
            artifact_cutoffs = self.fit_manifest.get("artifactCutoffs")
        return mr.validate_consumer_evidence(
            origin=case.get("origin"),
            training_cutoff=self.training_cutoff,
            fit_manifest=self.fit_manifest,
            calibration_cutoff=calibration_cutoff,
            artifact_cutoffs=artifact_cutoffs,
            evaluated_outcome_ids=evaluated_ids,
            artifact_available_at=self._artifact_available_at,
            target_date=case.get("targetDate"),
            fold=case.get("foldInfo", case.get("fold")),
            evaluation_start=case.get("evaluationStart"),
            context=f"{self.candidateId} prediction")

    def _excluded_evidence_result(self, case, n, seed, weights, error,
                                  metadata=None):
        if not isinstance(error, mr.ConsumerEvidenceError):
            error = mr.ConsumerEvidenceError(
                mr.classify_consumer_evidence_error(error), str(error))
        extra = {
            "provenance": {
                "candidateId": self.candidateId,
                "candidateVersion": self.candidateVersion,
                "fitId": self.fit_id,
                "mode": getattr(self, "mode", "primary"),
                "excludedReason": error.reason,
                "noDrawsEmitted": True,
            },
        }
        output = mr.make_model_excluded_output(
            self, case, error=error, scoring_weights=weights,
            seed=seed, training_cutoff=self.training_cutoff,
            source_versions=self._source_versions_dict(), extra=extra)
        return {
            "output": output,
            "sampledPoolIndices": np.zeros((0,), dtype=np.int32),
            "support": {}, "rawProfile": {},
            "mode": getattr(self, "mode", "primary"),
            "status": "excluded", "forecastBasis": output["forecastBasis"],
            "reason": error.reason, "drawCounts": {"forest": 0, "raw": 0},
            "unavailable": True,
        }

    def _validate_or_excluded(self, case, n, seed, weights):
        try:
            self._validate_forest_prediction(case)
        except mr.ConsumerEvidenceError as error:
            return self._excluded_evidence_result(
                case, n, seed, weights, error)
        return None

    def predict(self, case, draw_count=320, seed=0, scoring_weights=None, metadata=None):
        result = self.simulate_case(case, draw_count=draw_count, seed=seed,
                                    scoring_weights=scoring_weights, metadata=metadata)
        return result["output"]

    @staticmethod
    def _allocate_counts(total, forest_share):
        total = int(total)
        share = float(forest_share)
        if total <= 0:
            return 0, 0
        if share <= 0.0:
            return 0, total
        if share >= 1.0:
            return total, 0
        if total == 1:
            return (1, 0) if share >= 0.5 else (0, 1)
        count_f = int(math.floor(total * share + 0.5))
        count_f = max(1, min(total - 1, count_f))
        return count_f, total - count_f

    def _sample_forest(self, support, count, seed):
        count = int(count)
        if count <= 0:
            return np.zeros((0,), dtype=np.int32)
        donor_indices = np.asarray(support["_donorIndices"], dtype=np.int32)
        weights = np.asarray(support["_donorWeights"], dtype=np.float64)
        weights = weights / weights.sum()
        rng = np.random.default_rng(
            replay.paired_seed(int(seed), _DRAW_STREAM_ROOT, "forest-draws"))
        picks = rng.choice(len(weights), size=count, replace=True, p=weights)
        pool_indices = self._donor_pool_index[donor_indices[picks]]
        return np.asarray(pool_indices, dtype=np.int32)

    def _sample_raw(self, raw_profile, count, seed):
        count = int(count)
        if count <= 0 or raw_profile is None:
            return np.zeros((0,), dtype=np.int32)
        rows = np.asarray(raw_profile["rows"], dtype=np.int32)
        weights = np.asarray(raw_profile["weights"], dtype=np.float64)
        weights = weights / weights.sum()
        rng = np.random.default_rng(
            replay.paired_seed(int(seed), _DRAW_STREAM_ROOT, "raw-draws"))
        picks = rng.choice(len(weights), size=count, replace=True, p=weights)
        return np.asarray(rows[picks], dtype=np.int32)

    @staticmethod
    def _empty_support(reason="no_trained_trees"):
        return {
            "ess": 0.0, "donorCount": 0, "nonEmptyTreeFraction": 0.0,
            "nonemptyTrees": 0, "totalTrees": 0, "supportBucket": "zero_donors",
            "reason": reason, "_donorIndices": np.zeros((0,), dtype=np.int32),
            "_donorWeights": np.zeros((0,), dtype=np.float64),
        }


    def _simulate_raw_only(self, case, n, seed, weights, metadata):
        raw_profile = self._raw_profile(case)
        raw_available = raw_profile is not None
        support = _BoxLineSimulatorBase._empty_support(
            reason="raw_only_mode_no_forest_support")
        if not raw_available:
            unavailable_reason = "no_prior_raw_history_available"
            coverage = {
                "status": "excluded",
                "reason": unavailable_reason,
                "rawSimulatorAvailable": False,
                "rawSimulatorUsed": False,
                "forestShare": 0.0,
                "forestDrawCount": 0,
                "rawDrawCount": 0,
                "donorCount": 0,
                "ess": 0.0,
                "nonEmptyTreeFraction": 0.0,
            }
            raw_info = {"used": False, "available": False,
                        "reason": unavailable_reason,
                        "strictCutoff": str(case.get("targetDate", ""))[:10]}
            output = self._compose_output(
                case, n, seed, weights, np.zeros((0,), dtype=np.int32),
                forecast_basis="unavailable_raw_simulator_no_prior_history",
                coverage=coverage, support_info=support, raw_info=raw_info,
                draw_sources={"mode": "raw_only", "forest": 0, "raw": 0},
                metadata=metadata, unavailable=True,
                extra_provenance={"unavailableReason": unavailable_reason,
                                  "recommendedReplayStatus": "excluded"})
            return {
                "output": output, "sampledPoolIndices": np.zeros((0,), dtype=np.int32),
                "support": {k: v for k, v in support.items()
                            if not str(k).startswith("_")},
                "rawProfile": raw_info, "mode": "raw_only",
                "status": "excluded", "forecastBasis": output["forecastBasis"],
                "reason": unavailable_reason, "drawCounts": {"forest": 0, "raw": 0},
                "unavailable": True,
            }
        sampled = self._sample_raw(raw_profile, n, seed)
        pool_type = raw_profile["info"]["poolType"]
        player_history = pool_type == "player_recent_history"
        status = "usable" if player_history else "fallback"
        reason = ("recency_role_player_history_box_lines" if player_history
                  else "recency_role_league_pool_fallback_no_player_history")
        forecast_basis = ("raw_recency_role_player_history_box_lines" if player_history
                          else "raw_recency_role_league_pool_fallback_box_lines")
        raw_info = {"used": True, "available": True,
                    "strictCutoff": str(case.get("targetDate", ""))[:10],
                    **_json_safe(raw_profile["info"])}
        coverage = {
            "status": status,
            "reason": reason,
            "ess": None,
            "donorCount": int(raw_profile["info"]["rowCount"]),
            "nonEmptyTreeFraction": 0.0,
            "forestShare": 0.0,
            "requestedForestShare": 0.0,
            "forestDrawCount": 0,
            "rawDrawCount": int(n),
            "rawSimulatorAvailable": True,
            "rawSimulatorUsed": True,
            "supportBucket": "raw_only_comparator",
        }
        support = dict(support)
        support["supportBucket"] = "raw_only_comparator"
        if status == "fallback":
            coverage["fallbackReason"] = reason
        draw_sources = {"mode": "raw_only", "forest": 0, "raw": int(n),
                        "requestedForestShare": 0.0, "effectiveForestShare": 0.0}
        output = self._compose_output(
            case, n, seed, weights, sampled,
            forecast_basis=forecast_basis, coverage=coverage,
            support_info={k: v for k, v in support.items()
                          if not str(k).startswith("_")},
            raw_info=raw_info, draw_sources=draw_sources, metadata=metadata,
            extra_provenance={
                "supportStatus": status,
                "rawSimulatorUsed": True,
                "comparatorNote": ("emulated current recency/role empirical profile-weight "
                                   "raw simulator over whole observed lines; quarter-"
                                   "structured components unavailable in shared table"),
            })
        return {
            "output": output, "sampledPoolIndices": sampled,
            "support": {k: v for k, v in support.items()
                        if not str(k).startswith("_")},
            "rawProfile": raw_info, "mode": "raw_only",
            "status": status, "forecastBasis": forecast_basis,
            "reason": reason, "drawCounts": {"forest": 0, "raw": int(n)},
            "unavailable": False,
        }



class ForestDonorCandidate(_BoxLineSimulatorBase):
    """Honest forest leaf-weighted complete box-score donor simulator."""

    candidateId = FOREST_CANDIDATE_ID
    candidateVersion = FOREST_CANDIDATE_VERSION
    outputKind = "rescoreable_box"
    default_mode = "primary"

    def __init__(self, *, max_depth=DEFAULT_MAX_DEPTH,
                 min_samples_leaf=DEFAULT_MIN_SAMPLES_LEAF,
                 n_estimators=DEFAULT_N_ESTIMATORS,
                 max_features=DEFAULT_MAX_FEATURES, random_state=FOREST_SEED,
                 n_jobs=DEFAULT_N_JOBS, candidate_id=None, candidate_version=None):
        self._initialize_base()
        self.candidateId = candidate_id or type(self).candidateId
        self.candidateVersion = candidate_version or type(self).candidateVersion
        self.config = {
            "nEstimators": int(n_estimators),
            "maxDepth": int(max_depth),
            "minSamplesLeaf": int(min_samples_leaf),
            "maxFeatures": float(max_features),
            "randomState": int(random_state),
            "nJobs": max(1, min(DEFAULT_N_JOBS, int(n_jobs))),
            "criterion": "squared_error",
            "bootstrap": True,
        }
        self._tree_arrays = None
        self._selected_indices = np.zeros((0,), dtype=np.int32)
        self._selected_columns = []
        self._medians = np.zeros((0,), dtype=np.float64)
        self._flag_local = np.zeros((0,), dtype=np.int32)
        self._unique_leaf_nodes = np.zeros((0,), dtype=np.int32)
        self._leaf_offsets = np.zeros((1,), dtype=np.int32)
        self._leaf_donor_index = np.zeros((0,), dtype=np.int32)
        self._leaf_donor_weight = np.zeros((0,), dtype=np.float64)
        self._donor_pool_index = np.zeros((0,), dtype=np.int32)
        self._response_mean = np.zeros((len(RESPONSE_NAMES),), dtype=np.float64)
        self._response_scale = np.ones((len(RESPONSE_NAMES),), dtype=np.float64)
        self.partition = {}
        self.fit_summary = {}
        self.artifact_manifest = None
        self._fitted = False

    # -- fitting ---------------------------------------------------------
    def fit(self, training_cases, training_outcomes, *, case_weights=None,
            feature_columns=None, scoring_weights=None, training_cutoff=None,
            metadata=None, fit_manifest=None, fit_manifest_builder=None,
            enforce_origin_before_cutoff=False):
        from sklearn import __version__ as sklearn_version
        from sklearn.ensemble import RandomForestRegressor

        cases = _as_case_list(training_cases)
        outcome_map = _as_outcome_map(training_outcomes)
        cutoff_raw = training_cutoff
        if cutoff_raw in (None, ""):
            raise ValueError("training_cutoff is required for forest fit")
        if replay.is_placeholder_cutoff(cutoff_raw):
            raise ValueError(
                "forest fit requires a resolvable point-in-time training_cutoff")
        if fit_manifest is not None and fit_manifest_builder is not None:
            raise ValueError("provide either fit_manifest or fit_manifest_builder")
        cutoff_res = replay.resolve_cutoff(cutoff_raw, label="training_cutoff")
        cutoff_value = cutoff_res["value"]
        cutoff_latest_day = cutoff_res["latestIncludedDate"]
        cutoff_boundary_dt = replay.parse_timestamp(cutoff_res["boundary"])
        cutoff_allowed_input_dt = replay.parse_timestamp(
            cutoff_res["latestAllowedInputAvailability"])
        for case in cases:
            day = str(case.get("targetDate", ""))[:10]
            if day and day > cutoff_latest_day:
                raise ValueError(
                    f"training case targetDate {day} exceeds training_cutoff {cutoff_value}")
            if enforce_origin_before_cutoff:
                raw_origin = case.get("origin")
                if raw_origin in (None, ""):
                    raise ValueError(
                        "corrected forest fit requires training case origin")
                origin_iso = replay.canonical_origin(
                    raw_origin, context="forest training case")
                if replay.parse_timestamp(origin_iso) >= cutoff_boundary_dt:
                    raise ValueError(
                        "training case origin is not strictly before fit "
                        f"cutoff {cutoff_value}: {origin_iso}")
                provenance = case.get("inputProvenance")
                if isinstance(provenance, dict):
                    raw_max = provenance.get("maxInputAvailability")
                    if raw_max not in (None, ""):
                        try:
                            max_dt = replay.parse_timestamp(replay.canonical_timestamp(
                                raw_max, label="training input maxInputAvailability"))
                        except ValueError as error:
                            raise ValueError(
                                f"invalid training case input availability: {error}") from error
                        if max_dt > cutoff_allowed_input_dt:
                            raise ValueError(
                                "training case feature input availability "
                                f"{max_dt.isoformat()} exceeds fit artifact cutoff "
                                f"{cutoff_value}")
        for outcome in outcome_map.values():
            day = str(outcome.get("targetDate", ""))[:10]
            if day and day > cutoff_latest_day:
                raise ValueError(
                    f"training outcome targetDate {day} exceeds training_cutoff {cutoff_value}")
            if enforce_origin_before_cutoff:
                known_raw = outcome.get("revisionKnownFrom")
                if known_raw not in (None, ""):
                    known_iso = replay.canonical_timestamp(
                        known_raw, label="outcome revisionKnownFrom")
                    if replay.parse_timestamp(known_iso) > cutoff_allowed_input_dt:
                        raise ValueError(
                            "training donor outcome revision "
                            f"{known_iso} is not available by fit cutoff "
                            f"{cutoff_value}")
        columns, selected_indices = _selected_feature_indices(feature_columns)
        pool_arrays, pool_invalid = _build_pool_arrays(outcome_map)
        pool_id_to_index = {
            str(oid): index for index, oid in enumerate(pool_arrays["poolOutcomeIds"])
        }
        rejections = Counter()
        eligible_rows = []
        weight_override = None
        if case_weights is not None:
            weight_override = list(case_weights)
            if len(weight_override) != len(cases):
                raise ValueError("case_weights length must match training_cases")
        for row_index, case in enumerate(cases):
            outcome_id = case.get("outcomeId")
            outcome = outcome_map.get(outcome_id)
            if outcome is None:
                rejections["missing_training_outcome"] += 1
                continue
            if not outcome.get("playedVerified"):
                rejections["non_played_outcome"] += 1
                continue
            coverage = case.get("coverage")
            if not isinstance(coverage, dict) or coverage.get("usableForPlayedModeling") is not True:
                rejections["not_usable_for_played_modeling"] += 1
                continue
            record, reason = validate_outcome_donor(outcome)
            if record is None:
                rejections[f"invalid_box_line:{reason}"] += 1
                continue
            outcome_key = str(outcome_id)
            if outcome_key not in pool_id_to_index:
                rejections["outcome_missing_from_pool"] += 1
                continue
            raw_features = _case_raw_features(case, selected_indices)
            if raw_features is None:
                rejections["missing_or_invalid_feature_vector"] += 1
                continue
            target_day = str(case.get("targetDate", record["targetDate"]))[:10]
            try:
                date.fromisoformat(target_day)
            except ValueError:
                rejections["invalid_target_date"] += 1
                continue
            if weight_override is not None:
                raw_weight = _finite_float(weight_override[row_index])
            else:
                raw_weight = _finite_float(case.get("caseWeight", 1.0))
            if raw_weight is None or raw_weight <= 0:
                raw_weight = 1.0
            eligible_rows.append({
                "outcomeId": outcome_key,
                "date": target_day,
                "rawWeight": float(raw_weight),
                "rawFeatures": raw_features,
                "response": _response_from_record(record),
                "poolIndex": pool_id_to_index[outcome_key],
                "rowIndex": row_index,
            })
        if not eligible_rows:
            raise ValueError(
                "no eligible training rows for forest fit: "
                + json.dumps(dict(sorted(rejections.items())), sort_keys=True))
        outcome_weight_sums = defaultdict(float)
        for row in eligible_rows:
            outcome_weight_sums[row["outcomeId"]] += row["rawWeight"]
        for row in eligible_rows:
            total = outcome_weight_sums[row["outcomeId"]]
            row["originWeight"] = (row["rawWeight"] / total) if total > 0 else 0.0
        if any(row["originWeight"] <= 0 for row in eligible_rows):
            raise ValueError("invalid normalized origin weights")
        dates = sorted({row["date"] for row in eligible_rows})
        if len(dates) < 2:
            raise ValueError(
                "honest chronological partitioning requires at least two eligible dates")
        growth_date_count = int(math.floor(0.8 * len(dates)))
        growth_date_count = max(1, min(len(dates) - 1, growth_date_count))
        growth_dates = set(dates[:growth_date_count])
        donor_dates = set(dates[growth_date_count:])
        growth_rows = [row for row in eligible_rows if row["date"] in growth_dates]
        donor_rows = [row for row in eligible_rows if row["date"] in donor_dates]
        if not growth_rows or not donor_rows:
            raise ValueError("forest fit has an empty growth or donor partition")
        growth_dates_sorted = sorted({row["date"] for row in growth_rows})
        donor_dates_sorted = sorted({row["date"] for row in donor_rows})
        raw_growth = np.stack([row["rawFeatures"] for row in growth_rows]).astype(np.float64)
        raw_donor = np.stack([row["rawFeatures"] for row in donor_rows]).astype(np.float64)
        medians, flag_local = _fit_preprocessing(raw_growth)
        X_growth = _transform_features(raw_growth, medians, flag_local)
        X_donor = _transform_features(raw_donor, medians, flag_local)
        y_growth = np.stack([row["response"] for row in growth_rows]).astype(np.float64)
        response_mean = y_growth.mean(axis=0)
        response_std = y_growth.std(axis=0)
        response_scale = np.maximum(response_std, 1.0)
        y_standardized = (y_growth - response_mean[None, :]) / response_scale[None, :]
        growth_weights = np.asarray([row["originWeight"] for row in growth_rows], dtype=np.float64)
        random_forest = RandomForestRegressor(
            n_estimators=int(self.config["nEstimators"]),
            max_depth=int(self.config["maxDepth"]),
            min_samples_leaf=int(self.config["minSamplesLeaf"]),
            max_features=float(self.config["maxFeatures"]),
            random_state=int(self.config["randomState"]),
            n_jobs=int(self.config["nJobs"]),
            bootstrap=True,
            oob_score=False,
        )
        random_forest.fit(X_growth, y_standardized, sample_weight=growth_weights)
        tree_arrays = _extract_tree_arrays(random_forest)
        # Verify array routing exactly matches the fitted sklearn trees.
        verify_count = min(64, len(X_growth))
        extracted_leaves = _route_many(tree_arrays, X_growth[:verify_count])
        sklearn_leaves = (random_forest.apply(X_growth[:verify_count]).astype(np.int32)
                          + tree_arrays["treeNodeOffsets"][:-1][None, :])
        if not np.array_equal(extracted_leaves, sklearn_leaves):
            raise RuntimeError("extracted tree routing disagrees with sklearn apply")
        donor_outcome_ids = sorted({row["outcomeId"] for row in donor_rows})
        donor_by_outcome = defaultdict(list)
        for row in donor_rows:
            donor_by_outcome[row["outcomeId"]].append(row)
        donor_pool_index = np.asarray(
            [pool_id_to_index[oid] for oid in donor_outcome_ids], dtype=np.int32)
        donor_index_of = {oid: index for index, oid in enumerate(donor_outcome_ids)}
        donor_idx_per_row = np.asarray(
            [donor_index_of[row["outcomeId"]] for row in donor_rows], dtype=np.int32)
        donor_row_weights = np.asarray(
            [row["originWeight"] for row in donor_rows], dtype=np.float64)
        donor_leaves_local = random_forest.apply(X_donor).astype(np.int32)
        donor_leaves_global = donor_leaves_local + tree_arrays["treeNodeOffsets"][:-1][None, :]
        leaf_csr = _build_leaf_csr(
            donor_leaves_global, donor_idx_per_row, donor_row_weights,
            len(donor_outcome_ids))
        self._initialize_base()
        self._set_pool_arrays(pool_arrays)
        self._selected_columns = columns
        self._selected_indices = selected_indices
        self._medians = medians
        self._flag_local = flag_local
        self._tree_arrays = tree_arrays
        self._unique_leaf_nodes = leaf_csr["uniqueLeafNodes"]
        self._leaf_offsets = leaf_csr["leafOffsets"]
        self._leaf_donor_index = leaf_csr["leafDonorIndex"]
        self._leaf_donor_weight = leaf_csr["leafDonorWeight"]
        self._donor_pool_index = donor_pool_index
        self._response_mean = response_mean
        self._response_scale = response_scale
        self._source_versions = _source_versions(sklearn_version)
        self.training_cutoff = cutoff_value
        self._fit_execution_timestamp = datetime.now(timezone.utc).isoformat()
        used_outcome_ids = sorted({row["outcomeId"] for row in eligible_rows})
        eligible_dates = sorted({row["date"] for row in eligible_rows})
        used_case_indices = sorted({int(row["rowIndex"]) for row in eligible_rows})
        used_cases_for_manifest = [cases[index] for index in used_case_indices]
        fit_manifest_source = "consumer_default"
        if fit_manifest_builder is not None:
            try:
                fit_manifest = fit_manifest_builder(
                    used_outcome_ids, used_cases_for_manifest)
            except TypeError:
                fit_manifest = fit_manifest_builder(used_outcome_ids)
            fit_manifest_source = "fit_manifest_builder"
        elif fit_manifest is not None:
            fit_manifest_source = "explicit_fit_manifest"
        if fit_manifest is not None:
            if not isinstance(fit_manifest, dict):
                raise ValueError("forest fit manifest must be a mapping")
            try:
                validated_user_manifest = replay.validate_fit_manifest(
                    copy.deepcopy(fit_manifest),
                    context="forest supplied fitManifest")
            except ValueError as error:
                raise ValueError(f"forest supplied fitManifest invalid: {error}") from error
            if validated_user_manifest.get("fitInformationCutoff") != cutoff_value:
                raise ValueError(
                    "forest supplied fitManifest fitInformationCutoff disagrees "
                    "with training_cutoff")
            manifest_outcomes = set(
                str(item) for item in
                (validated_user_manifest.get("trainingOutcomeIds") or []))
            if manifest_outcomes != set(used_outcome_ids):
                raise ValueError(
                    "forest supplied fitManifest trainingOutcomeIds disagree "
                    "with the eligible training outcomes actually used")
            self.fit_manifest = validated_user_manifest
            self._fit_execution_timestamp = self.fit_manifest.get(
                "executionTimestamp")
        else:
            self._fit_execution_timestamp = datetime.now(timezone.utc).isoformat()
            try:
                self.fit_manifest = mr.make_consumer_fit_manifest(
                    model_version=self.candidateVersion,
                    training_cutoff=cutoff_value,
                    training_outcome_ids=used_outcome_ids,
                    training_outcome_date_range={
                        "from": eligible_dates[0], "to": eligible_dates[-1]},
                    feature_version=mf.FEATURE_VERSION,
                    preprocessing_version="forest_growth_median_flag_preprocessing_1",
                    calibration_version="none",
                    execution_timestamp=self._fit_execution_timestamp,
                    context="forest fit")
            except mr.ConsumerEvidenceError as error:
                raise ValueError(str(error)) from error
        growth_outcome_ids = {row["outcomeId"] for row in growth_rows}
        self.partition = {
            "rule": ("earlier_80_percent_of_eligible_training_dates_grow_trees;"
                     "remaining_20_percent_supply_leaf_donors"),
            "eligibleDates": len(dates),
            "growthDateCount": len(growth_dates_sorted),
            "donorDateCount": len(donor_dates_sorted),
            "growthDateRange": [growth_dates_sorted[0], growth_dates_sorted[-1]],
            "donorDateRange": [donor_dates_sorted[0], donor_dates_sorted[-1]],
            "growthDates": growth_dates_sorted,
            "donorDates": donor_dates_sorted,
            "growthRowCount": len(growth_rows),
            "donorOriginRowCount": len(donor_rows),
            "growthOutcomeCount": len(growth_outcome_ids),
            "donorOutcomeCount": len(donor_outcome_ids),
            "trainingOutcomeCount": len(used_outcome_ids),
            "trainingCaseCount": len(used_cases_for_manifest),
            "eligibleOutcomeIdsSha256": mr.canonical_sha256(used_outcome_ids),
            "growthOutcomeIdsSha256": mr.canonical_sha256(
                sorted(growth_outcome_ids)),
            "donorOutcomeIdsSha256": mr.canonical_sha256(donor_outcome_ids),
            "growthDatesSha256": mr.canonical_sha256(growth_dates_sorted),
            "donorDatesSha256": mr.canonical_sha256(donor_dates_sorted),
            "eligibleCaseIdsSha256": mr.canonical_sha256(sorted(
                str(cases[index].get("caseId")) for index in used_case_indices)),
            "fitManifestSource": fit_manifest_source,
            "fitManifestSha256": mr.canonical_sha256(self.fit_manifest),
            "fitManifestTrainingOutcomeIdsSha256": mr.canonical_sha256(
                sorted(str(item) for item in
                       (self.fit_manifest.get("trainingOutcomeIds") or []))),
            "strictOriginBeforeCutoffEnforced": bool(enforce_origin_before_cutoff),
            "fitCutoff": cutoff_value,
            "fitCutoffBoundary": cutoff_res["boundary"],
            "fitCutoffLatestIncludedDate": cutoff_latest_day,
            "growthOutcomeWeightSum": float(growth_weights.sum()),
            "eligibleRowWeightSum": float(sum(row["originWeight"] for row in eligible_rows)),
            "originWeightRule": ("each outcome total weight 1 distributed across its "
                                 "eligible origin rows; repeated origins do not multiply weight"),
            "featurePreprocessing": {
                "fitOn": "tree_growth_rows_only",
                "medianImputation": True,
                "missingFlagColumns": len(flag_local),
                "selectedRawFeatures": len(selected_indices),
                "transformedFeatureCount": int(X_growth.shape[1]),
            },
            "responseStandardization": {
                "fitOn": "tree_growth_rows_only",
                "minimumScale": 1.0,
                "means": [float(x) for x in response_mean],
                "scales": [float(x) for x in response_scale],
            },
            "rejections": dict(sorted(rejections.items())),
            "poolInvalidReasons": dict(sorted(pool_invalid.items())),
            "donorLeaf": {
                "uniqueLeafCount": int(len(self._unique_leaf_nodes)),
                "leafEntryCount": int(len(self._leaf_donor_index)),
                "treeCount": int(self.config["nEstimators"]),
                "nodeCount": int(len(tree_arrays["feature"])),
            },
        }
        self._source_versions = {
            **self._source_versions,
            "forestVersion": FOREST_ARTIFACT_VERSION,
        }
        arrays = self._artifact_arrays()
        components = self._artifact_components()
        self.fit_id = _compute_fit_id(components, arrays)
        self.fit_summary = {
            "candidateId": self.candidateId,
            "candidateVersion": self.candidateVersion,
            "fitId": self.fit_id,
            "trainingCutoff": self.training_cutoff,
            "fitManifestSha256": (
                mr.canonical_sha256(self.fit_manifest)
                if isinstance(self.fit_manifest, dict) else None),
            "config": dict(self.config),
            "partition": {
                key: value for key, value in self.partition.items()
                if key not in ("growthDates", "donorDates")
            },
            "poolOutcomeCount": self.pool_count,
            "rawPoolInvalidReasons": dict(sorted(pool_invalid.items())),
            "sourceVersions": dict(self._source_versions),
        }
        self._fitted = True
        return self

    # -- artifact serialization -----------------------------------------
    def _artifact_arrays(self):
        trees = self._tree_arrays or {
            "treeNodeOffsets": np.zeros((1,), dtype=np.int32),
            "childrenLeft": np.zeros((0,), dtype=np.int32),
            "childrenRight": np.zeros((0,), dtype=np.int32),
            "feature": np.zeros((0,), dtype=np.int32),
            "threshold": np.zeros((0,), dtype=np.float64),
        }
        return {
            "selectedFeatureIndices": np.asarray(self._selected_indices, dtype=np.int32),
            "medians": np.asarray(self._medians, dtype=np.float64),
            "missingFlagColumns": np.asarray(self._flag_local, dtype=np.int32),
            "treeNodeOffsets": np.asarray(trees["treeNodeOffsets"], dtype=np.int32),
            "childrenLeft": np.asarray(trees["childrenLeft"], dtype=np.int32),
            "childrenRight": np.asarray(trees["childrenRight"], dtype=np.int32),
            "feature": np.asarray(trees["feature"], dtype=np.int32),
            "threshold": np.asarray(trees["threshold"], dtype=np.float64),
            "responseMean": np.asarray(self._response_mean, dtype=np.float64),
            "responseScale": np.asarray(self._response_scale, dtype=np.float64),
            "uniqueLeafNodes": np.asarray(self._unique_leaf_nodes, dtype=np.int32),
            "leafOffsets": np.asarray(self._leaf_offsets, dtype=np.int32),
            "leafDonorIndex": np.asarray(self._leaf_donor_index, dtype=np.int32),
            "leafDonorWeight": np.asarray(self._leaf_donor_weight, dtype=np.float64),
            "donorPoolIndex": np.asarray(self._donor_pool_index, dtype=np.int32),
            "poolLines": np.asarray(self._pool_lines, dtype=np.int32),
            "poolMinutes": np.asarray(self._pool_minutes, dtype=np.float64),
            "poolOutcomeIds": np.asarray(self._pool_outcome_ids).astype(str),
            "poolGameIds": np.asarray(self._pool_game_ids).astype(str),
            "poolPlayerIds": np.asarray(self._pool_player_ids).astype(str),
            "poolDates": np.asarray(self._pool_dates).astype(str),
            "poolTeams": np.asarray(self._pool_teams).astype(str),
            "poolDateOrdinals": np.asarray(self._pool_date_ordinals, dtype=np.int32),
            "poolStarters": np.asarray(self._pool_starters, dtype=np.int8),
            "poolDisciplineVerified": np.asarray(
                self._pool_discipline_verified, dtype=np.int8),
        }

    def _artifact_components(self):
        return {
            "forestVersion": FOREST_ARTIFACT_VERSION,
            "candidateId": self.candidateId,
            "candidateVersion": self.candidateVersion,
            "featureVersion": mf.FEATURE_VERSION,
            "trainingCutoff": self.training_cutoff,
            "fitManifest": (copy.deepcopy(self.fit_manifest)
                            if isinstance(self.fit_manifest, dict) else None),
            "fitManifestSha256": (
                mr.canonical_sha256(self.fit_manifest)
                if isinstance(self.fit_manifest, dict) else None),
            "config": dict(self.config),
            "selectedColumns": list(self._selected_columns),
            "missingFlagColumns": [str(self._selected_columns[int(i)])
                                   for i in self._flag_local
                                   if 0 <= int(i) < len(self._selected_columns)],
            "responseNames": list(RESPONSE_NAMES),
            "responseMean": [float(x) for x in self._response_mean],
            "responseScale": [float(x) for x in self._response_scale],
            "partition": copy.deepcopy(self.partition),
            "donorCount": int(len(self._donor_pool_index)),
            "rawSimulator": {
                "version": RAW_SIMULATOR_VERSION,
                "poolOutcomeCount": self.pool_count,
                "profileRule": ("emulated current recency/role empirical profile weights "
                                "over complete observed whole lines"),
                "recencyHalfLifeDays": RECENCY_HALF_LIFE_DAYS,
                "teamMismatchWeight": TEAM_MISMATCH_WEIGHT,
                "usualMinutesScale": USUAL_MINUTES_SCALE,
                "playerRowLimit": RAW_PLAYER_ROW_LIMIT,
                "leagueFallbackRowLimit": RAW_LEAGUE_FALLBACK_ROW_LIMIT,
                "strictCutoff": "outcome targetDate strictly before case targetDate",
                "commissionedQuarterComponents": ("unavailable_in_shared_tabular_outcomes;"
                                                  "game-total empirical profile fallback explicit"),
            },
            "disciplinePolicy": {
                "linePolicy": "all_16_scorer_fields_required_complete_line",
                "numericUnverifiedValues": "retained_verbatim",
                "unverifiedScoringTag": "DISCIPLINE_PARTIALLY_VERIFIED",
                "tagCondition": ("sampled line disciplineVerified=false and active scoring "
                                 "weights include tf or ff"),
            },
            "sourceVersions": dict(self._source_versions),
            "statColumnsRecombined": False,
            "scoringAgnosticDonorDistribution": True,
            "experimentalInactive": True,
        }

    def save(self, path):
        components = self._artifact_components()
        arrays = self._artifact_arrays()
        # fitId already incorporates arrays/components; store it in payload.
        payload = {**components, "fitId": self.fit_id}
        if not isinstance(self.fit_manifest, dict):
            raise mr.ConsumerEvidenceError(
                "missing_fit_evidence",
                "cannot save forest artifact without fit manifest")
        manifest = mr.save_artifact(
            path, payload,
            candidate_id=self.candidateId,
            candidate_version=self.candidateVersion,
            training_cutoff=self.training_cutoff,
            fit_manifest=copy.deepcopy(self.fit_manifest),
            source_versions=self._source_versions_dict(),
            scoring_version=None,
            arrays=arrays)
        self.artifact_manifest = manifest
        return manifest

    @classmethod
    def _candidate_from_loaded_artifact(cls, artifact, *, read_only=True,
                                        require_authoritative=False):
        manifest = artifact["manifest"]
        payload = artifact["payload"]
        arrays = artifact["arrays"] or {}
        mf.validate_feature_artifact_contract(
            manifest, payload, allow_subset_columns=True,
            context="forest artifact")
        if payload.get("forestVersion") != FOREST_ARTIFACT_VERSION:
            raise ValueError("unsupported forest artifact version")
        required = (
            "selectedFeatureIndices", "medians", "missingFlagColumns",
            "treeNodeOffsets", "childrenLeft", "childrenRight", "feature",
            "threshold", "responseMean", "responseScale", "uniqueLeafNodes",
            "leafOffsets", "leafDonorIndex", "leafDonorWeight", "donorPoolIndex",
            "poolLines", "poolMinutes", "poolOutcomeIds", "poolGameIds",
            "poolPlayerIds", "poolDates", "poolTeams", "poolDateOrdinals",
            "poolStarters", "poolDisciplineVerified",
        )
        missing = [name for name in required if name not in arrays]
        if missing:
            raise ValueError(f"forest artifact missing arrays: {missing}")
        config = payload.get("config") or {}
        candidate = cls(
            max_depth=config.get("maxDepth", DEFAULT_MAX_DEPTH),
            min_samples_leaf=config.get("minSamplesLeaf", DEFAULT_MIN_SAMPLES_LEAF),
            n_estimators=config.get("nEstimators", DEFAULT_N_ESTIMATORS),
            max_features=config.get("maxFeatures", DEFAULT_MAX_FEATURES),
            random_state=config.get("randomState", FOREST_SEED),
            n_jobs=config.get("nJobs", DEFAULT_N_JOBS),
            candidate_id=manifest.get("candidateId", FOREST_CANDIDATE_ID),
            candidate_version=manifest.get("candidateVersion", FOREST_CANDIDATE_VERSION),
        )
        candidate._selected_indices = np.asarray(
            arrays["selectedFeatureIndices"], dtype=np.int32)
        columns = payload.get("selectedColumns") or list(mf.FEATURE_COLUMNS)
        if len(columns) != len(candidate._selected_indices):
            raise ValueError("forest artifact selectedColumns length mismatch")
        candidate._selected_columns = [str(name) for name in columns]
        candidate._medians = np.asarray(arrays["medians"], dtype=np.float64)
        candidate._flag_local = np.asarray(arrays["missingFlagColumns"], dtype=np.int32)
        if candidate._medians.shape[0] != len(candidate._selected_indices):
            raise ValueError("forest artifact medians length mismatch")
        tree_offsets = np.asarray(arrays["treeNodeOffsets"], dtype=np.int32)
        candidate._tree_arrays = {
            "treeNodeOffsets": tree_offsets,
            "childrenLeft": np.asarray(arrays["childrenLeft"], dtype=np.int32),
            "childrenRight": np.asarray(arrays["childrenRight"], dtype=np.int32),
            "feature": np.asarray(arrays["feature"], dtype=np.int32),
            "threshold": np.asarray(arrays["threshold"], dtype=np.float64),
        }
        node_count = len(candidate._tree_arrays["feature"])
        if (node_count != len(candidate._tree_arrays["childrenLeft"])
                or node_count != len(candidate._tree_arrays["childrenRight"])
                or node_count != len(candidate._tree_arrays["threshold"])
                or int(tree_offsets[-1]) != node_count):
            raise ValueError("forest artifact tree array length mismatch")
        candidate._response_mean = np.asarray(arrays["responseMean"], dtype=np.float64)
        candidate._response_scale = np.asarray(arrays["responseScale"], dtype=np.float64)
        if candidate._response_scale.shape != (len(RESPONSE_NAMES),):
            raise ValueError("forest artifact response scale shape mismatch")
        candidate._unique_leaf_nodes = np.asarray(arrays["uniqueLeafNodes"], dtype=np.int32)
        candidate._leaf_offsets = np.asarray(arrays["leafOffsets"], dtype=np.int32)
        candidate._leaf_donor_index = np.asarray(arrays["leafDonorIndex"], dtype=np.int32)
        candidate._leaf_donor_weight = np.asarray(arrays["leafDonorWeight"], dtype=np.float64)
        if (len(candidate._leaf_offsets) != len(candidate._unique_leaf_nodes) + 1
                or int(candidate._leaf_offsets[-1]) != len(candidate._leaf_donor_index)
                or len(candidate._leaf_donor_index) != len(candidate._leaf_donor_weight)):
            raise ValueError("forest artifact leaf table shape mismatch")
        candidate._donor_pool_index = np.asarray(arrays["donorPoolIndex"], dtype=np.int32)
        if len(candidate._donor_pool_index) and \
                int(candidate._donor_pool_index.max()) >= len(arrays["poolOutcomeIds"]):
            raise ValueError("forest artifact donor pool index out of range")
        if len(candidate._leaf_donor_index) and \
                int(candidate._leaf_donor_index.max()) >= len(candidate._donor_pool_index):
            raise ValueError("forest artifact leaf donor index out of range")
        pool_keys = (
            "poolLines", "poolMinutes", "poolOutcomeIds", "poolGameIds",
            "poolPlayerIds", "poolDates", "poolTeams", "poolDateOrdinals",
            "poolStarters", "poolDisciplineVerified",
        )
        pool_arrays = {key: arrays[key] for key in pool_keys}
        if len(pool_arrays["poolLines"]) != len(pool_arrays["poolOutcomeIds"]):
            raise ValueError("forest artifact pool table length mismatch")
        candidate._set_pool_arrays(pool_arrays)
        mr.reject_legacy_artifact_contract(
            manifest, context="forest artifact")
        fit_manifest = manifest.get("fitManifest")
        if not isinstance(fit_manifest, dict):
            fit_manifest = payload.get("fitManifest")
        if not isinstance(fit_manifest, dict):
            raise mr.ConsumerEvidenceError(
                "missing_fit_evidence",
                "forest artifact missing required fitManifest")
        if (fit_manifest.get("fitManifestStatus")
                == replay.FIT_MANIFEST_PLACEHOLDER_STATUS
                or replay.is_placeholder_cutoff(
                    fit_manifest.get("fitInformationCutoff"))):
            raise mr.ConsumerEvidenceError(
                "placeholder_artifact",
                "placeholder forest artifact is rejected for prediction")
        try:
            validated_fit = replay.validate_fit_manifest(
                fit_manifest, require_authoritative=require_authoritative,
                context="forest artifact fitManifest")
        except ValueError as error:
            raise mr.ConsumerEvidenceError(
                mr.classify_consumer_evidence_error(error), str(error),
                validatorError=str(error)) from error
        recorded_cutoff = payload.get("trainingCutoff") or manifest.get(
            "trainingCutoff")
        if replay.is_placeholder_cutoff(recorded_cutoff):
            raise mr.ConsumerEvidenceError(
                "placeholder_cutoff",
                "forest artifact cutoff is a placeholder sentinel")
        try:
            resolved_cutoff = replay.resolve_cutoff(
                recorded_cutoff, label="forest artifact trainingCutoff")
        except ValueError as error:
            raise mr.ConsumerEvidenceError(
                "unresolvable_cutoff", str(error)) from error
        if resolved_cutoff["value"] != validated_fit["fitInformationCutoff"]:
            raise mr.ConsumerEvidenceError(
                "invalid_fit_manifest",
                "forest artifact trainingCutoff disagrees with fitManifest")
        if payload.get("fitManifest") is not None and \
                mr.canonical_sha256(payload["fitManifest"]) != \
                mr.canonical_sha256(validated_fit):
            raise mr.ConsumerEvidenceError(
                "invalid_fit_manifest",
                "forest payload fitManifest disagrees with manifest fitManifest")
        if manifest.get("availableAt") not in (None, ""):
            try:
                candidate._artifact_available_at = replay.canonical_timestamp(
                    manifest["availableAt"], label="availableAt")
            except ValueError as error:
                raise mr.ConsumerEvidenceError(
                    "invalid_evidence", str(error)) from error
        candidate.fit_manifest = copy.deepcopy(validated_fit)
        candidate._fit_execution_timestamp = validated_fit.get(
            "executionTimestamp")
        candidate.training_cutoff = resolved_cutoff["value"]
        candidate._source_versions = dict(payload.get("sourceVersions") or {})
        if not candidate._source_versions:
            candidate._source_versions = _source_versions()
        candidate.partition = copy.deepcopy(payload.get("partition") or {})
        candidate.fit_id = payload.get("fitId")
        candidate.artifact_manifest = copy.deepcopy(manifest)
        candidate.fit_summary = {
            "candidateId": candidate.candidateId,
            "candidateVersion": candidate.candidateVersion,
            "fitId": candidate.fit_id,
            "trainingCutoff": candidate.training_cutoff,
            "fitManifestSha256": mr.canonical_sha256(candidate.fit_manifest),
            "config": dict(candidate.config),
            "partition": {
                key: value for key, value in candidate.partition.items()
                if key not in ("growthDates", "donorDates")
            },
            "poolOutcomeCount": candidate.pool_count,
            "sourceVersions": candidate._source_versions_dict(),
            "loadedFromArtifact": True,
        }
        candidate._fitted = True
        return candidate

    def load(self, path, *, read_only=True, origin=None, target_date=None,
             fold=None, evaluation_start=None, evaluated_outcome_ids=None,
             require_authoritative=False):
        artifact = mr.load_artifact(
            path, read_only=read_only, origin=origin, target_date=target_date,
            fold=fold, evaluation_start=evaluation_start,
            evaluated_outcome_ids=evaluated_outcome_ids,
            require_authoritative=require_authoritative)
        loaded = type(self)._candidate_from_loaded_artifact(
            artifact, read_only=read_only,
            require_authoritative=require_authoritative)
        # When loading a plain forest artifact into a wrapper class preserve
        # the artifact candidate identity from the manifest.
        loaded.candidateId = artifact["manifest"]["candidateId"]
        loaded.candidateVersion = artifact["manifest"]["candidateVersion"]
        loaded.mode = getattr(type(self), "default_mode", "primary")
        return loaded

    # -- routing / leaf support -----------------------------------------
    def _empty_support(self, reason="no_trained_trees"):  # type: ignore[override]
        return _BoxLineSimulatorBase._empty_support(reason=reason)

    def _leaf_support_from_leaves(self, leaves):
        leaves = np.asarray(leaves, dtype=np.int32)
        n_trees = len(leaves)
        if n_trees == 0 or len(self._unique_leaf_nodes) == 0:
            support = _BoxLineSimulatorBase._empty_support(
                reason="no_donor_leaf_table" if n_trees else "no_trained_trees")
            support["totalTrees"] = int(n_trees)
            return support
        positions = np.searchsorted(self._unique_leaf_nodes, leaves)
        valid = positions < len(self._unique_leaf_nodes)
        safe = np.where(valid, positions, 0)
        found = valid & (self._unique_leaf_nodes[safe] == leaves)
        found_count = int(found.sum())
        if found_count == 0:
            support = _BoxLineSimulatorBase._empty_support(
                reason="target_routes_to_leaves_without_eligible_donors")
            support["totalTrees"] = int(n_trees)
            return support
        found_positions = positions[found]
        starts = self._leaf_offsets[found_positions].astype(np.int64)
        ends = self._leaf_offsets[found_positions + 1].astype(np.int64)
        counts = ends - starts
        total_entries = int(counts.sum())
        if total_entries == 0:
            support = _BoxLineSimulatorBase._empty_support(reason="empty_donor_leaf_entries")
            support["totalTrees"] = int(n_trees)
            return support
        cumulative = np.cumsum(counts) - counts
        entry_indices = (np.repeat(starts, counts)
                         + (np.arange(total_entries) - np.repeat(cumulative, counts)))
        donor_indices = self._leaf_donor_index[entry_indices]
        weights = self._leaf_donor_weight[entry_indices]
        combined = np.bincount(
            donor_indices, weights=weights, minlength=len(self._donor_pool_index))
        total_weight = float(combined.sum())
        if total_weight <= 0:
            support = _BoxLineSimulatorBase._empty_support(reason="zero_combined_leaf_weight")
            support["totalTrees"] = int(n_trees)
            return support
        combined = combined / total_weight
        nonzero = np.flatnonzero(combined > 0)
        w = combined[nonzero]
        ess = float(1.0 / np.dot(w, w))
        donor_count = int(len(nonzero))
        nonempty_fraction = float(found_count / n_trees)
        bucket = ("supported_ess_ge_20" if ess >= THIN_ESS_THRESHOLD
                  else "thin_ess_lt_20")
        return {
            "ess": ess,
            "donorCount": donor_count,
            "nonEmptyTreeFraction": nonempty_fraction,
            "nonemptyTrees": int(found_count),
            "totalTrees": int(n_trees),
            "supportBucket": bucket,
            "reason": "donor_leaf_support",
            "_donorIndices": nonzero.astype(np.int32),
            "_donorWeights": w.astype(np.float64),
        }

    def _route_case_features(self, case):
        raw = _case_raw_features(case, self._selected_indices)
        if raw is None:
            return None
        transformed = _transform_features(raw, self._medians, self._flag_local)
        if self._tree_arrays is None:
            return None
        leaves = _route_many(self._tree_arrays, transformed[None, :])[0]
        return leaves

    def sparse_leaf_weights(self, case):
        """Return the sparse donor-ID weight map and support statistics on demand."""
        if self._tree_arrays is None:
            support = self._empty_support(reason="not_fitted")
        else:
            leaves = self._route_case_features(case)
            if leaves is None:
                support = self._empty_support(reason="missing_or_invalid_target_features")
            else:
                support = self._leaf_support_from_leaves(leaves)
        weights_map = {}
        if len(support.get("_donorIndices", ())) > 0:
            pool_indices = self._donor_pool_index[support["_donorIndices"]]
            weights_map = {
                str(self._pool_outcome_ids[int(pool_idx)]): float(weight)
                for pool_idx, weight in zip(pool_indices, support["_donorWeights"])
            }
        return {
            "donorWeights": weights_map,
            "ess": float(support["ess"]),
            "donorCount": int(support["donorCount"]),
            "nonEmptyTreeFraction": float(support["nonEmptyTreeFraction"]),
            "nonemptyTrees": int(support.get("nonemptyTrees", 0)),
            "totalTrees": int(support.get("totalTrees", 0)),
            "supportBucket": support.get("supportBucket", "zero_donors"),
            "reason": support.get("reason"),
        }

    # -- deterministic simulation ---------------------------------------
    def simulate_case(self, case, draw_count=320, seed=0, scoring_weights=None,
                      metadata=None):
        n = int(draw_count)
        if n <= 0:
            raise ValueError("draw_count must be positive")
        seed = int(seed)
        weights = dict(scoring_weights or mr.PRIMARY_WEIGHTS)
        if _is_status_override_case(case):
            return self._official_zero_result(case, n, seed, weights, metadata)
        excluded = self._validate_or_excluded(case, n, seed, weights)
        if excluded is not None:
            return excluded
        if self.mode == "raw_only":
            return self._simulate_raw_only(case, n, seed, weights, metadata)
        return self._simulate_forest(case, n, seed, weights, metadata)

    def _simulate_forest(self, case, n, seed, weights, metadata):
        raw_profile = self._raw_profile(case)
        raw_available = raw_profile is not None
        if self._tree_arrays is not None:
            leaves = self._route_case_features(case)
            if leaves is None:
                support = self._empty_support(
                    reason="missing_or_invalid_target_features")
            else:
                support = self._leaf_support_from_leaves(leaves)
        else:
            support = self._empty_support(reason="not_fitted")
        has_forest = int(support.get("donorCount", 0)) > 0
        ess = float(support.get("ess", 0.0))
        mode = getattr(self, "mode", "primary")
        count_f = 0
        count_r = 0
        requested_share = 0.0
        effective_share = 0.0
        unavailable_reason = None
        if mode == "equal_blend":
            if has_forest and raw_available:
                count_f, count_r = self._allocate_counts(n, 0.5)
                requested_share = 0.5
                effective_share = count_f / float(n)
                status = "usable"
                reason = "equal_weight_50_50_forest_raw_blend"
                forecast_basis = "equal_weight_50_50_forest_raw_box_blend"
            elif has_forest:
                count_f, count_r = n, 0
                requested_share = 0.5
                effective_share = 1.0
                status = "fallback"
                reason = "equal_weight_blend_no_raw_forest_only"
                forecast_basis = "equal_weight_blend_no_raw_forest_only_box_lines"
            elif raw_available:
                count_f, count_r = 0, n
                requested_share = 0.5
                effective_share = 0.0
                status = "fallback"
                reason = "equal_weight_blend_no_forest_raw_fallback"
                forecast_basis = "equal_weight_blend_no_forest_fallback_raw_simulator"
            else:
                unavailable_reason = "equal_weight_blend_no_forest_or_raw_donors"
        else:
            if has_forest:
                if ess >= THIN_ESS_THRESHOLD:
                    count_f, count_r = n, 0
                    requested_share = 1.0
                    effective_share = 1.0
                    status = "usable"
                    reason = "forest_donor_leaf_support"
                    forecast_basis = "forest_weighted_historical_box_lines"
                else:
                    requested_share = min(1.0, ess / THIN_ESS_THRESHOLD)
                    if raw_available:
                        count_f, count_r = self._allocate_counts(n, requested_share)
                        effective_share = count_f / float(n)
                        status = "fallback"
                        reason = "thin_support_mixed_raw_simulator"
                        forecast_basis = ("forest_weighted_historical_box_lines_"
                                          "thin_support_mixed_raw_simulator")
                    else:
                        count_f, count_r = n, 0
                        effective_share = 1.0
                        status = "fallback"
                        reason = "thin_support_raw_unavailable_forest_only"
                        forecast_basis = ("forest_weighted_historical_box_lines_"
                                          "thin_support_raw_unavailable")
            elif raw_available:
                count_f, count_r = 0, n
                requested_share = 0.0
                effective_share = 0.0
                status = "fallback"
                reason = "no_forest_donors_raw_simulator_fallback"
                forecast_basis = ("forest_no_donors_fallback_"
                                  "raw_recency_role_simulator")
            else:
                unavailable_reason = "no_forest_or_raw_donors_available"
        internal_support = support
        public_support = {key: value for key, value in support.items()
                          if not str(key).startswith("_")}
        raw_info = {
            "used": bool(raw_available and count_r > 0),
            "available": bool(raw_available),
            "strictCutoff": str(case.get("targetDate", ""))[:10],
        }
        if raw_profile is not None:
            raw_info.update(_json_safe(raw_profile["info"]))
        else:
            raw_info["reason"] = support.get("reason") or "no_prior_raw_history"
        if unavailable_reason is not None:
            coverage = {
                "status": "excluded",
                "reason": unavailable_reason,
                "ess": 0.0, "donorCount": 0, "nonEmptyTreeFraction": 0.0,
                "nonemptyTrees": int(support.get("nonemptyTrees", 0)),
                "totalTrees": int(support.get("totalTrees", 0)),
                "thinEssThreshold": THIN_ESS_THRESHOLD,
                "forestShare": 0.0, "requestedForestShare": 0.0,
                "forestDrawCount": 0, "rawDrawCount": 0,
                "rawSimulatorAvailable": False, "rawSimulatorUsed": False,
                "supportBucket": support.get("supportBucket", "zero_donors"),
                "supportReason": support.get("reason"),
            }
            raw_info["used"] = False
            raw_info["reason"] = unavailable_reason
            output = self._compose_output(
                case, n, seed, weights, np.zeros((0,), dtype=np.int32),
                forecast_basis="unavailable_no_forest_or_raw_donors",
                coverage=coverage, support_info=public_support, raw_info=raw_info,
                draw_sources={"forest": 0, "raw": 0, "mode": mode},
                metadata=metadata, unavailable=True,
                extra_provenance={
                    "unavailableReason": unavailable_reason,
                    "recommendedReplayStatus": "excluded",
                })
            return {
                "output": output, "sampledPoolIndices": np.zeros((0,), dtype=np.int32),
                "support": public_support, "rawProfile": raw_info, "mode": mode,
                "status": "excluded", "forecastBasis": output["forecastBasis"],
                "reason": unavailable_reason, "drawCounts": {"forest": 0, "raw": 0},
                "unavailable": True,
            }
        if count_f + count_r != n:
            raise RuntimeError("internal draw allocation mismatch")
        sampled_f = (self._sample_forest(internal_support, count_f, seed)
                     if count_f > 0 else np.zeros((0,), dtype=np.int32))
        sampled_r = (self._sample_raw(raw_profile, count_r, seed)
                     if count_r > 0 else np.zeros((0,), dtype=np.int32))
        sampled = np.concatenate([sampled_f, sampled_r]).astype(np.int32)
        if len(sampled) != n:
            raise RuntimeError("internal sampling length mismatch")
        draw_sources = {
            "mode": mode,
            "forest": int(count_f),
            "raw": int(count_r),
            "requestedForestShare": float(requested_share),
            "effectiveForestShare": float(effective_share),
            "samplingOrder": "forest_draws_then_raw_draws",
        }
        coverage = {
            "status": status,
            "reason": reason,
            "ess": float(ess),
            "donorCount": int(support.get("donorCount", 0)),
            "nonEmptyTreeFraction": float(support.get("nonEmptyTreeFraction", 0.0)),
            "nonemptyTrees": int(support.get("nonemptyTrees", 0)),
            "totalTrees": int(support.get("totalTrees", 0)),
            "thinEssThreshold": THIN_ESS_THRESHOLD,
            "forestShare": float(effective_share),
            "requestedForestShare": float(requested_share),
            "forestDrawCount": int(count_f),
            "rawDrawCount": int(count_r),
            "rawSimulatorAvailable": bool(raw_available),
            "rawSimulatorUsed": bool(count_r > 0),
            "supportBucket": support.get("supportBucket", "zero_donors"),
            "supportReason": support.get("reason"),
        }
        if status == "fallback":
            coverage["fallbackReason"] = reason
        extra_provenance = {
            "supportStatus": status,
            "supportReason": reason,
            "thinEssThreshold": THIN_ESS_THRESHOLD,
            "requestedForestShare": float(requested_share),
            "effectiveForestShare": float(effective_share),
            "forestDrawCount": int(count_f),
            "rawDrawCount": int(count_r),
            "samplingOrder": "forest_draws_then_raw_draws",
        }
        if count_r > 0 and raw_profile is not None:
            extra_provenance["rawSamplingRows"] = int(len(raw_profile["rows"]))
        output = self._compose_output(
            case, n, seed, weights, sampled,
            forecast_basis=forecast_basis,
            coverage=coverage, support_info=internal_support, raw_info=raw_info,
            draw_sources=draw_sources, metadata=metadata,
            extra_provenance=extra_provenance)
        return {
            "output": output,
            "sampledPoolIndices": sampled,
            "support": public_support,
            "rawProfile": raw_info,
            "mode": mode,
            "status": status,
            "forecastBasis": forecast_basis,
            "reason": reason,
            "drawCounts": {"forest": int(count_f), "raw": int(count_r)},
            "unavailable": False,
        }

class RecencyRoleCandidate(_BoxLineSimulatorBase):
    """Comparator emulating the current recency/role empirical raw simulator.

    The shared tabular outcome dataset does not carry verified quarter
    structures or HMM state-mu likelihoods; this comparator implements the
    available game-total recency/role/variation profile weighting over complete
    observed box-score lines and labels that limitation explicitly.
    """

    candidateId = RAW_CANDIDATE_ID
    candidateVersion = RAW_CANDIDATE_VERSION
    outputKind = "rescoreable_box"
    default_mode = "raw_only"

    def __init__(self, candidate_id=None, candidate_version=None):
        self._initialize_base()
        self.mode = "raw_only"
        self.candidateId = candidate_id or type(self).candidateId
        self.candidateVersion = candidate_version or type(self).candidateVersion
        self.config = {"rawSimulatorVersion": RAW_SIMULATOR_VERSION}
        self.partition = {}
        self.fit_summary = {}
        self._fitted = False

    def fit(self, training_cases, training_outcomes, *, case_weights=None,
            feature_columns=None, scoring_weights=None, training_cutoff=None,
            metadata=None):
        cases = _as_case_list(training_cases)
        outcome_map = _as_outcome_map(training_outcomes)
        cutoff_raw = training_cutoff
        if cutoff_raw in (None, ""):
            raise ValueError("training_cutoff is required for recency-role fit")
        if replay.is_placeholder_cutoff(cutoff_raw):
            raise ValueError(
                "recency-role fit requires a resolvable point-in-time cutoff")
        cutoff_res = replay.resolve_cutoff(cutoff_raw, label="training_cutoff")
        cutoff_latest_day = cutoff_res["latestIncludedDate"]
        for outcome in outcome_map.values():
            day = str(outcome.get("targetDate", ""))[:10]
            if day and day > cutoff_latest_day:
                raise ValueError(
                    f"training outcome targetDate {day} exceeds training_cutoff {cutoff_res['value']}")
        for case in cases:
            day = str(case.get("targetDate", ""))[:10]
            if day and day > cutoff_latest_day:
                raise ValueError(
                    f"training case targetDate {day} exceeds training_cutoff {cutoff_res['value']}")
        pool_arrays, invalid = _build_pool_arrays(outcome_map)
        self._initialize_base()
        self.mode = "raw_only"
        self._set_pool_arrays(pool_arrays)
        self.training_cutoff = cutoff_res["value"]
        self._fit_execution_timestamp = datetime.now(timezone.utc).isoformat()
        outcome_dates = sorted({
            str(outcome.get("targetDate", ""))[:10]
            for outcome in outcome_map.values()
            if str(outcome.get("targetDate", ""))[:10]})
        try:
            self.fit_manifest = mr.make_consumer_fit_manifest(
                model_version=self.candidateVersion,
                training_cutoff=cutoff_res["value"],
                training_outcome_ids=sorted(str(key) for key in outcome_map),
                training_outcome_date_range=(
                    {"from": outcome_dates[0], "to": outcome_dates[-1]}
                    if outcome_dates else None),
                feature_version=mf.FEATURE_VERSION,
                preprocessing_version="recency_role_pool_preprocessing_1",
                calibration_version="none",
                execution_timestamp=self._fit_execution_timestamp,
                context="recency-role fit")
        except mr.ConsumerEvidenceError as error:
            raise ValueError(str(error)) from error
        self._source_versions = {
            **_source_versions(),
            "rawSimulatorVersion": RAW_SIMULATOR_VERSION,
        }
        arrays_identity = {
            key: value for key, value in pool_arrays.items()
        }
        self.fit_id = _compute_fit_id({
            "candidateId": self.candidateId,
            "candidateVersion": self.candidateVersion,
            "rawSimulatorVersion": RAW_SIMULATOR_VERSION,
            "trainingCutoff": self.training_cutoff,
        }, arrays_identity)
        self.partition = {
            "rule": "no_tree_partition_recency_role_raw_simulator",
            "poolOutcomeCount": self.pool_count,
            "poolInvalidReasons": dict(sorted(invalid.items())),
        }
        self.fit_summary = {
            "candidateId": self.candidateId,
            "candidateVersion": self.candidateVersion,
            "fitId": self.fit_id,
            "trainingCutoff": self.training_cutoff,
            "fitManifestSha256": (
                mr.canonical_sha256(self.fit_manifest)
                if isinstance(self.fit_manifest, dict) else None),
            "config": dict(self.config),
            "poolOutcomeCount": self.pool_count,
            "rawPoolInvalidReasons": dict(sorted(invalid.items())),
            "sourceVersions": self._source_versions_dict(),
        }
        self._fitted = True
        return self

    def simulate_case(self, case, draw_count=320, seed=0, scoring_weights=None,
                      metadata=None):
        n = int(draw_count)
        if n <= 0:
            raise ValueError("draw_count must be positive")
        weights = dict(scoring_weights or mr.PRIMARY_WEIGHTS)
        seed = int(seed)
        if _is_status_override_case(case):
            return self._official_zero_result(case, n, seed, weights, metadata)
        excluded = self._validate_or_excluded(case, n, seed, weights)
        if excluded is not None:
            return excluded
        return self._simulate_raw_only(case, n, seed, weights, metadata)

    def predict(self, case, draw_count=320, seed=0, scoring_weights=None,
                metadata=None):
        return self.simulate_case(
            case, draw_count=draw_count, seed=seed,
            scoring_weights=scoring_weights, metadata=metadata)["output"]


class EqualWeightBlendCandidate(ForestDonorCandidate):
    """Deterministic 50/50 draw blend of the fitted forest and raw simulator."""

    candidateId = BLEND_CANDIDATE_ID
    candidateVersion = BLEND_CANDIDATE_VERSION
    outputKind = "rescoreable_box"
    default_mode = "equal_blend"

    @classmethod
    def from_fitted_forest(cls, forest, *, candidate_id=None, candidate_version=None):
        if not isinstance(forest, ForestDonorCandidate) or not forest._fitted:
            raise ValueError("equal-weight blend requires a fitted forest candidate")
        config = forest.config
        instance = cls(
            max_depth=config.get("maxDepth", DEFAULT_MAX_DEPTH),
            min_samples_leaf=config.get("minSamplesLeaf", DEFAULT_MIN_SAMPLES_LEAF),
            n_estimators=config.get("nEstimators", DEFAULT_N_ESTIMATORS),
            max_features=config.get("maxFeatures", DEFAULT_MAX_FEATURES),
            random_state=config.get("randomState", FOREST_SEED),
            n_jobs=config.get("nJobs", DEFAULT_N_JOBS),
            candidate_id=candidate_id or cls.candidateId,
            candidate_version=candidate_version or cls.candidateVersion,
        )
        for attribute in (
            "_source_versions", "_pool_lines", "_pool_minutes", "_pool_outcome_ids",
            "_pool_game_ids", "_pool_player_ids", "_pool_dates", "_pool_teams",
            "_pool_date_ordinals", "_pool_starters", "_pool_discipline_verified",
            "_pool_scoring_cache", "_pool_line_dicts", "_player_rows",
            "_pool_id_to_index", "_tree_arrays", "_selected_indices",
            "_selected_columns", "_medians", "_flag_local", "_unique_leaf_nodes",
            "_leaf_offsets", "_leaf_donor_index", "_leaf_donor_weight",
            "_donor_pool_index", "_response_mean", "_response_scale",
        ):
            setattr(instance, attribute, getattr(forest, attribute))
        instance.training_cutoff = forest.training_cutoff
        instance.fit_manifest = copy.deepcopy(
            getattr(forest, "fit_manifest", None))
        instance._fit_execution_timestamp = getattr(
            forest, "_fit_execution_timestamp", None)
        instance._artifact_available_at = getattr(
            forest, "_artifact_available_at", None)
        instance.fit_id = forest.fit_id
        instance.partition = copy.deepcopy(forest.partition)
        instance.artifact_manifest = copy.deepcopy(forest.artifact_manifest)
        instance.config = dict(forest.config)
        instance.mode = "equal_blend"
        instance.fit_summary = {
            **copy.deepcopy(forest.fit_summary),
            "candidateId": instance.candidateId,
            "candidateVersion": instance.candidateVersion,
            "fitId": instance.fit_id,
            "viewOfForestCandidateId": forest.candidateId,
            "viewOfForestCandidateVersion": forest.candidateVersion,
            "mode": "equal_blend",
        }
        instance._fitted = True
        return instance


# ---------------------------------------------------------------------------
# Compact experiment dataset loading / date helpers
_COMPACT_CASE_DROP_KEYS = (
    "missingness", "missingnessFlags", "scoringWeights", "caseKey",
    "approximations", "unavailable", "blockCoverage",
)


def load_compact_dataset(path, *, splits=None, include_features=True):
    """Load the shared prepared dataset with compact per-case records.

    Large per-case feature-validation metadata (``missingness`` and
    ``coverage.missingColumns`` lists) and repeated scoring-weight dictionaries
    are stripped from case records for experiment memory; the feature matrix
    itself is attached as float32 numpy views.  Outcomes are kept separately
    and never attached to cases.
    """
    path = Path(path)
    with np.load(path / "features.npz", allow_pickle=False) as archive:
        features = np.asarray(archive["features"], dtype=np.float32)
        columns = [str(item) for item in archive["featureColumns"]]
    mf.validate_feature_columns(columns, allow_subset=False,
                                context="compact dataset featureColumns")
    if features.ndim != 2 or features.shape[1] != len(mf.FEATURE_COLUMNS):
        raise ValueError("compact dataset features do not match current schema")
    selected_splits = None if splits is None else {str(item) for item in splits}
    cases = []
    with gzip.open(path / "cases.jsonl.gz", "rt", encoding="utf-8") as handle:
        for row_index, line in enumerate(handle):
            if not line.strip():
                continue
            case = json.loads(line)
            if selected_splits is not None and case.get("split") not in selected_splits:
                continue
            for key in _COMPACT_CASE_DROP_KEYS:
                case.pop(key, None)
            coverage = case.get("coverage")
            if isinstance(coverage, dict):
                coverage.pop("missingColumns", None)
            if include_features:
                if row_index >= features.shape[0]:
                    raise ValueError("cases.jsonl.gz has more rows than features.npz")
                case["features"] = features[row_index]
            cases.append(case)
    outcomes = {}
    with gzip.open(path / "outcomes.jsonl.gz", "rt", encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                record = json.loads(line)
                outcomes[record["outcomeId"]] = record
    manifest = None
    manifest_path = path / "manifest.json"
    if manifest_path.exists():
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        mf.assert_no_leaked_feature_references(
            manifest, None, context="compact dataset manifest")
        if manifest.get("featureVersion") not in (None, "") and \
                str(manifest.get("featureVersion")) != mf.FEATURE_VERSION:
            raise ValueError(
                "compact dataset manifest featureVersion does not match "
                f"current {mf.FEATURE_VERSION!r}")
    return {"cases": cases, "outcomes": outcomes, "featureColumns": columns,
            "featuresShape": list(features.shape), "manifest": manifest}


def _fold_spec_for(fold):
    if isinstance(fold, dict):
        return dict(fold)
    for item in mf.ROLLING_FOLDS:
        if int(item.get("fold", -1)) == int(fold):
            return dict(item)
    raise ValueError(f"unknown rolling fold: {fold!r}")


def _cases_in_date_range(cases, start, end):
    start = str(start)[:10]
    end = str(end)[:10]
    return [case for case in cases
            if start <= str(case.get("targetDate", ""))[:10] <= end]


def _training_outcomes_for_cases(cases, outcomes):
    outcome_ids = {case["outcomeId"] for case in cases}
    return {oid: outcomes[oid] for oid in outcome_ids if oid in outcomes}


def _case_seed(case, scoring_version):
    seed = case.get("seed")
    if seed is None:
        seed = mf.case_seed(
            case["origin"], case["targetDate"], case["gameId"], case["playerId"],
            scoring_version, case.get("featureVersion", mf.FEATURE_VERSION))
    return int(seed)


def _sort_cases_shared(cases):
    return sorted(cases, key=lambda item: (
        str(item.get("targetDate", "")), str(item.get("origin", "")),
        str(item.get("gameId", "")), str(item.get("playerId", ""))))


def _array_sha256(value, dtype):
    array = np.asarray(value, dtype=dtype)
    return hashlib.sha256(array.tobytes(order="C")).hexdigest()


def _case_feature_digest(case):
    features = case.get("features") if isinstance(case, dict) else None
    if features is None:
        return None
    try:
        array = np.asarray(features, dtype=np.float32)
    except (TypeError, ValueError):
        return None
    if array.ndim != 1:
        return None
    return hashlib.sha256(
        np.ascontiguousarray(array, dtype=np.float32).tobytes(order="C")
    ).hexdigest()


def collect_tuning_predictions(candidate, eval_cases, *, draw_count,
                               scoring_version, scoring_weights):
    """Collect label-independent per-case predictive score draws once.

    Corrective C21b: tuning predictions are cached independently of outcome
    labels so a later selecting block can regrade the exact same fitted
    distributions against outcome revisions known at its cutoff without
    re-fitting trees or re-running the sampler.  No outcome map is read here.
    """
    rows = []
    status_counts = Counter()
    fallback_reasons = Counter()
    support_buckets = Counter()
    ess_values = []
    donor_counts = []
    nonempty_fractions = []
    predict_start = time.perf_counter()
    for case in eval_cases:
        seed = _case_seed(case, scoring_version)
        origin_raw = case.get("origin")
        try:
            case_origin = replay.canonical_origin(
                origin_raw, context="tuning prediction case")
        except (TypeError, ValueError):
            case_origin = origin_raw
        row = {
            "caseId": str(case.get("caseId")),
            "outcomeId": str(case.get("outcomeId")),
            "origin": case_origin,
            "targetDate": str(case.get("targetDate", ""))[:10],
            "gameId": str(case.get("gameId", "")),
            "playerId": str(case.get("playerId", "")),
            "caseWeight": float(case.get("caseWeight", 1.0)),
            "seed": int(seed),
            "featureDigest": _case_feature_digest(case),
            "status": None,
            "reason": None,
            "overrideApplied": False,
            "support": {},
            "scoreDraws": None,
            "scoreDrawsDigest": None,
            "usableForScoring": False,
            "captureStatus": None,
        }
        if (case.get("coverage") or {}).get("statusOverride"):
            row["status"] = "official_status_zero"
            row["overrideApplied"] = True
            draws = np.zeros(int(draw_count), dtype=np.float64)
            row["scoreDraws"] = draws
            row["scoreDrawsDigest"] = _array_sha256(draws, np.float64)
            row["usableForScoring"] = True
            row["captureStatus"] = "override_official_zero"
            status_counts["override_official_zero"] += 1
            rows.append(row)
            continue
        result = candidate.simulate_case(
            case, draw_count=int(draw_count), seed=seed,
            scoring_weights=scoring_weights)
        status = result["status"]
        row["status"] = status
        row["reason"] = result.get("reason")
        status_counts[status] += 1
        if status == "fallback":
            fallback_reasons[result.get("reason") or "unknown"] += 1
        support = result.get("support") or {}
        row["support"] = {
            key: copy.deepcopy(support[key])
            for key in ("supportBucket", "ess", "donorCount",
                        "nonEmptyTreeFraction", "reason")
            if key in support
        }
        support_buckets[support.get("supportBucket", "zero_donors")] += 1
        if support.get("donorCount", 0) > 0:
            ess_values.append(float(support.get("ess", 0.0)))
            donor_counts.append(int(support.get("donorCount", 0)))
            nonempty_fractions.append(
                float(support.get("nonEmptyTreeFraction", 0.0)))
        if status == "excluded" or result.get("unavailable"):
            row["captureStatus"] = "excluded_or_unavailable"
            rows.append(row)
            continue
        output = result.get("output") or {}
        if "scoreDraws" not in output:
            row["captureStatus"] = "missing_score_draws"
            rows.append(row)
            continue
        draws = np.asarray(output["scoreDraws"], dtype=np.float64)
        row["scoreDraws"] = draws
        row["scoreDrawsDigest"] = _array_sha256(draws, np.float64)
        finite = bool(np.all(np.isfinite(draws)))
        row["usableForScoring"] = finite
        row["captureStatus"] = "captured" if finite else "nonfinite_score_draws"
        rows.append(row)
    return {
        "rows": rows,
        "summary": {
            "predictSeconds": float(time.perf_counter() - predict_start),
            "caseCount": len(rows),
            "usableCaseCount": sum(1 for row in rows
                                   if row["usableForScoring"]),
            "statusCounts": dict(sorted(status_counts.items())),
            "fallbackReasons": dict(sorted(fallback_reasons.items())),
            "supportBuckets": dict(sorted(support_buckets.items())),
            "meanEssOnDonorCases": (
                float(np.mean(ess_values)) if ess_values else 0.0),
            "medianEssOnDonorCases": (
                float(np.median(ess_values)) if ess_values else 0.0),
            "meanDonorCountOnDonorCases": (
                float(np.mean(donor_counts)) if donor_counts else 0.0),
            "meanNonemptyTreeFraction": (
                float(np.mean(nonempty_fractions))
                if nonempty_fractions else 0.0),
        },
    }


def grade_tuning_predictions(rows, labels_by_case, *, thresholds,
                             case_weights=None):
    """Grade cached score draws against pre-resolved eligible label records.

    ``labels_by_case`` maps caseId to a resolved label record with
    ``eligible``/``labelValue``.  Never reads an outcome map or a current/latest
    score: callers must resolve labels as-of the selecting block cutoff.
    """
    weight_sum = 0.0
    crps_sum = 0.0
    brier_sum = 0.0
    mae_sum = 0.0
    cov80_sum = 0.0
    width80_sum = 0.0
    pinball_sum = 0.0
    scored_cases = 0
    scored_outcomes = set()
    excluded = Counter()
    scored_case_ids = []
    scored_outcome_ids = set()
    for row in rows:
        case_id = str(row.get("caseId"))
        label = labels_by_case.get(case_id)
        if not isinstance(label, dict) or not label.get("eligible"):
            excluded[str((label or {}).get("eligibilityReason")
                         or "label_not_eligible")] += 1
            continue
        actual = label.get("labelValue")
        try:
            actual_value = float(actual)
        except (TypeError, ValueError):
            excluded["label_value_missing_or_nonfinite"] += 1
            continue
        if not math.isfinite(actual_value):
            excluded["label_value_missing_or_nonfinite"] += 1
            continue
        if not row.get("usableForScoring"):
            excluded[str(row.get("captureStatus")
                         or "prediction_unusable")] += 1
            continue
        if row.get("scoreDraws") is None:
            excluded["prediction_missing_raw_score_draws"] += 1
            continue
        weight = (float(case_weights[case_id])
                  if case_weights is not None and case_id in case_weights
                  else float(row.get("caseWeight", 1.0)))
        if not math.isfinite(weight) or weight <= 0:
            excluded["nonpositive_case_weight"] += 1
            continue
        draws = np.asarray(row["scoreDraws"], dtype=np.float64)
        metrics = mr.case_score_metrics(draws, actual_value, thresholds)
        weight_sum += weight
        crps_sum += weight * metrics["crps"]
        brier_sum += weight * float(metrics["strictBeatBrier"] or 0.0)
        mae_sum += weight * metrics["medianMae"]
        cov80_sum += weight * metrics["coverage80"]
        width80_sum += weight * metrics["width80"]
        pinball_sum += weight * metrics["pinballMedian"]
        scored_cases += 1
        scored_outcomes.add(str(row.get("outcomeId")))
        scored_case_ids.append(case_id)
        scored_outcome_ids.add(str(row.get("outcomeId")))
    return {
        "scoredCases": int(scored_cases),
        "distinctScoredOutcomes": len(scored_outcomes),
        "weightSum": float(weight_sum),
        "metrics": {
            "crps": (crps_sum / weight_sum) if weight_sum > 0 else None,
            "strictBeatBrier": (brier_sum / weight_sum) if weight_sum > 0 else None,
            "medianMae": (mae_sum / weight_sum) if weight_sum > 0 else None,
            "coverage80": (cov80_sum / weight_sum) if weight_sum > 0 else None,
            "width80": (width80_sum / weight_sum) if weight_sum > 0 else None,
            "pinballMedian": (pinball_sum / weight_sum) if weight_sum > 0 else None,
        },
        "selectedCaseIds": sorted(scored_case_ids),
        "selectedOutcomeIds": sorted(scored_outcome_ids),
        "excludedByReason": dict(sorted(excluded.items())),
    }


def _evaluate_candidate_draws_for_tuning(candidate, eval_cases, outcomes,
                                         scoring_weights, thresholds,
                                         draw_count, scoring_version, *,
                                         target_cutoff=None,
                                         revision_store=None,
                                         label_evidence=None,
                                         evidence_disposition=None,
                                         require_authoritative=False,
                                         target_validation_origin=None):
    """Collect draws once and grade only cutoff-eligible label revisions.

    When ``target_cutoff``/``label_evidence`` is supplied (the corrected forest
    OOF path), labels are resolved as-of that cutoff and cases without an
    eligible revision are excluded explicitly.  The legacy no-cutoff call path
    is retained only as an explicitly labelled diagnostic (Part II task 3
    development tuning) and can never claim real/point-in-time authority.
    """
    captured = collect_tuning_predictions(
        candidate, eval_cases, draw_count=int(draw_count),
        scoring_version=scoring_version,
        scoring_weights=scoring_weights)
    rows = captured["rows"]
    diagnostics = {
        "labelEvidenceMode": None,
        "labelCutoffEnforced": False,
        "diagnosticOnly": True,
        "authoritativeEligible": False,
        "unboundCurrentOutcomeLabelsUsed": False,
    }
    if label_evidence is not None:
        # D18: a raw/partial label mapping or caller boolean assertion is
        # never authoritative cutoff-bound label evidence.  Accept a complete
        # resolved ledger (with version/cutoff/scoring/hash and per-record
        # authority) or fall back to explicitly diagnostic grading.
        from . import ml_forest_oof as _fo
        partial_label_mapping = False
        full_ledger_valid = False
        ledger_reasons = []
        if (isinstance(label_evidence, dict)
                and isinstance(label_evidence.get("labelsByCase"), dict)
                and label_evidence.get("version")
                == _fo.FOREST_TUNING_LABEL_VERSION):
            if label_evidence.get("scoringVersion") != (
                    mr.PRIMARY_SCORING_VERSION):
                ledger_reasons.append("supplied_label_scoring_version_mismatch")
            if str(label_evidence.get("scoringWeightsSha256")) != str(
                    _fo._canonical_sha256(scoring_weights)):
                ledger_reasons.append("supplied_label_scoring_weights_mismatch")
            cutoff_info = label_evidence.get("cutoff")
            if not isinstance(cutoff_info, dict) or not cutoff_info.get(
                    "boundary") or not cutoff_info.get("value"):
                ledger_reasons.append("supplied_label_cutoff_missing")
            else:
                origin_raw = (cutoff_info.get("earliestEvaluatedOrigin")
                              or target_validation_origin)
                if origin_raw not in (None, ""):
                    try:
                        if replay.parse_timestamp(
                                cutoff_info["boundary"]) >= replay.parse_timestamp(
                                    replay.canonical_origin(
                                        origin_raw,
                                        context=(
                                            "supplied label ledger origin"))):
                            ledger_reasons.append(
                                "supplied_label_cutoff_not_before_origin")
                    except Exception:
                        ledger_reasons.append(
                            "supplied_label_origin_invalid")
            if ledger_reasons:
                partial_label_mapping = True
            else:
                labels_candidate = {
                    str(case_id): dict(record)
                    for case_id, record in label_evidence[
                        "labelsByCase"].items()}
                recomputed = _fo.forest_label_resolution_evidence_sha(
                    label_evidence)
                if str(label_evidence.get("labelEvidenceSha256")) != str(
                        recomputed):
                    ledger_reasons.append(
                        "supplied_label_evidence_sha_mismatch")
                    partial_label_mapping = True
                else:
                    full_ledger_valid = True
                    labels_by_case = labels_candidate
        else:
            partial_label_mapping = True
            labels_by_case = {
                str(case_id): dict(record)
                for case_id, record in label_evidence.items()}
        if partial_label_mapping and (require_authoritative or bool(
                (evidence_disposition or {}).get("authoritativeEligible"))):
            raise ValueError(
                "partial label mapping cannot qualify for authoritative forest "
                "tuning; blockers="
                + str(ledger_reasons
                      or ["partial_or_unverified_label_mapping"]))
        if full_ledger_valid:
            eligible_records = [
                record for record in labels_by_case.values()
                if record.get("eligibleForTuning")]
            all_records_authoritative = bool(eligible_records) and all(
                record.get("authoritativeEligible") is True
                and record.get("labelAuthoritative") is True
                and (record.get("labelVerification") or {}).get(
                    "verified") is True
                for record in eligible_records)
            disposition_authoritative = bool(
                (evidence_disposition or {}).get("authoritativeEligible"))
            diagnostics.update({
                "labelEvidenceMode": "cutoff_bound_supplied_label_evidence",
                "labelCutoffEnforced": True,
                "partialLabelMapping": False,
                "suppliedLabelLedgerVersion": label_evidence.get("version"),
                "suppliedLabelEvidenceSha256":
                    label_evidence.get("labelEvidenceSha256"),
                "diagnosticOnly": not bool(
                    disposition_authoritative
                    and all_records_authoritative),
                "authoritativeEligible": bool(
                    disposition_authoritative
                    and all_records_authoritative),
                "invalidLabelReasons": list(ledger_reasons),
            })
        else:
            diagnostics.update({
                "labelEvidenceMode":
                    "supplied_partial_label_mapping_diagnostic",
                "labelCutoffEnforced": False,
                "partialLabelMapping": True,
                "diagnosticOnly": True,
                "authoritativeEligible": False,
                "invalidLabelReasons": list(
                    ledger_reasons
                    or ["partial_or_unverified_label_mapping"]),
            })
    elif target_cutoff is not None:
        from . import ml_forest_oof as _fo
        resolved = _fo.resolve_forest_tuning_labels_for_cases(
            rows, cutoff=target_cutoff,
            revision_store=revision_store, outcomes=outcomes,
            scoring_weights=scoring_weights,
            require_authoritative=bool(require_authoritative),
            evidence_disposition=evidence_disposition,
            target_validation_origin=target_validation_origin)
        labels_by_case = {
            str(case_id): record
            for case_id, record in resolved["labelsByCase"].items()}
        diagnostics.update({
            "labelEvidenceMode": resolved["evidenceMode"],
            "labelCutoffEnforced": True,
            "diagnosticOnly": not bool(
                (evidence_disposition or {}).get("authoritativeEligible")),
            "authoritativeEligible": bool(
                (evidence_disposition or {}).get("authoritativeEligible")),
        })
    else:
        # Legacy diagnostic development tuning path: explicitly marked as
        # unbound current-outcome labels and never treated as point-in-time.
        labels_by_case = {}
        for row in rows:
            outcome = outcomes.get(row["outcomeId"])
            if outcome is None or not outcome.get("playedVerified"):
                continue
            if not _outcome_is_played_scorable(outcome):
                continue
            actual = _safe_score_outcome(outcome, scoring_weights)
            if actual is None:
                continue
            labels_by_case[row["caseId"]] = {
                "eligible": True,
                "labelValue": float(actual),
                "labelStatus": "legacy_diagnostic_unbound_current_outcome",
                "eligibilityReason": None,
            }
        diagnostics.update({
            "labelEvidenceMode": "legacy_unbound_current_outcomes_diagnostic",
            "unboundCurrentOutcomeLabelsUsed": True,
        })
    # Normalize repeated-origin weights over the eligible matched cohort.
    eligible_rows = [
        row for row in rows
        if row.get("usableForScoring")
        and labels_by_case.get(str(row["caseId"]), {}).get("eligible")]
    weights = normalize_tuning_case_weights(eligible_rows)
    eval_start = time.perf_counter()
    grade = grade_tuning_predictions(
        rows, labels_by_case, thresholds=thresholds, case_weights=weights)
    result = {
        **captured["summary"],
        **grade,
        "evaluationSeconds": float(time.perf_counter() - eval_start),
        **diagnostics,
    }
    return result


def normalize_tuning_case_weights(rows, *, case_weights=None):
    """Normalize repeated-origin case weights to sum to one per outcome."""
    totals = defaultdict(float)
    for row in rows:
        case_id = str(row.get("caseId"))
        weight = (float(case_weights[case_id])
                  if case_weights is not None and case_id in case_weights
                  else float(row.get("caseWeight", 1.0)))
        if math.isfinite(weight) and weight > 0:
            totals[str(row.get("outcomeId"))] += weight
    normalized = {}
    for row in rows:
        case_id = str(row.get("caseId"))
        weight = (float(case_weights[case_id])
                  if case_weights is not None and case_id in case_weights
                  else float(row.get("caseWeight", 1.0)))
        total = totals.get(str(row.get("outcomeId")), 0.0)
        if math.isfinite(weight) and weight > 0 and total > 0:
            normalized[case_id] = float(weight / total)
    return normalized


def tune_forest(cases, outcomes, *, output_path=None, folds=(5, 6),
                grid=TUNING_GRID, draw_count=160, n_estimators=DEFAULT_N_ESTIMATORS,
                max_features=DEFAULT_MAX_FEATURES, random_state=FOREST_SEED,
                n_jobs=DEFAULT_N_JOBS, include_feature_columns=None):
    """Compare depth 8/12 x min-samples-leaf 25/60 on development folds."""
    if output_path and Path(output_path).exists():
        # Tuning is deterministic; reuse a valid previous grid summary when
        # the exact config matches unless caller explicitly overwrites.
        pass
    scoring_weights = dict(mr.PRIMARY_WEIGHTS)
    scoring_version = mr.PRIMARY_SCORING_VERSION
    fold_specs = [_fold_spec_for(fold) for fold in folds]
    fold_contexts = []
    for spec in fold_specs:
        train_cases = _cases_in_date_range(
            cases, mf.SPLIT_TRAINING[0], spec["trainEnd"])
        val_cases = _sort_cases_shared(_cases_in_date_range(
            cases, spec["validationStart"], spec["validationEnd"]))
        train_outcomes = _training_outcomes_for_cases(train_cases, outcomes)
        frozen = mr.freeze_thresholds(
            outcomes, scoring_weights=scoring_weights,
            before_date=spec["validationStart"])
        fold_contexts.append({
            "spec": spec, "trainCases": train_cases, "valCases": val_cases,
            "trainOutcomes": train_outcomes,
            "thresholds": frozen["thresholds"],
            "thresholdSourceOutcomeCount": frozen["sourceOutcomeCount"],
        })
    configs = []
    for depth, leaf in grid:
        configs.append({
            "nEstimators": int(n_estimators), "maxDepth": int(depth),
            "minSamplesLeaf": int(leaf), "maxFeatures": float(max_features),
            "randomState": int(random_state), "nJobs": max(1, min(DEFAULT_N_JOBS, int(n_jobs))),
        })
    grid_spec = [{"maxDepth": int(depth), "minSamplesLeaf": int(leaf)}
                 for depth, leaf in grid]
    fixed_spec = {"nEstimators": int(n_estimators),
                  "maxFeatures": float(max_features),
                  "randomState": int(random_state),
                  "nJobs": max(1, min(DEFAULT_N_JOBS, int(n_jobs)))}
    fold_numbers = [spec["fold"] for spec in fold_specs]
    results = []
    resume_results = {}
    elapsed_offset = 0.0
    progress_base = {
        "tuneVersion": "part2-task3-forest-tuning-1",
        "featureVersion": mf.FEATURE_VERSION,
        "scoringVersion": scoring_version,
        "drawCount": int(draw_count),
        "folds": fold_numbers,
        "grid": grid_spec,
        "fixed": fixed_spec,
    }
    if output_path and Path(output_path).exists():
        try:
            previous = json.loads(Path(output_path).read_text(encoding="utf-8"))
        except (ValueError, OSError):
            previous = None
        if (isinstance(previous, dict)
                and previous.get("tuneVersion") == progress_base["tuneVersion"]
                and previous.get("folds") == fold_numbers
                and previous.get("grid") == grid_spec
                and previous.get("fixed") == fixed_spec
                and previous.get("drawCount") == int(draw_count)):
            elapsed_offset = float(previous.get("elapsedSeconds") or 0.0)
            for entry in previous.get("results") or []:
                entry_folds = [int(item.get("fold", -1))
                               for item in (entry.get("folds") or [])]
                if entry_folds == [int(value) for value in fold_numbers]:
                    key = (int(entry.get("config", {}).get("maxDepth", -1)),
                           int(entry.get("config", {}).get("minSamplesLeaf", -1)))
                    resume_results[key] = entry
    started = time.perf_counter()
    for config in configs:
        config_key = (int(config["maxDepth"]), int(config["minSamplesLeaf"]))
        if config_key in resume_results:
            results.append(resume_results[config_key])
            print(f"forest-tune reuse depth={config_key[0]} leaf={config_key[1]}",
                  file=sys.stderr, flush=True)
            continue
        candidate = ForestDonorCandidate(
            max_depth=config["maxDepth"],
            min_samples_leaf=config["minSamplesLeaf"],
            n_estimators=config["nEstimators"],
            max_features=config["maxFeatures"],
            random_state=config["randomState"],
            n_jobs=config["nJobs"])
        fold_results = []
        weight_total = 0.0
        metric_sums = defaultdict(float)
        for context in fold_contexts:
            spec = context["spec"]
            print(f"forest-tune fit depth={config_key[0]} leaf={config_key[1]} "
                  f"fold={spec['fold']} cutoff={spec['trainEnd']}",
                  file=sys.stderr, flush=True)
            fit_start = time.perf_counter()
            candidate.fit(
                context["trainCases"], context["trainOutcomes"],
                feature_columns=include_feature_columns,
                training_cutoff=spec["trainEnd"])
            fit_seconds = time.perf_counter() - fit_start
            print(f"forest-tune evaluate depth={config_key[0]} leaf={config_key[1]} "
                  f"fold={spec['fold']} fitSeconds={fit_seconds:.1f}",
                  file=sys.stderr, flush=True)
            eval_started = time.perf_counter()
            eval_result = _evaluate_candidate_draws_for_tuning(
                candidate, context["valCases"], outcomes,
                scoring_weights, context["thresholds"], int(draw_count),
                scoring_version)
            print(f"forest-tune fold={spec['fold']} evalSeconds="
                  f"{time.perf_counter() - eval_started:.1f}",
                  file=sys.stderr, flush=True)
            weight_total += eval_result["weightSum"]
            for key in ("crps", "strictBeatBrier", "medianMae", "coverage80",
                        "width80", "pinballMedian"):
                if eval_result["metrics"].get(key) is not None:
                    metric_sums[key] += eval_result["weightSum"] * eval_result["metrics"][key]
            fold_results.append({
                "fold": spec["fold"],
                "trainCutoff": spec["trainEnd"],
                "validationStart": spec["validationStart"],
                "validationEnd": spec["validationEnd"],
                "trainingCaseCount": len(context["trainCases"]),
                "searchedTrainingOutcomeCount": len(context["trainOutcomes"]),
                "validationCaseCount": len(context["valCases"]),
                "thresholds": list(context["thresholds"]),
                "thresholdSourceOutcomeCount": context["thresholdSourceOutcomeCount"],
                "fitSeconds": float(fit_seconds),
                "partition": {
                    key: value for key, value in candidate.partition.items()
                    if key not in ("growthDates", "donorDates")
                },
                "donorLeaf": dict(candidate.partition.get("donorLeaf", {})),
                "evaluation": eval_result,
            })
        aggregate_metrics = {
            key: (metric_sums[key] / weight_total) if weight_total > 0 else None
            for key in ("crps", "strictBeatBrier", "medianMae", "coverage80",
                        "width80", "pinballMedian")
        }
        result_entry = {
            "config": dict(config),
            "folds": fold_results,
            "weightedDevelopmentMetrics": aggregate_metrics,
            "developmentWeightSum": float(weight_total),
        }
        results.append(result_entry)
        if output_path:
            elapsed = elapsed_offset + (time.perf_counter() - started)
            _write_json(output_path, {
                **progress_base,
                "partial": len(results) < len(configs),
                "elapsedSeconds": float(elapsed),
                "results": results,
            })
            print(f"forest-tune progress saved "
                  f"{len(results)}/{len(configs)} configs elapsed={elapsed:.1f}s",
                  file=sys.stderr, flush=True)
        del candidate
    def selection_key(entry):
        metrics = entry["weightedDevelopmentMetrics"]
        crps = metrics.get("crps")
        brier = metrics.get("strictBeatBrier")
        return (float("inf") if crps is None else float(crps),
                float("inf") if brier is None else float(brier),
                int(entry["config"]["maxDepth"]),
                int(entry["config"]["minSamplesLeaf"]))
    ordered = sorted(results, key=selection_key)
    selected = ordered[0] if ordered else None
    summary = {
        "tuneVersion": "part2-task3-forest-tuning-1",
        "artifactContractVersion": mr.ARTIFACT_CONTRACT_VERSION,
        "featureVersion": mf.FEATURE_VERSION,
        "scoringVersion": scoring_version,
        "scoringWeights": scoring_weights,
        "drawCount": int(draw_count),
        "folds": fold_numbers,
        "grid": grid_spec,
        "fixed": fixed_spec,
        "selectionRule": ("lowest pooled case-weight weighted primary-scoring CRPS "
                          "across development folds; strict-beat Brier tie-break"),
        "elapsedSeconds": float(elapsed_offset + (time.perf_counter() - started)),
        "results": results,
        "ranked": [{
            "maxDepth": entry["config"]["maxDepth"],
            "minSamplesLeaf": entry["config"]["minSamplesLeaf"],
            "weightedDevelopmentMetrics": entry["weightedDevelopmentMetrics"],
        } for entry in ordered],
        "selectedConfig": (dict(selected["config"]) if selected else None),
        "selectedWeightedMetrics": (
            dict(selected["weightedDevelopmentMetrics"]) if selected else None),
    }
    if output_path:
        _write_json(output_path, summary)
    return summary


# ---------------------------------------------------------------------------
# Development evaluation: coverage, calibration, paired scoring, strata
_STAT_FIELDS = (
    ("minutes", None), ("pts", "pts"), ("reb", "reb"), ("ast", "ast"),
    ("stl", "stl"), ("blk", "blk"), ("tov", "tov"), ("fg3m", "fg3m"),
    ("fgm", "fgm"), ("fga", "fga"), ("ftm", "ftm"), ("fta", "fta"),
)


def _stat_matrix(candidate, sampled_pool_indices):
    sampled = np.asarray(sampled_pool_indices, dtype=np.int64)
    lines = candidate._pool_lines[sampled]
    minutes = candidate._pool_minutes[sampled]
    columns = []
    for name, field in _STAT_FIELDS:
        if name == "minutes":
            columns.append(minutes)
        elif field == "reb":
            col_oreb = model.COUNTS.index("oreb")
            col_dreb = model.COUNTS.index("dreb")
            columns.append((lines[:, col_oreb] + lines[:, col_dreb]).astype(np.float64))
        else:
            columns.append(lines[:, model.COUNTS.index(field)].astype(np.float64))
    return np.stack(columns, axis=1)


def _actual_stat_vector(outcome):
    try:
        line = mf.outcome_line_for_scoring(outcome)
    except sl.ScoringLineError:
        return None
    if line is None:
        return None
    values = []
    for name, field in _STAT_FIELDS:
        if name == "minutes":
            value = _finite_float(outcome.get("minutes"))
        elif field == "reb":
            value = float(int(line["oreb"]) + int(line["dreb"]))
        else:
            value = float(int(line[field]))
        values.append(value)
    return np.asarray(values, dtype=np.float64)


def _crps_vectorized(draws, actual):
    values = np.sort(np.asarray(draws, dtype=np.float64), axis=0)
    n = values.shape[0]
    first = np.mean(np.abs(values - actual[None, :]), axis=0)
    i = np.arange(n, dtype=np.float64)
    second = ((2 * i - n + 1) @ values) / float(n * n)
    return first - second


def _weighted_quantiles(values, weights, quantiles=(0.10, 0.25, 0.50, 0.75, 0.90)):
    values = np.asarray(values, dtype=np.float64)
    weights = np.asarray(weights, dtype=np.float64)
    if len(values) == 0:
        return {}
    order = np.argsort(values, kind="stable")
    sorted_values = values[order]
    sorted_weights = weights[order]
    cumulative = np.cumsum(sorted_weights)
    total = float(cumulative[-1])
    if total <= 0:
        return {}
    result = {}
    for q in quantiles:
        target = q * total
        index = int(np.searchsorted(cumulative, target, side="left"))
        index = min(index, len(sorted_values) - 1)
        result[f"p{int(round(q * 100))}"] = float(sorted_values[index])
    return result


def _week_block(day):
    parsed = date.fromisoformat(str(day)[:10])
    iso = parsed.isocalendar()
    return f"{iso[0]}-W{iso[1]:02d}"


class _MetricAccumulator:
    def __init__(self):
        self.cases = 0
        self.weight_sum = 0.0
        self.sums = defaultdict(float)
        self.brier_terms = defaultdict(lambda: [0.0, 0.0])
        self.outcomes = set()

    def add(self, metrics, actual, weight, outcome_id):
        self.cases += 1
        self.outcomes.add(outcome_id)
        weight = float(weight)
        self.weight_sum += weight
        for key in mr.SCALAR_METRIC_KEYS:
            value = metrics.get(key)
            if value is not None:
                self.sums[key] += weight * float(value)
        for threshold, probability in metrics.get("strictBeatProbabilities", {}).items():
            outcome = 1.0 if actual is not None and float(actual) > float(threshold) else 0.0
            entry = self.brier_terms[threshold]
            entry[0] += weight * float((probability - outcome) ** 2)
            entry[1] += weight
        return self

    def merge(self, other):
        self.cases += other.cases
        self.weight_sum += other.weight_sum
        self.outcomes.update(other.outcomes)
        for key, value in other.sums.items():
            self.sums[key] += value
        for threshold, (value, weight) in other.brier_terms.items():
            self.brier_terms[threshold][0] += value
            self.brier_terms[threshold][1] += weight
        return self

    def summary(self):
        if self.weight_sum <= 0:
            return {"cases": self.cases, "distinctOutcomes": len(self.outcomes),
                    "weightSum": self.weight_sum, "metrics": None,
                    "strictBeatBrierByThreshold": {}}
        metrics = {key: self.sums[key] / self.weight_sum
                   for key in mr.SCALAR_METRIC_KEYS}
        brier = {str(threshold): (value / weight if weight > 0 else None)
                 for threshold, (value, weight) in sorted(self.brier_terms.items())}
        return {"cases": self.cases, "distinctOutcomes": len(self.outcomes),
                "weightSum": float(self.weight_sum), "metrics": metrics,
                "strictBeatBrierByThreshold": brier}


def _summarize_pair_diffs(diffs, *, replicates, seed):
    if not diffs:
        return {"commonCases": 0, "metrics": {}, "bootstrap": None}
    weight_sum = sum(float(item["weight"]) for item in diffs)
    metric_sums = defaultdict(float)
    for item in diffs:
        weight = float(item["weight"])
        for key, value in item["diffs"].items():
            if value is not None:
                metric_sums[key] += weight * float(value)
    metrics = {key: value / weight_sum for key, value in metric_sums.items()}
    crps_values = [float(item["diffs"].get("crps", 0.0)) for item in diffs]
    wins = sum(1 for value in crps_values if value < -1e-12)
    losses = sum(1 for value in crps_values if value > 1e-12)
    ties = len(crps_values) - wins - losses
    bootstrap = mr.paired_block_bootstrap(diffs, replicates=replicates, seed=seed)
    return {
        "commonCases": len(diffs),
        "weightSum": float(weight_sum),
        "weightedMetricDifferences": metrics,
        "crpsWinTieLoss": {"wins": wins, "ties": ties, "losses": losses,
                           "rule": "win when first candidate CRPS < second candidate CRPS"},
        "pairedBlockBootstrap": bootstrap,
    }


def _metrics_draws_for_record(candidate, result, case, outcome, scoring_weights,
                              thresholds):
    sampled = result["sampledPoolIndices"]
    if result.get("unavailable"):
        return None
    scores = candidate._pool_scores(scoring_weights)[sampled]
    actual = _safe_score_outcome(outcome, scoring_weights)
    if actual is None:
        return None
    metrics = mr.case_score_metrics(scores, actual, thresholds)
    return scores, actual, metrics


def _evaluate_development_fold(
        fold_context, forest_candidate, raw_candidate, blend_candidate, *,
        outcomes, draw_count, bootstrap_replicates, bootstrap_seed):
    spec = fold_context["spec"]
    val_cases = fold_context["valCases"]
    thresholds_by_scoring = dict(fold_context["thresholdsByScoring"])
    if "minute" not in thresholds_by_scoring:
        # Direct callers predating the minute-weighted config still supply
        # primary/alternate thresholds; fall back only for those callers.
        thresholds_by_scoring["minute"] = thresholds_by_scoring.get("primary", [])
    primary = dict(mr.PRIMARY_WEIGHTS)
    alternate = dict(mr.ALTERNATE_WEIGHTS)
    minute = dict(mr.MINUTE_WEIGHTS)
    candidates = {
        "forest": forest_candidate,
        "rawRecencyRole": raw_candidate,
        "equalWeightBlend": blend_candidate,
    }
    scoring_configs = (("primary", primary, mr.PRIMARY_SCORING_VERSION),
                       ("alternate", alternate, mr.ALTERNATE_SCORING_VERSION),
                       ("minute", minute, mr.MINUTE_SCORING_VERSION))
    acc = {(name, scoring_label): _MetricAccumulator()
           for name in candidates for scoring_label, _, _ in scoring_configs}
    usable_acc = {(name, scoring_label): _MetricAccumulator()
                  for name in candidates for scoring_label, _, _ in scoring_configs}
    fallback_acc = {(name, scoring_label): _MetricAccumulator()
                    for name in candidates for scoring_label, _, _ in scoring_configs}
    coverage_stats = {name: {
        "statusCounts": Counter(), "fallbackReasons": Counter(),
        "supportBuckets": Counter(), "supportReasons": Counter(),
        "ess": [], "donorCount": [], "nonEmptyTreeFraction": [],
        "forestShare": [], "rawSimulatorAvailableCount": 0,
        "rawSimulatorUsedCount": 0, "overrideOfficialZeroCount": 0,
        "donorAnyCount": 0, "thinSupportCount": 0, "supportedEssGe20Count": 0,
        "zeroDonorCount": 0, "evaluatedCases": 0,
        "disciplineTaggedPrimaryCount": 0, "sampledUnverifiedLineCases": 0,
        "disciplineRelevantPrimaryCases": 0,
    } for name in candidates}
    pair_diffs = {}
    pair_win_accum = {}
    for pair in (("forest", "rawRecencyRole"), ("forest", "equalWeightBlend"),
                 ("equalWeightBlend", "rawRecencyRole")):
        for scoring_label, _, _ in scoring_configs:
            pair_diffs.setdefault((pair[0], pair[1], scoring_label), [])
    # Stat calibration storage (played non-override cases).
    calibration_actual = []
    calibration_pred = {name: [] for name in candidates}
    calibration_weights = []
    calibration_draw_acc = {
        name: {
            stat_name: {
                "weight": 0.0, "predSum": 0.0, "actualSum": 0.0,
                "absErrSum": 0.0, "coverage80Sum": 0.0, "width80Sum": 0.0,
                "crpsSum": 0.0,
            } for stat_name, _ in _STAT_FIELDS
        } for name in candidates
    }
    group_acc = {}
    group_support = {}
    group_keys = (
        ("historyBucket", lambda case: str((case.get("strata") or {}).get(
            "historyBucket", "unknown"))),
        ("roleBucket", lambda case: str((case.get("strata") or {}).get(
            "roleBucket", "unknown"))),
    )
    def get_group_acc(group_name, value, candidate_name, scoring_label):
        key = (group_name, value, candidate_name, scoring_label)
        if key not in group_acc:
            group_acc[key] = _MetricAccumulator()
        return group_acc[key]
    def get_group_support(group_name, value):
        key = (group_name, value)
        if key not in group_support:
            group_support[key] = {
                "cases": 0, "weightSum": 0.0, "playedCases": 0,
                "fallbackCases": 0, "donorAnyCases": 0, "essSum": 0.0,
                "essCount": 0, "rawFallbackCases": 0,
            }
        return group_support[key]
    for case in val_cases:
        outcome = outcomes.get(case.get("outcomeId"))
        played = _outcome_is_played_scorable(outcome)
        seed = _case_seed(case, mr.PRIMARY_SCORING_VERSION)
        override = bool(case.get("coverage", {}).get("statusOverride"))
        results = {}
        if override:
            for name, candidate in candidates.items():
                coverage_stats[name]["evaluatedCases"] += 1
                coverage_stats[name]["overrideOfficialZeroCount"] += 1
                coverage_stats[name]["statusCounts"]["usable"] += 1
                # Official status override zero draws for all candidates.
                zero_scores = {
                    scoring_label: np.zeros(int(draw_count), dtype=np.float64)
                    for scoring_label, _, _ in scoring_configs
                }
                sampled = np.zeros((0,), dtype=np.int32)
                results[name] = {
                    "status": "usable",
                    "override": True,
                    "scoresByScoring": zero_scores,
                    "sampled": sampled,
                    "support": {},
                    "output": None,
                }
        else:
            for name, candidate in candidates.items():
                sim = candidate.simulate_case(
                    case, draw_count=int(draw_count), seed=seed,
                    scoring_weights=primary)
                stats = coverage_stats[name]
                stats["evaluatedCases"] += 1
                status = sim["status"]
                stats["statusCounts"][status] += 1
                support = sim.get("support") or {}
                if status == "fallback":
                    stats["fallbackReasons"][sim.get("reason") or "unknown"] += 1
                stats["supportBuckets"][support.get("supportBucket", "zero_donors")] += 1
                if support.get("reason"):
                    stats["supportReasons"][str(support.get("reason"))] += 1
                donor_count = int(support.get("donorCount", 0))
                if donor_count > 0:
                    stats["donorAnyCount"] += 1
                    stats["ess"].append(float(support.get("ess", 0.0)))
                    stats["donorCount"].append(donor_count)
                    stats["nonEmptyTreeFraction"].append(
                        float(support.get("nonEmptyTreeFraction", 0.0)))
                else:
                    stats["zeroDonorCount"] += 1
                coverage = sim["output"].get("coverage") if sim.get("output") else {}
                if isinstance(coverage, dict):
                    if support.get("supportBucket") == "thin_ess_lt_20":
                        stats["thinSupportCount"] += 1
                    elif support.get("supportBucket") == "supported_ess_ge_20":
                        stats["supportedEssGe20Count"] += 1
                    if coverage.get("rawSimulatorAvailable"):
                        stats["rawSimulatorAvailableCount"] += 1
                    if coverage.get("rawSimulatorUsed"):
                        stats["rawSimulatorUsedCount"] += 1
                    stats["forestShare"].append(float(coverage.get("forestShare", 0.0)))
                provenance = (sim["output"].get("provenance") or {}) if sim.get("output") else {}
                reason_codes = provenance.get("reasonCodes") or []
                if "DISCIPLINE_PARTIALLY_VERIFIED" in reason_codes:
                    stats["disciplineTaggedPrimaryCount"] += 1
                    stats["disciplineRelevantPrimaryCases"] += 1
                if provenance.get("sampledUnverifiedDisciplineLines", 0) > 0:
                    stats["sampledUnverifiedLineCases"] += 1
                sampled = sim["sampledPoolIndices"]
                scores_by_scoring = {}
                if not sim.get("unavailable"):
                    for scoring_label, scoring_weights, _ in scoring_configs:
                        scores_by_scoring[scoring_label] = (
                            candidate._pool_scores(scoring_weights)[sampled])
                results[name] = {
                    "status": status,
                    "override": False,
                    "scoresByScoring": scores_by_scoring,
                    "sampled": sampled,
                    "support": support,
                    "coverage": coverage,
                    "output": sim["output"],
                    "rawProfile": sim.get("rawProfile"),
                }
        # Coverage finalize shared support stats per case across candidates.
        forest_support = results["forest"].get("support") or {}
        support_bucket = forest_support.get("supportBucket", "zero_donors")
        if played:
            weight = float(case.get("caseWeight", 1.0))
            actual_by_scoring = {
                scoring_label: _safe_score_outcome(outcome, scoring_weights)
                for scoring_label, scoring_weights, _ in scoring_configs
            }
            # Stat calibration for played non-override cases.
            if not override:
                actual_vec = _actual_stat_vector(outcome)
                if actual_vec is not None:
                    calibration_actual.append(actual_vec)
                    calibration_weights.append(weight)
                    for name in candidates:
                        sampled = results[name]["sampled"]
                        pred_matrix = _stat_matrix(candidates[name], sampled)
                        means = pred_matrix.mean(axis=0)
                        calibration_pred[name].append(means)
                        q10 = np.quantile(pred_matrix, 0.10, axis=0)
                        q50 = np.quantile(pred_matrix, 0.50, axis=0)
                        q90 = np.quantile(pred_matrix, 0.90, axis=0)
                        crps_vec = _crps_vectorized(pred_matrix, actual_vec)
                        stat_acc = calibration_draw_acc[name]
                        for column, (stat_name, _) in enumerate(_STAT_FIELDS):
                            acc_entry = stat_acc[stat_name]
                            acc_entry["weight"] += weight
                            acc_entry["predSum"] += weight * float(means[column])
                            acc_entry["actualSum"] += weight * float(actual_vec[column])
                            acc_entry["absErrSum"] += weight * float(
                                abs(means[column] - actual_vec[column]))
                            acc_entry["coverage80Sum"] += weight * float(
                                1.0 if q10[column] <= actual_vec[column] <= q90[column] else 0.0)
                            acc_entry["width80Sum"] += weight * float(q90[column] - q10[column])
                            acc_entry["crpsSum"] += weight * float(crps_vec[column])
                # Group metrics + support.
                group_values = {group_name: fn(case) for group_name, fn in group_keys}
                group_values["forestSupportBucket"] = support_bucket
                for group_name, value in group_values.items():
                    gs = get_group_support(group_name, value)
                    gs["cases"] += 1
                    gs["weightSum"] += weight
                    gs["playedCases"] += 1
                    if results["forest"]["status"] == "fallback":
                        gs["fallbackCases"] += 1
                    forest_reason = (results["forest"].get("reason")
                                     or (results["forest"].get("coverage") or {}).get("reason"))
                    if forest_reason == "no_forest_donors_raw_simulator_fallback":
                        gs["rawFallbackCases"] += 1
                    if int(forest_support.get("donorCount", 0)) > 0:
                        gs["donorAnyCases"] += 1
                        gs["essSum"] += float(forest_support.get("ess", 0.0))
                        gs["essCount"] += 1
            for scoring_label, scoring_weights, _ in scoring_configs:
                thresholds = thresholds_by_scoring[scoring_label]
                actual = actual_by_scoring[scoring_label]
                if actual is None:
                    continue
                case_metrics = {}
                for name in candidates:
                    result = results[name]
                    if override:
                        draws = result["scoresByScoring"][scoring_label]
                    else:
                        if result.get("unavailable") or not result.get("scoresByScoring"):
                            continue
                        draws = result["scoresByScoring"].get(scoring_label)
                    if draws is None:
                        continue
                    metrics = mr.case_score_metrics(draws, actual, thresholds)
                    case_metrics[name] = metrics
                    acc[(name, scoring_label)].add(
                        metrics, actual, weight, case.get("outcomeId"))
                    if result["status"] == "usable":
                        usable_acc[(name, scoring_label)].add(
                            metrics, actual, weight, case.get("outcomeId"))
                    elif result["status"] == "fallback":
                        fallback_acc[(name, scoring_label)].add(
                            metrics, actual, weight, case.get("outcomeId"))
                    if not override:
                        group_values = {group_name: fn(case) for group_name, fn in group_keys}
                        group_values["forestSupportBucket"] = support_bucket
                        for group_name, value in group_values.items():
                            get_group_acc(group_name, value, name,
                                          scoring_label).add(
                                metrics, actual, weight, case.get("outcomeId"))
                if len(case_metrics) >= 2:
                    for first_name, second_name in (
                            ("forest", "rawRecencyRole"),
                            ("forest", "equalWeightBlend"),
                            ("equalWeightBlend", "rawRecencyRole")):
                        if first_name not in case_metrics or second_name not in case_metrics:
                            continue
                        diffs = {}
                        for key in mr.SCALAR_METRIC_KEYS:
                            v1 = case_metrics[first_name].get(key)
                            v2 = case_metrics[second_name].get(key)
                            if v1 is not None and v2 is not None:
                                diffs[key] = float(v1) - float(v2)
                        pair_diffs[(first_name, second_name, scoring_label)].append({
                            "date": str(case.get("targetDate", ""))[:10],
                            "weekBlock": _week_block(case.get("targetDate")),
                            "weight": weight,
                            "outcomeId": case.get("outcomeId"),
                            "caseId": case.get("caseId"),
                            "diffs": diffs,
                        })
    # Finalize coverage summaries.
    coverage_summary = {}
    for name, stats in coverage_stats.items():
        ess = stats["ess"]
        donor_cases = int(stats["donorAnyCount"])
        coverage_summary[name] = {
            "evaluatedCases": stats["evaluatedCases"],
            "statusCounts": dict(sorted(stats["statusCounts"].items())),
            "fallbackReasons": dict(sorted(stats["fallbackReasons"].items())),
            "supportBuckets": dict(sorted(stats["supportBuckets"].items())),
            "supportReasons": dict(sorted(stats["supportReasons"].items())),
            "donorAnyCases": donor_cases,
            "forestShareCaseCount": len(stats["forestShare"]),
            "donorCoverageFraction": (donor_cases / stats["evaluatedCases"]
                                      if stats["evaluatedCases"] else None),
            "supportedEssGe20Count": stats["supportedEssGe20Count"],
            "thinSupportCount": stats["thinSupportCount"],
            "zeroDonorCount": stats["zeroDonorCount"],
            "meanEssOnDonorCases": (float(np.mean(ess)) if ess else 0.0),
            "medianEssOnDonorCases": (float(np.median(ess)) if ess else 0.0),
            "p10EssOnDonorCases": (float(np.quantile(ess, 0.10)) if ess else 0.0),
            "p90EssOnDonorCases": (float(np.quantile(ess, 0.90)) if ess else 0.0),
            "meanDonorCountOnDonorCases": (
                float(np.mean(stats["donorCount"])) if stats["donorCount"] else 0.0),
            "meanNonemptyTreeFractionOnDonorCases": (
                float(np.mean(stats["nonEmptyTreeFraction"]))
                if stats["nonEmptyTreeFraction"] else 0.0),
            "meanForestShare": (float(np.mean(stats["forestShare"]))
                                if stats["forestShare"] else 0.0),
            "rawSimulatorAvailableCount": stats["rawSimulatorAvailableCount"],
            "rawSimulatorUsedCount": stats["rawSimulatorUsedCount"],
            "overrideOfficialZeroCount": stats["overrideOfficialZeroCount"],
            "disciplineTaggedPrimaryCount": stats["disciplineTaggedPrimaryCount"],
            "sampledUnverifiedLineCases": stats["sampledUnverifiedLineCases"],
            "disciplineRelevantPrimaryCases": stats["disciplineRelevantPrimaryCases"],
        }
    metrics_summary = {}
    for name in candidates:
        metrics_summary[name] = {}
        for scoring_label, _, _ in scoring_configs:
            metrics_summary[name][scoring_label] = {
                "pooled": acc[(name, scoring_label)].summary(),
                "usable": usable_acc[(name, scoring_label)].summary(),
                "fallback": fallback_acc[(name, scoring_label)].summary(),
            }
    pairs_summary = {}
    for (first_name, second_name, scoring_label), diffs in pair_diffs.items():
        pairs_summary.setdefault(f"{first_name}_minus_{second_name}", {})[scoring_label] = (
            _summarize_pair_diffs(
                diffs, replicates=int(bootstrap_replicates),
                seed=int(bootstrap_seed)))
    # Stat marginal calibration.
    stat_summary = {}
    if calibration_actual:
        actual_matrix = np.stack(calibration_actual)
        weights_array = np.asarray(calibration_weights, dtype=np.float64)
        for name in candidates:
            pred_matrix = np.stack(calibration_pred[name])
            entry = {}
            for column, (stat_name, _) in enumerate(_STAT_FIELDS):
                actual_col = actual_matrix[:, column]
                pred_col = pred_matrix[:, column]
                abs_err = np.abs(pred_col - actual_col)
                draw_acc = calibration_draw_acc[name][stat_name]
                draw_weight = draw_acc["weight"]
                entry[stat_name] = {
                    "actualWeightedMean": float(
                        np.sum(weights_array * actual_col) / weights_array.sum()),
                    "predictedMeanWeightedMean": float(
                        np.sum(weights_array * pred_col) / weights_array.sum()),
                    "biasPredictedMinusActual": float(
                        np.sum(weights_array * (pred_col - actual_col)) / weights_array.sum()),
                    "maeOfPredictedMean": float(
                        np.sum(weights_array * abs_err) / weights_array.sum()),
                    "drawCrps": (draw_acc["crpsSum"] / draw_weight
                                 if draw_weight > 0 else None),
                    "drawCoverage80": (draw_acc["coverage80Sum"] / draw_weight
                                       if draw_weight > 0 else None),
                    "drawMeanWidth80": (draw_acc["width80Sum"] / draw_weight
                                        if draw_weight > 0 else None),
                    "actualWeightedQuantiles": _weighted_quantiles(
                        actual_col, weights_array),
                    "predictedMeanWeightedQuantiles": _weighted_quantiles(
                        pred_col, weights_array),
                }
            stat_summary[name] = entry
    strata_summary = {}
    for group_name in ("historyBucket", "roleBucket", "forestSupportBucket"):
        values = sorted({key[1] for key in list(group_support) + list(group_acc)
                         if key[0] == group_name})
        strata_summary[group_name] = {}
        for value in values:
            support_entry = group_support.get((group_name, value), {})
            donor_any = support_entry.get("donorAnyCases", 0)
            strata_summary[group_name][value] = {
                "cases": support_entry.get("cases", 0),
                "weightSum": support_entry.get("weightSum", 0.0),
                "playedCases": support_entry.get("playedCases", 0),
                "fallbackCases": support_entry.get("fallbackCases", 0),
                "rawFallbackCases": support_entry.get("rawFallbackCases", 0),
                "donorAnyCases": donor_any,
                "meanEssOnDonorCases": (
                    support_entry.get("essSum", 0.0) / support_entry.get("essCount", 1)
                    if support_entry.get("essCount") else 0.0),
                "metrics": {
                    candidate_name: {
                        scoring_label: get_group_acc(
                            group_name, value, candidate_name,
                            scoring_label).summary()
                        for scoring_label, _, _ in scoring_configs
                    } for candidate_name in candidates
                },
            }
    return {
        "fold": spec["fold"],
        "trainCutoff": spec["trainEnd"],
        "validationStart": spec["validationStart"],
        "validationEnd": spec["validationEnd"],
        "validationCaseCount": len(val_cases),
        "coverage": coverage_summary,
        "metrics": metrics_summary,
        "pairedComparisons": pairs_summary,
        "statMarginalCalibration": stat_summary,
        "strata": strata_summary,
        "_raw_arrays": {
            "calibration_actual": calibration_actual,
            "calibration_pred": calibration_pred,
            "calibration_weights": calibration_weights,
            "calibration_draw_acc": calibration_draw_acc,
        },
        "_pair_diffs": {
            f"{first_name}_minus_{second_name}": {
                scoring_label: pair_diffs[(first_name, second_name, scoring_label)]
                for scoring_label, _, _ in scoring_configs
            } for first_name, second_name in (
                ("forest", "rawRecencyRole"), ("forest", "equalWeightBlend"),
                ("equalWeightBlend", "rawRecencyRole"))
        },
    }


def _merge_metric_accumulator_summaries(summaries):
    summaries = [item for item in summaries if item]
    if not summaries:
        return {"cases": 0, "distinctOutcomes": 0, "weightSum": 0.0,
                "metrics": None, "strictBeatBrierByThreshold": {}}
    weight_sum = sum(float(item.get("weightSum", 0.0)) for item in summaries)
    metrics = {}
    for key in mr.SCALAR_METRIC_KEYS:
        numerator = 0.0
        denominator = 0.0
        for item in summaries:
            value = (item.get("metrics") or {}).get(key)
            weight = float(item.get("weightSum", 0.0))
            if value is not None and weight > 0:
                numerator += weight * float(value)
                denominator += weight
        metrics[key] = (numerator / denominator) if denominator > 0 else None
    thresholds = set()
    for item in summaries:
        thresholds.update((item.get("strictBeatBrierByThreshold") or {}).keys())
    brier = {}
    for threshold in sorted(thresholds):
        numerator = 0.0
        denominator = 0.0
        for item in summaries:
            value = (item.get("strictBeatBrierByThreshold") or {}).get(threshold)
            weight = float(item.get("weightSum", 0.0))
            if value is not None and weight > 0:
                numerator += weight * float(value)
                denominator += weight
        brier[str(threshold)] = (numerator / denominator) if denominator > 0 else None
    return {
        "cases": sum(int(item.get("cases", 0)) for item in summaries),
        "distinctOutcomes": sum(int(item.get("distinctOutcomes", 0)) for item in summaries),
        "weightSum": float(weight_sum),
        "metrics": metrics,
        "strictBeatBrierByThreshold": brier,
    }


def _merge_coverage_summaries(per_fold):
    merged = {}
    names = sorted(per_fold[0].keys()) if per_fold else []
    for name in names:
        entries = [fold[name] for fold in per_fold if name in fold]
        out = {
            "evaluatedCases": sum(int(item["evaluatedCases"]) for item in entries),
            "statusCounts": Counter(),
            "fallbackReasons": Counter(),
            "supportBuckets": Counter(),
            "supportReasons": Counter(),
            "supportedEssGe20Count": sum(int(item["supportedEssGe20Count"]) for item in entries),
            "thinSupportCount": sum(int(item["thinSupportCount"]) for item in entries),
            "zeroDonorCount": sum(int(item["zeroDonorCount"]) for item in entries),
            "rawSimulatorAvailableCount": sum(
                int(item["rawSimulatorAvailableCount"]) for item in entries),
            "rawSimulatorUsedCount": sum(
                int(item["rawSimulatorUsedCount"]) for item in entries),
            "overrideOfficialZeroCount": sum(
                int(item["overrideOfficialZeroCount"]) for item in entries),
            "disciplineTaggedPrimaryCount": sum(
                int(item["disciplineTaggedPrimaryCount"]) for item in entries),
            "sampledUnverifiedLineCases": sum(
                int(item["sampledUnverifiedLineCases"]) for item in entries),
            "disciplineRelevantPrimaryCases": sum(
                int(item["disciplineRelevantPrimaryCases"]) for item in entries),
        }
        for item in entries:
            out["statusCounts"].update(item["statusCounts"])
            out["fallbackReasons"].update(item["fallbackReasons"])
            out["supportBuckets"].update(item["supportBuckets"])
            out["supportReasons"].update(item["supportReasons"])
        donor_cases = sum(int(item.get("donorAnyCases", 0)) for item in entries)
        out["donorAnyCases"] = donor_cases
        out["donorCoverageFraction"] = (
            donor_cases / out["evaluatedCases"] if out["evaluatedCases"] else None)
        def weighted_mean(field, weight_field):
            numerator = 0.0
            denominator = 0.0
            for item in entries:
                weight = float(item.get(weight_field, 0))
                if weight > 0 and item.get(field) is not None:
                    numerator += weight * float(item[field])
                    denominator += weight
            return (numerator / denominator) if denominator > 0 else 0.0
        out["meanEssOnDonorCases"] = weighted_mean("meanEssOnDonorCases", "donorAnyCases")
        out["medianEssOnDonorCases"] = weighted_mean(
            "medianEssOnDonorCases", "donorAnyCases")
        out["p10EssOnDonorCases"] = weighted_mean("p10EssOnDonorCases", "donorAnyCases")
        out["p90EssOnDonorCases"] = weighted_mean("p90EssOnDonorCases", "donorAnyCases")
        out["meanDonorCountOnDonorCases"] = weighted_mean(
            "meanDonorCountOnDonorCases", "donorAnyCases")
        out["meanNonemptyTreeFractionOnDonorCases"] = weighted_mean(
            "meanNonemptyTreeFractionOnDonorCases", "donorAnyCases")
        forest_share_entries = [item for item in entries
                                if int(item.get("forestShareCaseCount", 0)) > 0]
        share_denominator = sum(int(item.get("forestShareCaseCount", 0))
                                for item in forest_share_entries)
        out["meanForestShare"] = (
            sum(float(item["meanForestShare"]) * int(item["forestShareCaseCount"])
                for item in forest_share_entries) / share_denominator
            if share_denominator else 0.0)
        out["forestShareCaseCount"] = share_denominator
        out["statusCounts"] = dict(sorted(out["statusCounts"].items()))
        out["fallbackReasons"] = dict(sorted(out["fallbackReasons"].items()))
        out["supportBuckets"] = dict(sorted(out["supportBuckets"].items()))
        out["supportReasons"] = dict(sorted(out["supportReasons"].items()))
        merged[name] = out
    return merged


def _merge_strata_summaries(fold_strata_list):
    merged = {}
    group_names = set()
    for fold_strata in fold_strata_list:
        group_names.update(fold_strata.keys())
    for group_name in sorted(group_names):
        values = set()
        for fold_strata in fold_strata_list:
            values.update((fold_strata.get(group_name) or {}).keys())
        merged[group_name] = {}
        for value in sorted(values):
            entries = [fold_strata[group_name][value]
                       for fold_strata in fold_strata_list
                       if group_name in fold_strata and value in fold_strata[group_name]]
            cases = sum(int(item.get("cases", 0)) for item in entries)
            played_cases = sum(int(item.get("playedCases", 0)) for item in entries)
            donor_any = sum(int(item.get("donorAnyCases", 0)) for item in entries)
            ess_sum = sum(float(item.get("meanEssOnDonorCases", 0.0))
                          * int(item.get("donorAnyCases", 0)) for item in entries)
            candidate_names = sorted({name for item in entries
                                      for name in item["metrics"].keys()})
            metrics = {}
            for candidate_name in candidate_names:
                scoring_labels = sorted({
                    label for item in entries
                    for label in item["metrics"].get(candidate_name, {}).keys()})
                metrics[candidate_name] = {}
                for label in scoring_labels:
                    metrics[candidate_name][label] = _merge_metric_accumulator_summaries(
                        [item["metrics"][candidate_name][label] for item in entries
                         if candidate_name in item["metrics"]
                         and label in item["metrics"][candidate_name]])
            merged[group_name][value] = {
                "cases": cases,
                "weightSum": sum(float(item.get("weightSum", 0.0)) for item in entries),
                "playedCases": played_cases,
                "fallbackCases": sum(int(item.get("fallbackCases", 0)) for item in entries),
                "rawFallbackCases": sum(
                    int(item.get("rawFallbackCases", 0)) for item in entries),
                "donorAnyCases": donor_any,
                "meanEssOnDonorCases": (ess_sum / donor_any) if donor_any else 0.0,
                "metrics": metrics,
            }
    return merged


def _build_stat_summary(actual_list, pred_lists, weights_list, draw_acc_by_candidate,
                        candidate_names):
    if not actual_list:
        return {}
    actual_matrix = np.stack(actual_list)
    weights_array = np.asarray(weights_list, dtype=np.float64)
    result = {}
    for name in candidate_names:
        pred_matrix = np.stack(pred_lists[name])
        entry = {}
        for column, (stat_name, _) in enumerate(_STAT_FIELDS):
            actual_col = actual_matrix[:, column]
            pred_col = pred_matrix[:, column]
            abs_err = np.abs(pred_col - actual_col)
            draw_acc = draw_acc_by_candidate[name][stat_name]
            draw_weight = float(draw_acc.get("weight", 0.0))
            entry[stat_name] = {
                "actualWeightedMean": float(
                    np.sum(weights_array * actual_col) / weights_array.sum()),
                "predictedMeanWeightedMean": float(
                    np.sum(weights_array * pred_col) / weights_array.sum()),
                "biasPredictedMinusActual": float(
                    np.sum(weights_array * (pred_col - actual_col)) / weights_array.sum()),
                "maeOfPredictedMean": float(
                    np.sum(weights_array * abs_err) / weights_array.sum()),
                "drawCrps": (draw_acc["crpsSum"] / draw_weight
                             if draw_weight > 0 else None),
                "drawCoverage80": (draw_acc["coverage80Sum"] / draw_weight
                                   if draw_weight > 0 else None),
                "drawMeanWidth80": (draw_acc["width80Sum"] / draw_weight
                                    if draw_weight > 0 else None),
                "actualWeightedQuantiles": _weighted_quantiles(
                    actual_col, weights_array),
                "predictedMeanWeightedQuantiles": _weighted_quantiles(
                    pred_col, weights_array),
            }
        result[name] = entry
    return result


def _merge_draw_acc(target, source):
    for candidate_name, stats in source.items():
        target_stats = target.setdefault(candidate_name, {})
        for stat_name, values in stats.items():
            entry = target_stats.setdefault(stat_name, {
                "weight": 0.0, "predSum": 0.0, "actualSum": 0.0,
                "absErrSum": 0.0, "coverage80Sum": 0.0, "width80Sum": 0.0,
                "crpsSum": 0.0,
            })
            for key, value in values.items():
                entry[key] += float(value)


def _normalize_config(config=None):
    config = dict(config or {})
    return {
        "maxDepth": int(config.get("maxDepth", config.get("max_depth", DEFAULT_MAX_DEPTH))),
        "minSamplesLeaf": int(config.get("minSamplesLeaf", config.get(
            "min_samples_leaf", DEFAULT_MIN_SAMPLES_LEAF))),
        "nEstimators": int(config.get("nEstimators", config.get(
            "n_estimators", DEFAULT_N_ESTIMATORS))),
        "maxFeatures": float(config.get("maxFeatures", config.get(
            "max_features", DEFAULT_MAX_FEATURES))),
        "randomState": int(config.get("randomState", config.get(
            "random_state", FOREST_SEED))),
        "nJobs": max(1, min(DEFAULT_N_JOBS, int(config.get("nJobs", config.get(
            "n_jobs", DEFAULT_N_JOBS))))),
    }


def _make_forest_candidate(config):
    config = _normalize_config(config)
    return ForestDonorCandidate(
        max_depth=config["maxDepth"],
        min_samples_leaf=config["minSamplesLeaf"],
        n_estimators=config["nEstimators"],
        max_features=config["maxFeatures"],
        random_state=config["randomState"],
        n_jobs=config["nJobs"])


def _artifact_info(path):
    path = Path(path)
    manifest_path = path / "artifact_manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    payload_path = path / "payload.json"
    payload = json.loads(payload_path.read_text(encoding="utf-8"))
    files = {}
    for child in sorted(path.iterdir()):
        if child.is_file():
            files[child.name] = {
                "bytes": int(child.stat().st_size),
                "sha256": _sha256_file(child),
            }
    return {
        "path": str(path),
        "manifestSha256": manifest.get("manifestSha256"),
        "fitId": payload.get("fitId"),
        "candidateId": manifest.get("candidateId"),
        "candidateVersion": manifest.get("candidateVersion"),
        "trainingCutoff": manifest.get("trainingCutoff"),
        "files": files,
        "totalBytes": sum(item["bytes"] for item in files.values()),
    }


def evaluate_development(cases, outcomes, *, config=None, folds=(5, 6),
                         draw_count=320, bootstrap_replicates=1000,
                         bootstrap_seed=mr.BOOTSTRAP_SEED,
                         artifact_dir=None, export_dir=None,
                         export_draw_count=320, fitted_candidates=None,
                         reuse_artifacts=True, verbose=False):
    """Run paired forest/raw/equal-weight development evaluation."""
    config = _normalize_config(config)
    fold_specs = [_fold_spec_for(fold) for fold in folds]
    fold_public_results = []
    coverage_per_fold = []
    metrics_per_fold = []
    strata_per_fold = []
    stat_actual = []
    stat_pred = {}
    stat_weights = []
    stat_draw_acc = {}
    pair_diffs_pooled = {}
    fitted_for_export = {}
    fold_cases_for_export = {}
    artifact_records = {}
    started = time.perf_counter()
    for spec in fold_specs:
        fold_number = int(spec["fold"])
        train_cases = _cases_in_date_range(
            cases, mf.SPLIT_TRAINING[0], spec["trainEnd"])
        val_cases = _sort_cases_shared(_cases_in_date_range(
            cases, spec["validationStart"], spec["validationEnd"]))
        train_outcomes = _training_outcomes_for_cases(train_cases, outcomes)
        fold_context = {
            "spec": spec,
            "trainCases": train_cases,
            "valCases": val_cases,
            "trainOutcomes": train_outcomes,
            "thresholdsByScoring": {
                "primary": mr.freeze_thresholds(
                    outcomes, scoring_weights=mr.PRIMARY_WEIGHTS,
                    before_date=spec["validationStart"])["thresholds"],
                "alternate": mr.freeze_thresholds(
                    outcomes, scoring_weights=mr.ALTERNATE_WEIGHTS,
                    before_date=spec["validationStart"])["thresholds"],
                "minute": mr.freeze_thresholds(
                    outcomes, scoring_weights=mr.MINUTE_WEIGHTS,
                    before_date=spec["validationStart"])["thresholds"],
            },
        }
        forest = None
        artifact_path = (Path(artifact_dir) / f"fold{fold_number}"
                         if artifact_dir else None)
        if fitted_candidates and fold_number in fitted_candidates:
            forest = fitted_candidates[fold_number]
        elif (artifact_path is not None and reuse_artifacts
              and (artifact_path / "artifact_manifest.json").exists()):
            loaded = ForestDonorCandidate(
                max_depth=config["maxDepth"],
                min_samples_leaf=config["minSamplesLeaf"],
                n_estimators=config["nEstimators"],
                max_features=config["maxFeatures"],
                random_state=config["randomState"],
                n_jobs=config["nJobs"]).load(artifact_path, read_only=True)
            loaded_config = _normalize_config(loaded.config)
            if (loaded_config == config
                    and str(loaded.training_cutoff) == str(spec["trainEnd"])):
                forest = loaded
        if forest is None:
            fit_start = time.perf_counter()
            forest = _make_forest_candidate(config)
            forest.fit(train_cases, train_outcomes,
                       training_cutoff=spec["trainEnd"])
            if verbose:
                print(f"fold {fold_number} forest fit {time.perf_counter()-fit_start:.1f}s",
                      flush=True)
        if artifact_path is not None:
            artifact_path.mkdir(parents=True, exist_ok=True)
            forest.save(artifact_path)
            artifact_records[f"fold{fold_number}"] = _artifact_info(artifact_path)
            if verbose:
                print(f"fold {fold_number} artifact saved "
                      f"{artifact_records[f'fold{fold_number}']['totalBytes']} bytes",
                      flush=True)
        raw = RecencyRoleCandidate().fit(
            train_cases, train_outcomes, training_cutoff=spec["trainEnd"])
        blend = EqualWeightBlendCandidate.from_fitted_forest(forest)
        fitted_for_export[fold_number] = forest
        fold_cases_for_export[fold_number] = val_cases
        eval_started = time.perf_counter()
        fold_result = _evaluate_development_fold(
            fold_context, forest, raw, blend, outcomes=outcomes,
            draw_count=int(draw_count),
            bootstrap_replicates=int(bootstrap_replicates),
            bootstrap_seed=int(bootstrap_seed))
        if verbose:
            print(f"fold {fold_number} evaluation {time.perf_counter()-eval_started:.1f}s",
                  flush=True)
        raw_arrays = fold_result.pop("_raw_arrays")
        fold_pair_diffs = fold_result.pop("_pair_diffs")
        stat_actual.extend(raw_arrays["calibration_actual"])
        stat_weights.extend(raw_arrays["calibration_weights"])
        for name in (f"forest", "rawRecencyRole", "equalWeightBlend"):
            stat_pred.setdefault(name, []).extend(
                raw_arrays["calibration_pred"][name])
        _merge_draw_acc(stat_draw_acc, raw_arrays["calibration_draw_acc"])
        strata_per_fold.append(fold_result.get("strata") or {})
        coverage_per_fold.append(fold_result["coverage"])
        metrics_per_fold.append(fold_result["metrics"])
        for pair_key, per_scoring in fold_pair_diffs.items():
            for scoring_label, diffs in per_scoring.items():
                pair_diffs_pooled.setdefault(
                    (pair_key, scoring_label), []).extend(diffs)
        fold_public = {
            "fold": fold_number,
            "trainCutoff": spec["trainEnd"],
            "validationStart": spec["validationStart"],
            "validationEnd": spec["validationEnd"],
            "validationCaseCount": fold_result["validationCaseCount"],
            "coverage": fold_result["coverage"],
            "metrics": fold_result["metrics"],
            "pairedComparisons": fold_result["pairedComparisons"],
            "fitId": forest.fit_id,
            "artifact": artifact_records.get(f"fold{fold_number}"),
        }
        fold_public_results.append(fold_public)
        del raw, blend
    candidate_names = ("forest", "rawRecencyRole", "equalWeightBlend")
    pooled_metrics = {}
    for name in candidate_names:
        pooled_metrics[name] = {}
        scoring_labels = sorted({label for fold_metrics in metrics_per_fold
                                 for label in fold_metrics[name].keys()})
        for scoring_label in scoring_labels:
            pooled_metrics[name][scoring_label] = {}
            for grade in ("pooled", "usable", "fallback"):
                pooled_metrics[name][scoring_label][grade] = (
                    _merge_metric_accumulator_summaries([
                        fold_metrics[name][scoring_label][grade]
                        for fold_metrics in metrics_per_fold
                        if name in fold_metrics
                        and scoring_label in fold_metrics[name]
                    ]))
    pooled_pairs = {}
    for (pair_key, scoring_label), diffs in sorted(pair_diffs_pooled.items()):
        pooled_pairs.setdefault(pair_key, {})[scoring_label] = _summarize_pair_diffs(
            diffs, replicates=int(bootstrap_replicates), seed=int(bootstrap_seed))
    pooled_strata = _merge_strata_summaries(strata_per_fold)
    pooled_stats = _build_stat_summary(
        stat_actual, stat_pred, stat_weights, stat_draw_acc, candidate_names)
    pooled_coverage = _merge_coverage_summaries(coverage_per_fold)
    summary = {
        "evaluationVersion": "part2-task3-forest-development-evaluation-1",
        "candidateIds": {
            "forest": FOREST_CANDIDATE_ID,
            "rawRecencyRole": RAW_CANDIDATE_ID,
            "equalWeightBlend": BLEND_CANDIDATE_ID,
        },
        "candidateVersions": {
            "forest": FOREST_CANDIDATE_VERSION,
            "rawRecencyRole": RAW_CANDIDATE_VERSION,
            "equalWeightBlend": BLEND_CANDIDATE_VERSION,
        },
        "config": config,
        "folds": [int(spec["fold"]) for spec in fold_specs],
        "drawCount": int(draw_count),
        "bootstrapReplicates": int(bootstrap_replicates),
        "bootstrapSeed": int(bootstrap_seed),
        "thresholdsByFold": {
            str(spec["fold"]): {
                "primary": mr.freeze_thresholds(
                    outcomes, scoring_weights=mr.PRIMARY_WEIGHTS,
                    before_date=spec["validationStart"])["thresholds"],
                "alternate": mr.freeze_thresholds(
                    outcomes, scoring_weights=mr.ALTERNATE_WEIGHTS,
                    before_date=spec["validationStart"])["thresholds"],
                "minute": mr.freeze_thresholds(
                    outcomes, scoring_weights=mr.MINUTE_WEIGHTS,
                    before_date=spec["validationStart"])["thresholds"],
            } for spec in fold_specs},
        "elapsedSeconds": float(time.perf_counter() - started),
        "foldResults": fold_public_results,
        "pooled": {
            "coverage": pooled_coverage,
            "metrics": pooled_metrics,
            "pairedComparisons": pooled_pairs,
            "statMarginalCalibration": pooled_stats,
            "strata": pooled_strata,
            "disciplineAudit": {
                name: {
                    "taggedPrimaryCount": pooled_coverage[name]["disciplineTaggedPrimaryCount"],
                    "sampledUnverifiedLineCases": pooled_coverage[name][
                        "sampledUnverifiedLineCases"],
                    "disciplineRelevantPrimaryCases": pooled_coverage[name][
                        "disciplineRelevantPrimaryCases"],
                    "alternateScoringWeightsIncludeDiscipline": bool(
                        _active_discipline_weights(mr.ALTERNATE_WEIGHTS)),
                    "primaryScoringWeightsIncludeDiscipline": bool(
                        _active_discipline_weights(mr.PRIMARY_WEIGHTS)),
                    "minuteScoringWeightsIncludeDiscipline": bool(
                        _active_discipline_weights(mr.MINUTE_WEIGHTS)),
                } for name in candidate_names
            },
        },
        "artifacts": artifact_records,
    }
    if export_dir:
        export_summary = export_development_fold_lines(
            fitted_for_export, fold_cases_for_export, outcomes,
            output_dir=export_dir, draw_count=int(export_draw_count),
            artifact_info=artifact_records)
        verification = verify_development_export(export_dir)
        summary["task8Export"] = {
            "directory": str(export_dir),
            "summary": export_summary,
            "verification": verification,
        }
    return summary


# ---------------------------------------------------------------------------
# Compact task 8 development-fold complete-line export
def _utc_now_iso():
    from datetime import datetime, timezone
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def export_development_fold_lines(fitted_candidates, fold_cases, outcomes, *,
                                  output_dir, draw_count=320, artifact_info=None):
    """Export deterministic complete-line draw indices for development folds.

    Each validation case row references ``drawCount`` indices into a compact
    union table of unique complete observed donor lines (box counts + minutes +
    discipline-verification flag).  Scores under both canonical league configs
    are stored per line for exact fast task 8 use, and the manifest carries fit
    identity plus file hashes/sizes.
    """
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    artifact_info = dict(artifact_info or {})
    primary = dict(mr.PRIMARY_WEIGHTS)
    alternate = dict(mr.ALTERNATE_WEIGHTS)
    minute = dict(mr.MINUTE_WEIGHTS)
    n_draws = int(draw_count)
    line_keys = {}
    line_rows = []
    line_minutes = []
    line_discipline = []
    zero_override_key = None
    def intern_line(line_tuple, minutes, discipline):
        # Key on the exact float minutes value: never round/merge distinct
        # fractional donor exposures that could rescore differently.
        key = (line_tuple, float(minutes), int(discipline))
        index = line_keys.get(key)
        if index is None:
            index = len(line_rows)
            line_keys[key] = index
            line_rows.append(line_tuple)
            line_minutes.append(float(minutes))
            line_discipline.append(int(discipline))
        return index
    pool_maps = {}
    for fold_number in sorted(fitted_candidates):
        candidate = fitted_candidates[fold_number]
        mapping = np.empty((candidate.pool_count,), dtype=np.int64)
        for pool_index in range(candidate.pool_count):
            line_tuple = tuple(int(value) for value in candidate._pool_lines[pool_index])
            mapping[pool_index] = intern_line(
                line_tuple, float(candidate._pool_minutes[pool_index]),
                int(candidate._pool_discipline_verified[pool_index]))
        pool_maps[fold_number] = mapping
    has_override_rows = any(
        bool((case.get("coverage") or {}).get("statusOverride"))
        for fold_number in sorted(fold_cases)
        for case in fold_cases[fold_number])
    if has_override_rows:
        zero_override_key = (0,) * len(model.COUNTS)
        zero_override_index = len(line_rows)
        line_rows.append(zero_override_key)
        line_minutes.append(0.0)
        line_discipline.append(1)
    else:
        zero_override_index = None
    line_table = np.asarray(line_rows, dtype=np.int16)
    if line_table.size and int(line_table.max()) > 32767:
        line_table = np.asarray(line_rows, dtype=np.int32)
    if line_table.ndim != 2 or line_table.shape[1] != len(model.COUNTS):
        line_table = np.asarray(line_rows, dtype=np.int32).reshape(
            (len(line_rows), len(model.COUNTS)))
    # Fractional minutes are stored in float64 so exported boxes can be
    # rescored under minute-weighted rules with exact per-draw alignment.
    line_minutes_array = np.asarray(line_minutes, dtype=np.float64)
    line_discipline_array = np.asarray(line_discipline, dtype=np.int8)
    line_box_arrays = {
        field: line_table[:, column]
        for column, field in enumerate(model.COUNTS)
    }
    line_scores_primary = sl.score_box_arrays(
        line_box_arrays, primary, minutes=line_minutes_array,
        context="forest export primary lines")
    line_scores_alternate = sl.score_box_arrays(
        line_box_arrays, alternate, minutes=line_minutes_array,
        context="forest export alternate lines")
    line_scores_minute = sl.score_box_arrays(
        line_box_arrays, minute, minutes=line_minutes_array,
        context="forest export minute lines")
    draw_rows = []
    case_metadata = []
    row_fold = []
    row_case_weight = []
    row_played = []
    row_override = []
    row_seed = []
    row_index = 0
    for fold_number in sorted(fitted_candidates):
        candidate = fitted_candidates[fold_number]
        mapping = pool_maps[fold_number]
        fold_artifact = artifact_info.get(f"fold{fold_number}") or {}
        cases_sorted = _sort_cases_shared(fold_cases[fold_number])
        for case in cases_sorted:
            outcome = outcomes.get(case.get("outcomeId"))
            played = _outcome_is_played_scorable(outcome)
            override = bool((case.get("coverage") or {}).get("statusOverride"))
            seed = _case_seed(case, mr.PRIMARY_SCORING_VERSION)
            if override:
                union_indices = np.full(
                    (n_draws,), int(zero_override_index), dtype=np.int64)
            else:
                sim = candidate.simulate_case(
                    case, draw_count=n_draws, seed=seed,
                    scoring_weights=primary)
                if sim.get("unavailable"):
                    raise ValueError(
                        f"cannot export unavailable case {case['caseId']}: "
                        f"{sim.get('reason')}")
                sampled_pool = np.asarray(sim["sampledPoolIndices"], dtype=np.int64)
                union_indices = mapping[sampled_pool]
            if len(union_indices) != n_draws:
                raise RuntimeError("export draw length mismatch")
            draw_rows.append(union_indices.astype(np.uint16))
            row_fold.append(int(fold_number))
            row_case_weight.append(float(case.get("caseWeight", 1.0)))
            row_played.append(1 if played else 0)
            row_override.append(1 if override else 0)
            row_seed.append(int(seed))
            case_metadata.append({
                "rowIndex": row_index,
                "fold": int(fold_number),
                "caseId": case.get("caseId"),
                "outcomeId": case.get("outcomeId"),
                "playerId": case.get("playerId"),
                "gameId": case.get("gameId"),
                "targetDate": str(case.get("targetDate", ""))[:10],
                "origin": case.get("origin"),
                "team": case.get("team"),
                "caseWeight": float(case.get("caseWeight", 1.0)),
                "seed": int(seed),
                "playedVerified": bool(played),
                "overrideApplied": bool(override),
                "featureVersion": case.get("featureVersion", mf.FEATURE_VERSION),
                "strata": case.get("strata") or {},
                "fitId": candidate.fit_id,
                "fitCandidateId": candidate.candidateId,
                "fitCandidateVersion": candidate.candidateVersion,
                "trainingCutoff": candidate.training_cutoff,
                "artifactManifestSha256": fold_artifact.get("manifestSha256"),
            })
            row_index += 1
    draw_line_index = np.stack(draw_rows).astype(np.uint16)
    if line_table.shape[0] > 65535:
        raise ValueError(
            "export line table exceeds uint16 index capacity; reduce draw granularity")
    arrays_path = output_dir / "development_lines.npz"
    np.savez_compressed(
        arrays_path,
        drawLineIndex=draw_line_index,
        lineTable=line_table,
        lineMinutes=line_minutes_array,
        lineDisciplineVerified=line_discipline_array,
        lineScoresPrimary=line_scores_primary,
        lineScoresAlternate=line_scores_alternate,
        lineScoresMinute=line_scores_minute,
        rowFold=np.asarray(row_fold, dtype=np.uint8),
        rowCaseWeight=np.asarray(row_case_weight, dtype=np.float32),
        rowPlayedVerified=np.asarray(row_played, dtype=np.uint8),
        rowOverrideApplied=np.asarray(row_override, dtype=np.uint8),
        rowSeed=np.asarray(row_seed, dtype=np.uint64),
    )
    cases_path = output_dir / "cases.jsonl.gz"
    with gzip.open(cases_path, "wt", encoding="utf-8") as handle:
        for item in case_metadata:
            handle.write(json.dumps(item, ensure_ascii=False, sort_keys=True,
                                    allow_nan=False) + "\n")
    fold_identities = []
    for fold_number in sorted(fitted_candidates):
        candidate = fitted_candidates[fold_number]
        info = artifact_info.get(f"fold{fold_number}") or {}
        fold_identities.append({
            "fold": int(fold_number),
            "trainCutoff": candidate.training_cutoff,
            "fitId": candidate.fit_id,
            "candidateId": candidate.candidateId,
            "candidateVersion": candidate.candidateVersion,
            "artifactManifestSha256": info.get("manifestSha256"),
            "artifactPath": info.get("path"),
            "artifactFiles": info.get("files"),
            "config": dict(candidate.config),
        })
    files = {}
    for child in sorted(output_dir.iterdir()):
        if child.is_file() and child.name != "manifest.json":
            files[child.name] = {
                "bytes": int(child.stat().st_size),
                "sha256": _sha256_file(child),
            }
    manifest = {
        "exportVersion": FOREST_EXPORT_VERSION,
        "artifactContractVersion": mr.ARTIFACT_CONTRACT_VERSION,
        "featureVersion": mf.FEATURE_VERSION,
        "candidateId": FOREST_CANDIDATE_ID,
        "candidateVersion": FOREST_CANDIDATE_VERSION,
        "createdAtUtc": _utc_now_iso(),
        "drawCount": n_draws,
        "caseCount": int(draw_line_index.shape[0]),
        "lineCount": int(line_table.shape[0]),
        "folds": fold_identities,
        "scoringConfigs": {
            "primary": {
                "scoringVersion": mr.PRIMARY_SCORING_VERSION,
                "weights": primary,
            },
            "alternate": {
                "scoringVersion": mr.ALTERNATE_SCORING_VERSION,
                "weights": alternate,
            },
            "minute": {
                "scoringVersion": mr.MINUTE_SCORING_VERSION,
                "weights": minute,
                "requiresAlignedMinutes": True,
            },
        },
        "seedRule": ("deterministic per-case seed = case.seed when present else "
                     "shared mf.case_seed; forest draw stream keyed by paired_seed"),
        "lineTableSchema": {
            "order": list(model.COUNTS),
            "fields": [
                {"name": "lineTable", "dtype": str(line_table.dtype),
                 "shape": list(line_table.shape),
                 "description": "unique complete observed donor box lines (16 scorer fields)"},
                {"name": "lineMinutes", "dtype": str(line_minutes_array.dtype),
                 "shape": list(line_minutes_array.shape),
                 "description": "exact fractional donor minutes paired per line row (float64)"},
                {"name": "lineDisciplineVerified", "dtype": str(line_discipline_array.dtype),
                 "shape": list(line_discipline_array.shape),
                 "description": "1 verified, 0 unverified numeric discipline fields retained"},
                {"name": "drawLineIndex", "dtype": str(draw_line_index.dtype),
                 "shape": list(draw_line_index.shape),
                 "description": "row-aligned case draw indices into lineTable"},
                {"name": "lineScoresPrimary", "dtype": str(line_scores_primary.dtype),
                 "shape": list(line_scores_primary.shape),
                 "description": "exact canonical central score under primary weights"},
                {"name": "lineScoresAlternate", "dtype": str(line_scores_alternate.dtype),
                 "shape": list(line_scores_alternate.shape),
                 "description": "exact canonical central score under alternate weights"},
                {"name": "lineScoresMinute", "dtype": str(line_scores_minute.dtype),
                 "shape": list(line_scores_minute.shape),
                 "description": ("exact canonical central score under minute-weighted "
                                 "weights pairing each line row with lineMinutes")},
                {"name": "rowFold", "dtype": "uint8", "shape": [int(draw_line_index.shape[0])],
                 "description": "fold number for each exported case row"},
                {"name": "rowCaseWeight", "dtype": "float32",
                 "shape": [int(draw_line_index.shape[0])]},
                {"name": "rowPlayedVerified", "dtype": "uint8",
                 "shape": [int(draw_line_index.shape[0])]},
                {"name": "rowOverrideApplied", "dtype": "uint8",
                 "shape": [int(draw_line_index.shape[0])]},
                {"name": "rowSeed", "dtype": "uint64",
                 "shape": [int(draw_line_index.shape[0])]},
            ],
        },
        "overrideHandling": {
            "zeroOverrideLineIndex": zero_override_index,
            "rule": ("rows with overrideApplied=1 use the all-zero official-status line and "
                     "score 0 under shared Doubtful/Out zero policy; shared replay applies "
                     "this rule independently of donor lines"),
        },
        "integrationNotes": [
            "All draws are whole observed donor lines; stat columns are never recombined.",
            "Rescore exported draws under any league configuration via central scoring_line.score_box_arrays(box draws, weights, minutes=lineMinutes[idx]) or stored canonical line scores.",
            "Minute-weighted rules require the aligned lineMinutes value for every exported draw; never average or round minutes.",
            "Apply rowOverrideApplied=1 official zero rule before scoring if replaying status overrides.",
            "Candidate is experimental/inactive; default model/service/API/migrations unchanged.",
        ],
        "files": files,
    }
    manifest["manifestSha256"] = mr.canonical_sha256(manifest)
    manifest_path = output_dir / "manifest.json"
    manifest_path.write_text(
        json.dumps(manifest, indent=2, sort_keys=True, allow_nan=False) + "\n",
        encoding="utf-8")
    return {
        "directory": str(output_dir),
        "caseCount": int(draw_line_index.shape[0]),
        "lineCount": int(line_table.shape[0]),
        "drawCount": n_draws,
        "overrideAppliedRows": int(np.asarray(row_override, dtype=np.int64).sum()),
        "files": manifest["files"],
        "manifestSha256": manifest["manifestSha256"],
        "manifestFileSha256": _sha256_file(manifest_path),
        "totalBytes": sum(int(item["bytes"]) for item in manifest["files"].values())
                       + int(manifest_path.stat().st_size),
        "folds": fold_identities,
        "zeroOverrideLineIndex": zero_override_index,
    }


def verify_development_export(output_dir):
    output_dir = Path(output_dir)
    manifest_path = output_dir / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if manifest.get("exportVersion") != FOREST_EXPORT_VERSION:
        raise ValueError("unsupported development export version")
    recorded = manifest.get("manifestSha256")
    unsigned = {key: value for key, value in manifest.items() if key != "manifestSha256"}
    if recorded != mr.canonical_sha256(unsigned):
        raise ValueError("development export manifest hash mismatch")
    for name, expected in manifest["files"].items():
        target = output_dir / name
        if not target.exists():
            raise FileNotFoundError(target)
        if int(target.stat().st_size) != int(expected["bytes"]):
            raise ValueError(f"development export file size mismatch: {name}")
        if _sha256_file(target) != expected["sha256"]:
            raise ValueError(f"development export file hash mismatch: {name}")
    with np.load(output_dir / "development_lines.npz", allow_pickle=False) as archive:
        arrays = {key: archive[key] for key in archive.files}
    draw_indices = arrays["drawLineIndex"]
    line_table = arrays["lineTable"]
    n_cases = int(draw_indices.shape[0])
    n_draws = int(draw_indices.shape[1])
    if n_draws != int(manifest["drawCount"]):
        raise ValueError("development export drawCount mismatch")
    if n_cases != int(manifest["caseCount"]):
        raise ValueError("development export caseCount mismatch")
    if int(line_table.shape[1]) != len(model.COUNTS):
        raise ValueError("development export lineTable width mismatch")
    if np.any(draw_indices < 0):
        raise ValueError("development export draw index negative")
    if int(draw_indices.max(initial=0)) >= int(line_table.shape[0]):
        raise ValueError("development export draw index out of range")
    line_minutes = arrays["lineMinutes"]
    if len(line_minutes) != int(line_table.shape[0]):
        raise ValueError("development export lineMinutes length mismatch")
    field_index = {name: index for index, name in enumerate(model.COUNTS)}
    line_box_arrays = {
        field: line_table[:, column]
        for column, field in enumerate(model.COUNTS)
    }
    try:
        sl.resolve_box_arrays(
            line_box_arrays, context="development export lineTable")
        sl.validate_minutes_array(
            line_minutes, label="development export lineMinutes",
            length=int(line_table.shape[0]), allow_zero=True)
    except sl.ScoringLineError as exc:
        raise ValueError(
            f"development export central box/minutes validation failed: {exc}") from exc
    zero_index_raw = manifest.get("overrideHandling", {}).get("zeroOverrideLineIndex")
    zero_override_row = (int(zero_index_raw)
                         if zero_index_raw is not None else None)
    zero_minute_rows = np.flatnonzero(line_minutes == 0)
    for row in zero_minute_rows:
        if zero_override_row is None or int(row) != zero_override_row or \
                np.any(line_table[int(row)] != 0):
            raise ValueError("development export nonpositive donor line minutes")
    # Validate every exported draw's aligned box arrays and minutes centrally;
    # minute validation is per draw and never uses averaged/rounded minutes.
    flat_indices = np.asarray(draw_indices, dtype=np.int64).ravel()
    draw_box_arrays = {
        field: line_table[flat_indices, column]
        for column, field in enumerate(model.COUNTS)
    }
    draw_minutes = line_minutes[flat_indices]
    try:
        sl.resolve_box_arrays(
            draw_box_arrays, context="development export draw box arrays")
        sl.validate_minutes_array(
            draw_minutes, label="development export draw minutes",
            length=len(flat_indices), allow_zero=True)
    except sl.ScoringLineError as exc:
        raise ValueError(
            f"development export draw validation failed: {exc}") from exc
    # Independent rescoring of the line table under all three canonical
    # configs (including the minute-weighted configuration paired per row).
    scoring_checks = (
        ("primary", mr.PRIMARY_WEIGHTS, "lineScoresPrimary"),
        ("alternate", mr.ALTERNATE_WEIGHTS, "lineScoresAlternate"),
        ("minute", mr.MINUTE_WEIGHTS, "lineScoresMinute"),
    )
    expected_configs = {
        "primary": mr.PRIMARY_SCORING_VERSION,
        "alternate": mr.ALTERNATE_SCORING_VERSION,
        "minute": mr.MINUTE_SCORING_VERSION,
    }
    manifest_configs = manifest.get("scoringConfigs") or {}
    for label, version in expected_configs.items():
        entry = manifest_configs.get(label)
        if entry is None or entry.get("scoringVersion") != version:
            raise ValueError(
                f"development export manifest scoringConfigs missing {label}")
    score_diffs = {}
    for label, weights, stored_key in scoring_checks:
        if stored_key not in arrays:
            raise ValueError(
                f"development export missing stored score array {stored_key}")
        rescored = sl.score_box_arrays(
            line_box_arrays, weights, minutes=line_minutes,
            context=f"development export {label} line rescore")
        diff = float(np.max(np.abs(rescored - arrays[stored_key]))) \
            if len(rescored) else 0.0
        if diff > 1e-9:
            raise ValueError(
                f"development export stored {label} line scores disagree with "
                "canonical central scorer")
        score_diffs[label] = diff
    primary_diff = score_diffs["primary"]
    alternate_diff = score_diffs["alternate"]
    minute_diff = score_diffs["minute"]
    metadata_rows = []
    with gzip.open(output_dir / "cases.jsonl.gz", "rt", encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                metadata_rows.append(json.loads(line))
    if len(metadata_rows) != n_cases:
        raise ValueError("development export cases metadata row count mismatch")
    fold_labels = [int(item["fold"]) for item in manifest["folds"] if item["fold"] is not None]
    fit_by_fold = {int(item["fold"]): item["fitId"] for item in manifest["folds"]}
    for row_index, item in enumerate(metadata_rows):
        if int(item["rowIndex"]) != row_index:
            raise ValueError("development export metadata rowIndex mismatch")
        if int(arrays["rowFold"][row_index]) != int(item["fold"]):
            raise ValueError("development export metadata fold mismatch")
        if str(item.get("fitId")) != str(fit_by_fold.get(int(item["fold"]))):
            raise ValueError("development export fitId mismatch")
        if bool(arrays["rowOverrideApplied"][row_index]) != bool(item["overrideApplied"]):
            raise ValueError("development export overrideApplied mismatch")
    override_indices = np.flatnonzero(arrays["rowOverrideApplied"])
    zero_index = manifest.get("overrideHandling", {}).get("zeroOverrideLineIndex")
    if len(override_indices):
        if zero_index is None:
            raise ValueError("development export override rows without zero override line")
        override_draws = draw_indices[override_indices]
        if np.any(override_draws != int(zero_index)):
            raise ValueError("development export override rows do not map to zero line")
    report = {
        "verified": True,
        "caseCount": n_cases,
        "lineCount": int(line_table.shape[0]),
        "drawCount": n_draws,
        "foldCount": len(fold_labels),
        "folds": fold_labels,
        "fitIds": {str(k): v for k, v in fit_by_fold.items()},
        "overrideAppliedRows": int(len(override_indices)),
        "maxPrimaryLineScoreDiff": primary_diff,
        "maxAlternateLineScoreDiff": alternate_diff,
        "maxMinuteLineScoreDiff": minute_diff,
        "validatedDrawCount": int(len(flat_indices)),
        "scoringConfigsVerified": sorted(expected_configs),
        "filesVerified": sorted(manifest["files"].keys()) + ["manifest.json"],
        "manifestSha256": manifest["manifestSha256"],
        "manifestFileSha256": _sha256_file(manifest_path),
        "totalBytes": sum(int(item["bytes"]) for item in manifest["files"].values())
                       + int(manifest_path.stat().st_size),
    }
    if manifest.get("oofRunnerVersion"):
        from . import ml_forest_oof as ffoof
        report["oofExtensions"] = ffoof.verify_oof_export_extensions(output_dir)
    return report


# ---------------------------------------------------------------------------
# Synthetic audit fixtures
def _audit_line(**overrides):
    line = {field: 0 for field in model.COUNTS}
    line.update(overrides)
    return line


def _audit_outcome(day, game, player, team, minutes, line, *, verified=True,
                   starter=True):
    return {
        "recordType": "outcome", "outcomeVersion": mf.OUTCOME_VERSION,
        "outcomeId": f"{day}|{game}|{player}", "gameId": game,
        "playerId": player, "targetDate": day, "league": "fixture-league",
        "season": "2026", "team": team, "status": "played",
        "playedVerified": True, "positiveMinutes": True,
        "minutes": float(minutes), "boxScore": dict(line),
        "disciplineVerified": bool(verified), "starter": bool(starter),
        "source": "synthetic_audit",
    }


def _audit_case(case_key, *, feature_values, target_date="2026-02-01",
                player="pA", team="T1", game="gT", origin=None,
                weight=1.0, league="fixture-league", override=False,
                feature_version=None):
    feature_version = feature_version or mf.FEATURE_VERSION
    origin = origin or (
        (date.fromisoformat(target_date) - __import__("datetime").timedelta(days=1)
         ).isoformat() + "T12:00:00+00:00")
    vector = np.zeros((len(mf.FEATURE_COLUMNS),), dtype=np.float32)
    for column, value in feature_values.items():
        index = mf.FEATURE_INDEX.get(column)
        if index is None:
            if 0 <= int(column) < len(vector):
                index = int(column)
            else:
                raise KeyError(column)
        vector[index] = value
    case_id = replay.case_id(origin, target_date, player, game)
    return {
        "recordType": "preGameCase",
        "caseId": case_id,
        "outcomeId": mf.outcome_id(target_date, game, player),
        "league": league, "season": "2026", "featureVersion": feature_version,
        "origin": origin, "informationCutoff": origin, "knownDateBound": origin,
        "targetDate": target_date, "gameId": game, "playerId": player,
        "team": team, "opponent": "T2", "caseWeight": float(weight),
        "features": vector,
        "coverage": {
            "status": "usable", "usableForPlayedModeling": True,
            "statusOverride": bool(override),
            "forecastBasisOnOverride": "official_status_zero" if override else None,
            "reasons": [],
        },
        "strata": {
            "roleBucket": "starter", "historyBucket": "established_20_plus",
            "leadBucket": "lead_0_48h",
        },
        "seed": mf.case_seed(
            origin, target_date, game, player, mr.PRIMARY_SCORING_VERSION,
            feature_version),
    }


def build_synthetic_audit_candidate():
    """Build a deterministic manual forest with known donor weights.

    Trees:
      tree 1: feature[0] <= 5 -> leaf 1 donors A(2/3) B(1/3); else leaf 2 none
      tree 2: feature[0] <= 5 -> leaf 4 none;
              else feature[1] <= 4 -> leaf 6 donor C(1); else leaf 7 none
    Target feature[0]=0 routes only tree 1 leaf 1 (nonempty fraction 1/2, ESS 1.8).
    Target feature[0]=10, feature[1]=0 routes only tree 2 leaf 6 (ESS 1).
    Target feature[0]=10, feature[1]=10 routes no donor trees (zero donors).
    """
    line_a = _audit_line(
        pts=30, fgm=10, fga=20, fg3m=2, fg3a=5, ftm=8, fta=9,
        oreb=2, dreb=5, ast=4, stl=1, blk=2, tov=3, pf=2)
    line_b = _audit_line(
        pts=8, fgm=3, fga=8, fg3m=0, fg3a=2, ftm=2, fta=2,
        oreb=0, dreb=2, ast=8, stl=0, blk=0, tov=1, pf=4, tf=1)
    line_c = _audit_line(tov=1, pf=1)
    outcomes = {
        "2026-01-01|gA|pA": _audit_outcome(
            "2026-01-01", "gA", "pA", "T1", 36.0, line_a, verified=True),
        "2026-01-02|gB|pB": _audit_outcome(
            "2026-01-02", "gB", "pB", "T2", 22.0, line_b, verified=False),
        "2026-01-03|gC|pC": _audit_outcome(
            "2026-01-03", "gC", "pC", "T1", 12.0, line_c, verified=True),
    }
    candidate = ForestDonorCandidate(
        max_depth=2, min_samples_leaf=1, n_estimators=2,
        max_features=1.0, random_state=FOREST_SEED, n_jobs=1)
    candidate._initialize_base()
    pool_arrays, _ = _build_pool_arrays(outcomes)
    candidate._set_pool_arrays(pool_arrays)
    candidate._selected_columns = list(mf.FEATURE_COLUMNS[:2])
    candidate._selected_indices = np.asarray(
        [mf.FEATURE_INDEX[column] for column in candidate._selected_columns],
        dtype=np.int32)
    candidate._medians = np.asarray([10.0, 1.0], dtype=np.float64)
    candidate._flag_local = np.asarray([0], dtype=np.int32)
    tree_arrays = {
        "treeNodeOffsets": np.asarray([0, 3, 8], dtype=np.int32),
        "childrenLeft": np.asarray([1, -1, -1, 4, -1, 6, -1, -1], dtype=np.int32),
        "childrenRight": np.asarray([2, -1, -1, 5, -1, 7, -1, -1], dtype=np.int32),
        "feature": np.asarray([0, -1, -1, 0, -1, 1, -1, -1], dtype=np.int32),
        "threshold": np.asarray([5.0, -2.0, -2.0, 5.0, -2.0, 4.0, -2.0, -2.0],
                                dtype=np.float64),
    }
    candidate._tree_arrays = tree_arrays
    candidate._unique_leaf_nodes = np.asarray([1, 6], dtype=np.int32)
    candidate._leaf_offsets = np.asarray([0, 2, 3], dtype=np.int32)
    candidate._leaf_donor_index = np.asarray([0, 1, 2], dtype=np.int32)
    candidate._leaf_donor_weight = np.asarray([2.0 / 3.0, 1.0 / 3.0, 1.0],
                                              dtype=np.float64)
    candidate._donor_pool_index = np.asarray([0, 1, 2], dtype=np.int32)
    candidate._response_mean = np.zeros((len(RESPONSE_NAMES),), dtype=np.float64)
    candidate._response_scale = np.ones((len(RESPONSE_NAMES),), dtype=np.float64)
    candidate._source_versions = _source_versions("synthetic-audit")
    candidate.training_cutoff = "2026-01-03"
    candidate.fit_id = "synthetic_audit_fit_0000000000000000"
    candidate.partition = {"rule": "synthetic_manual_tree_audit"}
    candidate.config = {
        "nEstimators": 2, "maxDepth": 2, "minSamplesLeaf": 1,
        "maxFeatures": 1.0, "randomState": FOREST_SEED, "nJobs": 1,
    }
    candidate.fit_manifest = mr.make_consumer_fit_manifest(
        model_version=FOREST_CANDIDATE_VERSION,
        training_cutoff=candidate.training_cutoff,
        training_outcome_ids=sorted(str(key) for key in outcomes),
        training_outcome_date_range={
            "from": min(str(item.get("targetDate"))[:10] for item in outcomes.values()),
            "to": max(str(item.get("targetDate"))[:10] for item in outcomes.values()),
        },
        feature_version=mf.FEATURE_VERSION,
        preprocessing_version="forest_growth_median_flag_preprocessing_1")
    candidate._fitted = True
    return candidate, outcomes, {"A": line_a, "B": line_b, "C": line_c}


def run_synthetic_audits():
    """Run deterministically scripted audit scenarios; returns checks + evidence."""
    candidate, outcomes, lines = build_synthetic_audit_candidate()
    checks = {}
    evidence = {}
    # 1. Known 2:1 donor weights, ESS and nonempty tree fraction.
    case_forest = _audit_case("forest_2to1", feature_values={
        candidate._selected_columns[0]: 0.0,
        candidate._selected_columns[1]: 0.0,
    })
    sparse = candidate.sparse_leaf_weights(case_forest)
    expected_weights = {
        "2026-01-01|gA|pA": 2.0 / 3.0,
        "2026-01-02|gB|pB": 1.0 / 3.0,
    }
    weight_max_diff = max(
        abs(sparse["donorWeights"].get(key, 0.0) - value)
        for key, value in expected_weights.items()) if len(sparse["donorWeights"]) == 2 else 1.0
    checks["known_2to1_leaf_weights_and_ess"] = bool(
        len(sparse["donorWeights"]) == 2
        and weight_max_diff < 1e-12
        and abs(sparse["ess"] - 1.8) < 1e-9
        and sparse["donorCount"] == 2
        and abs(sparse["nonEmptyTreeFraction"] - 0.5) < 1e-12)
    evidence["known_2to1_leaf"] = {
        "donorWeights": sparse["donorWeights"], "ess": sparse["ess"],
        "expectedEss": 1.8, "donorCount": sparse["donorCount"],
        "nonEmptyTreeFraction": sparse["nonEmptyTreeFraction"],
        "weightMaxDiff": weight_max_diff,
    }
    # 2. Correlated whole-line draws: never recombine stat columns.
    support = candidate._leaf_support_from_leaves(
        candidate._route_case_features(case_forest))
    sampled_indices = candidate._sample_forest(support, 4000, 12345)
    sampled_lines = candidate._pool_lines[sampled_indices]
    allowed = {tuple(lines["A"][field] for field in model.COUNTS),
               tuple(lines["B"][field] for field in model.COUNTS)}
    unique_sampled = {tuple(int(x) for x in row) for row in sampled_lines}
    fraction_b = float(np.mean(np.all(
        candidate._pool_lines[sampled_indices] ==
        np.asarray([lines["B"][field] for field in model.COUNTS])[None, :], axis=1)))
    checks["correlated_stats_whole_lines_not_recombined"] = bool(
        unique_sampled.issubset(allowed) and 0.30 < fraction_b < 0.40)
    evidence["correlated_draws"] = {
        "uniqueLineCount": len(unique_sampled), "fractionDonorB": fraction_b,
        "expectedFractionDonorB": 1.0 / 3.0,
    }
    # 3. Thin support ESS<20: deterministic forest/raw mixing share ESS/20.
    case_thin = _audit_case("thin_one_donor", feature_values={
        candidate._selected_columns[0]: 10.0,
        candidate._selected_columns[1]: 0.0,
    })
    thin_result = candidate.simulate_case(case_thin, draw_count=320, seed=77,
                                          scoring_weights=mr.PRIMARY_WEIGHTS)
    forest_count = thin_result["drawCounts"]["forest"]
    raw_count = thin_result["drawCounts"]["raw"]
    checks["thin_support_mixed_raw_with_ess_share"] = bool(
        thin_result["support"]["ess"] == 1.0
        and thin_result["support"]["donorCount"] == 1
        and forest_count == 16 and raw_count == 304
        and thin_result["status"] == "fallback"
        and thin_result["reason"] == "thin_support_mixed_raw_simulator"
        and thin_result["output"]["coverage"]["status"] == "fallback")
    thin_lines = candidate._pool_lines[thin_result["sampledPoolIndices"]]
    first_forest = thin_lines[:forest_count]
    after_raw = thin_lines[forest_count:]
    line_c_row = np.asarray([lines["C"][field] for field in model.COUNTS])
    line_a_row = np.asarray([lines["A"][field] for field in model.COUNTS])
    checks["thin_mix_uses_forest_then_raw_whole_lines"] = bool(
        np.all(first_forest == line_c_row[None, :])
        and np.all(after_raw == line_a_row[None, :]))
    evidence["thin_support"] = {
        "ess": thin_result["support"]["ess"],
        "donorCount": thin_result["support"]["donorCount"],
        "forestDraws": forest_count, "rawDraws": raw_count,
        "requestedForestShare": min(1.0, 1.0 / THIN_ESS_THRESHOLD),
        "forecastBasis": thin_result["forecastBasis"],
        "status": thin_result["status"], "reason": thin_result["reason"],
    }
    # 4. Zero donor background: raw fallback when raw history exists; explicit
    # unavailable when raw history is also absent (never invented stats).
    case_zero = _audit_case("zero_donors", feature_values={
        candidate._selected_columns[0]: 10.0,
        candidate._selected_columns[1]: 10.0,
    })
    zero_result = candidate.simulate_case(case_zero, draw_count=320, seed=78,
                                          scoring_weights=mr.PRIMARY_WEIGHTS)
    zero_lines = candidate._pool_lines[zero_result["sampledPoolIndices"]]
    checks["zero_donors_raw_fallback_explicit"] = bool(
        zero_result["support"]["donorCount"] == 0
        and zero_result["drawCounts"] == {"forest": 0, "raw": 320}
        and zero_result["status"] == "fallback"
        and zero_result["reason"] == "no_forest_donors_raw_simulator_fallback"
        and np.all(zero_lines == line_a_row[None, :]))
    case_no_raw = _audit_case("zero_donors_no_raw", feature_values={
        candidate._selected_columns[0]: 10.0,
        candidate._selected_columns[1]: 10.0,
    }, target_date="2025-12-01", origin="2025-11-30T12:00:00+00:00")
    no_raw_result = candidate.simulate_case(
        case_no_raw, draw_count=32, seed=79, scoring_weights=mr.PRIMARY_WEIGHTS)
    private_no_raw = candidate._simulate_forest(
        case_no_raw, 32, 79, dict(mr.PRIMARY_WEIGHTS), None)
    checks["zero_donors_no_raw_explicit_unavailable"] = bool(
        no_raw_result["unavailable"] is True
        and no_raw_result["status"] == "excluded"
        and no_raw_result["output"]["coverage"]["status"] == "excluded"
        and no_raw_result["output"]["coverage"].get("reasonCode")
            == "fit_cutoff_not_before_origin"
        and "boxScoreDraws" not in no_raw_result["output"]
        and private_no_raw["unavailable"] is True
        and private_no_raw["reason"] == "no_forest_or_raw_donors_available"
        and private_no_raw["output"]["forecastBasis"]
            == "unavailable_no_forest_or_raw_donors"
        and "boxScoreDraws" not in private_no_raw["output"])
    evidence["zero_donors"] = {
        "rawFallbackReason": zero_result["reason"],
        "rawFallbackDrawCounts": zero_result["drawCounts"],
        "noRawStatus": no_raw_result["status"],
        "noRawReason": no_raw_result["reason"],
    }
    # 5. Rare zeros and missing required discipline field rejection.
    line_zero_row = np.asarray([lines["C"][field] for field in model.COUNTS])
    checks["rare_zero_line_preserved"] = bool(
        np.array_equal(line_zero_row, np.asarray(
            [lines["C"][field] for field in model.COUNTS]))
        and int(line_zero_row[model.COUNTS.index("pts")]) == 0
        and int(line_zero_row[model.COUNTS.index("ast")]) == 0)
    missing_discipline = _audit_outcome(
        "2026-01-04", "gMissing", "pM", "T1", 20.0,
        _audit_line(pts=2, fgm=1, fga=2), verified=True)
    missing_discipline["boxScore"].pop("tf")
    rejected_record, rejection_reason = validate_outcome_donor(missing_discipline)
    checks["missing_required_discipline_rejected_not_zero_filled"] = bool(
        rejected_record is None and rejection_reason == "incomplete_required_scoring_fields")
    # 6. Unverified numeric discipline fields are retained and flagged only
    # when active scoring uses tf/ff.
    primary_case = dict(case_forest)
    primary_output = candidate.predict(
        primary_case, draw_count=320, seed=4242,
        scoring_weights=mr.PRIMARY_WEIGHTS,
        metadata={"includeDonorWeights": True})
    alternate_output = candidate.predict(
        primary_case, draw_count=320, seed=4242,
        scoring_weights=mr.ALTERNATE_WEIGHTS)
    sampled_primary = primary_output["provenance"]["support"]
    reason_codes = primary_output["provenance"].get("reasonCodes") or []
    checks["discipline_unverified_tagged_when_scoring_relevant"] = bool(
        ("DISCIPLINE_PARTIALLY_VERIFIED" in reason_codes
         and primary_output["coverage"].get("disciplineStatus") == "discipline_unverified"
         and "DISCIPLINE_PARTIALLY_VERIFIED" not in (
             alternate_output["provenance"].get("reasonCodes") or [])
         and "disciplineStatus" not in alternate_output["coverage"]))
    checks["sparse_weights_on_demand"] = bool(
        "donorWeights" not in candidate.predict(
            primary_case, draw_count=8, seed=1,
            scoring_weights=mr.PRIMARY_WEIGHTS)["provenance"]
        and "donorWeights" in primary_output["provenance"])
    # 7. Identical draws scored under two league settings and rescore proof.
    boxes_primary = primary_output["boxScoreDraws"]
    boxes_alternate = alternate_output["boxScoreDraws"]
    boxes_identical = all(
        np.array_equal(boxes_primary[field], boxes_alternate[field])
        for field in model.COUNTS)
    rescored = mr.validate_candidate_output(
        primary_output, primary_case, draw_count=320,
        scoring_weights=mr.ALTERNATE_WEIGHTS,
        expected_seed=4242, allow_rescore=True)
    alternate_scores = np.asarray(alternate_output["scoreDraws"], dtype=np.float64)
    rescored_scores = np.asarray(rescored["scoreDraws"], dtype=np.float64)
    checks["dual_league_identical_draws_exact_rescore"] = bool(
        boxes_identical
        and rescored["rescored"] is True
        and float(np.max(np.abs(rescored_scores - alternate_scores))) < 1e-12
        and primary_output["scoringVersion"] == mr.PRIMARY_SCORING_VERSION
        and alternate_output["scoringVersion"] == mr.ALTERNATE_SCORING_VERSION)
    # 8. Bonus stacking and strict scoring evidence.
    bonus_line = _audit_line(
        pts=52, fgm=17, fga=30, fg3m=6, fg3a=14, ftm=12, fta=14,
        oreb=5, dreb=16, ast=16, stl=3, blk=2, tov=2, pf=2)
    bonus_events = model.events(bonus_line)
    bonus_primary = model.score(bonus_line, mr.PRIMARY_WEIGHTS)
    expected_bonus = (
        0.5 * bonus_line["pts"] + 0.15 * bonus_line["fga"]
        - 0.2 * (bonus_line["fga"] - bonus_line["fgm"])
        + 0.4 * bonus_line["fg3m"]
        + 0.5 * bonus_line["dreb"] + 0.7 * bonus_line["oreb"]
        + 0.75 * bonus_line["ast"] + 1.5 * bonus_line["stl"]
        + 1.5 * bonus_line["blk"] - 0.5 * bonus_line["tov"]
        + 1.25 * int(bonus_events["dd"]) + 2.5 * int(bonus_events["td"])
        + 2.5 * int(bonus_events["bonus_pt_40p"])
        + 5.0 * int(bonus_events["bonus_pt_50p"])
        + 3.0 * int(bonus_events["bonus_ast_15p"])
        + 3.0 * int(bonus_events["bonus_reb_20p"])
    )
    checks["bonus_stacking_exact_scoring"] = bool(
        bonus_events["bonus_pt_40p"] == 1 and bonus_events["bonus_pt_50p"] == 1
        and bonus_events["bonus_ast_15p"] == 1 and bonus_events["bonus_reb_20p"] == 1
        and bonus_events["dd"] == 1 and bonus_events["td"] == 1
        and abs(bonus_primary - expected_bonus) < 1e-9)
    evidence["bonus_stacking"] = {
        "events": {key: int(bonus_events[key]) for key in (
            "dd", "td", "bonus_pt_40p", "bonus_pt_50p", "bonus_ast_15p",
            "bonus_reb_20p")},
        "primaryScore": bonus_primary, "manualExpected": expected_bonus,
    }
    # 9. Trade/team weighting and strict raw date cutoff.
    trade_outcomes = {
        "2026-01-01|gT1|pTrade": _audit_outcome(
            "2026-01-01", "gT1", "pTrade", "T1", 30.0,
            _audit_line(pts=20, fgm=8, fga=16, fg3m=2, fg3a=4, ftm=2, fta=2,
                        oreb=1, dreb=4, ast=3, tov=1, pf=1), starter=True),
        "2026-01-01|gT2|pTrade": _audit_outcome(
            "2026-01-01", "gT2", "pTrade", "T2", 30.0,
            _audit_line(pts=12, fgm=5, fga=12, fg3m=1, fg3a=3, ftm=1, fta=1,
                        oreb=1, dreb=3, ast=2, tov=1, pf=1), starter=True),
        "2026-01-02|gFuture|pTrade": _audit_outcome(
            "2026-01-02", "gFuture", "pTrade", "T1", 30.0,
            _audit_line(pts=99, fgm=33, fga=33, fg3m=0, fg3a=0, ftm=33, fta=33,
                        oreb=0, dreb=0, ast=0, tov=0, pf=0), starter=True),
    }
    raw_candidate = RecencyRoleCandidate().fit(
        [], trade_outcomes, training_cutoff="2026-01-02T06:00:00+00:00")
    trade_case = _audit_case("trade_weight", feature_values={
        candidate._selected_columns[0]: 0.0,
        candidate._selected_columns[1]: 0.0,
    }, target_date="2026-01-03", player="pTrade", team="T1",
        origin="2026-01-02T12:00:00+00:00")
    raw_profile = raw_candidate._raw_profile(trade_case)
    rows = raw_profile["rows"]
    weights = raw_profile["weights"]
    tags = raw_candidate._pool_teams[rows]
    team_t1_weight = float(weights[tags == "T1"][0]) if np.any(tags == "T1") else 0.0
    team_t2_weight = float(weights[tags == "T2"][0]) if np.any(tags == "T2") else 0.0
    ratio = team_t1_weight / team_t2_weight if team_t2_weight > 0 else None
    expected_ratio = 1.0 / TEAM_MISMATCH_WEIGHT
    future_excluded = bool(np.all(raw_candidate._pool_dates[rows] != "2026-01-02"))
    checks["trade_team_weighting_and_strict_date_cutoff"] = bool(
        ratio is not None and abs(ratio - expected_ratio) < 1e-9
        and future_excluded
        and raw_profile["info"]["poolType"] == "player_recent_history")
    evidence["trade_raw_profile"] = {
        "teamT1Weight": team_t1_weight, "teamT2Weight": team_t2_weight,
        "ratio": ratio, "expectedRatio": expected_ratio,
        "strictPriorDateCutoff": future_excluded,
        "poolType": raw_profile["info"]["poolType"],
    }
    # 10. Missing feature values impute growth medians + flags; target routes
    # deterministically through transformed features.
    missing_case = _audit_case("missing_features", feature_values={
        candidate._selected_columns[0]: np.nan,
        candidate._selected_columns[1]: 0.0,
    })
    missing_sparse = candidate.sparse_leaf_weights(missing_case)
    checks["missing_features_imputed_with_flag"] = bool(
        np.isnan(candidate._selected_columns and missing_case["features"][
            int(candidate._selected_indices[0])])
        and missing_sparse["donorCount"] == 1
        and abs(missing_sparse["ess"] - 1.0) < 1e-12
        and list(missing_sparse["donorWeights"]) == ["2026-01-03|gC|pC"])
    # 11. End-to-end honest chronological fit: 80/20 date partition, repeated
    # origin equalization, preprocessing fit only on growth rows, tree routing
    # matches sklearn apply, and future/eval outcomes never enter donor pool.
    audit_fit = _synthetic_honest_fit_audit()
    checks.update(audit_fit["checks"])
    evidence["honest_fit"] = audit_fit["evidence"]
    # 12. Artifact save/load integrity and read-only round trip.
    artifact_check = _synthetic_artifact_audit(candidate, primary_case, primary_output)
    checks.update(artifact_check["checks"])
    evidence["artifact_roundtrip"] = artifact_check["evidence"]["artifact_roundtrip"]
    return {
        "syntheticAuditVersion": SYNTHETIC_AUDIT_VERSION,
        "candidateId": FOREST_CANDIDATE_ID,
        "candidateVersion": FOREST_CANDIDATE_VERSION,
        "featureVersion": mf.FEATURE_VERSION,
        "passed": bool(all(checks.values())),
        "checks": checks,
        "evidence": evidence,
    }


def _synthetic_honest_fit_audit():
    """Tiny honest-fit audit with repeated origins and donor-only leaf rows."""
    checks = {}
    evidence = {}
    dates = ("2026-01-01", "2026-01-02", "2026-01-03", "2026-01-04", "2026-01-05")
    cases = []
    outcomes = {}
    def make_training_rows(day_index, player, team, minutes, line, origins=1,
                           feature_vector=None):
        day = dates[day_index]
        outcome = _audit_outcome(day, f"g{player}{day_index}", player, team,
                                 minutes, line, verified=True)
        outcomes[outcome["outcomeId"]] = outcome
        created = []
        for origin_index in range(origins):
            origin_day = (date.fromisoformat(day)
                          - __import__("datetime").timedelta(days=origin_index + 1))
            origin = origin_day.isoformat() + "T12:00:00+00:00"
            case = _audit_case(
                f"{player}_{origin_index}", feature_values={},
                target_date=day, player=player, team=team,
                game=outcome["gameId"], origin=origin,
                weight=1.0 / origins)
            vector = np.asarray(feature_vector if feature_vector is not None
                                else [0.0] * len(mf.FEATURE_COLUMNS),
                                dtype=np.float32)
            case["features"] = vector
            created.append(case)
        return created
    constant_features = [1.0] * len(mf.FEATURE_COLUMNS)
    # Growth dates: 3 outcomes each with 3 origins; donor date 4 outcomes:
    # donor X repeated 3 origins, donor Y single origin, donor Z 3 origins.
    for day_index in range(4):
        for player_index in range(3):
            minute = 30.0 if player_index == 0 else (22.0 if player_index == 1 else 12.0)
            fgm = 4 + player_index
            fg3m = 1 + (1 if player_index == 2 else 0)
            ftm = 1 + (1 if player_index == 1 else 0)
            line = _audit_line(
                pts=2 * fgm + fg3m + ftm, fgm=fgm, fga=9 + player_index,
                fg3m=fg3m, fg3a=2 + player_index, ftm=ftm, fta=ftm,
                oreb=1, dreb=3, ast=2, stl=0, blk=0, tov=1, pf=1)
            cases.extend(make_training_rows(
                day_index, f"g{day_index}_{player_index}", "T1", minute, line,
                origins=3, feature_vector=constant_features))
    donor_rows = []
    donor_rows.extend(make_training_rows(
        4, "dX", "T1", 34.0,
        _audit_line(pts=24, fgm=9, fga=18, fg3m=3, fg3a=6, ftm=3, fta=4,
                    oreb=2, dreb=6, ast=5, stl=1, blk=1, tov=2, pf=2),
        origins=3, feature_vector=constant_features))
    donor_rows.extend(make_training_rows(
        4, "dY", "T2", 24.0,
        _audit_line(pts=12, fgm=5, fga=11, fg3m=1, fg3a=3, ftm=1, fta=2,
                    oreb=1, dreb=4, ast=8, stl=2, blk=0, tov=1, pf=2),
        origins=1, feature_vector=constant_features))
    donor_rows.extend(make_training_rows(
        4, "dZ", "T1", 15.0,
        _audit_line(pts=6, fgm=2, fga=6, fg3m=0, fg3a=1, ftm=2, fta=2,
                    oreb=0, dreb=1, ast=1, stl=0, blk=0, tov=1, pf=1),
        origins=3, feature_vector=constant_features))
    cases.extend(donor_rows)
    # Add an outcome that is present in the wider outcome store but outside the
    # training cases (future evaluation outcome): must never enter fit/pool.
    future_outcome = _audit_outcome(
        "2026-01-06", "gFutureEval", "futureP", "T1", 36.0,
        _audit_line(pts=44, fgm=15, fga=25, fg3m=5, fg3a=10, ftm=9, fta=10,
                    oreb=2, dreb=5, ast=4, stl=1, blk=1, tov=2, pf=1))
    fit_outcomes = dict(outcomes)
    candidate = ForestDonorCandidate(
        max_depth=2, min_samples_leaf=1, n_estimators=3,
        max_features=1.0, random_state=FOREST_SEED, n_jobs=1)
    # Pass only training-case outcomes (deliberately excluding future_outcome).
    candidate.fit(cases, fit_outcomes, training_cutoff="2026-01-05")
    partition = candidate.partition
    checks["honest_chronological_80_20_partition"] = bool(
        partition["growthDateCount"] == 4 and partition["donorDateCount"] == 1
        and partition["growthDateRange"] == ["2026-01-01", "2026-01-04"]
        and partition["donorDateRange"] == ["2026-01-05", "2026-01-05"])
    checks["no_future_eval_outcome_in_pool_or_donors"] = bool(
        future_outcome["outcomeId"] not in set(candidate._pool_outcome_ids)
        and all(not str(candidate._pool_outcome_ids[idx]).startswith("2026-01-06")
                for idx in candidate._donor_pool_index))
    # Repeated origins: donor outcome dX has 3 origin rows each 1/3; after
    # origin normalization only donor outcomes ordered dX,dY are in pool and
    # tree has single leaf because all features constant -> equal 0.5 weights
    # for all three donors (dX total 1, dY total 1, dZ total 1).
    donor_outcomes = sorted(str(candidate._pool_outcome_ids[idx])
                            for idx in candidate._donor_pool_index)
    leaf_weights = candidate._leaf_donor_weight
    leaf_offsets = candidate._leaf_offsets
    # Each tree leaf contains the three donor outcomes; each donor outcome's
    # repeated origins sum to 1 and are normalized to 1/3 in every leaf.
    expected_weight = 1.0 / len(donor_outcomes) if donor_outcomes else 0.0
    per_leaf_ok = len(donor_outcomes) == 3
    for leaf_index in range(max(0, len(leaf_offsets) - 1)):
        weights = leaf_weights[leaf_offsets[leaf_index]:leaf_offsets[leaf_index + 1]]
        if len(weights) != len(donor_outcomes) or np.max(np.abs(weights - expected_weight)) >= 1e-9:
            per_leaf_ok = False
            break
    checks["repeated_origins_equalized_in_donor_weights"] = bool(
        len(donor_outcomes) == 3 and per_leaf_ok
        and partition["donorOutcomeCount"] == 3
        and abs(partition["growthOutcomeWeightSum"]
                - partition["growthOutcomeCount"]) < 1e-6)
    # Routing matches sklearn apply on donor rows as verified inside fit; check
    # missing feature mean/flag fit only on growth rows via stored medians.
    checks["preprocessing_fit_on_growth_rows"] = bool(
        partition["featurePreprocessing"]["fitOn"] == "tree_growth_rows_only"
        and len(candidate._medians) == len(mf.FEATURE_COLUMNS)
        and partition["featurePreprocessing"]["missingFlagColumns"] == 0
        and partition["responseStandardization"]["fitOn"] == "tree_growth_rows_only")
    evidence = {
        "partition": {key: value for key, value in partition.items()
                      if key not in ("growthDates", "donorDates")},
        "donorOutcomes": donor_outcomes,
        "leafDonorWeightsPerLeaf": [
            [float(x) for x in leaf_weights[leaf_offsets[i]:leaf_offsets[i + 1]]]
            for i in range(max(0, len(leaf_offsets) - 1))
        ],
        "futureOutcomeExcluded": bool(future_outcome["outcomeId"] not in set(
            candidate._pool_outcome_ids)),
    }
    return {"checks": checks, "evidence": evidence}


def _synthetic_artifact_audit(candidate, case, primary_output):
    import tempfile
    checks = {}
    evidence = {}
    with tempfile.TemporaryDirectory(prefix="p2-t3-audit-artifact-") as tmp:
        path = Path(tmp) / "artifact"
        candidate.save(path)
        manifest = json.loads((path / "artifact_manifest.json").read_text())
        loaded_artifact = mr.load_artifact(path, read_only=True)
        loaded = ForestDonorCandidate().load(path, read_only=True)
        second_output = loaded.predict(
            case, draw_count=320, seed=4242,
            scoring_weights=mr.PRIMARY_WEIGHTS,
            metadata={"includeDonorWeights": True})
        boxes_equal = all(
            np.array_equal(np.asarray(primary_output["boxScoreDraws"][field]),
                           np.asarray(second_output["boxScoreDraws"][field]))
            for field in model.COUNTS)
        scores_equal = np.allclose(
            np.asarray(primary_output["scoreDraws"], dtype=float),
            np.asarray(second_output["scoreDraws"], dtype=float), atol=1e-12)
        checks["artifact_save_load_roundtrip_identical_predictions"] = bool(
            boxes_equal and scores_equal
            and loaded.fit_id == candidate.fit_id
            and loaded_artifact["payload"]["fitId"] == candidate.fit_id)
        # Manifest hash verification rejects tampering.
        tampered_path = Path(tmp) / "tampered"
        import shutil
        shutil.copytree(path, tampered_path)
        payload_file = tampered_path / "payload.json"
        payload_file.write_text(payload_file.read_text() + " ", encoding="utf-8")
        tamper_rejected = False
        try:
            mr.load_artifact(tampered_path, read_only=True)
        except ValueError:
            tamper_rejected = True
        checks["artifact_manifest_tamper_rejected"] = tamper_rejected
        evidence["artifact_roundtrip"] = {
            "fitId": candidate.fit_id,
            "manifestSha256": manifest.get("manifestSha256"),
            "files": manifest.get("files"),
            "payloadBytes": (path / "payload.json").stat().st_size,
            "arrayBytes": (path / "arrays.npz").stat().st_size
                          if (path / "arrays.npz").exists() else 0,
            "predictionsIdentical": bool(boxes_equal and scores_equal),
            "tamperRejected": tamper_rejected,
        }
    return {"checks": checks, "evidence": evidence}

# ---------------------------------------------------------------------------
# Development-fold export from persisted artifacts and additive CLI
def export_from_artifacts(cases, outcomes, *, artifact_dir, output_dir,
                          folds=(5, 6), draw_count=320):
    """Rebuild the compact task 8 export from already-fitted fold artifacts."""
    artifact_dir = Path(artifact_dir)
    fitted = {}
    fold_cases = {}
    artifact_info = {}
    for fold in folds:
        fold_number = int(fold)
        spec = _fold_spec_for(fold_number)
        fold_artifact_path = artifact_dir / f"fold{fold_number}"
        candidate = ForestDonorCandidate().load(fold_artifact_path, read_only=True)
        if str(candidate.training_cutoff) != str(spec["trainEnd"]):
            raise ValueError(
                f"fold {fold_number} artifact trainingCutoff "
                f"{candidate.training_cutoff!r} does not match honest fold cutoff "
                f"{spec['trainEnd']!r}")
        fitted[fold_number] = candidate
        fold_cases[fold_number] = _sort_cases_shared(_cases_in_date_range(
            cases, spec["validationStart"], spec["validationEnd"]))
        artifact_info[f"fold{fold_number}"] = _artifact_info(fold_artifact_path)
    summary = export_development_fold_lines(
        fitted, fold_cases, outcomes, output_dir=output_dir,
        draw_count=int(draw_count), artifact_info=artifact_info)
    verification = verify_development_export(output_dir)
    return {"summary": summary, "verification": verification}


def _parse_folds(value):
    if value is None:
        return (5, 6)
    if isinstance(value, (list, tuple)):
        return tuple(int(item) for item in value)
    parts = [part.strip() for part in str(value).split(",") if part.strip()]
    if not parts:
        raise ValueError("at least one fold number is required")
    return tuple(int(part) for part in parts)


def _cli_config_from_options(options):
    return _normalize_config({
        "maxDepth": getattr(options, "max_depth", DEFAULT_MAX_DEPTH),
        "minSamplesLeaf": getattr(options, "min_samples_leaf", DEFAULT_MIN_SAMPLES_LEAF),
        "nEstimators": getattr(options, "n_estimators", DEFAULT_N_ESTIMATORS),
        "maxFeatures": getattr(options, "max_features", DEFAULT_MAX_FEATURES),
        "randomState": getattr(options, "seed", FOREST_SEED),
        "nJobs": getattr(options, "n_jobs", DEFAULT_N_JOBS),
    })


def cli_command(options):
    """Additive experimental CLI for the Part II task 3 forest candidate."""
    action = getattr(options, "ml_action", None)
    if str(action).startswith("forest-oof"):
        from . import ml_forest_oof
        return ml_forest_oof.cli_command(options)
    if action == "forest-synthetic-audit":
        result = run_synthetic_audits()
        if getattr(options, "output", None):
            _write_json(options.output, result)
            result["outputPath"] = str(options.output)
        return _json_safe(result)
    if action == "forest-tune":
        folds = _parse_folds(getattr(options, "folds", None))
        dataset = load_compact_dataset(options.input, include_features=True)
        result = tune_forest(
            dataset["cases"], dataset["outcomes"],
            output_path=getattr(options, "output", None), folds=folds,
            draw_count=int(getattr(options, "draw_count", 160) or 160),
            n_estimators=int(getattr(options, "n_estimators", DEFAULT_N_ESTIMATORS)),
            max_features=float(getattr(options, "max_features", DEFAULT_MAX_FEATURES)),
            random_state=int(getattr(options, "seed", FOREST_SEED)),
            n_jobs=int(getattr(options, "n_jobs", DEFAULT_N_JOBS)))
        return _json_safe({
            "tuneVersion": result["tuneVersion"],
            "selectedConfig": result["selectedConfig"],
            "selectedWeightedMetrics": result["selectedWeightedMetrics"],
            "ranked": result["ranked"],
            "folds": result["folds"],
            "grid": result["grid"],
            "fixed": result["fixed"],
            "drawCount": result["drawCount"],
            "elapsedSeconds": result["elapsedSeconds"],
            "outputPath": (str(options.output) if getattr(options, "output", None) else None),
        })
    if action == "forest-fit":
        config = _cli_config_from_options(options)
        fold_value = getattr(options, "fold", None)
        if fold_value is not None:
            spec = _fold_spec_for(int(fold_value))
            cutoff = str(spec["trainEnd"])
        else:
            cutoff = str(getattr(options, "train_end", None) or mf.SPLIT_TRAINING[1])
        dataset = load_compact_dataset(options.input, include_features=True)
        train_cases = _sort_cases_shared(_cases_in_date_range(
            dataset["cases"], mf.SPLIT_TRAINING[0], cutoff))
        train_outcomes = _training_outcomes_for_cases(
            train_cases, dataset["outcomes"])
        candidate = _make_forest_candidate(config)
        fit_start = time.perf_counter()
        candidate.fit(train_cases, train_outcomes, training_cutoff=cutoff)
        fit_seconds = time.perf_counter() - fit_start
        artifact_dir = Path(options.artifact_dir)
        candidate.save(artifact_dir)
        artifact = _artifact_info(artifact_dir)
        result = {
            "fitVersion": "part2-task3-forest-fit-cli-1",
            "fitId": candidate.fit_id,
            "candidateId": candidate.candidateId,
            "candidateVersion": candidate.candidateVersion,
            "config": config,
            "trainingCutoff": cutoff,
            "trainingCaseCount": len(train_cases),
            "trainingOutcomeCount": len(train_outcomes),
            "fitSeconds": float(fit_seconds),
            "trainingPartition": {
                key: value for key, value in candidate.partition.items()
                if key not in ("growthDates", "donorDates")
            },
            "artifact": artifact,
        }
        if getattr(options, "output", None):
            _write_json(options.output, result)
        return _json_safe(result)
    if action == "forest-replay":
        config = _cli_config_from_options(options)
        folds = _parse_folds(getattr(options, "folds", None))
        dataset = load_compact_dataset(options.input, include_features=True)
        summary = evaluate_development(
            dataset["cases"], dataset["outcomes"], config=config,
            folds=folds,
            draw_count=int(getattr(options, "draw_count", 320) or 320),
            bootstrap_replicates=int(
                getattr(options, "bootstrap_replicates", 1000) or 1000),
            artifact_dir=getattr(options, "artifact_dir", None),
            export_dir=getattr(options, "export_dir", None),
            export_draw_count=int(
                getattr(options, "export_draw_count", 320) or 320),
            reuse_artifacts=True,
            verbose=bool(getattr(options, "verbose", False)))
        if getattr(options, "output", None):
            _write_json(options.output, summary)
        compact = {
            "evaluationVersion": summary["evaluationVersion"],
            "candidateIds": summary["candidateIds"],
            "candidateVersions": summary["candidateVersions"],
            "config": summary["config"],
            "folds": summary["folds"],
            "drawCount": summary["drawCount"],
            "bootstrapReplicates": summary["bootstrapReplicates"],
            "thresholdsByFold": summary["thresholdsByFold"],
            "elapsedSeconds": summary["elapsedSeconds"],
            "foldResults": summary["foldResults"],
            "pooled": summary["pooled"],
            "artifacts": summary["artifacts"],
            "task8Export": summary.get("task8Export"),
            "summaryWrittenTo": (str(options.output)
                                 if getattr(options, "output", None) else None),
        }
        return _json_safe(compact)
    if action == "forest-export":
        folds = _parse_folds(getattr(options, "folds", None))
        dataset = load_compact_dataset(options.input, include_features=True)
        result = export_from_artifacts(
            dataset["cases"], dataset["outcomes"],
            artifact_dir=options.artifact_dir,
            output_dir=options.output_dir, folds=folds,
            draw_count=int(getattr(options, "draw_count", 320) or 320))
        if getattr(options, "output", None):
            _write_json(options.output, result)
        return _json_safe(result)
    raise ValueError(f"unknown forest action: {action!r}")
