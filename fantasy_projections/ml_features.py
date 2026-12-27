"""Shared point-in-time feature builder for Part II machine-learning challengers.

The builder reuses Part I's origin evidence, identity resolution, role HMM,
team context, scorer and closing helpers.  A case is one player/game/forecast
origin with a fixed ordered numeric feature vector and a separate aligned
missingness vector.  Outcomes are returned separately and are never read while
building pregame features.

Missing values are JSON ``null`` (Python ``None``; ``NaN`` in the compressed
float feature matrix) with ``1`` in the aligned missingness vector; an observed
zero is ``0.0`` with missingness ``0``.  Feature preprocessing/imputation is
deliberately left to the candidate and is fit only on the selected training
block.
"""
from __future__ import annotations

import copy
import gzip
import hashlib
import json
import math
import sqlite3
from collections import Counter, defaultdict
from datetime import date, datetime, timedelta, timezone

import numpy as np

from . import form as form_model
from . import grading_evidence
from . import model as model_module
from . import replay_origin as replay
from . import scoring_line as scoring_line_module

FEATURE_VERSION = "pit-ml-features-2"
FEATURE_CONTRACT_VERSION = "origin-only-feature-contract-1"
# A16a: outcome/scoring-line contract now validates complete coherent lines and
# pairs fractional minutes with minute-weighted rules.  Bump the feature
# contract/dataset/fixture/output compatibility versions so earlier cached
# records/fits built under the count-only scoring assumptions are invalidated.
# A12b: origin-only feature schema/version (pit-ml-features-2) retires the
# leaked outcome-agreement columns while preserving the 283-column order.
CONTRACT_VERSION = "part2-task1-shared-contract-2"
DATASET_VERSION = "part2-task1-feature-dataset-2"
OUTCOME_VERSION = "part2-task1-outcome-record-2"
GRADING_RECORD_VERSION = "origin-grading-1"
CASE_UNIVERSE_VERSION = "origin-only-case-universe-1"
ORIGIN_UNIVERSE_VERSION = "origin-universe-1"
LEGACY_LEAKED_FEATURE_VERSIONS = ("pit-ml-features-1",)
LEAKED_FEATURE_COLUMNS = ("team_origin_confirmed", "team_identity_outcome_fallback")
ORIGIN_ONLY_CONFIDENCE_COLUMNS = (
    "origin_schedule_matchup_confirmed", "origin_team_membership_verified",
)
# Canonical primary league id (Sleeper league 1411448359499075584) used when a
# real-DB export does not override --league.  Fixture builders always pass
# their own league id explicitly.
DEFAULT_LEAGUE_ID = "1411448359499075584"

LEAD_BUCKETS = (
    (0.0, 48.0, "lead_0_48h"),
    (48.0, 120.0, "lead_48_120h"),
    (120.0, None, "lead_120h_plus"),
)
LEAD_BUCKET_NAMES = tuple(item[2] for item in LEAD_BUCKETS)

STATS = ("minutes", "fga2", "fga3", "fta", "oreb", "dreb", "ast", "stl", "blk", "tov")
RATE_STATS = ("fga2", "fga3", "fta", "oreb", "dreb", "ast", "stl", "blk", "tov")
SHOT_STATS = ("fg2", "fg3", "ft")
CONVERSION_COLUMNS = ("fg2_pct", "fg3_pct", "ft_pct")
WINDOWS = (3, 8, 20)
EW_HALF_LIFE_GAMES = 5.0
TREND_STATS = STATS
TREND_WINDOWS = ((3, 8), (8, 20))

# Frozen date splits.  The December block was already inspected in Part I and
# is therefore a reserved diagnostic block, not an untouched holdout.
SPLIT_TRAINING = ("2025-10-21", "2026-09-30")
SPLIT_DEVELOPMENT = ("2026-10-01", "2026-11-30")
SPLIT_RESERVED_DIAGNOSTIC = ("2026-12-01", "2026-12-15")
# B05 corrected chronological declaration: the historical Oct 1-Nov 30
# development window above stays preserved for old reports; active corrected
# split artifacts include the already-inspected Dec 1-15 extension in
# retrospective development (diagnostic subset, never untouched evidence) and
# keep confirmation/holdout frozen and separate.
CORRECTED_DEVELOPMENT_WINDOW = ("2026-10-01", "2026-12-15")
CORRECTED_DEVELOPMENT_ORIGINAL_WINDOW = SPLIT_DEVELOPMENT
CORRECTED_DEVELOPMENT_DIAGNOSTIC_EXTENSION = SPLIT_RESERVED_DIAGNOSTIC
CORRECTED_CONFIRMATION_WINDOW = ("2026-12-16", "2027-01-31")
CORRECTED_UNTOUCHED_HOLDOUT_WINDOW = ("2027-02-01", "2027-03-31")
ROLLING_FOLDS = (
    {"fold": 1, "trainEnd": "2025-12-31", "validationStart": "2026-01-01", "validationEnd": "2026-01-28"},
    {"fold": 2, "trainEnd": "2026-01-28", "validationStart": "2026-01-29", "validationEnd": "2026-02-25"},
    {"fold": 3, "trainEnd": "2026-02-25", "validationStart": "2026-02-26", "validationEnd": "2026-03-25"},
    {"fold": 4, "trainEnd": "2026-03-25", "validationStart": "2026-03-26", "validationEnd": "2026-04-30"},
    {"fold": 5, "trainEnd": "2026-09-30", "validationStart": "2026-10-01", "validationEnd": "2026-10-28"},
    {"fold": 6, "trainEnd": "2026-10-28", "validationStart": "2026-10-29", "validationEnd": "2026-11-30"},
)
ORIGIN_LEAD_OFFSETS_DAYS = (1, 3, 7)

# Part I advanced fields exposed only in the optional block when available at
# the origin.  They are never imputed by the shared builder.
ADVANCED_FIELDS = (
    "minutesPerGame", "pace", "offRtg", "defRtg", "usgPct", "eUsgPct",
    "fgaPer36", "ftaPer36", "tovPer36", "astPct", "rebPct", "fg3aPer36",
    "tsPct", "stlPer36", "blkPer36", "opponentDefRtg", "opponentPace",
)
OPPORTUNITY_FIELDS = (
    "opp_live_ball_turnovers_committed_per100", "opp_near_rim_fga_per100",
)

STATUS_CATEGORIES = ("out", "doubtful", "questionable", "probable", "available", "other")
OVERRIDE_STATUSES = frozenset({"out", "doubtful"})


def _feature_specs():
    specs = []

    def add(name, group, description):
        specs.append({"name": name, "group": group, "description": description})

    for window in WINDOWS:
        for stat in STATS:
            add(f"hist_{stat}_mean_l{window}", "core_history",
                f"mean {stat} over last {window} played games")
            add(f"hist_{stat}_std_l{window}", "core_history",
                f"population std of {stat} over last {window} played games")
        for label in ("fg2_pct", "fg3_pct", "ft_pct"):
            add(f"hist_{label}_l{window}", "core_history",
                f"conversion {label} over last {window} played games")
        for stat in RATE_STATS:
            add(f"hist_{stat}_rate36_l{window}", "core_history",
                f"{stat} per 36 minutes over last {window} played games")
        add(f"hist_games_l{window}", "core_history", "played games observed in window")
        add(f"hist_minutes_total_l{window}", "core_history", "total minutes in window")
        add(f"hist_starts_l{window}", "core_history", "starts in window when starter verified")
        add(f"hist_starts_rate_l{window}", "core_history", "start rate in window")
        add(f"hist_attempts_fga2_l{window}", "core_history", "two-point attempts in window")
        add(f"hist_attempts_fga3_l{window}", "core_history", "three-point attempts in window")
        add(f"hist_attempts_fta_l{window}", "core_history", "free-throw attempts in window")
    for stat in STATS:
        add(f"ew_{stat}_mean", "core_history",
            f"exponentially weighted {stat} mean (half-life {EW_HALF_LIFE_GAMES} played games)")
    for label in CONVERSION_COLUMNS:
        add(f"ew_{label}", "core_history", f"exponentially weighted {label}")
    for stat in RATE_STATS:
        add(f"ew_{stat}_rate36", "core_history", f"exponentially weighted {stat} per 36")
    add("ew_games", "core_history", "effective sample size of EW played games")
    add("ew_minutes", "core_history", "EW total minutes exposure")
    add("ew_starts", "core_history", "EW starts")
    add("ew_starts_rate", "core_history", "EW start rate")
    add("ew_fga2_total", "core_history", "EW two-point attempt exposure")
    add("ew_fga3_total", "core_history", "EW three-point attempt exposure")
    add("ew_fta_total", "core_history", "EW free-throw attempt exposure")
    for stat in TREND_STATS:
        for first, second in TREND_WINDOWS:
            add(f"trend_{stat}_l{first}_minus_l{second}", "core_history",
                f"{stat} mean trend last {first} minus last {second}")
    for label in CONVERSION_COLUMNS:
        for first, second in TREND_WINDOWS:
            add(f"trend_{label}_l{first}_minus_l{second}", "core_history",
                f"{label} trend last {first} minus last {second}")
    for name, description in (
            ("history_played_count", "count of verified positive-minute appearances before origin"),
            ("history_played_count_log1p", "log1p of prior verified positive-minute appearances"),
            ("history_sparse_lt3", "indicator fewer than 3 prior played games"),
            ("history_sparse_lt8", "indicator fewer than 8 prior played games"),
            ("history_sparse_lt20", "indicator fewer than 20 prior played games"),
            ("history_zero", "indicator zero prior played games"),
            ("history_last_played_days_gap", "calendar days from last prior played game to target date"),
            ("history_team_changed_count", "number of prior team changes in played history"),
    ):
        add(name, "core_history", description)

    for name, description in (
            ("current_team_games", "prior played games for origin-known current team"),
            ("current_team_starts", "prior starts for origin-known current team"),
            ("current_team_start_rate", "start rate for origin-known current team"),
            ("current_team_minutes_mean", "mean minutes for origin-known current team"),
            ("current_team_games_last3", "current-team played games in last 3 played"),
            ("current_team_games_last8", "current-team played games in last 8 played"),
            ("current_team_start_rate_last8", "current-team start rate in last 8 played"),
            ("prior_team_games", "played games before current team spell"),
            ("prior_team_starts", "starts before current team spell"),
            ("prior_team_start_rate", "start rate before current team spell"),
            ("prior_team_minutes_mean", "mean minutes before current team spell"),
            ("prior_team_share_of_history", "fraction of played history before current team spell"),
            ("has_prior_team_history", "indicator prior team spell exists"),
            ("team_spell_games", "consecutive latest played games for current team"),
            ("team_spell_days", "calendar days since current team spell began"),
            ("team_changed_recent", "team change within last 20 played games or known trade event"),
            ("team_change_count", "count of team changes in played history"),
            ("recent_starts_rate_l3", "recent start rate last 3 played games"),
            ("recent_starts_rate_l8", "recent start rate last 8 played games"),
            ("recent_starts_rate_l20", "recent start rate last 20 played games"),
            ("recent_start_known_games", "played games with verified starter flag"),
            ("hmm_state_reduced", "HMM prior probability reduced role state"),
            ("hmm_state_typical", "HMM prior probability typical role state"),
            ("hmm_state_expanded", "HMM prior probability expanded role state"),
            ("hmm_expected_minutes", "HMM expected regulation minutes"),
            ("hmm_start_probability", "HMM/start-model start probability"),
            ("hmm_predictive_p10", "HMM predictive minutes p10"),
            ("hmm_predictive_p50", "HMM predictive minutes p50"),
            ("hmm_predictive_p90", "HMM predictive minutes p90"),
            ("hmm_evidence_games", "verified regulation-minute games in HMM state"),
            ("role_events_known_count", "role events known at origin"),
            ("role_event_starter_active", "active starter role event known at origin"),
            ("role_event_bench_active", "active bench role event known at origin"),
            ("role_event_trade_known_recent", "known trade event within 60 days"),
            ("role_event_manual_known", "manual role event known at origin"),
    ):
        add(name, "role_context", description)

    for name, description in (
            ("forecast_lead_hours", "scheduled target tipoff minus origin in hours"),
            ("target_scheduled_tipoff_known", "scheduled tipoff known at origin"),
            ("rest_days_gap", "days between last prior played game and target date"),
            ("back_to_back", "indicator rest days gap == 1"),
            ("home_away", "1 home, 0 away; missing when schedule side unknown"),
            ("home_away_known", "home/away known at origin"),
            ("target_team_known", "origin-known target team available"),
            ("target_opponent_known", "origin-scheduled target opponent available"),
            ("origin_schedule_matchup_confirmed", "origin team membership agrees with authoritative origin schedule"),
            ("origin_team_membership_verified", "origin roster/history/trade team membership verified"),
            ("status_reported", "dated injury report known at origin"),
            ("known_status_out", "known report status Out"),
            ("known_status_doubtful", "known report status Doubtful"),
            ("known_status_questionable", "known report status Questionable"),
            ("known_status_other", "known report status other non-unknown category"),
            ("status_override", "Doubtful/Out pregame override active"),
    ):
        add(name, "game_state", description)

    for name, description in (
            ("team_pace", "own team recent prior pace"),
            ("team_off_rating", "own team recent prior offensive rating"),
            ("team_def_rating", "own team recent prior defensive rating"),
            ("opponent_pace", "opponent recent prior pace"),
            ("opponent_off_rating", "opponent recent prior offensive rating"),
            ("opponent_def_rating", "opponent recent prior defensive rating"),
            ("context_estimated_pace", "TeamHistory context estimated pace"),
            ("context_opponent_defensive_rating", "TeamHistory opponent defensive rating"),
            ("context_opponent_turnovers_per100", "TeamHistory opponent turnovers per 100"),
            ("context_opponent_missed_fg_per100", "TeamHistory opponent missed FG per 100"),
            ("context_attempts_factor", "TeamHistory attempts factor"),
            ("context_free_throws_factor", "TeamHistory free-throw factor"),
            ("context_rebounds_factor", "TeamHistory rebound factor"),
            ("context_assists_factor", "TeamHistory assist factor"),
            ("context_steals_factor", "TeamHistory steal factor"),
            ("context_turnovers_factor", "TeamHistory turnover factor"),
            ("context_sample_games_team", "own prior team games in context sample"),
            ("context_sample_games_opponent", "opponent prior team games in context sample"),
            ("context_available", "matchup context available"),
            ("quarter_games_available", "prior played games with quarter data"),
            ("quarter_q4_minutes_mean", "mean Q4 minutes when quarter known"),
            ("quarter_q4_minutes_share_mean", "mean Q4 share of regulation minutes"),
            ("quarter_q4_fga_per_min", "Q4 FGA per minute when quarter known"),
            ("quarter_q4_counts_per_min", "Q4 non-shooting counts per minute"),
            ("quarter_ot_minutes_mean", "mean overtime minutes when quarter known"),
            ("quarter_ot_game_rate", "rate of prior games with overtime minutes"),
            ("quarter_available", "historical quarter usage available"),
            ("closing_games_available", "prior games with usable reconciled closing feature"),
            ("closing_minutes_mean", "mean closing-window minutes"),
            ("closing_usage_rate", "recency-decayed closing usage per minute"),
            ("closing_available", "reconciled closing usage available"),
    ):
        add(name, "matchup_quarter", description)

    for field in ADVANCED_FIELDS:
        add(f"adv_{field}", "advanced_opportunity",
            f"Part I advanced player feature {field} when known at origin")
    for field in OPPORTUNITY_FIELDS:
        add(field, "advanced_opportunity",
            "Part I opportunity feature when known at origin")
    add("advanced_available", "advanced_opportunity", "any Part I advanced feature available")
    add("opportunity_available", "advanced_opportunity", "any Part I opportunity feature available")
    return specs


FEATURE_SPECS = tuple(_feature_specs())
FEATURE_COLUMNS = tuple(spec["name"] for spec in FEATURE_SPECS)
FEATURE_INDEX = {name: index for index, name in enumerate(FEATURE_COLUMNS)}
FEATURE_GROUPS = {}
for _spec in FEATURE_SPECS:
    FEATURE_GROUPS.setdefault(_spec["group"], []).append(_spec["name"])
FEATURE_GROUPS = {key: tuple(value) for key, value in FEATURE_GROUPS.items()}
FEATURE_LEVELS = {
    "core_box_history": FEATURE_GROUPS["core_history"],
    "core_plus_matchup_role_quarter": tuple(
        FEATURE_GROUPS["core_history"] + FEATURE_GROUPS["role_context"]
        + FEATURE_GROUPS["game_state"] + FEATURE_GROUPS["matchup_quarter"]),
    "optional_advanced_opportunity": FEATURE_COLUMNS,
}
LEVEL_ALIASES = {
    "core": "core_box_history",
    "core_plus": "core_plus_matchup_role_quarter",
    "full": "optional_advanced_opportunity",
}

# C01: versioned feature -> evidence source requirement contract.  Every
# active feature column is mapped to a semantic source family and to the
# possible derivation paths with the evidence required by each path.  The
# mapping is owned here alongside FEATURE_SPECS/FEATURE_GROUPS and is used by
# both the producer (build_pregame_case/build_case_input_provenance) and the
# independent validator (derive_case_source_requirements).  Submitted
# requiredInputSources alone can never add or remove these obligations.
SOURCE_REQUIREMENT_CONTRACT_VERSION = "pit-ml-source-requirements-1"
SOURCE_DERIVATION_VERSION = "pit-ml-source-derivations-1"
CASE_FEATURE_ROW_VERSION = "pit-ml-case-feature-row-1"

_SOURCE_FAMILY_DEFINITIONS = {
    "appearances_history": {
        "requiredSources": ("appearances",),
        "possiblePaths": (
            {"path": "observed_appearance_revision_slice",
             "requiredSources": ["appearances"],
             "requiresCountAndMemberIdentity": True,
             "nullableFallback": False},
            {"path": "verified_empty_history_proof",
             "requiredSources": ["appearances"],
             "requiresExplicitEmptyProof": True,
             "nullableFallback": True},
        ),
        "nullableFallback": True,
        "emptyHistoryAllowed": True,
    },
    "team_identity_history": {
        "requiredSources": ("identityRoster", "appearances"),
        "possiblePaths": (
            {"path": "verified_origin_identity_and_history",
             "requiredSources": ["identityRoster", "appearances"],
             "requiresCountAndMemberIdentity": True},
            {"path": "unavailable_origin_team_fallback",
             "requiredSources": [],
             "requiresExplicitUnavailableStatus": True,
             "nullableFallback": True},
        ),
        "nullableFallback": True,
    },
    "team_change_detection": {
        "requiredSources": ("identityRoster", "appearances"),
        "possiblePaths": (
            {"path": "history_team_change",
             "requiredSources": ["identityRoster", "appearances"]},
            {"path": "role_event_trade",
             "requiredSources": ["roleEvents"]},
            {"path": "no_recent_team_change_fallback",
             "requiredSources": [],
             "requiresExplicitUnavailableStatus": True,
             "nullableFallback": True},
        ),
        "nullableFallback": True,
    },
    "role_events": {
        "requiredSources": ("roleEvents",),
        "possiblePaths": (
            {"path": "recorded_role_events",
             "requiredSources": ["roleEvents"],
             "requiresCountAndMemberIdentity": True},
            {"path": "no_events_known_fallback",
             "requiredSources": [],
             "requiresExplicitUnavailableStatus": True,
             "nullableFallback": True},
        ),
        "nullableFallback": True,
    },
    "hmm_role_model": {
        "requiredSources": ("appearances", "hmm"),
        "possiblePaths": (
            {"path": "hmm_prefix_fit_model",
             "requiredSources": ["appearances", "hmm"],
             "requiresCountAndMemberIdentity": True},
            {"path": "disabled_or_unavailable_hmm_fallback",
             "requiredSources": [],
             "requiresExplicitUnavailableStatus": True,
             "nullableFallback": True},
        ),
        "nullableFallback": True,
    },
    "schedule_game_state": {
        "requiredSources": ("schedule",),
        "possiblePaths": (
            {"path": "origin_schedule_revision",
             "requiredSources": ["schedule"]},
            {"path": "explicit_schedule_unavailable_fallback",
             "requiredSources": [],
             "requiresExplicitUnavailableStatus": True,
             "nullableFallback": True},
        ),
        "nullableFallback": True,
    },
    "origin_identity": {
        "requiredSources": ("identityRoster",),
        "possiblePaths": (
            {"path": "origin_roster_snapshot",
             "requiredSources": ["identityRoster"]},
            {"path": "origin_team_spell",
             "requiredSources": ["identityRoster", "appearances"]},
            {"path": "explicit_identity_unavailable_fallback",
             "requiredSources": [],
             "requiresExplicitUnavailableStatus": True,
             "nullableFallback": True},
        ),
        "nullableFallback": True,
    },
    "appearances_rest_calendar": {
        "requiredSources": ("appearances",),
        "possiblePaths": (
            {"path": "history_rest_calendar",
             "requiredSources": ["appearances"],
             "requiresCountAndMemberIdentity": True},
            {"path": "no_history_rest_fallback",
             "requiredSources": [],
             "requiresExplicitUnavailableStatus": True,
             "nullableFallback": True},
        ),
        "nullableFallback": True,
    },
    "injury_report": {
        "requiredSources": ("injuries",),
        "possiblePaths": (
            {"path": "dated_injury_report",
             "requiredSources": ["injuries"]},
            {"path": "explicit_no_report_or_unknown",
             "requiredSources": [],
             "requiresExplicitUnavailableStatus": True,
             "nullableFallback": True},
        ),
        "nullableFallback": True,
    },
    "team_game_context": {
        "requiredSources": ("teamGames", "identityRoster"),
        "possiblePaths": (
            {"path": "observed_team_game_context",
             "requiredSources": ["teamGames", "identityRoster"],
             "requiresCountAndMemberIdentity": True},
            {"path": "explicit_no_context_fallback",
             "requiredSources": [],
             "requiresExplicitUnavailableStatus": True,
             "nullableFallback": True},
        ),
        "nullableFallback": True,
    },
    "quarter_evidence": {
        "requiredSources": ("appearances", "quarterEvidence"),
        "possiblePaths": (
            {"path": "observed_reconciled_quarter_evidence",
             "requiredSources": ["appearances", "quarterEvidence"],
             "requiresCountAndMemberIdentity": True},
            {"path": "explicit_quarter_unavailable_fallback",
             "requiredSources": [],
             "requiresExplicitUnavailableStatus": True,
             "nullableFallback": True},
        ),
        "nullableFallback": True,
    },
    "closing_evidence": {
        "requiredSources": ("appearances", "closingEvidence"),
        "possiblePaths": (
            {"path": "observed_reconciled_closing_evidence",
             "requiredSources": ["appearances", "closingEvidence"],
             "requiresCountAndMemberIdentity": True},
            {"path": "explicit_closing_unavailable_fallback",
             "requiredSources": [],
             "requiresExplicitUnavailableStatus": True,
             "nullableFallback": True},
        ),
        "nullableFallback": True,
    },
    "advanced_stats": {
        "requiredSources": ("advancedStats",),
        "possiblePaths": (
            {"path": "observed_advanced_feature_revision",
             "requiredSources": ["advancedStats"]},
            {"path": "explicit_nullable_advanced_fallback",
             "requiredSources": [],
             "requiresExplicitUnavailableStatus": True,
             "nullableFallback": True},
        ),
        "nullableFallback": True,
    },
    "opportunity_features": {
        "requiredSources": ("opportunityFeatures",),
        "possiblePaths": (
            {"path": "observed_opportunity_feature_revision",
             "requiredSources": ["opportunityFeatures"]},
            {"path": "explicit_nullable_opportunity_fallback",
             "requiredSources": [],
             "requiresExplicitUnavailableStatus": True,
             "nullableFallback": True},
        ),
        "nullableFallback": True,
    },
    "league_scoring": {
        "requiredSources": ("scoring",),
        "possiblePaths": (
            {"path": "origin_league_scoring_revision",
             "requiredSources": ["scoring"]},
            {"path": "explicit_scoring_unavailable_fallback",
             "requiredSources": [],
             "requiresExplicitUnavailableStatus": True,
             "nullableFallback": True},
        ),
        "nullableFallback": True,
    },
}


def _source_family_for_column(name, group):
    if group == "core_history":
        return "appearances_history"
    if group == "role_context":
        if name.startswith("hmm_"):
            return "hmm_role_model"
        if name.startswith("role_event_"):
            return "role_events"
        if name == "team_changed_recent":
            return "team_change_detection"
        return "team_identity_history"
    if group == "game_state":
        if name in ("status_reported", "known_status_out", "known_status_doubtful",
                    "known_status_questionable", "known_status_other",
                    "status_override"):
            return "injury_report"
        if name in ("rest_days_gap", "back_to_back"):
            return "appearances_rest_calendar"
        if name in ("target_team_known", "origin_team_membership_verified"):
            return "origin_identity"
        return "schedule_game_state"
    if group == "matchup_quarter":
        if name.startswith("quarter_"):
            return "quarter_evidence"
        if name.startswith("closing_"):
            return "closing_evidence"
        return "team_game_context"
    if group == "advanced_opportunity":
        if name.startswith("adv_") or name == "advanced_available":
            return "advanced_stats"
        return "opportunity_features"
    raise ValueError(f"unmapped feature source group for {name!r}: {group!r}")


def _build_feature_source_requirements():
    requirements = {}
    for spec in FEATURE_SPECS:
        name = spec["name"]
        family = _source_family_for_column(name, spec["group"])
        definition = _SOURCE_FAMILY_DEFINITIONS[family]
        requirements[name] = {
            "column": name,
            "group": spec["group"],
            "family": family,
            "requiredSources": list(definition["requiredSources"]),
            "possiblePaths": [
                {key: copy_value for key, copy_value in path.items()}
                for path in definition["possiblePaths"]],
            "nullableFallback": bool(definition.get("nullableFallback", False)),
            "emptyHistoryAllowed": bool(definition.get("emptyHistoryAllowed", False)),
        }
    if set(requirements) != set(FEATURE_COLUMNS) or len(requirements) != len(FEATURE_COLUMNS):
        raise AssertionError("feature source requirement mapping does not cover all columns")
    return requirements


FEATURE_SOURCE_REQUIREMENTS = _build_feature_source_requirements()
FEATURE_SOURCE_FAMILIES = {
    family: tuple(column for column in FEATURE_COLUMNS
                  if FEATURE_SOURCE_REQUIREMENTS[column]["family"] == family)
    for family in _SOURCE_FAMILY_DEFINITIONS
    if any(FEATURE_SOURCE_REQUIREMENTS[column]["family"] == family
           for column in FEATURE_COLUMNS)
}
CORE_SOURCE_FAMILIES = tuple(
    family for family in _SOURCE_FAMILY_DEFINITIONS
    if family not in FEATURE_SOURCE_FAMILIES)
FEATURE_SOURCE_REQUIREMENTS_SHA256 = None


def feature_source_requirements():
    """Return a JSON-safe copy of the full per-column source requirement map."""
    import copy as _copy
    return _copy.deepcopy(FEATURE_SOURCE_REQUIREMENTS)


def source_requirement_contract():
    payload = {
        "sourceRequirementContractVersion": SOURCE_REQUIREMENT_CONTRACT_VERSION,
        "sourceDerivationVersion": SOURCE_DERIVATION_VERSION,
        "featureVersion": FEATURE_VERSION,
        "featureContractVersion": FEATURE_CONTRACT_VERSION,
        "featureColumnsSha256": feature_columns_sha256(),
        "featureCount": len(FEATURE_COLUMNS),
        "families": {family: list(columns)
                     for family, columns in sorted(FEATURE_SOURCE_FAMILIES.items())},
        "coreSourceFamilies": list(CORE_SOURCE_FAMILIES),
        "requirements": FEATURE_SOURCE_REQUIREMENTS,
    }
    payload["requirementsSha256"] = replay.canonical_sha256(payload)
    return payload


def feature_specs():
    return [dict(spec) for spec in FEATURE_SPECS]


def feature_columns(level="optional_advanced_opportunity"):
    level = LEVEL_ALIASES.get(level, level)
    if level not in FEATURE_LEVELS:
        raise ValueError(f"unknown feature level: {level!r}")
    return list(FEATURE_LEVELS[level])


def feature_vector_from_dict(values, level="optional_advanced_opportunity"):
    columns = feature_columns(level)
    return [values.get(column) for column in columns]


def feature_columns_sha256(columns=None):
    return replay.canonical_sha256(
        list(FEATURE_COLUMNS if columns is None else columns))


def feature_contract_descriptor():
    """Versioned origin-only feature contract descriptor for manifests."""
    contract = source_requirement_contract()
    global FEATURE_SOURCE_REQUIREMENTS_SHA256
    FEATURE_SOURCE_REQUIREMENTS_SHA256 = contract["requirementsSha256"]
    return {
        "featureVersion": FEATURE_VERSION,
        "featureContractVersion": FEATURE_CONTRACT_VERSION,
        "featureColumns": list(FEATURE_COLUMNS),
        "featureColumnsSha256": feature_columns_sha256(),
        "featureVectorLength": len(FEATURE_COLUMNS),
        "sourceRequirementContractVersion": SOURCE_REQUIREMENT_CONTRACT_VERSION,
        "sourceRequirementContractSha256": contract["requirementsSha256"],
        "sourceDerivationVersion": SOURCE_DERIVATION_VERSION,
        "caseFeatureRowVersion": CASE_FEATURE_ROW_VERSION,
        "inputProvenanceVersion": INPUT_PROVENANCE_VERSION,
        "legacyLeakedFeatureVersions": list(LEGACY_LEAKED_FEATURE_VERSIONS),
        "retiredLeakedColumns": list(LEAKED_FEATURE_COLUMNS),
        "originOnlyConfidenceColumns": list(ORIGIN_ONLY_CONFIDENCE_COLUMNS),
    }


def _leaked_columns_in(columns):
    return [str(column) for column in (columns or ())
            if str(column) in LEAKED_FEATURE_COLUMNS]


def assert_no_leaked_feature_references(manifest=None, payload=None, *,
                                        context="artifact"):
    """Reject artifacts/datasets referenced with leaked v1 fields.

    Generic artifact-contract tests may use arbitrary synthetic feature labels;
    only the known leaked schema version/column names are rejected here so
    legitimate non-model fixtures keep their contract coverage.  Model loaders
    additionally enforce exact current ``FEATURE_VERSION`` via
    :func:`validate_feature_artifact_contract`.
    """
    versions = []
    if isinstance(manifest, dict):
        versions.extend([manifest.get("featureVersion"),
                         manifest.get("featureColumnsVersion")])
        fit = manifest.get("fitManifest")
        if isinstance(fit, dict):
            versions.append(fit.get("featureVersion"))
        source = manifest.get("sourceVersions")
        if isinstance(source, dict):
            versions.append(source.get("featureVersion"))
    if isinstance(payload, dict):
        versions.extend([payload.get("featureVersion"),
                         payload.get("featureColumnsVersion")])
        source = payload.get("sourceVersions")
        if isinstance(source, dict):
            versions.append(source.get("featureVersion"))
    for version in versions:
        if version is not None and str(version) in LEGACY_LEAKED_FEATURE_VERSIONS:
            raise ValueError(
                f"{context}: stale leaked featureVersion {version!r} rejected; "
                f"rebuild with {FEATURE_VERSION!r}")
    column_lists = []
    if isinstance(payload, dict):
        for key in ("featureColumns", "selectedColumns", "feature_columns",
                    "columns"):
            if isinstance(payload.get(key), (list, tuple)):
                column_lists.append((f"payload.{key}", payload[key]))
        # Catch pickled/JSON evidence of retired names in feature key maps.
        for key in ("featureColumnIndices", "featureIndices", "selectedFeatureIndices"):
            value = payload.get(key)
            if isinstance(value, dict):
                column_lists.append((f"payload.{key}", list(value.keys())))
    if isinstance(manifest, dict):
        for key in ("featureColumns", "selectedColumns"):
            if isinstance(manifest.get(key), (list, tuple)):
                column_lists.append((f"manifest.{key}", manifest[key]))
    for location, columns in column_lists:
        leaked = _leaked_columns_in(columns)
        if leaked:
            raise ValueError(
                f"{context}: stale leaked feature columns {leaked!r} in "
                f"{location} rejected; rebuild with {FEATURE_VERSION!r}")
    return True


def validate_feature_columns(columns, *, allow_subset=True, context="columns"):
    columns = [str(column) for column in columns]
    leaked = _leaked_columns_in(columns)
    if leaked:
        raise ValueError(
            f"{context}: stale leaked feature columns {leaked!r} rejected")
    if len(set(columns)) != len(columns):
        raise ValueError(f"{context}: duplicate feature columns")
    unknown = [column for column in columns if column not in FEATURE_INDEX]
    if unknown:
        raise ValueError(
            f"{context}: unknown feature columns {unknown[:8]!r} for "
            f"{FEATURE_VERSION!r}")
    if not allow_subset and columns != list(FEATURE_COLUMNS):
        raise ValueError(
            f"{context}: featureColumns do not match {FEATURE_VERSION!r} "
            "ordered schema")
    return True


def validate_feature_artifact_contract(manifest, payload=None, *,
                                       allow_subset_columns=True,
                                       context="artifact"):
    """Strict current-schema validation for fitted feature-model artifacts."""
    if not isinstance(manifest, dict):
        raise ValueError(f"{context}: artifact manifest must be a mapping")
    assert_no_leaked_feature_references(manifest, payload, context=context)
    feature_version = manifest.get("featureVersion")
    if str(feature_version or "") != FEATURE_VERSION:
        raise ValueError(
            f"{context}: artifact featureVersion {feature_version!r} does not "
            f"match current {FEATURE_VERSION!r}; stale models trained with "
            "leaked fields must be refit")
    fit = manifest.get("fitManifest")
    if isinstance(fit, dict) and fit.get("featureVersion") not in (None, ""):
        if str(fit.get("featureVersion")) != FEATURE_VERSION:
            raise ValueError(
                f"{context}: fitManifest featureVersion "
                f"{fit.get('featureVersion')!r} does not match current "
                f"{FEATURE_VERSION!r}")
    source = manifest.get("sourceVersions")
    if isinstance(source, dict) and source.get("featureVersion") not in (None, ""):
        if str(source.get("featureVersion")) != FEATURE_VERSION:
            raise ValueError(
                f"{context}: sourceVersions featureVersion "
                f"{source.get('featureVersion')!r} does not match current "
                f"{FEATURE_VERSION!r}")
    if isinstance(payload, dict):
        payload_version = payload.get("featureVersion")
        if payload_version not in (None, "") and str(payload_version) != FEATURE_VERSION:
            raise ValueError(
                f"{context}: payload featureVersion {payload_version!r} does "
                f"not match current {FEATURE_VERSION!r}")
        if isinstance(payload.get("featureColumns"), (list, tuple)):
            validate_feature_columns(
                payload["featureColumns"], allow_subset=allow_subset_columns,
                context=f"{context}: payload.featureColumns")
            if not allow_subset_columns and                     list(payload["featureColumns"]) != list(FEATURE_COLUMNS):
                raise ValueError(
                    f"{context}: payload featureColumns do not match "
                    f"{FEATURE_VERSION!r}")
        if isinstance(payload.get("selectedColumns"), (list, tuple)):
            validate_feature_columns(
                payload["selectedColumns"], allow_subset=True,
                context=f"{context}: payload.selectedColumns")
        expected_hash = payload.get("featureColumnsSha256")
        if expected_hash not in (None, ""):
            target_columns = payload.get("featureColumns")
            if isinstance(target_columns, (list, tuple)) and target_columns:
                expected = feature_columns_sha256(target_columns)
            else:
                expected = feature_columns_sha256()
            if str(expected_hash) != expected:
                raise ValueError(
                    f"{context}: payload featureColumnsSha256 mismatch")
        if payload.get("featureVersion") in (None, "") and                 payload.get("featureColumns") in (None, ""):
            # Artifacts without any feature metadata are only valid when the
            # manifest itself carried the current version (already checked).
            pass
    return True


def validate_feature_case(case, *, context="feature case"):
    """Validate a pregame case carries the current non-leaked feature schema."""
    if not isinstance(case, dict):
        raise ValueError(f"{context}: case must be a mapping")
    assert_no_leaked_feature_references(case, case, context=context)
    version = case.get("featureVersion")
    if str(version or "") != FEATURE_VERSION:
        raise ValueError(
            f"{context}: stale/incompatible featureVersion {version!r}; "
            f"expected {FEATURE_VERSION!r}")
    features = case.get("features")
    if not isinstance(features, (list, tuple, np.ndarray)):
        raise ValueError(f"{context}: features must be an ordered array")
    if len(features) != len(FEATURE_COLUMNS):
        raise ValueError(
            f"{context}: feature vector length {len(features)} != "
            f"{len(FEATURE_COLUMNS)} for {FEATURE_VERSION!r}")
    missingness = case.get("missingness")
    if missingness is not None and len(missingness) != len(FEATURE_COLUMNS):
        raise ValueError(
            f"{context}: missingness length {len(missingness)} != "
            f"{len(FEATURE_COLUMNS)}")
    declared = case.get("featureVectorLength")
    if declared is not None and int(declared) != len(FEATURE_COLUMNS):
        raise ValueError(
            f"{context}: featureVectorLength {declared!r} != "
            f"{len(FEATURE_COLUMNS)}")
    sha = case.get("featureColumnsSha256")
    if sha not in (None, "") and str(sha) != feature_columns_sha256():
        raise ValueError(
            f"{context}: featureColumnsSha256 mismatch for {FEATURE_VERSION!r}")
    columns = case.get("featureColumns")
    if columns is not None:
        validate_feature_columns(columns, allow_subset=False,
                                 context=f"{context}: featureColumns")
    return True


def lead_bucket(lead_hours):
    if lead_hours is None or not math.isfinite(float(lead_hours)):
        return None
    value = float(lead_hours)
    if value < 0:
        return None
    for low, high, name in LEAD_BUCKETS:
        if value >= low and (high is None or value < high):
            return name
    return None


def _num(value):
    if value is None:
        return None
    try:
        value = float(value)
    except (TypeError, ValueError):
        return None
    return value if math.isfinite(value) else None


def _mean(values):
    return float(np.mean(values)) if values else None


def _std(values):
    return float(np.std(values)) if values else None


def _safe_ratio(numerator, denominator):
    if numerator is None or denominator is None:
        return None
    try:
        numerator = float(numerator)
        denominator = float(denominator)
    except (TypeError, ValueError):
        return None
    if not math.isfinite(numerator) or not math.isfinite(denominator) or denominator == 0:
        return None
    return numerator / denominator


def _date(value):
    return value if isinstance(value, date) else date.fromisoformat(str(value)[:10])


def _int_or_none(value):
    if value is None:
        return None
    try:
        value = float(value)
    except (TypeError, ValueError):
        return None
    return int(round(value)) if math.isfinite(value) else None


def _counts(row):
    mins = _num(row.get("min"))
    fga = _int_or_none(row.get("fga"))
    fgm = _int_or_none(row.get("fgm"))
    fg3a = _int_or_none(row.get("fg3a"))
    fg3m = _int_or_none(row.get("fg3m"))
    fta = _int_or_none(row.get("fta"))
    ftm = _int_or_none(row.get("ftm"))
    missing = lambda *values: any(value is None for value in values)
    return {
        "minutes": mins if mins is not None and mins > 0 else None,
        "fga2": max(0, fga - fg3a) if not missing(fga, fg3a) else None,
        "fga3": max(0, fg3a) if fg3a is not None else None,
        "fta": max(0, fta) if fta is not None else None,
        "fg2m": max(0, fgm - fg3m) if not missing(fgm, fg3m) else None,
        "fg3m": max(0, fg3m) if fg3m is not None else None,
        "ftm": max(0, ftm) if ftm is not None else None,
        "oreb": _int_or_none(row.get("oreb")),
        "dreb": _int_or_none(row.get("dreb")),
        "ast": _int_or_none(row.get("ast")),
        "stl": _int_or_none(row.get("stl")),
        "blk": _int_or_none(row.get("blk")),
        "tov": _int_or_none(row.get("tov")),
    }


def _played_rows(histories, player_id):
    rows = []
    for row in (histories or {}).get(str(player_id), ()) or ():
        status = str(row.get("status", "played") or "played").casefold()
        minutes = _num(row.get("min")) or 0.0
        if minutes > 0 and status in {"played", "game", "final", "active"}:
            rows.append(row)
    rows.sort(key=lambda item: (str(item.get("date", ""))[:10], str(item.get("game", ""))))
    return rows


def _row_observations(row):
    counts = _counts(row)
    starter = row.get("starter") if isinstance(row.get("starter"), bool) else None
    quarter = row.get("quarter")
    quarter_info = None
    if isinstance(quarter, list) and len(quarter) >= 4:
        seconds = [max(0.0, _num(cell.get("seconds")) or 0.0) for cell in quarter
                   if isinstance(cell, dict)]
        if len(seconds) >= 4:
            reg_minutes = sum(seconds[:4]) / 60.0
            q4_minutes = seconds[3] / 60.0
            q4_cell = quarter[3] if isinstance(quarter[3], dict) else {}
            attempts = q4_cell.get("attempts")
            q4_fga = (sum(float(x or 0) for x in attempts)
                      if isinstance(attempts, list) else None)
            ot_minutes = sum(seconds[4:]) / 60.0
            period_counts = row.get("periodCounts")
            q4_counts = None
            if isinstance(period_counts, dict):
                total = 0.0
                complete = True
                for key in ("oreb", "dreb", "ast", "stl", "blk", "tov"):
                    values = period_counts.get(key)
                    if isinstance(values, list) and len(values) >= 4 and values[3] is not None:
                        total += float(values[3] or 0)
                    else:
                        complete = False
                if complete:
                    q4_counts = total
            quarter_info = {
                "q4_minutes": q4_minutes,
                "q4_share": _safe_ratio(q4_minutes, reg_minutes) if reg_minutes > 0 else None,
                "q4_fga": q4_fga,
                "q4_counts": q4_counts,
                "ot_minutes": ot_minutes,
            }
    closing = row.get("closing")
    usable_closing = None
    if isinstance(closing, dict):
        try:
            from . import closing as closing_model
            if closing_model.is_usable_closing(closing):
                usable_closing = closing
        except Exception:
            usable_closing = None
    return {
        "date": str(row.get("date", ""))[:10], "game": str(row.get("game", "")),
        "team": str(row.get("team")) if row.get("team") is not None else None,
        "opponent": str(row.get("opponent")) if row.get("opponent") is not None else None,
        "starter": starter, "raw": row, "counts": counts,
        "quarter": quarter_info, "closing": usable_closing,
        "disciplineVerified": bool(row.get("disciplineVerified", False)),
    }


def _clean_values(observations, stat):
    values = [obs["counts"].get(stat) for obs in observations]
    if any(value is None for value in values):
        return None
    return [float(value) for value in values]


def _shot_conversion(observations):
    result = {}
    for key in SHOT_STATS:
        make_key = {"fg2": "fg2m", "fg3": "fg3m", "ft": "ftm"}[key]
        att_key = {"fg2": "fga2", "fg3": "fga3", "ft": "fta"}[key]
        makes = [obs["counts"].get(make_key) for obs in observations]
        attempts = [obs["counts"].get(att_key) for obs in observations]
        if not observations or any(value is None for value in makes) or \
                any(value is None for value in attempts):
            result[key] = None
            continue
        total_attempts = float(sum(attempts))
        result[key] = (_safe_ratio(float(sum(makes)), total_attempts)
                       if total_attempts > 0 else None)
    return result


def _window_summary(observations):
    out = {}
    if not observations:
        for stat in STATS:
            out[f"{stat}_mean"] = None
            out[f"{stat}_std"] = None
        for label in CONVERSION_COLUMNS:
            out[label] = None
        for stat in RATE_STATS:
            out[f"{stat}_rate36"] = None
        out["games"] = 0
        out["minutes_total"] = None
        out["starts"] = None
        out["starts_rate"] = None
        for stat in ("fga2", "fga3", "fta"):
            out[f"attempts_{stat}"] = None
        return out
    out["games"] = len(observations)
    for stat in STATS:
        values = _clean_values(observations, stat)
        out[f"{stat}_mean"] = _mean(values) if values is not None else None
        out[f"{stat}_std"] = _std(values) if values is not None else None
    conv = _shot_conversion(observations)
    out["fg2_pct"] = conv["fg2"]
    out["fg3_pct"] = conv["fg3"]
    out["ft_pct"] = conv["ft"]
    minutes = _clean_values(observations, "minutes")
    total_minutes = sum(minutes) if minutes is not None else None
    out["minutes_total"] = float(total_minutes) if total_minutes is not None else None
    for stat in RATE_STATS:
        values = _clean_values(observations, stat)
        out[f"{stat}_rate36"] = (float(sum(values)) * 36.0 / total_minutes
                                 if values is not None and total_minutes is not None
                                 and total_minutes > 0 else None)
    starters = [obs["starter"] for obs in observations if isinstance(obs["starter"], bool)]
    out["starts"] = float(sum(1 for value in starters if value)) if starters else None
    out["starts_rate"] = _mean([1.0 if value else 0.0 for value in starters]) if starters else None
    for stat in ("fga2", "fga3", "fta"):
        values = _clean_values(observations, stat)
        out[f"attempts_{stat}"] = float(sum(values)) if values is not None else None
    return out


def _ew_summary(observations, half_life=EW_HALF_LIFE_GAMES):
    out = {}
    if not observations:
        for stat in STATS:
            out[f"{stat}_mean"] = None
        for label in CONVERSION_COLUMNS:
            out[label] = None
        for stat in RATE_STATS:
            out[f"{stat}_rate36"] = None
        out["games"] = None
        out["minutes"] = None
        out["starts"] = None
        out["starts_rate"] = None
        for stat in ("fga2", "fga3", "fta"):
            out[f"{stat}_total"] = None
        return out
    # Sequence recency: most recent observation has weight 1.
    weights = np.array([2.0 ** (-(len(observations) - 1 - i) / half_life)
                        for i in range(len(observations))], dtype=float)
    total_weight = float(weights.sum())
    out["games"] = total_weight
    for stat in STATS:
        values = _clean_values(observations, stat)
        out[f"{stat}_mean"] = (float(np.dot(weights, values) / total_weight)
                               if values is not None else None)
    minutes = _clean_values(observations, "minutes")
    weighted_minutes = float(np.dot(weights, minutes)) if minutes is not None else None
    out["minutes"] = weighted_minutes
    for key in ("fg2", "fg3", "ft"):
        make_key = {"fg2": "fg2m", "fg3": "fg3m", "ft": "ftm"}[key]
        att_key = {"fg2": "fga2", "fg3": "fga3", "ft": "fta"}[key]
        makes = _clean_values(observations, make_key)
        attempts = _clean_values(observations, att_key)
        if makes is None or attempts is None:
            out[f"{key}_pct"] = None
        else:
            make_w = float(np.dot(weights, makes))
            att_w = float(np.dot(weights, attempts))
            out[f"{key}_pct"] = (make_w / att_w) if att_w > 0 else None
    for stat in RATE_STATS:
        values = _clean_values(observations, stat)
        out[f"{stat}_rate36"] = (float(np.dot(weights, values)) * 36.0 / weighted_minutes
                                 if values is not None and weighted_minutes is not None
                                 and weighted_minutes > 0 else None)
    starter_values = [(w, 1.0 if obs["starter"] else 0.0)
                      for w, obs in zip(weights, observations) if isinstance(obs["starter"], bool)]
    if starter_values:
        denominator = sum(w for w, _ in starter_values)
        out["starts"] = sum(w * v for w, v in starter_values)
        out["starts_rate"] = out["starts"] / denominator if denominator > 0 else None
    else:
        out["starts"] = None
        out["starts_rate"] = None
    for stat in ("fga2", "fga3", "fta"):
        values = _clean_values(observations, stat)
        out[f"{stat}_total"] = float(np.dot(weights, values)) if values is not None else None
    return out


def _status_category(status):
    if not status:
        return None
    text = str(status).strip().casefold()
    if text in {"out", "ir", "injured reserve", "suspension", "suspended"}:
        return "out" if text == "out" else "other"
    if text in {"doubtful", "questionable", "probable", "available"}:
        return text
    if text in {"day-to-day", "day to day", "game-time decision", "gtg"}:
        return "other"
    return "other"


def _injury_entry_is_durable_strict(entry, evidence_provenance=None):
    """True only for a durable origin-known edition/clear/ambiguity entry."""
    if not isinstance(entry, dict):
        return False
    if entry.get("legacy") or entry.get("diagnosticOnly"):
        return False
    evidence_provenance = (evidence_provenance
                           if isinstance(evidence_provenance, dict) else {})
    mode = (evidence_provenance.get("mode")
            or evidence_provenance.get("policy"))
    if mode == "legacy_retrospective_diagnostic":
        return False
    if mode == "durable_strict":
        return True
    provenance_label = str(entry.get("provenance") or "")
    durable_label = provenance_label.startswith((
        "report_edition_listing", "derived_clear_",
        "ambiguous_same_time_report_edition_conflict"))
    if not durable_label:
        return False
    if entry.get("ambiguous"):
        return bool(entry.get("editionIds") or entry.get("observedAt"))
    return bool(entry.get("editionId") and entry.get("observedAt"))


def _injury_evidence_provenance(entry, evidence_provenance=None):
    """Exact selected-edition/replay provenance for one injury entry."""
    if not isinstance(entry, dict):
        return None
    durable = _injury_entry_is_durable_strict(entry, evidence_provenance)
    evidence_provenance = (evidence_provenance
                           if isinstance(evidence_provenance, dict) else {})
    strict = bool(durable
                  and evidence_provenance.get("strictPointInTime", True))
    published = entry.get("publishedAt") or entry.get("statusPublishedAt")
    if isinstance(published, datetime):
        published = published.astimezone(timezone.utc).isoformat()
    observed = entry.get("observedAt")
    if isinstance(observed, datetime):
        observed = observed.astimezone(timezone.utc).isoformat()
    selected = replay._injury_selected_availability(entry)
    return {
        "policyVersion": replay.INJURY_REPLAY_POLICY_VERSION,
        "mode": ("durable_strict" if durable
                 else "legacy_retrospective_diagnostic"),
        "policy": ("durable_strict" if durable
                   else "legacy_retrospective_diagnostic"),
        "origin": evidence_provenance.get("origin"),
        "editionId": entry.get("editionId"),
        "editionIds": list(entry.get("editionIds") or []),
        "clearingEditionId": entry.get("clearingEditionId"),
        "priorEditionId": entry.get("priorEditionId"),
        "publishedAt": published,
        "observedAt": observed,
        "selectedAvailability": selected,
        "observationCount": int(entry.get("observationCount") or 0),
        "source": entry.get("source"),
        "sourceEditionId": entry.get("sourceEditionId") or "",
        "contentSha256": entry.get("contentSha256"),
        "candidateContentSha256s": list(
            entry.get("candidateContentSha256s") or []),
        "ambiguous": bool(entry.get("ambiguous")),
        "ambiguousStatuses": list(entry.get("ambiguousStatuses") or []),
        "sameTimeConflict": bool(entry.get("sameTimeConflict")),
        "cleared": bool(entry.get("cleared")),
        "derived": bool(entry.get("derived")),
        "derivedFrom": entry.get("derivedFrom"),
        "submissionStatus": entry.get("submissionStatus"),
        "clearingEligibleSubmission": bool(
            entry.get("clearingEligibleSubmission")),
        "priorStatus": entry.get("priorStatus"),
        "priorNormalizedStatus": entry.get("priorNormalizedStatus"),
        "priorPublishedAt": entry.get("priorPublishedAt"),
        "priorPlayerTeam": entry.get("priorPlayerTeam"),
        "priorContentSha256": entry.get("priorContentSha256"),
        "provenance": entry.get("provenance"),
        "legacy": bool(entry.get("legacy")),
        "strictPointInTime": strict,
        "authoritative": strict,
        "diagnosticOnly": not strict,
    }


def _injury_input_entry(evidence, game_id, player_id, injury):
    """Build one normalized ML input provenance entry for an injury row."""
    provenance = evidence.get("injuryProvenance") or {}
    durable = _injury_entry_is_durable_strict(injury, provenance)
    detail = _injury_evidence_provenance(injury, provenance)
    raw_publication = (injury.get("statusPublishedAt")
                       or injury.get("publishedAt"))
    if isinstance(raw_publication, datetime):
        raw_publication = raw_publication.astimezone(timezone.utc).isoformat()
    raw_observed = injury.get("observedAt")
    if isinstance(raw_observed, datetime):
        raw_observed = raw_observed.astimezone(timezone.utc).isoformat()
    selected = detail.get("selectedAvailability")
    labels = []
    if durable:
        if not raw_publication or not raw_observed or not selected:
            available_raw = selected or raw_publication
            quality = "unknown"
            labels.append("INJURY_DURABLE_PUBLICATION_OR_OBSERVATION_MISSING")
        else:
            available_raw = selected
            quality = "recorded_observation"
        if injury.get("ambiguous"):
            labels.append("INJURY_DURABLE_SAME_TIME_AMBIGUOUS_UNKNOWN")
        if injury.get("cleared"):
            labels.append("INJURY_DERIVED_CLEAR_PROOF")
    else:
        if raw_publication not in (None, ""):
            if replay._is_date_only_cutoff(raw_publication):
                available_raw = raw_publication
                labels.append("DATE_ONLY_INJURY_PUBLISHED_AT_APPROXIMATION")
            else:
                available_raw = replay.canonical_timestamp(
                    raw_publication, label="injury publishedAt")
        else:
            available_raw = None
            labels.append("INJURY_REPORT_PUBLISHED_AT_MISSING")
        quality = "unknown"
        labels.extend((
            "LEGACY_INJURY_RETROSPECTIVE_DIAGNOSTIC_ONLY",
            "INJURY_LEGACY_NO_OBSERVATION_HISTORY",
            "INJURY_DIAGNOSTIC_NON_AUTHORITATIVE"))
    status_value = (injury.get("status")
                    or injury.get("injuryStatus")
                    or injury.get("designation"))
    if injury.get("ambiguous") or injury.get("status") in (None, ""):
        status_value = None
    payload = {
        "game": str(game_id), "player": str(player_id),
        "status": status_value,
        "rawStatus": injury.get("rawStatus"),
        "provenance": injury.get("provenance"),
        "editionId": detail.get("editionId"),
        "editionIds": detail.get("editionIds"),
        "clearingEditionId": detail.get("clearingEditionId"),
        "priorEditionId": detail.get("priorEditionId"),
        "publishedAt": detail.get("publishedAt"),
        "observedAt": detail.get("observedAt"),
        "selectedAvailability": detail.get("selectedAvailability"),
        "source": detail.get("source"),
        "sourceEditionId": detail.get("sourceEditionId"),
        "contentSha256": detail.get("contentSha256"),
        "ambiguous": detail.get("ambiguous"),
        "ambiguousStatuses": detail.get("ambiguousStatuses"),
        "sameTimeConflict": detail.get("sameTimeConflict"),
        "cleared": detail.get("cleared"),
        "derived": detail.get("derived"),
        "derivedFrom": detail.get("derivedFrom"),
        "priorStatus": detail.get("priorStatus"),
        "priorPublishedAt": detail.get("priorPublishedAt"),
        "legacy": detail.get("legacy"),
        "mode": detail.get("mode"),
    }
    revision_id = "injuries:" + replay.canonical_sha256(payload)
    strict_flag = bool(detail.get("strictPointInTime"))
    entry = _make_input_entry(
        "injuries", revision_id, available_raw, quality=quality,
        role="injury_status_report", game_id=str(game_id),
        player_id=str(player_id), note=injury.get("source") or injury.get("provenance"),
        extra_labels=labels,
        extra={
            "reportedStatus": status_value,
            "injuryEvidence": detail,
            "strictPointInTime": strict_flag,
            "injuryEditionId": detail.get("editionId"),
            "injuryClearingEditionId": detail.get("clearingEditionId"),
            "injuryPriorEditionId": detail.get("priorEditionId"),
            "injuryPublishedAt": detail.get("publishedAt"),
            "injuryObservedAt": detail.get("observedAt"),
            "injurySelectedAvailability": detail.get("selectedAvailability"),
            "injurySource": detail.get("source"),
            "injuryContentSha256": detail.get("contentSha256"),
            "injuryAmbiguous": bool(detail.get("ambiguous")),
            "injuryCleared": bool(detail.get("cleared")),
            "injuryLegacy": bool(detail.get("legacy")),
            "injuryReplayMode": detail.get("mode"),
        })
    entry["reportedStatus"] = status_value
    if not durable and "NON_AUTHORITATIVE_INPUT_EVIDENCE" not in (
            entry.get("approximationLabels") or ()):
        entry.setdefault("approximationLabels", []).append(
            "NON_AUTHORITATIVE_INPUT_EVIDENCE")
    return entry


def _injury_status(evidence, game_id, player_id):
    injuries = evidence.get("injuries") or {}
    entry = injuries.get((str(game_id), str(player_id)))
    provenance_meta = evidence.get("injuryProvenance") or {}
    if not isinstance(entry, dict):
        strict = bool(provenance_meta.get("strictPointInTime"))
        return {
            "reported": False, "raw": None, "category": None,
            "override": False, "publishedAt": None,
            "observedAt": None, "selectedAvailability": None,
            "provenance": provenance_meta.get("status", "unavailable_no_report"),
            "strictPointInTime": strict,
            "authoritative": bool(strict and provenance_meta.get("authoritative")),
            "diagnosticOnly": not strict,
            "ambiguous": False, "ambiguousStatuses": [],
            "editionId": None, "clearingEditionId": None,
            "priorEditionId": None, "cleared": False,
            "contentSha256": None, "injuryEvidence": None,
        }
    durable = _injury_entry_is_durable_strict(entry, provenance_meta)
    detail = _injury_evidence_provenance(entry, provenance_meta)
    raw = entry.get("status") or entry.get("injuryStatus") or entry.get("designation")
    if entry.get("ambiguous") or raw in (None, "") or not str(raw).strip():
        raw = None
        category = None
    else:
        category = _status_category(raw)
    strict = bool(durable
                  and provenance_meta.get("strictPointInTime", True))
    return {
        "reported": category is not None,
        "raw": raw, "category": category,
        "override": bool(category in OVERRIDE_STATUSES),
        "publishedAt": entry.get("statusPublishedAt") or entry.get("publishedAt"),
        "observedAt": entry.get("observedAt"),
        "selectedAvailability": detail.get("selectedAvailability"),
        "provenance": ("durable_origin_injury_edition_strict"
                       if strict else
                       "legacy_injury_retrospective_diagnostic"),
        "strictPointInTime": strict,
        "authoritative": strict,
        "diagnosticOnly": not strict,
        "ambiguous": bool(entry.get("ambiguous")),
        "ambiguousStatuses": list(entry.get("ambiguousStatuses") or []),
        "editionId": entry.get("editionId"),
        "clearingEditionId": entry.get("clearingEditionId"),
        "priorEditionId": entry.get("priorEditionId"),
        "cleared": bool(entry.get("cleared")),
        "contentSha256": entry.get("contentSha256"),
        "injuryEvidence": detail,
    }


def _schedule_game(evidence, game_id):
    schedule = evidence.get("schedule") or {}
    for game in schedule.get("games") or ():
        if str(game.get("id", game.get("gameId"))) == str(game_id):
            return game
    return None


def _resolve_team_context(evidence, target, player_id, histories_played=None):
    """Origin-only team context wrapper around replay.resolve_origin_identity.

    ``target`` is consulted for identity keys (``game``/``gameId`` and
    ``date``/``targetDate``) only.  Recorded target team, opponent and any
    outcome fields are deliberately ignored.
    """
    pid = str(player_id)
    game_id = (target.get("game") if target.get("game") is not None
               else target.get("gameId"))
    target_day = str(target.get("date") or target.get("targetDate") or "")[:10]
    identity = replay.resolve_origin_identity(
        evidence, player_id=pid, game_id=game_id, target_date=target_day)
    prior = [obs for obs in (histories_played or ())
             if str(obs.get("date", ""))[:10] < target_day]
    return {
        "originTeam": identity.get("team"),
        "originTeamAbbr": identity.get("teamAbbr"),
        "teamSource": identity.get("teamSource"),
        "teamBasis": identity.get("teamBasis"),
        "membershipStatus": identity.get("membershipStatus"),
        "membershipVerified": bool(identity.get("membershipVerified")),
        "teamConfirmed": bool(identity.get("confirmed")),
        "opponentId": identity.get("opponent"),
        "opponentSource": identity.get("opponentSource") or "missing",
        "homeAway": identity.get("homeAway"),
        "homeAwaySource": identity.get("homeAwaySource") or "unavailable",
        "scheduledTipoff": identity.get("scheduledTipoff"),
        "scheduleSource": identity.get("scheduleSource"),
        "scheduleAuthoritative": bool(identity.get("scheduleAuthoritative")),
        "scheduleReason": identity.get("scheduleReason"),
        "scheduleGame": identity.get("scheduleGame"),
        "identity": identity,
        "identityReasons": list(identity.get("reasons") or ()),
        "priorObservations": prior,
    }


def _quarter_features(observations):
    with_quarter = [obs for obs in observations if obs["quarter"] is not None][-8:]
    out = {}
    if not with_quarter:
        out.update({
            "games": 0, "q4_minutes_mean": None, "q4_share_mean": None,
            "q4_fga_per_min": None, "q4_counts_per_min": None,
            "ot_minutes_mean": None, "ot_game_rate": None, "available": 0.0,
        })
        return out
    q4_minutes = [obs["quarter"]["q4_minutes"] for obs in with_quarter]
    shares = [obs["quarter"]["q4_share"] for obs in with_quarter
              if obs["quarter"]["q4_share"] is not None]
    q4_fga_rates = [_safe_ratio(obs["quarter"]["q4_fga"], obs["quarter"]["q4_minutes"])
                    for obs in with_quarter if obs["quarter"]["q4_minutes"] > 0]
    q4_fga_rates = [value for value in q4_fga_rates if value is not None]
    q4_count_rates = [_safe_ratio(obs["quarter"]["q4_counts"], obs["quarter"]["q4_minutes"])
                      for obs in with_quarter if obs["quarter"]["q4_minutes"] > 0]
    q4_count_rates = [value for value in q4_count_rates if value is not None]
    ot_minutes = [obs["quarter"]["ot_minutes"] for obs in with_quarter]
    out.update({
        "games": len(with_quarter),
        "q4_minutes_mean": _mean(q4_minutes),
        "q4_share_mean": _mean(shares),
        "q4_fga_per_min": _mean(q4_fga_rates),
        "q4_counts_per_min": _mean(q4_count_rates),
        "ot_minutes_mean": _mean(ot_minutes),
        "ot_game_rate": _mean([1.0 if value > 0 else 0.0 for value in ot_minutes]),
        "available": 1.0,
    })
    return out


def _closing_features(rows, observations, target_day):
    usable = [(obs["date"], obs["closing"]) for obs in observations
              if obs["closing"] is not None and obs["date"] < target_day]
    out = {"games": len(usable[-12:]), "minutes_mean": None,
           "usage_rate": None, "available": 0.0}
    if not usable:
        return out
    recent = [item for item in usable[-12:]]
    minutes = [max(0.0, float(obs.get("minutes") or 0)) for _, obs in recent]
    attempts = [float(obs.get("fga") or 0) + .44 * float(obs.get("fta") or 0)
                for _, obs in recent]
    out["minutes_mean"] = _mean(minutes)
    try:
        from . import closing as closing_model
        estimate = closing_model.closing_usage_estimate(rows, _date(target_day))
        out["usage_rate"] = _num(estimate.get("all", {}).get("ratePerMinute"))
    except Exception:
        total_min = sum(minutes)
        out["usage_rate"] = (sum(attempts) + 12.0 * 0.45) / (total_min + 12.0)
    out["available"] = 1.0
    return out


def _team_recent_mean(team_rows, team, day, field, limit=10, minimum=5):
    if not team or not team_rows:
        return None, 0
    rows = [row for row in team_rows
            if str(row.get("team")) == str(team) and str(row.get("date", ""))[:10] < day]
    rows.sort(key=lambda item: (str(item.get("date", "")), str(item.get("game", ""))))
    selected = rows[-limit:]
    if len(selected) < minimum:
        return None, len(selected)
    return _mean([_num(row.get(field)) for row in selected if _num(row.get(field)) is not None]), len(selected)


def _quarter_closing_pack(rows, observations):
    return _quarter_features(observations), rows


def _advanced_block(db, origin, player_id, opponent_id):
    values = {f"adv_{field}": None for field in ADVANCED_FIELDS}
    values.update({field: None for field in OPPORTUNITY_FIELDS})
    advanced_available = 0.0
    opportunity_available = 0.0
    detail = {"advancedStatus": "unavailable_no_database", "opportunityStatus": "unavailable_no_database",
              "advancedAvailableFields": 0, "opportunityRows": 0}
    if db is None:
        return values, advanced_available, opportunity_available, detail
    origin_iso = replay.iso_timestamp(origin)
    try:
        from . import advanced_stats
        records = advanced_stats.load_player_features(db, as_of=origin_iso, player=str(player_id))
        if records:
            record = records[-1]
            source = record.get("values") or {}
            found = 0
            for field in ADVANCED_FIELDS:
                value = _num(source.get(field))
                if value is not None:
                    values[f"adv_{field}"] = value
                    found += 1
            detail["advancedStatus"] = "available" if found else "available_empty_fields"
            detail["advancedAvailableFields"] = found
            detail["advancedFeatureVersion"] = record.get("featureVersion")
            detail["advancedAvailableFrom"] = (
                record.get("availableFrom") or record.get("_availableFromStored"))
            detail["advancedObservationDate"] = record.get("observationDate")
            detail["advancedObservedAt"] = record.get("observedAt")
            detail["advancedSource"] = record.get("source")
            advanced_available = 1.0 if found else 0.0
        else:
            expired = []
            try:
                expired = advanced_stats.expired_feature_evidence(
                    db, "player_advanced_features", str(player_id),
                    as_of=origin_iso)
            except Exception:
                expired = []
            if expired:
                detail["advancedStatus"] = "expired_evidence"
                detail["advancedExpired"] = True
                detail["advancedExpiredEvidenceCount"] = len(expired)
                detail["advancedExpiredEvidence"] = expired[:10]
                detail["advancedExpiredApproximation"] = (
                    "PLAYER_ADVANCED_FEATURES_HISTORICAL_REVISION_EXPIRED")
            else:
                detail["advancedStatus"] = "empty_or_unavailable_at_origin"
                detail["advancedExpired"] = False
                detail["advancedExpiredEvidenceCount"] = 0
    except Exception as error:
        detail["advancedStatus"] = f"unavailable:{type(error).__name__}"
    try:
        from . import opportunities
        features = opportunities.load_features(db, as_of=origin_iso)
        # Opponent committed live-ball turnovers / near-rim attempts are the
        # target team's opponent opportunity context; use the latest features
        # for the opponent side strictly known at the origin.
        if features and opponent_id is not None:
            team_by_id = {}
            for feature in features:
                day = str(feature.get("date", ""))[:10]
                if str(feature.get("team")) != str(opponent_id):
                    continue
                if feature.get("liveBallTurnoversCommittedPer100") is not None:
                    team_by_id.setdefault("live", []).append(
                        (day, _num(feature.get("liveBallTurnoversCommittedPer100"))))
                if feature.get("nearRimFgaPer100") is not None:
                    team_by_id.setdefault("rim", []).append(
                        (day, _num(feature.get("nearRimFgaPer100"))))
            live = [v for _, v in sorted(team_by_id.get("live", []))[-15:] if v is not None]
            rim = [v for _, v in sorted(team_by_id.get("rim", []))[-15:] if v is not None]
            if live:
                values["opp_live_ball_turnovers_committed_per100"] = _mean(live)
            if rim:
                values["opp_near_rim_fga_per100"] = _mean(rim)
            if live or rim:
                opportunity_available = 1.0
                detail["opportunityStatus"] = "available"
                detail["opportunityRows"] = len(live) + len(rim)
                used_opportunity = [feature for feature in features
                                    if str(feature.get("team")) == str(opponent_id)]
                available_values = [feature.get("availableFrom")
                                    for feature in used_opportunity
                                    if feature.get("availableFrom")]
                if available_values:
                    detail["opportunityAvailableFrom"] = max(
                        available_values,
                        key=lambda value: replay.parse_timestamp(value))
                if used_opportunity:
                    detail["opportunitySource"] = used_opportunity[-1].get("source")
                    detail["opportunityFeatureVersion"] = used_opportunity[-1].get(
                        "featureVersion")
            else:
                detail["opportunityStatus"] = "no_opponent_rows_at_origin"
        elif not features:
            detail["opportunityStatus"] = "empty_or_unavailable_at_origin"
    except Exception as error:
        detail["opportunityStatus"] = f"unavailable:{type(error).__name__}"
    return values, advanced_available, opportunity_available, detail


def _role_events_features(events, origin_dt, target_day):
    from . import role_events as role_event_store
    active = []
    known_events = []
    manual_known = 0
    recent_trade = 0.0
    for event in events or ():
        if not isinstance(event, dict):
            continue
        if not role_event_store.event_is_available(event, origin_dt):
            continue
        known_events.append(event)
        source = str(event.get("source") or "")
        if source != "derived_from_team_change":
            manual_known += 1
        effective = str(event.get("effectiveDate") or "")[:10]
        end = str(event.get("endDate") or "")[:10] or None
        if effective and effective <= target_day and (end is None or end >= target_day):
            active.append(event)
            if event.get("type") == "trade":
                try:
                    gap = (_date(target_day) - _date(effective)).days
                except Exception:
                    gap = 999
                if 0 <= gap <= 60:
                    recent_trade = 1.0
    return {
        "role_events_known_count": float(len(known_events)),
        "role_event_starter_active": 1.0 if any(e.get("type") == "starter" for e in active) else 0.0,
        "role_event_bench_active": 1.0 if any(e.get("type") == "bench" for e in active) else 0.0,
        "role_event_trade_known_recent": recent_trade,
        "role_event_manual_known": 1.0 if manual_known > 0 else 0.0,
    }


def _hmm_features(rows, player_id, evidence, origin, target_day, hmm_params):
    out = {
        "stateProbabilities": None, "expectedMinutes": None, "startProbability": None,
        "predictiveMinutes": None, "evidenceGames": None, "status": "unavailable_no_hmm",
        "hmmVersion": None, "fitThrough": None,
    }
    if hmm_params is None:
        return out
    try:
        origin_dt = replay.parse_timestamp(origin)
        events = (evidence.get("roleEvents") or {}).get(str(player_id), [])
        context = form_model.role_forecast_context(
            rows, {"id": str(player_id)}, as_of=origin,
            hmm_params=hmm_params, cutoff_date=target_day,
            target_date=target_day, pace_by_game=evidence.get("paceByGame") or {},
            events=events, draws=16)
        if context is None:
            out["status"] = "unavailable_no_valid_minutes"
            return out
        out.update({
            "stateProbabilities": list(context.get("stateProbabilities") or []),
            "expectedMinutes": _num(context.get("expectedMinutes")),
            "startProbability": _num(context.get("startProbability")),
            "predictiveMinutes": context.get("predictiveMinutes"),
            "evidenceGames": context.get("evidenceGames"),
            "status": "available",
            "hmmVersion": context.get("hmmVersion") or hmm_params.get("version"),
            "fitThrough": hmm_params.get("through"),
        })
    except Exception as error:
        out["status"] = f"unavailable:{type(error).__name__}"
    return out


def _context_features(evidence, team, opponent, target_day):
    out = {}
    context = None
    team_rows = evidence.get("teamRows") or ()
    team_history = evidence.get("teamHistory")
    if team_history is not None and team is not None and opponent is not None:
        try:
            context = team_history.context(str(team), str(opponent), str(target_day))
        except Exception:
            context = None
    for field, key in (("team_pace", "pace"), ("team_off_rating", "off_rating"),
                       ("team_def_rating", "def_rating")):
        value, _ = _team_recent_mean(team_rows, team, str(target_day), key)
        out[field] = value
    for field, key in (("opponent_pace", "pace"), ("opponent_off_rating", "off_rating"),
                       ("opponent_def_rating", "def_rating")):
        value, _ = _team_recent_mean(team_rows, opponent, str(target_day), key)
        out[field] = value
    keys = {
        "estimatedPace": "context_estimated_pace",
        "opponentDefensiveRating": "context_opponent_defensive_rating",
        "opponentTurnoversPer100": "context_opponent_turnovers_per100",
        "opponentMissedFGPer100": "context_opponent_missed_fg_per100",
        "attempts": "context_attempts_factor",
        "freeThrows": "context_free_throws_factor",
        "rebounds": "context_rebounds_factor",
        "assists": "context_assists_factor",
        "steals": "context_steals_factor",
        "turnovers": "context_turnovers_factor",
    }
    for source_key, target_key in keys.items():
        out[target_key] = _num((context or {}).get(source_key))
    samples = (context or {}).get("sampleGames") or [None, None]
    out["context_sample_games_team"] = _num(samples[0]) if len(samples) > 0 else None
    out["context_sample_games_opponent"] = _num(samples[1]) if len(samples) > 1 else None
    out["context_available"] = 1.0 if context is not None else 0.0
    return out


def case_seed(origin, target_date, game_id, player_id, scoring_version= "", feature_version=FEATURE_VERSION):
    return replay.paired_seed("part2-task1-case-seed", FEATURE_VERSION if not feature_version else feature_version,
                              replay.iso_timestamp(origin), str(target_date)[:10], str(game_id),
                              str(player_id), str(scoring_version))


def outcome_id(target_date, game_id, player_id):
    return "|".join((str(target_date)[:10], str(game_id), str(player_id)))


def _box_line(row):
    line = {}
    for field in model_module.COUNTS:
        if field in row and row[field] is not None:
            line[field] = float(row[field])
    for alias, canonical in model_module.ALIASES.items():
        if alias in row and row[alias] is not None and canonical not in line:
            line[canonical] = float(row[alias])
    # Complete scorer-required fields with verified zeros only on a played row;
    # missing discipline fields stay explicit instead of being silently filled.
    return line


def season_for_date(day):
    """Return the NBA season start-year label for a target date ("2025" etc.).

    NBA seasons span October through June (and the archive inputs use the
    season start year, e.g. ``archive:2026``).  Dates from July onward belong
    to that calendar year's season; earlier dates belong to the prior year's
    season.
    """
    parsed = _date(str(day)[:10])
    start_year = parsed.year if parsed.month >= 7 else parsed.year - 1
    return str(start_year)


def build_outcome_record(outcome_row, *, league=None, season=None):
    """Build a separate grading record; never returned as pregame features.

    Supplied count fields are validated strictly (finite nonnegative integers,
    coherent shooting/points/rebound/miss identities, no aliases conflicts and
    no silent rounding).  Missing discipline/other fields remain explicit
    ``None`` values rather than being zero-filled; played rows with a valid
    positive fractional minutes value keep those minutes verbatim.
    """
    status = str(outcome_row.get("status") or "unknown").casefold()
    raw_minutes = outcome_row.get("min")
    if isinstance(raw_minutes, (bool, np.bool_)):
        raise scoring_line_module.ScoringLineError(
            "outcome minutes cannot be boolean", code="invalid_minutes")
    minutes = _num(raw_minutes)
    if status == "played":
        if minutes is not None and minutes > 0:
            minutes = scoring_line_module.validate_minutes_value(
                minutes, label="outcome minutes", allow_zero=False)
        elif minutes is not None and minutes < 0:
            raise scoring_line_module.ScoringLineError(
                "outcome minutes cannot be negative", code="negative_minutes")
    played = bool(status == "played" and minutes is not None and minutes > 0)
    target_day = str(outcome_row.get("date", ""))[:10]
    record = {
        "recordType": "outcome", "outcomeVersion": OUTCOME_VERSION,
        "gradingOnly": True,
        "outcomeId": outcome_id(target_day, outcome_row.get("game"),
                                outcome_row.get("player")),
        "gameId": str(outcome_row.get("game")),
        "playerId": str(outcome_row.get("player")),
        "targetDate": target_day,
        "league": league if league is not None else DEFAULT_LEAGUE_ID,
        "season": season if season is not None else season_for_date(target_day),
        "team": str(outcome_row.get("team")) if outcome_row.get("team") is not None else None,
        "opponent": (str(outcome_row.get("opponent"))
                     if outcome_row.get("opponent") is not None else None),
        "status": status,
        "playedVerified": played,
        "positiveMinutes": played,
        "minutes": float(minutes) if played else None,
        "boxScore": None,
        "disciplineVerified": (bool(outcome_row.get("disciplineVerified"))
                               if played else None),
        "starter": outcome_row.get("starter") if played else None,
        "source": "current_appearances_final_rows_grading_only",
        "revisionKnownFrom": outcome_row.get("_known_from") or outcome_row.get("known_from"),
        "note": ("DNP/missing outcomes never receive zero playing statistics"
                 if not played else "verified positive-minute appearance only"),
    }
    if played:
        supplied = {}
        for raw_key, raw_value in outcome_row.items():
            key = str(raw_key)
            if key in scoring_line_module.ALLOWED_SCORING_FIELDS and raw_value is not None:
                supplied[key] = raw_value
        validated = scoring_line_module.validate_scoring_line(
            supplied, require_complete=False, context="outcome row")
        record["boxScore"] = {
            field: (int(validated[field]) if field in validated else None)
            for field in model_module.COUNTS
        }
    # Shared appearance/evidence classification (without league weights yet).
    # Classify the original source row before normalizing non-played records so
    # contradictory evidence (e.g. documented DNP with positive minutes) is
    # preserved rather than silently rewritten to a clean DNP.  The full
    # scoring availability is evaluated by outcome_evidence(outcome, weights) /
    # score_outcome when the exact league configuration is known.
    source_classification_row = {
        "game": outcome_row.get("game"), "player": outcome_row.get("player"),
        "date": outcome_row.get("date"),
    }
    for key in ("status", "statusRaw", "statusSource", "min",
                "disciplineVerified"):
        if key in outcome_row:
            source_classification_row[key] = outcome_row.get(key)
    for field in model_module.COUNTS:
        if field in outcome_row:
            source_classification_row[field] = outcome_row.get(field)
    appearance_classification = grading_evidence.classify(
        source_classification_row, scoring_weights={}, source="appearance")
    result_state = appearance_classification.get("resultState")
    record["resultState"] = result_state
    record["appearanceEvidence"] = {
        "classifierVersion": appearance_classification.get("classifierVersion"),
        "resultState": result_state,
        "reasons": list(appearance_classification.get("reasons") or []),
        "originalStatus": appearance_classification.get("originalStatus"),
        "source": appearance_classification.get("source"),
        "observation": appearance_classification.get("observation"),
    }
    record["playedVerified"] = bool(result_state == "verified_played")
    record["positiveMinutes"] = bool(result_state == "verified_played")
    if result_state != "verified_played":
        if result_state in {"corrupt_contradictory", "unknown_incomplete"}:
            evidence_record = {
                key: outcome_row.get(key)
                for key in ("status", "statusRaw", "statusSource", "played",
                            "playedVerified", "min", "disciplineVerified",
                            "game", "player", "date")
                if key in outcome_row
            }
            for field in model_module.COUNTS:
                if field in outcome_row:
                    evidence_record[field] = outcome_row.get(field)
            record["evidenceRecord"] = evidence_record
        record["boxScore"] = None
        record["minutes"] = None
        record["starter"] = None
    return record


def outcome_line_for_scoring(outcome):
    """Return a complete canonical 16-count box line for scoring, or ``None``.

    Non-played outcomes (DNP/inactive/missing) and played rows with a missing
    required box-score field are never zero-filled for grading and return
    ``None``.  Supplied count values, aliases, physical shooting identities
    (including the two-point inequality), points identity and duplicated
    derived fields are validated centrally.  Malformed supplied values raise
    :class:`scoring_line.ScoringLineError` instead of being rounded or guessed.
    Fractional minutes are never inserted into the integer-count line.
    """
    if not isinstance(outcome, dict):
        return None
    if not outcome.get("playedVerified") or not isinstance(outcome.get("boxScore"), dict):
        return None
    supplied = {}
    for raw_key, raw_value in outcome["boxScore"].items():
        key = str(raw_key)
        if key == "min":
            raise scoring_line_module.ScoringLineError(
                "fractional minutes must not be placed in boxScore counts",
                code="minutes_in_count_line")
        if key not in scoring_line_module.ALLOWED_SCORING_FIELDS:
            raise scoring_line_module.ScoringLineError(
                f"unsupported scoring field in outcome boxScore: {key}",
                code="unsupported_scoring_field")
        if raw_value is None:
            continue
        supplied[key] = raw_value
    canonical = scoring_line_module.validate_scoring_line(
        supplied, require_complete=False, context="outcome box score")
    if any(field not in canonical for field in model_module.COUNTS):
        return None
    return {field: int(canonical[field]) for field in model_module.COUNTS}


def outcome_scoring_line(outcome, weights):
    """Reconstruct the complete scorer-ready line (including ``min`` when
    needed) for one outcome, or ``None`` when explicitly unavailable."""
    line = outcome_line_for_scoring(outcome)
    if line is None:
        return None
    weights = dict(weights or {})
    raw_minutes = outcome.get("minutes")
    if scoring_line_module.requires_minutes(weights):
        if raw_minutes is None or isinstance(raw_minutes, (bool, np.bool_)):
            return None
        try:
            minutes = scoring_line_module.validate_minutes_value(
                raw_minutes, label="outcome minutes", allow_zero=False)
        except scoring_line_module.ScoringLineError:
            return None
        return scoring_line_module.scoring_line_for_minutes(
            line, minutes, require_positive=True)
    if raw_minutes is not None:
        hours = scoring_line_module.validate_minutes_value(
            raw_minutes, label="outcome minutes", allow_zero=True)
        if hours <= 0:
            return None
    return line


def outcome_evidence(outcome, weights):
    """Classify one ML outcome's result and scoring evidence with shared A17a rules."""
    return grading_evidence.ml_outcome_classification(outcome, weights)


def partition_outcomes(outcomes, weights=None):
    """Split outcomes into authoritative/provisional/excluded diagnostic cohorts."""
    return grading_evidence.partition_outcomes(outcomes, weights)


def outcome_evidence_summary(outcome, weights):
    classification = outcome_evidence(outcome, weights)
    return grading_evidence.evidence_summary(classification), classification


def outcome_authoritative(outcome, weights):
    classification = outcome_evidence(outcome, weights)
    return bool(grading_evidence.is_authoritative_played(classification))


def outcome_provisional(outcome, weights):
    classification = outcome_evidence(outcome, weights)
    return bool(grading_evidence.is_provisional_played(classification))


def outcome_diagnostic_score(outcome, weights):
    """Return the box-line FPTS for a diagnostic summary (provisional or authoritative).

    Never use this value for authoritative accuracy/beat/threshold grades; use
    :func:`score_outcome` for authoritative scoring only.
    """
    classification = outcome_evidence(outcome, weights)
    scoring = classification.get("scoring") or {}
    value = scoring.get("authoritativeFpts")
    if value is None:
        value = scoring.get("provisionalFpts")
    if value is None:
        value = scoring.get("computedFpts")
    if value is None:
        return None
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return number if math.isfinite(number) else None


def score_outcome(outcome, weights):
    """Score a played outcome under ``weights`` using its paired minutes.

    Only shared-classifier authoritative evidence (verified played + verified
    complete scoring inputs under the exact league weights) returns a numeric
    score.  Unverified required discipline fields (including nonzero tf/ff
    weights with unverified or missing disciplineVerified), non-played rows,
    DNP/unknown/corrupt evidence, missing minutes and incomplete box counts
    return ``None`` (explicit unavailable).  Invalid supplied counts still
    raise the central typed ``ScoringLineError``; no field is zero-filled.
    """
    if not isinstance(outcome, dict) or not outcome.get("playedVerified"):
        return None
    line = outcome_scoring_line(outcome, weights)
    if line is None:
        return None
    weights = dict(weights or {})
    classification = outcome_evidence(outcome, weights)
    if not grading_evidence.is_authoritative_played(classification):
        return None
    value = (classification.get("scoring") or {}).get("authoritativeFpts")
    if value is None:
        return None
    value = float(value)
    return value if math.isfinite(value) else None


def build_grading_record(evidence, outcome_row, *, player_id=None, case_id=None,
                         precomputed_case=None):
    """Build the separate grading-only target identity/mismatch record.

    Actual team/opponent labels and later trade/roster mismatch exclusions live
    here and never enter pregame features, missingness, coverage reasons, seed
    or fallback disposition.  Forecast identity comes from the origin-only
    pregame case (or the shared origin resolver for standalone calls); target
    outcome values are graded afterward.

    ``precomputed_case`` lets the dataset builder reuse the already-resolved
    origin identity from the pregame case without resolving it twice; the
    result is validated to match the shared grading resolver semantics.
    """
    pid = str(player_id or outcome_row.get("player"))
    game_id = str(outcome_row.get("game"))
    target_day = str(outcome_row.get("date", ""))[:10]
    if precomputed_case is None:
        resolved = replay.resolve_grading_target(
            evidence, outcome_row, player_id=pid)
        actual_team = resolved.get("actualTeam")
        actual_opponent = resolved.get("actualOpponent")
        forecast_team = resolved.get("forecastTeam")
        forecast_opponent = resolved.get("forecastOpponent")
        forecast_home_away = resolved.get("forecastHomeAway")
        forecast_tipoff = resolved.get("forecastScheduledTipoff")
        forecast_schedule_source = resolved.get("forecastScheduleSource")
        forecast_schedule_authoritative = bool(
            resolved.get("forecastScheduleAuthoritative"))
        team_changed = bool(resolved.get("teamChanged"))
        team_mismatch = bool(resolved.get("teamMismatch"))
        opponent_mismatch = bool(resolved.get("opponentMismatch"))
        identity_reasons = list(resolved.get("identityReasons") or ())
        exclusion_reasons = list(resolved.get("exclusionReasons") or ())
        usable = bool(resolved.get("usable"))
        version = resolved.get("version")
        resolved_case_id = case_id
        if resolved_case_id is None:
            try:
                resolved_case_id = replay.case_id(
                    evidence.get("origin"), target_day, pid, game_id)
            except Exception:
                resolved_case_id = None
    else:
        aliases = {}
        try:
            aliases = replay._origin_team_aliases(evidence or {})
        except Exception:
            aliases = {}
        def _canon(value):
            if value is None or value == "":
                return None
            try:
                return replay._canonical_origin_team(evidence or {}, value, aliases)
            except Exception:
                return str(value)
        actual_team = _canon(outcome_row.get("team"))
        actual_opponent = _canon(outcome_row.get("opponent"))
        coverage = precomputed_case.get("coverage") or {}
        resolution = coverage.get("teamResolution") or {}
        forecast_team = precomputed_case.get("team")
        forecast_opponent = precomputed_case.get("opponent")
        forecast_home_away = precomputed_case.get("homeAway")
        forecast_tipoff = precomputed_case.get("targetScheduledTipoff")
        forecast_schedule_source = resolution.get("scheduleSource")
        forecast_schedule_authoritative = bool(
            resolution.get("scheduleAuthoritative"))
        identity_reasons = list(resolution.get("reasons") or ())
        exclusion_reasons = []
        for reason in identity_reasons:
            if reason in {"ORIGIN_ROSTER_AMBIGUOUS", "TEAM_UNAVAILABLE"}:
                exclusion_reasons.append(reason)
        if actual_team is None:
            exclusion_reasons.append("TEAM_UNAVAILABLE")
        if forecast_team is None:
            exclusion_reasons.append("TEAM_UNAVAILABLE")
        elif actual_team is not None and str(actual_team) != str(forecast_team):
            exclusion_reasons.append("TEAM_CHANGED_OR_ROSTER_UNAVAILABLE")
        exclusion_reasons = list(dict.fromkeys(exclusion_reasons))
        team_changed = bool(actual_team is not None and forecast_team is not None
                            and str(actual_team) != str(forecast_team))
        team_mismatch = team_changed
        opponent_mismatch = bool(
            actual_opponent is not None and forecast_opponent is not None
            and str(actual_opponent) != str(forecast_opponent))
        usable = not exclusion_reasons
        version = replay.ORIGIN_IDENTITY_VERSION
        resolved_case_id = case_id or precomputed_case.get("caseId")
    record = {
        "recordType": "gradingRecord",
        "gradingRecordVersion": GRADING_RECORD_VERSION,
        "gradingOnly": True,
        "caseId": resolved_case_id,
        "outcomeId": outcome_id(target_day, game_id, pid),
        "playerId": pid,
        "gameId": game_id,
        "targetDate": target_day,
        "actualTeam": actual_team,
        "actualOpponent": actual_opponent,
        "forecastTeam": forecast_team,
        "forecastOpponent": forecast_opponent,
        "forecastHomeAway": forecast_home_away,
        "forecastScheduledTipoff": forecast_tipoff,
        "forecastScheduleSource": forecast_schedule_source,
        "forecastScheduleAuthoritative": forecast_schedule_authoritative,
        "teamChanged": team_changed,
        "teamMismatch": team_mismatch,
        "opponentMismatch": opponent_mismatch,
        "identityReasons": identity_reasons,
        "exclusionReasons": exclusion_reasons,
        "usable": usable,
        "version": version,
    }
    return record


def _schedule_game_day(game):
    return str(
        game.get("date") or game.get("gameDate")
        or game.get("effectiveTipoff") or game.get("tipoff")
        or game.get("scheduledTipoff") or "")[:10]


def _canonical_team_token(evidence, value, aliases):
    if value in (None, ""):
        return None
    try:
        return replay._canonical_origin_team(evidence, value, aliases)
    except Exception:
        return str(value)


def enumerate_origin_universe(evidence, *, target_date):
    """Enumerate origin-known scheduled player opportunities without outcomes.

    The universe is built exclusively from origin-known evidence: a dated
    authoritative origin schedule revision (known by the origin) and the
    origin roster snapshot plus origin-known team spells/transactions.  Actual
    target appearance/outcome rows are never consulted.  Missing/legacy
    schedule or roster evidence returns an explicit unknown/diagnostic status
    with zero authoritative opportunities instead of manufacturing a snapshot
    from later data.
    """
    result = {
        "version": ORIGIN_UNIVERSE_VERSION,
        "origin": None,
        "targetDate": str(target_date)[:10] if target_date else None,
        "status": "unknown_origin_evidence_unavailable",
        "authoritative": False,
        "reasons": [],
        "approximations": [],
        "opportunities": [],
        "unknownCandidates": [],
        "opportunityKeys": [],
        "scheduledGames": [],
        "scheduledGameIds": [],
        "scheduledTeams": [],
        "rosterPlayerIds": [],
        "rosterPlayerCount": 0,
        "candidatePlayerCount": 0,
        "universeRevision": None,
        "universeRevisionId": None,
        "schedule": {
            "authoritative": False, "available": False, "source": None,
            "revisionId": None, "knownFrom": None, "reason": None,
            "approximations": [], "gameCount": 0, "targetDateGameCount": 0,
            "unresolvedTargetDateGameCount": 0,
        },
        "identity": {
            "rosterSnapshotIssuedAt": None, "snapshotKnownAtOrigin": False,
            "rosterAvailable": False, "peopleCount": 0,
            "teamSpellCandidateCount": 0, "status": "unavailable",
            "approximation": None,
        },
    }
    if not isinstance(evidence, dict):
        result["reasons"] = ["EVIDENCE_MISSING"]
        return result
    origin_raw = evidence.get("origin") or evidence.get("informationCutoff")
    if origin_raw in (None, ""):
        result["reasons"] = ["ORIGIN_TIMESTAMP_UNAVAILABLE"]
        return result
    origin_iso = replay.iso_timestamp(origin_raw)
    result["origin"] = origin_iso
    target_day = str(target_date)[:10] if target_date else None
    if target_day:
        try:
            target_day = _date(target_day).isoformat()
        except ValueError:
            result["reasons"] = ["INVALID_TARGET_DATE"]
            return result
        result["targetDate"] = target_day
    schedule = replay.resolve_origin_schedule(evidence)
    raw_schedule = evidence.get("schedule") if isinstance(evidence.get("schedule"), dict) else {}
    schedule_meta = {
        "authoritative": bool(schedule.get("authoritative")),
        "available": bool(schedule.get("available")),
        "source": schedule.get("source") or raw_schedule.get("source"),
        "revisionId": (schedule.get("revisionId")
                       or raw_schedule.get("scheduleVersion")
                       or schedule.get("scheduleVersion")),
        "knownFrom": schedule.get("knownFrom") or raw_schedule.get("knownFrom"),
        "reason": schedule.get("reason"),
        "evidenceReason": schedule.get("evidenceReason"),
        "approximations": list(schedule.get("approximations")
                               or raw_schedule.get("approximations") or []),
        "gameCount": 0,
        "targetDateGameCount": 0,
        "unresolvedTargetDateGameCount": 0,
        "strictProspective": bool(schedule.get("strictProspective")),
        "boundaryRevisionId": (schedule.get("boundaryRevisionId")
                               or raw_schedule.get("boundaryRevisionId")),
        "boundarySource": (schedule.get("boundarySource")
                           or raw_schedule.get("boundarySource")),
        "boundarySourceVersion": (
            schedule.get("boundarySourceVersion")
            or raw_schedule.get("boundarySourceVersion")),
        "boundarySourceHash": (schedule.get("boundarySourceHash")
                               or raw_schedule.get("boundarySourceHash")),
        "boundaryObservedAt": (schedule.get("boundaryObservedAt")
                               or raw_schedule.get("boundaryObservedAt")),
        "boundaryObservedAtExplicit": (
            schedule.get("boundaryObservedAtExplicit")
            if schedule.get("boundaryObservedAtExplicit") is not None
            else raw_schedule.get("boundaryObservedAtExplicit")),
        "boundaryKnownFrom": (schedule.get("boundaryKnownFrom")
                              or raw_schedule.get("boundaryKnownFrom")),
        "boundaryRecordedAt": (schedule.get("boundaryRecordedAt")
                               or raw_schedule.get("boundaryRecordedAt")),
        "boundaryEffectiveAvailableAt": (
            schedule.get("boundaryEffectiveAvailableAt")
            or raw_schedule.get("boundaryEffectiveAvailableAt")),
        "boundaryAvailabilityBasis": (
            schedule.get("boundaryAvailabilityBasis")
            or raw_schedule.get("boundaryAvailabilityBasis")),
        "boundaryAvailabilityReason": (
            schedule.get("boundaryAvailabilityReason")
            or raw_schedule.get("boundaryAvailabilityReason")),
        "boundaryAvailabilityBackdatedClaim": bool(
            schedule.get("boundaryAvailabilityBackdatedClaim")
            or raw_schedule.get("boundaryAvailabilityBackdatedClaim")),
        "boundaryEarlierPublicationVerified": bool(
            schedule.get("boundaryEarlierPublicationVerified")
            or raw_schedule.get("boundaryEarlierPublicationVerified")),
        "boundaryObservationMissing": (
            schedule.get("boundaryObservationMissing")
            if schedule.get("boundaryObservationMissing") is not None
            else raw_schedule.get("boundaryObservationMissing")),
        "boundaryAvailabilityContractVersion": (
            schedule.get("boundaryAvailabilityContractVersion")
            or raw_schedule.get("boundaryAvailabilityContractVersion")),
        "boundaryVerified": (schedule.get("boundaryVerified")
                             if schedule.get("boundaryVerified") is not None
                             else raw_schedule.get("boundaryVerified")),
        "boundaryProvisional": (
            schedule.get("boundaryProvisional")
            if schedule.get("boundaryProvisional") is not None
            else raw_schedule.get("boundaryProvisional")),
        "boundaryReason": (schedule.get("boundaryReason")
                           or raw_schedule.get("boundaryReason")),
        "calendarScope": (schedule.get("calendarScope")
                          or raw_schedule.get("calendarScope")),
    }
    identity_meta = (((evidence.get("sources") or {}).get("identity")
                      if isinstance(evidence.get("sources"), dict) else None) or {})
    people = evidence.get("peopleAtOrigin") or {}
    if not isinstance(people, dict):
        people = {}
    snapshot_issued = identity_meta.get("snapshotIssuedAt")
    identity_meta_out = {
        "rosterSnapshotIssuedAt": snapshot_issued,
        "snapshotKnownAtOrigin": bool(identity_meta.get("knownAtOrigin")
                                      or snapshot_issued),
        "rosterAvailable": bool(people),
        "peopleCount": len(people),
        "teamSpellCandidateCount": 0,
        "status": ("available" if people else
                   (identity_meta.get("status")
                    or "unavailable_no_origin_snapshot")),
        "approximation": identity_meta.get("approximation"),
        "strictPointInTime": bool(identity_meta.get("strictPointInTime")),
        "teamIdMapSource": identity_meta.get("teamIdMapSource"),
        "teamIdMapApproximation": identity_meta.get("teamIdMapApproximation"),
        "source": identity_meta.get("source"),
        "leagueId": identity_meta.get("leagueId"),
        "season": identity_meta.get("season"),
        "snapshotSeason": identity_meta.get("snapshotSeason"),
        "seasonBasis": identity_meta.get("seasonBasis"),
        "seasonMatchedBy": identity_meta.get("seasonMatchedBy"),
        "seasonInferred": bool(identity_meta.get("seasonInferred")),
        "seasonProvisional": bool(identity_meta.get("seasonProvisional")),
        "snapshotRosterId": identity_meta.get("snapshotRosterId"),
        "snapshotDigest": identity_meta.get("snapshotDigest"),
        "snapshotRevision": identity_meta.get("snapshotRevision"),
        "requestedLeague": identity_meta.get("requestedLeague"),
        "requestedSeason": identity_meta.get("requestedSeason"),
        "requestedRoster": identity_meta.get("requestedRoster"),
        "rosterMatch": identity_meta.get("rosterMatch"),
        "selectionReason": identity_meta.get("selectionReason"),
    }
    result["schedule"] = schedule_meta
    result["identity"] = identity_meta_out
    if not schedule.get("authoritative"):
        source_text = str(schedule_meta.get("source") or "")
        if source_text == "legacy_saved_schedule" or raw_schedule.get("games"):
            result["status"] = "diagnostic_retrospective_schedule_non_authoritative"
            result["reasons"] = [
                schedule_meta.get("reason")
                or "SCHEDULE_PROVISIONAL_NOT_AUTHORITATIVE",
                "ORIGIN_SCHEDULE_NON_AUTHORITATIVE",
            ]
        else:
            result["status"] = "unknown_schedule_unavailable"
            result["reasons"] = [
                schedule_meta.get("reason") or "SCHEDULE_UNAVAILABLE_AT_ORIGIN"]
        result["approximations"] = list(dict.fromkeys(
            list(schedule_meta.get("approximations") or [])
            + ([schedule_meta.get("reason")] if schedule_meta.get("reason") else [])))
        return result
    # Authoritative origin schedule is present.  First establish whether any
    # game is scheduled on the target date; a missing roster snapshot only
    # makes the player universe unknown when there are scheduled games to fill.
    try:
        aliases = replay._origin_team_aliases(evidence)
    except Exception:
        aliases = {}
    target_games = []
    unresolved_games = []
    for game in schedule.get("games") or ():
        if not isinstance(game, dict):
            continue
        game_id = game.get("id", game.get("gameId", game.get("game_id")))
        if game_id in (None, ""):
            continue
        day = _schedule_game_day(game)
        if target_day and day != target_day:
            continue
        home = replay._schedule_game_side(game, "home", evidence, aliases)
        away = replay._schedule_game_side(game, "away", evidence, aliases)
        entry = {
            "gameId": str(game_id), "date": day,
            "home": str(home) if home is not None else None,
            "away": str(away) if away is not None else None,
            "homeAwayResolved": bool(
                home is not None and away is not None and str(home) != str(away)),
            "tipoff": (game.get("effectiveTipoff") or game.get("tipoff")
                       or game.get("verifiedTipoff")
                       or game.get("scheduledTipoff")),
            "week": game.get("week"),
            "postponed": bool(game.get("postponed")),
            "rescheduled": bool(game.get("rescheduled")),
            "cancelled": bool(game.get("cancelled") or game.get("canceled")),
        }
        if not entry["homeAwayResolved"]:
            unresolved_games.append(entry)
            continue
        target_games.append(entry)
    schedule_meta["gameCount"] = len(schedule.get("games") or [])
    schedule_meta["targetDateGameCount"] = len(target_games) + len(unresolved_games)
    schedule_meta["unresolvedTargetDateGameCount"] = len(unresolved_games)
    result["scheduledGames"] = target_games + unresolved_games
    result["scheduledGameIds"] = sorted({entry["gameId"]
                                         for entry in target_games})
    result["scheduledTeams"] = sorted({
        team for entry in target_games
        for team in (entry["home"], entry["away"]) if team is not None})
    result["rosterPlayerIds"] = sorted(str(pid) for pid in people)
    result["rosterPlayerCount"] = len(people)
    if unresolved_games:
        result["status"] = "unknown_scheduled_matchup_unresolved"
        result["reasons"] = ["ORIGIN_SCHEDULED_MATCHUP_UNRESOLVED"]
        return result
    if not target_games:
        result["status"] = "authoritative_no_scheduled_games"
        result["authoritative"] = True
        result["reasons"] = ["NO_SCHEDULED_GAME_ON_TARGET_DATE"]
        universe_payload = {
            "version": ORIGIN_UNIVERSE_VERSION,
            "origin": origin_iso, "targetDate": target_day,
            "scheduleRevisionId": schedule_meta.get("revisionId"),
            "scheduleKnownFrom": schedule_meta.get("knownFrom"),
            "scheduleSource": schedule_meta.get("source"),
            "scheduledGameIds": [],
            "rosterSnapshotIssuedAt": snapshot_issued,
            "rosterPeopleSha256": replay.canonical_sha256(sorted(
                (str(pid), _canonical_team_token(
                    evidence,
                    (person.get("nbaTeamId") or person.get("teamId")
                     or person.get("team")) if isinstance(person, dict) else None,
                    aliases))
                for pid, person in people.items())),
            "opportunityKeys": [],
        }
        digest = replay.canonical_sha256(universe_payload)
        result["universeRevision"] = "origin-universe:" + digest
        result["universeRevisionId"] = result["universeRevision"]
        return result
    # A complete origin roster snapshot is required once scheduled games must
    # be populated; history rows alone cannot prove absence of unrostered
    # players.
    if not people:
        result["status"] = "unknown_origin_roster_unavailable"
        result["reasons"] = ["ORIGIN_ROSTER_SNAPSHOT_UNAVAILABLE",
                             "ROSTER_AT_ORIGIN_UNAVAILABLE"]
        if identity_meta.get("approximation"):
            result["approximations"] = [str(identity_meta["approximation"])]
        return result
    scheduled_teams = set(result["scheduledTeams"])
    scheduled_by_team = defaultdict(list)
    for entry in target_games:
        scheduled_by_team[entry["home"]].append(entry)
        scheduled_by_team[entry["away"]].append(entry)
    histories = evidence.get("histories") or {}
    role_events = evidence.get("roleEvents") or {}
    candidate_ids = (set(str(pid) for pid in people)
                     | set(str(pid) for pid in histories)
                     | set(str(pid) for pid in role_events))
    result["candidatePlayerCount"] = len(candidate_ids)
    role_candidate_count = 0

    def _raw_tokens(pid):
        tokens = []
        person = people.get(pid)
        if isinstance(person, dict):
            tokens.extend((person.get("nbaTeamId"), person.get("teamId"),
                           person.get("team")))
        for row in histories.get(pid) or ():
            if isinstance(row, dict):
                tokens.append(row.get("team"))
        for event in role_events.get(pid) or ():
            if isinstance(event, dict):
                tokens.extend((event.get("team"), event.get("toTeam"),
                               event.get("fromTeam")))
        canonical = set()
        for token in tokens:
            value = _canonical_team_token(evidence, token, aliases)
            if value not in (None, ""):
                canonical.add(str(value))
        return canonical

    opportunities = []
    unknown_candidates = []
    seen = set()
    for pid in sorted(candidate_ids):
        possible = _raw_tokens(pid) & scheduled_teams
        if not possible:
            continue
        role_candidate_count += 1
        membership = replay.resolve_origin_membership(
            evidence, player_id=pid, target_date=target_day)
        team = membership.get("team")
        membership_verified = bool(membership.get("membershipVerified"))
        membership_status = membership.get("membershipStatus") or "unavailable"
        reasons = list(membership.get("reasons") or ())
        if team is None:
            unknown_candidates.append({
                "player": pid,
                "membershipStatus": membership_status,
                "membershipVerified": False,
                "teamSource": membership.get("teamSource"),
                "teamBasis": membership.get("teamBasis"),
                "rosterTeamAtOrigin": membership.get("rosterTeamAtOrigin"),
                "reasons": reasons or ["TEAM_UNAVAILABLE"],
                "matchedScheduledTeams": sorted(possible),
            })
            continue
        if str(team) not in scheduled_teams:
            continue
        person = people.get(pid) if isinstance(people.get(pid), dict) else None
        roster_token = (
            _canonical_team_token(
                evidence,
                (person.get("nbaTeamId") or person.get("teamId")
                 or person.get("team")) if person else None, aliases))
        source_parts = []
        if person is not None and roster_token is not None \
                and str(roster_token) == str(team):
            source_parts.append("origin_roster_snapshot")
        if str(membership.get("teamSource") or "") in (
                "origin_history", "origin_trade_event"):
            source_parts.append("origin_team_spell")
        if not source_parts and membership.get("teamSource"):
            source_parts.append(str(membership["teamSource"]))
        source_label = "+".join(dict.fromkeys(source_parts)) or "origin_universe"
        for game in scheduled_by_team[str(team)]:
            key = (pid, game["gameId"], game["date"])
            if key in seen:
                continue
            seen.add(key)
            if str(game["home"]) == str(team):
                opponent = game["away"]
                home_away = 1.0
            else:
                opponent = game["home"]
                home_away = 0.0
            opportunity = {
                "player": pid,
                "game": game["gameId"],
                "date": game["date"],
                "targetIdentificationSource": "origin_known_player_game_universe",
                "team": str(team),
                "teamAbbr": membership.get("teamAbbr"),
                "opponent": str(opponent),
                "opponentAbbr": replay._origin_team_abbr(evidence, opponent),
                "homeAway": home_away,
                "teamSource": membership.get("teamSource"),
                "teamBasis": membership.get("teamBasis"),
                "membershipStatus": membership_status,
                "membershipVerified": membership_verified,
                "rosterTeamAtOrigin": membership.get("rosterTeamAtOrigin"),
                "rosterSnapshotIssuedAt": snapshot_issued,
                "scheduleRevisionId": schedule_meta.get("revisionId"),
                "scheduleSource": schedule_meta.get("source"),
                "scheduleKnownFrom": schedule_meta.get("knownFrom"),
                "scheduleAuthoritative": True,
                "scheduleStatus": "authoritative",
                "scheduledTipoff": game.get("tipoff"),
                "scheduledGame": dict(game),
                "universeVersion": ORIGIN_UNIVERSE_VERSION,
                "universeStatus": ("authoritative" if membership_verified
                                   else "unverified_identity"),
                "universeClassification": (
                    "origin_known_verified_identity" if membership_verified
                    else "origin_known_unverified_identity"),
                "universeSource": source_label,
                "universeReasons": reasons,
                "forecastOpportunity": membership_verified,
            }
            opportunities.append(opportunity)
    opportunities.sort(key=lambda item: (item["date"], item["game"],
                                         item["player"]))
    unknown_candidates.sort(key=lambda item: item["player"])
    result["opportunities"] = opportunities
    result["unknownCandidates"] = unknown_candidates
    result["opportunityKeys"] = sorted(
        [item["player"], item["game"], item["date"]] for item in opportunities)
    result["identity"]["teamSpellCandidateCount"] = role_candidate_count
    universe_payload = {
        "version": ORIGIN_UNIVERSE_VERSION,
        "origin": origin_iso,
        "targetDate": target_day,
        "scheduleRevisionId": schedule_meta.get("revisionId"),
        "scheduleKnownFrom": schedule_meta.get("knownFrom"),
        "scheduleSource": schedule_meta.get("source"),
        "scheduledGamesSha256": replay.canonical_sha256([
            {key: game.get(key) for key in
             ("gameId", "date", "home", "away", "tipoff", "week")}
            for game in target_games]),
        "rosterSnapshotIssuedAt": snapshot_issued,
        "rosterPeopleSha256": replay.canonical_sha256(sorted(
            (str(pid), _canonical_team_token(
                evidence,
                (person.get("nbaTeamId") or person.get("teamId")
                 or person.get("team")) if isinstance(person, dict) else None,
                aliases))
            for pid, person in people.items())),
        "opportunityKeys": result["opportunityKeys"],
        "unknownCandidateKeys": sorted(
            [item["player"], item["reasons"]] for item in unknown_candidates),
    }
    digest = replay.canonical_sha256(universe_payload)
    universe_revision = "origin-universe:" + digest
    result["universeRevision"] = universe_revision
    result["universeRevisionId"] = universe_revision
    for item in opportunities:
        item["universeRevision"] = universe_revision
        item["universeRevisionId"] = universe_revision
    result["status"] = ("authoritative" if not unknown_candidates
                        else "authoritative_with_unknown_identity_candidates")
    result["authoritative"] = True
    if unknown_candidates:
        result["reasons"] = sorted({
            reason for item in unknown_candidates
            for reason in (item.get("reasons") or ["TEAM_UNAVAILABLE"])})
    return result


def origin_known_player_game_targets(evidence, *, target_date):
    """Candidate targets from an origin roster/team-spell universe + schedule.

    Returns an empty list when the origin roster snapshot or authoritative
    origin schedule is unavailable; historical final outcomes are never used
    to fabricate a forecast opportunity.  Real DB origins without an origin
    snapshot or dated schedule revision therefore yield no authoritative
    opportunity targets.
    """
    enumeration = enumerate_origin_universe(evidence, target_date=target_date)
    if not enumeration.get("authoritative"):
        return []
    return [dict(item) for item in (enumeration.get("opportunities") or ())]


def build_pregame_case(evidence, target, *, league=None, season=None,
                       scoring_version=None, scoring_weights=None,
                       hmm_params=None, hmm_fit=None, db=None,
                       feature_version=FEATURE_VERSION, include_optional=True,
                       candidate_source="historical_final_outcome_target",
                       revision_aware=False, require_authoritative_inputs=False,
                       allow_diagnostic_inputs=True, strict_point_in_time=False,
                       origin_universe=None):
    """Build one origin-aware pregame case from origin ``evidence``.

    ``target`` supplies only target identity (``game``, ``player``, ``date``).
    Any recorded target ``team``/``opponent`` strings and target actual
    minutes, starter designation, box-score statistics and status are never
    read here.  Outcomes and grading-team mismatch comparisons live in the
    separate outcome/grading record (:func:`build_outcome_record`,
    :func:`build_grading_record` and
    :func:`replay_origin.resolve_grading_target`).

    ``candidate_source`` records how the target was identified.  Historical
    final outcomes identify a retrospective matched cohort only; they can
    never create a forecast opportunity or certify origin-known eligibility.
    Only an explicit ``origin_known_player_game_universe`` target whose origin
    identity and scheduled matchup are both certified can carry
    ``forecastOpportunity=true``.
    """
    if feature_version != FEATURE_VERSION:
        raise ValueError(f"unsupported feature version: {feature_version!r}")
    origin = replay.iso_timestamp(evidence["origin"])
    origin_dt = replay.parse_timestamp(origin)
    player_id = str(target.get("player") if target.get("player") is not None
                    else target.get("playerId"))
    game_id = str(target.get("game") if target.get("game") is not None
                  else target.get("gameId"))
    target_day = str(target.get("date") or target.get("targetDate"))[:10]
    if not player_id or player_id == "None" or not game_id or game_id == "None":
        raise ValueError("target game and player identity are required")
    _date(target_day)
    league = league if league is not None else DEFAULT_LEAGUE_ID
    season = season if season is not None else season_for_date(target_day)
    scoring_weights = dict(scoring_weights or evidence.get("scoring") or {})
    if scoring_version is None:
        scoring_version = (evidence.get("scoringVersion")
                           if evidence.get("scoringVersion") is not None
                           else (model_module.scoring_version(scoring_weights)
                                 if scoring_weights else None))
    if hmm_params is None:
        hmm_params = evidence.get("hmm")
    raw_rows = [dict(row) for row in (evidence.get("histories") or {}).get(player_id, []) or ()
                if str(row.get("date", ""))[:10] < target_day]
    raw_rows = [row for row in raw_rows if not (
        str(row.get("date", ""))[:10] == target_day and str(row.get("game")) == game_id)]
    observations = [_row_observations(row) for row in raw_rows]
    # Verified positive-minute played appearances only; DNPs, missing minutes
    # and non-played statuses never enter the played-game feature history.
    observations = [obs for obs in observations
                    if obs["counts"]["minutes"] is not None
                    and obs["counts"]["minutes"] > 0
                    and str(obs["raw"].get("status") or "played").casefold()
                    in {"played", "game", "final", "active"}]
    observations.sort(key=lambda item: (item["date"], item["game"]))
    team_ctx = _resolve_team_context(evidence, target, player_id, observations)
    origin_team = team_ctx["originTeam"]
    opponent_id = team_ctx["opponentId"]
    identity = team_ctx.get("identity") or {}
    membership_status = team_ctx.get("membershipStatus") or "unavailable"
    membership_verified = bool(team_ctx.get("membershipVerified"))
    schedule_authoritative = bool(team_ctx.get("scheduleAuthoritative"))
    matchup_confirmed = bool(team_ctx.get("teamConfirmed"))
    origin_identity_certified = bool(origin_team is not None and membership_verified)
    origin_matchup_certified = bool(
        origin_team is not None and opponent_id is not None
        and schedule_authoritative and matchup_confirmed)
    if origin_team is None:
        cohort = ("diagnostic_retrospective_ambiguous_identity"
                  if membership_status == "ambiguous"
                  else "diagnostic_retrospective_unknown_identity")
    elif membership_status == "ambiguous":
        cohort = "diagnostic_retrospective_ambiguous_identity"
    elif membership_status == "provisional":
        cohort = "diagnostic_retrospective_provisional_identity"
    elif origin_identity_certified and origin_matchup_certified:
        cohort = "origin_known_authoritative_matchup"
    elif origin_identity_certified and schedule_authoritative:
        cohort = "diagnostic_retrospective_matchup_unavailable"
    else:
        cohort = "diagnostic_retrospective_schedule_unavailable"
    origin_universe_source = (
        str(candidate_source) == "origin_known_player_game_universe")
    forecast_opportunity = bool(
        origin_universe_source and origin_identity_certified
        and origin_matchup_certified)
    diagnostic_retrospective = bool(
        not origin_identity_certified or not origin_matchup_certified)
    authoritative_cohort = bool(
        origin_identity_certified and origin_matchup_certified
        and not diagnostic_retrospective)
    target_day_date = _date(target_day)

    values = {name: None for name in FEATURE_COLUMNS}
    window_summaries = {}
    for window in WINDOWS:
        summary = _window_summary(observations[-window:])
        window_summaries[window] = summary
        for stat in STATS:
            values[f"hist_{stat}_mean_l{window}"] = summary[f"{stat}_mean"]
            values[f"hist_{stat}_std_l{window}"] = summary[f"{stat}_std"]
        for label in CONVERSION_COLUMNS:
            values[f"hist_{label}_l{window}"] = summary.get(label)
        for stat in RATE_STATS:
            values[f"hist_{stat}_rate36_l{window}"] = summary[f"{stat}_rate36"]
        values[f"hist_games_l{window}"] = float(summary["games"])
        values[f"hist_minutes_total_l{window}"] = summary["minutes_total"]
        values[f"hist_starts_l{window}"] = summary["starts"]
        values[f"hist_starts_rate_l{window}"] = summary["starts_rate"]
        for stat in ("fga2", "fga3", "fta"):
            values[f"hist_attempts_{stat}_l{window}"] = summary[f"attempts_{stat}"]
    ew = _ew_summary(observations)
    for stat in STATS:
        values[f"ew_{stat}_mean"] = ew[f"{stat}_mean"]
    for label in CONVERSION_COLUMNS:
        values[f"ew_{label}"] = ew.get(label)
    for stat in RATE_STATS:
        values[f"ew_{stat}_rate36"] = ew[f"{stat}_rate36"]
    values["ew_games"] = ew["games"] if observations else None
    values["ew_minutes"] = ew["minutes"] if observations else None
    values["ew_starts"] = ew["starts"]
    values["ew_starts_rate"] = ew["starts_rate"]
    for stat in ("fga2", "fga3", "fta"):
        values[f"ew_{stat}_total"] = ew[f"{stat}_total"] if observations else None
    for stat in TREND_STATS:
        for first, second in TREND_WINDOWS:
            a = window_summaries[first][f"{stat}_mean"]
            b = window_summaries[second][f"{stat}_mean"]
            values[f"trend_{stat}_l{first}_minus_l{second}"] = (
                a - b if a is not None and b is not None else None)
    for label in CONVERSION_COLUMNS:
        for first, second in TREND_WINDOWS:
            a = window_summaries[first].get(label)
            b = window_summaries[second].get(label)
            values[f"trend_{label}_l{first}_minus_l{second}"] = (
                a - b if a is not None and b is not None else None)
    n_history = len(observations)
    last_obs_date = observations[-1]["date"] if observations else None
    last_gap = ((target_day_date - _date(last_obs_date)).days if last_obs_date else None)
    team_change_count = 0
    for previous, current in zip(observations, observations[1:]):
        if previous["team"] and current["team"] and previous["team"] != current["team"]:
            team_change_count += 1
    values["history_played_count"] = float(n_history)
    values["history_played_count_log1p"] = math.log1p(n_history)
    values["history_sparse_lt3"] = 1.0 if n_history < 3 else 0.0
    values["history_sparse_lt8"] = 1.0 if n_history < 8 else 0.0
    values["history_sparse_lt20"] = 1.0 if n_history < 20 else 0.0
    values["history_zero"] = 1.0 if n_history == 0 else 0.0
    values["history_last_played_days_gap"] = float(last_gap) if last_gap is not None else None
    values["history_team_changed_count"] = float(team_change_count)

    # Role, team spell and HMM block.
    team_value = str(origin_team) if origin_team is not None else None
    current_team_obs = [obs for obs in observations if team_value and obs["team"] == team_value]
    prior_team_obs = ([obs for obs in observations if obs["team"] != team_value]
                      if team_value else [])
    current_summary = _window_summary(current_team_obs)
    prior_summary = _window_summary(prior_team_obs)
    values["current_team_games"] = float(len(current_team_obs)) if team_value else None
    values["current_team_starts"] = current_summary["starts"] if team_value else None
    values["current_team_start_rate"] = current_summary["starts_rate"] if team_value else None
    values["current_team_minutes_mean"] = current_summary["minutes_mean"] if team_value else None
    if team_value:
        values["current_team_games_last3"] = float(sum(1 for obs in observations[-3:]
                                                       if obs["team"] == team_value))
        values["current_team_games_last8"] = float(sum(1 for obs in observations[-8:]
                                                       if obs["team"] == team_value))
        starts_last8 = [obs["starter"] for obs in observations[-8:]
                        if obs["team"] == team_value and isinstance(obs["starter"], bool)]
        values["current_team_start_rate_last8"] = (
            _mean([1.0 if v else 0.0 for v in starts_last8]) if starts_last8 else None)
    values["prior_team_games"] = float(len(prior_team_obs))
    values["prior_team_starts"] = prior_summary["starts"]
    values["prior_team_start_rate"] = prior_summary["starts_rate"]
    values["prior_team_minutes_mean"] = prior_summary["minutes_mean"]
    values["prior_team_share_of_history"] = (
        float(len(prior_team_obs)) / n_history if n_history else None)
    values["has_prior_team_history"] = 1.0 if len(prior_team_obs) > 0 else 0.0
    spell = []
    if team_value:
        for obs in reversed(observations):
            if obs["team"] != team_value:
                break
            spell.append(obs)
        spell.reverse()
    values["team_spell_games"] = float(len(spell)) if team_value else None
    values["team_spell_days"] = ((target_day_date - _date(spell[0]["date"])).days
                                 if spell else None)
    recent_change = any(previous["team"] != current["team"]
                        for previous, current in zip(observations[-21:-1], observations[-20:])
                        if previous["team"] and current["team"])
    team_ctx["roleEventsForFeatures"] = _role_events_features(
        (evidence.get("roleEvents") or {}).get(player_id, []), origin_dt, target_day)
    values["team_changed_recent"] = 1.0 if (recent_change or team_ctx["roleEventsForFeatures"]
                                             ["role_event_trade_known_recent"] > 0) else 0.0
    values["team_change_count"] = float(team_change_count)
    for window, key in ((3, "recent_starts_rate_l3"), (8, "recent_starts_rate_l8"),
                        (20, "recent_starts_rate_l20")):
        values[key] = window_summaries[window]["starts_rate"]
    values["recent_start_known_games"] = float(sum(
        1 for obs in observations if isinstance(obs["starter"], bool)))
    role_events = team_ctx["roleEventsForFeatures"]
    for key, value in role_events.items():
        values[key] = value
    hmm_rows = [row for row in raw_rows
                if (_num(row.get("min")) or 0) > 0
                and str(row.get("status") or "played").casefold()
                in {"played", "game", "final", "active"}]
    hmm_info = _hmm_features(hmm_rows, player_id, evidence, origin, target_day, hmm_params)
    probabilities = hmm_info.get("stateProbabilities")
    if hmm_info["status"] == "available" and isinstance(probabilities, list) and len(probabilities) == 3:
        values["hmm_state_reduced"] = _num(probabilities[0])
        values["hmm_state_typical"] = _num(probabilities[1])
        values["hmm_state_expanded"] = _num(probabilities[2])
    values["hmm_expected_minutes"] = hmm_info.get("expectedMinutes")
    values["hmm_start_probability"] = hmm_info.get("startProbability")
    predictive = hmm_info.get("predictiveMinutes") or {}
    values["hmm_predictive_p10"] = _num(predictive.get("p10"))
    values["hmm_predictive_p50"] = _num(predictive.get("p50"))
    values["hmm_predictive_p90"] = _num(predictive.get("p90"))
    values["hmm_evidence_games"] = (_num(hmm_info.get("evidenceGames"))
                                    if hmm_info.get("evidenceGames") is not None else None)

    # Calendar, status and identity block.
    tipoff = team_ctx["scheduledTipoff"]
    lead_hours = None
    if tipoff:
        try:
            tipoff_dt = replay.parse_timestamp(tipoff)
            lead_hours = (tipoff_dt - origin_dt).total_seconds() / 3600.0
        except Exception:
            lead_hours = None
    values["forecast_lead_hours"] = lead_hours
    values["target_scheduled_tipoff_known"] = 1.0 if lead_hours is not None else 0.0
    values["rest_days_gap"] = float(last_gap) if last_gap is not None else None
    values["back_to_back"] = (1.0 if last_gap == 1 else 0.0) if last_gap is not None else None
    values["home_away"] = team_ctx["homeAway"]
    values["home_away_known"] = 1.0 if team_ctx["homeAway"] is not None else 0.0
    values["target_team_known"] = 1.0 if origin_team is not None else 0.0
    values["target_opponent_known"] = 1.0 if opponent_id is not None else 0.0
    # Origin-only confidence columns (renamed/versioned in pit-ml-features-2):
    # derived solely from origin-known roster/schedule agreement, never from
    # the target final team/opponent outcome.
    values["origin_schedule_matchup_confirmed"] = (
        1.0 if matchup_confirmed else 0.0)
    values["origin_team_membership_verified"] = (
        1.0 if membership_verified else 0.0)
    status_info = _injury_status(evidence, game_id, player_id)
    category = status_info["category"]
    values["status_reported"] = 1.0 if status_info["reported"] else 0.0
    values["target_scheduled_tipoff_known"] = 1.0 if lead_hours is not None else 0.0
    values["known_status_out"] = 1.0 if category == "out" else 0.0
    values["known_status_doubtful"] = 1.0 if category == "doubtful" else 0.0
    values["known_status_questionable"] = 1.0 if category == "questionable" else 0.0
    values["known_status_other"] = 1.0 if (status_info["reported"] and category not in
                                           {"out", "doubtful", "questionable"}) else 0.0
    values["status_override"] = 1.0 if status_info["override"] else 0.0

    # Matchup, quarter and closing block.
    context_values = _context_features(evidence, origin_team, opponent_id, target_day)
    for key, value in context_values.items():
        values[key] = value
    quarter = _quarter_features(observations)
    values["quarter_games_available"] = float(quarter["games"])
    values["quarter_q4_minutes_mean"] = quarter["q4_minutes_mean"]
    values["quarter_q4_minutes_share_mean"] = quarter["q4_share_mean"]
    values["quarter_q4_fga_per_min"] = quarter["q4_fga_per_min"]
    values["quarter_q4_counts_per_min"] = quarter["q4_counts_per_min"]
    values["quarter_ot_minutes_mean"] = quarter["ot_minutes_mean"]
    values["quarter_ot_game_rate"] = quarter["ot_game_rate"]
    values["quarter_available"] = quarter["available"]
    closing = _closing_features(raw_rows, observations, target_day)
    values["closing_games_available"] = float(closing["games"])
    values["closing_minutes_mean"] = closing["minutes_mean"]
    values["closing_usage_rate"] = closing["usage_rate"]
    values["closing_available"] = closing["available"]

    # Optional Part I blocks.
    advanced_detail = {"advancedStatus": "disabled", "opportunityStatus": "disabled"}
    advanced_values = {f"adv_{field}": None for field in ADVANCED_FIELDS}
    advanced_values.update({field: None for field in OPPORTUNITY_FIELDS})
    advanced_available = 0.0
    opportunity_available = 0.0
    if include_optional:
        advanced_values, advanced_available, opportunity_available, advanced_detail = \
            _advanced_block(db, origin, player_id, opponent_id)
    for key, value in advanced_values.items():
        values[key] = value
    values["advanced_available"] = advanced_available
    values["opportunity_available"] = opportunity_available

    feature_vector = []
    missingness = []
    missing_columns = []
    for column in FEATURE_COLUMNS:
        value = _num(values.get(column))
        if value is None:
            feature_vector.append(None)
            missingness.append(1)
            missing_columns.append(column)
        else:
            feature_vector.append(float(value))
            missingness.append(0)
    group_missing = {group: sum(1 for col in columns if col in missing_columns)
                     for group, columns in FEATURE_GROUPS.items()}
    missingness_flags = {
        "core_history_any_missing": bool(group_missing["core_history"] > 0),
        "role_context_any_missing": bool(group_missing["role_context"] > 0),
        "game_state_any_missing": bool(group_missing["game_state"] > 0),
        "matchup_quarter_any_missing": bool(group_missing["matchup_quarter"] > 0),
        "advanced_opportunity_any_missing": bool(group_missing["advanced_opportunity"] > 0),
        "zero_history": bool(n_history == 0),
        "sparse_history_lt3": bool(n_history < 3),
        "sparse_history_lt8": bool(n_history < 8),
        "sparse_history_lt20": bool(n_history < 20),
        "hmm_missing": bool(hmm_info["status"] != "available"),
        "context_missing": bool(context_values.get("context_available") != 1.0),
        "quarter_missing": bool(quarter["available"] != 1.0),
        "closing_missing": bool(closing["available"] != 1.0),
        "advanced_missing": bool(advanced_available != 1.0),
        "opportunity_missing": bool(opportunity_available != 1.0),
        "status_unknown": bool(not status_info["reported"]),
        "home_away_missing": bool(team_ctx["homeAway"] is None),
        "scheduled_tipoff_missing": bool(lead_hours is None),
        "rest_gap_missing": bool(last_gap is None),
        "team_unknown": bool(origin_team is None),
        "opponent_unknown": bool(opponent_id is None),
        "team_membership_provisional": bool(membership_status == "provisional"),
        "team_membership_ambiguous": bool(membership_status == "ambiguous"),
        "team_membership_verified": membership_verified,
        "schedule_authoritative": schedule_authoritative,
        "schedule_non_authoritative": bool(not schedule_authoritative),
        "matchup_confirmed": matchup_confirmed,
        "origin_identity_certified": origin_identity_certified,
        "origin_matchup_certified": origin_matchup_certified,
        "diagnostic_retrospective": diagnostic_retrospective,
        "origin_known_authoritative_matchup": bool(authoritative_cohort),
    }
    reasons = []
    if n_history == 0:
        reasons.append("zero_history")
    elif n_history < 3:
        reasons.append("sparse_history_lt3")
    for reason in team_ctx["identityReasons"]:
        if reason not in reasons:
            reasons.append(reason)
    if opponent_id is None:
        reasons.append("opponent_missing")
    if lead_hours is None:
        reasons.append("scheduled_tipoff_unknown")
    coverage_status = "fallback" if reasons else "usable"
    coverage = {
        "status": coverage_status,
        "reasons": reasons,
        "usableForPlayedModeling": n_history > 0,
        "cohort": cohort,
        "diagnosticRetrospective": diagnostic_retrospective,
        "originIdentityCertified": origin_identity_certified,
        "originMatchupCertified": origin_matchup_certified,
        "originScheduleAuthoritative": schedule_authoritative,
        "originKnownPlayerUniverse": bool(origin_identity_certified),
        "originKnownGameUniverse": bool(origin_matchup_certified),
        "forecastDisposition": (
            "diagnostic_retrospective_non_authoritative"
            if diagnostic_retrospective else "origin_certified_matchup"),
        "statusOverride": bool(status_info["override"]),
        "forecastBasisOnOverride": ("official_status_zero"
                                    if status_info["override"] else None),
        "historyGames": n_history,
        "missingFeatureCount": len(missing_columns),
        "missingColumns": missing_columns,
        "missingnessFlags": dict(missingness_flags),
        "blockCoverage": {
            "core_history": "available" if n_history > 0 else "missing_zero_history",
            "role_context": "available" if n_history > 0 else "missing_zero_history",
            "game_state": "available" if (lead_hours is not None
                                          and team_ctx["homeAway"] is not None
                                          and opponent_id is not None)
                          else "partial_or_missing",
            "matchup_quarter": ("available" if context_values.get("context_available") == 1.0
                                else "fallback_missing"),
            "quarter_closing": ("available" if quarter["available"] == 1.0
                                else "unavailable_no_historical_quarter_features"),
            "advanced_opportunity": ("available" if (advanced_available or opportunity_available)
                                     else "unavailable_at_origin"),
        },
        "injuryStatus": status_info,
        "schedule": {
            "source": team_ctx["scheduleSource"],
            "strictPointInTime": bool(team_ctx["scheduleAuthoritative"]),
            "authoritative": bool(team_ctx["scheduleAuthoritative"]),
            "reason": team_ctx["scheduleReason"],
            "knownFrom": team_ctx["identity"].get("scheduleKnownFrom"),
            "scheduledTipoff": tipoff,
            "homeAwaySource": team_ctx["homeAwaySource"],
        },
        "teamResolution": {
            "identityVersion": replay.ORIGIN_IDENTITY_VERSION,
            "originTeam": origin_team,
            "originTeamAbbr": team_ctx["originTeamAbbr"],
            "teamSource": team_ctx["teamSource"],
            "teamBasis": team_ctx["teamBasis"],
            "membershipStatus": team_ctx["membershipStatus"],
            "membershipVerified": bool(team_ctx["membershipVerified"]),
            "teamAvailability": team_ctx["identity"].get("teamAvailability"),
            "matchupStatus": team_ctx["identity"].get("matchupStatus"),
            "provisional": list(team_ctx["identity"].get("provisional") or []),
            # Origin-only agreement between origin membership and an
            # authoritative origin schedule.  Retained for the existing
            # coverage contract; never an outcome-agreement flag.
            "confirmed": bool(team_ctx["teamConfirmed"]),
            "originScheduleConfirmed": bool(team_ctx["teamConfirmed"]),
            "teamConfirmedBySchedule": bool(team_ctx["teamConfirmed"]),
            "rosterTeamAtOrigin": team_ctx["identity"].get("rosterTeamAtOrigin"),
            "opponentId": opponent_id,
            "opponentAbbr": team_ctx["identity"].get("opponentAbbr"),
            "opponentSource": team_ctx["opponentSource"],
            "homeAway": team_ctx["homeAway"],
            "homeAwaySource": team_ctx["homeAwaySource"],
            "scheduledTipoff": tipoff,
            "scheduleSource": team_ctx["scheduleSource"],
            "scheduleAuthoritative": bool(team_ctx["scheduleAuthoritative"]),
            "scheduleReason": team_ctx["scheduleReason"],
            "scheduleKnownFrom": team_ctx["identity"].get("scheduleKnownFrom"),
            "scheduleRevisionId": team_ctx["identity"].get("scheduleRevisionId"),
            "reasons": list(team_ctx["identityReasons"]),
        },
        "caseUniverse": {
            "version": CASE_UNIVERSE_VERSION,
            "targetIdentificationSource": str(candidate_source),
            "retrospectiveMatchedCohort": bool(not origin_universe_source),
            "forecastOpportunity": forecast_opportunity,
            "cohort": cohort,
            "diagnosticRetrospective": diagnostic_retrospective,
            "originIdentityCertified": origin_identity_certified,
            "originMatchupCertified": origin_matchup_certified,
            "originKnownPlayerUniverse": bool(origin_identity_certified),
            "originKnownGameUniverse": bool(origin_matchup_certified),
            "authoritativeTeamClaimEligible": bool(
                authoritative_cohort and origin_universe_source),
            "authoritativeMatchupClaimEligible": bool(
                authoritative_cohort and origin_universe_source),
            "authoritativeActivationEligible": bool(
                forecast_opportunity and authoritative_cohort),
        },
        "roleEvents": role_events,
        "advanced": advanced_detail,
        "approximations": list(dict.fromkeys(
            list(evidence.get("approximations") or [])
            + (["SCHEDULE_AFTER_ORIGIN_APPROXIMATION"] if team_ctx["scheduleSource"]
               and not team_ctx["scheduleAuthoritative"]
               else [])
            + (["HMM_PREFIX_FIT_LABEL"] if hmm_fit else []))),
        "unavailable": list(evidence.get("unavailable") or []),
    }
    source_versions = {
        "featureVersion": FEATURE_VERSION,
        "featureContractVersion": FEATURE_CONTRACT_VERSION,
        "caseUniverseVersion": CASE_UNIVERSE_VERSION,
        "originVersion": evidence.get("builderVersion") or replay.ORIGIN_VERSION,
        "modelVersion": evidence.get("modelVersion") or model_module.VERSION,
        "formVersion": form_model.FORM_VERSION,
        "hmmVersion": hmm_info.get("hmmVersion") or form_model.HMM_VERSION,
        "cohortVersion": form_model.COHORT_VERSION,
        "scoringVersion": scoring_version,
        "scoringSource": (evidence.get("scoringProvenance") or {}).get("source"),
        "scheduleSource": team_ctx["scheduleSource"],
        "originIdentityVersion": replay.ORIGIN_IDENTITY_VERSION,
        "hmmFitThrough": hmm_info.get("fitThrough"),
        "hmmFit": hmm_fit,
    }
    lead_name = lead_bucket(lead_hours)
    start_signal = (values["hmm_start_probability"]
                    if values["hmm_start_probability"] is not None
                    else (window_summaries[8]["starts_rate"]))
    if n_history == 0:
        role_bucket = "unknown_zero_history"
    elif start_signal is not None and start_signal >= .5:
        role_bucket = "starter"
    elif start_signal is not None:
        role_bucket = "bench"
    else:
        role_bucket = "role_unknown"
    if n_history == 0:
        history_bucket = "zero"
    elif n_history < 5:
        history_bucket = "sparse_1_4"
    elif n_history < 20:
        history_bucket = "developing_5_19"
    else:
        history_bucket = "established_20_plus"
    if last_gap is None:
        rest_bucket = "unknown_rest"
    elif last_gap == 1:
        rest_bucket = "back_to_back"
    elif last_gap <= 3:
        rest_bucket = "short_rest_2_3"
    else:
        rest_bucket = "normal_rest_4_plus"
    if (role_events.get("role_event_trade_known_recent", 0.0) > 0
            or team_ctx.get("teamSource") == "origin_trade_event"):
        trade_bucket = "known_trade_recent"
    elif values["team_changed_recent"] == 1.0:
        trade_bucket = "team_change_recent"
    else:
        trade_bucket = "no_known_recent_trade"
    if n_history == 0:
        rookie_bucket = "zero_history_rookie"
    elif n_history < 5:
        rookie_bucket = "rookie_1_4_games"
    else:
        rookie_bucket = "experienced_5_plus_games"
    strata = {
        "roleBucket": role_bucket,
        "historyBucket": history_bucket,
        "leadBucket": lead_name or "unknown_lead",
        "rookieBucket": rookie_bucket,
        "restBucket": rest_bucket,
        "tradeBucket": trade_bucket,
        "identityBucket": cohort,
    }
    case_universe = {
        "version": CASE_UNIVERSE_VERSION,
        "targetIdentificationSource": str(candidate_source),
        "retrospectiveMatchedCohort": bool(not origin_universe_source),
        "forecastOpportunity": forecast_opportunity,
        "cohort": cohort,
        "diagnosticRetrospective": diagnostic_retrospective,
        "originIdentityCertified": origin_identity_certified,
        "originMatchupCertified": origin_matchup_certified,
        "originKnownPlayerUniverse": bool(origin_identity_certified),
        "originKnownGameUniverse": bool(origin_matchup_certified),
        "authoritativeTeamClaimEligible": bool(
            authoritative_cohort and origin_universe_source),
        "authoritativeMatchupClaimEligible": bool(
            authoritative_cohort and origin_universe_source),
        "authoritativeActivationEligible": bool(
            forecast_opportunity and authoritative_cohort),
    }
    origin_universe_payload = None
    if isinstance(origin_universe, dict):
        origin_universe_payload = {
            "version": origin_universe.get("version") or ORIGIN_UNIVERSE_VERSION,
            "origin": origin,
            "targetDate": target_day,
            "gameId": game_id,
            "playerId": player_id,
            "team": origin_team,
            "teamAbbr": team_ctx["originTeamAbbr"],
            "opponent": opponent_id,
            "homeAway": team_ctx["homeAway"],
            "teamSource": team_ctx["teamSource"],
            "teamBasis": team_ctx["teamBasis"],
            "membershipStatus": membership_status,
            "membershipVerified": membership_verified,
            "rosterTeamAtOrigin": identity.get("rosterTeamAtOrigin"),
            "rosterSnapshotIssuedAt": origin_universe.get(
                "rosterSnapshotIssuedAt")
                or identity.get("rosterSnapshotIssuedAt"),
            "scheduleSource": origin_universe.get("scheduleSource")
                or team_ctx["scheduleSource"],
            "scheduleRevisionId": (origin_universe.get("scheduleRevisionId")
                                   or identity.get("scheduleRevisionId")),
            "scheduleKnownFrom": (origin_universe.get("scheduleKnownFrom")
                                  or identity.get("scheduleKnownFrom")),
            "scheduleStatus": (origin_universe.get("scheduleStatus")
                               or ("authoritative"
                                   if schedule_authoritative
                                   else "non_authoritative")),
            "scheduleReasons": list(origin_universe.get("scheduleReasons") or ()),
            "scheduledTipoff": tipoff,
            "universeVersion": (origin_universe.get("universeVersion")
                                or ORIGIN_UNIVERSE_VERSION),
            "universeRevision": origin_universe.get("universeRevision"),
            "universeRevisionId": origin_universe.get("universeRevisionId"),
            "universeStatus": (origin_universe.get("universeStatus")
                               or ("authoritative" if forecast_opportunity
                                   else "diagnostic")),
            "universeClassification": (origin_universe.get(
                "universeClassification")
                or ("origin_known_verified_identity" if forecast_opportunity
                    else "diagnostic_non_authoritative")),
            "universeSource": origin_universe.get("universeSource"),
            "universeReasons": list(origin_universe.get("universeReasons") or ()),
            "targetIdentificationSource": str(candidate_source),
            "forecastOpportunity": forecast_opportunity,
            "authoritativeActivationEligible": bool(
                forecast_opportunity and authoritative_cohort),
        }
        universe_case_fields = {
            "universeVersion": origin_universe_payload["universeVersion"],
            "universeRevision": origin_universe_payload["universeRevision"],
            "universeRevisionId": origin_universe_payload["universeRevisionId"],
            "universeStatus": origin_universe_payload["universeStatus"],
            "universeClassification": origin_universe_payload[
                "universeClassification"],
            "universeSource": origin_universe_payload["universeSource"],
            "universeReasons": list(origin_universe_payload["universeReasons"]),
            "scheduleStatus": origin_universe_payload["scheduleStatus"],
            "scheduleRevisionId": origin_universe_payload["scheduleRevisionId"],
            "scheduleSource": origin_universe_payload["scheduleSource"],
            "scheduleKnownFrom": origin_universe_payload["scheduleKnownFrom"],
            "scheduleReasons": list(origin_universe_payload["scheduleReasons"]),
            "rosterSnapshotIssuedAt": origin_universe_payload[
                "rosterSnapshotIssuedAt"],
        }
        case_universe.update(universe_case_fields)
        coverage["caseUniverse"].update(universe_case_fields)
    input_provenance = None
    point_in_time = None
    if revision_aware:
        input_provenance = build_case_input_provenance(
            evidence, player_id=player_id, game_id=game_id,
            target_date=target_day, origin=origin, history_rows=raw_rows,
            team_ctx=team_ctx, opponent_id=opponent_id, hmm_fit=hmm_fit,
            hmm_params=hmm_params, hmm_info=hmm_info,
            advanced_detail=advanced_detail, include_optional=include_optional,
            eligible_history_count=n_history, features=feature_vector,
            missingness=missingness, missingness_flags=missingness_flags,
            case_universe=case_universe, coverage=coverage,
            scoring_version=scoring_version)
        provisional_case = {
            "origin": origin, "targetDate": target_day,
            "gameId": game_id, "playerId": player_id,
            "features": feature_vector, "missingness": missingness,
            "missingnessFlags": missingness_flags,
            "featureColumns": list(FEATURE_COLUMNS),
            "featureColumnsSha256": feature_columns_sha256(),
            "featureVectorLength": len(FEATURE_COLUMNS),
            "caseUniverse": case_universe, "coverage": coverage,
            "scoringVersion": scoring_version,
        }
        point_in_time = validate_case_input_provenance(
            input_provenance, origin=origin,
            require_authoritative=require_authoritative_inputs,
            allow_diagnostic=allow_diagnostic_inputs,
            raise_on_leakage=strict_point_in_time,
            raise_on_non_authoritative=False,
            expected_identity={"playerId": player_id, "gameId": game_id,
                               "targetDate": target_day},
            require_identity=True, case=provisional_case)
    case = {
        "recordType": "preGameCase",
        "caseContractVersion": CONTRACT_VERSION,
        "caseUniverseVersion": CASE_UNIVERSE_VERSION,
        "caseId": replay.case_id(origin, target_day, player_id, game_id),
        "caseKey": {"gameId": game_id, "playerId": player_id, "origin": origin,
                    "targetDate": target_day, "scoringVersion": scoring_version},
        "outcomeId": outcome_id(target_day, game_id, player_id),
        "league": league,
        "season": season,
        "scoringVersion": scoring_version,
        "scoringWeights": scoring_weights,
        "featureVersion": FEATURE_VERSION,
        "featureContractVersion": FEATURE_CONTRACT_VERSION,
        "origin": origin,
        "informationCutoff": origin,
        "knownDateBound": evidence.get("knownDateBound"),
        "targetDate": target_day,
        "forecastLeadHours": lead_hours,
        "leadBucket": lead_name,
        "gameId": game_id,
        "playerId": player_id,
        "team": origin_team,
        "teamAbbr": team_ctx["originTeamAbbr"],
        "opponent": opponent_id,
        "homeAway": team_ctx["homeAway"],
        "targetScheduledTipoff": tipoff,
        "knownStatus": status_info,
        "features": feature_vector,
        "featureColumnsVersion": FEATURE_VERSION,
        "featureColumnsSha256": replay.canonical_sha256(list(FEATURE_COLUMNS)),
        "featureVectorLength": len(FEATURE_COLUMNS),
        "missingness": missingness,
        "missingnessFlags": missingness_flags,
        "missingFeatureCount": len(missing_columns),
        "coverage": coverage,
        "caseUniverse": case_universe,
        "strata": strata,
        "seed": case_seed(origin, target_day, game_id, player_id,
                          scoring_version or "", feature_version),
        "sourceVersions": source_versions,
        "approximations": coverage["approximations"],
        "unavailable": coverage["unavailable"],
    }
    if origin_universe_payload is not None:
        case["originUniverse"] = origin_universe_payload
    if revision_aware:
        case["revisionAware"] = True
        case["revisionContractVersion"] = REVISION_CONTRACT_VERSION
        case["datasetContractVersion"] = CORRECTED_DATASET_VERSION
        case["correctedFeatureContractVersion"] = CORRECTED_FEATURE_CONTRACT_VERSION
        case["inputProvenance"] = input_provenance
        case["pointInTime"] = point_in_time
    return case


def target_rows_from_outcomes_rows(rows):
    """Group final grading rows by target date for retrospective case framing."""
    grouped = defaultdict(list)
    for row in rows:
        day = str(row.get("date", ""))[:10]
        if day:
            grouped[day].append(row)
    for items in grouped.values():
        items.sort(key=lambda item: (str(item.get("game", "")), str(item.get("player", ""))))
    return dict(grouped)


class FeatureDatasetBuilder:
    """Origin-aware dataset builder using Part I evidence slices.

    Full-dataset HMM policy: one pooled HMM is fit per origin calendar month on
    rows strictly earlier than that month's first day (``calendarMonthPrefixFit``).
    This is honest (never uses origin-or-later data), bounded in compute, and
    labelled on every case.  A single case build may instead receive explicit
    ``hmm_params`` fit at a caller-chosen earlier cutoff.
    """

    def __init__(self, db=None, *, index=None, league=None, season=None,
                 roster=None,
                 scoring_weights="origin_snapshot", scoring_provenance=None,
                 scoring_version=None, include_optional=True,
                 policy="strict", cache_evidence=True,
                 fallback_weights=None, fallback_scoring_provenance=None,
                 revision_aware=False, require_authoritative_inputs=False,
                 allow_diagnostic_inputs=True, outcome_revision_store=None,
                 exclude_ineligible_cases=True, allow_input_leakage=False):
        self.db = db
        self.index = index if index is not None else replay.EvidenceIndex(db)
        self.revision_aware = bool(revision_aware)
        self.require_authoritative_inputs = bool(require_authoritative_inputs)
        self.allow_diagnostic_inputs = bool(allow_diagnostic_inputs)
        self.outcome_revision_store = outcome_revision_store
        self.exclude_ineligible_cases = bool(exclude_ineligible_cases)
        self.allow_input_leakage = bool(allow_input_leakage)
        self.corrected_metadata = {}
        self.league = league
        self.season = season
        self.roster = roster
        # ``None`` or ``"origin_snapshot"`` resolve scoring weights from the
        # latest snapshot known at each origin.  Explicit weights are frozen
        # for the whole dataset with an explicit provenance label.
        self.resolve_origin_scoring = (scoring_weights is None
                                       or scoring_weights == "origin_snapshot")
        self.scoring_weights = ({} if self.resolve_origin_scoring
                                else dict(scoring_weights or {}))
        self.scoring_provenance = scoring_provenance
        self.fallback_weights = (dict(fallback_weights) if fallback_weights
                                 else (None if self.resolve_origin_scoring
                                       else dict(replay.PRELIMINARY_WEIGHTS)))
        self.fallback_scoring_provenance = (
            fallback_scoring_provenance or "preliminary_weights_fallback")
        self.scoring_version = (scoring_version or
                                (model_module.scoring_version(self.scoring_weights)
                                 if self.scoring_weights else None))
        self.include_optional = include_optional
        self.policy = policy
        self.cache_evidence = cache_evidence
        self._evidence_cache = {}
        self._hmm_cache = {}
        self._summaries = Counter()

    def evidence_for_origin(self, origin, target_date=None):
        origin_iso = replay.iso_timestamp(origin)
        origin_day = origin_iso[:10]
        # Evidence slices use the origin day as target date so the strict
        # noon-UTC date bound depends only on the origin.  The future target
        # date is supplied to build_pregame_case separately.
        key = (
            origin_iso, self.policy, origin_day, self.league, self.season,
            self.roster, bool(self.resolve_origin_scoring),
            replay._scope_digest(self.scoring_weights or {}),
            self.scoring_provenance, self.fallback_scoring_provenance,
            getattr(self.index, "revision_token", None),
        )
        if self.cache_evidence and key in self._evidence_cache:
            return self._evidence_cache[key]
        evidence = self.index.evidence(
            origin_iso, target_date=origin_day, policy=self.policy,
            scoring_weights=(None if self.resolve_origin_scoring
                             else self.scoring_weights),
            scoring_provenance=self.scoring_provenance,
            include_team=True, include_role_events=True, include_injuries=True,
            include_opportunity=True, include_schedule=True,
            league=self.league, season=self.season, roster=self.roster,
            fallback_weights=self.fallback_weights,
            fallback_scoring_provenance=self.fallback_scoring_provenance)
        if self.cache_evidence:
            # Keep the cache bounded: origin order reuses evidence across nearby
            # target dates, so a small recent window preserves reuse without
            # retaining every evidence slice of a full-season export in RAM.
            if not hasattr(self, "_evidence_cache_limit"):
                self._evidence_cache_limit = 48
            if len(self._evidence_cache) >= self._evidence_cache_limit:
                self._evidence_cache.pop(next(iter(self._evidence_cache)))
            self._evidence_cache[key] = evidence
        return evidence

    def hmm_for_month(self, origin):
        origin_dt = replay.parse_timestamp(replay.iso_timestamp(origin))
        month_start = origin_dt.date().replace(day=1).isoformat()
        if month_start in self._hmm_cache:
            return self._hmm_cache[month_start]
        prefix_origin = month_start + "T12:00:00+00:00"
        prefix_evidence = self.evidence_for_origin(prefix_origin, target_date=month_start)
        params = None
        status = "fit_unavailable_insufficient_prefix_history"
        try:
            params = form_model.fit_hmm(
                prefix_evidence.get("histories") or {}, _date(month_start),
                pace_by_game=prefix_evidence.get("paceByGame") or {})
            status = "calendarMonthPrefixFit"
        except Exception:
            params = None
        prefix_rows = [row for rows in (prefix_evidence.get("histories") or {}).values()
                       for row in rows]
        availability = _availability_summary_for_rows(prefix_rows)
        record = {
            "params": params, "status": status,
            "fitCutoff": month_start, "blockStart": month_start,
            "fitInformationCutoff": prefix_origin,
            "maxInputAvailability": availability["maxInputAvailability"],
            "inputEvidenceQuality": availability["evidenceQuality"],
            "inputAuthoritative": availability["authoritative"],
            "diagnosticOnly": availability["diagnosticOnly"],
            "inputApproximationLabels": availability["approximationLabels"],
            "inputRevisionDigest": availability["revisionDigest"],
            "inputRowCount": availability["rowCount"],
            "inputMissingTimestampCount": availability["missingTimestampCount"],
            "mode": "calendarMonthPrefixFit", "strictlyEarlier": True,
        }
        self._hmm_cache[month_start] = record
        return record

    def hmm_for_origin_strict(self, origin):
        """Return an HMM prefix fit whose information cutoff is strictly < origin."""
        origin_dt = replay.parse_timestamp(replay.iso_timestamp(origin))
        month_first = origin_dt.date().replace(day=1)
        prefix_origin = month_first.isoformat() + "T12:00:00+00:00"
        if replay.parse_timestamp(prefix_origin) < origin_dt:
            return self.hmm_for_month(origin)
        previous_month = (month_first - timedelta(days=1)).replace(day=1).isoformat()
        return self.hmm_for_month(previous_month)

    def _revision_store(self):
        if self.outcome_revision_store is None:
            if self.index is not None and hasattr(self.index, "appearance_records"):
                self.outcome_revision_store = OutcomeRevisionStore(self.index)
            else:
                self.outcome_revision_store = OutcomeRevisionStore(self.db)
        return self.outcome_revision_store

    def build_case(self, *, origin, target, target_date=None, hmm_params=None,
                   hmm_fit=None, evidence=None, revision_aware=None):
        origin_iso = replay.iso_timestamp(origin)
        use_revision_aware = (self.revision_aware if revision_aware is None
                              else bool(revision_aware))
        if evidence is None:
            evidence = self.evidence_for_origin(origin_iso, target_date=target_date)
        if hmm_params is None and hmm_fit is None:
            hmm_record = (self.hmm_for_origin_strict(origin_iso)
                          if use_revision_aware else self.hmm_for_month(origin_iso))
            hmm_params = hmm_record.get("params")
            hmm_fit = {key: value for key, value in hmm_record.items() if key != "params"}
        case_weights = evidence.get("scoring") if self.resolve_origin_scoring else self.scoring_weights
        case_version = evidence.get("scoringVersion") if self.resolve_origin_scoring else self.scoring_version
        return build_pregame_case(
            evidence, target, league=self.league, season=self.season,
            scoring_version=case_version, scoring_weights=case_weights,
            hmm_params=hmm_params, hmm_fit=hmm_fit,
            db=self.db, include_optional=self.include_optional,
            revision_aware=use_revision_aware,
            require_authoritative_inputs=self.require_authoritative_inputs,
            allow_diagnostic_inputs=self.allow_diagnostic_inputs)

    def build_origin_universe_cases(self, *, origin, target_date,
                                    hmm_params=None, hmm_fit=None,
                                    evidence=None):
        """Build cases from origin roster/team-spell universe + schedule only.

        Historical final outcomes are not an input here.  When the origin
        roster snapshot or authoritative schedule is unavailable the result is
        empty rather than a fabricated forecast opportunity.
        """
        origin_iso = replay.iso_timestamp(origin)
        if evidence is None:
            evidence = self.evidence_for_origin(
                origin_iso, target_date=str(target_date)[:10])
        enumeration = enumerate_origin_universe(
            evidence, target_date=target_date)
        opportunities = enumeration.get("opportunities") or []
        if hmm_params is None and hmm_fit is None:
            hmm_record = (self.hmm_for_origin_strict(origin_iso)
                          if self.revision_aware
                          else self.hmm_for_month(origin_iso))
            hmm_params = hmm_record.get("params")
            hmm_fit = {key: value for key, value in hmm_record.items()
                       if key != "params"}
        case_weights = (evidence.get("scoring") if self.resolve_origin_scoring
                        else self.scoring_weights)
        case_version = (evidence.get("scoringVersion")
                        if self.resolve_origin_scoring else self.scoring_version)
        cases = []
        for opportunity in opportunities:
            target = {"player": opportunity["player"],
                      "game": opportunity["game"],
                      "date": opportunity["date"]}
            universe_meta = {
                **opportunity,
                "scheduleReasons": list(
                    (enumeration.get("schedule") or {}).get("approximations") or ()),
                "version": ORIGIN_UNIVERSE_VERSION,
            }
            case = build_pregame_case(
                evidence, target, league=self.league, season=self.season,
                scoring_version=case_version, scoring_weights=case_weights,
                hmm_params=hmm_params, hmm_fit=hmm_fit, db=self.db,
                include_optional=self.include_optional,
                candidate_source="origin_known_player_game_universe",
                revision_aware=self.revision_aware,
                require_authoritative_inputs=self.require_authoritative_inputs,
                allow_diagnostic_inputs=self.allow_diagnostic_inputs,
                origin_universe=universe_meta)
            if self.revision_aware:
                point_in_time = case.get("pointInTime") or {}
                if point_in_time.get("leakage") and not self.allow_input_leakage:
                    continue
                if not point_in_time.get("eligible", True) \
                        and self.exclude_ineligible_cases:
                    continue
            validate_feature_case(case)
            case["outcomeWeight"] = 1.0
            case["caseWeight"] = 1.0
            case["split"] = split_for_date(case["targetDate"])
            cases.append(case)
            self._summaries["originUniverseCases"] += 1
            self._summaries["cases"] += 1
            if case["coverage"]["status"] == "fallback":
                self._summaries["fallbackCases"] += 1
            if case["coverage"]["statusOverride"]:
                self._summaries["statusOverrideCases"] += 1
            universe = case.get("caseUniverse") or {}
            cohort = universe.get("cohort") or "unknown"
            self._summaries[f"cohort:{cohort}"] += 1
            if universe.get("diagnosticRetrospective"):
                self._summaries["diagnosticRetrospectiveCases"] += 1
            if universe.get("originIdentityCertified"):
                self._summaries["originIdentityCertifiedCases"] += 1
            if universe.get("originMatchupCertified"):
                self._summaries["originMatchupCertifiedCases"] += 1
            if universe.get("forecastOpportunity"):
                self._summaries["forecastOpportunityCases"] += 1
        return cases

    def build_origin_universe_dataset(self, *, start, end,
                                      origins_per_outcome=None,
                                      lead_offsets_days=ORIGIN_LEAD_OFFSETS_DAYS,
                                      progress=None):
        """Enumerate pregame cases across a target-date window without outcomes.

        Target dates are enumerated from the requested window, origins from the
        configured lead offsets, and scheduled player opportunities exclusively
        from origin-known schedule revisions and roster/team-spell identity.
        Eventual outcome rows are never read here; callers join outcomes only
        after this returns.
        """
        if not start or not end:
            raise ValueError(
                "origin-universe build requires explicit start and end dates")
        start_day = _date(start)
        end_day = _date(end)
        if end_day < start_day:
            raise ValueError("start date is after end date")
        offsets = tuple(lead_offsets_days if origins_per_outcome is None
                        else lead_offsets_days[:int(origins_per_outcome)])
        cases = []
        excluded_cases = Counter()
        records = []
        evidence_aliases = {}
        status_counts = Counter()
        reason_counts = Counter()
        opportunity_counts = Counter()
        day = start_day
        target_days = []
        while day <= end_day:
            target_days.append(day)
            day = day + timedelta(days=1)
        for target_day in target_days:
            target_text = target_day.isoformat()
            for offset in offsets:
                origin_day = target_day - timedelta(days=int(offset))
                origin_iso = origin_day.isoformat() + "T12:00:00+00:00"
                origin_dt = replay.parse_timestamp(origin_iso)
                schedule_info = None
                try:
                    schedule_info = self.index.schedule_at(
                        origin_iso, league=self.league, season=self.season)
                except Exception:
                    schedule_info = None
                schedule_authoritative = False
                if isinstance(schedule_info, dict):
                    tentative = replay.resolve_origin_schedule(
                        {"origin": origin_iso, "schedule": schedule_info})
                    schedule_authoritative = bool(
                        tentative.get("authoritative"))
                snapshot_selection = self.index.select_snapshot_at(
                    origin_iso, league=self.league, season=self.season,
                    roster=self.roster, purpose="origin_universe",
                    require_scoring=False)
                eligible_snapshot = (snapshot_selection["snapshot"]
                                     if snapshot_selection.get("available")
                                     else None)
                snapshot_provenance = (
                    snapshot_selection.get("provenance") or {})
                schedule_games = (schedule_info.get("games")
                                  if isinstance(schedule_info, dict) else [])
                has_target_games = any(
                    isinstance(game, dict)
                    and _schedule_game_day(game) == target_text
                    for game in (schedule_games or ()))
                # Avoid materializing full appearance history slices when no
                # scheduled target opportunity can exist (missing/non-
                # authoritative schedule, missing origin roster snapshot, or
                # no game scheduled on the target date).
                if not schedule_authoritative or eligible_snapshot is None \
                        or not has_target_games:
                    people_at_origin = {}
                    if eligible_snapshot is not None:
                        people_at_origin = dict(
                            (eligible_snapshot.get("body") or {}).get("people")
                            or {})
                    schedule_source = {
                        "status": ("available"
                                   if isinstance(schedule_info, dict)
                                   and schedule_info.get("available")
                                   else "unavailable"),
                        "source": (schedule_info or {}).get("source"),
                        "knownFrom": (schedule_info or {}).get("knownFrom"),
                        "revisionId": (schedule_info or {}).get("revisionId"),
                        "boundaryRevisionId": (schedule_info or {}).get(
                            "boundaryRevisionId"),
                        "strictPointInTime": bool(
                            (schedule_info or {}).get("strictProspective")),
                        "reason": (schedule_info or {}).get("reason"),
                        "approximations": list(
                            (schedule_info or {}).get("approximations") or []),
                    }
                    evidence = {
                        "origin": origin_iso,
                        "informationCutoff": origin_iso,
                        "schedule": (schedule_info
                                     if isinstance(schedule_info, dict) else None),
                        "sources": {
                            "schedule": schedule_source,
                            "identity": ({
                                "source": "origin_snapshot",
                                "snapshotIssuedAt": eligible_snapshot.get(
                                    "issued"),
                                "knownAtOrigin": True,
                                "peopleCount": len(people_at_origin),
                                "strictPointInTime": True,
                                "status": "available",
                                "leagueId": snapshot_provenance.get("leagueId"),
                                "season": snapshot_provenance.get("season"),
                                "seasonBasis": snapshot_provenance.get(
                                    "seasonBasis"),
                                "seasonInferred": bool(
                                    snapshot_provenance.get("seasonInferred")),
                                "seasonProvisional": bool(
                                    snapshot_provenance.get("seasonProvisional")),
                                "snapshotRosterId": snapshot_provenance.get(
                                    "snapshotRosterId"),
                                "snapshotDigest": snapshot_provenance.get(
                                    "snapshotDigest"),
                                "snapshotRevision": snapshot_provenance.get(
                                    "snapshotRevision"),
                                "requestedLeague": snapshot_provenance.get(
                                    "requestedLeague"),
                                "requestedSeason": snapshot_provenance.get(
                                    "requestedSeason"),
                                "requestedRoster": snapshot_provenance.get(
                                    "requestedRoster"),
                                "rosterMatch": snapshot_provenance.get(
                                    "rosterMatch"),
                                "approximationLabels": list(
                                    snapshot_provenance.get(
                                        "approximationLabels") or []),
                            } if eligible_snapshot is not None else {
                                "source": "unavailable",
                                "snapshotIssuedAt": None,
                                "knownAtOrigin": False,
                                "peopleCount": 0,
                                "strictPointInTime": False,
                                "status": "unavailable_no_origin_snapshot",
                                "approximation": "ROSTER_AT_ORIGIN_UNAVAILABLE",
                                "selectionReason": snapshot_selection.get(
                                    "reason"),
                                "candidateRejections": snapshot_selection.get(
                                    "candidateRejections") or {},
                            }),
                        },
                        "peopleAtOrigin": people_at_origin,
                        "histories": {},
                        "roleEvents": {},
                        "teamRows": [],
                    }
                else:
                    evidence = self.evidence_for_origin(
                        origin_iso, target_date=target_text)
                enumeration = enumerate_origin_universe(
                    evidence, target_date=target_text)
                schedule_meta = dict(enumeration.get("schedule") or {})
                identity_meta = dict(enumeration.get("identity") or {})
                opportunities = list(enumeration.get("opportunities") or ())
                output_record = {
                    "origin": origin_iso,
                    "targetDate": target_text,
                    "leadOffsetDays": int(offset),
                    "status": enumeration.get("status"),
                    "authoritative": bool(enumeration.get("authoritative")),
                    "reasons": list(enumeration.get("reasons") or ()),
                    "approximations": list(enumeration.get("approximations") or ()),
                    "schedule": schedule_meta,
                    "identity": identity_meta,
                    "universeVersion": ORIGIN_UNIVERSE_VERSION,
                    "universeRevision": enumeration.get("universeRevision"),
                    "universeRevisionId": enumeration.get("universeRevisionId"),
                    "opportunityCount": len(opportunities),
                    "forecastOpportunityCount": sum(
                        1 for item in opportunities
                        if item.get("forecastOpportunity")),
                    "unknownCandidateCount": len(
                        enumeration.get("unknownCandidates") or ()),
                    "scheduledGameIds": list(
                        enumeration.get("scheduledGameIds") or ()),
                    "scheduledTeams": list(
                        enumeration.get("scheduledTeams") or ()),
                    "rosterPlayerIds": list(
                        enumeration.get("rosterPlayerIds") or ()),
                    "opportunityKeys": list(
                        enumeration.get("opportunityKeys") or ()),
                    "unknownCandidates": list(
                        enumeration.get("unknownCandidates") or ()),
                }
                records.append(output_record)
                status_counts[str(output_record["status"])] += 1
                for reason in output_record["reasons"]:
                    reason_counts[str(reason)] += 1
                opportunity_counts["opportunities"] += len(opportunities)
                opportunity_counts["forecastOpportunities"] += output_record[
                    "forecastOpportunityCount"]
                opportunity_counts["unknownCandidates"] += output_record[
                    "unknownCandidateCount"]
                self._summaries[f"originUniverseOrigin:{output_record['status']}"] += 1
                if not opportunities:
                    continue
                if origin_iso not in evidence_aliases:
                    evidence_aliases[origin_iso] = {
                        "teamIdByAbbr": dict(
                            evidence.get("teamIdByAbbr") or {}),
                        "teamAbbrById": dict(
                            evidence.get("teamAbbrById") or {}),
                        "schedule": {
                            "teams": dict(
                                ((evidence.get("schedule") or {}).get("teams")
                                 or {}))},
                    }
                hmm_record = (self.hmm_for_origin_strict(origin_iso)
                              if self.revision_aware
                              else self.hmm_for_month(origin_iso))
                hmm_params = hmm_record.get("params")
                hmm_fit = {key: value for key, value in hmm_record.items()
                           if key != "params"}
                case_weights = (evidence.get("scoring")
                                if self.resolve_origin_scoring
                                else self.scoring_weights)
                case_version = (evidence.get("scoringVersion")
                                if self.resolve_origin_scoring
                                else self.scoring_version)
                if self.resolve_origin_scoring and not case_weights:
                    self._summaries["missingOriginScoringCases"] += len(
                        opportunities)
                for opportunity in opportunities:
                    target = {"player": opportunity["player"],
                              "game": opportunity["game"],
                              "date": opportunity["date"]}
                    universe_meta = {
                        **opportunity,
                        "scheduleReasons": list(
                            schedule_meta.get("approximations") or ()
                        ) + ([schedule_meta.get("reason")]
                             if schedule_meta.get("reason") else []),
                        "version": ORIGIN_UNIVERSE_VERSION,
                    }
                    case = build_pregame_case(
                        evidence, target, league=self.league,
                        season=self.season, scoring_version=case_version,
                        scoring_weights=case_weights, hmm_params=hmm_params,
                        hmm_fit=hmm_fit, db=self.db,
                        include_optional=self.include_optional,
                        candidate_source="origin_known_player_game_universe",
                        revision_aware=self.revision_aware,
                        require_authoritative_inputs=(
                            self.require_authoritative_inputs),
                        allow_diagnostic_inputs=self.allow_diagnostic_inputs,
                        origin_universe=universe_meta)
                    if self.revision_aware:
                        point_in_time = case.get("pointInTime") or {}
                        if point_in_time.get("leakage") \
                                and not self.allow_input_leakage:
                            excluded_cases["input_leakage"] += 1
                            continue
                        if not point_in_time.get("eligible", True) \
                                and self.exclude_ineligible_cases:
                            if not point_in_time.get("authoritative"):
                                excluded_cases[
                                    "non_authoritative_or_diagnostic"] += 1
                            else:
                                excluded_cases["ineligible"] += 1
                            continue
                    validate_feature_case(case)
                    case["originLeadOffsetDays"] = int(offset)
                    cases.append(case)
                    self._summaries["cases"] += 1
                    self._summaries["originUniverseCases"] += 1
                    if case["coverage"]["status"] == "fallback":
                        self._summaries["fallbackCases"] += 1
                    if case["coverage"]["statusOverride"]:
                        self._summaries["statusOverrideCases"] += 1
                    universe = case.get("caseUniverse") or {}
                    cohort = universe.get("cohort") or "unknown"
                    self._summaries[f"cohort:{cohort}"] += 1
                    if universe.get("diagnosticRetrospective"):
                        self._summaries["diagnosticRetrospectiveCases"] += 1
                    if universe.get("originIdentityCertified"):
                        self._summaries["originIdentityCertifiedCases"] += 1
                    if universe.get("originMatchupCertified"):
                        self._summaries["originMatchupCertifiedCases"] += 1
                    if universe.get("forecastOpportunity"):
                        self._summaries["forecastOpportunityCases"] += 1
            if progress:
                progress(target_text, len(cases), 0)
        counts = Counter(case["outcomeId"] for case in cases)
        for case in cases:
            n = counts[case["outcomeId"]]
            case["outcomeWeight"] = 1.0
            case["caseWeight"] = 1.0 / float(n) if n else 0.0
            case["split"] = split_for_date(case["targetDate"])
        if self.revision_aware:
            self._summaries["ineligibleCasesExcluded"] += sum(
                excluded_cases.values())
            self.corrected_metadata = {
                "revisionContractVersion": REVISION_CONTRACT_VERSION,
                "datasetVersion": CORRECTED_DATASET_VERSION,
                "correctedFeatureContractVersion": CORRECTED_FEATURE_CONTRACT_VERSION,
                "revisionAware": True,
                "originUniverseVersion": ORIGIN_UNIVERSE_VERSION,
                "excludedCaseCounts": dict(excluded_cases),
                "excludedCaseCount": sum(excluded_cases.values()),
            }
        authoritative_origins = sum(
            1 for record in records if record["authoritative"])
        unknown_origins = len(records) - authoritative_origins
        report = {
            "version": ORIGIN_UNIVERSE_VERSION,
            "mode": "origin_universe",
            "requestedStart": start_day.isoformat(),
            "requestedEnd": end_day.isoformat(),
            "leadOffsetsDays": list(offsets),
            "originEnumerationCount": len(records),
            "authoritativeOriginCount": authoritative_origins,
            "unknownOrNonAuthoritativeOriginCount": unknown_origins,
            "originUniverseAuthoritative": bool(
                records and authoritative_origins == len(records)),
            "statusCounts": dict(sorted(status_counts.items())),
            "reasonCounts": dict(sorted(reason_counts.items())),
            "opportunityCounts": dict(sorted(opportunity_counts.items())),
            "excludedCaseCounts": dict(excluded_cases),
            "records": records,
        }
        return {
            "cases": cases,
            "originUniverseReport": report,
            "evidenceAliasesByOrigin": evidence_aliases,
        }

    def build_dataset(self, outcomes_rows, *, origins_per_outcome=None,
                      lead_offsets_days=ORIGIN_LEAD_OFFSETS_DAYS,
                      start=None, end=None, progress=None):
        """Build cases for each final appearance target over lead origins.

        ``outcomes_rows`` may be an iterable of final appearance rows (already
        loaded via grading path) or a mapping as returned by
        ``replay_origin.load_outcomes``.  Outcomes are kept in a separate
        mapping keyed by ``outcomeId``.
        """
        if isinstance(outcomes_rows, dict):
            rows = list((outcomes_rows.get("rows") or {}).values())
        else:
            rows = list(outcomes_rows)
        if start:
            rows = [row for row in rows if str(row.get("date", ""))[:10] >= str(start)[:10]]
        if end:
            rows = [row for row in rows if str(row.get("date", ""))[:10] <= str(end)[:10]]
        by_date = target_rows_from_outcomes_rows(rows)
        offsets = tuple(lead_offsets_days if origins_per_outcome is None
                        else (lead_offsets_days[:origins_per_outcome]))
        revision_store = self._revision_store() if self.revision_aware else None
        outcomes = {}
        cases = []
        excluded_cases = Counter()
        for day in sorted(by_date):
            target_day = _date(day)
            target_rows = by_date[day]
            for row in target_rows:
                if self.revision_aware and revision_store is not None:
                    resolved = revision_store.resolve_grading_final(
                        row.get("game"), row.get("player"), day,
                        league=self.league, season=self.season)
                    if resolved.get("outcome") is not None:
                        outcome = resolved["outcome"]
                    else:
                        outcome = build_outcome_record(
                            row, league=self.league, season=self.season)
                        outcome["outcomeRevisionVersion"] = OUTCOME_REVISION_VERSION
                        outcome["revisionContractVersion"] = REVISION_CONTRACT_VERSION
                        outcome["gradingFinal"] = {
                            "source": "current_appearances_final_rows_grading_only",
                            "finalVerified": True,
                            "note": ("no revision-store candidate matched; supplied "
                                     "current final row retained for grading"),
                        }
                else:
                    outcome = build_outcome_record(row, league=self.league, season=self.season)
                outcomes[outcome["outcomeId"]] = outcome
            for offset in offsets:
                origin_day = target_day - timedelta(days=int(offset))
                origin_iso = origin_day.isoformat() + "T12:00:00+00:00"
                evidence = self.evidence_for_origin(origin_iso, target_date=origin_day.isoformat())
                hmm_record = (self.hmm_for_origin_strict(origin_iso)
                              if self.revision_aware else self.hmm_for_month(origin_iso))
                hmm_params = hmm_record.get("params")
                hmm_fit = {key: value for key, value in hmm_record.items() if key != "params"}
                case_weights = (evidence.get("scoring") if self.resolve_origin_scoring
                                else self.scoring_weights)
                case_version = (evidence.get("scoringVersion") if self.resolve_origin_scoring
                                else self.scoring_version)
                if self.resolve_origin_scoring and not case_weights:
                    self._summaries["missingOriginScoringCases"] += len(target_rows)
                for row in target_rows:
                    case = build_pregame_case(
                        evidence, row, league=self.league, season=self.season,
                        scoring_version=case_version,
                        scoring_weights=case_weights,
                        hmm_params=hmm_params, hmm_fit=hmm_fit, db=self.db,
                        include_optional=self.include_optional,
                        revision_aware=self.revision_aware,
                        require_authoritative_inputs=self.require_authoritative_inputs,
                        allow_diagnostic_inputs=self.allow_diagnostic_inputs)
                    if self.revision_aware:
                        point_in_time = case.get("pointInTime") or {}
                        if point_in_time.get("leakage") and not self.allow_input_leakage:
                            excluded_cases["input_leakage"] += 1
                            continue
                        if not point_in_time.get("eligible", True) and self.exclude_ineligible_cases:
                            if not point_in_time.get("authoritative"):
                                excluded_cases["non_authoritative_or_diagnostic"] += 1
                            else:
                                excluded_cases["ineligible"] += 1
                            continue
                    validation_error = None
                    try:
                        validate_feature_case(case)
                    except ValueError as error:
                        validation_error = error
                    if validation_error is not None:
                        raise validation_error
                    cases.append(case)
                    self._summaries["cases"] += 1
                    if case["coverage"]["status"] == "fallback":
                        self._summaries["fallbackCases"] += 1
                    if case["coverage"]["statusOverride"]:
                        self._summaries["statusOverrideCases"] += 1
                    universe = case.get("caseUniverse") or {}
                    cohort = universe.get("cohort") or "unknown"
                    self._summaries[f"cohort:{cohort}"] += 1
                    if universe.get("diagnosticRetrospective"):
                        self._summaries["diagnosticRetrospectiveCases"] += 1
                    if universe.get("originIdentityCertified"):
                        self._summaries["originIdentityCertifiedCases"] += 1
                    if universe.get("originMatchupCertified"):
                        self._summaries["originMatchupCertifiedCases"] += 1
                    if universe.get("forecastOpportunity"):
                        self._summaries["forecastOpportunityCases"] += 1
                    grading = build_grading_record(
                        evidence, row, player_id=case["playerId"],
                        case_id=case["caseId"], precomputed_case=case)
                    outcome = outcomes.get(case["outcomeId"])
                    if outcome is not None:
                        outcome.setdefault("gradingByCase", {})[
                            case["caseId"]] = grading
                    self._summaries["gradingRecords"] += 1
                    if not grading.get("usable"):
                        self._summaries["gradingExcludedCases"] += 1
                        for reason in (grading.get("exclusionReasons")
                                       or ["TEAM_RESOLUTION_UNAVAILABLE"]):
                            self._summaries[f"gradingExclusion:{reason}"] += 1
            if progress:
                progress(day, len(cases), len(outcomes))
        counts = Counter(case["outcomeId"] for case in cases)
        for case in cases:
            n = counts[case["outcomeId"]]
            case["outcomeWeight"] = 1.0
            case["caseWeight"] = 1.0 / float(n) if n else 0.0
            case["originLeadOffsetDays"] = next(
                (int(offset) for offset in offsets
                 if (timedelta(days=int(offset)) + replay.parse_timestamp(case["origin"])).date().isoformat()
                 == case["targetDate"]), None)
            case["split"] = split_for_date(case["targetDate"])
        if self.revision_aware:
            self._summaries["ineligibleCasesExcluded"] += sum(excluded_cases.values())
            self.corrected_metadata = {
                "revisionContractVersion": REVISION_CONTRACT_VERSION,
                "datasetVersion": CORRECTED_DATASET_VERSION,
                "correctedFeatureContractVersion": CORRECTED_FEATURE_CONTRACT_VERSION,
                "revisionAware": True,
                "revisionStore": (revision_store.summary()
                                  if revision_store is not None else None),
                "revisionStoreDigest": (revision_store.digest
                                        if revision_store is not None else None),
                "excludedCaseCounts": dict(excluded_cases),
                "excludedCaseCount": sum(excluded_cases.values()),
            }
        return cases, outcomes


def split_for_date(day):
    """Historical legacy split assignment preserved for old reports only."""
    day = str(day)[:10]
    if SPLIT_TRAINING[0] <= day <= SPLIT_TRAINING[1]:
        return "training"
    if SPLIT_DEVELOPMENT[0] <= day <= SPLIT_DEVELOPMENT[1]:
        return "development"
    if SPLIT_RESERVED_DIAGNOSTIC[0] <= day <= SPLIT_RESERVED_DIAGNOSTIC[1]:
        return "reserved_diagnostic"
    return "outside_contract"


def split_for_corrected_date(day):
    """Corrected chronological split assignment (B05 versioned contract)."""
    day = str(day)[:10]
    if SPLIT_TRAINING[0] <= day <= SPLIT_TRAINING[1]:
        return "training"
    if CORRECTED_DEVELOPMENT_WINDOW[0] <= day <= CORRECTED_DEVELOPMENT_WINDOW[1]:
        return "development"
    if CORRECTED_CONFIRMATION_WINDOW[0] <= day <= CORRECTED_CONFIRMATION_WINDOW[1]:
        return "confirmation"
    if CORRECTED_UNTOUCHED_HOLDOUT_WINDOW[0] <= day <= CORRECTED_UNTOUCHED_HOLDOUT_WINDOW[1]:
        return "untouched_holdout"
    return "outside_contract"


def case_feature_matrix(cases, level="optional_advanced_opportunity", with_missing=False):
    columns = feature_columns(level)
    indices = [FEATURE_INDEX[column] for column in columns]
    values = np.full((len(cases), len(indices)), np.nan, dtype=np.float32)
    for row_index, case in enumerate(cases):
        vector = case["features"]
        for column_index, feature_index in enumerate(indices):
            value = vector[feature_index]
            if value is not None:
                values[row_index, column_index] = float(value)
    if with_missing:
        missing = np.isnan(values).astype(np.uint8)
        return values, missing, columns
    return values


def _write_gzip_text(path, lines):
    payload = "".join(lines).encode("utf-8")
    import gzip as _gzip
    path.write_bytes(_gzip.compress(payload, compresslevel=6, mtime=0))


def write_feature_dataset(path, cases, outcomes, *, manifest=None,
                          case_manifest=None,
                          outcome_attachment_manifest=None):
    """Write compressed feature arrays and separate metadata/outcomes."""
    from pathlib import Path
    path = Path(path)
    path.mkdir(parents=True, exist_ok=True)
    for case in cases:
        validate_feature_case(case, context="write_feature_dataset case")
    matrix = case_feature_matrix(cases, with_missing=True)
    features, missingness, columns = matrix
    np.savez_compressed(path / "features.npz", features=features,
                        missingness=missingness,
                        featureColumns=np.asarray(columns, dtype=str))
    _write_gzip_text(path / "cases.jsonl.gz", (
        json.dumps({**{key: value for key, value in case.items()
                       if key != "features"}, "featureRow": None},
                   ensure_ascii=False, allow_nan=False) + "\n"
        for case in cases))
    _write_gzip_text(path / "outcomes.jsonl.gz", (
        json.dumps(outcomes[key], ensure_ascii=False, allow_nan=False) + "\n"
        for key in sorted(outcomes)))
    if manifest is not None:
        (path / "manifest.json").write_text(
            json.dumps(manifest, ensure_ascii=False, indent=2, sort_keys=True, allow_nan=False),
            encoding="utf-8")
    if case_manifest is not None:
        (path / "case_manifest.json").write_text(
            json.dumps(case_manifest, ensure_ascii=False, indent=2,
                       sort_keys=True, allow_nan=False),
            encoding="utf-8")
    if outcome_attachment_manifest is not None:
        (path / "outcome_attachment_manifest.json").write_text(
            json.dumps(outcome_attachment_manifest, ensure_ascii=False,
                       indent=2, sort_keys=True, allow_nan=False),
            encoding="utf-8")
    return {
        "path": str(path), "cases": len(cases), "outcomes": len(outcomes),
        "featuresShape": list(features.shape), "featureColumns": len(columns),
        "files": sorted(item.name for item in path.iterdir()),
    }


def read_feature_dataset(path):
    from pathlib import Path
    path = Path(path)
    with np.load(path / "features.npz", allow_pickle=False) as archive:
        features = archive["features"]
        missingness = archive["missingness"]
        columns = [str(item) for item in archive["featureColumns"]]
    cases = []
    with gzip.open(path / "cases.jsonl.gz", "rt", encoding="utf-8") as handle:
        row_index = 0
        for line in handle:
            if not line.strip():
                continue
            case = json.loads(line)
            if row_index >= features.shape[0]:
                raise ValueError("cases.jsonl.gz has more rows than features.npz")
            row = features[row_index]
            case["features"] = [None if not np.isfinite(value) else float(value)
                                for value in row]
            case["missingness"] = [int(value) for value in missingness[row_index]]
            cases.append(case)
            row_index += 1
    if len(cases) != features.shape[0]:
        raise ValueError("cases.jsonl.gz row count disagrees with features.npz")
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
        assert_no_leaked_feature_references(
            manifest, None, context="feature dataset")
        dataset_version = manifest.get("featureVersion")
        if dataset_version not in (None, "") and \
                str(dataset_version) != FEATURE_VERSION:
            raise ValueError(
                f"feature dataset manifest featureVersion {dataset_version!r} "
                f"does not match current {FEATURE_VERSION!r}")
    if columns != list(FEATURE_COLUMNS):
        leaked = _leaked_columns_in(columns)
        if leaked:
            raise ValueError(
                f"feature dataset contains stale leaked columns {leaked!r}")
        raise ValueError(
            f"feature dataset columns do not match {FEATURE_VERSION!r}")
    for case in cases:
        if str(case.get("featureVersion") or "") != FEATURE_VERSION:
            raise ValueError(
                f"feature dataset case {case.get('caseId')!r} has stale "
                f"featureVersion {case.get('featureVersion')!r}")
        if len(case.get("features") or ()) != len(FEATURE_COLUMNS):
            raise ValueError(
                f"feature dataset case {case.get('caseId')!r} feature length "
                "does not match current schema")
    result = {"cases": cases, "outcomes": outcomes, "features": features,
              "missingness": missingness, "featureColumns": columns,
              "manifest": manifest}
    case_manifest_path = path / "case_manifest.json"
    if case_manifest_path.exists():
        result["caseManifest"] = json.loads(
            case_manifest_path.read_text(encoding="utf-8"))
    attachment_path = path / "outcome_attachment_manifest.json"
    if attachment_path.exists():
        result["outcomeAttachmentManifest"] = json.loads(
            attachment_path.read_text(encoding="utf-8"))
    return result


def load_feature_arrays(path):
    """Load compressed arrays and case/outcome metadata for downstream tasks."""
    return read_feature_dataset(path)


def audit_feature_dataset(dataset):
    """Column/source/missingness/cohort leak audit for a built dataset."""
    cases = list(dataset.get("cases") or ())
    outcomes = dataset.get("outcomes") or {}
    columns = list(dataset.get("featureColumns") or FEATURE_COLUMNS)
    manifest = dataset.get("manifest") or {}
    missingness = dataset.get("missingness")
    missingness_array = None
    if missingness is not None:
        try:
            missingness_array = np.asarray(missingness)
        except Exception:
            missingness_array = None
    leaked_present = sorted(set(columns) & set(LEAKED_FEATURE_COLUMNS))
    forbidden_case_keys = (
        "grading", "gradingRecord", "actualTeam", "actualOpponent",
        "outcomeTeam", "finalTeam", "boxScore", "targetOutcome", "actualBox",
    )
    forbidden_case_key_counts = Counter()
    outcome_identity_fallback_team = 0
    outcome_identity_fallback_opponent = 0
    outcome_team_in_coverage = 0
    grading_identity_keys_in_coverage = 0
    team_source_counts = Counter()
    opponent_source_counts = Counter()
    confirmed_counts = Counter()
    cohort_counts = Counter()
    coverage_status_counts = Counter()
    split_counts = Counter()
    missing_flag_true_counts = Counter()
    strata_counts = {key: Counter() for key in (
        "roleBucket", "historyBucket", "leadBucket", "rookieBucket",
        "restBucket", "tradeBucket", "identityBucket")}
    identity_flags = Counter()
    grading_records = 0
    grading_excluded = 0
    grading_reasons = Counter()
    outcome_grading_cases = 0
    for case in cases:
        for key in forbidden_case_keys:
            if key in case:
                forbidden_case_key_counts[key] += 1
        coverage = case.get("coverage") or {}
        resolution = coverage.get("teamResolution") or {}
        team_source = str(resolution.get("teamSource"))
        opponent_source = str(resolution.get("opponentSource"))
        team_source_counts[team_source] += 1
        opponent_source_counts[opponent_source] += 1
        if team_source == "outcome_identity_fallback":
            outcome_identity_fallback_team += 1
        if opponent_source == "outcome_identity_fallback":
            outcome_identity_fallback_opponent += 1
        if any(key in resolution for key in (
                "outcomeTeam", "teamChanged", "teamMismatch",
                "opponentMismatch", "exclusionReasons")):
            outcome_team_in_coverage += 1
        if any(key in resolution for key in (
                "actualTeam", "actualOpponent")):
            grading_identity_keys_in_coverage += 1
        confirmed_value = resolution.get("originScheduleConfirmed",
                                         resolution.get("confirmed"))
        confirmed_counts[str(bool(confirmed_value)).lower()] += 1
        universe = case.get("caseUniverse") or coverage.get("caseUniverse") or {}
        cohort = universe.get("cohort") or coverage.get("cohort") or "unknown"
        cohort_counts[str(cohort)] += 1
        coverage_status_counts[str(coverage.get("status") or "unknown")] += 1
        split_counts[str(case.get("split") or "unknown")] += 1
        flags = case.get("missingnessFlags") or coverage.get("missingnessFlags") or {}
        for flag, value in flags.items():
            if value:
                missing_flag_true_counts[str(flag)] += 1
        for key in strata_counts:
            value = (case.get("strata") or {}).get(key)
            if value is not None:
                strata_counts[key][str(value)] += 1
        for flag in ("originIdentityCertified", "originMatchupCertified",
                     "diagnosticRetrospective", "forecastOpportunity"):
            value = universe.get(flag)
            if value is None and flag in ("originIdentityCertified",
                                          "originMatchupCertified",
                                          "diagnosticRetrospective"):
                if flag == "originIdentityCertified":
                    value = coverage.get("originIdentityCertified")
                elif flag == "originMatchupCertified":
                    value = coverage.get("originMatchupCertified")
                else:
                    value = coverage.get("diagnosticRetrospective")
            if value:
                identity_flags[flag] += 1
    for outcome in (outcomes.values() if isinstance(outcomes, dict) else outcomes):
        if not isinstance(outcome, dict):
            continue
        grading_map = outcome.get("gradingByCase") or {}
        if grading_map:
            outcome_grading_cases += len(grading_map)
        for record in grading_map.values():
            grading_records += 1
            if not record.get("usable"):
                grading_excluded += 1
                for reason in record.get("exclusionReasons") or (
                        ["TEAM_RESOLUTION_UNAVAILABLE"],):
                    grading_reasons[str(reason)] += 1
    missing_rates = {}
    if missingness_array is not None and missingness_array.ndim == 2 and \
            missingness_array.shape[0] == len(cases) and \
            missingness_array.shape[1] == len(columns):
        for index, column in enumerate(columns):
            missing_rates[column] = round(
                float(missingness_array[:, index].mean()), 6)
        missing_cells = int(missingness_array.sum())
    else:
        missing_cells = None
    feature_descriptor = feature_contract_descriptor()
    return {
        "auditVersion": "origin-only-feature-audit-1",
        "featureVersion": FEATURE_VERSION,
        "featureContractVersion": FEATURE_CONTRACT_VERSION,
        "datasetVersion": manifest.get("datasetVersion") or DATASET_VERSION,
        "caseCount": len(cases),
        "outcomeCount": len(outcomes),
        "featureVectorLength": len(columns),
        "featureColumnsSha256": feature_columns_sha256(columns),
        "columnsMatchCurrentSchema": columns == list(FEATURE_COLUMNS),
        "caseFeatureVersions": dict(Counter(
            str(case.get("featureVersion")) for case in cases)),
        "columnLeakAudit": {
            "leakedFeatureColumnsPresent": leaked_present,
            "retiredLeakedColumns": list(LEAKED_FEATURE_COLUMNS),
            "originOnlyConfidenceColumns": list(ORIGIN_ONLY_CONFIDENCE_COLUMNS),
            "casesWithForbiddenOutcomeKeys": dict(forbidden_case_key_counts),
            "teamSourceOutcomeIdentityFallbackCases":
                outcome_identity_fallback_team,
            "opponentSourceOutcomeIdentityFallbackCases":
                outcome_identity_fallback_opponent,
            "coverageTeamResolutionOutcomeKeysCases":
                outcome_team_in_coverage,
            "coverageTeamResolutionActualIdentityKeysCases":
                grading_identity_keys_in_coverage,
            "manifestLeakedReferences": [] if not (
                str(manifest.get("featureVersion") or "") in
                LEGACY_LEAKED_FEATURE_VERSIONS) else [
                str(manifest.get("featureVersion"))],
        },
        "sourceCounts": {
            "teamSource": dict(sorted(team_source_counts.items())),
            "opponentSource": dict(sorted(opponent_source_counts.items())),
            "originScheduleConfirmed": dict(sorted(confirmed_counts.items())),
        },
        "cohortCounts": dict(sorted(cohort_counts.items())),
        "identityFlags": dict(sorted(identity_flags.items())),
        "coverageStatusCounts": dict(sorted(coverage_status_counts.items())),
        "splitCounts": dict(sorted(split_counts.items())),
        "missingnessFlagsTrueCounts": dict(sorted(
            missing_flag_true_counts.items())),
        "missingCells": missing_cells,
        "missingRateByColumn": missing_rates,
        "strataCounts": {key: dict(sorted(value.items()))
                         for key, value in strata_counts.items()},
        "grading": {
            "outcomeGradingCaseRecords": outcome_grading_cases,
            "gradingRecords": grading_records,
            "gradingExcludedCases": grading_excluded,
            "gradingExclusionReasons": dict(sorted(grading_reasons.items())),
        },
        "currentFeatureContract": feature_descriptor,
    }


def fixture_index_from_package(package):
    """Create an in-memory EvidenceIndex from a versioned fixture package."""
    data = package.get("data", package)
    histories = defaultdict(list)
    for row in data.get("appearances") or ():
        histories[str(row.get("player"))].append(dict(row))
    team_rows = [dict(row) for row in (data.get("teamGames") or data.get("team_games") or ())]
    role_events = list(data.get("roleEvents") or data.get("role_events") or ())
    injuries = list(data.get("injuries") or ())
    snapshots = []
    for snapshot in data.get("snapshots") or ():
        snapshots.append({
            "league": snapshot.get("league", ""), "roster": snapshot.get("roster", ""),
            "issued": snapshot.get("issued"), "body": snapshot.get("body", snapshot),
        })
    inputs = dict(data.get("inputs") or {})
    index = replay.EvidenceIndex.from_data(
        histories, team_rows, role_events=role_events, snapshots=snapshots,
        inputs=inputs, injuries=injuries)
    return index


# ---------------------------------------------------------------------------
# Common versioned fixture package
FIXTURE_VERSION = "part2-task1-fixture-2"
FIXTURE_SCENARIO_TYPES = ("sparse_player", "trade", "dnp", "status_override",
                          "future_correction")


def fixture_league_keys(package):
    return sorted((package.get("leagues") or {}).keys())


def fixture_final_outcome_rows(package):
    """Final current grading rows from a fixture package (grading path only)."""
    target_dates = set(str(day)[:10] for day in package.get("targetDates") or ())
    selected = {}
    for row in package.get("appearances") or ():
        day = str(row.get("date", ""))[:10]
        if day not in target_dates:
            continue
        if not row.get("current", row.get("_current", True)):
            continue
        key = (str(row.get("game")), str(row.get("player")))
        known = str(row.get("known_from") or row.get("knownFrom") or "")
        previous = selected.get(key)
        if previous is None or known >= str(previous.get("known_from")
                                            or previous.get("knownFrom") or ""):
            selected[key] = dict(row)
    return sorted(selected.values(), key=lambda row: (row["date"], row["game"], row["player"]))


def fixture_index_for_league(package, league_key):
    leagues = package.get("leagues") or {}
    if league_key not in leagues:
        raise ValueError(f"unknown fixture league: {league_key!r}")
    league = leagues[league_key]
    histories = defaultdict(list)
    for row in package.get("appearances") or ():
        histories[str(row.get("player"))].append(dict(row))
    team_rows = [dict(row) for row in package.get("teamGames") or ()]
    index = replay.EvidenceIndex.from_data(
        histories, team_rows,
        role_events=list(package.get("roleEvents") or ()),
        snapshots=list(league.get("snapshots") or ()),
        inputs=dict(package.get("inputs") or {}),
        injuries=list(package.get("injuries") or ()))
    # replay_origin's schedule boundary lookup expects a DB handle even for a
    # purely in-memory fixture; a closed/empty in-memory DB raises a caught
    # sqlite3.Error and yields no schedule revisions.
    index.db = sqlite3.connect(":memory:")
    index.db.close()
    return index


def validate_fixture_package(package):
    """Validate the shared fixture contract and required audit scenarios."""
    if not isinstance(package, dict):
        raise ValueError("fixture package must be a JSON object")
    for field in ("fixtureVersion", "contractVersion", "targetDates", "appearances",
                  "teamGames", "roleEvents", "injuries", "inputs", "leagues",
                  "scenarios", "teams"):
        if field not in package:
            raise ValueError(f"fixture package missing required field: {field}")
    if package.get("contractVersion") != CONTRACT_VERSION:
        raise ValueError("fixture contractVersion mismatch")
    if package.get("fixtureVersion") != FIXTURE_VERSION:
        raise ValueError("unsupported fixtureVersion")
    target_dates = [str(day)[:10] for day in package.get("targetDates") or ()]
    if len(target_dates) < 3:
        raise ValueError("fixture needs at least three distinct target dates")
    if len(set(target_dates)) != len(target_dates):
        raise ValueError("fixture target dates must be disjoint/unique")
    for day in target_dates:
        _date(day)
    leagues = package.get("leagues") or {}
    if len(leagues) < 2:
        raise ValueError("fixture must include two leagues")
    scoring_versions = set()
    for key, league in leagues.items():
        for field in ("leagueId", "weights", "scoringVersion", "snapshots"):
            if field not in league:
                raise ValueError(f"fixture league {key} missing {field}")
        if model_module.scoring_version(league["weights"]) != league["scoringVersion"]:
            raise ValueError(f"fixture league {key} scoringVersion disagrees with weights")
        scoring_versions.add(league["scoringVersion"])
        if not league["snapshots"]:
            raise ValueError(f"fixture league {key} needs at least one origin snapshot")
        for snapshot in league["snapshots"]:
            body = snapshot.get("body") or {}
            if not body.get("scoringWeights") or not snapshot.get("issued"):
                raise ValueError(f"fixture league {key} snapshot missing weights/issued")
            if model_module.scoring_version(body["scoringWeights"]) != league["scoringVersion"]:
                raise ValueError(f"fixture league {key} snapshot weights mismatch")
    if len(scoring_versions) < 2:
        raise ValueError("fixture leagues must exercise alternate scoring versions")
    if not any(scoring_line_module.requires_minutes(league["weights"])
               for league in leagues.values()):
        raise ValueError(
            "fixture leagues must exercise a minute-weighted scoring configuration")
    # Required scenario coverage.
    scenarios = package.get("scenarios") or []
    by_type = defaultdict(list)
    for scenario in scenarios:
        scenario_type = scenario.get("type")
        by_type[scenario_type].append(scenario)
        for field in ("id", "type", "playerId", "gameId", "date", "expected"):
            if field not in scenario:
                raise ValueError(f"fixture scenario missing {field}: {scenario}")
        if str(scenario["date"])[:10] not in target_dates:
            raise ValueError("fixture scenario date is not a target date")
    for scenario_type in FIXTURE_SCENARIO_TYPES:
        if not by_type.get(scenario_type):
            raise ValueError(f"fixture missing required scenario type: {scenario_type}")
    scenario_dates = [str(item["date"])[:10] for item in scenarios]
    if len(set(scenario_dates)) != len(scenario_dates):
        raise ValueError("fixture scenario target dates must be disjoint")
    # Played fixture rows use the same five-period quarter/count shape as real
    # saved appearance rows so the ordinary forecast feature builder can read
    # the package without a format conversion.  Validate every played row's
    # canonical scoring line and fractional exposure through the central A16a
    # validator rather than trusting fixture construction.
    for row in package["appearances"]:
        if str(row.get("status") or "played").casefold() != "played":
            continue
        row_minutes = _num(row.get("min"))
        if row_minutes is not None and row_minutes > 0:
            scoring_line_module.validate_scoring_line(
                {field: row[field] for field in model_module.COUNTS if field in row},
                context=f"fixture appearance {row.get('player')}@{row.get('date')}")
            scoring_line_module.validate_minutes_value(
                row_minutes, label="fixture appearance minutes", allow_zero=False)
        quarter = row.get("quarter")
        if quarter is not None:
            if not isinstance(quarter, list) or len(quarter) != 5:
                raise ValueError("fixture played quarter must contain five period cells")
            for cell in quarter:
                if not isinstance(cell, dict) or "seconds" not in cell:
                    raise ValueError("fixture quarter cell missing seconds")
                attempts = cell.get("attempts")
                makes = cell.get("makes")
                if not isinstance(attempts, list) or len(attempts) != 3 or \
                        not isinstance(makes, list) or len(makes) != 3:
                    raise ValueError("fixture quarter attempts/makes must have length 3")
                if any(float(m) < 0 or float(a) < 0 or float(m) > float(a)
                       for a, m in zip(attempts, makes)):
                    raise ValueError("fixture quarter makes exceed attempts")
            if row_minutes is not None and row_minutes > 0:
                period_minutes = [
                    float(cell.get("seconds", 0.0)) / 60.0 for cell in quarter]
                regulation = sum(period_minutes[:4])
                overtime = period_minutes[4]
                scoring_line_module.validate_exposure_arrays(
                    [row_minutes], [regulation], [overtime],
                    period_profiles=[period_minutes],
                    tolerance=1e-6, profile_tolerance=1e-6)
        period_counts = row.get("periodCounts")
        if period_counts is not None:
            if not isinstance(period_counts, dict):
                raise ValueError("fixture periodCounts must be a mapping")
            for key in ("oreb", "dreb", "ast", "stl", "blk", "tov"):
                values = period_counts.get(key)
                if not isinstance(values, list) or len(values) != 5:
                    raise ValueError("fixture periodCounts entries must have length 5")
                if any(float(v) < 0 for v in values):
                    raise ValueError("fixture periodCounts must be nonnegative")
    # DNP row must never carry playing statistics.
    for scenario in by_type["dnp"]:
        rows = [row for row in package["appearances"]
                if str(row.get("player")) == str(scenario["playerId"])
                and str(row.get("game")) == str(scenario["gameId"])
                and str(row.get("date"))[:10] == str(scenario["date"])[:10]]
        if not rows or not any(row.get("status") == "dnp" and float(row.get("min") or 0) == 0
                               for row in rows):
            raise ValueError("fixture DNP scenario lacks a zero-minute DNP row")
        for row in rows:
            if float(row.get("min") or 0) == 0:
                for field in ("pts", "fgm", "fga", "fg3m", "fg3a", "ftm", "fta",
                              "oreb", "dreb", "ast", "stl", "blk", "tov"):
                    if row.get(field) not in (None, 0):
                        raise ValueError("fixture DNP row carries playing statistics")
    # Sparse player must have fewer than three prior played appearances before target.
    for scenario in by_type["sparse_player"]:
        target_day = str(scenario["date"])[:10]
        prior = [row for row in package["appearances"]
                 if str(row.get("player")) == str(scenario["playerId"])
                 and str(row.get("date"))[:10] < target_day
                 and float(row.get("min") or 0) > 0]
        if not (1 <= len(prior) < 3):
            raise ValueError("fixture sparse player must have 1-2 prior played games")
    # Trade scenario must have a dated trade event and prior history elsewhere.
    for scenario in by_type["trade"]:
        pid = str(scenario["playerId"])
        events = [event for event in package["roleEvents"]
                  if str(event.get("player")) == pid and event.get("type") == "trade"
                  and event.get("knownFrom") and event.get("team")]
        if not events:
            raise ValueError("fixture trade scenario lacks dated trade event")
        prior_teams = {str(row.get("team")) for row in package["appearances"]
                       if str(row.get("player")) == pid
                       and str(row.get("date"))[:10] < str(scenario["date"])[:10]
                       and float(row.get("min") or 0) > 0}
        if len(prior_teams) < 1 or str(events[0]["team"]) in prior_teams:
            raise ValueError("fixture trade scenario must change teams")
    # Future correction must have at least two revisions for the target with
    # different final statistics and at least one revision known after origin.
    for scenario in by_type["future_correction"]:
        pid = str(scenario["playerId"])
        game = str(scenario["gameId"])
        rows = [row for row in package["appearances"]
                if str(row.get("player")) == pid and str(row.get("game")) == game
                and str(row.get("date"))[:10] == str(scenario["date"])[:10]]
        if len(rows) < 2:
            raise ValueError("fixture future correction needs two revisions")
        known_times = sorted(str(row.get("known_from") or "") for row in rows)
        if len(set(known_times)) < 2:
            raise ValueError("fixture future correction revisions need distinct known_from")
        stats = {(row.get("pts"), row.get("reb", None) if "reb" in row else
                  (int(row.get("oreb") or 0) + int(row.get("dreb") or 0))) for row in rows}
        if len(stats) < 2:
            raise ValueError("fixture future correction revisions must change statistics")
    # Schedule must be dated strictly before every fixture origin (target D-7).
    raw_schedule = package["inputs"].get("schedule")
    if not isinstance(raw_schedule, dict) or not (raw_schedule.get("meta") or {}).get("time"):
        raise ValueError("fixture inputs.schedule must include meta.time")
    schedule_known = replay.parse_timestamp(raw_schedule["meta"]["time"])
    earliest_origin = min(
        replay.parse_timestamp(_date(day).isoformat() + "T12:00:00+00:00")
        - timedelta(days=7) for day in target_dates)
    if schedule_known > earliest_origin:
        raise ValueError("fixture schedule must be known before earliest origin")
    # Injury reports must be dated.
    for entry in package["injuries"]:
        if not (isinstance(entry, list) and len(entry) >= 3
                and isinstance(entry[2], dict)
                and (entry[2].get("statusPublishedAt") or entry[2].get("publishedAt"))):
            raise ValueError("fixture injuries require dated statusPublishedAt")
    # Validate serializable without NaN.
    json.dumps(package, allow_nan=False)
    return {
        "valid": True, "fixtureVersion": package["fixtureVersion"],
        "contractVersion": package["contractVersion"],
        "targetDates": target_dates, "scenarioTypes": sorted(by_type),
        "scenarioCount": len(scenarios), "leagueKeys": sorted(leagues),
        "leagueIds": {key: value["leagueId"] for key, value in leagues.items()},
        "scoringVersions": {key: value["scoringVersion"] for key, value in leagues.items()},
        "minuteWeightedLeagueKeys": sorted(
            key for key, value in leagues.items()
            if scoring_line_module.requires_minutes(value["weights"])),
        "playerCount": len({str(row.get("player")) for row in package["appearances"]}),
        "appearanceRows": len(package["appearances"]),
        "fixtureSha256": replay.canonical_sha256(package),
    }


def build_fixture_dataset(package, league_key="fixture_primary", *,
                          lead_offsets_days=ORIGIN_LEAD_OFFSETS_DAYS,
                          origins_per_outcome=None,
                          revision_aware=False,
                          require_authoritative_inputs=False,
                          revision_store=None, roster=None):
    """Build point-in-time cases/outcomes for one fixture league."""
    index = fixture_index_for_league(package, league_key)
    league = package["leagues"][league_key]
    resolved_store = None
    if revision_aware:
        resolved_store = revision_store or build_fixture_revision_store(package)
    builder = FeatureDatasetBuilder(
        index=index, league=league["leagueId"], season=str(package.get("season", "2027")),
        roster=roster,
        scoring_weights="origin_snapshot", include_optional=False,
        revision_aware=revision_aware,
        require_authoritative_inputs=require_authoritative_inputs,
        outcome_revision_store=resolved_store)
    targets = fixture_final_outcome_rows(package)
    if origins_per_outcome is not None:
        offsets = tuple(lead_offsets_days[:origins_per_outcome])
    else:
        offsets = tuple(lead_offsets_days)
    cases, outcomes = builder.build_dataset(targets, lead_offsets_days=offsets)
    for case in cases:
        case["split"] = "fixture_validation"
    metadata = {
        "fixtureVersion": package["fixtureVersion"],
        "fixtureSha256": replay.canonical_sha256(package),
        "leagueKey": league_key, "leagueId": league["leagueId"],
        "scoringVersion": league["scoringVersion"],
        "scoringWeights": dict(league["weights"]),
        "leadOffsetsDays": list(offsets),
        "caseCount": len(cases), "outcomeCount": len(outcomes),
        "fixtureDates": [str(day)[:10] for day in package["targetDates"]],
    }
    if revision_aware:
        metadata.update({
            "revisionContractVersion": REVISION_CONTRACT_VERSION,
            "datasetVersion": CORRECTED_DATASET_VERSION,
            "correctedFeatureContractVersion": CORRECTED_FEATURE_CONTRACT_VERSION,
            "revisionStoreDigest": (resolved_store.digest
                                    if resolved_store is not None else None),
            "revisionStore": (resolved_store.summary()
                              if resolved_store is not None else None),
            "builderCorrectedMetadata": dict(builder.corrected_metadata),
            "outcomeRevisionVersion": OUTCOME_REVISION_VERSION,
            "gradingFinalVersion": GRADING_FINAL_VERSION,
        })
    result = {"cases": cases, "outcomes": outcomes, "metadata": metadata}
    if resolved_store is not None:
        result["revisionStore"] = resolved_store
    return result


def load_fixture_package(path):
    from pathlib import Path
    package = json.loads(Path(path).read_text(encoding="utf-8"))
    validate_fixture_package(package)
    return package


# ---------------------------------------------------------------------------
# A01b revision-aware dataset, outcome revision, label snapshot and input provenance
CORRECTED_DATASET_VERSION = "pit-ml-feature-dataset-2"
CORRECTED_FEATURE_CONTRACT_VERSION = "pit-ml-features-2"
REVISION_CONTRACT_VERSION = "pit-ml-revision-contract-1"
OUTCOME_REVISION_VERSION = "pit-ml-outcome-revision-1"
TRAINING_LABEL_SNAPSHOT_VERSION = "pit-ml-training-label-snapshot-1"
GRADING_FINAL_VERSION = "pit-ml-grading-final-1"
INPUT_PROVENANCE_VERSION = "pit-ml-input-provenance-2"
LEGACY_INPUT_PROVENANCE_VERSIONS = ("pit-ml-input-provenance-1",)
CASE_SOURCE_CONTRACT_VERSION = "pit-ml-case-source-completeness-1"
# C25: source binding contract for real training labels.  The legacy snapshot
# wire version above stays readable only for historical diagnostics; real
# authoritative fit requires this source contract and a verified revision
# binding (revision/body/observation/availability/scoring identity).
TRAINING_LABEL_SOURCE_CONTRACT_VERSION = "c25-training-label-source-1"
TRAINING_LABEL_SOURCE_MANIFEST_VERSION = "c25-training-label-source-manifest-1"
TRAINING_LABEL_OUTCOME_DIGEST_VERSION = "c25-outcome-payload-digest-1"
TRAINING_LABEL_EXTERNAL_VERIFICATION_VERSION = (
    "d02-training-label-external-verification-1")
AUTHORITATIVE_TRAINING_LABEL_SOURCE_TABLES = (
    "appearance_revisions", "appearances")
TRAINING_LABEL_SOURCE_TABLES = AUTHORITATIVE_TRAINING_LABEL_SOURCE_TABLES
_C25_FIXTURE_MARKER_KEYS = frozenset({
    "syntheticonly", "synthetic", "syntheticfixture", "syntheticfixtureonly",
    "synthetic_fixture_only_not_real_oof", "notrealevidence",
    "notrealevidenceonly", "nonrealevidence", "mockonly", "fixtureonly",
    "isfixture", "fixturemarked", "fixturemarker", "fixturestub",
    "fixtureversion", "fixtureonlynotrealevidence", "contractfixtureonly",
    "contractfixture", "contractfixturemarker", "fixturecontract",
    "contractfixturevalidation", "contractfixtureinput", "diagnosticonly",
    "diagnosticfixture", "diagnosticmode", "revisiondiagnosticonly",
    "nonproduction", "realEvidence", "real_evidence", "evidencekind",
    "evidence_kind",
})
_C25_FIXTURE_IDENTITY_KEYS = frozenset({
    "source", "providerkind", "producer", "builder", "componentversion",
    "modelversion", "candidateversion", "revisionsource", "revisionSource",
    "sourceTable", "sourceVersions", "gradingFinal",
})
_C25_FIXTURE_TOKENS = ("synthetic", "fixture", "mock", "stub")
_C25_OUTCOME_BINDING_KEYS = frozenset({
    "revisionId", "revisionSource", "revisionKnownFrom",
    "revisionAvailableAt", "revisionProvenance", "revisionChain",
    "revisionChainSha256", "revisionTransitionCount", "dnpTransitionCount",
    "revisionBodySha256", "sourceObservationId", "revisionSourceContractVersion",
    "authoritative", "diagnosticOnly", "cohortTag", "approximationLabels",
    "labelAsOfCutoff", "gradingFinal", "source", "recordType", "gradingOnly",
    "outcomeVersion", "outcomeRevisionVersion", "revisionContractVersion",
    "labelBindingStatus", "labelBindingReasons",
})
_C25_OUTCOME_PAYLOAD_KEYS = (
    "outcomeId", "gameId", "playerId", "targetDate", "league", "season",
    "team", "opponent", "status", "playedVerified", "positiveMinutes",
    "minutes", "boxScore", "disciplineVerified", "starter", "resultState",
    "appearanceEvidence", "evidenceRecord",
)

NON_REGULAR_SEASON_GAME_PREFIXES = ("001", "003", "004", "005", "006")
_EVIDENCE_QUALITY_RANK = {
    "recorded_observation": 0,
    "verified_publication": 0,
    "verified_source_artifact": 0,
    "derived_conservative_bound": 1,
    "date_level_approximation": 2,
    "unknown": 3,
}


def is_regular_season_game(game_id):
    """Return True for NBA regular-season game identifiers (002...).

    Fixture/synthetic identifiers that do not look like a 10-digit NBA game
    identifier are treated as regular season unless they carry a known
    non-regular prefix.
    """
    text = str(game_id or "").strip()
    if len(text) == 10 and text.isdigit():
        return text[:3] not in NON_REGULAR_SEASON_GAME_PREFIXES
    if text[:3] in NON_REGULAR_SEASON_GAME_PREFIXES and len(text) >= 3:
        return False
    return True


_ROW_META_KEYS = frozenset({
    "_known_from", "_known_until", "_revision_id", "known_from", "knownFrom",
    "known_until", "knownUntil", "_current", "current",
    # C17 role-event revision metadata is provenance, not event body content.
    "availableFrom", "available_from", "availableUntil", "available_until",
    "observedAt", "observed_at", "recordedAt", "recorded_at",
    "claimedKnownFrom", "claimed_known_from", "revisionId", "revision_id",
    "roleEventRevisionId", "bodySha256", "body_sha256", "provenanceStatus",
    "provenance_status", "evidenceQuality", "availabilityBasis",
    "availability_basis", "verified", "legacy", "legacyBlank",
    "legacy_blank", "interval", "sourceRevisionId", "c17VersionMetadata",
})


def _strip_row_meta(row):
    return {key: value for key, value in (row or {}).items()
            if key not in _ROW_META_KEYS}


def _row_revision_identity(source, row, *, known_from_raw=None, known_until_raw=None,
                           kind="row"):
    payload = {
        "source": str(source),
        "kind": str(kind),
        "knownFrom": None if known_from_raw in (None, "") else str(known_from_raw),
        "knownUntil": None if known_until_raw in (None, "") else str(known_until_raw),
        "bodySha256": replay.canonical_sha256(_strip_row_meta(row)),
    }
    return f"{source}:{replay.canonical_sha256(payload)}"


def _row_availability_values(row, *, fallback_date=None):
    """Return (raw, availableAt, quality, dateOnly) for one source row."""
    raw = row.get("_known_from")
    if raw in (None, ""):
        raw = row.get("known_from", row.get("knownFrom"))
    if isinstance(raw, datetime):
        raw = raw.astimezone(timezone.utc).isoformat()
    if raw not in (None, ""):
        if replay._is_date_only_cutoff(raw):
            resolved = replay.resolve_cutoff(raw, label="known_from")
            return (str(raw), resolved["latestAllowedInputAvailability"],
                    "date_level_approximation", True)
        iso = replay.canonical_timestamp(raw, label="known_from")
        return raw, iso, "recorded_observation", False
    if fallback_date not in (None, ""):
        day = str(fallback_date)[:10]
        resolved = replay.resolve_cutoff(day, label="date_fallback")
        return (day, resolved["latestAllowedInputAvailability"],
                "date_level_approximation", True)
    return None, None, "unknown", False


def _make_input_entry(source, revision_id, available_raw=None, *, quality=None,
                      date_only=None, role=None, subject=None, game_id=None,
                      player_id=None, note=None, extra_labels=(),
                      extra=None):
    entry = {
        "source": str(source),
        "revisionId": str(revision_id),
    }
    if available_raw not in (None, ""):
        entry["availableAt"] = available_raw
    if quality not in (None, ""):
        entry["evidenceQuality"] = str(quality)
    if date_only is True:
        entry["dateOnly"] = True
    for key, value in (("role", role), ("subject", subject),
                       ("gameId", game_id), ("playerId", player_id),
                       ("note", note)):
        if value not in (None, ""):
            entry[key] = value
    normalized = replay.normalize_input_provenance(
        entry, context=f"inputProvenance[{source}]")
    labels = list(normalized.get("approximationLabels") or [])
    for label in extra_labels or ():
        if label not in labels:
            labels.append(label)
    normalized["approximationLabels"] = labels
    if extra:
        for key, value in extra.items():
            if value is not None:
                normalized[key] = value
    return normalized


def _worst_quality(entries):
    qualities = [str(item.get("evidenceQuality") or "unknown") for item in entries]
    if not qualities:
        return "unknown"
    authoritative = set(replay.AUTHORITATIVE_INPUT_EVIDENCE_QUALITIES)
    non_auth = [q for q in qualities if q not in authoritative]
    if not non_auth:
        # Every member is authoritative; keep the strongest/recorded label
        # deterministically (recorded_observation if present anywhere).
        for preferred in ("recorded_observation", "verified_source_artifact",
                          "verified_publication"):
            if preferred in qualities:
                return preferred
        return qualities[0]
    return max(non_auth, key=lambda q: _EVIDENCE_QUALITY_RANK.get(q, 1))


def _aggregate_input_entries(source, revision_id, members, *, role=None,
                             subject=None, game_id=None, player_id=None,
                             extra_labels=(), include_components=True, extra=None):
    """Aggregate row/event provenance members into one source input entry."""
    members = [item for item in (members or ()) if isinstance(item, dict)]
    if not members:
        return None
    available_items = [item for item in members
                       if item.get("availableAt") not in (None, "")]
    max_item = (max(available_items,
                    key=lambda item: replay.parse_timestamp(item["availableAt"]))
                if available_items else None)
    max_available = max_item.get("availableAt") if max_item else None
    worst_quality = _worst_quality(members)
    any_missing = len(available_items) != len(members)
    any_date_only = any(bool(item.get("dateOnly")) for item in members)
    quality_map = {item.get("evidenceQuality") for item in members}
    labels = []
    for item in members:
        for label in item.get("approximationLabels") or ():
            if label not in labels:
                labels.append(label)
    if len(quality_map) > 1:
        labels.append("MIXED_INPUT_EVIDENCE_QUALITY")
    if any_missing:
        labels.append("MISSING_AVAILABILITY_IN_AGGREGATE_INPUT")
    for label in extra_labels or ():
        if label not in labels:
            labels.append(label)
    # If the aggregate is non-authoritative because of a date-level member,
    # normalize conservatively with dateOnly=True so the diagnostic cohort tag
    # is explicit.  Unknown/missing members keep quality unknown.
    entry_quality = worst_quality
    date_only_flag = (worst_quality == "date_level_approximation" and any_date_only)
    if worst_quality in replay.AUTHORITATIVE_INPUT_EVIDENCE_QUALITIES and any_date_only:
        worst_quality = "date_level_approximation"
        entry_quality = worst_quality
        date_only_flag = True
    if any_missing and worst_quality in replay.AUTHORITATIVE_INPUT_EVIDENCE_QUALITIES:
        entry_quality = "unknown"
    aggregate = _make_input_entry(
        source, revision_id, max_available, quality=entry_quality,
        date_only=date_only_flag, role=role, subject=subject, game_id=game_id,
        player_id=player_id, extra_labels=labels,
        extra={
            "componentCount": len(members),
            "componentRevisionIdsSha256": replay.canonical_sha256(
                sorted(str(item.get("revisionId")) for item in members)),
            "minAvailableAt": (min((item["availableAt"] for item in available_items),
                                   key=lambda value: replay.parse_timestamp(value))
                               if available_items else None),
            "maxAvailableAt": max_available,
            "missingTimestampComponentCount": len(members) - len(available_items),
            "worstComponentEvidenceQuality": worst_quality,
            "aggregateAuthoritative": bool(
                len(available_items) == len(members)
                and all(item.get("authoritative") for item in members)
                and entry_quality in replay.AUTHORITATIVE_INPUT_EVIDENCE_QUALITIES),
            **(extra or {}),
        })
    if include_components:
        aggregate["components"] = [
            {
                "revisionId": item.get("revisionId"),
                "source": item.get("source"),
                "availableAt": item.get("availableAt"),
                "knownFrom": item.get("knownFrom"),
                "dateOnly": bool(item.get("dateOnly")),
                "evidenceQuality": item.get("evidenceQuality"),
                "authoritative": bool(item.get("authoritative")),
                "diagnosticOnly": bool(item.get("diagnosticOnly")),
                "approximationLabels": list(item.get("approximationLabels") or []),
            } for item in sorted(members, key=lambda item: str(item.get("revisionId")))
        ]
    # Keep the aggregate authoritative flag only when every component is
    # authoritative and has an explicit timestamp.
    aggregate["authoritative"] = bool(
        aggregate.get("authoritative") and aggregate["aggregateAuthoritative"])
    aggregate["diagnosticOnly"] = not aggregate["authoritative"]
    if not aggregate["authoritative"] and not aggregate.get("cohortTag"):
        aggregate["cohortTag"] = ("diagnostic_date_level_approximation"
                                  if any_date_only else "diagnostic_non_authoritative")
    return aggregate


def _availability_summary_for_rows(rows, *, fallback_field="date"):
    """Summarize max availability / worst quality for a set of rows."""
    entries = []
    row_list = list(rows or ())
    for row in row_list:
        if not isinstance(row, dict):
            continue
        raw, available, quality, date_only = _row_availability_values(
            row, fallback_date=str(row.get(fallback_field) or "")[:10] or None)
        rev_id = _row_revision_identity(
            "prefix_rows", row,
            known_from_raw=row.get("_known_from", row.get("known_from",
                                                         row.get("knownFrom"))),
            known_until_raw=row.get("_known_until", row.get("known_until",
                                                           row.get("knownUntil"))),
            kind="prefix_row")
        entries.append(_make_input_entry(
            "prefix_rows", rev_id, raw, quality=quality, date_only=date_only,
            role="hmm_prefix_fit_input"))
    if not entries:
        return {
            "rowCount": 0, "maxInputAvailability": None,
            "evidenceQuality": "unknown", "authoritative": False,
            "diagnosticOnly": True,
            "approximationLabels": ["NO_PREFIX_HISTORY_ROWS"],
            "revisionDigest": replay.canonical_sha256([]),
            "missingTimestampCount": 0,
        }
    max_entry = max((item for item in entries if item.get("availableAt")),
                    key=lambda item: replay.parse_timestamp(item["availableAt"]),
                    default=None)
    worst = _worst_quality(entries)
    missing = sum(1 for item in entries
                  if item.get("evidenceQuality") == "unknown"
                  and item.get("availableAt") is None)
    labels = sorted({label for item in entries
                     for label in (item.get("approximationLabels") or [])})
    authoritative = bool(
        all(item.get("authoritative") for item in entries)
        and len(entries) == len(row_list))
    return {
        "rowCount": len(entries),
        "maxInputAvailability": max_entry.get("availableAt") if max_entry else None,
        "evidenceQuality": worst,
        "authoritative": authoritative,
        "diagnosticOnly": not authoritative,
        "approximationLabels": labels,
        "revisionDigest": replay.canonical_sha256(
            sorted((item["revisionId"], item.get("availableAt"),
                    item.get("evidenceQuality")) for item in entries)),
        "missingTimestampCount": missing,
    }


def _decode_feature_body(body):
    if isinstance(body, dict):
        return dict(body)
    try:
        return replay.unpack(body)
    except Exception:
        return json.loads(body)


# ---------------------------------------------------------------------------
# C25 training-label source binding helpers
def _c25_norm_key(key):
    return "".join(ch for ch in str(key).lower() if ch.isalnum())


_C25_FIXTURE_MARKER_KEYS_NORM = frozenset(
    _c25_norm_key(key) for key in _C25_FIXTURE_MARKER_KEYS)
_C25_FIXTURE_IDENTITY_KEYS_NORM = frozenset(
    _c25_norm_key(key) for key in _C25_FIXTURE_IDENTITY_KEYS)
_C25_REAL_KEYS_NORM = frozenset({
    "realevidence", "evidencekind", "declaredevidencekind"})


def c25_collect_fixture_markers(document, *, root_label="source",
                                max_depth=5):
    """Return deterministic explicit fixture/synthetic marker labels.

    Scans explicit marker keys and identity/source/version values.  This is a
    C25 leaf helper so the track can be tested before C02's shared
    ``ml_evidence_kind`` module is merged; the marker vocabulary matches the
    C02 contract.  Explicit false flags are ignored (except
    ``realEvidence=False`` which is a non-real claim).  Real absence of
    markers is not proof of real evidence.
    """
    markers = []
    identity_keys = _C25_FIXTURE_IDENTITY_KEYS_NORM
    marker_keys = _C25_FIXTURE_MARKER_KEYS_NORM
    real_keys = _C25_REAL_KEYS_NORM

    def add(label):
        if label not in markers:
            markers.append(label)

    def scan(value, path, depth):
        if depth > max_depth:
            return
        if isinstance(value, dict):
            for key in sorted(value, key=lambda item: str(item)):
                item = value[key]
                normalized = _c25_norm_key(key)
                child = f"{path}.{key}"
                if normalized in marker_keys or normalized in real_keys:
                    if isinstance(item, bool):
                        if normalized in real_keys:
                            if normalized != "realevidence" or item is False:
                                add(child)
                        elif item is True:
                            add(child)
                    elif isinstance(item, str):
                        text = item.strip().lower()
                        if text in ("true", "yes", "1"):
                            add(child)
                        elif text and any(
                                token in text for token in _C25_FIXTURE_TOKENS):
                            add(child)
                        elif text in ("contract_fixture", "contractfixture",
                                      "diagnostic_fixture", "diagnostic",
                                      "unverified_real_claim"):
                            add(child)
                    elif item is True:
                        add(child)
                if normalized in identity_keys and isinstance(item, str):
                    text = item.strip().lower()
                    if any(token in text for token in _C25_FIXTURE_TOKENS):
                        add(f"{child}:value")
                if isinstance(item, (dict, list, tuple)):
                    scan(item, child, depth + 1)
        elif isinstance(value, (list, tuple)):
            for index, item in enumerate(value[:64]):
                if isinstance(item, (dict, list, tuple)):
                    scan(item, f"{path}[{index}]", depth + 1)

    scan(document, root_label, 0)
    return sorted(markers)


def _c25_is_fixture_markers(markers):
    return bool(markers)


def c25_outcome_payload(outcome):
    """Canonical outcome label payload (excludes revision/binding metadata)."""
    if not isinstance(outcome, dict):
        return None
    payload = {}
    for key in _C25_OUTCOME_PAYLOAD_KEYS:
        if key in outcome:
            payload[key] = copy.deepcopy(outcome[key])
    return payload


def c25_outcome_payload_sha256(outcome):
    return replay.canonical_sha256(c25_outcome_payload(outcome))


def c25_scoring_identity(scoring_weights):
    if scoring_weights is None:
        return {
            "scoringEvaluated": False,
            "scoringVersion": None,
            "scoringWeights": None,
            "scoringWeightsSha256": None,
        }
    weights = dict(scoring_weights)
    return {
        "scoringEvaluated": True,
        "scoringVersion": model_module.scoring_version(weights),
        "scoringWeights": weights,
        "scoringWeightsSha256": replay.canonical_sha256(weights),
    }


def c25_label_value(outcome, scoring_weights):
    """Compute canonical scoring/evidence label fields for one outcome."""
    if not isinstance(outcome, dict):
        return {
            "labelStatus": "unavailable", "labelValue": None,
            "resultState": None, "gradeAvailability": None,
            "scoringEvidenceStatus": None, "scoringReason": None,
            "disciplineVerified": None,
        }
    if scoring_weights is not None:
        classification = grading_evidence.ml_outcome_classification(
            outcome, dict(scoring_weights))
        summary = grading_evidence.evidence_summary(classification)
        if grading_evidence.is_authoritative_played(classification):
            status = "authoritative"
            value = summary.get("authoritativeFpts")
        elif grading_evidence.is_provisional_played(classification):
            status = "provisional"
            value = summary.get("provisionalFpts")
        elif classification.get("resultState") == "verified_dnp":
            status = "excluded_nonappearance"
            value = None
        elif classification.get("resultState") in (
                "unknown_incomplete", "corrupt_contradictory"):
            status = "pending"
            value = None
        else:
            status = "unavailable"
            value = None
        return {
            "labelStatus": status,
            "labelValue": (float(value) if value is not None else None),
            "resultState": classification.get("resultState"),
            "gradeAvailability": summary.get("gradeAvailability"),
            "scoringEvidenceStatus": summary.get("scoringEvidenceStatus"),
            "scoringReason": summary.get("scoringReason"),
            "disciplineVerified": summary.get("disciplineVerified"),
        }
    # Without exact scoring weights we still keep the shared classifier's
    # result-state fields; labelValue is intentionally None (not asserted).
    classification = grading_evidence.ml_outcome_classification(outcome, {})
    summary = grading_evidence.evidence_summary(classification)
    return {
        "labelStatus": (
            "played_unscored" if outcome.get("playedVerified") else
            ("excluded_nonappearance"
             if classification.get("resultState") == "verified_dnp"
             else "unavailable")),
        "labelValue": None,
        "resultState": classification.get("resultState"),
        "gradeAvailability": summary.get("gradeAvailability"),
        "scoringEvidenceStatus": summary.get("scoringEvidenceStatus"),
        "scoringReason": summary.get("scoringReason"),
        "disciplineVerified": summary.get("disciplineVerified"),
    }


def c25_validate_revision_fields(source_table, body, *, known_from_raw=None,
                                 known_until_raw=None, game_id=None,
                                 player_id=None, target_date=None,
                                 source_issues=None):
    """Validate one retained revision body/metadata independently.

    Returns a structured result with ``issues`` (precise reason codes),
    canonical ``sourceObservationId``, ``bodySha256`` and ``revisionId``.
    """
    issues = list(source_issues or [])
    if not isinstance(body, dict):
        issues.append("revision_body_not_mapping")
        body = {}
    target_day = str(target_date or body.get("date") or "")[:10]
    game = str(game_id if game_id is not None else body.get("game") or "")
    player = str(player_id if player_id is not None else body.get("player") or "")
    if not game or not player or not target_day:
        issues.append("missing_revision_identity")
    for field, expected in (("game", game), ("player", player),
                            ("date", target_day)):
        if field in body and body.get(field) not in (None, ""):
            actual = str(body.get(field))
            if field == "date":
                actual = actual[:10]
            if actual != expected:
                issues.append(f"revision_row_identity_mismatch:{field}")
    if source_table not in TRAINING_LABEL_SOURCE_TABLES:
        issues.append(f"unsupported_training_label_source_table:{source_table}")
    known_from = None
    date_only = False
    quality = "unknown"
    authoritative = False
    if known_from_raw not in (None, ""):
        if replay._is_date_only_cutoff(known_from_raw):
            resolved = replay.resolve_cutoff(
                str(known_from_raw), label="known_from")
            known_from = resolved["latestAllowedInputAvailability"]
            date_only = True
            quality = "date_level_approximation"
            issues.append("date_only_revision_timestamp")
        else:
            try:
                known_from = replay.canonical_timestamp(
                    known_from_raw, label="known_from")
                quality = "recorded_observation"
                authoritative = True
            except (TypeError, ValueError):
                issues.append("invalid_known_from_timestamp")
    else:
        if target_day:
            resolved = replay.resolve_cutoff(target_day, label="date_fallback")
            known_from = resolved["latestAllowedInputAvailability"]
        date_only = True
        quality = "date_level_approximation"
        issues.append("missing_recorded_known_from")
    if known_from and target_day and not date_only:
        try:
            if (date.fromisoformat(str(known_from)[:10])
                    < date.fromisoformat(target_day)):
                issues.append("known_from_before_target_date")
        except ValueError:
            issues.append("invalid_target_or_known_from_date")
    known_until = None
    if known_until_raw not in (None, ""):
        if replay._is_date_only_cutoff(known_until_raw):
            try:
                known_until = replay.resolve_cutoff(
                    str(known_until_raw), label="known_until"
                )["latestAllowedInputAvailability"]
            except (TypeError, ValueError):
                issues.append("invalid_known_until_timestamp")
        else:
            try:
                known_until = replay.canonical_timestamp(
                    known_until_raw, label="known_until")
            except (TypeError, ValueError):
                issues.append("invalid_known_until_timestamp")
    if known_from and known_until:
        try:
            if replay.parse_timestamp(known_until) <= replay.parse_timestamp(
                    known_from):
                issues.append("invalid_known_until_interval")
        except (TypeError, ValueError):
            issues.append("invalid_known_until_interval")
    if issues:
        authoritative = False
        quality = "date_level_approximation" if date_only else "unknown"
    body_sha = replay.canonical_sha256(body)
    revision_id = _row_revision_identity(
        source_table, body, known_from_raw=known_from_raw,
        known_until_raw=known_until_raw, kind="outcome_revision")
    observation_id = f"{source_table}:{replay.canonical_sha256([source_table, game, player, target_day, body_sha, known_from_raw or '', known_until_raw or ''])}"
    return {
        "sourceTable": source_table,
        "gameId": game, "playerId": player, "targetDate": target_day,
        "bodySha256": body_sha,
        "revisionId": revision_id,
        "sourceObservationId": observation_id,
        "knownFrom": known_from,
        "knownUntil": known_until,
        "knownFromRaw": known_from_raw,
        "knownUntilRaw": known_until_raw,
        "dateOnly": bool(date_only),
        "evidenceQuality": quality,
        "authoritative": bool(authoritative and not issues),
        "diagnosticOnly": bool(not authoritative or issues),
        "issues": sorted(set(issues)),
    }


def _c25_revision_source_entry(rev, *, computed_label=None):
    availability = rev.get("availability") or {}
    entry = {
        "sourceContractVersion": TRAINING_LABEL_SOURCE_CONTRACT_VERSION,
        "sourceTable": rev.get("sourceTable"),
        "revisionId": rev.get("revisionId"),
        "sourceObservationId": rev.get("sourceObservationId"),
        "revisionBodySha256": rev.get("bodySha256"),
        "rowBody": copy.deepcopy(rev.get("body") or {}),
        "gameId": rev.get("gameId"),
        "playerId": rev.get("playerId"),
        "targetDate": rev.get("targetDate"),
        "outcomeId": rev.get("outcomeId"),
        "knownFromRaw": rev.get("knownFromRaw"),
        "knownUntilRaw": rev.get("knownUntilRaw"),
        "knownFrom": availability.get("knownFrom", availability.get("availableAt")),
        "availableAt": availability.get("availableAt"),
        "knownUntil": rev.get("knownUntil"),
        "dateOnly": bool(availability.get("dateOnly")),
        "evidenceQuality": availability.get("evidenceQuality"),
        "authoritative": bool(availability.get("authoritative"))
        and not bool(rev.get("sourceIssues")),
        "diagnosticOnly": bool(availability.get("diagnosticOnly"))
        or bool(rev.get("sourceIssues")),
        "approximationLabels": list(
            availability.get("approximationLabels") or []),
        "cohortTag": availability.get("cohortTag"),
        "current": bool(rev.get("current")),
        "status": rev.get("status"),
        "playedVerified": bool(rev.get("playedVerified")),
        "sourceIssues": list(rev.get("sourceIssues") or []),
        "rowFixtureMarkers": list(rev.get("rowFixtureMarkers") or []),
    }
    if rev.get("sourceRowBytesSha256") is not None:
        entry["sourceRowBytesSha256"] = rev.get("sourceRowBytesSha256")
    if computed_label is not None:
        entry.update(computed_label)
    return entry


def c25_source_manifest_digest(entries):
    return replay.canonical_sha256(sorted(
        (str(item.get("sourceTable")), str(item.get("revisionId")),
         str(item.get("sourceObservationId")), str(item.get("revisionBodySha256")),
         str(item.get("gameId")), str(item.get("playerId")),
         str(item.get("targetDate")), item.get("availableAt"),
         item.get("knownUntil"), bool(item.get("authoritative")),
         item.get("evidenceQuality"))
        for item in (entries or ())))


_C25_SOURCE_COMPARE_KEYS = (
    "sourceTable", "revisionId", "sourceObservationId",
    "revisionBodySha256", "sourceRowBytesSha256", "gameId", "playerId",
    "targetDate", "knownFromRaw", "knownUntilRaw", "knownFrom",
    "availableAt", "knownUntil", "dateOnly", "evidenceQuality",
    "authoritative", "diagnosticOnly", "current", "status",
    "playedVerified", "outcomeId",
)


def _c25_independent_source_entries(source):
    """Resolve fresh entries from an independent retained SQLite source.

    Returns ``(entries_by_revision, basis, reasons)``.  Caller mappings,
    serialized manifests, in-memory row stores and non-SQLite adapters are
    never independent: they return no entries with an explicit reason.
    """
    if isinstance(source, OutcomeRevisionStore):
        if isinstance(getattr(source, "retained_connection", None),
                      sqlite3.Connection):
            return _c25_independent_source_entries(source.retained_connection)
        retained = getattr(source, "retained_source", None)
        if isinstance(retained, OutcomeRevisionStore):
            retained = getattr(retained, "retained_connection", None)
        if isinstance(retained, sqlite3.Connection):
            return _c25_independent_source_entries(retained)
        basis = str(getattr(source, "source_basis", "") or "unbound_source_store")
        return None, None, [f"source_not_independent:{basis}"]
    if isinstance(source, sqlite3.Connection):
        try:
            table_rows = source.execute(
                "SELECT name FROM sqlite_master WHERE type IN ('table','view')"
            ).fetchall()
            tables = {str(row[0]) for row in table_rows}
        except Exception as error:
            return None, None, [
                f"source_unavailable:retained_database_unreadable:{str(error)[:200]}"]
        if not ({"appearances", "appearance_revisions"} & tables):
            return None, None, [
                "source_unavailable:retained_database_tables_missing"]
        try:
            revisions = collect_outcome_revisions(source)
        except Exception as error:
            return None, None, [
                f"source_unavailable:retained_database_read_error:{str(error)[:200]}"]
        entries = {
            str(rev["revisionId"]): _c25_revision_source_entry(rev)
            for rev in revisions}
        return entries, "retained_sqlite_database", []
    if isinstance(source, dict):
        if source.get("manifestVersion") == TRAINING_LABEL_SOURCE_MANIFEST_VERSION:
            return None, None, ["source_not_independent:caller_supplied_manifest"]
        return None, None, ["source_not_independent:caller_mapping"]
    if isinstance(source, (list, tuple)):
        return None, None, ["source_not_independent:caller_rows"]
    return None, None, [
        f"source_not_independent:unsupported_source_type:{type(source).__name__}"]


def _c25_compare_source_entries(expected_entries, actual_entries,
                                *, missing_code, mismatch_code,
                                context):
    """Compare frozen entries against freshly resolved retained entries."""
    issues = []
    for entry in expected_entries:
        revision_id = str(entry.get("revisionId"))
        actual = actual_entries.get(revision_id)
        if actual is None:
            issues.append((missing_code, {
                "revisionId": revision_id,
                "message": f"{context}: revision {revision_id} not found in "
                           "retained source"}))
            continue
        for key in _C25_SOURCE_COMPARE_KEYS:
            if key not in actual:
                continue
            if key == "sourceRowBytesSha256" and actual.get(key) in (None, ""):
                continue
            if key == "sourceRowBytesSha256" and entry.get(key) in (None, ""):
                # Historical snapshots before D02 lacked raw-byte digests;
                # canonical body hash still binds the row content.
                continue
            if actual.get(key) != entry.get(key):
                issues.append((mismatch_code, {
                    "revisionId": revision_id, "key": key,
                    "message": f"{context}: revision {revision_id} {key} "
                               f"disagrees with retained source"}))
    return issues


def _c25_source_verifier_outcome(verdict):
    """Normalize a trusted verifier verdict into (verified_bool, reason)."""
    if isinstance(verdict, dict):
        if "verified" not in verdict:
            return False, "verifier_verdict_missing_verified_flag"
        verified = verdict.get("verified")
        if isinstance(verified, bool):
            return verified, (None if verified else str(
                verdict.get("reason") or "source verifier rejected record"))
        return False, "verifier_verdict_verified_not_boolean"
    if isinstance(verdict, bool):
        return verdict, (None if verdict else "source verifier rejected record")
    return False, "verifier_verdict_invalid"


def _c25_authority_reasons_for_store(store):
    reasons = list(getattr(store, "authority_reasons", None) or [])
    if not getattr(store, "authority_eligible", False) and not reasons:
        reasons = ["unbound_or_unverified_source"]
    return sorted(set(reasons))


def build_training_label_source_manifest(source=None, *, verified=True,
                                         evidence_kind=None,
                                         generated_at_utc=None):
    """Build a compact frozen source manifest from a revision store.

    Structural validation is independent of authority.  A manifest built from
    a retained SQLite revision database records that verification basis; a
    manifest built from caller mappings/in-memory rows records
    ``verification.verified=False`` and ``authorityBasis=unbound_structural_only``
    regardless of the caller's ``verified`` argument.
    """
    if isinstance(source, sqlite3.Connection):
        store = OutcomeRevisionStore(source)
    elif isinstance(source, OutcomeRevisionStore):
        store = source
    elif isinstance(source, dict) and source.get(
            "manifestVersion") == TRAINING_LABEL_SOURCE_MANIFEST_VERSION:
        store = OutcomeRevisionStore(source)
    else:
        store = OutcomeRevisionStore(source)
    entries = []
    for rev in sorted(store.all_revisions(), key=lambda item: (
            item["targetDate"], item["gameId"], item["playerId"],
            item["revisionId"])):
        entries.append(_c25_revision_source_entry(rev))
    markers = sorted(set(store.source_fixture_markers) | {
        marker for rev in store.all_revisions()
        for marker in (rev.get("rowFixtureMarkers") or [])})
    retained_database_basis = bool(
        isinstance(getattr(store, "retained_connection", None),
                   sqlite3.Connection)
        and store.source_basis == "retained_sqlite_database")
    manifest_evidence_kind = (
        evidence_kind or store.source_evidence_kind
        or ("synthetic_fixture" if markers else
            ("real" if retained_database_basis else
             "unverified_unbound_source")))
    fixture_kind = bool(
        markers or manifest_evidence_kind in (
            "synthetic_fixture", "contract_fixture", "diagnostic_fixture",
            "diagnostic"))
    external_verified = bool(
        verified and retained_database_basis and not fixture_kind
        and not store.source_fixture_markers)
    authority_basis = (
        "retained_sqlite_source_verified" if external_verified else
        ("fixture_structural_only" if fixture_kind
         else "unbound_structural_only"))
    verification = {
        "verified": external_verified,
        "method": (
            "direct_retained_outcome_revision_database"
            if external_verified else "unbound_structural_manifest_only"),
        "sourceContractVersion": TRAINING_LABEL_SOURCE_CONTRACT_VERSION,
        "externalVerificationVersion":
            TRAINING_LABEL_EXTERNAL_VERIFICATION_VERSION,
        "sourceBasis": (
            "retained_sqlite_database" if retained_database_basis
            else getattr(store, "source_basis", "unbound_in_memory_source")),
        "externalVerified": bool(external_verified),
        "storeDigest": store.digest,
    }
    if not external_verified:
        verification["callerClaimedVerified"] = bool(verified)
        verification["reasons"] = sorted(set(
            ["fixture_source_manifest_diagnostic_only"] if fixture_kind
            else _c25_authority_reasons_for_store(store) or [
                "unbound_in_memory_source"]))
    manifest = {
        "manifestVersion": TRAINING_LABEL_SOURCE_MANIFEST_VERSION,
        "sourceContractVersion": TRAINING_LABEL_SOURCE_CONTRACT_VERSION,
        "sourceKind": "frozen_training_label_source_manifest",
        "evidenceKind": manifest_evidence_kind,
        "authorityBasis": authority_basis,
        "diagnosticOnly": bool(not external_verified),
        "syntheticOnly": bool(fixture_kind),
        "notRealEvidence": bool(fixture_kind),
        "contractFixtureOnly": bool(
            manifest_evidence_kind == "contract_fixture"),
        "fixtureMarkers": markers,
        "generatedAtUtc": generated_at_utc,
        "storeDigest": store.digest,
        "sourceObservationCount": len(entries),
        "entries": entries,
        "verification": verification,
    }
    manifest["sourceManifestSha256"] = replay.canonical_sha256({
        key: value for key, value in manifest.items()
        if key != "sourceManifestSha256"})
    return manifest


def validate_training_label_source_manifest(manifest, *, source=None,
                                            verifier=None,
                                            require_verified=True):
    """Validate a frozen training-label source manifest.

    Structural validation (version, hash, entry identities, duplicates) is
    reported separately from authority.  Authority additionally requires an
    independent retained SQLite source or a trusted verifier that checks the
    retained record; a caller mapping, its own ``verification.verified`` field
    and a comparison against itself, a clone or duplicate content are never
    sufficient.  Strict mode always returns an explicit failed/successful
    ``externalVerification`` outcome.
    """
    structural_issues = []
    verification_issues = []
    if not isinstance(manifest, dict):
        return {
            "valid": False, "structuralValid": False,
            "authoritative": False, "diagnosticOnly": True,
            "issues": [{"code": "source_manifest_not_mapping",
                        "message": "source manifest must be a mapping"}],
            "reasons": ["source_manifest_not_mapping"],
            "authorityReasons": ["source_manifest_not_mapping"],
            "entries": [], "entryCount": 0,
            "externalVerified": False,
            "externalVerification": {
                "version": TRAINING_LABEL_EXTERNAL_VERIFICATION_VERSION,
                "required": bool(require_verified),
                "performed": False, "verified": False,
                "outcome": "failed" if require_verified else "not_performed",
                "method": None,
                "reasons": ["source_manifest_not_mapping"]},
        }
    if manifest.get("manifestVersion") != TRAINING_LABEL_SOURCE_MANIFEST_VERSION:
        structural_issues.append({
            "code": "incompatible_source_manifest_version",
            "message": f"unsupported source manifest version "
                       f"{manifest.get('manifestVersion')!r}"})
    if manifest.get("sourceContractVersion") != TRAINING_LABEL_SOURCE_CONTRACT_VERSION:
        structural_issues.append({
            "code": "incompatible_source_contract_version",
            "message": "source manifest contract version mismatch"})
    supplied_sha = manifest.get("sourceManifestSha256")
    recomputed_sha = replay.canonical_sha256({
        key: value for key, value in manifest.items()
        if key != "sourceManifestSha256"})
    if supplied_sha != recomputed_sha:
        structural_issues.append({
            "code": "source_manifest_hash_mismatch",
            "message": "source manifest hash disagrees with its canonical body"})
    entries = manifest.get("entries")
    if not isinstance(entries, list):
        structural_issues.append({
            "code": "source_manifest_entries_missing",
            "message": "source manifest entries must be a list"})
        entries = []
    if int(manifest.get("sourceObservationCount", -1)) != len(entries):
        structural_issues.append({
            "code": "source_manifest_observation_count_mismatch",
            "message": "sourceObservationCount disagrees with entries"})
    seen_revision_ids = set()
    seen_outcome_ids = set()
    seen_observation_ids = set()
    validated_entries = []
    for index, raw in enumerate(entries):
        if not isinstance(raw, dict):
            structural_issues.append({
                "code": "source_manifest_entry_malformed",
                "message": f"entry {index} is not a mapping"})
            continue
        row_body = raw.get("rowBody")
        if not isinstance(row_body, dict):
            structural_issues.append({
                "code": "source_manifest_row_body_missing",
                "message": f"entry {index} lacks rowBody"})
            row_body = {}
        validation = c25_validate_revision_fields(
            str(raw.get("sourceTable")),
            row_body,
            known_from_raw=raw.get("knownFromRaw"),
            known_until_raw=raw.get("knownUntilRaw"),
            game_id=raw.get("gameId"), player_id=raw.get("playerId"),
            target_date=raw.get("targetDate"))
        if validation["issues"]:
            structural_issues.append({
                "code": "source_manifest_entry_invalid",
                "message": f"entry {index} ({raw.get('revisionId')}) invalid: "
                           f"{','.join(validation['issues'])}",
                "details": validation["issues"]})
        for field, raw_key, canonical_key in (
                ("revisionId", "revisionId", "revisionId"),
                ("sourceObservationId", "sourceObservationId",
                 "sourceObservationId"),
                ("bodySha256", "revisionBodySha256", "bodySha256")):
            if raw.get(raw_key) != validation[canonical_key]:
                structural_issues.append({
                    "code": f"source_manifest_{field}_mismatch",
                    "message": f"entry {index} {raw_key} disagrees with "
                               f"canonical row/metadata identity"})
        if raw.get("outcomeId") != outcome_id(
                validation["targetDate"], validation["gameId"],
                validation["playerId"]):
            structural_issues.append({
                "code": "source_manifest_outcome_identity_mismatch",
                "message": f"entry {index} outcomeId disagrees with key"})
        if validation["revisionId"] in seen_revision_ids:
            structural_issues.append({
                "code": "duplicate_source_manifest_revision",
                "message": f"duplicate revisionId {validation['revisionId']}"})
        seen_revision_ids.add(validation["revisionId"])
        if validation["sourceObservationId"] in seen_observation_ids:
            structural_issues.append({
                "code": "duplicate_source_observation",
                "message": f"duplicate sourceObservationId "
                           f"{validation['sourceObservationId']}"})
        seen_observation_ids.add(validation["sourceObservationId"])
        if raw.get("outcomeId") in seen_outcome_ids:
            structural_issues.append({
                "code": "duplicate_source_manifest_outcome",
                "message": f"duplicate outcomeId {raw.get('outcomeId')}"})
        seen_outcome_ids.add(raw.get("outcomeId"))
        if raw.get("authoritative") is True and (
                validation["issues"] or not validation["authoritative"]):
            structural_issues.append({
                "code": "source_manifest_authority_inconsistent",
                "message": f"entry {index} claims authority without valid "
                           "recorded source metadata"})
        validated_entries.append(raw)
    recomputed_store_digest = replay.canonical_sha256(sorted(
        (str(item.get("targetDate")), str(item.get("gameId")),
         str(item.get("playerId")), str(item.get("revisionId")),
         bool(item.get("current")), item.get("knownUntil"),
         (item.get("availableAt") or item.get("knownFrom")),
         item.get("evidenceQuality"), item.get("revisionBodySha256"),
         item.get("status"), bool(item.get("playedVerified")),
         item.get("sourceObservationId"),
         tuple(item.get("sourceIssues") or ()))
        for item in validated_entries))
    verification = manifest.get("verification") or {}
    if verification.get("sourceContractVersion") not in (
            None, TRAINING_LABEL_SOURCE_CONTRACT_VERSION):
        structural_issues.append({
            "code": "source_manifest_verification_contract_mismatch",
            "message": "source manifest verification contract mismatch"})
    if verification.get("storeDigest") not in (None, ""):
        if verification.get("storeDigest") != manifest.get("storeDigest"):
            structural_issues.append({
                "code": "source_manifest_store_digest_mismatch",
                "message": "source manifest verification storeDigest "
                           "disagrees with manifest"})
    if manifest.get("storeDigest") not in (None, "", recomputed_store_digest):
        if source is not None:
            structural_issues.append({
                "code": "source_manifest_store_digest_mismatch",
                "message": "manifest storeDigest disagrees with entries"})
    markers = list(manifest.get("fixtureMarkers") or []) + (
        c25_collect_fixture_markers(manifest, root_label="sourceManifest")
        if manifest.get("evidenceKind") in (None, "real") else [])
    evidence_kind = str(manifest.get("evidenceKind") or "unspecified").casefold()
    unbound_kind = bool(evidence_kind in (
        "diagnostic_unbound_source", "unverified_unbound_source",
        "unverified_source", "unbound_source"))
    fixture_kind = bool(
        markers or manifest.get("syntheticOnly") or manifest.get("notRealEvidence")
        or manifest.get("contractFixtureOnly")
        or evidence_kind in ("synthetic_fixture", "contract_fixture",
                             "diagnostic_fixture", "diagnostic"))
    authority_reasons = []
    if fixture_kind:
        verification_issues.append({
            "code": "fixture_source_manifest_diagnostic_only",
            "message": "fixture/diagnostic source manifest cannot confer real "
                       "training-label authority"})
        authority_reasons.append("fixture_source_manifest_diagnostic_only")
    if unbound_kind:
        authority_reasons.append("source_manifest_unbound_source")
    authority_basis = str(manifest.get("authorityBasis") or "")
    if authority_basis == "unbound_structural_only":
        authority_reasons.append("source_manifest_unbound_structural_only")
    if not bool(verification.get("verified")):
        authority_reasons.append("source_manifest_verification_flag_false")

    # ------------------------------------------------------------------
    # Independent external verification (separate from structural checks).
    external_verified = False
    external_performed = False
    external_methods = []
    external_reasons = []
    source_hard_failure = False
    source_ok = False
    verifier_ok = False
    verifier_failed = False
    if source is not None:
        external_performed = True
        if isinstance(source, dict) and source.get(
                "manifestVersion") == TRAINING_LABEL_SOURCE_MANIFEST_VERSION:
            same_content = bool(
                source is manifest
                or source.get("sourceManifestSha256") == manifest.get(
                    "sourceManifestSha256")
                or source.get("entries") == entries)
            code = ("source_manifest_comparison_not_independent"
                    if same_content else
                    "source_manifest_source_not_independent")
            external_reasons.append(code)
            if verifier is None:
                verification_issues.append({
                    "code": code,
                    "message": ("source manifest cannot be verified by comparing "
                                "it against itself or duplicate manifest content")
                    if same_content else
                    ("caller-supplied source manifest is not an independent "
                     "retained source")})
        else:
            source_entries, basis, source_reasons = (
                _c25_independent_source_entries(source))
            if source_entries is None:
                external_reasons.extend(source_reasons)
                if any(str(item).startswith("source_unavailable:")
                       for item in source_reasons):
                    source_hard_failure = True
                    verification_issues.append({
                        "code": "source_verification_source_unavailable",
                        "message": "; ".join(source_reasons)[:500]})
                # Non-independent sources (caller mappings/stores) are
                # insufficient without a trusted verifier; not structural.
            else:
                compare_issues = _c25_compare_source_entries(
                    validated_entries, source_entries,
                    missing_code="source_manifest_revision_missing_in_retained_source",
                    mismatch_code="source_manifest_conflicts_with_retained_source",
                    context="source manifest")
                if compare_issues:
                    source_hard_failure = True
                    for code, details in compare_issues:
                        verification_issues.append({
                            "code": code,
                            "message": details["message"]})
                    external_reasons.append(
                        "source_manifest_conflicts_with_retained_source")
                else:
                    source_ok = True
                    external_methods.append(basis)
    if verifier is not None:
        external_performed = True
        if not callable(verifier):
            verifier_failed = True
            verification_issues.append({
                "code": "source_verifier_not_callable",
                "message": "source verifier must be callable"})
            external_reasons.append("source_verifier_not_callable")
        else:
            try:
                try:
                    verdict = verifier(
                        manifest=manifest, entries=validated_entries,
                        source=source)
                except TypeError:
                    verdict = verifier(manifest)
                verified_flag, rejection_reason = _c25_source_verifier_outcome(
                    verdict)
                if not verified_flag:
                    verifier_failed = True
                    verification_issues.append({
                        "code": "source_verifier_rejected",
                        "message": str(rejection_reason)[:500]})
                    external_reasons.append("source_verifier_rejected")
                else:
                    verifier_ok = True
                    external_methods.append("trusted_source_verifier")
            except Exception as error:
                verifier_failed = True
                verification_issues.append({
                    "code": "source_verifier_error",
                    "message": str(error)[:500]})
                external_reasons.append("source_verifier_error")
    external_verified = bool(
        (source_ok or verifier_ok)
        and not source_hard_failure and not verifier_failed
        and not fixture_kind)
    if not external_verified and not external_reasons:
        external_reasons.append(
            "source_manifest_external_verification_not_established")
    if require_verified and not external_verified:
        if not external_performed:
            verification_issues.append({
                "code": "source_manifest_external_verification_missing",
                "message": "source manifest lacks independent external "
                           "verification (retained DB or trusted verifier)"})
        elif not any(item["code"] in (
                "source_verifier_not_callable", "source_verifier_rejected",
                "source_verifier_error", "source_verification_source_unavailable",
                "source_manifest_conflicts_with_retained_source",
                "source_manifest_revision_missing_in_retained_source",
                "fixture_source_manifest_diagnostic_only")
                for item in verification_issues):
            verification_issues.append({
                "code": "source_manifest_external_verification_failed",
                "message": "source manifest external verification did not "
                           "verify an independent retained record"})
    issues = list(structural_issues) + list(verification_issues)
    valid = not issues
    structural_valid = not structural_issues
    authoritative = bool(
        valid and structural_valid and not fixture_kind and not unbound_kind
        and external_verified
        and authority_basis != "unbound_structural_only"
        and all(
            item.get("authoritative") is True
            and not item.get("dateOnly")
            and item.get("evidenceQuality") in
            replay.AUTHORITATIVE_INPUT_EVIDENCE_QUALITIES
            for item in validated_entries))
    if not authoritative and external_verified is False:
        authority_reasons.extend(external_reasons)
    if not authoritative:
        authority_reasons.append("source_manifest_not_authoritative")
    external_outcome = (
        "verified" if external_verified else
        ("failed" if (external_performed or require_verified or bool(
            verification.get("verified") is True)) else "not_performed"))
    external_verification = {
        "version": TRAINING_LABEL_EXTERNAL_VERIFICATION_VERSION,
        "required": bool(require_verified),
        "performed": bool(external_performed),
        "verified": bool(external_verified),
        "outcome": external_outcome,
        "method": "+".join(external_methods) if external_methods else None,
        "reasons": sorted(set(external_reasons)),
    }
    reasons = sorted({item["code"] for item in issues})
    return {
        "valid": valid,
        "structuralValid": structural_valid,
        "authoritative": authoritative,
        "diagnosticOnly": not authoritative,
        "evidenceKind": ("contract_fixture" if manifest.get("contractFixtureOnly")
                         else ("synthetic_fixture" if fixture_kind else
                               ("real" if authoritative else "unspecified"))),
        "fixtureMarkers": sorted(set(markers)),
        "sourceManifestSha256": supplied_sha,
        "storeDigest": manifest.get("storeDigest"),
        "entries": validated_entries,
        "entryCount": len(validated_entries),
        "externalVerified": bool(external_verified),
        "externalVerification": external_verification,
        "structuralIssues": structural_issues,
        "verificationIssues": verification_issues,
        "issues": issues,
        "reasons": reasons,
        "authorityReasons": sorted(set(authority_reasons)),
    }


def _c25_expected_snapshot_binding_entries(store, outcomes, *,
                                           scoring_weights=None,
                                           league=None, season=None):
    """Create source-binding entries for selected primary snapshot outcomes."""
    by_revision = {
        str(rev["revisionId"]): rev for rev in store.all_revisions()}
    scoring = c25_scoring_identity(scoring_weights)
    entries = []
    for oid in sorted(outcomes):
        outcome = outcomes[oid]
        revision_id = outcome.get("revisionId")
        rev = by_revision.get(str(revision_id))
        if rev is None:
            raise ValueError(
                f"training label outcome {oid!r} has no matching retained "
                "revision source record")
        computed = c25_label_value(
            outcome, scoring_weights) if scoring_weights is not None else None
        entry = _c25_revision_source_entry(rev, computed_label=computed)
        entry["outcomeId"] = oid
        entry["outcomePayloadSha256"] = c25_outcome_payload_sha256(outcome)
        entry["outcomePayloadDigestVersion"] = (
            TRAINING_LABEL_OUTCOME_DIGEST_VERSION)
        entry["scoringVersion"] = scoring["scoringVersion"]
        entry["scoringWeightsSha256"] = scoring["scoringWeightsSha256"]
        entry["scoringEvaluated"] = scoring["scoringEvaluated"]
        entry["leagueId"] = str(outcome.get("league") or league or "")
        entry["season"] = str(outcome.get("season") or season or "")
        entry["labelStatus"] = (computed or {}).get("labelStatus")
        entry["labelValue"] = (computed or {}).get("labelValue")
        entry["resultState"] = (computed or {}).get(
            "resultState", outcome.get("resultState"))
        entry["gradeAvailability"] = (computed or {}).get("gradeAvailability")
        entry["scoringEvidenceStatus"] = (computed or {}).get(
            "scoringEvidenceStatus")
        entry["disciplineVerified"] = (computed or {}).get(
            "disciplineVerified", outcome.get("disciplineVerified"))
        entry["sourceKind"] = ("verified_revision_store"
                               if entry["authoritative"] and not entry["dateOnly"]
                               else "diagnostic_source")
        entries.append(entry)
    return entries


def _c25_snapshot_core(snapshot):
    """Canonical hash input that binds membership, source and scoring."""
    binding = snapshot.get("sourceBinding") or {}
    entries = binding.get("entries") or []
    return {
        "snapshotVersion": snapshot.get("snapshotVersion"),
        "sourceContractVersion": snapshot.get("sourceContractVersion"),
        "revisionContractVersion": snapshot.get("revisionContractVersion"),
        "cutoffContractVersion": snapshot.get("cutoffContractVersion"),
        "fitInformationCutoff": snapshot.get("fitInformationCutoff"),
        "fitInformationCutoffBoundary": snapshot.get("fitInformationCutoffBoundary"),
        "fitInformationCutoffSemantics": snapshot.get("fitInformationCutoffSemantics"),
        "fitInformationCutoffDateOnly": snapshot.get("fitInformationCutoffDateOnly"),
        "fitInformationCutoffLatestIncludedDate": snapshot.get(
            "fitInformationCutoffLatestIncludedDate"),
        "latestAllowedInputAvailability": snapshot.get(
            "latestAllowedInputAvailability"),
        "sourceKind": snapshot.get("sourceKind"),
        "sourceEvidenceKind": snapshot.get("sourceEvidenceKind"),
        "sourceManifestSha256": binding.get("sourceManifestSha256"),
        "sourceEntriesSha256": c25_source_manifest_digest(entries),
        "memberOutcomeIds": list(binding.get("memberOutcomeIds") or []),
        "entryOutcomePayloadDigests": {
            str(item.get("outcomeId")): item.get("outcomePayloadSha256")
            for item in entries},
        "scoringVersion": snapshot.get("scoringVersion"),
        "scoringWeightsSha256": snapshot.get("scoringWeightsSha256"),
        "scoringEvaluated": snapshot.get("scoringEvaluated"),
        "leagueId": snapshot.get("leagueId"),
        "season": snapshot.get("season"),
        "outcomeSetSha256": snapshot.get("outcomeSetSha256"),
        "inputsSha256": snapshot.get("inputsSha256"),
    }


def c25_snapshot_sha256(snapshot):
    return replay.canonical_sha256(_c25_snapshot_core(snapshot))


def validate_training_label_snapshot(snapshot, *, fit_cutoff=None,
                                     training_cases=(),
                                     scoring_weights=None,
                                     source=None, verifier=None,
                                     require_authoritative=False,
                                     allow_diagnostic=True,
                                     expected_league=None,
                                     expected_season=None,
                                     context="training label snapshot"):
    """Independently validate a training-label snapshot before fit use.

    Recomputes snapshot membership/hash, each authoritative revision/body/
    source-observation identity, availability/quality/cutoff, scoring config
    and computed label value, scope identity, aggregate authority/max
    availability and optional training-case binding.  Caller-supplied values
    are never trusted; a rehashed self-summary with stale payload/source
    binding is rejected.  For filtered subset views (forest/counts manifest
    projection), the original full snapshot hash must still match the source
    binding and every retained outcome is re-validated against its entry.
    """
    issues = []

    def add(code, message, **details):
        item = {"code": code, "message": message}
        if details:
            item["details"] = details
        issues.append(item)

    if not isinstance(snapshot, dict):
        add("training_label_snapshot_not_mapping",
            f"{context}: snapshot must be a mapping")
        return {
            "valid": False, "authoritative": False, "diagnosticOnly": True,
            "issues": issues, "reasons": ["training_label_snapshot_not_mapping"],
        }
    snapshot_version = snapshot.get("snapshotVersion")
    if snapshot_version != TRAINING_LABEL_SNAPSHOT_VERSION:
        add("incompatible_training_label_snapshot_version",
            f"{context}: unsupported snapshotVersion {snapshot_version!r}")
    source_contract = snapshot.get("sourceContractVersion")
    if source_contract != TRAINING_LABEL_SOURCE_CONTRACT_VERSION:
        add("incompatible_training_label_source_contract",
            f"{context}: snapshot lacks compatible C25 source binding "
            f"(got {source_contract!r}; require "
            f"{TRAINING_LABEL_SOURCE_CONTRACT_VERSION!r})")
    binding = snapshot.get("sourceBinding")
    if not isinstance(binding, dict):
        add("missing_training_label_source_binding",
            f"{context}: snapshot sourceBinding is missing")
        binding = {}
    cutoff_res = None
    try:
        cutoff_res = replay.resolve_cutoff(
            fit_cutoff if fit_cutoff is not None
            else snapshot.get("fitInformationCutoff"),
            label=f"{context} fit cutoff")
    except (TypeError, ValueError) as error:
        add("invalid_training_label_snapshot_cutoff",
            f"{context}: invalid fit cutoff: {error}")
    if cutoff_res is not None:
        for key, expected in (
                ("fitInformationCutoff", cutoff_res["value"]),
                ("fitInformationCutoffBoundary", cutoff_res["boundary"]),
                ("fitInformationCutoffLatestIncludedDate",
                 cutoff_res["latestIncludedDate"]),
                ("latestAllowedInputAvailability",
                 cutoff_res["latestAllowedInputAvailability"])):
            actual = snapshot.get(key)
            if key == "fitInformationCutoffBoundary":
                try:
                    same = (actual not in (None, "")
                            and replay.parse_timestamp(actual) ==
                            replay.parse_timestamp(expected))
                except (TypeError, ValueError):
                    same = False
            else:
                same = actual == expected
            if not same:
                add("training_label_snapshot_cutoff_mismatch",
                    f"{context}: {key} {actual!r} disagrees with fit cutoff "
                    f"{expected!r}")
        for key, expected in (
                ("fitInformationCutoffSemantics", cutoff_res["semantics"]),
                ("fitInformationCutoffDateOnly", cutoff_res["dateOnly"])):
            if snapshot.get(key) != expected:
                add("training_label_snapshot_cutoff_mismatch",
                    f"{context}: {key} disagrees with fit cutoff")
        if fit_cutoff is not None and (
                snapshot.get("fitInformationCutoff") != cutoff_res["value"]):
            add("training_label_snapshot_fit_cutoff_disagreement",
                f"{context}: snapshot fitInformationCutoff "
                f"{snapshot.get('fitInformationCutoff')!r} disagrees with "
                f"fit cutoff {cutoff_res['value']!r}")
    outcomes = snapshot.get("outcomes")
    if not isinstance(outcomes, dict):
        add("training_label_snapshot_outcomes_missing",
            f"{context}: outcomes must be a mapping")
        outcomes = {}
    outcome_ids_claim = snapshot.get("outcomeIds")
    training_ids_claim = snapshot.get("trainingOutcomeIds")
    if not isinstance(outcome_ids_claim, list) or not isinstance(
            training_ids_claim, list):
        add("training_label_snapshot_member_set_missing",
            f"{context}: outcomeIds/trainingOutcomeIds must be lists")
        outcome_ids_claim = list(outcome_ids_claim or [])
        training_ids_claim = list(training_ids_claim or [])
    if len(set(map(str, outcome_ids_claim))) != len(outcome_ids_claim):
        add("training_label_snapshot_duplicate_outcome_members",
            f"{context}: outcomeIds contains duplicates")
    if len(set(map(str, training_ids_claim))) != len(training_ids_claim):
        add("training_label_snapshot_duplicate_training_outcomes",
            f"{context}: trainingOutcomeIds contains duplicates")
    current_ids = sorted(str(oid) for oid in outcomes)
    if sorted(map(str, outcome_ids_claim)) != current_ids:
        add("training_label_snapshot_member_set_mismatch",
            f"{context}: outcomeIds disagree with snapshot outcomes")
    if sorted(map(str, training_ids_claim)) != current_ids:
        add("training_label_snapshot_training_member_set_mismatch",
            f"{context}: trainingOutcomeIds disagree with snapshot outcomes")
    # Validate each outcome's own identity and source metadata.
    outcome_entries = {str(item.get("outcomeId")): item
                       for item in (binding.get("entries") or [])
                       if isinstance(item, dict)}
    source_kind = str(binding.get("sourceKind")
                      or snapshot.get("sourceKind") or "unknown")
    fixture_markers = sorted(set(
        binding.get("fixtureMarkers") or []
        or snapshot.get("fixtureMarkers") or []))
    if not fixture_markers:
        fixture_markers = c25_collect_fixture_markers(
            {"outcomes": outcomes, "sourceKind": source_kind,
             "sourceEvidenceKind": snapshot.get("sourceEvidenceKind")},
            root_label="snapshot")
    entry_fixture_markers = [
        marker for item in (binding.get("entries") or [])
        if isinstance(item, dict)
        for marker in (
            list(item.get("rowFixtureMarkers") or [])
            + (["fixtureDiagnostic"] if item.get("fixtureDiagnostic") is True
               else []))
    ]
    fixture_markers = sorted(set(fixture_markers) | set(entry_fixture_markers))
    diagnostic_source = bool(
        source_kind in (
            "diagnostic_unbound_outcomes", "diagnostic_fallback_outcomes",
            "diagnostic_fixture_source", "contract_fixture_source",
            "unbound_outcome_dict", "diagnostic_unverified_source",
            "diagnostic_unbound_source",
            "unverified_frozen_label_source_manifest")
        or snapshot.get("sourceEvidenceKind") in (
            "synthetic_fixture", "contract_fixture", "diagnostic_fixture",
            "diagnostic", "diagnostic_unbound_source",
            "diagnostic_unverified_source",
            "unverified_unbound_source")
        or fixture_markers)
    unbound_diagnostic = source_kind in (
        "diagnostic_unbound_outcomes", "diagnostic_fallback_outcomes",
        "unbound_outcome_dict")
    member_entries_expected = binding.get("memberOutcomeIds")
    if isinstance(member_entries_expected, list):
        full_member_ids = sorted(map(str, member_entries_expected))
    else:
        full_member_ids = sorted(outcome_entries)
    subset_view = bool(current_ids != full_member_ids and set(
        current_ids).issubset(set(full_member_ids)))
    if not set(current_ids).issubset(set(outcome_entries)):
        add("training_label_source_entry_missing",
            f"{context}: snapshot outcomes lack source binding entries: "
            f"{sorted(set(current_ids) - set(outcome_entries))[:5]}")
    if not subset_view and current_ids != sorted(outcome_entries):
        add("training_label_source_entry_set_mismatch",
            f"{context}: source binding entries disagree with snapshot outcomes")
    full_snapshot_sha = binding.get("fullSnapshotSha256") or binding.get(
        "snapshotSha256")
    supplied_snapshot_sha = snapshot.get("snapshotSha256")
    recomputed_snapshot_sha = c25_snapshot_sha256(snapshot)
    if subset_view:
        if full_snapshot_sha != supplied_snapshot_sha:
            add("training_label_snapshot_hash_mismatch",
                f"{context}: filtered snapshot hash does not match its source "
                "binding full snapshot hash")
    elif recomputed_snapshot_sha != supplied_snapshot_sha:
        add("training_label_snapshot_hash_mismatch",
            f"{context}: snapshotSha256 disagrees with canonical recomputation")
    # Validate source manifest body/entries.
    manifest_sha = binding.get("sourceManifestSha256")
    recomputed_manifest_sha = c25_source_manifest_digest(
        list(binding.get("entries") or []))
    if manifest_sha not in (None, recomputed_manifest_sha):
        add("training_label_source_manifest_hash_mismatch",
            f"{context}: source binding manifest digest disagrees with entries")
    all_entries_by_oid = {}
    computed_value_overrides = {}
    for oid, outcome in sorted(outcomes.items()):
        oid = str(oid)
        if not isinstance(outcome, dict):
            add("training_label_outcome_not_mapping",
                f"{context}: outcome {oid} is not a mapping")
            continue
        if str(outcome.get("outcomeId")) != oid:
            add("training_label_outcome_identity_mismatch",
                f"{context}: outcome {oid} has outcomeId "
                f"{outcome.get('outcomeId')!r}")
        entry = outcome_entries.get(oid)
        if not isinstance(entry, dict):
            continue
        all_entries_by_oid[oid] = entry
        if unbound_diagnostic:
            # Diagnostic legacy-fallback entries bind only the explicit
            # payload/identity and diagnostic time limit; they never carry
            # authoritative revision/body/observation provenance.
            if entry.get("outcomeId") != oid:
                add("training_label_source_entry_identity_mismatch",
                    f"{context}: diagnostic source entry key disagrees for {oid}")
            if entry.get("outcomePayloadSha256") != \
                    c25_outcome_payload_sha256(outcome):
                add("training_label_outcome_payload_hash_mismatch",
                    f"{context}: diagnostic outcome {oid} payload digest "
                    "disagrees with its binding")
            if str(outcome.get("gameId")) != str(entry.get("gameId")) or \
                    str(outcome.get("playerId")) != str(entry.get("playerId")) or \
                    str(outcome.get("targetDate"))[:10] != str(
                        entry.get("targetDate"))[:10]:
                add("training_label_outcome_identity_mismatch",
                    f"{context}: diagnostic outcome {oid} identity disagrees "
                    "with its binding")
            if entry.get("authoritative") is True:
                add("training_label_unbound_source_claims_authority",
                    f"{context}: unbound outcome dict cannot claim authority")
            if "diagnosticClaimedKnownFrom" in entry:
                claimed = entry.get("diagnosticClaimedKnownFrom")
                if claimed not in (None, "") and cutoff_res is not None:
                    try:
                        claimed_iso = replay.canonical_timestamp(
                            claimed, label="diagnosticClaimedKnownFrom")
                        if replay.parse_timestamp(claimed_iso) > \
                                replay.parse_timestamp(
                                    cutoff_res["latestAllowedInputAvailability"]):
                            add("training_label_revision_after_fit_cutoff",
                                f"{context}: diagnostic outcome {oid} claimed "
                                "time after fit cutoff")
                    except (TypeError, ValueError):
                        add("training_label_diagnostic_time_invalid",
                            f"{context}: diagnostic outcome {oid} claimed time "
                            "invalid")
            continue
        # Recompute revision identity/row content/observation binding.
        row_body = entry.get("rowBody")
        if not isinstance(row_body, dict):
            add("training_label_source_row_body_missing",
                f"{context}: source entry for {oid} lacks rowBody")
            row_body = {}
        revision_check = c25_validate_revision_fields(
            str(entry.get("sourceTable")), row_body,
            known_from_raw=entry.get("knownFromRaw"),
            known_until_raw=entry.get("knownUntilRaw"),
            game_id=entry.get("gameId"), player_id=entry.get("playerId"),
            target_date=entry.get("targetDate"))
        allowed_diag_row_issues = {
            "date_only_revision_timestamp", "missing_recorded_known_from",
            "fixture_row_diagnostic_source", "fixture_source_manifest_diagnostic"}
        fatal_row_issues = [
            item for item in revision_check["issues"]
            if item not in allowed_diag_row_issues]
        if fatal_row_issues:
            add("training_label_source_row_invalid",
                f"{context}: source row for {oid} invalid: "
                f"{','.join(fatal_row_issues)}",
                sourceIssues=fatal_row_issues)
        if any(item in allowed_diag_row_issues
               for item in revision_check["issues"]):
            add("training_label_date_only_source_revision",
                f"{context}: source row for {oid} is diagnostic/non-"
                "authoritative by construction",
                sourceIssues=revision_check["issues"])
        for key, canonical_key in (
                ("revisionId", "revisionId"),
                ("sourceObservationId", "sourceObservationId"),
                ("revisionBodySha256", "bodySha256"),
                ("gameId", "gameId"), ("playerId", "playerId"),
                ("targetDate", "targetDate")):
            if str(entry.get(key)) != str(revision_check[canonical_key]):
                add("training_label_source_revision_identity_mismatch",
                    f"{context}: source entry {oid} {key} disagrees with "
                    "canonical row/observation identity")
        expected_oid = outcome_id(
            str(entry.get("targetDate") or "")[:10],
            str(entry.get("gameId") or ""), str(entry.get("playerId") or ""))
        if oid != expected_oid:
            add("training_label_outcome_source_identity_mismatch",
                f"{context}: outcome {oid} does not match source identity "
                f"{expected_oid}")
        # Identity fields on outcome must match source row/entry.
        for outcome_key, entry_key in (
                ("gameId", "gameId"), ("playerId", "playerId"),
                ("targetDate", "targetDate")):
            actual = str(outcome.get(outcome_key) or "")[:10] \
                if outcome_key == "targetDate" else str(
                    outcome.get(outcome_key) or "")
            expected = str(entry.get(entry_key) or "")[:10] \
                if entry_key == "targetDate" else str(
                    entry.get(entry_key) or "")
            if actual != expected:
                add("training_label_outcome_identity_mismatch",
                    f"{context}: outcome {oid} {outcome_key} {actual!r} "
                    f"disagrees with source {expected!r}")
        # Outcome payload digest and reconstructed content binding.
        actual_payload_sha = c25_outcome_payload_sha256(outcome)
        if actual_payload_sha != entry.get("outcomePayloadSha256"):
            add("training_label_outcome_payload_hash_mismatch",
                f"{context}: outcome {oid} payload digest disagrees with "
                "source binding entry")
        try:
            reconstructed = build_outcome_record(
                row_body,
                league=entry.get("leagueId") or outcome.get("league"),
                season=entry.get("season") or outcome.get("season"))
            reconstructed_sha = c25_outcome_payload_sha256(reconstructed)
            if reconstructed_sha != entry.get("outcomePayloadSha256") or \
                    reconstructed_sha != actual_payload_sha:
                add("training_label_outcome_source_row_mismatch",
                    f"{context}: outcome {oid} does not match canonical "
                    "reconstruction of its source row")
        except Exception as error:
            add("training_label_outcome_source_row_unreadable",
                f"{context}: outcome {oid} source row invalid: {error}")
        # Outcome-side revision metadata must match source entry.
        if str(outcome.get("revisionId")) != str(entry.get("revisionId")):
            add("training_label_outcome_revision_mismatch",
                f"{context}: outcome {oid} revisionId disagrees with source")
        if str(outcome.get("sourceObservationId")) != str(
                entry.get("sourceObservationId")):
            add("training_label_outcome_observation_mismatch",
                f"{context}: outcome {oid} sourceObservationId disagrees with "
                "source")
        if str(outcome.get("revisionSource")) != str(entry.get("sourceTable")):
            add("training_label_outcome_revision_source_mismatch",
                f"{context}: outcome {oid} revisionSource disagrees with source")
        # Availability/quality/cutoff checks.
        authoritative_entry = bool(entry.get("authoritative")) and not bool(
            entry.get("dateOnly")) and str(
            entry.get("evidenceQuality")) in (
            replay.AUTHORITATIVE_INPUT_EVIDENCE_QUALITIES)
        if outcome.get("authoritative") is True and not authoritative_entry:
            add("training_label_outcome_claims_unbound_authority",
                f"{context}: outcome {oid} claims authoritative without "
                "recorded authoritative source metadata")
        if outcome.get("diagnosticOnly") is True and authoritative_entry:
            add("training_label_outcome_diagnostic_source_conflict",
                f"{context}: outcome {oid} diagnosticOnly conflicts with "
                "authoritative source entry")
        if outcome.get("authoritative") is True and entry.get("sourceIssues"):
            add("training_label_source_issues_present",
                f"{context}: outcome {oid} source entry records issues "
                f"{entry.get('sourceIssues')}")
        known_from = entry.get("knownFrom") or entry.get("availableAt")
        outcome_known = outcome.get("revisionKnownFrom")
        if outcome_known not in (None, ""):
            try:
                outcome_known_iso = replay.canonical_timestamp(
                    outcome_known, label="revisionKnownFrom")
            except (TypeError, ValueError):
                add("training_label_outcome_known_from_invalid",
                    f"{context}: outcome {oid} revisionKnownFrom invalid")
                outcome_known_iso = None
            if outcome_known_iso is not None and known_from not in (
                    None, "") and replay.parse_timestamp(
                    outcome_known_iso) != replay.parse_timestamp(known_from):
                add("training_label_outcome_known_from_mismatch",
                    f"{context}: outcome {oid} revisionKnownFrom disagrees "
                    "with source entry")
            if cutoff_res is not None and outcome_known_iso is not None:
                allowed = cutoff_res["latestAllowedInputAvailability"]
                if replay.parse_timestamp(outcome_known_iso) > \
                        replay.parse_timestamp(allowed):
                    add("training_label_revision_after_fit_cutoff",
                        f"{context}: outcome {oid} revision known after fit "
                        "cutoff")
        elif authoritative_entry and not entry.get("dateOnly"):
            add("training_label_outcome_missing_known_from",
                f"{context}: authoritative outcome {oid} lacks revisionKnownFrom")
        if known_from not in (None, "") and cutoff_res is not None:
            try:
                if replay.parse_timestamp(known_from) > replay.parse_timestamp(
                        cutoff_res["latestAllowedInputAvailability"]):
                    add("training_label_revision_after_fit_cutoff",
                        f"{context}: source entry {oid} availability after fit "
                        "cutoff")
            except (TypeError, ValueError):
                add("training_label_source_availability_invalid",
                    f"{context}: source entry {oid} availability invalid")
        if entry.get("dateOnly"):
            add("training_label_date_only_source_revision",
                f"{context}: source entry {oid} is date-only/diagnostic")
        if entry.get("evidenceQuality") == "date_level_approximation":
            add("training_label_date_only_source_revision",
                f"{context}: source entry {oid} is date-level diagnostic")
        if entry.get("evidenceQuality") in (None, "", "unknown"):
            add("training_label_unknown_source_quality",
                f"{context}: source entry {oid} has unknown evidence quality")
        if outcome.get("targetDate") and cutoff_res is not None:
            target_day = str(outcome.get("targetDate"))[:10]
            if target_day > cutoff_res["latestIncludedDate"]:
                add("training_label_target_after_fit_cutoff",
                    f"{context}: outcome {oid} targetDate {target_day} exceeds "
                    "fit cutoff")
        # Scoring config/version and computed label value.
        entry_scoring_version = entry.get("scoringVersion")
        entry_weights_sha = entry.get("scoringWeightsSha256")
        snapshot_scoring_version = snapshot.get("scoringVersion")
        snapshot_weights_sha = snapshot.get("scoringWeightsSha256")
        if snapshot_scoring_version not in (None, "") and \
                entry_scoring_version not in (None, "") and \
                str(entry_scoring_version) != str(snapshot_scoring_version):
            add("training_label_multiple_scoring_versions",
                f"{context}: outcome {oid} scoringVersion disagrees with "
                "snapshot scoringVersion")
        if snapshot_weights_sha not in (None, "") and \
                entry_weights_sha not in (None, "") and \
                str(entry_weights_sha) != str(snapshot_weights_sha):
            add("training_label_scoring_config_mismatch",
                f"{context}: outcome {oid} scoringWeightsSha256 disagrees with "
                "snapshot")
        if scoring_weights is not None:
            expected_scoring = c25_scoring_identity(scoring_weights)
            snapshot_had_scoring = bool(
                snapshot_scoring_version not in (None, "")
                or entry_scoring_version not in (None, "")
                or entry.get("scoringEvaluated") is True)
            if entry_scoring_version not in (None, "") and str(
                    entry_scoring_version) != expected_scoring["scoringVersion"]:
                add("training_label_scoring_version_mismatch",
                    f"{context}: snapshot/outcome {oid} scoringVersion "
                    f"{entry_scoring_version!r} != {expected_scoring['scoringVersion']!r}")
            if entry_weights_sha not in (None, "") and str(
                    entry_weights_sha) != expected_scoring[
                        "scoringWeightsSha256"]:
                add("training_label_scoring_weights_mismatch",
                    f"{context}: snapshot/outcome {oid} scoring weights hash "
                    "disagrees with fit scoring configuration")
            if snapshot_scoring_version not in (None, "") and str(
                    snapshot_scoring_version) != expected_scoring[
                        "scoringVersion"]:
                add("training_label_scoring_version_mismatch",
                    f"{context}: snapshot scoringVersion "
                    f"{snapshot_scoring_version!r} disagrees with fit scoring "
                    "configuration")
            if snapshot_weights_sha not in (None, "") and str(
                    snapshot_weights_sha) != expected_scoring[
                        "scoringWeightsSha256"]:
                add("training_label_scoring_weights_mismatch",
                    f"{context}: snapshot scoring weights hash disagrees with "
                    "fit scoring configuration")
            computed = c25_label_value(outcome, scoring_weights)
            if snapshot_had_scoring:
                for key in ("labelStatus", "labelValue"):
                    if entry.get(key) != computed.get(key):
                        add("training_label_computed_value_mismatch",
                            f"{context}: outcome {oid} {key} disagrees with "
                            "recomputed label value")
            else:
                # Structural source-backed snapshot built without a scoring
                # configuration: bind the exact fit weights now and record the
                # independently recomputed label value in the fit artifact.
                computed_value_overrides[oid] = computed
            if not grading_evidence.is_authoritative_played(
                    grading_evidence.ml_outcome_classification(
                        outcome, dict(scoring_weights))):
                add("training_label_unverified_scoring_evidence",
                    f"{context}: outcome {oid} is not authoritative scoring "
                    "evidence under the fit scoring weights")
        # Scope identity.
        entry_league = str(entry.get("leagueId") or "")
        entry_season = str(entry.get("season") or "")
        outcome_league = str(outcome.get("league") or "")
        outcome_season = str(outcome.get("season") or "")
        if entry_league and outcome_league and entry_league != outcome_league:
            add("training_label_scope_mismatch",
                f"{context}: outcome {oid} league disagrees with source")
        if entry_season and outcome_season and entry_season != outcome_season:
            add("training_label_scope_mismatch",
                f"{context}: outcome {oid} season disagrees with source")
        if expected_league not in (None, "") and (
                entry_league != str(expected_league)
                and outcome_league != str(expected_league)):
            add("training_label_league_scope_mismatch",
                f"{context}: outcome {oid} league is not {expected_league!r}")
        if expected_season not in (None, "") and (
                entry_season != str(expected_season)
                and outcome_season != str(expected_season)):
            add("training_label_season_scope_mismatch",
                f"{context}: outcome {oid} season is not {expected_season!r}")
    # Detect duplicate outcomes/revisions/scoring versions in entries.
    entry_revision_ids = [str(item.get("revisionId"))
                          for item in (binding.get("entries") or [])
                          if isinstance(item, dict)
                          and item.get("revisionId") not in (None, "")]
    if len(set(entry_revision_ids)) != len(entry_revision_ids):
        add("training_label_duplicate_revision_members",
            f"{context}: duplicate revision IDs in source binding")
    entry_outcome_ids = [str(item.get("outcomeId"))
                         for item in (binding.get("entries") or [])
                         if isinstance(item, dict)]
    if len(set(entry_outcome_ids)) != len(entry_outcome_ids):
        add("training_label_duplicate_source_outcomes",
            f"{context}: duplicate outcome IDs in source binding entries")
    scoring_versions = {
        str(item.get("scoringVersion")) for item in (binding.get("entries") or [])
        if isinstance(item, dict) and item.get("scoringVersion") not in (None, "")}
    if len(scoring_versions) > 1:
        add("training_label_multiple_scoring_versions",
            f"{context}: source entries mix scoring versions "
            f"{sorted(scoring_versions)}")
    if snapshot.get("scoringVersion") not in (None, "") and scoring_versions and \
            str(snapshot.get("scoringVersion")) not in scoring_versions:
        add("training_label_multiple_scoring_versions",
            f"{context}: snapshot scoringVersion disagrees with source entries")
    # Input entry / max availability / aggregate authority consistency.
    expected_inputs = []
    groups = defaultdict(list)
    for item in binding.get("entries") or []:
        if isinstance(item, dict):
            groups[str(item.get("sourceTable") or "unknown")].append(item)
    for source_table in ([] if unbound_diagnostic else sorted(groups)):
        members = groups[source_table]
        member_rows = []
        for item in members:
            member_rows.append({
                "source": item.get("sourceTable"),
                "revisionId": item.get("revisionId"),
                "availableAt": item.get("availableAt") or item.get("knownFrom"),
                "knownFrom": item.get("knownFrom"),
                "dateOnly": bool(item.get("dateOnly")),
                "evidenceQuality": item.get("evidenceQuality"),
                "authoritative": bool(item.get("authoritative"))
                and not bool(item.get("sourceIssues")),
                "diagnosticOnly": bool(item.get("diagnosticOnly")),
                "approximationLabels": list(
                    item.get("approximationLabels") or []),
            })
        digest = replay.canonical_sha256(sorted(
            (str(item["outcomeId"]), item.get("revisionId"))
            for item in members))
        aggregate = _aggregate_input_entries(
            source_table, f"{source_table}:{digest}", member_rows,
            role="training_label_snapshot", extra_labels=[
                "TRAINING_LABELS_AS_KNOWN_AT_FIT_CUTOFF"],
            include_components=False,
            extra={"outcomeCount": len(members),
                   "outcomeIdsSha256": replay.canonical_sha256(sorted(
                       str(item.get("outcomeId")) for item in members))})
        if aggregate is not None:
            expected_inputs.append(aggregate)
    supplied_inputs = snapshot.get("inputs")
    if not isinstance(supplied_inputs, list):
        add("training_label_inputs_missing",
            f"{context}: snapshot inputs must be a list")
        supplied_inputs = []
    # Explicit diagnostic/non-authoritative snapshots may carry an extra
    # diagnostic evidence-disposition input appended by downstream diagnostic
    # fit paths; it is not part of the source-bound label input aggregate.
    if (snapshot.get("diagnosticOnly") is True
            or snapshot.get("syntheticOnly") is True
            or snapshot.get("authoritative") is False):
        diagnostic_input_sources = {
            "count_head_evidence_disposition",
            "provisional_diagnostic_outcome_labels",
        }
        diagnostic_input_roles = {
            "non_authoritative_evidence_disposition",
            "diagnostic_provisional_label_cohort",
        }
        supplied_inputs = [
            item for item in supplied_inputs
            if not (isinstance(item, dict)
                    and (str(item.get("source") or "") in diagnostic_input_sources
                         or str(item.get("role") or "") in diagnostic_input_roles))
        ]
    if not unbound_diagnostic and (
            snapshot.get("authoritative") is True or current_ids):
        if len(expected_inputs) != len(supplied_inputs):
            add("training_label_input_binding_mismatch",
                f"{context}: snapshot input entries disagree with source "
                "binding count")
        expected_by_source = {
            str(item.get("source")): item for item in expected_inputs}
        supplied_by_source = {}
        for item in supplied_inputs:
            if not isinstance(item, dict):
                add("training_label_input_malformed",
                    f"{context}: snapshot input entry is not a mapping")
                continue
            source_name = str(item.get("source"))
            if source_name in supplied_by_source:
                add("training_label_duplicate_input_source",
                    f"{context}: duplicate input source {source_name}")
            supplied_by_source[source_name] = item
        for source_name, expected in expected_by_source.items():
            actual = supplied_by_source.get(source_name)
            if actual is None:
                add("training_label_input_binding_mismatch",
                    f"{context}: missing input source {source_name}")
                continue
            for key in ("revisionId", "availableAt", "evidenceQuality",
                        "authoritative", "diagnosticOnly",
                        "componentCount", "componentRevisionIdsSha256",
                        "outcomeIdsSha256"):
                if actual.get(key) != expected.get(key):
                    add("training_label_input_binding_mismatch",
                        f"{context}: input source {source_name} {key} "
                        "disagrees with canonical source binding")
        supplied_sources = set(supplied_by_source)
        if set(expected_by_source) != supplied_sources:
            add("training_label_input_binding_mismatch",
                f"{context}: snapshot inputs sources {sorted(supplied_sources)} "
                f"disagree with {sorted(expected_by_source)}")
    computed_max = max(
        (item.get("availableAt") for item in expected_inputs
         if item.get("availableAt") not in (None, "")),
        key=replay.parse_timestamp, default=None)
    claimed_max = snapshot.get("maxInputAvailability")
    if not unbound_diagnostic and claimed_max not in (None, "") \
            and computed_max is not None:
        if replay.parse_timestamp(claimed_max) != replay.parse_timestamp(
                computed_max):
            add("training_label_max_availability_mismatch",
                f"{context}: maxInputAvailability {claimed_max} disagrees with "
                f"consumed source availability {computed_max}")
    if not unbound_diagnostic and claimed_max not in (None, "") \
            and cutoff_res is not None:
        try:
            if replay.parse_timestamp(claimed_max) > replay.parse_timestamp(
                    cutoff_res["latestAllowedInputAvailability"]):
                add("training_label_max_availability_after_fit_cutoff",
                    f"{context}: maxInputAvailability exceeds fit cutoff")
        except (TypeError, ValueError):
            add("training_label_max_availability_invalid",
                f"{context}: maxInputAvailability invalid")
    # Recompute aggregate authority from consumed source evidence.
    entries_authoritative = bool(
        current_ids
        and not diagnostic_source
        and not unbound_diagnostic
        and all(
            isinstance(item, dict)
            and item.get("authoritative") is True
            and not item.get("dateOnly")
            and not item.get("sourceIssues")
            and str(item.get("evidenceQuality")) in
            replay.AUTHORITATIVE_INPUT_EVIDENCE_QUALITIES
            for item in all_entries_by_oid.values())
        and all(bool(item.get("authoritative")) for item in expected_inputs)
        and len(all_entries_by_oid) == len(current_ids))
    if not scoring_weights is not None and snapshot.get("scoringEvaluated") is True:
        add("training_label_scoring_config_missing",
            f"{context}: snapshot claims scored labels but fit scoring weights "
            "were not supplied")
    if snapshot.get("scoringEvaluated") is True and scoring_weights is None:
        # Historical structural validation can still pass without weights only
        # when caller does not request authority; label authority requires
        # exact scoring identity.
        if require_authoritative:
            add("training_label_scoring_config_missing",
                f"{context}: authoritative validation requires exact scoring "
                "weights matching the snapshot")
    computed_authoritative = bool(entries_authoritative)
    if fixture_markers and snapshot.get("authoritative") is True:
        add("training_label_fixture_claims_authority",
            f"{context}: fixture-marked labels cannot claim real authority")
    if diagnostic_source and snapshot.get("authoritative") is True:
        add("training_label_diagnostic_source_claims_authority",
            f"{context}: diagnostic source binding cannot claim real authority")
    # Training-case membership binding.
    case_ids = []
    case_outcome_ids = set()
    seen_case_ids = set()
    for index, case in enumerate(training_cases or ()):
        if not isinstance(case, dict):
            add("training_label_training_case_malformed",
                f"{context}: training case {index} is not a mapping")
            continue
        case_id = str(case.get("caseId") or "")
        if case_id in seen_case_ids:
            add("training_label_duplicate_training_case",
                f"{context}: duplicate training caseId {case_id}")
        seen_case_ids.add(case_id)
        case_ids.append(case_id)
        oid = str(case.get("outcomeId") or "")
        case_outcome_ids.add(oid)
        if oid not in set(current_ids):
            add("training_label_training_case_unknown_outcome",
                f"{context}: training case {case_id} outcome {oid} is not in "
                "the source-bound snapshot")
        entry = outcome_entries.get(oid)
        if isinstance(entry, dict):
            for case_key, entry_key in (
                    ("gameId", "gameId"), ("playerId", "playerId"),
                    ("targetDate", "targetDate")):
                actual = str(case.get(case_key) or "")[:10] \
                    if case_key == "targetDate" else str(
                        case.get(case_key) or "")
                expected = str(entry.get(entry_key) or "")[:10] \
                    if entry_key == "targetDate" else str(
                        entry.get(entry_key) or "")
                if actual and expected and actual != expected:
                    add("training_label_training_case_identity_mismatch",
                        f"{context}: training case {case_id} {case_key} "
                        "disagrees with label source identity")
            case_scoring = case.get("scoringVersion")
            snapshot_scoring = (snapshot.get("scoringVersion")
                                or entry.get("scoringVersion"))
            if require_authoritative and case_scoring not in (
                    None, "") and snapshot_scoring not in (
                    None, "") and str(case_scoring) != str(snapshot_scoring):
                add("training_label_training_case_scoring_mismatch",
                    f"{context}: training case {case_id} scoringVersion "
                    "disagrees with label snapshot")
    # Outcomes without an eligible training case remain unused labels; the
    # fit artifact binds the exact subset of training case IDs consumed while
    # still binding the full selected label membership/source manifest.
    # External verification: authority requires an independent retained
    # SQLite record source or a trusted verifier that checks the retained
    # record.  Caller mappings, in-memory row stores, self comparisons and
    # duplicate manifest content are never independent proof.
    external_verified = False
    external_performed = False
    external_methods = []
    external_reasons = []
    source_hard_failure = False
    source_ok = False
    verifier_ok = False
    verifier_failed = False
    if source is not None and not unbound_diagnostic:
        external_performed = True
        if isinstance(source, dict) and source.get(
                "manifestVersion") == TRAINING_LABEL_SOURCE_MANIFEST_VERSION:
            same_content = bool(
                source is snapshot
                or source.get("sourceManifestSha256") == binding.get(
                    "sourceManifestSha256")
                or source.get("entries") == binding.get("entries"))
            code = ("training_label_source_comparison_not_independent"
                    if same_content else
                    "training_label_source_mapping_not_independent")
            external_reasons.append(code)
        elif isinstance(source, dict) and (
                "appearances" in source or "appearance_revisions" in source
                or "rows" in source):
            external_reasons.append(
                "training_label_source_mapping_not_independent")
        else:
            source_entries, basis, source_reasons = (
                _c25_independent_source_entries(source))
            if source_entries is None:
                external_reasons.extend(source_reasons)
                if any(str(item).startswith("source_unavailable:")
                       for item in source_reasons):
                    source_hard_failure = True
                    add("training_label_source_unavailable",
                        f"{context}: source unavailable: "
                        f"{'; '.join(source_reasons)[:400]}")
            else:
                compare_issues = _c25_compare_source_entries(
                    list(all_entries_by_oid.values()), source_entries,
                    missing_code="training_label_source_revision_missing",
                    mismatch_code="training_label_source_binding_mismatch",
                    context=f"{context} snapshot")
                for oid, entry in all_entries_by_oid.items():
                    actual = source_entries.get(str(entry.get("revisionId")))
                    if actual is None:
                        source_hard_failure = True
                        add("training_label_source_revision_missing",
                            f"{context}: revision {entry.get('revisionId')} for "
                            f"{oid} not found in retained source")
                for code, details in compare_issues:
                    if code == "training_label_source_revision_missing":
                        continue
                    source_hard_failure = True
                    add(code, details["message"])
                if not any(
                        details.get("revisionId") == str(entry.get("revisionId"))
                        for entry in all_entries_by_oid.values()
                        for code, details in compare_issues):
                    source_ok = True
                    external_methods.append(basis)
    if verifier is not None and not unbound_diagnostic:
        external_performed = True
        if not callable(verifier):
            verifier_failed = True
            add("training_label_source_verifier_not_callable",
                f"{context}: source verifier must be callable")
            external_reasons.append("training_label_source_verifier_not_callable")
        else:
            try:
                try:
                    verdict = verifier(
                        snapshot=snapshot, binding=binding,
                        sources=all_entries_by_oid, source=source)
                except TypeError:
                    verdict = verifier(snapshot)
                verified_flag, rejection_reason = _c25_source_verifier_outcome(
                    verdict)
                if not verified_flag:
                    verifier_failed = True
                    add("training_label_source_verifier_rejected",
                        f"{context}: source verifier rejected snapshot: "
                        f"{rejection_reason}")
                    external_reasons.append(
                        "training_label_source_verifier_rejected")
                else:
                    verifier_ok = True
                    external_methods.append("trusted_source_verifier")
            except Exception as error:
                verifier_failed = True
                add("training_label_source_verifier_error",
                    f"{context}: source verifier error: {error}")
                external_reasons.append(
                    "training_label_source_verifier_error")
    authority_blocked = bool(
        diagnostic_source or fixture_markers or unbound_diagnostic)
    if (verifier_ok or source_ok) and authority_blocked:
        external_reasons.append("fixture_or_diagnostic_source_blocks_authority")
    external_verified = bool(
        (source_ok or verifier_ok)
        and not source_hard_failure and not verifier_failed
        and not authority_blocked)
    computed_authoritative = bool(entries_authoritative and external_verified)
    snapshot_authority_reasons = list(
        (snapshot.get("sourceBinding") or {}).get("authorityReasons")
        or snapshot.get("authorityReasons") or [])
    authority_reasons = list(snapshot_authority_reasons) + list(external_reasons)
    downgraded_to_diagnostic = False
    if snapshot.get("authoritative") is True and not computed_authoritative:
        if diagnostic_source or fixture_markers or source_hard_failure \
                or verifier_failed:
            add("training_label_authority_not_supported_by_consumed_evidence",
                f"{context}: authoritative=True contradicts consumed source "
                "evidence")
        else:
            downgraded_to_diagnostic = True
            if not authority_reasons:
                authority_reasons.append(
                    "training_label_external_verification_not_established")
    elif snapshot.get("authoritative") is not True:
        if not authority_reasons and (
                not external_verified or
                snapshot.get("sourceKind") in (
                    "diagnostic_unbound_outcomes",
                    "diagnostic_fallback_outcomes",
                    "unbound_outcome_dict")):
            if not external_performed:
                authority_reasons.append(
                    "training_label_external_verification_not_established")
    if snapshot.get("authoritative") is False and computed_authoritative and (
            snapshot.get("diagnosticOnly") is not True):
        add("training_label_authority_flag_inconsistent",
            f"{context}: authoritative=False with fully authoritative source "
            "evidence")
    strict_required = bool(
        require_authoritative or snapshot.get("authoritative") is True)
    if require_authoritative and not computed_authoritative:
        authority_reasons.append(
            "training_label_external_verification_not_established")
        if not any(item["code"] == "training_label_external_verification_failed"
                   for item in issues):
            add("training_label_external_verification_failed",
                f"{context}: external verification failed or was not "
                f"established (reasons="
                f"{','.join(sorted(set(authority_reasons))) or 'none'})")
    diagnostic_issue_codes = {
        "training_label_date_only_source_revision",
        "training_label_unknown_source_quality",
    }
    claimed_authoritative = snapshot.get("authoritative") is True
    if claimed_authoritative or require_authoritative:
        fatal_issues = list(issues)
        diagnostic_issues = []
    else:
        fatal_issues = [
            item for item in issues
            if item.get("code") not in diagnostic_issue_codes]
        diagnostic_issues = [
            item for item in issues
            if item.get("code") in diagnostic_issue_codes]
    valid = not fatal_issues
    authoritative = bool(
        valid and computed_authoritative
        and snapshot.get("authoritative") is True
        and not diagnostic_source
        and not fixture_markers
        and not diagnostic_issues)
    reasons = sorted({item["code"] for item in fatal_issues})
    external_outcome = (
        "verified" if external_verified else
        ("failed" if (external_performed or strict_required
                      or source_hard_failure or verifier_failed) else
         "not_performed"))
    external_verification = {
        "version": TRAINING_LABEL_EXTERNAL_VERIFICATION_VERSION,
        "required": bool(strict_required or require_authoritative),
        "performed": bool(external_performed),
        "verified": bool(external_verified),
        "outcome": external_outcome,
        "method": "+".join(external_methods) if external_methods else None,
        "reasons": sorted(set(external_reasons)),
    }
    member_outcome_ids = sorted(current_ids)
    revision_membership = sorted(
        (oid, str((outcome_entries.get(oid) or {}).get("revisionId")),
         str((outcome_entries.get(oid) or {}).get("revisionBodySha256")),
         ((computed_value_overrides.get(oid) or {}).get("labelValue")
          if oid in computed_value_overrides
          else (outcome_entries.get(oid) or {}).get("labelValue")))
        for oid in member_outcome_ids)
    result = {
        "valid": valid,
        "authoritative": authoritative,
        "diagnosticOnly": not authoritative,
        "structuralValidationOnly": bool(
            diagnostic_source or fixture_markers or not external_verified),
        "sourceBindingVerified": bool(
            valid and computed_authoritative and not diagnostic_source
            and not fixture_markers),
        "externalVerified": bool(external_verified),
        "externalVerification": external_verification,
        "authorityReasons": sorted(set(authority_reasons)),
        "downgradedToDiagnostic": bool(downgraded_to_diagnostic),
        "sourceKind": source_kind,
        "sourceEvidenceKind": snapshot.get("sourceEvidenceKind"),
        "fixtureMarkers": fixture_markers,
        "snapshotVersion": snapshot_version,
        "sourceContractVersion": source_contract,
        "snapshotSha256": supplied_snapshot_sha,
        "recomputedSnapshotSha256": recomputed_snapshot_sha,
        "subsetView": subset_view,
        "fullSnapshotSha256": full_snapshot_sha,
        "memberOutcomeIds": member_outcome_ids,
        "revisionMembershipSha256": replay.canonical_sha256(
            revision_membership),
        "revisionOutcomeIds": {
            oid: str((outcome_entries.get(oid) or {}).get("revisionId"))
            for oid in member_outcome_ids},
        "computedLabelValues": {
            oid: (
                (computed_value_overrides.get(oid) or {}).get("labelValue")
                if oid in computed_value_overrides
                else (outcome_entries.get(oid) or {}).get("labelValue"))
            for oid in member_outcome_ids},
        "scoringVersion": (
            snapshot.get("scoringVersion")
            or (c25_scoring_identity(scoring_weights)["scoringVersion"]
                if scoring_weights is not None else None)),
        "scoringWeightsSha256": (
            snapshot.get("scoringWeightsSha256")
            or (c25_scoring_identity(scoring_weights)["scoringWeightsSha256"]
                if scoring_weights is not None else None)),
        "scoringEvaluated": bool(
            snapshot.get("scoringEvaluated") is True
            or scoring_weights is not None),
        "leagueId": snapshot.get("leagueId"),
        "season": snapshot.get("season"),
        "maxInputAvailability": claimed_max,
        "trainingCaseIds": sorted(case_ids),
        "trainingCaseIdsSha256": replay.canonical_sha256(sorted(case_ids)),
        "trainingOutcomeIdsSha256": replay.canonical_sha256(
            sorted(current_ids)),
        "issues": fatal_issues,
        "diagnosticIssues": diagnostic_issues,
        "reasons": reasons,
        "diagnosticReasons": sorted({
            item["code"] for item in diagnostic_issues}),
        "diagnosticSource": bool(diagnostic_source),
        "unboundOutcomeFallback": bool(unbound_diagnostic),
    }
    if require_authoritative and not authoritative:
        message = (
            f"{context}: training label snapshot is not authoritative source-"
            f"bound evidence (reasons="
            f"{','.join(reasons or authority_reasons or ['non_authoritative'])})")
        error = ValueError(message)
        error.training_label_validation = result
        raise error
    return result


def filter_training_label_snapshot_subset(snapshot, used_outcome_ids):
    """Return a consumer projection of a source-bound snapshot.

    The full snapshot hash/source binding are preserved so validation can
    verify the projection against the original membership without trusting a
    consumer-recomputed self-hash.
    """
    used = sorted({str(item) for item in used_outcome_ids})
    filtered = copy.deepcopy(snapshot)
    outcomes = {
        oid: copy.deepcopy(outcome)
        for oid, outcome in (snapshot.get("outcomes") or {}).items()
        if str(oid) in used}
    dates = sorted({
        str(outcome.get("targetDate", ""))[:10]
        for outcome in outcomes.values()
        if str(outcome.get("targetDate", ""))[:10]})
    filtered["outcomes"] = outcomes
    filtered["outcomeIds"] = sorted(outcomes)
    filtered["trainingOutcomeIds"] = sorted(outcomes)
    filtered["dateRange"] = {
        "from": dates[0] if dates else None,
        "to": dates[-1] if dates else None}
    binding = filtered.get("sourceBinding")
    if isinstance(binding, dict) and "fullSnapshotSha256" not in binding:
        binding["fullSnapshotSha256"] = snapshot.get("snapshotSha256")
        binding["subsetView"] = True
    return filtered


def collect_outcome_revisions(source, *, cache=None):
    """Collect normalized appearance revision descriptors from a DB/index/rows.

    ``appearances`` rows are the current verified final observations;
    ``appearance_revisions`` rows are historical corrections with explicit
    known-from/known-until windows.  Rows with blank recorded known-from are
    retained as diagnostic date-level approximations only (never authoritative
    point-in-time evidence).
    """
    raw_records = []
    if source is None:
        return []
    if isinstance(source, OutcomeRevisionStore):
        return [dict(item) for item in source.all_revisions()]
    if isinstance(source, sqlite3.Connection):
        try:
            rows = list(source.execute(
                "SELECT game,player,date,body,known_from FROM appearances"))
        except sqlite3.Error:
            rows = list(source.execute(
                "SELECT game,player,date,body,NULL FROM appearances"))
        for game, player, date_text, body, known_from in rows:
            try:
                row = _decode_feature_body(body)
            except Exception:
                continue
            raw_bytes_sha = hashlib.sha256(
                body if isinstance(body, (bytes, bytearray))
                else str(body).encode("utf-8")).hexdigest()
            row["player"] = str(row.get("player", player))
            row["game"] = str(row.get("game", game))
            row["date"] = str(row.get("date", date_text))[:10]
            raw_records.append({
                "row": row, "sourceTable": "appearances", "current": True,
                "knownFromRaw": known_from, "knownUntilRaw": None,
                "sourceRowBytesSha256": raw_bytes_sha,
                "gameId": str(game), "playerId": str(player),
                "targetDate": str(date_text)[:10],
            })
        try:
            rows = list(source.execute(
                "SELECT game,player,date,known_from,known_until,body "
                "FROM appearance_revisions"))
        except sqlite3.Error:
            rows = []
        for game, player, date_text, known_from, known_until, body in rows:
            try:
                row = _decode_feature_body(body)
            except Exception:
                continue
            raw_bytes_sha = hashlib.sha256(
                body if isinstance(body, (bytes, bytearray))
                else str(body).encode("utf-8")).hexdigest()
            row["player"] = str(row.get("player", player))
            row["game"] = str(row.get("game", game))
            row["date"] = str(row.get("date", date_text))[:10]
            raw_records.append({
                "row": row, "sourceTable": "appearance_revisions", "current": False,
                "knownFromRaw": known_from, "knownUntilRaw": known_until,
                "sourceRowBytesSha256": raw_bytes_sha,
                "gameId": str(game), "playerId": str(player),
                "targetDate": str(date_text)[:10],
            })
    elif hasattr(source, "appearance_records"):
        for record in source.appearance_records:
            row = dict(record.get("row") or {})
            game = str(record.get("game", row.get("game")))
            player = str(record.get("player", row.get("player")))
            date_text = str(record.get("date", row.get("date")))[:10]
            row.setdefault("player", player)
            row.setdefault("game", game)
            row.setdefault("date", date_text)
            source_table = record.get("sourceTable")
            if not source_table:
                source_table = ("appearances" if record.get("current", True)
                                else "appearance_revisions")
            known_raw = row.get("known_from", row.get("knownFrom"))
            if known_raw in (None, ""):
                known_dt = record.get("knownFrom")
                known_raw = (known_dt.isoformat()
                             if isinstance(known_dt, datetime)
                             else (str(known_dt) if known_dt not in (None, "") else None))
            until_raw = row.get("known_until", row.get("knownUntil"))
            if until_raw in (None, ""):
                until_dt = record.get("knownUntil")
                until_raw = (until_dt.isoformat()
                             if isinstance(until_dt, datetime)
                             else (str(until_dt) if until_dt not in (None, "") else None))
            raw_records.append({
                "row": row, "sourceTable": source_table,
                "current": bool(record.get("current", True)),
                "knownFromRaw": known_raw, "knownUntilRaw": until_raw,
                "gameId": game, "playerId": player, "targetDate": date_text,
            })
    else:
        if isinstance(source, dict):
            if "appearances" in source or "appearance_revisions" in source:
                for row in source.get("appearances") or ():
                    raw_records.append({
                        "row": dict(row), "sourceTable": "appearances",
                        "current": bool(row.get("current", row.get("_current", True))),
                        "knownFromRaw": row.get("known_from", row.get("knownFrom")),
                        "knownUntilRaw": row.get("known_until", row.get("knownUntil")),
                        "gameId": str(row.get("game")), "playerId": str(row.get("player")),
                        "targetDate": str(row.get("date", ""))[:10],
                    })
                for row in source.get("appearance_revisions") or ():
                    raw_records.append({
                        "row": dict(row), "sourceTable": "appearance_revisions",
                        "current": False,
                        "knownFromRaw": row.get("known_from", row.get("knownFrom")),
                        "knownUntilRaw": row.get("known_until", row.get("knownUntil")),
                        "gameId": str(row.get("game")), "playerId": str(row.get("player")),
                        "targetDate": str(row.get("date", ""))[:10],
                    })
            elif "rows" in source:
                source = source.get("rows") or ()
            else:
                source = [source] if source else []
        if isinstance(source, dict):
            source = [source]
        for row in source or ():
            if not isinstance(row, dict):
                continue
            current = bool(row.get("current", row.get("_current", True)))
            source_table = row.get("sourceTable") or (
                "appearances" if current else "appearance_revisions")
            raw_records.append({
                "row": dict(row), "sourceTable": source_table, "current": current,
                "knownFromRaw": row.get("known_from", row.get("knownFrom")),
                "knownUntilRaw": row.get("known_until", row.get("knownUntil")),
                "gameId": str(row.get("game")), "playerId": str(row.get("player")),
                "targetDate": str(row.get("date", ""))[:10],
            })

    descriptors = []
    for raw in raw_records:
        row = raw["row"]
        game = str(raw["gameId"])
        player = str(raw["playerId"])
        target_date = str(raw["targetDate"])[:10]
        if not game or not player or not target_date or game == "None" or player == "None":
            continue
        known_from_raw = raw.get("knownFromRaw")
        known_until_raw = raw.get("knownUntilRaw")
        source_table = str(raw["sourceTable"])
        body = _strip_row_meta(row)
        row_markers = c25_collect_fixture_markers(row, root_label="row")
        validation = c25_validate_revision_fields(
            source_table, body, known_from_raw=known_from_raw,
            known_until_raw=known_until_raw, game_id=game, player_id=player,
            target_date=target_date)
        source_issues = list(validation["issues"])
        if row_markers:
            source_issues.append("fixture_row_diagnostic_source")
        revision_id = validation["revisionId"]
        body_sha = validation["bodySha256"]
        known_until = validation["knownUntil"]
        extra_labels = []
        if row_markers:
            extra_labels.append("C02_FIXTURE_ROW_DIAGNOSTIC_ONLY")
        if validation["dateOnly"]:
            if known_from_raw in (None, ""):
                extra_labels.extend([
                    "LEGACY_BLANK_KNOWN_FROM_DATE_LEVEL_APPROXIMATION",
                    "DIAGNOSTIC_COHORT_ONLY"])
            else:
                extra_labels.append(
                    "DATE_ONLY_OUTCOME_REVISION_APPROXIMATION")
        if source_issues:
            extra_labels.append("SOURCE_BINDING_INVALID_DIAGNOSTIC_ONLY")
        available_for_entry = validation.get("knownFrom") or target_date
        quality_for_entry = validation.get("evidenceQuality") or "unknown"
        date_only_for_entry = bool(validation.get("dateOnly"))
        try:
            availability = _make_input_entry(
                source_table, revision_id, available_for_entry,
                quality=quality_for_entry, date_only=date_only_for_entry,
                role="outcome_revision", game_id=game, player_id=player,
                extra_labels=extra_labels)
        except ValueError:
            availability = _make_input_entry(
                source_table, revision_id, target_date,
                quality="date_level_approximation", date_only=True,
                role="outcome_revision", game_id=game, player_id=player,
                extra_labels=extra_labels + [
                    "SOURCE_BINDING_INVALID_DIAGNOSTIC_ONLY"])
            source_issues.append("invalid_source_availability")
        if source_issues:
            availability["authoritative"] = False
            availability["diagnosticOnly"] = True
            availability["dateOnly"] = True
            availability["evidenceQuality"] = "date_level_approximation"
            labels = list(availability.get("approximationLabels") or [])
            for issue in source_issues:
                label = f"SOURCE_VALIDATION:{issue}"
                if label not in labels:
                    labels.append(label)
            if "DIAGNOSTIC_COHORT_ONLY" not in labels:
                labels.append("DIAGNOSTIC_COHORT_ONLY")
            availability["approximationLabels"] = labels
            availability.setdefault("cohortTag",
                                    "diagnostic_source_binding_invalid")
        status = str(body.get("status") or "unknown").casefold()
        minutes = _num(body.get("min", body.get("minutes")))
        played = bool(status == "played" and minutes is not None and minutes > 0)
        descriptors.append({
            "key": (target_date, game, player),
            "gameId": game, "playerId": player, "targetDate": target_date,
            "outcomeId": outcome_id(target_date, game, player),
            "sourceTable": source_table, "source": source_table,
            "current": bool(raw.get("current", False)),
            "revisionId": revision_id,
            "sourceObservationId": validation["sourceObservationId"],
            "knownFromRaw": known_from_raw,
            "knownUntilRaw": known_until_raw,
            "knownUntil": known_until,
            "availability": availability,
            "body": body,
            "bodySha256": body_sha,
            "sourceRowBytesSha256": raw.get("sourceRowBytesSha256"),
            "sourceIssues": sorted(set(source_issues)),
            "rowFixtureMarkers": row_markers,
            "status": status,
            "playedVerified": played,
            "disciplineVerified": (
                bool(body.get("disciplineVerified"))
                if played and "disciplineVerified" in body else None),
        })
    # Flag duplicate revision identities with conflicting descriptors while
    # preserving deterministic order.
    seen_ids = {}
    for item in descriptors:
        key = (item["sourceTable"], item["revisionId"])
        if key in seen_ids:
            prior = seen_ids[key]
            if (prior.get("bodySha256") != item.get("bodySha256")
                    or prior.get("knownUntilRaw") != item.get("knownUntilRaw")):
                for target in (prior, item):
                    target.setdefault("sourceIssues", [])
                    if "duplicate_revision_identity_conflict" not in target["sourceIssues"]:
                        target["sourceIssues"].append(
                            "duplicate_revision_identity_conflict")
                    avail = target["availability"]
                    avail["authoritative"] = False
                    avail["diagnosticOnly"] = True
                    avail["dateOnly"] = True
                    avail["evidenceQuality"] = "date_level_approximation"
                    labels = list(avail.get("approximationLabels") or [])
                    if "SOURCE_VALIDATION:duplicate_revision_identity_conflict" not in labels:
                        labels.append(
                            "SOURCE_VALIDATION:duplicate_revision_identity_conflict")
                    avail["approximationLabels"] = labels
        else:
            seen_ids[key] = item
    descriptors.sort(key=lambda item: (item["targetDate"], item["gameId"],
                                       item["playerId"],
                                       item["availability"].get("availableAt") or "",
                                       1 if item["current"] else 0,
                                       item["revisionId"]))
    return descriptors


def _revision_summary(rev):
    availability = rev.get("availability") or {}
    return {
        "source": rev.get("sourceTable"),
        "revisionId": rev.get("revisionId"),
        "sourceObservationId": rev.get("sourceObservationId"),
        "sourceContractVersion": TRAINING_LABEL_SOURCE_CONTRACT_VERSION,
        "current": bool(rev.get("current")),
        "availableAt": availability.get("availableAt"),
        "knownFrom": availability.get("knownFrom"),
        "knownUntil": rev.get("knownUntil"),
        "dateOnly": bool(availability.get("dateOnly")),
        "evidenceQuality": availability.get("evidenceQuality"),
        "authoritative": bool(availability.get("authoritative")),
        "diagnosticOnly": bool(availability.get("diagnosticOnly")),
        "approximationLabels": list(availability.get("approximationLabels") or []),
        "cohortTag": availability.get("cohortTag"),
        "bodySha256": rev.get("bodySha256"),
        "sourceIssues": list(rev.get("sourceIssues") or []),
        "rowFixtureMarkers": list(rev.get("rowFixtureMarkers") or []),
        "status": rev.get("status"),
        "playedVerified": bool(rev.get("playedVerified")),
        "targetDate": rev.get("targetDate"),
        "gameId": rev.get("gameId"),
        "playerId": rev.get("playerId"),
    }


def _c25_final_completion_status(connection, game_id, player_id, as_of):
    """Optional C09 completion gate when a retained SQLite connection exists."""
    if connection is None:
        return None
    try:
        import sqlite3 as _sqlite3
        row = connection.execute(
            "SELECT 1 FROM sqlite_master WHERE type='table' "
            "AND name='final_game_coverage'").fetchone()
        if row is None:
            return None
        has_rows = connection.execute(
            "SELECT 1 FROM final_game_coverage LIMIT 1").fetchone()
        if has_rows is None:
            return None
    except Exception:
        return None
    try:
        from . import final_resolution
    except Exception:
        return None
    check = getattr(final_resolution, "completion_check_at", None)
    if callable(check):
        try:
            result = check(connection, str(game_id), str(player_id), as_of)
        except Exception as error:
            return {
                "checked": True, "eligibleForGrading": False,
                "blocksScoring": True, "reason": f"completion_check_error:{error}"}
        return result
    fallback = getattr(final_resolution, "final_completion_at", None)
    if callable(fallback):
        try:
            result = fallback(connection, str(game_id), str(player_id), as_of)
        except Exception:
            return None
        return result
    return None


def _c25_completion_blocks(result):
    if not isinstance(result, dict):
        return False
    if result.get("blocksScoring") is True:
        return True
    if "eligibleForGrading" in result:
        return not bool(result.get("eligibleForGrading"))
    if result.get("checked") and result.get("present") and not result.get(
            "verifiedFinal"):
        return True
    return False


def _c25_descriptors_from_source_manifest(manifest, *,
                                          verifier=None,
                                          retained_source=None,
                                          validation=None):
    if validation is None:
        validation = validate_training_label_source_manifest(
            manifest, source=retained_source, verifier=verifier,
            require_verified=True)
    structural_valid = validation.get("structuralValid", validation.get("valid"))
    if not structural_valid:
        raise ValueError(
            "frozen training label source manifest is structurally invalid: "
            + ",".join(validation.get("reasons") or ["unknown"]))
    external_ok = bool(
        validation.get("externalVerified") is True
        and not validation.get("fixtureMarkers"))
    descriptors = []
    markers = list(validation.get("fixtureMarkers") or [])
    for raw in validation.get("entries") or []:
        row_body = copy.deepcopy(raw.get("rowBody") or {})
        source_table = str(raw.get("sourceTable"))
        known_from_raw = raw.get("knownFromRaw")
        known_until_raw = raw.get("knownUntilRaw")
        canonical = c25_validate_revision_fields(
            source_table, row_body, known_from_raw=known_from_raw,
            known_until_raw=known_until_raw, game_id=raw.get("gameId"),
            player_id=raw.get("playerId"), target_date=raw.get("targetDate"))
        source_issues = list(canonical["issues"])
        if markers:
            source_issues.append("fixture_source_manifest_diagnostic")
        if not external_ok:
            source_issues.append(
                "source_manifest_external_verification_not_established")
        availability = {
            "source": source_table,
            "revisionId": canonical["revisionId"],
            "availableAt": canonical["knownFrom"],
            "knownFrom": canonical["knownFrom"],
            "dateOnly": bool(canonical["dateOnly"]),
            "evidenceQuality": canonical["evidenceQuality"],
            "authoritative": bool(
                canonical["authoritative"] and not markers and external_ok
                and raw.get("authoritative") is True),
            "diagnosticOnly": bool(
                not canonical["authoritative"] or markers or not external_ok
                or raw.get("diagnosticOnly") is True),
            "approximationLabels": list(
                raw.get("approximationLabels") or []),
            "cohortTag": raw.get("cohortTag"),
            "sourceIssues": source_issues,
        }
        if markers or source_issues or not external_ok:
            availability["authoritative"] = False
            availability["diagnosticOnly"] = True
            availability["dateOnly"] = True
            availability["evidenceQuality"] = "date_level_approximation"
            labels = list(availability.get("approximationLabels") or [])
            for issue in source_issues:
                label = f"SOURCE_VALIDATION:{issue}"
                if label not in labels:
                    labels.append(label)
            availability["approximationLabels"] = labels
            availability.setdefault(
                "cohortTag", "diagnostic_fixture_source_manifest"
                if markers else "diagnostic_unverified_source_manifest")
        status = str(row_body.get("status") or "unknown").casefold()
        minutes = _num(row_body.get("min", row_body.get("minutes")))
        played = bool(status == "played" and minutes is not None and minutes > 0)
        descriptors.append({
            "key": (canonical["targetDate"], canonical["gameId"],
                    canonical["playerId"]),
            "gameId": canonical["gameId"],
            "playerId": canonical["playerId"],
            "targetDate": canonical["targetDate"],
            "outcomeId": outcome_id(
                canonical["targetDate"], canonical["gameId"],
                canonical["playerId"]),
            "sourceTable": source_table,
            "source": source_table,
            "current": bool(raw.get("current")),
            "revisionId": canonical["revisionId"],
            "sourceObservationId": canonical["sourceObservationId"],
            "knownFromRaw": known_from_raw,
            "knownUntilRaw": known_until_raw,
            "knownUntil": canonical["knownUntil"],
            "availability": availability,
            "body": row_body,
            "bodySha256": canonical["bodySha256"],
            "sourceRowBytesSha256": raw.get("sourceRowBytesSha256"),
            "sourceIssues": sorted(set(source_issues)),
            "rowFixtureMarkers": list(raw.get("rowFixtureMarkers") or []),
            "status": status,
            "playedVerified": played,
            "disciplineVerified": (
                bool(row_body.get("disciplineVerified"))
                if played and "disciplineVerified" in row_body else None),
        })
    descriptors.sort(key=lambda item: (
        item["targetDate"], item["gameId"], item["playerId"],
        item["availability"].get("availableAt") or "",
        1 if item["current"] else 0, item["revisionId"]))
    return descriptors, validation


class OutcomeRevisionStore:
    """Index of appearance/appearance_revision rows with as-of resolution."""

    def __init__(self, source=None, *, rows=None, source_verifier=None,
                 retained_source=None):
        if rows is not None:
            source = {"rows": list(rows)}
        self.connection = source if isinstance(source, sqlite3.Connection) else None
        self.retained_connection = self.connection
        self.source_fixture_markers = []
        self.source_evidence_kind = "unspecified"
        self.source_kind = "outcome_revision_rows"
        self.source_manifest_validation = None
        self.source_basis = "unbound_in_memory_source"
        self.authority_eligible = False
        self.authority_reasons = []
        self.external_verification = None
        self.retained_source = None
        if isinstance(source, OutcomeRevisionStore):
            self.retained_connection = getattr(
                source, "retained_connection", None)
            self.retained_source = getattr(source, "retained_source", None)
            self.source_kind = getattr(
                source, "source_kind", "outcome_revision_store")
            self.source_basis = getattr(
                source, "source_basis", "unbound_in_memory_source")
            self.authority_eligible = bool(
                getattr(source, "authority_eligible", False))
            self.authority_reasons = list(
                getattr(source, "authority_reasons", []) or [])
            self.external_verification = copy.deepcopy(
                getattr(source, "external_verification", None))
            self.source_manifest_validation = copy.deepcopy(
                getattr(source, "source_manifest_validation", None))
            self.source_fixture_markers = list(
                getattr(source, "source_fixture_markers", []) or [])
            self.source_evidence_kind = getattr(
                source, "source_evidence_kind", "unspecified")
            self.revisions = copy.deepcopy(list(source.all_revisions()))
        elif isinstance(source, dict) and source.get(
                "manifestVersion") == TRAINING_LABEL_SOURCE_MANIFEST_VERSION:
            self.source_kind = "frozen_training_label_source_manifest"
            if isinstance(retained_source, (sqlite3.Connection,
                                           OutcomeRevisionStore)):
                self.retained_source = retained_source
            manifest_validation = validate_training_label_source_manifest(
                source, source=retained_source, verifier=source_verifier,
                require_verified=True)
            descriptors, validation = _c25_descriptors_from_source_manifest(
                source, validation=manifest_validation)
            self.revisions = descriptors
            self.source_manifest_validation = validation
            self.external_verification = copy.deepcopy(
                validation.get("externalVerification"))
            self.source_fixture_markers = list(
                validation.get("fixtureMarkers") or [])
            external_ok = bool(
                validation.get("externalVerified") is True
                and not self.source_fixture_markers)
            if validation.get("evidenceKind") == "contract_fixture" or \
                    source.get("contractFixtureOnly"):
                self.source_evidence_kind = "contract_fixture"
            elif validation.get("evidenceKind") == "synthetic_fixture" or \
                    source.get("syntheticOnly"):
                self.source_evidence_kind = "synthetic_fixture"
            elif self.source_fixture_markers:
                self.source_evidence_kind = "diagnostic_fixture"
            elif not external_ok:
                self.source_evidence_kind = "diagnostic_unverified_source"
            else:
                self.source_evidence_kind = "real"
            if external_ok and not self.source_fixture_markers:
                self.source_basis = "externally_verified_frozen_label_source_manifest"
                self.authority_eligible = True
                self.authority_reasons = []
            else:
                self.source_basis = "unverified_frozen_label_source_manifest"
                self.authority_eligible = False
                reasons = list(validation.get("authorityReasons") or [])
                if not reasons:
                    reasons = ["source_manifest_external_verification_not_established"]
                self.authority_reasons = sorted(set(reasons))
        else:
            if isinstance(source, dict):
                # Scan only container-level marker metadata, not every row
                # (row bodies are scanned individually in collect).
                marker_scan_source = {
                    key: value for key, value in source.items()
                    if key not in ("rows", "appearances", "appearance_revisions")}
            else:
                marker_scan_source = None
            self.source_fixture_markers = c25_collect_fixture_markers(
                marker_scan_source, root_label="source") if (
                    isinstance(marker_scan_source, dict)
                    and marker_scan_source) else []
            self.revisions = collect_outcome_revisions(source)
            if isinstance(source, sqlite3.Connection):
                self.source_kind = "sqlite_connection"
                self.source_basis = "retained_sqlite_database"
                self.authority_eligible = True
                self.authority_reasons = []
            elif isinstance(source, dict) and (
                    "appearances" in source
                    or "appearance_revisions" in source):
                self.source_kind = "serialized_outcome_source"
                self.source_basis = "unbound_in_memory_source"
            elif isinstance(source, dict):
                self.source_kind = "serialized_outcome_source"
                self.source_basis = "unbound_in_memory_source"
            else:
                self.source_kind = "outcome_revision_rows"
                self.source_basis = "unbound_in_memory_source"
            row_markers = sorted({
                marker for rev in self.revisions
                for marker in (rev.get("rowFixtureMarkers") or [])})
            merged_markers = sorted(
                set(self.source_fixture_markers) | set(row_markers))
            self.source_fixture_markers = merged_markers
            if merged_markers:
                self.source_evidence_kind = (
                    "contract_fixture"
                    if any("contractfixture" in str(marker).lower().replace(
                        "_", "").replace("-", "")
                        for marker in merged_markers)
                    else "diagnostic_fixture")
                self.authority_eligible = False
                self.authority_reasons = ["fixture_source_diagnostic"]
                for rev in self.revisions:
                    if rev.get("sourceIssues") or rev.get("rowFixtureMarkers"):
                        continue
                    if merged_markers and not rev.get("rowFixtureMarkers"):
                        # Container-level fixture marker applies to the whole
                        # source store; never relabel it real.
                        avail = rev["availability"]
                        avail["authoritative"] = False
                        avail["diagnosticOnly"] = True
                        avail["dateOnly"] = True
                        avail["evidenceQuality"] = "date_level_approximation"
                        labels = list(avail.get("approximationLabels") or [])
                        if "C02_FIXTURE_SOURCE_DIAGNOSTIC_ONLY" not in labels:
                            labels.append("C02_FIXTURE_SOURCE_DIAGNOSTIC_ONLY")
                        avail["approximationLabels"] = labels
                        avail.setdefault(
                            "cohortTag", "diagnostic_fixture_source")
                        rev.setdefault("sourceIssues", []).append(
                            "fixture_source_diagnostic")
                        rev.setdefault("rowFixtureMarkers", []).append(
                            "C02_FIXTURE_SOURCE_DIAGNOSTIC_ONLY")
            elif self.source_basis == "retained_sqlite_database":
                self.source_evidence_kind = "real"
                self.authority_eligible = True
                self.authority_reasons = []
            else:
                # D02: caller mappings / in-memory row stores (and adapters
                # wrapping them) are structurally readable but diagnostic only
                # until an independent retained source or trusted verifier
                # resolves the exact records.
                self.source_evidence_kind = "diagnostic_unbound_source"
                self.authority_eligible = False
                self.authority_reasons = ["unbound_in_memory_source"]
                for rev in self.revisions:
                    avail = rev["availability"]
                    avail["sourceRecordAuthoritative"] = bool(
                        avail.get("authoritative"))
                    avail["sourceRecordDiagnosticOnly"] = bool(
                        avail.get("diagnosticOnly"))
                    avail["sourceRecordCohortTag"] = avail.get("cohortTag")
                    avail["sourceRecordLabels"] = list(
                        avail.get("approximationLabels") or [])
                    avail["authoritative"] = False
                    avail["diagnosticOnly"] = True
                    labels = list(avail.get("approximationLabels") or [])
                    for label in ("C25_UNVERIFIED_SOURCE_DIAGNOSTIC_ONLY",
                                  "C25_NO_INDEPENDENT_RETAINED_SOURCE"):
                        if label not in labels:
                            labels.append(label)
                    avail["approximationLabels"] = labels
                    avail.setdefault("cohortTag",
                                     "diagnostic_unverified_source")
                    issues = list(rev.get("sourceIssues") or [])
                    if "unbound_in_memory_source" not in issues:
                        issues.append("unbound_in_memory_source")
                    rev["sourceIssues"] = issues
        self._c25_rebuild_index()

    def __deepcopy__(self, memo):
        clone = self.__class__.__new__(self.__class__)
        memo[id(self)] = clone
        for key, value in self.__dict__.items():
            if key in ("connection", "retained_connection", "_test_connection"):
                setattr(clone, key, value)
            else:
                setattr(clone, key, copy.deepcopy(value, memo))
        return clone

    def _c25_rebuild_index(self):
        self.by_key = defaultdict(list)
        for descriptor in self.revisions:
            self.by_key[tuple(descriptor["key"])].append(descriptor)
        for items in self.by_key.values():
            items.sort(key=lambda item: (
                replay.parse_timestamp(item["availability"]["availableAt"])
                if item["availability"].get("availableAt") else datetime.min.replace(
                    tzinfo=timezone.utc),
                1 if item["current"] else 0,
                item["revisionId"]))
        digest_items = []
        for key in sorted(self.by_key):
            for rev in self.by_key[key]:
                digest_items.append((
                    key[0], key[1], key[2], rev["revisionId"], rev["current"],
                    rev.get("knownUntil"), rev["availability"].get("availableAt"),
                    rev["availability"].get("evidenceQuality"),
                    rev.get("bodySha256"), rev.get("status"),
                    bool(rev.get("playedVerified")),
                    rev.get("sourceObservationId"),
                    tuple(rev.get("sourceIssues") or ())))
        self.digest = replay.canonical_sha256(digest_items)
        self.revision_count = len(self.revisions)
        self.current_count = sum(1 for rev in self.revisions if rev["current"])
        self.revision_table_count = sum(
            1 for rev in self.revisions if not rev["current"])
        self.blank_known_from_count = sum(
            1 for rev in self.revisions
            if not rev["availability"].get("authoritative"))
        self.recorded_known_from_count = sum(
            1 for rev in self.revisions
            if rev["availability"].get("authoritative"))
        self.source_validation_issue_counts = Counter(
            issue for rev in self.revisions
            for issue in (rev.get("sourceIssues") or ()))

    def _c25_with_trusted_verifier(self, verification):
        clone = copy.copy(self)
        clone.revisions = copy.deepcopy(self.revisions)
        for rev in clone.revisions:
            avail = rev["availability"]
            if "sourceRecordAuthoritative" in avail:
                avail["authoritative"] = bool(
                    avail.pop("sourceRecordAuthoritative"))
                avail["diagnosticOnly"] = bool(
                    avail.pop("sourceRecordDiagnosticOnly"))
                prior_tag = avail.pop("sourceRecordCohortTag", None)
                if prior_tag is None:
                    avail.pop("cohortTag", None)
                else:
                    avail["cohortTag"] = prior_tag
                prior_labels = avail.pop("sourceRecordLabels", None)
                if prior_labels is not None:
                    avail["approximationLabels"] = list(prior_labels)
                else:
                    avail["approximationLabels"] = [
                        label for label in (avail.get("approximationLabels") or [])
                        if label not in (
                            "C25_UNVERIFIED_SOURCE_DIAGNOSTIC_ONLY",
                            "C25_NO_INDEPENDENT_RETAINED_SOURCE")]
            rev["sourceIssues"] = [
                item for item in (rev.get("sourceIssues") or [])
                if item != "unbound_in_memory_source"]
        clone.authority_eligible = True
        clone.authority_reasons = []
        clone.source_basis = "trusted_source_verifier"
        clone.source_evidence_kind = "real"
        clone.external_verification = copy.deepcopy(verification)
        clone._c25_rebuild_index()
        return clone

    def all_revisions(self):
        return self.revisions

    def keys(self):
        return sorted(self.by_key)

    def summary(self):
        by_source = Counter(rev["sourceTable"] for rev in self.revisions)
        by_status = Counter(rev.get("status") for rev in self.revisions)
        return {
            "revisionContractVersion": REVISION_CONTRACT_VERSION,
            "trainingLabelSourceContractVersion":
                TRAINING_LABEL_SOURCE_CONTRACT_VERSION,
            "sourceKind": self.source_kind,
            "sourceEvidenceKind": self.source_evidence_kind,
            "sourceFixtureMarkers": list(self.source_fixture_markers),
            "sourceValidationIssues": dict(
                sorted(self.source_validation_issue_counts.items())),
            "revisionCount": self.revision_count,
            "currentRowCount": self.current_count,
            "historicalRevisionRowCount": self.revision_table_count,
            "recordedKnownFromCount": self.recorded_known_from_count,
            "blankOrApproximateKnownFromCount": self.blank_known_from_count,
            "distinctOutcomeKeys": len(self.by_key),
            "revisionsBySourceTable": dict(by_source),
            "revisionsByStatus": dict(by_status),
            "digest": self.digest,
        }

    def revisions_for(self, game, player, date):
        return list(self.by_key.get((str(date)[:10], str(game), str(player)), ()))

    def _selection_chain(self, revisions):
        chain = []
        correction_transitions = 0
        dnp_transitions = 0
        prior = None
        for rev in revisions:
            summary = _revision_summary(rev)
            if prior is not None:
                if (rev.get("bodySha256") != prior.get("bodySha256")
                        or rev.get("status") != prior.get("status")
                        or bool(rev.get("playedVerified")) != bool(prior.get("playedVerified"))):
                    correction_transitions += 1
                if bool(rev.get("playedVerified")) != bool(prior.get("playedVerified")):
                    dnp_transitions += 1
            chain.append(summary)
            prior = rev
        return chain, correction_transitions, dnp_transitions

    def _build_outcome(self, selected, chain, *, league=None, season=None,
                       selection_context=None, grading=False):
        row = {key: value for key, value in selected["body"].items()
               if key not in ("_known_from", "_known_until")}
        availability = selected["availability"]
        authoritative_timestamp = bool(
            availability.get("authoritative")
            and not availability.get("dateOnly")
            and availability.get("availableAt"))
        row["_known_from"] = (availability.get("availableAt")
                              if authoritative_timestamp else None)
        outcome = build_outcome_record(row, league=league, season=season)
        selected_summary = _revision_summary(selected)
        correction_transitions = sum(
            1 for first, second in zip(chain, chain[1:])
            if (first.get("bodySha256") != second.get("bodySha256")
                or first.get("status") != second.get("status")
                or first.get("playedVerified") != second.get("playedVerified")))
        dnp_transitions = sum(
            1 for first, second in zip(chain, chain[1:])
            if first.get("playedVerified") != second.get("playedVerified"))
        outcome.update({
            "outcomeVersion": OUTCOME_VERSION,
            "outcomeRevisionVersion": OUTCOME_REVISION_VERSION,
            "revisionContractVersion": REVISION_CONTRACT_VERSION,
            "revisionSourceContractVersion":
                TRAINING_LABEL_SOURCE_CONTRACT_VERSION,
            "revisionId": selected["revisionId"],
            "revisionSource": selected["sourceTable"],
            "revisionBodySha256": selected.get("bodySha256"),
            "sourceObservationId": selected.get("sourceObservationId"),
            "revisionKnownFrom": (availability.get("availableAt")
                                  if authoritative_timestamp else None),
            "revisionAvailableAt": availability.get("availableAt"),
            "revisionProvenance": selected_summary,
            "revisionChain": chain,
            "revisionChainSha256": replay.canonical_sha256(chain),
            "revisionTransitionCount": correction_transitions,
            "dnpTransitionCount": dnp_transitions,
            "sourceIssues": list(selected.get("sourceIssues") or []),
            "rowFixtureMarkers": list(selected.get("rowFixtureMarkers") or []),
            "authoritative": bool(availability.get("authoritative")),
            "diagnosticOnly": bool(availability.get("diagnosticOnly")),
            "cohortTag": availability.get("cohortTag"),
            "approximationLabels": list(availability.get("approximationLabels") or []),
        })
        if not self.authority_eligible:
            reasons = list(self.authority_reasons or ["unbound_or_unverified_source"])
            outcome["authorityReasons"] = reasons
            outcome["diagnosticReasons"] = reasons
        if grading:
            outcome["source"] = "current_appearances_final_rows_grading_only"
            outcome["gradingFinal"] = {
                "version": GRADING_FINAL_VERSION,
                "source": "current_appearances_final_rows_grading_only",
                "finalVerified": bool(selected.get("current")),
                "selectedRevision": selected_summary,
                "availableAt": availability.get("availableAt"),
                "evidenceQuality": availability.get("evidenceQuality"),
                "authoritative": bool(availability.get("authoritative")),
                "diagnosticOnly": bool(availability.get("diagnosticOnly")),
                "note": ("latest verified grading final; reused for grading only "
                         "and never an origin-known feature input"),
            }
            outcome["labelAsOfCutoff"] = None
        else:
            outcome["source"] = ("appearance_revisions_as_of_fit_cutoff"
                                 if selected["sourceTable"] == "appearance_revisions"
                                 else "appearances_as_of_fit_cutoff")
            outcome["gradingFinal"] = None
            outcome["labelAsOfCutoff"] = dict(selection_context or {})
        # DNP/missing outcomes never receive zero playing stats; build_outcome_record
        # already enforces this and the status/minutes are carried from the
        # selected revision, preserving DNP transitions.
        return outcome

    def resolve_as_of(self, game, player, date, cutoff, *, league=None,
                      season=None, require_authoritative=False,
                      include_diagnostic=True, strict_before=False):
        revisions = self.revisions_for(game, player, date)
        cutoff_res = replay.resolve_cutoff(cutoff, label="fit information cutoff")
        allowed = cutoff_res["latestAllowedInputAvailability"]
        allowed_dt = replay.parse_timestamp(allowed)
        eligible_explicit = []
        eligible_diagnostic = []
        eligible_ids = []
        future_ids = []
        superseded_ids = []
        non_authoritative_ids = []
        for rev in revisions:
            availability = rev["availability"]
            available = availability.get("availableAt")
            is_explicit = bool(availability.get("authoritative")
                               and not availability.get("dateOnly")
                               and available)
            if not available:
                non_authoritative_ids.append(rev["revisionId"])
                continue
            available_dt = replay.parse_timestamp(available)
            below = available_dt < allowed_dt if strict_before else available_dt <= allowed_dt
            if not below:
                future_ids.append(rev["revisionId"])
                continue
            known_until = rev.get("knownUntil")
            if known_until and replay.parse_timestamp(known_until) <= allowed_dt:
                superseded_ids.append(rev["revisionId"])
                continue
            if is_explicit:
                eligible_explicit.append(rev)
                eligible_ids.append(rev["revisionId"])
            else:
                eligible_diagnostic.append(rev)
                non_authoritative_ids.append(rev["revisionId"])
        selected = None
        selection_basis = "none"
        if eligible_explicit:
            selected = max(eligible_explicit, key=lambda rev: (
                replay.parse_timestamp(rev["availability"]["availableAt"]),
                1 if rev.get("current") else 0,
                1 if rev["sourceTable"] == "appearances" else 0,
                rev["revisionId"]))
            selection_basis = "recorded_observation"
        elif (eligible_diagnostic and include_diagnostic
              and not require_authoritative):
            selected = max(eligible_diagnostic, key=lambda rev: (
                replay.parse_timestamp(rev["availability"]["availableAt"]),
                1 if rev.get("current") else 0,
                1 if rev["sourceTable"] == "appearances" else 0,
                rev["revisionId"]))
            selection_basis = "diagnostic_date_level_approximation"
        elif eligible_diagnostic:
            non_authoritative_ids.extend(rev["revisionId"] for rev in eligible_diagnostic)
        chain, correction_transitions, dnp_transitions = self._selection_chain(revisions)
        context = {
            "cutoff": cutoff_res["value"],
            "cutoffBoundary": cutoff_res["boundary"],
            "cutoffSemantics": cutoff_res["semantics"],
            "cutoffDateOnly": cutoff_res["dateOnly"],
            "latestAllowedAvailability": allowed,
            "strictBefore": bool(strict_before),
            "fitCutoffInclusive": not strict_before,
            "requireAuthoritative": bool(require_authoritative),
        }
        if selected is None:
            status = ("no_authoritative_revision_known_at_cutoff"
                      if eligible_diagnostic else "unavailable_no_revision_known_at_cutoff")
            return {
                "status": status,
                "outcome": None,
                "selectedRevision": None,
                "selectionBasis": "none",
                "diagnosticOnly": False,
                "authoritative": False,
                "cutoff": cutoff_res["value"],
                "cutoffBoundary": cutoff_res["boundary"],
                "allowedAvailability": allowed,
                "eligibleRevisionIds": sorted(set(eligible_ids)),
                "excludedFutureRevisionIds": sorted(set(future_ids)),
                "excludedSupersededRevisionIds": sorted(set(superseded_ids)),
                "excludedNonAuthoritativeRevisionIds": sorted(set(non_authoritative_ids)),
                "diagnosticCandidateRevisionIds": sorted(
                    rev["revisionId"] for rev in eligible_diagnostic),
                "candidateCount": len(revisions),
                "revisions": chain,
                "laterCorrectionExcluded": bool(future_ids),
                "correctionTransitionCount": correction_transitions,
                "dnpTransitionCount": dnp_transitions,
                "preservesCorrections": True,
                "preservesDnpTransitions": True,
                "selectionContext": context,
            }
        outcome = self._build_outcome(
            selected, chain, league=league, season=season,
            selection_context=context, grading=False)
        return {
            "status": "resolved",
            "outcome": outcome,
            "selectedRevision": _revision_summary(selected),
            "selectionBasis": selection_basis,
            "diagnosticOnly": bool(selected["availability"].get("diagnosticOnly")),
            "authoritative": bool(selected["availability"].get("authoritative")),
            "cutoff": cutoff_res["value"],
            "cutoffBoundary": cutoff_res["boundary"],
            "allowedAvailability": allowed,
            "eligibleRevisionIds": sorted(set(eligible_ids + (
                [selected["revisionId"]]
                if selected["revisionId"] not in eligible_ids else []))),
            "excludedFutureRevisionIds": sorted(set(future_ids)),
            "excludedSupersededRevisionIds": sorted(set(superseded_ids)),
            "excludedNonAuthoritativeRevisionIds": sorted(set(non_authoritative_ids) - {selected["revisionId"]}),
            "candidateCount": len(revisions),
            "revisions": chain,
            "laterCorrectionExcluded": bool(future_ids),
            "correctionTransitionCount": correction_transitions,
            "dnpTransitionCount": dnp_transitions,
            "preservesCorrections": True,
            "preservesDnpTransitions": True,
            "selectionContext": context,
        }

    def resolve_grading_final(self, game, player, date, *, league=None,
                              season=None):
        revisions = self.revisions_for(game, player, date)
        if not revisions:
            return {
                "status": "unavailable_no_grading_final",
                "outcome": None,
                "selectedRevision": None,
                "finalVerified": False,
                "revisions": [],
            }
        current = [rev for rev in revisions if rev.get("current")]
        candidates = current or revisions
        selected = max(candidates, key=lambda rev: (
            1 if rev.get("current") else 0,
            replay.parse_timestamp(rev["availability"]["availableAt"])
            if rev["availability"].get("availableAt")
            else datetime.min.replace(tzinfo=timezone.utc),
            rev["revisionId"]))
        chain, correction_transitions, dnp_transitions = self._selection_chain(revisions)
        outcome = self._build_outcome(
            selected, chain, league=league, season=season, grading=True)
        outcome["dnpTransitionCount"] = dnp_transitions
        outcome["revisionTransitionCount"] = correction_transitions
        return {
            "status": "resolved",
            "outcome": outcome,
            "selectedRevision": _revision_summary(selected),
            "finalVerified": bool(selected.get("current")),
            "finalSource": "current_appearances_final_rows_grading_only",
            "revisions": chain,
            "correctionTransitionCount": correction_transitions,
            "dnpTransitionCount": dnp_transitions,
            "note": ("latest verified grading final; never used as origin-known "
                     "feature input"),
        }


def build_training_label_snapshot(source=None, *, fit_cutoff, date_range=None,
                                  outcome_ids=None, league=None, season=None,
                                  include_diagnostic_cohort=False,
                                  include_non_played=False,
                                  regular_season_only=True,
                                  require_authoritative=False, store=None,
                                  snapshot_id=None, scoring_weights=None,
                                  include_provisional_cohort=False,
                                  evidence_kind=None, source_verifier=None,
                                  retained_source=None):
    """Resolve training labels as known at ``fit_cutoff``.

    Uses ``appearance_revisions``/``appearances`` as-of selection rather than
    current grading finals.  Authoritative snapshots include only revisions
    with recorded timestamps and a verified C25 source binding (exact
    revision ID/body/observation/interval/quality plus scoring/scope identity).
    Date-only/blank/fixture-marked revisions are separated into a
    non-authoritative diagnostic cohort and excluded from default training
    data.  Fixture or diagnostic evidence kinds are always marked
    non-authoritative and can never be relabeled real.
    """
    requested_evidence_kind = (
        str(evidence_kind).strip().casefold() if evidence_kind else None)
    manifest_source = bool(
        store is None and isinstance(source, dict) and source.get(
            "manifestVersion") == TRAINING_LABEL_SOURCE_MANIFEST_VERSION)
    manifest_validation = None
    if store is not None:
        revision_store = store if isinstance(store, OutcomeRevisionStore) else (
            OutcomeRevisionStore(store))
    elif manifest_source:
        manifest_validation = validate_training_label_source_manifest(
            source, source=retained_source, verifier=source_verifier,
            require_verified=True)
        if not manifest_validation.get(
                "structuralValid", manifest_validation.get("valid")):
            raise ValueError(
                "frozen training label source manifest structurally rejected: "
                + ",".join(manifest_validation.get("reasons") or ["unknown"]))
        revision_store = OutcomeRevisionStore(
            source, source_verifier=source_verifier,
            retained_source=retained_source)
    else:
        revision_store = source if isinstance(source, OutcomeRevisionStore) else (
            OutcomeRevisionStore(source))
    fixture_evidence = bool(
        requested_evidence_kind in (
            "synthetic_fixture", "synthetic", "contract_fixture",
            "diagnostic_fixture", "diagnostic")
        or revision_store.source_fixture_markers)
    external_verified = False
    external_performed = False
    external_methods = []
    external_reasons = []
    if manifest_source:
        ext = (manifest_validation or {}).get("externalVerification") or {}
        external_performed = bool(ext.get("performed"))
        external_verified = bool(
            (manifest_validation or {}).get("externalVerified") is True
            and revision_store.authority_eligible
            and not fixture_evidence)
        external_reasons.extend(ext.get("reasons") or [])
        if ext.get("method"):
            external_methods.append(str(ext.get("method")))
        if not external_verified:
            external_reasons.extend(
                (manifest_validation or {}).get("authorityReasons") or [])
    elif revision_store.authority_eligible and not fixture_evidence:
        external_performed = True
        external_verified = True
        external_methods.append(revision_store.source_basis)
        if isinstance(revision_store.external_verification, dict):
            external_reasons.extend(
                revision_store.external_verification.get("reasons") or [])
    elif source_verifier is not None and not fixture_evidence:
        external_performed = True
        try:
            structural_manifest = build_training_label_source_manifest(
                revision_store)
            structural_entries = structural_manifest.get("entries") or []
            try:
                verdict = source_verifier(
                    manifest=structural_manifest, entries=structural_entries,
                    source=retained_source)
            except TypeError:
                verdict = source_verifier(structural_manifest)
            verified_flag, rejection_reason = _c25_source_verifier_outcome(
                verdict)
            if verified_flag and not revision_store.source_fixture_markers:
                verification = {
                    "version": TRAINING_LABEL_EXTERNAL_VERIFICATION_VERSION,
                    "required": bool(require_authoritative),
                    "performed": True,
                    "verified": True,
                    "outcome": "verified",
                    "method": "trusted_source_verifier",
                    "reasons": [],
                }
                revision_store = revision_store._c25_with_trusted_verifier(
                    verification)
                external_verified = True
                external_methods.append("trusted_source_verifier")
            else:
                external_reasons.append("source_verifier_rejected")
        except Exception as error:
            external_reasons.append("source_verifier_error")
    if not external_verified:
        external_reasons.extend(_c25_authority_reasons_for_store(revision_store))
        if not external_reasons:
            external_reasons.append(
                "source_manifest_external_verification_not_established")
        if fixture_evidence:
            external_reasons.append("fixture_evidence_kind")
    strict_external = bool(
        require_authoritative or external_performed or manifest_source
        or not revision_store.authority_eligible)
    external_outcome = (
        "verified" if external_verified else
        ("failed" if (external_performed or require_authoritative
                      or not revision_store.authority_eligible
                      or (manifest_validation or {}).get("externalVerification", {})
                      .get("outcome") == "failed") else "not_performed"))
    snapshot_external_verification = {
        "version": TRAINING_LABEL_EXTERNAL_VERIFICATION_VERSION,
        "required": bool(strict_external),
        "performed": bool(external_performed),
        "verified": bool(external_verified),
        "outcome": external_outcome,
        "method": "+".join(external_methods) if external_methods else None,
        "basis": revision_store.source_basis,
        "reasons": sorted(set(external_reasons)),
    }
    if date_range is not None:
        if isinstance(date_range, dict):
            start = date_range.get("from", date_range.get("start"))
            end = date_range.get("to", date_range.get("end"))
        else:
            start, end = date_range[0], date_range[1]
        start = str(start)[:10] if start not in (None, "") else None
        end = str(end)[:10] if end not in (None, "") else None
    else:
        start = end = None
    selected_outcome_ids = ({str(item) for item in outcome_ids}
                            if outcome_ids is not None else None)
    cutoff_res = replay.resolve_cutoff(fit_cutoff, label="fit cutoff")
    counts = Counter()
    primary_outcomes = {}
    diagnostic_outcomes = {}
    provisional_outcomes = {}
    diagnostic_candidates = {}
    correction_transition_ids = []
    dnp_transition_ids = []
    resolved_source_tables = Counter()
    revision_records = []
    all_dates = []
    for key in revision_store.keys():
        target_date, game, player = key
        oid = outcome_id(target_date, game, player)
        if selected_outcome_ids is not None and oid not in selected_outcome_ids:
            continue
        if start and target_date < start:
            continue
        if end and target_date > end:
            continue
        counts["candidateOutcomeCount"] += 1
        all_dates.append(target_date)
        resolved = revision_store.resolve_as_of(
            game, player, target_date, fit_cutoff, league=league, season=season,
            require_authoritative=False, include_diagnostic=True)
        if resolved.get("correctionTransitionCount"):
            counts["correctionTransitionsObserved"] += resolved["correctionTransitionCount"]
            correction_transition_ids.append(oid)
        if resolved.get("dnpTransitionCount"):
            counts["dnpTransitionsObserved"] += resolved["dnpTransitionCount"]
            dnp_transition_ids.append(oid)
        if resolved["status"] != "resolved" or resolved.get("outcome") is None:
            counts["unavailableRevisionCount"] += 1
            counts[f"resolutionStatus:{resolved['status']}"] += 1
            continue
        outcome = resolved["outcome"]
        outcome_regular = is_regular_season_game(outcome.get("gameId"))
        outcome_played = bool(outcome.get("playedVerified"))
        is_diagnostic = bool(
            resolved.get("diagnosticOnly")
            or not resolved.get("authoritative"))
        completion_status = _c25_final_completion_status(
            getattr(revision_store, "connection", None),
            game, player, fit_cutoff)
        if _c25_completion_blocks(completion_status):
            counts["completionBlockedExcluded"] += 1
            revision_records.append({
                "outcomeId": oid, "revisionId": outcome.get("revisionId"),
                "revisionSource": outcome.get("revisionSource"),
                "availableAt": outcome.get("revisionAvailableAt"),
                "authoritative": False, "diagnosticOnly": True,
                "status": outcome.get("status"),
                "playedVerified": outcome_played,
                "targetDate": target_date,
                "regularSeason": outcome_regular,
                "completionBlocked": True,
                "completionReason": (
                    completion_status or {}).get("reason")
                    or (completion_status or {}).get("completionState"),
            })
            continue
        scoring_classification = (
            grading_evidence.ml_outcome_classification(outcome, scoring_weights)
            if scoring_weights is not None else None)
        scoring_state = (scoring_classification or {}).get("resultState")
        scoring_availability = (
            ((scoring_classification or {}).get("grade") or {}).get("availability")
            if scoring_classification is not None else None)
        scoring_status = (
            ((scoring_classification or {}).get("scoring") or {}).get("status")
            if scoring_classification is not None else None)
        scoring_authoritative = (
            grading_evidence.is_authoritative_played(scoring_classification)
            if scoring_classification is not None else True)
        scoring_provisional = (
            grading_evidence.is_provisional_played(scoring_classification)
            if scoring_classification is not None else False)
        revision_records.append({
            "outcomeId": oid, "revisionId": outcome.get("revisionId"),
            "revisionSource": outcome.get("revisionSource"),
            "availableAt": outcome.get("revisionAvailableAt"),
            "authoritative": bool(not is_diagnostic and not fixture_evidence),
            "diagnosticOnly": bool(is_diagnostic or fixture_evidence),
            "status": outcome.get("status"),
            "playedVerified": outcome_played,
            "targetDate": target_date,
            "regularSeason": outcome_regular,
            "resultState": scoring_state,
            "gradeAvailability": scoring_availability,
            "scoringEvidenceStatus": scoring_status,
        })
        if is_diagnostic:
            counts["diagnosticRevisionsResolved"] += 1
            if not revision_store.authority_eligible and not fixture_evidence:
                counts["unverifiedSourceDiagnosticResolved"] += 1
            if regular_season_only and not outcome_regular:
                counts["diagnosticNonRegularSeasonExcluded"] += 1
                continue
            if not outcome_played and not include_non_played:
                counts["diagnosticNonPlayedExcluded"] += 1
                continue
            diagnostic_outcomes[oid] = outcome
            continue
        counts["authoritativeRevisionsResolved"] += 1
        resolved_source_tables[str(outcome.get("revisionSource") or "unknown")] += 1
        if regular_season_only and not outcome_regular:
            counts["nonRegularSeasonExcluded"] += 1
            continue
        if not outcome_played and not include_non_played:
            counts["nonPlayedExcluded"] += 1
            continue
        if require_authoritative and is_diagnostic:
            counts["nonAuthoritativeExcluded"] += 1
            continue
        if scoring_weights is not None:
            if scoring_state in {"unknown_incomplete", "corrupt_contradictory"}:
                counts["unknownOrCorruptEvidenceExcluded"] += 1
                if scoring_state == "unknown_incomplete":
                    counts["unknownIncompleteExcluded"] += 1
                else:
                    counts["corruptContradictoryExcluded"] += 1
                continue
            if scoring_state == "verified_dnp":
                counts["nonPlayedExcluded"] += 1
                continue
            if scoring_provisional:
                counts["provisionalUnverifiedDisciplineExcluded"] += 1
                counts["unverifiedScoringEvidenceExcluded"] += 1
                provisional_outcomes[oid] = {
                    **outcome,
                    "resultState": scoring_state,
                    "gradeAvailability": scoring_availability,
                    "scoringEvidenceStatus": scoring_status,
                    "authoritative": False,
                    "diagnosticOnly": True,
                    "cohortTag": "diagnostic_provisional_unverified_scoring_evidence",
                    "provisionalSummary": grading_evidence.provisional_summary(
                        scoring_classification),
                }
                continue
            if not scoring_authoritative:
                counts["unavailableScoringEvidenceExcluded"] += 1
                counts["unverifiedScoringEvidenceExcluded"] += 1
                continue
        primary_outcomes[oid] = outcome
        counts["includedOutcomeCount"] += 1
        if scoring_authoritative and scoring_weights is not None:
            counts["authoritativeScoringEvidenceIncluded"] += 1
    # Primary outcomes are authoritative by construction.  Optional diagnostic
    # cohort inclusion is explicit and remains separately tagged so default
    # production training data never silently mixes approximations.
    if include_diagnostic_cohort and not fixture_evidence:
        for oid, outcome in diagnostic_outcomes.items():
            merged = dict(outcome)
            if not merged.get("cohortTag"):
                merged["cohortTag"] = "diagnostic_date_level_approximation"
            merged["diagnosticOnly"] = True
            merged["authoritative"] = False
            primary_outcomes[oid] = merged
            counts["diagnosticIncludedInPrimary"] += 1
    if fixture_evidence:
        # Fixture/diagnostic sources keep a structurally inspectable snapshot
        # projection, but every member is explicitly non-authoritative and can
        # never be relabeled real.
        for oid, outcome in diagnostic_outcomes.items():
            outcome_regular = is_regular_season_game(outcome.get("gameId"))
            if regular_season_only and not outcome_regular:
                continue
            if not outcome.get("playedVerified") and not include_non_played:
                continue
            merged = dict(outcome)
            merged["authoritative"] = False
            merged["diagnosticOnly"] = True
            merged["cohortTag"] = "diagnostic_fixture_source"
            labels = list(merged.get("approximationLabels") or [])
            if "C02_FIXTURE_SOURCE_DIAGNOSTIC_ONLY" not in labels:
                labels.append("C02_FIXTURE_SOURCE_DIAGNOSTIC_ONLY")
            merged["approximationLabels"] = labels
            primary_outcomes[oid] = merged
            counts["fixtureDiagnosticIncludedInPrimary"] += 1
        diagnostic_outcomes = {}
    included_dates = [str(outcome.get("targetDate"))[:10]
                      for outcome in primary_outcomes.values()]
    scoring_identity = c25_scoring_identity(scoring_weights)
    source_evidence_kind = (
        requested_evidence_kind or revision_store.source_evidence_kind or "real")
    if fixture_evidence:
        source_evidence_kind = (
            "contract_fixture" if requested_evidence_kind == "contract_fixture"
            or revision_store.source_evidence_kind == "contract_fixture"
            else "synthetic_fixture")
    elif not external_verified or not revision_store.authority_eligible:
        # D02: synthetic relabeling cannot promote an unbound source to real.
        source_evidence_kind = "diagnostic_unverified_source"
    source_fixture_markers = sorted(set(
        revision_store.source_fixture_markers) | {
        marker for outcome in primary_outcomes.values()
        for marker in (
            outcome.get("rowFixtureMarkers") or [])})
    if fixture_evidence:
        # Fixture/diagnostic evidence never carries real training authority.
        for oid in list(primary_outcomes):
            outcome = dict(primary_outcomes[oid])
            outcome["authoritative"] = False
            outcome["diagnosticOnly"] = True
            outcome.setdefault("cohortTag", "diagnostic_fixture_source")
            labels = list(outcome.get("approximationLabels") or [])
            if "C02_FIXTURE_SOURCE_DIAGNOSTIC_ONLY" not in labels:
                labels.append("C02_FIXTURE_SOURCE_DIAGNOSTIC_ONLY")
            outcome["approximationLabels"] = labels
            primary_outcomes[oid] = outcome
    source_binding_entries = _c25_expected_snapshot_binding_entries(
        revision_store, primary_outcomes, scoring_weights=scoring_weights,
        league=league, season=season)
    if fixture_evidence:
        for entry in source_binding_entries:
            entry["authoritative"] = False
            entry["diagnosticOnly"] = True
            # Fixture labels are diagnostic evidence: downgrade quality so
            # fit-manifest normalization can never re-authorize them from a
            # recorded timestamp.
            entry["evidenceQuality"] = "date_level_approximation"
            entry["sourceKind"] = "diagnostic_fixture_source"
            entry["fixtureDiagnostic"] = True
            if entry.get("sourceIssues") is None:
                entry["sourceIssues"] = []
            if not entry["sourceIssues"]:
                entry["sourceIssues"] = ["fixture_evidence_diagnostic_only"]
        source_fixture_markers = sorted(set(
            source_fixture_markers) | {"C02_FIXTURE_SOURCE_DIAGNOSTIC_ONLY"})
    # Bind league/season scope consistently; mixed scopes cannot authenticate.
    entry_leagues = {
        str(item.get("leagueId")) for item in source_binding_entries
        if item.get("leagueId") not in (None, "")}
    entry_seasons = {
        str(item.get("season")) for item in source_binding_entries
        if item.get("season") not in (None, "")}
    if league not in (None, ""):
        for entry in source_binding_entries:
            if entry.get("leagueId") in (None, ""):
                entry["leagueId"] = str(league)
        entry_leagues = {str(league)}
    if season not in (None, ""):
        for entry in source_binding_entries:
            if entry.get("season") in (None, ""):
                entry["season"] = str(season)
        entry_seasons = {str(season)}
    snapshot_league = (
        str(league) if league not in (None, "") else (
            next(iter(entry_leagues)) if len(entry_leagues) == 1 else None))
    snapshot_season = (
        str(season) if season not in (None, "") else (
            next(iter(entry_seasons)) if len(entry_seasons) == 1 else None))
    mixed_scope = bool(len(entry_leagues) > 1 or len(entry_seasons) > 1)
    input_entries = []
    max_entries = []
    for source_table in sorted({str(item.get("sourceTable") or "unknown")
                                for item in source_binding_entries}):
        group_entries = [
            item for item in source_binding_entries
            if str(item.get("sourceTable") or "unknown") == source_table]
        group_members = []
        for item in group_entries:
            group_members.append({
                "source": item.get("sourceTable"),
                "revisionId": item.get("revisionId"),
                "availableAt": item.get("availableAt") or item.get("knownFrom"),
                "knownFrom": item.get("knownFrom"),
                "dateOnly": bool(item.get("dateOnly")),
                "evidenceQuality": item.get("evidenceQuality"),
                "authoritative": bool(item.get("authoritative"))
                and not bool(item.get("sourceIssues")),
                "diagnosticOnly": bool(item.get("diagnosticOnly")),
                "approximationLabels": list(
                    item.get("approximationLabels") or []),
            })
        revision_digest = replay.canonical_sha256(sorted(
            (str(item.get("outcomeId")), item.get("revisionId"))
            for item in group_entries))
        group_entry = _aggregate_input_entries(
            source_table, f"{source_table}:{revision_digest}", group_members,
            role="training_label_snapshot", extra_labels=[
                "TRAINING_LABELS_AS_KNOWN_AT_FIT_CUTOFF"],
            include_components=False,
            extra={"outcomeCount": len(group_entries),
                   "outcomeIdsSha256": replay.canonical_sha256(sorted(
                       str(item.get("outcomeId")) for item in group_entries))})
        if group_entry is not None:
            input_entries.append(group_entry)
            if group_entry.get("availableAt"):
                max_entries.append(group_entry)
    max_entry = (max(max_entries,
                     key=lambda entry: replay.parse_timestamp(entry["availableAt"]))
                 if max_entries else None)
    max_availability = max_entry.get("availableAt") if max_entry else None
    worst_quality = _worst_quality(input_entries) if input_entries else "unknown"
    source_manifest_sha = c25_source_manifest_digest(source_binding_entries)
    member_outcome_ids = sorted(str(oid) for oid in primary_outcomes)
    outcome_set_sha = replay.canonical_sha256(sorted(
        (str(oid), c25_outcome_payload_sha256(outcome),
         str(item.get("revisionId")))
        for oid, outcome in primary_outcomes.items()
        for item in [next(
            (entry for entry in source_binding_entries
             if str(entry.get("outcomeId")) == str(oid)), {})]))
    inputs_sha = replay.canonical_sha256(input_entries)
    if fixture_evidence and revision_store.source_fixture_markers:
        snapshot_source_kind = "diagnostic_fixture_source"
    elif not external_verified or not revision_store.authority_eligible:
        snapshot_source_kind = (
            "unverified_frozen_label_source_manifest"
            if revision_store.source_kind ==
            "frozen_training_label_source_manifest"
            else "diagnostic_unverified_source")
    elif revision_store.source_kind == "frozen_training_label_source_manifest":
        snapshot_source_kind = "frozen_label_source_manifest"
    else:
        snapshot_source_kind = "verified_revision_store"
    source_binding = {
        "contractVersion": TRAINING_LABEL_SOURCE_CONTRACT_VERSION,
        "sourceKind": snapshot_source_kind,
        "sourceBasis": revision_store.source_basis,
        "externalVerification": copy.deepcopy(snapshot_external_verification),
        "sourceManifestVersion": TRAINING_LABEL_SOURCE_MANIFEST_VERSION,
        "sourceManifestSha256": source_manifest_sha,
        "sourceStoreDigest": revision_store.digest,
        "sourceStoreSummary": revision_store.summary(),
        "memberOutcomeIds": member_outcome_ids,
        "entries": source_binding_entries,
        "scoringVersion": scoring_identity["scoringVersion"],
        "scoringWeightsSha256": scoring_identity["scoringWeightsSha256"],
        "leagueId": snapshot_league,
        "season": snapshot_season,
        "fixtureMarkers": source_fixture_markers,
        "evidenceKind": source_evidence_kind,
        "mixedScope": mixed_scope,
    }
    authoritative = bool(
        primary_outcomes and not fixture_evidence
        and external_verified and revision_store.authority_eligible
        and all(bool(outcome.get("authoritative"))
                and not outcome.get("diagnosticOnly")
                for outcome in primary_outcomes.values())
        and all(bool(entry.get("authoritative"))
                and not bool(entry.get("sourceIssues"))
                and not bool(entry.get("dateOnly"))
                and str(entry.get("evidenceQuality")) in
                replay.AUTHORITATIVE_INPUT_EVIDENCE_QUALITIES
                for entry in source_binding_entries)
        and all(bool(entry.get("authoritative")) for entry in input_entries)
        and (scoring_weights is None
             or all(entry.get("labelStatus") == "authoritative"
                    and entry.get("labelValue") is not None
                    for entry in source_binding_entries)))
    if authoritative is False:
        authority_reasons = []
        if fixture_evidence:
            authority_reasons.append("fixture_evidence_kind")
        if not external_verified:
            authority_reasons.extend(
                snapshot_external_verification.get("reasons") or [])
        if not revision_store.authority_eligible:
            authority_reasons.extend(_c25_authority_reasons_for_store(
                revision_store))
        if not authority_reasons:
            authority_reasons.append(
                "missing_or_diagnostic_label_source_evidence")
        source_binding["authorityReasons"] = sorted(set(authority_reasons))
    primary_date_range = {
        "from": min(included_dates) if included_dates else None,
        "to": max(included_dates) if included_dates else None,
    }
    revision_digest = replay.canonical_sha256(revision_records)
    snapshot = {
        "snapshotVersion": TRAINING_LABEL_SNAPSHOT_VERSION,
        "sourceContractVersion": TRAINING_LABEL_SOURCE_CONTRACT_VERSION,
        "revisionContractVersion": REVISION_CONTRACT_VERSION,
        "cutoffContractVersion": replay.CUTOFF_CONTRACT_VERSION,
        "snapshotId": snapshot_id or "pending",
        "snapshotSha256": None,
        "outcomeRevisionDigest": revision_digest,
        "fitInformationCutoff": cutoff_res["value"],
        "fitInformationCutoffBoundary": cutoff_res["boundary"],
        "fitInformationCutoffSemantics": cutoff_res["semantics"],
        "fitInformationCutoffDateOnly": cutoff_res["dateOnly"],
        "fitInformationCutoffLatestIncludedDate": cutoff_res["latestIncludedDate"],
        "latestAllowedInputAvailability": cutoff_res["latestAllowedInputAvailability"],
        "sourceKind": source_binding["sourceKind"],
        "sourceEvidenceKind": source_evidence_kind,
        "sourceFixtureMarkers": source_fixture_markers,
        "externalVerification": copy.deepcopy(snapshot_external_verification),
        "authorityReasons": list(source_binding.get("authorityReasons") or []),
        "downgradedToDiagnostic": bool(not authoritative),
        "scoringVersion": scoring_identity["scoringVersion"],
        "scoringWeights": (
            copy.deepcopy(scoring_identity["scoringWeights"])
            if scoring_identity["scoringWeights"] is not None else None),
        "scoringWeightsSha256": scoring_identity["scoringWeightsSha256"],
        "scoringEvaluated": bool(scoring_weights is not None),
        "leagueId": snapshot_league,
        "season": snapshot_season,
        "outcomeSetSha256": outcome_set_sha,
        "inputsSha256": inputs_sha,
        "sourceBinding": source_binding,
        "selectionPolicy": {
            "asOf": "appearance_revisions+appearances_as_known_at_fit_cutoff",
            "inclusiveOfFitCutoff": True,
            "authoritativeDefault": True,
            "dateOnlyDiagnosticCohortSeparated": True,
            "includeDiagnosticCohort": bool(include_diagnostic_cohort),
            "requireAuthoritative": bool(require_authoritative),
            "regularSeasonOnly": bool(regular_season_only),
            "playedOnly": not include_non_played,
            "preserveCorrections": True,
            "preserveDnpTransitions": True,
            "sourceBindingContractVersion":
                TRAINING_LABEL_SOURCE_CONTRACT_VERSION,
        },
        "outcomes": primary_outcomes,
        "outcomeIds": sorted(primary_outcomes),
        "trainingOutcomeIds": sorted(primary_outcomes),
        "diagnosticCohort": {
            "cohortTag": "diagnostic_date_level_approximation",
            "authoritative": False,
            "diagnosticOnly": True,
            "outcomeCount": len(diagnostic_outcomes),
            "outcomeIds": sorted(diagnostic_outcomes),
            "outcomes": diagnostic_outcomes,
            "reasons": {
                oid: list(outcome.get("diagnosticReasons")
                          or source_binding.get("authorityReasons") or [])
                for oid, outcome in diagnostic_outcomes.items()},
            "sourceAuthorityReasons": list(
                source_binding.get("authorityReasons") or []),
            "excludedFromPrimary": not include_diagnostic_cohort,
            "note": ("date-only, blank known-from, unverified source or fixture-"
                     "marked revisions "
                     "are conservative non-authoritative approximations; never "
                     "qualify for an authoritative point-in-time gate"),
        },
        "provisionalScoringCohort": {
            "recordType": "provisional_historical_summary",
            "cohortTag": "diagnostic_provisional_unverified_scoring_evidence",
            "authoritative": False,
            "diagnosticOnly": True,
            "outcomeCount": len(provisional_outcomes),
            "outcomeIds": sorted(provisional_outcomes),
            "outcomes": provisional_outcomes,
            "excludedFromPrimary": True,
            "includedInPrimary": bool(include_provisional_cohort),
            "scoringWeights": (json.loads(json.dumps(scoring_weights))
                               if scoring_weights is not None else None),
            "requiredInputs": (
                grading_evidence.required_scoring_inputs(scoring_weights)
                if scoring_weights is not None else []),
            "disciplineRequired": (
                grading_evidence.is_discipline_required(scoring_weights)
                if scoring_weights is not None else False),
            "reason": "DISCIPLINE_UNVERIFIED_REQUIRED",
            "note": ("Verified played outcomes whose required technical/flagrant "
                     "discipline evidence is unverified under the exact league "
                     "weights; kept separate from authoritative training labels."),
        },
        "dateRange": primary_date_range,
        "candidateDateRange": {
            "from": min(all_dates) if all_dates else None,
            "to": max(all_dates) if all_dates else None,
        },
        "maxInputAvailability": max_availability,
        "maxInputAvailabilitySource": (max_entry.get("source")
                                       if max_entry else None),
        "maxInputAvailabilityEvidenceQuality": worst_quality,
        "authoritative": authoritative,
        "diagnosticOnly": not authoritative,
        "inputs": input_entries,
        "counts": dict(counts),
        "correctionTransitionsObserved": counts.get("correctionTransitionsObserved", 0),
        "dnpTransitionsObserved": counts.get("dnpTransitionsObserved", 0),
        "correctionTransitionOutcomeIds": sorted(
            set(correction_transition_ids)),
        "dnpTransitionOutcomeIds": sorted(set(dnp_transition_ids)),
        "resolvedRevisionSources": dict(resolved_source_tables),
        "revisionStoreSummary": revision_store.summary(),
    }
    if not revision_store.authority_eligible and not fixture_evidence:
        snapshot["counts"]["unverifiedSourceResolvedCount"] = counts.get(
            "unverifiedSourceDiagnosticResolved", 0)
        snapshot["counts"]["unverifiedSourceExcludedFromPrimary"] = len(
            diagnostic_outcomes)
    snapshot_sha = c25_snapshot_sha256(snapshot)
    snapshot["snapshotSha256"] = snapshot_sha
    snapshot["snapshotId"] = snapshot_id or (
        f"training-label-snapshot:{snapshot_sha[:16]}")
    source_binding["snapshotSha256"] = snapshot_sha
    source_binding["fullSnapshotSha256"] = snapshot_sha
    return snapshot


def _c25_engineering_sqlite_fixture_store(rows=None, *, payload=None):
    """Materialize engineering fixture rows into an in-memory retained DB.

    Used only by deterministic synthetic fixture builders/tests to exercise
    the independent retained-record path; never used by production loaders.
    """
    rows = list(rows or ())
    payload = dict(payload or {})
    appearance_rows = list(payload.get("appearances") or ())
    revision_rows = list(payload.get("appearance_revisions") or ())
    conn = sqlite3.connect(":memory:")
    conn.execute(
        "CREATE TABLE appearances (game TEXT NOT NULL, player TEXT NOT NULL, "
        "date TEXT NOT NULL, body BLOB NOT NULL, known_from TEXT)")
    conn.execute(
        "CREATE TABLE appearance_revisions (game TEXT NOT NULL, "
        "player TEXT NOT NULL, date TEXT NOT NULL, known_from TEXT, "
        "known_until TEXT, body BLOB NOT NULL)")

    def _pack_row(row):
        body = {
            key: value for key, value in row.items()
            if key not in ("known_from", "known_until", "current",
                           "knownFrom", "knownUntil", "sourceTable")}
        return replay.pack(body)

    for row in rows:
        if not isinstance(row, dict):
            continue
        known_from = row.get("known_from", row.get("knownFrom"))
        known_until = row.get("known_until", row.get("knownUntil"))
        current = bool(row.get("current", True))
        if current and known_until in (None, ""):
            conn.execute(
                "INSERT INTO appearances VALUES (?,?,?,?,?)",
                (str(row.get("game")), str(row.get("player")),
                 str(row.get("date"))[:10], _pack_row(row), known_from))
        else:
            conn.execute(
                "INSERT INTO appearance_revisions VALUES (?,?,?,?,?,?)",
                (str(row.get("game")), str(row.get("player")),
                 str(row.get("date"))[:10], known_from, known_until,
                 _pack_row(row)))
    for row in appearance_rows:
        if not isinstance(row, dict):
            continue
        known_from = row.get("known_from", row.get("knownFrom"))
        conn.execute(
            "INSERT INTO appearances VALUES (?,?,?,?,?)",
            (str(row.get("game")), str(row.get("player")),
             str(row.get("date"))[:10], _pack_row(row), known_from))
    for row in revision_rows:
        if not isinstance(row, dict):
            continue
        known_from = row.get("known_from", row.get("knownFrom"))
        known_until = row.get("known_until", row.get("knownUntil"))
        conn.execute(
            "INSERT INTO appearance_revisions VALUES (?,?,?,?,?,?)",
            (str(row.get("game")), str(row.get("player")),
             str(row.get("date"))[:10], known_from, known_until,
             _pack_row(row)))
    conn.commit()
    return OutcomeRevisionStore(conn)


def build_fixture_revision_store(package):
    """Build an OutcomeRevisionStore from a fixture package appearance rows.

    The rows are materialized into an in-memory retained SQLite revision
    fixture (``appearances`` + ``appearance_revisions`` tables) so contract
    tests exercise the independent retained-record resolution path rather
    than a caller mapping.  This is engineering fixture evidence only.
    """
    data = package.get("data", package) if isinstance(package, dict) else package
    rows = list(data.get("appearances") or ())
    return _c25_engineering_sqlite_fixture_store(rows)


def _appearance_history_member(row):
    raw = row.get("_known_from")
    if raw in (None, ""):
        raw = row.get("known_from", row.get("knownFrom"))
    if isinstance(raw, datetime):
        raw = raw.astimezone(timezone.utc).isoformat()
    row_date = str(row.get("date") or "")[:10]
    labels = []
    if raw in (None, ""):
        raw = row_date or None
        quality = "date_level_approximation"
        date_only = True
        labels.extend(("LEGACY_BLANK_KNOWN_FROM_DATE_LEVEL_APPROXIMATION",
                       "DIAGNOSTIC_COHORT_ONLY"))
    elif replay._is_date_only_cutoff(raw):
        quality = "date_level_approximation"
        date_only = True
        labels.append("DATE_ONLY_APPEARANCE_KNOWN_FROM_APPROXIMATION")
    else:
        quality = "recorded_observation"
        date_only = False
    revision_id = _row_revision_identity(
        "appearances", row,
        known_from_raw=row.get("_known_from", row.get("known_from",
                                                     row.get("knownFrom"))),
        known_until_raw=row.get("_known_until", row.get("known_until",
                                                       row.get("knownUntil"))),
        kind="appearance_history_row")
    entry = _make_input_entry(
        "appearances", revision_id,
        replay.canonical_timestamp(raw, label="known_from")
        if raw and not date_only else raw,
        quality=quality, date_only=date_only, role="player_history",
        subject=str(row.get("player")) if row.get("player") is not None else None,
        game_id=str(row.get("game")) if row.get("game") is not None else None,
        player_id=str(row.get("player")) if row.get("player") is not None else None,
        extra_labels=labels)
    entry["rowDate"] = row_date
    entry["rowStatus"] = str(row.get("status") or "played")
    known_until = row.get("_known_until", row.get("known_until", row.get("knownUntil")))
    if known_until not in (None, ""):
        try:
            entry["knownUntil"] = replay.canonical_timestamp(
                known_until, label="known_until")
        except Exception:
            entry["knownUntil"] = str(known_until)
    return entry


def _team_history_member(row):
    raw = row.get("_known_from")
    if raw in (None, ""):
        raw = row.get("known_from", row.get("knownFrom"))
    if isinstance(raw, datetime):
        raw = raw.astimezone(timezone.utc).isoformat()
    row_date = str(row.get("date") or "")[:10]
    labels = []
    if raw in (None, ""):
        raw = row_date or None
        quality = "date_level_approximation"
        date_only = True
        labels.extend(("LEGACY_BLANK_AVAILABILITY_TEAM_ROW_DATE_LEVEL_APPROXIMATION",
                       "DIAGNOSTIC_COHORT_ONLY"))
    elif replay._is_date_only_cutoff(raw):
        quality = "date_level_approximation"
        date_only = True
        labels.append("DATE_ONLY_TEAM_KNOWN_FROM_APPROXIMATION")
    else:
        quality = "recorded_observation"
        date_only = False
    revision_id = _row_revision_identity(
        "teamGames", row,
        known_from_raw=row.get("_known_from", row.get("known_from",
                                                     row.get("knownFrom"))),
        known_until_raw=row.get("_known_until", row.get("known_until",
                                                       row.get("knownUntil"))),
        kind="team_game_row")
    entry = _make_input_entry(
        "teamGames", revision_id,
        replay.canonical_timestamp(raw, label="known_from")
        if raw and not date_only else raw,
        quality=quality, date_only=date_only, role="team_game_context",
        subject=str(row.get("team")) if row.get("team") is not None else None,
        game_id=str(row.get("game")) if row.get("game") is not None else None,
        extra_labels=labels)
    entry["rowDate"] = row_date
    entry["teamId"] = str(row.get("team")) if row.get("team") is not None else None
    return entry


def _role_event_member(event):
    raw = event.get("knownFrom")
    if isinstance(raw, datetime):
        raw = raw.astimezone(timezone.utc).isoformat()
    available_raw = event.get("availableFrom") or event.get("available_from")
    if isinstance(available_raw, datetime):
        available_raw = available_raw.astimezone(timezone.utc).isoformat()
    # The effective availability timestamp (observed/correction time) governs
    # evidence provenance when the resolver supplied one; claimed knownFrom is
    # retained for documentation but cannot by itself claim authority.
    provenance_raw = available_raw or raw
    event_source = str(event.get("source") or "")
    provenance = str(event.get("provenanceStatus")
                     or event.get("provenance_status") or "")
    supplied_quality = str(event.get("evidenceQuality") or "")
    labels = []
    date_only = False
    if event_source == "derived_from_team_change" or provenance == "derived_conservative_bound":
        quality = "derived_conservative_bound"
        labels.extend(("DERIVED_TRADE_EVENT_NON_AUTHORITATIVE",
                       "DERIVED_TRADE_EVENT_FROM_TEAM_CHANGE"))
        if provenance_raw not in (None, ""):
            date_only = bool(replay._is_date_only_cutoff(provenance_raw))
            if date_only:
                quality = "date_level_approximation"
        else:
            quality = "unknown"
    elif provenance_raw in (None, ""):
        raw = None
        quality = "unknown"
        labels.append("ROLE_EVENT_KNOWN_FROM_MISSING")
    elif replay._is_date_only_cutoff(provenance_raw):
        date_only = True
        quality = "date_level_approximation"
        labels.append("DATE_ONLY_ROLE_EVENT_AVAILABILITY_APPROXIMATION")
    elif provenance in ("verified_publication",) or supplied_quality == "verified_publication":
        quality = "verified_publication"
        labels.append("VERIFIED_ROLE_EVENT_PUBLICATION")
    elif provenance in ("recorded_observation",) or supplied_quality == "recorded_observation":
        quality = "recorded_observation"
    elif provenance in ("legacy_unknown_time",):
        quality = "unknown"
        labels.append("ROLE_EVENT_KNOWN_FROM_UNKNOWN_LEGACY")
    elif provenance in ("documented_claim_unverified", "legacy_unverified_claim",
                        "legacy_unverified_date_only_claim") or supplied_quality == "documented_claim_unverified":
        quality = "unknown"
        labels.append("ROLE_EVENT_CLAIMED_PUBLICATION_UNVERIFIED")
    else:
        quality = supplied_quality if supplied_quality in replay.INPUT_EVIDENCE_QUALITIES else "unknown"
        if quality == "unknown":
            labels.append("ROLE_EVENT_AVAILABILITY_UNKNOWN")
    if event.get("effectiveDate") and provenance_raw in (None, ""):
        labels.append("ROLE_EVENT_EFFECTIVE_DATE_ONLY_NO_KNOWN_FROM")
    selected_revision = event.get("revisionId") or event.get("roleEventRevisionId")
    derived_event = (event_source == "derived_from_team_change"
                     or provenance == "derived_conservative_bound")
    if selected_revision and not derived_event:
        revision_id = f"roleEvents:{selected_revision}"
    else:
        # Preserve the historical derived-trade member identity for existing
        # contract fixtures while availability reflects the actual source
        # revision time; stored manual role-event versions use the selected
        # revision identity above.
        revision_id = _row_revision_identity(
            "roleEvents", event, known_from_raw=provenance_raw, kind="role_event")
    entry = _make_input_entry(
        "roleEvents", revision_id,
        replay.canonical_timestamp(provenance_raw, label="availableFrom")
        if provenance_raw and not date_only else provenance_raw,
        quality=quality, date_only=date_only,
        role=str(event.get("type") or "role_event"),
        subject=str(event.get("player")) if event.get("player") is not None else None,
        player_id=str(event.get("player")) if event.get("player") is not None else None,
        note=event_source or None, extra_labels=labels)
    entry["effectiveDate"] = (str(event.get("effectiveDate"))[:10]
                              if event.get("effectiveDate") else None)
    if event.get("claimedKnownFrom") not in (None, ""):
        entry["claimedKnownFrom"] = str(event.get("claimedKnownFrom"))
    if event.get("observedAt") not in (None, ""):
        entry["observedAt"] = str(event.get("observedAt"))
    if selected_revision:
        entry["roleEventRevisionId"] = str(selected_revision)
    if event.get("bodySha256"):
        entry["bodySha256"] = str(event.get("bodySha256"))
    if event.get("verified") is not None:
        entry["verified"] = bool(event.get("verified"))
    if provenance:
        entry["provenanceStatus"] = provenance
    return entry


def _identity_roster_input_entry(evidence, *, player_id=None):
    """Record the origin-known roster snapshot used for universe identity."""
    people = evidence.get("peopleAtOrigin") or {}
    if not isinstance(people, dict):
        people = {}
    meta = (((evidence.get("sources") or {}).get("identity")
             if isinstance(evidence.get("sources"), dict) else None) or {})
    issued = meta.get("snapshotIssuedAt")
    if isinstance(issued, datetime):
        issued = issued.astimezone(timezone.utc).isoformat()
    if not people and issued in (None, ""):
        return None, {
            "status": meta.get("status") or "unavailable_no_origin_snapshot",
            "strictPointInTime": bool(meta.get("strictPointInTime")),
            "peopleCount": 0,
            "snapshotIssuedAt": None,
        }
    labels = []
    if issued not in (None, ""):
        if replay._is_date_only_cutoff(issued):
            quality = "date_level_approximation"
            date_only = True
            labels.append("DATE_ONLY_ROSTER_SNAPSHOT_ISSUED_APPROXIMATION")
            available_raw = issued
        else:
            quality = "recorded_observation"
            date_only = False
            available_raw = replay.canonical_timestamp(
                issued, label="roster snapshotIssuedAt")
    else:
        quality = "unknown"
        date_only = False
        available_raw = None
        labels.append("ROSTER_SNAPSHOT_ISSUED_AT_MISSING")
    if not meta.get("strictPointInTime"):
        labels.append("NON_STRICT_ROSTER_SNAPSHOT")
    if meta.get("approximation"):
        labels.append(str(meta["approximation"]))
    people_digest = replay.canonical_sha256(sorted(
        (str(pid),
         str((person.get("nbaTeamId") or person.get("teamId")
              or person.get("team"))
             if isinstance(person, dict) else None))
        for pid, person in people.items()))
    scope_payload = {
        "leagueId": meta.get("leagueId"),
        "requestedLeague": meta.get("requestedLeague"),
        "requestedSeason": meta.get("requestedSeason"),
        "requestedRoster": meta.get("requestedRoster"),
        "snapshotSeason": meta.get("snapshotSeason"),
        "snapshotRosterId": meta.get("snapshotRosterId"),
        "seasonBasis": meta.get("seasonBasis"),
        "seasonMatchedBy": meta.get("seasonMatchedBy"),
        "seasonInferred": bool(meta.get("seasonInferred")),
        "seasonProvisional": bool(meta.get("seasonProvisional")),
        "snapshotDigest": meta.get("snapshotDigest"),
        "rosterMatch": meta.get("rosterMatch"),
    }
    if meta.get("seasonProvisional"):
        labels.append("LEGACY_SNAPSHOT_SEASON_PROVISIONAL_SAME_LEAGUE")
    if meta.get("rosterMatch") is False:
        labels.append("LEAGUE_SNAPSHOT_FROM_ANOTHER_ROSTER_SAME_LEAGUE")
    revision_id = "identityRoster:" + replay.canonical_sha256({
        "snapshotIssuedAt": issued,
        "peopleCount": len(people),
        "rosterPeopleSha256": people_digest,
        "strictPointInTime": bool(meta.get("strictPointInTime")),
        "scope": scope_payload,
    })
    extra = {
        "rosterSnapshotIssuedAt": issued,
        "rosterPeopleSha256": people_digest,
        "peopleCount": len(people),
        "teamIdMapSource": meta.get("teamIdMapSource"),
        "teamIdMapApproximation": meta.get("teamIdMapApproximation"),
        "strictPointInTime": bool(meta.get("strictPointInTime")),
        "identitySource": meta.get("source"),
        "identityLeagueId": meta.get("leagueId"),
        "identitySeason": meta.get("season"),
        "identitySnapshotSeason": meta.get("snapshotSeason"),
        "identitySeasonBasis": meta.get("seasonBasis"),
        "identitySeasonInferred": bool(meta.get("seasonInferred")),
        "identitySeasonProvisional": bool(meta.get("seasonProvisional")),
        "identityRosterId": meta.get("snapshotRosterId"),
        "identityRequestedLeague": meta.get("requestedLeague"),
        "identityRequestedSeason": meta.get("requestedSeason"),
        "identityRequestedRoster": meta.get("requestedRoster"),
        "identityRosterMatch": meta.get("rosterMatch"),
        "identitySnapshotDigest": meta.get("snapshotDigest"),
        "identitySnapshotRevision": meta.get("snapshotRevision"),
        "identityObservationDigest": meta.get("observationDigest"),
        "identityApproximationLabels": list(meta.get("approximationLabels") or []),
    }
    entry = _make_input_entry(
        "identityRoster", revision_id, available_raw, quality=quality,
        date_only=date_only, role="origin_roster_snapshot",
        player_id=str(player_id) if player_id is not None else None,
        extra_labels=list(dict.fromkeys(labels)),
        extra=extra)
    return entry, {
        "status": ("used" if entry.get("authoritative")
                   else "used_non_authoritative"),
        "source": ("origin_snapshot" if issued not in (None, "") else "unknown"),
        "snapshotIssuedAt": issued,
        "strictPointInTime": bool(meta.get("strictPointInTime")),
        "leagueId": meta.get("leagueId"),
        "season": meta.get("season"),
        "seasonProvisional": bool(meta.get("seasonProvisional")),
        "snapshotRosterId": meta.get("snapshotRosterId"),
        "requestedLeague": meta.get("requestedLeague"),
        "requestedSeason": meta.get("requestedSeason"),
        "requestedRoster": meta.get("requestedRoster"),
        "rosterMatch": meta.get("rosterMatch"),
        "snapshotDigest": meta.get("snapshotDigest"),
        "snapshotRevision": meta.get("snapshotRevision"),
    }


def _schedule_input_entry(evidence, team_ctx, target_game_id):
    info = evidence.get("schedule") or {}
    if not info.get("available") and not info.get("games"):
        return None, {
            "status": "unavailable",
            "reason": info.get("reason") or "NO_SCHEDULE_KNOWN_AT_ORIGIN",
        }
    raw_known = info.get("knownFrom")
    if isinstance(raw_known, datetime):
        raw_known = raw_known.astimezone(timezone.utc).isoformat()
    strict = bool(info.get("strictProspective"))
    source_kind = info.get("source") or "unknown_schedule_source"
    labels = []
    if raw_known not in (None, ""):
        if replay._is_date_only_cutoff(raw_known):
            quality = "date_level_approximation"
            date_only = True
            labels.append("DATE_ONLY_SCHEDULE_KNOWN_FROM_APPROXIMATION")
        else:
            quality = ("verified_source_artifact" if strict
                       else "derived_conservative_bound")
            date_only = False
        if not strict:
            labels.append("SCHEDULE_NOT_STRICT_POINT_IN_TIME")
        available_raw = (replay.canonical_timestamp(raw_known, label="schedule knownFrom")
                         if not date_only else raw_known)
    else:
        available_raw = None
        quality = "unknown"
        date_only = False
        labels.append("SCHEDULE_KNOWN_FROM_UNKNOWN")
    schedule_version = info.get("scheduleVersion") or info.get("revisionId")
    boundary_verified = info.get("boundaryVerified")
    boundary_provisional = info.get("boundaryProvisional")
    if info.get("boundaryReason"):
        labels.append(str(info["boundaryReason"]))
    if boundary_provisional:
        labels.append("UNVERIFIED_MATCHUP_BOUNDARIES")
    revision_payload = {
        "source": source_kind,
        "knownFrom": raw_known,
        "strict": strict,
        "scheduleVersion": schedule_version,
        "boundaryRevisionId": info.get("boundaryRevisionId"),
        "boundarySource": info.get("boundarySource"),
        "boundarySourceVersion": info.get("boundarySourceVersion"),
        "boundarySourceHash": info.get("boundarySourceHash"),
        "boundaryObservedAt": info.get("boundaryObservedAt"),
        "boundaryKnownFrom": info.get("boundaryKnownFrom"),
        "boundaryVerified": boundary_verified,
        "boundaryReason": info.get("boundaryReason"),
        "games": [(str(game.get("id", game.get("gameId"))),
                   game.get("effectiveTipoff") or game.get("tipoff"))
                  for game in (info.get("games") or ())][:400],
    }
    boundary_available = info.get("boundaryRevisionId") not in (None, "")
    boundary_availability_fields = {
        "boundaryObservedAtExplicit": info.get("boundaryObservedAtExplicit"),
        "boundaryRecordedAt": info.get("boundaryRecordedAt"),
        "boundaryEffectiveAvailableAt": info.get(
            "boundaryEffectiveAvailableAt"),
        "boundaryAvailabilityBasis": info.get("boundaryAvailabilityBasis"),
        "boundaryAvailabilityReason": info.get("boundaryAvailabilityReason"),
        "boundaryAvailabilityBackdatedClaim": info.get(
            "boundaryAvailabilityBackdatedClaim"),
        "boundaryEarlierPublicationVerified": info.get(
            "boundaryEarlierPublicationVerified"),
        "boundaryObservationMissing": info.get("boundaryObservationMissing"),
        "boundaryAvailabilityContractVersion": info.get(
            "boundaryAvailabilityContractVersion"),
    }
    if boundary_available:
        revision_payload.update(boundary_availability_fields)
    revision_id = ("schedule:" + replay.canonical_sha256(revision_payload))
    extra = {
        "scheduleSource": source_kind,
        "scheduleVersion": schedule_version,
        "strictPointInTime": strict,
        "boundaryRevisionId": info.get("boundaryRevisionId"),
        "boundarySource": info.get("boundarySource"),
        "boundaryObservedAt": info.get("boundaryObservedAt"),
        "boundarySourceVersion": info.get("boundarySourceVersion"),
        "boundarySourceHash": info.get("boundarySourceHash"),
        "boundaryKnownFrom": info.get("boundaryKnownFrom"),
        "boundaryVerified": boundary_verified,
        "boundaryProvisional": boundary_provisional,
        "boundaryStrictProspective": info.get("boundaryStrictProspective"),
        "boundaryReason": info.get("boundaryReason"),
        "calendarScope": info.get("calendarScope"),
    }
    if boundary_available:
        extra.update(boundary_availability_fields)
    entry = _make_input_entry(
        "schedule", revision_id, available_raw, quality=quality,
        date_only=date_only, role="schedule_game_context",
        game_id=str(target_game_id) if target_game_id is not None else None,
        extra_labels=list(dict.fromkeys(
            labels + list(info.get("approximations") or ()))),
        extra=extra)
    return entry, {"status": "used" if strict else "used_non_authoritative",
                   "source": source_kind, "strictPointInTime": strict,
                   "boundaryRevisionId": info.get("boundaryRevisionId"),
                   "boundarySource": info.get("boundarySource"),
                   "boundaryVerified": boundary_verified,
                   "boundaryProvisional": boundary_provisional,
                   "boundaryReason": info.get("boundaryReason"),
                   "calendarScope": info.get("calendarScope")}


def _scoring_input_entry(evidence):
    prov = evidence.get("scoringProvenance") or {}
    weights = evidence.get("scoring") or {}
    if not weights:
        return None, {"status": "unavailable",
                      "source": prov.get("source") or "unavailable"}
    raw_known = prov.get("snapshotIssuedAt")
    if isinstance(raw_known, datetime):
        raw_known = raw_known.astimezone(timezone.utc).isoformat()
    source_kind = str(prov.get("source") or "unknown_scoring_source")
    strict = bool(prov.get("strictPointInTime"))
    labels = []
    if raw_known not in (None, ""):
        if replay._is_date_only_cutoff(raw_known):
            quality = "date_level_approximation"
            date_only = True
            labels.append("DATE_ONLY_SCORING_SNAPSHOT_ISSUED_APPROXIMATION")
        else:
            quality = ("recorded_observation" if strict else "unknown")
            date_only = False
        available_raw = (replay.canonical_timestamp(raw_known, label="scoring snapshotIssuedAt")
                         if not date_only else raw_known)
        if not strict:
            labels.append("NON_STRICT_SCORING_PROVENANCE")
    else:
        available_raw = None
        quality = "unknown"
        date_only = False
        labels.append("NO_DATED_SCORING_SNAPSHOT")
    if prov.get("approximation"):
        approximation = prov["approximation"]
        if isinstance(approximation, (list, tuple)):
            labels.extend(str(item) for item in approximation if item)
        else:
            labels.append(str(approximation))
    labels.extend(str(item) for item in (prov.get("approximationLabels") or ())
                  if item)
    if prov.get("strictClaimRejected"):
        labels.append("EXPLICIT_SCORING_STRICT_CLAIM_UNVERIFIED")
    if prov.get("seasonProvisional"):
        labels.append("LEGACY_SNAPSHOT_SEASON_PROVISIONAL_SAME_LEAGUE")
    if prov.get("rosterMatch") is False:
        labels.append("LEAGUE_SNAPSHOT_FROM_ANOTHER_ROSTER_SAME_LEAGUE")
    weights_hash = replay._scope_digest(
        {str(k): float(v) for k, v in sorted(weights.items())})
    scoring_version_value = (evidence.get("scoringVersion")
                             or prov.get("scoringVersion")
                             or prov.get("snapshotScoringVersion"))
    d26_provenance = bool(prov.get("provenanceAvailable")
                          and prov.get("scoringSourceClass"))
    revision_payload = {
        "source": source_kind,
        "snapshotIssuedAt": raw_known,
        "scoringVersion": scoring_version_value,
        "weights": {str(k): float(v) for k, v in sorted(weights.items())},
        "scoringWeightsSha256": weights_hash,
        "strictPointInTime": strict,
        "leagueId": prov.get("leagueId"),
        "season": prov.get("season", prov.get("requestedSeason")),
        "rosterId": prov.get("rosterId", prov.get("snapshotRosterId")),
        "snapshotDigest": prov.get("snapshotDigest"),
        "scoringMode": prov.get("scoringMode"),
        "configurationClass": prov.get("configurationClass"),
        "strictClaimRejected": bool(prov.get("strictClaimRejected")),
    }
    if d26_provenance:
        revision_payload.update({
            "scoringSourceClass": prov.get("scoringSourceClass"),
            "observedAt": prov.get("observedAt"),
            "availability": prov.get("scoringAvailability"),
            "scoringSourceVerified": bool(prov.get("scoringSourceVerified")),
            "scoringProvenanceStatus": prov.get("scoringProvenanceStatus"),
        })
    revision_id = "scoring:" + replay.canonical_sha256(revision_payload)
    extra = {
        "scoringSource": source_kind,
        "scoringVersion": scoring_version_value,
        "snapshotIssuedAt": raw_known,
        "strictPointInTime": strict,
        "scoringWeightsSha256": weights_hash,
        "scoringLeagueId": prov.get("leagueId"),
        "scoringSeason": prov.get("season", prov.get("requestedSeason")),
        "scoringSnapshotSeason": prov.get("snapshotSeason"),
        "scoringSeasonBasis": prov.get("seasonBasis"),
        "scoringSeasonInferred": bool(prov.get("seasonInferred")),
        "scoringSeasonProvisional": bool(prov.get("seasonProvisional")),
        "scoringRosterId": prov.get("rosterId", prov.get("snapshotRosterId")),
        "scoringRequestedLeague": prov.get("requestedLeague"),
        "scoringRequestedSeason": prov.get("requestedSeason"),
        "scoringRequestedRoster": prov.get("requestedRoster"),
        "scoringRosterMatch": prov.get("rosterMatch"),
        "scoringSnapshotDigest": prov.get("snapshotDigest"),
        "scoringSnapshotRevision": prov.get("snapshotRevision"),
        "scoringObservationDigest": prov.get("observationDigest"),
        "scoringMode": prov.get("scoringMode"),
        "scoringConfigurationClass": prov.get("configurationClass"),
        "scoringStrictEvidenceBasis": prov.get("strictEvidenceBasis"),
        "scoringStrictClaimRejected": bool(prov.get("strictClaimRejected")),
        "scoringSelectionReason": prov.get("selectionReason"),
    }
    if d26_provenance:
        extra.update({
            "scoringSourceClass": prov.get("scoringSourceClass"),
            "scoringSourceIdentity": prov.get("scoringSourceIdentity"),
            "scoringObservedAt": prov.get("observedAt"),
            "scoringAvailability": prov.get("scoringAvailability"),
            "scoringSourceVerified": bool(prov.get("scoringSourceVerified")),
            "scoringProvenanceStatus": prov.get("scoringProvenanceStatus"),
            "scoringObservedAtSource": prov.get("observedAtSource"),
        })
    entry = _make_input_entry(
        "scoring", revision_id, available_raw, quality=quality,
        date_only=date_only, role="league_scoring_configuration",
        extra_labels=list(dict.fromkeys(labels)),
        extra=extra)
    meta = {
        "status": "used" if strict else ("used_non_authoritative"
                                         if weights else "unavailable"),
        "source": source_kind, "strictPointInTime": strict,
        "scoringVersion": scoring_version_value,
        "scoringWeightsSha256": weights_hash,
        "leagueId": prov.get("leagueId"),
        "season": prov.get("season", prov.get("requestedSeason")),
        "seasonProvisional": bool(prov.get("seasonProvisional")),
        "rosterId": prov.get("rosterId", prov.get("snapshotRosterId")),
        "requestedLeague": prov.get("requestedLeague"),
        "requestedSeason": prov.get("requestedSeason"),
        "requestedRoster": prov.get("requestedRoster"),
        "rosterMatch": prov.get("rosterMatch"),
        "snapshotDigest": prov.get("snapshotDigest"),
        "snapshotRevision": prov.get("snapshotRevision"),
        "scoringMode": prov.get("scoringMode"),
        "configurationClass": prov.get("configurationClass"),
        "strictClaimRejected": bool(prov.get("strictClaimRejected")),
    }
    if d26_provenance:
        meta.update({
            "scoringSourceClass": prov.get("scoringSourceClass"),
            "scoringSourceIdentity": prov.get("scoringSourceIdentity"),
            "scoringObservedAt": prov.get("observedAt"),
            "scoringAvailability": prov.get("scoringAvailability"),
            "scoringSourceVerified": bool(prov.get("scoringSourceVerified")),
            "scoringProvenanceStatus": prov.get("scoringProvenanceStatus"),
        })
    return entry, meta


def _hmm_input_entry(hmm_fit, hmm_params, hmm_info):
    if hmm_params is None:
        return None, {"status": "no_hmm_params_used"}
    fit = dict(hmm_fit or {})
    fit_info_cutoff = fit.get("fitInformationCutoff")
    fit_cutoff_raw = fit.get("fitCutoff")
    if fit_info_cutoff in (None, ""):
        fit_info_cutoff = fit_cutoff_raw
    max_avail = fit.get("maxInputAvailability")
    quality_hint = fit.get("inputEvidenceQuality")
    auth_hint = fit.get("inputAuthoritative")
    labels = list(fit.get("inputApproximationLabels") or ())
    if "HMM_PREFIX_FIT_LABEL" not in labels:
        labels.append("HMM_PREFIX_FIT_LABEL")
    date_only = False
    if max_avail not in (None, ""):
        if quality_hint == "date_level_approximation" or (
                not auth_hint and fit.get("diagnosticOnly")):
            quality = "date_level_approximation"
            date_only = True
        elif auth_hint:
            quality = quality_hint or "recorded_observation"
        else:
            quality = quality_hint or "unknown"
        available_raw = (replay.canonical_timestamp(max_avail, label="hmm maxInputAvailability")
                         if not date_only and not replay._is_date_only_cutoff(max_avail)
                         else max_avail)
        if replay._is_date_only_cutoff(available_raw):
            date_only = True
            quality = "date_level_approximation"
    elif fit_cutoff_raw not in (None, ""):
        # No explicit input-availability summary: use the recorded fit cutoff
        # conservatively, and never claim authoritative timestamp evidence from
        # a date-only fit cutoff.
        if replay._is_date_only_cutoff(fit_cutoff_raw):
            available_raw = str(fit_cutoff_raw)
            quality = "date_level_approximation"
            date_only = True
        else:
            available_raw = replay.canonical_timestamp(
                fit_cutoff_raw, label="hmm fitCutoff")
            quality = "derived_conservative_bound"
            labels.append("HMM_FIT_CUTOFF_USED_AS_CONSERVATIVE_AVAILABILITY_BOUND")
    else:
        available_raw = None
        quality = "unknown"
        labels.append("HMM_AVAILABILITY_UNKNOWN")
    try:
        params_digest = replay.canonical_sha256(hmm_params)
    except Exception:
        params_digest = replay.canonical_sha256(repr(hmm_params))
    revision_id = fit.get("inputRevisionDigest") or (
        "hmm:" + replay.canonical_sha256({
            "fitInformationCutoff": fit_info_cutoff,
            "fitCutoff": fit_cutoff_raw,
            "mode": fit.get("mode"),
            "paramsSha256": params_digest,
        }))
    entry = _make_input_entry(
        "hmm", revision_id, available_raw, quality=quality,
        date_only=date_only, role="form_hmm",
        extra_labels=list(dict.fromkeys(labels)),
        extra={
            "fitInformationCutoff": fit_info_cutoff,
            "fitCutoff": fit_cutoff_raw,
            "fitMode": fit.get("mode"),
            "strictlyEarlier": fit.get("strictlyEarlier"),
            "hmmStatus": (hmm_info or {}).get("status"),
            "maxInputAvailability": max_avail,
        })
    return entry, {"status": "used", "fitInformationCutoff": fit_info_cutoff,
                   "fitMode": fit.get("mode")}


def _optional_block_entries(advanced_detail):
    entries = []
    sources = {}
    detail = advanced_detail or {}
    if detail.get("advancedAvailableFields", 0) > 0:
        raw = detail.get("advancedAvailableFrom")
        if isinstance(raw, datetime):
            raw = raw.astimezone(timezone.utc).isoformat()
        labels = []
        if raw not in (None, ""):
            if replay._is_date_only_cutoff(raw):
                quality = "date_level_approximation"
                date_only = True
                labels.append("DATE_ONLY_ADVANCED_AVAILABLE_FROM_APPROXIMATION")
            else:
                quality = "recorded_observation"
                date_only = False
            available_raw = (replay.canonical_timestamp(raw, label="advanced availableFrom")
                             if not date_only else raw)
        else:
            available_raw = None
            quality = "unknown"
            date_only = False
            labels.append("ADVANCED_AVAILABLE_FROM_MISSING")
        revision_id = "advancedStats:" + replay.canonical_sha256({
            "featureVersion": detail.get("advancedFeatureVersion"),
            "source": detail.get("advancedSource"),
            "availableFrom": raw,
            "observationDate": detail.get("advancedObservationDate"),
            "availableFields": detail.get("advancedAvailableFields"),
        })
        entry = _make_input_entry(
            "advancedStats", revision_id, available_raw, quality=quality,
            date_only=date_only, role="advanced_stats",
            extra_labels=labels,
            extra={"advancedFeatureVersion": detail.get("advancedFeatureVersion"),
                   "advancedSource": detail.get("advancedSource"),
                   "observationDate": detail.get("advancedObservationDate")})
        entries.append(entry)
        sources["advancedStats"] = {"status": "used"}
    else:
        sources["advancedStats"] = {
            "status": detail.get("advancedStatus", "disabled_or_unavailable")}
    if detail.get("opportunityRows", 0) > 0:
        raw = detail.get("opportunityAvailableFrom")
        if isinstance(raw, datetime):
            raw = raw.astimezone(timezone.utc).isoformat()
        labels = []
        if raw not in (None, ""):
            if replay._is_date_only_cutoff(raw):
                quality = "date_level_approximation"
                date_only = True
                labels.append("DATE_ONLY_OPPORTUNITY_AVAILABLE_FROM_APPROXIMATION")
            else:
                quality = "recorded_observation"
                date_only = False
            available_raw = replay.canonical_timestamp(
                raw, label="opportunity availableFrom") if not date_only else raw
        else:
            available_raw = None
            quality = "unknown"
            date_only = False
            labels.append("OPPORTUNITY_AVAILABLE_FROM_MISSING")
        revision_id = "opportunityFeatures:" + replay.canonical_sha256({
            "featureVersion": detail.get("opportunityFeatureVersion"),
            "source": detail.get("opportunitySource"),
            "availableFrom": raw,
            "rows": detail.get("opportunityRows"),
        })
        entry = _make_input_entry(
            "opportunityFeatures", revision_id, available_raw, quality=quality,
            date_only=date_only, role="opportunity_features",
            extra_labels=labels,
            extra={"opportunityFeatureVersion": detail.get("opportunityFeatureVersion"),
                   "opportunitySource": detail.get("opportunitySource"),
                   "opportunityRows": detail.get("opportunityRows")})
        entries.append(entry)
        sources["opportunityFeatures"] = {"status": "used"}
    else:
        sources["opportunityFeatures"] = {
            "status": detail.get("opportunityStatus", "disabled_or_unavailable")}
    return entries, sources


OPTIONAL_INPUT_SOURCES = ("advancedStats", "opportunityFeatures")
CASE_PROVENANCE_CONTRACT = "canonical-case-provenance-1"
_AUTHORITATIVE_QUALITIES = tuple(replay.AUTHORITATIVE_INPUT_EVIDENCE_QUALITIES)
_USED_SOURCE_STATUS_PREFIX = "used"


def _status_indicates_used(status):
    return str(status or "").strip().casefold().startswith(
        _USED_SOURCE_STATUS_PREFIX)


def _issue(code, message, *, source=None, **details):
    item = {"code": str(code), "message": str(message)}
    if source not in (None, ""):
        item["source"] = str(source)
    for key, value in details.items():
        if value is not None:
            item[key] = value
    return item


# ---------------------------------------------------------------------------
# C01: semantic feature-source completeness evaluation.
_EMPTY_HISTORY_STATUS_TOKENS = (
    "empty_no_history", "empty_history", "no_history", "no_history_rows",
    "verified_empty_history",
)
_NO_CONTEXT_STATUS_TOKENS = (
    "empty_or_unavailable", "no_context", "no_team_context", "no_team_games",
    "unavailable", "empty", "insufficient_sample", "no_team_history",
)
_NO_EVENTS_STATUS_TOKENS = ("no_events", "no_role_events", "none_known")
_HMM_FALLBACK_STATUS_TOKENS = (
    "no_hmm", "disabled", "unavailable", "no_model", "empty_or_unavailable",
)
_SCHEDULE_FALLBACK_STATUS_TOKENS = (
    "unavailable", "missing", "no_schedule", "non_authoritative",
    "not_authoritative",
)
_IDENTITY_FALLBACK_STATUS_TOKENS = (
    "unavailable", "no_origin", "no_roster", "roster_at_origin_unavailable",
    "non_authoritative",
)
_INJURY_ABSENT_STATUS_TOKENS = (
    "no_report", "no_match", "no_injury", "unavailable", "unknown",
    "no_report_for_target",
)
_OPTIONAL_FALLBACK_STATUS_TOKENS = (
    "disabled", "unavailable", "empty", "no_", "not_requested", "missing",
    "absent", "expired",
)
_FALLBACK_STATUS_TOKENS = {
    "appearances_history": _EMPTY_HISTORY_STATUS_TOKENS,
    "team_game_context": _NO_CONTEXT_STATUS_TOKENS,
    "role_events": _NO_EVENTS_STATUS_TOKENS,
    "hmm_role_model": _HMM_FALLBACK_STATUS_TOKENS,
    "schedule_game_state": _SCHEDULE_FALLBACK_STATUS_TOKENS,
    "origin_identity": _IDENTITY_FALLBACK_STATUS_TOKENS,
    "injury_report": _INJURY_ABSENT_STATUS_TOKENS,
    "advanced_stats": _OPTIONAL_FALLBACK_STATUS_TOKENS,
    "opportunity_features": _OPTIONAL_FALLBACK_STATUS_TOKENS,
    "quarter_evidence": _NO_CONTEXT_STATUS_TOKENS,
    "closing_evidence": _NO_CONTEXT_STATUS_TOKENS,
}


def _source_status_text(sources_map, source):
    record = (sources_map or {}).get(source)
    if isinstance(record, dict):
        status = record.get("status")
    elif isinstance(record, str):
        status = record
    else:
        return None
    if status is None:
        return None
    text = str(status).strip()
    return text or None


def _status_matches_tokens(status, tokens):
    if not status:
        return False
    text = str(status).strip().casefold()
    if text.startswith("used"):
        return "non_authoritative" in text
    return any(token in text for token in tokens)


def _feature_value_map(case_or_features, missingness=None):
    """Return (values_by_column, issues) preserving null versus numeric zero."""
    issues = []
    if isinstance(case_or_features, dict):
        features = case_or_features.get("features")
        if missingness is None:
            missingness = case_or_features.get("missingness")
    else:
        features = case_or_features
    if features is None:
        return None, issues
    if not isinstance(features, (list, tuple, np.ndarray)):
        issues.append(_issue("malformed_feature_vector",
                             "case features must be an ordered array"))
        return None, issues
    if len(features) != len(FEATURE_COLUMNS):
        issues.append(_issue(
            "malformed_feature_vector_length",
            f"feature vector length {len(features)} != {len(FEATURE_COLUMNS)} "
            f"for {FEATURE_VERSION!r}",
            expectedLength=len(FEATURE_COLUMNS), actualLength=len(features)))
        return None, issues
    missing_flags = None
    if missingness is not None:
        if not isinstance(missingness, (list, tuple, np.ndarray)):
            issues.append(_issue(
                "malformed_missingness_vector",
                "case missingness must be an ordered array"))
        elif len(missingness) != len(FEATURE_COLUMNS):
            issues.append(_issue(
                "malformed_missingness_vector_length",
                f"missingness vector length {len(missingness)} != "
                f"{len(FEATURE_COLUMNS)} for {FEATURE_VERSION!r}",
                expectedLength=len(FEATURE_COLUMNS),
                actualLength=len(missingness)))
        else:
            missing_flags = []
            for index, raw in enumerate(missingness):
                try:
                    value = int(raw)
                except (TypeError, ValueError):
                    issues.append(_issue(
                        "malformed_missingness_vector",
                        f"missingness[{index}] is not 0/1: {raw!r}"))
                    missing_flags = None
                    break
                if value not in (0, 1):
                    issues.append(_issue(
                        "malformed_missingness_vector",
                        f"missingness[{index}] is not 0/1: {raw!r}"))
                    missing_flags = None
                    break
                missing_flags.append(value)
    values = {}
    for index, column in enumerate(FEATURE_COLUMNS):
        raw = features[index]
        if raw is None:
            values[column] = None
            if missing_flags is not None and missing_flags[index] == 0:
                issues.append(_issue(
                    "feature_missingness_vector_mismatch",
                    f"feature {column!r} is null but missingness[{index}]=0",
                    field=column))
            continue
        if isinstance(raw, bool):
            issues.append(_issue(
                "malformed_feature_value",
                f"feature {column!r} must be numeric or null, got boolean",
                field=column))
            values[column] = None
            continue
        try:
            number = float(raw)
        except (TypeError, ValueError, OverflowError):
            issues.append(_issue(
                "malformed_feature_value",
                f"feature {column!r} is not numeric: {raw!r}", field=column))
            values[column] = None
            continue
        if not math.isfinite(number):
            issues.append(_issue(
                "malformed_feature_value",
                f"feature {column!r} is non-finite: {raw!r}", field=column))
            values[column] = None
            continue
        if missing_flags is not None and missing_flags[index] == 1:
            issues.append(_issue(
                "feature_missingness_vector_mismatch",
                f"feature {column!r} is numeric {number!r} but "
                f"missingness[{index}]=1", field=column))
            values[column] = None
            continue
        values[column] = number
    return values, issues


def _derive_case_source_requirements(case=None, *, features=None,
                                     missingness=None, missingness_flags=None,
                                     case_universe=None, coverage=None):
    """Independently derive required source evidence from feature semantics.

    The derivation never trusts submitted ``requiredInputSources`` or
    ``sources`` status claims.  It reads the ordered feature vector, aligned
    missingness/availability flags and certified forecast-opportunity metadata
    and records the actual selected derivation path for every consumed source
    family.  Every active feature column is mapped through
    ``FEATURE_SOURCE_REQUIREMENTS`` (283-column coverage contract).
    """
    if isinstance(case, dict):
        if features is None:
            features = case.get("features")
        if missingness is None:
            missingness = case.get("missingness")
        if missingness_flags is None:
            missingness_flags = case.get("missingnessFlags")
            if not isinstance(missingness_flags, dict):
                cov = case.get("coverage")
                if isinstance(cov, dict) and isinstance(
                        cov.get("missingnessFlags"), dict):
                    missingness_flags = cov.get("missingnessFlags")
        if case_universe is None:
            case_universe = case.get("caseUniverse")
            if case_universe is None:
                cov = case.get("coverage")
                if isinstance(cov, dict):
                    case_universe = cov.get("caseUniverse")
        if coverage is None:
            coverage = case.get("coverage")
    flags = missingness_flags if isinstance(missingness_flags, dict) else {}
    universe = case_universe if isinstance(case_universe, dict) else {}
    cov = coverage if isinstance(coverage, dict) else {}
    if not universe and isinstance(cov.get("caseUniverse"), dict):
        universe = cov["caseUniverse"]
    contract_issues = []
    result = {
        "contractVersion": SOURCE_REQUIREMENT_CONTRACT_VERSION,
        "derivationVersion": SOURCE_DERIVATION_VERSION,
        "status": "not_evaluated_missing_features",
        "observedFeatureCount": 0,
        "featureColumnCount": len(FEATURE_COLUMNS),
        "featureColumnsSha256": feature_columns_sha256(),
        "selectedPathsByFamily": {},
        "families": {},
        "requiredInputSources": [],
        "requiredEntrySources": [],
        "fallbackProofSources": [],
        "requiredSourceMap": {},
        "issues": contract_issues,
        "caseUniverse": {
            "forecastOpportunity": bool(universe.get("forecastOpportunity")),
            "targetIdentificationSource": universe.get(
                "targetIdentificationSource"),
            "retrospectiveMatchedCohort": bool(
                universe.get("retrospectiveMatchedCohort")),
            "diagnosticRetrospective": bool(
                universe.get("diagnosticRetrospective")),
        },
    }
    if features is None:
        return result
    if isinstance(case, dict):
        columns = case.get("featureColumns")
        if columns is not None and list(columns) != list(FEATURE_COLUMNS):
            contract_issues.append(_issue(
                "feature_column_order_mismatch",
                "case featureColumns do not match the ordered current schema"))
        if case.get("featureColumnsSha256") not in (None, ""):
            if str(case.get("featureColumnsSha256")) != feature_columns_sha256():
                contract_issues.append(_issue(
                    "feature_columns_sha256_mismatch",
                    "case featureColumnsSha256 disagrees with current schema"))
        if case.get("featureVectorLength") not in (None, ""):
            try:
                declared = int(case.get("featureVectorLength"))
            except (TypeError, ValueError):
                declared = None
            if declared != len(FEATURE_COLUMNS):
                contract_issues.append(_issue(
                    "malformed_feature_vector_length",
                    f"declared featureVectorLength "
                    f"{case.get('featureVectorLength')!r} != "
                    f"{len(FEATURE_COLUMNS)}"))
    values, value_issues = _feature_value_map(features, missingness)
    if value_issues:
        contract_issues.extend(value_issues)
    if values is None:
        result["status"] = "malformed_feature_row"
        return result
    result["status"] = "evaluated"
    result["observedFeatureCount"] = sum(
        1 for value in values.values() if value is not None)

    def value(name):
        return values.get(name)

    def nonzero(name):
        number = values.get(name)
        return number is not None and number != 0.0

    def any_value(names):
        return any(values.get(name) is not None for name in names)

    def any_nonzero(names):
        return any(nonzero(name) for name in names)

    def flag(name):
        raw = flags.get(name)
        if raw is None:
            return None
        return bool(raw)

    families = {}
    selected_paths = {}
    required_entries = {}  # source -> list of family requirement detail
    fallback_proofs = {}   # source -> list of family requirement detail

    def record_family(family, path, required_sources, *, consumed=True,
                      required_count=None, fallback_sources=(),
                      source_required_counts=None, notes=None,
                      columns=None):
        columns = list(columns if columns is not None
                       else FEATURE_SOURCE_FAMILIES.get(family, ()))
        family_paths = {
            item["path"]: item
            for item in _SOURCE_FAMILY_DEFINITIONS[family]["possiblePaths"]
        }
        if path not in family_paths:
            contract_issues.append(_issue(
                "unknown_source_derivation_path",
                f"family {family!r} selected unknown path {path!r}",
                source=family))
        detail = {
            "family": family,
            "selectedPath": path,
            "consumed": bool(consumed),
            "requiredSources": list(required_sources),
            "columns": columns,
            "featureCount": len(columns),
            "fallbackProofRequired": bool(fallback_sources),
            "fallbackProofSources": list(fallback_sources),
        }
        if required_count is not None:
            detail["requiredCount"] = int(required_count)
        if source_required_counts:
            detail["sourceRequiredCounts"] = {
                str(k): int(v) for k, v in source_required_counts.items()}
        if notes:
            detail["notes"] = list(notes)
        families[family] = detail
        selected_paths[family] = path
        for source in required_sources:
            entry = {
                "required": True,
                "requirement": "input_entry",
                "family": family,
                "path": path,
                "featureCount": len(columns),
                "columns": columns,
                "requiredCount": (
                    int((source_required_counts or {}).get(source) or 0)
                    if source_required_counts is not None
                    else (int(required_count)
                          if required_count is not None else 0)),
                "emptyProofAllowed": bool(
                    family == "appearances_history"
                    and path == "verified_empty_history_proof"),
            }
            required_entries.setdefault(str(source), []).append(entry)
        for source in fallback_sources:
            fallback_proofs.setdefault(str(source), []).append({
                "required": True,
                "requirement": "explicit_unavailable_status",
                "family": family,
                "path": path,
                "featureCount": len(columns),
                "columns": columns,
                "emptyProofAllowed": False,
            })

    forecast = bool(universe.get("forecastOpportunity")
                    and not universe.get("diagnosticRetrospective")
                    and str(universe.get("targetIdentificationSource") or "")
                    == "origin_known_player_game_universe")

    # --- core history -----------------------------------------------------
    hist_columns = FEATURE_SOURCE_FAMILIES["appearances_history"]
    if any_value(hist_columns):
        history_count = value("history_played_count")
        hist_games_values = [values.get(f"hist_games_l{w}") for w in WINDOWS
                             if values.get(f"hist_games_l{w}") is not None]
        max_hist_games = max(hist_games_values) if hist_games_values else None
        statistical_columns = [
            name for name in hist_columns
            if name not in ("history_played_count", "history_played_count_log1p",
                            "history_sparse_lt3", "history_sparse_lt8",
                            "history_sparse_lt20", "history_zero",
                            "history_last_played_days_gap",
                            "history_team_changed_count")
            and not name.startswith("hist_games_l")]
        if history_count is not None and history_count > 0:
            path = "observed_appearance_revision_slice"
            required_count = max(int(history_count),
                                 int(max_hist_games or 0))
            record_family(
                "appearances_history", path, ["appearances"],
                required_count=required_count,
                source_required_counts={"appearances": required_count},
                notes=["history count and window counts bound to appearance "
                       "revision members"])
        elif (history_count is not None and history_count == 0):
            # A zero history row is authoritative only with explicit empty
            # proof or an explicit zero-eligible appearance slice.
            if any_nonzero(statistical_columns) or (
                    max_hist_games is not None and max_hist_games > 0):
                path = "observed_appearance_revision_slice"
                required_count = int(max_hist_games or 1)
                record_family(
                    "appearances_history", path, ["appearances"],
                    required_count=required_count,
                    source_required_counts={"appearances": required_count},
                    notes=["nonempty history statistic bound to appearance slice"])
            else:
                record_family(
                    "appearances_history", "verified_empty_history_proof",
                    ["appearances"], required_count=0,
                    source_required_counts={"appearances": 0},
                    notes=["rookie/empty history requires explicit empty proof"])
        else:
            # Non-count historical features present without a count: require
            # appearances evidence without forcing a fabricated count.
            if any_value(statistical_columns) or (
                    max_hist_games is not None):
                record_family(
                    "appearances_history",
                    "observed_appearance_revision_slice", ["appearances"],
                    required_count=0,
                    source_required_counts={"appearances": 0},
                    notes=["historical feature consumed; history count absent"])
    elif forecast:
        record_family(
            "appearances_history", "verified_empty_history_proof",
            ["appearances"], required_count=0,
            source_required_counts={"appearances": 0},
            notes=["certified forecast opportunity requires history proof"])

    # --- team identity / team spell / starts ------------------------------
    team_columns = FEATURE_SOURCE_FAMILIES["team_identity_history"]
    target_team_known = value("target_team_known")
    if any_value(team_columns):
        if flag("team_unknown") is True and target_team_known == 0.0:
            record_family(
                "team_identity_history", "unavailable_origin_team_fallback",
                [], fallback_sources=["identityRoster"],
                notes=["origin team unknown; explicit identity proof required"])
        else:
            record_family(
                "team_identity_history", "verified_origin_identity_and_history",
                ["identityRoster", "appearances"],
                required_count=0,
                source_required_counts={"appearances": 0})
    elif flag("team_unknown") is True:
        record_family(
            "team_identity_history", "unavailable_origin_team_fallback", [],
            fallback_sources=["identityRoster"])

    # --- team change detection -------------------------------------------
    if nonzero("role_event_trade_known_recent"):
        record_family("team_change_detection", "role_event_trade",
                      ["roleEvents"])
    elif nonzero("team_changed_recent") or nonzero("team_change_count"):
        record_family("team_change_detection", "history_team_change",
                      ["appearances"])

    # --- role events ------------------------------------------------------
    role_count = value("role_events_known_count")
    role_feature_names = [
        name for name in FEATURE_SOURCE_FAMILIES["role_events"]
        if name != "role_events_known_count"]
    if (role_count is not None and role_count > 0) \
            or any_nonzero(role_feature_names):
        required_count = int(role_count or 1)
        record_family("role_events", "recorded_role_events", ["roleEvents"],
                      required_count=required_count,
                      source_required_counts={"roleEvents": required_count})
    elif role_count is not None or flag("role_events_unknown") is True:
        record_family("role_events", "no_events_known_fallback", [],
                      fallback_sources=["roleEvents"])

    # --- HMM --------------------------------------------------------------
    hmm_columns = FEATURE_SOURCE_FAMILIES["hmm_role_model"]
    hmm_informative = any_nonzero(hmm_columns)
    if hmm_informative:
        evidence_games = value("hmm_evidence_games")
        required_count = int(evidence_games) if (
            evidence_games is not None and evidence_games > 0) else 1
        record_family("hmm_role_model", "hmm_prefix_fit_model",
                      ["appearances", "hmm"], required_count=required_count,
                      source_required_counts={"appearances": required_count})
    elif flag("hmm_missing") is True or (
            any_value(hmm_columns) and all(
                value(name) is None for name in hmm_columns)):
        record_family("hmm_role_model",
                      "disabled_or_unavailable_hmm_fallback", [],
                      fallback_sources=["hmm"])

    # --- schedule / game state -------------------------------------------
    lead = value("forecast_lead_hours")
    schedule_consumed = bool(
        (lead is not None and lead > 0)
        or value("target_scheduled_tipoff_known") == 1.0
        or value("home_away_known") == 1.0
        or value("target_opponent_known") == 1.0
        or value("origin_schedule_matchup_confirmed") == 1.0)
    if schedule_consumed:
        record_family("schedule_game_state", "origin_schedule_revision",
                      ["schedule"])
    elif forecast:
        record_family("schedule_game_state", "origin_schedule_revision",
                      ["schedule"],
                      notes=["certified forecast opportunity requires schedule"])
    elif flag("scheduled_tipoff_missing") is True \
            or flag("schedule_non_authoritative") is True \
            or flag("home_away_missing") is True \
            or flag("opponent_unknown") is True:
        record_family("schedule_game_state",
                      "explicit_schedule_unavailable_fallback", [],
                      fallback_sources=["schedule"])

    # --- origin identity --------------------------------------------------
    identity_consumed = bool(
        value("target_team_known") == 1.0
        or value("origin_team_membership_verified") == 1.0
        or value("origin_schedule_matchup_confirmed") == 1.0)
    if identity_consumed:
        record_family("origin_identity", "origin_roster_snapshot",
                      ["identityRoster"])
    elif forecast:
        record_family("origin_identity", "origin_roster_snapshot",
                      ["identityRoster"],
                      notes=["certified forecast opportunity requires identity"])
    elif flag("team_unknown") is True:
        record_family("origin_identity",
                      "explicit_identity_unavailable_fallback", [],
                      fallback_sources=["identityRoster"])

    # --- rest calendar ----------------------------------------------------
    rest_gap = value("rest_days_gap")
    if (rest_gap is not None and rest_gap > 0) \
            or value("back_to_back") == 1.0:
        record_family("appearances_rest_calendar", "history_rest_calendar",
                      ["appearances"], required_count=1,
                      source_required_counts={"appearances": 1})

    # --- injury report ----------------------------------------------------
    status_reported = value("status_reported")
    status_columns = FEATURE_SOURCE_FAMILIES["injury_report"]
    if status_reported == 1.0 or any(
            value(name) == 1.0 for name in status_columns
            if name not in ("status_reported", "status_override")) \
            or value("status_override") == 1.0:
        record_family("injury_report", "dated_injury_report", ["injuries"])
    elif flag("status_unknown") is True:
        record_family("injury_report", "explicit_no_report_or_unknown", [],
                      fallback_sources=["injuries"])

    # --- team game context ------------------------------------------------
    context_columns = FEATURE_SOURCE_FAMILIES["team_game_context"]
    context_factor_columns = [
        name for name in context_columns
        if name not in ("context_sample_games_team",
                        "context_sample_games_opponent", "context_available")]
    sample_team = value("context_sample_games_team")
    sample_opponent = value("context_sample_games_opponent")
    context_available = value("context_available")
    context_consumed = bool(
        context_available == 1.0
        or (sample_team is not None and sample_team > 0)
        or (sample_opponent is not None and sample_opponent > 0)
        or any_nonzero(context_factor_columns))
    if context_consumed:
        required_count = int(max(sample_team or 0, sample_opponent or 0))
        record_family(
            "team_game_context", "observed_team_game_context",
            ["teamGames", "identityRoster"],
            required_count=required_count,
            source_required_counts={"teamGames": required_count})
    elif flag("context_missing") is True or (
            context_available == 0.0 and any(
                value(name) is not None for name in (
                    "context_sample_games_team",
                    "context_sample_games_opponent"))):
        record_family(
            "team_game_context", "explicit_no_context_fallback", [],
            fallback_sources=["teamGames"],
            notes=["explicit no-context fallback with counts consistent"])

    # --- quarter evidence -------------------------------------------------
    quarter_columns = FEATURE_SOURCE_FAMILIES["quarter_evidence"]
    quarter_rate_columns = [
        name for name in quarter_columns
        if name not in ("quarter_games_available", "quarter_available")]
    quarter_games = value("quarter_games_available")
    if value("quarter_available") == 1.0 \
            or (quarter_games is not None and quarter_games > 0) \
            or any_nonzero(quarter_rate_columns):
        required_count = int(quarter_games or 1)
        record_family(
            "quarter_evidence", "observed_reconciled_quarter_evidence",
            ["appearances", "quarterEvidence"],
            required_count=required_count,
            source_required_counts={"quarterEvidence": required_count,
                                    "appearances": required_count})
    elif flag("quarter_missing") is True:
        record_family(
            "quarter_evidence", "explicit_quarter_unavailable_fallback", [],
            fallback_sources=["quarterEvidence"])

    # --- closing evidence -------------------------------------------------
    closing_columns = FEATURE_SOURCE_FAMILIES["closing_evidence"]
    closing_rate_columns = [
        name for name in closing_columns
        if name not in ("closing_games_available", "closing_available")]
    closing_games = value("closing_games_available")
    if value("closing_available") == 1.0 \
            or (closing_games is not None and closing_games > 0) \
            or any_nonzero(closing_rate_columns):
        required_count = int(closing_games or 1)
        record_family(
            "closing_evidence", "observed_reconciled_closing_evidence",
            ["appearances", "closingEvidence"],
            required_count=required_count,
            source_required_counts={"closingEvidence": required_count,
                                    "appearances": required_count})
    elif flag("closing_missing") is True:
        record_family(
            "closing_evidence", "explicit_closing_unavailable_fallback", [],
            fallback_sources=["closingEvidence"])

    # --- advanced / opportunity ------------------------------------------
    advanced_columns = [name for name in FEATURE_SOURCE_FAMILIES[
        "advanced_stats"] if name != "advanced_available"]
    advanced_available = value("advanced_available")
    if advanced_available == 1.0 or any_nonzero(advanced_columns):
        record_family("advanced_stats", "observed_advanced_feature_revision",
                      ["advancedStats"])
    elif advanced_available == 0.0 and (
            flag("advanced_missing") is True
            or any(value(name) is None for name in advanced_columns)):
        record_family("advanced_stats",
                      "explicit_nullable_advanced_fallback", [],
                      fallback_sources=["advancedStats"])
    opportunity_columns = [name for name in FEATURE_SOURCE_FAMILIES[
        "opportunity_features"] if name != "opportunity_available"]
    opportunity_available = value("opportunity_available")
    if opportunity_available == 1.0 or any_nonzero(opportunity_columns):
        record_family("opportunity_features",
                      "observed_opportunity_feature_revision",
                      ["opportunityFeatures"])
    elif opportunity_available == 0.0 and (
            flag("opportunity_missing") is True
            or any(value(name) is None for name in opportunity_columns)):
        record_family("opportunity_features",
                      "explicit_nullable_opportunity_fallback", [],
                      fallback_sources=["opportunityFeatures"])

    # --- league scoring ---------------------------------------------------
    scoring_version = (case or {}).get("scoringVersion") \
        if isinstance(case, dict) else None
    if forecast or scoring_version not in (None, ""):
        record_family("league_scoring", "origin_league_scoring_revision",
                      ["scoring"],
                      notes=["league scoring revision required for FPTS/league "
                             "scoring configuration"])
    if forecast:
        record_family(
            "appearances_history", "verified_empty_history_proof",
            ["appearances"], required_count=0,
            source_required_counts={"appearances": 0},
            notes=["certified forecast opportunity requires history proof"]) \
            if "appearances_history" not in families else None

    # Combine per-source requirement detail; merge duplicate source sets.
    required_source_map = {}
    for source in sorted(set(required_entries) | set(fallback_proofs)):
        entry_specs = required_entries.get(source, [])
        fallback_specs = fallback_proofs.get(source, [])
        if entry_specs:
            families_set = sorted({item["family"] for item in entry_specs})
            required_counts = [item.get("requiredCount") or 0
                               for item in entry_specs]
            empty_allowed = any(item.get("emptyProofAllowed")
                                for item in entry_specs)
            required_source_map[source] = {
                "source": source,
                "required": True,
                "requirement": "input_entry",
                "families": families_set,
                "featureCount": sum(item.get("featureCount", 0)
                                    for item in entry_specs),
                "requiredCount": max(required_counts) if required_counts else 0,
                "emptyProofAllowed": bool(empty_allowed),
                "selectedPaths": sorted({item["path"] for item in entry_specs}),
            }
        if fallback_specs:
            families_set = sorted({item["family"] for item in fallback_specs})
            map_entry = required_source_map.setdefault(source, {
                "source": source,
                "required": True,
                "requirement": "explicit_unavailable_status",
                "families": families_set,
                "featureCount": sum(item.get("featureCount", 0)
                                    for item in fallback_specs),
                "requiredCount": 0,
                "emptyProofAllowed": False,
                "selectedPaths": sorted({item["path"]
                                         for item in fallback_specs}),
            })
            if entry_specs:
                map_entry["alsoRequiresUnavailableStatus"] = True
                map_entry["families"] = sorted(
                    set(map_entry["families"]) | set(families_set))
    result.update({
        "families": families,
        "selectedPathsByFamily": selected_paths,
        "requiredInputSources": sorted(required_entries),
        "requiredEntrySources": sorted(required_entries),
        "fallbackProofSources": sorted(fallback_proofs),
        "requiredSourceMap": required_source_map,
        "requiredSourceMapSha256": replay.canonical_sha256(
            required_source_map),
        "fallbackProofMap": {
            source: sorted(fallback_proofs[source],
                           key=lambda item: (item["family"], item["path"]))
            for source in sorted(fallback_proofs)
        },
        "issues": contract_issues,
    })
    return result


def derive_case_source_requirements(case=None, **kwargs):
    """Public independent derivation of required source evidence for a case."""
    return _derive_case_source_requirements(case, **kwargs)


def derive_feature_source_derivations(*, features, missingness=None,
                                      missingness_flags=None,
                                      case_universe=None, coverage=None,
                                      case=None):
    """Return canonical selected-path derivations for a feature row."""
    derived = _derive_case_source_requirements(
        case, features=features, missingness=missingness,
        missingness_flags=missingness_flags, case_universe=case_universe,
        coverage=coverage)
    derivations = {
        "derivationVersion": SOURCE_DERIVATION_VERSION,
        "sourceRequirementContractVersion": SOURCE_REQUIREMENT_CONTRACT_VERSION,
        "featureVersion": FEATURE_VERSION,
        "featureContractVersion": FEATURE_CONTRACT_VERSION,
        "featureColumnsSha256": feature_columns_sha256(),
        "selectedPathsByFamily": dict(derived.get("selectedPathsByFamily") or {}),
        "requiredInputSources": list(derived.get("requiredInputSources") or []),
        "requiredSourceMap": copy.deepcopy(
            derived.get("requiredSourceMap") or {}),
        "families": copy.deepcopy(derived.get("families") or {}),
        "caseUniverse": copy.deepcopy(derived.get("caseUniverse") or {}),
        "fallbackProofMap": copy.deepcopy(derived.get("fallbackProofMap") or {}),
    }
    derivations["derivationsSha256"] = replay.canonical_sha256(derivations)
    return derivations


def _build_source_maps(required_map, canonical_inputs, raw_sources):
    used_map = {}
    for entry in canonical_inputs or ():
        if not isinstance(entry, dict):
            continue
        source = str(entry.get("source"))
        used_map[source] = {
            "source": source,
            "status": "used",
            "revisionId": entry.get("revisionId"),
            "availableAt": entry.get("availableAt"),
            "evidenceQuality": entry.get("evidenceQuality"),
            "authoritative": bool(entry.get("authoritative")),
            "componentCount": entry.get("componentCount"),
            "componentRevisionIdsSha256": entry.get(
                "componentRevisionIdsSha256"),
            "rowCount": entry.get("rowCount"),
            "eligibleRowCount": entry.get("eligibleRowCount"),
        }
    unavailable_map = {}
    sources = raw_sources if isinstance(raw_sources, dict) else {}
    for source in sorted(sources):
        record = sources.get(source)
        if isinstance(record, dict):
            status = record.get("status")
            detail = {key: copy.deepcopy(value)
                      for key, value in record.items()
                      if key not in ("revisionId", "availableAt",
                                     "evidenceQuality", "authoritative")}
        elif isinstance(record, str):
            status = record
            detail = {}
        else:
            status = None
            detail = {}
        if _status_indicates_used(status):
            continue
        entry = {
            "source": str(source),
            "status": status if status not in (None, "") else "unspecified",
            "required": bool(str(source) in (required_map or {})),
            "explicit": bool(status not in (None, "")),
        }
        entry.update(detail)
        unavailable_map[str(source)] = entry
    for source in sorted(required_map or {}):
        if source not in used_map and source not in unavailable_map:
            unavailable_map[source] = {
                "source": source,
                "status": "missing",
                "required": True,
                "explicit": False,
            }
        elif source in unavailable_map:
            unavailable_map[source]["required"] = True
    required_clean = {
        str(source): copy.deepcopy(required_map[source])
        for source in sorted(required_map or {})
    }
    required_input_sources = sorted(
        source for source, detail in required_clean.items()
        if detail.get("requirement") == "input_entry")
    payload = {
        "requiredSourceMap": required_clean,
        "usedSourceMap": {source: used_map[source]
                          for source in sorted(used_map)},
        "unavailableSourceMap": {source: unavailable_map[source]
                                 for source in sorted(unavailable_map)},
        "requiredInputSources": required_input_sources,
    }
    return {
        "requiredSourceMap": required_clean,
        "usedSourceMap": payload["usedSourceMap"],
        "unavailableSourceMap": payload["unavailableSourceMap"],
        "requiredInputSources": payload["requiredInputSources"],
        "requiredSourceMapSha256": replay.canonical_sha256(required_clean),
        "usedSourceMapSha256": replay.canonical_sha256(
            payload["usedSourceMap"]),
        "unavailableSourceMapSha256": replay.canonical_sha256(
            payload["unavailableSourceMap"]),
    }


def _source_completeness_digest(maps, derivations):
    payload = {
        "sourceRequirementContractVersion": SOURCE_REQUIREMENT_CONTRACT_VERSION,
        "featureSourceDerivationSha256": (
            derivations.get("derivationsSha256")
            if isinstance(derivations, dict) else None),
        "requiredInputSources": list(maps.get("requiredInputSources") or []),
        "requiredSourceMapSha256": maps.get("requiredSourceMapSha256"),
        "usedSourceMapSha256": maps.get("usedSourceMapSha256"),
        "unavailableSourceMapSha256": maps.get("unavailableSourceMapSha256"),
    }
    return replay.canonical_sha256(payload)


def _canonical_feature_values(features, missingness=None):
    if not isinstance(features, (list, tuple, np.ndarray)) \
            or len(features) != len(FEATURE_COLUMNS):
        raise ValueError(
            f"canonical feature row requires {len(FEATURE_COLUMNS)} values")
    canonical = []
    derived_missing = []
    for raw in features:
        if raw is None:
            canonical.append(None)
            derived_missing.append(1)
            continue
        if isinstance(raw, bool):
            raise ValueError("feature values must be numeric or null")
        number = float(raw)
        if not math.isfinite(number):
            raise ValueError("feature values must be finite or null")
        canonical.append(number)
        derived_missing.append(0)
    if missingness is None:
        missing = derived_missing
    else:
        if not isinstance(missingness, (list, tuple, np.ndarray)) \
                or len(missingness) != len(FEATURE_COLUMNS):
            raise ValueError("missingness vector length mismatch")
        missing = []
        for index, raw in enumerate(missingness):
            value = int(raw)
            if value not in (0, 1):
                raise ValueError("missingness vector must contain 0/1")
            if (canonical[index] is None) != (value == 1):
                raise ValueError(
                    "missingness vector disagrees with null feature values")
            missing.append(value)
    return canonical, missing


def _case_feature_row_identity(case):
    if not isinstance(case, dict):
        raise ValueError("case must be a mapping")
    identity_source = case
    feature_row = case.get("featureRow")
    if isinstance(feature_row, dict) and "features" not in case:
        identity_source = {
            **case,
            "features": feature_row.get("features"),
            "missingness": feature_row.get("missingness"),
            "missingnessFlags": feature_row.get("missingnessFlags"),
        }
    origin = identity_source.get("origin")
    target = identity_source.get("targetDate")
    player = identity_source.get("playerId")
    game = identity_source.get("gameId")
    case_id = identity_source.get("caseId")
    outcome_identifier = identity_source.get("outcomeId")
    if origin is not None and target is not None \
            and player is not None and game is not None:
        target_day = str(target)[:10]
        canonical_case = replay.case_id(
            replay.canonical_origin(origin), target_day, str(player), str(game))
        canonical_outcome = outcome_id(target_day, str(game), str(player))
        if case_id in (None, ""):
            case_id = canonical_case
        if outcome_identifier in (None, ""):
            outcome_identifier = canonical_outcome
    return {
        "caseId": str(case_id) if case_id is not None else None,
        "outcomeId": (str(outcome_identifier)
                      if outcome_identifier is not None else None),
        "origin": (replay.canonical_origin(origin)
                   if origin not in (None, "") else None),
        "targetDate": str(target)[:10] if target is not None else None,
        "gameId": str(game) if game is not None else None,
        "playerId": str(player) if player is not None else None,
    }


def case_feature_row_payload(case_or_row):
    """Canonical digest payload over identity, feature values, derivations,
    evidence identities and contract versions.

    ``None`` (missing) is preserved distinctly from numeric ``0``/``0.0``.
    """
    if not isinstance(case_or_row, dict):
        raise ValueError("case feature row must be a mapping")
    feature_row = case_or_row.get("featureRow")
    if isinstance(feature_row, dict) and "features" not in case_or_row:
        features = feature_row.get("features")
        missingness = feature_row.get("missingness")
        flags = feature_row.get("missingnessFlags") or {}
        derivations = feature_row.get("sourceDerivations") \
            or feature_row.get("featureSourceDerivations") or {}
    else:
        features = case_or_row.get("features")
        missingness = case_or_row.get("missingness")
        flags = case_or_row.get("missingnessFlags") or {}
        if not isinstance(flags, dict):
            coverage = case_or_row.get("coverage")
            flags = (coverage.get("missingnessFlags")
                     if isinstance(coverage, dict) else {}) or {}
        prov = case_or_row.get("inputProvenance")
        derivations = {}
        if isinstance(prov, dict):
            derivations = prov.get("featureSourceDerivations") \
                or prov.get("sourceDerivations") or {}
        if not derivations and isinstance(
                case_or_row.get("sourceDerivations"), dict):
            derivations = case_or_row.get("sourceDerivations")
        elif isinstance(feature_row, dict) and not derivations:
            derivations = feature_row.get("sourceDerivations") or {}
    canonical_features, canonical_missing = _canonical_feature_values(
        features, missingness)
    identity = _case_feature_row_identity(case_or_row)
    if not isinstance(flags, dict):
        flags = {}
    flags_clean = {}
    for key in sorted(flags):
        value = flags[key]
        if isinstance(value, bool):
            flags_clean[str(key)] = value
        elif value is None:
            flags_clean[str(key)] = None
        else:
            flags_clean[str(key)] = bool(value)
    if isinstance(derivations, dict):
        derivations_clean = copy.deepcopy(derivations)
    else:
        derivations_clean = {}
    provid = None
    source_completeness_digest = None
    provenance_version = None
    source_contract_version = None
    prov = case_or_row.get("inputProvenance")
    if isinstance(prov, dict):
        provid = prov.get("revisionDigest")
        source_completeness_digest = prov.get("sourceCompletenessDigest")
        provenance_version = prov.get("inputProvenanceVersion")
        source_contract_version = prov.get(
            "sourceRequirementContractVersion")
    for key in ("inputProvenanceDigest", "inputProvenanceVersion",
                "sourceRequirementContractVersion",
                "sourceCompletenessDigest"):
        if case_or_row.get(key) not in (None, ""):
            if key == "inputProvenanceDigest":
                provid = case_or_row.get(key)
            elif key == "inputProvenanceVersion":
                provenance_version = case_or_row.get(key)
            elif key == "sourceRequirementContractVersion":
                source_contract_version = case_or_row.get(key)
            elif key == "sourceCompletenessDigest":
                source_completeness_digest = case_or_row.get(key)
    universe = case_or_row.get("caseUniverse")
    if universe is None and isinstance(case_or_row.get("coverage"), dict):
        universe = case_or_row["coverage"].get("caseUniverse")
    payload = {
        "version": CASE_FEATURE_ROW_VERSION,
        "sourceRequirementContractVersion": SOURCE_REQUIREMENT_CONTRACT_VERSION,
        "featureVersion": FEATURE_VERSION,
        "featureContractVersion": FEATURE_CONTRACT_VERSION,
        "featureColumnsSha256": feature_columns_sha256(),
        "featureVectorLength": len(FEATURE_COLUMNS),
        **identity,
        "features": canonical_features,
        "missingness": canonical_missing,
        "featuresSha256": replay.canonical_sha256(canonical_features),
        "missingnessSha256": replay.canonical_sha256(canonical_missing),
        "missingnessFlags": flags_clean,
        "sourceDerivations": derivations_clean,
        "sourceDerivationSha256": replay.canonical_sha256(derivations_clean),
        "evidenceIdentities": {
            "inputProvenanceVersion": (
                str(provenance_version) if provenance_version not in (None, "")
                else None),
            "inputProvenanceDigest": provid,
            "sourceRequirementContractVersion": (
                source_contract_version
                if source_contract_version not in (None, "")
                else SOURCE_REQUIREMENT_CONTRACT_VERSION),
            "sourceCompletenessDigest": source_completeness_digest,
        },
        "caseUniverseSha256": (replay.canonical_sha256(universe)
                              if universe is not None else None),
    }
    return payload


def canonical_case_feature_row_digest(case_or_row):
    return replay.canonical_sha256(case_feature_row_payload(case_or_row))


def _safe_case_feature_row_digest(case_or_row):
    try:
        if not isinstance(case_or_row, dict) \
                or case_or_row.get("features") is None:
            return None
        return canonical_case_feature_row_digest(case_or_row)
    except (TypeError, ValueError):
        return None


def case_feature_row_record(case):
    """Build the persisted frozen feature-row record with canonical digest."""
    if not isinstance(case, dict):
        raise ValueError("case must be a mapping")
    features = case.get("features")
    if features is None:
        return None
    canonical_features, canonical_missing = _canonical_feature_values(
        features, case.get("missingness"))
    flags = case.get("missingnessFlags")
    if not isinstance(flags, dict):
        coverage = case.get("coverage")
        flags = (coverage.get("missingnessFlags")
                 if isinstance(coverage, dict) else {}) or {}
    prov = case.get("inputProvenance") if isinstance(
        case.get("inputProvenance"), dict) else {}
    derivations = prov.get("featureSourceDerivations") \
        or case.get("sourceDerivations") or {}
    identity = _case_feature_row_identity(case)
    record = {
        "version": CASE_FEATURE_ROW_VERSION,
        "sourceRequirementContractVersion": SOURCE_REQUIREMENT_CONTRACT_VERSION,
        "featureVersion": FEATURE_VERSION,
        "featureContractVersion": FEATURE_CONTRACT_VERSION,
        "featureColumnsSha256": feature_columns_sha256(),
        "featureVectorLength": len(FEATURE_COLUMNS),
        **identity,
        "features": canonical_features,
        "missingness": canonical_missing,
        "featuresSha256": replay.canonical_sha256(canonical_features),
        "missingnessSha256": replay.canonical_sha256(canonical_missing),
        "missingnessFlags": {
            str(key): (bool(value) if isinstance(value, bool) else value)
            for key, value in sorted(flags.items())
        },
        "sourceDerivations": copy.deepcopy(derivations),
        "sourceDerivationSha256": replay.canonical_sha256(derivations),
        "inputProvenanceVersion": prov.get("inputProvenanceVersion"),
        "inputProvenanceDigest": prov.get("revisionDigest"),
        "sourceCompletenessDigest": prov.get("sourceCompletenessDigest"),
        "caseUniverseSha256": (
            replay.canonical_sha256(case.get("caseUniverse"))
            if case.get("caseUniverse") is not None else None),
    }
    record["rowDigest"] = replay.canonical_sha256(
        case_feature_row_payload({**case, "featureRow": record}))
    return record


_AGGREGATE_REVISION_PREFIXES = {
    "appearances": "appearances:aggregate:",
    "teamGames": "teamGames:aggregate:",
    "roleEvents": "roleEvents:aggregate:",
    "quarterEvidence": "quarterEvidence:aggregate:",
    "closingEvidence": "closingEvidence:aggregate:",
}


def _entry_member_count(entry):
    if not isinstance(entry, dict):
        return None
    candidates = []
    for key in ("componentCount", "rowCount", "eventCount", "memberCount"):
        raw = entry.get(key)
        if raw is not None:
            try:
                candidates.append(int(raw))
            except (TypeError, ValueError):
                pass
    components = entry.get("components")
    if isinstance(components, list) and components:
        candidates.append(len(components))
    if not candidates:
        return None
    return max(candidates)


def _check_aggregate_source_identity(source, entry, issues, *,
                                     required_count=0):
    prefix = _AGGREGATE_REVISION_PREFIXES.get(str(source))
    if not prefix:
        return
    components = entry.get("components") if isinstance(entry, dict) else None
    revision_id = str((entry or {}).get("revisionId") or "")
    if isinstance(components, list) and components:
        member_ids = sorted(
            str(item.get("revisionId")) for item in components
            if isinstance(item, dict))
        expected = prefix + replay.canonical_sha256(member_ids)
        if revision_id != expected:
            issues.append(_issue(
                "source_member_digest_mismatch",
                f"{source} aggregate revisionId {revision_id!r} disagrees "
                f"with canonical member digest {expected!r}",
                source=source, expectedRevisionId=expected,
                actualRevisionId=revision_id,
                memberCount=len(member_ids)))
    elif not entry.get("componentRevisionIdsSha256") and required_count > 0:
        issues.append(_issue(
            "missing_source_member_hash_identity",
            f"{source} evidence requires member revision identity/hashes "
            f"for consumed count {required_count}",
            source=source, requiredCount=required_count))


def _evaluate_case_source_completeness(*, prov, case, canonical_inputs,
                                       source_map, issues, origin=None):
    """Obey C01 source obligation recomputation for one case/features row."""
    derived = derive_case_source_requirements(case)
    result = {
        "derived": derived,
        "requiredInputSources": [],
        "requiredSourceMap": {},
        "usedSourceMap": {},
        "unavailableSourceMap": {},
        "requiredSourceMapSha256": None,
        "usedSourceMapSha256": None,
        "unavailableSourceMapSha256": None,
        "sourceCompletenessDigest": None,
        "featureSourceDerivations": None,
        "featureSourceDerivationSha256": None,
        "missingRequiredSources": [],
        "missingFallbackProofSources": [],
        "status": "not_evaluated_missing_features",
    }
    if derived.get("status") != "evaluated":
        result["issuesFromDerivation"] = list(derived.get("issues") or [])
        if derived.get("issues"):
            issues.extend(derived["issues"])
        return result
    if derived.get("issues"):
        issues.extend(derived["issues"])
    derivations = derive_feature_source_derivations(
        case=case, features=case.get("features") if isinstance(case, dict) else None,
        missingness=case.get("missingness") if isinstance(case, dict) else None,
        missingness_flags=(case.get("missingnessFlags")
                           if isinstance(case, dict) else None),
        case_universe=(case.get("caseUniverse")
                       if isinstance(case, dict) else None),
        coverage=(case.get("coverage")
                  if isinstance(case, dict) else None))
    result["featureSourceDerivations"] = derivations
    result["featureSourceDerivationSha256"] = derivations.get(
        "derivationsSha256")
    maps = _build_source_maps(
        derived.get("requiredSourceMap") or {}, canonical_inputs, source_map)
    digest = _source_completeness_digest(maps, derivations)
    result.update({
        "requiredInputSources": list(derived.get("requiredInputSources") or []),
        "requiredSourceMap": maps["requiredSourceMap"],
        "usedSourceMap": maps["usedSourceMap"],
        "unavailableSourceMap": maps["unavailableSourceMap"],
        "requiredSourceMapSha256": maps["requiredSourceMapSha256"],
        "usedSourceMapSha256": maps["usedSourceMapSha256"],
        "unavailableSourceMapSha256": maps["unavailableSourceMapSha256"],
        "sourceCompletenessDigest": digest,
        "status": "evaluated",
    })
    input_by_source = {}
    for entry in canonical_inputs or ():
        if isinstance(entry, dict):
            input_by_source[str(entry.get("source"))] = entry
    raw_sources = source_map if isinstance(source_map, dict) else {}
    missing_required = []
    missing_fallback = []
    for source, requirement in sorted(
            (derived.get("requiredSourceMap") or {}).items()):
        families = list(requirement.get("families") or [])
        paths = list(requirement.get("selectedPaths") or [])
        required_count = int(requirement.get("requiredCount") or 0)
        needs_entry = requirement.get("requirement") == "input_entry"
        # Empty-history proof is allowed to live in the source status map
        # without fabricating an appearance row entry.
        if source == "appearances" and requirement.get("emptyProofAllowed") \
                and source not in input_by_source:
            status = _source_status_text(raw_sources, source)
            record = raw_sources.get(source)
            proof_ok = bool(
                status and _status_matches_tokens(
                    status, _EMPTY_HISTORY_STATUS_TOKENS)
                and isinstance(record, dict)
                and (record.get("emptyHistoryProof")
                     or record.get("emptyHistoryVerified") is True
                     or record.get("rowCount") == 0
                     or record.get("eligibleRowCount") == 0))
            if not proof_ok:
                missing_required.append(source)
                issues.append(_issue(
                    "missing_required_input_source",
                    f"required input source {source!r} of path "
                    f"{','.join(paths)} requires an appearance revision slice "
                    "or explicit verified empty-history proof",
                    source=source, families=families,
                    selectedPaths=paths,
                    requiredCount=required_count,
                    requestedBy="case feature source contract",
                    completenessOnly=True))
            entry = None
        else:
            entry = input_by_source.get(source)
        if needs_entry and entry is None and not (
                source == "appearances" and requirement.get("emptyProofAllowed")):
            if source not in missing_required:
                missing_required.append(source)
                issues.append(_issue(
                    "missing_required_input_source",
                    f"required input source {source!r} for families "
                    f"{','.join(families)} paths {','.join(paths)} has no "
                    f"recorded input entry (required count "
                    f"{required_count})",
                    source=source, families=families,
                    selectedPaths=paths, requiredCount=required_count,
                    requestedBy="case feature source contract",
                    completenessOnly=True))
        if entry is not None and needs_entry:
            _check_aggregate_source_identity(
                source, entry, issues, required_count=required_count)
            if source == "scoring" and isinstance(case, dict):
                case_scoring = case.get("scoringVersion")
                record = raw_sources.get(source) if isinstance(
                    raw_sources, dict) else None
                entry_scoring = entry.get("scoringVersion")
                if entry_scoring in (None, "") and isinstance(record, dict):
                    entry_scoring = record.get("scoringVersion")
                if case_scoring not in (None, "") \
                        and entry_scoring not in (None, "") \
                        and str(case_scoring) != str(entry_scoring):
                    issues.append(_issue(
                        "scoring_revision_mismatch",
                        f"scoring input revision identity/version "
                        f"{entry_scoring!r} disagrees with case scoringVersion "
                        f"{case_scoring!r}", source=source,
                        expectedScoringVersion=str(case_scoring),
                        actualScoringVersion=str(entry_scoring)))
            record = raw_sources.get(source) if isinstance(
                raw_sources, dict) else None
            record_count = None
            if isinstance(record, dict):
                for key in ("rowCount", "eventCount", "memberCount",
                            "componentCount"):
                    if record.get(key) is not None:
                        try:
                            record_count = int(record[key])
                        except (TypeError, ValueError):
                            pass
                        break
                if record.get("componentRevisionIdsSha256") not in (None, "") \
                        and entry.get("componentRevisionIdsSha256") not in (None, "") \
                        and str(record.get("componentRevisionIdsSha256")) \
                        != str(entry.get("componentRevisionIdsSha256")):
                    issues.append(_issue(
                        "source_member_digest_mismatch",
                        f"sources[{source}].componentRevisionIdsSha256 "
                        "disagrees with recorded input members",
                        source=source))
            member_count = _entry_member_count(entry)
            if record_count is not None and member_count is not None \
                    and record_count != member_count:
                issues.append(_issue(
                    "source_count_mismatch",
                    f"sources[{source}] rowCount {record_count} disagrees "
                    f"with recorded member count {member_count}",
                    source=source, expectedCount=member_count,
                    actualCount=record_count))
            effective_count = (member_count if member_count is not None
                               else record_count)
            if required_count > 0:
                if effective_count is None:
                    issues.append(_issue(
                        "missing_source_member_count",
                        f"required source {source!r} for families "
                        f"{','.join(families)} requires explicit source count "
                        f"and member identity (expected at least "
                        f"{required_count})",
                        source=source, families=families,
                        requiredCount=required_count))
                elif int(effective_count) < required_count:
                    issues.append(_issue(
                        "source_count_mismatch",
                        f"required source {source!r} has {effective_count} "
                        f"recorded members/count but case features consumed "
                        f"{required_count} for families {','.join(families)}",
                        source=source, families=families,
                        requiredCount=required_count,
                        actualCount=int(effective_count)))
                elif not entry.get("componentRevisionIdsSha256") \
                        and not entry.get("components"):
                    issues.append(_issue(
                        "missing_source_member_hash_identity",
                        f"required source {source!r} count {required_count} "
                        "requires member revision identity/hashes",
                        source=source, families=families,
                        requiredCount=required_count))
        # Explicit fallback proof checks (separate from missing input entries
        # and contradictory/fabricated observed features).
        fallback_specs = (derived.get("fallbackProofMap") or {}).get(source) or []
        if fallback_specs:
            status = _source_status_text(raw_sources, source)
            matched = False
            for spec in fallback_specs:
                family = spec.get("family")
                tokens = _FALLBACK_STATUS_TOKENS.get(
                    family, _NO_CONTEXT_STATUS_TOKENS)
                if status and _status_matches_tokens(status, tokens):
                    matched = True
                    break
            if not matched:
                record = raw_sources.get(source)
                if source in input_by_source and status \
                        and _status_indicates_used(status) \
                        and source in OPTIONAL_INPUT_SOURCES:
                    issues.append(_issue(
                        "fallback_input_missingness_conflict",
                        f"source {source!r} is recorded as used but case "
                        f"features select fallback path(s) "
                        f"{','.join(sorted({spec['path'] for spec in fallback_specs}))}",
                        source=source,
                        families=sorted({spec["family"] for spec in fallback_specs})))
                elif source in input_by_source and status \
                        and _status_indicates_used(status):
                    # Target-specific lookup can legitimately find an
                    # origin-known snapshot/schedule but no matching target
                    # team/tipoff/rows; the recorded source and fallback
                    # features are consistent and remain explicit.
                    pass
                else:
                    missing_fallback.append(source)
                    issues.append(_issue(
                        "missing_source_availability_record",
                        f"source {source!r} requires an explicit unavailable/"
                        f"fallback status for families "
                        f"{','.join(sorted({spec['family'] for spec in fallback_specs}))}"
                        f"; got status {status!r}",
                        source=source,
                        families=sorted({spec["family"]
                                         for spec in fallback_specs}),
                        actualStatus=status, completenessOnly=True))
    # Submitted required lists/maps must not silently drop derived obligations.
    supplied_required = prov.get("requiredInputSources") \
        if isinstance(prov, dict) else None
    if isinstance(supplied_required, (list, tuple, set)):
        supplied_set = {str(item) for item in supplied_required}
        missing_from_supplied = sorted(
            set(derived.get("requiredInputSources") or []) - supplied_set)
        if missing_from_supplied:
            issues.append(_issue(
                "required_input_sources_incomplete",
                f"requiredInputSources omits derived required source(s) "
                f"{missing_from_supplied!r}",
                missingSources=missing_from_supplied, completenessOnly=True))
    supplied_map = prov.get("requiredSourceMap") \
        if isinstance(prov, dict) else None
    if isinstance(supplied_map, dict):
        missing_map = sorted(
            set(derived.get("requiredInputSources") or [])
            - set(map(str, supplied_map)))
        if missing_map:
            issues.append(_issue(
                "required_source_map_incomplete",
                f"requiredSourceMap omits derived required source(s) "
                f"{missing_map!r}", missingSources=missing_map,
                completenessOnly=True))
    # Source completeness digest: strict when derivation contract was emitted.
    supplied_derivations = prov.get("featureSourceDerivations") \
        if isinstance(prov, dict) else None
    supplied_digest = prov.get("sourceCompletenessDigest") \
        if isinstance(prov, dict) else None
    if supplied_digest not in (None, "") and (
            isinstance(supplied_derivations, dict) and supplied_derivations):
        if str(supplied_digest) != str(digest):
            issues.append(_issue(
                "source_completeness_digest_mismatch",
                f"sourceCompletenessDigest {supplied_digest!r} disagrees with "
                f"canonical recomputation {digest!r}"))
    if isinstance(supplied_derivations, dict):
        if supplied_derivations.get("derivationsSha256") not in (None, "") \
                and str(supplied_derivations.get("derivationsSha256")) \
                != str(derivations.get("derivationsSha256")):
            issues.append(_issue(
                "source_derivation_digest_mismatch",
                "featureSourceDerivations digest disagrees with canonical "
                "feature-vector derivation"))
    result["missingRequiredSources"] = sorted(set(missing_required))
    result["missingFallbackProofSources"] = sorted(set(missing_fallback))
    return result


def _canonicalize_input_entry(entry, *, context, issues, allow_components=True):
    """Recompute one recorded input entry from its source facts.

    The caller-supplied aggregate authority/diagnostic/quality/date-only
    claims are never trusted: canonical values are derived from the recorded
    source, revision, availability and evidence-quality facts.  Explicit
    claims that disagree with the recomputation are recorded as issues.
    """
    if not isinstance(entry, dict):
        issues.append(_issue(
            "malformed_input_entry", f"{context} must be a mapping"))
        return None
    source_label = entry.get("source")
    if source_label in (None, ""):
        source_label = entry.get("sourceName")
    try:
        normalized = replay.normalize_input_provenance(entry, context=context)
    except Exception as error:
        issues.append(_issue(
            "malformed_input_entry", str(error), source=source_label))
        return None
    source = normalized["source"]
    revision = normalized["revisionId"]
    if not str(source).strip():
        issues.append(_issue("missing_source_identity",
                             f"{context} requires a nonempty source", source=source))
    if not str(revision).strip():
        issues.append(_issue("missing_revision_identity",
                             f"{context} requires a nonempty revisionId",
                             source=source))
    if "authoritative" in entry:
        claimed = entry.get("authoritative")
        if not isinstance(claimed, bool) or bool(claimed) != normalized["authoritative"]:
            issues.append(_issue(
                "inconsistent_input_authoritative_flag",
                f"{context} authoritative claim {claimed!r} disagrees with "
                f"canonical recomputation {normalized['authoritative']!r}",
                source=source))
    if "diagnosticOnly" in entry:
        claimed = entry.get("diagnosticOnly")
        if not isinstance(claimed, bool) or bool(claimed) != normalized["diagnosticOnly"]:
            issues.append(_issue(
                "inconsistent_input_diagnostic_flag",
                f"{context} diagnosticOnly claim {claimed!r} disagrees with "
                f"canonical recomputation {normalized['diagnosticOnly']!r}",
                source=source))
    if "dateOnly" in entry:
        claimed = entry.get("dateOnly")
        if not isinstance(claimed, bool) or bool(claimed) != normalized["dateOnly"]:
            issues.append(_issue(
                "inconsistent_input_date_only_flag",
                f"{context} dateOnly claim {claimed!r} disagrees with "
                f"canonical recomputation {normalized['dateOnly']!r}",
                source=source))
    claimed_quality = entry.get("evidenceQuality")
    if claimed_quality in (None, ""):
        claimed_quality = entry.get("quality")
    if claimed_quality not in (None, ""):
        if str(claimed_quality) != str(normalized["evidenceQuality"]):
            issues.append(_issue(
                "inconsistent_input_evidence_quality",
                f"{context} evidenceQuality claim {claimed_quality!r} "
                f"disagrees with canonical recomputation "
                f"{normalized['evidenceQuality']!r}", source=source))
    raw_available = entry.get("availableAt")
    if raw_available in (None, ""):
        raw_available = entry.get("knownFrom", entry.get("known_from"))
    if raw_available not in (None, "") and normalized["availableAt"] is not None:
        try:
            if replay._is_date_only_cutoff(raw_available):
                claimed_available = replay.resolve_cutoff(
                    raw_available, label=f"{context}.availableAt"
                )["latestAllowedInputAvailability"]
            else:
                claimed_available = replay.canonical_timestamp(
                    raw_available, label=f"{context}.availableAt")
        except Exception:
            claimed_available = None
        if claimed_available is not None and replay.parse_timestamp(
                claimed_available) != replay.parse_timestamp(
                    normalized["availableAt"]):
            issues.append(_issue(
                "inconsistent_input_available_at",
                f"{context} availableAt {raw_available!r} disagrees with "
                f"canonical normalized availability {normalized['availableAt']!r}",
                source=source))
    claimed_known = entry.get("knownFrom", entry.get("known_from"))
    if claimed_known not in (None, "") and normalized["availableAt"] is not None:
        try:
            if replay._is_date_only_cutoff(claimed_known):
                known_available = replay.resolve_cutoff(
                    claimed_known, label=f"{context}.knownFrom"
                )["latestAllowedInputAvailability"]
            else:
                known_available = replay.canonical_timestamp(
                    claimed_known, label=f"{context}.knownFrom")
        except Exception:
            known_available = None
        if known_available is not None and replay.parse_timestamp(
                known_available) != replay.parse_timestamp(
                    normalized["availableAt"]):
            issues.append(_issue(
                "inconsistent_input_known_from",
                f"{context} knownFrom {claimed_known!r} disagrees with "
                f"canonical availability {normalized['availableAt']!r}",
                source=source))
    canonical = dict(normalized)
    labels = list(canonical.get("approximationLabels") or [])
    for label in entry.get("approximationLabels") or ():
        if isinstance(label, str) and label and label not in labels:
            labels.append(label)
    canonical["approximationLabels"] = labels
    passthrough = (
        "role", "subject", "gameId", "playerId", "note", "cohortTag",
        "fitInformationCutoff", "fitCutoff", "scheduleSource",
        "scheduleVersion", "strictPointInTime", "boundaryRevisionId",
        "scoringSource", "scoringVersion", "snapshotIssuedAt", "hmmStatus",
        "fitMode", "maxInputAvailability", "observationDate",
        "advancedFeatureVersion", "advancedSource", "opportunityFeatureVersion",
        "opportunitySource", "opportunityRows", "reportedStatus", "rowDate",
        "teamId", "effectiveDate", "componentCount",
        "componentRevisionIdsSha256", "minAvailableAt", "maxAvailableAt",
        "missingTimestampComponentCount", "worstComponentEvidenceQuality",
        "aggregateAuthoritative", "outcomeCount", "outcomeIdsSha256",
        # C24 scoped league/season/roster scoring, identity and calendar
        # provenance fields (preserved across canonical recomputation).
        "scoringWeightsSha256", "scoringLeagueId", "scoringSeason",
        "scoringSnapshotSeason", "scoringSeasonBasis",
        "scoringSeasonInferred", "scoringSeasonProvisional",
        "scoringRosterId", "scoringRequestedLeague",
        "scoringRequestedSeason", "scoringRequestedRoster",
        "scoringRosterMatch", "scoringSnapshotDigest",
        "scoringSnapshotRevision", "scoringObservationDigest",
        "scoringMode", "scoringConfigurationClass",
        "scoringStrictEvidenceBasis", "scoringStrictClaimRejected",
        "scoringSelectionReason",
        # D26 scoring source provenance (preserved across canonicalization).
        "scoringSourceClass", "scoringSourceIdentity",
        "scoringObservedAt", "scoringObservedAtSource",
        "scoringAvailability", "scoringSourceVerified",
        "scoringProvenanceStatus",
        "identitySource", "identityLeagueId", "identitySeason",
        "identitySnapshotSeason", "identitySeasonBasis",
        "identitySeasonInferred", "identitySeasonProvisional",
        "identityRosterId", "identityRequestedLeague",
        "identityRequestedSeason", "identityRequestedRoster",
        "identityRosterMatch", "identitySnapshotDigest",
        "identitySnapshotRevision", "identityObservationDigest",
        "identityApproximationLabels",
        "rosterSnapshotIssuedAt", "rosterPeopleSha256", "peopleCount",
        "teamIdMapSource", "teamIdMapApproximation",
        "boundarySource", "boundaryObservedAt", "boundaryObservedAtExplicit",
        "boundarySourceVersion", "boundarySourceHash", "boundaryKnownFrom",
        "boundaryRecordedAt", "boundaryEffectiveAvailableAt",
        "boundaryAvailabilityBasis", "boundaryAvailabilityReason",
        "boundaryAvailabilityBackdatedClaim",
        "boundaryEarlierPublicationVerified", "boundaryObservationMissing",
        "boundaryAvailabilityContractVersion", "boundaryVerified",
        "boundaryProvisional", "boundaryStrictProspective", "boundaryReason",
        "calendarScope",
        "injuryEvidence", "injuryEditionId", "injuryClearingEditionId",
        "injuryPriorEditionId", "injuryPublishedAt", "injuryObservedAt",
        "injurySelectedAvailability", "injurySource", "injuryContentSha256",
        "injuryAmbiguous", "injuryCleared", "injuryLegacy",
        "injuryReplayMode",
        "rowCount", "eligibleRowCount", "eventCount", "memberCount",
        "quarterCount", "closingCount", "contextCount",
        "emptyHistoryProof", "emptyHistoryVerified", "explicitFallback",
        "closingModelArtifactCutoff", "closingModelVersion",
        "closingMetadata", "derivedFromSource", "archiveStatus", "edition",
        "reportEdition", "rosterPeopleSha256", "closingModelArtifactVersion",
    )
    for key in passthrough:
        if key in entry and key not in canonical:
            canonical[key] = entry[key]
    if allow_components and "components" in entry:
        raw_components = entry.get("components")
        if not isinstance(raw_components, list) or not raw_components:
            issues.append(_issue(
                "malformed_aggregate_components",
                f"{context}.components must be a nonempty list", source=source))
        else:
            component_issues = []
            canonical_components = []
            seen_component_revisions = {}
            for index, component in enumerate(raw_components):
                normalized_component = _canonicalize_input_entry(
                    component,
                    context=f"{context}.components[{index}]",
                    issues=component_issues, allow_components=False)
                if normalized_component is None:
                    continue
                component_revision = str(
                    normalized_component.get("revisionId") or "")
                if component_revision in seen_component_revisions:
                    previous = seen_component_revisions[component_revision]
                    conflicting = (
                        previous.get("availableAt") != normalized_component.get("availableAt")
                        or previous.get("evidenceQuality") != normalized_component.get("evidenceQuality")
                        or previous.get("source") != normalized_component.get("source"))
                    code = ("conflicting_component_entry" if conflicting
                            else "duplicate_component_entry")
                    component_issues.append(_issue(
                        code,
                        f"{context}.components contains duplicate revisionId "
                        f"{component_revision!r}", source=source))
                else:
                    seen_component_revisions[component_revision] = normalized_component
                canonical_components.append(normalized_component)
            issues.extend(component_issues)
            canonical["components"] = canonical_components
            if canonical_components:
                available_components = [
                    item for item in canonical_components
                    if item.get("availableAt") not in (None, "")]
                max_component = (
                    max(available_components,
                        key=lambda item: replay.parse_timestamp(item["availableAt"]))
                    if available_components else None)
                min_component = (
                    min(available_components,
                        key=lambda item: replay.parse_timestamp(item["availableAt"]))
                    if available_components else None)
                component_max = (max_component.get("availableAt")
                                 if max_component else None)
                component_min = (min_component.get("availableAt")
                                 if min_component else None)
                worst_component = _worst_quality(canonical_components)
                any_date_only = any(
                    bool(item.get("dateOnly")) for item in canonical_components)
                if any_date_only and worst_component in _AUTHORITATIVE_QUALITIES:
                    worst_component = "date_level_approximation"
                missing_components = (len(canonical_components)
                                      - len(available_components))
                aggregate_authoritative = bool(
                    missing_components == 0
                    and all(item.get("authoritative")
                            and not item.get("diagnosticOnly")
                            for item in canonical_components))
                component_stats = {
                    "componentCount": len(canonical_components),
                    "componentRevisionIdsSha256": replay.canonical_sha256(
                        sorted(str(item.get("revisionId"))
                               for item in canonical_components)),
                    "minAvailableAt": component_min,
                    "maxAvailableAt": component_max,
                    "missingTimestampComponentCount": missing_components,
                    "worstComponentEvidenceQuality": worst_component,
                    "aggregateAuthoritative": aggregate_authoritative,
                }
                for field, expected in component_stats.items():
                    if field in entry and entry.get(field) != expected:
                        issues.append(_issue(
                            "aggregate_component_metadata_mismatch",
                            f"{context}.{field} {entry.get(field)!r} disagrees "
                            f"with canonical recomputation {expected!r}",
                            source=source, field=field))
                if canonical.get("availableAt") != component_max:
                    issues.append(_issue(
                        "aggregate_available_at_mismatch",
                        f"{context} availableAt {canonical.get('availableAt')!r} "
                        f"disagrees with canonical maximum component availability "
                        f"{component_max!r}", source=source))
                    canonical["availableAt"] = component_max
                    canonical["knownFrom"] = component_max
                if canonical.get("evidenceQuality") != worst_component:
                    issues.append(_issue(
                        "inconsistent_aggregate_evidence_quality",
                        f"{context} evidenceQuality "
                        f"{canonical.get('evidenceQuality')!r} disagrees with "
                        f"canonical worst component quality "
                        f"{worst_component!r}", source=source))
                    canonical["evidenceQuality"] = worst_component
                if bool(canonical.get("dateOnly")) != bool(any_date_only) \
                        and worst_component == "date_level_approximation":
                    issues.append(_issue(
                        "inconsistent_aggregate_date_only_flag",
                        f"{context} dateOnly {canonical.get('dateOnly')!r} "
                        f"disagrees with canonical component date-only status",
                        source=source))
                canonical["dateOnly"] = bool(any_date_only)
                if bool(canonical.get("authoritative")) != aggregate_authoritative:
                    issues.append(_issue(
                        "inconsistent_aggregate_authoritative_flag",
                        f"{context} authoritative "
                        f"{canonical.get('authoritative')!r} disagrees with "
                        f"canonical recomputation {aggregate_authoritative!r}",
                        source=source))
                canonical["authoritative"] = aggregate_authoritative
                canonical["diagnosticOnly"] = not aggregate_authoritative
                if not aggregate_authoritative and not canonical.get("cohortTag"):
                    canonical["cohortTag"] = (
                        "diagnostic_date_level_approximation" if any_date_only
                        else "diagnostic_non_authoritative")
    return canonical


def canonical_source_observations(prov):
    """Return deterministic per-input source observations from canonical provenance."""
    result = recompute_case_input_provenance(prov)
    observations = []
    for entry in result.get("canonicalInputs") or []:
        observation = {
            "source": entry.get("source"),
            "revisionId": entry.get("revisionId"),
            "availableAt": entry.get("availableAt"),
            "evidenceQuality": entry.get("evidenceQuality"),
            "dateOnly": bool(entry.get("dateOnly")),
            "authoritative": bool(entry.get("authoritative")),
            "diagnosticOnly": bool(entry.get("diagnosticOnly")),
        }
        for key in ("role", "subject", "gameId", "playerId",
                    "fitInformationCutoff", "strictPointInTime",
                    "injuryEvidence"):
            if entry.get(key) not in (None, ""):
                observation[key] = entry.get(key)
        observations.append(observation)
    observations.sort(key=lambda item: (
        str(item.get("source")), str(item.get("revisionId")),
        str(item.get("availableAt"))))
    return observations


def recompute_case_input_provenance(
        prov, *, origin=None, expected_identity=None, player_id=None,
        game_id=None, target_date=None, require_identity=False,
        required_sources=None, case=None, allow_legacy=True):
    """Independently recompute canonical provenance and consistency issues.

    Returns a mapping with canonical normalized inputs, recomputed maxima,
    digest, authority flags, identity checks and explicit issue codes.  This
    is the single canonical implementation used by validation and manifests.
    """
    issues = []
    authority_issues = []
    legacy_reasons = []
    canonical_inputs = []
    source_map = None
    if not isinstance(prov, dict):
        issues.append(_issue("malformed_provenance",
                             "inputProvenance must be a mapping"))
        prov = {}
    version = prov.get("inputProvenanceVersion")
    legacy = False
    if version in (None, ""):
        legacy = True
        legacy_reasons.append("missing_input_provenance_version")
    elif str(version) in LEGACY_INPUT_PROVENANCE_VERSIONS:
        legacy = True
        legacy_reasons.append(
            f"legacy_input_provenance_version:{version}")
    elif str(version) != str(INPUT_PROVENANCE_VERSION):
        legacy = True
        legacy_reasons.append(f"unsupported_input_provenance_version:{version}")
    revision_contract = prov.get("revisionContractVersion")
    if revision_contract not in (None, "") \
            and str(revision_contract) != str(REVISION_CONTRACT_VERSION):
        issues.append(_issue(
            "inconsistent_revision_contract_version",
            f"revisionContractVersion {revision_contract!r} disagrees with "
            f"{REVISION_CONTRACT_VERSION!r}"))
    origin_iso = None
    origin_error = None
    try:
        origin_source = origin if origin not in (None, "") else prov.get("origin")
        if origin_source in (None, ""):
            raise ValueError("origin is required")
        origin_iso = replay.canonical_origin(
            origin_source, context="case input provenance")
    except Exception as error:
        origin_error = str(error)
        issues.append(_issue("invalid_origin", origin_error))
    prov_origin = prov.get("origin")
    if origin_iso is not None and prov_origin not in (None, ""):
        try:
            canonical_prov_origin = replay.canonical_origin(
                prov_origin, context="inputProvenance.origin")
        except Exception as error:
            canonical_prov_origin = None
            issues.append(_issue("invalid_provenance_origin", str(error)))
        if canonical_prov_origin is not None and canonical_prov_origin != origin_iso:
            issues.append(_issue(
                "origin_identity_mismatch",
                f"inputProvenance origin {canonical_prov_origin!r} disagrees "
                f"with expected origin {origin_iso!r}"))
    identity_mismatches = []
    expected = dict(expected_identity or {})
    if player_id is not None:
        expected["playerId"] = player_id
    if game_id is not None:
        expected["gameId"] = game_id
    if target_date is not None:
        expected["targetDate"] = target_date
    identity_fields = (
        ("playerId", "playerId"), ("gameId", "gameId"),
        ("targetDate", "targetDate"))
    for prov_key, expected_key in identity_fields:
        expected_value = expected.get(expected_key)
        if expected_value in (None, ""):
            continue
        provided_value = prov.get(prov_key)
        if provided_value in (None, ""):
            if require_identity:
                identity_mismatches.append({
                    "field": prov_key, "expected": str(expected_value),
                    "provided": None, "reason": "missing_identity_field"})
                issues.append(_issue(
                    "missing_input_identity",
                    f"inputProvenance missing required {prov_key}",
                    field=prov_key))
            continue
        if prov_key == "targetDate":
            try:
                provided_norm = replay._date(provided_value).isoformat()
                expected_norm = replay._date(expected_value).isoformat()
            except Exception:
                provided_norm = str(provided_value)[:10]
                expected_norm = str(expected_value)[:10]
        else:
            provided_norm = str(provided_value)
            expected_norm = str(expected_value)
        if provided_norm != expected_norm:
            identity_mismatches.append({
                "field": prov_key, "expected": expected_norm,
                "provided": provided_norm, "reason": "identity_mismatch"})
            issues.append(_issue(
                "input_identity_mismatch",
                f"inputProvenance {prov_key} {provided_norm!r} disagrees with "
                f"case identity {expected_norm!r}", field=prov_key))
    raw_inputs = prov.get("inputs")
    if raw_inputs is None:
        issues.append(_issue("missing_inputs_list",
                             "inputProvenance.inputs is required"))
    elif not isinstance(raw_inputs, list):
        issues.append(_issue("malformed_inputs_list",
                             "inputProvenance.inputs must be a list"))
    elif not raw_inputs:
        issues.append(_issue("empty_input_provenance",
                             "inputProvenance.inputs must not be empty"))
    else:
        seen_sources = {}
        seen_revisions = {}
        for index, entry in enumerate(raw_inputs):
            entry_context = f"inputProvenance.inputs[{index}]"
            normalized = _canonicalize_input_entry(
                entry, context=entry_context, issues=issues,
                allow_components=True)
            if normalized is None:
                continue
            source = str(normalized.get("source"))
            revision = str(normalized.get("revisionId"))
            if source in seen_sources:
                conflicting = (
                    seen_sources[source].get("revisionId") != revision
                    or seen_sources[source].get("availableAt") != normalized.get("availableAt")
                    or seen_sources[source].get("evidenceQuality") != normalized.get("evidenceQuality"))
                issues.append(_issue(
                    "conflicting_input_entry" if conflicting
                    else "duplicate_input_source",
                    f"duplicate input source {source!r} in inputProvenance.inputs",
                    source=source))
            else:
                seen_sources[source] = normalized
            if revision in seen_revisions:
                previous = seen_revisions[revision]
                conflicting = (
                    previous.get("source") != source
                    or previous.get("availableAt") != normalized.get("availableAt")
                    or previous.get("evidenceQuality") != normalized.get("evidenceQuality"))
                issues.append(_issue(
                    "conflicting_input_revision" if conflicting
                    else "duplicate_input_revision",
                    f"duplicate input revisionId {revision!r} in "
                    "inputProvenance.inputs", source=source))
            else:
                seen_revisions[revision] = normalized
            canonical_inputs.append(normalized)
            for available_key, label in (
                    ("availableAt", "availableAt"),
                    ("fitInformationCutoff", "fitInformationCutoff"),
                    ("fitCutoff", "fitCutoff"),
                    ("closingModelArtifactCutoff",
                     "closingModelArtifactCutoff")):
                value = normalized.get(available_key)
                if value in (None, ""):
                    continue
                if origin_iso is None:
                    continue
                try:
                    replay.validate_information_cutoff(
                        value, origin=origin_iso,
                        label=f"inputProvenance[{source}].{label}",
                        context="case input")
                except ValueError as error:
                    code = ("input_cutoff_leakage"
                            if label == "availableAt"
                            else "fit_artifact_cutoff_leakage")
                    issues.append(_issue(
                        code, str(error), source=source, field=label,
                        availableAt=str(value)))
            for component in normalized.get("components") or ():
                for component_key, component_label in (
                        ("availableAt", "availableAt"),
                        ("fitInformationCutoff", "fitInformationCutoff"),
                        ("fitCutoff", "fitCutoff")):
                    component_available = component.get(component_key)
                    if component_available in (None, "") or origin_iso is None:
                        continue
                    try:
                        replay.validate_information_cutoff(
                            component_available, origin=origin_iso,
                            label=(f"inputProvenance[{source}].components["
                                   f"{component.get('revisionId')}]."
                                   f"{component_label}"),
                            context="case input component")
                    except ValueError as error:
                        code = ("input_cutoff_leakage"
                                if component_key == "availableAt"
                                else "fit_artifact_cutoff_leakage")
                        issues.append(_issue(
                            code, str(error), source=source,
                            field=f"component.{component_label}",
                            availableAt=str(component_available)))
    # Source status map consistency.
    if "sources" in prov:
        raw_sources = prov.get("sources")
        if not isinstance(raw_sources, dict):
            issues.append(_issue("malformed_sources_map",
                                 "inputProvenance.sources must be a mapping"))
        else:
            source_map = raw_sources
            entry_by_source = {str(item.get("source")): item
                               for item in canonical_inputs}
            for source, record in sorted(source_map.items()):
                source_name = str(source)
                input_entry = entry_by_source.get(source_name)
                record_status = None
                if isinstance(record, dict):
                    record_status = record.get("status")
                elif isinstance(record, str):
                    record_status = record
                if input_entry is None:
                    if _status_indicates_used(record_status):
                        issues.append(_issue(
                            "source_map_missing_entry",
                            f"sources[{source_name}] status "
                            f"{record_status!r} claims used input without a "
                            "recorded input entry", source=source_name))
                    elif record_status in (None, ""):
                        issues.append(_issue(
                            "source_map_missing_status",
                            f"sources[{source_name}] requires an explicit "
                            "status", source=source_name))
                else:
                    if record is not None and not isinstance(record, (dict, str)):
                        issues.append(_issue(
                            "malformed_source_status",
                            f"sources[{source_name}] must be a mapping or status",
                            source=source_name))
                    if record_status not in (None, "") \
                            and not _status_indicates_used(record_status):
                        issues.append(_issue(
                            "source_status_conflict",
                            f"sources[{source_name}] status "
                            f"{record_status!r} conflicts with recorded input "
                            "entry", source=source_name))
                    if isinstance(record, dict):
                        comparisons = (
                            ("revisionId", input_entry.get("revisionId")),
                            ("availableAt", input_entry.get("availableAt")),
                            ("evidenceQuality", input_entry.get("evidenceQuality")),
                            ("authoritative", bool(input_entry.get("authoritative"))),
                        )
                        for field, expected_value in comparisons:
                            if field in record and record.get(field) != expected_value:
                                issues.append(_issue(
                                    "inconsistent_source_map",
                                    f"sources[{source_name}].{field} "
                                    f"{record.get(field)!r} disagrees with "
                                    f"recorded input {expected_value!r}",
                                    source=source_name, field=field))
            for source_name in sorted(set(entry_by_source) - {
                    str(key) for key in source_map}):
                issues.append(_issue(
                    "source_map_missing_entry",
                    f"recorded input source {source_name!r} is missing from "
                    "sources status map", source=source_name))
    # C01 feature source completeness derivation/validation.  This is
    # independent of the submitted requiredInputSources list and is evaluated
    # whenever a feature row is supplied in the case.
    completeness = None
    if isinstance(case, dict) and case.get("features") is not None:
        completeness = _evaluate_case_source_completeness(
            prov=prov, case=case, canonical_inputs=canonical_inputs,
            source_map=source_map, issues=issues, origin=origin_iso)
    # Required source contract.
    raw_required = required_sources
    if raw_required is None:
        raw_required = prov.get("requiredInputSources",
                                prov.get("requiredSources"))
    required_source_list = []
    if raw_required is not None:
        if not isinstance(raw_required, (list, tuple, set)):
            issues.append(_issue("malformed_required_input_sources",
                                 "requiredInputSources must be a list"))
        else:
            for item in raw_required:
                if not isinstance(item, str) or not item.strip():
                    issues.append(_issue(
                        "malformed_required_input_sources",
                        f"invalid required source {item!r}"))
                    continue
                if item not in required_source_list:
                    required_source_list.append(item)
    if completeness is not None and completeness.get("status") == "evaluated":
        required_source_list = list(completeness.get("requiredInputSources") or [])
    present_sources = {str(item.get("source")) for item in canonical_inputs}
    if completeness is not None and completeness.get("status") == "evaluated":
        missing_required_sources = sorted(
            set(completeness.get("missingRequiredSources") or []))
    else:
        missing_required_sources = []
        for source_name in sorted(
                set(required_source_list) - present_sources):
            record = (source_map or {}).get(source_name)                 if isinstance(source_map, dict) else None
            record_status = None
            if isinstance(record, dict):
                record_status = record.get("status")
            elif isinstance(record, str):
                record_status = record
            explicit_proof = bool(
                isinstance(record, dict)
                and not _status_indicates_used(record_status)
                and (record.get("explicitFallback") is True
                     or record.get("emptyHistoryProof")
                     or record.get("emptyHistoryVerified") is True)
                and _status_matches_tokens(
                    record_status,
                    _EMPTY_HISTORY_STATUS_TOKENS
                    + _NO_CONTEXT_STATUS_TOKENS
                    + _NO_EVENTS_STATUS_TOKENS
                    + _HMM_FALLBACK_STATUS_TOKENS
                    + _SCHEDULE_FALLBACK_STATUS_TOKENS
                    + _IDENTITY_FALLBACK_STATUS_TOKENS
                    + _INJURY_ABSENT_STATUS_TOKENS
                    + _OPTIONAL_FALLBACK_STATUS_TOKENS))
            if explicit_proof:
                continue
            missing_required_sources.append(source_name)
        missing_required_sources = sorted(missing_required_sources)
    for source_name in missing_required_sources:
        # Avoid duplicating the richer completeness issue emitted above.
        if any(item.get("code") == "missing_required_input_source"
               and item.get("source") == source_name for item in issues):
            continue
        issues.append(_issue(
            "missing_required_input_source",
            f"required input source {source_name!r} has no recorded input entry",
            source=source_name))
    # Recompute aggregate availability/quality/digest.
    available_entries = [
        entry for entry in canonical_inputs
        if entry.get("availableAt") not in (None, "")]
    max_entry = None
    for entry in available_entries:
        if max_entry is None or replay.parse_timestamp(
                entry["availableAt"]) > replay.parse_timestamp(
                    max_entry["availableAt"]):
            max_entry = entry
    max_availability = max_entry.get("availableAt") if max_entry else None
    max_source = max_entry.get("source") if max_entry else None
    max_quality = max_entry.get("evidenceQuality") if max_entry else None
    worst_quality = _worst_quality(canonical_inputs) if canonical_inputs else "unknown"
    missing_sources = [str(entry.get("source")) for entry in canonical_inputs
                       if entry.get("availableAt") in (None, "")]
    non_authoritative_sources = [
        str(entry.get("source")) for entry in canonical_inputs
        if not entry.get("authoritative")]
    labels = []
    for entry in canonical_inputs:
        for label in entry.get("approximationLabels") or ():
            if label not in labels:
                labels.append(label)
    any_date_only = any(bool(entry.get("dateOnly"))
                        for entry in canonical_inputs)
    digest = replay.canonical_sha256([
        (entry.get("source"), entry.get("revisionId"),
         entry.get("availableAt"), entry.get("evidenceQuality"))
        for entry in canonical_inputs])
    legacy = bool(legacy)
    if legacy and not allow_legacy:
        issues.append(_issue(
            "legacy_input_provenance_rejected",
            f"legacy/unsupported input provenance: {', '.join(legacy_reasons)}"))
    inputs_authoritative = bool(
        canonical_inputs
        and all(entry.get("availableAt") not in (None, "")
                and entry.get("authoritative")
                and not entry.get("diagnosticOnly")
                and not entry.get("dateOnly")
                for entry in canonical_inputs)
        and max_availability is not None)
    # Compare caller-supplied aggregate claims with canonical recomputation.
    supplied_max = prov.get("maxInputAvailability")
    if "maxInputAvailability" in prov:
        if supplied_max in (None, ""):
            if max_availability is not None:
                issues.append(_issue(
                    "max_input_availability_mismatch",
                    f"maxInputAvailability is empty but canonical maximum is "
                    f"{max_availability!r}"))
        else:
            try:
                if replay._is_date_only_cutoff(supplied_max):
                    normalized_supplied_max = replay.resolve_cutoff(
                        supplied_max, label="maxInputAvailability"
                    )["latestAllowedInputAvailability"]
                else:
                    normalized_supplied_max = replay.canonical_timestamp(
                        supplied_max, label="maxInputAvailability")
            except Exception as error:
                normalized_supplied_max = None
                issues.append(_issue(
                    "malformed_max_input_availability", str(error)))
            if normalized_supplied_max is not None and (
                    max_availability is None
                    or replay.parse_timestamp(normalized_supplied_max)
                    != replay.parse_timestamp(max_availability)):
                issues.append(_issue(
                    "max_input_availability_mismatch",
                    f"maxInputAvailability {supplied_max!r} disagrees with "
                    f"canonical maximum {max_availability!r}"))
    elif inputs_authoritative:
        authority_issues.append(_issue(
            "missing_max_input_availability",
            "authoritative provenance requires maxInputAvailability"))
    if "maxInputAvailabilitySource" in prov \
            and prov.get("maxInputAvailabilitySource") != max_source:
        issues.append(_issue(
            "max_input_availability_source_mismatch",
            f"maxInputAvailabilitySource "
            f"{prov.get('maxInputAvailabilitySource')!r} disagrees with "
            f"canonical source {max_source!r}"))
    if "maxInputAvailabilityEvidenceQuality" in prov \
            and prov.get("maxInputAvailabilityEvidenceQuality") != max_quality:
        issues.append(_issue(
            "max_input_availability_quality_mismatch",
            f"maxInputAvailabilityEvidenceQuality "
            f"{prov.get('maxInputAvailabilityEvidenceQuality')!r} disagrees "
            f"with canonical quality {max_quality!r}"))
    if "worstInputEvidenceQuality" in prov \
            and prov.get("worstInputEvidenceQuality") != worst_quality:
        issues.append(_issue(
            "worst_input_quality_mismatch",
            f"worstInputEvidenceQuality "
            f"{prov.get('worstInputEvidenceQuality')!r} disagrees with "
            f"canonical {worst_quality!r}"))
    if "missingTimestampSources" in prov:
        supplied_missing = prov.get("missingTimestampSources")
        if not isinstance(supplied_missing, (list, tuple)) \
                or sorted(map(str, supplied_missing)) != sorted(missing_sources):
            issues.append(_issue(
                "missing_timestamp_sources_mismatch",
                f"missingTimestampSources {supplied_missing!r} disagrees with "
                f"canonical {missing_sources!r}"))
    if "nonAuthoritativeSources" in prov:
        supplied_non_auth = prov.get("nonAuthoritativeSources")
        if not isinstance(supplied_non_auth, (list, tuple)) \
                or sorted(map(str, supplied_non_auth)) != sorted(
                    non_authoritative_sources):
            issues.append(_issue(
                "non_authoritative_sources_mismatch",
                f"nonAuthoritativeSources {supplied_non_auth!r} disagrees with "
                f"canonical {non_authoritative_sources!r}"))
    if "approximationLabels" in prov:
        supplied_labels = prov.get("approximationLabels")
        if not isinstance(supplied_labels, (list, tuple)) \
                or set(map(str, supplied_labels)) != set(labels):
            issues.append(_issue(
                "approximation_labels_mismatch",
                f"approximationLabels {supplied_labels!r} disagrees with "
                f"canonical {labels!r}"))
    if "revisionDigest" in prov:
        supplied_digest = prov.get("revisionDigest")
        if supplied_digest != digest:
            issues.append(_issue(
                "revision_digest_mismatch",
                f"revisionDigest {supplied_digest!r} disagrees with canonical "
                f"{digest!r}"))
    elif inputs_authoritative:
        authority_issues.append(_issue(
            "missing_revision_digest",
            "authoritative provenance requires revisionDigest"))
    if legacy:
        authority_issues.append(_issue(
            "legacy_input_provenance",
            f"legacy/unsupported input provenance version: "
            f"{', '.join(legacy_reasons) or 'unknown'}"))
    # Authority claims must agree with canonical recomputation.  For legacy
    # provenance lacking a supported version, validate the caller's aggregate
    # flags against the entry-derived authority so explicit legacy diagnostic
    # reads remain readable (but are never authoritative).
    authority_blocking_issues = [
        item for item in authority_issues
        if item.get("code") != "legacy_input_provenance"]
    entry_authoritative = bool(
        inputs_authoritative and not issues and not authority_blocking_issues)
    canonical_authoritative = bool(entry_authoritative and not legacy)
    flag_reference_authoritative = (
        canonical_authoritative if not legacy else entry_authoritative)
    if "authoritative" in prov:
        claimed = prov.get("authoritative")
        if not isinstance(claimed, bool):
            issues.append(_issue(
                "malformed_authoritative_flag",
                f"authoritative flag must be boolean, got {claimed!r}"))
        elif claimed != flag_reference_authoritative:
            issues.append(_issue(
                "inconsistent_authoritative_flag",
                f"authoritative={claimed!r} disagrees with canonical "
                f"recomputation {flag_reference_authoritative!r}"))
    elif entry_authoritative:
        authority_issues.append(_issue(
            "missing_authoritative_flag",
            "authoritative provenance requires explicit authoritative flag"))
    if "diagnosticOnly" in prov:
        claimed = prov.get("diagnosticOnly")
        if not isinstance(claimed, bool) \
                or claimed != (not flag_reference_authoritative):
            issues.append(_issue(
                "inconsistent_diagnostic_only_flag",
                f"diagnosticOnly={prov.get('diagnosticOnly')!r} disagrees with "
                f"canonical recomputation {not flag_reference_authoritative!r}"))
    canonical_cohort_tag = (
        "diagnostic_date_level_approximation" if any_date_only
        else ("diagnostic_non_authoritative"
              if not flag_reference_authoritative and canonical_inputs else None))
    if "cohortTag" in prov and prov.get("cohortTag") != canonical_cohort_tag:
        issues.append(_issue(
            "inconsistent_cohort_tag",
            f"cohortTag {prov.get('cohortTag')!r} disagrees with canonical "
            f"{canonical_cohort_tag!r}"))
    if legacy:
        canonical_authoritative = False
    leakage_issues = [item for item in issues
                      if item["code"] in ("input_cutoff_leakage",
                                          "fit_artifact_cutoff_leakage")]
    malformed_codes = {
        "malformed_provenance", "malformed_input_entry", "missing_inputs_list",
        "malformed_inputs_list", "invalid_origin", "invalid_provenance_origin",
        "malformed_sources_map", "malformed_source_status",
        "malformed_required_input_sources", "missing_source_identity",
        "missing_revision_identity", "malformed_aggregate_components",
        "malformed_authoritative_flag", "malformed_max_input_availability",
    }
    malformed_issues = [item for item in issues
                        if item["code"] in malformed_codes]
    completeness_issues = [item for item in issues
                           if item.get("completenessOnly")]
    hard_issues = [item for item in issues if item not in leakage_issues
                   and item not in malformed_issues
                   and item not in completeness_issues]
    if leakage_issues:
        status = "rejected_input_leakage"
    elif malformed_issues:
        status = "rejected_malformed_provenance"
    elif hard_issues:
        status = "rejected_inconsistent_provenance"
    elif not canonical_inputs:
        status = "no_input_provenance_recorded"
    elif canonical_authoritative:
        status = "authoritative_eligible"
    elif legacy:
        status = "diagnostic_legacy_provenance"
    elif completeness_issues:
        status = "diagnostic_incomplete_sources"
    else:
        status = "diagnostic_non_authoritative"
    invalid = bool(leakage_issues or malformed_issues or hard_issues
                   or not canonical_inputs)
    if invalid:
        eligible = False
    elif canonical_authoritative:
        eligible = True
    else:
        eligible = bool(allow_legacy) if legacy else True
    if canonical_inputs and not invalid and not canonical_authoritative:
        eligible = True
    completeness_fields = {
        "sourceRequirementContractVersion": SOURCE_REQUIREMENT_CONTRACT_VERSION,
        "sourceDerivationVersion": SOURCE_DERIVATION_VERSION,
        "requiredSourceMap": (completeness or {}).get("requiredSourceMap") or {},
        "usedSourceMap": (completeness or {}).get("usedSourceMap") or {},
        "unavailableSourceMap": (
            completeness or {}).get("unavailableSourceMap") or {},
        "requiredSourceMapSha256": (
            (completeness or {}).get("requiredSourceMapSha256")),
        "usedSourceMapSha256": (
            (completeness or {}).get("usedSourceMapSha256")),
        "unavailableSourceMapSha256": (
            (completeness or {}).get("unavailableSourceMapSha256")),
        "sourceCompletenessDigest": (
            (completeness or {}).get("sourceCompletenessDigest")),
        "featureSourceDerivations": (
            (completeness or {}).get("featureSourceDerivations")),
        "featureSourceDerivationSha256": (
            (completeness or {}).get("featureSourceDerivationSha256")),
        "selectedPathsByFamily": (
            ((completeness or {}).get("featureSourceDerivations") or {})
            .get("selectedPathsByFamily") or {}),
        "sourceCompletenessStatus": (
            (completeness or {}).get("status")
            or "not_evaluated_missing_features"),
    }
    canonical = {
        "inputProvenanceVersion": INPUT_PROVENANCE_VERSION,
        "revisionContractVersion": REVISION_CONTRACT_VERSION,
        "origin": origin_iso,
        "playerId": str(prov.get("playerId")) if prov.get("playerId") not in (None, "") else None,
        "gameId": str(prov.get("gameId")) if prov.get("gameId") not in (None, "") else None,
        "targetDate": (str(prov.get("targetDate"))[:10]
                       if prov.get("targetDate") not in (None, "") else None),
        "sources": source_map if isinstance(source_map, dict) else {},
        "inputs": canonical_inputs,
        "requiredInputSources": required_source_list,
        "maxInputAvailability": max_availability,
        "maxInputAvailabilitySource": max_source,
        "maxInputAvailabilityEvidenceQuality": max_quality,
        "worstInputEvidenceQuality": worst_quality,
        "missingTimestampSources": missing_sources,
        "nonAuthoritativeSources": non_authoritative_sources,
        "authoritative": canonical_authoritative,
        "diagnosticOnly": not canonical_authoritative,
        "cohortTag": canonical_cohort_tag,
        "approximationLabels": labels,
        "revisionDigest": digest,
        "legacy": legacy,
        **completeness_fields,
    }
    return {
        "origin": origin_iso,
        "canonical": canonical,
        "canonicalInputs": canonical_inputs,
        "recomputed": {
            "maxInputAvailability": max_availability,
            "maxInputAvailabilitySource": max_source,
            "maxInputAvailabilityEvidenceQuality": max_quality,
            "worstInputEvidenceQuality": worst_quality,
            "missingTimestampSources": missing_sources,
            "nonAuthoritativeSources": non_authoritative_sources,
            "approximationLabels": labels,
            "revisionDigest": digest,
            "authoritative": canonical_authoritative,
            "diagnosticOnly": not canonical_authoritative,
            "cohortTag": canonical_cohort_tag,
            "inputCount": len(canonical_inputs),
            "dateOnlyInputs": any_date_only,
            "sourceCompletenessStatus": completeness_fields[
                "sourceCompletenessStatus"],
            "requiredInputSources": required_source_list,
            "requiredSourceMapSha256": completeness_fields[
                "requiredSourceMapSha256"],
            "usedSourceMapSha256": completeness_fields[
                "usedSourceMapSha256"],
            "unavailableSourceMapSha256": completeness_fields[
                "unavailableSourceMapSha256"],
            "sourceCompletenessDigest": completeness_fields[
                "sourceCompletenessDigest"],
            "featureSourceDerivationSha256": completeness_fields[
                "featureSourceDerivationSha256"],
        },
        "issues": issues,
        "authorityIssues": authority_issues,
        "rejectionReasons": sorted({item["code"] for item in
                                    issues + authority_issues}),
        "canonicalInputsAuthoritative": inputs_authoritative,
        "identityMismatches": identity_mismatches,
        "requiredInputSources": required_source_list,
        "missingRequiredSources": missing_required_sources,
        "requiredSourceMap": completeness_fields["requiredSourceMap"],
        "usedSourceMap": completeness_fields["usedSourceMap"],
        "unavailableSourceMap": completeness_fields["unavailableSourceMap"],
        "requiredSourceMapSha256": completeness_fields[
            "requiredSourceMapSha256"],
        "usedSourceMapSha256": completeness_fields["usedSourceMapSha256"],
        "unavailableSourceMapSha256": completeness_fields[
            "unavailableSourceMapSha256"],
        "sourceCompletenessDigest": completeness_fields[
            "sourceCompletenessDigest"],
        "featureSourceDerivations": completeness_fields[
            "featureSourceDerivations"],
        "featureSourceDerivationSha256": completeness_fields[
            "featureSourceDerivationSha256"],
        "selectedPathsByFamily": completeness_fields["selectedPathsByFamily"],
        "missingFallbackProofSources": (
            (completeness or {}).get("missingFallbackProofSources") or []),
        "sourceCompletenessStatus": completeness_fields[
            "sourceCompletenessStatus"],
        "featureRowDigest": _safe_case_feature_row_digest(case),
        "legacy": legacy,
        "legacyReasons": legacy_reasons,
        "status": status,
        "invalid": invalid,
        "legacyDiagnosticAllowed": bool(legacy and allow_legacy and not invalid),
    }


def _case_feature_provenance_contract(case, canonical_prov):
    """Check optional/fallback missingness contract against case features."""
    if not isinstance(case, dict) or not isinstance(canonical_prov, dict):
        return []
    issues = []
    inputs = canonical_prov.get("inputs") or []
    input_sources = {str(entry.get("source")) for entry in inputs}
    sources_map = canonical_prov.get("sources") or {}
    features = case.get("features")
    feature_index = FEATURE_INDEX
    flags = case.get("missingnessFlags")
    if not isinstance(flags, dict):
        flags = {}
    checks = (
        ("advancedStats", "advanced_available", "advanced_missing"),
        ("opportunityFeatures", "opportunity_available", "opportunity_missing"),
    )
    for source, feature_name, missing_flag in checks:
        has_entry = source in input_sources
        feature_observed = None
        if isinstance(features, (list, tuple)) and feature_name in feature_index:
            index = feature_index[feature_name]
            if index < len(features) and features[index] is not None:
                try:
                    feature_observed = float(features[index]) == 1.0
                except (TypeError, ValueError):
                    feature_observed = None
        status = None
        record = sources_map.get(source)
        if isinstance(record, dict):
            status = record.get("status")
        elif isinstance(record, str):
            status = record
        used_status = _status_indicates_used(status)
        if has_entry and feature_observed is False:
            issues.append(_issue(
                "optional_input_missingness_conflict",
                f"case {source} input is recorded but feature "
                f"{feature_name} is not observed", source=source))
        if (not has_entry) and feature_observed is True:
            issues.append(_issue(
                "optional_input_silently_observed",
                f"case feature {feature_name} is observed without a recorded "
                f"{source} input", source=source))
        if not has_entry and isinstance(features, (list, tuple)):
            family = ("advanced_stats" if source == "advancedStats"
                      else "opportunity_features")
            observed_fields = []
            for column in FEATURE_SOURCE_FAMILIES.get(family, ()):
                if column == feature_name:
                    continue
                idx = feature_index.get(column)
                if idx is None or idx >= len(features):
                    continue
                raw = features[idx]
                if raw is None:
                    continue
                try:
                    number = float(raw)
                except (TypeError, ValueError):
                    continue
                if math.isfinite(number) and number != 0.0:
                    observed_fields.append(column)
            if observed_fields and not any(
                    item.get("code") == "optional_input_silently_observed"
                    and item.get("source") == source for item in issues):
                issues.append(_issue(
                    "optional_input_silently_observed",
                    f"case observed optional feature(s) {observed_fields[:4]} "
                    f"without a recorded {source} input", source=source,
                    fields=observed_fields[:8]))
        if (not has_entry) and used_status:
            issues.append(_issue(
                "source_map_missing_entry",
                f"source {source} claims used but has no input entry",
                source=source))
        if missing_flag in flags:
            if flags.get(missing_flag) is False and not has_entry:
                issues.append(_issue(
                    "optional_input_silently_observed",
                    f"missingness flag {missing_flag}=False without recorded "
                    f"{source} input", source=source))
            if flags.get(missing_flag) is True and has_entry \
                    and feature_observed is True:
                issues.append(_issue(
                    "optional_input_missingness_conflict",
                    f"missingness flag {missing_flag}=True conflicts with "
                    f"recorded observed {source} input", source=source))
    return issues


def validate_case_universe(case_or_universe, *, origin=None, player_id=None,
                           game_id=None, target_date=None, require_authoritative=False,
                           allow_diagnostic=True):
    """Independently validate origin-universe eligibility for a case.

    Recomputes the case-universe flags from the recorded origin-only
    certification fields and cross-checks the case coverage/team-resolution
    and origin/identity evidence.  Retains diagnostics with explicit reasons;
    an outcome-derived/retrospective or missing universe is never
    authoritative release evidence.
    """
    case_like = isinstance(case_or_universe, dict) and any(
        key in case_or_universe for key in (
            "caseId", "targetDate", "origin", "coverage", "features",
            "caseUniverse", "inputProvenance", "playerId", "gameId"))
    if case_like:
        case = case_or_universe
        universe = case_or_universe.get("caseUniverse")
    else:
        case = None
        universe = case_or_universe if isinstance(case_or_universe, dict) else None
    issues = []
    reasons = []
    if not isinstance(universe, dict):
        issues.append(_issue("missing_case_universe",
                             "case has no caseUniverse record"))
        return {
            "checked": True,
            "present": False,
            "status": "missing_case_universe",
            "eligibleAuthoritative": False,
            "eligibleDiagnostic": bool(allow_diagnostic),
            "authoritativeActivationEligible": False,
            "forecastOpportunity": False,
            "reasons": ["missing_case_universe"],
            "issues": issues,
            "rejectionReasons": ["missing_case_universe"],
            "canonical": None,
        }
    coverage = (case or {}).get("coverage")
    coverage_universe = (coverage or {}).get("caseUniverse") \
        if isinstance(coverage, dict) else None
    if isinstance(coverage_universe, dict):
        for key in ("version", "targetIdentificationSource",
                    "retrospectiveMatchedCohort", "forecastOpportunity",
                    "cohort", "diagnosticRetrospective",
                    "originIdentityCertified", "originMatchupCertified",
                    "originKnownPlayerUniverse", "originKnownGameUniverse",
                    "authoritativeTeamClaimEligible",
                    "authoritativeMatchupClaimEligible",
                    "authoritativeActivationEligible"):
            if key in coverage_universe and universe.get(key) != coverage_universe.get(key):
                issues.append(_issue(
                    "case_universe_conflict",
                    f"caseUniverse.{key} disagrees with coverage.caseUniverse",
                    field=key))
    version = universe.get("version")
    legacy = False
    if version in (None, ""):
        legacy = True
        reasons.append("missing_case_universe_version")
    elif str(version) != str(CASE_UNIVERSE_VERSION):
        legacy = True
        reasons.append(f"unsupported_case_universe_version:{version}")
    target_source = str(universe.get("targetIdentificationSource") or "")
    origin_universe_source = (
        target_source == "origin_known_player_game_universe")
    if not origin_universe_source:
        if target_source == "historical_final_outcome_target":
            reasons.append("outcome_derived_retrospective_target")
        else:
            reasons.append("non_origin_universe_target_source")
    identity_certified = bool(universe.get("originIdentityCertified"))
    matchup_certified = bool(universe.get("originMatchupCertified"))
    diagnostic_retrospective = bool(universe.get("diagnosticRetrospective"))
    expected_retrospective = not origin_universe_source
    expected_forecast = bool(
        origin_universe_source and identity_certified and matchup_certified
        and not diagnostic_retrospective)
    expected_authoritative_cohort = bool(
        identity_certified and matchup_certified
        and not diagnostic_retrospective)
    expected_team_claim = bool(
        expected_authoritative_cohort and origin_universe_source)
    expected_activation = bool(
        expected_forecast and expected_authoritative_cohort)
    canonical_flags = {
        "retrospectiveMatchedCohort": expected_retrospective,
        "forecastOpportunity": expected_forecast,
        "diagnosticRetrospective": bool(
            diagnostic_retrospective or not identity_certified
            or not matchup_certified),
        "originKnownPlayerUniverse": identity_certified,
        "originKnownGameUniverse": matchup_certified,
        "authoritativeTeamClaimEligible": expected_team_claim,
        "authoritativeMatchupClaimEligible": expected_team_claim,
        "authoritativeActivationEligible": expected_activation,
    }
    for field, expected in canonical_flags.items():
        if field not in universe:
            issues.append(_issue(
                "incomplete_case_universe",
                f"caseUniverse missing {field}", field=field))
            continue
        if bool(universe.get(field)) != bool(expected):
            issues.append(_issue(
                "inconsistent_case_universe_flags",
                f"caseUniverse.{field}={universe.get(field)!r} disagrees with "
                f"origin-universe recomputation {expected!r}", field=field))
    if diagnostic_retrospective != (
            not identity_certified or not matchup_certified):
        issues.append(_issue(
            "inconsistent_case_universe_flags",
            "diagnosticRetrospective disagrees with origin certification",
            field="diagnosticRetrospective"))
    expected_cohort = None
    team_resolution = None
    if isinstance(coverage, dict) and isinstance(coverage.get("teamResolution"), dict):
        team_resolution = coverage["teamResolution"]
        membership_status = team_resolution.get("membershipStatus")
        schedule_authoritative = bool(team_resolution.get("scheduleAuthoritative"))
        team_confirmed = bool(
            team_resolution.get("teamConfirmedBySchedule",
                                team_resolution.get("confirmed")))
        origin_team = team_resolution.get("originTeam")
        opponent_id = team_resolution.get("opponentId")
        recomputed_identity = bool(
            origin_team is not None
            and bool(team_resolution.get("membershipVerified"))
            and membership_status not in ("ambiguous",))
        recomputed_matchup = bool(
            origin_team is not None and opponent_id is not None
            and schedule_authoritative and team_confirmed)
        if recomputed_identity != identity_certified:
            issues.append(_issue(
                "case_universe_team_conflict",
                "originIdentityCertified disagrees with coverage.teamResolution"))
        if recomputed_matchup != matchup_certified:
            issues.append(_issue(
                "case_universe_matchup_conflict",
                "originMatchupCertified disagrees with "
                "coverage.teamResolution"))
        if origin_team is None:
            expected_cohort = (
                "diagnostic_retrospective_ambiguous_identity"
                if membership_status == "ambiguous"
                else "diagnostic_retrospective_unknown_identity")
        elif membership_status == "ambiguous":
            expected_cohort = "diagnostic_retrospective_ambiguous_identity"
        elif membership_status == "provisional":
            expected_cohort = "diagnostic_retrospective_provisional_identity"
        elif recomputed_identity and recomputed_matchup:
            expected_cohort = "origin_known_authoritative_matchup"
        elif recomputed_identity and schedule_authoritative:
            expected_cohort = "diagnostic_retrospective_matchup_unavailable"
        else:
            expected_cohort = "diagnostic_retrospective_schedule_unavailable"
        if universe.get("cohort") != expected_cohort:
            issues.append(_issue(
                "case_universe_cohort_mismatch",
                f"caseUniverse.cohort {universe.get('cohort')!r} disagrees with "
                f"coverage recomputation {expected_cohort!r}", field="cohort"))
    elif isinstance(coverage, dict):
        for key, expected in (
                ("originIdentityCertified", identity_certified),
                ("originMatchupCertified", matchup_certified),
                ("diagnosticRetrospective", bool(
                    diagnostic_retrospective or not identity_certified
                    or not matchup_certified)),
                ("cohort", universe.get("cohort"))):
            if key in coverage and coverage.get(key) != expected:
                issues.append(_issue(
                    "case_universe_coverage_conflict",
                    f"coverage.{key} disagrees with caseUniverse", field=key))
    if case is not None:
        if origin not in (None, ""):
            try:
                case_origin = replay.canonical_origin(
                    case.get("origin"), context="case universe origin")
                expected_origin = replay.canonical_origin(origin)
                if case_origin != expected_origin:
                    issues.append(_issue(
                        "case_universe_identity_mismatch",
                        "case origin disagrees with expected origin"))
            except Exception as error:
                issues.append(_issue("invalid_case_origin", str(error)))
        for field, expected_value in (
                ("playerId", player_id), ("gameId", game_id)):
            if expected_value not in (None, "") and case.get(field) not in (None, "") \
                    and str(case.get(field)) != str(expected_value):
                issues.append(_issue(
                    "case_universe_identity_mismatch",
                    f"case {field} disagrees with expected identity",
                    field=field))
        for key in ("caseId", "origin", "playerId", "gameId", "targetDate"):
            if key in universe and universe.get(key) not in (None, "") \
                    and key in case and case.get(key) not in (None, ""):
                if key == "targetDate":
                    if str(universe[key])[:10] != str(case[key])[:10]:
                        issues.append(_issue(
                            "case_universe_identity_mismatch",
                            "caseUniverse.targetDate disagrees with case",
                            field=key))
                elif key == "origin":
                    try:
                        if replay.canonical_origin(universe[key]) != replay.canonical_origin(case[key]):
                            issues.append(_issue(
                                "case_universe_identity_mismatch",
                                "caseUniverse.origin disagrees with case",
                                field=key))
                    except Exception:
                        issues.append(_issue(
                            "case_universe_identity_mismatch",
                            "invalid caseUniverse.origin", field=key))
                elif str(universe[key]) != str(case[key]):
                    issues.append(_issue(
                        "case_universe_identity_mismatch",
                        f"caseUniverse.{key} disagrees with case", field=key))
        if expected_activation:
            if case.get("team") in (None, "") or case.get("opponent") in (None, ""):
                issues.append(_issue(
                    "case_universe_missing_team_identity",
                    "authoritative origin-universe case requires team and "
                    "opponent identity"))
            if team_resolution is not None:
                if case.get("team") not in (None, "") \
                        and str(case.get("team")) != str(team_resolution.get("originTeam")):
                    issues.append(_issue(
                        "case_universe_team_conflict",
                        "case team disagrees with teamResolution.originTeam"))
                if case.get("opponent") not in (None, "") \
                        and str(case.get("opponent")) != str(team_resolution.get("opponentId")):
                    issues.append(_issue(
                        "case_universe_matchup_conflict",
                        "case opponent disagrees with teamResolution.opponentId"))
    authoritative_checks = (
        origin_universe_source and identity_certified and matchup_certified
        and not diagnostic_retrospective
        and universe.get("forecastOpportunity") is True
        and universe.get("originKnownPlayerUniverse") is True
        and universe.get("originKnownGameUniverse") is True
        and universe.get("authoritativeTeamClaimEligible") is True
        and universe.get("authoritativeMatchupClaimEligible") is True
        and universe.get("authoritativeActivationEligible") is True
        and str(universe.get("cohort") or "") == "origin_known_authoritative_matchup"
    )
    if not universe.get("forecastOpportunity"):
        reasons.append("forecast_opportunity_false")
    if not universe.get("authoritativeActivationEligible"):
        reasons.append("authoritative_activation_ineligible")
    if universe.get("retrospectiveMatchedCohort"):
        reasons.append("retrospective_matched_cohort")
    if universe.get("diagnosticRetrospective") or diagnostic_retrospective:
        reasons.append("diagnostic_retrospective")
    if legacy:
        reasons.append("legacy_case_universe")
    hard_issues = [item for item in issues
                   if item["code"] not in ("missing_case_universe",)]
    eligible_authoritative = bool(
        not legacy and authoritative_checks and not issues)
    eligible_diagnostic = bool(
        allow_diagnostic and not hard_issues)
    if not eligible_authoritative and not reasons and issues:
        reasons.extend(sorted({item["code"] for item in issues}))
    if not eligible_authoritative and not legacy and not issues:
        if not reasons:
            reasons.append("case_universe_ineligible")
    if issues:
        status = ("case_universe_invalid" if hard_issues
                  else "case_universe_ineligible")
        if any(item["code"] == "missing_case_universe" for item in issues):
            status = "missing_case_universe"
    elif eligible_authoritative:
        status = "authoritative_eligible"
    elif legacy:
        status = "diagnostic_legacy_case_universe"
    else:
        status = "diagnostic_retrospective_only"
    if require_authoritative and not eligible_authoritative:
        eligible_diagnostic = False
        status = "rejected_non_authoritative_universe"
    return {
        "checked": True,
        "present": True,
        "version": version,
        "legacy": bool(legacy),
        "originUniverseSource": bool(origin_universe_source),
        "targetIdentificationSource": target_source,
        "forecastOpportunity": bool(universe.get("forecastOpportunity")),
        "authoritativeActivationEligible": bool(
            universe.get("authoritativeActivationEligible")),
        "recomputed": {
            "originUniverseSource": bool(origin_universe_source),
            "forecastOpportunity": expected_forecast,
            "authoritativeActivationEligible": expected_activation,
            "originIdentityCertified": identity_certified,
            "originMatchupCertified": matchup_certified,
            "diagnosticRetrospective": canonical_flags["diagnosticRetrospective"],
            "retrospectiveMatchedCohort": expected_retrospective,
            "authoritativeTeamClaimEligible": expected_team_claim,
            "authoritativeMatchupClaimEligible": expected_team_claim,
            "cohort": expected_cohort or universe.get("cohort"),
        },
        "status": status,
        "eligibleAuthoritative": eligible_authoritative,
        "eligibleDiagnostic": eligible_diagnostic,
        "requireAuthoritative": bool(require_authoritative),
        "allowDiagnostic": bool(allow_diagnostic),
        "reasons": sorted(dict.fromkeys(reasons)),
        "rejectionReasons": sorted({*reasons,
                                    *(item["code"] for item in issues)}),
        "issues": issues,
        "canonical": {key: universe.get(key) for key in universe},
    }


def make_origin_universe_record(
        *, target_identification_source="origin_known_player_game_universe",
        origin_identity_certified=True, origin_matchup_certified=True,
        diagnostic_retrospective=None, cohort=None):
    """Build a canonical origin-universe record from explicit certification flags."""
    origin_source = (
        str(target_identification_source) == "origin_known_player_game_universe")
    identity = bool(origin_identity_certified)
    matchup = bool(origin_matchup_certified)
    diag = (not identity or not matchup) if diagnostic_retrospective is None \
        else bool(diagnostic_retrospective)
    authoritative_cohort = bool(identity and matchup and not diag)
    forecast = bool(origin_source and identity and matchup and not diag)
    if cohort is None:
        if not identity:
            cohort = "diagnostic_retrospective_unknown_identity"
        elif diag:
            cohort = "diagnostic_retrospective_matchup_unavailable"
        else:
            cohort = "origin_known_authoritative_matchup"
    return {
        "version": CASE_UNIVERSE_VERSION,
        "targetIdentificationSource": str(target_identification_source),
        "retrospectiveMatchedCohort": bool(not origin_source),
        "forecastOpportunity": forecast,
        "cohort": str(cohort),
        "diagnosticRetrospective": diag,
        "originIdentityCertified": identity,
        "originMatchupCertified": matchup,
        "originKnownPlayerUniverse": identity,
        "originKnownGameUniverse": matchup,
        "authoritativeTeamClaimEligible": bool(
            authoritative_cohort and origin_source),
        "authoritativeMatchupClaimEligible": bool(
            authoritative_cohort and origin_source),
        "authoritativeActivationEligible": bool(
            forecast and authoritative_cohort),
    }


def make_origin_universe_coverage(
        universe, *, team=None, opponent=None, membership_status="verified",
        membership_verified=None, schedule_authoritative=None,
        team_confirmed=None):
    """Build matching coverage fields for an origin-universe case fixture."""
    universe = dict(universe or {})
    membership_verified = bool(universe.get("originIdentityCertified")) \
        if membership_verified is None else bool(membership_verified)
    schedule_authoritative = bool(universe.get("originMatchupCertified")) \
        if schedule_authoritative is None else bool(schedule_authoritative)
    team_confirmed = bool(universe.get("originMatchupCertified")) \
        if team_confirmed is None else bool(team_confirmed)
    return {
        "caseUniverse": dict(universe),
        "originIdentityCertified": bool(universe.get("originIdentityCertified")),
        "originMatchupCertified": bool(universe.get("originMatchupCertified")),
        "diagnosticRetrospective": bool(universe.get("diagnosticRetrospective")),
        "cohort": universe.get("cohort"),
        "teamResolution": {
            "originTeam": team, "opponentId": opponent,
            "membershipStatus": membership_status,
            "membershipVerified": membership_verified,
            "scheduleAuthoritative": schedule_authoritative,
            "teamConfirmedBySchedule": team_confirmed,
            "confirmed": team_confirmed,
            "originScheduleConfirmed": team_confirmed,
        },
        "schedule": {
            "authoritative": schedule_authoritative,
            "strictPointInTime": schedule_authoritative,
        },
    }


def build_case_input_provenance(evidence, *, player_id, game_id, target_date,
                                origin, history_rows=None, team_ctx=None,
                                opponent_id=None, hmm_fit=None, hmm_params=None,
                                hmm_info=None, advanced_detail=None,
                                include_optional=False,
                                eligible_history_count=None, features=None,
                                missingness=None, missingness_flags=None,
                                case_universe=None, coverage=None,
                                feature_source_derivations=None,
                                scoring_version=None):
    """Extract per-source input identity/availability/quality for a case.

    C01 additionally emits separate required/used/unavailable source maps,
    canonical hashes and selected source-derivation paths derived from the
    actual feature vector and origin universe contract.
    """
    origin_iso = replay.canonical_origin(origin)
    history_rows = list(history_rows or ())
    sources = {}
    aggregate_entries = []
    # 0. Explicit quarter/closing evidence tied to appearance revisions.  The
    # enriched row values are only accepted through their appearance row
    # revision identity/availability (never inferred from a later vintage).
    target_day_text = str(target_date)[:10]

    def _evidence_source_member(source, row, payload_extra, *, role,
                                extra_labels=()):
        base = _appearance_history_member(row)
        member = copy.deepcopy(base)
        member["source"] = source
        member["role"] = role
        member["revisionId"] = (
            f"{source}:" + replay.canonical_sha256({
                "appearanceRevisionId": base.get("revisionId"),
                **payload_extra}))
        labels = list(member.get("approximationLabels") or [])
        for label in extra_labels:
            if label not in labels:
                labels.append(label)
        member["approximationLabels"] = labels
        return member

    observation_pairs = []
    for row in history_rows:
        if not isinstance(row, dict):
            continue
        if str(row.get("date", ""))[:10] >= target_day_text:
            continue
        obs = _row_observations(row)
        status_text = str(row.get("status") or "played").casefold()
        if obs["counts"]["minutes"] is not None \
                and obs["counts"]["minutes"] > 0 \
                and status_text in {"played", "game", "final", "active"}:
            observation_pairs.append((row, obs))
    quarter_members = []
    for row, obs in [item for item in observation_pairs
                     if item[1]["quarter"] is not None][-8:]:
        quarter_members.append(_evidence_source_member(
            "quarterEvidence", row,
            {"quarterSha256": replay.canonical_sha256(
                row.get("quarter")), "playerId": str(player_id),
             "gameId": str(game_id)},
            role="quarter_evidence",
            extra_labels=["QUARTER_EVIDENCE_TIED_TO_APPEARANCE_REVISION"]))
    closing_members = []
    closing_model_artifact_cutoffs = []
    for row, obs in [item for item in observation_pairs
                     if item[1]["closing"] is not None][-12:]:
        closing_obj = row.get("closing") if isinstance(
            row.get("closing"), dict) else {}
        closing_meta = {}
        for key in ("modelVersion", "artifactVersion", "modelCutoff",
                    "fitCutoff", "fitInformationCutoff", "availableFrom",
                    "source", "revisionId"):
            if closing_obj.get(key) not in (None, ""):
                closing_meta[key] = closing_obj.get(key)
        if closing_obj.get("fitCutoff") not in (None, ""):
            closing_model_artifact_cutoffs.append(closing_obj.get("fitCutoff"))
        if closing_obj.get("fitInformationCutoff") not in (None, ""):
            closing_model_artifact_cutoffs.append(
                closing_obj.get("fitInformationCutoff"))
        member = _evidence_source_member(
            "closingEvidence", row,
            {"closingSha256": replay.canonical_sha256(closing_obj),
             "closingMetadata": closing_meta,
             "playerId": str(player_id), "gameId": str(game_id)},
            role="closing_evidence",
            extra_labels=["CLOSING_EVIDENCE_TIED_TO_APPEARANCE_REVISION"])
        if closing_obj.get("availableFrom") not in (None, ""):
            try:
                closing_avail = replay.canonical_timestamp(
                    closing_obj.get("availableFrom"), label="closing availableFrom")
                existing = member.get("availableAt")
                if existing in (None, "") or replay.parse_timestamp(
                        closing_avail) > replay.parse_timestamp(existing):
                    member["availableAt"] = closing_avail
                    member["knownFrom"] = closing_avail
            except Exception:
                pass
        if closing_meta:
            member["closingMetadata"] = closing_meta
        closing_members.append(member)
    if quarter_members:
        source_digest = replay.canonical_sha256(
            sorted(item["revisionId"] for item in quarter_members))
        entry = _aggregate_input_entries(
            "quarterEvidence", f"quarterEvidence:aggregate:{source_digest}",
            quarter_members, role="quarter_evidence",
            player_id=str(player_id), game_id=str(game_id),
            extra_labels=["QUARTER_EVIDENCE_ORIGIN_SLICE"],
            extra={"quarterCount": len(quarter_members),
                   "derivedFromSource": "appearances"})
        aggregate_entries.append(entry)
        sources["quarterEvidence"] = {
            "status": "used", "rowCount": len(quarter_members),
            "quarterCount": len(quarter_members),
            "componentCount": len(quarter_members),
            "componentRevisionIdsSha256": entry.get(
                "componentRevisionIdsSha256"),
            "derivedFromSource": "appearances",
            "revisionId": entry["revisionId"]}
    else:
        sources["quarterEvidence"] = {
            "status": "empty_or_unavailable_no_quarter_history",
            "explicitFallback": True, "rowCount": 0, "quarterCount": 0,
            "derivedFromSource": "appearances"}
    if closing_members:
        source_digest = replay.canonical_sha256(
            sorted(item["revisionId"] for item in closing_members))
        closing_extra = {"closingCount": len(closing_members),
                         "derivedFromSource": "appearances"}
        if closing_model_artifact_cutoffs:
            closing_extra["closingModelArtifactCutoff"] = max(
                closing_model_artifact_cutoffs,
                key=lambda value: replay.parse_timestamp(value)
                if not replay._is_date_only_cutoff(value) else 0)
        closing_entry_extra = dict(closing_extra)
        cutoff = closing_extra.get("closingModelArtifactCutoff")
        if cutoff not in (None, ""):
            closing_entry_extra["fitCutoff"] = cutoff
        entry = _aggregate_input_entries(
            "closingEvidence", f"closingEvidence:aggregate:{source_digest}",
            closing_members, role="closing_evidence",
            player_id=str(player_id), game_id=str(game_id),
            extra_labels=["CLOSING_EVIDENCE_ORIGIN_SLICE"],
            extra=closing_entry_extra)
        aggregate_entries.append(entry)
        sources["closingEvidence"] = {
            "status": "used", "rowCount": len(closing_members),
            "closingCount": len(closing_members),
            "componentCount": len(closing_members),
            "componentRevisionIdsSha256": entry.get(
                "componentRevisionIdsSha256"),
            "derivedFromSource": "appearances",
            "revisionId": entry["revisionId"]}
        if closing_extra.get("closingModelArtifactCutoff") not in (None, ""):
            sources["closingEvidence"]["closingModelArtifactCutoff"] = (
                closing_extra["closingModelArtifactCutoff"])
    else:
        sources["closingEvidence"] = {
            "status": "empty_or_unavailable_no_closing_history",
            "explicitFallback": True, "rowCount": 0, "closingCount": 0,
            "derivedFromSource": "appearances"}
    # 1. Player appearance history rows.
    appearance_members = [_appearance_history_member(row) for row in history_rows]
    if appearance_members:
        source_digest = replay.canonical_sha256(
            sorted(item["revisionId"] for item in appearance_members))
        entry = _aggregate_input_entries(
            "appearances", f"appearances:aggregate:{source_digest}",
            appearance_members, role="player_history",
            player_id=str(player_id), extra_labels=["APPEARANCE_HISTORY_ORIGIN_SLICE"])
        aggregate_entries.append(entry)
        sources["appearances"] = {
            "status": "used",
            "rowCount": len(appearance_members),
            "componentCount": len(appearance_members),
            "componentRevisionIdsSha256": entry.get(
                "componentRevisionIdsSha256"),
            "revisionId": entry["revisionId"]}
        if eligible_history_count is not None:
            sources["appearances"]["eligibleRowCount"] = int(
                eligible_history_count)
    else:
        proof = {
            "origin": origin_iso,
            "targetDate": target_day_text,
            "lookupUpperBound": target_day_text,
            "sourceTable": "appearances",
            "observedRowCount": 0,
            "eligiblePlayedRowCount": int(eligible_history_count or 0),
            "verified": True,
        }
        sources["appearances"] = {
            "status": "empty_no_history_rows",
            "rowCount": 0,
            "eligibleRowCount": int(eligible_history_count or 0),
            "explicitFallback": True,
            "emptyHistoryProof": proof,
            "emptyHistoryVerified": True}
    # 2. Team-game context rows actually relevant to this target team/opponent.
    relevant_teams = {str(item) for item in (
        (team_ctx or {}).get("originTeam"), opponent_id) if item is not None}
    team_rows = [row for row in (evidence.get("teamRows") or ())
                 if str(row.get("team")) in relevant_teams]
    team_members = [_team_history_member(row) for row in team_rows]
    if team_members:
        source_digest = replay.canonical_sha256(
            sorted(item["revisionId"] for item in team_members))
        entry = _aggregate_input_entries(
            "teamGames", f"teamGames:aggregate:{source_digest}", team_members,
            role="team_game_context",
            game_id=str(game_id) if game_id is not None else None)
        aggregate_entries.append(entry)
        sources["teamGames"] = {
            "status": "used", "rowCount": len(team_members),
            "componentCount": len(team_members),
            "componentRevisionIdsSha256": entry.get(
                "componentRevisionIdsSha256"),
            "contextCount": len(team_members),
            "revisionId": entry["revisionId"]}
    else:
        raw_status = ((evidence.get("sources") or {}).get("teamGames") or {})
        raw_status = raw_status.get("status") if isinstance(raw_status, dict) else raw_status
        sources["teamGames"] = {
            "status": raw_status or "empty_or_unavailable",
            "explicitFallback": True, "rowCount": 0, "contextCount": 0}
    # 3. Role events known for this player at origin.
    events = list((evidence.get("roleEvents") or {}).get(str(player_id)) or ())
    event_members = [_role_event_member(event) for event in events
                     if isinstance(event, dict)]
    if event_members:
        source_digest = replay.canonical_sha256(
            sorted(item["revisionId"] for item in event_members))
        entry = _aggregate_input_entries(
            "roleEvents", f"roleEvents:aggregate:{source_digest}", event_members,
            role="player_role_events", player_id=str(player_id))
        aggregate_entries.append(entry)
        sources["roleEvents"] = {
            "status": "used", "eventCount": len(event_members),
            "rowCount": len(event_members),
            "componentCount": len(event_members),
            "componentRevisionIdsSha256": entry.get(
                "componentRevisionIdsSha256"),
            "revisionId": entry["revisionId"]}
    else:
        sources["roleEvents"] = {
            "status": "no_events_known_at_origin",
            "explicitFallback": True, "eventCount": 0, "rowCount": 0,
            "manualEventsMissingKnownFrom": (
                (evidence.get("sources", {}).get("roleEvents", {})
                 .get("manualEventsMissingKnownFrom", 0)))}
    # 4. Injury report matching the target game/player at origin.
    injury = (evidence.get("injuries") or {}).get((str(game_id), str(player_id)))
    injury_provenance = evidence.get("injuryProvenance") or {}
    if isinstance(injury, dict):
        entry = _injury_input_entry(evidence, game_id, player_id, injury)
        aggregate_entries.append(entry)
        injury_detail = entry.get("injuryEvidence") or {}
        durable = _injury_entry_is_durable_strict(injury, injury_provenance)
        sources["injuries"] = {
            "status": ("used" if durable
                       else "used_diagnostic_legacy_only"),
            "reportedStatus": entry.get("reportedStatus"),
            "revisionId": entry.get("revisionId"),
            "availableAt": entry.get("availableAt"),
            "evidenceQuality": entry.get("evidenceQuality"),
            "authoritative": bool(entry.get("authoritative")),
            "diagnosticOnly": bool(entry.get("diagnosticOnly")),
            "strictPointInTime": bool(entry.get("strictPointInTime")),
            "mode": injury_detail.get("mode"),
            "editionId": injury_detail.get("editionId"),
            "clearingEditionId": injury_detail.get("clearingEditionId"),
            "priorEditionId": injury_detail.get("priorEditionId"),
            "publishedAt": injury_detail.get("publishedAt"),
            "observedAt": injury_detail.get("observedAt"),
            "selectedAvailability": injury_detail.get("selectedAvailability"),
            "source": injury_detail.get("source"),
            "contentSha256": injury_detail.get("contentSha256"),
            "ambiguous": bool(injury_detail.get("ambiguous")),
            "cleared": bool(injury_detail.get("cleared")),
            "legacy": bool(injury_detail.get("legacy")),
            "edition": (injury_detail.get("editionId")
                        or injury.get("edition")
                        or injury.get("reportEdition")),
        }
    else:
        strict = bool(injury_provenance.get("strictPointInTime"))
        archive_status = injury_provenance.get("status")
        absent_status = (
            "unavailable_no_report"
            if archive_status in (None, "", "available", "ok", "observed")
            else str(archive_status))
        sources["injuries"] = {
            "status": absent_status,
            "explicitFallback": True,
            "strictPointInTime": strict,
            "authoritative": bool(
                strict and injury_provenance.get("authoritative")),
            "diagnosticOnly": not strict,
            "policyVersion": injury_provenance.get("policyVersion"),
            "mode": (injury_provenance.get("mode")
                     or injury_provenance.get("policy")),
            "rowsKnown": injury_provenance.get("rowsKnown", 0),
            "note": injury_provenance.get("note"),
            "archiveStatus": archive_status,
            "edition": injury_provenance.get("edition"),
            "knownFrom": (injury_provenance.get("knownFrom")
                          or injury_provenance.get("availableAt")),
        }
    # 5. Origin roster snapshot identity used for universe/membership.
    identity_entry, identity_meta = _identity_roster_input_entry(
        evidence, player_id=player_id)
    if identity_entry is not None:
        aggregate_entries.append(identity_entry)
        identity_meta = {
            **identity_meta,
            "revisionId": identity_entry.get("revisionId"),
            "rosterPeopleSha256": identity_entry.get("rosterPeopleSha256"),
            "componentRevisionIdsSha256": replay.canonical_sha256(
                [identity_entry.get("revisionId")]),
        }
    else:
        identity_meta = {**identity_meta, "explicitFallback": True}
    sources["identityRoster"] = identity_meta
    # 6. Schedule input used for target tipoff/home-away.
    schedule_entry, schedule_meta = _schedule_input_entry(
        evidence, team_ctx or {}, game_id)
    if schedule_entry is not None:
        aggregate_entries.append(schedule_entry)
        schedule_meta = {**schedule_meta,
                         "revisionId": schedule_entry.get("revisionId")}
    else:
        schedule_meta = {**schedule_meta, "explicitFallback": True}
    sources["schedule"] = schedule_meta
    # 7. League scoring snapshot/config.
    scoring_entry, scoring_meta = _scoring_input_entry(evidence)
    if scoring_entry is not None:
        aggregate_entries.append(scoring_entry)
        scoring_meta = {**scoring_meta,
                        "revisionId": scoring_entry.get("revisionId"),
                        "scoringVersion": scoring_entry.get("scoringVersion")}
    else:
        scoring_meta = {**scoring_meta, "explicitFallback": True}
    sources["scoring"] = scoring_meta
    # 8. HMM prefix fit artifact.
    hmm_entry, hmm_meta = _hmm_input_entry(hmm_fit, hmm_params, hmm_info)
    if hmm_entry is not None:
        aggregate_entries.append(hmm_entry)
        hmm_meta = {**hmm_meta,
                    "revisionId": hmm_entry.get("revisionId"),
                    "fitInformationCutoff": hmm_entry.get("fitInformationCutoff"),
                    "fitCutoff": hmm_entry.get("fitCutoff"),
                    "fitMode": hmm_entry.get("fitMode")}
    else:
        hmm_meta = {**hmm_meta, "explicitFallback": True}
    sources["hmm"] = hmm_meta
    # 9. Optional advanced/opportunity feature tables when requested.
    if include_optional:
        optional_entries, optional_sources = _optional_block_entries(advanced_detail)
        aggregate_entries.extend(optional_entries)
        by_optional_source = {entry.get("source"): entry
                              for entry in optional_entries}
        for source_name, record in optional_sources.items():
            entry = by_optional_source.get(source_name)
            if isinstance(record, dict):
                if entry is not None:
                    record = {**record,
                              "revisionId": entry.get("revisionId"),
                              "componentRevisionIdsSha256":
                                  replay.canonical_sha256(
                                      [entry.get("revisionId")])}
                else:
                    record = {**record, "explicitFallback": True}
            optional_sources[source_name] = record
        sources.update(optional_sources)
    else:
        sources["advancedStats"] = {"status": "disabled_not_requested",
                                    "explicitFallback": True}
        sources["opportunityFeatures"] = {"status": "disabled_not_requested",
                                          "explicitFallback": True}
    inputs = [entry for entry in aggregate_entries if entry is not None]
    available_entries = [entry for entry in inputs
                         if entry.get("availableAt") not in (None, "")]
    max_entry = (max(available_entries, key=lambda entry: replay.parse_timestamp(
        entry["availableAt"])) if available_entries else None)
    max_availability = max_entry.get("availableAt") if max_entry else None
    worst_quality = _worst_quality(inputs) if inputs else "unknown"
    missing_sources = [entry["source"] for entry in inputs
                       if entry.get("availableAt") in (None, "")]
    non_authoritative_sources = [entry["source"] for entry in inputs
                                 if not entry.get("authoritative")]
    labels = []
    for entry in inputs:
        for label in entry.get("approximationLabels") or ():
            if label not in labels:
                labels.append(label)
    any_date_only = any(bool(entry.get("dateOnly")) for entry in inputs)
    # Derive feature source obligations/selected paths from the feature row.
    derivation_case = {
        "features": features,
        "missingness": missingness,
        "missingnessFlags": missingness_flags,
        "caseUniverse": case_universe,
        "coverage": coverage,
    }
    if scoring_version not in (None, ""):
        derivation_case["scoringVersion"] = scoring_version
    derived = (derive_case_source_requirements(derivation_case)
               if features is not None
               else {"status": "not_evaluated_missing_features",
                     "issues": [], "requiredInputSources": [],
                     "requiredSourceMap": {}, "fallbackProofMap": {}})
    derivations = feature_source_derivations
    if derivations is None:
        if features is not None:
            derivations = derive_feature_source_derivations(
                case=derivation_case, features=features,
                missingness=missingness,
                missingness_flags=missingness_flags,
                case_universe=case_universe, coverage=coverage)
        else:
            derivations = {}
    required_clean = copy.deepcopy(derived.get("requiredSourceMap") or {})
    if not required_clean and features is None:
        # Legacy helper path without a feature row: derive map from the
        # supplied entries/required list so maps are still emitted separately.
        input_names = sorted({str(entry.get("source")) for entry in inputs})
        required_clean = {
            source: {"source": source, "required": True,
                     "requirement": "input_entry", "families": [],
                     "featureCount": 0, "requiredCount": 0,
                     "emptyProofAllowed": source == "appearances",
                     "selectedPaths": []}
            for source in input_names}
    maps = _build_source_maps(required_clean, inputs, sources)
    digest = _source_completeness_digest(maps, derivations)
    # Determine whether derived required entry/fallback obligations are met.
    completeness_ok = True
    input_sources = {str(entry.get("source")) for entry in inputs}
    for source, detail in required_clean.items():
        if detail.get("requirement") == "input_entry" and source not in input_sources:
            if source == "appearances" and detail.get("emptyProofAllowed"):
                rec = sources.get("appearances") or {}
                if not (isinstance(rec, dict) and rec.get(
                        "emptyHistoryProof")):
                    completeness_ok = False
            else:
                completeness_ok = False
        if source in (derived.get("fallbackProofMap") or {}):
            status_text = _source_status_text(sources, source)
            matched = False
            for spec in derived["fallbackProofMap"][source]:
                tokens = _FALLBACK_STATUS_TOKENS.get(
                    spec.get("family"), _NO_CONTEXT_STATUS_TOKENS)
                if status_text and _status_matches_tokens(status_text, tokens):
                    matched = True
                    break
            if not matched and source in input_sources \
                    and status_text and _status_indicates_used(status_text) \
                    and source not in OPTIONAL_INPUT_SOURCES:
                matched = True
            if not matched:
                completeness_ok = False
    authoritative = bool(
        inputs
        and available_entries
        and all(entry.get("availableAt") not in (None, "")
                and entry.get("authoritative")
                and not entry.get("diagnosticOnly") for entry in inputs)
        and max_availability is not None
        and completeness_ok
        and not derived.get("issues"))
    required_sources = list(maps.get("requiredInputSources") or [])
    if features is None:
        required_sources = sorted(input_sources)
    optional_missing = sorted(
        source for source in OPTIONAL_INPUT_SOURCES
        if source not in required_sources)
    return {
        "inputProvenanceVersion": INPUT_PROVENANCE_VERSION,
        "revisionContractVersion": REVISION_CONTRACT_VERSION,
        "sourceRequirementContractVersion": SOURCE_REQUIREMENT_CONTRACT_VERSION,
        "sourceDerivationVersion": SOURCE_DERIVATION_VERSION,
        "origin": origin_iso,
        "playerId": str(player_id) if player_id is not None else None,
        "gameId": str(game_id) if game_id is not None else None,
        "targetDate": target_day_text,
        "sources": sources,
        "inputs": inputs,
        "requiredInputSources": required_sources,
        "requiredSourceMap": maps["requiredSourceMap"],
        "usedSourceMap": maps["usedSourceMap"],
        "unavailableSourceMap": maps["unavailableSourceMap"],
        "requiredSourceMapSha256": maps["requiredSourceMapSha256"],
        "usedSourceMapSha256": maps["usedSourceMapSha256"],
        "unavailableSourceMapSha256": maps["unavailableSourceMapSha256"],
        "sourceCompletenessDigest": digest,
        "featureSourceDerivations": derivations,
        "featureSourceDerivationSha256": (
            derivations.get("derivationsSha256")
            if isinstance(derivations, dict) else replay.canonical_sha256({})),
        "optionalMissingSources": optional_missing,
        "maxInputAvailability": max_availability,
        "maxInputAvailabilitySource": max_entry.get("source") if max_entry else None,
        "maxInputAvailabilityEvidenceQuality": (
            max_entry.get("evidenceQuality") if max_entry else None),
        "worstInputEvidenceQuality": worst_quality,
        "missingTimestampSources": missing_sources,
        "nonAuthoritativeSources": non_authoritative_sources,
        "authoritative": authoritative,
        "diagnosticOnly": not authoritative,
        "cohortTag": ("diagnostic_date_level_approximation" if any_date_only
                      else ("diagnostic_non_authoritative"
                            if not authoritative and inputs else None)),
        "approximationLabels": labels,
        "revisionDigest": replay.canonical_sha256([
            (entry.get("source"), entry.get("revisionId"),
             entry.get("availableAt"), entry.get("evidenceQuality"))
            for entry in inputs]),
    }


def validate_case_input_provenance(prov, *, origin, require_authoritative=False,
                                   allow_diagnostic=True,
                                   raise_on_leakage=True,
                                   raise_on_non_authoritative=False,
                                   raise_on_inconsistency=False,
                                   expected_identity=None, player_id=None,
                                   game_id=None, target_date=None,
                                   require_identity=False, required_sources=None,
                                   case=None, allow_legacy=True):
    """Validate canonical case provenance independently of caller claims.

    Recomputes every input's normalized source/revision/availability/quality,
    nested aggregate component identity and maxima, overall maximum,
    missing/non-authoritative source lists, digest and authority flags from
    the recorded entries.  Caller-supplied aggregate flags, maxima and digests
    are compared with the canonical recomputation; inconsistencies, malformed
    or duplicate/conflicting entries, missing required sources, identity
    mismatches and future/equal-origin timestamps are rejected with explicit
    reasons.  Date-only and non-authoritative well-formed diagnostics remain
    available with explicit status; legacy/unsupported provenance is never
    authoritative.
    """
    recomputed = recompute_case_input_provenance(
        prov, origin=origin, expected_identity=expected_identity,
        player_id=player_id, game_id=game_id, target_date=target_date,
        require_identity=require_identity, required_sources=required_sources,
        case=case, allow_legacy=allow_legacy)
    origin_iso = recomputed["origin"]
    issues = list(recomputed["issues"])
    authority_issues = list(recomputed["authorityIssues"])
    contract_issues = []
    if case is not None:
        contract_issues = _case_feature_provenance_contract(
            case, recomputed["canonical"])
        if contract_issues:
            issues.extend(contract_issues)
    leakage_sources = [
        {"source": item.get("source"), "availableAt": item.get("availableAt"),
         "error": item.get("message", "")}
        for item in issues
        if item["code"] in ("input_cutoff_leakage",
                            "fit_artifact_cutoff_leakage")
    ]
    leakage = bool(leakage_sources)
    canonical = recomputed["canonical"]
    canonical_authoritative = bool(
        recomputed["canonicalInputsAuthoritative"]
        and not recomputed["issues"]
        and not authority_issues
        and not recomputed.get("identityMismatches")
        and not recomputed.get("missingRequiredSources")
        and not recomputed.get("legacy")
        and not contract_issues)
    # Re-evaluate the aggregate flag after case-contract checks.
    if canonical.get("authoritative") != canonical_authoritative:
        if isinstance(prov, dict) and "authoritative" in prov \
                and isinstance(prov.get("authoritative"), bool) \
                and prov.get("authoritative") != canonical_authoritative \
                and not any(item["code"] == "inconsistent_authoritative_flag"
                            for item in issues):
            issues.append(_issue(
                "inconsistent_authoritative_flag",
                f"authoritative={prov.get('authoritative')!r} disagrees with "
                f"final canonical recomputation "
                f"{canonical_authoritative!r}"))
        canonical["authoritative"] = canonical_authoritative
        canonical["diagnosticOnly"] = not canonical_authoritative
    all_issues = list(issues) + list(authority_issues)
    codes = sorted({item["code"] for item in all_issues})
    hard_codes = sorted({
        item["code"] for item in all_issues
        if not item.get("completenessOnly")})
    completeness_only_issues = [
        item for item in all_issues if item.get("completenessOnly")]
    invalid_codes = {
        "malformed_provenance", "malformed_input_entry",
        "missing_inputs_list", "malformed_inputs_list", "invalid_origin",
        "invalid_provenance_origin", "malformed_sources_map",
        "malformed_source_status", "malformed_required_input_sources",
        "missing_source_identity", "missing_revision_identity",
        "malformed_aggregate_components", "malformed_authoritative_flag",
        "malformed_max_input_availability", "duplicate_input_source",
        "duplicate_input_revision", "conflicting_input_entry",
        "conflicting_input_revision", "duplicate_component_entry",
        "conflicting_component_entry", "empty_input_provenance",
        "origin_identity_mismatch", "input_identity_mismatch",
        "revision_digest_mismatch", "max_input_availability_mismatch",
        "max_input_availability_source_mismatch",
        "max_input_availability_quality_mismatch",
        "worst_input_quality_mismatch", "missing_timestamp_sources_mismatch",
        "non_authoritative_sources_mismatch", "approximation_labels_mismatch",
        "inconsistent_authoritative_flag", "inconsistent_diagnostic_only_flag",
        "inconsistent_cohort_tag", "inconsistent_input_authoritative_flag",
        "inconsistent_input_diagnostic_flag",
        "inconsistent_input_date_only_flag",
        "inconsistent_input_evidence_quality", "inconsistent_input_available_at",
        "inconsistent_input_known_from", "inconsistent_revision_contract_version",
        "source_map_missing_entry", "source_map_missing_status",
        "source_status_conflict", "inconsistent_source_map",
        "missing_required_input_source", "aggregate_component_metadata_mismatch",
        "aggregate_available_at_mismatch",
        "inconsistent_aggregate_evidence_quality",
        "inconsistent_aggregate_date_only_flag",
        "inconsistent_aggregate_authoritative_flag",
        "optional_input_missingness_conflict",
        "optional_input_silently_observed", "input_cutoff_leakage",
        "fit_artifact_cutoff_leakage", "legacy_input_provenance_rejected",
        "missing_max_input_availability", "missing_revision_digest",
        "missing_authoritative_flag", "missing_input_identity",
        "malformed_feature_vector", "malformed_feature_vector_length",
        "malformed_missingness_vector", "malformed_missingness_vector_length",
        "feature_missingness_vector_mismatch", "malformed_feature_value",
        "feature_column_order_mismatch", "feature_columns_sha256_mismatch",
        "feature_row_digest_mismatch", "source_count_mismatch",
        "missing_source_member_count", "source_member_digest_mismatch",
        "missing_source_member_hash_identity",
        "source_completeness_digest_mismatch",
        "source_derivation_digest_mismatch",
        "required_input_sources_incomplete", "required_source_map_incomplete",
        "unknown_source_derivation_path",
        "fallback_input_missingness_conflict",
        "scoring_revision_mismatch",
    }
    invalid = bool(leakage or any(code in invalid_codes
                                   for code in hard_codes)
                   or not canonical.get("inputs"))
    if leakage:
        status = "rejected_input_leakage"
    elif not canonical.get("inputs"):
        status = "no_input_provenance_recorded" if not codes else (
            "rejected_malformed_provenance")
    elif any(code in ("malformed_provenance", "malformed_input_entry",
                      "missing_inputs_list", "malformed_inputs_list",
                      "invalid_origin", "invalid_provenance_origin",
                      "malformed_sources_map", "malformed_source_status",
                      "malformed_required_input_sources",
                      "missing_source_identity", "missing_revision_identity",
                      "malformed_aggregate_components",
                      "malformed_authoritative_flag",
                      "malformed_max_input_availability",
                      "malformed_feature_vector",
                      "malformed_feature_vector_length",
                      "malformed_missingness_vector",
                      "malformed_missingness_vector_length",
                      "malformed_feature_value") for code in hard_codes):
        status = "rejected_malformed_provenance"
    elif any(code in invalid_codes for code in hard_codes) or invalid:
        status = "rejected_inconsistent_provenance"
    elif canonical_authoritative:
        status = "authoritative_eligible"
    elif recomputed.get("legacy"):
        status = "diagnostic_legacy_provenance"
    elif completeness_only_issues:
        status = "diagnostic_incomplete_sources"
    else:
        status = "diagnostic_non_authoritative"
    authoritative = bool(canonical_authoritative and not invalid)
    if invalid:
        eligible = False
    elif authoritative:
        eligible = True
    else:
        eligible = bool(allow_diagnostic)
        if recomputed.get("legacy") and not allow_legacy:
            eligible = False
    authoritative_eligible = bool(authoritative and eligible)
    if require_authoritative and not authoritative:
        eligible = False
        authoritative_eligible = False
        if status == "diagnostic_non_authoritative":
            status = "rejected_non_authoritative"
        elif status == "diagnostic_legacy_provenance":
            status = "rejected_non_authoritative"
        elif status == "diagnostic_incomplete_sources":
            status = "rejected_incomplete_sources"
    missing_sources = canonical.get("missingTimestampSources") or []
    max_availability = canonical.get("maxInputAvailability")
    max_strict = False
    if max_availability not in (None, "") and origin_iso is not None:
        try:
            replay.validate_information_cutoff(
                max_availability, origin=origin_iso,
                label="maxInputAvailability", context="case input")
            max_strict = True
        except ValueError:
            max_strict = False
    result = {
        "checked": True,
        "origin": origin_iso,
        "validationRule": (
            "canonical recomputation from recorded input entries: normalize "
            "source/revision/availability/quality, reject duplicates/conflicts, "
            "validate replay_origin.validate_information_cutoff strictly before "
            "origin on every input availability, fit artifact cutoff, component "
            "and computed maxInputAvailability, compare supplied aggregates and "
            "digests"),
        "inputCutoffValid": not leakage,
        "leakage": leakage,
        "leakageSources": leakage_sources,
        "missingTimestampSources": sorted(set(missing_sources)),
        "maxInputAvailability": max_availability,
        "maxInputAvailabilitySource": canonical.get("maxInputAvailabilitySource"),
        "maxInputAvailabilityEvidenceQuality": canonical.get(
            "maxInputAvailabilityEvidenceQuality"),
        "worstInputEvidenceQuality": canonical.get("worstInputEvidenceQuality"),
        "maxInputAvailabilityStrictlyBeforeOrigin": max_strict,
        "authoritative": authoritative,
        "canonicalInputsAuthoritative": bool(
            recomputed["canonicalInputsAuthoritative"]),
        "diagnosticOnly": not authoritative,
        "eligible": bool(eligible),
        "authoritativeEligible": authoritative_eligible,
        "status": status,
        "requireAuthoritative": bool(require_authoritative),
        "allowDiagnostic": bool(allow_diagnostic),
        "canonical": canonical,
        "recomputed": recomputed["recomputed"],
        "issues": all_issues,
        "rejectionReasons": codes,
        "inconsistencyReasons": codes,
        "identityMismatches": recomputed.get("identityMismatches") or [],
        "requiredInputSources": canonical.get("requiredInputSources") or [],
        "missingRequiredSources": recomputed.get("missingRequiredSources") or [],
        "requiredSourceMap": canonical.get("requiredSourceMap") or {},
        "usedSourceMap": canonical.get("usedSourceMap") or {},
        "unavailableSourceMap": canonical.get("unavailableSourceMap") or {},
        "requiredSourceMapSha256": canonical.get("requiredSourceMapSha256"),
        "usedSourceMapSha256": canonical.get("usedSourceMapSha256"),
        "unavailableSourceMapSha256": canonical.get(
            "unavailableSourceMapSha256"),
        "sourceCompletenessDigest": canonical.get("sourceCompletenessDigest"),
        "featureSourceDerivations": canonical.get(
            "featureSourceDerivations"),
        "featureSourceDerivationSha256": canonical.get(
            "featureSourceDerivationSha256"),
        "selectedPathsByFamily": canonical.get("selectedPathsByFamily") or {},
        "sourceRequirementContractVersion": canonical.get(
            "sourceRequirementContractVersion"),
        "sourceCompletenessStatus": canonical.get("sourceCompletenessStatus"),
        "missingFallbackProofSources": recomputed.get(
            "missingFallbackProofSources") or [],
        "featureRowDigest": recomputed.get("featureRowDigest"),
        "revisionDigest": canonical.get("revisionDigest"),
        "legacy": bool(recomputed.get("legacy")),
        "legacyReasons": list(recomputed.get("legacyReasons") or []),
        "legacyRead": bool(recomputed.get("legacy")),
        "allowLegacy": bool(allow_legacy),
    }
    if leakage and raise_on_leakage:
        parts = []
        for item in leakage_sources[:3]:
            if item.get("source") not in (
                    "maxInputAvailability",) and "fitInformationCutoff" not in str(
                    item.get("source") or ""):
                parts.append(
                    f"input availability {item.get('availableAt')} is not "
                    f"strictly before origin {origin_iso}: {item.get('error')}")
            else:
                parts.append(str(item.get("error")))
        raise ValueError(
            f"case input cutoff leakage for origin {origin_iso}: "
            + "; ".join(parts))
    if require_authoritative and not authoritative and raise_on_non_authoritative:
        raise ValueError(
            f"case input provenance is not authoritative for origin {origin_iso}: "
            f"status={status} reasons={','.join(codes)}")
    if raise_on_inconsistency and invalid:
        raise ValueError(
            f"case input provenance inconsistent for origin {origin_iso}: "
            f"status={status} reasons={','.join(codes)}")
    return result


def make_case_input_provenance(entries, *, origin, player_id=None, game_id=None,
                               target_date=None, sources=None,
                               required_sources=None, features=None,
                               missingness=None, missingness_flags=None,
                               case_universe=None, coverage=None,
                               scoring_version=None,
                               feature_source_derivations=None):
    """Build a case inputProvenance block from explicit source entries.

    Consumer/test helper that applies the same canonical normalization,
    aggregate max-availability, worst-quality, required-source contract and
    diagnostic tagging rules as the revision-aware feature builder.  When
    ``features`` are supplied the required/used/unavailable source maps and
    selected derivations follow the same versioned C01 source contract as the
    production builder.
    """
    origin_iso = replay.canonical_origin(origin)
    normalized = []
    for index, entry in enumerate(entries or ()):
        if not isinstance(entry, dict):
            raise ValueError(f"input entry {index} must be a mapping")
        issues = []
        canonical_entry = _canonicalize_input_entry(
            entry, context=f"inputProvenance[{entry.get('source', index)}]",
            issues=issues)
        if canonical_entry is None or issues:
            details = "; ".join(item["message"] for item in issues[:3])
            raise ValueError(
                f"invalid input entry {index}: {details or 'malformed'}")
        normalized.append(canonical_entry)
    available_entries = [entry for entry in normalized
                         if entry.get("availableAt") not in (None, "")]
    max_entry = None
    for entry in available_entries:
        if max_entry is None or replay.parse_timestamp(
                entry["availableAt"]) > replay.parse_timestamp(
                    max_entry["availableAt"]):
            max_entry = entry
    max_availability = max_entry.get("availableAt") if max_entry else None
    worst_quality = _worst_quality(normalized) if normalized else "unknown"
    missing_sources = [entry["source"] for entry in normalized
                       if entry.get("availableAt") in (None, "")]
    non_authoritative_sources = [entry["source"] for entry in normalized
                                 if not entry.get("authoritative")]
    labels = []
    for entry in normalized:
        for label in entry.get("approximationLabels") or ():
            if label not in labels:
                labels.append(label)
    any_date_only = any(bool(entry.get("dateOnly")) for entry in normalized)
    authoritative = bool(
        normalized and available_entries
        and all(entry.get("availableAt") not in (None, "")
                and entry.get("authoritative")
                and not entry.get("diagnosticOnly")
                and not entry.get("dateOnly") for entry in normalized)
        and max_availability is not None)
    source_map = dict(sources or {})
    for entry in normalized:
        source_map.setdefault(entry["source"], {
            "status": "used", "revisionId": entry["revisionId"],
            "availableAt": entry.get("availableAt"),
            "evidenceQuality": entry.get("evidenceQuality"),
            "authoritative": bool(entry.get("authoritative")),
        })
    required_list = list(required_sources) if required_sources is not None else []
    for entry in normalized:
        if entry["source"] not in required_list:
            required_list.append(entry["source"])
    if features is not None:
        derivation_case = {
            "features": features, "missingness": missingness,
            "missingnessFlags": missingness_flags,
            "caseUniverse": case_universe, "coverage": coverage,
        }
        if scoring_version not in (None, ""):
            derivation_case["scoringVersion"] = scoring_version
        derived = derive_case_source_requirements(derivation_case)
        derivations = feature_source_derivations
        if derivations is None:
            derivations = derive_feature_source_derivations(
                case=derivation_case, features=features,
                missingness=missingness,
                missingness_flags=missingness_flags,
                case_universe=case_universe, coverage=coverage)
        required_clean = copy.deepcopy(derived.get("requiredSourceMap") or {})
        maps = _build_source_maps(required_clean, normalized, source_map)
        required_list = list(derived.get("requiredInputSources") or [])
        input_sources = {entry["source"] for entry in normalized}
        completeness_ok = True
        for source_name, detail in required_clean.items():
            if detail.get("requirement") == "input_entry" \
                    and source_name not in input_sources:
                if source_name == "appearances" \
                        and detail.get("emptyProofAllowed"):
                    rec = source_map.get("appearances") or {}
                    if not (isinstance(rec, dict) and rec.get(
                            "emptyHistoryProof")):
                        completeness_ok = False
                else:
                    completeness_ok = False
            if source_name in (derived.get("fallbackProofMap") or {}):
                status_text = _source_status_text(source_map, source_name)
                matched = False
                for spec in derived["fallbackProofMap"][source_name]:
                    tokens = _FALLBACK_STATUS_TOKENS.get(
                        spec.get("family"), _NO_CONTEXT_STATUS_TOKENS)
                    if status_text and _status_matches_tokens(status_text, tokens):
                        matched = True
                        break
                if not matched and source_name in input_sources \
                        and status_text and _status_indicates_used(status_text) \
                        and source_name not in OPTIONAL_INPUT_SOURCES:
                    matched = True
                if not matched:
                    completeness_ok = False
        if not completeness_ok:
            authoritative = False
        digest = _source_completeness_digest(maps, derivations)
    else:
        derivations = {}
        maps = _build_source_maps(
            {source: {"source": source, "required": True,
                      "requirement": "input_entry", "families": [],
                      "featureCount": 0, "requiredCount": 0,
                      "emptyProofAllowed": source == "appearances",
                      "selectedPaths": []}
             for source in required_list},
            normalized, source_map)
        if required_sources is not None:
            # Preserve explicit required source declarations even if no entry
            # exists yet (validator reports the missing entry).
            for source_name in required_list:
                maps["requiredSourceMap"].setdefault(source_name, {
                    "source": source_name, "required": True,
                    "requirement": "input_entry", "families": [],
                    "featureCount": 0, "requiredCount": 0,
                    "emptyProofAllowed": source_name == "appearances",
                    "selectedPaths": []})
            maps["requiredSourceMapSha256"] = replay.canonical_sha256(
                maps["requiredSourceMap"])
            maps["requiredInputSources"] = sorted(maps["requiredSourceMap"])
        digest = _source_completeness_digest(maps, derivations)
    optional_missing = sorted(
        source for source in OPTIONAL_INPUT_SOURCES
        if source not in required_list)
    return {
        "inputProvenanceVersion": INPUT_PROVENANCE_VERSION,
        "revisionContractVersion": REVISION_CONTRACT_VERSION,
        "sourceRequirementContractVersion": SOURCE_REQUIREMENT_CONTRACT_VERSION,
        "sourceDerivationVersion": SOURCE_DERIVATION_VERSION,
        "origin": origin_iso,
        "playerId": str(player_id) if player_id is not None else None,
        "gameId": str(game_id) if game_id is not None else None,
        "targetDate": str(target_date)[:10] if target_date else None,
        "sources": source_map,
        "inputs": normalized,
        "requiredInputSources": required_list,
        "requiredSourceMap": maps["requiredSourceMap"],
        "usedSourceMap": maps["usedSourceMap"],
        "unavailableSourceMap": maps["unavailableSourceMap"],
        "requiredSourceMapSha256": maps["requiredSourceMapSha256"],
        "usedSourceMapSha256": maps["usedSourceMapSha256"],
        "unavailableSourceMapSha256": maps["unavailableSourceMapSha256"],
        "sourceCompletenessDigest": digest,
        "featureSourceDerivations": derivations,
        "featureSourceDerivationSha256": (
            derivations.get("derivationsSha256")
            if isinstance(derivations, dict) and derivations
            else replay.canonical_sha256({})),
        "optionalMissingSources": optional_missing,
        "maxInputAvailability": max_availability,
        "maxInputAvailabilitySource": max_entry.get("source") if max_entry else None,
        "maxInputAvailabilityEvidenceQuality": (
            max_entry.get("evidenceQuality") if max_entry else None),
        "worstInputEvidenceQuality": worst_quality,
        "missingTimestampSources": missing_sources,
        "nonAuthoritativeSources": non_authoritative_sources,
        "authoritative": authoritative,
        "diagnosticOnly": not authoritative,
        "cohortTag": ("diagnostic_date_level_approximation" if any_date_only
                      else ("diagnostic_non_authoritative"
                            if not authoritative and normalized else None)),
        "approximationLabels": labels,
        "revisionDigest": replay.canonical_sha256([
            (entry.get("source"), entry.get("revisionId"),
             entry.get("availableAt"), entry.get("evidenceQuality"))
            for entry in normalized]),
    }


def write_fixture_dataset_dir(path, package, league_key="fixture_primary"):
    """Build and write a current-schema fixture dataset directory.

    Used by tests and downstream fixture consumers so checked-in historical
    fixture datasets never need to be trusted after a feature-schema version
    bump.  The package is validated before building.
    """
    from pathlib import Path
    from . import ml_replay as mr
    validate_fixture_package(package)
    dataset = build_fixture_dataset(package, league_key)
    league = package["leagues"][league_key]
    dates = sorted({str(day)[:10] for day in package["targetDates"]})
    manifest = mr.build_split_manifest(
        dataset["cases"], dataset["outcomes"],
        splits={"fixture_validation": {"start": dates[0], "end": dates[-1]}},
        folds=[], scoring_weights=league["weights"],
        scoring_version=league["scoringVersion"],
        league=league["leagueId"], season=str(package.get("season", "2027")),
        include_outcome_ids=False, fixture=dataset["metadata"])
    return write_feature_dataset(
        Path(path), dataset["cases"], dataset["outcomes"], manifest=manifest)
