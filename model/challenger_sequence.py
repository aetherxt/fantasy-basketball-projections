"""Part II.8: shared sequence minutes benchmark (inventory, model, diagnostic).

This module owns the bounded retrospective minutes benchmark for Part II.8 of
the prospective-2027 batch.  It contains three things:

1. **Inventory** (``inventory`` / ``write_inventory``): dated league-wide
   player-game coverage, verified-vs-legacy observation times, per-player
   history depth, DNP handling, held-out player feasibility and the compute /
   memory needed for rolling-origin fits, read from the shared read-only
   databases and Task 2 dataset manifests.
2. **Compact global autoregressive minutes model** (``fit_sequence_model`` /
   ``predict_quantiles`` / ``sample_minutes_draws``): a DeepAR-inspired panel
   model.  Each player-game is a one-step-ahead forecast conditioned on that
   player's previous played minutes sequence (lags, EWMAs, trend), DNP /
   absence / return run, team schedule/rest and teammate availability context
   computed from date-cutoff appearance rows, plus the origin-known 283-feature
   dataset covariates and explicit missingness indicators.  The head is a
   bounded quantile function over ``[0.5, 58]`` minutes fit by
   HistGradientBoosting quantile regressors.  Zero-history (debut) and thin
   history rows fall back to a pooled prior through a fixed mixture rule.
3. **Bounded retrospective diagnostic** (``run_diagnostic``): rolling-origin
   fits on the earlier Task 2 blocks, forecasts of the later diagnostic blocks
   with a held-out player slice, paired minutes evaluation through the shared
   envelope/runner formulas, and a bounded coherent-simulator FPTS subset with
   a contract-shaped retrospective diagnostic store.

Everything here is retrospective / diagnostic only (``activationAllowed`` is
false, no candidate can enter the dashboard or serving defaults) and all
already-inspected Task 2 blocks are labelled development (fit) or diagnostic
(forecast).

Usage (from the project root, with the shared interpreter)::

    PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 model/.venv/bin/python \
        -m model.challenger_sequence inventory
    PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 model/.venv/bin/python \
        -m model.challenger_sequence diagnose
"""

from __future__ import annotations

import argparse
import bisect
import gc
import gzip
import hashlib
import json
import math
import os
import pickle
import sqlite3
import sys
import time
from collections import Counter, defaultdict
from datetime import date, datetime, timedelta, timezone
from pathlib import Path

import numpy as np

from . import prospective_contract as pc
from . import prospective_eval as pe

ROOT = Path(__file__).resolve().parents[1]
TASK2_DB = ROOT / "data/eval/20261229/dec16-29/working/coverage.sqlite3"
MAIN_DB = ROOT / "data/player-projections.sqlite3"
CAPTURE_DB = ROOT / "data/eval/prospective-2027/working/coverage.sqlite3"
TASK2_ROOT = ROOT / "data/eval/20261230/online-role-updates"
TASK2_MANIFEST = TASK2_ROOT / "dataset/manifest.json"
TASK2_PRIORS_DIR = TASK2_ROOT / "priors"
TASK2_LABELS = (
    ROOT / "implementation/evaluation-run-20261230/online-role-updates/"
    "scorecard/case-labels.jsonl.gz")
TASK2_SOURCE_HASHES = (
    ROOT / "implementation/evaluation-run-20261230/online-role-updates/"
    "source-hashes.json")
TASK2_PREDICTIONS = TASK2_ROOT / "predictions/predictions-merged.npz"
II1_PRIOR_PATH = (
    ROOT / "implementation/prospective-2027/part-2-task-1/prior-artifact.json")
II1_PRIORS_DIR = (
    ROOT / "implementation/prospective-2027/part-2-task-1/priors")
II1_FOLD_ARTIFACTS = (
    ("dev_early", "dev_early.json"),
    ("dev_late", "dev_late.json"),
    ("final_validation", "final_validation.json"),
    ("diagnostic_repeat", "diagnostic_repeat.json"),
)
EVIDENCE_DIR = ROOT / "implementation/prospective-2027/part-2-task-8"
FIXTURE_DIR = ROOT / "model/fixtures/prospective-2027/sequence"

MODEL_VERSION = "challenger-sequence-minutes-0.1"
FEATURE_CONTRACT = "sequence-minutes-features-1"
INVENTORY_SCHEMA = "part2-task8-sequence-inventory-1"
SETTINGS_SCHEMA = "part2-task8-sequence-settings-1"
DIAGNOSTIC_SCHEMA = "part2-task8-sequence-diagnostic-1"
RUN_SCHEMA = "part2-task8-sequence-run-1"

DRAW_COUNT = 320
MINUTES_MIN = 0.5
MINUTES_MAX = 58.0
FALLBACK_K0 = 1.0
FALLBACK_MAX_PRIOR_GAMES = 5
HOLDOUT_MOD = 5
HOLDOUT_SEED = "seq-holdout-v1"
SUBSET_SEED = "part-2-task-8-fpts-subset-1"
BOOTSTRAP_SEED = pc.BOOTSTRAP_SEED
BOOTSTRAP_REPLICATES = pc.BOOTSTRAP_REPLICATES

# Quantile knots for the bounded distributional head (plus implicit 0/1).
QUANTILES = (0.02, 0.05, 0.10, 0.20, 0.30, 0.40, 0.50,
             0.60, 0.70, 0.80, 0.90, 0.95, 0.98)
HEAD_PARAMS = {
    "max_iter": 160,
    "learning_rate": 0.06,
    "max_leaf_nodes": 31,
    "min_samples_leaf": 20,
    "l2_regularization": 1.0,
    "early_stopping": False,
    "random_state": 20261231,
}

# Origin-known dataset covariates used by the model.  Injury-status columns
# (known_status_*/status_reported/status_override) are deliberately excluded:
# the Task 2 common configuration excludes injury status inputs, and archived
# injury editions have non-strict observation times.  No outcome column enters.
DATASET_COLUMNS = (
    "hist_minutes_mean_l3", "hist_minutes_std_l3",
    "hist_minutes_mean_l8", "hist_minutes_std_l8",
    "hist_minutes_mean_l20", "hist_minutes_std_l20",
    "hist_games_l3", "hist_games_l8", "hist_games_l20",
    "hist_starts_rate_l3", "hist_starts_rate_l8", "hist_starts_rate_l20",
    "ew_minutes_mean", "ew_minutes", "ew_games", "ew_starts_rate",
    "trend_minutes_l3_minus_l8", "trend_minutes_l8_minus_l20",
    "history_played_count", "history_played_count_log1p",
    "history_sparse_lt3", "history_sparse_lt8", "history_sparse_lt20",
    "history_zero", "history_last_played_days_gap",
    "history_team_changed_count",
    "current_team_games", "current_team_minutes_mean",
    "current_team_start_rate", "current_team_start_rate_last8",
    "recent_starts_rate_l3", "recent_starts_rate_l8",
    "recent_starts_rate_l20", "recent_start_known_games",
    "prior_team_minutes_mean", "has_prior_team_history",
    "team_spell_games", "team_spell_days", "team_changed_recent",
    "hmm_expected_minutes", "hmm_start_probability",
    "hmm_predictive_p10", "hmm_predictive_p50", "hmm_predictive_p90",
    "hmm_evidence_games",
    "rest_days_gap", "back_to_back", "forecast_lead_hours",
    "home_away", "home_away_known",
    "team_pace", "team_off_rating", "team_def_rating",
    "opponent_pace", "opponent_off_rating", "opponent_def_rating",
    "context_estimated_pace", "context_opponent_defensive_rating",
    "context_available",
    "quarter_q4_minutes_share_mean", "quarter_q4_minutes_mean",
    "quarter_ot_game_rate", "quarter_available",
    "closing_minutes_mean", "closing_usage_rate", "closing_available",
    "advanced_available", "opportunity_available",
    "origin_team_membership_verified", "target_team_known",
    "target_opponent_known", "target_scheduled_tipoff_known",
    "origin_schedule_matchup_confirmed",
)

# Date-cutoff sequence / context features computed from appearance rows.
SEQ_COLUMNS = (
    "seq_lag1", "seq_lag2", "seq_lag3", "seq_lag4", "seq_lag5", "seq_lag6",
    "seq_ewma_3g", "seq_ewma_10g", "seq_lag1_minus_ewma10",
    "seq_last3_range", "seq_last3_minus_prior5",
    "seq_n_prior", "seq_n_prior_log1p", "seq_days_since_last_played",
    "seq_team_games_before", "seq_team_games_l5", "seq_team_games_l10",
    "seq_missed_l5", "seq_missed_l10", "seq_missed_run", "seq_missed_frac_l10",
    "seq_return_flag", "seq_played_last_team_game",
    "seq_played_in_last3_team_games",
    "seq_team_rest_days", "seq_b2b", "seq_team_games_last7",
    "seq_team_games_last14", "seq_three_in_four",
    "seq_tm_high_count", "seq_tm_absent_high", "seq_tm_absent_high_min",
    "seq_tm_absent_high_frac", "seq_team_last_game_played_count",
)

MISSING_COLUMNS = (
    "miss_core_history", "miss_role_hmm", "miss_matchup", "miss_quarter",
    "miss_advanced", "miss_schedule", "miss_team_context",
)

FEATURE_NAMES = tuple(DATASET_COLUMNS) + tuple(SEQ_COLUMNS) + tuple(MISSING_COLUMNS)

RECENT_PARAMS = {
    # Task 2 development-tuned recent_workload settings (tuning-params.json).
    "minutesHalfLifeDays": 14, "minutesPriorGames": 1,
    "rateHalfLifeDays": 45, "ratePriorMinutes": 120,
    "conversionHalfLifeDays": 120, "conversionPriorAttempts": 50,
    "sigmaS0": 5, "sigmaS1": 10,
    "longRunHalfLifeDays": 365.0, "longRunMinutesPriorGames": 4.0,
    "longRunRatePriorMinutes": 120.0, "longRunConversionPriorAttempts": 50.0,
}

# Rolling-origin folds.  Fit targets must be known before the earliest forecast
# origin (target date <= origin_date - 1, the strict noon-UTC known-date bound).
FOLDS = (
    {
        "name": "fold1_dev_to_confirmation",
        "fitBlocks": ["development"],
        "fitTargetEnd": "2026-01-08",
        "forecastBlocks": ["confirmation"],
        "fitCutoff": "2026-01-09T12:00:00Z",
        "priorBlock": "confirmation",
    },
    {
        "name": "fold2_devconf_to_final",
        "fitBlocks": ["development", "confirmation"],
        "fitTargetEnd": "2026-04-13",
        "forecastBlocks": ["final_validation", "diagnostic_repeat"],
        "fitCutoff": "2026-10-14T12:00:00Z",
        "priorBlock": "final_validation",
    },
)

COHORT_FIELDS = (
    "debut", "earlyRookie", "trueRookie", "injuryReturn", "roleChange",
    "stableRole", "sustainedOpeningStart", "teammateAbsenceOpening",
    "oneGameSpike", "overtimeTrigger", "hotShootingTrigger",
)

ACCURACY_METRICS = (
    "minutesCrps", "minutesMedianMae", "minutesCoverage50",
    "minutesCoverage80", "minutesWidth50", "minutesWidth80",
    "meanPit", "pitCalibrationError", "lowerTailMiss5", "upperTailMiss5",
    "predictedMean", "observedMean", "predictedMedian", "observedMedian",
)
CONTRAST_METRICS = (
    "minutesCrps", "minutesMedianMae", "minutesCoverage50",
    "minutesCoverage80", "minutesWidth50", "minutesWidth80",
)


# ---------------------------------------------------------------------------
# Small helpers
# ---------------------------------------------------------------------------


def _utc_now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _date(value) -> date:
    if isinstance(value, date) and not isinstance(value, datetime):
        return value
    return date.fromisoformat(str(value)[:10])


def _sha256_file(path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _sha256_json(value) -> str:
    return hashlib.sha256(
        json.dumps(value, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _connect_readonly(path) -> sqlite3.Connection:
    connection = sqlite3.connect(f"file:{path}?mode=ro", uri=True)
    connection.execute("PRAGMA query_only=ON")
    return connection


def _decode_body(blob) -> dict:
    return json.loads(gzip.decompress(blob))


def _is_held_out(player_id) -> bool:
    token = hashlib.sha256(f"{HOLDOUT_SEED}|{player_id}".encode()).hexdigest()
    return int(token[:8], 16) % HOLDOUT_MOD == 0


def _fallback_weight(n_prior: int) -> float:
    if n_prior <= 0:
        return 1.0
    if n_prior <= FALLBACK_MAX_PRIOR_GAMES:
        return FALLBACK_K0 / (FALLBACK_K0 + float(n_prior))
    return 0.0


def _history_bucket(n_prior: int) -> str:
    if n_prior <= 0:
        return "0_debut"
    if n_prior <= 5:
        return "1_5_early"
    if n_prior <= 20:
        return "6_20"
    return "21_plus"


def _write_json(path, payload) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=1, sort_keys=False) + "\n",
                    encoding="utf-8")


def _load_priors() -> dict:
    priors = {}
    for name in ("development", "confirmation", "final_validation", "diagnostic"):
        path = TASK2_PRIORS_DIR / f"{name}.pkl"
        if path.exists():
            with open(path, "rb") as handle:
                priors[name] = pickle.load(handle)
    return priors


# ---------------------------------------------------------------------------
# Step 1: inventory
# ---------------------------------------------------------------------------


def _db_provenance(db_path) -> dict:
    """Read-only summary of coverage and verified-vs-legacy observation times."""
    db_path = Path(db_path)
    con = _connect_readonly(db_path)
    con.row_factory = sqlite3.Row
    out = {"path": str(db_path), "sha256": _sha256_file(db_path)}

    statuses = Counter()
    played_rows = 0
    played_zero_minutes = 0
    nonplayed_minutes = 0
    dates = set()
    games = set()
    players = set()
    for game, player, day, body in con.execute(
            "select game, player, date, body from appearances"):
        row = _decode_body(body)
        status = str(row.get("status"))
        minutes = float(row.get("min") or 0)
        statuses[status] += 1
        if status == "played" and minutes > 0:
            played_rows += 1
        else:
            if status == "played":
                played_zero_minutes += 1
            else:
                nonplayed_minutes += 1
        dates.add(str(row.get("date") or day)[:10])
        games.add(str(game))
        players.add(str(player))
    out["appearances"] = {
        "rows": sum(statuses.values()),
        "playedRows": played_rows,
        "playedRowsWithZeroMinutes": played_zero_minutes,
        "nonPlayedRows": sum(v for k, v in statuses.items()
                             if k != "played") + played_zero_minutes,
        "nonPlayedByStatus": {k: int(v) for k, v in sorted(statuses.items())
                              if k != "played"},
        "playedStatusRows": int(statuses.get("played", 0)),
        "nonPlayedRowsWithPositiveMinutes": nonplayed_minutes,
        "players": len(players),
        "games": len(games),
        "dates": len(dates),
        "firstDate": min(dates) if dates else None,
        "lastDate": max(dates) if dates else None,
        "seasons": dict(sorted(Counter(d[:4] for d in dates).items())),
    }

    team_rows = [tuple(r) for r in con.execute(
        "select game, team, body from team_games")]
    tg_dates = set()
    tg_games = set()
    tg_teams = set()
    for game, team, body in team_rows:
        row = _decode_body(body)
        tg_dates.add(str(row.get("date"))[:10])
        tg_games.add(str(game))
        tg_teams.add(str(team))
    out["teamGames"] = {
        "rows": len(team_rows),
        "games": len(tg_games),
        "teams": len(tg_teams),
        "firstDate": min(tg_dates) if tg_dates else None,
        "lastDate": max(tg_dates) if tg_dates else None,
        "allCompletedGamesHaveTwoTeams": len(team_rows) == 2 * len(tg_games),
    }

    fgc = con.execute(
        "select count(*) n, sum(verified_final) vf, min(date) mn, max(date) mx, "
        "min(final_known_from) fkf, max(final_known_from) fkf2, "
        "min(final_observed_at) fo, max(final_observed_at) fo2 "
        "from final_game_coverage").fetchone()
    finalized = con.execute(
        "select count(*) n, min(date) mn, max(date) mx, "
        "min(final_known_from) kf, max(final_known_from) kf2, "
        "min(final_observed_at) fo, max(final_observed_at) fo2 "
        "from final_game_coverage where verified_final=1").fetchone()
    scheduled = con.execute(
        "select count(*) n, min(date) mn, max(date) mx "
        "from final_game_coverage where verified_final=0").fetchone()
    out["finalGameCoverage"] = {
        "rows": int(fgc["n"]),
        "finalizedVerifiedFinal": int(finalized["n"] or 0),
        "scheduledUnfinalized": int(scheduled["n"] or 0),
        "finalizedDateRange": [finalized["mn"], finalized["mx"]],
        "finalizedFinalKnownFromRange": [finalized["kf"], finalized["kf2"]],
        "finalizedObservedAtRange": [finalized["fo"], finalized["fo2"]],
        "scheduledDateRange": [scheduled["mn"], scheduled["mx"]],
    }

    rev = con.execute(
        "select case when known_from is null or known_from='' then 'legacy_blank' "
        "else 'nonblank' end k, count(*) n, min(date) mn, max(date) mx, "
        "min(known_from) kf, max(known_from) kf2 from appearance_revisions "
        "group by 1").fetchall()
    rev_out = {}
    for row in rev:
        rev_out[row["k"]] = {
            "rows": int(row["n"]), "dateRange": [row["mn"], row["mx"]],
            "knownFromRange": [row["kf"], row["kf2"]],
        }
    known_from_values = [
        {"knownFrom": r["known_from"] if "known_from" in r.keys() else None,
         "rows": int(r["n"]), "dateRange": [r["mn"], r["mx"]]}
        for r in con.execute(
            "select known_from, count(*) n, min(date) mn, max(date) mx "
            "from appearance_revisions where known_from!='' and known_from "
            "is not null group by 1 order by 1")]
    # sqlite Row keys for the aliased expression above
    known_from_values = [
        {"knownFrom": r[0], "rows": int(r[1]), "dateRange": [r[2], r[3]]}
        for r in con.execute(
            "select known_from, count(*) n, min(date) mn, max(date) mx "
            "from appearance_revisions where known_from!='' and known_from "
            "is not null group by 1 order by 1")]
    out["appearanceRevisions"] = {
        "rows": int(con.execute(
            "select count(*) from appearance_revisions").fetchone()[0]),
        "revisionsOnOrAfter2026_12_16Semantics": (
            "counts revision rows whose game date is >= 2026-12-16; 0 because "
            "all revision rows cover game dates 2025-10-21..2026-12-15"),
        "legacyBlankKnownFrom": rev_out.get("legacy_blank", {"rows": 0}),
        "nonblankKnownFrom": rev_out.get("nonblank", {"rows": 0}),
        "nonblankKnownFromValues": known_from_values,
        "revisionsOnOrAfter2026_12_16": int(con.execute(
            "select count(*) from appearance_revisions where date >= "
            "'2026-12-16'").fetchone()[0]),
    }
    app_known = [
        {"knownFrom": r[0] if r[0] not in (None, "") else "BLANK",
         "rows": int(r[1]), "dateRange": [r[2], r[3]]}
        for r in con.execute(
            "select known_from, count(*) n, min(date) mn, max(date) mx "
            "from appearances group by 1 order by 2 desc")]
    out["appearanceCurrentKnownFrom"] = app_known
    out["teamGameCoverage"] = [
        {"firstKnownFrom": r[0] if r[0] not in (None, "") else "BLANK",
         "rows": int(r[1])}
        for r in con.execute(
            "select case when first_known_from is null or first_known_from='' "
            "then 'BLANK' else substr(first_known_from,1,10) end k, count(*) n "
            "from team_game_coverage group by 1 order by 2 desc")]
    out["injuryReportEditions"] = [
        {"observedAt": r[0], "observedAtSource": r[1], "rows": int(r[2]),
         "publishedAtRange": [r[3], r[4]], "reportDateRange": [r[5], r[6]]}
        for r in con.execute(
            "select observed_at, observed_at_source, count(*) n, "
            "min(published_at), max(published_at), min(report_date), "
            "max(report_date) from injury_report_editions group by 1, 2")]
    out["injuryReportEditionObservations"] = int(con.execute(
        "select count(*) from injury_report_edition_observations").fetchone()[0])
    out["sourceRevisionMeta"] = [
        {"kind": r[0], "rows": int(r[1]), "legacyBlank": int(r[2] or 0),
         "knownFromRange": [r[3], r[4]]}
        for r in con.execute(
            "select kind, count(*), sum(legacy_blank), min(known_from), "
            "max(known_from) from source_revision_meta group by 1")]
    con.close()
    return out


def _labels_inventory(labels_path) -> dict:
    """Block, cohort and fold counts from the shared Task 2 case labels."""
    blocks: dict[str, dict] = {}
    heldout = {"players": set(), "caseLabelPlayers": set(),
               "cases": 0, "authoritativeCases": 0,
               "authoritativeOutcomes": set(), "eligibleDebutCases": 0,
               "authoritativeDebutCases": 0, "authoritativeDebutOutcomes": set(),
               "caseWeightSum": 0.0, "authoritativeWeightSum": 0.0,
               "diagnosticCases": 0, "diagnosticAuthoritativeCases": 0,
               "diagnosticAuthoritativeOutcomes": set(),
               "diagnosticEligibleDebutCases": 0,
               "diagnosticAuthoritativeDebutCases": 0,
               "diagnosticAuthoritativeDebutOutcomes": set()}
    diagnostic_forecast_blocks = set(FOLDS[1]["forecastBlocks"]) | set(
        FOLDS[0]["forecastBlocks"])
    all_case_label_players: set = set()
    folds = {
        f["name"]: {
            "fitBlocks": f["fitBlocks"], "fitTargetEnd": f["fitTargetEnd"],
            "forecastBlocks": f["forecastBlocks"], "fitCutoff": f["fitCutoff"],
            "fitRowsBeforeHoldout": 0, "fitOutcomesBeforeHoldout": set(),
            "fitRows": 0, "fitOutcomes": set(),
            "heldOutFitRowsExcluded": 0,
            "forecastCases": 0, "forecastOutcomes": set(),
            "forecastAuthoritativeCases": 0,
            "forecastAuthoritativeOutcomes": set(),
            "forecastDebutEligibleCases": 0,
            "forecastDebutAuthoritativeCases": 0,
            "forecastDebutAuthoritativeOutcomes": set(),
            "forecastHeldOutCases": 0,
            "forecastHeldOutAuthoritativeCases": 0,
        }
        for f in FOLDS
    }
    for line in gzip.open(labels_path, "rt", encoding="utf-8"):
        row = json.loads(line)
        block = str(row["block"])
        state = str(row.get("outcomeState"))
        player = str(row.get("playerId"))
        target = str(row.get("targetDate"))
        case_id = str(row.get("caseId"))
        weight = float(row.get("caseWeight") or 0.0)
        entry = blocks.setdefault(block, {
            "cases": 0, "outcomes": set(), "players": set(), "games": set(),
            "targetDates": [], "outcomeStates": Counter(),
            "outcomeCategories": Counter(), "leads": Counter(),
            "authoritativeCases": 0, "authoritativeOutcomes": set(),
            "debutEligibleCases": 0, "debutAuthoritativeCases": 0,
            "debutAuthoritativeOutcomes": set(),
            "earlyRookieEligibleCases": 0,
            "earlyRookieAuthoritativeCases": 0,
            "trueRookieEligibleCases": 0,
            "trueRookieAuthoritativeCases": 0,
            "priorVerifiedAppearances": Counter(),
            "caseWeightSum": 0.0,
            "heldOutCases": 0, "heldOutAuthoritativeCases": 0,
        })
        entry["cases"] += 1
        entry["outcomes"].add(str(row.get("outcomeId")))
        entry["players"].add(player)
        entry["games"].add(str(row.get("gameId")))
        entry["targetDates"].append(target)
        entry["outcomeStates"][state] += 1
        entry["outcomeCategories"][str(row.get("outcomeCategory"))] += 1
        entry["leads"][int(row.get("leadOffsetDays") or 0)] += 1
        entry["caseWeightSum"] += weight
        all_case_label_players.add(player)
        is_held = _is_held_out(player)
        if is_held:
            entry["heldOutCases"] += 1
            heldout["players"].add(player)
            if block in diagnostic_forecast_blocks:
                heldout["diagnosticCases"] += 1
        if state == "authoritative_played":
            entry["authoritativeCases"] += 1
            entry["authoritativeOutcomes"].add(str(row.get("outcomeId")))
            prior = row.get("priorVerifiedAppearances")
            entry["priorVerifiedAppearances"][
                "0" if prior == 0 else ("1-5" if prior is not None and prior <= 5
                                        else ("6-20" if prior is not None and prior <= 20
                                              else "21+"))] += 1
            if is_held:
                entry["heldOutAuthoritativeCases"] += 1
                heldout["authoritativeCases"] += 1
                heldout["authoritativeOutcomes"].add(str(row.get("outcomeId")))
                heldout["authoritativeWeightSum"] += weight
                if block in diagnostic_forecast_blocks:
                    heldout["diagnosticAuthoritativeCases"] += 1
                    heldout["diagnosticAuthoritativeOutcomes"].add(
                        str(row.get("outcomeId")))
            if row.get("debut"):
                entry["debutAuthoritativeCases"] += 1
                entry["debutAuthoritativeOutcomes"].add(str(row.get("outcomeId")))
                if is_held:
                    heldout["authoritativeDebutCases"] += 1
                    heldout["authoritativeDebutOutcomes"].add(
                        str(row.get("outcomeId")))
                    if block in diagnostic_forecast_blocks:
                        heldout["diagnosticAuthoritativeDebutCases"] += 1
                        heldout["diagnosticAuthoritativeDebutOutcomes"].add(
                            str(row.get("outcomeId")))
        if row.get("debut"):
            entry["debutEligibleCases"] += 1
            if is_held:
                heldout["eligibleDebutCases"] += 1
                if block in diagnostic_forecast_blocks:
                    heldout["diagnosticEligibleDebutCases"] += 1
        if row.get("earlyRookie"):
            entry["earlyRookieEligibleCases"] += 1
            if state == "authoritative_played":
                entry["earlyRookieAuthoritativeCases"] += 1
        if row.get("trueRookie"):
            entry["trueRookieEligibleCases"] += 1
            if state == "authoritative_played":
                entry["trueRookieAuthoritativeCases"] += 1
        if is_held:
            heldout["cases"] += 1
            heldout["caseWeightSum"] += weight
        for fold in FOLDS:
            if state == "authoritative_played" and block in fold["fitBlocks"] \
                    and target <= fold["fitTargetEnd"]:
                info = folds[fold["name"]]
                info["fitRowsBeforeHoldout"] += 1
                info["fitOutcomesBeforeHoldout"].add(str(row.get("outcomeId")))
                if is_held:
                    info["heldOutFitRowsExcluded"] += 1
                else:
                    info["fitRows"] += 1
                    info["fitOutcomes"].add(str(row.get("outcomeId")))
            if block in fold["forecastBlocks"]:
                info = folds[fold["name"]]
                info["forecastCases"] += 1
                info["forecastOutcomes"].add(str(row.get("outcomeId")))
                if is_held:
                    info["forecastHeldOutCases"] += 1
                if row.get("debut"):
                    info["forecastDebutEligibleCases"] += 1
                if state == "authoritative_played":
                    info["forecastAuthoritativeCases"] += 1
                    info["forecastAuthoritativeOutcomes"].add(
                        str(row.get("outcomeId")))
                    if is_held:
                        info["forecastHeldOutAuthoritativeCases"] += 1
                    if row.get("debut"):
                        info["forecastDebutAuthoritativeCases"] += 1
                        info["forecastDebutAuthoritativeOutcomes"].add(
                            str(row.get("outcomeId")))
    block_out = {}
    for block, e in blocks.items():
        block_out[block] = {
            "cases": e["cases"],
            "outcomes": len(e["outcomes"]),
            "players": len(e["players"]),
            "games": len(e["games"]),
            "targetDateRange": [min(e["targetDates"]), max(e["targetDates"])],
            "outcomeStates": dict(e["outcomeStates"]),
            "outcomeCategories": dict(e["outcomeCategories"]),
            "leads": {str(k): int(v) for k, v in sorted(e["leads"].items())},
            "authoritativePlayedCases": e["authoritativeCases"],
            "authoritativePlayedOutcomes": len(e["authoritativeOutcomes"]),
            "debutEligibleCases": e["debutEligibleCases"],
            "debutAuthoritativeCases": e["debutAuthoritativeCases"],
            "debutAuthoritativeOutcomes": len(e["debutAuthoritativeOutcomes"]),
            "earlyRookieEligibleCases": e["earlyRookieEligibleCases"],
            "earlyRookieAuthoritativeCases": e["earlyRookieAuthoritativeCases"],
            "trueRookieEligibleCases": e["trueRookieEligibleCases"],
            "trueRookieAuthoritativeCases": e["trueRookieAuthoritativeCases"],
            "priorAppearancesOnAuthoritative": dict(
                sorted(e["priorVerifiedAppearances"].items())),
            "caseWeightSum": round(float(e["caseWeightSum"]), 4),
            "heldOutCases": e["heldOutCases"],
            "heldOutAuthoritativeCases": e["heldOutAuthoritativeCases"],
        }
    fold_out = {}
    for name, info in folds.items():
        fold_out[name] = {
            "fitBlocks": info["fitBlocks"],
            "fitTargetEnd": info["fitTargetEnd"],
            "forecastBlocks": info["forecastBlocks"],
            "fitCutoff": info["fitCutoff"],
            "fitRowsBeforeHoldout": info["fitRowsBeforeHoldout"],
            "fitOutcomesBeforeHoldout": len(
                info["fitOutcomesBeforeHoldout"]),
            "fitRows": info["fitRows"],
            "fitOutcomes": len(info["fitOutcomes"]),
            "heldOutFitRowsExcluded": info["heldOutFitRowsExcluded"],
            "forecastCases": info["forecastCases"],
            "forecastOutcomes": len(info["forecastOutcomes"]),
            "forecastAuthoritativeCases":
                info["forecastAuthoritativeCases"],
            "forecastAuthoritativeOutcomes": len(
                info["forecastAuthoritativeOutcomes"]),
            "forecastDebutEligibleCases":
                info["forecastDebutEligibleCases"],
            "forecastDebutAuthoritativeCases":
                info["forecastDebutAuthoritativeCases"],
            "forecastDebutAuthoritativeOutcomes": len(
                info["forecastDebutAuthoritativeOutcomes"]),
            "forecastHeldOutCases": info["forecastHeldOutCases"],
            "forecastHeldOutAuthoritativeCases":
                info["forecastHeldOutAuthoritativeCases"],
        }
    heldout["authoritativeOutcomes"] = len(heldout["authoritativeOutcomes"])
    heldout["authoritativeDebutOutcomes"] = len(
        heldout["authoritativeDebutOutcomes"])
    heldout["players"] = len(heldout["players"])
    heldout["eligiblePlayers"] = len(all_case_label_players)
    # The set itself is not serializable; keep only the count.
    heldout.pop("caseLabelPlayers", None)
    heldout["diagnosticAuthoritativeOutcomes"] = len(
        heldout["diagnosticAuthoritativeOutcomes"])
    heldout["diagnosticAuthoritativeDebutOutcomes"] = len(
        heldout["diagnosticAuthoritativeDebutOutcomes"])
    heldout["diagnosticSlice"] = {
        "cases": heldout.pop("diagnosticCases"),
        "authoritativeCases": heldout.pop("diagnosticAuthoritativeCases"),
        "authoritativeOutcomes": heldout.pop(
            "diagnosticAuthoritativeOutcomes"),
        "eligibleDebutCases": heldout.pop("diagnosticEligibleDebutCases"),
        "authoritativeDebutCases": heldout.pop(
            "diagnosticAuthoritativeDebutCases"),
        "authoritativeDebutOutcomes": heldout.pop(
            "diagnosticAuthoritativeDebutOutcomes"),
    }
    return {"blocks": block_out, "rollingOriginFolds": fold_out,
            "heldOutPlayerSlice": heldout}


def _player_depth(seq) -> dict:
    counts = sorted(len(v) for v in seq.played.values())
    all_players = sorted(seq.players.keys())
    played_players = [p for p in all_players if seq.played.get(p)]
    buckets = Counter()
    for n in counts:
        buckets["0" if n == 0 else ("1" if n == 1 else (
            "2-5" if n <= 5 else ("6-20" if n <= 20 else (
                "21-44" if n <= 44 else "45+"))))] += 1
    arr = np.asarray(counts, dtype=float)
    team_game_counts = sorted(
        len(seq.team_schedule.get(team, [])) for team in seq.team_schedule)
    return {
        "playersWithAnyAppearanceRow": len(all_players),
        "playersWithPlayedAppearance": len(played_players),
        "playedAppearancesPerPlayer": {
            "min": int(arr.min()), "p10": float(np.percentile(arr, 10)),
            "p25": float(np.percentile(arr, 25)),
            "median": float(np.median(arr)),
            "p75": float(np.percentile(arr, 75)),
            "p90": float(np.percentile(arr, 90)),
            "max": int(arr.max()), "mean": float(arr.mean()),
        },
        "depthBuckets": {k: int(buckets[k]) for k in
                         ("0", "1", "2-5", "6-20", "21-44", "45+")},
        "playersWithAtLeast": {
            "1": int((arr >= 1).sum()), "5": int((arr >= 5).sum()),
            "10": int((arr >= 10).sum()), "20": int((arr >= 20).sum()),
            "45": int((arr >= 45).sum()),
        },
        "teams": len(seq.team_schedule),
        "teamGamesPerTeam": {
            "min": int(min(team_game_counts)),
            "median": float(np.median(team_game_counts)),
            "max": int(max(team_game_counts)),
        },
    }


def _feature_group_missingness(env, cases) -> dict:
    """Missingness rates of origin-known dataset feature groups by block."""
    columns = env.feature_columns
    index = {name: i for i, name in enumerate(columns)}
    groups = {
        "core_history": ["hist_minutes_mean_l3", "hist_minutes_mean_l8",
                         "hist_minutes_mean_l20", "ew_minutes_mean",
                         "history_played_count"],
        "role_context": ["hmm_expected_minutes", "hmm_start_probability",
                         "hmm_predictive_p50", "current_team_minutes_mean",
                         "recent_starts_rate_l8"],
        "game_state": ["rest_days_gap", "back_to_back", "forecast_lead_hours",
                       "home_away"],
        "matchup_quarter": ["team_pace", "opponent_pace",
                            "context_estimated_pace", "quarter_q4_minutes_mean",
                            "closing_minutes_mean"],
        "advanced_opportunity": ["adv_minutesPerGame", "adv_usgPct"],
    }
    rows = []
    for case in cases:
        fr = case.get("featureRow")
        if fr is None:
            fr = env.feature_rows.get(case["caseKey"])
        rows.append(-1 if fr is None else int(fr))
    rows = np.asarray(rows, dtype=np.int64)
    missingness = getattr(env, "missingness", None)
    out = {"cases": len(cases), "columns": {}, "groups": {}}
    for name, cols in groups.items():
        present = [index[c] for c in cols if c in index]
        if not present:
            continue
        out["groups"][name] = {
            "columns": [columns[i] for i in present],
        }
    blocks = defaultdict(list)
    for i, case in enumerate(cases):
        blocks[str(case.get("block"))].append(i)
    for block, indices in sorted(blocks.items()):
        idx = rows[np.asarray(indices, dtype=np.int64)]
        valid = idx >= 0
        block_stats = {"cases": len(indices)}
        for name, info in out["groups"].items():
            cols = [index[c] for c in info["columns"]]
            if missingness is not None:
                miss = missingness[idx[valid]][:, cols].astype(bool)
                rate = float(miss.mean())
                per_col = {columns[c]: round(float(miss[:, j].mean()), 4)
                           for j, c in enumerate(cols)}
            else:
                values = env.features[idx[valid]][:, cols]
                miss = ~np.isfinite(values)
                rate = float(miss.mean())
                per_col = {columns[c]: round(float(miss[:, j].mean()), 4)
                           for j, c in enumerate(cols)}
            block_stats[name] = {"meanMissingRate": round(rate, 4),
                                 "perColumn": per_col}
        out["groups"][name] = out["groups"][name]
        out.setdefault("byBlock", {})[block] = block_stats
    return out


def build_inventory(*, db_path=TASK2_DB, main_db=MAIN_DB, capture_db=CAPTURE_DB,
                    labels_path=TASK2_LABELS, manifest_path=TASK2_MANIFEST,
                    predictions_path=TASK2_PREDICTIONS) -> dict:
    """Assemble the Step 1 inventory from read-only DBs and shared artifacts."""
    db_path = Path(db_path)
    db_summary = _db_provenance(db_path)
    main_summary = _db_provenance(main_db) if Path(main_db).exists() else None
    capture_summary = (_db_provenance(capture_db)
                       if Path(capture_db).exists() else None)
    # The capture DB may be mid-refresh by Part I; only its observation-time
    # summary matters here, and a locked read is acceptable (read-only).
    seq = SequenceData(db_path)
    depth = _player_depth(seq)
    dataset_manifest = json.loads(Path(manifest_path).read_text("utf-8"))
    labels_info = _labels_inventory(labels_path)

    # Verify the date-cutoff history rule against the dataset features on a
    # deterministic sample of confirmation authoritative played cases.
    from . import prospective_eval as _pe
    env = _pe.load_retrospective_envelope(
        blocks=["confirmation"], lead_offsets=[1], limit=24,
        sample_seed="part-2-task-8-inventory", include_features=True,
        verify_sources=True)
    checked = 0
    mismatches = []
    for case in env.cases:
        if case.get("outcomeState") != "authoritative_played":
            continue
        features = env.features_for(case)
        played = seq.history_rows(case["playerId"], case["origin"])
        bounds = {"hist_minutes_mean_l3": 3, "hist_minutes_mean_l8": 8}
        for column, window in bounds.items():
            expected = features.get(column)
            given = [r["min"] for r in played[-window:]]
            observed = float(np.mean(given)) if given else None
            if expected is None and observed is None:
                continue
            if expected is None or observed is None or \
                    abs(float(expected) - observed) > 1e-4:
                mismatches.append({
                    "caseKey": case["caseKey"], "column": column,
                    "dataset": expected, "recomputed": observed})
        given_count = len(played)
        expected_count = features.get("history_played_count")
        if expected_count is not None and \
                abs(float(expected_count) - given_count) > 1e-6:
            mismatches.append({
                "caseKey": case["caseKey"], "column": "history_played_count",
                "dataset": expected_count, "recomputed": given_count})
        checked += 1
    missingness = _feature_group_missingness(env, env.cases)
    del env
    gc.collect()

    source_hashes = {}
    hash_targets = {
        "task2_source_db": db_path,
        "main_db": Path(main_db),
        "dataset_manifest": Path(manifest_path),
        "case_labels": Path(labels_path),
        "retained_predictions": Path(predictions_path),
    }
    for key, path in hash_targets.items():
        if Path(path).exists():
            source_hashes[key] = {"path": str(path),
                                  "sha256": _sha256_file(path)}
    recorded = {}
    if TASK2_SOURCE_HASHES.exists():
        payload = json.loads(TASK2_SOURCE_HASHES.read_text("utf-8"))
        recorded = {key: value.get("sha256")
                    for key, value in (payload.get("files") or {}).items()
                    if isinstance(value, dict)}
    for key in ("dataset_cases", "dataset_outcomes", "dataset_features",
                "scorecard_case_labels"):
        path = {
            "dataset_cases": TASK2_ROOT / "dataset/cases.jsonl.gz",
            "dataset_outcomes": TASK2_ROOT / "dataset/outcomes.jsonl.gz",
            "dataset_features": TASK2_ROOT / "dataset/features.npz",
            "scorecard_case_labels": Path(labels_path),
        }[key]
        if path.exists():
            actual = _sha256_file(path)
            source_hashes[key] = {
                "path": str(path), "sha256": actual,
                "matchesRecordedSourceHash": (
                    recorded.get(key) == actual if recorded.get(key) else None)}
    source_hashes["prospective_working_capture"] = {
        "path": str(capture_db),
        "sha256": source_hashes.get("prospective_working_capture", {}).get(
            "sha256") or (_sha256_file(capture_db)
                          if Path(capture_db).exists() else None),
    }
    if capture_summary is not None:
        source_hashes["prospective_working_capture"]["sha256"] = \
            capture_summary["sha256"]

    blocks = labels_info["blocks"]
    folds = labels_info["rollingOriginFolds"]
    scored_blocks = ["confirmation", "final_validation", "diagnostic_repeat"]
    diagnostic_cases = sum(blocks[b]["cases"] for b in scored_blocks)
    diagnostic_auth = sum(blocks[b]["authoritativePlayedCases"]
                          for b in scored_blocks)
    fit_rows = sum(folds[f["name"]]["fitRows"] for f in FOLDS)

    observation = {
        "appearanceBodies": (
            "Every current appearances row carries the snapshot import "
            "known_from (Task 2 source snapshot 2026-12-29T07:01:34Z; main DB "
            "snapshot 2026-12-30T14:16:22Z)."),
        "pre2026_12_16": (
            "Appearance bodies dated before 2026-12-16 resolve through 42,546 "
            "legacy blank known_from revision bodies: available by date cutoff "
            "but not a verified original ingestion vintage. The 70,010 "
            "nonblank revision bodies are migration/refresh writes at "
            "2026-12-16T11:25:07Z / 12:30:02Z, not original ingestion times."),
        "post2026_12_16": (
            "All 112,556 appearance-revision rows cover game dates "
            "2025-10-21..2026-12-15; there are 0 revision rows for game dates "
            "on or after 2026-12-16. Rows dated 2026-12-16..2026-12-28 in the "
            "Task 2 source snapshot therefore have no revision history; their "
            "only recorded observation time is the 2026-12-29T07:01:34Z "
            "archive import. The main DB re-imported through 2026-12-29 at "
            "2026-12-30T14:16:22Z. Live observed times exist only in the "
            "prospective-2027 working capture: 44,931 appearance rows are the "
            "2026-12-28T10:29:11Z archive-import batch and 40 rows are live "
            "refresh observations (18 at 11:29:31Z + 22 at 12:49:29Z; "
            "44,931+18+22 = 44,971 working-capture rows), plus injury report "
            "refresh observations."),
        "finals": (
            "All finalized games have final_known_from/final_observed_at equal "
            "to the archive import cutoff (1,711 games in the Task 2 source "
            "snapshot); final coverage carries no original observation time."),
        "injuryEditions": (
            "Archived injury editions carry the original published_at but "
            "were observed at the archive import cutoff (1,257 editions in "
            "the Task 2 source snapshot plus 1 live refresh observation). "
            "Strict origin-verified injury evidence therefore does not exist "
            "before the import; the model does not use injury-status inputs."),
        "legalBasis": (
            "Date-cutoff availability (strict noon-UTC known-date bound): an "
            "appearance dated d is known at a noon-UTC origin O iff d <= O-1 "
            "(games finish before 12:00 UTC the next day). This is the same "
            "basis as the Task 2 point-in-time dataset; verified above against "
            "hist_minutes_mean_l3/l8 and history_played_count."),
        "verifiedOriginalVintageCoverage": {
            "appearanceRowsWithVerifiedOriginalKnownFrom": 0,
            "appearanceRowsOnOrAfter2026_12_16": (
                "no revisions; observed at import cutoff only"),
            "liveObservedAppearanceRowsInWorkingCapture": 40,
            "liveObservedAppearanceRowsBreakdown": (
                "18 at 2026-12-28T11:29:31Z + 22 at 2026-12-28T12:49:29Z; the "
                "other 44,931 working-capture rows are the 10:29:11Z "
                "archive-import batch"),
            "liveObservedInjuryEditionsInTask2Snapshot": 1,
            "finalizedGamesWithOriginalObservationTime": 0,
        },
    }

    players = depth["playersWithAnyAppearanceRow"]
    return {
        "schemaVersion": INVENTORY_SCHEMA,
        "generatedAtUtc": _utc_now(),
        "task": "Part II.8 shared sequence minutes benchmark",
        "scope": "retrospective/diagnostic only; activationAllowed=false",
        "sources": {
            "task2SourceDb": db_summary,
            "mainDb": main_summary,
            "prospectiveWorkingCapture": capture_summary,
            "dataset": {
                "path": str(TASK2_ROOT / "dataset"),
                "datasetVersion": dataset_manifest.get("datasetVersion"),
                "featureVersion": dataset_manifest.get("featureVersion"),
                "featureColumns": len(dataset_manifest.get("featureColumns")
                                      or []),
                "cases": 135225,
                "outcomes": 45075,
                "blockScoredCases": sum(blocks[b]["cases"] for b in blocks),
                "blockScoredOutcomes": sum(blocks[b]["outcomes"]
                                           for b in blocks),
                "note": (
                    "135,225 cases / 45,075 outcomes cover warm-up plus the "
                    "four Task 2 blocks; the 116,325 case-label rows are the "
                    "scored block universe (development is fit/tuning only)."),
            },
            "sourceHashes": source_hashes,
        },
        "observationTimes": observation,
        "coverageByBlock": blocks,
        "dataCutoff": {
            "task2SourceDbLastDate": db_summary["appearances"]["lastDate"],
            "mainDbLastDate": (main_summary or {}).get(
                "appearances", {}).get("lastDate"),
            "datasetRequestedEnd": "2026-12-28",
            "scoredTargetDateRange": [
                min(blocks[b]["targetDateRange"][0] for b in blocks),
                max(blocks[b]["targetDateRange"][1] for b in blocks)],
            "warmUpOutcomesNotScored": 45075 - sum(
                blocks[b]["outcomes"] for b in blocks),
        },
        "perPlayerDepth": depth,
        "dnpHandling": {
            "playedRows": db_summary["appearances"]["playedRows"],
            "playedRowsWithZeroMinutes": db_summary["appearances"][
                "playedRowsWithZeroMinutes"],
            "nonPlayedRows": db_summary["appearances"]["nonPlayedRows"],
            "nonPlayedByStatus": db_summary["appearances"]["nonPlayedByStatus"],
            "historyRule": (
                "Played rows only (status=played and minutes>0). DNP/dnd/"
                "inactive/nwt rows are excluded from the minutes sequence, "
                "lags, EWMAs and training targets; absence is encoded only "
                "through missed-team-game / return-run / rest features."),
            "targetRule": (
                "Accuracy labels are authoritative_played outcomes only "
                "(actualMinutes present and >0). verified_dnp and "
                "provisional_played labels carry no actuals and are excluded "
                "from accuracy, never zero-filled. Forecasts are issued for "
                "all eligible cases so coverage is counted over the full "
                "cohort; DNP outcomes count only in coverage."),
        },
        "historyRuleVerification": {
            "rule": (
                "played appearances with date <= origin_date - 1 day "
                "(strict noon-UTC known-date bound)"),
            "checkedCases": checked,
            "mismatchCount": len(mismatches),
            "mismatches": mismatches[:10],
            "columnsChecked": ["hist_minutes_mean_l3", "hist_minutes_mean_l8",
                               "history_played_count"],
        },
        "missingness": missingness,
        "heldOutPlayerFeasibility": {
            "rule": (
                f"sha256('{HOLDOUT_SEED}|<playerId>')[:8] % {HOLDOUT_MOD} == 0 "
                "(~20% of players, deterministic)"),
            "holdoutRuleAppliedTo": (
                "the 669 case-label players in the 116,325 scored-block cases"),
            "eligiblePlayers": labels_info["heldOutPlayerSlice"][
                "eligiblePlayers"],
            "heldOutPlayers": labels_info["heldOutPlayerSlice"]["players"],
            "holdoutShare": round(
                labels_info["heldOutPlayerSlice"]["players"]
                / max(1, labels_info["heldOutPlayerSlice"]["eligiblePlayers"]),
                4),
            "slice": labels_info["heldOutPlayerSlice"],
            "scoredBlockSlice": {
                key: labels_info["heldOutPlayerSlice"][key]
                for key in ("cases", "authoritativeCases",
                            "authoritativeOutcomes", "eligibleDebutCases",
                            "authoritativeDebutCases",
                            "authoritativeDebutOutcomes")},
            "diagnosticSlice": labels_info["heldOutPlayerSlice"][
                "diagnosticSlice"],
            "feasible": True,
            "note": (
                "Held-out players are excluded from every fold's fit rows; "
                "their own as-of histories remain available as model inputs, "
                "and zero-history held-out players exercise the pooled-prior "
                "fallback. All held-out cases remain in the forecast cohort. "
                "The scoredBlockSlice covers all four Task 2 blocks including "
                "development; the diagnosticSlice covers confirmation + "
                "final_validation + diagnostic_repeat and matches the "
                "report's held-out control (7,476 authoritative cases / 2,492 "
                "outcomes; 142 of 669 case-label players = 21.2%)."),
        },
        "rollingOriginFolds": folds,
        "computeAndMemory": {
            "budget": {
                "fitRowsMax": 60000,
                "computeMinutesMax": 25,
                "peakRssMbMax": 2500,
            },
            "fitRows": {
                fold["name"]: folds[fold["name"]]["fitRows"] for fold in FOLDS},
            "fitRowsTotal": fit_rows,
            "forecastCases": diagnostic_cases,
            "forecastAuthoritativePlayedCases": diagnostic_auth,
            "expected": {
                "fitRowsWithinBudget": fit_rows <= 60000,
                "model": (
                    "13 HistGradientBoosting quantile regressors per fold on "
                    "~30k x 114 float32 features"),
                "fitSeconds": "tens of seconds per fold",
                "predictSeconds": "seconds for 87,153 cases",
                "peakRssMb": "~1.0-1.8 GB streamed by phase",
                "coherentFptsSubset": (
                    "1,200 authoritative cases x 320 draws through the shared "
                    "simulator (~25s per arm)"),
            },
            "measuredRun": "diagnostic-run.json",
        },
        "feasibility": {
            "sufficientLegalInput": True,
            "blocker": None,
            "evidenceNeededForFit": [],
            "basis": "date-cutoff origin-known histories (Task 2 point-in-time basis)",
            "limits": [
                "No verified original ingestion vintage for pre-2026-12-16 "
                "appearance bodies or for archived injury editions; only "
                "date-cutoff availability is auditable.",
                "Only authoritative_played labels carry actuals; accuracy "
                "sample = 15,846 played outcomes / 47,538 case rows across "
                "all blocks (diagnostic blocks: 12,165 outcomes / 36,495 "
                "cases).",
                "Debut authoritative accuracy sample is small (204 cases / "
                "100 outcomes in diagnostic blocks), so debut accuracy is "
                "descriptive; debut coverage is reported on the full eligible "
                "debut cohort.",
                "Retrospective diagnostic on already-inspected Task 2 blocks; "
                "no release or prospective claim may follow.",
            ],
        },
    }


def render_inventory_markdown(inventory: dict) -> str:
    """Compact human-readable companion to inventory.json."""
    lines = []
    add = lines.append
    add("# Part II.8 shared sequence minutes benchmark — data inventory")
    add("")
    add(f"Generated {inventory['generatedAtUtc']}; "
        f"`{inventory['scope']}`.")
    add("")
    add("## Conclusion")
    add("")
    f = inventory["feasibility"]
    add(f"- Sufficient legal input for rolling-origin fits: "
        f"**{f['sufficientLegalInput']}** (basis: {f['basis']}).")
    add(f"- Blocker: {f['blocker'] or 'none'}.")
    add("- Only a bounded retrospective diagnostic on already-inspected Task 2 "
        "blocks is legal; no release claim.")
    add("")
    add("## Coverage (Task 2 source snapshot, read-only)")
    add("")
    db = inventory["sources"]["task2SourceDb"]
    app = db["appearances"]
    add(f"- `{db['path']}` SHA-256 `{db['sha256']}`")
    add(f"- {app['rows']:,} appearance rows = {app['playedRows']:,} played "
        f"({app['playedRowsWithZeroMinutes']} with min=0) + "
        f"{app['nonPlayedRows']:,} non-played "
        f"({', '.join(f'{k} {v:,}' for k, v in app['nonPlayedByStatus'].items())})")
    add(f"- {app['games']:,} games, {app['dates']} dates "
        f"({app['firstDate']}..{app['lastDate']}), {app['players']} players; "
        f"team_games {db['teamGames']['rows']:,} rows / "
        f"{db['teamGames']['games']:,} completed games; "
        f"finalized games {db['finalGameCoverage']['finalizedVerifiedFinal']:,}")
    add("")
    add("## Verified vs legacy observation times")
    add("")
    for key in ("appearanceBodies", "pre2026_12_16", "post2026_12_16",
                "finals", "injuryEditions", "legalBasis"):
        add(f"- **{key}**: {inventory['observationTimes'][key]}")
    add("")
    add("## Scored blocks (shared Task 2 case labels)")
    add("")
    add("| Block | Target dates | Cases | Outcomes | Auth. played cases / outcomes | "
        "Debut eligible / auth. | Held-out cases |")
    add("| --- | --- | ---: | ---: | ---: | ---: | ---: |")
    for block, e in inventory["coverageByBlock"].items():
        add(f"| {block} | {e['targetDateRange'][0]}..{e['targetDateRange'][1]} | "
            f"{e['cases']:,} | {e['outcomes']:,} | "
            f"{e['authoritativePlayedCases']:,} / {e['authoritativePlayedOutcomes']:,} | "
            f"{e['debutEligibleCases']:,} / {e['debutAuthoritativeCases']:,} | "
            f"{e['heldOutCases']:,} |")
    add("")
    add("Outcome states per block: " + "; ".join(
        f"{b}: {e['outcomeStates']}" for b, e in
        inventory["coverageByBlock"].items()))
    add("")
    add("## Per-player history depth")
    add("")
    d = inventory["perPlayerDepth"]
    add(f"- {d['playersWithPlayedAppearance']} players with a played "
        f"appearance; played games per player "
        f"min {d['playedAppearancesPerPlayer']['min']}, "
        f"median {d['playedAppearancesPerPlayer']['median']:.0f}, "
        f"max {d['playedAppearancesPerPlayer']['max']}; "
        f"at least 1/5/10/20/45: "
        f"{d['playersWithAtLeast']['1']}/{d['playersWithAtLeast']['5']}/"
        f"{d['playersWithAtLeast']['10']}/{d['playersWithAtLeast']['20']}/"
        f"{d['playersWithAtLeast']['45']}")
    add(f"- Depth buckets: {d['depthBuckets']}")
    add("")
    add("## DNP handling")
    add("")
    for key in ("historyRule", "targetRule"):
        add(f"- **{key}**: {inventory['dnpHandling'][key]}")
    add("")
    add("## As-of history rule verification")
    add("")
    hv = inventory["historyRuleVerification"]
    add(f"- Rule: {hv['rule']}; checked {hv['checkedCases']} confirmation "
        f"authoritative played cases against the 283-feature dataset: "
        f"{hv['mismatchCount']} mismatches.")
    add("")
    add("## Rolling-origin folds and budget")
    add("")
    add("| Fold | Fit blocks | Fit target end | Fit rows (after holdout) | "
        "Forecast blocks | Forecast cases | Auth. played cases | Held-out auth. |")
    add("| --- | --- | --- | ---: | --- | ---: | ---: | ---: |")
    for name, info in inventory["rollingOriginFolds"].items():
        add(f"| {name} | {', '.join(info['fitBlocks'])} | {info['fitTargetEnd']} | "
            f"{info['fitRows']:,} ({info['fitOutcomes']:,} outcomes) | "
            f"{', '.join(info['forecastBlocks'])} | {info['forecastCases']:,} | "
            f"{info['forecastAuthoritativeCases']:,} | "
            f"{info['forecastHeldOutAuthoritativeCases']:,} |")
    add("")
    comp = inventory["computeAndMemory"]
    add(f"- Budget: fit <= {comp['budget']['fitRowsMax']:,} rows, "
        f"<= {comp['budget']['computeMinutesMax']} min, "
        f"<= {comp['budget']['peakRssMbMax']} MB RAM; "
        f"planned fit rows total {comp['fitRowsTotal']:,}; forecast cases "
        f"{comp['forecastCases']:,}. Measured run: {comp['measuredRun']}.")
    add("")
    add("## Held-out player slice")
    add("")
    h = inventory["heldOutPlayerFeasibility"]
    add(f"- Rule: {h['rule']}; applied to {h['eligiblePlayers']} case-label "
        f"players: {h['heldOutPlayers']} held out "
        f"({h['holdoutShare']:.1%}; 676 appearance players would give 144, "
        "7 have no scored cases).")
    sb = h["scoredBlockSlice"]
    add(f"- Scored-block slice (all four Task 2 blocks incl. development): "
        f"{sb['cases']:,} cases, {sb['authoritativeCases']:,} authoritative "
        f"cases / {sb['authoritativeOutcomes']:,} outcomes, "
        f"{sb['eligibleDebutCases']} eligible debut cases, "
        f"{sb['authoritativeDebutCases']} authoritative debut cases / "
        f"{sb['authoritativeDebutOutcomes']} outcomes.")
    ds = h["diagnosticSlice"]
    add(f"- Diagnostic forecast slice (confirmation + final_validation + "
        f"diagnostic_repeat): {ds['cases']:,} cases, "
        f"{ds['authoritativeCases']:,} authoritative cases / "
        f"{ds['authoritativeOutcomes']:,} outcomes, "
        f"{ds['eligibleDebutCases']} eligible debut cases, "
        f"{ds['authoritativeDebutCases']} authoritative debut cases / "
        f"{ds['authoritativeDebutOutcomes']} outcomes.")
    add("")
    add("## Missing covariates (selected origin-known groups, shares missing)")
    add("")
    m = inventory["missingness"]
    for block, stats in m.get("byBlock", {}).items():
        parts = [f"{group} {stats[group]['meanMissingRate']:.2%}"
                 for group in m["groups"] if group in stats]
        add(f"- {block} ({stats['cases']:,} cases): " + ", ".join(parts))
    add("")
    add("## Limits")
    add("")
    for item in f["limits"]:
        add(f"- {item}")
    add("")
    return "\n".join(lines) + "\n"


def write_inventory(*, output_dir=EVIDENCE_DIR, **kwargs) -> dict:
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    inventory = build_inventory(**kwargs)
    inventory_path = output_dir / "inventory.json"
    markdown_path = output_dir / "inventory.md"
    _write_json(inventory_path, inventory)
    markdown_path.write_text(render_inventory_markdown(inventory),
                             encoding="utf-8")
    hashes = {
        "schemaVersion": "part2-task8-inventory-hashes-1",
        "generatedAtUtc": _utc_now(),
        "task": "Part II.8 inventory",
        "artifacts": {
            "inventory.json": _sha256_file(inventory_path),
            "inventory.md": _sha256_file(markdown_path),
        },
        "sources": inventory["sources"]["sourceHashes"],
        "modelSource": {
            "model/challenger_sequence.py": _sha256_file(Path(__file__)),
        },
    }
    _write_json(output_dir / "inventory-hashes.json", hashes)
    return {"inventory": inventory, "hashes": hashes,
            "inventoryPath": str(inventory_path),
            "markdownPath": str(markdown_path)}


# ---------------------------------------------------------------------------
# Date-cutoff histories and sequence features (read-only DB)
# ---------------------------------------------------------------------------


class SequenceData:
    """Read-only appearance/team-game histories for as-of sequence features.

    History rule (verified against the Task 2 feature dataset): a played
    appearance dated ``d`` is known at a noon-UTC origin ``O`` iff
    ``d <= O - 1 day``.  DNP / inactive / nwt rows are never minutes targets
    and never enter the minutes sequence; they only define team games missed,
    return runs, and team schedule context.
    """

    def __init__(self, db_path=TASK2_DB):
        self.db_path = str(db_path)
        con = _connect_readonly(self.db_path)
        self.team_schedule: dict[str, list[tuple[date, str]]] = defaultdict(list)
        self._team_dates: dict[str, list[str]] = {}
        self.game_date: dict[str, str] = {}
        for game, team, body in con.execute(
                "select game, team, body from team_games"):
            row = _decode_body(body)
            day = str(row.get("date") or "")[:10]
            self.team_schedule[str(team)].append((_date(day), str(game)))
            self.game_date[str(game)] = day
        for team in self.team_schedule:
            self.team_schedule[team].sort()
            self._team_dates[team] = [d.isoformat()
                                      for d, _ in self.team_schedule[team]]
        self.players: dict[str, dict] = {}
        self.played_by_team_game: dict[tuple[str, str], set] = defaultdict(set)
        self.roster: dict[str, set] = defaultdict(set)
        self.row_count = 0
        self.played_count = 0
        self.nonplayed_count = 0
        for game, player, day, body in con.execute(
                "select game, player, date, body from appearances"):
            row = _decode_body(body)
            day = str(row.get("date") or day)[:10]
            pid = str(player)
            gid = str(game)
            team_raw = row.get("team")
            team = None if team_raw is None else str(team_raw)
            minutes = float(row.get("min") or 0)
            played = str(row.get("status")) == "played" and minutes > 0
            entry = self.players.setdefault(pid, {"played": [], "all": []})
            entry["all"].append((day, gid, played, team))
            if team:
                self.roster[team].add(pid)
            self.row_count += 1
            if played:
                row["_date"] = day
                row["_game"] = gid
                row["_player"] = pid
                entry["played"].append(row)
                self.played_by_team_game[(gid, team)].add(pid)
                self.played_count += 1
            else:
                self.nonplayed_count += 1
        con.close()
        self.played: dict[str, list[dict]] = {}
        self.played_dates: dict[str, list[str]] = {}
        self.played_games: dict[str, set] = {}
        self.team_first: dict[str, dict[str, str]] = {}
        for pid, entry in self.players.items():
            entry["played"].sort(key=lambda r: (r["_date"], r["_game"]))
            entry["all"].sort(key=lambda t: (t[0], t[1]))
            self.played[pid] = entry["played"]
            self.played_dates[pid] = [r["_date"] for r in entry["played"]]
            self.played_games[pid] = {r["_game"] for r in entry["played"]}
            firsts: dict[str, str] = {}
            for day, _gid, _played, team in entry["all"]:
                if team and (team not in firsts or day < firsts[team]):
                    firsts[team] = day
            self.team_first[pid] = firsts
        self._team_context_cache: dict[tuple[str, str], dict | None] = {}

    # -- history ----------------------------------------------------------
    def history_rows(self, player_id, origin_date) -> list[dict]:
        """Played rows known at the origin (date <= origin_date - 1 day)."""
        pid = str(player_id)
        bound = (_date(origin_date) - timedelta(days=1)).isoformat()
        dates = self.played_dates.get(pid, [])
        index = bisect.bisect_right(dates, bound)
        return [dict(r) for r in self.played.get(pid, [])[:index]]

    # -- team / teammate context -----------------------------------------
    def _team_context(self, team: str, bound: str) -> dict | None:
        key = (team, bound)
        if key in self._team_context_cache:
            return self._team_context_cache[key]
        schedule = self.team_schedule.get(team, [])
        dates = self._team_dates.get(team, [])
        index = bisect.bisect_right(dates, bound)
        known = schedule[:index]
        if not known:
            self._team_context_cache[key] = None
            return None
        last_date, last_game = known[-1]
        played_set = self.played_by_team_game.get((last_game, team), set())
        high: dict[str, float] = {}
        absent: dict[str, float] = {}
        for mate in self.roster.get(team, ()):
            mate_dates = self.played_dates.get(mate, [])
            mate_index = bisect.bisect_right(mate_dates, bound)
            if mate_index <= 0:
                continue
            mate_rows = self.played.get(mate, [])
            window = mate_rows[max(0, mate_index - 8):mate_index]
            mean8 = float(np.mean([r["min"] for r in window])) if window else 0.0
            if mean8 >= 24.0:
                high[mate] = mean8
                if mate not in played_set:
                    absent[mate] = mean8
        payload = {
            "lastDate": last_date.isoformat(),
            "lastGame": last_game,
            "high": high,
            "absent": absent,
            "playedCount": len(played_set),
        }
        self._team_context_cache[key] = payload
        return payload

    # -- features ---------------------------------------------------------
    def features_for(self, player_id, team, target_date, origin_date) -> dict:
        """One-step-ahead sequence/context features for a case (DB only)."""
        pid = str(player_id)
        team = None if team is None else str(team)
        target = _date(target_date)
        bound = (_date(origin_date) - timedelta(days=1)).isoformat()
        target_iso = target.isoformat()
        played = self.played.get(pid, [])
        dates = self.played_dates.get(pid, [])
        n_prior = bisect.bisect_right(dates, bound)
        minutes = [float(r["min"]) for r in played[:n_prior]]
        nan = float("nan")
        out: dict[str, float] = {name: nan for name in SEQ_COLUMNS}
        for k in range(1, 7):
            out[f"seq_lag{k}"] = minutes[-k] if n_prior >= k else nan
        if n_prior:
            ages = np.arange(n_prior - 1, -1, -1, dtype=float)
            w3 = 0.5 ** (ages / 3.0)
            w10 = 0.5 ** (ages / 10.0)
            ewma3 = float(np.dot(w3, minutes) / w3.sum())
            ewma10 = float(np.dot(w10, minutes) / w10.sum())
            out["seq_ewma_3g"] = ewma3
            out["seq_ewma_10g"] = ewma10
            out["seq_lag1_minus_ewma10"] = minutes[-1] - ewma10
            if n_prior >= 2:
                out["seq_last3_range"] = max(minutes[-3:]) - min(minutes[-3:])
            if n_prior >= 6:
                out["seq_last3_minus_prior5"] = float(
                    np.mean(minutes[-3:]) - np.mean(minutes[-8:-3]))
            out["seq_days_since_last_played"] = float(
                (target - _date(played[n_prior - 1]["_date"])).days)
        out["seq_n_prior"] = float(n_prior)
        out["seq_n_prior_log1p"] = math.log1p(n_prior)
        if not team:
            return out
        schedule = self.team_schedule.get(team, [])
        tdates = self._team_dates.get(team, [])
        if not schedule:
            return out
        # Schedule-known rest / density: games before the target date are
        # origin-known schedule facts (the target's own date is excluded).
        schedule_before = schedule[:bisect.bisect_left(tdates, target_iso)]
        if schedule_before:
            rest = (target - schedule_before[-1][0]).days
            out["seq_team_rest_days"] = float(rest)
            out["seq_b2b"] = 1.0 if rest == 1 else 0.0
            out["seq_team_games_last7"] = float(sum(
                1 for d, _ in schedule_before
                if 1 <= (target - d).days <= 7))
            out["seq_team_games_last14"] = float(sum(
                1 for d, _ in schedule_before
                if 1 <= (target - d).days <= 14))
            out["seq_three_in_four"] = 1.0 if sum(
                1 for d, _ in schedule_before
                if 1 <= (target - d).days <= 3) >= 2 else 0.0
        # Absence / return features from completed team games known at origin.
        known = schedule[:bisect.bisect_right(tdates, bound)]
        first_day = self.team_first.get(pid, {}).get(team)
        expected = ([(d, g) for d, g in known if d.isoformat() >= first_day]
                    if first_day is not None else [])
        played_games = self.played_games.get(pid, set())
        if expected:
            last5 = expected[-5:]
            last10 = expected[-10:]
            miss5 = sum(1 for _d, g in last5 if g not in played_games)
            miss10 = sum(1 for _d, g in last10 if g not in played_games)
            out["seq_team_games_before"] = float(len(expected))
            out["seq_team_games_l5"] = float(len(last5))
            out["seq_team_games_l10"] = float(len(last10))
            out["seq_missed_l5"] = float(miss5)
            out["seq_missed_l10"] = float(miss10)
            out["seq_missed_frac_l10"] = float(miss10) / max(1, len(last10))
            run = 0
            for _d, g in reversed(expected):
                if g in played_games:
                    break
                run += 1
                if run >= 12:
                    break
            out["seq_missed_run"] = float(run)
            out["seq_return_flag"] = 1.0 if run >= 1 else 0.0
            last3 = expected[-3:]
            out["seq_played_in_last3_team_games"] = float(
                sum(1 for _d, g in last3 if g in played_games))
        else:
            out["seq_team_games_before"] = 0.0
            out["seq_team_games_l5"] = 0.0
            out["seq_team_games_l10"] = 0.0
            out["seq_missed_l5"] = 0.0
            out["seq_missed_l10"] = 0.0
            out["seq_missed_frac_l10"] = 0.0
            out["seq_missed_run"] = 0.0
            out["seq_return_flag"] = 0.0
            out["seq_played_in_last3_team_games"] = 0.0 if known else nan
        if known:
            last_known_date, last_known_game = known[-1]
            if first_day is None or last_known_date.isoformat() >= first_day:
                out["seq_played_last_team_game"] = (
                    1.0 if last_known_game in played_games else 0.0)
        context = self._team_context(team, bound)
        if context is not None:
            high = context["high"]
            absent = context["absent"]
            high_count = len(high) - (1 if pid in high else 0)
            absent_count = len(absent) - (1 if pid in absent else 0)
            absent_minutes = sum(
                value for key, value in absent.items() if key != pid)
            out["seq_tm_high_count"] = float(high_count)
            out["seq_tm_absent_high"] = float(absent_count)
            out["seq_tm_absent_high_min"] = float(absent_minutes)
            out["seq_tm_absent_high_frac"] = (
                float(absent_count) / high_count if high_count > 0 else 0.0)
            out["seq_team_last_game_played_count"] = float(
                context["playedCount"])
        return out


# ---------------------------------------------------------------------------
# Compact global autoregressive minutes model (bounded quantile head)
# ---------------------------------------------------------------------------


def fit_sequence_model(X, y, weights, *, quantiles=QUANTILES,
                       params=None) -> dict:
    """Fit one bounded quantile-function head per fold (local, sklearn only)."""
    from sklearn.ensemble import HistGradientBoostingRegressor

    X = np.asarray(X, dtype=np.float32)
    y = np.asarray(y, dtype=np.float64)
    weights = np.asarray(weights, dtype=np.float64)
    if X.ndim != 2 or len(X) != len(y) or len(weights) != len(y):
        raise ValueError("fit_sequence_model needs aligned X, y, weights")
    if len(y) == 0:
        raise ValueError("fit_sequence_model requires at least one row")
    if not np.isfinite(y).all() or (y <= 0).any():
        raise ValueError("training minutes must be finite and > 0")
    cfg = dict(HEAD_PARAMS)
    cfg.update(params or {})
    started = time.time()
    models = []
    for q in quantiles:
        regressor = HistGradientBoostingRegressor(
            loss="quantile", quantile=float(q), **cfg)
        regressor.fit(X, y, sample_weight=weights)
        models.append(regressor)
    return {
        "models": models,
        "quantiles": [float(q) for q in quantiles],
        "params": cfg,
        "fitRows": int(len(y)),
        "fitSeconds": round(time.time() - started, 3),
        "modelVersion": MODEL_VERSION,
        "featureContract": FEATURE_CONTRACT,
    }


def predict_quantiles(model: dict, X) -> np.ndarray:
    """Predict bounded, monotone quantile knots for each row."""
    X = np.asarray(X, dtype=np.float32)
    preds = np.empty((X.shape[0], len(model["quantiles"])), dtype=np.float32)
    for column, regressor in enumerate(model["models"]):
        preds[:, column] = regressor.predict(X)
    np.clip(preds, MINUTES_MIN, MINUTES_MAX, out=preds)
    np.maximum.accumulate(preds, axis=1, out=preds)
    return preds


def prior_minutes_params(block_prior: dict, n_prior: int) -> tuple:
    """Pooled-prior minutes mean/std for unseen (0) or thin (1-5) history."""
    if n_prior <= 0:
        rookie = block_prior.get("rookiePool") or {}
        mean, std = rookie.get("minutesMean"), rookie.get("minutesStd")
        if mean is not None and std is not None:
            return float(mean), float(std), "rookiePool"
    pools = block_prior.get("pools") or {}
    pool = pools.get(None)
    if pool is None:
        pool = pools.get("None") or {}
    mean = pool.get("minutesMean", 22.0)
    std = pool.get("minutesStd", 10.0)
    return float(mean), max(float(std), 1.0), "leaguePool"


def _truncnorm_quantiles(u, mean, std, low=MINUTES_MIN, high=MINUTES_MAX):
    from scipy.special import ndtr, ndtri

    u = np.asarray(u, dtype=np.float64)
    std = max(float(std), 1e-3)
    fa = float(ndtr((low - float(mean)) / std))
    fb = float(ndtr((high - float(mean)) / std))
    if fb - fa < 1e-9:
        return np.full(len(u), float(np.clip(mean, low, high)))
    p = np.clip(fa + u * (fb - fa), 1e-9, 1.0 - 1e-9)
    return np.clip(float(mean) + std * ndtri(p), low, high)


def sample_minutes_draws(quantile_matrix, *, block_priors, n_prior, seeds,
                         n=DRAW_COUNT) -> np.ndarray:
    """Draw bounded minutes from the quantile head with pooled-prior fallback.

    Fixed mixture rule (declared before scoring): for ``n_prior`` prior played
    appearances, ``lambda = 1 / (1 + n_prior)`` for ``n_prior <= 5`` and 0
    otherwise; ``n_prior == 0`` is pure pooled prior (unseen-player fallback).
    Draws use case-seeded randomized stratified quantiles.
    """
    qmat = np.asarray(quantile_matrix, dtype=np.float64)
    n_cases = qmat.shape[0]
    if len(seeds) != n_cases or len(n_prior) != n_cases:
        raise ValueError("aligned quantiles, n_prior and seeds required")
    knots_u = np.concatenate(([0.0], np.asarray(QUANTILES, dtype=float),
                              [1.0]))
    out = np.empty((n_cases, int(n)), dtype=np.float32)
    for i in range(n_cases):
        knots_v = np.concatenate(([MINUTES_MIN], qmat[i], [MINUTES_MAX]))
        rng = np.random.default_rng(int(seeds[i]))
        u = (np.arange(n, dtype=np.float64) + rng.random(n)) / float(n)
        rng.shuffle(u)
        lam = _fallback_weight(int(n_prior[i]))
        if lam >= 1.0:
            mean, std, _source = prior_minutes_params(block_priors[i],
                                                      int(n_prior[i]))
            draws = _truncnorm_quantiles(u, mean, std)
        elif lam > 0.0:
            mean, std, _source = prior_minutes_params(block_priors[i],
                                                      int(n_prior[i]))
            draws = np.empty(int(n), dtype=np.float64)
            prior_mask = u < lam
            if prior_mask.any():
                draws[prior_mask] = _truncnorm_quantiles(
                    u[prior_mask] / lam, mean, std)
            rest = ~prior_mask
            if rest.any():
                draws[rest] = np.interp((u[rest] - lam) / (1.0 - lam),
                                        knots_u, knots_v)
        else:
            draws = np.interp(u, knots_u, knots_v)
        out[i] = np.clip(draws, MINUTES_MIN, MINUTES_MAX).astype(np.float32)
    return out


# ---------------------------------------------------------------------------
# Lightweight case loader (same shared sources and keys as the envelope)
# ---------------------------------------------------------------------------


def _recorded_source_hashes() -> dict:
    if not TASK2_SOURCE_HASHES.exists():
        return {}
    payload = json.loads(TASK2_SOURCE_HASHES.read_text("utf-8"))
    return {key: value.get("sha256")
            for key, value in (payload.get("files") or {}).items()
            if isinstance(value, dict)}


class CaseSet:
    """Lightweight shared-source case set with the envelope's key semantics.

    Built by streaming the same Task 2 labels, dataset case rows and feature
    arrays that ``prospective_eval.load_retrospective_envelope`` uses, but
    retaining only the fields this task needs so a full diagnostic block set
    fits comfortably in memory.  ``verify_light_loader`` checks keys, cohorts,
    actuals and the full design matrix against the shared envelope on a
    bounded slice.
    """

    def __init__(self, *, cases, feature_columns, features=None,
                 missingness=None, source_hashes=None, tipoffs=None):
        self.cases = list(cases)
        self.feature_columns = list(feature_columns)
        self.features = features
        self.missingness = missingness
        self.source_hashes = dict(source_hashes or {})
        self._tipoffs = dict(tipoffs or {})
        self.feature_rows = {case["caseKey"]: case.get("featureRow")
                             for case in self.cases}

    def canonical_for(self, case) -> dict:
        return pe._build_retro_canonical(
            {"season": case["season"], "gameId": case["gameId"],
             "playerId": case["playerId"],
             "league": case.get("league") or pc.PRIMARY_LEAGUE,
             "scoringVersion": case.get("scoringVersion")
             or pc.SCORING_REVISION,
             "originLeadOffsetDays": case["leadOffsetDays"],
             "targetDate": case["targetDate"]},
            (self._tipoffs.get(str(case["gameId"]))
             or f"{case['targetDate']}T23:00:00Z"), case["origin"])

    def outcome_for(self, case) -> dict:
        state = str(case["outcomeState"])
        if state == "authoritative_played":
            mapped = pc.OUTCOME_VERIFIED_PLAYED
            reason = pc.REASON_VERIFIED_PLAYED
        elif state == "verified_dnp":
            mapped = pc.OUTCOME_VERIFIED_DNP
            reason = pc.REASON_VERIFIED_DNP
        else:
            mapped = pc.OUTCOME_UNVERIFIED
            reason = "provisional_played"
        canonical = case.get("canonicalCase")
        tipoff = canonical.get("scheduledTipoffUtc") if canonical else None
        return {
            "playerGameKey": case["playerGameKey"],
            "outcomeId": case["outcomeId"],
            "season": case["season"], "gameId": case["gameId"],
            "playerId": case["playerId"], "targetDate": case["targetDate"],
            "outcomeState": mapped, "originalOutcomeState": state,
            "reason": reason,
            "authoritative": state == "authoritative_played",
            "eligible": bool(case.get("eligible")),
            "actualFpts": case["actualFpts"]
            if state == "authoritative_played" else None,
            "actualMinutes": case["actualMinutes"]
            if state == "authoritative_played" else None,
            "revisionId": "task2-case-labels-1",
            "verified": mapped in pc.VERIFIED_OUTCOME_STATES,
            "verifiedTipoffUtc": tipoff,
            "scheduleRevision": None,
            "source": "task2-case-labels",
        }

    def record_case(self, case) -> dict:
        item = dict(case)
        canonical = item.get("canonicalCase") or self.canonical_for(case)
        item["canonicalCase"] = canonical
        item["slotName"] = f"R{case['leadOffsetDays']}"
        item["scheduledOriginUtc"] = canonical["scheduledOriginUtc"]
        item["scheduledTipoffUtc"] = canonical.get("scheduledTipoffUtc")
        return item


def load_light_cases(*, blocks, labels_path=TASK2_LABELS,
                     dataset_dir=TASK2_ROOT / "dataset",
                     include_features=True) -> CaseSet:
    """Stream Task 2 labels + dataset cases + features into a compact CaseSet."""
    dataset_dir = Path(dataset_dir)
    block_set = set(blocks)
    labels: dict[str, dict] = {}
    with gzip.open(labels_path, "rt", encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            row = json.loads(line)
            if str(row.get("block")) not in block_set:
                continue
            labels[str(row["caseId"])] = {
                "block": str(row.get("block")),
                "outcomeState": str(row.get("outcomeState")),
                "actualMinutes": row.get("actualMinutes"),
                "actualFpts": row.get("actualFpts"),
                "cohorts": {field: bool(row.get(field))
                            for field in COHORT_FIELDS},
                "priorVerifiedAppearances": row.get("priorVerifiedAppearances"),
                "blockPriorFitOrigin": row.get("blockPriorFitOrigin"),
                "eligible": row.get("eligible"),
            }
    cases: list[dict] = []
    raw_feature_rows: list[int] = []
    tipoffs = pe._load_tipoffs(pe.DEFAULT_RETRO_DB)
    with gzip.open(dataset_dir / "cases.jsonl.gz", "rt", encoding="utf-8") as handle:
        dataset_index = -1
        for line in handle:
            dataset_index += 1
            if not line.strip():
                continue
            row = json.loads(line)
            case_id = str(row["caseId"])
            label = labels.get(case_id)
            if label is None:
                continue
            season = str(row["season"])
            game_id = str(row["gameId"])
            player_id = str(row["playerId"])
            lead = int(row.get("originLeadOffsetDays")
                       or row.get("leadOffsetDays") or 0)
            feature_row = row.get("featureRow")
            if feature_row is None:
                # Dataset case rows carry no stored featureRow; the feature
                # matrix rows follow the dataset cases file order, which is
                # also how the shared envelope's compact cache maps them.
                feature_row = dataset_index
            origin_text = str(row["origin"])
            target_text = str(row["targetDate"])
            canonical = pe._build_retro_canonical(
                {"season": season, "gameId": game_id, "playerId": player_id,
                 "league": str(row.get("league") or pc.PRIMARY_LEAGUE),
                 "scoringVersion": str(row.get("scoringVersion")
                                       or pc.SCORING_REVISION),
                 "originLeadOffsetDays": lead, "targetDate": target_text},
                (tipoffs.get(str(game_id))
                 or f"{target_text}T23:00:00Z"), origin_text)
            cases.append({
                "caseKey": canonical["caseKey"],
                "canonicalCase": canonical,
                "playerGameKey": pc.player_game_key(season, game_id,
                                                    player_id),
                "playerId": player_id,
                "team": row.get("team"),
                "opponent": row.get("opponent"),
                "block": label["block"],
                "targetDate": target_text,
                "origin": origin_text,
                "leadOffsetDays": lead,
                "caseWeight": float(row.get("caseWeight") or 0.0),
                "outcomeState": label["outcomeState"],
                "actualMinutes": float(label["actualMinutes"])
                if label["actualMinutes"] is not None else None,
                "actualFpts": float(label["actualFpts"])
                if label["actualFpts"] is not None else None,
                "seed": int(row["seed"]),
                "cohorts": label["cohorts"],
                "priorVerifiedAppearances": label["priorVerifiedAppearances"],
                "blockPriorFitOrigin": label["blockPriorFitOrigin"],
                "outcomeId": str(row["outcomeId"]),
                "league": str(row.get("league") or pc.PRIMARY_LEAGUE),
                "season": season,
                "gameId": game_id,
                "scoringVersion": str(row.get("scoringVersion")
                                      or pc.SCORING_REVISION),
                "legacyCaseId": case_id,
                "eligible": label["eligible"],
                "featureRow": None,
            })
            raw_feature_rows.append(int(feature_row))
    if len(cases) != len(labels):
        raise RuntimeError(
            f"dataset case rows missing for {len(labels) - len(cases)} labels")
    if include_features:
        npz = np.load(dataset_dir / "features.npz", allow_pickle=False)
        full_features = np.asarray(npz["features"], dtype=np.float32)
        full_missingness = np.asarray(npz["missingness"], dtype=np.uint8)
        feature_columns = [str(value) for value in npz["featureColumns"]]
        n_cases = len(cases)
        widths = len(feature_columns)
        features = np.full((n_cases, widths), np.nan, dtype=np.float32)
        missingness = np.ones((n_cases, widths), dtype=np.uint8)
        valid = np.asarray([row >= 0 for row in raw_feature_rows], dtype=bool)
        if valid.any():
            rows = np.asarray([raw_feature_rows[i] for i in
                               np.flatnonzero(valid)], dtype=np.int64)
            features[valid] = full_features[rows]
            missingness[valid] = full_missingness[rows]
        del full_features, full_missingness, npz
        for index, case in enumerate(cases):
            case["featureRow"] = index
    else:
        feature_columns = []
        features = None
        missingness = None
    recorded = _recorded_source_hashes()
    source_hashes = {}
    for key, path in (
            ("dataset_cases", dataset_dir / "cases.jsonl.gz"),
            ("dataset_outcomes", dataset_dir / "outcomes.jsonl.gz"),
            ("dataset_features", dataset_dir / "features.npz"),
            ("dataset_manifest", dataset_dir / "manifest.json"),
            ("scorecard_case_labels", Path(labels_path))):
        if path.exists():
            actual = _sha256_file(path)
            expected = recorded.get(key)
            if expected is not None and expected != actual:
                raise pc.ContractError(
                    [f"source hash mismatch for {key}: {path} expected "
                     f"{expected} got {actual}"], kind="envelope")
            source_hashes[key] = actual
    return CaseSet(cases=cases, feature_columns=feature_columns,
                   features=features, missingness=missingness,
                   source_hashes=source_hashes, tipoffs=tipoffs)


def verify_light_loader(seq: SequenceData, *, blocks=("confirmation",),
                        limit=120) -> dict:
    """Check the light loader against the shared envelope on a bounded slice."""
    env = pe.load_retrospective_envelope(
        blocks=list(blocks), limit=limit,
        sample_seed="part-2-task-8-light-verify", include_features=True,
        verify_sources=True)
    light = load_light_cases(blocks=list(blocks), include_features=True)
    by_key = {case["caseKey"]: case for case in light.cases}
    matched_light = []
    mismatches: list[str] = []
    for env_case in env.cases:
        light_case = by_key.get(env_case["caseKey"])
        if light_case is None:
            mismatches.append(f"missing light case {env_case['caseKey']}")
            matched_light.append(None)
            continue
        matched_light.append(light_case)
        for field in ("playerGameKey", "block", "targetDate", "outcomeState",
                      "outcomeId", "leadOffsetDays",
                      "priorVerifiedAppearances"):
            if env_case.get(field) != light_case.get(field):
                mismatches.append(
                    f"{env_case['caseKey']}: {field} "
                    f"{env_case.get(field)!r} != {light_case.get(field)!r}")
        if env_case.get("cohorts") if "cohorts" in env_case else None:
            pass
        for field in COHORT_FIELDS:
            if bool(env_case.get(field)) != bool(light_case["cohorts"].get(field)):
                mismatches.append(
                    f"{env_case['caseKey']}: cohort {field} mismatch")
        for field in ("actualMinutes", "actualFpts"):
            left = env_case.get(field)
            right = light_case.get(field)
            if (left is None) != (right is None):
                mismatches.append(f"{env_case['caseKey']}: {field} presence")
            elif left is not None and abs(float(left) - float(right)) > 1e-9:
                mismatches.append(
                    f"{env_case['caseKey']}: {field} {left} != {right}")
        if abs(float(env_case.get("caseWeight") or 0.0)
               - float(light_case["caseWeight"])) > 1e-9:
            mismatches.append(f"{env_case['caseKey']}: caseWeight mismatch")
        if int(env_case.get("seed") or 0) != int(light_case["seed"]):
            mismatches.append(f"{env_case['caseKey']}: seed mismatch")
        canonical = light.canonical_for(light_case)
        env_canonical = env_case.get("canonicalCase") or {}
        for field in ("caseKey", "originSlot", "scheduledOriginUtc",
                      "scheduledTipoffUtc", "targetDate", "season", "gameId",
                      "playerId", "scoringRevision"):
            if canonical.get(field) != env_canonical.get(field):
                mismatches.append(
                    f"{env_case['caseKey']}: canonical {field} "
                    f"{canonical.get(field)!r} != {env_canonical.get(field)!r}")
    feature_mismatch = 0
    feature_checked = 0
    if all(item is not None for item in matched_light):
        X_env, _ = build_design(env, seq, env.cases)
        X_light, _ = build_design(light, seq, matched_light)
        both_nan = np.isnan(X_env) & np.isnan(X_light)
        one_nan = np.isnan(X_env) ^ np.isnan(X_light)
        diff = np.where(both_nan | one_nan, 0.0,
                        np.abs(X_env - X_light))
        feature_mismatch = int(one_nan.sum())
        feature_checked = int(X_env.size)
        bad = np.argwhere((diff > 1e-4) & ~both_nan & ~one_nan)
        feature_mismatch += int(len(bad))
        if len(bad):
            for row, column in bad[:5]:
                mismatches.append(
                    f"feature {FEATURE_NAMES[int(column)]} at "
                    f"{env.cases[int(row)]['caseKey']}: "
                    f"{X_env[int(row), int(column)]} != "
                    f"{X_light[int(row), int(column)]}")
    return {
        "sliceBlocks": list(blocks),
        "sliceCases": len(env.cases),
        "lightCasesChecked": len(matched_light),
        "fieldMismatchCount": len(mismatches),
        "featureCellsChecked": feature_checked,
        "featureMismatchCount": feature_mismatch,
        "mismatchesSample": mismatches[:10],
        "agree": len(mismatches) == 0 and feature_mismatch == 0,
        "note": ("light loader streams the same labels, dataset cases, "
                 "features and keys as the shared envelope; this slice check "
                 "covers keys, cohorts, actuals, canonical identity and the "
                 "full 114-column design matrix (dataset + DB features)."),
    }


# ---------------------------------------------------------------------------
# Design matrix assembly and case metadata
# ---------------------------------------------------------------------------


def _feature_index() -> dict:
    return {name: index for index, name in enumerate(FEATURE_NAMES)}


def build_design(env, seq: SequenceData, cases) -> tuple:
    """Build the model design matrix for envelope cases (shared features + DB).

    Returns ``(X, rows)`` where ``X`` is float32 ``(n, len(FEATURE_NAMES))``
    with NaN for missing covariates and explicit 0/1 missingness indicators,
    and ``rows`` is the feature-row index per case (or -1).
    """
    cases = list(cases)
    n = len(cases)
    columns = list(env.feature_columns)
    ds_index = {name: index for index, name in enumerate(columns)}
    absent = [name for name in DATASET_COLUMNS if name not in ds_index]
    if absent:
        raise ValueError(f"dataset feature columns missing: {absent}")
    X = np.full((n, len(FEATURE_NAMES)), np.nan, dtype=np.float32)
    rows = np.empty(n, dtype=np.int64)
    for index, case in enumerate(cases):
        row = case.get("featureRow")
        if row is None:
            row = env.feature_rows.get(case["caseKey"])
        rows[index] = -1 if row is None else int(row)
    valid = rows >= 0
    if valid.any():
        feature_array = np.asarray(env.features)
        missingness = getattr(env, "missingness", None)
        values = feature_array[rows[valid]]
        if missingness is not None:
            missing = np.asarray(missingness)[rows[valid]].astype(bool)
        else:
            missing = ~np.isfinite(values)
        for column, name in enumerate(DATASET_COLUMNS):
            source = ds_index[name]
            column_values = values[:, source].astype(np.float32, copy=True)
            column_values[missing[:, source]] = np.nan
            X[valid, column] = column_values
    base = len(DATASET_COLUMNS)
    for index, case in enumerate(cases):
        feats = seq.features_for(
            case["playerId"], case.get("team"), case["targetDate"],
            case["origin"])
        for offset, name in enumerate(SEQ_COLUMNS):
            X[index, base + offset] = feats[name]
    col = _feature_index()
    flags = {
        "miss_core_history": np.isnan(X[:, col["hist_minutes_mean_l3"]]),
        "miss_role_hmm": np.isnan(X[:, col["hmm_expected_minutes"]]),
        "miss_matchup": (np.isnan(X[:, col["team_pace"]])
                         | np.isnan(X[:, col["opponent_pace"]])),
        "miss_quarter": np.isnan(X[:, col["quarter_q4_minutes_mean"]]),
        "miss_advanced": ~(
            np.isfinite(X[:, col["advanced_available"]])
            & (X[:, col["advanced_available"]] == 1.0)),
        "miss_schedule": np.isnan(X[:, col["rest_days_gap"]]),
        "miss_team_context": np.isnan(X[:, col["current_team_minutes_mean"]]),
    }
    for name, mask in flags.items():
        X[:, col[name]] = mask.astype(np.float32)
    return X, rows


def build_case_meta(env, cases, X) -> list[dict]:
    """Lightweight per-case metadata used by the minutes diagnostic."""
    col = _feature_index()
    meta = []
    for index, case in enumerate(cases):
        state = str(case.get("outcomeState"))
        authoritative = state == "authoritative_played"
        actual_minutes = case.get("actualMinutes") if authoritative else None
        actual_fpts = case.get("actualFpts") if authoritative else None
        if authoritative and (actual_minutes is None or actual_fpts is None):
            raise ValueError(f"missing actuals for authoritative case "
                             f"{case.get('caseKey')}")
        block = str(case.get("block"))
        fold = (FOLDS[0]["name"] if block in FOLDS[0]["forecastBlocks"]
                else FOLDS[1]["name"])
        n_prior = int(round(float(X[index, col["seq_n_prior"]])))
        nested_cohorts = case.get("cohorts")
        if isinstance(nested_cohorts, dict):
            cohorts = {field: bool(nested_cohorts.get(field))
                       for field in COHORT_FIELDS}
        else:
            cohorts = {field: bool(case.get(field))
                       for field in COHORT_FIELDS}
        meta.append({
            "caseKey": case["caseKey"],
            "playerGameKey": case["playerGameKey"],
            "playerId": str(case["playerId"]),
            "team": case.get("team"),
            "block": block,
            "fold": fold,
            "targetDate": str(case["targetDate"]),
            "origin": str(case["origin"]),
            "leadOffsetDays": int(case.get("leadOffsetDays") or 0),
            "caseWeight": float(case.get("caseWeight") or 0.0),
            "outcomeState": state,
            "actualMinutes": float(actual_minutes)
            if actual_minutes is not None else None,
            "actualFpts": float(actual_fpts)
            if actual_fpts is not None else None,
            "seed": int(case["seed"]),
            "cohorts": cohorts,
            "nPrior": n_prior,
            "historyBucket": _history_bucket(n_prior),
            "heldOut": _is_held_out(case["playerId"]),
            "returnFlag": bool(X[index, col["seq_return_flag"]] >= 0.5),
            "missCoreHistory": bool(X[index, col["miss_core_history"]] >= 0.5),
            "missRole": bool(X[index, col["miss_role_hmm"]] >= 0.5),
            "missMatchup": bool(X[index, col["miss_matchup"]] >= 0.5),
            "missQuarter": bool(X[index, col["miss_quarter"]] >= 0.5),
            "missAdvanced": bool(X[index, col["miss_advanced"]] >= 0.5),
            "missSchedule": bool(X[index, col["miss_schedule"]] >= 0.5),
            "missTeamContext": bool(
                X[index, col["miss_team_context"]] >= 0.5),
        })
    return meta


# ---------------------------------------------------------------------------
# II.1 prior control (artifact if delivered, else pooled-prior fallback)
# ---------------------------------------------------------------------------


def _ii1_loader(cp):
    for name in ("load_prior_artifact", "load_prior"):
        loader = getattr(cp, name, None)
        if callable(loader):
            return loader
    return None


def _ii1_artifact_candidates(artifact_path, artifact_dir) -> list:
    """Load available II.1 prior artifacts with their fit cutoffs."""
    candidates = []
    paths = []
    default_path = Path(artifact_path)
    if default_path.exists():
        paths.append(("prior_artifact", default_path))
    if artifact_dir is not None:
        for name, filename in II1_FOLD_ARTIFACTS:
            path = Path(artifact_dir) / filename
            if path.exists():
                paths.append((name, path))
    if not paths:
        return [], "challenger_prior module unavailable"
    try:
        from . import challenger_prior as cp
    except Exception as exc:  # noqa: BLE001 - artifact optional control
        return [], f"{type(exc).__name__}: {exc}"
    loader = _ii1_loader(cp)
    if loader is None:
        return [], "challenger_prior loader missing"
    for name, path in paths:
        try:
            prior = loader(str(path))
        except Exception as exc:  # noqa: BLE001
            candidates.append({"name": name, "path": str(path),
                               "error": f"{type(exc).__name__}: {exc}"})
            continue
        fit_cutoff = prior.get("fitCutoff")
        try:
            fit_day = _date(fit_cutoff) if fit_cutoff else None
        except Exception:  # noqa: BLE001
            fit_day = None
        candidates.append({
            "name": name, "path": str(path), "prior": prior,
            "fitCutoff": fit_cutoff, "fitDay": fit_day,
            "sha256": _sha256_file(path),
        })
    return candidates, None


def build_ii1_prior_minutes(meta, *, fallback_minutes, artifact_path,
                            artifact_dir=II1_PRIORS_DIR,
                            n=DRAW_COUNT) -> tuple:
    """Minutes draws for the II.1 comparable-player opening-role prior control.

    Per the II.1 handoff, the latest available artifact whose ``fitCutoff`` is
    strictly earlier than the case origin date is used (``prior-artifact.json``
    plus the per-fold artifacts under ``priors/``); older origins use the
    latest earlier fold artifact (e.g. ``dev_late`` 2025-12-07 for confirmation
    origins).  Cases with no earlier artifact fall back to the pooled-prior
    control (retained Task 2 ``pooled_fixed`` draws).  When no artifact or
    resolver module is available the whole arm is the pooled-prior fallback.
    """
    artifact_path = Path(artifact_path)
    out = np.asarray(fallback_minutes, dtype=np.float32).copy()
    info = {
        "artifactPath": str(artifact_path),
        "artifactPresent": artifact_path.exists(),
        "artifactDir": str(artifact_dir) if artifact_dir is not None else None,
        "source": "pooled_prior_fallback",
        "usedArtifactCases": 0,
        "fallbackCases": len(meta),
        "fitCutoff": None,
        "artifacts": [],
        "note": (
            "II.1 prior artifact not available at run time; control arm is "
            "the pooled-prior fallback (retained Task 2 pooled_fixed draws, "
            "block-start pooled prior through the same simulator)."),
    }
    candidates, error = _ii1_artifact_candidates(artifact_path, artifact_dir)
    for candidate in candidates:
        info["artifacts"].append({
            "name": candidate["name"], "path": candidate["path"],
            "fitCutoff": candidate.get("fitCutoff"),
            "sha256": candidate.get("sha256"),
            "loaded": "prior" in candidate,
            **({"error": candidate["error"]} if "error" in candidate else {}),
        })
    usable = [item for item in candidates if "prior" in item
              and item.get("fitDay") is not None]
    if not usable:
        if error:
            info["error"] = error
        return out, info
    from . import challenger_prior as cp
    # Latest fit cutoff that is strictly earlier than the origin date wins;
    # ties prefer the published prior-artifact.json (name order tie-break).
    eligible = sorted(usable, key=lambda item: (item["fitDay"], item["name"]))
    used = 0
    fallback = 0
    by_artifact: Counter = Counter()
    by_artifact_block: Counter = Counter()
    errors: list[str] = []
    for index, case in enumerate(meta):
        origin_day = _date(case["origin"])
        chosen = None
        for candidate in reversed(eligible):
            if candidate["fitDay"] < origin_day:
                chosen = candidate
                break
        if chosen is None:
            fallback += 1
            continue
        role_class = ("rookie" if case["nPrior"] == 0
                      else ("return" if case["returnFlag"] else "established"))
        try:
            resolved = cp.resolve_prior(
                chosen["prior"], target_day=origin_day.isoformat(),
                player_id=str(case["playerId"]), role_class=role_class,
                use_rookie_pool=bool(case["nPrior"] == 0),
                return_case=bool(case["returnFlag"]))
            minutes = resolved.get("minutes") or {}
            mean = minutes.get("mean", minutes.get("minutesMean",
                                                    minutes.get("mu")))
            std = minutes.get("std", minutes.get("minutesStd",
                                                 minutes.get("sigma")))
            if mean is None or std is None:
                raise ValueError("prior minutes mean/std missing")
            mean, std = float(mean), max(float(std), 1.0)
            rng = np.random.default_rng(int(case["seed"]))
            u = (np.arange(n, dtype=np.float64) + rng.random(n)) / float(n)
            rng.shuffle(u)
            out[index] = _truncnorm_quantiles(u, mean, std).astype(np.float32)
            used += 1
            by_artifact[chosen["name"]] += 1
            by_artifact_block[
                f"{chosen['name']}|{case.get('block', 'unknown')}"] += 1
        except Exception as exc:  # noqa: BLE001
            fallback += 1
            if len(errors) < 5:
                errors.append(
                    f"{case['caseKey']}: {type(exc).__name__}: {exc}")
    if errors:
        info["errorsSample"] = errors
    info["usedArtifactCases"] = used
    info["fallbackCases"] = fallback
    info["usedByArtifact"] = dict(sorted(by_artifact.items()))
    info["usedByArtifactByBlock"] = dict(sorted(by_artifact_block.items()))
    info["fitCutoff"] = {
        item["name"]: item["fitCutoff"] for item in usable}
    if used > 0:
        info["source"] = "ii1_prior_artifact"
        info["note"] = (
            "Multi-cutoff II.1 opening-role prior control: for each case the "
            "latest artifact with fitCutoff strictly before the origin date "
            "is resolved via challenger_prior.resolve_prior (use_rookie_pool "
            "for zero-history debuts, return_case for return runs); cases "
            "with no earlier artifact fall back to retained pooled_fixed. "
            "All artifacts were fit on rows strictly before their fitCutoff.")
    return out, info


# ---------------------------------------------------------------------------
# Paired minutes evaluation (shared Task 2 formulas)
# ---------------------------------------------------------------------------


def _minutes_crps(draws, actual):
    """Empirical CRPS via the same sorted-draw identity as fptsCrps."""
    draws = np.asarray(draws, dtype=np.float64)
    actual = np.asarray(actual, dtype=np.float64)
    n_draws = draws.shape[1]
    sorted_draws = np.sort(draws, axis=1)
    first = np.abs(draws - actual[:, None]).mean(axis=1)
    index = np.arange(n_draws, dtype=np.float64)
    second = (sorted_draws * (2.0 * index - n_draws + 1.0)).sum(axis=1) / (
        n_draws * n_draws)
    return first - second


def _arm_case_metrics(draws, actual):
    """Per-case minutes metrics + calibration quantities for one arm."""
    draws = np.asarray(draws, dtype=np.float64)
    actual = np.asarray(actual, dtype=np.float64)
    flat = pe.minutes_flat_metrics(draws, actual)
    out = {
        "minutesCrps": _minutes_crps(draws, actual),
        "minutesMedianMae": np.asarray(flat["minutesMedianMae"], dtype=float),
        "minutesCoverage50": np.asarray(flat["minutesCoverage50"], dtype=float),
        "minutesCoverage80": np.asarray(flat["minutesCoverage80"], dtype=float),
        "minutesWidth50": np.asarray(flat["minutesWidth50"], dtype=float),
        "minutesWidth80": np.asarray(flat["minutesWidth80"], dtype=float),
    }
    n_draws = draws.shape[1]
    less = (draws < actual[:, None]).sum(axis=1)
    equal = (draws == actual[:, None]).sum(axis=1)
    pit = (less + 0.5 * equal) / float(n_draws)
    q05 = np.quantile(draws, 0.05, axis=1)
    q50 = np.quantile(draws, 0.50, axis=1)
    q95 = np.quantile(draws, 0.95, axis=1)
    out.update({
        "pit": pit,
        "meanPit": pit,
        "lowerTailMiss5": (actual < q05).astype(float),
        "upperTailMiss5": (actual > q95).astype(float),
        "predictedMean": draws.mean(axis=1),
        "observedMean": actual,
        "predictedMedian": q50,
        "observedMedian": actual,
    })
    return out


def _aggregate_metrics(case_metrics, mask, weights) -> dict:
    mask = np.asarray(mask, dtype=bool)
    weights = np.asarray(weights, dtype=np.float64)
    if not mask.any():
        return {}
    selected_weights = weights[mask]
    result = {}
    for name in ACCURACY_METRICS:
        if name == "pitCalibrationError":
            continue
        result[name] = pe.weighted_mean(
            case_metrics[name][mask], selected_weights)
    pit = case_metrics["pit"][mask]
    total = float(selected_weights.sum())
    if total > 0:
        bins = np.minimum((pit * 10.0).astype(int), 9)
        histogram = np.bincount(bins, weights=selected_weights, minlength=10)
        fractions = histogram / total
        result["pitCalibrationError"] = float(
            0.5 * np.abs(fractions - 0.1).sum())
        result["pitHistogram"] = [round(float(v), 4) for v in fractions]
    else:
        result["pitCalibrationError"] = None
        result["pitHistogram"] = None
    return result


def _strata_masks(meta) -> dict:
    groups: dict[str, list[int]] = defaultdict(list)
    for index, item in enumerate(meta):
        groups[f"block:{item['block']}"].append(index)
        groups[f"fold:{item['fold']}"].append(index)
        groups[f"lead:lead_{item['leadOffsetDays']}"].append(index)
        groups[f"history_depth:{item['historyBucket']}"].append(index)
        groups[f"held_out_player:"
               f"{'held_out' if item['heldOut'] else 'in_fit_players'}"
               ].append(index)
        groups[f"heldout_depth:"
               f"{'held_out' if item['heldOut'] else 'in_fit_players'}"
               f"|{item['historyBucket']}"].append(index)
        for field in COHORT_FIELDS:
            if item["cohorts"].get(field):
                groups[f"cohort:{field}"].append(index)
        for flag, label in (
                ("missCoreHistory", "core_history"),
                ("missRole", "role_hmm"),
                ("missMatchup", "matchup"),
                ("missQuarter", "quarter_closing"),
                ("missAdvanced", "advanced"),
                ("missSchedule", "schedule"),
                ("missTeamContext", "team_context")):
            groups[f"missing:{label}:"
                   f"{'missing' if item[flag] else 'present'}"].append(index)
    return {key: np.asarray(sorted(value), dtype=np.int64)
            for key, value in sorted(groups.items())}


def _counts(meta, mask) -> dict:
    indices = np.flatnonzero(np.asarray(mask, dtype=bool))
    if not len(indices):
        return {"cases": 0, "distinctOutcomes": 0, "isoWeeks": 0,
                "weightSum": 0.0, "authoritativeCases": 0,
                "authoritativeOutcomes": 0, "authoritativeIsoWeeks": 0,
                "debutAuthoritativeCases": 0,
                "debutAuthoritativeOutcomes": 0}
    authoritative = [meta[i] for i in indices
                     if meta[i]["outcomeState"] == "authoritative_played"]
    return {
        "cases": int(len(indices)),
        "distinctOutcomes": len({meta[i]["playerGameKey"] for i in indices}),
        "isoWeeks": len({pe.iso_week(meta[i]["targetDate"]) for i in indices}),
        "weightSum": float(sum(meta[i]["caseWeight"] for i in indices)),
        "authoritativeCases": len(authoritative),
        "authoritativeOutcomes": len(
            {item["playerGameKey"] for item in authoritative}),
        "authoritativeIsoWeeks": len(
            {pe.iso_week(item["targetDate"]) for item in authoritative}),
        "debutAuthoritativeCases": sum(
            1 for item in authoritative if item["cohorts"].get("debut")),
        "debutAuthoritativeOutcomes": len({
            item["playerGameKey"] for item in authoritative
            if item["cohorts"].get("debut")}),
    }


def _player_cluster_bootstrap(diffs, weights, player_keys, *, replicates,
                              seed, names):
    """Player-cluster block bootstrap with chunked replicate draws.

    Same estimator, seed stream and confidence intervals as the shared
    runner's player-cluster sensitivity, but the replicate draw matrix is
    evaluated in chunks so a 12,000-cluster pooled contrast does not allocate
    a (replicates x clusters x metrics) tensor (~1.2 GB).
    """
    players = sorted(set(str(key) for key in player_keys))
    names = list(names)
    if not players or not names:
        return {"blocks": 0, "seed": int(seed),
                "replicates": int(replicates), "metrics": {}}
    player_index = {player: index for index, player in enumerate(players)}
    indices = np.asarray([player_index[str(key)] for key in player_keys],
                         dtype=np.int64)
    n_players = len(players)
    n_names = len(names)
    weights = np.asarray(weights, dtype=np.float64)
    block_sums = np.zeros((n_players, n_names), dtype=np.float64)
    block_weights = np.zeros(n_players, dtype=np.float64)
    for column, name in enumerate(names):
        np.add.at(block_sums[:, column], indices,
                  np.asarray(diffs[name], dtype=np.float64) * weights)
    np.add.at(block_weights, indices, weights)
    rng = np.random.default_rng(int(seed))
    boot = np.empty((int(replicates), n_names), dtype=np.float64)
    chunk = 100
    done = 0
    while done < int(replicates):
        size = min(chunk, int(replicates) - done)
        draws = rng.integers(0, n_players, size=(size, n_players))
        sampled = block_sums[draws].sum(axis=1)
        sampled_weights = block_weights[draws].sum(axis=1)
        with np.errstate(divide="ignore", invalid="ignore"):
            boot[done:done + size] = sampled / sampled_weights[:, None]
        done += size
    point = block_sums.sum(axis=0) / max(float(block_weights.sum()), 1e-12)
    lower = np.percentile(boot, 2.5, axis=0)
    upper = np.percentile(boot, 97.5, axis=0)
    one_sided = np.percentile(boot, 95.0, axis=0)
    return {
        "blocks": n_players, "seed": int(seed), "replicates": int(replicates),
        "metrics": {
            name: {"point": float(point[index]),
                   "lower95": float(lower[index]),
                   "upper95": float(upper[index]),
                   "upperOneSided95": float(one_sided[index])}
            for index, name in enumerate(names)},
    }


def _contrast_payload(meta, case_metrics, arms, left, right, mask, *,
                      replicates, seed, player_cluster=True) -> dict:
    mask = np.asarray(mask, dtype=bool)
    weights_all = np.asarray([item["caseWeight"] for item in meta],
                             dtype=np.float64)
    indices = np.flatnonzero(mask)
    payload = {"counts": _counts(meta, mask)}
    if len(indices) < 2:
        payload["point"] = {}
        payload["bootstrap"] = None
        payload["leftMetrics"] = {}
        payload["rightMetrics"] = {}
        return payload
    weights = weights_all[indices]
    week_keys = [pe.iso_week(meta[i]["targetDate"]) for i in indices]
    player_keys = [meta[i]["playerGameKey"] for i in indices]
    diffs = {name: case_metrics[left][name][indices]
             - case_metrics[right][name][indices]
             for name in CONTRAST_METRICS}
    payload["point"] = {name: pe.weighted_mean(diffs[name], weights)
                        for name in CONTRAST_METRICS}
    payload["leftMetrics"] = {
        name: pe.weighted_mean(case_metrics[left][name][indices], weights)
        for name in CONTRAST_METRICS}
    payload["rightMetrics"] = {
        name: pe.weighted_mean(case_metrics[right][name][indices], weights)
        for name in CONTRAST_METRICS}
    if len(set(week_keys)) >= 2:
        names = list(CONTRAST_METRICS)
        week = pe._bootstrap_from_design(
            diffs, weights,
            pe._week_design(week_keys, seed=seed, replicates=replicates),
            names=names)
        cluster = _player_cluster_bootstrap(
            diffs, weights, player_keys, replicates=replicates, seed=seed,
            names=names) if len(set(player_keys)) >= 2 else None
        payload["bootstrap"] = {
            "weekBlock": week,
            "playerCluster": cluster,
            "playerClusterIncluded": cluster is not None,
            "seed": int(seed),
            "replicates": int(replicates),
        }
    else:
        payload["bootstrap"] = None
    return payload


def evaluate_minutes(meta, arms_draws, *, arms, control="recent_workload",
                     replicates=BOOTSTRAP_REPLICATES,
                     seed=BOOTSTRAP_SEED) -> dict:
    """Paired minutes evaluation on authoritative played outcomes.

    Mirrors the shared Task 2 formulas (empirical CRPS sorted-draw identity,
    median MAE, central 50/80 coverage and width, case weights, ISO-week
    block bootstrap with player-cluster sensitivity, seed 20261220) and adds
    minutes CRPS, calibration (PIT, tails) and strata.  All forecasts are
    issued for every eligible case, so coverage is over the full cohort; DNP
    and provisional outcomes are excluded from accuracy and never zero-filled.
    """
    meta = list(meta)
    n = len(meta)
    arms = list(arms)
    for arm in arms:
        if arm not in arms_draws:
            raise ValueError(f"missing draws for arm {arm}")
        if np.asarray(arms_draws[arm]).shape != (n, DRAW_COUNT):
            raise ValueError(f"arm {arm} draws shape mismatch")
    weights = np.asarray([item["caseWeight"] for item in meta],
                         dtype=np.float64)
    outcome_states = np.asarray(
        [item["outcomeState"] for item in meta], dtype=object)
    authoritative = outcome_states == "authoritative_played"
    actual = np.asarray(
        [item["actualMinutes"] if item["actualMinutes"] is not None
         else np.nan for item in meta], dtype=np.float64)
    if not np.isfinite(actual[authoritative]).all():
        raise ValueError("non-finite actual minutes on authoritative cases")
    if (actual[authoritative] <= 0).any():
        raise ValueError("authoritative played minutes must be > 0")
    strata = _strata_masks(meta)
    strata_bool = {key: np.isin(np.arange(n), mask)
                   for key, mask in strata.items()}
    auth_positions = np.flatnonzero(authoritative)

    case_metrics: dict[str, dict] = {}
    for arm in arms:
        draws = np.asarray(arms_draws[arm], dtype=np.float64)
        if not np.isfinite(draws).all():
            raise ValueError(f"non-finite minutes draws for arm {arm}")
        if draws.min() < 0.0 or draws.max() > 72.0:
            raise ValueError(f"minutes draws out of contract bounds for {arm}")
        raw = _arm_case_metrics(draws[auth_positions], actual[auth_positions])
        full: dict[str, np.ndarray] = {}
        for name, values in raw.items():
            column = np.full(n, np.nan, dtype=np.float64)
            column[auth_positions] = values
            full[name] = column
        case_metrics[arm] = full

    auth_mask = authoritative
    arm_payloads = {}
    for arm in arms:
        arm_payloads[arm] = {
            "all": _aggregate_metrics(case_metrics[arm], auth_mask, weights),
            "strata": {
                key: {
                    "counts": _counts(meta, strata_bool[key] & auth_mask),
                    "metrics": _aggregate_metrics(
                        case_metrics[arm], strata_bool[key] & auth_mask,
                        weights),
                }
                for key, mask in strata.items()
            },
        }
    contrasts = {}
    for candidate in arms:
        if candidate == control:
            continue
        pair = f"{candidate} - {control}"
        contrasts[pair] = {
            "all": _contrast_payload(
                meta, case_metrics, arms, candidate, control, auth_mask,
                replicates=replicates, seed=seed),
            "strata": {
                key: _contrast_payload(
                    meta, case_metrics, arms, candidate, control,
                    strata_bool[key] & auth_mask,
                    replicates=replicates, seed=seed)
                for key, mask in strata.items()
            },
        }
    outcome_counts = {
        state: int((outcome_states == state).sum())
        for state in ("authoritative_played", "verified_dnp",
                      "provisional_played")}
    debut_mask = np.asarray([item["cohorts"].get("debut") for item in meta],
                            dtype=bool)
    coverage = {
        "cases": n,
        "distinctOutcomes": len({item["playerGameKey"] for item in meta}),
        "isoWeeks": len({pe.iso_week(item["targetDate"]) for item in meta}),
        "outcomeStates": outcome_counts,
        "authoritativePlayedCases": int(authoritative.sum()),
        "authoritativePlayedOutcomes": _counts(meta, auth_mask)[
            "authoritativeOutcomes"],
        "excludedFromAccuracy": {
            "verifiedDnpCases": outcome_counts["verified_dnp"],
            "provisionalPlayedCases": outcome_counts["provisional_played"],
            "rule": ("verified_dnp and provisional_played labels carry no "
                     "actuals; excluded from accuracy, never zero-filled; "
                     "DNP is never treated as a played 0-minute game"),
        },
        "debutCoverage": {
            "eligibleCases": int(debut_mask.sum()),
            "eligibleOutcomes": len({
                item["playerGameKey"] for item in meta
                if item["cohorts"].get("debut")}),
            "authoritativeCases": int((debut_mask & authoritative).sum()),
            "authoritativeOutcomes": _counts(
                meta, debut_mask & authoritative)["authoritativeOutcomes"],
            "forecastAvailableOnEligible": int(debut_mask.sum()),
            "forecastAvailableRateOnEligible": 1.0,
            "forecastAvailableOnAuthoritative": int(
                (debut_mask & authoritative).sum()),
            "forecastAvailableRateOnAuthoritative": 1.0,
            "fallbackRule": ("zero prior played appearances -> pure pooled "
                             "prior; 1-5 -> fixed mixture; all cases issued"),
        },
        "arms": {
            arm: {
                "forecastIssuedCases": n,
                "forecastAvailableOnAuthoritative": int(authoritative.sum()),
                "forecastAvailableRate": 1.0,
                "categories": {"diagnostic": n},
            }
            for arm in arms
        },
    }
    return {
        "schemaVersion": DIAGNOSTIC_SCHEMA,
        "generatedAtUtc": _utc_now(),
        "labels": {
            "retrospective": True,
            "diagnosticOnly": True,
            "activationAllowed": False,
            "note": ("Retrospective diagnostic on already-inspected Task 2 "
                     "blocks; no release claim."),
        },
        "metadata": {
            "arms": arms,
            "controlArm": control,
            "caseCount": n,
            "authoritativeCases": int(authoritative.sum()),
            "authoritativeOutcomes": _counts(meta, auth_mask)[
                "authoritativeOutcomes"],
            "outcomeStates": outcome_counts,
            "isoWeeks": coverage["isoWeeks"],
            "drawCount": DRAW_COUNT,
            "bootstrapSeed": int(seed),
            "bootstrapReplicates": int(replicates),
            "metricFormulas": {
                "minutesCrps": "E|X-y| - 0.5*E|X-X'| (sorted-draw identity, "
                               "same formula as fptsCrps)",
                "minutesMedianMae": "|median(minutes draws) - actual minutes|",
                "coverage": "central 50/80% interval contains actual minutes",
                "meanPit": "mean probability integral transform; 0.5 is "
                           "calibrated",
                "pitCalibrationError": "0.5 * sum |PIT decile share - 0.1|",
                "lowerTailMiss5": "P(actual < q05)",
                "upperTailMiss5": "P(actual > q95)",
            },
        },
        "coverage": coverage,
        "arms": arm_payloads,
        "contrasts": contrasts,
    }


# ---------------------------------------------------------------------------
# Coherent downstream simulator subset (same simulator as Task 2 arms)
# ---------------------------------------------------------------------------


def sequence_minute_grid(draws, rows_used, prior_pool, target_day, team):
    """Quarter-grid rows/weights for the shared simulator from head draws.

    Mirrors ``online_role_eval._minute_grid`` (0.5-minute grid through 48.0
    plus overtime points 50/52/55/58, one template row per grid point) but
    places the mass at the empirical distribution of the sequence head's
    draws instead of a normal around an EWMA mean.
    """
    from . import online_role_eval as oe

    pool_rows = list(((prior_pool or {}).get("pools") or {}).get(
        None, {}).get("rows") or [])
    templates = oe._templates(rows_used, pool_rows)
    if not templates:
        return [], []
    grid = np.concatenate([np.arange(0.5, 48.0 + 0.5, 0.5),
                           np.array([50.0, 52.0, 55.0, 58.0])])
    values = np.clip(np.asarray(draws, dtype=float), grid[0], grid[-1])
    nearest = np.abs(values[:, None] - grid[None, :]).argmin(axis=1)
    mass = np.bincount(nearest, minlength=len(grid)).astype(float)
    mass /= mass.sum()
    shape_cache = [oe._quarter_shape(template.get("quarter"))
                   for template in templates]
    target = _date(target_day)
    k = len(templates)
    rows = []
    weights = []
    for point, probability in zip(grid, mass):
        if probability <= 1e-9:
            continue
        for template, base in zip(templates, shape_cache):
            row = oe._safe_template_row(
                template, minutes=float(point), target_day=target, team=team)
            regulation = min(float(point), 48.0)
            overtime = max(0.0, float(point) - 48.0)
            if regulation > 0:
                share = base / base.sum()
                seconds = [float(share[i] * regulation * 60.0)
                           for i in range(4)]
            else:
                seconds = [0.0, 0.0, 0.0, 0.0]
            seconds.append(float(overtime * 60.0))
            row["quarter"] = [
                {"seconds": round(seconds[i], 3), "attempts": [0, 0, 0],
                 "makes": [0, 0, 0]}
                for i in range(5)
            ]
            rows.append(row)
            weights.append(float(probability) / k)
    weights = np.asarray(weights, dtype=float)
    weights /= weights.sum()
    return rows, [float(v) for v in weights]


def simulate_sequence_case(seq: SequenceData, prior_pool, draws, *,
                           case) -> dict:
    """Run the Task 2 coherent simulator with the sequence minutes grid."""
    from . import online_role_eval as oe

    target = str(case["targetDate"])
    team = case.get("team")
    player_id = str(case["playerId"])
    rows_used = seq.history_rows(player_id, case["origin"])
    base = oe.build_recent_profile(rows_used, target, team, prior_pool,
                                   RECENT_PARAMS)
    if base is None:
        raise RuntimeError(
            f"no recent-workload profile template for {case.get('caseKey')}")
    rows, weights = sequence_minute_grid(draws, rows_used, prior_pool, target,
                                         team)
    if not rows:
        raise RuntimeError(
            f"empty sequence minute grid for {case.get('caseKey')}")
    profile = dict(base)
    profile["quarterRows"] = rows
    profile["quarterWeights"] = weights
    profile["quarterGames"] = len(rows)
    profile["quarterMinutes"] = round(float(sum(
        sum(cell.get("seconds", 0.0) for cell in row["quarter"]) / 60.0
        for row in rows)), 1)
    metadata = dict(profile.get("onlineRoleMetadata") or {})
    metadata.update({
        "mHat": round(float(np.mean(draws)), 4),
        "sigma": round(float(np.std(draws)), 4),
        "sequenceGrid": True,
        "sequenceGridPoints": len(rows),
    })
    profile["onlineRoleMetadata"] = metadata
    result = oe.simulate_profile(
        profile, player_id=player_id, team=team,
        game={"gameId": str(case["gameId"]), "targetDate": target},
        weights=oe.PRIMARY_WEIGHTS, seed=int(case["seed"]))
    fpts = np.asarray(result["_draws"], dtype=np.float64)
    minutes = np.asarray(result["_minutesDraws"], dtype=np.float64)
    lines = list((result.get("_research") or {}).get("lines") or [])
    checks = {
        "draws": int(len(fpts)),
        "finiteFpts": bool(np.isfinite(fpts).all()),
        "finiteMinutes": bool(np.isfinite(minutes).all()),
        "minutesInContractBounds": bool(
            minutes.min() >= 0.0 and minutes.max() <= 72.0),
        "lines": int(len(lines)),
    }
    if lines:
        rescored = np.asarray(oe.fast_score_lines(lines, oe.PRIMARY_WEIGHTS),
                              dtype=np.float64)
        line_minutes = np.asarray([float(line.get("min") or 0.0)
                                   for line in lines], dtype=np.float64)
        checks["fptsRescoreMaxAbsDiff"] = float(
            np.max(np.abs(rescored - fpts))) if len(rescored) == len(fpts) \
            else None
        checks["lineMinutesMaxAbsDiff"] = float(
            np.max(np.abs(line_minutes - minutes))) \
            if len(line_minutes) == len(minutes) else None
        checks["fptsRescoreCoherent"] = bool(
            checks["fptsRescoreMaxAbsDiff"] is not None
            and checks["fptsRescoreMaxAbsDiff"] <= 1e-6)
        checks["lineMinutesCoherent"] = bool(
            checks["lineMinutesMaxAbsDiff"] is not None
            and checks["lineMinutesMaxAbsDiff"] <= 1e-2)
        # Stat identities on every simulated line.
        bad = 0
        for line in lines:
            if not (0 <= line.get("fgm", 0) <= line.get("fga", 0)
                    and 0 <= line.get("fg3m", 0) <= line.get("fg3a", 0)
                    and line.get("fg3m", 0) <= line.get("fgm", 0)
                    and 0 <= line.get("ftm", 0) <= line.get("fta", 0)
                    and line.get("pts") == (
                        2 * (line.get("fgm", 0) - line.get("fg3m", 0))
                        + 3 * line.get("fg3m", 0) + line.get("ftm", 0))):
                bad += 1
        checks["statIdentityViolations"] = bad
    return {"fpts": fpts, "minutes": minutes, "checks": checks,
            "profileMetadata": metadata}


def _largest_remainder(total: int, sizes: dict, order: list) -> dict:
    """Allocate ``total`` proportionally to ``sizes`` with deterministic ties."""
    population = sum(sizes.values())
    if population <= 0 or total <= 0:
        return {key: 0 for key in sizes}
    total = min(total, population)
    raw = {key: total * sizes[key] / population for key in order}
    base = {key: int(math.floor(raw[key])) for key in order}
    left = total - sum(base.values())
    ranked = sorted(order, key=lambda key: (-(raw[key] - base[key]), key))
    for key in ranked[:left]:
        base[key] += 1
    return base


def _extent_over_cases(arrays) -> dict:
    """Min/max/count over a sequence of per-case value arrays (all cases).

    Regression guard for the review F1 defect where the coherent-subset
    ranges were taken from the first case only: every case's array contributes
    to the minimum and maximum.
    """
    low = None
    high = None
    count = 0
    for values in arrays:
        arr = np.asarray(values, dtype=np.float64)
        if arr.size == 0:
            continue
        current_low = float(arr.min())
        current_high = float(arr.max())
        low = current_low if low is None else min(low, current_low)
        high = current_high if high is None else max(high, current_high)
        count += int(arr.size)
    return {"min": low, "max": high, "count": count}


def _extent_from_array(values) -> dict:
    """Min/max/count for a single (cases x draws) array via the same path."""
    return _extent_over_cases([values])


def select_coherent_subset(meta, *, total=1200, seed=SUBSET_SEED) -> tuple:
    """Deterministic bounded subset for the coherent FPTS simulator."""
    authoritative = [i for i, item in enumerate(meta)
                     if item["outcomeState"] == "authoritative_played"]
    debut = [i for i in authoritative if meta[i]["cohorts"].get("debut")]
    non_debut = [i for i in authoritative
                 if not meta[i]["cohorts"].get("debut")]
    remaining = max(0, int(total) - len(debut))
    by_block: dict[str, list[int]] = defaultdict(list)
    for index in non_debut:
        by_block[meta[index]["block"]].append(index)
    for block in by_block:
        by_block[block].sort(key=lambda index: hashlib.sha256(
            f"{seed}|{meta[index]['caseKey']}".encode()).hexdigest())
    order = sorted(by_block)
    sizes = {block: len(by_block[block]) for block in order}
    allocation = _largest_remainder(remaining, sizes, order)
    selected = list(debut)
    for block in order:
        selected.extend(by_block[block][:allocation[block]])
    selected.sort(key=lambda index: (meta[index]["targetDate"],
                                     meta[index]["caseKey"]))
    counts = Counter(meta[index]["block"] for index in selected)
    return selected, {
        "seed": seed,
        "targetCases": int(total),
        "selectedCases": len(selected),
        "debutCases": len(debut),
        "nonDebutAllocation": allocation,
        "selectedByBlock": dict(sorted(counts.items())),
        "selectionRule": (
            "all authoritative played debut cases in the diagnostic blocks + "
            "deterministic sha256-ranked non-debut authoritative played cases "
            "proportionally across forecast blocks"),
    }


def _fold_fit_cutoff_for_case(meta_item) -> str:
    if meta_item["fold"] == FOLDS[0]["name"]:
        return FOLDS[0]["fitCutoff"]
    return FOLDS[1]["fitCutoff"]


# ---------------------------------------------------------------------------
# Tables
# ---------------------------------------------------------------------------


def _fmt(value, digits=4) -> str:
    if value is None:
        return "n/a"
    if isinstance(value, float):
        if math.isnan(value):
            return "n/a"
        return f"{value:.{digits}f}"
    return str(value)


def _contrast_cell(payload, name, digits=4) -> str:
    if not payload or not payload.get("point"):
        return "n/a"
    point = payload["point"].get(name)
    if point is None:
        return "n/a"
    boot = payload.get("bootstrap")
    if not boot:
        return f"{point:+.{digits}f}"
    metrics = (boot.get("weekBlock") or {}).get("metrics") or {}
    item = metrics.get(name) or {}
    return (f"{point:+.{digits}f} "
            f"[{item.get('lower95', float('nan')):+.{digits}f}, "
            f"{item.get('upper95', float('nan')):+.{digits}f}]")


METRIC_LABELS = (
    ("minutesCrps", "Min CRPS", 4),
    ("minutesMedianMae", "Med MAE", 3),
    ("minutesCoverage50", "Cov50", 3),
    ("minutesCoverage80", "Cov80", 3),
    ("minutesWidth50", "W50", 3),
    ("minutesWidth80", "W80", 3),
    ("meanPit", "Mean PIT", 3),
    ("pitCalibrationError", "PIT cal err", 3),
    ("lowerTailMiss5", "Low tail 5%", 3),
    ("upperTailMiss5", "High tail 5%", 3),
)


def _arm_row(arm, metrics) -> str:
    cells = [arm]
    for name, _label, digits in METRIC_LABELS:
        cells.append(_fmt(metrics.get(name), digits))
    return "| " + " | ".join(cells) + " |"


def render_minutes_tables(result: dict) -> str:
    """Markdown tables for the minutes diagnostic."""
    lines: list[str] = []
    add = lines.append
    arms = result["metadata"]["arms"]
    control = result["metadata"]["controlArm"]
    coverage = result["coverage"]
    add("# Part II.8 sequence minutes diagnostic — tables")
    add("")
    add(f"Generated {result['generatedAtUtc']}; retrospective diagnostic on "
        "already-inspected Task 2 blocks; `activationAllowed=false`.")
    add("")
    add(f"- Forecast cases: {coverage['cases']:,} "
        f"({coverage['distinctOutcomes']:,} distinct outcomes, "
        f"{coverage['isoWeeks']} ISO weeks); outcome states "
        f"{coverage['outcomeStates']}.")
    add(f"- Accuracy sample: authoritative played "
        f"{result['metadata']['authoritativeCases']:,} cases / "
        f"{result['metadata']['authoritativeOutcomes']:,} outcomes; "
        "verified DNP and provisional played are excluded from accuracy and "
        "never zero-filled.")
    add(f"- Debut coverage: {coverage['debutCoverage']}")
    add("")
    add("## Overall authoritative played metrics (case-weighted)")
    add("")
    add("| Arm | " + " | ".join(label for _n, label, _d in METRIC_LABELS) + " |")
    add("| --- | " + " | ".join("---:" for _ in METRIC_LABELS) + " |")
    for arm in arms:
        add(_arm_row(arm, result["arms"][arm]["all"]))
    add("")
    add("## Paired contrasts (left minus right; negative CRPS/MAE is better; "
        "week-block 95% CI)")
    add("")
    add("| Contrast | Min CRPS | Med MAE | Cov50 | Cov80 | W50 | W80 |")
    add("| --- | ---: | ---: | ---: | ---: | ---: | ---: |")
    for pair, payload in result["contrasts"].items():
        allp = payload["all"]
        add("| " + pair + " | " + " | ".join([
            _contrast_cell(allp, "minutesCrps"),
            _contrast_cell(allp, "minutesMedianMae"),
            _contrast_cell(allp, "minutesCoverage50"),
            _contrast_cell(allp, "minutesCoverage80"),
            _contrast_cell(allp, "minutesWidth50"),
            _contrast_cell(allp, "minutesWidth80"),
        ]) + " |")
    add("")
    add("## By block")
    add("")
    for block in sorted({key.split(":", 1)[1] for key in
                         result["arms"][arms[0]]["strata"]
                         if key.startswith("block:")}):
        key = f"block:{block}"
        add(f"### {block}")
        add("")
        add("| Arm | " + " | ".join(label for _n, label, _d in METRIC_LABELS) + " |")
        add("| --- | " + " | ".join("---:" for _n, _l, _d in METRIC_LABELS) + " |")
        for arm in arms:
            add(_arm_row(arm, result["arms"][arm]["strata"][key]["metrics"]))
        counts = result["arms"][arms[0]]["strata"][key]["counts"]
        add("")
        add(f"Counts: {counts['cases']:,} cases, {counts['distinctOutcomes']:,} "
            f"outcomes, authoritative {counts['authoritativeCases']:,} cases / "
            f"{counts['authoritativeOutcomes']:,} outcomes, "
            f"{counts['isoWeeks']} ISO weeks.")
        for pair, payload in result["contrasts"].items():
            add(f"- **{pair}**: Min CRPS {_contrast_cell(payload['strata'][key], 'minutesCrps')}, "
                f"Med MAE {_contrast_cell(payload['strata'][key], 'minutesMedianMae')}")
        add("")
    add("## By history depth (autoritative played)")
    add("")
    depth_keys = [f"history_depth:{b}" for b in
                  ("0_debut", "1_5_early", "6_20", "21_plus")]
    add("| Depth | Cases / outcomes | Arm | Min CRPS | Med MAE | Cov50 | Cov80 | Mean PIT |")
    add("| --- | --- | --- | ---: | ---: | ---: | ---: | ---: |")
    for key in depth_keys:
        for arm in arms:
            payload = result["arms"][arm]["strata"][key]
            counts = payload["counts"]
            metrics = payload["metrics"]
            add(f"| {key.split(':', 1)[1]} | {counts['authoritativeCases']} / "
                f"{counts['authoritativeOutcomes']} | {arm} | "
                f"{_fmt(metrics.get('minutesCrps'))} | "
                f"{_fmt(metrics.get('minutesMedianMae'), 3)} | "
                f"{_fmt(metrics.get('minutesCoverage50'), 3)} | "
                f"{_fmt(metrics.get('minutesCoverage80'), 3)} | "
                f"{_fmt(metrics.get('meanPit'), 3)} |")
    add("")
    for pair, payload in result["contrasts"].items():
        cells = []
        for key in depth_keys:
            cells.append(f"{key.split(':', 1)[1]}: CRPS "
                         f"{_contrast_cell(payload['strata'][key], 'minutesCrps')}, "
                         f"MAE {_contrast_cell(payload['strata'][key], 'minutesMedianMae')}")
        add(f"- **{pair}** — " + "; ".join(cells))
    add("")
    add("## Held-out player control")
    add("")
    add("| Slice | Cases / outcomes | Arm | Min CRPS | Med MAE | Cov50 | Cov80 | Mean PIT |")
    add("| --- | --- | --- | ---: | ---: | ---: | ---: | ---: |")
    for slice_name in ("held_out", "in_fit_players"):
        key = f"held_out_player:{slice_name}"
        for arm in arms:
            payload = result["arms"][arm]["strata"][key]
            counts = payload["counts"]
            metrics = payload["metrics"]
            add(f"| {slice_name} | {counts['authoritativeCases']} / "
                f"{counts['authoritativeOutcomes']} | {arm} | "
                f"{_fmt(metrics.get('minutesCrps'))} | "
                f"{_fmt(metrics.get('minutesMedianMae'), 3)} | "
                f"{_fmt(metrics.get('minutesCoverage50'), 3)} | "
                f"{_fmt(metrics.get('minutesCoverage80'), 3)} | "
                f"{_fmt(metrics.get('meanPit'), 3)} |")
    add("")
    for pair, payload in result["contrasts"].items():
        cells = []
        for slice_name in ("held_out", "in_fit_players"):
            key = f"held_out_player:{slice_name}"
            cells.append(
                f"{slice_name}: CRPS "
                f"{_contrast_cell(payload['strata'][key], 'minutesCrps')}, "
                f"MAE {_contrast_cell(payload['strata'][key], 'minutesMedianMae')}")
        add(f"- **{pair}** — " + "; ".join(cells))
    add("")
    add("### Held-out players by history depth (cold-start disclosure)")
    add("")
    add("| Slice | Depth | Cases / outcomes | Arm | Min CRPS | Med MAE | Cov50 | Cov80 | Mean PIT |")
    add("| --- | --- | --- | --- | ---: | ---: | ---: | ---: | ---: |")
    for slice_name in ("held_out", "in_fit_players"):
        for depth in ("0_debut", "1_5_early", "6_20", "21_plus"):
            key = f"heldout_depth:{slice_name}|{depth}"
            if key not in result["arms"][arms[0]]["strata"]:
                continue
            for arm in arms:
                payload = result["arms"][arm]["strata"][key]
                counts = payload["counts"]
                if not counts["authoritativeCases"]:
                    continue
                metrics = payload["metrics"]
                add(f"| {slice_name} | {depth} | "
                    f"{counts['authoritativeCases']} / "
                    f"{counts['authoritativeOutcomes']} | {arm} | "
                    f"{_fmt(metrics.get('minutesCrps'))} | "
                    f"{_fmt(metrics.get('minutesMedianMae'), 3)} | "
                    f"{_fmt(metrics.get('minutesCoverage50'), 3)} | "
                    f"{_fmt(metrics.get('minutesCoverage80'), 3)} | "
                    f"{_fmt(metrics.get('meanPit'), 3)} |")
    add("")
    for pair, payload in result["contrasts"].items():
        cells = []
        for slice_name in ("held_out", "in_fit_players"):
            for depth in ("0_debut", "1_5_early", "6_20", "21_plus"):
                key = f"heldout_depth:{slice_name}|{depth}"
                if key not in payload["strata"]:
                    continue
                item = payload["strata"][key]
                cells.append(
                    f"{slice_name}|{depth} n="
                    f"{item['counts']['authoritativeCases']}: CRPS "
                    f"{_contrast_cell(item, 'minutesCrps')}, MAE "
                    f"{_contrast_cell(item, 'minutesMedianMae')}")
        add(f"- **{pair}** — " + "; ".join(cells))
    add("")
    add("## Cohort slices (authoritative played; cases / outcomes)")
    add("")
    add("| Cohort | Cases / outcomes | Arm | Min CRPS | Med MAE | Cov50 | Cov80 | Mean PIT |")
    add("| --- | --- | --- | ---: | ---: | ---: | ---: | ---: |")
    for field in COHORT_FIELDS:
        key = f"cohort:{field}"
        if key not in result["arms"][arms[0]]["strata"]:
            continue
        for arm in arms:
            payload = result["arms"][arm]["strata"][key]
            counts = payload["counts"]
            metrics = payload["metrics"]
            if not counts["authoritativeCases"]:
                continue
            add(f"| {field} | {counts['authoritativeCases']} / "
                f"{counts['authoritativeOutcomes']} | {arm} | "
                f"{_fmt(metrics.get('minutesCrps'))} | "
                f"{_fmt(metrics.get('minutesMedianMae'), 3)} | "
                f"{_fmt(metrics.get('minutesCoverage50'), 3)} | "
                f"{_fmt(metrics.get('minutesCoverage80'), 3)} | "
                f"{_fmt(metrics.get('meanPit'), 3)} |")
    add("")
    for pair, payload in result["contrasts"].items():
        add(f"- **{pair}** — " + "; ".join(
            f"{field}: CRPS "
            f"{_contrast_cell(payload['strata'][f'cohort:{field}'], 'minutesCrps')}, "
            f"MAE {_contrast_cell(payload['strata'][f'cohort:{field}'], 'minutesMedianMae')}"
            for field in COHORT_FIELDS
            if f"cohort:{field}" in result["arms"][arms[0]]["strata"]))
    add("")
    add("## Missing-covariate slices (authoritative played)")
    add("")
    add("| Group | State | Cases | Arm | Min CRPS | Med MAE | Cov50 | Cov80 |")
    add("| --- | --- | ---: | --- | ---: | ---: | ---: | ---: |")
    for label in ("core_history", "role_hmm", "matchup", "quarter_closing",
                  "advanced", "schedule", "team_context"):
        for state in ("missing", "present"):
            key = f"missing:{label}:{state}"
            if key not in result["arms"][arms[0]]["strata"]:
                continue
            for arm in arms:
                payload = result["arms"][arm]["strata"][key]
                counts = payload["counts"]
                metrics = payload["metrics"]
                if not counts["authoritativeCases"]:
                    continue
                add(f"| {label} | {state} | {counts['authoritativeCases']} | "
                    f"{arm} | {_fmt(metrics.get('minutesCrps'))} | "
                    f"{_fmt(metrics.get('minutesMedianMae'), 3)} | "
                    f"{_fmt(metrics.get('minutesCoverage50'), 3)} | "
                    f"{_fmt(metrics.get('minutesCoverage80'), 3)} |")
    add("")
    add("## Calibration details (PIT deciles; uniform = 0.10 each)")
    add("")
    add("| Arm | Slice | " + " | ".join(f"d{i}" for i in range(10)) + " | cal err |")
    add("| --- | --- | " + " | ".join("---:" for _ in range(10)) + " | ---: |")
    for arm in arms:
        for label, metrics in (
                ("all", result["arms"][arm]["all"]),
                *((block.split(":", 1)[1],
                   result["arms"][arm]["strata"][block]["metrics"])
                  for block in result["arms"][arm]["strata"]
                  if block.startswith("block:"))):
            hist = metrics.get("pitHistogram") or [None] * 10
            add(f"| {arm} | {label} | "
                + " | ".join(_fmt(v, 3) for v in hist)
                + f" | {_fmt(metrics.get('pitCalibrationError'), 3)} |")
    add("")
    return "\n".join(lines) + "\n"


# ---------------------------------------------------------------------------
# Diagnostic runner
# ---------------------------------------------------------------------------


def _hash_sample_indices(cases, cap, seed) -> list[int]:
    """Deterministic bounded subset (smoke runs only)."""
    if cap is None or cap >= len(cases):
        return list(range(len(cases)))
    ranked = sorted(
        range(len(cases)),
        key=lambda index: hashlib.sha256(
            f"{seed}|{cases[index].get('caseKey')}".encode()).hexdigest())
    return sorted(ranked[:int(cap)])


def _settings() -> dict:
    return {
        "schemaVersion": SETTINGS_SCHEMA,
        "declaredAtUtc": None,
        "status": "predeclared before scoring the diagnostic blocks",
        "model": {
            "version": MODEL_VERSION,
            "featureContract": FEATURE_CONTRACT,
            "architecture": (
                "global panel one-step-ahead minutes model: player lagged "
                "minutes sequence + as-of dataset covariates + missingness "
                "indicators -> bounded quantile-function distributional head "
                "(HistGradientBoosting quantile regressors over [0.5, 58])"),
            "features": {
                "datasetOriginKnownColumns": list(DATASET_COLUMNS),
                "dateCutoffSequenceColumns": list(SEQ_COLUMNS),
                "missingnessIndicators": list(MISSING_COLUMNS),
                "excluded": [
                    "known_status_*/status_reported/status_override "
                    "(injury status: Task 2 common configuration excludes it; "
                    "archived editions have non-strict observation times)",
                    "any outcome/actual/future column"],
                "historyRule": (
                    "played appearances with date <= origin_date - 1 day; DNP "
                    "rows are excluded from the minutes sequence and targets "
                    "and only encode missed-team-game / return-run / rest "
                    "context"),
            },
            "head": {
                "quantiles": list(QUANTILES),
                "bounds": [MINUTES_MIN, MINUTES_MAX],
                "monotone": "cumulative maximum across sorted quantile knots",
                "sampling": "case-seeded randomized stratified quantiles, 320 draws",
                "params": dict(HEAD_PARAMS),
            },
            "fallback": {
                "rule": ("lambda = 1/(1+n_prior) for n_prior <= 5; pure pooled "
                         "prior at n_prior == 0 (unseen/debut); 0 for n_prior > 5"),
                "priorSource": (
                    "fit-fold block prior: rookiePool for n_prior == 0, league "
                    "pool otherwise; F1=confirmation.pkl (fit 2026-01-09), "
                    "F2=final_validation.pkl (fit 2026-10-14); both fit at or "
                    "before the earliest forecast origin; truncated normal on "
                    "[0.5, 58]"),
                "k0": FALLBACK_K0,
                "maxPriorGames": FALLBACK_MAX_PRIOR_GAMES,
            },
        },
        "folds": [dict(fold) for fold in FOLDS],
        "heldOutPlayerSlice": {
            "rule": (f"sha256('{HOLDOUT_SEED}|<playerId>')[:8] % "
                     f"{HOLDOUT_MOD} == 0"),
            "ruleApplication": (
                "applied to the 669 case-label players in the 116,325 "
                "scored-block cases: 142 held out (21.2%; 676 appearance "
                "players would give 144, 7 have no scored cases); all-block "
                "slice 23,715 cases / 9,690 authoritative / 3,230 outcomes / "
                "53 authoritative debuts; diagnostic forecast slice 17,841 "
                "cases / 7,476 authoritative / 2,492 outcomes"),
            "usage": ("excluded from every fold's fit rows; forecast like any "
                      "other case; reported as a separate held-out control "
                      "slice against the controls, including held-out by "
                      "history depth for the cold-start disclosure"),
        },
        "controls": {
            "recent_workload": (
                "retained Task 2 recent_workload minutes draws (320 aligned "
                "draws, same case seed) via the shared envelope"),
            "ii1_prior": (
                "II.1 comparable-player opening-role prior artifact "
                "(challenger_prior.resolve_prior): per case the latest "
                "artifact from prior-artifact.json / priors/*.json whose "
                "fitCutoff date is strictly before the origin date, with "
                "use_rookie_pool for zero-history debuts and return_case for "
                "return runs; retained Task 2 pooled_fixed minutes draws are "
                "the per-case fallback when no earlier artifact exists"),
        },
        "evaluation": {
            "primary": ("paired minutes evaluation on authoritative played "
                        "outcomes: CRPS, median MAE, 50/80 coverage and width, "
                        "calibration (PIT deciles, mean PIT, tails), slices by "
                        "block/fold/lead/history depth/held-out/cohorts/"
                        "missingness"),
            "coverage": ("all eligible cases; verified DNP and provisional "
                         "played count only in coverage and are never "
                         "zero-filled; debut coverage over the full eligible "
                         "debut cohort"),
            "pairedContrasts": (
                "left minus right; negative CRPS/MAE better; ISO-week block "
                "bootstrap 2,000 reps seed 20261220 with player-cluster "
                "sensitivity"),
            "fptsSecondary": (
                "bounded coherent-simulator subset (<=1,500 cases/arm): the "
                "sequence minute grid replaces the EWMA normal grid in the "
                "same Task 2 profile/simulator; controls = retained "
                "recent_workload and pooled_fixed draws; contract store with "
                "320 aligned draws, provenance retrospective_diagnostic"),
        },
        "sampleMinima": {
            "diagnosticOnly": True,
            "note": ("descriptive diagnostic; no release decision follows; "
                     "debut authoritative sample is small (204 cases / 100 "
                     "outcomes across diagnostic blocks) and is descriptive"),
        },
        "decisionRule": (
            "descriptive only: report paired minutes scores, calibration, "
            "debut coverage, cold starts, held-out slice and missing "
            "covariates; FPTS considered only after minutes; no gate for "
            "release can be met by a retrospective diagnostic"),
    }


def run_diagnostic(*, output_dir=EVIDENCE_DIR, db_path=TASK2_DB,
                   labels_path=TASK2_LABELS, priors_dir=TASK2_PRIORS_DIR,
                   ii1_prior_path=II1_PRIOR_PATH,
                   ii1_priors_dir=II1_PRIORS_DIR, smoke=False,
                   fpts_cases=1200, bootstrap_replicates=BOOTSTRAP_REPLICATES,
                   save_fits=True) -> dict:
    """Run the bounded retrospective rolling-origin minutes diagnostic."""
    import resource

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    started = time.time()
    run_log: dict = {"phases": {}}

    def _rss_mb() -> float:
        try:
            for line in open("/proc/self/status", encoding="utf-8"):
                if line.startswith("VmRSS:"):
                    return round(int(line.split()[1]) / 1024.0, 1)
        except OSError:
            pass
        return 0.0

    run_log["rssMb"] = {}

    def phase(name):
        run_log["phases"][name] = round(time.time() - started, 3)
        run_log["rssMb"][name] = _rss_mb()

    settings = _settings()
    settings["declaredAtUtc"] = _utc_now()
    if smoke:
        settings["smoke"] = True
        settings["note"] = "SMOKE RUN ONLY: bounded subsets, not evidence"
        fpts_cases = min(int(fpts_cases), 40)
    settings_path = output_dir / "diagnostic-settings.json"
    _write_json(settings_path, settings)
    phase("write_settings")

    seq = SequenceData(db_path)
    priors = {}
    for name in ("confirmation", "final_validation", "diagnostic"):
        path = Path(priors_dir) / f"{name}.pkl"
        if not path.exists():
            raise FileNotFoundError(f"block prior missing: {path}")
        with open(path, "rb") as handle:
            priors[name] = pickle.load(handle)

    # -- fit phase: authoritative played rows of development + confirmation ---
    loader_verification = verify_light_loader(
        seq, blocks=["confirmation"], limit=(40 if smoke else 120))
    phase("loader_verification")
    caseset_fit = load_light_cases(blocks=["development", "confirmation"])
    fit_cases_all = [case for case in caseset_fit.cases
                     if case.get("outcomeState") == "authoritative_played"]
    if smoke:
        fit_cases_all = [fit_cases_all[i] for i in _hash_sample_indices(
            fit_cases_all, 1200, "part-2-task-8-smoke-fit")]
    X_fit, _rows_fit = build_design(caseset_fit, seq, fit_cases_all)
    fit_meta = [{
        "caseKey": case["caseKey"],
        "playerId": str(case["playerId"]),
        "playerGameKey": case["playerGameKey"],
        "block": str(case["block"]),
        "targetDate": str(case["targetDate"]),
        "origin": str(case["origin"]),
        "caseWeight": float(case.get("caseWeight") or 0.0),
        "actualMinutes": float(case["actualMinutes"]),
        "heldOut": _is_held_out(case["playerId"]),
    } for case in fit_cases_all]
    del caseset_fit
    gc.collect()
    phase("fit_design")

    y_all = np.asarray([item["actualMinutes"] for item in fit_meta],
                       dtype=np.float64)
    w_all = np.asarray([item["caseWeight"] for item in fit_meta],
                       dtype=np.float64)
    if not np.isfinite(y_all).all() or (y_all <= 0).any():
        raise ValueError("fit targets must be finite played minutes > 0")
    fit_blocks = np.asarray([item["block"] for item in fit_meta], dtype=object)
    fit_targets = np.asarray([item["targetDate"] for item in fit_meta],
                             dtype=object)
    fit_held = np.asarray([item["heldOut"] for item in fit_meta], dtype=bool)
    models: dict[str, dict] = {}
    fit_summaries: dict[str, dict] = {}
    fit_dir = output_dir / "fit-artifacts"
    if save_fits:
        fit_dir.mkdir(parents=True, exist_ok=True)
    for fold in FOLDS:
        blocks = set(fold["fitBlocks"])
        mask = np.asarray([
            (item["block"] in blocks)
            and item["targetDate"] <= fold["fitTargetEnd"]
            and not item["heldOut"]
            for item in fit_meta], dtype=bool)
        indices = np.flatnonzero(mask)
        if smoke and len(indices) > 900:
            ranked = sorted(
                (int(i) for i in indices),
                key=lambda i: hashlib.sha256(
                    f"part-2-task-8-smoke-fold|{fit_meta[i]['caseKey']}".encode()
                ).hexdigest())
            indices = np.asarray(sorted(ranked[:900]), dtype=np.int64)
        X_fold = X_fit[indices]
        y_fold = y_all[indices]
        w_fold = w_all[indices]
        model = fit_sequence_model(X_fold, y_fold, w_fold)
        models[fold["name"]] = model
        fit_outcomes = len({fit_meta[int(i)]["playerGameKey"]
                            for i in indices})
        fit_digest = _sha256_bytes("\n".join(sorted(
            fit_meta[int(i)]["caseKey"] for i in indices)).encode())
        fit_summary = {
            "fold": fold["name"],
            "fitBlocks": list(fold["fitBlocks"]),
            "fitTargetEnd": fold["fitTargetEnd"],
            "fitCutoff": fold["fitCutoff"],
            "fitRows": int(len(indices)),
            "fitOutcomes": fit_outcomes,
            "fitPlayers": len({fit_meta[int(i)]["playerId"] for i in indices}),
            "heldOutPlayersExcluded": True,
            "fitRowKeysDigest": fit_digest,
            "fitSeconds": model["fitSeconds"],
            "targetMinutesMean": round(float(y_fold.mean()), 4),
            "targetMinutesMedian": round(float(np.median(y_fold)), 4),
            "targetMinutesStd": round(float(y_fold.std()), 4),
            "params": model["params"],
            "quantiles": model["quantiles"],
        }
        fit_artifact_path = None
        if save_fits:
            fit_artifact_path = fit_dir / f"{fold['name']}.pkl"
            with open(fit_artifact_path, "wb") as handle:
                pickle.dump({
                    "fold": fold["name"], "fitCutoff": fold["fitCutoff"],
                    "fitDigest": fit_digest, "quantiles": model["quantiles"],
                    "params": model["params"], "models": model["models"],
                }, handle, protocol=pickle.HIGHEST_PROTOCOL)
            fit_summary["fitArtifact"] = str(fit_artifact_path)
            fit_summary["fitArtifactSha256"] = _sha256_file(fit_artifact_path)
            fit_summary["fitArtifactBytes"] = fit_artifact_path.stat().st_size
        fit_summaries[fold["name"]] = fit_summary
    del X_fit, fit_cases_all, fit_meta
    gc.collect()
    phase("fit")

    # -- forecast phase: all cases of the three diagnostic blocks ------------
    forecast_blocks = ["confirmation", "final_validation", "diagnostic_repeat"]
    caseset_diag = load_light_cases(blocks=forecast_blocks)
    cases_all = list(caseset_diag.cases)
    if smoke:
        chosen: list[int] = []
        per_block = {"confirmation": 250, "final_validation": 200,
                     "diagnostic_repeat": 100}
        for block in forecast_blocks:
            block_indices = [i for i, case in enumerate(cases_all)
                             if case.get("block") == block]
            subset = _hash_sample_indices(
                [cases_all[i] for i in block_indices], per_block[block],
                f"part-2-task-8-smoke-{block}")
            chosen.extend(block_indices[i] for i in subset)
        cases = [cases_all[i] for i in sorted(chosen)]
    else:
        cases = cases_all
    X_diag, rows_diag = build_design(caseset_diag, seq, cases)
    meta = build_case_meta(caseset_diag, cases, X_diag)
    n_cases = len(meta)
    subset_indices, subset_info = select_coherent_subset(
        meta, total=fpts_cases)
    subset_cases = {meta[index]["caseKey"]:
                    caseset_diag.record_case(cases[index])
                    for index in subset_indices}
    subset_outcomes = {meta[index]["playerGameKey"]:
                       caseset_diag.outcome_for(cases[index])
                       for index in subset_indices}
    env_source_hashes = dict(caseset_diag.source_hashes)
    legacy = {case["caseKey"]: case["legacyCaseId"]
              for case in caseset_diag.cases}
    expected_predictions = _recorded_source_hashes().get("predictions_npz")
    if expected_predictions and \
            _sha256_file(TASK2_PREDICTIONS) != expected_predictions:
        raise pc.ContractError(
            [f"retained predictions hash mismatch: {TASK2_PREDICTIONS}"],
            kind="envelope")
    retained = pe.RetainedPredictions(
        TASK2_PREDICTIONS, ["recent_workload", "pooled_fixed"], legacy)
    del caseset_diag, cases_all, cases
    gc.collect()
    phase("forecast_design")

    # -- control draws from retained Task 2 predictions ---------------------
    control_minutes: dict[str, np.ndarray] = {}
    subset_retained: dict[str, dict] = {}
    for arm in ("recent_workload", "pooled_fixed"):
        payload = retained._load_arm(arm)
        index_array = np.full(n_cases, -1, dtype=np.int64)
        for index, item in enumerate(meta):
            legacy = retained.legacy_case_ids.get(item["caseKey"])
            if legacy is not None and legacy in retained._index:
                index_array[index] = retained._index[legacy]
        if (index_array < 0).any():
            raise RuntimeError(
                f"retained {arm} missing case rows for "
                f"{int((index_array < 0).sum())} cases")
        present = np.asarray(payload["present"][index_array], dtype=bool)
        if not present.all():
            raise RuntimeError(
                f"retained {arm} has {int((~present).sum())} unavailable rows")
        control_minutes[arm] = np.asarray(
            payload["minutes"][index_array], dtype=np.float32)
        subset_retained[arm] = {
            "minutes": np.asarray(
                payload["minutes"][index_array[subset_indices]],
                dtype=np.float64),
            "fpts": np.asarray(
                payload["fpts"][index_array[subset_indices]],
                dtype=np.float64),
        }
        retained._arm_cache.pop(arm, None)
        del payload
        gc.collect()
    del retained
    gc.collect()
    phase("controls")

    # -- candidate head predictions and bounded fallback draws ---------------
    fold_name = np.asarray([item["fold"] for item in meta], dtype=object)
    qmat = np.empty((n_cases, len(QUANTILES)), dtype=np.float32)
    for fold in FOLDS:
        mask = fold_name == fold["name"]
        if mask.any():
            qmat[mask] = predict_quantiles(models[fold["name"]], X_diag[mask])
    block_priors = []
    for item in meta:
        if item["block"] == "confirmation":
            block_priors.append(priors["confirmation"])
        elif item["block"] == "final_validation":
            block_priors.append(priors["final_validation"])
        else:
            block_priors.append(priors["diagnostic"])
    n_prior = np.asarray([item["nPrior"] for item in meta], dtype=np.int64)
    # Case seeds are prepared 64-bit hashes; keep Python ints so the full
    # unsigned range is accepted by numpy's default_rng.
    seeds = [int(item["seed"]) for item in meta]
    candidate_minutes = sample_minutes_draws(
        qmat, block_priors=block_priors, n_prior=n_prior, seeds=seeds,
        n=DRAW_COUNT)
    if not np.isfinite(candidate_minutes).all():
        raise RuntimeError("non-finite candidate minutes draws")
    candidate_hash = _sha256_bytes(np.ascontiguousarray(
        candidate_minutes, dtype=np.float32).tobytes())
    fallback_counts = Counter()
    for value in n_prior:
        lam = _fallback_weight(int(value))
        if lam >= 1.0:
            fallback_counts["pure_pooled_prior_debut"] += 1
        elif lam > 0.0:
            fallback_counts["mixture_prior_thin_1_5"] += 1
        else:
            fallback_counts["model_only_6_plus"] += 1
    phase("candidate_draws")

    # -- II.1 prior control --------------------------------------------------
    ii1_minutes, ii1_info = build_ii1_prior_minutes(
        meta, fallback_minutes=control_minutes["pooled_fixed"],
        artifact_path=ii1_prior_path, artifact_dir=ii1_priors_dir,
        n=DRAW_COUNT)
    arms = ["sequence", "recent_workload", "ii1_prior"]
    arms_draws = {
        "sequence": candidate_minutes,
        "recent_workload": control_minutes["recent_workload"],
        "ii1_prior": ii1_minutes,
    }
    minutes_result = evaluate_minutes(
        meta, arms_draws, arms=arms, control="recent_workload",
        replicates=int(bootstrap_replicates), seed=BOOTSTRAP_SEED)
    minutes_result["ii1PriorControl"] = ii1_info
    minutes_result["fallbackUsage"] = {
        "countsByCase": dict(sorted(fallback_counts.items())),
        "nPriorZeroCases": int((n_prior == 0).sum()),
        "nPriorThinCases": int(((n_prior >= 1) & (n_prior <= 5)).sum()),
        "nPriorEstablishedCases": int((n_prior >= 6).sum()),
        "rule": ("zero-history: pure pooled prior; 1-5: fixed mixture "
                 "1/(1+n); 6+: model only"),
    }
    minutes_result["featureContract"] = {
        "featureCount": len(FEATURE_NAMES),
        "datasetColumns": len(DATASET_COLUMNS),
        "sequenceColumns": len(SEQ_COLUMNS),
        "missingnessIndicators": len(MISSING_COLUMNS),
    }
    minutes_result["candidateForecastSha256"] = candidate_hash
    minutes_result["folds"] = {
        name: {key: value for key, value in summary.items()
               if key not in ("params", "quantiles")}
        for name, summary in fit_summaries.items()}
    phase("minutes_eval")

    # -- bounded coherent FPTS subset ----------------------------------------
    coherence = {
        "cases": 0, "failures": [], "fptsRescoreCoherent": 0,
        "lineMinutesCoherent": 0, "statIdentityViolations": 0,
        "rangeScope": "all coherent subset cases, 320 draws each",
        "minutesMin": None, "minutesMax": None, "fptsMin": None,
        "fptsMax": None, "examples": [],
    }
    sim_fpts_list = []
    sim_minutes_list = []
    for position, index in enumerate(subset_indices):
        item = meta[index]
        case = subset_cases[item["caseKey"]]
        block = item["block"]
        prior_pool = priors["confirmation" if block == "confirmation"
                            else ("final_validation" if block ==
                                  "final_validation" else "diagnostic")]
        try:
            simulation = simulate_sequence_case(
                seq, prior_pool, candidate_minutes[index], case=case)
        except Exception as exc:  # noqa: BLE001 - record explicit failure
            coherence["failures"].append(
                f"{item['caseKey']}: {type(exc).__name__}: {exc}")
            continue
        checks = simulation["checks"]
        coherence["cases"] += 1
        coherence["fptsRescoreCoherent"] += int(
            bool(checks.get("fptsRescoreCoherent")))
        coherence["lineMinutesCoherent"] += int(
            bool(checks.get("lineMinutesCoherent")))
        coherence["statIdentityViolations"] += int(
            checks.get("statIdentityViolations") or 0)
        if len(coherence["examples"]) < 5:
            coherence["examples"].append({
                "caseKey": item["caseKey"],
                "draws": checks.get("draws"),
                "fptsRescoreMaxAbsDiff": checks.get("fptsRescoreMaxAbsDiff"),
                "lineMinutesMaxAbsDiff": checks.get("lineMinutesMaxAbsDiff"),
                "mHat": simulation["profileMetadata"].get("mHat"),
                "sigma": simulation["profileMetadata"].get("sigma"),
            })
        sim_fpts_list.append(simulation["fpts"])
        sim_minutes_list.append(simulation["minutes"])
        if (position + 1) % 100 == 0:
            del simulation
            gc.collect()
    if len(sim_fpts_list) != len(subset_indices):
        raise RuntimeError(
            f"coherent simulation failed for "
            f"{len(subset_indices) - len(sim_fpts_list)} subset cases: "
            f"{coherence['failures'][:3]}")
    # Aggregate value ranges over ALL coherent subset cases (not the first).
    subset_ranges = {
        "scope": (f"all {len(sim_minutes_list)} coherent subset cases, 320 "
                  "draws each; minutes are bounded [0.5, 58]; FPTS is not "
                  "capped and can be negative"),
        "sequence": {
            "headMinutes": _extent_from_array(
                candidate_minutes[subset_indices]),
            "coherentMinutes": _extent_over_cases(sim_minutes_list),
            "fpts": _extent_over_cases(sim_fpts_list),
        },
        "recent_workload": {
            "minutes": _extent_from_array(
                subset_retained["recent_workload"]["minutes"]),
            "fpts": _extent_from_array(
                subset_retained["recent_workload"]["fpts"]),
        },
        "pooled_prior": {
            "minutes": _extent_from_array(
                subset_retained["pooled_fixed"]["minutes"]),
            "fpts": _extent_from_array(
                subset_retained["pooled_fixed"]["fpts"]),
        },
    }
    coherence["minutesMin"] = subset_ranges["sequence"][
        "coherentMinutes"]["min"]
    coherence["minutesMax"] = subset_ranges["sequence"][
        "coherentMinutes"]["max"]
    coherence["fptsMin"] = subset_ranges["sequence"]["fpts"]["min"]
    coherence["fptsMax"] = subset_ranges["sequence"]["fpts"]["max"]
    phase("coherent_sim")

    # -- contract store + shared runner scorecard ----------------------------
    store_dir = output_dir / "diagnostic-store"
    scorecard_dir = output_dir / "fpts-scorecard"
    store_arms = ["sequence", "recent_workload", "pooled_prior"]
    fit_digest_combined = _sha256_json({
        name: summary["fitRowKeysDigest"]
        for name, summary in fit_summaries.items()})
    source_hashes_for_manifest = dict(env_source_hashes)
    source_hashes_for_manifest["task2_source_db"] = _sha256_file(db_path)
    for name in ("confirmation", "final_validation", "diagnostic"):
        path = Path(priors_dir) / f"{name}.pkl"
        if path.exists():
            source_hashes_for_manifest[f"prior_{name}"] = _sha256_file(path)
    manifest = pe.retrospective_manifest(
        store_arms,
        protocol_id="prospective-challenger-diagnostic",
        name="Part II.8 shared sequence minutes benchmark",
        version=1,
        artifact_versions={
            "sequence": f"{MODEL_VERSION}:{fit_digest_combined[:16]}",
            "recent_workload": "task2-retained:recent_workload",
            "pooled_prior": "task2-retained:pooled_fixed",
        },
        source_hashes=source_hashes_for_manifest,
        fit_hashes={
            "sequence": {
                "sha256": fit_digest_combined,
                "cutoffUtc": FOLDS[1]["fitCutoff"],
                "folds": {
                    name: {"sha256": summary["fitRowKeysDigest"],
                           "cutoffUtc": summary["fitCutoff"],
                           "fitRows": summary["fitRows"]}
                    for name, summary in fit_summaries.items()},
            },
            "recent_workload": {
                "sha256": _sha256_json({"arm": "recent_workload",
                                        "source": "task2-retained"}),
                "cutoffUtc": FOLDS[0]["fitCutoff"],
            },
            "pooled_prior": {
                "sha256": _sha256_json({"arm": "pooled_fixed",
                                        "source": "task2-retained"}),
                "cutoffUtc": FOLDS[0]["fitCutoff"],
            },
        })
    if store_dir.exists():
        for path in sorted(store_dir.iterdir()):
            if path.is_file():
                path.unlink()
    records = []
    for position, index in enumerate(subset_indices):
        item = meta[index]
        case = subset_cases[item["caseKey"]]
        origin = str(case["origin"])
        recent_minutes = subset_retained["recent_workload"]["minutes"][position]
        recent_fpts = subset_retained["recent_workload"]["fpts"][position]
        pooled_minutes = subset_retained["pooled_fixed"]["minutes"][position]
        pooled_fpts = subset_retained["pooled_fixed"]["fpts"][position]
        records.append(pe.build_retrospective_record(
            manifest, case, "sequence", sim_fpts_list[position],
            sim_minutes_list[position],
            model_version=MODEL_VERSION,
            source="model/challenger_sequence.py",
            fit_cutoff=_fold_fit_cutoff_for_case(item),
            extra_provenance={
                "featureContract": FEATURE_CONTRACT,
                "fold": item["fold"],
                "historyRule": "played appearances date <= origin_date - 1 day",
                "coherentSimulator": (
                    "online_role_eval.build_recent_profile + "
                    "sequence_minute_grid + online_role_eval.simulate_profile"),
                "caseFitCutoff": _fold_fit_cutoff_for_case(item),
                "caseOrigin": origin,
            }))
        records.append(pe.build_retrospective_record(
            manifest, case, "recent_workload", recent_fpts, recent_minutes,
            model_version="task2-retained-recent_workload",
            source="task2-retained-predictions",
            extra_provenance={"retainedArm": "recent_workload"}))
        records.append(pe.build_retrospective_record(
            manifest, case, "pooled_prior", pooled_fpts, pooled_minutes,
            model_version="task2-retained-pooled_fixed",
            source="task2-retained-predictions",
            extra_provenance={"retainedArm": "pooled_fixed"}))
    append_result = pc.append_forecast_records(
        store_dir, records, manifest=manifest)
    store_cases = [subset_cases[meta[index]["caseKey"]]
                   for index in subset_indices]
    scorecard = pe.evaluate_store(
        store_dir, store_cases, subset_outcomes,
        control_arm="recent_workload",
        candidate_arms=["sequence", "pooled_prior"])
    scorecard_written = pe.write_scorecard(scorecard, directory=scorecard_dir)
    phase("store_scorecard")

    # -- coherent subset minutes CRPS (descriptive) --------------------------
    subset_meta = [meta[index] for index in subset_indices]
    subset_auth = np.asarray([item["outcomeState"] == "authoritative_played"
                              for item in subset_meta], dtype=bool)
    subset_actual = np.asarray([item["actualMinutes"] for item in subset_meta],
                               dtype=np.float64)
    subset_minutes = {
        "sequence_coherent": np.asarray(sim_minutes_list, dtype=np.float64),
        "sequence_head": np.asarray(
            candidate_minutes[subset_indices], dtype=np.float64),
        "recent_workload": np.asarray(
            subset_retained["recent_workload"]["minutes"], dtype=np.float64),
        "pooled_prior": np.asarray(
            subset_retained["pooled_fixed"]["minutes"], dtype=np.float64),
    }
    coherent_minutes = {}
    for arm, draws in subset_minutes.items():
        metrics = _arm_case_metrics(draws[subset_auth], subset_actual[subset_auth])
        weights = np.asarray([item["caseWeight"] for item in subset_meta],
                             dtype=np.float64)[subset_auth]
        coherent_minutes[arm] = {
            "cases": int(subset_auth.sum()),
            "metrics": _aggregate_metrics(metrics, np.ones(
                int(subset_auth.sum()), dtype=bool), weights),
        }
    phase("coherent_minutes_eval")

    # -- write artifacts ------------------------------------------------------
    subset_payload = {
        "schemaVersion": "part2-task8-sequence-fpts-subset-1",
        "generatedAtUtc": _utc_now(),
        "selection": subset_info,
        "caseKeys": [meta[index]["caseKey"] for index in subset_indices],
        "caseKeysSha256": _sha256_bytes("\n".join(
            meta[index]["caseKey"] for index in subset_indices).encode()),
        "outcomes": len({meta[index]["playerGameKey"]
                         for index in subset_indices}),
        "outcomeStates": dict(Counter(meta[index]["outcomeState"]
                                      for index in subset_indices)),
        "cohorts": {field: sum(1 for index in subset_indices
                               if meta[index]["cohorts"].get(field))
                    for field in COHORT_FIELDS},
        "historyDepths": dict(Counter(meta[index]["historyBucket"]
                                      for index in subset_indices)),
        "heldOutCases": sum(1 for index in subset_indices
                            if meta[index]["heldOut"]),
        "coherence": coherence,
        "coherentMinutes": coherent_minutes,
        "subsetRanges": subset_ranges,
        "storeArms": store_arms,
        "manifestSha256": pc.manifest_sha256(manifest),
    }
    subset_path = output_dir / "fpts-subset.json"
    _write_json(subset_path, subset_payload)
    minutes_payload = dict(minutes_result)
    minutes_payload["generatedAtUtc"] = _utc_now()
    minutes_payload["labels"] = {
        "retrospective": True, "diagnosticOnly": True,
        "activationAllowed": False,
        "note": ("Rolling-origin retrospective diagnostic on already-inspected "
                 "Task 2 blocks; fit blocks labelled development; forecast "
                 "blocks labelled diagnostic; no release claim."),
    }
    minutes_payload["folds"] = {
        name: {key: value for key, value in summary.items()
               if key not in ("params", "quantiles")}
        for name, summary in fit_summaries.items()}
    minutes_payload["ii1PriorControl"] = ii1_info
    minutes_payload["coherentSubset"] = {
        "cases": len(subset_indices),
        "selection": subset_info["selectionRule"],
        "coherence": coherence,
        "coherentMinutes": coherent_minutes,
        "ranges": subset_ranges,
        "store": str(store_dir),
        "scorecard": str(scorecard_dir / "scorecard.json"),
    }
    minutes_path = output_dir / "minutes-diagnostic.json"
    _write_json(minutes_path, minutes_payload)
    tables_path = output_dir / "minutes-tables.md"
    tables_path.write_text(render_minutes_tables(minutes_payload),
                           encoding="utf-8")
    phase("write_minutes")

    peak_rss_mb = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0
    elapsed = time.time() - started
    run_summary = {
        "schemaVersion": RUN_SCHEMA,
        "generatedAtUtc": _utc_now(),
        "smoke": bool(smoke),
        "elapsedSeconds": round(elapsed, 2),
        "peakRssMb": round(peak_rss_mb, 1),
        "budget": {"computeMinutesMax": 25, "peakRssMbMax": 2500,
                   "fitRowsMax": 60000},
        "budgetChecks": {
            "fitRows": {name: summary["fitRows"] for name, summary in
                        fit_summaries.items()},
            "fitRowsWithinBudget": all(
                summary["fitRows"] <= 60000
                for summary in fit_summaries.values()),
            "computeWithinBudget": elapsed <= 25 * 60,
            "peakRssWithinBudget": peak_rss_mb <= 2500,
        },
        "phasesSeconds": run_log["phases"],
        "rssMbByPhase": run_log["rssMb"],
        "fit": fit_summaries,
        "coverage": {
            "forecastCases": n_cases,
            "authoritativePlayedCases": int(sum(
                1 for item in meta
                if item["outcomeState"] == "authoritative_played")),
            "authoritativePlayedOutcomes": len({
                item["playerGameKey"] for item in meta
                if item["outcomeState"] == "authoritative_played"}),
            "outcomeStates": dict(Counter(item["outcomeState"]
                                          for item in meta)),
            "debutEligibleCases": sum(1 for item in meta
                                      if item["cohorts"].get("debut")),
            "debutAuthoritativeCases": sum(
                1 for item in meta
                if item["cohorts"].get("debut")
                and item["outcomeState"] == "authoritative_played"),
            "heldOutCases": sum(1 for item in meta if item["heldOut"]),
            "heldOutAuthoritativeCases": sum(
                1 for item in meta if item["heldOut"]
                and item["outcomeState"] == "authoritative_played"),
        },
        "loaderVerification": loader_verification,
        "candidateForecastSha256": candidate_hash,
        "ii1PriorControl": ii1_info,
        "coherentSubset": {
            "cases": len(subset_indices),
            "coherence": coherence,
            "ranges": subset_ranges,
            "storeRecords": len(records),
            "storeAppend": {
                key: append_result.get(key) for key in
                ("appended", "replayed", "skipped", "total")
                if key in append_result},
            "scorecardPath": str(scorecard_dir / "scorecard.json"),
            "scorecardSha256": (_sha256_file(scorecard_dir / "scorecard.json")
                                if (scorecard_dir / "scorecard.json").exists()
                                else None),
            "storeManifestSha256": pc.manifest_sha256(manifest),
        },
        "sourceHashes": {
            "task2SourceDb": _sha256_file(db_path),
            "caseLabels": _sha256_file(labels_path),
            "envelopeSources": env_source_hashes,
            **{f"prior_{name}": _sha256_file(Path(priors_dir) / f"{name}.pkl")
               for name in ("confirmation", "final_validation", "diagnostic")},
        },
        "modelSource": {
            "model/challenger_sequence.py": _sha256_file(Path(__file__)),
        },
        "artifacts": {
            "settings": str(settings_path),
            "minutesDiagnostic": str(minutes_path),
            "minutesTables": str(tables_path),
            "fptsSubset": str(subset_path),
            "store": str(store_dir),
            "scorecard": str(scorecard_dir),
        },
        "labels": {
            "retrospective": True, "diagnosticOnly": True,
            "activationAllowed": False,
        },
        "smokeWarning": ("SMOKE RUN ONLY: bounded subsets, not evidence"
                         if smoke else None),
    }
    run_path = output_dir / "diagnostic-run.json"
    _write_json(run_path, run_summary)
    # Final artifact hash manifest.
    artifacts = {}
    for path in sorted(output_dir.rglob("*")):
        if path.is_file() and path.name != "hashes.json":
            artifacts[str(path.relative_to(output_dir))] = {
                "sha256": _sha256_file(path), "bytes": path.stat().st_size}
    hashes = {
        "schemaVersion": "part2-task8-hashes-1",
        "generatedAtUtc": _utc_now(),
        "task": "Part II.8 shared sequence minutes benchmark",
        "smoke": bool(smoke),
        "artifacts": artifacts,
        "sources": {
            "task2SourceDb": {"path": str(db_path),
                              "sha256": _sha256_file(db_path)},
            "caseLabels": {"path": str(labels_path),
                           "sha256": _sha256_file(labels_path)},
            "datasetManifest": {"path": str(TASK2_MANIFEST),
                                "sha256": _sha256_file(TASK2_MANIFEST)},
            "retainedPredictions": {"path": str(TASK2_PREDICTIONS),
                                    "sha256": _sha256_file(TASK2_PREDICTIONS)},
            "ii1PriorArtifact": {
                "path": str(ii1_prior_path),
                "present": Path(ii1_prior_path).exists(),
                "sha256": (_sha256_file(ii1_prior_path)
                           if Path(ii1_prior_path).exists() else None),
            },
        },
        "modelSource": {
            "model/challenger_sequence.py": _sha256_file(Path(__file__)),
        },
    }
    _write_json(output_dir / "hashes.json", hashes)
    return {"outputDir": str(output_dir), "run": run_summary,
            "minutes": minutes_payload, "hashes": hashes}


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(
        prog="python -m model.challenger_sequence",
        description="Part II.8 shared sequence minutes benchmark "
                    "(inventory + compact model + bounded diagnostic)")
    sub = parser.add_subparsers(dest="command", required=True)
    inventory_parser = sub.add_parser(
        "inventory", help="Write the Step 1 coverage/provenance inventory")
    inventory_parser.add_argument("--output-dir", default=str(EVIDENCE_DIR))
    inventory_parser.add_argument("--db", default=str(TASK2_DB))
    inventory_parser.add_argument("--main-db", default=str(MAIN_DB))
    inventory_parser.add_argument("--capture-db", default=str(CAPTURE_DB))
    inventory_parser.add_argument("--labels", default=str(TASK2_LABELS))
    diagnose_parser = sub.add_parser(
        "diagnose", help="Run the bounded retrospective rolling-origin "
                         "diagnostic")
    diagnose_parser.add_argument("--output-dir", default=str(EVIDENCE_DIR))
    diagnose_parser.add_argument("--db", default=str(TASK2_DB))
    diagnose_parser.add_argument("--labels", default=str(TASK2_LABELS))
    diagnose_parser.add_argument("--priors-dir", default=str(TASK2_PRIORS_DIR))
    diagnose_parser.add_argument("--ii1-prior", default=str(II1_PRIOR_PATH))
    diagnose_parser.add_argument("--ii1-priors-dir",
                                 default=str(II1_PRIORS_DIR))
    diagnose_parser.add_argument("--fpts-cases", type=int, default=1200)
    diagnose_parser.add_argument("--bootstrap-reps", type=int,
                                 default=BOOTSTRAP_REPLICATES)
    diagnose_parser.add_argument("--smoke", action="store_true",
                                 help="bounded subsets only; NOT evidence")
    diagnose_parser.add_argument("--no-save-fits", action="store_true")
    args = parser.parse_args(argv)
    if args.command == "inventory":
        result = write_inventory(
            output_dir=args.output_dir, db_path=args.db, main_db=args.main_db,
            capture_db=args.capture_db, labels_path=args.labels)
        inventory = result["inventory"]
        print(json.dumps({
            "inventory": result["inventoryPath"],
            "markdown": result["markdownPath"],
            "feasible": inventory["feasibility"]["sufficientLegalInput"],
            "blocker": inventory["feasibility"]["blocker"],
            "fitRows": inventory["computeAndMemory"]["fitRows"],
            "forecastCases": inventory["computeAndMemory"]["forecastCases"],
            "sourceHashes": inventory["sources"]["sourceHashes"],
        }, indent=1))
        return 0
    result = run_diagnostic(
        output_dir=args.output_dir, db_path=args.db,
        labels_path=args.labels, priors_dir=args.priors_dir,
        ii1_prior_path=args.ii1_prior,
        ii1_priors_dir=args.ii1_priors_dir, smoke=args.smoke,
        fpts_cases=args.fpts_cases,
        bootstrap_replicates=args.bootstrap_reps,
        save_fits=not args.no_save_fits)
    run = result["run"]
    print(json.dumps({
        "outputDir": result["outputDir"],
        "smoke": run["smoke"],
        "elapsedSeconds": run["elapsedSeconds"],
        "peakRssMb": run["peakRssMb"],
        "fitRows": {name: summary["fitRows"]
                    for name, summary in run["fit"].items()},
        "coverage": run["coverage"],
        "candidateForecastSha256": run["candidateForecastSha256"],
        "ii1PriorControl": run["ii1PriorControl"],
        "coherentSubsetCases": run["coherentSubset"]["cases"],
        "coherence": {key: value for key, value in
                      run["coherentSubset"]["coherence"].items()
                      if key != "examples"},
        "budgetChecks": run["budgetChecks"],
    }, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
