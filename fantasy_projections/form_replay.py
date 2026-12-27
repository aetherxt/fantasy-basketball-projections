"""Part I task 1: production-equivalent form-signal replay and audit harness.

This module is isolated from the default refresh and Lock-In paths.  It never
writes to the supplied database and never changes default forecasts, Lock-In
odds, scoring, availability or release flags.  Its rolling origins rebuild the
regular refresh's point-in-time evidence (revision-aware appearances, team
matchup history, role HMM/priors, closing inputs, strictly earlier calibration,
count-model flags, scoring bonuses and seeded draws), and exposes injectable
hooks so Part I task 5 and tasks 2–3 can supply canonical origin/schedule/
decision resolution without an independent partition.

The frozen predeclaration is
``implementation/part-1-task-1-predeclaration-20261219-180746.md``.
Run from a temporary copy of the database, for example::

    python3 -m fantasy_projections.form_replay \
        --db "$scratch"/p1-t1-db.sqlite3 \
        --blocks retrospective_audit \
        --output "$scratch"/p1-t1-replay.json
"""
from __future__ import annotations

import argparse
import copy
import hashlib
import json
import math
import sqlite3
import sys
from collections import Counter, defaultdict
from datetime import date, datetime, timedelta, timezone
from pathlib import Path

import numpy as np

from . import calibration, closing as closing_model, final_resolution, form, game_sets, lock_in, model, prospective_sample, replay_origin, replay_targets, schedule as schedule_model, service, weekly, weekly_validation
from .context import TeamHistory

PREDECLARATION_PATH = "implementation/part-1-task-1-predeclaration-20261219-180746.md"
PREDECLARATION_SHA256 = "4d7474c54149644c774c82daab94b85c2b4b54edc0a7379677e3cbc163f5c966"
PREDECLARATION_TIMESTAMP = "2026-12-19T18:07:46Z"

BURN_IN_CUTOFF = "2026-10-01"
DEVELOPMENT_START, DEVELOPMENT_END = "2026-10-01", "2026-11-30"
AUDIT_START, AUDIT_END = "2026-12-01", "2026-12-15"
HOLDOUT_START, HOLDOUT_END = "2026-12-16", "2026-12-31"

BLOCK_RANGES = {
    "development": (DEVELOPMENT_START, DEVELOPMENT_END),
    "retrospective_audit": (AUDIT_START, AUDIT_END),
    "retrospective_not_untouched": (AUDIT_START, AUDIT_END),
    "primary_untouched_holdout": (HOLDOUT_START, HOLDOUT_END),
}

ARMS = ("deployedProduction", "formPriorRole", "formCurrentRole", "formUpdatedEfficiency")
FORM_ARMS = ("formPriorRole", "formCurrentRole", "formUpdatedEfficiency")
CANDIDATE_ARMS = FORM_ARMS

FORECAST_DRAWS = 200
SCENARIO_DRAWS = 200
INTERVAL_DRAWS = 250
# The historical weekly-event replay uses the exact independent product
# empirical CDF for multi-game weeks (no Monte Carlo weekly path draws).  The
# constant is retained (zero) for report/config compatibility.
WEEKLY_PATH_DRAWS = 0
THRESHOLD_QUANTILES = (0.50, 0.75, 0.85, 0.90)
REFERENCE_SCORE_TO_BEAT = 22.0
MIN_PRIOR_PLAYED_APPEARANCES = 8
MAX_CASES_PER_DATE = 80
BOOTSTRAP_RESAMPLES = 2000
BOOTSTRAP_SEED = 20261219
WEEKLY_ROLE_CORRELATION = 0.40

MIN_GAME_CASES = 200
MIN_GAME_PLAYERS = 30
MIN_GAME_BLOCKS = 2
MIN_GAME_CASES_PER_BLOCK = 40
MIN_UPDATED_CASES = 50
MIN_UPDATED_PLAYERS = 10
MIN_UPDATED_BLOCKS = 2
MIN_WEEKLY_CASES = 100
MIN_WEEKLY_PLAYERS = 30
MIN_WEEKLY_BLOCKS = 2
MIN_SINGLE_GAME_CASES = 25

CRPS_IMPROVEMENT = -0.005
BRIER_IMPROVEMENT = -0.001
WEEKLY_BRIER_IMPROVEMENT = -0.002
REFERENCE_BRIER_TOLERANCE = 0.001
MEDIAN_ERROR_TOLERANCE = 0.05
MEAN_WIDTH50_TOLERANCE = 0.20
MEAN_WIDTH80_TOLERANCE = 0.25
COVERAGE50_MIN = 0.45
COVERAGE80_MIN = 0.75
COVERAGE_DELTA_TOLERANCE = 0.02
UPDATED_CRPS_TOLERANCE = 0.005
UPDATED_BRIER_TOLERANCE = 0.001
WEEKLY_CRPS_WORSENING_TOLERANCE = 0.005

OUTCOME_INSUFFICIENT = "INSUFFICIENT_SAMPLE_OR_UNTOUCHED_HOLDOUT_UNAVAILABLE"
OUTCOME_FAILED = "FAILED_GATE"
OUTCOME_PASSED = "PASSED_GATE"
INSUFFICIENT_UPDATED = "INSUFFICIENT_SAMPLE_UPDATED_EFFICIENCY"
INSUFFICIENT_WEEKLY = "INSUFFICIENT_SAMPLE_WEEKLY"
INSUFFICIENT_PROSPECTIVE = "INSUFFICIENT_PROSPECTIVE_EVIDENCE"

DEFAULT_RESOLVER = "local_rolling_origin_builder"
DNP_STATUSES = lock_in.DNP_STATUSES


# ---------------------------------------------------------------------------
# Small helpers


def _date(value):
    return value if isinstance(value, date) else date.fromisoformat(str(value)[:10])


def _date_text(value):
    return _date(value).isoformat()


def _norm_ts(value):
    if value is None or str(value).strip() == "":
        return ""
    text = str(value).strip()
    if len(text) == 10:
        parsed = datetime.fromisoformat(text).replace(tzinfo=timezone.utc)
    else:
        parsed = datetime.fromisoformat(text.replace("Z", "+00:00"))
    if parsed.tzinfo is None:
        parsed = parsed.replace(tzinfo=timezone.utc)
    return parsed.astimezone(timezone.utc).isoformat(timespec="microseconds")


def _parse_ts(value):
    parsed = datetime.fromisoformat(str(value).strip().replace("Z", "+00:00"))
    if parsed.tzinfo is None:
        parsed = parsed.replace(tzinfo=timezone.utc)
    return parsed.astimezone(timezone.utc)


def _finite_number(value):
    if isinstance(value, bool) or value is None:
        return None
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return number if math.isfinite(number) else None


def _score_row(row, weights):
    """Authoritative row score via the shared verified target-label adapter.

    Provisional (unverified required discipline), DNP/nonappearance, pending,
    corrupt, future/expired or otherwise non-authoritative rows return
    ``None``.  Diagnostic values remain available through
    ``_score_row_diagnostic`` / ``replay_targets.resolve_target_label``.
    """
    return replay_targets.score_row_authoritative(row, weights)


def _score_row_diagnostic(row, weights, **kwargs):
    return replay_targets.resolve_target_label(
        source_row=row, scoring_weights=weights,
        grade_cutoff=kwargs.get("grade_cutoff"),
        row_known_from=kwargs.get("row_known_from"),
        availability=kwargs.get("availability"),
        completion_check=kwargs.get("completion_check"),
        source=kwargs.get("source"))


def _default_grade_cutoff_info(db, schedule=None, explicit=None):
    return replay_targets.default_grade_cutoff(
        db, schedule=schedule, explicit=explicit)


def _schedule_membership_verified(schedule, issue_time):
    """Whether schedule membership/grouping is origin-known and verified.

    Explicit ``resolution.strictPointInTime`` wins (used by the Task 5
    schedule resolver).  Synthetic/test schedules that carry a parseable
    ``knownFrom <= issue`` without an explicit false flag are treated as
    origin-known for contract tests; missing/unparseable/future known-from or
    explicit strictPointInTime=False remains diagnostic.
    """
    if not isinstance(schedule, dict) or not schedule.get("available", True):
        return False, "SCHEDULE_METADATA_UNAVAILABLE"
    resolution = schedule.get("resolution") or {}
    if "strictPointInTime" in resolution:
        verified = bool(resolution.get("strictPointInTime"))
        reason = None if verified else (
            (resolution.get("approximations") or ["UNVERIFIED_SCHEDULE_MEMBERSHIP"])[0])
        return verified, reason
    known = (schedule.get("knownFrom")
             or resolution.get("savedScheduleKnownFrom")
             or resolution.get("scheduleRevisionKnownFrom"))
    if not known:
        return False, "UNVERIFIED_SCHEDULE_MEMBERSHIP"
    try:
        if _parse_ts(known) > _parse_ts(issue_time):
            return False, "SCHEDULE_KNOWN_AFTER_ORIGIN"
    except (TypeError, ValueError):
        return False, "SCHEDULE_KNOWN_FROM_UNPARSEABLE"
    if schedule.get("postponedOrRescheduleUnresolved"):
        return False, "UNVERIFIED_RESCHEDULE_MEMBERSHIP"
    return True, None


def _norm_draws(values, n):
    if values is None:
        return None
    try:
        array = np.asarray(values, dtype=float)
    except (TypeError, ValueError):
        return None
    if array.ndim != 1 or not len(array) or not np.all(np.isfinite(array)):
        return None
    if len(array) == 1 and float(array[0]) == 0.0 and n > 1:
        return np.zeros(n, dtype=float)
    if len(array) != n:
        return None
    return array


def _seed_int(*parts):
    """First 16 hex digits of SHA-256 over colon-joined parts."""
    text = ":".join(str(part) for part in parts)
    return int(hashlib.sha256(text.encode()).hexdigest()[:16], 16)


def case_seed(league, player_id, game_id, issue_time, scoring_version):
    return _seed_int("part1-task1-seed", league, player_id, game_id, issue_time, scoring_version)


def week_seed(league, player_id, week, scoring_version):
    return _seed_int("part1-task1-week", league, player_id, week, scoring_version)


def case_selection_digest(player_id, game_id, issue_time):
    text = f"part1-task1-case:{player_id}:{game_id}:{issue_time}"
    return hashlib.sha256(text.encode()).hexdigest()


def player_game_case_id(player_id, game_id, target_date, issue_time, scoring_version):
    return f"pg:{player_id}:{game_id}:{target_date}:{issue_time}:{scoring_version}"


def weekly_case_id(player_id, week, issue_time, scoring_version):
    return f"wk:{player_id}:{week}:{issue_time}:{scoring_version}"


def evidence_block_for_date(day):
    text = _date_text(day)
    if text < DEVELOPMENT_START:
        return "burn_in_training"
    if DEVELOPMENT_START <= text <= DEVELOPMENT_END:
        return "development"
    if AUDIT_START <= text <= AUDIT_END:
        return "retrospective_not_untouched"
    if HOLDOUT_START <= text <= HOLDOUT_END:
        return "primary_untouched_holdout"
    return "outside_frozen_blocks"


def evidence_block_for_range(day_texts):
    days = sorted({str(day)[:10] for day in day_texts if day})
    if not days:
        return "unknown"
    labels = {evidence_block_for_date(day) for day in days}
    if len(labels) == 1:
        return next(iter(labels))
    return "mixed_blocks"


def connect_readonly(path):
    path = Path(path).resolve()
    if not path.exists():
        raise FileNotFoundError(str(path))
    return sqlite3.connect(f"file:{path}?mode=ro", uri=True)


def database_sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


# ---------------------------------------------------------------------------
# Point-in-time origin builder (replaceable by Task 5)


class LocalRollingOriginBuilder:
    """Local rolling reconstruction of the production refresh evidence.

    The supplied database is only read.  Current and revised appearance rows
    are selected strictly at the origin: target date rows (``date >= D``),
    later corrections and events published after ``issueTime`` are excluded.
    ``build_evidence`` performs no model fitting and is useful for chronology
    tests; ``build`` also fits the point-in-time artifacts or reuses them for
    the same origin.
    """

    def __init__(self, db, *, league, weights, fit_artifacts=True,
                 season=None, roster=None):
        self.db = db
        self.league = str(league)
        self.season = (replay_origin._scope_season(season)[0]
                       if hasattr(replay_origin, "_scope_season") else season)
        self.roster = (str(roster).strip() if roster is not None
                       and str(roster).strip() else None)
        self.weights = {str(key): float(value) for key, value in weights.items()}
        self.fit_artifacts = bool(fit_artifacts)
        self._build_cache = {}
        self._load_tables()

    def _load_tables(self):
        self.current_rows = []
        for game, player, day, known_from, body in self.db.execute(
                "SELECT game,player,date,known_from,body FROM appearances"):
            row = service.unpack(body)
            row["player"] = str(row.get("player", player))
            row["game"] = str(row.get("game", game))
            row["date"] = str(row.get("date", day))[:10]
            if "team" in row and row["team"] is not None:
                row["team"] = str(row["team"])
            if "opponent" in row and row["opponent"] is not None:
                row["opponent"] = str(row["opponent"])
            self.current_rows.append({
                "game": str(game), "player": str(player), "date": str(day)[:10],
                "known_from_norm": _norm_ts(known_from), "row": row,
            })
        self.revision_rows = []
        try:
            for game, player, day, known_from, known_until, body in self.db.execute(
                    "SELECT game,player,date,known_from,known_until,body FROM appearance_revisions"):
                row = service.unpack(body)
                row["player"] = str(row.get("player", player))
                row["game"] = str(row.get("game", game))
                row["date"] = str(row.get("date", day))[:10]
                if "team" in row and row["team"] is not None:
                    row["team"] = str(row["team"])
                if "opponent" in row and row["opponent"] is not None:
                    row["opponent"] = str(row["opponent"])
                self.revision_rows.append({
                    "game": str(game), "player": str(player), "date": str(day)[:10],
                    "known_from_norm": _norm_ts(known_from),
                    "known_until_norm": _norm_ts(known_until),
                    "row": row,
                })
        except sqlite3.OperationalError:
            self.revision_rows = []
        self.team_rows = []
        for (body,) in self.db.execute("SELECT body FROM team_games"):
            row = service.unpack(body)
            row["team"] = str(row.get("team"))
            row["game"] = str(row.get("game"))
            row["date"] = str(row.get("date"))[:10]
            self.team_rows.append(row)
        self.role_event_rows = []
        try:
            from . import role_events as role_event_store
            self.role_event_rows = role_event_store.load_version_rows(self.db)
        except Exception:
            self.role_event_rows = []

    def build_evidence(self, target_date, issue_time=None):
        day = _date(target_date)
        day_text = day.isoformat()
        issue = issue_time or (day_text + "T00:00:00+00:00")
        issue_norm = _norm_ts(issue)
        chosen = {}
        # Revised rows active strictly at the requested issue time.
        for rec in self.revision_rows:
            if rec["date"] >= day_text:
                continue
            known_from = rec["known_from_norm"]
            known_until = rec["known_until_norm"]
            if known_from and known_from > issue_norm:
                continue
            if known_until and issue_norm >= known_until:
                continue
            key = (rec["game"], rec["player"])
            previous = chosen.get(key)
            if previous is None or known_from >= previous[0]:
                chosen[key] = (known_from, known_until, rec["row"])
        # Current rows known at the issue time; never future revisions.
        for rec in self.current_rows:
            if rec["date"] >= day_text:
                continue
            known_from = rec["known_from_norm"]
            if known_from and known_from > issue_norm:
                continue
            key = (rec["game"], rec["player"])
            previous = chosen.get(key)
            if previous is None or known_from >= previous[0]:
                chosen[key] = (known_from, "", rec["row"])
        histories = defaultdict(list)
        played_count = 0
        dnp_count = 0
        for known_from, known_until, source_row in chosen.values():
            row = dict(source_row)
            # Preserve observed availability for C10a label resolution without
            # changing the feature row fields consumed by make_profile.
            row["_known_from"] = known_from or None
            row["_known_until"] = known_until or None
            histories[str(row["player"])].append(row)
            if float(row.get("min", 0) or 0) > 0:
                played_count += 1
            else:
                dnp_count += 1
        histories = {
            player: sorted(rows, key=lambda r: (str(r.get("date", "")), str(r.get("game", ""))))
            for player, rows in histories.items()
        }
        team_rows = sorted(
            (row for row in self.team_rows if str(row.get("date", "")) < day_text),
            key=lambda row: (str(row.get("date", "")), str(row.get("game", "")), str(row.get("team", ""))),
        )
        # TeamHistory stores references; keep the origin-specific list immutable.
        team_history = TeamHistory(team_rows)
        pace_by_game = {(row["game"], str(row["team"])): row.get("pace") for row in team_rows}
        from . import role_events as role_event_store
        if self.role_event_rows and isinstance(
                self.role_event_rows[0], dict) and "body_sha256" in self.role_event_rows[0]:
            resolved = role_event_store.resolve_records(
                self.role_event_rows, issue)
        else:
            resolved = role_event_store.resolve_rows(
                self.role_event_rows, issue)
        events = defaultdict(list)
        for event in resolved.get("events") or ():
            if event.get("player") is None:
                continue
            events[str(event["player"])].append(event)
        role_provenance = dict(resolved.get("provenance") or {})
        derived = service._derived_trade_events(histories, day_text)
        derived_kept = 0
        derived_events = []
        for pid, items in derived.items():
            for event in items:
                known = _norm_ts(event.get("knownFrom"))
                if known and known <= issue_norm:
                    events[str(pid)].append(event)
                    derived_events.append(event)
                    derived_kept += 1
        events = {pid: list(items) for pid, items in events.items()}
        role_provenance = role_event_store.provenance_with_extra_events(
            role_provenance, derived_events,
            derived_trade_count=derived_kept)
        provenance = {
            "source": "internal_rolling_replay",
            "originBuilder": "local_rolling_reconstruction",
            "leagueId": self.league,
            "season": self.season,
            "rosterId": self.roster,
            "scopeContractVersion": getattr(
                replay_origin, "SNAPSHOT_SCOPE_CONTRACT_VERSION",
                "c24-league-season-scope-1"),
            "targetDate": day_text,
            "issueTime": issue,
            "cutoffs": {
                "appearancesDateBefore": day_text,
                "appearanceRevisionsActiveAt": issue,
                "teamGamesDateBefore": day_text,
                "roleEventsKnownFromAtOrBefore": issue,
                "derivedTradesKnownFromAtOrBefore": issue,
                "hmmAndRolePriorsExclusiveCutoff": day_text,
                "closingFitExclusiveCutoff": day_text,
                "calibrationFitThrough": (day - timedelta(days=1)).isoformat(),
                "calibrationStrictlyBefore": day_text,
                "closingFeaturesDateBefore": day_text,
            },
            "appearanceCurrentRowsInStore": len(self.current_rows),
            "appearanceRevisionRowsInStore": len(self.revision_rows),
            "activeAppearanceRows": len(chosen),
            "activePlayedRows": played_count,
            "activeNonPlayedRows": dnp_count,
            "historyPlayers": len(histories),
            "historyRows": sum(len(rows) for rows in histories.values()),
            "teamGameRows": len(team_rows),
            "roleEventsIncluded": sum(len(items) for items in events.values()),
            "roleEventsStrictPointInTime": role_provenance.get(
                "strictPointInTime", True),
            "roleEventMissingKnownFrom": role_provenance.get(
                "manualEventsMissingKnownFrom", 0),
            "roleEventSelectedRevisionIds": role_provenance.get(
                "selectedEventRevisionIds", []),
            "roleEventSelectedVersionDigest": role_provenance.get(
                "selectedEventVersionDigest"),
            "derivedTradeEventsIncluded": derived_kept,
        }
        return {
            "source": "internal_rolling_replay",
            "originSource": "local_rolling_reconstruction",
            "targetDate": day_text,
            "issueTime": issue,
            "cutoffDate": day_text,
            "histories": histories,
            "teamRows": team_rows,
            "teamHistory": team_history,
            "paceByGame": pace_by_game,
            "eventsByPlayer": events,
            "injuries": {},
            "provenance": provenance,
        }

    def build(self, target_date, issue_time=None):
        evidence = self.build_evidence(target_date, issue_time)
        key = (evidence["targetDate"], _norm_ts(evidence["issueTime"]))
        cached = self._build_cache.get(key)
        if cached is None:
            if self.fit_artifacts:
                fit_origin_artifacts(evidence, self.weights)
            else:
                evidence.update({
                    "hmm": None, "rolePriors": None, "closingFit": None,
                    "calibration": None, "calibrationThrough": None,
                    "artifactReasons": ["ARTIFACT_FITTING_DISABLED"],
                    "artifactsFitted": True,
                })
            self._build_cache[key] = {
                key_name: evidence.get(key_name) for key_name in
                ("hmm", "rolePriors", "closingFit", "calibration", "calibrationThrough",
                 "artifactReasons", "artifactsFitted")
            }
        else:
            evidence.update(cached)
        return evidence

    def clear_cache(self):
        self._build_cache.clear()


def fit_origin_artifacts(origin, weights):
    """Fit all point-in-time artifacts for one origin (pure, read-only)."""
    histories = origin["histories"]
    team_history = origin.get("teamHistory")
    if team_history is None:
        team_history = TeamHistory(origin.get("teamRows") or [])
        origin["teamHistory"] = team_history
    pace_by_game = origin.get("paceByGame")
    if pace_by_game is None:
        pace_by_game = {(row["game"], str(row["team"])): row.get("pace")
                        for row in (origin.get("teamRows") or [])}
        origin["paceByGame"] = pace_by_game
    day = _date(origin["targetDate"]).isoformat()
    reasons = []
    try:
        hmm = form.fit_hmm(histories, day, pace_by_game)
    except (ValueError, KeyError, TypeError, ZeroDivisionError, np.linalg.LinAlgError) as error:
        hmm = None
        reasons.append(f"ROLE_HMM_UNAVAILABLE:{type(error).__name__}")
    try:
        priors = form.fit_role_priors(histories, day, pace_by_game)
    except (ValueError, KeyError, TypeError, ZeroDivisionError) as error:
        priors = None
        reasons.append(f"ROLE_PRIORS_UNAVAILABLE:{type(error).__name__}")
    try:
        closing_fit = closing_model.fit_close_model(histories, team_history, day)
    except (ValueError, KeyError, TypeError, ZeroDivisionError) as error:
        closing_fit = None
        reasons.append(f"CLOSING_FIT_ERROR:{type(error).__name__}")
    if closing_fit is None:
        reasons.append("CLOSING_HISTORY_INSUFFICIENT_OR_UNAVAILABLE")
    through = (_date(day) - timedelta(days=1)).isoformat()
    origin_provenance = origin.get("provenance") or {}
    scope_kwargs = {
        "league": origin_provenance.get("leagueId"),
        "season": origin_provenance.get("season"),
        "roster": origin_provenance.get("rosterId"),
        "scoring_provenance": {
            "source": "internal_rolling_replay_fixed_scoring_config",
            "strictPointInTime": False,
            "configurationClass": "explicit_fixed_snapshot_scoring_config",
            "scoringWeightsSha256": replay_origin._scope_digest(
                {str(k): float(weights[k]) for k in sorted(weights)}),
        },
    }
    issue_time = (origin.get("issueTime")
                  or (origin.get("provenance") or {}).get("issueTime")
                  or origin.get("origin"))
    calibration_fit_diagnostics = {}
    try:
        try:
            cal = calibration.fit_release(
                histories, team_history, weights, through,
                fit_information_cutoff=issue_time,
                fit_cutoff_source=("replay_origin" if issue_time else
                                   "legacy_through_date_only"),
                label_source=origin.get("calibrationLabelSource"),
                completion_check=origin.get("calibrationCompletionCheck"),
                diagnostics=calibration_fit_diagnostics,
                **scope_kwargs)
        except TypeError as error:
            if "unexpected keyword argument" not in str(error):
                raise
            # Preserve compatibility with legacy/caller-injected 4-argument
            # fit_release hooks while real fit_release records scope/labels.
            cal = calibration.fit_release(
                histories, team_history, weights, through)
    except (ValueError, KeyError, TypeError, ZeroDivisionError, IndexError) as error:
        cal = None
        calibration_fit_diagnostics = {
            "fitStatus": "CALIBRATION_FIT_ERROR",
            "fitResultAvailable": False,
            "fitReasons": [f"{type(error).__name__}: {error}"],
        }
        reasons.append(f"CALIBRATION_FIT_ERROR:{type(error).__name__}")
    if cal is None:
        reasons.append("CALIBRATION_ARTIFACT_UNAVAILABLE_UNCALIBRATED_FALLBACK")
    origin.update({
        "hmm": hmm,
        "rolePriors": priors,
        "closingFit": closing_fit,
        "calibration": cal,
        "calibrationThrough": through,
        "calibrationFitAttempt": calibration_fit_diagnostics,
        "artifactReasons": reasons,
        "artifactsFitted": True,
    })
    provenance = origin.setdefault("provenance", {})
    provenance.update({
        "hmmThrough": hmm.get("through") if isinstance(hmm, dict) else None,
        "rolePriorsThrough": priors.get("through") if isinstance(priors, dict) else None,
        "closingFitAvailable": closing_fit is not None,
        "calibrationAvailable": cal is not None,
        "calibrationFitThrough": through,
        "calibrationFitInformationCutoff": (
            ((cal or {}).get("fitMetadata") or {}).get("fitInformationCutoff")
            or calibration_fit_diagnostics.get("fitInformationCutoffValue")
            or issue_time),
        "calibrationFitStatus": (
            ((cal or {}).get("fitMetadata") or {}).get("fitStatus")
            or calibration_fit_diagnostics.get("fitStatus")),
        "calibrationAuthoritativeFitEligible": bool(
            ((cal or {}).get("fitMetadata") or {}).get(
                "authoritativeFitEligible")),
        "calibrationMethod": (cal or {}).get("method"),
        "calibrationModelVersion": (cal or {}).get("modelVersion"),
        "calibrationMatchupEnabled": (cal or {}).get("matchupEnabled"),
        "calibrationHistoricalWeight": (cal or {}).get("historicalWeight"),
        "calibrationCountStats": list((cal or {}).get("countStats") or []),
        "calibrationBoxScoreCountStats": list((cal or {}).get("boxScoreCountStats") or []),
        "calibrationHasCdf": bool(cal and cal.get("cdf") is not None),
        "artifactReasons": list(reasons),
    })
    return origin


def ensure_origin(origin, weights, *, fit_missing=True):
    """Normalize an origin returned by an injected origin builder."""
    if not isinstance(origin, dict):
        raise TypeError("origin builder must return a mapping")
    if "histories" not in origin:
        raise ValueError("origin evidence must include histories")
    origin.setdefault("source", "internal_rolling_replay")
    origin.setdefault("originSource", origin.get("originBuilder") or "injected_origin_builder")
    origin.setdefault("targetDate", origin.get("cutoffDate"))
    origin.setdefault("issueTime", str(origin.get("targetDate")) + "T00:00:00+00:00")
    origin.setdefault("cutoffDate", origin["targetDate"])
    origin["targetDate"] = _date_text(origin["targetDate"])
    origin["cutoffDate"] = _date_text(origin.get("cutoffDate", origin["targetDate"]))
    origin["histories"] = {
        str(player): sorted(rows, key=lambda r: (str(r.get("date", "")), str(r.get("game", ""))))
        for player, rows in origin["histories"].items()
    }
    if origin.get("teamHistory") is None:
        team_rows = origin.get("teamRows") or []
        origin["teamHistory"] = TeamHistory(team_rows)
    if origin.get("teamRows") is None:
        origin["teamRows"] = []
    if origin.get("paceByGame") is None:
        origin["paceByGame"] = {(row["game"], str(row["team"])): row.get("pace")
                                for row in origin.get("teamRows") or []}
    if origin.get("eventsByPlayer") is None:
        origin["eventsByPlayer"] = {}
    if origin.get("injuries") is None:
        origin["injuries"] = {}
    provenance = origin.setdefault("provenance", {})
    provenance.setdefault("source", origin.get("source"))
    provenance.setdefault("originBuilder", origin.get("originSource"))
    artifact_keys = ("hmm", "rolePriors", "closingFit", "calibration")
    if origin.get("artifactsFitted") or all(key in origin for key in artifact_keys):
        origin.setdefault("calibrationThrough", None)
        origin.setdefault("artifactReasons", [])
        origin["artifactsFitted"] = True
    elif fit_missing:
        fit_origin_artifacts(origin, weights)
    else:
        for key in artifact_keys:
            origin.setdefault(key, None)
        origin.setdefault("calibrationThrough", None)
        origin.setdefault("artifactReasons", ["ARTIFACT_FITTING_NOT_REQUESTED"])
        origin["artifactsFitted"] = True
    return origin


def _call_origin_builder(builder, target_date, issue_time):
    if hasattr(builder, "build"):
        return builder.build(target_date, issue_time)
    if hasattr(builder, "build_evidence"):
        return builder.build_evidence(target_date, issue_time)
    if callable(builder):
        return builder(target_date, issue_time)
    raise TypeError("origin_builder must be callable or expose build(target_date, issue_time)")


# ---------------------------------------------------------------------------
# Scoring, metrics and paired bootstrap


def crps(draws, actual):
    values = np.sort(np.asarray(draws, dtype=float))
    n = len(values)
    if not n:
        return None
    return float(np.abs(values - actual).mean()
                 - np.dot(2 * np.arange(n) - n + 1, values) / (n * n))


def _is_exact_distribution(value):
    return (isinstance(value, dict) and "support" in value and "cdf" in value
            and "pmf" in value)


def _validated_distribution(value):
    support = np.asarray(value.get("support"), dtype=float)
    cdf = np.asarray(value.get("cdf"), dtype=float)
    pmf = np.asarray(value.get("pmf"), dtype=float)
    if (support.ndim != 1 or cdf.ndim != 1 or pmf.ndim != 1 or not len(support)
            or len(support) != len(cdf) or len(support) != len(pmf)
            or not np.all(np.isfinite(support)) or not np.all(np.isfinite(cdf))
            or not np.all(np.isfinite(pmf))):
        return None
    return value


def _arm_distribution_metrics(distribution, actual, thresholds):
    support = np.asarray(distribution["support"], dtype=float)
    pmf = np.asarray(distribution["pmf"], dtype=float)
    if not len(support) or np.any(pmf < -1e-12):
        return None
    actual = float(actual)
    q = weekly.max_distribution_quantiles(
        distribution, [.10, .25, .50, .75, .90])
    if q is None:
        return None
    p10, p25, p50, p75, p90 = (float(x) for x in q)
    predicted = {}
    realized = {}
    brier = {}
    for threshold in thresholds:
        key = str(float(threshold))
        probability = float(weekly.strict_beat_probability_from_distribution(
            distribution, float(threshold)))
        happened = 1.0 if actual > float(threshold) else 0.0
        predicted[key] = probability
        realized[key] = happened
        brier[key] = (probability - happened) ** 2
    reference_probability = float(
        weekly.strict_beat_probability_from_distribution(
            distribution, float(REFERENCE_SCORE_TO_BEAT)))
    reference_happened = 1.0 if actual > float(REFERENCE_SCORE_TO_BEAT) else 0.0
    return {
        "n": 1,
        "crps": weekly.crps_max_distribution(distribution, actual),
        "medianAbsError": abs(p50 - actual),
        "coverage50": 1.0 if p25 <= actual <= p75 else 0.0,
        "width50": p75 - p25,
        "coverage80": 1.0 if p10 <= actual <= p90 else 0.0,
        "width80": p90 - p10,
        "brierByThreshold": brier,
        "meanBrier": float(np.mean(list(brier.values()))),
        "referenceBrier": brier.get(
            str(float(REFERENCE_SCORE_TO_BEAT)),
            (reference_probability - reference_happened) ** 2),
        "predictedBeatByThreshold": predicted,
        "realizedBeatByThreshold": realized,
        "meanPredictedBeatRate": float(np.mean(list(predicted.values()))),
        "meanRealizedBeatRate": float(np.mean(list(realized.values()))),
        "referencePredictedBeatRate": predicted.get(
            str(float(REFERENCE_SCORE_TO_BEAT)), reference_probability),
        "referenceRealizedBeatRate": realized.get(
            str(float(REFERENCE_SCORE_TO_BEAT)), reference_happened),
        "draws": 0,
        "supportSize": int(len(support)),
        "probabilityMethod": weekly.INDEPENDENT_PROBABILITY_METHOD,
        "weeklyBestQuantileConvention": (
            weekly.INDEPENDENT_MULTI_GAME_QUANTILE_CONVENTION),
    }


def arm_draw_metrics(draws, actual, thresholds):
    distribution = _validated_distribution(draws) if _is_exact_distribution(draws) else None
    if distribution is not None:
        return _arm_distribution_metrics(distribution, actual, thresholds)
    if _is_exact_distribution(draws):
        return None
    values = np.asarray(draws, dtype=float)
    if not len(values) or not np.all(np.isfinite(values)):
        return None
    q = np.quantile(values, [.10, .25, .50, .75, .90])
    p10, p25, p50, p75, p90 = (float(x) for x in q)
    beat = {}
    brier = {}
    predicted = {}
    realized = {}
    for threshold in thresholds:
        key = str(float(threshold))
        probability = float(np.mean(values > float(threshold)))
        happened = 1.0 if float(actual) > float(threshold) else 0.0
        predicted[key] = probability
        realized[key] = happened
        brier[key] = (probability - happened) ** 2
    result = {
        "n": 1,
        "crps": crps(values, float(actual)),
        "medianAbsError": abs(p50 - float(actual)),
        "coverage50": 1.0 if p25 <= float(actual) <= p75 else 0.0,
        "width50": p75 - p25,
        "coverage80": 1.0 if p10 <= float(actual) <= p90 else 0.0,
        "width80": p90 - p10,
        "brierByThreshold": brier,
        "meanBrier": float(np.mean(list(brier.values()))),
        "referenceBrier": brier.get(str(float(REFERENCE_SCORE_TO_BEAT)),
                                    (float(np.mean(values > REFERENCE_SCORE_TO_BEAT))
                                     - (1.0 if float(actual) > REFERENCE_SCORE_TO_BEAT else 0.0)) ** 2),
        "predictedBeatByThreshold": predicted,
        "realizedBeatByThreshold": realized,
        "meanPredictedBeatRate": float(np.mean(list(predicted.values()))),
        "meanRealizedBeatRate": float(np.mean(list(realized.values()))),
        "referencePredictedBeatRate": predicted.get(
            str(float(REFERENCE_SCORE_TO_BEAT)), float(np.mean(values > REFERENCE_SCORE_TO_BEAT))),
        "referenceRealizedBeatRate": realized.get(
            str(float(REFERENCE_SCORE_TO_BEAT)),
            1.0 if float(actual) > REFERENCE_SCORE_TO_BEAT else 0.0),
        "draws": int(len(values)),
    }
    return result


def _aggregate_arm_rows(rows, thresholds):
    if not rows:
        return {"n": 0}
    fields = ("crps", "medianAbsError", "coverage50", "width50", "coverage80", "width80",
              "meanBrier", "referenceBrier", "meanPredictedBeatRate", "meanRealizedBeatRate",
              "referencePredictedBeatRate", "referenceRealizedBeatRate")
    summary = {"n": len(rows)}
    for field in fields:
        summary[field] = float(np.mean([row[field] for row in rows]))
    for field in ("brierByThreshold", "predictedBeatByThreshold", "realizedBeatByThreshold"):
        summary[field] = {
            str(float(threshold)): float(np.mean([row[field][str(float(threshold))] for row in rows]))
            for threshold in thresholds
        }
    summary["meanDraws"] = float(np.mean([row["draws"] for row in rows]))
    return summary


def pair_bootstrap(case_values, block_keys, *, resamples=BOOTSTRAP_RESAMPLES, seed=BOOTSTRAP_SEED):
    """Paired block bootstrap over independent week blocks."""
    by_block = defaultdict(list)
    for value, block in zip(case_values, block_keys):
        if value is None or not math.isfinite(float(value)):
            continue
        by_block[str(block)].append(float(value))
    if not by_block:
        return {"available": False, "reason": "NO_NONEMPTY_BLOCKS", "resamples": int(resamples),
                "seed": int(seed), "availableBlocks": [], "blockMeans": {}}
    block_means = {block: float(np.mean(values)) for block, values in by_block.items()}
    available = sorted(block_means)
    case_mean = float(np.mean([float(v) for v in case_values
                               if v is not None and math.isfinite(float(v))]))
    if len(available) < 2:
        return {
            "available": False, "reason": "FEWER_THAN_TWO_NONEMPTY_BLOCKS",
            "caseMean": case_mean, "blockMeanPoint": float(np.mean([block_means[b] for b in available])),
            "availableBlocks": available, "blockMeans": block_means,
            "blockCounts": {b: len(by_block[b]) for b in available},
            "resamples": int(resamples), "seed": int(seed),
        }
    rng = np.random.default_rng(int(seed))
    draws = []
    for _ in range(int(resamples)):
        chosen = rng.choice(available, size=len(available), replace=True)
        draws.append(float(np.mean([block_means[block] for block in chosen])))
    return {
        "available": True,
        "caseMean": case_mean,
        "blockMeanPoint": float(np.mean([block_means[b] for b in available])),
        "lower": float(np.quantile(draws, 0.025)),
        "upper": float(np.quantile(draws, 0.975)),
        "availableBlocks": available,
        "blockMeans": block_means,
        "blockCounts": {b: len(by_block[b]) for b in available},
        "resamples": int(resamples),
        "seed": int(seed),
        "confidenceLevel": 0.95,
        "rule": "resample week blocks with replacement; percentile interval over block means",
    }


def _case_arm_value(case, arm):
    """Return a case arm's exact max distribution or historical draw array.

    Single-game weekly cases inherit the marginal draw array directly.  Exact
    multi-game independent cases carry ``maxDistribution`` and ``draws: None``
    (no Monte Carlo sampling).  Synthetic/legacy cases may still provide draw
    arrays; both forms are supported by metrics and paired comparisons.
    """
    entry = (case.get("arms") or {}).get(arm)
    if not isinstance(entry, dict) or not entry.get("available"):
        return None
    if entry.get("singleGame") and entry.get("draws") is not None:
        draws = entry.get("draws")
    else:
        distribution = entry.get("maxDistribution")
        if _is_exact_distribution(distribution):
            validated = _validated_distribution(distribution)
            if validated is not None:
                return validated
            return None
        draws = entry.get("draws")
    if draws is None:
        return None
    array = np.asarray(draws, dtype=float)
    if array.ndim != 1 or not len(array) or not np.all(np.isfinite(array)):
        return None
    return array


def _case_arm_draws(case, arm):
    value = _case_arm_value(case, arm)
    return value if isinstance(value, np.ndarray) else None


def _arm_values_compatible(left, right):
    if isinstance(left, np.ndarray) and isinstance(right, np.ndarray):
        return len(left) == len(right)
    if _is_exact_distribution(left) and _is_exact_distribution(right):
        return True
    return False


def _arm_reason(case, arm):
    entry = (case.get("arms") or {}).get(arm) or {}
    return entry.get("reason") or "ARM_UNAVAILABLE"


def aggregate_case_set(cases, thresholds, *, arms=ARMS,
                       comparisons=(("deployedProduction", "formPriorRole"),
                                    ("deployedProduction", "formCurrentRole"),
                                    ("deployedProduction", "formUpdatedEfficiency"),
                                    ("formCurrentRole", "formUpdatedEfficiency")),
                       block_key="week"):
    """Summarize arm-only metrics, paired matched metrics and unavailable cases."""
    deduped = []
    seen_ids = set()
    duplicate_count = 0
    for case in cases:
        case_id = case.get("caseId")
        if case_id is not None:
            if case_id in seen_ids:
                duplicate_count += 1
                continue
            seen_ids.add(case_id)
        deduped.append(case)
    cases = deduped
    arm_available = {arm: [] for arm in arms}
    arm_metric_rows = {arm: [] for arm in arms}
    unavailable = {arm: Counter() for arm in arms}
    unavailable_counts = {arm: 0 for arm in arms}
    for case in cases:
        actual = float(case["actualFpts"])
        for arm in arms:
            draws = _case_arm_value(case, arm)
            if draws is None:
                unavailable_counts[arm] += 1
                unavailable[arm][_arm_reason(case, arm)] += 1
                continue
            arm_available[arm].append(case)
            metrics = arm_draw_metrics(draws, actual, thresholds)
            if metrics is None:
                unavailable_counts[arm] += 1
                unavailable[arm]["NONFINITE_OR_EMPTY_DRAWS"] += 1
                continue
            arm_metric_rows[arm].append(metrics)
    arm_summaries = {
        arm: _aggregate_arm_rows(arm_metric_rows[arm], thresholds) for arm in arms
    }
    for arm in arms:
        summary = arm_summaries[arm]
        summary["unavailable"] = unavailable_counts[arm]
        summary["unavailableReasons"] = dict(sorted(unavailable[arm].items()))
        summary["eligibleCaseCount"] = len(cases)
        summary["armOnlyValidCount"] = len(arm_metric_rows[arm])

    comparison_summaries = {}
    metric_cache = {}
    for baseline, candidate in comparisons:
        matched = []
        baseline_rows = []
        candidate_rows = []
        case_diffs = []
        draw_count_mismatches = 0
        for case in cases:
            baseline_draws = _case_arm_value(case, baseline)
            candidate_draws = _case_arm_value(case, candidate)
            if baseline_draws is None or candidate_draws is None:
                continue
            if not _arm_values_compatible(baseline_draws, candidate_draws):
                draw_count_mismatches += 1
                continue
            actual = float(case["actualFpts"])
            cache_key = (id(case), baseline)
            if cache_key not in metric_cache:
                metric_cache[cache_key] = arm_draw_metrics(baseline_draws, actual, thresholds)
            cache_key = (id(case), candidate)
            if cache_key not in metric_cache:
                metric_cache[cache_key] = arm_draw_metrics(candidate_draws, actual, thresholds)
            bm = metric_cache[(id(case), baseline)]
            cm = metric_cache[(id(case), candidate)]
            if bm is None or cm is None:
                continue
            matched.append(case)
            baseline_rows.append(bm)
            candidate_rows.append(cm)
            diff = {
                "caseId": case.get("caseId"),
                "playerId": case.get("playerId"),
                "gameId": case.get("gameId"),
                "week": case.get("week"),
                "date": case.get("date"),
                "baselineMinusCandidateCrps": bm["crps"] - cm["crps"],
                "candidateMinusBaselineCrps": cm["crps"] - bm["crps"],
                "baselineMinusCandidateMeanBrier": bm["meanBrier"] - cm["meanBrier"],
                "candidateMinusBaselineMeanBrier": cm["meanBrier"] - bm["meanBrier"],
                "baselineMinusCandidateReferenceBrier": bm["referenceBrier"] - cm["referenceBrier"],
                "candidateMinusBaselineReferenceBrier": cm["referenceBrier"] - bm["referenceBrier"],
                "candidateMinusBaselineMedianAbsError": cm["medianAbsError"] - bm["medianAbsError"],
                "candidateMinusBaselineCoverage50": cm["coverage50"] - bm["coverage50"],
                "candidateMinusBaselineCoverage80": cm["coverage80"] - bm["coverage80"],
                "candidateMinusBaselineWidth50": cm["width50"] - bm["width50"],
                "candidateMinusBaselineWidth80": cm["width80"] - bm["width80"],
            }
            case_diffs.append(diff)
        if not matched:
            comparison_summaries[f"{baseline}->{candidate}"] = {
                "baseline": baseline, "candidate": candidate, "n": 0,
                "matchedCaseIds": [], "baselineSummary": {"n": 0}, "candidateSummary": {"n": 0},
                "paired": None, "bootstrap": {},
                "unmatched": {
                    "eligibleCases": len(cases),
                    "baselineUnavailable": unavailable_counts.get(baseline, 0),
                    "candidateUnavailable": unavailable_counts.get(candidate, 0),
                    "drawCountMismatches": draw_count_mismatches,
                    "candidateReasons": dict(sorted(unavailable[candidate].items()))
                    if candidate in unavailable else {},
                    "baselineReasons": dict(sorted(unavailable[baseline].items()))
                    if baseline in unavailable else {},
                },
            }
            continue
        baseline_summary = _aggregate_arm_rows(baseline_rows, thresholds)
        candidate_summary = _aggregate_arm_rows(candidate_rows, thresholds)
        blocks = [str(case.get(block_key)) for case in matched]
        block_counts = Counter(blocks)
        paired = {
            "n": len(matched),
            "distinctPlayers": len({str(case.get("playerId")) for case in matched}),
            "blockCounts": dict(sorted(block_counts.items())),
            "blocks": len(block_counts),
            "blocksWithAtLeast40Cases": sum(1 for count in block_counts.values() if count >= 40),
            "candidateMinusBaselineCrps": float(np.mean([d["candidateMinusBaselineCrps"] for d in case_diffs])),
            "candidateMinusBaselineMeanBrier": float(np.mean([d["candidateMinusBaselineMeanBrier"] for d in case_diffs])),
            "candidateMinusBaselineReferenceBrier": float(np.mean([d["candidateMinusBaselineReferenceBrier"] for d in case_diffs])),
            "candidateMinusBaselineMedianAbsError": float(np.mean([d["candidateMinusBaselineMedianAbsError"] for d in case_diffs])),
            "candidateMinusBaselineCoverage50": float(np.mean([d["candidateMinusBaselineCoverage50"] for d in case_diffs])),
            "candidateMinusBaselineCoverage80": float(np.mean([d["candidateMinusBaselineCoverage80"] for d in case_diffs])),
            "candidateMinusBaselineWidth50": float(np.mean([d["candidateMinusBaselineWidth50"] for d in case_diffs])),
            "candidateMinusBaselineWidth80": float(np.mean([d["candidateMinusBaselineWidth80"] for d in case_diffs])),
            "candidateCrpsBetterCases": sum(1 for d in case_diffs if d["candidateMinusBaselineCrps"] < 0),
            "candidateBrierBetterCases": sum(1 for d in case_diffs if d["candidateMinusBaselineMeanBrier"] < 0),
        }
        bootstrap = {
            "crpsBaselineMinusCandidate": pair_bootstrap(
                [d["baselineMinusCandidateCrps"] for d in case_diffs], blocks),
            "meanBrierBaselineMinusCandidate": pair_bootstrap(
                [d["baselineMinusCandidateMeanBrier"] for d in case_diffs], blocks),
            "referenceBrierBaselineMinusCandidate": pair_bootstrap(
                [d["baselineMinusCandidateReferenceBrier"] for d in case_diffs], blocks),
        }
        by_block = {}
        for block in sorted(block_counts):
            subset_baseline = [row for row, case in zip(baseline_rows, matched)
                               if str(case.get(block_key)) == block]
            subset_candidate = [row for row, case in zip(candidate_rows, matched)
                                if str(case.get(block_key)) == block]
            subset_diffs = [d for d, case in zip(case_diffs, matched)
                            if str(case.get(block_key)) == block]
            by_block[block] = {
                "n": len(subset_diffs),
                "baseline": _aggregate_arm_rows(subset_baseline, thresholds),
                "candidate": _aggregate_arm_rows(subset_candidate, thresholds),
                "paired": {
                    "candidateMinusBaselineCrps": float(np.mean(
                        [d["candidateMinusBaselineCrps"] for d in subset_diffs])),
                    "candidateMinusBaselineMeanBrier": float(np.mean(
                        [d["candidateMinusBaselineMeanBrier"] for d in subset_diffs])),
                    "candidateMinusBaselineReferenceBrier": float(np.mean(
                        [d["candidateMinusBaselineReferenceBrier"] for d in subset_diffs])),
                    "candidateMinusBaselineMedianAbsError": float(np.mean(
                        [d["candidateMinusBaselineMedianAbsError"] for d in subset_diffs])),
                    "candidateMinusBaselineCoverage50": float(np.mean(
                        [d["candidateMinusBaselineCoverage50"] for d in subset_diffs])),
                    "candidateMinusBaselineCoverage80": float(np.mean(
                        [d["candidateMinusBaselineCoverage80"] for d in subset_diffs])),
                    "candidateMinusBaselineWidth50": float(np.mean(
                        [d["candidateMinusBaselineWidth50"] for d in subset_diffs])),
                    "candidateMinusBaselineWidth80": float(np.mean(
                        [d["candidateMinusBaselineWidth80"] for d in subset_diffs])),
                },
            }
        comparison_summaries[f"{baseline}->{candidate}"] = {
            "baseline": baseline,
            "candidate": candidate,
            "n": len(matched),
            "matchedCaseIds": [case.get("caseId") for case in matched],
            "baselineSummary": baseline_summary,
            "candidateSummary": candidate_summary,
            "paired": paired,
            "bootstrap": bootstrap,
            "byBlock": by_block,
            "unmatched": {
                "eligibleCases": len(cases),
                "baselineUnavailable": unavailable_counts.get(baseline, 0),
                "candidateUnavailable": unavailable_counts.get(candidate, 0),
                "drawCountMismatches": draw_count_mismatches,
                "candidateReasons": dict(sorted(unavailable[candidate].items()))
                if candidate in unavailable else {},
                "baselineReasons": dict(sorted(unavailable[baseline].items()))
                if baseline in unavailable else {},
            },
        }
    result = {
        "n": len(cases),
        "duplicateCasesIgnored": duplicate_count,
        "arms": arm_summaries,
        "comparisons": comparison_summaries,
    }
    if cases and "selectedGames" in cases[0]:
        result["meanSelectedGames"] = float(np.mean([case["selectedGames"] for case in cases]))
        result["singleGameCases"] = sum(1 for case in cases if case.get("selectedGames") == 1)
        result["singleGameMatchedByArmPair"] = {}
        for key, comparison in comparison_summaries.items():
            count = 0
            for case in cases:
                if case.get("selectedGames") != 1:
                    continue
                baseline_value = _case_arm_value(case, comparison["baseline"])
                candidate_value = _case_arm_value(case, comparison["candidate"])
                if (baseline_value is not None and candidate_value is not None
                        and _arm_values_compatible(baseline_value, candidate_value)):
                    count += 1
            result["singleGameMatchedByArmPair"][key] = count
    return result


# ---------------------------------------------------------------------------
# Frozen thresholds, final rows and scoring configuration


def frozen_thresholds(db, weights, *, through=BURN_IN_CUTOFF,
                      grade_cutoff=None, label_resolver=None):
    """Frozen threshold grid from authoritative played FPTS before burn-in.

    Only labels with ``labelStatus == 'authoritative'`` under the shared
    verified target-label adapter enter the frozen grid.  Provisional,
    legacy-diagnostic, pending, DNP, future/expired and corrupt training rows
    are excluded and reported separately with their labelled diagnostic values
    where computable.
    """
    cutoff_info = _default_grade_cutoff_info(db, explicit=grade_cutoff)
    if label_resolver is None:
        label_resolver = replay_targets.TargetLabelResolver(
            db, scoring_weights=weights, grade_cutoff=cutoff_info["value"])
    values = []
    status_counts = Counter()
    reason_counts = Counter()
    diagnostic_samples = defaultdict(list)
    for game, player, body, day, known_from in db.execute(
            "SELECT game,player,body,date,known_from FROM appearances "
            "WHERE date<?", (through,)):
        row = service.unpack(body)
        row["player"] = str(row.get("player", player))
        row["game"] = str(row.get("game", game))
        row["date"] = str(row.get("date", day))[:10]
        label = label_resolver.label(
            row["game"], row["player"], target_date=row["date"],
            prediction_origin=None)
        status = label.get("labelStatus")
        status_counts[status] += 1
        for reason in ([label.get("reason")] if label.get("reason") else []) + list(
                label.get("reasons") or []):
            reason_counts[str(reason)] += 1
        if status == replay_targets.LABEL_AUTHORITATIVE:
            value = _finite_number(label.get("labelValue"))
            if value is not None:
                values.append(value)
        else:
            value = replay_targets._finite(label.get("diagnosticValue"))
            if value is None:
                value = replay_targets._finite(label.get("provisionalFpts"))
            if value is not None and len(diagnostic_samples[status]) < 5:
                diagnostic_samples[status].append(value)
    grid = calibration.score_thresholds(values, THRESHOLD_QUANTILES)
    thresholds = list(dict.fromkeys([*grid, float(REFERENCE_SCORE_TO_BEAT)]))
    thresholds = sorted(float(value) for value in thresholds)
    diagnostics = {
        "statusCounts": dict(sorted(status_counts.items())),
        "excludedFromGridCount": sum(
            count for status, count in status_counts.items()
            if status != replay_targets.LABEL_AUTHORITATIVE),
        "reasonCounts": dict(sorted(reason_counts.items())),
        "provisionalSampleValues": diagnostic_samples.get(
            replay_targets.LABEL_PROVISIONAL, []),
        "legacyDiagnosticSampleValues": diagnostic_samples.get(
            replay_targets.LABEL_LEGACY_DIAGNOSTIC, []),
        "sampleValuesByStatus": {
            str(key): list(value)
            for key, value in sorted(diagnostic_samples.items())},
    }
    return thresholds, {
        "grid": [float(value) for value in grid],
        "reference": float(REFERENCE_SCORE_TO_BEAT),
        "thresholds": thresholds,
        "quantiles": list(THRESHOLD_QUANTILES),
        "source": ("authoritative played-game actual FPTS strictly before "
                   f"{through}, plus reference threshold {REFERENCE_SCORE_TO_BEAT}"),
        "trainingGames": len(values),
        "excludedFromGrid": diagnostics["excludedFromGridCount"],
        "gradeCutoff": cutoff_info.get("value"),
        "gradeCutoffSemantics": cutoff_info.get("semantics"),
        "gradeCutoffAuthoritative": bool(cutoff_info.get("authoritativeCutoff")),
        "labelContractVersion": replay_targets.REPLAY_TARGET_CONTRACT_VERSION,
        "diagnosticSummary": diagnostics,
        "strictRule": "FPTS > threshold; ties are losses",
    }


def _load_final_rows(db, *, grade_cutoff=None, scoring_weights=None,
                     label_resolver=None):
    """Completed appearance rows per (game, player), used only for grading.

    When ``grade_cutoff``/``label_resolver`` is supplied the selected revision
    is annotated with its observed availability and completion provenance.
    The raw helper remains available for callers that only need current rows.
    """
    rows = {}
    if label_resolver is not None:
        # Iterate stored keys and resolve the selected as-of revision label;
        # the label carries the selected record plus availability metadata.
        keys = set()
        for game, player in db.execute("SELECT game,player FROM appearances"):
            keys.add((str(game), str(player)))
        try:
            for game, player in db.execute(
                    "SELECT DISTINCT game,player FROM appearance_revisions"):
                keys.add((str(game), str(player)))
        except sqlite3.OperationalError:
            pass
        for game, player in sorted(keys):
            label = label_resolver.label(game, player)
            row = label.get("record")
            if not isinstance(row, dict):
                continue
            row = dict(row)
            row["player"] = str(row.get("player", player))
            row["game"] = str(row.get("game", game))
            row["date"] = str(row.get("date", ""))[:10]
            row["_known_from"] = label.get("labelAvailableAt")
            row["_known_until"] = label.get("labelKnownUntil")
            row["_revisionId"] = label.get("labelRevisionId")
            row["_bodySha256"] = label.get("labelRevisionHash")
            row["_legacyBlank"] = bool(
                (label.get("appearance") or {}).get("legacyBlank"))
            row["_labelStatus"] = label.get("labelStatus")
            row["_completionCheck"] = label.get("completionCheck")
            rows[(game, player)] = row
        return rows
    for game, player, body, day, known_from in db.execute(
            "SELECT game,player,body,date,known_from FROM appearances"):
        row = service.unpack(body)
        row["player"] = str(row.get("player", player))
        row["game"] = str(row.get("game", game))
        row["date"] = str(row.get("date", day))[:10]
        row["_known_from"] = str(known_from) if known_from else None
        rows[(row["game"], row["player"])] = row
    return rows


def load_snapshot_config(db, *, league=None, season=None, roster=None,
                         origin=None):
    """Scoped saved snapshot league/scoring configuration.

    C24: selection is delegated to the canonical scoped snapshot selector so a
    replay configured for one league/season cannot take another league's newer
    snapshot.  Without a requested league, multiple eligible leagues are
    reported as ambiguous (None) rather than silently choosing the newest.
    """
    try:
        index = replay_origin.EvidenceIndex(db)
        selection = index.select_snapshot_at(
            origin, league=league, season=season, roster=roster,
            purpose="snapshot_config", require_scoring=True,
            allow_future=(origin is None))
    except Exception:
        return None
    if not selection.get("available"):
        return None
    snapshot = selection["snapshot"]
    body = snapshot.get("body") or {}
    weights = {
        str(key): float(value)
        for key, value in (body.get("scoringWeights") or {}).items()
    }
    if not weights:
        return None
    provenance = selection.get("provenance") or {}
    computed_version = model.scoring_version(weights)
    return {
        "leagueId": str(provenance.get("leagueId")
                        or body.get("leagueId") or snapshot.get("league")),
        "rosterId": str(provenance.get("snapshotRosterId")
                        or body.get("rosterId") or snapshot.get("roster")),
        "issuedAt": (body.get("issuedAt") or snapshot.get("issued")
                     or provenance.get("snapshotIssuedAt")),
        "dataThrough": body.get("dataThrough"),
        "modelVersion": body.get("modelVersion"),
        "season": provenance.get("season"),
        "snapshotSeason": provenance.get("snapshotSeason"),
        "seasonBasis": provenance.get("seasonBasis"),
        "seasonInferred": bool(provenance.get("seasonInferred")),
        "seasonProvisional": bool(provenance.get("seasonProvisional")),
        "scoringVersion": body.get("scoringVersion") or computed_version,
        "computedScoringVersion": computed_version,
        "scoringWeights": weights,
        "scoringWeightsSha256": provenance.get("scoringWeightsSha256"),
        "snapshotDigest": provenance.get("snapshotDigest"),
        "snapshotRevision": provenance.get("snapshotRevision"),
        "observationDigest": provenance.get("observationDigest"),
        "requestedLeague": provenance.get("requestedLeague"),
        "requestedSeason": provenance.get("requestedSeason"),
        "requestedRoster": provenance.get("requestedRoster"),
        "rosterMatch": provenance.get("rosterMatch"),
        "scoringSource": ("origin_snapshot" if origin is not None
                          else "latest_snapshot_display_only"),
        "scoringSourceClass": provenance.get("scoringSourceClass"),
        "scoringSourceIdentity": provenance.get("scoringSourceIdentity"),
        "scoringAvailability": provenance.get("scoringAvailability"),
        "scoringObservedAt": provenance.get("scoringObservedAt"),
        "scoringSourceVerified": bool(
            provenance.get("scoringSourceVerified")),
        "scoringProvenanceStatus": provenance.get("scoringProvenanceStatus"),
        "configurationClass": (provenance.get("configurationClass")
                               or "historical_origin_snapshot"),
        "strictPointInTime": bool(origin is not None
                                  and provenance.get("strictPointInTime")),
        "configurationSource": "saved_snapshot_scoped",
        "scopeContractVersion": getattr(
            replay_origin, "SNAPSHOT_SCOPE_CONTRACT_VERSION",
            "c24-league-season-scope-1"),
        "selectionBasis": provenance.get("selectionBasis"),
        "candidateCount": provenance.get("candidateCount"),
    }


def load_replay_schedule(db, *, league=None):
    """Saved schedule with task-5 overlay when present, labelled provisional."""
    try:
        schedule = weekly_validation._load_schedule(db, league=league)
        schedule["available"] = True
        return schedule
    except (ValueError, KeyError, TypeError, sqlite3.Error) as error:
        return {
            "available": False,
            "reason": f"SCHEDULE_METADATA_UNAVAILABLE:{type(error).__name__}",
            "detail": str(error),
            "games": [],
            "byId": {},
            "teams": {},
            "weekStarts": {},
            "resolution": {"grouping": "unavailable"},
            "grouping": "unavailable",
        }


def _schedule_team_maps(schedule):
    teams = {str(key): str(value) for key, value in (schedule.get("teams") or {}).items()}
    reverse = {abbr: team_id for team_id, abbr in teams.items()}
    return teams, reverse


def _origin_cache_get(cache, builder, target_date, issue_time, weights, *, fit_missing=True):
    key = (_date_text(target_date), _norm_ts(issue_time))
    if key not in cache:
        origin = _call_origin_builder(builder, target_date, issue_time)
        origin = ensure_origin(origin, weights, fit_missing=fit_missing)
        origin["_originCacheKey"] = key
        cache[key] = origin
    return cache[key]


def _case_origin_summary(origin):
    provenance = origin.get("provenance") or {}
    return {
        "source": origin.get("source") or provenance.get("source"),
        "originBuilder": origin.get("originSource") or provenance.get("originBuilder"),
        "targetDate": origin.get("targetDate"),
        "issueTime": origin.get("issueTime"),
        "calibrationAvailable": origin.get("calibration") is not None,
        "calibrationFitThrough": origin.get("calibrationThrough"),
        "calibrationMethod": (origin.get("calibration") or {}).get("method"),
        "calibrationModelVersion": (origin.get("calibration") or {}).get("modelVersion"),
        "closingFitAvailable": origin.get("closingFit") is not None,
        "closingModelAvailable": bool((origin.get("closingFit") or {}).get("version")),
        "hmmAvailable": origin.get("hmm") is not None,
        "hmmThrough": (origin.get("hmm") or {}).get("through"),
        "rolePriorsAvailable": origin.get("rolePriors") is not None,
        "rolePriorsThrough": (origin.get("rolePriors") or {}).get("through"),
        "artifactReasons": list(origin.get("artifactReasons") or []),
    }


def _filtered_rows(origin, player_id, target_date):
    """Point-in-time rows strictly before target date, sorted deterministically."""
    rows = origin.get("histories", {}).get(str(player_id), [])
    cutoff = _date_text(target_date)
    return sorted(
        (row for row in rows if str(row.get("date", ""))[:10] < cutoff),
        key=lambda row: (str(row.get("date", "")), str(row.get("game", ""))),
    )


def _played_count(rows, before_date):
    cutoff = _date_text(before_date)
    count = 0
    for row in rows:
        if str(row.get("date", ""))[:10] >= cutoff:
            continue
        try:
            if float(row.get("min", 0) or 0) > 0:
                count += 1
        except (TypeError, ValueError):
            continue
    return count


# ---------------------------------------------------------------------------
# Per-game production-equivalent and form replay


def _run_production_arm(*, origin, player, game, rows, weights, injury, issue_time,
                        target_date, scoring_version, league, seed, home_numeric,
                        away_numeric):
    """Normal refresh forecast path with one common seed and draw count."""
    provenance = origin.get("provenance") or {}
    result_entry = {
        "available": False,
        "source": "internal_rolling_replay",
        "modelVersion": model.VERSION,
        "forecastBasis": None,
        "seed": int(seed),
        "drawsRequested": FORECAST_DRAWS,
    }
    hmm = origin.get("hmm")
    events = (origin.get("eventsByPlayer") or {}).get(str(player["id"]), [])
    role_context = None
    if hmm is not None:
        try:
            role_context = form.role_forecast_context(
                rows, player, as_of=issue_time, hmm_params=hmm,
                cutoff_date=origin.get("cutoffDate") or target_date,
                target_date=target_date, pace_by_game=origin.get("paceByGame"),
                events=events)
        except (ValueError, KeyError, TypeError, ZeroDivisionError) as error:
            role_context = None
            result_entry["roleContextReason"] = f"ROLE_CONTEXT_ERROR:{type(error).__name__}"
    try:
        profile = model.make_profile(rows, player.get("nbaTeamId") or player["team"],
                                     _date(target_date), role_context=role_context)
    except (ValueError, KeyError, TypeError, ZeroDivisionError) as error:
        profile = None
        result_entry["profileReason"] = f"PROFILE_ERROR:{type(error).__name__}"
    team_history = origin.get("teamHistory")
    matchup = None
    if team_history is not None:
        opponent_numeric = (str(game.get("away_numeric")) if player["team"] == game["home"]
                            else str(game.get("home_numeric")))
        if not opponent_numeric:
            opponent_numeric = None
        try:
            matchup = team_history.context(
                str(player.get("nbaTeamId")), opponent_numeric, _date_text(target_date))
        except (ValueError, KeyError, TypeError) as error:
            matchup = None
            result_entry["matchupReason"] = f"MATCHUP_ERROR:{type(error).__name__}"
    closing_probability = None
    closing_fit = origin.get("closingFit")
    if closing_fit and profile and (profile.get("closingModel") or {}).get("available"):
        if home_numeric and away_numeric:
            try:
                closing_probability = closing_model.pregame_close_probability(
                    closing_fit, team_history, home_numeric, away_numeric,
                    _date_text(target_date))
            except (ValueError, KeyError, TypeError) as error:
                result_entry["closingReason"] = f"CLOSING_PROBABILITY_ERROR:{type(error).__name__}"
        else:
            result_entry["closingReason"] = "CLOSING_TEAM_ID_UNAVAILABLE"
    elif closing_fit is None:
        result_entry["closingReason"] = "CLOSING_HISTORY_UNAVAILABLE"
    elif profile is None:
        result_entry["closingReason"] = "PROFILE_UNAVAILABLE"
    elif not (profile.get("closingModel") or {}).get("available"):
        result_entry["closingReason"] = "CLOSING_PROFILE_UNAVAILABLE"
    calibration_artifact = origin.get("calibration")
    injury_input = injury if isinstance(injury, dict) else None
    try:
        forecast_result = model.forecast(
            player, game, rows, weights, injury_input, n=FORECAST_DRAWS,
            profile=profile, matchup=matchup, calibration=calibration_artifact,
            role_context=role_context, closing_probability=closing_probability,
            seed=int(seed))
    except (ValueError, KeyError, TypeError, ZeroDivisionError, ArithmeticError) as error:
        result_entry["reason"] = f"PRODUCTION_FORECAST_ERROR:{type(error).__name__}"
        return result_entry
    basis = forecast_result.get("forecastBasis")
    result_entry.update({
        "forecastBasis": basis,
        "reasonCodes": list(forecast_result.get("reasonCodes") or []),
        "calibrationStatus": forecast_result.get("calibrationStatus"),
        "historicalBlendWeight": forecast_result.get("historicalBlendWeight"),
        "roleModelApplied": bool(forecast_result.get("roleModel")),
        "matchupApplied": bool((forecast_result.get("matchup") or {}).get("appliedToProjection")),
        "closingScenarios": forecast_result.get("closingScenarios"),
        "closingProbability": closing_probability,
        "availability": forecast_result.get("availability"),
        "hasQuarterFeatures": "rates" in (profile or {}),
        "roleContextAvailable": role_context is not None,
        "teammateContext": None,
        "teammateContextAvailable": False,
        "historicalStatusConditioning": injury_input is not None,
        "calibrationArtifactVersion": (calibration_artifact or {}).get("modelVersion"),
        "calibrationArtifactThrough": (calibration_artifact or {}).get("through"),
        "countStats": list((calibration_artifact or {}).get("countStats") or []),
        "boxScoreCountStats": list((calibration_artifact or {}).get("boxScoreCountStats") or []),
        "originArtifactReasons": list(origin.get("artifactReasons") or []),
    })
    if basis == "official_status_zero":
        draws = np.zeros(FORECAST_DRAWS, dtype=float)
    elif basis == "unavailable":
        result_entry["reason"] = "FORECAST_UNAVAILABLE:" + ",".join(
            forecast_result.get("reasonCodes") or ["NO_PLAYED_HISTORY"])
        return result_entry
    else:
        draws = _norm_draws(forecast_result.get("_draws"), FORECAST_DRAWS)
        if draws is None:
            result_entry["reason"] = "FORECAST_DRAWS_UNAVAILABLE_OR_INVALID"
            return result_entry
    result_entry["available"] = True
    result_entry["draws"] = draws
    return result_entry


def _run_form_arms(*, origin, player, game, weights, upcoming, rows, issue_time,
                   target_date, seed, deployed_basis=None):
    """Build lookup form scenarios once and expose the three predeclared arms."""
    arms = {
        arm: {
            "available": False,
            "source": "form_lookup_scenario",
            "drawsRequested": SCENARIO_DRAWS,
            "intervalDrawsRequested": INTERVAL_DRAWS,
            "seed": int(seed),
        }
        for arm in FORM_ARMS
    }
    hmm = origin.get("hmm")
    priors = origin.get("rolePriors")
    if hmm is None:
        for entry in arms.values():
            entry["reason"] = "ROLE_HMM_UNAVAILABLE"
        return arms
    if priors is None:
        for entry in arms.values():
            entry["reason"] = "ROLE_PRIORS_UNAVAILABLE"
        return arms
    events = (origin.get("eventsByPlayer") or {}).get(str(player["id"]), [])
    try:
        form_result, captured = form.build_form(
            rows, player, weights, [upcoming], hmm_params=hmm, role_priors=priors,
            pace_by_game=origin.get("paceByGame"), as_of=issue_time,
            cutoff_date=_date_text(target_date), events=events,
            scenario_draws=SCENARIO_DRAWS, interval_draws=INTERVAL_DRAWS,
            capture_draws=True, scenario_seed=int(seed))
    except (ValueError, KeyError, TypeError, ZeroDivisionError, IndexError) as error:
        for entry in arms.values():
            entry["reason"] = f"FORM_BUILD_ERROR:{type(error).__name__}"
        return arms
    scenarios = form_result.get("scenarios") or []
    scenario_row = next(
        (row for row in scenarios
         if str(row.get("gameId")) == str(game.get("gameId") or game.get("id"))),
        scenarios[0] if scenarios else None,
    )
    gate = (scenario_row or {}).get("updatedEfficiencyGate") or {}
    gate_compact = {
        "included": bool(gate.get("included")),
        "updatedShotTypes": list(gate.get("updatedShotTypes") or []),
        "reasons": list(gate.get("reasons") or []),
    }
    captured_game = (captured or {}).get(str(game.get("gameId") or game.get("id"))) or {}
    scenario_map = (scenario_row or {}).get("scenarios") or {}
    for arm, scenario_name in (
            ("formPriorRole", "priorRoleBaselineConversion"),
            ("formCurrentRole", "currentRoleBaselineConversion"),
            ("formUpdatedEfficiency", "currentRoleUpdatedEfficiency")):
        entry = arms[arm]
        entry["scenarioName"] = scenario_name
        entry["updatedEfficiencyGate"] = gate_compact
        if deployed_basis is not None:
            entry["deployedForecastBasis"] = deployed_basis
        if scenario_name == "currentRoleUpdatedEfficiency":
            if not gate.get("included") or captured_game.get(scenario_name) is None:
                entry["reason"] = "UPDATED_EFFICIENCY_GATE_WITHHELD"
                continue
        elif scenario_map.get(scenario_name) is None:
            entry["reason"] = "FORM_SCENARIO_UNAVAILABLE"
            continue
        draws = _norm_draws(captured_game.get(scenario_name), SCENARIO_DRAWS)
        if draws is None:
            entry["reason"] = "FORM_SCENARIO_DRAWS_UNAVAILABLE_OR_INVALID"
            continue
        entry["available"] = True
        entry["draws"] = draws
        entry["formVersion"] = form_result.get("formVersion")
        entry["hmmVersion"] = form_result.get("hmmVersion")
        entry["stateVersion"] = form_result.get("stateVersion")
        entry["asOf"] = form_result.get("asOf")
        entry["git"] = None
    return arms


def _case_uses_label(label, opportunity=None, *, diagnostic_only=False,
                     fixture_marker=None, schedule_verified=True):
    if fixture_marker or diagnostic_only:
        return False
    if opportunity is not None and not opportunity.get("authoritative"):
        return False
    if not schedule_verified:
        return False
    return label.get("labelStatus") == replay_targets.LABEL_AUTHORITATIVE


def build_game_case(*, target_row=None, actual=None, origin, schedule, weights,
                    league, scoring_version, injury=None, target_label=None,
                    opportunity=None, label_lookup=None, grade_cutoff=None,
                    fixture_markers=None, diagnostic_only=False,
                    authoritative_override=None):
    """Build one player-game case with production and form arms, or an exclusion.

    Normal replay calls supply a pregame ``opportunity`` and a verified
    ``target_label`` resolved at the declared cutoff; forecast arms never read
    ``actual`` or the outcome row.  The legacy direct-call form
    (``target_row`` + numeric ``actual``) remains supported for contract tests
    and labels the built case diagnostic unless a verified label is supplied.
    """
    if target_row is None:
        target_row = {}
    if opportunity is not None:
        target_date = str(
            opportunity.get("targetDate") or target_row.get("date", ""))[:10]
        pid = str(target_row.get("player") or opportunity.get("playerId"))
        game_id = str(target_row.get("game") or opportunity.get("gameId"))
    else:
        target_date = str(target_row.get("date", ""))[:10]
        pid = str(target_row.get("player"))
        game_id = str(target_row.get("game"))
    issue = target_date + "T00:00:00+00:00"
    scheduled = (schedule.get("byId") or {}).get(game_id) if schedule and schedule.get("available") else None
    if not scheduled and schedule and schedule.get("available"):
        scheduled = next(
            (game for game in (schedule.get("games") or [])
             if str(game.get("id") or game.get("gameId")) == game_id), None)
    if not scheduled:
        return None, "SCHEDULE_METADATA_UNAVAILABLE"
    tipoff = (scheduled.get("verifiedTipoff") or scheduled.get("effectiveTipoff")
              or scheduled.get("tipoff") or scheduled.get("scheduledTipoff"))
    if not tipoff:
        return None, "SCHEDULE_TIPOFF_UNAVAILABLE"
    try:
        if _parse_ts(str(tipoff)) <= _parse_ts(issue):
            return None, "forecast_issue_at_or_after_tipoff"
    except ValueError:
        return None, "SCHEDULE_TIPOFF_INVALID"
    teams, reverse = _schedule_team_maps(schedule)
    team_numeric = target_row.get("team")
    if team_numeric is None and opportunity is not None:
        team_abbr_hint = opportunity.get("team")
        team_numeric = reverse.get(team_abbr_hint, team_abbr_hint)
    team_numeric = str(team_numeric)
    team_abbr = teams.get(team_numeric)
    if not team_abbr and opportunity is not None:
        team_abbr = opportunity.get("team")
    if not team_abbr:
        return None, "TEAM_IDENTITY_UNAVAILABLE"
    home = str(scheduled.get("home"))
    away = str(scheduled.get("away"))
    if team_abbr not in {home, away}:
        return None, "SCHEDULE_TEAM_MISMATCH"
    opponent_abbr = away if team_abbr == home else home
    # Team/opponent come from the origin-known schedule/opportunity, never
    # from a later actual outcome row.
    if opportunity is not None and opportunity.get("opponent"):
        opponent_abbr = str(opportunity.get("opponent"))
    opponent_numeric = reverse.get(opponent_abbr)
    home_numeric = reverse.get(home)
    away_numeric = reverse.get(away)
    week = scheduled.get("week")
    if opportunity is not None and opportunity.get("week") is not None:
        week = opportunity.get("week")
    if week is None:
        return None, "SCHEDULE_WEEK_UNAVAILABLE"
    week = int(week)
    rows = _filtered_rows(origin, pid, target_date)
    events = (origin.get("eventsByPlayer") or {}).get(pid, [])
    player = {"id": pid, "team": team_abbr, "nbaTeamId": team_numeric,
              "playerId": pid}
    game = {
        "id": game_id, "gameId": game_id, "week": week, "date": target_date,
        "home": home, "away": away, "tipoff": tipoff,
        "home_numeric": home_numeric, "away_numeric": away_numeric,
        "weekAssignmentSource": scheduled.get("weekAssignmentSource") or "provisional_saved_schedule_week",
        "weekAssignmentVerified": bool(scheduled.get("weekAssignmentVerified", False)),
    }
    seed = case_seed(league, pid, game_id, issue, scoring_version)
    production = _run_production_arm(
        origin=origin, player=player, game=game, rows=rows, weights=weights,
        injury=injury,
        issue_time=issue, target_date=target_date,
        scoring_version=scoring_version, league=league, seed=seed,
        home_numeric=home_numeric, away_numeric=away_numeric)
    team_history = origin.get("teamHistory")
    matchup = None
    if team_history is not None and opponent_numeric:
        try:
            matchup = team_history.context(team_numeric, opponent_numeric, target_date)
        except (ValueError, KeyError, TypeError):
            matchup = None
    pace_factor = (float(matchup["estimatedPace"]) / 100.0
                   if matchup and matchup.get("estimatedPace") else 1.0)
    upcoming = {
        "gameId": game_id, "id": game_id, "date": target_date, "week": week,
        "opponent": opponent_abbr, "tipoff": tipoff,
        "forecastBasis": production.get("forecastBasis") or "assumes_playing",
        "availability": production.get("availability"),
        "forecastId": None, "paceFactor": pace_factor,
    }
    form_arms = _run_form_arms(
        origin=origin, player=player, game=game, weights=weights,
        upcoming=upcoming, rows=rows, issue_time=issue,
        target_date=target_date, seed=seed,
        deployed_basis=production.get("forecastBasis"))
    arms = {"deployedProduction": production, **form_arms}
    origin_summary = _case_origin_summary(origin)
    origin_summary.update({
        "historicalStatusConditioningAvailable": any(
            bool((origin.get("injuries") or {})) for _ in (0,)),
        "historicalStatusNote": (
            "no archived pre-tip status-zero conditioning"
            if not (origin.get("injuries") or {}) else "injected origin status conditioning"),
    })
    case_id = player_game_case_id(pid, game_id, target_date, issue, scoring_version)
    if target_label is None:
        if label_lookup is not None:
            target_label = label_lookup(
                game_id, pid, target_date=target_date,
                prediction_origin=issue, case_id=case_id,
                opportunity=opportunity, requested_game_id=game_id,
                fixture_markers=fixture_markers)
        else:
            target_label = replay_targets.resolve_target_label(
                source_row=target_row if target_row else None,
                game_id=game_id, player_id=pid, target_date=target_date,
                prediction_origin=issue, grade_cutoff=grade_cutoff,
                scoring_weights=weights, case_id=case_id,
                requested_game_id=game_id, opportunity=opportunity,
                fixture_markers=fixture_markers)
    label_status = target_label.get("labelStatus")
    value = None
    if label_status in (replay_targets.LABEL_AUTHORITATIVE,
                        replay_targets.LABEL_LEGACY_DIAGNOSTIC):
        value = _finite_number(target_label.get("labelValue"))
    if value is None and actual is not None and label_status in (
            replay_targets.LABEL_AUTHORITATIVE,
            replay_targets.LABEL_LEGACY_DIAGNOSTIC,
            replay_targets.LABEL_PROVISIONAL):
        value = _finite_number(actual)
    if opportunity is None:
        fixture_marker = (target_label.get("fixtureMarker")
                          or replay_targets.is_fixture_marked(target_row))
        schedule_verified = _schedule_membership_verified(schedule, issue)[0]
        opportunity_authoritative = bool(target_label.get("gradeCutoffAuthoritative")
                                         and schedule_verified)
    else:
        fixture_marker = (opportunity.get("fixtureMarker")
                          or target_label.get("fixtureMarker"))
        schedule_verified = bool(opportunity.get("scheduleVerified", True))
        opportunity_authoritative = bool(opportunity.get("authoritative"))
    authoritative = _case_uses_label(
        target_label, opportunity, diagnostic_only=diagnostic_only,
        fixture_marker=fixture_marker, schedule_verified=schedule_verified)
    if authoritative_override is not None:
        authoritative = bool(authoritative_override) and (
            label_status == replay_targets.LABEL_AUTHORITATIVE
            and not fixture_marker)
    forecast_digest = {}
    for arm, entry in arms.items():
        if not isinstance(entry, dict):
            continue
        draws = entry.get("draws")
        if isinstance(draws, np.ndarray):
            forecast_digest[arm] = {
                "available": bool(entry.get("available")),
                "draws": int(draws.size),
                "sha256": hashlib.sha256(draws.tobytes()).hexdigest(),
                "forecastBasis": entry.get("forecastBasis"),
            }
        else:
            forecast_digest[arm] = {
                "available": bool(entry.get("available")),
                "reason": entry.get("reason"),
                "forecastBasis": entry.get("forecastBasis"),
            }
    case = {
        "caseId": case_id,
        "caseType": "player_game",
        "playerId": pid,
        "gameId": game_id,
        "date": target_date,
        "week": week,
        "weekBlock": f"week:{week}",
        "issueTime": issue,
        "scoringVersion": scoring_version,
        "actualFpts": float(value) if value is not None else None,
        "diagnosticFpts": target_label.get("diagnosticValue"),
        "team": team_abbr,
        "opponent": opponent_abbr,
        "evidenceBlock": evidence_block_for_date(target_date),
        "predictionSource": origin.get("source") or "internal_rolling_replay",
        "origin": origin_summary,
        "arms": arms,
        "forecastDigest": forecast_digest,
        "updatedEfficiencyGate": (
            form_arms["formUpdatedEfficiency"].get("updatedEfficiencyGate")
            if form_arms else None),
        "seed": int(seed),
        "authoritative": bool(authoritative),
        "diagnosticOnly": not bool(authoritative),
        "targetLabel": replay_targets.compact_label(target_label),
        "targetLabelStatus": label_status,
        "targetLabelEligibility": target_label.get("labelEligibility"),
        "gradeCutoff": target_label.get("gradeCutoff"),
        "opportunity": opportunity,
        "provenance": {
            "source": origin.get("source") or "internal_rolling_replay",
            "originBuilder": origin.get("originSource"),
            "scheduleGrouping": (schedule.get("resolution") or {}).get("grouping")
            or schedule.get("grouping"),
            "scheduleWeekAssignmentSource": scheduled.get("weekAssignmentSource"),
            "scheduleWeekAssignmentVerified": bool(scheduled.get("weekAssignmentVerified", False)),
            "scheduleKnownFrom": schedule.get("knownFrom"),
            "scheduleKnownAfterOrigin": bool(
                schedule.get("knownFrom")
                and _norm_ts(schedule.get("knownFrom")) > _norm_ts(issue)),
            "scheduleMembershipVerified": bool(schedule_verified),
            "matchupApplied": bool(production.get("matchupApplied")),
            "closingHistoryAvailable": origin.get("closingFit") is not None,
            "calibrationAvailable": origin.get("calibration") is not None,
            "calibrationMethod": (origin.get("calibration") or {}).get("method"),
            "statusConditioning": "injected" if injury is not None else "unavailable_historical",
            "injuryAtOrigin": copy.deepcopy(injury) if isinstance(injury, dict) else None,
            "targetLabelStatus": label_status,
            "targetLabelRevisionId": target_label.get("labelRevisionId"),
            "targetLabelRevisionHash": target_label.get("labelRevisionHash"),
            "targetLabelKnownAt": target_label.get("outcomeKnownAt"),
            "targetOutcomeId": target_label.get("outcomeId"),
            "gradeCutoff": target_label.get("gradeCutoff"),
            "approximationLabels": list(
                dict.fromkeys((target_label.get("approximationLabels") or [])
                              + ((opportunity or {}).get("approximationLabels") or []))),
            "fixtureMarker": fixture_marker,
        },
    }
    return case, None


def _schedule_dates_in_range(schedule, start_text, end_text):
    by_date = defaultdict(list)
    if not isinstance(schedule, dict) or not schedule.get("available", True):
        return by_date
    for game in (schedule.get("games") or schedule.get("byId", {}).values()):
        if not isinstance(game, dict):
            continue
        day = str(game.get("date") or "")[:10]
        if start_text <= day <= end_text:
            by_date[day].append(game)
    for day in by_date:
        by_date[day].sort(key=lambda g: str(g.get("id") or g.get("gameId")))
    return by_date


def build_game_cases(db, *, schedule, origin_builder, weights, league, scoring_version,
                     start, end, max_per_date=MAX_CASES_PER_DATE, fit_origins=True,
                     origin_cache=None, final_rows=None, grade_cutoff=None,
                     label_resolver=None, diagnostic_only=False):
    """Select pregame player-game opportunities and attach verified outcomes.

    Week/day opportunities are built from the origin-known schedule and the
    origin builder's origin-known player/team history *before* outcome
    attachment.  Forecast distributions are computed for every eligible
    scheduled opportunity conditional on playing; the verified target label is
    attached afterwards at the declared grading cutoff.  Pending/DNP/
    provisional/unavailable outcomes never become authoritative cases but are
    reported separately with their label disposition and forecast digest.
    """
    cutoff_info = _default_grade_cutoff_info(
        db, schedule=schedule, explicit=grade_cutoff)
    effective_cutoff = cutoff_info.get("value")
    if label_resolver is None:
        if final_rows is not None:
            label_resolver = replay_targets.label_lookup_from_rows(
                final_rows, scoring_weights=weights,
                grade_cutoff=effective_cutoff)
        else:
            label_resolver = replay_targets.TargetLabelResolver(
                db, scoring_weights=weights, grade_cutoff=effective_cutoff)
    start_text, end_text = _date_text(start), _date_text(end)
    origin_cache = origin_cache if origin_cache is not None else {}
    excluded = Counter()
    selection = {
        "dateRange": [start_text, end_text],
        "maxPerDate": None if max_per_date is None else int(max_per_date),
        "byDate": {},
        "supersededRevisionRowsInRange": 0,
        "gradeCutoff": effective_cutoff,
        "gradeCutoffSource": cutoff_info.get("source"),
        "scheduleAvailable": bool(schedule and schedule.get("available", True)),
        "scheduleReason": (
            None if (schedule and schedule.get("available", True))
            else ((schedule or {}).get("reason")
                  or "SCHEDULE_METADATA_UNAVAILABLE")),
    }
    try:
        selection["supersededRevisionRowsInRange"] = int(db.execute(
            "SELECT COUNT(*) FROM appearance_revisions WHERE date>=? AND date<=?",
            (start_text, end_text)).fetchone()[0])
    except sqlite3.OperationalError:
        selection["supersededRevisionRowsInRange"] = 0
    schedule_dates = _schedule_dates_in_range(schedule, start_text, end_text)
    cases = []
    diagnostic_cases = []
    pending_records = []
    opportunities_all = []
    outcome_labels = []
    fixture_marker = replay_targets.is_fixture_marked(schedule)
    fixture_marker = fixture_marker or replay_targets.is_fixture_marked(
        schedule.get("resolution") if isinstance(schedule, dict) else None)

    for day in sorted(schedule_dates):
        day_games = schedule_dates[day]
        issue = day + "T00:00:00+00:00"
        if not schedule.get("available", True):
            excluded["SCHEDULE_METADATA_UNAVAILABLE"] += len(day_games)
            selection["byDate"][day] = {
                "scheduledOpportunities": 0,
                "selectedCases": 0,
                "authoritativeCases": 0,
                "diagnosticCases": 0,
                "pendingOutcomes": 0,
                "excluded": {"SCHEDULE_METADATA_UNAVAILABLE": len(day_games)},
                "issueTime": issue,
            }
            continue
        schedule_verified, schedule_reason = _schedule_membership_verified(
            schedule, issue)
        origin = _origin_cache_get(
            origin_cache, origin_builder, day, issue, weights,
            fit_missing=fit_origins)
        teams, reverse = _schedule_team_maps(schedule)
        origin_fixture = (replay_targets.is_fixture_marked(origin)
                          or fixture_marker)
        team_games_by_abbr = defaultdict(list)
        for game in day_games:
            gid = str(game.get("id") or game.get("gameId"))
            for side in ("home", "away"):
                abbr = game.get(side)
                if abbr:
                    team_games_by_abbr[str(abbr)].append(gid)
        prior_eligible = []
        date_excluded = Counter()
        for pid, rows in sorted((origin.get("histories") or {}).items()):
            pid = str(pid)
            prior_rows = sorted(
                (row for row in rows
                 if str(row.get("date", ""))[:10] < day
                 and float(row.get("min", 0) or 0) > 0),
                key=lambda row: (str(row.get("date", "")), str(row.get("game", ""))))
            if len(prior_rows) < MIN_PRIOR_PLAYED_APPEARANCES:
                date_excluded["FEWER_THAN_8_PRIOR_PLAYED_APPEARANCES"] += 1
                continue
            team_numeric = str(prior_rows[-1].get("team"))
            team_abbr = teams.get(team_numeric)
            if not team_abbr:
                team_abbr = str(prior_rows[-1].get("team"))
                if team_abbr not in team_games_by_abbr:
                    date_excluded["TEAM_IDENTITY_UNAVAILABLE"] += 1
                    continue
            game_ids = sorted(team_games_by_abbr.get(team_abbr) or [])
            if not game_ids:
                continue
            team_known_from = (prior_rows[-1].get("_known_from")
                               or prior_rows[-1].get("known_from")
                               or prior_rows[-1].get("knownFrom")
                               or prior_rows[-1].get("date"))
            for gid in game_ids:
                scheduled = (schedule.get("byId") or {}).get(gid) or next(
                    (g for g in day_games
                     if str(g.get("id") or g.get("gameId")) == gid), {})
                tipoff = (scheduled.get("verifiedTipoff")
                          or scheduled.get("effectiveTipoff")
                          or scheduled.get("tipoff")
                          or scheduled.get("scheduledTipoff"))
                if not tipoff:
                    date_excluded["SCHEDULE_TIPOFF_UNAVAILABLE"] += 1
                    continue
                try:
                    if _parse_ts(str(tipoff)) <= _parse_ts(issue):
                        date_excluded["forecast_issue_at_or_after_tipoff"] += 1
                        continue
                except ValueError:
                    date_excluded["SCHEDULE_TIPOFF_INVALID"] += 1
                    continue
                if scheduled.get("postponed") or scheduled.get("rescheduleUnresolved"):
                    date_excluded["reschedule_pending_verification"] += 1
                    continue
                digest = case_selection_digest(pid, gid, issue)
                prior_eligible.append(
                    (digest, pid, gid, team_numeric, team_known_from,
                     scheduled, len(prior_rows)))
        prior_eligible.sort(key=lambda item: (item[0], item[1], item[2]))
        capped = (prior_eligible if max_per_date is None
                  else prior_eligible[:max(0, int(max_per_date))])
        selected = 0
        auth_count = 0
        diag_count = 0
        pending_count = 0
        label_status_counts = Counter()
        for (_digest, pid, gid, team_numeric, team_known_from,
             scheduled, prior_count) in capped:
            case_id = player_game_case_id(pid, gid, day, issue, scoring_version)
            home = str(scheduled.get("home"))
            away = str(scheduled.get("away"))
            team_abbr = teams.get(team_numeric) or str(team_numeric)
            opponent_abbr = away if team_abbr == home else home
            tipoff = (scheduled.get("verifiedTipoff")
                      or scheduled.get("effectiveTipoff")
                      or scheduled.get("tipoff")
                      or scheduled.get("scheduledTipoff"))
            approx = list(dict.fromkeys(
                list((schedule.get("resolution") or {}).get("approximations") or [])
                + ([] if schedule_verified else [schedule_reason])
                + (["FIXTURE_DIAGNOSTIC_ONLY"] if origin_fixture else [])))
            opportunity = replay_targets.make_opportunity(
                case_id=case_id, scope="player_game", player_id=pid,
                target_date=day, prediction_origin=issue, league=league,
                season=(origin.get("provenance") or {}).get("season"),
                team=team_abbr, opponent=opponent_abbr, home=home, away=away,
                game_id=gid, game_ids=[gid], week=scheduled.get("week"),
                tipoff=tipoff,
                opportunity_source=(
                    "pregame_origin_schedule_roster_revision"
                    if schedule_verified else "legacy_schedule_provisional"),
                opportunity_evidence={
                    "scheduleGrouping": (schedule.get("resolution") or {}).get(
                        "grouping") or schedule.get("grouping"),
                    "scheduleKnownFrom": schedule.get("knownFrom"),
                    "scheduleRevisionId": (schedule.get("resolution") or {}).get(
                        "scheduleRevisionId"),
                    "scheduleMembershipVerified": bool(schedule_verified),
                    "scheduleMembershipReason": schedule_reason,
                    "teamSource": "latest_prior_played_appearance_at_origin",
                    "teamKnownFrom": team_known_from,
                    "priorPlayedBeforeTarget": prior_count,
                    "originSource": origin.get("source"),
                    "originBuilder": origin.get("originSource"),
                },
                authoritative=bool(schedule_verified and not origin_fixture
                                   and not diagnostic_only),
                diagnostic_only=bool(not schedule_verified or origin_fixture
                                     or diagnostic_only),
                approximation_labels=approx,
                requested_game_ids=[gid], eligible_game_ids=[gid],
                schedule_verified=bool(schedule_verified),
                schedule_known_after_origin=bool(
                    (schedule.get("knownFrom")
                     and _norm_ts(schedule.get("knownFrom")) > _norm_ts(issue))),
                team_source="latest_prior_played_appearance_at_origin",
                team_known_from=team_known_from,
                fixture_marker=(origin_fixture or None))
            opportunities_all.append(opportunity)
            injury = (origin.get("injuries") or {}).get((gid, pid))
            pseudo = {
                "date": day, "player": pid, "game": gid,
                "team": team_numeric, "opponent": reverse.get(opponent_abbr),
            }
            label = label_resolver.label(
                gid, pid, target_date=day, prediction_origin=issue,
                case_id=case_id, opportunity=opportunity,
                requested_game_id=gid,
                fixture_markers=(origin_fixture or None))
            outcome_labels.append(label)
            label_status_counts[label.get("labelStatus")] += 1
            case, reason = build_game_case(
                target_row=pseudo, actual=None, origin=origin,
                schedule=schedule, weights=weights, league=league,
                scoring_version=scoring_version, injury=injury,
                target_label=label, opportunity=opportunity,
                diagnostic_only=diagnostic_only,
                fixture_markers=opportunity.get("fixtureMarker"))
            if reason is not None:
                excluded[reason] += 1
                date_excluded[reason] += 1
                continue
            forecast_digest = {
                gid: case.get("forecastDigest")
                or {
                    arm: hashlib.sha256(
                        np.asarray(entry.get("draws"), dtype=float).tobytes()
                    ).hexdigest()
                    for arm, entry in (case["arms"] or {}).items()
                    if isinstance(entry, dict)
                    and isinstance(entry.get("draws"), np.ndarray)
                }
            }
            label_status = label.get("labelStatus")
            label_record = label.get("record") if isinstance(
                label.get("record"), dict) else None
            outcome_identity_violation = None
            if label_record is not None:
                actual_date = str(label_record.get("date") or "")[:10]
                if actual_date and actual_date != day:
                    outcome_identity_violation = (
                        "reschedule_pending_verification",
                        "actual outcome date differs from origin-known scheduled date")
                elif (label_record.get("team") is not None
                      and str(label_record.get("team")) != str(team_numeric)):
                    outcome_identity_violation = (
                        "team_changed_or_roster_unavailable",
                        "actual outcome team differs from origin-known team")
            usable_case = (label_status in (
                replay_targets.LABEL_AUTHORITATIVE,
                replay_targets.LABEL_LEGACY_DIAGNOSTIC)
                and outcome_identity_violation is None)
            if usable_case:
                cases.append(case)
                selected += 1
                if case.get("authoritative"):
                    auth_count += 1
                else:
                    diag_count += 1
                    diagnostic_cases.append(case)
            else:
                pending_count += 1
                pending_records.append({
                    "caseId": case_id,
                    "scope": "player_game",
                    "playerId": pid,
                    "gameId": gid,
                    "targetDate": day,
                    "week": scheduled.get("week"),
                    "issueTime": issue,
                    "gradeCutoff": label.get("gradeCutoff"),
                    "reason": (
                        outcome_identity_violation[0]
                        if outcome_identity_violation is not None
                        else (
                            "missing_final" if label_status == replay_targets.LABEL_PENDING
                            else ("excluded_nonappearance"
                                  if label_status == replay_targets.LABEL_EXCLUDED_NONAPPEARANCE
                                  else ("provisional_diagnostic_only"
                                        if label_status == replay_targets.LABEL_PROVISIONAL
                                        else "unavailable_target_label")))),
                    "detail": (
                        outcome_identity_violation[1]
                        if outcome_identity_violation is not None
                        else None),
                    "labelStatus": label_status,
                    "labelEligibility": label.get("labelEligibility"),
                    "diagnosticValue": label.get("diagnosticValue"),
                    "targetLabel": replay_targets.compact_label(label),
                    "opportunity": opportunity,
                    "forecastDigest": forecast_digest,
                    "forecastDrawHashes": forecast_digest,
                    "forecastGameIds": [gid],
                    "armsAvailable": {
                        arm: bool((case["arms"].get(arm) or {}).get("available"))
                        for arm in ARMS},
                    "authoritative": False,
                    "diagnosticOnly": True,
                })
        selection["byDate"][day] = {
            "scheduledOpportunities": len(prior_eligible),
            "capped": len(capped),
            "selectedCases": selected,
            "authoritativeCases": auth_count,
            "diagnosticCases": diag_count,
            "pendingOutcomes": pending_count,
            "eligibleBeforeCap": len(prior_eligible),
            "excluded": dict(sorted(date_excluded.items())),
            "issueTime": issue,
            "scheduleMembershipVerified": bool(schedule_verified),
            "scheduleMembershipReason": schedule_reason,
            "labelStatusCounts": dict(sorted(label_status_counts.items())),
        }
        for reason, count in date_excluded.items():
            excluded[reason] += count
    selection["excluded"] = dict(sorted(excluded.items()))
    selection["totalCases"] = len(cases)
    selection["authoritativeCases"] = sum(
        1 for case in cases if case.get("authoritative"))
    selection["diagnosticCases"] = sum(
        1 for case in cases if not case.get("authoritative"))
    selection["pendingOutcomes"] = len(pending_records)
    selection["eligibleBeforeCapTotal"] = sum(
        row.get("eligibleBeforeCap", 0) for row in selection["byDate"].values())
    selection["scheduledOpportunitiesTotal"] = len(opportunities_all)
    selection["labelSummary"] = replay_targets.summarize_labels(outcome_labels)
    return {
        "cases": cases,
        "authoritativeCases": [c for c in cases if c.get("authoritative")],
        "diagnosticCases": diagnostic_cases,
        "pending": pending_records,
        "opportunities": opportunities_all,
        "outcomeLabels": outcome_labels,
        "labelSummary": selection["labelSummary"],
        "excluded": excluded,
        "selection": selection,
        "originCache": origin_cache,
        "gradeCutoff": cutoff_info,
    }


# ---------------------------------------------------------------------------
# Weekly event replay (internal historical evaluation)


def _load_week_games(schedule, week):
    return sorted(
        (game for game in (schedule.get("games") or [])
         if int(game.get("week") or 0) == int(week)),
        key=lambda game: (str(game.get("date", "")), str(game.get("id"))),
    )


def _weekly_target_labels(selected_game_ids, final_rows, pid, weights, *,
                          issue_time=None, grade_cutoff=None,
                          label_lookup=None, target_labels=None):
    """Resolve shared verified target labels for one weekly game set."""
    rows = replay_targets.rows_index(final_rows) if final_rows is not None else {}
    labels = {}
    for game_id in selected_game_ids:
        gid = str(game_id)
        if isinstance(target_labels, dict) and gid in target_labels:
            labels[gid] = target_labels[gid]
            continue
        if label_lookup is not None:
            labels[gid] = label_lookup(
                gid, str(pid), target_date=None,
                prediction_origin=issue_time, grade_cutoff=grade_cutoff)
            continue
        row = rows.get((gid, str(pid)))
        labels[gid] = replay_targets.resolve_target_label(
            source_row=row, game_id=gid, player_id=str(pid),
            target_date=(row or {}).get("date"),
            prediction_origin=issue_time, grade_cutoff=grade_cutoff,
            scoring_weights=weights,
            requested_game_id=gid)
    return labels


def _weekly_grade_selected(selected_game_ids, final_rows, pid, weights, *,
                           issue_time=None, grade_cutoff=None, label_lookup=None,
                           target_labels=None, labels_out=None):
    """Grade selected games using the shared verified target-label adapter.

    Keeps the historical four-list return contract (missing, dnp, ambiguous,
    played) while rejecting provisional/pending/corrupt/DNP rows from played
    values.  Legacy-diagnostic rows retain their computed value for diagnostic
    contract fixtures; callers decide authority from the attached label.
    """
    rows = replay_targets.rows_index(final_rows) if final_rows is not None else {}
    labels = _weekly_target_labels(
        selected_game_ids, final_rows, pid, weights, issue_time=issue_time,
        grade_cutoff=grade_cutoff, label_lookup=label_lookup,
        target_labels=target_labels)
    if isinstance(labels_out, dict):
        labels_out.update(labels)
    missing, dnp, ambiguous, played = [], [], [], []
    for game_id in selected_game_ids:
        gid = str(game_id)
        label = labels.get(gid) or {}
        row = label.get("record")
        if row is None:
            row = rows.get((gid, str(pid)))
        status = label.get("labelStatus")
        if status == replay_targets.LABEL_EXCLUDED_NONAPPEARANCE or (
                label.get("resultState") == "verified_dnp"):
            dnp.append(gid)
        elif status in (replay_targets.LABEL_AUTHORITATIVE,
                        replay_targets.LABEL_LEGACY_DIAGNOSTIC):
            value = _finite_number(label.get("labelValue"))
            if value is None:
                value = _finite_number(label.get("authoritativeFpts"))
            if value is None:
                ambiguous.append(gid)
            else:
                played.append((gid, float(value), row or {}))
        elif status == replay_targets.LABEL_PENDING and (
                label.get("labelEligibility")
                == replay_targets.ELIGIBILITY_PENDING_FINAL):
            missing.append(gid)
        else:
            # Provisional/unverified discipline, unknown/incomplete,
            # completion-blocked, future/expired or corrupt evidence is
            # pending/unavailable and never silently graded.
            ambiguous.append(gid)
    return missing, dnp, ambiguous, played


def _build_weekly_arm_paths(*, arm, per_game_arms, selected_game_ids, week,
                            week_seed_value):
    game_draws = []
    for game_id in selected_game_ids:
        entry = (per_game_arms.get(game_id) or {}).get(arm)
        if not isinstance(entry, dict) or not entry.get("available"):
            reason = (entry or {}).get("reason") or "ARM_GAME_UNAVAILABLE"
            return {
                "available": False, "source": (entry or {}).get("source"),
                "reason": f"{arm}:{game_id}:{reason}",
                "perGameReason": reason, "failedGameId": game_id,
            }
        draws = entry.get("draws")
        array = np.asarray(draws, dtype=float) if draws is not None else None
        if array is None or array.ndim != 1 or not len(array) or not np.all(np.isfinite(array)):
            return {
                "available": False, "source": (entry or {}).get("source"),
                "reason": f"{arm}:{game_id}:ARM_DRAWS_INVALID",
                "perGameReason": "ARM_DRAWS_INVALID", "failedGameId": game_id,
            }
        game_draws.append({"gameId": game_id, "draws": array})
    simulated = weekly.simulate_weekly_paths(
        game_draws, REFERENCE_SCORE_TO_BEAT, path_model="independent",
        week=int(week), seed=int(week_seed_value))
    single_game = bool(simulated.get("singleGame"))
    distribution = _validated_distribution(simulated.get("maxDistribution"))
    if single_game:
        samples = np.asarray(simulated["samples"], dtype=float)
        if samples.ndim != 1 or not len(samples) or not np.all(np.isfinite(samples)):
            return {"available": False, "reason": "WEEKLY_SAMPLES_INVALID"}
    else:
        if distribution is None:
            return {"available": False, "reason": "WEEKLY_MAX_DISTRIBUTION_INVALID"}
        samples = None
    return {
        "available": True,
        "source": "weekly.simulate_weekly_paths:independent",
        "draws": samples,
        "maxDistribution": distribution,
        "pBeats": simulated.get("pBeats"),
        "weeklyBestIfPlays": simulated.get("weeklyBest"),
        "probabilityMethod": simulated.get(
            "probabilityMethod", weekly.INDEPENDENT_PROBABILITY_METHOD),
        "weeklyBestQuantileConvention": simulated.get("quantileConvention"),
        "pathDraws": int(simulated.get("pathDraws") or (len(samples) if samples is not None else 0)),
        "singleGame": single_game,
        "pathModelVersion": simulated.get("pathModelVersion"),
        "weekSeed": int(week_seed_value),
        "perGameDraws": {
            gid: int(len((per_game_arms.get(gid) or {}).get(arm, {}).get("draws")))
            if ((per_game_arms.get(gid) or {}).get(arm, {}).get("draws") is not None) else 0
            for gid in selected_game_ids
        },
    }


def _weekly_case_arms(*, origin, player, games, rows, weights, issue_time,
                      week_start_text, week, league, scoring_version):
    """Run production/form arms for each selected game at the weekly origin."""
    per_game_arms = {}
    for game in games:
        gid = str(game["gameId"])
        target_date = str(game["date"])[:10]
        pid = str(player["id"])
        seed_value = case_seed(league, pid, gid, issue_time, scoring_version)
        injury = (origin.get("injuries") or {}).get((gid, pid))
        production = _run_production_arm(
            origin=origin, player=player, game=game, rows=rows, weights=weights,
            injury=injury, issue_time=issue_time, target_date=target_date,
            scoring_version=scoring_version, league=league, seed=seed_value,
            home_numeric=game.get("home_numeric"), away_numeric=game.get("away_numeric"))
        team_history = origin.get("teamHistory")
        opponent_numeric = game.get("opponent_numeric")
        matchup = None
        if team_history is not None and opponent_numeric:
            try:
                matchup = team_history.context(
                    str(player.get("nbaTeamId")), opponent_numeric, week_start_text)
            except (ValueError, KeyError, TypeError):
                matchup = None
        pace_factor = (float(matchup["estimatedPace"]) / 100.0
                       if matchup and matchup.get("estimatedPace") else 1.0)
        upcoming = {
            "gameId": gid, "id": gid, "date": target_date, "week": int(week),
            "opponent": game.get("opponent"), "tipoff": game.get("tipoff"),
            "forecastBasis": production.get("forecastBasis") or "assumes_playing",
            "availability": production.get("availability"),
            "forecastId": None, "paceFactor": pace_factor,
        }
        form_arms = _run_form_arms(
            origin=origin, player=player, game=game, weights=weights,
            upcoming=upcoming, rows=rows, issue_time=issue_time,
            target_date=target_date, seed=seed_value,
            deployed_basis=production.get("forecastBasis"))
        per_game_arms[gid] = {"deployedProduction": production, **form_arms}
    return per_game_arms


def _weekly_forecast_digest(arms, selected_ids):
    digest = {}
    for arm in ARMS:
        entry = (arms or {}).get(arm) or {}
        draws = entry.get("draws")
        if draws is not None:
            try:
                array = np.asarray(draws, dtype=float)
                digest[arm] = {
                    "draws": int(array.size),
                    "sha256": hashlib.sha256(array.tobytes()).hexdigest(),
                    "maxDistribution": None,
                }
            except (TypeError, ValueError):
                digest[arm] = {"error": "invalid_draws"}
        else:
            distribution = entry.get("maxDistribution")
            if isinstance(distribution, dict):
                raw_support = distribution.get("support")
                raw_cdf = distribution.get("cdf")
                support = np.asarray([] if raw_support is None else raw_support,
                                     dtype=float)
                cdf = np.asarray([] if raw_cdf is None else raw_cdf,
                                 dtype=float)
                payload = json.dumps({
                    "support": [float(x) for x in support],
                    "cdf": [float(x) for x in cdf],
                    "probabilityMethod": entry.get("probabilityMethod"),
                    "pathModelVersion": entry.get("pathModelVersion"),
                }, sort_keys=True, separators=(",", ":"))
                digest[arm] = {
                    "draws": 0,
                    "sha256": hashlib.sha256(payload.encode()).hexdigest(),
                    "maxDistribution": True,
                    "supportSize": int(support.size),
                    "pathModelVersion": entry.get("pathModelVersion"),
                    "probabilityMethod": entry.get("probabilityMethod"),
                }
            else:
                digest[arm] = {
                    "available": bool(entry.get("available")),
                    "reason": entry.get("reason")}
        if isinstance(entry, dict) and "singleGame" in entry:
            digest[arm]["singleGame"] = bool(entry.get("singleGame"))
    return {
        "selectedGameIds": [str(item) for item in selected_ids],
        "arms": digest,
        "seedRule": "week_seed_shared_across_arms",
    }


def build_weekly_case(*, origin, schedule, final_rows, weights, player_id, team_numeric,
                      week, week_start, selected_game_ids, league, scoring_version,
                      game_set_source="explicit", grade_cutoff=None,
                      label_lookup=None, target_labels=None, opportunity=None,
                      return_details=False, diagnostic_only=False,
                      fixture_markers=None):
    """Build one player-week case or return an exclusion reason.

    Forecast arms are computed for the fixed pregame selected team-game set
    *before* outcome attachment, conditional on playing.  Outcomes are then
    attached through the shared verified target-label adapter at the declared
    grading cutoff.  Failure returns keep the historical ``(None, reason)``
    shape unless ``return_details=True`` (used by ``build_weekly_cases`` to
    retain fixed forecast digests and labels for pending/diagnostic records).
    """
    selected_ids = [str(game_id) for game_id in selected_game_ids]

    def _fail(reason, *, labels=None, selected_games=None, arms=None,
              playable_games=None):
        if not return_details:
            return None, reason
        detail = {
            "usable": False, "case": None, "reason": reason,
            "caseId": weekly_case_id(player_id, week,
                                     _date_text(week_start) + "T00:00:00+00:00",
                                     scoring_version),
            "playerId": str(player_id),
            "week": int(week),
            "weekStart": _date_text(week_start),
            "requestedGameIds": list(selected_ids),
            "selectedGameIds": [g["gameId"] for g in (selected_games or [])],
            "targetLabels": {
                str(gid): replay_targets.compact_label(label)
                for gid, label in (labels or {}).items()},
            "forecastDigest": _weekly_forecast_digest(arms, selected_ids),
            "armsAvailable": {
                arm: bool((arms or {}).get(arm, {}).get("available"))
                for arm in ARMS} if arms is not None else {},
            "opportunity": opportunity,
            "authoritative": False,
            "diagnosticOnly": True,
            "diagnosticValues": {
                str(gid): label.get("diagnosticValue")
                for gid, label in (labels or {}).items()
                if label.get("diagnosticValue") is not None},
        }
        return detail
    teams, reverse = _schedule_team_maps(schedule)
    team_abbr = teams.get(str(team_numeric))
    if not team_abbr:
        return _fail("TEAM_IDENTITY_UNAVAILABLE")
    if len(set(selected_ids)) != len(selected_ids):
        return _fail("DUPLICATE_SELECTED_GAME_ID")
    if not 1 <= len(selected_ids) <= 4:
        return _fail("SELECTED_TEAM_GAMES_NOT_1_TO_4")
    week_start_text = _date_text(week_start)
    issue = week_start_text + "T00:00:00+00:00"
    by_id = dict(schedule.get("byId") or {})
    for game in (schedule.get("games") or []):
        gid = str(game.get("id") or game.get("gameId") or "")
        if gid and gid not in by_id:
            by_id[gid] = game
    selected_games = []
    for game_id in sorted(selected_ids):
        scheduled = by_id.get(str(game_id))
        if not scheduled:
            return _fail("SCHEDULE_METADATA_UNAVAILABLE")
        home = str(scheduled.get("home"))
        away = str(scheduled.get("away"))
        if team_abbr not in {home, away}:
            return _fail("SCHEDULE_TEAM_MISMATCH")
        tipoff = (scheduled.get("verifiedTipoff") or scheduled.get("effectiveTipoff")
                  or scheduled.get("tipoff") or scheduled.get("scheduledTipoff"))
        if not tipoff:
            return _fail("SCHEDULE_TIPOFF_UNAVAILABLE")
        try:
            if _parse_ts(str(tipoff)) <= _parse_ts(issue):
                return _fail("forecast_issue_at_or_after_tipoff")
        except ValueError:
            return _fail("SCHEDULE_TIPOFF_INVALID")
        if scheduled.get("postponed") or scheduled.get("rescheduleUnresolved"):
            return _fail("reschedule_pending_verification",
                         selected_games=selected_games)
        selected_games.append({
            "gameId": str(game_id),
            "date": str(scheduled.get("date"))[:10],
            "week": int(week),
            "home": home, "away": away,
            "tipoff": tipoff,
        })
    # Fixed pregame forecasts: build all per-game arms conditional on playing
    # before inspecting/attaching any outcome.
    rows = _filtered_rows(origin, player_id, week_start_text)
    player = {"id": str(player_id), "team": team_abbr, "nbaTeamId": str(team_numeric),
              "playerId": str(player_id)}
    adapted_games = []
    for game in selected_games:
        scheduled = by_id[game["gameId"]]
        opponent_abbr = (game["away"] if team_abbr == game["home"] else game["home"])
        opponent_numeric = reverse.get(opponent_abbr)
        adapted_games.append({
            **game,
            "id": game["gameId"],
            "home_numeric": reverse.get(game["home"]),
            "away_numeric": reverse.get(game["away"]),
            "opponent": opponent_abbr,
            "opponent_numeric": opponent_numeric,
        })
    per_game_arms = _weekly_case_arms(
        origin=origin, player=player, games=adapted_games, rows=rows,
        weights=weights, issue_time=issue, week_start_text=week_start_text,
        week=week, league=league, scoring_version=scoring_version)
    week_seed_value = week_seed(league, player_id, week, scoring_version)
    arms = {}
    for arm in ARMS:
        arms[arm] = _build_weekly_arm_paths(
            arm=arm, per_game_arms=per_game_arms,
            selected_game_ids=[game["gameId"] for game in selected_games],
            week=week, week_seed_value=week_seed_value)
    labels = _weekly_target_labels(
        selected_ids, final_rows, player_id, weights,
        issue_time=issue, grade_cutoff=grade_cutoff,
        label_lookup=label_lookup, target_labels=target_labels)
    label_lookup_map = {
        gid: replay_targets.compact_label(label)
        for gid, label in labels.items()}
    missing, dnp, ambiguous, played = _weekly_grade_selected(
        selected_ids, final_rows, player_id, weights,
        issue_time=issue, grade_cutoff=grade_cutoff,
        label_lookup=label_lookup, target_labels=target_labels)
    if missing:
        return _fail("pending_final", labels=labels,
                     selected_games=selected_games, arms=arms)
    if dnp:
        return _fail("selected_dnp_unverifiable", labels=labels,
                     selected_games=selected_games, arms=arms)
    if ambiguous:
        return _fail("ambiguous_eligibility", labels=labels,
                     selected_games=selected_games, arms=arms)
    # A verified move outside the original selected week remains pending until
    # the task 2/3 resolver hook supplies authoritative evidence.
    for game_id, _value, row in played:
        scheduled_date = str((by_id.get(game_id) or {}).get("date") or "")[:10]
        actual_date = str(row.get("date") or "")[:10]
        if scheduled_date and actual_date and scheduled_date != actual_date:
            return _fail("reschedule_pending_verification", labels=labels,
                         selected_games=selected_games, arms=arms)
        if row.get("team") is not None and str(row.get("team")) != str(team_numeric):
            return _fail("team_changed_or_roster_unavailable", labels=labels,
                         selected_games=selected_games, arms=arms)
    week_dates = sorted({str(game.get("date"))[:10]
                         for game in _load_week_games(schedule, week)})
    for game in selected_games:
        if game["date"] not in week_dates:
            return _fail("moved_outside_selected_week", labels=labels,
                         selected_games=selected_games, arms=arms)
    actual_max = max(value for _gid, value, _row in played)
    actual_by_game = {gid: float(value) for gid, value, _row in played}
    schedule_verified, schedule_reason = _schedule_membership_verified(
        schedule, issue)
    fixture_marker = (fixture_markers
                      or replay_targets.is_fixture_marked(schedule))
    if opportunity is None:
        opportunity = replay_targets.make_opportunity(
            case_id=weekly_case_id(player_id, week, issue, scoring_version),
            scope="weekly_event", player_id=player_id,
            target_date=week_start_text, prediction_origin=issue, league=league,
            team=team_abbr, game_ids=selected_ids,
            week=week, tipoff=selected_games[0]["tipoff"] if selected_games else None,
            opportunity_source=("pregame_origin_schedule_roster_revision"
                                if schedule_verified
                                else "legacy_schedule_provisional"),
            opportunity_evidence={
                "scheduleGrouping": (schedule.get("resolution") or {}).get(
                    "grouping") or schedule.get("grouping"),
                "scheduleKnownFrom": schedule.get("knownFrom"),
                "scheduleMembershipVerified": bool(schedule_verified),
                "scheduleMembershipReason": schedule_reason,
                "teamSource": "latest_prior_played_appearance_at_origin",
                "originSource": origin.get("source"),
                "originBuilder": origin.get("originSource"),
            },
            authoritative=bool(schedule_verified and not fixture_marker
                               and not diagnostic_only),
            diagnostic_only=bool(not schedule_verified or fixture_marker
                                 or diagnostic_only),
            approximation_labels=list(dict.fromkeys(
                list((schedule.get("resolution") or {}).get("approximations") or [])
                + ([] if schedule_verified else [schedule_reason])
                + (["FIXTURE_DIAGNOSTIC_ONLY"] if fixture_marker else []))),
            requested_game_ids=selected_ids, eligible_game_ids=selected_ids,
            schedule_verified=bool(schedule_verified),
            schedule_known_after_origin=bool(
                schedule.get("knownFrom")
                and _norm_ts(schedule.get("knownFrom")) > _norm_ts(issue)),
            team_source="latest_prior_played_appearance_at_origin",
            fixture_marker=fixture_marker)
    all_labels_authoritative = bool(labels) and all(
        label.get("labelStatus") == replay_targets.LABEL_AUTHORITATIVE
        for label in labels.values())
    authoritative = bool(
        schedule_verified and all_labels_authoritative
        and opportunity.get("authoritative") and not fixture_marker
        and not diagnostic_only)
    for gid, label in labels.items():
        if label.get("labelStatus") == replay_targets.LABEL_LEGACY_DIAGNOSTIC:
            authoritative = False
    origin_summary = _case_origin_summary(origin)
    origin_summary["historicalStatusConditioningAvailable"] = bool(origin.get("injuries"))
    origin_summary["historicalStatusNote"] = (
        "no archived pre-tip status-zero conditioning" if not origin.get("injuries")
        else "injected origin status conditioning")
    dates = [game["date"] for game in selected_games]
    coverage_rows = {}
    for gid, label in labels.items():
        record = label.get("record") if isinstance(label, dict) else None
        if isinstance(record, dict):
            coverage_rows[(str(gid), str(player_id))] = record
    game_set = game_sets.classify_weekly_games(
        selected_ids, schedule=schedule, final_rows=coverage_rows,
        player_id=player_id, week=week, team_numeric=team_numeric,
        team_abbr=team_abbr, issue_time=issue, weights=weights,
        source=game_set_source)
    coverage = game_set["coverage"]
    case = {
        "caseId": weekly_case_id(player_id, week, issue, scoring_version),
        "caseType": "weekly_event",
        "playerId": str(player_id),
        "week": int(week),
        "weekStart": week_start_text,
        "date": min(dates) if dates else week_start_text,
        "dates": dates,
        "issueTime": issue,
        "scoringVersion": scoring_version,
        "actualFpts": float(actual_max),
        "actualMaxFpts": float(actual_max),
        "selectedGames": len(selected_games),
        "selectedGameIds": [game["gameId"] for game in selected_games],
        "requestedGameIds": list(coverage.get("requestedGameIds") or []),
        "usableGameIds": list(coverage.get("usableGameIds") or []),
        "omittedGameIds": list(coverage.get("omittedGameIds") or []),
        "gameSetCoverage": coverage,
        "perGame": [
            {"gameId": game["gameId"], "date": game["date"],
             "actualFpts": actual_by_game.get(game["gameId"])}
            for game in selected_games
        ],
        "team": team_abbr,
        "weekBlock": f"week:{week}",
        "evidenceBlock": evidence_block_for_range(dates),
        "predictionSource": origin.get("source") or "internal_rolling_replay",
        "origin": origin_summary,
        "arms": arms,
        "weekSeed": int(week_seed_value),
        "authoritative": bool(authoritative),
        "diagnosticOnly": not bool(authoritative),
        "targetLabelStatus": (
            "authoritative" if all_labels_authoritative else
            sorted({str(label.get("labelStatus")) for label in labels.values()})),
        "targetLabels": label_lookup_map,
        "gradeCutoff": (next(iter(labels.values())).get("gradeCutoff")
                        if labels else None),
        "opportunity": opportunity,
        "forecastDigest": _weekly_forecast_digest(
            arms, [game["gameId"] for game in selected_games]),
        "diagnosticValues": {
            gid: label.get("diagnosticValue")
            for gid, label in labels.items()
            if label.get("diagnosticValue") is not None},
        "provenance": {
            "source": origin.get("source") or "internal_rolling_replay",
            "originBuilder": origin.get("originSource"),
            "scheduleGrouping": (schedule.get("resolution") or {}).get("grouping")
            or schedule.get("grouping"),
            "scheduleGroupingProvisional": not bool(
                (schedule.get("resolution") or {}).get("boundaryRevisionId")
                or (schedule.get("resolution") or {}).get("scheduleRevisionId")),
            "scheduleKnownFrom": schedule.get("knownFrom"),
            "scheduleKnownAfterOrigin": bool(
                schedule.get("knownFrom")
                and _norm_ts(schedule.get("knownFrom")) > _norm_ts(issue)),
            "scheduleMembershipVerified": bool(schedule_verified),
            "scheduleMembershipReason": schedule_reason,
            "teamIdentitySource": "latest_prior_played_appearance_at_origin",
            "pathModel": "independent",
            "pathModelVersion": weekly.INDEPENDENT_PATH_VERSION,
            "probabilityMethod": weekly.INDEPENDENT_PROBABILITY_METHOD,
            "weeklyBestQuantileConvention": (
                weekly.INDEPENDENT_SINGLE_GAME_QUANTILE_CONVENTION
                if len(selected_games) == 1 else
                weekly.INDEPENDENT_MULTI_GAME_QUANTILE_CONVENTION),
            "pathDraws": WEEKLY_PATH_DRAWS,
            "singleGameInherited": len(selected_games) == 1,
            "order": "selected team games in schedule week, fixed before outcomes",
            "statusConditioning": "unavailable_historical",
            "targetLabelRevisionIds": {
                gid: label.get("labelRevisionId")
                for gid, label in labels.items()},
            "targetOutcomeIds": {
                gid: label.get("outcomeId")
                for gid, label in labels.items()},
            "gradeCutoff": (next(iter(labels.values())).get("gradeCutoff")
                            if labels else None),
            "approximationLabels": list(dict.fromkeys(
                list((opportunity or {}).get("approximationLabels") or [])
                + [code for label in labels.values()
                   for code in (label.get("approximationLabels") or [])])),
            "fixtureMarker": fixture_marker,
        },
    }
    if return_details:
        return {
            "usable": True, "case": case, "reason": None,
            "caseId": case["caseId"], "playerId": str(player_id),
            "week": int(week), "weekStart": week_start_text,
            "requestedGameIds": list(selected_ids),
            "selectedGameIds": [game["gameId"] for game in selected_games],
            "targetLabels": label_lookup_map,
            "forecastDigest": case["forecastDigest"],
            "armsAvailable": {arm: bool((arms.get(arm) or {}).get("available"))
                              for arm in ARMS},
            "opportunity": opportunity,
            "authoritative": bool(authoritative),
            "diagnosticOnly": not bool(authoritative),
            "diagnosticValues": case["diagnosticValues"],
        }
    return case, None


def build_weekly_cases(db, *, schedule, origin_builder, weights, league,
                       scoring_version, start, end, fit_origins=True,
                       origin_cache=None, final_rows=None,
                       max_cases_per_week=None, grade_cutoff=None,
                       label_resolver=None, diagnostic_only=False):
    """Select pregame player-week opportunities and attach verified outcomes.

    Week-start opportunities come from the origin-known schedule and the
    origin builder's origin-known roster/team history (>=8 prior played
    appearances).  Each team's fixed 1-4 scheduled week game set is forecast
    conditional on playing *before* outcome attachment; verified outcome
    labels are attached afterwards at the declared grading cutoff.  Pending/
    DNP/provisional events remain separately labelled diagnostic records with
    their fixed forecast digests.
    """
    cutoff_info = _default_grade_cutoff_info(
        db, schedule=schedule, explicit=grade_cutoff)
    effective_cutoff = cutoff_info.get("value")
    if label_resolver is None:
        if final_rows is not None:
            label_resolver = replay_targets.label_lookup_from_rows(
                final_rows, scoring_weights=weights,
                grade_cutoff=effective_cutoff)
        else:
            label_resolver = replay_targets.TargetLabelResolver(
                db, scoring_weights=weights, grade_cutoff=effective_cutoff)
    origin_cache = origin_cache if origin_cache is not None else {}
    excluded = Counter()
    pending_records = []
    diagnostic_records = []
    opportunities_all = []
    all_labels = []
    selection = {
        "dateRange": [_date_text(start), _date_text(end)],
        "weeks": {},
        "maxCasesPerWeek": (None if max_cases_per_week is None
                            else int(max_cases_per_week)),
        "grouping": (schedule.get("resolution") or {}).get("grouping")
        or schedule.get("grouping"),
        "gradeCutoff": effective_cutoff,
        "gradeCutoffSource": cutoff_info.get("source"),
    }
    if not schedule.get("available"):
        selection["scheduleAvailable"] = False
        selection["reason"] = schedule.get("reason") or "SCHEDULE_METADATA_UNAVAILABLE"
        return {"cases": [], "authoritativeCases": [], "diagnosticCases": [],
                "excluded": excluded, "pending": pending_records,
                "diagnosticRecords": diagnostic_records,
                "opportunities": opportunities_all,
                "outcomeLabels": all_labels,
                "labelSummary": replay_targets.summarize_labels([]),
                "selection": selection, "originCache": origin_cache,
                "gradeCutoff": cutoff_info}
    selection["scheduleAvailable"] = True
    excluded_game_set_reasons = Counter()
    start_text, end_text = _date_text(start), _date_text(end)
    teams, reverse = _schedule_team_maps(schedule)
    week_starts = schedule.get("weekStarts") or {}
    weeks = []
    for week in sorted(week_starts):
        week_games = _load_week_games(schedule, week)
        if any(start_text <= str(game.get("date"))[:10] <= end_text for game in week_games):
            weeks.append(week)
    cases = []
    fixture_schedule = replay_targets.is_fixture_marked(schedule)
    for week in weeks:
        week_start = _date(week_starts[week])
        week_start_text = week_start.isoformat()
        issue = week_start_text + "T00:00:00+00:00"
        week_games = _load_week_games(schedule, week)
        # Full week selected sets are used for weekly events; weeks are also
        # included when they intersect the requested block so mixed weeks are
        # reported separately under their true date labels.
        full_team_games = defaultdict(list)
        game_by_id = {}
        for game in week_games:
            gid = str(game["id"])
            game_by_id[gid] = game
            for side in ("home", "away"):
                abbr = game.get(side)
                if abbr:
                    full_team_games[str(abbr)].append(gid)
        origin = _origin_cache_get(
            origin_cache, origin_builder, week_start_text, issue, weights,
            fit_missing=fit_origins)
        schedule_verified, schedule_reason = _schedule_membership_verified(
            schedule, issue)
        origin_fixture = (fixture_schedule
                          or replay_targets.is_fixture_marked(origin))
        candidates = []
        for pid, rows in sorted((origin.get("histories") or {}).items()):
            pid = str(pid)
            prior_rows = sorted(
                (row for row in rows
                 if str(row.get("date", ""))[:10] < week_start_text
                 and float(row.get("min", 0) or 0) > 0),
                key=lambda row: (str(row.get("date", "")), str(row.get("game", ""))))
            if len(prior_rows) < MIN_PRIOR_PLAYED_APPEARANCES:
                excluded["FEWER_THAN_8_PRIOR_PLAYED_APPEARANCES"] += 1
                continue
            team_numeric = str(prior_rows[-1].get("team"))
            team_abbr = teams.get(team_numeric)
            if not team_abbr:
                excluded["TEAM_IDENTITY_UNAVAILABLE"] += 1
                excluded_game_set_reasons[
                    game_sets.REASON_TEAM_IDENTITY_UNAVAILABLE] += 1
                continue
            selected_ids = sorted(full_team_games.get(team_abbr) or [])
            if not 1 <= len(selected_ids) <= 4:
                excluded["SELECTED_TEAM_GAMES_NOT_1_TO_4"] += 1
                excluded_game_set_reasons[
                    game_sets.REASON_GAME_COUNT_OUT_OF_RANGE
                    if selected_ids else game_sets.REASON_NO_SELECTED_GAMES] += 1
                continue
            team_known_from = (prior_rows[-1].get("_known_from")
                               or prior_rows[-1].get("known_from")
                               or prior_rows[-1].get("knownFrom")
                               or prior_rows[-1].get("date"))
            candidates.append((
                hashlib.sha256(f"{pid}:{week}".encode()).hexdigest(),
                pid, team_numeric, selected_ids, team_known_from,
                len(prior_rows)))
        candidates.sort(key=lambda item: (item[0], item[1]))
        capped = (candidates if max_cases_per_week is None
                  else candidates[:max(0, int(max_cases_per_week))])
        selected = 0
        auth_count = 0
        diag_count = 0
        week_excluded = Counter()
        week_labels = []
        for (_digest, pid, team_numeric, selected_ids, team_known_from,
             prior_count) in capped:
            team_abbr = teams.get(team_numeric) or str(team_numeric)
            case_id = weekly_case_id(pid, week, issue, scoring_version)
            first_scheduled = game_by_id.get(selected_ids[0], {}) if selected_ids else {}
            tipoff = (first_scheduled.get("verifiedTipoff")
                      or first_scheduled.get("effectiveTipoff")
                      or first_scheduled.get("tipoff")
                      or first_scheduled.get("scheduledTipoff"))
            approx = list(dict.fromkeys(
                list((schedule.get("resolution") or {}).get("approximations") or [])
                + ([] if schedule_verified else [schedule_reason])
                + (["FIXTURE_DIAGNOSTIC_ONLY"] if origin_fixture else [])))
            opportunity = replay_targets.make_opportunity(
                case_id=case_id, scope="weekly_event", player_id=pid,
                target_date=week_start_text, prediction_origin=issue,
                league=league, season=(origin.get("provenance") or {}).get("season"),
                team=team_abbr, game_ids=selected_ids, week=week, tipoff=tipoff,
                opportunity_source=(
                    "pregame_origin_schedule_roster_revision"
                    if schedule_verified else "legacy_schedule_provisional"),
                opportunity_evidence={
                    "scheduleGrouping": (schedule.get("resolution") or {}).get(
                        "grouping") or schedule.get("grouping"),
                    "scheduleKnownFrom": schedule.get("knownFrom"),
                    "scheduleRevisionId": (schedule.get("resolution") or {}).get(
                        "scheduleRevisionId"),
                    "boundaryRevisionId": (schedule.get("resolution") or {}).get(
                        "boundaryRevisionId"),
                    "scheduleMembershipVerified": bool(schedule_verified),
                    "scheduleMembershipReason": schedule_reason,
                    "teamSource": "latest_prior_played_appearance_at_origin",
                    "teamKnownFrom": team_known_from,
                    "priorPlayedBeforeTarget": prior_count,
                    "originSource": origin.get("source"),
                    "originBuilder": origin.get("originSource"),
                },
                authoritative=bool(schedule_verified and not origin_fixture
                                   and not diagnostic_only),
                diagnostic_only=bool(not schedule_verified or origin_fixture
                                     or diagnostic_only),
                approximation_labels=approx,
                requested_game_ids=selected_ids, eligible_game_ids=selected_ids,
                schedule_verified=bool(schedule_verified),
                schedule_known_after_origin=bool(
                    schedule.get("knownFrom")
                    and _norm_ts(schedule.get("knownFrom")) > _norm_ts(issue)),
                team_source="latest_prior_played_appearance_at_origin",
                team_known_from=team_known_from,
                fixture_marker=(origin_fixture or None))
            opportunities_all.append(opportunity)
            target_labels = {}
            for gid in selected_ids:
                scheduled = game_by_id.get(gid) or {}
                target_date = str(scheduled.get("date") or "")[:10]
                label = label_resolver.label(
                    gid, pid, target_date=target_date,
                    prediction_origin=issue, case_id=case_id,
                    opportunity=opportunity, requested_game_id=gid,
                    fixture_markers=opportunity.get("fixtureMarker"))
                target_labels[gid] = label
                all_labels.append(label)
                week_labels.append(label)
            detail = build_weekly_case(
                origin=origin, schedule=schedule, final_rows=final_rows,
                weights=weights, player_id=pid, team_numeric=team_numeric,
                week=week, week_start=week_start, selected_game_ids=selected_ids,
                league=league, scoring_version=scoring_version,
                game_set_source="implicit", grade_cutoff=effective_cutoff,
                label_lookup=label_resolver, target_labels=target_labels,
                opportunity=opportunity, return_details=True,
                diagnostic_only=diagnostic_only,
                fixture_markers=opportunity.get("fixtureMarker"))
            if not detail.get("usable"):
                reason = detail.get("reason")
                excluded[reason] += 1
                week_excluded[reason] += 1
                # Keep the legacy game-set coverage/reason accounting using
                # the fixed pregame selected set and attached outcome rows.
                coverage_rows = {}
                for gid, label in target_labels.items():
                    if label.get("record") is not None:
                        coverage_rows[(gid, pid)] = label["record"]
                game_set = game_sets.classify_weekly_games(
                    selected_ids, schedule=schedule, final_rows=coverage_rows,
                    player_id=pid, week=week, team_numeric=team_numeric,
                    team_abbr=team_abbr, issue_time=issue,
                    weights=weights, source="implicit")
                coverage = game_set["coverage"]
                for code in coverage.get("reasonCodes") or []:
                    if code != game_sets.REASON_USABLE:
                        excluded_game_set_reasons[code] += 1
                record = {
                    "caseId": case_id,
                    "playerId": pid, "week": int(week),
                    "weekStart": week_start_text, "reason": reason,
                    "gradeStatus": ("pending" if reason in {
                        "pending_final", "reschedule_pending_verification"}
                        else "excluded"),
                    "selectedGameIds": selected_ids,
                    "requestedGameIds": list(
                        coverage.get("requestedGameIds") or selected_ids),
                    "usableGameIds": list(coverage.get("usableGameIds") or []),
                    "omittedGameIds": list(
                        coverage.get("omittedGameIds") or []),
                    "gameSetCoverage": coverage,
                    "targetLabels": detail.get("targetLabels") or {},
                    "labelStatusCounts": dict(sorted(Counter(
                        str(label.get("labelStatus"))
                        for label in target_labels.values()).items())),
                    "forecastDigest": detail.get("forecastDigest"),
                    "armsAvailable": detail.get("armsAvailable") or {},
                    "opportunity": opportunity,
                    "authoritative": False,
                    "diagnosticOnly": True,
                    "diagnosticValues": detail.get("diagnosticValues") or {},
                    "gradeCutoff": effective_cutoff,
                }
                if reason in {"pending_final", "reschedule_pending_verification"}:
                    missing, _dnp, _amb, _played = _weekly_grade_selected(
                        selected_ids, coverage_rows, pid, weights,
                        issue_time=issue, grade_cutoff=effective_cutoff,
                        target_labels=target_labels)
                    record["missingGameIds"] = missing
                    pending_records.append(record)
                else:
                    diagnostic_records.append(record)
                continue
            case = detail["case"]
            cases.append(case)
            selected += 1
            if case.get("authoritative"):
                auth_count += 1
            else:
                diag_count += 1
        selection["weeks"][str(week)] = {
            "week": int(week), "weekStart": week_start_text, "issueTime": issue,
            "scheduleGames": len(week_games),
            "candidatesBeforeCap": len(candidates),
            "evaluated": len(capped),
            "selectedCases": selected,
            "authoritativeCases": auth_count,
            "diagnosticCases": diag_count,
            "pendingCases": sum(1 for row in pending_records
                                if row.get("week") == int(week)),
            "excluded": dict(sorted(week_excluded.items())),
            "scheduleMembershipVerified": bool(schedule_verified),
            "scheduleMembershipReason": schedule_reason,
            "labelStatusCounts": dict(sorted(Counter(
                str(label.get("labelStatus"))
                for label in week_labels).items())),
        }
    selection["excluded"] = dict(sorted(excluded.items()))
    selection["excludedGameSetReasons"] = dict(
        sorted(excluded_game_set_reasons.items()))
    selection["totalCases"] = len(cases)
    selection["authoritativeCases"] = sum(
        1 for case in cases if case.get("authoritative"))
    selection["diagnosticCases"] = sum(
        1 for case in cases if not case.get("authoritative"))
    selection["pendingCases"] = len(pending_records)
    selection["scheduledOpportunities"] = len(opportunities_all)
    selection["labelSummary"] = replay_targets.summarize_labels(all_labels)
    return {
        "cases": cases,
        "authoritativeCases": [c for c in cases if c.get("authoritative")],
        "diagnosticCases": [c for c in cases if not c.get("authoritative")],
        "excluded": excluded,
        "pending": pending_records,
        "diagnosticRecords": diagnostic_records,
        "opportunities": opportunities_all,
        "outcomeLabels": all_labels,
        "labelSummary": selection["labelSummary"],
        "selection": selection,
        "originCache": origin_cache,
        "gradeCutoff": cutoff_info,
    }


# ---------------------------------------------------------------------------
# Prospective saved-decision grading hooks (Tasks 2–3 integration seam)


def default_schedule_resolver(db, decision, game_input, now_iso):
    """Resolve actual game date/week/tipoff via task-5 schedule storage."""
    saved = {
        "date": game_input.get("date"),
        "week": game_input.get("week"),
        "tipoff": game_input.get("tipoff"),
    }
    return schedule_model.resolve_game(
        db, decision["leagueId"], str(game_input["gameId"]),
        cutoff=decision.get("forecastIssuedAt"), saved=saved,
        actual=True, as_of=now_iso)


def _appearance_metadata(db, game_id, player_id):
    if db is None:
        return None, []
    try:
        row = db.execute(
            "SELECT date, known_from FROM appearances WHERE game=? AND player=?",
            (str(game_id), str(player_id))).fetchone()
    except sqlite3.OperationalError:
        row = None
    current = ({"date": row[0], "knownFrom": row[1]} if row else None)
    revisions = []
    try:
        revisions = [
            {"knownFrom": kf, "knownUntil": ku}
            for kf, ku in db.execute(
                "SELECT known_from, known_until FROM appearance_revisions "
                "WHERE game=? AND player=? ORDER BY known_from",
                (str(game_id), str(player_id)))
        ]
    except sqlite3.OperationalError:
        revisions = []
    return current, revisions


def replay_resolve_game_final(db, decision, game_input, now_iso, *,
                              schedule_resolver=None, appearance_loader=None):
    """Resolve one replay game through the shared A18b as-of resolver.

    The live Lock-In finalizer and replay path share one implementation:
    schedule resolution uses ``as_of=now_iso``, appearance bytes are resolved
    from the A13a revision store at ``now_iso`` (never today's bytes when
    simulating an earlier grade), and A17a classifies outcome/scoring
    authority.  Verified same-week moves are gradeable, verified cross-week
    moves are surfaced separately, and both forecast issue time and decision
    time are independently checked against the resolved tipoff (equality is
    ineligible).
    """
    return final_resolution.resolve_final_game(
        db, decision, game_input, now_iso,
        schedule_resolver=schedule_resolver,
        appearance_loader=appearance_loader)

def _single_game_grade(entry, *, eligibility_verified, authoritative_cross_week):
    if entry.get("forecastAfterTipoff"):
        return "excluded", "forecast_after_tipoff"
    if entry.get("decisionAfterTipoff"):
        return "excluded", "decision_after_tipoff"
    if (entry.get("reschedulePendingVerification")
            or entry.get("rescheduleUnresolved")):
        return "pending", "reschedule_pending_verification"
    if not entry.get("selectedForOdds"):
        return "excluded", "not_selected_for_odds"
    if entry.get("status") == "unknown":
        if entry.get("resultState") == "corrupt_contradictory":
            return "pending", "outcome_evidence_unavailable"
        return "pending", "pending_final"
    if entry.get("weekChanged") and not (
            authoritative_cross_week or entry.get("authoritativeDecisionEligibility")):
        if entry.get("crossWeekVerifiedMove"):
            return "excluded", "cross_week_move_excluded"
        return "excluded", "cross_week_move_unverified"
    if entry.get("status") == "dnp":
        return "excluded", "selected_dnp_unverifiable"
    if entry.get("status") == "played" and entry.get("outcomeAuthoritative") is False:
        if entry.get("scoringStatus") == "provisional_unverified_discipline":
            return "pending", "scoring_provisional"
        if (str(entry.get("scoringStatus") or "").startswith("unavailable")
                or entry.get("gradeAvailability") == "unavailable_scoring_evidence"):
            return "pending", "scoring_unavailable"
        return "pending", "pending_scoring_evidence"
    if not eligibility_verified:
        return "excluded", "unverifiable_eligibility"
    if entry.get("status") == "played" and entry.get("beat") is not None:
        return "graded", "graded"
    return "pending", "pending_final"


def decision_finalize_payload(decision, odds, game_results, *,
                              resolver_name=DEFAULT_RESOLVER,
                              authoritative_cross_week_eligibility=False):
    """Replay finalization payload with task-2/3-corrected status semantics."""
    game_ids = list(decision.get("gameIds") or [])
    odds_games = {entry["gameId"]: entry for entry in (odds.get("games") or [])}
    selected_ids = list(odds.get("selectedGameIds") or [])
    selected_set = set(selected_ids)
    for entry in game_results:
        entry["selectedForOdds"] = entry["gameId"] in selected_set
    missing_ids = [g["gameId"] for g in game_results if g["status"] == "unknown"]
    dnp_ids = [g["gameId"] for g in game_results if g["status"] == "dnp"]
    played_ids = [g["gameId"] for g in game_results if g["status"] == "played"]
    selected_games = [g for g in game_results if g["gameId"] in selected_set]
    selected_dnp_ids = [g["gameId"] for g in selected_games if g["status"] == "dnp"]
    selected_ambiguous_ids = [g["gameId"] for g in selected_games
                              if g["status"] == "unknown" and g.get("appearancePresent")]
    non_ambiguous_missing = [
        g["gameId"] for g in selected_games
        if g["status"] == "unknown" and not g.get("appearancePresent")
    ]
    forecast_after_ids = [g["gameId"] for g in game_results if g.get("forecastAfterTipoff")]
    decision_after_ids = [g["gameId"] for g in game_results if g.get("decisionAfterTipoff")]
    pending_reschedule_ids = [
        g["gameId"] for g in game_results
        if g.get("reschedulePendingVerification") or g.get("rescheduleUnresolved")
    ]
    cross_week_ids = [
        g["gameId"] for g in selected_games
        if g.get("weekChanged")
        and not (authoritative_cross_week_eligibility
                 or g.get("authoritativeDecisionEligibility"))
    ]
    cross_week_verified_ids = [
        g["gameId"] for g in selected_games
        if g["gameId"] in cross_week_ids and g.get("crossWeekVerifiedMove")
    ]
    cross_week_unverified_ids = [
        g["gameId"] for g in selected_games
        if g["gameId"] in cross_week_ids and not g.get("crossWeekVerifiedMove")
    ]
    eligibility_verified = decision.get("eligibilitySource") == "sleeper_verified"
    score_to_beat = float(decision["scoreToBeat"])
    selected_scoring_pending_ids = [
        g["gameId"] for g in selected_games
        if g["status"] == "played" and g.get("outcomeAuthoritative") is False
    ]
    selected_scoring_provisional_ids = [
        g["gameId"] for g in selected_games
        if g["gameId"] in selected_scoring_pending_ids
        and g.get("scoringStatus") == "provisional_unverified_discipline"
    ]
    selected_unknown_ids = [
        g["gameId"] for g in selected_games if g["status"] == "unknown"
    ]
    incomplete_selected_played = [
        g["gameId"] for g in selected_games
        if g["status"] == "played" and g.get("outcomeAuthoritative") is not False and (
            g.get("beat") is None or g.get("realizedFpts") is None
            or g.get("_rawRealized", g.get("realizedFpts")) is None)
    ]

    if forecast_after_ids:
        grade_status, reason = "excluded", "forecast_after_tipoff"
    elif decision_after_ids:
        grade_status, reason = "excluded", "decision_after_tipoff"
    elif not selected_ids:
        grade_status, reason = "excluded", "no_selected_games"
    elif pending_reschedule_ids:
        grade_status, reason = "pending", "reschedule_pending_verification"
    elif cross_week_unverified_ids:
        grade_status, reason = "excluded", "cross_week_move_unverified"
    elif cross_week_verified_ids:
        grade_status, reason = "excluded", "cross_week_move_excluded"
    elif selected_dnp_ids:
        grade_status, reason = "excluded", "selected_dnp_unverifiable"
    elif selected_scoring_pending_ids:
        grade_status = "pending"
        if len(selected_scoring_provisional_ids) == len(selected_scoring_pending_ids):
            reason = "scoring_provisional"
        elif any(
                g["gameId"] in selected_scoring_pending_ids
                and (str(g.get("scoringStatus") or "").startswith("unavailable")
                     or g.get("gradeAvailability") == "unavailable_scoring_evidence")
                for g in selected_games):
            reason = "scoring_unavailable"
        else:
            reason = "pending_scoring_evidence"
    elif selected_unknown_ids or non_ambiguous_missing or incomplete_selected_played:
        grade_status, reason = "pending", "pending_final"
    elif not eligibility_verified:
        grade_status, reason = "excluded", "unverifiable_eligibility"
    else:
        grade_status, reason = "graded", "graded"

    weekly_beat = None
    realized_best = None
    if grade_status == "graded":
        played_selected = [g for g in selected_games if g["status"] == "played"]
        if played_selected:
            weekly_beat = any(bool(g.get("_rawBeat", g.get("beat"))) for g in played_selected)
            realized_best = round(max(
                float(g.get("_rawRealized", g.get("realizedFpts")))
                for g in played_selected), 4)
        else:
            weekly_beat = False

    single_game = []
    for entry in game_results:
        single_status, single_reason = _single_game_grade(
            entry, eligibility_verified=eligibility_verified,
            authoritative_cross_week=authoritative_cross_week_eligibility)
        single_game.append({
            "gameId": entry["gameId"],
            "selectedForOdds": bool(entry.get("selectedForOdds")),
            "status": entry.get("status"),
            "played": entry.get("played"),
            "realizedFpts": entry.get("realizedFpts"),
            "pBeatsScoreIfPlays": entry.get("pBeatsScoreIfPlays"),
            "beat": entry.get("beat"),
            "graded": single_status == "graded",
            "gradeStatus": single_status,
            "reason": single_reason,
            "forecastAfterTipoff": bool(entry.get("forecastAfterTipoff")),
            "decisionAfterTipoff": bool(entry.get("decisionAfterTipoff")),
            "weekAssignmentVerified": bool(entry.get("weekAssignmentVerified", False)),
            "crossWeekVerifiedMove": bool(entry.get("crossWeekVerifiedMove")),
            "crossWeekMoveExcluded": bool(
                entry["gameId"] in cross_week_ids and entry.get("crossWeekVerifiedMove")),
            "sameWeekVerifiedMove": bool(entry.get("sameWeekVerifiedMove")),
            "finalRevision": entry.get("finalRevision"),
            "resolverVersion": entry.get("resolverVersion"),
            "resultState": entry.get("resultState"),
            "scoringStatus": entry.get("scoringStatus"),
            "scoringReason": entry.get("scoringReason"),
            "gradeAvailability": entry.get("gradeAvailability"),
            "outcomeAuthoritative": entry.get("outcomeAuthoritative"),
            "authoritativeFpts": entry.get("authoritativeFpts"),
            "provisionalFpts": entry.get("provisionalFpts"),
            "computedFpts": entry.get("computedFpts"),
            "outcomeEvidence": entry.get("outcomeEvidence"),
        })

    flags = {
        "incompleteResults": bool(selected_unknown_ids or non_ambiguous_missing
                                  or incomplete_selected_played),
        "ambiguousEligibility": bool(selected_ambiguous_ids),
        "nonAppearance": bool(selected_dnp_ids),
        "unverifiableEligibility": not eligibility_verified,
        "reschedulePendingVerification": bool(pending_reschedule_ids),
        "forecastAfterTipoff": bool(forecast_after_ids),
        "decisionAfterTipoff": bool(decision_after_ids),
        "crossWeekMoveUnverified": bool(cross_week_unverified_ids),
        "crossWeekMoveExcluded": bool(cross_week_verified_ids),
        "noSelectedGames": not selected_ids,
        "scoringProvisional": any(
            g.get("scoringStatus") == "provisional_unverified_discipline"
            for g in game_results),
        "scoringUnavailable": any(
            str(g.get("scoringStatus") or "").startswith("unavailable")
            or g.get("gradeAvailability") == "unavailable_scoring_evidence"
            for g in game_results),
        "scoringPending": bool(selected_scoring_pending_ids),
        "outcomeObservationPending": any(
            g.get("observationPending") for g in game_results),
    }
    reason_codes = [reason]
    for code, active in (
            ("forecast_after_tipoff", bool(forecast_after_ids)),
            ("decision_after_tipoff", bool(decision_after_ids)),
            ("no_selected_games", not selected_ids),
            ("reschedule_pending_verification", bool(pending_reschedule_ids)),
            ("ambiguous_eligibility", bool(selected_ambiguous_ids)),
            ("scoring_provisional", bool(selected_scoring_pending_ids)
             and grade_status == "pending" and reason == "scoring_provisional"),
            ("scoring_unavailable", bool(selected_scoring_pending_ids)
             and grade_status == "pending" and reason == "scoring_unavailable"),
            ("pending_scoring_evidence", bool(selected_scoring_pending_ids)
             and grade_status == "pending" and reason == "pending_scoring_evidence"),
            ("pending_final", bool(selected_unknown_ids or non_ambiguous_missing)),
            ("cross_week_move_unverified", bool(cross_week_unverified_ids)),
            ("cross_week_move_excluded", bool(cross_week_verified_ids)),
            ("selected_dnp_unverifiable", bool(selected_dnp_ids)),
            ("pending_final_incomplete_played", bool(incomplete_selected_played)),
            ("unverifiable_eligibility", not eligibility_verified)):
        if active and code not in reason_codes:
            reason_codes.append(code)
    public_games = []
    for entry in game_results:
        public_entry = {key: value for key, value in entry.items()
                        if not key.startswith("_")}
        public_games.append(public_entry)
    decision_evidence = final_resolution.decision_evidence_summary(decision)
    scoring_summary = final_resolution.scoring_evidence_summary(game_results)
    saved_coverage = game_sets.coverage_from_odds(odds, decision)
    requested_ids = list(saved_coverage.get("requestedGameIds") or game_ids)
    eligible_ids = list(saved_coverage.get("usableGameIds") or selected_ids)
    coverage_grading = game_sets.grading_coverage(
        saved_coverage, weekly_status=grade_status, weekly_reason=reason,
        selected_played_ids=[g["gameId"] for g in selected_games
                             if g["status"] == "played"],
        selected_dnp_ids=selected_dnp_ids,
        selected_pending_ids=[g["gameId"] for g in selected_games
                              if g["status"] == "unknown"],
        selected_missing_ids=non_ambiguous_missing,
        selected_excluded_ids=[g["gameId"] for g in selected_games
                               if g.get("status") == "unknown"
                               and g.get("appearancePresent")]
        + [g["gameId"] for g in selected_games if g.get("weekChanged")
           and not (authoritative_cross_week_eligibility
                    or g.get("authoritativeDecisionEligibility"))],
        graded_single_game_ids=[item["gameId"] for item in single_game
                                if item.get("graded")],
        result_game_ids=[g["gameId"] for g in game_results],
        result_played_ids=played_ids,
        result_dnp_ids=dnp_ids,
        result_missing_ids=missing_ids,
        result_excluded_ids=[item["gameId"] for item in single_game
                             if item.get("gradeStatus") == "excluded"],
        saved_probability=odds.get("pBeatsScoreIfPlaysSelectedGames"),
    )
    coverage_flat = game_sets.decision_coverage_fields(
        saved_coverage, include_selected=False, include_missing=False)
    return {
        "decisionId": decision.get("decisionId"),
        "gradeStatus": grade_status,
        "reason": reason,
        "reasonCodes": reason_codes,
        "flags": flags,
        "resolverVersion": final_resolution.RESOLVER_VERSION,
        "responseSemantics": dict(final_resolution.AS_OF_SEMANTICS),
        "decisionEvidence": decision_evidence,
        "outcomeEvidenceSummary": scoring_summary,
        "scoringEvidenceSummary": scoring_summary,
        "rule": lock_in.RULE,
        "tieRule": lock_in.TIE_RULE,
        "scoreToBeat": score_to_beat,
        "week": decision.get("week"),
        "playerId": decision.get("playerId"),
        "leagueId": decision.get("leagueId"),
        "rosterId": decision.get("rosterId"),
        "forecastIssuedAt": decision.get("forecastIssuedAt"),
        "modelVersion": decision.get("modelVersion"),
        "scoringVersion": decision.get("scoringVersion"),
        "scheduleVersion": decision.get("scheduleVersion"),
        "eligibilitySource": decision.get("eligibilitySource"),
        "eligibilityVerified": eligibility_verified,
        "scoreSource": decision.get("scoreSource"),
        "selectedGameIds": selected_ids,
        "requestedGameIds": requested_ids,
        "eligibleGameIds": eligible_ids,
        **coverage_flat,
        "gameSetCoverage": coverage_grading,
        "playedGameIds": played_ids,
        "dnpGameIds": dnp_ids,
        "nonAppearanceGameIds": selected_dnp_ids,
        "missingGameIds": missing_ids,
        "incompleteSelectedPlayedGameIds": incomplete_selected_played,
        "games": public_games,
        "beat": weekly_beat,
        "weekly": {
            "selectedGameIds": selected_ids,
            "requestedGameIds": requested_ids,
            "eligibleGameIds": eligible_ids,
            "usableGameIds": list(saved_coverage.get("usableGameIds") or []),
            "omittedGameIds": list(saved_coverage.get("omittedGameIds") or []),
            "coverageStatus": saved_coverage.get("status"),
            "probabilityStatus": saved_coverage.get("probabilityStatus"),
            "pBeatsScoreIfPlaysSelectedGames": odds.get("pBeatsScoreIfPlaysSelectedGames"),
            "pathModelVersion": odds.get("pathModelVersion"),
            "probabilityMethod": odds.get("probabilityMethod"),
            "graded": grade_status == "graded",
            "gradeStatus": grade_status,
            "beat": weekly_beat,
            "realizedBestFpts": realized_best,
            "scope": odds.get("scope", lock_in.SCOPE),
            "reason": reason,
            "reschedulePending": bool(pending_reschedule_ids),
            "crossWeekMoveExcluded": bool(cross_week_ids),
            "crossWeekVerifiedMoveExcluded": bool(cross_week_verified_ids),
            "crossWeekUnverifiedMoveExcluded": bool(cross_week_unverified_ids),
            "crossWeekVerifiedMoveIds": cross_week_verified_ids,
            "singleGameIndependent": True,
        },
        "singleGame": single_game,
        "scheduleVerification": {
            "resolver": resolver_name,
            "resolverVersion": final_resolution.RESOLVER_VERSION,
            "asOfSemantics": dict(final_resolution.AS_OF_SEMANTICS),
            "task5ResolverHook": True,
            "pendingVerification": bool(pending_reschedule_ids),
            "rescheduleGameIds": sorted(set(pending_reschedule_ids)),
            "missingGameIds": missing_ids,
            "note": ("Replay hook separates single-game and weekly grades, treats "
                     "verified same-week moves as gradeable and verified cross-week "
                     "moves as excluded unless authoritative eligibility is supplied."),
        },
    }


def _excluded_decision_payload(decision, reason, *, error=None):
    error_code = getattr(error, "code", None)
    snapshot_unavailable = reason == "forecast_revision_expired"
    snapshot_mismatch = reason in {"scoring_configuration_mismatch", "saved_snapshot_mismatch"}
    odds = decision.get("odds") or {}
    selected_ids = list(odds.get("selectedGameIds") or [])
    saved_coverage = game_sets.coverage_from_odds(odds, decision)
    requested_ids = list(saved_coverage.get("requestedGameIds")
                         or decision.get("gameIds") or [])
    eligible_ids = list(saved_coverage.get("usableGameIds") or selected_ids)
    coverage_grading = game_sets.grading_coverage(
        saved_coverage, weekly_status="excluded", weekly_reason=reason,
        result_game_ids=list(decision.get("gameIds") or []),
        saved_probability=odds.get("pBeatsScoreIfPlaysSelectedGames"),
    )
    coverage_flat = game_sets.decision_coverage_fields(
        saved_coverage, include_selected=False, include_missing=False)
    return {
        "decisionId": decision.get("decisionId"),
        "gradeStatus": "excluded",
        "reason": reason,
        "reasonCodes": [reason],
        "resolverVersion": final_resolution.RESOLVER_VERSION,
        "responseSemantics": dict(final_resolution.AS_OF_SEMANTICS),
        "decisionEvidence": final_resolution.decision_evidence_summary(decision),
        "flags": {"snapshotUnavailable": snapshot_unavailable,
                  "snapshotMismatch": snapshot_mismatch,
                  "scoringConfigurationMismatch": reason == "scoring_configuration_mismatch"},
        "rule": lock_in.RULE,
        "tieRule": lock_in.TIE_RULE,
        "scoreToBeat": decision.get("scoreToBeat"),
        "week": decision.get("week"),
        "playerId": decision.get("playerId"),
        "leagueId": decision.get("leagueId"),
        "rosterId": decision.get("rosterId"),
        "forecastIssuedAt": decision.get("forecastIssuedAt"),
        "modelVersion": decision.get("modelVersion"),
        "scoringVersion": decision.get("scoringVersion"),
        "eligibilitySource": decision.get("eligibilitySource"),
        "eligibilityVerified": decision.get("eligibilitySource") == "sleeper_verified",
        "selectedGameIds": selected_ids,
        "requestedGameIds": requested_ids,
        "eligibleGameIds": eligible_ids,
        **coverage_flat,
        "gameSetCoverage": coverage_grading,
        "playedGameIds": [],
        "dnpGameIds": [],
        "nonAppearanceGameIds": [],
        "missingGameIds": [],
        "games": [],
        "beat": None,
        "weekly": {
            "selectedGameIds": selected_ids,
            "requestedGameIds": requested_ids,
            "eligibleGameIds": eligible_ids,
            "usableGameIds": list(saved_coverage.get("usableGameIds") or []),
            "omittedGameIds": list(saved_coverage.get("omittedGameIds") or []),
            "coverageStatus": saved_coverage.get("status"),
            "probabilityStatus": saved_coverage.get("probabilityStatus"),
            "pBeatsScoreIfPlaysSelectedGames": odds.get(
                "pBeatsScoreIfPlaysSelectedGames"),
            "pathModelVersion": (decision.get("odds") or {}).get("pathModelVersion"),
            "probabilityMethod": (decision.get("odds") or {}).get("probabilityMethod"),
            "graded": False,
            "gradeStatus": "excluded",
            "beat": None,
            "realizedBestFpts": None,
            "reason": reason,
        },
        "singleGame": [],
        "snapshotError": {
            "code": error_code or reason,
            "detail": str(error) if error is not None else None,
        },
        "scheduleVerification": {"resolver": None, "task5ResolverHook": True},
    }


def grade_decision(db, decision, *, now=None, schedule_resolver=None,
                   final_resolver=None, finalization_hook=None,
                   authoritative_cross_week_eligibility=False):
    """Grade one saved decision using replay hooks; never rewrites saved rows.

    The decision/evidence state is resolved at the same historical ``now``
    cutoff as lock_in.grade_as_of/finalize so later evidence revisions or
    local attachments cannot leak into an earlier historical grade.  A
    decision locally recorded after the cutoff fails explicitly.
    """
    now_iso = _norm_ts(now) if now is not None else datetime.now(timezone.utc).isoformat()
    base_cutoff_view = {
        "decisionId": decision.get("decisionId") if isinstance(decision, dict)
        else None,
        "decisionAt": decision.get("decisionAt") if isinstance(decision, dict)
        else None,
    }
    final_resolution.validate_finalization_cutoff(
        db, base_cutoff_view, now_iso)
    if (db is not None and isinstance(decision, dict)
            and decision.get("decisionId")):
        raw = lock_in._fetch_decision_raw(db, decision["decisionId"])
        if raw is not None:
            state = lock_in.resolve_decision_state(
                db, decision["decisionId"], as_of=now_iso)
            if not state.get("decisionAvailable"):
                raise final_resolution.FinalizationCutoffError(
                    f"decision {decision.get('decisionId')} is unavailable at "
                    f"historical cutoff {now_iso}: "
                    f"{state.get('reason') or 'DECISION_NOT_RECORDED_AT_CUTOFF'}",
                    code=state.get("reason")
                    or "DECISION_NOT_RECORDED_AT_CUTOFF",
                    detail={
                        "decisionId": decision.get("decisionId"),
                        "cutoff": now_iso,
                        "reason": state.get("reason"),
                    })
            decision = state["decision"]
            final_resolution.validate_finalization_cutoff(
                db, decision, now_iso)
    try:
        lock_in._snapshot_for_decision(db, decision)
    except lock_in.ForecastRevisionExpired as error:
        return _excluded_decision_payload(decision, "forecast_revision_expired", error=error)
    except ValueError as error:
        message = str(error).casefold()
        if "scoring" in message:
            return _excluded_decision_payload(
                decision, "scoring_configuration_mismatch", error=error)
        return _excluded_decision_payload(decision, "saved_snapshot_mismatch", error=error)
    odds = decision.get("odds") or {}
    odds_by_id = {entry["gameId"]: entry for entry in (odds.get("games") or [])}
    game_inputs = {entry["gameId"]: entry for entry in (decision.get("gameInputs") or [])}
    selected_set = set(odds.get("selectedGameIds") or [])
    score_to_beat = float(decision["scoreToBeat"])
    if final_resolver is not None:
        resolve = final_resolver
        def call_resolver(db_arg, decision_arg, game_input_arg, now_arg):
            return resolve(db_arg, decision_arg, game_input_arg, now_arg)
    else:
        def call_resolver(db_arg, decision_arg, game_input_arg, now_arg):
            return replay_resolve_game_final(
                db_arg, decision_arg, game_input_arg, now_arg,
                schedule_resolver=schedule_resolver)
    resolver_name = getattr(call_resolver, "__name__", "replay_resolve_game_final")
    game_results = []
    for game_id in decision.get("gameIds") or []:
        game_input = game_inputs.get(game_id, {"gameId": game_id})
        resolved = call_resolver(db, decision, game_input, now_iso) or {}
        status = resolved.get("status")
        if status not in {"played", "dnp", "unknown"}:
            raise ValueError(f"Resolver returned invalid status for game {game_id}: {status!r}")
        played = resolved.get("played")
        if played is None and status != "unknown":
            played = status == "played"
        outcome_authoritative = resolved.get("outcomeAuthoritative")
        if outcome_authoritative is None:
            outcome_authoritative = True
        outcome_authoritative = bool(outcome_authoritative)
        realized_fpts = resolved.get("realizedFpts")
        beat = resolved.get("beat")
        if not outcome_authoritative and status == "played":
            realized_fpts = None
            beat = None
        if beat is None and status == "played" and realized_fpts is not None:
            beat = float(realized_fpts) > score_to_beat
        odds_entry = odds_by_id.get(game_id, {})
        entry = {
            "gameId": game_id,
            "forecastId": odds_entry.get("forecastId", game_input.get("forecastId")),
            "forecastBasis": odds_entry.get("forecastBasis", game_input.get("forecastBasis")),
            "selectedForOdds": game_id in selected_set,
            "pBeatsScoreIfPlays": odds_entry.get("pBeatsScoreIfPlays"),
            "status": status,
            "played": played,
            "appearanceStatus": resolved.get("appearanceStatus"),
            "appearanceDate": resolved.get("appearanceDate"),
            "appearancePresent": resolved.get("appearancePresent", status != "unknown"),
            "ambiguousEligibility": bool(resolved.get("ambiguousEligibility", False)),
            "scoringError": resolved.get("scoringError"),
            "realizedFpts": realized_fpts,
            "beat": beat,
            "source": resolved.get("source"),
            "savedDate": game_input.get("date"),
            "savedWeek": game_input.get("week"),
            "savedTipoff": game_input.get("tipoff"),
            "actualDate": resolved.get("actualDate"),
            "verifiedTipoff": resolved.get("verifiedTipoff"),
            "actualWeek": resolved.get("actualWeek"),
            "timingVerified": resolved.get("timingVerified"),
            "weekAssignmentVerified": resolved.get("weekAssignmentVerified"),
            "moveVerified": resolved.get("moveVerified"),
            "leadHours": resolved.get("leadHours"),
            "forecastAfterTipoff": bool(resolved.get("forecastAfterTipoff", False)),
            "decisionAfterTipoff": bool(resolved.get("decisionAfterTipoff", False)),
            "scheduledTipoff": resolved.get("scheduledTipoff"),
            "tipoffSource": resolved.get("tipoffSource"),
            "scheduleSource": resolved.get("scheduleSource"),
            "rescheduleUnresolved": bool(resolved.get("rescheduleUnresolved", False)),
            "reschedulePendingVerification": bool(
                resolved.get("reschedulePendingVerification", False)),
            "dateChanged": bool(resolved.get("dateChanged", False)),
            "weekChanged": bool(resolved.get("weekChanged", False)),
            "tipoffChanged": bool(resolved.get("tipoffChanged", False)),
            "sameWeekVerifiedMove": bool(resolved.get("sameWeekVerifiedMove", False)),
            "crossWeekVerifiedMove": bool(resolved.get("crossWeekVerifiedMove", False)),
            "authoritativeDecisionEligibility": bool(
                resolved.get("authoritativeDecisionEligibility", False)),
            "finalRevision": resolved.get("finalRevision"),
            "resolverVersion": (resolved.get("resolverVersion")
                                or final_resolution.RESOLVER_VERSION),
            "resultState": resolved.get("resultState") or (
                "verified_played" if status == "played" else
                "verified_dnp" if status == "dnp" else "missing_final"),
            "outcomeEvidence": resolved.get("outcomeEvidence"),
            "scoringEvidence": (resolved.get("scoringEvidence")
                                or resolved.get("outcomeEvidence")),
            "scoringStatus": resolved.get("scoringStatus"),
            "scoringReason": resolved.get("scoringReason"),
            "gradeAvailability": resolved.get("gradeAvailability"),
            "gradeStatus": resolved.get("gradeStatus"),
            "outcomeAuthoritative": outcome_authoritative,
            "authoritative": bool(resolved.get(
                "authoritative", outcome_authoritative)),
            "authoritativeFpts": resolved.get("authoritativeFpts", realized_fpts),
            "provisionalFpts": resolved.get("provisionalFpts"),
            "computedFpts": resolved.get("computedFpts"),
            "scoringReasonCode": resolved.get("scoringReasonCode"),
            "appearanceResolutionStatus": resolved.get(
                "appearanceResolutionStatus"),
            "appearanceResolutionReason": resolved.get(
                "appearanceResolutionReason"),
            "appearanceKnownFrom": resolved.get("appearanceKnownFrom"),
            "appearanceKnownUntil": resolved.get("appearanceKnownUntil"),
            "appearanceRevisionId": resolved.get("appearanceRevisionId"),
            "appearanceBodySha256": resolved.get("appearanceBodySha256"),
            "appearanceSource": resolved.get("appearanceSource"),
            "appearanceVerified": resolved.get("appearanceVerified"),
            "observationPending": bool(resolved.get(
                "observationPending", status == "unknown")),
            "verifiedCompletion": resolved.get("verifiedCompletion"),
            "completionPending": bool(resolved.get("completionPending", False)),
            "_rawBeat": resolved.get("_rawBeat", beat),
            "_rawRealized": (resolved.get("_rawRealized", resolved.get(
                "realizedRawFpts", realized_fpts))
                if outcome_authoritative else None),
        }
        if entry["realizedFpts"] is not None:
            entry["realizedFpts"] = round(float(entry["realizedFpts"]), 4)
        if entry["_rawRealized"] is not None:
            entry["_rawRealized"] = float(entry["_rawRealized"])
        game_results.append(entry)
    builder = finalization_hook or decision_finalize_payload
    return builder(
        decision, odds, game_results, resolver_name=resolver_name,
        authoritative_cross_week_eligibility=authoritative_cross_week_eligibility)


def prospective_report(db, *, now=None, schedule_resolver=None,
                       final_resolver=None, finalization_hook=None):
    """Report saved Lock-In decisions with authoritative prospective eligibility.

    Every saved row is still graded for visibility, but prospective sample
    membership and release-gate sufficiency are computed only from distinct
    independently verified contemporaneous real decisions with verified
    pre-outcome eligibility and authoritative graded outcomes.  Retrospective,
    self-reported/assertion-only, fixture/synthetic, excluded and legacy rows
    are reported separately and never inflate the authoritative sample.
    """
    requirements = {
        "matchedWeeklyEvents": MIN_WEEKLY_CASES,
        "distinctPlayers": MIN_WEEKLY_PLAYERS,
        "independentWeeks": MIN_WEEKLY_BLOCKS,
        "singleGameGraded": MIN_SINGLE_GAME_CASES,
    }
    try:
        table_exists = bool(db.execute(
            "SELECT 1 FROM sqlite_master WHERE type='table' AND name='lock_in_decisions'"
        ).fetchone())
    except sqlite3.Error:
        table_exists = False
    if not table_exists:
        return {
            "available": False,
            "reason": "LOCK_IN_DECISION_LOG_TABLE_UNAVAILABLE",
            "decisionCount": 0,
            "independentDecisionCount": 0,
            "duplicatePlayerWeekCount": 0,
            "gradedWeeklyCount": 0,
            "results": [],
            "sample": {
                "sufficient": False,
                "blocker": INSUFFICIENT_PROSPECTIVE,
                "blockers": ["NO_REAL_RECORDED_DECISIONS",
                             INSUFFICIENT_PROSPECTIVE],
                "required": requirements,
                "note": ("Only verified real lock_in_decisions count; mocked "
                         "tests and synthetic fixtures never satisfy this sample."),
            },
            "prospectiveSample": None,
        }
    try:
        as_of = _norm_ts(now) if now is not None else None
        listed = lock_in.list_decisions(db, as_of=as_of)
    except (sqlite3.Error, ValueError) as error:
        return {
            "available": False,
            "reason": f"LOCK_IN_DECISION_LOG_UNREADABLE:{type(error).__name__}",
            "decisionCount": 0,
            "independentDecisionCount": 0,
            "duplicatePlayerWeekCount": 0,
            "gradedWeeklyCount": 0,
            "results": [],
            "sample": {
                "sufficient": False,
                "blocker": INSUFFICIENT_PROSPECTIVE,
                "required": requirements,
            },
            "prospectiveSample": None,
        }
    decisions = listed.get("decisions") or []
    extra_results = {}
    replay_errors = []
    for info in decisions:
        decision_id = str(info.get("decisionId"))
        try:
            payload = grade_decision(
                db, info, now=now, schedule_resolver=schedule_resolver,
                final_resolver=final_resolver, finalization_hook=finalization_hook)
        except Exception as error:  # noqa: BLE001 - future cutoff and malformed rows
            code = getattr(error, "code", None)
            if code in prospective_sample.ERROR_OUTCOME_REASONS or isinstance(
                    error, ValueError):
                payload = {
                    "decisionId": decision_id,
                    "_blocked": True,
                    "gradeStatus": "blocked",
                    "reason": code or "PROSPECTIVE_GRADING_ERROR",
                    "reasonCodes": [code or "PROSPECTIVE_GRADING_ERROR"],
                    "outcomeError": code or "PROSPECTIVE_GRADING_ERROR",
                    "detail": str(error),
                    "decisionEvidence": (
                        final_resolution.decision_evidence_summary(info)
                        if "final_resolution" in globals() else None),
                }
                replay_errors.append({
                    "decisionId": decision_id,
                    "code": code or type(error).__name__,
                    "detail": str(error),
                })
            else:
                raise
        extra_results[decision_id] = payload
    analysis = prospective_sample.analyze_decisions(
        decisions, db=db, extra_results=extra_results,
        requirements=requirements, as_of=as_of)
    rows = analysis["rows"]
    summary = analysis["summary"]
    graded_rows = []
    for row in rows:
        info = row.get("_decision") or {}
        payload = row.get("_payload")
        payload = payload if isinstance(payload, dict) else {}
        canonical = row.get("canonicalIdentity") or {}
        graded_rows.append({
            "decisionId": row.get("decisionId"),
            "leagueId": info.get("leagueId"),
            "rosterId": info.get("rosterId"),
            "playerId": info.get("playerId"),
            "week": info.get("week"),
            "season": row.get("season"),
            "matchupId": row.get("matchupId"),
            "decisionAt": info.get("decisionAt"),
            "recordedAt": info.get("recordedAt"),
            "deadline": info.get("deadline"),
            "forecastIssuedAt": info.get("forecastIssuedAt"),
            "scoreToBeat": info.get("scoreToBeat"),
            "scoringVersion": info.get("scoringVersion"),
            "modelVersion": info.get("modelVersion"),
            "gradeStatus": payload.get("gradeStatus"),
            "reason": payload.get("reason"),
            "reasonCodes": payload.get("reasonCodes"),
            "beat": payload.get("beat"),
            "resolverVersion": payload.get("resolverVersion"),
            "decisionEvidence": payload.get("decisionEvidence"),
            "outcomeEvidenceSummary": payload.get("outcomeEvidenceSummary"),
            "scoringEvidenceSummary": payload.get("scoringEvidenceSummary"),
            "weekly": {
                "gradeStatus": (payload.get("weekly") or {}).get("gradeStatus"),
                "reason": (payload.get("weekly") or {}).get("reason"),
                "beat": (payload.get("weekly") or {}).get("beat"),
                "realizedBestFpts": (payload.get("weekly") or {}).get("realizedBestFpts"),
                "pBeatsScoreIfPlaysSelectedGames": (
                    payload.get("weekly") or {}).get("pBeatsScoreIfPlaysSelectedGames"),
                "selectedGameIds": (payload.get("weekly") or {}).get("selectedGameIds"),
                "pathModelVersion": (payload.get("weekly") or {}).get("pathModelVersion"),
                "coverageStatus": (payload.get("weekly") or {}).get("coverageStatus"),
                "probabilityStatus": (payload.get("weekly") or {}).get("probabilityStatus"),
            },
            "singleGame": payload.get("singleGame") or [],
            "flags": payload.get("flags") or {},
            "reasonCodes": payload.get("reasonCodes") or [],
            "requestedGameIds": payload.get("requestedGameIds") or [],
            "eligibleGameIds": payload.get("eligibleGameIds") or [],
            "usableGameIds": payload.get("usableGameIds") or [],
            "omittedGameIds": payload.get("omittedGameIds") or [],
            "coverageStatus": payload.get("coverageStatus"),
            "probabilityStatus": payload.get("probabilityStatus"),
            "omitted": payload.get("omitted") or [],
            "omittedByReason": payload.get("omittedByReason") or {},
            "gameSetCoverage": payload.get("gameSetCoverage"),
            "snapshotError": payload.get("snapshotError"),
            "prospectiveCategory": row.get("prospectiveCategory"),
            "sampleGroup": row.get("sampleGroup"),
            "evidenceClass": row.get("evidenceClass"),
            "timingClass": row.get("timingClass"),
            "verificationStatus": row.get("verificationStatus"),
            "authoritativeVerified": row.get("authoritativeVerified"),
            "independentSourceVerified": row.get("independentSourceVerified"),
            "evidenceRecordVerification": row.get(
                "evidenceRecordVerification"),
            "evidenceVerificationMethod": row.get(
                "evidenceVerificationMethod"),
            "evidenceSourceIdentity": row.get("evidenceSourceIdentity"),
            "evidenceArtifactDigest": row.get("evidenceArtifactDigest"),
            "evidenceVerificationBlockers": list(
                row.get("evidenceVerificationBlockers") or []),
            "excludedFromEvidence": row.get("excludedFromEvidence"),
            "assertionOnly": row.get("assertionOnly"),
            "sourceLabelOnly": row.get("sourceLabelOnly"),
            "syntheticOrExcluded": row.get("syntheticOrExcluded"),
            "selfReported": row.get("selfReported"),
            "prospectiveEligible": row.get("prospectiveEligible"),
            "authoritativeProspectiveEligible": row.get(
                "authoritativeProspectiveEligible"),
            "preOutcomeEligible": row.get("preOutcomeEligible"),
            "authoritativePreOutcomeEligible": row.get(
                "authoritativePreOutcomeEligible"),
            "blockers": list(row.get("prospectiveBlockerCodes") or []),
            "blockingReasons": list(row.get("blockingReasons") or []),
            "verificationBlockers": list(row.get("verificationBlockers") or []),
            "authoritativeBlockers": list(
                row.get("authoritativeBlockers") or []),
            "advisories": list(row.get("advisories") or []),
            "snapshotVerified": row.get("snapshotVerified"),
            "snapshotReason": row.get("snapshotReason"),
            "canonicalIdentity": {
                "leagueId": canonical.get("leagueId"),
                "rosterId": canonical.get("rosterId"),
                "season": canonical.get("season"),
                "matchupId": canonical.get("matchupId"),
                "matchupWeek": canonical.get("matchupWeek"),
                "playerId": canonical.get("playerId"),
                "gameIds": canonical.get("gameIds"),
                "groupKey": canonical.get("groupKey"),
                "eventWeekKey": canonical.get("eventWeekKey"),
                "scoringConfigurationKey": canonical.get(
                    "scoringConfigurationKey"),
                "scoringConfiguration": canonical.get("scoringConfiguration"),
                "complete": canonical.get("complete"),
            },
            "groupKey": row.get("groupKey"),
            "eventWeekKey": row.get("eventWeekKey"),
            "scoringConfigurationKey": row.get("scoringConfigurationKey"),
            "gradingCoverage": row.get("gradingCoverage"),
            "outcomeState": row.get("outcomeState"),
            "outcomeAuthoritative": row.get("outcomeAuthoritative"),
            "authoritativeGrade": row.get("authoritativeGrade"),
            "prospectiveGradeable": row.get("prospectiveGradeable"),
            "pending": row.get("pending"),
            "provisional": row.get("provisional"),
            "unknownOutcome": row.get("unknownOutcome"),
            "excludedOutcome": row.get("excludedOutcome"),
            "blocked": row.get("blocked"),
            "outcomeError": row.get("outcomeError"),
            "primaryForPlayerWeek": row.get("primaryForPlayerWeek"),
            "duplicatePlayerWeek": row.get("duplicatePlayerWeek"),
            "representativeForGroup": row.get("representativeForGroup"),
            "primaryForEventWeek": row.get("primaryForEventWeek"),
            "duplicateEventWeek": row.get("duplicateEventWeek"),
            "duplicateReasons": list(row.get("duplicateReasons") or []),
            "primaryForPlayerGameOutcome": dict(
                row.get("primaryForPlayerGameOutcome") or {}),
            "duplicatePlayerGameOutcome": row.get(
                "duplicatePlayerGameOutcome"),
            "authoritativeWeeklyPrimary": row.get(
                "authoritativeWeeklyPrimary"),
            "authoritativeSingleGamePrimaryKeys": list(
                row.get("authoritativeSingleGamePrimaryKeys") or []),
            "authoritativeSampleMember": row.get(
                "authoritativeSampleMember"),
            "authoritativeSampleExclusionReasons": list(
                row.get("authoritativeSampleExclusionReasons") or []),
        })
    representatives = [row for row in rows if row.get("primaryForPlayerWeek")]
    status_counts = Counter(str(row.get("gradeStatus")) for row in representatives)
    reason_counts = Counter(row.get("reason") for row in representatives)
    weekly_reason_counts = Counter(
        str((row.get("_payload") or {}).get("weekly", {}).get("reason")
            if isinstance((row.get("_payload") or {}).get("weekly"), dict)
            else row.get("reason"))
        for row in representatives)
    auth = summary["authoritativeSample"]
    reported = summary["reportedSample"]
    return {
        "available": True,
        "source": "real_lock_in_decision_log",
        "version": summary["version"],
        "contractVersion": summary["contractVersion"],
        "decisionCount": len(decisions),
        "independentDecisionCount": summary["distinctDecisions"],
        "duplicatePlayerWeekCount": summary["duplicateDecisionCount"],
        "duplicateReasons": summary["duplicateReasons"],
        "gradedWeeklyCount": reported["distinctWeeklyEvents"],
        "gradedWeeklyDistinctPlayers": reported["distinctPlayers"],
        "gradedWeeklyWeeks": reported["distinctWeeks"],
        "gradedWeeklyWeekCount": reported["distinctWeekCount"],
        "singleGameGradedCount": reported["distinctSingleGameCases"],
        "brierReference": reported["brierReference"],
        "authoritativeGradedWeeklyCount": auth["distinctWeeklyEvents"],
        "authoritativeGradedWeeklyDistinctPlayers": auth["distinctPlayers"],
        "authoritativeGradedWeeklyWeeks": auth["distinctWeeks"],
        "authoritativeGradedWeeklyWeekCount": auth["distinctWeekCount"],
        "authoritativeGradedWeeklyBlocks": auth["blocks"],
        "authoritativeGradedWeeklyBlockCount": auth["distinctBlocks"],
        "authoritativeSingleGameGradedCount": auth["distinctSingleGameCases"],
        "authoritativeBrierReference": auth["brierReference"],
        "reportedSample": reported,
        "reportedGradedWeeklyCount": reported["distinctWeeklyEvents"],
        "gradeStatusCounts": dict(sorted(status_counts.items())),
        "reasonCounts": dict(sorted(reason_counts.items())),
        "weeklyReasonCounts": dict(sorted(weekly_reason_counts.items())),
        "authoritativeGradeStatusCounts": dict(sorted(Counter(
            row.get("outcomeState") for row in rows
            if row.get("authoritativeWeeklyPrimary")).items())),
        "provenanceCounts": summary["provenanceCounts"],
        "representativeProvenanceCounts": summary[
            "representativeProvenanceCounts"],
        "sampleGroupCounts": summary["sampleGroupCounts"],
        "representativeSampleGroupCounts": summary[
            "representativeSampleGroupCounts"],
        "assertionOnly": summary["assertionOnly"],
        "preOutcomeEligibility": summary["preOutcomeEligibility"],
        "outcomeCounts": summary["outcomeCounts"],
        "gradeable": summary["gradeable"],
        "verifiedCoverage": summary["verifiedCoverage"],
        "duplicateEventWeekOutcomeCount": summary[
            "duplicateEventWeekOutcomeCount"],
        "duplicatePlayerGameOutcomeCount": summary[
            "duplicatePlayerGameOutcomeCount"],
        "authoritativeSample": auth,
        "sample": summary["sample"],
        "prospectiveSample": summary,
        "grading": {
            "everySavedRowGraded": True,
            "gradedRowCount": len(graded_rows),
            "representativeRowCount": len(representatives),
            "blockedFutureOrErrorRows": replay_errors,
        },
        "results": graded_rows,
        "representativeDecisionIds": [
            row.get("decisionId") for row in representatives],
    }


# ---------------------------------------------------------------------------
# Release gate evaluation


def _prospective_gate_summary(prospective):
    prospective = prospective or {}
    sample = prospective.get("sample") or {}
    auth = (sample.get("authoritative")
            or (prospective.get("authoritativeSample") or {}))
    contract = prospective.get("prospectiveSample") or {}
    return {
        "authoritativeOnly": True,
        "sampleSufficient": bool(sample.get("sufficient")),
        "sampleBlocker": sample.get("blocker"),
        "sampleBlockers": list(sample.get("blockers") or []),
        "totalDecisions": contract.get(
            "totalDecisions", prospective.get("decisionCount")),
        "distinctDecisions": contract.get(
            "distinctDecisions", prospective.get("independentDecisionCount")),
        "authoritativeDistinctWeeklyEvents": auth.get("distinctWeeklyEvents"),
        "authoritativeDistinctPlayers": auth.get("distinctPlayers"),
        "authoritativeDistinctWeeks": auth.get("distinctWeekCount"),
        "authoritativeDistinctSingleGameCases": auth.get(
            "distinctSingleGameCases"),
        "source": prospective.get("source"),
        "contractVersion": prospective.get(
            "contractVersion", prospective_sample.PROSPECTIVE_CONTRACT_VERSION),
        "evidenceVerificationContractVersion": prospective.get(
            "evidenceVerificationContractVersion"),
        "note": ("Only distinct independently verified contemporaneous real "
                 "decisions with authoritative graded outcomes satisfy the "
                 "prospective sample gate; synthetic/retrospective rows are "
                 "reported separately and excluded."),
    }


def evaluate_gate(*, game_cases, weekly_cases, thresholds, holdout_available,
                  holdout_blocker=None, prospective=None, arms=ARMS):
    """Evaluate the frozen predeclaration §6 sample and release rules."""
    game_cases = list(game_cases or [])
    weekly_cases = list(weekly_cases or [])
    prospective = prospective or {}
    prospective_gate = _prospective_gate_summary(prospective)
    candidate_names = list(CANDIDATE_ARMS)
    early_blockers = None
    if not holdout_available:
        early_blockers = [holdout_blocker or "PRIMARY_UNTOUCHED_HOLDOUT_UNAVAILABLE"]
    elif not game_cases:
        early_blockers = [holdout_blocker or "INSUFFICIENT_SAMPLE_UNTOUCHED_HOLDOUT_PER_GAME"]
        if not weekly_cases:
            early_blockers.append("INSUFFICIENT_SAMPLE_UNTOUCHED_HOLDOUT_WEEKLY")
    if early_blockers is not None:
        candidates = {
            candidate: {
                "status": OUTCOME_INSUFFICIENT,
                "sampleSufficient": False,
                "historicalChecksEvaluated": False,
                "historicalChecksPassed": False,
                "checks": {},
                "gameChecks": {},
                "weeklyChecks": {},
                "singleGameChecks": {},
                "blockers": list(early_blockers),
            }
            for candidate in candidate_names
        }
        return {
            "outcome": OUTCOME_INSUFFICIENT,
            "blockers": list(early_blockers),
            "holdoutAvailable": bool(holdout_available),
            "candidateResults": candidates,
            "passedCandidates": [],
            "prospectiveSampleSufficient": bool(
                (prospective.get("sample") or {}).get("sufficient")),
            "prospectiveSample": prospective_gate,
            "note": ("No promotion; defaults and Lock-In odds stay unchanged. "
                     "Form remains explanation-only pending task-5 integration "
                     "and untouched holdout evidence."),
        }
    game_summary = aggregate_case_set(game_cases, thresholds, arms=arms)
    weekly_summary = aggregate_case_set(weekly_cases, thresholds, arms=arms) if weekly_cases else {
        "n": 0, "arms": {}, "comparisons": {}
    }
    single_week_cases = [case for case in weekly_cases if case.get("selectedGames") == 1]
    single_summary = (aggregate_case_set(single_week_cases, thresholds, arms=arms)
                      if single_week_cases else {"n": 0, "arms": {}, "comparisons": {}})
    prospective_sufficient = bool((prospective.get("sample") or {}).get("sufficient"))
    candidate_results = {}
    for candidate in candidate_names:
        blockers = []
        sample_issues = []
        key = f"deployedProduction->{candidate}"
        comparison = (game_summary.get("comparisons") or {}).get(key)
        paired = (comparison or {}).get("paired") or {}
        n = int(paired.get("n") or 0)
        players = int(paired.get("distinctPlayers") or 0)
        blocks = int(paired.get("blocks") or 0)
        blocks40 = int(paired.get("blocksWithAtLeast40Cases") or 0)
        if candidate == "formUpdatedEfficiency":
            if not (n >= MIN_UPDATED_CASES and players >= MIN_UPDATED_PLAYERS
                    and blocks >= MIN_UPDATED_BLOCKS):
                sample_issues.append(INSUFFICIENT_UPDATED)
                blockers.append(INSUFFICIENT_UPDATED)
        else:
            if not (n >= MIN_GAME_CASES and players >= MIN_GAME_PLAYERS
                    and blocks >= MIN_GAME_BLOCKS and blocks40 >= 2):
                sample_issues.append("INSUFFICIENT_PER_GAME_ROLE")
                blockers.append("INSUFFICIENT_SAMPLE_PER_GAME_ROLE")
        comparisons = {}
        game_checks = {}
        if not sample_issues and comparison:
            candidate_side = comparison.get("candidateSummary") or {}
            baseline_side = comparison.get("baselineSummary") or {}
            bootstrap = comparison.get("bootstrap") or {}
            crps_boot = (bootstrap.get("crpsBaselineMinusCandidate") or {})
            brier_boot = (bootstrap.get("meanBrierBaselineMinusCandidate") or {})
            game_checks["crps"] = {
                "passed": bool(
                    paired["candidateMinusBaselineCrps"] <= CRPS_IMPROVEMENT
                    and crps_boot.get("available")
                    and crps_boot.get("lower", -1) > 0),
                "candidateMinusBaseline": paired["candidateMinusBaselineCrps"],
                "tolerance": CRPS_IMPROVEMENT,
                "bootstrapLowerDeployedMinusCandidate": crps_boot.get("lower"),
                "bootstrapAvailable": bool(crps_boot.get("available")),
            }
            game_checks["strictBeatBrier"] = {
                "passed": bool(
                    paired["candidateMinusBaselineMeanBrier"] <= BRIER_IMPROVEMENT
                    and brier_boot.get("available")
                    and brier_boot.get("lower", -1) > 0
                    and paired["candidateMinusBaselineReferenceBrier"]
                    <= REFERENCE_BRIER_TOLERANCE),
                "candidateMinusBaseline": paired["candidateMinusBaselineMeanBrier"],
                "tolerance": BRIER_IMPROVEMENT,
                "referenceDelta": paired["candidateMinusBaselineReferenceBrier"],
                "referenceTolerance": REFERENCE_BRIER_TOLERANCE,
                "bootstrapLowerDeployedMinusCandidate": brier_boot.get("lower"),
                "bootstrapAvailable": bool(brier_boot.get("available")),
            }
            game_checks["medianError"] = {
                "passed": bool(
                    paired["candidateMinusBaselineMedianAbsError"]
                    <= MEDIAN_ERROR_TOLERANCE),
                "candidateMinusBaseline": paired["candidateMinusBaselineMedianAbsError"],
                "tolerance": MEDIAN_ERROR_TOLERANCE,
            }
            game_checks["intervals"] = {
                "passed": bool(
                    candidate_side.get("coverage50", 0) >= COVERAGE50_MIN
                    and candidate_side.get("coverage80", 0) >= COVERAGE80_MIN
                    and paired["candidateMinusBaselineCoverage50"]
                    >= -COVERAGE_DELTA_TOLERANCE
                    and paired["candidateMinusBaselineCoverage80"]
                    >= -COVERAGE_DELTA_TOLERANCE
                    and paired["candidateMinusBaselineWidth50"]
                    <= MEAN_WIDTH50_TOLERANCE
                    and paired["candidateMinusBaselineWidth80"]
                    <= MEAN_WIDTH80_TOLERANCE),
                "coverage50": candidate_side.get("coverage50"),
                "coverage80": candidate_side.get("coverage80"),
                "deltaCoverage50": paired["candidateMinusBaselineCoverage50"],
                "deltaCoverage80": paired["candidateMinusBaselineCoverage80"],
                "deltaWidth50": paired["candidateMinusBaselineWidth50"],
                "deltaWidth80": paired["candidateMinusBaselineWidth80"],
            }
            if candidate == "formUpdatedEfficiency":
                inc_key = "formCurrentRole->formUpdatedEfficiency"
                inc = (game_summary.get("comparisons") or {}).get(inc_key)
                inc_paired = (inc or {}).get("paired") or {}
                inc_checks = {}
                if inc_paired:
                    inc_checks = {
                        "passed": bool(
                            inc_paired["candidateMinusBaselineCrps"]
                            <= UPDATED_CRPS_TOLERANCE
                            and inc_paired["candidateMinusBaselineMeanBrier"]
                            <= UPDATED_BRIER_TOLERANCE
                            and inc_paired["candidateMinusBaselineCoverage50"]
                            >= -COVERAGE_DELTA_TOLERANCE
                            and inc_paired["candidateMinusBaselineCoverage80"]
                            >= -COVERAGE_DELTA_TOLERANCE
                            and inc_paired["candidateMinusBaselineWidth50"]
                            <= MEAN_WIDTH50_TOLERANCE
                            and inc_paired["candidateMinusBaselineWidth80"]
                            <= MEAN_WIDTH80_TOLERANCE),
                        "crpsDelta": inc_paired["candidateMinusBaselineCrps"],
                        "meanBrierDelta": inc_paired["candidateMinusBaselineMeanBrier"],
                        "deltaCoverage50": inc_paired["candidateMinusBaselineCoverage50"],
                        "deltaCoverage80": inc_paired["candidateMinusBaselineCoverage80"],
                        "deltaWidth50": inc_paired["candidateMinusBaselineWidth50"],
                        "deltaWidth80": inc_paired["candidateMinusBaselineWidth80"],
                        "n": inc_paired.get("n"),
                    }
                else:
                    inc_checks = {"passed": False, "reason": "NO_MATCHED_CURRENT_VS_UPDATED"}
                game_checks["updatedIncremental"] = inc_checks
            comparisons[key] = comparison
        # Weekly sample and checks
        weekly_comparison = (weekly_summary.get("comparisons") or {}).get(key)
        weekly_paired = (weekly_comparison or {}).get("paired") or {}
        w_n = int(weekly_paired.get("n") or 0)
        w_players = int(weekly_paired.get("distinctPlayers") or 0)
        w_blocks = int(weekly_paired.get("blocks") or 0)
        single_comparison = (single_summary.get("comparisons") or {}).get(key)
        single_paired = (single_comparison or {}).get("paired") or {}
        single_matched_count = int(single_paired.get("n") or 0)
        weekly_sample_ok = bool(
            w_n >= MIN_WEEKLY_CASES and w_players >= MIN_WEEKLY_PLAYERS
            and w_blocks >= MIN_WEEKLY_BLOCKS)
        single_sample_ok = single_matched_count >= MIN_SINGLE_GAME_CASES
        if not weekly_sample_ok:
            sample_issues.append(INSUFFICIENT_WEEKLY)
            blockers.append(INSUFFICIENT_WEEKLY)
        if not single_sample_ok:
            sample_issues.append("INSUFFICIENT_SAMPLE_SINGLE_GAME")
            blockers.append("INSUFFICIENT_SAMPLE_SINGLE_GAME")
        weekly_checks = {}
        if weekly_comparison and weekly_sample_ok:
            w_candidate = weekly_comparison.get("candidateSummary") or {}
            w_bootstrap = weekly_comparison.get("bootstrap") or {}
            w_brier_boot = (w_bootstrap.get("meanBrierBaselineMinusCandidate") or {})
            weekly_checks["strictBeatBrier"] = {
                "passed": bool(
                    weekly_paired["candidateMinusBaselineMeanBrier"]
                    <= WEEKLY_BRIER_IMPROVEMENT
                    and w_brier_boot.get("available")
                    and w_brier_boot.get("lower", -1) > 0
                    and weekly_paired["candidateMinusBaselineReferenceBrier"]
                    <= REFERENCE_BRIER_TOLERANCE),
                "candidateMinusBaseline": weekly_paired["candidateMinusBaselineMeanBrier"],
                "tolerance": WEEKLY_BRIER_IMPROVEMENT,
                "referenceDelta": weekly_paired["candidateMinusBaselineReferenceBrier"],
                "bootstrapLowerDeployedMinusCandidate": w_brier_boot.get("lower"),
            }
            weekly_checks["weeklyBestCrpsIntervals"] = {
                "passed": bool(
                    weekly_paired["candidateMinusBaselineCrps"]
                    <= WEEKLY_CRPS_WORSENING_TOLERANCE
                    and w_candidate.get("coverage50", 0) >= COVERAGE50_MIN
                    and w_candidate.get("coverage80", 0) >= COVERAGE80_MIN
                    and weekly_paired["candidateMinusBaselineCoverage50"]
                    >= -COVERAGE_DELTA_TOLERANCE
                    and weekly_paired["candidateMinusBaselineCoverage80"]
                    >= -COVERAGE_DELTA_TOLERANCE
                    and weekly_paired["candidateMinusBaselineWidth50"]
                    <= MEAN_WIDTH50_TOLERANCE
                    and weekly_paired["candidateMinusBaselineWidth80"]
                    <= MEAN_WIDTH80_TOLERANCE),
                "candidateMinusBaselineCrps": weekly_paired["candidateMinusBaselineCrps"],
                "tolerance": WEEKLY_CRPS_WORSENING_TOLERANCE,
                "coverage50": w_candidate.get("coverage50"),
                "coverage80": w_candidate.get("coverage80"),
                "deltaCoverage50": weekly_paired["candidateMinusBaselineCoverage50"],
                "deltaCoverage80": weekly_paired["candidateMinusBaselineCoverage80"],
                "deltaWidth50": weekly_paired["candidateMinusBaselineWidth50"],
                "deltaWidth80": weekly_paired["candidateMinusBaselineWidth80"],
            }
        single_checks = {}
        if single_comparison and single_sample_ok:
            s_boot = ((single_comparison.get("bootstrap") or {})
                      .get("meanBrierBaselineMinusCandidate") or {})
            single_checks["strictBeatBrier"] = {
                "passed": bool(
                    single_paired.get("candidateMinusBaselineMeanBrier", 1)
                    <= WEEKLY_BRIER_IMPROVEMENT
                    and s_boot.get("available") and s_boot.get("lower", -1) > 0
                    and single_paired.get("candidateMinusBaselineReferenceBrier", 1)
                    <= REFERENCE_BRIER_TOLERANCE),
                "candidateMinusBaseline": single_paired.get("candidateMinusBaselineMeanBrier"),
                "referenceDelta": single_paired.get("candidateMinusBaselineReferenceBrier"),
                "bootstrapLowerDeployedMinusCandidate": s_boot.get("lower"),
                "n": single_paired.get("n"),
            }
        elif single_summary.get("n", 0) == 0:
            single_checks = {"strictBeatBrier": {"passed": False, "reason": "NO_SINGLE_GAME_CASES"}}
        game_passed = bool(game_checks) and all(
            check.get("passed") for check in game_checks.values())
        weekly_passed = bool(weekly_checks) and all(
            check.get("passed") for check in weekly_checks.values())
        single_passed = bool(single_checks) and all(
            check.get("passed") for check in single_checks.values())
        historical_checks_evaluated = bool(
            not sample_issues and game_checks and weekly_checks and single_checks)
        historical_passed = bool(
            game_passed and weekly_passed and single_passed)
        if sample_issues:
            if INSUFFICIENT_UPDATED in sample_issues:
                status = INSUFFICIENT_UPDATED
            elif INSUFFICIENT_WEEKLY in sample_issues or (
                    "INSUFFICIENT_SAMPLE_SINGLE_GAME" in sample_issues):
                status = INSUFFICIENT_WEEKLY
            else:
                status = OUTCOME_INSUFFICIENT
            if not prospective_sufficient:
                blockers.append(INSUFFICIENT_PROSPECTIVE)
        elif historical_checks_evaluated and not historical_passed:
            status = OUTCOME_FAILED
            if not prospective_sufficient:
                blockers.append(INSUFFICIENT_PROSPECTIVE)
        elif not historical_checks_evaluated:
            # Sample minima were met but a required check could not be
            # computed; never treat missing checks as a pass.
            status = OUTCOME_FAILED
            blockers.append("REQUIRED_GATE_CHECKS_UNAVAILABLE")
            if not prospective_sufficient:
                blockers.append(INSUFFICIENT_PROSPECTIVE)
        elif not prospective_sufficient:
            status = OUTCOME_INSUFFICIENT
            blockers.append(INSUFFICIENT_PROSPECTIVE)
        else:
            status = OUTCOME_PASSED
        if status == OUTCOME_FAILED and historical_checks_evaluated:
            failed_checks = []
            for section_name, checks in (("game", game_checks),
                                         ("weekly", weekly_checks),
                                         ("singleGame", single_checks)):
                for check_name, check in (checks or {}).items():
                    if not check.get("passed"):
                        failed_checks.append(f"CHECK_FAILED:{section_name}.{check_name}")
            if failed_checks:
                blockers.extend(failed_checks)
            elif "REQUIRED_GATE_CHECKS_UNAVAILABLE" not in blockers:
                blockers.append("HISTORICAL_GATE_CHECKS_FAILED")
        candidate_results[candidate] = {
            "status": status,
            "sampleSufficient": not sample_issues and prospective_sufficient,
            "historicalChecksEvaluated": historical_checks_evaluated,
            "historicalChecksPassed": bool(historical_checks_evaluated and historical_passed),
            "gameSample": {"n": n, "distinctPlayers": players, "blocks": blocks,
                           "blocksWithAtLeast40Cases": blocks40},
            "weeklySample": {"n": w_n, "distinctPlayers": w_players, "blocks": w_blocks,
                             "singleGameMatched": single_matched_count},
            "prospectiveSampleSufficient": prospective_sufficient,
        "prospectiveSample": prospective_gate,
            "blockers": blockers,
            "gameChecks": game_checks,
            "weeklyChecks": weekly_checks,
            "singleGameChecks": single_checks,
        }
    passed = [candidate for candidate, result in candidate_results.items()
              if result.get("status") == OUTCOME_PASSED]
    any_metric_failure = any(
        result.get("status") == OUTCOME_FAILED for result in candidate_results.values())
    overall_blockers = sorted({
        blocker for result in candidate_results.values() for blocker in result.get("blockers", [])
    })
    if passed:
        outcome = OUTCOME_PASSED
    elif any_metric_failure:
        outcome = OUTCOME_FAILED
    else:
        outcome = OUTCOME_INSUFFICIENT
        if not overall_blockers:
            overall_blockers = [OUTCOME_INSUFFICIENT]
    return {
        "outcome": outcome,
        "blockers": overall_blockers,
        "holdoutAvailable": True,
        "candidateResults": candidate_results,
        "passedCandidates": passed,
        "prospectiveSampleSufficient": prospective_sufficient,
        "note": ("No promotion; defaults and Lock-In odds stay unchanged. "
                 "Form remains explanation-only pending task-5 integration "
                 "and untouched holdout evidence." if not passed else
                 "Release gate passed on declared evidence; promotion still requires "
                 "explicit integration review and this track changes no defaults."),
    }


# ---------------------------------------------------------------------------
# Replay runner, provenance and CLI


def _holdout_outcome_evidence(db, weights, *, grade_cutoff=None,
                              label_resolver=None):
    """Untouched-holdout outcome readiness using authoritative labels only.

    Only verified played outcomes with complete scoring evidence and recorded
    availability at the declared cutoff count toward ``available`` /
    ``playedOutcomeRows``.  Provisional, legacy-diagnostic, pending, DNP,
    corrupt and unavailable outcomes are reported as labelled diagnostic
    counters and cannot certify holdout readiness.
    """
    max_date = None
    try:
        row = db.execute("SELECT MAX(date) FROM appearances").fetchone()
        max_date = row[0] if row else None
    except sqlite3.OperationalError:
        pass
    cutoff_info = _default_grade_cutoff_info(db, explicit=grade_cutoff)
    if label_resolver is None:
        label_resolver = replay_targets.TargetLabelResolver(
            db, scoring_weights=weights or {},
            grade_cutoff=cutoff_info["value"])
    played = 0
    distinct_players = set()
    distinct_dates = set()
    status_counts = Counter()
    reason_counts = Counter()
    diagnostic_sample_values = defaultdict(list)
    try:
        keys = sorted({
            (str(game), str(player))
            for game, player in db.execute(
                "SELECT DISTINCT game,player FROM appearances "
                "WHERE date>=? AND date<=?", (HOLDOUT_START, HOLDOUT_END))
        })
    except sqlite3.OperationalError:
        keys = []
    for game, player in keys:
        label = label_resolver.label(game, player)
        status = str(label.get("labelStatus"))
        status_counts[status] += 1
        if status == replay_targets.LABEL_AUTHORITATIVE:
            value = _finite_number(label.get("labelValue"))
            if value is not None:
                played += 1
                distinct_players.add(player)
                day = label.get("targetDate")
                if day:
                    distinct_dates.add(str(day)[:10])
        else:
            value = replay_targets._finite(label.get("diagnosticValue"))
            if value is None:
                value = replay_targets._finite(label.get("provisionalFpts"))
            if value is not None and len(diagnostic_sample_values[status]) < 5:
                diagnostic_sample_values[status].append(value)
        for reason in ([label.get("reason")] if label.get("reason") else []) + list(
                label.get("reasons") or []):
            reason_counts[str(reason)] += 1
    available = played > 0
    return {
        "window": [HOLDOUT_START, HOLDOUT_END],
        "playedOutcomeRows": played,
        "authoritativeOutcomeRows": played,
        "provisionalOutcomeRows": status_counts.get(
            replay_targets.LABEL_PROVISIONAL, 0),
        "legacyDiagnosticOutcomeRows": status_counts.get(
            replay_targets.LABEL_LEGACY_DIAGNOSTIC, 0),
        "pendingOutcomeRows": status_counts.get(
            replay_targets.LABEL_PENDING, 0),
        "excludedNonappearanceRows": status_counts.get(
            replay_targets.LABEL_EXCLUDED_NONAPPEARANCE, 0),
        "unavailableOutcomeRows": status_counts.get(
            replay_targets.LABEL_UNAVAILABLE, 0),
        "distinctPlayers": len(distinct_players),
        "distinctDates": sorted(distinct_dates),
        "maxStoredAppearanceDate": max_date,
        "available": available,
        "reason": None if available else "NO_VERIFIED_OUTCOMES_IN_PRIMARY_HOLDOUT_WINDOW",
        "labelStatusCounts": dict(sorted(status_counts.items())),
        "reasonCounts": dict(sorted(reason_counts.items())),
        "diagnosticSampleValues": {
            str(key): list(value)
            for key, value in sorted(diagnostic_sample_values.items())},
        "gradeCutoff": cutoff_info.get("value"),
        "gradeCutoffSource": cutoff_info.get("source"),
        "labelContractVersion": replay_targets.REPLAY_TARGET_CONTRACT_VERSION,
    }


def _aggregate_by_block(cases, thresholds, *, block_key="evidenceBlock"):
    buckets = defaultdict(list)
    for case in cases:
        buckets[str(case.get(block_key) or "unknown")].append(case)
    result = {}
    for block in sorted(buckets):
        subset = buckets[block]
        result[block] = {
            "n": len(subset),
            "summary": aggregate_case_set(subset, thresholds),
        }
    return result


def _provenance_from_origins(origin_cache):
    by_date = {}
    reason_counts = Counter()
    builder_counts = Counter()
    calibration_counts = Counter()
    closing_available = 0
    for key, origin in sorted(origin_cache.items()):
        # Skip injected non-origin entries if any.
        if not isinstance(origin, dict) or "targetDate" not in origin:
            continue
        target_date = origin.get("targetDate")
        existing = by_date.get(target_date)
        if existing is not None:
            continue
        summary = _case_origin_summary(origin)
        by_date[target_date] = summary
        builder_counts[str(summary.get("originBuilder"))] += 1
        calibration_counts[str(summary.get("calibrationAvailable"))] += 1
        if summary.get("closingFitAvailable"):
            closing_available += 1
        for reason in summary.get("artifactReasons") or []:
            reason_counts[str(reason)] += 1
    dates = sorted(by_date)
    return {
        "originCount": len(dates),
        "originDates": dates,
        "originBuilders": dict(sorted(builder_counts.items())),
        "calibrationAvailableOrigins": int(calibration_counts.get("True", 0)),
        "calibrationUnavailableOrigins": int(calibration_counts.get("False", 0)),
        "closingFitAvailableOrigins": closing_available,
        "artifactReasonCounts": dict(sorted(reason_counts.items())),
        "byDate": by_date,
    }


def _serialize_arm_entry(entry):
    """Drop raw draws from report output while retaining provenance fields."""
    return {key: value for key, value in (entry or {}).items() if key != "draws"}


def _case_manifest_entry(case, *, grader_cutoff=None):
    provenance = case.get("provenance") or {}
    label = case.get("targetLabel") or {}
    return {
        "caseId": case.get("caseId"),
        "caseType": case.get("caseType"),
        "playerId": case.get("playerId"),
        "gameId": case.get("gameId"),
        "gameIds": list(case.get("selectedGameIds") or
                        ([case.get("gameId")] if case.get("gameId") else [])),
        "targetDate": case.get("date") or case.get("weekStart"),
        "week": case.get("week"),
        "issueTime": case.get("issueTime"),
        "gradeCutoff": case.get("gradeCutoff") or grader_cutoff,
        "scoringVersion": case.get("scoringVersion"),
        "modelVersion": label.get("modelVersion"),
        "authoritative": bool(case.get("authoritative")),
        "diagnosticOnly": bool(case.get("diagnosticOnly")),
        "targetLabelStatus": (case.get("targetLabelStatus")
                              or label.get("labelStatus")),
        "targetLabelEligibility": (case.get("targetLabelEligibility")
                                   or label.get("labelEligibility")),
        "labelRevisionId": label.get("labelRevisionId"),
        "labelRevisionHash": label.get("labelRevisionHash"),
        "labelAvailableAt": label.get("labelAvailableAt"),
        "outcomeId": label.get("outcomeId"),
        "evidenceKey": label.get("evidenceKey"),
        "opportunitySource": (case.get("opportunity") or {}).get(
            "opportunitySource") if isinstance(case.get("opportunity"), dict)
        else None,
        "opportunityAuthoritative": bool(
            (case.get("opportunity") or {}).get("authoritative")
            if isinstance(case.get("opportunity"), dict) else False),
        "scheduleMembershipVerified": bool(
            provenance.get("scheduleMembershipVerified")),
        "scheduleGrouping": provenance.get("scheduleGrouping"),
        "originBuilder": provenance.get("originBuilder"),
        "originSource": provenance.get("source"),
        "origin": case.get("origin"),
        "approximationLabels": list(provenance.get("approximationLabels") or []),
        "fixtureMarker": provenance.get("fixtureMarker"),
    }


def _opportunity_summary(opportunities):
    rows = [item for item in (opportunities or []) if isinstance(item, dict)]
    return {
        "count": len(rows),
        "authoritativeCount": sum(1 for item in rows if item.get("authoritative")),
        "diagnosticCount": sum(1 for item in rows if item.get("diagnosticOnly")),
        "fixedPregameCount": sum(1 for item in rows if item.get("fixedPregame")),
        "scheduleVerifiedCount": sum(
            1 for item in rows if item.get("scheduleVerified")),
        "caseIds": [item.get("caseId") for item in rows],
        "opportunityIds": [item.get("opportunityId") for item in rows],
        "approximationLabelCounts": dict(sorted(Counter(
            code for item in rows
            for code in (item.get("approximationLabels") or [])).items())),
    }


def run_replay(db, *, blocks=("retrospective_audit",), league=None, config=None,
               schedule=None, origin_builder=None, thresholds=None,
               max_per_date=MAX_CASES_PER_DATE, max_cases_per_week=None,
               now=None, schedule_resolver=None, final_resolver=None,
               finalization_hook=None, season=None, roster=None,
               grade_cutoff=None, diagnostic_only=False):
    """Run the predeclared replay and return a JSON-safe report dictionary."""
    explicit_config = config is not None
    if config is None:
        config = load_snapshot_config(
            db, league=league, season=season, roster=roster)
    if not config:
        raise ValueError(
            "No scoped saved snapshot scoring configuration available for "
            f"replay (league={league!r}, season={season!r}, roster={roster!r}); "
            "ambiguous leagues require an explicit league/config")
    weights = {str(key): float(value) for key, value in config["scoringWeights"].items()}
    scoring_version = config.get("computedScoringVersion") or model.scoring_version(weights)
    league = str(league or config.get("leagueId"))
    season = config.get("season") if season is None else season
    if schedule is None:
        schedule = load_replay_schedule(db, league=league)
    elif callable(schedule):
        schedule = schedule(db, league)
    if schedule is None:
        schedule = load_replay_schedule(db, league=league)
    cutoff_info = _default_grade_cutoff_info(
        db, schedule=schedule, explicit=grade_cutoff)
    label_resolver = replay_targets.TargetLabelResolver(
        db, scoring_weights=weights,
        grade_cutoff=cutoff_info["value"],
        scoring_version=scoring_version,
        model_version=config.get("modelVersion") or model.VERSION,
        fixture_markers=(replay_targets.is_fixture_marked(schedule) or None))
    threshold_meta = None
    if thresholds is None:
        thresholds, threshold_meta = frozen_thresholds(
            db, weights, grade_cutoff=cutoff_info["value"],
            label_resolver=label_resolver)
    else:
        thresholds = sorted(float(value) for value in thresholds)
        threshold_meta = {"thresholds": thresholds, "provided": True,
                          "gradeCutoff": cutoff_info["value"]}
    if origin_builder is None:
        origin_builder = LocalRollingOriginBuilder(
            db, league=league, weights=weights, fit_artifacts=True,
            season=season, roster=roster or config.get("rosterId"))
    origin_cache = {}
    holdout_evidence = _holdout_outcome_evidence(
        db, weights, grade_cutoff=cutoff_info["value"],
        label_resolver=label_resolver)
    block_results = {}
    holdout_cases = None
    holdout_week_cases = None
    case_manifest = []
    for block_name in blocks:
        canonical = {
            "retrospective_audit": "retrospective_not_untouched",
            "retrospective_not_untouched": "retrospective_not_untouched",
            "development": "development",
            "primary_untouched_holdout": "primary_untouched_holdout",
            "holdout": "primary_untouched_holdout",
        }.get(block_name)
        if canonical is None:
            raise ValueError(f"Unknown evidence block: {block_name}")
        start, end = BLOCK_RANGES[canonical]
        if canonical == "primary_untouched_holdout" and not holdout_evidence["available"]:
            # Never fit artifacts or fabricate projections for an unavailable
            # untouched holdout; record the exact blocker instead.
            holdout_cases = []
            holdout_week_cases = []
            block_results[canonical] = {
                "requestedBlock": block_name,
                "dateRange": [start, end],
                "available": False,
                "reason": (holdout_evidence.get("reason")
                           or "PRIMARY_UNTOUCHED_HOLDOUT_UNAVAILABLE"),
                "game": {
                    "selection": {"dateRange": [start, end], "byDate": {},
                                  "totalCases": 0, "authoritativeCases": 0,
                                  "diagnosticCases": 0, "pendingOutcomes": 0},
                    "excluded": {}, "n": 0, "authoritativeN": 0,
                    "diagnosticN": 0, "pendingOutcomeCount": 0,
                    "authoritativeSummary": {"n": 0, "arms": {}, "comparisons": {}},
                    "diagnosticSummary": {"n": 0, "arms": {}, "comparisons": {}},
                    "summary": {"n": 0, "arms": {}, "comparisons": {}},
                    "byEvidenceBlock": {},
                    "labelSummary": replay_targets.summarize_labels([]),
                    "opportunities": _opportunity_summary([]),
                    "caseManifest": [],
                },
                "weekly": {
                    "selection": {"dateRange": [start, end], "weeks": {},
                                  "totalCases": 0, "pendingCases": 0,
                                  "authoritativeCases": 0, "diagnosticCases": 0},
                    "excluded": {}, "pendingCount": 0, "pendingByReason": {},
                    "pendingByWeek": {}, "pendingSamples": [], "n": 0,
                    "authoritativeN": 0, "diagnosticN": 0,
                    "mixedBlockCases": 0, "includesMixedBlocks": False,
                    "authoritativeSummary": {"n": 0, "arms": {}, "comparisons": {}},
                    "diagnosticSummary": {"n": 0, "arms": {}, "comparisons": {}},
                    "summary": {"n": 0, "arms": {}, "comparisons": {}},
                    "singleGameSummary": {"n": 0, "arms": {}, "comparisons": {}},
                    "multiGameSummary": {"n": 0, "arms": {}, "comparisons": {}},
                    "byEvidenceBlock": {},
                    "labelSummary": replay_targets.summarize_labels([]),
                    "opportunities": _opportunity_summary([]),
                    "cohortAuthority": {
                        "prospectiveLockInGate": False,
                        "countsTowardProspectiveLockInGate": False,
                        "reason": "PRIMARY_UNTOUCHED_HOLDOUT_UNAVAILABLE",
                    },
                    "caseManifest": [],
                },
            }
            continue
        game_run = build_game_cases(
            db, schedule=schedule, origin_builder=origin_builder, weights=weights,
            league=league, scoring_version=scoring_version, start=start, end=end,
            max_per_date=max_per_date, origin_cache=origin_cache,
            label_resolver=label_resolver,
            grade_cutoff=cutoff_info["value"], diagnostic_only=diagnostic_only)
        game_cases = game_run["cases"]
        game_authoritative = game_run.get("authoritativeCases") or []
        game_diagnostic = game_run.get("diagnosticCases") or []
        weekly_run = build_weekly_cases(
            db, schedule=schedule, origin_builder=origin_builder, weights=weights,
            league=league, scoring_version=scoring_version, start=start, end=end,
            origin_cache=origin_cache,
            max_cases_per_week=max_cases_per_week,
            label_resolver=label_resolver,
            grade_cutoff=cutoff_info["value"], diagnostic_only=diagnostic_only)
        weekly_cases = weekly_run["cases"]
        weekly_authoritative = weekly_run.get("authoritativeCases") or []
        weekly_diagnostic = weekly_run.get("diagnosticCases") or []
        game_by_block = _aggregate_by_block(game_cases, thresholds)
        game_combined = (aggregate_case_set(game_cases, thresholds)
                         if game_cases else {"n": 0, "arms": {}, "comparisons": {}})
        game_authoritative_summary = (
            aggregate_case_set(game_authoritative, thresholds)
            if game_authoritative else {"n": 0, "arms": {}, "comparisons": {}})
        game_diagnostic_summary = (
            aggregate_case_set(game_diagnostic, thresholds)
            if game_diagnostic else {"n": 0, "arms": {}, "comparisons": {}})
        weekly_authoritative_summary = (
            aggregate_case_set(weekly_authoritative, thresholds)
            if weekly_authoritative else {"n": 0, "arms": {}, "comparisons": {}})
        weekly_diagnostic_summary = (
            aggregate_case_set(weekly_diagnostic, thresholds)
            if weekly_diagnostic else {"n": 0, "arms": {}, "comparisons": {}})
        weekly_by_block_raw = defaultdict(list)
        for case in weekly_cases:
            weekly_by_block_raw[str(case.get("evidenceBlock") or "unknown")].append(case)
        weekly_by_block = {}
        for label, subset in sorted(weekly_by_block_raw.items()):
            single = [case for case in subset if case.get("selectedGames") == 1]
            multi = [case for case in subset if case.get("selectedGames") != 1]
            weekly_by_block[label] = {
                "n": len(subset),
                "summary": aggregate_case_set(subset, thresholds),
                "singleGameSummary": (aggregate_case_set(single, thresholds)
                                      if single else {"n": 0, "arms": {}, "comparisons": {}}),
                "multiGameSummary": (aggregate_case_set(multi, thresholds)
                                     if multi else {"n": 0, "arms": {}, "comparisons": {}}),
            }
        weekly_pending_counts = Counter(row.get("reason") for row in weekly_run["pending"])
        weekly_pending_by_week = Counter(str(row.get("week")) for row in weekly_run["pending"])
        weekly_single = [case for case in weekly_cases if case.get("selectedGames") == 1]
        weekly_multi = [case for case in weekly_cases if case.get("selectedGames") != 1]
        weekly_coverage_omitted = Counter()
        weekly_coverage_status = Counter()
        weekly_requested_games = 0
        weekly_usable_games = 0
        weekly_omitted_games = 0
        for case in weekly_cases:
            coverage = case.get("gameSetCoverage") or {}
            weekly_coverage_status[coverage.get("status") or "unknown"] += 1
            weekly_requested_games += len(coverage.get("requestedGameIds") or [])
            weekly_usable_games += len(coverage.get("usableGameIds") or [])
            weekly_omitted_games += len(coverage.get("omittedGameIds") or [])
            for code in coverage.get("reasonCodes") or []:
                if code != game_sets.REASON_USABLE:
                    weekly_coverage_omitted[code] += 1
        weekly_game_set_coverage = {
            "schemaVersion": game_sets.COVERAGE_SCHEMA_VERSION,
            "semanticsVersion": game_sets.SEMANTICS_VERSION,
            "casesWithCoverage": sum(weekly_coverage_status.values()),
            "statusCounts": dict(sorted(weekly_coverage_status.items())),
            "requestedGameCount": weekly_requested_games,
            "usableGameCount": weekly_usable_games,
            "omittedGameCount": weekly_omitted_games,
            "omittedByReason": dict(sorted(weekly_coverage_omitted.items())),
            "excludedCaseOmittedByReason": dict(sorted(
                (weekly_run["selection"].get("excludedGameSetReasons") or {}).items())),
        }
        block_manifest = [
            _case_manifest_entry(case, grader_cutoff=cutoff_info["value"])
            for case in game_cases + weekly_cases]
        game_pending_summary = {
            "count": len(game_run.get("pending") or []),
            "byStatus": dict(sorted(Counter(
                str(row.get("labelStatus"))
                for row in game_run.get("pending") or []).items())),
            "byReason": dict(sorted(Counter(
                str(row.get("reason"))
                for row in game_run.get("pending") or []).items())),
            "diagnosticValues": {
                str(row.get("caseId")): row.get("diagnosticValue")
                for row in (game_run.get("pending") or [])[:20]
                if row.get("diagnosticValue") is not None},
        }
        weekly_pending_summary = {
            "count": len(weekly_run["pending"]),
            "byReason": dict(sorted(weekly_pending_counts.items())),
            "labelStatusCounts": dict(sorted(Counter(
                status
                for row in weekly_run["pending"]
                for status in (row.get("labelStatusCounts") or {})).items())),
            "diagnosticRecordCount": len(
                weekly_run.get("diagnosticRecords") or []),
            "diagnosticRecordsByReason": dict(sorted(Counter(
                str(row.get("reason"))
                for row in weekly_run.get("diagnosticRecords") or []).items())),
        }
        block_results[canonical] = {
            "requestedBlock": block_name,
            "dateRange": [start, end],
            "gradeCutoff": cutoff_info.get("value"),
            "gradeCutoffSource": cutoff_info.get("source"),
            "cohortAuthority": {
                "prospectiveLockInGate": False,
                "countsTowardProspectiveLockInGate": False,
                "prospectiveClaimAllowed": False,
                "useC04PairedSavedEventsForProspectiveValidation": True,
                "authoritativeMembershipCohort": {
                    "playerGameCaseCount": len(game_authoritative),
                    "weeklyCaseCount": len(weekly_authoritative),
                    "scheduleMembershipVerified": bool(
                        all(
                            bool(day.get("scheduleMembershipVerified"))
                            for day in (game_run.get("selection") or {}).get(
                                "byDate", {}).values() if day.get("evaluated"))),
                    "fixtureMarked": bool(
                        replay_targets.is_fixture_marked(schedule)
                        or diagnostic_only),
                    "diagnosticOnlyRun": bool(diagnostic_only),
                },
                "conditionalRetrospectiveActualPlayedSubset": {
                    "caseIds": [case.get("caseId")
                                for case in game_cases + weekly_cases],
                    "selectedGameSets": {
                        str(case.get("caseId")): list(
                            case.get("selectedGameIds") or
                            ([case.get("gameId")] if case.get("gameId") else []))
                        for case in (game_cases + weekly_cases)[:100]},
                    "censoring": {
                        "gamePendingOutcomes": len(
                            game_run.get("pending") or []),
                        "gameExcluded": int(sum(
                            (game_run.get("excluded") or {}).values())),
                        "weeklyPendingOutcomes": len(weekly_run["pending"]),
                        "weeklyExcluded": int(sum(
                            weekly_run["excluded"].values())),
                    },
                    "selectionLimitation": (
                        "Historical origin-known scheduled opportunities "
                        "forecast conditional on playing; completed cases are "
                        "censored by actual player appearances/outcomes. "
                        "Cannot count toward genuine prospective Lock-In "
                        "gates or future decision coverage; use C04 paired "
                        "saved decision events for prospective validation."),
                    "countsTowardProspectiveLockInGate": False,
                    "prospectiveClaimAllowed": False,
                },
            },
            "game": {
                "selection": game_run["selection"],
                "excluded": dict(sorted(game_run["excluded"].items())),
                "n": len(game_cases),
                "authoritativeN": len(game_authoritative),
                "diagnosticN": len(game_diagnostic),
                "pendingOutcomeCount": len(game_run.get("pending") or []),
                "pendingOutcomes": game_pending_summary,
                "summary": game_combined,
                "authoritativeSummary": game_authoritative_summary,
                "diagnosticSummary": game_diagnostic_summary,
                "byEvidenceBlock": game_by_block,
                "labelSummary": game_run.get("labelSummary"),
                "opportunities": _opportunity_summary(
                    game_run.get("opportunities") or []),
                "caseManifest": [entry for entry in block_manifest
                                 if entry.get("caseType") == "player_game"],
            },
            "weekly": {
                "selection": weekly_run["selection"],
                "gameSetCoverage": weekly_game_set_coverage,
                "excluded": dict(sorted(weekly_run["excluded"].items())),
                "pendingCount": len(weekly_run["pending"]),
                "pendingByReason": dict(sorted(weekly_pending_counts.items())),
                "pendingByWeek": dict(sorted(weekly_pending_by_week.items())),
                "pendingSamples": weekly_run["pending"][:10],
                "pending": weekly_pending_summary,
                "ambiguousEligibilityCount": int(
                    weekly_run["excluded"].get("ambiguous_eligibility", 0)),
                "selectedDnpCount": int(
                    weekly_run["excluded"].get("selected_dnp_unverifiable", 0)),
                "movedOrRescheduleCount": int(
                    weekly_run["excluded"].get("reschedule_pending_verification", 0)
                    + weekly_run["excluded"].get("moved_outside_selected_week", 0)),
                "n": len(weekly_cases),
                "authoritativeN": len(weekly_authoritative),
                "diagnosticN": len(weekly_diagnostic),
                "mixedBlockCases": len(weekly_by_block_raw.get("mixed_blocks") or []),
                "includesMixedBlocks": bool(weekly_by_block_raw.get("mixed_blocks")),
                "summary": (aggregate_case_set(weekly_cases, thresholds)
                            if weekly_cases else {"n": 0, "arms": {}, "comparisons": {}}),
                "authoritativeSummary": weekly_authoritative_summary,
                "diagnosticSummary": weekly_diagnostic_summary,
                "singleGameSummary": (aggregate_case_set(weekly_single, thresholds)
                                      if weekly_single else {"n": 0, "arms": {}, "comparisons": {}}),
                "multiGameSummary": (aggregate_case_set(weekly_multi, thresholds)
                                     if weekly_multi else {"n": 0, "arms": {}, "comparisons": {}}),
                "byEvidenceBlock": weekly_by_block,
                "labelSummary": weekly_run.get("labelSummary"),
                "opportunities": _opportunity_summary(
                    weekly_run.get("opportunities") or []),
                "cohortAuthority": {
                    "prospectiveLockInGate": False,
                    "countsTowardProspectiveLockInGate": False,
                    "membershipVerified": bool(
                        (weekly_run.get("selection") or {}).get(
                            "weeks") and all(
                            bool(week.get("scheduleMembershipVerified"))
                            for week in (weekly_run.get("selection") or {}).get(
                                "weeks", {}).values() if week.get("evaluated"))),
                    "authoritativeCaseCount": len(weekly_authoritative),
                    "diagnosticCaseCount": len(weekly_diagnostic),
                    "conditionalRetrospectiveActualPlayedSubset": {
                        "caseIds": [case.get("caseId") for case in weekly_cases],
                        "selectedGameSets": {
                            str(case.get("caseId")): list(
                                case.get("selectedGameIds") or [])
                            for case in weekly_cases[:50]},
                        "censoring": {
                            "pendingOutcomes": len(weekly_run["pending"]),
                            "selectedDnp": int(weekly_run["excluded"].get(
                                "selected_dnp_unverifiable", 0)),
                            "ambiguousOrProvisional": int(
                                weekly_run["excluded"].get("ambiguous_eligibility", 0)),
                            "excludedTotal": int(sum(
                                weekly_run["excluded"].values())),
                        },
                        "selectionLimitation": (
                            "Historical week-start team-game set forecast "
                            "conditional on playing; completed events are "
                            "censored by actual player appearances (DNP/"
                            "missing finals excluded). Not a genuine "
                            "prospective Lock-In gate or future decision-"
                            "coverage certification; use C04 paired saved "
                            "decision events for prospective validation."),
                        "countsTowardProspectiveLockInGate": False,
                        "prospectiveClaimAllowed": False,
                    },
                },
                "caseManifest": [entry for entry in block_manifest
                                 if entry.get("caseType") == "weekly_event"],
            },
        }
        case_manifest.extend(block_manifest)
        if canonical == "primary_untouched_holdout":
            holdout_cases = [case for case in game_authoritative
                             if case.get("evidenceBlock") == "primary_untouched_holdout"]
            holdout_week_cases = [
                case for case in weekly_authoritative
                if case.get("evidenceBlock") == "primary_untouched_holdout"
            ]
    prospective = prospective_report(
        db, now=now, schedule_resolver=schedule_resolver,
        final_resolver=final_resolver, finalization_hook=finalization_hook)
    if holdout_cases is None:
        holdout_blocker = (
            "PRIMARY_UNTOUCHED_HOLDOUT_NOT_EVALUATED" if holdout_evidence["available"]
            else ("PRIMARY_UNTOUCHED_HOLDOUT_UNAVAILABLE:"
                  + str(holdout_evidence.get("reason")
                        or "NO_VERIFIED_OUTCOMES_IN_PRIMARY_HOLDOUT_WINDOW")))
        gate = evaluate_gate(
            game_cases=[], weekly_cases=[], thresholds=thresholds,
            holdout_available=False, holdout_blocker=holdout_blocker,
            prospective=prospective)
    elif not holdout_evidence["available"]:
        gate = evaluate_gate(
            game_cases=holdout_cases, weekly_cases=holdout_week_cases,
            thresholds=thresholds, holdout_available=False,
            holdout_blocker=("PRIMARY_UNTOUCHED_HOLDOUT_UNAVAILABLE:"
                             + str(holdout_evidence.get("reason")
                                   or "NO_VERIFIED_OUTCOMES_IN_PRIMARY_HOLDOUT_WINDOW")),
            prospective=prospective)
    else:
        gate = evaluate_gate(
            game_cases=holdout_cases, weekly_cases=holdout_week_cases,
            thresholds=thresholds, holdout_available=True,
            holdout_blocker=None, prospective=prospective)
    predeclaration_path = Path(__file__).resolve().parent.parent / PREDECLARATION_PATH
    predeclaration_exists = predeclaration_path.exists()
    predeclaration_hash = (
        database_sha256(predeclaration_path) if predeclaration_exists else None)
    report = {
        "predeclaration": {
            "path": PREDECLARATION_PATH,
            "resolvedPath": str(predeclaration_path) if predeclaration_exists else None,
            "timestamp": PREDECLARATION_TIMESTAMP,
            "sha256": PREDECLARATION_SHA256,
            "sha256Observed": predeclaration_hash,
            "sha256Matches": predeclaration_hash == PREDECLARATION_SHA256,
        },
        "configuration": {
            "modelVersion": model.VERSION,
            "snapshotModelVersion": config.get("modelVersion"),
            "scoringVersion": scoring_version,
            "snapshotScoringVersion": config.get("scoringVersion"),
            "scoringVersionMatchesSnapshot": scoring_version == config.get("scoringVersion"),
            "scoringWeights": weights,
            "scoringWeightsSha256": config.get("scoringWeightsSha256")
            or replay_origin._scope_digest(weights),
            "scoringSource": config.get("scoringSource"),
            "scoringStrictPointInTime": bool(
                config.get("strictPointInTime")),
            "scoringConfigurationSource": config.get("configurationSource"),
            "scoringScopeContractVersion": config.get(
                "scopeContractVersion",
                getattr(replay_origin, "SNAPSHOT_SCOPE_CONTRACT_VERSION",
                        "c24-league-season-scope-1")),
            "leagueId": league,
            "season": season,
            "requestedLeague": config.get("requestedLeague"),
            "requestedSeason": config.get("requestedSeason"),
            "requestedRoster": config.get("requestedRoster"),
            "snapshotSeason": config.get("snapshotSeason"),
            "seasonBasis": config.get("seasonBasis"),
            "seasonProvisional": bool(config.get("seasonProvisional")),
            "snapshotDigest": config.get("snapshotDigest"),
            "snapshotRevision": config.get("snapshotRevision"),
            "configurationSource": ("explicit_argument" if explicit_config
                                    else "saved_snapshot_scoped"),
            "scoringConfigurationClass": (
                config.get("configurationClass")
                or ("explicit_fixed_scoring_config" if explicit_config
                    else "saved_snapshot_scoped")),
            "rosterId": config.get("rosterId"),
            "snapshotIssuedAt": config.get("issuedAt"),
            "dataThrough": config.get("dataThrough"),
            "forecastDraws": FORECAST_DRAWS,
            "scenarioDraws": SCENARIO_DRAWS,
            "intervalDraws": INTERVAL_DRAWS,
            "weeklyPathDraws": WEEKLY_PATH_DRAWS,
            "weeklyPathModel": "independent",
            "weeklyPathModelVersion": weekly.INDEPENDENT_PATH_VERSION,
            "weeklyProbabilityMethod": weekly.INDEPENDENT_PROBABILITY_METHOD,
            "weeklyBestQuantileConventions": {
                "singleGame": weekly.INDEPENDENT_SINGLE_GAME_QUANTILE_CONVENTION,
                "multiGame": weekly.INDEPENDENT_MULTI_GAME_QUANTILE_CONVENTION,
            },
            "bootstrapResamples": BOOTSTRAP_RESAMPLES,
            "bootstrapSeed": BOOTSTRAP_SEED,
            "minimumPriorPlayedAppearances": MIN_PRIOR_PLAYED_APPEARANCES,
            "maxCasesPerDate": max_per_date,
            "maxCasesPerWeek": max_cases_per_week,
            "thresholds": threshold_meta,
            "thresholdsList": thresholds,
            "labelContractVersion": replay_targets.REPLAY_TARGET_CONTRACT_VERSION,
            "gradeCutoff": cutoff_info.get("value"),
            "gradeCutoffBoundary": cutoff_info.get("boundary"),
            "gradeCutoffSemantics": cutoff_info.get("semantics"),
            "gradeCutoffAuthoritative": bool(cutoff_info.get("authoritativeCutoff")),
            "gradeCutoffSource": cutoff_info.get("source"),
            "diagnosticOnlyRun": bool(diagnostic_only),
        },
        "targetLabels": {
            "contractVersion": replay_targets.REPLAY_TARGET_CONTRACT_VERSION,
            "gradeCutoff": cutoff_info.get("value"),
            "gradeCutoffSource": cutoff_info.get("source"),
            "labelSource": "a13a_appearance_revision_store_as_of_grade_cutoff",
            "completionSource": "c09_completion_check_at_or_b2_final_completion_at",
            "authorityRule": (
                "Only labelStatus=authoritative outcomes in origin-known, "
                "verified schedule/roster opportunities count toward gates; "
                "provisional/legacy/pending/DNP/unavailable remain labelled "
                "diagnostics."),
        },
        "database": {
            "path": _sqlite_database_path(db),
            "maxAppearanceDate": holdout_evidence.get("maxStoredAppearanceDate"),
        },
        "schedule": {
            "available": bool(schedule.get("available")),
            "grouping": (schedule.get("resolution") or {}).get("grouping")
            or schedule.get("grouping"),
            "resolution": schedule.get("resolution"),
            "knownFrom": schedule.get("knownFrom"),
            "weekStarts": {str(k): str(v) for k, v in (schedule.get("weekStarts") or {}).items()},
            "reason": schedule.get("reason"),
        },
        "provenance": {
            "origins": _provenance_from_origins(origin_cache),
            "sources": {
                "historicalReplay": "internal_rolling_replay",
                "prospectiveDecisions": "saved_forecast_revision_if_present",
                "statusConditioning": "unavailable_historical",
                "scheduleGrouping": (schedule.get("resolution") or {}).get("grouping")
                or schedule.get("grouping"),
                "scheduleGroupingProvisional": not bool(
                    (schedule.get("resolution") or {}).get("boundaryRevisionId")
                    or (schedule.get("resolution") or {}).get("scheduleRevisionId")),
            },
            "limitations": [
                "Historical replay has no archived pre-tip status-zero conditioning; Doubtful/Out zero handling remains in the production forecast path.",
                "Closing model/features are fitted and used when strictly-earlier reconciled closing history exists; otherwise the reason is reported.",
                "Calibration artifacts are fitted strictly before each origin (through D-1 day) or an explicit uncalibrated fallback is recorded.",
                "Saved schedule grouping is provisional when no task-5 schedule/boundary revision is stored; weekly replay uses it without an independent partition.",
                "Pre-task-2 lock_in defaults still treat date mismatch as pending and do not reject same-date cross-week moves; the replay decision hook implements corrected semantics for handoff.",
                "Mocked/synthetic audit tests exercise implementation only and are never counted as prospective real evidence.",
                "Prospective decision sample sufficiency counts only distinct independently verified contemporaneous real decisions with authoritative graded outcomes; retrospective, self-reported/assertion-only, fixture/synthetic and legacy rows are reported separately and excluded from gates.",
                "Historical game/weekly replay opportunities are forecast from origin-known schedule/roster evidence before outcome attachment; completed cases form a conditional retrospective actual-played subset censored by appearances and cannot count toward genuine prospective Lock-In gates or future decision coverage. Use C04 paired saved events for prospective validation.",
                "Target outcomes use the shared verified replay target-label adapter at the declared exact grading cutoff; provisional, legacy-blank, pending, DNP, unavailable and fixture-marked outcomes remain labelled diagnostics and are excluded from authoritative gate cohorts/metrics.",
            ],
        },
        "holdoutEvidence": holdout_evidence,
        "blocks": block_results,
        "caseManifest": case_manifest,
        "prospective": prospective,
        "gate": gate,
        "rawCaseDetailsIncluded": False,
        "rawDrawsIncluded": False,
        "matchedCaseIdsIncluded": True,
    }
    return report


def _report_has_numpy(value):
    if isinstance(value, dict):
        return any(_report_has_numpy(item) for item in value.values())
    if isinstance(value, (list, tuple)):
        return any(_report_has_numpy(item) for item in value)
    return isinstance(value, (np.generic, np.ndarray))


def _sqlite_database_path(db):
    try:
        for _seq, name, filename in db.execute("PRAGMA database_list"):
            if name == "main":
                return str(filename or "")
    except sqlite3.Error:
        pass
    return str(getattr(db, "path", "") or "")


def _jsonable(value):
    if isinstance(value, dict):
        return {str(key): _jsonable(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(item) for item in value]
    if isinstance(value, np.ndarray):
        return [_jsonable(item) for item in value.tolist()]
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, (datetime, date)):
        return value.isoformat()
    if isinstance(value, Path):
        return str(value)
    return value


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--db", type=Path, required=True)
    parser.add_argument("--blocks", nargs="+", default=["retrospective_audit"],
                        choices=["retrospective_audit", "retrospective_not_untouched",
                                 "development", "primary_untouched_holdout", "holdout"])
    parser.add_argument("--league", help="League ID for seed/decision resolution")
    parser.add_argument("--season", help="Scoped season label for snapshot resolution")
    parser.add_argument("--roster", help="Optional scoped roster id")
    parser.add_argument("--output", type=Path, help="Write JSON report to this path")
    parser.add_argument("--max-per-date", type=int, default=MAX_CASES_PER_DATE)
    parser.add_argument("--now", help="UTC timestamp for prospective finalization")
    parser.add_argument("--grade-cutoff",
                        help="Declared exact UTC grading cutoff for target labels")
    parser.add_argument("--diagnostic-only", action="store_true",
                        help="Label all generated events diagnostic/non-authoritative")
    args = parser.parse_args(argv)
    db = connect_readonly(args.db)
    try:
        report = run_replay(
            db, blocks=args.blocks, league=args.league,
            season=args.season, roster=args.roster,
            max_per_date=args.max_per_date, now=args.now,
            grade_cutoff=args.grade_cutoff,
            diagnostic_only=args.diagnostic_only)
    finally:
        db.close()
    payload = json.dumps(_jsonable(report), indent=2, sort_keys=False, allow_nan=False)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(payload + "\n")
    else:
        print(payload)


if __name__ == "__main__":
    main()
