"""Experimental short-game branch replay (conditional on playing).

Evaluation-only module. It never changes the default model or writes to the
database passed with ``--db``. Run on a temporary copy:

    python3 -m fantasy_projections.short_game --db "$scratch"/task-8-.../db.sqlite3

The predeclared screen, blocks, mixture, metrics and gate are defined below and
in ``implementation/task-8-predeclaration-20261219-113903.md``. The module
also streams the archived 2026-27 event file inside ``sources.archive_files``
temporary storage for the audit text checks; no raw archive rows are saved.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import re
import sqlite3
from collections import Counter, defaultdict
from datetime import date, timedelta
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq

from . import closing, replay_labels, replay_origin, service, sources
from .model import SIMULATION_SEED_VERSION, VERSION, make_profile, score, samples

FALLBACK_WEIGHTS = {"pts": 1.0, "reb": 1.0, "ast": 1.0, "stl": 2.0, "blk": 2.0,
                    "to": -1.0, "fg3m": 0.5}
MODEL_NAMES = ("current", "twoComponent", "twoComponentIncludeShort")

SHORT_GAME = {
    "version": "short-game-branch-1",
    "currentSeasonStart": "2026-10-20",
    "completedThrough": "2026-12-15",
    "confirmationBlock": {"start": "2026-10-20", "end": "2026-11-30"},
    "holdoutBlock": {"start": "2026-12-01", "end": "2026-12-15"},
    "drawsPerForecast": 96,
    "shortFractionOfMedian": 0.6,
    "minPriorSameTeamAppearances": 8,
    "minMedianMinutes": 24.0,
    "lookbackAppearances": 10,
    "shortBetaStrength": 6.0,
    "shortPoolShrink": 4.0,
    "minHoldoutEligibleCasesForGate": 200,
    "minHoldoutShortCasesForGate": 30,
    "primaryMetrics": ["fptsCrps", "meanStrictBeatBrier", "fptsP10Pinball",
                        "minutesP10Pinball"],
    "secondaryConstraint": "minutesMedianMae <= current + 0.05",
    "gateRule": (
        "Promote only if the holdout block has >=200 eligible screened cases and >=30 "
        "short cases and twoComponent strictly lowers fptsCrps, meanStrictBeatBrier, "
        "fptsP10Pinball and minutesP10Pinball versus current while minutesMedianMae "
        "is no worse than current + 0.05. Ties, insufficient sample or mixed results "
        "keep the default unchanged."
    ),
}


def _seed_for(text):
    return int(hashlib.sha256(text.encode()).hexdigest()[:16], 16)


def _date(value):
    return value if isinstance(value, date) else date.fromisoformat(str(value)[:10])


def _crps(draws, actual):
    x = np.sort(np.asarray(draws, dtype=float))
    n = len(x)
    if not n:
        return None
    return float(np.abs(x - actual).mean()
                 - np.dot(2 * np.arange(n) - n + 1, x) / (n * n))


def pinball(draws, actual, tau=0.10):
    """Quantile pinball loss at ``tau`` (standard asymmetric absolute loss)."""
    values = np.asarray(draws, dtype=float)
    if not len(values):
        return None
    q = float(np.quantile(values, tau))
    delta = float(actual) - q
    return float(max(tau * delta, (tau - 1.0) * delta))


def load_data(db, completed_through=None, *, origin=None, league=None,
              season=None, roster=None):
    """Load compact histories, origin-known scoring weights, and audit counts.

    Without an explicit origin this returns current appearance rows as a
    grading/outcome store with the predeclared fallback weights (a later saved
    snapshot is never trusted).  With an origin, appearance/team revisions and
    scoped league/season/roster scoring are resolved through
    ``replay_origin.EvidenceIndex``.
    """
    completed_through = completed_through or SHORT_GAME["completedThrough"]
    origin_dt = replay_origin.parse_timestamp(origin) if origin is not None else None
    if origin is not None:
        index = replay_origin.EvidenceIndex(db)
        evidence = index.evidence(
            origin, target_date=None, policy="strict",
            fallback_weights=FALLBACK_WEIGHTS,
            fallback_scoring_provenance="predeclared_default_fallback",
            model_version=VERSION,
            calibration_mode="artifact_then_uncalibrated",
            include_team=True, include_role_events=True, include_injuries=True,
            include_schedule=True, league=league, season=season, roster=roster)
        histories = {str(player): list(rows)
                     for player, rows in (evidence.get("histories") or {}).items()}
        weights = {str(key): float(value) for key, value in
                   (evidence.get("scoring") or FALLBACK_WEIGHTS).items()}
        scoring_meta = evidence.get("scoringProvenance") or {
            "source": "predeclared_default_fallback", "strictPointInTime": False}
        role_events = int(sum(len(v) for v in (evidence.get("roleEvents") or {}).values()))
        closing_present = sum(1 for rows in histories.values() for row in rows
                              if row.get("closing") is not None)
        closing_reconciled = sum(
            1 for rows in histories.values() for row in rows
            if isinstance(row.get("closing"), dict) and row["closing"].get("reconciled"))
        return histories, weights, {
            "closingFeaturesPresent": closing_present,
            "closingFeaturesReconciled": closing_reconciled,
            "storedRoleEvents": role_events,
            "dataThrough": completed_through,
            "scoringSource": (scoring_meta or {}).get("source"),
            "scoringProvenance": scoring_meta,
            "evidenceScope": evidence.get("evidenceScope"),
            "requestedLeague": league,
            "requestedSeason": season,
            "requestedRoster": roster,
            "knownFromFiltered": True,
            "origin": replay_origin.iso_timestamp(origin),
            "knownDateBound": evidence.get("knownDateBound"),
            "approximations": list(evidence.get("approximations") or []),
            "unavailable": list(evidence.get("unavailable") or []),
        }
    histories = defaultdict(list)
    closing_present = 0
    closing_reconciled = 0
    try:
        rows = db.execute(
            "SELECT game,player,date,body,known_from FROM appearances").fetchall()
    except Exception:
        rows = [(None, None, None, body, None)
                for (body,) in db.execute("SELECT body FROM appearances")]
    for game, player, date_text, body, known_from in rows:
        row = service.unpack(body)
        row["player"] = str(row.get("player", player))
        if known_from:
            row["known_from"] = str(known_from)
        histories[row["player"]].append(row)
        if row.get("closing") is not None:
            closing_present += 1
            if closing.is_usable_closing(row.get("closing")):
                closing_reconciled += 1
    for rows in histories.values():
        rows.sort(key=lambda r: (str(r["date"]), str(r["game"])))
    weights = dict(FALLBACK_WEIGHTS)
    scoring_meta = {"source": "predeclared_default_fallback",
                    "strictPointInTime": False}
    scoring = {str(key): float(value) for key, value in weights.items()}
    role_events = 0
    try:
        role_events = int(db.execute("SELECT COUNT(*) FROM role_events").fetchone()[0])
    except sqlite3.Error:
        role_events = 0
    return dict(histories), scoring, {
        "closingFeaturesPresent": closing_present,
        "closingFeaturesReconciled": closing_reconciled,
        "storedRoleEvents": role_events,
        "dataThrough": completed_through,
        "scoringSource": (scoring_meta or {}).get("source"),
        "knownFromFiltered": False,
        "outcomesStore": "current_appearances_grading_only",
    }


def _played_sorted(rows, through=None):
    out = [r for r in rows if float(r.get("min", 0) or 0) > 0]
    if through is not None:
        out = [r for r in out if str(r["date"]) <= str(through)]
    return sorted(out, key=lambda r: (str(r["date"]), str(r["game"])))


def screen_appearance(row, prior_same_team_rows, *,
                      min_prior=None, min_median=None,
                      fraction=None, lookback=None):
    """Predeclared short-game screen conditional on the target appearing."""
    min_prior = int(SHORT_GAME["minPriorSameTeamAppearances"] if min_prior is None else min_prior)
    min_median = float(SHORT_GAME["minMedianMinutes"] if min_median is None else min_median)
    fraction = float(SHORT_GAME["shortFractionOfMedian"] if fraction is None else fraction)
    lookback = int(SHORT_GAME["lookbackAppearances"] if lookback is None else lookback)
    prior = sorted(prior_same_team_rows,
                   key=lambda r: (str(r["date"]), str(r["game"])))
    if len(prior) < min_prior:
        return {"eligible": False, "short": False, "reason": "TOO_FEW_PRIOR_SAME_TEAM_APPEARANCES",
                "priorAppearances": len(prior), "medianMinutes": None, "thresholdMinutes": None}
    recent = prior[-lookback:]
    median_minutes = float(np.median([float(r.get("min", 0) or 0) for r in recent]))
    eligible = bool(median_minutes >= min_median)
    threshold = fraction * median_minutes
    short = bool(eligible and float(row.get("min", 0) or 0) <= threshold)
    return {
        "eligible": eligible,
        "short": short,
        "reason": ("SHORT" if short else "ELIGIBLE_ORDINARY" if eligible
                   else "MEDIAN_MINUTES_BELOW"),
        "priorAppearances": len(prior),
        "medianMinutes": round(median_minutes, 4),
        "thresholdMinutes": round(threshold, 4),
    }


def _prior_same_team(played_rows, target, team=None):
    target_team = str(team if team is not None else target.get("team"))
    target_key = (str(target["date"]), str(target["game"]))
    target_day = _date(target["date"])
    return [r for r in played_rows
            if str(r.get("team")) == target_team
            and (str(r["date"]), str(r["game"])) < target_key
            and _date(r["date"]) < target_day]


def classify_prior_short_rows(rows_before, team):
    """Classify prior same-team appearances that themselves met the screen."""
    played = _played_sorted(rows_before)
    same_team = sorted((r for r in played if str(r.get("team")) == team),
                       key=lambda r: (str(r["date"]), str(r["game"])))
    classified = []
    short_keys = set()
    for index, row in enumerate(same_team):
        prior = same_team[:index]
        result = screen_appearance(row, prior)
        record = {"row": row, "key": (str(row["date"]), str(row["game"])), **result}
        classified.append(record)
        if result["short"]:
            short_keys.add(record["key"])
    return classified, short_keys


def fit_pooled_short(histories, cutoff, *, scoring=None, label_filter=False,
                     grading_cutoff=None, require_recorded_availability=False,
                     source_mode="histories_row"):
    """Fit pooled short rate and short donor pool strictly before cutoff.

    Rows whose ``known_from`` is later than the cutoff's chronological origin
    are excluded; legacy rows without ``known_from`` are governed by the
    exclusive date cutoff (labelled approximation).  With ``label_filter``
    only verified played labels with observed availability (when strict) enter
    the pooled estimate; provisional scoring is reported separately.
    """
    cutoff_day = _date(cutoff)
    cutoff_origin = replay_origin.origin_for_day(cutoff_day)
    origin_dt = replay_origin.parse_timestamp(cutoff_origin)
    adapter = None
    filter_labels = []
    filter_kept = 0
    if label_filter:
        adapter = replay_labels.ReplayLabelAdapter(
            None, grading_cutoff=grading_cutoff or cutoff_origin,
            source_mode=source_mode, default_scoring=scoring)
    eligible_rows = []
    short_rows = []
    for pid in sorted(histories):
        cleaned = []
        for row in histories[pid]:
            known_value = (row.get("_known_from") or row.get("known_from")
                           or row.get("knownFrom"))
            known = replay_origin._optional_timestamp(known_value)
            if known is not None and known > origin_dt:
                continue
            if adapter is not None:
                label = adapter.label_for_row(
                    row, game_id=row.get("game"), player_id=str(pid),
                    target_date=str(row.get("date", ""))[:10],
                    scoring_weights=scoring, source_mode=source_mode,
                    require_recorded_availability=require_recorded_availability)
                filter_labels.append(label)
                if not label.get("playedVerified"):
                    continue
                if (require_recorded_availability
                        and label.get("availabilityQuality") == "legacy_blank"):
                    continue
                if label.get("labelStatus") == replay_labels.LABEL_UNAVAILABLE:
                    continue
                filter_kept += 1
            cleaned.append(row)
        played = _played_sorted(cleaned)
        same_team = []
        for row in played:
            day = _date(row["date"])
            if day >= cutoff_day:
                break
            team = str(row.get("team"))
            prior = [r for r in same_team
                     if str(r.get("team")) == team
                     and (str(r["date"]), str(r["game"]))
                     < (str(row["date"]), str(row["game"]))
                     and _date(r["date"]) < day]
            result = screen_appearance(row, prior)
            same_team.append(row)
            if result["eligible"]:
                eligible_rows.append((pid, row, result))
                if result["short"]:
                    short_rows.append((pid, row))
    pooled_rate = (len(short_rows) / len(eligible_rows)) if eligible_rows else 0.0
    # Recency weights anchored at the pre-period cutoff, never at a target game.
    pool_complete = []
    pool_weights = []
    for pid, row in short_rows:
        if row.get("quarter") and len(row["quarter"]) >= 5:
            pool_complete.append(row)
            age = max(0, (cutoff_day - _date(row["date"])).days)
            pool_weights.append(2.0 ** (-age / 45.0))
    weights = np.asarray(pool_weights, dtype=float)
    if weights.sum() > 0:
        weights = weights / weights.sum()
    result = {
        "through": cutoff_day.isoformat(),
        "eligibleAppearances": len(eligible_rows),
        "shortAppearances": len(short_rows),
        "pooledShortRate": pooled_rate,
        "shortPoolRows": pool_complete,
        "shortPoolWeights": weights,
        "shortPoolPlayers": len({pid for pid, _ in short_rows}),
        "eligiblePlayers": len({pid for pid, _, _ in eligible_rows}),
    }
    if adapter is not None:
        counts = replay_labels.label_counts(filter_labels)
        counts["keptRows"] = filter_kept
        counts["inputRows"] = len(filter_labels)
        result["labelFilter"] = {
            "contractVersion": replay_labels.CONTRACT_VERSION,
            "requireRecordedAvailability": bool(require_recorded_availability),
            "sourceMode": source_mode,
            "labelCounts": counts,
            "selectionCondition": "verified played outcome labels strictly "
                                  "before block start; conditional on actual appearances",
        }
    return result


def short_probability(prior_short_count, prior_eligible_count, pooled_rate,
                      strength=None):
    """Beta-binomial posterior means over prior eligible screened games."""
    strength = float(SHORT_GAME["shortBetaStrength"] if strength is None else strength)
    rate = min(max(float(pooled_rate), 1e-6), 1.0 - 1e-6)
    alpha = strength * rate + max(0, int(prior_short_count))
    beta = strength * (1.0 - rate) + max(0, int(prior_eligible_count) - int(prior_short_count))
    return float(alpha / (alpha + beta))


def build_short_component_profile(base_profile, personal_short_rows, pooled,
                                  target_day, team):
    """Short-branch profile keeping base shot rates/conversion.

    Donor rotation shapes combine the player's prior short rows with the
    pre-period pooled short pool using ``SHORT_POOL_SHRINK`` pseudo-games.
    """
    if base_profile is None:
        return None
    shrink = float(SHORT_GAME["shortPoolShrink"])
    personal_complete = [r for r in personal_short_rows
                         if r.get("quarter") and len(r["quarter"]) >= 5]
    personal_complete.sort(key=lambda r: (str(r["date"]), str(r["game"])))
    pool_rows = list(pooled.get("shortPoolRows") or [])
    raw_pool_weights = pooled.get("shortPoolWeights")
    pool_weights = np.asarray([] if raw_pool_weights is None else raw_pool_weights,
                              dtype=float)
    rows = []
    weights = []
    if personal_complete:
        personal_weights = np.asarray([
            2.0 ** (-max(0, (_date(target_day) - _date(r["date"])).days) / 45.0)
            for r in personal_complete
        ], dtype=float)
        personal_weights = personal_weights / personal_weights.sum()
        mass_personal = len(personal_complete) / (len(personal_complete) + shrink)
        rows.extend(personal_complete)
        weights.extend((mass_personal * personal_weights).tolist())
    if pool_rows and pool_weights.sum() > 0:
        pool_weights = pool_weights / pool_weights.sum()
        remaining = (shrink / (len(personal_complete) + shrink)
                     if personal_complete else 1.0)
        rows.extend(pool_rows)
        weights.extend((remaining * pool_weights).tolist())
    if not rows:
        return None
    weights = np.asarray(weights, dtype=float)
    weights = weights / weights.sum()
    profile = dict(base_profile)
    profile.update({
        "rows": rows,
        "weights": weights,
        "quarterRows": rows,
        "quarterWeights": weights,
        "quarterGames": len(rows),
        "quarterMinutes": round(sum(
            r["quarter"][3].get("seconds", 0) / 60.0 for r in rows), 1),
        "usual": float(np.median([float(r.get("min", 0) or 0) for r in rows])),
        "recentStarts": None,
        "roleGames": 0,
        "shortComponentMetadata": {
            "personalShortRows": len(personal_complete),
            "pooledShortRows": len(pool_rows),
            "shrinkPseudoGames": shrink,
        },
    })
    # ``samples`` uses profile["rows"] only for empirical mode; raw quarter
    # scoring uses structured_lines with copied base rates/conversion.
    return profile


def _draw_profile_lines(profile, seed, draws):
    return samples(profile, seed, draws, mode="quarter", matchup=None,
                   historical_weight=0, count_stats=())


def _mix_lines(short_mask, ordinary_lines, short_lines):
    out = []
    oi = 0
    si = 0
    for use_short in short_mask:
        if use_short:
            out.append(short_lines[si])
            si += 1
        else:
            out.append(ordinary_lines[oi])
            oi += 1
    return out


def mixture_lines(*, seed, draws, p_short, ordinary_profile, short_profile):
    """Draw conditional-on-playing mixture lines with fixed random streams."""
    if ordinary_profile is None and short_profile is None:
        return None
    if short_profile is None or p_short <= 0:
        return _draw_profile_lines(ordinary_profile, seed, draws)
    if ordinary_profile is None or p_short >= 1:
        return _draw_profile_lines(short_profile, _seed_for(f"{seed}:short"), draws)
    rng = np.random.default_rng(_seed_for(f"{seed}:mixture-mask"))
    mask = rng.random(draws) < float(p_short)
    k_short = int(mask.sum())
    k_ordinary = draws - k_short
    ordinary_lines = (_draw_profile_lines(ordinary_profile, seed, k_ordinary)
                      if k_ordinary else [])
    short_lines = (_draw_profile_lines(short_profile, _seed_for(f"{seed}:short"), k_short)
                   if k_short else [])
    return _mix_lines(mask, ordinary_lines, short_lines)


def apply_minutes_cap_to_lines(lines, cap_minutes):
    """Apply a documented effective minutes cap to already sampled lines.

    Real saved data has zero cap rows; this helper supports the documented-cap
    input and is unit-tested with synthetic caps. Lines at or below the cap
    are unchanged. Above-cap lines keep their minute shares within each stat
    category and are recomputed with the canonical scoring fields.
    """
    if cap_minutes is None:
        return [dict(line) for line in lines]
    cap = max(0.0, float(cap_minutes))
    capped = []
    for line in lines:
        old_min = float(line.get("min", 0) or 0)
        if old_min <= cap or old_min <= 0:
            capped.append(dict(line))
            continue
        ratio = cap / old_min
        result = dict(line)
        result["min"] = round(cap, 2)
        for key in ("oreb", "dreb", "ast", "stl", "blk", "tov", "pf", "tf", "ff"):
            result[key] = max(0, int(round(float(line.get(key, 0) or 0) * ratio)))
        old_fga = int(line.get("fga", 0) or 0)
        old_fg3a = int(line.get("fg3a", 0) or 0)
        old_fta = int(line.get("fta", 0) or 0)
        new_fga = max(0, int(round(old_fga * ratio)))
        new_fg3a = min(new_fga, max(0, int(round(old_fg3a * ratio))))
        new_fta = max(0, int(round(old_fta * ratio)))
        fg_pct = (float(line.get("fgm", 0) or 0) / old_fga) if old_fga > 0 else 0.0
        fg3_pct = (float(line.get("fg3m", 0) or 0) / old_fg3a) if old_fg3a > 0 else 0.0
        ft_pct = (float(line.get("ftm", 0) or 0) / old_fta) if old_fta > 0 else 0.0
        new_fgm = min(new_fga, max(0, int(round(new_fga * fg_pct))))
        new_fg3m = min(new_fga, new_fgm, new_fg3a, max(0, int(round(new_fg3a * fg3_pct))))
        new_ftm = min(new_fta, max(0, int(round(new_fta * ft_pct))))
        result.update({
            "fga": new_fga, "fg3a": new_fg3a, "fta": new_fta,
            "fgm": new_fgm, "fg3m": new_fg3m, "ftm": new_ftm,
            "pts": 2 * (new_fgm - new_fg3m) + 3 * new_fg3m + new_ftm,
        })
        capped.append(result)
    return capped


def _beat_metrics(fpts, actual_fpts, thresholds, reference):
    fpts = np.asarray(fpts, dtype=float)
    beat = {float(th): float((float((fpts > th).mean()) - float(actual_fpts > th)) ** 2)
            for th in thresholds}
    return {
        "meanStrictBeatBrier": float(np.mean(list(beat.values()))),
        "referenceStrictBeatBrier": beat[float(reference)],
        "beatBrier": beat,
        "predictedReferenceBeatProbability": float((fpts > reference).mean()),
        "actualReferenceBeat": float(actual_fpts > reference),
    }


def line_case_metrics(lines, actual_row, scoring, thresholds, reference, *,
                      actual_label=None, diagnostic_only=False):
    """Score line draws against a canonical target label.

    Authoritative FPTS metrics require an authoritative label; minutes metrics
    remain available when independently verified minutes exist even if the
    fantasy score is provisional/pending.  ``diagnostic_only=True`` computes a
    clearly non-authoritative FPTS diagnostic summary for provisional/legacy
    labels and must never be used for release metrics.
    """
    minutes = np.asarray([float(line.get("min", 0) or 0) for line in lines], dtype=float)
    fpts = np.asarray([score(line, scoring) for line in lines], dtype=float)
    label = actual_label
    if label is None:
        adapter = replay_labels.ReplayLabelAdapter(
            None, source_mode="row_evidence", default_scoring=scoring)
        label = adapter.label_for_row(
            actual_row, scoring_weights=scoring, source_mode="row_evidence",
            require_recorded_availability=False)
    actual_minutes = replay_labels.verified_minutes(label)
    if diagnostic_only:
        actual_fpts = replay_labels.diagnostic_fpts(label)
    else:
        actual_fpts = replay_labels.authoritative_fpts(label)
    q_min = np.quantile(minutes, [.10, .25, .50, .75, .90])
    q = np.quantile(fpts, [.10, .25, .50, .75, .90])
    result = {
        "minutesMedianMae": None,
        "minutesMedianBias": None,
        "minutesP10Pinball": None,
        "minutesP10Coverage": None,
        "fptsCrps": None,
        "fptsMedianMae": None,
        "fptsP10Pinball": None,
        "fptsP10Coverage": None,
        "coverage50": None,
        "coverage80": None,
        "width80": None,
        "meanStrictBeatBrier": None,
        "referenceStrictBeatBrier": None,
        "beatBrier": {},
        "predictedReferenceBeatProbability": None,
        "actualReferenceBeat": None,
        "authoritative": bool(
            not diagnostic_only
            and replay_labels.is_authoritative_label(label)),
        "diagnosticOnly": bool(diagnostic_only),
        "labelStatus": label.get("labelStatus"),
        "missingReasons": replay_labels.missing_label_reasons(label),
    }
    if actual_minutes is not None and math.isfinite(float(actual_minutes)):
        result.update({
            "minutesMedianMae": float(abs(float(q_min[2]) - actual_minutes)),
            "minutesMedianBias": float(float(q_min[2]) - actual_minutes),
            "minutesP10Pinball": pinball(minutes, actual_minutes, .10),
            "minutesP10Coverage": float(actual_minutes <= q_min[0]),
        })
    if actual_fpts is not None and math.isfinite(float(actual_fpts)):
        result.update({
            "fptsCrps": _crps(fpts, actual_fpts),
            "fptsMedianMae": float(abs(float(q[2]) - actual_fpts)),
            "fptsP10Pinball": pinball(fpts, actual_fpts, .10),
            "fptsP10Coverage": float(actual_fpts <= q[0]),
            "coverage50": float(q[1] <= actual_fpts <= q[3]),
            "coverage80": float(q[0] <= actual_fpts <= q[4]),
            "width80": float(q[4] - q[0]),
            **_beat_metrics(fpts, actual_fpts, thresholds, reference),
        })
    return result


METRIC_FIELDS = (
    "minutesMedianMae", "minutesMedianBias", "minutesP10Pinball",
    "minutesP10Coverage", "fptsCrps", "fptsMedianMae", "fptsP10Pinball",
    "fptsP10Coverage", "coverage50", "coverage80", "width80",
    "meanStrictBeatBrier", "referenceStrictBeatBrier",
)


def _aggregate(metric_rows):
    if not metric_rows:
        return {"n": 0, "nCases": 0, "nMinutes": 0, "fieldCounts": {}}
    field_counts = {}
    result = {"n": 0, "nCases": len(metric_rows), "nMinutes": 0,
              "fieldCounts": field_counts}
    for field in METRIC_FIELDS:
        values = [float(r[field]) for r in metric_rows
                  if r.get(field) is not None
                  and math.isfinite(float(r[field]))]
        field_counts[field] = len(values)
        result[field] = round(float(np.mean(values)), 5) if values else None
    result["n"] = field_counts.get("fptsCrps", 0)
    result["nMinutes"] = field_counts.get("minutesMedianMae", 0)
    beat_rows = [r for r in metric_rows
                 if r.get("predictedReferenceBeatProbability") is not None
                 and r.get("actualReferenceBeat") is not None]
    result["referenceBeatCalibration"] = {
        "meanPredictedBeatRate": (
            round(float(np.mean(
                [r["predictedReferenceBeatProbability"] for r in beat_rows])), 5)
            if beat_rows else None),
        "actualBeatRate": (
            round(float(np.mean([r["actualReferenceBeat"] for r in beat_rows])), 5)
            if beat_rows else None),
        "n": len(beat_rows),
    }
    return result


def _paired(rows, left, right):
    subset = [r for r in rows if r.get(left) and r.get(right)]
    if not subset:
        return {"n": 0, "nCases": 0, "nMinutes": 0, "fieldCounts": {}}
    field_counts = {}
    out = {"n": 0, "nCases": len(subset), "nMinutes": 0,
           "fieldCounts": field_counts}
    for field in METRIC_FIELDS:
        values = [float(r[right][field] - r[left][field]) for r in subset
                  if r[right].get(field) is not None
                  and r[left].get(field) is not None
                  and math.isfinite(float(r[right][field]))
                  and math.isfinite(float(r[left][field]))]
        field_counts[field] = len(values)
        out[field] = round(float(np.mean(values)), 5) if values else None
    out["n"] = field_counts.get("fptsCrps", 0)
    out["nMinutes"] = field_counts.get("minutesMedianMae", 0)
    return out


def frozen_thresholds(histories, scoring, start, reference=22.0,
                      quantiles_tuple=(.50, .75, .85, .90), *,
                      grading_cutoff=None, require_recorded_availability=False):
    """Build the frozen FPTS threshold grid from authoritative earlier labels.

    Provisional/pending/DNP/legacy/unavailable and after-cutoff rows never
    contribute values; their counts are reported in the metadata.
    """
    start_text = str(_date(start))
    cutoff_meta = replay_labels.normalize_grading_cutoff(
        grading_cutoff, source_mode="histories_row")
    adapter = replay_labels.ReplayLabelAdapter(
        None, grading_cutoff=cutoff_meta, source_mode="histories_row")
    values = []
    labels = []
    for rows in histories.values():
        for row in rows:
            day = str(row.get("date", ""))[:10]
            if not day or day >= start_text:
                continue
            label = adapter.label_for_row(
                row, game_id=row.get("game"), player_id=row.get("player"),
                target_date=day, scoring_weights=scoring,
                source_mode="histories_row",
                require_recorded_availability=require_recorded_availability)
            labels.append(label)
            if replay_labels.is_authoritative_label(label):
                value = replay_labels.authoritative_fpts(label)
                if value is not None:
                    values.append(value)
    grid = []
    if values:
        for q in quantiles_tuple:
            value = round(float(np.quantile(values, q)), 2)
            if not grid or value != grid[-1]:
                grid.append(value)
    thresholds = list(dict.fromkeys([*grid, float(reference)]))
    counts = replay_labels.label_counts(labels)
    return thresholds, {
        "grid": grid, "reference": float(reference),
        "trainingGames": len(values),
        "source": "authoritative verified played-game FPTS strictly before "
                  "block start; quantiles .50/.75/.85/.90 plus reference 22.0",
        "labelContractVersion": replay_labels.CONTRACT_VERSION,
        "gradingCutoff": cutoff_meta,
        "requireRecordedAvailability": bool(require_recorded_availability),
        "labelCounts": counts,
        "excludedProvisional": counts.get("provisional", 0),
        "excludedLegacyDiagnostic": counts.get("legacyDiagnostic", 0),
        "excludedPending": counts.get("pending", 0),
        "excludedDnp": counts.get("excludedNonappearance", 0),
        "excludedUnavailable": counts.get("unavailable", 0),
    }


def _select_cases(histories, start, end, completed_through=None,
                  evidence_for=None, identity_exclusions=None):
    """Select screened target cases, resolving pre-target rows at each origin.

    ``histories`` is the target outcome store used to enumerate played
    targets (the target's own minutes/label are grading outcomes).  When
    ``evidence_for`` is supplied, prior same-team rows, prior short
    classification and target team identity come from the origin-known
    evidence snapshot rather than the current appearances table.
    """
    start = str(start)
    end = str(end)
    completed_through = str(completed_through or SHORT_GAME["completedThrough"])
    cases = []
    for pid in sorted(histories):
        rows = histories[pid]
        played = _played_sorted(rows, through=completed_through)
        for target in played:
            day = str(target["date"])
            if not (start <= day <= end):
                continue
            team = str(target.get("team") or "")
            case_rows = rows
            case_played = played
            if evidence_for is not None:
                evidence = evidence_for(day)
                identity = replay_origin.resolve_origin_identity(
                    evidence, player_id=str(pid),
                    game_id=str(target.get("game")),
                    target_date=str(target.get("date"))[:10])
                if identity.get("team") is None:
                    if identity_exclusions is not None:
                        reasons = list(identity.get("reasons") or [])
                        if "ORIGIN_ROSTER_AMBIGUOUS" in reasons:
                            identity_exclusions["ORIGIN_ROSTER_AMBIGUOUS"] += 1
                        identity_exclusions["TEAM_UNAVAILABLE"] += 1
                        identity_exclusions["MISSING_ORIGIN_IDENTITY"] += 1
                    continue
                team = str(identity.get("team"))
                case_rows = list(
                    (evidence.get("histories") or {}).get(str(pid), []))
                case_played = _played_sorted(case_rows)
            prior_same = _prior_same_team(case_played, target, team)
            screen = screen_appearance(target, prior_same)
            if not screen["eligible"]:
                continue
            rows_before = [r for r in case_rows
                           if (str(r["date"]), str(r["game"]))
                           < (str(target["date"]), str(target["game"]))
                           and _date(r["date"]) < _date(target["date"])]
            classified, short_keys = classify_prior_short_rows(rows_before, team)
            prior_eligible = sum(1 for item in classified if item["eligible"])
            prior_short = sum(1 for item in classified if item["short"])
            cases.append({
                "pid": pid, "target": target, "team": team,
                "rowsBefore": rows_before,
                "priorSameTeam": prior_same,
                "priorEligible": prior_eligible,
                "priorShort": prior_short,
                "shortKeys": short_keys,
                "classified": classified,
                "screen": screen,
                "actualShort": bool(screen["short"]),
            })
    cases.sort(key=lambda c: (str(c["target"]["date"]), str(c["target"]["game"]), c["pid"]))
    return cases


def _workbook_median(profile):
    if not profile or not profile.get("rows"):
        return None
    return float(np.median([float(r.get("min", 0) or 0) for r in profile["rows"]]))


def _earlier_cutoff(left, right):
    try:
        left_dt = replay_origin.parse_timestamp(left)
        right_dt = replay_origin.parse_timestamp(right)
        return left if left_dt <= right_dt else right
    except Exception:
        return left


def _label_status_counts(rows):
    values = defaultdict(int)
    for row in rows:
        values[str(row.get("labelStatus") or "unknown")] += 1
    return dict(sorted(values.items()))


def replay_block(histories, scoring, pooled, start, end, *,
                 draws=None, reference=22.0, caps=None, max_cases=0,
                 evidence_for=None, db=None, label_adapter=None,
                 grading_cutoff=None, source_mode=None,
                 target_histories=None, labels_by_key=None,
                 label_resolution=None):
    draws = int(draws or SHORT_GAME["drawsPerForecast"])
    start_day = _date(start)
    start_text = start_day.isoformat()
    is_db = bool(db is not None or source_mode == "database")
    mode = source_mode or ("database" if is_db else "in_memory_explicit_rows")
    cutoff_meta = replay_labels.normalize_grading_cutoff(
        grading_cutoff, source_mode=mode)
    adapter = label_adapter or replay_labels.ReplayLabelAdapter(
        db if is_db else None, grading_cutoff=cutoff_meta, source_mode=mode,
        default_scoring=scoring)
    start_origin = replay_origin.origin_for_day(start_day)
    start_evidence = evidence_for(start_text) if evidence_for else None
    threshold_histories = (start_evidence.get("histories")
                           if start_evidence else histories)
    threshold_scoring = ({str(k): float(v) for k, v in
                          (start_evidence.get("scoring") or {}).items()}
                         if start_evidence else scoring) or scoring
    strict_thresholds = bool(mode == "database" and evidence_for is not None)
    training_cutoff = (_earlier_cutoff(start_origin, cutoff_meta["value"])
                       if strict_thresholds else grading_cutoff)
    thresholds, threshold_meta = frozen_thresholds(
        threshold_histories, threshold_scoring, start, reference,
        grading_cutoff=training_cutoff,
        require_recorded_availability=strict_thresholds)
    if target_histories is None or labels_by_key is None:
        if (mode == "database" and db is not None and evidence_for is not None):
            resolution = replay_labels.resolve_target_labels(
                db, start=start_text, end=str(_date(end)),
                evidence_for=evidence_for, adapter=adapter,
                require_recorded_availability=True)
            target_histories = resolution["byPlayer"]
            labels_by_key = resolution["labelsByKey"]
            label_resolution = resolution
            outcome_label_counts = resolution["counts"]
        else:
            target_histories = defaultdict(list)
            labels_by_key = {}
            target_labels = []
            outcome_exclusions = defaultdict(int)
            for pid, raw_rows in histories.items():
                for row in raw_rows:
                    day = str(row.get("date", ""))[:10]
                    if not day or not (start_text <= day <= str(_date(end))):
                        continue
                    row_scoring = scoring
                    if evidence_for is not None:
                        ev = evidence_for(day) or {}
                        row_scoring = {str(k): float(v) for k, v in
                                       (ev.get("scoring") or scoring).items()}
                    label = adapter.label_for_row(
                        row, game_id=row.get("game"), player_id=str(pid),
                        target_date=day, scoring_weights=row_scoring,
                        source_mode=mode,
                        require_recorded_availability=False)
                    key = (day, str(row.get("game")), str(pid))
                    label["caseId"] = replay_origin.case_id(
                        replay_origin.origin_for_day(day), day, str(pid),
                        str(row.get("game")))
                    labels_by_key[key] = label
                    target_labels.append(label)
                    if label.get("playedVerified"):
                        target_histories[str(pid)].append({
                            "date": day, "game": str(row.get("game")),
                            "player": str(pid),
                            "min": label.get("verifiedMinutes")})
                    else:
                        reason = label.get("labelEligibility") or label.get("labelStatus")
                        outcome_exclusions[str(reason)] += 1
            for values in target_histories.values():
                values.sort(key=lambda r: (str(r["date"]), str(r["game"])))
            outcome_label_counts = replay_labels.label_counts(target_labels)
            outcome_label_counts["outcomeExclusions"] = dict(
                sorted(outcome_exclusions.items()))
            outcome_label_counts["appearanceKeys"] = len(labels_by_key)
            outcome_label_counts["playedTargetKeys"] = sum(
                len(items) for items in target_histories.values())
    else:
        outcome_label_counts = replay_labels.label_counts(
            list(labels_by_key.values()))
        if label_resolution and isinstance(label_resolution.get("counts"), dict):
            outcome_label_counts = label_resolution["counts"]
    identity_exclusions = defaultdict(int)
    cases = _select_cases(target_histories, start, end,
                          evidence_for=evidence_for,
                          identity_exclusions=identity_exclusions)
    if max_cases and len(cases) > max_cases:
        # Deterministic round-robin across dates preserves short/ordinary mix
        # approximately while keeping smoke runs bounded.
        by_day = defaultdict(list)
        for case in cases:
            by_day[str(case["target"]["date"])].append(case)
        days = sorted(by_day)
        selected = []
        cursor = {day: 0 for day in days}
        while len(selected) < max_cases and any(cursor[d] < len(by_day[d]) for d in days):
            for day in days:
                if len(selected) >= max_cases:
                    break
                if cursor[day] < len(by_day[day]):
                    selected.append(by_day[day][cursor[day]])
                    cursor[day] += 1
        cases = sorted(selected, key=lambda c: (str(c["target"]["date"]),
                                                str(c["target"]["game"]), c["pid"]))
    caps = caps or {}
    rows = []
    diagnostic_rows = {"provisional": [], "legacy_diagnostic": []}
    unavailable = defaultdict(int)
    workload_shifts = []
    provenance_dates = {}
    exclusions = defaultdict(int)
    for case in cases:
        pid = case["pid"]
        target = case["target"]
        team = case["team"]
        target_day = _date(target["date"])
        day_text = target_day.isoformat()
        game = str(target["game"])
        case_evidence = evidence_for(day_text) if evidence_for else None
        case_scoring = scoring
        origin = replay_origin.origin_for_day(target_day)
        if case_evidence is not None:
            case_scoring = {str(k): float(v) for k, v in
                            (case_evidence.get("scoring") or scoring).items()}
            identity = replay_origin.resolve_origin_identity(
                case_evidence, player_id=str(pid),
                game_id=str(target.get("game")),
                target_date=str(target.get("date"))[:10])
            if identity.get("team") is None:
                if "ORIGIN_ROSTER_AMBIGUOUS" in (identity.get("reasons") or ()):
                    exclusions["ORIGIN_ROSTER_AMBIGUOUS"] += 1
                    identity_exclusions["ORIGIN_ROSTER_AMBIGUOUS"] += 1
                exclusions["TEAM_UNAVAILABLE"] += 1
                identity_exclusions["TEAM_UNAVAILABLE"] += 1
                identity_exclusions["MISSING_ORIGIN_IDENTITY"] += 1
                continue
            team = str(identity.get("team"))
            origin_rows = list(
                (case_evidence.get("histories") or {}).get(str(pid), []))
            rows_before = [r for r in origin_rows
                           if (str(r.get("date", "")), str(r.get("game", "")))
                           < (str(target["date"]), game)
                           and _date(r["date"]) < target_day]
            played_origin = [r for r in origin_rows
                             if float(r.get("min", 0) or 0) > 0]
            prior_same = _prior_same_team(played_origin, target, team)
            screen = screen_appearance(target, prior_same)
            if not screen["eligible"]:
                exclusions["ORIGIN_SCREEN_NOT_ELIGIBLE"] += 1
                continue
            classified, short_keys = classify_prior_short_rows(rows_before, team)
            prior_eligible = sum(1 for item in classified if item["eligible"])
            prior_short = sum(1 for item in classified if item["short"])
            actual_short = bool(screen["short"])
            provenance_dates[day_text] = {
                "origin": origin,
                "knownDateBound": case_evidence.get("knownDateBound"),
                "scoringVersion": case_evidence.get("scoringVersion"),
                "scoringSource": (case_evidence.get("scoringProvenance") or {}).get("source")
                if isinstance(case_evidence.get("scoringProvenance"), dict) else None,
                "calibrationStatus": ((case_evidence.get("calibration") or {}).get("source")
                                      if isinstance(case_evidence.get("calibration"), dict)
                                      else "unavailable"),
                "approximations": list(case_evidence.get("approximations") or []),
                "unavailable": list(case_evidence.get("unavailable") or []),
            }
        else:
            classified = case["classified"]
            rows_before = case["rowsBefore"]
            short_keys = case["shortKeys"]
            prior_eligible = case["priorEligible"]
            prior_short = case["priorShort"]
            actual_short = case["actualShort"]
            screen = case["screen"]

        label = labels_by_key.get((day_text, game, str(pid)))
        if label is None:
            label = adapter.label_for_row(
                {"date": day_text, "game": game, "player": str(pid),
                 "min": target.get("min")},
                scoring_weights=case_scoring, source_mode=mode,
                require_recorded_availability=is_db)
            labels_by_key[(day_text, game, str(pid))] = label
        actual_fpts = replay_labels.authoritative_fpts(label)
        diag_fpts = replay_labels.diagnostic_fpts(label)
        actual_minutes = replay_labels.verified_minutes(label)

        base_profile = make_profile(rows_before, team, target_day)
        if base_profile is None:
            unavailable["baseProfile"] += 1
            continue
        rows_no_short = [r for r in rows_before
                         if (str(r["date"]), str(r["game"])) not in short_keys]
        ordinary_profile = make_profile(rows_no_short, team, target_day)
        if ordinary_profile is None:
            unavailable["ordinaryProfileFallback"] += 1
            ordinary_profile = base_profile

        personal_short_rows = [item["row"] for item in classified if item["short"]]
        short_profile_exclude = build_short_component_profile(
            ordinary_profile, personal_short_rows, pooled, target_day, team)
        short_profile_include = build_short_component_profile(
            base_profile, personal_short_rows, pooled, target_day, team)
        p_short = short_probability(prior_short, prior_eligible,
                                    pooled["pooledShortRate"])
        seed = f"{pid}:{game}:short-game:{SHORT_GAME['version']}"
        current_seed = _seed_for(f"{pid}:{SIMULATION_SEED_VERSION}")

        current_lines = _draw_profile_lines(base_profile, current_seed, draws)
        two_component_lines = mixture_lines(
            seed=current_seed, draws=draws, p_short=p_short,
            ordinary_profile=ordinary_profile,
            short_profile=short_profile_exclude)
        if two_component_lines is None:
            unavailable["twoComponent"] += 1
            two_component_lines = current_lines
        include_short_lines = mixture_lines(
            seed=current_seed, draws=draws, p_short=p_short,
            ordinary_profile=base_profile,
            short_profile=short_profile_include)
        if include_short_lines is None:
            unavailable["twoComponentIncludeShort"] += 1
            include_short_lines = current_lines

        arm_lines = {
            "current": current_lines,
            "twoComponent": two_component_lines,
            "twoComponentIncludeShort": include_short_lines,
        }
        cap_value = None
        for key in ((game, pid), (pid, game), f"{game}:{pid}", f"{pid}:{game}"):
            if key in caps:
                cap_value = caps[key]
                break
        if cap_value is not None:
            arm_lines["twoComponentWithKnownCap"] = apply_minutes_cap_to_lines(
                two_component_lines, cap_value)
        metrics = {
            name: line_case_metrics(
                lines, target, case_scoring, thresholds, reference,
                actual_label=label)
            for name, lines in arm_lines.items()
        }
        if (diag_fpts is not None
                and label.get("labelStatus") in diagnostic_rows):
            diag_metrics = {
                name: line_case_metrics(
                    lines, target, case_scoring, thresholds, reference,
                    actual_label=label, diagnostic_only=True)
                for name, lines in arm_lines.items()
            }
            status_key = ("provisional" if label.get("labelStatus")
                          == replay_labels.LABEL_PROVISIONAL
                          else "legacy_diagnostic")
            diagnostic_rows[status_key].append({
                "playerId": pid, "gameId": game,
                "date": str(target["date"]),
                "labelStatus": label.get("labelStatus"),
                **diag_metrics})

        wb_base = _workbook_median(base_profile)
        wb_ord = _workbook_median(ordinary_profile)
        if wb_base is not None and wb_ord is not None:
            workload_shifts.append(wb_base - wb_ord)

        rows.append({
            "playerId": pid, "gameId": game, "date": str(target["date"]),
            "caseId": replay_origin.case_id(origin, target_day, pid, game),
            "origin": origin,
            "team": team, "actualMinutes": actual_minutes,
            "actualFpts": actual_fpts,
            "diagnosticFpts": diag_fpts,
            "labelStatus": label.get("labelStatus"),
            "labelEligibility": label.get("labelEligibility"),
            "labelReasons": replay_labels.missing_label_reasons(label),
            "labelRevisionId": label.get("labelRevisionId"),
            "labelRevisionHash": label.get("labelRevisionHash"),
            "labelAvailableAt": label.get("labelAvailableAt"),
            "minutesAvailable": actual_minutes is not None,
            "fptsAvailable": actual_fpts is not None,
            "forecastLineSha256": {
                name: hashlib.sha256(
                    json.dumps(lines, sort_keys=True, separators=(",", ":")).encode()
                ).hexdigest()
                for name, lines in arm_lines.items()
            },
            "actualShort": actual_short,
            "priorEligible": prior_eligible,
            "priorShort": prior_short,
            "pShort": p_short,
            "screenMedianMinutes": screen["medianMinutes"],
            "screenThresholdMinutes": screen["thresholdMinutes"],
            **metrics,
        })

    arm_names = list(MODEL_NAMES)
    if any("twoComponentWithKnownCap" in r for r in rows):
        arm_names.append("twoComponentWithKnownCap")

    def summarize(subset):
        models = {}
        for name in arm_names:
            model_rows = [r[name] for r in subset if name in r]
            models[name] = _aggregate(model_rows)
        statuses = _label_status_counts(subset)
        return {
            "sample": {
                "n": len(subset),
                "players": len({r["playerId"] for r in subset}),
                "dates": len({r["date"] for r in subset}),
                "short": sum(1 for r in subset if r["actualShort"]),
                "ordinary": sum(1 for r in subset if not r["actualShort"]),
                "shortPlayers": len({r["playerId"] for r in subset if r["actualShort"]}),
                "shortDates": len({r["date"] for r in subset if r["actualShort"]}),
                "authoritativeCases": sum(
                    1 for r in subset
                    if r.get("labelStatus") == replay_labels.LABEL_AUTHORITATIVE
                    and r.get("actualFpts") is not None),
                "provisionalCases": statuses.get(
                    replay_labels.LABEL_PROVISIONAL, 0),
                "legacyDiagnosticCases": statuses.get(
                    replay_labels.LABEL_LEGACY_DIAGNOSTIC, 0),
                "pendingScoreCases": statuses.get(
                    replay_labels.LABEL_PENDING, 0),
                "minutesCases": sum(
                    1 for r in subset if r.get("minutesAvailable")),
                "fptsUnavailableCases": sum(
                    1 for r in subset if not r.get("fptsAvailable")),
                "labelStatusCounts": statuses,
            },
            "models": models,
            "pairedChangeVsCurrent": {
                name: _paired(subset, "current", name)
                for name in arm_names[1:]
            },
        }

    holdout_short = [r for r in rows if r["actualShort"]]
    holdout_ordinary = [r for r in rows if not r["actualShort"]]
    authoritative_rows = [
        r for r in rows
        if r.get("labelStatus") == replay_labels.LABEL_AUTHORITATIVE
        and r.get("actualFpts") is not None]
    authoritative_short = [r for r in authoritative_rows if r["actualShort"]]
    authoritative_ordinary = [r for r in authoritative_rows if not r["actualShort"]]
    if workload_shifts:
        shifts = np.asarray(workload_shifts, dtype=float)
        workload = {
            "n": len(workload_shifts),
            "meanWorkbookMedianShiftMinutes": round(float(shifts.mean()), 5),
            "medianWorkbookMedianShiftMinutes": round(float(np.median(shifts)), 5),
            "meanWorkbookMedianShiftMinutesNonzero": round(
                float(shifts[shifts != 0].mean()), 5) if (shifts != 0).any() else 0.0,
            "casesWithShift": int((shifts != 0).sum()),
            "maxShiftMinutes": round(float(shifts.max()), 5),
            "definition": "median(profile rows min) for all-prior minus ordinary-only profile",
        }
    else:
        workload = {"n": 0}
    statuses = _label_status_counts(rows)
    diagnostic_cohorts = {}
    diag_arm_names = set(arm_names)
    for status_key, diag_subset in diagnostic_rows.items():
        for row in diag_subset:
            diag_arm_names.update(
                name for name in row if name not in {"playerId", "gameId", "date", "labelStatus"})
        diag_arm_names_sorted = sorted(
            name for name in diag_arm_names if name != "twoComponentWithKnownCap"
        ) + (["twoComponentWithKnownCap"]
             if "twoComponentWithKnownCap" in diag_arm_names else [])
        diag_models = {
            name: _aggregate([r[name] for r in diag_subset if name in r])
            for name in diag_arm_names_sorted
        }
        diag_paired = {
            name: _paired(diag_subset, "current", name)
            for name in diag_arm_names_sorted[1:]
        }
        diagnostic_cohorts[status_key] = {
            "diagnosticOnly": True,
            "authoritative": False,
            "labelStatus": status_key,
            "n": len(diag_subset),
            "models": diag_models,
            "pairedChangeVsCurrent": diag_paired,
            "note": ("Separately reported diagnostic cohort; never enters "
                     "authoritative FPTS metrics, thresholds or release gates."),
        }
    pooled_fit_available = True
    if isinstance(pooled.get("labelFilter"), dict):
        kept = ((pooled["labelFilter"].get("labelCounts") or {})
                .get("keptRows", 0))
        if int(kept or 0) <= 0:
            pooled_fit_available = False
    readiness = {
        "authoritativeCases": len(authoritative_rows),
        "provisionalCases": statuses.get(replay_labels.LABEL_PROVISIONAL, 0),
        "legacyDiagnosticCases": statuses.get(
            replay_labels.LABEL_LEGACY_DIAGNOSTIC, 0),
        "pendingScoreCases": statuses.get(replay_labels.LABEL_PENDING, 0),
        "minutesCases": sum(1 for r in rows if r.get("minutesAvailable")),
        "fptsUnavailableCases": sum(1 for r in rows if not r.get("fptsAvailable")),
        "pooledShortFitAvailable": bool(pooled_fit_available),
        "authoritativeFptsReady": bool(
            len(authoritative_rows) > 0 and pooled_fit_available),
    }
    readiness["reason"] = (
        None if readiness["authoritativeFptsReady"]
        else "UNAVAILABLE_NO_AUTHORITATIVE_SHORT_POOL_LABELS"
        if not pooled_fit_available
        else "NO_AUTHORITATIVE_FPTS_LABELS" if rows
        else "NO_ELIGIBLE_PLAYED_CASES")
    merged_labels = replay_labels.merge_label_counts({}, outcome_label_counts)
    case_ledger = [{
        "caseId": row.get("caseId"), "playerId": row.get("playerId"),
        "date": row.get("date"), "gameId": row.get("gameId"),
        "labelStatus": row.get("labelStatus"),
        "labelEligibility": row.get("labelEligibility"),
        "labelRevisionId": row.get("labelRevisionId"),
        "labelRevisionHash": row.get("labelRevisionHash"),
        "actualFpts": row.get("actualFpts"),
        "actualMinutes": row.get("actualMinutes"),
        "diagnosticFpts": row.get("diagnosticFpts"),
        "actualShort": row.get("actualShort"),
        "forecastLineSha256": row.get("forecastLineSha256"),
    } for row in rows]
    return {
        "version": SHORT_GAME["version"],
        "labelContractVersion": replay_labels.CONTRACT_VERSION,
        "gradingCutoff": cutoff_meta,
        "sourceMode": mode,
        "diagnosticOnly": bool(mode != "database"),
        "block": {"start": str(_date(start)), "end": str(_date(end))},
        "pooledShortFit": {
            "through": pooled["through"],
            "eligibleAppearances": pooled["eligibleAppearances"],
            "shortAppearances": pooled["shortAppearances"],
            "eligiblePlayers": pooled["eligiblePlayers"],
            "shortPlayers": pooled["shortPoolPlayers"],
            "pooledShortRate": round(float(pooled["pooledShortRate"]), 6),
            "pooledShortPoolRows": len(pooled["shortPoolRows"]),
            "labelFilter": pooled.get("labelFilter"),
            "available": bool(pooled_fit_available),
            "reason": (None if pooled_fit_available
                       else "UNAVAILABLE_NO_AUTHORITATIVE_SHORT_POOL_LABELS"),
            "selectionCondition": "verified played outcomes strictly before "
                                  "block start; retrospective conditional cohort",
        },
        "thresholds": {"values": thresholds, **threshold_meta},
        "sample": {
            "eligible": len(authoritative_rows),
            "short": len(authoritative_short),
            "ordinary": len(authoritative_ordinary),
            "playedLabelCases": len(rows),
            "shortPlayedLabels": len(holdout_short),
            "ordinaryPlayedLabels": len(holdout_ordinary),
            "players": len({r["playerId"] for r in rows}),
            "dates": len({r["date"] for r in rows}),
            "shortPlayers": len({r["playerId"] for r in authoritative_short}),
            "shortDates": len({r["date"] for r in authoritative_short}),
            "drawsPerForecast": draws,
            "knownCapCases": int(sum(
                1 for r in rows if "twoComponentWithKnownCap" in r)),
            "unavailable": dict(unavailable),
            "authoritativeCases": len(authoritative_rows),
            "provisionalCases": statuses.get(replay_labels.LABEL_PROVISIONAL, 0),
            "legacyDiagnosticCases": statuses.get(
                replay_labels.LABEL_LEGACY_DIAGNOSTIC, 0),
            "pendingScoreCases": statuses.get(replay_labels.LABEL_PENDING, 0),
            "minutesCases": sum(1 for r in rows if r.get("minutesAvailable")),
            "fptsUnavailableCases": sum(
                1 for r in rows if not r.get("fptsAvailable")),
            "pooledShortFitAvailable": bool(pooled_fit_available),
            "labelStatusCounts": statuses,
            "identityExclusions": dict(sorted(identity_exclusions.items())),
            "outcomeExclusions": outcome_label_counts.get("outcomeExclusions", {}),
        },
        "readiness": readiness,
        "labels": merged_labels,
        "diagnosticCohorts": diagnostic_cohorts,
        "caseLedger": case_ledger,
        "outcomeSelection": {
            "condition": "conditional_on_verified_played_outcome_at_grading_cutoff",
            "authoritativeFptsRequires": "authoritative label status",
            "diagnosticProvisionalSeparate": True,
            "note": ("Short-game/normal classification uses legitimate verified "
                     "minutes from the outcome label; retrospective conditional "
                     "cohort does not certify prospective opportunity coverage."),
        },
        "all": summarize(rows),
        "short": summarize(holdout_short),
        "ordinary": summarize(holdout_ordinary),
        "workloadShift": workload,
        "provenance": {
            "builderVersion": replay_origin.ORIGIN_VERSION,
            "originRule": "target date 12:00 UTC unless explicit evidence resolver",
            "perDate": provenance_dates,
            "exclusions": dict(sorted(exclusions.items())),
            "identityExclusions": dict(sorted(identity_exclusions.items())),
            "outcomeExclusions": outcome_label_counts.get("outcomeExclusions", {}),
            "labelContractVersion": replay_labels.CONTRACT_VERSION,
            "gradingCutoff": cutoff_meta,
            "sourceMode": mode,
            "diagnosticOnly": bool(mode != "database"),
            "outcomeSelection": "conditional retrospective cohort; verified played "
                                "outcome labels at declared grading cutoff",
            "approximations": sorted({
                label for item in provenance_dates.values()
                for label in (item.get("approximations") or [])
            }),
            "unavailable": sorted({
                str(u.get("reason") if isinstance(u, dict) else u)
                for item in provenance_dates.values()
                for u in (item.get("unavailable") or [])
            }),
            "armStatus": "legacy short-game sampling ablation; shared origin "
                         "evidence supplies known-from-filtered rows, team "
                         "identity, scoring and provenance for both arms",
        },
        "_rows": rows,
    }


def gate_decision(holdout_result):
    sample = holdout_result["sample"]
    current = holdout_result["all"]["models"]["current"]
    candidate = holdout_result["all"]["models"]["twoComponent"]
    diagnostic_only = bool(
        holdout_result.get("diagnosticOnly")
        or holdout_result.get("sourceMode") not in (None, "database"))
    if diagnostic_only:
        return {
            "passed": False, "promotedCandidate": None,
            "defaultModelChangedByReplay": False,
            "diagnosticOnly": True,
            "authoritativeFptsReady": False,
            "reason": "DIAGNOSTIC_ONLY_INPUT_NOT_RELEASE_EVIDENCE",
            "holdoutEligible": sample.get("eligible", 0),
            "holdoutShort": sample.get("short", 0),
        }
    sample_ok = (sample["eligible"] >= SHORT_GAME["minHoldoutEligibleCasesForGate"]
                 and sample["short"] >= SHORT_GAME["minHoldoutShortCasesForGate"])
    if not sample_ok:
        return {
            "passed": False, "promotedCandidate": None,
            "defaultModelChangedByReplay": False,
            "diagnosticOnly": False,
            "authoritativeFptsReady": bool(sample.get("eligible", 0) > 0),
            "reason": "INSUFFICIENT_HOLDOUT_SAMPLE",
            "holdoutEligible": sample["eligible"],
            "holdoutShort": sample["short"],
            "minEligibleRequired": SHORT_GAME["minHoldoutEligibleCasesForGate"],
            "minShortRequired": SHORT_GAME["minHoldoutShortCasesForGate"],
        }
    readiness = holdout_result.get("readiness") or {}
    if readiness.get("authoritativeFptsReady") is False:
        return {
            "passed": False, "promotedCandidate": None,
            "defaultModelChangedByReplay": False,
            "diagnosticOnly": False,
            "authoritativeFptsReady": False,
            "reason": "INSUFFICIENT_AUTHORITATIVE_FPTS_SAMPLE",
            "holdoutEligible": sample.get("eligible", 0),
            "holdoutShort": sample.get("short", 0),
        }
    if (not current.get("n") or not candidate.get("n")
            or any(current.get(field) is None or candidate.get(field) is None
                   for field in SHORT_GAME["primaryMetrics"])
            or current.get("minutesMedianMae") is None
            or candidate.get("minutesMedianMae") is None):
        return {"passed": False, "promotedCandidate": None,
                "defaultModelChangedByReplay": False,
                "diagnosticOnly": False,
                "authoritativeFptsReady": False,
                "reason": "FORECAST_UNAVAILABLE"}
    deltas = {
        field: round(float(candidate[field] - current[field]), 5)
        for field in SHORT_GAME["primaryMetrics"]
    }
    minutes_constraint = round(
        float(candidate["minutesMedianMae"] - current["minutesMedianMae"]), 5)
    passed = bool(all(v < 0 for v in deltas.values())
                  and minutes_constraint <= 0.05)
    return {
        "passed": passed,
        "promotedCandidate": "twoComponent" if passed else None,
        "defaultModelChangedByReplay": False,
        "diagnosticOnly": False,
        "authoritativeFptsReady": True,
        "reason": ("CANDIDATE_PASSED_PREDECLARED_SHORT_GAME_GATE" if passed
                   else "CANDIDATE_DOES_NOT_PASS_ALL_SHORT_GAME_GATE_CONDITIONS"),
        "holdoutEligible": sample["eligible"],
        "holdoutShort": sample["short"],
        "candidateMinusCurrent": deltas,
        "minutesMedianMaeDelta": minutes_constraint,
        "minutesMedianMaeTolerance": 0.05,
        "rule": SHORT_GAME["gateRule"],
    }


def _audit_archive_checks(histories, current_short_cases):
    """Stream archived events/reports inside auto-deleted temp storage."""
    game_ids = sorted({str(c["target"]["game"]) for c in current_short_cases})
    by_game = defaultdict(set)
    for case in current_short_cases:
        by_game[str(case["target"]["game"])].add(case["pid"])
    linked = []
    games_with_events = set()
    event_types = Counter()
    event_rows_total = 0
    with sources.archive_files(2027, None) as paths:
        pf = pq.ParquetFile(paths["game_events"])
        event_file_rows = int(pf.metadata.num_rows)
        for batch in pf.iter_batches(batch_size=100000):
            for row in batch.to_pylist():
                event_rows_total += 1
                gid = str(row.get("game_id"))
                if gid not in by_game:
                    continue
                games_with_events.add(gid)
                person = str(row.get("person_id") or "")
                if person in by_game[gid]:
                    item = {
                        "game": gid, "player": person,
                        "actionType": str(row.get("action_type") or ""),
                        "subType": str(row.get("sub_type") or ""),
                        "description": str(row.get("description") or ""),
                    }
                    event_types[item["actionType"]] += 1
                    linked.append(item)
        report_checks = {}
        for season in (2026, 2027):
            with sources.archive_files(season, None) as season_paths:
                if "injury_report" not in season_paths:
                    report_checks[str(season)] = {"available": False}
                    continue
                rpf = pq.ParquetFile(season_paths["injury_report"])
                rows_checked = int(rpf.metadata.num_rows)
                hits = []
                for batch in rpf.iter_batches(batch_size=100000):
                    for row in batch.to_pylist():
                        text = " ".join(str(row.get(key) or "")
                                        for key in ("reason", "detail")).lower()
                        if (re.search(r"(minutes?|mins?)[^a-z]{0,20}"
                                      r"(restriction|limit|cap|max)", text)
                                or re.search(r"(restriction|limit|cap)[^a-z]{0,20}"
                                             r"(minutes?|mins?)", text)):
                            hits.append({"game": str(row.get("game_id")),
                                         "player": str(row.get("player_id")),
                                         "reason": row.get("reason"),
                                         "detail": row.get("detail")})
                report_checks[str(season)] = {
                    "available": True, "rowsChecked": rows_checked,
                    "minutesCapTextHits": len(hits), "examples": hits[:5],
                }
    ejection_events = [x for x in linked
                       if "eject" in (x["actionType"] + " " + x["description"]).lower()]
    injury_exit_hits = [x for x in linked
                        if any(word in (x["actionType"] + " " + x["subType"] + " "
                                        + x["description"]).lower()
                               for word in ("injur", "exit", "leave", "return"))]
    foul_out_hits = [x for x in linked
                     if any(word in (x["actionType"] + " " + x["subType"] + " "
                                     + x["description"]).lower()
                            for word in ("foul out", "fouled out", "foul_out", "6th foul",
                                         "sixth foul"))]
    ejection_cases = {(x["game"], x["player"]) for x in ejection_events
                      if x["player"] in by_game.get(x["game"], set())}
    return {
        "archiveSeason": 2027,
        "eventFileRows": event_file_rows,
        "eventRowsScanned": event_rows_total,
        "currentSeasonShortGames": len({str(c["target"]["game"]) for c in current_short_cases}),
        "gamesWithAnyEventRows": len(games_with_events),
        "shortCasesWithEventRows": sum(
            1 for c in current_short_cases if str(c["target"]["game"]) in games_with_events),
        "shortCasesTotal": len(current_short_cases),
        "linkedEventRows": len(linked),
        "linkedActionTypes": dict(event_types.most_common(20)),
        "ejectionEventsLinked": len(ejection_events),
        "ejectionCasesLinked": len(ejection_cases),
        "ejectionExamples": ejection_events[:5],
        "injuryOrExitTextHits": len(injury_exit_hits),
        "injuryOrExitExamples": injury_exit_hits[:5],
        "foulOutOrSixthFoulTextHits": len(foul_out_hits),
        "foulOutExamples": foul_out_hits[:5],
        "injuryReportMinutesCapChecks": report_checks,
    }


def audit_data(histories, scoring, data_meta, *, include_archive=True):
    """Audit short-game counts and archived event/report text checks."""
    short_rows = []
    for pid in sorted(histories):
        played = _played_sorted(histories[pid])
        same_team_rows = []
        for row in played:
            team = str(row.get("team"))
            day = _date(row["date"])
            prior = [r for r in same_team_rows
                     if str(r.get("team")) == team
                     and (str(r["date"]), str(r["game"]))
                     < (str(row["date"]), str(row["game"]))
                     and _date(r["date"]) < day]
            result = screen_appearance(row, prior)
            same_team_rows.append(row)
            if result["short"]:
                short_rows.append({"pid": pid, "row": row, "screen": result})
    month_counts = Counter()
    for item in short_rows:
        day = str(item["row"]["date"])
        if day >= SHORT_GAME["currentSeasonStart"]:
            month_counts[day[:7]] += 1
    current_short = [x for x in short_rows
                     if str(x["row"]["date"]) >= SHORT_GAME["currentSeasonStart"]]
    quarter_rows = sum(1 for x in short_rows
                       if x["row"].get("quarter") and len(x["row"]["quarter"]) >= 4)
    quarter_complete = sum(1 for x in short_rows
                           if x["row"].get("quarter") and len(x["row"]["quarter"]) >= 5)
    audit = {
        "shortAppearancesFullStore": len(short_rows),
        "shortPlayersFullStore": len({x["pid"] for x in short_rows}),
        "playersWithQuarterData": len({x["pid"] for x in short_rows
                                       if x["row"].get("quarter") and len(x["row"]["quarter"]) >= 4}),
        "quarterPresentGames": quarter_rows,
        "quarterCompleteGames": quarter_complete,
        "personalFoulsAtLeast5": sum(1 for x in short_rows
                                      if int(x["row"].get("pf", 0) or 0) >= 5),
        "currentSeasonShortAppearances": len(current_short),
        "currentSeasonShortPlayers": len({x["pid"] for x in current_short}),
        "currentSeasonShortByMonth": dict(sorted(month_counts.items())),
        **data_meta,
    }
    if include_archive:
        # Recreate current-season matching cases for event linkage.
        current_cases = []
        for item in current_short:
            row = item["row"]
            team = str(row.get("team"))
            played = _played_sorted(histories[item["pid"]], through=SHORT_GAME["completedThrough"])
            prior_same = _prior_same_team(played, row, team)
            current_cases.append({
                "pid": item["pid"], "target": row,
                "screen": screen_appearance(row, prior_same),
            })
        audit["archiveChecks"] = _audit_archive_checks(histories, current_cases)
    return audit


def load_known_caps_map(db):
    """Optional documented caps from role_events (real store has zero)."""
    caps = {}
    try:
        rows = db.execute("SELECT body FROM role_events").fetchall()
    except sqlite3.Error:
        rows = []
    for (body,) in rows:
        event = service.unpack(body)
        cap = (event.get("minutesCap") or event.get("capMinutes")
               or event.get("minutesLimit"))
        if cap is None and str(event.get("type", "")).lower() in {
                "minutes_cap", "minutes_restriction", "cap", "restriction"}:
            cap = event.get("minutes") or event.get("limit") or event.get("value")
        if cap is not None:
            caps[(str(event.get("game")), str(event.get("player")))] = float(cap)
    return caps


def replay(db, *, draws=None, reference=22.0, caps=None, include_archive=True,
           max_cases=0, league=None, season=None, roster=None,
           grading_cutoff=None):
    from .model import VERSION
    histories, scoring, data_meta = load_data(db)
    caps = dict(load_known_caps_map(db) if caps is None else caps)
    audit = audit_data(histories, scoring, data_meta, include_archive=include_archive)
    cutoff_meta = replay_labels.normalize_grading_cutoff(
        grading_cutoff, source_mode="database")
    adapter = replay_labels.ReplayLabelAdapter(
        db, grading_cutoff=cutoff_meta, model_version=VERSION,
        source_mode="database", default_scoring=scoring)
    index = replay_origin.EvidenceIndex(db)
    evidence_cache = {}

    def evidence_for(day_text):
        if day_text in evidence_cache:
            return evidence_cache[day_text]
        origin = replay_origin.origin_for_day(day_text)
        evidence = index.evidence(
            origin, target_date=day_text, policy="strict",
            fallback_weights=FALLBACK_WEIGHTS,
            fallback_scoring_provenance="predeclared_default_fallback",
            model_version=VERSION,
            calibration_mode="artifact_then_uncalibrated",
            include_team=True, include_role_events=True,
            include_injuries=True, include_schedule=True,
            league=league, season=season, roster=roster)
        evidence_cache[day_text] = evidence
        return evidence

    confirmation = None
    if not max_cases:
        confirmation_start = SHORT_GAME["confirmationBlock"]["start"]
        confirmation_origin = replay_origin.origin_for_day(confirmation_start)
        confirmation_evidence = evidence_for(confirmation_start)
        confirmation_scoring = {
            str(k): float(v) for k, v in
            (confirmation_evidence.get("scoring") or FALLBACK_WEIGHTS).items()}
        pooled_confirmation = fit_pooled_short(
            confirmation_evidence["histories"], confirmation_start,
            scoring=confirmation_scoring, label_filter=True,
            grading_cutoff=confirmation_origin,
            require_recorded_availability=True,
            source_mode="evidence_history_rows")
        confirmation = replay_block(
            histories, scoring, pooled_confirmation,
            confirmation_start,
            SHORT_GAME["confirmationBlock"]["end"],
            draws=draws, reference=reference, caps=caps, max_cases=max_cases,
            evidence_for=evidence_for, db=db, label_adapter=adapter,
            grading_cutoff=cutoff_meta, source_mode="database")
    holdout_start = SHORT_GAME["holdoutBlock"]["start"]
    holdout_origin = replay_origin.origin_for_day(holdout_start)
    holdout_evidence = evidence_for(holdout_start)
    holdout_scoring = {
        str(k): float(v) for k, v in
        (holdout_evidence.get("scoring") or FALLBACK_WEIGHTS).items()}
    pooled_holdout = fit_pooled_short(
        holdout_evidence["histories"], holdout_start,
        scoring=holdout_scoring, label_filter=True,
        grading_cutoff=holdout_origin,
        require_recorded_availability=True,
        source_mode="evidence_history_rows")
    holdout = replay_block(
        histories, scoring, pooled_holdout,
        holdout_start, SHORT_GAME["holdoutBlock"]["end"],
        draws=draws, reference=reference, caps=caps, max_cases=max_cases,
        evidence_for=evidence_for, db=db, label_adapter=adapter,
        grading_cutoff=cutoff_meta, source_mode="database")
    gate = gate_decision(holdout)
    if confirmation is not None:
        confirmation.pop("_rows", None)
    holdout.pop("_rows", None)
    labels = {}
    for block in (confirmation, holdout):
        if block and isinstance(block.get("labels"), dict):
            labels = replay_labels.merge_label_counts(labels, block["labels"])
    return {
        "version": SHORT_GAME["version"],
        "labelContractVersion": replay_labels.CONTRACT_VERSION,
        "gradingCutoff": cutoff_meta,
        "outcomeSelection": holdout.get("outcomeSelection"),
        "labels": labels,
        "readiness": holdout.get("readiness"),
        "diagnosticCohorts": holdout.get("diagnosticCohorts"),
        "predeclaration": SHORT_GAME,
        "audit": audit,
        "knownCapsSupplied": len(caps),
        "blocks": {"confirmation": confirmation, "holdout": holdout},
        "provenance": {
            "builderVersion": replay_origin.ORIGIN_VERSION,
            "entryPoint": "short_game.replay",
            "perDateOriginEvidence": sorted(evidence_cache),
            "blockStartOrigins": {
                "confirmation": replay_origin.origin_for_day(
                    SHORT_GAME["confirmationBlock"]["start"]),
                "holdout": replay_origin.origin_for_day(
                    SHORT_GAME["holdoutBlock"]["start"]),
            },
            "labelContractVersion": replay_labels.CONTRACT_VERSION,
            "gradingCutoff": cutoff_meta,
            "sourceMode": "database",
            "diagnosticOnly": False,
            "outcomeSelection": holdout.get("outcomeSelection"),
            "auditSourceNote": "audit data uses current raw appearance rows "
                               "only for archive text/count checks; it does "
                               "not enter authoritative FPTS metrics or gates",
            "note": "Actual target labels, thresholds, prior screening and "
                    "forecast grading use canonical outcome labels at the "
                    "declared grading cutoff; prior features, screening, team "
                    "identity and scoring are rebuilt from origin evidence "
                    "for each target date.",
        },
        "gateDecision": gate,
    }


def connect_readonly(path):
    path = Path(path).resolve()
    if not path.exists():
        raise FileNotFoundError(str(path))
    return sqlite3.connect(f"file:{path}?mode=ro", uri=True)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--db", type=Path, required=True)
    parser.add_argument("--draws", type=int, default=SHORT_GAME["drawsPerForecast"])
    parser.add_argument("--reference", type=float, default=22.0)
    parser.add_argument("--max-cases", type=int, default=0)
    parser.add_argument("--no-archive", action="store_true",
                        help="skip archive event/report audit text checks")
    parser.add_argument("--caps", type=Path, default=None,
                        help="optional JSON object mapping game:player to minutes cap")
    parser.add_argument("--league", help="Scoped league ID")
    parser.add_argument("--season", help="Scoped season label")
    parser.add_argument("--roster", help="Optional scoped roster id")
    parser.add_argument(
        "--grading-cutoff", default=None,
        help="Declared UTC grading cutoff for actual outcome labels "
             "(default: evaluation wall clock recorded in report)")
    args = parser.parse_args(argv)
    if args.draws <= 0:
        raise ValueError("draws must be positive")
    if not math.isfinite(args.reference):
        raise ValueError("reference must be finite")
    caps = None
    if args.caps:
        caps = json.loads(args.caps.read_text())
        caps = {tuple(k.split(":", 1)): float(v) for k, v in caps.items()}
    db = connect_readonly(args.db)
    try:
        report = replay(db, draws=args.draws, reference=args.reference, caps=caps,
                        include_archive=not args.no_archive,
                        max_cases=args.max_cases, league=args.league,
                        season=args.season, roster=args.roster,
                        grading_cutoff=args.grading_cutoff)
    finally:
        db.close()
    print(json.dumps(report, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
