"""Chronological full-game replay for fast role state and closing scenarios.

Run with:

    python3 -m fantasy_projections.role_validation --db data/player-projections.sqlite3

The baseline is the published quarter simulator with neither a supplied role
state nor closing probability. Each candidate changes only one input so the
comparison is paired on the same player-games. The late-usage cohort is chosen
from reconciled closing games strictly before the evaluation block.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
from collections import defaultdict
from datetime import date, datetime, timedelta
from pathlib import Path

import numpy as np

from . import closing, form, replay_labels, replay_origin, service
from .context import TeamHistory
from .model import VERSION, forecast, make_profile, score, scoring_version

DEFAULT_WEIGHTS = {"pts": 1.0, "reb": 1.0, "ast": 1.0, "stl": 2.0, "blk": 2.0,
                   "to": -1.0, "fg3m": 0.5}
MODEL_NAMES = ("currentModel", "fastRole", "closingScenarios", "fastRoleAndClosing")
RELEASE_GATE = {
    "candidate": "closingScenarios",
    "baseline": "currentModel",
    "strata": ("all", "cohort"),
    "primaryMetrics": ("crps", "beatBrier"),
    "rule": (
        "Promote closing scenarios only when paired mean FPTS CRPS and strict beat "
        "Brier (FPTS > scoreToBeat) are each strictly lower than currentModel on the "
        "identical chronological cases in both the full block and the predeclared "
        "late-usage cohort. Ties, insufficient evidence or mixed results keep the "
        "default model unchanged."
    ),
}


def _date(value):
    return value if isinstance(value, date) else date.fromisoformat(str(value)[:10])


def _select_cases(candidates, max_cases, focus=None):
    """Deterministically cover dates and always include the focus player.

    Focus-player cases are reserved first (sampled evenly if they alone exceed
    the cap); the remaining budget is filled round-robin across dates so all
    days in the block stay represented.
    """
    if max_cases <= 0 or not candidates:
        return []
    ordered = sorted(candidates, key=lambda item: (item[1]["date"], item[1]["game"], item[0]))
    focus_id = str(focus) if focus is not None else None
    focus_cases = [item for item in ordered if item[0] == focus_id]
    selected = []
    if focus_cases:
        if len(focus_cases) > max_cases:
            picks = np.linspace(0, len(focus_cases) - 1, max_cases).round().astype(int)
            return [focus_cases[i] for i in sorted(set(picks))]
        selected.extend(focus_cases)
    remaining = max_cases - len(selected)
    if remaining > 0:
        by_day = defaultdict(list)
        for item in ordered:
            if item[0] != focus_id:
                by_day[item[1]["date"]].append(item)
        days = sorted(by_day)
        cursors = {day: 0 for day in days}
        while remaining > 0 and any(cursors[d] < len(by_day[d]) for d in days):
            for day in days:
                if remaining <= 0:
                    break
                if cursors[day] < len(by_day[day]):
                    selected.append(by_day[day][cursors[day]])
                    cursors[day] += 1
                    remaining -= 1
    selected.sort(key=lambda item: (item[1]["date"], item[1]["game"], item[0]))
    return selected[:max_cases]


def _load(db, *, origin=None, league=None, season=None, roster=None):
    """Load raw replay inputs.

    Without an explicit origin, prefer predeclared default weights rather than
    a later snapshot; callers replaying chronologically pass origin and use
    origin-known scoped scoring from the shared evidence builder.
    """
    if origin is not None:
        index = replay_origin.EvidenceIndex(db)
        evidence = index.evidence(
            origin, target_date=None, policy="strict",
            fallback_weights=DEFAULT_WEIGHTS,
            fallback_scoring_provenance="predeclared_default_fallback",
            model_version=VERSION, calibration_mode="artifact_then_uncalibrated",
            include_team=True, include_role_events=True, include_injuries=True,
            include_schedule=True, league=league, season=season, roster=roster)
        histories = {str(pid): list(rows) for pid, rows in
                     (evidence.get("histories") or {}).items()}
        pace = dict(evidence.get("paceByGame") or {})
        team_rows = list(evidence.get("teamRows") or [])
        weights = {str(k): float(v) for k, v in
                   (evidence.get("scoring") or DEFAULT_WEIGHTS).items()}
        events = {str(pid): list(rows) for pid, rows in
                  (evidence.get("roleEvents") or {}).items()}
        return histories, pace, weights, team_rows, events
    histories = defaultdict(list)
    for (body,) in db.execute("SELECT body FROM appearances"):
        row = service.unpack(body)
        row["player"] = str(row["player"])
        histories[row["player"]].append(row)
    for rows in histories.values():
        rows.sort(key=lambda r: (r["date"], r["game"]))
    pace = {}
    team_rows = []
    for (body,) in db.execute("SELECT body FROM team_games"):
        row = service.unpack(body)
        team_rows.append(row)
        if row.get("pace"):
            pace[(row["game"], str(row["team"]))] = float(row["pace"])
    weights = dict(DEFAULT_WEIGHTS)
    events = defaultdict(list)
    try:
        rows = db.execute("SELECT body FROM role_events")
    except Exception:
        rows = []
    for (body,) in rows:
        event = service.unpack(body)
        events[str(event.get("player"))].append(event)
    return dict(histories), pace, {k: float(v) for k, v in weights.items()}, team_rows, dict(events)


def _trade_events(pid, rows):
    played = sorted((r for r in rows if r.get("min", 0) > 0), key=lambda r: (r["date"], r["game"]))
    result = []
    previous = None
    for row in played:
        team = row.get("team")
        if previous is not None and team and previous != team:
            result.append({"player": str(pid), "type": "trade", "effectiveDate": row["date"],
                           "knownFrom": service._derived_trade_known_from(row["date"]),
                           "endDate": None, "fromTeam": str(previous), "toTeam": str(team),
                           "team": str(team), "source": "derived_from_team_change"})
        if team:
            previous = team
    return result


def _crps(draws, actual):
    x = np.sort(np.asarray(draws, dtype=float))
    n = len(x)
    return float(np.abs(x - actual).mean()
                 - np.dot(2 * np.arange(n) - n + 1, x) / (n * n))


def _pinball(draws, actual, tau=.90):
    q = float(np.quantile(draws, tau))
    delta = actual - q
    return float(max(tau * delta, (tau - 1.0) * delta))


def _case_metrics(result, actual_minutes, actual_fpts, threshold):
    draws = np.asarray(result["_draws"], dtype=float)
    q50_minutes = result["minutesIfPlays"]["p50"]
    lo50, hi50 = result["projectedFpts"]["p25"], result["projectedFpts"]["p75"]
    lo80, hi80 = result["projectedFpts"]["p10"], result["projectedFpts"]["p90"]
    metrics = {
        "minutesAbsError": None,
        "crps": None,
        "upperTailLoss90": None,
        "beatBrier": None,
        "coverage50": None,
        "coverage80": None,
        "width80": None,
        "nDraws": int(len(draws)),
    }
    if actual_minutes is not None and math.isfinite(float(actual_minutes)):
        metrics["minutesAbsError"] = float(
            abs(float(q50_minutes) - float(actual_minutes)))
    if actual_fpts is not None and math.isfinite(float(actual_fpts)):
        metrics.update({
            "crps": _crps(draws, actual_fpts),
            "upperTailLoss90": _pinball(draws, actual_fpts, .90),
            "beatBrier": float(
                (float(np.mean(draws > threshold))
                 - float(actual_fpts > threshold)) ** 2),
            "coverage50": float(lo50 <= actual_fpts <= hi50),
            "coverage80": float(lo80 <= actual_fpts <= hi80),
            "width80": float(hi80 - lo80),
        })
    return metrics


_METRIC_FIELDS = ("minutesAbsError", "crps", "upperTailLoss90", "beatBrier",
                  "coverage50", "coverage80", "width80")


def _aggregate(rows, key):
    subset = [r for r in rows if r.get(key)]
    if not subset:
        return {"n": 0, "nCases": 0, "nMinutes": 0, "fieldCounts": {}}
    field_counts = {}
    out = {"n": 0, "nCases": len(subset), "nMinutes": 0,
           "fieldCounts": field_counts}
    for field in _METRIC_FIELDS:
        values = [float(r[key][field]) for r in subset
                  if r[key].get(field) is not None
                  and math.isfinite(float(r[key][field]))]
        field_counts[field] = len(values)
        out[field] = round(float(np.mean(values)), 5) if values else None
    out["n"] = field_counts.get("crps", 0)
    out["nMinutes"] = field_counts.get("minutesAbsError", 0)
    return out


def _paired(rows, left, right):
    subset = [r for r in rows if r.get(left) and r.get(right)]
    if not subset:
        return {"n": 0, "nCases": 0, "nMinutes": 0, "fieldCounts": {}}
    field_counts = {}
    out = {"n": 0, "nCases": len(subset), "nMinutes": 0,
           "fieldCounts": field_counts}
    for field in _METRIC_FIELDS:
        values = [float(r[right][field] - r[left][field]) for r in subset
                  if r[right].get(field) is not None
                  and r[left].get(field) is not None
                  and math.isfinite(float(r[right][field]))
                  and math.isfinite(float(r[left][field]))]
        field_counts[field] = len(values)
        out[field] = round(float(np.mean(values)), 5) if values else None
    out["n"] = field_counts.get("crps", 0)
    out["nMinutes"] = field_counts.get("minutesAbsError", 0)
    return out


def _summary(rows):
    return {
        "models": {name: _aggregate(rows, name) for name in MODEL_NAMES},
        "pairedChangeVsCurrent": {
            name: _paired(rows, "currentModel", name)
            for name in MODEL_NAMES[1:]
        },
    }


def release_gate(report):
    """Apply the paired strict-improvement gate to the closing candidate."""
    checks = {}
    for stratum in RELEASE_GATE["strata"]:
        summary = report.get(stratum) or {}
        paired = (summary.get("pairedChangeVsCurrent") or {}).get(
            RELEASE_GATE["candidate"]) or {}
        checks[stratum] = {
            "n": paired.get("n", 0),
            "nCases": paired.get("nCases"),
            "authoritativeFpts": paired.get("fieldCounts", {}).get("crps")
            if isinstance(paired.get("fieldCounts"), dict) else None,
            **{f"{metric}DeltaVsCurrent": paired.get(metric)
               for metric in RELEASE_GATE["primaryMetrics"]},
        }
    readiness = report.get("readiness") or {}
    authoritative_ready = readiness.get("authoritativeFptsReady")
    passed = all(
        checks[stratum]["n"] > 0
        and all(checks[stratum][f"{metric}DeltaVsCurrent"] is not None
                and math.isfinite(float(checks[stratum][f"{metric}DeltaVsCurrent"]))
                and checks[stratum][f"{metric}DeltaVsCurrent"] < 0
                for metric in RELEASE_GATE["primaryMetrics"])
        for stratum in RELEASE_GATE["strata"]
    )
    reason = ("CANDIDATE_PASSED_RELEASE_GATE" if passed
              else "CANDIDATE_DOES_NOT_IMPROVE_CURRENT_RELEASE_GATE")
    if authoritative_ready is False:
        passed = False
        reason = "INSUFFICIENT_AUTHORITATIVE_FPTS_SAMPLE"
    return {
        "passed": passed,
        "promotedCandidate": RELEASE_GATE["candidate"] if passed else None,
        "defaultModelChangedByReplay": False,
        "reason": reason,
        "decision": "PROMOTE_CANDIDATE" if passed else "KEEP_DEFAULT_MODEL",
        "candidate": RELEASE_GATE["candidate"],
        "baseline": RELEASE_GATE["baseline"],
        "rule": RELEASE_GATE["rule"],
        "pairing": "same cases, origins, draws, profile and scoring; delta is candidate minus current",
        "checks": checks,
    }


def replay(db, *, start, end, threshold=22.0, max_cases=120, focus="1627750",
           draws=120, observation_origin=None, league=None, season=None,
           roster=None, grading_cutoff=None):
    start_day, end_day = _date(start), _date(end)
    if end_day < start_day:
        raise ValueError("end must be on or after start")
    retrospective = observation_origin is not None
    if retrospective:
        from . import closing_revisions
        observation_origin_text = closing_revisions.canonical_timestamp(
            observation_origin, label="observationOrigin")
    else:
        observation_origin_text = None
    cutoff_meta = replay_labels.normalize_grading_cutoff(
        grading_cutoff, source_mode="database")
    label_adapter = replay_labels.ReplayLabelAdapter(
        db, grading_cutoff=cutoff_meta, source_mode="database",
        model_version=VERSION, default_scoring=DEFAULT_WEIGHTS)
    index = replay_origin.EvidenceIndex(db)
    start_origin = (observation_origin_text if retrospective
                    else replay_origin.origin_for_day(start_day))
    block_evidence = index.evidence(
        start_origin, target_date=start_day, policy="strict",
        fallback_weights=DEFAULT_WEIGHTS,
        fallback_scoring_provenance="predeclared_default_fallback",
        model_version=VERSION, calibration_mode="artifact_then_uncalibrated",
        include_team=True, include_role_events=True, include_injuries=True,
        include_schedule=True, league=league, season=season, roster=roster)
    block_models = index.fit_prefix_models(
        block_evidence["histories"], block_evidence["teamHistory"],
        block_evidence.get("paceByGame") or {},
        block_evidence.get("knownDateBound"),
        include_hmm=True, include_priors=True, include_closing=True)
    fit_cutoff = replay_origin._date(
        block_evidence.get("knownDateBound") or start_day.isoformat())
    fit_cutoff_text = (fit_cutoff - timedelta(days=1)).isoformat()
    for item in (block_models.get("provenance") or {}).values():
        item["fitMode"] = "retrospective_block_start_prefix_fit"
        item["blockOrigin"] = start_origin
        item["fitCutoff"] = fit_cutoff_text
    hmm = block_models.get("hmm")
    closing_fit = block_models.get("closing")
    histories = block_evidence["histories"]
    team_history = block_evidence["teamHistory"]
    cohort = set(closing.late_usage_cohort(histories, start_day))
    closing_rows = sum(1 for rows in histories.values() for row in rows
                       if closing.is_usable_closing(row.get("closing")))
    manual_events = (block_evidence.get("roleEvents") or {})
    # Outcomes are resolved through the shared label adapter at the declared
    # grading cutoff; they never enter origin feature evidence.
    evidence_cache = {}
    closing_fit_origins = {}
    hmm_fit_origins = set()

    def context_for(day_text):
        if day_text in evidence_cache:
            return evidence_cache[day_text]
        origin = (observation_origin_text if retrospective
                  else replay_origin.origin_for_day(day_text))
        evidence = index.evidence(
            origin, target_date=day_text, policy="strict",
            fallback_weights=DEFAULT_WEIGHTS,
            fallback_scoring_provenance="predeclared_default_fallback",
            model_version=VERSION, calibration_mode="artifact_then_uncalibrated",
            include_team=True, include_role_events=True, include_injuries=True,
            include_schedule=True, league=league, season=season, roster=roster)
        # Task 12: each origin gets its own HMM/closing refits strictly before
        # the target date, fitted from the origin-known evidence only.
        replay_origin.attach_production_models(
            index, evidence, fit_models=True, prefit=None,
            fit_mode="retrospective_origin_prefix_fit")
        hmm_fit_origins.add(day_text)
        closing_model = evidence.get("closing")
        if closing_model and day_text not in closing_fit_origins:
            closing_fit_origins[day_text] = {
                "through": closing_model.get("through"),
                "trainingGames": closing_model.get("trainingGames"),
                "trainingCloseRate": closing_model.get("trainingCloseRate"),
                "coefficients": closing_model.get("coefficients"),
            }
        evidence_cache[day_text] = (evidence, origin)
        return evidence, origin

    outcome_exclusion_counts = defaultdict(int)
    identity_exclusions = defaultdict(int)
    candidate_exclusion_counts = defaultdict(int)
    all_labels = []
    labels_by_key = {}
    candidates = []
    for day, game_id, pid in replay_labels.appearance_keys(
            db, start=str(start_day), end=str(end_day)):
        evidence, origin = context_for(day)
        case_scoring = {str(k): float(v) for k, v in
                        (evidence.get("scoring") or {}).items()}
        label = label_adapter.label_for_game(
            game_id, pid, day, scoring_weights=case_scoring,
            scoring_provenance=evidence.get("scoringProvenance"),
            origin=origin, source_mode="database",
            require_recorded_availability=True)
        label["caseId"] = replay_origin.case_id(
            origin, day, str(pid), str(game_id))
        labels_by_key[(day, str(game_id), str(pid))] = label
        all_labels.append(label)
        if not label.get("playedVerified"):
            reason = label.get("labelEligibility") or label.get("labelStatus")
            outcome_exclusion_counts[str(reason)] += 1
            continue
        identity = replay_origin.resolve_origin_identity(
            evidence, player_id=str(pid), game_id=str(game_id),
            target_date=day)
        if identity.get("team") is None:
            reasons = list(identity.get("reasons") or [])
            if "ORIGIN_ROSTER_AMBIGUOUS" in reasons:
                identity_exclusions["ORIGIN_ROSTER_AMBIGUOUS"] += 1
            identity_exclusions["TEAM_UNAVAILABLE"] += 1
            identity_exclusions["MISSING_ORIGIN_IDENTITY"] += 1
            candidate_exclusion_counts["MISSING_ORIGIN_IDENTITY"] += 1
            continue
        prior_played = [r for r in (evidence.get("histories") or {}).get(str(pid), [])
                        if str(r.get("date", ""))[:10] < day
                        and float(r.get("min", 0) or 0) > 0]
        if len(prior_played) < 10:
            candidate_exclusion_counts["PRIOR_HISTORY_BELOW_10"] += 1
            continue
        target_row = {"date": day, "game": str(game_id),
                      "player": str(pid),
                      "min": label.get("verifiedMinutes")}
        candidates.append((str(pid), target_row, len(prior_played)))
    selected = _select_cases(candidates, max_cases, focus)

    cases = []
    case_ledger = []
    diagnostic_rows = {"provisional": [], "legacy_diagnostic": []}
    exclusions = defaultdict(int)
    closing_applied = defaultdict(int)
    closing_changed = defaultdict(int)
    arm_coverage = {
        name: {"cases": 0, "roleApplied": 0, "closingApplied": 0,
               "changedProjectionCases": 0}
        for name in MODEL_NAMES
    }
    for pid, target, _ in selected:
        target_day = _date(target["date"])
        day_text = target_day.isoformat()
        game_id = str(target.get("game"))
        evidence, origin = context_for(day_text)
        identity = replay_origin.resolve_origin_identity(
            evidence, player_id=pid, game_id=game_id,
            target_date=day_text)
        team = identity.get("team")
        if team is None:
            exclusions["TEAM_UNAVAILABLE"] += 1
            reasons = list(identity.get("reasons") or [])
            if "ORIGIN_ROSTER_AMBIGUOUS" in reasons:
                exclusions["ORIGIN_ROSTER_AMBIGUOUS"] += 1
                identity_exclusions["ORIGIN_ROSTER_AMBIGUOUS"] += 1
            identity_exclusions["TEAM_UNAVAILABLE"] += 1
            identity_exclusions["MISSING_ORIGIN_IDENTITY"] += 1
            continue
        team = str(team)
        opponent = identity.get("opponent")
        rows_before = [r for r in (evidence.get("histories") or {}).get(pid, [])
                       if str(r.get("date", ""))[:10] < day_text]
        if sum(1 for r in rows_before if float(r.get("min", 0) or 0) > 0) < 8:
            exclusions["INSUFFICIENT_ORIGIN_HISTORY"] += 1
            continue
        scoring = {str(k): float(v) for k, v in (evidence.get("scoring") or {}).items()}
        label = labels_by_key.get((day_text, game_id, str(pid)))
        if label is None:
            label = label_adapter.label_for_row(
                target, scoring_weights=scoring, source_mode="database",
                require_recorded_availability=True)
            labels_by_key[(day_text, game_id, str(pid))] = label
        actual_fpts = replay_labels.authoritative_fpts(label)
        actual_minutes = replay_labels.verified_minutes(label)
        diagnostic_fpts = replay_labels.diagnostic_fpts(label)
        game = replay_origin.forecast_game_from_identity(
            identity, game_id=game_id, target_date=day_text)
        player = replay_origin.forecast_player_from_identity(identity, pid)
        profile_cache = {}
        settings = {
            "currentModel": {"include_role": False, "include_closing": False},
            "fastRole": {"include_role": True, "include_closing": False},
            "closingScenarios": {"include_role": False, "include_closing": True},
            "fastRoleAndClosing": {"include_role": True, "include_closing": True},
        }
        result = {}
        diagnostic_metrics = {}
        trace_by_arm = {}
        draw_hashes = {}
        current_projection = None
        for name, options in settings.items():
            trace = {}
            forecast_row = replay_origin.production_forecast(
                evidence, player_id=pid, game=game, team=team,
                opponent=opponent, player=player, target_date=target_day,
                injury=None, n=draws,
                seed=replay_origin.deployment_seed(pid),
                profile_cache=profile_cache, trace=trace, **options)
            trace_by_arm[name] = trace
            if forecast_row.get("_draws"):
                draws_array = np.asarray(forecast_row["_draws"], dtype=float)
                draw_hashes[name] = hashlib.sha256(
                    draws_array.tobytes()).hexdigest()
                trace["forecastDrawSha256"] = draw_hashes[name]
            result[name] = (_case_metrics(forecast_row, actual_minutes,
                                          actual_fpts, threshold)
                            if forecast_row.get("_draws") else None)
            if (diagnostic_fpts is not None
                    and label.get("labelStatus") in diagnostic_rows
                    and forecast_row.get("_draws")):
                diag = _case_metrics(forecast_row, actual_minutes,
                                     diagnostic_fpts, threshold)
                diag["diagnosticOnly"] = True
                diag["authoritative"] = False
                diagnostic_metrics[name] = diag
            projection = (forecast_row.get("projectedFpts"),
                          forecast_row.get("minutesIfPlays"))
            coverage = arm_coverage[name]
            coverage["cases"] += 1
            if trace.get("roleModelApplied"):
                coverage["roleApplied"] += 1
            if trace.get("closingApplied"):
                coverage["closingApplied"] += 1
            if name == "currentModel":
                current_projection = projection
            else:
                if current_projection is not None and projection != current_projection:
                    coverage["changedProjectionCases"] += 1
            if name in {"closingScenarios", "fastRoleAndClosing"}:
                closing_output = forecast_row.get("closingScenarios") or {}
                if closing_output.get("appliedToProjection"):
                    closing_applied[name] += 1
                if current_projection is not None and projection != current_projection:
                    closing_changed[name] += 1
        if result.get("currentModel") is None:
            exclusions["FORECAST_UNAVAILABLE"] += 1
            continue
        case_identifier = replay_origin.case_id(
            origin, day_text, pid, game_id)
        case_record = {
            "playerId": pid, "date": day_text, "gameId": game_id,
            "caseId": case_identifier, "origin": origin,
            "minutes": actual_minutes, "actualFpts": actual_fpts,
            "diagnosticFpts": diagnostic_fpts,
            "labelStatus": label.get("labelStatus"),
            "labelEligibility": label.get("labelEligibility"),
            "labelReasons": replay_labels.missing_label_reasons(label),
            "labelRevisionId": label.get("labelRevisionId"),
            "labelRevisionHash": label.get("labelRevisionHash"),
            "labelAvailableAt": label.get("labelAvailableAt"),
            "minutesAvailable": actual_minutes is not None,
            "fptsAvailable": actual_fpts is not None,
            **result,
            "provenance": {
                "caseId": case_identifier, "origin": origin,
                "knownDateBound": evidence.get("knownDateBound"),
                "scoringVersion": evidence.get("scoringVersion"),
                "modelVersion": evidence.get("modelVersion"),
                "seed": replay_origin.deployment_seed(pid),
                "seedRule": "deployment_default_player_seed_shared_across_arms",
                "arms": trace_by_arm,
                "targetLabel": replay_labels.label_public_view(label),
                "approximations": list(evidence.get("approximations") or []),
                "unavailable": list(evidence.get("unavailable") or []),
            },
        }
        cases.append(case_record)
        case_ledger.append({
            "caseId": case_identifier, "playerId": pid, "date": day_text,
            "gameId": game_id, "labelStatus": label.get("labelStatus"),
            "labelEligibility": label.get("labelEligibility"),
            "labelRevisionId": label.get("labelRevisionId"),
            "labelRevisionHash": label.get("labelRevisionHash"),
            "labelAvailableAt": label.get("labelAvailableAt"),
            "actualFpts": actual_fpts, "actualMinutes": actual_minutes,
            "diagnosticFpts": diagnostic_fpts,
            "forecastDrawSha256": draw_hashes,
            "seed": replay_origin.deployment_seed(pid),
        })
        if diagnostic_metrics:
            status_key = ("provisional" if label.get("labelStatus")
                          == replay_labels.LABEL_PROVISIONAL
                          else "legacy_diagnostic")
            diagnostic_rows[status_key].append({
                "playerId": pid, "date": day_text, "gameId": game_id,
                "labelStatus": label.get("labelStatus"),
                **diagnostic_metrics})

    # Raw histories are retained only for diagnostic closing decompositions
    # (not used by any forecast arm above).  They deliberately include the
    # graded block rows so closing_summary(cutoff=end_day) can summarize them;
    # no replay arm consumes these raw rows.
    raw_histories, _pace, _weights, _team_rows, _raw_events = _load(db)

    def _row_readiness(subset):
        statuses = defaultdict(int)
        for row in subset:
            statuses[str(row.get("labelStatus") or "unknown")] += 1
        return {
            "cases": len(subset),
            "authoritativeCases": sum(
                1 for row in subset
                if row.get("labelStatus") == replay_labels.LABEL_AUTHORITATIVE
                and row.get("actualFpts") is not None),
            "provisionalCases": statuses.get(
                replay_labels.LABEL_PROVISIONAL, 0),
            "legacyDiagnosticCases": statuses.get(
                replay_labels.LABEL_LEGACY_DIAGNOSTIC, 0),
            "pendingScoreCases": statuses.get(replay_labels.LABEL_PENDING, 0),
            "minutesCases": sum(
                1 for row in subset if row.get("minutesAvailable")),
            "fptsUnavailableCases": sum(
                1 for row in subset if not row.get("fptsAvailable")),
            "labelStatusCounts": dict(sorted(statuses.items())),
        }

    readiness = _row_readiness(cases)
    readiness["authoritativeFptsReady"] = bool(
        readiness["authoritativeCases"] > 0)
    readiness["reason"] = (
        None if readiness["authoritativeFptsReady"]
        else "NO_AUTHORITATIVE_FPTS_LABELS" if cases
        else "NO_ELIGIBLE_PLAYED_CASES")
    diagnostic_cohorts = {}
    for status_key, diag_subset in diagnostic_rows.items():
        models = {name: _aggregate(diag_subset, name) for name in MODEL_NAMES}
        paired = {
            name: _paired(diag_subset, "currentModel", name)
            for name in MODEL_NAMES[1:]
        }
        diagnostic_cohorts[status_key] = {
            "diagnosticOnly": True,
            "authoritative": False,
            "labelStatus": status_key,
            "n": len(diag_subset),
            "models": models,
            "pairedChangeVsCurrent": paired,
            "note": ("Separately reported diagnostic cohort; never enters "
                     "authoritative FPTS metrics, thresholds or release gates."),
        }
    outcome_exclusions = dict(sorted(outcome_exclusion_counts.items()))
    all_labels_counts = replay_labels.label_counts(all_labels)
    all_labels_counts["outcomeExclusions"] = outcome_exclusions
    all_labels_counts["identityExclusions"] = dict(sorted(identity_exclusions.items()))
    all_labels_counts["candidateExclusions"] = dict(sorted(candidate_exclusion_counts.items()))
    combined_exclusions = defaultdict(int, exclusions)
    for key, value in candidate_exclusion_counts.items():
        combined_exclusions[key] += int(value)
    for key, value in identity_exclusions.items():
        combined_exclusions[key] += int(value)
    availability_assumption = (
        "retrospective reconstruction: all origin-known history evidence and "
        "artifacts are resolved at the actual later observation origin while "
        "the date cutoff still excludes rows on or after the target date; not "
        "strict point-in-time for the target dates and not eligible for promotion"
        if retrospective else
        "chronological origin_for_day(target date) strict point-in-time")
    sample = {"cases": len(cases), "drawsPerForecast": draws,
              **_row_readiness(cases),
              "closingFeatureAppearancesInHistory": closing_rows,
              "closingFitAvailable": bool(closing_fit),
              "closingFitGames": (closing_fit or {}).get("trainingGames"),
              "closingEstimatesRefitPerOrigin": True,
              "hmmRefitPerOrigin": True,
              "closingFitOrigins": dict(sorted(closing_fit_origins.items())),
              "hmmFitOrigins": sorted(hmm_fit_origins),
              "closingAppliedCases": dict(sorted(closing_applied.items())),
              "closingChangedProjectionCases": dict(sorted(closing_changed.items())),
              "armApplicationCoverage": arm_coverage,
              "retrospectiveReconstruction": retrospective,
              "strictPointInTime": not retrospective,
              "observationOrigin": observation_origin_text,
              "availabilityAssumption": availability_assumption,
              "roleEventsForReplay": sum(len(v) for v in manual_events.values()),
              "exclusions": dict(sorted(combined_exclusions.items())),
              "identityExclusions": dict(sorted(identity_exclusions.items())),
              "outcomeExclusions": outcome_exclusions,
              "labelStatusCounts": readiness["labelStatusCounts"],
              "blockOrigin": start_origin,
              "blockKnownDateBound": block_evidence.get("knownDateBound"),
              "blockFitCutoff": fit_cutoff_text}
    report = {
        "roleFormVersion": form.FORM_VERSION,
        "hmmVersion": form.HMM_VERSION,
        "closingVersion": closing.CLOSING_VERSION,
        "modelVersion": VERSION,
        "labelContractVersion": replay_labels.CONTRACT_VERSION,
        "gradingCutoff": cutoff_meta,
        "sourceMode": "database",
        "diagnosticOnly": False,
        "outcomeSelection": {
            "condition": "conditional_on_verified_played_outcome_at_grading_cutoff",
            "authoritativeFptsRequires": "authoritative label status",
            "diagnosticProvisionalSeparate": True,
            "note": ("Retrospective matched-pair diagnostic conditional on "
                     "actual verified played outcomes; does not certify a "
                     "pregame opportunity cohort or prospective release coverage."),
        },
        "block": {"start": start_day.isoformat(), "end": end_day.isoformat()},
        "retrospectiveReconstruction": retrospective,
        "strictPointInTime": not retrospective,
        "observationOrigin": observation_origin_text,
        "availabilityAssumption": availability_assumption,
        "threshold": threshold,
        "tieRule": "FPTS > scoreToBeat",
        "sample": sample,
        "readiness": readiness,
        "labels": all_labels_counts,
        "diagnosticCohorts": diagnostic_cohorts,
        "caseLedger": case_ledger,
        "cohortRule": "before block; >=5 reconciled close games and >=20 close-window minutes; top quartile of close-window (FGA + .44*FTA) per minute",
        "cohortPlayers": sorted(cohort),
        "all": _summary(cases),
        "cohort": _summary([c for c in cases if c["playerId"] in cohort]),
        "focusPlayer": {
            "playerId": str(focus),
            "summary": _summary([c for c in cases if c["playerId"] == str(focus)]),
        },
        "closingDecomposition": {
            "focus": closing.closing_summary(raw_histories, str(focus), cutoff=end_day),
            "cohort": {
                pid: closing.closing_summary(raw_histories, pid, cutoff=end_day)
                for pid in sorted(cohort)
            },
        },
        "provenance": {
            "builderVersion": replay_origin.ORIGIN_VERSION,
            "blockOrigin": start_origin,
            "blockKnownDateBound": block_evidence.get("knownDateBound"),
            "blockFitCutoff": fit_cutoff_text,
            "labelContractVersion": replay_labels.CONTRACT_VERSION,
            "gradingCutoff": cutoff_meta,
            "sourceMode": "database",
            "diagnosticOnly": False,
            "outcomeSelection": "conditional retrospective cohort; verified played "
                                "outcome labels at declared grading cutoff",
            "blockModelProvenance": {
                kind: {key: value for key, value in item.items() if key != "selection"}
                for kind, item in (block_models.get("provenance") or {}).items()
                if isinstance(item, dict)
            },
            "blockApproximations": list(block_evidence.get("approximations") or []),
            "blockUnavailable": list(block_evidence.get("unavailable") or []),
            "perDate": {
                day: {
                    "origin": origin,
                    "knownDateBound": evidence.get("knownDateBound"),
                    "scoringVersion": evidence.get("scoringVersion"),
                    "calibration": ((evidence.get("calibration") or {}).get("source")
                                    if isinstance(evidence.get("calibration"), dict)
                                    else "unavailable"),
                    "approximations": list(evidence.get("approximations") or []),
                    "unavailable": list(evidence.get("unavailable") or []),
                }
                for day, (evidence, origin) in evidence_cache.items()
            },
            "note": "Role/closing/priors fitted on origin-known data strictly before "
                    "block start; each target date consumes only evidence active at "
                    "its chronological origin. Baseline currentModel and candidate arms "
                    "share scoring, context, calibration and forecast configuration; "
                    "only role and/or closing inputs are ablated.",
        },
    }
    report["releaseGate"] = release_gate(report)
    if retrospective:
        gate = report["releaseGate"]
        report["releaseGate"] = {
            **gate,
            "metricGatePassed": bool(gate.get("passed")),
            "passed": False,
            "promotedCandidate": None,
            "defaultModelChangedByReplay": False,
            "decision": "KEEP_DEFAULT_MODEL",
            "reason": ("RETROSPECTIVE_RECONSTRUCTION_NOT_ELIGIBLE_FOR_PROMOTION"),
            "promotionEligible": False,
            "retrospectiveReconstruction": True,
            "availabilityAssumption": availability_assumption,
        }
    return report


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--db", type=Path, default=service.DEFAULT_DB)
    parser.add_argument("--start", required=True)
    parser.add_argument("--end", required=True)
    parser.add_argument("--threshold", type=float, default=22.0)
    parser.add_argument("--max-cases", type=int, default=120)
    parser.add_argument("--draws", type=int, default=120)
    parser.add_argument("--focus-player", default="1627750")
    parser.add_argument(
        "--observation-origin",
        help="Optional explicit UTC observation origin for a labelled retrospective "
             "reconstruction replay (not strict point-in-time; never promotes)")
    parser.add_argument("--league", help="Scoped league ID")
    parser.add_argument("--season", help="Scoped season label")
    parser.add_argument("--roster", help="Optional scoped roster id")
    parser.add_argument(
        "--grading-cutoff", default=None,
        help="Declared UTC grading cutoff for actual outcome labels "
             "(default: evaluation wall clock recorded in report)")
    args = parser.parse_args(argv)
    if not math.isfinite(args.threshold):
        raise ValueError("threshold must be finite")
    db = service.connect_readonly(args.db)
    try:
        report = replay(db, start=args.start, end=args.end, threshold=args.threshold,
                        max_cases=args.max_cases, focus=args.focus_player,
                        draws=args.draws, observation_origin=args.observation_origin,
                        league=args.league, season=args.season, roster=args.roster,
                        grading_cutoff=args.grading_cutoff)
    finally:
        db.close()
    print(json.dumps(report, indent=2, default=str))


if __name__ == "__main__":
    main()
