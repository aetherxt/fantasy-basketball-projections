"""Saved-revision evidence adapter and diagnostic lead-time replay.

The saved-revision adapter reads task 2/9 snapshots and compact scorecard
inputs through the scorecard revision loader, preserves each revision's
issue-time lead/bucket and scoring version, and grades against point-in-time
outcomes.  Task 5's corrected shared origin builder is absent from this frozen
track, so the diagnostic historical reconstruction here is explicitly
non-authoritative and can never activate a production calibration.
"""
from __future__ import annotations

import hashlib
import json
import math
import sqlite3
from collections import Counter, defaultdict
from datetime import date, datetime, time as dt_time, timedelta, timezone
from pathlib import Path

import numpy as np

from . import lead_calibration as lc
from . import schedule as schedule_model
from . import service, sources
from .calibration import GRID, pit, score_thresholds, weighted_draws
from .model import VERSION, make_profile, samples, score, scoring_version


def _canonical(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def _timestamp(value):
    if value is None or (isinstance(value, str) and not value.strip()):
        return None
    return schedule_model.parse_timestamp(value, "timestamp")


def _known_by(known_from, stamp):
    if not known_from:
        return True
    parsed = _timestamp(known_from)
    return parsed is not None and parsed <= stamp


def _appearance_row_at(db, game, player, known_by=None):
    """Current final row or the row known at ``known_by`` (including revisions)."""
    if known_by is None:
        row = db.execute("SELECT body FROM appearances WHERE game=? AND player=?",
                         (str(game), str(player))).fetchone()
        return service.unpack(row[0]) if row else None
    stamp = _timestamp(known_by)
    if stamp is None:
        raise ValueError("known_by needs an explicit timezone")
    candidates = []
    row = db.execute("SELECT body,known_from FROM appearances WHERE game=? AND player=?",
                     (str(game), str(player))).fetchone()
    if row and _known_by(row[1], stamp):
        candidates.append((row[1] or "", service.unpack(row[0])))
    for body, known_from, known_until in db.execute(
            """SELECT body,known_from,known_until FROM appearance_revisions
               WHERE game=? AND player=?""", (str(game), str(player))):
        if not _known_by(known_from, stamp):
            continue
        until = _timestamp(known_until)
        if until is None or until > stamp:
            candidates.append((known_from or "", service.unpack(body)))

    def key(item):
        return _timestamp(item[0]).timestamp() if item[0] else float("-inf")

    return max(candidates, key=key)[1] if candidates else None


def _outcome_key(league, player, game, scoring, model):
    return f"{league}|{player}|{game}|{scoring}|{model}"


def _select_one_per_bucket(cases):
    selected = {}
    for case in cases:
        key = (case["outcomeKey"], case.get("bucket"))
        previous = selected.get(key)
        if previous is None:
            selected[key] = case
            continue
        new_issued = _timestamp(case.get("issuedAt"))
        old_issued = _timestamp(previous.get("issuedAt"))
        new_stamp = new_issued.timestamp() if new_issued else float("-inf")
        old_stamp = old_issued.timestamp() if old_issued else float("-inf")
        new_forecast = str(case.get("forecastId") or case.get("issuedAt") or "")
        old_forecast = str(previous.get("forecastId") or previous.get("issuedAt") or "")
        if (new_stamp, ) > (old_stamp, ) or (
                new_stamp == old_stamp and new_forecast < old_forecast):
            selected[key] = case
    return list(selected.values())


def collect_saved_revisions(db, league, *, scoring_version_filter=None, model_version_filter=None,
                            roster=None, outcome_known_by=None, grading_as_of=None,
                            outcome_date_from=None, outcome_date_to=None):
    """Build lead-calibration cases from saved snapshots and compact inputs.

    Every revision is selected by its issue-time timing and scoring version.
    Official status-zero, unavailable, expired, non-played, invalid-lead and
    unresolved/unknown-timing evidence is counted and excluded from maps.
    """
    from .scorecard import (_all_revisions, _publication_availability_exclusion)

    revisions = _all_revisions(db, str(league), roster)
    counts = Counter()
    status_counts = {"revisionIssueTiming": Counter(), "revisionGradingTiming": Counter()}
    cases = []
    excluded_by_timing = Counter()
    bucket_rows_all = Counter()
    for revision in revisions:
        scoring = revision.get("scoringVersion")
        model = revision.get("modelVersion")
        if scoring_version_filter is not None and scoring != scoring_version_filter:
            continue
        if model_version_filter is not None and model != model_version_filter:
            continue
        counts["revisionsConsidered"] += 1
        basis = revision.get("forecastBasis")
        if basis == "official_status_zero":
            counts["officialStatusZeroExcluded"] += 1
            continue
        if basis != "assumes_playing":
            counts["unavailableForecastExcluded"] += 1
            continue
        # D12: a revision first durably published at/after tipoff is never a
        # pretip saved-revision case even if its model cutoff preceded tipoff.
        publication_reason = _publication_availability_exclusion(revision)
        if publication_reason:
            counts["latePublicationExcluded"] += 1
            excluded_by_timing[publication_reason] += 1
            continue
        if revision.get("drawsExpired") or not revision.get("draws"):
            counts["expiredDrawsExcluded"] += 1
            continue
        draws = np.asarray(revision["draws"], dtype=float)
        if not len(draws) or not np.isfinite(draws).all():
            counts["invalidDrawsExcluded"] += 1
            continue
        issued_raw = revision.get("issuedAt")
        try:
            issued = _timestamp(issued_raw)
        except ValueError:
            counts["invalidTimestampExcluded"] += 1
            continue
        if issued is None:
            counts["invalidTimestampExcluded"] += 1
            continue
        issued_text = issued.isoformat()
        game = str(revision["game"])
        player = str(revision["player"])
        saved = {
            "date": revision.get("savedDate", revision.get("date")),
            "week": revision.get("savedWeek", revision.get("week")),
            "tipoff": revision.get("savedTipoff", revision.get("tipoff")),
            "weekAssignmentSource": revision.get("weekAssignmentSource"),
            "weekAssignmentVerified": bool(revision.get("weekAssignmentVerified", False)),
        }
        try:
            timing = lc.resolve_grading_timing(
                db, str(league), game, issued_text, saved=saved, as_of=grading_as_of)
        except ValueError:
            counts["invalidTimestampExcluded"] += 1
            continue
        issue_timing = timing["issue"]
        grading_timing = timing["grading"]
        stored_lead = revision.get("leadHoursField")
        stored_bucket = revision.get("leadBucket")
        if stored_lead is not None and stored_bucket in lc.BUCKET_BY_KEY:
            try:
                stored_float = float(stored_lead)
            except (TypeError, ValueError):
                stored_float = None
            if (stored_float is not None and math.isfinite(stored_float)
                    and stored_float > 0
                    and lc.lead_bucket(stored_float) == stored_bucket):
                issue_timing = {
                    **issue_timing,
                    "leadHours": round(stored_float, 6),
                    "leadBucket": stored_bucket,
                    "storedIssueTiming": True,
                }
        status_counts["revisionIssueTiming"][issue_timing["timingStatus"]] += 1
        status_counts["revisionGradingTiming"][grading_timing["timingStatus"]] += 1
        if issue_timing["timingStatus"] in {"unknown", "unresolved"}:
            excluded_by_timing[issue_timing["timingStatus"]] += 1
            counts["missingOrUnresolvedIssueTipoffExcluded"] += 1
            continue
        lead = issue_timing.get("leadHours")
        bucket = issue_timing.get("leadBucket")
        if lead is None or lead <= 0 or bucket is None:
            counts["invalidLeadExcluded"] += 1
            continue
        if grading_timing["timingStatus"] in {"unknown", "unresolved"}:
            excluded_by_timing[grading_timing["timingStatus"]] += 1
            counts["missingOrUnresolvedGradingTipoffExcluded"] += 1
            continue
        appearance = _appearance_row_at(db, game, player, outcome_known_by)
        if appearance is None:
            counts["unmatchedFinals"] += 1
            continue
        if appearance.get("min", 0) <= 0:
            counts["nonAppearancesExcluded"] += 1
            continue
        outcome_date = str(appearance.get("date") or grading_timing.get("date") or saved.get("date"))
        if outcome_date_from and outcome_date < outcome_date_from:
            counts["outsideOutcomeWindowExcluded"] += 1
            continue
        if outcome_date_to and outcome_date > outcome_date_to:
            counts["outsideOutcomeWindowExcluded"] += 1
            continue
        weights = revision.get("scoringWeights") or {}
        realized = float(score(appearance, weights))
        outcome_key = _outcome_key(league, player, game, scoring, model)
        jitter_text = f"{outcome_key}|{issued_text}|{revision.get('forecastId') or ''}"
        jitter = int(hashlib.sha256(jitter_text.encode()).hexdigest()[:8], 16) / 2**32
        sorted_draws = np.sort(draws)
        availability = revision.get("publicationAvailability") or {}
        publication_verified = bool(availability.get("availabilityVerified"))
        case = {
            "outcomeKey": outcome_key,
            "league": str(league), "roster": str(revision.get("roster")),
            "player": player, "game": game,
            "scoringVersion": scoring, "modelVersion": model,
            "scoringWeights": weights,
            "forecastId": revision.get("forecastId"),
            "issuedAt": issued_text, "origin": issued_text,
            "publishedAt": availability.get("publishedAt"),
            "availableAt": availability.get("availableAt"),
            "availabilityBasis": availability.get("availabilityBasis"),
            "publicationAvailabilityVerified": publication_verified,
            "strictProspectiveAvailabilityEligible": bool(
                availability.get("strictProspectiveEligible")),
            "publicationAvailability": dict(availability),
            "tipoff": issue_timing.get("tipoff"),
            "leadHours": float(lead), "bucket": bucket,
            "issueLeadHours": float(lead), "issueLeadBucket": bucket,
            "gradingTipoff": grading_timing.get("tipoff"),
            "gradingLeadHours": grading_timing.get("leadHours"),
            "gradingLeadBucket": grading_timing.get("leadBucket"),
            "timingStatus": grading_timing["timingStatus"],
            "issueTimingStatus": issue_timing["timingStatus"],
            "calibrationVersion": revision.get("calibrationVersion"),
            "calibrationFallbackStatus": revision.get("calibrationFallbackStatus"),
            "calibrationFallbackReason": revision.get("calibrationFallbackReason"),
            "calibrationSampleSizes": revision.get("calibrationSampleSizes"),
            "timingVerified": grading_timing["timingStatus"] == "verified_actual",
            "scheduledFallback": grading_timing["timingStatus"] == "scheduled_fallback",
            "scheduleRevisionId": issue_timing.get("scheduleRevisionId"),
            "gradingScheduleRevisionId": grading_timing.get("scheduleRevisionId"),
            "timingChangedBucket": issue_timing.get("leadBucket") != grading_timing.get("leadBucket"),
            "date": outcome_date,
            "week": grading_timing.get("week") if grading_timing.get("week") is not None else saved.get("week"),
            "actual": realized,
            "draws": [float(value) for value in draws],
            "pit": float(pit(sorted_draws, realized, jitter)),
            "pitJitter": float(jitter),
            "forecastBasis": basis,
            "source": revision.get("source"),
        }
        cases.append(case)
        bucket_rows_all[bucket] += 1
    selected = _select_one_per_bucket(cases)
    outcome_buckets = defaultdict(set)
    outcome_rows = Counter()
    for case in selected:
        outcome_buckets[case["outcomeKey"]].add(case["bucket"])
        outcome_rows[case["outcomeKey"]] += 1
    counts["repeatedOutcomesAcrossBuckets"] = sum(
        1 for buckets in outcome_buckets.values() if len(buckets) > 1)
    counts["selectedRows"] = len(selected)
    counts["selectedUniqueOutcomes"] = len(outcome_buckets)
    timing = timing_summary(selected)
    timing["allEligibleRows"] = dict(bucket_rows_all)
    timing["revisionIssueTimingCounts"] = dict(status_counts["revisionIssueTiming"])
    timing["revisionGradingTimingCounts"] = dict(status_counts["revisionGradingTiming"])
    timing["excludedByTiming"] = dict(excluded_by_timing)
    calibration_versions = Counter(
        str(row.get("calibrationVersion") or "unknown") for row in selected)
    calibration_fallback_statuses = Counter(
        str(row.get("calibrationFallbackStatus") or "unknown") for row in selected)
    return {
        "cases": cases,
        "selectedCases": selected,
        "counts": dict(counts),
        "timingCoverage": timing,
        "buckets": {key: sum(1 for row in selected if row["bucket"] == key)
                    for key in lc.BUCKET_BY_KEY},
        "effectiveCalibrationVersions": dict(calibration_versions),
        "calibrationFallbackStatuses": dict(calibration_fallback_statuses),
    }


def timing_summary(cases):
    overall_counts = Counter(row.get("timingStatus") or "unknown" for row in cases)
    buckets = {}
    coverage_buckets = {}
    for bucket in lc.LEAD_BUCKETS:
        key = bucket["key"]
        subset = [row for row in cases if row.get("bucket") == key]
        counts = Counter(row.get("timingStatus") or "unknown" for row in subset)
        buckets[key] = {
            "cases": len(subset),
            "verifiedActual": counts.get("verified_actual", 0),
            "scheduledFallback": counts.get("scheduled_fallback", 0),
            "unknown": counts.get("unknown", 0),
            "unresolved": counts.get("unresolved", 0),
        }
        coverage_buckets[key] = (counts.get("verified_actual", 0) / len(subset)) if subset else 0.0
    total = len(cases)
    return {
        "selectedCases": total,
        "verifiedActual": overall_counts.get("verified_actual", 0),
        "scheduledFallback": overall_counts.get("scheduled_fallback", 0),
        "unknown": overall_counts.get("unknown", 0),
        "unresolved": overall_counts.get("unresolved", 0),
        "overallVerifiedCoverage": (overall_counts.get("verified_actual", 0) / total) if total else 0.0,
        "verifiedCoverage": {
            "overall": (overall_counts.get("verified_actual", 0) / total) if total else 0.0,
            "buckets": coverage_buckets,
        },
        "buckets": buckets,
    }


def thresholds_from_fit(cases):
    """Thresholds frozen from fit-date outcomes only; default 22.0 if empty."""
    seen = {}
    for case in cases:
        seen.setdefault(case["outcomeKey"], float(case["actual"]))
    values = [seen[key] for key in sorted(seen)]
    thresholds = score_thresholds(values) or [22.0]
    return thresholds


def prospective_date_splits(cases):
    """Split by actual outcome dates (whole date blocks) at 60/20/20 game IDs."""
    by_date = defaultdict(list)
    for case in cases:
        by_date[str(case["date"])].append(case)
    dates = sorted(by_date)
    per_date = {day: len({str(row["game"]) for row in by_date[day]}) for day in dates}
    total = sum(per_date.values())
    fit_target, tune_target = total * 0.60, total * 0.80
    manifest = {}
    cumulative = 0
    for day in dates:
        if cumulative < fit_target:
            split = "fit"
        elif cumulative < tune_target:
            split = "tune"
        else:
            split = "holdout"
        manifest[day] = split
        cumulative += per_date[day]
    output = {name: [row for day in dates if manifest[day] == name for row in by_date[day]]
              for name in ("fit", "tune", "holdout")}
    games = {name: {str(row["game"]) for row in rows} for name, rows in output.items()}
    dates_by_split = {name: sorted({str(row["date"]) for row in rows})
                      for name, rows in output.items()}
    game_overlap = {
        "fitTune": len(games["fit"] & games["tune"]),
        "fitHoldout": len(games["fit"] & games["holdout"]),
        "tuneHoldout": len(games["tune"] & games["holdout"]),
    }
    return {
        "fit": output["fit"], "tune": output["tune"], "holdout": output["holdout"],
        "manifest": manifest, "dates": dates_by_split,
        "eligibleGameIdsPerDate": per_date, "gameIdOverlap": game_overlap,
        "disjointGameIds": not any(game_overlap.values()),
    }


def _seed_int(text):
    return int(hashlib.sha256(text.encode()).hexdigest()[:16], 16)


def _schedule_from_store(db):
    row = db.execute("SELECT body FROM inputs WHERE name='schedule'").fetchone()
    if not row:
        raise LookupError("saved schedule input is required for diagnostic replay")
    raw = service.unpack(row[0])
    payload = raw[0] if isinstance(raw, list) and raw else raw
    parsed = schedule_model.parse_nba_schedule(payload)
    games = {}
    for game in parsed.get("games") or []:
        game_id = str(game.get("gameId"))
        tipoff = game.get("scheduledTipoff") or game.get("tipoff") or game.get("verifiedTipoff")
        if game_id and tipoff:
            games[game_id] = {
                **game,
                "tipoff": schedule_model.utc_text(tipoff, "tipoff"),
                "scheduledTipoff": schedule_model.utc_text(
                    game.get("scheduledTipoff") or game.get("tipoff") or tipoff, "tipoff"),
            }
    return parsed, games


def _latest_scoring(db, *, league=None, season=None, roster=None):
    from . import replay_origin
    try:
        index = replay_origin.EvidenceIndex(db)
        selection = index.select_snapshot_at(
            None, league=league, season=season, roster=roster,
            purpose="lead_diagnostic_scoring", require_scoring=True,
            allow_future=True)
    except Exception:
        selection = {"available": False, "reason": "SNAPSHOT_INDEX_UNAVAILABLE",
                     "provenance": {}, "record": None}
    if not selection.get("available"):
        if selection.get("reason") in (
                "NO_SNAPSHOT_AVAILABLE", "NO_SNAPSHOT_KNOWN_AT_ORIGIN"):
            raise LookupError(
                "at least one saved snapshot is required for league scoring weights")
        raise LookupError(
            "no scoped saved snapshot scoring configuration: "
            f"{selection.get('reason')}")
    snapshot = selection["snapshot"].get("body") or {}
    record = selection.get("record") or {}
    scoring = record.get("scoring") or {}
    weights = snapshot.get("scoringWeights") or {}
    if not weights or not scoring:
        raise ValueError("latest snapshot has no scoring weights")
    provenance = selection.get("provenance") or {}
    return {
        "weights": {str(key): float(value) for key, value in weights.items()},
        "scoringVersion": (snapshot.get("scoringVersion")
                           or scoring.get("computedVersion")
                           or scoring_version(weights)),
        "sourceIssuedAt": (snapshot.get("issuedAt")
                           or selection["snapshot"].get("issued")),
        "sourceSnapshotModelVersion": snapshot.get("modelVersion"),
        "scoringProvenance": {
            **provenance,
            "source": "latest_snapshot_display_only",
            "strictPointInTime": False,
            "scoringVersion": scoring.get("computedVersion"),
            "scoringWeightsSha256": scoring.get("weightsHash"),
            "scoringSourceClass": provenance.get("scoringSourceClass"),
            "scoringSourceIdentity": provenance.get("scoringSourceIdentity"),
            "scoringAvailability": provenance.get("scoringAvailability"),
            "scoringObservedAt": provenance.get("scoringObservedAt"),
            "scoringSourceVerified": False,
            "configurationClass": "explicit_display_scoring_snapshot",
        },
    }


def build_lead_fit_ledger(db, league, **kwargs):
    """Canonical C13 saved-revision lead-fit ledger (delegates to evidence)."""
    from . import lead_fit_evidence
    return lead_fit_evidence.build_lead_fit_ledger_from_db(db, league, **kwargs)


def diagnostic_replay(db_path, *, league=None, season=None, roster=None,
                      max_per_date=8, draws=96,
                      offsets=(24.0, 72.0, 168.0),
                      fit_through="2026-11-15", tune_start="2026-11-16",
                      tune_end="2026-11-30", holdout_start="2026-12-01",
                      holdout_end="2026-12-15",
                      outcome_window=("2026-10-20", "2026-12-15"),
                      bootstrap_resamples=lc.BOOTSTRAP_RESAMPLES,
                      model_version="quarter-core-diagnostic"):
    """Predeclared diagnostic historical replay (non-authoritative).

    Uses only point-in-time appearance rows/revisions known at each reconstructed
    origin, whole quarter-simulator lines, fit/tune/holdout date splits, and
    scheduled tipoffs from the saved schedule input.  The result cannot pass the
    production authority/verified-timing gate and never activates a candidate.
    """
    db = sqlite3.connect(f"file:{Path(db_path).resolve()}?mode=ro", uri=True)
    try:
        scoring = _latest_scoring(db, league=league, season=season,
                                  roster=roster)
        weights = scoring["weights"]
        scoring_ver = scoring["scoringVersion"]
        parsed_schedule, schedule_games = _schedule_from_store(db)
        played = []
        for (body,) in db.execute(
                "SELECT body FROM appearances WHERE date>=? AND date<=?",
                (outcome_window[0], outcome_window[1])):
            row = service.unpack(body)
            game_id = str(row.get("game") or "")
            if row.get("min", 0) <= 0 or game_id not in schedule_games:
                continue
            if not str(row.get("date") or "").startswith(("2026-10-", "2026-11-", "2026-12-")):
                continue
            played.append(row)
        by_date = defaultdict(list)
        for row in played:
            by_date[str(row["date"])].append(row)
        selected_outcomes = []
        per_date_counts = {}
        for day in sorted(by_date):
            ranked = sorted(by_date[day], key=lambda row: hashlib.sha256(
                f"lead-calibration-v1:{row['game']}:{row['player']}".encode()).hexdigest())
            chosen = ranked[:max_per_date]
            per_date_counts[day] = len(chosen)
            selected_outcomes.extend(chosen)

        cases = []
        excluded = Counter()
        for outcome in selected_outcomes:
            game_id = str(outcome["game"])
            player = str(outcome["player"])
            game_info = schedule_games[game_id]
            target_date = str(outcome["date"])
            tipoff = schedule_model.parse_timestamp(game_info["scheduledTipoff"], "tipoff")
            target_day = date.fromisoformat(target_date)
            team = outcome.get("team") or next(
                (row.get("team") for row in reversed(list(by_date[target_date]))
                 if str(row.get("player")) == player and row.get("team")), None)
            if not tipoff or not team:
                excluded["missingTipoffOrTeam"] += 1
                continue
            actual = float(score(outcome, weights))
            for offset in offsets:
                issued = tipoff - timedelta(hours=float(offset))
                issued_text = issued.isoformat()
                origin_et_day = issued.astimezone(sources.ET).date()
                cutoff_date = origin_et_day - timedelta(days=1)
                cutoff = cutoff_date.isoformat()
                history = service._known_player_rows(db, player, cutoff_date, issued_text)
                profile = make_profile(history, team, target_day)
                if profile is None:
                    excluded["unavailableProfile"] += 1
                    continue
                case_seed = _seed_int(
                    f"lead-calibration-diagnostic-v1:{game_id}:{player}:{float(offset):g}")
                lines = samples(profile, case_seed, int(draws), mode="quarter")
                raw = [float(score(line, weights)) for line in lines]
                sorted_raw = np.sort(raw)
                jitter = _seed_int(
                    f"lead-calibration-diagnostic-pit-v1:{game_id}:{player}:{float(offset):g}") / 2**32
                outcome_key = _outcome_key(
                    league if league is not None else "diagnostic", player, game_id,
                    scoring_ver, model_version)
                bucket = lc.lead_bucket(float(offset))
                case = {
                    "outcomeKey": outcome_key,
                    "player": player, "game": game_id,
                    "league": league if league is not None else "diagnostic",
                    "date": target_date, "week": game_info.get("week"),
                    "scoringVersion": scoring_ver, "modelVersion": model_version,
                    "scoringWeights": weights,
                    "issuedAt": issued_text, "origin": issued_text,
                    "tipoff": tipoff.isoformat(),
                    "leadHours": float(offset), "bucket": bucket,
                    "timingStatus": "scheduled_fallback", "timingVerified": False,
                    "issueTimingStatus": "scheduled_fallback",
                    "source": "diagnostic_quarter_core",
                    "actual": actual,
                    "draws": raw,
                    "lines": lines,
                    "pit": float(pit(sorted_raw, actual, jitter)),
                    "pitJitter": float(jitter),
                    "forecastBasis": "assumes_playing",
                    "samplingHistoryThrough": cutoff,
                }
                cases.append(case)
        selected = _select_one_per_bucket(cases)
        fit_cases = [row for row in selected if row["date"] <= fit_through]
        tune_cases_all = [row for row in selected if tune_start <= row["date"] <= tune_end]
        holdout_cases = [row for row in selected if holdout_start <= row["date"] <= holdout_end]
        thresholds = thresholds_from_fit(fit_cases)
        available_at = f"{tune_start}T00:00:00+00:00"
        available_at_holdout = f"{holdout_start}T00:00:00+00:00"
        available_at_tune = available_at
        available_dt = _timestamp(available_at_tune)
        # Causality: a map fitted through the last fit date is only available
        # after that cutoff.  Tune rows issued before availability are counted
        # and excluded rather than scored with a future calibration artifact.
        tune_cases = [row for row in tune_cases_all
                      if _timestamp(row["origin"]) >= available_dt]
        tune_cases_before_availability = len(tune_cases_all) - len(tune_cases)
        diagnostic_metadata = {
            "diagnosticOnly": True,
            "authoritative": False,
            "notForProduction": True,
            "replay": "historical_quarter_core_without_task5_origin_builder",
            "verifiedTimingMinimumEnforced": True,
            "unverifiedTimingUsedForDiagnosticSensitivityOnly": True,
        }
        for case in selected:
            case["effectiveModelVersion"] = model_version
            case["calibrationVersion"] = None
            case["calibrationFallbackStatus"] = "diagnostic_pooled_baseline"
        strict_artifact = lc.fit_lead_artifact(
            fit_cases, model_version=model_version, scoring_version=scoring_ver,
            fit_cutoff=fit_through, available_at=available_at_tune,
            active=False, metadata=diagnostic_metadata, diagnostic_mode=True)
        diagnostic_pooled_version = lc.pooled_calibration_version({
            "modelVersion": model_version,
            "through": fit_through,
            "method": "diagnostic_pooled_rank_map_v1",
            "cdf": strict_artifact["pooledCdf"],
        })
        for case in selected:
            case["effectiveCalibrationVersion"] = diagnostic_pooled_version
        strict_buckets = {
            key: {
                "source": entry["source"],
                "fitSupported": entry["fitSupported"],
                "verifiedTimingSupported": entry["verifiedTimingSupported"],
                "fallbackReason": entry["fallbackReason"],
                "sampleSizes": entry["sampleSizes"],
            } for key, entry in strict_artifact["buckets"].items()
        }
        strict_tuning = lc.tune_lead_calibration(
            fit_cases, tune_cases, model_version=model_version,
            scoring_version=scoring_ver, fit_cutoff=fit_through,
            available_at=available_at_tune, thresholds=thresholds,
            allow_unverified_timing=False, metadata=diagnostic_metadata,
            diagnostic_mode=True, evaluation_cutoff=tune_end)

        # Secondary diagnostic sensitivity arm: buckets that pass fit support
        # may use their candidate map through the explicitly diagnostic-only
        # unverified-timing path.  The predeclared verified-timing minimum
        # (MIN_BUCKET_VERIFIED_CASES) is still enforced, so every bucket keeps
        # supported=False/UNVERIFIED_LEAD_TIMING and this arm can never be a
        # production candidate; the strict arm above is the only release path.
        research_tuning = lc.tune_lead_calibration(
            fit_cases, tune_cases, model_version=model_version,
            scoring_version=scoring_ver, fit_cutoff=fit_through,
            available_at=available_at_tune, thresholds=thresholds,
            allow_unverified_timing=True, metadata=diagnostic_metadata,
            diagnostic_mode=True, evaluation_cutoff=tune_end)
        selected_tuning = research_tuning["selected"]
        research_artifact = selected_tuning["artifact"]
        # The artifact was fitted with active=True for candidates and active=False
        # for the pooled baseline.  It is never mutated after versioning and
        # never enters the store or production forecast path.  Only a tuning
        # selection of mode=lead_specific may apply the diagnostic-only maps.
        research_eval_artifact = research_artifact
        diagnostic_candidate_enabled = selected_tuning["mode"] == "lead_specific"
        pooled_cdf = strict_artifact["pooledCdf"]
        holdout_compare = lc.compare_arms(
            holdout_cases, pooled_cdf,
            lambda case: lc.select_diagnostic_calibration(
                research_eval_artifact, lead_hours_value=case["leadHours"],
                pooled_cdf=pooled_cdf, model_version=model_version,
                scoring_version=scoring_ver, issued_at=case["origin"],
                target_date=case["date"], active=diagnostic_candidate_enabled,
                allow_unverified_timing=True),
            thresholds=thresholds, scoring_version=scoring_ver,
            model_version=model_version, resamples=bootstrap_resamples)
        tune_compare = lc.compare_arms(
            tune_cases, pooled_cdf,
            lambda case: lc.select_diagnostic_calibration(
                research_eval_artifact, lead_hours_value=case["leadHours"],
                pooled_cdf=pooled_cdf, model_version=model_version,
                scoring_version=scoring_ver, issued_at=case["origin"],
                target_date=case["date"], active=diagnostic_candidate_enabled,
                allow_unverified_timing=True),
            thresholds=thresholds, scoring_version=scoring_ver,
            model_version=model_version, resamples=bootstrap_resamples)
        holdout_timing = timing_summary(holdout_cases)
        holdout_buckets = {key: sum(1 for row in holdout_cases if row["bucket"] == key)
                           for key in lc.BUCKET_BY_KEY}
        holdout_dates = sorted({row["date"] for row in holdout_cases})
        holdout_weeks = sorted({row["week"] for row in holdout_cases
                                if row.get("week") is not None})
        supported_buckets = [key for key, entry in research_eval_artifact["buckets"].items()
                             if entry.get("supported")]
        diagnostic_fit_supported_buckets = [
            key for key, entry in research_eval_artifact["buckets"].items()
            if entry.get("fitSupported")]
        sparse_buckets = [key for key in lc.BUCKET_BY_KEY if key not in supported_buckets]
        diagnostic_candidate_on_unverified = (
            diagnostic_candidate_enabled
            and bool(diagnostic_fit_supported_buckets)
            and any(row["bucket"] in diagnostic_fit_supported_buckets
                    and row["bucket"] not in supported_buckets
                    for row in holdout_cases))
        artifact_validation_holdout = lc.validate_artifact(
            research_eval_artifact, model_version=model_version,
            scoring_version=scoring_ver, origin=available_at_holdout)
        provenance = {
            "authoritativeSavedProspectiveHoldout": False,
            "untouchedHoldout": False,
            "fitCutoffStrictlyBeforeHoldout": fit_through < holdout_start,
            "artifactKeysAndCutoffValid": bool(artifact_validation_holdout["valid"]),
            "noTuningOnHoldout": True,
            "task5CorrectedReplayHarness": False,
            "diagnosticFitSupportedBuckets": diagnostic_fit_supported_buckets,
            "verifiedTimingMinimumEnforced": True,
            "holdoutCases": len(holdout_cases),
            "holdoutCasesByBucket": holdout_buckets,
            "holdoutDates": holdout_dates,
            "holdoutWeeks": holdout_weeks,
            "caseSelectionDesign": "deterministic max 8 played outcomes/date across 3 horizons",
        }
        gate = lc.release_gate(
            holdout_compare["pooled"], holdout_compare["candidate"],
            holdout_compare["pairedDifference"], provenance=provenance,
            timing_coverage=holdout_timing["verifiedCoverage"],
            supported_buckets=supported_buckets, sparse_buckets=sparse_buckets,
            candidate_applied_to_sparse=diagnostic_candidate_on_unverified,
            artifact_validation=artifact_validation_holdout)

        def strip_cases(evaluation):
            return {key: value for key, value in evaluation.items() if key != "cases"}

        return {
            "status": "diagnostic_non_authoritative",
            "productionCandidateActivated": False,
            "modelVersion": model_version,
            "productionModelVersion": VERSION,
            "scoringVersion": scoring_ver,
            "scoringWeightsSource": scoring,
            "scoringProvenance": scoring.get("scoringProvenance"),
            "scheduleSource": {
                "season": parsed_schedule.get("season"),
                "games": len(schedule_games),
                "source": parsed_schedule.get("source"),
                "timingStatus": "scheduled_fallback",
            },
            "replayDesign": {
                "outcomeWindow": list(outcome_window),
                "fitThrough": fit_through,
                "tuneStart": tune_start, "tuneEnd": tune_end,
                "holdoutStart": holdout_start, "holdoutEnd": holdout_end,
                "maxOutcomesPerDate": int(max_per_date),
                "draws": int(draws),
                "offsetsHours": [float(value) for value in offsets],
                "selectedOutcomes": len(selected_outcomes),
                "perDateSelectedCounts": per_date_counts,
                "bucketCases": {key: sum(1 for row in selected if row["bucket"] == key)
                                for key in lc.BUCKET_BY_KEY},
                "caseCounts": {
                    "fit": len(fit_cases), "tune": len(tune_cases),
                    "tuneBeforeArtifactAvailabilityExcluded": tune_cases_before_availability,
                    "holdout": len(holdout_cases),
                },
                "distinctOutcomes": {
                    "fit": len({row["outcomeKey"] for row in fit_cases}),
                    "tune": len({row["outcomeKey"] for row in tune_cases}),
                    "holdout": len({row["outcomeKey"] for row in holdout_cases}),
                },
                "excluded": dict(excluded),
                "thresholds": thresholds,
                "thresholdSource": "fit-date actual FPTS quantiles .50/.75/.85/.90",
                "artifactAvailableAtTune": available_at_tune,
                "artifactAvailableAtHoldout": available_at_holdout,
                "diagnosticPooledCalibrationVersion": diagnostic_pooled_version,
                "diagnosticCandidateEnabled": diagnostic_candidate_enabled,
                "effectiveCalibrationVersions": {
                    "pooledBaseline": diagnostic_pooled_version,
                    "diagnosticCandidate": (research_eval_artifact["calibrationVersion"]
                                            if diagnostic_candidate_enabled else None),
                    "diagnosticArtifactVersion": research_eval_artifact["calibrationVersion"],
                    "productionActivated": None,
                },
                "effectiveModelVersion": model_version,
            },
            "timingCoverage": {
                "fit": timing_summary(fit_cases),
                "tune": timing_summary(tune_cases),
                "holdout": holdout_timing,
            },
            "strictPredeclaredArm": {
                "artifactBuckets": strict_buckets,
                "tuningSelectedMode": strict_tuning["selected"]["mode"],
                "tuningSelectedReason": strict_tuning["selected"]["reason"],
                "note": ("default verified-timing minimum makes every bucket use explicit pooled "
                         "fallback because this store has no verified actual tipoffs "
                         "(fit-sparse buckets report SPARSE_BUCKET; fit-supported buckets report "
                         "UNVERIFIED_LEAD_TIMING)"),
            },
            "diagnosticResearchArm": {
                "diagnosticCandidateEnabled": diagnostic_candidate_enabled,
                "label": ("NOT AN APPLICABLE CANDIDATE: scheduled-fallback-only diagnostic "
                          "sensitivity arm; fit-supported buckets use diagnostic-only maps while "
                          "the predeclared verified-timing minimum still blocks support"),
                "tuningSelectedMode": selected_tuning["mode"],
                "tuningSelectedReason": selected_tuning["reason"],
                "tuningHyperparameters": selected_tuning["hyperparameters"],
                "tuningCrps": selected_tuning["tuneCrps"],
                "pooledTuningCrps": selected_tuning["pooledTuneCrps"],
                "diagnosticFitSupportedBuckets": diagnostic_fit_supported_buckets,
                "diagnosticPooledCalibrationVersion": diagnostic_pooled_version,
                "diagnosticCandidateAppliedToUnverifiedFitSupportedBuckets":
                    diagnostic_candidate_on_unverified,
                "tuningCandidateCandidates": [
                    {"hyperparameters": item["hyperparameters"], "tuneCrps": item["tuneCrps"]}
                    for item in research_tuning["candidates"]
                ],
                "artifact": {
                    "calibrationVersion": research_eval_artifact["calibrationVersion"],
                    "active": research_eval_artifact["active"],
                    "fitCutoff": research_eval_artifact["fitCutoff"],
                    "availableAt": research_eval_artifact["availableAt"],
                    "metadata": research_eval_artifact.get("metadata"),
                    "hyperparameters": research_eval_artifact["hyperparameters"],
                    "support": research_eval_artifact["support"],
                    "sampleSizes": research_eval_artifact["sampleSizes"],
                    "buckets": {
                        key: {
                            "source": entry["source"],
                            "supported": entry["supported"],
                            "fitSupported": entry["fitSupported"],
                            "verifiedTimingSupported": entry["verifiedTimingSupported"],
                            "fallbackReason": entry["fallbackReason"],
                            "sampleSizes": entry["sampleSizes"],
                        } for key, entry in research_eval_artifact["buckets"].items()
                    },
                },
                "tuningComparison": strip_cases(tune_compare),
                "holdoutComparison": strip_cases(holdout_compare),
                "releaseGate": gate,
                "provenance": provenance,
                "artifactValidationAtHoldoutStart": artifact_validation_holdout,
            },
        }
    finally:
        db.close()


def main(argv=None):
    import argparse

    parser = argparse.ArgumentParser(description="Lead-time calibration diagnostics")
    parser.add_argument("--db", type=Path, required=True)
    parser.add_argument("--max-per-date", type=int, default=8)
    parser.add_argument("--draws", type=int, default=96)
    parser.add_argument("--bootstrap-resamples", type=int, default=lc.BOOTSTRAP_RESAMPLES)
    parser.add_argument("--league", help="Scoped league ID")
    parser.add_argument("--season", help="Scoped season label")
    parser.add_argument("--roster", help="Optional scoped roster id")
    args = parser.parse_args(argv)
    print(json.dumps(diagnostic_replay(
        args.db, league=args.league, season=args.season, roster=args.roster,
        max_per_date=args.max_per_date, draws=args.draws,
        bootstrap_resamples=args.bootstrap_resamples), ensure_ascii=False, allow_nan=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
