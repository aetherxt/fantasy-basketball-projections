"""Grade saved forecast revisions against verified played-game results."""
from __future__ import annotations

from collections import defaultdict
import hashlib

from .scorecard import (
    MATCH_LEAD_RULE,
    MATCH_LEAD_WINDOW_HOURS,
    _bootstrap,
    build_provisional_summary,
    _by_lead_time,
    _candidate_probabilities,
    _comparison_diagnostics,
    _coverage_comparison_entry,
    _evaluation_cutoff,
    _fetch_grade_record_for_revision,
    _grid_for,
    _group_label,
    _issued_key,
    _match_rows_by_model_detailed,
    _metrics,
    _scan_report,
    _scan_revisions,
    _threshold_unavailable_entry,
    _version_identity,
    _versioned_coverage_entry,
)


def _evaluation_row(candidate, thresholds):
    probabilities = _candidate_probabilities(candidate, thresholds)
    if probabilities is None:
        probabilities = candidate.get("storedProbabilities") or []
    if len(probabilities) != len(thresholds):
        return None
    return {
        "league": candidate.get("league"),
        "roster": candidate["roster"], "player": candidate["player"],
        "game": candidate["game"], "date": candidate["date"], "week": candidate["week"],
        "scoring_version": candidate["scoringVersion"],
        "model_version": candidate["modelVersion"],
        "forecastId": candidate.get("forecastId"),
        "issued_at": candidate["issuedAt"], "tipoff": candidate.get("tipoff"),
        "leadHours": candidate["leadHours"], "actualFpts": candidate["actualFpts"],
        "actualMinutes": candidate.get("actualMinutes"),
        "fptsAttainmentProbabilities": candidate.get("fptsAttainmentProbabilities") or {},
        "minutesAttainmentProbabilities": candidate.get("minutesAttainmentProbabilities") or {},
        "attainmentCoverage": candidate.get("attainmentCoverage"),
        "quantiles": candidate["quantiles"], "crps": candidate["crps"],
        "medianAbsError": candidate["medianAbsError"],
        "probabilities": [float(value) for value in probabilities],
        "result_known_from": candidate.get("resultKnownFrom"),
        "result_hash": candidate.get("resultHash"),
        "evidence_source": candidate.get("distributionSource"),
        "resultState": candidate.get("resultState"),
        "gradeAvailability": candidate.get("gradeAvailability"),
        "gradeStatus": candidate.get("gradeStatus"),
        "scoringEvidenceStatus": candidate.get("scoringEvidenceStatus"),
        "scoringEvidenceReason": candidate.get("scoringEvidenceReason"),
        "authoritativeFptsSource": candidate.get("authoritativeFptsSource"),
        "provisionalFpts": candidate.get("provisionalFpts"),
        "computedFpts": candidate.get("computedFpts"),
        "provisionalOnly": bool(candidate.get("provisionalOnly")),
        "authoritative": candidate.get("authoritative", True),
        "diagnosticOnly": bool(candidate.get("diagnosticOnly")),
        "completionState": candidate.get("completionState"),
        "completionReason": candidate.get("completionReason"),
        "verifiedCompletion": candidate.get("verifiedCompletion"),
        "finalRevision": candidate.get("finalRevision"),
        "completionStateRevision": candidate.get("completionStateRevision"),
        "finalKnownFrom": candidate.get("finalKnownFrom"),
        "coverageStatus": candidate.get("coverageStatus"),
        "playerCoverage": candidate.get("playerCoverage"),
        "legacyCompletion": bool(candidate.get("legacyCompletion")),
        "failedRefetchFallback": candidate.get("failedRefetchFallback"),
        "mismatch": candidate.get("mismatch"),
        "evidence": candidate.get("evidence"),
    }


def evaluate(db, league, roster=None, min_lead_hours=0.0, threshold=22.0,
             game_resolver=None, as_of=None):
    """Grade the last pre-tip revision per player, game, model and scoring rule.

    Beat metrics use ``FPTS > scoreToBeat`` and are reported at the requested
    reference score, at league-scaled thresholds frozen from earlier data, and
    in near-tip/2-4-day/5+-day lead buckets. The latest eligible revision
    meeting the requested lead cutoff is selected before its status exclusion
    is applied. Expired full draws are graded exactly from the compact
    empirical FPTS histogram when available; revisions whose exact evidence is
    missing or corrupt are exposed with correction-specific unavailable reasons
    rather than returning stale metrics. Model versions are compared using
    retained eligible revisions at a common forecast origin or inside the
    configured lead-time window. All versioned summaries preserve league,
    roster, scoring-version and model-version identity; convenience maps are
    retained only for an unambiguous single scoring version.

    C09: appearance revisions and B02 verified final completion are resolved as
    of ``as_of`` (default actual evaluation time) via the shared selection
    contract; completion-blocked revisions are reported, never graded.
    """
    eval_cutoff, eval_execution, eval_clock_source = _evaluation_cutoff(
        as_of=as_of)
    cutoff_iso = eval_cutoff.isoformat()
    candidates, counts, retained_candidates = _scan_revisions(
        db, league, roster=roster, min_lead_hours=min_lead_hours,
        game_resolver=game_resolver, as_of=cutoff_iso)
    provisional_candidates = counts.pop("provisionalCandidates", [])
    base_unavailable_entries = list(counts.get("unavailableRevisions", []))
    requested = float(threshold)
    by_scoring = defaultdict(list)
    weights_by_scoring = {}
    for candidate in candidates:
        by_scoring[candidate["scoringVersion"]].append(candidate)
        weights = candidate.get("scoringWeights")
        if weights and candidate["scoringVersion"] not in weights_by_scoring:
            weights_by_scoring[candidate["scoringVersion"]] = weights
    for scoring_version, weights in (counts.get("expiredDrawByScoringWeights")
                                     or {}).items():
        if weights is not None:
            weights_by_scoring.setdefault(scoring_version, weights)
    retained_by_scoring = defaultdict(list)
    for candidate in retained_candidates:
        retained_by_scoring[candidate["scoringVersion"]].append(candidate)
    unavailable_by_scoring = defaultdict(list)
    for entry in base_unavailable_entries:
        unavailable_by_scoring[entry.get("scoringVersion")].append(entry)
        weights = entry.get("scoringWeights")
        if weights and entry.get("scoringVersion") not in weights_by_scoring:
            weights_by_scoring[entry["scoringVersion"]] = weights

    grids = []
    rows_by_group = defaultdict(list)
    played_by_roster_group = defaultdict(int)
    thresholds_by_scoring = {}
    valid_candidates = []
    extra_unavailable = []
    raw_expired_groups = counts.get("expiredDrawByGroup") or {}
    raw_expired_roster_groups = counts.get("expiredDrawByRosterGroup") or {}
    provisional_by_scoring = defaultdict(list)
    for candidate in provisional_candidates:
        provisional_by_scoring[candidate["scoringVersion"]].append(candidate)
    scoring_versions = sorted(
        set(by_scoring) | set(unavailable_by_scoring) | set(provisional_by_scoring)
        | {key[0] for key in raw_expired_groups}
        | {key[1] for key in raw_expired_roster_groups if len(key) == 3}
    )
    for scoring_version in scoring_versions:
        group = by_scoring.get(scoring_version) or []
        unavailable = unavailable_by_scoring.get(scoring_version) or []
        provisional_group = provisional_by_scoring.get(scoring_version) or []
        weights = next(
            (row.get("scoringWeights")
             for row in (*group, *unavailable, *provisional_group)
             if row.get("scoringWeights")),
            weights_by_scoring.get(scoring_version) or {})
        cutoff_rows = (retained_by_scoring.get(scoring_version) or group
                       or unavailable or provisional_group)
        cutoff = min((row["issuedAt"] for row in cutoff_rows if row.get("issuedAt")),
                     key=_issued_key, default=None)
        grid = _grid_for(db, league, scoring_version, weights, cutoff,
                         persist=False, now=None)
        thresholds = list(dict.fromkeys([*grid["scores"], requested]))
        thresholds_by_scoring[scoring_version] = thresholds
        grids.append({"scoringVersion": scoring_version, **grid,
                      "evaluatedWithReference": requested})
        for candidate in group:
            row = _evaluation_row(candidate, thresholds)
            if row is None:
                existing = _fetch_grade_record_for_revision(db, candidate)
                extra_unavailable.append(
                    _threshold_unavailable_entry(candidate, existing))
                continue
            valid_candidates.append(candidate)
            rows_by_group[(scoring_version, candidate["modelVersion"])].append(row)
            played_by_roster_group[(
                str(candidate["roster"]), scoring_version,
                candidate["modelVersion"])] += 1
    provisional_summary = build_provisional_summary(
        provisional_candidates, thresholds_by_scoring)
    all_unavailable_entries = [*base_unavailable_entries, *extra_unavailable]
    report = _scan_report(
        valid_candidates, all_unavailable_entries, counts)
    report["provisionalSummary"] = provisional_summary
    report["provisionalRevisions"] = provisional_summary["revisions"]
    report["provisionalSummaryOnly"] = provisional_summary["revisionCount"]
    report["provisionalByReason"] = provisional_summary["byReason"]
    unavailable_groups = {}
    for item in report.get("unavailableGroups", []):
        unavailable_groups[(item["scoringVersion"], item["modelVersion"])] = {
            "count": int(item.get("unavailableRevisions", 0)),
            "reasons": dict(item.get("unavailableByReason") or {}),
        }

    # Per-group expiry/evidence counters keyed by (scoringVersion, modelVersion)
    expired_by_group = defaultdict(int)
    histogram_by_group = defaultdict(int)
    snapshot_by_group = defaultdict(int)
    for candidate in valid_candidates:
        key = (candidate["scoringVersion"], candidate["modelVersion"])
        if candidate.get("drawsExpired"):
            expired_by_group[key] += 1
        if candidate.get("distributionSource") == "compact_histogram":
            histogram_by_group[key] += 1
        elif candidate.get("distributionSource") == "snapshot_draws":
            snapshot_by_group[key] += 1
    for entry in all_unavailable_entries:
        if entry.get("drawsExpired"):
            expired_by_group[(entry.get("scoringVersion"),
                              entry.get("modelVersion"))] += 1

    models = []
    all_groups = sorted(set(rows_by_group) | set(unavailable_groups))
    for scoring_version, model_version in all_groups:
        rows = rows_by_group.get((scoring_version, model_version), [])
        thresholds = thresholds_by_scoring.get(scoring_version)
        metrics = (_metrics(rows, thresholds)
                   if rows and thresholds is not None else None)
        unavail = unavailable_groups.get((scoring_version, model_version))
        unavailable_count = int(unavail["count"]) if unavail else 0
        reasons = dict(unavail["reasons"]) if unavail else {}
        single_reason = next(iter(reasons)) if len(reasons) == 1 else None
        group_key = (scoring_version, model_version)
        expired_group = int(expired_by_group.get(group_key, 0))
        histogram_group = int(histogram_by_group.get(group_key, 0))
        snapshot_group = int(snapshot_by_group.get(group_key, 0))
        metrics_available = metrics is not None
        if unavailable_count:
            metrics_status = ("partial_evidence_unavailable" if metrics_available
                              else "unavailable")
            brier_status = ("partial_evidence_unavailable" if metrics_available
                            else (single_reason or "evidence_unavailable"))
        else:
            metrics_status = "available" if metrics_available else "no_valid_revisions"
            brier_status = "available" if metrics_available else "no_valid_revisions"
        reference_index = (thresholds.index(requested)
                           if thresholds is not None and requested in thresholds else None)
        seed = int(hashlib.sha256(
            f"evaluate:{league}:{model_version}:{scoring_version}".encode()).hexdigest()[:8], 16)
        sample_size = len(rows) + unavailable_count
        provisional_for_group = [
            item for item in (report.get("provisionalRevisions") or [])
            if item.get("scoringVersion") == scoring_version
            and item.get("modelVersion") == model_version]
        provisional_reason_counts = defaultdict(int)
        for item in provisional_for_group:
            provisional_reason_counts[item.get("reason") or "unknown"] += 1
        coverage_entry = _versioned_coverage_entry(
            league, roster, scoring_version, model_version,
            sample_size, expired_group, graded_samples=len(rows),
            draws_complete=(expired_group == 0))
        models.append({
            "leagueId": league,
            "rosterId": None if roster is None else str(roster),
            "identity": _version_identity(league, roster, scoring_version, model_version),
            "modelVersion": model_version,
            "scoringVersion": scoring_version,
            "scoringWeights": weights_by_scoring.get(scoring_version),
            "playedGames": metrics["playedGames"] if metrics else 0,
            "sampleSize": sample_size,
            "validRecords": len(rows),
            "metricsAvailable": metrics_available,
            "metricsStatus": metrics_status,
            "sampleStatus": coverage_entry["sampleStatus"],
            "sampleComplete": coverage_entry["sampleComplete"],
            "partial": bool(unavailable_count and metrics_available),
            "distributionEvidenceComplete": unavailable_count == 0,
            "drawsComplete": expired_group == 0,
            "expiredDrawRevisions": expired_group,
            "histogramEvaluatedRevisions": histogram_group,
            "snapshotEvaluatedRevisions": snapshot_group,
            "unavailableRevisions": unavailable_count,
            "unavailableByReason": reasons,
            "unavailableReason": single_reason if unavailable_count else None,
            "reason": single_reason if unavailable_count else None,
            "provisionalSummaryOnly": len(provisional_for_group),
            "provisionalByReason": dict(sorted(provisional_reason_counts.items())),
            "provisionalEvidenceExcludedFromMetrics": len(provisional_for_group),
            "crps": metrics["crps"] if metrics else None,
            "medianMae": metrics["medianMae"] if metrics else None,
            "iqrCoverage": (metrics["intervals"]["50"]["observedCoverage"]
                            if metrics else None),
            "iqrMeanWidth": (metrics["intervals"]["50"]["meanWidth"]
                             if metrics else None),
            "thresholdBrier": (metrics["beatOdds"][reference_index]["brier"]
                               if metrics and reference_index is not None else None),
            "thresholdBrierStatus": brier_status,
            "meanLeadHours": (round(sum(row["leadHours"] for row in rows) / len(rows), 3)
                              if rows else None),
            "intervals": metrics["intervals"] if metrics else None,
            "beatOdds": metrics["beatOdds"] if metrics else [],
            "attainment": metrics["attainment"] if metrics else None,
            "leadTimes": (_by_lead_time(rows, thresholds)
                          if rows and thresholds is not None else []),
            "uncertainty": (_bootstrap(rows, thresholds, seed)
                            if rows and thresholds is not None else None),
        })

    all_scoring_versions = sorted(
        set(scoring_versions)
        | {key[0] for key in rows_by_group}
        | {key[0] for key in expired_by_group}
        | {key[1] for key in raw_expired_roster_groups if len(key) == 3}
    )
    single_scoring_version = len(all_scoring_versions) <= 1
    expired_groups = dict(expired_by_group)
    expired_roster_groups = {
        key: int(value) for key, value in raw_expired_roster_groups.items()
        if len(key) == 3}
    models_by_key = {(model["scoringVersion"], model["modelVersion"]): model
                     for model in models}
    version_keys = sorted(
        set(models_by_key)
        | set(expired_by_group)
        | {(scoring_version, model_version)
           for _, scoring_version, model_version in expired_roster_groups}
    )
    brier_by_scoring_model = []
    for scoring_version, model_version in version_keys:
        model = models_by_key.get((scoring_version, model_version))
        expired_count = expired_by_group.get((scoring_version, model_version), 0)
        played = model["playedGames"] if model is not None else 0
        entry = _versioned_coverage_entry(
            league, roster, scoring_version, model_version,
            played + expired_count, expired_count)
        brier = model.get("thresholdBrier") if model is not None else None
        status = (model.get("thresholdBrierStatus") if model is not None
                  else ("FORECAST_REVISION_EXPIRED" if expired_count > 0
                        else "unavailable"))
        if (expired_count > 0 and brier is None
                and status not in {"available", "partial_evidence_unavailable"}):
            status = "FORECAST_REVISION_EXPIRED"
        entry.update({
            "scoreToBeat": requested,
            "brier": brier,
            "thresholdBrier": brier,
            "thresholdBrierStatus": status,
            "playedGames": played,
            "metricsStatus": (model.get("metricsStatus") if model is not None
                              else entry["sampleStatus"]),
        })
        if weights_by_scoring.get(scoring_version) is not None:
            entry["scoringWeights"] = weights_by_scoring[scoring_version]
        brier_by_scoring_model.append(entry)
    coverage = []
    coverage_keys = set(played_by_roster_group) | set(expired_roster_groups)
    for key in sorted(coverage_keys, key=lambda item: (item[1], item[2], item[0])):
        roster_id, scoring_version, model_version = key
        played = played_by_roster_group.get(key, 0)
        expired_count = expired_roster_groups.get(key, 0)
        coverage.append(_versioned_coverage_entry(
            league, roster_id, scoring_version, model_version,
            played + expired_count, expired_count))
    expired_by_scoring_model = [dict(entry) for entry in coverage
                                if entry["expiredDrawRevisions"] > 0]

    # Compare models only on common player-games at comparable lead times.
    # Retained eligible revisions are searched while individual summaries keep
    # the latest eligible revision per model.
    matched = []
    matched_coverage = []
    grouped_models = defaultdict(dict)
    for (scoring_version, model_version), rows in rows_by_group.items():
        grouped_models[scoring_version][model_version] = rows
    expired_models_by_scoring = defaultdict(set)
    for scoring_version, model_version in expired_by_group:
        expired_models_by_scoring[scoring_version].add(model_version)
    for _, scoring_version, model_version in expired_roster_groups:
        expired_models_by_scoring[scoring_version].add(model_version)
    for scoring_version in all_scoring_versions:
        by_model = grouped_models.get(scoring_version, {})
        model_versions = sorted(by_model)
        expired_models = sorted(expired_models_by_scoring.get(scoring_version, set()))
        if len(model_versions) < 2:
            if not model_versions and expired_models:
                coverage_entry = _coverage_comparison_entry(
                    scoring_version, expired_models, league=league, roster=roster,
                    excluded_reason={"drawsExpired": len(expired_models)})
            else:
                coverage_entry = _coverage_comparison_entry(
                    scoring_version, model_versions, league=league, roster=roster)
            if len(model_versions) == 1 and expired_models:
                coverage_entry["expiredModelVersions"] = expired_models
            matched_coverage.append(coverage_entry)
            continue
        thresholds = thresholds_by_scoring[scoring_version]
        model_set = set(model_versions)
        combined = []
        for candidate in retained_by_scoring.get(scoring_version, []):
            if candidate["modelVersion"] not in model_set:
                continue
            row = _evaluation_row(candidate, thresholds)
            if row is not None:
                combined.append(row)
        if not combined:
            combined = [row for model in model_versions for row in by_model[model]]
        details = _match_rows_by_model_detailed(combined, model_versions)
        coverage_entry = _comparison_diagnostics(
            scoring_version, model_versions, details,
            league=league, roster=roster)
        coverage_entry["sufficientModels"] = True
        if expired_models:
            coverage_entry["expiredModelVersions"] = expired_models
        matched_coverage.append(coverage_entry)
        matched_keys = details["matchedKeys"]
        matched_by_model = details["matchedRows"]
        if not matched_keys:
            continue
        matched_models = []
        for model in model_versions:
            subset = [matched_by_model[model][key] for key in matched_keys]
            metrics = _metrics(subset, thresholds)
            matched_models.append({
                "leagueId": league,
                "rosterId": None if roster is None else str(roster),
                "identity": _version_identity(league, roster, scoring_version, model),
                "scoringVersion": scoring_version,
                "modelVersion": model,
                "playedGames": metrics["playedGames"],
                "matchedRecords": metrics["playedGames"],
                "crps": metrics["crps"],
                "medianMae": metrics["medianMae"],
                "intervals": metrics["intervals"],
                "beatOdds": metrics["beatOdds"],
                "attainment": metrics["attainment"],
            })
        comparison = _comparison_diagnostics(
            scoring_version, model_versions, details, league=league, roster=roster,
            include_cases=True)
        comparison.update({
            "playerGames": len(matched_keys),
            "matchedPlayerGames": len(matched_keys),
            "matchedRecords": len(matched_keys),
            "matchedModelRecords": len(matched_keys) * len(model_versions),
            "models": matched_models,
        })
        matched.append(comparison)

    expired_total = report.get("expiredDraws", 0)
    expired_report_by_model = report.get("expiredDrawByModel", {})
    unavailable_total = report.get("unavailableDraws", 0)
    unavailable_reasons = report.get("unavailableByReason", {})
    single_unavailable_reason = (next(iter(unavailable_reasons))
                                 if len(unavailable_reasons) == 1 else None)
    valid_models = [item for item in models
                    if item["metricsAvailable"] and item["thresholdBrier"] is not None]
    brier_by_model = {item["modelVersion"]: item["thresholdBrier"]
                      for item in valid_models}
    expired_by_model = (expired_report_by_model if single_scoring_version
                        else None)
    brier_by_model_public = (brier_by_model if single_scoring_version else None)
    convenience_status = ("available" if single_scoring_version
                          else "unavailable_ambiguous_scoring_versions")
    custom_brier = None
    if len(valid_models) == 1 and len(models) == 1 and single_scoring_version:
        custom_brier = valid_models[0]["thresholdBrier"]
    expired_ambiguity = bool(not single_scoring_version and expired_total)
    if expired_ambiguity:
        custom_status = "FORECAST_REVISION_EXPIRED"
        custom_evaluable = False
        custom_message = (
            "Forecast draws have expired for persisted revisions, so the "
            "requested threshold cannot be evaluated from draws; retained "
            "fixed-threshold scorecard records remain readable via scorecard. "
            "Multiple scoring configurations are reported separately in "
            "brierByScoringModel.")
    elif unavailable_total == 0:
        custom_status = "available"
        custom_evaluable = bool(valid_models)
        custom_message = (
            "Requested threshold evaluated from retained forecast draws or exact compact "
            "distribution evidence for expired draws.")
    elif valid_models:
        custom_status = "partial_evidence_unavailable"
        custom_evaluable = True
        custom_message = (
            "Requested threshold evaluated for valid forecast revisions only; "
            f"{unavailable_total} revision(s) are unavailable ("
            + ", ".join(sorted(unavailable_reasons)) + ").")
    else:
        custom_status = single_unavailable_reason or "evidence_unavailable"
        custom_evaluable = False
        first = (report.get("unavailableRevisions") or [None])[0]
        detail = (first or {}).get("message") or "Exact regrading evidence is unavailable."
        custom_message = (f"{detail} Unavailable reasons: "
                          + ", ".join(sorted(unavailable_reasons)) + ".")
    if not single_scoring_version:
        summary_status = "unavailable_ambiguous_scoring_versions"
    elif unavailable_total == 0:
        summary_status = "available"
    elif expired_total and unavailable_total:
        summary_status = "FORECAST_REVISION_EXPIRED"
    else:
        summary_status = custom_status
    metrics_status = ("available" if unavailable_total == 0
                      else ("partial_evidence_unavailable" if valid_candidates
                            else "unavailable"))
    result = {
        "leagueId": league,
        "rosterId": None if roster is None else str(roster),
        "minimumLeadHours": min_lead_hours,
        "threshold": requested,
        "rule": "FPTS > scoreToBeat",
        "tieRule": "strictly greater; ties do not count as a beat",
        "thresholdSource": ("league-scaled grid frozen at the evaluation-period cutoff from "
                            "previously known played games, plus the requested reference"),
        "matchedComparisonLeadWindowHours": MATCH_LEAD_WINDOW_HOURS,
        "matchedComparisonRule": MATCH_LEAD_RULE,
        "scoreThresholds": grids,
        "scoringVersions": all_scoring_versions,
        "unmatchedFinals": report.get("unmatchedFinals"),
        "pendingFinalsExcluded": report.get("pendingFinalsExcluded",
                                            report.get("unmatchedFinals", 0)),
        "statusZeroExcluded": report.get("statusZeroExcluded"),
        "nonAppearancesExcluded": report.get("nonAppearancesExcluded"),
        "unverifiedTimingExcluded": report.get("unverifiedTimingExcluded", 0),
        "exclusionReasons": report.get("exclusionReasons", {}),
        "exclusionDetails": report.get("exclusionDetails", []),
        "drawsComplete": expired_total == 0,
        "fullDrawsRetained": expired_total == 0,
        "distributionEvidenceComplete": unavailable_total == 0,
        "metricsStatus": metrics_status,
        "expiredDraws": expired_total,
        "expiredDrawByModel": expired_by_model,
        "expiredDrawModels": (sorted(expired_by_model)
                              if single_scoring_version and expired_by_model is not None
                              else None),
        "expiredDrawByModelStatus": convenience_status,
        "expiredDrawModelsStatus": convenience_status,
        "expiredDrawByScoringModel": expired_by_scoring_model,
        "coverageByScoringModel": coverage,
        "customThreshold": {
            "scoreToBeat": requested,
            "status": custom_status,
            "summaryStatus": summary_status,
            "evaluable": custom_evaluable,
            "brier": custom_brier,
            "brierByModel": brier_by_model_public,
            "brierByModelStatus": convenience_status,
            "brierByScoringModel": brier_by_scoring_model,
            "partial": bool(unavailable_total and valid_models),
            "expiredDrawRevisions": expired_total,
            "expiredDrawByModel": expired_by_model,
            "expiredDrawByGroup": report.get("expiredDrawByGroup", {}),
            "expiredDrawByScoringModel": expired_by_scoring_model,
            "coverageByScoringModel": coverage,
            "histogramEvaluatedRevisions": report.get("histogramEvaluated", 0),
            "snapshotEvaluatedRevisions": report.get("snapshotEvaluated", 0),
            "unavailableRevisions": unavailable_total,
            "unavailableByReason": unavailable_reasons,
            "unavailableByModel": report.get("unavailableByModel", {}),
            "unavailableByGroup": report.get("unavailableByGroup", {}),
            "unavailableReason": single_unavailable_reason,
            "reason": single_unavailable_reason,
            "scoringVersions": all_scoring_versions,
            "message": custom_message,
        },
        "models": models,
        "matchedComparisons": matched,
        "matchedComparisonCoverage": matched_coverage,
        "provisionalSummary": provisional_summary,
        "provisionalSummaryOnly": provisional_summary["revisionCount"],
        "provisionalByReason": provisional_summary["byReason"],
        "provisionalRevisions": provisional_summary["revisions"],
        "pendingEvidenceExcluded": report.get("pendingEvidenceExcluded", 0),
        "pendingEvidenceByReason": report.get("pendingEvidenceByReason", {}),
        "pendingUnknownIncompleteExcluded": report.get(
            "pendingUnknownIncompleteExcluded", 0),
        "completionBlocked": report.get("completionBlocked", 0),
        "completionBlockedByReason": report.get(
            "completionBlockedByReason", {}),
        "completionBlockedRevisions": report.get(
            "completionBlockedRevisions", []),
        "pendingCompletionByReason": report.get("pendingCompletionByReason", {}),
        "gradeAvailabilityCounts": report.get("gradeAvailabilityCounts", {}),
        "unavailableByResultState": report.get("unavailableByResultState", {}),
        "evaluationCutoff": cutoff_iso,
        "asOf": cutoff_iso,
        "evaluationClock": eval_clock_source,
        "evaluationExecutedAt": eval_execution.isoformat(),
        "historicalView": bool(eval_cutoff < eval_execution),
        "readOnly": True,
    }
    for key in ("unmatchedFinals", "statusZeroExcluded", "nonAppearancesExcluded",
                "unverifiedTimingExcluded", "expiredDraws", "expiredDrawByModel",
                "expiredDrawModels", "expiredDrawByGroup", "histogramEvaluated",
                "histogramEvaluatedByModel", "histogramEvaluatedByGroup",
                "snapshotEvaluated", "snapshotEvaluatedByGroup",
                "unavailableDraws", "unavailableByReason", "unavailableByModel",
                "unavailableByGroup", "unavailableGroups", "unavailableRevisions",
                "pendingEvidenceExcluded", "pendingEvidenceByReason",
                "pendingUnknownIncompleteExcluded", "completionBlocked",
                "completionBlockedByReason", "completionBlockedRevisions",
                "pendingCompletionByReason", "provisionalSummaryOnly",
                "provisionalByReason", "provisionalRevisions", "provisionalSummary",
                "gradeAvailabilityCounts", "unavailableByResultState"):
        result[key] = report.get(key)
    result["expiredDrawByModel"] = expired_by_model
    result["expiredDrawModels"] = (sorted(expired_by_model)
                                   if single_scoring_version and expired_by_model is not None
                                   else None)
    return result
