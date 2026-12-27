"""C21a synthetic contract-only fixture probe.

Run with the C21a track source on PYTHONPATH and the pinned venv.  Uses only
in-memory synthetic rows and temporary fixture output; never touches the saved
database and never claims real evidence.
"""
from __future__ import annotations

import copy
import json
import sys
import tempfile
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from fantasy_projections import ml_direct as md
from fantasy_projections import ml_direct_oof as oof
from fantasy_projections import ml_features as mf
from fantasy_projections import ml_replay as mr
from fantasy_projections import model
from fantasy_projections import replay_origin as replay

WEIGHTS = dict(mr.PRIMARY_WEIGHTS)
SCORING_VERSION = model.scoring_version(WEIGHTS)
FIXED_TS = "2026-12-24T00:00:00+00:00"
FIT_SHA = "1" * 64
MODEL_SHA = "2" * 64
QGRID = md.QUANTILE_GRID
TUNING_Q = md.TUNING_QUANTILES
DEFAULT_RAW = [10.0 + i for i in range(len(QGRID))]


def _counts(points):
    pts = int(points)
    ftm = min(2, max(0, pts))
    rem = pts - ftm
    fg3m = 2 if rem >= 3 else 0
    if fg3m > rem or (rem - fg3m) % 2:
        fg3m = 0 if rem % 2 == 0 else 1
    if fg3m > rem:
        fg3m = 0
        ftm = pts % 2
        rem = pts - ftm
        if rem % 2:
            fg3m = 1
    fgm = (rem - fg3m) // 2
    return {
        "fgm": fgm, "fga": max(16, fgm + 8),
        "fg3m": fg3m, "fg3a": max(5, fg3m + 3),
        "ftm": ftm, "fta": max(2, ftm + 1),
    }


def _row(player, day, game, points=18, *, known_from=None,
         known_until=None, current=True):
    counts = _counts(points)
    row = {
        "player": str(player), "game": str(game), "date": str(day),
        "team": "T1", "opponent": "T2", "status": "played", "min": 30.0,
        "starter": True, "disciplineVerified": True, "current": bool(current),
        "pts": int(points), **counts,
        "oreb": 1, "dreb": 4, "ast": 3, "stl": 1, "blk": 0, "tov": 1,
        "pf": 2, "tf": 0, "ff": 0,
    }
    if known_from is not None:
        row["known_from"] = known_from
    if known_until is not None:
        row["known_until"] = known_until
    return row


def _score(row):
    outcome = mf.build_outcome_record(
        {key: value for key, value in row.items()
         if key not in ("known_from", "known_until", "current")},
        league="fixture-league-primary", season=None)
    return float(mf.score_outcome(outcome, WEIGHTS))


def _store(rows):
    return mf.OutcomeRevisionStore({"rows": rows})


def _prediction_record(day="2026-10-10", origin="2026-10-09T12:00:00+00:00",
                       game="0022600101", player="92101", fold=1,
                       raw=None, weight=1.0):
    raw = list(DEFAULT_RAW if raw is None else raw)
    origin_iso = replay.canonical_origin(origin)
    target = str(day)[:10]
    case_id = replay.case_id(origin_iso, target, str(player), str(game))
    outcome_id = mf.outcome_id(target, str(game), str(player))
    content_hash = md.prediction_content_sha256(
        case_id=case_id, outcome_id=outcome_id, origin=origin_iso,
        raw_quantiles=raw, fold=int(fold), quantile_grid=QGRID)
    return {
        "fold": int(fold), "caseId": case_id, "outcomeId": outcome_id,
        "gameId": str(game), "playerId": str(player), "targetDate": target,
        "origin": origin_iso, "weight": float(weight),
        "rawQuantiles": [float(v) for v in raw],
        "scoringVersion": SCORING_VERSION,
        "predictionSetId": "synthetic-prediction-set-1",
        "predictionContentSha256": content_hash,
        "rawFitManifestSha256": FIT_SHA,
        "sourceFitManifestSha256": FIT_SHA,
        "modelStateSha256": MODEL_SHA,
        "predictionBasis": oof.PREDICTION_BASIS_RECONSTRUCTED,
        "issuedHistoricalForecast": False,
        "reconstructionExecutionTimestamp": FIXED_TS,
    }


def _block(origin="2026-11-01T12:00:00+00:00", fold=2):
    origin_iso = replay.canonical_origin(origin)
    target = "2026-11-01"
    game, player = "0022600200", "92200"
    oid = mf.outcome_id(target, game, player)
    return {
        "blockId": "probe", "blockKind": "earlier_fold", "fold": fold,
        "cohortEntries": [{
            "case": {
                "caseId": replay.case_id(origin_iso, target, player, game),
                "outcomeId": oid, "gameId": game, "playerId": player,
                "origin": origin_iso, "targetDate": target,
            }, "weight": 1.0}],
        "validationOutcomeIds": [oid],
    }


def _compact_summary(summary):
    keys = (
        "calibrationId", "mode", "calibrationVersion", "reason",
        "sourceInformationCutoff", "calibrationInformationCutoff",
        "labelResolutionInformationCutoff", "maxConsumedLabelAvailableAt",
        "sourceCaseCount", "sourceOutcomeCount", "sourceFolds",
        "sourceDateRange", "weightSum", "knotsSha256",
        "calibrationArtifactSha256", "labelEvidenceSha256",
        "predictionEvidenceSha256", "excludedLabelCounts",
        "excludedLabelRecords", "weightNormalization",
        "diagnosticOnly", "syntheticOnly", "notRealEvidence",
        "authoritativeFitEligible", "blockers",
    )
    return {key: copy.deepcopy(summary.get(key)) for key in keys if key in summary}


def _compact_membership(membership):
    keys = (
        "selectionId", "selectionMode", "sourceFolds", "sourceThroughDate",
        "sourceInformationCutoff", "sourceInformationCutoffSource",
        "maxConsumedLabelAvailableAt", "sourceDateRange",
        "sourceCaseCount", "sourceOutcomeCount", "sourceLabelEvidence",
        "sourceLabelEvidenceSha256", "sourceLabelRevisionIds",
        "sourceLabelRevisionHashesByOutcome", "predictionEvidence",
        "predictionEvidenceSha256", "excludedLabelCounts",
        "excludedLabelRecords", "weightNormalization", "selectedConfig",
        "configs", "diagnosticOnly", "syntheticOnly", "notRealEvidence",
        "authoritativeTuningEvidence", "evidenceContractVersion",
    )
    return {key: copy.deepcopy(membership.get(key)) for key in keys
            if key in membership}


def build_fixture():
    block = _block()
    cutoff = oof.latest_information_cutoff_before_origin(
        block["cohortEntries"][0]["case"]["origin"])["value"]
    scenarios = []

    # 1. Audit repro: late label excluded; never declares Oct 10 cutoff.
    late_row = _row("p1", "2026-10-10", "g1", 20,
                    known_from="2026-11-10T12:00:00+00:00")
    late_store = _store([late_row])
    late_record = _prediction_record("2026-10-10", game="g1", player="p1")
    late_summary, late_cal = oof._build_calibration_for_block(
        block, [late_record], source_folds=[1], weights=WEIGHTS,
        revision_store=late_store)
    late_resolution = oof.resolve_earlier_label_for_cutoff(
        late_record, cutoff=cutoff, revision_store=late_store,
        scoring_weights=WEIGHTS,
        evaluated_origin=block["cohortEntries"][0]["case"]["origin"])
    scenarios.append({
        "id": "audit_repro_late_label_excluded",
        "description": "fold=1 target 2026-10-10 observed 2026-11-10 cannot calibrate a 2026-11-01 12:00 origin",
        "blockOrigin": block["cohortEntries"][0]["case"]["origin"],
        "earlierFold": 1,
        "targetDate": "2026-10-10",
        "outcomeRevisionKnownFrom": "2026-11-10T12:00:00+00:00",
        "actual": 20.0,
        "rawQuantiles": list(DEFAULT_RAW),
        "expected": {
            "policyCutoff": cutoff,
            "supportedThroughDate": "2026-10-31",
            "resolutionEligible": late_resolution["eligible"],
            "resolutionReason": late_resolution["reason"],
            "calibration": _compact_summary(late_summary),
            "calibrationBlockMode": late_cal.get("mode"),
        },
    })

    # 2. Missing observed timestamp / date-only.
    missing_store = _store([_row("p1", "2026-10-10", "g1", 20)])
    date_only_store = _store([_row(
        "p1", "2026-10-10", "g1", 20, known_from="2026-10-10")])
    scenarios.append({
        "id": "missing_observed_timestamp_not_authoritative",
        "description": "blank or date-only revision availability is diagnostic only",
        "expected": {
            "missingTimestampResolution": {
                key: value for key, value in oof.resolve_earlier_label_for_cutoff(
                    late_record, cutoff=cutoff, revision_store=missing_store,
                    scoring_weights=WEIGHTS).items()
                if key in ("eligible", "reason", "labelStatus",
                           "labelEligibility", "labelValue",
                           "authoritative", "diagnosticOnly")},
            "dateOnlyResolution": {
                key: value for key, value in oof.resolve_earlier_label_for_cutoff(
                    late_record, cutoff=cutoff, revision_store=date_only_store,
                    scoring_weights=WEIGHTS).items()
                if key in ("eligible", "reason", "labelStatus",
                           "labelEligibility", "labelValue",
                           "authoritative", "diagnosticOnly")},
        },
    })

    # 3. Later correction after cutoff with retained earlier revision.
    earlier_row = _row(
        "p1", "2026-10-10", "g1", 18,
        known_from="2026-10-11T12:00:00+00:00",
        known_until="2026-11-10T10:00:00+00:00", current=False)
    later_correction = _row(
        "p1", "2026-10-10", "g1", 25,
        known_from="2026-11-10T10:00:00+00:00", current=True)
    revision_store = _store([earlier_row, later_correction])
    revision_resolution = oof.resolve_earlier_label_for_cutoff(
        late_record, cutoff=cutoff, revision_store=revision_store,
        scoring_weights=WEIGHTS,
        evaluated_origin=block["cohortEntries"][0]["case"]["origin"])
    revision_summary, revision_cal = oof._build_calibration_for_block(
        block, [late_record], source_folds=[1], weights=WEIGHTS,
        revision_store=revision_store, evidence_kind="synthetic_fixture",
        execution_timestamp=FIXED_TS)
    later_cutoff_resolution = oof.resolve_earlier_label_for_cutoff(
        late_record, cutoff="2026-11-10T10:00:00+00:00",
        revision_store=revision_store, scoring_weights=WEIGHTS)
    scenarios.append({
        "id": "later_correction_uses_retained_earlier_revision",
        "description": "correction observed 2026-11-10 is unknown at the 2026-11-01 cutoff; retained earlier revision 18 is used",
        "earlierRevision": {
            "actual": _score(earlier_row),
            "knownFrom": "2026-10-11T12:00:00+00:00",
            "knownUntil": "2026-11-10T10:00:00+00:00",
        },
        "laterCorrection": {
            "actual": _score(later_correction),
            "knownFrom": "2026-11-10T10:00:00+00:00",
        },
        "expected": {
            "earlyResolution": {
                key: value for key, value in revision_resolution.items()
                if key in ("eligible", "labelValue", "labelRevisionId",
                           "labelRevisionHash", "labelAvailableAt",
                           "laterCorrectionExcluded",
                           "preservesEarlierRevision",
                           "excludedFutureRevisionIds")},
            "lateResolution": {
                key: value for key, value in later_cutoff_resolution.items()
                if key in ("eligible", "labelValue", "labelRevisionId",
                           "labelAvailableAt", "laterCorrectionExcluded",
                           "preservesEarlierRevision")},
            "calibration": _compact_summary(revision_summary),
            "calibrationLabelRevisions": revision_cal.get(
                "labelEvidence", {}).get("labelRevisions"),
        },
    })

    # 4. Later-date target and same-origin equality excluded.
    later_target_store = _store([_row(
        "p1", "2026-11-05", "g1", 18,
        known_from="2026-10-11T12:00:00+00:00")])
    later_target_summary, _ = oof._build_calibration_for_block(
        block, [_prediction_record("2026-11-05",
                                   origin="2026-11-04T12:00:00+00:00",
                                   game="g1", player="p1")],
        source_folds=[1], weights=WEIGHTS,
        revision_store=later_target_store)
    same_origin_store = _store([_row(
        "p1", "2026-10-10", "g1", 20,
        known_from="2026-11-01T12:00:00+00:00")])
    same_origin_summary, _ = oof._build_calibration_for_block(
        block, [late_record], source_folds=[1], weights=WEIGHTS,
        revision_store=same_origin_store)
    scenarios.append({
        "id": "later_target_and_same_origin_equality_excluded",
        "description": "target dates not strictly before block start and label availability at exact origin are excluded",
        "expected": {
            "laterTargetCalibration": _compact_summary(later_target_summary),
            "sameOriginCalibration": _compact_summary(same_origin_summary),
        },
    })

    # 5. Fold overlap.
    fold_error = None
    try:
        oof._build_calibration_for_block(
            block, [late_record], source_folds=[2], weights=WEIGHTS,
            revision_store=revision_store)
    except oof.DirectOOFError as error:
        fold_error = error.to_dict()
    scenarios.append({
        "id": "fold_overlap_rejected",
        "description": "calibration source fold same/later than evaluated block fold is rejected",
        "expected": {"error": fold_error},
    })

    # 6. Superseded earlier revision with no eligible replacement.
    gap_earlier = _row(
        "p1", "2026-10-10", "g1", 18,
        known_from="2026-10-11T12:00:00+00:00",
        known_until="2026-10-20T00:00:00+00:00", current=False)
    gap_store = _store([gap_earlier, later_correction])
    gap_resolution = oof.resolve_earlier_label_for_cutoff(
        late_record, cutoff=cutoff, revision_store=gap_store,
        scoring_weights=WEIGHTS)
    scenarios.append({
        "id": "earlier_revision_expired_unavailable",
        "description": "superseded earlier revision with a correction observed after cutoff is explicitly unavailable",
        "expected": {
            "eligible": gap_resolution["eligible"],
            "reason": gap_resolution["reason"],
            "labelValue": gap_resolution["labelValue"],
            "labelEligibility": gap_resolution["labelEligibility"],
            "excludedSupersededRevisionIds":
                gap_resolution["excludedSupersededRevisionIds"],
            "excludedFutureRevisionIds":
                gap_resolution["excludedFutureRevisionIds"],
        },
    })

    # 7. Competing tuning configs and PIT invariance to post-cutoff correction.
    row_a = _row("pa", "2026-10-10", "ga", 18,
                 known_from="2026-10-11T12:00:00+00:00")
    row_b = _row("pb", "2026-10-10", "gb", 28,
                 known_from="2026-10-11T12:00:00+00:00")
    late_a = _row("pa", "2026-10-10", "ga", 40,
                  known_from="2026-11-10T12:00:00+00:00")
    late_b = _row("pb", "2026-10-10", "gb", 5,
                  known_from="2026-11-10T12:00:00+00:00")
    clean_store = _store([row_a, row_b])
    late_store = _store([row_a, row_b, late_a, late_b])
    actual_a, actual_b = _score(row_a), _score(row_b)
    tuning_records = [
        {"fold": 1,
         "caseId": replay.case_id("2026-10-09T12:00:00+00:00",
                                  "2026-10-10", "pa", "ga"),
         "outcomeId": mf.outcome_id("2026-10-10", "ga", "pa"),
         "gameId": "ga", "playerId": "pa", "targetDate": "2026-10-10",
         "origin": "2026-10-09T12:00:00+00:00", "weight": 1.0},
        {"fold": 1,
         "caseId": replay.case_id("2026-10-09T12:00:00+00:00",
                                  "2026-10-10", "pb", "gb"),
         "outcomeId": mf.outcome_id("2026-10-10", "gb", "pb"),
         "gameId": "gb", "playerId": "pb", "targetDate": "2026-10-10",
         "origin": "2026-10-09T12:00:00+00:00", "weight": 1.0},
    ]
    configs = oof._tuning_config_list({"max_iter": 1}, ((2, 1), (3, 1)))

    def build_cache(records):
        cache = {}
        entries = {}
        for config in configs:
            key = (int(config["max_leaf_nodes"]),
                   int(config["min_samples_leaf"]))
            source = (
                [actual_a, actual_b] if key == (2, 1)
                else [actual_a + 7.0, actual_b - 7.0])
            predictions = {
                str(float(q)): np.asarray(source, dtype=np.float64)
                for q in TUNING_Q}
            content_hash = oof._tuning_predictions_hash(
                records, predictions, TUNING_Q)
            identity = {
                "candidateId": md.CANDIDATE_ID,
                "candidateVersion": md.CANDIDATE_VERSION, "fold": 1,
                "modelConfigSha256": replay.canonical_sha256(config),
                "tuningQuantiles": [float(q) for q in TUNING_Q]}
            entries[key] = {
                "config": copy.deepcopy(config), "predictions": predictions,
                "predictionsContentSha256": content_hash,
                "predictionSetId": f"tuningpred:1:{key[0]}x{key[1]}:{content_hash[:16]}",
                "fitIdentitySha256": replay.canonical_sha256(identity),
                "predictionArtifactIdentity": identity}
        cache[1] = {
            "fold": 1, "configs": entries,
            "configList": copy.deepcopy(configs),
            "predictionRecords": records,
            "predictionCounts": {"predictionEligibleCases": len(records)},
            "validationCounts": {"predictionEligibleCases": len(records)},
            "trainingReady": True, "scoringVersion": SCORING_VERSION,
            "featureVersion": mf.FEATURE_VERSION}
        return cache

    clean_cache = build_cache(tuning_records)
    late_cache = build_cache(tuning_records)
    selected_clean, membership_clean = oof._select_tuning_for_block(
        block, [1], clean_cache, TUNING_Q, {"max_iter": 1}, ((2, 1), (3, 1)),
        revision_store=clean_store, weights=WEIGHTS,
        evidence_kind="synthetic_fixture", execution_timestamp=FIXED_TS)
    selected_late, membership_late = oof._select_tuning_for_block(
        block, [1], late_cache, TUNING_Q, {"max_iter": 1}, ((2, 1), (3, 1)),
        revision_store=late_store, weights=WEIGHTS,
        evidence_kind="synthetic_fixture", execution_timestamp=FIXED_TS)
    pred_a = _prediction_record("2026-10-10", game="ga", player="pa")
    pred_b = _prediction_record("2026-10-10", game="gb", player="pb")
    cal_clean_summary, cal_clean = oof._build_calibration_for_block(
        block, [pred_a, pred_b], source_folds=[1], weights=WEIGHTS,
        revision_store=clean_store, evidence_kind="synthetic_fixture",
        execution_timestamp=FIXED_TS)
    cal_late_summary, cal_late = oof._build_calibration_for_block(
        block, [pred_a, pred_b], source_folds=[1], weights=WEIGHTS,
        revision_store=late_store, evidence_kind="synthetic_fixture",
        execution_timestamp=FIXED_TS)
    scenarios.append({
        "id": "competing_tuning_configs_and_pit_invariant_to_post_cutoff_label",
        "description": "changing only post-cutoff correction values leaves selected config, label values, knots and draws unchanged",
        "expected": {
            "selectedConfigClean": membership_clean["selectedConfig"],
            "selectedConfigLate": membership_late["selectedConfig"],
            "selectedConfigEqual": selected_clean == selected_late,
            "configMetricsEqual":
                membership_clean["configs"] == membership_late["configs"],
            "labelValuesClean": [
                (item["outcomeId"], item["labelRevisionId"],
                 item["labelValue"])
                for item in membership_clean["sourceLabelEvidence"]],
            "labelValuesLate": [
                (item["outcomeId"], item["labelRevisionId"],
                 item["labelValue"])
                for item in membership_late["sourceLabelEvidence"]],
            "knotsSha256Clean": cal_clean["knotsSha256"],
            "knotsSha256Late": cal_late["knotsSha256"],
            "drawsEqual": bool(np.array_equal(
                md.quantile_draws(DEFAULT_RAW, 32,
                                  calibration_block=cal_clean)[0],
                md.quantile_draws(DEFAULT_RAW, 32,
                                  calibration_block=cal_late)[0])),
            "calibrationPolicyCutoff": cutoff,
            "calibrationArtifactCutoff":
                cal_clean["calibrationInformationCutoff"],
            "tuningMembershipClean": _compact_membership(membership_clean),
            "calibrationSummaryClean": _compact_summary(cal_clean_summary),
        },
    })

    # 8. Repeated-origin weight normalization and frozen artifact hash.
    norm_store = _store([_row(
        "p1", "2026-10-10", "g1", 20,
        known_from="2026-10-11T12:00:00+00:00")])
    norm_records = [
        _prediction_record("2026-10-10", origin="2026-10-08T12:00:00+00:00",
                           game="g1", player="p1", weight=2.0),
        _prediction_record("2026-10-10", origin="2026-10-09T12:00:00+00:00",
                           game="g1", player="p1", weight=3.0),
    ]
    norm_summary, norm_cal = oof._build_calibration_for_block(
        block, norm_records, source_folds=[1], weights=WEIGHTS,
        revision_store=norm_store, evidence_kind="synthetic_fixture",
        execution_timestamp=FIXED_TS)
    tampered = copy.deepcopy(norm_cal)
    tampered["inversePitKnots"][0] = 0.5
    tamper_rejected = False
    try:
        md._validate_calibration_block(tampered)
    except ValueError:
        tamper_rejected = True
    scenarios.append({
        "id": "membership_weight_normalization_and_frozen_artifact_hash",
        "description": "repeated origins for one outcome normalize to total weight 1 after filtering; tampered artifact hash is rejected",
        "expected": {
            "weightSummary": norm_summary["weightNormalization"],
            "calibrationWeightSum": norm_cal["weightSum"],
            "revisionWeights": [
                item["weight"]
                for item in norm_cal["labelEvidence"]["labelRevisions"]],
            "calibrationArtifactSha256":
                norm_cal["calibrationArtifactSha256"],
            "tamperedArtifactRejected": tamper_rejected,
            "knotsSha256": norm_cal["knotsSha256"],
        },
    })

    # 9. Legacy date-only artifact rejection.
    knots = np.clip(np.linspace(0.0, 1.0, md.CALIBRATION_KNOT_COUNT) * 0.9,
                    0.0, 1.0)
    legacy = {
        "mode": md.CALIBRATION_MODE_PIT,
        "method": "legacy_linear_knots",
        "calibrationInformationCutoff": "2026-04-30",
        "calibrationVersion": "direct-pit-calibration-1",
        "inversePitKnots": [float(v) for v in knots],
        "knotsSha256": replay.canonical_sha256([float(v) for v in knots]),
        "sampleCaseCount": 4,
        "evaluationOutcomesUsed": False,
    }
    legacy_checked = md._validate_calibration_block(legacy)
    legacy_auth_rejected = False
    try:
        md._validate_calibration_block(legacy, require_authoritative=True)
    except ValueError:
        legacy_auth_rejected = True
    scenarios.append({
        "id": "legacy_date_only_not_authoritative",
        "description": "older date-only calibration artifacts are marked diagnostic only and rejected for authoritative real fit",
        "expected": {
            "diagnosticOnly": legacy_checked["diagnosticOnly"],
            "authoritativeFitEligible":
                legacy_checked["authoritativeFitEligible"],
            "legacyCalibrationArtifact":
                legacy_checked.get("legacyCalibrationArtifact"),
            "evidenceBlocker": legacy_checked.get("evidenceBlocker"),
            "authoritativeRequestRejected": legacy_auth_rejected,
        },
    })

    # 10. Normal fixture-only OOF export diagnostic markers.
    from fantasy_projections.test_ml_direct_oof import build_synthetic_fixture
    data = build_synthetic_fixture()
    with tempfile.TemporaryDirectory(prefix="c21a-fixture-export-") as tmp:
        summary = oof.fit_and_export_corrected_oof(
            data["cases"], data["outcomes"],
            feature_matrix=data["features"],
            dataset_manifest=data["manifest"],
            corrected_manifest=data["manifest"],
            output_dir=Path(tmp) / "export",
            scoring_weights=data["scoring_weights"], draw_count=320,
            evidence_kind="synthetic_fixture",
            revision_store=data["store"],
            model_config_overrides={"max_iter": 1},
            execution_timestamp=FIXED_TS)
        loaded = oof.load_corrected_oof_export(Path(tmp) / "export")
        payload = loaded["payload"]
        auth_rejected = False
        try:
            oof.load_corrected_oof_export(
                Path(tmp) / "export", require_authoritative=True)
        except oof.DirectOOFError:
            auth_rejected = True
        scenarios.append({
            "id": "normal_oof_export_fixture_only_diagnostic",
            "description": "normal corrected OOF fit/export on synthetic genuine-structure revisions emits calibration evidence but no real authority",
            "expected": {
                "caseCount": payload["caseCount"],
                "evidenceKind": payload["evidenceKind"],
                "syntheticOnly": payload["syntheticOnly"],
                "notRealEvidence": payload["notRealEvidence"],
                "authorization": payload["authorization"],
                "historicalIssuedForecastClaim":
                    payload["historicalIssuedForecastClaim"],
                "reconstructionExecutionTimestamp":
                    payload["reconstructionExecutionTimestamp"],
                "blockCalibration": [{
                    "blockId": block_item["blockId"],
                    "calibrationMode": block_item["calibrationMode"],
                    "calibrationInformationCutoff":
                        block_item["calibrationInformationCutoff"],
                    "calibrationArtifactSha256":
                        block_item.get("calibrationArtifactSha256"),
                    "calibrationAuthoritativeFitEligible":
                        block_item.get("calibrationAuthoritativeFitEligible"),
                    "calibrationDiagnosticOnly":
                        block_item.get("calibrationDiagnosticOnly"),
                    "tuningSourceInformationCutoff":
                        block_item.get("tuningInformationCutoff"),
                    "tuningMaxConsumedLabelAvailableAt":
                        block_item.get("tuningMaxConsumedLabelAvailableAt"),
                } for block_item in payload["fitBlocks"]],
                "authoritativeLoadRejected": auth_rejected,
                "blockers": payload["blockers"],
            },
        })

    return {
        "fixtureVersion": "c21a-earlier-label-cutoff-fixture-1",
        "contractVersion": oof.EARLIER_LABEL_CUTOFF_CONTRACT_VERSION,
        "classification": "synthetic_contract_only_not_real_evidence",
        "syntheticOnly": True,
        "notRealEvidence": True,
        "realEvidence": False,
        "generatedAtUtc": datetime.now(timezone.utc).isoformat(),
        "scoringWeights": WEIGHTS,
        "scoringVersion": SCORING_VERSION,
        "policyCutoffRule": (
            "latest resolved information cutoff strictly before earliest "
            "evaluated origin; label revision availability at exact origin is "
            "ineligible"),
        "calibrationArtifactCutoffRule": (
            "calibrationInformationCutoff records actual maximum consumed "
            "label availability (never maximum target date); "
            "labelResolutionInformationCutoff records the policy cutoff"),
        "scenarios": scenarios,
    }


if __name__ == "__main__":
    output = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(
        "c21a-earlier-label-cutoff-fixture.json")
    payload = build_fixture()
    output.write_text(json.dumps(
        payload, indent=2, sort_keys=True, allow_nan=False) + "\n",
        encoding="utf-8")
    print(json.dumps({
        "output": str(output),
        "scenarioCount": len(payload["scenarios"]),
        "syntheticOnly": payload["syntheticOnly"],
    }, sort_keys=True))
