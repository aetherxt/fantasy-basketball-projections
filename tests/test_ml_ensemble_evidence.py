"""Acceptance and rejection tests for A10a strict ensemble evidence checks.

All packages used here are synthetic contract fixtures only - not real
evidence, not fitted models and not activation claims.
"""
from __future__ import annotations

import copy
import json
import math
import tempfile
import unittest
from datetime import date, timedelta
from pathlib import Path

import numpy as np

from . import ml_ensemble as me
from . import ml_ensemble_evidence as ev
from . import ml_features as mf
from . import ml_prediction_contract as mpc
from . import ml_replay as mr
from . import model as model_module
from . import replay_origin as replay
from . import scoring_line as sl

PRIMARY_WEIGHTS = dict(mr.PRIMARY_WEIGHTS)
PRIMARY_VERSION = mr.PRIMARY_SCORING_VERSION


def _package(kind="score_only"):
    return ev.build_synthetic_evidence_package(ensemble_kind=kind)


def build_source_complete_contract_inputs(*, origin, target_day, player_id, game_id,
                                       scoring_version, universe):
    """Build structural C01 source-complete fixture inputs for one case."""
    """Structural contract rows for every consumed feature family."""
    origin_base = replay.parse_timestamp(origin)
    def ts(hours): return (origin_base - timedelta(hours=hours)).isoformat()
    features = [None] * len(mf.FEATURE_COLUMNS)
    def setv(name, value):
        features[mf.FEATURE_INDEX[name]] = value
    # Zero-history rookie path with explicit empty-history proof.
    setv("history_played_count", 0.0)
    setv("history_played_count_log1p", 0.0)
    setv("history_sparse_lt3", 1.0)
    setv("history_sparse_lt8", 1.0)
    setv("history_sparse_lt20", 1.0)
    setv("history_zero", 1.0)
    for window in mf.WINDOWS:
        setv(f"hist_games_l{window}", 0.0)
    # Origin-known schedule/team identity.
    setv("forecast_lead_hours", 48.0)
    setv("target_scheduled_tipoff_known", 1.0)
    setv("home_away", 1.0)
    setv("home_away_known", 1.0)
    setv("target_team_known", 1.0)
    setv("target_opponent_known", 1.0)
    setv("origin_schedule_matchup_confirmed", 1.0)
    setv("origin_team_membership_verified", 1.0)
    setv("status_reported", 0.0)
    setv("known_status_out", 0.0)
    setv("known_status_doubtful", 0.0)
    setv("known_status_questionable", 0.0)
    setv("known_status_other", 0.0)
    setv("status_override", 0.0)
    setv("context_available", 0.0)
    setv("quarter_games_available", 0.0)
    setv("quarter_available", 0.0)
    setv("closing_games_available", 0.0)
    setv("closing_available", 0.0)
    setv("advanced_available", 0.0)
    setv("opportunity_available", 0.0)
    missingness = [1 if value is None else 0 for value in features]
    flags = {
        "core_history_any_missing": False,
        "role_context_any_missing": True,
        "game_state_any_missing": False,
        "matchup_quarter_any_missing": True,
        "advanced_opportunity_any_missing": True,
        "zero_history": True,
        "sparse_history_lt3": True,
        "sparse_history_lt8": True,
        "sparse_history_lt20": True,
        "hmm_missing": True,
        "context_missing": True,
        "quarter_missing": True,
        "closing_missing": True,
        "advanced_missing": True,
        "opportunity_missing": True,
        "status_unknown": True,
        "home_away_missing": False,
        "scheduled_tipoff_missing": False,
        "rest_gap_missing": True,
        "team_unknown": False,
        "opponent_unknown": False,
        "team_membership_provisional": False,
        "team_membership_ambiguous": False,
        "team_membership_verified": True,
        "schedule_authoritative": True,
        "schedule_non_authoritative": False,
        "matchup_confirmed": True,
        "origin_identity_certified": True,
        "origin_matchup_certified": True,
        "diagnostic_retrospective": False,
        "origin_known_authoritative_matchup": True,
    }
    entries = [
        {"source": "identityRoster",
         "revisionId": f"identity:{origin}",
         "availableAt": ts(1), "evidenceQuality": "recorded_observation",
         "strictPointInTime": True},
        {"source": "schedule", "revisionId": f"sched:{origin}",
         "availableAt": ts(2),
         "evidenceQuality": "verified_source_artifact",
         "strictPointInTime": True},
        {"source": "scoring", "revisionId": f"score:{origin}",
         "availableAt": ts(1), "evidenceQuality": "recorded_observation",
         "strictPointInTime": True},
    ]
    source_map = {
        "appearances": {
            "status": "empty_no_history_rows",
            "explicitFallback": True, "rowCount": 0,
            "eligibleRowCount": 0,
            "emptyHistoryVerified": True,
            "emptyHistoryProof": {
                "origin": origin, "targetDate": target_day,
                "lookupUpperBound": target_day,
                "sourceTable": "appearances",
                "observedRowCount": 0, "eligiblePlayedRowCount": 0,
                "verified": True}},
        "teamGames": {
            "status": "empty_or_unavailable",
            "explicitFallback": True, "rowCount": 0, "contextCount": 0},
        "roleEvents": {
            "status": "no_events_known_at_origin",
            "explicitFallback": True, "eventCount": 0},
        "injuries": {
            "status": "no_report_for_target",
            "explicitFallback": True, "strictPointInTime": True},
        "hmm": {"status": "no_hmm_params_used",
                "explicitFallback": True},
        "quarterEvidence": {
            "status": "empty_or_unavailable_no_quarter_history",
            "explicitFallback": True, "rowCount": 0, "quarterCount": 0},
        "closingEvidence": {
            "status": "empty_or_unavailable_no_closing_history",
            "explicitFallback": True, "rowCount": 0, "closingCount": 0},
        "advancedStats": {"status": "disabled_not_requested",
                          "explicitFallback": True},
        "opportunityFeatures": {"status": "disabled_not_requested",
                                "explicitFallback": True},
    }
    provenance = mf.make_case_input_provenance(
        entries, origin=origin,
        player_id=player_id, game_id=game_id,
        target_date=target_day, sources=source_map,
        features=features, missingness=missingness,
        missingness_flags=flags, case_universe=universe,
        scoring_version=scoring_version)
    return features, missingness, flags, provenance

    return features, missingness, flags, provenance


def build_real_contract_package():
    """Build a contract-shaped real-mode package with full frozen manifests.

    The underlying values remain synthetic contract fixture data (this helper
    never claims real prediction evidence); the package exercises the strict
    real-package binding path and is labelled with fixture provenance.
    """
    package = ev.build_synthetic_evidence_package(
        ensemble_kind="score_only", min_draw_count=320)
    scoring_weights = dict(package["scoringWeights"])
    scoring_version = package["scoringVersion"]
    league_id = package["leagueId"]
    package.pop("syntheticOnly", None)
    package.pop("notRealEvidence", None)
    package["evidenceKind"] = "real"
    package["minDrawCount"] = 320
    package["provenance"] = {
        "source": "b03a_contract_observations", "realEvidence": True,
        "contractFixtureOnly": True}
    # Real weight/calibration artifacts require a B04 consumed-input ledger;
    # drop the synthetic fixture artifacts so the pipeline fits real-shaped
    # artifacts through the authoritative ledger path.
    package.pop("weights", None)
    package.pop("calibration", None)
    comp0 = package["componentIds"][0]
    base_records = {record["caseId"]: record
                    for record in package["components"][comp0]["cases"]}
    universe = mf.make_origin_universe_record()
    from datetime import timedelta

    cases_by_id = {}
    outcomes = {}
    for case_id in sorted(base_records):
        base = base_records[case_id]
        origin = base["origin"]
        target_day = base["targetDate"]
        features, missingness, flags, provenance = build_source_complete_contract_inputs(
            origin=origin, target_day=target_day,
            player_id=base["playerId"], game_id=base["gameId"],
            scoring_version=scoring_version, universe=universe)
        team = "fixture-team-home"
        opponent = "fixture-team-away"
        outcome = copy.deepcopy(base["outcome"])
        outcome.update({
            "outcomeRevisionVersion": mf.OUTCOME_REVISION_VERSION,
            "revisionContractVersion": mf.REVISION_CONTRACT_VERSION,
            "revisionId": f"outcome-rev:{base['outcomeId']}",
            "revisionSource": "appearances",
            "revisionKnownFrom": target_day + "T23:00:00+00:00",
            "authoritative": True,
            "diagnosticOnly": False,
        })
        outcomes[base["outcomeId"]] = outcome
        cases_by_id[case_id] = {
            "caseId": case_id, "outcomeId": base["outcomeId"],
            "origin": origin, "targetDate": target_day,
            "gameId": base["gameId"], "playerId": base["playerId"],
            "team": team, "opponent": opponent,
            "league": league_id, "leagueId": league_id,
            "season": mf.season_for_date(target_day),
            "scoringVersion": scoring_version,
            "featureVersion": mf.FEATURE_VERSION,
            "featureColumnsSha256": mf.feature_columns_sha256(),
            "featureVectorLength": len(mf.FEATURE_COLUMNS),
            "features": features,
            "missingness": missingness,
            "missingnessFlags": flags,
            "originVersion": replay.ORIGIN_VERSION,
            "split": base["split"], "evaluationSplit": base["split"],
            "caseWeight": base["caseWeight"],
            "caseUniverse": copy.deepcopy(universe),
            "inputProvenance": provenance,
            "sourceObservations": mf.canonical_source_observations(provenance),
            "coverage": {
                **mf.make_origin_universe_coverage(
                    universe, team=team, opponent=opponent),
                "missingnessFlags": copy.deepcopy(flags),
            },
            "outcome": outcome,
        }
    manifest_cases = copy.deepcopy(list(cases_by_id.values()))
    # C25 retained revision source rows for the contract fixture labels.
    source_rows = []
    for outcome in outcomes.values():
        row = {
            "player": outcome["playerId"], "game": outcome["gameId"],
            "date": outcome["targetDate"], "status": outcome["status"],
            "min": outcome.get("minutes"),
            "disciplineVerified": outcome.get("disciplineVerified"),
            "known_from": outcome["revisionKnownFrom"],
            "current": True,
        }
        row.update(copy.deepcopy(outcome.get("boxScore") or {}))
        source_rows.append(row)
    source_store = mf._c25_engineering_sqlite_fixture_store(source_rows)
    split_manifest = mr.build_corrected_split_manifest(
        manifest_cases, outcomes, store=source_store,
        scoring_weights=scoring_weights,
        scoring_version=scoring_version, league=league_id, season="2026",
        require_authoritative=True, include_membership_entries=True,
        include_outcome_ids=True, validate_each_case=False,
        folds=[dict(item) for item in mf.ROLLING_FOLDS], refit_periods=[],
        execution_timestamp="2026-12-22T00:00:00+00:00",
        generated_at_utc="2026-12-22T00:00:00Z")
    for case in manifest_cases:
        target = cases_by_id[case["caseId"]]
        target["caseWeight"] = float(
            case.get("caseWeight", case.get("correctedCaseWeight",
                                            target["caseWeight"])))
    for bundle in package["components"].values():
        bundle["provenance"] = {
            "source": "b03a_contract_observations", "realEvidence": True,
            "contractFixtureOnly": True}
        bundle["sourceVersions"] = {"contractFixture": "b03a-1"}
        for record in bundle["cases"]:
            case = cases_by_id[record["caseId"]]
            record["team"] = case["team"]
            record["opponent"] = case["opponent"]
            record["inputProvenance"] = copy.deepcopy(
                case["inputProvenance"])
            record["caseUniverse"] = copy.deepcopy(case["caseUniverse"])
            record["coverage"] = copy.deepcopy(case["coverage"])
            record["sourceObservations"] = copy.deepcopy(
                case["sourceObservations"])
            record["caseWeight"] = case["caseWeight"]
            record["outcome"] = copy.deepcopy(outcomes[record["outcomeId"]])
    case_manifest = mr.build_canonical_case_manifest(
        manifest_cases, outcomes, split_manifest=split_manifest,
        scoring_weights=scoring_weights, scoring_version=scoring_version,
        league_id=league_id, generated_at_utc="2026-12-22T00:00:00Z",
        require_authoritative_cases=True)
    package["splitManifest"] = split_manifest
    package["caseManifest"] = case_manifest
    return package


def _rehash_case_manifest(case_manifest):
    case_manifest["caseManifestSha256"] = None
    case_manifest["immutability"]["generatedManifestSha256"] = None
    digest = ev._sha256_json(case_manifest)
    case_manifest["caseManifestSha256"] = digest
    case_manifest["immutability"]["generatedManifestSha256"] = digest
    return case_manifest


def _rehash_manifest_row_and_case_manifest(case_manifest, row):
    row_payload = {key: value for key, value in row.items()
                   if key != "caseSha256"}
    row["caseSha256"] = ev._sha256_json(row_payload)
    case_manifest["casesSha256"] = ev._sha256_json(sorted(
        case_manifest["cases"], key=lambda item: item["caseId"]))
    return _rehash_case_manifest(case_manifest)


def _records(package, *, component_id=None, target_date=None, player_id=None,
             game_id=None, origin=None, fold=None):
    found = []
    component_ids = ([component_id] if component_id is not None
                     else list(package["components"]))
    for cid in component_ids:
        bundle = package["components"][cid]
        for record in bundle["cases"]:
            if target_date is not None and record["targetDate"] != target_date:
                continue
            if player_id is not None and record["playerId"] != player_id:
                continue
            if game_id is not None and record["gameId"] != game_id:
                continue
            if origin is not None and record["origin"] != origin:
                continue
            if fold is not None and int(record["fold"]) != int(fold):
                continue
            found.append((cid, bundle, record))
    return found


def _one_record(package, **kwargs):
    records = _records(package, **kwargs)
    assert len(records) == 1, f"expected one record for {kwargs}, got {len(records)}"
    return records[0]


def _replace_outcome_line(record, line, weights):
    actual = ev._score_line(line, weights, minutes=record["outcome"].get("minutes", 32.5))
    record["outcome"]["boxScore"] = {
        field: int(line[field]) for field in model_module.COUNTS}
    record["outcome"]["actualScore"] = actual
    record["outcome"]["actual"] = actual


def _set_fit_manifest_for_case(package, *, target_date, player_id, game_id,
                               manifest, component_id=None, origin=None):
    for cid, bundle, record in _records(
            package, component_id=component_id, target_date=target_date,
            player_id=player_id, game_id=game_id, origin=origin):
        record["fitManifest"] = copy.deepcopy(manifest)
        record["trainingCutoff"] = manifest["fitInformationCutoff"]
        record["calibrationCutoff"] = manifest.get("calibrationInformationCutoff",
                                                   manifest["fitInformationCutoff"])
        record["artifactCutoffs"] = copy.deepcopy(manifest.get("artifactCutoffs") or {})
        prediction = record.get("prediction")
        if isinstance(prediction, dict):
            prediction["trainingCutoff"] = manifest["fitInformationCutoff"]
    return package


def _rebuild_manifest(component_id, fold, fit_cutoff, *, training_ids=None,
                      date_from=mf.SPLIT_TRAINING[0], date_to=None,
                      extra_cutoffs=None):
    if date_to is None:
        date_to = replay.resolve_cutoff(
            fit_cutoff, label="fit cutoff")["latestIncludedDate"]
    if training_ids is None:
        training_ids = [
            "synthetic_training_outcome|2025-12-01|ptrain|gtrain"]
        if isinstance(fold, int) and fold > 1:
            # Earlier fold outcomes are valid training evidence for this fold.
            for prior in range(1, min(fold, 5)):
                session = ev._synthetic_case_specs()
                for spec in session:
                    if int(spec["fold"]) == prior:
                        oid = mf.outcome_id(
                            spec["targetDate"], spec["gameId"], spec["playerId"])
                        if oid not in training_ids:
                            training_ids.append(oid)
    return ev._synthetic_fit_manifest(
        component_id=component_id, fold=fold, fit_cutoff=fit_cutoff,
        training_ids=training_ids, date_from=date_from, date_to=date_to,
        extra_cutoffs=extra_cutoffs)


def _make_direct_fallback_valid(package, *, target_date="2026-10-05",
                                player_id="pdevmulti", game_id="gdevm1"):
    """Turn one usable score-only direct prediction into a genuine fallback."""
    for cid, bundle, record in _records(
            package, component_id="task2_direct_score",
            target_date=target_date, player_id=player_id, game_id=game_id):
        pred = record["prediction"]
        scores = [float(value) for value in pred["scoreDraws"]]
        scoring_id = mpc.scoring_identity(PRIMARY_VERSION, PRIMARY_WEIGHTS)
        meta = mpc.build_fallback_metadata(
            source="empirical_donor_fallback",
            version="synthetic-donor-1",
            reason="component_unavailable_donor_fallback",
            usable_draw_count=len(scores),
            scoring_version=PRIMARY_VERSION,
            scoring_weights=PRIMARY_WEIGHTS,
            delegated_to_released=False)
        pred["status"] = "fallback"
        pred["reason"] = meta["reason"]
        pred["coverage"] = {
            "status": "fallback", "reason": meta["reason"],
            "fallback": copy.deepcopy(meta),
        }
        pred["fallbackMetadata"] = copy.deepcopy(meta)
        pred.pop("predictionOutcome", None)
        pred["predictionOutcome"] = mpc.build_prediction_outcome(
            pred, scoring_weights=PRIMARY_WEIGHTS)
        assert pred["predictionOutcome"]["status"] == "fallback"


class SyntheticPackageValidationTests(unittest.TestCase):
    def test_valid_score_only_package_counts_folds_weekly_and_compact(self):
        package = _package("score_only")
        validated = ev.validate_ensemble_package(package)
        self.assertEqual(validated["validatorVersion"],
                         ev.EVIDENCE_VALIDATOR_VERSION)
        self.assertEqual(validated["activationStatus"],
                         "experimental_not_activated")
        self.assertTrue(validated["defaultModelUnchanged"])
        self.assertTrue(validated["syntheticOnly"])
        counts = validated["caseAccounting"]
        self.assertEqual(counts["evaluationCases"], 15)
        self.assertEqual(counts["eligiblePlayedCases"], 14)
        self.assertEqual(counts["nonPlayedOutcomes"], 1)
        self.assertEqual(counts["allEligibleScoredCases"], 14)
        self.assertEqual(counts["usableStrictScoredCases"], 11)
        self.assertEqual(counts["fallbackScoredCases"], 2)
        self.assertEqual(counts["officialStatusZeroScoredCases"], 1)
        self.assertEqual(counts["excludedEligibleCases"], 0)
        self.assertEqual(counts["commonUsableScoredCases"], 11)
        self.assertEqual(counts["commonUsableAllConfiguredComponentCases"], 11)
        self.assertGreaterEqual(counts["distinctEligibleOutcomes"], 13)
        self.assertGreaterEqual(counts["distinctEligibleGames"], 13)
        self.assertGreaterEqual(counts["distinctEligibleWeeks"], 12)
        # Distinct games/weeks/outcomes per fold before fitting.
        for fold in ("1", "2", "3", "4"):
            entry = validated["folds"][fold]
            self.assertTrue(entry["isEarlierFitFold"])
            self.assertGreaterEqual(entry["distinctGames"], 1)
            self.assertGreaterEqual(entry["distinctWeeks"], 1)
            self.assertGreaterEqual(entry["beforeFitting"]["distinctGames"], 1)
            self.assertGreaterEqual(entry["beforeFitting"]["distinctWeeks"], 1)
            self.assertGreaterEqual(entry["commonUsableCases"], 1)
            self.assertTrue(entry["fitCutoffBeforeEarliestOrigin"])
        self.assertEqual(validated["folds"]["1"]["distinctGames"], 3)
        self.assertEqual(validated["folds"]["1"]["distinctWeeks"], 3)
        self.assertEqual(validated["folds"]["2"]["distinctWeeks"], 2)
        self.assertFalse(validated["folds"]["5"]["isEarlierFitFold"])
        self.assertFalse(validated["folds"]["6"]["isEarlierFitFold"])
        self.assertEqual(validated["folds"]["5"]["distinctGames"], 3)
        self.assertEqual(validated["folds"]["5"]["distinctWeeks"], 2)
        # A04a coverage contract/denominators integration.
        coverage = validated["coverage"]
        self.assertEqual(coverage["contractVersion"], mpc.CONTRACT_VERSION)
        self.assertEqual(coverage["counts"]["allEligibleScoredCases"], 14)
        self.assertEqual(coverage["counts"]["fallbackScoredCases"], 2)
        self.assertEqual(coverage["counts"]["officialStatusZeroScoredCases"], 1)
        self.assertIn("allEligible", coverage["denominators"])
        self.assertIn("commonUsable", coverage["denominators"])
        self.assertEqual(coverage["commonUsable"]["cases"], 11)
        self.assertEqual(coverage["counts"]["eligiblePlayedCases"], 14)
        # Fallback authority/accounting.
        fallback = validated["fallbackAccounting"]
        self.assertEqual(fallback["fallbackScoredCases"], 2)
        self.assertEqual(fallback["policy"], "renormalize")
        self.assertGreaterEqual(fallback["renormalizedCases"], 1)
        self.assertIn("component_unavailable_released_fallback",
                      fallback["fallbackReasons"])
        self.assertIn("task3_forest_box",
                      fallback["delegatedReleasedComponentIds"])
        self.assertIn("task3_forest_box", fallback["nonIndependentComponentIds"])
        self.assertIn("task2_direct_score",
                      validated["effectiveWeights"]["independentComponentIds"])
        # Missing component/feature reasons.
        missing = validated["missing"]
        self.assertGreaterEqual(missing["missingFeatureReasons"].get(
            "missing_feature_columns", 0), 1)
        self.assertEqual(
            missing["byComponent"]["task2_direct_score"]["excludedCases"], 1)
        # Representation separation.
        rep = validated["representation"]
        self.assertTrue(rep["scoreOnlyEnsemble"])
        self.assertFalse(rep["rescoreableEnsemble"])
        self.assertEqual(rep["scoreOnlyComponentIds"], ["task2_direct_score"])
        self.assertEqual(sorted(rep["rescoreableComponentIds"]),
                         ["released_baseline", "task3_forest_box"])
        self.assertFalse(rep["allComponentsRescoreable"])
        self.assertFalse(rep["scoreOnlyComponentsExposeBoxes"])
        # A17a outcome evidence states separated (DNP not scored; official zero).
        outcome_counts = validated["outcomeEvidence"]["counts"]
        self.assertEqual(outcome_counts["verifiedDnpCases"], 1)
        self.assertEqual(outcome_counts["officialOverrideCases"], 1)
        self.assertEqual(outcome_counts["verifiedPlayedCases"], 13)
        self.assertGreaterEqual(outcome_counts["authoritativeCases"], 13)
        # Weekly coverage fields: one-game and multi-game player-weeks.
        weekly = validated["weeklyCoverage"]
        self.assertGreaterEqual(weekly["oneGamePlayerWeeks"], 10)
        self.assertEqual(weekly["multiGamePlayerWeeks"], 1)
        self.assertEqual(weekly["maxGamesPerPlayerWeek"], 2)
        multi = [item for item in weekly["playerWeeks"].values()
                 if item["playerId"] == "pdevmulti"]
        self.assertEqual(len(multi), 1)
        self.assertEqual(multi[0]["gameCount"], 2)
        self.assertTrue(multi[0]["multiGame"])
        self.assertEqual(sorted(multi[0]["games"]), ["gdevm1", "gdevm2"])
        for field in ("distinctWeeks", "weeks", "playerWeeks",
                      "oneGamePlayerWeeks", "multiGamePlayerWeeks",
                      "maxGamesPerPlayerWeek"):
            self.assertIn(field, weekly)
        for week_entry in weekly["weeks"].values():
            for field in ("weekBlock", "startDate", "endDate", "caseCount",
                          "eligibleCaseCount", "distinctOutcomes",
                          "distinctGames", "distinctPlayers", "games",
                          "playerGameCounts", "oneGamePlayerWeeks",
                          "multiGamePlayerWeeks", "maxGamesPerPlayerWeek"):
                self.assertIn(field, week_entry)
        # Compact summary is JSON-safe and has no raw predictive draws.
        compact = ev.compact_evidence_summary(validated)
        encoded = json.dumps(compact, allow_nan=False)
        self.assertNotIn('"scoreDraws"', encoded)
        self.assertNotIn('"boxScoreDraws"', encoded)
        self.assertNotIn('"minutesDraws"', encoded)
        self.assertEqual(compact["identity"],
                         validated["identity"])
        # Cohort compatible with existing fit/evaluate helpers.
        cohort = validated["cohort"]
        self.assertEqual(len(cohort["cases"]), 15)
        self.assertEqual(len(cohort["eligibleCases"]), 14)
        self.assertEqual(cohort["baselineComponentId"], "released_baseline")
        self.assertEqual(set(cohort["componentIds"]),
                         {"released_baseline", "task2_direct_score",
                          "task3_forest_box"})
        case_with_direct = next(
            case for case in cohort["cases"]
            if case["gameId"] == "gdevs1")
        self.assertEqual(
            case_with_direct["components"]["task2_direct_score"]["status"],
            "excluded")
        self.assertEqual(case_with_direct["caseDecision"]["status"], "fallback")

    def test_valid_rescoreable_box_package_and_separation(self):
        package = _package("rescoreable_box")
        validated = ev.validate_ensemble_package(package)
        rep = validated["representation"]
        self.assertTrue(rep["rescoreableEnsemble"])
        self.assertFalse(rep["scoreOnlyEnsemble"])
        self.assertTrue(rep["allComponentsRescoreable"])
        self.assertEqual(rep["scoreOnlyComponentIds"], [])
        self.assertEqual(set(rep["rescoreableComponentIds"]),
                         {"released_baseline", "task3_forest_box"})
        counts = validated["caseAccounting"]
        self.assertEqual(counts["eligiblePlayedCases"], 14)
        self.assertEqual(counts["usableStrictScoredCases"], 12)
        self.assertEqual(counts["fallbackScoredCases"], 1)
        self.assertEqual(counts["officialStatusZeroScoredCases"], 1)
        for cid in validated["componentIds"]:
            for case in validated["cohort"]["cases"]:
                component = case["components"][cid]
                if component["status"] in ("usable", "fallback"):
                    self.assertIsNotNone(component["boxFields"])
        # Score-only ensemble preserves direct separation without inventing box
        # fields for score-only output.
        score_validated = ev.validate_ensemble_package(_package("score_only"))
        self.assertFalse(score_validated["representation"]["allComponentsRescoreable"])
        self.assertIn("task2_direct_score",
                      score_validated["representation"]["scoreOnlyComponentIds"])
        score_case = score_validated["cohort"]["cases"][0]
        self.assertIsNone(
            score_case["components"]["task2_direct_score"]["boxFields"])
        self.assertIsNone(
            score_case["components"]["task2_direct_score"]["minutesDraws"])

    def test_score_only_fallback_without_boxes_is_valid_and_counted(self):
        package = _package("score_only")
        _make_direct_fallback_valid(package)
        validated = ev.validate_ensemble_package(package)
        counts = validated["caseAccounting"]
        self.assertEqual(counts["fallbackScoredCases"], 3)
        self.assertGreaterEqual(
            validated["fallbackAccounting"]["fallbackReasons"].get(
                "component_unavailable_donor_fallback", 0), 1)
        self.assertIn("empirical_donor_fallback",
                      validated["fallbackAccounting"]["fallbackSources"])
        entry = validated["componentAccounting"]["task2_direct_score"]
        self.assertGreaterEqual(entry["fallbackCases"], 1)
        case = next(case for case in validated["cohort"]["cases"]
                    if case["gameId"] == "gdevm1")
        direct = case["components"]["task2_direct_score"]
        self.assertEqual(direct["status"], "fallback")
        self.assertTrue(direct["explicitFallback"])
        self.assertIsNone(direct["boxFields"])
        self.assertIsNone(direct["minutesDraws"])
        self.assertIn("task2_direct_score",
                      validated["fallbackAccounting"]["nonIndependentComponentIds"])

    def test_all_weight_on_one_component_and_zero_weights_valid(self):
        package = _package("score_only")
        weights = {"released_baseline": 1.0, "task2_direct_score": 0.0,
                   "task3_forest_box": 0.0}
        package["weights"]["weights"] = weights
        package["weights"]["weightsVector"] = [
            weights[cid] for cid in package["componentIds"]]
        validated = ev.validate_ensemble_package(package)
        self.assertEqual(validated["effectiveWeights"]["configuredWeights"],
                         weights)
        self.assertTrue(validated["effectiveWeights"][
            "allEffectiveWeightSumsValid"])
        self.assertEqual(validated["effectiveWeights"][
            "effectiveWeightSignatures"],
            {json.dumps({"released_baseline": 1.0}, sort_keys=True,
                        separators=(",", ":")): 14})
        case = next(case for case in validated["cohort"]["cases"]
                    if case["gameId"] == "gdevs1")
        self.assertEqual(case["caseDecision"]["effectiveWeights"],
                         {"released_baseline": 1.0})
        self.assertEqual(case["caseDecision"]["status"], "usable")
        # All-zero / non-simplex and component mismatch rejections.
        bad = _package("score_only")
        bad["weights"]["weights"] = {
            "released_baseline": 0.0, "task2_direct_score": 0.0,
            "task3_forest_box": 0.0}
        with self.assertRaises(ev.EnsembleEvidenceError) as ctx:
            ev.validate_ensemble_package(bad)
        self.assertEqual(ctx.exception.code, "weights_not_simplex")
        bad = _package("score_only")
        bad["weights"]["weights"] = {"released_baseline": 1.0}
        with self.assertRaises(ev.EnsembleEvidenceError) as ctx:
            ev.validate_ensemble_package(bad)
        self.assertEqual(ctx.exception.code, "weight_component_mismatch")

    def test_deterministic_identity_and_manifest_hash(self):
        package = _package("score_only")
        first = ev.validate_ensemble_package(package)
        # Reverse component/case order and componentIds declaration; identity
        # and manifest hash must remain identical.
        shuffled = copy.deepcopy(package)
        shuffled["componentIds"] = list(reversed(shuffled["componentIds"]))
        shuffled["components"] = {
            key: shuffled["components"][key]
            for key in reversed(list(shuffled["components"]))}
        for bundle in shuffled["components"].values():
            bundle["cases"] = list(reversed(bundle["cases"]))
            bundle["fitManifests"] = {
                key: bundle["fitManifests"][key]
                for key in reversed(list(bundle["fitManifests"]))}
        second = ev.validate_ensemble_package(shuffled)
        self.assertEqual(first["identity"]["identitySha256"],
                         second["identity"]["identitySha256"])
        self.assertEqual(first["identity"]["manifestSha256"],
                         second["identity"]["manifestSha256"])
        self.assertEqual(ev.package_identity(first), ev.package_identity(second))
        self.assertEqual(len(first["identity"]["manifestSha256"]), 64)
        self.assertEqual(len(first["identity"]["identitySha256"]), 64)
        # Mutating canonical identity, scoring or outcome changes the hashes.
        mutated = copy.deepcopy(package)
        for _, _, rec in _records(
                mutated, target_date="2026-02-02", player_id="p20w",
                game_id="g20w"):
            rec["caseWeight"] = 0.9
        other = ev.validate_ensemble_package(
            mutated, require_outcome_weight_sum_one=False)
        self.assertNotEqual(first["identity"]["identitySha256"],
                            other["identity"]["identitySha256"])
        self.assertNotEqual(first["identity"]["manifestSha256"],
                            other["identity"]["manifestSha256"])

    def test_canonical_repeat_lead_ties_and_exact_scoring(self):
        package = _package("score_only")
        # Repeated lead origins must carry distinct caseIds with weights .5/.5
        # for the same outcomeId and deterministic outcome evidence.
        records = _records(package, component_id="released_baseline",
                           target_date="2026-01-05", player_id="p10w",
                           game_id="g10w")
        self.assertEqual(len(records), 2)
        origins = sorted(record["origin"] for _, _, record in records)
        self.assertNotEqual(origins[0], origins[1])
        self.assertEqual({record["outcomeId"] for _, _, record in records},
                         {"2026-01-05|g10w|p10w"})
        self.assertAlmostEqual(
            sum(record["caseWeight"] for _, _, record in records), 1.0)
        # Component draw ties are preserved exactly (no dedup/rounding).
        mutation = copy.deepcopy(package)
        for cid, bundle, record in _records(
                mutation, component_id="task2_direct_score",
                target_date="2026-02-02", player_id="p20w", game_id="g20w"):
            record["prediction"]["scoreDraws"] = [12.5, 12.5, 12.5, 12.5]
            record["prediction"].pop("predictionOutcome", None)
        validated = ev.validate_ensemble_package(mutation)
        case = next(case for case in validated["cohort"]["cases"]
                    if case["gameId"] == "g20w")
        np.testing.assert_allclose(
            case["components"]["task2_direct_score"]["scoreDraws"],
            [12.5, 12.5, 12.5, 12.5])
        # Exact cutoff boundary and ties in outcome score recomputation.
        self.assertTrue(replay.cutoff_precedes_origin(
            "2025-12-31T23:59:59+00:00", "2026-01-01T00:00:00+00:00"))
        self.assertFalse(replay.cutoff_precedes_origin(
            "2026-01-01T00:00:00+00:00", "2026-01-01T00:00:00+00:00"))
        self.assertEqual(
            ev.package_identity(validated)["manifestSha256"],
            ev.package_identity(ev.validate_ensemble_package(mutation))[
                "manifestSha256"])

    def test_rescoreable_box_cross_scoring_rescore_and_actual_scoring(self):
        package = _package("rescoreable_box")
        alternate_weights = dict(mr.ALTERNATE_WEIGHTS)
        alternate_version = mr.ALTERNATE_SCORING_VERSION
        for cid, bundle, record in _records(
                package, component_id="released_baseline",
                target_date="2026-02-02", player_id="p20w", game_id="g20w"):
            pred = record["prediction"]
            box = pred["boxScoreDraws"]
            minutes = pred["minutesDraws"]
            fields = {
                field: np.asarray(box[field], dtype=np.int64)
                for field in sl.COUNT_FIELDS}
            local = sl.score_box_arrays(
                fields, alternate_weights, minutes=minutes)
            pred["scoringVersion"] = alternate_version
            pred["scoreDraws"] = [float(value) for value in local]
            pred.pop("predictionOutcome", None)
            pred["predictionOutcome"] = mpc.build_prediction_outcome(
                pred, scoring_weights=alternate_weights)
        validated = ev.validate_ensemble_package(
            package, scoring_weights=PRIMARY_WEIGHTS,
            scoring_version=PRIMARY_VERSION)
        case = next(case for case in validated["cohort"]["cases"]
                    if case["gameId"] == "g20w")
        baseline = case["components"]["released_baseline"]
        self.assertTrue(baseline["rescored"])
        self.assertEqual(baseline["outputScoringVersion"], alternate_version)
        # Rescored scores equal direct canonical primary scoring.
        self.assertTrue(validated["representation"]["rescoredComponentCases"][
            "released_baseline"] >= 1)

    def test_load_ensemble_package_and_standalone_weight_validator(self):
        package = _package("score_only")
        validated = ev.validate_ensemble_package(package)
        with tempfile.TemporaryDirectory(prefix="a10a-load-") as tmp:
            path = Path(tmp) / "package.json"
            path.write_text(json.dumps(package), encoding="utf-8")
            loaded = ev.load_ensemble_package(path)
            self.assertEqual(loaded["identity"]["manifestSha256"],
                             validated["identity"]["manifestSha256"])
            self.assertEqual(loaded["source"]["path"], str(path))
            gz_path = Path(tmp) / "package.json.gz"
            import gzip
            gz_path.write_bytes(gzip.compress(path.read_bytes()))
            loaded_gz = ev.load_ensemble_package(gz_path)
            self.assertEqual(loaded_gz["identity"]["manifestSha256"],
                             validated["identity"]["manifestSha256"])
        artifact = copy.deepcopy(package["weights"])
        standalone = ev.validate_ensemble_weight_artifact(
            artifact, validated["cohort"],
            component_ids=validated["componentIds"],
            scoring_version=validated["scoringVersion"],
            scoring_weights=validated["scoringWeights"],
            baseline_component_id=validated["baselineComponentId"])
        self.assertTrue(standalone["valid"])
        self.assertTrue(standalone["precedesEarliestEvaluationOrigin"])
        self.assertEqual(standalone["weights"], artifact["weights"])

    def test_valid_minimal_split_manifest_and_official_policy_failure(self):
        package = _package("score_only")
        computed_folds = {
            "1": {"fold": 1, "caseCount": 4, "distinctGames": 3,
                  "distinctWeeks": 3},
            "2": {"fold": 2, "caseCount": 2, "distinctGames": 2,
                  "distinctWeeks": 2},
            "3": {"fold": 3, "caseCount": 2, "distinctGames": 2,
                  "distinctWeeks": 2},
            "4": {"fold": 4, "caseCount": 2, "distinctGames": 2,
                  "distinctWeeks": 2},
        }
        fold_windows = {int(item["fold"]): item for item in mf.ROLLING_FOLDS}
        rolling = []
        for fold_number in range(1, 7):
            base = {
                "fold": fold_number,
                "trainEnd": fold_windows[fold_number]["trainEnd"],
                "validationStart": fold_windows[fold_number]["validationStart"],
                "validationEnd": fold_windows[fold_number]["validationEnd"],
                "validation": {"entries": []},
            }
            if str(fold_number) in computed_folds:
                base.update(computed_folds[str(fold_number)])
            rolling.append(base)
        package["splitManifest"] = {
            "splitManifestVersion": mr.CORRECTED_SPLIT_MANIFEST_VERSION,
            "predeclarationVersion": mr.CORRECTED_PREDECLARATION_VERSION,
            "predeclaration": {
                "predeclarationVersion": mr.CORRECTED_PREDECLARATION_VERSION,
                "correctedSplits": mr.corrected_split_definitions(),
            },
            "splits": {
                name: {"start": spec["start"], "end": spec["end"]}
                for name, spec in mr.corrected_split_definitions().items()},
            "outcomeIdsDisjoint": True,
            "datesDisjoint": True,
            "caseWeightPolicy": "per_outcome_origins_sum_to_one",
            "rollingFolds": rolling,
        }
        validated = ev.validate_ensemble_package(package)
        self.assertTrue(validated["splitManifest"][
            "splitManifestVersion"] == mr.CORRECTED_SPLIT_MANIFEST_VERSION)
        package["splitManifest"]["rollingFolds"][0]["distinctGames"] = 99
        with self.assertRaises(ev.EnsembleEvidenceError) as ctx:
            ev.validate_ensemble_package(package)
        self.assertEqual(ctx.exception.code, "split_manifest_mismatch")


class RealPackageCaseBindingTests(unittest.TestCase):
    def assertRejects(self, package, code, **kwargs):
        # Structural validation of the real-format contract fixture runs in the
        # explicit non-authoritative contract_fixture mode.  Production real
        # mode on the same fixture is rejected by the dedicated C02 tests.
        kwargs.setdefault("validation_mode", "contract_fixture")
        with self.assertRaises(ev.EnsembleEvidenceError) as ctx:
            ev.validate_ensemble_package(
                package, min_draw_count=4, **kwargs)
        self.assertEqual(ctx.exception.code, code,
                         f"expected {code}, got {ctx.exception.code}: "
                         f"{ctx.exception}")
        return ctx.exception

    def test_valid_real_package_binds_manifest_provenance_and_universe(self):
        package = build_real_contract_package()
        # Audit probe: production real mode rejects the explicitly marked
        # contract fixture with an explicit conflict reason.
        with self.assertRaises(ev.EnsembleEvidenceError) as ctx:
            ev.validate_ensemble_package(package, min_draw_count=4)
        self.assertEqual(ctx.exception.code, "synthetic_real_evidence_conflict")
        # Structural schema checks run only in the explicit non-authoritative
        # contract-fixture validation mode and can never claim real authority.
        validated = ev.validate_ensemble_package(
            package, min_draw_count=4, validation_mode="contract_fixture")
        self.assertFalse(validated["realEvidenceBound"])
        self.assertFalse(validated["authoritativeEligible"])
        self.assertTrue(validated["diagnosticFixturePath"])
        self.assertTrue(validated["structuralValidationOnly"])
        self.assertTrue(validated["syntheticOnly"])
        self.assertTrue(validated["fixtureOnly"])
        self.assertEqual(validated["evidenceKind"], "contract_fixture")
        self.assertFalse(validated["activationAllowed"])
        self.assertEqual(validated["caseManifest"]["caseManifestVersion"],
                         mr.CANONICAL_CASE_MANIFEST_VERSION)
        self.assertEqual(validated["summary"]["caseManifest"]["caseCount"],
                         15)
        self.assertEqual(
            validated["summary"]["caseManifest"]["counts"]["caseCount"], 15)
        self.assertTrue(validated["summary"]["splitManifest"][
            "membershipBoundToCaseManifest"])
        self.assertEqual(validated["caseManifest"]["caseCount"]
                         if "caseCount" in validated["caseManifest"]
                         else validated["summary"]["caseManifest"]["caseCount"],
                         15)
        for case in validated["cohort"]["cases"]:
            self.assertIn("inputProvenance", case)
            self.assertIn("caseUniverse", case)
            self.assertEqual(case["caseUniverse"]["forecastOpportunity"], True)
            self.assertTrue(case["inputProvenance"]["authoritative"])
            self.assertTrue(case["inputProvenanceDigest"])
            self.assertTrue(case["sourceObservationDigest"])
            self.assertTrue(case["caseManifestCaseSha256"])
            self.assertEqual(case["outcomeRevisionId"],
                             "outcome-rev:" + case["outcomeId"])
            self.assertEqual(case["outcomeStatus"],
                             "out" if case["gameId"] == "gdevout"
                             else ("dnp" if case["gameId"] == "g1dnp"
                                   else "played"))

    def test_real_package_missing_binding_and_synthetic_conflict_rejected(self):
        package = build_real_contract_package()
        # Production real mode rejects fixture-marked package before binding.
        with self.assertRaises(ev.EnsembleEvidenceError) as ctx:
            ev.validate_ensemble_package(package, min_draw_count=4)
        self.assertEqual(ctx.exception.code, "synthetic_real_evidence_conflict")
        no_split = copy.deepcopy(package)
        no_split.pop("splitManifest")
        self.assertRejects(no_split, "missing_corrected_dataset_manifest")
        no_case = copy.deepcopy(package)
        no_case.pop("caseManifest")
        self.assertRejects(no_case, "missing_case_manifest")
        # Legacy/synthetic fixture path stays explicitly diagnostic and never
        # claims real evidence binding.
        synthetic = _package("score_only")
        validated = ev.validate_ensemble_package(synthetic)
        self.assertTrue(validated["diagnosticFixturePath"])
        self.assertFalse(validated["realEvidenceBound"])
        self.assertFalse(validated["authoritativeEligible"])
        self.assertFalse(validated["activationAllowed"])
        # Synthetic package cannot masquerade as real evidence even when the
        # package label/booleans are flipped to look real.
        masquerade = _package("score_only")
        masquerade["evidenceKind"] = "real"
        masquerade["syntheticOnly"] = False
        masquerade.pop("notRealEvidence", None)
        with self.assertRaises(ev.EnsembleEvidenceError) as ctx:
            ev.validate_ensemble_package(masquerade, min_draw_count=4)
        self.assertEqual(ctx.exception.code, "synthetic_real_evidence_conflict")

    def test_mutated_case_manifest_duplicate_omitted_substituted_fold(self):
        base = build_real_contract_package()
        # Duplicate manifest case row (rehashed) is rejected.
        p = copy.deepcopy(base)
        cm = p["caseManifest"]
        cm["cases"].append(copy.deepcopy(cm["cases"][0]))
        _rehash_case_manifest(cm)
        self.assertRejects(p, "case_manifest_duplicate_case")
        # Omitted manifest case row, even with regenerated counts/hashes,
        # disagrees with split manifest membership / exported cases.
        p = copy.deepcopy(base)
        cm = p["caseManifest"]
        omitted = cm["cases"].pop()
        entries = cm["counts"]["bySplit"]
        split_name = omitted["split"]
        entries[split_name] = int(entries[split_name]) - 1
        if entries[split_name] == 0:
            entries.pop(split_name)
        cm["counts"]["caseCount"] = int(cm["counts"]["caseCount"]) - 1
        cm["counts"]["outcomeCount"] = len({
            row["outcomeId"] for row in cm["cases"]})
        cm["counts"]["primaryMembershipCaseCount"] = sum(
            1 for row in cm["cases"] if row["primarySplitMembership"])
        cm["counts"]["nonPrimaryCaseCount"] = sum(
            1 for row in cm["cases"] if not row["primarySplitMembership"])
        corrected = omitted["correctedSplit"]
        cm["counts"]["byCorrectedSplit"] = {
            key: sum(1 for row in cm["cases"]
                     if row["correctedSplit"] == key)
            for key in {row["correctedSplit"] for row in cm["cases"]}}
        cm["counts"]["byFold"] = {
            key: sum(1 for row in cm["cases"]
                     if (str(row["fold"]) if row["fold"] is not None
                         else "none") == key)
            for key in {str(row["fold"]) if row["fold"] is not None
                        else "none" for row in cm["cases"]}}
        cm["counts"]["byScoringVersion"] = {
            str(key): sum(1 for row in cm["cases"]
                          if str(row.get("scoringVersion")) == str(key))
            for key in {row.get("scoringVersion") for row in cm["cases"]}}
        cm["counts"]["byLeague"] = {
            str(key): sum(1 for row in cm["cases"]
                          if str(row.get("leagueId")) == str(key))
            for key in {row.get("leagueId") for row in cm["cases"]}}
        identity_rows = [
            {
                "caseId": row["caseId"], "outcomeId": row["outcomeId"],
                "origin": row["origin"], "targetDate": row["targetDate"],
                "gameId": row["gameId"], "playerId": row["playerId"],
                "leagueId": str(row.get("leagueId")),
                "scoringVersion": str(row.get("scoringVersion")),
                "split": row["split"],
                "correctedSplit": row["correctedSplit"],
                "fold": row["fold"], "caseWeight": row["caseWeight"],
            } for row in cm["cases"]]
        cm["membershipSha256"] = ev._sha256_json(identity_rows)
        cm["casesSha256"] = ev._sha256_json(sorted(
            cm["cases"], key=lambda row: row["caseId"]))
        cm["caseIds"] = sorted(row["caseId"] for row in cm["cases"])
        cm["caseIdsSha256"] = ev._sha256_json(cm["caseIds"])
        _rehash_case_manifest(cm)
        self.assertRejects(p, "case_manifest_membership_mismatch")
        # Substituted same count: alter a manifest row's identity (rehash row
        # digest and manifest) so exported membership cannot match.
        p = copy.deepcopy(base)
        cm = p["caseManifest"]
        row = cm["cases"][0]
        row["gameId"] = "gsubstituted"
        row["caseId"] = replay.case_id(
            row["origin"], row["targetDate"], row["playerId"], row["gameId"])
        _rehash_manifest_row_and_case_manifest(cm, row)
        # identity/caseIds/counts/hash now disagree with canonical row set.
        with self.assertRaises(ev.EnsembleEvidenceError) as ctx:
            ev.validate_ensemble_package(p, min_draw_count=4, validation_mode="contract_fixture")
        self.assertTrue(ctx.exception.code.startswith(
            ("case_manifest_", "canonical_identity_mismatch",
             "case_provenance_")))
        # Different fold in manifest row (rehash row + manifest) is rejected.
        p = copy.deepcopy(base)
        cm = p["caseManifest"]
        row = next(row for row in cm["cases"] if row["fold"] == 1)
        row["fold"] = 2
        row["foldInfo"] = ev._fold_spec_by_number(2)
        _rehash_manifest_row_and_case_manifest(cm, row)
        self.assertRejects(p, "case_manifest_fold_mismatch")
        # Counts-only mutation is rejected even if rehashed.
        p = copy.deepcopy(base)
        p["caseManifest"]["counts"]["caseCount"] = 999
        _rehash_case_manifest(p["caseManifest"])
        self.assertRejects(p, "case_manifest_count_mismatch")

    def test_package_case_provenance_universe_membership_and_outcome_tampering(self):
        base = build_real_contract_package()
        # Date-only provenance with edited aggregate authoritative=True.
        p = copy.deepcopy(base)
        record = next(iter(
            p["components"]["released_baseline"]["cases"]))
        prior_day = (replay.parse_timestamp(
            record["origin"]).date() - __import__("datetime").timedelta(
                days=1)).isoformat()
        date_only = mf.make_case_input_provenance(
            [{"source": "appearances", "revisionId": "date-only-rev",
              "availableAt": prior_day,
              "evidenceQuality": "date_level_approximation"}],
            origin=record["origin"], player_id=record["playerId"],
            game_id=record["gameId"], target_date=record["targetDate"])
        date_only["authoritative"] = True
        date_only["diagnosticOnly"] = False
        date_only["cohortTag"] = None
        record["inputProvenance"] = date_only
        for bundle in p["components"].values():
            for other in bundle["cases"]:
                if other["caseId"] == record["caseId"]:
                    other["inputProvenance"] = copy.deepcopy(date_only)
        self.assertRejects(p, "case_provenance_invalid")
        # Changed origin / game / player / scoring version in an exported case.
        p = copy.deepcopy(base)
        record = next(iter(
            p["components"]["released_baseline"]["cases"]))
        record["origin"] = "2026-01-01T00:00:00+00:00"
        with self.assertRaises(ev.EnsembleEvidenceError) as ctx:
            ev.validate_ensemble_package(p, min_draw_count=4, validation_mode="contract_fixture")
        self.assertTrue(ctx.exception.code.startswith(
            ("canonical_identity_mismatch", "case_join_mismatch",
             "case_manifest_", "missing_fold_metadata",
             "pseudo_fold_substitution")))
        # Ineligible origin universe (forecastOpportunity=False,
        # authoritativeActivationEligible=False) with valid inputs fails.
        p = copy.deepcopy(base)
        record = next(iter(
            p["components"]["released_baseline"]["cases"]))
        record["caseUniverse"]["forecastOpportunity"] = False
        record["caseUniverse"]["authoritativeActivationEligible"] = False
        record["coverage"]["caseUniverse"] = copy.deepcopy(
            record["caseUniverse"])
        for bundle in p["components"].values():
            for other in bundle["cases"]:
                if other["caseId"] == record["caseId"]:
                    other["caseUniverse"] = copy.deepcopy(
                        record["caseUniverse"])
                    other["coverage"]["caseUniverse"] = copy.deepcopy(
                        record["caseUniverse"])
        self.assertRejects(p, "case_universe_ineligible")
        # Changed source observations, outcome revision/status, provenance.
        p = copy.deepcopy(base)
        record = next(iter(
            p["components"]["released_baseline"]["cases"]))
        record["sourceObservations"][0]["revisionId"] = "changed-observation"
        self.assertRejects(p, "case_manifest_source_observation_mismatch")
        p = copy.deepcopy(base)
        record = next(iter(
            p["components"]["released_baseline"]["cases"]))
        record["outcome"]["revisionId"] = "other-outcome-revision"
        self.assertRejects(p, "case_manifest_outcome_mismatch")
        p = copy.deepcopy(base)
        record = next(iter(
            p["components"]["released_baseline"]["cases"]))
        record["outcome"]["status"] = "dnp"
        with self.assertRaises(ev.EnsembleEvidenceError) as ctx:
            ev.validate_ensemble_package(p, min_draw_count=4, validation_mode="contract_fixture")
        self.assertTrue(ctx.exception.code.startswith(
            ("outcome_", "case_manifest_outcome_mismatch",
             "outcome_dnp_scored")))
        # Package case membership omitted for an exported case.
        p = copy.deepcopy(base)
        removed_id = p["caseManifest"]["cases"][0]["caseId"]
        for bundle in p["components"].values():
            bundle["cases"] = [item for item in bundle["cases"]
                               if item["caseId"] != removed_id]
        self.assertRejects(p, "case_manifest_membership_mismatch")
        # Manifest provenance tamper (row + manifest rehashed) disagrees with
        # the exported package provenance.
        p = copy.deepcopy(base)
        cm = p["caseManifest"]
        row = cm["cases"][0]
        row["inputProvenance"]["inputs"][0]["revisionId"] = "manifest-tamper"
        row["inputProvenance"]["sources"]["appearances"][
            "revisionId"] = "manifest-tamper"
        # Recompute row provenance aggregates so the row itself is canonical,
        # then rehash row + manifest: binding to package still fails.
        row["inputProvenance"]["revisionDigest"] = replay.canonical_sha256([
            (entry.get("source"), entry.get("revisionId"),
             entry.get("availableAt"), entry.get("evidenceQuality"))
            for entry in row["inputProvenance"]["inputs"]])
        row["sourceObservations"] = mf.canonical_source_observations(
            row["inputProvenance"])
        row["sourceObservationDigest"] = replay.canonical_sha256(
            row["sourceObservations"])
        row["inputProvenanceDigest"] = row["inputProvenance"]["revisionDigest"]
        _rehash_manifest_row_and_case_manifest(cm, row)
        self.assertRejects(p, "case_manifest_provenance_mismatch")
        # Tampered split membership (rehashed split manifest) breaks binding
        # with the frozen case manifest.
        p = copy.deepcopy(base)
        sm = p["splitManifest"]
        block = sm["splits"]["training"]
        block["membershipEntries"] = list(block["membershipEntries"])[:-1]
        if isinstance(block.get("membership"), dict):
            block["membership"]["entries"] = list(
                block["membership"]["entries"])[:-1]
        block["eligibleCaseCount"] = len(block["membershipEntries"])
        sm["immutability"]["generatedManifestSha256"] = None
        sm["immutability"]["generatedManifestSha256"] = ev._sha256_json(sm)
        with self.assertRaises(ev.EnsembleEvidenceError) as ctx:
            ev.validate_ensemble_package(p, min_draw_count=4, validation_mode="contract_fixture")
        self.assertTrue(ctx.exception.code.startswith(
            ("case_manifest_hash_mismatch", "split_manifest_",
             "case_manifest_")))
        # Real package missing per-case provenance/universe binding on one
        # component record fails before any fit/eval.
        p = copy.deepcopy(base)
        record = next(iter(
            p["components"]["released_baseline"]["cases"]))
        record.pop("inputProvenance", None)
        self.assertRejects(p, "missing_case_input_provenance")
        p = copy.deepcopy(base)
        record = next(iter(
            p["components"]["released_baseline"]["cases"]))
        record.pop("caseUniverse", None)
        self.assertRejects(p, "missing_case_universe")


class EnsembleEvidenceRejectionTests(unittest.TestCase):
    def assertRejects(self, package, code, **kwargs):
        with self.assertRaises(ev.EnsembleEvidenceError) as ctx:
            ev.validate_ensemble_package(package, **kwargs)
        self.assertEqual(
            ctx.exception.code, code,
            f"expected {code}, got {ctx.exception.code}: {ctx.exception}")
        self.assertTrue(str(ctx.exception).startswith(code))
        return ctx.exception

    # --- duplicates / canonical joins / weights ---------------------------
    def test_reject_duplicate_case_and_duplicate_component(self):
        package = _package("score_only")
        bundle = package["components"]["released_baseline"]
        bundle["cases"].append(copy.deepcopy(bundle["cases"][0]))
        self.assertRejects(package, "duplicate_case")
        package = _package("score_only")
        package["components"] = list(package["components"].values()) + [
            copy.deepcopy(package["components"]["released_baseline"])]
        self.assertRejects(package, "duplicate_component")

    def test_reject_canonical_identity_mismatch_and_case_join(self):
        package = _package("score_only")
        rec = _one_record(package, component_id="released_baseline",
                          target_date="2026-02-02", player_id="p20w",
                          game_id="g20w")[2]
        rec["caseId"] = "bogus-case-id"
        self.assertRejects(package, "canonical_identity_mismatch")
        package = _package("score_only")
        rec = _one_record(package, component_id="released_baseline",
                          target_date="2026-02-02", player_id="p20w",
                          game_id="g20w")[2]
        rec["prediction"]["candidateId"] = "another_component"
        self.assertRejects(package, "case_join_mismatch")
        package = _package("score_only")
        rec = _one_record(package, component_id="released_baseline",
                          target_date="2026-02-02", player_id="p20w",
                          game_id="g20w")[2]
        rec["prediction"]["origin"] = "2026-01-01T00:00:00+00:00"
        self.assertRejects(package, "canonical_identity_mismatch")

    def test_reject_duplicate_outcome_weight_and_evidence_mismatch(self):
        # Origin-weight sum must equal 1 per outcome.
        package = _package("score_only")
        for _, _, record in _records(
                package, target_date="2026-02-02", player_id="p20w",
                game_id="g20w"):
            record["caseWeight"] = 0.5
        self.assertRejects(package, "outcome_weight_mismatch")
        # Case weight must agree across components.
        package = _package("score_only")
        for _, _, record in _records(
                package, component_id="task3_forest_box",
                target_date="2026-02-02", player_id="p20w", game_id="g20w"):
            record["caseWeight"] = 0.9
        self.assertRejects(package, "case_weight_mismatch")
        # Same outcomeId at two lead origins must agree on outcome evidence.
        package = _package("score_only")
        for _, _, record in _records(
                package, target_date="2026-01-05", player_id="p10w",
                game_id="g10w", origin="2026-01-01T12:00:00+00:00"):
            _replace_outcome_line(record, ev._synthetic_box_line("high"),
                                  PRIMARY_WEIGHTS)
        self.assertRejects(package, "duplicate_outcome_mismatch")
        # Same case outcome must agree across components.
        package = _package("score_only")
        for _, _, record in _records(
                package, component_id="task3_forest_box",
                target_date="2026-02-02", player_id="p20w", game_id="g20w"):
            _replace_outcome_line(record, ev._synthetic_box_line("high"),
                                  PRIMARY_WEIGHTS)
        self.assertRejects(package, "outcome_mismatch")

    # --- out-of-fold / cutoff / fold leakage ------------------------------
    def test_reject_out_of_fold_and_training_split(self):
        package = _package("score_only")
        for _, _, record in _records(
                package, target_date="2026-02-02", player_id="p20w",
                game_id="g20w"):
            record["split"] = "training"
            record["evaluationSplit"] = "training"
        self.assertRejects(package, "out_of_fold_required")
        package = _package("score_only")
        package["components"]["released_baseline"]["outOfFold"] = False
        self.assertRejects(package, "out_of_fold_required")

    def test_reject_exact_cutoff_equality_and_date_only_boundary(self):
        package = _package("score_only")
        origin = "2026-01-31T12:00:00+00:00"
        manifest = _rebuild_manifest(
            "released_baseline", 2, origin, training_ids=[
                "synthetic_training_outcome|2025-12-01|ptrain|gtrain"],
            date_to="2026-01-31")
        _set_fit_manifest_for_case(
            package, target_date="2026-02-02", player_id="p20w",
            game_id="g20w", manifest=manifest)
        self.assertRejects(package, "fit_cutoff_leakage")
        # Date-only cutoff on the same date as a noon origin is ineligible.
        package = _package("score_only")
        origin_day = "2026-01-31"
        manifest = _rebuild_manifest(
            "released_baseline", 2, origin_day, training_ids=[
                "synthetic_training_outcome|2025-12-01|ptrain|gtrain"],
            date_to="2026-01-31")
        _set_fit_manifest_for_case(
            package, target_date="2026-02-02", player_id="p20w",
            game_id="g20w", manifest=manifest)
        self.assertRejects(package, "fit_cutoff_leakage")

    def test_reject_folds_5_6_fit_leakage_and_missing_earlier_fold(self):
        package = _package("score_only")
        package["earlierFoldNumbers"] = [1, 2, 3, 5]
        self.assertRejects(package, "folds_5_6_fit_leakage")
        package = _package("score_only")
        package["earlierFoldNumbers"] = [5, 6]
        self.assertRejects(package, "folds_5_6_fit_leakage")
        # Exact finding: folds 5/6 substituted, no cases for earlier fold 1.
        package = _package("score_only")
        for bundle in package["components"].values():
            bundle["cases"] = [record for record in bundle["cases"]
                               if int(record["fold"]) > 4]
        self.assertRejects(package, "missing_earlier_fold_coverage")
        # Earlier fold present but no common usable/eligible cases.
        package = _package("score_only")
        for cid in package["components"]:
            for _, _, record in _records(
                    package, component_id=cid, fold=1):
                pred = record["prediction"]
                pred["status"] = "excluded"
                pred["coverage"] = {
                    "status": "excluded", "reason": "synthetic_excluded"}
                pred.pop("scoreDraws", None)
                pred.pop("boxScoreDraws", None)
                pred.pop("minutesDraws", None)
                pred.pop("predictionOutcome", None)
        self.assertRejects(package, "missing_earlier_fold_coverage")

    def test_reject_fit_cutoff_leakage_folds_5_6_pseudo_and_same_block(self):
        # Fit cutoff 2026-11-30 for fold-6 origin 2026-11-08 reproduces the
        # frozen fold 5/6 leakage class.
        package = _package("score_only")
        manifest = _rebuild_manifest(
            "released_baseline", 6, "2026-11-30T23:59:59+00:00", date_to="2026-11-30")
        _set_fit_manifest_for_case(
            package, target_date="2026-11-10", player_id="pdevf6",
            game_id="gdevf6", manifest=manifest)
        self.assertRejects(package, "fit_cutoff_leakage")
        # Pseudo-fold substitution: relabel fold 5 cases as fold 1.
        package = _package("score_only")
        for cid in package["components"]:
            for _, _, record in _records(
                    package, component_id=cid, target_date="2026-10-05",
                    player_id="pdevmulti", game_id="gdevm1"):
                record["fold"] = 1
                record["foldInfo"] = ev._fold_spec_by_number(1)
        self.assertRejects(package, "pseudo_fold_substitution")
        package = _package("score_only")
        for cid in package["components"]:
            for _, _, record in _records(
                    package, component_id=cid, target_date="2026-02-02",
                    player_id="p20w", game_id="g20w"):
                record.pop("fold", None)
                record.pop("foldInfo", None)
        self.assertRejects(package, "missing_fold_metadata")
        # Same-block fit: weight manifest trained on evaluated dev outcomes.
        package = _package("score_only")
        dev_outcome_id = "2026-10-05|gdevm1|pdevmulti"
        package["weights"]["fitManifest"]["trainingOutcomeIds"].append(
            dev_outcome_id)
        self.assertRejects(package, "same_block_fit")

    # --- artifacts / scoring / representation ----------------------------
    def test_reject_missing_placeholder_legacy_stale_artifacts(self):
        package = _package("score_only")
        for cid in package["components"]:
            bundle = package["components"][cid]
            bundle.pop("fitManifests", None)
            for record in bundle["cases"]:
                record.pop("fitManifest", None)
        self.assertRejects(package, "missing_fit_manifest")
        package = _package("score_only")
        placeholder = replay.make_placeholder_fit_manifest("unspecified")
        for _, _, record in _records(
                package, component_id="released_baseline"):
            record["fitManifest"] = copy.deepcopy(placeholder)
            record["trainingCutoff"] = "unspecified"
            record["calibrationCutoff"] = "unspecified"
        self.assertRejects(package, "placeholder_artifact")
        package = _package("score_only")
        package["components"]["released_baseline"][
            "artifactContractVersion"] = "part2-task1-artifact-1"
        self.assertRejects(package, "legacy_artifact")
        package = _package("score_only")
        rec = _one_record(package, component_id="released_baseline",
                          target_date="2026-02-02", player_id="p20w",
                          game_id="g20w")[2]
        rec["prediction"]["candidateVersion"] = "stale-component-0"
        self.assertRejects(package, "stale_artifact")
        package = _package("score_only")
        package["weights"]["weightMetadataVersion"] = (
            "part2-task8-ensemble-weights-0")
        self.assertRejects(package, "stale_artifact")
        package = _package("score_only")
        package["components"]["released_baseline"][
            "replayVersion"] = "part2-task1-ml-replay-0"
        self.assertRejects(package, "stale_artifact")
        package = _package("score_only")
        rec = _one_record(package, component_id="released_baseline",
                          target_date="2026-02-02", player_id="p20w",
                          game_id="g20w")[2]
        rec["artifactCutoffs"]["component"] = rec["origin"]
        self.assertRejects(package, "artifact_cutoff_leakage")

    def test_reject_missing_or_after_origin_weight_and_calibration_artifacts(self):
        package = _package("score_only")
        del package["weights"]["fitManifest"]
        self.assertRejects(package, "missing_weight_fit_evidence")
        package = _package("score_only")
        manifest = _rebuild_manifest(
            "ensemble_weights", "weights", "2026-11-30T23:59:59+00:00",
            training_ids=[], date_to="2026-11-30",
            extra_cutoffs={"ensemble_weights": "2026-11-30T23:59:59+00:00"})
        package["weights"]["fitManifest"] = manifest
        package["weights"]["trainingCutoff"] = manifest["fitInformationCutoff"]
        package["weights"]["artifactCutoffs"] = copy.deepcopy(
            manifest["artifactCutoffs"])
        self.assertRejects(package, "weight_artifact_after_origin")
        package = _package("score_only")
        del package["calibration"]["fitManifest"]
        self.assertRejects(package, "missing_calibration_fit_evidence")
        package = _package("score_only")
        manifest = _rebuild_manifest(
            "calibration", "calibration", "2026-11-30T23:59:59+00:00",
            training_ids=[], date_to="2026-11-30",
            extra_cutoffs={"threshold_grid": "2026-11-30T23:59:59+00:00"})
        package["calibration"]["fitManifest"] = manifest
        package["calibration"]["trainingCutoff"] = manifest["fitInformationCutoff"]
        package["calibration"]["artifactCutoffs"] = copy.deepcopy(
            manifest["artifactCutoffs"])
        self.assertRejects(package, "calibration_artifact_after_origin")

    def test_reject_mixed_scoring_and_missing_fit_manifest_components(self):
        package = _package("score_only")
        rec = _one_record(package, component_id="task2_direct_score",
                          target_date="2026-02-02", player_id="p20w",
                          game_id="g20w")[2]
        rec["prediction"]["scoringVersion"] = mr.ALTERNATE_SCORING_VERSION
        self.assertRejects(package, "incompatible_scoring")
        package = _package("score_only")
        package["components"]["task3_forest_box"]["scoringVersion"] = (
            mr.ALTERNATE_SCORING_VERSION)
        self.assertRejects(package, "mixed_scoring_versions")
        package = _package("score_only")
        rec = _one_record(package, component_id="released_baseline",
                          target_date="2026-02-02", player_id="p20w",
                          game_id="g20w")[2]
        rec["scoringVersion"] = mr.ALTERNATE_SCORING_VERSION
        self.assertRejects(package, "mixed_scoring_versions")
        package = _package("score_only")
        package["components"]["task3_forest_box"]["scoringWeights"] = dict(
            mr.ALTERNATE_WEIGHTS)
        self.assertRejects(package, "incompatible_scoring")

    def test_reject_score_only_in_box_and_representation_mismatch(self):
        package = _package("score_only")
        package["ensembleKind"] = "rescoreable_box"
        self.assertRejects(package, "score_only_in_rescoreable_ensemble")
        package = _package("score_only")
        rec = _one_record(package, component_id="task2_direct_score",
                          target_date="2026-02-02", player_id="p20w",
                          game_id="g20w")[2]
        rec["prediction"]["boxScoreDraws"] = copy.deepcopy(
            rec["prediction"]["scoreDraws"])
        self.assertRejects(package, "score_only_box_leak")
        package = _package("score_only")
        rec = _one_record(package, component_id="task2_direct_score",
                          target_date="2026-02-02", player_id="p20w",
                          game_id="g20w")[2]
        rec["prediction"]["minutesDraws"] = [30.0, 31.0, 32.0, 33.0]
        self.assertRejects(package, "score_only_box_leak")
        package = _package("rescoreable_box")
        rec = _one_record(package, component_id="released_baseline",
                          target_date="2026-02-02", player_id="p20w",
                          game_id="g20w")[2]
        rec["prediction"].pop("boxScoreDraws")
        self.assertRejects(package, "incompatible_representation")
        package = _package("rescoreable_box")
        rec = _one_record(package, component_id="released_baseline",
                          target_date="2026-02-02", player_id="p20w",
                          game_id="g20w")[2]
        rec["prediction"]["outputKind"] = "score_only"
        self.assertRejects(package, "incompatible_representation")

    def test_reject_incoherent_box_lines_and_minutes(self):
        package = _package("rescoreable_box")
        rec = _one_record(package, component_id="released_baseline",
                          target_date="2026-02-02", player_id="p20w",
                          game_id="g20w")[2]
        box = rec["prediction"]["boxScoreDraws"]
        # A16a impossible two-point line: FGM=5 FGA=5 3PM=0 3PA=4 PTS=10.
        for field, value in {
                "pts": 10, "fgm": 5, "fga": 5, "fg3m": 0, "fg3a": 4,
                "ftm": 0, "fta": 0, "oreb": 0, "dreb": 0, "ast": 0,
                "stl": 0, "blk": 0, "tov": 0, "pf": 0, "tf": 0, "ff": 0}.items():
            box[field][0] = value
        self.assertRejects(package, "box_lines_invalid")
        package = _package("rescoreable_box")
        rec = _one_record(package, component_id="released_baseline",
                          target_date="2026-02-02", player_id="p20w",
                          game_id="g20w")[2]
        rec["prediction"]["boxScoreDraws"]["min"] = [30.0, 30.0, 30.0, 30.0]
        self.assertRejects(package, "box_lines_invalid")
        package = _package("rescoreable_box")
        rec = _one_record(package, component_id="released_baseline",
                          target_date="2026-02-02", player_id="p20w",
                          game_id="g20w")[2]
        rec["prediction"]["minutesDraws"] = [-1.0, 30.0, 31.0, 32.0]
        self.assertRejects(package, "minutes_invalid")
        package = _package("rescoreable_box")
        rec = _one_record(package, component_id="released_baseline",
                          target_date="2026-02-02", player_id="p20w",
                          game_id="g20w")[2]
        rec["prediction"]["minutesDraws"] = [30.0, 31.0]
        self.assertRejects(package, "minutes_invalid")
        # Minute-weighted scoring requires aligned minutes.
        minute_config = next(
            (item for item in mr.CANONICAL_LEAGUES.values()
             if sl.requires_minutes(item["weights"])), None)
        if minute_config is None:
            minute_weights = dict(mr.PRIMARY_WEIGHTS)
            minute_weights["min"] = 1.0
            minute_config = {
                "weights": minute_weights,
                "scoringVersion": model_module.scoring_version(minute_weights),
                "leagueId": mr.PRIMARY_LEAGUE["leagueId"],
            }
        package = ev.build_synthetic_evidence_package(
            ensemble_kind="rescoreable_box",
            scoring_weights=minute_config["weights"],
            scoring_version=minute_config["scoringVersion"],
            league_id=minute_config["leagueId"])
        for _, _, record in _records(
                package, component_id="released_baseline",
                target_date="2026-02-02", player_id="p20w", game_id="g20w"):
            record["prediction"].pop("minutesDraws", None)
        self.assertRejects(package, "minutes_invalid")

    def test_reject_score_mismatch_and_recalculated_actual_scoring(self):
        package = _package("rescoreable_box")
        rec = _one_record(package, component_id="released_baseline",
                          target_date="2026-02-02", player_id="p20w",
                          game_id="g20w")[2]
        rec["prediction"]["scoreDraws"][0] += 1.0
        self.assertRejects(package, "score_mismatch")
        package = _package("rescoreable_box")
        rec = _one_record(package, component_id="released_baseline",
                          target_date="2026-02-02", player_id="p20w",
                          game_id="g20w")[2]
        rec["prediction"]["boxScoreDraws"]["pts"][0] += 2
        self.assertRejects(package, "box_lines_invalid")
        package = _package("score_only")
        for cid in package["components"]:
            _, _, record = _one_record(
                package, component_id=cid, target_date="2026-02-02",
                player_id="p20w", game_id="g20w")
            record["outcome"]["actualScore"] += 1.0
            record["outcome"]["actual"] += 1.0
        self.assertRejects(package, "actual_score_mismatch")
        package = _package("score_only")
        for cid in package["components"]:
            _, _, record = _one_record(
                package, component_id=cid, target_date="2026-02-02",
                player_id="p20w", game_id="g20w")
            line = ev._synthetic_box_line("high")
            record["outcome"]["boxScore"] = {
                field: int(line[field]) for field in model_module.COUNTS}
            record["outcome"]["actualScore"] = 1.234
            record["outcome"]["actual"] = 1.234
        self.assertRejects(package, "actual_score_mismatch")

    # --- outcome evidence semantics --------------------------------------
    def test_reject_provisional_unverified_corrupt_and_dnp_scored(self):
        package = _package("score_only")
        for cid in package["components"]:
            _, _, record = _one_record(
                package, component_id=cid, target_date="2026-02-02",
                player_id="p20w", game_id="g20w")
            record["outcome"]["disciplineVerified"] = False
        self.assertRejects(package, "outcome_provisional_unverified")
        package = _package("score_only")
        for cid in package["components"]:
            _, _, record = _one_record(
                package, component_id=cid, target_date="2026-02-02",
                player_id="p20w", game_id="g20w")
            record["outcome"]["status"] = "unknown"
        self.assertRejects(package, "outcome_evidence_invalid")
        package = _package("score_only")
        for cid in package["components"]:
            _, _, record = _one_record(
                package, component_id=cid, target_date="2026-02-02",
                player_id="p20w", game_id="g20w")
            record["outcome"]["boxScore"] = None
        self.assertRejects(package, "outcome_evidence_invalid")
        package = _package("score_only")
        for cid in package["components"]:
            _, _, record = _one_record(
                package, component_id=cid, target_date="2026-02-02",
                player_id="p20w", game_id="g20w")
            record["outcome"]["boxScore"]["pts"] = 99
        # D33 box consistency classifies an inconsistent points identity as
        # corrupt/contradictory evidence, not merely invalid/incomplete.
        corrupt = self.assertRejects(package, "outcome_corrupt")
        self.assertIn("BOX_POINTS_IDENTITY_FAILED", str(corrupt))
        package = _package("score_only")
        for cid in package["components"]:
            _, _, record = _one_record(
                package, component_id=cid, target_date="2026-01-12",
                player_id="p1dnp", game_id="g1dnp")
            record["outcome"]["actualScore"] = 0.0
            record["outcome"]["actual"] = 0.0
        self.assertRejects(package, "outcome_dnp_scored")
        package = _package("score_only")
        for cid in package["components"]:
            _, _, record = _one_record(
                package, component_id=cid, target_date="2026-01-12",
                player_id="p1dnp", game_id="g1dnp")
            record["outcome"]["playedVerified"] = True
        self.assertRejects(package, "outcome_corrupt")

    def test_reject_mixed_status_semantics_and_official_zero_errors(self):
        package = _package("score_only")
        rec = _one_record(package, component_id="released_baseline",
                          target_date="2026-02-02", player_id="p20w",
                          game_id="g20w")[2]
        rec["prediction"]["coverage"]["status"] = "fallback"
        self.assertRejects(package, "mixed_status_semantics")
        package = _package("score_only")
        rec = _one_record(package, component_id="released_baseline",
                          target_date="2026-02-02", player_id="p20w",
                          game_id="g20w")[2]
        rec["prediction"]["status"] = "fallback"
        rec["prediction"]["coverage"]["status"] = "fallback"
        rec["prediction"].pop("predictionOutcome", None)
        self.assertRejects(package, "fallback_metadata_missing")
        package = _package("score_only")
        rec = _one_record(package, component_id="released_baseline",
                          target_date="2026-02-02", player_id="p20w",
                          game_id="g20w")[2]
        rec["prediction"]["fallbackMetadata"] = mpc.build_fallback_metadata(
            source="released_model", version="synthetic-1",
            reason="synthetic_fallback", usable_draw_count=4,
            scoring_version=PRIMARY_VERSION,
            scoring_weights=PRIMARY_WEIGHTS,
            delegated_to_released=True)
        self.assertRejects(package, "mixed_status_semantics")
        package = _package("score_only")
        rec = _one_record(package, component_id="released_baseline",
                          target_date="2026-02-02", player_id="p20w",
                          game_id="g20w")[2]
        rec["prediction"]["status"] = "excluded"
        rec["prediction"]["coverage"] = {
            "status": "excluded", "reason": "synthetic_excluded"}
        rec["prediction"].pop("predictionOutcome", None)
        self.assertRejects(package, "excluded_with_draws")
        # Official zero cannot mix usable semantics.
        package = _package("score_only")
        for cid in package["components"]:
            _, _, record = _one_record(
                package, component_id=cid, target_date="2026-11-03",
                player_id="pdevout", game_id="gdevout")
            record["prediction"]["coverage"]["status"] = "usable"
        self.assertRejects(package, "mixed_status_semantics")
        # Official zero nonzero score draw rejects.
        package = _package("score_only")
        for _, _, record in _records(
                package, component_id="task2_direct_score",
                target_date="2026-11-03", player_id="pdevout",
                game_id="gdevout"):
            record["prediction"]["scoreDraws"][0] = 1.0
        self.assertRejects(package, "official_zero_invalid")
        # Official zero with non-official category rejects.
        package = _package("score_only")
        for cid in package["components"]:
            _, _, record = _one_record(
                package, component_id=cid, target_date="2026-11-03",
                player_id="pdevout", game_id="gdevout")
            record["outcome"]["status"] = "questionable"
            record["outcome"]["knownStatus"] = {"category": "questionable"}
        self.assertRejects(package, "official_override_invalid")

    def test_reject_fallback_errors_and_authority(self):
        package = _package("score_only")
        for _, _, record in _records(
                package, component_id="task3_forest_box",
                target_date="2026-11-10", player_id="pdevf6",
                game_id="gdevf6"):
            record["prediction"]["fallbackMetadata"]["usableDrawCount"] = 999
            record["prediction"].pop("predictionOutcome", None)
        self.assertRejects(package, "fallback_metadata_mismatch")
        package = _package("score_only")
        for _, _, record in _records(
                package, component_id="task3_forest_box",
                target_date="2026-11-10", player_id="pdevf6",
                game_id="gdevf6"):
            record["prediction"]["fallbackMetadata"]["independentEvidence"] = True
            record["prediction"].pop("predictionOutcome", None)
        self.assertRejects(package, "fallback_authority")
        package = _package("score_only")
        for _, _, record in _records(
                package, component_id="task3_forest_box",
                target_date="2026-11-10", player_id="pdevf6",
                game_id="gdevf6"):
            pred = record["prediction"]
            pred["boxScoreDraws"] = {
                field: [0 for _ in range(4)] for field in sl.COUNT_FIELDS}
            pred["minutesDraws"] = [31.0] * 4
            pred["scoreDraws"] = [0.0] * 4
            pred.pop("predictionOutcome", None)
        self.assertRejects(package, "fallback_fabricated_zero")
        # Fixture stub comparator cannot claim production authority.
        package = _package("score_only")
        package["comparator"] = {
            "providerKind": "fixture_stub", "productionEquivalent": True}
        self.assertRejects(package, "fallback_authority")
        package = _package("score_only")
        for _, _, record in _records(
                package, component_id="task3_forest_box",
                target_date="2026-11-10", player_id="pdevf6",
                game_id="gdevf6"):
            record["prediction"]["fallbackMetadata"]["authoritative"] = True
            record["prediction"].pop("predictionOutcome", None)
        self.assertRejects(package, "fallback_authority")

    # --- missing baseline/head / weights / weekly / package --------------
    def test_reject_missing_baseline_and_component_head(self):
        package = _package("score_only")
        package["components"].pop("released_baseline")
        package["componentIds"] = [
            cid for cid in package["componentIds"]
            if cid != "released_baseline"]
        self.assertRejects(package, "missing_baseline")
        package = _package("score_only")
        package["componentIds"] = list(package["componentIds"]) + [
            "missing_component_head"]
        self.assertRejects(package, "missing_component_head")
        package = _package("score_only")
        package["heads"] = [{
            "headId": "minutes_head",
            "componentId": "missing_head_component"}]
        self.assertRejects(package, "missing_head")

    def test_reject_effective_weight_mismatch_and_reported_weights(self):
        package = _package("score_only")
        case = next(
            record for bundle in package["components"].values()
            for record in bundle["cases"]
            if record["gameId"] == "gdevs1")
        case_id = case["caseId"]
        package["ensembleOutputs"] = {
            case_id: {"effectiveWeights": {"released_baseline": 1.0}}}
        self.assertRejects(package, "effective_weight_mismatch")
        package = _package("score_only")
        # A correct reported effective vector is accepted.
        validated = ev.validate_ensemble_package(package)
        case_id = validated["caseAccounting"]["usableCaseIds"][0]
        package["ensembleOutputs"] = {
            case_id: {
                "effectiveWeights": validated["effectiveWeights"][
                    "perCase"][case_id]["effectiveWeights"],
                "configuredWeights": validated["effectiveWeights"][
                    "configuredWeights"],
            }}
        ev.validate_ensemble_package(package)

    def test_reject_weekly_coverage_and_split_manifest_and_package_flags(self):
        package = _package("score_only")
        rec = _one_record(package, component_id="released_baseline",
                          target_date="2026-02-02", player_id="p20w",
                          game_id="g20w")[2]
        rec["weekBlock"] = "2026-W99"
        self.assertRejects(package, "weekly_coverage_mismatch")
        package = _package("score_only")
        package["splitManifest"] = {
            "splitManifestVersion": "pit-ml-split-manifest-1",
            "outcomeIdsDisjoint": True, "datesDisjoint": True}
        self.assertRejects(package, "stale_split_manifest")
        package = _package("score_only")
        package["packageVersion"] = "unknown-package-version"
        self.assertRejects(package, "package_version_unsupported")
        package = _package("score_only")
        package["activationStatus"] = "activated"
        self.assertRejects(package, "activation_not_allowed")
        package = _package("score_only")
        package["syntheticOnly"] = False
        package["evidenceKind"] = "synthetic_fixture"
        self.assertRejects(package, "synthetic_real_evidence_conflict")
        # Real evidence rejects a relabeled synthetic fixture package.
        package = _package("score_only")
        package["evidenceKind"] = "real"
        package["syntheticOnly"] = False
        self.assertRejects(package, "synthetic_real_evidence_conflict")
        # Real evidence requires authoritative fit inputs by default; a
        # derived bound cannot qualify for a manifest-bound real package.
        package = build_real_contract_package()
        manifest = copy.deepcopy(
            package["components"]["released_baseline"]["cases"][0][
                "fitManifest"])
        manifest["inputs"][0]["evidenceQuality"] = "derived_conservative_bound"
        manifest["maxInputAvailabilityEvidenceQuality"] = (
            "derived_conservative_bound")
        manifest["authoritative"] = False
        _set_fit_manifest_for_case(
            package, target_date="2026-01-05", player_id="p10w",
            game_id="g10w", origin="2026-01-03T12:00:00+00:00",
            manifest=manifest, component_id="released_baseline")
        # Structural real-required strictness check in the explicit
        # non-authoritative contract-fixture validation mode.
        self.assertRejects(
            package, "non_authoritative_fit", require_authoritative=True,
            validation_mode="contract_fixture")


if __name__ == "__main__":
    unittest.main()
