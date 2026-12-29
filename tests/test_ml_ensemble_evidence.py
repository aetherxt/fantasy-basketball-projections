"""Regression tests for ml ensemble evidence."""
from __future__ import annotations

from datetime import date
from datetime import timedelta
from pathlib import Path
from types import SimpleNamespace
import copy
import json
import math
import re
import tempfile
import unittest

import numpy as np

from . import ml_ensemble as me
from . import ml_ensemble_a10b as a10b
from . import ml_ensemble_evidence as ev
from . import ml_ensemble_evidence as mee
from . import ml_ensemble_fit_ledger as mfl
from . import ml_evidence_kind as mek
from . import ml_features as mf
from . import ml_prediction_contract as mpc
from . import ml_replay as mr
from . import model as model_module
from . import replay_origin as replay
from . import scoring_line as sl


# Ml ensemble evidence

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


# Ml ensemble fit ledger

EARLIEST_EVAL_ORIGIN = "2026-10-03T12:00:00+00:00"


def _scrub_synthetic(value):
    if isinstance(value, dict):
        return {key: _scrub_synthetic(item) for key, item in value.items()}
    if isinstance(value, list):
        return [_scrub_synthetic(item) for item in value]
    if isinstance(value, str):
        return value.replace("synthetic", "recorded").replace(
            "fixture_builder", "observation_source")
    return value


def _real_shaped_package(*, ensemble_kind="score_only"):
    pkg = copy.deepcopy(mee.build_synthetic_evidence_package(
        ensemble_kind=ensemble_kind, min_draw_count=320))
    pkg["evidenceKind"] = "real"
    pkg["minDrawCount"] = 320
    pkg["syntheticOnly"] = False
    pkg["notRealEvidence"] = False
    pkg["provenance"] = {
        "source": "recorded_observations", "realEvidence": True,
        "syntheticOnly": False, "notRealEvidence": False}
    base_cases = pkg["components"]["released_baseline"]["cases"]
    pkg["splitManifest"] = {
        "splitManifestVersion": mr.CORRECTED_SPLIT_MANIFEST_VERSION,
        "outcomeIdsDisjoint": True,
        "datesDisjoint": True,
        "rollingFolds": [
            {
                "fold": fold,
                "caseCount": len([
                    case for case in base_cases if int(case["fold"]) == fold]),
                "distinctGames": len({
                    case["gameId"] for case in base_cases
                    if int(case["fold"]) == fold}),
                "distinctWeeks": len({
                    mee._week_block(case["targetDate"]) for case in base_cases
                    if int(case["fold"]) == fold}),
            }
            for fold in (1, 2, 3, 4)
        ],
    }
    pkg.pop("weights", None)
    pkg.pop("calibration", None)
    for cid in list(pkg["components"]):
        bundle = pkg["components"][cid]
        bundle["provenance"] = {
            "source": "recorded_observations", "realEvidence": True,
            "syntheticOnly": False, "notRealEvidence": False}
        bundle = _scrub_synthetic(bundle)
        for record in bundle["cases"]:
            origin_dt = replay.parse_timestamp(record["origin"])
            target_day = record["targetDate"]
            observed = target_day + "T23:00:00+00:00"
            universe = copy.deepcopy(record.get("caseUniverse") or {})
            universe["cohort"] = "origin_known_authoritative_matchup"
            universe["diagnosticRetrospective"] = False
            record["caseUniverse"] = universe
            from .test_ml_ensemble_evidence import (
                build_source_complete_contract_inputs)
            features, missingness, flags, provenance = (
                build_source_complete_contract_inputs(
                    origin=record["origin"], target_day=target_day,
                    player_id=record["playerId"], game_id=record["gameId"],
                    scoring_version=record["scoringVersion"],
                    universe=universe))
            record["inputProvenance"] = provenance
            record["features"] = features
            record["missingness"] = missingness
            record["missingnessFlags"] = flags
            record["featureColumnsSha256"] = mf.feature_columns_sha256()
            record["featureVectorLength"] = len(mf.FEATURE_COLUMNS)
            record["outcome"] = _scrub_synthetic(record["outcome"])
            record["prediction"] = _scrub_synthetic(record["prediction"])
            record["outcome"].update({
                "revisionKnownFrom": observed,
                "revisionAvailableAt": observed,
                "authoritative": True,
                "diagnosticOnly": False,
            })
            if isinstance(record["outcome"].get("revisionProvenance"), dict):
                record["outcome"]["revisionProvenance"].update({
                    "availableAt": observed,
                    "knownFrom": observed,
                    "authoritative": True,
                    "diagnosticOnly": False,
                })
            if isinstance(record.get("fitManifest"), dict):
                record["fitManifest"] = _scrub_synthetic(
                    record["fitManifest"])
                record["fitManifest"]["authoritative"] = True
            record["outcomeRevisionId"] = record["outcome"].get("revisionId")
            record["outcomeObservedAt"] = observed
            universe = copy.deepcopy(record.get("caseUniverse") or {})
            universe["cohort"] = "origin_known_authoritative_matchup"
            universe["diagnosticRetrospective"] = False
            record["caseUniverse"] = universe
            record["team"] = "fixture-team-home"
            record["opponent"] = "fixture-team-away"
            record["coverage"] = mf.make_origin_universe_coverage(
                universe, team=record["team"], opponent=record["opponent"])
            record["sourceObservations"] = (
                mf.canonical_source_observations(record["inputProvenance"]))
        if isinstance(bundle.get("fitManifests"), dict):
            for fold, manifest in list(bundle["fitManifests"].items()):
                manifest = _scrub_synthetic(manifest)
                manifest["authoritative"] = True
                bundle["fitManifests"][fold] = manifest
        pkg["components"][cid] = bundle
    pkg = _scrub_synthetic(pkg)
    # Bind the full B03 canonical split/case manifests required for real
    # evidence packages (B03a/B03b contract) to the real-shaped fixture.
    recs = pkg["components"]["released_baseline"]["cases"]
    outcomes = {}
    manifest_cases = []
    for rec in recs:
        outcome = copy.deepcopy(rec["outcome"])
        outcome.setdefault("outcomeId", rec["outcomeId"])
        outcomes[outcome["outcomeId"]] = outcome
        case = {
            key: copy.deepcopy(rec.get(key)) for key in (
                "caseId", "outcomeId", "origin", "targetDate", "gameId",
                "playerId", "team", "opponent", "leagueId",
                "scoringVersion", "featureVersion", "originVersion", "split",
                "evaluationSplit", "caseWeight", "caseUniverse",
                "inputProvenance", "coverage", "sourceObservations",
                "features", "missingness", "missingnessFlags",
                "featureColumnsSha256", "featureVectorLength")
        }
        case["season"] = mf.season_for_date(rec["targetDate"])
        case["outcome"] = outcome
        manifest_cases.append(case)
    # C25: real training-label authority requires actual retained revision
    # source rows rather than unbound outcome dicts; construct the synthetic
    # contract-fixture source store from the recorded outcomes.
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
        copy.deepcopy(manifest_cases), copy.deepcopy(outcomes),
        store=source_store,
        scoring_weights=dict(pkg["scoringWeights"]),
        scoring_version=pkg["scoringVersion"], league=pkg["leagueId"],
        season="2026", require_authoritative=True,
        include_membership_entries=True, include_outcome_ids=True,
        validate_each_case=False,
        folds=[dict(item) for item in mf.ROLLING_FOLDS], refit_periods=[],
        execution_timestamp="2026-12-22T00:00:00+00:00",
        generated_at_utc="2026-12-22T00:00:00Z")
    for case in manifest_cases:
        for block in split_manifest["splits"].values():
            for entry in block.get("membershipEntries") or []:
                if entry.get("caseId") == case["caseId"]:
                    case["caseWeight"] = float(
                        entry.get("weight", case["caseWeight"]))
    case_manifest = mr.build_canonical_case_manifest(
        manifest_cases, outcomes, split_manifest=split_manifest,
        scoring_weights=dict(pkg["scoringWeights"]),
        scoring_version=pkg["scoringVersion"], league_id=pkg["leagueId"],
        generated_at_utc="2026-12-22T00:00:00Z",
        require_authoritative_cases=True)
    pkg["splitManifest"] = split_manifest
    pkg["caseManifest"] = case_manifest
    return pkg


def _cohort_folds(package, *, evidence_kind="real", validation_mode=None):
    # Synthetic real-format contract fixtures run only in the explicit
    # non-authoritative structural validation mode; ordinary synthetic
    # diagnostic packages stay on the production diagnostic path.
    if validation_mode is None:
        validation_mode = (
            "contract_fixture" if mee._is_real_evidence(evidence_kind)
            else "production")
    validated = mee.validate_ensemble_package(
        package, evidence_kind=evidence_kind,
        min_draw_count=package.get("minDrawCount"),
        validation_mode=validation_mode)
    cases = validated["cohort"]["cases"]
    return validated, {
        str(fold): [case for case in cases
                    if case.get("fold") == fold]
        for fold in (1, 2, 3, 4)
    }


def _fit_real(package, **kwargs):
    validated, folds = _cohort_folds(
        package, evidence_kind=kwargs.get("evidence_kind", "real"))
    cases = validated["cohort"]["cases"]
    dev = [case for case in cases if case["split"] == "development"]
    kwargs.setdefault("component_ids",
                      ["released_baseline", "task2_direct_score",
                       "task3_forest_box"])
    kwargs.setdefault("baseline_component_id", "released_baseline")
    kwargs.setdefault("evidence_kind", "real")
    kwargs.setdefault("created_utc", "2026-12-22T00:00:00Z")
    kwargs.setdefault("validation_mode", "contract_fixture")
    return a10b.fit_weights_on_earlier_folds(
        folds, development_cases_for_boundary=dev,
        earliest_evaluated_origin=min(
            (case["origin"] for case in dev), key=replay.parse_timestamp),
        earliest_evaluated_target=min(case["targetDate"] for case in dev),
        scoring_weights=PRIMARY_WEIGHTS, scoring_version=PRIMARY_VERSION,
        league_id=mr.PRIMARY_LEAGUE["leagueId"], ensemble_kind="score_only",
        package=package, **kwargs)


def _find_record(package, *, target_date, player_id, game_id,
                 component_id="released_baseline"):
    for record in package["components"][component_id]["cases"]:
        if (record["targetDate"] == target_date
                and record["playerId"] == player_id
                and record["gameId"] == game_id):
            return record
    raise AssertionError("record not found")


def _all_component_records(package, *, target_date, player_id, game_id):
    found = []
    for bundle in package["components"].values():
        for record in bundle["cases"]:
            if (record["targetDate"] == target_date
                    and record["playerId"] == player_id
                    and record["gameId"] == game_id):
                found.append(record)
    return found


class FitLedgerNegativeTests(unittest.TestCase):
    def test_prior_real_labelled_synthetic_fitter_probe_explicit_blocker(self):
        # Reproduces the audit probe: synthetic fixture cases labelled real at
        # the fitter call previously returned a real-labelled manifest with
        # authoritative=False and a derived target-date bound.
        package = mee.build_synthetic_evidence_package(ensemble_kind="score_only")
        validated, folds = _cohort_folds(
            package, evidence_kind="synthetic_fixture")
        cases = validated["cohort"]["cases"]
        dev = [case for case in cases if case["split"] == "development"]
        with self.assertRaises(mfl.FitLedgerError) as ctx:
            a10b.fit_weights_on_earlier_folds(
                folds, component_ids=[
                    "released_baseline", "task2_direct_score",
                    "task3_forest_box"],
                baseline_component_id="released_baseline",
                development_cases_for_boundary=dev,
                earliest_evaluated_origin=min(
                    (case["origin"] for case in dev),
                    key=replay.parse_timestamp),
                earliest_evaluated_target=min(
                    case["targetDate"] for case in dev),
                scoring_weights=PRIMARY_WEIGHTS,
                scoring_version=PRIMARY_VERSION,
                league_id=mr.PRIMARY_LEAGUE["leagueId"],
                ensemble_kind="score_only", evidence_kind="real",
                package=package, created_utc="2026-12-22T00:00:00Z",
                evaluated_outcome_ids=sorted({
                    case["outcomeId"] for case in dev}))
        self.assertEqual(ctx.exception.code, "synthetic_real_evidence_conflict")
        self.assertIn("synthetic/fixture stub", str(ctx.exception))
        # Real-shaped synthetic fixture runs only in the explicit structural
        # contract-fixture mode and remains non-authoritative; no real-labelled
        # synthetic manifest is produced.
        out = _fit_real(_real_shaped_package())
        self.assertFalse(out["authoritative"])
        self.assertFalse(out["fitManifest"]["authoritative"])
        self.assertTrue(out["syntheticOnly"])
        self.assertTrue(out["diagnosticOnly"])
        self.assertTrue(out["structuralValidationOnly"])
        self.assertFalse(out["authoritativeEligible"])
        self.assertFalse(out["realEvidenceBound"])
        self.assertEqual(out["evidenceKind"], "contract_fixture")

    def test_missing_exact_availability_cannot_become_authoritative_via_bound(self):
        package = _real_shaped_package()
        records = _all_component_records(
            package, target_date="2026-01-05", player_id="p10w",
            game_id="g10w")
        # Date-only provenance with a tampered aggregate authoritative flag.
        templates = []
        for record in records:
            templates.append(record["inputProvenance"])
        date_only = mf.make_case_input_provenance(
            [{
                "source": "recorded_history",
                "revisionId": "rev-date-only",
                "availableAt": "2025-12-30",
                "evidenceQuality": "date_level_approximation",
            }],
            origin=records[0]["origin"], player_id=records[0]["playerId"],
            game_id=records[0]["gameId"],
            target_date=records[0]["targetDate"])
        date_only["authoritative"] = True
        for record in records:
            record["inputProvenance"] = copy.deepcopy(date_only)
        with self.assertRaises((mfl.FitLedgerError,
                                mee.EnsembleEvidenceError)) as ctx:
            _fit_real(package)
        self.assertIn(ctx.exception.code, (
            "missing_input_availability", "case_provenance_invalid",
            "case_manifest_provenance_mismatch"))
        # Missing provenance also blocks real fitting explicitly.
        package = _real_shaped_package()
        records = _all_component_records(
            package, target_date="2026-01-05", player_id="p10w",
            game_id="g10w")
        for record in records:
            record.pop("inputProvenance", None)
        with self.assertRaises((mfl.FitLedgerError,
                                mee.EnsembleEvidenceError)) as ctx:
            _fit_real(package)
        self.assertIn(ctx.exception.code, (
            "missing_fit_input_identity", "missing_case_input_provenance",
            "case_provenance_invalid"))
        # A diagnostic ledger with incomplete availability never claims an
        # actual maxInputAvailability; flipping flags alone does not pass.
        rp = _real_shaped_package()
        validated, folds = _cohort_folds(rp, evidence_kind="real")
        cases = validated["cohort"]["cases"]
        missing_record = copy.deepcopy(folds["1"][0])
        missing_record["_ledgerRoles"] = ["weight_fit_global_fold"]
        missing_record["_baselineScaleEligible"] = True
        missing_record.pop("outcomeEvidence", None)
        used = []
        for fold in ("1", "2", "3", "4"):
            for case in folds[fold]:
                if case.get("playedEligible") and all(
                        (case.get("components") or {}).get(cid, {}).get(
                            "available")
                        and (case.get("components") or {}).get(cid, {}).get(
                            "status") == "usable"
                        and not (case.get("components") or {}).get(cid, {}).get(
                            "explicitFallback")
                        for cid in ("released_baseline", "task2_direct_score",
                                    "task3_forest_box")):
                    view = dict(case)
                    view["_ledgerRoles"] = [
                        "weight_fit_global_fold"]
                    view["_baselineScaleEligible"] = True
                    if case["caseId"] == missing_record["caseId"]:
                        view = missing_record
                    used.append(view)
        eval_outcomes = sorted({
            case["outcomeId"] for case in cases
            if case["split"] == "development"})
        ledger = mfl.build_fit_consumed_input_ledger(
            role="ensemble_weights", cases=used,
            component_ids=["released_baseline", "task2_direct_score",
                           "task3_forest_box"],
            evidence_kind="real",
            execution_timestamp="2026-12-22T00:00:00Z",
            earliest_evaluated_origin=EARLIEST_EVAL_ORIGIN,
            earliest_evaluated_target="2026-10-05",
            evaluated_outcome_ids=eval_outcomes,
            target_date_min="2026-01-05", target_date_max="2026-04-20",
            synthetic_only=False, not_real_evidence=False,
            package=rp, validation_mode="contract_fixture")
        self.assertFalse(ledger["availabilityComplete"])
        self.assertIsNone(ledger["maxInputAvailability"])
        self.assertFalse(ledger["authoritative"])
        self.assertTrue(ledger["diagnosticOnly"])
        self.assertTrue(ledger["structuralValidationOnly"])
        self.assertTrue(ledger["syntheticOnly"])
        with self.assertRaises(mfl.FitLedgerError):
            mfl.validate_fit_consumed_input_ledger(
                ledger, expected_role="ensemble_weights",
                earliest_eval_origin=EARLIEST_EVAL_ORIGIN,
                earliest_eval_target="2026-10-05",
                evaluated_outcome_ids=eval_outcomes,
                require_authoritative=True,
                validation_mode="contract_fixture")
        # Tampering only the aggregate authority/source does not work: the
        # deterministic content digest also detects the edit.
        tampered = copy.deepcopy(ledger)
        tampered["authoritative"] = True
        tampered["diagnosticOnly"] = False
        tampered["maxInputAvailability"] = (
            "2026-04-20T23:59:59.999999+00:00")
        tampered["maxInputAvailabilitySource"] = (
            "derived_conservative_bound_from_fit_cutoff")
        with self.assertRaises(mfl.FitLedgerError) as ctx:
            mfl.validate_fit_consumed_input_ledger(
                tampered, expected_role="ensemble_weights",
                earliest_eval_origin=EARLIEST_EVAL_ORIGIN,
                earliest_eval_target="2026-10-05",
                evaluated_outcome_ids=eval_outcomes,
                require_authoritative=True,
                validation_mode="contract_fixture")
        self.assertEqual(ctx.exception.code, "fit_ledger_digest_mismatch")

    def test_earlier_dated_final_or_corrected_after_eval_origin_rejected(self):
        # Earlier target-date fold-4 outcome whose final/discipline correction
        # was observed after the first evaluation origin (2026-10-03T12:00Z).
        package = _real_shaped_package()
        record = _find_record(
            package, target_date="2026-04-20", player_id="p41w",
            game_id="g41w")
        record["outcome"]["finalObservedAt"] = "2026-10-04T00:00:00+00:00"
        with self.assertRaises(mee.EnsembleEvidenceError) as ctx:
            me.run_package_pipeline(
                package, evidence_kind="real", bootstrap_replicates=2000,
                validation_mode="contract_fixture",
                created_utc="2026-12-22T00:00:00Z")
        self.assertIn(ctx.exception.code, (
            "fit_input_availability_not_before_evaluation_origin",
            "fit_cutoff_not_before_evaluation_origin"))
        # A declared correction observation time also counts.
        package = _real_shaped_package()
        record = _find_record(
            package, target_date="2026-01-05", player_id="p10w",
            game_id="g10w")
        record["outcome"]["correctionObservedAt"] = "2026-10-04T00:00:00+00:00"
        with self.assertRaises(mfl.FitLedgerError) as ctx:
            _fit_real(package)
        self.assertIn(ctx.exception.code, (
            "fit_input_availability_not_before_evaluation_origin",
            "fit_cutoff_not_before_evaluation_origin"))

    def test_equality_at_origin_fails(self):
        package = _real_shaped_package()
        record = _find_record(
            package, target_date="2026-04-20", player_id="p41w",
            game_id="g41w")
        # Equality is not strictly before origin and must fail.
        record["outcome"]["finalObservedAt"] = EARLIEST_EVAL_ORIGIN
        with self.assertRaises(mee.EnsembleEvidenceError) as ctx:
            me.run_package_pipeline(
                package, evidence_kind="real", bootstrap_replicates=2000,
                validation_mode="contract_fixture",
                created_utc="2026-12-22T00:00:00Z")
        self.assertIn("not_before_evaluation_origin", ctx.exception.code)

    def test_wrong_case_ids_and_mutated_artifact_hashes_fail(self):
        package = _real_shaped_package()
        result = me.run_package_pipeline(
            package, evidence_kind="real", bootstrap_replicates=2000,
            validation_mode="contract_fixture",
            created_utc="2026-12-22T00:00:00Z")
        weights = copy.deepcopy(result["weights"])
        cases = _cohort_folds(package, evidence_kind="real")[0]["cohort"]["cases"]
        eval_cases = [case for case in cases
                      if case.get("fold") not in (1, 2, 3, 4)]
        # Wrong case ID in the deterministic ledger.
        bad_case = copy.deepcopy(weights)
        bad_case["fitLedger"]["consumedCases"][0]["caseId"] = "wrong-case-id"
        with self.assertRaises(mee.EnsembleEvidenceError) as ctx:
            mee.validate_ensemble_weight_artifact(
                bad_case, eval_cases,
                component_ids=bad_case["componentIds"],
                scoring_version=bad_case["scoringVersion"],
                scoring_weights=bad_case["scoringWeights"],
                baseline_component_id=bad_case["baselineComponentId"],
                require_authoritative=True,
                validation_mode="contract_fixture")
        self.assertIn(ctx.exception.code, (
            "fit_ledger_digest_mismatch",
            "fit_ledger_case_membership_mismatch",
            "fit_ledger_case_identity_mismatch"))
        # Mutated ledger binding hash.
        bad_hash = copy.deepcopy(weights)
        bad_hash["fitLedgerSha256"] = "0" * 64
        with self.assertRaises(mee.EnsembleEvidenceError) as ctx:
            mee.validate_ensemble_weight_artifact(
                bad_hash, eval_cases,
                component_ids=bad_hash["componentIds"],
                scoring_version=bad_hash["scoringVersion"],
                scoring_weights=bad_hash["scoringWeights"],
                baseline_component_id=bad_hash["baselineComponentId"],
                require_authoritative=True,
                validation_mode="contract_fixture")
        self.assertEqual(ctx.exception.code,
                         "fit_artifact_ledger_binding_mismatch")
        # Mutated component artifact hash inside the ledger.
        bad_comp = copy.deepcopy(weights)
        cid = bad_comp["componentIds"][0]
        bad_comp["fitLedger"]["consumedCases"][0]["components"][cid][
            "componentArtifactSha256"] = "f" * 64
        with self.assertRaises(mee.EnsembleEvidenceError) as ctx:
            mee.validate_ensemble_weight_artifact(
                bad_comp, eval_cases,
                component_ids=bad_comp["componentIds"],
                scoring_version=bad_comp["scoringVersion"],
                scoring_weights=bad_comp["scoringWeights"],
                baseline_component_id=bad_comp["baselineComponentId"],
                require_authoritative=True,
                validation_mode="contract_fixture")
        self.assertEqual(ctx.exception.code, "fit_ledger_digest_mismatch")
        # Mutated weights value fails the ledger artifact binding payload.
        bad_weight = copy.deepcopy(weights)
        bad_weight["weights"]["released_baseline"] = (
            float(bad_weight["weights"]["released_baseline"]) + 0.01)
        total = sum(bad_weight["weights"].values())
        bad_weight["weights"] = {
            key: value / total for key, value in bad_weight["weights"].items()}
        with self.assertRaises(mee.EnsembleEvidenceError) as ctx:
            mee.validate_ensemble_weight_artifact(
                bad_weight, eval_cases,
                component_ids=bad_weight["componentIds"],
                scoring_version=bad_weight["scoringVersion"],
                scoring_weights=bad_weight["scoringWeights"],
                baseline_component_id=bad_weight["baselineComponentId"],
                require_authoritative=True,
                validation_mode="contract_fixture")
        self.assertEqual(ctx.exception.code,
                         "fit_artifact_ledger_binding_mismatch")
        # Mutated calibration threshold artifact binding.
        calibration = copy.deepcopy(result["calibration"])
        calibration["thresholds"]["grid"][0] = 10.5
        package_with_artifacts = copy.deepcopy(package)
        package_with_artifacts["weights"] = weights
        package_with_artifacts["calibration"] = calibration
        with self.assertRaises(mee.EnsembleEvidenceError) as ctx:
            mee.validate_ensemble_package(
                package_with_artifacts, evidence_kind="real",
                validation_mode="contract_fixture", min_draw_count=4)
        self.assertIn(ctx.exception.code, (
            "fit_artifact_ledger_binding_mismatch",
            "calibration_ledger_binding_mismatch",
            "fit_ledger_binding_mismatch"))
        # Mutating an earlier-fold package case's outcome evidence after the
        # fit fails ledger-to-package membership/provenance binding.
        package_mutated_case = copy.deepcopy(package)
        package_mutated_case["weights"] = copy.deepcopy(result["weights"])
        package_mutated_case["calibration"] = copy.deepcopy(
            result["calibration"])
        first_case = result["weights"]["fitLedger"]["consumedCases"][0]
        records = _all_component_records(
            package_mutated_case, target_date=first_case["targetDate"],
            player_id=first_case["playerId"], game_id=first_case["gameId"])
        self.assertTrue(records)
        for record in records:
            record["outcome"]["revisionKnownFrom"] = (
                "2026-01-06T23:00:00+00:00"
                if first_case["targetDate"] == "2026-01-05"
                else record["outcome"]["revisionKnownFrom"])
        with self.assertRaises(mee.EnsembleEvidenceError) as ctx:
            mee.validate_ensemble_package(
                package_mutated_case, evidence_kind="real",
                validation_mode="contract_fixture", min_draw_count=4)
        self.assertIn(ctx.exception.code, (
            "fit_ledger_outcome_evidence_mismatch",
            "fit_ledger_digest_mismatch",
            "fit_ledger_case_membership_mismatch",
            "component_artifact_hash_mismatch",
            "case_manifest_outcome_mismatch",
            "case_manifest_provenance_mismatch"))

    def test_calibration_rejects_evaluation_threshold_dependencies(self):
        package = _real_shaped_package()
        cases = _cohort_folds(package, evidence_kind="real")[0]["cohort"]["cases"]
        eval_outcome = sorted({
            case["outcomeId"] for case in cases
            if case["split"] == "development"})[0]
        with self.assertRaises(mee.EnsembleEvidenceError) as ctx:
            me.run_package_pipeline(
                package, evidence_kind="real", bootstrap_replicates=2000,
                validation_mode="contract_fixture",
                threshold_provenance_by_block={"development": {
                    "source": "leaking_threshold_grid",
                    "sourceThrough": "2026-04-12",
                    "sourceOutcomeIds": [eval_outcome],
                    "predeclaredThresholds": list(me.DEVELOPMENT_THRESHOLDS),
                    "releaseGatePolicyVersion": me.GATE_POLICY_VERSION,
                    "neverUseEvaluationOutcomes": True}},
                created_utc="2026-12-22T00:00:00Z")
        self.assertEqual(ctx.exception.code,
                         "calibration_threshold_provenance_overlap")
        # Threshold provenance at/after the block start also fails closed.
        with self.assertRaises(ValueError):
            me.run_package_pipeline(
                package, evidence_kind="real", bootstrap_replicates=2000,
                validation_mode="contract_fixture",
                threshold_provenance_by_block={"development": {
                    "source": "late_threshold_grid",
                    "sourceThrough": "2026-10-01",
                    "predeclaredThresholds": list(me.DEVELOPMENT_THRESHOLDS),
                    "releaseGatePolicyVersion": me.GATE_POLICY_VERSION,
                    "neverUseEvaluationOutcomes": True}},
                created_utc="2026-12-22T00:00:00Z")
        with self.assertRaises(ValueError):
            me.run_package_pipeline(
                package, evidence_kind="real", bootstrap_replicates=2000,
                validation_mode="contract_fixture",
                threshold_provenance_by_block={"development": {
                    "source": "threshold_uses_eval",
                    "sourceThrough": "2026-04-12",
                    "predeclaredThresholds": list(me.DEVELOPMENT_THRESHOLDS),
                    "releaseGatePolicyVersion": me.GATE_POLICY_VERSION,
                    "neverUseEvaluationOutcomes": False}},
                created_utc="2026-12-22T00:00:00Z")

    def test_real_mode_pipeline_and_calibrator_refuse_without_authoritative_inputs(self):
        # 1. Synthetic relabel requested as real mode fails.
        synthetic = mee.build_synthetic_evidence_package(ensemble_kind="score_only")
        with self.assertRaises(mee.EnsembleEvidenceError) as ctx:
            me.run_package_pipeline(
                synthetic, evidence_kind="real", bootstrap_replicates=2000,
                created_utc="2026-12-22T00:00:00Z")
        self.assertEqual(ctx.exception.code, "synthetic_real_evidence_conflict")
        # 2. A real-labelled package with no authoritative provenance/outcome
        # availability (current-main-like absence of authoritative dataset)
        # refuses before producing weights or a calibrator.
        package = _real_shaped_package()
        for bundle in package["components"].values():
            for record in bundle["cases"]:
                record.pop("inputProvenance", None)
                record.pop("caseUniverse", None)
                record["outcome"].pop("revisionId", None)
                record["outcome"].pop("revisionAvailableAt", None)
                record["outcome"].pop("revisionKnownFrom", None)
                record["outcome"].pop("revisionProvenance", None)
                record.pop("outcomeRevisionId", None)
                record.pop("outcomeObservedAt", None)
        with tempfile.TemporaryDirectory(prefix="b04-refusal-") as tmp:
            output = Path(tmp) / "must-not-exist"
            with self.assertRaises(mee.EnsembleEvidenceError) as ctx:
                me.run_package_pipeline(
                    package, evidence_kind="real", bootstrap_replicates=2000,
                    validation_mode="contract_fixture",
                    metadata_output=output,
                    created_utc="2026-12-22T00:00:00Z")
            self.assertIn(ctx.exception.code, (
                "missing_fit_input_identity", "missing_input_availability",
                "missing_actual_input_availability",
                "non_authoritative_fit_ledger",
                "missing_fit_input_provenance",
                "missing_outcome_revision_identity",
                "missing_case_input_provenance", "missing_case_universe",
                "case_provenance_invalid", "case_universe_ineligible",
                "case_manifest_provenance_mismatch",
                "case_manifest_source_observation_mismatch",
                "case_manifest_outcome_mismatch"))
            self.assertFalse(output.exists())
        # 3. Direct real calibration artifact also refuses missing inputs.
        with self.assertRaises(mfl.FitLedgerError) as ctx:
            a10b.build_calibration_artifact(
                thresholds=me.DEVELOPMENT_THRESHOLDS,
                thresholds_by_block={
                    "development": list(me.DEVELOPMENT_THRESHOLDS),
                    "confirmation": list(me.DEVELOPMENT_THRESHOLDS),
                    "untouchedHoldout": list(me.DEVELOPMENT_THRESHOLDS)},
                provenance={
                    "source": "unit_test_development_grid",
                    "sourceThrough": "2026-04-12",
                    "neverUseEvaluationOutcomes": True},
                provenance_by_block={},
                block_starts={
                    "development": "2026-10-01",
                    "confirmation": "2026-12-16",
                    "untouchedHoldout": "2027-02-01"},
                earlier_outcome_ids=["2026-01-05|g10w|p10w"],
                fit_cutoff="2026-04-20",
                target_date_min="2026-01-05", target_date_max="2026-04-20",
                earliest_eval_origin=EARLIEST_EVAL_ORIGIN,
                earliest_eval_target="2026-10-05",
                evaluated_outcome_ids=["2026-10-05|gdevm1|pdevmulti"],
                component_ids=["released_baseline", "task2_direct_score",
                               "task3_forest_box"],
                baseline_component_id="released_baseline",
                scoring_version=PRIMARY_VERSION,
                scoring_weights=PRIMARY_WEIGHTS,
                league_id=mr.PRIMARY_LEAGUE["leagueId"],
                ensemble_kind="score_only", evidence_kind="real",
                package=_real_shaped_package(),
                validation_mode="contract_fixture",
                created_utc="2026-12-22T00:00:00Z",
                activation_status="experimental_not_activated",
                activation_allowed=False)
        self.assertEqual(ctx.exception.code, "missing_fit_input_cases")


class FitLedgerSuccessTests(unittest.TestCase):
    def test_correctly_dated_ledger_disjoint_outcomes_succeeds(self):
        package = _real_shaped_package()
        result = me.run_package_pipeline(
            package, evidence_kind="real", bootstrap_replicates=2000,
            validation_mode="contract_fixture",
            created_utc="2026-12-22T00:00:00Z")
        self.assertFalse(result["activation"]["activationAllowed"])
        self.assertTrue(result["activation"]["defaultModelUnchanged"])
        weights = result["weights"]
        calibration = result["calibration"]
        ledger = weights["fitLedger"]
        self.assertFalse(weights["authoritative"])
        self.assertTrue(weights["diagnosticOnly"])
        self.assertTrue(weights["syntheticOnly"])
        self.assertTrue(weights["structuralValidationOnly"])
        self.assertFalse(weights["fitManifest"]["authoritative"])
        self.assertFalse(ledger["authoritative"])
        self.assertTrue(ledger["structuralValidationOnly"])
        self.assertTrue(ledger["availabilityComplete"])
        self.assertEqual(ledger["maxInputAvailabilitySource"],
                         "consumed_input_ledger")
        self.assertNotIn("derived", ledger["fitInformationCutoffSource"])
        self.assertLess(replay.parse_timestamp(ledger["maxInputAvailability"]),
                        replay.parse_timestamp(EARLIEST_EVAL_ORIGIN))
        self.assertLess(replay.parse_timestamp(
            ledger["fitInformationCutoffBoundary"]),
            replay.parse_timestamp(EARLIEST_EVAL_ORIGIN))
        earliest_eval_target = min(
            case["targetDate"]
            for case in _cohort_folds(package, evidence_kind="real")[0][
                "cohort"]["cases"]
            if case["split"] == "development")
        eval_outcome_ids = sorted({
            case["outcomeId"]
            for case in _cohort_folds(package, evidence_kind="real")[0][
                "cohort"]["cases"]
            if case["split"] == "development"})
        consumed_outcomes = set(ledger["caseFoldMembership"]["allOutcomeIds"])
        self.assertFalse(consumed_outcomes & set(eval_outcome_ids))
        self.assertTrue(ledger["noEvaluatedOutcomeIdsInInputs"])
        self.assertTrue(ledger["evaluatedOutcomeIdsDisjointFromConsumed"])
        # Historical recomputation time is stored separately and never used
        # as input availability.
        self.assertEqual(ledger["historicalRecomputationUtc"],
                         "2026-12-22T00:00:00+00:00")
        self.assertNotEqual(ledger["maxInputAvailability"],
                            ledger["historicalRecomputationUtc"])
        self.assertTrue(ledger["recomputationTimeSemantics"])
        # Per-fold expanding lambda tuning dependencies: each fold's scale
        # comes only from that fold's earlier training folds.
        folds_dep = ledger["tuningDependencies"]["lambdaSelection"]["folds"]
        self.assertEqual(set(folds_dep), {"2", "3", "4"})
        for fold in ("2", "3", "4"):
            dep = folds_dep[fold]
            self.assertEqual(dep["trainingFolds"],
                             [str(i) for i in range(1, int(fold))])
            self.assertTrue(dep["scaleComputedFromTrainingFoldsOnly"])
            self.assertTrue(dep["noValidationFoldTargetsInScaleInputs"])
            scale_cases = set(dep["scaleSourceCaseIds"])
            training_case_ids = {
                case["caseId"] for case in ledger["consumedCases"]
                if str(case["fold"]) in dep["trainingFolds"]}
            validation_case_ids = {
                case["caseId"] for case in ledger["consumedCases"]
                if str(case["fold"]) == fold}
            self.assertTrue(scale_cases <= training_case_ids)
            self.assertFalse(scale_cases & validation_case_ids)
        selection = weights["penalty"]["selection"]
        for candidate in selection["candidates"]:
            for row in candidate["folds"]:
                vf = str(row["validationFold"])
                dep = folds_dep[vf]
                self.assertAlmostEqual(
                    row["lambdaScale"], dep["lambdaScale"], places=12)
                self.assertAlmostEqual(
                    row["lambda"], float(candidate["multiplier"])
                    * dep["lambdaScale"], places=9)
                self.assertEqual(row["trainingFolds"], dep["trainingFolds"])
        # Ledger binding and evaluation boundary checks on consumer path.
        cases = _cohort_folds(package, evidence_kind="real")[0]["cohort"]["cases"]
        eval_cases = [case for case in cases
                      if case.get("fold") not in (1, 2, 3, 4)]
        validation = mee.validate_ensemble_weight_artifact(
            weights, eval_cases, component_ids=weights["componentIds"],
            scoring_version=weights["scoringVersion"],
            scoring_weights=weights["scoringWeights"],
            baseline_component_id=weights["baselineComponentId"],
            require_fit_evidence=True, require_authoritative=True,
            validation_mode="contract_fixture")
        self.assertTrue(validation["valid"])
        self.assertTrue(validation["fitLedgerValidated"])
        self.assertFalse(validation["fitLedgerAuthoritative"])
        self.assertTrue(validation["structuralValidationOnly"])
        # No evaluated outcome ID can be injected into tuning/training inputs.
        with self.assertRaises(mfl.FitLedgerError) as ctx:
            mfl.validate_fit_consumed_input_ledger(
                ledger, expected_role="ensemble_weights",
                earliest_eval_origin=EARLIEST_EVAL_ORIGIN,
                earliest_eval_target=earliest_eval_target,
                evaluated_outcome_ids=sorted(
                    consumed_outcomes | set(eval_outcome_ids)),
                require_authoritative=True,
                validation_mode="contract_fixture")
        self.assertEqual(ctx.exception.code, "same_block_fit")
        # Calibration carries the same restrictions and dependency binding.
        cal_ledger = calibration["fitLedger"]
        self.assertFalse(calibration["authoritative"])
        self.assertFalse(cal_ledger["authoritative"])
        self.assertTrue(cal_ledger["structuralValidationOnly"])
        self.assertEqual(
            cal_ledger["caseFoldMembership"]["allCaseIds"],
            ledger["caseFoldMembership"]["allCaseIds"])
        self.assertEqual(cal_ledger["maxInputAvailability"],
                         ledger["maxInputAvailability"])
        self.assertEqual(calibration["fitInformationCutoff"],
                         weights["fitInformationCutoff"])
        self.assertEqual(
            cal_ledger["calibrationDependencies"]["weightFitLedgerSha256"],
            weights["fitLedgerSha256"])
        self.assertEqual(
            cal_ledger["calibrationDependencies"]["thresholds"],
            calibration["thresholds"])
        self.assertLess(
            cal_ledger["calibrationDependencies"]["thresholdProvenance"][
                "sourceThrough"],
            me.PREDECLARED_BLOCKS["development"]["start"])
        # Re-validating the full real package with produced artifacts passes.
        package_with_artifacts = copy.deepcopy(package)
        package_with_artifacts["weights"] = weights
        package_with_artifacts["calibration"] = calibration
        validated_package = mee.validate_ensemble_package(
            package_with_artifacts, evidence_kind="real", min_draw_count=4,
            validation_mode="contract_fixture")
        self.assertFalse(validated_package["weightsArtifact"][
            "fitLedgerAuthoritative"])
        self.assertFalse(validated_package["calibration"][
            "fitLedgerAuthoritative"])
        self.assertTrue(validated_package["structuralValidationOnly"])
        self.assertFalse(validated_package["authoritativeEligible"])
        # Deterministic ledger hash on repeat with frozen created_utc.
        second = me.run_package_pipeline(
            package, evidence_kind="real", bootstrap_replicates=2000,
            validation_mode="contract_fixture",
            created_utc="2026-12-22T00:00:00Z")
        self.assertEqual(weights["fitLedgerSha256"],
                         second["weights"]["fitLedgerSha256"])
        self.assertEqual(weights["fitLedgerInputDigest"],
                         second["weights"]["fitLedgerInputDigest"])
        self.assertEqual(weights["fitLedger"]["consumedInputDigest"],
                         second["weights"]["fitLedger"]["consumedInputDigest"])
        self.assertEqual(calibration["fitLedgerSha256"],
                         second["calibration"]["fitLedgerSha256"])

    def test_per_fold_lambda_scale_uses_only_earlier_training_inputs(self):
        from . import scoring_line as sl
        package = _real_shaped_package()
        # Make fold-1 baseline box draws wider so folds differ in CRPS scale.
        line_low = mee._synthetic_box_line("low")
        line_high = mee._synthetic_box_line("high")
        for record in package["components"]["released_baseline"]["cases"]:
            if int(record["fold"]) == 1:
                pred = record["prediction"]
                if pred.get("boxScoreDraws"):
                    draw_count = int(pred["drawCount"])
                    lines = [line_high if index % 2 else line_low
                             for index in range(draw_count)]
                    box = mee._box_fields_lists(lines)
                    minutes = list(pred.get("minutesDraws") or
                                   [32.5] * draw_count)
                    scores = sl.score_box_arrays(
                        box, PRIMARY_WEIGHTS, minutes=minutes)
                    pred["boxScoreDraws"] = box
                    pred["minutesDraws"] = minutes
                    pred["scoreDraws"] = [float(item) for item in scores]
                    pred["predictionOutcome"] = (
                        mpc_build_prediction_outcome(
                            pred, scoring_weights=PRIMARY_WEIGHTS))
        result = me.run_package_pipeline(
            package, evidence_kind="real", bootstrap_replicates=2000,
            validation_mode="contract_fixture",
            created_utc="2026-12-22T00:00:00Z")
        selection = result["weights"]["penalty"]["selection"]
        scales = selection["lambdaScaleByValidationFold"]
        folds_dep = result["weights"]["fitLedger"]["tuningDependencies"][
            "lambdaSelection"]["folds"]
        self.assertEqual(scales["2"], folds_dep["2"]["lambdaScale"])
        self.assertEqual(scales["3"], folds_dep["3"]["lambdaScale"])
        self.assertEqual(scales["4"], folds_dep["4"]["lambdaScale"])
        # Fold 2's scale uses only fold 1; fold 3 adds fold 2; fold 4 adds 3.
        self.assertNotEqual(scales["2"], scales["3"])
        self.assertEqual(set(folds_dep["2"]["scaleSourceCaseIds"]) <= {
            case["caseId"] for case in result["weights"]["fitLedger"][
                "consumedCases"] if str(case["fold"]) == "1"}, True)
        final_scale = result["weights"]["penalty"]["lambdaScale"]
        self.assertNotEqual(final_scale, scales["2"])
        for candidate in selection["candidates"]:
            for row in candidate["folds"]:
                self.assertAlmostEqual(
                    row["lambda"], float(candidate["multiplier"])
                    * row["lambdaScale"], places=9)
                self.assertEqual(row["scaleSource"],
                                 "earlier_training_folds_only")
        # Missing/leaked per-fold scale mapping is rejected by the selector.
        with self.assertRaises(ValueError):
            me._select_lambda_by_earlier_folds(
                {}, 1.0, component_ids=["a", "b"],
                lambda_scale_by_fold={"2": 1.0})

    def test_synthetic_sample_executes_exact_crps_without_activation(self):
        package = mee.build_synthetic_evidence_package(ensemble_kind="score_only")
        first = me.run_package_pipeline(
            package, bootstrap_replicates=25,
            created_utc="2026-12-22T00:00:00Z")
        second = me.run_package_pipeline(
            package, bootstrap_replicates=25,
            created_utc="2026-12-22T00:00:00Z")
        self.assertFalse(first["activation"]["activationAllowed"])
        self.assertEqual(first["activation"]["activationStatus"],
                         "experimental_blocked_non_real_evidence")
        self.assertTrue(first["activation"]["defaultModelUnchanged"])
        weights = first["weights"]
        self.assertTrue(weights["syntheticOnly"])
        self.assertTrue(weights["diagnosticOnly"])
        self.assertFalse(weights["authoritative"])
        self.assertFalse(weights["fitManifest"]["authoritative"])
        self.assertEqual(weights["evidenceKind"], "synthetic_fixture")
        self.assertTrue(weights["fitLedger"]["syntheticOnly"])
        self.assertTrue(weights["fitLedger"]["diagnosticOnly"])
        self.assertAlmostEqual(sum(weights["weights"].values()), 1.0, places=12)
        # Exact CRPS optimization result is reported with metrics.
        final_fit = weights["finalFit"]
        self.assertAlmostEqual(
            final_fit["objective"],
            me.penalized_objective(
                np.asarray([weights["weights"][cid]
                            for cid in weights["componentIds"]]),
                np.asarray(final_fit["A"]), np.asarray(final_fit["B"]),
                final_fit["lambda"]),
            places=9)
        dev = first["activation"]["blocks"]["development"]["common_matched"]
        self.assertIn("metrics", dev["ensemble"]["summary"])
        self.assertGreater(dev["ensemble"]["summary"]["cases"], 0)
        self.assertEqual(weights["fitLedgerSha256"],
                         second["weights"]["fitLedgerSha256"])
        # Synthetic ledger remains labelled synthetic even when a caller asks
        # for real mode (relabel fails).
        with self.assertRaises(mee.EnsembleEvidenceError) as ctx:
            me.run_package_pipeline(
                package, evidence_kind="real", bootstrap_replicates=2000,
                created_utc="2026-12-22T00:00:00Z")
        self.assertEqual(ctx.exception.code, "synthetic_real_evidence_conflict")
        raw = json.dumps(first["metadataPayload"], sort_keys=True,
                         separators=(",", ":"), allow_nan=False)
        for forbidden in ('"scoreDraws"', '"boxScoreDraws"', '"minutesDraws"'):
            self.assertNotIn(forbidden, raw)
        self.assertLess(len(raw), 400000)
        # Legacy synthetic package missing per-case provenance still executes
        # as explicitly labelled diagnostic-only output (derived bound never
        # authoritative) without activation.
        legacy = copy.deepcopy(package)
        for bundle in legacy["components"].values():
            for record in bundle["cases"]:
                record.pop("inputProvenance", None)
        diagnostic = me.run_package_pipeline(
            legacy, bootstrap_replicates=5,
            created_utc="2026-12-22T00:00:00Z")
        self.assertTrue(diagnostic["weights"]["syntheticOnly"])
        self.assertTrue(diagnostic["weights"]["diagnosticOnly"])
        self.assertFalse(diagnostic["weights"]["authoritative"])
        self.assertFalse(diagnostic["weights"]["fitManifest"]["authoritative"])
        self.assertFalse(diagnostic["weights"]["fitLedger"]["availabilityComplete"])
        self.assertIsNone(diagnostic["weights"]["fitLedger"][
            "maxInputAvailability"])
        self.assertEqual(
            diagnostic["weights"]["fitManifest"]["maxInputAvailabilitySource"],
            "derived_conservative_bound_from_fit_cutoff")
        self.assertFalse(diagnostic["activation"]["activationAllowed"])
        self.assertTrue(diagnostic["validation"]["syntheticOnly"])
        # The same diagnostic derived bound cannot be passed off as real.
        with self.assertRaises(mee.EnsembleEvidenceError) as ctx:
            me.run_package_pipeline(
                legacy, evidence_kind="real", bootstrap_replicates=2000,
                created_utc="2026-12-22T00:00:00Z")
        self.assertEqual(ctx.exception.code, "synthetic_real_evidence_conflict")


def mpc_build_prediction_outcome(prediction, *, scoring_weights):
    from . import ml_prediction_contract as mpc
    return mpc.build_prediction_outcome(
        prediction, scoring_weights=scoring_weights)


# Ml evidence kind c02

CONFLICT = "synthetic_real_evidence_conflict"


def _fictional_weekly_events():
    """The C04 audit fictional three-event fixture (contract fixture only)."""
    digest = "a" * 64
    rows = (
        ("li-w8", 8, 25.0, 20.0, 0.8, 0.5),
        ("li-w9", 9, 20.0, 20.0, 0.1, 0.5),
        ("li-w10", 10, 18.0, 15.5, 0.75, 0.4),
    )
    events = []
    for i, (decision_id, week, actual, beat, prob, base_prob) in enumerate(rows):
        events.append({
            "decisionId": decision_id,
            "evidenceKind": "real",
            "evidenceType": "saved_lock_in_decision",
            "verificationStatus": "independently_verified",
            "evidenceClass": "independently_verified_contemporaneous",
            "authoritativeVerified": True,
            "prospectiveEligible": True,
            "authoritativeProspectiveEligible": True,
            "prospectiveBlockers": [],
            "excludedFromEvidence": False,
            "source": "trusted_retained_provider_artifact",
            "sourceEvidenceId": f"provider-record-{i}-{digest[:8]}",
            "contentSha256": digest,
            "payloadHash": digest,
            "verificationMethod": "trusted_retained_provider_artifact_sha256",
            "decisionAt": "2026-12-19T18:00:00+00:00",
            "observedAt": "2026-12-19T18:00:05+00:00",
            "deadline": "2026-12-20T13:00:00+00:00",
            "syntheticOnly": False,
            "notRealEvidence": False,
            "season": "2026", "week": week,
            "periodVerified": True, "weekAssignmentVerified": True,
            "groupKey": f"group-{i}",
            "savedEligibleGameIds": [f"g{i}a", f"g{i}b"],
            "gradedGameIds": [f"g{i}a", f"g{i}b"],
            "gameSetVerified": True,
            "scoreToBeat": beat,
            "actualWeeklyBest": actual,
            "verifiedFinal": True, "gradeStatus": "graded",
            "gradingEvidence": {
                "finalVerified": True, "completionVerified": True,
                "gradeStatus": "graded",
                "resultRevisionId": f"grade-rev-{i}"},
            "resultRevisionId": f"grade-rev-{i}",
            "pBeatsScoreIfPlaysSelectedGames": prob,
            "baselinePBeatsScoreIfPlaysSelectedGames": base_prob,
            "pathModelVersion": "weekly-lockin-independent-2",
        })
    return events


def _marker_positive(value):
    if isinstance(value, bool):
        return value
    if value is None:
        return False
    if isinstance(value, str):
        return value.strip().casefold() not in (
            "", "false", "0", "no", "none", "null", "off")
    if isinstance(value, (int, float)):
        return value != 0
    if isinstance(value, dict):
        return any(_marker_positive(item) for item in value.values())
    if isinstance(value, list):
        return any(_marker_positive(item) for item in value)
    return bool(value)


_SCRUB_MARKER_KEYS = {
    "syntheticonly", "notrealevidence", "contractfixtureonly",
    "contractfixture", "fixtureonly", "diagnosticonly", "synthetic",
    "fixture", "syntheticfixture", "syntheticfixtureonly",
}
_SCRUB_NORMATIVE_SEGMENTS = (
    ".predeclaration", ".splits", ".membershipDeclaration",
    ".correctedSplits", ".developmentExtension", ".rollingFolds",
)


_SCRUB_IDENTITY_KEYS = {
    "source", "sourcename", "sourcekind", "sourcetype", "sourceid",
    "provider", "providerkind", "producer", "producerkind", "builder",
    "generator", "datasource", "datasetsource", "revisionsource",
    "fittype", "componentversion", "modelversion", "candidateversion",
    "bundleversion", "version", "fixtureversion", "exportkind",
}


def _scrub_text(value):
    text = re.sub(r"synthetic", "recorded", value, flags=re.IGNORECASE)
    text = re.sub(r"fixture", "observed", text, flags=re.IGNORECASE)
    return text


def _scrub_fixture_markers(value, path="package"):
    """Return a deep copy with positive explicit fixture markers removed.

    Explicit false booleans and normative manifest governance fields are
    preserved so manifest hashes remain consistent.  Only identity/version
    strings are rewritten; unrelated values such as team labels are preserved.
    """
    if isinstance(value, dict):
        cleaned = {}
        for key, item in value.items():
            norm = re.sub(r"([a-z0-9])([A-Z])", r"\1_\2", str(key))
            norm = "".join(ch for ch in norm.casefold() if ch.isalnum())
            child_path = f"{path}.{key}"
            if path in ("package.splitManifest", "package.caseManifest"):
                # Do not mutate manifest content; marker placement tests reject
                # before hash validation and structural tests reuse manifests.
                cleaned[key] = copy.deepcopy(item)
                continue
            normative = norm in (
                "diagnosticonly", "retrospectivedevelopmentdiagnosticonly",
                "diagnosticsubset") and any(
                    segment in path for segment in _SCRUB_NORMATIVE_SEGMENTS)
            looks_marker = (
                norm in _SCRUB_MARKER_KEYS or "fixture" in norm
                or "synthetic" in norm)
            if looks_marker and not normative and _marker_positive(item):
                continue
            if isinstance(item, str) and (
                    norm in _SCRUB_IDENTITY_KEYS
                    or "sourceversions" in path
                    or "fallbackmetadata" in path
                    or "predictionoutcome" in path and norm in ("source", "version", "candidateversion")):
                cleaned[key] = _scrub_text(item)
                continue
            cleaned[key] = _scrub_fixture_markers(item, child_path)
        return cleaned
    if isinstance(value, list):
        return [_scrub_fixture_markers(item, f"{path}[]") for item in value]
    return value


def _marker_names(document):
    disposition = mek.inspect_evidence(document)
    return set(disposition["markerNames"])


class C02EvidenceKindClassifierTests(unittest.TestCase):
    def test_audit_probe_build_real_contract_package_is_rejected_in_real_mode(self):
        package = build_real_contract_package()
        disposition = mek.inspect_evidence(
            package, requested_evidence_kind="real")
        self.assertEqual(disposition["evidenceKind"], "contract_fixture")
        self.assertTrue(disposition["syntheticOnly"])
        self.assertTrue(disposition["fixtureOnly"])
        self.assertTrue(disposition["diagnosticOnly"])
        self.assertFalse(disposition["authoritativeEligible"])
        self.assertFalse(disposition["realEvidenceBound"])
        self.assertTrue(disposition["conflict"])
        self.assertIn(CONFLICT, disposition["blockerCodes"])
        # Recognizes both explicitly declared marker placements.
        names = set(disposition["markerNames"])
        self.assertIn("contractFixtureOnly", names)
        self.assertIn("contractFixture", names)
        with self.assertRaises(ev.EnsembleEvidenceError) as ctx:
            ev.validate_ensemble_package(package, min_draw_count=4)
        self.assertEqual(ctx.exception.code, CONFLICT)
        message = str(ctx.exception)
        self.assertIn("contractFixtureOnly", message)
        self.assertIn("contractFixture", message)

    def test_normalized_disposition_fields_and_no_contradictory_real_binding(self):
        package = build_real_contract_package()
        disposition = mek.inspect_evidence(
            package, requested_evidence_kind="real")
        for key in (
                "evidenceKind", "syntheticOnly", "diagnosticOnly",
                "authoritativeEligible", "realEvidenceBound", "markerSet",
                "markers", "blockerCodes", "sourceVersions",
                "manifestIdentities", "sourceIdentityValues",
                "sourceVerification", "activationAllowed"):
            self.assertIn(key, disposition)
        self.assertFalse(disposition["activationAllowed"])
        self.assertTrue(disposition["defaultModelUnchanged"])
        self.assertEqual(disposition["requestedEvidenceKind"], "real")
        self.assertEqual(disposition["validationMode"], "production")
        self.assertTrue(disposition["sourceVersions"])
        self.assertTrue(disposition["manifestIdentities"])

    def test_marker_placement_matrix_across_producer_levels(self):
        base = _scrub_fixture_markers(build_real_contract_package())
        # The scrubbed package has no explicit fixture/diagnostic markers.
        self.assertEqual(mek.collect_evidence_markers(base), [])
        mutation_cases = {
            "package_top_level": lambda p: p.update(
                {"contractFixtureOnly": True}),
            "package_provenance": lambda p: p["provenance"].update(
                {"contractFixtureOnly": True}),
            "package_source_versions": lambda p: p.update(
                {"sourceVersions": {"contractFixture": "c02-1"}}),
            "bundle_provenance": lambda p: p["components"]["released_baseline"][
                "provenance"].update({"diagnosticOnly": True}),
            "bundle_source_versions": lambda p: p["components"][
                "released_baseline"]["sourceVersions"].update(
                    {"contractFixture": "c02-1"}),
            "bundle_configuration": lambda p: p["components"][
                "released_baseline"].update(
                    {"configuration": {"fixtureOnly": True}}),
            "per_case_provenance": lambda p: p["components"][
                "released_baseline"]["cases"][0].setdefault(
                    "provenance", {}).update({"syntheticOnly": True}),
            "per_case_outcome": lambda p: p["components"][
                "released_baseline"]["cases"][0]["outcome"].update(
                    {"diagnosticOnly": True}),
            "per_case_fit_manifest": lambda p: p["components"][
                "released_baseline"]["cases"][0]["fitManifest"].update(
                    {"contractFixtureOnly": True}),
            "split_manifest_provenance": lambda p: p["splitManifest"].update(
                {"provenance": {"contractFixtureOnly": True}}),
            "split_manifest_source_versions": lambda p: p["splitManifest"].update(
                {"sourceVersions": {"contractFixture": "c02-1"}}),
            "case_manifest_provenance": lambda p: p["caseManifest"].update(
                {"provenance": {"syntheticOnly": True}}),
            "known_fixture_source_name": lambda p: p["provenance"].update(
                {"source": "synthetic_fixture_builder"}),
            "known_fixture_bundle_source": lambda p: p["components"][
                "released_baseline"]["provenance"].update(
                    {"source": "fixture_stub_non_production"}),
            "producer_configuration": lambda p: p.update(
                {"producerConfiguration": {"fixtureOnly": True}}),
            "output_artifact_flag": lambda p: p.update(
                {"diagnosticOnly": True}),
        }
        baseline_markers = set(ev._real_evidence_synthetic_markers(base))
        baseline_b04 = set(ev.package_synthetic_markers(base))
        baseline_a10b = set(a10b._package_synthetic_markers(base, "real"))
        self.assertEqual(baseline_markers, baseline_b04)
        self.assertEqual(baseline_a10b, baseline_markers)
        for name, mutate in mutation_cases.items():
            with self.subTest(placement=name):
                package = copy.deepcopy(base)
                mutate(package)
                markers = ev.package_synthetic_markers(package)
                self.assertTrue(markers, name)
                # All marker scanners share the canonical allowlist.
                self.assertEqual(
                    set(ev._real_evidence_synthetic_markers(package)),
                    set(markers))
                self.assertTrue(
                    set(markers) <= set(
                        a10b._package_synthetic_markers(package, "real")))
                if not name.startswith(("package_", "known_")):
                    self.assertTrue(set(markers) - baseline_markers, name)
                # Production real mode rejects before structural validation,
                # including when the fixture is correctly rehashed/packaged.
                with self.assertRaises(ev.EnsembleEvidenceError) as ctx:
                    ev.validate_ensemble_package(
                        package, min_draw_count=4,
                        source_verifier=lambda binding, context=None: {
                            "verified": True,
                            "sourceId": "mock-frozen-source-1"})
                self.assertEqual(ctx.exception.code, CONFLICT)

    def test_explicit_false_booleans_and_unrelated_text_no_false_positives(self):
        base = _scrub_fixture_markers(build_real_contract_package())
        base["syntheticOnly"] = False
        base["notRealEvidence"] = False
        base["contractFixtureOnly"] = False
        base["fixtureOnly"] = False
        base["diagnosticOnly"] = False
        base["provenance"]["realEvidence"] = True
        base["provenance"]["contractFixtureOnly"] = False
        base["provenance"]["syntheticOnly"] = False
        base["provenance"]["note"] = (
            "fixture-free unrelated narrative text is not a marker")
        base["components"]["released_baseline"]["sourceVersions"] = {
            "synthetic": "",
            "contractFixture": False,
        }
        self.assertEqual(mek.collect_evidence_markers(base), [])
        # Explicit realEvidence=False also marks diagnostic/non-real data.
        non_real = copy.deepcopy(base)
        non_real["provenance"]["realEvidence"] = False
        self.assertTrue(mek.collect_evidence_markers(non_real))
        self.assertTrue(mek.inspect_evidence(
            non_real, requested_evidence_kind="real")["conflict"])
        # Absent markers are not positive proof of real observations: real
        # mode still requires an independently resolving source verifier.
        with self.assertRaises(ev.EnsembleEvidenceError) as ctx:
            ev.validate_ensemble_package(base, min_draw_count=4)
        self.assertIn(ctx.exception.code, (
            mek.UNVERIFIED_SOURCE_IDENTITY_CODE,
            mek.MISSING_REAL_PROVENANCE_CODE))

    def test_mock_source_verifier_cannot_clear_fixture_markers(self):
        package = build_real_contract_package()
        calls = []

        def verifier(binding, context=None):
            calls.append((binding, context))
            return {"verified": True, "sourceId": "mock-frozen-source-1",
                    "sourceManifestSha256": "a" * 64}

        with self.assertRaises(ev.EnsembleEvidenceError) as ctx:
            ev.validate_ensemble_package(
                package, min_draw_count=4, source_verifier=verifier)
        self.assertEqual(ctx.exception.code, CONFLICT)
        self.assertTrue(calls)  # verifier invoked but markers still win
        structural = ev.validate_ensemble_package(
            package, min_draw_count=4, source_verifier=verifier,
            validation_mode="contract_fixture")
        self.assertFalse(structural["sourceIdentityVerified"])
        self.assertFalse(structural["authoritativeEligible"])
        self.assertFalse(structural["realEvidenceBound"])
        self.assertTrue(structural["structuralValidationOnly"])
        self.assertTrue(structural["syntheticOnly"])
        self.assertFalse(structural["activationAllowed"])

    def test_structural_validation_never_grants_activation_or_real_authority(self):
        package = build_real_contract_package()
        validated = ev.validate_ensemble_package(
            package, min_draw_count=4, validation_mode="contract_fixture")
        self.assertEqual(validated["evidenceKind"], "contract_fixture")
        self.assertTrue(validated["syntheticOnly"])
        self.assertTrue(validated["fixtureOnly"])
        self.assertTrue(validated["diagnosticOnly"])
        self.assertTrue(validated["structuralValidationOnly"])
        self.assertFalse(validated["authoritativeEligible"])
        self.assertFalse(validated["realEvidenceBound"])
        self.assertTrue(validated["diagnosticFixturePath"])
        self.assertFalse(validated["activationAllowed"])
        self.assertTrue(validated["defaultModelUnchanged"])
        self.assertEqual(
            validated["evidenceDisposition"]["evidenceKind"],
            "contract_fixture")
        self.assertFalse(
            validated["evidenceDisposition"]["authoritativeEligible"])

    def test_c04_fabricated_weekly_fixture_and_weekly_marker_rejection(self):
        events = _fictional_weekly_events()
        self.assertEqual(mek.collect_evidence_markers(events), [])
        # Mark one fictional event with an explicit fixture marker; production
        # real mode rejects before grading, even with explicit false flags.
        marked = copy.deepcopy(events)
        marked[0]["provenance"] = {"contractFixtureOnly": True}
        marked[1]["source"] = "synthetic_fixture_builder"
        marked[2]["syntheticOnly"] = False
        with self.assertRaises(ValueError) as ctx:
            a10b.evaluate_weekly_lock_in_events(marked, evidence_kind="real")
        self.assertIn(CONFLICT, str(ctx.exception))
        self.assertIn("synthetic/fixture", str(ctx.exception))
        diagnostic = a10b.evaluate_weekly_lock_in_events(
            marked, evidence_kind="synthetic_fixture")
        self.assertFalse(diagnostic["activationAllowed"])
        self.assertTrue(diagnostic["diagnosticOnly"])
        self.assertFalse(diagnostic["fullEvidencePass"])
        self.assertTrue(diagnostic["evidenceDisposition"]["fixtureOnly"])
        self.assertFalse(
            diagnostic["evidenceDisposition"]["authoritativeEligible"])


class C02RealModeIntakeAndIntegrationTests(unittest.TestCase):
    def test_direct_fitter_pipeline_and_cli_reject_fixture_real_mode(self):
        package = build_real_contract_package()
        # Structural validation is used only to collect cohort cases/folds;
        # the direct fitter is then invoked in production real mode.
        structural = ev.validate_ensemble_package(
            package, min_draw_count=4, validation_mode="contract_fixture")
        cases = structural["cohort"]["cases"]
        folds = {str(fold): [case for case in cases
                             if case.get("fold") == fold]
                 for fold in (1, 2, 3, 4)}
        dev = [case for case in cases if case["split"] == "development"]
        with self.assertRaises(mfl.FitLedgerError) as ctx:
            a10b.fit_weights_on_earlier_folds(
                folds, component_ids=structural["componentIds"],
                baseline_component_id="released_baseline",
                development_cases_for_boundary=dev,
                earliest_evaluated_origin=min(
                    (case["origin"] for case in dev),
                    key=replay.parse_timestamp),
                earliest_evaluated_target=min(
                    case["targetDate"] for case in dev),
                scoring_weights=structural["scoringWeights"],
                scoring_version=structural["scoringVersion"],
                league_id=structural["leagueId"],
                ensemble_kind="score_only", evidence_kind="real",
                package=package, created_utc="2026-12-22T00:00:00Z",
                evaluated_outcome_ids=sorted({
                    case["outcomeId"] for case in dev}))
        self.assertEqual(ctx.exception.code, CONFLICT)
        # Direct older fitter also rejects fixture-marked case input.
        marked_cases = copy.deepcopy(dev)
        marked_cases[0]["provenance"] = {"contractFixtureOnly": True}
        with self.assertRaises(ValueError) as fit_ctx:
            me.fit_ensemble_weights(
                folds, component_ids=structural["componentIds"],
                baseline_component_id="released_baseline",
                development_cases_for_scale=marked_cases,
                scoring_weights=structural["scoringWeights"],
                scoring_version=structural["scoringVersion"],
                league_id=structural["leagueId"], ensemble_kind="score_only",
                evidence_kind="real", created_utc="2026-12-22T00:00:00Z")
        self.assertIn(CONFLICT, str(fit_ctx.exception))
        # Actual package pipelines reject before fit or metadata output.
        with tempfile.TemporaryDirectory(prefix="c02-cli-") as tmp:
            tmp_path = Path(tmp)
            pkg_path = tmp_path / "innocuous-renamed-input.json"
            pkg_path.write_text(json.dumps(package), encoding="utf-8")
            meta_path = tmp_path / "must_not_exist_metadata"
            with self.assertRaises(ev.EnsembleEvidenceError) as ctx:
                me.run_package_pipeline(
                    package, evidence_kind="real",
                    bootstrap_replicates=2000,
                    created_utc="2026-12-22T00:00:00Z")
            self.assertEqual(ctx.exception.code, CONFLICT)
            with self.assertRaises(ev.EnsembleEvidenceError) as ctx:
                a10b.run_package_pipeline(
                    package, evidence_kind="real",
                    bootstrap_replicates=2000,
                    created_utc="2026-12-22T00:00:00Z")
            self.assertEqual(ctx.exception.code, CONFLICT)
            with self.assertRaises(ev.EnsembleEvidenceError) as ctx:
                ev.load_ensemble_package(
                    pkg_path, evidence_kind="real", min_draw_count=4)
            self.assertEqual(ctx.exception.code, CONFLICT)
            options = SimpleNamespace(
                action="ml", ml_action="ensemble-fit", input=pkg_path,
                output=meta_path, scoring=None, ensemble_kind=None,
                fallback_policy=None, evidence_kind=None,
                optimizer_method="slsqp", bootstrap_replicates=2000,
                earlier_folds=None)
            with self.assertRaises(ValueError) as cli_ctx:
                me.cli_command(options)
            self.assertIn(CONFLICT, str(cli_ctx.exception))
            self.assertFalse(meta_path.exists())
            # Malformed real package (missing manifests / malformed JSON).
            malformed = _scrub_fixture_markers(package)
            malformed.pop("splitManifest")
            with self.assertRaises(ev.EnsembleEvidenceError) as ctx:
                ev.validate_ensemble_package(malformed, min_draw_count=4)
            self.assertEqual(ctx.exception.code,
                             "missing_corrected_dataset_manifest")
            bad_json = tmp_path / "malformed.json"
            bad_json.write_text("{not json", encoding="utf-8")
            with self.assertRaises(ev.EnsembleEvidenceError) as ctx:
                ev.load_ensemble_package(bad_json)
            self.assertEqual(ctx.exception.code, "invalid_package")

    def test_correctly_rehashed_fixture_and_renamed_paths_still_rejected(self):
        package = build_real_contract_package()
        # Remove the declared package provenance marker, move an explicit
        # marker into a per-case outcome/provenance row, rehash the row and
        # manifest, and rename the file path.
        mutated = _scrub_fixture_markers(package)
        cm = mutated["caseManifest"]
        row = cm["cases"][0]
        row["outcome"]["provenance"] = {"contractFixtureOnly": True}
        _rehash_manifest_row_and_case_manifest(cm, row)
        for bundle in mutated["components"].values():
            for record in bundle["cases"]:
                if record["caseId"] == row["caseId"]:
                    record["outcome"]["provenance"] = {
                        "contractFixtureOnly": True}
        # Structural manifest hashes are internally consistent/rehashed.
        with tempfile.TemporaryDirectory(prefix="c02-renamed-") as tmp:
            path = Path(tmp) / "nested" / "renamed-real-looking-package.json"
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(json.dumps(mutated), encoding="utf-8")
            with self.assertRaises(ev.EnsembleEvidenceError) as ctx:
                ev.load_ensemble_package(
                    path, evidence_kind="real", min_draw_count=4)
            self.assertEqual(ctx.exception.code, CONFLICT)
            options = SimpleNamespace(
                action="ml", ml_action="ensemble-fit", input=path,
                output=Path(tmp) / "meta", scoring=None, ensemble_kind=None,
                fallback_policy=None, evidence_kind="real",
                optimizer_method="slsqp", bootstrap_replicates=2000,
                earlier_folds=None)
            with self.assertRaises(ValueError) as cli_ctx:
                me.cli_command(options)
            self.assertIn(CONFLICT, str(cli_ctx.exception))

    def test_structural_pipeline_metadata_and_exports_remain_non_real(self):
        package = build_real_contract_package()
        structural_view = ev.validate_ensemble_package(
            package, min_draw_count=4, validation_mode="contract_fixture")
        eval_cases = [
            case for case in structural_view["cohort"]["cases"]
            if case.get("fold") not in (1, 2, 3, 4)]
        with tempfile.TemporaryDirectory(prefix="c02-struct-") as tmp:
            meta_path = Path(tmp) / "metadata"
            result = me.run_package_pipeline(
                package, evidence_kind="real",
                validation_mode="contract_fixture",
                bootstrap_replicates=2000,
                created_utc="2026-12-22T00:00:00Z",
                metadata_output=meta_path)
            self.assertEqual(result["evidenceKind"], "contract_fixture")
            self.assertTrue(result["structuralValidationOnly"])
            self.assertTrue(result["syntheticOnly"])
            self.assertTrue(result["diagnosticOnly"])
            self.assertFalse(result["authoritativeEligible"])
            self.assertFalse(result["realEvidenceBound"])
            self.assertFalse(result["activationAllowed"])
            self.assertFalse(result["activation"]["activationAllowed"])
            self.assertTrue(result["activation"]["diagnosticMode"])
            prefit = result["preFitReport"]
            self.assertFalse(prefit["realEvidenceBound"])
            self.assertFalse(prefit["authoritativeEligible"])
            self.assertTrue(prefit["diagnosticFixturePath"])
            self.assertTrue(prefit["structuralValidationOnly"])
            weights = result["weights"]
            calibration = result["calibration"]
            self.assertTrue(weights["structuralValidationOnly"])
            self.assertFalse(weights["authoritative"])
            self.assertFalse(weights["fitManifest"]["authoritative"])
            self.assertTrue(weights["fitLedger"]["structuralValidationOnly"])
            self.assertFalse(weights["fitLedger"]["authoritative"])
            self.assertFalse(calibration["authoritative"])
            self.assertEqual(weights["evidenceKind"], "contract_fixture")
            self.assertEqual(calibration["evidenceKind"], "contract_fixture")
            # Emitted marker/provenance is preserved on derived artifacts.
            self.assertIn("contractFixtureOnly",
                          _marker_names(weights))
            self.assertIn("contractFixtureOnly",
                          _marker_names(calibration))
            self.assertTrue(weights["provenance"]["contractFixtureOnly"])
            self.assertTrue(calibration["provenance"]["contractFixtureOnly"])
            # Ledger/calibration validation in real mode rejects markers even
            # though structural pipeline artifacts are deterministic/valid.
            structural_ledger = copy.deepcopy(weights["fitLedger"])
            structural_ledger["sourceVersions"] = {
                "contractFixture": "c02-rehashed"}
            # Correctly rehash the mutated ledger: the marker is still
            # recognized and blocked in real mode even with valid digests.
            rehashed_ledger = mfl._finalize_ledger(structural_ledger)
            self.assertIn("contractFixture",
                          _marker_names(rehashed_ledger))
            non_real_validation = mfl.validate_fit_consumed_input_ledger(
                rehashed_ledger, expected_role="ensemble_weights")
            self.assertTrue(non_real_validation["valid"])
            self.assertFalse(non_real_validation["authoritativeEligible"])
            self.assertFalse(non_real_validation["realEvidenceBound"])
            with self.assertRaises(mfl.FitLedgerError) as ctx:
                mfl.validate_fit_consumed_input_ledger(
                    rehashed_ledger, expected_role="ensemble_weights",
                    require_authoritative=True)
            self.assertEqual(ctx.exception.code, CONFLICT)
            with self.assertRaises(mfl.FitLedgerError) as ctx:
                mfl.validate_fit_artifact_ledger(
                    calibration, role="threshold_grid",
                    require_authoritative=True)
            self.assertEqual(ctx.exception.code, CONFLICT)
            with self.assertRaises(ev.EnsembleEvidenceError) as ctx:
                ev.validate_ensemble_weight_artifact(
                    weights, eval_cases,
                    component_ids=weights["componentIds"],
                    scoring_version=weights["scoringVersion"],
                    scoring_weights=weights["scoringWeights"],
                    baseline_component_id=weights["baselineComponentId"],
                    require_authoritative=True)
            self.assertEqual(ctx.exception.code, CONFLICT)
            # Persisted metadata loads only as non-real/diagnostic fixture.
            loaded = me.load_ensemble_metadata(meta_path)
            payload = loaded["payload"]
            self.assertEqual(payload["evidenceKind"], "contract_fixture")
            self.assertTrue(payload["syntheticOnly"])
            self.assertTrue(payload["fixtureOnly"])
            self.assertTrue(payload["diagnosticOnly"])
            self.assertTrue(payload["structuralValidationOnly"])
            self.assertFalse(payload["authoritativeEligible"])
            self.assertFalse(payload["realEvidenceBound"])
            self.assertFalse(payload["activationAllowed"])
            self.assertFalse(payload["defaultModelUnchanged"] is False)

    def test_old_contradictory_persisted_metadata_is_rejected(self):
        # Simulate a legacy persisted metadata artifact that claims real
        # evidence/activation while carrying fixture markers.
        with tempfile.TemporaryDirectory(prefix="c02-old-meta-") as tmp:
            path = Path(tmp) / "old_contradictory_metadata"
            fit_manifest = replay.make_fit_manifest(
                fit_information_cutoff="2026-04-30",
                training_outcome_ids=["o1"],
                training_outcome_date_range={
                    "from": "2025-10-21", "to": "2026-04-30"},
                model_version="m", preprocessing_version="p",
                execution_timestamp="2026-04-30T00:00:00+00:00")
            payload = {
                "weightMetadataVersion": me.WEIGHT_METADATA_VERSION,
                "calibrationMetadataVersion":
                    me.CALIBRATION_METADATA_VERSION,
                "gatePolicyVersion": me.GATE_POLICY_VERSION,
                "gateCriteriaSha256": me.FROZEN_GATE_CRITERIA_SHA256,
                "gateCriteria": me.frozen_gate_criteria(),
                "correctedSplitManifestVersion":
                    mr.CORRECTED_SPLIT_MANIFEST_VERSION,
                "correctedPredeclarationVersion":
                    mr.CORRECTED_PREDECLARATION_VERSION,
                "createdUtc": "2026-12-22T00:00:00Z",
                "evidenceKind": "real",
                "activationStatus": "experimental_not_activated",
                "activationAllowed": True,
                "defaultModelUnchanged": True,
                "syntheticOnly": True,
                "contractFixtureOnly": True,
                "provenance": {"contractFixtureOnly": True},
                "weights": {"weights": {"baseline": 1.0}},
                "calibration": {
                    "calibrationMetadataVersion":
                        me.CALIBRATION_METADATA_VERSION,
                    "rawPredictiveDrawsRetained": False},
                "rawPredictiveDrawsRetained": False,
                "fitManifest": fit_manifest,
            }
            mr.save_artifact(
                path, me.to_json_safe(payload),
                candidate_id="part2-task8_distribution_ensemble",
                candidate_version=me.ENSEMBLE_VERSION,
                training_cutoff="2026-04-30",
                fit_manifest=fit_manifest,
                source_versions={"evidenceKind": "real"},
                scoring_version=mr.PRIMARY_SCORING_VERSION,
                arrays=None)
            with self.assertRaisesRegex(ValueError,
                                        "synthetic_real_evidence_conflict"):
                me.load_ensemble_metadata(path)
            with self.assertRaisesRegex(ValueError,
                                        "synthetic_real_evidence_conflict"):
                me.load_ensemble_metadata(
                    path, validation_mode="contract_fixture")
            # Saving new contradictory metadata fails closed too.
            with self.assertRaisesRegex(ValueError,
                                        "synthetic_real_evidence_conflict"):
                me.save_ensemble_metadata(
                    Path(tmp) / "must_not_save", payload,
                    scoring_version=mr.PRIMARY_SCORING_VERSION,
                    scoring_weights=mr.PRIMARY_WEIGHTS,
                    component_ids=["baseline"],
                    training_cutoff="2026-04-30",
                    evidence_kind="real",
                    created_utc="2026-12-22T00:00:00Z")

    def test_gate_fixture_metadata_cannot_activate_even_if_metrics_pass(self):
        # Small hand-crafted candidate where all gate arithmetic can pass:
        # diagnostic/fixture mode still reports activationAllowed=False.
        base_case = {
            "caseId": "c02-case-1", "outcomeId": "c02-outcome-1",
            "gameId": "g1", "playerId": "p1",
            "targetDate": "2026-10-07",
            "origin": "2026-10-06T12:00:00+00:00",
            "featureVersion": mf.FEATURE_VERSION,
            "originVersion": replay.ORIGIN_VERSION,
            "leagueId": mr.PRIMARY_LEAGUE["leagueId"],
            "scoringVersion": mr.PRIMARY_SCORING_VERSION,
            "scoringWeights": dict(mr.PRIMARY_WEIGHTS),
            "caseWeight": 1.0, "split": "development",
            "fold": None, "trainingCutoff": "2026-09-29",
            "actual": 20.0, "playedVerified": True,
            "officialZeroOverride": False, "playedEligible": True,
            "ineligibleReason": None, "outcomeLine": None,
            "weekBlock": "2026-W41",
            "strata": {"roleBucket": "starter",
                       "historyBucket": "history_3_9",
                       "leadBucket": "lead_0_48h"},
            "provenance": {"contractFixtureOnly": True},
            "components": {
                "baseline": {
                    "available": True, "status": "usable",
                    "explicitFallback": False, "outputKind": "score_only",
                    "scoreDraws": [19.0, 21.0], "boxFields": None,
                    "minutesDraws": None, "drawCount": 2,
                    "outputScoringVersion": mr.PRIMARY_SCORING_VERSION},
                "good": {
                    "available": True, "status": "usable",
                    "explicitFallback": False, "outputKind": "score_only",
                    "scoreDraws": [20.0, 20.0], "boxFields": None,
                    "minutesDraws": None, "drawCount": 2,
                    "outputScoringVersion": mr.PRIMARY_SCORING_VERSION},
            },
        }
        result = a10b.evaluate_candidate_a10b(
            [base_case], [copy.deepcopy(dict(
                base_case, caseId="c02-case-2", outcomeId="c02-outcome-2",
                split="confirmation", targetDate="2027-01-05",
                weekBlock="2027-W01"))],
            {"baseline": 0.0, "good": 1.0},
            component_ids=["baseline", "good"],
            baseline_component_id="baseline",
            evidence_kind="synthetic_fixture",
            best_single_fit_component="good",
            bootstrap_replicates=10, bootstrap_seed=20261220,
            diagnostic_options={"minima": {
                "development": (1, 1), "confirmation": (1, 1)}})
        self.assertFalse(result["activationAllowed"])
        self.assertTrue(result["diagnosticMode"])
        self.assertTrue(result["syntheticOnly"])
        self.assertFalse(result["authoritativeEligible"])
        self.assertFalse(result["realEvidenceBound"])
        # Real mode on the same explicitly marked fixture is rejected.
        with self.assertRaises(ValueError) as ctx:
            a10b.evaluate_candidate_a10b(
                [base_case], [base_case], {"baseline": 0.0, "good": 1.0},
                component_ids=["baseline", "good"],
                baseline_component_id="baseline", evidence_kind="real",
                best_single_fit_component="good",
                bootstrap_replicates=2000, bootstrap_seed=20261220)
        self.assertIn(CONFLICT, str(ctx.exception))


if __name__ == "__main__":
    unittest.main()
