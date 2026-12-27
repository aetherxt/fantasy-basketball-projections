"""C01 acceptance tests: complete core source provenance for consumed features.

All packages/cases here are synthetic structural contract fixtures (never real
evidence, fitted models or activation claims).  The tests cover the semantic
feature -> source requirement contract, independent validator recomputation,
canonical case feature-row digests/manifest binding, A10a/A10b rejection before
fit, normal corrected-feature CLI output and downstream consumers.
"""
from __future__ import annotations

import copy
import json
import math
import os
import subprocess
import sys
import tempfile
import unittest
from datetime import timedelta
from pathlib import Path

import numpy as np

from . import ml_ensemble as me
from . import ml_ensemble_evidence as ev
from . import ml_features as mf
from . import ml_forest_oof as fo
from . import ml_replay as mr
from . import replay_origin as replay
from .test_ml_ensemble_evidence import (
    build_real_contract_package,
    build_source_complete_contract_inputs,
)

ROOT = Path(__file__).resolve().parent.parent
EXPECTED_FEATURE_COLUMNS_SHA256 = (
    "f4c64fb0c4049f254058c0ae9035266ad4698026638968f4c6d232be87c7246d"
)
EXPECTED_FEATURE_COLUMNS = 283


def _aggregate(source, origin_iso, count, *, start=1, cutoff=None):
    base = replay.parse_timestamp(origin_iso)
    members = []
    for index in range(count):
        available = (base - timedelta(hours=start + index % 3)).isoformat()
        entry = {
            "source": source,
            "revisionId": f"{source}:member:{origin_iso}:{index}",
            "availableAt": available,
            "evidenceQuality": "recorded_observation",
        }
        members.append(mf._make_input_entry(
            source, entry["revisionId"], available,
            quality="recorded_observation", role=f"{source}_member"))
    digest = replay.canonical_sha256(
        sorted(item["revisionId"] for item in members))
    extra = {}
    if cutoff is not None:
        extra["closingModelArtifactCutoff"] = cutoff
    return mf._aggregate_input_entries(
        source, f"{source}:aggregate:{digest}", members,
        role=source, extra=extra)


def _full_observed_case(*, origin="2026-06-01T12:00:00+00:00",
                        target_day="2026-06-03", player_id="p-c01",
                        game_id="0022600001",
                        scoring_version=None):
    """Build a structurally complete observed-history case/provenance."""
    universe = mf.make_origin_universe_record()
    scoring_version = scoring_version or mr.PRIMARY_SCORING_VERSION
    features = [None] * len(mf.FEATURE_COLUMNS)

    def setv(name, value):
        features[mf.FEATURE_INDEX[name]] = float(value)

    # Core history (nonempty appearance slice, count 2).
    setv("history_played_count", 2.0)
    setv("history_played_count_log1p", math.log1p(2.0))
    setv("history_sparse_lt3", 1.0)
    setv("history_sparse_lt8", 1.0)
    setv("history_sparse_lt20", 1.0)
    setv("history_zero", 0.0)
    for window in mf.WINDOWS:
        setv(f"hist_games_l{window}", 2.0)
        setv(f"hist_minutes_total_l{window}", 48.0)
        setv(f"hist_minutes_mean_l{window}", 24.0)
        setv(f"hist_minutes_std_l{window}", 2.0)
        setv(f"hist_starts_l{window}", 1.0)
        setv(f"hist_starts_rate_l{window}", 0.5)
    setv("ew_minutes_mean", 24.0)
    setv("ew_games", 2.0)
    setv("history_last_played_days_gap", 2.0)
    setv("history_team_changed_count", 0.0)
    # Role/team spell/events.
    setv("current_team_games", 2.0)
    setv("current_team_starts", 1.0)
    setv("current_team_start_rate", 0.5)
    setv("current_team_minutes_mean", 24.0)
    setv("current_team_games_last3", 2.0)
    setv("current_team_games_last8", 2.0)
    setv("current_team_start_rate_last8", 0.5)
    setv("prior_team_games", 0.0)
    setv("has_prior_team_history", 0.0)
    setv("team_spell_games", 2.0)
    setv("team_spell_days", 10.0)
    setv("team_changed_recent", 0.0)
    setv("team_change_count", 0.0)
    setv("recent_starts_rate_l3", 0.5)
    setv("recent_starts_rate_l8", 0.5)
    setv("recent_starts_rate_l20", 0.5)
    setv("recent_start_known_games", 2.0)
    setv("hmm_state_reduced", 0.1)
    setv("hmm_state_typical", 0.8)
    setv("hmm_state_expanded", 0.1)
    setv("hmm_expected_minutes", 28.0)
    setv("hmm_start_probability", 0.9)
    setv("hmm_predictive_p10", 20.0)
    setv("hmm_predictive_p50", 28.0)
    setv("hmm_predictive_p90", 36.0)
    setv("hmm_evidence_games", 2.0)
    setv("role_events_known_count", 1.0)
    setv("role_event_starter_active", 1.0)
    setv("role_event_bench_active", 0.0)
    setv("role_event_trade_known_recent", 0.0)
    setv("role_event_manual_known", 1.0)
    # Game state / schedule / identity / injury report.
    setv("forecast_lead_hours", 24.0)
    setv("target_scheduled_tipoff_known", 1.0)
    setv("rest_days_gap", 2.0)
    setv("back_to_back", 0.0)
    setv("home_away", 1.0)
    setv("home_away_known", 1.0)
    setv("target_team_known", 1.0)
    setv("target_opponent_known", 1.0)
    setv("origin_schedule_matchup_confirmed", 1.0)
    setv("origin_team_membership_verified", 1.0)
    setv("status_reported", 1.0)
    setv("known_status_out", 0.0)
    setv("known_status_doubtful", 0.0)
    setv("known_status_questionable", 1.0)
    setv("known_status_other", 0.0)
    setv("status_override", 0.0)
    # Team-game context.
    setv("team_pace", 98.0)
    setv("team_off_rating", 112.0)
    setv("team_def_rating", 108.0)
    setv("opponent_pace", 100.0)
    setv("opponent_off_rating", 110.0)
    setv("opponent_def_rating", 109.0)
    setv("context_estimated_pace", 99.0)
    setv("context_opponent_defensive_rating", 109.0)
    setv("context_attempts_factor", 1.0)
    setv("context_sample_games_team", 4.0)
    setv("context_sample_games_opponent", 4.0)
    setv("context_available", 1.0)
    # Quarter/closing evidence.
    setv("quarter_games_available", 2.0)
    setv("quarter_q4_minutes_mean", 8.0)
    setv("quarter_q4_minutes_share_mean", 0.3)
    setv("quarter_q4_fga_per_min", 0.4)
    setv("quarter_q4_counts_per_min", 0.6)
    setv("quarter_ot_minutes_mean", 0.5)
    setv("quarter_ot_game_rate", 0.5)
    setv("quarter_available", 1.0)
    setv("closing_games_available", 2.0)
    setv("closing_minutes_mean", 5.0)
    setv("closing_usage_rate", 0.25)
    setv("closing_available", 1.0)
    # Advanced/opportunity observed values.
    setv("adv_minutesPerGame", 30.0)
    setv("adv_pace", 99.0)
    setv("opp_live_ball_turnovers_committed_per100", 12.0)
    setv("opp_near_rim_fga_per100", 18.0)
    setv("advanced_available", 1.0)
    setv("opportunity_available", 1.0)
    missingness = [1 if value is None else 0 for value in features]
    flags = {
        "core_history_any_missing": any(v is None for v in features[:180]),
        "role_context_any_missing": False,
        "game_state_any_missing": False,
        "matchup_quarter_any_missing": False,
        "advanced_opportunity_any_missing": False,
        "zero_history": False,
        "sparse_history_lt3": True,
        "sparse_history_lt8": True,
        "sparse_history_lt20": True,
        "hmm_missing": False,
        "context_missing": False,
        "quarter_missing": False,
        "closing_missing": False,
        "advanced_missing": False,
        "opportunity_missing": False,
        "status_unknown": False,
        "home_away_missing": False,
        "scheduled_tipoff_missing": False,
        "rest_gap_missing": False,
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
    origin_dt = replay.parse_timestamp(origin)

    def ts(hours):
        return (origin_dt - timedelta(hours=hours)).isoformat()

    entries = [
        _aggregate("appearances", origin, 2, start=1),
        _aggregate("teamGames", origin, 4, start=1),
        _aggregate("roleEvents", origin, 1, start=1),
        _aggregate("quarterEvidence", origin, 2, start=1),
        _aggregate("closingEvidence", origin, 2, start=1,
                   cutoff=ts(10)),
        {"source": "hmm", "revisionId": f"hmm:{origin}",
         "availableAt": ts(2), "evidenceQuality": "recorded_observation",
         "fitInformationCutoff": ts(3), "fitCutoff": ts(2)},
        {"source": "identityRoster", "revisionId": f"identity:{origin}",
         "availableAt": ts(2), "evidenceQuality": "recorded_observation",
         "strictPointInTime": True},
        {"source": "schedule", "revisionId": f"schedule:{origin}",
         "availableAt": ts(2), "evidenceQuality": "verified_source_artifact",
         "strictPointInTime": True},
        {"source": "scoring",
         "revisionId": f"scoring:{origin}:{scoring_version}",
         "availableAt": ts(1), "evidenceQuality": "recorded_observation",
         "strictPointInTime": True, "scoringVersion": scoring_version},
        {"source": "injuries", "revisionId": f"injuries:{origin}",
         "availableAt": ts(1), "evidenceQuality": "verified_publication",
         "reportedStatus": "Questionable"},
        {"source": "advancedStats", "revisionId": f"advanced:{origin}",
         "availableAt": ts(1), "evidenceQuality": "recorded_observation"},
        {"source": "opportunityFeatures",
         "revisionId": f"opportunity:{origin}", "availableAt": ts(1),
         "evidenceQuality": "recorded_observation"},
    ]
    team = "1610612738"
    opponent = "1610612747"
    coverage = {
        **mf.make_origin_universe_coverage(
            universe, team=team, opponent=opponent),
        "missingnessFlags": copy.deepcopy(flags),
        "status": "usable", "usableForPlayedModeling": True,
        "statusOverride": False,
    }
    provenance = mf.make_case_input_provenance(
        entries, origin=origin, player_id=player_id, game_id=game_id,
        target_date=target_day, features=features, missingness=missingness,
        missingness_flags=flags, case_universe=universe, coverage=coverage,
        scoring_version=scoring_version)
    case = {
        "recordType": "preGameCase",
        "caseId": replay.case_id(origin, target_day, player_id, game_id),
        "outcomeId": mf.outcome_id(target_day, game_id, player_id),
        "origin": origin, "informationCutoff": origin,
        "targetDate": target_day, "gameId": game_id, "playerId": player_id,
        "team": team, "opponent": opponent,
        "league": mr.PRIMARY_LEAGUE["leagueId"],
        "leagueId": mr.PRIMARY_LEAGUE["leagueId"],
        "season": mf.season_for_date(target_day),
        "scoringVersion": scoring_version,
        "featureVersion": mf.FEATURE_VERSION,
        "featureContractVersion": mf.FEATURE_CONTRACT_VERSION,
        "featureColumns": list(mf.FEATURE_COLUMNS),
        "featureColumnsSha256": mf.feature_columns_sha256(),
        "featureVectorLength": len(mf.FEATURE_COLUMNS),
        "features": features, "missingness": missingness,
        "missingnessFlags": flags,
        "caseUniverse": universe, "coverage": coverage,
        "inputProvenance": provenance,
        "sourceObservations": mf.canonical_source_observations(provenance),
        "split": "development",
    }
    return case


def _validate(case, **kwargs):
    prov = case["inputProvenance"]
    return mf.validate_case_input_provenance(
        prov, origin=case["origin"],
        expected_identity={
            "playerId": case["playerId"], "gameId": case["gameId"],
            "targetDate": case["targetDate"]},
        require_identity=True, case=case, **kwargs)


def _rebuild_prov_after_entry_removal(prov, sources, *, recompute_digest=True):
    """Adversarially rebuild supplied lists/digests after removing entries."""
    result = copy.deepcopy(prov)
    result["inputs"] = [
        entry for entry in result["inputs"]
        if str(entry.get("source")) not in sources]
    for source in sources:
        result["sources"].pop(source, None)
        result["requiredSourceMap"].pop(source, None)
    result["requiredInputSources"] = sorted(
        str(entry.get("source")) for entry in result["inputs"])
    result["featureSourceDerivations"] = {}
    result["featureSourceDerivationSha256"] = replay.canonical_sha256({})
    result.pop("sourceCompletenessDigest", None)
    if recompute_digest:
        available = [entry for entry in result["inputs"]
                     if entry.get("availableAt") not in (None, "")]
        if available:
            max_entry = max(available, key=lambda item: replay.parse_timestamp(
                item["availableAt"]))
            result["maxInputAvailability"] = max_entry["availableAt"]
            result["maxInputAvailabilitySource"] = max_entry["source"]
            result["maxInputAvailabilityEvidenceQuality"] = max_entry.get(
                "evidenceQuality")
        result["missingTimestampSources"] = [
            entry["source"] for entry in result["inputs"]
            if entry.get("availableAt") in (None, "")]
        result["nonAuthoritativeSources"] = [
            entry["source"] for entry in result["inputs"]
            if not entry.get("authoritative")]
        result["revisionDigest"] = replay.canonical_sha256([
            (entry.get("source"), entry.get("revisionId"),
             entry.get("availableAt"), entry.get("evidenceQuality"))
            for entry in result["inputs"]])
    return result


class FeatureSourceRequirementContractTests(unittest.TestCase):
    def test_mapping_covers_all_283_active_columns_and_is_versioned(self):
        self.assertEqual(mf.FEATURE_VERSION, "pit-ml-features-2")
        self.assertEqual(len(mf.FEATURE_COLUMNS), EXPECTED_FEATURE_COLUMNS)
        self.assertEqual(
            mf.feature_columns_sha256(), EXPECTED_FEATURE_COLUMNS_SHA256)
        self.assertEqual(mf.INPUT_PROVENANCE_VERSION,
                         "pit-ml-input-provenance-2")
        self.assertEqual(mf.SOURCE_REQUIREMENT_CONTRACT_VERSION,
                         "pit-ml-source-requirements-1")
        self.assertEqual(mf.CASE_FEATURE_ROW_VERSION,
                         "pit-ml-case-feature-row-1")
        requirements = mf.FEATURE_SOURCE_REQUIREMENTS
        self.assertEqual(set(requirements), set(mf.FEATURE_COLUMNS))
        self.assertEqual(len(requirements), EXPECTED_FEATURE_COLUMNS)
        mapped = set()
        for column, spec in requirements.items():
            self.assertEqual(spec["column"], column)
            self.assertTrue(spec["requiredSources"] or spec["possiblePaths"])
            self.assertGreaterEqual(len(spec["possiblePaths"]), 1)
            for path in spec["possiblePaths"]:
                self.assertIn("path", path)
                self.assertIn("requiredSources", path)
                for source in path["requiredSources"]:
                    self.assertIsInstance(source, str)
                    self.assertTrue(source)
            mapped.add(spec["family"])
        self.assertEqual(mapped, set(mf.FEATURE_SOURCE_FAMILIES))
        self.assertEqual(
            set().union(*[set(cols) for cols in mf.FEATURE_SOURCE_FAMILIES.values()]),
            set(mf.FEATURE_COLUMNS))
        contract = mf.source_requirement_contract()
        self.assertEqual(contract["featureCount"], EXPECTED_FEATURE_COLUMNS)
        self.assertEqual(contract["requirementsSha256"],
                         replay.canonical_sha256({
                             key: value for key, value in contract.items()
                             if key != "requirementsSha256"}))
        descriptor = mf.feature_contract_descriptor()
        self.assertEqual(
            descriptor["sourceRequirementContractVersion"],
            mf.SOURCE_REQUIREMENT_CONTRACT_VERSION)
        self.assertEqual(descriptor["caseFeatureRowVersion"],
                         mf.CASE_FEATURE_ROW_VERSION)
        self.assertEqual(descriptor["inputProvenanceVersion"],
                         mf.INPUT_PROVENANCE_VERSION)

    def test_requirement_families_cover_required_semantic_obligations(self):
        expected_families = {
            "appearances_history", "team_identity_history",
            "team_change_detection", "role_events", "hmm_role_model",
            "schedule_game_state", "origin_identity",
            "appearances_rest_calendar", "injury_report",
            "team_game_context", "quarter_evidence", "closing_evidence",
            "advanced_stats", "opportunity_features",
        }
        self.assertEqual(set(mf.FEATURE_SOURCE_FAMILIES), expected_families)
        for family in expected_families:
            self.assertTrue(mf.FEATURE_SOURCE_FAMILIES.get(family))
        self.assertIn("league_scoring", mf.CORE_SOURCE_FAMILIES)


class CoreSourceCompletenessValidationTests(unittest.TestCase):
    def test_audit_reproduction_scoring_only_is_rejected_with_blockers(self):
        package = build_real_contract_package()
        case0 = package["caseManifest"]["cases"][0]
        origin = case0["origin"]
        player = case0["playerId"]
        game = case0["gameId"]
        day = case0["targetDate"]
        scoring_entry = next(
            entry for entry in case0["inputProvenance"]["inputs"]
            if entry["source"] == "scoring")
        scoring_entry = {
            key: scoring_entry[key] for key in (
                "source", "revisionId", "availableAt", "evidenceQuality")
        }
        prov = mf.make_case_input_provenance(
            [scoring_entry], origin=origin, player_id=player, game_id=game,
            target_date=day)
        features = [0.0] * len(mf.FEATURE_COLUMNS)
        features[mf.FEATURE_INDEX["history_played_count"]] = 20.0
        features[mf.FEATURE_INDEX["hist_games_l8"]] = 8.0
        features[mf.FEATURE_INDEX["context_sample_games_opponent"]] = 20.0
        case = {"features": features, "origin": origin, "playerId": player,
                "gameId": game, "targetDate": day}
        result = mf.validate_case_input_provenance(
            prov, origin=origin, require_authoritative=True,
            require_identity=True,
            expected_identity={
                "playerId": player, "gameId": game, "targetDate": day},
            case=case)
        self.assertFalse(result["authoritativeEligible"])
        self.assertFalse(result["authoritative"])
        self.assertFalse(result["eligible"])
        self.assertIn("missing_required_input_source",
                      result["rejectionReasons"])
        self.assertIn("required_input_sources_incomplete",
                      result["rejectionReasons"])
        self.assertIn("appearances", result["missingRequiredSources"])
        self.assertIn("teamGames", result["missingRequiredSources"])
        self.assertIn("appearances", result["requiredInputSources"])
        self.assertIn("teamGames", result["requiredInputSources"])
        self.assertNotEqual(result["requiredInputSources"], ["scoring"])
        # Explicit blockers mention both missing appearance/team families.
        messages = " ".join(item.get("message", "")
                            for item in result["issues"])
        self.assertIn("appearances", messages)
        self.assertIn("teamGames", messages)
        paths = result["selectedPathsByFamily"]
        self.assertEqual(paths.get("appearances_history"),
                         "observed_appearance_revision_slice")
        self.assertEqual(paths.get("team_game_context"),
                         "observed_team_game_context")

    def test_complete_observed_case_is_authoritative_with_separate_maps(self):
        case = _full_observed_case()
        result = _validate(case, require_authoritative=True,
                           allow_diagnostic=False)
        self.assertEqual(result["status"], "authoritative_eligible", result["issues"])
        self.assertTrue(result["authoritativeEligible"])
        self.assertEqual(result["sourceCompletenessStatus"], "evaluated")
        self.assertEqual(result["rejectionReasons"], [])
        self.assertNotEqual(result["requiredSourceMap"], {})
        self.assertNotEqual(result["usedSourceMap"], {})
        # Hashes are canonical over separate required/used/unavailable maps.
        self.assertEqual(
            result["requiredSourceMapSha256"],
            replay.canonical_sha256(result["requiredSourceMap"]))
        self.assertEqual(
            result["usedSourceMapSha256"],
            replay.canonical_sha256(result["usedSourceMap"]))
        self.assertEqual(
            result["unavailableSourceMapSha256"],
            replay.canonical_sha256(result["unavailableSourceMap"]))
        self.assertEqual(
            result["sourceCompletenessDigest"],
            case["inputProvenance"]["sourceCompletenessDigest"])
        derivations = result["featureSourceDerivations"]
        self.assertEqual(
            derivations["derivationVersion"], mf.SOURCE_DERIVATION_VERSION)
        self.assertEqual(
            derivations["selectedPathsByFamily"],
            result["selectedPathsByFamily"])
        self.assertIn("sourceCompletenessDigest", result["canonical"])
        self.assertEqual(
            result["featureRowDigest"],
            mf.canonical_case_feature_row_digest(case))

    def test_removing_each_consumed_core_source_still_rejects_after_rehash(self):
        base = _full_observed_case()
        base_result = _validate(base, require_authoritative=True,
                                allow_diagnostic=False)
        self.assertTrue(base_result["authoritativeEligible"], base_result["issues"])
        required_sources = {
            "appearances", "schedule", "scoring", "identityRoster",
            "teamGames", "roleEvents", "quarterEvidence",
            "closingEvidence", "hmm", "injuries", "advancedStats",
            "opportunityFeatures",
        }
        for source in sorted(required_sources):
            with self.subTest(source=source):
                mutated = copy.deepcopy(base)
                mutated["inputProvenance"] = _rebuild_prov_after_entry_removal(
                    base["inputProvenance"], {source})
                result = _validate(mutated, require_authoritative=True,
                                   allow_diagnostic=False)
                self.assertFalse(result["authoritativeEligible"])
                self.assertFalse(result["authoritative"])
                self.assertIn("missing_required_input_source",
                              result["rejectionReasons"])
                self.assertIn(source, result["missingRequiredSources"])
                self.assertTrue(
                    any(item.get("code") == "missing_required_input_source"
                        and item.get("source") == source
                        for item in result["issues"]),
                    result["issues"])

    def test_removed_appearance_member_same_count_different_digest_rejected(self):
        base = _full_observed_case()
        prov = copy.deepcopy(base["inputProvenance"])
        appearances = next(entry for entry in prov["inputs"]
                           if entry["source"] == "appearances")
        original_count = appearances["componentCount"]
        original_components = len(appearances["components"])
        self.assertEqual(original_count, original_components)
        # Remove one member while leaving the claimed count/revision identity
        # unchanged (same reported count, different member digest).
        appearances["components"] = appearances["components"][:-1]
        case = copy.deepcopy(base)
        case["inputProvenance"] = prov
        result = _validate(case, require_authoritative=True,
                           allow_diagnostic=False)
        self.assertFalse(result["authoritativeEligible"])
        self.assertIn(
            "aggregate_component_metadata_mismatch",
            result["rejectionReasons"])
        self.assertIn("source_member_digest_mismatch",
                      result["rejectionReasons"])
        # Also changing the member digest claim only is rejected explicitly.
        prov2 = copy.deepcopy(base["inputProvenance"])
        appearances2 = next(entry for entry in prov2["inputs"]
                            if entry["source"] == "appearances")
        appearances2["componentRevisionIdsSha256"] = "0" * 64
        case2 = copy.deepcopy(base)
        case2["inputProvenance"] = prov2
        result2 = _validate(case2, require_authoritative=True,
                            allow_diagnostic=False)
        self.assertFalse(result2["authoritativeEligible"])
        self.assertTrue(
            {"source_member_digest_mismatch",
             "aggregate_component_metadata_mismatch"}
            & set(result2["rejectionReasons"]), result2["rejectionReasons"])

    def test_stale_revision_identity_tamper_and_member_count_rejection(self):
        base = _full_observed_case()
        # Stale/short count: history says 5 but only 2 members recorded.
        case = copy.deepcopy(base)
        case["features"][mf.FEATURE_INDEX["history_played_count"]] = 5.0
        result = _validate(case, require_authoritative=True,
                           allow_diagnostic=False)
        self.assertFalse(result["authoritativeEligible"])
        self.assertIn("source_count_mismatch", result["rejectionReasons"])
        # Tampered member revision without recalculating aggregate metadata.
        prov = copy.deepcopy(base["inputProvenance"])
        appearances = next(entry for entry in prov["inputs"]
                           if entry["source"] == "appearances")
        appearances["components"][0]["revisionId"] = "tampered-member-rev"
        tampered = copy.deepcopy(base)
        tampered["inputProvenance"] = prov
        result2 = _validate(tampered, require_authoritative=True,
                            allow_diagnostic=False)
        self.assertFalse(result2["authoritativeEligible"])
        self.assertTrue(
            {"source_member_digest_mismatch",
             "aggregate_component_metadata_mismatch"}
            & set(result2["rejectionReasons"]))
        # Stale provenance digest with unchanged entries is rejected.
        digest_case = copy.deepcopy(base)
        digest_case["inputProvenance"]["revisionDigest"] = "f" * 64
        result3 = _validate(digest_case, require_authoritative=True,
                            allow_diagnostic=False)
        self.assertFalse(result3["authoritativeEligible"])
        self.assertIn("revision_digest_mismatch",
                      result3["rejectionReasons"])
        # Revision identity prefix mismatch (aggregate hash formula).
        prov4 = copy.deepcopy(base["inputProvenance"])
        app4 = next(entry for entry in prov4["inputs"]
                    if entry["source"] == "appearances")
        app4["revisionId"] = "appearances:aggregate:" + "0" * 64
        case4 = copy.deepcopy(base)
        case4["inputProvenance"] = prov4
        result4 = _validate(case4, require_authoritative=True,
                            allow_diagnostic=False)
        self.assertFalse(result4["authoritativeEligible"])
        self.assertIn("source_member_digest_mismatch",
                      result4["rejectionReasons"])

    def test_zero_history_rookie_and_explicit_empty_proof_paths(self):
        universe = mf.make_origin_universe_record()
        features, missingness, flags, prov = (
            build_source_complete_contract_inputs(
                origin="2026-06-01T12:00:00+00:00",
                target_day="2026-06-03", player_id="rookie-1",
                game_id="0022600002", scoring_version=mr.PRIMARY_SCORING_VERSION,
                universe=universe))
        coverage = {
            **mf.make_origin_universe_coverage(
                universe, team="fixture-team-home",
                opponent="fixture-team-away"),
            "missingnessFlags": copy.deepcopy(flags),
        }
        case = {
            "caseId": replay.case_id("2026-06-01T12:00:00+00:00",
                                     "2026-06-03", "rookie-1", "0022600002"),
            "outcomeId": mf.outcome_id("2026-06-03", "0022600002", "rookie-1"),
            "origin": "2026-06-01T12:00:00+00:00",
            "targetDate": "2026-06-03", "gameId": "0022600002",
            "playerId": "rookie-1", "team": "fixture-team-home",
            "opponent": "fixture-team-away",
            "scoringVersion": mr.PRIMARY_SCORING_VERSION,
            "features": features, "missingness": missingness,
            "missingnessFlags": flags, "caseUniverse": universe,
            "coverage": coverage, "inputProvenance": prov,
        }
        result = _validate(case, require_authoritative=True,
                           allow_diagnostic=False)
        self.assertTrue(result["authoritativeEligible"], result["issues"])
        self.assertEqual(
            result["selectedPathsByFamily"]["appearances_history"],
            "verified_empty_history_proof")
        self.assertEqual(result["missingRequiredSources"], [])
        self.assertEqual(
            prov["sources"]["appearances"]["status"],
            "empty_no_history_rows")
        self.assertTrue(prov["sources"]["appearances"]["emptyHistoryProof"])
        # Without explicit empty proof the same zero-history feature row is
        # incomplete (no fabricated observations demanded, but proof required).
        prov_no_proof = copy.deepcopy(prov)
        prov_no_proof["sources"].pop("appearances")
        prov_no_proof["requiredInputSources"] = [
            source for source in prov_no_proof["requiredInputSources"]
            if source != "appearances"]
        prov_no_proof["requiredSourceMap"].pop("appearances", None)
        case_no_proof = copy.deepcopy(case)
        case_no_proof["inputProvenance"] = prov_no_proof
        result_no_proof = _validate(case_no_proof, require_authoritative=True,
                                    allow_diagnostic=False)
        self.assertFalse(result_no_proof["authoritativeEligible"])
        self.assertIn("appearances", result_no_proof["missingRequiredSources"])
        # A recorded zero-eligible DNP-only appearance slice also satisfies the
        # explicit empty history path without requiring fabricated stats.
        prov_dnp = copy.deepcopy(prov)
        zero_member = mf._make_input_entry(
            "appearances", "appearances:dnp-member:1",
            "2026-05-31T12:00:00+00:00",
            quality="recorded_observation", role="player_history")
        prov_dnp["inputs"] = [entry for entry in prov_dnp["inputs"]
                              if entry["source"] != "appearances"]
        prov_dnp["inputs"].append(mf._aggregate_input_entries(
            "appearances",
            "appearances:aggregate:" + replay.canonical_sha256(
                [zero_member["revisionId"]]),
            [zero_member], role="player_history",
            extra={"eligibleRowCount": 0}))
        prov_dnp["sources"]["appearances"] = {
            "status": "used", "rowCount": 1, "eligibleRowCount": 0,
            "revisionId": prov_dnp["inputs"][-1]["revisionId"],
            "componentCount": 1,
            "componentRevisionIdsSha256": replay.canonical_sha256(
                [zero_member["revisionId"]]),
        }
        case_dnp = copy.deepcopy(case)
        case_dnp["inputProvenance"] = prov_dnp
        # Rebuild supplied aggregate fields so only source semantics decide.
        case_dnp["inputProvenance"]["requiredInputSources"] = sorted(
            {entry["source"] for entry in prov_dnp["inputs"]})
        entries = prov_dnp["inputs"]
        case_dnp["inputProvenance"]["revisionDigest"] = replay.canonical_sha256(
            [(entry.get("source"), entry.get("revisionId"),
              entry.get("availableAt"), entry.get("evidenceQuality"))
             for entry in entries])
        case_dnp["inputProvenance"]["maxInputAvailability"] = max(
            (entry["availableAt"] for entry in entries
             if entry.get("availableAt")), key=replay.parse_timestamp)
        remaining_max = max(
            (entry for entry in entries if entry.get("availableAt")),
            key=lambda item: replay.parse_timestamp(item["availableAt"]))
        case_dnp["inputProvenance"]["maxInputAvailabilitySource"] = (
            remaining_max["source"])
        case_dnp["inputProvenance"]["maxInputAvailabilityEvidenceQuality"] = (
            remaining_max.get("evidenceQuality"))
        case_dnp["inputProvenance"].pop("featureSourceDerivations", None)
        case_dnp["inputProvenance"].pop("sourceCompletenessDigest", None)
        result_dnp = _validate(case_dnp, require_authoritative=True,
                               allow_diagnostic=False)
        self.assertTrue(result_dnp["authoritativeEligible"],
                        result_dnp["issues"])
        self.assertEqual(
            result_dnp["selectedPathsByFamily"]["appearances_history"],
            "verified_empty_history_proof")

    def test_optional_missing_observed_flags_and_nullable_fallback(self):
        base = _full_observed_case()
        # Remove optional advanced/opportunity entries and set nullable fallback.
        features = copy.deepcopy(base["features"])
        features[mf.FEATURE_INDEX["advanced_available"]] = 0.0
        features[mf.FEATURE_INDEX["opportunity_available"]] = 0.0
        for name in mf.FEATURE_SOURCE_FAMILIES["advanced_stats"]:
            if name != "advanced_available":
                features[mf.FEATURE_INDEX[name]] = None
        for name in mf.FEATURE_SOURCE_FAMILIES["opportunity_features"]:
            if name != "opportunity_available":
                features[mf.FEATURE_INDEX[name]] = None
        flags = copy.deepcopy(base["missingnessFlags"])
        flags["advanced_missing"] = True
        flags["opportunity_missing"] = True
        prov = copy.deepcopy(base["inputProvenance"])
        prov["inputs"] = [entry for entry in prov["inputs"]
                          if entry["source"] not in mf.OPTIONAL_INPUT_SOURCES]
        prov["sources"].pop("advancedStats", None)
        prov["sources"].pop("opportunityFeatures", None)
        prov["sources"]["advancedStats"] = {
            "status": "disabled_not_requested", "explicitFallback": True}
        prov["sources"]["opportunityFeatures"] = {
            "status": "disabled_not_requested", "explicitFallback": True}
        # Rebuild canonical provenance fields/maps/digest for the fallback row.
        from . import test_ml_ensemble_evidence as _t
        prov = mf.make_case_input_provenance(
            [entry for entry in prov["inputs"]],
            origin=base["origin"], player_id=base["playerId"],
            game_id=base["gameId"], target_date=base["targetDate"],
            sources=prov["sources"], features=features,
            missingness=[1 if value is None else 0 for value in features],
            missingness_flags=flags, case_universe=base["caseUniverse"],
            coverage={**base["coverage"], "missingnessFlags": flags},
            scoring_version=base["scoringVersion"])
        case = {**base, "features": features,
                "missingness": [1 if value is None else 0
                                for value in features],
                "missingnessFlags": flags,
                "coverage": {**base["coverage"],
                             "missingnessFlags": flags},
                "inputProvenance": prov}
        result = _validate(case, require_authoritative=True,
                           allow_diagnostic=False)
        self.assertTrue(result["authoritativeEligible"], result["issues"])
        self.assertEqual(
            result["selectedPathsByFamily"]["advanced_stats"],
            "explicit_nullable_advanced_fallback")
        self.assertEqual(
            result["selectedPathsByFamily"]["opportunity_features"],
            "explicit_nullable_opportunity_fallback")
        # Observed optional value without source is silently observed/incomplete.
        observed = copy.deepcopy(case)
        observed["features"][mf.FEATURE_INDEX["adv_minutesPerGame"]] = 30.0
        observed["missingness"][mf.FEATURE_INDEX["adv_minutesPerGame"]] = 0
        observed_result = _validate(observed, require_authoritative=True,
                                    allow_diagnostic=False)
        self.assertFalse(observed_result["authoritativeEligible"])
        self.assertIn("advancedStats",
                      observed_result["missingRequiredSources"])
        self.assertIn("optional_input_silently_observed",
                      observed_result["rejectionReasons"])
        # Flag claims observed while feature/fallback disagrees is rejected.
        flag_conflict = copy.deepcopy(case)
        flag_conflict["missingnessFlags"]["advanced_missing"] = False
        conflict_result = _validate(flag_conflict, require_authoritative=True,
                                    allow_diagnostic=False)
        self.assertFalse(conflict_result["authoritativeEligible"])
        self.assertIn("optional_input_silently_observed",
                      conflict_result["rejectionReasons"])

    def test_multiple_origins_and_alternative_scoring_bind_distinct_rows(self):
        primary = _full_observed_case()
        alt = _full_observed_case(
            scoring_version=mr.ALTERNATE_SCORING_VERSION)
        self.assertTrue(_validate(primary, require_authoritative=True,
                                  allow_diagnostic=False)["authoritativeEligible"])
        alt_result = _validate(alt, require_authoritative=True,
                               allow_diagnostic=False)
        self.assertTrue(alt_result["authoritativeEligible"], alt_result["issues"])
        self.assertEqual(alt_result["requiredSourceMap"]["scoring"][
            "source"], "scoring")
        scoring_entry = next(
            entry for entry in alt["inputProvenance"]["inputs"]
            if entry["source"] == "scoring")
        self.assertEqual(scoring_entry["scoringVersion"],
                         mr.ALTERNATE_SCORING_VERSION)
        self.assertEqual(alt["scoringVersion"], mr.ALTERNATE_SCORING_VERSION)
        # A second origin produces a distinct feature-row digest while the
        # feature semantics/source requirements remain complete.
        other_origin = _full_observed_case(
            origin="2026-06-02T12:00:00+00:00",
            target_day="2026-06-04", player_id="p-c01",
            game_id="0022600002")
        self.assertTrue(_validate(
            other_origin, require_authoritative=True,
            allow_diagnostic=False)["authoritativeEligible"])
        self.assertNotEqual(
            mf.canonical_case_feature_row_digest(primary),
            mf.canonical_case_feature_row_digest(other_origin))
        # Scoring revision identity must agree with the case scoring version.
        mismatch = copy.deepcopy(primary)
        scoring = next(entry for entry in mismatch["inputProvenance"]["inputs"]
                       if entry["source"] == "scoring")
        scoring["scoringVersion"] = mr.ALTERNATE_SCORING_VERSION
        mismatch_result = _validate(mismatch, require_authoritative=True,
                                    allow_diagnostic=False)
        self.assertFalse(mismatch_result["authoritativeEligible"])
        self.assertIn("scoring_revision_mismatch",
                      mismatch_result["rejectionReasons"])

    def test_malformed_truncated_swapped_vector_and_missingness_rejected(self):
        base = _full_observed_case()
        # Truncated 282-column vector.
        truncated = copy.deepcopy(base)
        truncated["features"] = truncated["features"][:-1]
        truncated["missingness"] = truncated["missingness"][:-1]
        result = _validate(truncated, require_authoritative=True,
                           allow_diagnostic=False)
        self.assertFalse(result["authoritativeEligible"])
        self.assertIn("malformed_feature_vector_length",
                      result["rejectionReasons"])
        # Swapped column order claim.
        swapped = copy.deepcopy(base)
        swapped["featureColumns"] = list(reversed(mf.FEATURE_COLUMNS))
        result2 = _validate(swapped, require_authoritative=True,
                            allow_diagnostic=False)
        self.assertFalse(result2["authoritativeEligible"])
        self.assertIn("feature_column_order_mismatch",
                      result2["rejectionReasons"])
        # Missingness vector disagrees with null vs numeric values.
        mismatch = copy.deepcopy(base)
        mismatch["missingness"][0] = 1
        result3 = _validate(mismatch, require_authoritative=True,
                            allow_diagnostic=False)
        self.assertFalse(result3["authoritativeEligible"])
        self.assertIn("feature_missingness_vector_mismatch",
                      result3["rejectionReasons"])
        # Identity mismatch remains explicit alongside source checks.
        wrong_identity = copy.deepcopy(base)
        wrong_identity["playerId"] = "other-player"
        result4 = mf.validate_case_input_provenance(
            wrong_identity["inputProvenance"],
            origin=wrong_identity["origin"],
            expected_identity={
                "playerId": "other-player", "gameId": wrong_identity["gameId"],
                "targetDate": wrong_identity["targetDate"]},
            require_identity=True, case=wrong_identity)
        self.assertFalse(result4["authoritativeEligible"])
        self.assertIn("input_identity_mismatch", result4["rejectionReasons"])


class CaseFeatureRowManifestAndA10aBindingTests(unittest.TestCase):
    def test_feature_row_digest_preserves_null_versus_zero_and_identity(self):
        case = _full_observed_case()
        record = mf.case_feature_row_record(case)
        self.assertEqual(record["version"], mf.CASE_FEATURE_ROW_VERSION)
        self.assertEqual(len(record["features"]), len(mf.FEATURE_COLUMNS))
        self.assertEqual(len(record["missingness"]), len(mf.FEATURE_COLUMNS))
        self.assertEqual(
            record["sourceRequirementContractVersion"],
            mf.SOURCE_REQUIREMENT_CONTRACT_VERSION)
        null_index = next(i for i, value in enumerate(case["features"])
                          if value is None)
        zero_index = mf.FEATURE_INDEX["history_zero"]
        self.assertIsNone(record["features"][null_index])
        self.assertEqual(record["missingness"][null_index], 1)
        self.assertEqual(record["features"][zero_index], 0.0)
        self.assertEqual(record["missingness"][zero_index], 0)
        self.assertEqual(
            record["rowDigest"],
            mf.canonical_case_feature_row_digest(case))
        # Setting the null cell to an observed zero (with missingness update)
        # must change the canonical row digest.
        changed = copy.deepcopy(case)
        changed["features"][null_index] = 0.0
        changed["missingness"][null_index] = 0
        self.assertNotEqual(
            mf.canonical_case_feature_row_digest(changed), record["rowDigest"])
        # Identity/feature/derivation/evidence version changes alter digest.
        other_identity = copy.deepcopy(case)
        other_identity["gameId"] = "0022600099"
        self.assertNotEqual(
            mf.canonical_case_feature_row_digest(other_identity),
            record["rowDigest"])

    def test_real_package_binds_frozen_feature_row_and_uses_when_omitted(self):
        package = build_real_contract_package()
        # C02 integration: fixture-marked contract packages are validated in
        # explicit structural mode and never claim real authority.
        validated = ev.validate_ensemble_package(
            package, min_draw_count=4, validation_mode="contract_fixture")
        self.assertFalse(validated["authoritativeEligible"])
        self.assertFalse(validated["realEvidenceBound"])
        self.assertTrue(validated["structuralValidationOnly"])
        self.assertEqual(validated["evidenceKind"], "contract_fixture")
        # Helper components omit exported features; frozen manifest row is used.
        record = next(iter(
            package["components"]["released_baseline"]["cases"]))
        self.assertNotIn("features", record)
        for case in validated["cohort"]["cases"]:
            self.assertEqual(len(case["features"]), len(mf.FEATURE_COLUMNS))
            self.assertEqual(case["sourceRequirementContractVersion"],
                             mf.SOURCE_REQUIREMENT_CONTRACT_VERSION)
            self.assertTrue(case.get("featureRowDigest"))
            self.assertTrue(case.get("featureRow"))
        manifest = package["caseManifest"]
        self.assertEqual(manifest["caseManifestVersion"],
                         mr.CANONICAL_CASE_MANIFEST_VERSION)
        self.assertEqual(
            manifest["sourceRequirementContractVersion"],
            mf.SOURCE_REQUIREMENT_CONTRACT_VERSION)
        self.assertEqual(
            manifest["caseFeatureRowContractVersion"],
            mf.CASE_FEATURE_ROW_VERSION)
        for row in manifest["cases"]:
            self.assertEqual(row["featureRowStatus"], "complete")
            self.assertEqual(
                row["featureRowDigest"],
                mf.canonical_case_feature_row_digest(row))
            self.assertEqual(
                row["featureRow"]["rowDigest"],
                row["featureRowDigest"])
        split_membership = {
            entry["caseId"]: entry
            for block in package["splitManifest"]["splits"].values()
            for entry in block.get("membershipEntries") or []}
        self.assertTrue(split_membership)
        rows_by_case = {row["caseId"]: row for row in manifest["cases"]}
        for case_id, entry in split_membership.items():
            self.assertEqual(
                entry["caseFeatureRowDigest"],
                rows_by_case[case_id]["featureRowDigest"])
        # Correct exported features that equal the frozen row are accepted.
        with_exported = copy.deepcopy(package)
        manifest_row = with_exported["caseManifest"]["cases"][0]
        frozen = manifest_row["featureRow"]
        for bundle in with_exported["components"].values():
            for item in bundle["cases"]:
                if item["caseId"] == manifest_row["caseId"]:
                    item["features"] = copy.deepcopy(frozen["features"])
                    item["missingness"] = copy.deepcopy(frozen["missingness"])
                    item["missingnessFlags"] = copy.deepcopy(
                        frozen["missingnessFlags"])
        validated_exported = ev.validate_ensemble_package(
            with_exported, min_draw_count=4, validation_mode="contract_fixture")
        self.assertTrue(validated_exported["structuralValidationOnly"])
        self.assertFalse(validated_exported["authoritativeEligible"])

    def test_exported_feature_vector_tampering_and_malformed_shape_rejected(self):
        base = build_real_contract_package()
        # Exported features disagree with frozen row.
        p = copy.deepcopy(base)
        row = p["caseManifest"]["cases"][0]
        frozen = row["featureRow"]
        for bundle in p["components"].values():
            for item in bundle["cases"]:
                if item["caseId"] == row["caseId"]:
                    mutated = copy.deepcopy(frozen["features"])
                    idx = mf.FEATURE_INDEX["forecast_lead_hours"]
                    mutated[idx] = float((mutated[idx] or 0.0) + 1.0)
                    item["features"] = mutated
        with self.assertRaises(ev.EnsembleEvidenceError) as ctx:
            ev.validate_ensemble_package(p, min_draw_count=4, validation_mode="contract_fixture")
        self.assertEqual(ctx.exception.code, "case_feature_row_mismatch")
        # Truncated exported vector (283 -> 282).
        p = copy.deepcopy(base)
        row = p["caseManifest"]["cases"][0]
        for bundle in p["components"].values():
            for item in bundle["cases"]:
                if item["caseId"] == row["caseId"]:
                    item["features"] = copy.deepcopy(
                        row["featureRow"]["features"])[:-1]
        with self.assertRaises(ev.EnsembleEvidenceError) as ctx:
            ev.validate_ensemble_package(p, min_draw_count=4, validation_mode="contract_fixture")
        self.assertEqual(ctx.exception.code, "malformed_feature_vector_length")
        # Swapped column order claim.
        p = copy.deepcopy(base)
        row = p["caseManifest"]["cases"][0]
        for bundle in p["components"].values():
            for item in bundle["cases"]:
                if item["caseId"] == row["caseId"]:
                    item["featureColumns"] = list(
                        reversed(mf.FEATURE_COLUMNS))
        with self.assertRaises(ev.EnsembleEvidenceError) as ctx:
            ev.validate_ensemble_package(p, min_draw_count=4, validation_mode="contract_fixture")
        self.assertEqual(ctx.exception.code, "feature_column_order_mismatch")
        # Missing provenance source on an exported component still rejects
        # before fit even when exported features are omitted.
        p = copy.deepcopy(base)
        row = p["caseManifest"]["cases"][0]
        for bundle in p["components"].values():
            for item in bundle["cases"]:
                if item["caseId"] == row["caseId"]:
                    prov = copy.deepcopy(item["inputProvenance"])
                    prov["inputs"] = [
                        entry for entry in prov["inputs"]
                        if entry["source"] != "schedule"]
                    prov["sources"].pop("schedule", None)
                    prov["requiredInputSources"] = [
                        source for source in prov["requiredInputSources"]
                        if source != "schedule"]
                    prov["revisionDigest"] = replay.canonical_sha256([
                        (e.get("source"), e.get("revisionId"),
                         e.get("availableAt"), e.get("evidenceQuality"))
                        for e in prov["inputs"]])
                    item["inputProvenance"] = prov
        with self.assertRaises(ev.EnsembleEvidenceError) as ctx:
            ev.validate_ensemble_package(p, min_draw_count=4, validation_mode="contract_fixture")
        self.assertEqual(ctx.exception.code, "case_provenance_invalid")
        self.assertIn("missing_required_input_source", str(ctx.exception))

    def test_rehashed_altered_vector_and_removed_member_rejected(self):
        base = build_real_contract_package()
        # Alter manifest frozen feature row and rehash the case manifest row
        # and case manifest only; split membership binds the old feature digest.
        p = copy.deepcopy(base)
        cm = p["caseManifest"]
        row = cm["cases"][0]
        row["featureRow"]["features"][mf.FEATURE_INDEX["history_zero"]] = 0.0
        # Ensure the altered vector remains internally consistent with the
        # feature row digest but is not what split membership binds.
        row["featureRow"]["rowDigest"] = mf.canonical_case_feature_row_digest(
            {**row})
        row["featureRowDigest"] = row["featureRow"]["rowDigest"]
        row["caseSha256"] = ev._sha256_json({
            key: value for key, value in row.items()
            if key != "caseSha256"})
        cm["casesSha256"] = ev._sha256_json(sorted(
            cm["cases"], key=lambda item: item["caseId"]))
        _rehash = ev._sha256_json
        cm["caseManifestSha256"] = None
        cm["immutability"]["generatedManifestSha256"] = None
        digest = _rehash(cm)
        cm["caseManifestSha256"] = digest
        cm["immutability"]["generatedManifestSha256"] = digest
        with self.assertRaises(ev.EnsembleEvidenceError) as ctx:
            ev.validate_ensemble_package(p, min_draw_count=4, validation_mode="contract_fixture")
        self.assertTrue(ctx.exception.code.startswith(
            ("case_manifest_", "case_feature_row_", "case_manifest_membership_mismatch")))

        # Full historical case installed through every manifest layer, then
        # an appearance member removed while keeping the reported count same.
        p2 = _replace_package_case_contract(
            base, _full_observed_case(
                origin="2026-01-03T12:00:00+00:00",
                target_day="2026-01-05", player_id="p10w", game_id="g10w"))
        validated = ev.validate_ensemble_package(p2, min_draw_count=4, validation_mode="contract_fixture")
        self.assertTrue(validated["structuralValidationOnly"])
        self.assertFalse(validated["authoritativeEligible"])
        target_case_id = replay.case_id(
            "2026-01-03T12:00:00+00:00", "2026-01-05", "p10w", "g10w")
        target_row = next(
            item for item in p2["caseManifest"]["cases"]
            if item["caseId"] == target_case_id)
        prov = copy.deepcopy(target_row["inputProvenance"])
        appearances = next(entry for entry in prov["inputs"]
                           if entry["source"] == "appearances")
        appearances["components"] = appearances["components"][:-1]
        p3 = _replace_package_case_provenance(p2, prov)
        with self.assertRaises(ev.EnsembleEvidenceError) as ctx:
            ev.validate_ensemble_package(p3, min_draw_count=4, validation_mode="contract_fixture")
        self.assertIn(ctx.exception.code,
                      ("case_provenance_invalid", "case_manifest_provenance_mismatch"))

    def test_missing_frozen_feature_row_and_split_binding_rejected(self):
        base = build_real_contract_package()
        p = copy.deepcopy(base)
        row = p["caseManifest"]["cases"][0]
        row["featureRow"] = None
        row["featureRowStatus"] = "missing_case_features"
        row["caseSha256"] = ev._sha256_json({
            key: value for key, value in row.items() if key != "caseSha256"})
        p["caseManifest"]["casesSha256"] = ev._sha256_json(sorted(
            p["caseManifest"]["cases"], key=lambda item: item["caseId"]))
        _rehash_case_manifest(p["caseManifest"])
        with self.assertRaises(ev.EnsembleEvidenceError) as ctx:
            ev.validate_ensemble_package(p, min_draw_count=4, validation_mode="contract_fixture")
        self.assertEqual(ctx.exception.code, "missing_case_feature_row")
        # Split manifest missing the new versioned contract fields is stale.
        p = copy.deepcopy(base)
        p["splitManifest"].pop("caseFeatureRowContractVersion", None)
        p["splitManifest"]["immutability"]["generatedManifestSha256"] = None
        p["splitManifest"]["immutability"]["generatedManifestSha256"] = (
            ev._sha256_json(p["splitManifest"]))
        with self.assertRaises(ev.EnsembleEvidenceError) as ctx:
            ev.validate_ensemble_package(p, min_draw_count=4, validation_mode="contract_fixture")
        self.assertEqual(ctx.exception.code, "stale_split_manifest")
        # Legacy case manifest version is diagnostic only, not real evidence.
        p = copy.deepcopy(base)
        p["caseManifest"]["caseManifestVersion"] = "pit-ml-case-manifest-1"
        _rehash_case_manifest(p["caseManifest"])
        with self.assertRaises(ev.EnsembleEvidenceError) as ctx:
            ev.validate_ensemble_package(p, min_draw_count=4, validation_mode="contract_fixture")
        self.assertIn(ctx.exception.code,
                      ("legacy_case_manifest", "stale_case_manifest"))


class CliAndDownstreamAcceptanceTests(unittest.TestCase):
    def test_build_corrected_features_cli_emits_source_complete_rows(self):
        from . import test_ml_origin_universe as origin_tests
        tmp = tempfile.TemporaryDirectory(prefix="c01-cli-")
        try:
            work = Path(tmp.name)
            fixture = origin_tests.load_fixture()
            db_path = origin_tests.build_fixture_db(
                work / "fixture.sqlite3", fixture)
            summary, dataset, manifest = origin_tests.build_cli_dataset(
                db_path, work / "origin-out")
            case_manifest = dataset["caseManifest"]
            self.assertGreater(len(dataset["cases"]), 0)
            self.assertEqual(
                case_manifest["sourceRequirementContractVersion"],
                mf.SOURCE_REQUIREMENT_CONTRACT_VERSION)
            self.assertEqual(
                case_manifest["caseFeatureRowContractVersion"],
                mf.CASE_FEATURE_ROW_VERSION)
            origins = {case["origin"] for case in dataset["cases"]}
            self.assertGreaterEqual(len(origins), 2)
            for case in dataset["cases"]:
                prov = case["inputProvenance"]
                self.assertEqual(prov["inputProvenanceVersion"],
                                 mf.INPUT_PROVENANCE_VERSION)
                self.assertEqual(prov["sourceRequirementContractVersion"],
                                 mf.SOURCE_REQUIREMENT_CONTRACT_VERSION)
                for key in ("requiredSourceMap", "usedSourceMap",
                            "unavailableSourceMap"):
                    self.assertIn(key, prov)
                    self.assertIsInstance(prov[key], dict)
                for key in ("requiredSourceMapSha256", "usedSourceMapSha256",
                            "unavailableSourceMapSha256",
                            "sourceCompletenessDigest"):
                    self.assertTrue(prov.get(key))
                self.assertIn("appearances", prov["usedSourceMap"])
                self.assertIn("identityRoster", prov["usedSourceMap"])
                self.assertIn("schedule", prov["usedSourceMap"])
                self.assertIn("scoring", prov["usedSourceMap"])
                self.assertEqual(
                    prov["sourceCompletenessDigest"],
                    mf._source_completeness_digest({
                        "requiredInputSources": prov["requiredInputSources"],
                        "requiredSourceMapSha256":
                            prov["requiredSourceMapSha256"],
                        "usedSourceMapSha256": prov["usedSourceMapSha256"],
                        "unavailableSourceMapSha256":
                            prov["unavailableSourceMapSha256"],
                    }, prov["featureSourceDerivations"]))
            for row in case_manifest["cases"]:
                self.assertEqual(row["featureRowStatus"], "complete")
                self.assertEqual(
                    row["featureRowDigest"],
                    mf.canonical_case_feature_row_digest(row))
                self.assertEqual(len(row["featureRow"]["features"]), 283)
                self.assertEqual(
                    row["featureRow"]["featuresSha256"],
                    replay.canonical_sha256(
                        row["featureRow"]["features"]))
            # Case rows are distinct per origin and bind exact membership.
            membership = [
                entry["caseFeatureRowDigest"]
                for block in manifest["splits"].values()
                for entry in block.get("membershipEntries") or []]
            self.assertTrue(membership)
            self.assertTrue(all(digest in {
                row["featureRowDigest"] for row in case_manifest["cases"]}
                for digest in membership))
            # Alternative scoring still records a distinct scoring revision;
            # explicit static alternate weights without an origin-issued dated
            # snapshot remain explicitly diagnostic/non-authoritative.
            alt_summary, alt_dataset, alt_manifest = (
                origin_tests.build_cli_dataset(
                    db_path, work / "alternate-out",
                    extra=("--scoring", "alternate")))
            self.assertGreater(len(alt_dataset["cases"]), 0)
            self.assertEqual(alt_summary["authoritativeCaseCount"], 0)
            self.assertEqual(alt_summary["diagnosticCaseCount"],
                             len(alt_dataset["cases"]))
            for case in alt_dataset["cases"]:
                prov = case["inputProvenance"]
                scoring = next(
                    entry for entry in prov["inputs"]
                    if entry["source"] == "scoring")
                self.assertEqual(scoring["scoringVersion"],
                                 mr.ALTERNATE_SCORING_VERSION)
                self.assertFalse(scoring["authoritative"])
                res = mf.validate_case_input_provenance(
                    prov, origin=case["origin"],
                    expected_identity={
                        "playerId": case["playerId"],
                        "gameId": case["gameId"],
                        "targetDate": case["targetDate"]},
                    require_identity=True, require_authoritative=False,
                    allow_diagnostic=True, case=case)
                self.assertFalse(res["authoritativeEligible"])
                self.assertFalse(res["authoritative"])
                self.assertEqual(res["status"],
                                 "diagnostic_non_authoritative")
                self.assertIn("scoring", res["missingTimestampSources"])
                self.assertIn("scoring", prov["requiredSourceMap"])
            for row in alt_dataset["caseManifest"]["cases"]:
                self.assertEqual(row["featureRowStatus"], "complete")
                self.assertEqual(
                    row["featureRowDigest"],
                    mf.canonical_case_feature_row_digest(row))
        finally:
            tmp.cleanup()

    def test_ensemble_fit_cli_rejects_contradictory_case_before_fit(self):
        package = build_real_contract_package()
        # Remove schedule evidence from one case while keeping exported
        # features omitted; frozen manifest features consume schedule.
        row = package["caseManifest"]["cases"][0]
        for bundle in package["components"].values():
            for record in bundle["cases"]:
                if record["caseId"] == row["caseId"]:
                    prov = copy.deepcopy(record["inputProvenance"])
                    prov["inputs"] = [
                        entry for entry in prov["inputs"]
                        if entry["source"] != "schedule"]
                    prov["sources"].pop("schedule", None)
                    prov["requiredInputSources"] = [
                        source for source in prov["requiredInputSources"]
                        if source != "schedule"]
                    prov["revisionDigest"] = replay.canonical_sha256([
                        (e.get("source"), e.get("revisionId"),
                         e.get("availableAt"), e.get("evidenceQuality"))
                        for e in prov["inputs"]])
                    record["inputProvenance"] = prov
        tmp = tempfile.TemporaryDirectory(prefix="c01-fit-")
        try:
            work = Path(tmp.name)
            package_path = work / "contradictory-package.json"
            package_path.write_text(json.dumps(
                package, sort_keys=True, allow_nan=False), encoding="utf-8")
            output_path = work / "fit-output.json"
            env = {
                **os.environ, "PYTHONPATH": str(ROOT),
                "OMP_NUM_THREADS": "2", "OPENBLAS_NUM_THREADS": "2",
                "MKL_NUM_THREADS": "2", "NUMEXPR_NUM_THREADS": "2",
            }
            result = subprocess.run(
                [sys.executable, "-m", "fantasy_projections", "ml",
                 "ensemble-fit", "--input", str(package_path),
                 "--evidence-kind", "real",
                 "--output", str(output_path)],
                cwd=ROOT, env=env, capture_output=True, text=True,
                timeout=180)
            self.assertNotEqual(result.returncode, 0)
            # C02 fixture classification rejects marked real claims before fit.
            self.assertIn("synthetic_real_evidence_conflict", result.stderr)
            self.assertFalse(output_path.exists())
            # C01 contradictory-case rejection still executes in structural
            # validation before any fit attempt.
            with self.assertRaises(ev.EnsembleEvidenceError) as ctx:
                ev.validate_ensemble_package(
                    package, min_draw_count=4,
                    validation_mode="contract_fixture")
            self.assertEqual(ctx.exception.code, "case_provenance_invalid")
            self.assertIn("missing_required_input_source",
                          str(ctx.exception))
        finally:
            tmp.cleanup()

    def test_downstream_classification_and_earlier_fold_training_selection(self):
        case = _full_observed_case()
        classified = mr._classify_case_input(case)
        self.assertEqual(classified["category"], "authoritative")
        self.assertTrue(classified["eligibleAuthoritative"])
        # Earlier-fold training selector consumes the same classification and
        # excludes incomplete provenance when authority is required.
        incomplete = copy.deepcopy(case)
        incomplete["inputProvenance"] = _rebuild_prov_after_entry_removal(
            incomplete["inputProvenance"], {"schedule"})
        cutoff = replay.resolve_cutoff(
            "2026-06-03T23:59:59+00:00", label="C01 training cutoff")
        descriptor = {"blockId": "c01_fold_block"}
        snapshot_outcomes = {case["outcomeId"]: {"outcomeId": case["outcomeId"]}}
        selected, exclusions = fo._select_training_cases(
            descriptor, [case, incomplete], snapshot_outcomes, cutoff,
            require_authoritative=True)
        self.assertEqual([item["caseId"] for item in selected],
                         [case["caseId"]])
        self.assertEqual(exclusions.get("non_authoritative_input"), 1)
        # Diagnostic selection can still read incomplete inputs explicitly,
        # but never labels them authoritative.
        selected_diag, _ = fo._select_training_cases(
            descriptor, [incomplete], snapshot_outcomes, cutoff,
            require_authoritative=False, include_diagnostic=True)
        self.assertEqual(len(selected_diag), 1)
        self.assertFalse(
            mr._classify_case_input(selected_diag[0])["eligibleAuthoritative"])
        # Component bundle export seam receives the same feature/source
        # contract fields from validated cohort cases.
        validated_package = ev.validate_ensemble_package(
            build_real_contract_package(), min_draw_count=4,
            validation_mode="contract_fixture")
        self.assertTrue(validated_package["structuralValidationOnly"])
        self.assertFalse(validated_package["authoritativeEligible"])
        exported_case = validated_package["cohort"]["cases"][0]
        self.assertEqual(exported_case["featureVersion"], mf.FEATURE_VERSION)
        self.assertEqual(len(exported_case["features"]), 283)
        self.assertEqual(
            exported_case["inputProvenance"]["inputProvenanceVersion"],
            mf.INPUT_PROVENANCE_VERSION)
        self.assertTrue(exported_case["featureRowDigest"])
        self.assertEqual(
            exported_case["sourceCompletenessDigest"],
            exported_case["inputProvenance"]["sourceCompletenessDigest"])

    def test_synthetic_fixture_structural_correctness_not_real_authority(self):
        package = ev.build_synthetic_evidence_package(
            ensemble_kind="score_only", min_draw_count=4)
        validated = ev.validate_ensemble_package(package)
        self.assertTrue(validated["diagnosticFixturePath"])
        self.assertFalse(validated["realEvidenceBound"])
        self.assertFalse(validated["authoritativeEligible"])
        # A synthetic package cannot claim real authority simply because it
        # carries internally consistent synthetic provenance.
        self.assertNotIn("caseManifest", {
            key for key in package if key == "caseManifest"})


def _rehash_case_manifest(case_manifest):
    case_manifest["caseManifestSha256"] = None
    case_manifest["immutability"]["generatedManifestSha256"] = None
    digest = ev._sha256_json(case_manifest)
    case_manifest["caseManifestSha256"] = digest
    case_manifest["immutability"]["generatedManifestSha256"] = digest
    return case_manifest


def _refresh_split_input_binding(split_manifest, cases):
    rows = sorted([
        [str(case.get("caseId")), str(case.get("outcomeId")),
         replay.canonical_sha256(case.get("inputProvenance") or {}),
         replay.canonical_sha256(case.get("caseUniverse") or {})]
        for case in cases
    ])
    feature_rows = []
    for case in cases:
        digest, version = mr.canonical_case_feature_row_digest_compat(case)
        feature_rows.append([
            str(case.get("caseId")), str(case.get("outcomeId")),
            str(version), digest])
    feature_rows.sort()
    declaration = split_manifest.get("membershipDeclaration")
    if isinstance(declaration, dict):
        binding = declaration.setdefault("canonicalCaseManifestBinding", {})
        binding["inputProvenanceAndUniverseBindingSha256"] = (
            replay.canonical_sha256(rows))
        binding["featureRowBindingSha256"] = replay.canonical_sha256(
            feature_rows)
        body = copy.deepcopy(declaration)
        body.pop("declarationSha256", None)
        declaration["declarationSha256"] = replay.canonical_sha256(body)


def _replace_package_case_contract(package, case):
    """Install a source-complete case feature row consistently in manifests."""
    result = copy.deepcopy(package)
    case_id = case["caseId"]
    cm = result["caseManifest"]
    row = next(item for item in cm["cases"] if item["caseId"] == case_id)
    provenance = copy.deepcopy(case["inputProvenance"])
    universe = copy.deepcopy(case["caseUniverse"])
    for key in (
            "origin", "targetDate", "gameId", "playerId", "caseId",
            "outcomeId", "team", "opponent", "scoringVersion",
            "caseUniverse"):
        if case.get(key) is not None:
            row[key] = copy.deepcopy(case[key])
    row["inputProvenance"] = provenance
    row["inputProvenanceStatus"] = "authoritative_eligible"
    row["inputProvenanceAuthoritative"] = True
    row["inputProvenanceReasons"] = []
    row["inputProvenanceDigest"] = provenance.get("revisionDigest")
    row["inputProvenanceSha256"] = replay.canonical_sha256(provenance)
    row["sourceObservations"] = mf.canonical_source_observations(provenance)
    row["sourceObservationDigest"] = replay.canonical_sha256(
        row["sourceObservations"])
    row["caseUniverse"] = universe
    row["caseUniverseStatus"] = "authoritative_eligible"
    row["caseUniverseEligibleAuthoritative"] = True
    row["caseUniverseReasons"] = []
    row["originUniverse"] = {
        "version": mf.ORIGIN_UNIVERSE_VERSION,
        "mode": "origin_universe",
        "origin": case["origin"], "targetDate": case["targetDate"],
        "gameId": case["gameId"], "playerId": case["playerId"],
        "team": case["team"], "opponent": case["opponent"],
        "forecastOpportunity": True,
        "authoritativeActivationEligible": True,
        "universeStatus": "authoritative",
        "targetIdentificationSource": "origin_known_player_game_universe",
    }
    row["featureRowStatus"] = "complete"
    row["featureRow"] = mf.case_feature_row_record(case)
    row["featureRowDigest"] = row["featureRow"]["rowDigest"]
    row["sourceRequirementContractVersion"] = (
        mf.SOURCE_REQUIREMENT_CONTRACT_VERSION)
    row["caseFeatureRowContractVersion"] = mf.CASE_FEATURE_ROW_VERSION
    row["caseSha256"] = ev._sha256_json({
        key: value for key, value in row.items() if key != "caseSha256"})
    cm["casesSha256"] = ev._sha256_json(sorted(
        cm["cases"], key=lambda item: item["caseId"]))
    # Update split membership feature-row digest for this case, rehash split
    # manifest, then bind caseManifest.splitManifestSha256 and rehash it.
    split_manifest = result["splitManifest"]
    for block in split_manifest.get("splits", {}).values():
        for entries_key in ("membershipEntries",):
            entries = block.get(entries_key)
            if isinstance(entries, list):
                for entry in entries:
                    if entry.get("caseId") == case_id:
                        entry["caseFeatureRowDigest"] = row["featureRowDigest"]
        membership = block.get("membership")
        if isinstance(membership, dict) and isinstance(
                membership.get("entries"), list):
            for entry in membership["entries"]:
                if entry.get("caseId") == case_id:
                    entry["caseFeatureRowDigest"] = row["featureRowDigest"]
    _refresh_split_input_binding(split_manifest, cm["cases"])
    split_manifest["immutability"]["generatedManifestSha256"] = None
    split_manifest["immutability"]["generatedManifestSha256"] = ev._sha256_json(
        split_manifest)
    cm["splitManifestSha256"] = split_manifest["immutability"][
        "generatedManifestSha256"]
    _rehash_case_manifest(cm)
    for bundle in result["components"].values():
        for record in bundle["cases"]:
            if record["caseId"] != case_id:
                continue
            record["inputProvenance"] = copy.deepcopy(provenance)
            record["sourceObservations"] = copy.deepcopy(
                row["sourceObservations"])
            record["team"] = copy.deepcopy(case["team"])
            record["opponent"] = copy.deepcopy(case["opponent"])
            record["caseUniverse"] = copy.deepcopy(universe)
            record["coverage"] = {
                **mf.make_origin_universe_coverage(
                    universe, team=case["team"], opponent=case["opponent"]),
                "missingnessFlags": copy.deepcopy(case["missingnessFlags"]),
            }
            record["missingnessFlags"] = copy.deepcopy(
                case["missingnessFlags"])
            record.pop("features", None)
    return result


def _replace_package_case_provenance(package, provenance):
    result = copy.deepcopy(package)
    cm = result["caseManifest"]
    case_id = replay.case_id(
        provenance["origin"], provenance["targetDate"],
        provenance["playerId"], provenance["gameId"])
    row = next(item for item in cm["cases"] if item["caseId"] == case_id)
    row["inputProvenance"] = copy.deepcopy(provenance)
    row["inputProvenanceDigest"] = provenance.get("revisionDigest")
    row["inputProvenanceSha256"] = replay.canonical_sha256(provenance)
    row["sourceObservations"] = mf.canonical_source_observations(provenance)
    row["sourceObservationDigest"] = replay.canonical_sha256(
        row["sourceObservations"])
    feature_case = {
        **row,
        "features": row["featureRow"]["features"],
        "missingness": row["featureRow"]["missingness"],
        "missingnessFlags": row["featureRow"]["missingnessFlags"],
    }
    feature_case.pop("featureRow", None)
    feature_row = mf.case_feature_row_record(feature_case)
    row["featureRow"] = feature_row
    row["featureRowDigest"] = feature_row["rowDigest"]
    row["caseSha256"] = ev._sha256_json({
        key: value for key, value in row.items() if key != "caseSha256"})
    cm["casesSha256"] = ev._sha256_json(sorted(
        cm["cases"], key=lambda item: item["caseId"]))
    split_manifest = result["splitManifest"]
    for block in split_manifest.get("splits", {}).values():
        for entries_key in ("membershipEntries",):
            entries = block.get(entries_key)
            if isinstance(entries, list):
                for entry in entries:
                    if entry.get("caseId") == case_id:
                        entry["caseFeatureRowDigest"] = row["featureRowDigest"]
        membership = block.get("membership")
        if isinstance(membership, dict) and isinstance(
                membership.get("entries"), list):
            for entry in membership["entries"]:
                if entry.get("caseId") == case_id:
                    entry["caseFeatureRowDigest"] = row["featureRowDigest"]
    _refresh_split_input_binding(split_manifest, cm["cases"])
    split_manifest["immutability"]["generatedManifestSha256"] = None
    split_manifest["immutability"]["generatedManifestSha256"] = ev._sha256_json(
        split_manifest)
    cm["splitManifestSha256"] = split_manifest["immutability"][
        "generatedManifestSha256"]
    _rehash_case_manifest(cm)
    for bundle in result["components"].values():
        for record in bundle["cases"]:
            if record["caseId"] == case_id:
                record["inputProvenance"] = copy.deepcopy(provenance)
                record["sourceObservations"] = copy.deepcopy(
                    row["sourceObservations"])
    return result


if __name__ == "__main__":
    unittest.main()
