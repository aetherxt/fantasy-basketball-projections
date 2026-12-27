"""B04 acceptance tests: consumed-input ledger for ensemble fit provenance.

Fixtures used here are synthetic contract-shaped data.  ``_real_shaped_package``
scrubs synthetic provenance markers to exercise the authoritative real-evidence
code path in isolation; no fixture constitutes real historical evidence,
activates a candidate or changes the released default model.
"""
from __future__ import annotations

import copy
import json
import tempfile
import unittest
from datetime import date, timedelta
from pathlib import Path

import numpy as np

from . import ml_ensemble as me
from . import ml_ensemble_a10b as a10b
from . import ml_ensemble_evidence as mee
from . import ml_ensemble_fit_ledger as mfl
from . import ml_features as mf
from . import ml_replay as mr
from . import replay_origin as replay

PRIMARY_WEIGHTS = dict(mr.PRIMARY_WEIGHTS)
PRIMARY_VERSION = mr.PRIMARY_SCORING_VERSION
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


if __name__ == "__main__":
    unittest.main()
