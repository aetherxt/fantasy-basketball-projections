"""Producer/consumer tests for the A01b revision-aware dataset contract.

Self-contained against ``contract.json`` and ``fixtures.json`` in this package
and the public APIs in ``ml_features``/``ml_replay``/``replay_origin``.  All
values are synthetic contract fixtures; no database or real evidence is used.

Run from the repository/track root:

    OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2 \
    NUMEXPR_NUM_THREADS=2 \
    /home/aether/Documents/fantasy/fantasy-projections/fantasy_projections/.venv/bin/python \
      -m unittest fantasy_projections.fixtures.pit_revision.test_contract -v
"""
from __future__ import annotations

import copy
import hashlib
import json
import unittest
from datetime import date, timedelta
from pathlib import Path

from fantasy_projections import ml_features as mf
from fantasy_projections import ml_replay as mr
from fantasy_projections import replay_origin as replay

HERE = Path(__file__).resolve().parent
CONTRACT_PATH = HERE / "contract.json"
FIXTURES_PATH = HERE / "fixtures.json"
SUMS_PATH = HERE / "SHA256SUMS"


def load_contract():
    return json.loads(CONTRACT_PATH.read_text(encoding="utf-8"))


def load_fixtures():
    return json.loads(FIXTURES_PATH.read_text(encoding="utf-8"))


def _record_input(available, *, revision, quality="recorded_observation"):
    entry = {"source": "appearances", "revisionId": revision,
             "evidenceQuality": quality}
    if available not in (None, ""):
        entry["availableAt"] = available
    return entry




def _coherent_scoring_counts(pts, *, fgm=None, fga=None, fg3m=None, fg3a=None,
                             ftm=None, fta=None):
    """Return coherent count fields for a synthetic played row with ``pts``."""
    pts = int(pts or 0)
    if fgm is not None and fg3m is not None and ftm is not None:
        if 2 * int(fgm) + int(fg3m) + int(ftm) == pts:
            return int(fgm), int(fga), int(fg3m), int(fg3a), int(ftm), int(fta)
    ftm_v = min(2, max(0, pts))
    rem = pts - ftm_v
    fg3m_v = 2 if rem >= 3 else 0
    if fg3m_v > rem or (rem - fg3m_v) % 2:
        fg3m_v = 0 if rem % 2 == 0 else 1
    if fg3m_v > rem:
        fg3m_v = 0
        ftm_v = pts % 2
        rem = pts - ftm_v
        if rem % 2:
            fg3m_v = 1
    fgm_v = (rem - fg3m_v) // 2
    fga_v = max(16 if fga is None else int(fga), fgm_v + 8)
    fg3a_v = max(5 if fg3a is None else int(fg3a), fg3m_v + 3)
    fta_v = max(2 if fta is None else int(fta), ftm_v + 1)
    return fgm_v, fga_v, fg3m_v, fg3a_v, ftm_v, fta_v

def _row(pid, game, day, *, pts=20, status="played", minutes=30.0,
         known_from=None, known_until=None, current=True):
    fgm, fga, fg3m, fg3a, ftm, fta = _coherent_scoring_counts(
        int(pts) if status == "played" else 0)
    row = {
        "player": pid, "game": game, "date": day, "team": "T1",
        "opponent": "T2", "status": status,
        "min": float(minutes) if status == "played" else 0.0,
        "fgm": fgm, "fga": fga, "fg3m": fg3m, "fg3a": fg3a,
        "ftm": ftm, "fta": fta,
        "pts": int(pts) if status == "played" else 0,
        "oreb": 1, "dreb": 4, "ast": 3, "stl": 1, "blk": 0, "tov": 1,
        "pf": 2, "tf": 0, "ff": 0, "starter": True,
        "disciplineVerified": True, "current": bool(current),
    }
    if known_from not in (None, ""):
        row["known_from"] = known_from
    if known_until not in (None, ""):
        row["known_until"] = known_until
    return row


def _outcome(row):
    outcome = mf.build_outcome_record(row, league="fixture-league",
                                      season=mf.season_for_date(row["date"]))
    outcome["outcomeRevisionVersion"] = mf.OUTCOME_REVISION_VERSION
    outcome["revisionContractVersion"] = mf.REVISION_CONTRACT_VERSION
    outcome["gradingFinal"] = {
        "version": mf.GRADING_FINAL_VERSION,
        "source": "current_appearances_final_rows_grading_only",
        "finalVerified": True,
    }
    return outcome


def _case(day, origin, game, player, *, entries=None, offset=3):
    origin_iso = replay.canonical_origin(origin)
    if entries is None:
        available = (replay.parse_timestamp(origin_iso)
                     - timedelta(hours=2)).isoformat()
        entries = [_record_input(
            available, revision=f"rev:{game}:{player}:{origin_iso}")]
    prov = mf.make_case_input_provenance(
        entries, origin=origin_iso, game_id=game, player_id=player,
        target_date=day)
    pit = mf.validate_case_input_provenance(
        prov, origin=origin_iso, require_authoritative=False,
        allow_diagnostic=True, raise_on_leakage=False)
    universe = mf.make_origin_universe_record()
    team = "fixture-team-1"
    opponent = "fixture-team-2"
    return {
        "caseId": replay.case_id(origin_iso, day, player, game),
        "outcomeId": mf.outcome_id(day, game, player),
        "origin": origin_iso, "informationCutoff": origin_iso,
        "targetDate": day, "gameId": str(game), "playerId": str(player),
        "team": team, "opponent": opponent,
        "featureVersion": mf.FEATURE_VERSION,
        "caseUniverse": universe,
        "coverage": {
            "status": "usable", "reasons": [],
            "usableForPlayedModeling": True, "statusOverride": False,
            **mf.make_origin_universe_coverage(
                universe, team=team, opponent=opponent),
        },
        "leadBucket": mf.lead_bucket(float(offset) * 24.0),
        "originLeadOffsetDays": offset,
        "inputProvenance": prov, "pointInTime": pit,
        "revisionAware": True,
        "revisionContractVersion": mf.REVISION_CONTRACT_VERSION,
        "datasetContractVersion": mf.CORRECTED_DATASET_VERSION,
    }


class PitRevisionContractTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.contract = load_contract()
        cls.fixtures = load_fixtures()

    def test_contract_constants_match_modules(self):
        constants = self.contract["constants"]
        self.assertEqual(constants["REVISION_CONTRACT_VERSION"],
                         mf.REVISION_CONTRACT_VERSION)
        self.assertEqual(constants["OUTCOME_REVISION_VERSION"],
                         mf.OUTCOME_REVISION_VERSION)
        self.assertEqual(constants["TRAINING_LABEL_SNAPSHOT_VERSION"],
                         mf.TRAINING_LABEL_SNAPSHOT_VERSION)
        self.assertEqual(constants["INPUT_PROVENANCE_VERSION"],
                         mf.INPUT_PROVENANCE_VERSION)
        self.assertEqual(constants["GRADING_FINAL_VERSION"],
                         mf.GRADING_FINAL_VERSION)
        self.assertEqual(constants["CORRECTED_DATASET_VERSION"],
                         mf.CORRECTED_DATASET_VERSION)
        self.assertEqual(constants["CORRECTED_FEATURE_CONTRACT_VERSION"],
                         mf.CORRECTED_FEATURE_CONTRACT_VERSION)
        self.assertEqual(constants["CORRECTED_SPLIT_MANIFEST_VERSION"],
                         mr.CORRECTED_SPLIT_MANIFEST_VERSION)
        self.assertEqual(constants["CORRECTED_REPLAY_VERSION"],
                         mr.CORRECTED_REPLAY_VERSION)
        self.assertEqual(constants["CORRECTED_PREDECLARATION_VERSION"],
                         mr.CORRECTED_PREDECLARATION_VERSION)
        self.assertEqual(constants["CUTOFF_CONTRACT_VERSION"],
                         replay.CUTOFF_CONTRACT_VERSION)
        self.assertEqual(constants["FIT_MANIFEST_VERSION"],
                         replay.FIT_MANIFEST_VERSION)
        self.assertEqual(constants["LEGACY_SPLIT_MANIFEST_VERSION"],
                         mr.SPLIT_MANIFEST_VERSION)
        self.assertEqual(constants["LEGACY_FEATURE_VERSION"],
                         mf.FEATURE_VERSION)
        self.assertEqual(constants["LEGACY_DATASET_VERSION"],
                         mf.DATASET_VERSION)
        self.assertEqual(constants["LEGACY_OUTCOME_VERSION"],
                         mf.OUTCOME_VERSION)
        self.assertEqual(constants["DEVELOPMENT_EXTENSION_WINDOW"],
                         list(mr.DEVELOPMENT_EXTENSION_WINDOW))
        self.assertEqual(constants["CONFIRMATION_WINDOW"],
                         list(mr.CONFIRMATION_WINDOW))
        self.assertEqual(constants["UNTOUCHED_HOLDOUT_WINDOW"],
                         list(mr.UNTOUCHED_HOLDOUT_WINDOW))
        self.assertEqual(constants["DEVELOPMENT_MINIMUM_REPRESENTED_WEEKS"],
                         mr.DEVELOPMENT_MINIMUM_REPRESENTED_WEEKS)
        self.assertEqual(constants["ROLLING_FOLDS_REFERENCE"],
                         [dict(item) for item in mf.ROLLING_FOLDS])

    def test_fixture_package_flags_schema_and_sha256sums(self):
        self.assertTrue(self.contract["syntheticOnly"])
        self.assertTrue(self.contract["notRealEvidence"])
        self.assertTrue(self.fixtures["syntheticOnly"])
        self.assertTrue(self.fixtures["notRealEvidence"])
        self.assertEqual(self.fixtures["contractVersion"],
                         mf.REVISION_CONTRACT_VERSION)
        self.assertEqual(self.fixtures["fixtureVersion"],
                         "pit-ml-revision-fixture-1")
        for field in self.contract["schemas"]["correctedSplitManifestFields"]:
            self.assertIn(field, self.contract["schemas"][
                "correctedSplitManifestFields"])
        listed = {}
        for line in SUMS_PATH.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            digest, name = line.split(None, 1)
            listed[name.strip()] = digest.strip()
        self.assertIn("contract.json", listed)
        self.assertIn("fixtures.json", listed)
        self.assertIn("test_contract.py", listed)
        self.assertIn("README.md", listed)
        for name, expected in listed.items():
            actual = hashlib.sha256((HERE / name).read_bytes()).hexdigest()
            self.assertEqual(actual, expected, name)

    def test_revision_as_of_cases_and_grading_final(self):
        for case in self.fixtures["revisionCases"]:
            store = mf._c25_engineering_sqlite_fixture_store(case["rows"])
            for expectation in case["cutoffs"]:
                resolved = store.resolve_as_of(
                    case["gameId"], case["playerId"], case["targetDate"],
                    expectation["cutoff"])
                self.assertEqual(resolved["status"], expectation["status"],
                                 f"{case['id']}:{expectation['cutoff']}")
                if not expectation.get("resolved", True):
                    self.assertIsNone(resolved["outcome"])
                    continue
                outcome = resolved["outcome"]
                if "displayPoints" in expectation:
                    self.assertEqual(outcome["boxScore"]["pts"],
                                     expectation["displayPoints"])
                if "displayStatus" in expectation:
                    self.assertEqual(outcome["status"],
                                     expectation["displayStatus"])
                if "playedVerified" in expectation:
                    self.assertEqual(outcome["playedVerified"],
                                     expectation["playedVerified"])
                if expectation.get("boxScoreNull"):
                    self.assertIsNone(outcome["boxScore"])
                if "selectionBasis" in expectation:
                    self.assertEqual(resolved["selectionBasis"],
                                     expectation["selectionBasis"])
                if "authoritative" in expectation:
                    self.assertEqual(resolved["authoritative"],
                                     expectation["authoritative"])
                if "diagnosticOnly" in expectation:
                    self.assertEqual(resolved["diagnosticOnly"],
                                     expectation["diagnosticOnly"])
                if "cohortTag" in expectation:
                    self.assertEqual(outcome["cohortTag"],
                                     expectation["cohortTag"])
                if "availableAt" in expectation:
                    self.assertEqual(outcome["revisionAvailableAt"],
                                     expectation["availableAt"])
                if "revisionKnownFrom" in expectation:
                    self.assertEqual(outcome["revisionKnownFrom"],
                                     expectation["revisionKnownFrom"])
                if expectation.get("laterCorrectionExcluded"):
                    self.assertTrue(resolved["laterCorrectionExcluded"])
                if expectation.get("dnpTransitionCountMin"):
                    self.assertGreaterEqual(
                        resolved["dnpTransitionCount"],
                        expectation["dnpTransitionCountMin"])
            if "gradingFinal" in case:
                final = store.resolve_grading_final(
                    case["gameId"], case["playerId"], case["targetDate"])
                expected = case["gradingFinal"]
                self.assertTrue(final["finalVerified"])
                self.assertEqual(final["outcome"]["boxScore"]["pts"],
                                 expected["displayPoints"])
                self.assertEqual(final["outcome"]["source"], expected["source"])
            if case["id"] == "future_correction_initial_then_final":
                early = mf.build_training_label_snapshot(
                    store=store, fit_cutoff="2027-01-13T12:00:00+00:00")
                self.assertNotIn(
                    mf.outcome_id(case["targetDate"], case["gameId"],
                                  case["playerId"]), early["outcomeIds"])
                mid = mf.build_training_label_snapshot(
                    store=store, fit_cutoff="2027-01-18T12:00:00+00:00")
                oid = mf.outcome_id(case["targetDate"], case["gameId"],
                                    case["playerId"])
                self.assertEqual(mid["outcomes"][oid]["boxScore"]["pts"],
                                 case["snapshotAt2027-01-18T12:00:00+00:00IncludedDisplayPoints"])
            if case["id"] == "date_only_and_blank_known_from_diagnostic_only":
                snapshot = mf.build_training_label_snapshot(
                    store=store, fit_cutoff="2026-10-30T12:00:00+00:00")
                oid = mf.outcome_id(case["targetDate"], case["gameId"],
                                    case["playerId"])
                self.assertNotIn(oid, snapshot["outcomeIds"])
                self.assertIn(oid, snapshot["diagnosticCohort"]["outcomeIds"])
                diag = snapshot["diagnosticCohort"]["outcomes"][oid]
                self.assertFalse(diag["authoritative"])
                self.assertTrue(diag["diagnosticOnly"])
            if case["id"] == "blank_known_from_legacy_diagnostic_only":
                snapshot = mf.build_training_label_snapshot(
                    store=store, fit_cutoff="2026-10-30T12:00:00+00:00")
                oid = mf.outcome_id(case["targetDate"], case["gameId"],
                                    case["playerId"])
                self.assertNotIn(oid, snapshot["outcomeIds"])
                self.assertIn(oid, snapshot["diagnosticCohort"]["outcomeIds"])
            if case["id"] == "dnp_transition_preserved":
                snapshot = mf.build_training_label_snapshot(
                    store=store, fit_cutoff="2026-10-30T12:00:00+00:00")
                oid = mf.outcome_id(case["targetDate"], case["gameId"],
                                    case["playerId"])
                self.assertNotIn(oid, snapshot["outcomeIds"])
                self.assertGreater(snapshot["counts"]["nonPlayedExcluded"], 0)

    def test_fit_cutoff_origin_boundary_cases(self):
        for case in self.fixtures["fitCutoffCases"]:
            fit = replay.make_fit_manifest(
                fit_information_cutoff=case["fitCutoff"],
                training_outcome_ids=[],
                training_outcome_date_range={"from": None, "to": None},
                model_version="fixture-model-1", calibration_version="fixture-cal-1",
                preprocessing_version="fixture-pre-1",
                feature_version=mf.FEATURE_VERSION,
                fit_type="retrospective_reconstruction",
                inputs=[_record_input(case["fitMaxInputAvailability"],
                                      revision=f"fit-input:{case['id']}")],
                artifact_cutoffs={role: case["fitCutoff"]
                                  for role in replay.FIT_ARTIFACT_ROLES},
                calibration_information_cutoff=case["fitCutoff"],
                execution_timestamp="2026-12-21T00:00:00+00:00")
            fit = replay.validate_fit_manifest(fit)
            entries = [_record_input(
                case["caseInputAvailability"],
                revision=f"case-input:{case['id']}",
                quality=case.get("caseInputQuality", "recorded_observation"))]
            case_record = _case(case["targetDate"], case["origin"],
                                "0022600100", "900100", entries=entries)
            if "expectMaxAvailability" in case:
                self.assertEqual(
                    case_record["inputProvenance"]["maxInputAvailability"],
                    case["expectMaxAvailability"])
            if case.get("expectValid", True):
                result = mr.validate_corrected_case_artifacts(
                    case=case_record, fit_manifest=fit,
                    require_authoritative=False)
                self.assertTrue(result["valid"])
                if "expectInputAuthoritative" in case:
                    self.assertEqual(result["inputProvenanceAuthoritative"],
                                     case["expectInputAuthoritative"])
            else:
                with self.assertRaises(ValueError) as ctx:
                    mr.validate_corrected_case_artifacts(
                        case=case_record, fit_manifest=fit,
                        require_authoritative=False)
                for fragment in case.get("errorContains", []):
                    self.assertIn(fragment, str(ctx.exception))

    def test_calibration_after_origin_and_legacy_artifact_rejected(self):
        fit = replay.make_fit_manifest(
            fit_information_cutoff="2026-10-28",
            training_outcome_ids=[],
            training_outcome_date_range={"from": None, "to": None},
            model_version="m1", calibration_version="c1",
            preprocessing_version="p1", feature_version=mf.FEATURE_VERSION,
            fit_type="retrospective_reconstruction",
            inputs=[_record_input("2026-10-27T12:00:00+00:00", revision="fit")],
            artifact_cutoffs={role: "2026-10-28"
                              for role in replay.FIT_ARTIFACT_ROLES},
            calibration_information_cutoff="2026-10-28",
            execution_timestamp="2026-12-21T00:00:00+00:00")
        fit = replay.validate_fit_manifest(fit)
        case_record = _case(
            "2026-10-29", "2026-10-29T12:00:00+00:00", "0022600100", "900100",
            entries=[_record_input("2026-10-28T12:00:00+00:00",
                                   revision="case-input")])
        calibration_after = replay.validate_fit_manifest(replay.make_fit_manifest(
            fit_information_cutoff="2026-10-29T13:00:00+00:00",
            training_outcome_ids=[],
            training_outcome_date_range={"from": None, "to": None},
            model_version="cal", calibration_version="cal",
            preprocessing_version="pre", feature_version=mf.FEATURE_VERSION,
            fit_type="retrospective_reconstruction",
            inputs=[_record_input("2026-10-29T12:30:00+00:00", revision="cal")],
            execution_timestamp="2026-12-21T00:00:00+00:00"))
        with self.assertRaises(ValueError):
            mr.validate_corrected_case_artifacts(
                case=case_record, fit_manifest=fit,
                calibration_manifest=calibration_after)
        legacy = {"artifactContractVersion": "part2-task1-artifact-1",
                  "candidateId": "c", "candidateVersion": "v1",
                  "featureVersion": mf.FEATURE_VERSION,
                  "trainingCutoff": "2026-10-28", "sourceVersions": {},
                  "files": {"payload.json": "x"}, "payload": {}}
        with self.assertRaises(ValueError) as ctx:
            mr.validate_corrected_case_artifacts(
                case=case_record, fit_manifest=legacy)
        self.assertIn("legacy artifact contract version", str(ctx.exception))

    def test_split_predeclaration_weights_and_fold_cutoffs(self):
        expected = self.fixtures["splitManifestCases"]
        self.assertEqual(
            [expected["developmentOriginalWindow"][0],
             expected["developmentExtensionWindow"][1]],
            expected["effectiveDevelopmentWindow"])
        self.assertTrue(expected["developmentDiagnosticOnly"])
        self.assertTrue(expected["developmentNeverUntouchedEvaluation"])
        self.assertEqual(expected["developmentMinimumRepresentedWeeks"], 8)
        self.assertEqual(expected["confirmationWindow"],
                         ["2026-12-16", "2027-01-31"])
        self.assertEqual(expected["untouchedHoldoutWindow"],
                         ["2027-02-01", "2027-03-31"])
        # Build a small 9-week development dataset with one repeated-lead
        # outcome having one leaked origin.
        dates = ["2026-09-20", "2026-10-01", "2026-10-08", "2026-10-15",
                 "2026-10-22", "2026-10-29", "2026-11-05", "2026-11-12",
                 "2026-11-19", "2026-11-26", "2026-12-03", "2026-12-10",
                 "2026-12-15"]
        rows, outcomes, cases = [], {}, []
        for index, day in enumerate(dates, start=1):
            game = f"0022601{index:03d}"
            player = f"7{index:04d}"
            day_date = date.fromisoformat(day)
            known = (day_date + timedelta(days=1)).isoformat() + "T12:00:00+00:00"
            row = _row(player, game, day, pts=10 + index, known_from=known)
            rows.append(row)
            outcomes[mf.outcome_id(day, game, player)] = _outcome(row)
            for offset in (1, 3, 7):
                origin_day = day_date - timedelta(days=offset)
                origin = origin_day.isoformat() + "T12:00:00+00:00"
                entries = None
                if day == "2026-10-29" and origin == self.fixtures[
                        "weightCases"]["leakedOrigin"]:
                    leak = (replay.parse_timestamp(origin)
                            + timedelta(hours=1)).isoformat()
                    entries = [_record_input(
                        leak, revision=f"leak:{day}:{origin}")]
                cases.append(_case(day, origin, game, player, entries=entries,
                                   offset=offset))
        store = mf._c25_engineering_sqlite_fixture_store(rows)
        manifest = mr.build_corrected_split_manifest(
            cases, outcomes, store=store, require_authoritative=True,
            include_membership_entries=True, include_outcome_ids=True,
            validate_each_case=False,
            execution_timestamp="2026-12-21T00:00:00+00:00",
            generated_at_utc="2026-12-21T00:00:00Z")
        self.assertEqual(manifest["splitManifestVersion"],
                         self.contract["constants"]["CORRECTED_SPLIT_MANIFEST_VERSION"])
        pre = manifest["predeclaration"]
        self.assertEqual(pre["developmentExtension"]["effectiveDevelopmentWindow"],
                         {"start": "2026-10-01", "end": "2026-12-15"})
        self.assertTrue(pre["developmentExtension"][
            "retrospectiveDevelopmentDiagnosticOnly"])
        self.assertTrue(pre["developmentExtension"]["eightWeekMinimumMet"])
        self.assertEqual(pre["prospectiveConfirmation"]["window"],
                         {"start": "2026-12-16", "end": "2027-01-31"})
        self.assertTrue(pre["prospectiveConfirmation"]["neverUsedForTuning"])
        self.assertEqual(pre["untouchedHoldout"]["window"],
                         {"start": "2027-02-01", "end": "2027-03-31"})
        self.assertTrue(pre["untouchedHoldout"]["untouched"])
        self.assertFalse(pre["untouchedHoldout"]["consumedForTuning"])
        for fold_block, expected_fold in zip(manifest["rollingFolds"],
                                             expected["rollingFoldWindows"]):
            self.assertEqual(fold_block["fold"], expected_fold["fold"])
            self.assertEqual(fold_block["trainEnd"], expected_fold["trainEnd"])
            self.assertEqual(fold_block["validationStart"],
                             expected_fold["validationStart"])
            self.assertEqual(fold_block["validationEnd"],
                             expected_fold["validationEnd"])
            self.assertTrue(fold_block["historicalReference"])
            self.assertLess(
                replay.parse_timestamp(fold_block["staticFitCutoff"]),
                replay.parse_timestamp(fold_block["earliestValidationOrigin"]))
        fold6 = next(block for block in manifest["rollingFolds"]
                     if block["fold"] == 6)
        self.assertEqual(fold6["staticFitCutoff"],
                         expected["fold6StaticFitCutoff"])
        self.assertEqual(fold6["earliestValidationOrigin"],
                         expected["fold6EarliestOrigin"])
        weight_case = self.fixtures["weightCases"]
        target_oid = next(
            oid for oid, outcome in outcomes.items()
            if outcome["targetDate"] == "2026-10-29")
        entries = [entry for entry in fold6["validation"]["entries"]
                   if entry["outcomeId"] == target_oid]
        self.assertEqual(len(entries), len(weight_case["remainingOrigins"]))
        self.assertEqual(sorted(entry["origin"] for entry in entries),
                         sorted(weight_case["remainingOrigins"]))
        for entry in entries:
            self.assertAlmostEqual(
                entry["weight"], weight_case["expectedWeightPerRemainingOrigin"])
        self.assertAlmostEqual(
            fold6["validation"]["weightSumByOutcome"][target_oid],
            weight_case["expectedOutcomeWeightSum"])
        self.assertTrue(fold6["frozenThresholds"][
            "neverUsesFinalTargetOutcomes"])
        self.assertFalse(
            set(fold6["frozenThresholds"]["sourceOutcomeIds"])
            & {entry["outcomeId"]
               for entry in fold6["validation"]["entries"]})
        self.assertGreaterEqual(len(manifest["refitPeriods"]), 1)
        self.assertTrue(all(block["predeclaredRefitPeriod"]
                            for block in manifest["refitPeriods"]))
        self.assertEqual(expected["realDataAuditReference"][
            "originalDevelopmentRepresentedWeeks"], 7)
        self.assertEqual(expected["realDataAuditReference"][
            "extendedDevelopmentRepresentedWeeks"], 9)
        json.dumps(manifest, allow_nan=False)

    def test_legacy_defaults_unchanged_by_contract(self):
        self.assertEqual(mr.SPLIT_MANIFEST_VERSION,
                         "part2-task1-split-manifest-2")
        self.assertEqual(mf.FEATURE_VERSION, "pit-ml-features-2")
        self.assertEqual(len(mf.FEATURE_COLUMNS), 283)
        self.assertEqual(mr.ARTIFACT_CONTRACT_VERSION,
                         "part2-task1-artifact-2")


if __name__ == "__main__":  # pragma: no cover
    unittest.main()
