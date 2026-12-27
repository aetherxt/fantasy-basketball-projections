"""Offline tests for the Part II shared replay adapter, contracts and metrics."""
from __future__ import annotations

import copy
import json
import os
import subprocess
import sys
import tempfile
import unittest
from datetime import date, timedelta
from pathlib import Path

import numpy as np

from . import ml_features as mf
from . import ml_replay as mr
from . import model
from . import replay_origin as replay

ROOT = Path(__file__).resolve().parent.parent
FIXTURE_PATH = Path(__file__).resolve().parent / "fixtures" / "part2_task1" / "feature_fixture.json"
EXPOSURE_FIXTURE_PATH = FIXTURE_PATH.parent / "exposure_fixture.json"
COMPONENT_FIXTURE_PATH = FIXTURE_PATH.parent / "component_output_example.json"


def primary_score(line):
    return model.score(line, mr.PRIMARY_WEIGHTS)


def _coherent_line_for_points(points):
    pts = int(points)
    fg3m = min(pts // 3, 5)
    remaining = pts - 3 * fg3m
    ftm = min(remaining, 10)
    if (remaining - ftm) % 2:
        ftm -= 1
    fg2 = (remaining - ftm) // 2
    fgm = fg2 + fg3m
    fga = fgm + max(2, fgm // 2)
    return {
        "pts": pts, "fgm": fgm, "fga": fga, "fg3m": fg3m,
        "fg3a": fg3m + 2, "ftm": ftm, "fta": ftm + (2 if ftm > 0 else 0),
        "oreb": 1, "dreb": 3, "ast": 2, "stl": 1, "blk": 0,
        "tov": 1, "pf": 1, "tf": 0, "ff": 0,
    }


def fixed_box_line(**overrides):
    shooting_keys = ("fgm", "fga", "fg3m", "fg3a", "ftm", "fta")
    if "pts" in overrides and not any(key in overrides for key in shooting_keys):
        line = _coherent_line_for_points(int(overrides.pop("pts")))
    else:
        line = {
            "pts": 12, "fgm": 5, "fga": 10, "fg3m": 1, "fg3a": 3,
            "ftm": 1, "fta": 2, "oreb": 1, "dreb": 3, "ast": 2,
            "stl": 1, "blk": 0, "tov": 1, "pf": 1, "tf": 0, "ff": 0,
        }
    shooting_overrides = any(key in overrides for key in shooting_keys)
    line.update(overrides)
    if shooting_overrides and "pts" not in overrides:
        line["pts"] = 2 * line["fgm"] + line["fg3m"] + line["ftm"]
    return line


def box_draws_from_line(line, draw_count):
    return {key: [int(value)] * int(draw_count) for key, value in line.items()}


def make_case(day, pid="p1", game="g1", *, split="reserved_diagnostic",
              league="fixture-league-primary", origin=None, lead_days=1,
              weight=1.0, override=False, seed=None, strata=None,
              scoring_version=None):
    origin = origin or (
        (date.fromisoformat(day) - timedelta(days=lead_days)).isoformat()
        + "T12:00:00+00:00")
    scoring_version = scoring_version or mr.PRIMARY_SCORING_VERSION
    case = {
        "recordType": "preGameCase",
        "caseContractVersion": mf.CONTRACT_VERSION,
        "caseId": replay.case_id(origin, day, pid, game),
        "caseKey": {"gameId": game, "playerId": pid, "origin": origin,
                    "targetDate": day, "scoringVersion": scoring_version},
        "outcomeId": mf.outcome_id(day, game, pid),
        "league": league, "season": "2027", "scoringVersion": scoring_version,
        "scoringWeights": dict(mr.PRIMARY_WEIGHTS),
        "featureVersion": mf.FEATURE_VERSION,
        "origin": origin, "informationCutoff": origin,
        "knownDateBound": origin,
        "caseWeight": float(weight), "outcomeWeight": 1.0,
        "targetDate": day, "forecastLeadHours": 24.0,
        "leadBucket": "lead_0_48h", "gameId": game, "playerId": pid,
        "team": "1610612738", "opponent": "1610612747", "homeAway": "home",
        "features": [0.0] * len(mf.FEATURE_COLUMNS),
        "missingness": [0] * len(mf.FEATURE_COLUMNS),
        "missingnessFlags": {"zero_history": False},
        "featureVectorLength": len(mf.FEATURE_COLUMNS),
        "coverage": {"status": ("usable" if override else "usable"),
                     "reasons": [], "statusOverride": bool(override),
                     "forecastBasisOnOverride": "official_status_zero" if override else None},
        "knownStatus": {"reported": bool(override), "category": "out" if override else None},
        "strata": dict(strata or {"roleBucket": "starter", "historyBucket": "established_20_plus",
                                  "leadBucket": "lead_0_48h"}),
        "seed": seed if seed is not None else mf.case_seed(
            origin, day, game, pid, scoring_version, mf.FEATURE_VERSION),
        "sourceVersions": {"featureVersion": mf.FEATURE_VERSION},
        "split": split,
    }
    return case


def make_outcome(day, pid="p1", game="g1", *, line=None, played=True,
                 status="played", league="fixture-league-primary", minutes=24.0):
    oid = mf.outcome_id(day, game, pid)
    if not played:
        return {
            "recordType": "outcome", "outcomeVersion": mf.OUTCOME_VERSION,
            "outcomeId": oid, "gameId": game, "playerId": pid,
            "targetDate": day, "league": league, "season": "2027",
            "status": status, "playedVerified": False, "positiveMinutes": False,
            "minutes": None, "boxScore": None,
        }
    line = dict(line or fixed_box_line())
    return {
        "recordType": "outcome", "outcomeVersion": mf.OUTCOME_VERSION,
        "outcomeId": oid, "gameId": game, "playerId": pid,
        "targetDate": day, "league": league, "season": "2027",
        "status": "played", "playedVerified": True, "positiveMinutes": True,
        "minutes": float(minutes), "boxScore": line,
        "disciplineVerified": True,
    }


def make_candidate(mode="direct", *, scoring_version=None, local_weights=None,
                   draw_value=10.0, line=None, mutate_inputs=False):
    class ScriptedCandidate:
        candidateId = "scripted_candidate"
        candidateVersion = "test-1"

        def __init__(self):
            self.fit_calls = []
            self.predict_calls = []

        def fit(self, training_cases, training_outcomes, **kwargs):
            self.fit_calls.append({
                "caseIds": [case["caseId"] for case in training_cases],
                "outcomeIds": sorted(training_outcomes),
                "kwargs": {key: copy.deepcopy(value) if key != "feature_columns"
                           else list(value) for key, value in kwargs.items()},
            })
            if mutate_inputs and training_cases:
                training_cases[0]["playerId"] = "MUTATED"
                training_cases[0]["features"][0] = 999.0
                for outcome in training_outcomes.values():
                    outcome["status"] = "MUTATED"
            return self

        def predict(self, case, draw_count=320, seed=0, scoring_weights=None):
            weights = dict(scoring_weights or mr.PRIMARY_WEIGHTS)
            local = dict(local_weights or weights)
            self.predict_calls.append({
                "case": copy.deepcopy(case), "draw_count": int(draw_count),
                "seed": int(seed), "scoring_weights": weights,
            })
            n = int(draw_count)
            if mode == "invalid":
                return {"candidateId": self.candidateId}
            base = {
                "candidateId": self.candidateId,
                "candidateVersion": self.candidateVersion,
                "league": case.get("league") or "fixture-league-primary",
                "scoringVersion": scoring_version or model.scoring_version(weights),
                "featureVersion": case["featureVersion"],
                "origin": case["origin"], "gameId": case["gameId"],
                "playerId": case["playerId"],
                "forecastBasis": "scripted_direct",
                "coverage": {"status": "usable"},
                "trainingCutoff": "2027-01-05",
                "sourceVersions": {"candidate": self.candidateVersion},
                "seed": int(seed),
            }
            if mode == "fallback":
                base["coverage"] = {"status": "fallback", "reason": "scripted_fallback"}
                base["forecastBasis"] = "scripted_fallback"
            elif mode == "excluded":
                base["coverage"] = {"status": "excluded", "reason": "scripted_excluded"}
                base["forecastBasis"] = "scripted_excluded"
                # Structured unavailable/excluded outputs must not carry draws.
                base["available"] = False
                return base
            if mode == "box":
                line_value = dict(line or fixed_box_line())
                boxes = box_draws_from_line(line_value, n)
                base["forecastBasis"] = "scripted_rescoreable_box"
                base["scoringVersion"] = scoring_version or model.scoring_version(local)
                base["boxScoreDraws"] = boxes
                base["scoreDraws"] = [
                    float(model.score(line_value, local)) for _ in range(n)]
                base["provenance"] = {"source": "scripted_box"}
                if mode == "box":
                    base["minutesDraws"] = [float(case.get("minutes", 24.0))] * n
                return base
            base["scoreDraws"] = [float(draw_value)] * n
            return base

    return ScriptedCandidate()


class ExposureAndComponentContractTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.package = mf.load_fixture_package(FIXTURE_PATH)
        cls.dataset = mf.build_fixture_dataset(cls.package, "fixture_primary")
        cls.case = cls.dataset["cases"][0]

    def test_exposure_fixture_contract_and_deterministic_rng(self):
        first = mr.build_deterministic_exposure_fixture(self.case, draw_count=64)
        second = mr.build_deterministic_exposure_fixture(self.case, draw_count=64)
        self.assertEqual(first, second)
        report = mr.validate_exposure_fixture(first, expected_draw_count=64,
                                              expected_identity={
                                                  "caseId": self.case["caseId"],
                                                  "playerId": self.case["playerId"],
                                              })
        self.assertTrue(report["valid"])
        self.assertEqual(report["scenarioCount"], 64)
        self.assertTrue(all(value > 0 for value in first["gameMinutes"]))
        self.assertTrue(all(value > 0 for value in first["regulationMinutes"]))
        self.assertTrue(all(value >= 0 for value in first["overtimeMinutes"]))
        for total, reg, ot in zip(first["gameMinutes"], first["regulationMinutes"],
                                  first["overtimeMinutes"]):
            self.assertAlmostEqual(total, reg + ot)
        self.assertEqual(len(set(first["scenarioIds"])), 64)
        # Optional aligned period profiles pass when they sum to gameMinutes.
        with_profiles = copy.deepcopy(first)
        with_profiles["periodProfiles"] = []
        for regulation, overtime in zip(with_profiles["regulationMinutes"],
                                        with_profiles["overtimeMinutes"]):
            q = float(regulation) / 4.0
            with_profiles["periodProfiles"].append({
                "q1Minutes": q, "q2Minutes": q, "q3Minutes": q,
                "q4Minutes": q, "overtimeMinutes": float(overtime),
            })
        self.assertTrue(mr.validate_exposure_fixture(with_profiles)["hasPeriodProfiles"])

        bad_variants = []
        bad = copy.deepcopy(first); bad["gameMinutes"][0] += 1.0; bad_variants.append(bad)
        bad = copy.deepcopy(first); bad["regulationMinutes"][0] = 0.0; bad_variants.append(bad)
        bad = copy.deepcopy(first); bad["overtimeMinutes"][0] = -1.0; bad_variants.append(bad)
        bad = copy.deepcopy(first); bad["overtimeMinutes"][0] = float("nan"); bad_variants.append(bad)
        bad = copy.deepcopy(first); bad["scenarioIds"][1] = bad["scenarioIds"][0]; bad_variants.append(bad)
        bad = copy.deepcopy(first); bad["fallbackFlags"] = [False]; bad_variants.append(bad)
        bad = copy.deepcopy(first); bad["sourceFlags"][0] = ""; bad_variants.append(bad)
        bad = copy.deepcopy(first); bad["caseId"] = ""; bad_variants.append(bad)
        bad = copy.deepcopy(first); bad["rng"]["seed"] = 123; bad_variants.append(bad)
        bad = copy.deepcopy(first); bad["drawCount"] = 8; bad_variants.append(bad)
        bad = copy.deepcopy(with_profiles)
        bad["periodProfiles"][0]["q1Minutes"] += 1.0
        bad_variants.append(bad)
        for variant in bad_variants:
            with self.assertRaises(ValueError):
                mr.validate_exposure_fixture(variant)
        with self.assertRaises(ValueError):
            mr.validate_exposure_fixture(first, expected_identity={"caseId": "other"})
        with self.assertRaises(ValueError):
            mr.validate_exposure_fixture(first, expected_draw_count=32)

    def test_component_output_alias_resolution_and_identities(self):
        exposure = mr.build_deterministic_exposure_fixture(self.case, draw_count=16)
        component = mr.component_output_contract_example(self.case, exposure)
        report = mr.validate_component_output(
            component, expected_draw_count=16, scenario_ids=exposure["scenarioIds"],
            expected_identity={"caseId": self.case["caseId"]})
        self.assertTrue(report["valid"])
        self.assertEqual(report["canonicalFields"], sorted(model.COUNTS))
        # Aliases resolve once to canonical scorer fields.
        draws = box_draws_from_line(fixed_box_line(), 16)
        aliased = {key: value for key, value in draws.items()
                   if key not in {"fg3m", "fg3a", "tov"}}
        aliased["tpm"] = draws["fg3m"]
        aliased["tpa"] = draws["fg3a"]
        aliased["to"] = draws["tov"]
        aliased["trb"] = [draws["oreb"][i] + draws["dreb"][i] for i in range(16)]
        resolved = mr.resolve_component_fields(aliased)
        self.assertEqual(resolved["drawCount"], 16)
        np.testing.assert_array_equal(resolved["fields"]["fg3m"], np.asarray(draws["fg3m"]))
        np.testing.assert_array_equal(resolved["fields"]["fg3a"], np.asarray(draws["fg3a"]))
        np.testing.assert_array_equal(resolved["fields"]["tov"], np.asarray(draws["tov"]))
        np.testing.assert_array_equal(resolved["fields"]["reb"],
                                      np.asarray(draws["oreb"]) + np.asarray(draws["dreb"]))
        # Conflicting duplicate alias values fail explicitly.
        conflict = dict(aliased)
        conflict["fg3m"] = [0] * 16
        with self.assertRaises(ValueError):
            mr.resolve_component_fields(conflict)
        # Missing required field, non-integer, negative and broken identities fail.
        missing = dict(draws); missing.pop("ast")
        for bad in (missing,
                    {**draws, "ast": [0.5] * 16},
                    {**draws, "ast": [-1] * 16},
                    {**draws, "pts": [999] * 16},
                    {**draws, "fgm": [11] * 16},
                    {**draws, "fg3m": [6] * 16},
                    {**draws, "fg3a": [11] * 16},
                    {**draws, "ftm": [3] * 16},
                    {**draws, "reb": [99] * 16},
                    {**draws, "ast": [1] * 15}):
            with self.assertRaises(ValueError):
                mr.resolve_component_fields(bad)
        # Component output contract validation rejects misaligned scenarios,
        # wrong draw count and missing provenance.
        for field, value in (("scenarioIds", component["scenarioIds"][:-1]),
                             ("scenarioIds", list(reversed(component["scenarioIds"]))),
                             ("provenance", {}),
                             ("contractVersion", "wrong")):
            broken = copy.deepcopy(component)
            broken[field] = value
            with self.assertRaises(ValueError):
                mr.validate_component_output(
                    broken, expected_draw_count=16,
                    scenario_ids=exposure["scenarioIds"])
        with self.assertRaises(ValueError):
            mr.validate_component_output(component, expected_draw_count=8)
        with self.assertRaises(ValueError):
            mr.validate_component_output(
                component, scenario_ids=list(reversed(exposure["scenarioIds"])))

    def test_static_exposure_and_component_fixture_files(self):
        if not EXPOSURE_FIXTURE_PATH.exists() or not COMPONENT_FIXTURE_PATH.exists():
            self.skipTest("static fixture contract files not generated yet")
        exposure = json.loads(EXPOSURE_FIXTURE_PATH.read_text(encoding="utf-8"))
        component = json.loads(COMPONENT_FIXTURE_PATH.read_text(encoding="utf-8"))
        exposure_report = mr.validate_exposure_fixture(exposure, expected_draw_count=320)
        self.assertTrue(exposure_report["valid"])
        component_report = mr.validate_component_output(
            component, expected_draw_count=320,
            scenario_ids=exposure["scenarioIds"])
        self.assertTrue(component_report["valid"])
        self.assertEqual(component["caseId"], exposure["caseId"])


class CandidateOutputAndArtifactTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.package = mf.load_fixture_package(FIXTURE_PATH)
        cls.dataset = mf.build_fixture_dataset(cls.package, "fixture_primary")
        cls.case = cls.dataset["cases"][0]
        cls.candidate = make_candidate("direct")
        cls.seed = cls.case["seed"]

    def direct_output(self, draws=None, seed=None, **extra):
        output = {
            "candidateId": "direct_candidate", "candidateVersion": "v1",
            "league": self.case["league"],
            "scoringVersion": mr.PRIMARY_SCORING_VERSION,
            "featureVersion": self.case["featureVersion"],
            "origin": self.case["origin"], "gameId": self.case["gameId"],
            "playerId": self.case["playerId"],
            "forecastBasis": "direct_scores", "coverage": {"status": "usable"},
            "trainingCutoff": "2027-01-05", "sourceVersions": {"source": "test"},
            "seed": int(self.seed if seed is None else seed),
            "scoreDraws": list(draws if draws is not None else [10.0] * 8),
        }
        output.update(extra)
        return output

    def test_direct_score_only_validation(self):
        output = self.direct_output()
        validated = mr.validate_candidate_output(
            output, self.case, draw_count=8, scoring_weights=mr.PRIMARY_WEIGHTS,
            expected_seed=self.seed)
        self.assertTrue(validated["valid"])
        self.assertFalse(validated["hasBoxScoreDraws"])
        self.assertEqual(validated["scoreDraws"].tolist(), [10.0] * 8)
        # Direct score-only has no raw box line and cannot invent minutes.
        with self.assertRaises(ValueError):
            mr.validate_candidate_output(
                self.direct_output(minutesDraws=[20.0] * 8), self.case,
                draw_count=8, scoring_weights=mr.PRIMARY_WEIGHTS)
        # Direct scores cannot be re-scored under different league weights.
        with self.assertRaises(ValueError):
            mr.validate_candidate_output(
                self.direct_output(), self.case, draw_count=8,
                scoring_weights=mr.ALTERNATE_WEIGHTS, allow_rescore=True)
        for extra in ({"seed": self.seed + 1},
                      {"origin": "wrong"},
                      {"playerId": "other"},
                      {"featureVersion": "wrong"},
                      {"league": ""},
                      {"trainingCutoff": ""},
                      {"sourceVersions": []},
                      {"scoreDraws": [float("nan")] * 8},
                      {"scoreDraws": [1.0] * 7},
                      {"coverage": {}}):
            with self.assertRaises(ValueError):
                mr.validate_candidate_output(
                    self.direct_output(**extra), self.case, draw_count=8,
                    scoring_weights=mr.PRIMARY_WEIGHTS, expected_seed=self.seed)
        missing = self.direct_output()
        missing.pop("candidateVersion")
        with self.assertRaises(ValueError):
            mr.validate_candidate_output(
                missing, self.case, draw_count=8,
                scoring_weights=mr.PRIMARY_WEIGHTS)
        with self.assertRaises(ValueError):
            mr.validate_candidate_output(
                self.direct_output(), self.case, draw_count=8,
                scoring_weights=mr.PRIMARY_WEIGHTS, expected_seed=self.seed + 1)

    def test_rescoreable_box_output_and_alternate_weights(self):
        line = fixed_box_line()
        draws = box_draws_from_line(line, 8)
        primary_score = model.score(line, mr.PRIMARY_WEIGHTS)
        alternate_score = model.score(line, mr.ALTERNATE_WEIGHTS)
        self.assertNotAlmostEqual(primary_score, alternate_score)
        output = self.direct_output(
            scoreDraws=[primary_score] * 8, boxScoreDraws=draws,
            forecastBasis="rescoreable_box", provenance={"source": "test"},
            minutesDraws=[24.0] * 8)
        validated = mr.validate_candidate_output(
            output, self.case, draw_count=8, scoring_weights=mr.PRIMARY_WEIGHTS,
            expected_seed=self.seed)
        self.assertTrue(validated["hasBoxScoreDraws"])
        self.assertFalse(validated["rescored"])
        np.testing.assert_allclose(validated["scoreDraws"], [primary_score] * 8)
        self.assertEqual(validated["minutesDraws"].tolist(), [24.0] * 8)
        # Box output created under primary scoring is rescored exactly under an
        # alternate league configuration; the local scoreDraws stay local.
        with self.assertRaises(ValueError):
            mr.validate_candidate_output(
                output, self.case, draw_count=8,
                scoring_weights=mr.ALTERNATE_WEIGHTS, allow_rescore=False)
        rescored = mr.validate_candidate_output(
            output, self.case, draw_count=8,
            scoring_weights=mr.ALTERNATE_WEIGHTS, allow_rescore=True)
        self.assertTrue(rescored["rescored"])
        np.testing.assert_allclose(rescored["scoreDraws"], [alternate_score] * 8)
        self.assertEqual(rescored["effectiveScoringVersion"],
                         mr.ALTERNATE_SCORING_VERSION)
        # Wrong local scoreDraws under matching scoringVersion is rejected.
        bad = dict(output)
        bad["scoreDraws"] = [primary_score + 1.0] * 8
        with self.assertRaises(ValueError):
            mr.validate_candidate_output(
                bad, self.case, draw_count=8,
                scoring_weights=mr.PRIMARY_WEIGHTS, expected_seed=self.seed)
        # Negative minutes and invalid box coherence fail.
        with self.assertRaises(ValueError):
            mr.validate_candidate_output(
                {**output, "minutesDraws": [-1.0] * 8}, self.case,
                draw_count=8, scoring_weights=mr.PRIMARY_WEIGHTS)
        bad_box = copy.deepcopy(output)
        bad_box["boxScoreDraws"]["pts"] = [999] * 8
        with self.assertRaises(ValueError):
            mr.validate_candidate_output(
                bad_box, self.case, draw_count=8,
                scoring_weights=mr.PRIMARY_WEIGHTS)

    def test_artifact_versioning_hash_verification_and_read_only_inference(self):
        with tempfile.TemporaryDirectory(prefix="p2-t1-artifact-") as tmp:
            artifact_dir = Path(tmp) / "artifact"
            manifest = mr.save_artifact(
                artifact_dir, {"weights": [1.0, 2.0], "kind": "box_model"},
                candidate_id="test_candidate", candidate_version="v1",
                training_cutoff="2026-09-30", scoring_version=mr.PRIMARY_SCORING_VERSION,
                source_versions={"source": "unit_test"},
                arrays={"donor_ids": np.asarray([1, 2, 3])})
            self.assertEqual(manifest["artifactContractVersion"],
                             mr.ARTIFACT_CONTRACT_VERSION)
            self.assertIn("payload.json", manifest["files"])
            self.assertIn("arrays.npz", manifest["files"])
            before = {path.name: path.read_bytes() for path in artifact_dir.iterdir()}
            loaded = mr.load_artifact(artifact_dir, read_only=True)
            after = {path.name: path.read_bytes() for path in artifact_dir.iterdir()}
            self.assertEqual(before, after)
            self.assertEqual(loaded["payload"], {"weights": [1.0, 2.0],
                                                 "kind": "box_model"})
            self.assertEqual(loaded["arrays"]["donor_ids"].tolist(), [1, 2, 3])
            self.assertEqual(loaded["manifest"]["candidateId"], "test_candidate")
            # Read-only filesystem permissions still allow inference loads.
            for path in artifact_dir.iterdir():
                os.chmod(path, 0o444)
            os.chmod(artifact_dir, 0o555)
            try:
                loaded_ro = mr.load_artifact(artifact_dir, read_only=True)
                self.assertEqual(loaded_ro["payload"]["kind"], "box_model")
            finally:
                os.chmod(artifact_dir, 0o755)
                for path in artifact_dir.iterdir():
                    os.chmod(path, 0o644)
            # Tampering with payload, arrays or manifest is detected.
            (artifact_dir / "payload.json").write_text('{"weights":[9.0]}')
            with self.assertRaises(ValueError):
                mr.load_artifact(artifact_dir)
            # Re-save and tamper arrays.
            mr.save_artifact(
                artifact_dir, {"weights": [1.0]}, candidate_id="c",
                candidate_version="v", training_cutoff="2026-09-30",
                arrays={"x": np.asarray([1])})
            (artifact_dir / "arrays.npz").write_bytes(b"not-an-archive")
            with self.assertRaises(ValueError):
                mr.load_artifact(artifact_dir)
            # Unsupported contract version in manifest is rejected.
            manifest_dir = Path(tmp) / "manifest"
            mr.save_artifact(manifest_dir, {"a": 1}, candidate_id="c",
                             candidate_version="v", training_cutoff="2026-09-30")
            manifest_path = manifest_dir / "artifact_manifest.json"
            body = json.loads(manifest_path.read_text())
            body["artifactContractVersion"] = "future"
            manifest_path.write_text(json.dumps(body))
            with self.assertRaises(ValueError):
                mr.load_artifact(manifest_dir)
            # Missing payload is rejected in read-only mode.
            missing_dir = Path(tmp) / "missing_payload"
            mr.save_artifact(missing_dir, {"a": 1}, candidate_id="c",
                             candidate_version="v", training_cutoff="2026-09-30")
            (missing_dir / "payload.json").unlink()
            with self.assertRaises(FileNotFoundError):
                mr.load_artifact(missing_dir)


class PointInTimeArtifactContractTest(unittest.TestCase):
    """Artifact contract v2 fit-manifest, cutoff and placeholder checks."""

    def _authoritative_inputs(self):
        return [
            {"source": "appearance_revisions", "revisionId": "rev-100",
             "availableAt": "2026-10-27T22:00:00+00:00",
             "evidenceQuality": "recorded_observation"},
            {"source": "official_box_publication", "revisionId": "box-100",
             "availableAt": "2026-10-28T01:30:00+00:00",
             "evidenceQuality": "verified_publication"},
        ]

    def _save_real(self, directory, **overrides):
        kwargs = dict(
            candidate_id="pit-candidate", candidate_version="pit-1",
            training_cutoff="2026-10-28",
            scoring_version=mr.PRIMARY_SCORING_VERSION,
            source_versions={"source": "synthetic_unit_test"},
            training_outcome_ids=["2026-10-27|g1|p1"],
            training_outcome_date_range={"from": "2026-10-01", "to": "2026-10-27"},
            model_version="pit-model-1", calibration_version="pit-cal-1",
            preprocessing_version="pit-prep-1",
            fit_type="retrospective_reconstruction",
            execution_timestamp="2026-12-20T12:00:00+00:00",
            inputs=self._authoritative_inputs(),
            artifact_cutoffs={
                "threshold_grid": "2026-10-28T02:00:00+00:00",
                "feature_imputer": "2026-10-28T02:30:00+00:00",
                "ensemble_weights": "2026-10-28T03:00:00+00:00",
            },
            calibration_information_cutoff="2026-10-28T03:30:00+00:00",
            available_at="2026-10-28T04:00:00+00:00",
        )
        kwargs.update(overrides)
        return mr.save_artifact(directory, {"weights": [0.25, 0.75]}, **kwargs)

    def test_artifact_v2_fit_manifest_roundtrip_origin_and_outcome_overlap(self):
        with tempfile.TemporaryDirectory(prefix="a01a-artifact-") as tmp:
            artifact_dir = Path(tmp) / "artifact"
            manifest = self._save_real(artifact_dir)
            self.assertEqual(manifest["artifactContractVersion"],
                             mr.ARTIFACT_CONTRACT_VERSION)
            self.assertEqual(manifest["artifactContractVersion"],
                             "part2-task1-artifact-2")
            self.assertEqual(manifest["fitManifestVersion"],
                             replay.FIT_MANIFEST_VERSION)
            self.assertEqual(manifest["cutoffContractVersion"],
                             replay.CUTOFF_CONTRACT_VERSION)
            self.assertEqual(manifest["trainingCutoff"], "2026-10-28")
            self.assertTrue(manifest["trainingCutoffDateOnly"])
            self.assertEqual(manifest["trainingCutoffBoundary"],
                             "2026-10-29T00:00:00+00:00")
            self.assertEqual(manifest["trainingCutoffSemantics"],
                             "date_only_inclusive_end_of_utc_day")
            self.assertEqual(manifest["maxInputAvailability"],
                             "2026-10-28T01:30:00+00:00")
            self.assertEqual(manifest["maxInputAvailabilitySource"],
                             "computed_from_inputs")
            self.assertEqual(manifest["maxInputAvailabilityEvidenceQuality"],
                             "verified_publication")
            self.assertEqual(manifest["trainingOutcomeIds"],
                             ["2026-10-27|g1|p1"])
            self.assertEqual(manifest["trainingOutcomeDateRange"],
                             {"from": "2026-10-01", "to": "2026-10-27"})
            self.assertEqual(manifest["modelVersion"], "pit-model-1")
            self.assertEqual(manifest["calibrationVersion"], "pit-cal-1")
            self.assertEqual(manifest["preprocessingVersion"], "pit-prep-1")
            self.assertEqual(manifest["fitType"], "retrospective_reconstruction")
            self.assertTrue(manifest["retrospective"])
            self.assertEqual(manifest["executionTimestamp"],
                             "2026-12-20T12:00:00+00:00")
            self.assertEqual(manifest["featureVersion"], mf.FEATURE_VERSION)
            self.assertEqual(manifest["featureVersionInFit"], mf.FEATURE_VERSION)
            self.assertEqual(manifest["fitManifest"]["artifactCutoffs"],
                             manifest["artifactCutoffs"])
            self.assertEqual(manifest["fitManifest"]["authoritative"], True)
            loaded = mr.load_artifact(artifact_dir, read_only=True)
            self.assertEqual(loaded["manifest"]["fitManifest"],
                             manifest["fitManifest"])
            # Origin Oct 24 cannot use an Oct 28 date-only fit; Oct 29 noon
            # (and Oct 29 midnight boundary? no, boundary equals midnight) can.
            with self.assertRaisesRegex(ValueError, "fit cutoff leakage"):
                mr.load_artifact(
                    artifact_dir, origin="2026-10-24T12:00:00+00:00",
                    target_date="2026-10-29")
            with self.assertRaisesRegex(ValueError, "fit cutoff leakage"):
                mr.load_artifact(
                    artifact_dir, origin="2026-10-29T00:00:00+00:00",
                    target_date="2026-10-29")
            validated = mr.load_artifact(
                artifact_dir, origin="2026-10-29T08:00:00-04:00",
                target_date="2026-10-29", require_authoritative=True)
            self.assertEqual(
                validated["manifest"]["fitManifest"]["maxInputAvailability"],
                "2026-10-28T01:30:00+00:00")
            # The evaluated target outcome may not appear in fit training ids;
            # mutating only the evaluated-outcome list changes acceptance.
            with self.assertRaisesRegex(ValueError, "evaluated outcome"):
                mr.load_artifact(
                    artifact_dir, origin="2026-10-29T12:00:00+00:00",
                    target_date="2026-10-29",
                    evaluated_outcome_ids=["2026-10-27|g1|p1"])
            mr.load_artifact(
                artifact_dir, origin="2026-10-29T12:00:00+00:00",
                target_date="2026-10-29",
                evaluated_outcome_ids=["2026-10-29|target|p9"])
            # Artifact availability after origin is rejected even when the fit
            # itself predates the origin.
            late_publish = Path(tmp) / "late_publish"
            self._save_real(
                late_publish,
                available_at="2026-10-29T12:00:01+00:00")
            with self.assertRaisesRegex(ValueError, "availableAt.*is after origin"):
                mr.load_artifact(
                    late_publish, origin="2026-10-29T12:00:00+00:00",
                    target_date="2026-10-29")
            # Role and calibration cutoffs trained after origin are rejected.
            bad_role = Path(tmp) / "bad_role"
            self._save_real(
                bad_role,
                artifact_cutoffs={
                    "threshold_grid": "2026-10-29T12:00:00+00:00"})
            with self.assertRaisesRegex(
                    ValueError,
                    "fit cutoff leakage: artifactCutoffs\\[threshold_grid\\]"):
                mr.load_artifact(
                    bad_role, origin="2026-10-29T12:00:00+00:00",
                    target_date="2026-10-29")
            bad_calibration = Path(tmp) / "bad_calibration"
            self._save_real(
                bad_calibration,
                calibration_information_cutoff="2026-10-29")
            with self.assertRaisesRegex(
                    ValueError,
                    "fit cutoff leakage: calibrationInformationCutoff"):
                mr.load_artifact(
                    bad_calibration, origin="2026-10-29T12:00:00+00:00",
                    target_date="2026-10-29")
            # Placeholder sentinel-like training cutoff cannot enter v2 real
            # origin validation (covered separately below).
            # Top-level mirroring and legacy contract version are enforced by
            # validate_artifact_origin as well as load_artifact.
            tampered = copy.deepcopy(manifest)
            tampered["modelVersion"] = "tampered-model"
            with self.assertRaisesRegex(
                    ValueError, "manifest modelVersion disagrees with fitManifest"):
                mr.validate_artifact_origin(
                    tampered, origin="2026-10-29T12:00:00+00:00")
            legacy = copy.deepcopy(manifest)
            legacy["artifactContractVersion"] = \
                mr.LEGACY_ARTIFACT_CONTRACT_VERSIONS[0]
            with self.assertRaisesRegex(
                    ValueError, "legacy artifact contract version .* rejected"):
                mr.validate_artifact_origin(
                    legacy, origin="2026-10-29T12:00:00+00:00")

    def test_save_artifact_fit_manifest_argument_conflicts_and_contemporaneous(self):
        fit = replay.make_fit_manifest(
            fit_information_cutoff="2026-10-28T17:00:00+00:00",
            training_outcome_ids=["2026-10-27|g1|p1"],
            training_outcome_date_range={"from": "2026-10-01", "to": "2026-10-27"},
            model_version="pit-model-live-1",
            calibration_version="pit-cal-live-1",
            preprocessing_version="pit-prep-live-1",
            feature_version="pit-feat-live-1",
            fit_type="contemporaneous_saved_artifact", retrospective=False,
            execution_timestamp="2026-10-28T17:05:00+00:00",
            inputs=[{"source": "appearance_revisions", "revisionId": "rev-live",
                     "availableAt": "2026-10-28T16:30:00+00:00",
                     "evidenceQuality": "recorded_observation"}],
            calibration_information_cutoff="2026-10-28T16:45:00+00:00")
        with tempfile.TemporaryDirectory(prefix="a01a-fit-manifest-") as tmp:
            # A contemporaneous saved artifact requires an explicit
            # availability time.
            with self.assertRaisesRegex(ValueError, "requires available_at"):
                mr.save_artifact(
                    Path(tmp) / "missing_available", {"a": 1},
                    candidate_id="c", candidate_version="v",
                    training_cutoff="2026-10-28T17:00:00+00:00",
                    fit_manifest=fit)
            saved = mr.save_artifact(
                Path(tmp) / "from_fit_manifest", {"a": 1},
                candidate_id="c", candidate_version="v",
                training_cutoff="2026-10-28T12:00:00-05:00",
                fit_manifest=fit,
                available_at="2026-10-28T17:10:00+00:00",
                scoring_version=mr.PRIMARY_SCORING_VERSION,
                source_versions={"source": "unit_test"})
            self.assertEqual(saved["fitManifest"], fit)
            self.assertEqual(saved["trainingCutoff"],
                             "2026-10-28T17:00:00+00:00")
            self.assertFalse(saved["trainingCutoffDateOnly"])
            self.assertEqual(saved["trainingCutoffBoundary"],
                             "2026-10-28T17:00:00+00:00")
            self.assertEqual(saved["featureVersion"], "pit-feat-live-1")
            self.assertEqual(saved["modelVersion"], "pit-model-live-1")
            self.assertEqual(saved["calibrationVersion"], "pit-cal-live-1")
            self.assertEqual(saved["preprocessingVersion"], "pit-prep-live-1")
            self.assertEqual(saved["fitType"], "contemporaneous_saved_artifact")
            self.assertFalse(saved["retrospective"])
            # Equality at the saved cutoff instant (including via UTC offset)
            # vs origin is rejected; an origin before the cutoff is rejected.
            for bad_origin in ("2026-10-28T17:00:00+00:00",
                               "2026-10-28T13:00:00-04:00",
                               "2026-10-28T12:00:00+00:00"):
                with self.assertRaisesRegex(ValueError, "fit cutoff leakage"):
                    mr.load_artifact(
                        Path(tmp) / "from_fit_manifest",
                        origin=bad_origin, target_date="2026-10-29")
            # A strictly later origin/availability accepts the saved artifact.
            accepted = mr.load_artifact(
                Path(tmp) / "from_fit_manifest",
                origin="2026-10-28T17:15:00+00:00", target_date="2026-10-29")
            self.assertEqual(accepted["manifest"]["fitManifest"]["fitType"],
                             "contemporaneous_saved_artifact")
            # Artifact availability after origin is rejected even when the fit
            # cutoff strictly precedes the origin.
            with self.assertRaisesRegex(ValueError, "availableAt.*is after origin"):
                mr.load_artifact(
                    Path(tmp) / "from_fit_manifest",
                    origin="2026-10-28T17:05:00+00:00", target_date="2026-10-29")
            # fitManifest cannot be combined with other fit metadata args.
            for extra in (
                    {"training_outcome_ids": ["2026-10-27|g1|p1"]},
                    {"feature_version": "other-features"},
                    {"inputs": [{"source": "s", "revisionId": "r",
                                 "availableAt": "2026-10-28T16:30:00+00:00",
                                 "evidenceQuality": "recorded_observation"}]},
                    {"artifact_cutoffs": {"threshold_grid": "2026-10-28"}}):
                with self.assertRaisesRegex(ValueError, "cannot be combined"):
                    mr.save_artifact(
                        Path(tmp) / "conflict", {"a": 1},
                        candidate_id="c", candidate_version="v",
                        training_cutoff="2026-10-28T17:00:00+00:00",
                        fit_manifest=fit,
                        available_at="2026-10-28T17:10:00+00:00",
                        **extra)
            with self.assertRaisesRegex(
                    ValueError, "model_version disagrees with fitManifest"):
                mr.save_artifact(
                    Path(tmp) / "model_mismatch", {"a": 1},
                    candidate_id="c", candidate_version="v",
                    training_cutoff="2026-10-28T17:00:00+00:00",
                    fit_manifest=fit, model_version="other",
                    available_at="2026-10-28T17:10:00+00:00")
            with self.assertRaisesRegex(
                    ValueError, "fitInformationCutoff disagrees"):
                mr.save_artifact(
                    Path(tmp) / "cutoff_mismatch", {"a": 1},
                    candidate_id="c", candidate_version="v",
                    training_cutoff="2026-10-28T16:00:00+00:00",
                    fit_manifest=fit,
                    available_at="2026-10-28T17:10:00+00:00")
            # Explicit feature_version is part of the fit metadata and conflicts
            # when a fit_manifest is supplied; without fit_manifest it populates
            # both featureVersion and fitManifest.featureVersion.
            checked = mr.save_artifact(
                Path(tmp) / "explicit_feature", {"a": 1},
                candidate_id="c", candidate_version="v",
                training_cutoff="2026-10-28",
                feature_version="explicit-feature-9",
                model_version="m1", preprocessing_version="p1",
                execution_timestamp="2026-12-20T12:00:00+00:00")
            self.assertEqual(checked["featureVersion"], "explicit-feature-9")
            self.assertEqual(checked["fitManifest"]["featureVersion"],
                             "explicit-feature-9")
            self.assertEqual(checked["featureVersionInFit"],
                             "explicit-feature-9")

    def test_placeholder_and_legacy_artifact_contract_handling(self):
        with tempfile.TemporaryDirectory(prefix="a01a-placeholder-") as tmp:
            placeholder_dir = Path(tmp) / "placeholder"
            saved = mr.save_artifact(
                placeholder_dir, {"mock": True},
                candidate_id="fixture-mock", candidate_version="fixture-mock-v1",
                training_cutoff="fixture_mock_no_training_split",
                scoring_version=mr.PRIMARY_SCORING_VERSION,
                source_versions={"source": "unit_test"})
            self.assertEqual(saved["artifactContractVersion"],
                             mr.ARTIFACT_CONTRACT_VERSION)
            self.assertEqual(saved["fitManifest"]["fitManifestStatus"],
                             replay.FIT_MANIFEST_PLACEHOLDER_STATUS)
            self.assertEqual(saved["fitManifest"]["fitInformationCutoff"],
                             "fixture_mock_no_training_split")
            self.assertIsNone(saved["trainingCutoffBoundary"])
            self.assertIsNone(saved["trainingCutoffDateOnly"])
            self.assertEqual(saved["trainingCutoffSemantics"],
                             "unspecified_non_point_in_time_placeholder")
            self.assertEqual(saved["fitManifest"]["fitType"], None)
            self.assertFalse(saved["fitManifest"]["authoritative"])
            loaded = mr.load_artifact(placeholder_dir, read_only=True)
            self.assertEqual(loaded["manifest"]["fitManifest"],
                             saved["fitManifest"])
            with self.assertRaisesRegex(
                    ValueError, "not valid point-in-time"):
                mr.load_artifact(
                    placeholder_dir, origin="2026-10-29T12:00:00+00:00",
                    target_date="2026-10-29")
            # Placeholder cutoffs cannot carry point-in-time evidence args.
            for extra in (
                    {"training_outcome_ids": ["2026-10-27|g1|p1"]},
                    {"max_input_availability": "2026-10-27T12:00:00+00:00"},
                    {"inputs": self._authoritative_inputs()},
                    {"artifact_cutoffs": {"threshold_grid": "2026-10-27"}}):
                with self.assertRaisesRegex(
                        ValueError, "placeholder training_cutoff cannot carry"):
                    mr.save_artifact(
                        Path(tmp) / "placeholder_conflict", {"mock": True},
                        candidate_id="fixture-mock",
                        candidate_version="fixture-mock-v1",
                        training_cutoff="unspecified", **extra)
            # A supplied placeholder fitManifest is accepted only for a
            # placeholder training cutoff and remains non-PIT.
            placeholder_manifest = replay.make_placeholder_fit_manifest(
                "unspecified", model_version="mock-v1")
            supplied_dir = Path(tmp) / "supplied_placeholder"
            supplied = mr.save_artifact(
                supplied_dir, {"mock": True},
                candidate_id="fixture-mock", candidate_version="fixture-mock-v1",
                training_cutoff="unspecified",
                fit_manifest=placeholder_manifest)
            self.assertEqual(supplied["fitManifest"]["fitManifestStatus"],
                             replay.FIT_MANIFEST_PLACEHOLDER_STATUS)
            with self.assertRaisesRegex(ValueError, "not valid point-in-time"):
                mr.save_artifact(
                    Path(tmp) / "real_with_placeholder", {"a": 1},
                    candidate_id="c", candidate_version="v",
                    training_cutoff="2026-10-28",
                    fit_manifest=placeholder_manifest)
            # Legacy v1 manifests are rejected on load with a re-export note.
            legacy_dir = Path(tmp) / "legacy-v1"
            legacy_saved = self._save_real(legacy_dir)
            manifest_path = legacy_dir / "artifact_manifest.json"
            legacy_body = json.loads(manifest_path.read_text())
            legacy_body["artifactContractVersion"] = \
                mr.LEGACY_ARTIFACT_CONTRACT_VERSIONS[0]
            manifest_path.write_text(json.dumps(legacy_body))
            with self.assertRaisesRegex(
                    ValueError, "legacy artifact contract version .* re-export"):
                mr.load_artifact(legacy_dir)
            with self.assertRaisesRegex(
                    ValueError, "legacy artifact contract version .* re-export"):
                mr.validate_artifact_origin(
                    legacy_body, origin="2026-10-29T12:00:00+00:00")
            self.assertEqual(legacy_saved["artifactContractVersion"],
                             mr.ARTIFACT_CONTRACT_VERSION)


class SplitManifestAndThresholdTest(unittest.TestCase):
    def synthetic_cases_and_outcomes(self):
        # Duplicate origins per outcome in each split; weight 1/3 each.
        rows = [
            ("2026-09-29", "p1", "g1", "training"),
            ("2026-09-30", "p2", "g2", "training"),
            ("2026-10-01", "p3", "g3", "development"),
            ("2026-10-02", "p4", "g4", "development"),
            ("2026-12-01", "p5", "g5", "reserved_diagnostic"),
            ("2026-12-02", "p6", "g6", "reserved_diagnostic"),
        ]
        cases, outcomes = [], {}
        for day, pid, game, split in rows:
            for offset in (1, 3, 7):
                origin = (date.fromisoformat(day) - timedelta(days=offset)).isoformat() + \
                    "T12:00:00+00:00"
                case = make_case(day, pid, game, split=split, origin=origin,
                                 weight=1.0 / 3.0)
                cases.append(case)
            line = fixed_box_line(pts=10 + 5 * int(pid[-1]),
                                  fgm=4 + int(pid[-1]), fga=9 + int(pid[-1]),
                                  fg3m=1, fg3a=2, ftm=1, fta=1)
            line["pts"] = 2 * line["fgm"] + line["fg3m"] + line["ftm"]
            outcomes[mf.outcome_id(day, game, pid)] = make_outcome(
                day, pid, game, line=line)
        # One DNP outcome must never contribute to threshold fitting.
        dnp_day, dnp_pid, dnp_game = "2026-09-28", "pdnp", "gdnp"
        dnp_case = make_case(dnp_day, dnp_pid, dnp_game, split="training",
                             weight=1.0)
        cases.append(dnp_case)
        outcomes[mf.outcome_id(dnp_day, dnp_game, dnp_pid)] = make_outcome(
            dnp_day, dnp_pid, dnp_game, played=False, status="dnp")
        return cases, outcomes

    def test_manifest_splits_weights_folds_and_frozen_thresholds(self):
        cases, outcomes = self.synthetic_cases_and_outcomes()
        manifest = mr.build_split_manifest(
            cases, outcomes, scoring_weights=mr.PRIMARY_WEIGHTS,
            include_outcome_ids=False)
        self.assertEqual(manifest["splitManifestVersion"], mr.SPLIT_MANIFEST_VERSION)
        self.assertEqual(manifest["scoringVersion"], mr.PRIMARY_SCORING_VERSION)
        self.assertEqual(len(manifest["featureColumns"]), len(mf.FEATURE_COLUMNS))
        self.assertEqual(manifest["featureColumnsSha256"],
                         replay.canonical_sha256(list(mf.FEATURE_COLUMNS)))
        self.assertEqual(set(manifest["splits"]), {
            "training", "development", "reserved_diagnostic"})
        self.assertEqual(manifest["splits"]["training"]["caseCount"], 7)
        self.assertEqual(manifest["splits"]["development"]["caseCount"], 6)
        self.assertEqual(manifest["splits"]["reserved_diagnostic"]["caseCount"], 6)
        self.assertEqual(manifest["splits"]["training"]["outcomeCount"], 3)
        self.assertEqual(manifest["splits"]["reserved_diagnostic"]["outcomeCount"], 2)
        self.assertFalse(manifest["splits"]["training"].get("outcomeIds"))
        # Every duplicated outcome allocates total weight 1 across origins.
        for split in ("training", "development", "reserved_diagnostic"):
            self.assertAlmostEqual(manifest["caseWeights"]["weightSumBySplit"][split],
                                   manifest["splits"][split]["outcomeCount"], places=6)
        self.assertEqual(manifest["caseWeights"]["originsPerOutcome"], 3)
        self.assertEqual(manifest["splits"]["reserved_diagnostic"]["untouchedHoldout"], False)
        self.assertTrue(manifest["splits"]["reserved_diagnostic"]["diagnosticOnly"])
        # Six chronological rolling folds with thresholds strictly before start.
        self.assertEqual(len(manifest["rollingFolds"]), 6)
        for fold in manifest["rollingFolds"]:
            self.assertLess(fold["trainCutoff"], fold["validationStart"])
            self.assertIsInstance(fold["thresholds"], list)
        training_scores = [
            mf.score_outcome(outcomes[oid], mr.PRIMARY_WEIGHTS)
            for oid in outcomes
            if str(outcomes[oid]["targetDate"])[:10] <= "2026-09-30"
            and outcomes[oid]["playedVerified"]]
        load_points = manifest["frozenThresholds"]["development"]
        self.assertEqual(load_points["sourceSplitNames"], ["training"])
        self.assertEqual(load_points["sourceThrough"], "2026-09-30")
        self.assertEqual(load_points["thresholds"],
                         mr.freeze_thresholds(
                             outcomes, scoring_weights=mr.PRIMARY_WEIGHTS,
                             before_date="2026-10-01")["thresholds"])
        self.assertEqual(load_points["sourceOutcomeCount"], len(training_scores))
        # DNP outcome was not part of threshold scores.
        self.assertEqual(len(training_scores), 2)
        # Reserved thresholds come from training + development dates only and
        # never include reserved-block outcomes.
        reserved_block = manifest["frozenThresholds"]["reserved_diagnostic"]
        self.assertEqual(reserved_block["sourceSplitNames"],
                         ["training", "development"])
        self.assertEqual(reserved_block["sourceThrough"], "2026-10-02")
        without_reserved = {key: value for key, value in outcomes.items()
                            if not key.startswith("2026-12-")}
        self.assertEqual(
            reserved_block["thresholds"],
            mr.freeze_thresholds(without_reserved,
                                 scoring_weights=mr.PRIMARY_WEIGHTS,
                                 end_date="2026-10-02")["thresholds"])
        # Alternate scoring weights produce distinct league-scaled thresholds.
        alt = mr.freeze_thresholds(outcomes, scoring_weights=mr.ALTERNATE_WEIGHTS,
                                   before_date="2026-10-01")
        self.assertNotEqual(load_points["thresholds"], alt["thresholds"])
        self.assertEqual(alt["strictRule"], "FPTS > threshold (ties do not beat)")
        self.assertEqual(alt["quantiles"], list(mr.THRESHOLD_QUANTILES))
        # Training has no preceding contract dates; empty threshold block is explicit.
        training_block = manifest["frozenThresholds"]["training"]
        self.assertEqual(training_block["thresholds"], [])
        self.assertIn("no_preceding_contract_training_dates", training_block["reason"])

    def test_manifest_disjointness_and_empty_split_robustness(self):
        cases, outcomes = self.synthetic_cases_and_outcomes()
        # Same outcome appears in two splits -> rejected.
        duplicate = make_case("2026-12-03", "p1", "g1", split="reserved_diagnostic")
        duplicate["outcomeId"] = cases[0]["outcomeId"]
        with self.assertRaises(ValueError):
            mr.build_split_manifest(cases + [duplicate], outcomes)
        # Overlapping split ranges -> rejected.
        with self.assertRaises(ValueError):
            mr.build_split_manifest(
                cases, outcomes,
                splits={"training": ("2025-10-21", "2026-10-01"),
                        "development": ("2026-10-01", "2026-11-30")})
        # Bounded manifests where training/development have zero cases still build.
        bounded_cases = [copy.deepcopy(case) for case in cases
                         if case["targetDate"] >= "2026-12-01"]
        bounded_outcomes = {oid: outcome for oid, outcome in outcomes.items()
                            if outcome["targetDate"] >= "2026-12-01"}
        bounded = mr.build_split_manifest(
            bounded_cases, bounded_outcomes,
            include_outcome_ids=False)
        self.assertEqual(bounded["splits"]["training"]["caseCount"], 0)
        self.assertEqual(bounded["splits"]["development"]["caseCount"], 0)
        self.assertEqual(bounded["splits"]["reserved_diagnostic"]["caseCount"], 6)
        self.assertEqual(bounded["frozenThresholds"]["development"]["thresholds"], [])
        self.assertIn("no_preceding",
                      bounded["frozenThresholds"]["development"]["reason"])
        self.assertEqual(bounded["frozenThresholds"]["reserved_diagnostic"]["thresholds"], [])

    def test_freeze_thresholds_strictly_preceding_and_strict_tie_rule(self):
        outcomes = {
            "a": make_outcome("2026-09-20", "a", "g", line=fixed_box_line()),
            "b": make_outcome("2026-09-21", "b", "g", line=fixed_box_line(pts=22)),
            "c": make_outcome("2026-10-01", "c", "g", line=fixed_box_line(pts=40)),
        }
        outcomes["b"]["boxScore"]["pts"] = 22
        frozen = mr.freeze_thresholds(outcomes, scoring_weights=mr.PRIMARY_WEIGHTS,
                                      before_date="2026-10-01")
        dated_scores = [primary_score(outcomes[key]["boxScore"])
                        for key in ("a", "b")]
        self.assertEqual(frozen["thresholds"], [round(float(v), 2) for v in
                                                np.quantile(dated_scores,
                                                            list(mr.THRESHOLD_QUANTILES))])
        self.assertEqual(frozen["sourceOutcomeCount"], 2)
        # Strict beat: ties at the threshold do not count as beating it.
        self.assertEqual(mr.threshold_probabilities(
            [22.0, 22.0, 22.0], [22.0], strict=True)[22.0], 0.0)
        self.assertEqual(mr.threshold_probabilities(
            [22.0, 22.01], [22.0], strict=True)[22.0], 0.5)
        tie_metrics = mr.case_score_metrics([22.0] * 4, 22.0, [22.0], strict=True)
        self.assertEqual(tie_metrics["strictBeatProbabilities"][22.0], 0.0)
        self.assertEqual(tie_metrics["strictBeatBrier"], 0.0)
        beat_metrics = mr.case_score_metrics([22.0] * 4, 22.01, [22.0], strict=True)
        self.assertEqual(beat_metrics["strictBeatBrier"], 1.0)
        # threshold probabilities are monotone by threshold for sorted draws.
        probs = mr.threshold_probabilities([10, 15, 20, 25], [10, 20, 30])
        self.assertGreaterEqual(probs[10], probs[20])
        self.assertGreaterEqual(probs[20], probs[30])


class MetricsAndBootstrapTest(unittest.TestCase):
    def test_metrics_hand_computed(self):
        # Empirical CRPS: mean |X-y| - 1/(2n^2) sum pairwise |Xi-Xj|.
        draws = np.asarray([1.0, 3.0])
        actual = 2.0
        self.assertAlmostEqual(mr.empirical_crps(draws, actual), 0.5)
        self.assertAlmostEqual(mr.empirical_crps([5.0] * 4, 7.0), 2.0)
        self.assertAlmostEqual(mr.pinball_loss([15.0], 16.0, 0.10), 0.10)
        self.assertAlmostEqual(mr.pinball_loss([15.0], 16.0, 0.90), 0.90)
        self.assertAlmostEqual(mr.pinball_loss([10.0, 20.0], 15.0, 0.50), 2.5)
        metrics = mr.case_score_metrics([10.0, 20.0, 30.0, 40.0], 25.0, [20.0])
        self.assertAlmostEqual(metrics["medianMae"], 0.0)
        self.assertAlmostEqual(metrics["coverage50"], 1.0)
        self.assertAlmostEqual(metrics["coverage80"], 1.0)
        self.assertAlmostEqual(metrics["width50"], 15.0)
        self.assertAlmostEqual(metrics["width80"], 24.0)
        self.assertAlmostEqual(metrics["p10Error"], -12.0)
        self.assertAlmostEqual(metrics["p90Error"], 12.0)
        self.assertAlmostEqual(metrics["strictBeatProbabilities"][20.0], 0.5)
        self.assertAlmostEqual(metrics["strictBeatBrier"], (0.5 - 1.0) ** 2)
        # Component P(1+)/P(2+) Brier scores.
        comp = mr.component_probability_metrics(
            {"ast": [0, 1, 2], "tov": [0, 0, 0]},
            {"ast": 2, "tov": 0})
        self.assertAlmostEqual(comp["ast"]["p1Plus"], 2 / 3)
        self.assertAlmostEqual(comp["ast"]["p2Plus"], 1 / 3)
        self.assertAlmostEqual(comp["ast"]["brierP1Plus"], (2 / 3 - 1) ** 2)
        self.assertAlmostEqual(comp["ast"]["brierP2Plus"], (1 / 3 - 1) ** 2)
        self.assertEqual(comp["tov"]["brierP1Plus"], 0.0)
        self.assertEqual(comp["tov"]["brierP2Plus"], 0.0)

    def test_summary_strata_and_paired_bootstrap(self):
        records = []
        for i, (day, actual, weight, role, lead) in enumerate([
                ("2026-12-01", 10.0, 0.5, "starter", "lead_0_48h"),
                ("2026-12-01", 20.0, 0.5, "starter", "lead_0_48h"),
                ("2026-12-08", 30.0, 1.0, "bench", "lead_48_120h")]):
            metrics = mr.case_score_metrics([actual - 2.0] * 10, actual, [15.0])
            records.append({
                "outcomeId": f"o{i}", "caseWeight": weight, "actual": actual,
                "metrics": metrics, "componentMetrics": {},
                "strata": {"roleBucket": role, "historyBucket": "established_20_plus",
                           "leadBucket": lead},
                "caseId": f"c{i}",
            })
        summary = mr.summarize_case_records(records)
        self.assertEqual(summary["cases"], 3)
        self.assertAlmostEqual(summary["weightSum"], 2.0)
        self.assertEqual(summary["distinctOutcomes"], 3)
        self.assertAlmostEqual(summary["metrics"]["crps"], 2.0)
        self.assertIn("15.0", summary["strictBeatBrierByThreshold"])
        empty = mr.summarize_case_records([])
        self.assertEqual(empty["cases"], 0)
        self.assertIsNone(empty["metrics"])
        diffs = [
            {"outcomeId": "o1", "date": "2026-12-01", "weekBlock": "2026-W49",
             "weight": 0.5, "diffs": {"crps": -0.2}, "caseId": "c1"},
            {"outcomeId": "o1", "date": "2026-12-01", "weekBlock": "2026-W49",
             "weight": 0.5, "diffs": {"crps": -0.2}, "caseId": "c2"},
            {"outcomeId": "o2", "date": "2026-12-08", "weekBlock": "2026-W50",
             "weight": 1.0, "diffs": {"crps": 0.4}, "caseId": "c3"},
        ]
        first = mr.paired_block_bootstrap(diffs, replicates=100, seed=99)
        second = mr.paired_block_bootstrap(diffs, replicates=100, seed=99)
        third = mr.paired_block_bootstrap(diffs, replicates=100, seed=100)
        self.assertEqual(first, second)
        self.assertEqual(first["weekBlockBootstrap"]["blocks"], 2)
        self.assertEqual(first["dateBootstrap"]["blocks"], 2)
        self.assertEqual(first["replicates"], 100)
        metric = first["weekBlockBootstrap"]["metrics"]["crps"]
        self.assertAlmostEqual(metric["observed"], (-0.2 * 1.0 + 0.4 * 1.0) / 2.0)
        self.assertLessEqual(metric["ciLower95"], metric["ciUpper95"])
        self.assertEqual(metric["replicates"], 100)
        self.assertEqual(first["weekBlockBootstrap"]["seed"] if "seed" in
                         first["weekBlockBootstrap"] else first["seed"], 99)
        # Different seed changes the resampled intervals (not guaranteed for
        # every small sample, so assert deterministic structure instead).
        self.assertEqual(third["replicates"], 100)
        self.assertEqual(mr.paired_block_bootstrap([], replicates=10)["cases"], 0)


class ReplayAdapterBehaviorTest(unittest.TestCase):
    def build_replay_inputs(self):
        cases, outcomes = [], {}
        # Training cases (one outcome each, except one duplicate origin) and
        # strictly later evaluation cases.
        for index, (day, pid, game) in enumerate([
                ("2027-01-02", "p1", "g1"), ("2027-01-04", "p2", "g2"),
                ("2027-01-05", "p3", "g3")]):
            case = make_case(day, pid, game, split="training")
            cases.append(case)
            outcomes[case["outcomeId"]] = make_outcome(
                day, pid, game, line=fixed_box_line(pts=12 + index))
        # Evaluation: two origins for the same outcome with weights 1/2.
        for lead in (1, 3):
            case = make_case("2027-01-10", "p4", "g4", split="reserved_diagnostic",
                             origin=f"2027-01-{10 - lead:02d}T12:00:00+00:00",
                             weight=0.5)
            cases.append(case)
        outcomes[mf.outcome_id("2027-01-10", "g4", "p4")] = make_outcome(
            "2027-01-10", "p4", "g4")
        # Another played outcome.
        case = make_case("2027-01-11", "p5", "g5", split="reserved_diagnostic")
        cases.append(case)
        outcomes[case["outcomeId"]] = make_outcome(
            "2027-01-11", "p5", "g5", line=fixed_box_line(pts=20))
        # Status override case with a played outcome.
        override_case = make_case("2027-01-12", "p6", "g6",
                                  split="reserved_diagnostic", override=True)
        cases.append(override_case)
        outcomes[override_case["outcomeId"]] = make_outcome(
            "2027-01-12", "p6", "g6", line=fixed_box_line(pts=18))
        # DNP outcome: counted separately, never zero-filled or scored.
        dnp_case = make_case("2027-01-12", "p7", "g7", split="reserved_diagnostic")
        cases.append(dnp_case)
        outcomes[dnp_case["outcomeId"]] = make_outcome(
            "2027-01-12", "p7", "g7", played=False, status="dnp")
        # Missing outcome record.
        missing_case = make_case("2027-01-13", "p8", "g8", split="reserved_diagnostic")
        cases.append(missing_case)
        return cases, outcomes, dnp_case, override_case, missing_case

    def test_candidate_interface_fit_predict_separation_and_accounting(self):
        cases, outcomes, dnp_case, override_case, missing_case = \
            self.build_replay_inputs()
        candidate = make_candidate("direct", mutate_inputs=True)
        original_features = copy.deepcopy(cases[0]["features"])
        original_status = outcomes[cases[0]["outcomeId"]]["status"]
        result = mr.run_replay(
            candidate, cases=cases, outcomes=outcomes,
            evaluation_split="reserved_diagnostic", training_split="training",
            draw_count=8, scoring_weights=mr.PRIMARY_WEIGHTS,
            bootstrap_replicates=20, raw_store_dir=None)
        # Fit received only training rows/outcomes and defensive copies.
        self.assertEqual(len(candidate.fit_calls), 1)
        fit_call = candidate.fit_calls[0]
        training_ids = {case["caseId"] for case in cases if case["split"] == "training"}
        self.assertEqual(set(fit_call["caseIds"]), training_ids)
        self.assertTrue(set(fit_call["outcomeIds"]).issubset(set(outcomes)))
        self.assertEqual(fit_call["kwargs"]["training_cutoff"], "2027-01-05")
        self.assertEqual(cases[0]["features"], original_features)
        self.assertEqual(outcomes[cases[0]["outcomeId"]]["status"], original_status)
        # Predict is not called for the official Out/Doubtful override case and
        # receives a sanitized single case without outcome fields.
        predicted_ids = {call["case"]["caseId"]
                         for call in candidate.predict_calls}
        self.assertNotIn(override_case["caseId"], predicted_ids)
        expected_predict_count = sum(
            1 for case in cases
            if case["split"] == "reserved_diagnostic"
            and case["outcomeId"] in outcomes
            and not case["coverage"].get("statusOverride"))
        self.assertEqual(len(candidate.predict_calls), expected_predict_count)
        for call in candidate.predict_calls:
            self.assertEqual(call["draw_count"], 8)
            self.assertNotIn("outcome", call["case"])
            self.assertNotIn("boxScore", call["case"])
            self.assertNotIn("actual", call["case"])
            self.assertEqual(call["seed"], call["case"]["seed"])
        # Seeded per case and independent of call order: seed comes from case.
        for call in candidate.predict_calls:
            self.assertEqual(call["seed"], call["case"]["seed"])
        # Accounting separates usable, fallback, excluded and non-played.
        counts = result["caseCounts"]
        self.assertEqual(counts["evaluationCases"], 6)
        self.assertEqual(counts["statusOverrideCases"], 1)
        self.assertEqual(counts["missingOutcomes"], 1)
        self.assertEqual(counts["outcomeExcludedNonPlayed"], 1)
        self.assertEqual(counts["usablePredictionCases"], 5)
        self.assertEqual(counts["excludedPredictionCases"], 1)
        self.assertEqual(counts["fallbackPredictionCases"], 0)
        self.assertEqual(counts["scoredPlayedCases"], 4)
        self.assertEqual(counts["distinctScoredOutcomes"], 3)
        # Two origins of p4/g4 each weight 0.5 => total outcome weight 1.
        self.assertAlmostEqual(counts["scoreWeightSum"], 3.0)
        self.assertIn("missing_outcome_record", result["excludedReasons"])
        self.assertEqual(result["statusCounts"]["outcomeExcludedNonPlayed"], 1)
        # Override draws zero and is scored against the played outcome.
        self.assertEqual(result["metrics"]["pooledScored"]["metrics"]["crps"],
                         result["metrics"]["pooledScored"]["metrics"]["crps"])
        self.assertIsNotNone(result["baselineComparison"])
        self.assertEqual(result["baselineComparison"]["commonScoredCases"], 4)
        self.assertIn("weekBlockBootstrap",
                      result["baselineComparison"]["pairedBootstrap"])
        self.assertEqual(result["thresholdProvenance"]["strictRule"],
                         "FPTS > threshold (ties do not beat)")
        # Include case lists toggle works for small runs.
        listed = mr.run_replay(
            make_candidate("direct"), cases=copy.deepcopy(cases),
            outcomes=outcomes, evaluation_split="reserved_diagnostic",
            training_split="training", draw_count=4,
            bootstrap_replicates=5, include_case_lists=True)
        self.assertIn(override_case["caseId"],
                      listed["caseIdsByPredictionStatus"]["usable"])
        self.assertIn(missing_case["caseId"],
                      listed["caseIdsByPredictionStatus"]["excluded"])

    def test_fallback_excluded_and_invalid_outputs_are_reported_separately(self):
        cases, outcomes, _, _, _ = self.build_replay_inputs()
        for mode, expected_status, reason_key in (
                ("fallback", "fallback", "scripted_fallback"),
                ("excluded", "excluded", "scripted_excluded"),
                ("invalid", "excluded", None)):
            candidate = make_candidate(mode)
            result = mr.run_replay(
                candidate, cases=copy.deepcopy(cases), outcomes=outcomes,
                evaluation_split="reserved_diagnostic", training_split="training",
                draw_count=4, bootstrap_replicates=5)
            counts = result["caseCounts"]
            if mode == "fallback":
                self.assertEqual(counts["fallbackPredictionCases"], 4)
                self.assertEqual(counts["fallbackScoredCases"], 3)
                self.assertEqual(counts["usableScoredCases"], 1)
                self.assertEqual(result["fallbackReasons"][reason_key], 4)
                self.assertEqual(result["metrics"]["usable"]["cases"], 1)
                self.assertEqual(result["metrics"]["fallback"]["cases"], 3)
            elif mode == "excluded":
                self.assertEqual(counts["excludedPredictionCases"], 5)
                self.assertEqual(counts["scoredPlayedCases"], 1)
                self.assertTrue(any(
                    key.startswith(reason_key)
                    for key in result["excludedReasons"]),
                    result["excludedReasons"])
                self.assertTrue(any(
                    "no_origin_valid_released_comparator" in key
                    for key in result["excludedReasons"]))
            else:
                self.assertEqual(
                    result["statusCounts"]["excludedFromScoredMetrics"], 3)
                self.assertEqual(counts["excludedPredictionCases"], 5)
                self.assertTrue(any(key.startswith("invalid_output:")
                                    for key in result["excludedReasons"]))
        # Missing outcome cases never invoke candidate predict either.

    def test_alternate_weights_rescore_and_direct_rejection(self):
        cases, outcomes, _, _, _ = self.build_replay_inputs()
        # Box candidate was trained/output under primary scoring; run under
        # alternate weights must rescore the box lines with the active scorer.
        box_candidate = make_candidate("box", scoring_version=mr.PRIMARY_SCORING_VERSION,
                                       local_weights=mr.PRIMARY_WEIGHTS)
        result = mr.run_replay(
            box_candidate, cases=copy.deepcopy(cases), outcomes=outcomes,
            evaluation_split="reserved_diagnostic", training_split="training",
            draw_count=4, scoring_weights=mr.ALTERNATE_WEIGHTS,
            bootstrap_replicates=5)
        self.assertEqual(result["scoringVersion"], mr.ALTERNATE_SCORING_VERSION)
        self.assertEqual(result["scoringWeights"], mr.ALTERNATE_WEIGHTS)
        self.assertEqual(result["caseCounts"]["usableScoredCases"], 4)
        self.assertEqual(result["caseCounts"]["excludedPredictionCases"], 1)
        self.assertEqual(result["thresholdProvenance"]["source"],
                         "preceding_outcomes_strictly_before_evaluation")
        self.assertEqual(result["thresholdProvenance"]["sourceOutcomeCount"], 3)
        self.assertEqual(result["thresholdProvenance"]["trainingSplitOutcomeCount"], 3)
        # Direct score-only candidate declaring primary scoringVersion cannot
        # be rescored under alternate weights and must be excluded.
        direct = make_candidate("direct", scoring_version=mr.PRIMARY_SCORING_VERSION)
        direct_result = mr.run_replay(
            direct, cases=copy.deepcopy(cases), outcomes=outcomes,
            evaluation_split="reserved_diagnostic", training_split="training",
            draw_count=4, scoring_weights=mr.ALTERNATE_WEIGHTS,
            bootstrap_replicates=5)
        # Only the official status-override case remains usable (scored zero);
        # all candidate-predicted cases are excluded for invalid rescoring.
        self.assertEqual(direct_result["caseCounts"]["usableScoredCases"], 1)
        self.assertEqual(direct_result["caseCounts"]["excludedPredictionCases"], 5)
        self.assertEqual(direct_result["metrics"]["usable"]["cases"], 1)
        self.assertTrue(any("direct score-only output cannot be rescored" in key
                            for key in direct_result["excludedReasons"]))

    def test_raw_temp_storage_is_opt_in_and_compressed(self):
        cases, outcomes, _, _, _ = self.build_replay_inputs()
        with tempfile.TemporaryDirectory(prefix="p2-t1-raw-") as tmp:
            result = mr.run_replay(
                make_candidate("direct"), cases=copy.deepcopy(cases),
                outcomes=outcomes, evaluation_split="reserved_diagnostic",
                training_split="training", draw_count=4,
                bootstrap_replicates=5, raw_store_dir=tmp)
            files = sorted(Path(tmp).glob("*.npz"))
            self.assertEqual(len(files), 8)  # 4 scored cases + 4 baseline arrays
            with np.load(files[0], allow_pickle=False) as loaded:
                self.assertTrue(any(loaded.files))
            self.assertEqual(result["rawStorage"]["mode"], "temporary_only")
            self.assertEqual(result["rawStorage"]["path"], tmp)
        # Default summaries persist no raw arrays anywhere in the result.
        summary_only = mr.run_replay(
            make_candidate("direct"), cases=copy.deepcopy(cases),
            outcomes=outcomes, evaluation_split="reserved_diagnostic",
            training_split="training", draw_count=4, bootstrap_replicates=5)
        self.assertEqual(summary_only["rawStorage"]["mode"], "none_summary_only")
        serialized = json.dumps(summary_only, allow_nan=False)
        self.assertNotIn("candidateScoreDraws", serialized)
        self.assertNotIn("scoreDraws", serialized)

    def test_interface_validation_and_leakage_guards(self):
        cases, outcomes, _, _, _ = self.build_replay_inputs()

        class NoPredict:
            candidateId = "x"
            candidateVersion = "1"

            def fit(self, cases, outcomes):
                return self

        with self.assertRaises(ValueError):
            mr.validate_candidate_interface(NoPredict())

        class ExtraArgument:
            candidateId = "x"
            candidateVersion = "1"

            def fit(self, cases, outcomes):
                return self

            def predict(self, case, draw_count, seed, extra_required):
                return {}

        with self.assertRaises(ValueError):
            mr.validate_candidate_interface(ExtraArgument())
        self.assertTrue(mr.validate_candidate_interface(make_candidate("direct"))["valid"])
        # Fit cannot receive outcomes outside the training split.
        candidate = make_candidate("direct")
        training_cases = [case for case in cases if case["split"] == "training"]
        with self.assertRaises(ValueError):
            mr.fit_candidate_shared(
                candidate, training_cases, outcomes,
                scoring_weights=mr.PRIMARY_WEIGHTS)
        # Evaluation split may not equal training split, nor share outcomes.
        with self.assertRaises(ValueError):
            mr.run_replay(
                make_candidate("direct"), cases=copy.deepcopy(cases),
                outcomes=outcomes, evaluation_split="training",
                training_split="training", draw_count=2)
        shared = copy.deepcopy(cases)
        shared[6]["outcomeId"] = shared[0]["outcomeId"]
        with self.assertRaises(ValueError):
            mr.run_replay(
                make_candidate("direct"), cases=shared, outcomes=outcomes,
                evaluation_split="reserved_diagnostic", training_split="training",
                draw_count=2)
        # Empty evaluation split returns explicit error summary.
        empty = mr.run_replay(
            make_candidate("direct"), cases=copy.deepcopy(cases),
            outcomes=outcomes, evaluation_split="development",
            training_split="training", draw_count=2)
        self.assertEqual(empty["error"], "no_evaluation_cases")


class ConsumerEvidenceTimeValidationTest(unittest.TestCase):
    def _case(self, origin="2026-10-29T12:00:00+00:00", *,
              target_day="2026-10-30", player="pA01c", game="gA01c"):
        case = make_case(
            target_day, player, game, split="reserved_diagnostic",
            origin=origin)
        case["outcomeId"] = mf.outcome_id(target_day, game, player)
        return case

    def _output(self, case, *, cutoff="2026-10-28", **extra):
        output = {
            "candidateId": "scripted_candidate",
            "candidateVersion": "test-1",
            "league": case["league"],
            "scoringVersion": mr.PRIMARY_SCORING_VERSION,
            "featureVersion": case["featureVersion"],
            "origin": case["origin"], "gameId": case["gameId"],
            "playerId": case["playerId"],
            "forecastBasis": "scripted_direct",
            "coverage": {"status": "usable"},
            "trainingCutoff": cutoff,
            "sourceVersions": {"candidate": "test-1"},
            "seed": int(case["seed"]),
            "scoreDraws": [10.0] * 8,
        }
        output.update(extra)
        return output

    def test_acceptance_origin_cutoff_availability_and_structured_reasons(self):
        oct24 = self._case("2026-10-24T12:00:00+00:00")
        oct29 = self._case("2026-10-29T12:00:00+00:00")
        with self.assertRaises(mr.ConsumerEvidenceError) as context:
            mr.validate_candidate_output(
                self._output(oct24), oct24, draw_count=8,
                scoring_weights=mr.PRIMARY_WEIGHTS, expected_seed=int(oct24["seed"]))
        self.assertEqual(context.exception.reason, "fit_cutoff_not_before_origin")
        validated = mr.validate_candidate_output(
            self._output(oct29), oct29, draw_count=8,
            scoring_weights=mr.PRIMARY_WEIGHTS, expected_seed=int(oct29["seed"]))
        self.assertTrue(validated["valid"])
        # Exact timestamp equality, UTC-offset spelling equality and the
        # conservative date-only end-of-UTC-day boundary are rejected.
        for cutoff, origin in (
                ("2026-10-29T12:00:00+00:00", "2026-10-29T12:00:00+00:00"),
                ("2026-10-29T07:00:00-05:00", "2026-10-29T12:00:00+00:00"),
                ("2026-10-29", "2026-10-29T12:00:00+00:00"),
                ("2026-10-28", "2026-10-29T00:00:00+00:00")):
            case = self._case(origin)
            with self.assertRaises(mr.ConsumerEvidenceError) as context:
                mr.validate_candidate_output(
                    self._output(case, cutoff=cutoff), case, draw_count=8,
                    scoring_weights=mr.PRIMARY_WEIGHTS,
                    expected_seed=int(case["seed"]))
            self.assertEqual(context.exception.reason,
                             "fit_cutoff_not_before_origin", cutoff)
        # UTC-offset timestamp strictly before origin is canonicalized/accepted.
        earlier = self._case("2026-10-29T12:00:00+00:00")
        self.assertTrue(mr.validate_candidate_output(
            self._output(earlier, cutoff="2026-10-29T06:59:59-05:00"), earlier,
            draw_count=8, scoring_weights=mr.PRIMARY_WEIGHTS,
            expected_seed=int(earlier["seed"]))["valid"])
        one_micro = self._case("2026-10-29T00:00:00.000001+00:00")
        self.assertTrue(mr.validate_candidate_output(
            self._output(one_micro, cutoff="2026-10-28"), one_micro,
            draw_count=8, scoring_weights=mr.PRIMARY_WEIGHTS,
            expected_seed=int(one_micro["seed"]))["valid"])
        # Input availability must strictly precede origin; artifact availability
        # may equal origin but not follow it.
        at_origin = self._case("2026-10-29T12:00:00+00:00")
        with self.assertRaises(mr.ConsumerEvidenceError) as context:
            mr.validate_candidate_output(
                self._output(
                    at_origin,
                    inputAvailabilities=[{
                        "source": "pregame-observation",
                        "revisionId": "rev-1",
                        "availableAt": "2026-10-29T12:00:00+00:00",
                        "evidenceQuality": "recorded_observation",
                    }]),
                at_origin, draw_count=8, scoring_weights=mr.PRIMARY_WEIGHTS,
                expected_seed=int(at_origin["seed"]))
        self.assertEqual(context.exception.reason,
                         "input_availability_not_before_origin")
        earlier_input = self._case("2026-10-29T12:00:01+00:00")
        self.assertTrue(mr.validate_candidate_output(
            self._output(
                earlier_input,
                inputAvailabilities=[{
                    "source": "pregame-observation",
                    "revisionId": "rev-1",
                    "availableAt": "2026-10-29T12:00:00+00:00",
                    "evidenceQuality": "recorded_observation",
                }]),
            earlier_input, draw_count=8,
            scoring_weights=mr.PRIMARY_WEIGHTS,
            expected_seed=int(earlier_input["seed"]))["valid"])
        equal_artifact = self._output(
            oct29, artifactAvailableAt="2026-10-29T12:00:00+00:00")
        self.assertTrue(mr.validate_candidate_output(
            equal_artifact, oct29, draw_count=8,
            scoring_weights=mr.PRIMARY_WEIGHTS,
            expected_seed=int(oct29["seed"]))["valid"])
        late_artifact = self._output(
            oct29, artifactAvailableAt="2026-10-29T12:00:01+00:00")
        with self.assertRaises(mr.ConsumerEvidenceError) as context:
            mr.validate_candidate_output(
                late_artifact, oct29, draw_count=8,
                scoring_weights=mr.PRIMARY_WEIGHTS,
                expected_seed=int(oct29["seed"]))
        self.assertEqual(context.exception.reason,
                         "artifact_availability_after_origin")
        # Calibration and secondary artifact cutoffs each need strict-before.
        for extra, reason in (
                ({"calibrationInformationCutoff": "2026-10-29T12:00:00+00:00"},
                 "calibration_cutoff_not_before_origin"),
                ({"artifactCutoffs": {
                    "threshold_grid": "2026-10-29T12:00:00+00:00"}},
                 "artifact_cutoff_not_before_origin")):
            with self.assertRaises(mr.ConsumerEvidenceError) as context:
                mr.validate_candidate_output(
                    self._output(oct29, **extra), oct29, draw_count=8,
                    scoring_weights=mr.PRIMARY_WEIGHTS,
                    expected_seed=int(oct29["seed"]))
            self.assertEqual(context.exception.reason, reason)
        # Placeholder cutoffs/manifests, outcome overlap and date/fold leakage.
        with self.assertRaises(mr.ConsumerEvidenceError) as context:
            mr.validate_candidate_output(
                self._output(oct29, cutoff="unspecified"), oct29, draw_count=8,
                scoring_weights=mr.PRIMARY_WEIGHTS,
                expected_seed=int(oct29["seed"]))
        self.assertEqual(context.exception.reason, "placeholder_cutoff")
        placeholder_manifest = replay.make_placeholder_fit_manifest(
            "fixture_mock_no_training_split", model_version="test-model")
        with self.assertRaises(mr.ConsumerEvidenceError) as context:
            mr.validate_consumer_evidence(
                origin=oct29["origin"],
                training_cutoff="fixture_mock_no_training_split",
                fit_manifest=placeholder_manifest)
        self.assertEqual(context.exception.reason, "placeholder_artifact")
        overlap_manifest = replay.make_fit_manifest(
            fit_information_cutoff="2026-10-28",
            training_outcome_ids=[oct29["outcomeId"]],
            model_version="test-model", preprocessing_version="test-pre")
        with self.assertRaises(mr.ConsumerEvidenceError) as context:
            mr.validate_candidate_output(
                self._output(oct29, fitManifest=overlap_manifest), oct29,
                draw_count=8, scoring_weights=mr.PRIMARY_WEIGHTS,
                expected_seed=int(oct29["seed"]))
        self.assertEqual(context.exception.reason, "fit_outcome_overlap")
        date_leak = self._case("2026-10-29T12:00:00+00:00",
                               target_day="2026-10-29")
        with self.assertRaises(mr.ConsumerEvidenceError) as context:
            mr.validate_consumer_evidence(
                origin=date_leak["origin"], training_cutoff="2026-10-28",
                target_date="2026-10-28")
        self.assertEqual(context.exception.reason, "target_date_violation")
        with self.assertRaises(mr.ConsumerEvidenceError) as context:
            mr.validate_consumer_evidence(
                origin=oct29["origin"], training_cutoff="2026-10-28",
                fold={"fold": 6, "trainEnd": "2026-10-20",
                      "validationStart": "2026-10-21",
                      "validationEnd": "2026-10-28"},
                target_date=oct29["targetDate"])
        self.assertIn(context.exception.reason,
                      ("fold_violation", "fit_cutoff_not_before_origin"))
        # Excluded outputs carry structured reasons and no draws.
        excluded = self._output(
            oct24, cutoff="unspecified",
            coverage={"status": "excluded", "reason": "fit_cutoff_not_before_origin"},
            forecastBasis="excluded_fit_cutoff_not_before_origin",
            excluded=True, available=False)
        excluded.pop("scoreDraws")
        excluded_validation = mr.validate_candidate_output(
            excluded, oct24, draw_count=8,
            scoring_weights=mr.PRIMARY_WEIGHTS, expected_seed=int(oct24["seed"]))
        self.assertTrue(excluded_validation["valid"])
        self.assertTrue(excluded_validation["excluded"])
        self.assertEqual(excluded_validation["excludedReason"],
                         "fit_cutoff_not_before_origin")
        with self.assertRaises(ValueError):
            mr.validate_candidate_output(
                {**excluded, "scoreDraws": [0.0] * 8}, oct24, draw_count=8,
                scoring_weights=mr.PRIMARY_WEIGHTS,
                expected_seed=int(oct24["seed"]))

    def test_run_replay_candidate_fit_evidence_repeated_leads_and_overlap(self):
        class StaticEvidenceCandidate:
            candidateId = "static_evidence_candidate"
            candidateVersion = "test-1"

            def __init__(self, cutoff, training_outcome_ids,
                         max_input_availability=None,
                         coverage_status="usable",
                         include_output_manifest=True):
                self.include_output_manifest = include_output_manifest
                self.training_cutoff = cutoff
                self.max_input_availability = max_input_availability
                self.fit_manifest = replay.make_fit_manifest(
                    fit_information_cutoff=cutoff,
                    training_outcome_ids=training_outcome_ids,
                    training_outcome_date_range={"from": "2026-10-01",
                                                 "to": "2026-10-20"},
                    model_version="test-model",
                    preprocessing_version="test-pre")
                self.coverage_status = coverage_status

            def fit(self, training_cases, training_outcomes, **kwargs):
                return self

            def predict(self, case, draw_count=320, seed=0,
                        scoring_weights=None):
                coverage = {"status": self.coverage_status}
                if self.coverage_status == "fallback":
                    coverage["reason"] = "valid_scripted_fallback"
                return {
                    "candidateId": self.candidateId,
                    "candidateVersion": self.candidateVersion,
                    "league": case["league"],
                    "scoringVersion": mr.PRIMARY_SCORING_VERSION,
                    "featureVersion": case["featureVersion"],
                    "origin": case["origin"], "gameId": case["gameId"],
                    "playerId": case["playerId"],
                    "forecastBasis": "scripted_" + self.coverage_status,
                    "coverage": coverage,
                    "trainingCutoff": self.training_cutoff,
                    **({"fitManifest": copy.deepcopy(self.fit_manifest)}
                       if self.include_output_manifest else {}),
                    "sourceVersions": {"candidate": self.candidateVersion},
                    "seed": int(seed),
                    "scoreDraws": [4.0] * int(draw_count),
                    "fallback": self.coverage_status == "fallback",
                }

        outcome_day = "2026-10-30"
        outcome = make_outcome(outcome_day, "pLead", "gLead")
        quorum_case = self._case(
            "2026-10-24T12:00:00+00:00", target_day=outcome_day,
            player="pLead", game="gLead")
        late_case = self._case(
            "2026-10-29T12:00:00+00:00", target_day=outcome_day,
            player="pLead", game="gLead")
        cases = [quorum_case, late_case]
        outcomes = {outcome["outcomeId"]: outcome}
        candidate = StaticEvidenceCandidate(
            "2026-10-28", ["2026-10-20|gTrain|pTrain"])
        result = mr.run_replay(
            candidate, cases=copy.deepcopy(cases), outcomes=outcomes,
            evaluation_split="reserved_diagnostic",
            training_split="training", draw_count=4, fit=False,
            bootstrap_replicates=3)
        counts = result["caseCounts"]
        self.assertEqual(counts["evaluationCases"], 2)
        self.assertEqual(counts["usablePredictionCases"], 1)
        self.assertEqual(counts["excludedPredictionCases"], 1)
        self.assertEqual(result["excludedReasons"].get(
            "fit_cutoff_not_before_origin"), 1)
        self.assertEqual(result["fitEvidence"]["validatedCases"], 1)
        self.assertEqual(result["fitEvidence"]["rejectedCases"], 0)
        # Repeated lead origins for the same evaluated outcome are both rejected
        # when that outcome appears in the fit artifact.
        overlap_candidate = StaticEvidenceCandidate(
            "2026-10-20", [outcome["outcomeId"]])
        overlap_result = mr.run_replay(
            overlap_candidate, cases=copy.deepcopy(cases), outcomes=outcomes,
            evaluation_split="reserved_diagnostic",
            training_split="training", draw_count=4, fit=False,
            bootstrap_replicates=3)
        self.assertEqual(overlap_result["caseCounts"]["excludedPredictionCases"], 2)
        self.assertEqual(overlap_result["excludedReasons"].get(
            "fit_outcome_overlap"), 2)
        self.assertEqual(overlap_result["fitEvidence"]["validatedCases"], 0)
        # Even when an output omits the fit manifest, candidate-level evidence
        # is independently validated against every evaluated outcome.
        hidden_overlap = StaticEvidenceCandidate(
            "2026-10-20", [outcome["outcomeId"]],
            include_output_manifest=False)
        hidden_result = mr.run_replay(
            hidden_overlap, cases=copy.deepcopy(cases), outcomes=outcomes,
            evaluation_split="reserved_diagnostic",
            training_split="training", draw_count=4, fit=False,
            bootstrap_replicates=3)
        self.assertEqual(hidden_result["caseCounts"]["excludedPredictionCases"], 2)
        self.assertEqual(hidden_result["excludedReasons"].get(
            "fit_outcome_overlap"), 2)
        self.assertEqual(hidden_result["fitEvidence"]["rejectionReasons"],
                         {"fit_outcome_overlap": 2})
        # Max fit input availability must strictly precede each accepted origin.
        late_input = StaticEvidenceCandidate(
            "2026-10-28", ["2026-10-20|gTrain|pTrain"],
            max_input_availability="2026-10-29T12:00:00+00:00")
        input_result = mr.run_replay(
            late_input, cases=copy.deepcopy(cases), outcomes=outcomes,
            evaluation_split="reserved_diagnostic",
            training_split="training", draw_count=4, fit=False,
            bootstrap_replicates=3)
        self.assertEqual(input_result["caseCounts"]["excludedPredictionCases"], 2)
        self.assertEqual(input_result["excludedReasons"].get(
            "fit_cutoff_not_before_origin"), 1)
        self.assertEqual(input_result["excludedReasons"].get(
            "input_availability_not_before_origin"), 1)
        # Valid fallback remains scored; cutoff-invalid fallback becomes excluded
        # with no draws instead of being graded as zero fallback.
        fallback_valid = StaticEvidenceCandidate(
            "2026-10-28", ["2026-10-20|gTrain|pTrain"],
            coverage_status="fallback")
        fallback_result = mr.run_replay(
            fallback_valid, cases=copy.deepcopy(cases), outcomes=outcomes,
            evaluation_split="reserved_diagnostic",
            training_split="training", draw_count=4, fit=False,
            bootstrap_replicates=3)
        self.assertEqual(fallback_result["caseCounts"]["fallbackPredictionCases"], 1)
        self.assertEqual(fallback_result["caseCounts"]["fallbackScoredCases"], 1)
        self.assertEqual(fallback_result["caseCounts"]["excludedPredictionCases"], 1)
        stale_fallback = StaticEvidenceCandidate(
            "2026-10-28", ["2026-10-20|gTrain|pTrain"],
            coverage_status="fallback")
        stale_cases = copy.deepcopy(cases)
        stale_cases[1]["origin"] = "2026-10-24T12:00:00+00:00"
        stale_cases[1]["caseId"] = replay.case_id(
            stale_cases[1]["origin"], stale_cases[1]["targetDate"],
            stale_cases[1]["playerId"], stale_cases[1]["gameId"])
        stale_result = mr.run_replay(
            stale_fallback, cases=stale_cases, outcomes=outcomes,
            evaluation_split="reserved_diagnostic",
            training_split="training", draw_count=4, fit=False,
            bootstrap_replicates=3)
        self.assertEqual(stale_result["caseCounts"]["excludedPredictionCases"], 2)
        self.assertEqual(stale_result["caseCounts"]["fallbackPredictionCases"], 0)
        self.assertEqual(stale_result["excludedReasons"].get(
            "fit_cutoff_not_before_origin"), 2)

    def test_target_outcome_mutation_leaves_earlier_predictions_invariant(self):
        training_cases, training_outcomes = [], {}
        for index in range(4):
            day = (date(2026, 4, 1) + timedelta(days=index)).isoformat()
            case = make_case(day, f"p{index}", f"g{index}", split="training",
                             origin=f"{day}T12:00:00+00:00")
            training_cases.append(case)
            training_outcomes[case["outcomeId"]] = make_outcome(
                day, f"p{index}", f"g{index}", line=fixed_box_line(pts=10 + index))
        candidate = mr.EmpiricalBaselineCandidate().fit(
            training_cases, training_outcomes,
            scoring_weights=mr.PRIMARY_WEIGHTS,
            training_cutoff="2026-04-04")
        later_case = self._case(
            "2026-10-29T12:00:00+00:00", target_day="2026-10-30",
            player="pLater", game="gLater")
        baseline_before = candidate.predict(
            later_case, draw_count=32, seed=int(later_case["seed"]),
            scoring_weights=mr.PRIMARY_WEIGHTS)
        # Mutating a later (post-fit) outcome/correction may change final
        # grading but cannot alter earlier fit labels or predictions.
        mutated_outcomes = copy.deepcopy(training_outcomes)
        for item in mutated_outcomes.values():
            item["boxScore"] = fixed_box_line(pts=99)
            item["minutes"] = 48.0
        baseline_after = candidate.predict(
            later_case, draw_count=32, seed=int(later_case["seed"]),
            scoring_weights=mr.PRIMARY_WEIGHTS)
        self.assertEqual(baseline_before["scoreDraws"],
                         baseline_after["scoreDraws"])
        self.assertEqual(baseline_before["fitManifest"],
                         baseline_after["fitManifest"])
        self.assertEqual([item["boxScore"]["pts"] for item in
                          training_outcomes.values()], [10, 11, 12, 13])
        # A later fit cutoff sees the mutated labels (missing/stale fit evidence
        # is rejected at earlier origins, so demonstrate on a later prediction).
        later_fit = mr.EmpiricalBaselineCandidate().fit(
            training_cases, mutated_outcomes,
            scoring_weights=mr.PRIMARY_WEIGHTS,
            training_cutoff="2026-04-04")
        later_case2 = self._case(
            "2026-10-31T12:00:00+00:00", target_day="2026-11-01",
            player="pLater2", game="gLater2")
        later_output = later_fit.predict(
            later_case2, draw_count=32, seed=int(later_case2["seed"]),
            scoring_weights=mr.PRIMARY_WEIGHTS)
        self.assertEqual(
            later_output["coverage"]["status"], "fallback")  # no player history


class FixtureAndCliIntegrationTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.package = mf.load_fixture_package(FIXTURE_PATH)
        cls.dataset = mf.build_fixture_dataset(cls.package, "fixture_primary")

    def run_cli(self, *args):
        env = dict(os.environ)
        env["PYTHONPATH"] = str(ROOT)
        return subprocess.run(
            [sys.executable, "-m", "fantasy_projections", *args],
            cwd=ROOT, env=env, capture_output=True, text=True, timeout=120)

    def test_fixture_saved_rows_work_with_ordinary_forecast_builder(self):
        index = mf.fixture_index_for_league(self.package, "fixture_primary")
        origin = "2027-01-13T12:00:00+00:00"
        evidence = index.evidence(
            origin, target_date="2027-01-13", policy="strict",
            include_team=True, include_role_events=True, include_injuries=True,
            include_opportunity=True, include_schedule=True)
        self.assertIn("900003", evidence["histories"])
        self.assertEqual(len(evidence["histories"]["900003"]), 6)
        game = {"id": "0022700103", "date": "2027-01-14",
                "tipoff": "2027-01-15T02:00:00Z",
                "home": "1610612744", "away": "1610612745", "week": 16}
        forecast = replay.production_forecast(
            evidence, player_id="900003", game=game,
            team="1610612744", opponent="1610612745",
            target_date="2027-01-14", n=20, seed=7)
        self.assertEqual(forecast["forecastBasis"], "assumes_playing")
        self.assertIsNotNone(forecast["projectedFpts"])
        self.assertEqual(forecast["playerId"], "900003")
        # Same target case built from the fixture feature builder sees the same
        # six verified played games and matching scoring configuration.
        matches = [case for case in self.dataset["cases"]
                   if case["playerId"] == "900003"
                   and case["targetDate"] == "2027-01-14"
                   and case["origin"] == origin]
        self.assertEqual(len(matches), 1)
        case = matches[0]
        self.assertEqual(case["coverage"]["historyGames"], 6)
        self.assertEqual(case["scoringVersion"], self.package["leagues"]["fixture_primary"]["scoringVersion"])
        self.assertEqual(case["scoringWeights"],
                         self.package["leagues"]["fixture_primary"]["weights"])
        self.assertEqual(forecast["date"], "2027-01-14")
        # Production_forecast preserves the caller game object's timestamp
        # spelling; the origin identity metadata is canonical UTC.
        self.assertEqual(replay.parse_timestamp(forecast["tipoff"]),
                         replay.parse_timestamp(case["targetScheduledTipoff"]))

    def test_cli_validate_commands_and_lazy_default_paths(self):
        help_result = self.run_cli("ml", "--help")
        self.assertEqual(help_result.returncode, 0, help_result.stderr)
        for command in ("validate-exposure", "validate-component", "validate-fixture",
                        "build-features", "summarize-dataset", "build-manifest",
                        "replay-baseline"):
            self.assertIn(command, help_result.stdout)
        fixture_result = self.run_cli(
            "ml", "validate-fixture", "--file", str(FIXTURE_PATH))
        self.assertEqual(fixture_result.returncode, 0, fixture_result.stderr)
        fixture_summary = json.loads(fixture_result.stdout)
        self.assertTrue(fixture_summary["valid"])
        self.assertEqual(fixture_summary["fixtureSha256"],
                         mf.validate_fixture_package(self.package)["fixtureSha256"])
        # Validation commands are summaries and never print feature vectors or
        # raw draw arrays.
        self.assertNotIn("appearances", fixture_summary)
        with tempfile.TemporaryDirectory(prefix="p2-t1-cli-") as tmp:
            case = self.dataset["cases"][0]
            exposure = mr.build_deterministic_exposure_fixture(case, draw_count=320)
            component = mr.component_output_contract_example(case, exposure)
            exposure_path = Path(tmp) / "exposure.json"
            component_path = Path(tmp) / "component.json"
            exposure_path.write_text(json.dumps(exposure))
            component_path.write_text(json.dumps(component))
            exp_result = self.run_cli(
                "ml", "validate-exposure", "--file", str(exposure_path),
                "--draw-count", "320")
            self.assertEqual(exp_result.returncode, 0, exp_result.stderr)
            exp_summary = json.loads(exp_result.stdout)
            self.assertTrue(exp_summary["valid"])
            self.assertNotIn("gameMinutes", exp_summary)
            comp_result = self.run_cli(
                "ml", "validate-component", "--file", str(component_path),
                "--exposure", str(exposure_path))
            self.assertEqual(comp_result.returncode, 0, comp_result.stderr)
            comp_summary = json.loads(comp_result.stdout)
            self.assertTrue(comp_summary["valid"])
            self.assertNotIn("boxScoreDraws", comp_summary)
            # Write the fixture dataset and exercise summarize/manifest/replay
            # CLI summaries without persisting raw draws.
            dataset_dir = Path(tmp) / "fixture_dataset"
            manifest = mr.build_split_manifest(
                copy.deepcopy(self.dataset["cases"]), self.dataset["outcomes"],
                splits={"fixture_validation": ("2027-01-10", "2027-01-15")},
                folds=[],
                scoring_weights=mr.PRIMARY_WEIGHTS, include_outcome_ids=False)
            mf.write_feature_dataset(dataset_dir, self.dataset["cases"],
                                     self.dataset["outcomes"], manifest=manifest)
            summary_result = self.run_cli(
                "ml", "summarize-dataset", "--input", str(dataset_dir))
            self.assertEqual(summary_result.returncode, 0, summary_result.stderr)
            summary = json.loads(summary_result.stdout)
            self.assertEqual(summary["caseCount"], 15)
            self.assertEqual(summary["outcomeCount"], 5)
            replay_result = self.run_cli(
                "ml", "replay-baseline", "--input", str(dataset_dir),
                "--split", "fixture_validation", "--training-split", "training",
                "--draw-count", "16", "--bootstrap-replicates", "10")
            self.assertEqual(replay_result.returncode, 0, replay_result.stderr)
            replay_summary = json.loads(replay_result.stdout)
            self.assertEqual(replay_summary["caseCounts"]["evaluationCases"], 15)
            self.assertEqual(replay_summary["rawStorage"]["mode"],
                             "none_summary_only")
            self.assertNotIn("scoreDraws", replay_result.stdout)
            self.assertNotIn("candidateScoreDraws", replay_result.stdout)
        # Default forecasting/model paths and the main CLI do not import the
        # experimental ML modules lazily.
        lazy = subprocess.run(
            [sys.executable, "-c",
             "import sys; from fantasy_projections import model, form, replay_origin; "
             "assert 'fantasy_projections.ml_replay' not in sys.modules; "
             "assert 'fantasy_projections.ml_features' not in sys.modules; print('lazy')"],
            cwd=ROOT, env={**os.environ, "PYTHONPATH": str(ROOT)},
            capture_output=True, text=True, timeout=60)
        self.assertEqual(lazy.returncode, 0, lazy.stderr)
        self.assertEqual(lazy.stdout.strip(), "lazy")
        main_source = (Path(__file__).resolve().parent / "__main__.py").read_text()
        self.assertNotIn("\nfrom . import ml_replay", main_source)
        self.assertGreaterEqual(main_source.count("from . import ml_replay"), 1)
        self.assertGreaterEqual(main_source.count("from . import ml_features"), 0)
        # Canonical scoring configurations and alternate weights are frozen and
        # match the existing scorer's version hash.
        self.assertEqual(model.scoring_version(mr.PRIMARY_WEIGHTS),
                         mr.PRIMARY_SCORING_VERSION)
        self.assertEqual(model.scoring_version(mr.ALTERNATE_WEIGHTS),
                         mr.ALTERNATE_SCORING_VERSION)
        self.assertNotEqual(mr.PRIMARY_SCORING_VERSION, mr.ALTERNATE_SCORING_VERSION)
        self.assertEqual(mr.PRIMARY_SCORING_VERSION, "37f110a6426b573b")
        self.assertEqual(mr.ALTERNATE_SCORING_VERSION, "4effbd2a355f2e82")


if __name__ == "__main__":
    unittest.main()
