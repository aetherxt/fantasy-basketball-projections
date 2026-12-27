"""Acceptance tests for A16a canonical scoring line and box validation.

Covers the 32.5-minute 10-point defect reproduction (42.5 exact under the
minute rule), coherent whole-line identities including the two-point
inequality, fractional minutes/exposure bounds, missing discipline and
minutes semantics, minute-weighted fixture package, forest/composer/ensemble/
direct/head/real export rescore paths, conditional exposure, calibration
index alignment, score-only no-rescore restriction, typed fallback, existing
league parity and normal released-path isolation.
"""
from __future__ import annotations

import copy
import hashlib
import json
import os
import shutil
import subprocess
import sys
import tempfile
import unittest
from datetime import date, timedelta
from pathlib import Path

import numpy as np

from . import calibration
from . import ml_components as mc
from . import ml_components_real as mcr
from . import ml_counts as mcounts
from . import ml_direct as md
from . import ml_ensemble as me
from . import ml_features as mf
from . import ml_forest as ff
from . import ml_replay as mr
from . import ml_shooting as ms
from . import model
from . import replay_origin
from . import scoring_line as sl
from . import test_ml_components as components_tests
from . import test_ml_components_real as components_real_tests
from . import test_ml_counts as counts_tests
from . import test_ml_direct as direct_tests
from . import test_ml_ensemble as ensemble_tests
from . import test_ml_replay as replay_tests
from . import test_ml_shooting as shooting_tests

ROOT = Path(__file__).resolve().parent.parent
PACKAGE_ROOT = Path(__file__).resolve().parent
FIXTURE_PATH = (PACKAGE_ROOT / "fixtures" / "a16a" /
                "canonical_scoring_line_fixture.json")
IMPLEMENTATION_FIXTURE = (ROOT / "implementation" / "fixtures" / "a16a" /
                          "canonical_scoring_line_fixture.json")
A17A_FIXTURE = (PACKAGE_ROOT / "fixtures" / "a17a" /
                "result_evidence_fixture.json")
TASK1_FIXTURE_PATH = (PACKAGE_ROOT / "fixtures" / "part2_task1" /
                      "feature_fixture.json")
TASK1_FIXTURE_DATASET = (PACKAGE_ROOT / "fixtures" / "part2_task1" /
                         "datasets" / "fixture_primary")
TASK1_EXPOSURE_PATH = (PACKAGE_ROOT / "fixtures" / "part2_task1" /
                       "exposure_fixture.json")


def load_fixture():
    return json.loads(FIXTURE_PATH.read_text(encoding="utf-8"))


def counts_from_line(line):
    return {field: int(line[field]) for field in model.COUNTS}


def fixture_line(fixture, line_id):
    return next(item for item in fixture["canonicalLines"]
                if item["id"] == line_id)


def candidate_output(case, *, box_draws=None, minutes=None, scores=None,
                     weights=None, scoring_version=None, **overrides):
    weights = dict(weights or mr.PRIMARY_WEIGHTS)
    payload = {
        "candidateId": "a16a_test_candidate",
        "candidateVersion": "test-1",
        "league": case["league"],
        "scoringVersion": scoring_version or model.scoring_version(weights),
        "featureVersion": case["featureVersion"],
        "origin": case["origin"],
        "gameId": case["gameId"],
        "playerId": case["playerId"],
        "forecastBasis": "a16a_rescoreable_box",
        "coverage": {"status": "usable", "reason": "a16a_test"},
        "trainingCutoff": "2027-01-05",
        "sourceVersions": {"source": "a16a_test"},
        "seed": int(case["seed"]),
    }
    if box_draws is not None:
        payload["boxScoreDraws"] = {
            field: [int(value) for value in values]
            for field, values in box_draws.items()
        }
    if minutes is not None:
        payload["minutesDraws"] = [float(value) for value in minutes]
    if scores is not None:
        payload["scoreDraws"] = [float(value) for value in scores]
    payload.update(overrides)
    return payload


def output_case(day, pid, game, *, scoring_version, scoring_weights,
                league, split="training"):
    case = replay_tests.make_case(
        day, pid, game, split=split, league=league,
        scoring_version=scoring_version)
    case["scoringWeights"] = dict(scoring_weights)
    return case


def outcome_from_row(row, *, league):
    row = dict(row)
    row.setdefault("disciplineVerified", True)
    record = mf.build_outcome_record(
        row, league=league, season=mf.season_for_date(row["date"]))
    return record


def sha256_file(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


class CentralValidatorAndFixtureTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.fixture = load_fixture()
        cls.defect = fixture_line(cls.fixture,
                                  "defect_32_5_minutes_10_points")
        cls.configs = cls.fixture["scoringConfigs"]
        cls.probes = cls.fixture["probeConfigs"]

    def test_fixture_contract_hashes_and_expected_scores(self):
        fixture = self.fixture
        self.assertEqual(fixture["fixtureVersion"],
                         "a16a-canonical-scoring-line-fixture-1")
        self.assertTrue(fixture["syntheticOnly"])
        self.assertTrue(fixture["notRealEvidence"])
        self.assertTrue(fixture["syntheticRecordsOnly"])
        self.assertIn("SYNTHETIC", fixture["note"])
        self.assertEqual(set(fixture["scoringConfigs"]),
                         {"primary", "alternate", "minute_weighted"})
        expected_league_keys = {
            "primary": "primary_sleeper",
            "alternate": "alternate_weighted",
            "minute_weighted": "minute_weighted",
        }
        for label, league_key in expected_league_keys.items():
            entry = self.configs[label]
            canonical = mr.CANONICAL_LEAGUES[league_key]
            self.assertEqual(entry["weights"], canonical["weights"])
            self.assertEqual(entry["leagueId"], canonical["leagueId"])
            self.assertEqual(entry["scoringVersion"],
                             canonical["scoringVersion"])
            self.assertEqual(entry["scoringVersion"],
                             model.scoring_version(entry["weights"]))
            self.assertEqual(entry["requiresMinutes"],
                             sl.requires_minutes(entry["weights"]))
        self.assertTrue(self.configs["minute_weighted"]["requiresMinutes"])
        self.assertFalse(self.configs["primary"]["requiresMinutes"])
        self.assertFalse(self.configs["alternate"]["requiresMinutes"])
        self.assertTrue(A17A_FIXTURE.is_file())
        a17 = json.loads(A17A_FIXTURE.read_text(encoding="utf-8"))
        self.assertEqual(
            self.configs["minute_weighted"]["weights"],
            a17["scoringConfigs"]["alternate_minute_weighted"]["weights"])
        # Package and implementation fixture bytes are identical when the
        # durable handoff copy is present; SHA256SUMS verify.
        self.assertTrue(FIXTURE_PATH.exists())
        if IMPLEMENTATION_FIXTURE.exists():
            self.assertEqual(FIXTURE_PATH.read_bytes(),
                             IMPLEMENTATION_FIXTURE.read_bytes())
        for directory in {
            FIXTURE_PATH.parent,
            IMPLEMENTATION_FIXTURE.parent,
        }:
            sums = directory / "SHA256SUMS"
            if not sums.exists():
                continue
            entries = [line.split("  ", 1) for line in
                       sums.read_text(encoding="utf-8").strip().splitlines()]
            self.assertGreaterEqual(len(entries), 2)
            for digest, name in entries:
                self.assertEqual(sha256_file(directory / name), digest, name)

        # Recompute every expected canonical/probe score from the released
        # scorer and central contract.
        for line in fixture["canonicalLines"]:
            counts = line["counts"]
            minutes = float(line["minutes"])
            self.assertEqual(sl.validate_scoring_line(counts), counts)
            for label in ("primary", "alternate", "minute_weighted"):
                weights = self.configs[label]["weights"]
                score = sl.score_scoring_line(
                    counts, weights, minutes=minutes)
                self.assertEqual(score, line["expected"][label])
                self.assertEqual(
                    model.score({**counts, "min": minutes}, weights), score)
            for name, probe in self.probes.items():
                score = sl.score_scoring_line(
                    counts, probe["weights"], minutes=minutes)
                self.assertEqual(score, line["expected"]["probes"][name])
                self.assertEqual(
                    model.score({**counts, "min": minutes},
                                probe["weights"]), score)

        # Whole-draw aligned minutes rescore.
        whole = fixture["wholeDrawRescore"]
        boxes = whole["boxScoreDraws"]
        minutes = whole["minutesDraws"]
        resolved = sl.resolve_box_arrays(boxes)
        self.assertEqual(resolved["drawCount"], whole["drawCount"])
        self.assertEqual(resolved["canonicalFields"], sorted(model.COUNTS))
        for label in ("primary", "alternate", "minute_weighted"):
            weights = self.configs[label]["weights"]
            rescored = sl.score_box_arrays(
                boxes, weights, minutes=minutes).tolist()
            self.assertEqual(rescored, whole["expectedScores"][label])
            direct = [
                model.score(
                    {**{f: int(boxes[f][i]) for f in model.COUNTS},
                     "min": float(minutes[i])}, weights)
                for i in range(len(minutes))
            ]
            self.assertEqual(rescored, direct)
        probe_score = sl.score_box_arrays(
            boxes, self.probes["defect_min_plus_pts"]["weights"],
            minutes=minutes).tolist()
        self.assertEqual(probe_score,
                         whole["expectedScores"]["probes"]["defect_min_plus_pts"])
        self.assertEqual(probe_score[0], 42.5)

        # Conditional exposure example: two different minutes pools, never mean.
        conditional = fixture["conditionalExposureExample"]
        self.assertEqual(conditional["minutesDraws"], [20.0, 35.0, 20.0, 35.0])
        self.assertEqual(conditional["forbiddenMeanMinutes"], 27.5)
        rescored = sl.score_box_arrays(
            conditional["boxScoreDraws"], mr.MINUTE_WEIGHTS,
            minutes=conditional["minutesDraws"]).tolist()
        self.assertEqual(rescored,
                         conditional["expectedMinuteWeightedScores"])
        self.assertEqual(rescored[0], 36.3)
        self.assertEqual(rescored[1], 51.3)
        mean_scores = sl.score_box_arrays(
            conditional["boxScoreDraws"], mr.MINUTE_WEIGHTS,
            minutes=[27.5] * 4).tolist()
        self.assertEqual(mean_scores,
                         conditional["forbiddenMeanMinutesScores"])
        self.assertNotEqual(rescored, mean_scores)

        # Accepted aliases/derived fields and rejection examples.
        accepted = fixture["derivedFieldExamples"]["acceptedAliasAndDerivedLine"]
        self.assertEqual(sl.validate_scoring_line(accepted["line"]),
                         accepted["returnedCanonicalCounts"])
        for item in fixture["derivedFieldExamples"]["rejectedConflictingExamples"]:
            with self.assertRaises(sl.ScoringLineError) as context:
                sl.validate_scoring_line(
                    item["line"],
                    require_complete=item.get("requireComplete", True))
            self.assertEqual(context.exception.code, item["expectedCode"],
                             item["id"])
        for item in fixture["rejectionCases"]:
            with self.assertRaises(sl.ScoringLineError) as context:
                if item["operation"] == "validate_scoring_line":
                    sl.validate_scoring_line(item["line"])
                elif item["id"] == "negative_minutes_for_minute_rule":
                    sl.score_scoring_line(
                        item["line"], {"min": 1, "pts": 1}, minutes=-1.0)
                else:
                    sl.score_scoring_line(
                        item["line"], {"min": 1, "pts": 1})
            self.assertEqual(context.exception.code, item["expectedCode"],
                             item["id"])
        impossible = next(
            item for item in fixture["rejectionCases"]
            if item["id"] == "impossible_two_point_line")
        self.assertEqual(impossible["line"]["fgm"], 5)
        self.assertEqual(impossible["line"]["fgm"] - impossible["line"]["fg3m"], 5)
        self.assertEqual(impossible["line"]["fga"] - impossible["line"]["fg3a"], 1)

        # Exposure bounds/profiles.
        for valid in fixture["exposureCases"]["valid"]:
            checked = sl.validate_exposure_arrays(
                valid["gameMinutes"], valid["regulationMinutes"],
                valid["overtimeMinutes"],
                period_profiles=valid["periodProfiles"])
            self.assertEqual(checked["drawCount"],
                             valid["expected"]["drawCount"])
            self.assertEqual(float(np.max(checked["gameMinutes"])),
                             valid["expected"]["maxGameMinutes"])
            self.assertEqual(
                int(np.sum(np.asarray(checked["overtimeMinutes"]) > 0)),
                valid["expected"]["overtimeDrawCount"])
        for invalid in fixture["exposureCases"]["invalid"]:
            payload = invalid["payload"]
            with self.assertRaises(sl.ScoringLineError) as context:
                sl.validate_exposure_arrays(
                    payload["gameMinutes"], payload["regulationMinutes"],
                    payload["overtimeMinutes"],
                    period_profiles=payload.get("periodProfiles"))
            self.assertEqual(context.exception.code, invalid["expectedCode"],
                             invalid["id"])

        # Decimal half-up precision and strict tie convention.
        for case in fixture["roundingAndTie"]["halfUpCases"]:
            value = sl.score_scoring_line(
                case["counts"], case["weights"], minutes=case["minutes"])
            self.assertEqual(value, case["expectedExact"], case["id"])
            self.assertEqual(
                model.score({**case["counts"], "min": float(case["minutes"])},
                            case["weights"]),
                case["expectedExact"])
        tie = fixture["roundingAndTie"]["strictTie"]
        metrics = mr.case_score_metrics(
            tie["draws"], tie["actual"], [tie["threshold"]], strict=True)
        self.assertEqual(metrics["strictBeatProbabilities"][tie["threshold"]],
                         tie["expectedStrictBeatProbability"])
        self.assertEqual(metrics["strictBeatBrier"],
                         tie["expectedStrictBeatBrier"])
        self.assertEqual(
            mr.threshold_probabilities([22.0, 22.0, 22.0], [22.0],
                                       strict=True)[22.0], 0.0)
        self.assertEqual(tie["expectedStrictBeatProbability"], 0.25)
        self.assertEqual(tie["expectedStrictBeatBrier"], 0.0625)

    def test_defect_reproduction_exact_42_5_and_minute_scoring(self):
        defect = self.fixture["defectReproduction"]
        row = copy.deepcopy(defect["row"])
        row.setdefault("disciplineVerified", True)
        outcome = mf.build_outcome_record(
            row, league=mr.PRIMARY_LEAGUE["leagueId"], season="2026")
        self.assertTrue(outcome["playedVerified"])
        self.assertEqual(outcome["minutes"], 32.5)
        self.assertEqual(outcome["boxScore"], self.defect["counts"])
        weights = defect["weights"]
        self.assertEqual(weights, {"min": 1.0, "pts": 1.0})
        # Before fix, counts-only scoring returned 10.0; released model.score
        # with paired minutes is 42.5 and corrected outcome scoring is 42.5.
        self.assertEqual(model.score(outcome["boxScore"], weights), 10.0)
        self.assertEqual(defect["baselineBuggyCountsOnlyScore"], 10.0)
        self.assertEqual(model.score({**outcome["boxScore"], "min": 32.5},
                                     weights), 42.5)
        self.assertEqual(mf.score_outcome(outcome, weights), 42.5)
        self.assertEqual(mf.score_outcome(
            outcome, mr.MINUTE_WEIGHTS), self.defect["expected"]["minute_weighted"])
        self.assertEqual(sl.score_scoring_line(
            outcome["boxScore"], weights, minutes=32.5), 42.5)
        self.assertEqual(sl.score_scoring_line(
            outcome["boxScore"], weights, minutes=32.5), mf.score_outcome(
                outcome, weights))

    def test_whole_line_identities_aliases_and_partial_semantics(self):
        base = copy.deepcopy(self.defect["counts"])
        self.assertEqual(sl.validate_scoring_line(base), base)
        # Derived fields are verified and omitted from returned counts.
        derived = dict(base)
        derived.update({
            "reb": 4, "fgmi": 4, "ftmi": 1, "dd": 0, "td": 0,
            "bonus_pt_40p": 0, "bonus_pt_50p": 0,
            "bonus_ast_15p": 0, "bonus_reb_20p": 0, "trb": 4,
            "tpm": 1, "tpa": 2, "to": 1,
        })
        self.assertEqual(sl.validate_scoring_line(derived), base)
        # Partial lines preserve only supplied fields and never zero-fill.
        partial = {key: value for key, value in base.items() if key != "ast"}
        validated = sl.validate_scoring_line(partial, require_complete=False)
        self.assertNotIn("ast", validated)
        self.assertEqual(validated, partial)
        self.assertEqual(len(validated), 15)
        # Unsupported and non-finite/fractional/negative/boolean/string counts.
        for bad in (
                {**base, "mystery": 1},
                {**base, "ast": float("nan")},
                {**base, "ast": float("inf")},
                {**base, "ast": "2"},
                {**base, "ast": 1.5},
                {**base, "ast": -1},
                {**base, "ast": True},
                {**base, "min": 32.5}):
            with self.assertRaises(sl.ScoringLineError) as context:
                sl.validate_scoring_line(bad)
            self.assertIsInstance(context.exception, ValueError)
            self.assertTrue(context.exception.code)
        # Central box arrays resolve aliases once, reject conflicts and
        # impossible two-point lines across every draw.
        draw_count = 4
        draws = {field: [int(value)] * draw_count for field, value in base.items()}
        resolved = sl.resolve_box_arrays(draws)
        self.assertEqual(resolved["drawCount"], draw_count)
        self.assertEqual(resolved["canonicalFields"], sorted(model.COUNTS))
        for field in model.COUNTS:
            np.testing.assert_array_equal(resolved["fields"][field],
                                          np.asarray(draws[field]))
        conflict = {**draws, "tpm": [2] * draw_count}
        with self.assertRaises(sl.ScoringLineError) as context:
            sl.resolve_box_arrays(conflict)
        self.assertEqual(context.exception.code, "conflicting_alias_values")
        impossible = counts_from_line({
            "pts": 10, "fgm": 5, "fga": 5, "fg3m": 0, "fg3a": 4,
            "ftm": 0, "fta": 4, "oreb": 0, "dreb": 0, "ast": 0,
            "stl": 0, "blk": 0, "tov": 0, "pf": 0, "tf": 0, "ff": 0})
        # Make fta identity valid for this isolated array check.
        impossible["fta"] = 4
        impossible["ftm"] = 0
        impossible_draws = {field: [value] * 2
                            for field, value in impossible.items()}
        with self.assertRaises(sl.ScoringLineError) as context:
            sl.resolve_box_arrays(impossible_draws)
        self.assertEqual(context.exception.code,
                         "two_point_makes_exceed_attempts")
        for bad_boxes in (
                {**draws, "ast": [1.5] * draw_count},
                {**draws, "ast": [-1] * draw_count},
                {**draws, "min": [32.5] * draw_count},
                {**draws, "ast": list(draws["ast"])[:-1]}):
            with self.assertRaises(sl.ScoringLineError):
                sl.resolve_box_arrays(bad_boxes)
        # Validating minutes separately and attaching only at scoring time.
        line_with_minutes = sl.scoring_line_for_minutes(base, 32.5)
        self.assertEqual(line_with_minutes["min"], 32.5)
        self.assertEqual(sl.scoring_line_for_minutes(
            base, None, missing_ok=True), None)
        with self.assertRaises(sl.ScoringLineError) as context:
            sl.scoring_line_for_minutes(base, None)
        self.assertEqual(context.exception.code, "missing_minutes")
        with self.assertRaises(sl.ScoringLineError) as context:
            sl.scoring_line_for_minutes(base, 0.0, require_positive=True)
        self.assertEqual(context.exception.code, "nonpositive_minutes")
        with self.assertRaises(sl.ScoringLineError) as context:
            sl.score_scoring_line(base, {"min": 1, "pts": 1})
        self.assertEqual(context.exception.code, "missing_minutes")

    def test_minutes_validation_exposure_and_score_box_arrays(self):
        self.assertEqual(sl.requires_minutes(mr.PRIMARY_WEIGHTS), False)
        self.assertEqual(sl.requires_minutes(mr.ALTERNATE_WEIGHTS), False)
        self.assertEqual(sl.requires_minutes(mr.MINUTE_WEIGHTS), True)
        self.assertEqual(sl.requires_minutes({"min": 1.0, "pts": 1.0}), True)
        self.assertEqual(sl.validate_minutes_value(0.0), 0.0)
        self.assertEqual(sl.validate_minutes_value(32.5), 32.5)
        self.assertEqual(sl.validate_minutes_value(60.0), 60.0)
        for bad, code in (
                (-1.0, "negative_minutes"),
                (float("nan"), "nonfinite_minutes"),
                (float("inf"), "nonfinite_minutes"),
                (True, "invalid_minutes"),
                ("32.5", "invalid_minutes"),
                (60.5, "minutes_exceed_cap")):
            with self.assertRaises(sl.ScoringLineError) as context:
                sl.validate_minutes_value(bad)
            self.assertEqual(context.exception.code, code, bad)
        with self.assertRaises(sl.ScoringLineError) as context:
            sl.validate_minutes_value(0.0, allow_zero=False)
        self.assertEqual(context.exception.code, "nonpositive_minutes")
        valid_arr = sl.validate_minutes_array([20.0, 32.5])
        np.testing.assert_allclose(valid_arr, [20.0, 32.5])
        for bad, code in (
                ([20.0], "minutes_length_mismatch"),
                ([-1.0, 20.0], "negative_minutes"),
                ([20.0, 60.5], "minutes_exceed_cap"),
                ([[20.0]], "invalid_minutes_array"),
                (["20.0"], "invalid_minutes_array"),
                ([True, False], "invalid_minutes_array")):
            kwargs = {"length": 2} if code == "minutes_length_mismatch" else {}
            with self.assertRaises(sl.ScoringLineError) as context:
                sl.validate_minutes_array(bad, **kwargs)
            self.assertEqual(context.exception.code, code, bad)

        # Static exposure fixture contract accepts valid bounds and rejects
        # over-cap regulation/overtime/profile mutations.
        if TASK1_EXPOSURE_PATH.exists():
            exposure = json.loads(TASK1_EXPOSURE_PATH.read_text(encoding="utf-8"))
            report = mr.validate_exposure_fixture(exposure, expected_draw_count=320)
            self.assertTrue(report["valid"])
            mutated = copy.deepcopy(exposure)
            mutated["regulationMinutes"][0] = 49.0
            mutated["overtimeMinutes"][0] = 0.0
            mutated["gameMinutes"][0] = 49.0
            with self.assertRaises(ValueError):
                mr.validate_exposure_fixture(mutated)
            mutated = copy.deepcopy(exposure)
            mutated["overtimeMinutes"][0] = -1.0
            with self.assertRaises(ValueError):
                mr.validate_exposure_fixture(mutated)
        case = {"caseId": "c", "outcomeId": "o", "playerId": "p",
                "gameId": "g", "origin": "2027-01-01T12:00:00+00:00",
                "seed": 4242}
        deterministic = mr.build_deterministic_exposure_fixture(
            case, draw_count=16, seed=4242,
            regulation_pool=(20.0, 34.5, 48.0),
            overtime_values=(0.0, 5.25))
        self.assertTrue(mr.validate_exposure_fixture(
            deterministic, expected_draw_count=16)["valid"])
        self.assertIn(34.5, deterministic["regulationMinutes"])
        self.assertIn(5.25, deterministic["overtimeMinutes"])
        with self.assertRaises(sl.ScoringLineError):
            sl.validate_exposure_arrays(
                [48.0], [48.0], [0.0],
                period_profiles=[[12.0, 12.0, 12.0, 11.0, 0.0]])

        # Whole-box scoring pairs each row with its own minutes; non-minute
        # cent rules preserve the exact vectorized fast path.
        whole = self.fixture["wholeDrawRescore"]
        boxes = whole["boxScoreDraws"]
        minutes = whole["minutesDraws"]
        primary = sl.score_box_arrays(boxes, mr.PRIMARY_WEIGHTS,
                                      minutes=minutes)
        primary_expected = [
            model.score({field: int(boxes[field][i]) for field in model.COUNTS},
                        mr.PRIMARY_WEIGHTS)
            for i in range(len(minutes))
        ]
        np.testing.assert_allclose(primary, primary_expected, atol=1e-12)
        np.testing.assert_allclose(
            sl.score_box_arrays(boxes, mr.PRIMARY_WEIGHTS),
            primary, atol=1e-12)
        minute = sl.score_box_arrays(boxes, mr.MINUTE_WEIGHTS,
                                     minutes=minutes)
        minute_expected = [
            model.score(
                {**{field: int(boxes[field][i]) for field in model.COUNTS},
                 "min": float(minutes[i])}, mr.MINUTE_WEIGHTS)
            for i in range(len(minutes))
        ]
        np.testing.assert_allclose(minute, minute_expected, atol=1e-12)
        self.assertEqual(float(minute[0]), 48.8)
        conditional_boxes = self.fixture[
            "conditionalExposureExample"]["boxScoreDraws"]
        scores_20 = sl.score_box_arrays(
            conditional_boxes, mr.MINUTE_WEIGHTS, minutes=[20.0] * 4)
        scores_35 = sl.score_box_arrays(
            conditional_boxes, mr.MINUTE_WEIGHTS, minutes=[35.0] * 4)
        np.testing.assert_allclose(scores_35 - scores_20, 15.0)
        with self.assertRaises(sl.ScoringLineError) as context:
            sl.score_box_arrays(boxes, mr.MINUTE_WEIGHTS)
        self.assertEqual(context.exception.code, "missing_minutes")
        with self.assertRaises(sl.ScoringLineError) as context:
            sl.score_box_arrays(boxes, mr.MINUTE_WEIGHTS, minutes=[20.0])
        self.assertEqual(context.exception.code, "minutes_length_mismatch")
        with self.assertRaises(sl.ScoringLineError) as context:
            sl.score_box_arrays(boxes, mr.MINUTE_WEIGHTS,
                                minutes=[-1.0] * len(minutes))
        self.assertEqual(context.exception.code, "negative_minutes")


class FeaturesOutcomeContractTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.fixture = load_fixture()
        cls.defect = fixture_line(cls.fixture,
                                  "defect_32_5_minutes_10_points")

    def test_outcome_line_minutes_missing_discipline_and_rejections(self):
        row = copy.deepcopy(self.fixture["defectReproduction"]["row"])
        row.setdefault("disciplineVerified", True)
        outcome = mf.build_outcome_record(row, season="2026")
        self.assertEqual(outcome["outcomeVersion"],
                         "part2-task1-outcome-record-2")
        line = mf.outcome_line_for_scoring(outcome)
        self.assertEqual(line, self.defect["counts"])
        self.assertNotIn("min", line)
        # Non-minute reconstructed lines omit minutes; minute configs attach
        # the separately stored fractional value.
        non_minute_line = mf.outcome_scoring_line(outcome, mr.PRIMARY_WEIGHTS)
        self.assertNotIn("min", non_minute_line)
        self.assertEqual(non_minute_line, self.defect["counts"])
        minute_line = mf.outcome_scoring_line(outcome, mr.MINUTE_WEIGHTS)
        self.assertEqual(minute_line["min"], 32.5)
        self.assertEqual(minute_line["pts"], 10)
        self.assertEqual(mf.score_outcome(outcome, {"min": 1, "pts": 1}),
                         42.5)
        for label, weights in (("primary", mr.PRIMARY_WEIGHTS),
                               ("alternate", mr.ALTERNATE_WEIGHTS),
                               ("minute_weighted", mr.MINUTE_WEIGHTS)):
            self.assertEqual(mf.score_outcome(outcome, weights),
                             self.defect["expected"][label])
        # Missing discipline/other fields are preserved as explicit None and
        # never zero-filled or scored as complete lines (A17 semantics).
        partial_row = {key: value for key, value in row.items()
                       if key not in ("pf", "tf", "ff")}
        partial_outcome = mf.build_outcome_record(
            partial_row, season="2026")
        self.assertTrue(partial_outcome["playedVerified"])
        for field in ("pf", "tf", "ff"):
            self.assertIsNone(partial_outcome["boxScore"][field])
        self.assertEqual(partial_outcome["boxScore"]["pts"], 10)
        self.assertEqual(partial_outcome["boxScore"]["ast"], 2)
        self.assertIsNone(mf.outcome_line_for_scoring(partial_outcome))
        self.assertIsNone(mf.score_outcome(partial_outcome, mr.PRIMARY_WEIGHTS))
        self.assertIsNone(mf.score_outcome(partial_outcome, mr.MINUTE_WEIGHTS))
        unverified_row = {**row, "disciplineVerified": False}
        unverified = mf.build_outcome_record(unverified_row, season="2026")
        self.assertFalse(unverified["disciplineVerified"])
        self.assertEqual(unverified["boxScore"]["pf"], 2)
        # Manual played outcome with missing minutes: explicit unavailable for
        # every configuration (A17a verified played requires positive finite
        # minutes evidence, even when the scoring rules do not weight minutes).
        missing_minutes = copy.deepcopy(outcome)
        missing_minutes["minutes"] = None
        self.assertEqual(mf.outcome_line_for_scoring(missing_minutes),
                         self.defect["counts"])
        self.assertIsNone(mf.outcome_scoring_line(missing_minutes,
                                                  mr.MINUTE_WEIGHTS))
        self.assertIsNone(mf.score_outcome(missing_minutes, mr.MINUTE_WEIGHTS))
        self.assertIsNone(mf.score_outcome(missing_minutes, mr.PRIMARY_WEIGHTS))
        self.assertNotIn("min", mf.outcome_scoring_line(
            missing_minutes, mr.PRIMARY_WEIGHTS))
        # Invalid supplied rows raise typed central errors, never guess/round.
        with self.assertRaises(sl.ScoringLineError) as context:
            mf.build_outcome_record({**row, "ast": 2.5}, season="2026")
        self.assertEqual(context.exception.code, "invalid_count:ast")
        impossible = {
            **row, "fgm": 5, "fga": 5, "fg3m": 0, "fg3a": 4,
            "ftm": 0, "fta": 0, "pts": 10,
        }
        with self.assertRaises(sl.ScoringLineError) as context:
            mf.build_outcome_record(impossible, season="2026")
        self.assertEqual(context.exception.code,
                         "two_point_makes_exceed_attempts")
        with self.assertRaises(sl.ScoringLineError) as context:
            mf.build_outcome_record({**row, "tpm": 2}, season="2026")
        self.assertEqual(context.exception.code, "conflicting_alias_values")

    def test_fixture_package_three_leagues_and_version_bumps(self):
        package = mf.load_fixture_package(TASK1_FIXTURE_PATH)
        report = mf.validate_fixture_package(package)
        self.assertTrue(report["valid"])
        self.assertEqual(report["minuteWeightedLeagueKeys"], ["fixture_minute"])
        self.assertEqual(len(report["leagueKeys"]), 3)
        self.assertEqual(len(set(report["scoringVersions"].values())), 3)
        self.assertEqual(package["fixtureVersion"], "part2-task1-fixture-2")
        minute_league = package["leagues"]["fixture_minute"]
        self.assertEqual(minute_league["leagueId"],
                         "part2-task1-minute-weighted")
        self.assertEqual(minute_league["scoringVersion"],
                         "cda6783d3aec2c7e")
        self.assertEqual(minute_league["weights"], mr.MINUTE_WEIGHTS)
        self.assertTrue(A17A_FIXTURE.is_file())
        a17 = json.loads(A17A_FIXTURE.read_text(encoding="utf-8"))
        self.assertEqual(
            minute_league["weights"],
            a17["scoringConfigs"]["alternate_minute_weighted"]["weights"])
        for key in ("fixture_primary", "fixture_alternate", "fixture_minute"):
            league = package["leagues"][key]
            dataset = mf.build_fixture_dataset(package, key)
            self.assertEqual(len(dataset["cases"]), 15)
            self.assertEqual(len(dataset["outcomes"]), 5)
            for case in dataset["cases"]:
                self.assertEqual(case["scoringVersion"],
                                 league["scoringVersion"])
                self.assertEqual(case["league"], league["leagueId"])
            if key == "fixture_minute":
                for outcome in dataset["outcomes"].values():
                    if outcome["playedVerified"]:
                        self.assertEqual(
                            mf.score_outcome(outcome, league["weights"]),
                            model.score(
                                {**outcome["boxScore"],
                                 "min": float(outcome["minutes"])},
                                league["weights"]))
        minute_dir = TASK1_FIXTURE_DATASET.parent / "fixture_minute"
        self.assertTrue((minute_dir / "manifest.json").exists())
        self.assertEqual(len(mf.read_feature_dataset(minute_dir)["cases"]), 15)

        # Compatibility version bumps for all affected experimental outputs/
        # caches/fit artifacts; shared wire contracts and default model
        # version/scorer stay unchanged.
        self.assertEqual(mf.CONTRACT_VERSION, "part2-task1-shared-contract-2")
        self.assertEqual(mf.DATASET_VERSION, "part2-task1-feature-dataset-2")
        self.assertEqual(mf.OUTCOME_VERSION, "part2-task1-outcome-record-2")
        self.assertEqual(mf.FIXTURE_VERSION, "part2-task1-fixture-2")
        self.assertEqual(mf.FEATURE_VERSION, "pit-ml-features-2")
        self.assertEqual(mr.REPLAY_VERSION, "part2-task1-ml-replay-2")
        self.assertEqual(mr.SPLIT_MANIFEST_VERSION,
                         "part2-task1-split-manifest-2")
        self.assertEqual(mr.OUTPUT_CONTRACT_VERSION,
                         "part2-task1-candidate-output-2")
        self.assertEqual(mr.ARTIFACT_CONTRACT_VERSION,
                         "part2-task1-artifact-2")
        self.assertEqual(mr.EXPOSURE_CONTRACT_VERSION, "shared-exposure-1")
        self.assertEqual(mr.COMPONENT_CONTRACT_VERSION, "shared-component-1")
        self.assertEqual(mr.LEGACY_ARTIFACT_CONTRACT_VERSIONS,
                         ("part2-task1-artifact-1",))
        self.assertEqual(ff.FOREST_CANDIDATE_VERSION,
                         "part2-task3-forest-weighted-box-lines-2")
        self.assertEqual(ff.RAW_CANDIDATE_VERSION,
                         "part2-task3-recency-role-box-lines-2")
        self.assertEqual(ff.BLEND_CANDIDATE_VERSION,
                         "part2-task3-equal-weight-blend-2")
        self.assertEqual(ff.FOREST_ARTIFACT_VERSION,
                         "part2-task3-forest-artifact-2")
        self.assertEqual(ff.FOREST_EXPORT_VERSION,
                         "part2-task3-development-lines-export-2")
        self.assertEqual(ff.RAW_SIMULATOR_VERSION,
                         "part2-task3-recency-role-raw-simulator-2")
        self.assertEqual(ff.SYNTHETIC_AUDIT_VERSION,
                         "part2-task3-synthetic-audit-2")
        self.assertEqual(mc.COMPOSER_VERSION, "part2-task7-components-2")
        self.assertEqual(mc.CANDIDATE_VERSION, "part2-task7-mock-fixture-2")
        self.assertEqual(mc.PREDICTIONS_EXPORT_VERSION,
                         "part2-task7-fixture-predictions-2")
        self.assertEqual(mc.HEAD_ADAPTER_CONTRACT,
                         "part2-task7-head-adapter-1")
        self.assertEqual(mc.DEPENDENCE_CONTRACT,
                         "part2-task7-dependence-1")
        self.assertEqual(md.CANDIDATE_VERSION,
                         "part2-task2-direct-quantile-2")
        self.assertEqual(md.SCHEMA_VERSION,
                         "part2-task2-direct-quantile-artifact-2")
        self.assertEqual(md.TUNING_VERSION, "part2-task2-direct-tuning-2")
        self.assertEqual(md.DEVELOPMENT_EXPORT_VERSION,
                         "part2-task2-development-score-draws-2")
        self.assertEqual(me.ENSEMBLE_VERSION, "part2-task8-ensemble-3")
        self.assertEqual(me.WEIGHT_METADATA_VERSION,
                         "part2-task8-ensemble-weights-3")
        self.assertEqual(me.CALIBRATION_METADATA_VERSION,
                         "part2-task8-calibration-3")
        self.assertEqual(me.ENSEMBLE_INPUT_CONTRACT_VERSION,
                         "part2-task8-ensemble-input-3")
        self.assertEqual(me.BUNDLE_VERSION,
                         "part2-task8-component-bundle-2")
        self.assertEqual(ms.SHOOTING_VERSION, "part2-task5-shooting-2")
        self.assertEqual(ms.ARTIFACT_VERSION,
                         "part2-task5-shooting-artifact-2")
        self.assertEqual(ms.STREAM_VERSION, "part2-task5-shooting-1")
        self.assertEqual(ms.LEGACY_SHOOTING_VERSIONS,
                         ("part2-task5-shooting-1",))
        self.assertEqual(ms.LEGACY_ARTIFACT_VERSIONS,
                         ("part2-task5-shooting-artifact-1",))
        self.assertEqual(mcounts.MODULE_VERSION, "part2-task6-ml-counts-2")
        self.assertEqual(mcounts.CANDIDATE_VERSION,
                         "part2-task6-counts-2")
        self.assertEqual(mcounts.ARTIFACT_KIND,
                         "part2-task6-count-head-artifact-1")
        self.assertEqual(mcounts.LEGACY_MODULE_VERSIONS,
                         ("part2-task6-ml-counts-1",))
        self.assertEqual(mcounts.LEGACY_CANDIDATE_VERSIONS,
                         ("part2-task6-counts-1",))
        self.assertEqual(mcr.REAL_HEADS_MODULE_VERSION,
                         "part2-task7-real-heads-2")
        self.assertEqual(mcr.REAL_HEADS_DEV_CANDIDATE_VERSION,
                         "part2-task7-real-heads-dev-2")
        self.assertEqual(mcr.REAL_EXPORT_VERSION,
                         "part2-task7-real-head-predictions-2")
        self.assertEqual(mcr.REAL_HEAD_ADAPTER_VERSION,
                         mc.HEAD_ADAPTER_CONTRACT)
        self.assertEqual(model.VERSION, "quarter-role-closing-6")


class ReplayCanonicalContractTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.fixture = load_fixture()
        cls.package = mf.load_fixture_package(TASK1_FIXTURE_PATH)
        cls.minute_dataset = mf.build_fixture_dataset(
            cls.package, "fixture_minute")
        cls.minute_case = cls.minute_dataset["cases"][0]
        cls.primary_dataset = mf.build_fixture_dataset(
            cls.package, "fixture_primary")
        cls.primary_case = cls.primary_dataset["cases"][0]
        cls.defect = fixture_line(cls.fixture,
                                  "defect_32_5_minutes_10_points")

    def test_canonical_leagues_and_label_resolution(self):
        self.assertEqual(set(mr.CANONICAL_LEAGUES),
                         {"primary_sleeper", "alternate_weighted",
                          "minute_weighted"})
        self.assertEqual(mr.PRIMARY_SCORING_VERSION, "37f110a6426b573b")
        self.assertEqual(mr.ALTERNATE_SCORING_VERSION, "4effbd2a355f2e82")
        self.assertEqual(mr.MINUTE_SCORING_VERSION, "cda6783d3aec2c7e")
        self.assertEqual(mr.PRIMARY_WEIGHTS,
                         self.fixture["scoringConfigs"]["primary"]["weights"])
        self.assertEqual(mr.ALTERNATE_WEIGHTS,
                         self.fixture["scoringConfigs"]["alternate"]["weights"])
        self.assertEqual(mr.MINUTE_WEIGHTS,
                         self.fixture["scoringConfigs"]["minute_weighted"]["weights"])
        self.assertEqual(mr.canonical_league_for_scoring_label("primary"),
                         mr.PRIMARY_LEAGUE)
        self.assertEqual(mr.canonical_league_for_scoring_label("alternate"),
                         mr.ALTERNATE_LEAGUE)
        self.assertEqual(mr.canonical_league_for_scoring_label("minute"),
                         mr.MINUTE_LEAGUE)
        self.assertEqual(
            mr.canonical_league_for_scoring_label("minute_weighted"),
            mr.MINUTE_LEAGUE)
        with self.assertRaises(ValueError):
            mr.canonical_league_for_scoring_label("unknown")
        self.assertFalse(sl.requires_minutes(mr.PRIMARY_WEIGHTS))
        self.assertFalse(sl.requires_minutes(mr.ALTERNATE_WEIGHTS))
        self.assertTrue(sl.requires_minutes(mr.MINUTE_WEIGHTS))

    def test_candidate_component_and_baseline_output_validation(self):
        whole = self.fixture["wholeDrawRescore"]
        boxes = whole["boxScoreDraws"]
        minutes = whole["minutesDraws"]
        case = copy.deepcopy(self.minute_case)
        case["seed"] = 4242
        case["league"] = mr.MINUTE_LEAGUE["leagueId"]
        n = len(minutes)
        minute_scores = whole["expectedScores"]["minute_weighted"]
        primary_scores = whole["expectedScores"]["primary"]
        # Coherent box + aligned fractional minutes output under minute rule.
        output = candidate_output(
            case, box_draws=boxes, minutes=minutes, scores=minute_scores,
            weights=mr.MINUTE_WEIGHTS)
        validated = mr.validate_candidate_output(
            output, case, draw_count=n, scoring_weights=mr.MINUTE_WEIGHTS,
            expected_seed=4242)
        self.assertTrue(validated["valid"])
        self.assertTrue(validated["hasBoxScoreDraws"])
        self.assertTrue(validated["hasMinutesDraws"])
        self.assertTrue(validated["requiresMinutes"])
        self.assertFalse(validated["rescored"])
        self.assertEqual(validated["effectiveScoringVersion"],
                         mr.MINUTE_SCORING_VERSION)
        self.assertEqual(validated["scoreDraws"].tolist(), minute_scores)
        self.assertEqual(validated["minutesDraws"].tolist(), minutes)
        # Component output contract central validation rejects the impossible
        # two-point line and accepts the coherent whole box.
        component = {
            "contractVersion": mr.COMPONENT_CONTRACT_VERSION,
            "caseId": case["caseId"], "outcomeId": case["outcomeId"],
            "playerId": case["playerId"], "gameId": case["gameId"],
            "origin": case["origin"],
            "scoringVersion": mr.MINUTE_SCORING_VERSION,
            "scenarioIds": [f"{case['caseId']}::draw::{i:04d}"
                            for i in range(n)],
            "boxScoreDraws": boxes,
            "provenance": {"source": "a16a_test"},
            "seed": 4242,
        }
        report = mr.validate_component_output(
            component, expected_draw_count=n, expected_seed=4242)
        self.assertTrue(report["valid"])
        self.assertEqual(report["canonicalFields"], sorted(model.COUNTS))
        impossible_line = {
            "pts": 10, "fgm": 5, "fga": 5, "fg3m": 0, "fg3a": 4,
            "ftm": 0, "fta": 0, "oreb": 0, "dreb": 0, "ast": 0,
            "stl": 0, "blk": 0, "tov": 0, "pf": 0, "tf": 0, "ff": 0,
        }
        impossible_component = copy.deepcopy(component)
        impossible_component["boxScoreDraws"] = {
            field: [int(value)] * n
            for field, value in impossible_line.items()
        }
        with self.assertRaises(ValueError) as context:
            mr.validate_component_output(
                impossible_component, expected_draw_count=n)
        self.assertIn("two-point", str(context.exception))

        # Rescoreable box output can be rescored under non-minute and minute
        # rules; version mismatch requires allow_rescore.
        primary_output = candidate_output(
            case, box_draws=boxes, minutes=minutes, scores=primary_scores,
            weights=mr.PRIMARY_WEIGHTS,
            scoring_version=mr.PRIMARY_SCORING_VERSION)
        with self.assertRaises(ValueError):
            mr.validate_candidate_output(
                primary_output, case, draw_count=n,
                scoring_weights=mr.MINUTE_WEIGHTS, allow_rescore=False)
        rescored = mr.validate_candidate_output(
            primary_output, case, draw_count=n,
            scoring_weights=mr.MINUTE_WEIGHTS, allow_rescore=True)
        self.assertTrue(rescored["rescored"])
        self.assertEqual(rescored["scoreDraws"].tolist(), minute_scores)
        self.assertEqual(rescored["minutesDraws"].tolist(), minutes)
        minute_output_primary_rescore = mr.validate_candidate_output(
            output, case, draw_count=n, scoring_weights=mr.PRIMARY_WEIGHTS,
            allow_rescore=True)
        self.assertTrue(minute_output_primary_rescore["rescored"])
        self.assertEqual(minute_output_primary_rescore["scoreDraws"].tolist(),
                         primary_scores)
        # Wrong local scoreDraws under matching minute version rejected,
        # within tolerance accepted.
        wrong = dict(output)
        wrong["scoreDraws"] = list(minute_scores)
        wrong["scoreDraws"][0] = float(wrong["scoreDraws"][0]) + 0.02
        with self.assertRaises(ValueError):
            mr.validate_candidate_output(
                wrong, case, draw_count=n,
                scoring_weights=mr.MINUTE_WEIGHTS)
        within = dict(output)
        within["scoreDraws"] = list(minute_scores)
        within["scoreDraws"][0] = float(within["scoreDraws"][0]) + 0.005
        self.assertTrue(mr.validate_candidate_output(
            within, case, draw_count=n,
            scoring_weights=mr.MINUTE_WEIGHTS)["valid"])
        # Missing minutes under minute rule is explicit unavailable.
        missing_minutes_output = dict(output)
        missing_minutes_output.pop("minutesDraws")
        with self.assertRaises(sl.ScoringLineError) as context:
            mr.validate_candidate_output(
                missing_minutes_output, case, draw_count=n,
                scoring_weights=mr.MINUTE_WEIGHTS)
        self.assertEqual(context.exception.code, "missing_minutes")
        # Direct score-only outputs have no box/minutes and cannot be rescored
        # under different weights; minutes may never be invented.
        direct_output = candidate_output(
            case, scores=[float(minute_scores[0])] * n,
            weights=mr.MINUTE_WEIGHTS)
        direct_validated = mr.validate_candidate_output(
            direct_output, case, draw_count=n,
            scoring_weights=mr.MINUTE_WEIGHTS, expected_seed=4242)
        self.assertTrue(direct_validated["valid"])
        self.assertFalse(direct_validated["hasBoxScoreDraws"])
        self.assertFalse(direct_validated["hasMinutesDraws"])
        with self.assertRaises(ValueError):
            mr.validate_candidate_output(
                {**direct_output, "minutesDraws": minutes}, case,
                draw_count=n, scoring_weights=mr.MINUTE_WEIGHTS)
        with self.assertRaises(ValueError):
            mr.validate_candidate_output(
                direct_output, case, draw_count=n,
                scoring_weights=mr.PRIMARY_WEIGHTS, allow_rescore=True)
        # Baseline predictor box path validates/rescores minutes centrally;
        # score-only baseline rejects invented minutes and rescoring.
        class StaticBaseline:
            def __init__(self, payload):
                self.payload = payload

            def predict(self, case, draw_count=320, seed=0,
                        scoring_weights=None):
                return copy.deepcopy(self.payload)

        box_baseline = {
            "boxScoreDraws": boxes, "minutesDraws": minutes,
            "scenarioIds": component["scenarioIds"], "seed": 4242,
            "scoringVersion": mr.MINUTE_SCORING_VERSION,
            "forecastBasis": "static_box_baseline",
            "coverage": {"status": "usable"},
            "provenance": {"source": "test"},
        }
        result = mr._baseline_predict(StaticBaseline(box_baseline), case, n,
                                      4242, mr.MINUTE_WEIGHTS)
        self.assertEqual(result["scoreDraws"].tolist(), minute_scores)
        no_minutes_baseline = copy.deepcopy(box_baseline)
        no_minutes_baseline.pop("minutesDraws")
        with self.assertRaises(sl.ScoringLineError) as context:
            mr._baseline_predict(StaticBaseline(no_minutes_baseline), case, n,
                                 4242, mr.MINUTE_WEIGHTS)
        self.assertEqual(context.exception.code, "missing_minutes")
        score_baseline = {
            "scoreDraws": [48.8] * n,
            "scoringVersion": mr.MINUTE_SCORING_VERSION,
            "forecastBasis": "static_score_baseline",
            "coverage": {"status": "usable"},
            "provenance": {"source": "test"},
        }
        accepted = mr._baseline_predict(
            StaticBaseline(score_baseline), case, n, 4242, mr.MINUTE_WEIGHTS)
        self.assertEqual(accepted["scoreDraws"].tolist(), [48.8] * n)
        with self.assertRaises(ValueError):
            mr._baseline_predict(
                StaticBaseline({**score_baseline, "minutesDraws": minutes}),
                case, n, 4242, mr.MINUTE_WEIGHTS)
        with self.assertRaises(ValueError):
            mr._baseline_predict(
                StaticBaseline({**score_baseline,
                                "scoringVersion": mr.PRIMARY_SCORING_VERSION}),
                case, n, 4242, mr.MINUTE_WEIGHTS)

    def test_recent_empirical_baseline_and_freeze_thresholds_minute_rules(self):
        defect_row = copy.deepcopy(self.fixture["defectReproduction"]["row"])
        valid_one = outcome_from_row(
            {**defect_row, "date": "2027-01-05", "game": "g1",
             "player": "p1"},
            league=mr.MINUTE_LEAGUE["leagueId"])
        second_line = dict(self.defect["counts"])
        second_line.update({"pts": 14, "fgm": 6, "fga": 12, "fg3m": 1,
                            "fg3a": 3, "ftm": 1, "fta": 2})
        valid_two = outcome_from_row(
            {**defect_row, **second_line, "date": "2027-01-06",
             "game": "g2", "player": "p1", "min": 20.0},
            league=mr.MINUTE_LEAGUE["leagueId"])
        missing_minutes = copy.deepcopy(valid_two)
        missing_minutes["outcomeId"] = "2027-01-07|g3|p1"
        missing_minutes["minutes"] = None
        # Deliberate D33 corrupt-box control: shooting totals contradict the
        # points identity and the two-point attempt inequality.
        corrupt_box = copy.deepcopy(valid_two)
        corrupt_box["outcomeId"] = "2027-01-08|g4|p1"
        corrupt_box["boxScore"] = {**second_line, "fgm": 5, "fga": 5,
                                   "fg3m": 0, "fg3a": 4, "pts": 10}
        # Deliberate A16a invalid-line control: D33 box identities still hold
        # (derived fields are not part of the box-consistency contract), but
        # the supplied rebound total contradicts oreb + dreb.
        malformed_line = copy.deepcopy(valid_two)
        malformed_line["outcomeId"] = "2027-01-09|g5|p1"
        malformed_line["boxScore"] = {**second_line, "reb": 999}
        outcomes = {valid_one["outcomeId"]: valid_one,
                    valid_two["outcomeId"]: valid_two,
                    missing_minutes["outcomeId"]: missing_minutes,
                    corrupt_box["outcomeId"]: corrupt_box,
                    malformed_line["outcomeId"]: malformed_line}
        expected_scores = {
            mf.score_outcome(valid_one, mr.MINUTE_WEIGHTS),
            mf.score_outcome(valid_two, mr.MINUTE_WEIGHTS),
        }
        self.assertIn(48.8, expected_scores)
        baseline = mr.RecentEmpiricalBaseline(
            outcomes, scoring_weights=mr.MINUTE_WEIGHTS)
        case = {"caseId": "c1", "outcomeId": "o1", "origin":
                "2027-01-09T12:00:00+00:00", "targetDate": "2027-01-10",
                "knownDateBound": "2027-01-10", "gameId": "gx",
                "playerId": "p1", "featureVersion": mf.FEATURE_VERSION,
                "league": mr.MINUTE_LEAGUE["leagueId"], "seed": 9}
        predicted = baseline.predict(case, 32, 7, mr.MINUTE_WEIGHTS)
        self.assertIsNotNone(predicted)
        self.assertEqual(predicted["provenance"]["historyOutcomes"], 2)
        self.assertTrue(set(predicted["scoreDraws"].tolist()).issubset(
            expected_scores))
        # Only invalid/corrupt/missing-minute outcomes -> explicit unavailable
        # (None).
        unreliable = mr.RecentEmpiricalBaseline(
            {missing_minutes["outcomeId"]: missing_minutes,
             corrupt_box["outcomeId"]: corrupt_box,
             malformed_line["outcomeId"]: malformed_line},
            scoring_weights=mr.MINUTE_WEIGHTS)
        self.assertIsNone(unreliable.predict(case, 8, 7, mr.MINUTE_WEIGHTS))
        self.assertIsNone(mr._baseline_predict(
            unreliable, case, 8, 7, mr.MINUTE_WEIGHTS))
        # Non-minute rules still score complete rows without minutes, while
        # invalid lines are skipped.
        primary_baseline = mr.RecentEmpiricalBaseline(
            outcomes, scoring_weights=mr.PRIMARY_WEIGHTS)
        primary_pred = primary_baseline.predict(case, 16, 7, mr.PRIMARY_WEIGHTS)
        # A17a verified played requires positive finite minutes even for
        # non-minute scoring rules: the missing-minutes row is unavailable.
        self.assertEqual(primary_pred["provenance"]["historyOutcomes"], 2)
        self.assertTrue(set(primary_pred["scoreDraws"].tolist()).issubset({
            mf.score_outcome(valid_one, mr.PRIMARY_WEIGHTS),
            mf.score_outcome(valid_two, mr.PRIMARY_WEIGHTS),
        }))
        self.assertIsNone(mf.score_outcome(missing_minutes, mr.PRIMARY_WEIGHTS))
        # D33 classifies the contradictory shooting totals as corrupt evidence
        # before scoring, while the malformed rebound field survives D33 and
        # is rejected by the canonical A16a scoring-line validator.
        corrupt_evidence = mf.outcome_evidence(corrupt_box, mr.MINUTE_WEIGHTS)
        self.assertEqual(corrupt_evidence["resultState"],
                         "corrupt_contradictory")
        self.assertIn("BOX_CONSISTENCY_FAILED", corrupt_evidence["reasons"])
        self.assertIn("BOX_POINTS_IDENTITY_FAILED",
                      corrupt_evidence["reasons"])
        with self.assertRaises(sl.ScoringLineError) as malformed_error:
            mf.score_outcome(malformed_line, mr.MINUTE_WEIGHTS)
        self.assertEqual(malformed_error.exception.code,
                         "rebound_identity_failed")
        # Frozen thresholds use minute-aware outcome actuals (48.8, not
        # counts-only 16.3 or primary 10.5).
        frozen = mr.freeze_thresholds(
            outcomes, scoring_weights=mr.MINUTE_WEIGHTS,
            before_date="2027-01-10")
        self.assertEqual(frozen["sourceOutcomeCount"], 2)
        # The corrupt box is excluded by D33; only the A16a-malformed line is
        # counted as an invalid supplied outcome.
        self.assertEqual(frozen["invalidOutcomeCount"], 1)
        self.assertEqual(frozen["excludedOutcomeCount"], 2)
        self.assertEqual(
            frozen["excludedOutcomeReasons"],
            {"BOX_CONSISTENCY_FAILED": 1,
             "MISSING_MINUTES_FOR_PLAYED_STATUS": 1})
        self.assertEqual(
            frozen["thresholds"],
            calibration.score_thresholds(sorted(expected_scores)))
        self.assertNotEqual(frozen["thresholds"], [10.5])
        self.assertNotEqual(frozen["thresholds"], [16.3])

    def test_common_replay_actual_candidate_consistency_minute_rules(self):
        defect_row = copy.deepcopy(self.fixture["defectReproduction"]["row"])
        day = "2027-01-10"
        case = output_case(
            day, "p1", "g1", scoring_version=mr.MINUTE_SCORING_VERSION,
            scoring_weights=mr.MINUTE_WEIGHTS,
            league=mr.MINUTE_LEAGUE["leagueId"],
            split="reserved_diagnostic")
        outcome = outcome_from_row(
            {**defect_row, "date": day, "game": "g1", "player": "p1"},
            league=mr.MINUTE_LEAGUE["leagueId"])
        outcomes = {outcome["outcomeId"]: outcome}
        units = {field: [int(value)] * 4 for field, value in
                 self.defect["counts"].items()}
        units = {field: [0] * 4 for field in model.COUNTS}

        def scripted_candidate(box_fields, minutes_draws, score_draws):
            class Candidate:
                candidateId = "a16a_replay_candidate"
                candidateVersion = "test-1"

                def fit(self, training_cases, training_outcomes, **kwargs):
                    return self

                def predict(self, case, draw_count=320, seed=0,
                            scoring_weights=None):
                    weights = dict(scoring_weights or mr.MINUTE_WEIGHTS)
                    return candidate_output(
                        case, box_draws=box_fields, minutes=minutes_draws,
                        scores=score_draws, weights=weights)
            return Candidate()

        zero_candidate = scripted_candidate(units, [0.0] * 4, [0.0] * 4)
        result = mr.run_replay(
            zero_candidate, cases=[copy.deepcopy(case)], outcomes=outcomes,
            evaluation_split="reserved_diagnostic", training_split="training",
            draw_count=4, scoring_weights=mr.MINUTE_WEIGHTS,
            scoring_version=mr.MINUTE_SCORING_VERSION,
            league=mr.MINUTE_LEAGUE["leagueId"], fit=False,
            thresholds=[40.0], bootstrap_replicates=5,
            include_case_lists=True)
        self.assertEqual(result["caseCounts"]["scoredPlayedCases"], 1)
        metrics = result["metrics"]["pooledScored"]["metrics"]
        # Actual minute-aware outcome score is 48.8, not counts-only 16.3.
        self.assertAlmostEqual(metrics["crps"], 48.8, places=9)
        self.assertAlmostEqual(metrics["strictBeatBrier"], 1.0, places=9)
        self.assertEqual(
            result["caseIdsByPredictionStatus"]["usable"],
            [case["caseId"]])
        matching_boxes = {
            field: [int(self.defect["counts"][field])] * 4
            for field in model.COUNTS
        }
        matching_candidate = scripted_candidate(
            matching_boxes, [32.5] * 4, [48.8] * 4)
        matching = mr.run_replay(
            matching_candidate, cases=[copy.deepcopy(case)],
            outcomes=outcomes,
            evaluation_split="reserved_diagnostic",
            training_split="training", draw_count=4,
            scoring_weights=mr.MINUTE_WEIGHTS,
            scoring_version=mr.MINUTE_SCORING_VERSION,
            league=mr.MINUTE_LEAGUE["leagueId"], fit=False,
            thresholds=[40.0], bootstrap_replicates=5)
        matching_metrics = matching["metrics"]["pooledScored"]["metrics"]
        self.assertAlmostEqual(matching_metrics["crps"], 0.0, places=9)
        self.assertAlmostEqual(matching_metrics["strictBeatBrier"], 0.0,
                               places=9)
        # Missing minutes actual is explicit unavailable, never zero-filled.
        unavailable_outcome = copy.deepcopy(outcome)
        unavailable_outcome["minutes"] = None
        unavailable_case = copy.deepcopy(case)
        unavailable = mr.run_replay(
            matching_candidate, cases=[unavailable_case],
            outcomes={unavailable_outcome["outcomeId"]: unavailable_outcome},
            evaluation_split="reserved_diagnostic",
            training_split="training", draw_count=4,
            scoring_weights=mr.MINUTE_WEIGHTS,
            scoring_version=mr.MINUTE_SCORING_VERSION,
            league=mr.MINUTE_LEAGUE["leagueId"], fit=False,
            thresholds=[40.0], bootstrap_replicates=5)
        self.assertEqual(
            unavailable["caseCounts"]["outcomeExcludedActualUnavailable"], 1)
        self.assertEqual(unavailable["caseCounts"]["scoredPlayedCases"], 0)
        self.assertEqual(
            unavailable["statusCounts"]["outcomeExcludedActualUnavailable"], 1)

    def test_legacy_artifact_read_only_and_current_versions(self):
        with tempfile.TemporaryDirectory(prefix="a16a-artifact-") as tmp:
            directory = Path(tmp) / "current"
            manifest = mr.save_artifact(
                directory, {"kind": "a16a_test"}, candidate_id="cand",
                candidate_version="v1", training_cutoff="2026-09-30",
                source_versions={"source": "test"},
                arrays={"x": np.asarray([1.0, 2.5])})
            self.assertEqual(manifest["artifactContractVersion"],
                             mr.ARTIFACT_CONTRACT_VERSION)
            before = {path.name: path.read_bytes()
                      for path in directory.iterdir()}
            loaded = mr.load_artifact(directory, read_only=True)
            self.assertEqual(loaded["payload"], {"kind": "a16a_test"})
            self.assertEqual(loaded["arrays"]["x"].tolist(), [1.0, 2.5])
            after = {path.name: path.read_bytes()
                     for path in directory.iterdir()}
            self.assertEqual(before, after)
            # A16b/A01a reconciled legacy policy: intact-hash non-authoritative
            # v1 manifests without training outcomes remain loadable read-only
            # for adapter identification/rescore, but are never origin-validated
            # as authoritative evidence.  Authoritative/training legacy v1
            # manifests must be refit and re-exported under v2.
            manifest_path = directory / "artifact_manifest.json"
            body = json.loads(manifest_path.read_text(encoding="utf-8"))
            body["artifactContractVersion"] = "part2-task1-artifact-1"
            body["manifestSha256"] = mr.canonical_sha256(
                {key: value for key, value in body.items()
                 if key != "manifestSha256"})
            manifest_path.write_text(
                json.dumps(body, indent=2, sort_keys=True) + "\n",
                encoding="utf-8")
            loaded_legacy = mr.load_artifact(directory, read_only=True)
            self.assertEqual(
                loaded_legacy["manifest"]["artifactContractVersion"],
                "part2-task1-artifact-1")
            with self.assertRaisesRegex(ValueError, "legacy artifact"):
                mr.validate_artifact_origin(
                    body, origin="2026-10-01T12:00:00+00:00")
            authoritative_legacy = copy.deepcopy(body)
            authoritative_legacy["fitManifest"] = {
                **authoritative_legacy["fitManifest"],
                "authoritative": True,
                "trainingOutcomeIds": ["2026-09-30|g-train|p-train"],
            }
            authoritative_legacy["manifestSha256"] = mr.canonical_sha256(
                {key: value for key, value in authoritative_legacy.items()
                 if key != "manifestSha256"})
            manifest_path.write_text(
                json.dumps(authoritative_legacy, indent=2, sort_keys=True) + "\n",
                encoding="utf-8")
            with self.assertRaisesRegex(
                    ValueError,
                    "legacy artifact contract version .* re-export"):
                mr.load_artifact(directory, read_only=True)
            # Restore non-authoritative legacy body before unsupported-version check.
            manifest_path.write_text(
                json.dumps(body, indent=2, sort_keys=True) + "\n",
                encoding="utf-8")
            # Unsupported contract version rejects.
            body["artifactContractVersion"] = "future-artifact-99"
            body["manifestSha256"] = mr.canonical_sha256(
                {key: value for key, value in body.items()
                 if key != "manifestSha256"})
            manifest_path.write_text(
                json.dumps(body, indent=2, sort_keys=True) + "\n",
                encoding="utf-8")
            with self.assertRaises(ValueError):
                mr.load_artifact(directory)

    def test_released_model_default_path_and_comparator_parity(self):
        # Default/released imports never load experimental modules or the
        # central experimental helper.
        env = dict(os.environ)
        env["PYTHONPATH"] = str(ROOT)
        env["OMP_NUM_THREADS"] = "2"
        env["OPENBLAS_NUM_THREADS"] = "2"
        env["MKL_NUM_THREADS"] = "2"
        env["NUMEXPR_NUM_THREADS"] = "2"
        probe = subprocess.run(
            [sys.executable, "-c",
             "import sys; from fantasy_projections import model, "
             "replay_origin, calibration; bad=[m for m in sys.modules if "
             "m.startswith('fantasy_projections.') and "
             "(m.split('.')[-1].startswith('ml_') or "
             "m.endswith('scoring_line'))]; assert not bad, bad; "
             "assert 'sklearn' not in sys.modules; print('released-only')"],
            cwd=ROOT, env=env, capture_output=True, text=True, timeout=120)
        self.assertEqual(probe.returncode, 0, probe.stderr)
        self.assertEqual(probe.stdout.strip(), "released-only")
        # Released scorer rules/versions unchanged; existing league parity.
        self.assertEqual(model.VERSION, "quarter-role-closing-6")
        self.assertEqual(model.SIMULATION_SEED_VERSION,
                         "quarter-conditional-3")
        self.assertEqual(model.scoring_version(mr.PRIMARY_WEIGHTS),
                         "37f110a6426b573b")
        self.assertEqual(model.scoring_version(mr.ALTERNATE_WEIGHTS),
                         "4effbd2a355f2e82")
        self.assertEqual(model.scoring_version(mr.MINUTE_WEIGHTS),
                         "cda6783d3aec2c7e")
        _, primary_cents = model.scoring_terms(
            tuple(mr.PRIMARY_WEIGHTS.items()))
        _, alternate_cents = model.scoring_terms(
            tuple(mr.ALTERNATE_WEIGHTS.items()))
        _, minute_cents = model.scoring_terms(
            tuple(mr.MINUTE_WEIGHTS.items()))
        self.assertTrue(primary_cents)
        self.assertTrue(alternate_cents)
        self.assertFalse(minute_cents)
        for line in self.fixture["canonicalLines"]:
            outcome = outcome_from_row(
                {**self.fixture["defectReproduction"]["row"],
                 **line["counts"], "min": line["minutes"],
                 "date": "2027-01-05", "game": line["id"],
                 "player": "p1"},
                league=mr.PRIMARY_LEAGUE["leagueId"])
            self.assertEqual(
                mf.score_outcome(outcome, mr.PRIMARY_WEIGHTS),
                line["expected"]["primary"])
            self.assertEqual(
                mf.score_outcome(outcome, mr.ALTERNATE_WEIGHTS),
                line["expected"]["alternate"])
            self.assertEqual(
                mf.score_outcome(outcome, mr.MINUTE_WEIGHTS),
                line["expected"]["minute_weighted"])

        # Normal released model forecast uses the unchanged released scorer and
        # preserves paired minutes through calibration rank indices.
        rows = []
        for index in range(24):
            day = (date(2026, 11, 1) + timedelta(days=index)).isoformat()
            fgm = index + 1
            fga = index + 4
            fg3a = 2 if index >= 1 else 1
            fg3m = 1
            minutes = 15.0 + index * 0.75
            rows.append({
                "game": f"g{index}", "date": day, "player": "p0",
                "team": "DEN", "opponent": "LAL", "min": minutes,
                "starter": True, "status": "played", "fga": fga,
                "fgm": fgm, "fg3a": fg3a, "fg3m": fg3m, "fta": 2,
                "ftm": 1, "oreb": 1, "dreb": 3, "ast": index % 5,
                "stl": 1, "blk": 0, "tov": 1, "pf": 2, "tf": 0, "ff": 0,
                "pts": 2 * fgm + fg3m + 1,
            })
        player = {"id": "p0", "team": "DEN", "week": 8}
        game = {"id": "gX", "week": 8, "date": "2026-12-10",
                "home": "DEN", "away": "LAL"}
        cdf = list(np.linspace(0.0, 1.0, len(calibration.GRID)))
        raw = model.forecast(
            player, game, rows, mr.PRIMARY_WEIGHTS, None, n=64, seed=123,
            calibration={"cdf": None, "historicalWeight": 1.0})
        calibrated = model.forecast(
            player, game, rows, mr.PRIMARY_WEIGHTS, None, n=64, seed=123,
            calibration={"cdf": cdf, "historicalWeight": 1.0})
        indices = calibration.weighted_draws(
            np.asarray(raw["_draws"], dtype=float), cdf)
        permutation = np.random.default_rng(123 + 1).permutation(indices)
        np.testing.assert_allclose(
            calibrated["_draws"],
            np.asarray(raw["_draws"])[permutation], atol=1e-12)
        np.testing.assert_allclose(
            calibrated["_minutesDraws"],
            np.asarray(raw["_minutesDraws"])[permutation], atol=1e-12)
        score_to_minutes = {}
        score_to_minutes_minute = {}
        for row in rows:
            counts = {field: int(row[field]) for field in model.COUNTS}
            score = round(float(model.score(counts, mr.PRIMARY_WEIGHTS)), 6)
            score_to_minutes.setdefault(score, set()).add(
                round(float(row["min"]), 6))
            minute_score = round(float(sl.score_scoring_line(
                counts, mr.MINUTE_WEIGHTS, minutes=row["min"])), 6)
            self.assertEqual(
                minute_score,
                round(float(model.score(
                    {**counts, "min": float(row["min"])},
                    mr.MINUTE_WEIGHTS)), 6))
            score_to_minutes_minute.setdefault(minute_score, set()).add(
                round(float(row["min"]), 6))
        self.assertEqual(len(score_to_minutes), len(rows))
        for score, minutes in zip(raw["_draws"], raw["_minutesDraws"]):
            self.assertIn(round(float(minutes), 6),
                          score_to_minutes[round(float(score), 6)])
        for score, minutes in zip(calibrated["_draws"],
                                  calibrated["_minutesDraws"]):
            self.assertIn(round(float(minutes), 6),
                          score_to_minutes[round(float(score), 6)])
        minute_raw = model.forecast(
            player, game, rows, mr.MINUTE_WEIGHTS, None, n=64, seed=123,
            calibration={"cdf": None, "historicalWeight": 1.0})
        for score, minutes in zip(minute_raw["_draws"],
                                  minute_raw["_minutesDraws"]):
            self.assertIn(round(float(minutes), 6),
                          score_to_minutes_minute[round(float(score), 6)])
        self.assertNotEqual(raw["_draws"], minute_raw["_draws"])


class ForestMinuteContractTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.forest, cls.outcomes, _donors = ff.build_synthetic_audit_candidate()
        pool_arrays, _invalid = ff._build_pool_arrays(cls.outcomes)
        # Replace donor minutes with fractional values to audit preservation.
        pool_arrays = dict(pool_arrays)
        pool_arrays["poolMinutes"] = np.asarray(
            [36.25, 22.5, 12.75], dtype=np.float64)
        cls.forest._set_pool_arrays(pool_arrays)
        cls.case_a = ff._audit_case(
            "case", feature_values={cls.forest._selected_columns[0]: 0.0,
                                    cls.forest._selected_columns[1]: 0.0})
        cls.case_thin = ff._audit_case(
            "case", feature_values={cls.forest._selected_columns[0]: 10.0,
                                    cls.forest._selected_columns[1]: 0.0},
            player="pB", game="gB")
        cls.line_by_key = {}
        for index in range(cls.forest.pool_count):
            line = tuple(int(value) for value in
                         cls.forest._pool_lines[index])
            cls.line_by_key[line] = float(cls.forest._pool_minutes[index])

    def test_forest_donor_validation_pool_and_minute_scoring_cache(self):
        valid_outcome = next(iter(self.outcomes.values()))
        record, reason = ff.validate_outcome_donor(valid_outcome)
        self.assertIsNone(reason)
        self.assertIn(record["minutes"], {36.0, 22.0, 12.0})
        impossible = copy.deepcopy(valid_outcome)
        impossible["boxScore"] = {
            **impossible["boxScore"], "pts": 10, "fgm": 5, "fga": 5,
            "fg3m": 0, "fg3a": 4, "ftm": 0, "fta": 0,
        }
        record, reason = ff.validate_outcome_donor(impossible)
        self.assertIsNone(record)
        self.assertEqual(reason, "two_point_makes_exceed_attempts")
        missing_minutes = copy.deepcopy(valid_outcome)
        missing_minutes["minutes"] = None
        record, reason = ff.validate_outcome_donor(missing_minutes)
        self.assertIsNone(record)
        self.assertEqual(reason, "missing_or_nonpositive_minutes")
        incomplete = copy.deepcopy(valid_outcome)
        incomplete["boxScore"].pop("pf")
        record, reason = ff.validate_outcome_donor(incomplete)
        self.assertIsNone(record)
        self.assertEqual(reason, "incomplete_required_scoring_fields")
        unverified = copy.deepcopy(valid_outcome)
        unverified["disciplineVerified"] = False
        record, reason = ff.validate_outcome_donor(unverified)
        self.assertIsNone(reason)
        self.assertEqual(record["disciplineVerified"], 0)
        self.assertEqual(record["line"].tolist(), [
            int(valid_outcome["boxScore"][field]) for field in model.COUNTS])
        self.assertEqual(self.forest._pool_minutes.tolist(),
                         [36.25, 22.5, 12.75])
        # Minute-weighted prediction pairs each sampled donor box row with its
        # own donor minutes and recomputes centrally; cache keyed by version.
        self.forest._pool_scoring_cache.clear()
        minute_out = self.forest.predict(
            self.case_a, draw_count=64, seed=777,
            scoring_weights=mr.MINUTE_WEIGHTS,
            metadata={"includeDonorWeights": True})
        self.assertEqual(minute_out["scoringVersion"],
                         mr.MINUTE_SCORING_VERSION)
        self.assertEqual(minute_out["provenance"]["donorWeights"],
                         {"2026-01-01|gA|pA": 2.0 / 3.0,
                          "2026-01-02|gB|pB": 1.0 / 3.0})
        self.assertIn(mr.MINUTE_SCORING_VERSION,
                      self.forest._pool_scoring_cache)
        minute_scores = np.asarray(minute_out["scoreDraws"], dtype=float)
        boxes = {field: minute_out["boxScoreDraws"][field]
                 for field in model.COUNTS}
        rescored = sl.score_box_arrays(
            boxes, mr.MINUTE_WEIGHTS, minutes=minute_out["minutesDraws"])
        np.testing.assert_allclose(minute_scores, rescored, atol=1e-12)
        for index in range(64):
            line = tuple(int(boxes[field][index])
                         for field in model.COUNTS)
            expected_minutes = self.line_by_key[line]
            self.assertEqual(float(minute_out["minutesDraws"][index]),
                             expected_minutes)
            self.assertEqual(
                float(minute_scores[index]),
                model.score({**{field: int(boxes[field][index])
                                for field in model.COUNTS},
                             "min": expected_minutes},
                            mr.MINUTE_WEIGHTS))
        self.assertTrue({77.65, 35.4}.issubset(set(minute_scores.tolist())))
        # Primary/alternate output over the same donor boxes matches exact
        # count-only model scoring and never uses rounded minutes.
        primary_out = self.forest.predict(
            self.case_a, draw_count=64, seed=777,
            scoring_weights=mr.PRIMARY_WEIGHTS)
        np.testing.assert_allclose(
            primary_out["boxScoreDraws"]["pts"],
            minute_out["boxScoreDraws"]["pts"])
        primary_boxes = {
            field: primary_out["boxScoreDraws"][field]
            for field in model.COUNTS
        }
        np.testing.assert_allclose(
            primary_out["scoreDraws"],
            sl.score_box_arrays(primary_boxes, mr.PRIMARY_WEIGHTS),
            atol=1e-12)
        self.assertFalse(np.allclose(primary_out["scoreDraws"],
                                     minute_out["scoreDraws"]))
        self.assertIn(mr.PRIMARY_SCORING_VERSION,
                      self.forest._pool_scoring_cache)
        # Replacing the pool clears cached scored arrays; save/load roundtrip
        # preserves fractional donor minutes and recomputes per version.
        pool_arrays, _ = ff._build_pool_arrays(self.outcomes)
        pool_arrays = dict(pool_arrays)
        pool_arrays["poolMinutes"] = np.asarray(
            [36.25, 22.5, 12.75], dtype=np.float64)
        self.forest._set_pool_arrays(pool_arrays)
        self.assertEqual(self.forest._pool_scoring_cache, {})
        with tempfile.TemporaryDirectory(prefix="a16a-forest-") as tmp:
            path = Path(tmp) / "artifact"
            self.forest.save(path)
            loaded = ff.ForestDonorCandidate().load(path, read_only=True)
            self.assertEqual(loaded._pool_scoring_cache, {})
            loaded_out = loaded.predict(
                self.case_a, draw_count=64, seed=777,
                scoring_weights=mr.MINUTE_WEIGHTS)
            np.testing.assert_allclose(loaded_out["minutesDraws"],
                                       minute_out["minutesDraws"], atol=1e-12)
            np.testing.assert_allclose(loaded_out["scoreDraws"],
                                       minute_out["scoreDraws"], atol=1e-12)
            self.assertIn(mr.MINUTE_SCORING_VERSION,
                          loaded._pool_scoring_cache)

    def test_forest_development_export_fractional_minutes_and_draw_rescore(self):
        outcomes = dict(self.outcomes)
        line_actual = ff._audit_line(
            pts=18, fgm=7, fga=14, fg3m=2, fg3a=4, ftm=2, fta=2,
            oreb=2, dreb=5, ast=4, stl=1, blk=1, tov=2, pf=2)
        actual_outcome = ff._audit_outcome(
            self.case_a["targetDate"], self.case_a["gameId"],
            self.case_a["playerId"], self.case_a["team"], 33.5, line_actual)
        outcomes[actual_outcome["outcomeId"]] = actual_outcome
        with tempfile.TemporaryDirectory(prefix="a16a-forest-export-") as tmp:
            export_dir = Path(tmp) / "export"
            summary = ff.export_development_fold_lines(
                {5: self.forest}, {5: [self.case_a, self.case_thin]},
                outcomes, output_dir=export_dir, draw_count=12,
                artifact_info={"fold5": {
                    "manifestSha256": "synthetic-manifest-sha",
                    "path": "synthetic-artifact"}})
            verification = ff.verify_development_export(export_dir)
            self.assertTrue(verification["verified"])
            self.assertEqual(verification["caseCount"], 2)
            self.assertEqual(verification["drawCount"], 12)
            self.assertEqual(verification["folds"], [5])
            self.assertEqual(
                verification["scoringConfigsVerified"],
                ["alternate", "minute", "primary"])
            for key in ("maxPrimaryLineScoreDiff",
                        "maxAlternateLineScoreDiff",
                        "maxMinuteLineScoreDiff"):
                self.assertEqual(verification[key], 0.0)
            self.assertEqual(summary["manifestSha256"],
                             verification["manifestSha256"])
            manifest = json.loads(
                (export_dir / "manifest.json").read_text(encoding="utf-8"))
            self.assertEqual(manifest["exportVersion"],
                             ff.FOREST_EXPORT_VERSION)
            for label, version in (
                    ("primary", mr.PRIMARY_SCORING_VERSION),
                    ("alternate", mr.ALTERNATE_SCORING_VERSION),
                    ("minute", mr.MINUTE_SCORING_VERSION)):
                self.assertEqual(
                    manifest["scoringConfigs"][label]["scoringVersion"],
                    version)
            with np.load(export_dir / "development_lines.npz",
                         allow_pickle=False) as archive:
                arrays = {key: archive[key] for key in archive.files}
            line_table = arrays["lineTable"]
            line_minutes = arrays["lineMinutes"]
            draw_indices = arrays["drawLineIndex"]
            self.assertEqual(line_table.shape, (3, len(model.COUNTS)))
            self.assertEqual(draw_indices.shape, (2, 12))
            self.assertEqual(line_minutes.dtype, np.float64)
            self.assertEqual(line_minutes.tolist(), [36.25, 22.5, 12.75])
            line_boxes = {field: line_table[:, column]
                          for column, field in enumerate(model.COUNTS)}
            # Independent rescore of the exported line table under all three
            # canonical configurations (minutes paired per line row).
            for label, weights, stored_key in (
                    ("primary", mr.PRIMARY_WEIGHTS, "lineScoresPrimary"),
                    ("alternate", mr.ALTERNATE_WEIGHTS,
                     "lineScoresAlternate"),
                    ("minute", mr.MINUTE_WEIGHTS, "lineScoresMinute")):
                expected = sl.score_box_arrays(
                    line_boxes, weights, minutes=line_minutes)
                np.testing.assert_allclose(
                    expected, arrays[stored_key], atol=1e-12)
                direct = [
                    model.score(
                        {**{field: int(line_table[row, column])
                            for column, field in enumerate(model.COUNTS)},
                         "min": float(line_minutes[row])}, weights)
                    for row in range(line_table.shape[0])
                ]
                np.testing.assert_allclose(
                    arrays[stored_key], direct, atol=1e-12)
            # Independent rescore of every exported draw under all three
            # configurations and alignment with candidate donor indexing.
            flat_indices = draw_indices.ravel()
            draw_boxes = {
                field: line_table[flat_indices, column]
                for column, field in enumerate(model.COUNTS)
            }
            draw_minutes = line_minutes[flat_indices]
            for label, weights, stored_key in (
                    ("primary", mr.PRIMARY_WEIGHTS, "lineScoresPrimary"),
                    ("alternate", mr.ALTERNATE_WEIGHTS,
                     "lineScoresAlternate"),
                    ("minute", mr.MINUTE_WEIGHTS, "lineScoresMinute")):
                rescored = sl.score_box_arrays(
                    draw_boxes, weights, minutes=draw_minutes)
                np.testing.assert_allclose(
                    rescored, arrays[stored_key][flat_indices], atol=1e-12)
            sorted_cases = sorted(
                [self.case_a, self.case_thin],
                key=lambda item: (str(item["targetDate"]),
                                  str(item["origin"]),
                                  str(item["gameId"]),
                                  str(item["playerId"])))
            for row_index, case in enumerate(sorted_cases):
                simulation = self.forest.simulate_case(
                    case, draw_count=12, seed=int(case["seed"]),
                    scoring_weights=mr.PRIMARY_WEIGHTS)
                output = simulation["output"]
                exported_minutes = line_minutes[draw_indices[row_index]]
                np.testing.assert_allclose(
                    exported_minutes, output["minutesDraws"], atol=1e-12)
                for field in model.COUNTS:
                    np.testing.assert_array_equal(
                        line_table[draw_indices[row_index],
                                   model.COUNTS.index(field)],
                        np.asarray(output["boxScoreDraws"][field],
                                   dtype=np.int64))
            # Exported minute-terminated row scores equal independent rescore.
            minute_draw_scores = sl.score_box_arrays(
                {field: line_table[flat_indices, column]
                 for column, field in enumerate(model.COUNTS)},
                mr.MINUTE_WEIGHTS, minutes=draw_minutes)
            np.testing.assert_allclose(
                minute_draw_scores,
                arrays["lineScoresMinute"][flat_indices], atol=1e-12)
            self.assertEqual(arrays["lineScoresMinute"].tolist(),
                             [77.65, 35.4, 11.75])


class ComponentsMinuteContractTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.package = mf.load_fixture_package(TASK1_FIXTURE_PATH)
        cls.donors = mc.donor_pool_from_fixture_package(cls.package)
        cls.minute_dataset = mf.build_fixture_dataset(
            cls.package, "fixture_minute")
        cls.minute_case = cls.minute_dataset["cases"][0]

    def _static_candidate(self, minutes_head, *, ablation="combined",
                          baseline_exposure_provider=None):
        return mc.ComponentsCandidate(
            minutes_head=minutes_head,
            shooting_head=components_tests.StaticShootingHead({
                "fgm": 4, "fga": 10, "fg3m": 1, "fg3a": 3,
                "ftm": 2, "fta": 2,
            }),
            counts_head=components_tests.StaticCountsHead({
                "oreb": 2, "dreb": 5, "ast": 4, "stl": 1, "blk": 1, "tov": 2,
            }),
            baseline_exposure_provider=(
                baseline_exposure_provider
                if baseline_exposure_provider is not None
                else mc.FixtureBaselineMinutesHead()),
            donors=self.donors, ablation=ablation,
            evidence_kind="fixture_mock",
            training_cutoff=mc.FIXTURE_TRAINING_CUTOFF)

    def test_components_conditional_exposure_and_minute_rescore(self):
        case = copy.deepcopy(self.minute_case)
        # Component A (minutes head) conditional exposure = 35.0 minutes.
        minutes_35 = components_tests.ConstantMinutesHead(35.0)
        combined = self._static_candidate(minutes_35).predict(
            case, draw_count=8, seed=int(case["seed"]),
            scoring_weights=mr.MINUTE_WEIGHTS)
        self.assertEqual(combined["scoringVersion"],
                         mr.MINUTE_SCORING_VERSION)
        np.testing.assert_allclose(combined["minutesDraws"], [35.0] * 8)
        boxes = {field: combined["boxScoreDraws"][field]
                 for field in mc.BOX_FIELDS}
        rescored_35 = sl.score_box_arrays(
            boxes, mr.MINUTE_WEIGHTS, minutes=combined["minutesDraws"])
        np.testing.assert_allclose(combined["scoreDraws"], rescored_35,
                                   atol=1e-12)
        wrong_minutes = sl.score_box_arrays(
            boxes, mr.MINUTE_WEIGHTS, minutes=[20.0] * 8)
        np.testing.assert_allclose(np.asarray(combined["scoreDraws"])
                                   - wrong_minutes, 15.0, atol=1e-9)
        # Single-component shooting-only ablation uses its distinct baseline
        # exposure component (20.0), never the minutes head's 35.0 minutes for
        # scoring.
        baseline_exposure = components_tests.ConstantMinutesHead(20.0)
        shooting_only = self._static_candidate(
            minutes_35, ablation="shooting_only",
            baseline_exposure_provider=baseline_exposure).predict(
            case, draw_count=8, seed=int(case["seed"]),
            scoring_weights=mr.MINUTE_WEIGHTS)
        self.assertEqual(shooting_only["provenance"]["headCalls"],
                         ["baselineExposure", "shooting"])
        np.testing.assert_allclose(shooting_only["minutesDraws"],
                                   [20.0] * 8)
        boxes2 = {field: shooting_only["boxScoreDraws"][field]
                  for field in mc.BOX_FIELDS}
        rescored_20 = sl.score_box_arrays(
            boxes2, mr.MINUTE_WEIGHTS,
            minutes=shooting_only["minutesDraws"])
        np.testing.assert_allclose(shooting_only["scoreDraws"], rescored_20,
                                   atol=1e-12)
        wrong_35 = sl.score_box_arrays(
            boxes2, mr.MINUTE_WEIGHTS, minutes=[35.0] * 8)
        np.testing.assert_allclose(np.asarray(shooting_only["scoreDraws"])
                                   - wrong_35, -15.0, atol=1e-9)
        # Whole line validators accept the output under all three configs.
        for weights in (mr.PRIMARY_WEIGHTS, mr.ALTERNATE_WEIGHTS,
                        mr.MINUTE_WEIGHTS):
            expected = sl.score_box_arrays(
                boxes, weights, minutes=combined["minutesDraws"])
            lines = sl.resolve_box_arrays(boxes)["fields"]
            np.testing.assert_allclose(
                expected,
                sl.score_box_arrays(lines, weights,
                                    minutes=combined["minutesDraws"]),
                atol=1e-12)
        validated = mr.validate_candidate_output(
            combined, case, draw_count=8,
            scoring_weights=mr.MINUTE_WEIGHTS,
            expected_seed=int(case["seed"]), allow_rescore=True)
        self.assertTrue(validated["valid"])
        self.assertTrue(validated["hasMinutesDraws"])
        self.assertAlmostEqual(
            float(np.max(np.abs(
                validated["scoreDraws"] - np.asarray(combined["scoreDraws"])))),
            0.0, places=12)

    def test_components_predictions_export_independent_rescore_all_configs(self):
        with tempfile.TemporaryDirectory(prefix="a16a-components-export-") as tmp:
            export_dir = Path(tmp) / "export"
            result = mc.export_predictions_artifacts(
                export_dir, self.package, draw_count=4)
            self.assertEqual(result["evidenceKind"], "fixture_mock")
            manifest = json.loads(
                (export_dir / "predictions_manifest.json").read_text(
                    encoding="utf-8"))
            self.assertEqual(manifest["activationStatus"],
                             "inactive_experimental")
            self.assertEqual(manifest["predictionsContractVersion"],
                             mc.PREDICTIONS_EXPORT_VERSION)
            self.assertFalse(manifest["defaultForecastChanged"])
            with np.load(export_dir / "predictions.npz",
                         allow_pickle=False) as archive:
                arrays = {key: archive[key] for key in archive.files}
            for league_key, prefix in (("fixture_primary", "primary"),
                                       ("fixture_alternate", "alternate"),
                                       ("fixture_minute", "minute")):
                league = manifest["leagues"][league_key]
                self.assertEqual(league["arrayPrefix"], prefix)
                self.assertEqual(league["drawCount"], 4)
                self.assertEqual(league["caseCount"], 14)
                self.assertEqual(league["rescoreMaxAbsDiff"], 0.0)
                self.assertTrue(league["requiresMinutes"]
                                if league_key == "fixture_minute"
                                else not league["requiresMinutes"])
                active_weights = league["scoringWeights"]
                self.assertEqual(league["scoringVersion"],
                                 model.scoring_version(active_weights))
                boxes = {
                    field: arrays[f"{prefix}__box_{field}"].ravel()
                    for field in mc.BOX_FIELDS
                }
                minutes = arrays[f"{prefix}__minutesDraws"].ravel()
                scores = arrays[f"{prefix}__scoreDraws"].ravel()
                self.assertEqual(len(minutes), 14 * 4)
                self.assertGreater(len(set(minutes.tolist())), 1)
                # Central whole-box validation accepts every exported draw.
                resolved = sl.resolve_box_arrays(boxes)
                self.assertEqual(resolved["drawCount"], 14 * 4)
                for config_name, weights in (
                        ("primary", mr.PRIMARY_WEIGHTS),
                        ("alternate", mr.ALTERNATE_WEIGHTS),
                        ("minute_weighted", mr.MINUTE_WEIGHTS)):
                    rescored = sl.score_box_arrays(
                        boxes, weights, minutes=minutes)
                    direct = np.asarray([
                        model.score(
                            {**{field: int(boxes[field][index])
                                for field in model.COUNTS},
                             "min": float(minutes[index])}, weights)
                        for index in range(len(minutes))
                    ])
                    np.testing.assert_allclose(rescored, direct,
                                               atol=1e-12)
                    if weights == active_weights:
                        np.testing.assert_allclose(
                            rescored, scores, atol=1e-12)
                # Active scoring under primary/alternate ignores minutes while
                # exported scores remain active-config values.
                if league_key != "fixture_minute":
                    without_minutes = sl.score_box_arrays(
                        boxes, active_weights)
                    np.testing.assert_allclose(without_minutes, scores,
                                               atol=1e-12)


class EnsembleMinuteContractTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.fixture = load_fixture()
        cls.defect = fixture_line(cls.fixture,
                                  "defect_32_5_minutes_10_points")
        cls.bonus = fixture_line(
            cls.fixture, "bonus_thresholds_triple_double")
        base_case = ensemble_tests._case_identity_fields()
        cls.case = {
            **base_case,
            "league": mr.MINUTE_LEAGUE["leagueId"],
            "coverage": {},
        }

    def _bundle(self, component_id, line, minutes):
        rows = [{
            "origin": "2027-01-08T12:00:00+00:00",
            "targetDate": "2027-01-10", "gameId": "9001",
            "playerId": "8001", "actual": 10.0,
            "boxLines": [dict(line)], "minutesDraws": [float(minutes)],
            "trainingCutoff": "2027-01-01",
        }]
        return me.make_synthetic_bundle(
            component_id, rows, scoring_weights=mr.MINUTE_WEIGHTS,
            league_id=mr.MINUTE_LEAGUE["leagueId"],
            output_kind="rescoreable_box")

    def test_ensemble_minute_mixture_conditional_exposure_and_indices(self):
        bundle_a = self._bundle("A", self.defect["counts"], 20.0)
        bundle_b = self._bundle("B", self.bonus["counts"], 35.0)
        preds = {
            "A": bundle_a["cases"][0]["prediction"],
            "B": bundle_b["cases"][0]["prediction"],
        }
        output = me.sample_ensemble_case(
            self.case, preds, {"A": 0.5, "B": 0.5},
            ensemble_kind="rescoreable_box",
            scoring_weights=mr.MINUTE_WEIGHTS, draw_count=64,
            seed=4242, training_cutoff="2027-01-01")
        self.assertEqual(output["scoringVersion"],
                         mr.MINUTE_SCORING_VERSION)
        self.assertIn("minutesDraws", output)
        boxes = {field: np.asarray(output["boxScoreDraws"][field],
                                   dtype=np.int64)
                 for field in model.COUNTS}
        minutes = np.asarray(output["minutesDraws"], dtype=float)
        scores = np.asarray(output["scoreDraws"], dtype=float)
        defect_tuple = tuple(self.defect["counts"][field]
                             for field in model.COUNTS)
        bonus_tuple = tuple(self.bonus["counts"][field]
                            for field in model.COUNTS)
        seen = set()
        for index in range(64):
            line_tuple = tuple(int(boxes[field][index])
                               for field in model.COUNTS)
            if line_tuple == defect_tuple:
                self.assertEqual(float(minutes[index]), 20.0)
                seen.add("A")
            elif line_tuple == bonus_tuple:
                self.assertEqual(float(minutes[index]), 35.0)
                seen.add("B")
            else:  # pragma: no cover
                self.fail("ensemble mixed box rows across components")
            expected = model.score(
                {**{field: int(boxes[field][index])
                    for field in model.COUNTS},
                 "min": float(minutes[index])}, mr.MINUTE_WEIGHTS)
            self.assertAlmostEqual(float(scores[index]), expected, places=9)
        self.assertEqual(seen, {"A", "B"})
        self.assertNotIn(27.5, minutes.tolist())
        # Central whole-box rescore matches per-draw model.score and rejects
        # missing minutes for minute config.
        rescored = sl.score_box_arrays(
            boxes, mr.MINUTE_WEIGHTS, minutes=minutes)
        np.testing.assert_allclose(rescored, scores, atol=1e-12)
        with self.assertRaises(sl.ScoringLineError) as context:
            me.score_box_fields(boxes, mr.MINUTE_WEIGHTS)
        self.assertEqual(context.exception.code, "missing_minutes")
        validated = mr.validate_candidate_output(
            output, self.case, draw_count=64,
            scoring_weights=mr.MINUTE_WEIGHTS, expected_seed=4242,
            allow_rescore=False)
        self.assertTrue(validated["valid"])
        self.assertTrue(validated["hasMinutesDraws"])
        rescored_primary = mr.validate_candidate_output(
            output, self.case, draw_count=64,
            scoring_weights=mr.PRIMARY_WEIGHTS, allow_rescore=True)
        self.assertTrue(rescored_primary["rescored"])
        np.testing.assert_allclose(
            rescored_primary["scoreDraws"],
            [model.score({field: int(boxes[field][index])
                          for field in model.COUNTS}, mr.PRIMARY_WEIGHTS)
             for index in range(64)], atol=1e-12)
        # Calibration indices reorder aligned draws/minutes/boxes consistently.
        cdf = list(np.linspace(0.0, 1.0, len(calibration.GRID)))
        indices = calibration.weighted_draws(scores, cdf)
        self.assertEqual(len(indices), 64)
        self.assertTrue(set(indices.tolist()).issubset(set(range(64))))
        reindexed_boxes = {field: values[indices]
                           for field, values in boxes.items()}
        reindexed_minutes = minutes[indices]
        reindexed_scores = sl.score_box_arrays(
            reindexed_boxes, mr.MINUTE_WEIGHTS,
            minutes=reindexed_minutes)
        np.testing.assert_allclose(reindexed_scores, scores[indices],
                                   atol=1e-12)
        for index in range(64):
            line_tuple = tuple(int(reindexed_boxes[field][index])
                               for field in model.COUNTS)
            expected_minutes = (20.0 if line_tuple == defect_tuple else 35.0)
            self.assertEqual(float(reindexed_minutes[index]), expected_minutes)

    def test_ensemble_score_only_restrictions_and_outcome_minutes(self):
        # Bundle actual score under minute weights uses outcomeMinutes (48.8).
        rows = [{
            "origin": "2027-01-08T12:00:00+00:00",
            "targetDate": "2027-01-10", "gameId": "9001",
            "playerId": "8001", "outcomeLine": dict(self.defect["counts"]),
            "outcomeMinutes": 32.5, "scoreDraws": [48.8, 48.8],
            "trainingCutoff": "2027-01-01",
        }]
        bundle = me.make_synthetic_bundle(
            "direct", rows, scoring_weights=mr.MINUTE_WEIGHTS,
            league_id=mr.MINUTE_LEAGUE["leagueId"],
            output_kind="score_only")
        cohort = me.build_cohort(
            [bundle], scoring_weights=mr.MINUTE_WEIGHTS,
            scoring_version=mr.MINUTE_SCORING_VERSION,
            ensemble_kind="score_only")
        self.assertEqual(cohort["counts"]["eligiblePlayedCases"], 1)
        eligible_case = cohort["eligibleCases"][0]
        self.assertEqual(eligible_case["actual"], 48.8)
        prediction = bundle["cases"][0]["prediction"]
        score_output = me.sample_ensemble_case(
            eligible_case, {"direct": prediction}, {"direct": 1.0},
            ensemble_kind="score_only",
            scoring_weights=mr.MINUTE_WEIGHTS, draw_count=8, seed=77,
            training_cutoff="2027-01-01")
        self.assertNotIn("boxScoreDraws", score_output)
        self.assertNotIn("minutesDraws", score_output)
        self.assertEqual(score_output["scoringVersion"],
                         mr.MINUTE_SCORING_VERSION)
        self.assertEqual(set(score_output["scoreDraws"].tolist()), {48.8})
        direct_validated = mr.validate_candidate_output(
            score_output, eligible_case, draw_count=8,
            scoring_weights=mr.MINUTE_WEIGHTS, expected_seed=77,
            allow_rescore=False)
        self.assertFalse(direct_validated["hasBoxScoreDraws"])
        # Direct score-only outputs cannot be rescored with different weights
        # and never invent minutes.
        with self.assertRaises(ValueError):
            mr.validate_candidate_output(
                score_output, eligible_case, draw_count=8,
                scoring_weights=mr.PRIMARY_WEIGHTS, allow_rescore=True)
        with self.assertRaises(ValueError):
            me.validate_component_prediction(
                {**prediction, "minutesDraws": [32.5, 32.5]},
                scoring_weights=mr.MINUTE_WEIGHTS)
        with self.assertRaises(ValueError):
            me.validate_component_prediction(
                {**prediction, "scoringVersion": mr.PRIMARY_SCORING_VERSION},
                scoring_weights=mr.MINUTE_WEIGHTS)
        # Rescoreable component missing minutes under minute weights raises
        # typed missing_minutes; score-only misses minutes are not invented.
        missing_minutes_prediction = copy.deepcopy(
            self._bundle("A", self.defect["counts"], 20.0)[
                "cases"][0]["prediction"])
        missing_minutes_prediction.pop("minutesDraws")
        with self.assertRaises(sl.ScoringLineError) as context:
            me.sample_ensemble_case(
                self.case, {"A": missing_minutes_prediction}, {"A": 1.0},
                ensemble_kind="rescoreable_box",
                scoring_weights=mr.MINUTE_WEIGHTS, draw_count=4, seed=1,
                training_cutoff="2027-01-01")
        self.assertEqual(context.exception.code, "missing_minutes")
        with self.assertRaises(ValueError):
            me.make_synthetic_bundle(
                "score_only", [{**rows[0], "minutesDraws": [32.5, 32.5]}],
                scoring_weights=mr.MINUTE_WEIGHTS,
                league_id=mr.MINUTE_LEAGUE["leagueId"],
                output_kind="score_only")


class DirectMinuteContractTest(unittest.TestCase):
    def _minute_cases_and_outcomes(self, count=6):
        cases = []
        outcomes = {}
        for index in range(count):
            day = (date(2026, 9, 1) + timedelta(days=index)).isoformat()
            pid = f"p{index}"
            game = f"g{index}"
            case = direct_tests.make_case(
                day, pid, game, split="training", weight=1.0,
                features=direct_tests.make_features(index),
                scoring_version=mr.MINUTE_SCORING_VERSION,
                scoring_weights=dict(mr.MINUTE_WEIGHTS))
            cases.append(case)
            line = direct_tests.box_line_for_points(10 + index)
            outcome = direct_tests.make_outcome(
                day, pid, game, line=line,
                minutes=32.5 if index == 0 else 20.0 + index)
            outcomes[case["outcomeId"]] = outcome
        return cases, outcomes

    def _fit_minute(self, cases, outcomes, cutoff):
        candidate = md.DirectQuantileCandidate(
            model_config=direct_tests.tiny_config(), calibration=None)
        train = {case["outcomeId"]: outcomes[case["outcomeId"]]
                 for case in cases if case["outcomeId"] in outcomes}
        candidate.fit(
            cases, train, scoring_weights=dict(mr.MINUTE_WEIGHTS),
            training_cutoff=cutoff)
        return candidate

    def test_direct_minute_training_arrays_and_no_rescore(self):
        cases, outcomes = self._minute_cases_and_outcomes()
        defect_row = outcomes[cases[0]["outcomeId"]]
        expected_first = mf.score_outcome(defect_row, mr.MINUTE_WEIGHTS)
        self.assertEqual(expected_first, model.score(
            {**defect_row["boxScore"], "min": 32.5}, mr.MINUTE_WEIGHTS))
        self.assertNotEqual(expected_first, mf.score_outcome(
            defect_row, mr.PRIMARY_WEIGHTS))
        x, y, weights, summary = md._collect_training_arrays(
            cases, outcomes, scoring_weights=mr.MINUTE_WEIGHTS)
        self.assertEqual(x.shape, (len(cases), len(md.FEATURE_INDICES)))
        self.assertEqual(y.tolist(), [
            mf.score_outcome(outcomes[case["outcomeId"]],
                             mr.MINUTE_WEIGHTS) for case in cases])
        self.assertEqual(y[0], expected_first)
        self.assertEqual(summary["excludedCounts"], {})
        # Missing minute and invalid-box outcomes are explicit exclusions,
        # never zero/mean-imputed or counts-only targets.
        extended_cases = list(cases)
        extended_outcomes = dict(outcomes)
        missing = copy.deepcopy(defect_row)
        missing["outcomeId"] = "2026-09-20|missing|pM"
        missing["minutes"] = None
        missing_case = direct_tests.make_case(
            "2026-09-20", "pM", "missing", split="training",
            features=direct_tests.make_features(20),
            scoring_version=mr.MINUTE_SCORING_VERSION,
            scoring_weights=dict(mr.MINUTE_WEIGHTS))
        missing_case["outcomeId"] = missing["outcomeId"]
        extended_cases.append(missing_case)
        extended_outcomes[missing["outcomeId"]] = missing
        invalid = copy.deepcopy(defect_row)
        invalid["outcomeId"] = "2026-09-21|invalid|pI"
        invalid["boxScore"] = {
            **invalid["boxScore"], "fgm": 5, "fga": 5, "fg3m": 0,
            "fg3a": 4, "ftm": 0, "fta": 0, "pts": 10,
        }
        invalid_case = direct_tests.make_case(
            "2026-09-21", "pI", "invalid", split="training",
            features=direct_tests.make_features(21),
            scoring_version=mr.MINUTE_SCORING_VERSION,
            scoring_weights=dict(mr.MINUTE_WEIGHTS))
        invalid_case["outcomeId"] = invalid["outcomeId"]
        extended_cases.append(invalid_case)
        extended_outcomes[invalid["outcomeId"]] = invalid
        _, _, _, extended_summary = md._collect_training_arrays(
            extended_cases, extended_outcomes,
            scoring_weights=mr.MINUTE_WEIGHTS)
        self.assertEqual(extended_summary["excludedCounts"].get(
            "missing_minutes"), 1)
        self.assertEqual(extended_summary["excludedCounts"].get(
            "invalid_box_score"), 1)
        # Tiny minute-aware fit; predictions are score-only, carry minute
        # scoringVersion and reject rescoring under different weights.
        candidate = self._fit_minute(cases, outcomes,
                                     cutoff="2026-09-30")
        self.assertEqual(candidate.scoring_version,
                         mr.MINUTE_SCORING_VERSION)
        self.assertEqual(candidate.training_summary["targetSummary"]["max"],
                         max(y.tolist()))
        target_case = direct_tests.make_case(
            "2027-02-01", "target", "g-target", split="development",
            features=direct_tests.make_features(4),
            scoring_version=mr.MINUTE_SCORING_VERSION,
            scoring_weights=dict(mr.MINUTE_WEIGHTS))
        output = candidate.predict(
            target_case, draw_count=8, seed=int(target_case["seed"]),
            scoring_weights=dict(mr.MINUTE_WEIGHTS))
        self.assertEqual(output["scoringVersion"],
                         mr.MINUTE_SCORING_VERSION)
        self.assertNotIn("boxScoreDraws", output)
        self.assertNotIn("minutesDraws", output)
        self.assertNotIn("boxScoreDraws", output.get("diagnostics", {}))
        self.assertTrue(output["diagnostics"]["scoreOnly"])
        self.assertTrue(output["diagnostics"]["noMinutesDraws"])
        validated = mr.validate_candidate_output(
            output, target_case, draw_count=8,
            scoring_weights=mr.MINUTE_WEIGHTS,
            expected_seed=int(target_case["seed"]))
        self.assertTrue(validated["valid"])
        self.assertFalse(validated["hasBoxScoreDraws"])
        with self.assertRaises(ValueError):
            candidate.predict(
                target_case, draw_count=8, seed=int(target_case["seed"]),
                scoring_weights=dict(mr.PRIMARY_WEIGHTS))
        with self.assertRaises(ValueError):
            mr.validate_candidate_output(
                output, target_case, draw_count=8,
                scoring_weights=mr.PRIMARY_WEIGHTS, allow_rescore=True)

    def test_direct_development_export_minute_actuals_and_no_minutes(self):
        cases, outcomes = self._minute_cases_and_outcomes()
        raw5 = self._fit_minute(cases, outcomes, cutoff="2026-09-30")
        raw6 = self._fit_minute(cases, outcomes, cutoff="2026-10-28")
        dev_cases = []
        dev_outcomes = {}
        defect_line = direct_tests.box_line_for_points(10)
        specs = [
            ("2026-10-20", "d1", "gd1", "played", 32.5, True),
            ("2026-10-28", "d2", "gd2", "missing", None, True),
            ("2026-10-29", "d3", "gd3", "played", 20.0, True),
        ]
        for day, pid, game, mode, minutes, played in specs:
            line = direct_tests.box_line_for_points(14)
            if mode == "played" and day == "2026-10-20":
                line = defect_line
            outcome = direct_tests.make_outcome(
                day, pid, game, line=line,
                minutes=24.0 if minutes is None else minutes,
                played=played)
            if mode == "missing":
                outcome["playedVerified"] = True
                outcome["positiveMinutes"] = True
                outcome["minutes"] = None
                outcome["boxScore"] = dict(defect_line)
            dev_outcomes[outcome["outcomeId"]] = outcome
            case = direct_tests.make_case(
                day, pid, game, split="development", weight=1.0,
                features=direct_tests.make_features(6),
                scoring_version=mr.MINUTE_SCORING_VERSION,
                scoring_weights=dict(mr.MINUTE_WEIGHTS))
            dev_cases.append(case)
        with tempfile.TemporaryDirectory(prefix="a16a-direct-export-") as tmp:
            out_dir = Path(tmp) / "draws"
            summary = md.export_development_score_draws(
                cases + dev_cases, dev_outcomes,
                fold_candidates={
                    5: {"raw": raw5, "calibrated": raw5},
                    6: {"raw": raw6, "calibrated": raw6},
                },
                output_dir=out_dir, draw_count=4,
                scoring_weights=dict(mr.MINUTE_WEIGHTS))
            self.assertTrue(summary["readBackVerified"])
            loaded = mr.load_artifact(out_dir, read_only=True)
            payload = loaded["payload"]
            arrays = loaded["arrays"]
            self.assertEqual(payload["scoringVersion"],
                             mr.MINUTE_SCORING_VERSION)
            self.assertEqual(payload["scoringWeights"], mr.MINUTE_WEIGHTS)
            self.assertTrue(payload["scoreEncoding"]["noRawBoxLines"])
            self.assertTrue(payload["scoreEncoding"]["noMinutes"])
            defect_actual = mf.score_outcome(
                dev_outcomes[dev_cases[0]["outcomeId"]], mr.MINUTE_WEIGHTS)
            self.assertEqual(
                int(arrays["actualScoreCents"][0]),
                int(round(defect_actual * 100)))
            self.assertNotEqual(
                int(arrays["actualScoreCents"][0]),
                int(round(mf.score_outcome(
                    dev_outcomes[dev_cases[0]["outcomeId"]],
                    mr.PRIMARY_WEIGHTS) * 100)))
            self.assertEqual(int(arrays["playedVerified"][0]), 1)
            self.assertEqual(int(arrays["actualScoreCents"][1]),
                             md.ACTUAL_SCORE_SENTINEL)
            self.assertEqual(int(arrays["playedVerified"][1]), 0)
            self.assertEqual(int(arrays["actualScoreCents"][2]),
                             int(round(mf.score_outcome(
                                 dev_outcomes[dev_cases[2]["outcomeId"]],
                                 mr.MINUTE_WEIGHTS) * 100)))
            for name in arrays:
                lowered = name.casefold()
                self.assertNotIn("box", lowered)
                self.assertNotIn("minute", lowered)
            expected_cents = np.rint(np.asarray(
                raw5.predict(
                    dev_cases[0], draw_count=4,
                    seed=int(dev_cases[0]["seed"]),
                    scoring_weights=dict(mr.MINUTE_WEIGHTS))["scoreDraws"],
                dtype=float) * 100.0).astype(int)
            np.testing.assert_array_equal(
                arrays["rawDrawsCents"][0], expected_cents)


class HeadMinuteOutputsTest(unittest.TestCase):
    def test_shooting_and_counts_minute_config_outputs(self):
        # Shooting head output carries aligned exposure minutes and minute
        # weighted scores.
        dataset = shooting_tests.fixture_dataset()
        shooting = shooting_tests.fitted_candidate()
        # Strict consumer-time validation requires case origin after the fit
        # cutoff boundary; use the latest-origin non-override fixture case.
        case = max(
            (item for item in dataset["cases"]
             if not (item.get("coverage") or {}).get("statusOverride")),
            key=lambda item: item["origin"])
        exposure = mr.build_deterministic_exposure_fixture(
            case, draw_count=16, seed=int(case["seed"]),
            regulation_pool=(20.0, 34.5), overtime_values=(0.0, 5.25))
        shooting_out = shooting.predict(
            case, draw_count=16, seed=int(case["seed"]),
            scoring_weights=mr.MINUTE_WEIGHTS,
            metadata={"exposure": exposure})
        self.assertEqual(shooting_out["scoringVersion"],
                         mr.MINUTE_SCORING_VERSION)
        np.testing.assert_allclose(shooting_out["minutesDraws"],
                                   exposure["gameMinutes"])
        shooting_boxes = {
            field: shooting_out["boxScoreDraws"][field]
            for field in model.COUNTS
        }
        shooting_rescore = sl.score_box_arrays(
            shooting_boxes, mr.MINUTE_WEIGHTS,
            minutes=shooting_out["minutesDraws"])
        np.testing.assert_allclose(shooting_out["scoreDraws"],
                                   shooting_rescore, atol=1e-12)
        for index in range(16):
            expected = model.score(
                {**{field: int(shooting_boxes[field][index])
                    for field in model.COUNTS},
                 "min": float(shooting_out["minutesDraws"][index])},
                mr.MINUTE_WEIGHTS)
            self.assertAlmostEqual(
                float(shooting_out["scoreDraws"][index]), expected,
                places=9)
        shooting_primary = shooting.predict(
            case, draw_count=16, seed=int(case["seed"]),
            scoring_weights=mr.PRIMARY_WEIGHTS,
            metadata={"exposure": exposure})
        self.assertEqual(shooting_primary["scoringVersion"],
                         mr.PRIMARY_SCORING_VERSION)
        np.testing.assert_allclose(
            shooting_primary["scoreDraws"],
            sl.score_box_arrays(shooting_boxes, mr.PRIMARY_WEIGHTS),
            atol=1e-12)
        self.assertFalse(np.allclose(shooting_primary["scoreDraws"],
                                     shooting_out["scoreDraws"]))
        validated = mr.validate_candidate_output(
            shooting_out, case, draw_count=16,
            scoring_weights=mr.MINUTE_WEIGHTS,
            expected_seed=int(case["seed"]))
        self.assertTrue(validated["valid"])
        self.assertTrue(validated["hasMinutesDraws"])

        # Counts head output carries shared exposure minutes and minute-aware
        # score draws; non-minute configs ignore minutes only at scoring time.
        count_cases, count_outcomes = counts_tests.synthetic_training_set()
        train_count_cases = count_cases[:8]
        train_count_outcomes = {
            item["outcomeId"]: count_outcomes[item["outcomeId"]]
            for item in train_count_cases}
        count_model = counts_tests.fit_small(
            train_count_cases, train_count_outcomes,
            training_cutoff="2025-11-15")
        count_case = next(
            item for item in count_cases
            if item["origin"] > "2025-11-16T00:00:00+00:00")
        count_minutes = [20.0, 34.5, 34.5, 20.0]
        count_exposure = counts_tests.exposure_fixture(
            count_case, count_minutes, seed=count_case["seed"])
        count_out = count_model.predict(
            count_case, draw_count=4, seed=count_case["seed"],
            scoring_weights=mr.MINUTE_WEIGHTS,
            metadata={"exposure": count_exposure})
        self.assertEqual(count_out["scoringVersion"],
                         mr.MINUTE_SCORING_VERSION)
        np.testing.assert_allclose(count_out["minutesDraws"],
                                   count_minutes)
        count_boxes = {
            field: count_out["boxScoreDraws"][field]
            for field in model.COUNTS
        }
        count_rescore = sl.score_box_arrays(
            count_boxes, mr.MINUTE_WEIGHTS,
            minutes=count_out["minutesDraws"])
        np.testing.assert_allclose(count_out["scoreDraws"],
                                   count_rescore, atol=1e-12)
        count_primary = count_model.predict(
            count_case, draw_count=4, seed=count_case["seed"],
            scoring_weights=mr.PRIMARY_WEIGHTS,
            metadata={"exposure": count_exposure})
        np.testing.assert_allclose(
            count_primary["scoreDraws"],
            sl.score_box_arrays(count_boxes, mr.PRIMARY_WEIGHTS),
            atol=1e-12)
        self.assertFalse(np.allclose(count_primary["scoreDraws"],
                                     count_out["scoreDraws"]))
        count_validated = mr.validate_candidate_output(
            count_out, count_case, draw_count=4,
            scoring_weights=mr.MINUTE_WEIGHTS,
            expected_seed=int(count_case["seed"]), allow_rescore=True)
        self.assertTrue(count_validated["valid"])
        self.assertTrue(count_validated["hasMinutesDraws"])

    def test_real_components_export_independent_minute_rescore(self):
        root = components_real_tests._resolve_artifact_root()
        if root is None:
            self.skipTest("real head artifacts absent; optional integration check")
        try:
            heads = mcr.load_real_heads(root)
        except ValueError as error:
            if "legacy" in str(error).lower() or "featureVersion" in str(error):
                self.skipTest(
                    "only stale legacy real-head artifacts present; corrected "
                    f"current-contract artifacts required: {error}")
            raise
        outcomes = components_real_tests._synthetic_outcomes()
        donors = mcr.donor_pool_from_training_outcomes(outcomes)
        case = components_real_tests._real_case()
        candidate = mcr.build_real_components_candidate(
            heads,
            baseline_exposure_provider=(
                components_real_tests._StubBaselineExposure()),
            donors=donors, arm="independent_heads", ablation="combined",
            dependence_mode="donor_rank")
        with tempfile.TemporaryDirectory(prefix="a16a-real-export-") as tmp:
            export_dir = Path(tmp) / "export"
            result = mcr.export_real_predictions_artifacts(
                export_dir, candidate, [case], outcomes,
                scoring_weights=dict(mr.MINUTE_WEIGHTS),
                league_id=mr.MINUTE_LEAGUE["leagueId"],
                scoring_version=mr.MINUTE_SCORING_VERSION,
                draw_count=4, evaluation_split="development")
            self.assertTrue(result["realHeadsPresent"])
            self.assertEqual(result["evidenceKind"], "real")
            manifest = json.loads(
                (export_dir / "predictions_manifest.json").read_text(
                    encoding="utf-8"))
            self.assertEqual(manifest["scoringVersion"],
                             mr.MINUTE_SCORING_VERSION)
            self.assertEqual(manifest["scoringWeights"], mr.MINUTE_WEIGHTS)
            self.assertEqual(manifest["realHeadsPresent"], True)
            verification = manifest["rescoreVerification"]
            self.assertTrue(verification["independentRescoreFromExportedArrays"])
            self.assertTrue(verification["scoringRequiresMinutes"])
            self.assertEqual(verification["supportedRescoreConfigurations"],
                             ["primary", "alternate", "minute_weighted"])
            with np.load(export_dir / "predictions.npz",
                         allow_pickle=False) as archive:
                arrays = {key: archive[key] for key in archive.files}
            line_table = arrays["lineTable"]
            draw_indices = arrays["drawLineIndex"]
            minutes = arrays["minutesDraws"]
            scores = arrays["scoreDraws"]
            self.assertEqual(minutes.dtype, np.float64)
            self.assertEqual(line_table.shape[1], len(model.COUNTS))
            self.assertTrue(np.any(minutes.ravel() > 0))
            # Independent rescore of exported box-line draws with aligned
            # fractional minutes under all three supported configurations.
            flat_indices = draw_indices.ravel()
            boxes = {
                field: line_table[flat_indices, column]
                for column, field in enumerate(model.COUNTS)
            }
            resolved = sl.resolve_box_arrays(boxes)
            self.assertEqual(resolved["drawCount"], len(flat_indices))
            draw_minutes = minutes.ravel()
            minute_rescore = sl.score_box_arrays(
                boxes, mr.MINUTE_WEIGHTS, minutes=draw_minutes)
            np.testing.assert_allclose(minute_rescore, scores.ravel(),
                                       atol=1e-12)
            for weights in (mr.PRIMARY_WEIGHTS, mr.ALTERNATE_WEIGHTS):
                rescored = sl.score_box_arrays(
                    boxes, weights, minutes=draw_minutes)
                direct = np.asarray([
                    model.score(
                        {**{field: int(boxes[field][index])
                            for field in model.COUNTS},
                         "min": float(draw_minutes[index])}, weights)
                    for index in range(len(draw_minutes))
                ])
                np.testing.assert_allclose(rescored, direct, atol=1e-12)
                self.assertFalse(np.allclose(rescored, scores.ravel()))
            line_boxes = {
                field: line_table[:, column]
                for column, field in enumerate(model.COUNTS)
            }
            line_primary = sl.score_box_arrays(
                line_boxes, mr.PRIMARY_WEIGHTS)
            np.testing.assert_allclose(
                line_primary, np.asarray(manifest["lineScoresPrimary"],
                                         dtype=float), atol=1e-12)


if __name__ == "__main__":
    unittest.main()
